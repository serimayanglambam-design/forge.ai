"""Read whitelisted engine artifacts without taking a lock on the engine."""

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from time import time

from fastapi import HTTPException

from .schemas import Artifact
from .security import local_entry, problem, run_id

ARTIFACT_LIMIT = 32 * 1024 * 1024
LOG_TAIL = 256 * 1024
MARKERS = {
    "brief.txt", "run_status.json", "events.jsonl", "report.md", "scorecard.json",
    "evals.json", "agent.json", "agent_v1.json", "requirements.json", ".api-job.json",
}
SCORE_KEYS = {
    "deterministic": ("baseline_deterministic_score", "final_deterministic_score"),
    "llm_grounded_quality": ("baseline_llm_grounded_quality_score", "final_llm_grounded_quality_score"),
    "optimization": ("baseline_optimization_score", "final_optimization_score"),
}


def is_run(path: Path) -> bool:
    return path.is_dir() and any(
        entry.is_file() for name in MARKERS if (entry := local_entry(path, name)) is not None
    )


def read_artifact(directory: Path, name: str, kind: type | None = dict) -> Artifact:
    path = local_entry(directory, name)
    if path is None:
        return Artifact(state="unreadable")
    try:
        with path.open("rb") as stream:
            raw = stream.read(ARTIFACT_LIMIT + 1)
        if len(raw) > ARTIFACT_LIMIT:
            return Artifact(state="unreadable")
        text = raw.decode("utf-8-sig")
        if kind is None:
            return Artifact(state="available", data=text)
        data = json.loads(text, parse_constant=reject_constant, parse_float=finite_float)
        if isinstance(data, kind):
            return Artifact(state="available", data=data)
    except FileNotFoundError:
        return Artifact(state="missing")
    except (ValueError, OSError, RecursionError):
        pass
    return Artifact(state="unreadable")


def reject_constant(value: str):
    raise ValueError(value)


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(value)
    return number


def valid_number(value):
    return value if type(value) in (float, int) and 0 <= value <= 1 else None


def tail(directory: Path, name: str) -> Artifact:
    path = local_entry(directory, name)
    if path is None:
        return Artifact(state="unreadable")
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - LOG_TAIL))
            data = stream.read(LOG_TAIL)
        return Artifact(state="available", data=data.decode("utf-8", errors="replace"))
    except FileNotFoundError:
        return Artifact(state="missing")
    except OSError:
        return Artifact(state="unreadable")


class Artifacts:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def directory(self, value: str) -> Path:
        path = local_entry(self.root, run_id(value))
        if path is None or not is_run(path):
            raise problem(404, "run_not_found", "Run not found.")
        return path

    def ids(self):
        if not self.root.is_dir():
            return []
        ids = []
        for entry in self.root.iterdir():
            try:
                path = local_entry(self.root, run_id(entry.name))
            except HTTPException:
                continue
            if path and is_run(path):
                ids.append(entry.name)
        return ids

    def scores(self, path: Path, card: dict) -> dict:
        current = read_artifact(path, "evaluation_scores.json")
        recorded = current.data or {}
        series = {mode: {
            "baseline": valid_number(recorded.get(keys[0])),
            "final": valid_number(recorded.get(keys[1])),
        } for mode, keys in SCORE_KEYS.items()}
        if current.state == "missing":
            iterations = card.get("iterations")
            initial = iterations[0] if isinstance(iterations, list) and iterations and isinstance(iterations[0], dict) else {}
            series["historical"] = {
                "baseline": valid_number(initial.get("pass_rate")) if initial.get("iteration") == 0 else None,
                "final": valid_number(card.get("pass_rate")),
            }
        return {
            "state": current.state, "series": series,
            "judge_mode": recorded.get("optimization_judge_mode"),
            "execution_status": recorded.get("status"),
            "optimization_complete": recorded.get("optimization_evaluation_complete"),
            "quality_complete": recorded.get("quality_evaluation_complete"),
        }

    def status(self, path: Path) -> dict:
        job = read_artifact(path, ".api-job.json").data or {}
        result = read_artifact(path, "run_status.json")
        recorded = result.data or {}
        card = read_artifact(path, "scorecard.json").data or {}
        status = job.get("status")
        if not status or status == "finished":
            status = recorded.get("status") or (card.get("status") if result.state != "unreadable" else None)
            if not status and result.state == "missing" and "pass_rate" in card:
                status = "completed" if valid_number(card.get("pass_rate")) is not None else "incomplete"
        latest = self.activity(path)
        return {
            "status": status or "incomplete",
            "error": job.get("error") or recorded.get("error"),
            "reason": recorded.get("early_stopping_reason"),
            "activity_recent": time() - latest < 180,
            "api_owned": bool(job),
            "suite_ready": recorded.get("suite_ready", card.get("target_met")),
            "evaluation_execution_status": recorded.get("evaluation_execution_status"),
        }

    @staticmethod
    def activity(path: Path) -> float:
        stamps = []
        for name in MARKERS:
            entry = local_entry(path, name)
            if entry is not None:
                try:
                    stamps.append(entry.stat().st_mtime)
                except OSError:
                    pass
        return max(stamps, default=0)

    def summary(self, path: Path) -> dict:
        card = read_artifact(path, "scorecard.json").data or {}
        qa = read_artifact(path, "eval_qa_report.json").data or {}
        job = read_artifact(path, ".api-job.json").data or {}
        stamp = self.activity(path)
        return {
            "id": path.name, "name": job.get("name") or path.name,
            "date": datetime.fromtimestamp(stamp, timezone.utc).isoformat() if stamp else None,
            **self.status(path),
            "evaluation_count": qa.get("kept", card.get("kept")),
            "scores": self.scores(path, card),
            "agent_available": read_artifact(path, "agent.json").state == "available",
        }

    def events(self, path: Path):
        raw = tail(path, "events.jsonl")
        events = []
        for line in (raw.data or "").splitlines()[-250:]:
            try:
                item = json.loads(line, parse_constant=reject_constant, parse_float=finite_float)
                if isinstance(item, dict):
                    events.append(item)
            except (ValueError, RecursionError):
                continue
        return {"state": raw.state, "events": events, "output": tail(path, "process.log")}

    def evaluations(self, path: Path):
        card = read_artifact(path, "scorecard.json").data or {}
        scores = self.scores(path, card)
        final = read_artifact(path, "final_results.json", list)
        if final.state == "missing" and scores["state"] == "missing" and self.status(path)["status"] == "completed":
            iterations = card.get("iterations", [])
            retained = [
                row["iteration"] for row in iterations if isinstance(row, dict)
                and type(row.get("iteration")) is int and row["iteration"] >= 0
                and (row["iteration"] == 0 or row.get("reverted") is False)
            ] if isinstance(iterations, list) else []
            if retained:
                final = read_artifact(path, f"iter_{max(retained)}_results.json", list)
        return {
            "cases": read_artifact(path, "evals.json", list),
            "qa": read_artifact(path, "eval_qa_report.json"),
            "baseline": read_artifact(path, "iter_0_results.json", list),
            "baseline_quality": read_artifact(path, "baseline_quality_results.json", list),
            "final": final,
            "scores": scores,
        }

    def optimization(self, path: Path):
        return {
            "changes": read_artifact(path, "changes_log.json", list),
            "scorecard": read_artifact(path, "scorecard.json"),
            "resources": read_artifact(path, "resource_usage.json"),
            "scores": self.scores(path, read_artifact(path, "scorecard.json").data or {}),
        }