"""End-to-end orchestration for building and evaluating a document assistant."""

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

from forgeai import evalgen, evalqa, generator, groundability, intake, loader, optimizer
from forgeai.report import write_report
from forgeai.loader import Chunk, Doc
from forgeai.schemas import (
    AgentDefinition,
    EvalCase,
    EvalQAReport,
    IterationRecord,
    OutputContract,
    Requirements,
    RetrievalConfig,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _fallback_requirements(brief: str) -> Requirements:
    scope = " ".join(brief.split()) or "Answer questions using the supplied documents."
    return Requirements(
        scope=scope,
        audience="General users",
        tone="Clear and professional",
        must_answer_topics=[scope],
        must_refuse_topics=[
            "Requests outside the stated scope or unsupported by the supplied documents."
        ],
    )


def _fallback_agent(
    requirements: Requirements,
    docs: list[Doc],
    name: str,
) -> AgentDefinition:
    has_csv = any(doc.kind == "csv" for doc in docs)
    return AgentDefinition(
        name=name,
        system_prompt=(
            f"Answer questions within this scope: {requirements.scope}\n"
            "Use only facts stated in the supplied passages. Decline requests "
            "outside the stated scope or unsupported by the documents."
        ),
        retrieval=RetrievalConfig(
            method="hybrid",
            chunk_size=600 if has_csv else 700,
            chunk_overlap=100,
            top_k=5 if len(docs) <= 2 else 6,
        ),
        tools=[],
        tool_justification={},
        output_contract=OutputContract(),
    )


def _agent_name(scope: str, out_dir: Path) -> str:
    for source in (scope, out_dir.name):
        words = re.findall(r"[a-z0-9]+", source.casefold())
        if words:
            return "_".join(words[:8])
    return "assistant"


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(value, output_file, ensure_ascii=False, indent=2)


def _event(
    out_path: Path,
    stage: str,
    status: str,
    seconds: float,
    error: str | None = None,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "stage": stage,
        "status": status,
        "seconds": seconds,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if error is not None:
        entry["error"] = error
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        with (out_path / "events.jsonl").open("a", encoding="utf-8") as event_file:
            event_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        logger.exception("Could not append pipeline event for %s", stage)
    return entry


def _run_stage(
    out_path: Path,
    stage: str,
    operation: Callable[[], T],
    fallback: T,
    stage_events: list[dict[str, object]],
) -> T:
    started = time.perf_counter()
    error_message: str | None = None
    try:
        result = operation()
        status = "done"
    except Exception as error:
        logger.exception("Pipeline stage failed: %s", stage)
        error_message = " ".join(str(error).split()) or repr(error)
        result = fallback
        status = "error"

    elapsed = time.perf_counter() - started
    printed_status = "done" if status == "done" else "failed"
    print(f"[stage] {stage} ... {printed_status} in {elapsed:.2f}s")
    stage_events.append(
        _event(out_path, stage, status, elapsed, error_message)
    )
    return result


def _qa_report_with_generation(
    generated_report: EvalQAReport,
    filtered_report: EvalQAReport,
    kept_count: int,
    min_cases: int,
) -> EvalQAReport:
    dropped = list(generated_report.dropped)
    known_drops = {(case.case_id, case.reason) for case in dropped}
    for case in filtered_report.dropped:
        key = (case.case_id, case.reason)
        if key not in known_drops:
            dropped.append(case)
            known_drops.add(key)

    dropped_by_reason = dict(generated_report.dropped_by_reason)
    for reason, count in filtered_report.dropped_by_reason.items():
        additional = count - generated_report.dropped_by_reason.get(reason, 0)
        if additional > 0:
            dropped_by_reason[reason] = dropped_by_reason.get(reason, 0) + additional

    return generated_report.model_copy(
        update={
            "kept": kept_count,
            "dropped": dropped,
            "kept_by_category": filtered_report.kept_by_category,
            "dropped_by_reason": dropped_by_reason,
            "target_met": kept_count >= min_cases,
        }
    )


def _write_minimal_report(
    out_path: Path,
    brief: str,
    error: Exception,
) -> None:
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "report.md").write_text(
        "\n".join(
            (
                "# Document Assistant Factory Report",
                "",
                "## Brief",
                brief or "(not provided)",
                "",
                "## Honest summary",
                "The run could not complete its report stage; results are incomplete.",
                f"Report error: {' '.join(str(error).split())}",
                "",
                "## Known limitations",
                "Small models, CPU-only execution, shared agent/judge model, and "
                "limited evaluation set size can affect results.",
            )
        ),
        encoding="utf-8",
    )
    _write_json(
        out_path / "scorecard.json",
        {
            "status": "incomplete",
            "report_error": " ".join(str(error).split()),
            "pass_rate": None,
            "iterations": [],
            "still_failing_cases": [],
        },
    )


def run_factory(
    brief: str,
    docs_dir: str,
    out_dir: str,
    interactive: bool = False,
    answers: list[str] | None = None,
    min_cases: int = 20,
    max_iters: int = 3,
) -> dict[str, Any]:
    """Run all factory stages, recording failures and always attempting a report."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "brief.txt").write_text(brief, encoding="utf-8")
    stages: list[dict[str, object]] = []

    def load_documents_and_chunks() -> tuple[list[Doc], list[Chunk]]:
        documents = loader.load_folder(docs_dir)
        document_chunks = loader.chunk_all(documents, size=700, overlap=100)
        return documents, document_chunks

    docs, chunks = _run_stage(
        out_path,
        "load docs and chunk",
        load_documents_and_chunks,
        ([], []),
        stages,
    )

    requirements_fallback = _fallback_requirements(brief)

    def run_intake_stage() -> Requirements:
        requirements = intake.run_intake(
            brief,
            docs,
            interactive=interactive,
            answers=answers,
            out_dir=str(out_path),
        )
        _write_json(
            out_path / "requirements_initial.json",
            requirements.model_dump(mode="json"),
        )
        return requirements

    requirements_initial = _run_stage(
        out_path,
        "intake",
        run_intake_stage,
        requirements_fallback,
        stages,
    )
    _write_json(
        out_path / "requirements_initial.json",
        requirements_initial.model_dump(mode="json"),
    )

    def run_groundability_stage() -> Requirements:
        return groundability.check_groundability(
            requirements_initial,
            docs,
            chunks,
        )

    requirements = _run_stage(
        out_path,
        "groundability",
        run_groundability_stage,
        requirements_initial,
        stages,
    )
    if stages[-1]["status"] == "error":
        requirements = requirements.model_copy(deep=True)
    if not requirements.groundability_notes.strip():
        if stages[-1]["status"] == "done":
            topic_count = len(requirements_initial.must_answer_topics)
            requirements.groundability_notes = (
                f"Checked {topic_count} topics; all supported."
                if topic_count
                else "Checked 0 topics; no answer topics to assess."
            )
        else:
            requirements.groundability_notes = (
                "Groundability check failed; no topics were verified."
            )
    _write_json(
        out_path / "requirements.json",
        requirements.model_dump(mode="json"),
    )

    agent_name = _agent_name(requirements.scope, out_path)
    agent_fallback = _fallback_agent(requirements, docs, agent_name)

    def run_generator_stage() -> AgentDefinition:
        agent = generator.generate_agent(
            requirements,
            docs,
            agent_name,
            brief=brief,
        )
        _write_json(out_path / "agent_v1.json", agent.model_dump(mode="json"))
        return agent

    agent_v1 = _run_stage(
        out_path,
        "generate agent",
        run_generator_stage,
        agent_fallback,
        stages,
    )
    _write_json(out_path / "agent_v1.json", agent_v1.model_dump(mode="json"))

    empty_qa_report = EvalQAReport(
        generated=0,
        kept=0,
        dropped=[],
        kept_by_category={},
        dropped_by_reason={},
        rounds_used=0,
        target_met=False,
    )

    def run_eval_stage() -> tuple[
        list[EvalCase],
        dict[str, list[str]],
        EvalQAReport,
    ]:
        generated_cases, provenance, generated_report = evalgen.generate_until(
            docs,
            requirements,
            min_kept=min_cases,
        )
        evalgen.save_evals(generated_cases, provenance, out_path)
        qa_chunks = loader.chunk_all(docs, size=700, overlap=0)
        kept_cases, filtered_report = evalqa.qa_filter(
            generated_cases,
            provenance,
            qa_chunks,
        )
        final_report = _qa_report_with_generation(
            generated_report,
            filtered_report,
            len(kept_cases),
            min_cases,
        )
        evalqa.save_qa(kept_cases, final_report, out_path)
        return kept_cases, provenance, final_report

    eval_cases, provenance, qa_report = _run_stage(
        out_path,
        "generate and filter evaluations",
        run_eval_stage,
        ([], {}, empty_qa_report),
        stages,
    )
    eval_stage_failed = stages[-1]["status"] == "error"
    if eval_stage_failed or not (out_path / "evals_raw.json").exists():
        evalgen.save_evals(eval_cases, provenance, out_path)
    if eval_stage_failed or not (out_path / "evals.json").exists():
        evalqa.save_qa(eval_cases, qa_report, out_path)

    def run_optimizer_stage() -> tuple[AgentDefinition, list[IterationRecord]]:
        final_definition, records = optimizer.optimize(
            agent_v1,
            eval_cases,
            docs_dir,
            str(out_path),
            max_iters=max_iters,
        )
        _write_json(
            out_path / "agent.json",
            final_definition.model_dump(mode="json"),
        )
        return final_definition, records

    final_agent, iteration_records = _run_stage(
        out_path,
        "optimize agent",
        run_optimizer_stage,
        (agent_v1, []),
        stages,
    )
    _write_json(out_path / "agent.json", final_agent.model_dump(mode="json"))

    def run_report_stage() -> object:
        return write_report(str(out_path))

    _run_stage(
        out_path,
        "write report",
        run_report_stage,
        None,
        stages,
    )
    report_stage_failed = stages[-1]["status"] == "error"
    if report_stage_failed or not (out_path / "report.md").is_file() or not (
        out_path / "scorecard.json"
    ).is_file():
        try:
            report_error = stages[-1].get("error") if report_stage_failed else None
            _write_minimal_report(
                out_path,
                brief,
                RuntimeError(
                    str(report_error)
                    if report_error
                    else "The report writer did not produce both report artifacts."
                ),
            )
        except Exception:
            logger.exception("Could not write fallback report artifacts")

    return {
        "out_dir": str(out_path),
        "report_path": str(out_path / "report.md"),
        "scorecard_path": str(out_path / "scorecard.json"),
        "stage_events": stages,
        "eval_cases_kept": len(eval_cases),
        "eval_target_met": qa_report.target_met,
        "optimizer_iterations": len(iteration_records),
    }
