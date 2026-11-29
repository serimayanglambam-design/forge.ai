"""Resolve verified document collections and execute an isolated runner call."""

import json
import os
import subprocess
import sys
from pathlib import Path

from .artifact_service import read_artifact
from .security import EXTENSIONS, local_entry, problem

CHAT_TIMEOUT = 60
HISTORICAL = {
    **{run: ("hr_policy", {"code_of_conduct.txt", "leave_policy.txt", "travel_expenses.txt"})
       for run in ("hr_policy", "hr_policy_v2", "hr_policy_v3", "hr_policy_v4")},
    "ship_spares": ("ship_spares", {"catalogue.csv", "marineparts_terms.txt", "oceantech_nordic_terms.txt"}),
}


def document_collection(directory: Path, uploads: Path, data: Path):
    record = read_artifact(directory, ".api-job.json")
    expected = None
    if record.state == "available" and record.data.get("status"):
        # Phase 3 jobs predate the explicit marker but used the same isolated layout.
        if record.data.get("document_collection", "uploads") != "uploads":
            raise problem(409, "documents_unassociated", "This run has no verified document association.")
        documents = local_entry(uploads, directory.name)
        structured = record.data.get("structured_citations")
        names = record.data.get("document_names")
        if names is not None:
            if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
                raise problem(409, "documents_unassociated", "This run's document manifest is invalid.")
            expected = set(names)
    elif record.state == "missing" and directory.name in HISTORICAL:
        name, expected = HISTORICAL[directory.name]
        cases = read_artifact(directory, "evals.json", list)
        recorded = {
            source for case in cases.data or [] if isinstance(case, dict)
            and isinstance(case.get("expected_sources"), list)
            for source in case["expected_sources"] if isinstance(source, str)
        }
        if recorded != expected:
            raise problem(409, "documents_unassociated", "The historical run's recorded sources do not verify its document association.")
        documents = local_entry(data, name)
        structured = None
    else:
        raise problem(409, "documents_unassociated", "This run has no verified document association.")

    if not documents or not documents.is_dir():
        raise problem(409, "documents_unavailable", "The associated source directory is unavailable.")
    files = set()
    for entry in documents.iterdir():
        safe = local_entry(documents, entry.name)
        if safe is None or not safe.is_file():
            raise problem(409, "documents_unavailable", "The document collection contains an unsupported filesystem entry.")
        if entry.suffix.lower() in EXTENSIONS:
            files.add(entry.name)
    if not files or (expected is not None and files != expected):
        raise problem(409, "documents_unavailable", "The associated source documents are missing or do not match the saved run.")
    return documents, structured


def chat(jobs, directory: Path, question: str, *, invoke=None):
    jobs.require_execution()
    definition = local_entry(directory, "agent.json")
    if definition is None or read_artifact(directory, "agent.json").state != "available":
        raise problem(409, "agent_unavailable", "This run has no readable saved agent definition.")
    # Reject a redirected data root as well as redirected collection directories.
    data = local_entry(jobs.project, "data")
    if data is None:
        raise problem(409, "documents_unavailable", "The historical source root is unavailable.")
    documents, structured = document_collection(directory, jobs.uploads, data)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    if isinstance(structured, bool):
        env["FORGE_STRUCTURED_CITATIONS"] = "1" if structured else "0"
    with jobs.model_lease():
        try:
            result = (invoke or subprocess.run)(
                [sys.executable, "-B", "-m", "api.chat_worker", str(definition), str(documents)],
                cwd=jobs.project, env=env, input=question, encoding="utf-8",
                capture_output=True, timeout=CHAT_TIMEOUT, shell=False, check=False,
            )
        except subprocess.TimeoutExpired:
            raise problem(504, "chat_timeout", "The agent exceeded the chat time limit.")
        except OSError:
            raise problem(502, "runner_error", "The agent runner could not be started.")
        try:
            payload = json.loads(result.stdout)
        except (ValueError, TypeError):
            payload = None
        if isinstance(payload, dict) and payload.get("error") == "chat_timeout":
            raise problem(504, "chat_timeout", "The agent exceeded the chat time limit.")
        if isinstance(payload, dict) and payload.get("error") == "agent_unavailable":
            raise problem(409, "agent_unavailable", "The saved agent definition could not be loaded.")
        if isinstance(payload, dict) and payload.get("error") == "documents_unavailable":
            raise problem(409, "documents_unavailable", "The source documents could not be loaded for this agent.")
        if result.returncode != 0 or not isinstance(payload, dict) or not isinstance(payload.get("answer"), str):
            raise problem(502, "runner_error", "The agent runner could not answer the question.")
        return payload