"""Own factory subprocesses started by this API instance."""

import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from shutil import rmtree
from threading import Lock, Thread

from .artifact_service import Artifacts, read_artifact
from .schemas import RunOptions
from .security import MAX_FILE_BYTES, MAX_UPLOAD_BYTES, local_entry, problem, run_id

TERMINAL = {"completed", "completed_with_budget_stop", "failed", "cancelled", "stopped_by_human", "interrupted"}


@dataclass
class Job:
    process: subprocess.Popen
    name: str
    structured_citations: bool
    document_names: tuple[str, ...]
    cancel_requested: bool = False


def command(options: RunOptions, documents: Path, output: Path):
    args = [
        sys.executable, "-u", "-m", "forgeai", "run",
        "--brief=" + options.brief, "--docs", str(documents), "--out", str(output),
        "--non-interactive", "--min-cases", str(options.min_cases),
        "--max-iters", str(options.max_iters),
        "--judge-llm" if options.judge_mode == "llm" else "--no-judge-llm",
    ]
    budgets = {
        "--max-runtime-minutes": options.runtime_seconds / 60 if options.runtime_seconds else 90,
        "--max-llm-calls": options.max_llm_calls or 400,
        "--max-tokens": options.max_tokens or 500_000,
        "--request-timeout": options.request_timeout or 120,
    }
    for flag, value in budgets.items():
        args.extend([flag, str(value)])
    return args


class Jobs:
    def __init__(self, artifacts: Artifacts, uploads: Path, project: Path, enabled: bool, spawn=None):
        self.artifacts = artifacts
        self.uploads = uploads.resolve()
        self.project = project.resolve()
        self.enabled = enabled
        self.spawn = spawn or subprocess.Popen
        self.guard = Lock()
        self.active: dict[str, Job] = {}

    @staticmethod
    def record(path: Path, name: str, status: str, structured_citations: bool, document_names: tuple[str, ...], **extra):
        temporary = path / ".api-job.tmp"
        temporary.write_text(json.dumps({
            "name": name, "status": status, "document_collection": "uploads",
            "structured_citations": structured_citations, "document_names": document_names, **extra,
        }), encoding="utf-8")
        temporary.replace(path / ".api-job.json")

    def summary(self, directory: Path):
        return self.with_ownership(directory, self.artifacts.summary(directory))

    def status(self, directory: Path):
        return self.with_ownership(directory, self.artifacts.status(directory))

    def with_ownership(self, directory: Path, status: dict):
        with self.guard:
            job = self.active.get(directory.name)
            status["can_cancel"] = bool(job and not job.cancel_requested and job.process.poll() is None)
            if not job and status["status"] in {"running", "cancelling"}:
                status["status"] = "untracked"
        return status

    def has_recent_external_activity(self):
        for value in self.artifacts.ids():
            path = self.artifacts.directory(value)
            state = self.artifacts.status(path)
            if state["api_owned"] or not state["activity_recent"]:
                continue
            status_path = local_entry(path, "run_status.json")
            event_file = local_entry(path, "events.jsonl")
            try:
                terminal_event = self.artifacts.events(path)["events"][-1]
                finalized = terminal_event.get("stage") == "resource_budget"
                if event_file and status_path and event_file.exists() and status_path.exists():
                    finalized = finalized or event_file.stat().st_mtime <= status_path.stat().st_mtime
            except (OSError, IndexError):
                finalized = False
            if state["status"] not in TERMINAL and not finalized:
                return True
            if not finalized and event_file and event_file.exists():
                return True
        return False

    def require_execution(self):
        if not self.enabled:
            raise problem(503, "execution_disabled", "Model execution is disabled. Existing artifacts are available.")

    def take_lease(self):
        self.uploads.mkdir(parents=True, exist_ok=True)
        lease = self.uploads / ".execution-lock"
        try:
            lease.mkdir()
        except FileExistsError:
            raise problem(409, "factory_busy", "An API-owned model job is active or its execution lock is held.")
        return lease

    def check_external_activity(self):
        if self.has_recent_external_activity():
            raise problem(409, "external_activity", "Recent CLI activity was detected. Keep API execution disabled while a CLI job runs.")

    @contextmanager
    def model_lease(self):
        lease = self.take_lease()
        try:
            self.check_external_activity()
            yield
        finally:
            lease.rmdir()

    def create(self, options, files):
        self.require_execution()
        if options.interactive_intake or options.human_checkpoint:
            raise problem(422, "terminal_input_unsupported", "Interactive intake and human approval require the CLI terminal.")
        value = run_id(re.sub(r" +", "-", options.name.lower()))
        root = self.artifacts.root
        document_names = tuple(name for name, _ in files)
        with self.guard:
            if self.active:
                raise problem(409, "factory_busy", "An API-owned factory job is active.")
            if root.is_dir() and any(entry.name.casefold() == value.casefold() for entry in root.iterdir()):
                raise problem(409, "duplicate_run", "That run already exists.")
            lease = self.take_lease()
            keep_lease = False
            try:
                self.check_external_activity()
                root.mkdir(parents=True, exist_ok=True)
                documents = self.uploads / value
                directory = root / value
                documents_created = directory_created = False
                try:
                    documents.mkdir()
                    documents_created = True
                    directory.mkdir()
                    directory_created = True
                    self.copy_documents(documents, files)
                    self.record(directory, options.name, "running", options.structured_citations, document_names)
                    env = {
                        **os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
                        "FORGE_STRUCTURED_CITATIONS": "1" if options.structured_citations else "0",
                    }
                    with (directory / "process.log").open("xb") as log:
                        process = self.spawn(
                            command(options, documents, directory), cwd=self.project, env=env,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, shell=False,
                        )
                except FileExistsError:
                    if documents_created:
                        rmtree(documents)
                    raise problem(409, "duplicate_run", "That run or upload directory already exists.")
                except Exception as error:
                    if isinstance(error, OSError) and directory_created and (directory / ".api-job.json").exists():
                        self.record(directory, options.name, "failed", options.structured_citations, document_names, error="ForgeAI CLI could not be started.")
                        raise problem(500, "launch_failed", "ForgeAI CLI could not be started.")
                    if directory_created:
                        directory.rmdir()
                    if documents_created:
                        rmtree(documents)
                    raise
                job = Job(process, options.name, options.structured_citations, document_names)
                self.active[value] = job
                keep_lease = True
                Thread(target=self.wait, args=(directory, job, lease), daemon=True).start()
                return {"id": value, "status": "running"}
            finally:
                if not keep_lease:
                    lease.rmdir()

    @staticmethod
    def copy_documents(directory, files):
        total = 0
        for name, stream in files:
            size = 0
            with (directory / name).open("xb") as target:
                while chunk := stream.read(128 * 1024):
                    size += len(chunk)
                    total += len(chunk)
                    if size > MAX_FILE_BYTES or total > MAX_UPLOAD_BYTES:
                        raise problem(413, "upload_too_large", "Documents exceed the per-file or total upload limit.")
                    target.write(chunk)
            if not size:
                raise problem(422, "empty_document", "Empty documents are unsupported.")

    def wait(self, directory: Path, job: Job, lease: Path):
        code = job.process.wait()
        with self.guard:
            try:
                engine = (read_artifact(directory, "run_status.json").data or {}).get("status")
                if code == 0 and engine:
                    status = "finished"
                elif job.cancel_requested:
                    status = "cancelled"
                else:
                    status = "failed" if code else "incomplete"
                self.record(directory, job.name, status, job.structured_citations, job.document_names, exit_code=code,
                            **({"error": f"ForgeAI CLI exited with code {code}."} if status == "failed" else {}))
            finally:
                self.active.pop(directory.name, None)
                lease.rmdir()

    def cancel(self, directory: Path):
        with self.guard:
            job = self.active.get(directory.name)
            if not job or job.process.poll() is not None:
                raise problem(409, "not_cancellable", "Only a running process started by this API instance can be cancelled.")
            if not job.cancel_requested:
                try:
                    job.process.terminate()
                except OSError:
                    raise problem(409, "cancel_failed", "The process could not be signalled.")
                job.cancel_requested = True
                self.record(directory, job.name, "cancelling", job.structured_citations, job.document_names)
                Thread(target=self.ensure_stopped, args=(job,), daemon=True).start()
            return {"id": directory.name, "status": "cancelling"}

    @staticmethod
    def ensure_stopped(job: Job):
        try:
            job.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                job.process.kill()
            except OSError:
                pass