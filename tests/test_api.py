import json
import os
import subprocess
import time
from threading import Event

import pytest
from fastapi.testclient import TestClient

from api.main import create_app


def put(path, name, value):
    (path / name).write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def roots(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    return runs, tmp_path / "uploads"


def recorded(runs, name="hr_policy"):
    run = runs / name
    run.mkdir()
    put(run, "scorecard.json", {
        "kept": 20, "pass_rate": 0.75,
        "iterations": [{"iteration": 0, "pass_rate": 0.5}],
    })
    return run


class FakeProcess:
    def __init__(self):
        self.done = Event()
        self.code = None
        self.terminated = 0

    def wait(self, timeout=None):
        if not self.done.wait(timeout):
            raise subprocess.TimeoutExpired("forgeai", timeout)
        return self.code

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated += 1
        self.finish(-15)

    def kill(self):
        self.finish(-9)

    def finish(self, code):
        self.code = code
        self.done.set()


def submit(client, name="New Run", documents=None, **options):
    return client.post("/api/runs", data={
        "config": json.dumps({"name": name, "brief": "--literal; & should remain one argument", **options}),
    }, files=documents if documents is not None else [
        ("documents", ("policy.txt", b"Policy text", "text/plain")),
    ])


def wait_status(client, value, expected):
    for _ in range(60):
        if client.get(f"/api/runs/{value}/status").json()["status"] == expected:
            return
        time.sleep(0.02)
    pytest.fail(f"Run {value} did not reach {expected}")


def test_default_health_and_execution_guard(roots):
    client = TestClient(create_app(*roots))
    assert client.get("/api/health").json()["execution_enabled"] is False
    reply = submit(client)
    assert reply.status_code == 503
    assert reply.json()["error"]["code"] == "execution_disabled"
    assert not roots[1].exists()


def test_historical_discovery_detail_and_download(roots):
    run = recorded(roots[0])
    (run / "report.md").write_text("# Recorded report", encoding="utf-8")
    put(run, "requirements.json", {"scope": "Policy"})
    put(run, "agent.json", {"name": "HR"})
    (roots[0] / "unrelated").mkdir()
    client = TestClient(create_app(*roots))
    assert [row["id"] for row in client.get("/api/runs").json()] == ["hr_policy"]
    detail = client.get("/api/runs/hr_policy").json()
    assert detail["status"] == "completed"
    assert detail["evaluation_count"] == 20
    assert detail["scores"]["series"]["historical"] == {"baseline": 0.5, "final": 0.75}
    assert detail["requirements"]["data"]["scope"] == "Policy"
    assert client.get("/api/runs/hr_policy/agent").json()["data"]["name"] == "HR"
    assert client.get("/api/runs/hr_policy/scorecard").json()["data"]["kept"] == 20
    assert client.get("/api/runs/hr_policy/report").json()["data"] == "# Recorded report"
    download = client.get("/api/runs/hr_policy/report/download")
    assert download.text == "# Recorded report"
    assert download.headers["content-disposition"] == 'attachment; filename="hr_policy-report.md"'


def test_incomplete_artifacts_partial_events_and_distinct_scores(roots):
    run = roots[0] / "writing"
    run.mkdir()
    put(run, "run_status.json", {"status": "incomplete", "suite_ready": False})
    put(run, "evaluation_scores.json", {
        "status": "incomplete", "baseline_deterministic_score": 0,
        "baseline_llm_grounded_quality_score": 0.7, "final_deterministic_score": None,
    })
    (run / "evals.json").write_text("[", encoding="utf-8")
    (run / "events.jsonl").write_text('{"stage":"intake","status":"done"}\n{"stage":', encoding="utf-8")
    client = TestClient(create_app(*roots))
    assert client.get("/api/runs/writing/status").json()["status"] == "incomplete"
    evaluated = client.get("/api/runs/writing/evaluations").json()
    assert evaluated["cases"]["state"] == "unreadable"
    assert evaluated["final"] == {"state": "missing", "data": None}
    assert evaluated["scores"]["series"]["deterministic"] == {"baseline": 0, "final": None}
    assert evaluated["scores"]["series"]["llm_grounded_quality"]["baseline"] == 0.7
    assert client.get("/api/runs/writing/events").json()["events"] == [{"stage": "intake", "status": "done"}]
    assert client.get("/api/runs/writing/report/download").status_code == 404


@pytest.mark.parametrize("value", ["bad.id", "CON", "bad%5Cname", "bad%2F..%2Fname", "missing"])
def test_invalid_and_unknown_run_ids(roots, value):
    client = TestClient(create_app(*roots))
    assert client.get("/api/runs/" + value).status_code in {404, 422}


def test_outside_artifact_cannot_be_read(roots, tmp_path, monkeypatch):
    run = recorded(roots[0])
    outside = tmp_path / "outside.md"
    outside.write_text("private", encoding="utf-8")
    try:
        (run / "report.md").symlink_to(outside)
    except OSError:
        # Test the rejection path on Windows hosts without symlink privileges.
        path_type = type(run)
        original = path_type.is_symlink
        monkeypatch.setattr(path_type, "is_symlink",
                            lambda path: path == run / "report.md" or original(path))
    client = TestClient(create_app(*roots))
    assert client.get("/api/runs/hr_policy/report").json()["state"] == "unreadable"
    assert "private" not in client.get("/api/runs/hr_policy/report/download").text


@pytest.mark.parametrize(("files", "status"), [
    ([("documents", ("a.exe", b"invalid"))], 422),
    ([("documents", ("../a.txt", b"invalid"))], 422),
    ([("documents", ("NUL.txt", b"invalid"))], 422),
    ([("documents", ("a.txt", b"a")), ("documents", ("A.txt", b"b"))], 422),
    ([("documents", ("a.txt", b""))], 422),
    ([("documents", (f"{i}.txt", b"a")) for i in range(13)], 400),
    ([("documents", ("a.txt", b"a" * (10 * 1024 * 1024 + 1)))], 413),
])
def test_upload_validation(roots, files, status):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid uploads must never start a process")

    client = TestClient(create_app(*roots, enabled=True, spawn=unexpected))
    assert submit(client, documents=files).status_code == status
    assert not list(roots[0].iterdir())


def test_terminal_only_options_and_untrusted_origin(roots):
    client = TestClient(create_app(*roots, enabled=True, spawn=lambda *a, **k: pytest.fail("Started process")))
    assert submit(client, interactive_intake=True).json()["error"]["code"] == "terminal_input_unsupported"
    assert submit(client, human_checkpoint=True).json()["error"]["code"] == "terminal_input_unsupported"
    assert client.post("/api/runs", headers={"Origin": "https://other.invalid"}).status_code == 403


def test_safe_cli_args_concurrency_and_cancel(roots):
    calls = []
    process = FakeProcess()

    def spawn(args, **kwargs):
        calls.append((args, kwargs))
        kwargs["stdout"].write(b"Document ingestion started\n")
        return process

    client = TestClient(create_app(*roots, enabled=True, spawn=spawn))
    assert submit(client, min_cases=22, max_iters=2, judge_mode="llm",
                  structured_citations=True, runtime_seconds=120, max_llm_calls=50,
                  max_tokens=8000, request_timeout=45).status_code == 202
    try:
        args, kwargs = calls[0]
        assert args[1:5] == ["-u", "-m", "forgeai", "run"]
        assert "--brief=--literal; & should remain one argument" in args
        assert "--judge-llm" in args
        assert args[args.index("--min-cases") + 1] == "22"
        assert args[args.index("--max-runtime-minutes") + 1] == "2.0"
        assert args[args.index("--max-llm-calls") + 1] == "50"
        assert args[args.index("--max-tokens") + 1] == "8000"
        assert args[args.index("--request-timeout") + 1] == "45.0"
        assert kwargs["shell"] is False and kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["env"]["FORGE_STRUCTURED_CITATIONS"] == "1"
        assert (roots[1] / "new-run" / "policy.txt").read_bytes() == b"Policy text"
        assert "Document ingestion" in client.get("/api/runs/new-run/events").json()["output"]["data"]
        assert client.get("/api/runs/new-run/status").json()["can_cancel"] is True
        assert submit(client, "Other Run").json()["error"]["code"] == "factory_busy"
        other_server = TestClient(create_app(*roots, enabled=True, spawn=lambda *a, **k: pytest.fail("Started process")))
        assert submit(other_server, "Other Run").json()["error"]["code"] == "factory_busy"
        assert other_server.get("/api/runs/new-run/status").json()["can_cancel"] is False
        assert client.post("/api/runs/new-run/cancel").status_code == 202
        wait_status(client, "new-run", "cancelled")
        assert process.terminated == 1
        assert submit(client, "New Run").json()["error"]["code"] == "duplicate_run"
    finally:
        if process.poll() is None:
            process.finish(-1)


def test_recent_external_run_blocks_execution_and_cancellation(roots):
    run = roots[0] / "external"
    run.mkdir()
    (run / "events.jsonl").write_text('{"stage":"intake","status":"done"}', encoding="utf-8")
    client = TestClient(create_app(*roots, enabled=True, spawn=lambda *a, **k: pytest.fail("Started process")))
    assert submit(client).json()["error"]["code"] == "external_activity"
    assert client.post("/api/runs/external/cancel").json()["error"]["code"] == "not_cancellable"
    historical = recorded(roots[0], "existing")
    os.utime(historical / "scorecard.json", (1, 1))
    assert submit(client, "Existing").json()["error"]["code"] == "duplicate_run"

def test_legacy_final_uses_latest_retained_iteration(roots):
    run = recorded(roots[0])
    put(run, "scorecard.json", {"pass_rate": 0.75, "iterations": [
        {"iteration": 0, "pass_rate": 0.5},
        {"iteration": 1, "pass_rate": 0.75, "reverted": False},
        {"iteration": 2, "pass_rate": 0.25, "reverted": True},
    ]})
    put(run, "iter_1_results.json", [{"case_id": "q", "answer": "Retained"}])
    put(run, "iter_2_results.json", [{"case_id": "q", "answer": "Reverted"}])
    client = TestClient(create_app(*roots))
    assert client.get("/api/runs/hr_policy/evaluations").json()["final"]["data"][0]["answer"] == "Retained"



def chat_agent(directory, *, structured=False):
    put(directory, "agent.json", {
        "name": "Policy agent", "system_prompt": "Use the saved policy instructions.",
        "retrieval": {"method": "bm25"}, "tools": [], "tool_justification": {},
        "output_contract": {"structured_citations": structured},
    })


@pytest.fixture
def uploaded(roots):
    run = roots[0] / "uploaded"
    run.mkdir()
    put(run, ".api-job.json", {
        "status": "finished", "document_collection": "uploads", "structured_citations": False,
    })
    chat_agent(run)
    docs = roots[1] / run.name
    docs.mkdir(parents=True)
    (docs / "policy.txt").write_text("Employees receive 20 days of annual leave.", encoding="utf-8")
    return run, docs


@pytest.mark.parametrize("mode", ["grounded", "structured", "structured_issue", "refused", "runner_error"])
def test_chat_uses_saved_agent_and_actual_runner(roots, uploaded, monkeypatch, mode):
    from pathlib import Path

    import ollama
    from api.chat_worker import answer

    run, docs = uploaded
    structured = mode.startswith("structured")
    chat_agent(run, structured=structured)
    payloads = []

    def model(self, **kwargs):
        payloads.append(kwargs)
        assert "Use the saved policy instructions." in kwargs["messages"][0]["content"]
        if mode == "runner_error":
            raise RuntimeError("A private transport failure")
        if structured:
            assert "format" in kwargs
            content = json.dumps({"refused": False, "claims": [{
                "text": "Employees receive 20 days of annual leave.",
                "evidence_ids": ["E99" if mode == "structured_issue" else "E1"],
            }]})
        elif mode == "refused":
            content = "I can't answer that from the provided documents."
        else:
            content = "Employees receive 20 days of annual leave. [policy.txt]"
        return {"message": {"content": content}}

    monkeypatch.setattr(ollama.Client, "chat", model)

    def invoke(args, **kwargs):
        assert args[1:4] == ["-B", "-m", "api.chat_worker"]
        assert Path(args[-2]) == run / "agent.json" and Path(args[-1]) == docs
        assert kwargs["shell"] is False and kwargs["timeout"] == 60
        response = answer(args[-2], args[-1], kwargs["input"])
        return subprocess.CompletedProcess(args, 0, json.dumps(response), "")

    client = TestClient(create_app(*roots, enabled=True, chat_run=invoke))
    response = client.post("/api/runs/uploaded/chat", json={"question": "How much annual leave?"})
    assert len(payloads) == 1
    if mode == "runner_error":
        assert response.status_code == 502
        assert "private" not in response.text
        return
    result = response.json()
    assert result["refused"] is (mode == "refused")
    assert result["sources"] == ([] if mode in ("refused", "structured_issue") else ["policy.txt"])
    assert result["retrieved_evidence"][0]["doc_id"] == "policy.txt"
    assert result["latency_ms"] >= 0
    assert result["tool_calls"] == []
    if mode == "structured_issue":
        assert result["validation_issues"][0]["reason"] == "unknown_evidence_id"
    else:
        assert result["validation_issues"] == ([] if structured else None)


@pytest.mark.parametrize(("name", "collection", "files"), [
    ("hr_policy_v4", "hr_policy", ["code_of_conduct.txt", "leave_policy.txt", "travel_expenses.txt"]),
    ("ship_spares", "ship_spares", ["catalogue.csv", "marineparts_terms.txt", "oceantech_nordic_terms.txt"]),
])
def test_historical_document_association_is_verified(roots, tmp_path, name, collection, files):
    from pathlib import Path

    run = recorded(roots[0], name)
    documents = tmp_path / "data" / collection
    documents.mkdir(parents=True)
    for file in files:
        (documents / file).write_text("Fixture evidence", encoding="utf-8")
    chat_agent(run)
    put(run, "evals.json", [{"expected_sources": files}])

    def invoke(args, **kwargs):
        assert Path(args[-1]) == documents
        return subprocess.CompletedProcess(args, 0, '{"answer":"Fixture answer"}', "")

    client = TestClient(create_app(*roots, enabled=True, project=tmp_path, chat_run=invoke))
    assert client.post(f"/api/runs/{name}/chat", json={"question": "Test"}).status_code == 200
    put(run, "evals.json", [{"expected_sources": ["wrong.txt"]}])
    assert client.post(f"/api/runs/{name}/chat", json={"question": "Test"}).json()["error"]["code"] == "documents_unassociated"


def test_chat_rejects_missing_artifacts_and_unverified_associations(roots):
    run = recorded(roots[0], "standalone")
    client = TestClient(create_app(*roots, enabled=True, chat_run=lambda *a, **k: pytest.fail("Runner invoked")))
    url = "/api/runs/standalone/chat"
    assert client.post(url, json={"question": "Test"}).json()["error"]["code"] == "agent_unavailable"
    chat_agent(run)
    (roots[1] / "standalone").mkdir(parents=True)
    assert client.post(url, json={"question": "Test"}).json()["error"]["code"] == "documents_unassociated"
    assert client.post("/api/runs/bad%5Cid/chat", json={"question": "Test"}).status_code == 422
    put(run, ".api-job.json", {"status": "finished"})
    assert client.post(url, json={"question": "Test"}).json()["error"]["code"] == "documents_unavailable"


def test_disabled_chat_and_invalid_questions(roots, uploaded):
    invoke = lambda *a, **k: pytest.fail("Runner invoked")
    read_only = TestClient(create_app(*roots, chat_run=invoke))
    endpoint = "/api/runs/uploaded/chat"
    assert read_only.post(endpoint, json={"question": "Test"}).json()["error"]["code"] == "execution_disabled"
    enabled = TestClient(create_app(*roots, enabled=True, chat_run=invoke))
    for body in ({"question": " "}, {"question": "x" * 2001}, {"question": "Test", "history": []}):
        assert enabled.post(endpoint, json=body).status_code == 422
    assert enabled.post(endpoint, json={"question": "x" * 17000}).status_code == 413


def test_chat_timeout_releases_execution_lock(roots, uploaded):
    def timeout(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    client = TestClient(create_app(*roots, enabled=True, chat_run=timeout))
    for _ in range(2):
        response = client.post("/api/runs/uploaded/chat", json={"question": "Test"})
        assert response.status_code == 504
        assert response.json()["error"]["code"] == "chat_timeout"


def test_chat_blocks_other_chat_and_factory_jobs(roots, uploaded):
    from concurrent.futures import ThreadPoolExecutor

    started = Event()
    release = Event()

    def invoke(args, **kwargs):
        started.set()
        assert release.wait(5)
        return subprocess.CompletedProcess(args, 0, '{"answer":"Fixture answer"}', "")

    app = create_app(*roots, enabled=True, chat_run=invoke,
                     spawn=lambda *a, **k: pytest.fail("Factory launched"))
    endpoint = "/api/runs/uploaded/chat"
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(TestClient(app).post, endpoint, json={"question": "Test"})
        try:
            assert started.wait(5)
            other = TestClient(app)
            assert other.post(endpoint, json={"question": "Test"}).json()["error"]["code"] == "factory_busy"
            assert submit(other).json()["error"]["code"] == "factory_busy"
        finally:
            release.set()
        assert first.result().status_code == 200


def test_chat_blocks_on_recent_external_cli_activity(roots, uploaded):
    run = roots[0] / "cli-active"
    run.mkdir()
    (run / "events.jsonl").write_text('{"stage":"intake","status":"done"}', encoding="utf-8")
    client = TestClient(create_app(*roots, enabled=True, chat_run=lambda *a, **k: pytest.fail("Runner invoked")))
    assert client.post("/api/runs/uploaded/chat", json={"question": "Test"}).json()["error"]["code"] == "external_activity"


def test_new_upload_saves_chat_association_and_citation_mode(roots):
    process = FakeProcess()
    client = TestClient(create_app(*roots, enabled=True, spawn=lambda *a, **k: process))
    assert submit(client, structured_citations=True).status_code == 202
    run = roots[0] / "new-run"
    process.finish(0)
    wait_status(client, "new-run", "incomplete")
    chat_agent(run)
    record = json.loads((run / ".api-job.json").read_bytes())
    assert record["structured_citations"] is True and record["document_collection"] == "uploads"
    assert record["document_names"] == ["policy.txt"]

    def invoke(args, **kwargs):
        assert kwargs["env"]["FORGE_STRUCTURED_CITATIONS"] == "1"
        return subprocess.CompletedProcess(args, 0, '{"answer":"Fixture answer"}', "")

    chat_client = TestClient(create_app(*roots, enabled=True, chat_run=invoke))
    endpoint = "/api/runs/new-run/chat"
    assert chat_client.post(endpoint, json={"question": "Test"}).status_code == 200
    (roots[1] / "new-run" / "policy.txt").unlink()
    (roots[1] / "new-run" / "other.txt").write_text("Unassociated", encoding="utf-8")
    assert chat_client.post(endpoint, json={"question": "Test"}).json()["error"]["code"] == "documents_unavailable"
