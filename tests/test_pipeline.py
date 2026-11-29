import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from forgeai import (
    cli,
    evalgen,
    evalqa,
    generator,
    groundability,
    intake,
    loader,
    optimizer,
)
from forgeai import llm
from forgeai.llm import current_budget
from forgeai.loader import Doc
from forgeai.pipeline import run_factory
from forgeai.report import write_report
from forgeai.schemas import (
    AgentDefinition,
    DroppedCase,
    EvalCase,
    EvalQAReport,
    OutputContract,
    Requirements,
    RetrievalConfig,
)


def _requirements() -> Requirements:
    return Requirements(
        scope="Answer questions from the supplied records.",
        audience="General users",
        tone="Clear",
        must_answer_topics=["Explain the record contents"],
        must_refuse_topics=["Unsupported requests"],
    )


def _definition() -> AgentDefinition:
    return AgentDefinition(
        name="Records assistant",
        system_prompt="Use only supplied passages.",
        retrieval=RetrievalConfig(method="bm25", chunk_size=700, top_k=5),
        tools=[],
        tool_justification={},
        output_contract=OutputContract(),
    )


def _case() -> EvalCase:
    return EvalCase(
        id="case-1",
        category="answerable",
        question="What details are stated in the records?",
        expected_sources=["records.txt"],
        expected_key_facts=["representative details"],
    )


def _install_checkpoint_stages(
    monkeypatch: Any,
    optimizer_calls: list[bool],
    root: Path,
    stage_calls: dict[str, int] | None = None,
) -> Path:
    docs_path = root / "checkpoint-docs"
    docs_path.mkdir()
    (docs_path / "records.txt").write_text(
        "A representative document passage with useful details.",
        encoding="utf-8",
    )
    requirements = _requirements().model_copy(
        update={
            "unsupported_topics": ["Unsupported detail"],
            "groundability_notes": (
                "Uncertain groundability: unclear support. "
                "UNCERTAIN: evidence is inconclusive."
            ),
        }
    )

    def fake_intake(*args: Any, **kwargs: Any) -> Requirements:
        if stage_calls is not None:
            stage_calls["intake"] = stage_calls.get("intake", 0) + 1
        return requirements

    monkeypatch.setattr(intake, "run_intake", fake_intake)
    monkeypatch.setattr(
        groundability,
        "check_groundability",
        lambda value, docs, chunks: value,
    )
    def fake_generate_agent(*args: Any, **kwargs: Any) -> AgentDefinition:
        if stage_calls is not None:
            stage_calls["agent"] = stage_calls.get("agent", 0) + 1
        return _definition()

    monkeypatch.setattr(generator, "generate_agent", fake_generate_agent)
    cases = [
        _case().model_copy(update={"id": f"case-{index}", "question": f"Record question {index}?"})
        for index in range(20)
    ]
    generated_report = EvalQAReport(
        generated=21,
        kept=20,
        dropped=[DroppedCase(case_id="dropped-1", reason="uncertain",
                             detail="Evidence could not be verified.")],
        kept_by_category={"answerable": 20},
        dropped_by_reason={"uncertain": 1},
        rounds_used=1,
        target_met=True,
    )
    filtered_report = EvalQAReport(
        generated=1,
        kept=1,
        dropped=[],
        kept_by_category={"answerable": 1},
        dropped_by_reason={},
        rounds_used=1,
        target_met=True,
    )

    def fake_generate_until(*args: Any, **kwargs: Any) -> tuple[
        list[EvalCase],
        dict[str, list[str]],
        EvalQAReport,
    ]:
        if stage_calls is not None:
            stage_calls["evaluations"] = stage_calls.get("evaluations", 0) + 1
        return (
            cases,
            {case.id: ["representative details"] for case in cases},
            generated_report,
        )

    monkeypatch.setattr(evalgen, "generate_until", fake_generate_until)

    def fake_qa_filter(
        cases: list[EvalCase],
        provenance: dict[str, list[str]],
        chunks: list[Any],
    ) -> tuple[list[EvalCase], EvalQAReport]:
        if stage_calls is not None:
            stage_calls["qa_filter"] = stage_calls.get("qa_filter", 0) + 1
        return cases, filtered_report

    monkeypatch.setattr(evalqa, "qa_filter", fake_qa_filter)

    def fake_optimize(*args: Any, **kwargs: Any) -> tuple[AgentDefinition, list[Any]]:
        optimizer_calls.append(True)
        return _definition(), []

    monkeypatch.setattr(optimizer, "optimize", fake_optimize)
    return docs_path


def test_run_factory_writes_events_and_reports_when_a_stage_fails(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    docs_path = tmp_path / "docs"
    docs_path.mkdir()
    (docs_path / "records.txt").write_text(
        "A representative document passage with useful details.",
        encoding="utf-8",
    )
    out_path = tmp_path / "run"

    monkeypatch.setattr(intake, "run_intake", lambda *args, **kwargs: _requirements())
    monkeypatch.setattr(
        groundability,
        "check_groundability",
        lambda requirements, docs, chunks: requirements,
    )
    generator_arguments: dict[str, object] = {}

    def failed_generator(
        requirements: Requirements,
        docs: list[Doc],
        name: str,
        brief: str,
    ) -> AgentDefinition:
        generator_arguments.update({"name": name, "brief": brief})
        raise RuntimeError("mock generator failure")

    monkeypatch.setattr(generator, "generate_agent", failed_generator)
    test_case = _case()
    qa_report = EvalQAReport(
        generated=1,
        kept=1,
        dropped=[],
        kept_by_category={"answerable": 1},
        dropped_by_reason={},
        rounds_used=1,
        target_met=False,
    )

    def fake_generate_until(
        docs: list[Doc],
        requirements: Requirements,
        min_kept: int,
    ) -> tuple[list[EvalCase], dict[str, list[str]], EvalQAReport]:
        return [test_case], {test_case.id: ["representative details"]}, qa_report

    monkeypatch.setattr(evalgen, "generate_until", fake_generate_until)
    monkeypatch.setattr(
        evalqa,
        "qa_filter",
        lambda cases, provenance, chunks: (cases, qa_report),
    )

    def fake_optimize(
        definition: AgentDefinition,
        cases: list[EvalCase],
        docs_dir: str,
        out_dir: str,
        max_iters: int,
        use_llm_judge: bool,
        requirements: Requirements | None = None,
    ) -> tuple[AgentDefinition, list[Any]]:
        assert use_llm_judge is True
        assert requirements is not None
        return definition, []

    monkeypatch.setattr(optimizer, "optimize", fake_optimize)

    result = run_factory(
        brief="Build a records assistant.",
        docs_dir=str(docs_path),
        out_dir=str(out_path),
        min_cases=1,
    )

    events = [
        json.loads(line)
        for line in (out_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    generator_event = next(event for event in events if event["stage"] == "generate agent")

    assert generator_event["status"] == "error"
    assert "mock generator failure" in generator_event["error"]
    assert (out_path / "requirements_initial.json").is_file()
    assert (out_path / "requirements.json").is_file()
    saved_requirements = json.loads(
        (out_path / "requirements.json").read_text(encoding="utf-8")
    )
    assert saved_requirements["groundability_notes"]
    assert (out_path / "agent_v1.json").is_file()
    saved_agent = json.loads((out_path / "agent_v1.json").read_text(encoding="utf-8"))
    assert saved_agent["name"] == "answer_questions_from_the_supplied_records"
    assert generator_arguments == {
        "name": "answer_questions_from_the_supplied_records",
        "brief": "Build a records assistant.",
    }
    assert (out_path / "evals_raw.json").is_file()
    assert (out_path / "provenance.json").is_file()
    assert (out_path / "evals.json").is_file()
    assert (out_path / "eval_qa_report.json").is_file()
    assert (out_path / "agent.json").is_file()
    assert (out_path / "report.md").is_file()
    assert (out_path / "scorecard.json").is_file()
    assert result["eval_cases_kept"] == 1
    assert result["run_status"] == "incomplete"
    status = json.loads((out_path / "run_status.json").read_text())
    assert status["suite_ready"] is False
    assert status["evaluation_execution_status"] == "not_started"
    scorecard = json.loads((out_path / "scorecard.json").read_text())
    assert scorecard["pass_rate"] is None
    assert not (out_path / "iter_0_results.json").exists()


def test_report_includes_failures_and_suspicion_for_perfect_scores(
    tmp_path: Path,
) -> None:
    (tmp_path / "brief.txt").write_text("Build an assistant.", encoding="utf-8")
    (tmp_path / "requirements.json").write_text(
        json.dumps(
            {
                "scope": "Answer from provided records.",
                "audience": "General users",
                "tone": "Clear",
                "must_answer_topics": ["Explain records"],
                "must_refuse_topics": [],
                "unsupported_topics": ["Missing topics"],
                "groundability_notes": "One topic was flagged.",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "agent.json").write_text(
        json.dumps(
            {
                "tools": [],
                "tool_justification": {
                    "dropped:get_weather": "Dropped because no weather need was found."
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "eval_qa_report.json").write_text(
        json.dumps(
            {
                "generated": 2,
                "kept": 2,
                "target_met": True,
                "dropped_by_reason": {},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "evals.json").write_text("[]", encoding="utf-8")
    (tmp_path / "evals_raw.json").write_text("[]", encoding="utf-8")
    (tmp_path / "iter_0_results.json").write_text(
        json.dumps(
            [
                {
                    "passed": True,
                    "category": "answerable",
                    "failure_category": None,
                }
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "changes_log.json").write_text(
        json.dumps(
            [
                {
                    "iteration": 0,
                    "score_after": 1.0,
                    "total_cases": 1,
                    "reverted": False,
                    "change": None,
                    "failures_before": {},
                    "failures_after": {},
                }
            ]
        ),
        encoding="utf-8",
    )

    write_report(tmp_path)

    report_text = (tmp_path / "report.md").read_text(encoding="utf-8")
    scorecard = json.loads((tmp_path / "scorecard.json").read_text(encoding="utf-8"))
    assert "What still fails and why" in report_text
    assert "Any 100% result should be treated with suspicion" in report_text
    assert "dropped:get_weather" not in report_text
    assert "get_weather: Dropped because no weather need was found." in report_text
    assert scorecard["pass_rate"] == 1.0


def test_report_lists_each_still_failing_case_with_reason(tmp_path: Path) -> None:
    (tmp_path / "iter_0_results.json").write_text(
        json.dumps(
            [
                {
                    "case_id": "miss-1",
                    "passed": False,
                    "question": "Which details were not retrieved?",
                    "failure_category": "retrieval_miss",
                    "notes": "The expected source was not retrieved.",
                },
                {
                    "case_id": "hallucination-1",
                    "passed": False,
                    "question": "What unsupported value was given?",
                    "failure_category": "hallucination",
                    "notes": "The answer contains an unsupported number.",
                },
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "changes_log.json").write_text(
        json.dumps(
            [
                {
                    "iteration": 0,
                    "score_after": 0.0,
                    "total_cases": 2,
                    "reverted": False,
                    "change": None,
                    "failures_before": {
                        "retrieval_miss": 1,
                        "hallucination": 1,
                    },
                    "failures_after": {
                        "retrieval_miss": 1,
                        "hallucination": 1,
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    write_report(tmp_path)

    report_text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Which details were not retrieved?" in report_text
    assert "The expected source was not retrieved." in report_text
    assert "What unsupported value was given?" in report_text
    assert "The answer contains an unsupported number." in report_text


def test_report_separates_optimization_and_llm_quality_scores(
    tmp_path: Path,
) -> None:
    (tmp_path / "brief.txt").write_text("Build an assistant.", encoding="utf-8")
    (tmp_path / "iter_0_results.json").write_text(
        json.dumps([{"case_id": "base", "passed": True}]),
        encoding="utf-8",
    )
    (tmp_path / "iter_1_results.json").write_text(
        json.dumps([{"case_id": "candidate", "passed": True}]),
        encoding="utf-8",
    )
    (tmp_path / "changes_log.json").write_text(
        json.dumps(
            [
                {"iteration": 0, "score_after": 1.0, "total_cases": 1},
                {
                    "iteration": 1,
                    "score_after": 1.0,
                    "total_cases": 1,
                    "reverted": False,
                    "change": {
                        "field_changed": "system_prompt",
                        "old_value": "old",
                        "new_value": "new",
                    },
                },
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "baseline_quality_results.json").write_text(
        json.dumps([{"case_id": "base", "passed": True}]),
        encoding="utf-8",
    )
    (tmp_path / "final_results.json").write_text(
        json.dumps(
            [
                {
                    "case_id": "candidate",
                    "passed": False,
                    "failure_category": "hallucination",
                    "notes": "The answer contains an unsupported claim.",
                }
            ]
        ),
        encoding="utf-8",
    )
    scores = {
        "optimization_judge_mode": "deterministic",
        "baseline_optimization_score": 0.8,
        "final_optimization_score": 0.9,
        "baseline_deterministic_score": 0.8,
        "final_deterministic_score": 0.9,
        "baseline_llm_grounded_quality_score": 0.7,
        "final_llm_grounded_quality_score": 0.6,
    }
    (tmp_path / "evaluation_scores.json").write_text(
        json.dumps(scores),
        encoding="utf-8",
    )

    write_report(tmp_path)

    report_text = (tmp_path / "report.md").read_text(encoding="utf-8")
    scorecard = json.loads((tmp_path / "scorecard.json").read_text(encoding="utf-8"))
    assert "Optimization score (deterministic)" in report_text
    assert "Baseline LLM-grounded quality score: 70.0%" in report_text
    assert "Final LLM-grounded quality score: 60.0%" in report_text
    assert scorecard["pass_rate"] == 0.0
    assert scorecard["evaluation_scores"] == scores


def test_cli_help_works() -> None:
    result = CliRunner().invoke(cli.app, ["run", "--help"])

    assert result.exit_code == 0
    assert "--judge-llm" in result.stdout
    assert "--no-judge-llm" in result.stdout
    assert "--max-llm-calls" in result.stdout
    assert "--max-runtime-" in result.stdout
    assert "--max-tokens" in result.stdout
    assert "--request-time" in result.stdout


def test_cli_can_disable_optimizer_llm_judging(
    monkeypatch: Any,
) -> None:
    received: dict[str, Any] = {}

    def fake_run_factory(**kwargs: Any) -> dict[str, Any]:
        received.update(kwargs)
        return {"out_dir": kwargs["out_dir"]}

    monkeypatch.setattr(cli.pipeline, "run_factory", fake_run_factory)
    result = CliRunner().invoke(
        cli.app,
        [
            "run",
            "--brief",
            "Build an assistant.",
            "--docs",
            "docs",
            "--out",
            "run",
            "--no-judge-llm",
            "--max-runtime-minutes",
            "1.5",
            "--max-llm-calls",
            "12",
            "--max-tokens",
            "900",
            "--request-timeout",
            "30",
        ],
    )

    assert result.exit_code == 0
    assert received["judge_llm"] is False
    assert received["max_runtime_minutes"] == 1.5
    assert received["max_llm_calls"] == 12
    assert received["max_tokens"] == 900
    assert received["request_timeout"] == 30


def test_cli_can_enable_human_checkpoint(monkeypatch: Any) -> None:
    received: dict[str, Any] = {}
    monkeypatch.setattr(
        cli.pipeline,
        "run_factory",
        lambda **kwargs: received.update(kwargs) or {"out_dir": kwargs["out_dir"]},
    )

    result = CliRunner().invoke(
        cli.app,
        [
            "run",
            "--brief",
            "Build an assistant.",
            "--docs",
            "docs",
            "--out",
            "run",
            "--human-checkpoint",
        ],
    )

    assert result.exit_code == 0
    assert received["human_checkpoint"] is True


def test_human_checkpoint_approval_continues_without_regeneration(
    tmp_path: Path,
    monkeypatch: Any,
    capsys: Any,
) -> None:
    optimizer_calls: list[bool] = []
    stage_calls: dict[str, int] = {}
    docs_path = _install_checkpoint_stages(
        monkeypatch,
        optimizer_calls,
        tmp_path,
        stage_calls,
    )
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    out_path = tmp_path / "approved-run"

    result = run_factory(
        brief="Build a records assistant.",
        docs_dir=str(docs_path),
        out_dir=str(out_path),
        min_cases=2,
        max_iters=0,
        human_checkpoint=True,
    )

    captured = capsys.readouterr().out
    event = next(
        json.loads(line)
        for line in (out_path / "events.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if json.loads(line).get("stage") == "human_checkpoint"
    )
    assert result["run_status"] == "completed"
    assert optimizer_calls == [True]
    assert stage_calls == {"intake": 1, "agent": 1, "evaluations": 1}
    assert "User brief:\nBuild a records assistant." in captured
    assert "Must-answer topics:" in captured
    assert "Unsupported topics:" in captured
    assert "Uncertain topics:" in captured
    assert "Selected tools: None" in captured
    assert "Agent definition:" in captured
    assert "Evaluation cases: 20; categories: answerable: 20" in captured
    assert "uncertain: 1 case(s) dropped" in captured
    assert "Configured resource budgets:" in captured
    assert event["decision"] == "approved"
    assert event["decision_timestamp"]
    assert "counts against the configured runtime budget" in event[
        "runtime_budget_behavior"
    ]
    assert (out_path / "agent_v1.json").is_file()
    assert (out_path / "evals.json").is_file()


def test_human_checkpoint_rejection_preserves_artifacts_and_skips_evaluation(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    optimizer_calls: list[bool] = []
    docs_path = _install_checkpoint_stages(monkeypatch, optimizer_calls, tmp_path)
    responses = iter(["no", "Needs a requirements revision."])
    monkeypatch.setattr("builtins.input", lambda prompt: next(responses))
    out_path = tmp_path / "rejected-run"

    result = run_factory(
        brief="Build a records assistant.",
        docs_dir=str(docs_path),
        out_dir=str(out_path),
        min_cases=2,
        human_checkpoint=True,
    )

    status = json.loads((out_path / "run_status.json").read_text())
    scorecard = json.loads((out_path / "scorecard.json").read_text())
    events = [
        json.loads(line)
        for line in (out_path / "events.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    checkpoint_event = next(
        event for event in events if event.get("stage") == "human_checkpoint"
    )
    report_text = (out_path / "report.md").read_text(encoding="utf-8")

    assert result["run_status"] == "stopped_by_human"
    assert optimizer_calls == []
    assert status["status"] == "stopped_by_human"
    assert status["human_checkpoint"]["decision"] == "rejected"
    assert (
        checkpoint_event["rejection_reason"]
        == "Needs a requirements revision."
    )
    assert checkpoint_event["decision_timestamp"]
    assert scorecard["status"] == "stopped_by_human"
    assert scorecard["pass_rate"] is None
    assert scorecard["human_checkpoint"]["decision"] == "rejected"
    assert "stopped by human decision" in report_text
    assert "Generated artifacts were preserved" in report_text
    assert "Needs a requirements revision." in report_text
    for artifact in (
        "requirements_initial.json",
        "requirements.json",
        "agent_v1.json",
        "evals_raw.json",
        "evals.json",
        "eval_qa_report.json",
    ):
        assert (out_path / artifact).is_file()
    assert not (out_path / "iter_0_results.json").exists()
    assert not (out_path / "agent.json").exists()


@pytest.mark.parametrize(
    ("input_error", "responses", "expected_reason"),
    [
        (None, ["maybe", "later", "nope"], "No valid approval response"),
        (EOFError, [], "EOF while awaiting approval"),
        (KeyboardInterrupt, [], "Interrupted while awaiting approval"),
    ],
)
def test_human_checkpoint_never_approves_invalid_or_interrupted_input(
    tmp_path: Path,
    monkeypatch: Any,
    input_error: type[BaseException] | None,
    responses: list[str],
    expected_reason: str,
) -> None:
    optimizer_calls: list[bool] = []
    docs_path = _install_checkpoint_stages(monkeypatch, optimizer_calls, tmp_path)
    response_iter = iter(responses)

    def fake_input(prompt: str) -> str:
        if input_error is not None:
            raise input_error()
        return next(response_iter)

    monkeypatch.setattr("builtins.input", fake_input)
    out_path = tmp_path / "rejected-input"

    result = run_factory(
        brief="Build a records assistant.",
        docs_dir=str(docs_path),
        out_dir=str(out_path),
        min_cases=2,
        human_checkpoint=True,
    )

    assert result["run_status"] == "stopped_by_human"
    assert optimizer_calls == []
    event = next(
        json.loads(line)
        for line in (out_path / "events.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if json.loads(line).get("stage") == "human_checkpoint"
    )
    assert event["decision"] == "rejected"
    assert expected_reason in event["rejection_reason"]


def test_checkpoint_is_unattended_by_default(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    optimizer_calls: list[bool] = []
    docs_path = _install_checkpoint_stages(monkeypatch, optimizer_calls, tmp_path)

    def fail_if_prompted(prompt: str) -> str:
        raise AssertionError("Default pipeline execution must not request approval")

    monkeypatch.setattr("builtins.input", fail_if_prompted)
    out_path = tmp_path / "unattended-run"

    result = run_factory(
        brief="Build a records assistant.",
        docs_dir=str(docs_path),
        out_dir=str(out_path),
        min_cases=1,
        max_iters=0,
    )

    assert result["run_status"] == "completed"
    assert optimizer_calls == [True]
    events = [
        json.loads(line)
        for line in (out_path / "events.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert not any(event.get("stage") == "human_checkpoint" for event in events)


def test_checkpoint_waiting_counts_against_runtime_budget(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    optimizer_calls: list[bool] = []
    docs_path = _install_checkpoint_stages(monkeypatch, optimizer_calls, tmp_path)
    clock = [0.0]
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock[0])

    def approve_after_budget_expiry(prompt: str) -> str:
        clock[0] = 1.0
        return "yes"

    monkeypatch.setattr("builtins.input", approve_after_budget_expiry)
    out_path = tmp_path / "checkpoint-budget-run"

    result = run_factory(
        brief="Build a records assistant.",
        docs_dir=str(docs_path),
        out_dir=str(out_path),
        min_cases=1,
        max_runtime_minutes=0.01,
        human_checkpoint=True,
    )

    usage = json.loads((out_path / "resource_usage.json").read_text())
    events = [
        json.loads(line)
        for line in (out_path / "events.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    checkpoint_event = next(
        event for event in events if event.get("stage") == "human_checkpoint"
    )
    assert result["run_status"] == "incomplete"
    assert optimizer_calls == []
    assert checkpoint_event["decision"] == "approved"
    assert usage["budget_exhausted"] is True
    assert usage["exhaustion_reason"] == "maximum runtime exceeded"
    assert usage["elapsed_seconds"] >= 1.0


def test_pipeline_reports_budget_exhaustion_as_incomplete(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    docs_path = tmp_path / "docs"
    docs_path.mkdir()
    (docs_path / "records.txt").write_text(
        "A record with some useful information.",
        encoding="utf-8",
    )
    out_path = tmp_path / "budget-run"

    def exhaust_during_intake(*args: Any, **kwargs: Any) -> Requirements:
        budget = current_budget()
        assert budget is not None
        reservation = budget.begin_request("mocked intake request")
        budget.finish_request(
            reservation,
            success=True,
            response={
                "message": {"content": "ok"},
                "prompt_eval_count": 2,
                "eval_count": 3,
            },
        )
        budget.begin_request("request blocked by max_llm_calls")
        return _requirements()

    monkeypatch.setattr(intake, "run_intake", exhaust_during_intake)

    result = run_factory(
        brief="Build a records assistant.",
        docs_dir=str(docs_path),
        out_dir=str(out_path),
        max_llm_calls=1,
    )

    usage = json.loads((out_path / "resource_usage.json").read_text())
    scorecard = json.loads((out_path / "scorecard.json").read_text())
    report_text = (out_path / "report.md").read_text(encoding="utf-8")
    events = [
        json.loads(line)
        for line in (out_path / "events.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert result["run_status"] == "incomplete"
    assert usage["total_requests"] == 1
    assert usage["actual_tokens"] == 5
    assert usage["budget_exhausted"] is True
    assert scorecard["status"] == "incomplete"
    assert scorecard["pass_rate"] is None
    assert "The run is incomplete; no pass rate is reported." in report_text
    assert "Total LLM requests: 1" in report_text
    assert "Limits: requests=1" in report_text
    assert scorecard["resource_usage"]["actual_tokens"] == 5
    assert any(event.get("stage") == "resource_budget" for event in events)
    assert not (out_path / "agent.json").exists()


def test_pipeline_stops_at_runtime_budget_before_intake(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    clock = [0.0]
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock[0])

    def slow_document_load(docs_dir: str) -> list[Any]:
        clock[0] = 2.0
        return []

    monkeypatch.setattr(loader, "load_folder", slow_document_load)
    monkeypatch.setattr(loader, "chunk_all", lambda *args, **kwargs: [])
    intake_called = False

    def fail_if_intake_called(*args: Any, **kwargs: Any) -> Requirements:
        nonlocal intake_called
        intake_called = True
        return _requirements()

    monkeypatch.setattr(intake, "run_intake", fail_if_intake_called)
    out_path = tmp_path / "runtime-run"

    result = run_factory(
        brief="Build a records assistant.",
        docs_dir="unused",
        out_dir=str(out_path),
        max_runtime_minutes=0.01,
    )

    usage = json.loads((out_path / "resource_usage.json").read_text())
    assert result["run_status"] == "incomplete"
    assert intake_called is False
    assert usage["total_requests"] == 0
    assert usage["budget_exhausted"] is True
    assert usage["exhaustion_reason"] == "maximum runtime exceeded"



def test_report_keeps_hybrid_policy_separate_from_llm_grounded_quality(tmp_path):
    scores = {
        "optimization_judge_mode": "deterministic",
        "optimization_evaluation_complete": True,
        "quality_evaluation_complete": True,
        "final_quality_mode": "hybrid_policy",
        "final_llm_grounded_quality_score": None,
        "final_hybrid_policy_score": 0.5,
        "final_grounding_coverage": {"llm": 1, "deterministic": 1, "skipped": 0, "execution_error": 0},
    }
    (tmp_path / "evaluation_scores.json").write_text(json.dumps(scores), encoding="utf-8")
    (tmp_path / "final_results.json").write_text(json.dumps([{"passed": True}, {"passed": False}]), encoding="utf-8")
    write_report(tmp_path)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    card = json.loads((tmp_path / "scorecard.json").read_text(encoding="utf-8"))
    assert "Final hybrid-policy score: 50.0%" in text
    assert "Final grounding coverage: llm 1, deterministic 1, skipped 0, execution error 0" in text
    assert "Final LLM-grounded quality score: unavailable" in text
    assert card["pass_rate_type"] == "hybrid_policy"
    assert card["pass_rate"] == 0.5
