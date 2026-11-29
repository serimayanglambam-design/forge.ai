import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from forgeai import cli, evalgen, evalqa, generator, groundability, intake, optimizer
from forgeai.loader import Doc
from forgeai.pipeline import run_factory
from forgeai.report import write_report
from forgeai.schemas import (
    AgentDefinition,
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
    ) -> tuple[AgentDefinition, list[Any]]:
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


def test_cli_help_works() -> None:
    result = CliRunner().invoke(cli.app, ["--help"])

    assert result.exit_code == 0
    assert "run" in result.stdout
    assert "chat" in result.stdout
