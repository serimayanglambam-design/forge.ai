import json
from pathlib import Path
from typing import Any, Literal

import pytest

from forgeai import generator, groundability, intake
from forgeai.loader import Chunk, Doc
from forgeai.schemas import (
    GeneratedAgent,
    Questions,
    Requirements,
    TopicCheck,
)


def _requirements(**updates: Any) -> Requirements:
    values: dict[str, Any] = {
        "scope": "Answer questions using the supplied records.",
        "audience": "General users",
        "tone": "Clear and concise",
        "must_answer_topics": ["Explain the record contents"],
        "must_refuse_topics": ["Requests outside the stated scope"],
    }
    values.update(updates)
    return Requirements(**values)


def _doc(
    doc_id: str = "records.txt",
    kind: Literal["pdf", "text", "csv"] = "text",
) -> Doc:
    return Doc(
        doc_id=doc_id,
        kind=kind,
        text="A representative document passage with useful details.",
        path=doc_id,
    )


def test_intake_caps_questions_and_noninteractive_mode_never_prompts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    questions_call: dict[str, object] = {}
    requirements_call: dict[str, object] = {}

    def fake_call_json(
        prompt_file: str,
        variables: dict[str, object],
        schema: type[Any],
    ) -> Questions | Requirements:
        if prompt_file == "intake_questions.md":
            questions_call.update(variables)
            assert schema is Questions
            return Questions(
                questions=[f"Clarifying question {index}?" for index in range(8)]
            )
        requirements_call.update(variables)
        assert prompt_file == "intake_requirements.md"
        assert schema is Requirements
        return _requirements()

    def unexpected_input(*args: object, **kwargs: object) -> str:
        raise AssertionError("Non-interactive intake must not prompt for input")

    monkeypatch.setattr(intake, "call_json", fake_call_json)
    monkeypatch.setattr("builtins.input", unexpected_input)

    result = intake.run_intake(
        "Build an assistant for these records.",
        [_doc()],
        interactive=False,
        max_questions=20,
        out_dir=str(tmp_path),
    )

    assert result.scope == "Answer questions using the supplied records."
    assert questions_call["max_questions"] == 5
    assert set(questions_call) == {"brief", "doc_overview", "max_questions"}
    assert set(requirements_call) == {"brief", "doc_overview", "qa"}
    assert len(json.loads((tmp_path / "intake_qa.json").read_text())["questions"]) == 5
    assert "(not answered; use sensible defaults)" in requirements_call["qa"]


def test_generator_drops_weather_and_csv_tools_when_not_applicable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_variables: dict[str, object] = {}

    def fake_call_json(
        prompt_file: str,
        variables: dict[str, object],
        schema: type[Any],
    ) -> GeneratedAgent:
        assert prompt_file == "generator_system.md"
        assert schema is GeneratedAgent
        call_variables.update(variables)
        return GeneratedAgent(
            system_prompt="Use the supplied passages and refuse unsupported requests.",
            tools=["get_weather", "csv_lookup", "unknown_tool"],
            tool_justification={
                "get_weather": "The model requested weather.",
                "csv_lookup": "The model requested CSV search.",
            },
        )

    monkeypatch.setattr(generator, "call_json", fake_call_json)
    result = generator.generate_agent(
        _requirements(),
        [_doc()],
        name="Records assistant",
    )

    assert result.tools == []
    assert "weather" in call_variables["tool_list"]
    assert result.tool_justification["dropped:get_weather"].startswith("Dropped:")
    assert result.tool_justification["dropped:csv_lookup"].startswith("Dropped:")
    assert "dropped:unknown_tool" in result.tool_justification
    assert result.retrieval.chunk_size == 700
    assert result.retrieval.chunk_overlap == 100
    assert result.retrieval.top_k == 5
    assert result.retrieval.method == "hybrid"


def test_generator_uses_csv_retrieval_size_and_csv_tool_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_call_json(
        prompt_file: str,
        variables: dict[str, object],
        schema: type[Any],
    ) -> GeneratedAgent:
        return GeneratedAgent(
            system_prompt="Use supplied passages.",
            tools=["csv_lookup"],
            tool_justification={"csv_lookup": "Search the provided table."},
        )

    monkeypatch.setattr(generator, "call_json", fake_call_json)
    result = generator.generate_agent(
        _requirements(),
        [_doc("records.csv", "csv")],
        name="Records assistant",
    )

    assert result.tools == ["csv_lookup"]
    assert result.retrieval.chunk_size == 600


def test_generator_tool_guards_use_only_brief_and_answer_topics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_call_json(
        prompt_file: str,
        variables: dict[str, object],
        schema: type[Any],
    ) -> GeneratedAgent:
        return GeneratedAgent(
            system_prompt="Use supplied passages.",
            tools=["get_weather", "calculator", "current_date"],
            tool_justification={
                "get_weather": "Check weather conditions for the requested location.",
                "calculator": "Calculate totals from listed quantities.",
                "current_date": "Check the current date for deadlines.",
            },
        )

    monkeypatch.setattr(generator, "call_json", fake_call_json)
    requirements = _requirements(
        scope="Give a clear answer.",
        tone="Discuss weather, calculations, and deadlines warmly.",
        must_answer_topics=["Explain the record contents"],
        must_refuse_topics=["weather forecast"],
        groundability_notes="Calculations and today's date are not covered.",
    )

    result = generator.generate_agent(
        requirements,
        [_doc()],
        name="records_assistant",
        brief="Summarize the records.",
    )

    assert result.tools == []
    assert "dropped:get_weather" in result.tool_justification
    assert "dropped:calculator" in result.tool_justification
    assert "dropped:current_date" in result.tool_justification


def test_current_date_guard_requires_a_specific_whole_word_trigger() -> None:
    requirements = _requirements(
        must_answer_topics=["Explain dates mentioned in the records"],
    )
    assert (
        generator._tool_disallow_reason(
            "current_date",
            generator._tool_guard_text("", requirements),
            [_doc()],
        )
        is not None
    )

    assert (
        generator._tool_disallow_reason(
            "current_date",
            generator._tool_guard_text(
                "Tell me how long until the due date.", requirements
            ),
            [_doc()],
        )
        is None
    )


def test_generator_drops_tools_with_generic_justifications(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_call_json(
        prompt_file: str,
        variables: dict[str, object],
        schema: type[Any],
    ) -> GeneratedAgent:
        return GeneratedAgent(
            system_prompt="Use supplied passages.",
            tools=["calculator"],
            tool_justification={"calculator": "Useful for assistant needs."},
        )

    monkeypatch.setattr(generator, "call_json", fake_call_json)
    result = generator.generate_agent(
        _requirements(must_answer_topics=["Calculate listed totals"]),
        [_doc()],
        name="records_assistant",
    )

    assert result.tools == []
    assert "generic or missing" in result.tool_justification["dropped:calculator"]


def test_groundability_moves_unsupported_topic_to_refusal_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_call_json(
        prompt_file: str,
        variables: dict[str, str],
        schema: type[TopicCheck],
    ) -> TopicCheck:
        assert prompt_file == "groundability_topic.md"
        assert set(variables) == {"topic", "excerpts"}
        assert schema is TopicCheck
        return TopicCheck(
            supported=False,
            evidence="The schedule changes every Monday.",
            reason="The excerpts do not give enough information.",
        )

    monkeypatch.setattr(groundability, "call_json", fake_call_json)
    requirements = _requirements(must_answer_topics=["schedule changes"])
    doc = _doc()
    chunks = [
        Chunk(
            chunk_id="records.txt::0",
            doc_id="records.txt",
            text="The schedule changes every Monday.",
        )
    ]

    result = groundability.check_groundability(requirements, [doc], chunks)

    assert result.must_answer_topics == []
    assert result.unsupported_topics == ["schedule changes"]
    assert "schedule changes" in result.must_refuse_topics
    assert "The schedule changes every Monday." in result.groundability_notes
    assert requirements.must_answer_topics == ["schedule changes"]


def test_groundability_deterministic_precheck_skips_llm_for_no_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_call(*args: object, **kwargs: object) -> TopicCheck:
        raise AssertionError("A topic with no retrieval overlap should skip the LLM")

    monkeypatch.setattr(groundability, "call_json", unexpected_call)
    requirements = _requirements(must_answer_topics=["unrelated terminology"])
    chunks = [
        Chunk(
            chunk_id="records.txt::0",
            doc_id="records.txt",
            text="The supplied material contains several distinct details.",
        )
    ]

    result = groundability.check_groundability(requirements, [_doc()], chunks)

    assert result.must_answer_topics == []
    assert result.unsupported_topics == ["unrelated terminology"]


def test_intake_requirements_prompt_sets_document_grounded_constraints() -> None:
    prompt = (
        Path(__file__).resolve().parents[1]
        / "forgeai"
        / "prompts"
        / "intake_requirements.md"
    ).read_text(encoding="utf-8-sig")

    assert "one sentence stating what questions" in prompt
    assert "5 to 8 specific topics taken from the document overview" in prompt
    assert "documents do NOT cover" in prompt
    assert "Do not list topics that are present" in prompt
