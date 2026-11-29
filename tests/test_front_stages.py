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


def test_generator_replaces_prompts_that_contradict_validated_requirements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_call_json(
        prompt_file: str,
        variables: dict[str, object],
        schema: type[Any],
    ) -> GeneratedAgent:
        return GeneratedAgent(
            system_prompt="You must not answer employee requests.",
            tools=[],
            tool_justification={},
        )

    monkeypatch.setattr(generator, "call_json", fake_call_json)
    requirements = _requirements(
        scope="Answer questions about employee requests.",
        must_answer_topics=["employee requests"],
    )
    result = generator.generate_agent(
        requirements,
        [_doc("records.txt")],
        name="employee_records",
    )

    assert "must not answer" not in result.system_prompt.casefold()
    assert "employee requests" in result.system_prompt.casefold()
    assert '"records.txt"' in result.system_prompt
    assert "never invent or automatically attach a citation" in (
        result.system_prompt.casefold()
    )


def test_groundability_keeps_unsupported_topics_separate_from_refusals(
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
            reason="The reviewed documents do not describe an appeal process.",
        )

    monkeypatch.setattr(groundability, "call_json", fake_call_json)
    topic = "compliance appeal process"
    requirements = _requirements(must_answer_topics=[topic])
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
    assert result.unsupported_topics == [topic]
    assert topic not in result.must_refuse_topics
    assert "no concrete answer-bearing support was identified" in result.groundability_notes
    assert "unsupported in-scope" in result.groundability_notes.casefold()
    assert "Checked 1 topics" in result.groundability_notes
    assert requirements.must_answer_topics == [topic]


def test_groundability_retrieval_miss_is_uncertain_not_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_call_json(
        prompt_file: str,
        variables: dict[str, str],
        schema: type[TopicCheck],
    ) -> TopicCheck:
        assert prompt_file == "groundability_topic.md"
        assert "DISTRIBUTED PASSAGES" in variables["excerpts"]
        return TopicCheck(
            supported=False,
            reason="UNCERTAIN: the samples do not establish whether the documents cover it.",
        )

    monkeypatch.setattr(groundability, "call_json", fake_call_json)
    requirements = _requirements(must_answer_topics=["unrelated terminology"])
    chunks = [
        Chunk(
            chunk_id="records.txt::0",
            doc_id="records.txt",
            text="The supplied material contains several distinct details.",
        )
    ]

    result = groundability.check_groundability(requirements, [_doc()], chunks)

    assert result.must_answer_topics == ["unrelated terminology"]
    assert result.unsupported_topics == []
    assert "Uncertain groundability" in result.groundability_notes
    assert "unrelated terminology" not in result.must_refuse_topics


def test_groundability_supported_topic_removes_conflicting_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_call_json(
        prompt_file: str,
        variables: dict[str, str],
        schema: type[TopicCheck],
    ) -> TopicCheck:
        return TopicCheck(
            supported=True,
            evidence="The schedule changes every Monday.",
            reason="The schedule details are stated in the passage.",
        )

    monkeypatch.setattr(groundability, "call_json", fake_call_json)
    requirements = _requirements(
        must_answer_topics=["schedule changes"],
        must_refuse_topics=["schedule changes"],
    )
    chunks = [
        Chunk(
            chunk_id="records.txt::0",
            doc_id="records.txt",
            text="The schedule changes every Monday.",
        )
    ]

    result = groundability.check_groundability(requirements, [_doc()], chunks)

    assert result.must_answer_topics == ["schedule changes"]
    assert "schedule changes" not in result.must_refuse_topics
    assert "conflict resolved using document evidence" in result.groundability_notes


def test_groundability_uncertain_check_does_not_resolve_absence_as_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        groundability,
        "call_json",
        lambda *args, **kwargs: TopicCheck(
            supported=False,
            reason="UNCERTAIN: the excerpts may not include all relevant material.",
        ),
    )
    result = groundability.check_groundability(
        _requirements(must_answer_topics=["rare subject"]),
        [_doc()],
        [
            Chunk(
                chunk_id="records.txt::0",
                doc_id="records.txt",
                text="A representative document passage with useful details.",
            )
        ],
    )

    assert result.must_answer_topics == ["rare subject"]
    assert result.unsupported_topics == []
    assert "rare subject" not in result.must_refuse_topics


def test_groundability_uses_csv_headers_and_row_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_excerpts: list[str] = []

    def fake_call_json(
        prompt_file: str,
        variables: dict[str, str],
        schema: type[TopicCheck],
    ) -> TopicCheck:
        seen_excerpts.append(variables["excerpts"])
        return TopicCheck(
            supported=True,
            evidence="approved_limit: 250",
            reason="The CSV row gives an approved limit.",
        )

    monkeypatch.setattr(groundability, "call_json", fake_call_json)
    doc = Doc(
        doc_id="limits.csv",
        kind="csv",
        text="record_id: 1 | approved_limit: 250\nrecord_id: 2 | approved_limit: 400",
        path="limits.csv",
    )
    chunk = Chunk(
        chunk_id="limits.csv::0",
        doc_id="limits.csv",
        text="record_id: 1 | approved_limit: 250",
    )

    result = groundability.check_groundability(
        _requirements(must_answer_topics=["approved limit"]),
        [doc],
        [chunk],
    )

    assert result.must_answer_topics == ["approved limit"]
    assert "CSV columns: record_id, approved_limit" in seen_excerpts[0]
    assert "approved_limit: 250" in seen_excerpts[0]


def test_groundability_reclassifies_intake_unsupported_topic_when_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        groundability,
        "call_json",
        lambda *args, **kwargs: TopicCheck(
            supported=True,
            evidence="The schedule changes every Monday.",
            reason="The passage gives the schedule.",
        ),
    )
    result = groundability.check_groundability(
        _requirements(
            must_answer_topics=[],
            unsupported_topics=["schedule changes"],
        ),
        [_doc()],
        [
            Chunk(
                chunk_id="records.txt::0",
                doc_id="records.txt",
                text="The schedule changes every Monday.",
            )
        ],
    )

    assert result.must_answer_topics == ["schedule changes"]
    assert result.unsupported_topics == []
    assert "schedule changes" not in result.must_refuse_topics


def test_groundability_rejects_unverifiable_claimed_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        groundability,
        "call_json",
        lambda *args, **kwargs: TopicCheck(
            supported=True,
            evidence="A fabricated passage not in the documents.",
            reason="The topic is covered.",
        ),
    )
    result = groundability.check_groundability(
        _requirements(must_answer_topics=["record contents"]),
        [_doc()],
        [
            Chunk(
                chunk_id="records.txt::0",
                doc_id="records.txt",
                text="The supplied records contain no such statement.",
            )
        ],
    )

    assert result.must_answer_topics == ["record contents"]
    assert result.unsupported_topics == []
    assert "Uncertain groundability" in result.groundability_notes


def test_intake_preserves_explicit_restriction_over_document_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_call_json(
        prompt_file: str,
        variables: dict[str, object],
        schema: type[Any],
    ) -> Questions | Requirements:
        if prompt_file == "intake_questions.md":
            return Questions(questions=[])
        return _requirements(
            must_answer_topics=["travel reimbursements"],
            must_refuse_topics=["travel reimbursements"],
        )

    monkeypatch.setattr(intake, "call_json", fake_call_json)
    result = intake.run_intake(
        "Build an assistant for policy records. Do not answer questions about travel reimbursements.",
        [
            Doc(
                doc_id="policy.txt",
                kind="text",
                text="Travel reimbursements are available up to 250 units.",
                path="policy.txt",
            )
        ],
        interactive=False,
    )

    assert result.must_answer_topics == []
    assert "travel reimbursements" in result.must_refuse_topics
    assert "Explicit requester restriction: travel reimbursements" in result.groundability_notes
    assert "Explicit requester restriction" in result.groundability_notes


def test_intake_resolves_nonexplicit_answer_refusal_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_call_json(
        prompt_file: str,
        variables: dict[str, object],
        schema: type[Any],
    ) -> Questions | Requirements:
        if prompt_file == "intake_questions.md":
            return Questions(questions=[])
        return _requirements(
            must_answer_topics=["record contents"],
            must_refuse_topics=["record contents"],
        )

    monkeypatch.setattr(intake, "call_json", fake_call_json)
    result = intake.run_intake(
        "Build an assistant to answer questions about record contents.",
        [_doc()],
        interactive=False,
    )

    assert result.must_answer_topics == ["record contents"]
    assert "record contents" not in result.must_refuse_topics
    assert "pending document groundability validation" in result.groundability_notes


def test_build_doc_overview_includes_metadata_csv_headers_and_distributed_text() -> None:
    doc = Doc(
        doc_id="long.csv",
        kind="csv",
        text=(
            "record_id: first | status: open\n"
            + ("middle evidence " * 80)
            + "\n"
            + ("final evidence " * 80)
        ),
        path="long.csv",
    )

    overview = intake.build_doc_overview([doc], max_chars=2500)

    assert "Document: long.csv [kind=csv]" in overview
    assert "CSV columns: record_id, status" in overview
    assert "final evidence" in overview


def test_intake_requirements_prompt_sets_document_grounded_constraints() -> None:
    prompt = (
        Path(__file__).resolve().parents[1]
        / "forgeai"
        / "prompts"
        / "intake_requirements.md"
    ).read_text(encoding="utf-8-sig")

    assert "one sentence stating what questions" in prompt
    assert "5 to 8 specific, relevant topics supported by the document evidence" in prompt
    assert '"unsupported_topics"' in prompt
    assert "specific discussion restrictions explicitly stated" in prompt
    assert "Do not put an in-scope topic here merely because the documents do not support it" in prompt



def test_intake_removes_policy_derived_refusals_and_untrusted_markers():
    requirements = _requirements(
        must_answer_topics=["Equipment limits"],
        must_refuse_topics=["equipment operation", "account recovery"],
        groundability_notes="Explicit requester restriction: equipment operation",
    )
    result = intake._reconcile_requirements(
        requirements,
        "Explain the equipment rules. Operators must not operate equipment over capacity. "
        "Operators must not discuss equipment operation in public.",
        ["Do not discuss account recovery."],
    )
    assert result.must_refuse_topics == ["account recovery"]
    assert result.must_answer_topics == ["Equipment limits"]
    assert "Explicit requester restriction: equipment operation" not in result.groundability_notes


@pytest.mark.parametrize("verified", [True, False])
def test_groundability_rechecks_narrow_topic_against_verified_parent_evidence(monkeypatch, verified):
    evidence = "Equipment must be returned within 14 days."
    calls = []

    def check(prompt, variables, schema):
        calls.append(variables)
        if variables["topic"] == "Equipment policy":
            return TopicCheck(supported=True, evidence=evidence, reason="Policy supplied.")
        if "Verified evidence from a related supported topic" in variables["excerpts"]:
            assert evidence in variables["excerpts"]
            return TopicCheck(supported=True, evidence=evidence if verified else "An invented return period.", reason="Recheck.")
        return TopicCheck(supported=False, evidence="", reason="Topic not found.")

    monkeypatch.setattr(groundability, "call_json", check)
    result = groundability.check_groundability(
        _requirements(must_answer_topics=["Equipment returns", "Equipment policy"]),
        [_doc()], [Chunk(chunk_id="records.txt::0", doc_id="records.txt", text=evidence)],
    )
    assert len(calls) == 3
    assert result.unsupported_topics == []
    assert ("Targeted groundability recheck supported" in result.groundability_notes) == verified
    assert ("Uncertain groundability: Equipment returns" in result.groundability_notes) != verified
