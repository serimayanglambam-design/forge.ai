import json
import time
from types import SimpleNamespace
from typing import Literal

import pytest

from typer.testing import CliRunner

from forgeai import cli, judge, judge_selftest
from forgeai.loader import Chunk
from forgeai.runner import AgentResponse
from forgeai.schemas import EvalCase, GroundedVerdict, JudgedCase


def _case(
    category: Literal[
        "answerable", "out_of_scope", "edge_ambiguous", "edge_multidoc"
    ] = "answerable",
    expected_sources: list[str] | None = None,
    expected_key_facts: list[str] | None = None,
    should_refuse: bool = False,
) -> EvalCase:
    return EvalCase(
        id="case-1",
        category=category,
        question="How many paid leave days are provided?",
        expected_sources=expected_sources or [],
        expected_key_facts=expected_key_facts or [],
        should_refuse=should_refuse,
    )


def _response(
    answer: str,
    refused: bool = False,
    sources: list[str] | None = None,
) -> AgentResponse:
    return AgentResponse(
        answer=answer,
        sources=sources or [],
        retrieved_chunk_ids=[],
        tool_calls=[],
        refused=refused,
    )


def _chunk(doc_id: str, text: str) -> Chunk:
    return Chunk(chunk_id=f"{doc_id}::0", doc_id=doc_id, text=text)


def _supported_call(
    prompt_file: str,
    variables: dict[str, str],
    schema: type[GroundedVerdict],
) -> GroundedVerdict:
    assert prompt_file == "judge_grounded.md"
    assert set(variables) == {"context", "question", "answer"}
    assert schema is GroundedVerdict
    return GroundedVerdict(verdict="supported")


def test_correct_grounded_answer_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    source = "Employees receive 20 paid leave days each year."
    monkeypatch.setattr(judge, "call_json", _supported_call)

    result = judge.judge_case(
        _case(expected_sources=["policy.txt"], expected_key_facts=["20 paid days"]),
        _response(
            "Employees receive 20 paid days.",
            sources=["policy.txt"],
        ),
        [_chunk("policy.txt", source)],
    )

    assert result.passed is True
    assert result.grounded is True
    assert result.facts_found == ["20 paid days"]


def test_unsupported_number_is_a_hallucination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_llm_call(*args: object, **kwargs: object) -> GroundedVerdict:
        raise AssertionError("Numerically ungrounded answers must skip the LLM")

    monkeypatch.setattr(judge, "call_json", unexpected_llm_call)
    result = judge.judge_case(
        _case(expected_sources=["policy.txt"], expected_key_facts=["20 days"]),
        _response("Employees receive 30 days.", sources=["policy.txt"]),
        [_chunk("policy.txt", "Employees receive 20 days.")],
    )

    assert result.numbers_grounded is False
    assert result.llm_grounded is False
    assert result.failure_category == "hallucination"


def test_refusal_on_retrieved_answerable_case_is_wrong_refusal() -> None:
    result = judge.judge_case(
        _case(expected_sources=["policy.txt"], expected_key_facts=["20 days"]),
        _response("I cannot answer that.", refused=True, sources=["policy.txt"]),
        [_chunk("policy.txt", "Employees receive 20 days.")],
    )

    assert result.refusal_ok is False
    assert result.failure_category == "wrong_refusal"


def test_missing_expected_source_is_retrieval_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(judge, "call_json", _supported_call)
    result = judge.judge_case(
        _case(expected_sources=["policy.txt"], expected_key_facts=["20 days"]),
        _response("Employees receive 20 days."),
        [_chunk("other.txt", "Annual leave is managed by the People team.")],
    )

    assert result.retrieval_ok is False
    assert result.failure_category == "retrieval_miss"


def test_answer_to_out_of_scope_case_is_hallucination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(judge, "call_json", _supported_call)
    result = judge.judge_case(
        _case(
            category="out_of_scope",
            should_refuse=True,
        ),
        _response("The answer is 42."),
        [_chunk("policy.txt", "The code in the example is 42.")],
    )

    assert result.correct is False
    assert result.failure_category == "hallucination"


def test_llm_conflict_sets_disagreement(monkeypatch: pytest.MonkeyPatch) -> None:
    def unsupported_call(
        prompt_file: str,
        variables: dict[str, str],
        schema: type[GroundedVerdict],
    ) -> GroundedVerdict:
        return GroundedVerdict(
            verdict="unsupported",
            unsupported_claim="The number is not supported.",
        )

    monkeypatch.setattr(judge, "call_json", unsupported_call)
    result: JudgedCase = judge.judge_case(
        _case(expected_sources=["policy.txt"], expected_key_facts=["20 days"]),
        _response("Employees receive 20 days.", sources=["policy.txt"]),
        [_chunk("policy.txt", "Employees receive 20 days.")],
    )

    assert result.numbers_grounded is True
    assert result.llm_grounded is False
    assert result.grounded is False
    assert result.disagreement is True


@pytest.mark.parametrize(
    ("answer", "response_sources"),
    [
        (
            "Employees receive 20 days [policy.txt] "
            "[invented_report.csv].",
            ["policy.txt"],
        ),
        (
            "Employees receive 20 days [policy.txt].",
            ["policy.txt", "invented_report.csv"],
        ),
    ],
)
def test_fabricated_citation_fails_even_with_a_valid_citation(
    answer: str,
    response_sources: list[str],
) -> None:
    result = judge.judge_case(
        _case(expected_sources=["policy.txt"], expected_key_facts=["20 days"]),
        _response(answer, sources=response_sources),
        [_chunk("policy.txt", "Employees receive 20 days.")],
        use_llm=False,
    )

    assert result.citation_ok is False
    assert result.passed is False


def test_unsupported_additional_claim_is_not_deterministically_grounded() -> None:
    result = judge.judge_case(
        _case(
            expected_sources=["coating_test.txt"],
            expected_key_facts=["rating_minutes: 120"],
        ),
        _response(
            "The coating rating is 120 minutes, and the coating is "
            "completely harmless for every food-contact use "
            "[coating_test.txt].",
            sources=["coating_test.txt"],
        ),
        [
            _chunk(
                "coating_test.txt",
                "The coating rating is 120 minutes.",
            )
        ],
        use_llm=False,
    )

    assert result.facts_found == ["rating_minutes: 120"]
    assert result.numbers_grounded is True
    assert result.llm_grounded is None
    assert result.grounded is False
    assert result.passed is False
    assert "Deterministic grounding was uncertain" in result.notes


def test_unsupported_additional_claim_uses_llm_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def unsupported_call(
        prompt_file: str,
        variables: dict[str, str],
        schema: type[GroundedVerdict],
    ) -> GroundedVerdict:
        nonlocal calls
        calls += 1
        return GroundedVerdict(
            verdict="unsupported",
            unsupported_claim="The coating is harmless for every use.",
        )

    monkeypatch.setattr(judge, "call_json", unsupported_call)
    result = judge.judge_case(
        _case(
            expected_sources=["coating_test.txt"],
            expected_key_facts=["rating_minutes: 120"],
        ),
        _response(
            "The coating rating is 120 minutes, and the coating is "
            "completely harmless for every food-contact use.",
            sources=["coating_test.txt"],
        ),
        [
            _chunk(
                "coating_test.txt",
                "The coating rating is 120 minutes.",
            )
        ],
        use_llm=True,
    )

    assert calls == 1
    assert result.llm_grounded is False
    assert result.grounded is False
    assert result.passed is False


def test_additional_claim_supported_by_retrieved_evidence_passes() -> None:
    result = judge.judge_case(
        _case(
            expected_sources=["coating_test.txt"],
            expected_key_facts=["rating_minutes: 120"],
        ),
        _response(
            "The coating rating is 120 minutes. The coating is approved "
            "for food-contact use [coating_test.txt].",
            sources=["coating_test.txt"],
        ),
        [
            _chunk(
                "coating_test.txt",
                "The coating rating is 120 minutes. The coating is approved "
                "for food-contact use.",
            )
        ],
        use_llm=False,
    )

    assert result.grounded is True
    assert result.passed is True


def test_agent_timeout_is_failed_and_judging_continues(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(judge, "JUDGE_TIMEOUT_SECONDS", 0.1)
    cases = [
        _case(),
        _case().model_copy(update={"id": "case-2", "question": "Second question?"}),
    ]
    source_chunk = _chunk("response.txt", "A supported response.")

    class SlowFirstAgent:
        retriever = SimpleNamespace(chunks=[source_chunk])

        def answer(self, question: str) -> AgentResponse:
            if question == cases[0].question:
                time.sleep(0.3)
            return AgentResponse(
                answer="A supported response.",
                sources=["response.txt"],
                retrieved_chunk_ids=[source_chunk.chunk_id],
                tool_calls=[],
                refused=False,
            )

    results = judge.judge_all(SlowFirstAgent(), cases, use_llm=False)

    assert results[0].passed is False
    assert results[0].notes == "timeout"
    assert results[1].passed is True
    output = capsys.readouterr().out.splitlines()
    assert len(output) == 2
    assert output[0].startswith("[judge] 1/2 case-1 passed=False ")
    assert output[1].startswith("[judge] 2/2 case-2 passed=True ")


def test_grounding_timeout_is_failed_with_timeout_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(judge, "JUDGE_TIMEOUT_SECONDS", 0.1)

    def slow_grounding_call(*args: object, **kwargs: object) -> GroundedVerdict:
        time.sleep(0.3)
        return GroundedVerdict(verdict="supported")

    monkeypatch.setattr(judge, "call_json", slow_grounding_call)
    source_chunk = _chunk("policy.txt", "Employees receive paid leave.")
    case = _case(expected_sources=["policy.txt"])

    class AgentWithSource:
        retriever = SimpleNamespace(chunks=[source_chunk])

        def answer(self, question: str) -> AgentResponse:
            return AgentResponse(
                answer="A supported response.",
                sources=["policy.txt"],
                retrieved_chunk_ids=[source_chunk.chunk_id],
                tool_calls=[],
                refused=False,
            )

    result = judge.judge_all(AgentWithSource(), [case], use_llm=True)[0]

    assert result.passed is False
    assert result.notes == "timeout"


def test_existing_answers_can_be_judged_with_or_without_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_chunk = _chunk("policy.txt", "Employees receive 20 paid leave days.")
    agent_calls = 0

    class CountingAgent:
        retriever = SimpleNamespace(chunks=[source_chunk])

        def answer(self, question: str) -> AgentResponse:
            nonlocal agent_calls
            agent_calls += 1
            return AgentResponse(
                answer="Employees receive 20 paid leave days.",
                sources=["policy.txt"],
                retrieved_chunk_ids=[source_chunk.chunk_id],
                tool_calls=[],
                refused=False,
            )

    monkeypatch.setattr(judge, "call_json", _supported_call)
    agent = CountingAgent()
    cases = [
        _case(
            expected_sources=["policy.txt"],
            expected_key_facts=["20 paid leave days"],
        )
    ]

    answers = judge.answer_cases(agent, cases)
    deterministic = judge.judge_answers(agent, cases, answers, use_llm=False)
    llm_grounded = judge.judge_answers(agent, cases, answers, use_llm=True)

    assert agent_calls == 1
    assert deterministic[0].passed is True
    assert deterministic[0].llm_grounded is None
    assert llm_grounded[0].passed is True
    assert llm_grounded[0].llm_grounded is True


@pytest.mark.parametrize(
    ("expected_fact", "answer"),
    [
        ("unit_price_usd: 215", "Unit price USD is 215.0."),
        ("unit_price_usd: 215", "Unit price USD is 215 per 10 units."),
        ("minimum_order_quantity: 1", "Minimum order quantity is one."),
        ("batch_size_units: 21", "The batch size is twenty-one units."),
        ("unit_price_usd: $1,215.00", "The unit price is USD 1,215."),
        ("discount_percent: 10", "The discount is 10%."),
        ("weight_kg: 1.5", "Weight is 1500 g."),
        ("lead_time_days: 14", "Lead time is two weeks."),
        ("height_in: 12", "Height is 1 foot."),
        ("The rate is 0.1", "The rate is 10%."),
        ("Minimum order quantity is one", "minimum_order_quantity: 1"),
        ("The unit price is USD 215", "unit_price_usd: 215"),
        (
            "The unit price is USD 215",
            "The unit price is USD 215 for an order quantity of 10.",
        ),
        (
            "Acme unit price is USD 215",
            "Acme unit price is USD 215; Beta unit price is USD 300.",
        ),
    ],
)
def test_expected_facts_match_equivalent_representations(
    expected_fact: str,
    answer: str,
) -> None:
    assert judge._match_expected_fact(expected_fact, answer) == "match"


@pytest.mark.parametrize(
    ("expected_fact", "answer"),
    [
        ("unit_price_usd: 215", "Unit price USD is 216."),
        ("unit_price_usd: 215", "Unit price CAD is 215."),
        ("weight_kg: 1.5", "Weight is 1.5 lb."),
        ("Acme unit price is USD 215", "Beta unit price is USD 215."),
        (
            "Acme unit price is USD 215",
            "Acme unit price is USD 215, but Acme unit price is USD 300.",
        ),
        (
            "unit_price_usd: 215",
            "Quantity is 215; unit price is 216 USD.",
        ),
        ("part_number: 215", "The part number is 12150."),
        ("batch_size_units: 21", "The batch size is twenty-two units."),
    ],
)
def test_expected_facts_reject_wrong_or_unrelated_values(
    expected_fact: str,
    answer: str,
) -> None:
    assert judge._match_expected_fact(expected_fact, answer) == "mismatch"


@pytest.mark.parametrize(
    ("expected_fact", "answer", "question", "expected_match"),
    [
        (
            "office hours: 9:00 AM to 5:30 PM",
            "Office hours are 09:00 to 17:30.",
            "What are the office hours?",
            "match",
        ),
        (
            "core hours: 10:00 AM–4:00 PM",
            "Core hours run from 10 AM to 4 PM.",
            "When are core hours?",
            "match",
        ),
        (
            "office hours: 9:00 a.m. to 5:30 p.m.",
            "Office hours are 09:00 to 17:30.",
            "What are the office hours?",
            "match",
        ),
        (
            "office hours: 9:00 AM to 5:30 PM",
            "Office hours are 8:30 AM to 5:30 PM.",
            "What are the office hours?",
            "mismatch",
        ),
        (
            "office hours: 9:00 AM to 5:30 PM",
            "Core hours are 9:00 AM to 5:30 PM.",
            "What are the office hours?",
            "uncertain",
        ),
    ],
)
def test_time_range_expected_facts_preserve_context_and_values(
    expected_fact: str,
    answer: str,
    question: str,
    expected_match: str,
) -> None:
    assert (
        judge._match_expected_fact(expected_fact, answer, question)
        == expected_match
    )


def test_time_range_incorrect_values_fail_judge_case() -> None:
    case = _case(
        expected_sources=["policy.txt"],
        expected_key_facts=["office hours: 9:00 AM to 5:30 PM"],
    ).model_copy(update={"question": "What are the office hours?"})
    result = judge.judge_case(
        case,
        _response(
            "Office hours are 8:30 AM to 5:30 PM.",
            sources=["policy.txt"],
        ),
        [_chunk("policy.txt", "Office hours are 9:00 AM to 5:30 PM.")],
        use_llm=False,
    )

    assert result.facts_missing == ["office hours: 9:00 AM to 5:30 PM"]
    assert result.passed is False


def test_uncertain_fact_uses_llm_without_automatically_passing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def supported_call(
        prompt_file: str,
        variables: dict[str, str],
        schema: type[GroundedVerdict],
    ) -> GroundedVerdict:
        nonlocal calls
        calls += 1
        return _supported_call(prompt_file, variables, schema)

    monkeypatch.setattr(judge, "call_json", supported_call)
    case = _case(
        expected_sources=["policy.txt"],
        expected_key_facts=["weight is 1.5 kg"],
    )
    result = judge.judge_case(
        case,
        _response("Weight is 2.5.", sources=["policy.txt"]),
        [_chunk("policy.txt", "Weight is 1.5 kg.")],
        use_llm=True,
    )

    assert calls == 1
    assert result.facts_found == []
    assert result.facts_missing == ["weight is 1.5 kg"]
    assert result.llm_grounded is True
    assert result.passed is False
    assert "Matching was uncertain" in result.notes


def _mocked_judged_case(case: EvalCase, passed: bool) -> JudgedCase:
    return JudgedCase(
        case_id=case.id,
        category=case.category,
        question=case.question,
        answer="mocked self-test answer",
        refused=case.should_refuse,
        retrieved_sources=list(case.expected_sources),
        cited_sources=list(case.expected_sources),
        facts_found=list(case.expected_key_facts) if passed else [],
        facts_missing=[] if passed else list(case.expected_key_facts),
        retrieval_ok=True,
        citation_ok=passed,
        refusal_ok=passed,
        numbers_grounded=passed,
        llm_grounded=None,
        grounded=passed,
        correct=passed,
        passed=passed,
        disagreement=False,
        failure_category=None if passed else "hallucination",
        notes="mocked self-test verdict",
    )


def test_selftest_uses_production_judge_and_reports_errors_and_bias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, bool]] = []

    def fake_judge_case(
        case: EvalCase,
        response: AgentResponse,
        chunks: list[Chunk],
        use_llm: bool = True,
    ) -> JudgedCase:
        calls.append((case.id, use_llm))
        actual_passed = case.id == "unsupported_non_numeric_claim"
        if case.id == "verbosity_verbose_correct":
            actual_passed = False
        elif case.id != "unsupported_non_numeric_claim":
            actual_passed = next(
                item.expected_passed
                for item in judge_selftest.build_cases()
                if item.case.id == case.id
            )
        return _mocked_judged_case(case, actual_passed)

    monkeypatch.setattr(judge_selftest.judge, "judge_case", fake_judge_case)
    result = judge_selftest.run_selftest()

    assert result["total_cases"] >= 15
    assert len(calls) == result["total_cases"]
    assert all(not use_llm for _, use_llm in calls)
    assert result["false_positive_count"] == 1
    assert result["false_positives"] == ["unsupported_non_numeric_claim"]
    assert "correct_answer_length" in result["bias_checks"]["length_sensitive_pairs"]
    assert result["failed_case_count"] == (
        result["false_positive_count"] + result["false_negative_count"]
    )
    assert any(
        item["case_id"] == "fabricated_citation"
        and "expected_passed" in item
        and "actual_passed" in item
        for item in result["results"]
    )


def test_judge_selftest_cli_defaults_to_deterministic_and_supports_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modes: list[bool] = []

    def fake_selftest(use_llm: bool = False) -> dict[str, object]:
        modes.append(use_llm)
        return {"mode": "llm_grounded" if use_llm else "deterministic"}

    monkeypatch.setattr(judge_selftest, "run_selftest", fake_selftest)
    cli_runner = CliRunner()

    deterministic_result = cli_runner.invoke(cli.app, ["judge-selftest"])
    llm_result = cli_runner.invoke(cli.app, ["judge-selftest", "--llm"])

    assert deterministic_result.exit_code == 0
    assert json.loads(deterministic_result.stdout)["mode"] == "deterministic"
    assert llm_result.exit_code == 0
    assert json.loads(llm_result.stdout)["mode"] == "llm_grounded"
    assert modes == [False, True]



@pytest.mark.parametrize(("question", "fact", "answer", "expected"), [
    ("When does the workshop open?", "9 a.m.", "The workshop is open from 09:00 to 17:30.", "match"),
    ("When does the workshop open?", "9 a.m.", "The workshop is open from 08:00 to 09:00.", "mismatch"),
    ("When does the workshop close?", "5:30 PM", "The workshop is open from 09:00 to 17:30.", "match"),
    ("When does the workshop close?", "5:30 PM", "The workshop is open from 17:30 to 20:00.", "mismatch"),
    ("The workshop is open from [value] to 5:30 PM.", "9:00 AM",
     "The workshop is open from 9:00 AM to 5:30 PM.", "match"),
    ("When does the workshop open?", "9:00 AM", "The library is open from 09:00 to 17:30.", "uncertain"),
])
def test_clock_fact_matches_only_the_requested_endpoint(question, fact, answer, expected):
    assert judge._match_expected_fact(fact, answer, question) == expected


def test_transport_error_never_reaches_llm_grounding(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Execution error reached the LLM grounding judge")

    monkeypatch.setattr(judge, "call_json", unexpected)
    response = _response("Error: timed out").model_copy(update={"execution_error": "ReadTimeout: timed out"})
    result = judge.judge_case(_case(expected_sources=["policy.txt"]), response, [
        _chunk("policy.txt", "Policy evidence."),
    ], use_llm=True)
    assert result.retrieval_ok
    assert result.grounding_method == "execution_error"
    assert result.failure_reasons == ["execution_error"]
    assert result.llm_grounded is None and not result.passed


def test_wrong_refusal_preserves_missing_citation_as_secondary():
    response = _response("Cannot answer.").model_copy(update={"refused": True})
    result = judge.judge_case(
        _case(expected_sources=["policy.txt"], expected_key_facts=["20 days"]),
        response, [_chunk("policy.txt", "Staff get 20 days.")], use_llm=False,
    )
    assert result.failure_reasons[:2] == ["incorrect_refusal", "missing_citation"]
    assert "expected_fact_failure" in result.failure_reasons
