from typing import Literal

import pytest

from forgeai import judge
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
