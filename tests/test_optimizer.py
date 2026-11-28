from pathlib import Path
from typing import Literal

import pytest

from forgeai import optimizer
from forgeai.schemas import (
    AgentDefinition,
    EvalCase,
    JudgedCase,
    OutputContract,
    PromptPatch,
    RetrievalConfig,
)


FailureCategory = Literal[
    "retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"
]


def _definition() -> AgentDefinition:
    return AgentDefinition(
        name="Generic assistant",
        system_prompt="Answer from the provided context.",
        retrieval=RetrievalConfig(method="bm25", top_k=2),
        tools=[],
        tool_justification={},
        output_contract=OutputContract(),
    )


def _case(case_id: str) -> EvalCase:
    return EvalCase(
        id=case_id,
        category="answerable",
        question=f"Question for {case_id}?",
        expected_sources=["policy.txt"],
        expected_key_facts=["20 days"],
    )


def _result(
    case_id: str,
    passed: bool,
    failure_category: FailureCategory | None = None,
) -> JudgedCase:
    return JudgedCase(
        case_id=case_id,
        category="answerable",
        question=f"Question for {case_id}?",
        answer=f"Answer for {case_id}.",
        refused=False,
        retrieved_sources=[],
        cited_sources=[],
        facts_found=[],
        facts_missing=[],
        retrieval_ok=True,
        citation_ok=True,
        refusal_ok=True,
        numbers_grounded=True,
        llm_grounded=True,
        grounded=True,
        correct=passed,
        passed=passed,
        disagreement=False,
        failure_category=failure_category,
        notes="mocked result",
    )


def _mock_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def build_agent(
        definition: AgentDefinition, docs_dir: str
    ) -> AgentDefinition:
        return definition

    def fake_call_json(
        prompt_file: str,
        variables: dict[str, str],
        schema: type[PromptPatch],
    ) -> PromptPatch:
        return PromptPatch(
            addition="Give concise, evidence-based answers.",
            reason="Clarify response expectations.",
        )

    monkeypatch.setattr(
        optimizer,
        "_build_agent",
        build_agent,
    )
    monkeypatch.setattr(optimizer, "call_json", fake_call_json)


def test_improving_patch_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_builder(monkeypatch)

    def fake_judge_all(
        agent: AgentDefinition,
        cases: list[EvalCase],
        use_llm: bool,
    ) -> list[JudgedCase]:
        passed = agent.retrieval.top_k >= 4
        return [
            _result(
                "case-1",
                passed,
                None if passed else "retrieval_miss",
            )
        ]

    monkeypatch.setattr(optimizer, "judge_all", fake_judge_all)

    result, records = optimizer.optimize(
        _definition(),
        [_case("case-1")],
        "docs",
        str(tmp_path),
        max_iters=1,
        use_llm_judge=False,
    )

    assert result.retrieval.top_k == 4
    assert records[1].reverted is False
    assert records[1].score_after > records[1].score_before
    assert records[0].total_cases == 1
    assert records[1].total_cases == 1


def test_lower_score_is_reverted_and_newly_broken_ids_are_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_builder(monkeypatch)

    def fake_judge_all(
        agent: AgentDefinition,
        cases: list[EvalCase],
        use_llm: bool,
    ) -> list[JudgedCase]:
        if agent.system_prompt == _definition().system_prompt:
            return [
                _result("already-passed", True),
                _result("hallucination", False, "hallucination"),
            ]
        return [
            _result("already-passed", False, "prompt_defect"),
            _result("hallucination", False, "hallucination"),
        ]

    monkeypatch.setattr(optimizer, "judge_all", fake_judge_all)
    definition = _definition()
    result, records = optimizer.optimize(
        definition,
        [_case("case-1")],
        "docs",
        str(tmp_path),
        max_iters=1,
        use_llm_judge=False,
    )

    assert result.system_prompt == definition.system_prompt
    assert records[1].reverted is True
    assert records[1].newly_broken_case_ids == ["already-passed"]


def test_loop_stops_after_max_iters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_builder(monkeypatch)
    calls = 0

    def fake_judge_all(
        agent: AgentDefinition,
        cases: list[EvalCase],
        use_llm: bool,
    ) -> list[JudgedCase]:
        nonlocal calls
        calls += 1
        passed_count = max(0, (agent.retrieval.top_k - 2) // 2)
        results = [
            _result(
                f"case-{index}",
                index < passed_count,
                None if index < passed_count else "retrieval_miss",
            )
            for index in range(3)
        ]
        return results

    monkeypatch.setattr(optimizer, "judge_all", fake_judge_all)

    result, records = optimizer.optimize(
        _definition(),
        [_case("case-1")],
        "docs",
        str(tmp_path),
        max_iters=2,
        use_llm_judge=False,
    )

    assert calls == 3
    assert len(records) == 3
    assert result.retrieval.top_k == 6


def test_same_reverted_patch_is_not_applied_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_builder(monkeypatch)
    built_top_ks: list[int] = []

    def fake_builder(definition: AgentDefinition, docs_dir: str) -> AgentDefinition:
        built_top_ks.append(definition.retrieval.top_k)
        return definition

    def fake_judge_all(
        agent: AgentDefinition,
        cases: list[EvalCase],
        use_llm: bool,
    ) -> list[JudgedCase]:
        if agent.retrieval.top_k == 2:
            return [
                _result("passed", True),
                _result("missed", False, "retrieval_miss"),
            ]
        return [
            _result("passed", False, "retrieval_miss"),
            _result("missed", False, "retrieval_miss"),
        ]

    monkeypatch.setattr(optimizer, "_build_agent", fake_builder)
    monkeypatch.setattr(optimizer, "judge_all", fake_judge_all)

    result, records = optimizer.optimize(
        _definition(),
        [_case("case-1")],
        "docs",
        str(tmp_path),
        max_iters=3,
        use_llm_judge=False,
    )

    assert result.retrieval.top_k == 2
    assert built_top_ks == [2, 4]
    assert len(records) == 2


def test_prompt_defect_patch_uses_prompt_and_is_appended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_builder(monkeypatch)
    prompt_calls: list[tuple[str, dict[str, str]]] = []

    def fake_call_json(
        prompt_file: str,
        variables: dict[str, str],
        schema: type[PromptPatch],
    ) -> PromptPatch:
        prompt_calls.append((prompt_file, variables))
        return PromptPatch(
            addition="Keep responses grounded in the supplied context.",
            reason="Add a generic grounding instruction.",
        )

    def fake_judge_all(
        agent: AgentDefinition,
        cases: list[EvalCase],
        use_llm: bool,
    ) -> list[JudgedCase]:
        passed = "Keep responses grounded" in agent.system_prompt
        return [
            _result(
                "case-1",
                passed,
                None if passed else "prompt_defect",
            )
        ]

    monkeypatch.setattr(optimizer, "call_json", fake_call_json)
    monkeypatch.setattr(optimizer, "judge_all", fake_judge_all)

    result, records = optimizer.optimize(
        _definition(),
        [_case("case-1")],
        "docs",
        str(tmp_path),
        max_iters=1,
        use_llm_judge=False,
    )

    assert len(prompt_calls) == 1
    assert prompt_calls[0][0] == "optimizer_prompt_patch.md"
    assert set(prompt_calls[0][1]) == {"system_prompt", "failures"}
    assert "Keep responses grounded" in result.system_prompt
    assert records[1].reverted is False
