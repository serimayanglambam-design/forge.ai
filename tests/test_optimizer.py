import json
from pathlib import Path
from typing import Any, Literal

import pytest

from forgeai import optimizer
from forgeai.llm import BudgetExceeded, ResourceBudget, resource_budget_scope
from forgeai.schemas import (
    AgentDefinition,
    EvalCase,
    JudgedCase,
    OutputContract,
    PromptPatch,
    RetrievalConfig,
    Requirements,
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
    monkeypatch.setattr(
        optimizer,
        "answer_cases",
        lambda agent, cases: [None for _ in cases],
    )
    monkeypatch.setattr(optimizer, "call_json", fake_call_json)


def _mock_judging(
    monkeypatch: pytest.MonkeyPatch,
    judge_results: Any,
) -> None:
    monkeypatch.setattr(
        optimizer,
        "judge_answers",
        lambda agent, cases, answers, use_llm, **kwargs: [
            result.model_copy(update={
                "grounding_method": result.grounding_method or ("llm" if use_llm else "deterministic"),
            })
            for result in judge_results(agent, cases, use_llm)
        ],
    )


def test_improving_patch_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_builder(monkeypatch)
    judge_modes: list[bool] = []

    def fake_judge_all(
        agent: AgentDefinition,
        cases: list[EvalCase],
        use_llm: bool,
    ) -> list[JudgedCase]:
        judge_modes.append(use_llm)
        passed = agent.retrieval.top_k >= 4
        return [
            _result(
                "case-1",
                passed,
                None if passed else "retrieval_miss",
            )
        ]

    _mock_judging(monkeypatch, fake_judge_all)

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
    assert judge_modes == [False, True, False, True]
    events = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [event["phase"] for event in events] == [
        "baseline_scores",
        "patch_started",
        "patch_finished",
        "final_scores",
    ]
    assert all(event["timestamp"] for event in events)
    assert "deterministic score" in events[0]["message"]
    assert "[opt] iteration 1: failures=" in events[1]["message"]
    assert "optimization score" in events[2]["message"]


def test_deterministic_baseline_and_candidate_are_comparable_and_reuse_final_quality(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_builder(monkeypatch)
    answer_builds: list[int] = []
    judge_modes: list[bool] = []

    def fake_answers(agent: AgentDefinition, cases: list[EvalCase]) -> list[object]:
        answer_builds.append(agent.retrieval.top_k)
        return [object() for _ in cases]

    def fake_judging(
        agent: AgentDefinition,
        cases: list[EvalCase],
        use_llm: bool,
    ) -> list[JudgedCase]:
        judge_modes.append(use_llm)
        passed = use_llm
        return [
            _result(
                case.id,
                passed,
                None if passed else "retrieval_miss",
            )
            for case in cases
        ]

    monkeypatch.setattr(optimizer, "answer_cases", fake_answers)
    _mock_judging(monkeypatch, fake_judging)

    result, records = optimizer.optimize(
        _definition(),
        [_case("case-1")],
        "docs",
        str(tmp_path),
        max_iters=3,
        use_llm_judge=False,
    )

    assert result.retrieval.top_k == 2
    assert len(records) == 2
    assert records[0].score_after == 0.0
    assert records[1].reverted is True
    assert answer_builds == [2, 4]
    assert judge_modes == [False, True, False]

    scores = json.loads((tmp_path / "evaluation_scores.json").read_text())
    assert scores["optimization_judge_mode"] == "deterministic"
    assert scores["baseline_optimization_score"] == 0.0
    assert scores["final_optimization_score"] == 0.0
    assert scores["baseline_llm_grounded_quality_score"] == 1.0
    assert scores["final_llm_grounded_quality_score"] == 1.0
    assert json.loads((tmp_path / "final_results.json").read_text()) == json.loads(
        (tmp_path / "baseline_quality_results.json").read_text()
    )


def test_llm_optimization_uses_llm_judging_for_baseline_and_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_builder(monkeypatch)
    judge_modes: list[bool] = []

    def fake_judging(
        agent: AgentDefinition,
        cases: list[EvalCase],
        use_llm: bool,
    ) -> list[JudgedCase]:
        judge_modes.append(use_llm)
        passed = agent.retrieval.top_k >= 4
        return [
            _result(
                case.id,
                passed,
                None if passed else "retrieval_miss",
            )
            for case in cases
        ]

    _mock_judging(monkeypatch, fake_judging)
    result, records = optimizer.optimize(
        _definition(),
        [_case("case-1")],
        "docs",
        str(tmp_path),
        max_iters=1,
        use_llm_judge=True,
    )

    assert result.retrieval.top_k == 4
    assert records[1].reverted is False
    assert judge_modes == [False, True, False, True]
    scores = json.loads((tmp_path / "evaluation_scores.json").read_text())
    assert scores["optimization_judge_mode"] == "llm_grounded"
    assert scores["baseline_optimization_score"] == 0.0
    assert scores["final_optimization_score"] == 1.0
    assert scores["baseline_llm_grounded_quality_score"] == 0.0
    assert scores["final_llm_grounded_quality_score"] == 1.0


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

    _mock_judging(monkeypatch, fake_judge_all)
    definition = _definition()
    result, records = optimizer.optimize(
        definition,
        [_case("case-1"), _case("case-2")],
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

    _mock_judging(monkeypatch, fake_judge_all)

    result, records = optimizer.optimize(
        _definition(),
        [_case("case-1"), _case("case-2"), _case("case-3")],
        "docs",
        str(tmp_path),
        max_iters=2,
        use_llm_judge=False,
    )

    assert calls == 5
    assert len(records) == 3
    assert result.retrieval.top_k == 6


def test_optimizer_never_exceeds_three_iterations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_builder(monkeypatch)

    def fake_judging(
        agent: AgentDefinition,
        cases: list[EvalCase],
        use_llm: bool,
    ) -> list[JudgedCase]:
        passed_count = min((agent.retrieval.top_k - 2) // 2, 3)
        return [
            _result(
                case.id,
                index < passed_count,
                None if index < passed_count else "retrieval_miss",
            )
            for index, case in enumerate(cases)
        ]

    _mock_judging(monkeypatch, fake_judging)
    cases = [_case(f"case-{index}") for index in range(20)]

    result, records = optimizer.optimize(
        _definition(),
        cases,
        "docs",
        str(tmp_path),
        max_iters=8,
        use_llm_judge=False,
    )

    assert len(records) == 4
    assert [record.iteration for record in records] == [0, 1, 2, 3]
    assert result.retrieval.top_k == 8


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
    _mock_judging(monkeypatch, fake_judge_all)

    result, records = optimizer.optimize(
        _definition(),
        [_case("case-1"), _case("case-2")],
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
    _mock_judging(monkeypatch, fake_judge_all)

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


def test_optimizer_classifies_distinct_evaluation_failure_causes() -> None:
    results = [
        _result("retrieval", False, "retrieval_miss"),
        _result("citation", False).model_copy(update={"citation_ok": False}),
        _result("refusal", False, "wrong_refusal").model_copy(
            update={"refusal_ok": False}
        ),
        _result("grounding", False, "hallucination").model_copy(
            update={"grounded": False}
        ),
        _result("facts", False).model_copy(
            update={"facts_missing": ["requested fact"]}
        ),
        _result("prompt", False, "prompt_defect"),
    ]

    assert optimizer._failure_counts(results) == {
        "retrieval_miss": 1,
        "missing_citation": 1,
        "incorrect_refusal": 1,
        "grounding_failure": 1,
        "expected_fact_failure": 1,
        "prompt_defect": 1,
    }

    representative_failures = optimizer._formatted_failures(results)
    for cause in ("retrieval_miss", "missing_citation", "incorrect_refusal", "grounding_failure", "expected_fact_failure"):
        assert f"Classified cause: {cause}" in representative_failures
    assert "Question for prompt?" not in representative_failures


def test_optimizer_uses_a_specific_deduplicated_citation_patch(
    tmp_path: Path,
) -> None:
    citation_failure = _result("citation", False).model_copy(
        update={"citation_ok": False}
    )
    applied: set[str] = set()

    patch = optimizer._try_patch(
        _definition(),
        "missing_citation",
        [citation_failure],
        1,
        0.0,
        applied,
        tmp_path,
    )

    assert patch is not None
    candidate, change, key = patch
    applied.add(key)
    assert "exact identifier" in candidate.system_prompt
    assert change.failures_addressed == ["citation"]
    assert optimizer._try_patch(
        _definition(),
        "missing_citation",
        [citation_failure],
        2,
        0.0,
        applied,
        tmp_path,
    ) is None


@pytest.mark.parametrize(
    "addition",
    [
        "Do not support annual leave topics.",
        "Cite [unsupported-source.csv] for all responses.",
    ],
)
def test_optimizer_rejects_unsafe_or_scope_conflicting_prompt_patches(
    addition: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        optimizer,
        "call_json",
        lambda *args, **kwargs: PromptPatch(
            addition=addition,
            reason="Mocked unsafe change.",
        ),
    )
    requirements = Requirements(
        scope="Answer questions about annual leave.",
        audience="staff",
        tone="clear",
        must_answer_topics=["annual leave"],
        must_refuse_topics=[],
    )

    patch = optimizer._try_patch(
        _definition(),
        "prompt_defect",
        [_result("scope-conflict", False, "prompt_defect")],
        1,
        0.0,
        set(),
        tmp_path,
        requirements,
    )

    assert patch is None


def test_budget_stop_preserves_best_fully_evaluated_definition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_builder(monkeypatch)
    budget = ResourceBudget(max_llm_calls=3)

    def consume_request(prompt: str) -> None:
        reservation = budget.begin_request(prompt)
        budget.finish_request(
            reservation,
            success=True,
            response={
                "message": {"content": "ok"},
                "prompt_eval_count": 1,
                "eval_count": 1,
            },
        )

    def fake_answers(
        agent: AgentDefinition,
        cases: list[EvalCase],
    ) -> list[object]:
        try:
            consume_request(f"answer with top_k={agent.retrieval.top_k}")
        except BudgetExceeded:
            return [None for _ in cases]
        return [object() for _ in cases]

    def fake_judging(
        agent: AgentDefinition,
        cases: list[EvalCase],
        use_llm: bool,
    ) -> list[JudgedCase]:
        if use_llm:
            consume_request("baseline quality judgment")
        passing_count = max(0, (agent.retrieval.top_k - 2) // 2)
        return [
            _result(
                case.id,
                index < passing_count,
                None if index < passing_count else "retrieval_miss",
            )
            for index, case in enumerate(cases)
        ]

    monkeypatch.setattr(optimizer, "answer_cases", fake_answers)
    _mock_judging(monkeypatch, fake_judging)
    cases = [_case(f"case-{index}") for index in range(20)]

    with resource_budget_scope(budget):
        result, records = optimizer.optimize(
            _definition(),
            cases,
            "docs",
            str(tmp_path),
            max_iters=3,
            use_llm_judge=False,
        )

    assert result.retrieval.top_k == 4
    assert len(records) == 2
    assert records[1].reverted is False
    assert budget.snapshot()["total_requests"] == 3
    assert budget.snapshot()["budget_exhausted"] is True
    scores = json.loads((tmp_path / "evaluation_scores.json").read_text())
    assert scores["optimization_evaluation_complete"] is True
    assert scores["quality_evaluation_complete"] is False
    assert scores["final_optimization_score"] == 0.05
    assert scores["final_llm_grounded_quality_score"] is None



def test_optimizer_distinguishes_structured_failures_and_errors():
    results = [
        _result("invalid", False).model_copy(update={
            "failure_reasons": ["invalid_evidence_id", "missing_citation"],
        }),
        _result("unsupported", False).model_copy(update={
            "failure_reasons": ["unsupported_claim", "grounding_failure"],
        }),
        _result("execution", False).model_copy(update={
            "failure_reasons": ["execution_error"], "retrieval_ok": False,
        }),
        _result("refusal", False).model_copy(update={
            "failure_reasons": ["incorrect_refusal", "missing_citation"],
        }),
    ]
    assert optimizer._failure_counts(results) == {
        "invalid_evidence_id": 1, "unsupported_claim": 1,
        "execution_error": 1, "incorrect_refusal": 1,
    }


def test_quality_score_requires_real_coverage():
    llm = _result("llm", True).model_copy(update={"grounding_method": "llm"})
    deterministic = _result("deterministic", False).model_copy(update={"grounding_method": "deterministic"})
    skipped = _result("refusal", True).model_copy(update={"grounding_method": "skipped", "refused": True})
    error = _result("error", False).model_copy(update={"grounding_method": "execution_error"})
    mixed = [llm, deterministic, skipped, error]
    assert optimizer._grounding_coverage(mixed) == {
        "llm": 1, "deterministic": 1, "skipped": 1, "execution_error": 1,
    }
    assert optimizer._quality_score(mixed, "llm_grounded") is None
    assert optimizer._quality_score(mixed, "hybrid_policy") == 0.5
    assert optimizer._quality_score([deterministic], "llm_grounded") is None
    assert optimizer._quality_score([llm, skipped], "llm_grounded") == 1.0
