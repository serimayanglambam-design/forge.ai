from pathlib import Path

import pytest

from forgeai import evalgen, llm
from forgeai.loader import Doc
from forgeai.schemas import (
    EvalCase,
    EvalQAReport,
    GenItem,
    GenItems,
    OOSItem,
    OOSItems,
    Requirements,
)

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "forgeai" / "prompts"


def _documents() -> list[Doc]:
    return [
        Doc(
            doc_id=f"doc_{index}.txt",
            kind="text",
            text=(f"Document {index} describes its subject in detail. " * 12),
            path=f"doc_{index}.txt",
        )
        for index in range(3)
    ]


def _mock_call_json(
    prompt_file: str,
    variables: dict[str, str | int],
    schema: type[GenItems] | type[OOSItems],
) -> GenItems | OOSItems:
    if schema is OOSItems:
        return OOSItems(
            items=[
                OOSItem(question=f"Unsupported question {index}?", kind="near_miss")
                for index in range(int(variables["n"]))
            ]
        )
    return GenItems(
        items=[
            GenItem(
                question=f"Question for {variables.get('doc_id', variables.get('doc_id_a', 'source'))}?",
                expected_key_facts=["explicit detail"],
            )
        ]
    )


def test_generates_unique_ids_sources_and_refusals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evalgen, "call_json", _mock_call_json)

    cases, provenance = evalgen.generate_evals_with_provenance(
        _documents(),
        requirements=None,
        n_target=12,
        seed=7,
    )

    assert len({case.id for case in cases}) == len(cases)
    assert all(
        any(doc.doc_id in case.expected_sources for case in cases)
        for doc in _documents()
    )
    assert all(
        case.should_refuse
        for case in cases
        if case.category == "out_of_scope"
    )
    assert all(case.id in provenance for case in cases)
    assert all(
        provenance[case.id] == []
        for case in cases
        if case.category == "out_of_scope"
    )


def test_failed_generation_call_is_logged_and_skipped(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    original_call_json = _mock_call_json
    failed = False

    def fail_once(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[GenItems] | type[OOSItems],
    ) -> GenItems | OOSItems:
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError("temporary generation failure")
        return original_call_json(prompt_file, variables, schema)

    monkeypatch.setattr(evalgen, "call_json", fail_once)

    cases = evalgen.generate_evals(_documents(), requirements=None, n_target=12)

    assert cases
    assert failed
    assert "Evaluation generation call failed" in caplog.text


def test_oos_generation_receives_scope_and_topic_requirements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, str | int] = {}

    def capture_oos_prompt(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[GenItems] | type[OOSItems],
    ) -> GenItems | OOSItems:
        if schema is OOSItems:
            captured.update(variables)
        return _mock_call_json(prompt_file, variables, schema)

    monkeypatch.setattr(evalgen, "call_json", capture_oos_prompt)
    requirements = Requirements(
        scope="Answers questions about workplace travel policies.",
        audience="staff",
        tone="formal",
        must_answer_topics=["travel claims", "booking rules"],
        must_refuse_topics=["personal tax advice"],
    )

    evalgen.generate_evals_with_provenance(
        _documents(),
        requirements=requirements,
        n_target=8,
    )

    assert captured["operation"] == "generate"
    assert captured["scope"] == requirements.scope
    assert captured["must_answer_topics"] == '["travel claims", "booking rules"]'
    assert captured["unsupported_topics"] == "[]"
    assert captured["must_refuse_topics"] == '["personal tax advice"]'


def test_chunk_sampling_avoids_reuse_and_lists_prior_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    long_doc = Doc(
        doc_id="long.txt",
        kind="text",
        text=" ".join(f"term{index}" for index in range(220)),
        path="long.txt",
    )
    questions_by_chunk: dict[str, list[str]] = {}
    sampled_answerable_chunks: list[str] = []
    question_history: list[str] = []
    call_number = 0

    def track_avoid(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[GenItems] | type[OOSItems],
    ) -> GenItems | OOSItems:
        nonlocal call_number
        call_number += 1
        if prompt_file in {"evalgen_answerable.md", "evalgen_ambiguous.md"}:
            chunk_text = str(variables["chunk_text"])
            prior_questions = questions_by_chunk.get(chunk_text, [])
            expected_avoid = "\n".join(question_history) if question_history else "(none)"
            assert variables["avoid"] == expected_avoid
            if prompt_file == "evalgen_answerable.md":
                sampled_answerable_chunks.append(chunk_text)
            question = f"Generated question {call_number}?"
            questions_by_chunk.setdefault(chunk_text, []).append(question)
            question_history.append(question)
            return GenItems(
                items=[
                    GenItem(
                        question=question,
                        expected_key_facts=["term0"],
                    )
                ]
            )
        return OOSItems(
            items=[
                OOSItem(question=f"Off-topic query {index}?", kind="off_topic")
                for index in range(int(variables["n"]))
            ]
        )

    monkeypatch.setattr(evalgen, "call_json", track_avoid)

    evalgen.generate_evals_with_provenance(
        [long_doc],
        requirements=None,
        n_target=5,
        category_counts={"answerable": 5},
    )

    assert len(sampled_answerable_chunks) == 5
    assert len(set(sampled_answerable_chunks[:3])) == 3


def test_generation_avoids_prior_accepted_and_rejected_duplicate_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = Doc(
        doc_id="long.txt",
        kind="text",
        text=" ".join(f"term{index}" for index in range(220)),
        path="long.txt",
    )
    captured: list[str] = []

    def capture_avoid(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[GenItems] | type[OOSItems],
    ) -> GenItems | OOSItems:
        if prompt_file == "evalgen_answerable.md":
            captured.extend(str(variables["avoid"]).splitlines())
        return _mock_call_json(prompt_file, variables, schema)

    monkeypatch.setattr(evalgen, "call_json", capture_avoid)
    evalgen.generate_evals_with_provenance(
        [document],
        requirements=None,
        n_target=1,
        category_counts={"answerable": 1},
        avoid_questions=[
            "Previously retained question?",
            "Previously rejected duplicate pattern?",
        ],
    )

    assert captured[:2] == [
        "Previously retained question?",
        "Previously rejected duplicate pattern?",
    ]


def test_multidoc_generation_uses_the_most_similar_cross_document_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared = "orchid calibration procedure " * 18
    docs = [
        Doc(
            doc_id="doc_0.txt",
            kind="text",
            text=f"{shared} Details for the first procedure are included.",
            path="doc_0.txt",
        ),
        Doc(
            doc_id="doc_1.txt",
            kind="text",
            text=f"{shared} Details for the second procedure are included.",
            path="doc_1.txt",
        ),
        Doc(
            doc_id="doc_2.txt",
            kind="text",
            text=("volcano altitude geology measurement " * 18)
            + "Details for the third document are included.",
            path="doc_2.txt",
        ),
        Doc(
            doc_id="doc_3.txt",
            kind="text",
            text=("botany ecosystem biodiversity habitat " * 18)
            + "A separate document about plant habitats.",
            path="doc_3.txt",
        ),
        Doc(
            doc_id="doc_4.txt",
            kind="text",
            text=("astronomy telescope galaxy orbit " * 18)
            + "A separate document about observing galaxies.",
            path="doc_4.txt",
        ),
    ]
    multidoc_pairs: list[tuple[str, str]] = []

    def capture_multidoc(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[GenItems] | type[OOSItems],
    ) -> GenItems | OOSItems:
        if prompt_file == "evalgen_multidoc.md":
            multidoc_pairs.append(
                (str(variables["doc_id_a"]), str(variables["doc_id_b"]))
            )
        return _mock_call_json(prompt_file, variables, schema)

    monkeypatch.setattr(evalgen, "call_json", capture_multidoc)

    evalgen.generate_evals_with_provenance(
        docs,
        requirements=None,
        n_target=12,
        seed=7,
    )

    assert multidoc_pairs == [("doc_0.txt", "doc_1.txt")]


def test_raises_when_more_than_half_of_generation_calls_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def always_fail(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[GenItems] | type[OOSItems],
    ) -> GenItems | OOSItems:
        raise RuntimeError("first generation error")

    monkeypatch.setattr(evalgen, "call_json", always_fail)

    with pytest.raises(RuntimeError, match="first generation error"):
        evalgen.generate_evals(_documents(), requirements=None, n_target=12)


def _round_case() -> EvalCase:
    return EvalCase(
        id="ans_001",
        category="answerable",
        question="What details are explicitly described?",
        expected_sources=["doc_0.txt"],
        expected_key_facts=["explicit detail"],
    )


def _report(generated: int, kept: int) -> EvalQAReport:
    return EvalQAReport(
        generated=generated,
        kept=kept,
        dropped=[],
        kept_by_category={
            "answerable": 0,
            "out_of_scope": 0,
            "edge_ambiguous": 0,
            "edge_multidoc": 0,
        },
        dropped_by_reason={},
    )


def test_generate_until_stops_when_minimum_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seeds: list[int] = []

    def generate_round(
        docs: list[Doc],
        requirements: object,
        n_target: int,
        seed: int,
        **kwargs: object,
    ) -> tuple[list[EvalCase], dict[str, list[str]]]:
        seeds.append(seed)
        if seed == 10:
            return [_round_case()], {"ans_001": ["explicit detail in source"]}
        additional_cases = [
            EvalCase(
                id="oos_001",
                category="out_of_scope",
                question="How do I renew a passport?",
                should_refuse=True,
            ),
            EvalCase(
                id="amb_001",
                category="edge_ambiguous",
                question="Which policy does the request refer to?",
                expected_key_facts=["explicit detail"],
            ),
            EvalCase(
                id="multi_001",
                category="edge_multidoc",
                question="How do both policies apply?",
                expected_key_facts=["explicit detail"],
            ),
        ]
        return additional_cases, {
            case.id: ["explicit detail in source"] for case in additional_cases
        }

    def keep_all(
        cases: list[EvalCase],
        provenance: dict[str, list[str]],
        all_chunks: list[object],
        **kwargs: object,
    ) -> tuple[list[EvalCase], EvalQAReport]:
        report = _report(len(cases), len(cases))
        category_counts = dict(report.kept_by_category)
        for case in cases:
            category_counts[case.category] += 1
        return cases, report.model_copy(update={"kept_by_category": category_counts})

    monkeypatch.setattr(evalgen, "generate_evals_with_provenance", generate_round)
    monkeypatch.setattr(evalgen.evalqa, "qa_filter", keep_all)

    cases, provenance, report = evalgen.generate_until(
        _documents(),
        requirements=None,
        min_kept=2,
        max_rounds=4,
        seed=10,
    )

    assert seeds == [10, 11]
    assert len(cases) == 4
    assert len(set(case.id for case in cases)) == len(cases)
    assert set(provenance) == {case.id for case in cases}
    assert report.rounds_used == 2
    assert report.target_met is True


def test_generate_until_returns_target_met_false_at_round_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def generate_round(
        docs: list[Doc],
        requirements: object,
        n_target: int,
        seed: int,
        **kwargs: object,
    ) -> tuple[list[EvalCase], dict[str, list[str]]]:
        return [_round_case()], {"ans_001": ["explicit detail in source"]}

    def keep_none(
        cases: list[EvalCase],
        provenance: dict[str, list[str]],
        all_chunks: list[object],
        **kwargs: object,
    ) -> tuple[list[EvalCase], EvalQAReport]:
        return [], _report(len(cases), 0)

    monkeypatch.setattr(evalgen, "generate_evals_with_provenance", generate_round)
    monkeypatch.setattr(evalgen.evalqa, "qa_filter", keep_none)

    cases, provenance, report = evalgen.generate_until(
        _documents(),
        requirements=None,
        min_kept=2,
        max_rounds=3,
    )

    assert cases == []
    assert provenance == {}
    assert report.rounds_used == 3
    assert report.target_met is False
    assert report.generated == 3
    coverage_drop = next(
        drop for drop in report.dropped if drop.reason == "category_coverage_unmet"
    )
    assert "answerable" in coverage_drop.detail
    assert report.dropped_by_reason["category_coverage_unmet"] == 1


def test_generate_until_reports_unavailable_multidoc_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    only_doc = [
        Doc(
            doc_id="only.txt",
            kind="text",
            text="A sufficiently detailed source. " * 12,
            path="only.txt",
        )
    ]

    def generate_round(
        docs: list[Doc],
        requirements: object,
        n_target: int,
        seed: int,
        **kwargs: object,
    ) -> tuple[list[EvalCase], dict[str, list[str]]]:
        cases = [
            _round_case(),
            EvalCase(
                id="oos_001",
                category="out_of_scope",
                question="How do I renew a passport?",
                should_refuse=True,
            ),
            EvalCase(
                id="amb_001",
                category="edge_ambiguous",
                question="Which policy does the request refer to?",
                expected_key_facts=["explicit detail"],
            ),
        ]
        return cases, {case.id: ["explicit detail"] for case in cases}

    def keep_all(
        cases: list[EvalCase],
        provenance: dict[str, list[str]],
        all_chunks: list[object],
        **kwargs: object,
    ) -> tuple[list[EvalCase], EvalQAReport]:
        category_counts = {
            category: sum(case.category == category for case in cases)
            for category in (
                "answerable",
                "out_of_scope",
                "edge_ambiguous",
                "edge_multidoc",
            )
        }
        return cases, EvalQAReport(
            generated=len(cases),
            kept=len(cases),
            dropped=[],
            kept_by_category=category_counts,
            dropped_by_reason={},
        )

    monkeypatch.setattr(evalgen, "generate_evals_with_provenance", generate_round)
    monkeypatch.setattr(evalgen.evalqa, "qa_filter", keep_all)

    cases, _, report = evalgen.generate_until(
        only_doc,
        requirements=None,
        min_kept=3,
        max_rounds=2,
    )

    assert len(cases) == 3
    assert report.target_met is True
    assert report.dropped_by_reason["category_coverage_unavailable"] == 1
    assert "edge_multidoc" in report.dropped[-1].detail


def test_evalgen_prompts_render_without_unresolved_placeholders() -> None:
    prompt_variables: dict[str, dict[str, str | int]] = {
        "evalgen_answerable.md": {
            "operation": "generate",
            "n": 1,
            "doc_id": "policy.txt",
            "chunk_text": "The passage text.",
            "avoid": "(none)",
            "fact_candidates": "[]",
        },
        "evalgen_multidoc.md": {
            "doc_id_a": "a.txt",
            "chunk_a": "Passage A.",
            "doc_id_b": "b.txt",
            "chunk_b": "Passage B.",
            "avoid": "(none)",
        },
        "evalgen_ambiguous.md": {
            "operation": "generate",
            "doc_id": "policy.txt",
            "chunk_text": "The passage text.",
            "avoid": "(none)",
            "fact_candidates": "[]",
        },
        "evalgen_out_of_scope.md": {
            "operation": "generate",
            "scope": "a document assistant",
            "audience": "general users",
            "must_answer_topics": "[]",
            "unsupported_topics": "[]",
            "must_refuse_topics": "[]",
            "doc_overview": "Document overview.",
            "n": 3,
            "candidates": "[]",
            "avoid_questions": "[]",
        },
    }

    for prompt_file, variables in prompt_variables.items():
        assert (PROMPTS_DIR / prompt_file).is_file()
        assert "{{" not in llm.render(prompt_file, variables)
