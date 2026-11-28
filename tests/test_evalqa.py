from typing import Literal

from forgeai.evalqa import qa_filter
from forgeai.loader import Chunk
from forgeai.schemas import EvalCase


def _chunk(text: str) -> Chunk:
    return Chunk(chunk_id="policy.txt::0", doc_id="policy.txt", text=text)


def _case(
    case_id: str,
    question: str,
    expected_key_facts: list[str],
    category: Literal[
        "answerable", "out_of_scope", "edge_ambiguous", "edge_multidoc"
    ] = "answerable",
) -> EvalCase:
    return EvalCase(
        id=case_id,
        category=category,
        question=question,
        expected_sources=["policy.txt"] if category != "out_of_scope" else [],
        expected_key_facts=expected_key_facts,
        should_refuse=category == "out_of_scope",
    )


def test_case_with_fact_missing_from_provenance_is_dropped() -> None:
    case = _case(
        "missing",
        "How many annual leave days are provided?",
        ["30 annual leave days"],
    )

    kept, report = qa_filter(
        [case],
        {"missing": ["Employees receive 20 paid days of annual leave each year."]},
        [_chunk("Employees receive 20 paid days of annual leave each year.")],
    )

    assert kept == []
    assert report.dropped[0].reason == "fact_not_in_source"


def test_correct_case_is_kept() -> None:
    source = "Employees receive 20 paid days of annual leave each year."
    case = _case(
        "correct",
        "How many paid annual leave days do employees receive?",
        ["20 paid days"],
    )

    kept, report = qa_filter(
        [case],
        {"correct": [source]},
        [_chunk(source)],
    )

    assert kept == [case]
    assert report.kept == 1
    assert report.dropped == []


def test_duplicate_question_is_dropped() -> None:
    source = "Employees receive 20 paid days of annual leave each year."
    cases = [
        _case(
            "first",
            "How many annual leave days are provided?",
            ["20 paid days"],
        ),
        _case(
            "second",
            "How many annual leave days are granted?",
            ["20 paid days"],
        ),
    ]

    kept, report = qa_filter(
        cases,
        {"first": [source], "second": [source]},
        [_chunk(source)],
    )

    assert [case.id for case in kept] == ["first"]
    assert report.dropped[0].case_id == "second"
    assert report.dropped[0].reason == "duplicate"


def test_shared_sick_leave_facts_mark_different_questions_as_duplicates() -> None:
    source = (
        "Employees may take 5 sick leave days without a certificate. "
        "Notify your supervisor promptly when illness prevents work. "
        "Sick leave requests are recorded in the leave portal."
    )
    cases = [
        _case(
            "sick_a",
            "What is the certificate-free sick absence limit?",
            ["5 sick leave days", "without a certificate"],
        ),
        _case(
            "sick_b",
            "Where should illness-related leave be reported?",
            ["5 sick leave days", "notify your supervisor"],
        ),
    ]

    kept, report = qa_filter(
        cases,
        {"sick_a": [source], "sick_b": [source]},
        [_chunk(source)],
    )

    assert [case.id for case in kept] == ["sick_a"]
    assert report.dropped[0].case_id == "sick_b"
    assert report.dropped[0].reason == "duplicate"


def test_oos_question_matching_a_chunk_strongly_is_dropped() -> None:
    source = (
        "The annual leave allowance amount is 20 paid days each year. "
        "Annual leave requests must be submitted through the staff portal."
    )
    case = _case(
        "oos",
        "What is the annual leave allowance amount?",
        [],
        category="out_of_scope",
    )

    kept, report = qa_filter([case], {"oos": []}, [_chunk(source)])

    assert kept == []
    assert report.dropped[0].reason == "oos_answerable_from_docs"
    assert "Top BM25 score:" in report.dropped[0].detail


def test_oos_near_miss_with_missing_corpus_term_is_kept() -> None:
    source = (
        "Annual leave paid days sick benefit allowance employee request portal. "
        "These benefits are described."
    )
    case = _case(
        "near_miss",
        "What annual leave paid days sick benefit allowance employee teleportation?",
        [],
        category="out_of_scope",
    )

    kept, report = qa_filter([case], {"near_miss": []}, [_chunk(source)])

    assert kept == [case]
    assert report.dropped == []


def test_filter_output_is_deterministic() -> None:
    source = "Employees receive 20 paid days of annual leave each year."
    cases = [
        _case(
            "correct",
            "How many paid annual leave days do employees receive?",
            ["20 paid days"],
        ),
        _case(
            "missing",
            "How many sick leave days are allowed?",
            ["8 sick leave days"],
        ),
        _case("oos", "What is the annual leave allowance amount?", [], "out_of_scope"),
    ]
    provenance = {
        "correct": [source],
        "missing": [source],
        "oos": [],
    }
    all_chunks = [_chunk(source)]

    first_result = qa_filter(cases, provenance, all_chunks)
    second_result = qa_filter(cases, provenance, all_chunks)

    assert first_result == second_result
