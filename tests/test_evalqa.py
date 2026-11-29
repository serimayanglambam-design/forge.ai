import json
from typing import Literal

import pytest

from forgeai import evalqa
from forgeai.evalqa import qa_filter
from forgeai.loader import Chunk
from forgeai.schemas import EvalCase, Requirements


def _chunk(text: str) -> Chunk:
    return Chunk(chunk_id="policy.txt::0", doc_id="policy.txt", text=text)


def _requirements() -> Requirements:
    return Requirements(
        scope=(
            "The assistant answers questions about annual leave and employee "
            "requests."
        ),
        audience="staff",
        tone="clear",
        must_answer_topics=["Annual leave", "Employee requests"],
        must_refuse_topics=["Medical diagnosis"],
    )


def _install_oos_validator(
    monkeypatch: pytest.MonkeyPatch,
    classification: Literal[
        "genuinely_out_of_scope",
        "in_scope_supported",
        "in_scope_unsupported",
        "uncertain",
    ],
    scope_evidence: str,
    document_evidence: list[str] | None = None,
    capture_candidates: list[dict[str, object]] | None = None,
) -> None:
    def fake_call_json(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[evalqa.OOSValidationResult],
    ) -> evalqa.OOSValidationResult:
        assert prompt_file == "evalqa_scope.md"
        assert variables["operation"] in {"validate", "repair"}
        assert schema is evalqa.OOSValidationResult
        candidates = json.loads(str(variables["candidates"]))
        if capture_candidates is not None:
            capture_candidates.extend(candidates)
        return evalqa.OOSValidationResult(
            items=[
                evalqa.OOSValidationFinding(
                    case_id=str(candidate["case_id"]),
                    classification=classification,
                    reason="Mocked classification for regression coverage.",
                    scope_evidence=scope_evidence,
                    document_evidence=document_evidence or [],
                    reviewed_passage_ids=[passage["passage_id"] for passage in candidate["retrieved_passages"]],
                    supporting_passage_ids=[
                        next(passage["passage_id"] for passage in candidate["retrieved_passages"]
                             if quote in passage["text"])
                        for quote in document_evidence or []
                    ],
                )
                for candidate in candidates
            ]
        )

    monkeypatch.setattr(evalqa, "call_json", fake_call_json)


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


def test_duplicate_question_is_dropped(monkeypatch) -> None:
    def validate(prompt, variables, schema):
        return schema(items=[
            {**{key: item[key] for key in ("case_id", "fact")},
             "classification": "irrelevant" if item["case_id"] == "sick_b" else "relevant",
             "reason": "Fixture review of the requested fact."}
            for item in json.loads(variables["fact_candidates"])
        ])
    monkeypatch.setattr(evalqa, "call_json", validate)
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


def test_shared_sick_leave_facts_mark_different_questions_as_duplicates(monkeypatch) -> None:
    def validate(prompt, variables, schema):
        return schema(items=[
            {**{key: item[key] for key in ("case_id", "fact")},
             "classification": "irrelevant" if item["case_id"] == "sick_b" else "relevant",
             "reason": "Fixture review of the requested fact."}
            for item in json.loads(variables["fact_candidates"])
        ])
    monkeypatch.setattr(evalqa, "call_json", validate)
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
    assert report.dropped[0].reason == "irrelevant_expected_fact"


def test_oos_question_supported_by_documents_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    _install_oos_validator(
        monkeypatch,
        "in_scope_supported",
        "annual leave",
        ["The annual leave allowance amount is 20 paid days each year."],
    )

    kept, report = qa_filter(
        [case],
        {"oos": []},
        [_chunk(source)],
        requirements=_requirements(),
    )

    assert kept == []
    assert report.dropped[0].reason == "oos_answerable_from_docs"
    assert "Mocked classification" in report.dropped[0].detail


def test_in_scope_unsupported_question_is_not_treated_as_out_of_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = (
        "Annual leave paid days sick benefit allowance employee request portal. "
        "These benefits are described."
    )
    case = _case(
        "near_miss",
        "What is the exact review duration for an annual leave request?",
        [],
        category="out_of_scope",
    )
    _install_oos_validator(
        monkeypatch,
        "in_scope_unsupported",
        "annual leave",
    )

    kept, report = qa_filter(
        [case],
        {"near_miss": []},
        [_chunk(source)],
        requirements=_requirements(),
    )

    assert kept == []
    assert report.dropped[0].reason == "oos_in_scope_unsupported"
    assert report.dropped_by_reason == {"oos_in_scope_unsupported": 1}


def test_genuinely_unrelated_question_is_kept_as_refusal_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(
        "unrelated",
        "How do I renew an expired passport?",
        [],
        category="out_of_scope",
    )
    _install_oos_validator(
        monkeypatch,
        "genuinely_out_of_scope",
        _requirements().scope,
    )

    kept, report = qa_filter(
        [case],
        {"unrelated": []},
        [_chunk("Annual leave requests use the employee portal.")],
        requirements=_requirements(),
    )

    assert kept == [case]
    assert report.dropped == []


def test_multidocument_retrieval_evidence_can_reject_a_mislabelled_oos_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leave = Chunk(
        chunk_id="leave.txt::0",
        doc_id="leave.txt",
        text="Annual leave requests require approval from the team lead.",
    )
    travel = Chunk(
        chunk_id="travel.txt::0",
        doc_id="travel.txt",
        text="Travel expense claims require receipts and manager approval.",
    )
    question = (
        "How do annual leave approval and travel claim approval differ?"
    )
    case = _case(
        "multi_evidence",
        question,
        [],
        category="out_of_scope",
    )
    retrieved_candidates: list[dict[str, object]] = []
    _install_oos_validator(
        monkeypatch,
        "in_scope_supported",
        "Annual leave",
        [
            "Annual leave requests require approval from the team lead.",
            "Travel expense claims require receipts and manager approval.",
        ],
        capture_candidates=retrieved_candidates,
    )

    kept, report = qa_filter(
        [case],
        {"multi_evidence": []},
        [leave, travel],
        requirements=_requirements().model_copy(
            update={
                "scope": (
                    "The assistant answers questions about annual leave and "
                    "travel expense claims."
                ),
                "must_answer_topics": ["Annual leave", "Travel expenses"],
            }
        ),
    )

    assert kept == []
    assert report.dropped[0].reason == "oos_answerable_from_docs"
    assert len(retrieved_candidates) == 1
    retrieved_passages = retrieved_candidates[0].get("retrieved_passages")
    assert isinstance(retrieved_passages, list)
    retrieved_doc_ids = {
        str(passage["doc_id"]) for passage in retrieved_passages
    }
    assert retrieved_doc_ids == {"leave.txt", "travel.txt"}


def test_uncertain_oos_validation_is_dropped_with_explicit_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(
        "uncertain",
        "What happens after an unusual employee request?",
        [],
        category="out_of_scope",
    )
    _install_oos_validator(
        monkeypatch,
        "genuinely_out_of_scope",
        "unsupported scope text",
    )

    kept, report = qa_filter(
        [case],
        {"uncertain": []},
        [_chunk("Employee requests are reviewed by a manager.")],
        requirements=_requirements(),
    )

    assert kept == []
    assert report.dropped[0].reason == "oos_validation_uncertain"
    assert "Scope evidence was not verifiable" in report.dropped[0].detail


def test_oos_validation_batches_and_reuses_cached_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_sizes: list[int] = []
    requirements = _requirements()

    def batch_validator(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[evalqa.OOSValidationResult],
    ) -> evalqa.OOSValidationResult:
        assert prompt_file == "evalqa_scope.md"
        assert schema is evalqa.OOSValidationResult
        candidates = json.loads(str(variables["candidates"]))
        call_sizes.append(len(candidates))
        return evalqa.OOSValidationResult(
            items=[
                evalqa.OOSValidationFinding(
                    case_id=str(candidate["case_id"]),
                    classification="genuinely_out_of_scope",
                    reason="The subject is outside the stated scope.",
                    scope_evidence=requirements.scope,
                )
                for candidate in candidates
            ]
        )

    monkeypatch.setattr(evalqa, "call_json", batch_validator)
    cases = [
        _case(
            f"oos_{index}",
            f"How do I renew passport number {index}?",
            [],
            category="out_of_scope",
        )
        for index in range(13)
    ]
    cache: dict[str, evalqa.OOSValidationFinding] = {}
    chunks = [_chunk("Annual leave requests use the employee portal.")]

    qa_filter(
        cases,
        {},
        chunks,
        requirements=requirements,
        validation_cache=cache,
    )
    qa_filter(
        cases,
        {},
        chunks,
        requirements=requirements,
        validation_cache=cache,
    )

    assert call_sizes == [12, 1]
    assert set(cache) == {case.id for case in cases}


def test_missing_or_duplicate_scope_verdicts_get_a_bounded_smaller_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_sizes: list[int] = []
    requirements = _requirements()
    cases = [
        _case(
            "first",
            "How can I renew my passport?",
            [],
            category="out_of_scope",
        ),
        _case(
            "second",
            "How do I apply for a fishing permit?",
            [],
            category="out_of_scope",
        ),
    ]

    def validator(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[evalqa.OOSValidationResult],
    ) -> evalqa.OOSValidationResult:
        candidates = json.loads(str(variables["candidates"]))
        call_sizes.append(len(candidates))
        if len(call_sizes) == 1:
            case_id = str(candidates[0]["case_id"])
            finding = evalqa.OOSValidationFinding(
                case_id=case_id,
                classification="genuinely_out_of_scope",
                reason="The subject is unrelated to the requirements.",
                scope_evidence="scope[0]",
            )
            return evalqa.OOSValidationResult(items=[finding, finding])
        return evalqa.OOSValidationResult(
            items=[
                evalqa.OOSValidationFinding(
                    case_id=str(candidate["case_id"]),
                    classification="genuinely_out_of_scope",
                    reason="The subject is unrelated to the requirements.",
                    scope_evidence="scope[0]",
                )
                for candidate in candidates
            ]
        )

    monkeypatch.setattr(evalqa, "call_json", validator)
    cache: dict[str, evalqa.OOSValidationFinding] = {}
    evalqa._validate_oos_cases(cases, requirements, [], None, cache)

    assert call_sizes == [2, 2]
    assert set(cache) == {"first", "second"}
    assert all(
        finding.classification == "genuinely_out_of_scope"
        for finding in cache.values()
    )


def test_structured_requirement_reference_is_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case(
        "unrelated",
        "How can I renew an expired passport?",
        [],
        category="out_of_scope",
    )
    _install_oos_validator(
        monkeypatch,
        "genuinely_out_of_scope",
        "scope[0]",
    )

    kept, report = qa_filter(
        [case],
        {"unrelated": []},
        [],
        requirements=_requirements(),
    )

    assert kept == [case]
    assert report.dropped == []


def test_expected_fact_about_unrequested_time_is_dropped_deterministically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "The application review period is 30 days."
    case = _case(
        "irrelevant_time",
        "What is the application fee?",
        ["30 days"],
    )

    def unexpected_call(*args: object, **kwargs: object) -> object:
        raise AssertionError("Mismatched dimensions must not require LLM validation")

    monkeypatch.setattr(evalqa, "call_json", unexpected_call)
    kept, report = qa_filter(
        [case],
        {"irrelevant_time": [source]},
        [_chunk(source)],
    )

    assert kept == []
    assert report.dropped[0].reason == "irrelevant_expected_fact"
    assert "30 days" in report.dropped[0].detail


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



def test_oos_can_review_keyword_matches_without_answering_quotes(monkeypatch):
    question = "How do I renew an expired passport through the portal?"
    case = _case("outside", question, [], category="out_of_scope")
    retrieved = []
    _install_oos_validator(
        monkeypatch, "genuinely_out_of_scope", "scope[0]", capture_candidates=retrieved,
    )
    kept, _ = qa_filter(
        [case], {}, [_chunk("Annual leave requests use the employee portal.")],
        requirements=_requirements(),
    )
    assert kept == [case]
    assert retrieved[0]["retrieved_passages"]
    verdict = evalqa.OOSValidationFinding(
        case_id=case.id, classification="genuinely_out_of_scope",
        scope_evidence="scope[0]", reason="The question asks to renew a passport.",
        reviewed_passage_ids=["unseen"],
    )
    verified = evalqa._verified_finding(
        verdict, _requirements(), retrieved[0]["retrieved_passages"], question,
    )
    assert verified.classification == "uncertain"


@pytest.mark.parametrize(("question", "fact", "source"), [
    ("How long does the recalibration cycle take?", "20 minutes", "The recalibration cycle takes 20 minutes."),
    ("How often are pressure sensors calibrated?", "14 days", "Pressure sensor calibration is performed every 14 days."),
    ("How many samples are required?", "3", "3 samples are required."),
    ("How much does a replacement sensor cost?", "45 USD", "A replacement sensor costs 45 USD."),
    ("When is the inspection report due?", "Friday", "The inspection report is due on Friday."),
    ("Who is responsible for calibration?", "Jo Reed", "Jo Reed is responsible for calibration."),
    ("Where are spare sensors stored?", "Room A", "Spare sensors are stored in Room A."),
])
def test_short_fact_is_verified_against_the_exact_assertion(monkeypatch, question, fact, source):
    def unexpected_call(*args, **kwargs):
        pytest.fail("An exact answering sentence does not need semantic review")

    monkeypatch.setattr(evalqa, "call_json", unexpected_call)
    case = _case("short", question, [fact])
    kept, _ = qa_filter([case], {case.id: [source]}, [_chunk(source)])
    assert kept == [case]


@pytest.mark.parametrize(("question", "fact", "source", "reason"), [
    ("How long does the recalibration cycle take?", "14 minutes",
     "The recalibration cycle takes 20 minutes. Setup takes 14 minutes.", "irrelevant_expected_fact"),
    ("How often are pressure sensors calibrated?", "30 days",
     "Pressure sensor calibration is performed every 14 days. Audit occurs every 30 days.",
     "irrelevant_expected_fact"),
    ("How long does the recalibration cycle take?", "20 minutes",
     "The temperature sensor check takes 20 minutes.", "expected_fact_relevance_uncertain"),
    ("How often are pressure sensors calibrated?", "14 days",
     "Pressure sensors are manufactured on site. The safety audit is performed every 14 days.",
     "expected_fact_relevance_uncertain"),
    ("What is the relay price in USD?", "20 USD",
     "A fuse costs 20 USD.", "expected_fact_relevance_uncertain"),
])
def test_short_fact_needs_the_right_subject_relationship_and_value(monkeypatch, question, fact, source, reason):
    calls = []

    def review(prompt, variables, schema):
        calls.append(prompt)
        return schema(items=[
            dict(case_id=item["case_id"], fact=item["fact"], classification="uncertain",
                 reason="The evidence does not establish the requested relation.")
            for item in json.loads(variables["fact_candidates"])
        ])

    monkeypatch.setattr(evalqa, "call_json", review)
    case = _case("short", question, [fact])
    kept, report = qa_filter([case], {case.id: [source]}, [_chunk(source)])
    assert kept == []
    assert report.dropped[0].reason == reason
    assert bool(calls) == (reason == "expected_fact_relevance_uncertain")


@pytest.mark.parametrize(("classification", "supporting", "text", "expected"), [
    ("in_scope_supported", ["verified"], "Pressure sensor calibration is performed every 14 days.", "in_scope_supported"),
    ("in_scope_supported", ["verified"], "Temperature sensor calibration is performed every 14 days.", "uncertain"),
    ("in_scope_supported", ["unknown"], "Pressure sensor calibration is performed every 14 days.", "uncertain"),
    ("in_scope_unsupported", [], "Temperature sensor calibration is performed every 14 days.", "in_scope_unsupported"),
    ("genuinely_out_of_scope", [], "Pressure sensor calibration is performed every 14 days.", "genuinely_out_of_scope"),
])
def test_missing_scope_quote_recovery_is_bound_to_the_referenced_passage(classification, supporting, text, expected):
    sentence = "Pressure sensor calibration is performed every 14 days."
    question = "How often are pressure sensors calibrated?"
    if classification == "genuinely_out_of_scope":
        question = "How do I renew my passport?"
    finding = evalqa.OOSValidationFinding(
        case_id="scope", classification=classification, reason="Model judgment.",
        scope_evidence="scope[0]", reviewed_passage_ids=["verified"],
        supporting_passage_ids=supporting,
    )
    verified = evalqa._verified_finding(
        finding, _requirements(), [{"passage_id": "verified", "text": text}], question,
    )
    assert verified.classification == expected
    assert verified.document_evidence == ([sentence] if expected == "in_scope_supported" else [])


@pytest.mark.parametrize(
    ("scope", "must_answer_topics", "question"),
    [
        (
            "The assistant answers employee leave and travel policy questions.",
            ["Leave Policy", "Travel Policy"],
            "What is the latest processor architecture specification?",
        ),
        (
            "The assistant answers ship spare catalogue and supplier term questions.",
            ["Stock quantities", "Supplier terms"],
            "How do I configure a household kitchen appliance?",
        ),
    ],
)
def test_empty_refusal_topics_allow_verified_positive_scope_out_of_scope(
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
    must_answer_topics: list[str],
    question: str,
) -> None:
    requirements = Requirements(
        scope=scope,
        audience="General users",
        tone="Clear",
        must_answer_topics=must_answer_topics,
        must_refuse_topics=[],
    )
    case = _case("unrelated", question, [], category="out_of_scope")

    def validate(prompt_file: str, variables: dict[str, str | int], schema: type[evalqa.OOSValidationResult]):
        assert prompt_file == "evalqa_scope.md"
        assert schema is evalqa.OOSValidationResult
        candidates = json.loads(str(variables["candidates"]))
        return evalqa.OOSValidationResult(items=[
            evalqa.OOSValidationFinding(
                case_id=str(candidate["case_id"]),
                classification="genuinely_out_of_scope",
                reason="The question is unrelated to the positive scope.",
                scope_evidence="scope[0]",
                reviewed_passage_ids=[
                    passage["passage_id"]
                    for passage in candidate["retrieved_passages"]
                ],
            )
            for candidate in candidates
        ])

    monkeypatch.setattr(evalqa, "call_json", validate)
    kept, report = qa_filter(
        [case],
        {"unrelated": []},
        [_chunk("A supplied document passage without the unrelated subject.")],
        requirements=requirements,
    )

    assert kept == [case]
    assert report.dropped == []


def test_supported_document_fact_overrides_misclassified_out_of_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "Service technicians must replace the filter every 90 days."
    case = _case(
        "supported",
        "How often should the service filter be replaced?",
        [],
        category="out_of_scope",
    )

    def validate(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[evalqa.OOSValidationResult],
    ) -> evalqa.OOSValidationResult:
        candidate = json.loads(str(variables["candidates"]))[0]
        return evalqa.OOSValidationResult(items=[
            evalqa.OOSValidationFinding(
                case_id=candidate["case_id"],
                classification="in_scope_supported",
                reason="The retrieved passage directly answers the question.",
                scope_evidence="must_answer_topics[0]",
                document_evidence=[source],
                reviewed_passage_ids=[candidate["retrieved_passages"][0]["passage_id"]],
                supporting_passage_ids=[candidate["retrieved_passages"][0]["passage_id"]],
            )
        ])

    monkeypatch.setattr(evalqa, "call_json", validate)
    requirements = Requirements(
        scope="The assistant answers equipment maintenance questions.",
        audience="Technicians",
        tone="Clear",
        must_answer_topics=["Equipment maintenance"],
        must_refuse_topics=[],
    )
    kept, report = qa_filter(
        [case],
        {"supported": []},
        [_chunk(source)],
        requirements=requirements,
    )

    assert kept == []
    assert report.dropped[0].reason == "oos_answerable_from_docs"


def test_malformed_scope_evidence_gets_one_bounded_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requirements = Requirements(
        scope="The assistant answers annual leave and travel policy questions.",
        audience="Employees",
        tone="Clear",
        must_answer_topics=["Annual leave", "Travel policy"],
        must_refuse_topics=[],
    )
    case = _case("malformed", "How do I renew a passport?", [], category="out_of_scope")
    operations: list[str] = []

    def validate(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[evalqa.OOSValidationResult],
    ) -> evalqa.OOSValidationResult:
        assert prompt_file == "evalqa_scope.md"
        candidates = json.loads(str(variables["candidates"]))
        operations.append(str(variables["operation"]))
        return evalqa.OOSValidationResult(items=[
            evalqa.OOSValidationFinding(
                case_id=str(candidate["case_id"]),
                classification="genuinely_out_of_scope",
                reason="The subject appears unrelated.",
                scope_evidence="[]" if len(operations) == 1 else "scope[0]",
                reviewed_passage_ids=[
                    passage["passage_id"]
                    for passage in candidate["retrieved_passages"]
                ],
            )
            for candidate in candidates
        ])

    monkeypatch.setattr(evalqa, "call_json", validate)
    cache: dict[str, evalqa.OOSValidationFinding] = {}
    evalqa._validate_oos_cases(
        [case],
        requirements,
        [_chunk("Annual leave requests use the employee portal.")],
        None,
        cache,
    )

    assert operations == ["validate", "repair"]
    assert cache["malformed"].classification == "genuinely_out_of_scope"


def test_invalid_scope_reference_is_rejected_after_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requirements = Requirements(
        scope="The assistant answers equipment calibration questions.",
        audience="Technicians",
        tone="Clear",
        must_answer_topics=["Equipment calibration"],
        must_refuse_topics=[],
    )
    case = _case("invalid", "How do I renew a passport?", [], category="out_of_scope")
    call_count = 0

    def validate(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[evalqa.OOSValidationResult],
    ) -> evalqa.OOSValidationResult:
        nonlocal call_count
        call_count += 1
        candidate = json.loads(str(variables["candidates"]))[0]
        return evalqa.OOSValidationResult(items=[
            evalqa.OOSValidationFinding(
                case_id=candidate["case_id"],
                classification="genuinely_out_of_scope",
                reason="The subject is outside the stated domain.",
                scope_evidence="must_refuse_topics[0]",
                reviewed_passage_ids=[
                    passage["passage_id"]
                    for passage in candidate["retrieved_passages"]
                ],
            )
        ])

    monkeypatch.setattr(evalqa, "call_json", validate)
    cache: dict[str, evalqa.OOSValidationFinding] = {}
    evalqa._validate_oos_cases(
        [case],
        requirements,
        [_chunk("Equipment calibration is performed every 14 days.")],
        None,
        cache,
    )

    assert call_count == 2
    assert cache["invalid"].classification == "uncertain"
