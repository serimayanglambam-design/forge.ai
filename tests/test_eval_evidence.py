import json
from pathlib import Path

from forgeai import evalgen, evalqa, judge
from forgeai.eval_evidence import build_candidates
from forgeai.loader import chunk_all, load_folder
from forgeai.schemas import EvalCase, Requirements


def _qa(cases, chunks):
    return evalqa.qa_filter(
        cases,
        {case.id: list(dict.fromkeys(item.quote for item in case.evidence)) for case in cases},
        chunks,
        source_candidates={case.id: case for case in cases},
    )


def test_hr_source_fallback_has_distinct_valid_intents_and_two_source_evidence():
    docs = load_folder(str(Path(__file__).resolve().parents[1] / "data" / "hr_policy"))
    chunks = chunk_all(docs, size=700, overlap=0)
    candidates = build_candidates(docs, chunks)
    kept, report = _qa(candidates, chunks)
    assert len(kept) >= 20
    assert {case.category for case in kept} == {"answerable", "edge_ambiguous", "edge_multidoc"}
    assert len({case.question for case in kept}) == len(kept)
    pair = next(case for case in kept if case.category == "edge_multidoc")
    assert len({item.doc_id for item in pair.evidence}) == 2
    assert len(pair.expected_key_facts) == 2
    broken = pair.model_copy(update={"expected_sources": [pair.expected_sources[0]]})
    rejected, broken_report = _qa([broken], chunks)
    assert rejected == []
    assert broken_report.dropped_by_reason == {"invalid_evidence_reference": 1}
    assert report.kept == len(kept)


def test_csv_uses_unique_row_keys_and_deduplicates_equivalent_evidence(tmp_path):
    (tmp_path / "instruments.csv").write_text(
        "instrument_id,voltage,mounting\nAX-01,24,wall\nAX-02,48,rack\n",
        encoding="utf-8",
    )
    docs = load_folder(str(tmp_path))
    chunks = chunk_all(docs, size=700, overlap=0)
    cases = build_candidates(docs, chunks)
    case = next(case for case in cases if case.expected_key_facts == ["voltage: 24"])
    extra = case.model_copy(update={"id": "duplicate", "question": "Give the voltage for instrument AX-01."})
    kept, qa = _qa([*cases, extra], chunks)
    assert len(kept) == 4
    assert "AX-01" in case.question
    assert "voltage: 24" in case.evidence[0].quote
    assert qa.dropped_by_reason == {"duplicate": 1}


def test_scope_and_coverage_allow_a_one_document_suite(tmp_path, monkeypatch):
    source = "Calibration rules\n" + "\n\n".join(
        f"{i}. Valve {i}\n\nThe inspection period for valve {i} is {i + 2} days."
        for i in range(1, 25)
    ) + "\n\n30. Enclosure limits\n\nThe enclosure limit is 30 kg in summer and 40 kg in winter."
    (tmp_path / "calibration.txt").write_text(source, encoding="utf-8")
    docs = load_folder(str(tmp_path))
    requirements = Requirements(
        scope="Answer questions about valve calibration.", audience="Technicians", tone="Direct",
        must_answer_topics=["Valve calibration"], must_refuse_topics=[],
    )

    def generation(prompt, variables, schema):
        assert prompt == "evalgen_out_of_scope.md"
        return schema(items=[{"question": "How do I apply for a passport?", "kind": "off_topic"}])

    def validate(prompt, variables, schema):
        candidates = json.loads(variables["candidates"])
        return schema(items=[
            {"case_id": item["case_id"], "classification": "genuinely_out_of_scope",
             "scope_evidence": "scope[0]", "reason": "A passport application is outside calibration.",
             "reviewed_passage_ids": [p["passage_id"] for p in item["retrieved_passages"]]}
            for item in candidates
        ])

    monkeypatch.setattr(evalgen, "call_json", generation)
    monkeypatch.setattr(evalqa, "call_json", validate)
    cases, _, report = evalgen.generate_until(docs, requirements)
    assert len(cases) >= 20
    assert report.target_met
    assert set(report.infeasible_categories) == {"edge_multidoc"}
    assert {case.category for case in cases} == {"answerable", "edge_ambiguous", "out_of_scope"}


def test_wrapped_facts_and_identical_or_conflicting_quantities():
    fact = "Mothers receive 26 weeks of paid maternity leave."
    assert evalqa.normalize_expected_fact(json.dumps({"fact": fact})) == fact
    case = EvalCase(id="bad", category="answerable", question="How many weeks of leave?",
                    expected_key_facts=["{fact: nonsense}"])
    kept, report = evalqa.qa_filter([case], {}, [])
    assert kept == []
    assert report.dropped_by_reason == {"malformed_expected_fact": 1}
    assert judge._match_expected_fact(fact, fact) == "match"
    assert judge._match_expected_fact(fact, fact.replace("26", "3")) == "mismatch"
    assert judge._match_expected_fact(fact, fact + " Mothers receive 3 weeks of paid maternity leave.") == "mismatch"



def test_budget_stop_preserves_generated_case_as_unreviewed(monkeypatch):
    from forgeai.llm import ResourceBudget, resource_budget_scope
    from forgeai.loader import Doc

    doc = Doc(
        doc_id="records.txt", path="records.txt", kind="text",
        text="The inspection interval is 12 days. " * 8,
    )
    budget = ResourceBudget(max_llm_calls=1)

    def generate(prompt, variables, schema):
        request = budget.begin_request(prompt)
        budget.finish_request(request, success=True)
        return schema(items=[{
            "question": "What is the inspection interval?",
            "expected_key_facts": ["12 days"],
        }])

    monkeypatch.setattr(evalgen, "call_json", generate)
    with resource_budget_scope(budget):
        cases, _, report = evalgen.generate_until([doc], None, min_kept=3)
    assert budget.budget_exhausted
    assert cases == []
    assert not report.target_met
    assert len(report.candidates) == 1
    assert report.unreviewed_case_ids == [report.candidates[0].id]
    assert report.candidate_provenance[report.candidates[0].id]



def test_hr_fills_all_four_categories_with_only_the_refusal_deficit(monkeypatch):
    docs = load_folder(str(Path(__file__).resolve().parents[1] / "data" / "hr_policy"))
    requirements = Requirements(
        scope="Explain company code of conduct, leave, and business travel policies.",
        audience="Employees", tone="Direct", must_answer_topics=["Company policy"],
        must_refuse_topics=["Bereavement leave and jury duty leave requests"],
    )
    calls = []

    def generate(prompt, variables, schema):
        calls.append(prompt)
        assert prompt == "evalgen_out_of_scope.md"
        return schema(items=[{
            "question": "Is there a leave allowance for jury duty?",
            "kind": "near_miss",
        }])

    monkeypatch.setattr(evalgen, "call_json", generate)
    cases, _, report = evalgen.generate_until(docs, requirements)
    assert calls == ["evalgen_out_of_scope.md"]
    assert report.target_met and len(cases) >= 20
    assert set(report.required_categories) == {
        "answerable", "edge_ambiguous", "edge_multidoc", "out_of_scope",
    }
    assert not report.infeasible_categories
