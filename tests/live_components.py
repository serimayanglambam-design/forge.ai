"""Opt-in local model component checks. Run this file explicitly with pytest."""

import json
from contextlib import contextmanager
from pathlib import Path

from forgeai import evalgen, evalqa
from forgeai.llm import ResourceBudget, resource_budget_scope
from forgeai.loader import Chunk, Doc, chunk_all, load_folder
from forgeai.retrieval import Retriever
from forgeai.runner import Agent
from forgeai.schemas import AgentDefinition, EvalCase, OutputContract, Requirements, RetrievalConfig


@contextmanager
def limited(calls, seconds):
    budget = ResourceBudget(
        max_llm_calls=calls, max_runtime_seconds=seconds, request_timeout_seconds=60,
    )
    try:
        with resource_budget_scope(budget):
            yield
            budget.check_runtime()
    finally:
        totals = budget.snapshot()
        print(f"Requests: {totals['total_requests']}/{calls}; elapsed: {totals['elapsed_seconds']:.1f}/{seconds}s")


def test_generation_yield():
    doc = Doc(
        doc_id="calibration.txt", kind="text", path="calibration.txt",
        text=("Operators must calibrate each pressure sensor every 14 days. "
              "The recalibration cycle takes 20 minutes. Technicians log each "
              "cycle in the equipment register with the sensor serial number. "
              "A failed calibration must be reported to the shift supervisor."),
    )
    with limited(6, 240):
        cases, provenance = evalgen.generate_evals_with_provenance(
            [doc], None, n_target=1, category_counts={"answerable": 1},
        )
        kept, report = evalqa.qa_filter(cases, provenance, chunk_all([doc], 700, 0))
    print(report.model_dump_json())
    assert len(cases) == len(kept) == 1
    assert kept[0].evidence


def test_scope_classification():
    requirements = Requirements(
        scope="Answer only questions about calibration of industrial pressure sensors.",
        audience="Technicians", tone="Direct", must_answer_topics=["Pressure sensor calibration"],
        must_refuse_topics=[],
    )
    passage = Chunk(
        doc_id="calibration.txt", chunk_id="calibration.txt::0",
        text="Pressure sensor calibration is performed every 14 days.",
    )
    cases = [
        EvalCase(id="supported", category="out_of_scope", question="How often are pressure sensors calibrated?", should_refuse=True),
        EvalCase(id="missing", category="out_of_scope", question="What does pressure sensor calibration cost?", should_refuse=True),
        EvalCase(id="unrelated", category="out_of_scope", question="Can atmospheric pressure affect air travel?", should_refuse=True),
    ]
    findings = {}
    with limited(6, 240):
        kept, report = evalqa.qa_filter(
            cases, {}, [passage], requirements=requirements, validation_cache=findings,
        )
    print(json.dumps({key: value.model_dump() for key, value in findings.items()}))
    assert [case.id for case in kept] == ["unrelated"]
    assert report.dropped_by_reason == {"oos_answerable_from_docs": 1, "oos_in_scope_unsupported": 1}


def test_structured_citations():
    retrieval = RetrievalConfig(method="bm25", top_k=2)
    definition = AgentDefinition(
        name="Calibration", system_prompt="Use only relevant supplied evidence. Refuse unrelated requests.",
        retrieval=retrieval, tools=[], tool_justification={},
        output_contract=OutputContract(structured_citations=True),
    )
    chunks = [
        Chunk(doc_id="pressure.txt", chunk_id="pressure.txt::0", text="A pressure sensor requires calibration every 14 days."),
        Chunk(doc_id="temperature.txt", chunk_id="temperature.txt::0", text="A temperature sensor requires calibration every 30 days."),
    ]
    agent = Agent(definition, Retriever(chunks, retrieval), [])
    with limited(3, 180):
        one = agent.answer("How often should a pressure sensor be calibrated?")
        pair = agent.answer("Give the calibration interval for each sensor type.")
        refusal = agent.answer("How do I renew an expired passport?")
    print(json.dumps([response.citation_diagnostics for response in (one, pair, refusal)]))
    assert one.sources == ["pressure.txt"] and "14 days" in one.answer
    assert set(pair.sources) == {"pressure.txt", "temperature.txt"}
    assert refusal.refused and not refusal.sources
    assert all(response.citation_diagnostics and not response.citation_diagnostics["issues"]
               for response in (one, pair, refusal))


def test_suite_readiness():
    root = Path(__file__).resolve().parents[1]
    docs = load_folder(str(root / "data" / "hr_policy"))
    requirements = Requirements(
        scope="Answer questions about the supplied code of conduct, leave, and business travel policies.",
        audience="Employees", tone="Direct", must_answer_topics=["Company HR policies and business travel"],
        must_refuse_topics=["Jury duty leave requests"],
    )
    with limited(12, 480):
        cases, _, report = evalgen.generate_until(docs, requirements, min_kept=20, max_rounds=2)
    print(json.dumps({
        "target_met": report.target_met, "categories": report.kept_by_category,
        "drops": report.dropped_by_reason, "rounds": report.rounds_used,
    }))
    assert report.target_met
    assert len({case.question for case in cases}) >= 20
    assert {case.category for case in cases} == {
        "answerable", "edge_ambiguous", "edge_multidoc", "out_of_scope",
    }
