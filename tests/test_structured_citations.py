import json

import pytest

from forgeai import judge, runner
from forgeai.retrieval import Retriever
from forgeai.schemas import AgentDefinition, EvalCase, OutputContract, RetrievalConfig


def _raw(text, ids):
    return json.dumps({"refused": False, "claims": [{"text": text, "evidence_ids": ids}]})


@pytest.mark.parametrize(
    ("text", "ids", "reason"),
    [
        ("The motor draws 4 amperes.", [], "missing_citation"),
        ("The motor draws 4 amperes.", ["unknown"], "unknown_evidence_id"),
        ("The motor draws 9 amperes.", ["E1"], "unsupported_claim"),
    ],
)
def test_citation_errors_are_distinct_and_preserve_raw_diagnostics(text, ids, reason):
    raw = _raw(text, ids)
    response = runner._structured_response(
        raw, {"E1": ("motor.txt", "The motor draws 4 amperes.")}, "Cannot answer.", [], [],
    )
    assert response.sources == []
    assert response.citation_diagnostics["raw"] == raw
    assert response.citation_diagnostics["issues"][0]["reason"] == reason


def test_csv_tool_claim_can_be_cited_and_judged_without_retrieval(monkeypatch):
    definition = AgentDefinition(
        name="Inventory", system_prompt="Answer inventory questions.",
        output_contract=OutputContract(structured_citations=True), tools=["csv_lookup"],
        retrieval=RetrievalConfig(method="bm25"), tool_justification={},
    )
    tool = {"function": {"name": "csv_lookup", "arguments": {"query": "A1"}}}
    result = {"source_file": "inventory.csv", "rows": [{"sku": "A1", "stock": 7}]}
    agent = runner.Agent(definition, Retriever([], definition.retrieval), [])
    monkeypatch.setattr(agent, "_tool_schemas", lambda: [{"type": "function"}])
    monkeypatch.setattr(agent, "_run_tool", lambda *_: result)
    calls = []

    def chat(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return {"message": {"tool_calls": [tool]}}
        if "format" not in kwargs:
            return {"message": {"content": ""}}
        text = next(line for line in kwargs["messages"][-1]["content"].splitlines()
                    if line.startswith("sku: A1"))
        return {"message": {"content": _raw(text, ["E1"])}}

    monkeypatch.setattr(runner.ollama, "chat", chat)
    response = agent.answer("How much stock is available for A1?")
    assert calls[-1]["format"] == runner.StructuredAnswer.model_json_schema()
    assert response.retrieved_chunk_ids == []
    assert response.sources == ["inventory.csv"]
    assert "[inventory.csv]" in response.answer
    assert response.citation_diagnostics["issues"] == []
    case = EvalCase(id="stock", question="How much stock is available for A1?",
                    category="answerable", expected_sources=["inventory.csv"])
    result = judge.judge_case(case, response, [], use_llm=False)
    assert result.retrieval_ok and result.citation_ok and result.grounded
