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
        name="Inventory", system_prompt=(
            'Answer inventory questions.\nAvailable source identifiers: ["inventory.csv"]. '
            'Cite only an identifier whose supplied passage supports the claim, using [exact_identifier]. '
            'Never invent or automatically attach citations.'
        ),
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
    ids = calls[-1]["format"]["$defs"]["AnswerClaim"]["properties"]["evidence_ids"]["items"]
    assert ids["enum"] == ["E1"]
    prompt = calls[-1]["messages"][-1]["content"]
    assert "Evidence ID: E1\nFilename: inventory.csv\nSource passage:" in prompt
    assert "Resolve [value]" in prompt
    system = calls[-1]["messages"][0]["content"]
    assert "Answer inventory questions." in system
    assert "[exact_identifier]" not in system
    assert "[filename.ext]" not in system
    assert response.retrieved_chunk_ids == []
    assert response.sources == ["inventory.csv"]
    assert "[inventory.csv]" in response.answer
    assert response.citation_diagnostics["issues"] == []
    case = EvalCase(id="stock", question="How much stock is available for A1?",
                    category="answerable", expected_sources=["inventory.csv"])
    result = judge.judge_case(case, response, [], use_llm=False)
    assert result.retrieval_ok and result.citation_ok and result.grounded



@pytest.mark.parametrize(("ids", "expected_sources", "reason"), [
    (["E1"], ["motor.txt"], None),
    (["E1 (motor.txt)"], ["motor.txt"], None),
    (["E1 (other.txt)"], [], "unknown_evidence_id"),
    (["motor.txt"], [], "unknown_evidence_id"),
    (["E2 (motor.txt)"], [], "unknown_evidence_id"),
])
def test_structured_ids_match_key_and_filename(ids, expected_sources, reason):
    statement = "The motor draws 4 amperes."
    response = runner._structured_response(
        _raw(statement, ids), {"E1": ("motor.txt", statement)}, "Cannot answer.", [], [],
    )
    assert response.sources == expected_sources
    assert [issue["reason"] for issue in response.citation_diagnostics["issues"]] == ([reason] if reason else [])


def test_question_placeholder_has_no_citation_even_if_source_contains_the_marker():
    statement = "The motor draws [value] amperes."
    response = runner._structured_response(
        _raw(statement, ["E1"]), {"E1": ("motor.txt", statement)}, "Cannot answer.", [], [],
    )
    assert response.sources == []
    assert response.citation_diagnostics["issues"][0]["reason"] == "question_placeholder"


def test_empty_evidence_schema_allows_only_empty_claims():
    schema = runner._structured_schema({})
    assert schema["properties"]["claims"]["maxItems"] == 0


@pytest.mark.parametrize(("claim", "passage", "accepted"), [
    ("24 days", "Employees receive 24 days of annual leave.", True),
    ("24", "Employees receive 24 days of annual leave.", False),
    ("24 days", "Employees receive up to 24 days of annual leave.", False),
    ("24 days", "Employees do not receive 24 days of annual leave.", False),
    ("24 days", "24 days", False),
    ("Filename: leave.txt", "Filename: leave.txt", False),
    ("Employees receive 24 days of annual and sick leave.",
     "Employees receive 24 days of annual leave. Sick leave is 10 days.", False),
])
def test_claim_mode_validates_short_fragments_in_context(claim, passage, accepted):
    response = runner._structured_response(
        _raw(claim, ["E1"]), {"E1": ("leave.txt", passage)}, "Cannot answer.", [], [],
        "How many days of annual leave do employees receive?",
    )
    assert bool(response.sources) is accepted
    if accepted:
        assert response.answer == passage + " [leave.txt]"


def _selection_agent(*passages, instructions="Answer from the documents.", enabled=True):
    from forgeai.loader import Chunk

    definition = AgentDefinition(
        name="Evidence assistant", system_prompt=instructions,
        output_contract=OutputContract(evidence_selection=enabled),
        retrieval=RetrievalConfig(method="bm25"), tools=[], tool_justification={},
    )
    chunks = [Chunk(chunk_id=f"{name}::0", doc_id=name, text=text) for name, text in passages]
    return runner.Agent(definition, Retriever(chunks, definition.retrieval), [])


def _mock_selection(monkeypatch, *choices):
    calls = []
    choices = iter(choices)

    def chat(**kwargs):
        calls.append(kwargs)
        response = next(choices)
        return {"message": {"content": json.dumps(response)}}

    monkeypatch.setattr(runner.ollama, "chat", chat)
    return calls


def _pick(*ids, decision="answer"):
    return {"decision": decision, "statement_ids": list(ids)}


def test_selection_switch_renders_verified_statements_and_canonical_sources(monkeypatch):
    monkeypatch.setenv("FORGE_EVIDENCE_SELECTION", "1")
    agent = _selection_agent(
        ("leave.txt", "# Staff benefits\nEmployees receive 24 days of annual leave."),
        ("stock.csv", "sku: A1 | stock: 7 | bin: C"),
        enabled=False,
    )
    calls = _mock_selection(monkeypatch, _pick("S1", "S2"))
    response = agent.answer("How many vacation days do staff receive annually? Also, how much stock does A1 have?")
    assert calls[0]["format"]["properties"]["statement_ids"]["items"]["enum"] == ["S1", "S2"]
    assert response.sources == ["leave.txt", "stock.csv"]
    assert "Employees receive 24 days of annual leave. [leave.txt]" in response.answer
    assert "sku: A1 | stock: 7 | bin: C [stock.csv]" in response.answer
    assert response.citation_diagnostics["statement_provenance"]["S2"]["chunk_id"] == "stock.csv::0"
    case = EvalCase(id="multi", question="How many vacation days and how much A1 stock?",
                    category="edge_multidoc", expected_sources=["leave.txt", "stock.csv"],
                    expected_facts=["24 days", "7"])
    result = judge.judge_case(case, response, agent.retriever.chunks, use_llm=False)
    assert result.citation_ok and result.grounded


@pytest.mark.parametrize(("question", "reason"), [
    ("What voltage does the motor use?", "irrelevant_statement"),
    ("What is the capital of Mars?", "irrelevant_statement"),
])
def test_real_but_irrelevant_selection_repairs_to_refusal(monkeypatch, question, reason):
    agent = _selection_agent(("motor.txt", "The motor is painted blue."))
    calls = _mock_selection(monkeypatch, _pick("S1"), _pick(decision="refuse"))
    response = agent.answer(question)
    assert response.refused and not response.sources
    assert response.citation_diagnostics["initial_issues"] == [{"reason": reason, "id": "S1"}]
    assert calls[1]["format"]["properties"]["statement_ids"]["maxItems"] == 0
    assert len(calls) == 2


def test_selection_repairs_incorrect_refusal_when_evidence_answers_question(monkeypatch):
    agent = _selection_agent(("motor.txt", "The motor draws 4 amperes."))
    calls = _mock_selection(
        monkeypatch, _pick(decision="refuse"), _pick("S1"),
    )

    response = agent.answer("How many amperes does the motor draw?")

    assert response.answer == "The motor draws 4 amperes. [motor.txt]"
    assert not response.refused
    assert response.citation_diagnostics["initial_issues"] == [
        {"reason": "evidence_answers_question"},
    ]
    assert response.citation_diagnostics["repair_attempts"] == 1
    assert len(calls) == 2


def test_selection_does_not_expose_source_metadata_as_evidence(monkeypatch):
    agent = _selection_agent(
        ("motor.txt", "Filename: confidential.txt.\n\n"
         "Evidence ID: private-7.\n\nThe motor draws 4 amperes.")
    )
    calls = _mock_selection(monkeypatch, _pick("S1"))

    response = agent.answer("How many amperes does the motor draw?")

    selection_prompt = calls[0]["messages"][-1]["content"]
    assert "confidential.txt" not in selection_prompt
    assert "private-7" not in selection_prompt
    assert "confidential.txt" not in response.answer
    assert "private-7" not in response.answer
    assert response.answer == "The motor draws 4 amperes. [motor.txt]"


def test_selection_accepts_refusal_when_retrieved_evidence_is_irrelevant(monkeypatch):
    agent = _selection_agent(("motor.txt", "The motor draws 4 amperes."))
    calls = _mock_selection(monkeypatch, _pick(decision="refuse"))

    response = agent.answer("What color is the motor?")

    assert response.refused
    assert response.sources == []
    assert len(calls) == 1


@pytest.mark.parametrize("request_limit", [1, 2])
def test_selection_repair_is_budgeted_and_bounded(monkeypatch, request_limit):
    from forgeai.llm import ResourceBudget, resource_budget_scope

    agent = _selection_agent(("motor.txt", "The motor draws 4 amperes."))
    calls = _mock_selection(monkeypatch, _pick("invalid"), _pick("still-invalid"))
    budget = ResourceBudget(max_llm_calls=request_limit)
    with resource_budget_scope(budget):
        response = agent.answer("How many amperes does the motor draw?")
    assert len(calls) == budget.requests == request_limit
    assert response.sources == []
    assert response.citation_diagnostics["repair_attempts"] == request_limit - 1
    assert response.citation_diagnostics["repair_skipped"] == ("budget" if request_limit == 1 else None)
    assert response.citation_diagnostics["issues"][0]["reason"] == "unknown_evidence_id"


def test_selection_repair_returns_exact_qualified_statement(monkeypatch):
    passage = "The motor draws 4 amperes.\n\nThis applies only in idle mode."
    agent = _selection_agent(("motor.txt", passage))
    calls = _mock_selection(monkeypatch, _pick("missing"), _pick("S1"))
    response = agent.answer("How many amperes does the motor draw?")
    assert response.answer == "The motor draws 4 amperes. This applies only in idle mode. [motor.txt]"
    assert response.citation_diagnostics["repair_attempts"] == 1
    assert len(calls) == 2


def test_selection_supports_clarification_and_enforces_explicit_scope(monkeypatch):
    agent = _selection_agent(
        ("motor.txt", "The motor draws 4 amperes at idle. The motor draws 7 amperes under load."),
        instructions="Answer from the documents. Do not discuss motor warranties.",
    )
    calls = _mock_selection(monkeypatch, _pick(decision="clarify"))
    assert agent.answer("How many amperes does the motor draw?").answer.startswith("Could you clarify")
    response = agent.answer("What motor warranties are available?")
    assert response.refused and not response.sources
    assert len(calls) == 1


def test_selection_uses_verified_csv_tool_rows(monkeypatch):
    agent = _selection_agent()
    monkeypatch.setattr(agent, "_tool_schemas", lambda: [{"type": "function"}])
    monkeypatch.setattr(agent, "_run_tool", lambda *_: {
        "source_file": "stock.csv", "rows": [{"sku": "A1", "stock": 7}],
    })
    calls = []

    def chat(**request):
        calls.append(request)
        if len(calls) == 1:
            return {"message": {"tool_calls": [{"function": {"name": "csv_lookup", "arguments": {}}}]}}
        return {"message": {"content": json.dumps(_pick("S1")) if "format" in request else ""}}

    monkeypatch.setattr(runner.ollama, "chat", chat)
    response = agent.answer("How much stock does A1 have?")
    assert response.answer == "sku: A1 | stock: 7 [stock.csv]"
    assert response.tool_calls[0]["name"] == "csv_lookup"
    assert response.retrieved_chunk_ids == []
    assert response.sources == ["stock.csv"]
