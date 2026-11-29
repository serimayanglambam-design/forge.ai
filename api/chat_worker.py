"""Run one question through the existing ForgeAI agent in a bounded child."""

import json
import sys
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from .chat_service import CHAT_TIMEOUT


def answer(definition: str, documents: str, question: str) -> dict:
    from forgeai.llm import BudgetExceeded, ResourceBudget, resource_budget_scope
    from forgeai.runner import load_agent
    from forgeai.schemas import AgentDefinition
    from forgeai.tools import TOOLS

    started = perf_counter()
    try:
        saved = AgentDefinition.model_validate_json(Path(definition).read_bytes())
        if any(tool not in TOOLS for tool in saved.tools):
            return {"error": "agent_unavailable"}
    except (OSError, ValidationError):
        return {"error": "agent_unavailable"}
    try:
        agent = load_agent(definition, documents)
    except (ValueError, OSError):
        return {"error": "documents_unavailable"}
    if not agent.retriever.chunks:
        return {"error": "documents_unavailable"}

    budget = ResourceBudget(
        max_runtime_seconds=CHAT_TIMEOUT, request_timeout_seconds=CHAT_TIMEOUT, max_llm_calls=24,
    )
    try:
        with resource_budget_scope(budget):
            response = agent.answer(question)
            budget.check_runtime()
    except (TimeoutError, BudgetExceeded) as error:
        return {"error": "chat_timeout" if "runtime" in str(error).lower() or isinstance(error, TimeoutError) else "runner_error"}
    if not response.answer.strip() or response.answer.startswith("Error: "):
        return {"error": "runner_error"}

    chunks = {chunk.chunk_id: chunk for chunk in agent.retriever.chunks}
    evidence = [chunks[key].model_dump(mode="json") for key in response.retrieved_chunk_ids if key in chunks]
    return {
        "answer": response.answer,
        "sources": response.sources,
        "refused": response.refused,
        "retrieved_evidence": evidence,
        "tool_calls": response.tool_calls,
        "latency_ms": round((perf_counter() - started) * 1000),
        "validation_issues": response.citation_diagnostics.get("issues") if response.citation_diagnostics is not None else None,
    }


def main():
    try:
        result = answer(sys.argv[1], sys.argv[2], sys.stdin.read())
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    except Exception:
        print(json.dumps({"error": "runner_error"}))


if __name__ == "__main__":
    main()