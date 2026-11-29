"""Generate a generic document-grounded agent definition."""

import logging
import re

from forgeai.loader import Doc
from forgeai.llm import call_json
from forgeai.schemas import (
    AgentDefinition,
    GeneratedAgent,
    OutputContract,
    Requirements,
    RetrievalConfig,
)
from forgeai.tools import TOOLS

logger = logging.getLogger(__name__)


def _mentions(text: str, pattern: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _tool_guard_text(brief: str, requirements: Requirements) -> str:
    return "\n".join(
        (
            brief,
            *requirements.must_answer_topics,
        )
    )


_TOOL_JUSTIFICATION_TERMS: dict[str, str] = {
    "calculator": (
        r"\b(?:arithmetic|calculat\w*|numeric\w*|number\w*|quantit\w*|"
        r"total\w*|cost\w*|price\w*|math)\b"
    ),
    "current_date": (
        r"\b(?:date|time|today|deadline|expiry|expire|due|lead time)\b"
    ),
    "get_weather": r"\b(?:weather|forecast|temperature|climate)\b",
    "csv_lookup": r"\b(?:csv|table|rows?|columns?|search|find|lookup)\b",
}
_GENERIC_JUSTIFICATION_WORDS = frozenset(
    {
        "assistant", "feature", "help", "helpful", "information", "needed",
        "provide", "provides", "request", "requests", "support", "supports",
        "task", "tool", "useful", "user", "users",
    }
)


def _is_generic_justification(tool_name: str, justification: str) -> bool:
    detail_words = [
        word.casefold()
        for word in re.findall(r"\b\w+\b", justification)
        if len(word) > 2 and word.casefold() not in _GENERIC_JUSTIFICATION_WORDS
    ]
    purpose_pattern = _TOOL_JUSTIFICATION_TERMS.get(tool_name)
    return (
        len(detail_words) < 2
        or purpose_pattern is None
        or not _mentions(justification, purpose_pattern)
    )


def _tool_list() -> str:
    return "\n".join(
        f"- {name}: {TOOLS[name].description}"
        for name in sorted(TOOLS)
    )


def _retrieval_config(docs: list[Doc]) -> RetrievalConfig:
    has_csv = any(doc.kind == "csv" for doc in docs)
    top_k = 5 if len(docs) <= 2 else 6
    return RetrievalConfig(
        method="hybrid",
        chunk_size=600 if has_csv else 700,
        chunk_overlap=100,
        top_k=top_k,
    )


def _fallback_system_prompt(requirements: Requirements) -> str:
    handled_topics = "; ".join(requirements.must_answer_topics)
    refused_topics = "; ".join(
        requirements.must_refuse_topics + requirements.unsupported_topics
    )
    return (
        f"You are a document-grounded assistant. Scope: {requirements.scope}\n"
        f"Audience: {requirements.audience}. Tone: {requirements.tone}.\n"
        f"Handle these topics when supported by the supplied passages: "
        f"{handled_topics}.\n"
        f"Decline these topics: {refused_topics}.\n"
        "Use only facts stated in the supplied passages. If the passages do not "
        "support an answer, say that you cannot answer from the documents."
    )


def _tool_disallow_reason(
    tool_name: str,
    tool_guard_text: str,
    docs: list[Doc],
) -> str | None:
    if tool_name == "csv_lookup" and not any(doc.kind == "csv" for doc in docs):
        return "No CSV document is available to search."
    if tool_name == "get_weather" and not _mentions(
        tool_guard_text, r"\b(?:weather|forecast|temperature|climate)\b"
    ):
        return (
            "The requirements do not mention weather, forecast, temperature, "
            "or climate."
        )
    if tool_name == "calculator" and not _mentions(
        tool_guard_text,
        r"\b(?:pricing|prices?|costs?|totals?|quantit(?:y|ies)|"
        r"calculations?|numeric comparison)\b",
    ):
        return (
            "The requirements do not call for pricing, costs, totals, "
            "quantities, calculations, or numeric comparison."
        )
    if tool_name == "current_date" and not _mentions(
        tool_guard_text,
        r"\b(?:deadline|expiry|expire|today|due date|lead time|how long until)\b",
    ):
        return (
            "The brief and answer topics do not mention a deadline, expiry, "
            "today, due date, lead time, or how long until."
        )
    return None


def _fallback_definition(
    requirements: Requirements,
    docs: list[Doc],
    name: str,
) -> AgentDefinition:
    return AgentDefinition(
        name=name,
        system_prompt=_fallback_system_prompt(requirements),
        retrieval=_retrieval_config(docs),
        tools=[],
        tool_justification={},
        output_contract=OutputContract(
            require_citations=True,
            refusal_phrase=OutputContract().refusal_phrase,
            max_words=150,
        ),
    )


def generate_agent(
    requirements: Requirements,
    docs: list[Doc],
    name: str,
    brief: str = "",
) -> AgentDefinition:
    """Generate an agent and enforce deterministic tool and retrieval policies."""
    retrieval = _retrieval_config(docs)
    try:
        generated = call_json(
            "generator_system.md",
            {
                "scope": requirements.scope,
                "audience": requirements.audience,
                "tone": requirements.tone,
                "must_answer": "\n".join(requirements.must_answer_topics),
                "must_refuse": "\n".join(requirements.must_refuse_topics),
                "unsupported": "\n".join(requirements.unsupported_topics),
                "tool_list": _tool_list(),
            },
            GeneratedAgent,
        )
    except Exception:
        logger.exception("Could not generate agent system prompt")
        return _fallback_definition(requirements, docs, name)

    guard_text = _tool_guard_text(brief, requirements)
    allowed_tools: list[str] = []
    justifications: dict[str, str] = {}
    seen_tools: set[str] = set()

    for tool_name in generated.tools:
        if tool_name in seen_tools:
            continue
        seen_tools.add(tool_name)
        if tool_name not in TOOLS:
            justifications[f"dropped:{tool_name}"] = (
                "Dropped because the tool is not present in the tool registry."
            )
            continue

        disallow_reason = _tool_disallow_reason(
            tool_name,
            guard_text,
            docs,
        )
        if disallow_reason is not None:
            justifications[f"dropped:{tool_name}"] = f"Dropped: {disallow_reason}"
            continue

        justification = generated.tool_justification.get(tool_name, "")
        if _is_generic_justification(tool_name, justification):
            justifications[f"dropped:{tool_name}"] = (
                "Dropped: the tool justification is generic or missing."
            )
            continue

        allowed_tools.append(tool_name)
        justifications[tool_name] = justification.strip()

    return AgentDefinition(
        name=name,
        system_prompt=generated.system_prompt,
        retrieval=retrieval,
        tools=allowed_tools,
        tool_justification=justifications,
        output_contract=OutputContract(
            require_citations=True,
            refusal_phrase=OutputContract().refusal_phrase,
            max_words=150,
        ),
    )
