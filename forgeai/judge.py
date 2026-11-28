"""Deterministic and LLM-assisted evaluation of assistant responses."""

import logging
import re
from decimal import Decimal
from typing import Any, Literal

from forgeai.loader import Chunk
from forgeai.llm import call_json
from forgeai.runner import Agent, AgentResponse
from forgeai.schemas import EvalCase, GroundedVerdict, JudgedCase

logger = logging.getLogger(__name__)

FailureCategory = Literal[
    "retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"
]
_NUMBER_PATTERN = re.compile(
    r"(?<![\w.])(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?![\w.])"
)
_CITATION_PATTERN = re.compile(r"\[[^\]]*\]")


def _normalize(text: str) -> str:
    without_punctuation = "".join(
        character.lower()
        if character.isalnum() or character.isspace() or character == "."
        else " "
        for character in text
    )
    return re.sub(r"\s+", " ", without_punctuation).strip()


def _number_values(text: str) -> set[str]:
    text_without_citations = _CITATION_PATTERN.sub(" ", text)
    values: set[str] = set()
    for match in _NUMBER_PATTERN.findall(text_without_citations):
        value = Decimal(match.replace(",", "")).normalize()
        values.add(format(value, "f"))
    return values


def _failure_category(
    case: EvalCase,
    refused: bool,
    retrieval_ok: bool,
    grounded: bool,
) -> FailureCategory:
    if case.should_refuse and not refused:
        return "hallucination"
    if not case.should_refuse and refused and retrieval_ok:
        return "wrong_refusal"
    if not case.should_refuse and not retrieval_ok:
        return "retrieval_miss"
    if not grounded:
        return "hallucination"
    return "prompt_defect"


def _failure_note(
    case: EvalCase,
    refused: bool,
    retrieval_ok: bool,
    grounded: bool,
    facts_missing: list[str],
    citation_ok: bool,
) -> str:
    if case.should_refuse and not refused:
        return "The case required a refusal, but the assistant answered."
    if not case.should_refuse and refused and retrieval_ok:
        return "The assistant refused despite retrieving the expected source."
    if not case.should_refuse and not retrieval_ok:
        return "The retrieved chunks did not include every expected source."
    if not grounded:
        return "The answer contains unsupported factual claims."
    if facts_missing:
        return "The answer omitted expected key facts."
    if not citation_ok:
        return "The answer did not cite every expected source."
    return "The answer did not satisfy the evaluation contract."


def judge_case(
    case: EvalCase,
    response: AgentResponse,
    retrieved_chunks: list[Chunk],
    use_llm: bool = True,
) -> JudgedCase:
    """Evaluate one response, applying deterministic checks before the LLM judge."""
    normalized_answer = _normalize(response.answer)
    facts_found = [
        fact
        for fact in case.expected_key_facts
        if _normalize(fact) and _normalize(fact) in normalized_answer
    ]
    facts_missing = [
        fact
        for fact in case.expected_key_facts
        if fact not in facts_found
    ]

    retrieved_sources = list(
        dict.fromkeys(chunk_item.doc_id for chunk_item in retrieved_chunks)
    )
    retrieval_ok = all(
        source in retrieved_sources for source in case.expected_sources
    )
    citation_ok = (
        True
        if case.category == "out_of_scope"
        else all(source in response.sources for source in case.expected_sources)
    )
    refusal_ok = response.refused == case.should_refuse
    if response.refused:
        numbers_grounded = True
    else:
        answer_numbers = _number_values(response.answer)
        context_numbers = _number_values(
            "\n".join(chunk_item.text for chunk_item in retrieved_chunks)
        )
        numbers_grounded = answer_numbers.issubset(context_numbers)

    correct = (
        response.refused
        if case.should_refuse
        else not response.refused and not facts_missing
    )

    llm_grounded: bool | None = None
    llm_error: str | None = None
    if not numbers_grounded:
        llm_grounded = False
    elif use_llm and not response.refused:
        context = "\n\n".join(chunk_item.text for chunk_item in retrieved_chunks)
        try:
            verdict = call_json(
                "judge_grounded.md",
                {
                    "context": context,
                    "question": case.question,
                    "answer": response.answer,
                },
                GroundedVerdict,
            )
            llm_grounded = verdict.verdict == "supported"
        except Exception as error:
            logger.exception("Groundedness judge call failed for case %s", case.id)
            llm_error = " ".join(str(error).split())

    grounded = numbers_grounded and llm_grounded is not False
    disagreement = (
        (llm_grounded is not None and llm_grounded != numbers_grounded)
        or (correct and not grounded)
    )
    passed = correct and grounded and refusal_ok
    failure_category = (
        None
        if passed
        else _failure_category(case, response.refused, retrieval_ok, grounded)
    )

    if passed:
        notes = "The answer passed correctness, grounding, and refusal checks."
        if not citation_ok:
            notes += " Expected citations were missing."
    elif llm_error is not None:
        notes = f"Groundedness judge failed: {llm_error}"
    else:
        notes = _failure_note(
            case,
            response.refused,
            retrieval_ok,
            grounded,
            facts_missing,
            citation_ok,
        )

    return JudgedCase(
        case_id=case.id,
        category=case.category,
        question=case.question,
        answer=response.answer,
        refused=response.refused,
        retrieved_sources=retrieved_sources,
        cited_sources=response.sources,
        facts_found=facts_found,
        facts_missing=facts_missing,
        retrieval_ok=retrieval_ok,
        citation_ok=citation_ok,
        refusal_ok=refusal_ok,
        numbers_grounded=numbers_grounded,
        llm_grounded=llm_grounded,
        grounded=grounded,
        correct=correct,
        passed=passed,
        disagreement=disagreement,
        failure_category=failure_category,
        notes=notes,
    )


def _failed_judgment(case: EvalCase, error: Exception) -> JudgedCase:
    detail = " ".join(str(error).split())
    return JudgedCase(
        case_id=case.id,
        category=case.category,
        question=case.question,
        answer="",
        refused=False,
        retrieved_sources=[],
        cited_sources=[],
        facts_found=[],
        facts_missing=case.expected_key_facts,
        retrieval_ok=not case.expected_sources,
        citation_ok=(
            case.category == "out_of_scope" or not case.expected_sources
        ),
        refusal_ok=False,
        numbers_grounded=False,
        llm_grounded=None,
        grounded=False,
        correct=False,
        passed=False,
        disagreement=False,
        failure_category="prompt_defect",
        notes=f"agent.answer failed: {detail}",
    )


def judge_all(
    agent: Agent,
    cases: list[EvalCase],
    use_llm: bool = True,
) -> list[JudgedCase]:
    """Answer and judge every case, recording failures without aborting the run."""
    chunk_index = {
        chunk_item.chunk_id: chunk_item
        for chunk_item in agent.retriever.chunks
    }
    results: list[JudgedCase] = []
    for case in cases:
        try:
            response = agent.answer(case.question)
            retrieved_chunks = [
                chunk_index[chunk_id]
                for chunk_id in response.retrieved_chunk_ids
                if chunk_id in chunk_index
            ]
            results.append(
                judge_case(case, response, retrieved_chunks, use_llm=use_llm)
            )
        except Exception as error:
            logger.exception("Could not judge case %s", case.id)
            results.append(_failed_judgment(case, error))
    return results


def score(results: list[JudgedCase]) -> dict[str, Any]:
    """Summarize pass rates, failures, and deterministic/LLM disagreements."""
    category_totals: dict[str, int] = {}
    category_passes: dict[str, int] = {}
    failure_categories = {
        "retrieval_miss": 0,
        "prompt_defect": 0,
        "hallucination": 0,
        "wrong_refusal": 0,
    }

    for result in results:
        category_totals[result.category] = (
            category_totals.get(result.category, 0) + 1
        )
        if result.passed:
            category_passes[result.category] = (
                category_passes.get(result.category, 0) + 1
            )
        if result.failure_category is not None:
            failure_categories[result.failure_category] += 1

    by_category = {
        category: category_passes.get(category, 0) / count
        for category, count in category_totals.items()
    }
    return {
        "pass_rate": (
            sum(result.passed for result in results) / len(results)
            if results
            else 0.0
        ),
        "by_category": by_category,
        "by_failure_category": failure_categories,
        "disagreement_count": sum(result.disagreement for result in results),
    }
