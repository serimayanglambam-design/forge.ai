"""Deterministic quality checks for generated evaluation cases."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from forgeai.llm import BudgetExceeded, call_json
from forgeai.loader import Chunk
from forgeai.schemas import DroppedCase, EvalCase, EvalQAReport, Requirements

_FUZZY_RATIO_MIN = 0.9
_DUPLICATE_JACCARD_MIN = 0.7
_QUESTION_LEAKS = ("passage", "document says", "according to the text")
_OOS_VALIDATION_BATCH_SIZE = 12
_OOS_VALIDATION_MAX_ITEMS = 36
_OOS_RETRY_BATCH_SIZE = 3
_OOS_RETRIEVAL_TOP_K = 3
_FACT_VALIDATION_BATCH_SIZE = 12
_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


def _normalize(text: str) -> str:
    without_punctuation = "".join(
        character.lower()
        if character.isalnum() or character.isspace() or character == "."
        else " "
        for character in text
    )
    return re.sub(r"\s+", " ", without_punctuation).strip()


def _fuzzy_contains(fact: str, source: str) -> bool:
    if not fact or len(source) < len(fact):
        return False
    step = 1 if len(source) < 3000 else max(2, len(fact) // 4)
    last_start = len(source) - len(fact)
    starts = list(range(0, last_start + 1, step))
    if starts[-1] != last_start:
        starts.append(last_start)
    for start in starts:
        window = source[start : start + len(fact)]
        if SequenceMatcher(None, fact, window, autojunk=False).ratio() >= _FUZZY_RATIO_MIN:
            return True
    return False


def _fact_matches(fact: str, source_text: str) -> bool:
    normalized_fact = _normalize(fact)
    if not normalized_fact:
        return False
    normalized_source = _normalize(source_text)
    if normalized_fact in normalized_source:
        return True
    return _fuzzy_contains(normalized_fact, normalized_source)


_RELEVANCE_STOPWORDS = _STOPWORDS | frozenset(
    {
        "answer",
        "ask",
        "asked",
        "detail",
        "details",
        "information",
        "item",
        "items",
        "question",
        "questions",
        "state",
        "stated",
    }
)
_TIME_TERMS = frozenset(
    {
        "day", "days", "week", "weeks", "month", "months", "year", "years",
        "hour", "hours", "minute", "minutes", "second", "seconds", "deadline",
        "duration", "period", "timeframe", "notice",
    }
)
_PERCENT_TERMS = frozenset({"percent", "percentage", "pct", "rate"})
_CURRENCY_TERMS = frozenset(
    {
        "amount", "cost", "costs", "price", "prices", "fee", "fees", "money",
        "currency", "dollar", "dollars", "usd", "cad", "eur", "gbp", "aud",
        "reimbursement", "receipt", "receipts",
    }
)
_DIMENSION_TERMS: dict[str, frozenset[str]] = {
    "length": frozenset(
        {"inch", "inches", "foot", "feet", "ft", "yard", "yards", "meter",
         "meters", "metre", "metres", "cm", "mm", "km", "mile", "miles"}
    ),
    "mass": frozenset(
        {"gram", "grams", "kg", "kilogram", "kilograms", "pound", "pounds",
         "lb", "lbs", "ounce", "ounces", "oz"}
    ),
    "volume": frozenset(
        {"ml", "milliliter", "milliliters", "liter", "liters", "litre", "litres"}
    ),
}


def _relevance_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    normalized: set[str] = set()
    aliases = {
        "maximum": "limit",
        "max": "limit",
        "minimum": "minimum",
        "min": "minimum",
        "allowed": "allow",
        "allows": "allow",
        "allowance": "allow",
        "provided": "provide",
        "provides": "provide",
        "received": "receive",
        "receives": "receive",
        "approves": "approve",
        "approved": "approve",
        "approval": "approve",
        "submitting": "submit",
        "submitted": "submit",
        "reported": "report",
        "reporting": "report",
        "notify": "report",
        "notified": "report",
    }
    for token in tokens:
        if token in _RELEVANCE_STOPWORDS or len(token) < 3:
            continue
        token = aliases.get(token, token)
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and not token.endswith("ss") and len(token) > 4:
            token = token[:-1]
        normalized.add(token)
    return normalized


def _measurement_dimensions(text: str, is_question: bool) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.casefold()))
    dimensions: set[str] = set()
    if tokens.intersection(_TIME_TERMS):
        dimensions.add("time")
    if tokens.intersection(_PERCENT_TERMS):
        dimensions.add("percentage")
    if tokens.intersection(_CURRENCY_TERMS) or re.search(
        r"[$€£¥]|\b(?:usd|cad|eur|gbp|aud|nzd|jpy|cny|chf|inr)\b",
        text,
        flags=re.IGNORECASE,
    ):
        dimensions.add("currency")
    for dimension, terms in _DIMENSION_TERMS.items():
        if tokens.intersection(terms):
            dimensions.add(dimension)
    if is_question and re.search(r"\b(?:how long|time frame|timeframe)\b", text, re.I):
        dimensions.add("time")
    return dimensions


def _fact_question_relevance(question: str, fact: str) -> bool | None:
    question_dimensions = _measurement_dimensions(question, is_question=True)
    fact_dimensions = _measurement_dimensions(fact, is_question=False)
    if (
        question_dimensions
        and fact_dimensions
        and not question_dimensions.intersection(fact_dimensions)
    ):
        return False
    if _relevance_tokens(question).intersection(_relevance_tokens(fact)):
        return True
    return None


def _validate_expected_fact_relevance(
    cases: list[EvalCase],
    provenance: dict[str, list[str]],
    validation_cache: dict[tuple[str, str], ExpectedFactFinding],
) -> None:
    pending: list[dict[str, str]] = []
    for case in cases:
        if case.category == "out_of_scope" or not case.expected_key_facts:
            continue
        source_text = "\n".join(provenance.get(case.id, []))
        if any(not _fact_matches(fact, source_text) for fact in case.expected_key_facts):
            continue
        for fact in case.expected_key_facts:
            cache_key = (case.id, fact)
            if cache_key in validation_cache:
                continue
            relevance = _fact_question_relevance(case.question, fact)
            if relevance is not None:
                validation_cache[cache_key] = ExpectedFactFinding(
                    case_id=case.id,
                    fact=fact,
                    classification="relevant" if relevance else "irrelevant",
                    reason=(
                        "The expected fact matches the question's subject."
                        if relevance
                        else "The expected fact requests a different measurement."
                    ),
                )
                continue
            pending.append(
                {
                    "case_id": case.id,
                    "question": case.question,
                    "fact": fact,
                    "source_evidence": source_text[:2400],
                }
            )

    for start in range(0, len(pending), _FACT_VALIDATION_BATCH_SIZE):
        batch = pending[start : start + _FACT_VALIDATION_BATCH_SIZE]
        try:
            result = call_json(
                "evalgen_answerable.md",
                {
                    "operation": "validate_facts",
                    "n": len(batch),
                    "doc_id": "(fact validation)",
                    "chunk_text": "",
                    "avoid": "(not applicable)",
                    "fact_candidates": json.dumps(batch, ensure_ascii=False),
                },
                ExpectedFactValidationResult,
            )
        except BudgetExceeded:
            raise
        except Exception as error:
            reason = " ".join(str(error).split()) or type(error).__name__
            for candidate in batch:
                key = (candidate["case_id"], candidate["fact"])
                validation_cache[key] = ExpectedFactFinding(
                    case_id=key[0],
                    fact=key[1],
                    classification="uncertain",
                    reason=f"Expected-fact relevance validation failed: {reason}",
                )
            continue

        returned: dict[tuple[str, str], list[ExpectedFactFinding]] = {}
        for finding in result.items:
            returned.setdefault((finding.case_id, finding.fact), []).append(finding)
        for candidate in batch:
            key = (candidate["case_id"], candidate["fact"])
            findings = returned.get(key, [])
            if len(findings) == 1:
                validation_cache[key] = findings[0]
            else:
                validation_cache[key] = ExpectedFactFinding(
                    case_id=key[0],
                    fact=key[1],
                    classification="uncertain",
                    reason="The validator omitted or duplicated this expected fact.",
                )


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def _bm25_tokens(text: str) -> list[str]:
    return _tokens(text)


class OOSValidationFinding(BaseModel):
    case_id: str
    classification: Literal[
        "genuinely_out_of_scope",
        "in_scope_supported",
        "in_scope_unsupported",
        "uncertain",
    ]
    reason: str = Field(min_length=1)
    scope_evidence: str = ""
    document_evidence: list[str] = Field(default_factory=list)


class OOSValidationResult(BaseModel):
    items: list[OOSValidationFinding]


class ExpectedFactFinding(BaseModel):
    case_id: str
    fact: str
    classification: Literal["relevant", "irrelevant", "uncertain"]
    reason: str = Field(min_length=1)


class ExpectedFactValidationResult(BaseModel):
    items: list[ExpectedFactFinding]


def _scope_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.casefold().replace("_", " ").replace("-", " "))
    normalized: set[str] = set()
    for token in tokens:
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and not token.endswith("ss") and len(token) > 4:
            token = token[:-1]
        normalized.add(token)
    return normalized


def _retrieved_passages(
    question: str,
    all_chunks: list[Chunk],
    bm25: BM25Okapi | None,
) -> list[dict[str, str | float]]:
    if not all_chunks or bm25 is None:
        return []
    query_tokens = [
        token
        for token in _bm25_tokens(question)
        if token not in _STOPWORDS
    ]
    scores = bm25.get_scores(query_tokens)
    query_token_set = set(query_tokens)
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: (-float(scores[index]), index),
    )
    relevant_indices = [
        index
        for index in ranked_indices
        if query_token_set.intersection(_bm25_tokens(all_chunks[index].text))
    ]
    return [
        {
            "doc_id": all_chunks[index].doc_id,
            "score": float(scores[index]),
            "text": all_chunks[index].text,
        }
        for index in relevant_indices[:_OOS_RETRIEVAL_TOP_K]
    ]


def _scope_evidence_is_valid(
    finding: OOSValidationFinding,
    requirements: Requirements,
    retrieved_passages: list[dict[str, str | float]] | None = None,
) -> bool:
    reference = re.fullmatch(
        r"(scope|must_answer_topics|must_refuse_topics|unsupported_topics)\[(\d+)\]",
        finding.scope_evidence.strip(),
        flags=re.IGNORECASE,
    )
    if reference is not None:
        key = reference.group(1).casefold()
        index = int(reference.group(2))
        if key == "scope":
            return index == 0
        topics = {
            "must_answer_topics": requirements.must_answer_topics,
            "must_refuse_topics": requirements.must_refuse_topics,
            "unsupported_topics": requirements.unsupported_topics,
        }.get(key, [])
        return 0 <= index < len(topics)

    evidence_tokens = _scope_tokens(finding.scope_evidence) - _STOPWORDS
    if not evidence_tokens:
        return False
    scope_material = [
        requirements.scope,
        *requirements.must_answer_topics,
        *requirements.unsupported_topics,
        *requirements.must_refuse_topics,
    ]
    for item in scope_material:
        item_tokens = _scope_tokens(item) - _STOPWORDS
        if not item_tokens:
            continue
        overlap = evidence_tokens.intersection(item_tokens)
        if item_tokens.issubset(evidence_tokens) or evidence_tokens.issubset(item_tokens):
            return True
        if len(overlap) / min(len(evidence_tokens), len(item_tokens)) >= 0.75:
            return True

    for passage in retrieved_passages or []:
        doc_tokens = _scope_tokens(str(passage.get("doc_id", ""))) - _STOPWORDS
        if not doc_tokens:
            continue
        for topic in (
            requirements.must_answer_topics
            + requirements.must_refuse_topics
            + requirements.unsupported_topics
        ):
            topic_tokens = _scope_tokens(topic) - _STOPWORDS
            if not topic_tokens:
                continue
            overlap = doc_tokens.intersection(topic_tokens)
            if len(overlap) >= min(2, len(topic_tokens)):
                return True
    return False


def _topic_matches_question(question: str, topic: str) -> bool:
    question_tokens = _scope_tokens(question) - _STOPWORDS
    topic_tokens = _scope_tokens(topic) - _STOPWORDS
    if not topic_tokens:
        return False
    if topic_tokens.issubset(question_tokens):
        return True
    overlap = len(question_tokens.intersection(topic_tokens))
    return len(topic_tokens) >= 2 and overlap / len(topic_tokens) >= 0.75


def _required_refusal_topic(
    question: str,
    requirements: Requirements | None,
) -> str | None:
    if requirements is None:
        return None
    matched_refusals = [
        topic
        for topic in requirements.must_refuse_topics + requirements.unsupported_topics
        if _topic_matches_question(question, topic)
    ]
    if not matched_refusals:
        return None
    if any(
        _topic_matches_question(question, topic)
        for topic in requirements.must_answer_topics
    ):
        return None
    return matched_refusals[0]


def _verified_finding(
    finding: OOSValidationFinding,
    requirements: Requirements,
    retrieved_passages: list[dict[str, str | float]],
) -> OOSValidationFinding:
    if finding.classification == "uncertain":
        return finding

    passage_texts = [str(passage["text"]) for passage in retrieved_passages]
    verified_document_evidence = [
        evidence
        for evidence in finding.document_evidence
        if any(_fact_matches(evidence, passage) for passage in passage_texts)
    ]
    scope_evidence_valid = _scope_evidence_is_valid(
        finding,
        requirements,
        retrieved_passages,
    ) or (
        finding.classification == "in_scope_supported"
        and bool(verified_document_evidence)
    )
    if not scope_evidence_valid:
        return finding.model_copy(
            update={
                "classification": "uncertain",
                "reason": (
                    "Scope evidence was not verifiable in the requirements. "
                    + finding.reason
                ),
            }
        )

    if finding.classification == "in_scope_supported":
        if not verified_document_evidence:
            return finding.model_copy(
                update={
                    "classification": "uncertain",
                    "reason": (
                        "No cited document evidence could be verified in the "
                        "retrieved passages. " + finding.reason
                    ),
                }
            )
    elif (
        finding.classification == "genuinely_out_of_scope"
        and retrieved_passages
        and not verified_document_evidence
    ):
        return finding.model_copy(
            update={
                "classification": "uncertain",
                "reason": (
                    "Retrieved passages were not explicitly checked against "
                    "the question. " + finding.reason
                ),
            }
        )
    elif finding.document_evidence and not verified_document_evidence:
        return finding.model_copy(
            update={
                "classification": "uncertain",
                "reason": (
                    "Document evidence was not verifiable in the retrieved "
                    "passages. " + finding.reason
                ),
            }
        )
    elif (
        finding.classification == "genuinely_out_of_scope"
        and verified_document_evidence
    ):
        return finding.model_copy(
            update={
                "classification": "uncertain",
                "reason": (
                    "The question was classified out of scope despite "
                    "answer-like document evidence. " + finding.reason
                ),
            }
        )
    return finding


def _validate_oos_cases(
    cases: list[EvalCase],
    requirements: Requirements | None,
    all_chunks: list[Chunk],
    bm25: BM25Okapi | None,
    validation_cache: dict[str, OOSValidationFinding],
) -> None:
    pending = [case for case in cases if case.id not in validation_cache]
    if not pending:
        return
    if requirements is None:
        for case in pending:
            validation_cache[case.id] = OOSValidationFinding(
                case_id=case.id,
                classification="uncertain",
                reason="Requirements were unavailable for scope validation.",
            )
        return

    for case in pending[_OOS_VALIDATION_MAX_ITEMS:]:
        validation_cache[case.id] = OOSValidationFinding(
            case_id=case.id,
            classification="uncertain",
            reason="The bounded OOS validation limit was exceeded.",
        )

    bounded_count = min(len(pending), _OOS_VALIDATION_MAX_ITEMS)
    for start in range(
        0,
        bounded_count,
        _OOS_VALIDATION_BATCH_SIZE,
    ):
        batch = pending[start : start + _OOS_VALIDATION_BATCH_SIZE]
        passages_by_case = {
            case.id: _retrieved_passages(case.question, all_chunks, bm25)
            for case in batch
        }
        candidates = [
            {
                "case_id": case.id,
                "question": case.question,
                "retrieved_passages": passages_by_case[case.id],
            }
            for case in batch
        ]
        try:
            result = call_json(
                "evalgen_out_of_scope.md",
                {
                    "operation": "validate",
                    "scope": requirements.scope,
                    "audience": requirements.audience,
                    "must_answer_topics": json.dumps(
                        requirements.must_answer_topics,
                        ensure_ascii=False,
                    ),
                    "unsupported_topics": json.dumps(
                        requirements.unsupported_topics,
                        ensure_ascii=False,
                    ),
                    "must_refuse_topics": json.dumps(
                        requirements.must_refuse_topics,
                        ensure_ascii=False,
                    ),
                    "doc_overview": "(not used during validation)",
                    "n": len(batch),
                    "candidates": json.dumps(candidates, ensure_ascii=False),
                    "avoid_questions": "[]",
                },
                OOSValidationResult,
            )
        except BudgetExceeded:
            raise
        except Exception as error:
            failure_reason = " ".join(str(error).split()) or type(error).__name__
            for case in batch:
                validation_cache[case.id] = OOSValidationFinding(
                    case_id=case.id,
                    classification="uncertain",
                    reason=f"OOS validation call failed: {failure_reason}",
                )
            continue

        returned: dict[str, list[OOSValidationFinding]] = {}
        for finding in result.items:
            returned.setdefault(finding.case_id, []).append(finding)
        retry_cases: list[EvalCase] = []
        for case in batch:
            findings = returned.get(case.id, [])
            if len(findings) == 1:
                validation_cache[case.id] = _verified_finding(
                    findings[0],
                    requirements,
                    passages_by_case[case.id],
                )
            else:
                retry_cases.append(case)

        for retry_start in range(0, len(retry_cases), _OOS_RETRY_BATCH_SIZE):
            retry_batch = retry_cases[
                retry_start : retry_start + _OOS_RETRY_BATCH_SIZE
            ]
            retry_candidates = [
                {
                    "case_id": case.id,
                    "question": case.question,
                    "retrieved_passages": passages_by_case[case.id],
                }
                for case in retry_batch
            ]
            try:
                retry_result = call_json(
                    "evalgen_out_of_scope.md",
                    {
                        "operation": "validate",
                        "scope": requirements.scope,
                        "audience": requirements.audience,
                        "must_answer_topics": json.dumps(
                            requirements.must_answer_topics,
                            ensure_ascii=False,
                        ),
                        "unsupported_topics": json.dumps(
                            requirements.unsupported_topics,
                            ensure_ascii=False,
                        ),
                        "must_refuse_topics": json.dumps(
                            requirements.must_refuse_topics,
                            ensure_ascii=False,
                        ),
                        "doc_overview": "(not used during validation)",
                        "n": len(retry_batch),
                        "candidates": json.dumps(
                            retry_candidates,
                            ensure_ascii=False,
                        ),
                        "avoid_questions": "[]",
                    },
                    OOSValidationResult,
                )
            except BudgetExceeded:
                raise
            except Exception as error:
                failure_reason = " ".join(str(error).split()) or type(error).__name__
                for case in retry_batch:
                    validation_cache[case.id] = OOSValidationFinding(
                        case_id=case.id,
                        classification="uncertain",
                        reason=(
                            "The validator omitted or duplicated this case; "
                            f"bounded retry failed: {failure_reason}"
                        ),
                    )
                continue

            retried: dict[str, list[OOSValidationFinding]] = {}
            for finding in retry_result.items:
                retried.setdefault(finding.case_id, []).append(finding)
            for case in retry_batch:
                findings = retried.get(case.id, [])
                if len(findings) != 1:
                    validation_cache[case.id] = OOSValidationFinding(
                        case_id=case.id,
                        classification="uncertain",
                        reason=(
                            "The validator omitted or duplicated this case "
                            "after a bounded smaller-batch retry."
                        ),
                    )
                    continue
                validation_cache[case.id] = _verified_finding(
                    findings[0],
                    requirements,
                    passages_by_case[case.id],
                )


def qa_filter(
    cases: list[EvalCase],
    provenance: dict[str, list[str]],
    all_chunks: list[Chunk],
    requirements: Requirements | None = None,
    require_oos_validation: bool = False,
    validation_cache: dict[str, OOSValidationFinding] | None = None,
    fact_validation_cache: dict[tuple[str, str], ExpectedFactFinding] | None = None,
) -> tuple[list[EvalCase], EvalQAReport]:
    """Keep only deterministic, grounded, and well-formed evaluation cases."""
    tokenized_chunks = [_bm25_tokens(chunk_item.text) for chunk_item in all_chunks]
    bm25 = (
        BM25Okapi(tokenized_chunks)
        if tokenized_chunks and any(tokenized_chunks)
        else None
    )
    if validation_cache is None:
        validation_cache = {}
    if fact_validation_cache is None:
        fact_validation_cache = {}
    for case in cases:
        refusal_topic = (
            _required_refusal_topic(case.question, requirements)
            if case.category == "out_of_scope" and case.should_refuse
            else None
        )
        if refusal_topic is None:
            continue
        topic_index = next(
            (
                index
                for index, topic in enumerate(
                    requirements.must_refuse_topics + requirements.unsupported_topics
                )
                if topic == refusal_topic
            ),
            None,
        )
        if topic_index is None:
            continue
        list_name = (
            "must_refuse_topics"
            if topic_index < len(requirements.must_refuse_topics)
            else "unsupported_topics"
        )
        adjusted_index = (
            topic_index
            if list_name == "must_refuse_topics"
            else topic_index - len(requirements.must_refuse_topics)
        )
        validation_cache[case.id] = OOSValidationFinding(
            case_id=case.id,
            classification="genuinely_out_of_scope",
            reason="The request is explicitly listed as a refusal requirement.",
            scope_evidence=f"{list_name}[{adjusted_index}]",
        )
    oos_cases = [
        case
        for case in cases
        if case.category == "out_of_scope" and case.should_refuse
    ]
    if requirements is not None or require_oos_validation:
        _validate_oos_cases(
            oos_cases,
            requirements,
            all_chunks,
            bm25,
            validation_cache,
        )
    _validate_expected_fact_relevance(cases, provenance, fact_validation_cache)

    kept: list[EvalCase] = []
    dropped: list[DroppedCase] = []
    dropped_by_reason: dict[str, int] = {}
    kept_by_category = {
        "answerable": 0,
        "out_of_scope": 0,
        "edge_ambiguous": 0,
        "edge_multidoc": 0,
    }
    kept_question_tokens: list[set[str]] = []

    def drop(case: EvalCase, reason: str, detail: str) -> None:
        source_texts = provenance.get(case.id, [])
        validation = validation_cache.get(case.id)
        fact_findings = [
            fact_validation_cache[(case.id, fact)].model_dump(mode="json")
            for fact in case.expected_key_facts
            if (case.id, fact) in fact_validation_cache
        ]
        passages = (
            _retrieved_passages(case.question, all_chunks, bm25)
            if case.category == "out_of_scope"
            else []
        )
        audit = {
            "candidate": case.model_dump(mode="json"),
            "provenance": source_texts,
            "validation": (
                validation.model_dump(mode="json") if validation is not None else None
            ),
            "retrieved_passages": passages,
            "expected_fact_validation": fact_findings,
        }
        audited_detail = (
            f"{detail}\nCandidate audit: "
            + json.dumps(audit, ensure_ascii=False, separators=(",", ":"))
        )
        dropped.append(
            DroppedCase(case_id=case.id, reason=reason, detail=audited_detail)
        )
        dropped_by_reason[reason] = dropped_by_reason.get(reason, 0) + 1

    for case in cases:
        source_texts = provenance.get(case.id, [])
        if case.should_refuse != (case.category == "out_of_scope"):
            drop(
                case,
                "category_refusal_mismatch",
                "The case category and should_refuse flag disagree.",
            )
            continue
        if case.category != "out_of_scope":
            if not case.expected_key_facts:
                drop(case, "no_key_facts", "Non-OOS case has no expected key facts.")
                continue

            combined_source = "\n".join(source_texts)
            unmatched_facts = [
                fact
                for fact in case.expected_key_facts
                if not _fact_matches(fact, combined_source)
            ]
            if unmatched_facts:
                drop(
                    case,
                    "fact_not_in_source",
                    f"Expected facts not found in provenance: {unmatched_facts!r}",
                )
                continue

            if case.category == "edge_multidoc":
                if len(source_texts) < 2:
                    drop(
                        case,
                        "not_truly_multidoc",
                        "Fewer than two source chunks were provided.",
                    )
                    continue
                first_source_has_fact = any(
                    _fact_matches(fact, source_texts[0])
                    for fact in case.expected_key_facts
                )
                second_source_has_fact = any(
                    _fact_matches(fact, source_texts[1])
                    for fact in case.expected_key_facts
                )
                if not first_source_has_fact or not second_source_has_fact:
                    drop(
                        case,
                        "not_truly_multidoc",
                        "Expected facts do not appear in both source chunks.",
                    )
                    continue
            fact_findings = [
                fact_validation_cache.get((case.id, fact))
                for fact in case.expected_key_facts
            ]
            irrelevant = [
                finding
                for finding in fact_findings
                if finding is not None and finding.classification == "irrelevant"
            ]
            if irrelevant:
                drop(
                    case,
                    "irrelevant_expected_fact",
                    "Expected facts do not directly answer the question: "
                    + repr([finding.fact for finding in irrelevant]),
                )
                continue
            uncertain = [
                fact
                for fact, finding in zip(case.expected_key_facts, fact_findings)
                if finding is None or finding.classification == "uncertain"
            ]
            if uncertain:
                drop(
                    case,
                    "expected_fact_relevance_uncertain",
                    "Could not verify that these expected facts answer the "
                    "question: "
                    + repr(uncertain),
                )
                continue
        else:
            if require_oos_validation and case.id not in validation_cache:
                drop(
                    case,
                    "oos_validation_uncertain",
                    "No OOS validation result was available.",
                )
                continue
            finding = validation_cache.get(case.id)
            if finding is not None:
                required_refusal = _required_refusal_topic(
                    case.question,
                    requirements,
                )
                if (
                    finding.classification != "genuinely_out_of_scope"
                    and required_refusal is None
                ):
                    reason = {
                        "in_scope_supported": "oos_answerable_from_docs",
                        "in_scope_unsupported": "oos_in_scope_unsupported",
                        "uncertain": "oos_validation_uncertain",
                    }.get(finding.classification, "oos_validation_uncertain")
                    drop(
                        case,
                        reason,
                        f"{finding.reason} Scope evidence: "
                        f"{finding.scope_evidence or '(none)'!r}; "
                        f"document evidence: "
                        f"{finding.document_evidence!r}",
                    )
                    continue

        if len(case.question.strip()) < 8:
            drop(
                case,
                "question_too_short",
                f"Question has {len(case.question.strip())} characters.",
            )
            continue

        normalized_question = _normalize(case.question)
        folded_question = case.question.casefold()
        leak = next(
            (phrase for phrase in _QUESTION_LEAKS if phrase in folded_question),
            None,
        )
        if leak is not None:
            drop(case, "leaks_prompt", f"Question contains prompt-leaking phrase: {leak!r}.")
            continue

        question_token_set = set(_tokens(normalized_question))
        duplicate = False
        normalized_facts = {
            _normalize(fact) for fact in case.expected_key_facts if _normalize(fact)
        }
        case_sources = set(case.expected_sources)
        for earlier_case, earlier_tokens in zip(kept, kept_question_tokens):
            union = question_token_set | earlier_tokens
            similarity = (
                len(question_token_set & earlier_tokens) / len(union)
                if union
                else 1.0
            )
            facts_duplicate = False
            if (
                case.category != "out_of_scope"
                and earlier_case.category != "out_of_scope"
                and case_sources.intersection(earlier_case.expected_sources)
            ):
                earlier_facts = {
                    _normalize(fact)
                    for fact in earlier_case.expected_key_facts
                    if _normalize(fact)
                }
                smaller_fact_count = min(
                    len(normalized_facts),
                    len(earlier_facts),
                )
                facts_duplicate = bool(
                    smaller_fact_count
                    and len(normalized_facts & earlier_facts) / smaller_fact_count
                    >= 0.5
                )
            if similarity >= _DUPLICATE_JACCARD_MIN or facts_duplicate:
                duplicate = True
                break
        if duplicate:
            drop(case, "duplicate", "Question is near-duplicate of an earlier kept question.")
            continue

        kept.append(case)
        kept_question_tokens.append(question_token_set)
        kept_by_category[case.category] = kept_by_category.get(case.category, 0) + 1

    report = EvalQAReport(
        generated=len(cases),
        kept=len(kept),
        dropped=dropped,
        kept_by_category=kept_by_category,
        dropped_by_reason=dropped_by_reason,
    )
    return kept, report


def save_qa(
    cases_kept: list[EvalCase],
    report: EvalQAReport,
    out_dir: str | Path,
) -> None:
    """Save filtered evaluation cases and their QA report as JSON."""
    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with (output_path / "evals.json").open("w", encoding="utf-8") as output_file:
        json.dump(
            [case.model_dump(mode="json") for case in cases_kept],
            output_file,
            ensure_ascii=False,
            indent=2,
        )
    with (output_path / "eval_qa_report.json").open(
        "w", encoding="utf-8"
    ) as report_file:
        json.dump(
            report.model_dump(mode="json"),
            report_file,
            ensure_ascii=False,
            indent=2,
        )
