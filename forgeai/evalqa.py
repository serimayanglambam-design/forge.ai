"""Deterministic quality checks for generated evaluation cases."""

import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from rank_bm25 import BM25Okapi

from forgeai.loader import Chunk
from forgeai.schemas import DroppedCase, EvalCase, EvalQAReport

OOS_BM25_MAX = 12.0
_FUZZY_RATIO_MIN = 0.9
_DUPLICATE_JACCARD_MIN = 0.7
_QUESTION_LEAKS = ("passage", "document says", "according to the text")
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


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def _bm25_tokens(text: str) -> list[str]:
    return _tokens(text)


def _oos_retrieval_score(
    question: str,
    tokenized_chunks: list[list[str]],
    bm25: BM25Okapi | None,
) -> tuple[float, float, bool]:
    query_tokens = _bm25_tokens(question)
    non_stopword_tokens = [
        token for token in query_tokens if token not in _STOPWORDS
    ]
    if not tokenized_chunks or bm25 is None:
        top_score = 0.0
    else:
        scores = bm25.get_scores(query_tokens)
        top_score = float(max(scores)) if len(scores) else 0.0

    if not non_stopword_tokens or not tokenized_chunks:
        return top_score, 0.0, not non_stopword_tokens

    corpus_tokens = {token for chunk_tokens in tokenized_chunks for token in chunk_tokens}
    every_token_in_corpus = all(
        token in corpus_tokens for token in non_stopword_tokens
    )

    overlap_ratio = max(
        sum(token in set(chunk_tokens) for token in non_stopword_tokens)
        / len(non_stopword_tokens)
        for chunk_tokens in tokenized_chunks
    )
    return top_score, overlap_ratio, every_token_in_corpus


def qa_filter(
    cases: list[EvalCase],
    provenance: dict[str, list[str]],
    all_chunks: list[Chunk],
) -> tuple[list[EvalCase], EvalQAReport]:
    """Keep only deterministic, grounded, and well-formed evaluation cases."""
    tokenized_chunks = [_bm25_tokens(chunk_item.text) for chunk_item in all_chunks]
    bm25 = (
        BM25Okapi(tokenized_chunks)
        if tokenized_chunks and any(tokenized_chunks)
        else None
    )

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
        dropped.append(DroppedCase(case_id=case.id, reason=reason, detail=detail))
        dropped_by_reason[reason] = dropped_by_reason.get(reason, 0) + 1

    for case in cases:
        source_texts = provenance.get(case.id, [])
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
        else:
            top_score, overlap_ratio, every_token_in_corpus = _oos_retrieval_score(
                case.question, tokenized_chunks, bm25
            )
            bm25_answerable = (
                len(all_chunks) >= 20 and top_score > OOS_BM25_MAX
            )
            token_overlap_answerable = (
                overlap_ratio >= 0.85 and every_token_in_corpus
            )
            if bm25_answerable or token_overlap_answerable:
                drop(
                    case,
                    "oos_answerable_from_docs",
                    f"Top BM25 score: {top_score:.4f}; "
                    f"single-chunk question-token overlap: {overlap_ratio:.1%}.",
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
