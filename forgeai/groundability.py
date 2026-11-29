"""Check whether document evidence can support requested answer topics."""

import logging
import re
from pathlib import Path

from forgeai.llm import BudgetExceeded, call_json
from forgeai.loader import Chunk, Doc, chunk_all
from forgeai.retrieval import Retriever
from forgeai.schemas import Requirements, RetrievalConfig, TopicCheck

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    {
        "about", "after", "also", "and", "are", "for", "from", "how", "into",
        "its", "may", "not", "our", "the", "their", "this", "that", "there",
        "these", "they", "what", "when", "where", "which", "with", "would",
    }
)
_MAX_RETRIEVED_PASSAGES = 5
_MAX_DISTRIBUTED_SAMPLES = 4
_MAX_TOPIC_CHECKS = 8
_PASSAGE_CHARS = 600


def _content_words(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"\w+", text.casefold())
        if len(word) > 2 and word not in _STOPWORDS
    }


def _normalized_text(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _topics_overlap(first: str, second: str) -> bool:
    first_words = _content_words(first)
    second_words = _content_words(second)
    if not first_words or not second_words:
        return _normalized_text(first) == _normalized_text(second)
    shared = len(first_words.intersection(second_words))
    return (
        first_words == second_words
        or first_words.issubset(second_words)
        or second_words.issubset(first_words)
        or shared / min(len(first_words), len(second_words)) >= 0.8
    )


def _append_note(existing: str, note: str) -> str:
    return f"{existing.rstrip()}\n{note}" if existing.strip() else note


def _csv_headers(text: str) -> list[str]:
    headers: list[str] = []
    for line in text.splitlines()[:3]:
        if "|" in line:
            candidates = [part.split(":", 1)[0].strip() for part in line.split("|")]
        elif ":" in line:
            candidates = [line.split(":", 1)[0].strip()]
        else:
            candidates = [part.strip() for part in line.split(",")]
        for candidate in candidates:
            if candidate and candidate not in headers:
                headers.append(candidate)
    return headers


def _document_inventory(docs: list[Doc]) -> str:
    lines: list[str] = []
    for doc in docs:
        filename = Path(doc.path).name or doc.doc_id
        details = f"- {filename} [id={doc.doc_id}, kind={doc.kind}]"
        if doc.kind == "csv":
            headers = _csv_headers(doc.text)
            if headers:
                details += "; CSV columns: " + ", ".join(headers)
        lines.append(details)
    inventory = "\n".join(lines)
    return inventory[:1200]


def _distributed_samples(chunks: list[Chunk]) -> list[Chunk]:
    groups: dict[str, list[Chunk]] = {}
    for chunk_item in chunks:
        groups.setdefault(chunk_item.doc_id, []).append(chunk_item)
    documents = list(groups.values())
    if not documents:
        return []

    sample_count = min(_MAX_DISTRIBUTED_SAMPLES, len(documents))
    if sample_count == 1:
        indexes = [0]
    else:
        indexes = [
            round(index * (len(documents) - 1) / (sample_count - 1))
            for index in range(sample_count)
        ]
    samples: list[Chunk] = []
    for index in indexes:
        document_chunks = documents[index]
        samples.append(document_chunks[len(document_chunks) // 2])
    return samples


def _evidence_bundle(
    topic: str,
    docs: list[Doc],
    chunks: list[Chunk],
    retriever: Retriever | None,
) -> tuple[str, str]:
    passages: dict[str, tuple[Chunk, float]] = {}
    topic_words = _content_words(topic)
    if retriever is not None:
        query_words = sorted(topic_words)
        queries = [topic, *query_words[:3]]
        for query in dict.fromkeys(query for query in queries if query.strip()):
            try:
                matches = retriever.search(query)[:_MAX_RETRIEVED_PASSAGES]
            except Exception:
                logger.exception("Alternative groundability retrieval failed")
                continue
            for chunk_item, score in matches:
                if topic_words.intersection(_content_words(chunk_item.text)):
                    current = passages.get(chunk_item.chunk_id)
                    if current is None or score > current[1]:
                        passages[chunk_item.chunk_id] = (chunk_item, score)

    retrieved = sorted(
        passages.values(),
        key=lambda item: item[1],
        reverse=True,
    )[:_MAX_RETRIEVED_PASSAGES]
    retrieved_chunks = [item[0] for item in retrieved]
    retrieval_words = _content_words(
        " ".join(chunk_item.text for chunk_item in retrieved_chunks)
    )
    overlap = (
        len(topic_words.intersection(retrieval_words)) / len(topic_words)
        if topic_words
        else 0.0
    )

    selected: list[tuple[str, Chunk]] = [
        ("retrieved", chunk_item) for chunk_item in retrieved_chunks
    ]
    selected_ids = {chunk_item.chunk_id for _, chunk_item in selected}
    if len(retrieved_chunks) < 3 or overlap < 0.5:
        for chunk_item in _distributed_samples(chunks):
            if chunk_item.chunk_id not in selected_ids:
                selected.append(("distributed sample", chunk_item))
                selected_ids.add(chunk_item.chunk_id)
            if len(selected) >= _MAX_RETRIEVED_PASSAGES + 2:
                break

    passage_text = "\n\n".join(
        f"[{kind}; document={chunk_item.doc_id}]\n"
        f"{chunk_item.text[:_PASSAGE_CHARS]}"
        for kind, chunk_item in selected
    )
    inventory = _document_inventory(docs)
    bundle_parts = []
    if inventory:
        bundle_parts.append("DOCUMENT INVENTORY AND METADATA:\n" + inventory)
    if passage_text:
        bundle_parts.append("RETRIEVED AND DISTRIBUTED PASSAGES:\n" + passage_text)
    return "\n\n".join(bundle_parts), passage_text


def _explicit_restrictions(requirements: Requirements) -> list[str]:
    prefix = "Explicit requester restriction:"
    return [
        line.split(":", 1)[1].strip()
        for line in requirements.groundability_notes.splitlines()
        if line.startswith(prefix) and line.split(":", 1)[1].strip()
    ]


def _is_uncertain(reason: str) -> bool:
    return re.search(
        r"\b(?:uncertain|inconclusive|cannot determine|can't determine|"
        r"not enough evidence|insufficient evidence)\b",
        reason,
        flags=re.IGNORECASE,
    ) is not None


def _evidence_is_verifiable(evidence: str, passage_text: str) -> bool:
    normalized_evidence = _normalized_text(evidence)
    normalized_passages = _normalized_text(passage_text)
    return bool(
        normalized_evidence
        and f" {normalized_evidence} " in f" {normalized_passages} "
    )


def _remove_overlapping(
    topics: list[str],
    target: str,
    exceptions: list[str] | None = None,
) -> list[str]:
    exceptions = exceptions or []
    return [
        topic
        for topic in topics
        if not _topics_overlap(topic, target)
        or any(_topics_overlap(topic, exception) for exception in exceptions)
    ]


def check_groundability(
    requirements: Requirements,
    docs: list[Doc],
    chunks: list[Chunk],
) -> Requirements:
    """Classify requested topics using retrieved and distributed document evidence."""
    result = requirements.model_copy(deep=True)
    if not chunks and docs:
        try:
            chunks = chunk_all(docs, size=700, overlap=100)
        except Exception:
            logger.exception("Could not chunk documents for groundability")

    retriever: Retriever | None = None
    if chunks:
        try:
            retriever = Retriever(
                chunks,
                RetrievalConfig(method="bm25", top_k=_MAX_RETRIEVED_PASSAGES),
            )
        except Exception:
            logger.exception("Could not initialize groundability retrieval")

    notes = result.groundability_notes
    answer_topics: list[str] = []
    unsupported_topics = list(result.unsupported_topics)
    refuse_topics = list(result.must_refuse_topics)
    explicit_restrictions = _explicit_restrictions(result)
    supported_count = 0
    supported_evidence: list[str] = []
    unsupported_count = 0
    uncertain_topics: list[str] = []
    explicitly_restricted_count = 0
    llm_check_count = 0
    requested_topics = list(dict.fromkeys(
        [*result.must_answer_topics, *result.unsupported_topics]
    ))

    for topic in requested_topics:
        explicit_conflict = next(
            (
                restriction
                for restriction in explicit_restrictions
                if _topics_overlap(topic, restriction)
            ),
            None,
        )
        if explicit_conflict is not None:
            explicitly_restricted_count += 1
            unsupported_topics = _remove_overlapping(unsupported_topics, topic)
            if not any(_topics_overlap(topic, refused) for refused in refuse_topics):
                refuse_topics.append(explicit_conflict)
            notes = _append_note(
                notes,
                f"Groundability conflict resolved in favor of explicit requester "
                f"restriction {explicit_conflict!r}; {topic!r} was not checked "
                "as an answer topic.",
            )
            continue

        if not docs and not chunks:
            status = "uncertain"
            reason = "UNCERTAIN: no documents or passages were available."
            evidence = ""
            passage_text = ""
        elif llm_check_count >= _MAX_TOPIC_CHECKS:
            status = "uncertain"
            reason = (
                "UNCERTAIN: the per-run topic validation limit was reached; "
                "this topic was retained without asserting support or absence."
            )
            evidence = ""
            passage_text = ""
        else:
            try:
                bundle, passage_text = _evidence_bundle(
                    topic,
                    docs,
                    chunks,
                    retriever,
                )
                llm_check_count += 1
                check = call_json(
                    "groundability_topic.md",
                    {"topic": topic, "excerpts": bundle},
                    TopicCheck,
                )
                evidence = check.evidence.strip()
                reason = check.reason.strip()
                if check.supported:
                    if evidence and _evidence_is_verifiable(evidence, passage_text):
                        status = "supported"
                    else:
                        status = "uncertain"
                        reason = (
                            "UNCERTAIN: the claimed support could not be verified "
                            "against the supplied passages."
                        )
                elif _is_uncertain(reason):
                    status = "uncertain"
                else:
                    status = "unsupported"
                if not reason:
                    reason = (
                        "No concrete supporting information was identified."
                        if status == "unsupported"
                        else "UNCERTAIN: the available evidence was inconclusive."
                    )
            except Exception as error:
                logger.exception("Groundability check failed for topic %r", topic)
                status = "uncertain"
                reason = (
                    "UNCERTAIN: the topic check failed "
                    f"({type(error).__name__})."
                )
                evidence = ""
                passage_text = ""

        conflicting_refusals = [
            refusal
            for refusal in refuse_topics
            if _topics_overlap(topic, refusal)
            and not any(
                _topics_overlap(refusal, restriction)
                for restriction in explicit_restrictions
            )
        ]

        if status == "supported":
            supported_count += 1
            supported_evidence.append(evidence)
            answer_topics.append(topic)
            unsupported_topics = _remove_overlapping(unsupported_topics, topic)
            refuse_topics = _remove_overlapping(
                refuse_topics,
                topic,
                exceptions=explicit_restrictions,
            )
            detail = f"Supported topic: {topic}. Evidence: {evidence}"
            if conflicting_refusals:
                detail += (
                    " Requirement conflict resolved using document evidence; "
                    "the must-answer topic was retained."
                )
            notes = _append_note(notes, detail)
        elif status == "unsupported":
            unsupported_count += 1
            unsupported_topics = [
                existing
                for existing in unsupported_topics
                if not _topics_overlap(existing, topic)
            ]
            unsupported_topics.append(topic)
            refuse_topics = _remove_overlapping(
                refuse_topics,
                topic,
                exceptions=explicit_restrictions,
            )
            detail = f"Unsupported in-scope topic: {topic}. Reason: {reason}"
            if evidence and _evidence_is_verifiable(evidence, passage_text):
                detail += f" Evidence reviewed: {evidence}"
            else:
                passage_count = sum(
                    line.startswith("[") for line in passage_text.splitlines()
                )
                detail += (
                    " Evidence reviewed: document inventory and "
                    f"{passage_count} retrieved or distributed passage(s); "
                    "no concrete answer-bearing support was identified."
                )
            if conflicting_refusals:
                detail += (
                    " Requirement conflict resolved as unsupported in-scope "
                    "content, not a must-refuse topic."
                )
            notes = _append_note(notes, detail)
        else:
            answer_topics.append(topic)
            uncertain_topics.append(topic)
            unsupported_topics = _remove_overlapping(unsupported_topics, topic)
            refuse_topics = _remove_overlapping(
                refuse_topics,
                topic,
                exceptions=explicit_restrictions,
            )
            detail = (
                f"Uncertain groundability: {topic}. {reason} "
                "The topic remains requested; it was not classified as "
                "unsupported or must-refuse."
            )
            if conflicting_refusals:
                detail += " The conflicting refusal was removed; the conflict remains unresolved."
            if evidence and _evidence_is_verifiable(evidence, passage_text):
                detail += f" Evidence reviewed: {evidence}"
            notes = _append_note(notes, detail)

    # One extra targeted check at most. A supported parent quote is a
    # retrieval cue, not proof that the narrower question is answerable.
    for topic in list(unsupported_topics):
        generic = {"handling", "policy", "procedure", "guideline", "requirement", "rule"}
        cue_words = {
            word.removesuffix("s").removesuffix("ed") for word in _content_words(topic)
            if len(word) >= 4 and word.removesuffix("s") not in generic
        }
        parent_quote = next((
            quote for quote in supported_evidence
            if cue_words.intersection(word.removesuffix("s").removesuffix("ed") for word in _content_words(quote))
        ), None)
        if parent_quote is None:
            continue
        try:
            bundle, passages = _evidence_bundle(topic, docs, chunks, retriever)
            supplied = parent_quote + "\n" + passages
            check = call_json(
                "groundability_topic.md",
                {"topic": topic, "excerpts": (
                    "Verified evidence from a related supported topic. Check whether it directly "
                    "answers the narrower topic:\n" + parent_quote + "\n" + bundle
                )},
                TopicCheck,
            )
            quote_words = {word.removesuffix("s").removesuffix("ed") for word in _content_words(check.evidence)}
            supported = (
                check.supported and cue_words.issubset(quote_words)
                and _evidence_is_verifiable(check.evidence, supplied)
            )
        except BudgetExceeded:
            raise
        except Exception:
            logger.exception("Targeted groundability recheck failed for %r", topic)
            supported = False
        unsupported_topics.remove(topic)
        answer_topics.append(topic)
        unsupported_count -= 1
        if supported:
            supported_count += 1
            note = f"Targeted groundability recheck supported {topic}. Evidence: {check.evidence}"
        else:
            uncertain_topics.append(topic)
            note = f"Uncertain groundability: {topic}. UNCERTAIN: targeted recheck did not establish support."
        notes = _append_note(notes, note)
        break

    checked_count = supported_count + unsupported_count + len(uncertain_topics)
    summary = (
        f"Checked {checked_count} topics; {supported_count} supported, "
        f"{unsupported_count} unsupported, {len(uncertain_topics)} uncertain."
        if checked_count
        else (
            f"Checked 0 topics; excluded {explicitly_restricted_count} explicitly "
            "restricted topic(s) from groundability checks."
            if explicitly_restricted_count
            else "Checked 0 topics; no must-answer topics were available for verification."
        )
    )
    result.must_answer_topics = answer_topics
    result.unsupported_topics = unsupported_topics
    result.must_refuse_topics = refuse_topics
    result.groundability_notes = _append_note(notes, summary)
    return result
