"""Check whether document excerpts can support requested answer topics."""

import logging
import re

from forgeai.llm import call_json
from forgeai.loader import Chunk, Doc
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
_MIN_CONTENT_OVERLAP = 0.2


def _content_words(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"\w+", text.casefold())
        if len(word) > 2 and word not in _STOPWORDS
    }


def _append_note(existing: str, note: str) -> str:
    return f"{existing.rstrip()}\n{note}" if existing.strip() else note


def check_groundability(
    requirements: Requirements,
    docs: list[Doc],
    chunks: list[Chunk],
) -> Requirements:
    """Move unsupported requested topics into refusal scope without failing."""
    result = requirements.model_copy(deep=True)
    try:
        retriever = Retriever(
            chunks,
            RetrievalConfig(method="bm25", top_k=3),
        )
    except Exception as error:
        logger.exception("Could not initialize groundability retrieval")
        result.groundability_notes = _append_note(
            result.groundability_notes,
            f"Groundability checks could not start across {len(docs)} documents; "
            f"requested topics were retained: {error}",
        )
        return result

    supported_topics: list[str] = []
    unsupported_topics = list(result.unsupported_topics)
    refuse_topics = list(result.must_refuse_topics)
    notes = result.groundability_notes

    for topic in result.must_answer_topics:
        try:
            retrieved = retriever.search(topic)[:3]
            excerpts = "\n\n".join(chunk_item.text for chunk_item, _ in retrieved)
            topic_words = _content_words(topic)
            excerpt_words = _content_words(excerpts)
            overlap = (
                len(topic_words.intersection(excerpt_words)) / len(topic_words)
                if topic_words
                else 0.0
            )

            if not retrieved or not topic_words or overlap < _MIN_CONTENT_OVERLAP:
                supported = False
                reason = (
                    "The top retrieved excerpts had almost no content-word "
                    "overlap with the topic."
                )
                evidence = (
                    "No substantial keyword overlap was found in the top "
                    "retrieved excerpts."
                )
            else:
                check = call_json(
                    "groundability_topic.md",
                    {"topic": topic, "excerpts": excerpts},
                    TopicCheck,
                )
                supported = check.supported
                evidence = check.evidence.strip()
                reason = check.reason.strip() or (
                    "The excerpts do not provide concrete supporting information."
                )

            if supported:
                supported_topics.append(topic)
                continue

            if topic not in unsupported_topics:
                unsupported_topics.append(topic)
            if topic not in refuse_topics:
                refuse_topics.append(topic)
            detail = f"Unsupported topic: {topic}. Reason: {reason}"
            if evidence:
                detail += f" Evidence: {evidence}"
            notes = _append_note(notes, detail)
        except Exception as error:
            logger.exception("Groundability check failed for topic %r", topic)
            supported_topics.append(topic)
            notes = _append_note(
                notes,
                f"Groundability check failed for topic {topic!r}; "
                f"topic retained: {error}",
            )

    result.must_answer_topics = supported_topics
    result.unsupported_topics = unsupported_topics
    result.must_refuse_topics = refuse_topics
    result.groundability_notes = notes
    return result
