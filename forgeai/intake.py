"""Gather and turn requester context into assistant requirements."""

import json
import logging
import re
from pathlib import Path

from forgeai.loader import Doc, chunk
from forgeai.llm import call_json
from forgeai.schemas import Questions, Requirements

logger = logging.getLogger(__name__)

_DEFAULT_ANSWER = "(not answered; use sensible defaults)"
_FALLBACK_REFUSAL = "Requests outside the stated scope."
_TOPIC_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "in", "into", "is", "of", "on", "or", "the", "to", "with",
    }
)
_RESTRICTION_PATTERNS = (
    re.compile(
        r"\b(?:do\s+not|don't|never|must\s+not|must\s+never|should\s+not|"
        r"should\s+never|exclude)\s+"
        r"(?:answer|discuss|explain|cover|address|respond\s+to|provide\s+information\s+about)\s+"
        r"(?:(?:any\s+)?(?:questions?|requests?|topics?|subjects?|information)\s+"
        r"(?:about|on|regarding|concerning|related\s+to|for)\s+)?"
        r"(?P<topic>[^.!?;\n]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:must|should)\s+refuse\s+(?:to\s+(?:answer|discuss|explain)\s+|"
        r"(?:questions?|requests?|topics?)\s+(?:about|on|regarding|concerning)\s+)"
        r"(?P<topic>[^.!?;\n]+)",
        re.IGNORECASE,
    ),
)


def build_doc_overview(docs: list[Doc], max_chars: int = 2500) -> str:
    """Render bounded, distributed evidence and metadata from every document."""
    if max_chars < 0:
        raise ValueError("max_chars must be non-negative")
    if max_chars == 0 or not docs:
        return ""

    per_doc_budget = max(1, max_chars // len(docs))
    entries: list[str] = []
    for doc in docs:
        filename = Path(doc.path).name or doc.doc_id
        header = f"Document: {filename} [kind={doc.kind}]"
        entry_lines = [header]
        if doc.kind == "csv":
            headers = _csv_headers(doc.text)
            if headers:
                entry_lines.append("CSV columns: " + ", ".join(headers))

        text = "\n".join(
            " ".join(chunk_item.text.split())
            for chunk_item in chunk(doc, size=600, overlap=0)
            if chunk_item.text.strip()
        )
        if text:
            excerpt_budget = max(
                1,
                (per_doc_budget - sum(len(line) for line in entry_lines) - 16) // 3,
            )
            sample_positions = (
                0,
                max(0, len(text) // 2 - excerpt_budget // 2),
                max(0, len(text) - excerpt_budget),
            )
            samples: list[str] = []
            for position in sample_positions:
                sample = text[position : position + excerpt_budget].strip()
                if sample and sample not in samples:
                    samples.append(sample)
            entry_lines.extend(f"Evidence excerpt: {sample}" for sample in samples)

        entry = "\n".join(entry_lines)
        entries.append(entry[:per_doc_budget])
    return "\n".join(entries)[:max_chars]


def _csv_headers(text: str) -> list[str]:
    headers: list[str] = []
    for line in text.splitlines()[:3]:
        if "|" in line:
            fields = line.split("|")
            candidates = [field.split(":", 1)[0].strip() for field in fields]
        elif ":" in line:
            candidates = [field.split(":", 1)[0].strip() for field in line.split("|")]
        else:
            candidates = [field.strip() for field in line.split(",")]
        for candidate in candidates:
            if candidate and candidate not in headers:
                headers.append(candidate)
    return headers


def _topic_tokens(topic: str) -> set[str]:
    return {
        token
        for token in re.findall(r"\w+", topic.casefold())
        if token not in _TOPIC_STOPWORDS and len(token) > 1
    }


def _topics_overlap(first: str, second: str) -> bool:
    first_tokens = _topic_tokens(first)
    second_tokens = _topic_tokens(second)
    if not first_tokens or not second_tokens:
        return " ".join(first.casefold().split()) == " ".join(second.casefold().split())
    shared_count = len(first_tokens.intersection(second_tokens))
    return (
        first_tokens == second_tokens
        or first_tokens.issubset(second_tokens)
        or second_tokens.issubset(first_tokens)
        or shared_count / min(len(first_tokens), len(second_tokens)) >= 0.8
    )


def _clean_restriction(topic: str) -> str:
    cleaned = re.split(
        r"\b(?:but|however|instead|unless|except)\b",
        topic,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    cleaned = re.sub(
        r"^(?:any|all|questions?|requests?|topics?|subjects?|information)\s+"
        r"(?:(?:about|on|regarding|concerning|related\s+to|for)\s+)?",
        "",
        cleaned.strip(),
        flags=re.IGNORECASE,
    )
    return cleaned.strip(" \t\r\n,:-")


def _explicit_restrictions(texts: list[str]) -> list[str]:
    restrictions: list[str] = []
    for text in texts:
        for pattern in _RESTRICTION_PATTERNS:
            for match in pattern.finditer(text):
                prefix = re.split(r"[.!?;\n]", text[:match.start()])[-1].strip()
                imperative = re.fullmatch(r"(?:please|(?:yes|no|for the assistant)\s*,)?", prefix, re.I)
                assistant_subject = re.search(r"\b(?:assistant|agent|bot|chatbot|you)\s*$", prefix, re.I)
                if not (imperative or assistant_subject):
                    continue
                topic = _clean_restriction(match.group("topic"))
                if topic and not any(
                    _topics_overlap(topic, existing) for existing in restrictions
                ):
                    restrictions.append(topic)
    return restrictions


def _append_note(existing: str, note: str) -> str:
    return f"{existing.rstrip()}\n{note}" if existing.strip() else note


def _reconcile_requirements(
    requirements: Requirements,
    brief: str,
    answers: list[str],
    question_error: str | None = None,
) -> Requirements:
    result = requirements.model_copy(deep=True)
    explicit_restrictions = _explicit_restrictions(
        [brief, *(answer for answer in answers if answer != _DEFAULT_ANSWER)]
    )
    must_answer = list(dict.fromkeys(result.must_answer_topics))
    must_refuse = list(dict.fromkeys(result.must_refuse_topics))
    unsupported = list(dict.fromkeys(result.unsupported_topics))
    notes = "\n".join(
        line for line in result.groundability_notes.splitlines()
        if not line.lstrip().casefold().startswith("explicit requester restriction:")
    )

    for restriction in explicit_restrictions:
        matching_answers = [
            topic for topic in must_answer if _topics_overlap(topic, restriction)
        ]
        if matching_answers:
            must_answer = [
                topic
                for topic in must_answer
                if not _topics_overlap(topic, restriction)
            ]
            for answer_topic in matching_answers:
                notes = _append_note(
                    notes,
                    "Requirement conflict resolved in favor of the explicit "
                    f"requester restriction {restriction!r}; removed "
                    f"{answer_topic!r} from must-answer topics.",
                )
        unsupported = [
            topic
            for topic in unsupported
            if not _topics_overlap(topic, restriction)
        ]
        if not any(_topics_overlap(restriction, topic) for topic in must_refuse):
            must_refuse.append(restriction)
        notes = _append_note(
            notes,
            f"Explicit requester restriction: {restriction}",
        )

    for answer_topic in must_answer:
        conflicting_refusals = [
            topic
            for topic in must_refuse
            if _topics_overlap(answer_topic, topic)
            and not any(
                _topics_overlap(topic, restriction)
                for restriction in explicit_restrictions
            )
        ]
        for refusal_topic in conflicting_refusals:
            must_refuse.remove(refusal_topic)
            notes = _append_note(
                notes,
                "Requirement conflict resolved in favor of the requested "
                f"must-answer topic {answer_topic!r}; removed conflicting "
                f"must-refuse topic {refusal_topic!r} pending document "
                "groundability validation.",
            )

    for unsupported_topic in unsupported:
        conflicting_refusals = [
            topic
            for topic in must_refuse
            if _topics_overlap(unsupported_topic, topic)
            and not any(
                _topics_overlap(topic, restriction)
                for restriction in explicit_restrictions
            )
        ]
        for refusal_topic in conflicting_refusals:
            must_refuse.remove(refusal_topic)
            notes = _append_note(
                notes,
                "Requirement conflict resolved as an in-scope unsupported "
                f"topic {unsupported_topic!r}, not a must-refuse topic.",
            )

    if question_error:
        notes = _append_note(
            notes,
            f"Clarifying-question generation failed; requirements were "
            f"derived without Q&A: {question_error}",
        )
    result.must_answer_topics = must_answer
    generic_refusals = [
        topic for topic in must_refuse if topic.strip().rstrip(".").casefold()
        == _FALLBACK_REFUSAL.rstrip(".").casefold()
    ]
    result.must_refuse_topics = list(dict.fromkeys([*explicit_restrictions, *generic_refusals]))
    result.unsupported_topics = unsupported
    result.groundability_notes = notes
    return result


def _fallback_requirements(brief: str) -> Requirements:
    normalized_brief = " ".join(brief.split())
    scope = (
        re.split(r"(?<=[.!?])\s+", normalized_brief, maxsplit=1)[0]
        if normalized_brief
        else "Answer questions using the supplied documents."
    )
    return Requirements(
        scope=scope,
        audience="General users",
        tone="Clear and professional",
        must_answer_topics=[],
        must_refuse_topics=[_FALLBACK_REFUSAL],
        groundability_notes=(
            "Requirements generation failed; no document topics were inferred "
            "as supported."
        ),
    )


def _save_intake_qa(
    out_dir: str,
    questions: list[str],
    answers: list[str],
) -> None:
    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with (output_path / "intake_qa.json").open("w", encoding="utf-8") as output_file:
        json.dump(
            {"questions": questions, "answers": answers},
            output_file,
            ensure_ascii=False,
            indent=2,
        )


def run_intake(
    brief: str,
    docs: list[Doc],
    interactive: bool,
    answers: list[str] | None = None,
    max_questions: int = 5,
    out_dir: str | None = None,
) -> Requirements:
    """Ask bounded clarifying questions and build a requirements model."""
    if max_questions < 0:
        raise ValueError("max_questions must be non-negative")

    question_limit = min(max_questions, 5)
    doc_overview = build_doc_overview(docs)
    questions: list[str] = []
    answer_values: list[str] = []
    question_error: str | None = None

    if question_limit:
        try:
            question_result = call_json(
                "intake_questions.md",
                {
                    "brief": brief,
                    "doc_overview": doc_overview,
                    "max_questions": question_limit,
                },
                Questions,
            )
            questions = question_result.questions[:question_limit]
        except Exception as error:
            logger.exception("Could not generate intake questions")
            question_error = type(error).__name__

    if interactive:
        answer_values = [
            input(f"{question}\n> ") or _DEFAULT_ANSWER
            for question in questions
        ]
    elif answers is not None:
        answer_values = [
            answers[index]
            if index < len(answers) and answers[index].strip()
            else _DEFAULT_ANSWER
            for index in range(len(questions))
        ]
    else:
        answer_values = [_DEFAULT_ANSWER for _ in questions]

    if out_dir is not None:
        try:
            _save_intake_qa(out_dir, questions, answer_values)
        except OSError:
            logger.exception("Could not save intake Q&A")

    qa = "\n".join(
        f"Q: {question}\nA: {answer}"
        for question, answer in zip(questions, answer_values)
    )
    try:
        requirements = call_json(
            "intake_requirements.md",
            {
                "brief": brief,
                "doc_overview": doc_overview,
                "qa": qa,
            },
            Requirements,
        )
    except Exception as error:
        logger.exception("Could not generate intake requirements")
        requirements = _fallback_requirements(brief)
        question_error = type(error).__name__
    return _reconcile_requirements(
        requirements,
        brief,
        answer_values,
        question_error=question_error,
    )
