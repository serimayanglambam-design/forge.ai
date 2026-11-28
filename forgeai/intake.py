"""Gather and turn requester context into assistant requirements."""

import json
import logging
from pathlib import Path

from forgeai.loader import Doc
from forgeai.llm import call_json
from forgeai.schemas import Questions, Requirements

logger = logging.getLogger(__name__)

_DEFAULT_ANSWER = "(not answered; use sensible defaults)"
_FALLBACK_REFUSAL = (
    "Requests outside the stated scope or unsupported by the supplied documents."
)


def build_doc_overview(docs: list[Doc], max_chars: int = 2500) -> str:
    """Render a bounded overview with the name, kind, and opening text of each doc."""
    if max_chars < 0:
        raise ValueError("max_chars must be non-negative")

    lines = [
        f"{Path(doc.path).name or doc.doc_id} [{doc.kind}]: "
        f"{' '.join(doc.text[:300].split())}"
        for doc in docs
    ]
    return "\n".join(lines)[:max_chars]


def _fallback_requirements(brief: str) -> Requirements:
    scope = " ".join(brief.split()) or "Answer questions using the supplied documents."
    return Requirements(
        scope=scope,
        audience="General users",
        tone="Clear and professional",
        must_answer_topics=[scope],
        must_refuse_topics=[_FALLBACK_REFUSAL],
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
        except Exception:
            logger.exception("Could not generate intake questions")
            if out_dir is not None:
                try:
                    _save_intake_qa(out_dir, questions, answer_values)
                except OSError:
                    logger.exception("Could not save intake Q&A")
            return _fallback_requirements(brief)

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
        return call_json(
            "intake_requirements.md",
            {
                "brief": brief,
                "doc_overview": doc_overview,
                "qa": qa,
            },
            Requirements,
        )
    except Exception:
        logger.exception("Could not generate intake requirements")
        return _fallback_requirements(brief)
