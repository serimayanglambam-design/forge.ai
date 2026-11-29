"""Critic-optimizer loop for refining generic agent definitions."""

import json
import logging
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from forgeai.judge import answer_cases, judge_answers, score
from forgeai.generator import _prompt_conflicts_with_requirements
from forgeai.llm import BudgetExceeded, call_json, current_budget
from forgeai.runner import Agent, load_agent
from forgeai.schemas import (
    AgentDefinition,
    Change,
    EvalCase,
    IterationRecord,
    JudgedCase,
    PromptPatch,
    Requirements,
)

logger = logging.getLogger(__name__)

_FAILURE_ORDER = (
    "execution_error",
    "retrieval_miss",
    "incorrect_refusal",
    "invalid_evidence_id",
    "unsupported_claim",
    "missing_citation",
    "grounding_failure",
    "expected_fact_failure",
    "prompt_defect",
)
_GROUNDING_RULE = (
    "Use only facts stated in the provided passages. If a number or name is "
    "not in the passages, do not state it."
)
_REFUSAL_RULE = (
    "If the passages contain the answer, answer it. Only use the refusal phrase "
    "when the passages do not contain the information."
)
_CITATION_RULE = (
    "Cite only the exact identifier of a supplied passage that supports the "
    "claim, and never invent or attach an unrelated source."
)
_EXPECTED_FACT_RULE = (
    "Answer each requested part directly and include the supported values, "
    "entities, and units needed to resolve it."
)
_UNSAFE_PATCH_PATTERN = re.compile(
    r"\[[^\]]+\]|\b(?:must not|should not|will not|never|refuse|decline|"
    r"prohibited|do not|don't)\b",
    re.IGNORECASE,
)


def _log_error(out_path: Path, stage: str, error: Exception) -> None:
    message = f"{stage}: {' '.join(str(error).split())}"
    logger.error(message, exc_info=True)
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        with (out_path / "errors.log").open("a", encoding="utf-8") as error_file:
            error_file.write(message + "\n")
    except Exception:
        logger.exception("Could not write optimizer error log")


def _write_json(out_path: Path, name: str, value: object) -> None:
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        with (out_path / name).open("w", encoding="utf-8") as output_file:
            json.dump(value, output_file, ensure_ascii=False, indent=2)
    except Exception as error:
        _log_error(out_path, f"Could not write {name}", error)


def _append_optimizer_event(
    out_path: Path,
    iteration: int,
    phase: str,
    message: str,
    details: dict[str, object],
) -> None:
    entry: dict[str, object] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stage": "optimizer",
        "iteration": iteration,
        "phase": phase,
        "message": message,
        **details,
    }
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        with (out_path / "events.jsonl").open("a", encoding="utf-8") as event_file:
            event_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        logger.exception("Could not append optimizer event for iteration %d", iteration)


def _definition_json(definition: AgentDefinition) -> dict[str, object]:
    return definition.model_dump(mode="json")


def _build_agent(definition: AgentDefinition, docs_dir: str) -> Agent:
    with tempfile.TemporaryDirectory(prefix="forgeai_optimizer_") as temporary_dir:
        definition_path = Path(temporary_dir) / "agent.json"
        definition_path.write_text(
            definition.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return load_agent(str(definition_path), docs_dir)


def _failure_cause(result: JudgedCase) -> str:
    if result.failure_reasons:
        return result.failure_reasons[0]
    if result.execution_error:
        return "execution_error"
    if not result.retrieval_ok or result.failure_category == "retrieval_miss":
        return "retrieval_miss"
    if (
        not result.refusal_ok
        or result.failure_category == "wrong_refusal"
    ):
        return "incorrect_refusal"
    issues = {item["reason"] for item in (result.citation_diagnostics or {}).get("issues", [])}
    if "unknown_evidence_id" in issues:
        return "invalid_evidence_id"
    if issues.intersection({"unsupported_claim", "question_placeholder"}):
        return "unsupported_claim"
    if not result.citation_ok:
        return "missing_citation"
    if (
        not result.numbers_grounded
        or result.llm_grounded is False
        or not result.grounded
        or result.failure_category == "hallucination"
    ):
        return "grounding_failure"
    if result.facts_missing:
        return "expected_fact_failure"
    return "prompt_defect"


def _failure_counts(results: list[JudgedCase]) -> dict[str, int]:
    counts = Counter(
        _failure_cause(result)
        for result in results
        if not result.passed
    )
    return {
        category: counts[category]
        for category in _FAILURE_ORDER
        if counts[category]
    }


def _grounding_coverage(results: list[JudgedCase] | None) -> dict[str, int] | None:
    if results is None:
        return None
    counts = Counter(result.grounding_method or "skipped" for result in results)
    return {key: counts[key] for key in ("llm", "deterministic", "skipped", "execution_error")}


def _quality_mode(results: list[JudgedCase] | None) -> str | None:
    coverage = _grounding_coverage(results)
    if coverage is None:
        return None
    if not coverage["llm"]:
        return "deterministic"
    # Refusals can be checked without a factual grounding verdict. A skipped
    # non-refusal or an execution error leaves the LLM policy incomplete.
    fully_judged = all(
        result.grounding_method == "llm" or (
            result.grounding_method == "skipped" and result.refused and result.refusal_ok
        )
        for result in results
    )
    return "llm_grounded" if fully_judged else "hybrid_policy"


def _quality_score(results: list[JudgedCase] | None, mode: str) -> float | None:
    return _score_pass_rate(results) if results is not None and _quality_mode(results) == mode else None


def _failed_case_ids(results: list[JudgedCase]) -> list[str]:
    return [result.case_id for result in results if not result.passed]


def _formatted_failures(results: list[JudgedCase]) -> str:
    failed = [result for result in results if not result.passed]
    representatives: list[JudgedCase] = []
    seen: set[str] = set()
    for category in _FAILURE_ORDER:
        representative = next(
            (item for item in failed if _failure_cause(item) == category),
            None,
        )
        if representative is not None:
            representatives.append(representative)
            seen.add(representative.case_id)
        if len(representatives) == 5:
            break
    representatives.extend(
        item
        for item in failed
        if item.case_id not in seen and len(representatives) < 5
    )
    return "\n\n".join(
        "\n".join(
            (
                f"Classified cause: {_failure_cause(result)}",
                f"Question: {result.question}",
                f"Answer: {result.answer}",
                f"Missing key facts: {', '.join(result.facts_missing)}",
                f"Judge note: {result.notes}",
            )
        )
        for result in representatives
    )


def _append_prompt_rule(prompt: str, rule: str) -> str:
    current = prompt.rstrip()
    if rule.casefold() in current.casefold():
        return current
    return f"{current}\n\n{rule}" if current else rule


def _try_patch(
    definition: AgentDefinition,
    category: str,
    results: list[JudgedCase],
    iteration: int,
    score_before: float,
    applied_patches: set[str],
    out_path: Path,
    requirements: Requirements | None = None,
) -> tuple[AgentDefinition, Change, str] | None:
    affected_ids = [
        result.case_id
        for result in results
        if not result.passed and _failure_cause(result) == category
    ]

    if category == "retrieval_miss":
        retrieval = definition.retrieval
        if retrieval.top_k < 8:
            field = "retrieval.top_k"
            old_value = str(retrieval.top_k)
            new_value = str(retrieval.top_k + 2)
            candidate_retrieval = retrieval.model_copy(
                update={"top_k": retrieval.top_k + 2}
            )
            reason = "Increase retrieval breadth for missed source documents."
        elif retrieval.method != "hybrid":
            field = "retrieval.method"
            old_value = retrieval.method
            new_value = "hybrid"
            candidate_retrieval = retrieval.model_copy(update={"method": "hybrid"})
            reason = "Use hybrid retrieval to improve source coverage."
        elif retrieval.chunk_size < 1400:
            field = "retrieval.chunk_size"
            old_value = str(retrieval.chunk_size)
            new_size = min(retrieval.chunk_size + 200, 1400)
            new_value = str(new_size)
            candidate_retrieval = retrieval.model_copy(
                update={"chunk_size": new_size}
            )
            reason = "Increase chunk size to retain more source context."
        else:
            return None

        patch_key = f"{field}:{old_value}->{new_value}"
        if patch_key in applied_patches:
            return None
        candidate = definition.model_copy(
            update={"retrieval": candidate_retrieval},
            deep=True,
        )

    elif category in {
        "missing_citation",
        "invalid_evidence_id",
        "unsupported_claim",
        "incorrect_refusal",
        "grounding_failure",
        "expected_fact_failure",
    }:
        field = "system_prompt"
        old_value = definition.system_prompt
        rule = {
            "missing_citation": _CITATION_RULE,
            "invalid_evidence_id": "For structured answers, use only the bare ID from the Evidence ID field.",
            "unsupported_claim": "Copy complete, responsive source statements. Resolve question blanks from the source instead of copying them.",
            "incorrect_refusal": _REFUSAL_RULE,
            "grounding_failure": _GROUNDING_RULE,
            "expected_fact_failure": _EXPECTED_FACT_RULE,
        }[category]
        new_value = _append_prompt_rule(old_value, rule)
        if new_value == old_value.rstrip():
            return None
        patch_key = f"system_prompt:{category}:{rule.casefold()}"
        if patch_key in applied_patches:
            return None
        candidate = definition.model_copy(
            update={"system_prompt": new_value},
            deep=True,
        )
        reason = {
            "invalid_evidence_id": "Clarify the structured evidence ID field.",
            "unsupported_claim": "Clarify the source-statement requirement.",
        }.get(category) or (
            "Strengthen factual grounding instructions."
            if category == "grounding_failure"
            else (
                "Clarify evidence-based source citations."
                if category == "missing_citation"
                else (
                    "Clarify when the assistant should answer versus refuse."
                    if category == "incorrect_refusal"
                    else "Clarify direct coverage of requested facts."
                )
            )
        )

    elif category == "prompt_defect":
        field = "system_prompt"
        old_value = definition.system_prompt
        try:
            patch = call_json(
                "optimizer_prompt_patch.md",
                {
                    "system_prompt": definition.system_prompt,
                    "failures": _formatted_failures(results),
                },
                PromptPatch,
            )
        except BudgetExceeded:
            raise
        except Exception as error:
            _log_error(out_path, "Prompt patch generation failed", error)
            return None

        addition = patch.addition.strip()
        if (
            not addition
            or addition.casefold() in old_value.casefold()
            or _UNSAFE_PATCH_PATTERN.search(addition)
        ):
            return None
        new_value = f"{old_value.rstrip()}\n\n{addition}" if old_value.strip() else addition
        if requirements is not None and _prompt_conflicts_with_requirements(
            new_value,
            requirements,
        ):
            logger.warning(
                "Rejected optimizer patch because it conflicts with validated requirements"
            )
            return None
        patch_key = f"system_prompt:prompt_defect:{addition.casefold()}"
        if patch_key in applied_patches:
            return None
        candidate = definition.model_copy(
            update={"system_prompt": new_value},
            deep=True,
        )
        reason = patch.reason
    else:
        return None

    if candidate == definition:
        return None

    change = Change(
        iteration=iteration,
        field_changed=field,
        old_value=old_value,
        new_value=new_value,
        reason=reason,
        failures_addressed=affected_ids,
        score_before=score_before,
    )
    return candidate, change, patch_key


def _choose_patch(
    definition: AgentDefinition,
    results: list[JudgedCase],
    iteration: int,
    score_before: float,
    applied_patches: set[str],
    out_path: Path,
    requirements: Requirements | None = None,
) -> tuple[AgentDefinition, Change, str] | None:
    failure_counts = _failure_counts(results)
    categories = sorted(
        failure_counts,
        key=lambda category: (
            -failure_counts[category],
            _FAILURE_ORDER.index(category),
        ),
    )
    for category in categories:
        try:
            patch = _try_patch(
                definition,
                category,
                results,
                iteration,
                score_before,
                applied_patches,
                out_path,
                requirements,
            )
        except BudgetExceeded:
            raise
        except Exception as error:
            _log_error(out_path, f"Could not apply {category} patch", error)
            continue
        if patch is not None:
            return patch
    return None


def _score_pass_rate(results: list[JudgedCase]) -> float:
    scored: dict[str, Any] = score(results)
    return float(scored.get("pass_rate", 0.0))


def _write_iteration(
    out_path: Path,
    iteration: int,
    definition: AgentDefinition,
    results: list[JudgedCase],
    records: list[IterationRecord],
) -> None:
    try:
        results_data = [result.model_dump(mode="json") for result in results]
        definition_data = _definition_json(definition)
        records_data = [record.model_dump(mode="json") for record in records]
    except Exception as error:
        _log_error(out_path, f"Could not serialize iteration {iteration}", error)
        return
    _write_json(out_path, f"iter_{iteration}_results.json", results_data)
    _write_json(
        out_path,
        f"iter_{iteration}_definition.json",
        definition_data,
    )
    _write_json(out_path, "changes_log.json", records_data)


def optimize(
    definition: AgentDefinition,
    cases: list[EvalCase],
    docs_dir: str,
    out_dir: str,
    max_iters: int = 3,
    use_llm_judge: bool = True,
    requirements: Requirements | None = None,
) -> tuple[AgentDefinition, list[IterationRecord]]:
    """Iteratively improve an agent definition based on judged evaluation cases."""
    out_path = Path(out_dir)
    current_definition = definition.model_copy(deep=True)
    baseline_definition = definition.model_copy(deep=True)
    try:
        out_path.mkdir(parents=True, exist_ok=True)
    except Exception as error:
        logger.exception("Could not initialize optimizer output directory")
        return current_definition, []

    if not cases:
        _write_json(
            out_path,
            "evaluation_scores.json",
            {
                "status": "incomplete",
                "optimization_judge_mode": (
                    "llm_grounded" if use_llm_judge else "deterministic"
                ),
                "optimization_evaluation_complete": False,
                "quality_evaluation_complete": False,
                "evaluation_cases_total": 0,
                "evaluation_cases_completed": 0,
                "evaluation_cases_incomplete": 0,
                "early_stopping_reason": "no valid evaluation cases",
            },
        )
        return current_definition, []

    try:
        agent = _build_agent(current_definition, docs_dir)
        baseline_answers = answer_cases(agent, cases)
        budget = current_budget()
        if budget is not None and budget.budget_exhausted:
            budget.record_evaluation(len(cases), 0, complete=False)
            _write_json(
                out_path,
                "evaluation_scores.json",
                {
                    "status": "incomplete",
                    "optimization_judge_mode": (
                        "llm_grounded" if use_llm_judge else "deterministic"
                    ),
                    "optimization_evaluation_complete": False,
                    "quality_evaluation_complete": False,
                    "evaluation_cases_total": len(cases),
                    "evaluation_cases_completed": 0,
                    "evaluation_cases_incomplete": len(cases),
                    "early_stopping_reason": budget.exhaustion_reason,
                },
            )
            return current_definition, []
        baseline_deterministic_results = judge_answers(
            agent,
            cases,
            baseline_answers,
            use_llm=False,
        )
        if len(baseline_deterministic_results) != len(cases):
            raise RuntimeError("Baseline deterministic evaluation was incomplete")
        if budget is not None:
            budget.record_evaluation(
                len(cases),
                len(baseline_deterministic_results),
                complete=True,
            )
        baseline_quality_results: list[JudgedCase] | None = None
        try:
            baseline_quality_results = judge_answers(
                agent,
                cases,
                baseline_answers,
                use_llm=True,
                report_progress=True,
            )
        except BudgetExceeded:
            if budget is None:
                raise
        if budget is not None and budget.budget_exhausted:
            baseline_quality_results = None
            budget.record_evaluation(len(cases), 0, complete=False)
        elif len(baseline_quality_results or []) != len(cases):
            if budget is not None:
                budget.record_evaluation(
                    len(cases),
                    len(baseline_quality_results or []),
                    complete=False,
                )
            baseline_quality_results = None
        elif budget is not None:
            budget.record_evaluation(len(cases), len(cases), complete=True)

        if use_llm_judge and baseline_quality_results is None:
            _write_json(
                out_path,
                "evaluation_scores.json",
                {
                    "status": "incomplete",
                    "optimization_judge_mode": "llm_grounded",
                    "optimization_evaluation_complete": False,
                    "quality_evaluation_complete": False,
                    "baseline_deterministic_score": _score_pass_rate(
                        baseline_deterministic_results
                    ),
                    "baseline_llm_grounded_quality_score": None,
                    "final_llm_grounded_quality_score": None,
                    "evaluation_cases_total": len(cases),
                    "evaluation_cases_completed": 0,
                    "evaluation_cases_incomplete": len(cases),
                    "early_stopping_reason": (
                        budget.exhaustion_reason if budget is not None else None
                    ),
                },
            )
            return current_definition, []
        baseline_optimization_results = (
            baseline_quality_results
            if use_llm_judge
            else baseline_deterministic_results
        )
        baseline_optimization_score = _score_pass_rate(
            baseline_optimization_results
        )
    except BudgetExceeded as error:
        budget = current_budget()
        if budget is not None:
            budget.record_evaluation(len(cases), 0, complete=False)
        _write_json(
            out_path,
            "evaluation_scores.json",
            {
                "status": "incomplete",
                "optimization_judge_mode": (
                    "llm_grounded" if use_llm_judge else "deterministic"
                ),
                "optimization_evaluation_complete": False,
                "quality_evaluation_complete": False,
                "evaluation_cases_total": len(cases),
                "evaluation_cases_completed": 0,
                "evaluation_cases_incomplete": len(cases),
                "early_stopping_reason": str(error),
            },
        )
        return current_definition, []
    except Exception as error:
        _log_error(out_path, "Baseline evaluation failed", error)
        _write_json(
            out_path,
            "evaluation_scores.json",
            {
                "status": "incomplete",
                "optimization_judge_mode": (
                    "llm_grounded" if use_llm_judge else "deterministic"
                ),
                "optimization_evaluation_complete": False,
                "quality_evaluation_complete": False,
                "evaluation_cases_total": len(cases),
                "evaluation_cases_completed": 0,
                "evaluation_cases_incomplete": len(cases),
                "early_stopping_reason": "baseline evaluation failed",
            },
        )
        return current_definition, []

    if baseline_quality_results is not None:
        _write_json(
            out_path,
            "baseline_quality_results.json",
            [
                result.model_dump(mode="json")
                for result in baseline_quality_results
            ],
        )
    current_answers = baseline_answers
    current_agent = agent
    current_deterministic_results = baseline_deterministic_results
    current_quality_results = baseline_quality_results
    current_optimization_results = baseline_optimization_results
    current_score = baseline_optimization_score
    current_failures = _failure_counts(current_optimization_results)
    optimization_mode = (_quality_mode(baseline_quality_results) or "deterministic") if use_llm_judge else "deterministic"
    baseline_deterministic_score = _score_pass_rate(
        baseline_deterministic_results
    )
    baseline_quality_score = _quality_score(baseline_quality_results, "llm_grounded")
    baseline_message = (
        f"[opt] baseline: optimization score={current_score:.3f} "
        f"({optimization_mode}); deterministic score="
        f"{baseline_deterministic_score:.3f}; "
        + (
            f"LLM-grounded quality={baseline_quality_score:.3f}"
            if baseline_quality_score is not None
            else "LLM-grounded quality=unavailable"
        )
    )
    print(baseline_message)
    _append_optimizer_event(
        out_path,
        0,
        "baseline_scores",
        baseline_message,
        {
            "optimization_judge_mode": optimization_mode,
            "optimization_score": current_score,
            "deterministic_score": baseline_deterministic_score,
            "llm_grounded_quality_score": baseline_quality_score,
        },
    )
    records = [
        IterationRecord(
            iteration=0,
            score_before=current_score,
            score_after=current_score,
            total_cases=len(cases),
            change=None,
            reverted=False,
            failures_before=current_failures,
            failures_after=current_failures,
            failed_case_ids_before=_failed_case_ids(current_optimization_results),
            newly_broken_case_ids=[],
            newly_fixed_case_ids=[],
        )
    ]
    _write_iteration(
        out_path,
        0,
        current_definition,
        current_optimization_results,
        records,
    )

    applied_patches: set[str] = set()
    for iteration in range(1, min(max_iters, 3) + 1):
        if current_score >= 0.95 or not current_failures:
            break

        try:
            selected_patch = _choose_patch(
                current_definition,
                current_optimization_results,
                iteration,
                current_score,
                applied_patches,
                out_path,
                requirements,
            )
        except BudgetExceeded:
            break
        except Exception as error:
            _log_error(out_path, f"Patch selection failed at iteration {iteration}", error)
            break
        if selected_patch is None:
            break

        candidate_definition, change, patch_key = selected_patch
        applied_patches.add(patch_key)
        patch_description = f"{change.field_changed} -> {change.new_value}"
        before_message = (
            f"[opt] iteration {iteration}: failures={current_failures} "
            f"applying {patch_description} "
            f"(optimization score mode={optimization_mode})"
        )
        print(before_message)
        _append_optimizer_event(
            out_path,
            iteration,
            "patch_started",
            before_message,
            {
                "failures": current_failures,
                "patch": patch_description,
                "optimization_judge_mode": optimization_mode,
                "optimization_score_before": current_score,
            },
        )
        failed_before = _failed_case_ids(current_optimization_results)
        failures_before = dict(current_failures)
        passed_before = {
            result.case_id
            for result in current_optimization_results
            if result.passed
        }

        evaluation_failed = False
        try:
            candidate_agent = _build_agent(candidate_definition, docs_dir)
            candidate_answers = answer_cases(candidate_agent, cases)
            budget = current_budget()
            if budget is not None and budget.budget_exhausted:
                budget.record_evaluation(len(cases), 0, complete=False)
                break
            candidate_deterministic_results = judge_answers(
                candidate_agent,
                cases,
                candidate_answers,
                use_llm=False,
                report_progress=not use_llm_judge,
            )
            if len(candidate_deterministic_results) != len(cases):
                raise RuntimeError("Candidate deterministic evaluation was incomplete")
            if budget is not None:
                budget.record_evaluation(
                    len(cases),
                    len(candidate_deterministic_results),
                    complete=True,
                )
            if use_llm_judge:
                candidate_quality_results = judge_answers(
                    candidate_agent,
                    cases,
                    candidate_answers,
                    use_llm=True,
                    report_progress=True,
                )
                if budget is not None and budget.budget_exhausted:
                    budget.record_evaluation(len(cases), 0, complete=False)
                    break
                if len(candidate_quality_results) != len(cases):
                    if budget is not None:
                        budget.record_evaluation(
                            len(cases),
                            len(candidate_quality_results),
                            complete=False,
                        )
                    break
                if budget is not None:
                    budget.record_evaluation(
                        len(cases),
                        len(candidate_quality_results),
                        complete=True,
                    )
                candidate_results = candidate_quality_results
            else:
                candidate_quality_results = None
                candidate_results = candidate_deterministic_results
            candidate_score = _score_pass_rate(candidate_results)
        except BudgetExceeded:
            budget = current_budget()
            if budget is not None:
                budget.record_evaluation(len(cases), 0, complete=False)
            break
        except Exception as error:
            _log_error(out_path, f"Candidate evaluation failed at iteration {iteration}", error)
            evaluation_failed = True
            candidate_answers = current_answers
            candidate_deterministic_results = current_deterministic_results
            candidate_quality_results = None
            candidate_results = current_optimization_results
            candidate_score = current_score

        candidate_deterministic_score = _score_pass_rate(
            candidate_deterministic_results
        )
        passed_after = {
            result.case_id for result in candidate_results if result.passed
        }
        broken_ids = [
            result.case_id
            for result in current_optimization_results
            if result.passed and result.case_id not in passed_after
        ]
        fixed_ids = [
            result.case_id
            for result in candidate_results
            if result.passed and result.case_id not in passed_before
        ]
        candidate_failures = _failure_counts(candidate_results)

        if evaluation_failed:
            reverted = True
        elif candidate_score < current_score:
            reverted = True
        elif candidate_score == current_score and len(fixed_ids) <= len(broken_ids):
            reverted = True
        else:
            reverted = False

        change = change.model_copy(update={"score_after": candidate_score})
        record = IterationRecord(
            iteration=iteration,
            score_before=current_score,
            score_after=candidate_score,
            total_cases=len(cases),
            change=change,
            reverted=reverted,
            failures_before=failures_before,
            failures_after=candidate_failures,
            failed_case_ids_before=failed_before,
            newly_broken_case_ids=broken_ids,
            newly_fixed_case_ids=fixed_ids,
        )
        records.append(record)

        _write_iteration(
            out_path,
            iteration,
            candidate_definition,
            candidate_results,
            records,
        )
        candidate_llm_score = _quality_score(candidate_quality_results, "llm_grounded")
        candidate_hybrid_score = _quality_score(candidate_quality_results, "hybrid_policy")
        quality_detail = ""
        if candidate_llm_score is not None:
            quality_detail = f"; candidate LLM-grounded quality={candidate_llm_score:.3f}"
        elif candidate_hybrid_score is not None:
            quality_detail = f"; candidate hybrid-policy quality={candidate_hybrid_score:.3f}"
        after_message = (
            f"[opt] iteration {iteration}: optimization score "
            f"{current_score:.3f} -> {candidate_score:.3f} "
            f"({optimization_mode}); deterministic score="
            f"{candidate_deterministic_score:.3f}{quality_detail}; "
            f"{'reverted' if reverted else 'kept'}"
        )
        print(after_message)
        _append_optimizer_event(
            out_path,
            iteration,
            "patch_finished",
            after_message,
            {
                "optimization_judge_mode": optimization_mode,
                "optimization_score_before": current_score,
                "optimization_score_after": candidate_score,
                "deterministic_score": candidate_deterministic_score,
                "candidate_llm_grounded_quality_score": candidate_llm_score,
                "candidate_hybrid_policy_score": candidate_hybrid_score,
                "candidate_grounding_coverage": _grounding_coverage(candidate_quality_results),
                "status": "reverted" if reverted else "kept",
            },
        )
        if not reverted:
            current_definition = candidate_definition
            current_agent = candidate_agent
            current_answers = candidate_answers
            current_deterministic_results = candidate_deterministic_results
            current_quality_results = candidate_quality_results
            current_optimization_results = candidate_results
            current_score = candidate_score
            current_failures = candidate_failures

    try:
        if current_definition == baseline_definition:
            final_quality_results = baseline_quality_results
        elif current_quality_results is not None:
            final_quality_results = current_quality_results
        else:
            budget = current_budget()
            if budget is not None and budget.budget_exhausted:
                final_quality_results = None
            else:
                try:
                    final_quality_results = judge_answers(
                        current_agent,
                        cases,
                        current_answers,
                        use_llm=True,
                    )
                except BudgetExceeded:
                    final_quality_results = None
                if budget is not None and budget.budget_exhausted:
                    budget.record_evaluation(len(cases), 0, complete=False)
                    final_quality_results = None

        final_quality_score = _quality_score(final_quality_results, "llm_grounded")
        final_mode = _quality_mode(final_quality_results)
        if use_llm_judge and final_mode is not None and final_mode != optimization_mode:
            optimization_mode = "hybrid_policy"
        final_deterministic_score = _score_pass_rate(
            current_deterministic_results
        )
        final_optimization_score = _score_pass_rate(
            current_optimization_results
        )
        if final_quality_results is not None:
            _write_json(
                out_path,
                "final_results.json",
                [
                    result.model_dump(mode="json")
                    for result in final_quality_results
                ],
            )
        budget = current_budget()
        evaluation_scores = {
            "status": "complete",
            "optimization_judge_mode": optimization_mode,
            "optimization_evaluation_complete": True,
            "quality_evaluation_complete": final_quality_results is not None,
            "evaluation_cases_total": len(cases),
            "evaluation_cases_completed": len(current_optimization_results),
            "evaluation_cases_incomplete": 0,
            "quality_evaluation_cases_completed": (
                len(final_quality_results)
                if final_quality_results is not None
                else 0
            ),
            "quality_evaluation_cases_incomplete": (
                0 if final_quality_results is not None else len(cases)
            ),
            "baseline_optimization_score": baseline_optimization_score,
            "final_optimization_score": final_optimization_score,
            "baseline_deterministic_score": baseline_deterministic_score,
            "final_deterministic_score": final_deterministic_score,
            "baseline_llm_grounded_quality_score": baseline_quality_score,
            "final_llm_grounded_quality_score": final_quality_score,
            "baseline_hybrid_policy_score": _quality_score(baseline_quality_results, "hybrid_policy"),
            "final_hybrid_policy_score": _quality_score(final_quality_results, "hybrid_policy"),
            "baseline_quality_mode": _quality_mode(baseline_quality_results),
            "final_quality_mode": final_mode,
            "baseline_grounding_coverage": _grounding_coverage(baseline_quality_results),
            "final_grounding_coverage": _grounding_coverage(final_quality_results),
            "early_stopping_reason": (
                budget.exhaustion_reason
                if budget is not None and budget.budget_exhausted
                else None
            ),
        }
        _write_json(out_path, "evaluation_scores.json", evaluation_scores)
        final_message = (
            f"[opt] final: optimization score={final_optimization_score:.3f} "
            f"({optimization_mode}); deterministic score="
            f"{final_deterministic_score:.3f}; "
            + (
                f"LLM-grounded quality={final_quality_score:.3f}"
                if final_quality_score is not None
                else "LLM-grounded quality=unavailable"
            )
        )
        print(final_message)
        _append_optimizer_event(
            out_path,
            len(records) - 1,
            "final_scores",
            final_message,
            evaluation_scores,
        )
    except BudgetExceeded as error:
        budget = current_budget()
        if budget is not None:
            budget.record_evaluation(len(cases), 0, complete=False)
        _write_json(
            out_path,
            "evaluation_scores.json",
            {
                "status": "incomplete",
                "optimization_judge_mode": optimization_mode,
                "optimization_evaluation_complete": False,
                "quality_evaluation_complete": False,
                "evaluation_cases_total": len(cases),
                "evaluation_cases_completed": 0,
                "evaluation_cases_incomplete": len(cases),
                "early_stopping_reason": str(error),
            },
        )
        _log_error(out_path, "Final quality evaluation stopped by budget", error)
    except Exception as error:
        _log_error(out_path, "Final quality evaluation failed", error)

    return current_definition, records
