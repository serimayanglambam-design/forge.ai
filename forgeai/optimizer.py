"""Critic-optimizer loop for refining generic agent definitions."""

import json
import logging
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from forgeai.judge import judge_all, score
from forgeai.llm import call_json
from forgeai.runner import Agent, load_agent
from forgeai.schemas import (
    AgentDefinition,
    Change,
    EvalCase,
    IterationRecord,
    JudgedCase,
    PromptPatch,
)

logger = logging.getLogger(__name__)

_FAILURE_ORDER = (
    "retrieval_miss",
    "hallucination",
    "wrong_refusal",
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


def _failure_counts(results: list[JudgedCase]) -> dict[str, int]:
    counts = Counter(
        result.failure_category
        for result in results
        if not result.passed and result.failure_category is not None
    )
    return {
        category: counts[category]
        for category in _FAILURE_ORDER
        if counts[category]
    }


def _failed_case_ids(results: list[JudgedCase]) -> list[str]:
    return [result.case_id for result in results if not result.passed]


def _formatted_failures(results: list[JudgedCase]) -> str:
    failed = [result for result in results if not result.passed][:5]
    return "\n\n".join(
        "\n".join(
            (
                f"Question: {result.question}",
                f"Answer: {result.answer}",
                f"Missing key facts: {', '.join(result.facts_missing)}",
                f"Judge note: {result.notes}",
            )
        )
        for result in failed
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
) -> tuple[AgentDefinition, Change, str] | None:
    affected_ids = [
        result.case_id
        for result in results
        if not result.passed and result.failure_category == category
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

    elif category in {"hallucination", "wrong_refusal"}:
        field = "system_prompt"
        old_value = definition.system_prompt
        rule = _GROUNDING_RULE if category == "hallucination" else _REFUSAL_RULE
        new_value = _append_prompt_rule(old_value, rule)
        if new_value == old_value.rstrip():
            return None
        patch_key = f"system_prompt:{category}"
        if patch_key in applied_patches:
            return None
        candidate = definition.model_copy(
            update={"system_prompt": new_value},
            deep=True,
        )
        reason = (
            "Strengthen factual grounding instructions."
            if category == "hallucination"
            else "Clarify when the assistant should answer versus refuse."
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
        except Exception as error:
            _log_error(out_path, "Prompt patch generation failed", error)
            return None

        addition = patch.addition.strip()
        if not addition or addition.casefold() in old_value.casefold():
            return None
        new_value = f"{old_value.rstrip()}\n\n{addition}" if old_value.strip() else addition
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
            )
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
) -> tuple[AgentDefinition, list[IterationRecord]]:
    """Iteratively improve an agent definition based on judged evaluation cases."""
    out_path = Path(out_dir)
    current_definition = definition.model_copy(deep=True)
    try:
        out_path.mkdir(parents=True, exist_ok=True)
    except Exception as error:
        logger.exception("Could not initialize optimizer output directory")
        return current_definition, []

    try:
        agent = _build_agent(current_definition, docs_dir)
        baseline_results = judge_all(agent, cases, use_llm=use_llm_judge)
        baseline_score = _score_pass_rate(baseline_results)
    except Exception as error:
        _log_error(out_path, "Baseline evaluation failed", error)
        return current_definition, []

    current_results = baseline_results
    current_score = baseline_score
    current_failures = _failure_counts(current_results)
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
            failed_case_ids_before=_failed_case_ids(current_results),
            newly_broken_case_ids=[],
            newly_fixed_case_ids=[],
        )
    ]
    _write_iteration(
        out_path,
        0,
        current_definition,
        current_results,
        records,
    )

    applied_patches: set[str] = set()
    for iteration in range(1, max_iters + 1):
        if current_score >= 0.95 or not current_failures:
            break

        try:
            selected_patch = _choose_patch(
                current_definition,
                current_results,
                iteration,
                current_score,
                applied_patches,
                out_path,
            )
        except Exception as error:
            _log_error(out_path, f"Patch selection failed at iteration {iteration}", error)
            break
        if selected_patch is None:
            break

        candidate_definition, change, patch_key = selected_patch
        applied_patches.add(patch_key)
        failed_before = _failed_case_ids(current_results)
        failures_before = dict(current_failures)
        passed_before = {
            result.case_id for result in current_results if result.passed
        }

        evaluation_failed = False
        try:
            candidate_agent = _build_agent(candidate_definition, docs_dir)
            candidate_results = judge_all(
                candidate_agent,
                cases,
                use_llm=use_llm_judge,
            )
            candidate_score = _score_pass_rate(candidate_results)
        except Exception as error:
            _log_error(out_path, f"Candidate evaluation failed at iteration {iteration}", error)
            evaluation_failed = True
            candidate_results = current_results
            candidate_score = current_score

        passed_after = {
            result.case_id for result in candidate_results if result.passed
        }
        broken_ids = [
            result.case_id
            for result in current_results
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
        if not reverted:
            current_definition = candidate_definition
            current_results = candidate_results
            current_score = candidate_score
            current_failures = candidate_failures

    return current_definition, records
