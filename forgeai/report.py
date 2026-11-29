"""Build a human-readable report and machine-readable scorecard for a run."""

import json
from collections import Counter
from pathlib import Path
from typing import Any


def _read_json(path: Path, default: Any) -> Any:
    try:
        with path.open("r", encoding="utf-8") as input_file:
            return json.load(input_file)
    except (OSError, json.JSONDecodeError):
        return default


def _read_events(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    events: list[dict[str, Any]] = []
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list_of_mappings(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [entry for entry in value if isinstance(entry, dict)]


def _bullet_list(values: object, empty_text: str = "None recorded.") -> str:
    if not isinstance(values, list) or not values:
        return f"- {empty_text}"
    return "\n".join(f"- {str(value)}" for value in values)


def _score_text(value: object) -> str:
    if value is None:
        return "unavailable"
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return str(value)


def _failure_counts(results: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for result in results:
        if not result.get("passed"):
            category = next(iter(result.get("failure_reasons") or []), None) or result.get("failure_category") or "uncategorized"
            counts[str(category)] += 1
    return dict(counts)


def _iteration_scorecard(
    out_path: Path,
    records: list[dict[str, Any]],
    eval_case_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scorecard: list[dict[str, Any]] = []
    final_results: list[dict[str, Any]] = []
    final_iteration = 0

    for record in records:
        try:
            iteration = int(record.get("iteration", 0))
        except (TypeError, ValueError):
            iteration = 0
        results = _list_of_mappings(
            _read_json(out_path / f"iter_{iteration}_results.json", [])
        )
        try:
            total = int(record.get("total_cases", 0)) or len(results) or eval_case_count
        except (TypeError, ValueError):
            total = len(results) or eval_case_count

        if results:
            passed = sum(bool(result.get("passed")) for result in results)
            pass_rate = passed / len(results)
            total = len(results)
        else:
            try:
                pass_rate = float(record.get("score_after", 0.0))
            except (TypeError, ValueError):
                pass_rate = 0.0
            passed = round(pass_rate * total)

        change = _mapping(record.get("change"))
        if change:
            change_text = (
                f"{change.get('field_changed', 'field')}: "
                f"{change.get('old_value', '')} -> {change.get('new_value', '')}"
            )
        else:
            change_text = "Baseline"
        reverted = bool(record.get("reverted", False))
        kept_status = "Baseline" if iteration == 0 else (
            "Reverted" if reverted else "Kept"
        )
        scorecard.append(
            {
                "iteration": iteration,
                "passed": passed,
                "total": total,
                "pass_rate": pass_rate,
                "change_applied": change_text,
                "reverted": reverted,
                "kept_status": kept_status,
                "failures_before": _mapping(record.get("failures_before")),
                "failures_after": _mapping(record.get("failures_after")),
            }
        )
        if iteration == 0 or not reverted:
            if iteration >= final_iteration:
                final_iteration = iteration
                final_results = results

    if not scorecard:
        final_results = _list_of_mappings(
            _read_json(out_path / "iter_0_results.json", [])
        )
    return scorecard, final_results


def _markdown_table(rows: list[dict[str, Any]], score_mode: str) -> str:
    if not rows:
        return "_No optimizer iteration records are available._"

    score_label = {
        "deterministic": "Optimization score (deterministic)",
        "llm_grounded": "Optimization score (LLM-grounded)",
        "hybrid_policy": "Optimization score (hybrid policy)",
    }.get(score_mode, "Optimization score")
    lines = [
        f"| Iteration | Passed/total | {score_label} | Change applied | Kept/reverted |",
        "| ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['iteration']} | {row['passed']}/{row['total']} | "
            f"{row['pass_rate']:.1%} | {row['change_applied']} | "
            f"{row['kept_status']} |"
        )
    return "\n".join(lines)


def _failure_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No failure-count records are available._"

    lines = [
        "| Iteration | Failures before | Failures after |",
        "| ---: | --- | --- |",
    ]
    for row in rows:
        before = _mapping(row["failures_before"])
        after = _mapping(row["failures_after"])
        before_text = ", ".join(f"{key}: {value}" for key, value in before.items()) or "None"
        after_text = ", ".join(f"{key}: {value}" for key, value in after.items()) or "None"
        lines.append(
            f"| {row['iteration']} | {before_text} | {after_text} |"
        )
    return "\n".join(lines)


def write_report(out_dir: str | Path) -> dict[str, Any]:
    """Read run artifacts and write report.md plus scorecard.json."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    try:
        brief = (out_path / "brief.txt").read_text(encoding="utf-8")
    except OSError:
        brief = "(Brief artifact is unavailable.)"

    initial_requirements = _mapping(
        _read_json(out_path / "requirements_initial.json", {})
    )
    requirements = _mapping(_read_json(out_path / "requirements.json", {}))
    agent = _mapping(_read_json(out_path / "agent.json", {}))
    eval_report = _mapping(_read_json(out_path / "eval_qa_report.json", {}))
    raw_cases = _list_of_mappings(_read_json(out_path / "evals_raw.json", []))
    kept_cases = _list_of_mappings(_read_json(out_path / "evals.json", []))
    records = _list_of_mappings(_read_json(out_path / "changes_log.json", []))
    scorecard_rows, optimization_final_results = _iteration_scorecard(
        out_path,
        records,
        len(kept_cases),
    )
    evaluation_scores = _mapping(
        _read_json(out_path / "evaluation_scores.json", {})
    )
    resource_usage = _mapping(_read_json(out_path / "resource_usage.json", {}))
    run_status_data = _mapping(_read_json(out_path / "run_status.json", {}))
    checkpoint_data = _mapping(run_status_data.get("human_checkpoint"))
    if not checkpoint_data:
        checkpoint_data = next(
            (
                event
                for event in reversed(_read_events(out_path / "events.jsonl"))
                if event.get("stage") == "human_checkpoint"
            ),
            {},
        )
    run_status = str(
        run_status_data.get(
            "status",
            "incomplete"
            if evaluation_scores.get("status") in {"incomplete", "not_started"}
            else "completed",
        )
    )
    incomplete_run = run_status == "incomplete"
    stopped_by_human = run_status == "stopped_by_human"
    evaluation_not_started = (
        incomplete_run or stopped_by_human or evaluation_scores.get("status") == "not_started"
    )
    optimization_complete = evaluation_scores.get(
        "optimization_evaluation_complete"
    )
    quality_complete = evaluation_scores.get("quality_evaluation_complete")
    final_quality_results = _list_of_mappings(
        _read_json(out_path / "final_results.json", [])
    )

    if evaluation_not_started or optimization_complete is False:
        scorecard_rows = []
    generated = eval_report.get("generated", len(raw_cases))
    kept = eval_report.get("kept", len(kept_cases))
    target_met_value = eval_report.get("target_met")
    target_met = (
        "unknown"
        if target_met_value is None
        else ("yes" if target_met_value else "no")
    )
    drop_reasons = _mapping(eval_report.get("dropped_by_reason"))

    attached_tools = agent.get("tools", [])
    if not isinstance(attached_tools, list):
        attached_tools = []
    justifications = _mapping(agent.get("tool_justification"))
    attached_tool_lines = [
        f"- {tool}: {justifications.get(str(tool), 'No justification recorded.')}"
        for tool in attached_tools
    ]
    rejected_tool_lines = [
        f"- {str(key).removeprefix('dropped:')}: {value}"
        for key, value in justifications.items()
        if str(key).startswith("dropped:")
    ]

    has_final_quality_results = (
        (out_path / "final_results.json").is_file()
        and quality_complete is not False
        and not evaluation_not_started
    )
    if evaluation_not_started or optimization_complete is False:
        final_results = []
    elif has_final_quality_results:
        final_results = final_quality_results
    else:
        final_results = optimization_final_results
    final_failures = [result for result in final_results if not result.get("passed")]
    final_failure_counts = _failure_counts(final_results)
    if final_results:
        final_pass_rate = (
            sum(bool(result.get("passed")) for result in final_results)
            / len(final_results)
        )
    elif scorecard_rows and not has_final_quality_results:
        final_pass_rate = float(scorecard_rows[-1]["pass_rate"])
    else:
        final_pass_rate = 0.0

    if not final_results:
        failure_section = "- No judged results are available."
    elif not final_failures:
        failure_section = "- No failing cases remain in the latest retained results."
    else:
        failure_lines: list[str] = []
        for result in final_failures:
            failure_lines.append(
                f"- **{result.get('case_id', 'unknown')}** — "
                f"Question: {result.get('question', '')}  \n"
                f"  Failure category: {result.get('failure_category') or 'uncategorized'}  \n"
                f"  Judge note: {result.get('notes', 'No judge note recorded.')}"
            )
        failure_section = "\n".join(failure_lines)

    requirements_lines = [
        f"- Scope: {requirements.get('scope', initial_requirements.get('scope', 'Not recorded.'))}",
        f"- Audience: {requirements.get('audience', initial_requirements.get('audience', 'Not recorded.'))}",
        f"- Tone: {requirements.get('tone', initial_requirements.get('tone', 'Not recorded.'))}",
        "- Must answer:",
        _bullet_list(requirements.get("must_answer_topics", [])),
        "- Must refuse:",
        _bullet_list(requirements.get("must_refuse_topics", [])),
    ]
    unsupported = requirements.get("unsupported_topics", [])
    if not isinstance(unsupported, list):
        unsupported = []
    groundability_notes = requirements.get("groundability_notes", "")
    drop_text = (
        ", ".join(f"{reason}: {count}" for reason, count in drop_reasons.items())
        or "None recorded."
    )
    evaluation_summary = _mapping(resource_usage.get("evaluation"))
    scorecard_data = {
        "status": run_status,
        "generated": generated,
        "kept": kept,
        "target_met": target_met_value,
        "suite_ready": target_met_value,
        "infeasible_categories": _mapping(eval_report.get("infeasible_categories")),
        "evaluation_execution_status": evaluation_scores.get(
            "status", "not_started" if evaluation_not_started else "unknown"
        ),
        "pass_rate": (
            final_pass_rate
            if not evaluation_not_started
            and (has_final_quality_results or final_results or scorecard_rows)
            else None
        ),
        "pass_rate_type": (
            ({"llm_grounded": "llm_grounded_quality"}.get(
                evaluation_scores.get("final_quality_mode"),
                evaluation_scores.get("final_quality_mode") or "llm_grounded_quality",
            ))
            if has_final_quality_results
            else (
                str(evaluation_scores.get("optimization_judge_mode"))
                if final_results or scorecard_rows
                else None
            )
        ),
        "failure_counts": final_failure_counts,
        "iterations": scorecard_rows,
        "evaluation_scores": evaluation_scores or None,
        "resource_usage": resource_usage or None,
        "evaluation_counts": {
            "suite_cases": evaluation_summary.get("suite_cases"),
            "completed_evaluations": evaluation_summary.get(
                "completed_evaluations", 0
            ),
            "incomplete_evaluations": evaluation_summary.get(
                "incomplete_evaluations", 0
            ),
            "completed_case_evaluations": evaluation_summary.get(
                "completed_case_evaluations", 0
            ),
            "incomplete_case_evaluations": evaluation_summary.get(
                "incomplete_case_evaluations", 0
            ),
            "optimization_cases_total": evaluation_scores.get(
                "evaluation_cases_total"
            ),
            "optimization_cases_completed": evaluation_scores.get(
                "evaluation_cases_completed"
            ),
            "optimization_cases_incomplete": evaluation_scores.get(
                "evaluation_cases_incomplete"
            ),
        },
        "human_checkpoint": checkpoint_data or None,
        "still_failing_cases": [
            {
                "case_id": result.get("case_id"),
                "question": result.get("question"),
                "failure_category": result.get("failure_category"),
                "failure_reasons": result.get("failure_reasons", []),
                "notes": result.get("notes"),
            }
            for result in final_failures
        ],
    }

    if evaluation_scores:
        score_mode = str(
            evaluation_scores.get("optimization_judge_mode", "unknown")
        )
        evaluation_lines = [
            f"- Optimization judging mode: {score_mode}",
            "- Baseline deterministic score: "
            f"{_score_text(evaluation_scores.get('baseline_deterministic_score', 'Not recorded'))}",
            "- Final deterministic score: "
            f"{_score_text(evaluation_scores.get('final_deterministic_score', 'Not recorded'))}",
            "- Baseline LLM-grounded quality score: "
            f"{_score_text(evaluation_scores.get('baseline_llm_grounded_quality_score', 'Not recorded'))}",
            "- Final LLM-grounded quality score: "
            f"{_score_text(evaluation_scores.get('final_llm_grounded_quality_score', 'Not recorded'))}",
            "- Optimization evaluation complete: "
            f"{evaluation_scores.get('optimization_evaluation_complete', 'unknown')}",
            "- Quality-policy evaluation complete: "
            f"{evaluation_scores.get('quality_evaluation_complete', 'unknown')}",
        ]
        for phase in ("baseline", "final"):
            coverage = evaluation_scores.get(f"{phase}_grounding_coverage")
            if isinstance(coverage, dict):
                evaluation_lines.append(
                    f"- {phase.title()} grounding coverage: "
                    + ", ".join(f"{mode.replace('_', ' ')} {count}" for mode, count in coverage.items())
                )
                if evaluation_scores.get(f"{phase}_quality_mode") == "hybrid_policy":
                    evaluation_lines.append(
                        f"- {phase.title()} hybrid-policy score: "
                        f"{_score_text(evaluation_scores.get(f'{phase}_hybrid_policy_score'))}"
                    )
    else:
        score_mode = "llm_grounded"
        evaluation_lines = [
            "- Separate deterministic and LLM-grounded scores are unavailable "
            "for this legacy run."
        ]

    if resource_usage:
        limits = _mapping(resource_usage.get("limits"))
        evaluation = _mapping(resource_usage.get("evaluation"))
        resource_lines = [
            f"- Total LLM requests: {resource_usage.get('total_requests', 0)} "
            f"(successful {resource_usage.get('successful_requests', 0)}, "
            f"failed {resource_usage.get('failed_requests', 0)})",
            f"- Retries: {resource_usage.get('retry_count', 0)}",
            "- Tokens: "
            f"{resource_usage.get('actual_tokens', 0)} measured, "
            f"{resource_usage.get('estimated_tokens', 0)} estimated; "
            f"accounting={resource_usage.get('token_usage_accounting', 'unavailable')}",
            f"- Runtime: {resource_usage.get('elapsed_seconds', 0)} seconds",
            f"- Limits: requests={limits.get('max_llm_calls')}, "
            f"runtime_seconds={limits.get('max_runtime_seconds')}, "
            f"tokens={limits.get('max_tokens')}, "
            f"request_timeout_seconds={limits.get('request_timeout_seconds')}",
            f"- Budget exhausted: "
            f"{'yes' if resource_usage.get('budget_exhausted') else 'no'}"
            + (
                f" ({resource_usage.get('exhaustion_reason')})"
                if resource_usage.get("exhaustion_reason")
                else ""
            ),
            "- Evaluation cases: "
            f"{evaluation.get('completed_case_evaluations', 0)} completed, "
            f"{evaluation.get('incomplete_case_evaluations', 0)} incomplete "
            "case-evaluations.",
        ]
    else:
        resource_lines = ["- Resource budget metrics are unavailable for this run."]

    if checkpoint_data:
        checkpoint_lines = [
            f"- Decision: {checkpoint_data.get('decision', checkpoint_data.get('status', 'unknown'))}",
            f"- Timestamp: {checkpoint_data.get('decision_timestamp', checkpoint_data.get('timestamp', 'Not recorded.'))}",
            f"- Waiting time: {checkpoint_data.get('waiting_seconds', checkpoint_data.get('seconds', 0))} seconds",
            "- Runtime budget behavior: "
            f"{checkpoint_data.get('runtime_budget_behavior', 'Not recorded.')}",
        ]
        rejection_reason = checkpoint_data.get("rejection_reason")
        if rejection_reason:
            checkpoint_lines.append(f"- Rejection reason: {rejection_reason}")
        if stopped_by_human:
            checkpoint_lines.append(
                "- Evaluation and optimization were not started; generated artifacts were preserved."
            )
    else:
        checkpoint_lines = ["- Not requested."]

    report_text = "\n".join(
        (
            "# Document Assistant Factory Report",
            "",
            "## Brief",
            brief.strip() or "(No brief recorded.)",
            "",
            "## Requirements summary",
            *requirements_lines,
            "",
            "## Groundability findings",
            f"- Unsupported topics: {', '.join(str(topic) for topic in unsupported) if unsupported else 'None recorded.'}",
            f"- Notes: {groundability_notes or 'No additional notes recorded.'}",
            "",
            "## Tools",
            "### Attached with justification",
            "\n".join(attached_tool_lines) or "- No tools attached.",
            "",
            "### Rejected by deterministic guards",
            "\n".join(rejected_tool_lines) or "- No rejected tools recorded.",
            "",
            "## Evaluation set summary",
            f"- Generated: {generated}",
            f"- Kept: {kept}",
            f"- Drop reasons: {drop_text}",
            f"- Suite ready: {target_met}",
            *(f"- Infeasible category {name}: {reason}" for name, reason in
              _mapping(eval_report.get("infeasible_categories")).items()),
            "",
            "## Evaluation scores",
            *evaluation_lines,
            "",
            "## Resource usage",
            f"- Run status: {run_status}",
            *resource_lines,
            "",
            "## Human approval checkpoint",
            *checkpoint_lines,
            "",
            "## Per-iteration scorecard",
            _markdown_table(scorecard_rows, score_mode),
            "",
            "## Failures by category before and after",
            _failure_table(scorecard_rows),
            "",
            "## What still fails and why",
            failure_section,
            "",
            "## Known limitations",
            "- Small local models may miss nuance or produce inconsistent answers.",
            "- CPU-only execution can limit throughput and increase runtime.",
            "- The judge shares the configured model with the agent, so its verdicts are not independent.",
            f"- The evaluation set contains {kept} kept cases; rates from a small set can be unstable.",
            "",
            "## Honest summary",
            (
                f"Run status: {run_status}. Observed pass rate: {final_pass_rate:.1%} across "
                f"{len(final_results)} judged cases."
                if final_results and not evaluation_not_started
                else (
                    (
                        "The run was stopped by human decision before baseline "
                        "evaluation and optimization. Generated artifacts were "
                        "preserved; no pass rate is reported."
                    )
                    if stopped_by_human
                    else "The run is incomplete; no pass rate is reported."
                    if incomplete_run
                    else "No judged cases are available, so effectiveness cannot be assessed."
                )
            )
            + (
                " Any 100% result should be treated with suspicion, especially "
                "for a small or generated evaluation set."
                if final_results and final_pass_rate >= 1.0
                else " Remaining failures and evaluation limitations should inform any deployment decision."
            ),
        )
    )
    (out_path / "report.md").write_text(report_text, encoding="utf-8")
    with (out_path / "scorecard.json").open("w", encoding="utf-8") as output_file:
        json.dump(scorecard_data, output_file, ensure_ascii=False, indent=2)
    return scorecard_data
