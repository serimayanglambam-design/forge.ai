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


def _failure_counts(results: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for result in results:
        if not result.get("passed"):
            category = result.get("failure_category") or "uncategorized"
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


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No optimizer iteration records are available._"

    lines = [
        "| Iteration | Passed/total | Pass rate | Change applied | Kept/reverted |",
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
    scorecard_rows, final_results = _iteration_scorecard(
        out_path,
        records,
        len(kept_cases),
    )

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

    final_failures = [
        result
        for result in final_results
        if not result.get("passed")
    ]
    final_failure_counts = _failure_counts(final_results)
    if final_results:
        final_pass_rate = (
            sum(bool(result.get("passed")) for result in final_results)
            / len(final_results)
        )
    elif scorecard_rows:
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
    scorecard_data = {
        "generated": generated,
        "kept": kept,
        "target_met": target_met_value,
        "pass_rate": final_pass_rate if final_results or scorecard_rows else None,
        "failure_counts": final_failure_counts,
        "iterations": scorecard_rows,
        "still_failing_cases": [
            {
                "case_id": result.get("case_id"),
                "question": result.get("question"),
                "failure_category": result.get("failure_category"),
                "notes": result.get("notes"),
            }
            for result in final_failures
        ],
    }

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
            f"- Minimum target met: {target_met}",
            "",
            "## Per-iteration scorecard",
            _markdown_table(scorecard_rows),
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
                f"Observed pass rate: {final_pass_rate:.1%} across "
                f"{len(final_results)} judged cases."
                if final_results
                else "No judged cases are available, so effectiveness cannot be assessed."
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
