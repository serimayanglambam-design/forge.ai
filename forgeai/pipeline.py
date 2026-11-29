"""End-to-end orchestration for building and evaluating a document assistant."""

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

from forgeai import evalgen, evalqa, generator, groundability, intake, loader, optimizer
from forgeai import config
from forgeai.llm import (
    BudgetExceeded,
    ResourceBudget,
    current_budget,
    resource_budget_scope,
)
from forgeai.report import write_report
from forgeai.loader import Chunk, Doc
from forgeai.schemas import (
    AgentDefinition,
    EvalCase,
    EvalQAReport,
    IterationRecord,
    OutputContract,
    Requirements,
    RetrievalConfig,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _fallback_requirements(brief: str) -> Requirements:
    scope = " ".join(brief.split()) or "Answer questions using the supplied documents."
    return Requirements(
        scope=scope,
        audience="General users",
        tone="Clear and professional",
        must_answer_topics=[scope],
        must_refuse_topics=[
            "Requests outside the stated scope or unsupported by the supplied documents."
        ],
    )


def _fallback_agent(
    requirements: Requirements,
    docs: list[Doc],
    name: str,
) -> AgentDefinition:
    has_csv = any(doc.kind == "csv" for doc in docs)
    return AgentDefinition(
        name=name,
        system_prompt=(
            f"Answer questions within this scope: {requirements.scope}\n"
            "Use only facts stated in the supplied passages. Decline requests "
            "outside the stated scope or unsupported by the documents."
        ),
        retrieval=RetrievalConfig(
            method="hybrid",
            chunk_size=600 if has_csv else 700,
            chunk_overlap=100,
            top_k=5 if len(docs) <= 2 else 6,
        ),
        tools=[],
        tool_justification={},
        output_contract=OutputContract(),
    )


def _agent_name(scope: str, out_dir: Path) -> str:
    for source in (scope, out_dir.name):
        words = re.findall(r"[a-z0-9]+", source.casefold())
        if words:
            return "_".join(words[:8])
    return "assistant"


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(value, output_file, ensure_ascii=False, indent=2)


def _event(
    out_path: Path,
    stage: str,
    status: str,
    seconds: float,
    error: str | None = None,
    details: dict[str, object] | None = None,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "stage": stage,
        "status": status,
        "seconds": seconds,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if error is not None:
        entry["error"] = error
    if details:
        entry.update(details)
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        with (out_path / "events.jsonl").open("a", encoding="utf-8") as event_file:
            event_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        logger.exception("Could not append pipeline event for %s", stage)
    return entry


def _uncertain_topics(requirements: Requirements) -> list[str]:
    topics: list[str] = []
    for line in requirements.groundability_notes.splitlines():
        match = re.match(
            r"\s*Uncertain groundability:\s*(.+?)\.\s+UNCERTAIN:",
            line,
            flags=re.IGNORECASE,
        )
        if match and match.group(1).strip() not in topics:
            topics.append(match.group(1).strip())
    return topics


def _human_checkpoint_summary(
    brief: str,
    requirements: Requirements,
    agent: AgentDefinition,
    eval_cases: list[EvalCase],
    qa_report: EvalQAReport,
    out_path: Path,
    budget: ResourceBudget | None,
) -> str:
    category_counts: dict[str, int] = {}
    for case in eval_cases:
        category_counts[case.category] = category_counts.get(case.category, 0) + 1

    warnings: list[str] = []
    if qa_report.target_met is False:
        warnings.append(
            f"Minimum target not met ({qa_report.kept}/{qa_report.generated} kept)."
        )
    warnings.extend(
        f"{reason}: {count} case(s) dropped"
        for reason, count in sorted(qa_report.dropped_by_reason.items())
        if count
    )
    if qa_report.dropped and not qa_report.dropped_by_reason:
        warnings.append(f"{len(qa_report.dropped)} case(s) were dropped.")

    limits = budget.snapshot().get("limits", {}) if budget is not None else {}
    if not isinstance(limits, dict):
        limits = {}
    tools = ", ".join(agent.tools) if agent.tools else "None"
    categories = ", ".join(
        f"{category}: {count}"
        for category, count in sorted(category_counts.items())
    ) or "None"
    unsupported = "\n".join(
        f"  - {topic}" for topic in requirements.unsupported_topics
    ) or "  - None recorded."
    must_answer = "\n".join(
        f"  - {topic}" for topic in requirements.must_answer_topics
    ) or "  - None recorded."
    must_refuse = "\n".join(
        f"  - {topic}" for topic in requirements.must_refuse_topics
    ) or "  - None recorded."
    uncertain = "\n".join(
        f"  - {topic}" for topic in _uncertain_topics(requirements)
    ) or "  - None specifically recorded."
    warnings_text = "\n".join(f"  - {warning}" for warning in warnings) or (
        "  - None recorded."
    )
    return "\n".join(
        (
            "Human approval checkpoint",
            f"User brief:\n{brief.strip() or 'None recorded.'}",
            f"Must-answer topics:\n{must_answer}",
            f"Must-refuse topics:\n{must_refuse}",
            f"Unsupported topics:\n{unsupported}",
            f"Uncertain topics:\n{uncertain}",
            "Groundability warnings:\n"
            f"{requirements.groundability_notes or 'None recorded.'}",
            f"Selected tools: {tools}",
            f"Agent definition: {out_path / 'agent_v1.json'}",
            f"Evaluation cases: {len(eval_cases)}; categories: {categories}",
            f"Evaluation QA warnings:\n{warnings_text}",
            "Configured resource budgets: "
            f"LLM calls={limits.get('max_llm_calls')}, "
            f"runtime seconds={limits.get('max_runtime_seconds')}, "
            f"tokens={limits.get('max_tokens')}, "
            f"request timeout seconds={limits.get('request_timeout_seconds')}",
            "Checkpoint waiting time counts against the configured runtime budget.",
        )
    )


def _request_human_approval(summary: str) -> tuple[bool, str | None]:
    print(summary)
    for attempt in range(3):
        try:
            response = input("Continue to baseline evaluation and optimization? [y/N]: ")
        except EOFError:
            return False, "EOF while awaiting approval."
        except KeyboardInterrupt:
            return False, "Interrupted while awaiting approval."

        normalized = response.strip().casefold()
        if normalized in {"y", "yes"}:
            return True, None
        if normalized in {"", "n", "no"}:
            try:
                reason = input("Optional rejection reason (press Enter to skip): ")
            except EOFError:
                return False, "EOF while collecting rejection reason."
            except KeyboardInterrupt:
                return False, "Interrupted while collecting rejection reason."
            return False, reason.strip() or None
        print("Please answer yes or no; no approval has been recorded.")

    return False, "No valid approval response after three attempts."


def _latest_human_checkpoint(out_path: Path) -> dict[str, object] | None:
    try:
        lines = (out_path / "events.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("stage") == "human_checkpoint":
            return event
    return None


def _run_stage(
    out_path: Path,
    stage: str,
    operation: Callable[[], T],
    fallback: T,
    stage_events: list[dict[str, object]],
) -> T:
    started = time.perf_counter()
    error_message: str | None = None
    try:
        result = operation()
        status = "done"
    except BudgetExceeded as error:
        error_message = " ".join(str(error).split()) or repr(error)
        result = fallback
        status = "budget_exhausted"
    except Exception as error:
        logger.exception("Pipeline stage failed: %s", stage)
        error_message = " ".join(str(error).split()) or repr(error)
        result = fallback
        status = "error"

    elapsed = time.perf_counter() - started
    printed_status = "done" if status == "done" else "failed"
    print(f"[stage] {stage} ... {printed_status} in {elapsed:.2f}s")
    stage_events.append(
        _event(out_path, stage, status, elapsed, error_message)
    )
    return result


def _raise_if_budget_exhausted(stage: str, out_path: Path) -> None:
    budget = current_budget()
    if budget is None:
        return
    try:
        budget.check_runtime()
    except BudgetExceeded:
        pass
    if not budget.budget_exhausted:
        return
    reason = budget.exhaustion_reason or "resource budget exhausted"
    _event(out_path, stage, "budget_exhausted", 0.0, reason)
    raise BudgetExceeded(reason)


def _write_minimal_report(
    out_path: Path,
    brief: str,
    error: Exception,
) -> None:
    out_path.mkdir(parents=True, exist_ok=True)
    resource_usage = {}
    try:
        with (out_path / "resource_usage.json").open(
            "r", encoding="utf-8"
        ) as resource_file:
            loaded_usage = json.load(resource_file)
        if isinstance(loaded_usage, dict):
            resource_usage = loaded_usage
    except (OSError, json.JSONDecodeError):
        pass
    evaluation_summary = resource_usage.get("evaluation", {})
    if not isinstance(evaluation_summary, dict):
        evaluation_summary = {}
    limits = resource_usage.get("limits", {})
    if not isinstance(limits, dict):
        limits = {}
    (out_path / "report.md").write_text(
        "\n".join(
            (
                "# Document Assistant Factory Report",
                "",
                "## Brief",
                brief or "(not provided)",
                "",
                "## Honest summary",
                "The run could not complete its report stage; results are incomplete.",
                f"Report error: {' '.join(str(error).split())}",
                "",
                "## Resource usage",
                f"Total LLM requests: {resource_usage.get('total_requests', 0)}",
                f"Successful/failed requests: "
                f"{resource_usage.get('successful_requests', 0)}/"
                f"{resource_usage.get('failed_requests', 0)}",
                f"Retries: {resource_usage.get('retry_count', 0)}",
                f"Measured/estimated tokens: "
                f"{resource_usage.get('actual_tokens', 0)}/"
                f"{resource_usage.get('estimated_tokens', 0)}",
                f"Runtime seconds: {resource_usage.get('elapsed_seconds', 0)}",
                f"Configured limits: requests={limits.get('max_llm_calls')}, "
                f"runtime_seconds={limits.get('max_runtime_seconds')}, "
                f"tokens={limits.get('max_tokens')}, "
                f"request_timeout_seconds={limits.get('request_timeout_seconds')}",
                f"Budget exhausted: {resource_usage.get('budget_exhausted', False)}",
                f"Early stopping reason: "
                f"{resource_usage.get('exhaustion_reason') or 'None'}",
                "Completed/incomplete case evaluations: "
                f"{evaluation_summary.get('completed_case_evaluations', 0)}/"
                f"{evaluation_summary.get('incomplete_case_evaluations', 0)}",
                "",
                "## Known limitations",
                "Small models, CPU-only execution, shared agent/judge model, and "
                "limited evaluation set size can affect results.",
            )
        ),
        encoding="utf-8",
    )
    _write_json(
        out_path / "scorecard.json",
        {
            "status": "incomplete",
            "report_error": " ".join(str(error).split()),
            "pass_rate": None,
            "iterations": [],
            "still_failing_cases": [],
            "resource_usage": resource_usage or None,
            "evaluation_counts": evaluation_summary,
        },
    )


def _run_factory(
    brief: str,
    docs_dir: str,
    out_dir: str,
    interactive: bool = False,
    answers: list[str] | None = None,
    min_cases: int = 20,
    max_iters: int = 3,
    judge_llm: bool = True,
    human_checkpoint: bool = False,
) -> dict[str, Any]:
    """Run all factory stages, recording failures and always attempting a report."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "brief.txt").write_text(brief, encoding="utf-8")
    stages: list[dict[str, object]] = []

    def load_documents_and_chunks() -> tuple[list[Doc], list[Chunk]]:
        documents = loader.load_folder(docs_dir)
        document_chunks = loader.chunk_all(documents, size=700, overlap=100)
        return documents, document_chunks

    docs, chunks = _run_stage(
        out_path,
        "load docs and chunk",
        load_documents_and_chunks,
        ([], []),
        stages,
    )
    _raise_if_budget_exhausted("after document loading", out_path)

    requirements_fallback = _fallback_requirements(brief)

    def run_intake_stage() -> Requirements:
        requirements = intake.run_intake(
            brief,
            docs,
            interactive=interactive,
            answers=answers,
            out_dir=str(out_path),
        )
        _write_json(
            out_path / "requirements_initial.json",
            requirements.model_dump(mode="json"),
        )
        return requirements

    requirements_initial = _run_stage(
        out_path,
        "intake",
        run_intake_stage,
        requirements_fallback,
        stages,
    )
    _raise_if_budget_exhausted("after intake", out_path)
    _write_json(
        out_path / "requirements_initial.json",
        requirements_initial.model_dump(mode="json"),
    )

    def run_groundability_stage() -> Requirements:
        return groundability.check_groundability(
            requirements_initial,
            docs,
            chunks,
        )

    requirements = _run_stage(
        out_path,
        "groundability",
        run_groundability_stage,
        requirements_initial,
        stages,
    )
    _raise_if_budget_exhausted("after groundability", out_path)
    if stages[-1]["status"] == "error":
        requirements = requirements.model_copy(deep=True)
    if not requirements.groundability_notes.strip():
        if stages[-1]["status"] == "done":
            topic_count = len(requirements_initial.must_answer_topics)
            requirements.groundability_notes = (
                f"Checked {topic_count} topics; all supported."
                if topic_count
                else "Checked 0 topics; no answer topics to assess."
            )
        else:
            requirements.groundability_notes = (
                "Groundability check failed; no topics were verified."
            )
    _write_json(
        out_path / "requirements.json",
        requirements.model_dump(mode="json"),
    )

    agent_name = _agent_name(requirements.scope, out_path)
    agent_fallback = _fallback_agent(requirements, docs, agent_name)

    def run_generator_stage() -> AgentDefinition:
        agent = generator.generate_agent(
            requirements,
            docs,
            agent_name,
            brief=brief,
        )
        _write_json(out_path / "agent_v1.json", agent.model_dump(mode="json"))
        return agent

    agent_v1 = _run_stage(
        out_path,
        "generate agent",
        run_generator_stage,
        agent_fallback,
        stages,
    )
    _raise_if_budget_exhausted("after agent generation", out_path)
    _write_json(out_path / "agent_v1.json", agent_v1.model_dump(mode="json"))

    empty_qa_report = EvalQAReport(
        generated=0,
        kept=0,
        dropped=[],
        kept_by_category={},
        dropped_by_reason={},
        rounds_used=0,
        target_met=False,
    )

    def run_eval_stage() -> tuple[
        list[EvalCase],
        dict[str, list[str]],
        EvalQAReport,
    ]:
        generated_cases, provenance, generated_report = evalgen.generate_until(
            docs,
            requirements,
            min_kept=max(20, min_cases),
        )
        evalgen.save_evals(generated_report.candidates or generated_cases, generated_report.candidate_provenance or provenance, out_path)
        evalqa.save_qa(generated_cases, generated_report, out_path)
        return generated_cases, provenance, generated_report

    eval_cases, provenance, qa_report = _run_stage(
        out_path,
        "generate and filter evaluations",
        run_eval_stage,
        ([], {}, empty_qa_report),
        stages,
    )
    eval_stage_failed = stages[-1]["status"] == "error"
    suite_ready = (
        not eval_stage_failed and qa_report.target_met is True
        and len({case.id for case in eval_cases}) >= max(20, min_cases)
        and len({" ".join(case.question.casefold().split()) for case in eval_cases}) >= max(20, min_cases)
        and set(qa_report.required_categories).issubset(case.category for case in eval_cases)
    )
    budget = current_budget()
    if budget is not None:
        budget.set_evaluation_suite(
            len(eval_cases),
            complete=suite_ready,
        )
    _raise_if_budget_exhausted("after evaluation generation", out_path)
    if eval_stage_failed or not (out_path / "evals_raw.json").exists():
        evalgen.save_evals(eval_cases, provenance, out_path)
    if eval_stage_failed or not (out_path / "evals.json").exists():
        evalqa.save_qa(eval_cases, qa_report, out_path)

    if not suite_ready:
        _write_json(out_path / "agent.json", agent_v1.model_dump(mode="json"))
        _write_json(out_path / "evaluation_scores.json", {
            "status": "not_started",
            "optimization_evaluation_complete": False,
            "quality_evaluation_complete": False,
            "evaluation_cases_total": len(eval_cases),
            "evaluation_cases_completed": 0,
        })
        _run_stage(out_path, "write report", lambda: write_report(str(out_path)), None, stages)
        return {
            "out_dir": str(out_path),
            "report_path": str(out_path / "report.md"),
            "scorecard_path": str(out_path / "scorecard.json"),
            "stage_events": stages,
            "eval_cases_kept": len(eval_cases),
            "eval_target_met": False,
            "optimizer_iterations": 0,
            "run_status": "incomplete",
        }

    checkpoint_record: dict[str, object] | None = None
    if human_checkpoint:
        checkpoint_started = time.monotonic()
        try:
            approved, rejection_reason = _request_human_approval(
                _human_checkpoint_summary(
                    brief,
                    requirements,
                    agent_v1,
                    eval_cases,
                    qa_report,
                    out_path,
                    current_budget(),
                )
            )
        except KeyboardInterrupt:
            approved, rejection_reason = (
                False,
                "Interrupted while awaiting approval.",
            )
        waiting_seconds = max(0.0, time.monotonic() - checkpoint_started)
        budget = current_budget()
        if budget is not None:
            budget.check_runtime(raise_if_exhausted=False)
        checkpoint_record = {
            "decision": "approved" if approved else "rejected",
            "decision_timestamp": datetime.now(timezone.utc).isoformat(),
            "waiting_seconds": round(waiting_seconds, 3),
            "runtime_budget_behavior": (
                "Checkpoint waiting time counts against the configured runtime budget."
            ),
        }
        if rejection_reason:
            checkpoint_record["rejection_reason"] = rejection_reason
        _event(
            out_path,
            "human_checkpoint",
            str(checkpoint_record["decision"]),
            waiting_seconds,
            details=checkpoint_record,
        )
        if not approved:
            return {
                "out_dir": str(out_path),
                "report_path": str(out_path / "report.md"),
                "scorecard_path": str(out_path / "scorecard.json"),
                "stage_events": stages,
                "eval_cases_kept": len(eval_cases),
                "eval_target_met": qa_report.target_met,
                "optimizer_iterations": 0,
                "run_status": "stopped_by_human",
                "human_checkpoint": checkpoint_record,
            }
        _raise_if_budget_exhausted("after human checkpoint", out_path)

    def run_optimizer_stage() -> tuple[AgentDefinition, list[IterationRecord]]:
        final_definition, records = optimizer.optimize(
            agent_v1,
            eval_cases,
            docs_dir,
            str(out_path),
            max_iters=max_iters,
            use_llm_judge=judge_llm,
            requirements=requirements,
        )
        _write_json(
            out_path / "agent.json",
            final_definition.model_dump(mode="json"),
        )
        return final_definition, records

    final_agent, iteration_records = _run_stage(
        out_path,
        "optimize agent",
        run_optimizer_stage,
        (agent_v1, []),
        stages,
    )
    budget = current_budget()
    if budget is not None:
        budget.check_runtime(raise_if_exhausted=False)
    _write_json(out_path / "agent.json", final_agent.model_dump(mode="json"))

    def run_report_stage() -> object:
        return write_report(str(out_path))

    _run_stage(
        out_path,
        "write report",
        run_report_stage,
        None,
        stages,
    )
    report_stage_failed = stages[-1]["status"] == "error"
    if report_stage_failed or not (out_path / "report.md").is_file() or not (
        out_path / "scorecard.json"
    ).is_file():
        try:
            report_error = stages[-1].get("error") if report_stage_failed else None
            _write_minimal_report(
                out_path,
                brief,
                RuntimeError(
                    str(report_error)
                    if report_error
                    else "The report writer did not produce both report artifacts."
                ),
            )
        except Exception:
            logger.exception("Could not write fallback report artifacts")

    return {
        "out_dir": str(out_path),
        "report_path": str(out_path / "report.md"),
        "scorecard_path": str(out_path / "scorecard.json"),
        "stage_events": stages,
        "eval_cases_kept": len(eval_cases),
        "eval_target_met": qa_report.target_met,
        "optimizer_iterations": len(iteration_records),
        "human_checkpoint": checkpoint_record,
    }


def run_factory(
    brief: str,
    docs_dir: str,
    out_dir: str,
    interactive: bool = False,
    answers: list[str] | None = None,
    min_cases: int = 20,
    max_iters: int = 3,
    judge_llm: bool = True,
    max_llm_calls: int | None = None,
    max_runtime_minutes: float | None = None,
    max_tokens: int | None = None,
    request_timeout: float | None = None,
    human_checkpoint: bool = False,
) -> dict[str, Any]:
    """Run the factory under an isolated, shared resource budget."""
    out_path = Path(out_dir)
    effective_max_calls = (
        config.MAX_LLM_CALLS if max_llm_calls is None else max_llm_calls
    )
    effective_runtime_minutes = (
        config.MAX_RUNTIME_MINUTES
        if max_runtime_minutes is None
        else max_runtime_minutes
    )
    effective_max_tokens = config.MAX_TOKENS if max_tokens is None else max_tokens
    effective_timeout = (
        config.REQUEST_TIMEOUT_SECONDS if request_timeout is None else request_timeout
    )
    budget = ResourceBudget(
        max_llm_calls=effective_max_calls,
        max_runtime_seconds=(
            effective_runtime_minutes * 60
            if effective_runtime_minutes is not None
            else None
        ),
        max_tokens=effective_max_tokens,
        request_timeout_seconds=effective_timeout,
        event_path=out_path / "events.jsonl",
    )
    result: dict[str, Any] | None = None
    run_error: Exception | None = None
    try:
        with resource_budget_scope(budget):
            result = _run_factory(
                brief=brief,
                docs_dir=docs_dir,
                out_dir=out_dir,
                interactive=interactive,
                answers=answers,
                min_cases=min_cases,
                max_iters=max_iters,
                judge_llm=judge_llm,
                human_checkpoint=human_checkpoint,
            )
            budget.check_runtime(raise_if_exhausted=False)
    except Exception as error:
        run_error = error
        logger.exception("Factory run stopped before completion")

    usage = budget.snapshot()
    out_path.mkdir(parents=True, exist_ok=True)
    _write_json(out_path / "resource_usage.json", usage)
    run_status = "completed"
    evaluation_scores: dict[str, Any] = {}
    try:
        with (out_path / "evaluation_scores.json").open(
            "r", encoding="utf-8"
        ) as scores_file:
            parsed_scores = json.load(scores_file)
        if isinstance(parsed_scores, dict):
            evaluation_scores = parsed_scores
    except (OSError, json.JSONDecodeError):
        pass

    if result is not None and result.get("run_status") == "stopped_by_human":
        run_status = "stopped_by_human"
    elif run_error is not None:
        run_status = "incomplete"
    elif (
        evaluation_scores.get("status") == "incomplete"
        or evaluation_scores.get("optimization_evaluation_complete") is False
        or (
            result is not None
            and any(
                event.get("status") in {"error", "budget_exhausted"}
                for event in result.get("stage_events", [])
                if isinstance(event, dict)
            )
        )
    ):
        run_status = "incomplete"
    elif budget.budget_exhausted:
        run_status = (
            "completed_with_budget_stop"
            if evaluation_scores.get("optimization_evaluation_complete") is True
            else "incomplete"
        )
    checkpoint_record = (
        result.get("human_checkpoint")
        if isinstance(result, dict)
        else None
    )
    if not isinstance(checkpoint_record, dict):
        checkpoint_record = _latest_human_checkpoint(out_path)
    status_record: dict[str, object] = {
        "status": run_status,
        "error": (
            " ".join(str(run_error).split()) if run_error is not None else None
        ),
        "early_stopping_reason": budget.exhaustion_reason,
        "resource_usage": usage,
        "suite_ready": (result.get("eval_target_met") if result is not None else usage["evaluation"]["suite_complete"]),
        "evaluation_execution_status": evaluation_scores.get("status", "not_started"),
    }
    if checkpoint_record is not None:
        status_record["human_checkpoint"] = checkpoint_record
    _write_json(
        out_path / "run_status.json",
        status_record,
    )
    _event(
        out_path,
        "resource_budget",
        run_status,
        budget.elapsed_seconds,
        budget.exhaustion_reason,
    )
    try:
        write_report(out_path)
    except Exception as error:
        logger.exception("Could not write final resource-aware report")
        _write_minimal_report(
            out_path,
            brief,
            run_error or error,
        )
    if result is None:
        result = {
            "out_dir": str(out_path),
            "report_path": str(out_path / "report.md"),
            "scorecard_path": str(out_path / "scorecard.json"),
            "stage_events": [],
            "eval_cases_kept": 0,
            "eval_target_met": False,
            "optimizer_iterations": 0,
        }
    result["run_status"] = run_status
    result["resource_usage"] = usage
    return result
