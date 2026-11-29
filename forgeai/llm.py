"""Centralized Ollama access and per-factory resource-budget enforcement."""

import json
import logging
import math
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, TypeVar

import ollama
from pydantic import BaseModel, ValidationError

from forgeai import config

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger(__name__)
PROMPTS = Path(__file__).parent / "prompts"
LOG_PATH: Path | None = None
OLLAMA_REQUEST_TIMEOUT_SECONDS = config.REQUEST_TIMEOUT_SECONDS


class BudgetExceeded(RuntimeError):
    """Raised when a factory run cannot make another permitted LLM request."""


@dataclass
class _RequestReservation:
    prompt: str
    prompt_estimate: int
    output_limit: int | None
    timeout_seconds: float
    retry: bool
    request_number: int
    finished: bool = False


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


def _value(response: object, key: str) -> object | None:
    if isinstance(response, dict):
        return response.get(key)
    return getattr(response, key, None)


def _message_content(response: object) -> str:
    message = _value(response, "message")
    content = _value(message, "content") if message is not None else None
    if not isinstance(content, str):
        raise ValueError("Ollama response did not contain message content")
    return content


def _response_tokens(response: object) -> int | None:
    prompt_tokens = _value(response, "prompt_eval_count")
    output_tokens = _value(response, "eval_count")
    if (
        isinstance(prompt_tokens, int)
        and not isinstance(prompt_tokens, bool)
        and isinstance(output_tokens, int)
        and not isinstance(output_tokens, bool)
        and prompt_tokens >= 0
        and output_tokens >= 0
    ):
        return prompt_tokens + output_tokens
    return None


class ResourceBudget:
    """Thread-visible, per-run request, runtime, and token accounting."""

    def __init__(
        self,
        *,
        max_llm_calls: int | None = None,
        max_runtime_seconds: float | None = None,
        max_tokens: int | None = None,
        request_timeout_seconds: float = OLLAMA_REQUEST_TIMEOUT_SECONDS,
        event_path: Path | None = None,
    ) -> None:
        if max_llm_calls is not None and max_llm_calls < 1:
            raise ValueError("max_llm_calls must be at least 1")
        if max_runtime_seconds is not None and (
            not math.isfinite(max_runtime_seconds) or max_runtime_seconds <= 0
        ):
            raise ValueError("max_runtime_seconds must be greater than 0")
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if not math.isfinite(request_timeout_seconds) or request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be greater than 0")
        self.max_llm_calls = max_llm_calls
        self.max_runtime_seconds = max_runtime_seconds
        self.max_tokens = max_tokens
        self.request_timeout_seconds = request_timeout_seconds
        self.event_path = event_path
        self.started_at = time.monotonic()
        self._lock = threading.RLock()
        self.requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.retry_count = 0
        self.actual_tokens = 0
        self.estimated_tokens = 0
        self.usage_unavailable_requests = 0
        self.budget_exhausted = False
        self.exhaustion_reason: str | None = None
        self.evaluation_suite_cases: int | None = None
        self.evaluation_suite_complete: bool | None = None
        self.completed_evaluation_cases = 0
        self.incomplete_evaluation_cases = 0
        self.completed_evaluations = 0
        self.incomplete_evaluations = 0

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    def _exhaust(self, reason: str) -> None:
        self.budget_exhausted = True
        if self.exhaustion_reason is None:
            self.exhaustion_reason = reason

    def _check_elapsed(self) -> float | None:
        if self.max_runtime_seconds is None:
            return None
        remaining = self.max_runtime_seconds - self.elapsed_seconds
        if remaining <= 0:
            self._exhaust("maximum runtime exceeded")
            raise BudgetExceeded(self.exhaustion_reason or "maximum runtime exceeded")
        return remaining

    def check_runtime(self, *, raise_if_exhausted: bool = True) -> None:
        with self._lock:
            if (
                self.max_runtime_seconds is not None
                and self.elapsed_seconds >= self.max_runtime_seconds
            ):
                self._exhaust("maximum runtime exceeded")
            if raise_if_exhausted and self.budget_exhausted:
                raise BudgetExceeded(
                    self.exhaustion_reason or "resource budget exhausted"
                )

    def begin_request(
        self,
        prompt: str,
        *,
        retry: bool = False,
        output_expected: bool = True,
    ) -> _RequestReservation:
        with self._lock:
            remaining_time = self._check_elapsed()
            if self.budget_exhausted:
                raise BudgetExceeded(self.exhaustion_reason or "resource budget exhausted")
            if self.max_llm_calls is not None and self.requests >= self.max_llm_calls:
                self._exhaust("maximum LLM request count reached")
                raise BudgetExceeded(self.exhaustion_reason)

            prompt_estimate = _estimate_tokens(prompt)
            output_limit: int | None = None
            if self.max_tokens is not None:
                remaining_tokens = (
                    self.max_tokens - self.actual_tokens - self.estimated_tokens
                )
                output_limit = remaining_tokens - prompt_estimate
                if output_limit < (1 if output_expected else 0):
                    self._exhaust("maximum token budget reached")
                    raise BudgetExceeded(self.exhaustion_reason)
                if not output_expected:
                    output_limit = None

            timeout = self.request_timeout_seconds
            if remaining_time is not None:
                timeout = min(timeout, remaining_time)
            self.requests += 1
            if retry:
                self.retry_count += 1
            return _RequestReservation(
                prompt=prompt,
                prompt_estimate=prompt_estimate,
                output_limit=output_limit,
                timeout_seconds=timeout,
                retry=retry,
                request_number=self.requests,
            )

    def finish_request(
        self,
        reservation: _RequestReservation,
        *,
        success: bool,
        response: object | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            if reservation.finished:
                return
            reservation.finished = True
            if success:
                self.successful_requests += 1
            else:
                self.failed_requests += 1

            measured = _response_tokens(response) if response is not None else None
            if measured is not None:
                self.actual_tokens += measured
                usage_kind = "measured"
                tokens = measured
            else:
                if response is None:
                    self.usage_unavailable_requests += 1
                    estimated = reservation.prompt_estimate
                else:
                    try:
                        estimated = _estimate_tokens(
                            reservation.prompt + "\n" + _message_content(response)
                        )
                    except (TypeError, ValueError):
                        estimated = reservation.prompt_estimate
                self.estimated_tokens += estimated
                usage_kind = "estimated"
                tokens = estimated

            if (
                self.max_tokens is not None
                and self.actual_tokens + self.estimated_tokens >= self.max_tokens
            ):
                self._exhaust("maximum token budget reached")
            self._check_elapsed_after_request()
            self._append_event(
                {
                    "stage": "llm_request",
                    "status": "succeeded" if success else "failed",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "request_number": reservation.request_number,
                    "retry": reservation.retry,
                    "timeout_seconds": round(reservation.timeout_seconds, 3),
                    "tokens": tokens,
                    "token_usage": usage_kind,
                    "error": error,
                    "budget": self._counters_unlocked(),
                }
            )

    def _check_elapsed_after_request(self) -> None:
        if (
            self.max_runtime_seconds is not None
            and self.elapsed_seconds >= self.max_runtime_seconds
        ):
            self._exhaust("maximum runtime exceeded")

    def record_evaluation(
        self,
        total_cases: int,
        completed_cases: int,
        *,
        complete: bool,
    ) -> None:
        with self._lock:
            if complete:
                self.completed_evaluations += 1
                self.completed_evaluation_cases += completed_cases
            else:
                self.incomplete_evaluations += 1
                self.incomplete_evaluation_cases += max(
                    0, total_cases - completed_cases
                )

    def set_evaluation_suite(self, case_count: int, *, complete: bool) -> None:
        with self._lock:
            self.evaluation_suite_cases = case_count
            self.evaluation_suite_complete = complete

    def _counters_unlocked(self) -> dict[str, Any]:
        return {
            "total_requests": self.requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "retry_count": self.retry_count,
            "actual_tokens": self.actual_tokens,
            "estimated_tokens": self.estimated_tokens,
            "usage_unavailable_requests": self.usage_unavailable_requests,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "budget_exhausted": self.budget_exhausted,
            "exhaustion_reason": self.exhaustion_reason,
            "evaluation": {
                "suite_cases": self.evaluation_suite_cases,
                "suite_complete": self.evaluation_suite_complete,
                "completed_evaluations": self.completed_evaluations,
                "incomplete_evaluations": self.incomplete_evaluations,
                "completed_case_evaluations": self.completed_evaluation_cases,
                "incomplete_case_evaluations": self.incomplete_evaluation_cases,
            },
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if self.actual_tokens and self.estimated_tokens:
                usage_kind = "mixed"
            elif self.actual_tokens:
                usage_kind = "measured"
            elif self.estimated_tokens:
                usage_kind = "estimated"
            else:
                usage_kind = "unavailable"
            return {
                **self._counters_unlocked(),
                "token_usage_accounting": usage_kind,
                "limits": {
                    "max_llm_calls": self.max_llm_calls,
                    "max_runtime_seconds": self.max_runtime_seconds,
                    "max_tokens": self.max_tokens,
                    "request_timeout_seconds": self.request_timeout_seconds,
                },
            }

    def _append_event(self, entry: dict[str, Any]) -> None:
        if self.event_path is None:
            return
        try:
            self.event_path.parent.mkdir(parents=True, exist_ok=True)
            with self.event_path.open("a", encoding="utf-8") as event_file:
                event_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            logger.exception("Could not append LLM resource event")


_ACTIVE_BUDGET: ResourceBudget | None = None
_ACTIVE_BUDGET_LOCK = threading.RLock()
_DEFAULT_OLLAMA_CHAT = ollama.chat
_DEFAULT_OLLAMA_EMBED = ollama.embed


def current_budget() -> ResourceBudget | None:
    with _ACTIVE_BUDGET_LOCK:
        return _ACTIVE_BUDGET


@contextmanager
def resource_budget_scope(budget: ResourceBudget) -> Iterator[None]:
    """Apply one isolated budget to centralized and runner-level Ollama calls."""
    global _ACTIVE_BUDGET
    with _ACTIVE_BUDGET_LOCK:
        if _ACTIVE_BUDGET is not None:
            raise RuntimeError("A factory resource budget is already active")
        _ACTIVE_BUDGET = budget

    previous_chat = ollama.chat
    previous_embed = ollama.embed
    default_self = getattr(_DEFAULT_OLLAMA_CHAT, "__self__", None)
    default_func = getattr(_DEFAULT_OLLAMA_CHAT, "__func__", None)
    is_default = (
        getattr(previous_chat, "__self__", None) is default_self
        and getattr(previous_chat, "__func__", None) is default_func
    )
    default_embed_self = getattr(_DEFAULT_OLLAMA_EMBED, "__self__", None)
    default_embed_func = getattr(_DEFAULT_OLLAMA_EMBED, "__func__", None)
    is_default_embed = (
        getattr(previous_embed, "__self__", None) is default_embed_self
        and getattr(previous_embed, "__func__", None) is default_embed_func
    )

    def budgeted_chat(*args: Any, **kwargs: Any) -> Any:
        request_kwargs = dict(kwargs)
        if "model" not in request_kwargs and args:
            request_kwargs["model"] = args[0]
        if "messages" not in request_kwargs and len(args) > 1:
            request_kwargs["messages"] = args[1]
        prompt = "\n".join(
            str(message.get("content", ""))
            for message in request_kwargs.get("messages", [])
            if isinstance(message, dict)
        )
        active_budget = current_budget()
        if active_budget is None:
            return previous_chat(*args, **kwargs)
        reservation = active_budget.begin_request(prompt)
        options = dict(request_kwargs.get("options") or {})
        if reservation.output_limit is not None:
            options["num_predict"] = reservation.output_limit
        request_kwargs["options"] = options
        try:
            if is_default:
                response = ollama.Client(
                    timeout=reservation.timeout_seconds
                ).chat(**request_kwargs)
            else:
                response = previous_chat(*args, **request_kwargs)
        except Exception as error:
            active_budget.finish_request(
                reservation,
                success=False,
                error=f"{type(error).__name__}: {error}",
            )
            raise
        active_budget.finish_request(
            reservation,
            success=True,
            response=response,
        )
        return response

    def budgeted_embed(*args: Any, **kwargs: Any) -> Any:
        request_kwargs = dict(kwargs)
        if "model" not in request_kwargs and args:
            request_kwargs["model"] = args[0]
        if "input" not in request_kwargs and len(args) > 1:
            request_kwargs["input"] = args[1]
        prompt = str(request_kwargs.get("input", ""))
        active_budget = current_budget()
        if active_budget is None:
            return previous_embed(*args, **kwargs)
        reservation = active_budget.begin_request(
            prompt,
            output_expected=False,
        )
        try:
            if is_default_embed:
                response = ollama.Client(
                    timeout=reservation.timeout_seconds
                ).embed(**request_kwargs)
            else:
                response = previous_embed(*args, **request_kwargs)
        except Exception as error:
            active_budget.finish_request(
                reservation,
                success=False,
                error=f"{type(error).__name__}: {error}",
            )
            raise
        active_budget.finish_request(
            reservation,
            success=True,
            response=response,
        )
        return response

    ollama.chat = budgeted_chat
    ollama.embed = budgeted_embed
    try:
        yield
    finally:
        ollama.chat = previous_chat
        ollama.embed = previous_embed
        with _ACTIVE_BUDGET_LOCK:
            _ACTIVE_BUDGET = None


def set_log(path: Path) -> None:
    global LOG_PATH
    LOG_PATH = path
    path.parent.mkdir(parents=True, exist_ok=True)


def render(prompt_file: str, vars: dict[str, Any]) -> str:
    text = (PROMPTS / prompt_file).read_text(encoding="utf-8")
    needed = set(re.findall(r"\{\{(\w+)\}\}", text))
    missing = needed - set(vars)
    if missing:
        raise ValueError(f"{prompt_file}: missing prompt variables {sorted(missing)}")
    for key, value in vars.items():
        text = text.replace("{{" + key + "}}", str(value))
    return text


def _log(entry: dict[str, Any]) -> None:
    if LOG_PATH:
        with LOG_PATH.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _begin_request(prompt: str, retry: bool) -> _RequestReservation | None:
    budget = current_budget()
    if budget is None:
        return None
    return budget.begin_request(prompt, retry=retry)


def _request_timeout(reservation: _RequestReservation | None) -> float:
    return (
        reservation.timeout_seconds
        if reservation is not None
        else OLLAMA_REQUEST_TIMEOUT_SECONDS
    )


def _finish_request(
    reservation: _RequestReservation | None,
    *,
    success: bool,
    response: object | None = None,
    error: str | None = None,
) -> None:
    budget = current_budget()
    if budget is not None and reservation is not None:
        budget.finish_request(
            reservation,
            success=success,
            response=response,
            error=error,
        )


def call_json(
    prompt_file: str,
    vars: dict[str, Any],
    schema: type[T],
    retries: int = 3,
    temperature: float | None = None,
) -> T:
    if retries < 1:
        raise ValueError("retries must be at least 1")
    prompt = render(prompt_file, vars)
    messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
    last_error = ""
    for attempt in range(1, retries + 1):
        started = time.monotonic()
        reservation = _begin_request(
            "\n".join(message["content"] for message in messages),
            retry=attempt > 1,
        )
        try:
            response = ollama.Client(timeout=_request_timeout(reservation)).chat(
                model=config.MODEL,
                messages=messages,
                format=schema.model_json_schema(),
                options={
                    "temperature": (
                        temperature
                        if temperature is not None
                        else config.TEMPERATURE
                    ),
                    **(
                        {"num_predict": reservation.output_limit}
                        if reservation is not None
                        and reservation.output_limit is not None
                        else {}
                    ),
                },
            )
        except BudgetExceeded:
            raise
        except Exception as error:
            last_error = f"{type(error).__name__}: {error}"[:800]
            _finish_request(
                reservation,
                success=False,
                error=last_error,
            )
            _log(
                {
                    "prompt_file": prompt_file,
                    "attempt": attempt,
                    "ok": False,
                    "seconds": round(time.monotonic() - started, 2),
                    "error": last_error,
                }
            )
            if attempt < retries:
                messages += [
                    {"role": "assistant", "content": ""},
                    {
                        "role": "user",
                        "content": (
                            f"The previous request failed:\n{last_error}\n"
                            "Return corrected JSON only."
                        ),
                    },
                ]
            continue

        try:
            raw = _message_content(response)
            obj = schema.model_validate_json(raw)
        except (ValidationError, TypeError, ValueError) as error:
            last_error = str(error)[:800]
            _finish_request(
                reservation,
                success=False,
                response=response,
                error=last_error,
            )
            raw = ""
            try:
                raw = _message_content(response)
            except ValueError:
                pass
            _log(
                {
                    "prompt_file": prompt_file,
                    "attempt": attempt,
                    "ok": False,
                    "error": last_error,
                    "raw": raw,
                }
            )
            if attempt < retries:
                messages += [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            f"That JSON failed validation:\n{last_error}\n"
                            "Return corrected JSON only."
                        ),
                    },
                ]
            continue

        _finish_request(reservation, success=True, response=response)
        _log(
            {
                "prompt_file": prompt_file,
                "attempt": attempt,
                "ok": True,
                "seconds": round(time.monotonic() - started, 2),
                "raw": raw,
            }
        )
        return obj

    raise RuntimeError(
        f"{prompt_file}: failed after {retries} attempts. Last error: {last_error}"
    )


def call_text(prompt: str, temperature: float = 0.2) -> str:
    reservation = _begin_request(prompt, retry=False)
    try:
        response = ollama.Client(timeout=_request_timeout(reservation)).chat(
            model=config.MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={
                "temperature": temperature,
                **(
                    {"num_predict": reservation.output_limit}
                    if reservation is not None
                    and reservation.output_limit is not None
                    else {}
                ),
            },
        )
        content = _message_content(response)
    except BudgetExceeded:
        raise
    except Exception as error:
        _finish_request(
            reservation,
            success=False,
            error=f"{type(error).__name__}: {error}",
        )
        raise
    _finish_request(reservation, success=True, response=response)
    return content
