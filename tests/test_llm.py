from pydantic import BaseModel
from forgeai import llm
from forgeai.llm import (
    BudgetExceeded,
    ResourceBudget,
    call_json,
    current_budget,
    resource_budget_scope,
)

class Person(BaseModel):
    name: str
    age: int

def test_call_json(monkeypatch):
    def respond(client, **kwargs):
        assert kwargs["format"] == Person.model_json_schema()
        return {"message": {"content": '{"name": "Priya", "age": 21}'}}
    monkeypatch.setattr(llm.ollama.Client, "chat", respond)
    p = call_json("smoke.md", {"text": "Priya is 21 years old."}, Person)
    assert p.name == "Priya" and p.age == 21


def test_call_json_retries_timeout_and_sets_client_timeout(
    monkeypatch,
) -> None:
    timeouts: list[int] = []
    messages_seen: list[list[dict[str, str]]] = []

    class FakeClient:
        def __init__(self, timeout: int) -> None:
            timeouts.append(timeout)

        def chat(self, **kwargs: object) -> dict[str, object]:
            messages_seen.append(kwargs["messages"])
            if len(messages_seen) == 1:
                raise TimeoutError("request timed out")
            return {"message": {"content": '{"name":"Priya","age":21}'}}

    monkeypatch.setattr(llm.ollama, "Client", FakeClient)

    person = call_json(
        "smoke.md",
        {"text": "Priya is 21 years old."},
        Person,
        retries=2,
    )

    assert person == Person(name="Priya", age=21)
    assert timeouts == [120, 120]
    assert "request timed out" in messages_seen[1][-1]["content"]


def test_call_text_sets_client_timeout(monkeypatch) -> None:
    timeouts: list[int] = []

    class FakeClient:
        def __init__(self, timeout: int) -> None:
            timeouts.append(timeout)

        def chat(self, **kwargs: object) -> dict[str, object]:
            return {"message": {"content": "response"}}

    monkeypatch.setattr(llm.ollama, "Client", FakeClient)

    assert llm.call_text("prompt") == "response"
    assert timeouts == [120]


def test_retry_requests_are_counted_and_timeout_is_configurable(
    monkeypatch,
) -> None:
    timeouts: list[float] = []
    calls = 0

    class FakeClient:
        def __init__(self, timeout: float) -> None:
            timeouts.append(timeout)

        def chat(self, **kwargs: object) -> dict[str, object]:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise TimeoutError("timed out")
            return {
                "message": {"content": '{"name":"Priya","age":21}'},
                "prompt_eval_count": 4,
                "eval_count": 5,
            }

    monkeypatch.setattr(llm.ollama, "Client", FakeClient)
    budget = ResourceBudget(
        max_llm_calls=2,
        request_timeout_seconds=0.25,
    )

    with resource_budget_scope(budget):
        assert call_json(
            "smoke.md",
            {"text": "Priya is 21 years old."},
            Person,
            retries=2,
        ) == Person(name="Priya", age=21)

    usage = budget.snapshot()
    assert timeouts == [0.25, 0.25]
    assert usage["total_requests"] == 2
    assert usage["failed_requests"] == 1
    assert usage["successful_requests"] == 1
    assert usage["retry_count"] == 1
    assert usage["actual_tokens"] == 9
    assert usage["estimated_tokens"] > 0
    assert usage["token_usage_accounting"] == "mixed"
    assert current_budget() is None


def test_retry_is_blocked_when_request_budget_is_spent(monkeypatch) -> None:
    calls = 0

    class FakeClient:
        def __init__(self, timeout: float) -> None:
            pass

        def chat(self, **kwargs: object) -> dict[str, object]:
            nonlocal calls
            calls += 1
            raise TimeoutError("timed out")

    monkeypatch.setattr(llm.ollama, "Client", FakeClient)
    budget = ResourceBudget(max_llm_calls=1)

    with resource_budget_scope(budget):
        try:
            call_json(
                "smoke.md",
                {"text": "Retry accounting"},
                Person,
                retries=3,
            )
        except BudgetExceeded:
            pass
        else:
            raise AssertionError("Expected the retry to be blocked")

    usage = budget.snapshot()
    assert calls == 1
    assert usage["total_requests"] == 1
    assert usage["failed_requests"] == 1
    assert usage["retry_count"] == 0
    assert usage["budget_exhausted"] is True


def test_runtime_and_token_budgets_block_requests(monkeypatch) -> None:
    clock = [10.0]
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock[0])
    runtime_budget = ResourceBudget(max_runtime_seconds=1.0)
    clock[0] = 12.0
    try:
        runtime_budget.begin_request("prompt")
    except BudgetExceeded:
        pass
    else:
        raise AssertionError("Expected the expired runtime budget to block")
    assert runtime_budget.snapshot()["exhaustion_reason"] == (
        "maximum runtime exceeded"
    )

    token_budget = ResourceBudget(max_tokens=1)
    try:
        token_budget.begin_request("a prompt exceeding one token")
    except BudgetExceeded:
        pass
    else:
        raise AssertionError("Expected the token budget to block")
    assert token_budget.snapshot()["total_requests"] == 0


def test_budgeted_runner_chat_is_counted_and_scope_state_is_isolated(
    monkeypatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_chat(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {"message": {"content": "response"}}

    monkeypatch.setattr(llm.ollama, "chat", fake_chat)
    first_budget = ResourceBudget(max_llm_calls=1)
    with resource_budget_scope(first_budget):
        response = llm.ollama.chat(
            model="test-model",
            messages=[{"role": "user", "content": "question"}],
        )
        assert response["message"]["content"] == "response"

    second_budget = ResourceBudget(max_llm_calls=1)
    with resource_budget_scope(second_budget):
        llm.ollama.chat(
            model="test-model",
            messages=[{"role": "user", "content": "another question"}],
        )

    assert len(calls) == 2
    assert first_budget.snapshot()["total_requests"] == 1
    assert second_budget.snapshot()["total_requests"] == 1
    assert first_budget.snapshot()["token_usage_accounting"] == "estimated"
    assert current_budget() is None


def test_runner_chat_uses_transport_timeout_and_token_budget(
    monkeypatch,
) -> None:
    timeouts: list[float] = []

    class FakeClient:
        def __init__(self, timeout: float) -> None:
            timeouts.append(timeout)

        def chat(self, **kwargs: object) -> dict[str, object]:
            return {
                "message": {"content": "response"},
                "prompt_eval_count": 10,
                "eval_count": 190,
            }

    monkeypatch.setattr(llm.ollama, "Client", FakeClient)
    budget = ResourceBudget(
        max_tokens=200,
        request_timeout_seconds=0.25,
    )
    with resource_budget_scope(budget):
        response = llm.ollama.chat(
            model="test-model",
            messages=[{"role": "user", "content": "question"}],
        )
        assert response["message"]["content"] == "response"
        try:
            budget.begin_request("next request")
        except BudgetExceeded:
            pass
        else:
            raise AssertionError("Expected measured token usage to exhaust budget")

    usage = budget.snapshot()
    assert timeouts == [0.25]
    assert usage["actual_tokens"] == 200
    assert usage["token_usage_accounting"] == "measured"
    assert usage["budget_exhausted"] is True


def test_embedding_requests_share_request_budget_and_transport_timeout(
    monkeypatch,
) -> None:
    timeouts: list[float] = []

    class FakeClient:
        def __init__(self, timeout: float) -> None:
            timeouts.append(timeout)

        def embed(self, **kwargs: object) -> dict[str, object]:
            return {"embeddings": [[0.1, 0.2]]}

    monkeypatch.setattr(llm.ollama, "Client", FakeClient)
    budget = ResourceBudget(
        max_llm_calls=1,
        request_timeout_seconds=0.3,
    )
    with resource_budget_scope(budget):
        response = llm.ollama.embed(
            model="test-embedding-model",
            input=["document passage"],
        )

    usage = budget.snapshot()
    assert response["embeddings"] == [[0.1, 0.2]]
    assert timeouts == [0.3]
    assert usage["total_requests"] == 1
    assert usage["successful_requests"] == 1
    assert usage["estimated_tokens"] > 0