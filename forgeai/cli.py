"""Typer commands for running the factory pipeline and chatting with an agent."""

import json
from pathlib import Path
from typing import Any

import typer

from forgeai import config, judge_selftest, pipeline
from forgeai.runner import load_agent

app = typer.Typer(help="Build and use document-grounded assistants.")


@app.command()
def run(
    brief: str = typer.Option(..., "--brief", help="What the assistant should do."),
    docs: str = typer.Option(..., "--docs", help="Directory containing source documents."),
    out: str = typer.Option(..., "--out", help="Directory for this factory run."),
    interactive: bool = typer.Option(
        False,
        "--interactive/--non-interactive",
        help="Ask clarifying questions in the terminal.",
    ),
    human_checkpoint: bool = typer.Option(
        False,
        "--human-checkpoint",
        help="Review generated requirements, agent, and evaluations before judging.",
    ),
    min_cases: int = typer.Option(
        20,
        "--min-cases",
        min=0,
        help="Minimum number of evaluation cases to retain.",
    ),
    max_iters: int = typer.Option(
        3,
        "--max-iters",
        min=0,
        help="Maximum optimizer iterations.",
    ),
    judge_llm: bool = typer.Option(
        True,
        "--judge-llm/--no-judge-llm",
        help="Use LLM grounding checks during optimizer iterations.",
    ),
    max_llm_calls: int | None = typer.Option(
        None,
        "--max-llm-calls",
        min=1,
        help="Maximum Ollama requests for this factory run.",
    ),
    max_runtime_minutes: float | None = typer.Option(
        None,
        "--max-runtime-minutes",
        min=0.01,
        help="Maximum elapsed factory runtime in minutes.",
    ),
    max_tokens: int | None = typer.Option(
        None,
        "--max-tokens",
        min=1,
        help="Maximum measured/estimated total tokens for this run.",
    ),
    request_timeout: float = typer.Option(
        config.REQUEST_TIMEOUT_SECONDS,
        "--request-timeout",
        min=0.1,
        help="Transport timeout for each Ollama request in seconds.",
    ),
) -> None:
    """Run all factory stages and write artifacts under the requested run directory."""
    result = pipeline.run_factory(
        brief=brief,
        docs_dir=docs,
        out_dir=out,
        interactive=interactive,
        min_cases=min_cases,
        max_iters=max_iters,
        judge_llm=judge_llm,
        max_llm_calls=max_llm_calls,
        max_runtime_minutes=max_runtime_minutes,
        max_tokens=max_tokens,
        request_timeout=request_timeout,
        human_checkpoint=human_checkpoint,
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("judge-selftest")
def judge_selftest_command(
    use_llm: bool = typer.Option(
        False,
        "--llm/--deterministic",
        help="Use LLM-grounded checks instead of deterministic judging.",
    ),
) -> None:
    """Run the synthetic reliability suite against the production judge."""
    result = judge_selftest.run_selftest(use_llm=use_llm)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command()
def chat(
    run: str = typer.Option(..., "--run", help="Factory run directory."),
    docs: str = typer.Option(..., "--docs", help="Directory containing source documents."),
) -> None:
    """Start a chat using the agent definition saved by a factory run."""
    agent_path = Path(run) / "agent.json"
    if not agent_path.is_file():
        raise typer.BadParameter(f"Agent definition not found: {agent_path}")

    agent = load_agent(str(agent_path), docs)
    history: list[dict[str, Any]] = []
    while True:
        question = typer.prompt("You")
        if question.strip().casefold() == "exit":
            break
        response = agent.answer(question, history)
        typer.echo(response.answer)
        if response.sources:
            typer.echo(f"Sources: {', '.join(response.sources)}")
        if response.refused:
            typer.echo("REFUSED")
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": response.answer})
