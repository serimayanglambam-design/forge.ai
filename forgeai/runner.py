"""Generic retrieval-augmented chat runner."""

import json
import re
from pathlib import Path
from typing import Any

import ollama
import typer
from pydantic import BaseModel, Field

from forgeai import config
from forgeai.llm import BudgetExceeded
from forgeai.loader import Chunk, chunk, load_folder
from forgeai.retrieval import Retriever
from forgeai.schemas import AgentDefinition
from forgeai.tools import TOOLS, ToolSpec
from forgeai.tools.csv_lookup import set_docs_dir


def _extract_cited_sources(answer: str, retrieved_doc_ids: list[str]) -> list[str]:
    retrieved_names = {
        doc_id.casefold(): doc_id for doc_id in retrieved_doc_ids
    }
    sources: list[str] = []
    seen: set[str] = set()
    for bracket_content in re.findall(r"\[([^\[\]]+)\]", answer):
        content = re.sub(
            r"^\s*(?:doc_id|source)\s*:\s*",
            "",
            bracket_content,
            flags=re.IGNORECASE,
        )
        for citation in re.split(r"[,;]", content):
            citation = re.sub(
                r"^\s*(?:doc_id|source)\s*:\s*",
                "",
                citation,
                flags=re.IGNORECASE,
            ).strip()
            doc_id = retrieved_names.get(citation.casefold())
            if doc_id is not None and doc_id not in seen:
                seen.add(doc_id)
                sources.append(doc_id)
    return sources


def _filter_unverified_citations(answer: str, available_doc_ids: list[str]) -> str:
    available_names = {
        doc_id.casefold(): doc_id for doc_id in available_doc_ids
    }

    def replace_citation(match: re.Match[str]) -> str:
        content = match.group(1).strip()
        parts = re.split(r"[,;]", content)
        valid_parts: list[str] = []
        explicit_citation = False
        filename_citation = False
        for part in parts:
            citation = re.sub(
                r"^\s*(?:doc_id|source)\s*:\s*",
                "",
                part,
                flags=re.IGNORECASE,
            ).strip()
            if citation != part.strip():
                explicit_citation = True
            if Path(citation).suffix:
                filename_citation = True
            source = available_names.get(citation.casefold())
            if source is not None and source not in valid_parts:
                valid_parts.append(source)
        if valid_parts:
            return "[" + ", ".join(valid_parts) + "]"
        if explicit_citation or filename_citation:
            return ""
        return match.group(0)

    return re.sub(r"\[([^\[\]]+)\]", replace_citation, answer)


class AnswerClaim(BaseModel):
    text: str = Field(min_length=1)
    evidence_ids: list[str]


class StructuredAnswer(BaseModel):
    refused: bool
    claims: list[AnswerClaim]


def _evidence_tokens(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text.casefold())


def _claim_supported(claim: str, evidence: str) -> bool:
    # Accept complete extractive statements, not fragments that can drop a qualifier.
    def tokens(text: str) -> list[str]:
        return _evidence_tokens(text.strip().rstrip(".?!"))

    statements = [evidence, *re.split(r"(?<=[.!?])\s+|\n+", evidence)]
    value = tokens(claim)
    return bool(value) and any(value == tokens(statement) for statement in statements)


def _structured_response(raw, evidence, refusal_phrase, chunk_ids, tool_calls):
    issues = []
    sources = []
    rendered = []
    refused = False
    validated_passages = []
    try:
        response = StructuredAnswer.model_validate_json(raw)
        refused = response.refused and not response.claims
        if response.refused and response.claims or not response.refused and not response.claims:
            issues.append({"reason": "invalid_refusal_or_empty_answer"})
        for item in response.claims:
            ids = list(dict.fromkeys(item.evidence_ids))
            if not ids:
                issues.append({"reason": "missing_citation", "claim": item.text})
            names = []
            for evidence_id in ids:
                entry = evidence.get(evidence_id)
                if entry is None:
                    issues.append({"reason": "unknown_evidence_id", "id": evidence_id, "claim": item.text})
                    continue
                name, passage = entry
                if not _claim_supported(item.text, passage):
                    issues.append({"reason": "unsupported_claim", "id": evidence_id, "claim": item.text})
                    continue
                names.append(name)
                validated_passages.append(passage)
            if names and len(names) == len(ids):
                sources.extend(names)
                rendered.append(item.text + " " + " ".join(f"[{name}]" for name in dict.fromkeys(names)))
    except ValueError:
        issues.append({"reason": "invalid_structured_answer"})
    return AgentResponse(
        answer=refusal_phrase if refused else "\n".join(rendered) or "No verifiable answer was returned.",
        sources=list(dict.fromkeys(sources)),
        retrieved_chunk_ids=chunk_ids,
        tool_calls=tool_calls,
        refused=refused,
        evidence_sources=list(dict.fromkeys(name for name, _ in evidence.values())),
        verified_evidence=list(dict.fromkeys(validated_passages)),
        citation_diagnostics={"raw": raw, "issues": issues, "evidence_ids": {
            evidence_id: name for evidence_id, (name, _) in evidence.items()
        }},
    )


class AgentResponse(BaseModel):
    answer: str
    sources: list[str]
    retrieved_chunk_ids: list[str]
    tool_calls: list[dict[str, Any]]
    refused: bool
    evidence_sources: list[str] = Field(default_factory=list)
    verified_evidence: list[str] = Field(default_factory=list)
    citation_diagnostics: dict[str, Any] | None = None


class Agent:
    """Answer user questions from an agent definition and document collection."""

    def __init__(
        self,
        definition: AgentDefinition,
        retriever: Retriever,
        tools: list[ToolSpec],
        temperature: float = 0.0,
    ) -> None:
        self.definition = definition
        self.retriever = retriever
        self.tools = tools
        self.temperature = temperature

    def _system_prompt(self) -> str:
        contract = self.definition.output_contract
        attached_tool_names = {tool.name for tool in self.tools}
        available_sources = sorted(
            {chunk_item.doc_id for chunk_item in self.retriever.chunks}
        )
        instructions = [
            "Follow the output contract exactly.",
        ]
        if "calculator" in attached_tool_names:
            instructions.append(
                "Use the attached calculator for exact arithmetic on explicit "
                "numeric values instead of estimating."
            )
        if "csv_lookup" in attached_tool_names:
            instructions.append(
                "Use csv_lookup for exact CSV values, comparisons, sorting, "
                "counts, and whole-dataset aggregations; do not estimate from "
                "retrieved chunks or preview rows."
            )
        if attached_tool_names.intersection({"calculator", "csv_lookup"}):
            instructions.append(
                "Treat tool results as evidence only when they appear in an "
                "actual tool response. Never invent tool results, values, "
                "matching-row counts, or source filenames. Prefer the "
                "exact_result field for CSV aggregates when present; when "
                "result_is_exact is false, identify the decimal_approximation "
                "as approximate. If a tool reports "
                "an error or missing data, state that limitation."
            )
            if "csv_lookup" in attached_tool_names:
                instructions.append(
                    "Cite only filenames from retrieved passages or successful "
                    "tool results. For tool-derived CSV facts, cite the exact "
                    "source_file value from the successful result in brackets."
                )
        if contract.require_citations:
            instructions.append(
                "Cite sources exactly like [filename.ext], for example "
                "[policy.pdf]. Do not write 'doc_id:' inside the brackets."
            )
            instructions.append(
                "Available source identifiers: "
                f"{json.dumps(available_sources, ensure_ascii=False)}. "
                "Cite only an exact identifier from this list when its supplied "
                "passage supports the claim. Never invent or automatically "
                "attach a source; omit a citation rather than cite unrelated evidence."
            )
        instructions.append(
            "If neither the supplied documents nor successful tool results "
            "support the answer, reply with "
            f"exactly: {contract.refusal_phrase}"
        )
        instructions.append(
            f"Keep the answer under {contract.max_words} words."
        )
        return f"{self.definition.system_prompt.rstrip()}\n\n" + "\n".join(instructions)

    @staticmethod
    def _member(value: object, key: str, default: object = None) -> object:
        if isinstance(value, dict):
            return value.get(key, default)
        return getattr(value, key, default)

    @staticmethod
    def _serializable(value: object) -> object:
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        if isinstance(value, dict):
            return {str(key): Agent._serializable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [Agent._serializable(item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    def _tool_schemas(self) -> list[dict[str, object]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self.tools
        ]

    def _run_tool(self, name: str, arguments: object) -> object:
        tool = next((candidate for candidate in self.tools if candidate.name == name), None)
        if tool is None:
            return {"error": f"Tool '{name}' is not attached to this agent"}
        try:
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be a JSON object")
            return self._serializable(tool.fn(**arguments))
        except Exception as error:
            return {"error": str(error)}

    @staticmethod
    def _message_text(message: object) -> str:
        content = Agent._member(message, "content", "")
        return content if isinstance(content, str) else str(content)

    @staticmethod
    def _message_tool_calls(message: object) -> list[object]:
        tool_calls = Agent._member(message, "tool_calls", [])
        return tool_calls if isinstance(tool_calls, list) else []

    def answer(
        self,
        question: str,
        history: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> AgentResponse:
        results: list[tuple[Chunk, float]] = []
        recorded_tool_calls: list[dict[str, Any]] = []
        tool_source_ids: list[str] = []
        try:
            results = self.retriever.search(question)
            retrieved_chunk_ids = [chunk_item.chunk_id for chunk_item, _ in results]
            retrieved_doc_ids = [chunk_item.doc_id for chunk_item, _ in results]
            structured = self.definition.output_contract.structured_citations or config.STRUCTURED_CITATIONS
            evidence = {
                f"E{index}": (chunk_item.doc_id, chunk_item.text)
                for index, (chunk_item, _) in enumerate(results, 1)
            }
            sources_block = "\n\n".join(
                f"[source: {chunk_item.doc_id}]\n{chunk_item.text}"
                for chunk_item, _ in results
            )
            if structured:
                sources_block = "\n\n".join(
                    f"{key} ({name})\n{passage}" for key, (name, passage) in evidence.items()
                )
            user_content = (
                f"{sources_block}\n\nQuestion: {question}"
                if sources_block
                else question
            )
            messages: list[dict[str, object]] = [
                {"role": "system", "content": self._system_prompt()},
            ]
            messages.extend(dict(item) for item in history or [])
            messages.append({"role": "user", "content": user_content})

            tool_schemas = self._tool_schemas()
            tool_count = 0
            while True:
                request: dict[str, object] = {
                    "model": config.MODEL,
                    "messages": messages,
                    "options": {
                        "temperature": (
                            self.temperature if temperature is None else temperature
                        )
                    },
                }
                if tool_schemas and tool_count < 3:
                    request["tools"] = tool_schemas
                if structured and (not tool_schemas or tool_count >= 3):
                    response = {}
                else:
                    response = ollama.chat(**request)
                assistant_message = self._member(response, "message", response)
                tool_requests = self._message_tool_calls(assistant_message)

                if structured and (not tool_requests or not tool_schemas or tool_count >= 3):
                    final_evidence = "\n\n".join(
                        f"{key} ({name})\n{passage}" for key, (name, passage) in evidence.items()
                    )
                    request.pop("tools", None)
                    request["format"] = StructuredAnswer.model_json_schema()
                    request["messages"] = [*messages, {
                        "role": "user",
                        "content": (
                            "Return the structured answer to the original question. Copy complete "
                            "supporting sentences or complete CSV row entries as individual claims "
                            "and supply their evidence IDs. Do not include filenames in claim text. "
                            "Set refused=true and claims=[] when the request must be refused.\n\n"
                            + final_evidence
                        ),
                    }]
                    response = ollama.chat(**request)
                    raw = self._message_text(self._member(response, "message", response))
                    return _structured_response(
                        raw, evidence, self.definition.output_contract.refusal_phrase,
                        retrieved_chunk_ids, recorded_tool_calls,
                    )

                if not tool_requests or not tool_schemas or tool_count >= 3:
                    answer = self._message_text(assistant_message)
                    break

                allowed_requests = tool_requests[: 3 - tool_count]
                messages.append(
                    {
                        "role": "assistant",
                        "content": self._message_text(assistant_message),
                        "tool_calls": self._serializable(allowed_requests),
                    }
                )
                for tool_request in allowed_requests:
                    function = self._member(tool_request, "function", {})
                    name_value = self._member(function, "name", "")
                    name = name_value if isinstance(name_value, str) else str(name_value)
                    arguments = self._member(function, "arguments", {})
                    result = self._run_tool(name, arguments)
                    if (
                        name == "csv_lookup"
                        and isinstance(result, dict)
                        and "error" not in result
                    ):
                        source_file = result.get("source_file")
                        if (
                            isinstance(source_file, str)
                            and source_file.strip()
                            and source_file not in tool_source_ids
                        ):
                            tool_source_ids.append(source_file)
                        if structured and isinstance(source_file, str) and source_file.strip():
                            rows = result.get("rows", [])
                            if isinstance(rows, list):
                                for row in rows[:20]:
                                    if not isinstance(row, dict) or not row:
                                        continue
                                    line = " | ".join(f"{key}: {value}" for key, value in row.items())
                                    evidence[f"E{len(evidence) + 1}"] = (source_file, line)
                            if "exact_result" in result:
                                query = json.dumps(self._serializable(arguments), ensure_ascii=False, sort_keys=True)
                                line = f"CSV query {query} returned {result['exact_result']}."
                                evidence[f"E{len(evidence) + 1}"] = (source_file, line)
                    recorded_tool_calls.append(
                        {
                            "name": name,
                            "arguments": self._serializable(arguments),
                            "result": self._serializable(result),
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "name": name,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                    tool_count += 1

            available_doc_ids = [*retrieved_doc_ids, *tool_source_ids]
            answer = _filter_unverified_citations(answer, available_doc_ids)
            ordered_sources = _extract_cited_sources(
                answer,
                available_doc_ids,
            )

            refusal_phrase = self.definition.output_contract.refusal_phrase
            return AgentResponse(
                answer=answer,
                sources=ordered_sources,
                retrieved_chunk_ids=retrieved_chunk_ids,
                tool_calls=recorded_tool_calls,
                refused=refusal_phrase.casefold() in answer.casefold(),
                evidence_sources=tool_source_ids,
            )
        except BudgetExceeded:
            raise
        except Exception as error:
            return AgentResponse(
                answer=f"Error: {error}",
                sources=[],
                retrieved_chunk_ids=[chunk_item.chunk_id for chunk_item, _ in results],
                tool_calls=recorded_tool_calls,
                refused=False,
            )


def load_agent(
    def_path: str,
    docs_dir: str,
    temperature: float = 0.0,
) -> Agent:
    """Load an agent definition, its documents, retriever, and configured tools."""
    definition_path = Path(def_path)
    with definition_path.open("r", encoding="utf-8") as definition_file:
        definition = AgentDefinition.model_validate_json(definition_file.read())

    selected_tools: list[ToolSpec] = []
    for tool_name in definition.tools:
        if tool_name not in TOOLS:
            raise ValueError(
                f"Unknown tool '{tool_name}' in agent definition; "
                f"available tools: {', '.join(sorted(TOOLS))}"
            )
        selected_tools.append(TOOLS[tool_name])

    set_docs_dir(docs_dir)
    documents = load_folder(docs_dir)
    chunks = [
        chunk_item
        for document in documents
        for chunk_item in chunk(
            document,
            size=definition.retrieval.chunk_size,
            overlap=definition.retrieval.chunk_overlap,
        )
    ]
    return Agent(
        definition=definition,
        retriever=Retriever(chunks, definition.retrieval),
        tools=selected_tools,
        temperature=temperature,
    )


app = typer.Typer(help="Chat with a document-grounded agent.")


@app.command()
def chat(
    agent: str = typer.Option(..., "--agent", help="Path to the agent JSON definition."),
    docs: str = typer.Option(..., "--docs", help="Directory containing agent documents."),
) -> None:
    """Start an interactive chat loop."""
    loaded_agent = load_agent(agent, docs)
    history: list[dict[str, Any]] = []
    while True:
        question = typer.prompt("You")
        if question.strip().casefold() == "exit":
            break
        response = loaded_agent.answer(question, history)
        typer.echo(response.answer)
        if response.sources:
            typer.echo(f"Sources: {', '.join(response.sources)}")
        if response.refused:
            typer.echo("REFUSED")
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": response.answer})


@app.command()
def ask(
    agent: str = typer.Option(..., "--agent", help="Path to the agent JSON definition."),
    docs: str = typer.Option(..., "--docs", help="Directory containing agent documents."),
    question: str = typer.Option(..., "--question", help="Question to answer."),
) -> None:
    """Answer a single question and print the response as JSON."""
    response = load_agent(agent, docs).answer(question)
    typer.echo(response.model_dump_json())


if __name__ == "__main__":
    app()
