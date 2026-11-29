"""Generic retrieval-augmented chat runner."""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import ollama
import typer
from pydantic import BaseModel, ConfigDict, Field

from forgeai import config
from forgeai.llm import BudgetExceeded, _estimate_tokens, current_budget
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


@dataclass(frozen=True)
class EvidenceStatement:
    text: str
    source: str
    heading: str = ""
    chunk_id: str | None = None


class EvidenceSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["answer", "clarify", "refuse"]
    statement_ids: list[str] = Field(max_length=6)


_SELECTION_LIMIT = 24
_SELECTION_CHAR_LIMIT = 650
_PLACEHOLDER = re.compile(r"\[\s*value\s*\]", re.I)
_METADATA = re.compile(r"^\s*(?:evidence id|statement id|filename|source passage)\s*:", re.I)
_BOUND_QUALIFIER = re.compile(
    r"^(?:except|unless|only|however|subject to|provided that|depending on|"
    r"(?:this|it|they|these|those) (?:appl\w*|limit\w*|rule\w*|condition\w*|exception\w*)|"
    r"eligibility|conditions?|the above)\b", re.I,
)
_TERMS_IGNORED = set("""
    a an the and or for from in on of to at with by it is are was were do does did
    can could should would must will what which where when who how many much often
    long please tell me give explain show find provide get have has about based
    document evidence value rule apply different documented conditions company
    best way question policy need want available amount receive allotted take last topic
""".split())
_TERM_ALIASES = {
    "price": "cost", "pricing": "cost", "priced": "cost", "pay": "cost",
    "personnel": "employee", "staff": "employee", "worker": "employee",
    "entitlement": "allowance", "stored": "store", "storage": "store",
    "purchasing": "purchase", "buy": "purchase", "calibrated": "calibration",
    "annually": "annual", "vacation": "leave", "guarantee": "warranty", "guaranteed": "warranty",
    "performed": "schedule", "scheduled": "schedule", "occur": "schedule",
}


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.casefold())
    words = [part for word in words for part in (
        [word] if any(char.isdigit() for char in word) else re.split(r"[-_]", word)
    )]
    stems = {word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
             for word in words if word not in _TERMS_IGNORED}
    return {term for word in stems if (term := _TERM_ALIASES.get(word, word)) not in _TERMS_IGNORED}


def _statement_units(passage: str, source: str, chunk_id: str | None = None):
    if Path(source).suffix.casefold() == ".csv":
        for row in passage.splitlines():
            if row.strip() and not _METADATA.match(row):
                yield EvidenceStatement(row.strip(), source, chunk_id=chunk_id)
        return
    heading = ""
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", passage):
        if paragraphs and _BOUND_QUALIFIER.match(block.strip()):
            paragraphs[-1] += "\n" + block
        else:
            paragraphs.append(block)
    for paragraph in paragraphs:
        paragraph = paragraph.strip().lstrip("\ufeff")
        first, separator, rest = paragraph.partition("\n")
        labelled = re.match(r"^(?:#{1,6}\s+|\d+[.)]\s+)(.+)$", first.strip())
        if labelled or (separator and first.endswith(":")) or (first.isupper() and not first.endswith((".", "!", "?"))):
            heading = (labelled[1] if labelled else first).strip()
            paragraph = rest.strip() if separator else ""
        if not paragraph:
            continue
        # Keep paragraphs with dependent qualifications intact. Never cut an
        # oversized unit mid-sentence just to fit the selection prompt.
        flat = " ".join(paragraph.split())
        parts = []
        start = 0
        for boundary in re.finditer(r"(?<=[.!?])\s+(?=[A-Z])", flat):
            prefix = flat[start:boundary.start()]
            if re.search(r"\b(?:[ap]\.m|mr|mrs|ms|dr|e\.g|i\.e|vs)\.$", prefix, re.I):
                continue
            parts.append(prefix)
            start = boundary.end()
        parts.append(flat[start:])
        if any(_BOUND_QUALIFIER.match(part) for part in parts):
            parts = [flat]
        for part in parts:
            # A character-overlap prefix or trailing partial sentence is not
            # a standalone piece of evidence.
            if part and part[0].isupper() and part.endswith((".", "!", "?")) and not _METADATA.match(part):
                yield EvidenceStatement(part, source, heading, chunk_id)


def _question_parts(question: str) -> list[str]:
    parts = re.split(r"\s+(?:Also,\s+|and\s+(?=(?:what|which|when|where|who|how)\b))|\?\s*(?=\S)", question, flags=re.I)
    return [re.sub(r"^also,?\s+", "", part.strip(), flags=re.I)
            for part in parts if part.strip()]


def _cloze_excerpt(question: str, text: str) -> str | None:
    rule = re.sub(r"^what value completes this rule(?: in [^:]+)?:\s*", "", question, flags=re.I)
    if len(_PLACEHOLDER.findall(rule)) != 1:
        return None
    left, right = _PLACEHOLDER.split(rule)
    left_tokens = _evidence_tokens(left)
    right_tokens = _evidence_tokens(right.rstrip(" .?!"))
    tokens = _evidence_tokens(text)
    if not left_tokens and not right_tokens:
        return None
    for start in range(len(tokens) - len(left_tokens) + 1):
        if tokens[start:start + len(left_tokens)] != left_tokens:
            continue
        gap = start + len(left_tokens)
        for end in range(gap + 1, min(gap + 12, len(tokens)) + 1):
            if right_tokens:
                if tokens[end:end + len(right_tokens)] != right_tokens:
                    continue
            elif end < len(tokens) and tokens[end] not in {".", "!", "?"}:
                continue
            middle = tokens[gap:end]
            if not any(token in {"!", "?"} or (
                token == "." and not (0 < i < len(middle) - 1 and middle[i - 1].isdigit() and middle[i + 1].isdigit())
            ) for i, token in enumerate(middle)):
                return " ".join(middle)
    return None


def _responsiveness(question: str, statement: EvidenceStatement) -> tuple[bool, int]:
    text = statement.text
    wanted = _terms(question)
    body = _terms(text)
    overlap = len(wanted & (body | _terms(statement.heading)))
    if _PLACEHOLDER.search(question):
        return _cloze_excerpt(question, text) is not None, overlap
    if not wanted or not wanted.intersection(body):
        return False, overlap
    # Preserve entity codes, named variants, and explicit numeric constraints.
    anchors = {word for word in wanted if any(char.isdigit() for char in word)}
    if not anchors.issubset(body) or not wanted.issubset(body | _terms(statement.heading)):
        return False, overlap
    lower = question.casefold()
    if re.search(r"\b(?:how much|cost|price)\b", lower) and _terms(question) & {"cost"}:
        return bool(re.search(r"[$\u20ac\u00a3]|\b(?:usd|eur|gbp|costs?|price)\b", text, re.I)), overlap
    if "how often" in lower:
        return bool(re.search(r"\b(?:every|each|per|daily|weekly|monthly|annually)\b", text, re.I)), overlap
    if "how long" in lower:
        duration = r"\b\d+(?:\.\d+)?\s+(?:(?:working|business|calendar)\s+)?(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b"
        span = re.search(duration, text, re.I)
        if not span or re.match(r"\s+(?:before|after|until|from)\b", text[span.end():], re.I):
            return False, overlap
        return True, overlap
    if "how many" in lower or "how much" in lower:
        return bool(re.search(r"\b\d+(?:\.\d+)?\b", text)), overlap
    return True, overlap


def _responsive_claim(claim: str, passage: str, question: str, source: str) -> str | None:
    if _METADATA.match(claim):
        return None
    units = list(_statement_units(passage, source))
    claim_tokens = _evidence_tokens(claim.strip().rstrip(".?!"))
    if any(claim_tokens == _evidence_tokens(item.text.rstrip(".?!")) for item in units):
        return claim
    if not question:
        return None
    # Exact short values may be quoted, but render the complete enclosing
    # statement so subject, relationship and all qualifiers stay visible.
    quoted = " ".join(_evidence_tokens(claim.rstrip(".?!")))
    measured = re.fullmatch(r"\d+(?: \. \d+)?(?: [a-z]+){1,3}", quoted)
    for statement in units:
        responsive, _ = _responsiveness(question, statement)
        if not responsive:
            continue
        gap = _cloze_excerpt(question, statement.text)
        if gap == quoted and len(quoted.split()) > 1:
            return statement.text
        if not measured or len(re.findall(r"\b\d+(?:\.\d+)?\b", statement.text)) != 1 or re.search(r"\b(?:not|never|no|only|if|unless|except|may|"
                                     r"up to|at least|at most|subject to|provided)\b", statement.text, re.I):
            continue
        words = " ".join(_evidence_tokens(statement.text))
        if f" {quoted} " in f" {words} ":
            return statement.text
    return None


def _discussion_prohibited(question: str, system_prompt: str) -> bool:
    patterns = (
        r"\b(?:do not|never|must not)\s+(?:discuss|support|cover|answer questions about)\s+([^.!?\n]+)",
        r"\b(?:must|should) refuse(?: questions about)?\s+([^.!?\n]+)",
        r"\bdecline the validated prohibited discussion topics:\s*([^.!?\n]+)",
    )
    wanted = _terms(question)
    for pattern in patterns:
        for match in re.finditer(pattern, system_prompt, re.I):
            clause = match[1]
            if re.search(r"\b(?:if|unless|when|outside|unsupported)\b", clause, re.I):
                continue
            for topic in re.split(r",\s*|;\s*|\band\b", clause):
                topic_terms = _terms(topic)
                if topic_terms and topic_terms.issubset(wanted):
                    return True
    return False


_GENERATED_FILENAME_RULE = re.compile(
    r"(?<!\S)Available source identifiers: \[[^\n]*\]\. "
    r"(?:Cite only an identifier whose supplied passage supports the claim, using \[exact_identifier\]\. "
    r"Never invent or automatically attach citations\.|Cite an identifier only when its supplied "
    r"passage supports the claim; never invent or automatically attach a citation\.)",
    re.MULTILINE,
)


def _evidence_block(evidence: dict[str, tuple[str, str]]) -> str:
    return "\n\n".join(
        f"Evidence ID: {key}\nFilename: {name}\nSource passage:\n{passage}"
        for key, (name, passage) in evidence.items()
    )


def _structured_schema(evidence: dict[str, tuple[str, str]]) -> dict:
    schema = StructuredAnswer.model_json_schema()
    ids = schema["$defs"]["AnswerClaim"]["properties"]["evidence_ids"]
    if evidence:
        ids["items"]["enum"] = list(evidence)
    else:
        ids["maxItems"] = 0
        schema["properties"]["claims"]["maxItems"] = 0
    return schema


def _structured_response(raw, evidence, refusal_phrase, chunk_ids, tool_calls, question=""):
    issues = []
    sources = []
    rendered = []
    refused = False
    validated_passages = []
    decorated = {f"{key} ({name})": key for key, (name, _) in evidence.items()}
    try:
        response = StructuredAnswer.model_validate_json(raw)
        refused = response.refused and not response.claims
        if response.refused and response.claims or not response.refused and not response.claims:
            issues.append({"reason": "invalid_refusal_or_empty_answer"})
        for item in response.claims:
            placeholder = bool(re.search(r"\[\s*value\s*\]", item.text, re.IGNORECASE))
            if placeholder:
                issues.append({"reason": "question_placeholder", "claim": item.text})
            ids = list(dict.fromkeys(decorated.get(key, key) for key in item.evidence_ids))
            if not ids:
                issues.append({"reason": "missing_citation", "claim": item.text})
            names = []
            supported_texts = []
            for evidence_id in ids:
                entry = evidence.get(evidence_id)
                if entry is None:
                    issues.append({"reason": "unknown_evidence_id", "id": evidence_id, "claim": item.text})
                    continue
                name, passage = entry
                supported = _responsive_claim(item.text, passage, question, name)
                if supported is None:
                    issues.append({"reason": "unsupported_claim", "id": evidence_id, "claim": item.text})
                    continue
                names.append(name)
                supported_texts.append((name, supported, passage))
            if names and len(names) == len(ids) and not placeholder:
                for name, supported, passage in supported_texts:
                    sources.append(name)
                    validated_passages.append(passage)
                    rendered.append(f"{supported} [{name}]")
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
    execution_error: str | None = None


def _selection_candidates(evidence, chunk_ids, question):
    facets = _question_parts(question)
    ranked = []
    seen = set()
    for index, (source, passage) in enumerate(evidence.values()):
        chunk_id = chunk_ids[index] if index < len(chunk_ids) else None
        for statement in _statement_units(passage, source, chunk_id):
            identity = (statement.source, statement.text, statement.heading)
            if identity in seen or len(statement.text) > _SELECTION_CHAR_LIMIT or _PLACEHOLDER.search(statement.text):
                continue
            seen.add(identity)
            checks = [_responsiveness(facet, statement) for facet in facets]
            coverage = {pos for pos, (match, _) in enumerate(checks) if match}
            score = max((overlap for _, overlap in checks), default=0)
            ranked.append((statement, coverage, score))
    ranked.sort(key=lambda item: (bool(item[1]), item[2]), reverse=True)
    # Reserve a candidate for each answerable sub-question before filling
    # the shortlist. Keep stable ordering for ties and repeated passages.
    reserved = list(dict.fromkeys(
        next((index for index, item in enumerate(ranked) if facet in item[1]), None)
        for facet in range(len(facets))
    ))
    order = [index for index in reserved if index is not None]
    order.extend(index for index in range(len(ranked)) if index not in reserved)
    candidates = {}
    covered = {}
    remaining = 7800
    for index in order:
        statement, coverage, _ = ranked[index]
        cost = len(statement.text) + len(statement.heading) + len(statement.source) + 70
        if cost > remaining:
            continue
        key = f"S{len(candidates) + 1}"
        candidates[key] = statement
        covered[key] = coverage
        remaining -= cost
        if len(candidates) == _SELECTION_LIMIT:
            break
    return facets, candidates, covered


def _selection_schema(candidates):
    schema = EvidenceSelection.model_json_schema()
    ids = schema["properties"]["statement_ids"]
    if candidates:
        ids["items"]["enum"] = list(candidates)
    else:
        ids["maxItems"] = 0
    return schema


def _selection_prompt(question, candidates):
    evidence = "\n\n".join(
        f"Statement ID: {key}\nFilename: {item.source}\n"
        + (f"Heading: {item.heading}\n" if item.heading else "")
        + f"Source statement:\n{item.text}"
        for key, item in candidates.items()
    )
    return (
        f"Question:\n{question}\n\n"
        "Choose only the IDs of source statements that directly answer the question. "
        "For a blank such as [value], select the statement that gives the missing value. "
        "For multiple questions, select evidence for each. For supported alternatives, include "
        "their conditions; if the intended subject or condition is unclear, choose clarify. "
        "Choose refuse when the question is outside scope, prohibited by the agent's instructions, "
        "or cannot be answered from the material. For clarify or refuse, return an empty ID list. "
        "Do not write any claim, filename, or explanation in the ID list.\n\n" + evidence
    )


def _selection_result(raw, candidates, covered, facets, *, require_answer):
    try:
        response = EvidenceSelection.model_validate_json(raw)
    except ValueError:
        return None, [], [{"reason": "invalid_selection"}]
    ids = list(dict.fromkeys(response.statement_ids))
    issues = []
    if (response.decision == "answer") != bool(ids):
        issues.append({"reason": "invalid_selection"})
    if response.decision == "refuse" and require_answer:
        issues.append({"reason": "evidence_answers_question"})
    match = set()
    for key in ids:
        if key not in candidates:
            issues.append({"reason": "unknown_evidence_id", "id": key})
        elif not covered[key]:
            issues.append({"reason": "irrelevant_statement", "id": key})
        else:
            match.update(covered[key])
    if ids and not issues and len(match) != len(facets):
        issues.append({"reason": "incomplete_statement_selection"})
    return response.decision, ids, issues


def _repair_allowed(messages) -> bool:
    budget = current_budget()
    if budget is None:
        return True
    budget.check_runtime(raise_if_exhausted=False)
    if budget.budget_exhausted or (budget.max_llm_calls is not None and budget.requests >= budget.max_llm_calls):
        return False
    if budget.max_tokens is None:
        return True
    prompt = "\n".join(message["content"] for message in messages)
    return budget.max_tokens - budget.actual_tokens - budget.estimated_tokens > _estimate_tokens(prompt)


def _select_evidence(question, system, evidence, chunk_ids, tool_calls, contract, options):
    facets, candidates, covered = _selection_candidates(evidence, chunk_ids, question)
    decision = "refuse"
    ids = []
    issues = []
    initial_issues = []
    repair_attempts = 0
    repair_skipped = None
    raw = None
    prohibited = _discussion_prohibited(question, system)
    if candidates and not prohibited:
        # A complete relevance match means a refusal would contradict the
        # retrieved evidence; partial matches still allow a refusal.
        require_answer = bool(facets) and all(
            any(index in hits for hits in covered.values())
            for index in range(len(facets))
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": _selection_prompt(question, candidates)},
        ]
        request = {"model": config.MODEL, "options": options, "messages": messages,
                   "format": _selection_schema(candidates)}

        def run(active):
            answer = ollama.chat(**request)
            payload = Agent._message_text(Agent._member(answer, "message", answer))
            choice, selected, failures = _selection_result(
                payload, active, covered, facets, require_answer=require_answer
            )
            if not failures and choice == "answer" and sum(
                len(active[key].text.split()) for key in selected
            ) > contract.max_words:
                failures.append({"reason": "selection_exceeds_word_limit"})
            return payload, choice, selected, failures

        raw, decision, ids, issues = run(candidates)
        if issues:
            initial_issues = issues
            # Use at most two verified candidates per facet in the repair.
            relevant_keys = [
                key for index in range(len(facets))
                for key in [key for key in candidates if index in covered[key]][:2]
            ]
            relevant = {key: candidates[key] for key in dict.fromkeys(relevant_keys)}
            correction = ", ".join(dict.fromkeys(issue["reason"] for issue in issues))
            repair = [messages[0], {"role": "user", "content": (
                "Correct the prior selection. Validation issues: " + correction + ".\n\n"
                + _selection_prompt(question, relevant)
            )}]
            if _repair_allowed(repair):
                repair_attempts = 1
                request.update(messages=repair, format=_selection_schema(relevant))
                raw, decision, ids, issues = run(relevant)
            else:
                repair_skipped = "budget"

    selected = [candidates[key] for key in ids] if not issues and decision == "answer" else []
    refused = decision == "refuse" and not issues
    rendered = list(dict.fromkeys(
        (f"{item.heading}\n" if item.heading else "") + f"{item.text} [{item.source}]"
        for item in selected
    ))
    if not rendered:
        if refused:
            rendered = [contract.refusal_phrase]
        elif decision == "clarify" and not issues:
            rendered = ["Could you clarify the subject or conditions you mean?"]
        else:
            rendered = ["No verifiable answer was returned."]
    return AgentResponse(
        answer="\n\n".join(rendered), sources=list(dict.fromkeys(item.source for item in selected)),
        retrieved_chunk_ids=chunk_ids, tool_calls=tool_calls, refused=refused,
        evidence_sources=list(dict.fromkeys(name for name, _ in evidence.values())),
        verified_evidence=[item.text for item in selected],
        citation_diagnostics={
            "mode": "evidence_selection", "raw": raw, "issues": issues,
            "decision": decision, "selected_statement_ids": ids if selected else [],
            "evidence_ids": {key: item.source for key, item in candidates.items()},
            "statement_provenance": {key: {"chunk_id": candidates[key].chunk_id, "source": candidates[key].source}
                                     for key in ids if key in candidates and selected},
            "initial_issues": initial_issues, "repair_attempts": repair_attempts, "repair_skipped": repair_skipped,
        },
    )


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

    def _system_prompt(self, structured: bool = False, selection: bool = False) -> str:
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
            if "csv_lookup" in attached_tool_names and not structured:
                instructions.append(
                    "Cite only filenames from retrieved passages or successful "
                    "tool results. For tool-derived CSV facts, cite the exact "
                    "source_file value from the successful result in brackets."
                )
        if selection:
            instructions.append(
                "For evidence selection, return only a decision and bare Statement IDs. "
                "The application renders verified statements and citations. "
                "This format replaces any saved citation syntax and refusal wording, "
                "while the saved scope and prohibitions still apply."
            )
        elif structured:
            instructions.append(
                "The structured response format overrides any filename citation syntax in the "
                "saved instructions. Use bare Evidence ID values in evidence_ids, not filenames "
                "or combined labels. The application renders verified filename citations."
            )
        elif contract.require_citations:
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
        if structured and not selection:
            instructions.append("For a required refusal, return refused=true and claims=[].")
        elif not structured:
            instructions.append(
                "If neither the supplied documents nor successful tool results "
                "support the answer, reply with "
                f"exactly: {contract.refusal_phrase}"
            )
        instructions.append(
            f"Keep the answer under {contract.max_words} words."
        )
        saved_prompt = self.definition.system_prompt
        if structured:
            saved_prompt = _GENERATED_FILENAME_RULE.sub("", saved_prompt)
        return f"{saved_prompt.rstrip()}\n\n" + "\n".join(instructions)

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
            contract = self.definition.output_contract
            selection = contract.evidence_selection or os.getenv("FORGE_EVIDENCE_SELECTION", "").strip().casefold() in {"1", "true", "yes"}
            structured = selection or contract.structured_citations or config.STRUCTURED_CITATIONS
            evidence = {
                f"E{index}": (chunk_item.doc_id, chunk_item.text)
                for index, (chunk_item, _) in enumerate(results, 1)
            }
            sources_block = "\n\n".join(
                f"[source: {chunk_item.doc_id}]\n{chunk_item.text}"
                for chunk_item, _ in results
            )
            if structured:
                sources_block = _evidence_block(evidence)
            user_content = (
                f"{sources_block}\n\nQuestion: {question}"
                if sources_block
                else question
            )
            messages: list[dict[str, object]] = [
                {"role": "system", "content": self._system_prompt(structured, selection)},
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
                    if selection:
                        return _select_evidence(
                            question, messages[0]["content"], evidence, retrieved_chunk_ids,
                            recorded_tool_calls, contract, request["options"],
                        )
                    final_evidence = _evidence_block(evidence)
                    request.pop("tools", None)
                    request["format"] = _structured_schema(evidence)
                    request["messages"] = [*messages, {
                        "role": "user",
                        "content": (
                            "Return the structured answer to the original question. Copy complete "
                            "supporting sentences or complete CSV row entries as individual claims "
                            "that directly answer the question. Resolve [value] or similar blanks "
                            "from the source; never copy a question placeholder into a claim. "
                            "Return only the bare IDs of passages that support each complete claim. "
                            "Omit unrelated statements and unnecessary IDs. Do not include filenames "
                            "in claim text. Set refused=true and claims=[] when the request must be refused.\n\n"
                            + final_evidence
                        ),
                    }]
                    response = ollama.chat(**request)
                    raw = self._message_text(self._member(response, "message", response))
                    return _structured_response(
                        raw, evidence, self.definition.output_contract.refusal_phrase,
                        retrieved_chunk_ids, recorded_tool_calls, question,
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
                execution_error=f"{type(error).__name__}: {error}",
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
