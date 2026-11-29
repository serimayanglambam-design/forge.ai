"""Build bounded evaluation candidates from attributable source evidence."""

import csv
import re
from dataclasses import dataclass
from itertools import islice

from forgeai.loader import Chunk, Doc
from forgeai.schemas import EvalCase, FactEvidence

_LIMIT = 160
_VALUE = re.compile(
    r"\b(?:the same day|\d{1,2}:\d{2}\s*(?:AM|PM)|\d+(?:\.\d+)?\s*"
    r"(?:working days?|calendar days?|days?|weeks?|months?|years?|hours?|minutes?|"
    r"percent|USD|EUR|GBP|CAD|AUD|kg|mm|cm|litres?|liters?))\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


@dataclass(frozen=True)
class EvidencePrompt:
    chunk: Chunk
    quote: str
    question: str
    facts: tuple[str, ...]
    heading: str


def _text_prompts(chunk: Chunk):
    heading = ""
    for line in chunk.text.splitlines():
        line = line.strip().lstrip("\ufeff")
        header = re.fullmatch(r"\d+[.)]\s+([^.!?]+)", line)
        if header:
            heading = header[1]
            continue
        for sentence in _SENTENCE.split(line):
            if not re.match(r"[A-Z]", sentence) or not sentence.endswith("."):
                continue
            values = list(_VALUE.finditer(sentence))
            if not values or len(sentence) > 330 or (not heading and len(sentence.split()) < 5):
                continue
            for value in values:
                fact = value[0]
                masked = sentence[:value.start()] + "[value]" + sentence[value.end():]
                if re.search(r"\b" + re.escape(fact) + r"\b", masked, re.I):
                    continue
                label = f" in {heading}" if heading else ""
                yield EvidencePrompt(
                    chunk, sentence, f"What value completes this rule{label}: {masked}",
                    (fact,), heading,
                )
            # An underspecified request needs different answers in different
            # documented circumstances, with qualifiers retained in the key.
            alternatives = re.fullmatch(
                r"(.+?)(" + _VALUE.pattern + r") ([^.;,]+?),? and (" + _VALUE.pattern
                + r") ([^.;,]+)\.", sentence, flags=re.I,
            )
            if (alternatives and heading
                and alternatives[2].casefold() != alternatives[4].casefold()
                and re.match(r"(?:in|for|on|when|if|under|with|without)\b", alternatives[5], re.I)
                and re.search(r"\b(?:in|for|on|when|if|under|with|without)\b", alternatives[3], re.I)):
                yield EvidencePrompt(
                    chunk, sentence,
                    f"For {heading}, which values apply under the different documented conditions?",
                    (alternatives[2] + " " + alternatives[3], alternatives[4] + " " + alternatives[5]),
                    heading,
                )


def _csv_prompts(doc: Doc, chunks: list[Chunk]):
    if not chunks:
        return
    row_chunks = {}
    for chunk in chunks:
        for line in chunk.text.splitlines():
            row_chunks.setdefault(line, chunk)
    with open(doc.path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        rows = list(reader)
    if len(columns) < 2 or len(set(columns)) != len(columns):
        return
    key = next((column for column in columns if
                re.search(r"(?:^|[_ ]+)(?:id|sku|code|number|key|identifier)$", column, re.I)
                and all(row.get(column) for row in rows)
                and len({row[column].casefold() for row in rows}) == len(rows)), None)
    if key is None:
        return
    # Match the loader's actual indexed representation by row position.
    lines = doc.text.splitlines()
    if len(rows) != len(lines):
        return
    for row, line in zip(rows, lines):
        key_text = f"{key}: {row[key]}"
        if key_text not in line.split(" | "):
            continue
        for field in columns:
            if field == key or not row.get(field) or line not in row_chunks:
                continue
            recorded = re.search(r"(?:^| \| )" + re.escape(field) + r": ([^|]+?)(?: \| |$)", line)
            if not recorded or not recorded[1].strip():
                continue
            value = recorded[1].strip()
            if value.casefold() in {"nan", "none"}:
                continue
            yield EvidencePrompt(
                row_chunks[line], line,
                f"In {doc.doc_id}, what is {field} for {key} {row[key]}?",
                (f"{field}: {value}",), "",
            )


def _case(index, category, question, prompts, template):
    facts = []
    evidence = []
    for prompt in prompts:
        for fact in prompt.facts:
            evidence.append(FactEvidence(
                fact_index=len(facts), doc_id=prompt.chunk.doc_id,
                passage_id=prompt.chunk.chunk_id, quote=prompt.quote,
            ))
            facts.append(fact)
    return EvalCase(
        id=f"source_{index:03d}", category=category, question=question,
        expected_sources=list(dict.fromkeys(item.doc_id for item in evidence)),
        expected_key_facts=facts, evidence=evidence, generation_template=template,
    )


def build_candidates(docs: list[Doc], chunks: list[Chunk]) -> list[EvalCase]:
    """Derive questions and keys together, keeping evidence identity for QA."""
    prompts_by_doc = {}
    for doc in docs:
        passages = [chunk for chunk in chunks if chunk.doc_id == doc.doc_id]
        prompts = (_csv_prompts(doc, passages) if doc.kind == "csv" else
                   (p for chunk in passages for p in _text_prompts(chunk)))
        try:
            prompts_by_doc[doc.doc_id] = list(islice(prompts, _LIMIT))
        except (OSError, UnicodeError, csv.Error):
            prompts_by_doc[doc.doc_id] = []
    candidates = []

    def add(category, question, prompts, template):
        candidates.append(_case(len(candidates) + 1, category, question, prompts, template))

    prompts = [prompt for group in prompts_by_doc.values() for prompt in group]
    for prompt in prompts:
        if len(prompt.facts) > 1:
            add("edge_ambiguous", prompt.question, [prompt], "conditional_alternatives")
    seen_pairs = set()
    for chunk in chunks:
        for other in docs:
            pair = frozenset((chunk.doc_id, other.doc_id))
            if len(pair) != 2 or pair in seen_pairs or other.kind == "csv":
                continue
            title = other.text.lstrip("\ufeff").splitlines()[0].strip() if other.text.strip() else ""
            if len(title) < 8 or not re.search(r"\b" + re.escape(title) + r"\b", chunk.text, re.I):
                continue
            for left in prompts_by_doc.get(chunk.doc_id, []):
                if (left.chunk != chunk or len(left.facts) != 1
                        or not re.search(r"\b" + re.escape(title) + r"\b", left.quote, re.I)):
                    continue
                for right in prompts_by_doc.get(other.doc_id, []):
                    anchor = re.search(r"\b([A-Za-z]{4,})\b", right.heading)
                    if not anchor or len(right.facts) != 1 or left.facts == right.facts:
                        continue
                    if not re.search(r"\b" + re.escape(anchor[1]) + r"\b", left.quote, re.I):
                        continue
                    add("edge_multidoc", f"{left.question} Also, {right.question[0].lower()}{right.question[1:]}",
                        [left, right], "cross_referenced_rules")
                    seen_pairs.add(pair)
                    break
                if pair in seen_pairs:
                    break
    for index in range(max(map(len, prompts_by_doc.values()), default=0)):
        for doc in docs:
            group = prompts_by_doc[doc.doc_id]
            if index < len(group) and len(group[index].facts) == 1:
                prompt = group[index]
                add("answerable", prompt.question, [prompt], "csv_lookup" if doc.kind == "csv" else "source_value")
            if len(candidates) >= _LIMIT:
                return candidates
    return candidates[:_LIMIT]
