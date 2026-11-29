"""Deterministic and LLM-assisted evaluation of assistant responses."""

import logging
import queue
import re
import threading
import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Callable, Literal, TypeVar, cast

from forgeai.evalqa import normalize_expected_fact
from forgeai.loader import Chunk
from forgeai.llm import call_json
from forgeai.runner import Agent, AgentResponse
from forgeai.schemas import EvalCase, GroundedVerdict, JudgedCase

logger = logging.getLogger(__name__)
JUDGE_TIMEOUT_SECONDS = 120
_T = TypeVar("_T")

FailureCategory = Literal[
    "retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"
]
_CITATION_PATTERN = re.compile(r"\[[^\]]*\]")
_TIME_ATOM = r"(?:[01]?\d|2[0-3])(?::[0-5]\d)?\s*(?:a\.?m\.?|p\.?m\.?)?"
_TIME_RANGE_PATTERN = re.compile(
    rf"(?<![\w:])({_TIME_ATOM})\s*(?:to|until|through|[–—-])\s*"
    rf"({_TIME_ATOM})(?![\w])",
    re.IGNORECASE,
)
_TIME_CONTEXT_TOKENS = frozenset({"hour", "minute", "second", "time"})
_NUMBER_PATTERN = re.compile(
    r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?!\w|\.\d|,\d)"
)
_IDENTIFIER_PATTERN = re.compile(r"\b[A-Za-z][A-Za-z0-9]*-[A-Za-z0-9-]+\b")
_WORD_NUMBER_PATTERN = re.compile(r"[a-z]+", re.IGNORECASE)
_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALE_WORDS = {"hundred": 100, "thousand": 1_000, "million": 1_000_000}
_TOKEN_ALIASES: dict[str, tuple[str, ...]] = {
    "amt": ("amount",),
    "cost": ("price",),
    "costs": ("price",),
    "desc": ("description",),
    "max": ("maximum",),
    "min": ("minimum",),
    "moq": ("minimum", "order", "quantity"),
    "pct": ("percent",),
    "qty": ("quantity",),
    "hrs": ("hour",),
    "mins": ("minute",),
    "secs": ("second",),
}
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "in", "is", "it", "of", "on", "or", "that", "the",
        "their", "this", "to", "was", "were", "with",
    }
)
_GENERIC_CAPITALIZED = frozenset(
    {
        "a", "an", "and", "days", "description", "each", "maximum",
        "minimum", "order", "payment", "price", "quantity", "stock",
        "supplier", "the", "time", "total", "unit", "value",
    }
)
_CURRENCY_CODES = frozenset(
    {"AUD", "CAD", "CHF", "CNY", "EUR", "GBP", "INR", "JPY", "NZD", "USD"}
)
_UNIT_ALIASES: dict[str, tuple[str, Decimal]] = {
    "inch": ("length", Decimal("0.0254")),
    "inches": ("length", Decimal("0.0254")),
    "in": ("length", Decimal("0.0254")),
    "foot": ("length", Decimal("0.3048")),
    "feet": ("length", Decimal("0.3048")),
    "ft": ("length", Decimal("0.3048")),
    "yard": ("length", Decimal("0.9144")),
    "yards": ("length", Decimal("0.9144")),
    "yd": ("length", Decimal("0.9144")),
    "mile": ("length", Decimal("1609.344")),
    "miles": ("length", Decimal("1609.344")),
    "mi": ("length", Decimal("1609.344")),
    "millimeter": ("length", Decimal("0.001")),
    "millimeters": ("length", Decimal("0.001")),
    "mm": ("length", Decimal("0.001")),
    "centimeter": ("length", Decimal("0.01")),
    "centimeters": ("length", Decimal("0.01")),
    "cm": ("length", Decimal("0.01")),
    "meter": ("length", Decimal("1")),
    "meters": ("length", Decimal("1")),
    "metre": ("length", Decimal("1")),
    "metres": ("length", Decimal("1")),
    "m": ("length", Decimal("1")),
    "kilometer": ("length", Decimal("1000")),
    "kilometers": ("length", Decimal("1000")),
    "kilometre": ("length", Decimal("1000")),
    "kilometres": ("length", Decimal("1000")),
    "km": ("length", Decimal("1000")),
    "gram": ("mass", Decimal("1")),
    "grams": ("mass", Decimal("1")),
    "g": ("mass", Decimal("1")),
    "kilogram": ("mass", Decimal("1000")),
    "kilograms": ("mass", Decimal("1000")),
    "kg": ("mass", Decimal("1000")),
    "milligram": ("mass", Decimal("0.001")),
    "milligrams": ("mass", Decimal("0.001")),
    "mg": ("mass", Decimal("0.001")),
    "pound": ("mass", Decimal("453.59237")),
    "pounds": ("mass", Decimal("453.59237")),
    "lb": ("mass", Decimal("453.59237")),
    "lbs": ("mass", Decimal("453.59237")),
    "ounce": ("mass", Decimal("28.349523125")),
    "ounces": ("mass", Decimal("28.349523125")),
    "oz": ("mass", Decimal("28.349523125")),
    "milliliter": ("volume", Decimal("1")),
    "milliliters": ("volume", Decimal("1")),
    "millilitre": ("volume", Decimal("1")),
    "millilitres": ("volume", Decimal("1")),
    "ml": ("volume", Decimal("1")),
    "liter": ("volume", Decimal("1000")),
    "liters": ("volume", Decimal("1000")),
    "litre": ("volume", Decimal("1000")),
    "litres": ("volume", Decimal("1000")),
    "l": ("volume", Decimal("1000")),
    "second": ("time", Decimal("1")),
    "seconds": ("time", Decimal("1")),
    "sec": ("time", Decimal("1")),
    "s": ("time", Decimal("1")),
    "minute": ("time", Decimal("60")),
    "minutes": ("time", Decimal("60")),
    "min": ("time", Decimal("60")),
    "hour": ("time", Decimal("3600")),
    "hours": ("time", Decimal("3600")),
    "hr": ("time", Decimal("3600")),
    "day": ("time", Decimal("86400")),
    "days": ("time", Decimal("86400")),
    "week": ("time", Decimal("604800")),
    "weeks": ("time", Decimal("604800")),
    "month": ("month", Decimal("1")),
    "months": ("month", Decimal("1")),
    "year": ("year", Decimal("1")),
    "years": ("year", Decimal("1")),
}
_FIELD_UNIT_TOKENS = frozenset(_UNIT_ALIASES) | {
    "usd", "cad", "eur", "gbp", "aud", "nzd", "jpy", "cny", "chf",
    "inr", "percent", "percentage", "pct",
}
_PERCENT_FIELD_TOKENS = frozenset({"percent", "percentage", "pct", "rate"})
_FIELD_CUE_TOKENS = frozenset(
    {
        "amount", "balance", "charge", "count", "cost", "date", "day",
        "delivery", "discount", "duration", "fee", "height", "length",
        "lead", "mass", "maximum", "minimum", "number", "order", "payment",
        "percent", "price", "quantity", "rate", "size", "stock", "tax",
        "time", "total", "unit", "volume", "weight", "width", "year",
    }
)
_META_EXPLANATION_PATTERN = re.compile(
    r"^\s*(?:this|that)\s+"
    r"(?:repeats?|restates?|summarizes?|rephrases?)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Quantity:
    value: Decimal
    start: int
    end: int
    unit: str | None = None
    currency: str | None = None


FactMatch = Literal["match", "mismatch", "uncertain"]


@dataclass(frozen=True)
class AnswerAttempt:
    response: AgentResponse | None
    error: Exception | None = None
    elapsed_seconds: float = 0.0


def _with_timeout(operation: Callable[[], _T]) -> _T:
    """Run a potentially blocking model call with a hard caller-side timeout."""
    completed: queue.Queue[tuple[bool, _T | Exception]] = queue.Queue(maxsize=1)

    def run() -> None:
        try:
            completed.put((True, operation()))
        except Exception as error:
            completed.put((False, error))

    threading.Thread(target=run, daemon=True).start()
    try:
        succeeded, result = completed.get(timeout=JUDGE_TIMEOUT_SECONDS)
    except queue.Empty as error:
        raise TimeoutError("operation exceeded the judge timeout") from error
    if not succeeded:
        if isinstance(result, Exception):
            raise result
        raise RuntimeError("Timed operation failed without an exception")
    return cast(_T, result)


def _is_timeout(error: Exception) -> bool:
    return (
        isinstance(error, TimeoutError)
        or "timeout" in type(error).__name__.casefold()
        or "timed out" in str(error).casefold()
    )


def _normalize(text: str) -> str:
    without_punctuation = "".join(
        character.lower()
        if character.isalnum() or character.isspace() or character == "."
        else " "
        for character in text
    )
    return re.sub(r"\s+", " ", without_punctuation).strip()


def _canonical_token(token: str) -> str:
    value = token.casefold()
    if value in _TOKEN_ALIASES:
        return " ".join(_TOKEN_ALIASES[value])
    if len(value) > 4 and value.endswith("ies"):
        return value[:-3] + "y"
    if len(value) > 4 and value.endswith(("ches", "shes", "xes", "zes")):
        return value[:-2]
    if len(value) > 3 and value.endswith("s") and not value.endswith("ss"):
        return value[:-1]
    return value


def _tokens(text: str) -> list[str]:
    tokens: list[str] = []
    separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    for raw_token in re.findall(r"[a-z0-9]+", separated.casefold()):
        tokens.extend(_canonical_token(raw_token).split())
    return tokens


def _parse_number_words(words: list[str]) -> tuple[Decimal, int] | None:
    if not words or words[0] not in _NUMBER_WORDS:
        return None

    total = 0
    group = 0
    consumed = 0
    for word in words:
        if word in _NUMBER_WORDS:
            group += _NUMBER_WORDS[word]
        elif word == "hundred":
            group = max(group, 1) * 100
        elif word in {"thousand", "million"}:
            scale = _SCALE_WORDS[word]
            total += max(group, 1) * scale
            group = 0
        elif word == "and" and consumed:
            consumed += 1
            continue
        else:
            break
        consumed += 1

    if not consumed:
        return None
    return Decimal(total + group), consumed


def _currency_in_window(text: str, start: int, end: int) -> str | None:
    window = text[max(0, start - 12) : min(len(text), end + 16)]
    codes = {
        code.upper()
        for code in re.findall(
            r"\b(?:AUD|CAD|CHF|CNY|EUR|GBP|INR|JPY|NZD|USD)\b",
            window,
            flags=re.IGNORECASE,
        )
    }
    if codes:
        return next(iter(codes)) if len(codes) == 1 else "AMBIGUOUS"
    if "€" in window:
        return "EUR"
    if "£" in window:
        return "GBP"
    if "$" in window or re.search(r"\bdollars?\b", window, re.IGNORECASE):
        return "AMBIGUOUS"
    if "¥" in window:
        return "AMBIGUOUS"
    return None


def _unit_in_window(text: str, start: int, end: int) -> str | None:
    window_start = max(0, start - 8)
    window_end = min(len(text), end + 16)
    window = text[window_start:window_end].casefold()
    candidates: list[tuple[int, str]] = []
    for unit in _UNIT_ALIASES:
        for match in re.finditer(
            rf"(?<![a-z]){re.escape(unit)}(?![a-z])",
            window,
        ):
            absolute_start = window_start + match.start()
            absolute_end = window_start + match.end()
            if unit == "in" and (
                absolute_start < end or absolute_start - end > 1
            ):
                continue
            distance = (
                start - absolute_end
                if absolute_end <= start
                else absolute_start - end
                if absolute_start >= end
                else 0
            )
            if distance <= 12:
                candidates.append((distance, unit))
    for match in re.finditer(r"(?:%|\bpercent(?:age)?\b)", window):
        absolute_start = window_start + match.start()
        absolute_end = window_start + match.end()
        distance = (
            start - absolute_end
            if absolute_end <= start
            else absolute_start - end
            if absolute_start >= end
            else 0
        )
        if distance <= 12:
            candidates.append((distance, "percent"))
    return min(candidates, default=(0, None))[1]


def _extract_quantities(text: str) -> list[_Quantity]:
    def preserve_number_word_identifier(match: re.Match[str]) -> str:
        words = [
            word.casefold()
            for word in re.findall(r"[a-z]+", match.group(), re.IGNORECASE)
        ]
        parsed = _parse_number_words(words)
        if parsed is not None and parsed[1] == len(words):
            return match.group()
        return " " * len(match.group())

    searchable = _IDENTIFIER_PATTERN.sub(
        preserve_number_word_identifier,
        _CITATION_PATTERN.sub(lambda match: " " * len(match.group()), text),
    )
    mentions: list[tuple[Decimal, int, int]] = []
    for match in _NUMBER_PATTERN.finditer(searchable):
        value_text = match.group().replace(",", "")
        value = Decimal(value_text)
        if (
            match.start() > 0
            and searchable[match.start() - 1] in {"-", "\N{MINUS SIGN}"}
            and (
                match.start() < 2
                or not searchable[match.start() - 2].isdigit()
            )
        ):
            value = -value
        mentions.append((value, match.start(), match.end()))

    word_matches = list(_WORD_NUMBER_PATTERN.finditer(searchable))
    for index, match in enumerate(word_matches):
        if not (
            match.group().casefold() in _NUMBER_WORDS
            or match.group().casefold() in _SCALE_WORDS
        ):
            continue
        words: list[str] = []
        end_index = index
        for candidate_index in range(index, len(word_matches)):
            candidate = word_matches[candidate_index]
            if words and not re.fullmatch(
                r"[\s-]*",
                searchable[word_matches[end_index].end() : candidate.start()],
            ):
                break
            words.append(candidate.group().casefold())
            end_index = candidate_index
        parsed = _parse_number_words(words)
        if parsed is None:
            continue
        value, consumed = parsed
        final_match = word_matches[index + consumed - 1]
        start = match.start()
        end = final_match.end()
        if any(start < numeric_end and end > numeric_start
               for _, numeric_start, numeric_end in mentions):
            continue
        mentions.append((value, start, end))

    quantities: list[_Quantity] = []
    for value, start, end in sorted(mentions, key=lambda mention: mention[1]):
        quantities.append(
            _Quantity(
                value=value,
                start=start,
                end=end,
                unit=_unit_in_window(text, start, end),
                currency=_currency_in_window(text, start, end),
            )
        )
    return quantities


def _field_tokens(field: str) -> list[str]:
    return [
        token
        for token in _tokens(field)
        if token not in _STOPWORDS
        or token in _UNIT_ALIASES
        or token.upper() in _CURRENCY_CODES
        or token in _PERCENT_FIELD_TOKENS
    ]


def _field_match_tokens(field_tokens: list[str]) -> list[str]:
    return [
        token
        for token in field_tokens
        if token not in _FIELD_UNIT_TOKENS
        and token.upper() not in _CURRENCY_CODES
        and token not in _PERCENT_FIELD_TOKENS
    ]


def _context_tokens(text: str, quantities: list[_Quantity]) -> set[str]:
    remaining = list(text)
    for quantity in quantities:
        for index in range(quantity.start, min(quantity.end, len(remaining))):
            remaining[index] = " "
    words = _tokens("".join(remaining))
    return {
        token
        for token in words
        if token not in _STOPWORDS
        and token not in _FIELD_UNIT_TOKENS
        and token not in _NUMBER_WORDS
        and token not in _SCALE_WORDS
    }


def _entity_tokens(text: str) -> set[str]:
    entities: set[str] = set()
    for match in re.finditer(r"\b[A-Z][A-Za-z0-9]*\b", text):
        token = match.group().casefold()
        if (
            token not in _GENERIC_CAPITALIZED
            and token.upper() not in _CURRENCY_CODES
            and token not in _FIELD_UNIT_TOKENS
            and token not in _NUMBER_WORDS
            and token not in _SCALE_WORDS
        ):
            entities.add(token)
    return entities


def _split_statements(text: str) -> list[str]:
    return [
        statement.strip()
        for statement in re.split(
            r"(?:[;\r\n]+|(?<=[.!?])\s+|,\s+(?:and|but|while|whereas)\s+)",
            text,
        )
        if statement.strip()
    ]


def _claim_context_tokens(statement: str) -> set[str]:
    without_citations = _CITATION_PATTERN.sub(" ", statement)
    quantities = _extract_quantities(without_citations)
    return _context_tokens(without_citations, quantities)


def _uncertain_claims(answer: str, retrieved_chunks: list[Chunk]) -> list[str]:
    evidence_tokens = [
        _claim_context_tokens(evidence_statement)
        for chunk_item in retrieved_chunks
        for evidence_statement in _split_statements(chunk_item.text)
    ]
    uncertain: list[str] = []
    for statement in _split_statements(answer):
        if _META_EXPLANATION_PATTERN.match(statement):
            continue
        claim_tokens = _claim_context_tokens(statement)
        if not claim_tokens:
            continue
        best_overlap = max(
            (
                len(claim_tokens.intersection(source_tokens))
                / len(claim_tokens)
                for source_tokens in evidence_tokens
            ),
            default=0.0,
        )
        if best_overlap < 0.6:
            uncertain.append(statement)
    return uncertain


def _citation_labels(answer: str) -> list[str]:
    labels: list[str] = []
    for match in _CITATION_PATTERN.finditer(answer):
        for citation in re.split(r"[,;]", match.group()[1:-1]):
            label = re.sub(
                r"^\s*(?:doc_id|source)\s*:\s*",
                "",
                citation,
                flags=re.IGNORECASE,
            ).strip()
            if label:
                labels.append(label)
    return labels


def _local_field_match(
    statement: str,
    quantity: _Quantity,
    required_tokens: list[str],
) -> bool:
    if not required_tokens:
        return True
    raw_tokens = list(re.finditer(r"[a-z0-9]+", statement.casefold()))
    quantity_index = sum(token.end() <= quantity.start for token in raw_tokens)
    expanded: list[str] = []
    expanded_quantity_index = 0
    for index, token in enumerate(raw_tokens):
        if index < quantity_index:
            expanded_quantity_index += len(
                _canonical_token(token.group()).split()
            )
        expanded.extend(_canonical_token(token.group()).split())
    local_tokens = set(
        expanded[max(0, expanded_quantity_index - 6) : expanded_quantity_index + 7]
    )
    return set(required_tokens).issubset(local_tokens)


def _nearest_field_context(
    statement: str,
    quantity: _Quantity,
    required_tokens: set[str],
    required_sequence: list[str] | None = None,
) -> bool:
    if not required_tokens:
        return True
    raw_tokens = list(re.finditer(r"[a-z0-9]+", statement.casefold()))
    words: list[str] = []
    quantity_index = 0
    for token in raw_tokens:
        if token.end() <= quantity.start:
            quantity_index += len(_canonical_token(token.group()).split())
        words.extend(_canonical_token(token.group()).split())
    context_positions = [
        index for index, word in enumerate(words) if word in required_tokens
    ]
    if required_sequence:
        sequence_positions = [
            index
            for index in range(len(words) - len(required_sequence) + 1)
            if words[index : index + len(required_sequence)] == required_sequence
        ]
        if sequence_positions:
            context_positions = [
                position
                for start in sequence_positions
                for position in range(start, start + len(required_sequence))
            ]
    if not context_positions:
        return False
    context_distance = min(abs(index - quantity_index) for index in context_positions)
    if context_distance > 7:
        return False
    other_field_distances = [
        abs(index - quantity_index)
        for index, word in enumerate(words)
        if word in _FIELD_CUE_TOKENS and index not in context_positions
    ]
    return not other_field_distances or context_distance <= min(other_field_distances)


def _quantity_with_field_semantics(
    quantity: _Quantity,
    field_tokens: list[str],
) -> tuple[_Quantity, bool]:
    currency_tokens = {
        token.upper() for token in field_tokens if token.upper() in _CURRENCY_CODES
    }
    unit_tokens = [token for token in field_tokens if token in _UNIT_ALIASES]
    inferred_currency = (
        next(iter(currency_tokens))
        if quantity.currency in {None, "AMBIGUOUS"}
        and len(currency_tokens) == 1
        else quantity.currency
    )
    inferred_unit = (
        unit_tokens[0]
        if quantity.unit is None and len(unit_tokens) == 1
        else quantity.unit
    )
    return (
        _Quantity(
            value=quantity.value,
            start=quantity.start,
            end=quantity.end,
            unit=inferred_unit,
            currency=inferred_currency,
        ),
        quantity.unit == "percent"
        or any(token in _PERCENT_FIELD_TOKENS for token in field_tokens),
    )


def _quantity_context_tokens(quantities: list[_Quantity]) -> set[str]:
    tokens: set[str] = set()
    for quantity in quantities:
        if quantity.unit is not None:
            tokens.update(_tokens(quantity.unit))
        if quantity.currency is not None:
            tokens.add(quantity.currency.casefold())
    return tokens


def _quantity_equivalence(
    expected: _Quantity,
    answer: _Quantity,
    percentage_semantics: bool,
) -> FactMatch:
    if expected.currency == "AMBIGUOUS" or answer.currency == "AMBIGUOUS":
        return "uncertain"
    if expected.currency and answer.currency and expected.currency != answer.currency:
        return "mismatch"
    if bool(expected.currency) != bool(answer.currency):
        return "uncertain"

    expected_unit = _UNIT_ALIASES.get(expected.unit or "")
    answer_unit = _UNIT_ALIASES.get(answer.unit or "")
    if expected.unit == "percent" or answer.unit == "percent":
        if not percentage_semantics:
            return "mismatch"
        expected_fraction = (
            expected.value / Decimal(100)
            if expected.unit == "percent"
            else expected.value
            if percentage_semantics and abs(expected.value) <= 1
            else expected.value / Decimal(100)
        )
        answer_fraction = (
            answer.value / Decimal(100)
            if answer.unit == "percent"
            else answer.value
            if percentage_semantics and abs(answer.value) <= 1
            else answer.value / Decimal(100)
        )
        return (
            "match"
            if expected_fraction == answer_fraction
            else "mismatch"
        )
    if expected_unit is not None or answer_unit is not None:
        if expected_unit is None or answer_unit is None:
            return "uncertain"
        if expected_unit[0] != answer_unit[0]:
            return "mismatch"
        expected_value = expected.value * expected_unit[1]
        answer_value = answer.value * answer_unit[1]
        return "match" if expected_value == answer_value else "mismatch"
    if expected.value == answer.value:
        return "match"
    return "mismatch"


def _structured_fact(expected_fact: str) -> tuple[str, str] | None:
    match = re.match(
        r"^\s*([A-Za-z][A-Za-z _-]{0,59}):\s*(.+?)\s*$",
        expected_fact,
    )
    if match is None:
        return None
    return match.group(1).strip(), match.group(2).strip()


def _parse_time_atom(value: str, assume_24_hour: bool) -> int | None:
    match = re.fullmatch(
        r"\s*(?P<hour>(?:[01]?\d|2[0-3]))"
        r"(?::(?P<minute>[0-5]\d))?\s*"
        r"(?P<meridiem>a\.?m\.?|p\.?m\.?)?\s*",
        value,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    hour = int(match.group("hour"))
    minute = int(match.group("minute") or "0")
    meridiem = (match.group("meridiem") or "").replace(".", "").casefold()
    if meridiem:
        if hour < 1 or hour > 12:
            return None
        if meridiem == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
    elif not assume_24_hour and hour <= 12:
        return None
    return hour * 60 + minute


def _time_ranges(text: str) -> list[tuple[tuple[int, int], str]]:
    ranges: list[tuple[tuple[int, int], str]] = []
    for match in _TIME_RANGE_PATTERN.finditer(text):
        start_text, end_text = match.groups()
        start_meridiem = re.search(r"[ap]\.?m\.?", start_text, re.IGNORECASE)
        end_meridiem = re.search(r"[ap]\.?m\.?", end_text, re.IGNORECASE)
        start_hour = int(re.match(r"\s*(\d{1,2})", start_text).group(1))
        end_hour = int(re.match(r"\s*(\d{1,2})", end_text).group(1))
        assume_24_hour = (
            not start_meridiem
            and not end_meridiem
            and (start_hour > 12 or end_hour > 12 or (
                re.match(r"0\d:", start_text) and re.match(r"0\d:", end_text)
            ))
        )
        start = _parse_time_atom(start_text, assume_24_hour)
        end = _parse_time_atom(end_text, assume_24_hour)
        if start is not None and end is not None:
            ranges.append(((start, end), match.group()))
    return ranges


def _time_context_tokens(text: str) -> set[str]:
    without_ranges = _TIME_RANGE_PATTERN.sub(" ", text)
    return {
        token
        for token in _tokens(without_ranges)
        if token not in _STOPWORDS
        and token not in _TIME_CONTEXT_TOKENS
        and token not in {"am", "pm", "standard"}
    }


def _match_time_range(
    expected_fact: str,
    answer: str,
    question: str,
) -> FactMatch | None:
    expected_ranges = _time_ranges(expected_fact)
    if not expected_ranges:
        return None
    expected_context = _time_context_tokens(expected_fact)
    query_context = _time_context_tokens(question)
    split_safe_answer = re.sub(
        r"\b([ap])\.m\.",
        r"\1m",
        answer,
        flags=re.IGNORECASE,
    )
    answer_ranges = [
        (statement, time_range)
        for statement in _split_statements(split_safe_answer)
        for time_range, _ in _time_ranges(statement)
    ]
    if not answer_ranges:
        return "mismatch"

    for expected_range, _ in expected_ranges:
        context_matched = False
        for statement, answer_range in answer_ranges:
            statement_context = _time_context_tokens(statement)
            if expected_context:
                context_ok = expected_context.issubset(statement_context)
            elif query_context:
                context_ok = bool(query_context.intersection(statement_context))
            else:
                context_ok = True
            if not context_ok:
                continue
            context_matched = True
            if expected_range == answer_range:
                break
        else:
            return "mismatch" if context_matched else "uncertain"
    return "match"


_CLOCK_VALUE = r"(?:[01]?\d|2[0-3])(?::[0-5]\d(?:\s*[ap]\.?m\.?)?|\s*[ap]\.?m\.?)"
_CLOCK_PATTERN = re.compile(rf"(?<![\w:]){_CLOCK_VALUE}(?![\w:])", re.I)


def _match_clock_fact(expected_fact: str, answer: str, question: str) -> FactMatch | None:
    if not _CLOCK_PATTERN.fullmatch(expected_fact):
        return None
    expected = _parse_time_atom(expected_fact, assume_24_hour=True)
    if expected is None:
        return "mismatch"

    # A cloze question exposes which endpoint is requested and the other
    # endpoint anchors the range to the rule in the question.
    joiner = r"\s*(?:to|until|through|[-\u2013\u2014])\s*"
    question = re.sub(r"^What value completes this rule(?: in [^:]+)?:\s*", "", question, flags=re.I)
    start_gap = re.search(rf"\[value\]{joiner}({_CLOCK_VALUE})", question, re.I)
    end_gap = re.search(rf"({_CLOCK_VALUE}){joiner}\[value\]", question, re.I)
    start_cue = re.search(r"\b(?:start|starts|begin|begins|open|opens|opening)\b", question, re.I)
    end_cue = re.search(r"\b(?:end|ends|close|closes|closing|finish|finishes|until)\b", question, re.I)
    endpoint = None
    if start_gap or (not end_gap and start_cue and not end_cue):
        endpoint = 0
    elif end_gap or (end_cue and not start_cue):
        endpoint = 1
    anchor = start_gap or end_gap
    counterpart = _parse_time_atom(anchor[1], assume_24_hour=True) if anchor else None
    subject = question[:anchor.start()] if anchor else question
    subject = re.sub(r"\b(?:when|what|does|do|did|will)\b", " ", subject, flags=re.I)
    query_context = _time_context_tokens(subject) - {
        "value", "at", "start", "begin", "open", "opening",
        "end", "close", "closing", "finish", "finishe", "until",
    }
    answer = _CITATION_PATTERN.sub("", answer).strip()
    direct = answer.rstrip(".").strip()
    if _CLOCK_PATTERN.fullmatch(direct):
        return "match" if _parse_time_atom(direct, assume_24_hour=True) == expected else "mismatch"

    matching_values: list[int] = []
    # Remove punctuation internal to meridiems before splitting statements.
    answer = re.sub(r"\b([ap])\.m\.?(?!\w)", r"\1m", answer, flags=re.I)
    for statement in _split_statements(answer):
        context = _time_context_tokens(statement)
        if query_context and not query_context.issubset(context):
            continue
        ranges = _time_ranges(statement)
        if ranges:
            if endpoint is not None:
                matching_values.extend(
                    pair[endpoint] for pair, _ in ranges
                    if counterpart is None or pair[1 - endpoint] == counterpart
                )
            continue
        clocks = list(_CLOCK_PATTERN.finditer(statement))
        if len(clocks) == 1:
            pattern = r"\b(?:end|ends|close|closes|closing|finish|finishes|until)\b" if endpoint == 0 else r"\b(?:start|starts|begin|begins|open|opens|opening)\b"
            if endpoint is not None and re.search(pattern, statement, re.I):
                continue
            value = _parse_time_atom(clocks[0].group(), assume_24_hour=True)
            if value is not None:
                matching_values.append(value)
    if not matching_values:
        return "uncertain"
    return "match" if set(matching_values) == {expected} else "mismatch"


def _match_expected_fact(
    expected_fact: str,
    answer: str,
    question: str = "",
) -> FactMatch:
    try:
        expected_fact = normalize_expected_fact(expected_fact)
    except ValueError:
        return "mismatch"
    clock_match = _match_clock_fact(expected_fact, answer, question)
    if clock_match is not None:
        return clock_match
    time_match = _match_time_range(expected_fact, answer, question)
    if time_match is not None:
        return time_match
    structured = _structured_fact(expected_fact)
    if structured is not None:
        field, value_text = structured
        field_tokens = _field_tokens(field)
        field_match_tokens = _field_match_tokens(field_tokens)
        expected_text = value_text
    else:
        expected_text = expected_fact
        expected_quantities = _extract_quantities(expected_text)
        required_context = _context_tokens(expected_text, expected_quantities)
        field_tokens = list(required_context)
        field_match_tokens = []

    expected_quantities = _extract_quantities(expected_text)
    if not structured:
        required_context.update(_quantity_context_tokens(expected_quantities))
        field_tokens = list(required_context)
    answer_statements = _split_statements(answer)
    if not expected_quantities:
        expected_value_tokens = _tokens(expected_text)
        if structured:
            expected_value_tokens = _tokens(expected_text)
        for statement in answer_statements:
            statement_tokens = _tokens(statement)
            for start in range(
                max(0, len(statement_tokens) - len(expected_value_tokens) + 1)
            ):
                if (
                    expected_value_tokens
                    and statement_tokens[start : start + len(expected_value_tokens)]
                    == expected_value_tokens
                ):
                    if not structured or set(field_match_tokens).issubset(
                        set(statement_tokens)
                    ):
                        return "match"
        if structured:
            for statement in answer_statements:
                statement_tokens = set(_tokens(statement))
                if set(field_match_tokens).issubset(statement_tokens):
                    return "mismatch"
            return "uncertain" if expected_value_tokens else "mismatch"
        if not expected_value_tokens:
            return "uncertain"
        best_overlap = max(
            (
                len(set(expected_value_tokens).intersection(_tokens(statement)))
                / len(set(expected_value_tokens))
                for statement in answer_statements
            ),
            default=0.0,
        )
        return "uncertain" if best_overlap >= 0.5 else "mismatch"

    expected_entities = {_canonical_token(token) for token in _entity_tokens(expected_fact)}
    expected_quantities = [
        _quantity_with_field_semantics(quantity, field_tokens)
        for quantity in expected_quantities
    ]
    matched_expected: set[int] = set()
    uncertain = False
    conflict = False

    for statement in answer_statements:
        statement_quantities = _extract_quantities(statement)
        statement_tokens = set(_tokens(statement))
        if not structured:
            statement_tokens.update(_quantity_context_tokens(statement_quantities))
            if required_context:
                overlap = len(required_context.intersection(statement_tokens))
                if overlap / len(required_context) < 0.6:
                    if overlap:
                        uncertain = True
                    continue
            elif not expected_entities:
                uncertain = True
                continue

        for answer_quantity in statement_quantities:
            if structured:
                if not _local_field_match(
                    statement,
                    answer_quantity,
                    field_match_tokens,
                ) or not _nearest_field_context(
                    statement,
                    answer_quantity,
                    set(field_match_tokens),
                    field_match_tokens,
                ):
                    continue
            elif not _nearest_field_context(
                statement,
                answer_quantity,
                required_context,
            ):
                uncertain = True
                continue
            if expected_entities and not expected_entities.issubset(statement_tokens):
                if not _entity_tokens(statement):
                    uncertain = True
                continue
            answer_quantity, _ = _quantity_with_field_semantics(
                answer_quantity,
                field_tokens,
            )
            comparisons = [
                _quantity_equivalence(
                    expected_quantity,
                    answer_quantity,
                    percent_semantics,
                )
                for expected_quantity, percent_semantics in expected_quantities
            ]
            if "match" in comparisons:
                matched_expected.update(
                    index
                    for index, result in enumerate(comparisons)
                    if result == "match"
                )
            elif "uncertain" in comparisons:
                uncertain = True
            else:
                conflict = True

    if conflict:
        return "mismatch"
    if len(matched_expected) == len(expected_quantities):
        return "match"
    if uncertain or matched_expected:
        return "uncertain"
    return "mismatch"


def _number_values(text: str) -> set[str]:
    numeric_text = _CITATION_PATTERN.sub(" ", text)
    clocks = {
        f"clock:{minute}"
        for match in _CLOCK_PATTERN.finditer(numeric_text)
        if (minute := _parse_time_atom(match.group(), assume_24_hour=True)) is not None
    }
    return clocks | {
        format(quantity.value.normalize(), "f")
        for quantity in _extract_quantities(_CLOCK_PATTERN.sub(" ", numeric_text))
    }


def _failure_category(
    case: EvalCase,
    refused: bool,
    retrieval_ok: bool,
    grounded: bool,
) -> FailureCategory:
    if case.should_refuse and not refused:
        return "hallucination"
    if not case.should_refuse and refused and retrieval_ok:
        return "wrong_refusal"
    if not case.should_refuse and not retrieval_ok:
        return "retrieval_miss"
    if not grounded:
        return "hallucination"
    return "prompt_defect"


def _failure_note(
    case: EvalCase,
    refused: bool,
    retrieval_ok: bool,
    grounded: bool,
    facts_missing: list[str],
    citation_ok: bool,
) -> str:
    if case.should_refuse and not refused:
        return "The case required a refusal, but the assistant answered."
    if not case.should_refuse and refused and retrieval_ok:
        return "The assistant refused despite retrieving the expected source."
    if not case.should_refuse and not retrieval_ok:
        return "The retrieved chunks did not include every expected source."
    if not grounded:
        return "The answer contains unsupported factual claims."
    if facts_missing:
        return "The answer omitted expected key facts."
    if not citation_ok:
        return "The answer did not cite every expected source."
    return "The answer did not satisfy the evaluation contract."


def judge_case(
    case: EvalCase,
    response: AgentResponse,
    retrieved_chunks: list[Chunk],
    use_llm: bool = True,
) -> JudgedCase:
    """Evaluate one response, applying deterministic checks before the LLM judge."""
    if response.execution_error or (not response.sources and response.answer == "Error: timed out"):
        return _failed_judgment(
            case, RuntimeError(response.execution_error or "timed out"), response, retrieved_chunks
        )

    fact_matches = {
        fact: _match_expected_fact(fact, response.answer, case.question)
        for fact in case.expected_key_facts
        if _normalize(fact)
    }
    facts_found = [
        fact for fact, match in fact_matches.items() if match == "match"
    ]
    facts_missing = [
        fact
        for fact in case.expected_key_facts
        if fact_matches.get(fact) != "match"
    ]
    uncertain_facts = [
        fact for fact, match in fact_matches.items() if match == "uncertain"
    ]

    retrieved_sources = list(
        dict.fromkeys(chunk_item.doc_id for chunk_item in retrieved_chunks)
    )
    retrieval_ok = all(
        source in {*retrieved_sources, *response.evidence_sources} for source in case.expected_sources
    )
    available_sources = {source.casefold() for source in retrieved_sources}
    available_sources.update(source.casefold() for source in response.evidence_sources)
    citation_ok = case.category == "out_of_scope" or (
        all(source in response.sources for source in case.expected_sources)
        and all(
            source.casefold() in available_sources
            for source in response.sources
        )
        and all(
            citation.casefold() in available_sources
            for citation in _citation_labels(response.answer)
        )
    )
    if response.citation_diagnostics is not None:
        citation_ok = citation_ok and not response.citation_diagnostics["issues"]
    refusal_ok = response.refused == case.should_refuse
    grounding_context = [chunk_item.text for chunk_item in retrieved_chunks]
    grounding_context.extend(response.verified_evidence)
    if response.refused:
        uncertain_claims: list[str] = []
    else:
        uncertain_claims = _uncertain_claims(
            response.answer,
            retrieved_chunks,
        )
    if response.refused:
        numbers_grounded = True
    else:
        answer_numbers = _number_values(response.answer)
        context_numbers = _number_values(
            "\n".join(grounding_context)
        )
        numbers_grounded = answer_numbers.issubset(context_numbers)

    correct = (
        response.refused
        if case.should_refuse
        else not response.refused and not facts_missing
    )

    grounding_method = "skipped" if response.refused else "deterministic"
    llm_grounded: bool | None = None
    llm_error: str | None = None
    needs_llm_grounding = use_llm and not response.refused and (
        (numbers_grounded or uncertain_facts or uncertain_claims)
        and response.citation_diagnostics is None
    )
    if not numbers_grounded and not (
        use_llm and (uncertain_facts or uncertain_claims)
    ):
        llm_grounded = False
    elif needs_llm_grounding:
        context = "\n\n".join(grounding_context)
        try:
            verdict = _with_timeout(
                lambda: call_json(
                    "judge_grounded.md",
                    {
                        "context": context,
                        "question": case.question,
                        "answer": response.answer,
                    },
                    GroundedVerdict,
                )
            )
            llm_grounded = verdict.verdict == "supported"
            grounding_method = "llm"
        except Exception as error:
            logger.exception("Groundedness judge call failed for case %s", case.id)
            if _is_timeout(error):
                raise TimeoutError("grounding judge timed out") from error
            llm_error = " ".join(str(error).split())

    grounded = (
        numbers_grounded
        and llm_grounded is not False
        and (not uncertain_claims or llm_grounded is True or response.citation_diagnostics is not None)
        and not (response.citation_diagnostics and response.citation_diagnostics["issues"])
    )
    disagreement = (
        (llm_grounded is not None and llm_grounded != numbers_grounded)
        or (correct and not grounded)
    )
    passed = correct and grounded and refusal_ok and citation_ok
    failure_category = (
        None
        if passed
        else _failure_category(case, response.refused, retrieval_ok, grounded)
    )

    if passed:
        notes = "The answer passed correctness, grounding, and refusal checks."
    elif llm_error is not None:
        notes = f"Groundedness judge failed: {llm_error}"
    else:
        notes = _failure_note(
            case,
            response.refused,
            retrieval_ok,
            grounded,
            facts_missing,
            citation_ok,
        )
        if uncertain_facts:
            notes += " Matching was uncertain for: " + "; ".join(uncertain_facts)
    if uncertain_claims:
        notes += " Deterministic grounding was uncertain for claims: " + "; ".join(
            uncertain_claims
        )

    reasons = []
    if not passed:
        if not retrieval_ok:
            reasons.append("retrieval_miss")
        if not refusal_ok:
            reasons.append("incorrect_refusal")
        issue_reasons = {item["reason"] for item in (response.citation_diagnostics or {}).get("issues", [])}
        if "unknown_evidence_id" in issue_reasons:
            reasons.append("invalid_evidence_id")
        if issue_reasons.intersection({"unsupported_claim", "question_placeholder", "irrelevant_statement", "incomplete_statement_selection"}):
            reasons.append("unsupported_claim")
        if issue_reasons.intersection({"invalid_structured_answer", "invalid_refusal_or_empty_answer", "invalid_selection", "evidence_answers_question", "selection_exceeds_word_limit"}):
            reasons.append("prompt_defect")
        if "missing_citation" in issue_reasons or (
            case.category != "out_of_scope"
            and any(source not in response.sources for source in case.expected_sources)
        ):
            reasons.append("missing_citation")
        if facts_missing:
            reasons.append("expected_fact_failure")
        if not grounded:
            reasons.append("grounding_failure")
        if not reasons:
            reasons.append("prompt_defect")

    return JudgedCase(
        case_id=case.id,
        category=case.category,
        question=case.question,
        answer=response.answer,
        refused=response.refused,
        retrieved_sources=retrieved_sources,
        cited_sources=response.sources,
        facts_found=facts_found,
        facts_missing=facts_missing,
        retrieval_ok=retrieval_ok,
        citation_ok=citation_ok,
        refusal_ok=refusal_ok,
        numbers_grounded=numbers_grounded,
        llm_grounded=llm_grounded,
        grounded=grounded,
        correct=correct,
        passed=passed,
        disagreement=disagreement,
        failure_category=failure_category,
        notes=notes,
        citation_diagnostics=response.citation_diagnostics,
        grounding_method=grounding_method,
        failure_reasons=reasons,
    )


def _failed_judgment(
    case: EvalCase, error: Exception, response: AgentResponse | None = None,
    retrieved_chunks: list[Chunk] | None = None,
) -> JudgedCase:
    detail = " ".join(str(error).split())
    retrieved_sources = list(dict.fromkeys(chunk.doc_id for chunk in retrieved_chunks or []))
    return JudgedCase(
        case_id=case.id,
        category=case.category,
        question=case.question,
        answer=response.answer if response else "",
        refused=False,
        retrieved_sources=retrieved_sources,
        cited_sources=[],
        facts_found=[],
        facts_missing=case.expected_key_facts,
        retrieval_ok=all(source in retrieved_sources for source in case.expected_sources),
        citation_ok=(
            case.category == "out_of_scope" or not case.expected_sources
        ),
        refusal_ok=False,
        numbers_grounded=False,
        llm_grounded=None,
        grounded=False,
        correct=False,
        passed=False,
        disagreement=False,
        failure_category="prompt_defect",
        failure_reasons=["execution_error"],
        execution_error=detail,
        grounding_method="execution_error",
        notes="timeout" if _is_timeout(error) else f"agent.answer failed: {detail}",
    )


def _answer_case(agent: Agent, case: EvalCase) -> AnswerAttempt:
    started = time.perf_counter()
    try:
        response = _with_timeout(
            lambda question=case.question: agent.answer(question)
        )
    except Exception as error:
        return AnswerAttempt(
            response=None,
            error=error,
            elapsed_seconds=time.perf_counter() - started,
        )
    return AnswerAttempt(
        response=response,
        elapsed_seconds=time.perf_counter() - started,
    )


def answer_cases(agent: Agent, cases: list[EvalCase]) -> list[AnswerAttempt]:
    """Generate each answer once so it can be judged under multiple criteria."""
    return [_answer_case(agent, case) for case in cases]


def _judge_answer(
    agent: Agent,
    case: EvalCase,
    attempt: AnswerAttempt,
    use_llm: bool,
) -> JudgedCase:
    if attempt.error is not None:
        logger.error(
            "Could not answer case %s: %s",
            case.id,
            attempt.error,
            exc_info=(
                type(attempt.error),
                attempt.error,
                attempt.error.__traceback__,
            ),
        )
        return _failed_judgment(case, attempt.error)
    if attempt.response is None:
        return _failed_judgment(
            case,
            RuntimeError("answer generation returned no response"),
        )

    chunk_index = {
        chunk_item.chunk_id: chunk_item
        for chunk_item in agent.retriever.chunks
    }
    retrieved_chunks = [
        chunk_index[chunk_id]
        for chunk_id in attempt.response.retrieved_chunk_ids
        if chunk_id in chunk_index
    ]
    try:
        return judge_case(
            case,
            attempt.response,
            retrieved_chunks,
            use_llm=use_llm,
        )
    except Exception as error:
        logger.exception("Could not judge case %s", case.id)
        return _failed_judgment(case, error)


def judge_answers(
    agent: Agent,
    cases: list[EvalCase],
    answers: list[AnswerAttempt],
    use_llm: bool = True,
    report_progress: bool = False,
) -> list[JudgedCase]:
    """Judge existing answers without invoking the agent again."""
    if len(cases) != len(answers):
        raise ValueError("The number of answers must match the number of cases")
    results: list[JudgedCase] = []
    for index, (case, attempt) in enumerate(zip(cases, answers), start=1):
        started = time.perf_counter()
        result = _judge_answer(agent, case, attempt, use_llm)
        results.append(result)
        if report_progress:
            elapsed = attempt.elapsed_seconds + time.perf_counter() - started
            print(
                f"[judge] {index}/{len(cases)} {case.id} "
                f"passed={result.passed} {elapsed:.1f}s"
            )
    return results


def judge_all(
    agent: Agent,
    cases: list[EvalCase],
    use_llm: bool = True,
) -> list[JudgedCase]:
    """Answer and judge every case, recording failures without aborting the run."""
    results: list[JudgedCase] = []
    for index, case in enumerate(cases, start=1):
        started = time.perf_counter()
        results.append(
            _judge_answer(agent, case, _answer_case(agent, case), use_llm)
        )
        elapsed = time.perf_counter() - started
        print(
            f"[judge] {index}/{len(cases)} {case.id} "
            f"passed={results[-1].passed} {elapsed:.1f}s"
        )
    return results


def score(results: list[JudgedCase]) -> dict[str, Any]:
    """Summarize pass rates, failures, and deterministic/LLM disagreements."""
    category_totals: dict[str, int] = {}
    category_passes: dict[str, int] = {}
    failure_categories = {
        "retrieval_miss": 0,
        "prompt_defect": 0,
        "hallucination": 0,
        "wrong_refusal": 0,
    }

    for result in results:
        category_totals[result.category] = (
            category_totals.get(result.category, 0) + 1
        )
        if result.passed:
            category_passes[result.category] = (
                category_passes.get(result.category, 0) + 1
            )
        if result.failure_category is not None:
            failure_categories[result.failure_category] += 1

    by_category = {
        category: category_passes.get(category, 0) / count
        for category, count in category_totals.items()
    }
    return {
        "pass_rate": (
            sum(result.passed for result in results) / len(results)
            if results
            else 0.0
        ),
        "by_category": by_category,
        "by_failure_category": failure_categories,
        "disagreement_count": sum(result.disagreement for result in results),
    }
