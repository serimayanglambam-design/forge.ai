"""Tools available to ForgeAI."""

from collections.abc import Callable
from dataclasses import dataclass

from forgeai.tools.calculator import calculator as _calculator
from forgeai.tools.csv_lookup import csv_lookup as _csv_lookup
from forgeai.tools.date_tool import current_date as _current_date
from forgeai.tools.weather import get_weather as _get_weather


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, object]
    fn: Callable[..., dict[str, object]]


TOOLS: dict[str, ToolSpec] = {
    "calculator": ToolSpec(
        name="calculator",
        description=(
            "Use for deterministic arithmetic on explicit numeric values. "
            "Decimal inputs are calculated with decimal intermediates; this "
            "tool does not retrieve or infer values from documents."
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The arithmetic expression to evaluate.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        fn=_calculator,
    ),
    "current_date": ToolSpec(
        name="current_date",
        description=(
            "Use when the user asks for today's date, the current weekday, or "
            "the current timestamp."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        fn=_current_date,
    ),
    "get_weather": ToolSpec(
        name="get_weather",
        description=(
            "Current weather for a latitude/longitude; only use when the user "
            "explicitly asks about weather conditions."
        ),
        parameters={
            "type": "object",
            "properties": {
                "latitude": {
                    "type": "number",
                    "description": "Latitude in decimal degrees.",
                },
                "longitude": {
                    "type": "number",
                    "description": "Longitude in decimal degrees.",
                },
            },
            "required": ["latitude", "longitude"],
            "additionalProperties": False,
        },
        fn=_get_weather,
    ),
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description=(
            "Use to discover columns, filter or sort rows, compare numeric "
            "values, and calculate count, sum, minimum, maximum, or average "
            "over every matching row in a configured CSV file. Aggregations "
            "scan the whole file; max_rows limits only returned row previews. "
            "Numeric operations report errors for missing or invalid values."
        ),
        parameters={
            "type": "object",
            "properties": {
                "file": {
                    "type": "string",
                    "description": "A relative CSV path inside the configured documents directory.",
                },
                "column": {
                    "type": "string",
                    "description": (
                        "A CSV column. Used as the numeric target for sum, "
                        "min, max, and average; with value, it preserves the "
                        "legacy single-column filter."
                    ),
                },
                "value": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "number"},
                        {"type": "integer"},
                    ],
                    "description": (
                        "Legacy single-filter value. Defaults to a "
                        "case-insensitive contains match; use filter_operator "
                        "for exact or numeric comparisons."
                    ),
                },
                "max_rows": {
                    "type": "integer",
                    "description": "Maximum matching rows to return as a preview; it never limits aggregation.",
                    "default": 5,
                    "minimum": 0,
                    "maximum": 1000,
                },
                "operation": {
                    "type": "string",
                    "enum": [
                        "columns",
                        "filter",
                        "count",
                        "sum",
                        "min",
                        "max",
                        "average",
                    ],
                    "default": "filter",
                    "description": (
                        "The dataset operation. count counts matching rows, "
                        "or non-empty values when column is specified."
                    ),
                },
                "filters": {
                    "type": "array",
                    "description": (
                        "Optional AND-combined filters. Each filter names a "
                        "column, operator, and value."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "column": {"type": "string"},
                            "operator": {
                                "type": "string",
                                "enum": [
                                    "contains",
                                    "equals",
                                    "gt",
                                    "gte",
                                    "lt",
                                    "lte",
                                ],
                            },
                            "value": {
                                "anyOf": [
                                    {"type": "string"},
                                    {"type": "number"},
                                    {"type": "integer"},
                                ]
                            },
                        },
                        "required": ["column", "operator", "value"],
                        "additionalProperties": False,
                    },
                },
                "filter_operator": {
                    "type": "string",
                    "enum": ["contains", "equals", "gt", "gte", "lt", "lte"],
                    "default": "contains",
                    "description": "Comparison for the legacy column/value pair.",
                },
                "sort_by": {
                    "type": "string",
                    "description": "Optional column used to sort filtered rows.",
                },
                "descending": {
                    "type": "boolean",
                    "default": False,
                    "description": "Sort in descending order when true.",
                },
            },
            "required": ["file"],
            "additionalProperties": False,
        },
        fn=_csv_lookup,
    ),
}
