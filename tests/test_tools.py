import json
import importlib
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, urlparse

import pytest

from forgeai.tools import TOOLS, ToolSpec
from forgeai.tools.calculator import calculator
from forgeai.tools.csv_lookup import csv_lookup

csv_lookup_module = importlib.import_module("forgeai.tools.csv_lookup")
date_tool = importlib.import_module("forgeai.tools.date_tool")
weather = importlib.import_module("forgeai.tools.weather")


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * (4 - 1)", 11),
        ("-7 // 2", -4),
        ("10 % 3", 1),
        ("2 ** 5", 32),
        ("8 / 4", 2),
    ],
)
def test_calculator_evaluates_allowed_arithmetic(
    expression: str, expected: int | float
) -> None:
    assert calculator(expression) == {"result": expected}


@pytest.mark.parametrize(
    "expression",
    ["__import__('os')", "2**9999999", "2**-9999999", "10**13", "1 + True"],
)
def test_calculator_rejects_unsafe_or_out_of_range_expressions(
    expression: str,
) -> None:
    assert "error" in calculator(expression)


def test_calculator_uses_decimal_intermediates_for_decimal_inputs() -> None:
    assert calculator("0.1 + 0.2") == {"result": 0.3}


def test_csv_lookup_searches_case_insensitively_and_rejects_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(csv_lookup_module, "DOCS_DIR", csv_lookup_module.DOCS_DIR)
    csv_lookup_module.set_docs_dir(tmp_path)
    (tmp_path / "places.csv").write_text(
        "name,city\nAlice,New York\nBob,Seattle\nCal,Newark\n",
        encoding="utf-8",
    )

    result = csv_lookup("places.csv", "city", "NEW", max_rows=5)

    assert result["rows"] == [
        {"name": "Alice", "city": "New York"},
        {"name": "Cal", "city": "Newark"},
    ]
    assert result["source_file"] == "places.csv"
    assert result["operation"] == "filter"
    assert result["matching_row_count"] == 2
    assert result["applied_filters"] == [
        {"column": "city", "operator": "contains", "value": "NEW"}
    ]
    assert "error" in csv_lookup("../places.csv", "city", "new")
    assert "error" in csv_lookup(str(tmp_path / "places.csv"), "city", "new")
    missing_column = csv_lookup("places.csv", "country", "US")
    assert "name, city" in missing_column["error"]


def _write_observations(path: Path) -> None:
    path.write_text(
        "site,sample,reading,rainfall_mm\n"
        "north,A,10.5,12\n"
        "south,B,8.0,20\n"
        "north,C,4.5,15\n"
        "west,D,2.0,9\n",
        encoding="utf-8",
    )


def test_csv_lookup_aggregates_all_rows_not_only_preview(
    tmp_path: Path,
) -> None:
    csv_lookup_module.set_docs_dir(tmp_path)
    _write_observations(tmp_path / "observations.csv")

    result = csv_lookup(
        "observations.csv",
        column="reading",
        operation="sum",
        max_rows=1,
    )

    assert result["result"] == 25
    assert result["exact_result"] == "25.0"
    assert result["matching_row_count"] == 4
    assert result["aggregated_value_count"] == 4
    assert result["relevant_columns"] == ["reading"]
    assert result["source_file"] == "observations.csv"
    assert len(result["preview_rows"]) == 1

    minimum = csv_lookup("observations.csv", column="reading", operation="min")
    maximum = csv_lookup("observations.csv", column="reading", operation="max")
    count = csv_lookup("observations.csv", operation="count")

    assert minimum["result"] == 2
    assert maximum["result"] == 10.5
    assert count["result"] == 4
    assert count["matching_row_count"] == 4


def test_csv_lookup_filters_then_aggregates_entire_matching_set(
    tmp_path: Path,
) -> None:
    csv_lookup_module.set_docs_dir(tmp_path)
    _write_observations(tmp_path / "observations.csv")

    result = csv_lookup(
        "observations.csv",
        column="reading",
        operation="average",
        filters=[
            {"column": "site", "operator": "equals", "value": "NORTH"},
        ],
    )

    assert result["result"] == 7.5
    assert result["matching_row_count"] == 2
    assert result["exact_result"] == "7.5"
    assert result["applied_filters"] == [
        {"column": "site", "operator": "equals", "value": "NORTH"}
    ]


def test_csv_lookup_supports_numeric_comparisons_and_case_insensitive_columns(
    tmp_path: Path,
) -> None:
    csv_lookup_module.set_docs_dir(tmp_path)
    _write_observations(tmp_path / "observations.csv")

    result = csv_lookup(
        "observations.csv",
        filters=[
            {"column": "READING", "operator": "gt", "value": "8.0"},
        ],
        max_rows=5,
    )

    assert result["matching_row_count"] == 1
    assert result["rows"] == [
        {
            "site": "north",
            "sample": "A",
            "reading": "10.5",
            "rainfall_mm": "12",
        }
    ]
    numeric_equality = csv_lookup(
        "observations.csv",
        filters=[
            {"column": "reading", "operator": "equals", "value": 10.5},
        ],
    )
    assert numeric_equality["matching_row_count"] == 1


def test_csv_lookup_sorts_numeric_rows_with_missing_values_last(
    tmp_path: Path,
) -> None:
    csv_lookup_module.set_docs_dir(tmp_path)
    (tmp_path / "assay.csv").write_text(
        "sample,reading\nA,10\nB,\nC,2\nD,100\n",
        encoding="utf-8",
    )

    result = csv_lookup(
        "assay.csv",
        operation="filter",
        sort_by="reading",
        descending=True,
    )

    assert result["rows"] == [
        {"sample": "D", "reading": "100"},
        {"sample": "A", "reading": "10"},
        {"sample": "C", "reading": "2"},
        {"sample": "B", "reading": ""},
    ]
    assert result["matching_row_count"] == 4


def test_csv_lookup_discovers_columns_and_counts_rows(
    tmp_path: Path,
) -> None:
    csv_lookup_module.set_docs_dir(tmp_path)
    _write_observations(tmp_path / "observations.csv")

    result = csv_lookup("observations.csv", operation="columns")

    assert result["columns"] == ["site", "sample", "reading", "rainfall_mm"]
    assert result["matching_row_count"] == 4


def test_csv_lookup_parses_grouped_numeric_values_exactly(
    tmp_path: Path,
) -> None:
    csv_lookup_module.set_docs_dir(tmp_path)
    (tmp_path / "totals.csv").write_text(
        'amount\n"1,200"\n300\n',
        encoding="utf-8",
    )

    result = csv_lookup("totals.csv", column="amount", operation="sum")

    assert result["result"] == 1500
    assert result["exact_result"] == "1500"


def test_csv_lookup_marks_repeating_average_as_approximate(
    tmp_path: Path,
) -> None:
    csv_lookup_module.set_docs_dir(tmp_path)
    (tmp_path / "values.csv").write_text("value\n1\n2\n2\n", encoding="utf-8")

    result = csv_lookup("values.csv", column="value", operation="average")

    assert result["result_is_exact"] is False
    assert result["decimal_approximation"].startswith("1.666")
    assert "exact_result" not in result


def test_csv_lookup_reports_empty_results_and_missing_aggregate_values(
    tmp_path: Path,
) -> None:
    csv_lookup_module.set_docs_dir(tmp_path)
    (tmp_path / "readings.csv").write_text(
        "station,reading\nA,3.5\nB,\n",
        encoding="utf-8",
    )

    empty = csv_lookup(
        "readings.csv",
        filters=[{"column": "station", "operator": "equals", "value": "missing"}],
    )
    missing_value = csv_lookup(
        "readings.csv",
        column="reading",
        operation="average",
    )

    assert empty["rows"] == []
    assert empty["matching_row_count"] == 0
    assert "missing values" in missing_value["error"]
    assert missing_value["matching_row_count"] == 2


def test_csv_lookup_rejects_invalid_columns_operations_and_numeric_data(
    tmp_path: Path,
) -> None:
    csv_lookup_module.set_docs_dir(tmp_path)
    (tmp_path / "measurements.csv").write_text(
        "station,reading\nA,3.5\nB,unknown\n",
        encoding="utf-8",
    )

    bad_column = csv_lookup(
        "measurements.csv",
        filters=[{"column": "missing", "operator": "equals", "value": "x"}],
    )
    bad_operation = csv_lookup("measurements.csv", operation="median")
    bad_numeric = csv_lookup(
        "measurements.csv",
        column="reading",
        operation="sum",
    )
    bad_comparison = csv_lookup(
        "measurements.csv",
        filters=[{"column": "reading", "operator": "gte", "value": "2"}],
    )

    assert "does not exist" in bad_column["error"]
    assert "Unsupported operation" in bad_operation["error"]
    assert "not a valid number" in bad_numeric["error"]
    assert "not a valid number" in bad_comparison["error"]


def test_csv_lookup_rejects_mixed_numeric_sort_values(
    tmp_path: Path,
) -> None:
    csv_lookup_module.set_docs_dir(tmp_path)
    (tmp_path / "mixed.csv").write_text(
        "label,reading\nA,10\nB,unknown\n",
        encoding="utf-8",
    )

    result = csv_lookup("mixed.csv", sort_by="reading")

    assert "mix of numeric and non-numeric" in result["error"]


def test_csv_lookup_rejects_path_escape_through_symlink(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "docs"
    outside_dir = tmp_path / "outside"
    docs_dir.mkdir()
    outside_dir.mkdir()
    (outside_dir / "private.csv").write_text("value\nsecret\n", encoding="utf-8")
    try:
        (docs_dir / "linked.csv").symlink_to(outside_dir / "private.csv")
    except OSError:
        pytest.skip("Symlink creation is not available in this environment")
    csv_lookup_module.set_docs_dir(docs_dir)

    result = csv_lookup("linked.csv", "value", "secret")

    assert "error" in result
    assert "DOCS_DIR" in result["error"]


def test_current_date_returns_expected_fields() -> None:
    result = date_tool.current_date()

    assert set(result) == {"date", "weekday", "iso_datetime"}
    today = date.fromisoformat(result["date"])
    timestamp = datetime.fromisoformat(result["iso_datetime"])
    assert result["weekday"] == today.strftime("%A")
    assert timestamp.date() == today


def test_weather_uses_mocked_open_meteo_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "current": {
            "temperature_2m": 18.5,
            "wind_speed_10m": 7.2,
            "weather_code": 2,
        }
    }

    def fake_urlopen(url: str, timeout: int) -> BytesIO:
        assert timeout == 10
        query = parse_qs(urlparse(url).query)
        assert query["current"] == ["temperature_2m,wind_speed_10m,weather_code"]
        return BytesIO(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(weather, "urlopen", fake_urlopen)

    assert weather.get_weather(45.0, -122.0) == payload


def test_weather_returns_errors_without_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_urlopen(url: str, timeout: int) -> BytesIO:
        raise URLError("service unavailable")

    monkeypatch.setattr(weather, "urlopen", fail_urlopen)

    assert "error" in weather.get_weather(45.0, -122.0)


def test_tool_registry_exposes_specs() -> None:
    assert set(TOOLS) == {"calculator", "current_date", "get_weather", "csv_lookup"}
    assert all(isinstance(spec, ToolSpec) and callable(spec.fn) for spec in TOOLS.values())
    assert all(spec.description.endswith(".") for spec in TOOLS.values())
    csv_parameters = TOOLS["csv_lookup"].parameters["properties"]
    assert "columns" in csv_parameters["operation"]["enum"]
    assert "sum" in csv_parameters["operation"]["enum"]
    assert "filters" in csv_parameters
    assert "whole file" in TOOLS["csv_lookup"].description
