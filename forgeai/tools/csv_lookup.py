"""Bounded CSV filtering and whole-file aggregation tool for ForgeAI."""

import csv
import re
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

DOCS_DIR: Path = (Path(__file__).resolve().parents[2] / "data").resolve()

_OPERATIONS = frozenset({"columns", "filter", "count", "sum", "min", "max", "average"})
_FILTER_OPERATORS = frozenset(
    {"contains", "equals", "gt", "gte", "lt", "lte"}
)
_NUMERIC_OPERATORS = frozenset({"gt", "gte", "lt", "lte"})
_MAX_CSV_BYTES = 50 * 1024 * 1024
_MAX_CSV_ROWS = 100_000
_MAX_PREVIEW_ROWS = 1_000
_NUMBER_PATTERN = re.compile(
    r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?$"
)


def set_docs_dir(path: str | Path) -> None:
    """Set the root directory from which CSV files can be looked up."""
    global DOCS_DIR
    DOCS_DIR = Path(path).resolve()


def _failure(
    message: str,
    *,
    source_file: str | None = None,
    operation: str | None = None,
    applied_filters: list[dict[str, object]] | None = None,
    relevant_columns: list[str] | None = None,
    matching_row_count: int | None = None,
) -> dict[str, object]:
    result: dict[str, object] = {
        "error": message,
        "operation": operation,
        "applied_filters": applied_filters or [],
        "relevant_columns": relevant_columns or [],
        "matching_row_count": matching_row_count,
    }
    if source_file is not None:
        result["source_file"] = source_file
    return result


def _normalize_operation(operation: str) -> str:
    aliases = {
        "discover": "columns",
        "avg": "average",
        "mean": "average",
        "minimum": "min",
        "maximum": "max",
    }
    normalized = operation.strip().casefold()
    return aliases.get(normalized, normalized)


def _normalize_operator(operator: str) -> str:
    aliases = {
        "=": "equals",
        "==": "equals",
        "eq": "equals",
        "exact": "equals",
        ">": "gt",
        ">=": "gte",
        "<": "lt",
        "<=": "lte",
    }
    normalized = operator.strip().casefold()
    return aliases.get(normalized, normalized)


def _resolve_column(requested: str, columns: list[str]) -> str | None:
    stripped = requested.strip()
    exact_matches = [column for column in columns if column == stripped]
    if exact_matches:
        return exact_matches[0]
    casefolded_matches = [
        column for column in columns if column.casefold() == stripped.casefold()
    ]
    return casefolded_matches[0] if len(casefolded_matches) == 1 else None


def _parse_number(value: object, *, context: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{context} must be a numeric value")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{context} is missing")
    if not _NUMBER_PATTERN.fullmatch(text):
        raise ValueError(
            f"{context} is not a valid number: {text!r}; "
            "use digits with optional correctly grouped thousands separators"
        )
    try:
        parsed = Decimal(text.replace(",", ""))
    except InvalidOperation as error:
        raise ValueError(f"{context} is not a valid number: {text!r}") from error
    if not parsed.is_finite():
        raise ValueError(f"{context} must be finite")
    if len(parsed.as_tuple().digits) > 100 or abs(parsed.adjusted()) > 100:
        raise ValueError(f"{context} exceeds the supported numeric range")
    return parsed


def _comparison_value(
    filter_item: dict[str, object],
    columns: list[str],
) -> tuple[dict[str, object] | None, str | None]:
    requested_column = filter_item.get("column")
    operator_value = filter_item.get("operator")
    if not isinstance(requested_column, str) or not requested_column.strip():
        return None, "Each filter must name a non-empty column"
    if not isinstance(operator_value, str):
        return None, f"Filter operator for column {requested_column!r} must be text"
    operator_name = _normalize_operator(operator_value)
    if operator_name not in _FILTER_OPERATORS:
        return None, (
            f"Unsupported filter operator {operator_value!r}; valid operators: "
            + ", ".join(sorted(_FILTER_OPERATORS))
        )
    if "value" not in filter_item:
        return None, f"Filter for column {requested_column!r} is missing value"
    actual_column = _resolve_column(requested_column, columns)
    if actual_column is None:
        return None, (
            f"Column {requested_column!r} does not exist. "
            f"Valid columns: {', '.join(columns) if columns else '(none)'}"
        )

    filter_value = filter_item["value"]
    if filter_value is None or isinstance(filter_value, bool):
        return None, f"Filter value for column {actual_column!r} must not be null or boolean"
    normalized: dict[str, object] = {
        "column": actual_column,
        "operator": operator_name,
        "value": filter_value,
    }
    if operator_name in _NUMERIC_OPERATORS:
        try:
            _parse_number(filter_value, context="Filter value")
        except ValueError as error:
            return None, str(error)
    elif not isinstance(filter_value, (str, int, float)):
        return None, f"Filter value for column {actual_column!r} must be text or numeric"
    return normalized, None


def _matches_filter(
    row: dict[str, str | None],
    filter_item: dict[str, object],
    row_number: int,
) -> tuple[bool, bool, str | None]:
    column = str(filter_item["column"])
    operator_name = str(filter_item["operator"])
    expected = filter_item["value"]
    cell = row.get(column)
    if cell is None or not cell.strip():
        if operator_name == "contains" and str(expected) == "":
            return True, True, None
        return False, True, None

    if operator_name == "contains":
        return str(expected).casefold() in cell.casefold(), False, None
    if operator_name == "equals":
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            try:
                actual_number = _parse_number(
                    cell,
                    context=f"Row {row_number}, column {column!r}",
                )
                expected_number = _parse_number(expected, context="Filter value")
            except ValueError as error:
                return False, False, str(error)
            return actual_number == expected_number, False, None
        return cell.strip().casefold() == str(expected).strip().casefold(), False, None

    try:
        actual_number = _parse_number(
            cell,
            context=f"Row {row_number}, column {column!r}",
        )
        expected_number = _parse_number(expected, context="Filter value")
    except ValueError as error:
        return False, False, str(error)

    comparisons = {
        "gt": actual_number > expected_number,
        "gte": actual_number >= expected_number,
        "lt": actual_number < expected_number,
        "lte": actual_number <= expected_number,
    }
    return comparisons[operator_name], False, None


def _numeric_result(value: Decimal) -> int | float:
    if value == value.to_integral_value():
        return int(value)
    return float(value)


def _sort_rows(
    rows: list[dict[str, str | None]],
    column: str,
    descending: bool,
) -> tuple[list[dict[str, str | None]], str | None]:
    nonempty = [row.get(column, "") or "" for row in rows]
    numeric_count = 0
    invalid_numeric_count = 0
    for value in nonempty:
        if not value.strip():
            continue
        try:
            _parse_number(value, context=f"Sort column {column!r}")
            numeric_count += 1
        except ValueError:
            invalid_numeric_count += 1
    if numeric_count and invalid_numeric_count:
        return [], (
            f"Sort column {column!r} contains a mix of numeric and non-numeric values"
        )
    numeric_sort = numeric_count > 0

    def key(row: dict[str, str | None]) -> Decimal | str:
        value = row.get(column, "") or ""
        if numeric_sort:
            return _parse_number(value, context=f"Sort column {column!r}")
        return value.casefold()

    nonmissing = [row for row in rows if (row.get(column) or "").strip()]
    missing = [row for row in rows if not (row.get(column) or "").strip()]
    return sorted(nonmissing, key=key, reverse=descending) + missing, None


def csv_lookup(
    file: str,
    column: str | None = None,
    value: str | int | float | None = None,
    max_rows: int = 5,
    operation: str = "filter",
    filters: list[dict[str, object]] | None = None,
    filter_operator: str = "contains",
    sort_by: str | None = None,
    descending: bool = False,
) -> dict[str, object]:
    """Filter, sort, discover, or aggregate rows from a configured CSV file.

    The original ``file``, ``column``, ``value``, and ``max_rows`` arguments
    remain supported. Aggregations scan every matching row before calculating
    their result; ``max_rows`` limits only the returned row preview.
    """
    normalized_operation = (
        _normalize_operation(operation)
        if isinstance(operation, str)
        else ""
    )
    if normalized_operation not in _OPERATIONS:
        return _failure(
            f"Unsupported operation {operation!r}; valid operations: "
            + ", ".join(sorted(_OPERATIONS)),
            operation=normalized_operation or str(operation),
        )
    if not isinstance(file, str) or not file.strip():
        return _failure("file must be a non-empty relative path", operation=normalized_operation)
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 0:
        return _failure("max_rows must be a non-negative integer", operation=normalized_operation)
    if max_rows > _MAX_PREVIEW_ROWS:
        return _failure(
            f"max_rows must not exceed {_MAX_PREVIEW_ROWS}",
            operation=normalized_operation,
        )
    if not isinstance(descending, bool):
        return _failure("descending must be a boolean", operation=normalized_operation)
    if (
        not isinstance(filter_operator, str)
        or _normalize_operator(filter_operator) not in _FILTER_OPERATORS
    ):
        return _failure(
            f"Unsupported filter operator {filter_operator!r}; valid operators: "
            + ", ".join(sorted(_FILTER_OPERATORS)),
            operation=normalized_operation,
        )
    if sort_by is not None and (not isinstance(sort_by, str) or not sort_by.strip()):
        return _failure("sort_by must be a non-empty column name", operation=normalized_operation)

    try:
        relative_path = Path(file)
        if (
            relative_path.is_absolute()
            or relative_path.drive
            or ".." in relative_path.parts
        ):
            return _failure(
                "file must be a relative path that stays within DOCS_DIR",
                operation=normalized_operation,
            )
        docs_dir = DOCS_DIR.resolve()
        file_path = (docs_dir / relative_path).resolve()
        file_path.relative_to(docs_dir)
    except (OSError, RuntimeError, ValueError):
        return _failure(
            "file must be a relative path that stays within DOCS_DIR",
            operation=normalized_operation,
        )

    source_file = relative_path.as_posix()
    try:
        if file_path.stat().st_size > _MAX_CSV_BYTES:
            return _failure(
                f"CSV file exceeds the {_MAX_CSV_BYTES}-byte execution limit",
                source_file=source_file,
                operation=normalized_operation,
            )
        with file_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            columns = reader.fieldnames or []
            if not columns or any(not name or not name.strip() for name in columns):
                return _failure(
                    "CSV must have non-empty column headers",
                    source_file=source_file,
                    operation=normalized_operation,
                )
            normalized_headers = [name.strip().casefold() for name in columns]
            if len(set(normalized_headers)) != len(normalized_headers):
                return _failure(
                    "CSV contains duplicate column names (case-insensitive)",
                    source_file=source_file,
                    operation=normalized_operation,
                )

            if normalized_operation == "columns":
                if filters or value is not None or column is not None or sort_by is not None:
                    return _failure(
                        "The columns operation does not accept filters, column, value, or sorting",
                        source_file=source_file,
                        operation=normalized_operation,
                        relevant_columns=columns,
                    )
                rows_read = 0
                for row_number, row in enumerate(reader, start=2):
                    rows_read += 1
                    if None in row:
                        return _failure(
                            f"Row {row_number} contains more values than the header",
                            source_file=source_file,
                            operation=normalized_operation,
                            relevant_columns=columns,
                        )
                    if rows_read > _MAX_CSV_ROWS:
                        return _failure(
                            f"CSV exceeds the {_MAX_CSV_ROWS}-row execution limit",
                            source_file=source_file,
                            operation=normalized_operation,
                            relevant_columns=columns,
                        )
                return {
                    "source_file": source_file,
                    "operation": normalized_operation,
                    "applied_filters": [],
                    "relevant_columns": columns,
                    "matching_row_count": rows_read,
                    "columns": columns,
                }

            raw_filters: list[dict[str, object]] = []
            if filters is not None:
                if not isinstance(filters, list):
                    return _failure(
                        "filters must be a list of filter objects",
                        source_file=source_file,
                        operation=normalized_operation,
                        relevant_columns=columns,
                    )
                for filter_index, item in enumerate(filters):
                    if not isinstance(item, dict):
                        return _failure(
                            f"Filter {filter_index + 1} must be an object",
                            source_file=source_file,
                            operation=normalized_operation,
                            relevant_columns=columns,
                        )
                    unknown_keys = set(item).difference({"column", "operator", "value"})
                    if unknown_keys:
                        return _failure(
                            f"Filter {filter_index + 1} has unsupported fields: "
                            + ", ".join(sorted(str(key) for key in unknown_keys)),
                            source_file=source_file,
                            operation=normalized_operation,
                            relevant_columns=columns,
                        )
                    raw_filters.append(item)

            if value is not None and column is None:
                return _failure(
                    "column is required when value is provided",
                    source_file=source_file,
                    operation=normalized_operation,
                    relevant_columns=columns,
                )
            if (
                normalized_operation == "filter"
                and column is not None
                and value is None
            ):
                return _failure(
                    "value is required when column is used for legacy filtering",
                    source_file=source_file,
                    operation=normalized_operation,
                    relevant_columns=columns,
                )
            if column is not None and value is not None:
                if not isinstance(column, str) or not column.strip():
                    return _failure(
                        "column must be a non-empty column name",
                        source_file=source_file,
                        operation=normalized_operation,
                        relevant_columns=columns,
                    )
                if isinstance(value, bool):
                    return _failure(
                        "value must not be boolean",
                        source_file=source_file,
                        operation=normalized_operation,
                        relevant_columns=columns,
                    )
                raw_filters.append(
                    {
                        "column": column,
                        "operator": filter_operator,
                        "value": value,
                    }
                )

            if normalized_operation in {"sum", "min", "max", "average"}:
                if not isinstance(column, str) or not column.strip():
                    return _failure(
                        f"operation {normalized_operation!r} requires an aggregate column",
                        source_file=source_file,
                        operation=normalized_operation,
                        relevant_columns=columns,
                    )
                aggregate_column = _resolve_column(column, columns)
                if aggregate_column is None:
                    valid_columns = ", ".join(columns)
                    return _failure(
                        f"Column {column!r} does not exist. Valid columns: {valid_columns}",
                        source_file=source_file,
                        operation=normalized_operation,
                        relevant_columns=columns,
                    )
            else:
                aggregate_column = None

            if normalized_operation != "filter" and sort_by is not None:
                return _failure(
                    "Sorting is supported only with the filter operation",
                    source_file=source_file,
                    operation=normalized_operation,
                    relevant_columns=columns,
                )
            if normalized_operation in {"sum", "min", "max", "average"} and value is not None:
                # The legacy pair may serve as a filter while column names the
                # aggregation target; use filters for that unambiguous case.
                return _failure(
                    "Aggregate column and legacy filter column are ambiguous; use filters explicitly",
                    source_file=source_file,
                    operation=normalized_operation,
                    relevant_columns=columns,
                )

            applied_filters: list[dict[str, object]] = []
            for item in raw_filters:
                normalized_filter, error = _comparison_value(item, columns)
                if error is not None or normalized_filter is None:
                    return _failure(
                        error or "Invalid filter",
                        source_file=source_file,
                        operation=normalized_operation,
                        applied_filters=applied_filters,
                        relevant_columns=columns,
                    )
                applied_filters.append(normalized_filter)

            sort_column: str | None = None
            if sort_by is not None:
                sort_column = _resolve_column(sort_by, columns)
                if sort_column is None:
                    return _failure(
                        f"Sort column {sort_by!r} does not exist",
                        source_file=source_file,
                        operation=normalized_operation,
                        applied_filters=applied_filters,
                        relevant_columns=columns,
                    )

            matching_rows: list[dict[str, str | None]] = []
            matching_row_numbers: list[int] = []
            missing_filter_values = 0
            row_count = 0
            for row_number, row in enumerate(reader, start=2):
                row_count += 1
                if row_count > _MAX_CSV_ROWS:
                    return _failure(
                        f"CSV exceeds the {_MAX_CSV_ROWS}-row execution limit",
                        source_file=source_file,
                        operation=normalized_operation,
                        applied_filters=applied_filters,
                        relevant_columns=columns,
                    )
                if None in row:
                    return _failure(
                        f"Row {row_number} contains more values than the header",
                        source_file=source_file,
                        operation=normalized_operation,
                        applied_filters=applied_filters,
                        relevant_columns=columns,
                    )
                matched = True
                for filter_item in applied_filters:
                    filter_match, missing, error = _matches_filter(
                        row,
                        filter_item,
                        row_number,
                    )
                    missing_filter_values += int(missing)
                    if error is not None:
                        return _failure(
                            error,
                            source_file=source_file,
                            operation=normalized_operation,
                            applied_filters=applied_filters,
                            relevant_columns=columns,
                        )
                    if not filter_match:
                        matched = False
                        break
                if matched:
                    matching_rows.append(
                        {name: row.get(name) for name in columns}
                    )
                    matching_row_numbers.append(row_number)

    except (OSError, UnicodeDecodeError, csv.Error, ValueError) as error:
        return _failure(
            f"Could not read CSV file: {error}",
            source_file=source_file,
            operation=normalized_operation,
        )

    matching_count = len(matching_rows)
    relevant_columns = list(
        dict.fromkeys(
            [
                *(item["column"] for item in applied_filters),
                *([aggregate_column] if aggregate_column else []),
                *([sort_column] if sort_column else []),
            ]
        )
    )
    metadata: dict[str, object] = {
        "source_file": source_file,
        "operation": normalized_operation,
        "applied_filters": applied_filters,
        "relevant_columns": relevant_columns,
        "matching_row_count": matching_count,
        "missing_filter_value_count": missing_filter_values,
    }

    if normalized_operation == "count":
        if column is None:
            count_result = matching_count
            count_column = None
        else:
            if not isinstance(column, str) or not column.strip():
                return _failure(
                    "column must be a non-empty column name",
                    source_file=source_file,
                    operation=normalized_operation,
                    applied_filters=applied_filters,
                    relevant_columns=columns,
                    matching_row_count=matching_count,
                )
            count_column = _resolve_column(column, columns)
            if count_column is None:
                return _failure(
                    f"Column {column!r} does not exist",
                    source_file=source_file,
                    operation=normalized_operation,
                    applied_filters=applied_filters,
                    relevant_columns=columns,
                    matching_row_count=matching_count,
                )
            count_result = sum(
                bool((row.get(count_column) or "").strip())
                for row in matching_rows
            )
            metadata["missing_value_count"] = matching_count - count_result
        metadata["relevant_columns"] = [count_column] if count_column else []
        metadata["result"] = count_result
        metadata["result_type"] = "count"
        metadata["preview_rows"] = matching_rows[:max_rows]
        metadata["preview_row_count"] = min(matching_count, max_rows)
        return metadata

    if normalized_operation in {"sum", "min", "max", "average"}:
        assert aggregate_column is not None
        numbers: list[Decimal] = []
        missing_rows: list[int] = []
        invalid_values: list[str] = []
        for row_number, row in zip(matching_row_numbers, matching_rows):
            raw_value = row.get(aggregate_column)
            if raw_value is None or not raw_value.strip():
                missing_rows.append(row_number)
                continue
            try:
                numbers.append(
                    _parse_number(
                        raw_value,
                        context=f"Row {row_number}, column {aggregate_column!r}",
                    )
                )
            except ValueError as error:
                invalid_values.append(str(error))
                if len(invalid_values) == 3:
                    break
        if missing_rows or invalid_values:
            details: list[str] = []
            if missing_rows:
                details.append(
                    f"{len(missing_rows)} matching row(s) have missing values"
                )
            if invalid_values:
                details.extend(invalid_values)
            return _failure(
                f"Cannot perform {normalized_operation}: " + "; ".join(details),
                source_file=source_file,
                operation=normalized_operation,
                applied_filters=applied_filters,
                relevant_columns=[aggregate_column],
                matching_row_count=matching_count,
            )
        if not numbers:
            return _failure(
                f"Cannot perform {normalized_operation}: no matching numeric values",
                source_file=source_file,
                operation=normalized_operation,
                applied_filters=applied_filters,
                relevant_columns=[aggregate_column],
                matching_row_count=matching_count,
            )
        with localcontext() as decimal_context:
            decimal_context.prec = 200
            total = sum(numbers, Decimal(0))
            average_is_exact = True
            if normalized_operation == "sum":
                aggregate_result = total
            elif normalized_operation == "min":
                aggregate_result = min(numbers)
            elif normalized_operation == "max":
                aggregate_result = max(numbers)
            else:
                aggregate_result = total / Decimal(len(numbers))
                average_is_exact = (
                    aggregate_result * Decimal(len(numbers)) == total
                )
        metadata["result"] = _numeric_result(aggregate_result)
        if normalized_operation != "average" or average_is_exact:
            metadata["exact_result"] = format(aggregate_result, "f")
            metadata["result_is_exact"] = True
        else:
            metadata["decimal_approximation"] = format(aggregate_result, "f")
            metadata["result_is_exact"] = False
        metadata["result_type"] = normalized_operation
        metadata["aggregated_value_count"] = len(numbers)
        metadata["preview_rows"] = matching_rows[:max_rows]
        metadata["preview_row_count"] = min(matching_count, max_rows)
        return metadata

    if sort_column is not None:
        matching_rows, sort_error = _sort_rows(
            matching_rows,
            sort_column,
            descending,
        )
        if sort_error is not None:
            return _failure(
                sort_error,
                source_file=source_file,
                operation=normalized_operation,
                applied_filters=applied_filters,
                relevant_columns=relevant_columns,
                matching_row_count=matching_count,
            )
    metadata["rows"] = matching_rows[:max_rows]
    metadata["returned_row_count"] = min(matching_count, max_rows)
    return metadata
