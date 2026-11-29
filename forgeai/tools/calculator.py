"""Calculator tool for ForgeAI."""

import ast
import math
import operator
from decimal import Decimal, InvalidOperation, ROUND_FLOOR, localcontext
from typing import Callable

_MAX_RESULT = 10**12
_MAX_EXPRESSION_LENGTH = 1_000
_BINARY_OPERATORS: dict[
    type[ast.operator],
    Callable[[Decimal, Decimal], Decimal],
] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _checked_number(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("Only real numeric values are allowed")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite numbers are not allowed")
    number = value if isinstance(value, Decimal) else Decimal(str(value))
    if not number.is_finite():
        raise ValueError("Non-finite numbers are not allowed")
    if abs(number) > _MAX_RESULT:
        raise ValueError("Result magnitude must not exceed 10**12")
    return number


def _evaluate(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Constant):
        return _checked_number(node.value)

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _checked_number(-_evaluate(node.operand))

    if isinstance(node, ast.BinOp):
        operation = _BINARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError("Only +, -, *, /, //, %, and ** operators are allowed")
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Absolute exponent must not exceed 100")
        if isinstance(node.op, ast.FloorDiv):
            result = (left / right).to_integral_value(rounding=ROUND_FLOOR)
        elif isinstance(node.op, ast.Mod):
            quotient = (left / right).to_integral_value(rounding=ROUND_FLOOR)
            result = left - quotient * right
        else:
            result = operation(left, right)
        return _checked_number(result)

    raise ValueError(
        "Only numbers, parentheses, unary minus, and basic arithmetic are allowed"
    )


def calculator(expression: str) -> dict[str, object]:
    """Safely evaluate arithmetic using decimal intermediates."""
    try:
        if not isinstance(expression, str) or len(expression) > _MAX_EXPRESSION_LENGTH:
            raise ValueError(
                f"Expression must be text no longer than {_MAX_EXPRESSION_LENGTH} characters"
            )
        parsed = ast.parse(expression, mode="eval")
        with localcontext() as decimal_context:
            decimal_context.prec = 50
            result = _evaluate(parsed.body)
        if result == result.to_integral_value():
            return {"result": int(result)}
        numeric_result = float(result)
        if not math.isfinite(numeric_result):
            raise ValueError("Result cannot be represented as a finite number")
        return {"result": numeric_result}
    except (
        SyntaxError,
        ValueError,
        ArithmeticError,
        OverflowError,
        InvalidOperation,
    ) as error:
        return {"error": f"Invalid arithmetic expression: {error}"}
