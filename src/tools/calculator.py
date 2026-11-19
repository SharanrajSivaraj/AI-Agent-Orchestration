"""A safe arithmetic tool that evaluates a small allow-list of math syntax.

The tool parses expressions into Python's abstract syntax tree (AST), then
calculates only numeric constants and selected arithmetic operators. It never
uses ``eval`` and cannot access names, functions, files, attributes, or shell
commands from an LLM-generated expression.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Callable


class CalculatorInputError(ValueError):
    """Raised when an expression is malformed or uses a forbidden operation."""


# Each dictionary entry maps an AST operator node to the one numeric operation
# the tool allows. Keeping this list explicit is the main execution safeguard.
_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MAX_EXPRESSION_LENGTH = 256
_MAX_AST_NODES = 64
_MAX_POWER_EXPONENT = 100
_MAX_ABSOLUTE_RESULT = 1e100


def calculate(expression: str) -> int | float:
    """Return the arithmetic result for a validated expression string.

    Parentheses, numeric literals, unary signs, and basic arithmetic are
    accepted. The expression length, AST size, exponent, and numeric magnitude
    are limited so malformed or enormous model-generated inputs fail quickly.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise CalculatorInputError("Enter a non-empty arithmetic expression.")
    expression = expression.strip()
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise CalculatorInputError("The expression is too long (maximum 256 characters).")
    try:
        parsed = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculatorInputError("The expression is not valid arithmetic syntax.") from exc
    if sum(1 for _ in ast.walk(parsed)) > _MAX_AST_NODES:
        raise CalculatorInputError("The expression is too complex to calculate safely.")
    result = _evaluate_node(parsed.body)
    if isinstance(result, float) and not math.isfinite(result):
        raise CalculatorInputError("The result is not a finite number.")
    if abs(result) > _MAX_ABSOLUTE_RESULT:
        raise CalculatorInputError("The result is too large for this calculator.")
    return result


def _evaluate_node(node: ast.expr) -> int | float:
    """Evaluate one approved AST node and reject every unknown syntax node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        # bool is a subclass of int in Python, but words such as True are not
        # meaningful numeric inputs for this calculator and are rejected.
        if isinstance(node.value, bool):
            raise CalculatorInputError("Boolean values are not accepted as numbers.")
        if isinstance(node.value, int) and node.value.bit_length() > 256:
            raise CalculatorInputError("A numeric literal is too large.")
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise CalculatorInputError("Numeric literals must be finite.")
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POWER_EXPONENT:
            raise CalculatorInputError("Exponents must be between -100 and 100.")
        try:
            result = _BINARY_OPERATORS[type(node.op)](left, right)
        except (ArithmeticError, OverflowError) as exc:
            raise CalculatorInputError(f"That arithmetic operation failed: {exc}.") from exc
        if not isinstance(result, (int, float)) or isinstance(result, bool):
            raise CalculatorInputError("Complex or non-numeric results are not supported.")
        return result

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_node(node.operand))

    # Names, function calls, attributes, comparisons, and containers end here;
    # none of these can be interpreted as a calculator request.
    raise CalculatorInputError(
        "Only numbers, parentheses, +, -, *, /, //, %, and ** are supported."
    )
