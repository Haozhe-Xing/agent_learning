from __future__ import annotations

import ast
import math
import operator

from .base import Tool


def _bounded_power(base: float, exponent: float) -> int | float:
    if abs(exponent) > 100:
        raise ValueError("exponent must be between -100 and 100")
    return base ** exponent


_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: _bounded_power,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "pow": _bounded_power, "abs": abs, "round": round,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_MAX_MAGNITUDE = 10**100


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant):
        value = node.value
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        value = _BINARY[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        value = _UNARY[type(node.op)](_evaluate(node.operand))
    elif isinstance(node, ast.Name) and node.id in _CONSTANTS:
        value = _CONSTANTS[node.id]
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id in _FUNCTIONS and not node.keywords):
        value = _FUNCTIONS[node.func.id](*(_evaluate(arg) for arg in node.args))
    else:
        raise ValueError("unsupported arithmetic expression")
    if type(value) not in (int, float) or not (-_MAX_MAGNITUDE <= value <= _MAX_MAGNITUDE):
        raise ValueError("result must be a finite real number of magnitude at most 10^100")
    return value


def safe_eval(expression: str) -> int | float:
    """Parse a small arithmetic expression using only the operations above."""
    if len(expression) > 256:
        raise ValueError("expression must be at most 256 characters")
    tree = ast.parse(expression.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("expression is too complex")
    return _evaluate(tree.body)


class CalculatorTool(Tool):
    name = "calculator"
    description = "Evaluate a basic arithmetic expression, e.g. '12*8'."
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Arithmetic expression using + - * / % **",
            }
        },
        "required": ["expression"],
    }

    def run(self, expression: str) -> str:
        return str(safe_eval(expression))
