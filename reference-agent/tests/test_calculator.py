import math

import pytest

from reference_agent.tools.calculator import safe_eval


@pytest.mark.parametrize(("expression", "expected"), [
    ("(123 * 456 + 789) / 3", 18959.0),
    ("sqrt(16) + pow(2, 3)", 12),
    ("sin(pi / 2) + cos(0) + tan(0)", 2),
    ("round(log(e) + abs(-2.5), 1)", 3.5),
    ("-2**2 + +3", -1),
])
def test_documented_arithmetic(expression, expected):
    assert math.isclose(safe_eval(expression), expected)


@pytest.mark.parametrize("expression", [
    "price", "max(1, 2)", "[2]", "True", "2**101", "pow(2, 101)",
    "1e101", "1e90 * 1e90", "1+" * 32 + "1", "1" * 257,
])
def test_rejects_unsupported_or_out_of_bounds_expression(expression):
    with pytest.raises(ValueError):
        safe_eval(expression)
