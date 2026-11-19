"""Tests for the restricted arithmetic tool and calculator agent."""

from __future__ import annotations

import unittest

from src.agents import CalculatorAgent
from src.tools import CalculatorInputError, calculate


class CalculatorToolTests(unittest.TestCase):
    """Verify arithmetic results and rejection of unsafe expression syntax."""

    def test_parentheses_and_operator_precedence(self) -> None:
        """Ordinary calculator syntax should follow Python math precedence."""
        self.assertEqual(calculate("(12 + 8) * 3 / 2"), 30)

    def test_exponent_is_bounded(self) -> None:
        """A prompt cannot request an unbounded power operation."""
        with self.assertRaisesRegex(CalculatorInputError, "Exponents"):
            calculate("2 ** 1000")

    def test_code_like_expression_is_rejected(self) -> None:
        """Names and function calls are outside the calculator allow-list."""
        with self.assertRaisesRegex(CalculatorInputError, "Only numbers"):
            calculate("__import__('os').system('echo unsafe')")

    def test_division_by_zero_returns_a_safe_error(self) -> None:
        """Invalid arithmetic becomes a clear tool error instead of a crash."""
        with self.assertRaisesRegex(CalculatorInputError, "arithmetic operation failed"):
            calculate("10 / 0")

    def test_complex_results_are_rejected(self) -> None:
        """The tool returns JSON-friendly real numbers only."""
        with self.assertRaisesRegex(CalculatorInputError, "Complex or non-numeric"):
            calculate("(-1) ** 0.5")

    def test_agent_returns_structured_success_and_failure(self) -> None:
        """The agent contract preserves its expression and tool outcome."""
        agent = CalculatorAgent()
        successful = agent.run({"expression": "6 * 7"})
        failed = agent.run({"expression": "open('secret')"})

        self.assertTrue(successful.success)
        self.assertEqual(successful.output, {"expression": "6 * 7", "value": 42})
        self.assertFalse(failed.success)
        self.assertIsNotNone(failed.error)


if __name__ == "__main__":
    unittest.main()
