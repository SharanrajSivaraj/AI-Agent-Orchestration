"""Deterministic tests for Stage 2 selection, tool execution, and synthesis."""

from __future__ import annotations

import unittest
from typing import Any

from src.agents import CalculatorAgent
from src.orchestrator.single_agent import PlanningError, SingleAgentOrchestrator


class FakeLLM:
    """Return planned responses in order and record each prompt boundary."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls: list[dict[str, str | None]] = []

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        return self.responses.pop(0)


class CountingCalculatorAgent(CalculatorAgent):
    """Track actual executions so tests can prove when the agent did not run."""

    def __init__(self) -> None:
        self.execution_count = 0
        self.expressions: list[str] = []

    def run(self, task_input: dict[str, Any]):
        self.execution_count += 1
        expression = task_input.get("expression")
        if isinstance(expression, str):
            self.expressions.append(expression)
        return super().run(task_input)


class Stage2OrchestratorTests(unittest.TestCase):
    """Check direct response, calculator routing, synthesis, and error paths."""

    def test_request_requiring_calculator_invokes_agent_and_uses_result(self) -> None:
        """Qwen selects math, the agent computes, and Qwen receives the result."""
        llm = FakeLLM([
            '{"requires_calculator": true, "expression": "23 * 47"}',
            "23 times 47 is 1081.",
        ])
        agent = CountingCalculatorAgent()

        result = SingleAgentOrchestrator(llm, agent).handle("What is 23 times 47?")

        self.assertEqual(agent.execution_count, 1)
        self.assertEqual(agent.expressions, ["23 * 47"])
        self.assertTrue(result.agent_result and result.agent_result.success)
        self.assertEqual(result.agent_result.output["value"], 1081)
        self.assertIn('"value": 1081', llm.calls[1]["prompt"] or "")
        self.assertEqual(len(llm.calls), 2)

    def test_request_not_requiring_agent_skips_calculator(self) -> None:
        """General questions take the direct answer path without tool execution."""
        llm = FakeLLM([
            '{"requires_calculator": false, "expression": null}',
            "An agent is software that can work toward a goal using tools.",
        ])
        agent = CountingCalculatorAgent()

        result = SingleAgentOrchestrator(llm, agent).handle("What is an AI agent?")

        self.assertEqual(agent.execution_count, 0)
        self.assertIsNone(result.agent_result)
        self.assertIn("agent", result.response)

    def test_tool_failure_is_passed_to_qwen_without_fabricating_result(self) -> None:
        """A rejected expression reaches synthesis as a failure, not a value."""
        llm = FakeLLM([
            '{"requires_calculator": true, "expression": "open(\'file\')"}',
            "I could not calculate that because the expression uses unsupported syntax.",
        ])
        result = SingleAgentOrchestrator(llm).handle("Calculate this: open file")

        self.assertIsNotNone(result.agent_result)
        self.assertFalse(result.agent_result.success)
        self.assertIsNone(result.agent_result.output.get("value"))
        self.assertIn("Only numbers", llm.calls[1]["prompt"] or "")
        self.assertIn("could not calculate", result.response)

    def test_invalid_model_plan_is_rejected_before_agent_execution(self) -> None:
        """Unexpected or malformed plans never trigger an agent call."""
        llm = FakeLLM(["I think a calculator may help."])
        agent = CountingCalculatorAgent()

        with self.assertRaises(PlanningError):
            SingleAgentOrchestrator(llm, agent).handle("Calculate 23 times 47")

        self.assertEqual(agent.execution_count, 0)

    def test_natural_language_planner_fallback_keeps_general_question_on_direct_path(self) -> None:
        """If Qwen ignores JSON for general knowledge, ask it for a direct answer."""
        llm = FakeLLM([
            "A first natural-language response that is not a routing plan.",
            "A direct answer to the user's question.",
        ])
        agent = CountingCalculatorAgent()

        result = SingleAgentOrchestrator(llm, agent).handle("Explain what an AI agent is.")

        self.assertEqual(agent.execution_count, 0)
        self.assertEqual(result.response, "A direct answer to the user's question.")
        self.assertEqual(len(llm.calls), 2)

    def test_fenced_json_plan_is_accepted(self) -> None:
        """Harmless markdown fences around the requested JSON remain usable."""
        llm = FakeLLM([
            '```json\n{"requires_calculator": false, "expression": null}\n```',
            "A general answer.",
        ])
        result = SingleAgentOrchestrator(llm).handle("Explain a calculator")
        self.assertEqual(result.response, "A general answer.")


if __name__ == "__main__":
    unittest.main()
