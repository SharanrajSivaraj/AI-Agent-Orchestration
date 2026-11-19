"""Specialized agent that runs validated arithmetic through the calculator."""

from __future__ import annotations

from typing import Any

from .base_agent import Agent, AgentResult
from ..tools import CalculatorInputError, calculate


class CalculatorAgent(Agent):
    """Use the restricted calculator tool to answer arithmetic tasks."""

    name = "calculator"
    description = "Calculates arithmetic expressions using a restricted safe math tool."
    instructions = "Use only the validated arithmetic tool; never execute generated code or invent a numeric result."

    def run(self, task_input: dict[str, Any]) -> AgentResult:
        """Validate an expression, call the tool, and return a structured result.

        The caller passes a mapping with an ``expression`` string. Returning a
        failure object instead of crashing lets the orchestrator report tool
        errors and still ask Qwen to explain the result to the user.
        """
        expression = task_input.get("expression")
        if not isinstance(expression, str):
            return AgentResult(
                agent_name=self.name,
                success=False,
                output={},
                error="The calculator agent requires an expression string.",
            )
        try:
            value = calculate(expression)
        except CalculatorInputError as exc:
            return AgentResult(
                agent_name=self.name,
                success=False,
                output={"expression": expression},
                error=str(exc),
            )
        return AgentResult(
            agent_name=self.name,
            success=True,
            output={"expression": expression, "value": value},
        )
