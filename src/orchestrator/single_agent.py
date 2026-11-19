"""Stage 2 flow: ask Qwen whether a calculator agent is needed, then use it.

This module is intentionally small and custom-built. It shows the essential
agent loop—selection, safe tool execution, and response synthesis—without an
agent framework hiding the data flow.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from ..agents import AgentResult, CalculatorAgent
from ..llm.prompts import (
    DIRECT_ANSWER_SYSTEM_PROMPT,
    FINAL_ANSWER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
)


class TextGenerator(Protocol):
    """Minimal interface implemented by ``QwenClient`` and test doubles."""

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Return a model response for one user prompt."""


class PlanningError(ValueError):
    """Raised when Qwen does not provide a valid Stage 2 routing decision."""


@dataclass(frozen=True)
class Stage2Result:
    """Observable outcome of one request, including whether a tool ran."""

    response: str
    agent_result: AgentResult | None


class SingleAgentOrchestrator:
    """Coordinate Qwen's decision, the calculator agent, and final response."""

    def __init__(self, llm: TextGenerator, calculator: CalculatorAgent | None = None) -> None:
        """Keep the LLM and one specialized agent available for each request."""
        self.llm = llm
        self.calculator = calculator or CalculatorAgent()

    def handle(self, user_request: str) -> Stage2Result:
        """Route one natural-language request and return its final response.

        Qwen first emits a small JSON decision. A validated decision either
        goes directly to a general answer, or calls the calculator agent and
        sends the structured agent result back to Qwen for grounded wording.
        """
        if not user_request.strip():
            raise ValueError("Enter a non-empty request.")
        decision = self._plan(user_request)
        if not decision["requires_calculator"]:
            # If Qwen answered in natural language instead of the requested
            # JSON plan, the fallback is allowed only for non-arithmetic asks.
            # A likely calculation request fails closed so we never skip the
            # calculator and accidentally present an unverified number.
            response = self.llm.generate(
                user_request,
                system_prompt=DIRECT_ANSWER_SYSTEM_PROMPT,
            )
            return Stage2Result(response=response, agent_result=None)

        agent_result = self.calculator.run({"expression": decision["expression"]})
        synthesis_prompt = (
            f"User request:\n{user_request}\n\n"
            f"Calculator agent result (JSON):\n{json.dumps({
                'agent_name': agent_result.agent_name,
                'success': agent_result.success,
                'output': agent_result.output,
                'error': agent_result.error,
            }, ensure_ascii=False)}"
        )
        response = self.llm.generate(
            synthesis_prompt,
            system_prompt=FINAL_ANSWER_SYSTEM_PROMPT,
        )
        return Stage2Result(response=response, agent_result=agent_result)

    def _plan(self, user_request: str) -> dict[str, bool | str | None]:
        """Ask Qwen for strict JSON and validate the decision before acting."""
        raw_decision = self.llm.generate(
            user_request,
            system_prompt=PLANNER_SYSTEM_PROMPT,
        )
        parsed = _find_plan_object(raw_decision)
        if parsed is None:
            if _looks_like_arithmetic_request(user_request):
                raise PlanningError(
                    "Qwen did not return a valid calculator selection; no calculation was attempted."
                )
            return {
                "requires_calculator": False,
                "expression": None,
            }
        requires_calculator = parsed.get("requires_calculator")
        expression = parsed.get("expression")
        if not isinstance(requires_calculator, bool):
            raise PlanningError("The calculator selection must include a boolean requires_calculator field.")
        if requires_calculator:
            if not isinstance(expression, str) or not expression.strip():
                raise PlanningError("Qwen selected the calculator but did not provide an expression.")
            return {"requires_calculator": True, "expression": expression.strip()}
        return {"requires_calculator": False, "expression": None}


def _find_plan_object(text: str) -> dict[str, object] | None:
    """Find a JSON object in a plain or fenced model response safely.

    Scanning possible object starts tolerates harmless code fences or Qwen
    reasoning text. The required schema key is checked before any agent can run.
    """
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "requires_calculator" in value:
            return value
    return None


def _looks_like_arithmetic_request(user_request: str) -> bool:
    """Conservatively identify requests that must not bypass the calculator."""
    lower_request = user_request.lower()
    if re.search(r"\b(calculate|compute|evaluate|arithmetic)\b", lower_request):
        return True
    arithmetic_phrase = (
        r"\d+(?:\.\d+)?\s*(?:\+|\-|\*{1,2}|/|//|%|times|plus|minus|"
        r"divided by|multiplied by|modulo)\s*\d+(?:\.\d+)?"
    )
    return bool(re.search(arithmetic_phrase, lower_request))
