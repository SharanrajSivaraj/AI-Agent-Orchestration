"""Shared shape for agents that perform one well-defined task.

The base interface gives the orchestrator a consistent way to run different
specialized agents. Stage 2 uses one calculator specialization; later stages
can add more agents without changing the meaning of an agent result.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AgentResult:
    """A structured success or failure returned from any specialized agent.

    ``output`` contains task-specific values only when successful. ``error``
    contains a user-safe explanation when the agent could not do its work; the
    orchestrator can pass either result to Qwen for a clear final response.
    """

    agent_name: str
    success: bool
    output: dict[str, Any]
    error: str | None = None


class Agent(ABC):
    """Abstract execution contract shared by specialized agents.

    Every agent provides a stable name and a task-oriented ``run`` method. A
    common contract is useful once routing grows beyond one agent, because the
    caller does not need to know the concrete Python class to invoke it.
    """

    name: str
    description: str
    instructions = "Use only the supplied task input and return a structured AgentResult."

    @abstractmethod
    def run(self, task_input: dict[str, Any]) -> AgentResult:
        """Execute the agent's responsibility using a validated input object."""
        raise NotImplementedError
