"""Map validated plan agent names to registered execution interfaces."""

from __future__ import annotations

from ..monitoring.structured_logger import StructuredLogger
from ..registry import AgentRegistry, UnknownAgentError
from .models import PlannedTask, RoutedPlan, RoutedTask, TaskPlan


class RoutingError(ValueError):
    """A requested agent is not registered or cannot be routed."""


class AgentRouter:
    """Resolve each task through the registry rather than hard-coded branches."""

    def __init__(self, registry: AgentRegistry, event_logger: StructuredLogger | None = None) -> None:
        """Keep the shared registry as the source of available agents."""
        self.registry = registry
        self.event_logger = event_logger

    def route(self, plan: TaskPlan, *, execution_id: str) -> RoutedPlan:
        """Return registered implementations for all tasks or reject the plan."""
        routed: list[RoutedTask] = []
        for task in plan.tasks:
            try:
                definition = self.registry.get(task.agent_name)
            except UnknownAgentError as exc:
                alternatives = self.registry.discover(task.agent_name)
                alternative_names = [item.name for item in alternatives]
                message = str(exc)
                if alternative_names:
                    message += f" Similar registered capabilities: {', '.join(alternative_names)}."
                self._log(
                    "routing.rejected",
                    execution_id,
                    task_id=task.task_id,
                    requested_agent=task.agent_name,
                    alternatives=alternative_names,
                    error=message,
                )
                raise RoutingError(message) from exc
            self._log(
                "agent.selected",
                execution_id,
                task_id=task.task_id,
                agent_name=definition.name,
                capabilities=list(definition.capabilities),
                tools=list(definition.tools),
            )
            routed.append(RoutedTask(task=task, definition=definition))
        return RoutedPlan(tuple(routed))

    def _log(self, event: str, execution_id: str, **details: object) -> None:
        """Write a route decision to the configured execution log."""
        if self.event_logger is not None:
            self.event_logger.log(event, execution_id=execution_id, **details)
