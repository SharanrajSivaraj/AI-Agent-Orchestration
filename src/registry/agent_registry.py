"""Register and discover specialized agents by identity and capability."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..agents import Agent


class AgentRegistryError(ValueError):
    """Base error for invalid registration or discovery requests."""


class UnknownAgentError(AgentRegistryError):
    """Raised when a plan names an agent that is not registered."""


@dataclass(frozen=True)
class AgentDefinition:
    """Description and runtime handle for one agent available to the system."""

    name: str
    description: str
    responsibility: str
    capabilities: tuple[str, ...]
    tools: tuple[str, ...]
    agent: Agent = field(repr=False, compare=False)
    metadata: dict[str, Any] = field(default_factory=dict)


class AgentRegistry:
    """Store agents by unique name and support capability-based discovery."""

    def __init__(self) -> None:
        """Start with an empty registry so callers explicitly register agents."""
        self._agents: dict[str, AgentDefinition] = {}

    def register(self, definition: AgentDefinition) -> None:
        """Validate metadata and add one agent; duplicate names are rejected."""
        name = definition.name.strip()
        if not name:
            raise AgentRegistryError("An agent must have a non-empty name.")
        if name in self._agents:
            raise AgentRegistryError(f"Agent '{name}' is already registered.")
        if definition.agent.name != name:
            raise AgentRegistryError(
                f"Registry name '{name}' does not match implementation name '{definition.agent.name}'."
            )
        if not definition.description.strip() or not definition.responsibility.strip():
            raise AgentRegistryError("Every registered agent needs a description and responsibility.")
        if not definition.capabilities:
            raise AgentRegistryError(f"Agent '{name}' must declare at least one capability.")
        self._agents[name] = definition

    def get(self, name: str) -> AgentDefinition:
        """Return one exact-name match or raise a helpful unknown-agent error."""
        try:
            return self._agents[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._agents)) or "none"
            raise UnknownAgentError(
                f"Agent '{name}' is not registered. Available agents: {available}."
            ) from exc

    def list_agents(self) -> tuple[AgentDefinition, ...]:
        """Return a stable, alphabetically ordered snapshot of all agents."""
        return tuple(self._agents[name] for name in sorted(self._agents))

    def discover_by_capability(self, capability: str) -> tuple[AgentDefinition, ...]:
        """Find all agents that explicitly declare a requested capability."""
        requested = capability.strip().casefold()
        if not requested:
            raise AgentRegistryError("Provide a non-empty capability to discover.")
        return tuple(
            definition
            for definition in self.list_agents()
            if requested in {item.casefold() for item in definition.capabilities}
        )

    def discover(self, query: str) -> tuple[AgentDefinition, ...]:
        """Rank agents by overlap between query terms and their metadata words."""
        words = {word.casefold() for word in query.split() if len(word) > 2}
        if not words:
            return ()
        scored: list[tuple[int, AgentDefinition]] = []
        for definition in self.list_agents():
            searchable = " ".join(
                (definition.name, definition.description, definition.responsibility, *definition.capabilities)
            ).casefold()
            score = sum(1 for word in words if word in searchable)
            if score:
                scored.append((score, definition))
        scored.sort(key=lambda item: (-item[0], item[1].name))
        return tuple(definition for _score, definition in scored)

    def describe_for_planner(self) -> list[str]:
        """Build human-readable capability lines for a model planning prompt."""
        return [
            f"{item.name}: {item.responsibility}; description: {item.description}; "
            f"capabilities: {', '.join(item.capabilities)}; tools: {', '.join(item.tools)}"
            for item in self.list_agents()
        ]
