"""Tests for Stage 4 agent registration and capability discovery."""

from __future__ import annotations

import unittest

from src.agents import Agent, AgentResult
from src.registry import (
    AgentDefinition,
    AgentRegistry,
    AgentRegistryError,
    UnknownAgentError,
    create_default_registry,
)


class ExampleAgent(Agent):
    """A minimal agent implementation for registry-only tests."""

    name = "example"
    description = "An example test agent."

    def run(self, task_input: dict[str, object]) -> AgentResult:
        return AgentResult(self.name, True, {"received": task_input})


def _definition(name: str = "example", capabilities: tuple[str, ...] = ("demo",)) -> AgentDefinition:
    """Build valid metadata so each test can focus on one registry behavior."""
    agent = ExampleAgent()
    return AgentDefinition(
        name=name,
        description=agent.description,
        responsibility="Returns the input for a registry test.",
        capabilities=capabilities,
        tools=("example tool",),
        agent=agent,
    )


class AgentRegistryTests(unittest.TestCase):
    """Verify registration, lookup, listing, discovery, and error messages."""

    def test_register_get_and_list_agents(self) -> None:
        registry = AgentRegistry()
        registry.register(_definition())
        self.assertEqual(registry.get("example").name, "example")
        self.assertEqual([item.name for item in registry.list_agents()], ["example"])

    def test_duplicate_registration_is_rejected(self) -> None:
        registry = AgentRegistry()
        registry.register(_definition())
        with self.assertRaisesRegex(AgentRegistryError, "already registered"):
            registry.register(_definition())

    def test_unknown_agent_reports_available_names(self) -> None:
        registry = AgentRegistry()
        registry.register(_definition())
        with self.assertRaisesRegex(UnknownAgentError, "Available agents: example"):
            registry.get("missing")

    def test_discover_by_capability_and_query(self) -> None:
        registry = AgentRegistry()
        registry.register(_definition())
        exact = registry.discover_by_capability("DEMO")
        ranked = registry.discover("demo example")
        self.assertEqual([item.name for item in exact], ["example"])
        self.assertEqual([item.name for item in ranked], ["example"])

    def test_default_registry_describes_all_five_agents(self) -> None:
        registry = create_default_registry()
        self.assertEqual(
            {item.name for item in registry.list_agents()},
            {"calculator", "weather", "research", "data_analysis", "report"},
        )


if __name__ == "__main__":
    unittest.main()
