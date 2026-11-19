"""Agent registration and discovery for the Stage 4 orchestration engine."""

from .agent_registry import (
    AgentDefinition,
    AgentRegistry,
    AgentRegistryError,
    UnknownAgentError,
)
from .default_agents import create_default_registry

__all__ = [
    "AgentDefinition",
    "AgentRegistry",
    "AgentRegistryError",
    "UnknownAgentError",
    "create_default_registry",
]
