"""Typed data structures passed between Stage 4 orchestration components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..agents import AgentResult
from ..registry import AgentDefinition


@dataclass(frozen=True)
class PlannedTask:
    """One model-planned call with literal input and dependency IDs."""

    task_id: str
    agent_name: str
    task_input: dict[str, Any]
    depends_on: tuple[str, ...]


@dataclass(frozen=True)
class TaskPlan:
    """Validated task graph; an empty task tuple means answer directly."""

    tasks: tuple[PlannedTask, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RoutedTask:
    """A plan task paired with the registered agent definition that can run it."""

    task: PlannedTask
    definition: AgentDefinition


@dataclass(frozen=True)
class RoutedPlan:
    """All validated plan tasks mapped to registered agent implementations."""

    tasks: tuple[RoutedTask, ...]


@dataclass(frozen=True)
class TaskExecutionRecord:
    """State and timing information recorded for one planned task."""

    task_id: str
    agent_name: str
    status: str
    attempts: int
    started_at: str | None
    completed_at: str
    depends_on: tuple[str, ...]
    tools: tuple[str, ...]
    result: AgentResult | None
    error: str | None = None


@dataclass(frozen=True)
class AggregatedResults:
    """Summary counts and validated records supplied to the response writer."""

    total: int
    succeeded: int
    failed: int
    skipped: int
    records: tuple[TaskExecutionRecord, ...]


@dataclass(frozen=True)
class OrchestrationResult:
    """Complete, inspectable outcome returned to the CLI and Streamlit UI."""

    execution_id: str
    user_request: str
    plan: TaskPlan
    records: tuple[TaskExecutionRecord, ...]
    aggregate: AggregatedResults
    final_response: str
    overall_status: str
    routing_error: str | None = None
