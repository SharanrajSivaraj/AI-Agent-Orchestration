"""Construct the Stage 4 components with one shared Qwen client and registry."""

from __future__ import annotations

from pathlib import Path

from ..llm import QwenClient
from ..monitoring import StructuredLogger
from ..registry import create_default_registry
from .agent_router import AgentRouter
from .execution_engine import ExecutionEngine
from .result_aggregator import ResultAggregator
from .stage4_orchestrator import Stage4Orchestrator
from .task_planner import TextGenerator, TaskPlanner


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def create_stage4_orchestrator(
    *,
    llm: TextGenerator | None = None,
    log_path: str | Path | None = None,
    max_parallel_agents: int = 4,
    agent_timeout_seconds: float = 45.0,
    max_retries_per_task: int = 1,
) -> Stage4Orchestrator:
    """Build the registry, planner, router, engine, aggregator, and logger.

    The optional LLM argument is shared by planning and response synthesis.
    Tests can provide a fake model; the terminal and UI use ``QwenClient``.
    """
    client = llm or QwenClient()
    destination = Path(log_path) if log_path is not None else PROJECT_ROOT / "logs" / "stage4.jsonl"
    if not destination.is_absolute():
        destination = PROJECT_ROOT / destination
    event_logger = StructuredLogger(destination)
    registry = create_default_registry()
    planner = TaskPlanner(client, event_logger=event_logger)
    router = AgentRouter(registry, event_logger=event_logger)
    engine = ExecutionEngine(
        event_logger=event_logger,
        max_parallel_agents=max_parallel_agents,
        agent_timeout_seconds=agent_timeout_seconds,
        max_retries_per_task=max_retries_per_task,
    )
    aggregator = ResultAggregator(event_logger=event_logger)
    return Stage4Orchestrator(
        llm=client,
        registry=registry,
        planner=planner,
        router=router,
        execution_engine=engine,
        result_aggregator=aggregator,
        event_logger=event_logger,
    )
