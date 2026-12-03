"""Execute routed task graphs with concurrency, dependencies, timeouts, and retries."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from ..agents import AgentResult
from ..monitoring.structured_logger import StructuredLogger
from .models import RoutedPlan, RoutedTask, TaskExecutionRecord

LOGGER = logging.getLogger(__name__)


class ExecutionEngine:
    """Run ready independent agents together and block tasks on failed inputs."""

    def __init__(
        self,
        *,
        event_logger: StructuredLogger | None = None,
        max_parallel_agents: int = 4,
        agent_timeout_seconds: float = 45.0,
        max_retries_per_task: int = 1,
    ) -> None:
        """Set resource limits for active agents, per-call timeout, and retries."""
        if max_parallel_agents < 1:
            raise ValueError("max_parallel_agents must be at least one.")
        if agent_timeout_seconds <= 0:
            raise ValueError("agent_timeout_seconds must be greater than zero.")
        if max_retries_per_task < 0:
            raise ValueError("max_retries_per_task cannot be negative.")
        self.event_logger = event_logger
        self.max_parallel_agents = max_parallel_agents
        self.agent_timeout_seconds = agent_timeout_seconds
        self.max_retries_per_task = max_retries_per_task

    async def execute(self, plan: RoutedPlan, *, execution_id: str) -> tuple[TaskExecutionRecord, ...]:
        """Run a task graph in dependency-ready waves and preserve every outcome.

        Each loop iteration is one "wave":

        1. Skip every pending task whose prerequisite failed or was skipped
           (unless its registry entry allows partial dependencies, as Report does).
        2. Collect every pending task whose prerequisites have all finished.
        3. Run that set concurrently, at most ``max_parallel_agents`` at once.

        The loop ends when nothing is pending. Every task ends with exactly one
        record: succeeded, failed, timed_out or skipped.
        """
        pending = list(plan.tasks)
        records: dict[str, TaskExecutionRecord] = {}
        semaphore = asyncio.Semaphore(self.max_parallel_agents)

        while pending:
            # A failed or skipped prerequisite makes its dependent task
            # impossible to execute with trustworthy input, so mark it skipped.
            blocked = [
                item for item in pending
                if not item.definition.metadata.get("allow_partial_dependencies", False)
                if any(
                    dependency in records and records[dependency].status != "succeeded"
                    for dependency in item.task.depends_on
                )
            ]
            for item in blocked:
                failed_dependencies = [
                    dependency
                    for dependency in item.task.depends_on
                    if dependency in records and records[dependency].status != "succeeded"
                ]
                record = _skipped_record(item, failed_dependencies)
                records[item.task.task_id] = record
                self._log(
                    "task.skipped",
                    execution_id,
                    task_id=item.task.task_id,
                    agent_name=item.definition.name,
                    failed_dependencies=failed_dependencies,
                    error=record.error,
                )
                pending.remove(item)

            ready = [
                item for item in pending
                if all(dependency in records for dependency in item.task.depends_on)
            ]
            if not ready:
                if pending:
                    raise RuntimeError("Execution stopped because no remaining task was dependency-ready.")
                break

            # All currently ready tasks have their inputs. They are independent
            # at this point and can run concurrently up to the configured limit.
            wave = await asyncio.gather(
                *(self._run_one(item, records, semaphore, execution_id) for item in ready)
            )
            for item, record in zip(ready, wave):
                records[item.task.task_id] = record
                pending.remove(item)

        # Keep output stable in plan order even though parallel work finishes
        # in whichever order its tools complete.
        return tuple(records[item.task.task_id] for item in plan.tasks)

    async def _run_one(
        self,
        routed_task: RoutedTask,
        completed: dict[str, TaskExecutionRecord],
        semaphore: asyncio.Semaphore,
        execution_id: str,
    ) -> TaskExecutionRecord:
        """Call one agent with its true prerequisite outputs and bounded retries."""
        task = routed_task.task
        # Include successful ancestors as well as direct prerequisites. A
        # report depending on analysis may also need the research result from
        # which that analysis was computed.
        dependency_ids = _dependency_closure(routed_task, completed)
        dependency_payload = {
            dependency: _dependency_result(completed[dependency])
            for dependency in dependency_ids
        }
        task_input: dict[str, Any] = dict(task.task_input)
        if dependency_payload:
            task_input["dependencies"] = dependency_payload

        started = _timestamp()
        attempts = 0
        final_result: AgentResult | None = None
        final_error: str | None = None
        final_status = "failed"

        async with semaphore:
            while attempts <= self.max_retries_per_task:
                attempts += 1
                self._log(
                    "agent.execution_started",
                    execution_id,
                    task_id=task.task_id,
                    agent_name=routed_task.definition.name,
                    attempt=attempts,
                    dependencies=list(task.depends_on),
                )
                self._log(
                    "tool.invocation",
                    execution_id,
                    task_id=task.task_id,
                    agent_name=routed_task.definition.name,
                    tools=list(routed_task.definition.tools),
                )
                try:
                    # The agent interface is synchronous because its tools use
                    # urllib. A worker thread lets other ready agents progress.
                    # Note: on timeout, wait_for stops waiting but cannot kill
                    # the worker thread; it finishes in the background and its
                    # result is discarded. Tools have their own 15 s HTTP limit.
                    final_result = await asyncio.wait_for(
                        asyncio.to_thread(routed_task.definition.agent.run, task_input),
                        timeout=self.agent_timeout_seconds,
                    )
                    if not isinstance(final_result, AgentResult):
                        raise TypeError("Agent.run must return an AgentResult instance.")
                    if final_result.agent_name != routed_task.definition.name:
                        raise ValueError("AgentResult name did not match the registered agent.")
                    if final_result.success:
                        final_status = "succeeded"
                        final_error = None
                        break
                    final_status = "failed"
                    final_error = final_result.error or "The agent returned an unsuccessful result."
                    if not _is_retryable_error(final_error) or attempts > self.max_retries_per_task:
                        break
                except asyncio.TimeoutError:
                    final_status = "timed_out"
                    final_error = f"Agent exceeded the {self.agent_timeout_seconds:g}-second timeout."
                    final_result = None
                    if attempts > self.max_retries_per_task:
                        break
                except Exception as exc:
                    LOGGER.exception("Agent %s failed", routed_task.definition.name)
                    final_status = "failed"
                    final_error = f"Agent raised {type(exc).__name__}: {exc}"
                    final_result = None
                    if attempts > self.max_retries_per_task:
                        break

                self._log(
                    "agent.retry",
                    execution_id,
                    task_id=task.task_id,
                    agent_name=routed_task.definition.name,
                    next_attempt=attempts + 1,
                    error=final_error,
                )

        record = TaskExecutionRecord(
            task_id=task.task_id,
            agent_name=routed_task.definition.name,
            status=final_status,
            attempts=attempts,
            started_at=started,
            completed_at=_timestamp(),
            depends_on=task.depends_on,
            tools=routed_task.definition.tools,
            result=final_result,
            error=final_error,
        )
        self._log(
            "agent.execution_completed",
            execution_id,
            task_id=task.task_id,
            agent_name=routed_task.definition.name,
            status=record.status,
            attempts=record.attempts,
            output=final_result.output if final_result is not None else {},
            error=record.error,
        )
        return record

    def _log(self, event: str, execution_id: str, **details: Any) -> None:
        """Forward one event to the optional structured execution logger."""
        if self.event_logger is not None:
            self.event_logger.log(event, execution_id=execution_id, **details)


def _dependency_result(record: TaskExecutionRecord) -> dict[str, object]:
    """Serialize one successful prerequisite into the next agent's input."""
    return {
        "agent_name": record.agent_name,
        "success": record.status == "succeeded",
        "output": record.result.output if record.result is not None else {},
        "error": record.error,
    }


def _dependency_closure(
    routed_task: RoutedTask,
    completed: dict[str, TaskExecutionRecord],
) -> tuple[str, ...]:
    """Return direct and transitive prerequisite IDs once, in stable order."""
    # The routed task carries only itself; ancestors are recovered from the
    # completed records, whose dependency lists preserve the validated graph.
    found: list[str] = []

    def add(task_id: str) -> None:
        record = completed[task_id]
        for ancestor in record.depends_on:
            add(ancestor)
        if task_id not in found:
            found.append(task_id)

    for task_id in routed_task.task.depends_on:
        add(task_id)
    return tuple(found)


def _skipped_record(item: RoutedTask, failed_dependencies: list[str]) -> TaskExecutionRecord:
    """Create a clear record for a task blocked by one or more failures."""
    return TaskExecutionRecord(
        task_id=item.task.task_id,
        agent_name=item.definition.name,
        status="skipped",
        attempts=0,
        started_at=None,
        completed_at=_timestamp(),
        depends_on=item.task.depends_on,
        tools=item.definition.tools,
        result=None,
        error=f"Skipped because required task(s) failed: {', '.join(failed_dependencies)}.",
    )


def _timestamp() -> str:
    """Return a consistent UTC timestamp for execution records."""
    return datetime.now(timezone.utc).isoformat()


def _is_retryable_error(message: str) -> bool:
    """Retry only likely transient connection, rate-limit, or server failures."""
    normalized = message.casefold()
    return (
        "could not reach" in normalized
        or "timed out" in normalized
        or "timeout" in normalized
        or "http 429" in normalized
        or any(f"http {code}" in normalized for code in range(500, 600))
    )
