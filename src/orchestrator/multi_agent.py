"""Stage 3 planner and runner for several selected specialized agents.

This stage deliberately uses a simple in-code agent catalog. It demonstrates
selection, parallel work, and dependent sequential work; Stage 4 will replace
this catalog and coordinator with a discoverable registry and dedicated engine.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

from ..agents import (
    Agent,
    AgentResult,
    CalculatorAgent,
    DataAnalysisAgent,
    ReportAgent,
    ResearchAgent,
    WeatherAgent,
)
from ..llm.prompts import (
    DIRECT_ANSWER_SYSTEM_PROMPT,
    MULTI_AGENT_FINAL_SYSTEM_PROMPT,
    build_multi_agent_planner_prompt,
)

LOGGER = logging.getLogger(__name__)
_TASK_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")
_LIKELY_AGENT_REQUEST = re.compile(
    r"\b(weather|temperature|forecast|research|search|look up|calculate|compute|"
    r"evaluate|analysis|analyze|analyse|report|summarize|summary|places)\b",
    re.IGNORECASE,
)


class TextGenerator(Protocol):
    """Minimal LLM interface used by the planner and final response step."""

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Return one response from the configured language model."""


class PlanningError(ValueError):
    """Raised when the model plan is malformed, unsafe, or unroutable."""


@dataclass(frozen=True)
class AgentTask:
    """One planned agent call and the earlier task IDs it needs."""

    task_id: str
    agent_name: str
    task_input: dict[str, Any]
    depends_on: tuple[str, ...]


@dataclass(frozen=True)
class ExecutionPlan:
    """Validated strategy and ordered tasks selected for one user request."""

    strategy: str
    tasks: tuple[AgentTask, ...]


@dataclass(frozen=True)
class Stage3Result:
    """Plan, task outcomes, and final user-facing answer for one request."""

    plan: ExecutionPlan
    task_results: dict[str, AgentResult]
    response: str


def build_default_agents() -> dict[str, Agent]:
    """Create the Stage 3 catalog of reusable specialized agent instances."""
    agents: list[Agent] = [
        CalculatorAgent(),
        WeatherAgent(),
        ResearchAgent(),
        DataAnalysisAgent(),
        ReportAgent(),
    ]
    return {agent.name: agent for agent in agents}


class MultiAgentCoordinator:
    """Ask Qwen for a plan, run only selected agents, then synthesize results."""

    def __init__(
        self,
        llm: TextGenerator,
        agents: dict[str, Agent] | None = None,
        *,
        max_concurrent_agents: int = 4,
    ) -> None:
        """Store the shared model client, catalog, and concurrency limit."""
        if max_concurrent_agents < 1:
            raise ValueError("max_concurrent_agents must be at least one.")
        self.llm = llm
        self.agents = agents if agents is not None else build_default_agents()
        self.max_concurrent_agents = max_concurrent_agents

    async def handle(self, user_request: str) -> Stage3Result:
        """Plan one request, run selected tasks, and ask Qwen for a final answer.

        ``async`` lets independent I/O-bound agents overlap. Each agent's
        existing synchronous ``run`` method executes in a worker thread via
        ``asyncio.to_thread``; the command-line interface awaits this method
        with ``asyncio.run``. Dependent tasks are not scheduled until their
        prerequisites have completed successfully.
        """
        if not isinstance(user_request, str) or not user_request.strip():
            raise ValueError("Enter a non-empty request.")
        plan = self._create_plan(user_request)
        LOGGER.info("Execution strategy: %s", plan.strategy)
        selected_agents = ", ".join(task.agent_name for task in plan.tasks) or "none"
        LOGGER.info("Selected agents: %s", selected_agents)

        if plan.strategy == "direct":
            direct_answer = self.llm.generate(
                user_request,
                system_prompt=DIRECT_ANSWER_SYSTEM_PROMPT,
            )
            return Stage3Result(plan, {}, direct_answer)

        task_results = await self._execute(plan)
        final_prompt = self._build_final_prompt(user_request, plan, task_results)
        response = self.llm.generate(
            final_prompt,
            system_prompt=MULTI_AGENT_FINAL_SYSTEM_PROMPT,
        )
        return Stage3Result(plan, task_results, response)

    def _create_plan(self, user_request: str) -> ExecutionPlan:
        """Request structured routing from Qwen and validate before execution."""
        descriptions = [
            f"{agent.name}: {agent.description} Instructions: {agent.instructions}"
            for agent in self.agents.values()
        ]
        base_system_prompt = build_multi_agent_planner_prompt(descriptions)
        planner_input = user_request
        last_error: PlanningError | None = None
        for attempt in range(2):
            raw_plan = self.llm.generate(planner_input, system_prompt=base_system_prompt)
            plan_data = _find_plan_object(raw_plan)
            if plan_data is None:
                # If Qwen answers normally for a general question, do not force
                # an agent call. A likely tool request must have a valid plan.
                if not _LIKELY_AGENT_REQUEST.search(user_request):
                    return ExecutionPlan("direct", ())
                last_error = PlanningError(
                    "Qwen did not return a valid multi-agent plan; no agent was run."
                )
            else:
                try:
                    return _validate_plan(plan_data, set(self.agents))
                except PlanningError as exc:
                    last_error = exc

            if attempt == 0:
                LOGGER.warning("Planner output was invalid (%s); requesting one corrected plan", last_error)
                planner_input = (
                    f"Original user request:\n{user_request}\n\n"
                    f"Previous plan response:\n{raw_plan}\n\n"
                    f"Validation problem:\n{last_error}\n\n"
                    "Return a corrected JSON plan for the original request."
                )
        raise last_error or PlanningError("Qwen did not return a valid multi-agent plan.")

    async def _execute(self, plan: ExecutionPlan) -> dict[str, AgentResult]:
        """Run ready tasks and mark dependent tasks skipped after failures."""
        pending = list(plan.tasks)
        results: dict[str, AgentResult] = {}
        semaphore = asyncio.Semaphore(self.max_concurrent_agents)

        while pending:
            # A dependent task cannot run with missing or failed upstream data.
            blocked = [
                task for task in pending
                if any(dependency in results and not results[dependency].success
                       for dependency in task.depends_on)
            ]
            for task in blocked:
                failed_dependencies = [
                    dependency for dependency in task.depends_on
                    if dependency in results and not results[dependency].success
                ]
                results[task.task_id] = AgentResult(
                    agent_name=task.agent_name,
                    success=False,
                    output={},
                    error=f"Skipped because required task(s) failed: {', '.join(failed_dependencies)}.",
                )
                LOGGER.warning("Task %s (%s) skipped: a dependency failed", task.task_id, task.agent_name)
                pending.remove(task)

            ready = [
                task for task in pending
                if all(dependency in results for dependency in task.depends_on)
            ]
            if not ready:
                if pending:
                    raise PlanningError("No remaining task is ready; the plan contains a dependency cycle.")
                break

            # A sequential plan advances one ready task at a time. Other plans
            # gather all currently ready tasks, bounded by the semaphore.
            batch = ready[:1] if plan.strategy == "sequential" else ready
            batch_results = await asyncio.gather(
                *(self._execute_one(task, results, semaphore) for task in batch)
            )
            for task, agent_result in zip(batch, batch_results):
                results[task.task_id] = agent_result
                pending.remove(task)

        return results

    async def _execute_one(
        self,
        task: AgentTask,
        completed: dict[str, AgentResult],
        semaphore: asyncio.Semaphore,
    ) -> AgentResult:
        """Pass dependency results into one agent and run it off the event loop."""
        agent = self.agents[task.agent_name]
        # Some models still try to write symbolic paths into an input field.
        # Remove those strings: dependency outputs are injected below as real
        # structured data, so placeholder text must never be treated as facts.
        task_input = _sanitize_task_input(task.task_input)
        if task.depends_on:
            task_input["dependencies"] = {
                dependency: _serialize_agent_result(completed[dependency])
                for dependency in task.depends_on
            }
        LOGGER.info("Agent %s (%s) started", task.agent_name, task.task_id)
        async with semaphore:
            try:
                result = await asyncio.to_thread(agent.run, task_input)
            except Exception as exc:  # isolate one agent crash from independent work
                LOGGER.exception("Agent %s (%s) crashed", task.agent_name, task.task_id)
                result = AgentResult(
                    agent_name=task.agent_name,
                    success=False,
                    output={},
                    error=f"Agent failed unexpectedly ({type(exc).__name__}).",
                )
        status = "finished" if result.success else "failed"
        LOGGER.info("Agent %s (%s) %s", task.agent_name, task.task_id, status)
        return result

    @staticmethod
    def _build_final_prompt(
        user_request: str,
        plan: ExecutionPlan,
        task_results: dict[str, AgentResult],
    ) -> str:
        """Serialize only completed task outcomes for Qwen's final response."""
        task_data = []
        for task in plan.tasks:
            task_data.append({
                "task_id": task.task_id,
                "agent": task.agent_name,
                "depends_on": list(task.depends_on),
                "result": _serialize_agent_result(task_results[task.task_id]),
            })
        return (
            f"Original user request:\n{user_request}\n\n"
            f"Validated execution plan:\n{json.dumps({'strategy': plan.strategy, 'tasks': task_data}, ensure_ascii=False)}"
        )


def _find_plan_object(text: str) -> dict[str, object] | None:
    """Locate a JSON plan object even if Qwen surrounds it with code fences."""
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "strategy" in value and "tasks" in value:
            return value
    return None


def _validate_plan(raw: dict[str, object], available_agents: set[str]) -> ExecutionPlan:
    """Validate strategy, task shape, agent names, and dependency order."""
    strategy = raw.get("strategy")
    raw_tasks = raw.get("tasks")
    if strategy not in {"direct", "single", "parallel", "sequential"}:
        raise PlanningError("The plan strategy must be direct, single, parallel, or sequential.")
    if not isinstance(raw_tasks, list):
        raise PlanningError("The plan tasks field must be a list.")
    if len(raw_tasks) > 5:
        raise PlanningError("A Stage 3 plan may contain at most five tasks.")

    tasks: list[AgentTask] = []
    seen_ids: set[str] = set()
    for raw_task in raw_tasks:
        if not isinstance(raw_task, dict):
            raise PlanningError("Each planned task must be a JSON object.")
        task_id = raw_task.get("id")
        agent_name = raw_task.get("agent")
        task_input = raw_task.get("input")
        dependencies = raw_task.get("depends_on")
        if not isinstance(task_id, str) or not _TASK_ID_PATTERN.fullmatch(task_id):
            raise PlanningError("Task IDs must start with a letter and contain at most 40 safe characters.")
        if task_id in seen_ids:
            raise PlanningError(f"The plan repeats task ID '{task_id}'.")
        if not isinstance(agent_name, str) or agent_name not in available_agents:
            raise PlanningError(f"The plan selected an unavailable agent: {agent_name!r}.")
        if not isinstance(task_input, dict):
            raise PlanningError(f"Task '{task_id}' input must be a JSON object.")
        if not isinstance(dependencies, list) or not all(isinstance(item, str) for item in dependencies):
            raise PlanningError(f"Task '{task_id}' depends_on must be a list of task IDs.")
        if len(set(dependencies)) != len(dependencies):
            raise PlanningError(f"Task '{task_id}' lists a dependency more than once.")
        if task_id in dependencies or any(dependency not in seen_ids for dependency in dependencies):
            raise PlanningError(f"Task '{task_id}' dependencies must refer to earlier task IDs.")
        tasks.append(
            AgentTask(task_id, agent_name, _sanitize_task_input(task_input), tuple(dependencies))
        )
        seen_ids.add(task_id)

    if strategy == "direct" and tasks:
        raise PlanningError("A direct plan cannot include agent tasks.")
    if strategy == "single" and (len(tasks) != 1 or tasks[0].depends_on):
        raise PlanningError("A single plan must contain exactly one independent task.")
    if strategy == "parallel" and (len(tasks) < 2 or any(task.depends_on for task in tasks)):
        raise PlanningError("A parallel plan needs at least two independent tasks.")
    if strategy == "sequential" and len(tasks) < 2:
        raise PlanningError("A sequential plan needs at least two tasks.")
    if strategy != "direct" and not tasks:
        raise PlanningError("A non-direct plan must select at least one task.")
    return ExecutionPlan(str(strategy), tuple(tasks))


def _serialize_agent_result(result: AgentResult) -> dict[str, object]:
    """Convert the shared result dataclass into JSON-compatible primitives."""
    return {
        "agent_name": result.agent_name,
        "success": result.success,
        "output": result.output,
        "error": result.error,
    }


def _sanitize_task_input(task_input: dict[str, Any]) -> dict[str, Any]:
    """Remove dependency-reference strings and preserve ordinary task values."""
    sanitized: dict[str, Any] = {}
    for key, value in task_input.items():
        cleaned = _sanitize_value(value)
        if cleaned is not _OMIT_VALUE:
            sanitized[key] = cleaned
    return sanitized


_OMIT_VALUE = object()


def _sanitize_value(value: Any) -> Any:
    """Drop model-written pseudo paths recursively from input dictionaries."""
    if isinstance(value, str) and ("dependencies." in value or value.startswith("${")):
        return _OMIT_VALUE
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            child = _sanitize_value(item)
            if child is not _OMIT_VALUE:
                cleaned[key] = child
        return cleaned
    if isinstance(value, list):
        return [child for item in value if (child := _sanitize_value(item)) is not _OMIT_VALUE]
    return value
