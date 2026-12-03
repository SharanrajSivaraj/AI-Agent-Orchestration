"""Create and validate structured task plans with the local Qwen model.

The model only *proposes* a plan. Python then decides whether it is safe:

1. ``_find_plan_object``   - pull the first JSON object with a ``tasks`` list
                              out of the reply (tolerates code fences or prose).
2. ``_validate_plan``      - task IDs, agent names, input objects, dependency
                              lists, a maximum of 8 tasks, and no cycles.
3. ``_sanitize_input``     - drop placeholder strings such as
                              "dependencies.research"; real upstream results are
                              injected by the execution engine instead.
4. Guard rails for travel-style requests:
   ``_ensure_tourism_research``, ``_attach_requested_weather_window``,
   ``_remove_unsupported_calculations`` (no invented prices) and
   ``_annotate_missing_trip_evidence`` add notes or tasks so the final answer
   cannot claim data the run never retrieved.

An invalid reply gets one repair attempt (the error is sent back to Qwen). If
that also fails, a narrow rule-based travel fallback is tried before giving up.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol

from ..llm.prompts import build_stage4_planner_prompt
from ..monitoring.structured_logger import StructuredLogger
from .models import PlannedTask, TaskPlan

LOGGER = logging.getLogger(__name__)
_TASK_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")
_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?(?![A-Za-z])")
_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "1000",
}
_TRAVEL_WINDOW_PATTERN = re.compile(
    r"\b(?:(?:first|1st|second|2nd|third|3rd|last|final|\d{1,2}(?:st|nd|rd|th)?)\s+week(?:\s+of)?\s+"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)|"
    r"next\s+(?:week|month)|\d{4}-\d{1,2}-\d{1,2})\b",
    re.IGNORECASE,
)
_BRACKET_PLACEHOLDER_PATTERN = re.compile(r"^\[\[.*\]\]$", re.DOTALL)
_SINGLE_BRACKET_PLACEHOLDER_PATTERN = re.compile(
    r"^\[[^\[\]]*(?:dependency|research|summary|result|output|analysis|data)[^\[\]]*\]$",
    re.IGNORECASE | re.DOTALL,
)
_LIKELY_TOOL_REQUEST = re.compile(
    r"\b(weather|temperature|forecast|research|search|look up|calculate|compute|"
    r"evaluate|analysis|analyze|analyse|report|summarize|summary|places)\b",
    re.IGNORECASE,
)
_OMIT_VALUE = object()


class TextGenerator(Protocol):
    """Interface shared by the reusable Qwen client and deterministic tests."""

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Return one model response for a supplied prompt."""


class PlanValidationError(ValueError):
    """Raised when Qwen cannot produce a safe, dependency-valid plan."""


class TaskPlanner:
    """Ask Qwen to decompose a request into validated agent tasks."""

    def __init__(
        self,
        llm: TextGenerator,
        *,
        event_logger: StructuredLogger | None = None,
        max_tasks: int = 8,
    ) -> None:
        """Store the LLM, optional event logger, and plan-size limit."""
        if max_tasks < 1:
            raise ValueError("max_tasks must be at least one.")
        self.llm = llm
        self.event_logger = event_logger
        self.max_tasks = max_tasks

    def plan(
        self,
        user_request: str,
        agent_descriptions: list[str],
        *,
        execution_id: str,
    ) -> TaskPlan:
        """Generate JSON, repair one invalid response, then validate its DAG.

        Agent names are not resolved here. Keeping planning separate from
        routing lets ``AgentRouter`` reject unknown selections explicitly.
        """
        system_prompt = build_stage4_planner_prompt(agent_descriptions)
        planner_input = user_request
        last_error: PlanValidationError | None = None
        for attempt in range(2):
            self._log(
                "llm.request",
                execution_id,
                purpose="task_planning",
                attempt=attempt + 1,
                prompt=planner_input,
                system_prompt=system_prompt,
            )
            raw_response = self.llm.generate(planner_input, system_prompt=system_prompt)
            self._log(
                "llm.response",
                execution_id,
                purpose="task_planning",
                attempt=attempt + 1,
                response=raw_response,
            )
            raw_plan = _find_plan_object(raw_response)
            if raw_plan is None:
                if not _LIKELY_TOOL_REQUEST.search(user_request):
                    # A general question can be answered directly after this
                    # model output is discarded as an invalid plan.
                    return TaskPlan(())
                last_error = PlanValidationError("Qwen did not return a JSON object with a tasks list.")
            else:
                try:
                    validated = _validate_plan(raw_plan, max_tasks=self.max_tasks)
                    travel_plan = _ensure_tourism_research(validated, user_request)
                    safe_plan = _attach_requested_weather_window(travel_plan, user_request)
                    safe_plan = _remove_unsupported_calculations(
                        safe_plan,
                        user_request,
                        event_logger=self.event_logger,
                        execution_id=execution_id,
                    )
                    return _annotate_missing_trip_evidence(safe_plan, user_request)
                except PlanValidationError as exc:
                    last_error = exc

            if attempt == 0:
                LOGGER.warning("Stage 4 planner response was invalid: %s; requesting one correction", last_error)
                planner_input = (
                    f"Original request:\n{user_request}\n\n"
                    f"Previous response:\n{raw_response}\n\n"
                    f"Validation error:\n{last_error}\n\n"
                    "Return a corrected JSON object with a tasks list."
                )
        fallback = _build_safe_trip_fallback(user_request)
        if fallback is not None:
            self._log(
                "planning.fallback_used",
                execution_id,
                reason=str(last_error or "The model returned no valid plan."),
                task_count=len(fallback.tasks),
            )
            return fallback
        raise last_error or PlanValidationError("No valid plan was returned.")

    def _log(self, event: str, execution_id: str, **details: Any) -> None:
        """Write a structured event when logging is configured."""
        if self.event_logger is not None:
            self.event_logger.log(event, execution_id=execution_id, **details)


def _find_plan_object(text: str) -> dict[str, object] | None:
    """Locate a JSON object with a tasks list, even inside harmless code fences."""
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("tasks"), list):
            return value
    return None


def _validate_plan(raw_plan: dict[str, object], *, max_tasks: int) -> TaskPlan:
    """Validate task fields and prove every dependency points to a known task."""
    raw_tasks = raw_plan.get("tasks")
    if not isinstance(raw_tasks, list):
        raise PlanValidationError("The plan tasks value must be a list.")
    if len(raw_tasks) > max_tasks:
        raise PlanValidationError(f"A plan may contain at most {max_tasks} tasks.")

    tasks: list[PlannedTask] = []
    task_ids: set[str] = set()
    for item in raw_tasks:
        if not isinstance(item, dict):
            raise PlanValidationError("Every planned task must be a JSON object.")
        task_id = item.get("id")
        agent_name = item.get("agent")
        task_input = item.get("input", {})
        depends_on = item.get("depends_on", [])
        if not isinstance(task_id, str) or not _TASK_ID_PATTERN.fullmatch(task_id):
            raise PlanValidationError("Task IDs must start with a letter and use at most 40 safe characters.")
        if task_id in task_ids:
            raise PlanValidationError(f"Task ID '{task_id}' is repeated.")
        if not isinstance(agent_name, str) or not agent_name.strip():
            raise PlanValidationError(f"Task '{task_id}' needs an agent name.")
        if not isinstance(task_input, dict):
            raise PlanValidationError(f"Task '{task_id}' input must be a JSON object.")
        if not isinstance(depends_on, list) or not all(isinstance(value, str) for value in depends_on):
            raise PlanValidationError(f"Task '{task_id}' depends_on must be a list of task IDs.")
        if len(set(depends_on)) != len(depends_on) or task_id in depends_on:
            raise PlanValidationError(f"Task '{task_id}' has duplicate or self-referential dependencies.")
        tasks.append(
            PlannedTask(
                task_id=task_id,
                agent_name=agent_name.strip(),
                task_input=_sanitize_input(task_input),
                depends_on=tuple(depends_on),
            )
        )
        task_ids.add(task_id)

    for task in tasks:
        unknown_dependencies = set(task.depends_on) - task_ids
        if unknown_dependencies:
            raise PlanValidationError(
                f"Task '{task.task_id}' depends on unknown task IDs: {', '.join(sorted(unknown_dependencies))}."
            )
    _ensure_acyclic(tasks)
    return TaskPlan(tuple(tasks))


def _ensure_acyclic(tasks: list[PlannedTask]) -> None:
    """Use depth-first traversal to reject dependency cycles before routing."""
    dependencies = {task.task_id: task.depends_on for task in tasks}
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(task_id: str) -> None:
        if task_id in visiting:
            raise PlanValidationError("The task plan contains a dependency cycle.")
        if task_id in visited:
            return
        visiting.add(task_id)
        for dependency in dependencies[task_id]:
            visit(dependency)
        visiting.remove(task_id)
        visited.add(task_id)

    for task_id in dependencies:
        visit(task_id)


def _sanitize_input(value: Any) -> Any:
    """Remove model-written dependency markers; actual results are injected later."""
    if isinstance(value, str) and (
        "dependencies." in value
        or value.startswith("${")
        or _BRACKET_PLACEHOLDER_PATTERN.fullmatch(value.strip())
        or _SINGLE_BRACKET_PLACEHOLDER_PATTERN.fullmatch(value.strip())
    ):
        return _OMIT_VALUE
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            safe_item = _sanitize_input(item)
            if safe_item is not _OMIT_VALUE:
                cleaned[str(key)] = safe_item
        return cleaned
    if isinstance(value, list):
        return [item for entry in value if (item := _sanitize_input(entry)) is not _OMIT_VALUE]
    return value


def _remove_unsupported_calculations(
    plan: TaskPlan,
    user_request: str,
    *,
    event_logger: StructuredLogger | None,
    execution_id: str,
) -> TaskPlan:
    """Drop calculator tasks that invent operands instead of using supplied facts.

    The educational calculator is exact arithmetic, not a source of travel
    prices. Numeric operands must appear in the user's request so an LLM cannot
    turn made-up hotel or food prices into a precise-looking budget.
    """
    user_numbers = _number_values(user_request)
    omitted_ids: set[str] = set()
    notes = list(plan.notes)
    for task in plan.tasks:
        if task.agent_name != "calculator":
            continue
        expression = task.task_input.get("expression")
        expression_numbers = set(_NUMBER_PATTERN.findall(expression)) if isinstance(expression, str) else set()
        unsupported = sorted(expression_numbers - user_numbers, key=float)
        has_non_numeric_terms = (
            not isinstance(expression, str)
            or not expression_numbers
            or bool(re.search(r"[^0-9\s().+\-*/%]", expression))
        )
        if not unsupported and not has_non_numeric_terms:
            continue
        omitted_ids.add(task.task_id)
        reason = (
            f"unsupported numeric values ({', '.join(unsupported)})"
            if unsupported
            else "unresolved cost variables instead of numeric prices"
        )
        note = (
            f"Calculator task '{task.task_id}' was omitted because it used {reason} "
            "not supplied in the request. "
            "No cost total can be calculated from unsupported price assumptions."
        )
        notes.append(note)
        if event_logger is not None:
            event_logger.log(
                "planning.task_omitted",
                execution_id=execution_id,
                task_id=task.task_id,
                agent_name=task.agent_name,
                reason=note,
            )

    if not omitted_ids:
        return plan
    remaining_ids = {task.task_id for task in plan.tasks} - omitted_ids
    remaining_tasks = tuple(
        PlannedTask(
            task_id=task.task_id,
            agent_name=task.agent_name,
            task_input=task.task_input,
            depends_on=tuple(dep for dep in task.depends_on if dep in remaining_ids),
        )
        for task in plan.tasks
        if task.task_id in remaining_ids
    )
    return TaskPlan(remaining_tasks, tuple(notes))


def _number_values(text: str) -> set[str]:
    """Find digit literals and common simple number words in user text."""
    values = set(_NUMBER_PATTERN.findall(text))
    values.update(
        number
        for word in re.findall(r"[a-z]+", text.casefold())
        if (number := _NUMBER_WORDS.get(word)) is not None
    )
    return values


def _attach_requested_weather_window(plan: TaskPlan, user_request: str) -> TaskPlan:
    """Mark date-specific trip weather requests that current-conditions cannot answer."""
    if not re.search(r"\b(weather|climate|forecast|dates?|go there|trip|travel)\b", user_request, re.IGNORECASE):
        return plan
    match = _TRAVEL_WINDOW_PATTERN.search(user_request)
    if not match:
        return plan
    date_range = match.group(0)
    notes = list(plan.notes)
    weather_note = (
        f"The request asks about {date_range}, but the configured weather source "
        "returns current conditions only and cannot recommend or verify future dates."
    )
    if weather_note not in notes:
        notes.append(weather_note)
    tasks = tuple(
        PlannedTask(
            task_id=task.task_id,
            agent_name=task.agent_name,
            task_input={**task.task_input, **({"date_range": date_range} if task.agent_name == "weather" and not task.task_input.get("date_range") else {})},
            depends_on=task.depends_on,
        )
        for task in plan.tasks
    )
    return TaskPlan(tasks, tuple(notes))


def _ensure_tourism_research(plan: TaskPlan, user_request: str) -> TaskPlan:
    """Add a focused attractions search if a travel plan omitted that question."""
    if not re.search(r"\b(places to visit|tourist|attractions|sightseeing|popular places)\b", user_request, re.IGNORECASE):
        return plan
    relevant_research = [
        task
        for task in plan.tasks
        if task.agent_name == "research"
        and re.search(r"tourist|attraction|places to visit|sightseeing", str(task.task_input), re.IGNORECASE)
        and not re.search(r"climate|weather|forecast|budget|cost", str(task.task_input), re.IGNORECASE)
    ]
    if relevant_research:
        return plan
    match = re.search(
        r"\b(?:trip|travel|vacation|holiday)\s+to\s+(.+?)(?=\s+(?:in|during|on|for|first|second|next|the)\b|[.!?]|$)",
        user_request,
        re.IGNORECASE,
    )
    if not match:
        return plan
    destination = match.group(1).strip(" ,")
    if not destination or len(plan.tasks) >= 8:
        return plan
    research_id = "travel_places"
    existing_ids = {task.task_id for task in plan.tasks}
    suffix = 2
    while research_id in existing_ids:
        research_id = f"travel_places_{suffix}"
        suffix += 1
    new_research = PlannedTask(
        task_id=research_id,
        agent_name="research",
        task_input={"topic": f"tourist attractions in {destination}"},
        depends_on=(),
    )
    tasks = tuple(
        PlannedTask(
            task_id=task.task_id,
            agent_name=task.agent_name,
            task_input=task.task_input,
            depends_on=tuple(dict.fromkeys((*task.depends_on, research_id)))
            if task.agent_name == "report"
            else task.depends_on,
        )
        for task in plan.tasks
    )
    return TaskPlan((*tasks, new_research), plan.notes)


def _annotate_missing_trip_evidence(plan: TaskPlan, user_request: str) -> TaskPlan:
    """Tell synthesis when requested travel facts have no configured data source."""
    notes = list(plan.notes)
    requests_budget = bool(re.search(r"\b(budget|cost|price|estimate|how much)\b", user_request, re.IGNORECASE))
    has_calculator = any(task.agent_name == "calculator" for task in plan.tasks)
    if requests_budget and not has_calculator:
        note = (
            "No lodging, meal, transport, or activity price source is configured, "
            "so a total travel budget cannot be supported by this run."
        )
        if note not in notes:
            notes.append(note)
    return TaskPlan(plan.tasks, tuple(notes))


def _build_safe_trip_fallback(user_request: str) -> TaskPlan | None:
    """Create a narrow, deterministic travel plan when Qwen planning fails."""
    destination_match = re.search(
        r"\b(?:trip|travel|vacation|holiday)\s+to\s+(.+?)(?=\s+(?:in|during|on|for|first|second|next|the)\b|[.!?]|$)",
        user_request,
        re.IGNORECASE,
    )
    if not destination_match:
        return None
    destination = destination_match.group(1).strip(" ,")
    if not destination:
        return None
    asks_places = bool(re.search(r"\b(places to visit|tourist|attractions|sightseeing|popular places)\b", user_request, re.IGNORECASE))
    asks_weather = bool(re.search(r"\b(weather|climate|forecast|best dates|dates to go)\b", user_request, re.IGNORECASE))
    if not asks_places and not asks_weather:
        return None

    tasks: list[PlannedTask] = []
    if asks_places:
        tasks.append(
            PlannedTask(
                "travel_places",
                "research",
                {"topic": f"tourist attractions in {destination}"},
                (),
            )
        )
    if asks_weather:
        date_match = _TRAVEL_WINDOW_PATTERN.search(user_request)
        weather_input: dict[str, Any] = {"city": destination}
        weather_input["date_range"] = date_match.group(0) if date_match else "requested travel dates"
        tasks.append(PlannedTask("travel_weather", "weather", weather_input, ()))
    if asks_places:
        report_dependencies = tuple(task.task_id for task in tasks)
        tasks.append(PlannedTask("travel_report", "report", {}, report_dependencies))
    plan = TaskPlan(
        tuple(tasks),
        ("Qwen did not return a valid plan; the system used a limited, rule-based travel fallback.",),
    )
    plan = _attach_requested_weather_window(plan, user_request)
    return _annotate_missing_trip_evidence(plan, user_request)
