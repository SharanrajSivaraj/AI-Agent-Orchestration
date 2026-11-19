"""Coordinate Stage 4 planning, registry routing, execution, and aggregation."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from ..llm import LLMError
from ..llm.prompts import (
    DIRECT_ANSWER_SYSTEM_PROMPT,
    STAGE4_FINAL_SYSTEM_PROMPT,
    STAGE4_PLAN_ERROR_SYSTEM_PROMPT,
    STAGE4_ROUTING_ERROR_SYSTEM_PROMPT,
)
from ..monitoring.structured_logger import StructuredLogger
from ..registry import AgentRegistry
from .agent_router import AgentRouter, RoutingError
from .execution_engine import ExecutionEngine
from .models import AggregatedResults, OrchestrationResult, TaskPlan
from .result_aggregator import ResultAggregator
from .task_planner import PlanValidationError, TaskPlanner, TextGenerator

LOGGER = logging.getLogger(__name__)


class Stage4Orchestrator:
    """Run the complete orchestration lifecycle and return an inspectable result."""

    def __init__(
        self,
        *,
        llm: TextGenerator,
        registry: AgentRegistry,
        planner: TaskPlanner,
        router: AgentRouter,
        execution_engine: ExecutionEngine,
        result_aggregator: ResultAggregator,
        event_logger: StructuredLogger,
    ) -> None:
        """Receive separate components so each can be tested or replaced alone."""
        self.llm = llm
        self.registry = registry
        self.planner = planner
        self.router = router
        self.execution_engine = execution_engine
        self.result_aggregator = result_aggregator
        self.event_logger = event_logger

    async def run(self, user_request: str) -> OrchestrationResult:
        """Coordinate the full request lifecycle without embedding component logic.

        The method assigns an execution ID, records the request, invokes the
        planner and router, awaits the execution engine, aggregates results,
        and asks Qwen for the final answer. Every early failure returns a
        structured result and leaves a log trail.
        """
        if not isinstance(user_request, str) or not user_request.strip():
            raise ValueError("Enter a non-empty request.")
        execution_id = str(uuid.uuid4())
        user_request = user_request.strip()
        self._log(
            "orchestrator.started",
            execution_id,
            user_request=user_request,
            available_agents=[item.name for item in self.registry.list_agents()],
        )

        try:
            plan = self.planner.plan(
                user_request,
                self.registry.describe_for_planner(),
                execution_id=execution_id,
            )
        except PlanValidationError as exc:
            self._log("planning.failed", execution_id, error=str(exc))
            return self._error_result(
                execution_id,
                user_request,
                TaskPlan(()),
                "planning_error",
                str(exc),
                STAGE4_PLAN_ERROR_SYSTEM_PROMPT,
            )
        except LLMError as exc:
            self._log("llm.error", execution_id, purpose="task_planning", error=str(exc))
            return self._error_result(
                execution_id,
                user_request,
                TaskPlan(()),
                "llm_error",
                f"Could not contact the configured local model: {exc}",
                STAGE4_PLAN_ERROR_SYSTEM_PROMPT,
            )

        self._log(
            "task.decomposition.completed",
            execution_id,
            tasks=[
                {
                    "task_id": task.task_id,
                    "agent": task.agent_name,
                    "input": task.task_input,
                    "depends_on": list(task.depends_on),
                }
                for task in plan.tasks
            ],
            planning_notes=list(plan.notes),
        )

        try:
            routed_plan = self.router.route(plan, execution_id=execution_id)
        except RoutingError as exc:
            return self._error_result(
                execution_id,
                user_request,
                plan,
                "routing_error",
                str(exc),
                STAGE4_ROUTING_ERROR_SYSTEM_PROMPT,
            )

        if not routed_plan.tasks:
            aggregate = self.result_aggregator.aggregate((), execution_id=execution_id)
            direct_answer = self._ask_qwen(
                self._direct_answer_prompt(user_request, plan.notes),
                system_prompt=DIRECT_ANSWER_SYSTEM_PROMPT,
                purpose="direct_answer",
                execution_id=execution_id,
            )
            status = (
                "failed"
                if not direct_answer
                else "partial_failure"
                if plan.notes
                else "succeeded"
            )
            self._log("execution.completed", execution_id, status=status, task_count=0)
            return OrchestrationResult(
                execution_id, user_request, plan, (), aggregate, direct_answer, status
            )

        records = await self.execution_engine.execute(routed_plan, execution_id=execution_id)
        aggregate = self.result_aggregator.aggregate(records, execution_id=execution_id)
        final_response = _render_report_output(records, plan.notes)
        if final_response is not None:
            self._log(
                "response.rendered_from_report",
                execution_id,
                final_response=final_response,
            )
        else:
            final_prompt = self.result_aggregator.build_final_prompt(user_request, aggregate, plan.notes)
            try:
                final_response = self._ask_qwen(
                    final_prompt,
                    system_prompt=STAGE4_FINAL_SYSTEM_PROMPT,
                    purpose="final_response",
                    execution_id=execution_id,
                )
            except LLMError as exc:
                # Agent results remain available to the caller even if the model
                # cannot phrase an answer after tool execution.
                final_response = (
                    "The selected agent tasks finished, but Qwen could not create a final summary. "
                    f"See the structured task results. Model error: {exc}"
                )
                self._log("llm.error", execution_id, purpose="final_response", error=str(exc))

        overall_status = _overall_status(aggregate, has_planning_notes=bool(plan.notes))
        self._log(
            "execution.completed",
            execution_id,
            status=overall_status,
            task_count=aggregate.total,
            succeeded=aggregate.succeeded,
            failed=aggregate.failed,
            skipped=aggregate.skipped,
            final_response=final_response,
        )
        return OrchestrationResult(
            execution_id,
            user_request,
            plan,
            records,
            aggregate,
            final_response,
            overall_status,
        )

    def _ask_qwen(
        self,
        prompt: str,
        *,
        system_prompt: str,
        purpose: str,
        execution_id: str,
    ) -> str:
        """Log a model request/response pair around the shared Qwen client call."""
        self._log("llm.request", execution_id, purpose=purpose, prompt=prompt, system_prompt=system_prompt)
        response = self.llm.generate(prompt, system_prompt=system_prompt)
        self._log("llm.response", execution_id, purpose=purpose, response=response)
        return response

    @staticmethod
    def _direct_answer_prompt(user_request: str, planning_notes: tuple[str, ...]) -> str:
        """Pass safety notes into the direct path when a proposed task was omitted."""
        if not planning_notes:
            return user_request
        return f"User request:\n{user_request}\n\nPlanning notes:\n" + "\n".join(planning_notes)

    def _error_result(
        self,
        execution_id: str,
        user_request: str,
        plan: TaskPlan,
        status: str,
        reason: str,
        system_prompt: str,
    ) -> OrchestrationResult:
        """Explain a safe planning/routing stop and confirm that no task ran."""
        available = [item.name for item in self.registry.list_agents()]
        error_prompt = (
            f"User request:\n{user_request}\n\n"
            f"Orchestration error:\n{reason}\n\n"
            f"Registered agents:\n{', '.join(available)}\n\n"
            "No agent was executed."
        )
        try:
            response = self._ask_qwen(
                error_prompt,
                system_prompt=system_prompt,
                purpose=status,
                execution_id=execution_id,
            )
        except LLMError:
            response = f"No agent was executed. {reason}"
        aggregate = self.result_aggregator.aggregate((), execution_id=execution_id)
        self._log("execution.completed", execution_id, status=status, task_count=0, error=reason)
        return OrchestrationResult(
            execution_id,
            user_request,
            plan,
            (),
            aggregate,
            response,
            status,
            routing_error=reason if status == "routing_error" else None,
        )

    def _log(self, event: str, execution_id: str, **details: Any) -> None:
        """Write one structured lifecycle event."""
        self.event_logger.log(event, execution_id=execution_id, **details)


def _overall_status(aggregate: AggregatedResults, *, has_planning_notes: bool = False) -> str:
    """Summarize task completion without hiding partial failures."""
    if aggregate.failed == 0 and aggregate.skipped == 0:
        return "partial_failure" if has_planning_notes else "succeeded"
    if aggregate.succeeded > 0:
        return "partial_failure"
    return "failed"


def _render_report_output(records: tuple[Any, ...], planning_notes: tuple[str, ...]) -> str | None:
    """Return a report agent's factual artifact with explicit source/coverage notes.

    The report agent formats retrieved evidence deterministically. Returning
    that artifact directly prevents the final language-model pass from adding
    unsupported attraction names, dates, or prices.
    """
    report_record = next(
        (
            record
            for record in records
            if record.status == "succeeded"
            and record.result is not None
            and record.agent_name == "report"
            and isinstance(record.result.output.get("report"), str)
        ),
        None,
    )
    if report_record is None:
        return None
    output = report_record.result.output
    sections = [str(output["report"])]
    source_urls = output.get("source_urls")
    if not isinstance(source_urls, list):
        source_urls = [output.get("source_url")]
    links = [url for url in source_urls if isinstance(url, str) and url]
    if links:
        sections.append("Sources:\n" + "\n".join(f"- {url}" for url in dict.fromkeys(links)))
    if planning_notes:
        sections.append("Limitations for this request:\n" + "\n".join(f"- {note}" for note in planning_notes))
    failed = [record for record in records if record.status != "succeeded"]
    if failed:
        sections.append(
            "Task limitations:\n"
            + "\n".join(
                f"- {record.agent_name} ({record.status}): {record.error or 'No successful result was returned.'}"
                for record in failed
            )
        )
    return "\n\n".join(sections)
