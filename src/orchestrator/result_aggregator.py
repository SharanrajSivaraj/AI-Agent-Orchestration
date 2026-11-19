"""Validate execution records and prepare a grounded final-answer payload."""

from __future__ import annotations

import json
from typing import Any

from ..monitoring.structured_logger import StructuredLogger
from .models import AggregatedResults, TaskExecutionRecord


class AggregationError(ValueError):
    """Raised when an execution record is inconsistent or duplicated."""


class ResultAggregator:
    """Count task outcomes and serialize only their observed data for Qwen."""

    def __init__(self, event_logger: StructuredLogger | None = None) -> None:
        """Store an optional logger for aggregation milestones."""
        self.event_logger = event_logger

    def aggregate(
        self,
        records: tuple[TaskExecutionRecord, ...],
        *,
        execution_id: str,
    ) -> AggregatedResults:
        """Validate task statuses and calculate success/failure/skip totals."""
        seen: set[str] = set()
        for record in records:
            if record.task_id in seen:
                raise AggregationError(f"Task '{record.task_id}' appears more than once in the results.")
            seen.add(record.task_id)
            if record.status not in {"succeeded", "failed", "skipped", "timed_out"}:
                raise AggregationError(
                    f"Task '{record.task_id}' has unsupported status '{record.status}'."
                )
            if record.status == "succeeded" and (
                record.result is None or not record.result.success
            ):
                raise AggregationError(f"Successful task '{record.task_id}' has no successful AgentResult.")
            if record.status == "skipped" and record.result is not None:
                raise AggregationError(f"Skipped task '{record.task_id}' must not have a result.")

        succeeded = sum(record.status == "succeeded" for record in records)
        skipped = sum(record.status == "skipped" for record in records)
        failed = len(records) - succeeded - skipped
        aggregate = AggregatedResults(
            total=len(records),
            succeeded=succeeded,
            failed=failed,
            skipped=skipped,
            records=records,
        )
        self._log(
            "results.aggregated",
            execution_id,
            total=aggregate.total,
            succeeded=succeeded,
            failed=failed,
            skipped=skipped,
        )
        return aggregate

    def build_final_prompt(
        self,
        user_request: str,
        aggregate: AggregatedResults,
        planning_notes: tuple[str, ...] = (),
    ) -> str:
        """Build a compact JSON payload containing each agent's actual outcome."""
        results: list[dict[str, Any]] = []
        for record in aggregate.records:
            results.append(
                {
                    "task_id": record.task_id,
                    "agent_name": record.agent_name,
                    "status": record.status,
                    "depends_on": list(record.depends_on),
                    "attempts": record.attempts,
                    "output": record.result.output if record.result is not None else {},
                    "error": record.error or (record.result.error if record.result is not None else None),
                }
            )
        notes = f"\n\nPlanning notes:\n{json.dumps(planning_notes, ensure_ascii=False)}" if planning_notes else ""
        return (
            f"User request:\n{user_request}\n\n"
            f"Execution summary:\n{json.dumps({'total': aggregate.total, 'succeeded': aggregate.succeeded, 'failed': aggregate.failed, 'skipped': aggregate.skipped, 'tasks': results}, ensure_ascii=False)}"
            f"{notes}"
        )

    def _log(self, event: str, execution_id: str, **details: Any) -> None:
        """Write aggregation counts as a structured milestone when configured."""
        if self.event_logger is not None:
            self.event_logger.log(event, execution_id=execution_id, **details)
