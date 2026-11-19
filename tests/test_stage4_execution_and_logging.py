"""Direct tests for Stage 4 execution retries and structured event redaction."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.agents import Agent, AgentResult
from src.monitoring import StructuredLogger
from src.orchestrator.execution_engine import ExecutionEngine
from src.orchestrator.models import PlannedTask, RoutedPlan, RoutedTask, TaskExecutionRecord
from src.orchestrator.stage4_orchestrator import _render_report_output
from src.registry import AgentDefinition


class FlakyAgent(Agent):
    name = "flaky"
    description = "Fails once with a transient connection error."

    def __init__(self) -> None:
        self.calls = 0

    def run(self, task_input: dict[str, object]) -> AgentResult:
        self.calls += 1
        if self.calls == 1:
            return AgentResult(self.name, False, {}, "Could not reach temporary test service")
        return AgentResult(self.name, True, {"value": task_input["value"]})


class PipelineAgent(Agent):
    """Record dependency keys so the graph executor's handoff can be checked."""

    description = "A deterministic dependency-pipeline test agent."

    def __init__(self, name: str, output: dict[str, object] | None = None) -> None:
        self.name = name
        self.output = output
        self.received_dependency_ids: tuple[str, ...] = ()

    def run(self, task_input: dict[str, object]) -> AgentResult:
        dependencies = task_input.get("dependencies", {})
        self.received_dependency_ids = tuple(dependencies) if isinstance(dependencies, dict) else ()
        if self.output is not None:
            return AgentResult(self.name, True, self.output)
        return AgentResult(self.name, True, {"received_dependencies": list(self.received_dependency_ids)})


class FailingPipelineAgent(PipelineAgent):
    def run(self, task_input: dict[str, object]) -> AgentResult:
        return AgentResult(self.name, False, {}, "Expected test failure")


class ExecutionAndLoggingTests(unittest.IsolatedAsyncioTestCase):
    async def test_transient_agent_error_is_retried_once(self) -> None:
        agent = FlakyAgent()
        definition = AgentDefinition(
            name=agent.name,
            description=agent.description,
            responsibility="A retry test agent.",
            capabilities=("test",),
            tools=("fake service",),
            agent=agent,
        )
        plan = RoutedPlan((RoutedTask(PlannedTask("task1", "flaky", {"value": 7}, ()), definition),))
        records = await ExecutionEngine(max_retries_per_task=1).execute(plan, execution_id="retry-test")
        self.assertEqual(agent.calls, 2)
        self.assertEqual(records[0].status, "succeeded")
        self.assertEqual(records[0].attempts, 2)
        self.assertEqual(records[0].result.output, {"value": 7})

    async def test_downstream_task_receives_transitive_ancestor_results(self) -> None:
        """A report depending on analysis can also consume its research source."""
        research = PipelineAgent("research", {"summary": "Source text", "title": "Example"})
        analysis = PipelineAgent("data_analysis", {"word_count": 2, "top_terms": ["source"]})
        report = PipelineAgent("report")
        definitions = {
            agent.name: AgentDefinition(
                name=agent.name,
                description=agent.description,
                responsibility="Pipeline test.",
                capabilities=("test",),
                tools=("test tool",),
                agent=agent,
            )
            for agent in (research, analysis, report)
        }
        tasks = (
            RoutedTask(PlannedTask("r", "research", {}, ()), definitions["research"]),
            RoutedTask(PlannedTask("a", "data_analysis", {}, ("r",)), definitions["data_analysis"]),
            RoutedTask(PlannedTask("p", "report", {}, ("a",)), definitions["report"]),
        )
        records = await ExecutionEngine(max_retries_per_task=0).execute(
            RoutedPlan(tasks), execution_id="dependency-closure"
        )
        self.assertTrue(all(record.status == "succeeded" for record in records))
        self.assertEqual(report.received_dependency_ids, ("r", "a"))

    async def test_report_can_run_with_partial_dependencies(self) -> None:
        """A report can use successful evidence while noting another failed branch."""
        research = PipelineAgent("research", {"summary": "Source text"})
        weather = FailingPipelineAgent("weather")
        report = PipelineAgent("report")
        definitions = {
            agent.name: AgentDefinition(
                name=agent.name,
                description=agent.description,
                responsibility="Partial report test.",
                capabilities=("test",),
                tools=("test tool",),
                agent=agent,
                metadata={"allow_partial_dependencies": agent.name == "report"},
            )
            for agent in (research, weather, report)
        }
        tasks = (
            RoutedTask(PlannedTask("r", "research", {}, ()), definitions["research"]),
            RoutedTask(PlannedTask("w", "weather", {}, ()), definitions["weather"]),
            RoutedTask(PlannedTask("p", "report", {}, ("r", "w")), definitions["report"]),
        )
        records = await ExecutionEngine(max_retries_per_task=0).execute(
            RoutedPlan(tasks), execution_id="partial-report"
        )
        self.assertEqual([record.status for record in records], ["succeeded", "failed", "succeeded"])
        self.assertEqual(report.received_dependency_ids, ("r", "w"))


class StructuredLoggerTests(unittest.TestCase):
    def test_log_is_valid_json_and_redacts_nested_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            StructuredLogger(path).log(
                "test.event",
                execution_id="run-1",
                api_key="private-key",
                nested={"authorization": "Bearer private-token", "note": "token=private-token"},
            )
            entry = json.loads(path.read_text(encoding="utf-8"))
            serialized = json.dumps(entry)
            self.assertEqual(entry["event"], "test.event")
            self.assertNotIn("private-key", serialized)
            self.assertNotIn("private-token", serialized)
            self.assertEqual(entry["details"]["api_key"], "[REDACTED]")

    def test_report_response_uses_agent_artifact_and_only_adds_known_limits(self) -> None:
        record = TaskExecutionRecord(
            task_id="report",
            agent_name="report",
            status="succeeded",
            attempts=1,
            started_at="2026-01-01T00:00:00+00:00",
            completed_at="2026-01-01T00:00:01+00:00",
            depends_on=("research",),
            tools=("report formatter",),
            result=AgentResult(
                "report",
                True,
                {
                    "report": "# Varkala Beach\n\nVarkala Beach is in Kerala.",
                    "source_urls": ["https://example.test/varkala"],
                },
            ),
        )
        rendered = _render_report_output(
            (record,), ("No future forecast is available from this run.",)
        )
        self.assertIn("Varkala Beach is in Kerala", rendered or "")
        self.assertIn("https://example.test/varkala", rendered or "")
        self.assertIn("No future forecast is available", rendered or "")
        self.assertNotIn("Neendilickal", rendered or "")


if __name__ == "__main__":
    unittest.main()
