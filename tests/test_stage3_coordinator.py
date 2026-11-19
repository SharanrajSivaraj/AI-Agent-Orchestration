"""Offline tests for Stage 3 selection, concurrency, dependencies, and failures."""

from __future__ import annotations

import threading
import unittest
from typing import Any

from src.agents import Agent, AgentResult, CalculatorAgent, DataAnalysisAgent
from src.orchestrator.multi_agent import MultiAgentCoordinator, PlanningError, Stage3Result


class FakeLLM:
    """Return deterministic planner/final messages and remember each call."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls: list[dict[str, str | None]] = []

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        return self.responses.pop(0)


class RecordingAgent(Agent):
    """Agent double that records run order and returns its input for inspection."""

    def __init__(self, name: str, order: list[str] | None = None) -> None:
        self.name = name
        self.description = f"Test agent named {name}."
        self.order = order if order is not None else []
        self.calls: list[dict[str, Any]] = []

    def run(self, task_input: dict[str, Any]) -> AgentResult:
        self.order.append(self.name)
        self.calls.append(task_input)
        return AgentResult(self.name, True, {"received": task_input})


class BarrierAgent(Agent):
    """Two instances must overlap in separate worker threads to pass the barrier."""

    def __init__(self, name: str, barrier: threading.Barrier) -> None:
        self.name = name
        self.description = f"Parallel test agent {name}."
        self.barrier = barrier

    def run(self, task_input: dict[str, Any]) -> AgentResult:
        self.barrier.wait(timeout=3)
        return AgentResult(self.name, True, {"completed": True})


class FailingAgent(RecordingAgent):
    """Simulate an unexpected runtime failure in one independent agent."""

    def run(self, task_input: dict[str, Any]) -> AgentResult:
        self.order.append(self.name)
        raise RuntimeError("test-only simulated failure")


class Stage3CoordinatorTests(unittest.TestCase):
    """Verify the requested Stage 3 execution patterns using fake dependencies."""

    def test_single_agent_request_runs_only_the_selected_agent(self) -> None:
        """A one-task plan invokes its calculator exactly once."""
        llm = FakeLLM([
            '{"strategy":"single","tasks":[{"id":"math","agent":"calculator",'
            '"input":{"expression":"23 * 47"},"depends_on":[]}]}',
            "23 times 47 is 1081.",
        ])
        coordinator = MultiAgentCoordinator(llm, {"calculator": CalculatorAgent()})

        result = _run(coordinator, "What is 23 times 47?")

        self.assertEqual(result.plan.strategy, "single")
        self.assertEqual(list(result.task_results), ["math"])
        self.assertEqual(result.task_results["math"].output["value"], 1081)
        self.assertEqual(len(llm.calls), 2)

    def test_independent_weather_and_research_tasks_run_concurrently(self) -> None:
        """A thread barrier proves both selected tools begin at the same time."""
        barrier = threading.Barrier(2)
        agents = {
            "weather": BarrierAgent("weather", barrier),
            "research": BarrierAgent("research", barrier),
        }
        llm = FakeLLM([
            '{"strategy":"parallel","tasks":['
            '{"id":"weather","agent":"weather","input":{"city":"Chennai"},"depends_on":[]},'
            '{"id":"research","agent":"research","input":{"topic":"Chennai"},"depends_on":[]}]}',
            "Weather and research are complete.",
        ])

        result = _run(MultiAgentCoordinator(llm, agents), "Get Chennai weather and research the city.")

        self.assertEqual(result.plan.strategy, "parallel")
        self.assertEqual(set(result.task_results), {"weather", "research"})
        self.assertTrue(all(item.success for item in result.task_results.values()))

    def test_three_agent_research_analysis_report_runs_in_dependency_order(self) -> None:
        """Later agents receive the successful upstream result objects."""
        order: list[str] = []

        class Research(RecordingAgent):
            def run(self, task_input: dict[str, Any]) -> AgentResult:
                order.append(self.name)
                return AgentResult(self.name, True, {"summary": "A source summary."})

        class Analysis(RecordingAgent):
            def run(self, task_input: dict[str, Any]) -> AgentResult:
                order.append(self.name)
                self.calls.append(task_input)
                self.assert_dependency = task_input["dependencies"]["research"]["output"]["summary"]
                return AgentResult(self.name, True, {"top_terms": ["source"], "word_count": 3})

        class Report(RecordingAgent):
            def run(self, task_input: dict[str, Any]) -> AgentResult:
                order.append(self.name)
                self.calls.append(task_input)
                dependencies = task_input["dependencies"]
                self.assert_analysis = dependencies["analysis"]["output"]["top_terms"]
                return AgentResult(self.name, True, {"report": "Research report."})

        agents = {
            "research": Research("research", order),
            "data_analysis": Analysis("data_analysis", order),
            "report": Report("report", order),
        }
        llm = FakeLLM([
            '{"strategy":"sequential","tasks":['
            '{"id":"research","agent":"research","input":{"topic":"climate"},"depends_on":[]},'
            '{"id":"analysis","agent":"data_analysis","input":{},"depends_on":["research"]},'
            '{"id":"report","agent":"report","input":{},"depends_on":["research","analysis"]}]}',
            "The report is ready.",
        ])

        result = _run(MultiAgentCoordinator(llm, agents), "Research climate, analyze it, and prepare a report.")

        self.assertEqual(order, ["research", "data_analysis", "report"])
        self.assertEqual(agents["data_analysis"].assert_dependency, "A source summary.")  # type: ignore[attr-defined]
        self.assertEqual(agents["report"].assert_analysis, ["source"])  # type: ignore[attr-defined]
        self.assertEqual(result.task_results["report"].output["report"], "Research report.")

    def test_general_question_runs_no_specialized_agent(self) -> None:
        """A direct plan invokes only the final-answer model call."""
        agent = RecordingAgent("unused")
        llm = FakeLLM([
            '{"strategy":"direct","tasks":[]}',
            "An AI agent works toward a goal using inputs and actions.",
        ])

        result = _run(MultiAgentCoordinator(llm, {"unused": agent}), "What is an AI agent?")

        self.assertEqual(result.plan.strategy, "direct")
        self.assertEqual(result.task_results, {})
        self.assertEqual(agent.calls, [])
        self.assertEqual(len(llm.calls), 2)

    def test_agent_failure_does_not_cancel_independent_work_and_skips_dependents(self) -> None:
        """Independent tasks still run; a dependent task receives no bad input."""
        order: list[str] = []
        failed = FailingAgent("research", order)
        independent = RecordingAgent("weather", order)
        dependent = RecordingAgent("data_analysis", order)
        agents = {agent.name: agent for agent in (failed, independent, dependent)}
        llm = FakeLLM([
            '{"strategy":"sequential","tasks":['
            '{"id":"research","agent":"research","input":{"topic":"x"},"depends_on":[]},'
            '{"id":"weather","agent":"weather","input":{"city":"Chennai"},"depends_on":[]},'
            '{"id":"analysis","agent":"data_analysis","input":{},"depends_on":["research"]}]}',
            "Research failed, but the weather lookup completed.",
        ])

        with self.assertLogs("src.orchestrator.multi_agent", level="ERROR") as captured:
            result = _run(MultiAgentCoordinator(llm, agents), "Research x and get the weather in Chennai.")

        self.assertIn("Agent research (research) crashed", captured.output[0])
        self.assertEqual(order, ["research", "weather"])
        self.assertFalse(result.task_results["research"].success)
        self.assertTrue(result.task_results["weather"].success)
        self.assertFalse(result.task_results["analysis"].success)
        self.assertIn("Skipped", result.task_results["analysis"].error or "")
        self.assertEqual(dependent.calls, [])

    def test_unknown_agent_is_rejected_before_any_execution(self) -> None:
        """Model-generated names outside the available catalog are not invoked."""
        agent = RecordingAgent("research")
        llm = FakeLLM([
            '{"strategy":"single","tasks":[{"id":"task","agent":"unknown",'
            '"input":{},"depends_on":[]}]}',
            '{"strategy":"single","tasks":[{"id":"task","agent":"unknown",'
            '"input":{},"depends_on":[]}]}',
        ])
        coordinator = MultiAgentCoordinator(llm, {"research": agent})

        with self.assertLogs("src.orchestrator.multi_agent", level="WARNING"):
            with self.assertRaisesRegex(PlanningError, "unavailable agent"):
                _run(coordinator, "Research a topic.")
        self.assertEqual(agent.calls, [])

    def test_malformed_plan_gets_one_repair_attempt(self) -> None:
        """Qwen can correct invalid JSON once before the coordinator gives up."""
        llm = FakeLLM([
            '{"strategy":"single","tasks":[{"id":"math"}]} trailing junk',
            '{"strategy":"single","tasks":[{"id":"math","agent":"calculator",'
            '"input":{"expression":"8 * 9"},"depends_on":[]}]}',
            "8 times 9 is 72.",
        ])
        with self.assertLogs("src.orchestrator.multi_agent", level="WARNING"):
            result = _run(MultiAgentCoordinator(llm, {"calculator": CalculatorAgent()}), "Calculate 8 * 9")
        self.assertEqual(result.task_results["math"].output["value"], 72)
        self.assertEqual(len(llm.calls), 3)

    def test_dependency_placeholder_is_removed_and_real_summary_is_analyzed(self) -> None:
        """Agents consume structured upstream data, not a model's pseudo path."""
        class SourceResearch(RecordingAgent):
            def run(self, task_input: dict[str, Any]) -> AgentResult:
                return AgentResult(
                    self.name,
                    True,
                    {"summary": "Solar energy uses sunlight to generate electricity."},
                )

        llm = FakeLLM([
            '{"strategy":"sequential","tasks":['
            '{"id":"research_solar","agent":"research","input":{"topic":"solar"},"depends_on":[]},'
            '{"id":"analysis_solar","agent":"data_analysis","input":{"text":"dependencies.research_summary"},'
            '"depends_on":["research_solar"]}]}',
            "The summary analysis is complete.",
        ])
        result = _run(
            MultiAgentCoordinator(llm, {
                "research": SourceResearch("research"),
                "data_analysis": DataAnalysisAgent(),
            }),
            "Research solar energy and analyze the summary.",
        )
        self.assertGreater(result.task_results["analysis_solar"].output["word_count"], 0)
        self.assertNotIn("dependencies.research_summary", str(
            llm.calls[1]["prompt"]
        ))

    def test_natural_language_planner_fallback_only_handles_general_questions(self) -> None:
        """A general response can fall back, while a likely tool task fails closed."""
        direct_agent = RecordingAgent("unused")
        direct_llm = FakeLLM([
            "An agent is a system that acts to achieve a goal.",
            "An agent is a system that acts to achieve a goal.",
        ])
        direct_result = _run(
            MultiAgentCoordinator(direct_llm, {"unused": direct_agent}),
            "What is an AI agent?",
        )
        self.assertEqual(direct_result.plan.strategy, "direct")

        tool_llm = FakeLLM(["I could look that up.", "I could look that up again."])
        with self.assertLogs("src.orchestrator.multi_agent", level="WARNING"):
            with self.assertRaisesRegex(PlanningError, "no agent was run"):
                _run(
                    MultiAgentCoordinator(tool_llm, {"research": RecordingAgent("research")}),
                    "Research climate change.",
                )


def _run(coordinator: MultiAgentCoordinator, user_request: str) -> Stage3Result:
    """Run the async public method from these ordinary unittest test cases."""
    import asyncio

    return asyncio.run(coordinator.handle(user_request))


if __name__ == "__main__":
    unittest.main()
