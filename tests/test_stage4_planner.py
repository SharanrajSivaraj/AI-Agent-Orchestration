"""Tests for Stage 4 JSON plan parsing, repair, and dependency validation."""

from __future__ import annotations

import unittest

from src.orchestrator.task_planner import PlanValidationError, TaskPlanner


class FakeLLM:
    """Return queued model replies and remember planner prompts."""

    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        self.prompts.append(prompt)
        return self.responses.pop(0)


class TaskPlannerTests(unittest.TestCase):
    def test_valid_plan_is_parsed_and_dependency_placeholder_removed(self) -> None:
        llm = FakeLLM(
            '{"tasks":[{"id":"research","agent":"research","input":{"topic":"solar"}},'
            '{"id":"analysis","agent":"data_analysis","input":{"text":"${dependencies.research}"},'
            '"depends_on":["research"]}]}'
        )
        plan = TaskPlanner(llm).plan("Research and analyze solar energy", [], execution_id="test")
        self.assertEqual([task.task_id for task in plan.tasks], ["research", "analysis"])
        self.assertEqual(plan.tasks[1].task_input, {})
        self.assertEqual(plan.tasks[1].depends_on, ("research",))

    def test_bracketed_dependency_marker_is_removed_from_literal_input(self) -> None:
        llm = FakeLLM(
            '{"tasks":[{"id":"r","agent":"research","input":{"topic":"solar"}},'
            '{"id":"a","agent":"data_analysis","input":{"text":"[[RESEARCH_SUMMARY]]"},'
            '"depends_on":["r"]}]}'
        )
        plan = TaskPlanner(llm).plan("Research and analyze solar energy", [], execution_id="test")
        self.assertEqual(plan.tasks[1].task_input, {})

    def test_single_bracket_summary_placeholder_is_removed(self) -> None:
        llm = FakeLLM(
            '{"tasks":[{"id":"r","agent":"research","input":{"topic":"solar"}},'
            '{"id":"a","agent":"data_analysis","input":{"text":"[research summary]"},'
            '"depends_on":["r"]}]}'
        )
        plan = TaskPlanner(llm).plan("Research and analyze solar energy", [], execution_id="test")
        self.assertEqual(plan.tasks[1].task_input, {})

    def test_calculator_task_with_invented_price_inputs_is_omitted(self) -> None:
        """Exact arithmetic must not make fabricated travel prices look sourced."""
        llm = FakeLLM(
            '{"tasks":[{"id":"research","agent":"research","input":{"topic":"Kochi attractions"}},'
            '{"id":"analysis","agent":"data_analysis","input":{},"depends_on":["research"]},'
            '{"id":"prices","agent":"calculator","input":{"expression":"(2*500)+(3*150)"}},'
            '{"id":"report","agent":"report","input":{},"depends_on":["research","analysis","prices"]}]}'
        )
        plan = TaskPlanner(llm).plan("Estimate a budget for 2 days in Kochi", [], execution_id="test")
        self.assertEqual([task.task_id for task in plan.tasks], ["research", "analysis", "report"])
        self.assertEqual(plan.tasks[2].depends_on, ("research", "analysis"))
        self.assertIn("not supplied", plan.notes[0])

    def test_calculator_task_with_unresolved_price_variables_is_omitted(self) -> None:
        llm = FakeLLM(
            '{"tasks":[{"id":"budget","agent":"calculator","input":'
            '{"expression":"(hotel_cost_per_day * 2) + transport_cost"}}]}'
        )
        plan = TaskPlanner(llm).plan("Estimate the budget for a two-day trip", [], execution_id="test")
        self.assertEqual(plan.tasks, ())
        self.assertIn("unresolved cost variables", plan.notes[0])

    def test_calculator_values_present_in_request_are_kept(self) -> None:
        llm = FakeLLM(
            '{"tasks":[{"id":"math","agent":"calculator","input":{"expression":"4 * 6"}}]}'
        )
        plan = TaskPlanner(llm).plan("Calculate 4 * 6", [], execution_id="test")
        self.assertEqual([task.agent_name for task in plan.tasks], ["calculator"])

    def test_future_travel_window_is_attached_to_current_weather_task(self) -> None:
        llm = FakeLLM(
            '{"tasks":[{"id":"weather","agent":"weather","input":{"city":"Cochin"}}]}'
        )
        plan = TaskPlanner(llm).plan(
            "Plan a trip in the first week of December and find dates with good climate.",
            [],
            execution_id="test",
        )
        self.assertEqual(plan.tasks[0].task_input["date_range"], "first week of December")

    def test_trip_plan_adds_missing_attractions_and_marks_unsupported_budget(self) -> None:
        """A planner that drifts to climate research still covers places safely."""
        llm = FakeLLM(
            '{"tasks":[{"id":"climate","agent":"research","input":{"topic":"Kochi climate December"}},'
            '{"id":"report","agent":"report","input":{},"depends_on":["climate"]}]}'
        )
        plan = TaskPlanner(llm).plan(
            "I'm planning a trip to Cochin in the first week of December. Find popular places and estimate the two-day budget.",
            [],
            execution_id="test",
        )
        attractions = next(task for task in plan.tasks if task.task_id == "travel_places")
        report = next(task for task in plan.tasks if task.agent_name == "report")
        self.assertIn("tourist attractions in Cochin", attractions.task_input["topic"])
        self.assertIn("travel_places", report.depends_on)
        self.assertTrue(any("current conditions only" in note for note in plan.notes))
        self.assertTrue(any("budget cannot be supported" in note for note in plan.notes))

    def test_malformed_trip_plan_uses_safe_fallback(self) -> None:
        """A known trip request still gets a bounded plan after Qwen JSON fails."""
        llm = FakeLLM("I will look up weather and attractions.", "Still not JSON.")
        plan = TaskPlanner(llm).plan(
            "Plan a trip to Cochin in the first week of December: climate, places to visit, and budget for two days.",
            [],
            execution_id="test",
        )
        self.assertEqual(
            [task.agent_name for task in plan.tasks],
            ["research", "weather", "report"],
        )
        weather = next(task for task in plan.tasks if task.agent_name == "weather")
        self.assertEqual(weather.task_input["date_range"], "first week of December")
        self.assertTrue(any("rule-based travel fallback" in note for note in plan.notes))
        self.assertTrue(any("budget cannot be supported" in note for note in plan.notes))

    def test_invalid_plan_is_repaired_once(self) -> None:
        llm = FakeLLM(
            '{"tasks":[{"id":"a","agent":"calculator","depends_on":["missing"]}]}',
            '{"tasks":[{"id":"a","agent":"calculator","input":{"expression":"2+2"}}]}',
        )
        plan = TaskPlanner(llm).plan("Calculate two plus two", [], execution_id="test")
        self.assertEqual(len(llm.prompts), 2)
        self.assertEqual(plan.tasks[0].task_id, "a")

    def test_invalid_plan_after_repair_raises(self) -> None:
        invalid = (
            '{"tasks":[{"id":"a","agent":"calculator","depends_on":["b"]},'
            '{"id":"b","agent":"calculator","depends_on":["a"]}]}'
        )
        planner = TaskPlanner(FakeLLM(invalid, invalid))
        with self.assertRaisesRegex(PlanValidationError, "cycle"):
            planner.plan("Calculate 2 plus 2", [], execution_id="test")

    def test_general_question_returns_direct_plan_when_model_skips_json(self) -> None:
        plan = TaskPlanner(FakeLLM("A useful general response.")).plan(
            "Explain what an agent does", [], execution_id="test"
        )
        self.assertEqual(plan.tasks, ())


if __name__ == "__main__":
    unittest.main()
