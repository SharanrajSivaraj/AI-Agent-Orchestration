"""Tests for Stage 3 weather, research, analysis, and report agents."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from src.agents import DataAnalysisAgent, ReportAgent, ResearchAgent, WeatherAgent


class Stage3AgentTests(unittest.TestCase):
    """Verify each specialized agent validates input and structures its output."""

    @patch("src.agents.weather_agent.fetch_current_weather")
    def test_weather_agent_returns_structured_observation(self, mock_weather: object) -> None:
        """A city input is forwarded to the weather tool and returned as data."""
        mock_weather.return_value = {"city": "Chennai", "temperature_c": 29.0}
        result = WeatherAgent().run({"city": "Chennai"})
        self.assertTrue(result.success)
        self.assertEqual(result.output["temperature_c"], 29.0)
        mock_weather.assert_called_once_with("Chennai", country_code=None)  # type: ignore[attr-defined]

    @patch("src.agents.weather_agent.fetch_current_weather")
    def test_weather_agent_resolves_cochin_alias_to_kochi_india(self, mock_weather: object) -> None:
        """The common Indian city alias must not resolve to Cochin, Canada."""
        mock_weather.return_value = {"city": "Kochi", "country": "India", "temperature_c": 29.0}
        result = WeatherAgent().run({"city": "Cochin"})
        self.assertTrue(result.success)
        mock_weather.assert_called_once_with("Kochi, India", country_code=None)  # type: ignore[attr-defined]

    @patch("src.agents.weather_agent.fetch_current_weather")
    def test_weather_agent_resolves_kochin_typo_to_kochi_india(self, mock_weather: object) -> None:
        mock_weather.return_value = {"city": "Kochi", "country": "India", "temperature_c": 29.0}
        result = WeatherAgent().run({"city": "Kochin"})
        self.assertTrue(result.success)
        mock_weather.assert_called_once_with("Kochi, India", country_code=None)  # type: ignore[attr-defined]

    @patch("src.agents.weather_agent.fetch_current_weather")
    def test_weather_agent_does_not_claim_future_forecast(self, mock_weather: object) -> None:
        """Current-conditions data cannot answer a future trip-date request."""
        result = WeatherAgent().run({"city": "Kochi", "date_range": "first week of December"})
        self.assertFalse(result.success)
        self.assertIn("current conditions only", result.error or "")
        mock_weather.assert_not_called()  # type: ignore[attr-defined]

    @patch("src.agents.research_agent.search_wikipedia")
    def test_research_agent_accepts_query_alias(self, mock_search: object) -> None:
        """The planner's query field is normalized to the tool's topic input."""
        mock_search.return_value = {"title": "Chennai", "summary": "A source summary."}
        result = ResearchAgent().run({"query": "interesting places in Chennai"})
        self.assertTrue(result.success)
        mock_search.assert_called_once_with("interesting places in Chennai")  # type: ignore[attr-defined]

    @patch("src.agents.research_agent.search_wikipedia")
    def test_research_agent_accepts_location_alias(self, mock_search: object) -> None:
        """A planner's location field still supplies a valid research topic."""
        mock_search.return_value = {"title": "Varkala", "summary": "A coastal town."}
        result = ResearchAgent().run({"location": "Varkala, Kerala"})
        self.assertTrue(result.success)
        mock_search.assert_called_once_with("Varkala, Kerala")  # type: ignore[attr-defined]

    @patch("src.agents.research_agent.search_wikipedia")
    def test_research_agent_normalizes_cochin_city_alias(self, mock_search: object) -> None:
        mock_search.return_value = {"title": "Kochi", "summary": "Kochi has a tropical climate."}
        result = ResearchAgent().run({"topic": "Cochin climate in December"})
        self.assertTrue(result.success)
        mock_search.assert_called_once_with("Kochi climate in December")  # type: ignore[attr-defined]

    @patch("src.agents.research_agent.search_wikipedia")
    def test_research_agent_normalizes_kochin_typo(self, mock_search: object) -> None:
        mock_search.return_value = {"title": "Kochi", "summary": "Kochi has a tropical climate."}
        result = ResearchAgent().run({"topic": "Kochin climate in December"})
        self.assertTrue(result.success)
        mock_search.assert_called_once_with("Kochi climate in December")  # type: ignore[attr-defined]

    @patch("src.agents.research_agent.search_wikipedia")
    def test_research_agent_rejects_non_climate_article_for_climate_query(self, mock_search: object) -> None:
        mock_search.return_value = {
            "title": "Kochi Water Metro",
            "summary": "A passenger ferry system serving Kochi.",
            "url": "https://example.test/metro",
        }
        result = ResearchAgent().run({"topic": "Kochi climate December"})
        self.assertFalse(result.success)
        self.assertIn("did not contain climate", result.error or "")

    def test_data_analysis_agent_uses_research_dependency_text(self) -> None:
        """Analysis reads a predecessor's serialized output rather than new facts."""
        result = DataAnalysisAgent().run({
            "dependencies": {
                "research": {
                    "success": True,
                    "output": {"summary": "Python is a programming language created by Guido."},
                }
            }
        })
        self.assertTrue(result.success)
        self.assertGreater(result.output["word_count"], 0)
        self.assertIn("programming", result.output["top_terms"])

    def test_data_analysis_prefers_research_summary_over_planner_placeholder(self) -> None:
        """A generic instruction string must not be mistaken for source data."""
        result = DataAnalysisAgent().run({
            "text": "hotel reviews and cost data for Malaysia",
            "dependencies": {
                "research": {
                    "success": True,
                    "output": {"summary": "Varkala Beach is a coastal beach in Kerala."},
                }
            },
        })
        self.assertTrue(result.success)
        self.assertIn("varkala", result.output["top_terms"])
        self.assertNotIn("hotel", result.output["top_terms"])

    def test_data_analysis_can_use_explicit_provided_text(self) -> None:
        result = DataAnalysisAgent().run({
            "text": "Python is a programming language.",
            "analyze_provided_text": True,
            "dependencies": {
                "research": {
                    "success": True,
                    "output": {"summary": "This dependency should be ignored."},
                }
            },
        })
        self.assertTrue(result.success)
        self.assertIn("programming", result.output["top_terms"])
        self.assertNotIn("dependency", result.output["top_terms"])

    def test_report_agent_requires_successful_research_and_analysis(self) -> None:
        """The report contains both the source summary and computed statistics."""
        result = ReportAgent().run({
            "dependencies": {
                "research": {
                    "success": True,
                    "output": {
                        "title": "Python",
                        "summary": "A programming language.",
                        "url": "https://example.test/python",
                    },
                },
                "analysis": {
                    "success": True,
                    "output": {"word_count": 3, "sentence_count": 1, "top_terms": ["programming"]},
                },
            }
        })
        self.assertTrue(result.success)
        self.assertIn("A programming language.", result.output["report"])
        self.assertIn("3 words", result.output["report"])
        self.assertEqual(result.output["source_url"], "https://example.test/python")

    def test_report_agent_can_create_research_only_report(self) -> None:
        """A simple travel report need not schedule text statistics first."""
        result = ReportAgent().run({
            "dependencies": {
                "research": {
                    "success": True,
                    "output": {"title": "Varkala", "summary": "A coastal town.", "url": "https://example.test"},
                }
            }
        })
        self.assertTrue(result.success)
        self.assertIn("A coastal town", result.output["report"])
        self.assertNotIn("Text analysis", result.output["report"])


if __name__ == "__main__":
    unittest.main()
