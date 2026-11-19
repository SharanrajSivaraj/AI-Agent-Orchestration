"""Mocked public API tool tests: deterministic and independent of the network."""

from __future__ import annotations

import unittest
from urllib.parse import parse_qs, urlparse
from unittest.mock import patch

from src.tools.weather import WeatherToolError, fetch_current_weather
from src.tools.wikipedia_search import ResearchToolError, search_wikipedia


class Stage3ToolTests(unittest.TestCase):
    """Verify weather and research response parsing without external requests."""

    @patch("src.tools.weather.get_json")
    def test_weather_tool_geocodes_then_returns_current_conditions(self, mock_get_json: object) -> None:
        """Coordinates from geocoding are used to request the weather fields."""
        mock_get_json.side_effect = [
            {"results": [{"name": "Chennai", "country": "India", "latitude": 13.08, "longitude": 80.27}]},
            {
                "timezone": "Asia/Kolkata",
                "current": {
                    "time": "2026-11-19T10:00",
                    "temperature_2m": 29.0,
                    "relative_humidity_2m": 70,
                    "apparent_temperature": 33.0,
                    "precipitation": 0,
                    "weather_code": 2,
                    "wind_speed_10m": 8.2,
                },
            },
        ]

        result = fetch_current_weather("Chennai")

        self.assertEqual(mock_get_json.call_count, 2)  # type: ignore[attr-defined]
        self.assertEqual(result["temperature_c"], 29.0)
        self.assertEqual(result["condition"], "partly cloudy")
        self.assertEqual(result["country"], "India")

    @patch("src.tools.weather.get_json")
    def test_unknown_weather_location_returns_clear_error(self, mock_get_json: object) -> None:
        """A missing geocoding match is reported before a forecast request."""
        mock_get_json.return_value = {"results": []}
        with self.assertRaisesRegex(WeatherToolError, "could not find"):
            fetch_current_weather("NoSuchPlace")
        self.assertEqual(mock_get_json.call_count, 1)  # type: ignore[attr-defined]

    @patch("src.tools.weather.get_json")
    def test_weather_country_code_filters_ambiguous_city_matches(self, mock_get_json: object) -> None:
        """A country hint selects the matching geocoding result, not result zero."""
        mock_get_json.side_effect = [
            {
                "results": [
                    {"name": "Cochin", "country": "Canada", "country_code": "CA", "latitude": 52.0, "longitude": -106.0},
                    {"name": "Kochi", "country": "India", "country_code": "IN", "latitude": 9.9, "longitude": 76.3},
                ]
            },
            {"timezone": "Asia/Kolkata", "current": {"temperature_2m": 29.0, "weather_code": 1}},
        ]
        result = fetch_current_weather("Cochin", country_code="in")
        query = parse_qs(urlparse(mock_get_json.call_args_list[0].args[0]).query)  # type: ignore[attr-defined]
        self.assertEqual(query["countryCode"], ["IN"])
        self.assertEqual(result["country"], "India")
        self.assertEqual(result["country_code"], "IN")

    @patch("src.tools.wikipedia_search.get_json")
    def test_wikipedia_tool_returns_page_summary_and_source(self, mock_get_json: object) -> None:
        """The search result key is used to fetch a summary and page URL."""
        mock_get_json.side_effect = [
            {"pages": [{"key": "Artificial_intelligence", "title": "Artificial intelligence", "description": "Machine intelligence"}]},
            {
                "title": "Artificial intelligence",
                "extract": "Artificial intelligence is intelligence demonstrated by machines.",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Artificial_intelligence"}},
            },
        ]

        result = search_wikipedia("artificial intelligence")

        self.assertEqual(mock_get_json.call_count, 2)  # type: ignore[attr-defined]
        self.assertEqual(result["title"], "Artificial intelligence")
        self.assertIn("demonstrated by machines", str(result["summary"]))
        self.assertEqual(result["url"], "https://en.wikipedia.org/wiki/Artificial_intelligence")

    @patch("src.tools.wikipedia_search.get_json")
    def test_wikipedia_normalizes_interesting_places_search(self, mock_get_json: object) -> None:
        """Tourism wording is adjusted to improve page relevance."""
        mock_get_json.side_effect = [
            {"pages": [{"key": "Tourist_attractions", "title": "Tourist attractions"}]},
            {"title": "Tourist attractions", "extract": "A list of attractions."},
        ]
        result = search_wikipedia("interesting places in Chennai")
        search_url = mock_get_json.call_args_list[0].args[0]  # type: ignore[attr-defined]
        self.assertIn("tourist+attractions+in+Chennai", search_url)
        self.assertEqual(result["query"], "interesting places in Chennai")
        self.assertEqual(result["search_query"], "tourist attractions in Chennai")

    @patch("src.tools.wikipedia_search.get_json")
    def test_wikipedia_prefers_requested_place_over_parent_region(self, mock_get_json: object) -> None:
        """A place-specific page outranks a generic state result for attractions."""
        mock_get_json.side_effect = [
            {
                "pages": [
                    {"key": "Kerala", "title": "Kerala", "description": "State in southwestern India"},
                    {"key": "Varkala_Beach", "title": "Varkala Beach", "description": "Beach in Trivandrum, Kerala, India"},
                ]
            },
            {"title": "Varkala Beach", "extract": "Varkala Beach is a popular beach in Kerala."},
        ]
        result = search_wikipedia("best tourist places in Varkala, Kerala")
        search_url = mock_get_json.call_args_list[0].args[0]  # type: ignore[attr-defined]
        self.assertIn("tourist+attractions+in+Varkala", search_url)
        self.assertIn("limit=10", search_url)
        self.assertEqual(result["title"], "Varkala Beach")

    @patch("src.tools.wikipedia_search.get_json")
    def test_wikipedia_no_match_returns_clear_error(self, mock_get_json: object) -> None:
        """An empty article search does not become an invented summary."""
        mock_get_json.return_value = {"pages": []}
        with self.assertRaisesRegex(ResearchToolError, "did not find"):
            search_wikipedia("NoSuchTopic")


if __name__ == "__main__":
    unittest.main()
