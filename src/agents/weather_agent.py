"""Agent that fetches current weather for a named city."""

from __future__ import annotations

from typing import Any

from .base_agent import Agent, AgentResult
from ..tools import WeatherToolError, fetch_current_weather


class WeatherAgent(Agent):
    """Retrieve current observations through the public Open-Meteo tool."""

    name = "weather"
    description = "Gets current temperature, conditions, humidity, and wind for a city."
    instructions = "Use the weather API result for observations; do not guess missing measurements."

    def run(self, task_input: dict[str, Any]) -> AgentResult:
        """Validate the city input and return weather data or a tool error."""
        city = task_input.get("city")
        if not isinstance(city, str) or not city.strip():
            return AgentResult(self.name, False, {}, "The weather agent requires a city name.")
        if task_input.get("date_range") or task_input.get("forecast_dates"):
            return AgentResult(
                self.name,
                False,
                {"city": city.strip(), "requested_date_range": task_input.get("date_range") or task_input.get("forecast_dates")},
                "This weather tool reports current conditions only; it cannot validate a future travel date range or recommend dates.",
            )

        # Cochin is a common alternate name for Kochi, Kerala. The bare name
        # can also resolve to a different country, so make this alias explicit.
        resolved_city = (
            "Kochi, India"
            if city.strip().casefold() in {"cochin", "kochin"}
            else city.strip()
        )
        country_code = task_input.get("country_code")
        if not isinstance(country_code, str) or not country_code.strip():
            country_code = None
        try:
            weather = fetch_current_weather(resolved_city, country_code=country_code)
        except WeatherToolError as exc:
            return AgentResult(self.name, False, {"city": city}, str(exc))
        return AgentResult(self.name, True, weather)
