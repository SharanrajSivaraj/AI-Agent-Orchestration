"""Retrieve current weather from Open-Meteo without API credentials."""

from __future__ import annotations

from urllib.parse import urlencode

from .json_api import ExternalToolError, get_json


class WeatherToolError(ExternalToolError):
    """A location or weather observation could not be retrieved."""


_WEATHER_DESCRIPTIONS = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


def fetch_current_weather(
    city: str,
    *,
    country_code: str | None = None,
    timeout_seconds: float = 15.0,
) -> dict[str, object]:
    """Look up a city and return its current Open-Meteo observation fields.

    The geocoding request converts a user-friendly city name into coordinates;
    the forecast request uses those coordinates. Both calls are bounded by the
    supplied timeout and require no API key for this educational non-commercial
    example.
    """
    city = city.strip() if isinstance(city, str) else ""
    if not city:
        raise WeatherToolError("Provide a city name for the weather lookup.")
    geocoding_parameters: dict[str, object] = {
        "name": city,
        "count": 10 if country_code else 1,
        "language": "en",
        "format": "json",
    }
    if country_code:
        geocoding_parameters["countryCode"] = country_code.strip().upper()
    geocoding_url = "https://geocoding-api.open-meteo.com/v1/search?" + urlencode(geocoding_parameters)
    geocoding = get_json(geocoding_url, timeout_seconds=timeout_seconds)
    locations = geocoding.get("results")
    if not isinstance(locations, list) or not locations:
        raise WeatherToolError(f"Open-Meteo could not find a location named '{city}'.")
    location = locations[0]
    if country_code:
        expected_country = country_code.strip().upper()
        location = next(
            (
                candidate
                for candidate in locations
                if isinstance(candidate, dict)
                and str(candidate.get("country_code", "")).upper() == expected_country
            ),
            None,
        )
        if location is None:
            raise WeatherToolError(
                f"Open-Meteo found no location named '{city}' in country {expected_country}."
            )
    if not isinstance(location, dict):
        raise WeatherToolError("Open-Meteo returned an invalid location record.")
    latitude = location.get("latitude")
    longitude = location.get("longitude")
    if not isinstance(latitude, (int, float)) or not isinstance(longitude, (int, float)):
        raise WeatherToolError("Open-Meteo did not return valid coordinates for that location.")

    forecast_url = "https://api.open-meteo.com/v1/forecast?" + urlencode(
        {
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m",
            "timezone": "auto",
        }
    )
    forecast = get_json(forecast_url, timeout_seconds=timeout_seconds)
    current = forecast.get("current")
    if not isinstance(current, dict):
        raise WeatherToolError("Open-Meteo did not return current weather observations.")
    code = current.get("weather_code")
    condition = _WEATHER_DESCRIPTIONS.get(code, f"weather code {code}") if isinstance(code, int) else "unknown conditions"
    return {
        "city": location.get("name", city),
        "country": location.get("country", ""),
        "country_code": location.get("country_code", ""),
        "observation_time": current.get("time"),
        "temperature_c": current.get("temperature_2m"),
        "feels_like_c": current.get("apparent_temperature"),
        "humidity_percent": current.get("relative_humidity_2m"),
        "precipitation_mm": current.get("precipitation"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
        "condition": condition,
        "weather_code": code,
        "timezone": forecast.get("timezone"),
    }
