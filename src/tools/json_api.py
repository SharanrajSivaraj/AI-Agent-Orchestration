"""Small standard-library helper for bounded JSON GET requests.

Stage 3 uses this helper for public weather and encyclopedia APIs. Centralizing
HTTP timeout and JSON error handling avoids repeating networking details in
each tool while keeping every endpoint and query visible in its own module.
"""

from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ExternalToolError(RuntimeError):
    """A public API request or response could not be used by a tool."""


def get_json(url: str, *, timeout_seconds: float = 15.0) -> dict[str, object]:
    """GET one JSON resource with a timeout and a descriptive user agent."""
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "ai-agent-orchestration/0.1 (educational local project)",
        },
        method="GET",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise ExternalToolError(f"The public API returned HTTP {exc.code}.") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ExternalToolError(f"Could not reach the public API: {exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExternalToolError("The public API returned invalid JSON data.") from exc
    if not isinstance(payload, dict):
        raise ExternalToolError("The public API response had an unexpected JSON structure.")
    return payload
