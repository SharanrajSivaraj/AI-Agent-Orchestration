"""Agent that retrieves a short sourced encyclopedia result for a topic."""

from __future__ import annotations

import re
from typing import Any

from .base_agent import Agent, AgentResult
from ..tools import ResearchToolError, search_wikipedia


class ResearchAgent(Agent):
    """Search Wikipedia and return the selected page's extract and source URL."""

    name = "research"
    description = "Finds a relevant Wikipedia article and returns its summary and source URL."
    instructions = "Return the retrieved article summary and source; do not add facts absent from that page."

    def run(self, task_input: dict[str, Any]) -> AgentResult:
        """Check the topic input, invoke the research tool, and structure its result."""
        # The planner may call the search text a ``query``; normalize that
        # common synonym here so model wording does not make routing brittle.
        topic = next(
            (
                task_input.get(key)
                for key in ("topic", "query", "search_term", "location", "city")
                if isinstance(task_input.get(key), str) and task_input[key].strip()
            ),
            None,
        )
        if not isinstance(topic, str) or not topic.strip():
            return AgentResult(self.name, False, {}, "The research agent requires a topic.")
        # Normalize the commonly used Indian city alias before Wikipedia
        # search, where the bare historical name can match unrelated pages.
        topic = re.sub(r"\b(?:Cochin|Kochin)\b", "Kochi", topic.strip(), flags=re.IGNORECASE)
        try:
            result = search_wikipedia(topic)
        except ResearchToolError as exc:
            return AgentResult(self.name, False, {"topic": topic}, str(exc))
        if re.search(r"\b(climate|weather|forecast|temperature|rainfall)\b", topic, re.IGNORECASE):
            summary = str(result.get("summary", "")).casefold()
            climate_terms = ("climate", "weather", "temperature", "rainfall", "monsoon", "humid", "seasonal")
            if not any(term in summary for term in climate_terms):
                return AgentResult(
                    self.name,
                    False,
                    {
                        "topic": topic,
                        "retrieved_title": result.get("title"),
                        "retrieved_url": result.get("url"),
                    },
                    "The retrieved article did not contain climate or weather information for this request.",
                )
        return AgentResult(self.name, True, result)
