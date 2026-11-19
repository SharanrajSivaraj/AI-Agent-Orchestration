"""Agent that computes simple statistics from upstream research text."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .base_agent import Agent, AgentResult


_COMMON_WORDS = {
    "about", "after", "also", "and", "are", "been", "but", "for", "from",
    "has", "have", "into", "its", "more", "not", "that", "the", "their",
    "this", "through", "was", "were", "which", "with", "within",
}


class DataAnalysisAgent(Agent):
    """Count text features and identify frequent informative terms."""

    name = "data_analysis"
    description = "Calculates text statistics and extracts frequent terms from an upstream research result."
    instructions = "Compute counts from supplied text only; do not introduce new research or unsupported claims."

    def run(self, task_input: dict[str, Any]) -> AgentResult:
        """Analyze a text value or the summary returned by a research dependency."""
        # Prefer a successful research result over a short model-written
        # placeholder such as "hotel reviews and cost data". A caller can opt
        # into analyzing its exact text with the explicit flag below.
        text = task_input.get("text") if task_input.get("analyze_provided_text") is True else None
        dependencies = task_input.get("dependencies", {})
        if text is None and isinstance(dependencies, dict):
            # Task IDs are chosen by the planner and can vary (for example
            # ``research_solar``), so find an actual upstream summary by its
            # structured field instead of guessing the task ID.
            for dependency in dependencies.values():
                if not isinstance(dependency, dict) or not dependency.get("success"):
                    continue
                output = dependency.get("output")
                candidate = output.get("summary") if isinstance(output, dict) else None
                if isinstance(candidate, str) and candidate.strip():
                    text = candidate
                    break
        if text is None:
            text = task_input.get("text")
        if not isinstance(text, str) or not text.strip():
            return AgentResult(
                self.name,
                False,
                {},
                "The data analysis agent needs text or a successful research dependency.",
            )
        words = re.findall(r"[A-Za-z][A-Za-z'-]*", text.lower())
        counts = Counter(word for word in words if word not in _COMMON_WORDS and len(word) > 2)
        sentence_count = len([part for part in re.split(r"[.!?]+", text) if part.strip()])
        return AgentResult(
            self.name,
            True,
            {
                "word_count": len(words),
                "sentence_count": sentence_count,
                "top_terms": [word for word, _count in counts.most_common(5)],
            },
        )
