"""Agent that formats upstream research and analysis into a concise report."""

from __future__ import annotations

from typing import Any

from .base_agent import Agent, AgentResult


class ReportAgent(Agent):
    """Create a factual report from dependency outputs without new research."""

    name = "report"
    description = "Formats existing research and analysis results into a short report."
    instructions = "Use only successful upstream research and analysis outputs; do not invent facts or sources."

    def run(self, task_input: dict[str, Any]) -> AgentResult:
        """Combine research and text-analysis outputs passed by the executor."""
        dependencies = task_input.get("dependencies", {})
        if not isinstance(dependencies, dict):
            return AgentResult(self.name, False, {}, "Report dependencies must be a mapping.")
        dependency_outputs = [
            dependency.get("output")
            for dependency in dependencies.values()
            if isinstance(dependency, dict) and dependency.get("success")
            and isinstance(dependency.get("output"), dict)
        ]
        research_outputs = [
            output for output in dependency_outputs if isinstance(output.get("summary"), str)
        ]
        research_output = research_outputs[0] if research_outputs else None
        analysis_output = next(
            (output for output in dependency_outputs if "word_count" in output and "top_terms" in output),
            None,
        )
        if not isinstance(research_output, dict):
            return AgentResult(
                self.name,
                False,
                {},
                "The report needs a successful research result.",
            )
        title = research_output.get("title", "Research summary")
        summary = research_output.get("summary", "")
        if len(research_outputs) == 1:
            research_sections = f"## Research summary\n{summary}"
        else:
            research_sections = "\n\n".join(
                f"## {output.get('title', 'Research result')}\n{output.get('summary', '')}"
                for output in research_outputs
            )
        report_text = f"# {title}\n\n{research_sections}"
        if isinstance(analysis_output, dict):
            top_terms = analysis_output.get("top_terms", [])
            report_text += (
                "\n\n## Text analysis\n"
                f"The source summary contains {analysis_output.get('word_count', 0)} words "
                f"across {analysis_output.get('sentence_count', 0)} sentences. "
                f"Frequent terms: {', '.join(top_terms) if isinstance(top_terms, list) else 'not available'}."
            )
        return AgentResult(
            self.name,
            True,
            {
                "title": title,
                "report": report_text,
                "source_url": research_output.get("url"),
                "source_urls": [output.get("url") for output in research_outputs if output.get("url")],
            },
        )
