"""Build the default Stage 4 registry from the reusable Stage 1–3 agents."""

from __future__ import annotations

from ..agents import (
    CalculatorAgent,
    DataAnalysisAgent,
    ReportAgent,
    ResearchAgent,
    WeatherAgent,
)
from .agent_registry import AgentDefinition, AgentRegistry


def create_default_registry() -> AgentRegistry:
    """Register available agents with capabilities, responsibilities, and tools."""
    registry = AgentRegistry()
    definitions = [
        AgentDefinition(
            name="calculator",
            description="Performs bounded arithmetic with a safe AST-based calculator.",
            responsibility="Return exact arithmetic results without executing arbitrary code.",
            capabilities=("arithmetic", "calculation", "math"),
            tools=("calculate",),
            agent=CalculatorAgent(),
        ),
        AgentDefinition(
            name="weather",
            description="Retrieves current conditions for a named city.",
            responsibility="Use Open-Meteo to geocode a city and fetch its current weather fields.",
            capabilities=("weather", "current conditions", "temperature", "location"),
            tools=("Open-Meteo geocoding", "Open-Meteo current forecast"),
            agent=WeatherAgent(),
        ),
        AgentDefinition(
            name="research",
            description="Finds one relevant Wikipedia article and its summary.",
            responsibility="Retrieve a relevant page title, summary, and source URL.",
            capabilities=("research", "search", "encyclopedia", "source"),
            tools=("Wikipedia page search", "Wikipedia page summary"),
            agent=ResearchAgent(),
        ),
        AgentDefinition(
            name="data_analysis",
            description="Computes text statistics and frequent terms from supplied text.",
            responsibility="Analyze source text or a successful research dependency without adding facts.",
            capabilities=("analysis", "statistics", "text analysis", "counting"),
            tools=("word counter", "sentence counter", "term frequency"),
            agent=DataAnalysisAgent(),
        ),
        AgentDefinition(
            name="report",
            description="Formats successful research and analysis outputs into a concise report.",
            responsibility="Combine upstream evidence and statistics without doing new research.",
            capabilities=("report", "summarization", "formatting"),
            tools=("report formatter",),
            agent=ReportAgent(),
            metadata={"allow_partial_dependencies": True},
        ),
    ]
    for definition in definitions:
        registry.register(definition)
    return registry
