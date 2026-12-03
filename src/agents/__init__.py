"""Specialized agents: the shared ``Agent`` contract and the five implementations.

Each agent does one job and returns an ``AgentResult``. Agents never call the
LLM; they call a local tool or a public API (see ``src/tools``).
"""

from .base_agent import Agent, AgentResult
from .calculator_agent import CalculatorAgent
from .data_analysis_agent import DataAnalysisAgent
from .report_agent import ReportAgent
from .research_agent import ResearchAgent
from .weather_agent import WeatherAgent

__all__ = [
    "Agent",
    "AgentResult",
    "CalculatorAgent",
    "DataAnalysisAgent",
    "ReportAgent",
    "ResearchAgent",
    "WeatherAgent",
]
