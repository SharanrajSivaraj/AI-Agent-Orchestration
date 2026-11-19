"""Agent interfaces and the Stage 2 calculator specialization."""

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
