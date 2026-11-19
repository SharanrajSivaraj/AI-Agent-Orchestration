"""Command-line demo of Qwen selecting and using one specialized agent.

The script is independently executable from the project root. It shows the
available calculator agent, accepts a prompt or an interactive sequence, and
prints whether the agent was selected before showing the final Qwen response.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Direct script execution places stages/stage2 first on the import path. Adding
# the project root lets this file reuse the shared client and agent modules.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents import CalculatorAgent  # noqa: E402
from src.llm import LLMError, QwenClient  # noqa: E402
from src.orchestrator.single_agent import PlanningError, SingleAgentOrchestrator  # noqa: E402


def main() -> int:
    """Check the runtime, then handle one or more user requests."""
    parser = argparse.ArgumentParser(description="Run the Stage 2 calculator agent with local Qwen.")
    parser.add_argument("--prompt", help="Handle one request and exit instead of opening the interactive loop.")
    args = parser.parse_args()

    llm = QwenClient()
    try:
        models = llm.check_connection()
    except LLMError as exc:
        print(f"Connection check failed: {exc}", file=sys.stderr)
        print("Confirm Ollama is running and the configured model is available.", file=sys.stderr)
        return 1

    agent = CalculatorAgent()
    orchestrator = SingleAgentOrchestrator(llm=llm, calculator=agent)
    print(f"Connected to Ollama. Available models: {', '.join(models)}")
    print(f"Available agent: {agent.name} — {agent.description}")

    if args.prompt is not None:
        return _handle_one(orchestrator, args.prompt)

    print("Enter a request, or type :quit to exit.")
    while True:
        try:
            user_request = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Stage 2.")
            return 0
        if user_request.lower() in {":quit", ":q", "exit"}:
            print("Exiting Stage 2.")
            return 0
        if not user_request:
            print("Please enter a non-empty request.")
            continue
        if _handle_one(orchestrator, user_request) != 0:
            return 1


def _handle_one(orchestrator: SingleAgentOrchestrator, user_request: str) -> int:
    """Run one request and make selection, tool result, and final answer visible."""
    try:
        result = orchestrator.handle(user_request)
    except (LLMError, PlanningError, ValueError) as exc:
        print(f"Could not handle the request: {exc}", file=sys.stderr)
        return 1

    if result.agent_result is None:
        print("Selected agents: none (Qwen will answer directly)")
    else:
        agent_result = result.agent_result
        print(f"Selected agent: {agent_result.agent_name}")
        if agent_result.success:
            print(f"Tool result: {agent_result.output}")
        else:
            print(f"Tool error: {agent_result.error}")
    print(f"Qwen: {result.response}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
