"""Command-line demonstration of single, parallel, and sequential agents."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Direct execution starts with stages/stage3 on sys.path; add the project root
# so all stages can share the LLM client, agent classes, and coordinator.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm import LLMError, QwenClient  # noqa: E402
from src.orchestrator.multi_agent import (  # noqa: E402
    MultiAgentCoordinator,
    PlanningError,
    build_default_agents,
)


def main() -> int:
    """Initialize local Qwen, show all agents, then serve requests."""
    parser = argparse.ArgumentParser(description="Run the Stage 3 multi-agent demonstration.")
    parser.add_argument("--prompt", help="Handle one request and exit instead of opening the interactive loop.")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )

    llm = QwenClient()
    try:
        models = llm.check_connection()
    except LLMError as exc:
        print(f"Connection check failed: {exc}", file=sys.stderr)
        print("Confirm Ollama is running and the configured model is available.", file=sys.stderr)
        return 1

    agents = build_default_agents()
    coordinator = MultiAgentCoordinator(llm, agents)
    print(f"Connected to Ollama. Available models: {', '.join(models)}", flush=True)
    print("Available agents:", flush=True)
    for agent in agents.values():
        print(f"- {agent.name}: {agent.description}", flush=True)

    if args.prompt is not None:
        return _handle_one(coordinator, args.prompt)

    print("Enter a request, or type :quit to exit.")
    while True:
        try:
            user_request = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Stage 3.")
            return 0
        if user_request.lower() in {":quit", ":q", "exit"}:
            print("Exiting Stage 3.")
            return 0
        if not user_request:
            print("Please enter a non-empty request.")
            continue
        if _handle_one(coordinator, user_request) != 0:
            return 1


def _handle_one(coordinator: MultiAgentCoordinator, user_request: str) -> int:
    """Run one asynchronous coordination cycle and print its full result."""
    try:
        result = asyncio.run(coordinator.handle(user_request))
    except (LLMError, PlanningError, ValueError) as exc:
        print(f"Could not handle the request: {exc}", file=sys.stderr)
        return 1

    selected = ", ".join(task.agent_name for task in result.plan.tasks) or "none"
    print(f"Execution strategy: {result.plan.strategy}")
    print(f"Selected agents: {selected}")
    for task in result.plan.tasks:
        outcome = result.task_results[task.task_id]
        print(f"Result from {task.agent_name} ({task.task_id}): {outcome}")
    print(f"Qwen: {result.response}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
