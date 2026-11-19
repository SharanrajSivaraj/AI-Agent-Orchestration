"""Command-line entry point for the registry-backed Stage 4 orchestrator."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Direct execution puts stages/stage4 on sys.path. Add the project root so the
# entry point can import the reusable Stage 4 components from src/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm import LLMError, QwenClient  # noqa: E402
from src.orchestrator.stage4_factory import create_stage4_orchestrator  # noqa: E402
from src.orchestrator.stage4_orchestrator import Stage4Orchestrator  # noqa: E402


def main() -> int:
    """Check local Qwen, list registry agents, then accept requests."""
    parser = argparse.ArgumentParser(description="Run the Stage 4 agent orchestration engine.")
    parser.add_argument("--prompt", help="Handle one request and exit instead of opening the interactive loop.")
    parser.add_argument("--log-file", default="logs/stage4.jsonl", help="Structured JSON-lines log file path.")
    args = parser.parse_args()

    llm = QwenClient()
    try:
        models = llm.check_connection()
    except LLMError as exc:
        print(f"Connection check failed: {exc}", file=sys.stderr)
        print("Confirm Ollama is running and the configured Qwen model is available.", file=sys.stderr)
        return 1

    orchestrator = create_stage4_orchestrator(llm=llm, log_path=args.log_file)
    print(f"Connected to Ollama. Available models: {', '.join(models)}", flush=True)
    print("Registered agents:", flush=True)
    for definition in orchestrator.registry.list_agents():
        print(
            f"- {definition.name}: {definition.responsibility} "
            f"(capabilities: {', '.join(definition.capabilities)})",
            flush=True,
        )
    print(f"Structured execution log: {Path(args.log_file)}", flush=True)

    if args.prompt is not None:
        return _handle_one(orchestrator, args.prompt)

    print("Enter a request, or type :quit to exit.")
    while True:
        try:
            user_request = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Stage 4.")
            return 0
        if user_request.lower() in {":quit", ":q", "exit"}:
            print("Exiting Stage 4.")
            return 0
        if not user_request:
            print("Please enter a non-empty request.")
            continue
        if _handle_one(orchestrator, user_request) != 0:
            return 1


def _handle_one(orchestrator: Stage4Orchestrator, user_request: str) -> int:
    """Run one orchestration cycle and print its plan, task records, and answer."""
    try:
        result = asyncio.run(orchestrator.run(user_request))
    except (LLMError, ValueError, RuntimeError) as exc:
        print(f"Orchestration failed: {exc}", file=sys.stderr)
        return 1

    print(f"Execution ID: {result.execution_id}")
    print(f"Overall status: {result.overall_status}")
    if result.plan.tasks:
        print("Validated plan:")
        for task in result.plan.tasks:
            dependencies = ", ".join(task.depends_on) or "none"
            print(f"- {task.task_id}: {task.agent_name} (depends on: {dependencies})")
    else:
        print("Validated plan: no specialized agent required")
    for record in result.records:
        print(
            f"Task {record.task_id} [{record.status}; attempts={record.attempts}]: "
            f"agent={record.agent_name}, tools={list(record.tools)}"
        )
        if record.result is not None:
            print(f"  Agent result: {record.result}")
        if record.error:
            print(f"  Error: {record.error}")
    print(
        "Result counts: "
        f"{result.aggregate.succeeded} succeeded, {result.aggregate.failed} failed, "
        f"{result.aggregate.skipped} skipped"
    )
    print(f"Response: {result.final_response}")
    return 0 if result.overall_status in {"succeeded", "partial_failure", "routing_error", "planning_error"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
