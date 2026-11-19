"""Interactive command-line demonstration for local Qwen communication.

Run this file from the project root with ``uv run python stages/stage1/stage1.py``.
The small path setup lets Python find ``src`` during direct script execution
without requiring the project to be installed as a package first.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# A directly executed script starts with its own folder on sys.path. Add the
# project root so this stage can reuse the dedicated LLM module under src/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm import LLMError, QwenClient  # noqa: E402  (path setup must come first)


def main() -> int:
    """Check local model availability, then answer one or more prompts.

    An optional ``--prompt`` is useful for a quick one-shot check. With no
    argument, the program stays in a prompt loop so multiple questions can be
    sent through the same configured client until the user types ``:quit``.
    """
    parser = argparse.ArgumentParser(description="Send prompts to your local Qwen model via Ollama.")
    parser.add_argument("--prompt", help="Send one prompt and exit instead of opening the interactive loop.")
    args = parser.parse_args()

    client = QwenClient()
    try:
        models = client.check_connection()
    except LLMError as exc:
        print(f"Connection check failed: {exc}", file=sys.stderr)
        print("Confirm Ollama is running and that the configured model is available.", file=sys.stderr)
        return 1

    print(f"Connected to Ollama. Available models: {', '.join(models)}")
    if args.prompt is not None:
        return _answer(client, args.prompt)

    print("Enter a prompt, or type :quit to exit.")
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Stage 1.")
            return 0
        if prompt.lower() in {":quit", ":q", "exit"}:
            print("Exiting Stage 1.")
            return 0
        if not prompt:
            print("Please enter a non-empty prompt.")
            continue
        if _answer(client, prompt) != 0:
            return 1


def _answer(client: QwenClient, prompt: str) -> int:
    """Print one model response and convert inference errors to a status code."""
    try:
        print(f"Qwen: {client.generate(prompt)}")
    except (LLMError, ValueError) as exc:
        print(f"Unable to generate a response: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
