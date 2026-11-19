"""Deterministic Stage 1 tests that do not need a running model or network."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from src.llm import LLMResponseError, LLMUnavailableError, QwenClient, QwenConfig


class FakeHTTPResponse:
    """Minimal context-manager response that behaves like urllib's response."""

    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


class QwenClientTests(unittest.TestCase):
    """Check request construction, response parsing, and failure handling."""

    def setUp(self) -> None:
        self.client = QwenClient(QwenConfig(model="qwen3:8b"))

    @patch("src.llm.qwen_client.urlopen")
    def test_model_reachability_and_chat_generation(self, mock_urlopen: object) -> None:
        """The client should discover Qwen and return generated text from JSON."""
        mock_urlopen.side_effect = [
            FakeHTTPResponse({"models": [{"name": "qwen3:8b"}]}),
            FakeHTTPResponse(
                {"message": {"role": "assistant", "content": "Hello from Qwen."}}
            ),
        ]

        self.assertEqual(self.client.check_connection(), ["qwen3:8b"])
        self.assertEqual(self.client.generate("Say hello"), "Hello from Qwen.")
        self.assertEqual(mock_urlopen.call_count, 2)  # type: ignore[attr-defined]

    @patch("src.llm.qwen_client.urlopen")
    def test_multiple_prompts_can_use_the_same_client(
        self, mock_urlopen: object
    ) -> None:
        """Repeated calls should create separate requests without shared state."""
        mock_urlopen.side_effect = [
            FakeHTTPResponse({"message": {"content": "First answer"}}),
            FakeHTTPResponse({"message": {"content": "Second answer"}}),
        ]

        self.assertEqual(self.client.generate("First"), "First answer")
        self.assertEqual(self.client.generate("Second"), "Second answer")
        self.assertEqual(mock_urlopen.call_count, 2)  # type: ignore[attr-defined]

    @patch("src.llm.qwen_client.urlopen")
    def test_missing_model_is_reported(self, mock_urlopen: object) -> None:
        """A reachable service without the requested model is a clear failure."""
        mock_urlopen.return_value = FakeHTTPResponse(
            {"models": [{"name": "other:latest"}]}
        )
        with self.assertRaisesRegex(LLMUnavailableError, "qwen3:8b"):
            self.client.check_connection()

    @patch("src.llm.qwen_client.urlopen")
    def test_unreachable_runtime_is_reported(self, mock_urlopen: object) -> None:
        """Transport errors should be translated into actionable client errors."""
        from urllib.error import URLError

        mock_urlopen.side_effect = URLError("connection refused")
        with self.assertRaisesRegex(LLMUnavailableError, "Could not reach Ollama"):
            self.client.check_connection()

    def test_empty_prompt_is_rejected_before_http_request(self) -> None:
        """Invalid local input should fail early rather than spend inference time."""
        with self.assertRaisesRegex(ValueError, "non-whitespace"):
            self.client.generate("   ")

    @patch("src.llm.qwen_client.urlopen")
    def test_incomplete_model_response_is_reported(self, mock_urlopen: object) -> None:
        """A malformed chat payload should not be presented as a valid answer."""
        mock_urlopen.return_value = FakeHTTPResponse({"message": {"content": " "}})
        with self.assertRaises(LLMResponseError):
            self.client.generate("A question")

    @patch("src.llm.qwen_client.urlopen")
    def test_system_instructions_are_sent_as_a_separate_message(self, mock_urlopen: object) -> None:
        """Agent instructions use the API system role instead of user content."""
        mock_urlopen.return_value = FakeHTTPResponse({"message": {"content": "Ready."}})

        self.client.generate("What is 2 + 2?", system_prompt="Use the calculator when needed.")

        request = mock_urlopen.call_args.args[0]  # type: ignore[attr-defined]
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(body["messages"][0], {
            "role": "system",
            "content": "Use the calculator when needed.",
        })
        self.assertEqual(body["messages"][1], {"role": "user", "content": "What is 2 + 2?"})


if __name__ == "__main__":
    unittest.main()
