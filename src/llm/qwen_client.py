"""Communicate with a locally served Qwen model through Ollama's HTTP API.

This module keeps transport details out of stage scripts and future agents.
It uses only Python's standard library, so the project does not need an LLM
framework or a separate API client dependency. Every stage (1-4) shares it.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LLMError(Exception):
    """Base error for failures reported by the local language-model client."""


class LLMUnavailableError(LLMError):
    """Raised when Ollama cannot be reached or the configured model is absent."""


class LLMResponseError(LLMError):
    """Raised when Ollama returns an invalid or incomplete response."""


@dataclass(frozen=True)
class QwenConfig:
    """Settings needed to address one model served by a local Ollama process.

    ``from_environment`` reads documented environment variables while keeping
    defaults safe for a single-user local installation. The frozen data class
    makes configuration read-only after client construction, reducing surprises
    when multiple prompts are sent through the same client.
    """

    base_url: str = "http://localhost:11434"
    model: str = "qwen3:8b"
    timeout_seconds: float = 120.0

    @classmethod
    def from_environment(cls) -> QwenConfig:
        """Create configuration from environment variables and validate values."""
        base_url = os.getenv("OLLAMA_BASE_URL", cls.base_url).rstrip("/")
        model = os.getenv("OLLAMA_MODEL", cls.model).strip()
        raw_timeout = os.getenv("OLLAMA_TIMEOUT_SECONDS", str(cls.timeout_seconds))
        try:
            timeout = float(raw_timeout)
        except ValueError as exc:
            raise ValueError("OLLAMA_TIMEOUT_SECONDS must be a number.") from exc
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("OLLAMA_BASE_URL must start with http:// or https://.")
        if not model:
            raise ValueError("OLLAMA_MODEL cannot be empty.")
        if timeout <= 0:
            raise ValueError("OLLAMA_TIMEOUT_SECONDS must be greater than zero.")
        return cls(base_url=base_url, model=model, timeout_seconds=timeout)


class QwenClient:
    """Small replaceable LLM interface backed by the local Ollama API.

    The rest of the application calls ``check_connection`` and ``generate``;
    it does not need to know how Ollama URLs, JSON payloads, or HTTP errors work.
    That boundary makes it possible to substitute a different compatible
    inference client later without rewriting stage scripts or agents.
    """

    def __init__(self, config: QwenConfig | None = None) -> None:
        """Store explicit settings, or load the project settings from env vars."""
        self.config = config or QwenConfig.from_environment()

    def check_connection(self) -> list[str]:
        """Check the Ollama service and return its locally available model names.

        A successful HTTP response proves the server is reachable; checking the
        returned model list separately gives a useful error when the service is
        up but ``qwen3:8b`` has not been installed or registered under that tag.
        """
        payload = self._request("GET", "/api/tags")
        models = payload.get("models")
        if not isinstance(models, list):
            raise LLMResponseError(
                "Ollama's model-list response did not contain a models list."
            )
        names = [item.get("name", "") for item in models if isinstance(item, dict)]
        if not any(self._same_model_name(name, self.config.model) for name in names):
            available = ", ".join(name for name in names if name) or "none"
            raise LLMUnavailableError(
                f"Model '{self.config.model}' is not available in Ollama. Available models: {available}."
            )
        return names

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Send a prompt to Qwen, optionally with separate system instructions.

        Ollama's ``/api/chat`` endpoint receives a JSON object with the model,
        user message, optional system message, and ``stream: false``. Keeping
        system instructions separate lets an agent define its role without
        mixing those rules into the user's request. Disabling streaming gives
        the beginner-friendly script one complete response to display.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "The prompt must contain at least one non-whitespace character."
            )
        messages = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})
        request_body = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
        }
        payload = self._request("POST", "/api/chat", request_body)
        message = payload.get("message")
        response_text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(response_text, str) or not response_text.strip():
            raise LLMResponseError("Ollama returned no text in its chat response.")
        return response_text.strip()

    @staticmethod
    def _same_model_name(available_name: str, requested_name: str) -> bool:
        """Allow Ollama's implicit ``:latest`` tag to match an untagged name."""

        def normalized(name: str) -> str:
            return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"

        return normalized(available_name) == normalized(requested_name)

    def _request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Perform one bounded JSON HTTP request and translate low-level errors.

        The timeout prevents a stalled local runtime from hanging the command
        indefinitely. HTTP and connection errors are converted into clear
        application errors so that callers can present helpful next steps.
        """
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = Request(
            f"{self.config.base_url}{path}", data=data, headers=headers, method=method
        )
        try:
            with urlopen(request, timeout=self.config.timeout_seconds) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise LLMUnavailableError(
                f"Ollama returned HTTP {exc.code}: {detail}"
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise LLMUnavailableError(
                f"Could not reach Ollama at {self.config.base_url}. Start Ollama and try again. ({exc})"
            ) from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMResponseError(
                "Ollama returned data that was not valid JSON text."
            ) from exc
        if not isinstance(decoded, dict):
            raise LLMResponseError("Ollama returned JSON with an unexpected structure.")
        return decoded
