"""Google GenAI client and text-generation wrapper for the assistant."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from collections.abc import Iterator
from typing import Any, Callable

from config import (
    ASSISTANT_MAX_OUTPUT_TOKENS,
    ASSISTANT_REQUEST_TIMEOUT_MS,
    GEMINI_ASSISTANT_MODEL,
)
from ai.instructions import ASSISTANT_SYSTEM_INSTRUCTION
from networking.gemini_proxy import ProxyConfigurationError, create_gemini_client

class GeminiAssistantError(RuntimeError):
    """A Gemini assistant request could not be completed."""


@dataclass(frozen=True)
class _GeminiRuntime:
    client: Any
    types: Any


def _create_gemini_runtime() -> _GeminiRuntime:
    try:
        from dotenv import load_dotenv
        from google import genai
        from google.genai import types
    except ImportError as error:
        raise GeminiAssistantError(
            "Gemini dependencies are missing. Install the packages in requirements.txt."
        ) from error

    env_file = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(env_file, override=False)
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise GeminiAssistantError(
            "GEMINI_API_KEY is missing. Add it to the project .env file and restart."
        )
    try:
        client = create_gemini_client(
            genai,
            api_key.strip(),
            types,
            timeout_ms=ASSISTANT_REQUEST_TIMEOUT_MS,
        )
    except ProxyConfigurationError as error:
        raise GeminiAssistantError(str(error)) from error
    return _GeminiRuntime(client=client, types=types)


class GeminiAssistant:
    """Generate bounded text answers through Google's official GenAI SDK."""

    def __init__(
        self,
        client_factory: Callable[[], _GeminiRuntime] = _create_gemini_runtime,
        model: str = GEMINI_ASSISTANT_MODEL,
    ) -> None:
        self._client_factory = client_factory
        self.model = model
        self._runtime: _GeminiRuntime | None = None

    def generate_stream(self, prompt: str) -> Iterator[str]:
        try:
            if self._runtime is None:
                self._runtime = self._client_factory()
            stream = self._runtime.client.models.generate_content_stream(
                model=self.model,
                contents=prompt,
                config=self._runtime.types.GenerateContentConfig(
                    system_instruction=ASSISTANT_SYSTEM_INSTRUCTION,
                    temperature=0.3,
                    max_output_tokens=ASSISTANT_MAX_OUTPUT_TOKENS,
                ),
            )
            emitted_text = False
            try:
                for chunk in stream:
                    text = getattr(chunk, "text", None)
                    if not isinstance(text, str) or not text:
                        continue
                    emitted_text = True
                    yield text
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            if not emitted_text:
                raise GeminiAssistantError(
                    "Gemini returned an empty answer. Please rephrase your question and try again."
                )
        except GeminiAssistantError:
            raise
        except Exception as error:
            raise GeminiAssistantError(_explain_api_error(error)) from error

    def generate(self, prompt: str) -> str:
        """Keep a compatibility wrapper for callers that require a complete answer."""
        return "".join(self.generate_stream(prompt)).strip()


def _explain_api_error(error: Exception) -> str:
    detail = str(error).strip()
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        detail = detail.replace(api_key, "[redacted]")
    searchable = f"{type(error).__name__} {detail}".casefold()
    if any(token in searchable for token in ("429", "resource_exhausted", "quota", "rate limit")):
        return (
            "Gemini rate or quota limit reached. Wait briefly, check your Google AI "
            "quota, and try again."
        )
    if any(token in searchable for token in ("401", "403", "api key", "unauthenticated")):
        return (
            "Gemini authentication failed. Check that GEMINI_API_KEY in .env is "
            "valid and enabled for the Gemini API."
        )
    if isinstance(error, (TimeoutError, ConnectionError, OSError)) or any(
        token in searchable
        for token in ("timeout", "connection", "network", "unavailable", "503", "502")
    ):
        return "Could not reach Gemini. Check your internet connection and try again."
    safe_detail = detail or type(error).__name__
    return f"Gemini request failed ({type(error).__name__}): {safe_detail}"
