"""OpenAI-compatible chat completions client, using only the standard library."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from harness.llm import LlmUnavailableError


class OpenAiLlm:
    def __init__(self, api_key: str, base_url: str, model: str, timeout_s: float) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        _require_secure_url(base_url)
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._timeout_s = timeout_s

    def complete(self, messages: list[dict[str, str]]) -> str:
        body = json.dumps({
            "model": self._model,
            "temperature": 0,
            "messages": [_to_chat_message(m) for m in messages],
        }).encode("utf-8")
        request = urllib.request.Request(
            self._url,
            data=body,
            method="POST",
            headers={"content-type": "application/json", "authorization": f"Bearer {self._api_key}"},
        )
        payload = self._send(request)
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmUnavailableError("LLM response had no text content", retryable=True) from exc
        if not isinstance(content, str):
            raise LlmUnavailableError("LLM response had no text content", retryable=True)
        return content

    def _send(self, request: urllib.request.Request) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            retryable = exc.code == 429 or exc.code >= 500
            raise LlmUnavailableError(f"LLM HTTP {exc.code}", retryable=retryable) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LlmUnavailableError(f"LLM request failed: {exc}", retryable=True) from exc
        except json.JSONDecodeError as exc:
            raise LlmUnavailableError("LLM returned invalid JSON", retryable=True) from exc


def _to_chat_message(message: dict[str, str]) -> dict[str, str]:
    # Tool observations are sent as user messages so every provider accepts them.
    if message["role"] == "tool":
        return {"role": "user", "content": f"Tool observation: {message['content']}"}
    return {"role": message["role"], "content": message["content"]}


_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def _require_secure_url(base_url: str) -> None:
    """The API key travels in a header, so plain http is allowed only for a local endpoint."""
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme == "https":
        return
    if parts.scheme == "http" and parts.hostname in _LOCAL_HOSTS:
        return
    raise ValueError("LLM_BASE_URL must use https (plain http is allowed only for localhost)")
