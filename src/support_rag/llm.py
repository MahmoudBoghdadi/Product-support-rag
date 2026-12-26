"""Talk to a language model server.

Anything that speaks the OpenAI chat format works: Ollama, llama.cpp or vLLM.
"""

from __future__ import annotations

import json

import httpx


class ModelUnavailable(Exception):
    """The server is down, too slow, or did not return what was asked for."""


class LanguageModel:
    def __init__(self, url: str, model: str, timeout: float = 30.0) -> None:
        self.model = model
        self.client = httpx.Client(base_url=url, timeout=timeout)

    def _chat(self, messages: list[dict], max_tokens: int, **options) -> str:
        try:
            response = self.client.post(
                "/chat/completions",
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": max_tokens,
                    "reasoning_effort": "none",
                    **options,
                },
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"] or ""
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as error:
            raise ModelUnavailable(str(error)) from error

    def text(self, messages: list[dict], max_tokens: int = 160) -> str:
        return self._chat(messages, max_tokens).strip()

    def json(self, messages: list[dict], schema: dict, max_tokens: int = 200) -> dict:
        reply = self._chat(
            messages,
            max_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": schema},
            },
        )
        try:
            return json.loads(reply)
        except json.JSONDecodeError as error:
            raise ModelUnavailable(f"not JSON: {reply[:80]!r}") from error

    def ready(self) -> bool:
        try:
            return self.client.get("/models", timeout=2.0).status_code == 200
        except httpx.HTTPError:
            return False
