"""Groq chat wrapper. Key is read from GROQ_API_KEY env var."""

from __future__ import annotations

import os
import time
from typing import Protocol

class LLM(Protocol):
    def generate(self, prompt: str) -> str: ...

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_REASONING_EFFORT = "low"
RETRY_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 1.5

class GroqLLM:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY belum diisi. Set di .env atau environment Render.")
        from groq import Groq

        self.model = model or os.getenv("GROQ_MODEL") or DEFAULT_MODEL
        self.reasoning_effort = reasoning_effort or os.getenv("GROQ_REASONING_EFFORT", DEFAULT_REASONING_EFFORT)
        self._client = Groq(api_key=key)

    def generate(self, prompt: str) -> str:
        from groq import APIConnectionError, APITimeoutError, InternalServerError

        last_error: Exception | None = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_completion_tokens=1500,
                    reasoning_effort=self.reasoning_effort,
                )
                return response.choices[0].message.content or ""
            except (APIConnectionError, APITimeoutError, InternalServerError) as exc:
                last_error = exc
                if attempt + 1 < RETRY_ATTEMPTS:
                    time.sleep(RETRY_DELAY_SECONDS * (attempt + 1))
        assert last_error is not None
        raise last_error
