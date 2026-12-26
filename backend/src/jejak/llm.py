"""Groq chat wrapper. Key is read from GROQ_API_KEY env var."""

from __future__ import annotations

import os
from typing import Protocol

class LLM(Protocol):
    def generate(self, prompt: str) -> str: ...

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_REASONING_EFFORT = "low"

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
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_completion_tokens=1500,
            reasoning_effort=self.reasoning_effort,
        )
        return response.choices[0].message.content or ""
