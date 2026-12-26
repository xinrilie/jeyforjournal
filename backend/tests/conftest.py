from pathlib import Path

import numpy as np
import pytest

from jejak.vault import Note


class FakeEmbedder:
    """Maps each text to a fixed vector so tests can control ranking."""

    def __init__(self, vectors: dict[str, list[float]] | None = None):
        self.vectors = vectors or {}
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        rows = []
        for text in texts:
            vec = np.array(self.vectors.get(text, [1.0, 0.0]), dtype=np.float32)
            norm = np.linalg.norm(vec)
            rows.append(vec / norm if norm else vec)
        return np.vstack(rows)


class FakeLLM:
    def __init__(self, answer: str = "jawaban"):
        self.answer = answer
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answer


@pytest.fixture
def notes() -> list[Note]:
    return [
        Note(path="Fiqih/Puasa.md", title="Puasa Arafah", body="Puasa Arafah hukumnya sunnah.", tags=("fiqih",), links=()),
        Note(path="Hadist/Keutamaan.md", title="Keutamaan Amal", body="Amal saleh bulan Dzulhijjah.", tags=(), links=()),
    ]
