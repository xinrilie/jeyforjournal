"""Tiny numpy vector store persisted as vectors.npy + chunks.json."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class Chunk:
    id: str
    path: str
    title: str
    text: str


@dataclass(slots=True)
class SearchResult:
    chunk: Chunk
    score: float


@dataclass(slots=True)
class VectorIndex:
    chunks: list[Chunk]
    vectors: np.ndarray

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[SearchResult]:
        if not self.chunks:
            return []
        scores = self.vectors @ query_vector.astype(np.float32)
        k = min(k, len(self.chunks))
        top = np.argsort(-scores)[:k]
        return [SearchResult(chunk=self.chunks[int(i)], score=float(scores[int(i)])) for i in top]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        payload = [asdict(c) for c in self.chunks]
        (directory / "chunks.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> VectorIndex | None:
        vectors_path = directory / "vectors.npy"
        chunks_path = directory / "chunks.json"
        if not vectors_path.exists() or not chunks_path.exists():
            return None
        vectors = np.load(vectors_path).astype(np.float32)
        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in raw]
        if len(chunks) != len(vectors):
            return None
        return cls(chunks=chunks, vectors=vectors)
