"""Chunk, embed and store vault notes with observable indexing status."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from jejak.embeddings import Embedder
from jejak.store import Chunk, VectorIndex
from jejak.vault import Note, chunk_text

logger = logging.getLogger(__name__)

Status = Literal["idle", "indexing", "ready", "error"]


@dataclass(slots=True)
class IndexStatus:
    status: Status = "idle"
    progress: float = 0.0
    note_count: int = 0
    error: str | None = None


class Indexer:
    def __init__(self, embedder: Embedder, index_dir: Path, batch_size: int = 16) -> None:
        self.embedder = embedder
        self.index_dir = index_dir
        self.batch_size = batch_size
        self.status = IndexStatus()
        self.store: VectorIndex | None = None

    def mark_indexing(self, notes: list[Note]) -> None:
        self.status = IndexStatus(status="indexing", progress=0.0, note_count=len(notes))

    def load_existing(self, directory: Path | None = None) -> bool:
        store = VectorIndex.load(directory or self.index_dir)
        if store is None:
            return False
        self.store = store
        self.status = IndexStatus(status="ready", progress=1.0, note_count=len({c.path for c in store.chunks}))
        return True

    def _build_chunks(self, notes: list[Note]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for note in notes:
            for i, piece in enumerate(chunk_text(note.body)):
                chunks.append(Chunk(id=f"{note.path}#{i}", path=note.path, title=note.title, text=piece))
        return chunks

    def index(self, notes: list[Note], progress_cb: Callable[[float], None] | None = None) -> None:
        self.mark_indexing(notes)
        try:
            chunks = self._build_chunks(notes)
            if not chunks:
                for name in ("vectors.npy", "chunks.json"):
                    (self.index_dir / name).unlink(missing_ok=True)
                self.store = None
                self.status = IndexStatus(status="ready", progress=1.0, note_count=len(notes))
                if progress_cb:
                    progress_cb(1.0)
                return

            vectors: list[np.ndarray] = []
            for start in range(0, len(chunks), self.batch_size):
                batch = chunks[start:start + self.batch_size]
                vectors.append(np.asarray(self.embedder.embed([c.text for c in batch]), dtype=np.float32))
                progress = min(1.0, (start + len(batch)) / len(chunks))
                self.status.progress = progress
                if progress_cb:
                    progress_cb(progress)

            store = VectorIndex(chunks=chunks, vectors=np.vstack(vectors))
            store.save(self.index_dir)
            self.store = store
            self.status = IndexStatus(status="ready", progress=1.0, note_count=len(notes))
        except Exception as exc:
            self.status = IndexStatus(status="error", progress=0.0, note_count=len(notes), error=str(exc))
            raise

    async def index_async(self, notes: list[Note]) -> None:
        try:
            await asyncio.to_thread(self.index, notes)
        except Exception:
            logger.exception("Vault indexing failed")
