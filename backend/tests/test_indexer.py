import numpy as np
from pathlib import Path

from jejak.indexer import Indexer
from jejak.vault import Note


def test_index_transitions_to_ready_and_builds_store(tmp_path: Path):
    notes = [Note(path="A.md", title="A", body="alfa beta", tags=(), links=())]
    embedder = NumpyEmbedder()
    indexer = Indexer(embedder=embedder, index_dir=tmp_path)

    assert indexer.status.status == "idle"

    indexer.index(notes)

    assert indexer.status.status == "ready"
    assert indexer.status.progress == 1.0
    assert indexer.status.note_count == 1
    assert indexer.store is not None
    assert indexer.store.chunks[0].path == "A.md"


def test_index_empty_vault_is_ready_with_no_store(tmp_path: Path):
    indexer = Indexer(embedder=NumpyEmbedder(), index_dir=tmp_path)
    indexer.index([])

    assert indexer.status.status == "ready"
    assert indexer.status.note_count == 0
    assert indexer.store is None


def test_index_failure_sets_error_status(tmp_path: Path):
    class BrokenEmbedder:
        def embed(self, texts):
            raise RuntimeError("model rusak")

    indexer = Indexer(embedder=BrokenEmbedder(), index_dir=tmp_path)
    notes = [Note(path="A.md", title="A", body="isi", tags=(), links=())]

    try:
        indexer.index(notes)
    except RuntimeError:
        pass

    assert indexer.status.status == "error"
    assert "model rusak" in indexer.status.error


def test_index_batches_and_reports_progress(tmp_path: Path):
    notes = [
        Note(path=f"N{i}.md", title=f"N{i}", body="isi " * 50, tags=(), links=())
        for i in range(5)
    ]
    embedder = NumpyEmbedder()
    progress_seen: list[float] = []
    indexer = Indexer(embedder=embedder, index_dir=tmp_path, batch_size=2)

    indexer.index(notes, progress_cb=progress_seen.append)

    assert progress_seen[-1] == 1.0
    assert progress_seen == sorted(progress_seen)
    assert max(len(c) for c in embedder.calls) <= 2


class NumpyEmbedder:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return np.ones((len(texts), 2), dtype=np.float32) * 0.5
