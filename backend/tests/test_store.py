import numpy as np
from pathlib import Path

from jejak.store import Chunk, VectorIndex


def make_index():
    chunks = [
        Chunk(id="a", path="A.md", title="A", text="aaaaaaaaaa"),
        Chunk(id="b", path="B.md", title="B", text="bbbbbbbbbb"),
        Chunk(id="c", path="C.md", title="C", text="cccccccccc"),
    ]
    vectors = np.array([[1, 0], [0, 1], [0.7, 0.7]], dtype=np.float32)
    return VectorIndex(chunks=chunks, vectors=vectors)


def test_search_returns_most_similar_first():
    index = make_index()
    results = index.search(np.array([0.9, 0.1], dtype=np.float32), k=2)

    assert [r.chunk.id for r in results] == ["a", "c"]
    assert results[0].score > results[1].score


def test_search_k_larger_than_index_is_clamped():
    index = make_index()
    assert len(index.search(np.array([1.0, 0.0], dtype=np.float32), k=10)) == 3


def test_save_load_roundtrip(tmp_path: Path):
    index = make_index()
    index.save(tmp_path)
    loaded = VectorIndex.load(tmp_path)

    assert loaded is not None
    assert [c.id for c in loaded.chunks] == ["a", "b", "c"]
    assert np.allclose(loaded.vectors, index.vectors)
    assert VectorIndex.load(tmp_path / "missing") is None
