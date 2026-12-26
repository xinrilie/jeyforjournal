import numpy as np

from jejak.rag import answer_question, build_prompt
from jejak.store import Chunk, SearchResult


def test_build_prompt_includes_context_and_question():
    results = [
        SearchResult(chunk=Chunk(id="a", path="A.md", title="Puasa", text="Hukum puasa Arafah sunnah."), score=0.9)
    ]
    prompt = build_prompt("Apa hukum puasa Arafah?", results)

    assert "Hukum puasa Arafah sunnah." in prompt
    assert "Apa hukum puasa Arafah?" in prompt
    assert "Puasa" in prompt


def test_answer_question_retrieves_and_returns_unique_sources():
    class Embedder:
        def embed(self, texts):
            return np.array([[1.0, 0.0]], dtype=np.float32)

    class Store:
        def search(self, vector, k):
            return [
                SearchResult(chunk=Chunk(id="a1", path="A.md", title="A", text="satu"), score=0.9),
                SearchResult(chunk=Chunk(id="a2", path="A.md", title="A", text="dua"), score=0.8),
                SearchResult(chunk=Chunk(id="b", path="B.md", title="B", text="tiga"), score=0.7),
            ]

    class LLM:
        def generate(self, prompt):
            self.prompt = prompt
            return "jawaban ai"

    llm = LLM()
    result = answer_question("pertanyaan", embedder=Embedder(), store=Store(), llm=llm)

    assert result.answer == "jawaban ai"
    assert [s.path for s in result.sources] == ["A.md", "B.md"]
    assert "pertanyaan" in llm.prompt


def test_retrieve_prefers_matching_title_and_expands_neighbors():
    from jejak.rag import retrieve
    from jejak.store import VectorIndex

    class Embedder:
        def embed(self, texts):
            return np.array([[1.0, 0.0]], dtype=np.float32)

    chunks = [
        Chunk(id="Istikharah.md#0", path="Istikharah.md", title="Panduan Shalat Istikharah", text="pembukaan"),
        Chunk(id="Istikharah.md#1", path="Istikharah.md", title="Panduan Shalat Istikharah", text="tata cara"),
        Chunk(id="Istikharah.md#2", path="Istikharah.md", title="Panduan Shalat Istikharah", text="doa"),
        Chunk(id="Lain.md#0", path="Lain.md", title="Catatan Lain", text="tidak nyambung"),
    ]
    vectors = np.array(
        [
            [0.55, 0.0],
            [0.50, 0.0],
            [0.45, 0.0],
            [0.90, 0.0],
        ],
        dtype=np.float32,
    )
    store = VectorIndex(chunks=chunks, vectors=vectors)

    results = retrieve("jelaskan isi catatan tentang shalat istikharah", Embedder(), store, k=1, max_chunks=3)

    assert results[0].chunk.path == "Istikharah.md"
    ids = {r.chunk.id for r in results}
    assert "Istikharah.md#1" in ids
    assert "Lain.md#0" not in ids


def test_answer_question_returns_excerpts():
    class Embedder:
        def embed(self, texts):
            return np.array([[1.0, 0.0]], dtype=np.float32)

    class Store:
        def search(self, vector, k):
            return [SearchResult(chunk=Chunk(id="a#0", path="A.md", title="A", text="Isi catatan penting."), score=0.9)]

    class LLM:
        def generate(self, prompt):
            return "jawaban"

    result = answer_question("tanya", embedder=Embedder(), store=Store(), llm=LLM())
    assert result.sources[0].excerpt == "Isi catatan penting."


def test_retrieve_finds_title_match_even_when_vector_score_is_low():
    from jejak.rag import retrieve
    from jejak.store import VectorIndex

    class Embedder:
        def embed(self, texts):
            return np.array([[1.0, 0.0]], dtype=np.float32)

    chunks = [Chunk(id=f"Lain{i}.md#0", path=f"Lain{i}.md", title=f"Catatan Lain {i}", text="isi") for i in range(20)]
    chunks.append(Chunk(id="Ihsan.md#0", path="Ihsan.md", title="Tafsir Ibnu Katsir tentang Ihsan", text="ihsan penjelasan"))
    vectors = np.array([[0.9, 0.0]] * 20 + [[0.05, 0.0]], dtype=np.float32)
    store = VectorIndex(chunks=chunks, vectors=vectors)

    results = retrieve("Apa itu ihsan menurut Ibnu Katsir?", Embedder(), store, k=3)

    assert any(r.chunk.path == "Ihsan.md" for r in results)
