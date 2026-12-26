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
