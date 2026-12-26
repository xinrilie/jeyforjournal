"""Retrieve notes for a question and ask the LLM to answer from them."""

from __future__ import annotations

from dataclasses import dataclass

from jejak.embeddings import Embedder
from jejak.llm import LLM
from jejak.store import SearchResult, VectorIndex

PROMPT_TEMPLATE = """Kamu asisten ilmu Islam pribadi. Jawab pertanyaan HANYA berdasarkan catatan berikut.
Jika catatan tidak memuat jawabannya, katakan terus terang catatan tidak membahasnya.
Sebutkan judul catatan yang kamu pakai sebagai sumber.

Catatan relevan:
{context}

Pertanyaan: {question}

Jawab dalam Bahasa Indonesia yang ringkas dan jelas."""


@dataclass(slots=True)
class Source:
    path: str
    title: str


@dataclass(slots=True)
class ChatAnswer:
    answer: str
    sources: list[Source]


def build_prompt(question: str, results: list[SearchResult]) -> str:
    context = "\n\n".join(f"[{r.chunk.title}] ({r.chunk.path})\n{r.chunk.text}" for r in results)
    return PROMPT_TEMPLATE.format(context=context or "(tidak ada catatan relevan)", question=question)


def answer_question(
    question: str,
    embedder: Embedder,
    store: VectorIndex,
    llm: LLM,
    k: int = 5,
) -> ChatAnswer:
    query_vector = embedder.embed([question])[0]
    results = store.search(query_vector, k=k)
    prompt = build_prompt(question, results)
    answer = llm.generate(prompt)
    sources: list[Source] = []
    seen: set[str] = set()
    for result in results:
        if result.chunk.path not in seen:
            seen.add(result.chunk.path)
            sources.append(Source(path=result.chunk.path, title=result.chunk.title))
    return ChatAnswer(answer=answer, sources=sources)
