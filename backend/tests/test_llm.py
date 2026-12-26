import pytest

from jejak.llm import GroqLLM


def test_groq_llm_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqLLM(api_key=None)
