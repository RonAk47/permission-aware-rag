"""Shared fixtures. Tests never read the developer's real .env or call a real LLM."""

import pytest

_ENV_VARS = (
    "LLM_PROVIDER", "LLM_MODEL", "JUDGE_MODEL", "LLM_TEMPERATURE", "LLM_TIMEOUT_S",
    "LLM_MAX_RETRIES", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "TOP_K", "RRF_K",
    "MIN_SIM", "MIN_BM25", "USE_RERANKER", "MAX_QUESTION_CHARS", "CHROMA_DIR", "TRACES_PATH",
)


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """Empty app environment + a path to a (non-existent) .env, so settings come only from the test."""
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return tmp_path / ".env"
