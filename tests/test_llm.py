from unittest.mock import Mock

import openai

from rag.config import Settings
from rag.llm import GroqClient, OpenRouterClient, build_llm


def test_groq_client_uses_groq_endpoint_and_key(monkeypatch):
    captured = {}
    client = Mock()

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return client

    monkeypatch.setattr(openai, "OpenAI", fake_openai)
    settings = Settings(
        llm_provider="groq",
        llm_model="test-model",
        groq_api_key="test-key",
    )

    result = build_llm(settings)

    assert isinstance(result, GroqClient)
    assert captured["api_key"] == "test-key"
    assert captured["base_url"] == "https://api.groq.com/openai/v1"


def test_openrouter_client_still_uses_openrouter_endpoint(monkeypatch):
    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return Mock()

    monkeypatch.setattr(openai, "OpenAI", fake_openai)
    settings = Settings(
        llm_provider="openrouter",
        llm_model="test-model",
        openrouter_api_key="test-key",
    )

    result = build_llm(settings)

    assert isinstance(result, OpenRouterClient)
    assert captured["base_url"] == "https://openrouter.ai/api/v1"
