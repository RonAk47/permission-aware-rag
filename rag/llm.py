"""LLM clients: OpenRouter (default), Gemini, Groq, and an offline FakeLLM.

Keys come from Settings and never show up in logs or errors.
Real clients retry with backoff on rate limits, 5xx and network errors.
"""

from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import ConfigError, Settings
from .models import REFUSAL

log = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
RETRYABLE_STATUS = (429, 500, 502, 503, 504)


class LLMError(RuntimeError):
    """The provider failed after all retries. The message never contains the API key."""


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    usage: dict[str, int] = field(default_factory=dict)  # prompt_tokens, completion_tokens


class LLMClient(Protocol):
    provider: str
    model: str

    def generate(self, system: str, user: str) -> LLMResponse: ...


def _backoff(attempt: int, base: float = 1.0, cap: float = 16.0) -> float:
    """Exponential backoff with full jitter (attempt starts at 0)."""
    return random.uniform(0, min(cap, base * (2**attempt)))


# --- OpenAI-compatible providers -----------------------------------------------


class OpenAICompatibleClient:
    provider: str
    base_url: str

    def __init__(self, settings: Settings, model: str | None = None, *, api_key: str) -> None:
        import openai  # imported lazily so tests never need the SDK configured

        self._openai = openai
        self.model = model or settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_retries = settings.llm_max_retries
        self.max_tokens = settings.llm_max_tokens
        # SDK retries off, so ours is the only retry loop.
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=settings.llm_timeout_s,
            max_retries=0,
        )

    def _retryable(self, exc: Exception) -> bool:
        o = self._openai
        if isinstance(exc, (o.RateLimitError, o.APITimeoutError, o.APIConnectionError)):
            return True
        return isinstance(exc, o.APIStatusError) and exc.status_code in RETRYABLE_STATUS

    def generate(self, system: str, user: str) -> LLMResponse:
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                )
                text = (resp.choices[0].message.content or "") if resp.choices else ""
                usage = {}
                if resp.usage is not None:
                    usage = {
                        "prompt_tokens": resp.usage.prompt_tokens or 0,
                        "completion_tokens": resp.usage.completion_tokens or 0,
                    }
                return LLMResponse(text.strip(), resp.model or self.model, self.provider, usage)
            except self._openai.APIError as exc:
                last = exc
                if not self._retryable(exc) or attempt == self.max_retries:
                    break
                delay = _backoff(attempt)
                log.warning("%s call failed (%s), retry %d in %.1fs",
                            self.provider, type(exc).__name__, attempt + 1, delay)
                time.sleep(delay)
        # Status code only (never the body), so the error is diagnosable without leaking content.
        status = getattr(last, "status_code", None)
        suffix = f" (HTTP {status})" if status is not None else ""
        raise LLMError(f"{self.provider} request failed: {type(last).__name__}{suffix}") from last


class OpenRouterClient(OpenAICompatibleClient):
    provider = "openrouter"
    base_url = OPENROUTER_BASE_URL

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        super().__init__(settings, model, api_key=settings.openrouter_api_key)


class GroqClient(OpenAICompatibleClient):
    provider = "groq"
    base_url = GROQ_BASE_URL

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        super().__init__(settings, model, api_key=settings.groq_api_key)


# --- Gemini --------------------------------------------------------------------


class GeminiClient:
    provider = "gemini"

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        from google import genai
        from google.genai import errors, types

        self._types = types
        self._errors = errors
        self.model = model or settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        # The SDK retries for us (exponential backoff on the listed status codes).
        self._client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=int(settings.llm_timeout_s * 1000),  # milliseconds
                retry_options=types.HttpRetryOptions(
                    attempts=settings.llm_max_retries + 1,
                    http_status_codes=list(RETRYABLE_STATUS),
                ),
            ),
        )

    def generate(self, system: str, user: str) -> LLMResponse:
        try:
            resp = self._client.models.generate_content(
                model=self.model,
                contents=user,
                config=self._types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                ),
            )
        except self._errors.APIError as exc:
            raise LLMError(f"gemini request failed: {type(exc).__name__}") from exc
        usage = {}
        meta = getattr(resp, "usage_metadata", None)
        if meta is not None:
            usage = {
                "prompt_tokens": meta.prompt_token_count or 0,
                "completion_tokens": meta.candidates_token_count or 0,
            }
        return LLMResponse((resp.text or "").strip(), self.model, self.provider, usage)


# --- Fake (offline, deterministic) ----------------------------------------------

_BLOCK_RE = re.compile(r'<source id="(\d+)"[^>]*>\n(.*?)\n</source>', re.S)
_QUESTION_RE = re.compile(r"<question>\n(.*?)\n</question>", re.S)
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by can do does for from how i in is it many much of on or "
    "our the to was we were what when where which who why with you your".split()
)


def parse_sources(prompt: str) -> dict[int, str]:
    """`{ref: text}` for each numbered context block in a user prompt."""
    return {int(n): body for n, body in _BLOCK_RE.findall(prompt)}


class FakeLLM:
    """Offline stand-in for a real model.

    Pass `responses` (returned in order, last one repeats) or `fn(system, user)`.
    With neither, it quotes the first sentence of the best-matching source, or refuses.
    """

    provider = "fake"

    def __init__(
        self,
        responses: Sequence[str] | None = None,
        fn: Callable[[str, str], str] | None = None,
        model: str = "fake-extractive",
    ) -> None:
        self._responses = list(responses or [])
        self._fn = fn
        self.model = model
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> LLMResponse:
        self.calls.append((system, user))
        if self._responses:
            text = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        elif self._fn is not None:
            text = self._fn(system, user)
        else:
            text = self._extractive(user)
        return LLMResponse(text, self.model, self.provider, {})

    @staticmethod
    def _extractive(user: str) -> str:
        sources = parse_sources(user)
        m = _QUESTION_RE.search(user)
        q_words = {w for w in _WORD_RE.findall((m.group(1) if m else "").lower())} - _STOP
        best, best_overlap = None, 0
        for ref, text in sources.items():
            overlap = len(q_words & set(_WORD_RE.findall(text.lower())))
            if overlap > best_overlap:
                best, best_overlap = ref, overlap
        if best is None:
            return REFUSAL
        body = sources[best].split("\n", 1)[-1]  # drop the "Heading:" line
        sentence = re.split(r"(?<=[.!?])\s", body.strip(), maxsplit=1)[0].strip()
        sentence = sentence.rstrip(".!?") or "See the cited source"
        return f"{sentence} [{best}]."


# --- Factory -------------------------------------------------------------------


def build_llm(settings: Settings, *, model: str | None = None) -> LLMClient:
    """Client for `settings.llm_provider`. Raises `ConfigError` if the model/key is missing."""
    settings.require_llm()
    provider = settings.llm_provider
    if provider == "fake":
        return FakeLLM()
    if provider == "openrouter":
        return OpenRouterClient(settings, model)
    if provider == "gemini":
        return GeminiClient(settings, model)
    if provider == "groq":
        return GroqClient(settings, model)
    raise ConfigError(f"unknown LLM provider: {provider!r}")


__all__: list[Any] = [
    "FakeLLM", "GeminiClient", "LLMClient", "LLMError", "LLMResponse",
    "GroqClient", "OpenRouterClient", "build_llm", "parse_sources",
]
