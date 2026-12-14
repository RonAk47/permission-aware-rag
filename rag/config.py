"""App settings, read once from the environment and .env.

API keys only come from env / .env / CI secrets and are hidden from repr.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LLM_PROVIDERS = ("openrouter", "gemini", "groq", "fake")


class ConfigError(ValueError):
    """A setting is missing or invalid. The message never includes a secret value."""


def _get_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ConfigError(f"{name} must be between {minimum} and {maximum}")
    return value


def _get_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number") from exc
    if not minimum <= value <= maximum:
        raise ConfigError(f"{name} must be between {minimum} and {maximum}")
    return value


def _get_path(name: str, default: str) -> Path:
    """Relative paths are resolved against the project root, not the current directory."""
    path = Path(os.getenv(name, "").strip() or default)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    # --- LLM ---
    llm_provider: str = "openrouter"
    llm_model: str = ""
    judge_model: str = ""
    llm_temperature: float = 0.0
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 3
    # Without a cap OpenRouter reserves the model's full output limit and can 402 on low credit.
    llm_max_tokens: int = 1024
    openrouter_api_key: str = field(default="", repr=False)
    gemini_api_key: str = field(default="", repr=False)
    groq_api_key: str = field(default="", repr=False)

    # --- Retrieval ---
    top_k: int = 5
    rrf_k: int = 60
    # Relevance gate (tuned in Phase 7): answerable >= 0.403, unanswerable <= 0.378.
    min_sim: float = 0.40       # top chunk similarity below this -> refuse without the LLM...
    # ...or a strong BM25 hit on its own (unanswerable tops out at 9.9).
    min_bm25: float = 12.0
    use_reranker: bool = False

    # --- Models ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- Input limits ---
    max_question_chars: int = 1000

    # --- Paths ---
    docs_dir: Path = PROJECT_ROOT / "data" / "docs"
    access_rules_path: Path = PROJECT_ROOT / "data" / "access_rules.yaml"
    chroma_dir: Path = PROJECT_ROOT / "chroma_db"
    bm25_path: Path = PROJECT_ROOT / "chroma_db" / "bm25_index.json"  # JSON, not pickle: loading never runs code
    traces_path: Path = PROJECT_ROOT / "traces" / "traces.jsonl"
    collection_name: str = "company_docs"

    def __post_init__(self) -> None:
        if self.llm_provider not in LLM_PROVIDERS:
            raise ConfigError(f"LLM_PROVIDER must be one of {', '.join(LLM_PROVIDERS)}")

    @property
    def api_key(self) -> str:
        """Key for the selected provider ('' for the fake LLM)."""
        return {
            "openrouter": self.openrouter_api_key,
            "gemini": self.gemini_api_key,
            "groq": self.groq_api_key,
        }.get(self.llm_provider, "")

    def require_llm(self) -> None:
        """Call before using a real LLM. Fails fast with a message that never shows a key."""
        if self.llm_provider == "fake":
            return
        if not self.llm_model:
            raise ConfigError("LLM_MODEL is not set")
        if not self.api_key:
            key_name = {
                "openrouter": "OPENROUTER_API_KEY",
                "gemini": "GEMINI_API_KEY",
                "groq": "GROQ_API_KEY",
            }[self.llm_provider]
            raise ConfigError(f"{key_name} is not set (put it in .env or the environment)")


def load_settings(env_file: Path | None = None) -> Settings:
    """Build `Settings` from the environment. Values already in the environment win over `.env`."""
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    chroma_dir = _get_path("CHROMA_DIR", "chroma_db")
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "openrouter").strip().lower() or "openrouter",
        llm_model=os.getenv("LLM_MODEL", "").strip(),
        judge_model=os.getenv("JUDGE_MODEL", "").strip() or os.getenv("LLM_MODEL", "").strip(),
        llm_temperature=_get_float("LLM_TEMPERATURE", 0.0, 0.0, 2.0),
        llm_timeout_s=_get_float("LLM_TIMEOUT_S", 30.0, 1.0, 300.0),
        llm_max_retries=_get_int("LLM_MAX_RETRIES", 3, 0, 10),
        llm_max_tokens=_get_int("LLM_MAX_TOKENS", 1024, 64, 8192),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        top_k=_get_int("TOP_K", 5, 1, 50),
        rrf_k=_get_int("RRF_K", 60, 1, 1000),
        min_sim=_get_float("MIN_SIM", 0.40, -1.0, 1.0),
        min_bm25=_get_float("MIN_BM25", 12.0, 0.0, 1000.0),
        use_reranker=os.getenv("USE_RERANKER", "").strip().lower() in {"1", "true", "yes"},
        max_question_chars=_get_int("MAX_QUESTION_CHARS", 1000, 10, 10000),
        chroma_dir=chroma_dir,
        bm25_path=chroma_dir / "bm25_index.json",
        traces_path=_get_path("TRACES_PATH", "traces/traces.jsonl"),
    )
