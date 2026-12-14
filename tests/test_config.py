import pytest

from rag.config import ConfigError, load_settings


def test_defaults(clean_env):
    s = load_settings(clean_env)
    assert s.llm_provider == "openrouter"
    assert s.top_k == 5
    assert s.rrf_k == 60
    assert s.llm_temperature == 0.0
    assert s.chroma_dir.is_absolute()


def test_env_overrides(clean_env, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "Gemini")
    monkeypatch.setenv("TOP_K", "3")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    s = load_settings(clean_env)
    assert s.llm_provider == "gemini"
    assert s.top_k == 3
    assert s.judge_model == "some-model"  # falls back to LLM_MODEL


@pytest.mark.parametrize(
    "name,value",
    [("LLM_PROVIDER", "openai"), ("TOP_K", "0"), ("TOP_K", "five"), ("LLM_TEMPERATURE", "9")],
)
def test_invalid_values_rejected(clean_env, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError):
        load_settings(clean_env)


def test_api_key_never_in_repr_or_error(clean_env, monkeypatch):
    secret = "sk-test-should-not-appear"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    s = load_settings(clean_env)
    assert secret not in repr(s)
    assert s.api_key == secret
    with pytest.raises(ConfigError) as err:  # LLM_MODEL missing
        s.require_llm()
    assert secret not in str(err.value)


def test_require_llm_needs_key(clean_env, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "m")
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        load_settings(clean_env).require_llm()


def test_groq_provider_requires_and_hides_its_key(clean_env, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "groq-model")
    secret = "groq-test-secret"
    monkeypatch.setenv("GROQ_API_KEY", secret)

    settings = load_settings(clean_env)
    settings.require_llm()
    assert settings.api_key == secret
    assert secret not in repr(settings)

    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        load_settings(clean_env).require_llm()


def test_fake_provider_needs_nothing(clean_env, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    load_settings(clean_env).require_llm()


def test_dotenv_file_is_read_but_env_wins(clean_env, monkeypatch):
    clean_env.write_text("TOP_K=7\nRRF_K=30\n")
    monkeypatch.setenv("TOP_K", "4")
    s = load_settings(clean_env)
    assert s.top_k == 4
    assert s.rrf_k == 30
