"""Offline tests for generation provider configuration and local cache."""

from pathlib import Path

import pytest

from docspilot.generation.providers import GenerationCache, GenerationRequest, HttpGenerator


def request(prompt: str = "private prompt") -> GenerationRequest:
    """Build a deterministic request for cache tests."""
    return GenerationRequest(prompt, "system", "model", 0.0, 100)


def test_cache_uses_hashed_key_and_replays_usage(tmp_path: Path) -> None:
    """SQLite persists outputs and usage keyed by a one-way digest."""
    cache = GenerationCache(tmp_path / "cache.sqlite3")
    key = cache.key("gemini", request())
    cache.put(key, "answer", {"prompt_tokens": 12, "completion_tokens": 3})

    assert "private prompt" not in key
    assert cache.get(key) == ("answer", {"prompt_tokens": 12, "completion_tokens": 3})


def test_cache_key_includes_provider_model_params_and_prompt() -> None:
    """Different providers and generation inputs cannot collide in the cache."""
    base = GenerationCache.key("gemini", request())
    assert GenerationCache.key("groq", request()) != base
    assert GenerationCache.key("gemini", request("different")) != base
    assert (
        GenerationCache.key(
            "gemini", GenerationRequest("private prompt", "system", "other", 0, 100)
        )
        != base
    )


def test_http_generator_rejects_missing_selected_provider_key() -> None:
    """A provider cannot be initialized without its selected credential."""
    with pytest.raises(ValueError, match="Missing credentials for selected generator gemini"):
        HttpGenerator(
            provider="gemini",
            model="model",
            endpoint="https://example.invalid",
            api_key="",
            rpm=5,
            timeout=1,
            max_retries=0,
        )
