"""Offline tests for generation provider configuration and local cache."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from docspilot.generation import providers
from docspilot.generation.providers import (
    GenerationCache,
    GenerationRequest,
    HttpGenerator,
    ProviderChunk,
    RateLimiter,
)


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


def test_rate_limiter_waits_for_window_using_local_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """The process limiter spaces requests without sleeping in real time during tests."""
    clock = [100.0]
    waits: list[float] = []

    def monotonic() -> float:
        return clock[0]

    async def advance(seconds: float) -> None:
        waits.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(providers.time, "monotonic", monotonic)
    monkeypatch.setattr(providers.asyncio, "sleep", advance)

    async def run() -> None:
        limiter = RateLimiter(1)
        await limiter.acquire()
        await limiter.acquire()

    asyncio.run(run())
    assert waits == [60.0]


def test_gemini_adapter_retries_429_and_parses_sse_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini request and 429 retry use the mocked HTTP transport only."""
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, request=request)
        payload = {
            "candidates": [{"content": {"parts": [{"text": "hello"}]}}],
            "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 2},
        }
        return httpx.Response(
            200,
            text=f"data: {json.dumps(payload)}\n\n",
            request=request,
        )

    async def no_delay(seconds: float) -> None:
        del seconds

    monkeypatch.setattr(providers.asyncio, "sleep", no_delay)
    generator = HttpGenerator(
        provider="gemini",
        model="fixture-model",
        endpoint="https://gemini.invalid/v1beta",
        api_key="not-a-real-key",
        rpm=30,
        timeout=1,
        max_retries=1,
        transport=httpx.MockTransport(handler),
    )

    async def run() -> list[ProviderChunk]:
        return [chunk async for chunk in generator.stream(request())]

    chunks = asyncio.run(run())
    assert calls == 2
    assert chunks == [ProviderChunk("hello", 7, 2)]


def test_gemini_omits_temperature_when_provider_default_is_requested() -> None:
    """A nullable temperature lets dataset generation use Gemini's provider default."""
    payloads: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        response_text = 'data: {"candidates":[]}'
        return httpx.Response(200, text=response_text, request=request)

    generator = HttpGenerator(
        provider="gemini",
        model="fixture-model",
        endpoint="https://gemini.invalid/v1beta",
        api_key="not-a-real-key",
        rpm=30,
        timeout=1,
        max_retries=0,
        transport=httpx.MockTransport(handler),
    )

    async def run() -> None:
        async for _ in generator.stream(GenerationRequest("q", "s", "model", None, 100)):
            pass

    asyncio.run(run())
    assert "temperature" not in payloads[0]["generationConfig"]


def test_http_generator_retries_timeout_before_success_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transport timeouts use the configured retry loop without making real requests."""
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("fixture timeout", request=request)
        response_text = 'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, text=response_text, request=request)

    async def no_delay(seconds: float) -> None:
        del seconds

    monkeypatch.setattr(providers.asyncio, "sleep", no_delay)
    generator = HttpGenerator(
        provider="groq",
        model="fixture-model",
        endpoint="https://groq.invalid/openai/v1",
        api_key="not-a-real-key",
        rpm=30,
        timeout=1,
        max_retries=1,
        transport=httpx.MockTransport(handler),
    )

    async def run() -> list[ProviderChunk]:
        return [chunk async for chunk in generator.stream(request())]

    chunks = asyncio.run(run())
    assert calls == 2
    assert chunks == [ProviderChunk("ok", 0, 0)]
