"""Offline regression tests for Gemini MAX_TOKENS stream handling."""

import asyncio
import json
import sqlite3
from pathlib import Path

import httpx
import pytest

from docspilot.generation.providers import (
    GenerationCache,
    GenerationRequest,
    GenerationTruncationError,
    HttpGenerator,
    ProviderChunk,
)
from docspilot.generation.service import answer_events
from docspilot.ingest.models import Chunk
from docspilot.retrieval.models import RetrievalResult, ScoredChunk

# Synthetic shape from the reported MAX_TOKENS event. `thoughtsTokenCount` is set to the
# hypothesized remainder for parser coverage; this is not a captured live Gemini response.
TRUNCATED_EMPTY_EVENT = {
    "candidates": [{"finishReason": "MAX_TOKENS"}],
    "usageMetadata": {
        "promptTokenCount": 1409,
        "candidatesTokenCount": 19,
        "thoughtsTokenCount": 493,
        "totalTokenCount": 1921,
    },
}


def sse(*events: dict[str, object]) -> str:
    """Encode fixture objects as Gemini SSE records."""
    return "\n\n".join(f"data: {json.dumps(event)}" for event in events) + "\n\n"


def generator_for(
    body: str, request_counter: list[int], *, thinking: dict[str, str | int] | None = None
) -> HttpGenerator:
    """Return an adapter using a fake HTTP transport that serves the supplied SSE body."""

    async def handler(request: httpx.Request) -> httpx.Response:
        request_counter.append(1)
        return httpx.Response(200, text=body, request=request)

    options: dict[str, object] = {}
    if thinking is not None:
        options["thinking_config"] = thinking
    return HttpGenerator(
        provider="gemini",
        model="gemini-3.6-flash",
        endpoint="https://gemini.invalid/v1beta",
        api_key="fixture-key",
        rpm=100,
        timeout=1,
        max_retries=0,
        transport=httpx.MockTransport(handler),
        **options,
    )


def collect(generator: HttpGenerator) -> list[ProviderChunk]:
    """Consume an adapter stream in an event loop for synchronous tests."""

    async def consume() -> list[ProviderChunk]:
        request = GenerationRequest(
            "q",
            "s",
            generator.model,
            0,
            512,
            thinking_config=generator.thinking_config,
        )
        return [chunk async for chunk in generator.stream(request)]

    return asyncio.run(consume())


def retrieval_fixture() -> RetrievalResult:
    """Build one citation-capable result for cache and API-event tests."""
    chunk = Chunk(
        "fastapi-id",
        "FastAPI provides an API.",
        "fastapi",
        "https://docs/fastapi",
        ("Intro",),
        "v1",
        "MIT",
        "hash",
    )
    return RetrievalResult("q", "q", [ScoredChunk(chunk, 1.0)], {"retrieve": 0.001})


def test_max_tokens_without_content_raises_distinct_truncation_error() -> None:
    """An empty MAX_TOKENS completion is an adapter error, never a normal empty answer."""
    calls: list[int] = []
    generator = generator_for(sse(TRUNCATED_EMPTY_EVENT), calls)

    with pytest.raises(GenerationTruncationError, match="MAX_TOKENS") as raised:
        collect(generator)

    assert type(raised.value).__name__ == "GenerationTruncationError"


def test_partial_max_tokens_completion_is_not_cached_and_retry_calls_provider(
    tmp_path: Path,
) -> None:
    """A partial truncated completion emits an error and is retried instead of cached."""
    partial = {
        "candidates": [{"content": {"parts": [{"text": "FastAPI provides an API [1]."}]}}],
        "usageMetadata": {"promptTokenCount": 1409, "candidatesTokenCount": 19},
    }
    final = TRUNCATED_EMPTY_EVENT
    body = sse(partial, final)
    calls: list[int] = []
    cache = GenerationCache(tmp_path / "responses.sqlite3")
    events_seen: list[list[str]] = []

    def row_count() -> int:
        with sqlite3.connect(cache.path) as connection:
            return int(connection.execute("SELECT count(*) FROM generations").fetchone()[0])

    async def run_once() -> list[str]:
        generator = generator_for(body, calls)
        names: list[str] = []
        async for event in answer_events(
            "question",
            retrieval_fixture(),
            generator=generator,
            cache=cache,
            temperature=0.0,
            max_output_tokens=512,
            context_token_budget=1000,
        ):
            names.append(event.splitlines()[0].removeprefix("event: "))
        return names

    events_seen.append(asyncio.run(run_once()))
    assert row_count() == 0
    events_seen.append(asyncio.run(run_once()))

    assert events_seen[0][-1] == "error"
    assert events_seen[1][-1] == "error"
    assert len(calls) == 2
    assert row_count() == 0


def test_normal_multichunk_stream_concatenates_visible_parts_and_ignores_thoughts() -> None:
    """Visible text from ordinary parts concatenates across SSE chunks."""
    first = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "FastAPI "},
                        {"text": "provides APIs"},
                    ]
                }
            }
        ]
    }
    last = {
        "candidates": [
            {
                "content": {"parts": [{"text": " [1]."}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 5},
    }
    chunks = collect(generator_for(sse(first, last), []))
    visible = "".join(chunk.text for chunk in chunks)

    assert visible == "FastAPI provides APIs [1]."


def test_thought_parts_are_never_included_in_answer_text() -> None:
    """Gemini thought parts are ignored while visible parts are retained."""
    event = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "visible"},
                        {"text": "private reasoning", "thought": True},
                    ]
                },
                "finishReason": "STOP",
            }
        ]
    }
    chunks = collect(generator_for(sse(event), []))
    visible = "".join(chunk.text for chunk in chunks)

    assert visible == "visible"
    assert "private reasoning" not in visible


def test_thinking_setting_is_in_payload_and_changes_cache_key() -> None:
    """The configured thinking level is sent and included in the provider cache identity."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200, text=sse({"candidates": [{"finishReason": "STOP"}]}), request=request
        )

    level = {"thinkingLevel": "minimal"}
    collect(
        HttpGenerator(
            provider="gemini",
            model="gemini-3.6-flash",
            endpoint="https://gemini.invalid/v1beta",
            api_key="fixture-key",
            rpm=100,
            timeout=1,
            max_retries=0,
            transport=httpx.MockTransport(handler),
            thinking_config=level,
        )
    )
    payload = json.loads(requests[0].content)
    assert payload["generationConfig"]["thinkingConfig"] == level
    minimal = GenerationRequest("q", "s", "gemini-3.6-flash", 0, 512, thinking_config=level)
    low = GenerationRequest(
        "q", "s", "gemini-3.6-flash", 0, 512, thinking_config={"thinkingLevel": "low"}
    )
    assert GenerationCache.key("gemini", minimal) != GenerationCache.key("gemini", low)
