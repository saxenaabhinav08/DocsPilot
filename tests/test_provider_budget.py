"""Offline tests for shared outbound provider-attempt budgets."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from docspilot.generation.providers import (
    GenerationCache,
    GenerationRequest,
    HttpGenerator,
    ProviderAttemptBudget,
    ProviderBudgetExhausted,
    ProviderChunk,
)
from docspilot.generation.service import answer_events
from docspilot.ingest.models import Chunk
from docspilot.retrieval.models import RetrievalResult, ScoredChunk


def _request() -> GenerationRequest:
    return GenerationRequest("q", "system", "fixture", 0.0, 20)


def _generator(
    transport: httpx.AsyncBaseTransport,
    budget: ProviderAttemptBudget,
    *,
    retries: int = 0,
) -> HttpGenerator:
    return HttpGenerator(
        provider="groq",
        model="fixture-model",
        endpoint="https://provider.invalid/v1",
        api_key="fixture-secret-never-logged",
        rpm=10000,
        timeout=1,
        max_retries=retries,
        transport=transport,
        attempt_budget=budget,
    )


def test_budget_one_dispatches_once_and_blocks_next_request() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        payload = {"choices": [{"delta": {"content": "ok"}}]}
        return httpx.Response(
            200, text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n", request=request
        )

    async def run() -> None:
        budget = ProviderAttemptBudget(1)
        generator = _generator(httpx.MockTransport(handler), budget)
        assert [chunk.text async for chunk in generator.stream(_request())] == ["ok"]
        with pytest.raises(ProviderBudgetExhausted):
            _ = [chunk async for chunk in generator.stream(_request())]
        assert budget.snapshot()["consumed_attempts"] == 1
        assert budget.snapshot()["dispatched_attempts"] == 1
        assert budget.snapshot()["budget_blocked_attempts"] == 1

    asyncio.run(run())
    assert calls == 1


def test_zero_budget_never_dispatches() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, request=request)

    async def run() -> None:
        with pytest.raises(ProviderBudgetExhausted):
            _ = [
                chunk
                async for chunk in _generator(
                    httpx.MockTransport(handler), ProviderAttemptBudget(0)
                ).stream(_request())
            ]

    asyncio.run(run())
    assert calls == 0


def test_failed_attempt_consumes_budget_and_retry_uses_second_unit() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        status = 503 if calls == 1 else 200
        return httpx.Response(status, text="data: [DONE]\n\n", request=request)

    async def run() -> None:
        budget = ProviderAttemptBudget(2)
        chunks = [
            chunk
            async for chunk in _generator(httpx.MockTransport(handler), budget, retries=1).stream(
                _request()
            )
        ]
        assert chunks == []
        snapshot = budget.snapshot()
        assert snapshot["consumed_attempts"] == 2
        assert snapshot["dispatched_attempts"] == 2
        assert snapshot["successful_responses"] == 1
        assert snapshot["failed_responses"] == 1

    asyncio.run(run())
    assert calls == 2


def test_budget_exhaustion_prevents_retry_dispatch() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, request=request)

    async def run() -> None:
        budget = ProviderAttemptBudget(1)
        with pytest.raises(ProviderBudgetExhausted):
            _ = [
                chunk
                async for chunk in _generator(
                    httpx.MockTransport(handler), budget, retries=2
                ).stream(_request())
            ]

    asyncio.run(run())
    assert calls == 1


def test_concurrent_reservations_never_overspend() -> None:
    async def run() -> None:
        budget = ProviderAttemptBudget(4)
        results = await asyncio.gather(
            *(budget.reserve("gemini", "fixture", "initial") for _ in range(20)),
            return_exceptions=True,
        )
        assert sum(isinstance(value, int) for value in results) == 4
        assert sum(isinstance(value, ProviderBudgetExhausted) for value in results) == 16
        assert budget.snapshot()["consumed_attempts"] == 4

    asyncio.run(run())


def test_accounting_contains_no_credentials() -> None:
    snapshot = ProviderAttemptBudget(2).snapshot()
    assert "fixture-secret" not in json.dumps(snapshot)


def test_budget_exhaustion_is_not_refusal_and_does_not_try_fallback(
    tmp_path: Path,
) -> None:
    class Exhausted:
        provider = "fixture"
        model = "fixture-model"
        thinking_config: dict[str, str | int] | None = None
        attempt_budget = ProviderAttemptBudget(0)

        async def stream(self, request: GenerationRequest) -> AsyncIterator[ProviderChunk]:
            del request
            raise ProviderBudgetExhausted("exhausted")
            yield ProviderChunk("")

    class Fallback:
        provider = "fallback"
        model = "fixture-model"
        thinking_config: dict[str, str | int] | None = None

        async def stream(self, request: GenerationRequest) -> AsyncIterator[ProviderChunk]:
            del request
            raise AssertionError("fallback must not run after budget exhaustion")
            yield ProviderChunk("")

    chunk = Chunk(
        id="fixture",
        text="Relevant documented evidence.",
        source="fastapi",
        url="https://fixture.invalid/docs",
        heading_path=("Guide",),
        version="fixture",
        license="CC0",
        content_hash="0" * 64,
    )
    retrieval = RetrievalResult(
        query="question",
        rewritten_query="question",
        chunks=[ScoredChunk(chunk, 1.0)],
        timings={"retrieve": 0.001},
        source_counts={"fastapi": 1},
    )

    async def run() -> list[str]:
        return [
            event
            async for event in answer_events(
                "question",
                retrieval,
                generator=Exhausted(),
                fallback_generators=[Fallback()],
                cache=GenerationCache(tmp_path / "cache.sqlite3"),
                temperature=0,
                max_output_tokens=32,
                context_token_budget=100,
            )
        ]

    events = asyncio.run(run())
    assert any("event: budget_exhausted" in event for event in events)
    assert not any("event: refusal" in event for event in events)
    assert not any("event: done" in event for event in events)
