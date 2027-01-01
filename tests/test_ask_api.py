"""Offline SSE API tests with fake retrieval and provider interfaces."""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from docspilot.api import app as app_module
from docspilot.generation.providers import HttpGenerator, ProviderChunk
from docspilot.ingest.models import Chunk
from docspilot.retrieval.models import RetrievalResult, ScoredChunk


class FakeGenerator:
    """Provider fake that yields configured response fragments without network access."""

    provider = "gemini"
    model = "fixture-model"

    def __init__(self, text: str, provider: str = "gemini", model: str = "fixture-model") -> None:
        self.text = text
        self.calls = 0
        self.provider = provider
        self.model = model
        self.thinking_config: dict[str, str | int] | None = None

    async def stream(self, request: object) -> AsyncIterator[ProviderChunk]:
        """Yield a response in two parts and usage metadata."""
        self.calls += 1
        midpoint = len(self.text) // 2
        yield ProviderChunk(self.text[:midpoint], 8, 0)
        yield ProviderChunk(self.text[midpoint:], 0, 5)


class FakeRetriever:
    """Retrieval fake that tracks whether a request reached the search service."""

    def __init__(self, empty: bool = False) -> None:
        self.calls = 0
        chunk = Chunk(
            "fastapi-1",
            "Depends injects dependencies.",
            "fastapi",
            "https://docs/fastapi/dependencies",
            ("Dependencies",),
            "v1",
            "MIT",
            "hash",
        )
        self.result = RetrievalResult(
            "question",
            "question",
            [] if empty else [ScoredChunk(chunk, 0.5, {"dense": 0.5})],
            {"retrieve": 0.01},
            {} if empty else {"fastapi": 1},
        )

    def search(self, query: str, **kwargs: object) -> RetrievalResult:
        """Return the deterministic fake retrieval result."""
        self.calls += 1
        return self.result


class FakeClient:
    """Minimal Qdrant resource fake for lifespan startup and shutdown."""

    def close(self) -> None:
        """Accept the lifespan cleanup call."""


class FailingGenerator(FakeGenerator):
    """Generator fake that fails after it has started streaming."""

    async def stream(self, request: object) -> AsyncIterator[ProviderChunk]:
        """Yield one text fragment and then fail to simulate a mid-stream outage."""
        self.calls += 1
        yield ProviderChunk("A documented fact [1]. ", 4, 3)
        raise RuntimeError("private provider failure")


class FailBeforeOutputGenerator(FakeGenerator):
    """Generator fake that fails before producing any text, allowing configured fallback."""

    async def stream(self, request: object) -> AsyncIterator[ProviderChunk]:
        """Fail before output, like a provider rejection before streaming starts."""
        self.calls += 1
        yield ProviderChunk("")
        raise RuntimeError("private provider failure")


def configure_app(
    monkeypatch: object,
    tmp_path: Path,
    settings: SimpleNamespace,
    retriever: FakeRetriever,
) -> None:
    """Replace external resources with local fakes for one TestClient lifetime."""
    monkeypatch.setattr(app_module, "get_settings", lambda: settings)
    monkeypatch.setattr(app_module, "create_qdrant_client", lambda *_: FakeClient())
    monkeypatch.setattr(
        app_module, "MultiSourceRetrievalService", lambda *args, **kwargs: retriever
    )
    settings.generation_cache_path = str(tmp_path / "cache.sqlite3")


def test_api_uses_unified_default_fusion_strategy_for_long_lived_service(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}
    settings = base_settings()
    configure_app(monkeypatch, tmp_path, settings, FakeRetriever())

    def build_service(*_args: object, **kwargs: object) -> FakeRetriever:
        captured.update(kwargs)
        return FakeRetriever()

    monkeypatch.setattr(app_module, "MultiSourceRetrievalService", build_service)
    with TestClient(app_module.app):
        pass

    assert captured["fusion_strategy"] == "unified_global_rrf"


def test_api_keeps_hierarchical_fusion_strategy_selectable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}
    settings = base_settings(retrieval_fusion_strategy="hierarchical_rrf")
    configure_app(monkeypatch, tmp_path, settings, FakeRetriever())

    def build_service(*_args: object, **kwargs: object) -> FakeRetriever:
        captured.update(kwargs)
        return FakeRetriever()

    monkeypatch.setattr(app_module, "MultiSourceRetrievalService", build_service)
    with TestClient(app_module.app):
        pass

    assert captured["fusion_strategy"] == "hierarchical_rrf"


def base_settings(**overrides: object) -> SimpleNamespace:
    """Build only settings accessed by app startup and ask endpoint."""
    defaults: dict[str, object] = {
        "log_level": "ERROR",
        "qdrant_url": None,
        "embedding_model": "fixture",
        "reranker_model": "fixture",
        "retrieval_fusion_strategy": "unified_global_rrf",
        "retrieval_strategy": "heading",
        "retrieval_dense_enabled": True,
        "retrieval_bm25_enabled": True,
        "retrieval_hybrid_enabled": True,
        "retrieval_rerank_enabled": False,
        "retrieval_query_rewrite_enabled": False,
        "retrieval_candidate_k": 5,
        "retrieval_top_k": 5,
        "generation_cache_path": ".data/cache.sqlite3",
        "generation_provider": "gemini",
        "generation_groq_fallback_enabled": False,
        "generation_gemini_api_key": None,
        "generation_groq_api_key": None,
        "generation_gemini_model": "fixture-model",
        "generation_gemini_endpoint": "https://example.invalid",
        "generation_gemini_thinking_level": "minimal",
        "generation_gemini_thinking_budget": None,
        "generation_gemini_rpm": 5,
        "generation_groq_model": "groq-fixture",
        "generation_groq_endpoint": "https://example.invalid",
        "generation_groq_rpm": 5,
        "generation_gemini_input_usd_per_million": 0.75,
        "generation_gemini_output_usd_per_million": 3.75,
        "generation_groq_input_usd_per_million": 0.075,
        "generation_groq_output_usd_per_million": 0.30,
        "generation_timeout_seconds": 1,
        "generation_max_retries": 0,
        "generation_temperature": 0.0,
        "generation_max_output_tokens": 100,
        "generation_context_token_budget": 1000,
        "generation_max_query_chars": 100,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def decode_events(body: str) -> list[tuple[str, dict[str, object]]]:
    """Parse the simple event/data SSE representation used by the endpoint."""
    events: list[tuple[str, dict[str, object]]] = []
    for block in body.strip().split("\n\n"):
        lines = block.splitlines()
        events.append(
            (lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: ")))
        )
    return events


def test_missing_selected_generator_key_returns_503_before_retrieval(
    monkeypatch: object, tmp_path: Path
) -> None:
    """Only the selected provider's missing credential blocks the request, pre-retrieval."""
    retriever = FakeRetriever()
    settings = base_settings(generation_groq_api_key=SecretStr("fallback-only"))
    configure_app(monkeypatch, tmp_path, settings, retriever)
    with TestClient(app_module.app) as client:
        response = client.post("/v1/ask", json={"query": "How does Depends work?"})

    assert response.status_code == 503
    assert response.json()["detail"] == "Missing credentials for selected generator gemini"
    assert retriever.calls == 0


def test_stream_event_order_and_trusted_final_citations(
    monkeypatch: object, tmp_path: Path
) -> None:
    """SSE starts with sources, filters bad references, and ends with authoritative metadata."""
    retriever = FakeRetriever()
    settings = base_settings(generation_gemini_api_key=SecretStr("test-only"))
    configure_app(monkeypatch, tmp_path, settings, retriever)
    generator = FakeGenerator("Depends injects dependencies [1][99].")
    monkeypatch.setattr(app_module, "HttpGenerator", lambda **kwargs: generator)
    with TestClient(app_module.app) as client:
        response = client.post("/v1/ask", json={"query": "How does Depends work?"})

    events = decode_events(response.text)
    names = [name for name, _ in events]
    assert response.status_code == 200
    assert names[0] == "sources"
    assert names[-3:] == ["final", "usage", "done"]
    assert all(name == "token" for name in names[1:-3])
    final = events[-3][1]
    assert "[99]" not in str(final["answer"])
    citation = final["citations"][0]
    assert citation["source"] == "fastapi"
    assert citation["url"] == "https://docs/fastapi/dependencies"
    assert citation["heading_path"] == ["Dependencies"]
    assert citation["version"] == "v1" and citation["license"] == "MIT"
    assert "ttft_ms" in events[-2][1]
    assert events[-2][1]["notional_cost_usd"] > 0


def test_empty_retrieval_refuses_without_provider_call(monkeypatch: object, tmp_path: Path) -> None:
    """An empty retrieval uses the deterministic fixed refusal before generation."""
    retriever = FakeRetriever(empty=True)
    settings = base_settings(generation_gemini_api_key=SecretStr("test-only"))
    configure_app(monkeypatch, tmp_path, settings, retriever)
    generator = FakeGenerator("unused [1]")
    monkeypatch.setattr(app_module, "HttpGenerator", lambda **kwargs: generator)
    with TestClient(app_module.app) as client:
        response = client.post("/v1/ask", json={"query": "question"})

    events = decode_events(response.text)
    assert [name for name, _ in events] == ["sources", "refusal", "usage", "done"]
    assert events[1][1]["message"] == "I couldn't find this in the docs."
    assert generator.calls == 0


@pytest.mark.parametrize(
    "answer", ["Unsupported statement [99].", "[[DOCSPILOT_INSUFFICIENT_CONTEXT]]"]
)
def test_uncited_or_sentinel_answer_uses_refusal_sequence_without_tokens(
    monkeypatch: object, tmp_path: Path, answer: str
) -> None:
    """No-valid-citation and sentinel responses cannot leak partial answer tokens."""
    retriever = FakeRetriever()
    settings = base_settings(generation_gemini_api_key=SecretStr("test-only"))
    configure_app(monkeypatch, tmp_path, settings, retriever)
    generator = FakeGenerator(answer)
    monkeypatch.setattr(app_module, "HttpGenerator", lambda **kwargs: generator)
    with TestClient(app_module.app) as client:
        responses = [client.post("/v1/ask", json={"query": "question"}) for _ in range(2)]

    for response in responses:
        events = decode_events(response.text)
        assert [name for name, _ in events] == ["sources", "refusal", "usage", "done"]
        assert events[1][1]["message"] == "I couldn't find this in the docs."
        assert events[-2][1]["cache_hit"] is False
    assert generator.calls == 2


def test_whitespace_query_is_rejected_by_request_schema() -> None:
    """Whitespace-only questions are invalid before retrieval or credential checks."""
    response = TestClient(app_module.app).post("/v1/ask", json={"query": "  "})
    assert response.status_code == 422


def test_query_length_is_configurable_and_validated(monkeypatch: object, tmp_path: Path) -> None:
    """The configured query character limit is enforced before retrieval."""
    retriever = FakeRetriever()
    settings = base_settings(
        generation_gemini_api_key=SecretStr("test-only"), generation_max_query_chars=3
    )
    configure_app(monkeypatch, tmp_path, settings, retriever)
    with TestClient(app_module.app) as client:
        response = client.post("/v1/ask", json={"query": "long query"})

    assert response.status_code == 422
    assert retriever.calls == 0


def test_cache_hit_replays_validation_and_makes_no_second_provider_call(
    monkeypatch: object, tmp_path: Path
) -> None:
    """A second identical ask replays a cached response through SSE validation."""
    retriever = FakeRetriever()
    settings = base_settings(generation_gemini_api_key=SecretStr("test-only"))
    configure_app(monkeypatch, tmp_path, settings, retriever)
    generator = FakeGenerator("Depends injects dependencies [1].")
    monkeypatch.setattr(app_module, "HttpGenerator", lambda **kwargs: generator)
    with TestClient(app_module.app) as client:
        first = client.post("/v1/ask", json={"query": "How does Depends work?"})
        second = client.post("/v1/ask", json={"query": "How does Depends work?"})

    assert first.status_code == second.status_code == 200
    assert generator.calls == 1
    assert [name for name, _ in decode_events(second.text)][0] == "sources"
    assert [name for name, _ in decode_events(second.text)][-3:] == ["final", "usage", "done"]
    assert decode_events(second.text)[-2][1]["cache_hit"] is True


def test_midstream_failure_is_terminal_and_has_no_done_event(
    monkeypatch: object, tmp_path: Path
) -> None:
    """A provider failure after token streaming yields error and never a done event."""
    retriever = FakeRetriever()
    settings = base_settings(generation_gemini_api_key=SecretStr("test-only"))
    configure_app(monkeypatch, tmp_path, settings, retriever)
    monkeypatch.setattr(
        app_module,
        "HttpGenerator",
        lambda **kwargs: FailingGenerator("unused"),
    )
    with TestClient(app_module.app) as client:
        response = client.post("/v1/ask", json={"query": "question"})

    names = [name for name, _ in decode_events(response.text)]
    assert names[0] == "sources"
    assert "token" in names
    assert names[-1] == "error"
    assert "done" not in names


def test_explicitly_enabled_fallback_is_used_before_any_primary_output(
    monkeypatch: object, tmp_path: Path
) -> None:
    """Opt-in Groq fallback runs only after a primary failure before streamed output."""
    retriever = FakeRetriever()
    settings = base_settings(
        generation_gemini_api_key=SecretStr("selected-key"),
        generation_groq_api_key=SecretStr("fallback-key"),
        generation_groq_fallback_enabled=True,
    )
    configure_app(monkeypatch, tmp_path, settings, retriever)
    primary = FailBeforeOutputGenerator("unused", "gemini", "primary")
    fallback = FakeGenerator("A documented fact [1].", "groq", "fallback")
    monkeypatch.setattr(
        app_module,
        "HttpGenerator",
        lambda **kwargs: primary if kwargs["provider"] == "gemini" else fallback,
    )
    with TestClient(app_module.app) as client:
        response = client.post("/v1/ask", json={"query": "question"})
        cached = client.post("/v1/ask", json={"query": "question"})

    events = decode_events(response.text)
    cached_events = decode_events(cached.text)
    assert events[-3][0] == "final"
    assert events[-2][1]["provider"] == "groq"
    assert cached_events[-2][1]["provider"] == "groq"
    assert cached_events[-2][1]["cache_hit"] is True
    assert primary.calls == fallback.calls == 1


def test_gemini_max_tokens_is_an_error_event_not_grounding_refusal(
    monkeypatch: object, tmp_path: Path
) -> None:
    """The ask route surfaces adapter truncation as terminal error SSE, not refusal."""
    retriever = FakeRetriever()
    settings = base_settings(generation_gemini_api_key=SecretStr("fixture-key"))
    configure_app(monkeypatch, tmp_path, settings, retriever)
    event = {
        "candidates": [{"finishReason": "MAX_TOKENS"}],
        "usageMetadata": {
            "promptTokenCount": 1409,
            "candidatesTokenCount": 19,
            "thoughtsTokenCount": 493,
            "totalTokenCount": 1921,
        },
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\n", request=request)

    generator = HttpGenerator(
        provider="gemini",
        model="gemini-3.6-flash",
        endpoint="https://gemini.invalid/v1beta",
        api_key="fixture-key",
        rpm=100,
        timeout=1,
        max_retries=0,
        transport=httpx.MockTransport(handler),
    )
    monkeypatch.setattr(app_module, "HttpGenerator", lambda **kwargs: generator)
    with TestClient(app_module.app) as client:
        response = client.post("/v1/ask", json={"query": "question"})

    events = decode_events(response.text)
    assert [name for name, _ in events] == ["sources", "error"]
    assert "refusal" not in [name for name, _ in events]
