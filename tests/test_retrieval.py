"""Offline integration tests for the configured retrieval pipeline."""

from collections.abc import Sequence
from pathlib import Path

from qdrant_client import QdrantClient

from docspilot.ingest.indexer import index_chunks
from docspilot.ingest.models import Chunk
from docspilot.retrieval.engine import RetrievalEngine


class FixtureEmbedder:
    """Tiny deterministic embedding adapter for a fixture corpus."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Represent fixture text with normalized keyword dimensions."""
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vector = [float(term in lowered) for term in ("dependency", "response", "validation")]
            norm = sum(value * value for value in vector) ** 0.5 or 1.0
            vectors.append([value / norm for value in vector])
        return vectors


class FixtureReranker:
    """Reranker that prioritizes the response-model fixture."""

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return predictable scores for verifying the rerank stage."""
        return [2.0 if "response model" in document.lower() else 1.0 for document in documents]


class FixtureRewriter:
    """Rewriter that records a known expanded query."""

    def rewrite(self, query: str) -> str:
        """Add the fixture term to the input query."""
        return f"{query} validation"


def fixture_chunks() -> list[Chunk]:
    """Return three tiny chunks with provenance to exercise retrieval end to end."""
    return [
        Chunk(
            "00000000-0000-0000-0000-000000000001",
            "FastAPI dependency injection uses Depends.",
            "fastapi",
            "https://docs/deps",
            ("Dependencies",),
            "1",
            "MIT",
            "a",
        ),
        Chunk(
            "00000000-0000-0000-0000-000000000002",
            "A response model validates and filters returned data.",
            "fastapi",
            "https://docs/response",
            ("Response Model",),
            "1",
            "MIT",
            "b",
        ),
        Chunk(
            "00000000-0000-0000-0000-000000000003",
            "Pydantic validation checks model fields.",
            "pydantic",
            "https://docs/validation",
            ("Validation",),
            "2",
            "MIT",
            "c",
        ),
    ]


def test_hybrid_search_returns_provenance_scores_and_timings() -> None:
    """Dense plus BM25 retrieval returns ranked fixture chunks and stage telemetry."""
    engine = RetrievalEngine(fixture_chunks(), embedder=FixtureEmbedder(), candidate_k=3)

    result = engine.search("response model", top_k=2)

    assert result.chunks[0].chunk.id.endswith("0002")
    assert result.chunks[0].chunk.url == "https://docs/response"
    assert set(result.chunks[0].stage_scores) == {"dense", "bm25"}
    assert {"rewrite", "dense", "bm25", "fusion", "retrieve"} <= set(result.timings)
    assert all(value >= 0 for value in result.timings.values())


def test_qdrant_index_stores_dense_vectors_and_is_incremental() -> None:
    """Indexing stores real vectors and a repeated index leaves points unchanged."""
    client = QdrantClient(":memory:")
    chunks = fixture_chunks()

    sources_file = Path("sources.yaml")
    source_chunks = [chunk for chunk in chunks if chunk.source == "fastapi"]
    assert index_chunks(
        client,
        "fastapi",
        "heading",
        source_chunks,
        FixtureEmbedder(),
        "fixture-model",
        sources_file,
    ) == (2, 0)
    points, _ = client.scroll("docspilot_fastapi_heading", with_vectors=True, with_payload=True)
    assert len(points) == 2
    assert len(points[0].vector) == 3  # type: ignore[arg-type]
    assert points[0].payload["url"]  # type: ignore[index]
    assert index_chunks(
        client,
        "fastapi",
        "heading",
        source_chunks,
        FixtureEmbedder(),
        "fixture-model",
        sources_file,
    ) == (0, 2)


def test_ablation_toggles_rewrite_and_rerank_stages() -> None:
    """Rewrite, BM25, hybrid fusion, and cross-encoder stages can be ablated."""
    engine = RetrievalEngine(
        fixture_chunks(),
        embedder=FixtureEmbedder(),
        reranker=FixtureReranker(),
        rewriter=FixtureRewriter(),
        dense_enabled=True,
        bm25_enabled=False,
        hybrid_enabled=False,
        rerank_enabled=True,
        rewrite_enabled=True,
        candidate_k=3,
    )

    result = engine.search("validation", top_k=3)

    assert result.rewritten_query == "validation validation"
    assert "bm25" not in result.timings
    assert "rerank" in result.timings
    assert result.chunks[0].chunk.id.endswith("0002")
    assert result.chunks[0].stage_scores["rerank"] == 2.0
