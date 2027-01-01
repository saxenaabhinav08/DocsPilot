"""Offline regressions and behavior tests for multi-source retrieval."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from qdrant_client import models

from docspilot import cli
from docspilot.core import qdrant as qdrant_module
from docspilot.core.config import Settings
from docspilot.ingest.indexer import index_chunks
from docspilot.ingest.models import Chunk
from docspilot.retrieval import multisource
from docspilot.retrieval.collections import collection_name, configured_sources
from docspilot.retrieval.multisource import MultiSourceRetrievalService, search_sources

EMBEDDING_MODEL = "fixture-model"


def write_sources(tmp_path: Path) -> Path:
    """Create the two-source configuration used by this test module."""
    path = tmp_path / "sources.yaml"
    path.write_text("fastapi: {}\npydantic: {}\n", encoding="utf-8")
    return path


class FakeQdrant:
    """Small offline Qdrant stand-in for CLI and retrieval tests."""

    def __init__(self, indexed_sources: tuple[str, ...] = ("fastapi", "pydantic")) -> None:
        self.sources_file = Path("sources.yaml")
        self.dimensions: dict[str, int] = {}
        self.distances: dict[str, models.Distance] = {}
        self.named_vectors: set[str] = set()
        self.points = {
            collection_name(source, "heading", self.sources_file): [self._point(source)]
            for source in indexed_sources
        }

    @staticmethod
    def _point(source: str) -> SimpleNamespace:
        """Build a point with all required provenance fields."""
        return SimpleNamespace(
            id=(
                "00000000-0000-0000-0000-000000000001"
                if source == "fastapi"
                else "00000000-0000-0000-0000-000000000002"
            ),
            payload={
                "text": (
                    "FastAPI dependency injection uses Depends."
                    if source == "fastapi"
                    else "Pydantic validates model fields."
                ),
                "source": source,
                "url": f"https://docs/{source}/topic",
                "heading_path": [f"{source.title()} Topic"],
                "version": "1" if source == "fastapi" else "2",
                "license": "MIT",
                "content_hash": f"{source}-hash",
                "embedding_model": EMBEDDING_MODEL,
            },
        )

    def collection_exists(self, collection: str) -> bool:
        """Return whether the named fixture collection exists."""
        return collection in self.points

    def scroll(self, collection: str, **kwargs: object) -> tuple[list[SimpleNamespace], None]:
        """Return fixture points for an existing collection."""
        return self.points[collection], None

    def get_collection(self, collection: str) -> SimpleNamespace:
        """Return a collection configuration with a one-dimensional vector."""
        vectors = (
            {"dense": models.VectorParams(size=1, distance=models.Distance.COSINE)}
            if collection in self.named_vectors
            else models.VectorParams(
                size=self.dimensions.get(collection, 1),
                distance=self.distances.get(collection, models.Distance.COSINE),
            )
        )
        return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)))

    def query_points(self, collection_name: str, **kwargs: object) -> SimpleNamespace:
        """Return deterministic dense results in fixture order."""
        points = self.points[collection_name]
        return SimpleNamespace(
            points=[
                SimpleNamespace(id=point.id, score=1.0 / (rank + 1))
                for rank, point in enumerate(points)
            ]
        )


class FixtureEmbedder:
    """Deterministic one-dimensional embedder that requires no model downloads."""

    def __init__(self) -> None:
        self.encoded_texts: list[list[str]] = []

    @property
    def dimension(self) -> int:
        """Return the fixture vector dimension without encoding text."""
        return 1

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Return a unit vector per input text."""
        self.encoded_texts.append(texts)
        return [[1.0] for _ in texts]


class FixtureReranker:
    """Return deterministic rerank scores for fixture documents."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Score each fixture document equally."""
        return [1.0 for _ in documents]


def test_default_search_returns_both_sources_and_all_provenance(tmp_path: Path) -> None:
    """Default multi-source search preserves source-specific chunk metadata."""
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file

    result = search_sources(
        client,
        "validation",
        sources_file,
        strategy="heading",
        embedding_model=EMBEDDING_MODEL,
        embedder=FixtureEmbedder(),
        top_k=5,
    )

    assert {item.chunk.source for item in result.chunks} == {"fastapi", "pydantic"}
    assert result.source_counts == {"fastapi": 1, "pydantic": 1}
    provenance = {item.chunk.source: item.chunk for item in result.chunks}
    assert (
        provenance["fastapi"].url,
        provenance["fastapi"].heading_path,
        provenance["fastapi"].version,
        provenance["fastapi"].license,
    ) == ("https://docs/fastapi/topic", ("Fastapi Topic",), "1", "MIT")
    assert (
        provenance["pydantic"].url,
        provenance["pydantic"].heading_path,
        provenance["pydantic"].version,
        provenance["pydantic"].license,
    ) == ("https://docs/pydantic/topic", ("Pydantic Topic",), "2", "MIT")


def test_search_sources_defaults_to_unified_and_accepts_hierarchical_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sources_file = write_sources(tmp_path)
    captured: list[str] = []

    class CapturingService:
        def __init__(self, *_args: object, **kwargs: object) -> None:
            captured.append(str(kwargs["fusion_strategy"]))

        def search(self, query: str, *, sources: object, top_k: int) -> SimpleNamespace:
            del sources, top_k
            return SimpleNamespace(
                query=query,
                rewritten_query=query,
                chunks=[],
                timings={},
                source_counts={},
                skipped_sources={},
            )

    monkeypatch.setattr(multisource, "MultiSourceRetrievalService", CapturingService)
    client = FakeQdrant()

    search_sources(client, "question", sources_file, strategy="heading", embedding_model="fixture")
    search_sources(
        client,
        "question",
        sources_file,
        strategy="heading",
        embedding_model="fixture",
        fusion_strategy="hierarchical_rrf",
    )

    assert captured == ["unified_global_rrf", "hierarchical_rrf"]


def test_source_filter_only_returns_requested_source(tmp_path: Path) -> None:
    """The source selection argument narrows results to the requested corpus."""
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file

    result = search_sources(
        client,
        "dependency",
        sources_file,
        strategy="heading",
        embedding_model=EMBEDDING_MODEL,
        sources=("fastapi",),
        embedder=FixtureEmbedder(),
    )

    assert {item.chunk.source for item in result.chunks} == {"fastapi"}
    assert result.source_counts == {"fastapi": 1}


def test_cli_source_option_returns_only_requested_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Repeatable CLI source selection is passed through to shared retrieval."""
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    monkeypatch.setattr(cli, "create_qdrant_client", lambda settings, path: client)
    monkeypatch.setattr(cli, "_repository_root", lambda: tmp_path)
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda _: FixtureEmbedder())
    monkeypatch.setattr(cli, "get_settings", lambda: settings())
    monkeypatch.setattr(sys, "argv", ["docspilot", "search", "query", "--source", "fastapi"])

    cli.main()

    output = capsys.readouterr().out
    assert output.startswith("Sources: searched fastapi (1 chunks); skipped none")
    assert "source=pydantic" not in output


def test_cli_passes_explicit_fusion_strategy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sources_file = write_sources(tmp_path)
    captured: dict[str, object] = {}

    def search(*_args: object, **kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(
            source_counts={"fastapi": 1}, skipped_sources={}, chunks=[], timings={}
        )

    monkeypatch.setattr(cli, "get_settings", lambda: settings())
    monkeypatch.setattr(cli, "_repository_root", lambda: tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    monkeypatch.setattr(cli, "create_qdrant_client", lambda *_: client)
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda *_: FixtureEmbedder())
    monkeypatch.setattr(cli, "search_sources", search)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "docspilot",
            "search",
            "fixture question",
            "--fusion-strategy",
            "unified_global_rrf",
        ],
    )

    cli.main()

    assert captured["fusion_strategy"] == "unified_global_rrf"


def test_cli_uses_unified_default_fusion_strategy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sources_file = write_sources(tmp_path)
    captured: dict[str, object] = {}

    def search(*_args: object, **kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(
            source_counts={"fastapi": 1}, skipped_sources={}, chunks=[], timings={}
        )

    client = FakeQdrant()
    client.sources_file = sources_file
    monkeypatch.setattr(cli, "get_settings", lambda: settings())
    monkeypatch.setattr(cli, "_repository_root", lambda: tmp_path)
    monkeypatch.setattr(cli, "create_qdrant_client", lambda *_: client)
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda *_: FixtureEmbedder())
    monkeypatch.setattr(cli, "search_sources", search)
    monkeypatch.setattr(sys, "argv", ["docspilot", "search", "fixture question"])

    cli.main()

    assert captured["fusion_strategy"] == "unified_global_rrf"


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_dense_bm25_and_hybrid_search_across_sources(mode: str, tmp_path: Path) -> None:
    """Each retrieval mode searches both configured collections."""
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    result = search_sources(
        client,
        "validation",
        sources_file,
        strategy="heading",
        embedding_model=EMBEDDING_MODEL,
        embedder=FixtureEmbedder() if mode != "bm25" else None,
        dense_enabled=mode != "bm25",
        bm25_enabled=mode != "dense",
        hybrid_enabled=mode == "hybrid",
        top_k=5,
    )

    assert {item.chunk.source for item in result.chunks} == {"fastapi", "pydantic"}


def test_unified_global_rrf_builds_one_cached_shared_pool_and_one_fusion_per_query(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Unified hybrid uses one shared BM25 build and one global RRF for each query."""
    from docspilot.retrieval import fusion

    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    original_bm25 = fusion.BM25Okapi
    built_corpora: list[list[list[str]]] = []

    class CountingBM25(original_bm25):
        def __init__(self, corpus: list[list[str]]) -> None:
            built_corpora.append(corpus)
            super().__init__(corpus)

    original_rrf = multisource.rrf_merge
    fused_lists: list[int] = []

    def counted_rrf(ranked_lists: object, *, k: int, limit: int | None = None):
        fused_lists.append(len(ranked_lists))  # type: ignore[arg-type]
        return original_rrf(ranked_lists, k=k, limit=limit)  # type: ignore[arg-type]

    monkeypatch.setattr(fusion, "BM25Okapi", CountingBM25)
    monkeypatch.setattr(multisource, "rrf_merge", counted_rrf)
    service = MultiSourceRetrievalService(
        client,
        sources_file,
        strategy="heading",
        embedding_model=EMBEDDING_MODEL,
        fusion_strategy="unified_global_rrf",
        embedder=FixtureEmbedder(),
        candidate_k=20,
    )

    first = service.search("validation", top_k=2)
    second = service.search("dependency", top_k=2)

    assert len(built_corpora) == 1
    assert len(built_corpora[0]) == 2
    assert service.global_bm25_build_count == 1
    assert len(service._global_bm25_cache) == 1
    assert fused_lists == [2, 2]
    assert first.chunks and second.chunks
    assert all(item.chunk.url.startswith("https://docs/") for item in first.chunks)
    assert {
        (item.chunk.source, item.chunk.version, item.chunk.license, item.chunk.content_hash)
        for item in first.chunks
    } == {("fastapi", "1", "MIT", "fastapi-hash"), ("pydantic", "2", "MIT", "pydantic-hash")}
    assert "source_fusion" not in first.timings


@pytest.mark.parametrize("source", ["fastapi", "pydantic"])
def test_unified_global_rrf_source_filter_limits_dense_and_sparse_chunks(
    source: str, tmp_path: Path
) -> None:
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    service = MultiSourceRetrievalService(
        client,
        sources_file,
        strategy="heading",
        embedding_model=EMBEDDING_MODEL,
        fusion_strategy="unified_global_rrf",
        embedder=FixtureEmbedder(),
        candidate_k=20,
    )

    result = service.search("validation", sources=(source,), top_k=5)

    assert result.source_counts == {source: 1}
    assert {item.chunk.source for item in result.chunks} == {source}
    assert tuple(service._global_bm25_cache) == ((source,),)


def test_unified_global_rrf_rejects_non_cosine_dense_score_spaces(tmp_path: Path) -> None:
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    client.distances[collection_name("pydantic", "heading", sources_file)] = models.Distance.DOT
    service = MultiSourceRetrievalService(
        client,
        sources_file,
        strategy="heading",
        embedding_model=EMBEDDING_MODEL,
        fusion_strategy="unified_global_rrf",
        embedder=FixtureEmbedder(),
    )

    with pytest.raises(ValueError, match="requires cosine"):
        service.search("validation", top_k=5)


def test_unified_global_rrf_rejects_both_components_without_hybrid_fusion(
    tmp_path: Path,
) -> None:
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file

    with pytest.raises(ValueError, match="requires hybrid retrieval enabled"):
        MultiSourceRetrievalService(
            client,
            sources_file,
            strategy="heading",
            embedding_model=EMBEDDING_MODEL,
            fusion_strategy="unified_global_rrf",
            embedder=FixtureEmbedder(),
            hybrid_enabled=False,
        )


@pytest.mark.parametrize("collection_state", ["missing", "empty"])
def test_unified_global_rrf_reports_unavailable_sources_without_fallback(
    collection_state: str, tmp_path: Path
) -> None:
    sources_file = write_sources(tmp_path)
    client = FakeQdrant(indexed_sources=("fastapi",))
    client.sources_file = sources_file
    if collection_state == "empty":
        client.points[collection_name("pydantic", "heading", sources_file)] = []
    service = MultiSourceRetrievalService(
        client,
        sources_file,
        strategy="heading",
        embedding_model=EMBEDDING_MODEL,
        fusion_strategy="unified_global_rrf",
        embedder=FixtureEmbedder(),
    )

    result = service.search("validation", top_k=5)

    assert result.source_counts == {"fastapi": 1}
    assert "pydantic" in result.skipped_sources
    assert {item.chunk.source for item in result.chunks} == {"fastapi"}


def test_global_fusion_setting_defaults_to_unified_global_rrf() -> None:
    assert Settings(_env_file=None).retrieval_fusion_strategy == "unified_global_rrf"


def test_retrieval_service_default_is_unified_and_hierarchical_is_selectable(
    tmp_path: Path,
) -> None:
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file

    default_service = MultiSourceRetrievalService(
        client,
        sources_file,
        strategy="heading",
        embedding_model=EMBEDDING_MODEL,
        embedder=FixtureEmbedder(),
    )
    hierarchical_service = MultiSourceRetrievalService(
        client,
        sources_file,
        strategy="heading",
        embedding_model=EMBEDDING_MODEL,
        fusion_strategy="hierarchical_rrf",
        embedder=FixtureEmbedder(),
    )

    assert default_service.fusion_strategy == "unified_global_rrf"
    assert hierarchical_service.fusion_strategy == "hierarchical_rrf"


def test_missing_and_empty_collections_are_reported_and_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI reports unavailable collections and does not count them as searched."""
    sources_file = write_sources(tmp_path)
    client = FakeQdrant(indexed_sources=("fastapi",))
    client.sources_file = sources_file
    empty_collection = collection_name("pydantic", "heading", sources_file)
    client.points[empty_collection] = []
    monkeypatch.setattr(cli, "create_qdrant_client", lambda settings, path: client)
    monkeypatch.setattr(cli, "_repository_root", lambda: tmp_path)
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda _: FixtureEmbedder())
    monkeypatch.setattr(cli, "get_settings", lambda: settings())
    monkeypatch.setattr(sys, "argv", ["docspilot", "search", "query"])

    cli.main()

    output = capsys.readouterr().out
    assert output.startswith("Sources: searched fastapi (1 chunks); skipped pydantic:")
    assert "collection 'docspilot_pydantic_heading' is empty" in output
    assert "Warning: source 'pydantic' skipped" in output
    assert "searched pydantic" not in output

    client.points.pop(empty_collection)
    cli.main()
    output = capsys.readouterr().out
    assert "collection 'docspilot_pydantic_heading' is missing" in output


def test_no_searchable_source_exits_nonzero_with_ingest_action(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """All missing or empty source indexes produce an actionable nonzero CLI exit."""
    sources_file = write_sources(tmp_path)
    client = FakeQdrant(indexed_sources=())
    client.sources_file = sources_file
    monkeypatch.setattr(cli, "create_qdrant_client", lambda settings, path: client)
    monkeypatch.setattr(cli, "_repository_root", lambda: tmp_path)
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda _: FixtureEmbedder())
    monkeypatch.setattr(cli, "get_settings", lambda: settings())
    monkeypatch.setattr(sys, "argv", ["docspilot", "search", "query"])

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 1
    output = capsys.readouterr()
    assert output.out.startswith("Sources: searched none;")
    assert "Run: make ingest SOURCE=fastapi STRATEGY=heading" in output.err


def test_unknown_source_errors_with_valid_names(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unknown --source values fail with the configured source names listed."""
    monkeypatch.setattr(cli, "get_settings", lambda: settings())
    monkeypatch.setattr(sys, "argv", ["docspilot", "search", "query", "--source", "typo"])

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    assert "valid sources: fastapi, pydantic" in capsys.readouterr().err


class IndexerClient:
    """Minimal recording client proving the indexer uses the shared name helper."""

    def __init__(self) -> None:
        self.collection: str | None = None
        self.created = False

    def collection_exists(self, collection: str) -> bool:
        """Return whether the indexer has created its expected collection."""
        return self.created and collection == self.collection

    def create_collection(self, collection: str, **kwargs: object) -> None:
        """Record the collection name supplied by the indexer."""
        self.collection = collection
        self.created = True

    def scroll(self, collection: str, **kwargs: object) -> tuple[list[object], None]:
        """Return an empty collection before the upsert."""
        return [], None

    def get_collection(self, collection: str) -> SimpleNamespace:
        """Return a compatible existing vector dimension."""
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=models.VectorParams(size=1, distance=models.Distance.COSINE)
                )
            )
        )

    def upsert(self, collection: str, **kwargs: object) -> None:
        """Record the collection name supplied for upsert."""
        self.collection = collection

    def delete(self, collection: str, **kwargs: object) -> None:
        """Accept stale point cleanup calls."""


def test_indexer_and_retrieval_share_collection_names_for_every_source(tmp_path: Path) -> None:
    """Every source collection indexed is named by the shared retrieval helper."""
    sources_file = write_sources(tmp_path)
    for source in configured_sources(sources_file):
        client = IndexerClient()
        chunk = Chunk(
            id=f"00000000-0000-0000-0000-00000000000{1 if source == 'fastapi' else 2}",
            text="fixture text",
            source=source,
            url=f"https://docs/{source}",
            heading_path=("Fixture",),
            version="1",
            license="MIT",
            content_hash=f"{source}-hash",
        )
        index_chunks(
            client, source, "heading", [chunk], FixtureEmbedder(), EMBEDDING_MODEL, sources_file
        )
        assert client.collection == collection_name(source, "heading", sources_file)


def test_corpus_is_not_embedded_at_service_start_or_query_time(tmp_path: Path) -> None:
    """Only the query is encoded; stored document vectors supply dense rankings."""
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    embedder = FixtureEmbedder()
    service = MultiSourceRetrievalService(
        client,
        sources_file,
        strategy="heading",
        embedding_model=EMBEDDING_MODEL,
        embedder=embedder,
    )

    assert embedder.encoded_texts == []
    service.search("first query")
    service.search("second query")

    assert embedder.encoded_texts == [["first query"], ["second query"]]


def test_embedder_factory_loads_once_on_first_dense_query(tmp_path: Path) -> None:
    """The API can defer model loading until its first dense query and then reuse it."""
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    created: list[FixtureEmbedder] = []

    def make_embedder() -> FixtureEmbedder:
        embedder = FixtureEmbedder()
        created.append(embedder)
        return embedder

    service = MultiSourceRetrievalService(
        client,
        sources_file,
        strategy="heading",
        embedding_model=EMBEDDING_MODEL,
        embedder_factory=make_embedder,
    )

    assert created == []
    service.search("first")
    service.search("second")

    assert len(created) == 1
    assert created[0].encoded_texts == [["first"], ["second"]]


def test_bm25_is_built_once_per_service_and_reused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Repeated searches reuse the service's per-source BM25 indexes."""
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    original_bm25 = multisource.BM25Okapi
    build_calls = 0

    def count_builds(corpus: list[list[str]]) -> object:
        nonlocal build_calls
        build_calls += 1
        return original_bm25(corpus)

    monkeypatch.setattr(multisource, "BM25Okapi", count_builds)
    service = MultiSourceRetrievalService(
        client,
        sources_file,
        strategy="heading",
        embedding_model=EMBEDDING_MODEL,
        fusion_strategy="hierarchical_rrf",
        embedder=FixtureEmbedder(),
    )

    assert build_calls == 2
    service.search("validation")
    service.search("dependency")

    assert build_calls == 2


def test_shared_qdrant_client_uses_server_when_url_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured URL selects Qdrant server mode."""
    calls: list[dict[str, object]] = []

    def fake_client(**kwargs: object) -> object:
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(qdrant_module, "QdrantClient", fake_client)

    qdrant_module.create_qdrant_client(
        Settings(qdrant_url="http://qdrant:6333"), Path(".data/qdrant")
    )

    assert calls == [{"url": "http://qdrant:6333"}]


def test_shared_qdrant_client_uses_embedded_path_when_url_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unset or blank URL selects embedded storage."""
    calls: list[dict[str, object]] = []

    def fake_client(**kwargs: object) -> object:
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(qdrant_module, "QdrantClient", fake_client)
    qdrant_module.create_qdrant_client(Settings(qdrant_url=None), Path(".data/qdrant"))
    qdrant_module.create_qdrant_client(Settings(qdrant_url="  "), Path("local-qdrant"))

    assert calls == [{"path": str(Path(".data/qdrant"))}, {"path": str(Path("local-qdrant"))}]


def test_incompatible_source_dimensions_fail_clearly(tmp_path: Path) -> None:
    """Search refuses to combine independently indexed vector dimensions."""
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    client.dimensions[collection_name("pydantic", "heading", sources_file)] = 2

    with pytest.raises(ValueError, match="incompatible vector dimensions"):
        search_sources(
            client,
            "query",
            sources_file,
            strategy="heading",
            embedding_model=EMBEDDING_MODEL,
            embedder=FixtureEmbedder(),
        )


def test_embedding_model_mismatch_requires_reindex(tmp_path: Path) -> None:
    """Search refuses a source indexed using a different configured model."""
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    pydantic_collection = collection_name("pydantic", "heading", sources_file)
    client.points[pydantic_collection][0].payload["embedding_model"] = "other-model"

    with pytest.raises(ValueError, match="expected 'fixture-model'.*Reindex"):
        search_sources(
            client,
            "query",
            sources_file,
            strategy="heading",
            embedding_model=EMBEDDING_MODEL,
            embedder=FixtureEmbedder(),
        )


def test_named_vector_collection_fails_with_reindex_message(tmp_path: Path) -> None:
    """Named vectors are rejected because retrieval queries the default unnamed vector."""
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    client.named_vectors.add(collection_name("pydantic", "heading", sources_file))

    with pytest.raises(ValueError, match="named vectors.*Reindex"):
        MultiSourceRetrievalService(
            client,
            sources_file,
            strategy="heading",
            embedding_model=EMBEDDING_MODEL,
            embedder=FixtureEmbedder(),
        )


def test_chunk_ids_include_source_and_do_not_collide() -> None:
    """Chunk IDs differ for otherwise identical content from different sources."""
    from docspilot.ingest.indexer import make_chunks
    from docspilot.ingest.models import Document

    documents = [
        Document(source, "https://same/url", "1", "MIT", "Title", "# Same\nSame text")
        for source in ("fastapi", "pydantic")
    ]

    chunks = make_chunks(documents, "heading")

    assert len(chunks) == 2
    assert chunks[0].id != chunks[1].id


def settings() -> SimpleNamespace:
    """Provide small local search settings for CLI tests."""
    return SimpleNamespace(
        embedding_model=EMBEDDING_MODEL,
        reranker_model="fixture-reranker",
        retrieval_fusion_strategy="unified_global_rrf",
        retrieval_strategy="heading",
        retrieval_dense_enabled=True,
        retrieval_bm25_enabled=True,
        retrieval_hybrid_enabled=True,
        retrieval_rerank_enabled=False,
        retrieval_query_rewrite_enabled=False,
        retrieval_candidate_k=5,
        retrieval_top_k=5,
    )
