"""Long-lived multi-source retrieval indexes using Qdrant vectors and BM25."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from docspilot.ingest.models import Chunk
from docspilot.retrieval.collections import collection_name, configured_sources, resolve_sources
from docspilot.retrieval.components import Embedder, QueryRewriter, Reranker
from docspilot.retrieval.engine import tokenize
from docspilot.retrieval.models import RetrievalResult, ScoredChunk


@dataclass
class _SourceIndex:
    """Loaded payloads and the one-time sparse index for one source collection."""

    source: str
    collection: str
    chunks: list[Chunk]
    chunks_by_id: dict[str, Chunk]
    bm25: BM25Okapi | None


def _vector_dimension(client: QdrantClient, collection: str) -> int:
    """Return the unnamed vector size, rejecting named-vector collections clearly."""
    vectors = client.get_collection(collection).config.params.vectors
    if isinstance(vectors, models.VectorParams):
        return vectors.size
    if isinstance(vectors, dict):
        names = ", ".join(sorted(str(name) for name in vectors)) or "(none)"
        raise ValueError(
            f"Collection {collection!r} uses named vectors ({names}); DocsPilot expects the "
            "default unnamed vector. Reindex with: make ingest SOURCE=<name> STRATEGY=<strategy>."
        )
    raise ValueError(
        f"Collection {collection!r} has an unsupported vector configuration; reindex it."
    )


def _load_collection(
    client: QdrantClient, source: str, collection: str
) -> tuple[list[Chunk], set[str]]:
    """Load chunk payloads and embedding-model names without reading stored vectors."""
    points, _ = client.scroll(collection, with_payload=True, limit=100000)
    chunks: list[Chunk] = []
    embedding_models: set[str] = set()
    for point in points:
        payload = point.payload or {}
        payload_source = str(payload.get("source", source))
        if payload_source != source:
            raise ValueError(
                f"Collection {collection!r} contains a chunk from unexpected source "
                f"{payload_source!r}"
            )
        model_name = payload.get("embedding_model")
        embedding_models.add(str(model_name) if model_name is not None else "<missing>")
        chunks.append(
            Chunk(
                id=str(point.id),
                text=str(payload.get("text", "")),
                source=payload_source,
                url=str(payload.get("url", "")),
                heading_path=tuple(str(value) for value in payload.get("heading_path", [])),
                version=str(payload.get("version", "")),
                license=str(payload.get("license", "")),
                content_hash=str(payload.get("content_hash", "")),
            )
        )
    return chunks, embedding_models


class MultiSourceRetrievalService:
    """Reuse source payloads and BM25 indexes while querying stored dense vectors."""

    def __init__(
        self,
        client: QdrantClient,
        sources_file: Path,
        *,
        strategy: str,
        embedding_model: str,
        embedder: Embedder | None = None,
        embedder_factory: Callable[[], Embedder] | None = None,
        reranker: Reranker | None = None,
        rewriter: QueryRewriter | None = None,
        dense_enabled: bool = True,
        bm25_enabled: bool = True,
        hybrid_enabled: bool = True,
        rerank_enabled: bool = False,
        rewrite_enabled: bool = False,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        """Load all configured source payloads and build each enabled BM25 index once."""
        if not dense_enabled and not bm25_enabled:
            raise ValueError("At least one of dense or BM25 retrieval must be enabled")
        if dense_enabled and embedder is None and embedder_factory is None:
            raise ValueError("Dense retrieval requires an embedder or embedder factory")
        if rerank_enabled and reranker is None:
            raise ValueError("Reranking is enabled but no reranker was provided")
        self.client = client
        self.sources_file = sources_file
        self.strategy = strategy
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.rewriter = rewriter
        self._embedder_factory = embedder_factory
        self.embedder = embedder
        self.dense_enabled = dense_enabled
        self.bm25_enabled = bm25_enabled
        self.hybrid_enabled = hybrid_enabled
        self.rerank_enabled = rerank_enabled
        self.rewrite_enabled = rewrite_enabled
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.skipped_sources: dict[str, str] = {}
        self.indexes: dict[str, _SourceIndex] = {}
        dimensions: dict[str, int] = {}

        for source in configured_sources(sources_file):
            collection = collection_name(source, strategy, sources_file)
            if not client.collection_exists(collection):
                self.skipped_sources[source] = f"collection {collection!r} is missing"
                continue
            chunks, model_names = _load_collection(client, source, collection)
            if not chunks:
                self.skipped_sources[source] = f"collection {collection!r} is empty"
                continue
            if model_names != {embedding_model}:
                found = ", ".join(sorted(model_names)) or "no embedding model metadata"
                raise ValueError(
                    f"Collection {collection!r} uses embedding model(s) {found}; expected "
                    f"{embedding_model!r}. Reindex with: make ingest SOURCE={source} "
                    f"STRATEGY={strategy}."
                )
            dimensions[source] = _vector_dimension(client, collection)
            corpus_tokens = [tokenize(chunk.text) for chunk in chunks]
            bm25 = BM25Okapi(corpus_tokens) if bm25_enabled else None
            self.indexes[source] = _SourceIndex(
                source,
                collection,
                chunks,
                {chunk.id: chunk for chunk in chunks},
                bm25,
            )

        if len(set(dimensions.values())) > 1:
            detail = ", ".join(f"{source}={dimension}" for source, dimension in dimensions.items())
            raise ValueError(
                f"Configured source collections have incompatible vector dimensions ({detail}); "
                "delete the incompatible collections and reindex each source with: "
                f"make ingest SOURCE=<name> STRATEGY={strategy}."
            )
        self.dimensions = dimensions
        if dense_enabled and self.indexes and self.embedder is not None:
            self._validate_embedder_dimension(self.embedder)

    def _validate_embedder_dimension(self, embedder: Embedder) -> None:
        """Ensure the configured embedder matches each indexed vector dimension."""
        for source, dimension in self.dimensions.items():
            if dimension != embedder.dimension:
                index = self.indexes[source]
                raise ValueError(
                    f"Collection {index.collection!r} has vector dimension {dimension}, "
                    f"but model {self.embedding_model!r} produces {embedder.dimension}; "
                    f"reindex with: make ingest SOURCE={source} STRATEGY={self.strategy}."
                )

    def _get_embedder(self) -> Embedder:
        """Load the dense model on first dense query, then reuse it for this service."""
        if self.embedder is None:
            if self._embedder_factory is None:
                raise ValueError("Dense retrieval has indexed sources but no embedder is available")
            self.embedder = self._embedder_factory()
            self._validate_embedder_dimension(self.embedder)
        return self.embedder

    def search(
        self,
        query: str,
        *,
        sources: Sequence[str] | None = None,
        top_k: int = 5,
    ) -> RetrievalResult:
        """Search cached BM25 indexes and Qdrant vectors, then fuse source ranks with RRF."""
        selected = resolve_sources(
            tuple(sources) if sources is not None else None, self.sources_file
        )
        available = [self.indexes[source] for source in selected if source in self.indexes]
        skipped = {
            source: self.skipped_sources[source]
            for source in selected
            if source in self.skipped_sources
        }
        timings: dict[str, float] = {}
        started = time.perf_counter()
        rewritten_query = query
        if self.rewrite_enabled:
            if self.rewriter is None:
                raise ValueError("Query rewriting is enabled but no rewriter was provided")
            rewritten_query = self.rewriter.rewrite(query)
        timings["rewrite"] = time.perf_counter() - started

        query_vector: list[float] | None = None
        if self.dense_enabled and available:
            started = time.perf_counter()
            query_vector = self._get_embedder().encode([rewritten_query])[0]
            timings["query_embedding"] = time.perf_counter() - started

        candidate_limit = max(top_k, self.candidate_k)
        per_source: list[list[ScoredChunk]] = []
        source_counts: dict[str, int] = {}
        for index in available:
            source_counts[index.source] = len(index.chunks)
            rankings: dict[str, list[tuple[Chunk, float]]] = {}
            if self.dense_enabled:
                assert query_vector is not None
                started = time.perf_counter()
                response = self.client.query_points(
                    collection_name=index.collection,
                    query=query_vector,
                    limit=candidate_limit,
                    with_payload=False,
                    with_vectors=False,
                )
                dense_ranked = [
                    (index.chunks_by_id[str(point.id)], float(point.score))
                    for point in response.points
                    if str(point.id) in index.chunks_by_id
                ]
                rankings["dense"] = dense_ranked
                timings["dense"] = timings.get("dense", 0.0) + time.perf_counter() - started
            if self.bm25_enabled:
                started = time.perf_counter()
                assert index.bm25 is not None
                scores = index.bm25.get_scores(tokenize(rewritten_query))
                order = sorted(range(len(index.chunks)), key=lambda i: scores[i], reverse=True)
                rankings["bm25"] = [
                    (index.chunks[i], float(scores[i])) for i in order[:candidate_limit]
                ]
                timings["bm25"] = timings.get("bm25", 0.0) + time.perf_counter() - started
            started = time.perf_counter()
            if self.hybrid_enabled and len(rankings) > 1:
                fused: dict[str, float] = {}
                stage_scores: dict[str, dict[str, float]] = {}
                for stage, ranked in rankings.items():
                    for rank, (chunk, score) in enumerate(ranked, 1):
                        fused[chunk.id] = fused.get(chunk.id, 0.0) + 1.0 / (self.rrf_k + rank)
                        stage_scores.setdefault(chunk.id, {})[stage] = score
                local_order = sorted(fused, key=fused.__getitem__, reverse=True)[:candidate_limit]
                local = [
                    ScoredChunk(
                        index.chunks_by_id[chunk_id], fused[chunk_id], stage_scores[chunk_id]
                    )
                    for chunk_id in local_order
                ]
            else:
                stage, ranked = next(iter(rankings.items()))
                local = [
                    ScoredChunk(chunk, score, {stage: score})
                    for chunk, score in ranked[:candidate_limit]
                ]
            timings["fusion"] = timings.get("fusion", 0.0) + time.perf_counter() - started
            per_source.append(local)

        started = time.perf_counter()
        source_fused: dict[str, float] = {}
        candidates: dict[str, ScoredChunk] = {}
        for source_ranked in per_source:
            for rank, item in enumerate(source_ranked, 1):
                chunk_id = item.chunk.id
                source_fused[chunk_id] = source_fused.get(chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
                candidates[chunk_id] = ScoredChunk(
                    item.chunk,
                    source_fused[chunk_id],
                    {**item.stage_scores, "source_rrf": source_fused[chunk_id]},
                )
        source_order = sorted(source_fused, key=source_fused.__getitem__, reverse=True)
        timings["source_fusion"] = time.perf_counter() - started
        ranked_chunks = [candidates[chunk_id] for chunk_id in source_order]

        if self.rerank_enabled and ranked_chunks:
            if self.reranker is None:
                raise ValueError("Reranking is enabled but no reranker was provided")
            started = time.perf_counter()
            scores = self.reranker.score(
                rewritten_query, [item.chunk.text for item in ranked_chunks]
            )
            if len(scores) != len(ranked_chunks):
                raise ValueError("Reranker returned a different number of scores than documents")
            ranked_chunks = [
                ScoredChunk(item.chunk, float(score), {**item.stage_scores, "rerank": float(score)})
                for item, score in zip(ranked_chunks, scores, strict=True)
            ]
            ranked_chunks.sort(key=lambda item: item.score, reverse=True)
            timings["rerank"] = time.perf_counter() - started

        timings["retrieve"] = sum(
            duration for stage, duration in timings.items() if stage != "retrieve"
        )
        return RetrievalResult(
            query=query,
            rewritten_query=rewritten_query,
            chunks=ranked_chunks[:top_k],
            timings=timings,
            source_counts=source_counts,
            skipped_sources=skipped,
        )


def search_sources(
    client: QdrantClient,
    query: str,
    sources_file: Path,
    *,
    strategy: str,
    embedding_model: str,
    sources: Sequence[str] | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    rewriter: QueryRewriter | None = None,
    dense_enabled: bool = True,
    bm25_enabled: bool = True,
    hybrid_enabled: bool = True,
    rerank_enabled: bool = False,
    rewrite_enabled: bool = False,
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
) -> RetrievalResult:
    """Build a one-shot retrieval service and search selected or configured sources."""
    service = MultiSourceRetrievalService(
        client,
        sources_file,
        strategy=strategy,
        embedding_model=embedding_model,
        embedder=embedder,
        reranker=reranker,
        rewriter=rewriter,
        dense_enabled=dense_enabled,
        bm25_enabled=bm25_enabled,
        hybrid_enabled=hybrid_enabled,
        rerank_enabled=rerank_enabled,
        rewrite_enabled=rewrite_enabled,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
    )
    return service.search(query, sources=sources, top_k=top_k)
