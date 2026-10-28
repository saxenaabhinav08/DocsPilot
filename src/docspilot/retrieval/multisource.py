"""Search independent source/strategy indexes and fuse their rankings with RRF."""

import time
from collections.abc import Sequence
from pathlib import Path

from qdrant_client import QdrantClient, models

from docspilot.ingest.models import Chunk
from docspilot.retrieval.collections import collection_name, resolve_sources
from docspilot.retrieval.components import Embedder, QueryRewriter, Reranker
from docspilot.retrieval.engine import RetrievalEngine
from docspilot.retrieval.models import RetrievalResult, ScoredChunk


def _vector_size(client: QdrantClient, collection: str) -> int:
    """Return the common vector dimension configured for a Qdrant collection."""
    vectors = client.get_collection(collection).config.params.vectors
    if isinstance(vectors, models.VectorParams):
        return vectors.size
    if isinstance(vectors, dict):
        sizes = {params.size for params in vectors.values()}
        if len(sizes) == 1:
            return sizes.pop()
    raise ValueError(f"Collection {collection!r} has unsupported or inconsistent vector dimensions")


def _load_collection(
    client: QdrantClient, source: str, collection: str
) -> tuple[list[Chunk], set[str]]:
    """Load chunk payloads and their recorded embedding model names."""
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
    """Search requested or all configured sources without comparing raw cross-index scores.

    Missing and empty indexes are recorded in ``skipped_sources``. The caller decides how
    to report an all-skipped result for its interface (CLI, API, or eval runner).
    """
    selected_sources = resolve_sources(
        tuple(sources) if sources is not None else None, sources_file
    )
    indexes: list[tuple[str, str, list[Chunk]]] = []
    skipped: dict[str, str] = {}
    dimensions: dict[str, int] = {}

    for source in selected_sources:
        collection = collection_name(source, strategy, sources_file)
        if not client.collection_exists(collection):
            skipped[source] = f"collection {collection!r} is missing"
            continue
        chunks, model_names = _load_collection(client, source, collection)
        if not chunks:
            skipped[source] = f"collection {collection!r} is empty"
            continue
        if model_names != {embedding_model}:
            found = ", ".join(sorted(model_names)) if model_names else "no embedding model metadata"
            raise ValueError(
                f"Collection {collection!r} uses {found}; expected {embedding_model!r}. "
                "Reindex the source with the configured embedding model."
            )
        dimensions[source] = _vector_size(client, collection)
        indexes.append((source, collection, chunks))

    distinct_dimensions = set(dimensions.values())
    if len(distinct_dimensions) > 1:
        details = ", ".join(f"{source}={size}" for source, size in dimensions.items())
        raise ValueError(f"Configured sources have incompatible embedding dimensions: {details}")

    results: list[RetrievalResult] = []
    timings: dict[str, float] = {}
    for _, _, chunks in indexes:
        engine = RetrievalEngine(
            chunks,
            embedder=embedder,
            rewriter=rewriter,
            dense_enabled=dense_enabled,
            bm25_enabled=bm25_enabled,
            hybrid_enabled=hybrid_enabled,
            rerank_enabled=False,
            rewrite_enabled=rewrite_enabled,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
        )
        result = engine.search(query, candidate_k)
        results.append(result)
        for stage, duration in result.timings.items():
            timings[stage] = timings.get(stage, 0.0) + duration

    started = time.perf_counter()
    fused: dict[str, float] = {}
    candidates: dict[str, ScoredChunk] = {}
    for result in results:
        for rank, item in enumerate(result.chunks, 1):
            chunk_id = item.chunk.id
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            candidates[chunk_id] = ScoredChunk(
                item.chunk,
                fused[chunk_id],
                {**item.stage_scores, "source_rrf": fused[chunk_id]},
            )
    ordered_ids = sorted(fused, key=fused.__getitem__, reverse=True)
    timings["source_fusion"] = time.perf_counter() - started
    ranked = [candidates[chunk_id] for chunk_id in ordered_ids]

    if rerank_enabled and ranked:
        if reranker is None:
            raise ValueError("Reranking is enabled but no reranker was provided")
        started = time.perf_counter()
        rerank_query = results[0].rewritten_query if results else query
        rerank_scores = reranker.score(rerank_query, [item.chunk.text for item in ranked])
        if len(rerank_scores) != len(ranked):
            raise ValueError("Reranker returned a different number of scores than documents")
        ranked = [
            ScoredChunk(item.chunk, float(score), {**item.stage_scores, "rerank": float(score)})
            for item, score in zip(ranked, rerank_scores, strict=True)
        ]
        ranked.sort(key=lambda item: item.score, reverse=True)
        timings["rerank"] = time.perf_counter() - started

    timings["retrieve"] = sum(value for key, value in timings.items() if key != "retrieve")
    source_counts = {source: len(chunks) for source, _, chunks in indexes}
    rewritten_query = results[0].rewritten_query if results else query
    return RetrievalResult(
        query=query,
        rewritten_query=rewritten_query,
        chunks=ranked[:top_k],
        timings=timings,
        source_counts=source_counts,
        skipped_sources=skipped,
    )
