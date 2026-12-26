"""Reusable ranking primitives for hierarchical and unified retrieval."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from docspilot.ingest.models import Chunk
from docspilot.retrieval.engine import tokenize
from docspilot.retrieval.models import ScoredChunk

FusionStrategy = Literal["hierarchical_rrf", "unified_global_rrf"]
FUSION_STRATEGIES = ("hierarchical_rrf", "unified_global_rrf")


def rrf_merge(
    ranked_lists: Sequence[Sequence[ScoredChunk]], *, k: int, limit: int | None = None
) -> list[ScoredChunk]:
    """Merge ranked lists with one-based RRF ranks and stable input-order ties."""
    if k <= 0:
        raise ValueError("RRF constant must be positive")
    fused_scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    stage_scores: dict[str, dict[str, float]] = {}
    for ranked in ranked_lists:
        for rank, scored in enumerate(ranked, start=1):
            chunk_id = scored.chunk.id
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            chunks[chunk_id] = scored.chunk
            stage_scores.setdefault(chunk_id, {}).update(scored.stage_scores)
    ordered_ids = sorted(fused_scores, key=fused_scores.__getitem__, reverse=True)
    if limit is not None:
        ordered_ids = ordered_ids[:limit]
    return [
        ScoredChunk(
            chunks[chunk_id],
            fused_scores[chunk_id],
            {**stage_scores[chunk_id], "rrf": fused_scores[chunk_id]},
        )
        for chunk_id in ordered_ids
    ]


def merge_dense_by_cosine(
    rankings: Mapping[str, Sequence[ScoredChunk]], *, depth: int
) -> list[ScoredChunk]:
    """Merge per-source dense candidates by cosine, with deterministic identity ties."""
    if depth < 1:
        raise ValueError("Dense candidate depth must be positive")
    candidates: dict[str, ScoredChunk] = {}
    for source in sorted(rankings):
        for scored in rankings[source]:
            previous = candidates.get(scored.chunk.id)
            if previous is None or scored.score > previous.score:
                candidates[scored.chunk.id] = scored
    ordered = sorted(
        candidates.values(), key=lambda item: (-item.score, item.chunk.source, item.chunk.id)
    )
    return ordered[:depth]


@dataclass
class SharedBM25Pool:
    """One BM25 index and shared corpus statistics for a selected source set."""

    chunks: tuple[Chunk, ...]
    model: BM25Okapi

    @classmethod
    def build(cls, chunks: Sequence[Chunk]) -> SharedBM25Pool:
        """Build a deterministic BM25 pool from all supplied indexed chunks."""
        ordered = tuple(sorted(chunks, key=lambda chunk: (chunk.source, chunk.id)))
        if not ordered:
            raise ValueError("Cannot build a BM25 pool without indexed chunks")
        return cls(ordered, BM25Okapi([tokenize(chunk.text) for chunk in ordered]))

    def rank(self, query: str, *, depth: int) -> list[ScoredChunk]:
        """Rank the shared corpus for one query using the existing BM25 tokenizer."""
        if depth < 1:
            raise ValueError("BM25 candidate depth must be positive")
        scores = self.model.get_scores(tokenize(query))
        order = sorted(
            range(len(self.chunks)),
            key=lambda index: (-scores[index], self.chunks[index].source, self.chunks[index].id),
        )
        return [
            ScoredChunk(
                self.chunks[index],
                float(scores[index]),
                {"bm25_global": float(scores[index])},
            )
            for index in order[:depth]
        ]


def global_bm25_rankings(
    chunks: Sequence[Chunk], queries: Sequence[str], *, depth: int
) -> dict[str, list[ScoredChunk]]:
    """Build one shared BM25 index and rank every supplied query."""
    pool = SharedBM25Pool.build(chunks)
    return {query: pool.rank(query, depth=depth) for query in queries}
