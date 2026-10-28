"""Dense, BM25, and RRF retrieval with optional rewrite and reranking stages."""

import re
import time
from collections.abc import Sequence

from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from docspilot.ingest.models import Chunk
from docspilot.retrieval.components import Embedder, QueryRewriter, Reranker
from docspilot.retrieval.models import RetrievalResult, ScoredChunk

_TOKEN = re.compile(r"[a-z0-9_]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Tokenize text consistently for BM25 indexing and querying."""
    return [token.lower() for token in _TOKEN.findall(text)]


class RetrievalEngine:
    """Retrieve chunks through independently selectable retrieval stages."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        rewriter: QueryRewriter | None = None,
        *,
        dense_enabled: bool = True,
        bm25_enabled: bool = True,
        hybrid_enabled: bool = True,
        rerank_enabled: bool = False,
        rewrite_enabled: bool = False,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        """Build retrieval indexes and retain toggleable stage dependencies."""
        if not dense_enabled and not bm25_enabled:
            raise ValueError("At least one of dense or BM25 retrieval must be enabled")
        if dense_enabled and embedder is None:
            raise ValueError("Dense retrieval requires an embedder")
        if rerank_enabled and reranker is None:
            raise ValueError("Reranking is enabled but no reranker was provided")
        self.chunks = list(chunks)
        self.embedder = embedder
        self.reranker = reranker
        self.rewriter = rewriter
        self.dense_enabled = dense_enabled
        self.bm25_enabled = bm25_enabled
        self.hybrid_enabled = hybrid_enabled
        self.rerank_enabled = rerank_enabled
        self.rewrite_enabled = rewrite_enabled
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        if dense_enabled:
            assert embedder is not None
            self._vectors = embedder.encode([chunk.text for chunk in self.chunks])
        else:
            self._vectors = []
        self._bm25 = (
            BM25Okapi([tokenize(chunk.text) for chunk in self.chunks]) if bm25_enabled else None
        )

    def search(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Search chunks and return scores, provenance, and stage timings."""
        timings: dict[str, float] = {}
        rewritten_query = query
        started = time.perf_counter()
        if self.rewrite_enabled:
            if self.rewriter is None:
                raise ValueError("Query rewriting is enabled but no rewriter was provided")
            rewritten_query = self.rewriter.rewrite(query)
        timings["rewrite"] = time.perf_counter() - started
        candidate_k = min(max(self.candidate_k, top_k), len(self.chunks))
        ranks: dict[str, list[tuple[int, float]]] = {}

        if self.dense_enabled:
            started = time.perf_counter()
            assert self.embedder is not None
            query_vector = self.embedder.encode([rewritten_query])[0]
            dense_scores = [
                sum(a * b for a, b in zip(query_vector, vector, strict=True))
                for vector in self._vectors
            ]
            order = sorted(
                range(len(self.chunks)), key=lambda index: dense_scores[index], reverse=True
            )
            ranks["dense"] = [(idx, dense_scores[idx]) for idx in order[:candidate_k]]
            timings["dense"] = time.perf_counter() - started

        if self.bm25_enabled:
            started = time.perf_counter()
            assert self._bm25 is not None
            sparse_scores = [
                float(score) for score in self._bm25.get_scores(tokenize(rewritten_query))
            ]
            order = sorted(
                range(len(self.chunks)), key=lambda index: sparse_scores[index], reverse=True
            )
            ranks["bm25"] = [(idx, sparse_scores[idx]) for idx in order[:candidate_k]]
            timings["bm25"] = time.perf_counter() - started

        started = time.perf_counter()
        if self.hybrid_enabled and len(ranks) > 1:
            fused: dict[int, float] = {}
            scores_by_stage: dict[int, dict[str, float]] = {}
            for stage, stage_ranks in ranks.items():
                for rank, (index, score) in enumerate(stage_ranks, 1):
                    fused[index] = fused.get(index, 0.0) + 1.0 / (self.rrf_k + rank)
                    scores_by_stage.setdefault(index, {})[stage] = score
            order = sorted(fused, key=fused.__getitem__, reverse=True)[:candidate_k]
        else:
            stage, stage_ranks = next(iter(ranks.items()))
            fused = {index: score for index, score in stage_ranks}
            scores_by_stage = {index: {stage: score} for index, score in stage_ranks}
            order = [index for index, _ in stage_ranks[:candidate_k]]
        timings["fusion"] = time.perf_counter() - started

        scored = [
            ScoredChunk(self.chunks[index], fused[index], scores_by_stage[index]) for index in order
        ]
        if self.rerank_enabled:
            started = time.perf_counter()
            assert self.reranker is not None
            rerank_scores = self.reranker.score(
                rewritten_query, [item.chunk.text for item in scored]
            )
            if len(rerank_scores) != len(scored):
                raise ValueError("Reranker returned a different number of scores than documents")
            scored = [
                ScoredChunk(item.chunk, float(score), {**item.stage_scores, "rerank": float(score)})
                for item, score in zip(scored, rerank_scores, strict=True)
            ]
            scored.sort(key=lambda item: item.score, reverse=True)
            timings["rerank"] = time.perf_counter() - started
        timings["retrieve"] = sum(value for key, value in timings.items() if key != "retrieve")
        return RetrievalResult(query, rewritten_query, scored[:top_k], timings)
