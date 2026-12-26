"""Offline rank replay and sensitivity analysis for hierarchical source RRF."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from docspilot.core.config import Settings
from docspilot.core.qdrant import create_qdrant_client
from docspilot.eval.corpus import indexed_corpus_content_fingerprint, load_pinned_corpus
from docspilot.eval.dataset import (
    DatasetHeaderV2,
    DatasetItemV2,
    load_dataset_header,
    load_versioned_split,
)
from docspilot.eval.ledger import replay
from docspilot.eval.retrieval_eval import (
    REPORT_LABEL,
    _history_rejected_ids,
    _verify_index_matches_corpus,
    evaluate_queries,
    select_evaluation_items,
    strict_evidence_match,
)
from docspilot.ingest.models import Chunk
from docspilot.retrieval.components import BasicQueryRewriter, SentenceTransformerEmbedder
from docspilot.retrieval.engine import tokenize
from docspilot.retrieval.models import RetrievalResult, ScoredChunk
from docspilot.retrieval.multisource import MultiSourceRetrievalService

DEPTHS = (10, 20, 50)
WITHIN_SOURCE_RRF_KS = (10, 30, 60)
CROSS_SOURCE_RRF_K = 60
TOP_K = 10
MAX_COMPONENT_DEPTH = max(DEPTHS)
ComponentRankings = dict[str, dict[str, dict[str, list[ScoredChunk]]]]


def rrf_merge(
    ranked_lists: list[list[ScoredChunk]], *, k: int, limit: int | None = None
) -> list[ScoredChunk]:
    """Merge ordered lists using one-based reciprocal ranks and stable tie order."""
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


def hierarchical_replay(
    components: dict[str, dict[str, list[ScoredChunk]]],
    source_order: tuple[str, ...],
    *,
    candidate_depth: int,
    within_source_k: int,
    cross_source_k: int = CROSS_SOURCE_RRF_K,
    top_k: int = TOP_K,
) -> tuple[list[ScoredChunk], dict[str, list[ScoredChunk]]]:
    """Replay production's within-source RRF, then cross-source RRF and final cut."""
    per_source: dict[str, list[ScoredChunk]] = {}
    for source in source_order:
        dense = components[source]["dense"][:candidate_depth]
        bm25 = components[source]["bm25"][:candidate_depth]
        per_source[source] = rrf_merge([dense, bm25], k=within_source_k, limit=candidate_depth)
    global_ranked = rrf_merge(
        [per_source[source] for source in source_order],
        k=cross_source_k,
    )
    return global_ranked[:top_k], per_source


def raw_global_dense_replay(
    components: dict[str, dict[str, list[ScoredChunk]]],
    source_order: tuple[str, ...],
    *,
    candidate_depth: int,
    top_k: int = TOP_K,
) -> list[ScoredChunk]:
    """Pool dense candidates across sources by their raw cosine scores."""
    dense = [
        scored
        for source in source_order
        for scored in components[source]["dense"][:candidate_depth]
    ]
    return sorted(dense, key=lambda item: item.score, reverse=True)[:top_k]


def raw_global_then_rrf_replay(
    components: dict[str, dict[str, list[ScoredChunk]]],
    source_order: tuple[str, ...],
    *,
    candidate_depth: int,
    rrf_k: int = CROSS_SOURCE_RRF_K,
    top_k: int = TOP_K,
) -> list[ScoredChunk]:
    """Raw-score pool each method across sources, then apply one global RRF."""
    global_dense = sorted(
        [item for source in source_order for item in components[source]["dense"][:candidate_depth]],
        key=lambda item: item.score,
        reverse=True,
    )
    global_bm25 = sorted(
        [item for source in source_order for item in components[source]["bm25"][:candidate_depth]],
        key=lambda item: item.score,
        reverse=True,
    )
    return rrf_merge([global_dense, global_bm25], k=rrf_k, limit=top_k)


def global_bm25_rankings(
    chunks: list[Chunk], queries: list[str], *, depth: int
) -> dict[str, list[ScoredChunk]]:
    """Build one shared BM25 index over all chunks and rank every query globally."""
    if depth < 1:
        raise ValueError("Global BM25 candidate depth must be positive")
    if not chunks:
        raise ValueError("Global BM25 corpus cannot be empty")
    ordered_chunks = sorted(chunks, key=lambda chunk: (chunk.source, chunk.id))
    bm25 = BM25Okapi([tokenize(chunk.text) for chunk in ordered_chunks])
    rankings: dict[str, list[ScoredChunk]] = {}
    for query in queries:
        scores = bm25.get_scores(tokenize(query))
        order = sorted(range(len(ordered_chunks)), key=lambda index: scores[index], reverse=True)
        rankings[query] = [
            ScoredChunk(
                ordered_chunks[index],
                float(scores[index]),
                {"bm25_global": float(scores[index])},
            )
            for index in order[:depth]
        ]
    return rankings


def global_rank_fusion(
    dense: list[ScoredChunk], bm25: list[ScoredChunk], *, k: int = 60, top_k: int = TOP_K
) -> list[ScoredChunk]:
    """Fuse globally ranked dense and shared-corpus BM25 candidates by one RRF."""
    return rrf_merge([dense, bm25], k=k, limit=top_k)


def run_unified_global_rrf_experiment(
    dataset_dir: Path,
    output_dir: Path,
    *,
    baseline_hybrid_path: Path,
    depth10_path: Path,
    candidate_depth: int = 20,
) -> dict[str, Any]:
    """Evaluate one shared-corpus BM25 and global dense/RRF experiment without index writes."""
    if candidate_depth < TOP_K:
        raise ValueError("Unified global experiment depth must be at least top_k")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite unified RRF output: {output_dir}")
    root = Path(__file__).resolve().parents[3]
    dataset_dir = dataset_dir.resolve()
    output_dir = output_dir.resolve()
    if (
        dataset_dir == output_dir
        or dataset_dir in output_dir.parents
        or output_dir in dataset_dir.parents
    ):
        raise ValueError("Unified RRF output must be outside the dataset directory")
    header = load_dataset_header(dataset_dir / "header.json")
    if not isinstance(header, DatasetHeaderV2):
        raise ValueError("Unified RRF evaluation requires a provisional schema-v2 dataset")
    records = load_versioned_split(dataset_dir, "tuning")
    if not isinstance(records, list):
        raise ValueError("Tuning split did not load as schema-v2 items")
    items = [item for item in records if isinstance(item, DatasetItemV2)]
    if len(items) != len(records):
        raise ValueError("Tuning split contains non-v2 items")
    corpus = load_pinned_corpus(
        dataset_dir / "corpus-pins.yaml", root / ".data" / "eval-corpora", fetch_missing=False
    )
    if corpus.corpus_version != header.corpus_version:
        raise ValueError("Loaded corpus version differs from the dataset header")
    if {source: pin.model_dump(mode="json") for source, pin in header.corpora.items()} != {
        source: pin.model_dump(mode="json") for source, pin in corpus.pins.items()
    }:
        raise ValueError("Loaded corpus pins differ from the dataset header")
    state = replay(dataset_dir / "ledger")
    historical_rejected = _history_rejected_ids(dataset_dir / "review_decisions.jsonl")
    ledger_rejected = {
        item_id for item_id, item_state in state.items.items() if item_state.status == "rejected"
    }
    selected, excluded = select_evaluation_items(
        items,
        corpus,
        historical_rejected_ids=historical_rejected,
        ledger_rejected_ids=ledger_rejected,
    )
    if len(selected) != 147:
        raise ValueError(f"Expected 147 diagnostic questions, found {len(selected)}")
    saved_baseline = _load_saved_results(baseline_hybrid_path, "hybrid")
    saved_depth10 = _load_saved_results(depth10_path, "hybrid")
    selected_ids = [item.id for item in selected]
    if any(list(saved) != selected_ids for saved in (saved_baseline, saved_depth10)):
        raise ValueError("Saved comparison reports do not match the selected question IDs/order")

    settings = Settings()
    local_settings = settings.model_copy(update={"qdrant_url": None})
    client = create_qdrant_client(local_settings, root / ".data" / "qdrant")
    try:
        embedder = SentenceTransformerEmbedder(settings.embedding_model, local_files_only=True)
        service = MultiSourceRetrievalService(
            client,
            root / "sources.yaml",
            strategy="heading",
            embedding_model=settings.embedding_model,
            embedder=embedder,
            rewriter=BasicQueryRewriter(),
            dense_enabled=True,
            bm25_enabled=False,
            hybrid_enabled=False,
            rerank_enabled=False,
            rewrite_enabled=False,
            candidate_k=candidate_depth,
            rrf_k=60,
        )
        indexes = _verify_index_matches_corpus(service, corpus, "heading")
        source_order = tuple(service.indexes)
        if set(source_order) != {"fastapi", "pydantic"}:
            raise ValueError("Unified RRF experiment requires both indexed sources")
        chunks_by_source = {source: index.chunks for source, index in service.indexes.items()}
        global_chunks = [chunk for source in source_order for chunk in chunks_by_source[source]]
        bm25_by_query = global_bm25_rankings(
            global_chunks, [item.question for item in selected], depth=candidate_depth
        )
        ranked_by_id: dict[str, list[ScoredChunk]] = {}
        for item in selected:
            dense_result = service.search(item.question, top_k=candidate_depth * len(source_order))
            per_source: dict[str, dict[str, list[ScoredChunk]]] = {}
            for source in source_order:
                hits = [hit for hit in dense_result.chunks if hit.chunk.source == source]
                if len(hits) < candidate_depth:
                    raise ValueError(
                        "Dense retrieval returned fewer than "
                        f"{candidate_depth} candidates for {source}"
                    )
                per_source[source] = {
                    "dense": [
                        ScoredChunk(
                            hit.chunk,
                            hit.stage_scores["dense"],
                            {"dense": hit.stage_scores["dense"]},
                        )
                        for hit in hits[:candidate_depth]
                    ],
                    "bm25": [],
                }
            global_dense = raw_global_dense_replay(
                per_source,
                source_order,
                candidate_depth=candidate_depth,
                top_k=candidate_depth,
            )
            ranked_by_id[item.id] = global_rank_fusion(
                global_dense, bm25_by_query[item.question], k=60, top_k=TOP_K
            )
    finally:
        client.close()

    chunks_by_source = {source: service.indexes[source].chunks for source in service.indexes}
    metrics = _query_metrics(selected, ranked_by_id, chunks_by_source)
    per_query = metrics["per_query"]
    hit_ids = _strict_hit_ids(per_query)
    baseline_hit_ids = _strict_hit_ids(list(saved_baseline.values()))
    depth10_hit_ids = _strict_hit_ids(list(saved_depth10.values()))
    page_hit_ids = _page_hit_ids(per_query)
    allocations = _source_allocation({query["id"]: query for query in per_query}, source_order)
    result_config = {
        "id": "unified_global_bm25_dense_rrf_d20_k60",
        "candidate_depth": candidate_depth,
        "within_source_rrf": "not used; both component lists are global",
        "global_bm25_corpus_chunks": len(global_chunks),
        "global_dense_candidate_depth_per_source": candidate_depth,
        "global_rrf_k": 60,
        "top_k": TOP_K,
        "metrics": {
            "overall": {
                "strict": metrics["strict"],
                "heuristic": metrics["heuristic"],
            },
            "by_source": {
                source: {
                    "queries": values["queries"],
                    "strict": values["strict"],
                    "heuristic": values["heuristic"],
                }
                for source, values in metrics["by_source"].items()
            },
            "page_hit_at_10": len(page_hit_ids),
        },
        "strict_hit_ids": sorted(hit_ids),
        "recovered_vs_depth20_hybrid": sorted(hit_ids - baseline_hit_ids),
        "lost_vs_depth20_hybrid": sorted(baseline_hit_ids - hit_ids),
        "recovered_vs_depth10_hybrid": sorted(hit_ids - depth10_hit_ids),
        "lost_vs_depth10_hybrid": sorted(depth10_hit_ids - hit_ids),
        "source_allocation_top10_per_query": allocations,
        "per_query": per_query,
    }
    report = {
        "label": REPORT_LABEL,
        "dataset_version": header.dataset_version,
        "schema_version": header.schema_version,
        "answerability_policy_version": header.answerability_policy_version,
        "corpus_version": corpus.corpus_version,
        "corpus_fingerprint": indexed_corpus_content_fingerprint(corpus),
        "query_count": len(selected),
        "source_counts": dict(sorted(Counter(item.source for item in selected).items())),
        "excluded_counts": excluded,
        "retrieval_config": {
            "strategy": "heading",
            "embedding_model": settings.embedding_model,
            "rerank_enabled": False,
            "rewrite_enabled": False,
            "candidate_depth": candidate_depth,
            "dense_global_merge": "raw cosine score over both source lists",
            "bm25_index": "one BM25Okapi over all source chunks; shared IDF and average length",
            "bm25_source_order": list(source_order),
            "rrf_k": 60,
            "top_k": TOP_K,
            "index": indexes,
        },
        "comparison": {
            "depth20_hybrid_hit_count": len(baseline_hit_ids),
            "depth10_hybrid_hit_count": len(depth10_hit_ids),
            "unified_hit_count": len(hit_ids),
            "recovered_vs_depth20": len(hit_ids - baseline_hit_ids),
            "lost_vs_depth20": len(baseline_hit_ids - hit_ids),
            "recovered_vs_depth10": len(hit_ids - depth10_hit_ids),
            "lost_vs_depth10": len(depth10_hit_ids - hit_ids),
        },
        "config": result_config,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "results.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary = [
        f"# {REPORT_LABEL} — unified global BM25/dense RRF",
        "",
        f"- Questions: {len(selected)} (FastAPI 83, Pydantic 64).",
        f"- One shared BM25 pool: {len(global_chunks)} chunks.",
        "- Dense lists merged by raw cosine; one global RRF k=60; depth 20; top 10.",
        "- Existing indexes and vectors were read only; no Qdrant writes.",
        "",
        "| Mode | Strict Hit@10 | Recall@10 | MRR@10 | Page Hit@10 | Recovered | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Unified BM25 + global dense RRF | {len(hit_ids)}/147 | "
        f"{metrics['strict']['recall@10']:.4f} | {metrics['strict']['mrr@10']:.4f} | "
        f"{len(page_hit_ids)}/147 | {len(hit_ids - baseline_hit_ids)} | "
        f"{len(baseline_hit_ids - hit_ids)} |",
        "",
        "Per-library metrics and per-query source counts are in `results.json`.",
        "BM25 scores are global because a single BM25Okapi index was built over both libraries.",
    ]
    (output_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return report


def _capture_components(
    service: MultiSourceRetrievalService,
    items: list[DatasetItemV2],
    *,
    depth: int,
) -> tuple[ComponentRankings, tuple[str, ...]]:
    """Capture one dense and one BM25 top-depth list per source and query."""
    source_order = tuple(service.indexes)
    captured: ComponentRankings = {}
    old_flags = (service.dense_enabled, service.bm25_enabled, service.hybrid_enabled)
    try:
        for item in items:
            per_source: dict[str, dict[str, list[ScoredChunk]]] = {
                source: {"dense": [], "bm25": []} for source in source_order
            }
            service.dense_enabled = True
            service.bm25_enabled = False
            service.hybrid_enabled = False
            dense_result = service.search(item.question, top_k=depth * len(source_order))
            for source in source_order:
                hits = [hit for hit in dense_result.chunks if hit.chunk.source == source][:depth]
                for hit in hits:
                    score = hit.stage_scores.get("dense")
                    if score is None:
                        raise ValueError("Dense component score missing from retrieval result")
                    per_source[source]["dense"].append(
                        ScoredChunk(hit.chunk, score, {"dense": score})
                    )

            service.dense_enabled = False
            service.bm25_enabled = True
            service.hybrid_enabled = False
            bm25_result = service.search(item.question, top_k=depth * len(source_order))
            for source in source_order:
                hits = [hit for hit in bm25_result.chunks if hit.chunk.source == source][:depth]
                for hit in hits:
                    score = hit.stage_scores.get("bm25")
                    if score is None:
                        raise ValueError("BM25 component score missing from retrieval result")
                    per_source[source]["bm25"].append(
                        ScoredChunk(hit.chunk, score, {"bm25": score})
                    )
            if any(
                len(per_source[source][method]) < depth
                for source in source_order
                for method in ("dense", "bm25")
            ):
                raise ValueError(
                    "A source did not return the requested component depth "
                    f"{depth} for item {item.id}"
                )
            captured[item.id] = per_source
    finally:
        service.dense_enabled, service.bm25_enabled, service.hybrid_enabled = old_flags
    return captured, source_order


def _query_metrics(
    items: list[DatasetItemV2],
    ranked_by_id: dict[str, list[ScoredChunk]],
    chunks_by_source: dict[str, list[Chunk]],
) -> dict[str, Any]:
    """Evaluate replayed rankings using the existing strict and heuristic matchers."""
    if len({item.question for item in items}) != len(items):
        raise ValueError("Sensitivity replay requires unique question text")
    by_question = {item.question: ranked_by_id[item.id] for item in items}

    def search(query: str, _top_k: int) -> RetrievalResult:
        return RetrievalResult(query, query, by_question[query], {})

    evaluated = evaluate_queries(items, search, chunks_by_source=chunks_by_source, top_k=TOP_K)
    overall = evaluated["overall"]
    by_source = evaluated["by_source"]
    return {
        "query_count": len(items),
        "strict": {key: value for key, value in overall["strict"].items() if key != "mrr@1"},
        "heuristic": {key: value for key, value in overall["heuristic"].items() if key != "mrr@1"},
        "by_source": {
            source: {
                "queries": values["queries"],
                "strict": {key: value for key, value in values["strict"].items() if key != "mrr@1"},
                "heuristic": {
                    key: value for key, value in values["heuristic"].items() if key != "mrr@1"
                },
            }
            for source, values in by_source.items()
        },
        "per_query": evaluated["per_query"],
    }


def _page_hit_ids(per_query: list[dict[str, Any]]) -> set[str]:
    """Return questions with any top-ten hit from a gold source and URL."""
    return {
        query["id"]
        for query in per_query
        if any(
            (hit["source"], hit["url"]) == (evidence["source"], evidence["url"])
            for hit in query["retrieved"]
            for evidence in query["gold_evidence"]
        )
    }


def _strict_hit_ids(per_query: list[dict[str, Any]]) -> set[str]:
    """Return strict top-ten hit IDs."""
    return {query["id"] for query in per_query if query["metrics"]["strict"]["10"]["hit"]}


def _miss_category(query: dict[str, Any]) -> str:
    """Classify a miss from saved quote-fit and source/URL observations only."""
    fitting = [
        evidence for evidence in query["gold_evidence"] if evidence["fits_single_index_chunk"]
    ]
    if not fitting:
        return "quote_fit_limit"
    if any(
        (hit["source"], hit["url"]) == (evidence["source"], evidence["url"])
        for hit in query["retrieved"]
        for evidence in fitting
    ):
        return "gold_page_present_exact_evidence_absent"
    return "gold_page_absent"


def _make_config(
    config_id: str,
    label: str,
    items: list[DatasetItemV2],
    ranked_by_id: dict[str, list[ScoredChunk]],
    chunks_by_source: dict[str, list[Chunk]],
    baseline_hit_ids: set[str],
) -> dict[str, Any]:
    """Build metric, page-hit and paired strict-hit accounting for a configuration."""
    metrics = _query_metrics(items, ranked_by_id, chunks_by_source)
    hit_ids = _strict_hit_ids(metrics["per_query"])
    item_ids = {item.id for item in items}
    recovered = sorted((item_ids - baseline_hit_ids) & hit_ids)
    lost = sorted(baseline_hit_ids - hit_ids)
    page_ids = _page_hit_ids(metrics["per_query"])
    misses = Counter(
        _miss_category(query) for query in metrics["per_query"] if query["id"] not in hit_ids
    )
    return {
        "id": config_id,
        "label": label,
        "metrics": {key: value for key, value in metrics.items() if key != "per_query"},
        "strict_hit_ids": sorted(hit_ids),
        "page_hit_at_10": len(page_ids),
        "strict_misses_at_10": len(items) - len(hit_ids),
        "miss_categories": dict(sorted(misses.items())),
        "recovered_vs_current_hybrid": recovered,
        "lost_vs_current_hybrid": lost,
        "net_strict_hits_vs_current_hybrid": len(recovered) - len(lost),
        "per_query": metrics["per_query"],
    }


def _component_artifact(
    items: list[DatasetItemV2], components: ComponentRankings
) -> list[dict[str, Any]]:
    """Serialize the captured raw component ranks and chunk provenance."""
    output = []
    for item in items:
        sources: dict[str, Any] = {}
        for source, methods in components[item.id].items():
            sources[source] = {
                method: [
                    {
                        "rank": rank,
                        "chunk_id": hit.chunk.id,
                        "score": hit.score,
                        "source": hit.chunk.source,
                        "url": hit.chunk.url,
                        "heading_path": list(hit.chunk.heading_path),
                    }
                    for rank, hit in enumerate(ranked, start=1)
                ]
                for method, ranked in methods.items()
            }
        output.append({"id": item.id, "question": item.question, "sources": sources})
    return output


def _displaced_trace(
    items: list[DatasetItemV2],
    components: ComponentRankings,
    source_order: tuple[str, ...],
    chunks_by_source: dict[str, list[Chunk]],
    baseline_hybrid: dict[str, dict[str, Any]],
    bm25_saved: dict[str, dict[str, Any]],
    dense_saved: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Trace the current 24 individual-success/hybrid-miss evidence candidates."""
    displaced_ids = {
        item_id
        for item_id, hybrid in baseline_hybrid.items()
        if not hybrid["metrics"]["strict"]["10"]["hit"]
        and (
            bm25_saved[item_id]["metrics"]["strict"]["10"]["hit"]
            or dense_saved[item_id]["metrics"]["strict"]["10"]["hit"]
        )
    }
    traces: list[dict[str, Any]] = []
    for item in items:
        if item.id not in displaced_ids:
            continue
        matching_chunks = [
            chunk
            for evidence in item.gold_evidence
            for chunk in chunks_by_source.get(evidence.source, [])
            if strict_evidence_match(chunk, evidence)
        ]
        matching_ids = {chunk.id for chunk in matching_chunks}
        per_source = components[item.id]
        comp_ranks = {
            source: {
                method: next(
                    (
                        rank
                        for rank, hit in enumerate(per_source[source][method], start=1)
                        if hit.chunk.id in matching_ids
                    ),
                    None,
                )
                for method in ("dense", "bm25")
            }
            for source in source_order
        }
        _, local = hierarchical_replay(
            per_source,
            source_order,
            candidate_depth=20,
            within_source_k=60,
            cross_source_k=CROSS_SOURCE_RRF_K,
            top_k=TOP_K,
        )
        local_ranks = {
            source: next(
                (
                    rank
                    for rank, hit in enumerate(local[source], start=1)
                    if hit.chunk.id in matching_ids
                ),
                None,
            )
            for source in source_order
        }
        full_global = rrf_merge([local[source] for source in source_order], k=CROSS_SOURCE_RRF_K)
        global_rank = next(
            (rank for rank, hit in enumerate(full_global, start=1) if hit.chunk.id in matching_ids),
            None,
        )
        raw_present = any(
            rank is not None
            for method_ranks in comp_ranks.values()
            for rank in method_ranks.values()
        )
        local_present = any(rank is not None for rank in local_ranks.values())
        if local_present and global_rank is not None and global_rank > TOP_K:
            stage = "cross_source_top10_truncation"
        elif raw_present and not local_present:
            stage = "within_source_fusion_or_candidate_depth_truncation"
        elif not raw_present:
            stage = "not_in_depth20_component_pool"
        else:
            stage = "unexpected_replay_state"
        traces.append(
            {
                "id": item.id,
                "question": item.question,
                "successful_individual_methods": [
                    method
                    for method, saved in (("bm25", bm25_saved), ("dense", dense_saved))
                    if saved[item.id]["metrics"]["strict"]["10"]["hit"]
                ],
                "matching_evidence_chunk_ids": sorted(matching_ids),
                "component_ranks_within_source": comp_ranks,
                "within_source_fused_ranks": local_ranks,
                "cross_source_fused_rank": global_rank,
                "stage_observation": stage,
            }
        )
    return traces


def _load_saved_results(path: Path, expected_mode: str) -> dict[str, dict[str, Any]]:
    """Load and validate a saved M4B.2 report for paired comparison."""
    report = json.loads(path.read_text(encoding="utf-8"))
    config = report.get("retrieval_config", {})
    if config.get("retrieval_mode") != expected_mode:
        raise ValueError(f"Saved report {path} is not a {expected_mode} result")
    return {query["id"]: query for query in report["per_query"]}


def _source_allocation(
    saved_results: dict[str, dict[str, Any]], source_order: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Count the two configured sources in each saved top-ten ranking."""
    return [
        {
            "id": item_id,
            **{
                source: sum(hit["source"] == source for hit in query["retrieved"][:TOP_K])
                for source in source_order
            },
        }
        for item_id, query in saved_results.items()
    ]


def _format_summary(report: dict[str, Any]) -> str:
    """Render the nine configurations and auxiliary replays as Markdown."""
    allocations = report["saved_top10_source_allocation"]
    allocation_counts = {
        mode: dict(sorted(Counter(f"{row['fastapi']}/{row['pydantic']}" for row in rows).items()))
        for mode, rows in allocations.items()
    }
    lines = [
        f"# {REPORT_LABEL} — M4B.3 RRF sensitivity",
        "",
        f"- Questions: {report['query_count']}; FastAPI {report['source_counts']['fastapi']}; "
        f"Pydantic {report['source_counts']['pydantic']}",
        f"- Exact replay: {report['baseline_replay']['exact_match_count']}/"
        f"{report['query_count']} ordered top-ten rankings matched the saved hybrid report.",
        "- Cross-source RRF is fixed at k=60. Candidate depth applies before and after "
        "within-source fusion.",
        "- Offline replay timings are not end-to-end retrieval latency.",
        f"- Saved M4B.2 top-ten source allocation (FastAPI/Pydantic query counts): "
        f"{allocation_counts}.",
        "",
        "| Depth | Within-source k | Strict hit@10 | Strict recall@10 | Strict MRR@10 | "
        "Heuristic hit@10 | Page hit@10 | Recovered | Lost | Net |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for config in report["sensitivity_grid"]:
        metrics = config["metrics"]
        lines.append(
            f"| {config['candidate_depth']} | {config['within_source_rrf_k']} | "
            f"{metrics['strict']['hit_rate@10']:.4f} | {metrics['strict']['recall@10']:.4f} | "
            f"{metrics['strict']['mrr@10']:.4f} | "
            f"{metrics['heuristic']['hit_rate@10']:.4f} | "
            f"{config['page_hit_at_10']}/{report['query_count']} | "
            f"{len(config['recovered_vs_current_hybrid'])} | "
            f"{len(config['lost_vs_current_hybrid'])} | "
            f"{config['net_strict_hits_vs_current_hybrid']} |"
        )
    lines.extend(
        [
            "",
            "## Additional depth-20, k-60 replays",
            "",
            "| Replay | Strict hit@10 | Strict recall@10 | Strict MRR@10 | "
            "Heuristic hit@10 | Page hit@10 | Recovered | Lost | Net |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for config in report["additional_replays"]:
        metrics = config["metrics"]
        lines.append(
            f"| {config['id']} | {metrics['strict']['hit_rate@10']:.4f} | "
            f"{metrics['strict']['recall@10']:.4f} | {metrics['strict']['mrr@10']:.4f} | "
            f"{metrics['heuristic']['hit_rate@10']:.4f} | "
            f"{config['page_hit_at_10']}/{report['query_count']} | "
            f"{len(config['recovered_vs_current_hybrid'])} | "
            f"{len(config['lost_vs_current_hybrid'])} | "
            f"{config['net_strict_hits_vs_current_hybrid']} |"
        )
    lines.extend(
        [
            "",
            "## Displaced-hit stages",
            "",
            f"The 24 individual-success/hybrid-miss queries were traced: "
            f"{report['displacement_stage_counts']}.",
            "This identifies rank/pool mechanics only; lexical evidence matches do not prove "
            "semantic answer correctness.",
            "",
            "## Quote fit and limitations",
            "",
            f"- Gold quotes: {report['quote_fit']['gold_quotes_total']}; not fitting one "
            "indexed chunk: "
            f"{report['quote_fit']['quotes_not_contained_in_any_single_index_chunk']}.",
            "- BM25 scores are pooled across separate indexes only in the explicitly labeled "
            "raw-global auxiliary replay and are not strictly comparable.",
            "- The parameter grid is tuned on these same 147 diagnostic questions and does not "
            "establish generalization.",
            "",
        ]
    )
    return "\n".join(lines)


def run_rrf_sensitivity(
    dataset_dir: Path,
    output_dir: Path,
    *,
    baseline_hybrid_path: Path,
    saved_bm25_path: Path,
    saved_dense_path: Path,
) -> dict[str, Any]:
    """Capture component ranks once, validate exact replay, and evaluate the sweep."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite RRF sensitivity output: {output_dir}")
    root = Path(__file__).resolve().parents[3]
    dataset_dir = dataset_dir.resolve()
    output_dir = output_dir.resolve()
    if (
        dataset_dir == output_dir
        or dataset_dir in output_dir.parents
        or output_dir in dataset_dir.parents
    ):
        raise ValueError("Sensitivity output must be outside the dataset directory")
    header = load_dataset_header(dataset_dir / "header.json")
    if not isinstance(header, DatasetHeaderV2):
        raise ValueError("RRF sensitivity requires a provisional schema-v2 dataset")
    records = load_versioned_split(dataset_dir, "tuning")
    if not isinstance(records, list):
        raise ValueError("Tuning split did not load as schema-v2 items")
    items = [item for item in records if isinstance(item, DatasetItemV2)]
    if len(items) != len(records):
        raise ValueError("Tuning split contains non-v2 items")
    corpus = load_pinned_corpus(
        dataset_dir / "corpus-pins.yaml", root / ".data" / "eval-corpora", fetch_missing=False
    )
    if corpus.corpus_version != header.corpus_version:
        raise ValueError("Loaded pinned corpus version differs from the dataset header")
    if {source: pin.model_dump(mode="json") for source, pin in header.corpora.items()} != {
        source: pin.model_dump(mode="json") for source, pin in corpus.pins.items()
    }:
        raise ValueError("Loaded corpus pins differ from the dataset header")
    ledger_state = replay(dataset_dir / "ledger")
    historical_rejected = _history_rejected_ids(dataset_dir / "review_decisions.jsonl")
    ledger_rejected = {
        item_id
        for item_id, item_state in ledger_state.items.items()
        if item_state.status == "rejected"
    }
    selected, excluded = select_evaluation_items(
        items,
        corpus,
        historical_rejected_ids=historical_rejected,
        ledger_rejected_ids=ledger_rejected,
    )
    if len(selected) != 147:
        raise ValueError(f"Expected the unchanged 147-item diagnostic pool; found {len(selected)}")

    saved_hybrid = _load_saved_results(baseline_hybrid_path, "hybrid")
    saved_bm25 = _load_saved_results(saved_bm25_path, "bm25")
    saved_dense = _load_saved_results(saved_dense_path, "dense")
    selected_ids = [item.id for item in selected]
    if any(list(saved) != selected_ids for saved in (saved_hybrid, saved_bm25, saved_dense)):
        raise ValueError("Saved M4B.2 report question order or IDs differ from the current pool")
    for saved in (saved_hybrid, saved_bm25, saved_dense):
        for item in selected:
            query = saved[item.id]
            if query["question"] != item.question or query["gold_evidence"] != [
                {
                    "source": evidence.source,
                    "url": evidence.url,
                    "heading_path": evidence.heading_path,
                    "quote": evidence.quote,
                    "fits_single_index_chunk": query["gold_evidence"][index][
                        "fits_single_index_chunk"
                    ],
                }
                for index, evidence in enumerate(item.gold_evidence)
            ]:
                raise ValueError(f"Saved report evidence differs for item {item.id}")

    settings = Settings()
    local_settings = settings.model_copy(update={"qdrant_url": None})
    client = create_qdrant_client(local_settings, root / ".data" / "qdrant")
    try:
        embedder = SentenceTransformerEmbedder(settings.embedding_model, local_files_only=True)
        service = MultiSourceRetrievalService(
            client,
            root / "sources.yaml",
            strategy="heading",
            embedding_model=settings.embedding_model,
            embedder=embedder,
            rewriter=BasicQueryRewriter(),
            dense_enabled=True,
            bm25_enabled=True,
            hybrid_enabled=True,
            rerank_enabled=False,
            rewrite_enabled=False,
            candidate_k=20,
            rrf_k=CROSS_SOURCE_RRF_K,
        )
        indexes = _verify_index_matches_corpus(service, corpus, "heading")
        chunks_by_source = {source: index.chunks for source, index in service.indexes.items()}
        if len(service.indexes) != 2:
            raise ValueError("Sensitivity replay expects the two configured indexed sources")
        components, source_order = _capture_components(service, selected, depth=MAX_COMPONENT_DEPTH)
    finally:
        client.close()

    baseline_order = {
        item_id: [hit["chunk_id"] for hit in saved_hybrid[item_id]["retrieved"]]
        for item_id in selected_ids
    }
    baseline_hybrid_hits = {
        item_id
        for item_id, query in saved_hybrid.items()
        if query["metrics"]["strict"]["10"]["hit"]
    }
    grid: list[dict[str, Any]] = []
    replay_start = time.perf_counter()
    for depth in DEPTHS:
        for within_k in WITHIN_SOURCE_RRF_KS:
            ranked = {
                item.id: hierarchical_replay(
                    components[item.id],
                    source_order,
                    candidate_depth=depth,
                    within_source_k=within_k,
                    cross_source_k=CROSS_SOURCE_RRF_K,
                )[0]
                for item in selected
            }
            config_id = f"hierarchical_d{depth}_within_k{within_k}_cross_k60"
            config = _make_config(
                config_id,
                f"depth={depth}, within-k={within_k}, cross-k=60",
                selected,
                ranked,
                chunks_by_source,
                baseline_hybrid_hits,
            )
            config["candidate_depth"] = depth
            config["within_source_rrf_k"] = within_k
            config["cross_source_rrf_k"] = CROSS_SOURCE_RRF_K
            grid.append(config)

    d20k60 = next(
        config
        for config in grid
        if config["candidate_depth"] == 20 and config["within_source_rrf_k"] == 60
    )
    replayed_hybrid = {
        query["id"]: [hit["chunk_id"] for hit in query["retrieved"]]
        for query in d20k60["per_query"]
    }
    exact_count = sum(
        replayed_hybrid[item_id] == baseline_order[item_id] for item_id in selected_ids
    )
    if exact_count != len(selected):
        examples = [
            item_id
            for item_id in selected_ids
            if replayed_hybrid[item_id] != baseline_order[item_id]
        ][:10]
        raise ValueError(
            f"Exact hierarchical replay failed: {exact_count}/{len(selected)} ordered rankings; "
            f"first mismatches: {examples}"
        )

    raw_global_rrf = {
        item.id: raw_global_then_rrf_replay(
            components[item.id], source_order, candidate_depth=20, rrf_k=60
        )
        for item in selected
    }
    raw_global_dense = {
        item.id: raw_global_dense_replay(components[item.id], source_order, candidate_depth=20)
        for item in selected
    }
    alternatives = [
        _make_config(
            "raw_global_component_lists_then_rrf_d20_k60",
            "Depth 20 raw-score global dense/BM25 lists, then one RRF k=60",
            selected,
            raw_global_rrf,
            chunks_by_source,
            baseline_hybrid_hits,
        ),
        _make_config(
            "raw_global_dense_d20",
            "Depth 20 dense lists globally merged by raw cosine",
            selected,
            raw_global_dense,
            chunks_by_source,
            baseline_hybrid_hits,
        ),
    ]

    trace = _displaced_trace(
        selected,
        components,
        source_order,
        chunks_by_source,
        saved_hybrid,
        saved_bm25,
        saved_dense,
    )
    if len(trace) != 24:
        raise ValueError(f"Expected to trace 24 displaced queries; found {len(trace)}")
    displacement_counts = dict(sorted(Counter(row["stage_observation"] for row in trace).items()))
    source_counts = dict(sorted(Counter(item.source for item in selected).items()))
    all_quotes = sum(len(item.gold_evidence) for item in selected)
    unfit_count = sum(
        1
        for query in d20k60["per_query"]
        for evidence in query["gold_evidence"]
        if not evidence["fits_single_index_chunk"]
    )
    report = {
        "label": REPORT_LABEL,
        "dataset_version": header.dataset_version,
        "schema_version": header.schema_version,
        "answerability_policy_version": header.answerability_policy_version,
        "split": "tuning",
        "query_count": len(selected),
        "source_counts": source_counts,
        "excluded_counts": excluded,
        "corpus_version": corpus.corpus_version,
        "corpus_fingerprint": indexed_corpus_content_fingerprint(corpus),
        "component_depth_captured_per_source": MAX_COMPONENT_DEPTH,
        "source_order": list(source_order),
        "cross_source_rrf_k": CROSS_SOURCE_RRF_K,
        "top_k": TOP_K,
        "retrieval_config": {
            "strategy": "heading",
            "embedding_model": settings.embedding_model,
            "rerank_enabled": False,
            "rewrite_enabled": False,
            "dense_component_queries_per_question": 1,
            "bm25_component_queries_per_question": 1,
            "cross_source_fusion": "RRF across source-local component rankings",
            "index": indexes,
        },
        "baseline_replay": {
            "saved_report": str(baseline_hybrid_path),
            "candidate_depth": 20,
            "within_source_rrf_k": 60,
            "cross_source_rrf_k": 60,
            "exact_match_count": exact_count,
        },
        "saved_top10_source_allocation": {
            "bm25": _source_allocation(saved_bm25, source_order),
            "dense": _source_allocation(saved_dense, source_order),
            "hybrid": _source_allocation(saved_hybrid, source_order),
        },
        "sensitivity_grid": grid,
        "additional_replays": alternatives,
        "displaced_hits": trace,
        "displacement_stage_counts": displacement_counts,
        "quote_fit": {
            "gold_quotes_total": all_quotes,
            "quotes_not_contained_in_any_single_index_chunk": unfit_count,
        },
        "offline_replay_seconds": time.perf_counter() - replay_start,
    }
    # The details below are useful to audit the component artifact without gold hints in retrieval.
    component_records = _component_artifact(selected, components)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "component_rankings.json").write_text(
        json.dumps(component_records, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "results.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.md").write_text(_format_summary(report), encoding="utf-8")
    return report
