"""Reproducible tuning-only retrieval measurements over a pinned local corpus."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, cast
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from docspilot.core.config import Settings
from docspilot.core.qdrant import create_qdrant_client
from docspilot.eval.corpus import (
    PinnedCorpus,
    indexed_corpus_content_fingerprint,
    load_pinned_corpus,
)
from docspilot.eval.dataset import (
    DatasetHeaderV2,
    DatasetItemV2,
    GoldEvidence,
    load_dataset_header,
    load_versioned_split,
    overlaps_evidence,
)
from docspilot.eval.ledger import replay
from docspilot.ingest.indexer import make_chunks
from docspilot.ingest.models import Chunk, Document
from docspilot.retrieval.components import BasicQueryRewriter, Embedder, SentenceTransformerEmbedder
from docspilot.retrieval.fusion import FusionStrategy
from docspilot.retrieval.models import RetrievalResult, ScoredChunk
from docspilot.retrieval.multisource import MultiSourceRetrievalService

REPORT_LABEL = "EXPLORATORY - NOT FINAL BENCHMARK RESULTS"
METRIC_CUTOFFS = (1, 3, 5, 10)
MANDATORY_EXCLUSION_ID = "9c3c8721ccc37b35b4dc"


class EvaluationRecord(Protocol):
    """Fields required by retrieval-only evaluation, without answerability labels."""

    id: str
    question: str
    source: str
    gold_evidence: list[GoldEvidence]


class QuestionFileEntry(BaseModel):
    """One user-supplied question with legacy or multiple exact page quotes."""

    model_config = ConfigDict(extra="forbid")

    library: str = Field(min_length=1)
    question: str = Field(min_length=1)
    page_url: str = Field(min_length=1)
    exact_quote: str | None = Field(default=None, min_length=1)
    exact_quotes: list[str] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_quote_representation(self) -> QuestionFileEntry:
        """Require exactly one quote representation and distinct list entries."""
        if (self.exact_quote is None) == (self.exact_quotes is None):
            raise ValueError("provide either exact_quote or exact_quotes, but not both")
        if self.exact_quotes is not None and len(set(self.exact_quotes)) != len(self.exact_quotes):
            raise ValueError("exact_quotes must not contain duplicate passages")
        return self

    @property
    def quotes(self) -> list[str]:
        """Return the validated passage list for either supported input shape."""
        return self.exact_quotes if self.exact_quotes is not None else [cast(str, self.exact_quote)]


@dataclass(frozen=True)
class FileEvaluationRecord:
    """Validated in-memory question-file record with no fabricated labels."""

    id: str
    question: str
    source: str
    gold_evidence: list[GoldEvidence]


class QuestionFileValidationError(ValueError):
    """Raised before retrieval when any separate question-file row is invalid."""

    def __init__(self, issues: list[dict[str, str]]) -> None:
        self.issues = issues
        details = "; ".join(f"line {item['line']}: {item['reason']}" for item in issues)
        super().__init__(f"Question file validation failed; retrieval was not run: {details}")


def load_question_file(path: Path, corpus: PinnedCorpus) -> list[FileEvaluationRecord]:
    """Validate every external evidence quote against the pinned local corpus."""
    records: list[FileEvaluationRecord] = []
    issues: list[dict[str, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = QuestionFileEntry.model_validate_json(line)
        except ValidationError:
            issues.append({"line": str(line_number), "reason": "invalid question row schema"})
            continue
        if entry.library not in corpus.pins:
            issues.append({"line": str(line_number), "reason": "unknown library"})
            continue
        page_text = corpus.documents.get((entry.library, entry.page_url))
        if page_text is None:
            issues.append(
                {"line": str(line_number), "reason": "page URL is absent from pinned corpus"}
            )
            continue
        quotes = entry.quotes
        invalid_quote = False
        for quote_index, quote in enumerate(quotes, start=1):
            if quote not in page_text:
                reason = "exact quote is absent from pinned page"
                if entry.exact_quotes is not None:
                    reason = f"exact quote {quote_index} is absent from pinned page"
                issues.append({"line": str(line_number), "reason": reason})
                invalid_quote = True
        if invalid_quote:
            continue
        records.append(
            FileEvaluationRecord(
                id=f"question-file-{line_number:06d}",
                question=entry.question,
                source=entry.library,
                gold_evidence=[
                    GoldEvidence(
                        source=entry.library,
                        url=entry.page_url,
                        heading_path=[],
                        quote=quote,
                    )
                    for quote in quotes
                ],
            )
        )
    if issues:
        raise QuestionFileValidationError(issues)
    if not records:
        raise ValueError("Question file contains no valid non-empty rows")
    return records


def _sha256(path: Path) -> str:
    """Hash a file's exact bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _history_rejected_ids(path: Path) -> set[str]:
    """Return IDs whose latest historical v1 decision is reject."""
    if not path.is_file():
        return set()
    latest: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Malformed historical decision at {path}:{line_number}") from error
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ValueError(f"Invalid historical decision at {path}:{line_number}")
        action = record.get("action")
        if action not in {"accepted", "edited", "rejected", "skip"}:
            raise ValueError(f"Unknown historical decision action at {path}:{line_number}")
        latest[record["id"]] = str(action)
    return {item_id for item_id, action in latest.items() if action == "rejected"}


def _evidence_resolves(item: DatasetItemV2, corpus: PinnedCorpus) -> bool:
    """Require every gold URL and verbatim quote to resolve in the local corpus."""
    return bool(item.gold_evidence) and all(
        (evidence.source, evidence.url) in corpus.documents
        and bool(evidence.quote)
        and evidence.quote in corpus.documents[(evidence.source, evidence.url)]
        for evidence in item.gold_evidence
    )


def select_evaluation_items(
    items: Iterable[DatasetItemV2],
    corpus: PinnedCorpus,
    *,
    historical_rejected_ids: set[str],
    ledger_rejected_ids: set[str],
) -> tuple[list[DatasetItemV2], dict[str, int]]:
    """Select evidence-bearing tuning items and account for every exclusion once."""
    selected: list[DatasetItemV2] = []
    excluded: Counter[str] = Counter()
    rejected = historical_rejected_ids | ledger_rejected_ids
    for item in items:
        if item.id == MANDATORY_EXCLUSION_ID:
            excluded["mandatory_exclusion"] += 1
        elif item.id in rejected:
            excluded["historically_or_ledger_rejected"] += 1
        elif not item.gold_evidence:
            excluded["no_gold_evidence"] += 1
        elif not _evidence_resolves(item, corpus):
            excluded["invalid_or_unresolving_evidence"] += 1
        else:
            selected.append(item)
    return selected, dict(sorted(excluded.items()))


def strict_evidence_match(chunk: Chunk, evidence: GoldEvidence) -> bool:
    """Match a chunk only when its document matches and it contains the full quote."""
    return (
        chunk.source == evidence.source
        and chunk.url == evidence.url
        and bool(evidence.quote)
        and evidence.quote in chunk.text
    )


def _matched_ranks(
    results: list[ScoredChunk], item: EvaluationRecord, *, strict: bool
) -> dict[int, int]:
    """Return each gold evidence index's first matching rank in a retrieved list."""
    match = strict_evidence_match if strict else overlaps_evidence
    ranks: dict[int, int] = {}
    for rank, scored in enumerate(results, start=1):
        for evidence_index, evidence in enumerate(item.gold_evidence):
            if evidence_index not in ranks and match(scored.chunk, evidence):
                ranks[evidence_index] = rank
    return ranks


def _at_cutoff(ranks: dict[int, int], evidence_count: int, cutoff: int) -> dict[str, float | bool]:
    """Compute binary hit, evidence-span recall, and reciprocal rank at one cutoff."""
    matched = [rank for rank in ranks.values() if rank <= cutoff]
    first_rank = min(matched) if matched else None
    return {
        "hit": bool(matched),
        "recall": len(matched) / evidence_count,
        "mrr": 1.0 / first_rank if first_rank is not None else 0.0,
    }


def _percentile(values: list[float], percentile: float) -> float:
    """Return a deterministic nearest-rank percentile."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def _summarize_queries(
    queries: list[dict[str, Any]], *, source: str | None = None
) -> dict[str, Any]:
    """Aggregate strict and heuristic metrics over all or one source's queries."""
    selected = [query for query in queries if source is None or query["source"] == source]
    denominator = len(selected)
    metrics: dict[str, Any] = {"queries": denominator}
    for matcher in ("strict", "heuristic"):
        values: dict[str, Any] = {}
        for cutoff in METRIC_CUTOFFS:
            at_k = [query["metrics"][matcher][str(cutoff)] for query in selected]
            values[f"hit_rate@{cutoff}"] = (
                sum(bool(item["hit"]) for item in at_k) / denominator if denominator else 0.0
            )
            values[f"recall@{cutoff}"] = (
                sum(float(item["recall"]) for item in at_k) / denominator if denominator else 0.0
            )
            values[f"mrr@{cutoff}"] = (
                sum(float(item["mrr"]) for item in at_k) / denominator if denominator else 0.0
            )
        metrics[matcher] = values
    latency = [float(query["latency_ms"]) for query in selected]
    metrics["latency_ms"] = {
        "median": statistics.median(latency) if latency else 0.0,
        "p95": _percentile(latency, 0.95),
    }
    stage_names = sorted({name for query in selected for name in query["stage_timings_ms"]})
    metrics["stage_latency_ms_median"] = {
        name: statistics.median(
            [float(query["stage_timings_ms"].get(name, 0.0)) for query in selected]
        )
        for name in stage_names
    }
    return metrics


def evaluate_queries(
    items: Iterable[EvaluationRecord],
    search: Callable[[str, int], RetrievalResult],
    *,
    chunks_by_source: dict[str, list[Chunk]],
    top_k: int = 10,
) -> dict[str, Any]:
    """Measure strict and heuristic evidence-span retrieval and report quote fit limits."""
    if top_k < max(METRIC_CUTOFFS):
        raise ValueError("top_k must be at least 10 to report all configured retrieval cutoffs")
    per_query: list[dict[str, Any]] = []
    for item in items:
        started = time.perf_counter()
        retrieval = search(item.question, top_k)
        measured_ms = (time.perf_counter() - started) * 1000
        retrieved = retrieval.chunks[:top_k]
        strict_ranks = _matched_ranks(retrieved, item, strict=True)
        heuristic_ranks = _matched_ranks(retrieved, item, strict=False)
        strict_metrics = {
            str(cutoff): _at_cutoff(strict_ranks, len(item.gold_evidence), cutoff)
            for cutoff in METRIC_CUTOFFS
        }
        heuristic_metrics = {
            str(cutoff): _at_cutoff(heuristic_ranks, len(item.gold_evidence), cutoff)
            for cutoff in METRIC_CUTOFFS
        }
        quote_fits = [
            any(
                strict_evidence_match(chunk, evidence)
                for chunk in chunks_by_source.get(evidence.source, [])
            )
            for evidence in item.gold_evidence
        ]
        per_query.append(
            {
                "id": item.id,
                "question": item.question,
                "source": item.source,
                "gold_evidence": [
                    {
                        "source": evidence.source,
                        "url": evidence.url,
                        "heading_path": evidence.heading_path,
                        "quote": evidence.quote,
                        "fits_single_index_chunk": quote_fits[index],
                    }
                    for index, evidence in enumerate(item.gold_evidence)
                ],
                "strict_match_ranks_by_evidence": {
                    str(index): rank for index, rank in sorted(strict_ranks.items())
                },
                "heuristic_match_ranks_by_evidence": {
                    str(index): rank for index, rank in sorted(heuristic_ranks.items())
                },
                "metrics": {"strict": strict_metrics, "heuristic": heuristic_metrics},
                "latency_ms": measured_ms,
                "stage_timings_ms": {
                    name: seconds * 1000 for name, seconds in retrieval.timings.items()
                },
                "retrieved": [
                    {
                        "rank": rank,
                        "chunk_id": scored.chunk.id,
                        "source": scored.chunk.source,
                        "url": scored.chunk.url,
                        "heading_path": scored.chunk.heading_path,
                        "score": scored.score,
                    }
                    for rank, scored in enumerate(retrieved, start=1)
                ],
            }
        )

    disagreements: list[dict[str, Any]] = []
    for query in per_query:
        for cutoff in METRIC_CUTOFFS:
            strict = query["metrics"]["strict"][str(cutoff)]
            heuristic = query["metrics"]["heuristic"][str(cutoff)]
            if strict != heuristic:
                disagreements.append(
                    {
                        "id": query["id"],
                        "source": query["source"],
                        "question": query["question"],
                        "cutoff": cutoff,
                        "strict": strict,
                        "heuristic": heuristic,
                    }
                )

    strict_misses = sorted(
        (
            query
            for query in per_query
            if not query["metrics"]["strict"][str(max(METRIC_CUTOFFS))]["hit"]
        ),
        key=lambda query: query["id"],
    )[:20]
    all_quotes = [(item, evidence) for item in items for evidence in item.gold_evidence]
    unfit = [
        (item, evidence)
        for item, evidence in all_quotes
        if not any(
            strict_evidence_match(chunk, evidence)
            for chunk in chunks_by_source.get(evidence.source, [])
        )
    ]
    return {
        "query_count": len(per_query),
        "strict_misses_at_10_total": len(
            [query for query in per_query if not query["metrics"]["strict"]["10"]["hit"]]
        ),
        "strict_misses_at_10_saved": strict_misses,
        "strict_heuristic_disagreements": disagreements,
        "quote_fit": {
            "gold_quotes_total": len(all_quotes),
            "quotes_not_contained_in_any_single_index_chunk": len(unfit),
            "questions_with_at_least_one_unfit_quote": len({item.id for item, _ in unfit}),
            "unfit_by_source": dict(sorted(Counter(item.source for item, _ in unfit).items())),
        },
        "overall": _summarize_queries(per_query),
        "by_source": {
            source: _summarize_queries(per_query, source=source)
            for source in sorted({item.source for item in items})
        },
        "per_query": per_query,
    }


def _expected_chunk_ids(corpus: PinnedCorpus, strategy: str) -> dict[str, set[str]]:
    """Rebuild stable chunk identities from pinned local documents without embedding them."""
    documents: list[Document] = []
    for (source, url), text in sorted(corpus.documents.items()):
        relative = unquote(url.removeprefix(f"{corpus.pins[source].base_url}/"))
        title = PurePosixPath(relative).stem.replace("_", " ").replace("-", " ").title()
        pin = corpus.pins[source]
        documents.append(Document(source, url, pin.version, pin.license, title, text))
    return {
        source: {chunk.id for chunk in make_chunks(documents, strategy) if chunk.source == source}
        for source in corpus.pins
    }


def _compare_rankings(live_queries: list[dict[str, Any]], reference_path: Path) -> dict[str, Any]:
    """Compare live ordered top-ten IDs with either supported saved report layout."""
    reference_report = json.loads(reference_path.read_text(encoding="utf-8"))
    config = reference_report.get("config")
    reference_queries = config.get("per_query") if isinstance(config, dict) else None
    if not isinstance(reference_queries, list):
        reference_queries = reference_report.get("per_query")
    if not isinstance(reference_queries, list):
        raise ValueError(f"Reference report lacks saved per-query rankings: {reference_path}")
    if [item.get("id") for item in reference_queries] != [item["id"] for item in live_queries]:
        raise ValueError("Reference and live query IDs or order differ")
    for reference, live in zip(reference_queries, live_queries, strict=True):
        if (reference.get("question"), reference.get("gold_evidence")) != (
            live["question"],
            live["gold_evidence"],
        ):
            raise ValueError(f"Reference question or evidence differs for {live['id']}")
    ordered_matches = 0
    unordered_matches = 0
    changed_positions = 0
    changed_ids: list[str] = []
    reference_hits: set[str] = set()
    live_hits: set[str] = set()
    for reference, live in zip(reference_queries, live_queries, strict=True):
        old_ids = [item["chunk_id"] for item in reference["retrieved"][:10]]
        new_ids = [item["chunk_id"] for item in live["retrieved"][:10]]
        if old_ids == new_ids:
            ordered_matches += 1
        else:
            changed_ids.append(live["id"])
            changed_positions += sum(old != new for old, new in zip(old_ids, new_ids, strict=False))
        if set(old_ids) == set(new_ids):
            unordered_matches += 1
        if reference["metrics"]["strict"]["10"]["hit"]:
            reference_hits.add(reference["id"])
        if live["metrics"]["strict"]["10"]["hit"]:
            live_hits.add(live["id"])
    return {
        "reference_path": str(reference_path),
        "ordered_top10_matches": ordered_matches,
        "unordered_top10_matches": unordered_matches,
        "queries_with_ranked_candidate_differences": len(changed_ids),
        "changed_top10_positions": changed_positions,
        "ranking_difference_ids": changed_ids,
        "strict_hit_difference_ids": sorted(reference_hits ^ live_hits),
        "recovered_ids": sorted(live_hits - reference_hits),
        "lost_ids": sorted(reference_hits - live_hits),
    }


def _source_mix(per_query: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize source allocation directly from each saved top-ten ranking."""
    allocation: Counter[tuple[int, int]] = Counter()
    for query in per_query:
        hits = query["retrieved"][:10]
        allocation[
            (
                sum(hit["source"] == "fastapi" for hit in hits),
                sum(hit["source"] == "pydantic" for hit in hits),
            )
        ] += 1
    count = len(per_query)
    return {
        "queries": count,
        "distribution": [
            {"fastapi": fastapi, "pydantic": pydantic, "queries": queries}
            for (fastapi, pydantic), queries in sorted(allocation.items())
        ],
        "average_fastapi_chunks": (
            sum(fastapi * queries for (fastapi, _), queries in allocation.items()) / count
            if count
            else 0.0
        ),
        "average_pydantic_chunks": (
            sum(pydantic * queries for (_, pydantic), queries in allocation.items()) / count
            if count
            else 0.0
        ),
    }


def _verify_index_matches_corpus(
    service: MultiSourceRetrievalService, corpus: PinnedCorpus, strategy: str
) -> list[dict[str, Any]]:
    """Refuse missing or stale strategy collections before recording retrieval metrics."""
    if service.skipped_sources:
        details = "; ".join(
            f"{source}: {reason}" for source, reason in sorted(service.skipped_sources.items())
        )
        raise ValueError(f"All pinned sources must be indexed for evaluation ({details})")
    expected = _expected_chunk_ids(corpus, strategy)
    indexes: list[dict[str, Any]] = []
    for source in sorted(corpus.pins):
        index = service.indexes[source]
        actual_ids = set(index.chunks_by_id)
        if actual_ids != expected[source]:
            raise ValueError(
                f"Qdrant collection {index.collection!r} does not match the pinned {source} "
                f"corpus for strategy {strategy!r}; reindex from the pinned local corpus"
            )
        id_digest = hashlib.sha256("\n".join(sorted(actual_ids)).encode()).hexdigest()
        indexes.append(
            {
                "source": source,
                "collection": index.collection,
                "chunk_count": len(actual_ids),
                "chunk_id_sha256": id_digest,
                "dimension": service.dimensions[source],
                "embedding_model": service.embedding_model,
            }
        )
    return indexes


def _retrieval_mode_components(mode: str) -> tuple[bool, bool, bool]:
    """Return dense, BM25 and fusion switches for a supported retrieval mode."""
    mode_components = {
        "hybrid": (True, True, True),
        "bm25": (False, True, False),
        "dense": (True, False, False),
    }
    try:
        return mode_components[mode]
    except KeyError as error:
        raise ValueError(f"Unsupported retrieval mode: {mode!r}") from error


def _retrieval_mode_metadata(
    mode: str, embedding_model: str, fusion_strategy: FusionStrategy
) -> dict[str, Any]:
    """Describe component toggles and the explicitly selected cross-source strategy."""
    dense_enabled, bm25_enabled, hybrid_enabled = _retrieval_mode_components(mode)
    return {
        "retrieval_mode": mode,
        "embedding_model": embedding_model if dense_enabled else None,
        "dense_enabled": dense_enabled,
        "bm25_enabled": bm25_enabled,
        "hybrid_enabled": hybrid_enabled,
        "source_fusion_enabled": True,
        "fusion_strategy": fusion_strategy,
        "source_fusion_method": (
            "one_global_rrf" if fusion_strategy == "unified_global_rrf" else "rrf_across_sources"
        ),
    }


def _create_mode_embedder(embedding_model: str, *, dense_enabled: bool) -> Embedder | None:
    """Create the local embedder only for modes that execute dense retrieval."""
    if not dense_enabled:
        return None
    return SentenceTransformerEmbedder(embedding_model, local_files_only=True)


def _format_report(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary with saved misses and disagreements."""
    lines = [
        f"# {REPORT_LABEL}",
        "",
        f"- Commit: `{report['commit']}`",
        f"- Dataset: `{report['dataset']['dataset_version']}`",
        f"- Corpus fingerprint: `{report['corpus']['content_fingerprint']}`",
        f"- Retrieval mode: `{report['retrieval_config']['retrieval_mode']}`",
        f"- Fusion strategy: `{report['retrieval_config']['fusion_strategy']}`",
        f"- Per-source components: dense={report['retrieval_config']['dense_enabled']}, "
        f"BM25={report['retrieval_config']['bm25_enabled']}, "
        f"dense/BM25 RRF={report['retrieval_config']['hybrid_enabled']}",
        f"- Eligible denominator: **{report['query_count']}** {report['query_source']}",
        "- Primary metric: strict source/URL plus full verbatim quote inside one retrieved chunk.",
        "- Secondary metric: heuristic two-token overlap; not the primary result.",
        "",
        "## Overall metrics",
        "",
        "| Matcher | Cutoff | Hit rate | Evidence-span recall (macro) | MRR |",
        "|---|---:|---:|---:|---:|",
    ]
    for matcher, title in (("strict", "Strict"), ("heuristic", "Heuristic")):
        for cutoff in METRIC_CUTOFFS:
            values = report["overall"][matcher]
            lines.append(
                f"| {title} | {cutoff} | {values[f'hit_rate@{cutoff}']:.4f} | "
                f"{values[f'recall@{cutoff}']:.4f} | {values[f'mrr@{cutoff}']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Per-source metrics",
            "",
            "| Source | N | Strict hit@5 | Strict recall@5 | Strict MRR@10 | "
            "Heuristic hit@5 | Median ms | p95 ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for source, values in report["by_source"].items():
        lines.append(
            f"| {source} | {values['queries']} | {values['strict']['hit_rate@5']:.4f} | "
            f"{values['strict']['recall@5']:.4f} | {values['strict']['mrr@10']:.4f} | "
            f"{values['heuristic']['hit_rate@5']:.4f} | "
            f"{values['latency_ms']['median']:.2f} | {values['latency_ms']['p95']:.2f} |"
        )
    fit = report["quote_fit"]
    performance = report["live_performance"]
    lines.extend(
        [
            "",
            "## Quote fit and timing",
            "",
            f"- Gold quotes: {fit['gold_quotes_total']}",
            "- Quotes not contained in any single indexed chunk: "
            f"{fit['quotes_not_contained_in_any_single_index_chunk']} "
            f"({fit['unfit_by_source']})",
            "- Questions with at least one unfit quote: "
            f"{fit['questions_with_at_least_one_unfit_quote']}",
            "- Startup seconds (corpus load, local model, Qdrant and BM25): "
            f"{report['startup_seconds']:.3f}",
            f"- Overall retrieval median/p95 ms: {report['overall']['latency_ms']['median']:.2f}/"
            f"{report['overall']['latency_ms']['p95']:.2f}",
            "",
            "## Production retrieval timing",
            "",
            f"- Service initialization: {performance['service_initialization_ms']:.2f} ms",
            "- Embedding model initialization: "
            f"{performance['embedding_model_initialization_ms']:.2f} ms",
            f"- BM25 pool builds: {performance['bm25_pool_build_count']}; "
            f"warm-up retrieval timings: {performance['warmup_retrieval_timings_ms']}",
            f"- Measured end-to-end median/p95: "
            f"{performance['end_to_end_median_ms']:.2f}/"
            f"{performance['end_to_end_p95_ms']:.2f} ms",
            f"- Median component timings (ms): {performance['stage_latency_ms_median']}",
            f"- Query completion/errors: {report['query_completed']}/{report['query_errors']}",
            "",
            "## Source allocation at rank ten",
            "",
            "- Mean chunks per query: "
            f"FastAPI {report['source_allocation_top10']['average_fastapi_chunks']:.4f}; "
            f"Pydantic {report['source_allocation_top10']['average_pydantic_chunks']:.4f}",
            f"- Distribution: {report['source_allocation_top10']['distribution']}",
            "",
            "## Strict misses at @10 (up to 20 saved)",
            "",
        ]
    )
    for query in report["strict_misses_at_10_saved"]:
        lines.append(f"- `{query['id']}` ({query['source']}): {query['question']}")
    if not report["strict_misses_at_10_saved"]:
        lines.append("- None.")
    lines.extend(["", "## Strict/heuristic disagreements", ""])
    for case in report["strict_heuristic_disagreements"]:
        lines.append(
            f"- `{case['id']}` @ {case['cutoff']}: strict={case['strict']}; "
            f"heuristic={case['heuristic']} — {case['question']}"
        )
    if not report["strict_heuristic_disagreements"]:
        lines.append("- None.")
    lines.extend(["", "This is exploratory tuning-only analysis."])
    if report["query_source"] == "evidence-bearing tuning questions":
        lines.append(
            "The corpus-derived synthetic questions may favor lexical retrieval; the two-token "
            "secondary matcher and unverified annotations do not establish semantic answer quality."
        )
    else:
        lines.append(
            "The separate question file is not an independently verified benchmark; the "
            "two-token secondary matcher is a lexical heuristic, not semantic validation."
        )
    if "ranking_comparison" in report:
        comparison = report["ranking_comparison"]
        lines.extend(
            [
                "",
                "## Saved unified-experiment comparison",
                "",
                f"- Ordered ranking matches: "
                f"{comparison['ordered_top10_matches']}/{report['query_count']}",
                f"- Unordered ranking matches: "
                f"{comparison['unordered_top10_matches']}/{report['query_count']}",
                f"- Queries with ranking differences: "
                f"{comparison['queries_with_ranked_candidate_differences']}",
                f"- Strict-hit recovered/lost: {len(comparison['recovered_ids'])}/"
                f"{len(comparison['lost_ids'])}",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def run_retrieval_evaluation(
    dataset_dir: Path,
    output_dir: Path,
    *,
    split: str = "tuning",
    strategy: str = "heading",
    top_k: int = 10,
    retrieval_mode: str = "hybrid",
    fusion_strategy: FusionStrategy = "unified_global_rrf",
    questions_file: Path | None = None,
    comparison_results_path: Path | None = None,
) -> dict[str, Any]:
    """Run local retrieval on a provisional tuning split or validated question file."""
    if split != "tuning":
        raise ValueError("Exploratory retrieval evaluation is tuning-only")
    dense_enabled, bm25_enabled, hybrid_enabled = _retrieval_mode_components(retrieval_mode)
    if top_k < max(METRIC_CUTOFFS):
        raise ValueError("top_k must be at least 10")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite retrieval report directory: {output_dir}")
    root = Path(__file__).resolve().parents[3]
    dataset_dir = dataset_dir.resolve()
    output_dir = output_dir.resolve()
    if (
        dataset_dir == output_dir
        or dataset_dir in output_dir.parents
        or output_dir in dataset_dir.parents
    ):
        raise ValueError("Report output directory must be outside the dataset directory")
    started = time.perf_counter()
    header = load_dataset_header(dataset_dir / "header.json")
    if not isinstance(header, DatasetHeaderV2):
        raise ValueError("Exploratory retrieval evaluation requires a schema-v2 dataset")
    corpus = load_pinned_corpus(
        dataset_dir / "corpus-pins.yaml", root / ".data" / "eval-corpora", fetch_missing=False
    )
    if corpus.corpus_version != header.corpus_version:
        raise ValueError("Loaded pinned corpus version does not match the dataset header")
    header_pins = {
        source: pin.model_dump(mode="json") for source, pin in sorted(header.corpora.items())
    }
    loaded_pins = {
        source: pin.model_dump(mode="json") for source, pin in sorted(corpus.pins.items())
    }
    if header_pins != loaded_pins:
        raise ValueError("Loaded corpus pins do not match the dataset header")

    question_file_sha256: str | None = None
    dataset_record_ids: set[str] = set()
    if questions_file is not None:
        questions_file = questions_file.resolve()
        selected = cast(list[EvaluationRecord], load_question_file(questions_file, corpus))
        excluded: dict[str, int] = {}
        historical_rejected: set[str] = set()
        ledger_rejected: set[str] = set()
        question_file_sha256 = _sha256(questions_file)
    else:
        records = load_versioned_split(dataset_dir, "tuning")
        if not isinstance(records, list) or not all(
            isinstance(item, DatasetItemV2) for item in records
        ):
            raise ValueError("The provisional tuning split did not load as schema-v2 records")
        v2_records = cast(list[DatasetItemV2], records)
        dataset_record_ids = {item.id for item in v2_records}
        state = replay(dataset_dir / "ledger")
        historical_rejected = _history_rejected_ids(dataset_dir / "review_decisions.jsonl")
        ledger_rejected = {
            item_id
            for item_id, item_state in state.items.items()
            if item_state.status == "rejected"
        }
        selected_v2, excluded = select_evaluation_items(
            v2_records,
            corpus,
            historical_rejected_ids=historical_rejected,
            ledger_rejected_ids=ledger_rejected,
        )
        selected = cast(list[EvaluationRecord], selected_v2)
    if not selected:
        raise ValueError("No tuning records have usable gold evidence after exclusions")

    settings = Settings()
    local_settings = settings.model_copy(update={"qdrant_url": None})
    service_started = time.perf_counter()
    client = create_qdrant_client(local_settings, root / ".data" / "qdrant")
    try:
        embedder_started = time.perf_counter()
        embedder = _create_mode_embedder(settings.embedding_model, dense_enabled=dense_enabled)
        embedding_model_init_seconds = time.perf_counter() - embedder_started
        service = MultiSourceRetrievalService(
            client,
            root / "sources.yaml",
            strategy=strategy,
            embedding_model=settings.embedding_model,
            fusion_strategy=fusion_strategy,
            embedder=embedder,
            rewriter=BasicQueryRewriter(),
            dense_enabled=dense_enabled,
            bm25_enabled=bm25_enabled,
            hybrid_enabled=hybrid_enabled,
            rerank_enabled=False,
            rewrite_enabled=False,
            candidate_k=settings.retrieval_candidate_k,
            rrf_k=60,
        )
        indexes = _verify_index_matches_corpus(service, corpus, strategy)
        chunks_by_source = {source: index.chunks for source, index in service.indexes.items()}
        service_initialization_seconds = time.perf_counter() - service_started
        startup_seconds = time.perf_counter() - started
        warmup = service.search(selected[0].question, top_k=top_k)
        measurements = evaluate_queries(
            selected,
            lambda query, limit: service.search(query, top_k=limit),
            chunks_by_source=chunks_by_source,
            top_k=top_k,
        )
    finally:
        client.close()

    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"Cannot record repository commit: {error}") from error
    source_counts = dict(sorted(Counter(item.source for item in selected).items()))
    measured_latencies = [float(query["latency_ms"]) for query in measurements["per_query"]]
    warmup_timings_ms = {name: seconds * 1000 for name, seconds in warmup.timings.items()}
    report = {
        "label": REPORT_LABEL,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "commit": commit,
        "dataset": {
            "dataset_version": header.dataset_version,
            "schema_version": header.schema_version,
            "answerability_policy_version": header.answerability_policy_version,
            "split": "separate_question_file" if questions_file is not None else split,
            "question_file": questions_file.name if questions_file is not None else None,
            "question_file_sha256": question_file_sha256,
            "tuning_sha256": _sha256(dataset_dir / "tuning.jsonl")
            if questions_file is None
            else None,
            "header_sha256": _sha256(dataset_dir / "header.json"),
            "source_counts": source_counts,
            "excluded_counts": excluded,
            "historical_rejected_ids": len(historical_rejected),
            "historical_rejected_ids_in_tuning": (
                len(historical_rejected & dataset_record_ids) if questions_file is None else 0
            ),
            "ledger_rejected_ids_in_tuning": (
                len(ledger_rejected & dataset_record_ids) if questions_file is None else 0
            ),
        },
        "corpus": {
            "corpus_version": corpus.corpus_version,
            "pins": {
                source: pin.model_dump(mode="json") for source, pin in sorted(corpus.pins.items())
            },
            "content_fingerprint": indexed_corpus_content_fingerprint(corpus),
        },
        "retrieval_config": {
            "strategy": strategy,
            **_retrieval_mode_metadata(retrieval_mode, settings.embedding_model, fusion_strategy),
            "rerank_enabled": False,
            "rewrite_enabled": False,
            "candidate_k": settings.retrieval_candidate_k,
            "rrf_k": 60,
            "top_k": top_k,
            "match_policy": {
                "primary": "same source and URL; full verbatim gold quote is a substring "
                "of one chunk",
                "secondary": "existing two-token source/URL evidence overlap heuristic",
            },
            "index": indexes,
        },
        "query_count": measurements["query_count"],
        "query_source": (
            "separate question-file records"
            if questions_file is not None
            else "evidence-bearing tuning questions"
        ),
        "startup_seconds": startup_seconds,
        "live_performance": {
            "service_initialization_ms": service_initialization_seconds * 1000,
            "embedding_model_initialization_ms": embedding_model_init_seconds * 1000,
            "warmup_retrieval_timings_ms": warmup_timings_ms,
            "bm25_pool_build_count": service.global_bm25_build_count,
            "bm25_pool_cache_count": len(service._global_bm25_cache),
            "measured_query_count": len(measured_latencies),
            "end_to_end_median_ms": statistics.median(measured_latencies),
            "end_to_end_p95_ms": _percentile(measured_latencies, 0.95),
            "stage_latency_ms_median": measurements["overall"]["stage_latency_ms_median"],
        },
        "quote_fit": measurements["quote_fit"],
        "strict_misses_at_10_total": measurements["strict_misses_at_10_total"],
        "strict_misses_at_10_saved": measurements["strict_misses_at_10_saved"],
        "strict_heuristic_disagreements": measurements["strict_heuristic_disagreements"],
        "overall": measurements["overall"],
        "by_source": measurements["by_source"],
        "per_query": measurements["per_query"],
        "query_errors": 0,
        "query_completed": measurements["query_count"],
        "source_allocation_top10": _source_mix(measurements["per_query"]),
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    results_path = output_dir / "results.json"
    summary_path = output_dir / "summary.md"
    _write_evaluation_report(report, results_path, summary_path)
    if comparison_results_path is not None:
        report["ranking_comparison"] = _compare_rankings(
            measurements["per_query"], comparison_results_path.resolve()
        )
        _write_evaluation_report(report, results_path, summary_path)
    return report


def _write_evaluation_report(
    report: dict[str, Any], results_path: Path, summary_path: Path
) -> None:
    """Persist retrieval results before optional comparison can fail."""
    results_path.write_text(
        json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary_path.write_text(_format_report(report), encoding="utf-8")
