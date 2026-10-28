"""Retrieval data models with source provenance and stage timing."""

from dataclasses import dataclass, field

from docspilot.ingest.models import Chunk


@dataclass(frozen=True)
class ScoredChunk:
    """A retrieved chunk, score, provenance, and per-stage scores."""

    chunk: Chunk
    score: float
    stage_scores: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalResult:
    """Ranked chunks with timing information in seconds."""

    query: str
    rewritten_query: str
    chunks: list[ScoredChunk]
    timings: dict[str, float]
    source_counts: dict[str, int] = field(default_factory=dict)
    skipped_sources: dict[str, str] = field(default_factory=dict)
