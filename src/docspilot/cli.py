"""User-facing DocsPilot command line interface."""

import argparse
import sys
from pathlib import Path

from docspilot.core.config import get_settings
from docspilot.core.qdrant import create_qdrant_client
from docspilot.retrieval.collections import STRATEGIES, resolve_sources
from docspilot.retrieval.components import (
    BasicQueryRewriter,
    CrossEncoderReranker,
    SentenceTransformerEmbedder,
)
from docspilot.retrieval.multisource import search_sources


def _repository_root() -> Path:
    """Return the repository root containing sources.yaml and local Qdrant data."""
    return Path(__file__).resolve().parents[2]


def _search(query: str, root: Path, sources: list[str] | None, strategy: str) -> None:
    """Call shared retrieval and print source status before ranked results."""
    settings = get_settings()
    selected_sources = resolve_sources(
        tuple(sources) if sources is not None else None, root / "sources.yaml"
    )
    client = create_qdrant_client(settings, root / ".data" / "qdrant")
    embedder = (
        SentenceTransformerEmbedder(settings.embedding_model)
        if settings.retrieval_dense_enabled
        else None
    )
    reranker = (
        CrossEncoderReranker(settings.reranker_model) if settings.retrieval_rerank_enabled else None
    )
    result = search_sources(
        client,
        query,
        root / "sources.yaml",
        strategy=strategy,
        embedding_model=settings.embedding_model,
        sources=selected_sources,
        embedder=embedder,
        reranker=reranker,
        rewriter=BasicQueryRewriter(),
        dense_enabled=settings.retrieval_dense_enabled,
        bm25_enabled=settings.retrieval_bm25_enabled,
        hybrid_enabled=settings.retrieval_hybrid_enabled,
        rerank_enabled=settings.retrieval_rerank_enabled,
        rewrite_enabled=settings.retrieval_query_rewrite_enabled,
        top_k=settings.retrieval_top_k,
        candidate_k=settings.retrieval_candidate_k,
    )
    searched = (
        ", ".join(f"{source} ({count} chunks)" for source, count in result.source_counts.items())
        or "none"
    )
    skipped = (
        "; ".join(f"{source}: {reason}" for source, reason in result.skipped_sources.items())
        or "none"
    )
    print(f"Sources: searched {searched}; skipped {skipped}")
    for source, reason in result.skipped_sources.items():
        print(f"Warning: source {source!r} skipped: {reason}")
    if not result.source_counts:
        print(
            "No requested source is searchable. "
            f"Run: make ingest SOURCE={selected_sources[0]} STRATEGY={strategy}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    for rank, item in enumerate(result.chunks, 1):
        chunk = item.chunk
        heading = " > ".join(chunk.heading_path) or "(no heading)"
        print(
            f"{rank}. source={chunk.source} score={item.score:.6f} "
            f"heading={heading} url={chunk.url}"
        )
        print(
            f"   version={chunk.version} license={chunk.license} content_hash={chunk.content_hash}"
        )
        print(f"   {chunk.text[:500].replace(chr(10), ' ')}")
    print(
        "timings="
        + ", ".join(f"{stage}={seconds * 1000:.2f}ms" for stage, seconds in result.timings.items())
    )


def main() -> None:
    """Parse and run CLI commands."""
    parser = argparse.ArgumentParser(prog="docspilot")
    subparsers = parser.add_subparsers(dest="command", required=True)
    search_parser = subparsers.add_parser("search", help="search indexed documentation")
    search_parser.add_argument("query")
    search_parser.add_argument("--source", action="append", dest="sources")
    search_parser.add_argument("--strategy", choices=STRATEGIES)
    args = parser.parse_args()
    if args.command == "search":
        settings = get_settings()
        try:
            _search(
                args.query,
                _repository_root(),
                args.sources,
                args.strategy or settings.retrieval_strategy,
            )
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
