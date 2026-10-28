"""User-facing DocsPilot command line interface."""

import argparse
from pathlib import Path

from qdrant_client import QdrantClient

from docspilot.core.config import get_settings
from docspilot.ingest.models import Chunk
from docspilot.retrieval.components import (
    BasicQueryRewriter,
    CrossEncoderReranker,
    SentenceTransformerEmbedder,
)
from docspilot.retrieval.engine import RetrievalEngine


def _load_chunks(client: QdrantClient, collection: str) -> list[Chunk]:
    """Load indexed chunks and provenance from a Qdrant collection."""
    if not client.collection_exists(collection):
        raise ValueError(f"No index found for {collection!r}; run the ingest command first")
    points, _ = client.scroll(collection, with_payload=True, limit=100000)
    chunks: list[Chunk] = []
    for point in points:
        payload = point.payload or {}
        chunks.append(
            Chunk(
                id=str(point.id),
                text=str(payload.get("text", "")),
                source=str(payload.get("source", "")),
                url=str(payload.get("url", "")),
                heading_path=tuple(str(value) for value in payload.get("heading_path", [])),
                version=str(payload.get("version", "")),
                license=str(payload.get("license", "")),
                content_hash=str(payload.get("content_hash", "")),
            )
        )
    return chunks


def _search(query: str, root: Path) -> None:
    """Run configured retrieval and print ranked chunks with provenance."""
    settings = get_settings()
    client = QdrantClient(path=str(root / ".data" / "qdrant"))
    chunks = _load_chunks(client, settings.qdrant_collection)
    embedder = (
        SentenceTransformerEmbedder(settings.embedding_model)
        if settings.retrieval_dense_enabled
        else None
    )
    reranker = (
        CrossEncoderReranker(settings.reranker_model) if settings.retrieval_rerank_enabled else None
    )
    engine = RetrievalEngine(
        chunks,
        embedder=embedder,
        reranker=reranker,
        rewriter=BasicQueryRewriter(),
        dense_enabled=settings.retrieval_dense_enabled,
        bm25_enabled=settings.retrieval_bm25_enabled,
        hybrid_enabled=settings.retrieval_hybrid_enabled,
        rerank_enabled=settings.retrieval_rerank_enabled,
        rewrite_enabled=settings.retrieval_query_rewrite_enabled,
        candidate_k=settings.retrieval_candidate_k,
    )
    result = engine.search(query, settings.retrieval_top_k)
    for rank, item in enumerate(result.chunks, 1):
        chunk = item.chunk
        heading = " > ".join(chunk.heading_path) or "(no heading)"
        print(f"{rank}. score={item.score:.6f} source={chunk.source} url={chunk.url}")
        print(f"   heading={heading} version={chunk.version} license={chunk.license}")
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
    args = parser.parse_args()
    if args.command == "search":
        _search(args.query, Path(__file__).resolve().parents[2])


if __name__ == "__main__":
    main()
