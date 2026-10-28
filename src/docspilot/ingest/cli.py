"""Command line entry point for document ingestion."""

import argparse
from pathlib import Path

from docspilot.core.config import get_settings
from docspilot.core.qdrant import create_qdrant_client
from docspilot.ingest.indexer import index_chunks, make_chunks
from docspilot.ingest.loader import load_source
from docspilot.retrieval.components import SentenceTransformerEmbedder


def main() -> None:
    """Load, chunk, and index one configured documentation source."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--strategy", choices=("fixed", "recursive", "heading"), required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    docs = load_source(root / "sources.yaml", args.source, root / ".data" / "sources")
    chunks = make_chunks(docs, args.strategy)
    settings = get_settings()
    client = create_qdrant_client(settings, root / ".data" / "qdrant")
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    changed, unchanged = index_chunks(
        client,
        args.source,
        args.strategy,
        chunks,
        embedder,
        settings.embedding_model,
        root / "sources.yaml",
    )
    print(
        f"source={args.source} documents={len(docs)} strategy={args.strategy} "
        f"chunks={len(chunks)} indexed={changed} unchanged={unchanged}"
    )


if __name__ == "__main__":
    main()
