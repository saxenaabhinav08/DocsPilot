"""Qdrant indexing with content-hash based incremental updates."""

import hashlib
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from docspilot.ingest.chunkers import fixed_size, heading_aware, recursive_character
from docspilot.ingest.models import Chunk, Document
from docspilot.retrieval.collections import collection_name
from docspilot.retrieval.components import Embedder


def make_chunks(
    documents: list[Document], strategy: str, size: int = 1000, overlap: int = 150
) -> list[Chunk]:
    """Chunk documents and attach stable IDs and source metadata."""
    chunked: list[Chunk] = []
    for doc in documents:
        if strategy == "heading":
            parts = heading_aware(doc.text, size, overlap)
        elif strategy == "fixed":
            parts = [((), part) for part in fixed_size(doc.text, size, overlap)]
        elif strategy == "recursive":
            parts = [((), part) for part in recursive_character(doc.text, size, overlap)]
        else:
            raise ValueError(
                f"Unknown strategy {strategy!r}; expected fixed, recursive, or heading"
            )
        for path, text in parts:
            digest = hashlib.sha256(text.encode()).hexdigest()
            chunked.append(
                Chunk(
                    str(uuid5(NAMESPACE_URL, f"{doc.source}:{doc.url}:{path}:{digest}")),
                    text,
                    doc.source,
                    doc.url,
                    path,
                    doc.version,
                    doc.license,
                    digest,
                )
            )
    return chunked


def index_chunks(
    client: QdrantClient,
    source: str,
    strategy: str,
    chunks: list[Chunk],
    embedder: Embedder,
    embedding_model: str,
    sources_file: Path,
) -> tuple[int, int]:
    """Upsert changed chunks and remove stale points from the collection."""
    collection = collection_name(source, strategy, sources_file)
    if any(chunk.source != source for chunk in chunks):
        raise ValueError("All chunks indexed into a source collection must have that source name")
    vectors = embedder.encode([chunk.text for chunk in chunks])
    vector_size = len(vectors[0]) if vectors else 384
    if client.collection_exists(collection):
        config = client.get_collection(collection).config.params.vectors
        existing_size = config.size if isinstance(config, models.VectorParams) else None
        if existing_size != vector_size:
            client.delete_collection(collection)
    if not client.collection_exists(collection):
        client.create_collection(
            collection,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )
    existing = {
        point.id: (
            (point.payload or {}).get("content_hash"),
            (point.payload or {}).get("embedding_model"),
        )
        for point in client.scroll(collection, with_payload=True, limit=100000)[0]
    }
    changed = [
        chunk for chunk in chunks if existing.get(chunk.id) != (chunk.content_hash, embedding_model)
    ]
    stale = set(existing) - {chunk.id for chunk in chunks}
    vectors_by_id = dict(zip((chunk.id for chunk in chunks), vectors, strict=True))
    if changed:
        client.upsert(
            collection,
            points=[
                models.PointStruct(
                    id=chunk.id,
                    vector=vectors_by_id[chunk.id],
                    payload={
                        "text": chunk.text,
                        "source": chunk.source,
                        "url": chunk.url,
                        "heading_path": list(chunk.heading_path),
                        "version": chunk.version,
                        "license": chunk.license,
                        "content_hash": chunk.content_hash,
                        "embedding_model": embedding_model,
                    },
                )
                for chunk in changed
            ],
        )
    if stale:
        client.delete(collection, points_selector=models.PointIdsList(points=list(stale)))
    return len(changed), len(chunks) - len(changed)
