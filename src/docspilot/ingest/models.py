"""Shared ingestion data structures."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    """A cleaned source document with provenance."""

    source: str
    url: str
    version: str
    license: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """A searchable chunk and its provenance metadata."""

    id: str
    text: str
    source: str
    url: str
    heading_path: tuple[str, ...]
    version: str
    license: str
    content_hash: str
