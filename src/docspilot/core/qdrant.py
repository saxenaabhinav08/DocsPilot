"""Create the configured Qdrant server or embedded client."""

from pathlib import Path

from qdrant_client import QdrantClient

from docspilot.core.config import Settings


def create_qdrant_client(settings: Settings, embedded_path: Path) -> QdrantClient:
    """Use the configured server URL, or embedded storage when no URL is set."""
    if settings.qdrant_url and settings.qdrant_url.strip():
        return QdrantClient(url=settings.qdrant_url.strip())
    return QdrantClient(path=str(embedded_path))
