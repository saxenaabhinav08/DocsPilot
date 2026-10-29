"""API lifespan tests for reusable retrieval resources."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docspilot.core.config import Settings


class EmptyQdrant:
    """Offline Qdrant stand-in with no source indexes."""

    def collection_exists(self, collection: str) -> bool:
        """Report no source indexes without contacting Qdrant."""
        return False

    def close(self) -> None:
        """Accept lifespan cleanup."""


def test_api_lifespan_builds_one_retrieval_service_without_model_downloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The API creates one service at startup and defers models when indexes are absent."""
    import docspilot.api.app as api

    created_services: list[object] = []
    qdrant = EmptyQdrant()
    settings = Settings(qdrant_url=None, generation_cache_path=str(tmp_path / "cache.sqlite3"))
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    monkeypatch.setattr(api, "create_qdrant_client", lambda settings, path: qdrant)
    original_service = api.MultiSourceRetrievalService

    def make_service(*args: object, **kwargs: object) -> object:
        service = original_service(*args, **kwargs)
        created_services.append(service)
        return service

    monkeypatch.setattr(api, "MultiSourceRetrievalService", make_service)

    def fail_model_load(model_name: str) -> None:
        raise AssertionError("no model should load without indexes")

    monkeypatch.setattr(api, "SentenceTransformerEmbedder", fail_model_load)

    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 200
        assert api.app.state.retrieval_service is created_services[0]

    assert len(created_services) == 1
