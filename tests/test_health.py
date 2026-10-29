"""Health endpoint tests."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docspilot.api import app as app_module
from docspilot.core.config import Settings


class EmptyQdrant:
    """Offline Qdrant stand-in with no source indexes."""

    def collection_exists(self, collection: str) -> bool:
        """Report no collections without contacting a server or reading local data."""
        return False

    def close(self) -> None:
        """Accept application lifespan cleanup."""


def test_health_returns_ok(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The health endpoint should return a simple success response."""
    settings = Settings(qdrant_url=None, generation_cache_path=str(tmp_path / "cache.sqlite3"))
    monkeypatch.setattr(app_module, "get_settings", lambda: settings)
    monkeypatch.setattr(app_module, "create_qdrant_client", lambda *_: EmptyQdrant())
    with TestClient(app_module.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
