"""Health endpoint tests."""

from fastapi.testclient import TestClient

from docspilot.api.app import app


def test_health_returns_ok() -> None:
    """The health endpoint should return a simple success response."""
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
