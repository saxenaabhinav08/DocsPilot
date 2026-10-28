"""Offline tests for the thin streaming `docspilot ask` CLI client."""

import sys
from types import SimpleNamespace

import pytest

from docspilot import cli


class FakeResponse:
    """Small streaming response fake for CLI behavior tests."""

    status_code = 200

    def __init__(self, lines: list[str], status_code: int = 200) -> None:
        self.lines = lines
        self.status_code = status_code

    def __enter__(self) -> "FakeResponse":
        """Return the response context."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the fake response context."""

    def iter_lines(self) -> list[str]:
        """Yield the configured SSE lines."""
        return self.lines

    def read(self) -> bytes:
        """Return a deterministic API error body."""
        return b'{"detail":"missing key"}'


class FakeClient:
    """HTTP client fake recording the ask endpoint and request body."""

    response: FakeResponse
    posted: tuple[str, dict[str, object]] | None = None

    def __init__(self, **kwargs: object) -> None:
        """Accept the configured HTTP timeout."""

    def __enter__(self) -> "FakeClient":
        """Return the client context."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the fake client context."""

    def stream(self, method: str, url: str, *, json: dict[str, object]) -> FakeResponse:
        """Record one request and return the configured SSE body."""
        FakeClient.posted = (url, json)
        return FakeClient.response


def test_ask_cli_streams_api_tokens_and_passes_source_filter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI delegates to `/v1/ask` and renders streamed tokens and trusted citations."""
    FakeClient.response = FakeResponse(
        [
            "event: sources",
            'data: {"searched":{"fastapi":1},"skipped":{},"items":[]}',
            "",
            "event: token",
            'data: {"text":"A grounded answer [1]."}',
            "",
            "event: final",
            'data: {"answer":"A grounded answer [1].","citations":[{"id":1,"source":"fastapi","url":"https://docs/fastapi","heading_path":["Guide"],"version":"v1","license":"MIT"}],"flags":[]}',
            "",
            "event: done",
            "data: {}",
        ]
    )
    monkeypatch.setattr(cli, "get_settings", lambda: SimpleNamespace(api_url="http://local:8000"))
    monkeypatch.setattr(cli.httpx, "Client", FakeClient)
    monkeypatch.setattr(sys, "argv", ["docspilot", "ask", "question", "--source", "fastapi"])

    cli.main()

    output = capsys.readouterr().out
    assert FakeClient.posted == (
        "http://local:8000/v1/ask",
        {"query": "question", "sources": ["fastapi"]},
    )
    assert "Sources: searched fastapi (1 chunks); skipped none" in output
    assert "A grounded answer [1]." in output
    assert "[1] fastapi: Guide — https://docs/fastapi (v1, MIT)" in output


def test_ask_cli_reports_keyless_api_503(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI surfaces the API's actionable 503 without trying provider access itself."""
    FakeClient.response = FakeResponse([], status_code=503)
    monkeypatch.setattr(cli, "get_settings", lambda: SimpleNamespace(api_url="http://local:8000"))
    monkeypatch.setattr(cli.httpx, "Client", FakeClient)

    with pytest.raises(SystemExit) as error:
        cli._ask("question", None)

    assert error.value.code == 1
    assert "Ask failed (503)" in capsys.readouterr().err
