"""Tests for the swappable local embedding adapter."""

from __future__ import annotations

from typing import Any

import pytest

from docspilot.retrieval import components


@pytest.mark.parametrize(
    ("local_files_only", "expected_kwargs"),
    [(False, {}), (True, {"local_files_only": True})],
)
def test_sentence_transformer_embedder_forwards_local_files_only_conditionally(
    monkeypatch: pytest.MonkeyPatch,
    local_files_only: bool,
    expected_kwargs: dict[str, bool],
) -> None:
    """Default construction matches HEAD; local-only mode opts in explicitly."""
    calls: list[tuple[tuple[object, ...], dict[str, Any]]] = []

    class StubModel:
        def get_sentence_embedding_dimension(self) -> int:
            return 3

    class StubLibrary:
        @staticmethod
        def SentenceTransformer(*args: object, **kwargs: Any) -> StubModel:
            calls.append((args, kwargs))
            return StubModel()

    monkeypatch.setattr(components, "import_module", lambda _: StubLibrary())

    components.SentenceTransformerEmbedder("fixture-model", local_files_only=local_files_only)

    assert calls == [(("fixture-model",), expected_kwargs)]
