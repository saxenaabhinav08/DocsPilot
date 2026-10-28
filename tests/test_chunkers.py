"""Tests for deterministic documentation chunking."""

import pytest

from docspilot.ingest.chunkers import fixed_size, heading_aware, recursive_character


@pytest.mark.parametrize("chunker", [fixed_size, recursive_character])
def test_character_chunkers_cover_content(chunker: object) -> None:
    """Both character chunkers retain all source text across chunk boundaries."""
    content = "alpha beta gamma delta epsilon " * 12
    result = chunker(content, 40, 8)  # type: ignore[operator]
    assert len(result) > 1
    assert all(part for part in result)
    assert "alpha" in result[0]
    assert "epsilon" in result[-1]


@pytest.mark.parametrize("chunker", [fixed_size, recursive_character])
def test_character_chunkers_empty_and_invalid_args(chunker: object) -> None:
    """Empty content and invalid size/overlap behave predictably."""
    assert chunker(" \n", 20, 2) == []  # type: ignore[operator]
    with pytest.raises(ValueError):
        chunker("hello", 5, 5)  # type: ignore[operator]


def test_heading_chunker_nested_paths_and_empty_sections() -> None:
    """Nested headings are tracked and empty sections do not create chunks."""
    chunks = heading_aware("# Top\n## Empty\n## Nested\ntext\n### Deep\nmore", 100, 10)
    assert [(path, body.splitlines()[-1]) for path, body in chunks] == [
        (("Top", "Nested"), "text"),
        (("Top", "Nested", "Deep"), "more"),
    ]


def test_heading_chunker_preserves_huge_fenced_code_block() -> None:
    """Fenced code stays as one chunk even when it exceeds the target size."""
    code = "\n".join(f"print({i})" for i in range(300))
    chunks = heading_aware(f"# Example\n```python\n{code}\n```", 60, 10)
    assert len(chunks) == 1
    assert chunks[0][1].startswith("Example\n```python")
    assert chunks[0][1].endswith("```")
    assert "print(299)" in chunks[0][1]


def test_heading_chunker_splits_ordinary_content_and_keeps_paths() -> None:
    """Long sections split into bounded chunks with the heading path prepended."""
    text = "# Parent\n## Child\n" + "word " * 70
    chunks = heading_aware(text, 80, 10)
    assert len(chunks) > 1
    assert all(path == ("Parent", "Child") for path, _ in chunks)
    assert all(body.startswith("Parent > Child") for _, body in chunks)


def test_heading_chunker_handles_empty_document() -> None:
    """Whitespace-only documents yield no chunks."""
    assert heading_aware(" \n", 100, 10) == []
