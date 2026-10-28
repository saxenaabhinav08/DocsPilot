"""Shared source registry and strategy-qualified Qdrant collection naming."""

from pathlib import Path

import yaml

STRATEGIES = ("fixed", "recursive", "heading")


def configured_sources(sources_file: Path) -> tuple[str, ...]:
    """Return source names configured in ``sources.yaml`` in file order."""
    data = yaml.safe_load(sources_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"No documentation sources found in {sources_file}")
    return tuple(str(name) for name in data)


def collection_name(source: str, strategy: str, sources_file: Path) -> str:
    """Validate a configured source and return its strategy-specific collection name."""
    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown chunking strategy {strategy!r}; choose from {', '.join(STRATEGIES)}"
        )
    names = configured_sources(sources_file)
    if source not in names:
        raise ValueError(f"Unknown source {source!r}; valid sources: {', '.join(names)}")
    return f"docspilot_{source}_{strategy}"


def resolve_sources(requested: tuple[str, ...] | None, sources_file: Path) -> tuple[str, ...]:
    """Resolve requested source names or return all configured sources."""
    valid = configured_sources(sources_file)
    selected = requested if requested is not None else valid
    unknown = [name for name in selected if name not in valid]
    if unknown:
        raise ValueError(
            f"Unknown source(s): {', '.join(unknown)}; valid sources: {', '.join(valid)}"
        )
    if not selected:
        raise ValueError(f"No sources requested; valid sources: {', '.join(valid)}")
    return tuple(dict.fromkeys(selected))
