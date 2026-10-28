"""Deterministic chunking strategies for documentation text."""

import re
from collections.abc import Callable


def _split_blocks(text: str) -> list[str]:
    """Split text into paragraph and fenced-code blocks without breaking fences."""
    lines = text.splitlines()
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in lines:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            current.append(line)
        elif in_fence:
            current.append(line)
        elif not line.strip():
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def fixed_size(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into fixed character windows with configurable overlap."""
    _validate(size, overlap)
    if not text.strip():
        return []
    step = size - overlap
    return [
        text[i : i + size].strip() for i in range(0, len(text), step) if text[i : i + size].strip()
    ]


def recursive_character(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Split on increasingly fine separators, keeping chunks near the target size."""
    _validate(size, overlap)
    if not text.strip():
        return []
    separators = ("\n\n", "\n", ". ", " ", "")
    pieces = [text]
    for separator in separators:
        next_pieces: list[str] = []
        for piece in pieces:
            if len(piece) <= size or not separator:
                next_pieces.append(piece)
            else:
                next_pieces.extend(piece.split(separator) if separator else list(piece))
        pieces = next_pieces
        if max(map(len, pieces), default=0) <= size:
            break
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > size:
            chunks.append(current.strip())
            current = current[-overlap:] if overlap else ""
        current = f"{current} {piece}" if current else piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def heading_aware(
    text: str, size: int = 1000, overlap: int = 150
) -> list[tuple[tuple[str, ...], str]]:
    """Chunk markdown by heading path while preserving fenced code blocks intact."""
    _validate(size, overlap)
    if not text.strip():
        return []
    sections: list[tuple[tuple[str, ...], list[str]]] = []
    headings: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line) if not in_fence else None
        if match:
            if current:
                sections.append((tuple(headings), current))
                current = []
            level = len(match.group(1))
            headings = headings[: level - 1]
            headings.append(match.group(2))
        else:
            current.append(line)
    if current:
        sections.append((tuple(headings), current))

    result: list[tuple[tuple[str, ...], str]] = []
    for path, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        prefix = " > ".join(path)
        header = f"{prefix}\n" if prefix else ""
        blocks = _split_blocks(body)
        pieces: list[str] = []
        pending = ""
        for block in blocks:
            candidate = f"{pending}\n\n{block}".strip() if pending else block
            if len(candidate) <= size or block.lstrip().startswith("```"):
                pending = candidate
            else:
                if pending:
                    pieces.append(pending)
                split = recursive_character(block, size, overlap)
                pieces.extend(split[:-1])
                pending = split[-1] if split else ""
        if pending:
            pieces.append(pending)
        for piece in pieces:
            result.append((path, f"{header}{piece}".strip()))
    return result


def _validate(size: int, overlap: int) -> None:
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("size must be positive and overlap must be in [0, size)")


Chunker = Callable[[str, int, int], list[str]]
