"""Read-only loading of documentation at declared dataset revision pins."""

from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import yaml

from docspilot.eval.dataset import CorpusPassage, CorpusPin, canonical_json_bytes
from docspilot.ingest.loader import clean_text


@dataclass(frozen=True)
class SourceSection:
    """One heading-delimited portion of a pinned documentation page."""

    source: str
    url: str
    heading_path: tuple[str, ...]
    text: str
    version: str
    license: str


@dataclass(frozen=True)
class PinnedCorpus:
    """Loaded source documents, section samples, and their immutable pins."""

    pins: dict[str, CorpusPin]
    corpus_version: str
    documents: dict[tuple[str, str], str]
    sections: tuple[SourceSection, ...]


def indexed_corpus_content_fingerprint(corpus: PinnedCorpus) -> str:
    """Fingerprint exact cleaned document contents used by the evaluation index."""
    documents = {
        f"{source}\0{url}": hashlib.sha256(text.encode("utf-8")).hexdigest()
        for (source, url), text in sorted(corpus.documents.items())
    }
    return hashlib.sha256(canonical_json_bytes(documents)).hexdigest()


def read_pins(path: Path) -> dict[str, CorpusPin]:
    """Load and validate exact repository commit pins for every configured source."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("sources"), dict):
        raise ValueError(f"Invalid corpus pin file: {path}")
    return {
        str(source): CorpusPin.model_validate(value) for source, value in raw["sources"].items()
    }


def checkout_pinned_source(source: str, pin: CorpusPin, cache_dir: Path) -> Path:
    """Create or verify a dedicated checkout at the pinned documentation commit."""
    checkout = cache_dir / source
    checkout.parent.mkdir(parents=True, exist_ok=True)
    new_checkout = not (checkout / ".git").exists()
    if new_checkout:
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", pin.repo, str(checkout)],
            check=True,
            timeout=300,
            capture_output=True,
            text=True,
        )
    current = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(checkout), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty and not new_checkout:
        raise RuntimeError(f"Pinned docs checkout for {source} has local changes: {checkout}")
    needs_checkout = current != pin.commit or not (checkout / pin.docs_path).exists()
    if current != pin.commit:
        subprocess.run(
            ["git", "-C", str(checkout), "fetch", "--depth", "1", "origin", pin.commit],
            check=True,
            timeout=300,
            capture_output=True,
            text=True,
        )
    if needs_checkout:
        subprocess.run(
            ["git", "-C", str(checkout), "checkout", "--detach", pin.commit],
            check=True,
            timeout=120,
            capture_output=True,
            text=True,
        )
    actual = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if actual != pin.commit:
        raise RuntimeError(
            f"Pinned checkout mismatch for {source}: expected {pin.commit}, got {actual}"
        )
    return checkout


def load_pinned_corpus(
    pins_path: Path, cache_dir: Path, *, fetch_missing: bool = True
) -> PinnedCorpus:
    """Load local docs only after verifying every repository matches the pin manifest."""
    pins = read_pins(pins_path)
    documents: dict[tuple[str, str], str] = {}
    sections: list[SourceSection] = []
    for source, pin in pins.items():
        checkout = cache_dir / source
        if fetch_missing or (checkout / ".git").exists():
            checkout = checkout_pinned_source(source, pin, cache_dir)
        elif not (checkout / ".git").exists():
            raise FileNotFoundError(
                f"Pinned corpus for {source} is missing at {checkout}; "
                "run eval-generate to fetch it."
            )
        root = checkout / pin.docs_path
        if not root.is_dir():
            raise FileNotFoundError(f"Pinned docs directory does not exist: {root}")
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in {".md", ".mdx", ".rst"}:
                continue
            body = clean_text(path.read_text(encoding="utf-8", errors="replace"))
            if not body:
                continue
            relative = path.relative_to(root).as_posix()
            url = f"{pin.base_url}/{quote(relative, safe='/')}"
            documents[(source, url)] = body
            title = path.stem.replace("_", " ").replace("-", " ").title()
            sections.extend(_split_sections(source, url, body, title, pin.version, pin.license))
    version = "docs-" + "-".join(
        f"{source}-{pin.commit[:12]}" for source, pin in sorted(pins.items())
    )
    return PinnedCorpus(pins, version, documents, tuple(sections))


def _split_sections(
    source: str, url: str, text: str, title: str, version: str, license_name: str
) -> list[SourceSection]:
    """Split Markdown/RST text into stable heading paths without crossing code fences."""
    headings: list[str] = []
    sections: list[SourceSection] = []
    lines: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(lines).strip()
        if content:
            sections.append(
                SourceSection(
                    source,
                    url,
                    tuple(headings) or (title,),
                    content,
                    version,
                    license_name,
                )
            )

    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line) if not in_fence else None
        if match:
            flush()
            level = len(match.group(1))
            headings = headings[: level - 1]
            headings.append(match.group(2))
            lines = []
        else:
            lines.append(line)
    flush()
    return sections or [SourceSection(source, url, (title,), text, version, license_name)]


def to_bm25_passages(corpus: PinnedCorpus) -> list[CorpusPassage]:
    """Prepare local documentation sections for unanswerable-candidate screening."""
    return [
        CorpusPassage(source=section.source, url=section.url, text=section.text)
        for section in corpus.sections
    ]
