"""Load documentation trees described by sources.yaml."""

import re
import subprocess
from pathlib import Path
from urllib.parse import quote

import yaml

from docspilot.ingest.models import Document


def clean_text(text: str) -> str:
    """Remove common navigation and boilerplate while retaining headings and code."""
    text = re.sub(
        r"(?m)^\s*\[?(?:Edit this page|Next|Previous|On this page)\]?\s*$", "", text, flags=re.I
    )
    text = re.sub(r"(?m)^\s*[-*]\s+\[[^\]]+\]\([^)]*\)\s*$", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_source(config_path: Path, source: str, cache_dir: Path) -> list[Document]:
    """Clone or update an upstream docs repository and load supported text files."""
    config: dict[str, dict[str, str]] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if source not in config:
        raise ValueError(f"Unknown source {source!r}; configured sources: {', '.join(config)}")
    item = config[source]
    checkout = cache_dir / source
    if (checkout / ".git").exists():
        subprocess.run(["git", "-C", str(checkout), "pull", "--ff-only"], check=True, timeout=120)
    else:
        checkout.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", item["repo"], str(checkout)], check=True, timeout=300
        )
    root = checkout / item["docs_path"]
    if not root.exists():
        raise FileNotFoundError(f"Configured documentation path does not exist: {root}")
    extensions = {".md", ".mdx", ".rst"}
    documents: list[Document] = []
    for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in extensions):
        text = clean_text(path.read_text(encoding="utf-8", errors="replace"))
        if not text:
            continue
        rel = path.relative_to(root).as_posix()
        title = path.stem.replace("_", " ").replace("-", " ").title()
        documents.append(
            Document(
                source,
                f"{item['base_url']}/{quote(rel, safe='/')}",
                item["version"],
                item["license"],
                title,
                text,
            )
        )
    return documents
