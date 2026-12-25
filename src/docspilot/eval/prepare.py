"""Build isolated, provisional review files from already-saved dataset candidates."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from docspilot.eval.corpus import PinnedCorpus, load_pinned_corpus, to_bm25_passages
from docspilot.eval.dataset import (
    TRIAGE_IDF_CUTOFF,
    TRIAGE_TOP_K,
    TRIAGE_VERSION,
    DatasetHeader,
    DatasetItem,
    FilterReport,
    LocalBM25Searcher,
    UnanswerableTriageRecord,
    corpus_version,
    filter_candidates,
    load_jsonl,
    write_jsonl,
)
from docspilot.retrieval.components import SentenceTransformerEmbedder

MINIMUM_TOTAL = 200
MINIMUM_UNANSWERABLE = 40
_WINDOWS_RENAME_DELAYS_SECONDS = (0.05, 0.1, 0.2, 0.4)


def prepare_dataset(
    *,
    dataset_root: Path,
    corpus_cache: Path,
    rebuild_to: Path | None = None,
    embedding_model: str = "BAAI/bge-small-en-v1.5",
) -> tuple[Path, dict[str, Any]]:
    """Filter saved candidates into a separate atomic provisional review directory."""
    raw_path = dataset_root / "raw_candidates.jsonl"
    pins_path = dataset_root / "corpus-pins.yaml"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Saved raw candidates are missing: {raw_path}")
    if not pins_path.is_file():
        raise FileNotFoundError(f"Corpus pin file is missing: {pins_path}")
    input_hash = _sha256(raw_path)
    prepared_root = (dataset_root / "prepared").resolve()
    destination = (
        rebuild_to.resolve()
        if rebuild_to is not None
        else prepared_root / f"provisional-{input_hash[:12]}"
    )
    if not _is_relative_to(destination, prepared_root):
        raise ValueError(f"Prepared output must be under {prepared_root}")
    if destination.exists():
        raise FileExistsError(
            f"Prepared output already exists: {destination}. Review data may be present; "
            "choose --rebuild-to with a new directory to preserve it."
        )

    candidates = load_jsonl(raw_path)
    corpus = load_pinned_corpus(pins_path, corpus_cache, fetch_missing=False)
    expected_corpus_version = corpus_version(corpus.pins)
    if any(item.corpus_version != expected_corpus_version for item in candidates):
        raise ValueError(
            "Saved raw candidates do not match the locally pinned corpus; "
            "prepare requires matching corpus_version values."
        )

    section_paths: dict[tuple[str, str], set[tuple[str, ...]]] = defaultdict(set)
    for section in corpus.sections:
        section_paths[(section.source, section.url)].add(section.heading_path)
    local_embedder = SentenceTransformerEmbedder(embedding_model, local_files_only=True)
    kept, report, triage_records = filter_candidates(
        candidates,
        corpus.documents,
        LocalBM25Searcher(to_bm25_passages(corpus)),
        local_embedder,
        section_paths=section_paths,
    )
    prepared_items = [
        item.model_copy(update={"split": "tuning", "verified": False}) for item in kept
    ]
    item_by_id = {item.id: item for item in candidates}
    triage_counts = Counter(record["status"] for record in triage_records.values())
    triage_source_counts = Counter(
        (item_by_id[item_id].source, record["status"]) for item_id, record in triage_records.items()
    )
    prepared_source_counts = Counter(item.source for item in prepared_items)
    prepared_answerability_counts = Counter(
        "answerable" if item.answerable else "unanswerable" for item in prepared_items
    )
    prepared_unanswerable = prepared_answerability_counts["unanswerable"]
    manifest: dict[str, Any] = {
        "manifest_version": "1.0",
        "notice": "provisional: not finalized, minimums not applied",
        "input_file": raw_path.name,
        "input_sha256": input_hash,
        "triage_version": TRIAGE_VERSION,
        "triage_parameters": {
            "idf_cutoff": TRIAGE_IDF_CUTOFF,
            "top_k": TRIAGE_TOP_K,
            "stemmer_rule": "ies,ing,ed,es,s,ly",
            "page_count": len(corpus.documents),
        },
        "corpus_version": expected_corpus_version,
        "corpus_pins": {
            source: pin.model_dump(mode="json") for source, pin in sorted(corpus.pins.items())
        },
        "embedding_model": embedding_model,
        "counts": {
            "raw_candidates": len(candidates),
            "prepared_items": len(prepared_items),
            "triage_by_status": dict(sorted(triage_counts.items())),
            "prepared_by_source": dict(sorted(prepared_source_counts.items())),
            "prepared_by_answerability": dict(sorted(prepared_answerability_counts.items())),
            "triage_by_source_and_status": {
                source: {
                    status: triage_source_counts[(source, status)]
                    for status in sorted(triage_counts)
                }
                for source in sorted(corpus.pins)
            },
            "triage_by_answerability": {"unanswerable": dict(sorted(triage_counts.items()))},
            "deduplicated": report.dropped["near_duplicate_question"],
            "filter_drops": dict(sorted(report.dropped.items())),
        },
        "current_minimums": {
            "required_total": MINIMUM_TOTAL,
            "required_unanswerable": MINIMUM_UNANSWERABLE,
            "would_be_met": len(prepared_items) >= MINIMUM_TOTAL
            and prepared_unanswerable >= MINIMUM_UNANSWERABLE,
        },
    }
    return _write_prepared_directory(
        destination=destination,
        prepared_root=prepared_root,
        raw_path=raw_path,
        pins_path=pins_path,
        raw_hash=input_hash,
        items=prepared_items,
        triage_records=triage_records,
        report=report,
        manifest=manifest,
        corpus=corpus,
    )


def _write_prepared_directory(
    *,
    destination: Path,
    prepared_root: Path,
    raw_path: Path,
    pins_path: Path,
    raw_hash: str,
    items: list[DatasetItem],
    triage_records: dict[str, UnanswerableTriageRecord],
    report: FilterReport,
    manifest: dict[str, Any],
    corpus: PinnedCorpus,
) -> tuple[Path, dict[str, Any]]:
    """Write every prepared artifact to a sibling temporary directory, then rename."""
    if destination.exists():
        raise FileExistsError(f"Prepared output already exists: {destination}")
    prepared_root_existed = prepared_root.exists()
    prepared_root.mkdir(parents=True, exist_ok=True)
    temp_path = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=prepared_root))
    try:
        tuning_path = temp_path / "tuning.jsonl"
        test_path = temp_path / "test.jsonl"
        triage_path = temp_path / "unanswerable_triage.jsonl"
        report_path = temp_path / "filter_report.json"
        write_jsonl(tuning_path, items)
        write_jsonl(test_path, [])
        triage_path.write_text(
            "".join(
                json.dumps(triage_records[item_id], sort_keys=True, separators=(",", ":")) + "\n"
                for item_id in sorted(triage_records)
            ),
            encoding="utf-8",
        )
        report_path.write_text(
            json.dumps(report.model_dump(mode="json"), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        shutil.copyfile(raw_path, temp_path / raw_path.name)
        shutil.copyfile(pins_path, temp_path / pins_path.name)
        if _sha256(raw_path) != raw_hash:
            raise RuntimeError(
                "raw_candidates.jsonl changed during prepare; no output was published"
            )

        header = DatasetHeader(
            schema_version="1.0",
            dataset_version="m4a-prepared-1",
            corpus_version=corpus.corpus_version,
            seed=42,
            test_fraction=0.3,
            corpora=corpus.pins,
            files={
                "tuning.jsonl": _sha256(tuning_path),
                "test.jsonl": _sha256(test_path),
            },
        )
        header_path = temp_path / "header.json"
        header_path.write_text(header.model_dump_json(indent=2) + "\n", encoding="utf-8")
        manifest["files"] = {
            "raw_candidates.jsonl": raw_hash,
            "corpus-pins.yaml": _sha256(temp_path / pins_path.name),
            "tuning.jsonl": _sha256(tuning_path),
            "test.jsonl": _sha256(test_path),
            "unanswerable_triage.jsonl": _sha256(triage_path),
            "filter_report.json": _sha256(report_path),
            "header.json": _sha256(header_path),
        }
        (temp_path / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        if destination.exists():
            raise FileExistsError(f"Prepared output already exists: {destination}")
        _replace_prepared_directory(temp_path, destination)
    except Exception:
        if temp_path.exists():
            shutil.rmtree(temp_path)
        if (
            not prepared_root_existed
            and prepared_root.exists()
            and not any(prepared_root.iterdir())
        ):
            prepared_root.rmdir()
        raise
    return destination, manifest


def _replace_prepared_directory(source: Path, destination: Path) -> None:
    """Retry transient Windows sharing violations while publishing prepared output.

    Destination and source checks before retries reduce, but cannot eliminate, the
    check-then-rename race with another process.
    """
    if sys.platform != "win32":
        os.replace(source, destination)
        return

    for attempt in range(len(_WINDOWS_RENAME_DELAYS_SECONDS) + 1):
        try:
            os.replace(source, destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) != 5 or attempt == len(
                _WINDOWS_RENAME_DELAYS_SECONDS
            ):
                raise
            if destination.exists():
                raise FileExistsError(
                    f"Prepared output appeared during rename retry: {destination}"
                ) from error
            if not source.is_dir():
                raise FileNotFoundError(
                    f"Prepared staging directory disappeared during rename retry: {source}"
                ) from error
            time.sleep(_WINDOWS_RENAME_DELAYS_SECONDS[attempt])
            if destination.exists():
                raise FileExistsError(
                    f"Prepared output appeared during rename retry: {destination}"
                ) from error
            if not source.is_dir():
                raise FileNotFoundError(
                    f"Prepared staging directory disappeared during rename retry: {source}"
                ) from error


def _rename_staged_directory(
    source: Path, destination: Path, *, output_label: str = "Staged output"
) -> None:
    """Retry transient Windows sharing failures without changing rename semantics.

    This keeps ``os.rename``'s destination behavior for callers that must not
    replace an existing directory. Checks reduce, but do not eliminate, the
    check-then-rename race on POSIX when another process creates an empty target.
    """
    if sys.platform != "win32":
        os.rename(source, destination)
        return

    for attempt in range(len(_WINDOWS_RENAME_DELAYS_SECONDS) + 1):
        try:
            os.rename(source, destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) != 5 or attempt == len(
                _WINDOWS_RENAME_DELAYS_SECONDS
            ):
                raise
            if os.path.lexists(destination):
                raise FileExistsError(
                    f"{output_label} appeared during rename retry: {destination}"
                ) from error
            if not source.is_dir():
                raise FileNotFoundError(
                    f"{output_label} staging directory disappeared during rename retry: {source}"
                ) from error
            time.sleep(_WINDOWS_RENAME_DELAYS_SECONDS[attempt])
            if os.path.lexists(destination):
                raise FileExistsError(
                    f"{output_label} appeared during rename retry: {destination}"
                ) from error
            if not source.is_dir():
                raise FileNotFoundError(
                    f"{output_label} staging directory disappeared during rename retry: {source}"
                ) from error


def _rename_prepared_directory(source: Path, destination: Path) -> None:
    """Preserve the prepare-specific name and diagnostics for existing callers."""
    _rename_staged_directory(source, destination, output_label="Prepared output")


def _sha256(path: Path) -> str:
    """Hash a file without modifying it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_relative_to(path: Path, parent: Path) -> bool:
    """Return whether the resolved path is contained by the prepared root."""
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True
