"""Extend a reviewed provisional dataset with local, handwritten unanswerables."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docspilot.eval.corpus import load_pinned_corpus, to_bm25_passages
from docspilot.eval.dataset import (
    CandidatePayload,
    DatasetHeader,
    DatasetItem,
    FilterReport,
    GeneratedWith,
    LocalBM25Searcher,
    UnanswerableTriageRecord,
    corpus_version,
    deduplicate_questions,
    file_sha256,
    filter_candidates,
    load_jsonl,
    make_item,
)
from docspilot.eval.prepare import (
    MINIMUM_TOTAL,
    MINIMUM_UNANSWERABLE,
    _rename_staged_directory,
)
from docspilot.eval.review import _PROVISIONAL_NOTICE, _dataset_is_sealed
from docspilot.retrieval.components import SentenceTransformerEmbedder


@dataclass(frozen=True)
class ExtensionPlan:
    """Read-only extension result; writing is an explicit second step."""

    source_dir: Path
    questions_path: Path
    output_dir: Path
    source_hashes: dict[str, str]
    questions_sha256: str
    source_manifest_sha256: str
    source_decisions_sha256: str
    input_count: int
    total_after: int
    unanswerable_after: int
    new_candidates: tuple[DatasetItem, ...]
    accepted_items: tuple[DatasetItem, ...]
    triage_records: tuple[UnanswerableTriageRecord, ...]
    dropped: dict[str, int]
    filter_report: FilterReport
    write: bool

    def summary(self) -> dict[str, Any]:
        """Return a deterministic summary without printing question contents."""
        return {
            "mode": "written" if self.write else "preview",
            "source_directory": str(self.source_dir),
            "output_directory": str(self.output_dir),
            "input_questions": self.input_count,
            "unique_candidates": len(self.new_candidates),
            "accepted_candidates": len(self.accepted_items),
            "dropped": dict(sorted(self.dropped.items())),
            "source_review_decisions_sha256": self.source_decisions_sha256,
            "current_total": self.total_after,
            "current_minimums_would_be_met": (
                self.total_after >= MINIMUM_TOTAL
                and self.unanswerable_after >= MINIMUM_UNANSWERABLE
            ),
        }


def extend_dataset(
    *,
    source_dir: Path,
    questions_path: Path,
    corpus_cache: Path,
    output_dir: Path | None = None,
    write: bool = False,
    embedding_model: str = "BAAI/bge-small-en-v1.5",
) -> ExtensionPlan:
    """Preview or create a new provisional directory without changing the source."""
    source = source_dir.resolve()
    input_path = questions_path.resolve()
    if _dataset_is_sealed(source):
        raise PermissionError(
            "Extension requires a valid provisional dataset; sealed sources are read-only."
        )
    source_hashes = _validate_provisional_source(source)
    input_bytes = input_path.read_bytes()
    questions_sha256 = hashlib.sha256(input_bytes).hexdigest()
    source_manifest_bytes = (source / "manifest.json").read_bytes()
    source_decisions_path = source / "review_decisions.jsonl"
    source_decisions_bytes = (
        source_decisions_path.read_bytes() if source_decisions_path.is_file() else b""
    )
    source_manifest_sha256 = hashlib.sha256(source_manifest_bytes).hexdigest()
    source_decisions_sha256 = hashlib.sha256(source_decisions_bytes).hexdigest()
    header = DatasetHeader.model_validate_json((source / "header.json").read_text(encoding="utf-8"))
    output = _output_path(
        source,
        output_dir,
        hashlib.sha256(
            (source_manifest_sha256 + source_hashes["tuning.jsonl"] + questions_sha256).encode()
        ).hexdigest()[:12],
    )
    corpus = load_pinned_corpus(source / "corpus-pins.yaml", corpus_cache, fetch_missing=False)
    if corpus.corpus_version != header.corpus_version:
        raise ValueError("Pinned corpus does not match the provisional dataset corpus_version")
    if not corpus.pins:
        raise ValueError("Pinned corpus has no configured sources")

    rows = _read_human_questions(input_bytes, set(corpus.pins))
    raw_items = load_jsonl(source / "raw_candidates.jsonl")
    tuning_items = load_jsonl(source / "tuning.jsonl")
    raw_by_id = {item.id: item for item in raw_items}
    new_candidates: list[DatasetItem] = []
    seen_ids = set(raw_by_id)
    duplicate_ids = 0
    for row in rows:
        candidate = _human_item(row, header.corpus_version)
        if candidate.id in seen_ids:
            duplicate_ids += 1
            continue
        seen_ids.add(candidate.id)
        new_candidates.append(candidate)

    section_paths: dict[tuple[str, str], set[tuple[str, ...]]] = {}
    for section in corpus.sections:
        section_paths.setdefault((section.source, section.url), set()).add(section.heading_path)
    embedder = SentenceTransformerEmbedder(embedding_model, local_files_only=True)
    filtered, report, triage_records = filter_candidates(
        new_candidates,
        corpus.documents,
        LocalBM25Searcher(to_bm25_passages(corpus)),
        embedder,
        section_paths=section_paths,
    )
    # Existing raw records, including rejected items, are the first dedupe representatives.
    combined_kept, _ = deduplicate_questions([*raw_items, *filtered], embedder)
    kept_ids = {item.id for item in combined_kept}
    accepted = [item for item in filtered if item.id in kept_ids]
    cross_duplicates = len(filtered) - len(accepted)
    dropped = dict(report.dropped)
    dropped["duplicate_item_id"] = duplicate_ids
    dropped["near_duplicate_question"] = (
        dropped.get("near_duplicate_question", 0) + cross_duplicates
    )
    updated_report = _merge_filter_report(
        source / "filter_report.json",
        len(new_candidates),
        len(tuning_items) + len(accepted),
        dropped,
    )
    plan = ExtensionPlan(
        source_dir=source,
        questions_path=input_path,
        output_dir=output,
        source_hashes=source_hashes,
        questions_sha256=questions_sha256,
        source_manifest_sha256=source_manifest_sha256,
        source_decisions_sha256=source_decisions_sha256,
        input_count=len(rows),
        total_after=len(tuning_items) + len(accepted),
        unanswerable_after=sum(not item.answerable for item in tuning_items) + len(accepted),
        new_candidates=tuple(new_candidates),
        accepted_items=tuple(accepted),
        triage_records=tuple(triage_records.values()),
        dropped=dropped,
        filter_report=updated_report,
        write=write,
    )
    if output.exists():
        raise FileExistsError(f"Extension output already exists: {output}")
    if write:
        if not accepted:
            raise ValueError(
                "No handwritten candidate survived validation; no extension was written"
            )
        _write_extension(plan, corpus.corpus_version)
    return plan


def _read_human_questions(data: bytes, valid_sources: set[str]) -> list[dict[str, str]]:
    """Parse JSONL rows containing exactly a source name and question string."""
    rows: list[dict[str, str]] = []
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Malformed handwritten question at line {line_number}") from error
        if not isinstance(record, dict) or set(record) != {"source", "question"}:
            raise ValueError(
                f"Handwritten question at line {line_number} must contain only source and question"
            )
        source, question = record["source"], record["question"]
        if not isinstance(source, str) or source not in valid_sources:
            raise ValueError(
                f"Unknown source at handwritten question line {line_number}; "
                f"valid sources: {', '.join(sorted(valid_sources))}"
            )
        if not isinstance(question, str):
            raise ValueError(
                f"Question at handwritten question line {line_number} must be a string"
            )
        rows.append({"source": source, "question": question.strip()})
    if not rows:
        raise ValueError("Handwritten question file contains no records")
    return rows


def _human_item(row: dict[str, str], corpus_version_value: str) -> DatasetItem:
    """Build an unverified item with stable human-source metadata and ID."""
    digest_payload = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    generated = GeneratedWith(
        provider="human",
        model="manual-entry-v1",
        prompt_hash=hashlib.sha256(digest_payload.encode("utf-8")).hexdigest(),
    )
    return make_item(
        CandidatePayload(question=row["question"]),
        source=row["source"],
        category="unanswerable",
        answerable=False,
        generated_with=generated,
        corpus_version_value=corpus_version_value,
    )


def _validate_provisional_source(source: Path) -> dict[str, str]:
    """Verify provisional hashes and review-log consistency without changing the source."""
    manifest_path = source / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Extension source must have a provisional manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("notice") != _PROVISIONAL_NOTICE:
        raise ValueError("Extension source is not explicitly provisional")
    if manifest.get("input_file") != "raw_candidates.jsonl":
        raise ValueError("Provisional source must identify raw_candidates.jsonl as its input")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("Provisional manifest has no file hash map")
    hashes: dict[str, str] = {}
    for name, expected in files.items():
        if not isinstance(name, str) or Path(name).name != name or not isinstance(expected, str):
            raise ValueError("Provisional manifest has an invalid file entry")
        path = source / name
        actual = file_sha256(path)
        if actual != expected:
            raise ValueError(f"Provisional file hash mismatch: {name}")
        hashes[name] = actual
    hashes["manifest.json"] = file_sha256(manifest_path)
    if manifest.get("input_sha256") != hashes.get("raw_candidates.jsonl"):
        raise ValueError("Provisional raw candidate hash does not match its manifest")
    header = DatasetHeader.model_validate_json((source / "header.json").read_text(encoding="utf-8"))
    if manifest.get("corpus_version") != header.corpus_version:
        raise ValueError("Provisional manifest and header corpus versions do not match")
    if corpus_version(header.corpora) != header.corpus_version:
        raise ValueError("Provisional header corpus pins do not match its corpus_version")
    expected_pins = {
        name: pin.model_dump(mode="json") for name, pin in sorted(header.corpora.items())
    }
    if manifest.get("corpus_pins") != expected_pins:
        raise ValueError("Provisional manifest corpus pins do not match the header")
    for filename in ("tuning.jsonl", "test.jsonl"):
        if header.files.get(filename) != hashes.get(filename):
            raise ValueError(f"Provisional header hash mismatch: {filename}")
    if (source / "test.jsonl").stat().st_size != 0:
        raise ValueError("Extension source must be provisional with an empty test split")
    raw_items = load_jsonl(source / "raw_candidates.jsonl")
    tuning = load_jsonl(source / "tuning.jsonl")
    raw_ids = [item.id for item in raw_items]
    if len(raw_ids) != len(set(raw_ids)):
        raise ValueError("Provisional raw candidates contain duplicate IDs")
    raw_by_id = {item.id: item for item in raw_items}
    if any(item.id not in raw_by_id or item.split != "tuning" for item in tuning):
        raise ValueError("Provisional tuning items must belong to raw provenance and tuning split")
    decision_path = source / "review_decisions.jsonl"
    if decision_path.is_file():
        hashes["review_decisions.jsonl"] = file_sha256(decision_path)
        seen: set[str] = set()
        for line_number, line in enumerate(
            decision_path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or record.get("id") not in raw_by_id:
                raise ValueError(f"Invalid review decision at line {line_number}")
            item_id = str(record["id"])
            if item_id in seen:
                raise ValueError(f"Multiple review decisions for item ID: {item_id}")
            seen.add(item_id)
            action = record.get("action")
            if action not in {"accepted", "edited", "rejected"}:
                raise ValueError(f"Invalid review action at line {line_number}")
            if action in {"accepted", "edited"} and not any(
                item.id == item_id and item.verified and item.verified_by == record.get("reviewer")
                for item in tuning
            ):
                raise ValueError(f"Accepted review decision disagrees with tuning item: {item_id}")
            if action == "rejected" and any(item.id == item_id for item in tuning):
                raise ValueError(f"Rejected item is still in provisional tuning: {item_id}")
        if any(item.verified and item.id not in seen for item in tuning):
            raise ValueError("Verified provisional item has no review decision")
    return hashes


def _output_path(source: Path, output_dir: Path | None, suffix: str) -> Path:
    """Choose a sibling directory and reject overlaps or destinations that exist."""
    destination = (
        output_dir.resolve()
        if output_dir is not None
        else source.parent / f"{source.name}-extended-{suffix}"
    )
    if destination.parent != source.parent or destination == source:
        raise ValueError("Extension output must be a new sibling directory of the source")
    if destination.exists():
        raise FileExistsError(f"Extension output already exists: {destination}")
    return destination


def _merge_filter_report(
    path: Path,
    additional_input_count: int,
    prepared_count: int,
    additional_drops: dict[str, int],
) -> FilterReport:
    """Accumulate automatic filter counts while preserving prior report entries."""
    existing = FilterReport.model_validate_json(path.read_text(encoding="utf-8"))
    dropped = Counter(existing.dropped)
    dropped.update(additional_drops)
    return FilterReport(
        input_count=existing.input_count + additional_input_count,
        dropped=dict(sorted(dropped.items())),
        output_count=prepared_count,
    )


def _write_extension(
    plan: ExtensionPlan,
    expected_corpus_version: str,
) -> None:
    """Atomically write a sibling provisional version, leaving the source untouched."""
    source, destination = plan.source_dir, plan.output_dir
    if destination.exists():
        raise FileExistsError(f"Extension output already exists: {destination}")
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=source.parent))
    try:
        for path in source.iterdir():
            if path.is_file():
                shutil.copyfile(path, staging / path.name)
        _append_jsonl_bytes(staging / "raw_candidates.jsonl", plan.new_candidates)
        _append_jsonl_bytes(staging / "tuning.jsonl", plan.accepted_items)
        _append_jsonl_values(staging / "unanswerable_triage.jsonl", plan.triage_records)
        report_path = staging / "filter_report.json"
        report_path.write_text(
            json.dumps(plan.filter_report.model_dump(mode="json"), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        header_path = staging / "header.json"
        header = DatasetHeader.model_validate_json(header_path.read_text(encoding="utf-8"))
        header = header.model_copy(
            update={
                "dataset_version": destination.name,
                "files": {
                    "tuning.jsonl": file_sha256(staging / "tuning.jsonl"),
                    "test.jsonl": file_sha256(staging / "test.jsonl"),
                },
            }
        )
        header_path.write_text(header.model_dump_json(indent=2) + "\n", encoding="utf-8")
        manifest_path = staging / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        tuning = load_jsonl(staging / "tuning.jsonl")
        raw = load_jsonl(staging / "raw_candidates.jsonl")
        triage_path = staging / "unanswerable_triage.jsonl"
        triage = [
            json.loads(line)
            for line in triage_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        triage_statuses = Counter(record["status"] for record in triage)
        raw_by_id = {item.id: item for item in raw}
        source_status = Counter(
            (raw_by_id[str(record["id"])].source, record["status"]) for record in triage
        )
        source_names = set(manifest["corpus_pins"])
        manifest["input_sha256"] = file_sha256(staging / "raw_candidates.jsonl")
        manifest["counts"] = {
            "raw_candidates": len(raw),
            "prepared_items": len(tuning),
            "triage_by_status": dict(sorted(triage_statuses.items())),
            "prepared_by_source": dict(sorted(Counter(item.source for item in tuning).items())),
            "prepared_by_answerability": dict(
                sorted(
                    Counter(
                        "answerable" if item.answerable else "unanswerable" for item in tuning
                    ).items()
                )
            ),
            "triage_by_source_and_status": {
                source_name: {
                    status: source_status[(source_name, status)]
                    for status in sorted(triage_statuses)
                }
                for source_name in sorted(source_names)
            },
            "triage_by_answerability": {"unanswerable": dict(sorted(triage_statuses.items()))},
            "deduplicated": int(manifest["counts"].get("deduplicated", 0))
            + plan.dropped.get("near_duplicate_question", 0),
            "filter_drops": dict(sorted(plan.filter_report.dropped.items())),
        }
        unanswerable_count = sum(not item.answerable for item in tuning)
        manifest["current_minimums"] = {
            "required_total": MINIMUM_TOTAL,
            "required_unanswerable": MINIMUM_UNANSWERABLE,
            "would_be_met": len(tuning) >= MINIMUM_TOTAL
            and unanswerable_count >= MINIMUM_UNANSWERABLE,
        }
        prior_extensions = manifest.get("extensions", [])
        if not isinstance(prior_extensions, list):
            raise ValueError("Provisional extension history is malformed")
        prior_extensions.append(
            {
                "source_dataset_version": DatasetHeader.model_validate_json(
                    (source / "header.json").read_text(encoding="utf-8")
                ).dataset_version,
                "source_manifest_sha256": plan.source_manifest_sha256,
                "source_review_decisions_sha256": plan.source_decisions_sha256,
                "human_questions_sha256": plan.questions_sha256,
                "question_count": plan.input_count,
                "candidate_count": len(plan.new_candidates),
                "accepted_count": len(plan.accepted_items),
                "dropped_counts": dict(sorted(plan.dropped.items())),
            }
        )
        manifest["extensions"] = prior_extensions
        manifest["files"] = {
            name: file_sha256(staging / name)
            for name in (
                "raw_candidates.jsonl",
                "corpus-pins.yaml",
                "tuning.jsonl",
                "test.jsonl",
                "unanswerable_triage.jsonl",
                "filter_report.json",
                "header.json",
            )
        }
        manifest_path.write_text(
            json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if any(
            not (source / name).is_file() or file_sha256(source / name) != expected
            for name, expected in plan.source_hashes.items()
        ):
            raise RuntimeError(
                "Provisional source changed during extension; no output was published"
            )
        if hashlib.sha256(plan.questions_path.read_bytes()).hexdigest() != plan.questions_sha256:
            raise RuntimeError(
                "Handwritten question file changed during extension; no output was published"
            )
        if destination.exists():
            raise FileExistsError(f"Extension output already exists: {destination}")
        if file_sha256(staging / "test.jsonl") != file_sha256(source / "test.jsonl"):
            raise RuntimeError("Extension changed the provisional test split")
        if (staging / "corpus-pins.yaml").read_bytes() != (
            source / "corpus-pins.yaml"
        ).read_bytes():
            raise RuntimeError("Extension changed the corpus pins")
        if corpus_version(header.corpora) != expected_corpus_version:
            raise RuntimeError("Extension output corpus metadata changed unexpectedly")
        _rename_staged_directory(staging, destination, output_label="Extension output")
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _append_jsonl_bytes(path: Path, items: tuple[DatasetItem, ...]) -> None:
    """Append item records while preserving all existing bytes exactly."""
    _append_bytes(path, b"".join(item.model_dump_json().encode("utf-8") + b"\n" for item in items))


def _append_jsonl_values(path: Path, values: tuple[UnanswerableTriageRecord, ...]) -> None:
    """Append deterministic triage records without rewriting the existing file."""
    _append_bytes(
        path,
        b"".join(
            json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            )
            + b"\n"
            for value in values
        ),
    )


def _append_bytes(path: Path, data: bytes) -> None:
    """Append bytes, inserting only a separator if the original lacks a final newline."""
    if not data:
        return
    with path.open("a+b") as output:
        output.seek(0, os.SEEK_END)
        if output.tell() > 0:
            output.seek(-1, os.SEEK_END)
            if output.read(1) != b"\n":
                output.seek(0, os.SEEK_END)
                output.write(b"\n")
        output.seek(0, os.SEEK_END)
        output.write(data)
