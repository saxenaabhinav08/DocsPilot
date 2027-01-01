"""Create a separate schema-v2 provisional copy of a v1 dataset.

Publication uses a sibling staging directory and ``os.rename``. On POSIX, a
concurrent publisher can replace an empty destination directory between the
last existence check and rename; this is a documented residual race.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from docspilot.eval.dataset import (
    ANSWERABILITY_POLICY_VERSION,
    DatasetHeaderV2,
    DatasetItem,
    DatasetItemV2,
    convert_v1_item_to_v2_provisional,
    file_sha256,
    load_dataset_header,
    load_jsonl,
    load_split,
    verify_finalized_manifest,
)
from docspilot.eval.ledger import (
    ConvertedV1SourceRef,
    append,
    canonical_record_fingerprint,
    make_revision_spec,
    replay,
)
from docspilot.eval.prepare import _rename_prepared_directory

POLICY_VERSION = ANSWERABILITY_POLICY_VERSION
TOOL_VERSION = "2.2"
ACTOR = "converter:schema-v2"


def convert_v1_dataset(
    *, source_dir: Path, output_dir: Path, timestamp: datetime | None = None
) -> Path:
    """Convert v1 into a new v2 provisional directory without editing the source."""
    if os.path.lexists(output_dir):
        raise FileExistsError(f"Conversion destination already exists: {output_dir}")
    source_resolved = source_dir.resolve(strict=True)
    destination_resolved = output_dir.resolve(strict=False)
    if destination_resolved == source_resolved or source_resolved in destination_resolved.parents:
        raise ValueError("Conversion destination must not be inside the source directory")
    header_path = source_dir / "header.json"
    header = load_dataset_header(header_path)
    if header.schema_version != "1.0":
        raise ValueError("eval-convert-v2 accepts only schema-v1 source datasets")
    if (source_dir / "manifest.json").exists():
        from docspilot.eval.review import _dataset_is_sealed

        if _dataset_is_sealed(source_dir) and not verify_finalized_manifest(source_dir):
            raise ValueError("Source has invalid finalization metadata; conversion refused")

    source_files = sorted(path for path in source_dir.iterdir() if path.is_file())
    fingerprints = {path.name: file_sha256(path) for path in source_files}
    source_id = header.dataset_version
    records_by_split: dict[str, list[DatasetItem]] = {}
    for split in ("tuning", "test"):
        path = source_dir / f"{split}.jsonl"
        if not path.exists():
            records_by_split[split] = []
        elif header.files.get(f"{split}.jsonl") != file_sha256(path):
            raise ValueError(f"Source dataset {split}.jsonl hash is missing or invalid")
        elif split == "test":
            if not path.read_bytes().strip():
                records_by_split[split] = []
            else:
                records_by_split[split] = load_split(
                    source_dir,
                    split,
                    final=True,
                    allow_unsealed_legacy=not (source_dir / "manifest.json").exists(),
                )
        else:
            records_by_split[split] = load_jsonl(path)
    log_path = source_dir / "review_decisions.jsonl"
    log_bytes = log_path.read_bytes() if log_path.exists() else b""
    log_hash = hashlib.sha256(log_bytes).hexdigest()
    now = timestamp or datetime.now(UTC)
    if now.tzinfo is None or now.utcoffset() != UTC.utcoffset(now):
        raise ValueError("Conversion timestamp must be timezone-aware UTC")
    now = now.astimezone(UTC)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.stage-", dir=output_dir.parent))
    published = False
    try:
        all_items: list[DatasetItemV2] = []
        for split in ("tuning", "test"):
            for item in records_by_split[split]:
                converted = convert_v1_item_to_v2_provisional(item).model_copy(
                    update={"split": split}
                )
                all_items.append(converted)
        _write_v2_items(
            staging / "tuning.jsonl", [item for item in all_items if item.split == "tuning"]
        )
        _write_v2_items(
            staging / "test.jsonl", [item for item in all_items if item.split == "test"]
        )
        if log_path.exists():
            shutil.copyfile(log_path, staging / "review_decisions.jsonl")
        shutil.copyfile(source_dir / "corpus-pins.yaml", staging / "corpus-pins.yaml")
        (staging / "ledger" / "events").mkdir(parents=True)
        header_v2 = DatasetHeaderV2(
            schema_version="2.0",
            answerability_policy_version=POLICY_VERSION,
            dataset_version=f"{source_id}-v2-provisional",
            corpus_version=header.corpus_version,
            seed=header.seed,
            test_fraction=header.test_fraction,
            corpora=header.corpora,
            files={
                "tuning.jsonl": file_sha256(staging / "tuning.jsonl"),
                "test.jsonl": file_sha256(staging / "test.jsonl"),
            },
        )
        (staging / "header.json").write_text(
            header_v2.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        provenance: dict[str, Any] = {
            "source_directory": source_dir.name,
            "source_file_sha256": dict(sorted(fingerprints.items())),
            "answerability_policy_version": POLICY_VERSION,
            "tool_version": TOOL_VERSION,
            "historical_decision_log_sha256": log_hash,
        }
        (staging / "conversion_provenance.json").write_text(
            json.dumps(provenance, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        counts = {
            "schema_version": "2.0",
            "total": len(all_items),
            "by_split": {
                "test": sum(item.split == "test" for item in all_items),
                "tuning": sum(item.split == "tuning" for item in all_items),
            },
            "verified": 0,
            "unverified": len(all_items),
            "unresolved_answerability": len(all_items),
        }
        (staging / "counts.json").write_text(
            json.dumps(counts, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )

        source_lines = {
            split: (source_dir / f"{split}.jsonl").read_bytes().splitlines()
            if (source_dir / f"{split}.jsonl").exists()
            else []
            for split in ("tuning", "test")
        }
        state = replay(staging / "ledger")
        for split in ("tuning", "test"):
            for line_number, item in enumerate(records_by_split[split]):
                raw_line = source_lines[split][line_number]
                source_ref = ConvertedV1SourceRef(
                    origin="converted_v1",
                    source_dataset_id=source_id,
                    source_item_id=item.id,
                    source_file_name=f"{split}.jsonl",
                    v1_record_fingerprint=canonical_record_fingerprint(item),
                    source_file_sha256=fingerprints[f"{split}.jsonl"],
                    source_line_sha256=hashlib.sha256(raw_line).hexdigest(),
                    decision_log_sha256=log_hash,
                )
                spec = make_revision_spec(
                    all_items[len(state.events)],
                    answerability_policy_version=POLICY_VERSION,
                    source_ref=source_ref,
                    actor=ACTOR,
                    state=state,
                )
                append(staging / "ledger", spec, clock=lambda: now)
                state = replay(staging / "ledger")

        current = sorted(path for path in source_dir.iterdir() if path.is_file())
        if {path.name: file_sha256(path) for path in current} != fingerprints:
            raise RuntimeError("Source files changed during conversion; publication refused")
        if os.path.lexists(output_dir):
            raise FileExistsError(
                f"Conversion destination appeared before publication: {output_dir}"
            )
        _rename_prepared_directory(staging, output_dir)
        published = True

        parsed_header = load_dataset_header(output_dir / "header.json")
        replayed = replay(output_dir / "ledger")
        if (
            parsed_header.schema_version != "2.0"
            or len(replayed.items) != len(all_items)
            or len(replayed.events) != len(all_items)
            or any(event.event_type != "annotation_revision" for event in replayed.events)
        ):
            raise RuntimeError(f"Published conversion failed sanity verification: {output_dir}")
        if any(
            item.status != "unresolved" or item.effective_verified
            for item in replayed.items.values()
        ):
            raise RuntimeError(
                f"Published conversion has invalid initial ledger state: {output_dir}"
            )
        copied_log = output_dir / "review_decisions.jsonl"
        if (copied_log.read_bytes() if copied_log.exists() else b"") != log_bytes:
            raise RuntimeError(
                f"Published historical decision log differs from source: {output_dir}"
            )
        return output_dir
    finally:
        if not published and staging.exists():
            shutil.rmtree(staging)


def _write_v2_items(path: Path, items: list[DatasetItemV2]) -> None:
    """Write deterministic schema-v2 JSONL with LF line endings."""
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for item in items:
            stream.write(item.model_dump_json() + "\n")
