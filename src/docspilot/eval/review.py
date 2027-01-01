"""Resumable manual verification for synthetic evaluation candidates."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from docspilot.eval.corpus import load_pinned_corpus
from docspilot.eval.dataset import (
    DatasetHeader,
    DatasetItem,
    evidence_context,
    file_sha256,
    force_unverified_unanswerables_to_tuning,
    load_dataset_header,
    load_jsonl,
    stratified_review_order,
    triage_status,
    verify_finalized_manifest,
    write_counts,
    write_jsonl,
)

_SEALED_STATUS_VALUES = frozenset({"sealed", "final"})
_PROVISIONAL_NOTICE = "provisional: not finalized, minimums not applied"
_FINAL_DATASET_IMMUTABLE = (
    "Finalized dataset versions are immutable; create a new dataset version for corrections. "
    "For example, run `uv run docspilot eval-prepare --dataset-root evals/datasets "
    "--rebuild-to evals/datasets/prepared/correction-v2`, then review and promote that new version."
)


def update_header_hashes(dataset_dir: Path) -> DatasetHeader:
    """Refresh split hashes after a review decision changes generated data."""
    header_path = dataset_dir / "header.json"
    header = DatasetHeader.model_validate_json(header_path.read_text(encoding="utf-8"))
    header = header.model_copy(
        update={
            "files": {
                "tuning.jsonl": file_sha256(dataset_dir / "tuning.jsonl"),
                "test.jsonl": file_sha256(dataset_dir / "test.jsonl"),
            }
        }
    )
    header_path.write_text(header.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return header


def update_tuning_header_hash(dataset_dir: Path) -> DatasetHeader:
    """Refresh only the tuning.jsonl hash, leaving the test.jsonl entry unchanged."""
    header_path = dataset_dir / "header.json"
    header = DatasetHeader.model_validate_json(header_path.read_text(encoding="utf-8"))
    header = header.model_copy(
        update={
            "files": {
                **header.files,
                "tuning.jsonl": file_sha256(dataset_dir / "tuning.jsonl"),
            }
        }
    )
    _atomic_write_text(header_path, header.model_dump_json(indent=2) + "\n")
    return header


def _atomic_write_text(path: Path, contents: str) -> None:
    """Write text via a sibling temp file so a failure leaves the original intact."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(contents, encoding="utf-8")
    temporary.replace(path)


def _dataset_is_sealed(dataset_dir: Path) -> bool:
    """Fail closed unless metadata establishes this as a tuning-only provisional dataset."""
    manifest_path = dataset_dir / "manifest.json"
    header_path = dataset_dir / "header.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return True
        if not isinstance(manifest, dict):
            return True
        if manifest.get("sealed") is True or manifest.get("finalized") is True:
            return True
        if _metadata_indicates_finalization(manifest):
            return True
        required_manifest_fields = {
            "manifest_version",
            "notice",
            "input_file",
            "input_sha256",
            "triage_version",
            "triage_parameters",
            "corpus_version",
            "corpus_pins",
            "embedding_model",
            "counts",
            "current_minimums",
            "files",
        }
        optional_manifest_fields = {"sealed", "finalized", "seal_hash", "status", "extensions"}
        if (
            not required_manifest_fields.issubset(manifest)
            or not set(manifest).issubset(required_manifest_fields | optional_manifest_fields)
            or manifest.get("manifest_version") != "1.0"
            or not isinstance(manifest.get("input_file"), str)
            or not isinstance(manifest.get("input_sha256"), str)
            or not isinstance(manifest.get("triage_version"), str)
            or not isinstance(manifest.get("triage_parameters"), dict)
            or not isinstance(manifest.get("files"), dict)
            or not isinstance(manifest.get("counts"), dict)
            or not isinstance(manifest.get("corpus_version"), str)
            or not isinstance(manifest.get("corpus_pins"), dict)
            or not isinstance(manifest.get("embedding_model"), str)
            or manifest.get("notice") != _PROVISIONAL_NOTICE
            or ("sealed" in manifest and not isinstance(manifest["sealed"], bool))
            or ("finalized" in manifest and not isinstance(manifest["finalized"], bool))
            or ("seal_hash" in manifest and not isinstance(manifest["seal_hash"], str))
            or ("status" in manifest and not isinstance(manifest["status"], str))
            or not _valid_prepare_counts(manifest.get("counts"))
            or not _valid_current_minimums(manifest.get("current_minimums"))
            or not _valid_prepare_files(manifest.get("files"))
            or ("extensions" in manifest and not _valid_extension_history(manifest["extensions"]))
        ):
            return True
    try:
        if not header_path.is_file():
            return True
    except OSError:
        return True
    try:
        header = json.loads(header_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return True
    if not isinstance(header, dict):
        return True
    if header.get("schema_version") != "1.0":
        return True
    if _metadata_indicates_finalization(header):
        return True
    if _header_declares_test_split(header):
        return True
    if not manifest_path.is_file() and header.get("notice") != _PROVISIONAL_NOTICE:
        return True
    provisional = (
        manifest.get("notice") == _PROVISIONAL_NOTICE
        if manifest_path.is_file()
        else header.get("notice") == _PROVISIONAL_NOTICE
    )
    if not provisional:
        return True
    manifest_test_count = _declared_test_count(manifest) if manifest_path.is_file() else None
    header_test_count = _declared_test_count(header)
    if manifest_test_count is False or header_test_count is False:
        return True
    if manifest_test_count not in (None, 0) or header_test_count not in (None, 0):
        return True
    header_for_validation = {
        key: value
        for key, value in header.items()
        if key
        not in {
            "notice",
            "counts",
            "split_counts",
            "by_split",
            "splits",
            "test_count",
            "test_items",
        }
    }
    try:
        DatasetHeader.model_validate(header_for_validation)
    except (TypeError, ValueError):
        return True
    # Stat only: a prepared placeholder is allowed only when it is empty.
    try:
        test_stat = (dataset_dir / "test.jsonl").stat()
    except FileNotFoundError:
        test_stat = None
    except OSError:
        return True
    if test_stat is not None and test_stat.st_size != 0:
        return True
    return False


def _metadata_indicates_finalization(metadata: dict[str, object]) -> bool:
    """Return whether metadata explicitly labels the dataset final or sealed."""
    if metadata.get("sealed") is True or metadata.get("finalized") is True:
        return True
    for key in ("status", "notice"):
        value = metadata.get(key)
        if isinstance(value, str):
            token = value.strip().split(":", 1)[0].strip().lower()
            if token in _SEALED_STATUS_VALUES or token.startswith("finalized"):
                return True
    return False


def _header_declares_test_split(header: dict[str, object]) -> bool:
    """Reject explicit split membership declarations for the sealed test split."""
    for key in ("split", "split_name", "split_type"):
        value = header.get(key)
        if isinstance(value, str) and value.strip().lower() == "test":
            return True
    test_split = header.get("test_split")
    if test_split is True or isinstance(test_split, dict):
        return True
    splits = header.get("splits")
    return isinstance(splits, list) and any(
        isinstance(split, str) and split.strip().lower() == "test" for split in splits
    )


def _declared_test_count(metadata: dict[str, object]) -> int | None | bool:
    """Read a declared test count, returning False when a declaration is invalid."""
    candidates: list[object] = []
    for key in ("test_count", "test_items"):
        if key in metadata:
            candidates.append(metadata[key])
    for key in ("counts", "split_counts", "by_split"):
        if key not in metadata:
            continue
        value = metadata[key]
        if not isinstance(value, dict):
            return False
        if "test" in value:
            candidates.append(value["test"])
        if key == "counts" and "by_split" in value:
            nested = value["by_split"]
            if not isinstance(nested, dict):
                return False
            if "test" in nested:
                candidates.append(nested["test"])
    if "splits" in metadata:
        splits = metadata["splits"]
        if isinstance(splits, dict):
            if "test" in splits:
                candidates.append(splits["test"])
        elif not isinstance(splits, list):
            return False
    if not candidates:
        return None
    parsed: list[int] = []
    for value in candidates:
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            count = value
        else:
            return False
        if count < 0:
            return False
        parsed.append(count)
    if len(set(parsed)) != 1:
        return False
    return parsed[0]


def _valid_prepare_counts(value: object) -> bool:
    """Validate the exact nested count shape emitted by prepare_dataset()."""
    if not isinstance(value, dict):
        return False
    required = {
        "raw_candidates",
        "prepared_items",
        "triage_by_status",
        "prepared_by_source",
        "prepared_by_answerability",
        "triage_by_source_and_status",
        "triage_by_answerability",
        "deduplicated",
        "filter_drops",
    }
    if set(value) != required:
        return False
    for key in ("raw_candidates", "prepared_items", "deduplicated"):
        if not _is_nonnegative_int(value[key]):
            return False
    if not _valid_count_map(value["triage_by_status"]):
        return False
    if not _valid_count_map(value["prepared_by_source"]):
        return False
    answerability = value["prepared_by_answerability"]
    if (
        not isinstance(answerability, dict)
        or any(key not in {"answerable", "unanswerable"} for key in answerability)
        or not _valid_count_map(answerability)
    ):
        return False
    source_status = value["triage_by_source_and_status"]
    if not isinstance(source_status, dict) or any(
        not _valid_count_map(statuses) for statuses in source_status.values()
    ):
        return False
    triage_by_answerability = value["triage_by_answerability"]
    if (
        not isinstance(triage_by_answerability, dict)
        or set(triage_by_answerability) != {"unanswerable"}
        or not _valid_count_map(triage_by_answerability["unanswerable"])
    ):
        return False
    return _valid_count_map(value["filter_drops"])


def _valid_current_minimums(value: object) -> bool:
    """Validate prepare's report of the unchanged finalization minimums."""
    if not isinstance(value, dict) or set(value) != {
        "required_total",
        "required_unanswerable",
        "would_be_met",
    }:
        return False
    return (
        _is_nonnegative_int(value["required_total"])
        and _is_nonnegative_int(value["required_unanswerable"])
        and isinstance(value["would_be_met"], bool)
    )


def _valid_prepare_files(value: object) -> bool:
    """Validate prepare's complete inventory of SHA-256 file hashes."""
    expected = {
        "raw_candidates.jsonl",
        "corpus-pins.yaml",
        "tuning.jsonl",
        "test.jsonl",
        "unanswerable_triage.jsonl",
        "filter_report.json",
        "header.json",
    }
    return (
        isinstance(value, dict)
        and set(value) == expected
        and all(
            isinstance(digest, str)
            and len(digest) == 64
            and all(character in "0123456789abcdefABCDEF" for character in digest)
            for digest in value.values()
        )
    )


def _valid_extension_history(value: object) -> bool:
    """Validate additive handwritten-intake provenance records in a provisional manifest."""
    if not isinstance(value, list):
        return False
    required = {
        "source_dataset_version",
        "source_manifest_sha256",
        "source_review_decisions_sha256",
        "human_questions_sha256",
        "question_count",
        "candidate_count",
        "accepted_count",
        "dropped_counts",
    }
    for record in value:
        if not isinstance(record, dict) or set(record) != required:
            return False
        if (
            not isinstance(record["source_dataset_version"], str)
            or not record["source_dataset_version"]
        ):
            return False
        for key in (
            "source_manifest_sha256",
            "source_review_decisions_sha256",
            "human_questions_sha256",
        ):
            digest = record[key]
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                return False
        if any(
            not _is_nonnegative_int(record[key])
            for key in ("question_count", "candidate_count", "accepted_count")
        ):
            return False
        dropped = record["dropped_counts"]
        if not isinstance(dropped, dict) or any(
            not isinstance(name, str) or not _is_nonnegative_int(count)
            for name, count in dropped.items()
        ):
            return False
    return True


def _valid_count_map(value: object) -> bool:
    """Return whether a map has string labels and nonnegative integer counts."""
    return isinstance(value, dict) and all(
        isinstance(key, str) and _is_nonnegative_int(count) for key, count in value.items()
    )


def _is_nonnegative_int(value: object) -> bool:
    """Exclude booleans from nonnegative integer metadata counts."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _decision_ids(dataset_dir: Path) -> set[str]:
    """Return item IDs that already have an accept/edit/reject audit record."""
    path = dataset_dir / "review_decisions.jsonl"
    if not path.is_file():
        return set()
    decided: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        record = json.loads(line)
        item_id = record.get("id")
        if isinstance(item_id, str):
            decided.add(item_id)
    return decided


def _update_tuning_manifest_hashes(dataset_dir: Path) -> None:
    """Refresh prepared-manifest hashes for files this mode wrote; never hash test.jsonl."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        return
    files = manifest.get("files")
    if not isinstance(files, dict):
        return
    updated = dict(files)
    updated["tuning.jsonl"] = file_sha256(dataset_dir / "tuning.jsonl")
    updated["header.json"] = file_sha256(dataset_dir / "header.json")
    manifest["files"] = updated
    _atomic_write_text(manifest_path, json.dumps(manifest, sort_keys=True, indent=2) + "\n")


def _mark_verified(item: DatasetItem, reviewer: str) -> DatasetItem:
    """Set human-verification fields; this is the only path that may set verified true."""
    reviewed = item.model_copy(
        update={"verified": True, "verified_by": reviewer, "verified_at": datetime.now(UTC)}
    )
    return DatasetItem.model_validate(reviewed.model_dump())


def _record_decision(dataset_dir: Path, item: DatasetItem, action: str, reviewer: str) -> None:
    """Append an audit record without placing rejected items back in dataset JSONL."""
    record = {
        "id": item.id,
        "action": action,
        "reviewer": reviewer,
        "reviewed_at": datetime.now(UTC).isoformat(),
    }
    with (dataset_dir / "review_decisions.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True) + "\n")


def _show_item(
    item: DatasetItem,
    documents: dict[tuple[str, str], str],
    unanswerable_checks: dict[str, dict[str, object]],
    output: Callable[[str], None],
) -> None:
    """Display all review-relevant fields and surrounding source context."""
    output(f"\n[{item.id}] {item.split} / {item.source} / {item.category}")
    output(f"Answerable: {item.answerable}\nQuestion: {item.question}")
    output(f"Reference answer: {item.reference_answer or '(none; unanswerable item)'}")
    if not item.answerable:
        check = unanswerable_checks.get(item.id, {})
        status = triage_status(check)
        top_pages = check.get("top_pages", [])
        top_url = top_pages[0] if isinstance(top_pages, list) and top_pages else None
        top_context = documents.get((item.source, str(top_url)), "") if top_url else ""
        status_text = {
            "screen_passed": "Automatic screen passed (heuristic)",
            "manual_review_required": "Manual review required: lexical evidence is inconclusive",
            "likely_answerable": "Likely answerable; excluded pending review",
            "unscreened": "Screen status unavailable",
        }[status]
        output(
            f"{status_text}. top_pages={top_pages or 'none'}\nTop document context: "
            f"{top_context[:500] or '(no matching document)'}"
        )
    for index, evidence in enumerate(item.gold_evidence, 1):
        document = documents.get((evidence.source, evidence.url), "")
        context = evidence_context(document, evidence.quote)
        output(
            f"Evidence {index}: {evidence.source} {evidence.url} "
            f"{' > '.join(evidence.heading_path)}\nQuote: {evidence.quote}\nContext: "
            f"{context or '(evidence context unavailable)'}"
        )


def _edit_item(
    item: DatasetItem,
    input_fn: Callable[[str], str],
) -> DatasetItem:
    """Apply a human JSON edit and validate the complete item before verification."""
    raw = input_fn(
        "Edit JSON fields (question, category, answerable, source, gold_evidence, "
        "reference_answer): "
    )
    patch = json.loads(raw)
    allowed = {"question", "category", "answerable", "source", "gold_evidence", "reference_answer"}
    if not isinstance(patch, dict) or set(patch) - allowed:
        raise ValueError(f"Edit must be a JSON object using only: {', '.join(sorted(allowed))}")
    return DatasetItem.model_validate(item.model_dump() | patch)


def _persist(
    dataset_dir: Path,
    by_split: dict[str, list[DatasetItem]],
) -> None:
    """Atomically persist reviewed splits and refresh their hash manifest."""
    safe_items = force_unverified_unanswerables_to_tuning([*by_split["tuning"], *by_split["test"]])
    by_split["tuning"] = [item for item in safe_items if item.split == "tuning"]
    by_split["test"] = [item for item in safe_items if item.split == "test"]
    write_jsonl(dataset_dir / "tuning.jsonl", by_split["tuning"])
    write_jsonl(dataset_dir / "test.jsonl", by_split["test"])
    update_header_hashes(dataset_dir)
    all_items = [*by_split["tuning"], *by_split["test"]]
    write_counts(dataset_dir, all_items)
    from docspilot.eval.generation import write_methodology_counts

    write_methodology_counts(dataset_dir.parent.parent / "docs" / "eval-methodology.md", all_items)


def _persist_tuning_only(
    dataset_dir: Path,
    tuning_items: list[DatasetItem],
) -> None:
    """Persist only tuning data, never reading or writing the test split."""
    safe_items = force_unverified_unanswerables_to_tuning(tuning_items)
    tuning_items = [item for item in safe_items if item.split == "tuning"]
    write_jsonl(dataset_dir / "tuning.jsonl", tuning_items)
    update_tuning_header_hash(dataset_dir)
    _update_tuning_manifest_hashes(dataset_dir)


def review_dataset(
    *,
    dataset_dir: Path,
    corpus_cache: Path,
    pins_path: Path,
    reviewer: str,
    final: bool,
    input_fn: Callable[[str], str] = input,
    output: Callable[[str], None] = print,
) -> int:
    """Review and persist each decision immediately so the queue can resume later."""
    if not reviewer.strip():
        raise ValueError("Reviewer name must not be empty")
    if not final:
        raise PermissionError("Reviewing the sealed test split requires the explicit --final flag.")
    header_path = dataset_dir / "header.json"
    if not header_path.exists():
        raise FileNotFoundError("Dataset is not generated yet; run eval-generate first.")
    try:
        is_sealed = verify_finalized_manifest(dataset_dir)
    except ValueError as error:
        raise PermissionError(_FINAL_DATASET_IMMUTABLE) from error
    if is_sealed:
        raise PermissionError(_FINAL_DATASET_IMMUTABLE)
    header = load_dataset_header(header_path)
    if header.schema_version != "1.0":
        raise ValueError("Schema-v2 review is disabled until Phase 2B")
    for filename, expected in header.files.items():
        actual = file_sha256(dataset_dir / filename)
        if actual != expected:
            raise ValueError(
                f"Dataset hash mismatch for {filename}; regenerate or restore the file."
            )
    corpus = load_pinned_corpus(pins_path, corpus_cache, fetch_missing=False)
    if corpus.corpus_version != header.corpus_version:
        raise ValueError("Local pinned corpus does not match dataset header corpus_version.")
    by_split = {
        "tuning": load_jsonl(dataset_dir / "tuning.jsonl"),
        "test": load_jsonl(dataset_dir / "test.jsonl", final=True),
    }
    safe_items = force_unverified_unanswerables_to_tuning([*by_split["tuning"], *by_split["test"]])
    by_split = {
        "tuning": [item for item in safe_items if item.split == "tuning"],
        "test": [item for item in safe_items if item.split == "test"],
    }
    checks_path = dataset_dir / "unanswerable_triage.jsonl"
    if not checks_path.exists():
        checks_path = dataset_dir / "unanswerable_checks.jsonl"
    checks = (
        [json.loads(line) for line in checks_path.read_text(encoding="utf-8").splitlines() if line]
        if checks_path.exists()
        else []
    )
    checks_by_id = {str(check["id"]): check for check in checks}
    raw_path = dataset_dir / "raw_candidates.jsonl"
    if raw_path.exists():
        existing_ids = {item.id for items in by_split.values() for item in items}
        for candidate in load_jsonl(raw_path):
            record = checks_by_id.get(candidate.id)
            if (
                candidate.id not in existing_ids
                and not candidate.answerable
                and candidate.verified is not True
                and triage_status(record) == "likely_answerable"
            ):
                by_split["tuning"].append(candidate.model_copy(update={"split": "tuning"}))
                existing_ids.add(candidate.id)
    all_items = [*by_split["tuning"], *by_split["test"]]
    order = stratified_review_order(all_items, seed=header.seed)
    output(
        f"Review queue: {len(order)} unverified items; queue order balances category, source, "
        "answerability and split. Accept/edit verifies; reject removes; skip defers."
    )
    index = 0
    while index < len(order):
        item = order[index]
        _show_item(item, corpus.documents, checks_by_id, output)
        action = input_fn("[a]ccept / [e]dit / [r]eject / [s]kip / [q]uit: ").strip().lower()
        if action in {"q", "quit"}:
            break
        if action in {"s", "skip"}:
            order.pop(index)
            continue
        split_items = by_split[item.split]
        position = next(
            position for position, current in enumerate(split_items) if current.id == item.id
        )
        if action in {"a", "accept"}:
            split_items[position] = _mark_verified(item, reviewer)
            _record_decision(dataset_dir, item, "accepted", reviewer)
            _persist(dataset_dir, by_split)
            index += 1
        elif action in {"e", "edit"}:
            split_items[position] = _mark_verified(_edit_item(item, input_fn), reviewer)
            _record_decision(dataset_dir, item, "edited", reviewer)
            _persist(dataset_dir, by_split)
            index += 1
        elif action in {"r", "reject"}:
            split_items.pop(position)
            _record_decision(dataset_dir, item, "rejected", reviewer)
            _persist(dataset_dir, by_split)
            index += 1
        else:
            output("Unknown action; choose a, e, r, s, or q.")
    verified = sum(item.verified for items in by_split.values() for item in items)
    output(
        f"Review saved. Human-verified total={verified}; minimum required=60; "
        f"remaining={max(0, 60 - verified)}."
    )
    return verified


def review_tuning_only(
    *,
    dataset_dir: Path,
    corpus_cache: Path,
    pins_path: Path,
    reviewer: str,
    input_fn: Callable[[str], str] = input,
    output: Callable[[str], None] = print,
    unanswerable_only: bool = False,
    actor: str | None = None,
    corpus_root: Path | None = None,
    item_id: str | None = None,
) -> int:
    """Review tuning items, optionally restricting the queue to unanswerables."""
    if not reviewer.strip():
        raise ValueError("Reviewer name must not be empty")
    header_path = dataset_dir / "header.json"
    if _dataset_is_sealed(dataset_dir):
        if not header_path.is_file() or (dataset_dir / "manifest.json").exists():
            raise PermissionError(_FINAL_DATASET_IMMUTABLE)
        try:
            dispatch_header = json.loads(header_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise PermissionError(_FINAL_DATASET_IMMUTABLE) from error
        if not isinstance(dispatch_header, dict) or dispatch_header.get("schema_version") != "2.0":
            raise PermissionError(_FINAL_DATASET_IMMUTABLE)
        if actor is None or not actor.strip():
            raise ValueError("A non-empty --actor is required for schema-v2 review")
        from docspilot.eval.review_v2 import interactive_review

        summary = interactive_review(
            dataset_dir,
            actor=actor,
            corpus_root=corpus_root or corpus_cache,
            item_id=item_id,
            input_fn=input_fn,
            output=output,
        )
        return int(summary["verified"])
    if not header_path.exists():
        raise FileNotFoundError("Dataset is not generated yet; run eval-prepare first.")
    header_data = json.loads(header_path.read_text(encoding="utf-8"))
    if isinstance(header_data, dict) and header_data.get("schema_version") == "2.0":
        if (dataset_dir / "manifest.json").exists():
            raise PermissionError(_FINAL_DATASET_IMMUTABLE)
        if actor is None or not actor.strip():
            raise ValueError("A non-empty --actor is required for schema-v2 review")
        from docspilot.eval.review_v2 import interactive_review

        summary = interactive_review(
            dataset_dir,
            actor=actor,
            corpus_root=corpus_root or corpus_cache,
            item_id=item_id,
            input_fn=input_fn,
            output=output,
        )
        return int(summary["verified"])
    optional_count_keys = (
        "counts",
        "split_counts",
        "by_split",
        "splits",
        "test_count",
        "test_items",
    )
    for optional_count_key in optional_count_keys:
        header_data.pop(optional_count_key, None)
    if not (dataset_dir / "manifest.json").exists():
        header_data.pop("notice", None)
    header = DatasetHeader.model_validate(header_data)
    tuning_hash = header.files.get("tuning.jsonl")
    if tuning_hash is not None and file_sha256(dataset_dir / "tuning.jsonl") != tuning_hash:
        raise ValueError("Dataset hash mismatch for tuning.jsonl; regenerate or restore the file.")
    corpus = load_pinned_corpus(pins_path, corpus_cache, fetch_missing=False)
    if corpus.corpus_version != header.corpus_version:
        raise ValueError("Local pinned corpus does not match dataset header corpus_version.")
    tuning_items = load_jsonl(dataset_dir / "tuning.jsonl")
    tuning_items = [
        item
        for item in force_unverified_unanswerables_to_tuning(tuning_items)
        if item.split == "tuning"
    ]
    checks_path = dataset_dir / "unanswerable_triage.jsonl"
    if not checks_path.exists():
        checks_path = dataset_dir / "unanswerable_checks.jsonl"
    checks = (
        [json.loads(line) for line in checks_path.read_text(encoding="utf-8").splitlines() if line]
        if checks_path.exists()
        else []
    )
    checks_by_id = {str(check["id"]): check for check in checks}
    decided_ids = _decision_ids(dataset_dir)
    undecided = [
        item
        for item in stratified_review_order(tuning_items, seed=header.seed)
        if item.id not in decided_ids
    ]
    order = [item for item in undecided if not item.answerable] if unanswerable_only else undecided
    queue_message = (
        f"Review queue: {len(order)} unverified items (tuning only); queue order balances "
        "category, source, and answerability. Accept/edit verifies; reject removes; skip defers."
    )
    if unanswerable_only:
        queue_message += f" Omitted {len(undecided) - len(order)} other undecided items."
    output(queue_message)
    index = 0
    while index < len(order):
        item = order[index]
        _show_item(item, corpus.documents, checks_by_id, output)
        action = input_fn("[a]ccept / [e]dit / [r]eject / [s]kip / [q]uit: ").strip().lower()
        if action in {"q", "quit"}:
            break
        if action in {"s", "skip"}:
            order.pop(index)
            continue
        position = next(
            position for position, current in enumerate(tuning_items) if current.id == item.id
        )
        if action in {"a", "accept"}:
            tuning_items[position] = _mark_verified(item, reviewer)
            _record_decision(dataset_dir, item, "accepted", reviewer)
            _persist_tuning_only(dataset_dir, tuning_items)
            index += 1
        elif action in {"e", "edit"}:
            tuning_items[position] = _mark_verified(_edit_item(item, input_fn), reviewer)
            _record_decision(dataset_dir, item, "edited", reviewer)
            _persist_tuning_only(dataset_dir, tuning_items)
            index += 1
        elif action in {"r", "reject"}:
            tuning_items.pop(position)
            _record_decision(dataset_dir, item, "rejected", reviewer)
            _persist_tuning_only(dataset_dir, tuning_items)
            index += 1
        else:
            output("Unknown action; choose a, e, r, s, or q.")
    verified = sum(item.verified for item in tuning_items)
    output(
        f"Review saved. Human-verified total={verified}; minimum required=60; "
        f"remaining={max(0, 60 - verified)}."
    )
    return verified
