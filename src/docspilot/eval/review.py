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
    load_jsonl,
    stratified_review_order,
    triage_status,
    write_counts,
    write_jsonl,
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
    header = DatasetHeader.model_validate_json(header_path.read_text(encoding="utf-8"))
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
            reviewed = item.model_copy(
                update={"verified": True, "verified_by": reviewer, "verified_at": datetime.now(UTC)}
            )
            split_items[position] = DatasetItem.model_validate(reviewed.model_dump())
            _record_decision(dataset_dir, item, "accepted", reviewer)
            _persist(dataset_dir, by_split)
            index += 1
        elif action in {"e", "edit"}:
            reviewed = _edit_item(item, input_fn)
            reviewed = reviewed.model_copy(
                update={"verified": True, "verified_by": reviewer, "verified_at": datetime.now(UTC)}
            )
            split_items[position] = DatasetItem.model_validate(reviewed.model_dump())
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
