"""Ledger-backed schema-v2 review primitives; no prompts or CLI dependencies."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from docspilot.eval.corpus import load_pinned_corpus
from docspilot.eval.dataset import (
    DatasetHeaderV2,
    DatasetItemV2,
    file_sha256,
    load_dataset_header,
    load_versioned_jsonl,
)
from docspilot.eval.ledger import (
    ItemLedgerState,
    LedgerState,
    append,
    make_reinstatement_spec,
    make_rejection_spec,
    make_revision_spec,
    make_verification_spec,
    replay,
)


def _converted_state(dataset_dir: Path) -> tuple[DatasetHeaderV2, list[DatasetItemV2], LedgerState]:
    """Validate converted provisional artifacts and their initial ledger correspondence."""
    if (dataset_dir / "manifest.json").exists():
        raise PermissionError("Schema-v2 review refuses finalized or manifest-bearing datasets")
    header = load_dataset_header(dataset_dir / "header.json")
    if not isinstance(header, DatasetHeaderV2):
        raise ValueError("Schema-v2 review requires a converted schema-v2 provisional dataset")
    if not (dataset_dir / "conversion_provenance.json").is_file():
        raise ValueError("Converted dataset is missing conversion_provenance.json")
    provenance = json.loads(
        (dataset_dir / "conversion_provenance.json").read_text(encoding="utf-8")
    )
    if (
        not isinstance(provenance, dict)
        or provenance.get("answerability_policy_version") != header.answerability_policy_version
    ):
        raise ValueError("Converted dataset provenance does not match its policy header")
    decision_log = dataset_dir / "review_decisions.jsonl"
    decision_hash = file_sha256(decision_log) if decision_log.exists() else None
    if decision_hash != provenance.get("historical_decision_log_sha256"):
        raise ValueError("Converted historical decision log does not match conversion provenance")
    items: list[DatasetItemV2] = []
    for split in ("tuning", "test"):
        name = f"{split}.jsonl"
        path = dataset_dir / name
        if header.files.get(name) != file_sha256(path):
            raise ValueError(f"Converted dataset hash mismatch for {name}")
        items.extend(
            item
            for item in load_versioned_jsonl(path, schema_version="2.0", final=True)
            if isinstance(item, DatasetItemV2)
        )
    counts_path = dataset_dir / "counts.json"
    counts = json.loads(counts_path.read_text(encoding="utf-8"))
    if not isinstance(counts, dict) or counts.get("total") != len(items):
        raise ValueError("Converted dataset counts are missing or inconsistent")
    state = replay(dataset_dir / "ledger")
    if set(state.items) != {item.id for item in items} or len(state.events) < len(items):
        raise ValueError("Converted item files and initial ledger revisions are inconsistent")
    initial_events = state.events[: len(items)]
    if any(event.event_type != "annotation_revision" for event in initial_events):
        raise ValueError("Converted ledger does not start with one revision per source item")
    for item, event in zip(items, initial_events, strict=True):
        if event.item_id != item.id:
            raise ValueError("Converted initial ledger revisions are out of source order")
        if event.payload["snapshot"] != item.model_dump(mode="json"):
            raise ValueError(f"Converted item {item.id} does not match its initial ledger revision")
        source_ref = event.payload["source_ref"]
        if (
            source_ref is None
            or source_ref["origin"] != "converted_v1"
            or source_ref["source_item_id"] != item.id
        ):
            raise ValueError(f"Converted item {item.id} lacks v1 source provenance")
    return header, items, state


def build_queue(dataset_dir: Path) -> list[str]:
    """Return deterministic item ids, prioritizing legacy unanswerables and test split."""
    _, items, state = _converted_state(dataset_dir)
    eligible = [item for item in items if _queue_item(state.items[item.id])]

    def priority(item: DatasetItemV2) -> int:
        if item.answerability_class is None and item.legacy_answerable is False:
            return 0
        return 1 if item.split == "test" else 2

    ordered = sorted(
        enumerate(eligible),
        key=lambda pair: (
            priority(state.items[pair[1].id].snapshot),
            pair[0],
        ),
    )
    return [item.id for _, item in ordered]


def item_view(dataset_dir: Path, item_id: str, corpus_root: Path) -> dict[str, Any]:
    """Return a review view with locally resolved evidence and clearly labeled v1 context."""
    header, _, state = _converted_state(dataset_dir)
    entry = _current(state, item_id)
    snapshot = entry.snapshot
    corpus_available = False
    documents: dict[tuple[str, str], str] = {}
    try:
        corpus = load_pinned_corpus(
            dataset_dir / "corpus-pins.yaml", corpus_root, fetch_missing=False
        )
        if corpus.corpus_version == header.corpus_version:
            documents = corpus.documents
            corpus_available = True
    except (OSError, RuntimeError, ValueError):
        pass
    evidence: list[dict[str, Any]] = []
    for reference in snapshot.gold_evidence:
        text = documents.get((reference.source, reference.url))
        found = bool(text is not None and reference.quote in text)
        surrounding = ""
        if found and text is not None:
            offset = text.find(reference.quote)
            surrounding = text[max(0, offset - 180) : offset + len(reference.quote) + 180]
        evidence.append(
            {
                "source": reference.source,
                "url": reference.url,
                "heading_path": reference.heading_path,
                "quote": reference.quote,
                "context": surrounding,
                "corpus_available": found,
            }
        )
    historical: dict[str, Any] | None = None
    log = dataset_dir / "review_decisions.jsonl"
    if log.exists():
        for raw in log.read_text(encoding="utf-8").splitlines():
            if not raw:
                continue
            decision = json.loads(raw)
            if str(decision.get("item_id", decision.get("id", ""))) == item_id:
                historical = {"label": "historical; not verification", "decision": decision}
                break
    return {
        "id": item_id,
        "question": snapshot.question,
        "category": snapshot.category,
        "answerability_class": snapshot.answerability_class,
        "expected_behavior": snapshot.expected_behavior,
        "reference_answer": snapshot.reference_answer,
        "evidence": evidence,
        "context_only": historical,
        "legacy_answerable": {"label": "provisional", "value": snapshot.legacy_answerable},
        "revision_hash": entry.revision_hash,
        "revision_event_hash": entry.revision_event_hash,
        "answerability_policy_version": entry.answerability_policy_version,
        "effective_state": entry.status,
        "corpus_available": corpus_available,
    }


def apply_annotate(
    dataset_dir: Path,
    item_id: str,
    actor: str,
    snapshot_fields: dict[str, Any],
    clock: Callable[[], datetime] | None = None,
) -> None:
    """Validate and append a full semantic revision without changing item files."""
    if not actor.strip():
        raise ValueError("Review actor must not be empty")
    header, _, state = _converted_state(dataset_dir)
    current = _current(state, item_id).snapshot
    required = {
        "category",
        "answerability_class",
        "expected_behavior",
        "reference_answer",
        "gold_evidence",
    }
    if set(snapshot_fields) != required:
        raise ValueError(f"Annotation fields must be exactly: {', '.join(sorted(required))}")
    category = snapshot_fields["category"]
    if category == "unanswerable":
        raise ValueError("Schema-v2 category must be a question type, not 'unanswerable'")
    klass = snapshot_fields["answerability_class"]
    behavior = snapshot_fields["expected_behavior"]
    derived = {
        ("A", "direct_grounded_answer"): True,
        ("B", "grounded_negative"): True,
        ("C", "qualified_answer"): True,
        ("C", "partial_with_uncertainty"): False,
        ("D", "evidence_based_abstention"): False,
        ("E", "clarification"): True,
        ("F", None): None,
    }.get((klass, behavior), "invalid")
    if derived == "invalid":
        raise ValueError("Invalid answerability class and expected behavior combination")
    if klass == "E" and category != "ambiguous":
        raise ValueError("Class E requires category='ambiguous'")
    values = current.model_dump(mode="json")
    values.update(snapshot_fields)
    values["answerable"] = derived
    values["verified"] = False
    values["verified_by"] = None
    values["verified_at"] = None
    if klass != "F":
        values["legacy_answerable"] = None
    snapshot = DatasetItemV2.model_validate(values)
    spec = make_revision_spec(
        snapshot,
        answerability_policy_version=header.answerability_policy_version,
        source_ref=None,
        actor=actor,
        state=state,
    )
    append(dataset_dir / "ledger", spec, clock=clock)


def apply_verify(
    dataset_dir: Path,
    item_id: str,
    actor: str,
    confirm_revision_hash: str,
    clock: Callable[[], datetime] | None = None,
    *,
    confirm_revision_event_hash: str | None = None,
    confirm_policy_version: str | None = None,
    corpus_root: Path | None = None,
) -> None:
    """Append human verification only for the exact displayed revision occurrence and policy."""
    if not actor.strip():
        raise ValueError("Review actor must not be empty")
    header, _, state = _converted_state(dataset_dir)
    entry = _current(state, item_id)
    if entry.status != "resolved" or entry.snapshot.answerability_class in {None, "F"}:
        raise ValueError("Only a resolved, final-eligible revision can be verified")
    if entry.snapshot.answerability_class == "E" and entry.snapshot.category != "ambiguous":
        raise ValueError("Class E on a non-ambiguous category cannot be verified")
    if confirm_revision_hash != entry.revision_hash:
        raise ValueError("Confirmed revision hash is stale")
    if confirm_revision_event_hash != entry.revision_event_hash:
        raise ValueError("Confirmed revision occurrence is stale")
    if (
        confirm_policy_version != entry.answerability_policy_version
        or confirm_policy_version != header.answerability_policy_version
    ):
        raise ValueError("Confirmed answerability policy version is stale")
    if corpus_root is None:
        raise ValueError("Pinned corpus root is required before verification")
    view = item_view(dataset_dir, item_id, corpus_root)
    if any(not evidence["corpus_available"] for evidence in view["evidence"]):
        raise ValueError("Evidence reference or quote does not resolve in the pinned corpus")
    append(
        dataset_dir / "ledger",
        make_verification_spec(state, item_id=item_id, actor=actor),
        clock=clock,
    )


def apply_reject(
    dataset_dir: Path, item_id: str, actor: str, clock: Callable[[], datetime] | None = None
) -> None:
    """Reject the current revision through the ledger transition rules."""
    if not actor.strip():
        raise ValueError("Review actor must not be empty")
    _, _, state = _converted_state(dataset_dir)
    append(
        dataset_dir / "ledger",
        make_rejection_spec(state, item_id=item_id, actor=actor),
        clock=clock,
    )


def apply_reinstate(
    dataset_dir: Path, item_id: str, actor: str, clock: Callable[[], datetime] | None = None
) -> None:
    """Explicitly reinstate a rejected revision without inheriting verification."""
    if not actor.strip():
        raise ValueError("Review actor must not be empty")
    _, _, state = _converted_state(dataset_dir)
    append(
        dataset_dir / "ledger",
        make_reinstatement_spec(state, item_id=item_id, actor=actor),
        clock=clock,
    )


def _current(state: LedgerState, item_id: str) -> ItemLedgerState:
    try:
        return state.items[item_id]
    except KeyError as error:
        raise ValueError(f"Unknown v2 review item: {item_id}") from error


def _queue_item(item: ItemLedgerState) -> bool:
    return item.status != "rejected" and not item.effective_verified
