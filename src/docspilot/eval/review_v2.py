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

MANDATORY_EXCLUDED_ITEM_ID = "9c3c8721ccc37b35b4dc"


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
    eligible = [
        item
        for item in items
        if item.id != MANDATORY_EXCLUDED_ITEM_ID and _queue_item(state.items[item.id])
    ]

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


def interactive_review(
    dataset_dir: Path,
    *,
    actor: str,
    corpus_root: Path,
    item_id: str | None = None,
    input_fn: Callable[[str], str] = input,
    output: Callable[[str], None] = print,
    clock: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Run a scripted or terminal v2 review loop; publish only complete ledger events."""
    if not actor.strip():
        raise ValueError("A non-empty --actor is required for schema-v2 review")
    if item_id == MANDATORY_EXCLUDED_ITEM_ID:
        raise ValueError("The mandatory excluded candidate is not eligible for review planning")
    queue = [item_id] if item_id is not None else build_queue(dataset_dir)
    counts = _summary(dataset_dir)
    output("V2 review summary: " + json.dumps(counts, sort_keys=True))
    position = 0
    while position < len(queue):
        current_id = queue[position]
        state = replay(dataset_dir / "ledger")
        entry = _current(state, current_id)
        view = item_view(dataset_dir, current_id, corpus_root)
        if view["context_only"] is not None:
            view["context_only"]["label"] = "historical context, not verification"
        progress = _summary(dataset_dir)
        output(
            f"{position + 1}/{len(queue)} resolved={progress['resolved']} "
            f"verified={progress['verified']} rejected={progress['rejected']}"
        )
        output(json.dumps(view, sort_keys=True, indent=2))
        try:
            action = (
                input_fn("[a]nnotate [v]erify [r]eject [i]reinstate [s]kip [q]uit: ")
                .strip()
                .lower()
            )
            if action in {"q", "quit"}:
                break
            if action in {"s", "skip"}:
                position += 1
                continue
            if action in {"i", "reinstate"}:
                apply_reinstate(dataset_dir, current_id, actor, clock)
            elif action in {"r", "reject"}:
                apply_reject(dataset_dir, current_id, actor, clock)
            elif action in {"v", "verify"}:
                output(
                    f"Confirm full revision hash {entry.revision_hash}; "
                    f"occurrence {entry.revision_event_hash}; "
                    f"policy {entry.answerability_policy_version}."
                )
                typed = input_fn(
                    "Type the full hash or an unambiguous prefix (or 'yes <hash>'): "
                ).strip()
                typed_hash = typed[4:].strip() if typed.lower().startswith("yes ") else typed
                if len(typed_hash) < 12 or not entry.revision_hash.startswith(typed_hash):
                    output(
                        "Verification confirmation did not match the displayed revision; "
                        "no event written."
                    )
                    continue
                apply_verify(
                    dataset_dir,
                    current_id,
                    actor,
                    entry.revision_hash,
                    clock,
                    confirm_revision_event_hash=entry.revision_event_hash,
                    confirm_policy_version=entry.answerability_policy_version,
                    corpus_root=corpus_root,
                )
            elif action in {"a", "annotate"}:
                category = (
                    input_fn(f"Category [{entry.snapshot.category or ''}]: ").strip()
                    or entry.snapshot.category
                )
                answerability_class = (
                    input_fn(f"Class [{entry.snapshot.answerability_class or ''}]: ").strip()
                    or entry.snapshot.answerability_class
                )
                expected_behavior = (
                    input_fn(f"Behavior [{entry.snapshot.expected_behavior or ''}]: ").strip()
                    or entry.snapshot.expected_behavior
                )
                reference_answer = (
                    input_fn("Reference answer [blank keeps current]: ").strip()
                    or entry.snapshot.reference_answer
                )
                evidence_text = input_fn("Evidence JSON array [blank keeps current]: ").strip()
                evidence = (
                    entry.snapshot.gold_evidence if not evidence_text else json.loads(evidence_text)
                )
                apply_annotate(
                    dataset_dir,
                    current_id,
                    actor,
                    {
                        "category": category,
                        "answerability_class": answerability_class,
                        "expected_behavior": expected_behavior,
                        "reference_answer": reference_answer,
                        "gold_evidence": evidence,
                    },
                    clock,
                )
            else:
                output("Invalid action; choose a, v, r, i, s, or q.")
                continue
        except (EOFError, KeyboardInterrupt):
            output("Input ended; no incomplete action was published.")
            break
        except (ValueError, json.JSONDecodeError) as error:
            output(f"Action refused: {error}")
            continue
        position += 1
    result = _summary(dataset_dir)
    output("V2 review summary: " + json.dumps(result, sort_keys=True))
    return result


def _summary(dataset_dir: Path) -> dict[str, Any]:
    """Summarize effective state reconstructed from the ledger."""
    state = _converted_state(dataset_dir)[2]
    by_class: dict[str, int] = {}
    active = [item for item in state.items.values() if item.status != "rejected"]
    for item in active:
        key = item.snapshot.answerability_class or "unresolved"
        by_class[key] = by_class.get(key, 0) + 1
    return {
        "verified": sum(item.effective_verified for item in state.items.values()),
        "class_d": sum(
            item.status in {"resolved", "verified"} and item.snapshot.answerability_class == "D"
            for item in state.items.values()
        ),
        "verified_class_d": sum(
            item.effective_verified and item.snapshot.answerability_class == "D"
            for item in state.items.values()
        ),
        "unresolved": sum(item.status == "unresolved" for item in state.items.values()),
        "rejected": sum(item.status == "rejected" for item in state.items.values()),
        "resolved_by_class": by_class,
        "resolved": sum(item.status in {"resolved", "verified"} for item in state.items.values()),
    }


def _current(state: LedgerState, item_id: str) -> ItemLedgerState:
    try:
        return state.items[item_id]
    except KeyError as error:
        raise ValueError(f"Unknown v2 review item: {item_id}") from error


def _queue_item(item: ItemLedgerState) -> bool:
    return item.status != "rejected" and not item.effective_verified
