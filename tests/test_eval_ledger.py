"""Offline tests for the standalone schema-v2 annotation ledger."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import docspilot.eval.ledger as ledger
from docspilot.eval.dataset import DatasetItemV2, GoldEvidence, canonical_json_bytes

POLICY = "m4a-answerability-v1"
NOW = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)


def make_item(
    item_id: str = "item-1",
    *,
    question: str = "How does the documented fixture behavior work?",
    answerability_class: str | None = "A",
    category: str | None = "factual_lookup",
    expected_behavior: str | None = "direct_grounded_answer",
    answerable: bool | None = True,
    verified: bool = False,
    split: str = "tuning",
    reference_answer: str = "The documented fixture behavior is stable.",
    evidence_quote: str = "The fixture behavior is stable.",
) -> DatasetItemV2:
    """Build a resolved or unresolved schema-v2 record without external data."""
    return DatasetItemV2.model_validate(
        {
            "id": item_id,
            "question": question,
            "category": category,
            "answerability_class": answerability_class,
            "expected_behavior": expected_behavior,
            "answerable": answerable,
            "legacy_answerable": False if answerability_class is None else None,
            "source": "fastapi",
            "gold_evidence": [
                {
                    "source": "fastapi",
                    "url": "https://docs.example/fixture",
                    "heading_path": ["Fixture", "Behavior"],
                    "quote": evidence_quote,
                }
            ],
            "reference_answer": reference_answer,
            "split": split,
            "verified": verified,
            "verified_by": "Untrusted source value" if verified else None,
            "verified_at": NOW if verified else None,
            "generated_with": {
                "provider": "fixture",
                "model": "fixture-v1",
                "prompt_hash": "a" * 64,
            },
            "corpus_version": "fixture-corpus",
        }
    )


def native_source_ref(item: DatasetItemV2) -> dict[str, str]:
    """Return a typed native-v2 provenance reference for a fixture."""
    return {
        "origin": "native_v2",
        "source_dataset_id": "native-fixture-v2",
        "source_item_id": item.id,
        "source_file_name": "tuning.jsonl",
        "native_record_fingerprint": ledger.canonical_record_fingerprint(item),
        "source_file_sha256": "b" * 64,
        "source_line_sha256": "c" * 64,
    }


def converted_source_ref(item: DatasetItemV2) -> dict[str, str | int]:
    """Return explicit immutable-v1 lineage for a converted fixture."""
    return {
        "origin": "converted_v1",
        "source_dataset_id": "converted-fixture-v1",
        "source_item_id": item.id,
        "source_file_name": "tuning.jsonl",
        "v1_record_fingerprint": "1" * 64,
        "source_file_sha256": "2" * 64,
        "source_line_sha256": "3" * 64,
        "decision_log_sha256": "4" * 64,
    }


def revision_spec(
    item: DatasetItemV2,
    state: ledger.LedgerState,
    *,
    actor: str = "Abhi",
    source_ref: dict[str, str] | None = None,
    policy: str = POLICY,
) -> ledger.EventSpec:
    """Build a revision against the exact replay head used by a writer."""
    if source_ref is None and item.id not in state.items:
        source_ref = (
            converted_source_ref(item)
            if item.legacy_answerable is not None
            else native_source_ref(item)
        )
    return ledger.make_revision_spec(
        item,
        answerability_policy_version=policy,
        source_ref=source_ref,
        actor=actor,
        state=state,
    )


def add_revision(
    path: Path,
    item: DatasetItemV2,
    *,
    actor: str = "Abhi",
    source_ref: dict[str, str] | None = None,
    policy: str = POLICY,
) -> ledger.LedgerEvent:
    """Append one revision using the current replay state."""
    state = ledger.replay(path)
    return ledger.append(
        path,
        revision_spec(item, state, actor=actor, source_ref=source_ref, policy=policy),
        clock=lambda: NOW,
    )


def add_verification(path: Path, item_id: str, *, actor: str = "Abhi") -> ledger.LedgerEvent:
    """Append verification of the current revision occurrence."""
    state = ledger.replay(path)
    return ledger.append(
        path,
        ledger.make_verification_spec(state, item_id=item_id, actor=actor),
        clock=lambda: NOW + timedelta(seconds=len(state.events) + 1),
    )


def recalculate_event_hashes(record: dict[str, Any]) -> None:
    """Recompute unsigned hashes when testing semantically invalid but well-formed files."""
    operation = {
        key: value
        for key, value in record.items()
        if key not in {"timestamp_utc", "operation_id", "event_hash"}
    }
    record["operation_id"] = hashlib.sha256(canonical_json_bytes(operation)).hexdigest()
    event = {key: value for key, value in record.items() if key != "event_hash"}
    record["event_hash"] = hashlib.sha256(canonical_json_bytes(event)).hexdigest()


def test_replay_and_hashes_are_deterministic_with_injected_clock(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    item = make_item()
    add_revision(left, item)
    add_revision(right, item)

    left_event = (left / "events" / "00000001.json").read_bytes()
    right_event = (right / "events" / "00000001.json").read_bytes()
    assert left_event == right_event
    assert ledger.replay(left) == ledger.replay(right)


def test_material_fingerprint_changes_for_each_semantic_field_and_policy() -> None:
    item = make_item()
    baseline = ledger.revision_fingerprint(item, POLICY)
    updates: list[dict[str, Any]] = [
        {"id": "other-id"},
        {"question": item.question + " Please clarify."},
        {"source": "pydantic"},
        {"corpus_version": "other-corpus"},
        {"category": "how_to_multi_step"},
        {"answerability_class": "B"},
        {"expected_behavior": "grounded_negative"},
        {"answerable": False},
        {"reference_answer": item.reference_answer + " Another claim."},
        {
            "gold_evidence": [
                GoldEvidence(
                    source="fastapi",
                    url="https://docs.example/fixture",
                    heading_path=["Fixture", "Other"],
                    quote="A changed evidence quote.",
                )
            ]
        },
        {
            "gold_evidence": [
                GoldEvidence(
                    source="pydantic",
                    url="https://docs.example/fixture",
                    heading_path=["Fixture", "Behavior"],
                    quote="The fixture behavior is stable.",
                )
            ]
        },
        {
            "gold_evidence": [
                GoldEvidence(
                    source="fastapi",
                    url="https://docs.example/changed-url",
                    heading_path=["Fixture", "Behavior"],
                    quote="The fixture behavior is stable.",
                )
            ]
        },
        {
            "gold_evidence": [
                GoldEvidence(
                    source="fastapi",
                    url="https://docs.example/fixture",
                    heading_path=["Fixture", "Behavior", "Updated"],
                    quote="The fixture behavior is stable.",
                )
            ]
        },
        {
            "gold_evidence": [
                GoldEvidence(
                    source="fastapi",
                    url="https://docs.example/fixture",
                    heading_path=["Fixture", "Behavior"],
                    quote="The fixture behavior was updated.",
                )
            ]
        },
    ]
    for update in updates:
        assert ledger.revision_fingerprint(item.model_copy(update=update), POLICY) != baseline
    assert ledger.revision_fingerprint(item, "m4a-answerability-v2") != baseline


def test_non_material_fields_do_not_change_revision_fingerprint() -> None:
    item = make_item()
    changed = item.model_copy(
        update={
            "verified": True,
            "verified_by": "Different reviewer",
            "verified_at": NOW + timedelta(days=1),
            "split": "test",
        }
    )
    assert ledger.revision_fingerprint(changed, POLICY) == ledger.revision_fingerprint(item, POLICY)


def test_revision_chain_binds_sequence_previous_event_and_previous_revision(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    first = add_revision(path, make_item())
    second = add_revision(path, make_item(question="Can the documented fixture behavior be used?"))

    assert first.sequence == 1 and first.prev_event_hash is None
    assert second.sequence == 2 and second.prev_event_hash == first.event_hash
    assert second.prev_revision_hash == first.revision_hash
    assert ledger.replay(path).head_hash == second.event_hash


def test_identical_event_retry_is_idempotent_even_when_clock_changes(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    state = ledger.replay(path)
    spec = revision_spec(make_item(), state)
    original = ledger.append(path, spec, clock=lambda: NOW)
    retry = ledger.append(path, spec, clock=lambda: NOW + timedelta(hours=8))

    assert retry == original
    assert len(ledger.replay(path).events) == 1


def test_new_revision_restoring_old_content_does_not_restore_old_verification(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ledger"
    item_a = make_item(question="How does the fixture behavior work?")
    revision_a = add_revision(path, item_a)
    add_verification(path, item_a.id)
    item_b = item_a.model_copy(update={"question": "Can the fixture behavior be used here?"})
    add_revision(path, item_b)
    revision_a_again = add_revision(path, item_a)
    current = ledger.replay(path).items[item_a.id]

    assert revision_a_again.revision_hash == revision_a.revision_hash
    assert revision_a_again.event_hash != revision_a.event_hash
    assert current.revision_event_hash == revision_a_again.event_hash
    assert not current.effective_verified
    assert current.status == "resolved"


def test_same_content_revision_cannot_be_appended_twice_without_an_intervening_revision(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ledger"
    item = make_item()
    add_revision(path, item)
    duplicate = revision_spec(item, ledger.replay(path))

    with pytest.raises(ledger.LedgerError, match="[Dd]uplicate revision"):
        ledger.append(path, duplicate, clock=lambda: NOW + timedelta(minutes=1))
    assert ledger.replay(path).sequence == 1


def test_policy_change_invalidates_current_effective_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ledger"
    item = make_item()
    original = add_revision(path, item)
    add_verification(path, item.id)
    monkeypatch.setattr(
        ledger,
        "SUPPORTED_ANSWERABILITY_POLICY_VERSIONS",
        frozenset({POLICY, "m4a-answerability-next"}),
    )
    changed_policy_revision = add_revision(path, item, policy="m4a-answerability-next")

    current = ledger.replay(path).items[item.id]
    assert changed_policy_revision.revision_hash != original.revision_hash
    assert current.answerability_policy_version == "m4a-answerability-next"
    assert not current.effective_verified


def test_stale_verification_event_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    item = make_item()
    add_revision(path, item)
    old_state = ledger.replay(path)
    stale = ledger.make_verification_spec(old_state, item_id=item.id, actor="Abhi")
    add_revision(path, item.model_copy(update={"question": "A changed question?"}))

    with pytest.raises(ledger.LedgerError, match="stale|current"):
        ledger.append(path, stale, clock=lambda: NOW + timedelta(minutes=1))


def test_unresolved_class_f_and_unintended_e_cannot_be_verified(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    unresolved = make_item(
        "unresolved", answerability_class=None, expected_behavior=None, answerable=None
    )
    add_revision(path, unresolved)
    with pytest.raises(ledger.LedgerError, match="resolved"):
        add_verification(path, unresolved.id)

    rejected = make_item(
        "class-f", answerability_class="F", expected_behavior=None, answerable=None
    )
    add_revision(path, rejected)
    assert ledger.replay(path).items[rejected.id].status == "resolved"
    assert not ledger.replay(path).items[rejected.id].effective_verified
    with pytest.raises(ledger.LedgerError, match="eligible|class F"):
        add_verification(path, rejected.id)

    with pytest.raises(ValidationError, match="category='ambiguous'"):
        make_item(
            "unintended-e",
            answerability_class="E",
            category="factual_lookup",
            expected_behavior="clarification",
            answerable=True,
        )


def test_intentional_ambiguous_class_e_can_be_verified(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    item = make_item(
        "intentional-e",
        answerability_class="E",
        category="ambiguous",
        expected_behavior="clarification",
        answerable=True,
    )
    add_revision(path, item)
    before_verification = ledger.replay(path).items[item.id]
    assert before_verification.status == "resolved"
    assert not before_verification.effective_verified
    add_verification(path, item.id)

    assert ledger.replay(path).items[item.id].effective_verified


def test_historical_decision_reference_never_confers_effective_verification(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    item = make_item("converted", answerability_class=None, expected_behavior=None, answerable=None)
    source_ref = converted_source_ref(item) | {
        "source_dataset_id": "v1-source",
        "decision_record_sha256": "5" * 64,
        "decision_line": 12,
    }
    add_revision(path, item, source_ref=source_ref)
    current = ledger.replay(path).items[item.id]

    assert current.source_ref.origin == "converted_v1"
    assert current.status == "unresolved"
    assert not current.effective_verified


def test_converted_v1_requires_complete_source_ref_but_native_v2_is_explicit(
    tmp_path: Path,
) -> None:
    item = make_item("converted", answerability_class=None, expected_behavior=None, answerable=None)
    path = tmp_path / "missing-source"
    with pytest.raises(ledger.LedgerError, match="source_ref"):
        ledger.make_revision_spec(
            item,
            answerability_policy_version=POLICY,
            source_ref=None,
            actor="Abhi",
            state=ledger.replay(path),
        )
    with pytest.raises(ledger.LedgerError, match="legacy_answerable"):
        ledger.make_revision_spec(
            item,
            answerability_policy_version=POLICY,
            source_ref=native_source_ref(item),
            actor="Abhi",
            state=ledger.replay(path),
        )
    malformed_ref = converted_source_ref(item) | {"source_line_sha256": "not-a-sha256"}
    with pytest.raises(ledger.LedgerError, match="source_ref"):
        ledger.make_revision_spec(
            item,
            answerability_policy_version=POLICY,
            source_ref=malformed_ref,
            actor="Abhi",
            state=ledger.replay(path),
        )

    native_path = tmp_path / "native-source"
    native = make_item("native")
    add_revision(native_path, native, source_ref=native_source_ref(native))
    assert ledger.replay(native_path).items[native.id].source_ref.origin == "native_v2"


def test_rejection_is_terminal_until_reinstatement_and_reinstatement_clears_verification(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ledger"
    item = make_item()
    add_revision(path, item)
    add_verification(path, item.id)
    rejected = ledger.append(
        path,
        ledger.make_rejection_spec(ledger.replay(path), item_id=item.id, actor="Abhi"),
        clock=lambda: NOW + timedelta(minutes=2),
    )
    assert not ledger.replay(path).items[item.id].effective_verified
    with pytest.raises(ledger.LedgerError, match="rejected"):
        add_revision(path, item.model_copy(update={"question": "Revised?"}))

    ledger.append(
        path,
        ledger.make_reinstatement_spec(ledger.replay(path), item_id=item.id, actor="Abhi"),
        clock=lambda: NOW + timedelta(minutes=3),
    )
    current = ledger.replay(path).items[item.id]
    assert current.status == "resolved"
    assert not current.effective_verified
    assert rejected.event_type == "rejection"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda record: record.__setitem__("ledger_schema_version", "99.0"),
        lambda record: record.__setitem__("event_type", "historical_review_decision"),
        lambda record: record.__setitem__("unexpected", True),
        lambda record: record.__setitem__("event_hash", "not-a-hash"),
        lambda record: record["payload"].__setitem__("unexpected", True),
        lambda record: record["payload"].__setitem__("answerability_policy_version", "unsupported"),
    ],
)
def test_replay_rejects_unknown_versions_types_fields_and_hashes(
    tmp_path: Path, mutate: Any
) -> None:
    path = tmp_path / "ledger"
    add_revision(path, make_item())
    event_path = path / "events" / "00000001.json"
    record = json.loads(event_path.read_text(encoding="utf-8"))
    mutate(record)
    if record.get("event_hash") != "not-a-hash":
        recalculate_event_hashes(record)
    event_path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ledger.LedgerError):
        ledger.replay(path)


def test_replay_rejects_missing_intermediate_reordered_and_corrupt_events(tmp_path: Path) -> None:
    gap = tmp_path / "gap"
    add_revision(gap, make_item())
    add_revision(gap, make_item(question="Second question?"))
    add_revision(gap, make_item(question="Third question?"))
    (gap / "events" / "00000002.json").unlink()
    with pytest.raises(ledger.LedgerError, match="sequence 2"):
        ledger.replay(gap)

    reordered = tmp_path / "reordered"
    add_revision(reordered, make_item())
    add_revision(reordered, make_item(question="Second question?"))
    first = (reordered / "events" / "00000001.json").read_bytes()
    second = (reordered / "events" / "00000002.json").read_bytes()
    (reordered / "events" / "00000001.json").write_bytes(second)
    (reordered / "events" / "00000002.json").write_bytes(first)
    with pytest.raises(ledger.LedgerError):
        ledger.replay(reordered)

    corrupted = tmp_path / "corrupted"
    add_revision(corrupted, make_item())
    event_path = corrupted / "events" / "00000001.json"
    record = json.loads(event_path.read_text(encoding="utf-8"))
    record["event_hash"] = hashlib.sha256(b"forged hash").hexdigest()
    event_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ledger.LedgerError, match="event hash"):
        ledger.replay(corrupted)

    missing_predecessor = tmp_path / "missing-predecessor"
    add_revision(missing_predecessor, make_item())
    event_path = missing_predecessor / "events" / "00000001.json"
    record = json.loads(event_path.read_text(encoding="utf-8"))
    record["prev_event_hash"] = "f" * 64
    recalculate_event_hashes(record)
    event_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ledger.LedgerError, match="Previous-event hash"):
        ledger.replay(missing_predecessor)


def test_replay_rejects_forged_verified_value_even_with_recomputed_event_hash(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ledger"
    add_revision(path, make_item())
    event_path = path / "events" / "00000001.json"
    record = json.loads(event_path.read_text(encoding="utf-8"))
    record["payload"]["snapshot"]["verified"] = True
    recalculate_event_hashes(record)
    event_path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ledger.LedgerError, match="forged verification"):
        ledger.replay(path)


def test_interrupted_publication_leaves_only_reported_temp_and_replays_no_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ledger"

    def fail_link(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
        assert Path(source).read_bytes().endswith(b"\n")
        raise OSError("simulated interruption before publication")

    monkeypatch.setattr(ledger.os, "link", fail_link)
    with pytest.raises(OSError, match="simulated interruption"):
        add_revision(path, make_item())

    assert not (path / "events" / "00000001.json").exists()
    leftovers = ledger.report_temporary_artifacts(path)
    assert len(leftovers) == 1
    assert leftovers[0].is_file()
    replayed = ledger.replay(path)
    assert replayed.events == ()
    assert replayed.temporary_artifacts == leftovers
    assert leftovers[0].is_file()


def test_published_event_is_complete_and_existing_sequence_bytes_are_never_overwritten(
    tmp_path: Path,
) -> None:
    item = make_item()
    source = tmp_path / "source"
    event = add_revision(source, item)
    destination = tmp_path / "destination"
    ledger._publish_event(destination, event)
    event_path = destination / "events" / "00000001.json"
    before = event_path.read_bytes()
    assert ledger._publish_event(destination, event) == event
    assert ledger.replay(destination).events == (event,)

    other_source = tmp_path / "other-source"
    conflicting = add_revision(other_source, make_item("different-item"))
    with pytest.raises(ledger.LedgerConflictError, match="sequence 1"):
        ledger._publish_event(destination, conflicting)
    assert event_path.read_bytes() == before


def test_competing_events_for_one_sequence_cannot_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    first = add_revision(left, make_item("first"))
    second = add_revision(right, make_item("second"))
    destination = tmp_path / "shared"
    barrier = threading.Barrier(2)
    original_publish = ledger._publish_event

    def simultaneous_publish(path: Path, event: ledger.LedgerEvent) -> ledger.LedgerEvent:
        barrier.wait(timeout=5)
        return original_publish(path, event)

    monkeypatch.setattr(ledger, "_publish_event", simultaneous_publish)

    def publish(event: ledger.LedgerEvent) -> object:
        try:
            return ledger._publish_event(destination, event)
        except ledger.LedgerConflictError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, (first, second)))

    assert sum(isinstance(result, ledger.LedgerEvent) for result in results) == 1
    assert sum(isinstance(result, ledger.LedgerConflictError) for result in results) == 1
    stored = (destination / "events" / "00000001.json").read_bytes()
    assert stored in {ledger.serialize_event(first), ledger.serialize_event(second)}
    assert ledger.replay(destination).sequence == 1


def test_missing_or_unrecognized_published_event_files_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    (path / "events").mkdir(parents=True)
    unknown = path / "events" / "notes.txt"
    unknown.write_text("not an event", encoding="utf-8")
    with pytest.raises(ledger.LedgerError, match="Unrecognized"):
        ledger.replay(path)


def test_replay_rejects_duplicate_json_keys_in_published_events(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    add_revision(path, make_item())
    event_path = path / "events" / "00000001.json"
    event_text = event_path.read_text(encoding="utf-8")
    event_path.write_text(event_text.replace('"sequence":1,', '"sequence":1,"sequence":1,', 1))

    with pytest.raises(ledger.LedgerError, match="Duplicate JSON key"):
        ledger.replay(path)
