"""Standalone, hash-chained annotation events for schema-v2 evaluation records."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from docspilot.eval.dataset import (
    SUPPORTED_ANSWERABILITY_POLICY_VERSIONS,
    DatasetItemV2,
    canonical_json_bytes,
    is_v2_final_eligible,
)

LEDGER_SCHEMA_VERSION = "1.0"
_HASH_PATTERN = r"^[0-9a-f]{64}$"
_EVENT_FILENAME_PATTERN = re.compile(r"^(\d{8})\.json$")
_TEMP_FILENAME_PATTERN = re.compile(r"^\.event-\d{8}-[A-Za-z0-9_-]+\.tmp$")


class LedgerError(ValueError):
    """An annotation ledger is malformed or contains an invalid transition."""


class LedgerConflictError(LedgerError):
    """A concurrent or stale writer attempted to claim an occupied event sequence."""


class ConvertedV1SourceRef(BaseModel):
    """Exact and canonical provenance references for a converted v1 item."""

    model_config = ConfigDict(extra="forbid", strict=True)

    origin: Literal["converted_v1"]
    source_dataset_id: str = Field(min_length=1)
    source_item_id: str = Field(min_length=1)
    source_file_name: str = Field(min_length=1)
    v1_record_fingerprint: str = Field(pattern=_HASH_PATTERN)
    source_file_sha256: str = Field(pattern=_HASH_PATTERN)
    source_line_sha256: str = Field(pattern=_HASH_PATTERN)
    decision_log_sha256: str = Field(pattern=_HASH_PATTERN)
    decision_record_sha256: str | None = Field(default=None, pattern=_HASH_PATTERN)
    decision_line: int | None = Field(default=None, ge=1)

    @field_validator("source_dataset_id", "source_item_id", "source_file_name")
    @classmethod
    def validate_nonempty_reference_text(cls, value: str) -> str:
        """Reject empty source identifiers and path-like file names."""
        if not value.strip():
            raise ValueError("source reference text must not be blank")
        if "/" in value or "\\" in value or value in {".", ".."}:
            raise ValueError("source_file_name must be a basename")
        return value

    @model_validator(mode="after")
    def validate_reference(self) -> ConvertedV1SourceRef:
        """Reject unsafe filenames and incomplete decision-record references."""
        if Path(self.source_file_name).name != self.source_file_name:
            raise ValueError("source_file_name must be a basename")
        if (self.decision_record_sha256 is None) != (self.decision_line is None):
            raise ValueError("decision record hash and line must be provided together")
        return self


class NativeV2SourceRef(BaseModel):
    """Explicit provenance for a v2 item with no v1 predecessor."""

    model_config = ConfigDict(extra="forbid", strict=True)

    origin: Literal["native_v2"]
    source_dataset_id: str = Field(min_length=1)
    source_item_id: str = Field(min_length=1)
    source_file_name: str = Field(min_length=1)
    native_record_fingerprint: str = Field(pattern=_HASH_PATTERN)
    source_file_sha256: str = Field(pattern=_HASH_PATTERN)
    source_line_sha256: str = Field(pattern=_HASH_PATTERN)

    @field_validator("source_dataset_id", "source_item_id", "source_file_name")
    @classmethod
    def validate_nonempty_reference_text(cls, value: str) -> str:
        """Reject empty source identifiers and path-like file names."""
        if not value.strip():
            raise ValueError("source reference text must not be blank")
        if "/" in value or "\\" in value or value in {".", ".."}:
            raise ValueError("source_file_name must be a basename")
        return value

    @model_validator(mode="after")
    def validate_reference(self) -> NativeV2SourceRef:
        """Require a basename so provenance references cannot escape the source root."""
        if Path(self.source_file_name).name != self.source_file_name:
            raise ValueError("source_file_name must be a basename")
        return self


SourceRef = ConvertedV1SourceRef | NativeV2SourceRef
_SOURCE_REF_ADAPTER: TypeAdapter[SourceRef] = TypeAdapter(SourceRef)
EventType = Literal["annotation_revision", "verification", "rejection", "reinstatement"]


class EventSpec(BaseModel):
    """A proposed event bound to the ledger head observed by the writer."""

    model_config = ConfigDict(extra="forbid", strict=True)

    sequence: int = Field(ge=1)
    prev_event_hash: str | None = Field(default=None, pattern=_HASH_PATTERN)
    item_id: str = Field(min_length=1)
    prev_revision_hash: str | None = Field(default=None, pattern=_HASH_PATTERN)
    revision_hash: str = Field(pattern=_HASH_PATTERN)
    revision_event_hash: str | None = Field(default=None, pattern=_HASH_PATTERN)
    event_type: EventType
    payload: dict[str, Any]
    actor: str = Field(min_length=1)

    @field_validator("actor", "item_id")
    @classmethod
    def validate_nonblank_identity(cls, value: str) -> str:
        """Reject blank event identity text."""
        if not value.strip():
            raise ValueError("actor and item_id must not be blank")
        return value


class LedgerEvent(BaseModel):
    """Strict, versioned event wire model; event_hash covers every other field."""

    model_config = ConfigDict(extra="forbid", strict=True)

    ledger_schema_version: Literal["1.0"]
    sequence: int = Field(ge=1)
    prev_event_hash: str | None = Field(default=None, pattern=_HASH_PATTERN)
    item_id: str = Field(min_length=1)
    prev_revision_hash: str | None = Field(default=None, pattern=_HASH_PATTERN)
    revision_hash: str = Field(pattern=_HASH_PATTERN)
    revision_event_hash: str | None = Field(default=None, pattern=_HASH_PATTERN)
    event_type: EventType
    payload: dict[str, Any]
    actor: str = Field(min_length=1)
    timestamp_utc: str
    operation_id: str = Field(pattern=_HASH_PATTERN)
    event_hash: str = Field(pattern=_HASH_PATTERN)

    @field_validator("actor", "item_id")
    @classmethod
    def validate_nonblank_identity(cls, value: str) -> str:
        """Reject blank event identity text."""
        if not value.strip():
            raise ValueError("actor and item_id must not be blank")
        return value

    @model_validator(mode="after")
    def validate_timestamp(self) -> LedgerEvent:
        """Require an explicit UTC timestamp in every persisted event."""
        try:
            parsed = datetime.fromisoformat(self.timestamp_utc.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("timestamp_utc must be ISO-8601 UTC") from error
        if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
            raise ValueError("timestamp_utc must be timezone-aware UTC")
        if parsed.isoformat().replace("+00:00", "Z") != self.timestamp_utc:
            raise ValueError("timestamp_utc must use canonical ISO-8601 UTC form")
        return self


@dataclass(frozen=True)
class ItemLedgerState:
    """The latest validated annotation and review state for one item."""

    status: Literal["unresolved", "resolved", "verified", "rejected"]
    snapshot: DatasetItemV2
    answerability_policy_version: str
    source_ref: SourceRef
    revision_hash: str
    revision_event_hash: str
    effective_verified: bool


@dataclass(frozen=True)
class LedgerState:
    """Deterministic replay result for all committed events."""

    events: tuple[LedgerEvent, ...]
    items: Mapping[str, ItemLedgerState]
    head_hash: str | None
    operations: Mapping[str, LedgerEvent]
    temporary_artifacts: tuple[Path, ...] = ()

    @property
    def sequence(self) -> int:
        """Return the last committed sequence, or zero for an empty ledger."""
        return len(self.events)


def canonical_record_fingerprint(record: BaseModel | Mapping[str, Any]) -> str:
    """Hash a canonical model record, distinct from source-file and line hashes."""
    value = record.model_dump(mode="json") if isinstance(record, BaseModel) else dict(record)
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def revision_fingerprint(item: DatasetItemV2, answerability_policy_version: str) -> str:
    """Fingerprint exact semantic fields plus the policy that interprets them."""
    value = item.model_dump(mode="json")
    material = {
        "answerability_policy_version": answerability_policy_version,
        "id": value["id"],
        "question": value["question"],
        "source": value["source"],
        "corpus_version": value["corpus_version"],
        "category": value["category"],
        "answerability_class": value["answerability_class"],
        "expected_behavior": value["expected_behavior"],
        "answerable": value["answerable"],
        "reference_answer": value["reference_answer"],
        "gold_evidence": value["gold_evidence"],
    }
    return hashlib.sha256(canonical_json_bytes(material)).hexdigest()


def make_revision_spec(
    item: DatasetItemV2,
    *,
    answerability_policy_version: str,
    source_ref: SourceRef | Mapping[str, Any] | None,
    actor: str,
    state: LedgerState,
) -> EventSpec:
    """Create an annotation revision event tied to the replay state observed by a writer."""
    try:
        snapshot = DatasetItemV2.model_validate(item.model_dump(mode="json"))
        if not isinstance(answerability_policy_version, str) or (
            answerability_policy_version not in SUPPORTED_ANSWERABILITY_POLICY_VERSIONS
        ):
            raise LedgerError(
                f"Unsupported answerability policy version: {answerability_policy_version}"
            )
        current = state.items.get(snapshot.id)
        if (
            snapshot.verified
            or snapshot.verified_by is not None
            or snapshot.verified_at is not None
        ):
            raise LedgerError("Revision snapshots cannot carry verified or reviewer fields")
        parsed_source_ref = (
            None if source_ref is None else _SOURCE_REF_ADAPTER.validate_python(source_ref)
        )
        if current is None and parsed_source_ref is None:
            raise LedgerError("The first revision requires a valid source_ref")
        if current is not None and parsed_source_ref is not None:
            raise LedgerError("source_ref is allowed only on the initial item revision")
        if parsed_source_ref is not None and parsed_source_ref.source_item_id != snapshot.id:
            raise LedgerError("source_ref item ID does not match the revision item ID")
        effective_source_ref = parsed_source_ref if current is None else current.source_ref
        if snapshot.legacy_answerable is not None and not isinstance(
            effective_source_ref, ConvertedV1SourceRef
        ):
            raise LedgerError("legacy_answerable requires converted_v1 source_ref provenance")
    except ValidationError as error:
        raise LedgerError(f"Invalid annotation revision or source_ref payload: {error}") from error

    payload = {
        "answerability_policy_version": answerability_policy_version,
        "snapshot": snapshot.model_dump(mode="json"),
        "source_ref": (
            None if parsed_source_ref is None else parsed_source_ref.model_dump(mode="json")
        ),
    }
    return EventSpec(
        sequence=state.sequence + 1,
        prev_event_hash=state.head_hash,
        item_id=snapshot.id,
        prev_revision_hash=None if current is None else current.revision_hash,
        revision_hash=revision_fingerprint(snapshot, answerability_policy_version),
        revision_event_hash=None,
        event_type="annotation_revision",
        payload=payload,
        actor=actor,
    )


def make_verification_spec(state: LedgerState, *, item_id: str, actor: str) -> EventSpec:
    """Bind verification to both current semantic content and revision occurrence."""
    current = _current_item(state, item_id)
    return _transition_spec(state, current, event_type="verification", actor=actor)


def make_rejection_spec(state: LedgerState, *, item_id: str, actor: str) -> EventSpec:
    """Create a rejection event for the current item revision."""
    current = _current_item(state, item_id)
    return _transition_spec(state, current, event_type="rejection", actor=actor)


def make_reinstatement_spec(state: LedgerState, *, item_id: str, actor: str) -> EventSpec:
    """Create a reinstatement event that returns a rejected item unverified."""
    current = _current_item(state, item_id)
    return _transition_spec(state, current, event_type="reinstatement", actor=actor)


def append(
    ledger_dir: Path,
    event_spec: EventSpec,
    clock: Callable[[], datetime] | None = None,
) -> LedgerEvent:
    """Validate and atomically publish one event, returning an idempotent retry if present."""
    state = replay(ledger_dir)
    operation_id = _operation_id(event_spec)
    existing = state.operations.get(operation_id)
    if existing is not None:
        return existing
    if event_spec.sequence != state.sequence + 1 or event_spec.prev_event_hash != state.head_hash:
        raise LedgerConflictError("Event spec is stale; ledger head changed before publication")
    event_time = (clock or (lambda: datetime.now(UTC)))()
    if event_time.tzinfo is None or event_time.utcoffset() != UTC.utcoffset(event_time):
        raise LedgerError("Event clock must return a timezone-aware UTC datetime")
    timestamp = event_time.astimezone(UTC)
    event_values = {
        "ledger_schema_version": LEDGER_SCHEMA_VERSION,
        "sequence": event_spec.sequence,
        "prev_event_hash": event_spec.prev_event_hash,
        "item_id": event_spec.item_id,
        "prev_revision_hash": event_spec.prev_revision_hash,
        "revision_hash": event_spec.revision_hash,
        "revision_event_hash": event_spec.revision_event_hash,
        "event_type": event_spec.event_type,
        "payload": event_spec.payload,
        "actor": event_spec.actor,
        "timestamp_utc": timestamp.isoformat().replace("+00:00", "Z"),
        "operation_id": operation_id,
    }
    event_values["event_hash"] = _sha256_canonical(event_values)
    try:
        event = LedgerEvent.model_validate(event_values)
    except ValidationError as error:
        raise LedgerError(f"Invalid ledger event: {error}") from error
    _validate_event_integrity(event)
    _apply_event(state, event)
    return _publish_event(ledger_dir, event)


def replay(ledger_dir: Path) -> LedgerState:
    """Validate all published event files and deterministically reconstruct item state."""
    if ledger_dir.is_symlink():
        raise LedgerError(f"Ledger path must not be a symlink: {ledger_dir}")
    if ledger_dir.exists() and not ledger_dir.is_dir():
        raise LedgerError(f"Ledger path is not a directory: {ledger_dir}")
    events_dir = ledger_dir / "events"
    if events_dir.is_symlink():
        raise LedgerError(f"Ledger events path must not be a symlink: {events_dir}")
    if not events_dir.exists():
        return LedgerState(events=(), items={}, head_hash=None, operations={})
    if not events_dir.is_dir():
        raise LedgerError(f"Ledger events path is not a directory: {events_dir}")
    names = sorted(path.name for path in events_dir.iterdir())
    published: list[tuple[int, Path]] = []
    temporary_artifacts: list[Path] = []
    for name in names:
        if _TEMP_FILENAME_PATTERN.fullmatch(name):
            temporary = events_dir / name
            if temporary.is_symlink() or not temporary.is_file():
                raise LedgerError(f"Recognized temp artifact is not a regular file: {name}")
            temporary_artifacts.append(temporary)
            continue
        match = _EVENT_FILENAME_PATTERN.fullmatch(name)
        if match is None:
            raise LedgerError(f"Unrecognized published ledger file: {name}")
        published.append((int(match.group(1)), events_dir / name))

    state = LedgerState(events=(), items={}, head_hash=None, operations={})
    for expected_sequence, (filename_sequence, path) in enumerate(published, start=1):
        if filename_sequence != expected_sequence:
            raise LedgerError(
                f"Ledger sequence gap or reorder at sequence {expected_sequence}: {path.name}"
            )
        event = _read_event(path)
        if event.sequence != filename_sequence:
            raise LedgerError(
                f"Event sequence disagrees with filename at sequence {filename_sequence}"
            )
        if event.operation_id in state.operations:
            raise LedgerError(f"Duplicate logical event at sequence {event.sequence}")
        state = _apply_event(state, event)
    return replace(state, temporary_artifacts=tuple(temporary_artifacts))


def report_temporary_artifacts(ledger_dir: Path) -> tuple[Path, ...]:
    """List recognized interrupted-publication temp files without opening or deleting them."""
    if ledger_dir.is_symlink():
        raise LedgerError(f"Ledger path must not be a symlink: {ledger_dir}")
    events_dir = ledger_dir / "events"
    if events_dir.is_symlink():
        raise LedgerError(f"Ledger events path must not be a symlink: {events_dir}")
    if not events_dir.is_dir():
        return ()
    artifacts = tuple(
        sorted(path for path in events_dir.iterdir() if _TEMP_FILENAME_PATTERN.fullmatch(path.name))
    )
    if any(path.is_symlink() or not path.is_file() for path in artifacts):
        raise LedgerError("Recognized temp artifact is not a regular file")
    return artifacts


def serialize_event(event: LedgerEvent) -> bytes:
    """Return the deterministic on-disk encoding for one validated event."""
    return canonical_json_bytes(event.model_dump(mode="json")) + b"\n"


def _publish_event(ledger_dir: Path, event: LedgerEvent) -> LedgerEvent:
    """Publish complete bytes under a sequence path using an atomic no-overwrite hard link.

    The staging file is written and fsynced in the target directory first. ``os.link`` exposes
    the complete inode atomically and fails if the sequence path already exists on POSIX and
    Windows filesystems that support hard links. Unsupported filesystems fail closed.
    """
    _validate_event_integrity(event)
    if ledger_dir.is_symlink():
        raise LedgerError(f"Ledger path must not be a symlink: {ledger_dir}")
    events_dir = ledger_dir / "events"
    events_dir.mkdir(parents=True, exist_ok=True)
    if events_dir.is_symlink():
        raise LedgerError(f"Ledger events path must not be a symlink: {events_dir}")
    destination = events_dir / f"{event.sequence:08d}.json"
    if destination.exists() or destination.is_symlink():
        existing = _read_event(destination)
        if existing.operation_id == event.operation_id:
            if _operation_id_from_event(existing) != _operation_id_from_event(event):
                raise LedgerConflictError(
                    f"Conflicting event content for sequence {event.sequence}"
                )
            return existing
        raise LedgerConflictError(f"Conflicting event already owns sequence {event.sequence}")
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".event-{event.sequence:08d}-", suffix=".tmp", dir=events_dir
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as output:
            output.write(serialize_event(event))
            output.flush()
            os.fsync(output.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError as error:
            existing = _read_event(destination)
            if existing.operation_id == event.operation_id:
                if _operation_id_from_event(existing) != _operation_id_from_event(event):
                    raise LedgerConflictError(
                        f"Conflicting event content for sequence {event.sequence}"
                    ) from error
                return existing
            raise LedgerConflictError(
                f"Conflicting event already owns sequence {event.sequence}"
            ) from error
        try:
            temporary.unlink()
        except OSError:
            # Publication is committed; replay reports the leftover recognized temp path.
            pass
        return event
    except Exception:
        # A failed or interrupted publication leaves its temp artifact for explicit recovery.
        raise


def _current_item(state: LedgerState, item_id: str) -> ItemLedgerState:
    current = state.items.get(item_id)
    if current is None:
        raise LedgerError(f"No current annotation revision for item {item_id}")
    return current


def _annotation_status(item: DatasetItemV2) -> Literal["unresolved", "resolved"]:
    """Report annotation resolution independently from final-publication eligibility."""
    return "unresolved" if item.answerability_class is None else "resolved"


def _transition_spec(
    state: LedgerState,
    current: ItemLedgerState,
    *,
    event_type: Literal["verification", "rejection", "reinstatement"],
    actor: str,
) -> EventSpec:
    """Create an event spec bound to the current item revision occurrence."""
    return EventSpec(
        sequence=state.sequence + 1,
        prev_event_hash=state.head_hash,
        item_id=current.snapshot.id,
        prev_revision_hash=current.revision_hash,
        revision_hash=current.revision_hash,
        revision_event_hash=current.revision_event_hash,
        event_type=event_type,
        payload={},
        actor=actor,
    )


def _operation_fields(spec: EventSpec) -> dict[str, Any]:
    """Return request identity fields, intentionally excluding the clock timestamp."""
    return {
        "ledger_schema_version": LEDGER_SCHEMA_VERSION,
        "sequence": spec.sequence,
        "prev_event_hash": spec.prev_event_hash,
        "item_id": spec.item_id,
        "prev_revision_hash": spec.prev_revision_hash,
        "revision_hash": spec.revision_hash,
        "revision_event_hash": spec.revision_event_hash,
        "event_type": spec.event_type,
        "payload": spec.payload,
        "actor": spec.actor,
    }


def _operation_id(spec: EventSpec) -> str:
    """Create a stable idempotency key for one request against one observed ledger head."""
    return _sha256_canonical(_operation_fields(spec))


def _operation_id_from_event(event: LedgerEvent) -> str:
    """Recompute a request identity from persisted event fields without its timestamp."""
    return _sha256_canonical(
        event.model_dump(mode="json", exclude={"timestamp_utc", "event_hash", "operation_id"})
    )


def _sha256_canonical(value: object) -> str:
    """Return the SHA-256 digest of canonical JSON bytes."""
    try:
        return hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    except (TypeError, ValueError) as error:
        raise LedgerError(f"Ledger payload is not canonical JSON: {error}") from error


def _validate_event_integrity(event: LedgerEvent) -> None:
    """Validate event hash, operation identity, schema and payload shape."""
    if event.ledger_schema_version != LEDGER_SCHEMA_VERSION:
        raise LedgerError(f"Unsupported ledger schema version: {event.ledger_schema_version}")
    calculated = _sha256_canonical(event.model_dump(mode="json", exclude={"event_hash"}))
    if calculated != event.event_hash:
        raise LedgerError(f"Ledger event hash mismatch at sequence {event.sequence}")
    if _operation_id_from_event(event) != event.operation_id:
        raise LedgerError(f"Ledger operation identity mismatch at sequence {event.sequence}")
    if event.event_type == "annotation_revision":
        _validate_revision_payload(event)
    elif event.payload:
        raise LedgerError(
            f"Unexpected payload fields for {event.event_type} at sequence {event.sequence}"
        )


def _validate_revision_payload(event: LedgerEvent) -> tuple[DatasetItemV2, str, SourceRef | None]:
    """Validate exact revision payload fields, schema, policy, and fingerprint."""
    if set(event.payload) != {"answerability_policy_version", "snapshot", "source_ref"}:
        raise LedgerError(f"Invalid annotation payload fields at sequence {event.sequence}")
    policy = event.payload["answerability_policy_version"]
    if not isinstance(policy, str) or policy not in SUPPORTED_ANSWERABILITY_POLICY_VERSIONS:
        raise LedgerError(f"Unsupported answerability policy version at sequence {event.sequence}")
    raw_snapshot = event.payload["snapshot"]
    if not isinstance(raw_snapshot, dict):
        raise LedgerError(f"Annotation snapshot must be an object at sequence {event.sequence}")
    try:
        snapshot = DatasetItemV2.model_validate(raw_snapshot)
        source_raw = event.payload["source_ref"]
        source_ref = None if source_raw is None else _SOURCE_REF_ADAPTER.validate_python(source_raw)
    except ValidationError as error:
        raise LedgerError(
            f"Invalid annotation snapshot or source_ref at sequence {event.sequence}"
        ) from error
    if (
        snapshot.id != event.item_id
        or snapshot.verified
        or snapshot.verified_by is not None
        or snapshot.verified_at is not None
    ):
        raise LedgerError(
            f"Invalid item identity or forged verification at sequence {event.sequence}"
        )
    if revision_fingerprint(snapshot, policy) != event.revision_hash:
        raise LedgerError(f"Revision fingerprint mismatch at sequence {event.sequence}")
    return snapshot, policy, source_ref


def _apply_event(state: LedgerState, event: LedgerEvent) -> LedgerState:
    """Validate predecessor and state transition, then return a new replay state."""
    _validate_event_integrity(event)
    expected_sequence = state.sequence + 1
    if event.sequence != expected_sequence:
        raise LedgerError(f"Ledger sequence gap at sequence {expected_sequence}")
    if event.prev_event_hash != state.head_hash:
        raise LedgerError(f"Previous-event hash mismatch at sequence {event.sequence}")
    current = state.items.get(event.item_id)
    items = dict(state.items)

    if event.event_type == "annotation_revision":
        snapshot, policy, source_ref = _validate_revision_payload(event)
        if current is None:
            if event.prev_revision_hash is not None or source_ref is None:
                raise LedgerError(
                    f"Initial revision requires source_ref at sequence {event.sequence}"
                )
        else:
            if current.status == "rejected":
                raise LedgerError(f"Item {event.item_id} is rejected; reinstate before revision")
            if event.prev_revision_hash != current.revision_hash or source_ref is not None:
                raise LedgerError(f"Previous-revision binding failed at sequence {event.sequence}")
            if event.revision_hash == current.revision_hash:
                raise LedgerError(f"Duplicate revision for item {event.item_id}")
            source_ref = current.source_ref
        if source_ref is None or source_ref.source_item_id != event.item_id:
            raise LedgerError(f"Missing or mismatched source_ref at sequence {event.sequence}")
        if snapshot.legacy_answerable is not None and not isinstance(
            source_ref, ConvertedV1SourceRef
        ):
            raise LedgerError(
                f"Converted v1 item lacks converted_v1 source_ref at sequence {event.sequence}"
            )
        status = _annotation_status(snapshot)
        items[event.item_id] = ItemLedgerState(
            status=status,
            snapshot=snapshot,
            answerability_policy_version=policy,
            source_ref=source_ref,
            revision_hash=event.revision_hash,
            revision_event_hash=event.event_hash,
            effective_verified=False,
        )
    else:
        if current is None:
            raise LedgerError(
                f"Transition has no predecessor revision at sequence {event.sequence}"
            )
        if (
            event.prev_revision_hash != current.revision_hash
            or event.revision_hash != current.revision_hash
            or event.revision_event_hash != current.revision_event_hash
        ):
            raise LedgerError(f"Stale revision occurrence at sequence {event.sequence}")
        if event.event_type == "verification":
            if current.status == "rejected":
                raise LedgerError(f"Cannot verify rejected item {event.item_id}")
            if current.status == "unresolved":
                raise LedgerError(f"Cannot verify unresolved or ineligible item {event.item_id}")
            if not is_v2_final_eligible(current.snapshot):
                raise LedgerError(f"Item {event.item_id} is not final eligible")
            if current.effective_verified:
                raise LedgerError(f"Current revision is already verified for item {event.item_id}")
            items[event.item_id] = replace(current, status="verified", effective_verified=True)
        elif event.event_type == "rejection":
            if current.status == "rejected":
                raise LedgerError(f"Item {event.item_id} is already rejected")
            items[event.item_id] = replace(current, status="rejected", effective_verified=False)
        elif event.event_type == "reinstatement":
            if current.status != "rejected":
                raise LedgerError(f"Only a rejected item can be reinstated: {event.item_id}")
            reinstated_status = _annotation_status(current.snapshot)
            items[event.item_id] = replace(
                current, status=reinstated_status, effective_verified=False
            )

    events = (*state.events, event)
    operations = dict(state.operations)
    operations[event.operation_id] = event
    return LedgerState(
        events=events, items=items, head_hash=event.event_hash, operations=operations
    )


def _read_event(path: Path) -> LedgerEvent:
    """Read a published event while rejecting duplicate JSON keys and malformed schemas."""
    if path.is_symlink() or not path.is_file():
        raise LedgerError(f"Published event must be a regular non-symlink file: {path.name}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        if not isinstance(raw, dict):
            raise LedgerError(f"Published event must be a JSON object: {path.name}")
        return LedgerEvent.model_validate(raw)
    except (OSError, json.JSONDecodeError, ValidationError) as error:
        raise LedgerError(f"Malformed published event {path.name}: {error}") from error


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON keys instead of silently keeping the last value."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LedgerError(f"Duplicate JSON key in published event: {key}")
        result[key] = value
    return result
