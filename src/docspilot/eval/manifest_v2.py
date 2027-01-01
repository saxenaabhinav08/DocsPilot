"""Schema-v2 finalized artifact construction and integrity verification.

The staged writer remains internal and publication remains disabled. The strict public
loader reuses this module's manifest, inventory, provenance, and ledger verifier.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    model_validator,
)

from docspilot.eval.corpus import (
    PinnedCorpus,
    indexed_corpus_content_fingerprint,
    read_pins,
)
from docspilot.eval.dataset import (
    ANSWERABILITY_POLICY_VERSION,
    CLASSES_V2,
    SUPPORTED_ANSWERABILITY_POLICY_VERSIONS,
    V2_CATEGORIES,
    DatasetHeader,
    DatasetHeaderV2,
    DatasetItem,
    DatasetItemV2,
    count_v2_items,
    file_sha256,
    is_v2_final_eligible,
    section_split_target_size,
    validate_v2_final_item,
)
from docspilot.eval.ledger import (
    ConvertedV1SourceRef,
    ItemLedgerState,
    LedgerState,
    canonical_record_fingerprint,
    replay,
    revision_fingerprint,
)

HASH_PATTERN = r"^[0-9a-f]{64}$"
MANIFEST_VERSION_V2 = "2.0"
MANDATORY_EXCLUSION_ID = "9c3c8721ccc37b35b4dc"
MANDATORY_EXCLUSION_REASON = (
    "Previously reviewed reference-answer claims are not supported by the saved evidence; "
    "the source record and decision history remain unchanged."
)


class ManifestV2Error(ValueError):
    """A staged schema-v2 artifact is malformed, inconsistent, or insufficiently verifiable."""


class ManifestRevisionV2(BaseModel):
    """Replay-derived commitment to one current revision occurrence."""

    model_config = ConfigDict(extra="forbid", strict=True)

    item_id: StrictStr = Field(min_length=1)
    revision_hash: StrictStr = Field(pattern=HASH_PATTERN)
    revision_event_hash: StrictStr = Field(pattern=HASH_PATTERN)
    answerability_policy_version: StrictStr = Field(min_length=1)
    status: Literal["unresolved", "resolved", "verified", "rejected"]
    effective_verified: StrictBool


class ManifestExclusionV2(BaseModel):
    """Deterministic reason a replayed candidate is not in either final split."""

    model_config = ConfigDict(extra="forbid", strict=True)

    item_id: StrictStr = Field(min_length=1)
    reason_code: Literal[
        "mandatory_exclusion",
        "explicit_exclusion",
        "rejected",
        "unresolved",
        "not_final_eligible",
    ]
    reason: StrictStr = Field(min_length=1)


class ManifestSourceSnapshotV2(BaseModel):
    """Fingerprint and copied-file inventory for one immutable provenance snapshot."""

    model_config = ConfigDict(extra="forbid", strict=True)

    identity: StrictStr = Field(min_length=1)
    root: Literal["provenance/conversion-source-v1", "provenance/promotion-source-v2"]
    fingerprint: StrictStr = Field(pattern=HASH_PATTERN)
    files: dict[StrictStr, StrictStr]

    @model_validator(mode="after")
    def validate_file_map(self) -> ManifestSourceSnapshotV2:
        """Require safe relative names and well-formed digests."""
        _validate_hash_map(self.files, "source snapshot")
        return self


class ManifestSplitV2(BaseModel):
    """Deterministic split target, realized membership size, and provenance."""

    model_config = ConfigDict(extra="forbid", strict=True)

    seed: StrictInt
    target_fraction: StrictFloat = Field(gt=0.0, lt=1.0)
    target_size: StrictInt | None = Field(default=None, ge=0)
    actual_size: StrictInt = Field(ge=0)
    actual_fraction: StrictFloat | None
    deviation: StrictInt | None
    adequacy: Literal["target_reached_tolerance_unspecified"]
    grouping: Literal["connected-source-sections-v1"]
    provenance: Literal["exposed_validation"]


class ManifestExposureEventV2(BaseModel):
    """Evidence record describing whether one historical exposure event is known."""

    model_config = ConfigDict(extra="forbid", strict=True)

    event_type: Literal["historical_test_split", "manual_pilot", "non_exposure_attestation"]
    record_available: StrictBool
    source: StrictStr = Field(min_length=1)
    item_ids: list[StrictStr] | None

    @model_validator(mode="after")
    def validate_event_ids(self) -> ManifestExposureEventV2:
        """Keep unavailable exposure records distinct from explicitly empty records."""
        if self.record_available != (self.item_ids is not None):
            raise ValueError("Exposure event availability must match whether IDs are recorded")
        if self.item_ids is not None and self.item_ids != sorted(set(self.item_ids)):
            raise ValueError("Exposure event item IDs must be sorted and unique")
        return self


class ManifestExposureV2(BaseModel):
    """Disjoint exposure accounting for the final test split."""

    model_config = ConfigDict(extra="forbid", strict=True)

    test_split_provenance: Literal["exposed_validation"]
    historical_test_split_event: ManifestExposureEventV2
    pilot_event: ManifestExposureEventV2
    non_exposure_event: ManifestExposureEventV2
    direct_ids: list[StrictStr]
    section_overlap_risk_ids: list[StrictStr]
    known_unexposed_ids: list[StrictStr]
    unknown_ids: list[StrictStr]
    direct_count: StrictInt
    section_overlap_count: StrictInt
    known_unexposed_count: StrictInt
    unknown_count: StrictInt
    unique_exposed_count: StrictInt
    planned_test_total: StrictInt

    @model_validator(mode="after")
    def validate_partition(self) -> ManifestExposureV2:
        """Require sorted, disjoint exposure groups with matching counts."""
        groups = [
            self.direct_ids,
            self.section_overlap_risk_ids,
            self.known_unexposed_ids,
            self.unknown_ids,
        ]
        if any(group != sorted(set(group)) for group in groups):
            raise ValueError("Exposure ID lists must be sorted and unique")
        if any(
            set(groups[left]) & set(groups[right]) for left in range(4) for right in range(left)
        ):
            raise ValueError("Exposure partitions must be disjoint")
        expected = (
            len(self.direct_ids),
            len(self.section_overlap_risk_ids),
            len(self.known_unexposed_ids),
            len(self.unknown_ids),
            len(set(self.direct_ids) | set(self.section_overlap_risk_ids)),
            sum(map(len, groups)),
        )
        actual = (
            self.direct_count,
            self.section_overlap_count,
            self.known_unexposed_count,
            self.unknown_count,
            self.unique_exposed_count,
            self.planned_test_total,
        )
        if expected != actual:
            raise ValueError("Exposure counts disagree with exposure ID lists")
        return self


class ManifestV2(BaseModel):
    """Strict, typed finalized schema-v2 manifest wire model."""

    model_config = ConfigDict(extra="forbid", strict=True)

    manifest_version: Literal["2.0"]
    manifest_type: Literal["finalized"]
    status: Literal["sealed"]
    sealed: StrictBool
    finalized: StrictBool
    dataset_version: StrictStr = Field(min_length=1)
    schema_version: Literal["2.0"]
    answerability_policy_version: StrictStr = Field(min_length=1)
    corpus_version: StrictStr = Field(min_length=1)
    corpus_pins_fingerprint: StrictStr = Field(pattern=HASH_PATTERN)
    indexed_corpus_content_fingerprint: StrictStr = Field(pattern=HASH_PATTERN)
    source_snapshots: dict[
        Literal["conversion_source_v1", "promotion_source_v2"], ManifestSourceSnapshotV2
    ]
    conversion_provenance_sha256: StrictStr = Field(pattern=HASH_PATTERN)
    historical_review_log_sha256: StrictStr = Field(pattern=HASH_PATTERN)
    ledger_schema_version: Literal["1.0"]
    ledger_event_count: StrictInt = Field(ge=1)
    ledger_head_hash: StrictStr = Field(pattern=HASH_PATTERN)
    current_revisions: list[ManifestRevisionV2]
    tuning_ids: list[StrictStr]
    test_ids: list[StrictStr]
    exclusions: list[ManifestExclusionV2]
    candidate_count: StrictInt = Field(ge=1)
    candidate_accounting: dict[StrictStr, StrictInt]
    category_counts: dict[StrictStr, StrictInt]
    class_counts: dict[StrictStr, StrictInt]
    source_counts: dict[StrictStr, StrictInt]
    verification_counts: dict[StrictStr, StrictInt]
    split: ManifestSplitV2
    exposure: ManifestExposureV2
    thresholds: dict[StrictStr, StrictInt]
    files: dict[StrictStr, StrictStr]
    seal_hash: StrictStr = Field(pattern=HASH_PATTERN)

    @model_validator(mode="after")
    def validate_shape(self) -> ManifestV2:
        """Reject inconsistent booleans, duplicate IDs, and unsafe file paths."""
        if not self.sealed or not self.finalized:
            raise ValueError("Schema-v2 final manifest must be sealed and finalized")
        if set(self.source_snapshots) != {"conversion_source_v1", "promotion_source_v2"}:
            raise ValueError("Schema-v2 manifest requires both source snapshots")
        if self.answerability_policy_version not in SUPPORTED_ANSWERABILITY_POLICY_VERSIONS:
            raise ValueError("Schema-v2 manifest uses an unsupported answerability policy")
        if self.tuning_ids != sorted(set(self.tuning_ids)):
            raise ValueError("Tuning membership must be sorted and unique")
        if self.test_ids != sorted(set(self.test_ids)):
            raise ValueError("Test membership must be sorted and unique")
        if set(self.tuning_ids) & set(self.test_ids):
            raise ValueError("Final tuning and test memberships overlap")
        if len({item.item_id for item in self.current_revisions}) != len(self.current_revisions):
            raise ValueError("Manifest contains duplicate current revision identities")
        if len({item.item_id for item in self.exclusions}) != len(self.exclusions):
            raise ValueError("Manifest contains duplicate exclusions")
        if set(self.candidate_accounting) != {
            "candidate_total",
            "included_total",
            "excluded_total",
        }:
            raise ValueError("Manifest candidate accounting has an unknown field set")
        if set(self.category_counts) != set(V2_CATEGORIES):
            raise ValueError("Manifest category distribution has an unknown field set")
        if set(self.class_counts) != set(CLASSES_V2):
            raise ValueError("Manifest class distribution has an unknown field set")
        if set(self.verification_counts) != {
            "effective_total",
            "effective_class_d",
            "test_effectively_verified",
            *(f"effective_class_{label.lower()}" for label in "ABCDEF"),
        }:
            raise ValueError("Manifest verification counts have an unknown field set")
        if set(self.thresholds) != {
            "eligible_total_required",
            "effectively_verified_required",
            "class_d_required",
            "effectively_verified_class_d_required",
            "eligible_total_actual",
            "effectively_verified_actual",
            "class_d_actual",
            "effectively_verified_class_d_actual",
            "test_effectively_verified_actual",
            "test_total_actual",
        }:
            raise ValueError("Manifest threshold fields have an unknown field set")
        if any(
            revision.answerability_policy_version != self.answerability_policy_version
            for revision in self.current_revisions
        ):
            raise ValueError("Manifest revision uses a different answerability policy")
        _validate_hash_map(self.files, "manifest files")
        return self


@dataclass(frozen=True)
class VerifiedFinalizedV2Artifact:
    """Complete validated split records parsed from the bytes checked by the verifier."""

    manifest: ManifestV2
    tuning_items: tuple[DatasetItemV2, ...]
    test_items: tuple[DatasetItemV2, ...]


class V2PlanLike(Protocol):
    """The read-only fields needed to create a staged v2 final artifact."""

    source_dir: Path
    dataset_version: str
    seed: int
    source_hashes: dict[str, str]
    source_fingerprint: str
    ledger_head_hash: str | None
    ledger_event_count: int
    answerability_policy_version: str
    tuning_items: tuple[DatasetItemV2, ...]
    test_items: tuple[DatasetItemV2, ...]
    exclusions: tuple[dict[str, str], ...]
    threshold_failures: tuple[str, ...]
    split_report: dict[str, Any]
    exposure_report: dict[str, Any]


def canonical_json_bytes(value: object) -> bytes:
    """Serialize JSON deterministically for v2 fingerprints and seals."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def canonical_fingerprint(value: object) -> str:
    """Return a SHA-256 over canonical JSON bytes."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def calculate_manifest_v2_seal(manifest: dict[str, Any]) -> str:
    """Hash a complete manifest object while omitting its self-referential seal."""
    payload = {key: value for key, value in manifest.items() if key != "seal_hash"}
    return canonical_fingerprint(payload)


def indexed_pins_fingerprint(corpus: PinnedCorpus) -> str:
    """Fingerprint the normalized corpus pins independently from document contents."""
    pins = {source: pin.model_dump(mode="json") for source, pin in sorted(corpus.pins.items())}
    return canonical_fingerprint(pins)


def write_staged_v2_output(
    plan: V2PlanLike,
    staging_dir: Path,
    *,
    corpus: PinnedCorpus,
) -> ManifestV2:
    """Write and fully verify a sealed v2 artifact inside an owned empty staging directory.

    This is intentionally internal: it does not publish, enable `--apply`, or dispatch a
    public loader. The caller owns cleanup and eventual publication.
    """
    if plan.threshold_failures:
        raise ManifestV2Error("Cannot stage a blocked promotion plan")
    source = plan.source_dir.resolve(strict=True)
    stage = staging_dir.resolve(strict=True)
    if source == stage or source in stage.parents or stage in source.parents:
        raise ManifestV2Error("Staging directory must be disjoint from the promotion source")
    if not stage.is_dir() or any(stage.iterdir()):
        raise ManifestV2Error("Staging directory must exist and be empty")
    source_files = _inventory(source)
    if {name: digest for name, (_, digest) in source_files.items()} != plan.source_hashes:
        raise ManifestV2Error("Promotion source changed after planning")

    from docspilot.eval.review_v2 import _converted_state

    header, _, state = _converted_state(source)
    if (
        header.answerability_policy_version != plan.answerability_policy_version
        or state.head_hash != plan.ledger_head_hash
        or len(state.events) != plan.ledger_event_count
    ):
        raise ManifestV2Error("Promotion plan ledger identity is stale")
    if MANDATORY_EXCLUSION_ID not in state.items:
        raise ManifestV2Error("Mandatory excluded candidate is missing from promotion source")
    _validate_plan_membership(plan, state)
    _validate_corpus_against_header(corpus, header)
    _validate_evidence([*plan.tuning_items, *plan.test_items], corpus)

    conversion_provenance_path = source / "conversion_provenance.json"
    conversion_provenance = _strict_json_file(conversion_provenance_path, "conversion provenance")
    if not isinstance(conversion_provenance, dict):
        raise ManifestV2Error("Conversion provenance must be a JSON object")
    original_source_name = conversion_provenance.get("source_directory")
    if (
        not isinstance(original_source_name, str)
        or Path(original_source_name).name != original_source_name
    ):
        raise ManifestV2Error("Conversion provenance has an unsafe original source identity")
    original_source = source.parent / original_source_name
    original_files = _inventory(original_source)
    expected_original = conversion_provenance.get("source_file_sha256")
    if (
        not isinstance(expected_original, dict)
        or {name: digest for name, (_, digest) in original_files.items()} != expected_original
    ):
        raise ManifestV2Error(
            "Original v1 conversion source no longer matches conversion provenance"
        )
    _verify_conversion_source_refs(state, original_source)

    promotion_snapshot = stage / "provenance" / "promotion-source-v2"
    conversion_snapshot = stage / "provenance" / "conversion-source-v1"
    _copy_inventory(source, promotion_snapshot, source_files)
    _copy_inventory(original_source, conversion_snapshot, original_files)

    event_source = source / "ledger" / "events"
    if not event_source.is_dir():
        raise ManifestV2Error("Promotion source has no complete ledger event directory")
    _copy_inventory(source / "ledger", stage / "ledger", _inventory(source / "ledger"))
    for filename in ("corpus-pins.yaml", "conversion_provenance.json", "review_decisions.jsonl"):
        source_path = source / filename
        if not source_path.is_file():
            raise ManifestV2Error(
                f"Promotion source is missing required provenance file: {filename}"
            )
        shutil.copyfile(source_path, stage / filename)

    if _inventory(source) != source_files or _inventory(original_source) != original_files:
        raise ManifestV2Error("A source dataset changed while provenance was being copied")

    replayed = state.items
    verification_events = {
        event.item_id: event for event in state.events if event.event_type == "verification"
    }
    by_id = {item.id: item for item in (*plan.tuning_items, *plan.test_items)}
    output_items: dict[str, list[DatasetItemV2]] = {"tuning": [], "test": []}
    for split, source_items in (("tuning", plan.tuning_items), ("test", plan.test_items)):
        for item in sorted(source_items, key=lambda current: current.id):
            entry = replayed[item.id]
            verify_event = verification_events.get(item.id) if entry.effective_verified else None
            if verify_event is None and entry.effective_verified:
                raise ManifestV2Error(
                    f"Verified item lacks its current verification event: {item.id}"
                )
            output_items[split].append(
                entry.snapshot.model_copy(
                    update={
                        "split": split,
                        "verified": entry.effective_verified,
                        "verified_by": verify_event.actor if verify_event else None,
                        "verified_at": (
                            _utc_datetime(verify_event.timestamp_utc) if verify_event else None
                        ),
                    }
                )
            )
    all_items = [*output_items["tuning"], *output_items["test"]]
    if set(by_id) != {item.id for item in all_items}:
        raise ManifestV2Error("Final split projection lost or duplicated a planned candidate")
    for item in all_items:
        validate_v2_final_item(item)

    _write_jsonl(stage / "tuning.jsonl", output_items["tuning"])
    _write_jsonl(stage / "test.jsonl", output_items["test"])
    counts = count_v2_items(all_items)
    (stage / "counts.json").write_text(
        json.dumps(counts, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    pins = read_pins(source / "corpus-pins.yaml")
    pins_map = {name: pin.model_dump(mode="json") for name, pin in sorted(pins.items())}
    pin_fingerprint = canonical_fingerprint(pins_map)
    header_pins = {
        name: pin.model_dump(mode="json") for name, pin in sorted(header.corpora.items())
    }
    if pins_map != header_pins:
        raise ManifestV2Error("corpus-pins.yaml does not match the converted dataset header")
    if pin_fingerprint != indexed_pins_fingerprint(corpus):
        raise ManifestV2Error("Pinned corpus fingerprint differs from the loaded corpus")
    source_header = _strict_model_file(source / "header.json", DatasetHeaderV2)
    header_out = DatasetHeaderV2(
        schema_version="2.0",
        answerability_policy_version=source_header.answerability_policy_version,
        dataset_version=plan.dataset_version,
        corpus_version=source_header.corpus_version,
        seed=plan.seed,
        test_fraction=source_header.test_fraction,
        corpora=source_header.corpora,
        files={
            "tuning.jsonl": file_sha256(stage / "tuning.jsonl"),
            "test.jsonl": file_sha256(stage / "test.jsonl"),
        },
    )
    (stage / "header.json").write_text(
        header_out.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    exclusions = _complete_exclusions(state, by_id, plan.exclusions)
    included_ids = set(by_id)
    if included_ids & {item.item_id for item in exclusions}:
        raise ManifestV2Error("Candidate is both included and excluded")
    if included_ids | {item.item_id for item in exclusions} != set(state.items):
        raise ManifestV2Error("Final candidate accounting is incomplete")
    if MANDATORY_EXCLUSION_ID in included_ids:
        raise ManifestV2Error("Mandatory excluded candidate appears in final membership")

    current_revisions = [
        ManifestRevisionV2(
            item_id=item_id,
            revision_hash=entry.revision_hash,
            revision_event_hash=entry.revision_event_hash,
            answerability_policy_version=entry.answerability_policy_version,
            status=entry.status,
            effective_verified=entry.effective_verified,
        )
        for item_id, entry in sorted(state.items.items())
    ]
    final_revisions = {revision.item_id: revision for revision in current_revisions}
    for item in all_items:
        entry = state.items[item.id]
        commitment = final_revisions.get(item.id)
        if commitment is None or revision_fingerprint(item, entry.answerability_policy_version) != (
            commitment.revision_hash
        ):
            raise ManifestV2Error(
                f"Final split record differs from current ledger revision: {item.id}"
            )

    candidate_accounting = _candidate_accounting(state, included_ids, exclusions)
    category_totals = Counter(item.category for item in all_items)
    class_totals = Counter(item.answerability_class for item in all_items)
    category_counts = {category: category_totals[category] for category in V2_CATEGORIES}
    class_counts = {
        answerability_class: class_totals[answerability_class] for answerability_class in CLASSES_V2
    }
    source_counts = dict(sorted(Counter(item.source for item in all_items).items()))
    verification_counts = {
        "effective_total": sum(state.items[item.id].effective_verified for item in all_items),
        "effective_class_d": sum(
            item.answerability_class == "D" and state.items[item.id].effective_verified
            for item in all_items
        ),
        "test_effectively_verified": sum(
            state.items[item.id].effective_verified for item in output_items["test"]
        ),
        **{
            f"effective_class_{answerability_class.lower()}": sum(
                item.answerability_class == answerability_class
                and state.items[item.id].effective_verified
                for item in all_items
            )
            for answerability_class in "ABCDEF"
        },
    }
    thresholds = {
        "eligible_total_required": 200,
        "effectively_verified_required": 60,
        "class_d_required": 40,
        "effectively_verified_class_d_required": 40,
        "eligible_total_actual": len(all_items),
        "effectively_verified_actual": verification_counts["effective_total"],
        "class_d_actual": sum(item.answerability_class == "D" for item in all_items),
        "effectively_verified_class_d_actual": verification_counts["effective_class_d"],
        "test_effectively_verified_actual": verification_counts["test_effectively_verified"],
        "test_total_actual": len(output_items["test"]),
    }
    if (
        thresholds["eligible_total_actual"] < 200
        or thresholds["effectively_verified_actual"] < 60
        or thresholds["class_d_actual"] < 40
        or thresholds["effectively_verified_class_d_actual"] < 40
        or thresholds["test_effectively_verified_actual"] != thresholds["test_total_actual"]
        or not output_items["tuning"]
        or not output_items["test"]
    ):
        raise ManifestV2Error("Staged final artifact does not meet all existing promotion gates")

    source_snapshots = {
        "conversion_source_v1": {
            "identity": original_source_name,
            "root": "provenance/conversion-source-v1",
            "fingerprint": canonical_fingerprint(expected_original),
            "files": dict(sorted(expected_original.items())),
        },
        "promotion_source_v2": {
            "identity": source_header.dataset_version,
            "root": "provenance/promotion-source-v2",
            "fingerprint": plan.source_fingerprint,
            "files": {name: digest for name, (_, digest) in source_files.items()},
        },
    }
    all_output_hashes = _inventory(stage)
    split_total = len(all_items)
    actual_fraction = len(output_items["test"]) / split_total if split_total else None
    target_size = plan.split_report.get("target_size")
    split_adequacy = (
        "not_assessable_empty_pool"
        if split_total == 0
        else plan.split_report.get("adequacy_status", "unknown")
    )
    exposure = _exposure_metadata(output_items, state)
    manifest_data: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION_V2,
        "manifest_type": "finalized",
        "status": "sealed",
        "sealed": True,
        "finalized": True,
        "dataset_version": plan.dataset_version,
        "schema_version": "2.0",
        "answerability_policy_version": header_out.answerability_policy_version,
        "corpus_version": header_out.corpus_version,
        "corpus_pins_fingerprint": pin_fingerprint,
        "indexed_corpus_content_fingerprint": indexed_corpus_content_fingerprint(corpus),
        "source_snapshots": source_snapshots,
        "conversion_provenance_sha256": file_sha256(stage / "conversion_provenance.json"),
        "historical_review_log_sha256": file_sha256(stage / "review_decisions.jsonl"),
        "ledger_schema_version": "1.0",
        "ledger_event_count": len(state.events),
        "ledger_head_hash": state.head_hash,
        "current_revisions": [item.model_dump(mode="json") for item in current_revisions],
        "tuning_ids": sorted(item.id for item in output_items["tuning"]),
        "test_ids": sorted(item.id for item in output_items["test"]),
        "exclusions": [item.model_dump(mode="json") for item in exclusions],
        "candidate_count": len(state.items),
        "candidate_accounting": candidate_accounting,
        "category_counts": category_counts,
        "class_counts": class_counts,
        "source_counts": source_counts,
        "verification_counts": verification_counts,
        "split": {
            "seed": plan.seed,
            "target_fraction": header_out.test_fraction,
            "target_size": target_size,
            "actual_size": len(output_items["test"]),
            "actual_fraction": actual_fraction,
            "deviation": None if target_size is None else len(output_items["test"]) - target_size,
            "adequacy": split_adequacy,
            "grouping": "connected-source-sections-v1",
            "provenance": "exposed_validation",
        },
        "exposure": exposure,
        "thresholds": thresholds,
        "files": {name: digest for name, (_, digest) in all_output_hashes.items()},
        "seal_hash": "0" * 64,
    }
    manifest_data["seal_hash"] = calculate_manifest_v2_seal(manifest_data)
    manifest = ManifestV2.model_validate(manifest_data)
    (stage / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), sort_keys=True, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    if _inventory(source) != source_files:
        raise ManifestV2Error("Promotion source changed while staged output was being written")
    if _inventory(original_source) != original_files:
        raise ManifestV2Error("Conversion source changed while staged output was being written")
    verify_staged_v2_output(stage, corpus=corpus, require_full_evidence=True)
    return manifest


def verify_staged_v2_output(
    dataset_dir: Path,
    *,
    corpus: PinnedCorpus | None = None,
    require_full_evidence: bool = False,
) -> ManifestV2:
    """Verify a self-contained staged v2 artifact; optionally validate pinned corpus evidence."""
    return verify_finalized_v2_artifact(
        dataset_dir, corpus=corpus, require_full_evidence=require_full_evidence
    ).manifest


def verify_finalized_v2_artifact(
    dataset_dir: Path,
    *,
    corpus: PinnedCorpus | None = None,
    require_full_evidence: bool = False,
) -> VerifiedFinalizedV2Artifact:
    """Verify all final-v2 invariants and return split items from verified JSONL bytes."""
    manifest_path = dataset_dir / "manifest.json"
    raw_manifest = _strict_json_file(manifest_path, "v2 manifest")
    try:
        manifest = ManifestV2.model_validate(raw_manifest)
    except ValidationError as error:
        raise ManifestV2Error(f"Schema-v2 manifest shape is invalid: {error}") from error
    if calculate_manifest_v2_seal(raw_manifest) != manifest.seal_hash:
        raise ManifestV2Error("Schema-v2 manifest seal hash mismatch")
    actual = _inventory(dataset_dir, ignore_manifest=True)
    if {name: digest for name, (_, digest) in actual.items()} != manifest.files:
        raise ManifestV2Error("Schema-v2 payload inventory or file hash mismatch")
    _verify_source_snapshots(dataset_dir, manifest)

    try:
        header = _strict_model_file(dataset_dir / "header.json", DatasetHeaderV2)
    except (OSError, ValueError, ValidationError) as error:
        raise ManifestV2Error(f"Schema-v2 header is invalid: {error}") from error
    if (
        header.dataset_version != manifest.dataset_version
        or header.schema_version != manifest.schema_version
        or header.answerability_policy_version != manifest.answerability_policy_version
        or header.corpus_version != manifest.corpus_version
    ):
        raise ManifestV2Error("Schema-v2 header and manifest identity do not match")
    if manifest.answerability_policy_version != ANSWERABILITY_POLICY_VERSION:
        raise ManifestV2Error("Unsupported answerability policy version")
    pins = read_pins(dataset_dir / "corpus-pins.yaml")
    normalized_pins = {name: pin.model_dump(mode="json") for name, pin in sorted(pins.items())}
    header_pins = {
        name: pin.model_dump(mode="json") for name, pin in sorted(header.corpora.items())
    }
    if normalized_pins != header_pins or canonical_fingerprint(normalized_pins) != (
        manifest.corpus_pins_fingerprint
    ):
        raise ManifestV2Error("Corpus pins do not match header and manifest fingerprints")
    if manifest.files.get("tuning.jsonl") != header.files.get("tuning.jsonl") or manifest.files.get(
        "test.jsonl"
    ) != header.files.get("test.jsonl"):
        raise ManifestV2Error("Schema-v2 header split hashes do not match the manifest")

    try:
        tuning_bytes = (dataset_dir / "tuning.jsonl").read_bytes()
        test_bytes = (dataset_dir / "test.jsonl").read_bytes()
    except OSError as error:
        raise ManifestV2Error(f"Cannot read schema-v2 split bytes: {error}") from error
    if hashlib.sha256(tuning_bytes).hexdigest() != manifest.files.get(
        "tuning.jsonl"
    ) or hashlib.sha256(test_bytes).hexdigest() != manifest.files.get("test.jsonl"):
        raise ManifestV2Error("Schema-v2 split bytes changed between inventory and parsing")
    tuning = _parse_v2_jsonl_bytes(tuning_bytes, "tuning.jsonl")
    test = _parse_v2_jsonl_bytes(test_bytes, "test.jsonl")
    if not tuning or not test:
        raise ManifestV2Error(
            "Finalized schema-v2 dataset requires nonempty tuning and test splits"
        )
    all_items = [*tuning, *test]
    ids = [item.id for item in all_items]
    if len(ids) != len(set(ids)):
        raise ManifestV2Error("Schema-v2 split files contain duplicate IDs or overlap")
    if any(item.split != "tuning" for item in tuning) or any(item.split != "test" for item in test):
        raise ManifestV2Error("Schema-v2 split labels do not match their files")
    if (
        sorted(item.id for item in tuning) != manifest.tuning_ids
        or sorted(item.id for item in test) != manifest.test_ids
    ):
        raise ManifestV2Error("Schema-v2 split membership does not match the manifest")
    if MANDATORY_EXCLUSION_ID in set(ids):
        raise ManifestV2Error("Mandatory excluded candidate appears in a finalized split")

    ledger_state = replay(dataset_dir / "ledger")
    if ledger_state.temporary_artifacts:
        raise ManifestV2Error("Finalized schema-v2 ledger has interrupted temporary artifacts")
    if len(ledger_state.events) != manifest.ledger_event_count or ledger_state.head_hash != (
        manifest.ledger_head_hash
    ):
        raise ManifestV2Error("Schema-v2 ledger identity does not match manifest")
    _verify_semantic_state(manifest, ledger_state, all_items)
    _verify_candidate_accounting(manifest, ledger_state, set(ids))
    _verify_counts_and_thresholds(manifest, all_items, ledger_state, header)
    if _strict_json_file(dataset_dir / "counts.json", "counts file") != count_v2_items(all_items):
        raise ManifestV2Error("Schema-v2 counts file disagrees with split contents")
    _verify_section_isolation(tuning, test)
    _verify_exposure(manifest, {item.id for item in test}, ledger_state)
    _verify_historical_provenance(dataset_dir, manifest)
    if require_full_evidence:
        if corpus is None:
            raise ManifestV2Error("Full evidence validation requires the locally pinned corpus")
        _validate_corpus_against_header(corpus, header)
        if (
            indexed_corpus_content_fingerprint(corpus)
            != manifest.indexed_corpus_content_fingerprint
        ):
            raise ManifestV2Error("Indexed corpus content fingerprint mismatch")
        _validate_evidence(all_items, corpus)
    elif corpus is not None:
        _validate_corpus_against_header(corpus, header)
    return VerifiedFinalizedV2Artifact(manifest, tuple(tuning), tuple(test))


def _validate_plan_membership(plan: V2PlanLike, state: LedgerState) -> None:
    """Ensure plan snapshots and ledger replay are the same set of candidates."""
    planned = [*plan.tuning_items, *plan.test_items]
    ids = [item.id for item in planned]
    if len(ids) != len(set(ids)):
        raise ManifestV2Error("Promotion plan contains duplicate candidate IDs")
    if not set(ids).issubset(state.items):
        raise ManifestV2Error("Promotion plan contains IDs missing from ledger replay")
    if any(
        revision_fingerprint(item, plan.answerability_policy_version)
        != state.items[item.id].revision_hash
        for item in planned
    ):
        raise ManifestV2Error("Promotion plan contains a stale revision occurrence")
    if any(not state.items[item.id].effective_verified for item in plan.test_items):
        raise ManifestV2Error("Promotion plan contains an unverified test item")


def _complete_exclusions(
    state: LedgerState,
    included: dict[str, DatasetItemV2],
    plan_exclusions: tuple[dict[str, str], ...],
) -> list[ManifestExclusionV2]:
    """Record one deterministic exclusion reason for every nonincluded ledger candidate."""
    requested = {record["id"]: record["reason"] for record in plan_exclusions}
    output: list[ManifestExclusionV2] = []
    for item_id, entry in sorted(state.items.items()):
        if item_id in included:
            continue
        reason_code: Literal[
            "mandatory_exclusion",
            "explicit_exclusion",
            "rejected",
            "unresolved",
            "not_final_eligible",
        ]
        if item_id == MANDATORY_EXCLUSION_ID:
            reason_code, reason = "mandatory_exclusion", MANDATORY_EXCLUSION_REASON
        elif item_id in requested:
            reason_code, reason = "explicit_exclusion", requested[item_id]
        elif entry.status == "rejected":
            reason_code, reason = "rejected", "Candidate is rejected in validated ledger replay."
        elif entry.status == "unresolved":
            reason_code, reason = "unresolved", "Candidate answerability is unresolved."
        else:
            reason_code, reason = (
                "not_final_eligible",
                "Candidate is not eligible under the current answerability policy.",
            )
        output.append(ManifestExclusionV2(item_id=item_id, reason_code=reason_code, reason=reason))
    return output


def _candidate_accounting(
    state: LedgerState,
    included: set[str],
    exclusions: list[ManifestExclusionV2],
) -> dict[str, int]:
    """Produce the exact included/excluded candidate partition."""
    excluded = {item.item_id for item in exclusions}
    return {
        "candidate_total": len(state.items),
        "included_total": len(included),
        "excluded_total": len(excluded),
    }


def _verify_semantic_state(
    manifest: ManifestV2, state: LedgerState, final_items: list[DatasetItemV2]
) -> None:
    """Compare split projections and verification flags against authoritative replay."""
    committed = {item.item_id: item for item in manifest.current_revisions}
    if set(committed) != set(state.items):
        raise ManifestV2Error("Manifest current revision inventory disagrees with ledger replay")
    final_by_id = {item.id: item for item in final_items}
    excluded_ids = {exclusion.item_id for exclusion in manifest.exclusions}
    for item_id, entry in state.items.items():
        revision = committed[item_id]
        if (
            revision.revision_hash != entry.revision_hash
            or revision.revision_event_hash != entry.revision_event_hash
            or revision.answerability_policy_version != entry.answerability_policy_version
            or revision.status != entry.status
            or revision.effective_verified != entry.effective_verified
        ):
            raise ManifestV2Error(f"Current revision commitment mismatch for item {item_id}")
        item = final_by_id.get(item_id)
        eligible = entry.status in {"resolved", "verified"} and is_v2_final_eligible(entry.snapshot)
        if item is None:
            if eligible and item_id not in excluded_ids:
                raise ManifestV2Error(
                    f"Eligible ledger revision is absent from final splits: {item_id}"
                )
            continue
        if revision_fingerprint(item, entry.answerability_policy_version) != entry.revision_hash:
            raise ManifestV2Error(f"Final item differs from current ledger revision: {item_id}")
        if item.verified is not entry.effective_verified:
            raise ManifestV2Error(f"Stored verification flag contradicts replay for item {item_id}")
        verification_event = _current_verification_event(state, item_id, entry)
        if entry.effective_verified and verification_event is None:
            raise ManifestV2Error(f"Effective verification event is missing for item {item_id}")
        expected_actor = verification_event.actor if verification_event else None
        expected_time = (
            _utc_datetime(verification_event.timestamp_utc) if verification_event else None
        )
        if item.verified_by != expected_actor or item.verified_at != expected_time:
            raise ManifestV2Error(f"Stored reviewer metadata contradicts replay for item {item_id}")
    expected_included = {
        item_id
        for item_id, entry in state.items.items()
        if item_id not in excluded_ids
        and entry.status in {"resolved", "verified"}
        and is_v2_final_eligible(entry.snapshot)
    }
    if set(final_by_id) != expected_included:
        raise ManifestV2Error("Final split membership does not equal eligible current revisions")


def _current_verification_event(state: LedgerState, item_id: str, entry: ItemLedgerState) -> Any:
    """Find the verification event bound to the exact current revision occurrence."""
    if not entry.effective_verified:
        return None
    return next(
        (
            event
            for event in reversed(state.events)
            if event.item_id == item_id
            and event.event_type == "verification"
            and event.revision_event_hash == entry.revision_event_hash
        ),
        None,
    )


def _verify_candidate_accounting(
    manifest: ManifestV2, state: LedgerState, included_ids: set[str]
) -> None:
    """Require exact one-time accounting of every replayed candidate."""
    excluded_ids = {item.item_id for item in manifest.exclusions}
    if (
        manifest.candidate_count != len(state.items)
        or included_ids & excluded_ids
        or included_ids | excluded_ids != set(state.items)
    ):
        raise ManifestV2Error("Manifest does not account for every candidate exactly once")
    expected_accounting = {
        "candidate_total": len(state.items),
        "included_total": len(included_ids),
        "excluded_total": len(excluded_ids),
    }
    if manifest.candidate_accounting != expected_accounting:
        raise ManifestV2Error("Manifest candidate accounting counts are inconsistent")
    mandatory = [item for item in manifest.exclusions if item.item_id == MANDATORY_EXCLUSION_ID]
    if (
        len(mandatory) != 1
        or mandatory[0].reason_code != "mandatory_exclusion"
        or mandatory[0].reason != MANDATORY_EXCLUSION_REASON
    ):
        raise ManifestV2Error("Mandatory exclusion reason is missing or inconsistent")
    for item_id in excluded_ids:
        if item_id == MANDATORY_EXCLUSION_ID:
            continue
        exclusion = next(item for item in manifest.exclusions if item.item_id == item_id)
        entry = state.items[item_id]
        if entry.status == "rejected":
            expected_code = "rejected"
            expected_reason = "Candidate is rejected in validated ledger replay."
        elif entry.status == "unresolved":
            expected_code = "unresolved"
            expected_reason = "Candidate answerability is unresolved."
        elif not is_v2_final_eligible(entry.snapshot):
            expected_code = "not_final_eligible"
            expected_reason = "Candidate is not eligible under the current answerability policy."
        else:
            if exclusion.reason_code != "explicit_exclusion":
                raise ManifestV2Error("Eligible candidate excluded without an explicit reason")
            continue
        if exclusion.reason_code != expected_code or exclusion.reason != expected_reason:
            raise ManifestV2Error(f"Exclusion reason contradicts replay for item {item_id}")


def _verify_counts_and_thresholds(
    manifest: ManifestV2,
    items: list[DatasetItemV2],
    state: LedgerState,
    header: DatasetHeaderV2,
) -> None:
    """Recompute semantic counts and all unchanged promotion gates."""
    category_totals = Counter(item.category for item in items)
    class_totals = Counter(item.answerability_class for item in items)
    actual_categories = {category: category_totals[category] for category in V2_CATEGORIES}
    actual_classes = {
        answerability_class: class_totals[answerability_class] for answerability_class in CLASSES_V2
    }
    actual_sources = dict(sorted(Counter(item.source for item in items).items()))
    if (
        manifest.category_counts != actual_categories
        or manifest.class_counts != actual_classes
        or manifest.source_counts != actual_sources
    ):
        raise ManifestV2Error("Manifest answerability or category counts disagree with split data")
    effective_total = sum(state.items[item.id].effective_verified for item in items)
    class_d = sum(item.answerability_class == "D" for item in items)
    effective_d = sum(
        item.answerability_class == "D" and state.items[item.id].effective_verified
        for item in items
    )
    test_items = [item for item in items if item.split == "test"]
    effective_test = sum(state.items[item.id].effective_verified for item in test_items)
    expected_verification = {
        "effective_total": effective_total,
        "effective_class_d": effective_d,
        "test_effectively_verified": effective_test,
        **{
            f"effective_class_{answerability_class.lower()}": sum(
                item.answerability_class == answerability_class
                and state.items[item.id].effective_verified
                for item in items
            )
            for answerability_class in "ABCDEF"
        },
    }
    if manifest.verification_counts != expected_verification:
        raise ManifestV2Error("Manifest effective verification counts disagree with ledger replay")
    expected_thresholds = {
        "eligible_total_required": 200,
        "effectively_verified_required": 60,
        "class_d_required": 40,
        "effectively_verified_class_d_required": 40,
        "eligible_total_actual": len(items),
        "effectively_verified_actual": effective_total,
        "class_d_actual": class_d,
        "effectively_verified_class_d_actual": effective_d,
        "test_effectively_verified_actual": effective_test,
        "test_total_actual": len(test_items),
    }
    if manifest.thresholds != expected_thresholds:
        raise ManifestV2Error("Manifest threshold counts disagree with ledger replay")
    test_size = len(test_items)
    target_size = section_split_target_size(items, test_fraction=header.test_fraction)
    total = len(items)
    actual_fraction = test_size / total if total else None
    if (
        manifest.split.seed != header.seed
        or manifest.split.target_fraction != header.test_fraction
        or manifest.split.target_size != target_size
        or manifest.split.actual_size != test_size
        or manifest.split.actual_fraction != actual_fraction
        or manifest.split.deviation != test_size - target_size
    ):
        raise ManifestV2Error("Manifest split metadata disagrees with final split files")
    if test_size < target_size:
        raise ManifestV2Error("Final split does not reach the documented section-safe target")
    if (
        len(items) < 200
        or effective_total < 60
        or class_d < 40
        or effective_d < 40
        or effective_test != len(test_items)
    ):
        raise ManifestV2Error("Finalized v2 artifact does not meet promotion thresholds")


def _verify_section_isolation(tuning: list[DatasetItemV2], test: list[DatasetItemV2]) -> None:
    """Reject evidence-section groups appearing in both final splits."""
    groups: dict[tuple[str, str, tuple[str, ...]], set[str]] = {}
    for split_name, items in (("tuning", tuning), ("test", test)):
        for item in items:
            for evidence in item.gold_evidence:
                groups.setdefault(
                    (evidence.source, evidence.url, tuple(evidence.heading_path)), set()
                ).add(split_name)
    if any(len(splits) > 1 for splits in groups.values()):
        raise ManifestV2Error("Final v2 dataset leaks a connected evidence section across splits")


def _verify_source_snapshots(dataset_dir: Path, manifest: ManifestV2) -> None:
    """Verify both copied source snapshots and their aggregate fingerprints."""
    for snapshot_name, snapshot in manifest.source_snapshots.items():
        actual: dict[str, str] = {}
        for relative, expected_hash in snapshot.files.items():
            path = _safe_relative_file(dataset_dir / snapshot.root, relative)
            actual[relative] = file_sha256(path)
            if actual[relative] != expected_hash:
                raise ManifestV2Error(f"Source snapshot hash mismatch: {relative}")
        if canonical_fingerprint(actual) != snapshot.fingerprint:
            raise ManifestV2Error(f"Source snapshot aggregate mismatch: {snapshot_name}")
        snapshot_root = dataset_dir / snapshot.root
        actual_names = {
            path.relative_to(snapshot_root).as_posix()
            for path in snapshot_root.rglob("*")
            if path.is_file() and not path.is_symlink()
        }
        if actual_names != set(snapshot.files):
            raise ManifestV2Error(f"Source snapshot inventory mismatch: {snapshot_name}")
    conversion = _strict_json_file(
        dataset_dir / "conversion_provenance.json", "conversion provenance"
    )
    if not isinstance(conversion, dict):
        raise ManifestV2Error("Conversion provenance must be an object")
    if (
        conversion.get("source_file_sha256")
        != manifest.source_snapshots["conversion_source_v1"].files
    ):
        raise ManifestV2Error("Conversion provenance and copied v1 source inventory disagree")
    if (
        conversion.get("source_directory")
        != manifest.source_snapshots["conversion_source_v1"].identity
    ):
        raise ManifestV2Error("Conversion provenance and source snapshot identity disagree")
    if file_sha256(dataset_dir / "conversion_provenance.json") != (
        manifest.conversion_provenance_sha256
    ):
        raise ManifestV2Error("Conversion provenance fingerprint mismatch")
    promotion_header = _strict_model_file(
        dataset_dir / manifest.source_snapshots["promotion_source_v2"].root / "header.json",
        DatasetHeaderV2,
    )
    if (
        promotion_header.dataset_version
        != manifest.source_snapshots["promotion_source_v2"].identity
        or promotion_header.answerability_policy_version != manifest.answerability_policy_version
    ):
        raise ManifestV2Error("Promotion-source snapshot identity disagrees with manifest")
    _verify_conversion_source_refs(
        replay(dataset_dir / "ledger"),
        dataset_dir / manifest.source_snapshots["conversion_source_v1"].root,
    )
    promotion_root = dataset_dir / manifest.source_snapshots["promotion_source_v2"].root
    shared_promotion_files = [
        "corpus-pins.yaml",
        "conversion_provenance.json",
        "review_decisions.jsonl",
        *[
            name
            for name in manifest.source_snapshots["promotion_source_v2"].files
            if name.startswith("ledger/")
        ],
    ]
    for relative in shared_promotion_files:
        snapshot_file = _safe_relative_file(promotion_root, relative)
        root_file = _safe_relative_file(dataset_dir, relative)
        if file_sha256(snapshot_file) != file_sha256(root_file):
            raise ManifestV2Error(
                f"Final payload differs from promotion-source snapshot: {relative}"
            )


def _verify_historical_provenance(dataset_dir: Path, manifest: ManifestV2) -> None:
    """Ensure historical decision bytes are preserved and not promoted to verification."""
    decision_file = dataset_dir / "review_decisions.jsonl"
    if file_sha256(decision_file) != manifest.historical_review_log_sha256:
        raise ManifestV2Error("Historical review decision log fingerprint mismatch")
    provenance = _strict_json_file(
        dataset_dir / "conversion_provenance.json", "conversion provenance"
    )
    if not isinstance(provenance, dict) or provenance.get("historical_decision_log_sha256") != (
        manifest.historical_review_log_sha256
    ):
        raise ManifestV2Error("Historical decisions disagree with conversion provenance")
    if any(
        event.event_type == "verification" and event.actor.startswith("historical:")
        for event in replay(dataset_dir / "ledger").events
    ):
        raise ManifestV2Error("Historical v1 decisions cannot create effective v2 verification")


def _verify_conversion_source_refs(state: LedgerState, source_dir: Path) -> None:
    """Resolve every converted-v1 source reference against exact copied source bytes."""
    source_header = _strict_model_file(source_dir / "header.json", DatasetHeader)
    if source_header.schema_version != "1.0":
        raise ManifestV2Error("Conversion provenance source is not schema v1")
    for split in ("tuning", "test"):
        source_path = source_dir / f"{split}.jsonl"
        if source_path.is_file() and source_header.files.get(source_path.name) != file_sha256(
            source_path
        ):
            raise ManifestV2Error(f"Source header hash mismatch for {source_path.name}")
    decision_path = source_dir / "review_decisions.jsonl"
    decision_bytes = decision_path.read_bytes() if decision_path.is_file() else b""
    decision_lines = decision_bytes.splitlines()
    decision_hash = hashlib.sha256(decision_bytes).hexdigest()
    parsed_by_file: dict[str, dict[str, tuple[DatasetItem, bytes]]] = {}
    all_source_ids: set[str] = set()
    for split in ("tuning", "test"):
        path = source_dir / f"{split}.jsonl"
        parsed_by_file[split + ".jsonl"] = {}
        if not path.is_file():
            continue
        for raw in path.read_bytes().splitlines():
            if not raw.strip():
                continue
            raw_item = _strict_json_loads(raw.decode("utf-8"), f"source {path.name}")
            item = DatasetItem.model_validate(raw_item)
            if item.id in parsed_by_file[path.name]:
                raise ManifestV2Error(f"Duplicate source item ID in {path.name}: {item.id}")
            if item.id in all_source_ids:
                raise ManifestV2Error(f"Source item appears in both splits: {item.id}")
            all_source_ids.add(item.id)
            parsed_by_file[path.name][item.id] = (item, raw)
    for item_id, entry in state.items.items():
        ref = entry.source_ref
        if not isinstance(ref, ConvertedV1SourceRef):
            raise ManifestV2Error(f"Missing converted-v1 provenance for item {item_id}")
        source_path = source_dir / ref.source_file_name
        if not source_path.is_file() or file_sha256(source_path) != ref.source_file_sha256:
            raise ManifestV2Error(f"Source file reference mismatch for item {item_id}")
        pair = parsed_by_file.get(ref.source_file_name, {}).get(ref.source_item_id)
        if pair is None:
            raise ManifestV2Error(f"Source record is missing for item {item_id}")
        source_item, raw_line = pair
        if (
            hashlib.sha256(raw_line).hexdigest() != ref.source_line_sha256
            or canonical_record_fingerprint(source_item) != ref.v1_record_fingerprint
            or ref.source_dataset_id != source_header.dataset_version
            or decision_hash != ref.decision_log_sha256
        ):
            raise ManifestV2Error(f"Source record provenance mismatch for item {item_id}")
        if ref.decision_record_sha256 is not None:
            if ref.decision_line is None or ref.decision_line > len(decision_lines):
                raise ManifestV2Error(f"Source decision reference is missing for item {item_id}")
            if hashlib.sha256(decision_lines[ref.decision_line - 1]).hexdigest() != (
                ref.decision_record_sha256
            ):
                raise ManifestV2Error(f"Source decision line mismatch for item {item_id}")
            decision = _strict_json_loads(
                decision_lines[ref.decision_line - 1].decode("utf-8"),
                f"source decision line {ref.decision_line}",
            )
            if not isinstance(decision, dict) or decision.get("id") != ref.source_item_id:
                raise ManifestV2Error(f"Source decision item ID mismatch for item {item_id}")


def _validate_corpus_against_header(corpus: PinnedCorpus, header: DatasetHeaderV2) -> None:
    """Require loaded local corpus pins to equal the v2 header pins."""
    expected = {name: pin.model_dump(mode="json") for name, pin in sorted(header.corpora.items())}
    actual = {name: pin.model_dump(mode="json") for name, pin in sorted(corpus.pins.items())}
    if expected != actual or corpus.corpus_version != header.corpus_version:
        raise ManifestV2Error(
            "Loaded corpus pins or corpus version do not match the dataset header"
        )


def _validate_evidence(items: list[DatasetItemV2], corpus: PinnedCorpus) -> None:
    """Resolve each supplied evidence reference inside the indexed pinned corpus.

    Empty evidence lists are allowed by the v2 review contract, including class-D
    evidence-based abstention, which does not require an answer-supporting quote.
    """
    for item in items:
        for evidence in item.gold_evidence:
            text = corpus.documents.get((evidence.source, evidence.url))
            if text is None:
                raise ManifestV2Error(
                    f"Evidence path is outside the indexed pinned corpus for item {item.id}"
                )
            if not evidence.quote or evidence.quote not in text:
                raise ManifestV2Error(f"Evidence quote does not resolve for item {item.id}")


def _exposure_metadata(
    split_items: dict[str, list[DatasetItemV2]],
    state: LedgerState,
    *,
    pilot_exposed_ids: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Return auditable exposure partitions without treating missing records as unexposed.

    ``pilot_exposed_ids`` is an owner-supplied record, not an item classification or a
    verification input. ``None`` means that no authoritative pilot registry was supplied.
    """
    test_items = split_items["test"]
    initial_snapshots: dict[str, DatasetItemV2] = {}
    for event in state.events:
        if event.event_type == "annotation_revision" and event.item_id not in initial_snapshots:
            initial_snapshots[event.item_id] = DatasetItemV2.model_validate(
                event.payload["snapshot"]
            )
    direct_source = {
        item_id
        for item_id, entry in state.items.items()
        if getattr(entry.source_ref, "source_file_name", None) == "test.jsonl"
    }
    if pilot_exposed_ids is not None and not pilot_exposed_ids.issubset(state.items):
        raise ManifestV2Error("Pilot exposure record references unknown candidates")
    all_direct_source = direct_source | (pilot_exposed_ids or frozenset())
    exposed_sections = {
        (evidence.source, evidence.url, tuple(evidence.heading_path))
        for item_id in all_direct_source
        for evidence in initial_snapshots[item_id].gold_evidence
    }
    direct_test = {item.id for item in test_items} & all_direct_source
    overlap_test = {
        item.id
        for item in test_items
        if any(
            (evidence.source, evidence.url, tuple(evidence.heading_path)) in exposed_sections
            for evidence in item.gold_evidence
        )
    } - direct_test
    # No authoritative pilot-item list is currently stored in the source directory.
    known_unexposed: set[str] = set()
    unknown = {item.id for item in test_items} - direct_test - overlap_test - known_unexposed
    unique_exposed = direct_test | overlap_test
    return {
        "test_split_provenance": "exposed_validation",
        "historical_test_split_event": {
            "event_type": "historical_test_split",
            "record_available": True,
            "source": "initial ledger source_ref and preserved v1 split records",
            "item_ids": sorted(direct_source),
        },
        "pilot_event": {
            "event_type": "manual_pilot",
            "record_available": pilot_exposed_ids is not None,
            "source": (
                "owner-supplied diagnostic pilot cohort"
                if pilot_exposed_ids is not None
                else "pilot exposure item list is not stored in the dataset"
            ),
            "item_ids": None if pilot_exposed_ids is None else sorted(pilot_exposed_ids),
        },
        "non_exposure_event": {
            "event_type": "non_exposure_attestation",
            "record_available": False,
            "source": "no complete non-exposure registry is stored in the dataset",
            "item_ids": None,
        },
        "direct_ids": sorted(direct_test),
        "section_overlap_risk_ids": sorted(overlap_test),
        "known_unexposed_ids": sorted(known_unexposed),
        "unknown_ids": sorted(unknown),
        "direct_count": len(direct_test),
        "section_overlap_count": len(overlap_test),
        "known_unexposed_count": len(known_unexposed),
        "unknown_count": len(unknown),
        "unique_exposed_count": len(unique_exposed),
        "planned_test_total": len(test_items),
    }


def _verify_exposure(manifest: ManifestV2, test_ids: set[str], state: LedgerState) -> None:
    """Validate exposure partitions and derived counts in the manifest."""
    exposure = manifest.exposure
    direct = set(exposure.direct_ids)
    overlap = set(exposure.section_overlap_risk_ids)
    known_unexposed = set(exposure.known_unexposed_ids)
    unknown = set(exposure.unknown_ids)
    if direct & overlap or direct & known_unexposed or direct & unknown:
        raise ManifestV2Error("Exposure groups are not disjoint")
    if overlap & known_unexposed or overlap & unknown or known_unexposed & unknown:
        raise ManifestV2Error("Exposure groups are not disjoint")
    if direct | overlap | known_unexposed | unknown != test_ids:
        raise ManifestV2Error("Exposure records do not account for the test split")
    directly_exposed = {
        item_id
        for item_id, entry in state.items.items()
        if getattr(entry.source_ref, "source_file_name", None) == "test.jsonl"
    }
    pilot_record = manifest.exposure.pilot_event
    pilot_ids = set(pilot_record.item_ids or []) if pilot_record.record_available else set()
    if not pilot_ids.issubset(state.items):
        raise ManifestV2Error("Pilot exposure event references unknown candidates")
    directly_exposed |= pilot_ids
    if manifest.exposure.historical_test_split_event.item_ids != sorted(
        {
            item_id
            for item_id, entry in state.items.items()
            if getattr(entry.source_ref, "source_file_name", None) == "test.jsonl"
        }
    ):
        raise ManifestV2Error("Historical test exposure IDs do not match source references")
    if manifest.exposure.historical_test_split_event.record_available is not True:
        raise ManifestV2Error("Historical test split exposure record is required")
    if pilot_record.record_available and pilot_record.item_ids is None:
        raise ManifestV2Error("Recorded pilot exposure event must list item IDs")
    if (
        manifest.exposure.non_exposure_event.record_available
        and manifest.exposure.non_exposure_event.item_ids is None
    ):
        raise ManifestV2Error("Recorded non-exposure event must list item IDs")
    initial_snapshots: dict[str, DatasetItemV2] = {}
    for event in state.events:
        if event.event_type == "annotation_revision" and event.item_id not in initial_snapshots:
            initial_snapshots[event.item_id] = DatasetItemV2.model_validate(
                event.payload["snapshot"]
            )
    exposed_sections = {
        (evidence.source, evidence.url, tuple(evidence.heading_path))
        for item_id in directly_exposed
        for evidence in initial_snapshots[item_id].gold_evidence
    }
    expected_direct = test_ids & directly_exposed
    expected_overlap = {
        item_id
        for item_id in test_ids
        if any(
            (evidence.source, evidence.url, tuple(evidence.heading_path)) in exposed_sections
            for evidence in state.items[item_id].snapshot.gold_evidence
        )
    } - expected_direct
    known_unexposed_ids = set(
        manifest.exposure.non_exposure_event.item_ids or []
        if manifest.exposure.non_exposure_event.record_available
        else []
    )
    if not known_unexposed_ids.issubset(test_ids):
        raise ManifestV2Error("Known-unexposed record references IDs outside the test split")
    expected_unknown = test_ids - expected_direct - expected_overlap - known_unexposed_ids
    if (
        direct != expected_direct
        or overlap != expected_overlap
        or known_unexposed != known_unexposed_ids
        or unknown != expected_unknown
    ):
        raise ManifestV2Error("Exposure groups do not match explicit source and overlap evidence")
    expected = {
        "direct_count": len(direct),
        "section_overlap_count": len(overlap),
        "known_unexposed_count": len(known_unexposed),
        "unknown_count": len(unknown),
        "unique_exposed_count": len(direct | overlap),
        "planned_test_total": len(test_ids),
    }
    if any(getattr(exposure, key) != value for key, value in expected.items()):
        raise ManifestV2Error("Exposure counts do not match exposure ID sets")
    if direct | overlap | known_unexposed | unknown != test_ids:
        raise ManifestV2Error("Exposure records do not account for the test split")


def _inventory(root: Path, *, ignore_manifest: bool = False) -> dict[str, tuple[int, str]]:
    """Return a safe exact relative-path, size, and hash inventory."""
    try:
        unsafe_root = _is_reparse_point(root) or not root.is_dir()
    except OSError as error:
        raise ManifestV2Error(f"Artifact directory is missing or unsafe: {root}") from error
    if unsafe_root:
        raise ManifestV2Error(f"Artifact directory is missing or unsafe: {root}")
    result: dict[str, tuple[int, str]] = {}

    def visit(directory: Path) -> None:
        with os.scandir(directory) as entries:
            ordered = sorted(entries, key=lambda entry: entry.name)
        for entry in ordered:
            path = Path(entry.path)
            metadata = path.lstat()
            if _is_reparse_metadata(metadata):
                raise ManifestV2Error(f"Symlink is forbidden in finalized artifact: {path}")
            if stat.S_ISDIR(metadata.st_mode):
                visit(path)
                continue
            if not stat.S_ISREG(metadata.st_mode) or not path.is_file():
                raise ManifestV2Error(f"Non-regular artifact is forbidden: {path}")
            relative = path.relative_to(root).as_posix()
            _validate_relative_name(relative)
            if ignore_manifest and relative == "manifest.json":
                continue
            result[relative] = (metadata.st_size, file_sha256(path))

    visit(root)
    return result


def _is_reparse_metadata(metadata: os.stat_result) -> bool:
    """Return whether stat metadata describes a symlink, junction, or reparse point."""
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return stat.S_ISLNK(metadata.st_mode) or bool(
        getattr(metadata, "st_file_attributes", 0) & reparse_flag
    )


def _is_reparse_point(path: Path) -> bool:
    """Return whether a path is a symlink, junction, or another reparse point."""
    return _is_reparse_metadata(path.lstat())


def _copy_inventory(
    source: Path,
    destination: Path,
    inventory: dict[str, tuple[int, str]],
) -> None:
    """Copy an already hashed inventory without copying links or unlisted files."""
    destination.mkdir(parents=True, exist_ok=True)
    for relative, (_, expected_hash) in inventory.items():
        source_path = _safe_relative_file(source, relative)
        target = destination / PurePosixPath(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target)
        if file_sha256(target) != expected_hash:
            raise ManifestV2Error(f"Source file changed while being copied: {relative}")


def _validate_hash_map(value: dict[str, str], label: str) -> None:
    """Validate safe relative file names and lowercase SHA-256 values."""
    for name, digest in value.items():
        _validate_relative_name(name)
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"{label} has an invalid SHA-256 for {name!r}")


def _validate_relative_name(name: str) -> None:
    """Reject absolute, traversing, empty, and platform-ambiguous artifact names."""
    path = PurePosixPath(name)
    if (
        not name
        or path.is_absolute()
        or "\\" in name
        or ":" in name
        or any(part in {"", ".", ".."} for part in name.split("/"))
        or len(path.parts) == 0
    ):
        raise ManifestV2Error(f"Unsafe artifact path: {name!r}")


def _safe_relative_file(root: Path, relative: str) -> Path:
    """Resolve a manifest path while refusing links and traversal."""
    _validate_relative_name(relative)
    candidate = root.joinpath(*PurePosixPath(relative).parts)
    try:
        candidate.resolve(strict=True).relative_to(root.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise ManifestV2Error(f"Artifact path escapes or is missing: {relative}") from error
    if candidate.is_symlink() or not candidate.is_file():
        raise ManifestV2Error(f"Artifact is not a regular file: {relative}")
    return candidate


def _strict_json_loads(value: str, label: str) -> Any:
    """Load JSON while rejecting duplicate object keys at every nesting level."""

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, item in pairs:
            if key in output:
                raise ManifestV2Error(f"Duplicate JSON key {key!r} in {label}")
            output[key] = item
        return output

    try:
        return json.loads(value, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ManifestV2Error(f"Malformed JSON in {label}") from error


def _strict_json_file(path: Path, label: str) -> Any:
    """Read strict UTF-8 JSON from one regular file."""
    try:
        if path.is_symlink() or not path.is_file():
            raise ManifestV2Error(f"Missing or unsafe {label}: {path.name}")
        return _strict_json_loads(path.read_text(encoding="utf-8"), label)
    except OSError as error:
        raise ManifestV2Error(f"Cannot read {label}: {path.name}") from error


ModelT = TypeVar("ModelT", bound=BaseModel)


def _strict_model_file(path: Path, model: type[ModelT]) -> ModelT:
    """Validate one strict JSON object against a Pydantic model."""
    return model.model_validate(_strict_json_file(path, path.name))


def _read_v2_jsonl(path: Path) -> list[DatasetItemV2]:
    """Read v2 JSONL with duplicate-key rejection and per-record shape validation."""
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ManifestV2Error(f"Cannot read v2 split file: {path.name}") from error
    return _parse_v2_jsonl_bytes(data, path.name)


def _parse_v2_jsonl_bytes(data: bytes, filename: str) -> list[DatasetItemV2]:
    """Parse v2 items from one captured and hash-checked JSONL byte sequence."""
    try:
        lines = data.decode("utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise ManifestV2Error(f"Invalid UTF-8 in {filename}") from error
    result: list[DatasetItemV2] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ManifestV2Error(f"Blank JSONL record in {filename}:{line_number}")
        raw = _strict_json_loads(line, f"{filename}:{line_number}")
        try:
            result.append(DatasetItemV2.model_validate(raw))
        except ValidationError as error:
            raise ManifestV2Error(
                f"Invalid v2 item at {filename}:{line_number}: {error}"
            ) from error
    return result


def _write_jsonl(path: Path, items: list[DatasetItemV2]) -> None:
    """Write deterministic schema-v2 JSONL bytes in sorted item order."""
    path.write_text("".join(item.model_dump_json() + "\n" for item in items), encoding="utf-8")


def _utc_datetime(value: str) -> datetime:
    """Parse the ledger's explicit UTC timestamp into the record field type."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed
