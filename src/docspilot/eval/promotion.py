"""Promote human-reviewed provisional datasets into sealed final datasets."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from docspilot.eval.dataset import (
    DatasetHeader,
    DatasetHeaderV2,
    DatasetItem,
    DatasetItemV2,
    calculate_seal_hash,
    canonical_json_bytes,
    count_items,
    file_sha256,
    is_v2_final_eligible,
    load_dataset_header,
    load_jsonl,
    section_split_target_size,
    split_by_section,
    verify_finalized_manifest,
    write_jsonl,
)
from docspilot.eval.ledger import ItemLedgerState
from docspilot.eval.review import _PROVISIONAL_NOTICE, _dataset_is_sealed
from docspilot.eval.review_v2 import _converted_state

MINIMUM_TOTAL = 200
MINIMUM_VERIFIED_TOTAL = 60
MINIMUM_VERIFIED_UNANSWERABLE = 40
MINIMUM_V2_CLASS_D = 40
MINIMUM_V2_VERIFIED_CLASS_D = 40
DEFAULT_EXCLUSION_REASONS = {
    "9c3c8721ccc37b35b4dc": (
        "Previously reviewed reference-answer claims are not supported by the saved evidence; "
        "the source record and decision history remain unchanged."
    )
}
_SOURCE_FILES = frozenset(
    {
        "corpus-pins.yaml",
        "filter_report.json",
        "header.json",
        "manifest.json",
        "raw_candidates.jsonl",
        "review_decisions.jsonl",
        "test.jsonl",
        "tuning.jsonl",
        "unanswerable_triage.jsonl",
    }
)


@dataclass(frozen=True)
class PromotionPlan:
    """Validated, deterministic plan for a reviewed dataset promotion."""

    source_dir: Path
    output_dir: Path
    dataset_version: str
    seed: int
    source_hashes: dict[str, str]
    source_fingerprint: str
    source_decision_hash: str
    source_decision_count: int
    source_reviewers: tuple[str, ...]
    source_items: tuple[DatasetItem, ...]
    tuning_items: tuple[DatasetItem, ...]
    test_items: tuple[DatasetItem, ...]
    triage_records: tuple[dict[str, Any], ...]
    decision_bytes: bytes
    filter_report_bytes: bytes
    pins_bytes: bytes
    exclusions: tuple[dict[str, str], ...]
    counts_before: dict[str, Any]
    counts_after: dict[str, Any]
    threshold_failures: tuple[str, ...]

    @property
    def eligible(self) -> bool:
        """Whether the planned output meets every promotion gate."""
        return not self.threshold_failures

    @property
    def split_counts(self) -> dict[str, int | float]:
        """Return deterministic split sizes and the realized test fraction."""
        total = len(self.tuning_items) + len(self.test_items)
        return {
            "tuning": len(self.tuning_items),
            "test": len(self.test_items),
            "test_fraction": len(self.test_items) / total if total else 0.0,
        }

    def summary(self) -> dict[str, Any]:
        """Return metadata safe for concise CLI display; no item text is included."""
        return {
            "source_directory": self.source_dir.name,
            "output_directory": str(self.output_dir),
            "dataset_version": self.dataset_version,
            "seed": self.seed,
            "eligible": self.eligible,
            "threshold_failures": list(self.threshold_failures),
            "counts_before_exclusions": self.counts_before,
            "counts_after_exclusions": self.counts_after,
            "split": self.split_counts,
            "exclusions": list(self.exclusions),
            "source_decision_count": self.source_decision_count,
            "source_reviewers": list(self.source_reviewers),
        }


@dataclass(frozen=True)
class V2PromotionPlan:
    """Read-only schema-v2 eligibility and section-split plan."""

    source_dir: Path
    output_dir: Path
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
    counts_before: dict[str, Any]
    counts_after: dict[str, Any]
    split_report: dict[str, Any]
    exposure_report: dict[str, Any]
    threshold_failures: tuple[str, ...]

    @property
    def schema_version(self) -> str:
        """Return the input record schema represented by this plan."""
        return "2.0"

    @property
    def eligible(self) -> bool:
        """Whether all numeric and reachable-target planning gates pass."""
        return not self.threshold_failures

    @property
    def split_counts(self) -> dict[str, int | float | None]:
        """Return deterministic planned split sizes and the realized test fraction."""
        total = len(self.tuning_items) + len(self.test_items)
        return {
            "tuning": len(self.tuning_items),
            "test": len(self.test_items),
            "test_fraction": len(self.test_items) / total if total else None,
        }

    def summary(self) -> dict[str, Any]:
        """Return item-text-free details for a schema-v2 dry run."""
        return {
            "source_directory": self.source_dir.name,
            "output_directory": str(self.output_dir),
            "dataset_version": self.dataset_version,
            "seed": self.seed,
            "schema_version": "2.0",
            "eligible": self.eligible,
            "threshold_failures": list(self.threshold_failures),
            "counts_before_exclusions": self.counts_before,
            "counts_after_exclusions": self.counts_after,
            "split": self.split_counts,
            "split_target_and_adequacy": self.split_report,
            "test_exposure": self.exposure_report,
            "test_split_provenance": self.exposure_report["test_split_provenance"],
            "exclusions": list(self.exclusions),
            "source_fingerprint": self.source_fingerprint,
            "ledger_head_hash": self.ledger_head_hash,
            "ledger_event_count": self.ledger_event_count,
            "answerability_policy_version": self.answerability_policy_version,
            "publication": "disabled until manifest-v2 and strict finalized loading are ready",
        }


def plan_promotion(
    *,
    source_dir: Path,
    output_dir: Path,
    dataset_version: str,
    seed: int = 42,
    exclude_ids: tuple[str, ...] = (),
) -> PromotionPlan | V2PromotionPlan:
    """Validate a provisional dataset and compute a split without writing files."""
    source = source_dir.resolve()
    destination = output_dir.resolve()
    _validate_dataset_version(dataset_version)
    if destination.name != dataset_version:
        raise ValueError("Output directory name must match --dataset-version")
    if destination.exists():
        raise FileExistsError(f"Promotion output already exists: {destination}")
    if source == destination or _is_relative_to(destination, source):
        raise ValueError("Promotion output must be a new directory outside the source dataset")
    if (source / "header.json").is_file():
        header = load_dataset_header(source / "header.json")
        if isinstance(header, DatasetHeaderV2):
            return _plan_v2_promotion(
                source=source,
                destination=destination,
                dataset_version=dataset_version,
                seed=seed,
                exclude_ids=exclude_ids,
                header=header,
            )
    if _dataset_is_sealed(source):
        raise ValueError("Promotion source is final, sealed, or not a valid provisional dataset")

    source_manifest = _read_json_object(source / "manifest.json", "source manifest")
    header = DatasetHeader.model_validate_json((source / "header.json").read_text(encoding="utf-8"))
    expected_files = source_manifest.get("files")
    if not isinstance(expected_files, dict):
        raise ValueError("Provisional manifest has no valid files mapping")
    source_hashes: dict[str, str] = {}
    actual_source_names = {path.name for path in source.iterdir() if path.is_file()}
    unexpected_source_names = actual_source_names - _SOURCE_FILES
    if unexpected_source_names:
        raise ValueError(
            "Provisional source contains unrecognized files: "
            + ", ".join(sorted(unexpected_source_names))
        )
    for name, expected_hash in sorted(expected_files.items()):
        path = _safe_source_file(source, name)
        if not isinstance(expected_hash, str) or file_sha256(path) != expected_hash:
            raise ValueError(f"Provisional source hash mismatch: {name}")
        source_hashes[name] = expected_hash
    for filename in ("tuning.jsonl", "test.jsonl"):
        expected_hash = header.files.get(filename)
        if expected_hash is None or source_hashes.get(filename) != expected_hash:
            raise ValueError(f"Provisional header hash mismatch: {filename}")
    if source_manifest.get("notice") != _PROVISIONAL_NOTICE:
        raise ValueError("Promotion requires the explicit provisional manifest marker")
    if (
        source_manifest.get("input_file") != "raw_candidates.jsonl"
        or source_manifest.get("input_sha256") != source_hashes.get("raw_candidates.jsonl")
        or source_manifest.get("corpus_version") != header.corpus_version
    ):
        raise ValueError("Provisional manifest input or corpus provenance is inconsistent")
    source_hashes["review_decisions.jsonl"] = (
        file_sha256(source / "review_decisions.jsonl")
        if (source / "review_decisions.jsonl").is_file()
        else hashlib.sha256(b"").hexdigest()
    )
    source_hashes["manifest.json"] = file_sha256(source / "manifest.json")
    for name in sorted(actual_source_names - set(source_hashes)):
        source_hashes[name] = file_sha256(source / name)
    source_fingerprint = hashlib.sha256(canonical_json_bytes(source_hashes)).hexdigest()

    tuning = load_jsonl(source / "tuning.jsonl")
    existing_test = load_jsonl(source / "test.jsonl", final=True)
    if existing_test:
        raise ValueError("Provisional source must not already contain test items")
    if any(item.split != "tuning" for item in tuning):
        raise ValueError("Every provisional source item must be in tuning")
    items_by_id: dict[str, DatasetItem] = {}
    for item in tuning:
        if item.id in items_by_id:
            raise ValueError(f"Duplicate item ID in provisional dataset: {item.id}")
        if item.corpus_version != header.corpus_version:
            raise ValueError(f"Provisional item corpus version mismatch: {item.id}")
        items_by_id[item.id] = item

    raw_path = source / "raw_candidates.jsonl"
    if not raw_path.is_file():
        raise ValueError("Provisional source is missing raw_candidates.jsonl for audit validation")
    raw_items = load_jsonl(raw_path)
    raw_ids = [item.id for item in raw_items]
    if len(raw_ids) != len(set(raw_ids)):
        raise ValueError("Provisional raw candidate file contains duplicate item IDs")
    unknown_item_ids = set(items_by_id) - set(raw_ids)
    if unknown_item_ids:
        raise ValueError(
            "Reviewed provisional items are absent from raw candidate provenance: "
            + ", ".join(sorted(unknown_item_ids))
        )
    decisions, decision_bytes = _read_review_decisions(source, set(raw_ids), items_by_id)
    _validate_item_decisions(tuning, decisions)

    requested_ids = set(DEFAULT_EXCLUSION_REASONS) | set(exclude_ids)
    unknown_ids = requested_ids - set(raw_ids)
    if unknown_ids:
        raise ValueError(f"Unknown exclusion item IDs: {', '.join(sorted(unknown_ids))}")
    exclusions = tuple(
        {
            "id": item_id,
            "reason": DEFAULT_EXCLUSION_REASONS.get(
                item_id, "Explicitly excluded by the operator with --exclude-id."
            ),
        }
        for item_id in sorted(requested_ids)
    )
    counts_before = _promotion_counts(tuning)
    eligible_items = [item for item in tuning if item.id not in requested_ids]
    counts_after = _promotion_counts(eligible_items)
    split_items = split_by_section(
        eligible_items,
        seed=seed,
        test_fraction=0.3,
        test_group_eligible=lambda group: all(item.verified for item in group),
    )
    tuning_items = tuple(item for item in split_items if item.split == "tuning")
    test_items = tuple(item for item in split_items if item.split == "test")
    if not tuning_items:
        raise ValueError("Promotion split produced an empty tuning split")
    failures = _threshold_failures(eligible_items)
    if not test_items:
        failures.append("section-safe split produced an empty test split")

    triage_records = _selected_triage_records(source, {item.id for item in eligible_items})
    filter_report_bytes = _read_bytes(source / "filter_report.json", "filter report")
    pins_bytes = _read_bytes(source / "corpus-pins.yaml", "corpus pins")
    decision_hash = hashlib.sha256(decision_bytes).hexdigest()
    reviewers = tuple(sorted({str(record["reviewer"]) for record in decisions}))
    return PromotionPlan(
        source_dir=source,
        output_dir=destination,
        dataset_version=dataset_version,
        seed=seed,
        source_hashes=source_hashes,
        source_fingerprint=source_fingerprint,
        source_decision_hash=decision_hash,
        source_decision_count=len(decisions),
        source_reviewers=reviewers,
        source_items=tuple(tuning),
        tuning_items=tuning_items,
        test_items=test_items,
        triage_records=triage_records,
        decision_bytes=decision_bytes,
        filter_report_bytes=filter_report_bytes,
        pins_bytes=pins_bytes,
        exclusions=exclusions,
        counts_before=counts_before,
        counts_after=counts_after,
        threshold_failures=tuple(failures),
    )


def _plan_v2_promotion(
    *,
    source: Path,
    destination: Path,
    dataset_version: str,
    seed: int,
    exclude_ids: tuple[str, ...],
    header: DatasetHeaderV2,
) -> V2PromotionPlan:
    """Plan v2 promotion solely from validated converted artifacts and ledger replay."""
    source_hashes = _hash_source_tree(source)
    _, source_items, state = _converted_state(source)
    if _hash_source_tree(source) != source_hashes:
        raise ValueError("V2 promotion source changed during planning; retry from a stable copy")
    for item in source_items:
        source_name = state.items[item.id].source_ref.source_file_name
        if source_name not in {"tuning.jsonl", "test.jsonl"} or (source_name == "test.jsonl") != (
            item.split == "test"
        ):
            raise ValueError(f"Converted exposure provenance is inconsistent for item {item.id}")
    if state.temporary_artifacts:
        raise ValueError(
            "V2 promotion planning refuses interrupted ledger publication artifacts: "
            + ", ".join(path.name for path in state.temporary_artifacts)
        )
    if any(
        (entry.status == "verified") != entry.effective_verified for entry in state.items.values()
    ):
        raise ValueError("Ledger replay returned inconsistent effective verification state")

    explicit_exclusions = set(exclude_ids)
    unknown_ids = explicit_exclusions - set(state.items)
    if unknown_ids:
        raise ValueError(f"Unknown exclusion item IDs: {', '.join(sorted(unknown_ids))}")
    present_mandatory_exclusions = set(DEFAULT_EXCLUSION_REASONS) & set(state.items)
    requested_ids = present_mandatory_exclusions | explicit_exclusions
    exclusions = tuple(
        {
            "id": item_id,
            "reason": DEFAULT_EXCLUSION_REASONS.get(
                item_id,
                "Explicitly excluded by the operator with --exclude-id."
                if item_id in explicit_exclusions
                else "Mandatory candidate is absent from the source and contributes no count.",
            ),
        }
        for item_id in sorted(set(DEFAULT_EXCLUSION_REASONS) | explicit_exclusions)
    )

    eligible_states = [
        entry
        for item_id, entry in state.items.items()
        if item_id not in requested_ids
        and entry.status in {"resolved", "verified"}
        and is_v2_final_eligible(entry.snapshot)
    ]
    all_eligible_states = [
        entry
        for entry in state.items.values()
        if entry.status in {"resolved", "verified"} and is_v2_final_eligible(entry.snapshot)
    ]
    counts_before = _v2_promotion_counts(all_eligible_states)
    counts_after = _v2_promotion_counts(eligible_states)
    eligible_items = [entry.snapshot for entry in eligible_states]
    split_items = split_by_section(
        eligible_items,
        seed=seed,
        test_fraction=header.test_fraction,
        test_group_eligible=lambda group: all(
            state.items[item.id].effective_verified for item in group
        ),
    )
    tuning_items = tuple(item for item in split_items if item.split == "tuning")
    test_items = tuple(item for item in split_items if item.split == "test")
    failures = _v2_threshold_failures(eligible_states)
    target_size = (
        section_split_target_size(eligible_items, test_fraction=header.test_fraction)
        if eligible_items
        else None
    )
    test_size = len(test_items)
    if not tuning_items:
        failures.append("section-safe split produced an empty tuning split")
    if not test_items:
        failures.append("section-safe split produced an empty test split")
    if target_size is not None and test_size < target_size:
        failures.append(
            "verified-only section groups cannot reach the split target: "
            f"planned {test_size} test items, target is {target_size}"
        )

    original_items = {item.id: item for item in source_items}
    exposed_ids = {item.id for item in source_items if item.split == "test"}
    exposed_sections = {
        (evidence.source, evidence.url, tuple(evidence.heading_path))
        for item_id in exposed_ids
        for evidence in original_items[item_id].gold_evidence
    }
    direct_test_ids = {item.id for item in test_items} & exposed_ids
    section_overlap_test_ids = {
        item.id
        for item in test_items
        if any(
            (evidence.source, evidence.url, tuple(evidence.heading_path)) in exposed_sections
            for evidence in item.gold_evidence
        )
    }
    section_overlap_risk_ids = section_overlap_test_ids - exposed_ids
    unknown_exposure_ids = {item.id for item in test_items} - exposed_ids
    exposure_report = {
        "test_split_provenance": "exposed_validation",
        "planned_test_total": len(test_items),
        "directly_exposed_test_items": len(direct_test_ids),
        "section_overlap_test_items": len(section_overlap_test_ids),
        "section_overlap_risk_items_not_directly_exposed": len(section_overlap_risk_ids),
        "unknown_exposure_status_items": len(unknown_exposure_ids),
        "direct_or_section_overlap_risk_items": len(direct_test_ids | section_overlap_risk_ids),
    }
    split_adequacy = (
        "not_assessable_empty_pool"
        if not eligible_items
        else (
            "target_unreachable"
            if target_size is not None and test_size < target_size
            else "target_reached_tolerance_unspecified"
        )
    )
    split_report = {
        "target_fraction": header.test_fraction,
        "target_size": target_size,
        "actual_size": test_size,
        "actual_fraction": (test_size / len(eligible_items) if eligible_items else None),
        "deviation": None if target_size is None else test_size - target_size,
        "planned_size": test_size,
        "size_deviation": None if target_size is None else test_size - target_size,
        "achieved_fraction": (test_size / len(eligible_items) if eligible_items else None),
        "fraction_deviation": (
            (test_size / len(eligible_items) - header.test_fraction) if eligible_items else None
        ),
        "permitted_tolerance": None,
        "minimum_test_size": None,
        "adequacy_status": split_adequacy,
        "adequacy": split_adequacy,
        "planned_class_d": sum(item.answerability_class == "D" for item in test_items),
        "planned_effectively_verified_class_d": sum(
            item.answerability_class == "D" and state.items[item.id].effective_verified
            for item in test_items
        ),
    }
    source_fingerprint = hashlib.sha256(canonical_json_bytes(source_hashes)).hexdigest()
    return V2PromotionPlan(
        source_dir=source,
        output_dir=destination,
        dataset_version=dataset_version,
        seed=seed,
        source_hashes=source_hashes,
        source_fingerprint=source_fingerprint,
        ledger_head_hash=state.head_hash,
        ledger_event_count=len(state.events),
        answerability_policy_version=header.answerability_policy_version,
        tuning_items=tuning_items,
        test_items=test_items,
        exclusions=exclusions,
        counts_before=counts_before,
        counts_after=counts_after,
        split_report=split_report,
        exposure_report=exposure_report,
        threshold_failures=tuple(failures),
    )


def promote_dataset(
    *,
    source_dir: Path,
    output_dir: Path,
    dataset_version: str,
    seed: int = 42,
    exclude_ids: tuple[str, ...] = (),
    apply: bool = False,
) -> PromotionPlan | V2PromotionPlan:
    """Plan by default; atomically publish only when the explicit apply flag is set."""
    plan = plan_promotion(
        source_dir=source_dir,
        output_dir=output_dir,
        dataset_version=dataset_version,
        seed=seed,
        exclude_ids=exclude_ids,
    )
    if not apply:
        return plan
    if isinstance(plan, V2PromotionPlan):
        raise ValueError(
            "Schema-v2 publication is disabled until manifest-v2 and strict finalized loading "
            "are implemented and validated"
        )
    if not plan.eligible:
        raise ValueError("Promotion thresholds failed: " + "; ".join(plan.threshold_failures))
    _publish_plan(plan)
    return plan


def _publish_plan(plan: PromotionPlan) -> None:
    """Write and validate a sibling staging tree, then atomically rename it into place."""
    output_dir = plan.output_dir
    if output_dir.exists():
        raise FileExistsError(f"Promotion output already exists: {output_dir}")
    parent = output_dir.parent
    parent_existed = parent.exists()
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=parent))
    try:
        _ensure_source_unchanged(plan)
        write_jsonl(staging / "tuning.jsonl", plan.tuning_items)
        write_jsonl(staging / "test.jsonl", plan.test_items)
        (staging / "review_decisions.jsonl").write_bytes(plan.decision_bytes)
        (staging / "corpus-pins.yaml").write_bytes(plan.pins_bytes)
        (staging / "filter_report.json").write_bytes(plan.filter_report_bytes)
        (staging / "unanswerable_triage.jsonl").write_text(
            "".join(
                json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                for record in plan.triage_records
            ),
            encoding="utf-8",
        )
        all_items = [*plan.tuning_items, *plan.test_items]
        counts = count_items(all_items)
        (staging / "counts.json").write_text(
            json.dumps(counts, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        source_header = DatasetHeader.model_validate_json(
            (plan.source_dir / "header.json").read_text(encoding="utf-8")
        )
        header = DatasetHeader(
            schema_version="1.0",
            dataset_version=plan.dataset_version,
            corpus_version=source_header.corpus_version,
            seed=plan.seed,
            test_fraction=0.3,
            corpora=source_header.corpora,
            files={
                "tuning.jsonl": file_sha256(staging / "tuning.jsonl"),
                "test.jsonl": file_sha256(staging / "test.jsonl"),
            },
        )
        (staging / "header.json").write_text(
            header.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        files = {
            path.name: file_sha256(path) for path in sorted(staging.iterdir()) if path.is_file()
        }
        verified_unanswerable = sum(item.verified and not item.answerable for item in all_items)
        verified_answerable = sum(item.verified and item.answerable for item in all_items)
        split = {
            "seed": plan.seed,
            "target_test_fraction": 0.3,
            "tuning_count": len(plan.tuning_items),
            "test_count": len(plan.test_items),
            "actual_test_fraction": plan.split_counts["test_fraction"],
        }
        manifest: dict[str, Any] = {
            "manifest_version": "1.0",
            "manifest_type": "finalized",
            "status": "sealed",
            "sealed": True,
            "finalized": True,
            "dataset_version": plan.dataset_version,
            "source_directory": plan.source_dir.name,
            "source_fingerprint": plan.source_fingerprint,
            "source_files": plan.source_hashes,
            "source_review_decision_fingerprint": plan.source_decision_hash,
            "source_review_decision_count": plan.source_decision_count,
            "source_reviewers": list(plan.source_reviewers),
            "review": _review_metadata(plan.decision_bytes),
            "counts": counts,
            "verification_counts": {
                "verified": counts["verified"],
                "unverified": counts["unverified"],
                "verified_answerable": verified_answerable,
                "verified_unanswerable": verified_unanswerable,
            },
            "exclusions": list(plan.exclusions),
            "split": split,
            "files": files,
        }
        manifest["seal_hash"] = calculate_seal_hash(manifest)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        verify_finalized_manifest(staging)
        _ensure_source_unchanged(plan)
        if output_dir.exists():
            raise FileExistsError(f"Promotion output already exists: {output_dir}")
        _rename_directory(staging, output_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        if not parent_existed and parent.exists() and not any(parent.iterdir()):
            parent.rmdir()
        raise


def _read_review_decisions(
    source: Path,
    raw_ids: set[str],
    items_by_id: dict[str, DatasetItem],
) -> tuple[list[dict[str, str]], bytes]:
    """Validate the append-only review log against saved raw and reviewed item IDs."""
    path = source / "review_decisions.jsonl"
    if not path.exists():
        return [], b""
    data = path.read_bytes()
    decisions: list[dict[str, str]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Malformed review decision at line {line_number}") from error
        if not isinstance(record, dict):
            raise ValueError(f"Review decision at line {line_number} must be an object")
        item_id = record.get("id")
        action = record.get("action")
        reviewer = record.get("reviewer")
        reviewed_at = record.get("reviewed_at")
        if (
            not isinstance(item_id, str)
            or item_id not in raw_ids
            or action not in {"accepted", "edited", "rejected"}
            or not isinstance(reviewer, str)
            or not reviewer.strip()
            or not isinstance(reviewed_at, str)
        ):
            raise ValueError(f"Invalid review decision fields at line {line_number}")
        try:
            datetime.fromisoformat(reviewed_at)
        except ValueError as error:
            raise ValueError(f"Invalid review timestamp at line {line_number}") from error
        if item_id in seen:
            raise ValueError(f"Multiple review decisions for item ID: {item_id}")
        seen.add(item_id)
        decisions.append(
            {"id": item_id, "action": action, "reviewer": reviewer, "reviewed_at": reviewed_at}
        )
    return decisions, data


def _validate_item_decisions(items: list[DatasetItem], decisions: list[dict[str, str]]) -> None:
    """Ensure persisted verification and rejection states match human audit records."""
    actions = {record["id"]: record for record in decisions}
    for item in items:
        decision = actions.get(item.id)
        if item.verified:
            if decision is None or decision["action"] not in {"accepted", "edited"}:
                raise ValueError(f"Verified item has no matching accept/edit decision: {item.id}")
            if item.verified_by != decision["reviewer"] or item.verified_at is None:
                raise ValueError(f"Verified item metadata disagrees with its decision: {item.id}")
        elif decision is not None and decision["action"] in {"accepted", "edited"}:
            raise ValueError(f"Accepted item is not marked verified: {item.id}")
        if decision is not None and decision["action"] == "rejected":
            raise ValueError(f"Rejected item is still present in tuning: {item.id}")
    present = {item.id for item in items}
    for record in decisions:
        if record["action"] in {"accepted", "edited"} and record["id"] not in present:
            raise ValueError(f"Accepted item is missing from provisional tuning: {record['id']}")


def _threshold_failures(items: list[DatasetItem]) -> list[str]:
    """Return all unmet reviewed-dataset thresholds without relaxing any requirement."""
    total = len(items)
    verified = sum(item.verified for item in items)
    verified_unanswerable = sum(item.verified and not item.answerable for item in items)
    failures = []
    if total < MINIMUM_TOTAL:
        failures.append(f"eligible total {total} is below minimum {MINIMUM_TOTAL}")
    if verified < MINIMUM_VERIFIED_TOTAL:
        failures.append(f"verified total {verified} is below M4 minimum {MINIMUM_VERIFIED_TOTAL}")
    if verified_unanswerable < MINIMUM_VERIFIED_UNANSWERABLE:
        failures.append(
            "verified unanswerable count "
            f"{verified_unanswerable} is below minimum {MINIMUM_VERIFIED_UNANSWERABLE}"
        )
    return failures


def _v2_promotion_counts(entries: list[ItemLedgerState]) -> dict[str, Any]:
    """Count only ledger-resolved final-eligible v2 states."""
    return {
        "eligible_total": len(entries),
        "effectively_verified": sum(entry.effective_verified for entry in entries),
        "class_d": sum(entry.snapshot.answerability_class == "D" for entry in entries),
        "effectively_verified_class_d": sum(
            entry.effective_verified and entry.snapshot.answerability_class == "D"
            for entry in entries
        ),
        "by_source": dict(sorted(Counter(entry.snapshot.source for entry in entries).items())),
        "by_category": dict(sorted(Counter(entry.snapshot.category for entry in entries).items())),
        "by_class": dict(
            sorted(Counter(entry.snapshot.answerability_class for entry in entries).items())
        ),
    }


def _v2_threshold_failures(entries: list[ItemLedgerState]) -> list[str]:
    """Apply the distinct v2 eligibility and ledger-verification minima."""
    counts = _v2_promotion_counts(entries)
    failures = []
    if counts["eligible_total"] < MINIMUM_TOTAL:
        failures.append(
            f"eligible total {counts['eligible_total']} is below minimum {MINIMUM_TOTAL}"
        )
    if counts["effectively_verified"] < MINIMUM_VERIFIED_TOTAL:
        failures.append(
            "effectively verified total "
            f"{counts['effectively_verified']} is below minimum {MINIMUM_VERIFIED_TOTAL}"
        )
    if counts["class_d"] < MINIMUM_V2_CLASS_D:
        failures.append(
            f"eligible Class D count {counts['class_d']} is below minimum {MINIMUM_V2_CLASS_D}"
        )
    if counts["effectively_verified_class_d"] < MINIMUM_V2_VERIFIED_CLASS_D:
        failures.append(
            "effectively verified Class D count "
            f"{counts['effectively_verified_class_d']} is below minimum "
            f"{MINIMUM_V2_VERIFIED_CLASS_D}"
        )
    return failures


def _hash_source_tree(source: Path) -> dict[str, str]:
    """Fingerprint every regular source file, including published ledger events."""
    hashes: dict[str, str] = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"V2 promotion source contains a symbolic link: {path}")
        if path.is_file():
            hashes[path.relative_to(source).as_posix()] = file_sha256(path)
    return hashes


def _promotion_counts(items: list[DatasetItem]) -> dict[str, Any]:
    """Count items by source, category, answerability, and review state."""
    answerability = Counter("answerable" if item.answerable else "unanswerable" for item in items)
    verification = Counter("verified" if item.verified else "unverified" for item in items)
    return {
        "total": len(items),
        "by_source": dict(sorted(Counter(item.source for item in items).items())),
        "by_category": dict(sorted(Counter(item.category for item in items).items())),
        "by_answerability": dict(sorted(answerability.items())),
        "by_verification": dict(sorted(verification.items())),
        "verified_unanswerable": sum(item.verified and not item.answerable for item in items),
    }


def _selected_triage_records(source: Path, eligible_ids: set[str]) -> tuple[dict[str, Any], ...]:
    """Load and deterministically select triage metadata for eligible IDs."""
    path = source / "unanswerable_triage.jsonl"
    if not path.is_file():
        raise ValueError("Provisional source is missing unanswerable_triage.jsonl")
    records: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Malformed triage record at line {line_number}") from error
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ValueError(f"Invalid triage record at line {line_number}")
        item_id = record["id"]
        if item_id in records:
            raise ValueError(f"Duplicate triage item ID: {item_id}")
        if item_id in eligible_ids:
            records[item_id] = record
    return tuple(records[item_id] for item_id in sorted(records))


def _review_metadata(decision_bytes: bytes) -> dict[str, Any]:
    """Summarize copied review history without exposing item content."""
    records = [
        json.loads(line) for line in decision_bytes.decode("utf-8").splitlines() if line.strip()
    ]
    return {
        "decision_fingerprint": hashlib.sha256(decision_bytes).hexdigest(),
        "decision_count": len(records),
        "reviewers": sorted({str(record["reviewer"]) for record in records}),
    }


def _ensure_source_unchanged(plan: PromotionPlan) -> None:
    """Verify source files still match the dry-run snapshot before publication."""
    for name, expected in plan.source_hashes.items():
        path = plan.source_dir / name
        actual = file_sha256(path) if path.is_file() else hashlib.sha256(b"").hexdigest()
        if actual != expected:
            raise RuntimeError(f"Promotion source changed after planning: {name}")


def _safe_source_file(source: Path, name: object) -> Path:
    """Resolve a manifest file entry without allowing path traversal."""
    if not isinstance(name, str) or Path(name).name != name or name not in _SOURCE_FILES:
        raise ValueError(f"Invalid provisional manifest file entry: {name!r}")
    path = source / name
    if not path.is_file():
        raise ValueError(f"Provisional source file is missing: {name}")
    return path


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    """Read a JSON object with a clear validation error."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read {label}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label.capitalize()} must be a JSON object")
    return value


def _read_bytes(path: Path, label: str) -> bytes:
    """Read a required source artifact without changing it."""
    try:
        return path.read_bytes()
    except OSError as error:
        raise ValueError(f"Provisional source is missing {label}") from error


def _validate_dataset_version(version: str) -> None:
    """Require a path-safe deterministic version identifier."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
        raise ValueError(
            "Dataset version must contain only letters, digits, dot, underscore, hyphen"
        )


def _is_relative_to(path: Path, parent: Path) -> bool:
    """Return whether path is parent or a descendant of parent."""
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _rename_directory(source: Path, destination: Path) -> None:
    """Atomically publish a sibling staging directory without replacing a destination."""
    os.rename(source, destination)
