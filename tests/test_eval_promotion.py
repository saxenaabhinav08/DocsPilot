"""Temporary-fixture tests for reviewed dataset promotion and sealing."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from docspilot.eval import dataset, manifest_v2, promotion, review
from docspilot.eval.convert_v2 import convert_v1_dataset
from docspilot.eval.corpus import PinnedCorpus
from docspilot.eval.dataset import (
    ANSWERABILITY_POLICY_VERSION,
    CandidatePayload,
    CorpusPin,
    DatasetHeader,
    DatasetHeaderV2,
    DatasetItem,
    DatasetItemV2,
    GeneratedWith,
    GoldEvidence,
    calculate_seal_hash,
    corpus_version,
    file_sha256,
    load_dataset_header,
    load_split,
    make_item,
    verify_finalized_manifest,
    write_jsonl,
)
from docspilot.eval.ledger import (
    ConvertedV1SourceRef,
    ItemLedgerState,
    LedgerConflictError,
    append,
    make_reinstatement_spec,
    make_rejection_spec,
    make_revision_spec,
    make_verification_spec,
    replay,
)
from docspilot.eval.manifest_v2 import (
    ManifestV2Error,
    calculate_manifest_v2_seal,
    canonical_fingerprint,
    verify_staged_v2_output,
    write_staged_v2_output,
)

EXCLUDED_ID = "9c3c8721ccc37b35b4dc"
FIXTURE_TIME = datetime(2026, 1, 1, tzinfo=UTC)


def _converted_v2_promotion_fixture(tmp_path: Path) -> Path:
    """Create a converted v2 source with one exposed and one overlapping section."""
    source = tmp_path / "v1-source"
    source.mkdir()
    generated = GeneratedWith(provider="fixture", model="fixture", prompt_hash="f" * 64)
    version = "fixture-corpus-v1"
    items: list[DatasetItem] = []
    for index, (item_id, split, section) in enumerate(
        (
            (EXCLUDED_ID, "tuning", "excluded-section"),
            ("fixture-tuning-overlap", "tuning", "shared-section"),
            ("fixture-exposed-test", "test", "shared-section"),
            ("fixture-unverified", "tuning", "unverified-section"),
            ("fixture-extra-one", "tuning", "extra-section-one"),
            ("fixture-extra-two", "tuning", "extra-section-two"),
        )
    ):
        item = make_item(
            CandidatePayload(
                question=f"How does fixture section {section} work?",
                gold_evidence=[
                    GoldEvidence(
                        source="fastapi",
                        url=f"https://docs.example/{section}",
                        heading_path=[section],
                        quote=f"Evidence for {section}.",
                    )
                ],
                reference_answer=f"Fixture answer {index}.",
            ),
            source="fastapi",
            category="factual_lookup",
            answerable=True,
            generated_with=generated,
            corpus_version_value=version,
        ).model_copy(update={"id": item_id, "split": split})
        items.append(item)
    write_jsonl(source / "tuning.jsonl", [item for item in items if item.split == "tuning"])
    write_jsonl(source / "test.jsonl", [item for item in items if item.split == "test"])
    (source / "review_decisions.jsonl").write_bytes(b"")
    (source / "corpus-pins.yaml").write_text("sources: {}\n", encoding="utf-8")
    pin = CorpusPin(
        repo="https://example.invalid/docs.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="fixture",
        license="MIT",
        commit="f" * 40,
    )
    header = DatasetHeader(
        schema_version="1.0",
        dataset_version="fixture-v1",
        corpus_version=version,
        seed=17,
        test_fraction=0.3,
        corpora={"fastapi": pin},
        files={
            "tuning.jsonl": file_sha256(source / "tuning.jsonl"),
            "test.jsonl": file_sha256(source / "test.jsonl"),
        },
    )
    (source / "header.json").write_text(header.model_dump_json() + "\n", encoding="utf-8")
    return convert_v1_dataset(
        source_dir=source,
        output_dir=tmp_path / "converted-v2",
        timestamp=FIXTURE_TIME,
    )


def _v2_annotate(
    dataset_dir: Path,
    item_id: str,
    *,
    answerability_class: str = "A",
    answerable: bool | None = True,
    expected_behavior: str | None = "direct_grounded_answer",
    category: str = "factual_lookup",
    reference_answer: str | None = None,
) -> None:
    """Append one explicit synthetic annotation revision to a converted fixture."""
    ledger_dir = dataset_dir / "ledger"
    state = replay(ledger_dir)
    current = state.items[item_id].snapshot
    snapshot = current.model_copy(
        update={
            "category": category,
            "answerability_class": answerability_class,
            "expected_behavior": expected_behavior,
            "answerable": answerable,
            "legacy_answerable": None,
            "reference_answer": (
                "" if answerable is False else (reference_answer or current.reference_answer)
            ),
            "verified": False,
            "verified_by": None,
            "verified_at": None,
        }
    )
    append(
        ledger_dir,
        make_revision_spec(
            snapshot,
            answerability_policy_version=ANSWERABILITY_POLICY_VERSION,
            source_ref=None,
            actor="fixture-human",
            state=state,
        ),
        clock=lambda: FIXTURE_TIME,
    )


def _v2_verify(dataset_dir: Path, item_id: str) -> None:
    """Append one explicit synthetic verification event."""
    ledger_dir = dataset_dir / "ledger"
    state = replay(ledger_dir)
    append(
        ledger_dir,
        make_verification_spec(state, item_id=item_id, actor="fixture-human"),
        clock=lambda: FIXTURE_TIME,
    )


def _append_fixture_event_fast(ledger_dir: Path, state: Any, event_spec: Any) -> Any:
    """Publish a fixture event while replaying the growing ledger only once in memory."""
    from docspilot.eval import ledger as ledger_module

    values = {
        "ledger_schema_version": ledger_module.LEDGER_SCHEMA_VERSION,
        "sequence": event_spec.sequence,
        "prev_event_hash": event_spec.prev_event_hash,
        "item_id": event_spec.item_id,
        "prev_revision_hash": event_spec.prev_revision_hash,
        "revision_hash": event_spec.revision_hash,
        "revision_event_hash": event_spec.revision_event_hash,
        "event_type": event_spec.event_type,
        "payload": event_spec.payload,
        "actor": event_spec.actor,
        "timestamp_utc": FIXTURE_TIME.isoformat().replace("+00:00", "Z"),
        "operation_id": ledger_module._operation_id(event_spec),
    }
    values["event_hash"] = ledger_module._sha256_canonical(values)
    event = ledger_module.LedgerEvent.model_validate(values)
    next_state = ledger_module._apply_event(state, event)
    ledger_module._publish_event(ledger_dir, event)
    return next_state


def _v2_item_state(index: int, *, class_d: bool, verified: bool) -> ItemLedgerState:
    """Build one typed effective ledger item for isolated threshold tests."""
    item_id = f"threshold-{index:04d}"
    answerability_class = "D" if class_d else "A"
    item = DatasetItemV2.model_validate(
        {
            "id": item_id,
            "question": f"How does fixture item {index} work?",
            "category": "factual_lookup",
            "answerability_class": answerability_class,
            "expected_behavior": (
                "evidence_based_abstention" if class_d else "direct_grounded_answer"
            ),
            "answerable": not class_d,
            "source": "fastapi",
            "gold_evidence": [
                {
                    "source": "fastapi",
                    "url": f"https://docs.example/{index}",
                    "heading_path": [f"Section {index}"],
                    "quote": f"Evidence {index}.",
                }
            ],
            "reference_answer": "" if class_d else f"Answer {index}.",
            "split": "tuning",
            "verified": False,
            "verified_by": None,
            "verified_at": None,
            "generated_with": {
                "provider": "fixture",
                "model": "fixture",
                "prompt_hash": "a" * 64,
            },
            "corpus_version": "fixture-corpus-v1",
        }
    )
    source_ref = ConvertedV1SourceRef(
        origin="converted_v1",
        source_dataset_id="threshold-source",
        source_item_id=item_id,
        source_file_name="tuning.jsonl",
        v1_record_fingerprint="1" * 64,
        source_file_sha256="2" * 64,
        source_line_sha256="3" * 64,
        decision_log_sha256="4" * 64,
    )
    return ItemLedgerState(
        status="verified" if verified else "resolved",
        snapshot=item,
        answerability_policy_version=ANSWERABILITY_POLICY_VERSION,
        source_ref=source_ref,
        revision_hash=f"{index + 1:064x}",
        revision_event_hash=f"{index + 2:064x}",
        effective_verified=verified,
    )


def _fixture_items(
    *, total: int = 210, verified_unanswerable: int = 50, unverified_answerable: int = 10
) -> list[DatasetItem]:
    """Create review state with enough verified items and independent section groups."""
    pin = CorpusPin(
        repo="https://example.invalid/docs.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="v1",
        license="MIT",
        commit="a" * 40,
    )
    version = corpus_version({"fastapi": pin})
    generated = GeneratedWith(provider="fixture", model="fixture", prompt_hash="a" * 64)
    result: list[DatasetItem] = []
    for index in range(total):
        is_unanswerable = index >= total - verified_unanswerable
        answerable = not is_unanswerable
        item_id = EXCLUDED_ID if index == 0 else f"fixture-{index:04d}"
        evidence = (
            [
                GoldEvidence(
                    source="fastapi",
                    url=f"https://docs.example/page-{index}",
                    heading_path=[f"Section {index}"],
                    quote=f"Fixture evidence for item {index}.",
                )
            ]
            if answerable
            else []
        )
        item = make_item(
            CandidatePayload(
                question=f"How does FastAPI handle fixture behavior number {index}?",
                gold_evidence=evidence,
                reference_answer=f"Fixture reference {index}." if answerable else "",
            ),
            source="fastapi",
            category="factual_lookup" if answerable else "unanswerable",
            answerable=answerable,
            generated_with=generated,
            corpus_version_value=version,
        ).model_copy(update={"id": item_id, "split": "tuning"})
        answerable_count = total - verified_unanswerable
        should_verify = is_unanswerable or (
            answerable and index < answerable_count - unverified_answerable
        )
        if should_verify:
            item = item.model_copy(
                update={"verified": True, "verified_by": "Reviewer", "verified_at": FIXTURE_TIME}
            )
        if index == 1:
            item = item.model_copy(update={"reference_answer": "Human-edited reference."})
        result.append(item)
    return result


def _write_provisional(root: Path, items: list[DatasetItem]) -> Path:
    """Write a prepare-shaped provisional directory, entirely under a test temporary path."""
    source = root / "provisional"
    source.mkdir(parents=True)
    pin = CorpusPin(
        repo="https://example.invalid/docs.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="v1",
        license="MIT",
        commit="a" * 40,
    )
    pins = {"fastapi": pin}
    raw = [
        item.model_copy(update={"verified": False, "verified_by": None, "verified_at": None})
        for item in items
    ]
    write_jsonl(source / "raw_candidates.jsonl", raw)
    write_jsonl(source / "tuning.jsonl", items)
    write_jsonl(source / "test.jsonl", [])
    (source / "corpus-pins.yaml").write_text(
        yaml.safe_dump({"sources": {"fastapi": pin.model_dump(mode="json")}}), encoding="utf-8"
    )
    (source / "filter_report.json").write_text(
        json.dumps({"input_count": len(raw), "dropped": {}, "output_count": len(items)}),
        encoding="utf-8",
    )
    triage = [
        {"id": item.id, "status": "screen_passed", "rare_terms": [], "top_pages": []}
        for item in items
        if not item.answerable
    ]
    (source / "unanswerable_triage.jsonl").write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in triage), encoding="utf-8"
    )
    decisions = []
    for item in items:
        if item.verified:
            assert item.verified_at is not None
            decisions.append(
                {
                    "id": item.id,
                    "action": "edited" if item.id == items[1].id else "accepted",
                    "reviewer": item.verified_by,
                    "reviewed_at": item.verified_at.isoformat(),
                }
            )
    (source / "review_decisions.jsonl").write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in decisions),
        encoding="utf-8",
    )
    header = DatasetHeader(
        schema_version="1.0",
        dataset_version="m4a-prepared-1",
        corpus_version=corpus_version(pins),
        seed=42,
        test_fraction=0.3,
        corpora=pins,
        files={
            "tuning.jsonl": file_sha256(source / "tuning.jsonl"),
            "test.jsonl": file_sha256(source / "test.jsonl"),
        },
    )
    (source / "header.json").write_text(header.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (source / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_version": "1.0",
                "notice": review._PROVISIONAL_NOTICE,
                "input_file": "raw_candidates.jsonl",
                "input_sha256": file_sha256(source / "raw_candidates.jsonl"),
                "triage_version": "fixture-v1",
                "triage_parameters": {},
                "corpus_version": header.corpus_version,
                "corpus_pins": {"fastapi": pin.model_dump(mode="json")},
                "embedding_model": "fixture",
                "counts": {
                    "raw_candidates": len(raw),
                    "prepared_items": len(items),
                    "triage_by_status": {"screen_passed": len(triage)},
                    "prepared_by_source": {"fastapi": len(items)},
                    "prepared_by_answerability": {
                        "answerable": sum(item.answerable for item in items),
                        "unanswerable": sum(not item.answerable for item in items),
                    },
                    "triage_by_source_and_status": {"fastapi": {"screen_passed": len(triage)}},
                    "triage_by_answerability": {"unanswerable": {"screen_passed": len(triage)}},
                    "deduplicated": 0,
                    "filter_drops": {},
                },
                "current_minimums": {
                    "required_total": 200,
                    "required_unanswerable": 40,
                    "would_be_met": len(items) >= 200,
                },
                "files": {
                    name: file_sha256(source / name)
                    for name in (
                        "raw_candidates.jsonl",
                        "corpus-pins.yaml",
                        "tuning.jsonl",
                        "test.jsonl",
                        "unanswerable_triage.jsonl",
                        "filter_report.json",
                        "header.json",
                    )
                },
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return source


def _source_hashes(source: Path) -> dict[str, str]:
    """Return every file hash in a fixture source directory."""
    return {path.name: file_sha256(path) for path in sorted(source.iterdir()) if path.is_file()}


def _plan(
    source: Path, output: Path, **kwargs: Any
) -> promotion.PromotionPlan | promotion.V2PromotionPlan:
    """Use a stable fixture version and seed unless the test overrides them."""
    return promotion.plan_promotion(
        source_dir=source,
        output_dir=output,
        dataset_version=output.name,
        seed=kwargs.get("seed", 17),
        exclude_ids=kwargs.get("exclude_ids", ()),
    )


def _source_tree_bytes(source: Path) -> dict[str, bytes]:
    """Snapshot every synthetic source and ledger file byte-for-byte."""
    return {
        path.relative_to(source).as_posix(): path.read_bytes()
        for path in sorted(source.rglob("*"))
        if path.is_file()
    }


def _ready_small_v2_fixture(tmp_path: Path) -> Path:
    """Annotate a tiny converted fixture, retaining its source exposure split."""
    source = _converted_v2_promotion_fixture(tmp_path)
    _v2_annotate(source, EXCLUDED_ID)
    _v2_annotate(source, "fixture-tuning-overlap")
    _v2_annotate(
        source,
        "fixture-exposed-test",
        answerability_class="D",
        answerable=False,
        expected_behavior="evidence_based_abstention",
    )
    _v2_annotate(
        source,
        "fixture-unverified",
        answerability_class="E",
        expected_behavior="clarification",
        category="ambiguous",
    )
    for item_id in (EXCLUDED_ID, "fixture-tuning-overlap", "fixture-exposed-test"):
        _v2_verify(source, item_id)
    return source


def _threshold_entries(
    *, total: int, verified: int, class_d: int, verified_class_d: int
) -> list[ItemLedgerState]:
    """Build final-eligible ledger states with independently controlled counts."""
    entries: list[ItemLedgerState] = []
    for index in range(total):
        is_d = index < class_d
        is_verified = index < verified_class_d or (
            class_d <= index < class_d + verified - verified_class_d
        )
        entries.append(_v2_item_state(index, class_d=is_d, verified=is_verified))
    return entries


def test_dry_run_is_read_only_and_reports_counts(tmp_path: Path) -> None:
    """Default promotion planning creates no files and preserves the reviewed source."""
    source = _write_provisional(tmp_path, _fixture_items())
    before = _source_hashes(source)
    output = tmp_path / "final" / "m4a-reviewed-1"

    plan = _plan(source, output)

    assert plan.eligible  # The mandatory exclusion leaves 209; both reviewed minima still pass.
    assert plan.counts_before["total"] == 210
    assert plan.counts_after["total"] == 209
    assert plan.counts_after["verified_unanswerable"] == 50
    assert not output.exists()
    assert not output.parent.exists()
    assert _source_hashes(source) == before


def test_excluded_candidate_is_recorded_and_not_modified_in_source(tmp_path: Path) -> None:
    """The flagged candidate is excluded from output with an explicit reason."""
    source = _write_provisional(tmp_path, _fixture_items())
    before = _source_hashes(source)
    plan = _plan(source, tmp_path / "final" / "m4a-reviewed-1")

    exclusion = next(record for record in plan.exclusions if record["id"] == EXCLUDED_ID)
    assert "not supported" in exclusion["reason"]
    assert all(item.id != EXCLUDED_ID for item in [*plan.tuning_items, *plan.test_items])
    assert _source_hashes(source) == before


def test_unknown_exclusion_id_is_rejected(tmp_path: Path) -> None:
    """Typos in explicit exclusion IDs do not silently pass through."""
    source = _write_provisional(tmp_path, _fixture_items())
    with pytest.raises(ValueError, match="Unknown exclusion item IDs"):
        _plan(source, tmp_path / "final" / "m4a-reviewed-1", exclude_ids=("missing-id",))


def test_insufficient_total_and_verified_unanswerable_are_reported(tmp_path: Path) -> None:
    """The planner reports each minimum separately without relaxing either gate."""
    source = _write_provisional(
        tmp_path, _fixture_items(total=100, verified_unanswerable=20, unverified_answerable=10)
    )
    plan = _plan(source, tmp_path / "final" / "m4a-reviewed-1")
    assert any("eligible total" in failure for failure in plan.threshold_failures)
    assert any("verified unanswerable count" in failure for failure in plan.threshold_failures)
    output = tmp_path / "blocked" / "m4a-reviewed-1"
    with pytest.raises(ValueError, match="thresholds failed"):
        promotion.promote_dataset(
            source_dir=source,
            output_dir=output,
            dataset_version=output.name,
            apply=True,
        )
    assert not output.exists()


def test_insufficient_total_verified_minimum_is_reported(tmp_path: Path) -> None:
    """The original M4 60-human-review requirement remains a separate eligibility gate."""
    source = _write_provisional(
        tmp_path, _fixture_items(total=210, verified_unanswerable=50, unverified_answerable=210)
    )
    plan = _plan(source, tmp_path / "final" / "m4a-reviewed-1")
    assert any("verified total" in failure for failure in plan.threshold_failures)


@pytest.mark.parametrize(
    ("total", "verified", "class_d", "verified_class_d", "expected_failures"),
    [
        (199, 60, 40, 40, {"eligible total"}),
        (200, 60, 40, 40, set()),
        (200, 59, 40, 40, {"effectively verified total"}),
        (200, 60, 40, 40, set()),
        (200, 60, 39, 39, {"eligible Class D count", "effectively verified Class D count"}),
        (200, 60, 40, 40, set()),
        (200, 60, 40, 39, {"effectively verified Class D count"}),
        (200, 60, 40, 40, set()),
    ],
)
def test_v2_threshold_boundaries_are_independent(
    total: int,
    verified: int,
    class_d: int,
    verified_class_d: int,
    expected_failures: set[str],
) -> None:
    """Each v2 numeric boundary is checked with all independent gates satisfied."""
    entries = _threshold_entries(
        total=total,
        verified=verified,
        class_d=class_d,
        verified_class_d=verified_class_d,
    )
    failures = promotion._v2_threshold_failures(entries)
    actual_failures = {
        expected
        for expected in {
            "eligible total",
            "effectively verified total",
            "eligible Class D count",
            "effectively verified Class D count",
        }
        if any(failure.startswith(expected) for failure in failures)
    }
    assert actual_failures == expected_failures


def test_v2_class_c_partial_does_not_count_toward_class_d_minimum() -> None:
    """A C-partial answer remains eligible but never enters the class-D quota."""
    entries = _threshold_entries(total=2, verified=1, class_d=1, verified_class_d=1)
    partial = entries[1]
    entries[1] = ItemLedgerState(
        status=partial.status,
        snapshot=partial.snapshot.model_copy(
            update={
                "answerability_class": "C",
                "expected_behavior": "partial_with_uncertainty",
                "answerable": False,
            }
        ),
        answerability_policy_version=partial.answerability_policy_version,
        source_ref=partial.source_ref,
        revision_hash=partial.revision_hash,
        revision_event_hash=partial.revision_event_hash,
        effective_verified=partial.effective_verified,
    )
    counts = promotion._v2_promotion_counts(entries)
    assert counts["eligible_total"] == 2
    assert counts["class_d"] == 1
    assert counts["effectively_verified_class_d"] == 1


def test_v2_plan_reports_exposure_and_replay_identity_without_writes(tmp_path: Path) -> None:
    """Planning reports exposure and replay identity while preserving all source bytes."""
    source = _ready_small_v2_fixture(tmp_path)
    output = tmp_path / "new-final" / "fixture-v2-final"
    before = _source_tree_bytes(source)
    state = replay(source / "ledger")

    plan = _plan(source, output)

    assert isinstance(plan, promotion.V2PromotionPlan)
    assert plan.ledger_head_hash == state.head_hash
    assert plan.ledger_event_count == len(state.events)
    assert plan.answerability_policy_version == ANSWERABILITY_POLICY_VERSION
    assert plan.counts_before["eligible_total"] == 4
    assert plan.counts_after["eligible_total"] == 3
    assert plan.counts_after["class_d"] == 1
    assert plan.counts_after["effectively_verified_class_d"] == 1
    assert plan.counts_after["by_class"]["E"] == 1
    assert plan.split_report["target_size"] == 1
    assert plan.split_report["planned_size"] == 2
    assert plan.split_report["size_deviation"] == 1
    assert plan.split_report["permitted_tolerance"] is None
    assert plan.split_report["minimum_test_size"] is None
    assert plan.split_report["adequacy_status"] == "target_reached_tolerance_unspecified"
    assert plan.split_report["planned_class_d"] == 1
    assert plan.split_report["planned_effectively_verified_class_d"] == 1
    assert plan.exposure_report == {
        "test_split_provenance": "exposed_validation",
        "planned_test_total": 2,
        "directly_exposed_test_items": 1,
        "section_overlap_test_items": 2,
        "section_overlap_risk_items_not_directly_exposed": 1,
        "unknown_exposure_status_items": 1,
        "direct_or_section_overlap_risk_items": 2,
    }
    assert {item.id for item in plan.test_items} == {
        "fixture-tuning-overlap",
        "fixture-exposed-test",
    }
    assert all(
        replay(source / "ledger").items[item.id].effective_verified for item in plan.test_items
    )
    assert not output.exists()
    assert not output.parent.exists()
    assert _source_tree_bytes(source) == before

    repeated = _plan(source, output)
    assert isinstance(repeated, promotion.V2PromotionPlan)
    assert [item.id for item in repeated.test_items] == [item.id for item in plan.test_items]
    assert _source_tree_bytes(source) == before

    with pytest.raises(ValueError, match="Schema-v2 publication is disabled"):
        promotion.promote_dataset(
            source_dir=source,
            output_dir=output,
            dataset_version=output.name,
            apply=True,
        )
    assert not output.exists()
    assert not output.parent.exists()
    assert _source_tree_bytes(source) == before


def test_v2_promotion_cli_is_dry_run_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI displays the v2 plan but refuses --apply without creating output."""
    from docspilot import cli

    source = _ready_small_v2_fixture(tmp_path)
    output = tmp_path / "cli-final" / "fixture-v2-final"
    argv = [
        "docspilot",
        "eval-promote",
        "--source-dir",
        str(source),
        "--output-dir",
        str(output),
        "--dataset-version",
        output.name,
    ]
    monkeypatch.setattr("sys.argv", argv)
    cli.main()
    captured = capsys.readouterr()
    summary = json.loads(captured.out[: captured.out.index("\nDry run only")])
    assert summary["schema_version"] == "2.0"
    assert "publication" in summary
    assert "schema-v2 publication remains disabled" in captured.out
    assert not output.exists() and not output.parent.exists()

    monkeypatch.setattr("sys.argv", [*argv, "--apply"])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 2
    assert "Schema-v2 publication is disabled" in capsys.readouterr().err
    assert not output.exists() and not output.parent.exists()


def test_v2_plan_ledger_identity_changes_after_a_valid_event(tmp_path: Path) -> None:
    """A later validated ledger event changes the dry-run head and event count."""
    source = _ready_small_v2_fixture(tmp_path)
    output = tmp_path / "final" / "fixture-v2-final"
    first = _plan(source, output)
    assert isinstance(first, promotion.V2PromotionPlan)
    before_second_plan = _source_tree_bytes(source)
    _v2_verify(source, "fixture-unverified")
    after_event = _source_tree_bytes(source)

    second = _plan(source, output)

    assert isinstance(second, promotion.V2PromotionPlan)
    assert second.ledger_event_count == first.ledger_event_count + 1
    assert second.ledger_head_hash != first.ledger_head_hash
    assert _source_tree_bytes(source) == after_event
    assert before_second_plan != after_event
    assert not output.exists()
    assert not output.parent.exists()


def test_v2_plan_uses_replay_after_edit_rejection_and_reinstatement(tmp_path: Path) -> None:
    """Revision, rejection, and reinstatement transitions cannot inherit verification."""
    source = _ready_small_v2_fixture(tmp_path)
    _v2_annotate(
        source,
        "fixture-unverified",
        answerability_class="A",
        reference_answer="A original answer.",
    )
    _v2_verify(source, "fixture-unverified")
    _v2_annotate(
        source,
        "fixture-unverified",
        answerability_class="B",
        expected_behavior="grounded_negative",
        answerable=True,
        reference_answer="B grounded negative answer.",
    )
    state = replay(source / "ledger")
    assert not state.items["fixture-unverified"].effective_verified

    restored = state.items["fixture-unverified"].snapshot.model_copy(
        update={
            "answerability_class": "A",
            "expected_behavior": "direct_grounded_answer",
            "answerable": True,
            "reference_answer": "A original answer.",
        }
    )
    append(
        source / "ledger",
        make_revision_spec(
            restored,
            answerability_policy_version=ANSWERABILITY_POLICY_VERSION,
            source_ref=None,
            actor="fixture-human",
            state=state,
        ),
        clock=lambda: FIXTURE_TIME,
    )
    state = replay(source / "ledger")
    assert not state.items["fixture-unverified"].effective_verified
    append(
        source / "ledger",
        make_rejection_spec(state, item_id="fixture-unverified", actor="fixture-human"),
        clock=lambda: FIXTURE_TIME,
    )
    state = replay(source / "ledger")
    assert state.items["fixture-unverified"].status == "rejected"
    rejected_plan = _plan(source, tmp_path / "rejected-final" / "fixture-v2-final")
    assert isinstance(rejected_plan, promotion.V2PromotionPlan)
    assert rejected_plan.counts_after["eligible_total"] == 2
    append(
        source / "ledger",
        make_reinstatement_spec(state, item_id="fixture-unverified", actor="fixture-human"),
        clock=lambda: FIXTURE_TIME,
    )
    state = replay(source / "ledger")
    assert state.items["fixture-unverified"].status == "resolved"
    assert not state.items["fixture-unverified"].effective_verified

    plan = _plan(source, tmp_path / "final" / "fixture-v2-final")
    assert isinstance(plan, promotion.V2PromotionPlan)
    assert plan.counts_after["eligible_total"] == 3
    assert plan.counts_after["effectively_verified"] == 2


def test_v2_plan_excludes_class_f_from_eligibility(tmp_path: Path) -> None:
    """Class F remains represented in provenance but contributes no eligible count."""
    source = _converted_v2_promotion_fixture(tmp_path)
    _v2_annotate(source, EXCLUDED_ID)
    _v2_annotate(source, "fixture-tuning-overlap")
    _v2_annotate(source, "fixture-exposed-test")
    _v2_annotate(
        source,
        "fixture-unverified",
        answerability_class="F",
        answerable=None,
        expected_behavior=None,
        reference_answer="",
    )
    _v2_verify(source, EXCLUDED_ID)
    _v2_verify(source, "fixture-tuning-overlap")
    _v2_verify(source, "fixture-exposed-test")

    plan = _plan(source, tmp_path / "final" / "fixture-v2-final")

    assert isinstance(plan, promotion.V2PromotionPlan)
    assert plan.counts_before["eligible_total"] == 3
    assert plan.counts_after["eligible_total"] == 2
    assert all(item.id != "fixture-unverified" for item in [*plan.tuning_items, *plan.test_items])


def test_v2_plan_blocks_when_verified_section_groups_cannot_reach_target(
    tmp_path: Path,
) -> None:
    """The planner reports a blocker instead of silently accepting a tiny test split."""
    source = _converted_v2_promotion_fixture(tmp_path)
    _v2_annotate(source, EXCLUDED_ID)
    _v2_annotate(source, "fixture-tuning-overlap")
    _v2_annotate(
        source,
        "fixture-exposed-test",
        answerability_class="D",
        answerable=False,
        expected_behavior="evidence_based_abstention",
    )
    _v2_annotate(source, "fixture-unverified")
    _v2_annotate(source, "fixture-extra-one")
    _v2_annotate(source, "fixture-extra-two")
    _v2_verify(source, "fixture-unverified")

    plan = _plan(source, tmp_path / "final" / "fixture-v2-final")

    assert isinstance(plan, promotion.V2PromotionPlan)
    assert [item.id for item in plan.test_items] == ["fixture-unverified"]
    assert plan.split_report["target_size"] == 2
    assert plan.split_report["planned_size"] == 1
    assert plan.split_report["adequacy_status"] == "target_unreachable"
    assert any("verified-only section groups cannot reach" in x for x in plan.threshold_failures)


def test_v2_plan_rejects_stale_verification_and_forged_file_flag(tmp_path: Path) -> None:
    """A stale event or a stored verified flag cannot manufacture effective state."""
    source = _ready_small_v2_fixture(tmp_path)
    state = replay(source / "ledger")
    stale = make_verification_spec(state, item_id="fixture-unverified", actor="fixture-human")
    _v2_annotate(
        source,
        "fixture-unverified",
        reference_answer="Changed before stale verification publication.",
    )
    with pytest.raises(LedgerConflictError, match="stale|sequence|previous"):
        append(source / "ledger", stale, clock=lambda: FIXTURE_TIME)
    plan = _plan(source, tmp_path / "final" / "fixture-v2-final")
    assert isinstance(plan, promotion.V2PromotionPlan)
    assert not replay(source / "ledger").items["fixture-unverified"].effective_verified

    tuning_path = source / "tuning.jsonl"
    rows = [json.loads(line) for line in tuning_path.read_text(encoding="utf-8").splitlines()]
    forged = next(row for row in rows if row["id"] == "fixture-tuning-overlap")
    forged.update(
        {
            "category": "factual_lookup",
            "answerability_class": "A",
            "expected_behavior": "direct_grounded_answer",
            "answerable": True,
            "legacy_answerable": None,
            "verified": True,
            "verified_by": "untrusted-stored-value",
            "verified_at": FIXTURE_TIME.isoformat(),
        }
    )
    tuning_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    header = load_dataset_header(source / "header.json")
    assert isinstance(header, DatasetHeaderV2)
    files = dict(header.files)
    files["tuning.jsonl"] = file_sha256(tuning_path)
    (source / "header.json").write_text(
        header.model_copy(update={"files": files}).model_dump_json() + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not match its initial ledger revision"):
        _plan(source, tmp_path / "forged-final" / "fixture-v2-final")


def test_v2_plan_refuses_unresolved_and_malformed_ledger_without_output(tmp_path: Path) -> None:
    """Unresolved data and malformed replay cannot pass planning or create outputs."""
    source = _converted_v2_promotion_fixture(tmp_path)
    output = tmp_path / "final" / "fixture-v2-final"
    plan = _plan(source, output)
    assert isinstance(plan, promotion.V2PromotionPlan)
    assert plan.counts_after["eligible_total"] == 0
    assert any("eligible total" in failure for failure in plan.threshold_failures)
    assert not output.exists() and not output.parent.exists()

    event_path = source / "ledger" / "events" / "00000001.json"
    event_path.write_text("{bad-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed published event"):
        _plan(source, output)
    assert not output.exists() and not output.parent.exists()


def test_unverified_items_and_unanswerables_never_enter_test(tmp_path: Path) -> None:
    """Only complete verified section groups are eligible for held-out test."""
    source = _write_provisional(tmp_path, _fixture_items())
    plan = _plan(source, tmp_path / "final" / "m4a-reviewed-1")
    assert plan.test_items
    assert all(item.verified for item in plan.test_items)
    assert all(item.verified or item.split == "tuning" for item in plan.tuning_items)
    assert all(item.verified for item in plan.test_items if not item.answerable)


def test_items_sharing_sections_are_never_split_across_outputs(tmp_path: Path) -> None:
    """A shared evidence section remains wholly in one split."""
    items = _fixture_items()
    shared = (
        items[3]
        .gold_evidence[0]
        .model_copy(
            update={
                "url": items[2].gold_evidence[0].url,
                "heading_path": items[2].gold_evidence[0].heading_path,
            }
        )
    )
    items[3] = items[3].model_copy(update={"gold_evidence": [shared]})
    source = _write_provisional(tmp_path, items)
    plan = _plan(source, tmp_path / "final" / "m4a-reviewed-1")
    item_splits = {
        item.id: "test" if item in plan.test_items else "tuning"
        for item in [*plan.tuning_items, *plan.test_items]
    }
    assert item_splits[items[2].id] == item_splits[items[3].id]


def test_unverified_single_group_refuses_empty_test_split(tmp_path: Path) -> None:
    """Promotion never publishes an empty test split when no verified group is eligible."""
    items = _fixture_items(total=210, verified_unanswerable=0, unverified_answerable=210)
    source = _write_provisional(tmp_path, items)
    plan = _plan(source, tmp_path / "final" / "m4a-reviewed-1")
    assert not plan.test_items
    assert any("empty test split" in failure for failure in plan.threshold_failures)
    output = tmp_path / "blocked" / "m4a-reviewed-1"
    with pytest.raises(ValueError, match="empty test split"):
        promotion.promote_dataset(
            source_dir=source,
            output_dir=output,
            dataset_version=output.name,
            apply=True,
        )
    assert not output.exists()


def test_duplicate_item_ids_are_rejected(tmp_path: Path) -> None:
    """Duplicate reviewed IDs fail before split planning."""
    items = _fixture_items()
    items[2] = items[2].model_copy(update={"id": items[1].id})
    source = _write_provisional(tmp_path, items)
    with pytest.raises(ValueError, match="Duplicate item ID"):
        _plan(source, tmp_path / "final" / "m4a-reviewed-1")


def test_invalid_provisional_header_hash_is_rejected(tmp_path: Path) -> None:
    """Source hashes are checked before any promotion plan can be applied."""
    source = _write_provisional(tmp_path, _fixture_items())
    tuning = source / "tuning.jsonl"
    tuning.write_text(tuning.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        _plan(source, tmp_path / "final" / "m4a-reviewed-1")


def test_finalized_source_and_existing_destination_are_refused(tmp_path: Path) -> None:
    """Final sources cannot be promoted again, and output paths are never overwritten."""
    source = _write_provisional(tmp_path / "source", _fixture_items())
    output = tmp_path / "published" / "m4a-reviewed-1"
    plan = promotion.promote_dataset(
        source_dir=source, output_dir=output, dataset_version=output.name, apply=True
    )
    assert plan.eligible
    with pytest.raises(ValueError, match="final, sealed"):
        _plan(output, tmp_path / "second" / "m4a-reviewed-2")
    with pytest.raises(FileExistsError, match="already exists"):
        _plan(source, output)


def test_deterministic_split_and_finalized_bytes(tmp_path: Path) -> None:
    """The same reviewed input, version, and seed produce identical file bytes."""
    source = _write_provisional(tmp_path / "source", _fixture_items())
    before = _source_hashes(source)
    left = tmp_path / "left" / "m4a-reviewed-1"
    right = tmp_path / "right" / "m4a-reviewed-1"
    left_plan = promotion.promote_dataset(
        source_dir=source, output_dir=left, dataset_version=left.name, seed=17, apply=True
    )
    right_plan = promotion.promote_dataset(
        source_dir=source, output_dir=right, dataset_version=right.name, seed=17, apply=True
    )
    assert [item.id for item in left_plan.test_items] == [item.id for item in right_plan.test_items]
    left_files = {p.name: p.read_bytes() for p in left.iterdir() if p.is_file()}
    right_files = {p.name: p.read_bytes() for p in right.iterdir() if p.is_file()}
    assert left_files == right_files
    assert _source_hashes(source) == before
    manifest = json.loads((left / "manifest.json").read_text(encoding="utf-8"))
    assert EXCLUDED_ID in {record["id"] for record in manifest["exclusions"]}
    assert manifest["source_review_decision_count"] == 200
    assert manifest["source_reviewers"] == ["Reviewer"]


def test_v1_final_manifest_matches_head_golden_bytes(tmp_path: Path) -> None:
    """Schema-v1 keeps its historical native-newline manifest and seal bytes.

    Text serialization uses the platform's native newline translation, so raw-byte
    hashes differ between Windows and POSIX. These per-environment goldens preserve
    historical compatibility; they do not require cross-platform byte-identical
    dataset generation. Integrity verification continues hashing the actual bytes.
    """
    source = _write_provisional(tmp_path / "source", _fixture_items())
    output = tmp_path / "final" / "m4a-reviewed-1"
    promotion.promote_dataset(
        source_dir=source, output_dir=output, dataset_version=output.name, seed=17, apply=True
    )
    if os.linesep == "\r\n":
        expected_manifest_hash = "8708bbe032c2f9f8fc257d7cf4fd3a7cf13ad0c58b3b5d318610a27b91f9f32f"
        expected_seal_hash = "6fa475be0774d50a4e63eb9ecb9dc9c5d27aa35a61e9f3d930e6b8bbaa64b929"
    else:
        expected_manifest_hash = "433a925491d106669f39c81e717268bdc13d73340be46161ba90cbbb62b3bc3e"
        expected_seal_hash = "61198d90150347a983456e3993679590ba1fb5f766e2fe51d12c0f63e2a35245"
    assert file_sha256(output / "manifest.json") == (expected_manifest_hash)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["seal_hash"] == expected_seal_hash
    verify_finalized_manifest(output)


def test_seal_and_manifest_metadata_are_verified(tmp_path: Path) -> None:
    """The deterministic seal detects metadata edits even if data files are unchanged."""
    source = _write_provisional(tmp_path / "source", _fixture_items())
    output = tmp_path / "final" / "m4a-reviewed-1"
    promotion.promote_dataset(
        source_dir=source, output_dir=output, dataset_version=output.name, apply=True
    )
    verify_finalized_manifest(output)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dataset_version"] = "tampered"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="seal hash mismatch"):
        verify_finalized_manifest(output)


def test_tampered_final_data_file_is_detected(tmp_path: Path) -> None:
    """The final manifest detects post-publication edits to split data."""
    source = _write_provisional(tmp_path / "source", _fixture_items())
    output = tmp_path / "final" / "m4a-reviewed-1"
    promotion.promote_dataset(
        source_dir=source, output_dir=output, dataset_version=output.name, apply=True
    )
    with (output / "tuning.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("tampered\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_finalized_manifest(output)


@pytest.mark.parametrize(
    "damage", ["valid", "malformed_manifest", "missing_manifest", "missing_seal"]
)
def test_finalizer_refuses_finalized_destination_before_filtering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Finalization refuses sealed or damaged final-shaped directories without writes."""
    from docspilot.eval import generation

    source = _write_provisional(tmp_path / "source", _fixture_items())
    output = tmp_path / "final" / "m4a-reviewed-1"
    promotion.promote_dataset(
        source_dir=source, output_dir=output, dataset_version=output.name, apply=True
    )
    manifest_path = output / "manifest.json"
    if damage == "valid":
        pass
    elif damage == "malformed_manifest":
        manifest_path.write_text("{broken", encoding="utf-8")
    elif damage == "missing_manifest":
        manifest_path.unlink()
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.pop("seal_hash")
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}

    def filtering_must_not_run(*args: object, **kwargs: object) -> object:
        raise AssertionError("candidate filtering ran before destination guard")

    monkeypatch.setattr(generation, "filter_candidates", filtering_must_not_run)
    with pytest.raises(ValueError, match="new versioned destination"):
        generation.finalize_dataset(
            corpus=None,  # type: ignore[arg-type]
            dataset_dir=output,
            candidates=[],
            seed=42,
        )
    after = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    assert after == before


def test_finalizer_reaches_filtering_for_raw_candidate_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raw-candidate-only directory remains eligible for the legacy finalizer path."""
    from docspilot.eval import generation

    destination = tmp_path / "raw-run"
    destination.mkdir()
    (destination / "raw_candidates.jsonl").write_text("", encoding="utf-8")

    def reached_filter(*args: object, **kwargs: object) -> object:
        raise RuntimeError("reached-filter")

    monkeypatch.setattr(generation, "filter_candidates", reached_filter)
    monkeypatch.setattr(generation, "SentenceTransformerEmbedder", lambda *args: object())
    monkeypatch.setattr(generation, "to_bm25_passages", lambda corpus: [])
    monkeypatch.setattr(generation, "LocalBM25Searcher", lambda passages: object())
    with pytest.raises(RuntimeError, match="reached-filter"):
        generation.finalize_dataset(
            corpus=type("FixtureCorpus", (), {"sections": [], "documents": {}})(),
            dataset_dir=destination,
            candidates=[],
            seed=42,
        )
    assert (destination / "raw_candidates.jsonl").read_text(encoding="utf-8") == ""


def test_finalizer_allows_counts_only_legacy_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A counts report alone does not identify a finalized dataset."""
    from docspilot.eval import generation

    destination = tmp_path / "legacy-root"
    destination.mkdir()
    counts_path = destination / "counts.json"
    counts_path.write_text('{"total": 0}\n', encoding="utf-8")

    def reached_embedder(*args: object, **kwargs: object) -> object:
        raise RuntimeError("reached-embedder")

    monkeypatch.setattr(generation, "SentenceTransformerEmbedder", reached_embedder)
    with pytest.raises(RuntimeError, match="reached-embedder"):
        generation.finalize_dataset(
            corpus=None,  # type: ignore[arg-type]
            dataset_dir=destination,
            candidates=[],
            seed=42,
        )
    assert counts_path.read_text(encoding="utf-8") == '{"total": 0}\n'


@pytest.mark.parametrize("state", ["nonexistent", "empty"])
def test_finalizer_allows_new_or_empty_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """New and empty destinations pass the guard and reach local processing."""
    from docspilot.eval import generation

    destination = tmp_path / state
    if state == "empty":
        destination.mkdir()

    def reached_embedder(*args: object, **kwargs: object) -> object:
        raise RuntimeError("reached-embedder")

    monkeypatch.setattr(generation, "SentenceTransformerEmbedder", reached_embedder)
    with pytest.raises(RuntimeError, match="reached-embedder"):
        generation.finalize_dataset(
            corpus=None,  # type: ignore[arg-type]
            dataset_dir=destination,
            candidates=[],
            seed=42,
        )
    assert not (destination / "header.json").exists()


def test_finalizer_preserves_provisional_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prepared, reviewed directory is protected from generation finalization."""
    from docspilot.eval import generation

    destination = _write_provisional(tmp_path / "prepared", _fixture_items())
    before = _source_hashes(destination)
    monkeypatch.setattr(
        generation,
        "filter_candidates",
        lambda *args, **kwargs: pytest.fail("filtering ran before provisional guard"),
    )
    with pytest.raises(ValueError, match="new versioned destination"):
        generation.finalize_dataset(
            corpus=None,  # type: ignore[arg-type]
            dataset_dir=destination,
            candidates=[],
            seed=42,
        )
    assert _source_hashes(destination) == before


def test_finalizer_preserves_manifestless_legacy_final_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy split files remain protected even without a promotion manifest."""
    from docspilot.eval import generation

    destination = tmp_path / "legacy-final"
    destination.mkdir()
    (destination / "header.json").write_text(
        '{"schema_version":"1.0","files":{"test.jsonl":"legacy"}}',
        encoding="utf-8",
    )
    (destination / "test.jsonl").write_text("legacy test split\n", encoding="utf-8")
    before = _source_hashes(destination)
    monkeypatch.setattr(
        generation,
        "filter_candidates",
        lambda *args, **kwargs: pytest.fail("filtering ran before legacy-final guard"),
    )
    with pytest.raises(ValueError, match="new versioned destination"):
        generation.finalize_dataset(
            corpus=None,  # type: ignore[arg-type]
            dataset_dir=destination,
            candidates=[],
            seed=42,
        )
    assert _source_hashes(destination) == before


@pytest.fixture(scope="module")
def _ready_manifest_v2_artifact(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, PinnedCorpus, str]:
    """Build one fully eligible, locally grounded sealed-artifact fixture."""
    root = tmp_path_factory.mktemp("manifest-v2")
    original = _write_provisional(
        root, _fixture_items(total=201, verified_unanswerable=0, unverified_answerable=0)
    )
    converted = convert_v1_dataset(
        source_dir=original,
        output_dir=root / "converted-v2",
        timestamp=FIXTURE_TIME,
    )
    item_ids = [
        item.id
        for item in _fixture_items(total=201, verified_unanswerable=0, unverified_answerable=0)
    ]
    verification_ids: list[str] = []
    state = replay(converted / "ledger")
    for rank, item_id in enumerate(item_ids):
        if item_id == EXCLUDED_ID:
            continue
        current = state.items[item_id].snapshot
        if rank <= 40:
            snapshot = current.model_copy(
                update={
                    "category": "factual_lookup",
                    "answerability_class": "D",
                    "expected_behavior": "evidence_based_abstention",
                    "answerable": False,
                    "legacy_answerable": None,
                    "reference_answer": "",
                    "verified": False,
                    "verified_by": None,
                    "verified_at": None,
                }
            )
            state = _append_fixture_event_fast(
                converted / "ledger",
                state,
                make_revision_spec(
                    snapshot,
                    answerability_policy_version=ANSWERABILITY_POLICY_VERSION,
                    source_ref=None,
                    actor="fixture-human",
                    state=state,
                ),
            )
            verification_ids.append(item_id)
        elif rank == 41:
            snapshot = current.model_copy(
                update={
                    "category": "factual_lookup",
                    "answerability_class": "C",
                    "expected_behavior": "partial_with_uncertainty",
                    "answerable": False,
                    "legacy_answerable": None,
                    "reference_answer": "",
                    "verified": False,
                    "verified_by": None,
                    "verified_at": None,
                }
            )
            state = _append_fixture_event_fast(
                converted / "ledger",
                state,
                make_revision_spec(
                    snapshot,
                    answerability_policy_version=ANSWERABILITY_POLICY_VERSION,
                    source_ref=None,
                    actor="fixture-human",
                    state=state,
                ),
            )
            verification_ids.append(item_id)
        else:
            snapshot = current.model_copy(
                update={
                    "category": "factual_lookup",
                    "answerability_class": "A",
                    "expected_behavior": "direct_grounded_answer",
                    "answerable": True,
                    "legacy_answerable": None,
                    "verified": False,
                    "verified_by": None,
                    "verified_at": None,
                }
            )
            state = _append_fixture_event_fast(
                converted / "ledger",
                state,
                make_revision_spec(
                    snapshot,
                    answerability_policy_version=ANSWERABILITY_POLICY_VERSION,
                    source_ref=None,
                    actor="fixture-human",
                    state=state,
                ),
            )
            if rank <= 80:
                verification_ids.append(item_id)
    for item_id in verification_ids:
        state = _append_fixture_event_fast(
            converted / "ledger",
            state,
            make_verification_spec(state, item_id=item_id, actor="fixture-human"),
        )

    header = load_dataset_header(converted / "header.json")
    assert isinstance(header, DatasetHeaderV2)
    documents: dict[tuple[str, str], str] = {}
    for entry in state.items.values():
        for evidence in entry.snapshot.gold_evidence:
            documents[(evidence.source, evidence.url)] = evidence.quote
    corpus = PinnedCorpus(header.corpora, header.corpus_version, documents, ())
    converted_before = _source_tree_bytes(converted)
    original_before = _source_tree_bytes(original)
    output_dir = root / "final-v2"
    plan = promotion.plan_promotion(
        source_dir=converted,
        output_dir=output_dir,
        dataset_version=output_dir.name,
        seed=17,
    )
    assert isinstance(plan, promotion.V2PromotionPlan)
    assert plan.eligible
    staged = root / "staged-final-v2"
    staged.mkdir()
    manifest = write_staged_v2_output(plan, staged, corpus=corpus)
    assert _source_tree_bytes(converted) == converted_before
    assert _source_tree_bytes(original) == original_before
    assert not output_dir.exists()
    return converted, staged, corpus, manifest.ledger_head_hash


def test_manifest_v2_staged_artifact_is_self_contained_and_corpus_verified(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Structural replay uses copied provenance; full validation checks local corpus bytes."""
    _, staged, corpus, ledger_head = _ready_manifest_v2_artifact
    isolated = tmp_path / "isolated-final"
    shutil.copytree(staged, isolated)

    manifest = verify_staged_v2_output(isolated)
    artifact_paths = {
        path.relative_to(isolated).as_posix() for path in isolated.rglob("*") if path.is_file()
    }
    assert artifact_paths == set(manifest.files) | {"manifest.json"}
    assert not any(
        marker in relative
        for relative in artifact_paths
        for marker in (".tmp-", ".stage-", ".part", ".git/", "README.md", "src/", "tests/")
    )
    artifact_bytes = b"".join(
        (isolated / relative).read_bytes() for relative in sorted(artifact_paths)
    )
    assert str(_ready_manifest_v2_artifact[0].resolve()).encode() not in artifact_bytes
    assert b"C:\\Users\\" not in artifact_bytes
    assert b"AIza" not in artifact_bytes
    assert b"sk-" not in artifact_bytes
    assert manifest.ledger_head_hash == ledger_head
    assert manifest.ledger_event_count == 481
    assert manifest.answerability_policy_version == ANSWERABILITY_POLICY_VERSION
    assert manifest.class_counts["D"] == 40
    assert manifest.class_counts["C"] == 1
    assert manifest.candidate_count == 201
    assert manifest.candidate_accounting == {
        "candidate_total": 201,
        "included_total": 200,
        "excluded_total": 1,
    }
    assert manifest.thresholds["eligible_total_actual"] == 200
    assert manifest.verification_counts["effective_class_d"] == 40
    assert manifest.verification_counts["effective_class_c"] == 1
    assert manifest.thresholds["effectively_verified_class_d_actual"] == 40
    assert manifest.exposure.test_split_provenance == "exposed_validation"
    mandatory = next(
        exclusion for exclusion in manifest.exclusions if exclusion.item_id == EXCLUDED_ID
    )
    assert mandatory.reason_code == "mandatory_exclusion"
    assert (
        manifest.exposure.direct_count
        + manifest.exposure.section_overlap_count
        + (manifest.exposure.known_unexposed_count + manifest.exposure.unknown_count)
        == manifest.exposure.planned_test_total
    )
    assert (
        verify_staged_v2_output(isolated, corpus=corpus, require_full_evidence=True).seal_hash
        == manifest.seal_hash
    )
    with pytest.raises(ManifestV2Error, match="requires the locally pinned corpus"):
        verify_staged_v2_output(isolated, require_full_evidence=True)
    with pytest.raises(ValueError, match="Schema-v2 publication is disabled"):
        promotion.promote_dataset(
            source_dir=_ready_manifest_v2_artifact[0],
            output_dir=tmp_path / "blocked-publication",
            dataset_version="blocked-publication",
            apply=True,
        )
    assert not (tmp_path / "blocked-publication").exists()
    with pytest.raises(ValueError, match="schema-v2 artifacts"):
        load_split(isolated, "test", final=True)


def test_public_finalized_v2_loader_returns_distinct_validation_levels_and_is_read_only(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Public split access distinguishes structural from full pinned-corpus validation."""
    source, staged, corpus, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / "public-final-v2"
    shutil.copytree(staged, artifact)
    before = _source_tree_bytes(artifact)
    unavailable_source = source.with_name(f"{source.name}-temporarily-unavailable")
    source.replace(unavailable_source)
    try:
        tuning = dataset.load_finalized_v2_structural(artifact, "tuning")
        test = dataset.load_finalized_v2_structural(artifact, "test")
        full_test = dataset.load_finalized_v2_full(artifact, "test", corpus=corpus)
        dispatched = dataset.load_versioned_split(
            artifact, "tuning", final=True, validation_level="structural"
        )
        dispatched_full = dataset.load_versioned_split(
            artifact, "test", final=True, validation_level="full", corpus=corpus
        )

        assert isinstance(tuning, dataset.StructuralFinalizedV2Split)
        assert isinstance(test, dataset.StructuralFinalizedV2Split)
        assert isinstance(full_test, dataset.FullFinalizedV2Split)
        assert not isinstance(tuning, dataset.FullFinalizedV2Split)
        assert isinstance(dispatched, dataset.StructuralFinalizedV2Split)
        assert isinstance(dispatched_full, dataset.FullFinalizedV2Split)
        assert {item.split for item in tuning.items} == {"tuning"}
        assert {item.split for item in test.items} == {"test"}
        assert all(item.verified for item in test.items)
        assert tuning.manifest.thresholds["eligible_total_actual"] == 200
        assert tuning.manifest.thresholds["class_d_actual"] == 40
        assert tuning.manifest.thresholds["effectively_verified_class_d_actual"] == 40
        assert all(
            item.answerability_class != "C" or item.answerable is False for item in tuning.items
        )
        assert full_test.items == test.items
        assert _source_tree_bytes(artifact) == before
    finally:
        unavailable_source.replace(source)


@pytest.mark.parametrize(("requested", "corrupted"), [("tuning", "test"), ("test", "tuning")])
def test_public_finalized_v2_split_loader_checks_both_split_files(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
    requested: str,
    corrupted: str,
) -> None:
    """Requesting either split refuses tampering in the other split before returning items."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / f"corrupt-{requested}"
    shutil.copytree(staged, artifact)
    path = artifact / f"{corrupted}.jsonl"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(manifest_v2.ManifestV2Error, match="inventory or file hash"):
        dataset.load_finalized_v2_structural(artifact, requested)  # type: ignore[arg-type]


def test_public_full_loader_rejects_missing_or_changed_corpus(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Full validation requires the matching local corpus and never downgrades."""
    _, staged, corpus, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / "full-corpus-check"
    shutil.copytree(staged, artifact)
    with pytest.raises(ValueError, match="requires the locally pinned corpus"):
        dataset.load_versioned_split(artifact, "test", final=True, validation_level="full")

    changed = PinnedCorpus(corpus.pins, corpus.corpus_version, {}, ())
    with pytest.raises(manifest_v2.ManifestV2Error, match="content fingerprint"):
        dataset.load_finalized_v2_full(artifact, "test", corpus=changed)


@pytest.mark.parametrize("corruption", ["ledger", "provenance", "split", "symlink"])
def test_public_finalized_v2_loader_rejects_corrupted_integrity_inputs(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
    corruption: str,
) -> None:
    """Public loading delegates ledger, provenance, and split checks to Stage 3C verification."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / f"corrupt-{corruption}"
    shutil.copytree(staged, artifact)
    if corruption == "symlink":
        target = artifact / "outside-target.json"
        target.write_bytes(b"outside")
        path = artifact / "linked.json"
        try:
            path.symlink_to(target)
        except OSError as error:
            pytest.skip(f"Symlink creation is unavailable on this Windows host: {error}")
    elif corruption == "ledger":
        path = artifact / "ledger" / "events" / "00000001.json"
    elif corruption == "provenance":
        path = artifact / "provenance" / "conversion-source-v1" / "header.json"
    else:
        path = artifact / "test.jsonl"
    if corruption != "symlink":
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(manifest_v2.ManifestV2Error):
        dataset.load_finalized_v2_structural(artifact, "tuning")


def test_public_finalized_v2_loader_rejects_manifest_and_inventory_failures(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Public loading refuses missing, malformed, unsupported, unsealed, and extra payloads."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    for corruption in (
        "missing_manifest",
        "malformed_manifest",
        "unsupported_manifest",
        "invalid_seal",
        "extra_payload",
    ):
        artifact = tmp_path / corruption
        shutil.copytree(staged, artifact)
        manifest_path = artifact / "manifest.json"
        if corruption == "missing_manifest":
            manifest_path.unlink()
        elif corruption == "malformed_manifest":
            manifest_path.write_bytes(b"{")
        elif corruption == "unsupported_manifest":
            value = json.loads(manifest_path.read_bytes())
            value["manifest_version"] = "9.9"
            manifest_path.write_text(json.dumps(value), encoding="utf-8")
        elif corruption == "invalid_seal":
            value = json.loads(manifest_path.read_bytes())
            value["seal_hash"] = "0" * 64
            manifest_path.write_text(json.dumps(value), encoding="utf-8")
        else:
            (artifact / "extra.json").write_bytes(b"{}\n")
        with pytest.raises(manifest_v2.ManifestV2Error):
            dataset.load_finalized_v2_structural(artifact, "tuning")


def test_public_v2_loader_hashes_the_exact_bytes_it_parses(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A post-verification byte change is rejected before any split item is returned."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / "snapshot-race"
    shutil.copytree(staged, artifact)
    test_path = artifact / "test.jsonl"
    original_read_bytes = Path.read_bytes
    read_count = 0

    def changed_snapshot(path: Path) -> bytes:
        nonlocal read_count
        data = original_read_bytes(path)
        if path == test_path:
            read_count += 1
            if read_count > 1:
                return data + b" "
        return data

    monkeypatch.setattr(Path, "read_bytes", changed_snapshot)
    with pytest.raises(manifest_v2.ManifestV2Error, match="changed between inventory and parsing"):
        dataset.load_finalized_v2_structural(artifact, "test")


def _rewrite_public_fixture_manifest(artifact: Path, manifest: dict[str, Any]) -> None:
    """Refresh payload hashes and the seal after a deliberate fixture mutation."""
    manifest["files"] = {
        name: digest
        for name, (_, digest) in sorted(
            manifest_v2._inventory(artifact, ignore_manifest=True).items()
        )
    }
    manifest["seal_hash"] = calculate_manifest_v2_seal(manifest)
    (artifact / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _append_public_fixture_revision(
    artifact: Path,
    item_id: str,
    *,
    updates: dict[str, Any],
    verify_again: bool = False,
) -> Any:
    """Append a coherent test-only revision and optionally verify that occurrence."""
    state = replay(artifact / "ledger")
    current = state.items[item_id]
    snapshot = current.snapshot.model_copy(
        update={
            **updates,
            "verified": False,
            "verified_by": None,
            "verified_at": None,
        }
    )
    state = _append_fixture_event_fast(
        artifact / "ledger",
        state,
        make_revision_spec(
            snapshot,
            answerability_policy_version=current.answerability_policy_version,
            source_ref=None,
            actor="fixture-human",
            state=state,
        ),
    )
    if verify_again:
        state = _append_fixture_event_fast(
            artifact / "ledger",
            state,
            make_verification_spec(state, item_id=item_id, actor="fixture-human"),
        )
    return state


def _refresh_public_fixture_after_ledger_change(
    artifact: Path,
    state: Any,
    *,
    dropped_ids: set[str] | None = None,
    added_ids: set[str] | None = None,
    removed_exclusion_ids: set[str] | None = None,
    split_overrides: dict[str, str] | None = None,
) -> None:
    """Project replay into both splits and rebuild internally consistent test metadata."""
    dropped = dropped_ids or set()
    added = added_ids or set()
    removed_exclusions = removed_exclusion_ids or set()
    overrides = split_overrides or {}
    original: dict[str, tuple[DatasetItemV2, str]] = {}
    for split in ("tuning", "test"):
        for item in manifest_v2._read_v2_jsonl(artifact / f"{split}.jsonl"):
            original[item.id] = (item, split)
    for item_id in added:
        original[item_id] = (state.items[item_id].snapshot, "tuning")

    projected: dict[str, list[DatasetItemV2]] = {"tuning": [], "test": []}
    for item_id, (_previous, original_split) in original.items():
        if item_id in dropped:
            continue
        split = overrides.get(item_id, original_split)
        entry = state.items[item_id]
        verification_event = manifest_v2._current_verification_event(state, item_id, entry)
        verified_at = (
            datetime.fromisoformat(verification_event.timestamp_utc.replace("Z", "+00:00"))
            if verification_event is not None
            else None
        )
        projected[split].append(
            entry.snapshot.model_copy(
                update={
                    "split": split,
                    "verified": entry.effective_verified,
                    "verified_by": verification_event.actor if verification_event else None,
                    "verified_at": verified_at,
                }
            )
        )

    for split in ("tuning", "test"):
        manifest_v2._write_jsonl(artifact / f"{split}.jsonl", projected[split])
    all_items = [*projected["tuning"], *projected["test"]]
    (artifact / "counts.json").write_text(
        json.dumps(manifest_v2.count_v2_items(all_items), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    header = load_dataset_header(artifact / "header.json")
    assert isinstance(header, DatasetHeaderV2)
    header = header.model_copy(
        update={
            "files": {
                "tuning.jsonl": file_sha256(artifact / "tuning.jsonl"),
                "test.jsonl": file_sha256(artifact / "test.jsonl"),
            }
        }
    )
    (artifact / "header.json").write_text(header.model_dump_json(indent=2) + "\n", encoding="utf-8")

    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    exclusions = [
        item for item in manifest["exclusions"] if item["item_id"] not in removed_exclusions
    ]
    for item_id in sorted(dropped):
        exclusions.append(
            {
                "item_id": item_id,
                "reason_code": "rejected",
                "reason": "Candidate is rejected in validated ledger replay.",
            }
        )
    manifest["exclusions"] = sorted(exclusions, key=lambda item: item["item_id"])
    manifest["tuning_ids"] = sorted(item.id for item in projected["tuning"])
    manifest["test_ids"] = sorted(item.id for item in projected["test"])
    manifest["candidate_count"] = len(state.items)
    manifest["candidate_accounting"] = {
        "candidate_total": len(state.items),
        "included_total": len(all_items),
        "excluded_total": len(exclusions),
    }
    manifest["current_revisions"] = [
        {
            "item_id": item_id,
            "revision_hash": entry.revision_hash,
            "revision_event_hash": entry.revision_event_hash,
            "answerability_policy_version": entry.answerability_policy_version,
            "status": entry.status,
            "effective_verified": entry.effective_verified,
        }
        for item_id, entry in sorted(state.items.items())
    ]
    category_counts = {category: 0 for category in dataset.V2_CATEGORIES}
    class_counts = {answerability_class: 0 for answerability_class in dataset.CLASSES_V2}
    source_counts: dict[str, int] = {}
    for item in all_items:
        category_counts[item.category] += 1
        class_counts[item.answerability_class] += 1
        source_counts[item.source] = source_counts.get(item.source, 0) + 1
    manifest["category_counts"] = category_counts
    manifest["class_counts"] = class_counts
    manifest["source_counts"] = dict(sorted(source_counts.items()))
    effective_total = sum(state.items[item.id].effective_verified for item in all_items)
    class_d = sum(item.answerability_class == "D" for item in all_items)
    effective_d = sum(
        item.answerability_class == "D" and state.items[item.id].effective_verified
        for item in all_items
    )
    effective_test = sum(state.items[item.id].effective_verified for item in projected["test"])
    manifest["verification_counts"] = {
        "effective_total": effective_total,
        "effective_class_d": effective_d,
        "test_effectively_verified": effective_test,
        **{
            f"effective_class_{answerability_class.lower()}": sum(
                item.answerability_class == answerability_class
                and state.items[item.id].effective_verified
                for item in all_items
            )
            for answerability_class in "ABCDEF"
        },
    }
    manifest["thresholds"].update(
        {
            "eligible_total_actual": len(all_items),
            "effectively_verified_actual": effective_total,
            "class_d_actual": class_d,
            "effectively_verified_class_d_actual": effective_d,
            "test_effectively_verified_actual": effective_test,
            "test_total_actual": len(projected["test"]),
        }
    )
    actual_fraction = len(projected["test"]) / len(all_items)
    target_size = manifest_v2.section_split_target_size(
        all_items, test_fraction=header.test_fraction
    )
    manifest["split"].update(
        {
            "target_size": target_size,
            "actual_size": len(projected["test"]),
            "actual_fraction": actual_fraction,
            "deviation": len(projected["test"]) - target_size,
        }
    )
    manifest["exposure"] = manifest_v2._exposure_metadata(projected, state)
    manifest["ledger_event_count"] = len(state.events)
    manifest["ledger_head_hash"] = state.head_hash
    _rewrite_public_fixture_manifest(artifact, manifest)


@pytest.mark.parametrize(
    ("downgrade", "header_is_v1"),
    [("header", True), ("manifest_schema", False), ("manifest_version", False), ("combined", True)],
)
def test_public_v1_paths_refuse_downgraded_v2_markers_before_record_reads(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
    monkeypatch: pytest.MonkeyPatch,
    downgrade: str,
    header_is_v1: bool,
) -> None:
    """Both v1 entry points refuse downgraded metadata while v2 markers remain present."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / f"downgrade-{downgrade}"
    shutil.copytree(staged, artifact)
    if downgrade in {"header", "combined"}:
        header_path = artifact / "header.json"
        header = json.loads(header_path.read_bytes())
        header["schema_version"] = "1.0"
        header_path.write_text(json.dumps(header), encoding="utf-8")
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if downgrade in {"manifest_schema", "combined"}:
        manifest["schema_version"] = "1.0"
    if downgrade in {"manifest_version", "combined"}:
        manifest["manifest_version"] = "1.0"
    _rewrite_public_fixture_manifest(artifact, manifest)
    monkeypatch.setattr(
        dataset,
        "load_jsonl",
        lambda *args, **kwargs: pytest.fail("downgraded v2 data reached the v1 record loader"),
    )

    with pytest.raises(ValueError, match="schema-v2 artifacts"):
        dataset.load_split(artifact, "tuning", final=True, allow_unsealed_legacy=True)
    with pytest.raises(ValueError):
        dataset.load_versioned_split(artifact, "tuning", final=header_is_v1)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("unsupported_header_schema", "Schema-v2 header is invalid"),
        ("identity_mismatch", "header and manifest identity do not match"),
        ("manifest_schema_downgrade", "Schema-v2 manifest shape is invalid"),
        ("manifest_version_downgrade", "Schema-v2 manifest shape is invalid"),
    ],
)
def test_public_loader_rejects_header_and_manifest_identity_failures(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
    mutation: str,
    message: str,
) -> None:
    """Resealed metadata mutations reach the intended public-loader identity check."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / mutation
    shutil.copytree(staged, artifact)
    if mutation in {"unsupported_header_schema", "identity_mismatch"}:
        header_path = artifact / "header.json"
        header = json.loads(header_path.read_bytes())
        header[
            "schema_version" if mutation == "unsupported_header_schema" else "dataset_version"
        ] = "9.9" if mutation == "unsupported_header_schema" else "different-dataset-version"
        header_path.write_text(json.dumps(header), encoding="utf-8")
    manifest = json.loads((artifact / "manifest.json").read_bytes())
    if mutation == "manifest_schema_downgrade":
        manifest["schema_version"] = "1.0"
    elif mutation == "manifest_version_downgrade":
        manifest["manifest_version"] = "1.0"
    _rewrite_public_fixture_manifest(artifact, manifest)
    with pytest.raises(manifest_v2.ManifestV2Error, match=message):
        dataset.load_finalized_v2_structural(artifact, "tuning")


def test_public_loader_rejects_mandatory_candidate_in_final_split(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Membership, split hash, and seal agree, but the mandatory candidate remains forbidden."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / "mandatory-included"
    shutil.copytree(staged, artifact)
    state = _append_public_fixture_revision(
        artifact,
        EXCLUDED_ID,
        updates={
            "category": "factual_lookup",
            "answerability_class": "D",
            "expected_behavior": "evidence_based_abstention",
            "answerable": False,
            "legacy_answerable": None,
            "reference_answer": "",
        },
    )
    _refresh_public_fixture_after_ledger_change(
        artifact,
        state,
        added_ids={EXCLUDED_ID},
        removed_exclusion_ids={EXCLUDED_ID},
    )
    with pytest.raises(manifest_v2.ManifestV2Error, match="Mandatory excluded candidate"):
        dataset.load_finalized_v2_structural(artifact, "tuning")


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("eligible_total", "promotion thresholds"),
        ("verified_total", "promotion thresholds"),
        ("class_d", "promotion thresholds"),
        ("verified_class_d", "promotion thresholds"),
    ],
)
def test_public_loader_rejects_actual_below_minimum_artifacts(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
    failure: str,
    message: str,
) -> None:
    """Replay-consistent below-minimum artifacts are refused after hashes and seal are updated."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / f"below-{failure}"
    shutil.copytree(staged, artifact)
    state = replay(artifact / "ledger")
    locations = {
        item.id: split
        for split in ("tuning", "test")
        for item in manifest_v2._read_v2_jsonl(artifact / f"{split}.jsonl")
    }
    dropped_ids: set[str] = set()
    if failure == "eligible_total":
        item_id = next(
            item_id
            for item_id, entry in state.items.items()
            if item_id != EXCLUDED_ID
            and locations.get(item_id) == "tuning"
            and entry.status == "resolved"
            and entry.snapshot.answerability_class == "A"
        )
        state = _append_fixture_event_fast(
            artifact / "ledger",
            state,
            make_rejection_spec(state, item_id=item_id, actor="fixture-human"),
        )
        dropped_ids.add(item_id)
    elif failure == "verified_total":
        item_ids = [
            item_id
            for item_id, entry in state.items.items()
            if entry.effective_verified and entry.snapshot.answerability_class == "A"
        ][:21]
        assert len(item_ids) == 21, "fixture needs 21 verified Class A items"
        for item_id in item_ids:
            current = state.items[item_id]
            state = _append_fixture_event_fast(
                artifact / "ledger",
                state,
                make_revision_spec(
                    current.snapshot.model_copy(
                        update={"question": current.snapshot.question + " Updated."}
                    ),
                    answerability_policy_version=current.answerability_policy_version,
                    source_ref=None,
                    actor="fixture-human",
                    state=state,
                ),
            )
    else:
        item_id = next(
            item_id
            for item_id, entry in state.items.items()
            if locations.get(item_id) == "tuning"
            and entry.effective_verified
            and entry.snapshot.answerability_class == "D"
        )
        current = state.items[item_id]
        updates: dict[str, Any]
        if failure == "class_d":
            updates = {
                "answerability_class": "B",
                "expected_behavior": "grounded_negative",
                "answerable": True,
                "reference_answer": "The documented behavior explicitly rules this out.",
            }
        else:
            updates = {"question": current.snapshot.question + " Updated."}
        state = _append_fixture_event_fast(
            artifact / "ledger",
            state,
            make_revision_spec(
                current.snapshot.model_copy(
                    update={**updates, "verified": False, "verified_by": None, "verified_at": None}
                ),
                answerability_policy_version=current.answerability_policy_version,
                source_ref=None,
                actor="fixture-human",
                state=state,
            ),
        )
    _refresh_public_fixture_after_ledger_change(artifact, state, dropped_ids=dropped_ids)
    refreshed = json.loads((artifact / "manifest.json").read_bytes())
    if failure == "eligible_total":
        assert refreshed["thresholds"]["eligible_total_actual"] == 199
    elif failure == "verified_total":
        assert refreshed["thresholds"]["effectively_verified_actual"] == 59
        assert (
            refreshed["thresholds"]["test_effectively_verified_actual"]
            < refreshed["thresholds"]["test_total_actual"]
        )
    elif failure == "class_d":
        assert refreshed["thresholds"]["class_d_actual"] == 39
        assert refreshed["thresholds"]["effectively_verified_class_d_actual"] == 39
    else:
        assert refreshed["thresholds"]["class_d_actual"] == 40
        assert refreshed["thresholds"]["effectively_verified_class_d_actual"] == 39
    with pytest.raises(manifest_v2.ManifestV2Error, match=message):
        dataset.load_finalized_v2_structural(artifact, "tuning")


def test_public_loader_accepts_exact_effective_verification_minimum(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """A replay-consistent artifact with 60 effective verifications and verified test passes."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / "exact-verification-minimum"
    shutil.copytree(staged, artifact)
    state = replay(artifact / "ledger")
    included_ids = {
        item.id
        for split in ("tuning", "test")
        for item in manifest_v2._read_v2_jsonl(artifact / f"{split}.jsonl")
    }
    verified_d = [
        item_id
        for item_id, entry in state.items.items()
        if item_id in included_ids
        and entry.effective_verified
        and entry.snapshot.answerability_class == "D"
    ]
    verified_a = [
        item_id
        for item_id, entry in state.items.items()
        if item_id in included_ids
        and entry.effective_verified
        and entry.snapshot.answerability_class == "A"
    ]
    assert len(verified_d) == 40
    assert len(verified_a) >= 20
    test_ids = set([*verified_d, *verified_a[:20]])
    split_overrides = {
        item_id: "test" if item_id in test_ids else "tuning" for item_id in included_ids
    }
    for item_id in sorted(included_ids - test_ids):
        if not state.items[item_id].effective_verified:
            continue
        current = state.items[item_id]
        state = _append_fixture_event_fast(
            artifact / "ledger",
            state,
            make_revision_spec(
                current.snapshot.model_copy(
                    update={"question": current.snapshot.question + " Updated."}
                ),
                answerability_policy_version=current.answerability_policy_version,
                source_ref=None,
                actor="fixture-human",
                state=state,
            ),
        )
    _refresh_public_fixture_after_ledger_change(artifact, state, split_overrides=split_overrides)
    manifest = json.loads((artifact / "manifest.json").read_bytes())
    assert manifest["thresholds"]["effectively_verified_actual"] == 60
    assert (
        manifest["thresholds"]["test_effectively_verified_actual"]
        == manifest["thresholds"]["test_total_actual"]
    )
    assert dataset.load_finalized_v2_structural(artifact, "test").items


def test_public_loader_rejects_test_item_without_effective_verification(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """A replay-consistent unverified test revision fails the test-membership gate."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / "unverified-test"
    shutil.copytree(staged, artifact)
    test_items = manifest_v2._read_v2_jsonl(artifact / "test.jsonl")
    target = test_items[0]
    state = _append_public_fixture_revision(
        artifact,
        target.id,
        updates={"question": target.question + " Changed after verification."},
    )
    _refresh_public_fixture_after_ledger_change(artifact, state)
    with pytest.raises(manifest_v2.ManifestV2Error, match="promotion thresholds"):
        dataset.load_finalized_v2_structural(artifact, "test")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("count", "Exposure counts disagree"),
        ("deduplicated_count", "Exposure counts disagree"),
        ("overlap", "Exposure partitions must be disjoint"),
        ("membership", "Exposure groups do not match explicit source and overlap evidence"),
    ],
)
def test_public_loader_rejects_inconsistent_exposure_accounting(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
    damage: str,
    message: str,
) -> None:
    """Resealed exposure count, deduplication, partition, and membership errors are refused."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / "invalid-exposure-counts"
    shutil.copytree(staged, artifact)
    manifest = json.loads((artifact / "manifest.json").read_bytes())
    exposure = manifest["exposure"]
    if damage == "count":
        exposure["unknown_count"] += 1
    elif damage == "deduplicated_count":
        exposure["unique_exposed_count"] += 1
    elif damage == "overlap":
        item_id = exposure["unknown_ids"][0]
        exposure["direct_ids"] = sorted([*exposure["direct_ids"], item_id])
        exposure["direct_count"] += 1
        exposure["unique_exposed_count"] += 1
    else:
        item_id = exposure["unknown_ids"].pop()
        exposure["direct_ids"] = sorted([*exposure["direct_ids"], item_id])
        exposure["direct_count"] += 1
        exposure["unknown_count"] -= 1
        exposure["unique_exposed_count"] += 1
    _rewrite_public_fixture_manifest(artifact, manifest)
    with pytest.raises(manifest_v2.ManifestV2Error, match=message):
        dataset.load_finalized_v2_structural(artifact, "test")


def test_public_loader_rejects_resealed_connected_section_leakage(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """A replay-consistent test revision sharing a tuning evidence section is refused."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / "public-section-leak"
    shutil.copytree(staged, artifact)
    tuning = manifest_v2._read_v2_jsonl(artifact / "tuning.jsonl")
    test = manifest_v2._read_v2_jsonl(artifact / "test.jsonl")
    target = test[0]
    state = _append_public_fixture_revision(
        artifact,
        target.id,
        updates={"gold_evidence": tuning[0].gold_evidence},
        verify_again=True,
    )
    _refresh_public_fixture_after_ledger_change(artifact, state)
    with pytest.raises(manifest_v2.ManifestV2Error, match="leaks a connected evidence section"):
        dataset.load_finalized_v2_structural(artifact, "test")


@pytest.mark.parametrize("damage", ["invalid_quote", "outside_index"])
def test_public_full_loader_rejects_invalid_indexed_evidence(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
    damage: str,
) -> None:
    """Full loading refuses replay-consistent evidence errors instead of downgrading."""
    _, staged, corpus, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / f"invalid-evidence-{damage}"
    shutil.copytree(staged, artifact)
    test = manifest_v2._read_v2_jsonl(artifact / "test.jsonl")
    target = test[0]
    evidence = target.gold_evidence[0]
    changed_evidence = (
        evidence.model_copy(update={"quote": "This quote is absent from the indexed page."})
        if damage == "invalid_quote"
        else evidence.model_copy(update={"url": "https://docs.example/not-indexed"})
    )
    state = _append_public_fixture_revision(
        artifact,
        target.id,
        updates={"gold_evidence": [changed_evidence, *target.gold_evidence[1:]]},
        verify_again=True,
    )
    _refresh_public_fixture_after_ledger_change(artifact, state)
    assert dataset.load_finalized_v2_structural(artifact, "test").items
    expected = (
        "Evidence quote does not resolve"
        if damage == "invalid_quote"
        else "outside the indexed pinned corpus"
    )
    with pytest.raises(manifest_v2.ManifestV2Error, match=expected):
        dataset.load_finalized_v2_full(artifact, "test", corpus=corpus)


def test_manifest_v2_writer_emits_identical_complete_artifact_bytes(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Staging directory names do not enter deterministic finalized artifact bytes."""
    source, _, corpus, _ = _ready_manifest_v2_artifact
    output = tmp_path / "fixture-final-v2"
    plan = promotion.plan_promotion(
        source_dir=source,
        output_dir=output,
        dataset_version=output.name,
        seed=17,
    )
    assert isinstance(plan, promotion.V2PromotionPlan)
    assert plan.eligible
    left = tmp_path / "stage-left"
    right = tmp_path / "stage-right"
    left.mkdir()
    right.mkdir()
    write_staged_v2_output(plan, left, corpus=corpus)
    write_staged_v2_output(plan, right, corpus=corpus)
    assert _source_tree_bytes(left) == _source_tree_bytes(right)


def test_manifest_v2_rejects_resealed_semantic_verification_tamper(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Recomputed ordinary hashes and seal cannot make a forged stored verify flag valid."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    tampered = tmp_path / "tampered-final"
    shutil.copytree(staged, tampered)
    test_path = tampered / "test.jsonl"
    records = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines()]
    records[0]["verified"] = False
    records[0]["verified_by"] = None
    records[0]["verified_at"] = None
    test_path.write_text(
        "".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n" for record in records
        ),
        encoding="utf-8",
    )
    header_path = tampered / "header.json"
    header = json.loads(header_path.read_text(encoding="utf-8"))
    header["files"]["test.jsonl"] = file_sha256(test_path)
    header_path.write_text(json.dumps(header, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    manifest_path = tampered / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = {
        path.relative_to(tampered).as_posix(): file_sha256(path)
        for path in sorted(tampered.rglob("*"))
        if path.is_file() and path != manifest_path
    }
    manifest["seal_hash"] = calculate_manifest_v2_seal(manifest)
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )

    with pytest.raises(ManifestV2Error, match="Stored verification flag contradicts replay"):
        verify_staged_v2_output(tampered)
    with pytest.raises(ManifestV2Error, match="Stored verification flag contradicts replay"):
        dataset.load_finalized_v2_structural(tampered, "test")


def test_manifest_v2_rejects_ledger_truncation_and_unlisted_payload(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Truncated event history and files outside the sealed inventory both fail closed."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    truncated = tmp_path / "truncated-final"
    shutil.copytree(staged, truncated)
    event_files = sorted((truncated / "ledger" / "events").glob("*.json"))
    event_files[-1].unlink()
    with pytest.raises(ManifestV2Error):
        verify_staged_v2_output(truncated)
    with pytest.raises(ManifestV2Error):
        dataset.load_finalized_v2_structural(truncated, "tuning")

    extra = tmp_path / "extra-final"
    shutil.copytree(staged, extra)
    (extra / "unlisted.txt").write_text("not sealed\n", encoding="utf-8")
    with pytest.raises(ManifestV2Error, match="inventory or file hash mismatch"):
        verify_staged_v2_output(extra)
    with pytest.raises(ManifestV2Error, match="inventory or file hash mismatch"):
        dataset.load_finalized_v2_structural(extra, "test")

    missing = tmp_path / "missing-payload-final"
    shutil.copytree(staged, missing)
    (missing / "tuning.jsonl").unlink()
    with pytest.raises(ManifestV2Error, match="inventory or file hash mismatch"):
        verify_staged_v2_output(missing)
    with pytest.raises(ManifestV2Error, match="inventory or file hash mismatch"):
        dataset.load_finalized_v2_structural(missing, "test")


def test_manifest_v2_rejects_duplicate_id_across_splits_after_reseal(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Recomputing file hashes cannot make a duplicate split member valid."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    duplicate = tmp_path / "duplicate-id-final"
    shutil.copytree(staged, duplicate)
    tuning_path = duplicate / "tuning.jsonl"
    test_path = duplicate / "test.jsonl"
    tuning_lines = tuning_path.read_text(encoding="utf-8").splitlines()
    tuning_lines.append(test_path.read_text(encoding="utf-8").splitlines()[0])
    tuning_path.write_text("\n".join(tuning_lines) + "\n", encoding="utf-8")
    header_path = duplicate / "header.json"
    header = json.loads(header_path.read_text(encoding="utf-8"))
    header["files"]["tuning.jsonl"] = file_sha256(tuning_path)
    header_path.write_text(json.dumps(header, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    manifest_path = duplicate / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["tuning.jsonl"] = file_sha256(tuning_path)
    manifest["files"]["header.json"] = file_sha256(header_path)
    manifest["seal_hash"] = calculate_manifest_v2_seal(manifest)
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(ManifestV2Error, match="duplicate IDs or overlap"):
        verify_staged_v2_output(duplicate)
    with pytest.raises(ManifestV2Error, match="duplicate IDs or overlap"):
        dataset.load_finalized_v2_structural(duplicate, "tuning")


def test_manifest_v2_section_validator_rejects_cross_split_evidence_leak(
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """The final-artifact validator rejects a shared evidence section in both splits."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    tuning = manifest_v2._read_v2_jsonl(staged / "tuning.jsonl")
    test = manifest_v2._read_v2_jsonl(staged / "test.jsonl")
    leaked_test_item = test[0].model_copy(update={"gold_evidence": tuning[0].gold_evidence})
    with pytest.raises(ManifestV2Error, match="leaks a connected evidence section"):
        manifest_v2._verify_section_isolation([tuning[0]], [leaked_test_item])


def test_manifest_v2_exposure_events_coexist_and_deduplicate_without_verification(
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Historical and pilot exposure coexist without changing verification."""
    from dataclasses import replace

    from docspilot.eval.review_v2 import _converted_state

    source, staged, _, _ = _ready_manifest_v2_artifact
    _, _, state = _converted_state(source)
    test_items = manifest_v2._read_v2_jsonl(staged / "test.jsonl")
    direct_item, overlap_item, unknown_item = test_items[:3]
    pilot_tuning_id = next(
        item_id
        for item_id, entry in state.items.items()
        if item_id not in {item.id for item in test_items} and entry.snapshot.gold_evidence
    )
    direct_entry = state.items[direct_item.id]
    assert direct_entry.source_ref is not None
    historical_test_ref = direct_entry.source_ref.model_copy(
        update={"source_file_name": "test.jsonl"}
    )
    entries = dict(state.items)
    entries[direct_item.id] = replace(direct_entry, source_ref=historical_test_ref)
    state_with_historical_test = replace(state, items=entries)
    overlap_item = overlap_item.model_copy(
        update={"gold_evidence": state.items[pilot_tuning_id].snapshot.gold_evidence}
    )
    prior_effective = sum(entry.effective_verified for entry in state.items.values())

    exposure = manifest_v2._exposure_metadata(
        {"tuning": [], "test": [direct_item, overlap_item, unknown_item]},
        state_with_historical_test,
        pilot_exposed_ids=frozenset({direct_item.id, pilot_tuning_id}),
    )
    assert exposure["historical_test_split_event"]["record_available"] is True
    assert exposure["pilot_event"]["record_available"] is True
    assert exposure["direct_ids"] == [direct_item.id]
    assert exposure["section_overlap_risk_ids"] == [overlap_item.id]
    assert exposure["unknown_ids"] == [unknown_item.id]
    assert exposure["known_unexposed_ids"] == []
    assert exposure["direct_count"] == 1
    assert exposure["section_overlap_count"] == 1
    assert exposure["unique_exposed_count"] == 2
    assert exposure["planned_test_total"] == 3
    assert sum(entry.effective_verified for entry in state.items.values()) == prior_effective

    sealed = json.loads((staged / "manifest.json").read_text(encoding="utf-8"))
    changed = json.loads(json.dumps(sealed))
    changed["exposure"] = exposure
    assert calculate_manifest_v2_seal(changed) != sealed["seal_hash"]


def test_manifest_v2_full_evidence_checks_content_and_class_d_does_not_need_quote(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Pin identity is not content identity; class-D abstention needs no answer quote."""
    _, staged, corpus, _ = _ready_manifest_v2_artifact
    verify_staged_v2_output(staged)
    test_items = manifest_v2._read_v2_jsonl(staged / "test.jsonl")
    class_d = next(item for item in test_items if item.answerability_class == "D")
    manifest_v2._validate_evidence([class_d.model_copy(update={"gold_evidence": []})], corpus)

    changed_documents = dict(corpus.documents)
    first_key = next(iter(changed_documents))
    changed_documents[first_key] += " altered content"
    changed_corpus = PinnedCorpus(
        corpus.pins, corpus.corpus_version, changed_documents, corpus.sections
    )
    changed_pins = dict(corpus.pins)
    changed_pins["fastapi"] = changed_pins["fastapi"].model_copy(update={"commit": "b" * 40})
    pin_mismatch_corpus = PinnedCorpus(
        changed_pins, corpus.corpus_version, corpus.documents, corpus.sections
    )
    with pytest.raises(ManifestV2Error, match="pins or corpus version"):
        verify_staged_v2_output(staged, corpus=pin_mismatch_corpus)
    with pytest.raises(ManifestV2Error, match="pins or corpus version"):
        dataset.load_finalized_v2_full(staged, "test", corpus=pin_mismatch_corpus)
    with pytest.raises(ManifestV2Error, match="Indexed corpus content fingerprint mismatch"):
        verify_staged_v2_output(staged, corpus=changed_corpus, require_full_evidence=True)
    with pytest.raises(ManifestV2Error, match="Indexed corpus content fingerprint mismatch"):
        dataset.load_finalized_v2_full(staged, "test", corpus=changed_corpus)

    missing_quote = class_d.model_copy(
        update={
            "gold_evidence": [
                class_d.gold_evidence[0].model_copy(update={"quote": "not in the pinned page"})
            ]
        }
    )
    with pytest.raises(ManifestV2Error, match="Evidence quote does not resolve"):
        manifest_v2._validate_evidence([missing_quote], corpus)

    outside_index = class_d.model_copy(
        update={
            "gold_evidence": [
                class_d.gold_evidence[0].model_copy(
                    update={"url": "https://docs.example/not-in-the-index"}
                )
            ]
        }
    )
    with pytest.raises(ManifestV2Error, match="outside the indexed pinned corpus"):
        manifest_v2._validate_evidence([outside_index], corpus)


def test_manifest_v2_writer_refuses_source_changed_after_plan(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """A source fingerprint change between planning and staging leaves no output files."""
    source = tmp_path / "mutable-source"
    shutil.copytree(_ready_manifest_v2_artifact[0], source)
    output = tmp_path / "not-published"
    plan = promotion.plan_promotion(
        source_dir=source,
        output_dir=output,
        dataset_version=output.name,
        seed=17,
    )
    assert isinstance(plan, promotion.V2PromotionPlan)
    staging = tmp_path / "owned-stage"
    staging.mkdir()
    with (source / "review_decisions.jsonl").open("ab") as decisions:
        decisions.write(b"\n")
    with pytest.raises(ManifestV2Error, match="source changed after planning"):
        write_staged_v2_output(plan, staging, corpus=_ready_manifest_v2_artifact[2])
    assert list(staging.iterdir()) == []
    assert not output.exists()


def test_manifest_v2_rejects_duplicate_manifest_json_keys(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Duplicate object keys are rejected before seal or model interpretation."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    duplicate = tmp_path / "duplicate-key-final"
    shutil.copytree(staged, duplicate)
    manifest_path = duplicate / "manifest.json"
    raw = manifest_path.read_text(encoding="utf-8")
    raw = raw.replace(
        '"manifest_version": "2.0",',
        '"manifest_version": "2.0",\n  "manifest_version": "2.0",',
        1,
    )
    manifest_path.write_text(raw, encoding="utf-8")
    with pytest.raises(ManifestV2Error, match="Duplicate JSON key"):
        verify_staged_v2_output(duplicate)


def test_manifest_v2_canonical_seal_is_deterministic() -> None:
    """Canonical hashes ignore object insertion order and change with material content."""
    left = {"manifest_version": "2.0", "files": {"test.jsonl": "a" * 64}}
    right = {"files": {"test.jsonl": "a" * 64}, "manifest_version": "2.0"}
    assert canonical_fingerprint(left) == canonical_fingerprint(right)
    assert calculate_manifest_v2_seal(left) == calculate_manifest_v2_seal(right)
    right["files"]["test.jsonl"] = "b" * 64
    assert calculate_manifest_v2_seal(left) != calculate_manifest_v2_seal(right)


def test_manifest_v2_rejects_stale_revision_occurrence_after_reseal(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """A newly sealed but stale occurrence commitment cannot override ledger replay."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    tampered = tmp_path / "stale-occurrence-final"
    shutil.copytree(staged, tampered)
    manifest_path = tampered / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["current_revisions"][0]["revision_event_hash"] = "0" * 64
    manifest["seal_hash"] = calculate_manifest_v2_seal(manifest)
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(ManifestV2Error, match="Current revision commitment mismatch"):
        verify_staged_v2_output(tampered)
    with pytest.raises(ManifestV2Error, match="Current revision commitment mismatch"):
        dataset.load_finalized_v2_structural(tampered, "test")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("ledger_head_hash", "not-a-hash", "manifest shape is invalid"),
        ("manifest_version", "3.0", "manifest shape is invalid"),
    ],
)
def test_manifest_v2_rejects_malformed_hash_and_unsupported_manifest_version(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
    field: str,
    value: str,
    message: str,
) -> None:
    """Malformed digests and unsupported manifest format versions fail even after resealing."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    tampered = tmp_path / f"invalid-{field}"
    shutil.copytree(staged, tampered)
    manifest_path = tampered / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[field] = value
    manifest["seal_hash"] = calculate_manifest_v2_seal(manifest)
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(ManifestV2Error, match=message):
        verify_staged_v2_output(tampered)


def test_manifest_v2_rejects_mandatory_reason_and_resealed_threshold_tampering(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Exclusion reasons and threshold accounting are recomputed, not trusted from the seal."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    tampered = tmp_path / "mandatory-reason"
    shutil.copytree(staged, tampered)
    manifest_path = tampered / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mandatory = next(item for item in manifest["exclusions"] if item["item_id"] == EXCLUDED_ID)
    mandatory["reason"] = "changed reason"
    manifest["seal_hash"] = calculate_manifest_v2_seal(manifest)
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(ManifestV2Error, match="Mandatory exclusion reason"):
        verify_staged_v2_output(tampered)
    with pytest.raises(ManifestV2Error, match="Mandatory exclusion reason"):
        dataset.load_finalized_v2_structural(tampered, "test")

    threshold = tmp_path / "threshold-count"
    shutil.copytree(staged, threshold)
    threshold_manifest_path = threshold / "manifest.json"
    threshold_manifest = json.loads(threshold_manifest_path.read_text(encoding="utf-8"))
    threshold_manifest["thresholds"]["eligible_total_actual"] = 199
    threshold_manifest["seal_hash"] = calculate_manifest_v2_seal(threshold_manifest)
    threshold_manifest_path.write_text(
        json.dumps(threshold_manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(ManifestV2Error, match="threshold counts disagree"):
        verify_staged_v2_output(threshold)
    with pytest.raises(ManifestV2Error, match="threshold counts disagree"):
        dataset.load_finalized_v2_structural(threshold, "tuning")


def test_manifest_v2_rejects_policy_mismatch_and_traversal_after_reseal(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """A policy contradiction and provenance traversal fail after seal recomputation."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    unsupported = tmp_path / "unsupported-policy-final"
    shutil.copytree(staged, unsupported)
    header_path = unsupported / "header.json"
    header = json.loads(header_path.read_text(encoding="utf-8"))
    header["answerability_policy_version"] = "unknown-policy"
    header_path.write_text(json.dumps(header, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    manifest_path = unsupported / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["answerability_policy_version"] = "unknown-policy"
    for revision in manifest["current_revisions"]:
        revision["answerability_policy_version"] = "unknown-policy"
    manifest["files"]["header.json"] = file_sha256(header_path)
    manifest["seal_hash"] = calculate_manifest_v2_seal(manifest)
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(ManifestV2Error, match="Schema-v2 manifest shape is invalid"):
        verify_staged_v2_output(unsupported)
    with pytest.raises(ManifestV2Error, match="Schema-v2 manifest shape is invalid"):
        dataset.load_finalized_v2_structural(unsupported, "test")

    traversal = tmp_path / "traversal-final"
    shutil.copytree(staged, traversal)
    traversal_manifest_path = traversal / "manifest.json"
    traversal_manifest = json.loads(traversal_manifest_path.read_text(encoding="utf-8"))
    snapshot = traversal_manifest["source_snapshots"]["promotion_source_v2"]
    snapshot["files"]["../outside"] = "0" * 64
    traversal_manifest["seal_hash"] = calculate_manifest_v2_seal(traversal_manifest)
    traversal_manifest_path.write_text(
        json.dumps(traversal_manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(ManifestV2Error, match="manifest shape is invalid"):
        verify_staged_v2_output(traversal)
    with pytest.raises(ManifestV2Error, match="manifest shape is invalid"):
        dataset.load_finalized_v2_structural(traversal, "tuning")


def test_manifest_v2_rejects_contradictory_copied_provenance_after_reseal(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Rehashed promotion-source copies cannot contradict the separately carried final log."""
    _, staged, _, _ = _ready_manifest_v2_artifact
    tampered = tmp_path / "contradictory-provenance-final"
    shutil.copytree(staged, tampered)
    relative = "review_decisions.jsonl"
    copied = tampered / "provenance" / "promotion-source-v2" / relative
    copied.write_bytes(copied.read_bytes() + b" ")
    manifest_path = tampered / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    promotion_snapshot = manifest["source_snapshots"]["promotion_source_v2"]
    promotion_snapshot["files"][relative] = file_sha256(copied)
    promotion_snapshot["fingerprint"] = canonical_fingerprint(promotion_snapshot["files"])
    payload_name = f"{promotion_snapshot['root']}/{relative}"
    manifest["files"][payload_name] = file_sha256(copied)
    manifest["seal_hash"] = calculate_manifest_v2_seal(manifest)
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(ManifestV2Error, match="differs from promotion-source snapshot"):
        verify_staged_v2_output(tampered)
    with pytest.raises(ManifestV2Error, match="differs from promotion-source snapshot"):
        dataset.load_finalized_v2_structural(tampered, "tuning")


def test_manifest_v2_inventory_refuses_symlinks_and_nonregular_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Artifact inventory rejects links and filesystem entries that are not regular files."""
    target = tmp_path / "target.txt"
    target.write_text("target", encoding="utf-8")
    link = tmp_path / "linked.txt"
    try:
        link.symlink_to(target)
    except OSError as error:
        pytest.skip(f"Symlink creation is unavailable on this Windows host: {error}")
    with pytest.raises(ManifestV2Error, match="Symlink is forbidden"):
        manifest_v2._inventory(tmp_path)

    link.unlink()
    original_is_file = Path.is_file

    def is_file(path: Path) -> bool:
        return False if path == target else original_is_file(path)

    monkeypatch.setattr(Path, "is_file", is_file)
    with pytest.raises(ManifestV2Error, match="Non-regular artifact"):
        manifest_v2._inventory(tmp_path)


def test_manifest_v2_inventory_refuses_windows_junctions(
    tmp_path: Path,
    _ready_manifest_v2_artifact: tuple[Path, Path, PinnedCorpus, str],
) -> None:
    """Directory junctions are rejected before inventory traversal when Windows permits them."""
    if sys.platform != "win32":
        pytest.skip("Windows directory junctions are unavailable on this platform")
    root = tmp_path / "artifact"
    root.mkdir()
    target = tmp_path / "junction-target"
    target.mkdir()
    (target / "outside.txt").write_text("outside", encoding="utf-8")
    junction = root / "linked-directory"
    result = subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/J", str(junction), str(target)],
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode != 0 or not junction.exists():
        pytest.skip(f"Windows junction creation is unavailable: {result.stdout}{result.stderr}")
    with pytest.raises(ManifestV2Error, match="Symlink is forbidden"):
        manifest_v2._inventory(root)

    _, staged, _, _ = _ready_manifest_v2_artifact
    artifact = tmp_path / "junction-in-final-artifact"
    shutil.copytree(staged, artifact)
    public_junction = artifact / "linked-directory"
    public_result = subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/J", str(public_junction), str(target)],
        capture_output=True,
        check=False,
        text=True,
    )
    if public_result.returncode != 0 or not public_junction.exists():
        pytest.skip(
            "Windows junction creation for public-loader fixture is unavailable: "
            f"{public_result.stdout}{public_result.stderr}"
        )
    with pytest.raises(ManifestV2Error, match="Symlink is forbidden"):
        dataset.load_finalized_v2_structural(artifact, "tuning")


def test_v2_empty_eligible_pool_has_null_target_fraction_and_adequacy(
    tmp_path: Path,
) -> None:
    """An unresolved v2 pool has explicit non-assessable split sizing, never a false zero ratio."""
    converted = _converted_v2_promotion_fixture(tmp_path)
    output = tmp_path / "empty-plan"
    plan = promotion.plan_promotion(
        source_dir=converted,
        output_dir=output,
        dataset_version=output.name,
    )
    assert isinstance(plan, promotion.V2PromotionPlan)
    assert plan.split_report["target_size"] is None
    assert plan.split_report["actual_size"] == 0
    assert plan.split_report["actual_fraction"] is None
    assert plan.split_report["adequacy"] == "not_assessable_empty_pool"
    assert plan.split_report["planned_size"] == 0
    assert plan.split_report["size_deviation"] is None
    assert plan.split_report["achieved_fraction"] is None
    assert plan.split_report["adequacy_status"] == "not_assessable_empty_pool"
    assert plan.split_counts["test_fraction"] is None
    assert not output.exists()


def test_final_manifest_rejects_unsupported_header_schema(tmp_path: Path) -> None:
    """A recomputed seal cannot authorize an unsupported dataset header schema."""
    source = _write_provisional(tmp_path / "source", _fixture_items())
    output = tmp_path / "final" / "m4a-reviewed-1"
    promotion.promote_dataset(
        source_dir=source, output_dir=output, dataset_version=output.name, apply=True
    )
    header_path = output / "header.json"
    header = json.loads(header_path.read_text(encoding="utf-8"))
    header["schema_version"] = "2.0"
    header_path.write_text(json.dumps(header), encoding="utf-8")
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["header.json"] = file_sha256(header_path)
    manifest["seal_hash"] = calculate_seal_hash(manifest)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="schema version"):
        verify_finalized_manifest(output)


@pytest.mark.parametrize(
    ("damage", "message"),
    [("manifest_version", "incomplete or unrecognized"), ("required_file", "required file hashes")],
)
def test_final_manifest_rejects_unsupported_version_and_missing_required_hash(
    tmp_path: Path, damage: str, message: str
) -> None:
    """Manifest version and required file inventory are part of the supported format."""
    source = _write_provisional(tmp_path / "source", _fixture_items())
    output = tmp_path / "final" / "m4a-reviewed-1"
    promotion.promote_dataset(
        source_dir=source, output_dir=output, dataset_version=output.name, apply=True
    )
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if damage == "manifest_version":
        manifest["manifest_version"] = "2.0"
    else:
        manifest["files"].pop("test.jsonl")
    manifest["seal_hash"] = calculate_seal_hash(manifest)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        verify_finalized_manifest(output)


def test_published_dataset_loads_but_final_review_refuses_to_modify_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final outputs load normally, while final review leaves the sealed version unchanged."""
    source = _write_provisional(tmp_path / "source", _fixture_items())
    output_dir = tmp_path / "final" / "m4a-reviewed-1"
    promotion.promote_dataset(
        source_dir=source,
        output_dir=output_dir,
        dataset_version=output_dir.name,
        apply=True,
    )
    assert load_split(output_dir, "tuning")
    test_items = load_split(output_dir, "test", final=True)
    assert test_items and all(item.verified for item in test_items)
    before = {path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()}
    corpus = _fixture_corpus()
    monkeypatch.setattr(review, "load_pinned_corpus", lambda *args, **kwargs: corpus)
    with pytest.raises(PermissionError, match="create a new dataset version"):
        review.review_dataset(
            dataset_dir=output_dir,
            corpus_cache=tmp_path,
            pins_path=output_dir / "corpus-pins.yaml",
            reviewer="Fixture reviewer",
            final=True,
            input_fn=lambda _: "q",
            output=lambda _: None,
        )
    after = {path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()}
    assert after == before


@pytest.mark.parametrize(
    ("action", "follow_up"),
    [("a", "q"), ("e", json.dumps({"reference_answer": "Corrected answer."})), ("r", "q")],
)
def test_finalized_dataset_review_cannot_change_a_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    follow_up: str,
) -> None:
    """Accept, edit, and reject are refused for a promoted dataset version."""
    source = _write_provisional(tmp_path / "source", _fixture_items())
    output_dir = tmp_path / "final" / "m4a-reviewed-1"
    promotion.promote_dataset(
        source_dir=source,
        output_dir=output_dir,
        dataset_version=output_dir.name,
        apply=True,
    )
    before = {path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()}
    corpus = _fixture_corpus()
    monkeypatch.setattr(review, "load_pinned_corpus", lambda *args, **kwargs: corpus)
    actions = iter([action, follow_up, "q"])
    with pytest.raises(PermissionError, match="create a new dataset version"):
        review.review_dataset(
            dataset_dir=output_dir,
            corpus_cache=tmp_path,
            pins_path=output_dir / "corpus-pins.yaml",
            reviewer="Fixture reviewer",
            final=True,
            input_fn=lambda _: next(actions),
            output=lambda _: None,
        )
    after = {path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()}
    assert after == before


def test_tuning_only_review_explains_how_to_correct_finalized_version(tmp_path: Path) -> None:
    """Tuning-only mode clearly directs corrections to a new version."""
    source = _write_provisional(tmp_path, _fixture_items())
    output_dir = tmp_path / "final" / "m4a-reviewed-1"
    promotion.promote_dataset(
        source_dir=source,
        output_dir=output_dir,
        dataset_version=output_dir.name,
        apply=True,
    )
    with pytest.raises(PermissionError, match="create a new dataset version"):
        review.review_tuning_only(
            dataset_dir=output_dir,
            corpus_cache=tmp_path,
            pins_path=output_dir / "corpus-pins.yaml",
            reviewer="Fixture reviewer",
            input_fn=lambda _: "q",
            output=lambda _: None,
        )


@pytest.mark.parametrize("mode", ["final", "tuning"])
def test_both_review_modes_refuse_before_mutable_state_or_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A sealed refusal precedes item loading, interactive actions and filesystem writes."""
    source = _write_provisional(tmp_path / "source", _fixture_items())
    output = tmp_path / "final" / "m4a-reviewed-1"
    promotion.promote_dataset(
        source_dir=source, output_dir=output, dataset_version=output.name, apply=True
    )
    before = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    load_calls: list[Path] = []
    input_calls: list[str] = []

    def fail_load(path: Path, *, final: bool = False) -> list[DatasetItem]:
        load_calls.append(path)
        raise AssertionError("mutable item state was loaded before seal refusal")

    monkeypatch.setattr(review, "load_jsonl", fail_load)
    with pytest.raises(PermissionError, match="new dataset version"):
        if mode == "final":
            review.review_dataset(
                dataset_dir=output,
                corpus_cache=tmp_path,
                pins_path=output / "corpus-pins.yaml",
                reviewer="Tester",
                final=True,
                input_fn=lambda prompt: input_calls.append(prompt) or "a",
                output=lambda _: None,
            )
        else:
            review.review_tuning_only(
                dataset_dir=output,
                corpus_cache=tmp_path,
                pins_path=output / "corpus-pins.yaml",
                reviewer="Tester",
                input_fn=lambda prompt: input_calls.append(prompt) or "a",
                output=lambda _: None,
            )
    after = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    assert load_calls == []
    assert input_calls == []
    assert after == before


def test_atomic_publication_failure_cleans_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed final directory rename leaves no partial destination or staging tree."""
    source = _write_provisional(tmp_path / "source", _fixture_items())
    output = tmp_path / "final" / "m4a-reviewed-1"

    def fail_rename(*args: object, **kwargs: object) -> None:
        raise OSError("simulated rename failure")

    monkeypatch.setattr(promotion, "_rename_directory", fail_rename)
    with pytest.raises(OSError, match="simulated rename failure"):
        promotion.promote_dataset(
            source_dir=source, output_dir=output, dataset_version=output.name, apply=True
        )
    assert not output.exists()
    assert not output.parent.exists()


def test_source_decisions_and_human_edits_are_preserved(tmp_path: Path) -> None:
    """Promotion retains the reviewed answer and original decision history bytes."""
    source = _write_provisional(tmp_path, _fixture_items())
    original_decisions = (source / "review_decisions.jsonl").read_bytes()
    plan = _plan(source, tmp_path / "final" / "m4a-reviewed-1")
    edited = next(
        item for item in plan.source_items if item.reference_answer == "Human-edited reference."
    )
    promoted = next(item for item in [*plan.tuning_items, *plan.test_items] if item.id == edited.id)
    assert promoted.reference_answer == "Human-edited reference."
    assert plan.decision_bytes == original_decisions
    assert plan.source_decision_count == len(original_decisions.splitlines())


def test_source_decision_log_with_duplicate_item_ids_is_rejected(tmp_path: Path) -> None:
    """The audit log cannot imply a superseding decision because the review CLI does not."""
    source = _write_provisional(tmp_path, _fixture_items())
    path = source / "review_decisions.jsonl"
    first = path.read_text(encoding="utf-8").splitlines()[0]
    path.write_text(path.read_text(encoding="utf-8") + first + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Multiple review decisions"):
        _plan(source, tmp_path / "final" / "m4a-reviewed-1")


def test_cli_dry_run_is_default_and_apply_is_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI planning writes nothing unless --apply is passed."""
    source = _write_provisional(tmp_path, _fixture_items())
    output = tmp_path / "final" / "m4a-reviewed-1"
    monkeypatch.setattr(
        "sys.argv",
        [
            "docspilot",
            "eval-promote",
            "--source-dir",
            str(source),
            "--output-dir",
            str(output),
            "--dataset-version",
            output.name,
        ],
    )
    from docspilot import cli

    cli.main()
    output_text = capsys.readouterr().out
    printed = json.loads(output_text[: output_text.index("\nDry run only")])
    assert printed["eligible"] is True
    assert not output.exists()


def _fixture_corpus() -> Any:
    """Build an empty corpus with the exact source pin version for final review smoke tests."""
    from docspilot.eval.corpus import PinnedCorpus

    pin = CorpusPin(
        repo="https://example.invalid/docs.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="v1",
        license="MIT",
        commit="a" * 40,
    )
    return PinnedCorpus(
        pins={"fastapi": pin},
        corpus_version=corpus_version({"fastapi": pin}),
        documents={},
        sections=(),
    )
