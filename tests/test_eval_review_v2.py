from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from docspilot.eval.convert_v2 import convert_v1_dataset
from docspilot.eval.dataset import (
    ANSWERABILITY_POLICY_VERSION,
    CandidatePayload,
    CorpusPin,
    DatasetHeader,
    GeneratedWith,
    GoldEvidence,
    file_sha256,
    make_item,
    write_jsonl,
)
from docspilot.eval.ledger import replay
from docspilot.eval.review_v2 import (
    apply_annotate,
    apply_reinstate,
    apply_reject,
    apply_verify,
    build_queue,
    item_view,
)


def converted(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    items = []
    for index, answerable in enumerate((False, True, True)):
        evidence = (
            [
                GoldEvidence(
                    source="fastapi",
                    url="https://docs.example/a",
                    heading_path=["A"],
                    quote="Fixture quote.",
                )
            ]
            if answerable
            else []
        )
        item = make_item(
            CandidatePayload(
                question=f"How does fixture item {index} work?",
                gold_evidence=evidence,
                reference_answer="Fixture answer." if answerable else "",
            ),
            source="fastapi",
            category="factual_lookup" if answerable else "unanswerable",
            answerable=answerable,
            generated_with=GeneratedWith(provider="fixture", model="fixture", prompt_hash="a" * 64),
            corpus_version_value="fixture-corpus",
        )
        if index == 2:
            item = item.model_copy(update={"split": "test"})
        items.append(item)
    write_jsonl(source / "tuning.jsonl", [item for item in items if item.split == "tuning"])
    write_jsonl(source / "test.jsonl", [item for item in items if item.split == "test"])
    (source / "review_decisions.jsonl").write_text(
        '{"item_id":"' + items[2].id + '","action":"accepted","reviewer":"Earlier"}\n',
        encoding="utf-8",
    )
    (source / "corpus-pins.yaml").write_text("sources: {}\n", encoding="utf-8")
    pin = CorpusPin(
        repo="https://example.invalid/repo",
        docs_path="docs",
        base_url="https://docs.example",
        version="fixture",
        license="MIT",
        commit="a" * 40,
    )
    header = DatasetHeader(
        schema_version="1.0",
        dataset_version="fixture-v1",
        corpus_version="fixture-corpus",
        seed=4,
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
        output_dir=tmp_path / "converted",
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_queue_and_actions_are_ledger_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = converted(tmp_path)
    immutable_names = (
        "tuning.jsonl",
        "test.jsonl",
        "header.json",
        "review_decisions.jsonl",
        "conversion_provenance.json",
        "counts.json",
    )
    before = {
        name: (directory / name).read_bytes()
        for name in immutable_names
        if (directory / name).exists()
    }
    state = replay(directory / "ledger")
    ids = build_queue(directory)
    assert ids[0] == next(
        item_id
        for item_id, state_item in state.items.items()
        if state_item.snapshot.legacy_answerable is False
    )
    assert state.items[ids[1]].snapshot.split == "test"
    item_id = ids[0]
    apply_annotate(
        directory,
        item_id,
        "Abhi",
        {
            "category": "factual_lookup",
            "answerability_class": "D",
            "expected_behavior": "evidence_based_abstention",
            "reference_answer": "",
            "gold_evidence": [],
        },
        clock=lambda: datetime(2026, 1, 2, tzinfo=UTC),
    )
    current = replay(directory / "ledger").items[item_id]
    assert current.status == "resolved"
    assert not current.effective_verified
    for name, content in before.items():
        assert (directory / name).read_bytes() == content


def test_invalid_annotation_and_stale_or_unresolved_verification_write_nothing(
    tmp_path: Path,
) -> None:
    directory = converted(tmp_path)
    item_id = build_queue(directory)[0]
    before = len(replay(directory / "ledger").events)
    with pytest.raises(ValueError):
        apply_annotate(
            directory,
            item_id,
            "Abhi",
            {
                "category": "factual_lookup",
                "answerability_class": "A",
                "expected_behavior": "grounded_negative",
                "reference_answer": "",
                "gold_evidence": [],
            },
        )
    with pytest.raises(ValueError, match="not 'unanswerable'"):
        apply_annotate(
            directory,
            item_id,
            "Abhi",
            {
                "category": "unanswerable",
                "answerability_class": "D",
                "expected_behavior": "evidence_based_abstention",
                "reference_answer": "",
                "gold_evidence": [],
            },
        )
    with pytest.raises(ValueError):
        apply_verify(directory, item_id, "Abhi", "stale")
    assert len(replay(directory / "ledger").events) == before


def test_reject_and_reinstate_require_explicit_actions(tmp_path: Path) -> None:
    directory = converted(tmp_path)
    item_id = build_queue(directory)[0]
    apply_reject(directory, item_id, "Abhi")
    assert replay(directory / "ledger").items[item_id].status == "rejected"
    apply_reinstate(directory, item_id, "Abhi")
    item = replay(directory / "ledger").items[item_id]
    assert item.status == "unresolved"
    assert not item.effective_verified


def test_verify_requires_displayed_revision_occurrence_and_policy(tmp_path: Path) -> None:
    directory = converted(tmp_path)
    item_id = build_queue(directory)[0]
    apply_annotate(
        directory,
        item_id,
        "Abhi",
        {
            "category": "factual_lookup",
            "answerability_class": "D",
            "expected_behavior": "evidence_based_abstention",
            "reference_answer": "",
            "gold_evidence": [],
        },
    )
    entry = replay(directory / "ledger").items[item_id]
    with pytest.raises(ValueError, match="occurrence"):
        apply_verify(
            directory,
            item_id,
            "Abhi",
            entry.revision_hash,
            confirm_revision_event_hash="stale-event",
            confirm_policy_version=ANSWERABILITY_POLICY_VERSION,
            corpus_root=tmp_path / "not-needed-for-empty-D-evidence",
        )
    apply_verify(
        directory,
        item_id,
        "Abhi",
        entry.revision_hash,
        confirm_revision_event_hash=entry.revision_event_hash,
        confirm_policy_version=entry.answerability_policy_version,
        corpus_root=tmp_path / "not-needed-for-empty-D-evidence",
    )
    assert replay(directory / "ledger").items[item_id].effective_verified
    apply_annotate(
        directory,
        item_id,
        "Abhi",
        {
            "category": "factual_lookup",
            "answerability_class": "D",
            "expected_behavior": "evidence_based_abstention",
            "reference_answer": "Updated abstention rationale.",
            "gold_evidence": [],
        },
    )
    changed = replay(directory / "ledger").items[item_id]
    assert not changed.effective_verified


def test_empty_actor_is_rejected_without_event(tmp_path: Path) -> None:
    directory = converted(tmp_path)
    item_id = build_queue(directory)[0]
    before = len(replay(directory / "ledger").events)
    with pytest.raises(ValueError, match="actor"):
        apply_reject(directory, item_id, " ")
    assert len(replay(directory / "ledger").events) == before


def test_class_f_and_unintended_class_e_cannot_be_verified(tmp_path: Path) -> None:
    directory = converted(tmp_path)
    item_id = build_queue(directory)[1]
    with pytest.raises(ValueError, match="Class E"):
        apply_annotate(
            directory,
            item_id,
            "Abhi",
            {
                "category": "factual_lookup",
                "answerability_class": "E",
                "expected_behavior": "clarification",
                "reference_answer": "Which version?",
                "gold_evidence": [],
            },
        )
    apply_annotate(
        directory,
        item_id,
        "Abhi",
        {
            "category": "factual_lookup",
            "answerability_class": "F",
            "expected_behavior": None,
            "reference_answer": "",
            "gold_evidence": [],
        },
    )
    entry = replay(directory / "ledger").items[item_id]
    with pytest.raises(ValueError, match="final-eligible"):
        apply_verify(
            directory,
            item_id,
            "Abhi",
            entry.revision_hash,
            confirm_revision_event_hash=entry.revision_event_hash,
            confirm_policy_version=entry.answerability_policy_version,
            corpus_root=tmp_path / "fixture-corpus",
        )


def test_v1_and_manifest_bearing_inputs_are_refused(tmp_path: Path) -> None:
    import shutil

    directory = converted(tmp_path)
    sealed = tmp_path / "sealed"
    shutil.copytree(directory, sealed)
    (sealed / "manifest.json").write_text('{"status":"sealed"}\n', encoding="utf-8")
    with pytest.raises(PermissionError, match="manifest-bearing"):
        build_queue(sealed)

    v1 = tmp_path / "v1"
    shutil.copytree(directory, v1)
    import json

    header = json.loads((v1 / "header.json").read_text(encoding="utf-8"))
    header["schema_version"] = "1.0"
    header.pop("answerability_policy_version")
    (v1 / "header.json").write_text(json.dumps(header), encoding="utf-8")
    with pytest.raises(ValueError, match="schema-v2"):
        build_queue(v1)


def test_missing_pinned_evidence_prevents_verification(tmp_path: Path) -> None:
    directory = converted(tmp_path)
    item_id = build_queue(directory)[1]
    item = replay(directory / "ledger").items[item_id].snapshot
    apply_annotate(
        directory,
        item_id,
        "Abhi",
        {
            "category": "factual_lookup",
            "answerability_class": "A",
            "expected_behavior": "direct_grounded_answer",
            "reference_answer": "Fixture answer.",
            "gold_evidence": [evidence.model_dump(mode="json") for evidence in item.gold_evidence],
        },
    )
    entry = replay(directory / "ledger").items[item_id]
    before = len(replay(directory / "ledger").events)
    with pytest.raises(ValueError, match="pinned corpus"):
        apply_verify(
            directory,
            item_id,
            "Abhi",
            entry.revision_hash,
            confirm_revision_event_hash=entry.revision_event_hash,
            confirm_policy_version=entry.answerability_policy_version,
            corpus_root=tmp_path / "missing-corpus",
        )
    assert len(replay(directory / "ledger").events) == before


def test_queue_skips_rejected_and_effectively_verified_items(tmp_path: Path) -> None:
    directory = converted(tmp_path)
    initial = build_queue(directory)
    assert len(initial) == 3
    reject_id = initial[1]
    apply_reject(directory, reject_id, "Abhi")
    verified_id = initial[2]
    apply_annotate(
        directory,
        verified_id,
        "Abhi",
        {
            "category": "factual_lookup",
            "answerability_class": "D",
            "expected_behavior": "evidence_based_abstention",
            "reference_answer": "",
            "gold_evidence": [],
        },
    )
    current = replay(directory / "ledger").items[verified_id]
    apply_verify(
        directory,
        verified_id,
        "Abhi",
        current.revision_hash,
        confirm_revision_event_hash=current.revision_event_hash,
        confirm_policy_version=current.answerability_policy_version,
        corpus_root=tmp_path / "not-needed-for-empty-D-evidence",
    )
    assert build_queue(directory) == [initial[0]]


def test_view_marks_legacy_as_context_and_missing_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = converted(tmp_path)
    item_id = build_queue(directory)[1]
    view = item_view(directory, item_id, tmp_path / "missing-corpus")
    assert view["context_only"]["label"] == "historical; not verification"
    assert view["legacy_answerable"]["label"] == "provisional"
    assert view["evidence"][0]["corpus_available"] is False
