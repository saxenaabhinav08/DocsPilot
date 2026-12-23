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
    interactive_review,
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


@pytest.mark.parametrize("hash_length", [12, 64])
def test_interactive_annotate_then_separate_full_and_prefix_verify(
    tmp_path: Path, hash_length: int
) -> None:
    directory = converted(tmp_path)
    item_id = build_queue(directory)[0]
    immutable = {
        name: (directory / name).read_bytes()
        for name in (
            "tuning.jsonl",
            "test.jsonl",
            "header.json",
            "counts.json",
            "review_decisions.jsonl",
            "conversion_provenance.json",
        )
    }
    prompts = iter(["a", "factual_lookup", "D", "evidence_based_abstention", "", "", "q"])
    interactive_review(
        directory,
        actor="Abhi",
        corpus_root=tmp_path / "missing",
        item_id=item_id,
        input_fn=lambda _: next(prompts),
        output=lambda _: None,
    )
    state = replay(directory / "ledger")
    revision = state.items[item_id]
    typed = iter(["v", revision.revision_hash[:hash_length], "q"])
    interactive_review(
        directory,
        actor="Abhi",
        corpus_root=tmp_path / "missing",
        item_id=item_id,
        input_fn=lambda _: next(typed),
        output=lambda _: None,
    )
    target_events = [
        event.event_type
        for event in replay(directory / "ledger").events
        if event.item_id == item_id
    ]
    assert target_events == ["annotation_revision", "annotation_revision", "verification"]
    assert replay(directory / "ledger").items[item_id].effective_verified
    prompts = iter(
        ["a", "factual_lookup", "D", "evidence_based_abstention", "Changed answer", "", "q"]
    )
    interactive_review(
        directory,
        actor="Abhi",
        corpus_root=tmp_path / "missing",
        item_id=item_id,
        input_fn=lambda _: next(prompts),
        output=lambda _: None,
    )
    assert not replay(directory / "ledger").items[item_id].effective_verified
    assert {name: (directory / name).read_bytes() for name in immutable} == immutable


@pytest.mark.parametrize("bad_confirmation", ["wrong-hash", "a", "", "yes"])
def test_interactive_bad_verification_confirmation_writes_nothing(
    tmp_path: Path, bad_confirmation: str
) -> None:
    directory = converted(tmp_path)
    item_id = build_queue(directory)[0]
    before = len(replay(directory / "ledger").events)
    responses = iter(["v", bad_confirmation, "q"])
    interactive_review(
        directory,
        actor="Abhi",
        corpus_root=tmp_path / "missing",
        item_id=item_id,
        input_fn=lambda _: next(responses),
        output=lambda _: None,
    )
    assert len(replay(directory / "ledger").events) == before


@pytest.mark.parametrize("signal", [EOFError, KeyboardInterrupt])
def test_interactive_eof_or_interrupt_during_annotation_is_clean(
    tmp_path: Path, signal: type[BaseException]
) -> None:
    directory = converted(tmp_path)
    item_id = build_queue(directory)[0]
    before = len(replay(directory / "ledger").events)
    responses = iter(["a", "factual_lookup", "D"])

    def interrupted(_: str) -> str:
        try:
            return next(responses)
        except StopIteration as error:
            raise signal from error

    result = interactive_review(
        directory,
        actor="Abhi",
        corpus_root=tmp_path / "missing",
        item_id=item_id,
        input_fn=interrupted,
        output=lambda _: None,
    )
    assert result["unresolved"] == 3
    assert len(replay(directory / "ledger").events) == before


def test_interactive_skip_quit_and_invalid_action_write_nothing(tmp_path: Path) -> None:
    directory = converted(tmp_path)
    before = len(replay(directory / "ledger").events)
    responses = iter(["bad", "s", "q"])
    interactive_review(
        directory,
        actor="Abhi",
        corpus_root=tmp_path / "missing",
        input_fn=lambda _: next(responses),
        output=lambda _: None,
    )
    assert len(replay(directory / "ledger").events) == before


def test_interactive_explicit_reject_reinstate_and_unknown_id(tmp_path: Path) -> None:
    directory = converted(tmp_path)
    item_id = build_queue(directory)[0]
    interactive_review(
        directory,
        actor="Abhi",
        corpus_root=tmp_path / "missing",
        item_id=item_id,
        input_fn=lambda _: "r",
        output=lambda _: None,
    )
    assert replay(directory / "ledger").items[item_id].status == "rejected"
    interactive_review(
        directory,
        actor="Abhi",
        corpus_root=tmp_path / "missing",
        item_id=item_id,
        input_fn=lambda _: "i",
        output=lambda _: None,
    )
    assert replay(directory / "ledger").items[item_id].status == "unresolved"
    with pytest.raises(ValueError, match="Unknown v2 review item"):
        interactive_review(
            directory,
            actor="Abhi",
            corpus_root=tmp_path / "missing",
            item_id="missing-id",
            output=lambda _: None,
        )


def test_interactive_invalid_annotation_reprompts_without_publication(tmp_path: Path) -> None:
    directory = converted(tmp_path)
    item_id = build_queue(directory)[0]
    before = len(replay(directory / "ledger").events)
    prompts = iter(
        [
            "a",
            "unanswerable",
            "Z",
            "bad-behavior",
            "answer",
            "[]",
            "q",
        ]
    )
    interactive_review(
        directory,
        actor="Abhi",
        corpus_root=tmp_path / "missing",
        item_id=item_id,
        input_fn=lambda _: next(prompts),
        output=lambda _: None,
    )
    assert len(replay(directory / "ledger").events) == before


def test_interactive_summary_distinguishes_class_d_from_c_partial(tmp_path: Path) -> None:
    import json

    directory = converted(tmp_path)
    ids = build_queue(directory)
    output: list[str] = []
    for item_id, category, klass, behavior, answer in (
        (ids[0], "factual_lookup", "D", "evidence_based_abstention", ""),
        (ids[1], "factual_lookup", "C", "partial_with_uncertainty", "Partial."),
    ):
        prompts = iter(["a", category, klass, behavior, answer, "", "q"])
        interactive_review(
            directory,
            actor="Abhi",
            corpus_root=tmp_path / "missing",
            item_id=item_id,
            input_fn=lambda _, prompts=prompts: next(prompts),
            output=output.append,
        )
    summary = json.loads(
        next(
            line.removeprefix("V2 review summary: ")
            for line in reversed(output)
            if line.startswith("V2 review summary:")
        )
    )
    assert summary["class_d"] == 1
    assert summary["resolved_by_class"]["C"] == 1
    assert summary["resolved_by_class"]["D"] == 1
    assert summary["unresolved"] == 1
    assert summary["verified"] == 0


def test_v2_actor_is_required_before_loading_review_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docspilot.eval.review_v2 as review_v2

    monkeypatch.setattr(
        review_v2, "_converted_state", lambda _: pytest.fail("review state must not be read")
    )
    with pytest.raises(ValueError, match="--actor"):
        interactive_review(tmp_path, actor="", corpus_root=tmp_path, output=lambda _: None)


@pytest.mark.parametrize("actor", [None, ""])
def test_tuning_review_requires_actor_for_v2_before_interactive_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, actor: str | None
) -> None:
    import docspilot.eval.review_v2 as review_v2
    from docspilot.eval import review

    directory = converted(tmp_path)
    monkeypatch.setattr(
        review_v2,
        "interactive_review",
        lambda *args, **kwargs: pytest.fail("interactive loop must not start without actor"),
    )
    with pytest.raises(ValueError, match="--actor"):
        review.review_tuning_only(
            dataset_dir=directory,
            corpus_cache=tmp_path / "cache",
            pins_path=directory / "corpus-pins.yaml",
            reviewer="Abhi",
            actor=actor,
            output=lambda _: None,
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
