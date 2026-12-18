"""Tests proving tuning-only review never reads, hashes, or modifies test data."""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from docspilot.eval import review
from docspilot.eval.corpus import PinnedCorpus
from docspilot.eval.dataset import (
    CandidatePayload,
    DatasetHeader,
    DatasetItem,
    GeneratedWith,
    GoldEvidence,
    file_sha256,
    load_jsonl,
    make_item,
    write_jsonl,
)


def _make_tuning_item(
    question: str = "How does FastAPI validate path parameters?",
    *,
    answerable: bool = True,
) -> DatasetItem:
    """Build one tuning-split item isolated to this test module."""
    evidence = (
        [
            GoldEvidence(
                source="fastapi",
                url="https://docs.example/guide",
                heading_path=["Guide"],
                quote="FastAPI validates path parameter values using declared Python types.",
            )
        ]
        if answerable
        else []
    )
    return make_item(
        CandidatePayload(
            question=question,
            gold_evidence=evidence,
            reference_answer="It uses declared Python types." if answerable else "",
        ),
        source="fastapi",
        category="factual_lookup" if answerable else "unanswerable",
        answerable=answerable,
        generated_with=GeneratedWith(provider="gemini", model="fixture", prompt_hash="a" * 64),
        corpus_version_value="fixture",
    ).model_copy(update={"split": "tuning"})


def _setup_tuning_review(
    tmp_path: Path,
    *,
    test_content: str = "",
    extra_items: int = 0,
    sealed: bool = False,
    include_manifest: bool = True,
) -> tuple[Path, list[DatasetItem], PinnedCorpus]:
    """Create a review-ready dataset directory with tuning items and a test file."""
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    items = [_make_tuning_item()]
    for index in range(extra_items):
        items.append(
            _make_tuning_item(f"How does Pydantic coerce item {index} from a query string?")
        )
    write_jsonl(dataset_dir / "tuning.jsonl", items)
    (dataset_dir / "test.jsonl").write_text(test_content, encoding="utf-8")
    test_hash = "untouched-test-hash-do-not-recompute"
    header = DatasetHeader(
        schema_version="1.0",
        dataset_version="fixture",
        corpus_version="fixture",
        seed=42,
        test_fraction=0.3,
        corpora={},
        files={
            "tuning.jsonl": file_sha256(dataset_dir / "tuning.jsonl"),
            "test.jsonl": test_hash,
        },
    )
    (dataset_dir / "header.json").write_text(
        header.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (dataset_dir / "corpus-pins.yaml").write_text("sources: {}\n", encoding="utf-8")
    if include_manifest:
        manifest = {
            "manifest_version": "1.0",
            "notice": "sealed" if sealed else "provisional: not finalized, minimums not applied",
            "sealed": sealed,
            "input_file": "raw_candidates.jsonl",
            "input_sha256": "0" * 64,
            "triage_version": "fixture",
            "triage_parameters": {},
            "corpus_version": "fixture",
            "corpus_pins": {},
            "embedding_model": "fixture",
            "counts": {
                "raw_candidates": 1,
                "prepared_items": 1,
                "triage_by_status": {},
                "prepared_by_source": {"fastapi": 1},
                "prepared_by_answerability": {"answerable": 1},
                "triage_by_source_and_status": {},
                "triage_by_answerability": {"unanswerable": {}},
                "deduplicated": 0,
                "filter_drops": {},
            },
            "current_minimums": {
                "required_total": 200,
                "required_unanswerable": 40,
                "would_be_met": False,
            },
            "files": {
                "raw_candidates.jsonl": "0" * 64,
                "corpus-pins.yaml": "0" * 64,
                "tuning.jsonl": "0" * 64,
                "test.jsonl": "0" * 64,
                "unanswerable_triage.jsonl": "0" * 64,
                "filter_report.json": "0" * 64,
                "header.json": "0" * 64,
            },
            "seal_hash": "seal-bytes-must-stay",
        }
        (dataset_dir / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
    corpus = PinnedCorpus(pins={}, corpus_version="fixture", documents={}, sections=())
    return dataset_dir, items, corpus


def _run_tuning_review(
    dataset_dir: Path,
    corpus: PinnedCorpus,
    monkeypatch: pytest.MonkeyPatch,
    *,
    actions: list[str],
) -> list[str]:
    """Run review_tuning_only with scripted input, returning captured output lines."""
    monkeypatch.setattr(review, "load_pinned_corpus", lambda *args, **kwargs: corpus)
    action_iter = iter(actions)
    messages: list[str] = []
    review.review_tuning_only(
        dataset_dir=dataset_dir,
        corpus_cache=dataset_dir / "corpora",
        pins_path=dataset_dir / "corpus-pins.yaml",
        reviewer="Test Reviewer",
        input_fn=lambda _: next(action_iter),
        output=messages.append,
    )
    return messages


def _forbid_test_jsonl_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raise if production code opens test.jsonl through Path.open or builtins.open."""
    original_path_open: Any = Path.open
    original_builtin_open: Any = builtins.open

    def guarded_path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if Path(self).name == "test.jsonl":
            raise AssertionError("test.jsonl must not be opened in tuning-only review")
        return original_path_open(self, *args, **kwargs)

    def guarded_builtin_open(file: object, *args: Any, **kwargs: Any) -> Any:
        path: Path | None
        try:
            path = Path(file)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            path = None
        if path is not None and path.name == "test.jsonl":
            raise AssertionError("test.jsonl must not be opened in tuning-only review")
        return original_builtin_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr("builtins.open", guarded_builtin_open)


def _snapshot_tree(dataset_dir: Path) -> dict[str, tuple[int, int, str]]:
    """Snapshot names, size, mtime, and bytes of temporary fixture files."""
    return {
        str(path.relative_to(dataset_dir)): (
            path.stat().st_size,
            path.stat().st_mtime_ns,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in dataset_dir.rglob("*")
        if path.is_file()
    }


def _write_unsealed_header(
    dataset_dir: Path,
    *,
    test_entry: bool,
    notice: str | None,
    dataset_version: str = "fixture-version",
) -> None:
    """Write a header fixture without a manifest for fail-closed guard cases."""
    files = {"tuning.jsonl": "fixture-tuning-hash"}
    if test_entry:
        files["test.jsonl"] = "fixture-test-hash"
    header: dict[str, object] = {
        "schema_version": "1.0",
        "dataset_version": dataset_version,
        "corpus_version": "fixture",
        "seed": 42,
        "test_fraction": 0.3,
        "corpora": {},
        "files": files,
    }
    if notice is not None:
        header["notice"] = notice
    (dataset_dir / "header.json").write_text(json.dumps(header), encoding="utf-8")


def _assert_tuning_review_refused_without_mutation(
    dataset_dir: Path, corpus: PinnedCorpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refusal must happen before test data is opened or any fixture file is changed."""
    before = _snapshot_tree(dataset_dir)
    _forbid_test_jsonl_open(monkeypatch)
    tuning_load_called = False

    def forbid_tuning_load(path: Path, *, final: bool = False) -> list[DatasetItem]:
        nonlocal tuning_load_called
        if path.name == "tuning.jsonl":
            tuning_load_called = True
            raise AssertionError("tuning.jsonl must not be read before refusal")
        return load_jsonl(path, final=final)

    original_path_open: Any = Path.open
    original_builtin_open: Any = builtins.open
    original_io_open: Any = io.open
    original_os_open: Any = os.open

    def guard_tuning_path(file: object) -> None:
        try:
            path = Path(file)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return
        if path.name == "tuning.jsonl":
            raise AssertionError("tuning.jsonl must not be read before refusal")

    def guarded_path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if Path(self).name == "tuning.jsonl":
            raise AssertionError("tuning.jsonl must not be read before refusal")
        return original_path_open(self, *args, **kwargs)

    def guarded_builtin_open(file: object, *args: Any, **kwargs: Any) -> Any:
        guard_tuning_path(file)
        return original_builtin_open(file, *args, **kwargs)

    def guarded_io_open(file: object, *args: Any, **kwargs: Any) -> Any:
        guard_tuning_path(file)
        return original_io_open(file, *args, **kwargs)

    def guarded_os_open(file: object, *args: Any, **kwargs: Any) -> Any:
        guard_tuning_path(file)
        return original_os_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr(builtins, "open", guarded_builtin_open)
    monkeypatch.setattr(io, "open", guarded_io_open)
    monkeypatch.setattr(os, "open", guarded_os_open)
    monkeypatch.setattr(review, "load_jsonl", forbid_tuning_load)
    monkeypatch.setattr(review, "load_pinned_corpus", lambda *args, **kwargs: corpus)
    with pytest.raises(PermissionError):
        review.review_tuning_only(
            dataset_dir=dataset_dir,
            corpus_cache=dataset_dir / "corpora",
            pins_path=dataset_dir / "corpus-pins.yaml",
            reviewer="Test Reviewer",
            input_fn=lambda _: "q",
            output=lambda _: None,
        )
    monkeypatch.undo()
    assert tuning_load_called is False
    assert _snapshot_tree(dataset_dir) == before


def test_tuning_only_review_succeeds_without_test_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleting test.jsonl entirely cannot break tuning-only review."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path)
    (dataset_dir / "test.jsonl").unlink()

    messages = _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["s"])

    assert any("tuning only" in m for m in messages)
    assert any("Review saved" in m for m in messages)


def test_tuning_only_works_when_opening_test_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty test placeholder may exist without ever being opened."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path, test_content="")
    test_path = dataset_dir / "test.jsonl"
    before = os.stat(test_path)
    _forbid_test_jsonl_open(monkeypatch)

    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["a"])

    after = os.stat(test_path)
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def test_tuning_only_does_not_modify_test_file_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Accepting a tuning item leaves an empty test placeholder unchanged."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path, test_content="")
    test_path = dataset_dir / "test.jsonl"
    before = os.stat(test_path)

    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["a"])

    after = os.stat(test_path)
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def test_tuning_only_file_sha256_never_called_on_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """file_sha256 is never invoked with any path ending in test.jsonl."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path)
    hashed_paths: list[str] = []
    original_sha256 = review.file_sha256  # type: ignore[attr-defined]

    def tracking_sha256(path: Path) -> str:
        hashed_paths.append(path.name)
        return original_sha256(path)

    monkeypatch.setattr(review, "file_sha256", tracking_sha256)

    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["a"])

    assert "test.jsonl" not in hashed_paths


def test_tuning_only_load_jsonl_never_called_on_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_jsonl is never invoked on test.jsonl."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path)
    loaded: list[str] = []
    original_load = review.load_jsonl  # type: ignore[attr-defined]

    def tracking_load(path: Path, *, final: bool = False) -> list[DatasetItem]:
        loaded.append(path.name)
        return original_load(path, final=final)

    monkeypatch.setattr(review, "load_jsonl", tracking_load)
    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["a"])
    assert "test.jsonl" not in loaded


def test_tuning_only_persist_updates_only_tuning_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After accepting, the test.jsonl hash in header.json is unchanged."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path)
    header_before = DatasetHeader.model_validate_json(
        (dataset_dir / "header.json").read_text(encoding="utf-8")
    )
    original_test_hash = header_before.files["test.jsonl"]
    original_tuning_hash = header_before.files["tuning.jsonl"]

    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["a"])

    header_after = DatasetHeader.model_validate_json(
        (dataset_dir / "header.json").read_text(encoding="utf-8")
    )
    assert header_after.files["test.jsonl"] == original_test_hash
    assert header_after.files["tuning.jsonl"] != original_tuning_hash


def test_tuning_only_manifest_seal_and_test_fields_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prepared manifest seal metadata and test.jsonl hash stay byte-identical."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path)
    before = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))

    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["a"])

    after = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    assert after["files"]["test.jsonl"] == before["files"]["test.jsonl"]
    assert after["seal_hash"] == before["seal_hash"]
    assert after["sealed"] is False
    assert after["notice"] == before["notice"]
    assert after["files"]["tuning.jsonl"] != before["files"]["tuning.jsonl"]
    assert not (dataset_dir / "counts.json").exists()


def test_tuning_only_records_decisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept appends an audit record to review_decisions.jsonl."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path)

    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["a"])

    decisions_path = dataset_dir / "review_decisions.jsonl"
    assert decisions_path.exists()
    records = [json.loads(line) for line in decisions_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["action"] == "accepted"
    assert records[0]["reviewer"] == "Test Reviewer"


def test_record_decision_appends_head_format_and_leaves_no_temp_file(tmp_path: Path) -> None:
    """Decision logging retains the HEAD append format and preserves earlier lines."""
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    decisions_path = dataset_dir / "review_decisions.jsonl"
    earlier_line = '{"action": "rejected", "id": "earlier"}\n'
    decisions_path.write_text(earlier_line, encoding="utf-8")
    item = _make_tuning_item()

    review._record_decision(dataset_dir, item, "accepted", "Test Reviewer")

    lines = decisions_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == earlier_line.rstrip("\n")
    record = json.loads(lines[1])
    assert record.keys() == {"id", "action", "reviewer", "reviewed_at"}
    assert record["id"] == item.id
    assert record["action"] == "accepted"
    assert record["reviewer"] == "Test Reviewer"
    assert datetime.fromisoformat(record["reviewed_at"]).tzinfo is not None
    assert not list(dataset_dir.glob("*.tmp"))


@pytest.mark.parametrize(
    ("action", "edited_question"),
    [("accept", None), ("edit", "Edited question from reviewer?")],
)
def test_final_accept_and_edit_match_head_verified_fields_and_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    edited_question: str | None,
) -> None:
    """Final review writes the output files and verification fields defined at HEAD."""
    sandbox = tmp_path / "sandbox"
    dataset_dir = sandbox / "evals" / "datasets"
    dataset_dir.mkdir(parents=True)
    (sandbox / "docs").mkdir()
    tuning_item = _make_tuning_item()
    write_jsonl(dataset_dir / "tuning.jsonl", [tuning_item])
    write_jsonl(dataset_dir / "test.jsonl", [])
    original_test_bytes = (dataset_dir / "test.jsonl").read_bytes()
    header = DatasetHeader(
        schema_version="1.0",
        dataset_version="fixture",
        corpus_version="fixture",
        seed=42,
        test_fraction=0.3,
        corpora={},
        files={
            "tuning.jsonl": file_sha256(dataset_dir / "tuning.jsonl"),
            "test.jsonl": file_sha256(dataset_dir / "test.jsonl"),
        },
    )
    (dataset_dir / "header.json").write_text(
        header.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    corpus = PinnedCorpus(pins={}, corpus_version="fixture", documents={}, sections=())
    monkeypatch.setattr(review, "load_pinned_corpus", lambda *args, **kwargs: corpus)
    scripted = ["e", json.dumps({"question": edited_question})] if edited_question else ["a"]

    review.review_dataset(
        dataset_dir=dataset_dir,
        corpus_cache=sandbox / "corpora",
        pins_path=sandbox / "pins.yaml",
        reviewer="Head Reviewer",
        final=True,
        input_fn=lambda _: scripted.pop(0),
        output=lambda _: None,
    )

    saved = load_jsonl(dataset_dir / "tuning.jsonl")
    assert saved[0].verified is True
    assert saved[0].verified_by == "Head Reviewer"
    assert saved[0].verified_at is not None
    assert saved[0].question == (edited_question or tuning_item.question)
    assert (dataset_dir / "test.jsonl").read_bytes() == original_test_bytes
    assert {path.name for path in dataset_dir.iterdir() if path.is_file()} == {
        "tuning.jsonl",
        "test.jsonl",
        "header.json",
        "counts.json",
        "review_decisions.jsonl",
    }
    decision = json.loads(
        (dataset_dir / "review_decisions.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert decision["action"] == ("edited" if edited_question else "accepted")
    assert decision["reviewer"] == "Head Reviewer"


def test_mark_verified_matches_head_inline_fields() -> None:
    """The extracted helper preserves the exact fields set by HEAD's inline code."""
    item = _make_tuning_item()
    expected_time = datetime(2025, 1, 2, tzinfo=UTC)

    class FrozenDateTime:
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return expected_time

    with patch.object(review, "datetime", FrozenDateTime):
        actual = review._mark_verified(item, "Head Reviewer")

    assert actual.model_dump(exclude={"verified_at"}) == item.model_copy(
        update={"verified": True, "verified_by": "Head Reviewer"}
    ).model_dump(exclude={"verified_at"})
    assert actual.verified_at == expected_time


def test_tuning_only_accept_marks_verified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An accepted item is persisted as verified in tuning.jsonl."""
    dataset_dir, items, corpus = _setup_tuning_review(tmp_path)

    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["a"])

    saved = load_jsonl(dataset_dir / "tuning.jsonl")
    assert len(saved) == 1
    assert saved[0].id == items[0].id
    assert saved[0].verified is True
    assert saved[0].verified_by == "Test Reviewer"


def test_tuning_only_reject_removes_from_tuning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected item disappears from tuning.jsonl."""
    dataset_dir, items, corpus = _setup_tuning_review(tmp_path)

    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["r"])

    saved = load_jsonl(dataset_dir / "tuning.jsonl")
    assert len(saved) == 0
    decisions = [
        json.loads(line)
        for line in (dataset_dir / "review_decisions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert decisions[0]["action"] == "rejected"
    assert decisions[0]["id"] == items[0].id


def test_tuning_only_decisions_persist_across_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rejected and verified items are not re-queued or re-added from raw candidates."""
    dataset_dir, items, corpus = _setup_tuning_review(tmp_path, extra_items=1)
    excluded = _make_tuning_item(
        "What private FastAPI hook is this excluded likely-answerable asking about?",
        answerable=False,
    )
    write_jsonl(dataset_dir / "raw_candidates.jsonl", [*items, excluded])
    (dataset_dir / "unanswerable_triage.jsonl").write_text(
        json.dumps(
            {
                "id": excluded.id,
                "status": "likely_answerable",
                "rare_terms": [],
                "top_pages": [],
                "triage_version": "distinctive-terms-v1",
                "parameters": {},
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    header = DatasetHeader.model_validate_json(
        (dataset_dir / "header.json").read_text(encoding="utf-8")
    )
    header = header.model_copy(
        update={
            "files": {**header.files, "tuning.jsonl": file_sha256(dataset_dir / "tuning.jsonl")}
        }
    )
    (dataset_dir / "header.json").write_text(
        header.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["r", "a"])
    decisions = [
        json.loads(line)
        for line in (dataset_dir / "review_decisions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    rejected_id = next(record["id"] for record in decisions if record["action"] == "rejected")
    accepted_id = next(record["id"] for record in decisions if record["action"] == "accepted")
    saved = {item.id: item for item in load_jsonl(dataset_dir / "tuning.jsonl")}
    assert rejected_id not in saved
    assert saved[accepted_id].verified is True
    assert excluded.id not in saved

    messages = _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["q"])
    assert any("Review queue: 0 unverified items (tuning only)" in line for line in messages)
    rerun = {item.id: item for item in load_jsonl(dataset_dir / "tuning.jsonl")}
    assert rejected_id not in rerun
    assert excluded.id not in rerun
    assert rerun[accepted_id].verified is True
    original = next(item for item in items if item.id == accepted_id)
    assert rerun[accepted_id].question == original.question


def test_tuning_only_relabel_persists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An edit is written to tuning.jsonl and is not offered again on rerun."""
    dataset_dir, items, corpus = _setup_tuning_review(tmp_path)
    patch = json.dumps({"question": "How should a reviewer rephrase this FastAPI question?"})
    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["e", patch])
    saved = load_jsonl(dataset_dir / "tuning.jsonl")
    assert saved[0].question.startswith("How should a reviewer rephrase")
    assert saved[0].verified is True
    messages = _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["q"])
    assert any("Review queue: 0" in line for line in messages)


def test_tuning_only_refuses_sealed_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A manifest marked sealed/final cannot be reviewed with tuning-only mode."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path, sealed=True)
    _assert_tuning_review_refused_without_mutation(dataset_dir, corpus, monkeypatch)


@pytest.mark.parametrize(
    ("case", "test_entry", "test_file", "header_state", "dataset_version"),
    [
        ("finalizer_header", True, False, "valid", "m4a-1"),
        ("different_version_with_test_entry", True, False, "valid", "m4a-2"),
        ("test_file_present", False, True, "valid", "fixture-version"),
        ("malformed_header", False, False, "malformed", "fixture-version"),
        ("missing_header", False, False, "missing", "fixture-version"),
    ],
)
def test_manifestless_nonprovisional_directories_are_refused_before_file_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    test_entry: bool,
    test_file: bool,
    header_state: str,
    dataset_version: str,
) -> None:
    """Finalizer-shaped, ambiguous, malformed, and incomplete directories fail closed."""
    dataset_dir = tmp_path / case
    dataset_dir.mkdir()
    (dataset_dir / "tuning.jsonl").write_text("unchanged tuning bytes\n", encoding="utf-8")
    if test_file:
        (dataset_dir / "test.jsonl").write_text("sealed test bytes\n", encoding="utf-8")
    if header_state == "valid":
        _write_unsealed_header(
            dataset_dir,
            test_entry=test_entry,
            notice=None,
            dataset_version=dataset_version,
        )
    elif header_state == "malformed":
        (dataset_dir / "header.json").write_text("{ malformed", encoding="utf-8")

    corpus = PinnedCorpus(pins={}, corpus_version="fixture", documents={}, sections=())
    _assert_tuning_review_refused_without_mutation(dataset_dir, corpus, monkeypatch)


def test_manifestless_provisional_header_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the prepare step's explicit provisional notice admits a manifestless header."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path)
    (dataset_dir / "manifest.json").unlink()
    (dataset_dir / "test.jsonl").unlink()
    header = json.loads((dataset_dir / "header.json").read_text(encoding="utf-8"))
    header["files"].pop("test.jsonl")
    header["notice"] = "provisional: not finalized, minimums not applied"
    (dataset_dir / "header.json").write_text(json.dumps(header), encoding="utf-8")
    _forbid_test_jsonl_open(monkeypatch)
    monkeypatch.setattr(review, "load_pinned_corpus", lambda *args, **kwargs: corpus)

    messages: list[str] = []
    review.review_tuning_only(
        dataset_dir=dataset_dir,
        corpus_cache=tmp_path / "corpora",
        pins_path=dataset_dir / "corpus-pins.yaml",
        reviewer="Test Reviewer",
        input_fn=lambda _: "q",
        output=messages.append,
    )

    assert any("Review queue:" in message for message in messages)


@pytest.mark.parametrize(
    "case",
    [
        "unknown_manifest",
        "malformed_manifest",
        "header_test_count_nonzero",
        "header_declares_test_split",
        "header_finalization_marker",
        "manifest_test_count_unparseable",
        "manifest_counts_unknown",
        "manifest_current_minimums_unknown",
        "manifest_files_unknown",
        "header_counts_unknown",
        "header_splits_unparseable",
        "missing_provisional_marker",
    ],
)
def test_provisional_manifest_refusals_happen_before_tuning_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Invalid provisional metadata refuses before any tuning data access."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path)
    manifest_path = dataset_dir / "manifest.json"
    header_path = dataset_dir / "header.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    header = json.loads(header_path.read_text(encoding="utf-8"))

    if case == "unknown_manifest":
        manifest = {"notice": review._PROVISIONAL_NOTICE}
    elif case == "malformed_manifest":
        manifest_path.write_text("{ malformed", encoding="utf-8")
    elif case == "header_test_count_nonzero":
        header["counts"] = {"by_split": {"test": 1}}
    elif case == "header_finalization_marker":
        header["status"] = "final"
    elif case == "header_declares_test_split":
        header["splits"] = ["tuning", "test"]
    elif case == "manifest_test_count_unparseable":
        manifest["counts"] = {"by_split": {"test": "unknown"}}
    elif case == "manifest_counts_unknown":
        manifest["counts"] = "unknown"
    elif case == "manifest_current_minimums_unknown":
        manifest["current_minimums"] = "unknown"
    elif case == "manifest_files_unknown":
        manifest["files"] = {"unexpected.json": "0" * 64}
    elif case == "header_counts_unknown":
        header["counts"] = "unknown"
    elif case == "header_splits_unparseable":
        header["splits"] = {"test": "0"}
    elif case == "missing_provisional_marker":
        manifest["notice"] = "prepared"

    if case not in {"malformed_manifest"}:
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    header_path.write_text(json.dumps(header), encoding="utf-8")
    _assert_tuning_review_refused_without_mutation(dataset_dir, corpus, monkeypatch)


def test_provisional_splits_mapping_zero_is_accepted_when_consistent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A zero count in the header split mapping is consistent with prepare's empty file."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path)
    header_path = dataset_dir / "header.json"
    header = json.loads(header_path.read_text(encoding="utf-8"))
    header["test_count"] = 0
    header["splits"] = {"test": 0}
    header_path.write_text(json.dumps(header), encoding="utf-8")

    messages = _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["q"])

    assert any("Review queue:" in message for message in messages)


def test_provisional_nonempty_test_file_is_refused_before_tuning_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A provisional marker cannot admit nonempty test data even without a count."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path)
    (dataset_dir / "test.jsonl").write_text("nonempty test record\n", encoding="utf-8")

    _assert_tuning_review_refused_without_mutation(dataset_dir, corpus, monkeypatch)


def test_provisional_splits_mapping_nonzero_is_refused_before_tuning_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A nonzero test count in a splits mapping fails closed before tuning access."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path)
    header_path = dataset_dir / "header.json"
    header = json.loads(header_path.read_text(encoding="utf-8"))
    header["splits"] = {"test": 2}
    header_path.write_text(json.dumps(header), encoding="utf-8")

    _assert_tuning_review_refused_without_mutation(dataset_dir, corpus, monkeypatch)


def test_decision_append_does_not_replace_or_leave_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HEAD's append-mode decision logger does not replace or stage a temp file."""
    dataset_dir, _, corpus = _setup_tuning_review(tmp_path, extra_items=1)
    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["a", "q"])
    decisions_path = dataset_dir / "review_decisions.jsonl"
    before = decisions_path.read_text(encoding="utf-8").splitlines()
    original_replace = Path.replace

    def failing_replace(self: Path, target: Path, *args: Any, **kwargs: Any) -> Path:
        if Path(self).name == "review_decisions.jsonl.tmp":
            raise OSError("simulated replace failure")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", failing_replace)
    _run_tuning_review(dataset_dir, corpus, monkeypatch, actions=["a"])
    after = decisions_path.read_text(encoding="utf-8").splitlines()
    assert after[: len(before)] == before
    assert len(after) == len(before) + 1
    assert not (dataset_dir / "review_decisions.jsonl.tmp").exists()


def test_cli_tuning_only_and_final_are_mutually_exclusive() -> None:
    """argparse rejects --tuning-only --final together."""
    from docspilot import cli

    with pytest.raises(SystemExit):
        with patch.object(
            sys,
            "argv",
            ["docspilot", "eval-review", "--reviewer", "X", "--final", "--tuning-only"],
        ):
            cli.main()


def test_cli_eval_review_requires_mode_flag(capsys: pytest.CaptureFixture[str]) -> None:
    """Omitting both --final and --tuning-only produces a clear error."""
    from docspilot import cli

    with pytest.raises(SystemExit) as exc_info:
        with patch.object(
            sys,
            "argv",
            ["docspilot", "eval-review", "--reviewer", "X"],
        ):
            cli.main()
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert "tuning-only" in captured.err or "final" in captured.err


def test_cli_tuning_only_requires_dataset_dir(capsys: pytest.CaptureFixture[str]) -> None:
    """Tuning-only review does not default to the official dataset directory."""
    from docspilot import cli

    with pytest.raises(SystemExit) as exc_info:
        with patch.object(
            sys,
            "argv",
            ["docspilot", "eval-review", "--reviewer", "X", "--tuning-only"],
        ):
            cli.main()
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert "--dataset-dir" in captured.err


def test_unanswerable_only_queue_omits_answerable_and_decided_items(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The opt-in filter queues only undecided unanswerable tuning items."""
    dataset_dir, items, corpus = _setup_tuning_review(tmp_path)
    answerable_2 = _make_tuning_item("How does FastAPI validate a second query parameter?")
    unanswerable_1 = _make_tuning_item(
        "Does FastAPI support moonphase serialization?", answerable=False
    )
    unanswerable_2 = _make_tuning_item(
        "Does FastAPI support nebula serialization?", answerable=False
    )
    all_items = [*items, answerable_2, unanswerable_1, unanswerable_2]
    write_jsonl(dataset_dir / "tuning.jsonl", all_items)
    review.update_tuning_header_hash(dataset_dir)
    (dataset_dir / "review_decisions.jsonl").write_text(
        json.dumps(
            {
                "id": unanswerable_2.id,
                "action": "accepted",
                "reviewer": "Earlier reviewer",
                "reviewed_at": datetime.now(UTC).isoformat(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(review, "load_pinned_corpus", lambda *args, **kwargs: corpus)
    messages: list[str] = []
    review.review_tuning_only(
        dataset_dir=dataset_dir,
        corpus_cache=tmp_path,
        pins_path=dataset_dir / "corpus-pins.yaml",
        reviewer="Test Reviewer",
        input_fn=lambda _: "q",
        output=messages.append,
        unanswerable_only=True,
    )
    shown = [message for message in messages if "Question:" in message]
    assert len(shown) == 1
    assert unanswerable_1.question in shown[0]
    assert all(item.question not in "\n".join(shown) for item in (answerable_2, unanswerable_2))
    assert any("omitted 2" in message.lower() for message in messages)


def test_unanswerable_only_cli_flag_requires_tuning_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The unanswerable-only option rejects final review mode."""
    from docspilot import cli

    with pytest.raises(SystemExit) as exc_info:
        with patch.object(
            sys,
            "argv",
            ["docspilot", "eval-review", "--reviewer", "Abhi", "--final", "--unanswerable-only"],
        ):
            cli.main()
    assert exc_info.value.code == 2
    assert "--unanswerable-only requires --tuning-only" in capsys.readouterr().err
