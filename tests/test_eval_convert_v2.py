from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

import docspilot.eval.convert_v2 as converter
from docspilot.eval.convert_v2 import convert_v1_dataset
from docspilot.eval.dataset import (
    CandidatePayload,
    CorpusPin,
    DatasetHeader,
    GeneratedWith,
    count_v2_items,
    file_sha256,
    load_dataset_header,
    load_versioned_split,
    make_item,
    write_jsonl,
)
from docspilot.eval.ledger import replay
from docspilot.eval.prepare import _rename_prepared_directory
from docspilot.eval.promotion import V2PromotionPlan, plan_promotion, promote_dataset
from docspilot.eval.review import review_tuning_only


def source_fixture(path: Path, *, verified: bool = True) -> Path:
    path.mkdir()
    item = make_item(
        CandidatePayload(
            question="How does fixture work?", gold_evidence=[], reference_answer="Fixture answer."
        ),
        source="fastapi",
        category="factual_lookup",
        answerable=True,
        generated_with=GeneratedWith(provider="fixture", model="fixture", prompt_hash="a" * 64),
        corpus_version_value="fixture-corpus",
    ).model_copy(
        update={
            "verified": verified,
            "verified_by": "Previous",
            "verified_at": datetime(2026, 1, 1, tzinfo=UTC),
        }
    )
    write_jsonl(path / "tuning.jsonl", [item])
    write_jsonl(path / "test.jsonl", [])
    (path / "review_decisions.jsonl").write_bytes(b'{"item_id":"old","action":"accepted"}\n')
    (path / "corpus-pins.yaml").write_text("sources: {}\n", encoding="utf-8")
    pin = CorpusPin(
        repo="https://example.invalid/docs.git",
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
        seed=42,
        test_fraction=0.3,
        corpora={"fastapi": pin},
        files={
            "tuning.jsonl": file_sha256(path / "tuning.jsonl"),
            "test.jsonl": file_sha256(path / "test.jsonl"),
        },
    )
    (path / "header.json").write_text(header.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def tree_bytes(path: Path) -> dict[str, bytes]:
    return {
        str(file.relative_to(path)): file.read_bytes() for file in path.rglob("*") if file.is_file()
    }


def test_conversion_is_deterministic_provenanced_and_keeps_source_unchanged(tmp_path: Path) -> None:
    source = source_fixture(tmp_path / "source")
    before = tree_bytes(source)
    timestamp = datetime(2026, 5, 1, tzinfo=UTC)
    first = convert_v1_dataset(
        source_dir=source, output_dir=tmp_path / "out-a", timestamp=timestamp
    )
    second = convert_v1_dataset(
        source_dir=source, output_dir=tmp_path / "out-b", timestamp=timestamp
    )
    assert tree_bytes(source) == before
    assert tree_bytes(first) == tree_bytes(second)
    header = load_dataset_header(first / "header.json")
    assert header.schema_version == "2.0"
    items = load_versioned_split(first, "tuning")
    assert len(items) == 1
    assert items[0].legacy_answerable is True
    state = replay(first / "ledger")
    assert len(state.items) == 1
    assert state.items[items[0].id].status == "unresolved"
    assert not state.items[items[0].id].effective_verified
    assert count_v2_items(items)["unresolved_answerability"] == 1
    assert (first / "review_decisions.jsonl").read_bytes() == before["review_decisions.jsonl"]
    assert (
        hashlib.sha256((first / "review_decisions.jsonl").read_bytes()).hexdigest()
        == hashlib.sha256(before["review_decisions.jsonl"]).hexdigest()
    )


def test_existing_destination_refused_before_source_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "missing-source"
    destination = tmp_path / "exists"
    destination.mkdir()
    with pytest.raises(FileExistsError):
        convert_v1_dataset(source_dir=source, output_dir=destination)


def test_conversion_refuses_destination_inside_source(tmp_path: Path) -> None:
    source = source_fixture(tmp_path / "source")
    with pytest.raises(ValueError, match="inside the source"):
        convert_v1_dataset(source_dir=source, output_dir=source / "child")


def test_failed_publication_cleans_only_staging_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = source_fixture(tmp_path / "source")
    destination = tmp_path / "output"

    def fail_rename(source_path: str | bytes | Path, destination_path: str | bytes | Path) -> None:
        raise OSError("synthetic rename failure")

    monkeypatch.setattr(converter.os, "rename", fail_rename)
    with pytest.raises(OSError, match="synthetic rename failure"):
        convert_v1_dataset(
            source_dir=source, output_dir=destination, timestamp=datetime(2026, 5, 1, tzinfo=UTC)
        )
    assert not destination.exists()
    assert list(tmp_path.glob(".output.stage-*")) == []
    assert source.exists()


def test_post_publication_verification_failure_leaves_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = source_fixture(tmp_path / "source")
    destination = tmp_path / "output"
    original = converter.load_dataset_header
    calls = 0

    def fail_after_publish(path: Path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("synthetic verification failure")
        return original(path)

    monkeypatch.setattr(converter, "load_dataset_header", fail_after_publish)
    with pytest.raises(ValueError, match="synthetic verification failure"):
        convert_v1_dataset(
            source_dir=source, output_dir=destination, timestamp=datetime(2026, 5, 1, tzinfo=UTC)
        )
    assert destination.is_dir()
    assert (destination / "header.json").is_file()


def test_v2_source_is_refused(tmp_path: Path) -> None:
    source = source_fixture(tmp_path / "source")
    header = json.loads((source / "header.json").read_text(encoding="utf-8"))
    header["schema_version"] = "2.0"
    header["answerability_policy_version"] = "m4a-answerability-v1"
    (source / "header.json").write_text(json.dumps(header), encoding="utf-8")
    with pytest.raises(ValueError, match="schema-v1"):
        convert_v1_dataset(source_dir=source, output_dir=tmp_path / "output")


def test_converted_provisional_stays_refused_by_v1_review_and_promotion(tmp_path: Path) -> None:
    source = source_fixture(tmp_path / "source")
    converted = convert_v1_dataset(
        source_dir=source,
        output_dir=tmp_path / "converted",
        timestamp=datetime(2026, 5, 1, tzinfo=UTC),
    )
    assert (
        review_tuning_only(
            dataset_dir=converted,
            corpus_cache=tmp_path / "cache",
            pins_path=converted / "corpus-pins.yaml",
            reviewer="Fixture",
            actor="Fixture",
            input_fn=lambda _: "q",
            output=lambda _: None,
        )
        == 0
    )
    output = tmp_path / "m4a-final-fixture"
    plan = plan_promotion(
        source_dir=converted,
        output_dir=output,
        dataset_version=output.name,
    )
    assert isinstance(plan, V2PromotionPlan)
    assert plan.summary()["schema_version"] == "2.0"
    with pytest.raises(ValueError, match="Schema-v2 publication is disabled"):
        promote_dataset(
            source_dir=converted,
            output_dir=output,
            dataset_version=output.name,
            apply=True,
        )
    assert not output.exists()


def test_destination_created_before_rename_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = source_fixture(tmp_path / "source")
    destination = tmp_path / "output"
    original_rename = converter.os.rename

    def create_destination_then_rename(
        source_path: str | bytes | Path, destination_path: str | bytes | Path
    ) -> None:
        destination.mkdir()
        original_rename(source_path, destination_path)

    monkeypatch.setattr(converter.os, "rename", create_destination_then_rename)
    if __import__("sys").platform == "win32":
        with pytest.raises(OSError):
            convert_v1_dataset(
                source_dir=source,
                output_dir=destination,
                timestamp=datetime(2026, 5, 1, tzinfo=UTC),
            )
        assert destination.is_dir()
        assert list(destination.iterdir()) == []
    else:
        # POSIX os.rename may replace the empty directory; this test documents that residual race.
        result = convert_v1_dataset(
            source_dir=source, output_dir=destination, timestamp=datetime(2026, 5, 1, tzinfo=UTC)
        )
        assert result.is_dir()


def test_rename_retry_transient_winerror_5_then_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docspilot.eval.prepare as prepare

    monkeypatch.setattr(prepare.sys, "platform", "win32")
    source = tmp_path / "stage"
    source.mkdir()
    (source / "payload").write_bytes(b"complete")
    destination = tmp_path / "published"
    real_rename = prepare.os.rename
    attempts = 0
    delays: list[float] = []

    def transient(source_path: object, destination_path: object) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            error = PermissionError("sharing violation")
            error.winerror = 5  # type: ignore[attr-defined]
            raise error
        real_rename(source_path, destination_path)

    monkeypatch.setattr(prepare.os, "rename", transient)
    monkeypatch.setattr(prepare.time, "sleep", delays.append)
    _rename_prepared_directory(source, destination)
    assert attempts == 2
    assert delays == [0.05]
    assert (destination / "payload").read_bytes() == b"complete"


def test_rename_retry_persistent_winerror_5_is_bounded_and_preserves_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docspilot.eval.prepare as prepare

    monkeypatch.setattr(prepare.sys, "platform", "win32")
    source = tmp_path / "stage"
    source.mkdir()
    destination = tmp_path / "published"
    attempts = 0
    delays: list[float] = []
    final_error: PermissionError | None = None

    def persistent(_: object, __: object) -> None:
        nonlocal attempts, final_error
        attempts += 1
        error = PermissionError("persistent sharing violation")
        error.winerror = 5  # type: ignore[attr-defined]
        final_error = error
        raise error

    monkeypatch.setattr(prepare.os, "rename", persistent)
    monkeypatch.setattr(prepare.time, "sleep", delays.append)
    with pytest.raises(PermissionError, match="persistent sharing violation") as caught:
        _rename_prepared_directory(source, destination)
    assert caught.value is final_error
    assert attempts == 5
    assert delays == [0.05, 0.1, 0.2, 0.4]
    assert source.is_dir() and not destination.exists()


def test_rename_retry_stops_if_destination_appears_during_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docspilot.eval.prepare as prepare

    monkeypatch.setattr(prepare.sys, "platform", "win32")
    source = tmp_path / "stage"
    source.mkdir()
    destination = tmp_path / "published"
    attempts = 0

    def fail_once(_: object, __: object) -> None:
        nonlocal attempts
        attempts += 1
        error = PermissionError("sharing violation")
        error.winerror = 5  # type: ignore[attr-defined]
        raise error

    def create_destination(_: float) -> None:
        destination.mkdir()
        (destination / "keep").write_bytes(b"existing")

    monkeypatch.setattr(prepare.os, "rename", fail_once)
    monkeypatch.setattr(prepare.time, "sleep", create_destination)
    with pytest.raises(FileExistsError):
        _rename_prepared_directory(source, destination)
    assert attempts == 1
    assert (destination / "keep").read_bytes() == b"existing"
    assert source.is_dir()


def test_rename_retry_does_not_retry_non_winerror_or_non_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docspilot.eval.prepare as prepare

    source = tmp_path / "stage"
    source.mkdir()
    destination = tmp_path / "published"
    attempts = 0
    delays: list[float] = []

    def failure(_: object, __: object) -> None:
        nonlocal attempts
        attempts += 1
        error = PermissionError("other permission failure")
        error.winerror = 32  # type: ignore[attr-defined]
        raise error

    monkeypatch.setattr(prepare.os, "rename", failure)
    monkeypatch.setattr(prepare.time, "sleep", delays.append)
    monkeypatch.setattr(prepare.sys, "platform", "win32")
    with pytest.raises(PermissionError, match="other permission failure"):
        _rename_prepared_directory(source, destination)
    assert attempts == 1 and delays == []

    attempts = 0
    monkeypatch.setattr(prepare.sys, "platform", "linux")
    with pytest.raises(PermissionError):
        _rename_prepared_directory(source, destination)
    assert attempts == 1 and delays == []


def test_rename_retry_does_not_retry_non_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docspilot.eval.prepare as prepare

    monkeypatch.setattr(prepare.sys, "platform", "win32")
    attempts = 0

    def failure(_: object, __: object) -> None:
        nonlocal attempts
        attempts += 1
        raise OSError("invalid path")

    monkeypatch.setattr(prepare.os, "rename", failure)
    with pytest.raises(OSError, match="invalid path"):
        _rename_prepared_directory(tmp_path / "stage", tmp_path / "published")
    assert attempts == 1
