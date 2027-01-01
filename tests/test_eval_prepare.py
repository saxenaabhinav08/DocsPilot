"""Hermetic tests for local-only provisional eval preparation."""

import builtins
import hashlib
import io
import json
import os
import socket
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, NoReturn

import httpx
import pytest
import yaml

from docspilot import cli
from docspilot.eval import prepare, review
from docspilot.eval.corpus import PinnedCorpus, SourceSection
from docspilot.eval.dataset import (
    CandidatePayload,
    CorpusPin,
    DatasetItem,
    GeneratedWith,
    GoldEvidence,
    corpus_version,
    load_jsonl,
    make_item,
    write_jsonl,
)
from docspilot.generation import providers


class FixtureEmbedder:
    """Provide deterministic local vectors without importing a model runtime."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Keep each fixture question distinct during deduplication."""
        return [
            [float(index == other) for other in range(len(texts))] for index in range(len(texts))
        ]


def fixture_corpus() -> PinnedCorpus:
    """Create a pinned local corpus with rare terms on one retrievable page."""
    pin = CorpusPin(
        repo="https://example.invalid/docs.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="v1",
        license="MIT",
        commit="a" * 40,
    )
    pins = {"fastapi": pin}
    documents: dict[tuple[str, str], str] = {}
    sections: list[SourceSection] = []
    for index in range(55):
        url = f"https://docs.example/page-{index}"
        text = (
            "FastAPI validates path parameter values using declared Python types. "
            "rarealpha rarebeta"
            if index == 0
            else f"Generic documentation page number {index}."
        )
        documents[("fastapi", url)] = text
        sections.append(SourceSection("fastapi", url, ("Guide",), text, "v1", "MIT"))
    return PinnedCorpus(
        pins=pins,
        corpus_version=corpus_version(pins),
        documents=documents,
        sections=tuple(sections),
    )


def fixture_items() -> list[DatasetItem]:
    """Build candidates that exercise all three triage states and answerable filters."""
    source = "fastapi"
    url = "https://docs.example/page-0"
    generated = GeneratedWith(provider="gemini", model="fixture", prompt_hash="a" * 64)
    evidence = GoldEvidence(
        source=source,
        url=url,
        heading_path=["Guide"],
        quote="FastAPI validates path parameter values using declared Python types.",
    )
    return [
        make_item(
            CandidatePayload(
                question="How does FastAPI validate path parameter values?",
                gold_evidence=[evidence],
                reference_answer="It uses declared Python types.",
            ),
            source=source,
            category="factual_lookup",
            answerable=True,
            generated_with=generated,
            corpus_version_value=corpus_version(fixture_corpus().pins),
        ),
        make_item(
            CandidatePayload(question="rarealpha rarebeta"),
            source=source,
            category="unanswerable",
            answerable=False,
            generated_with=generated,
            corpus_version_value=corpus_version(fixture_corpus().pins),
        ),
        make_item(
            CandidatePayload(question="rarealpha moonphase"),
            source=source,
            category="unanswerable",
            answerable=False,
            generated_with=generated,
            corpus_version_value=corpus_version(fixture_corpus().pins),
        ),
        make_item(
            CandidatePayload(question="moonphase nebula"),
            source=source,
            category="unanswerable",
            answerable=False,
            generated_with=generated,
            corpus_version_value=corpus_version(fixture_corpus().pins),
        ),
    ]


def setup_dataset(root: Path) -> tuple[Path, PinnedCorpus, list[DatasetItem]]:
    """Write a temporary candidate fixture and pin file, never the real dataset."""
    dataset_root = root / "evals" / "datasets"
    dataset_root.mkdir(parents=True)
    (dataset_root / "corpus-pins.yaml").write_text(
        yaml.safe_dump({"sources": {"fastapi": fixture_corpus().pins["fastapi"].model_dump()}}),
        encoding="utf-8",
    )
    candidates = fixture_items()
    write_jsonl(dataset_root / "raw_candidates.jsonl", candidates)
    return dataset_root, fixture_corpus(), candidates


def patch_local_prepare(monkeypatch: pytest.MonkeyPatch, corpus: PinnedCorpus) -> None:
    """Replace corpus checkout and the model with offline fixtures."""
    monkeypatch.setattr(prepare, "load_pinned_corpus", lambda *args, **kwargs: corpus)
    monkeypatch.setattr(
        prepare,
        "SentenceTransformerEmbedder",
        lambda model, *, local_files_only: FixtureEmbedder(),
    )


def test_eval_prepare_cli_works_with_network_and_provider_constructors_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI prepare path uses local filters only and leaves its input hash unchanged."""
    dataset_root, corpus, _ = setup_dataset(tmp_path)
    patch_local_prepare(monkeypatch, corpus)
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(cli, "_repository_root", lambda: root)
    monkeypatch.setattr(
        cli, "get_settings", lambda: type("S", (), {"embedding_model": "fixture"})()
    )
    monkeypatch.setattr(
        sys, "argv", ["docspilot", "eval-prepare", "--dataset-root", str(dataset_root)]
    )
    expected_name = (
        "provisional-"
        + hashlib.sha256((dataset_root / "raw_candidates.jsonl").read_bytes()).hexdigest()[:12]
    )

    def blocked(*args: Any, **kwargs: Any) -> NoReturn:
        raise AssertionError("provider or network path must not be called")

    monkeypatch.setattr(providers, "HttpGenerator", blocked)
    monkeypatch.setattr(providers, "GenerationCache", blocked)
    monkeypatch.setattr(providers, "RateLimiter", blocked)
    monkeypatch.setattr(httpx, "Client", blocked)
    monkeypatch.setattr(httpx, "AsyncClient", blocked)
    raw_path = dataset_root / "raw_candidates.jsonl"
    original_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()

    cli.main()

    assert (
        raw_path.read_bytes() and hashlib.sha256(raw_path.read_bytes()).hexdigest() == original_hash
    )
    output = capsys.readouterr().out
    assert "Prepared provisional review data:" in output
    assert (dataset_root / "prepared").is_dir()
    assert (dataset_root / "prepared" / expected_name).is_dir()


def test_prepare_is_byte_deterministic_refuses_overwrite_and_preserves_review_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fresh version directories are identical while prior review decisions remain untouched."""
    dataset_root, corpus, _ = setup_dataset(tmp_path)
    patch_local_prepare(monkeypatch, corpus)
    first = dataset_root / "prepared" / "version-one"
    second = dataset_root / "prepared" / "version-two"
    first, _ = prepare.prepare_dataset(
        dataset_root=dataset_root, corpus_cache=tmp_path / "corpora", rebuild_to=first
    )
    second, _ = prepare.prepare_dataset(
        dataset_root=dataset_root, corpus_cache=tmp_path / "corpora", rebuild_to=second
    )
    first_files = {
        path.relative_to(first): path.read_bytes() for path in first.rglob("*") if path.is_file()
    }
    second_files = {
        path.relative_to(second): path.read_bytes() for path in second.rglob("*") if path.is_file()
    }
    assert first_files == second_files

    decisions = first / "review_decisions.jsonl"
    decisions.write_text('{"decision":"keep"}\n', encoding="utf-8")
    decision_hash = hashlib.sha256(decisions.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError, match="--rebuild-to"):
        prepare.prepare_dataset(
            dataset_root=dataset_root, corpus_cache=tmp_path / "corpora", rebuild_to=first
        )
    assert hashlib.sha256(decisions.read_bytes()).hexdigest() == decision_hash


def test_prepare_atomic_failure_leaves_no_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed artifact write removes its temporary directory and publishes nothing."""
    dataset_root, corpus, _ = setup_dataset(tmp_path)
    patch_local_prepare(monkeypatch, corpus)
    destination = dataset_root / "prepared" / "failed"

    def fail_write(path: Path, items: list[DatasetItem]) -> None:
        path.write_text("partial", encoding="utf-8")
        raise RuntimeError("fixture write failure")

    monkeypatch.setattr(prepare, "write_jsonl", fail_write)
    with pytest.raises(RuntimeError, match="fixture write failure"):
        prepare.prepare_dataset(
            dataset_root=dataset_root, corpus_cache=tmp_path / "corpora", rebuild_to=destination
        )
    assert not destination.exists()
    assert not (dataset_root / "prepared").exists()


def _permission_error(winerror: int) -> PermissionError:
    error = PermissionError("simulated Windows rename denial")
    error.winerror = winerror
    return error


def _set_prepare_platform(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    from types import SimpleNamespace

    monkeypatch.setitem(prepare.__dict__, "sys", SimpleNamespace(platform=platform))


def test_prepare_directory_rename_retries_transient_windows_sharing_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient Windows sharing violation retries and publishes the directory."""
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "payload.txt").write_text("published", encoding="utf-8")
    destination = tmp_path / "prepared"
    real_replace = os.replace
    calls = 0
    delays: list[float] = []

    def transient_replace(source: Path, target: Path) -> None:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise _permission_error(5)
        real_replace(source, target)

    _set_prepare_platform(monkeypatch, "win32")
    monkeypatch.setattr(prepare.os, "replace", transient_replace)
    monkeypatch.setattr(time, "sleep", delays.append)

    prepare._replace_prepared_directory(staging, destination)

    assert calls == 3
    assert delays == [0.05, 0.1]
    assert (destination / "payload.txt").read_text(encoding="utf-8") == "published"
    assert not staging.exists()


def test_prepare_directory_rename_persistent_windows_sharing_violation_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persistent sharing violations re-raise after five attempts and preserve staging."""
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "payload.txt").write_text("staged", encoding="utf-8")
    destination = tmp_path / "prepared"
    failure = _permission_error(5)
    calls = 0
    delays: list[float] = []

    def persistent_replace(source: Path, target: Path) -> None:
        nonlocal calls
        calls += 1
        raise failure

    _set_prepare_platform(monkeypatch, "win32")
    monkeypatch.setattr(prepare.os, "replace", persistent_replace)
    monkeypatch.setattr(time, "sleep", delays.append)

    with pytest.raises(PermissionError) as raised:
        prepare._replace_prepared_directory(staging, destination)

    assert raised.value is failure
    assert calls == 5
    assert delays == [0.05, 0.1, 0.2, 0.4]
    assert (staging / "payload.txt").read_text(encoding="utf-8") == "staged"
    assert not destination.exists()


@pytest.mark.parametrize(
    ("platform", "failure"),
    [
        ("linux", _permission_error(5)),
        ("win32", _permission_error(13)),
        ("win32", FileNotFoundError("missing source directory")),
        ("win32", OSError("invalid path")),
    ],
)
def test_prepare_directory_rename_does_not_retry_other_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    failure: OSError,
) -> None:
    """Only Windows PermissionError with winerror 5 enters the retry loop."""
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "payload.txt").write_text("staged", encoding="utf-8")
    destination = tmp_path / "prepared"
    calls = 0
    delays: list[float] = []

    def failing_replace(source: Path, target: Path) -> None:
        nonlocal calls
        calls += 1
        raise failure

    _set_prepare_platform(monkeypatch, platform)
    monkeypatch.setattr(prepare.os, "replace", failing_replace)
    monkeypatch.setattr(time, "sleep", delays.append)

    with pytest.raises(type(failure)) as raised:
        prepare._replace_prepared_directory(staging, destination)

    assert raised.value is failure
    assert calls == 1
    assert delays == []
    assert (staging / "payload.txt").read_text(encoding="utf-8") == "staged"
    assert not destination.exists()


def test_prepare_directory_rename_aborts_if_destination_appears_during_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A destination created during backoff is never replaced by the retry."""
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "payload.txt").write_text("staged", encoding="utf-8")
    destination = tmp_path / "prepared"
    calls = 0
    delays: list[float] = []

    def failing_replace(source: Path, target: Path) -> None:
        nonlocal calls
        calls += 1
        raise _permission_error(5)

    def create_destination(delay: float) -> None:
        delays.append(delay)
        destination.mkdir()
        (destination / "protected.txt").write_text("keep", encoding="utf-8")

    _set_prepare_platform(monkeypatch, "win32")
    monkeypatch.setattr(prepare.os, "replace", failing_replace)
    monkeypatch.setattr(time, "sleep", create_destination)

    with pytest.raises(FileExistsError, match="appeared during rename retry"):
        prepare._replace_prepared_directory(staging, destination)

    assert calls == 1
    assert delays == [0.05]
    assert (destination / "protected.txt").read_text(encoding="utf-8") == "keep"
    assert (staging / "payload.txt").read_text(encoding="utf-8") == "staged"


def test_prepare_refuses_candidates_from_a_different_corpus_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mismatched corpus versions fail before any provisional directory is published."""
    dataset_root, corpus, candidates = setup_dataset(tmp_path)
    patch_local_prepare(monkeypatch, corpus)
    bad = candidates[0].model_copy(update={"corpus_version": "different-pin"})
    write_jsonl(dataset_root / "raw_candidates.jsonl", [bad])
    with pytest.raises(ValueError, match="do not match the locally pinned corpus"):
        prepare.prepare_dataset(dataset_root=dataset_root, corpus_cache=tmp_path / "corpora")
    assert not (dataset_root / "prepared").exists()


def test_prepared_files_load_in_eval_review_and_manifest_matches_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prepared data is review-loadable, tuning-only, unverified, and count-auditable."""
    dataset_root, corpus, candidates = setup_dataset(tmp_path)
    patch_local_prepare(monkeypatch, corpus)
    destination, manifest = prepare.prepare_dataset(
        dataset_root=dataset_root,
        corpus_cache=tmp_path / "corpora",
        rebuild_to=dataset_root / "prepared" / "reviewable",
    )
    prepared = load_jsonl(destination / "tuning.jsonl")
    triage = {
        record["id"]: record
        for record in (
            json.loads(line)
            for line in (destination / "unanswerable_triage.jsonl").read_text().splitlines()
        )
    }
    assert len(prepared) == 3
    assert all(item.split == "tuning" and item.verified is False for item in prepared)
    assert set(triage) == {item.id for item in candidates if not item.answerable}
    assert Counter(record["status"] for record in triage.values()) == {
        "screen_passed": 1,
        "manual_review_required": 1,
        "likely_answerable": 1,
    }
    counts = manifest["counts"]
    assert counts["prepared_items"] == len(prepared)
    assert counts["prepared_by_answerability"] == {"answerable": 1, "unanswerable": 2}
    assert counts["prepared_by_source"] == {"fastapi": 3}
    assert counts["triage_by_status"] == {
        "likely_answerable": 1,
        "manual_review_required": 1,
        "screen_passed": 1,
    }
    assert counts["deduplicated"] == 0
    assert manifest["current_minimums"]["would_be_met"] is False
    assert manifest["notice"] == "provisional: not finalized, minimums not applied"

    monkeypatch.setattr(review, "load_pinned_corpus", lambda *args, **kwargs: corpus)
    messages: list[str] = []
    review.review_dataset(
        dataset_dir=destination,
        corpus_cache=tmp_path / "corpora",
        pins_path=destination / "corpus-pins.yaml",
        reviewer="Smoke Test",
        final=True,
        input_fn=lambda _: "s",
        output=messages.append,
    )
    assert any("Review queue:" in message for message in messages)
    assert sum("Automatic screen passed (heuristic)" in message for message in messages) == 1
    assert (
        sum(
            "Manual review required: lexical evidence is inconclusive" in message
            for message in messages
        )
        == 1
    )
    assert sum("Likely answerable; excluded pending review" in message for message in messages) == 1


def test_prepare_default_schema_remains_v1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The default prepare path continues to emit the byte-compatible v1 header."""
    dataset_root, corpus, _ = setup_dataset(tmp_path)
    patch_local_prepare(monkeypatch, corpus)
    destination, _ = prepare.prepare_dataset(
        dataset_root=dataset_root,
        corpus_cache=tmp_path / "corpora",
        rebuild_to=dataset_root / "prepared" / "schema-v1",
    )
    header = json.loads((destination / "header.json").read_text(encoding="utf-8"))
    assert header["schema_version"] == "1.0"
    assert "answerability_policy_version" not in header


def test_real_prepared_directory_passes_tuning_guard_without_test_file_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real prepare output is tuning-reviewable; corrupting its marker refuses it."""
    dataset_root, corpus, _ = setup_dataset(tmp_path)
    patch_local_prepare(monkeypatch, corpus)

    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("network/provider constructor must not be called")

    monkeypatch.setattr(httpx, "Client", blocked)
    monkeypatch.setattr(httpx, "AsyncClient", blocked)
    monkeypatch.setattr(urllib.request, "urlopen", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(providers, "HttpGenerator", blocked)
    monkeypatch.setattr(providers, "GenerationCache", blocked)
    monkeypatch.setattr(providers, "RateLimiter", blocked)
    monkeypatch.setattr(review, "load_pinned_corpus", lambda *args, **kwargs: corpus)

    destination, manifest = prepare.prepare_dataset(
        dataset_root=dataset_root,
        corpus_cache=tmp_path / "corpora",
        rebuild_to=dataset_root / "prepared" / "tuning-reviewable",
    )
    assert manifest["notice"] == review._PROVISIONAL_NOTICE
    assert not review._dataset_is_sealed(destination)
    test_path = destination / "test.jsonl"
    before_test = (test_path.stat().st_size, test_path.stat().st_mtime_ns, test_path.read_bytes())
    loaded: list[str] = []
    original_load_jsonl = review.load_jsonl  # type: ignore[attr-defined]

    def tracking_load_jsonl(path: Path, *, final: bool = False) -> list[DatasetItem]:
        loaded.append(path.name)
        return original_load_jsonl(path, final=final)

    messages: list[str] = []
    actions = iter(["a", "q"])
    with monkeypatch.context() as guard:
        original_path_open: Any = Path.open
        original_builtin_open: Any = builtins.open
        original_io_open: Any = io.open
        original_os_open: Any = os.open

        def checked_path(file: object) -> None:
            try:
                path = Path(file)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return
            if path.name == "test.jsonl":
                raise AssertionError("test.jsonl must not be opened by tuning review")

        def guarded_path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
            checked_path(self)
            return original_path_open(self, *args, **kwargs)

        def guarded_builtin_open(file: object, *args: Any, **kwargs: Any) -> Any:
            checked_path(file)
            return original_builtin_open(file, *args, **kwargs)

        def guarded_io_open(file: object, *args: Any, **kwargs: Any) -> Any:
            checked_path(file)
            return original_io_open(file, *args, **kwargs)

        def guarded_os_open(file: object, *args: Any, **kwargs: Any) -> Any:
            checked_path(file)
            return original_os_open(file, *args, **kwargs)

        guard.setattr(Path, "open", guarded_path_open)
        guard.setattr(builtins, "open", guarded_builtin_open)
        guard.setattr(io, "open", guarded_io_open)
        guard.setattr(os, "open", guarded_os_open)
        guard.setattr(review, "load_jsonl", tracking_load_jsonl)
        review.review_tuning_only(
            dataset_dir=destination,
            corpus_cache=tmp_path / "corpora",
            pins_path=destination / "corpus-pins.yaml",
            reviewer="Fixture Reviewer",
            input_fn=lambda _: next(actions),
            output=messages.append,
        )
    assert loaded == ["tuning.jsonl"]
    assert any("Review queue:" in message for message in messages)
    assert (destination / "review_decisions.jsonl").is_file()
    reviewed_items = load_jsonl(destination / "tuning.jsonl")
    assert any(item.verified is True for item in reviewed_items)
    assert (test_path.stat().st_size, test_path.stat().st_mtime_ns, test_path.read_bytes()) == (
        before_test
    )

    manifest_path = destination / "manifest.json"
    altered_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    altered_manifest["notice"] = "provisional marker altered"
    manifest_path.write_text(json.dumps(altered_manifest), encoding="utf-8")
    assert review._dataset_is_sealed(destination)
    with monkeypatch.context() as guard:
        guard.setattr(
            review,
            "load_jsonl",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("tuning loader must not run for altered metadata")
            ),
        )
        with pytest.raises(PermissionError, match="create a new dataset version"):
            review.review_tuning_only(
                dataset_dir=destination,
                corpus_cache=tmp_path / "corpora",
                pins_path=destination / "corpus-pins.yaml",
                reviewer="Fixture Reviewer",
                input_fn=lambda _: "q",
                output=lambda _: None,
            )
