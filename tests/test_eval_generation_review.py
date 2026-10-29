"""Offline fake-provider and interactive review tests for M4a dataset workflows."""

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest

from docspilot.core.config import Settings
from docspilot.eval import review as review_module
from docspilot.eval.corpus import PinnedCorpus, SourceSection
from docspilot.eval.dataset import (
    CATEGORIES,
    CorpusPin,
    DatasetHeader,
    DatasetItem,
    GeneratedWith,
    GoldEvidence,
    corpus_version,
    file_sha256,
    write_jsonl,
)
from docspilot.eval.generation import (
    estimate_generation,
    generate_candidates,
    run_generation,
    strata_targets,
)
from docspilot.generation.providers import GenerationCache, GenerationRequest, ProviderChunk

QUOTES = {
    "fastapi": "FastAPI validates path parameter values using declared Python types.",
    "pydantic": "Pydantic validates input data and reports structured errors.",
}


def pinned_fixture() -> PinnedCorpus:
    """Build two local pinned corpora with two sections per source."""
    pins = {
        source: CorpusPin(
            repo=f"https://example/{source}.git",
            docs_path="docs",
            base_url=f"https://docs.example/{source}",
            version="fixture-v1",
            license="MIT",
            commit=("a" if source == "fastapi" else "b") * 40,
        )
        for source in ("fastapi", "pydantic")
    }
    sections = tuple(
        SourceSection(
            source=source,
            url=f"https://docs.example/{source}/{index}",
            heading_path=(f"Section {index}",),
            text=f"{QUOTES[source]} Example material {index}.",
            version="fixture-v1",
            license="MIT",
        )
        for source in pins
        for index in (1, 2)
    )
    documents = {(section.source, section.url): section.text for section in sections}
    return PinnedCorpus(pins, corpus_version(pins), documents, sections)


class FakeDatasetGenerator:
    """Fake adapter that turns each constrained generation prompt into JSON records."""

    provider = "gemini"
    model = "gemini-fixture"
    thinking_config: dict[str, str | int] | None = {"thinkingLevel": "minimal"}

    def __init__(self) -> None:
        self.calls = 0

    async def stream(self, request: GenerationRequest):
        """Return schema-shaped output without network or provider SDK access."""
        self.calls += 1
        match = re.search(
            r"Create exactly (\d+) candidates for source=(\w+), category=(\w+)", request.prompt
        )
        assert match is not None
        count, source, category = int(match.group(1)), match.group(2), match.group(3)
        records: list[dict[str, Any]] = []
        for index in range(count):
            if category == "unanswerable":
                records.append(
                    {
                        "question": (
                            f"Could {source} provide a moon calendar feature in case {index}?"
                        ),
                        "gold_evidence": [],
                        "reference_answer": "",
                    }
                )
                continue
            evidence = [
                {
                    "source": source,
                    "url": f"https://docs.example/{source}/{section_index}",
                    "heading_path": [f"Section {section_index}"],
                    "quote": QUOTES[source],
                }
                for section_index in ((1, 2) if category == "multi_chunk_synthesis" else (1,))
            ]
            records.append(
                {
                    "question": f"How can a developer use {source} for {category} case {index}?",
                    "gold_evidence": evidence,
                    "reference_answer": (
                        f"{source} supports the documented behavior in case {index}."
                    ),
                }
            )
        text = json.dumps(records)
        yield ProviderChunk(text, prompt_tokens=10, completion_tokens=20)


def make_review_item(source: str, split: str, ordinal: int) -> DatasetItem:
    """Build review fixtures using a pinned source quote."""
    category = "unanswerable" if ordinal == 2 else "factual_lookup"
    answerable = category != "unanswerable"
    return DatasetItem(
        id=f"review-{ordinal}",
        question=f"How does {source} document review fixture {ordinal}?",
        category=category,
        answerable=answerable,
        source=source,
        gold_evidence=(
            [
                GoldEvidence(
                    source=source,
                    url=f"https://docs.example/{source}/1",
                    heading_path=["Section 1"],
                    quote=QUOTES[source],
                )
            ]
            if answerable
            else []
        ),
        reference_answer=f"Reference {ordinal}" if answerable else "",
        split=split,  # type: ignore[arg-type]
        generated_with=GeneratedWith(provider="gemini", model="fixture", prompt_hash="f" * 64),
        corpus_version="fixture-corpus",
    )


def test_candidate_generation_is_batched_resumable_and_uses_fake_adapter(tmp_path: Path) -> None:
    """Synthetic generation saves complete strata and does not repeat completed calls."""
    corpus = pinned_fixture()
    generator = FakeDatasetGenerator()
    cache = GenerationCache(tmp_path / "generation.sqlite3")
    settings = Settings(
        generation_gemini_api_key=None,
        generation_cache_path=str(tmp_path / "generation.sqlite3"),
        generation_gemini_rpm=100,
    )
    target = sum(strata_targets(350).values())
    quotas = strata_targets(target)
    estimate_calls, _ = estimate_generation(quotas, batch_size=350, rpm=100)
    assert estimate_calls == 14

    candidates = asyncio.run(
        generate_candidates(
            settings=settings,
            corpus=corpus,
            dataset_dir=tmp_path,
            target=target,
            batch_size=350,
            seed=42,
            generator=generator,
            cache=cache,
        )
    )
    first_call_count = generator.calls
    resumed = asyncio.run(
        generate_candidates(
            settings=settings,
            corpus=corpus,
            dataset_dir=tmp_path,
            target=target,
            batch_size=350,
            seed=42,
            generator=generator,
            cache=cache,
        )
    )

    assert len(candidates) == 350
    assert first_call_count == 14
    assert generator.calls == first_call_count
    assert resumed == candidates
    assert {item.source for item in candidates} == {"fastapi", "pydantic"}
    assert {item.category for item in candidates} == set(CATEGORIES)
    assert all(item.corpus_version == corpus.corpus_version for item in candidates)
    assert all(len(item.generated_with.prompt_hash) == 64 for item in candidates)


def test_generation_requires_confirmation_after_call_and_duration_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Preflight reports the plan and stops before corpus access or provider calls."""

    def unexpected_corpus_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("corpus fetch must wait for --confirm")

    monkeypatch.setattr("docspilot.eval.generation.load_pinned_corpus", unexpected_corpus_load)
    with pytest.raises(SystemExit, match="--confirm"):
        run_generation(
            settings=Settings(generation_gemini_api_key=None, generation_gemini_rpm=5),
            pins_path=tmp_path / "pins.yaml",
            cache_dir=tmp_path / "corpora",
            dataset_dir=tmp_path / "dataset",
            target=350,
            batch_size=5,
            seed=42,
            confirm=False,
        )
    calls, _ = estimate_generation(strata_targets(350), batch_size=5, rpm=5)
    assert f"estimated_provider_calls={calls}" in capsys.readouterr().out


def test_review_resumes_and_only_accept_or_edit_marks_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Human decisions persist across invocations; skip/quit do not verify records."""
    corpus = pinned_fixture()
    dataset_dir = tmp_path / "evals" / "datasets"
    dataset_dir.mkdir(parents=True)
    items = [
        make_review_item("fastapi", "tuning", 0),
        make_review_item("pydantic", "test", 1),
        make_review_item("fastapi", "test", 2),
    ]
    tuning = [item for item in items if item.split == "tuning"]
    test = [item for item in items if item.split == "test"]
    write_jsonl(dataset_dir / "tuning.jsonl", tuning)
    write_jsonl(dataset_dir / "test.jsonl", test)
    header = DatasetHeader(
        schema_version="1.0",
        dataset_version="m4a-1",
        corpus_version=corpus.corpus_version,
        seed=42,
        test_fraction=0.3,
        corpora=corpus.pins,
        files={
            "tuning.jsonl": file_sha256(dataset_dir / "tuning.jsonl"),
            "test.jsonl": file_sha256(dataset_dir / "test.jsonl"),
        },
    )
    (dataset_dir / "header.json").write_text(header.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(review_module, "load_pinned_corpus", lambda *args, **kwargs: corpus)

    first_inputs = iter(["s", "a", "q"])
    review_module.review_dataset(
        dataset_dir=dataset_dir,
        corpus_cache=tmp_path / "corpora",
        pins_path=tmp_path / "pins.yaml",
        reviewer="Reviewer One",
        final=True,
        input_fn=lambda _: next(first_inputs),
        output=lambda _: None,
    )
    first_saved = [
        *review_module.load_jsonl(dataset_dir / "tuning.jsonl"),
        *review_module.load_jsonl(dataset_dir / "test.jsonl", final=True),
    ]
    assert sum(item.verified for item in first_saved) == 1
    assert all(item.verified_by == "Reviewer One" for item in first_saved if item.verified)
    assert all(item.verified_at is not None for item in first_saved if item.verified)

    second_inputs = iter(
        ["e", json.dumps({"question": "Reviewer edited this realistic developer question?"}), "q"]
    )
    review_module.review_dataset(
        dataset_dir=dataset_dir,
        corpus_cache=tmp_path / "corpora",
        pins_path=tmp_path / "pins.yaml",
        reviewer="Reviewer Two",
        final=True,
        input_fn=lambda _: next(second_inputs),
        output=lambda _: None,
    )
    final_items = [
        *review_module.load_jsonl(dataset_dir / "tuning.jsonl"),
        *review_module.load_jsonl(dataset_dir / "test.jsonl", final=True),
    ]
    verified = [item for item in final_items if item.verified]
    assert len(verified) == 2
    assert any(item.question.startswith("Reviewer edited") for item in verified)
    assert all(item.verified_by in {"Reviewer One", "Reviewer Two"} for item in verified)


def test_review_requires_final_flag_for_sealed_test(tmp_path: Path) -> None:
    """The review command explicitly acknowledges that it includes sealed test records."""
    with pytest.raises(PermissionError, match="--final"):
        review_module.review_dataset(
            dataset_dir=tmp_path,
            corpus_cache=tmp_path,
            pins_path=tmp_path / "pins.yaml",
            reviewer="Reviewer",
            final=False,
        )
