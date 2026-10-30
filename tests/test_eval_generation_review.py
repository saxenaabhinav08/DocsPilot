"""Offline fake-provider and interactive review tests for M4a dataset workflows."""

import asyncio
import hashlib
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
    append_jsonl,
    corpus_version,
    file_sha256,
    write_jsonl,
)
from docspilot.eval.generation import (
    _prompt,
    _select_exclusions,
    _select_sections,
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


def test_prompt_excludes_prior_questions_in_stable_order() -> None:
    """A batch prompt carries sorted, explicit same-stratum exclusions."""
    corpus = pinned_fixture()
    sections = _select_sections(corpus.sections, "fastapi", "factual_lookup", 42, 0)
    first = _prompt(
        "fastapi",
        "factual_lookup",
        sections,
        1,
        excluded_questions=["How does the endpoint parse values?", "What type is returned?"],
    )
    second = _prompt(
        "fastapi",
        "factual_lookup",
        sections,
        1,
        excluded_questions=["What type is returned?", "How does the endpoint parse values?"],
    )

    assert first == second
    assert first[1].index("How does the endpoint parse values?") < first[1].index(
        "What type is returned?"
    )
    assert "Do not repeat or lightly rephrase" in first[1]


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
        self.prompts: list[str] = []
        self.requests: list[GenerationRequest] = []
        self.temperatures: list[float | None] = []

    async def stream(self, request: GenerationRequest):
        """Return schema-shaped output without network or provider SDK access."""
        self.calls += 1
        self.prompts.append(request.prompt)
        self.requests.append(request)
        self.temperatures.append(request.temperature)
        match = re.search(
            r"Create exactly (\d+) candidates for source=(\w+), category=(\w+)", request.prompt
        )
        assert match is not None
        count, source, category = int(match.group(1)), match.group(2), match.group(3)
        exclusion_match = re.search(
            r"EXCLUDED QUESTIONS \(sorted snapshot\): (\[.*?\])\n", request.prompt
        )
        excluded = set(json.loads(exclusion_match.group(1))) if exclusion_match else set()
        records: list[dict[str, Any]] = []
        for index in range(count):
            if category == "unanswerable":
                question = f"Could {source} provide a lunar calendar integration for developers?"
                suffix = 1
                while question in excluded:
                    question = (
                        f"Could {source} provide lunar calendar integration variant {suffix}?"
                    )
                    suffix += 1
                excluded.add(question)
                records.append(
                    {
                        "question": question,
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
            question = f"How can a developer use {source} for {category}?"
            suffix = 1
            while question in excluded:
                question = f"How can a developer use {source} for {category}, variant {suffix}?"
                suffix += 1
            excluded.add(question)
            records.append(
                {
                    "question": question,
                    "gold_evidence": evidence,
                    "reference_answer": (
                        f"{source} supports the documented behavior in case {index}."
                    ),
                }
            )
        text = json.dumps(records)
        yield ProviderChunk(text, prompt_tokens=10, completion_tokens=20)


class UniqueQuestionEmbedder:
    """Return deterministic one-hot vectors so fixtures dedupe exact repeats only."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        indexes = {text: index for index, text in enumerate(dict.fromkeys(texts))}
        for text in texts:
            index = indexes[text]
            vector = [0.0] * len(indexes)
            vector[index] = 1.0
            vectors.append(vector)
        return vectors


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
            question_embedder=UniqueQuestionEmbedder(),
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
            question_embedder=UniqueQuestionEmbedder(),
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
    assert all(item.generated_with.temperature is None for item in candidates)
    assert all(temperature is None for temperature in generator.temperatures)


def test_exclusions_are_stratum_limited_sorted_and_budgeted() -> None:
    """Only a stable bounded set from matching source/category enters the next prompt."""
    matching = make_review_item("fastapi", "tuning", 0).model_copy(
        update={"question": "Which setting configures path validation?"}
    )
    other_source = make_review_item("pydantic", "tuning", 1)
    other_category = make_review_item("fastapi", "test", 2).model_copy(
        update={"category": "unanswerable", "answerable": False, "gold_evidence": []}
    )
    candidates = [matching, other_source, other_category]

    selected = _select_exclusions(
        candidates,
        source="fastapi",
        category="factual_lookup",
        max_questions=40,
        token_budget=20,
    )

    assert selected == [matching.question]
    assert (
        _select_exclusions([matching], source="fastapi", category="factual_lookup", max_questions=0)
        == []
    )


def test_seeded_section_sampling_changes_by_batch_and_is_reproducible() -> None:
    """Batch index diversifies selected sections deterministically."""
    sections = pinned_fixture().sections
    batch_zero = _select_sections(sections, "fastapi", "factual_lookup", 42, 0)
    batch_one = _select_sections(sections, "fastapi", "factual_lookup", 42, 1)

    assert batch_zero != batch_one
    assert batch_zero == _select_sections(sections, "fastapi", "factual_lookup", 42, 0)
    assert batch_one == _select_sections(sections, "fastapi", "factual_lookup", 42, 1)


def test_fake_generator_uses_exclusions_to_yield_a_new_question() -> None:
    """The offline fake obeys the same exclusion contract as the provider prompt."""
    sections = _select_sections(pinned_fixture().sections, "fastapi", "factual_lookup", 42, 0)
    prior = "How can a developer use fastapi for factual_lookup?"
    _, prompt = _prompt("fastapi", "factual_lookup", sections, 1, excluded_questions=[prior])
    generator = FakeDatasetGenerator()
    request = GenerationRequest(prompt, "system", "fake", None, 100, None)

    async def generated_question() -> str:
        async for chunk in generator.stream(request):
            return json.loads(chunk.text)[0]["question"]
        raise AssertionError("fake generator returned no response")

    assert asyncio.run(generated_question()) != prior


def test_append_jsonl_preserves_existing_bytes_and_only_appends(tmp_path: Path) -> None:
    """Candidate progress is append-only and leaves every prior byte intact."""
    path = tmp_path / "raw_candidates.jsonl"
    first = make_review_item("fastapi", "tuning", 0)
    second = make_review_item("pydantic", "tuning", 1)
    append_jsonl(path, [first])
    old_bytes = path.read_bytes()
    old_hash = hashlib.sha256(old_bytes).hexdigest()

    append_jsonl(path, [second])

    assert path.read_bytes().startswith(old_bytes)
    assert hashlib.sha256(path.read_bytes()[: len(old_bytes)]).hexdigest() == old_hash


def test_crash_resume_reuses_identical_batch_cache_without_provider_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash before append replays the same snapshotted prompt from disk cache."""
    corpus = pinned_fixture()
    dataset = tmp_path / "dataset"
    settings = Settings(
        generation_cache_path=str(tmp_path / "cache.sqlite3"),
        generation_gemini_api_key=None,
        generation_gemini_rpm=100,
    )
    generator = FakeDatasetGenerator()
    cache = GenerationCache(tmp_path / "cache.sqlite3")
    cache_keys: list[str] = []
    cache_hits: list[str] = []
    original_get = cache.get

    def record_cache_access(key: str):
        cache_keys.append(key)
        response = original_get(key)
        if response is not None:
            cache_hits.append(key)
        return response

    monkeypatch.setattr(cache, "get", record_cache_access)
    real_append = append_jsonl
    append_attempts = 0

    def fail_first_append(path: Path, items: list[DatasetItem]) -> None:
        nonlocal append_attempts
        append_attempts += 1
        if append_attempts == 1:
            raise OSError("simulated interruption before candidate append")
        real_append(path, items)

    monkeypatch.setattr("docspilot.eval.generation.append_jsonl", fail_first_append)
    with pytest.raises(OSError, match="simulated interruption"):
        asyncio.run(
            generate_candidates(
                settings=settings,
                corpus=corpus,
                dataset_dir=dataset,
                target=350,
                batch_size=350,
                seed=42,
                generator=generator,
                cache=cache,
                question_embedder=UniqueQuestionEmbedder(),
            )
        )
    first_request = generator.requests[0]
    first_prompt_hash = hashlib.sha256(
        (first_request.system + "\n" + first_request.prompt).encode()
    ).hexdigest()
    monkeypatch.setattr("docspilot.eval.generation.append_jsonl", real_append)

    result = asyncio.run(
        generate_candidates(
            settings=settings,
            corpus=corpus,
            dataset_dir=dataset,
            target=350,
            batch_size=350,
            seed=42,
            generator=generator,
            cache=cache,
            question_embedder=UniqueQuestionEmbedder(),
        )
    )

    assert len(result) == 350
    assert generator.calls == 14
    assert result[0].generated_with.prompt_hash == first_prompt_hash
    assert cache_hits[0] == cache_keys[0]
    assert append_attempts == 1


def test_generation_stops_when_duplicate_rate_exceeds_threshold(tmp_path: Path) -> None:
    """A duplicate-only provider batch stops cleanly and preserves saved candidate bytes."""
    corpus = pinned_fixture()
    dataset = tmp_path / "evals" / "datasets"
    dataset.mkdir(parents=True)
    existing = make_review_item("fastapi", "tuning", 0).model_copy(
        update={"corpus_version": corpus.corpus_version}
    )
    raw = dataset / "raw_candidates.jsonl"
    write_jsonl(raw, [existing])
    saved_hash = file_sha256(raw)

    class DuplicateGenerator(FakeDatasetGenerator):
        async def stream(self, request: GenerationRequest):
            self.calls += 1
            payload = {
                "question": existing.question,
                "gold_evidence": [
                    {
                        "source": "fastapi",
                        "url": "https://docs.example/fastapi/1",
                        "heading_path": ["Section 1"],
                        "quote": QUOTES["fastapi"],
                    }
                ],
                "reference_answer": "A documented answer.",
            }
            yield ProviderChunk(json.dumps([payload]), prompt_tokens=1, completion_tokens=1)

    settings = Settings(
        generation_cache_path=str(tmp_path / "cache.sqlite3"),
        generation_gemini_api_key=None,
        generation_gemini_rpm=100,
    )
    with pytest.raises(RuntimeError, match="duplicate rate"):
        asyncio.run(
            generate_candidates(
                settings=settings,
                corpus=corpus,
                dataset_dir=dataset,
                target=350,
                batch_size=350,
                seed=42,
                generator=DuplicateGenerator(),
                cache=GenerationCache(tmp_path / "cache.sqlite3"),
                question_embedder=UniqueQuestionEmbedder(),
            )
        )
    assert file_sha256(raw) == saved_hash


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
