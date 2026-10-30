"""Versioned evaluation dataset schemas, filters, splits, and review ordering."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from docspilot.ingest.models import Chunk

Category = Literal[
    "factual_lookup",
    "how_to_multi_step",
    "multi_chunk_synthesis",
    "code_example_request",
    "ambiguous",
    "version_specific",
    "unanswerable",
]
Split = Literal["tuning", "test"]
Stratum = tuple[str, Category, bool]
SPLITS: tuple[Split, ...] = ("tuning", "test")
CATEGORIES: tuple[Category, ...] = (
    "factual_lookup",
    "how_to_multi_step",
    "multi_chunk_synthesis",
    "code_example_request",
    "ambiguous",
    "version_specific",
    "unanswerable",
)
SOURCES = ("fastapi", "pydantic")
MIN_QUESTION_CHARS = 15
MAX_QUESTION_CHARS = 500
DUPLICATE_COSINE_THRESHOLD = 0.92


class GoldEvidence(BaseModel):
    """A document-level evidence span used across chunking strategies."""

    model_config = ConfigDict(extra="forbid")

    source: str
    url: str
    heading_path: list[str]
    quote: str = Field(min_length=1)


class GeneratedWith(BaseModel):
    """Provider identity and prompt digest for synthetic data provenance."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    prompt_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    temperature: float | None = None


class DatasetItem(BaseModel):
    """Validated item stored in the versioned JSONL dataset."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    category: Category
    answerable: bool
    source: str
    gold_evidence: list[GoldEvidence]
    reference_answer: str
    split: Split
    verified: bool = False
    verified_by: str | None = None
    verified_at: datetime | None = None
    generated_with: GeneratedWith
    corpus_version: str

    @model_validator(mode="after")
    def validate_answerable_category(self) -> DatasetItem:
        """Keep the unanswerable category aligned with the answerability label."""
        if (self.category == "unanswerable") != (not self.answerable):
            raise ValueError("The unanswerable category must have answerable=false, and vice versa")
        return self


class CorpusPin(BaseModel):
    """Immutable source repository revision used to create data."""

    model_config = ConfigDict(extra="forbid")

    repo: str
    docs_path: str
    base_url: str
    version: str
    license: str
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")


class DatasetHeader(BaseModel):
    """Dataset metadata and hashes for the separated tuning and sealed test files."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    dataset_version: str
    corpus_version: str
    seed: int
    test_fraction: float
    corpora: dict[str, CorpusPin]
    files: dict[str, str]


class QuestionEmbedder(Protocol):
    """Local vector encoder used only to detect near-duplicate questions."""

    def encode(self, texts: list[str]) -> Sequence[Sequence[float]]:
        """Return one vector per input string."""


class CorpusPassage(BaseModel):
    """Document passage used for automatic unanswerable-question screening."""

    source: str
    url: str
    text: str


class DatasetCounts(TypedDict):
    """Generated category, split, source, and verification counts."""

    total: int
    by_category: dict[str, int]
    by_split: dict[str, int]
    by_source: dict[str, int]
    verified: int
    unverified: int
    answerable: int
    unanswerable: int


class CorpusSearcher(Protocol):
    """Local retriever protocol for checking generated unanswerable candidates."""

    def top_score(self, source: str, question: str) -> tuple[float, str | None]:
        """Return the strongest source-local document score and URL, if present."""


class LocalBM25Searcher:
    """Small source-local BM25 index over pinned documentation sections."""

    def __init__(self, passages: Sequence[CorpusPassage]) -> None:
        """Build per-source indexes from local corpus text without network access."""
        from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

        from docspilot.retrieval.engine import tokenize

        self._tokenize = tokenize
        self._indexes: dict[str, tuple[object, list[CorpusPassage]]] = {}
        for source in SOURCES:
            selected = [passage for passage in passages if passage.source == source]
            tokenized = [tokenize(passage.text) for passage in selected]
            usable = [
                (passage, tokens)
                for passage, tokens in zip(selected, tokenized, strict=True)
                if tokens
            ]
            if usable:
                corpus, tokens = zip(*usable, strict=True)
                self._indexes[source] = (BM25Okapi(list(tokens)), list(corpus))

    def top_score(self, source: str, question: str) -> tuple[float, str | None]:
        """Score a question against source passages and return its best document."""
        index = self._indexes.get(source)
        query_tokens = self._tokenize(question)
        if index is None or not query_tokens:
            return 0.0, None
        bm25, passages = index
        scores = bm25.get_scores(query_tokens)  # type: ignore[attr-defined]
        best = max(range(len(scores)), key=scores.__getitem__)
        return float(scores[best]), passages[best].url


class CandidatePayload(BaseModel):
    """Untrusted structured model output before local metadata is attached."""

    model_config = ConfigDict(extra="forbid")

    question: str
    gold_evidence: list[GoldEvidence] = Field(default_factory=list)
    reference_answer: str = ""


class FilterReport(BaseModel):
    """Counts for each automatic filter stage."""

    input_count: int
    dropped: dict[str, int]
    output_count: int


def corpus_version(pins: Mapping[str, CorpusPin]) -> str:
    """Build a stable dataset corpus identifier from all source revision pins."""
    revisions = "-".join(f"{source}-{pin.commit[:12]}" for source, pin in sorted(pins.items()))
    return f"docs-{revisions}"


def make_item(
    payload: CandidatePayload,
    *,
    source: str,
    category: Category,
    answerable: bool,
    generated_with: GeneratedWith,
    corpus_version_value: str,
) -> DatasetItem:
    """Attach deterministic IDs and trusted generation metadata to one candidate."""
    identity = "\n".join(
        [
            source,
            category,
            payload.question.strip(),
            *(e.url + e.quote for e in payload.gold_evidence),
        ]
    )
    identifier = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
    return DatasetItem(
        id=identifier,
        question=payload.question.strip(),
        category=category,
        answerable=answerable,
        source=source,
        gold_evidence=payload.gold_evidence if answerable else [],
        reference_answer=payload.reference_answer.strip() if answerable else "",
        split="tuning",
        generated_with=generated_with,
        corpus_version=corpus_version_value,
    )


def question_text_filter(items: Sequence[DatasetItem]) -> tuple[list[DatasetItem], dict[str, int]]:
    """Remove empty, too-short, and too-long questions with a per-rule tally."""
    dropped = {"empty_question": 0, "question_too_short": 0, "question_too_long": 0}
    kept: list[DatasetItem] = []
    for item in items:
        question = item.question.strip()
        if not question:
            dropped["empty_question"] += 1
        elif len(question) < MIN_QUESTION_CHARS:
            dropped["question_too_short"] += 1
        elif len(question) > MAX_QUESTION_CHARS:
            dropped["question_too_long"] += 1
        else:
            kept.append(item)
    return kept, dropped


def evidence_exists(
    item: DatasetItem,
    documents: Mapping[tuple[str, str], str],
    section_paths: Mapping[tuple[str, str], set[tuple[str, ...]]] | None = None,
) -> bool:
    """Require each answerable evidence quote to occur verbatim in its pinned document."""
    if not item.answerable:
        return not item.gold_evidence
    return bool(item.gold_evidence) and all(
        len(re.findall(r"[\w'-]+", evidence.quote)) >= 3
        and evidence.quote in documents.get((evidence.source, evidence.url), "")
        and (
            section_paths is None
            or tuple(evidence.heading_path)
            in section_paths.get((evidence.source, evidence.url), set())
        )
        for evidence in item.gold_evidence
    )


def filter_evidence(
    items: Sequence[DatasetItem],
    documents: Mapping[tuple[str, str], str],
    section_paths: Mapping[tuple[str, str], set[tuple[str, ...]]] | None = None,
) -> tuple[list[DatasetItem], int]:
    """Drop answerable candidates with missing or hallucinated verbatim evidence."""
    kept = [item for item in items if evidence_exists(item, documents, section_paths)]
    return kept, len(items) - len(kept)


def filter_reference_answers(items: Sequence[DatasetItem]) -> tuple[list[DatasetItem], int]:
    """Drop answerable candidates without a reference answer."""
    kept = [item for item in items if not item.answerable or item.reference_answer.strip()]
    return kept, len(items) - len(kept)


def filter_unanswerable(
    items: Sequence[DatasetItem],
    searcher: CorpusSearcher,
    *,
    strong_evidence_threshold: float,
) -> tuple[list[DatasetItem], int, list[dict[str, object]]]:
    """Screen unanswerable candidates with pinned-corpus BM25 and flag them for review."""
    kept: list[DatasetItem] = []
    checks: list[dict[str, object]] = []
    dropped = 0
    for item in items:
        if item.answerable:
            kept.append(item)
            continue
        score, url = searcher.top_score(item.source, item.question)
        strong = score >= strong_evidence_threshold
        checks.append(
            {
                "id": item.id,
                "bm25_top_score": score,
                "top_url": url,
                "strong_evidence_found": strong,
                "human_review_required": True,
            }
        )
        if strong:
            dropped += 1
        else:
            kept.append(item)
    return kept, dropped, checks


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Compute cosine similarity for local question embeddings."""
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def deduplicate_questions(
    items: Sequence[DatasetItem],
    embedder: QuestionEmbedder,
    *,
    threshold: float = DUPLICATE_COSINE_THRESHOLD,
) -> tuple[list[DatasetItem], int]:
    """Greedily retain the first item in each local embedding near-duplicate cluster."""
    if not items:
        return [], 0
    vectors = embedder.encode([item.question for item in items])
    if len(vectors) != len(items):
        raise ValueError("Question embedder returned a different number of vectors")
    kept: list[DatasetItem] = []
    kept_vectors: list[Sequence[float]] = []
    dropped = 0
    for item, vector in zip(items, vectors, strict=True):
        if any(_cosine(vector, prior) >= threshold for prior in kept_vectors):
            dropped += 1
        else:
            kept.append(item)
            kept_vectors.append(vector)
    return kept, dropped


def append_jsonl(path: Path, items: Sequence[DatasetItem]) -> None:
    """Append validated records without rewriting previously saved candidate bytes."""
    if not items:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as output:
        output.write("".join(item.model_dump_json() + "\n" for item in items))


def filter_candidates(
    items: Sequence[DatasetItem],
    documents: Mapping[tuple[str, str], str],
    searcher: CorpusSearcher,
    embedder: QuestionEmbedder,
    *,
    strong_evidence_threshold: float,
    section_paths: Mapping[tuple[str, str], set[tuple[str, ...]]] | None = None,
) -> tuple[list[DatasetItem], FilterReport, list[dict[str, object]]]:
    """Run all automatic filters before anything enters the human-review queue."""
    dropped: dict[str, int] = {}
    current, tallies = question_text_filter(items)
    dropped.update(tallies)
    current, count = filter_reference_answers(current)
    dropped["missing_reference_answer"] = count
    current, count = filter_evidence(current, documents, section_paths)
    dropped["invalid_or_missing_evidence"] = count
    current, count, checks = filter_unanswerable(
        current, searcher, strong_evidence_threshold=strong_evidence_threshold
    )
    dropped["unanswerable_with_strong_retrieval_evidence"] = count
    current, count = deduplicate_questions(current, embedder)
    dropped["near_duplicate_question"] = count
    report = FilterReport(input_count=len(items), dropped=dropped, output_count=len(current))
    return current, report, checks


def overlaps_evidence(chunk: Chunk, evidence: GoldEvidence, *, min_word_overlap: int = 2) -> bool:
    """Match a retrieved chunk to a document-level evidence span across chunk strategies."""
    if (chunk.source, chunk.url) != (evidence.source, evidence.url):
        return False
    quote_words = re.findall(r"[\w'-]+", evidence.quote.casefold())
    chunk_words = re.findall(r"[\w'-]+", chunk.text.casefold())
    if not quote_words or not chunk_words:
        return False
    required = min(min_word_overlap, len(quote_words))
    chunk_windows = {
        tuple(chunk_words[index : index + required])
        for index in range(len(chunk_words) - required + 1)
    }
    return any(
        tuple(quote_words[index : index + required]) in chunk_windows
        for index in range(len(quote_words) - required + 1)
    )


def item_matches_chunk(item: DatasetItem, chunk: Chunk) -> bool:
    """Return whether a retrieved chunk overlaps any gold span from its source document."""
    return any(overlaps_evidence(chunk, evidence) for evidence in item.gold_evidence)


def split_by_section(
    items: Sequence[DatasetItem], *, seed: int, test_fraction: float = 0.3
) -> list[DatasetItem]:
    """Assign complete source-document sections to stratified tuning/test splits."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    parent: dict[tuple[str, str, tuple[str, ...]], tuple[str, str, tuple[str, ...]]] = {}

    def find(key: tuple[str, str, tuple[str, ...]]) -> tuple[str, str, tuple[str, ...]]:
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    def union(
        left: tuple[str, str, tuple[str, ...]], right: tuple[str, str, tuple[str, ...]]
    ) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    item_sections: dict[str, tuple[tuple[str, str, tuple[str, ...]], ...]] = {}
    for item in items:
        keys = tuple(
            sorted(
                {
                    (evidence.source, evidence.url, tuple(evidence.heading_path))
                    for evidence in item.gold_evidence
                }
            )
        )
        if not keys:
            keys = ((item.source, f"unanswerable:{item.id}", ()),)
        for key in keys:
            find(key)
        for key in keys[1:]:
            union(keys[0], key)
        item_sections[item.id] = keys
    groups: dict[tuple[str, str, tuple[str, ...]], list[DatasetItem]] = defaultdict(list)
    for item in items:
        groups[find(item_sections[item.id][0])].append(item)
    if len(groups) < 2:
        return [item.model_copy(update={"split": "tuning"}) for item in items]

    strata_counts: Counter[tuple[str, Category]] = Counter(
        (item.source, item.category) for item in items
    )
    targets = {
        stratum: max(1, round(count * test_fraction)) if count > 1 else 0
        for stratum, count in strata_counts.items()
    }
    rng = random.Random(seed)
    group_entries = list(groups.items())
    rng.shuffle(group_entries)
    target_total = max(1, round(len(items) * test_fraction), sum(targets.values()))
    assigned: set[tuple[str, str, tuple[str, ...]]] = set()
    test_counts: Counter[tuple[str, Category]] = Counter()
    test_total = 0
    while group_entries and test_total < target_total:
        candidates: list[
            tuple[float, int, tuple[str, str, tuple[str, ...]], list[DatasetItem]]
        ] = []
        for key, group in group_entries:
            group_strata = Counter((item.source, item.category) for item in group)
            gain = sum(
                min(count, max(0, targets[stratum] - test_counts[stratum]))
                / max(targets[stratum], 1)
                for stratum, count in group_strata.items()
            )
            candidates.append((gain, -len(group), key, group))
        gain, _, key, group = max(candidates, key=lambda value: (value[0], value[1]))
        if gain <= 0 and test_total:
            break
        assigned.add(key)
        group_strata = Counter((item.source, item.category) for item in group)
        test_counts.update(group_strata)
        test_total += len(group)
        group_entries = [
            (other_key, other) for other_key, other in group_entries if other_key != key
        ]

    if not assigned:
        assigned.add(group_entries[0][0])
    result: list[DatasetItem] = []
    for key, group in groups.items():
        split: Split = "test" if key in assigned else "tuning"
        result.extend(item.model_copy(update={"split": split}) for item in group)
    return result


def stratified_review_order(items: Sequence[DatasetItem], *, seed: int = 42) -> list[DatasetItem]:
    """Order unverified items to cover category, source, answerability, and split early."""
    remaining = [item for item in items if not item.verified]
    rng = random.Random(seed)
    rng.shuffle(remaining)
    dimensions: tuple[tuple[str, ...], ...] = (
        tuple(CATEGORIES),
        SOURCES,
        ("answerable", "unanswerable"),
        ("tuning", "test"),
    )
    unseen = [set(dimension) for dimension in dimensions]
    ordered: list[DatasetItem] = []
    while remaining:
        best_index = max(
            range(len(remaining)),
            key=lambda index: sum(
                value in unseen[dimension_index]
                for dimension_index, value in enumerate(
                    (
                        remaining[index].category,
                        remaining[index].source,
                        "answerable" if remaining[index].answerable else "unanswerable",
                        remaining[index].split,
                    )
                )
            ),
        )
        item = remaining.pop(best_index)
        values = (
            item.category,
            item.source,
            "answerable" if item.answerable else "unanswerable",
            item.split,
        )
        for dimension_index, value in enumerate(values):
            unseen[dimension_index].discard(value)
        ordered.append(item)
    return ordered


def load_jsonl(path: Path, *, final: bool = False) -> list[DatasetItem]:
    """Load validated JSONL, requiring explicit final authorization for test data."""
    if path.name == "test.jsonl" and not final:
        raise PermissionError("The sealed test split requires the explicit --final flag.")
    if not path.exists():
        return []
    return [
        DatasetItem.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def load_split(dataset_dir: Path, split: Split, *, final: bool = False) -> list[DatasetItem]:
    """Load one split, keeping the test split sealed unless explicitly authorized."""
    if split == "test" and not final:
        raise PermissionError("The sealed test split requires the explicit --final flag.")
    header_path = dataset_dir / "header.json"
    if not header_path.exists():
        raise FileNotFoundError(f"Dataset header is missing: {header_path}")
    header = DatasetHeader.model_validate_json(header_path.read_text(encoding="utf-8"))
    filename = f"{split}.jsonl"
    path = dataset_dir / filename
    expected = header.files.get(filename)
    if expected is None or file_sha256(path) != expected:
        raise ValueError(f"Dataset hash mismatch for {filename}; restore the sealed file.")
    return load_jsonl(path, final=final)


def file_sha256(path: Path) -> str:
    """Hash a generated dataset file for its header manifest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, items: Sequence[DatasetItem]) -> None:
    """Atomically write validated JSONL records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(item.model_dump_json() + "\n" for item in items), encoding="utf-8")
    temporary.replace(path)


def count_items(items: Sequence[DatasetItem]) -> DatasetCounts:
    """Generate category, split, source, and verification counts from loaded items."""
    category_counts = Counter(item.category for item in items)
    split_counts = Counter(item.split for item in items)
    source_counts = Counter(item.source for item in items)
    return {
        "total": len(items),
        "by_category": {category: category_counts[category] for category in CATEGORIES},
        "by_split": {split: split_counts[split] for split in SPLITS},
        "by_source": {source: source_counts[source] for source in SOURCES},
        "verified": sum(item.verified for item in items),
        "unverified": sum(not item.verified for item in items),
        "answerable": sum(item.answerable for item in items),
        "unanswerable": sum(not item.answerable for item in items),
    }


def write_counts(dataset_dir: Path, items: Sequence[DatasetItem]) -> DatasetCounts:
    """Write a generated counts report based only on dataset files."""
    counts = count_items(items)
    (dataset_dir / "counts.json").write_text(
        json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return counts


def evidence_context(text: str, quote: str, *, window: int = 240) -> str:
    """Return surrounding source-document context for a quoted evidence span."""
    start = text.find(quote)
    if start < 0:
        return ""
    return text[max(0, start - window) : min(len(text), start + len(quote) + window)]
