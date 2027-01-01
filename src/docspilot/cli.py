"""User-facing DocsPilot command line interface."""

import argparse
import json
import sys
from pathlib import Path
from typing import cast

import httpx

from docspilot.core.config import get_settings
from docspilot.core.qdrant import create_qdrant_client
from docspilot.eval.controlled_generation import (
    ControlledEvaluationConfig,
    GeneratorFactory,
    Strategy,
    controlled_dry_run_plan,
    load_controlled_questions,
    run_controlled_evaluation,
)
from docspilot.eval.dataset import (
    DatasetHeaderV2,
    file_sha256,
    load_dataset_header,
    load_jsonl,
    load_versioned_split,
    write_counts,
)
from docspilot.eval.review import review_dataset, review_tuning_only
from docspilot.generation.providers import (
    Generator,
    HttpGenerator,
    ProviderAttemptBudget,
    RateLimiter,
    gemini_thinking_config,
)
from docspilot.retrieval.collections import STRATEGIES, resolve_sources
from docspilot.retrieval.components import (
    BasicQueryRewriter,
    CrossEncoderReranker,
    SentenceTransformerEmbedder,
)
from docspilot.retrieval.fusion import FUSION_STRATEGIES, FusionStrategy
from docspilot.retrieval.models import RetrievalResult
from docspilot.retrieval.multisource import search_sources


def _repository_root() -> Path:
    """Return the repository root containing sources.yaml and local Qdrant data."""
    return Path(__file__).resolve().parents[2]


def _search(
    query: str,
    root: Path,
    sources: list[str] | None,
    strategy: str,
    fusion_strategy: FusionStrategy,
) -> None:
    """Call shared retrieval and print source status before ranked results."""
    settings = get_settings()
    selected_sources = resolve_sources(
        tuple(sources) if sources is not None else None, root / "sources.yaml"
    )
    client = create_qdrant_client(settings, root / ".data" / "qdrant")
    embedder = (
        SentenceTransformerEmbedder(settings.embedding_model)
        if settings.retrieval_dense_enabled
        else None
    )
    reranker = (
        CrossEncoderReranker(settings.reranker_model) if settings.retrieval_rerank_enabled else None
    )
    result = search_sources(
        client,
        query,
        root / "sources.yaml",
        strategy=strategy,
        embedding_model=settings.embedding_model,
        fusion_strategy=fusion_strategy,
        sources=selected_sources,
        embedder=embedder,
        reranker=reranker,
        rewriter=BasicQueryRewriter(),
        dense_enabled=settings.retrieval_dense_enabled,
        bm25_enabled=settings.retrieval_bm25_enabled,
        hybrid_enabled=settings.retrieval_hybrid_enabled,
        rerank_enabled=settings.retrieval_rerank_enabled,
        rewrite_enabled=settings.retrieval_query_rewrite_enabled,
        top_k=settings.retrieval_top_k,
        candidate_k=settings.retrieval_candidate_k,
    )
    searched = (
        ", ".join(f"{source} ({count} chunks)" for source, count in result.source_counts.items())
        or "none"
    )
    skipped = (
        "; ".join(f"{source}: {reason}" for source, reason in result.skipped_sources.items())
        or "none"
    )
    print(f"Sources: searched {searched}; skipped {skipped}")
    for source, reason in result.skipped_sources.items():
        print(f"Warning: source {source!r} skipped: {reason}")
    if not result.source_counts:
        print(
            "No requested source is searchable. "
            f"Run: make ingest SOURCE={selected_sources[0]} STRATEGY={strategy}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    for rank, item in enumerate(result.chunks, 1):
        chunk = item.chunk
        heading = " > ".join(chunk.heading_path) or "(no heading)"
        print(
            f"{rank}. source={chunk.source} score={item.score:.6f} "
            f"heading={heading} url={chunk.url}"
        )
        print(
            f"   version={chunk.version} license={chunk.license} content_hash={chunk.content_hash}"
        )
        print(f"   {chunk.text[:500].replace(chr(10), ' ')}")
    print(
        "timings="
        + ", ".join(f"{stage}={seconds * 1000:.2f}ms" for stage, seconds in result.timings.items())
    )


def main() -> None:
    """Parse and run CLI commands."""
    parser = argparse.ArgumentParser(prog="docspilot")
    subparsers = parser.add_subparsers(dest="command", required=True)
    search_parser = subparsers.add_parser("search", help="search indexed documentation")
    search_parser.add_argument("query")
    search_parser.add_argument("--source", action="append", dest="sources")
    search_parser.add_argument("--strategy", choices=STRATEGIES)
    search_parser.add_argument("--fusion-strategy", choices=FUSION_STRATEGIES)
    ask_parser = subparsers.add_parser("ask", help="ask a grounded question over documentation")
    ask_parser.add_argument("query")
    ask_parser.add_argument("--source", action="append", dest="sources")
    generation_parser = subparsers.add_parser(
        "eval-generate", help="generate and filter synthetic evaluation candidates"
    )
    generation_parser.add_argument("--candidates", type=int, default=350)
    generation_parser.add_argument("--batch-size", type=int, default=5)
    generation_parser.add_argument("--seed", type=int, default=42)
    generation_parser.add_argument("--confirm", action="store_true")
    prepare_parser = subparsers.add_parser(
        "eval-prepare", help="prepare a provisional review dataset from saved candidates"
    )
    prepare_parser.add_argument("--dataset-root", type=Path)
    prepare_parser.add_argument("--corpus-cache", type=Path)
    prepare_parser.add_argument("--rebuild-to", type=Path)
    extend_parser = subparsers.add_parser(
        "eval-extend", help="preview or extend a reviewed provisional dataset with human questions"
    )
    extend_parser.add_argument("--source-dir", type=Path, required=True)
    extend_parser.add_argument("--questions", type=Path, required=True)
    extend_parser.add_argument("--output-dir", type=Path)
    extend_parser.add_argument(
        "--write",
        action="store_true",
        help="create a new provisional version (default: preview only)",
    )
    promote_parser = subparsers.add_parser(
        "eval-promote", help="plan or publish a final dataset from reviewed provisional data"
    )
    promote_parser.add_argument("--source-dir", type=Path, required=True)
    promote_parser.add_argument("--output-dir", type=Path, required=True)
    promote_parser.add_argument("--dataset-version", required=True)
    promote_parser.add_argument("--seed", type=int, default=42)
    promote_parser.add_argument("--exclude-id", action="append", default=[])
    promote_parser.add_argument(
        "--apply", action="store_true", help="atomically publish after all validation passes"
    )
    review_parser = subparsers.add_parser("eval-review", help="manually verify dataset items")
    review_parser.add_argument("--reviewer", required=True)
    review_parser.add_argument("--actor", help="required human actor label for schema-v2 review")
    review_parser.add_argument(
        "--corpus-root", type=Path, help="local pinned corpus cache root for schema-v2 evidence"
    )
    review_parser.add_argument("--item-id", help="explicitly open a verified or rejected v2 item")
    review_mode = review_parser.add_mutually_exclusive_group()
    review_mode.add_argument("--final", action="store_true")
    review_mode.add_argument("--tuning-only", action="store_true")
    review_parser.add_argument("--dataset-dir", type=Path)
    review_parser.add_argument(
        "--unanswerable-only",
        action="store_true",
        help="review only undecided unanswerable items in tuning-only mode",
    )
    convert_parser = subparsers.add_parser(
        "eval-convert-v2", help="create a schema-v2 provisional copy of a v1 dataset"
    )
    convert_parser.add_argument("--source-dir", type=Path, required=True)
    convert_parser.add_argument("--output-dir", type=Path, required=True)
    convert_parser.add_argument(
        "--timestamp", help="explicit UTC ISO timestamp for reproducible conversion"
    )
    stats_parser = subparsers.add_parser(
        "eval-dataset-stats", help="regenerate dataset inventory counts from JSONL"
    )
    stats_parser.add_argument("--final", action="store_true")
    retrieval_eval_parser = subparsers.add_parser(
        "eval-retrieval", help="run exploratory retrieval metrics on a provisional tuning split"
    )
    retrieval_eval_parser.add_argument("--dataset-dir", type=Path, required=True)
    retrieval_eval_parser.add_argument("--output-dir", type=Path)
    retrieval_eval_parser.add_argument("--split", choices=("tuning",), default="tuning")
    retrieval_eval_parser.add_argument("--strategy", choices=STRATEGIES, default="heading")
    retrieval_eval_parser.add_argument("--fusion-strategy", choices=FUSION_STRATEGIES)
    retrieval_eval_parser.add_argument("--questions-file", type=Path)
    retrieval_eval_parser.add_argument("--compare-to", type=Path)
    retrieval_eval_parser.add_argument("--top-k", type=int, default=10)
    retrieval_eval_parser.add_argument(
        "--retrieval-mode", choices=("hybrid", "bm25", "dense"), default="hybrid"
    )
    sensitivity_parser = subparsers.add_parser(
        "eval-rrf-sensitivity", help="replay and compare hierarchical RRF configurations"
    )
    sensitivity_parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("evals/datasets/prepared/provisional-7cbe21ce1658-extended-v2"),
    )
    sensitivity_parser.add_argument(
        "--output-dir", type=Path, default=Path("evals/reports/m4b-rrf-sensitivity")
    )
    generation_eval_parser = subparsers.add_parser(
        "eval-generation", help="run synthetic checks or plan controlled exploratory generation"
    )
    generation_eval_parser.add_argument("--synthetic-only", action="store_true")
    generation_eval_parser.add_argument("--provider", help="unsupported in M4C.1")
    generation_eval_parser.add_argument("--final", action="store_true", help="unsupported in M4C.1")
    generation_eval_parser.add_argument("--controlled-provider", action="store_true")
    generation_eval_parser.add_argument("--input", type=Path)
    generation_eval_parser.add_argument("--model")
    generation_eval_parser.add_argument("--attempt-budget", type=int)
    generation_eval_parser.add_argument("--timeout", type=float)
    generation_eval_parser.add_argument(
        "--retrieval-strategy", action="append", choices=FUSION_STRATEGIES
    )
    generation_eval_parser.add_argument("--dry-run", action="store_true")
    generation_eval_parser.add_argument("--live-authorized", action="store_true")
    generation_eval_parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.command == "search":
        settings = get_settings()
        try:
            _search(
                args.query,
                _repository_root(),
                args.sources,
                args.strategy or settings.retrieval_strategy,
                cast(
                    FusionStrategy,
                    args.fusion_strategy or settings.retrieval_fusion_strategy,
                ),
            )
        except ValueError as error:
            parser.error(str(error))
    elif args.command == "ask":
        _ask(args.query, args.sources)
    elif args.command == "eval-generate":
        if args.candidates < 350:
            parser.error("--candidates must be at least 350")
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        root = _repository_root()
        try:
            from docspilot.eval.generation import run_generation

            run_generation(
                settings=get_settings(),
                pins_path=root / "evals" / "datasets" / "corpus-pins.yaml",
                cache_dir=root / ".data" / "eval-corpora",
                dataset_dir=root / "evals" / "datasets",
                target=args.candidates,
                batch_size=args.batch_size,
                seed=args.seed,
                confirm=args.confirm,
            )
        except (RuntimeError, ValueError, FileNotFoundError) as error:
            print(f"Dataset generation stopped: {error}", file=sys.stderr)
            raise SystemExit(2) from error
    elif args.command == "eval-prepare":
        root = _repository_root()
        dataset_root = args.dataset_root or root / "evals" / "datasets"
        corpus_cache = args.corpus_cache or root / ".data" / "eval-corpora"
        try:
            from docspilot.eval.prepare import prepare_dataset

            destination, manifest = prepare_dataset(
                dataset_root=dataset_root,
                corpus_cache=corpus_cache,
                rebuild_to=args.rebuild_to,
                embedding_model=get_settings().embedding_model,
            )
        except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
            print(f"Dataset prepare stopped: {error}", file=sys.stderr)
            raise SystemExit(2) from error
        print(f"Prepared provisional review data: {destination}")
        print(json.dumps(manifest["counts"], sort_keys=True))
        print(f"Current minimums would be met: {manifest['current_minimums']['would_be_met']}")
    elif args.command == "eval-extend":
        root = _repository_root()
        try:
            from docspilot.eval.extension import extend_dataset

            extension_plan = extend_dataset(
                source_dir=args.source_dir,
                questions_path=args.questions,
                corpus_cache=root / ".data" / "eval-corpora",
                output_dir=args.output_dir,
                write=args.write,
                embedding_model=get_settings().embedding_model,
            )
        except (
            FileExistsError,
            FileNotFoundError,
            PermissionError,
            RuntimeError,
            ValueError,
        ) as error:
            print(f"Dataset extension stopped: {error}", file=sys.stderr)
            raise SystemExit(2) from error
        print(json.dumps(extension_plan.summary(), sort_keys=True, indent=2))
        if args.write:
            print(f"Extended provisional dataset: {extension_plan.output_dir}")
        else:
            print("Preview only; pass --write to create this new provisional directory.")
    elif args.command == "eval-promote":
        try:
            from docspilot.eval.promotion import promote_dataset

            plan = promote_dataset(
                source_dir=args.source_dir,
                output_dir=args.output_dir,
                dataset_version=args.dataset_version,
                seed=args.seed,
                exclude_ids=tuple(args.exclude_id),
                apply=args.apply,
            )
        except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
            print(f"Dataset promotion stopped: {error}", file=sys.stderr)
            raise SystemExit(2) from error
        print(json.dumps(plan.summary(), sort_keys=True, indent=2))
        if args.apply:
            print(f"Published finalized dataset: {plan.output_dir}")
        elif getattr(plan, "schema_version", None) == "2.0":
            print(
                "Dry run only; schema-v2 publication remains disabled until manifest-v2 "
                "and strict finalized loading are ready."
            )
        elif plan.eligible:
            print("Dry run only; pass --apply to publish.")
        else:
            print("Dry run only; promotion is blocked by the reported thresholds.")
    elif args.command == "eval-review":
        if args.unanswerable_only and not args.tuning_only:
            parser.error("--unanswerable-only requires --tuning-only")
        if not args.final and not args.tuning_only:
            parser.error(
                "eval-review requires either --tuning-only (provisional tuning review) "
                "or --final (sealed full review including test data)"
            )
        if args.tuning_only and args.dataset_dir is None:
            parser.error(
                "eval-review --tuning-only requires --dataset-dir pointing at a "
                "provisional prepared directory; it does not default to the official dataset"
            )
        root = _repository_root()
        dataset_dir = args.dataset_dir or root / "evals" / "datasets"
        try:
            if args.tuning_only:
                review_tuning_only(
                    dataset_dir=dataset_dir,
                    corpus_cache=root / ".data" / "eval-corpora",
                    pins_path=dataset_dir / "corpus-pins.yaml",
                    reviewer=args.reviewer,
                    actor=args.actor,
                    corpus_root=args.corpus_root,
                    item_id=args.item_id,
                    unanswerable_only=args.unanswerable_only,
                )
            else:
                review_dataset(
                    dataset_dir=dataset_dir,
                    corpus_cache=root / ".data" / "eval-corpora",
                    pins_path=dataset_dir / "corpus-pins.yaml",
                    reviewer=args.reviewer,
                    final=args.final,
                )
        except (PermissionError, RuntimeError, ValueError, FileNotFoundError) as error:
            print(f"Dataset review stopped: {error}", file=sys.stderr)
            raise SystemExit(2) from error
    elif args.command == "eval-convert-v2":
        from datetime import datetime

        from docspilot.eval.convert_v2 import convert_v1_dataset

        try:
            timestamp = (
                datetime.fromisoformat(args.timestamp.replace("Z", "+00:00"))
                if args.timestamp
                else None
            )
            destination = convert_v1_dataset(
                source_dir=args.source_dir,
                output_dir=args.output_dir,
                timestamp=timestamp,
            )
        except (
            FileExistsError,
            FileNotFoundError,
            PermissionError,
            RuntimeError,
            ValueError,
        ) as error:
            print(f"Dataset conversion stopped: {error}", file=sys.stderr)
            raise SystemExit(2) from error
        print(f"Created schema-v2 provisional dataset: {destination}")
    elif args.command == "eval-dataset-stats":
        if not args.final:
            parser.error("dataset inventory includes sealed test data; pass --final explicitly")
        root = _repository_root()
        dataset_dir = root / "evals" / "datasets"
        header_path = dataset_dir / "header.json"
        header = load_dataset_header(header_path) if header_path.is_file() else None
        if isinstance(header, DatasetHeaderV2):
            items = load_versioned_split(dataset_dir, "tuning")
            if not isinstance(items, list):
                raise ValueError("Finalized schema-v2 stats require an explicit validated loader")
            test_path = dataset_dir / "test.jsonl"
            if test_path.is_file():
                if test_path.stat().st_size:
                    raise ValueError("Schema-v2 final stats are disabled until Phase 2B")
                expected_test_hash = header.files.get("test.jsonl")
                if expected_test_hash is not None and file_sha256(test_path) != expected_test_hash:
                    raise ValueError("Schema-v2 empty test split does not match its header hash")
        else:
            items = [
                *load_jsonl(dataset_dir / "tuning.jsonl"),
                *load_jsonl(dataset_dir / "test.jsonl", final=args.final),
            ]
        counts = write_counts(dataset_dir, items)
        from docspilot.eval.generation import write_methodology_counts

        write_methodology_counts(root / "docs" / "eval-methodology.md", items)
        print(json.dumps(counts, indent=2, sort_keys=True))
    elif args.command == "eval-retrieval":
        root = _repository_root()
        dataset_dir = (
            args.dataset_dir if args.dataset_dir.is_absolute() else root / args.dataset_dir
        )
        output_dir = args.output_dir or root / "evals" / "reports" / "m4b-exploratory"
        if not output_dir.is_absolute():
            output_dir = root / output_dir
        questions_file = args.questions_file
        if questions_file is not None and not questions_file.is_absolute():
            questions_file = root / questions_file
        comparison_results_path = args.compare_to
        if comparison_results_path is not None and not comparison_results_path.is_absolute():
            comparison_results_path = root / comparison_results_path
        try:
            from docspilot.eval.retrieval_eval import run_retrieval_evaluation

            report = run_retrieval_evaluation(
                dataset_dir,
                output_dir,
                split=args.split,
                strategy=args.strategy,
                top_k=args.top_k,
                retrieval_mode=args.retrieval_mode,
                fusion_strategy=args.fusion_strategy or get_settings().retrieval_fusion_strategy,
                questions_file=questions_file,
                comparison_results_path=comparison_results_path,
            )
        except (
            FileExistsError,
            FileNotFoundError,
            RuntimeError,
            ValueError,
        ) as error:
            print(f"Retrieval evaluation stopped: {error}", file=sys.stderr)
            raise SystemExit(2) from error
        print(f"{report['label']}")
        print(f"Saved retrieval results: {output_dir}")
        print(
            json.dumps(
                {
                    "query_count": report["query_count"],
                    "source_counts": report["dataset"]["source_counts"],
                    "excluded_counts": report["dataset"]["excluded_counts"],
                    "strict_misses_at_10_total": report["strict_misses_at_10_total"],
                    "strict_misses_at_10_saved": len(report["strict_misses_at_10_saved"]),
                    "quotes_not_contained_in_any_single_index_chunk": report["quote_fit"][
                        "quotes_not_contained_in_any_single_index_chunk"
                    ],
                    "overall": report["overall"],
                    "by_source": report["by_source"],
                },
                sort_keys=True,
                indent=2,
            )
        )
    elif args.command == "eval-rrf-sensitivity":
        root = _repository_root()
        dataset_dir = (
            args.dataset_dir if args.dataset_dir.is_absolute() else root / args.dataset_dir
        )
        output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
        reports = root / "evals" / "reports"
        try:
            from docspilot.eval.rrf_sensitivity import run_rrf_sensitivity

            report = run_rrf_sensitivity(
                dataset_dir,
                output_dir,
                baseline_hybrid_path=reports / "m4b-exploratory-hybrid-check" / "results.json",
                saved_bm25_path=reports / "m4b-exploratory-bm25" / "results.json",
                saved_dense_path=reports / "m4b-exploratory-dense" / "results.json",
            )
        except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
            print(f"RRF sensitivity evaluation stopped: {error}", file=sys.stderr)
            raise SystemExit(2) from error
        print(report["label"])
        print(f"Saved RRF sensitivity results: {output_dir}")
        print(json.dumps(report["baseline_replay"], sort_keys=True, indent=2))
    elif args.command == "eval-generation":
        if args.controlled_provider:
            if args.synthetic_only or args.final:
                parser.error("controlled provider mode conflicts with synthetic/final mode")
            if args.dry_run and args.live_authorized:
                parser.error("--dry-run and --live-authorized cannot be combined")
            if args.input is None or args.provider is None or args.model is None:
                parser.error("controlled mode requires --input, --provider, and --model")
            if args.attempt_budget is None or args.timeout is None:
                parser.error("controlled mode requires --attempt-budget and --timeout")
            try:
                questions = load_controlled_questions(args.input)
                config = ControlledEvaluationConfig(
                    provider=args.provider,
                    model=args.model,
                    max_provider_attempts=args.attempt_budget,
                    timeout_seconds=args.timeout,
                    strategies=tuple(args.retrieval_strategy or ["unified_global_rrf"]),
                    live_authorized=args.live_authorized,
                )
                output_dir = args.output_dir
                if output_dir is None:
                    if not args.dry_run:
                        raise ValueError("controlled execution requires an explicit --output-dir")
                    output_dir = Path("evals/reports/controlled-generation")
                if args.dry_run:
                    dry_plan = controlled_dry_run_plan(args.input, config, questions, output_dir)
                else:
                    if not args.live_authorized:
                        raise ValueError("controlled execution requires --live-authorized")
                    if output_dir.exists():
                        raise FileExistsError(f"Evaluation output already exists: {output_dir}")
                    if args.provider not in {"gemini", "groq"}:
                        raise ValueError("supported controlled providers are gemini and groq")
                    settings = get_settings()
                    credential = (
                        settings.generation_gemini_api_key
                        if args.provider == "gemini"
                        else settings.generation_groq_api_key
                    )
                    if credential is None or not credential.get_secret_value():
                        raise ValueError(
                            f"Missing credentials for selected provider {args.provider}"
                        )
                    root = _repository_root()
                    qdrant = create_qdrant_client(settings, root / ".data" / "qdrant")
                    embedder = SentenceTransformerEmbedder(settings.embedding_model)
                    reranker = (
                        CrossEncoderReranker(settings.reranker_model)
                        if settings.retrieval_rerank_enabled
                        else None
                    )
                    rpm = (
                        settings.generation_gemini_rpm
                        if args.provider == "gemini"
                        else settings.generation_groq_rpm
                    )
                    endpoint = (
                        settings.generation_gemini_endpoint
                        if args.provider == "gemini"
                        else settings.generation_groq_endpoint
                    )
                    cache_path = root / settings.generation_cache_path
                    cache_before = cache_path.stat().st_mtime_ns if cache_path.exists() else None

                    def retrieval_factory(question: str, strategy: Strategy) -> RetrievalResult:
                        return search_sources(
                            qdrant,
                            question,
                            root / "sources.yaml",
                            strategy=settings.retrieval_strategy,
                            embedding_model=settings.embedding_model,
                            fusion_strategy=cast(FusionStrategy, strategy),
                            embedder=embedder,
                            reranker=reranker,
                            dense_enabled=settings.retrieval_dense_enabled,
                            bm25_enabled=settings.retrieval_bm25_enabled,
                            hybrid_enabled=settings.retrieval_hybrid_enabled,
                            rerank_enabled=settings.retrieval_rerank_enabled,
                            rewrite_enabled=settings.retrieval_query_rewrite_enabled,
                            top_k=settings.retrieval_top_k,
                            candidate_k=settings.retrieval_candidate_k,
                        )

                    def generator_factory(
                        run_config: ControlledEvaluationConfig, budget: ProviderAttemptBudget
                    ) -> Generator:
                        return HttpGenerator(
                            provider=run_config.provider,
                            model=run_config.model,
                            endpoint=endpoint,
                            api_key=credential.get_secret_value(),
                            rpm=rpm,
                            timeout=run_config.timeout_seconds,
                            max_retries=0,
                            limiter=RateLimiter(rpm),
                            attempt_budget=budget,
                            thinking_config=(
                                gemini_thinking_config(
                                    run_config.model,
                                    thinking_level=settings.generation_gemini_thinking_level,
                                    thinking_budget=settings.generation_gemini_thinking_budget,
                                )
                                if run_config.provider == "gemini"
                                else None
                            ),
                        )

                    report = run_controlled_evaluation(
                        questions,
                        config,
                        retrieval_factory=retrieval_factory,
                        generator_factory=cast(GeneratorFactory, generator_factory),
                        output_dir=output_dir,
                        run_metadata={
                            "input_sha256": controlled_dry_run_plan(
                                args.input, config, questions, output_dir
                            )["input_sha256"],
                            "mocked_provider": False,
                        },
                    )
                    if (
                        cache_path.exists()
                        and cache_before is not None
                        and cache_path.stat().st_mtime_ns != cache_before
                    ):
                        raise RuntimeError(
                            "Production generation cache changed during controlled evaluation"
                        )
                    qdrant.close()
                    print(json.dumps(report, sort_keys=True, indent=2))
                    return
            except (OSError, ValueError) as error:
                print(f"Controlled evaluation refused: {error}", file=sys.stderr)
                raise SystemExit(2) from error
            print(json.dumps(dry_plan, sort_keys=True, indent=2))
            if dry_plan["may_be_incomplete"]:
                print("Warning: budget is below planned logical requests; run may be incomplete.")
            return
        if not args.synthetic_only or args.provider is not None or args.final:
            parser.error(
                "M4C.1 supports only --synthetic-only; "
                "real-provider and finalized modes are refused"
            )
        root = _repository_root()
        output_dir = args.output_dir or Path("evals/reports/m4c1-synthetic-generation")
        output_dir = output_dir if output_dir.is_absolute() else root / output_dir
        try:
            from docspilot.eval.generation_eval import run_synthetic_evaluation

            report = run_synthetic_evaluation(output_dir)
        except (FileExistsError, RuntimeError, ValueError) as error:
            print(f"Generation evaluation stopped: {error}", file=sys.stderr)
            raise SystemExit(2) from error
        print("SYNTHETIC-ONLY GENERATION EVALUATION")
        print(f"Saved generation results: {output_dir}")
        print(json.dumps(report["metrics"], sort_keys=True, indent=2))


def _ask(query: str, sources: list[str] | None) -> None:
    """Stream a request through the local API's shared retrieval and generation service."""
    settings = get_settings()
    endpoint = f"{settings.api_url.rstrip('/')}/v1/ask"
    timeout = httpx.Timeout(connect=10.0, read=None, write=10.0, pool=10.0)
    event_name = ""
    try:
        with httpx.Client(timeout=timeout) as client:
            with client.stream(
                "POST", endpoint, json={"query": query, "sources": sources}
            ) as response:
                if response.status_code >= 400:
                    message = response.read().decode("utf-8", errors="replace")
                    print(f"Ask failed ({response.status_code}): {message}", file=sys.stderr)
                    raise SystemExit(1)
                for line in response.iter_lines():
                    if line.startswith("event:"):
                        event_name = line.removeprefix("event:").strip()
                    elif line.startswith("data:"):
                        _print_ask_event(event_name, line.removeprefix("data:").strip())
    except httpx.HTTPError as error:
        print(
            f"Cannot reach DocsPilot at {settings.api_url}: {type(error).__name__}. "
            "Start it with `uv run uvicorn docspilot.api.app:app --reload`.",
            file=sys.stderr,
        )
        raise SystemExit(1) from error


def _print_ask_event(event: str, payload_text: str) -> None:
    """Render one API event without duplicating retrieval or generation logic."""
    payload = json.loads(payload_text)
    if event == "sources":
        searched = (
            ", ".join(
                f"{source} ({count} chunks)"
                for source, count in payload.get("searched", {}).items()
            )
            or "none"
        )
        skipped = (
            "; ".join(
                f"{source}: {reason}" for source, reason in payload.get("skipped", {}).items()
            )
            or "none"
        )
        print(f"Sources: searched {searched}; skipped {skipped}")
    elif event == "token":
        print(payload.get("text", ""), end="", flush=True)
    elif event == "final":
        print()
        for citation in payload.get("citations", []):
            heading = " > ".join(citation.get("heading_path", [])) or "(no heading)"
            print(
                f"[{citation['id']}] {citation['source']}: {heading} — {citation['url']} "
                f"({citation['version']}, {citation['license']})"
            )
        if payload.get("flags"):
            print("Flags: " + ", ".join(payload["flags"]))
    elif event == "refusal":
        print(payload["message"])
    elif event == "error":
        print(payload["message"], file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
