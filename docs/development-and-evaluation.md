# Development and controlled evaluation

## Project structure

```text
src/docspilot/
├── api/          FastAPI routes and request/response schemas
├── core/         Settings, logging, and Qdrant client setup
├── eval/         Retrieval, generation, dataset, ledger, and promotion evaluation tools
├── generation/   Provider adapters, grounding, citation checks, and answer streaming
├── ingest/       Source loading, chunking, and vector indexing
└── retrieval/    Source collections, BM25/dense search, and RRF fusion
tests/            Offline unit and integration tests
docs/             Evaluation methodology and architecture decisions
sources.yaml      Upstream documentation locations and source metadata
```

## Synthetic generation checks

Synthetic generation checks exercise the answer and citation-validation path without a provider
request. Write outputs only to a new local report directory:

```powershell
uv run docspilot eval-generation --synthetic-only --output-dir evals/reports/synthetic-local
```

## Controlled generation evaluation

The controlled evaluation CLI can validate and print a plan without reading credentials or
dispatching requests:

```powershell
uv run docspilot eval-generation --controlled-provider --input <questions.jsonl> `
  --provider gemini --model <model-id> --attempt-budget 10 --timeout 30 --dry-run
```

Live controlled generation requires the separate `--live-authorized` flag, an unused explicit
output directory, and credentials for the selected provider. The runner shares a hard attempt
budget across selected question/strategy arms, configures zero retries, disables fallback and
evaluation caching, persists each result incrementally, and records failures and unattempted arms.
The budget is a local dispatch control, not a guarantee about provider-side billing or receipt.
No live-provider generation accuracy has been measured.
