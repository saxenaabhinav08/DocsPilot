# DocsPilot

DocsPilot provides grounded, cited answers from open-source library documentation and a reproducible evaluation suite.

See [SPEC.md](SPEC.md) for scope and milestone details. The M1 ingestion pipeline pulls FastAPI and Pydantic documentation from upstream repositories at ingest time. Run `make ingest SOURCE=fastapi STRATEGY=heading` after starting Qdrant with `docker compose up -d qdrant`. Source repositories are cached under `.data/sources/` and are not committed. Supported strategies are `fixed`, `recursive`, and `heading`.

## Quick start

Prerequisites: Python 3.11, `uv`, Docker Compose, and Git. From a checkout:

```powershell
uv sync --locked
Copy-Item .env.example .env
docker compose up -d qdrant
make ingest SOURCE=fastapi STRATEGY=heading
make ingest SOURCE=pydantic STRATEGY=heading
uv run uvicorn docspilot.api.app:app --reload
```

In another terminal, try `uv run docspilot search "How do I declare a response model?"` and run
the suite with `uv run --offline pytest`. Search does not require provider credentials. To use
`ask`, configure the selected provider's key in your local ignored `.env` or environment; never
commit a real key. Ordinary ingestion follows each source's moving upstream main branch, so a
later index rebuild may not reproduce historical evaluation results exactly.

Search all configured sources with `docspilot search "How do I declare a response model?"`. Restrict search with repeatable `--source` options and choose a chunk strategy with `--strategy fixed|recursive|heading`; the configured default is `heading`. Ingest each source and strategy you plan to search, for example `make ingest SOURCE=pydantic STRATEGY=heading`. Search uses local BGE embeddings, BM25 and reciprocal-rank fusion; the cross-encoder and basic query rewrite are disabled by default and can be enabled with `DOCSPILOT_RETRIEVAL_RERANK_ENABLED=true` and `DOCSPILOT_RETRIEVAL_QUERY_REWRITE_ENABLED=true`. Each stage has an independent config switch. The first dense indexing/search run downloads the configured local model weights.

Qdrant mode is shared by ingestion and retrieval: when `DOCSPILOT_QDRANT_URL` is set, both use that server; when unset, both use embedded storage at `.data/qdrant`. The example environment selects server mode. Embedded Qdrant holds an exclusive file lock, so stop the DocsPilot server before running ingestion against the same embedded path. Retrieval loads BM25 indexes once at API startup and queries the dense vectors already stored in Qdrant.

## Retrieval Results

Strict evidence Hit@10 was 81/147 (55.1%) with Hierarchical RRF and 100/147 (68.0%) with Unified Global RRF on the tuning pool. On the separate 30-question diagnostic, results were 25/30 and 27/30; Unified recovered two questions and lost none. Median retrieval latency in the saved 147-question live runs was 62.2 ms for Hierarchical and 67.9 ms for Unified. These figures come from locally generated, untracked results at `evals/reports/m4b-exploratory/results.json`, `evals/reports/m4b-unified-global-live/results.json`, and the two strategy `results.json` files under `evals/reports/m4b-fresh-questions-02/`. The 147-question reports were generated at commits `423ac88` and `2cb3e65`; the 30-question reports were generated at `26a4065`. Latencies came from separate runs and are descriptive, not a controlled comparison.

These are exploratory evidence-retrieval measurements, not answer-correctness results. Unified Global RRF was selected using the 147-question pool. The 30 additional questions are documentation-informed diagnostic questions with selected supporting evidence. They have not been independently verified.

## Grounded answers

Start the API with `uv run uvicorn docspilot.api.app:app --reload`, then use
`docspilot ask "How do I declare a response model?"` (or use repeatable `--source fastapi
--source pydantic` options to filter). The CLI is an HTTP streaming client of the same `/v1/ask` service; set
`DOCSPILOT_API_URL` if the server is not at `http://127.0.0.1:8000`. The endpoint emits SSE in
`sources`, `token*`, `final`, `usage`, `done` order; deterministic refusals emit `sources`,
`refusal`, `usage`, `done` and mid-stream errors terminate with `error`.

Gemini is the configured default generator. Set `DOCSPILOT_GENERATION_GEMINI_API_KEY` in the
environment or local `.env`; missing credentials return HTTP 503 before retrieval or provider
activity. Groq is only used as a fallback when
`DOCSPILOT_GENERATION_GROQ_FALLBACK_ENABLED=true` and its key is also configured. Fallback is
attempted only when the selected provider fails before producing text. Provider calls are not
made by tests. Cache entries live in ignored `.data/generation.sqlite3`; cache keys are hashed,
while response text and token usage are stored locally for replay through citation validation.
The configured request limiter is a local safety cap; actual provider quotas vary by account and
must be checked in the provider dashboard. Notional per-token prices are configurable and do not
mean a paid-tier request is allowed.

The citation validator verifies that markers refer to retrieved chunks and maps provenance from
our metadata. It flags uncited declarative prose, but marker validity is not semantic entailment
verification. The numeric refusal score threshold remains inactive pending M4 calibration.

