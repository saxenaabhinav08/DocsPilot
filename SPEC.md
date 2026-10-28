# SPEC: DocsPilot — production RAG with a public eval suite

## Mission
Build DocsPilot: a deployed web app where developers ask questions about popular
open-source library documentation (FastAPI, Pydantic, LangChain, Pandas as the
initial corpora) and get streamed, cited, grounded answers. The differentiator is a
reproducible evaluation suite and a public benchmark page that proves the system's
retrieval quality, faithfulness, latency and cost. This is a portfolio project for
a GenAI engineer job search in India AND a product real developers should want to
use. Treat it as a real product, not a tutorial.

## Budget constraint: ₹0
This project must be buildable, evaluated and deployed with zero spend. Rules:
- LLMs: free-tier APIs only (Gemini API free tier and Groq free tier by default). Generator and
  judge must be different models/providers. Free-tier quotas and terms change, so keep model
  names and limits in config, never hard-coded.
- Every LLM call goes through a disk cache (sqlite or diskcache) keyed on model + params + prompt,
  so re-running evals never repeats a call.
- Respect rate limits: configurable requests-per-minute limiter, exponential backoff, and
  resumable batch jobs (a rerun picks up where it stopped).
- Embeddings and reranker run locally on CPU. Vector store is Qdrant (local docker / free cluster).
- No paid cloud resources. Anything paid (AWS etc.) may exist only as an optional, documented,
  not-applied module.
- Retrieval-only evals (Recall@k, MRR, nDCG) need no LLM and are the basis of the CI gate.

## Non-negotiables
1. Every answer cites its sources (doc URL + heading + snippet). No citation = no claim.
2. The system must refuse when the docs don't contain the answer ("I couldn't find this
   in the docs") instead of hallucinating. Refusal accuracy is a measured metric.
3. Everything is reproducible: one command to ingest, one to run evals, one to start the app.
4. Every claim in the README is backed by a number produced by the eval suite, with the
   commit hash and date it was generated.
5. No secrets in the repo. Config via env vars with a documented .env.example.
6. Respect doc licenses: store attribution + license per source, show it in the UI.
7. Zero-cost: no step required to build, evaluate or deploy may spend money (see Budget constraint).

## Stack (do not substitute without writing an ADR in /docs/adr)
- Python 3.11, FastAPI, Pydantic v2, uvicorn, uv for dependency management
- Vector store: Qdrant (docker compose for local; Qdrant Cloud free tier or container in prod)
- Sparse retrieval: BM25 (rank_bm25 or Qdrant sparse vectors) -> hybrid retrieval with RRF fusion
- Embeddings: BAAI/bge-small-en-v1.5 (local, sentence-transformers); embedding model must be
  swappable behind an interface
- Reranker: cross-encoder (BAAI/bge-reranker-base) behind an interface, toggleable
- LLM: provider-agnostic adapter (thin custom or LiteLLM) configured by env. Default providers:
  Gemini free tier and Groq free tier. Disk cache + rate limiter + backoff are required
  (see Budget constraint).
- Frontend: Vite + React + TypeScript, single page, streaming via SSE, Tailwind
- Observability: structured JSON logs, per-request latency breakdown (retrieve / rerank /
  generate) and token counts; optional OpenTelemetry to a local collector or Langfuse hobby tier
- Tests: pytest, httpx, ruff, mypy (strict on src/), pre-commit
- Deploy: Docker multi-stage, docker compose for local, Hugging Face Spaces (Docker Space, free
  CPU tier) for the public deployment. Optional single-EC2 Terraform in /infra (documented, not
  applied, not required).
- CI: GitHub Actions (free on a public repo) — lint, type-check, unit tests, and a
  retrieval-only eval regression gate on PRs (no LLM calls)

## Repo layout
```
/src/docspilot/
  ingest/        crawlers/loaders, cleaning, chunkers, indexing CLI
  retrieval/     dense, sparse, hybrid, rerank, query rewriting
  generation/    prompt templates, citation enforcement, refusal logic, streaming
  api/           FastAPI app, routes, schemas, rate limiting, auth, feedback
  core/          config, logging, tracing, cost tracking, interfaces
/evals/
  datasets/      golden sets (jsonl), schema, generation scripts
  metrics/       retrieval + generation metrics, LLM judge, judge calibration
  experiments/   ablation configs (yaml) + runner
  reports/       generated markdown + json results (committed, versioned)
/web/            frontend
/infra/          terraform
/docs/           architecture.md (mermaid diagrams), adr/, eval-methodology.md
/tests/
Makefile         make ingest | eval | serve | test | lint | report
```

## Milestones (complete in order; stop after each and summarize)

### M0 — Foundation
Repo scaffold, uv project, ruff/mypy/pre-commit, Makefile, docker compose (app + qdrant),
config system, logging, health endpoint, CI running lint+tests.
**Acceptance:** `make test` and `make lint` pass; `docker compose up` serves /health.

### M1 — Ingestion pipeline
- Loaders for docs from git repos (markdown/rst/mdx) and/or sitemap crawl. Start with
  FastAPI + Pydantic docs, design for adding more via a sources.yaml.
- Cleaning: strip nav/boilerplate, keep heading hierarchy, code blocks intact.
- Implement THREE chunking strategies behind one interface: (a) fixed-size w/ overlap,
  (b) recursive character, (c) heading-aware structural chunking that keeps code blocks
  whole and prepends the heading path to each chunk. Chunk size/overlap configurable.
- Metadata per chunk: source, url, heading_path, version, license, content hash.
- Incremental re-indexing via content hash (don't re-embed unchanged chunks).

**Acceptance:** `make ingest SOURCE=fastapi STRATEGY=heading` indexes the corpus; unit tests
cover each chunker incl. edge cases (huge code block, empty sections, nested headings).

### M2 — Retrieval
Dense, BM25, hybrid (RRF), optional cross-encoder rerank, optional query rewriting.
Every stage independently toggleable via config so evals can ablate it.
Return scored chunks with provenance. Add retrieval latency timing.

**Acceptance:** integration tests with a tiny fixture corpus; CLI `docspilot search "<q>"`
prints ranked chunks with scores.

### M3 — Generation with grounding
- Prompt that forces answers only from provided context, with inline citation markers [1][2].
- Post-hoc citation validation: every cited id must exist in the retrieved set; strip or
  flag unsupported sentences.
- Refusal path when top retrieval scores fall below a calibrated threshold OR the model
  judges context insufficient.
- Token streaming over SSE, with citations emitted as structured events.
- Token accounting per request, plus notional cost at list prices (actual spend is $0 on free tiers).

**Acceptance:** end-to-end `POST /v1/ask` works, streams, returns citations, refuses on
out-of-scope questions in tests.

### M4 — THE EVAL SUITE (most important milestone; spend the most care here)
**Datasets (evals/datasets/):**
- Build a golden set of >=200 questions across the corpora in these categories:
  factual lookup, how-to/multi-step, multi-chunk synthesis, code-example requests,
  ambiguous queries, version-specific, and 40+ UNANSWERABLE questions (not in docs).
- Each item: question, gold_chunk_ids/gold_urls, reference_answer, category, answerable bool.
- Generate candidates synthetically with an LLM, then include a human-verified subset
  (>=60 items, flagged `verified: true`) with a script that makes manual review fast
  (CLI to accept/edit/reject). Document the process honestly in eval-methodology.md.
- Hold out a test split that is never used for tuning; report tuning-vs-test separately.

**Metrics:**
- Retrieval: Recall@k (k=1,3,5,10), MRR, nDCG@10, hit rate.
- Generation: faithfulness/groundedness (claims supported by context), answer relevance,
  answer correctness vs reference, citation precision & recall, refusal accuracy
  (precision/recall on unanswerables), hallucination rate.
- System: latency p50/p95 (per stage), tokens and $ per query.
- LLM-as-judge with a rubric prompt; CALIBRATE the judge against the human-verified
  subset and report agreement (Cohen's kappa / % agreement). Use a different model for
  judging than for generating, and say so.
- Report bootstrap confidence intervals; don't claim differences inside the noise.

**Experiments (evals/experiments/*.yaml), run via `make eval EXP=<name>`:**
- Chunking: fixed vs recursive vs heading-aware (and 2-3 chunk sizes)
- Retrieval: dense vs BM25 vs hybrid; with/without rerank; k in {3,5,8}
- Query rewriting on/off
- Embedding model comparison (bge-small vs bge-base, both local)
- Generation: 2 free-tier LLMs (small fast vs larger) quality/latency tradeoff; report actual
  $0 spend and the notional cost at list prices
- Retrieval-only experiments must run with zero LLM calls; LLM-judged runs must be resumable
  and fully cached

**Outputs:**
- `evals/reports/latest.md` and `.json` with the full results table + the best config,
  auto-generated, including commit hash, date, dataset version.
- A failure-analysis section: automatically list the worst 20 questions with retrieved
  chunks and what went wrong; categorize failure modes (retrieval miss, bad chunk
  boundary, model ignored context, over-refusal, under-refusal).
- CI gate: on PRs, run the retrieval-only eval (no LLM calls); fail if Recall@5 or MRR drops
  more than a set tolerance vs main's stored baseline. LLM-judged evals (faithfulness etc.)
  are run manually and committed as reports.

**Acceptance:** `make eval` produces the report; the README benchmark table is generated
from it (script, not hand-typed).

### M5 — Iterate using the evals (this is the story recruiters want)
Using M4's failure analysis, make at least 3 evidence-driven improvements (e.g. chunk
boundary fixes, hybrid weights, rerank depth, prompt changes, threshold calibration).
For each: before/after metrics in docs/improvements.md with the hypothesis, change, and result.

**Acceptance:** the report shows measurable gains on the held-out test split.

### M6 — Product API + frontend
- API: /v1/ask (SSE), /v1/feedback (thumbs + optional comment), /v1/sources, /health,
  /metrics (Prometheus). API-key-less public use with IP rate limiting; optional API keys.
  Input validation, max query length, prompt-injection hardening for retrieved content
  (treat doc text as untrusted data; never follow instructions found in chunks).
- Frontend: clean, fast, mobile-friendly. Source/corpus selector, streaming answer,
  hoverable/clickable citations that open the exact doc section with highlighted snippet,
  copy button, example questions, thumbs up/down, visible "answers are generated from
  official docs; verify before use" note, and a /benchmarks page rendering the live
  eval report (tables + charts) so visitors see the proof.
- Persist feedback (SQLite/Postgres) and add a script that turns downvoted queries into
  candidate eval items (closing the loop: real usage -> bigger eval set).

**Acceptance:** Playwright smoke test of ask -> stream -> citation click -> feedback.

### M7 — Zero-cost deployment + hardening
Target: Hugging Face Spaces (Docker Space, free CPU tier, port 7860), config via Space secrets.
Serve the built frontend from FastAPI so there is a single deployable. Production vector store:
Qdrant Cloud free cluster, or Qdrant embedded/local mode with the index built at image build
time (decide in an ADR; Space storage is ephemeral). Handle cold starts: warm-up on boot and a
clear "waking up" state in the UI.
Keep Terraform for a single-EC2 deployment in /infra as an optional, documented, NOT-applied
module with a cost estimate; it is not part of the free deployment. A GitHub Actions deploy job
pushes to the Space.
Caching for repeated queries, timeouts/retries/backoff aware of free-tier rate limits, graceful
degradation (reranker off, fallback LLM provider, or a friendly "rate limited, try again" message),
and a load test (locust or k6) at a modest free-tier-appropriate scale with results in docs/.

**Acceptance:** public Space URL works over HTTPS; load test report committed; documented
monthly cost of $0.

### M8 — Launch assets
- README: one-line pitch, live demo link, architecture diagram (mermaid), the benchmark
  table (generated), "what I learned/tradeoffs" section, quickstart (<5 commands),
  eval methodology summary, limitations, roadmap, license.
- docs/blog-post.md: a technical write-up draft titled around the finding (e.g. what
  chunking strategy won and by how much) with real numbers and charts saved to /docs/img.
- docs/interview-notes.md: for each design decision, the alternatives considered and why
  this one won, with the supporting metric.
- A 60-90 second demo script (shot list) and 5 example questions that showcase citations
  and refusal.
- Issue templates, CONTRIBUTING.md, "good first issue" labels list for adding new doc sources.

## Quality bar
- Type hints everywhere in src/, docstrings on public functions, no dead code.
- Small, pure, testable functions; interfaces for embedder/reranker/LLM/store so they can
  be swapped and mocked. Unit tests must run offline (mock LLM + embeddings).
- Meaningful error messages and logs; no bare excepts.
- Performance targets to measure and report on the free deployed instance: p50 time-to-first-token
  < 3s, p95 end-to-end < 10s, reported with and without the reranker. Report actuals honestly
  even if they miss the targets.
- Idempotent scripts; deterministic evals (fixed seeds, temperature 0 for judge, record
  model versions).
