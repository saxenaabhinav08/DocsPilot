# KICKOFF.md — messages to paste into Codex, one per milestone

Setup (once):
1. Create an empty GitHub repo `docspilot`, clone it, put `SPEC.md`, `AGENTS.md` and this file in the root, commit.
2. Open Codex in the repo. Paste the messages below one at a time. Review each milestone's output
   (run the acceptance command yourself) before pasting the next.
3. If Codex drifts or does extra work, reply: "Stay within the milestone. Revert anything outside it."
4. Free keys you need before Message 3: a Gemini API key (Google AI Studio) and a Groq API key.
   Put them in a local `.env` (never commit it). Create a free Hugging Face account before Message 7.
5. This is the zero-cost version: if Codex proposes anything that needs a paid plan, say no and tell it
   to follow the "Budget constraint" section in SPEC.md.

---

## Message 0 — Foundation (M0)
Read SPEC.md and AGENTS.md fully. Do Milestone 0 only.

Scaffold the repo exactly per the layout in SPEC.md: uv project (Python 3.11), ruff, mypy strict on src/,
pre-commit, Makefile targets (ingest, eval, serve, test, lint, report; unimplemented ones should print a
clear "not implemented until Mx" message), docker compose with the app and Qdrant, pydantic-settings
config with .env.example, structured JSON logging, a /health endpoint, and a GitHub Actions workflow running
lint + type-check + tests. Add a placeholder README and write ADR 001 recording the stack.

Run the acceptance checks, commit, print the summary, then STOP.

---

## Message 1 — Ingestion (M1)
Do Milestone 1 only. Re-read the M1 section of SPEC.md first.

Build the ingestion pipeline: sources.yaml-driven loaders (start with FastAPI and Pydantic docs pulled from
their upstream git repos at ingest time, not committed), cleaning, the three chunkers behind one interface,
chunk metadata, Qdrant indexing with content-hash incremental re-indexing, and the `make ingest` CLI.
Write thorough unit tests for every chunker, including a huge code block, empty sections and nested headings.
Run `make ingest SOURCE=fastapi STRATEGY=heading` and report chunk counts per strategy in the summary.
Commit and STOP.

---

## Message 2 — Retrieval (M2)
Do Milestone 2 only.

Implement dense, BM25, hybrid (RRF), optional cross-encoder rerank and optional query rewriting. Every stage
must be toggleable through config so evals can ablate it. Return scored chunks with provenance and per-stage
timings. Add the `docspilot search "<q>"` CLI and integration tests with a tiny fixture corpus.
Commit and STOP.

---

## Message 3 — Grounded generation (M3)
Do Milestone 3 only.

Implement a provider-agnostic LLM adapter with Gemini and Groq free-tier backends, a persistent disk cache
keyed on (model, params, prompt), a requests-per-minute limiter, and backoff on 429s (see "Zero-cost rules"
in AGENTS.md), grounded prompt with [n] citations, citation
validation, the refusal path (score threshold plus insufficient-context check), SSE streaming with structured
citation events, and token/cost accounting. Add `POST /v1/ask`. Tests must mock the LLM and include
out-of-scope questions that must be refused. Commit and STOP.

---

## Message 4a — Eval datasets (M4, part 1)
Do the DATASET half of Milestone 4 only.

Build the golden set generation scripts (resumable, batched to respect free-tier rate limits, using the
LLM disk cache) and schema, generate >=200 candidate questions across the required
categories (including 40+ unanswerable), implement the human review CLI (accept/edit/reject, resumable, writes
`verified: true`), and the tuning/test split. Do NOT mark any item as verified yourself.
Write evals/datasets docs and the first draft of docs/eval-methodology.md. Commit, then STOP and tell me how
many items I need to review.

(Your job now: review at least 60 items with the CLI before continuing.)

---

## Message 4b — Metrics, judge, runner, report (M4, part 2)
Do the rest of Milestone 4.

Implement retrieval metrics, generation metrics, the LLM judge (different model from the generator, temp 0),
judge calibration against my verified subset (Cohen's kappa and % agreement), bootstrap confidence intervals,
the experiment runner with the YAML configs listed in SPEC.md, the auto-generated latest.md/json report with
commit hash/date/dataset version, the automatic failure analysis with categories, the README table generator
script, and a retrieval-only PR eval-regression CI gate (no LLM calls in CI). Retrieval-only experiments
must need zero LLM calls; LLM-judged runs must be resumable and fully cached, and if you hit a free-tier
quota, stop cleanly and tell me what's left. Run the full experiment grid and show me the real results.
If the judge agreement is poor, tell me instead of hiding it. Commit and STOP.

---

## Message 5 — Improve using the evals (M5)
Do Milestone 5 only.

Read evals/reports/latest.md and the failure analysis. Propose the 3+ highest-value improvements ranked by
expected impact, each with a hypothesis. Implement them one at a time: change -> re-run evals -> record
before/after (with confidence intervals, tuning split and held-out test split separately) in
docs/improvements.md. Revert any change that doesn't help and record that too. Commit and STOP.

---

## Message 6 — API hardening + frontend (M6)
Do Milestone 6 only.

Finish the API (/v1/feedback, /v1/sources, /metrics, rate limiting, input validation, prompt-injection
hardening, optional API keys) and build the React + TypeScript + Tailwind frontend per SPEC.md, including
clickable citations with highlighted snippets, feedback buttons, and the /benchmarks page that renders
evals/reports/latest.json. Add feedback persistence, the downvotes-to-candidate-eval-items script, and a
Playwright smoke test. Commit and STOP.

---

## Message 7 — Deployment (M7)
Do Milestone 7 only.

Target the zero-cost deployment in SPEC.md: a Hugging Face Spaces Docker Space (port 7860, config via Space
secrets), with the frontend served from FastAPI as a single deployable. Decide the production vector store
(Qdrant Cloud free cluster vs embedded Qdrant with the index built at image build time) in an ADR. Add
cold-start handling, a GitHub Actions job that deploys to the Space, caching, rate-limit-aware retries and
timeouts, graceful degradation, and a modest load test with results under docs/.
Also write the optional single-EC2 Terraform in /infra as a documented, NOT-applied module with a cost
estimate. Never run terraform apply. Give me the exact steps to create the Space and set its secrets.
Commit and STOP.

---

## Message 8 — Launch assets (M8)
Do Milestone 8 only.

Write the README (benchmark table generated by script, architecture mermaid diagram, quickstart under 5
commands, honest limitations), docs/blog-post.md built around the single most interesting eval finding with
charts in docs/img, docs/interview-notes.md (decision, alternatives, why it won, supporting metric),
the demo script with 5 showcase questions, CONTRIBUTING.md, and issue templates. Every number must come
from the generated reports. Commit and STOP.

---

## Handy recovery prompts
- Drift: "You did work outside the milestone. List the files you changed that aren't needed and revert them."
- Fake progress: "Show the raw output of the acceptance command. Don't summarize it."
- Failing tests: "Find the root cause. Do not weaken the test or the threshold."
- Quality pass: "Review your own diff as a strict senior reviewer. List problems, then fix them."
- Before you move on: "What are the 3 biggest risks or weak spots in what you just built?"
