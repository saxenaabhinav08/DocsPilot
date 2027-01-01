# DocsPilot

DocsPilot is a multi-source retrieval-augmented generation (RAG) application for technical
documentation. It retrieves evidence from FastAPI and Pydantic docs, presents source citations,
and includes evaluation tooling for inspecting evidence retrieval and controlled generation.
Citation checks validate references to retrieved material; they do not prove that an answer is
factually correct or that a citation entails the associated claim.

**Strict evidence Hit@10 rose from 55.1% to 68.0% (147 tuning questions, exploratory; [results](#retrieval-evaluation-results)).**

## Retrieval evaluation results

These are two separate paired exploratory comparisons. **Strict evidence Hit@10** counts a question
as a hit when at least one retrieved chunk in the top ten has the gold source and document URL and
contains the complete verbatim evidence quote as a substring. It measures evidence retrieval, not
generated-answer correctness.

### 147-question tuning pool

| Retrieval method | Strict Hit@10 |
| --- | ---: |
| BM25 | 68/147 (46.26%) |
| Dense | 81/147 (55.10%) |
| Original hierarchical hybrid RRF | 81/147 (55.10%) |
| Depth-optimized hierarchical RRF | 87/147 (59.18%) |
| Unified Global RRF | 100/147 (68.03%) |

Compared with the original hierarchical hybrid result, Unified Global RRF gained 12.93 percentage
points (23.46% relative), with 19 additional evidence hits and no previously successful hits lost.
The 147-question pool was used to choose the Unified Global RRF strategy, so it is tuning evidence.

### 35-question diagnostic set

| Strategy | Strict Hit@10 |
| --- | ---: |
| Hierarchical RRF | 29/35 (82.86%) |
| Unified Global RRF | 32/35 (91.43%) |

The diagnostic set includes five earlier questions and the 30 additional questions. The 30
additional questions are documentation-informed diagnostic questions with selected supporting
evidence. They have not been independently verified. Unified Global RRF had three more evidence
hits and lost none from the hierarchical result on this set.

## Engineering highlights

- Ingests Markdown docs with heading-aware, recursive, or fixed-size chunking.
- Combines dense Qdrant search and sparse BM25 with Unified Global RRF by default; hierarchical RRF
  remains selectable.
- Provides evidence search through a CLI and FastAPI, plus streamed answers with citation checks
  and grounding-based abstention.
- Includes controlled generation evaluation with a shared hard attempt budget and incremental
  result persistence.
- Uses versioned evaluation data, a hash-chained review ledger, promotion integrity checks, Docker
  Compose, pytest, Ruff, and mypy.

## Architecture

The upper path is a separate batch ingestion and indexing run; updating its local source cache may
clone or pull upstream documentation. The lower path is online query handling. The retrieval
service loads chunk payloads from Qdrant at startup; it builds the per-source BM25 index for
hierarchical fusion at startup and builds the shared BM25 pool lazily for Unified Global RRF.

```mermaid
flowchart TB
  subgraph Ingest[Batch ingestion and indexing]
    FA[FastAPI docs repository]
    PY[Pydantic docs repository]
    Loader[Load configured Markdown docs]
    Chunk[Heading-aware chunking]
    Embed[Sentence Transformers BGE embeddings]
    Qdrant[(Qdrant vectors and chunk metadata)]
    FA --> Loader
    PY --> Loader
    Loader --> Chunk
    Chunk --> Embed
    Chunk --> Qdrant
    Embed --> Qdrant
  end

  subgraph Query[Online search and answer]
    User[User question]
    Entry[CLI search or FastAPI ask]
    Dense[Dense retrieval from Qdrant]
    Sparse[In-memory BM25]
    RRF[Unified Global RRF]
    Select[Evidence selection and context assembly]
    Generate[Grounded generation through HTTP provider adapter]
    Validate[Citation-reference validation and abstention checks]
    Output[Ranked evidence or streamed answer and citations]
    User --> Entry
    Entry --> Dense
    Entry --> Sparse
    Qdrant --> Dense
    Qdrant -. chunk payloads at service startup .-> Sparse
    Dense --> RRF
    Sparse --> RRF
    RRF --> Select
    Select --> Generate
    Generate --> Validate
    Validate --> Output
    RRF --> Output
  end

  subgraph Evaluation[Controlled generation evaluation]
    Eval[Explicitly authorized evaluation run]
    Budget[Shared provider-attempt budget]
    Persist[Incremental JSONL results and run summary]
    Eval --> Budget
    Budget --> Generate
    Eval --> Persist
  end
```

## Technology

- **Language:** Python 3.11.
- **API and validation:** FastAPI, Pydantic, and Pydantic Settings.
- **Retrieval:** Sentence Transformers with the `BAAI/bge-small-en-v1.5` embedding model, Qdrant,
  `rank-bm25`, and in-project RRF implementations.
- **Optional ranking:** `BAAI/bge-reranker-base` cross-encoder, disabled by default.
- **Provider transport:** HTTPX-based adapters for configured Gemini and Groq endpoints; no provider
  call is needed for search or the test suite.
- **Configuration and packaging:** YAML, `uv`, and a locked `uv.lock`.
- **Testing and quality:** pytest, Ruff, and mypy.
- **Deployment:** Docker and Docker Compose.

## Quick start

Prerequisites: Git, Python 3.11, `uv`, and Docker Compose. The commands below use PowerShell.

```powershell
git clone https://github.com/saxenaabhinav08/DocsPilot.git
Set-Location DocsPilot
uv sync --locked
Copy-Item .env.example .env
docker compose up -d qdrant
uv run python -m docspilot.ingest.cli --source fastapi --strategy heading
uv run python -m docspilot.ingest.cli --source pydantic --strategy heading
uv run uvicorn docspilot.api.app:app --reload
```

The first ingestion run downloads the configured embedding model and clones the documentation
repositories described in [`sources.yaml`](sources.yaml). To check the local API from another
PowerShell terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
uv run docspilot search "How do I declare a response model?"
uv run docspilot ask "How do I declare a response model?"
```

`search` prints ranked evidence and does not require provider credentials. `ask` streams a
generated response from the running API and requires credentials for the selected provider. Set
`DOCSPILOT_GENERATION_GEMINI_API_KEY` or `DOCSPILOT_GENERATION_GROQ_API_KEY` in your environment
or local ignored `.env`; use a real value only on your machine, never in a commit. Gemini is the
configured provider default. Groq selection and fallback are configuration options, and fallback
is disabled by default.

## Docker deployment

`docker compose up -d --build` builds the API image and starts the API and Qdrant services. The
image includes `sources.yaml` and sets `DOCSPILOT_REPOSITORY_ROOT=/app`, which lets the installed
application find its source registry. Compose stores Qdrant data in the named `qdrant_data` volume.
The health endpoint confirms that the API process started; it does not confirm that collections,
embedding weights, retrieval, or generation are ready.

Initialize the Qdrant collections by running the ingestion commands from a host checkout while
pointing `DOCSPILOT_QDRANT_URL` at `http://localhost:6333`, or run the ingestion module in an
appropriately configured environment. The first dense query in a container may need to download
the configured embedding model unless a compatible local model cache is provided. Docker Compose
does not configure a model-cache volume by default.

## Testing and evaluation

Run the offline tests and quality checks with:

```powershell
uv run --offline pytest
uv run --offline ruff check .
uv run --offline ruff format --check .
uv run --offline python -m mypy src/
```

For project layout and controlled evaluation usage, see
[`docs/development-and-evaluation.md`](docs/development-and-evaluation.md). For retrieval metric
definitions and experiment details, see [`docs/eval-methodology.md`](docs/eval-methodology.md).

## Limitations and future work

- Retrieval metrics measure evidence retrieval, not answer correctness, hallucination rates, or
  production-scale performance; no controlled latency improvement or live-provider generation
  accuracy is reported.
- The 147-question tuning set informed strategy selection. The 35-question diagnostic set is not
  representative; its additional questions are documentation-informed and not independently
  verified. Dataset labels still need independent human review; historical or AI-assisted records
  do not provide it.
- Saved evaluation artifacts are local and are not included here. Normal ingestion follows upstream
  `main`, so reproducing historical results requires the matching source revision and index
  provenance and may not reproduce exactly.

DocsPilot is licensed under MIT; see [LICENSE](LICENSE). This project license does not override the
terms for third-party dependencies, upstream documentation, or embedding models. Review those
components' own notices and terms; this statement is not a comprehensive legal-compliance assessment.

## Author

**Abhinav Saxena**

- GitHub: [saxenaabhinav08](https://github.com/saxenaabhinav08)
- LinkedIn: [Abhinav Saxena](https://www.linkedin.com/in/abhinavsaxena01/)
