# ADR 003: Reuse Qdrant vectors and retrieval indexes

## Context

The M2 retrieval path re-embedded every document in `RetrievalEngine.__init__` when a
search was constructed. The ingestion CLI and search CLI also hard-coded embedded Qdrant,
even though `qdrant_url` is configured for the Docker Qdrant server. An API request path
would therefore repeat expensive work and could read a different index from ingestion.

## Decision

Use one `create_qdrant_client` factory from `core/qdrant.py` in ingestion, CLI retrieval,
and API startup. A non-empty `qdrant_url` selects server mode; an unset or blank value
selects embedded `.data/qdrant` storage. Index collections continue to store vectors in
Qdrant. Dense searches embed only the query and ask Qdrant to rank stored vectors.

Build per-source BM25 indexes once in a `MultiSourceRetrievalService`. The CLI builds a
short-lived service per invocation; the FastAPI lifespan builds one service per app
process and reuses it for the process lifetime. Search keeps per-collection rankings and
uses RRF across dense/BM25 and across source collections.

At service load, verify that collection payloads record the configured embedding model,
collections use the unnamed vector expected by this code, and all vector dimensions match
the configured embedder. Incompatible indexes fail with a reindex command. Existing
collections with absent model metadata or named/dimension-incompatible vectors are not
modified automatically.

## Alternatives

- Re-embed all documents at every search: this makes request latency scale with the full
  corpus and ignores vectors already persisted during ingestion.
- Build `RetrievalEngine` once at API startup: this avoids per-request work but still
  recomputes all document vectors at every process start.
- Keep separate embedded/server client selection in each CLI and API caller: this permits
  ingestion and serving to silently use different indexes.

## Consequences

Dense retrieval performs one local query embedding per search and delegates corpus vector
ranking to Qdrant. BM25 retains all chunk text and its sparse index in memory for each
configured source; memory use grows with corpus size. API cold start includes loading
payloads and building BM25. The local embedded path locks its storage directory and must
not be ingested concurrently with a running DocsPilot process using that same path. Server
mode allows ingestion and serving to connect to the same Qdrant service.
