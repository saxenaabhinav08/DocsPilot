# DocsPilot

DocsPilot provides grounded, cited answers from open-source library documentation and a reproducible evaluation suite.

See [SPEC.md](SPEC.md) for scope and milestone details. The M1 ingestion pipeline pulls FastAPI and Pydantic documentation from upstream repositories at ingest time. Run `make ingest SOURCE=fastapi STRATEGY=heading` after starting Qdrant with `docker compose up -d qdrant`. Source repositories are cached under `.data/sources/` and are not committed. Supported strategies are `fixed`, `recursive`, and `heading`.

Search all configured sources with `docspilot search "How do I declare a response model?"`. Restrict search with repeatable `--source` options and choose a chunk strategy with `--strategy fixed|recursive|heading`; the configured default is `heading`. Ingest each source and strategy you plan to search, for example `make ingest SOURCE=pydantic STRATEGY=heading`. Search uses local BGE embeddings, BM25 and reciprocal-rank fusion; the cross-encoder and basic query rewrite are disabled by default and can be enabled with `DOCSPILOT_RETRIEVAL_RERANK_ENABLED=true` and `DOCSPILOT_RETRIEVAL_QUERY_REWRITE_ENABLED=true`. Each stage has an independent config switch. The first dense indexing/search run downloads the configured local model weights.

Qdrant mode is shared by ingestion and retrieval: when `DOCSPILOT_QDRANT_URL` is set, both use that server; when unset, both use embedded storage at `.data/qdrant`. The example environment selects server mode. Embedded Qdrant holds an exclusive file lock, so stop the DocsPilot server before running ingestion against the same embedded path. Retrieval loads BM25 indexes once at API startup and queries the dense vectors already stored in Qdrant.

