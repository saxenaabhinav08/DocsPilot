# DocsPilot

DocsPilot provides grounded, cited answers from open-source library documentation and a reproducible evaluation suite.

See [SPEC.md](SPEC.md) for scope and milestone details. The M1 ingestion pipeline pulls FastAPI and Pydantic documentation from upstream repositories at ingest time. Run `make ingest SOURCE=fastapi STRATEGY=heading` after starting Qdrant with `docker compose up -d qdrant`. Source repositories are cached under `.data/sources/` and are not committed. Supported strategies are `fixed`, `recursive`, and `heading`.

