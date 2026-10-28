# ADR 001: Foundation stack

## Context

DocsPilot needs a minimal, reproducible foundation matching the stack and zero-cost constraints in `SPEC.md`. The service must start locally, expose health status, and provide a CI gate before product features are added.

## Decision

Use Python 3.11 managed by uv, FastAPI with Pydantic settings, Uvicorn, Ruff, strict mypy, pytest, and pre-commit. Run Qdrant as a local Docker Compose service. Emit JSON logs to stderr. Keep the app and vector store in one Compose project. The initial health endpoint reports API process availability only.

## Alternatives

- Poetry or pip-tools: not selected because the project specification names uv.
- Flask or a custom HTTP server: not selected because the specification names FastAPI.
- Hosted vector database: not selected because local Qdrant satisfies the foundation requirement without requiring a paid resource or account.
- Plain text logs: not selected because the project requires structured JSON logging.

## Consequences

The scaffold remains small and has no LLM calls. Python and dependency versions are pinned through project metadata and the uv lockfile. Qdrant readiness gates app startup. The health endpoint does not yet test Qdrant connectivity; readiness checks can be expanded with retrieval work.

