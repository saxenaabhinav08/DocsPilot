# ADR 007: M3 ask CLI is an API client

- Status: accepted
- Context: the CLI must share the same long-lived retrieval and generation service without
  duplicating provider setup, cache, citation validation or stream semantics.
- Decision: `docspilot ask` sends a streaming HTTP request to the configured `DOCSPILOT_API_URL`
  and renders SSE events. The FastAPI process owns retrieval indexes, the local response cache,
  provider credentials, and per-process rate limiters.
- Alternatives: constructing another retrieval/generation stack in the CLI would duplicate
  lifecycle and credential behavior. A remote API client is a thin client of the same service.
- Consequences: the API must be running before `docspilot ask`; direct operation without a
  server remains available through `/v1/ask` or the API's shared service, not a second CLI stack.
