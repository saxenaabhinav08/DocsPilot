# ADR 006: M3 streaming ask API

- Status: accepted
- Context: M3 serves a streamed grounded answer from the shared retrieval service, with a stable
  event order and safe failure semantics.
- Decision: implement `POST /v1/ask` as SSE with `sources`, zero or more sanitized `token`
  fragments, authoritative `final`, `usage`, and `done`. Deterministic refusal emits `sources`,
  `refusal`, `usage`, `done`; an exception after headers emits terminal `error` with no `done`.
  Token fragments are withheld until the first valid citation is observed so an answer that fails
  citation validation can use the required no-token refusal sequence. TTFT is measured from API
  request entry through first token event emission; retrieval and generation durations are also
  reported separately.
- Fallback: Groq is only constructed as a fallback when the explicit setting is on and its key is
  present. It is tried only if the selected provider fails before emitting text; a partial stream
  failure remains terminal and is never silently switched mid-answer. The primary credential is
  required before retrieval/provider activity, and the fallback credential is not required for a
  primary-provider request.
- Consequences: citation-late answers can have high TTFT because of the safety buffer; this is
  measured rather than presented as provider latency. Usage logs are allowlisted structured
  telemetry and omit question, prompt, answer, keys and document text.
