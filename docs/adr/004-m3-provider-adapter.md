# ADR 004: M3 provider adapter and response cache

- Status: accepted
- Context: M3 needs a configurable Gemini generator and optional Groq fallback, zero-cost
  operation, offline tests, rate control, retries and persistent response caching.
- Decision: use the existing runtime `httpx` dependency directly behind the provider-neutral
  `Generator` protocol. Use Gemini's documented REST streaming endpoint and Groq's OpenAI
  compatible chat completions endpoint. Current model defaults are `gemini-3.8-flash` and
  `openai/gpt-oss-20b`; model IDs and endpoints remain settings. Both have a conservative,
  configurable local limiter default of 5 requests/minute. This is an application cap, not a
  representation of account quota: Gemini quotas vary by project/tier and Groq quotas by plan
  and model, so operators must check provider dashboards.
- Cache: stdlib SQLite under ignored `.data/`, keyed by SHA-256 of provider, model, generation
  parameters, system instructions and prompt; store response text and usage. Cache hits are
  replayed through the same downstream streaming and validation path.
- Credentials: validate only the selected provider's API key before calling it. Groq fallback
  defaults off and is attempted only when explicitly enabled.
- Alternatives: provider SDKs add dependency weight and duplicate interfaces; an external cache
  dependency is unnecessary because SQLite is in the standard library.
- Consequences: no provider calls occur during construction. Network calls are asynchronous,
  bounded by timeout and retry 429s with exponential delay. Cache files contain prompts and
  responses, so they remain local under `.data/` and must not be committed.
- References: [Gemini models](https://ai.google.dev/gemini-api/docs/models),
  [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits),
  [Groq API reference](https://console.groq.com/docs/api-reference),
  [Groq rate limits](https://console.groq.com/docs/rate-limits).
