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
- Notional token prices are configurable for telemetry only. The checked-in Gemini defaults are
  $0.75 input / $3.75 output per million tokens (Gemini 3.8 Flash introductory pricing through
  2026-12-31); Groq defaults are $0.075 / $0.30 for GPT-OSS 20B. These values do not authorize
  paid-tier use and actual spend remains zero only when the account stays within its free tier.
- Cache: stdlib SQLite under ignored `.data/`, keyed by SHA-256 of provider, model, generation
  parameters, system instructions and prompt; store response text and usage. Cache hits are
  replayed through the same downstream streaming and validation path.
- Credentials: validate only the selected provider's API key before calling it. Groq fallback
  defaults off and is attempted only when explicitly enabled.
- Alternatives: provider SDKs add dependency weight and duplicate interfaces; an external cache
  dependency is unnecessary because SQLite is in the standard library.
- Consequences: no provider calls occur during construction. Network calls are asynchronous,
  bounded by timeout and retry transient failures with exponential delay. The SQLite cache stores
  generated responses and usage; prompts contribute to the one-way cache digest and are not stored.
  Cache data remains under ignored `.data/` and must not be committed.
- References: [Gemini models](https://ai.google.dev/gemini-api/docs/models),
  [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits),
  [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing),
  [Groq API reference](https://console.groq.com/docs/api-reference),
  [Groq model and pricing](https://console.groq.com/docs/model/openai/gpt-oss-20b),
  [Groq rate limits](https://console.groq.com/docs/rate-limits).
