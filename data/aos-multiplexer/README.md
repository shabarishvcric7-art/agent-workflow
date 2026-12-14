# AosMultiplexer
AosMultiplexer

## Changelog

### 0.8.0

- One usage contract on every chat route (chat/completions and the Responses API,
  buffered and streamed), built by one helper (`_usage_metadata`):
  `usage_metadata.input_tokens` is the whole prompt, cached part included, and
  `input_token_details.cache_read` is the cached part of it, so
  `cache_read <= input_tokens` and the uncached input is `input_tokens - cache_read`.
  A cached count above the prompt is now clamped to it (callers subtract it).
  `cache_read` is still left out when it is 0: read absent as 0. A chat stream whose
  surface rejected `stream_options` carries no usage at all, as before.
- The served model: `response_metadata["model_name"]` (and `llm_output["model_name"]`
  on buffered calls) is the model the gateway says it served (for example
  `gpt-4.1-2025-04-14` for deployment `gpt-4.1`), falling back to the deployment
  name. The multiplexer never switches model inside a call (its resends change only
  parameters of the same deployment), so this is the model to size and count by.
  Unchanged in behaviour; now pinned by tests per route
  (`tests/test_usage_served_model.py`), including the factory's api-key route
  (langchain_openai `AzureChatOpenAI`), which reports the same contract.

### 0.7.0

- A prompt too large for the model raises `ContextWindowExceededError` instead of a plain
  `requests.HTTPError`, on chat/completions and the Responses API, buffered and streamed
  (in-stream failure events raise `ContextWindowExceededStreamError`, which is also a
  `RuntimeError` as before). It is a subclass of what was raised before, with the same
  message, so existing handlers are unaffected. It carries `model`, `status`, `code`,
  `raw_message`, `limit_tokens` and `requested_tokens` (None when the message does not
  state them). It is sent once and never resent, even with the `ROCKGPT_RESEND_ANY_400`
  kill switch on (which still resends every other 400 as before).
- `classify_context_overflow(status, body)` and `is_context_overflow(exc)` recognise the
  same rejection in any client's error body or exception, from one pattern table
  (`_CONTEXT_OVERFLOW_PATTERNS` in `msal_provider.py`).
- Patterns captured from the ROK dev gateway on 2026-11-23 (BE-0; bodies in
  `tests/fixtures/be0_bodies.json`): code `context_length_exceeded` (chat and Responses);
  "maximum context length is N tokens. However, your messages resulted in M tokens"
  (gpt-4o, gpt-4.1, o1 on chat); "Input tokens exceed the configured limit of N tokens.
  Your messages resulted in M tokens" (gpt-5.x on chat); "Your input exceeds the context
  window" (Responses, no numbers; streamed as an `error` event then `response.failed`);
  "prompt is too long: M tokens > N maximum" (Claude via Foundry, no code); "Request
  context length (M tokens) exceeds the maximum sequence length for this model (N
  tokens)" (Llama via Foundry, comma-formatted numbers). Documented only, not seen on the
  gateway: code `string_above_max_length` and the "However, you requested M tokens" form.
- `ROCKGPT_OVERFLOW_TEXT_MATCH` (default on): also recognise an overflow by its message
  text when the body has no overflow code (Claude and Llama have none). Off = code only.
- A Responses-route 429 caused by the request's size alone (its characters / 4, which is
  what that route charges, over the `x-ratelimit-limit-tokens` the 429 states) is not
  retried: it raises `ContextWindowExceededError` with `status=429`,
  `code="rate_limit_exceeded"`. Any other 429 is retried as before.
  `ROCKGPT_OVERSIZE_429_FINAL` (default on) turns this off.

<!-- pipeline trigger 2026-11-24 -->
