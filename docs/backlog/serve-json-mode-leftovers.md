# `infr serve`: what JSON mode, the Host check and prepare-once left

2026-11-21.

`response_format`, the `Host` check, SSE keep-alive, `serve.max_body_bytes` and
preparing a request before it takes a slot have shipped. Left, all read in code
unless marked. The decisions and what JSON mode does are in `docs/server.md`,
"Tool calls and constrained replies" and "Request fields" (`max_tokens: -1`):

- **The `/v1/chat/completions` prompt is still tokenized twice**
  (`prepare_for_server`) — once to count it, once inside the backend, which
  takes text. `/v1/completions` was fixed via `prepare_completion_for_server`
  and `GenBackend::generate_ids` (`975847611`). Removing the remaining double
  tokenization needs a token-input path on every backend. The render and the
  grammar compile happen once.
- **Not compiled or run here:** the macOS-only `supports_constraint` and
  `max_prompt_tokens` overrides on `SpecMetalChat` in `chat/metal.rs`; JSON mode
  on Metal; the DiffusionGemma reply trim on a real model (its sizing is tested
  as a pure function).
