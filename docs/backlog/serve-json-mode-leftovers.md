# `infr serve`: what JSON mode, the Host check and prepare-once left

2026-11-21.

`response_format`, the `Host` check, SSE keep-alive, `serve.max_body_bytes` and
preparing a request before it takes a slot have shipped. Left, all read in code
unless marked. The decisions and what JSON mode does are in `docs/server.md`,
"Tool calls and constrained replies" and "Request fields" (`max_tokens: -1`):

- **Not compiled or run here:** the macOS-only `supports_constraint` and
  `max_prompt_tokens` overrides on `SpecMetalChat` in `chat/metal.rs`; JSON mode
  on Metal; the DiffusionGemma reply trim on a real model (its sizing is tested
  as a pure function).
