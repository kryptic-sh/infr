# Serve API: recorded client fixtures, multi-turn cache verification and open policy questions

2026-12-29.

All 16 implementation slices for `/v1/messages`, `/v1/responses`,
`/v1/embeddings`, and `infr launch` have landed (`docs/server.md`). Unknown
model fallback is tracked in [`unknown-model-name`](unknown-model-name.md) and
`/v1/messages` edge cases in
[`messages-api-leftovers`](messages-api-leftovers.md).

Still open:

- **Live client recordings:** sanitized in-tree regression fixtures for Claude
  Code, Codex, and the official Anthropic and OpenAI SDKs have landed in
  `crates/infr-server/src/golden_tests/client_fixtures.rs`; live captures from
  real client sessions can replace or extend them once recorded against a
  running server.
- **Multi-turn real-model prompt-cache verification:** run Claude Code and Codex
  reading, editing, and testing a small project over many turns against a real
  model, confirming `usage` shows prompt-cache reuse from turn to turn.
- **Open decision Q1 (text sent beside tool results):** decide whether to keep
  appending it to the last tool message (recommended, preserves prompt cache on
  Qwen templates) or emit it as a separate user message as sent.
- **Open decision Q2 (hosted tools on `/v1/responses`):** decide whether to keep
  dropping them with a warning unless `tool_choice` forces one (recommended, as
  Codex may send `web_search` by default) or refuse.
