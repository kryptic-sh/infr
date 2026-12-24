# A second `<think>` is content in plain text and reasoning after a tool call

2026-12-07.

Waiting on the owner.

With thinking on, `ChatStream` treats only a reply's first `<think>` as
reasoning; a later one in plain text is content. In a held stretch (from a tool
opener on) `settle_held` runs `reasoning_spans`, which splits out every one.
`chat_stream_agrees_with_reasoning_spans_on_generated_replies` leaves such
replies out.

- **Later tags stay text everywhere:** changes `reasoning_spans` and flips the
  reasoning-between-calls tests (`docs/server.md`, "Streamed tool calls").
- **Later blocks are reasoning everywhere:** `emit_with` needs a reasoning
  region per block.

Recommendation (not an answer): the second; it keeps the documented rule for
tool loops. Neither was tried.
