# `/v1/messages`: what a client may meet that nobody has tried

2026-12-27.

Left by [plan 59](../plan/59-serve-api.md), slices 8 to 10. Claude Code 2.1.358
and the official Python SDK (`anthropic` 2.25.0) have been run against the
server.

- **No tool search.** A `tool_reference` block, in a turn or in a `tool_result`,
  answers `400` (`anthropic/history.rs`). Claude Code goes on without tool
  search after that, with every tool declared in full. A client that resends
  such a block would fail on every later turn.
- **Reasoning the reply's reader places only at the end** still ends the reply
  on a stop sequence written in it: a second block after a tool call
  ([second-think-block](second-think-block.md)), and any block, the first
  included, after a tool-call opener that never closes (prose quoting
  `<tool_call>`), since until then the opener gates `<think>`
  (`stream/think_gate.rs`). The matcher cannot know sooner than the splitter.
- **Stop sequences** share the chat route's limits (`stop_sequences` in
  `request/params.rs`), lower than a client of Anthropic's may expect.
- **Quiet stretches longer than a client's limit.** A long queue wait, a long
  prefill and a tool call generated whole bring nothing but pings, and Claude
  Code ends such a stream after some minutes (its docs, "Streaming idle
  watchdogs"; `CLAUDE_STREAM_IDLE_TIMEOUT_MS` sets the timeout). The guide
  ([Using Claude Code](../server.md#using-claude-code)) says so. Not tried: how
  long this server can stay quiet that way, and whether the stream should do
  more about it.
- **Unchecked:** the TypeScript SDK; and the real-model test
  `a_messages_request_is_answered_on_a_real_model` on a GPU.
