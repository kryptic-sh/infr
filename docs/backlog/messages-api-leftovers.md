# `/v1/messages`: what a client may meet that nobody has tried

2026-12-27.

Left by [plan 59](../plan/59-serve-api.md), slices 8 and 9. None was tried with
Claude Code or an Anthropic SDK; slice 10 records their requests, which decides
each.

- **Blocks that stop a conversation for good.** A `document`, `search_result` or
  `tool_reference` block, in a turn or in a `tool_result`, answers `400`
  (`anthropic/history.rs`). A client resends the whole conversation with each
  request, so every later turn fails too. Decision D2 of the plan turns an image
  into a note for that reason. To decide: a note for these as well, as for
  images, or the text inside where there is some.
- **Reasoning the reply's reader places only at the end** still ends the reply
  on a stop sequence written in it: a second block after a tool call
  ([second-think-block](second-think-block.md)), and any block, the first
  included, after a tool-call opener that never closes (prose quoting
  `<tool_call>`), since until then the opener gates `<think>`
  (`stream/think_gate.rs`). The matcher cannot know sooner than the splitter.
- **Reasoning fields on a model that cannot follow them.** An
  `output_config.effort` on a model that does not reason answers `400`, and so
  does `thinking: {"type": "disabled"}` where the template reads the level and
  cannot be switched off, as the chat route does (`thinking::resolve`). A client
  that sends either with every request cannot use such a model.
- **Stop sequences** share the chat route's limits (`stop_sequences` in
  `request/params.rs`), lower than a client of Anthropic's may expect.
- **A stream as a client reads it:** a tool call's input comes in one delta
  (`anthropic/stream.rs`).
- **Quiet stretches longer than a client's limit.** A long queue wait, a long
  prefill and a tool call generated whole bring nothing but pings, and Claude
  Code ends such a stream after some minutes (its docs, "Streaming idle
  watchdogs"; `CLAUDE_STREAM_IDLE_TIMEOUT_MS` sets the timeout). Not tried: how
  long this server can stay quiet that way, and what slice 10's guide or the
  stream should do about it.
- **Unchecked:** that a client takes an empty `signature` back, and a tool call
  `id` without `toolu_`; and the real-model test
  `a_messages_request_is_answered_on_a_real_model` on a GPU.
