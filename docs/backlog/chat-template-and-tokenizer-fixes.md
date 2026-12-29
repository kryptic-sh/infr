# Chat template and tokenizer: what the 2026-12-21 read left

2026-12-21.

**Tag:** chat · tokenizer · hardening · **Blocked on:** nothing

A review (2026-12-21, read only, nothing run) of `crates/infr-chat`'s template
rendering, `crates/infr-llama/src/tokenizer.rs` and `hf/tokenizer.rs`. The fuel
and recursion limits, the absence of file and env access, the bounded helper
widths and the template cache held up. Special tokens parsed in user text are
the documented policy (`docs/server.md`, "Control-token text in messages"), as
in llama.cpp's chat route. Not repeated:
[`hub-and-chat-leftovers`](hub-and-chat-leftovers.md),
[`chat-template-python-gaps`](chat-template-python-gaps.md),
[`smollm3-tools-dropped`](smollm3-tools-dropped.md),
[`chat-bos-policy`](chat-bos-policy.md),
[`chat-template-python-gaps`](chat-template-python-gaps.md),
[`chat-template-python-gaps`](chat-template-python-gaps.md),
[`tokenizer-llama-cpp-differences`](tokenizer-llama-cpp-differences.md),
[`serve-json-mode-leftovers`](serve-json-mode-leftovers.md),
[`tokenizer-llama-cpp-differences`](tokenizer-llama-cpp-differences.md),
[`held-utf8-tail`](held-utf8-tail.md), [`stuck-grammar`](stuck-grammar.md).

Not read: `stream.rs`, `tools.rs`, `tool_schemas.rs`, `grammar.rs`, the
`jinja2_text` tests, the streaming-decode window, `hf/tokenizer.rs` past its
first 320 lines.
