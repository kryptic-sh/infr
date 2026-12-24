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
[`sidecar-tokenizer-test`](sidecar-tokenizer-test.md),
[`tokenizer-llama-cpp-differences`](tokenizer-llama-cpp-differences.md),
[`held-utf8-tail`](held-utf8-tail.md), [`stuck-grammar`](stuck-grammar.md).

1. **No in-tree test runs llama.cpp's vocab fixtures**
   (`models/ggml-vocab-*.gguf.inp/.out`); the matches `docs/server.md` cites
   were one-off. `deepseek_v4_tokenizes_as_llama_cpp` is ignored and skips
   without its model. Fix: an ignored test over the fixtures when
   `ref/llama.cpp` is present, or vendor them (MIT) for CI.

Not read: `stream.rs`, `tools.rs`, `tool_schemas.rs`, `grammar.rs`, the
`jinja2_text` tests, the streaming-decode window, `hf/tokenizer.rs` past its
first 320 lines.
