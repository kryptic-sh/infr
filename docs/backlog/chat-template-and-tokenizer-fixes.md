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

1. **A replayed assistant turn's `reasoning_content` is dropped.**
   `ChatMessageDto` has no such field (the response DTO does), and neither do
   `ChatMessage` nor `message_to_json`. llama.cpp passes it to the template;
   Qwen3's renders it in `<think>` for turns after the last user query, so in
   thinking-model tool loops infr's prompt differs. Fix: carry it through, with
   a render test that fails without it.
2. **A missing EOS id defaults to 2** (`chat/renderer.rs` `open_with_tokenizer`,
   `config/parse.rs`: `eos_token_id")?.unwrap_or(2)`). On a byte-level BPE
   vocabulary id 2 is an ordinary token (`#` in Qwen-style ones), which then
   joins the stop set. llama.cpp defaults by tokenizer model (2 for SPM, 11 for
   gpt2). Fix: the same per-model default, or no EOS.
3. **No in-tree test runs llama.cpp's vocab fixtures**
   (`models/ggml-vocab-*.gguf.inp/.out`); the matches `docs/server.md` cites
   were one-off. `deepseek_v4_tokenizes_as_llama_cpp` is ignored and skips
   without its model. Fix: an ignored test over the fixtures when
   `ref/llama.cpp` is present, or vendor them (MIT) for CI.

Not read: `stream.rs`, `tools.rs`, `tool_schemas.rs`, `grammar.rs`, the
`jinja2_text` tests, the streaming-decode window, `hf/tokenizer.rs` past its
first 320 lines.
