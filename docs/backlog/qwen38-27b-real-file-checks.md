# Qwen3.8-27B: streamed logits, tolerance cases, and RX 7900 XTX benchmark

2026-12-30.

`unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL` and `ggml-org/Qwen3.8-27B-GGUF:Q4_K_M`
(merged tensors) match `llama.cpp` CPU logits
([`models/qwen35.md`](../models/qwen35.md#qwen38-27b-against-llamacpp)), and
`UD-Q3_K_XL` passes resident Vulkan logits, chat, and tool calls on an RX 9060
XT.

Still open:

- **`Q4_K_M` full-position KL spread:** check all positions of `Q4_K_M` against
  `llama.cpp`'s own spread (including the 2413-token row where CPU max diff is
  `1.25` vs `0.63` for `UD-Q3_K_XL`), deeper prompts, and the f32 CPU reference
  at 594+ tokens.
- **Streamed Vulkan check:** verify Vulkan logits on `Q4_K_M` (`18.07 GiB`)
  streamed on a 16 GB card as the test of a dense model that does not fit
  resident.
- **Golden, tolerance, and bench:** add a self-skipping `tests/cpu_backend/`
  golden keyed on `find_gguf`, add computed-limit `gpu_tolerance` rows
  ([`computed-limits`](../plan/computed-limits.md)), and run `infr compare` on
  the RX 7900 XTX.
