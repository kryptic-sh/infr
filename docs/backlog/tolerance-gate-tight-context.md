# The tolerance gate's tight cache can drop the coopmat kernels

2026-12-28.

The gate sizes its KV cache to the prompt, the forced steps and two rows
(`forced_want_ctx`), below the KV padding floor (`Backend::kv_row_align`). A
prefill chunk whose end, rounded up to the tile of keys a coopmat kernel reads
(`FLASH_KV_TILE`, `NONFA_KV_TILE`), passes that size is refused the kernel. From
64 rows up and at most 512 keys it runs on the scalar `attn_kv`, not split-K
(`split_chunk`, `split_ok`). A default session has a long context and takes the
coopmat kernel for the same prompt, which the gate has then not scored.

Checked with `infr bench` on the RX 7900 XTX, prompts of 180 and 185 tokens, a
cache of the prompt plus 34 rows against a padded one: Qwen3-0.6B takes
`attn_flash_sg` in both; gemma-3-1b loses `attn_qk_warp`, `attn_softmax` and
`attn_pv_warp` in the tight one. The gate itself was not run.

The emulation tests already pad for this: `pad_kv_rows` in
`crates/infr-llama/tests/gpu_emulated_reference.rs`, and "Attention over a whole
model" in
[`precision-and-op-tap.md`](../testing/gpu-tolerance/precision-and-op-tap.md).
`a_context_short_of_the_deep_floor_keeps_its_prefill_tail_on_f32_attention`
relies on the refusal on purpose.

## What it would take

One possible fix is the same pin in the gate, `attn_flash.min_kv_deep = 0` (read
`pad_kv_rows` for what else it moves). A fix changes which kernels existing rows
are measured on, so each affected row needs its measurement again. First read
the dispatched kernels of each gate prompt (`ForcedLogits::kernels`) in both
caches.
