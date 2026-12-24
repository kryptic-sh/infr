# Skip attention combine pass when `n_splits == 1`

2026-12-25.

**Kind:** Vulkan performance (dispatch amortization); Plan 48 S5.

Several attention paths still emit a separate combine dispatch even when only a
single K-split runs:

- **Prefill (`crates/infr-vulkan/src/recorder/attention_prefill.rs`):**
  `attn_flash_reg`, `attn_flash_warp`, and the staged flash builds
  (`FlashStage::On` / dequant) always write online-softmax partials into
  `po`/`pm`/`pl` and follow up with `attn_flash_combine`, even when
  `n_splits == 1`.
- **Decode (`attn_decode` / `attn_combine_live`):** at shallow decode depth
  where a single split covers the KV cache, `attn_combine_live` still runs as a
  separate pass (28 extra dispatches per token on Qwen3-0.6B).

**To do:** write the final output directly when `n_splits == 1` (skipping
`attn_flash_combine` and `attn_combine_live`), verify bit-identity or tolerance
bounds, and measure both shallow and 16k/32k depth.
