# qwen4exp: paged experts without the PLE table in VRAM

2026-12-30.

`qwen4exp` gathers `per_layer_token_embd.weight` lazily on the host
(`qwen4_ple_rows` in `crates/infr-llama/src/seam.rs`) and never uploads it to
VRAM (~11.5 GB in `IQ4_NL` on `Qwen4-35B-A3B`, ~28.8 GB on `Qwen3.8-Flash-Next`,
and ~20 GB / ~51 GB in wider quants).

However, `moe_resident_load_held` (`crates/infr-llama/src/seam/moe_fit.rs`)
calls `weight_upload_units_of` (`crates/infr-llama/src/seam/stream_fit.rs`)
across all non-paged tensors (`!moe_bank_pages(...)`), which still charges the
PLE table as resident VRAM (the same upload-unit bug as
[`per-layer-table-on-small-cards`](per-layer-table-on-small-cards.md)) and
refuses models whose experts would fit via paging.

What it takes:

- Exclude `per_layer_token_embd.weight` from resident VRAM upload-unit
  accounting when `cfg.qwen4_ple.is_some()` (and in general when host-gathered).
- Verify synthetic `qwen4exp` paged experts under a small `INFR_CACHE` against
  resident execution.
- Verify real `Qwen4-35B-A3B` (`UD-IQ1_S`, `UD-IQ2_XXS` paged vs resident, and
  `UD-Q4_K_M` paged on a 16 GB card, including contexts past 2051 tokens, QSA
  tie behavior, and 128-wide `IQ4_NL` PLE row decoding;
  [`models/qwen4exp.md`](../models/qwen4exp.md)).
