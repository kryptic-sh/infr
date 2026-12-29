# qwen4exp: paged experts without the PLE table in VRAM

2026-12-30.

`qwen4exp` gathers `per_layer_token_embd.weight` lazily on the host
(`qwen4_ple_rows` in `crates/infr-llama/src/seam.rs`) and never uploads it to
VRAM (~11.5 GB in `IQ4_NL` on `Qwen4-35B-A3B`, ~28.8 GB on `Qwen3.8-Flash-Next`,
and ~20 GB / ~51 GB in wider quants).

`weight_upload_units_of` and `moe_resident_load_held` now exclude host-gathered
`per_layer_token_embd.weight`, and synthetic `qwen4exp` paged-vs-resident tests
cover both CPU host paging and Vulkan expert paging.

What remains:

- Verify real `Qwen4-35B-A3B` (`UD-IQ1_S`, `UD-IQ2_XXS` paged vs resident, and
  `UD-Q4_K_M` paged on a 16 GB card, including contexts past 2051 tokens, QSA
  tie behavior, and 128-wide `IQ4_NL` PLE row decoding;
  [`models/qwen4exp.md`](../models/qwen4exp.md)).
