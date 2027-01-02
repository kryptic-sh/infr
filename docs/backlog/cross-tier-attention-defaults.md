# The XTX `attn_mrows` A/B and the `row_own`/`sg_rows` promotion

2026-12-05.

**Kind:** cross-machine tuning handoff under the `AGENTS.md` rule ("Promote
cross-tier tuning wins to defaults"). Open, on the RX 7900 XTX:

- `attn_mrows.min_kv` / `attn_flash.min_kv_deep`: the A/B that would let a
  default replace the per-device rows (Intel Xe1, Raphael iGPU AMD Windows and
  the MX550 each set their own in `crates/infr-vulkan/src/tuning/table.toml`).
  Not measured. The XTX `attn_mrows.min_rows` A/B is done and keeps 12, so no
  default replaces the per-device rows for `min_rows`
  (`docs/perf/devices/rx7900xtx-radv.md` at `f65ba697`).
- Coopmat-only (`f16cm`, N/A on Intel Xe1 & MX550): `attn_flash.row_own` and
  `attn_flash.sg_rows` are proven bit-identical wins on the devices with rows in
  `table.toml`: `row_own` on RDNA3 RADV and RDNA3 AMD Windows
  (`radv-rdna3-flash-row-own`, `amd-proprietary-rdna3-flash-row-own`), `sg_rows`
  on those two (`radv-rdna3-flash-sg-rows`,
  `amd-proprietary-rdna3-flash-sg-rows`) and on RDNA4 RADV
  (`radv-rdna4-flash-sg-rows`). Promote them to defaults once the coopmat
  devices without a row are measured: RDNA4 RADV for `row_own`, RDNA4 AMD
  Windows for both, and non-AMD coopmat. `attn_flash.gqa_fold` is tracked in
  [`gqa-fold-rdna4`](gqa-fold-rdna4.md) and item 1 of
  [`gqa-fold-rdna4`](gqa-fold-rdna4.md).

A default for cards without cooperative matrices is planned in
[scalar-flash-attention](../plan/scalar-flash-attention.md).
