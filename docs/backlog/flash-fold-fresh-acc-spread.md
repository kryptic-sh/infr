# RDNA3's float flash prefill at 32k: the `fresh_acc` + fold spread is not run

2026-12-26.

**Tag:** vulkan · accuracy · tolerance · **Blocked on:** nothing

`attn_flash.gqa_fold` is on for discrete RDNA3 (`radv-rdna3-flash-gqa-fold`).
Its rule (c) tolerance spread on the RX 7900 XTX under RADV, with
`attn_flash.fresh_acc` off, passed at d16384 and **failed at d32768**:
`gpu-float` prefill `kl_max` 2.3568e-4 with the fold at ub 8 against the row's
2.0e-4, where the default arm was over it too, at 2.2245e-4. Those figures are
only in the old backlog (`docs/backlog.md` at `42209f9eb`).

**Owed:** the spread with A = `fresh_acc` and B = `fresh_acc` + fold (plus the
few-rows set), at 16k and 32k, ub 2 to 7, 8, 16 and the default.

**Unknown:**

- Whether that spread was ever run: no doc or tuning row records one, and no row
  sets `attn_flash.fresh_acc`.
- Whether the d32768 miss holds on current `main`; the figures name neither the
  model nor the tree.
- Later RDNA3 evidence does not settle it. The `radv-rdna3-flash-few-rows` row
  (`tuning/table.toml`, 2026-12-20) records float prefill at ub 5, d32768,
  `kl_max` 1.9446e-4 to 8.7057e-5 with that row, inside 2.0e-4, but that is one
  chunk height and no `fresh_acc`. Its 2026-12-25 re-measurement at 32k was the
  `gpu` (Int8) configuration, and the `fresh_acc` runs in
  `docs/testing/gpu-tolerance.md` are on the RX 9060 XT.
