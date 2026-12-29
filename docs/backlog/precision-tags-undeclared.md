# Dispatches whose precision tag does not say what they compute

2026-12-09.

Found building [tolerance-by-data-type](../plan/tolerance-by-data-type.md) S5a's
kernel table (`precision_table/table.rs`) and confirmed by its reviewer against
the shaders and the recorder:

- `deltanet_prep` runs an f16 `coopMatMulAdd` (`knf`, `qnf` are `float16_t`
  shared-memory mirrors), but its dispatch declares it `neutral()`, so the
  precision report sees no f16 operand in a DeltaNet phase.
- `lightning_indexer` computes `Σ w·relu(q·k)` in f32, but its dispatch calls
  `neutral()`.
- `hyper_pre`, `hyper_post` and `hyper_mix` multiply (`Σ x[h]·w[h]`), but each
  dispatch calls `neutral()`.
- `native_gemm_ab_f16`, `native_gemm_warp_ab_f16` (f16 operands) and
  `native_gemm_ab_f32` are dispatched outside the recorder (`tuning/classes.rs`,
  `matmul.rs`), so no tag declares them at all.

Each is a report defect, not a wrong result: the precision report and the
emulated reference (`Emulation::from_report`) under-describe these phases.
`deltanet_prep` is the one that matters for the emulation, since it is an f16
operand the reference does not round. Fix: declare each at its dispatch with the
descriptor its row in `precision_table/table.rs` gives; S5b's tag-against-row
check will then hold them. DeltaNet is in the gate today: the Ternary-Bonsai-2
rows in `tolerance/table.rs` are `qwen35`-architecture models. Not checked:
whether the others run in any gate row.
