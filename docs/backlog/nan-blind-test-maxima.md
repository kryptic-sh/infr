# Some tests pass when the output is NaN

2026-11-11.

`f32::max` drops a NaN operand and `NaN > bound` is false, so a comparison
folded that way scores a NaN output as exact. `infr-testkit` has `nan_max` and
`nan_max64` for this. Sites found by reading on 2026-12-24:

- `crates/infr-llama/src/seam/exl3.rs`, `worst_of_rms`: `fold(0.0, f64::max)`
  then `off < bound`. An all-NaN GPU output scores 0.
- `crates/infr-gguf/src/exl3/exl3_tests.rs`, `against_bound`: `err > b` is false
  for NaN, so `over` stays 0.
- `crates/infr-vulkan/tests/kq_fma_gemv.rs`, the verify-shape test that asserts
  `rel < 1e-5`.
- `crates/infr-llama/tests/cpu_emulation.rs`, `worst` in
  `production_int8_linears_are_within_the_per_op_figure_of_the_exact_dot`, and
  `max_dev`.
- `crates/infr-llama/src/seam/dsv4_emit/dsv4_emit_tests.rs`, `max_diff` (used by
  `assert_same_rings`).

Two more use the same fold and were not traced: `max_dev` in
`tests/gpu_emulated_reference.rs` and `devs` in `tests/int8_min_sum_parity.rs`.

Fix each, and show each red on a NaN.
