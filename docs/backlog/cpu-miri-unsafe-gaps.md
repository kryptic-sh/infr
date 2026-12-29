# `infr-cpu` unsafe code the Miri job does not check

2026-12-24.

The job in `cron.yml` selects `infr-cpu`'s `pool::` and `workers_write_disjoint`
tests (covering `SpinPool` and the portable `SendPtr` disjoint `&mut` slices in
`exec/attention.rs`, `exec/moe/gate_up.rs` and `exec/moe/down.rs`). Not covered:

- SIMD kernels (`kernels/`, the `load128`/`load256`/`load512` loads in
  `kernels.rs`, the hadds in `quant.rs`, the FMA arm of `dequant_row.rs`, NEON)
  and the packed GEMMs (`repack.rs`, `moe/gemm.rs`, `q4k_pack` in `lib.rs`, the
  packed arm of `exec/linear.rs`): behind CPU feature checks and intrinsics. A
  scalar tier skips this code, not checks it.
