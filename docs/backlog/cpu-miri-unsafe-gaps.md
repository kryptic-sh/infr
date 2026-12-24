# `infr-cpu` unsafe code the Miri job does not check

2026-12-24.

The job in `cron.yml` selects `infr-cpu`'s `pool::` tests only. Not covered:

- SIMD kernels (`kernels/`, the `load128`/`load256`/`load512` loads in
  `kernels.rs`, the hadds in `quant.rs`, the FMA arm of `dequant_row.rs`, NEON)
  and the packed GEMMs (`repack.rs`, `moe/gemm.rs`, `q4k_pack` in `lib.rs`, the
  packed arm of `exec/linear.rs`): behind CPU feature checks and intrinsics. A
  scalar tier skips this code, not checks it.
- Disjoint `&mut` slices cut from a `SendPtr` in `exec/attention.rs`,
  `exec/moe/gate_up.rs` and `exec/moe/down.rs`: portable, outside the filter.
  Possibly cheap to add (untried). `run_attention` and `run_attention_kv` in
  `exec/attention_tests.rs` build rayon pools, so their tests have workers. No
  test in `exec/moe_tests.rs` does:
  `moe_group_routing_survives_a_nan_router_score` reaches the slices and needs
  `RAYON_NUM_THREADS` for a worker;
  `moe_prefill_is_bit_identical_under_every_blocking` does too but sweeps far
  more cases than Miri is likely to finish; the hash-routed cases of
  `gather_and_hash_routed_moe_reject_negative_nan_and_out_of_range_indices` are
  refused before the slices.
