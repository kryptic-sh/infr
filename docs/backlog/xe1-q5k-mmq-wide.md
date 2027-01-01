# Q5_K's new `native_gemm_mmq_wide` tiles have no Arc A770 timing cell

2027-01-02.

**Tag:** vulkan · perf · Intel

The code side of issue #246 is in: `native_gemm_mmq_wide` (`gemm.mmq_wide`) has
a `Q5_K` arm, built as `native_gemm_mmq_wide_q5k_128x64`, `..._128x64_lo`,
`..._128x64_lo_joint`, `..._128x128` and `..._128x128_lo`, selected beside
`Q4_K`/`Q6_K` with `in_f % 64 == 0` and `w_off % 256 == 0`, and documented in
`docs/kernel-tuning/gemm.md` (`gemm.mmq_wide`, `gemm.mmq_lo_joint`). A `Q5_K`
dense `Linear` no longer keeps the 64x64 `native_gemm_mmq_q5k` tile where
`gemm.mmq_wide` is on.

What is left is the measurement on the card the report came from (no A770 or
A750 on the dev host): `pp2048` on `Qwen3.5-0.8B-Q4_K_M` with the wide `Q5_K`
tiles on and off, the prefill time of `native_gemm_mmq_wide_q5k_*` against the
`156.5 ms` (`18.1%` of the forward) that `native_gemm_mmq_q5k` + `_res` took on
`main` `8990958` with `gemm.mmq_wide` on, no `Q5_K` arm and
`--set kernels.vulkan.tuning.disable=intel-xe1-discrete-gemm-mmq-lo`, and the
`gemm.mmq_wide_min_m` sweep at `pp96`–`pp320` now that `Q5_K` takes the wide
tile there. The shipped discrete Xe1 rows set `gemm.mmq_lo=true`, so the rerun
measures the `_lo` kernels; to compare against the `156.5 ms` baseline the
reporter either disables that row
(`--set kernels.vulkan.tuning.disable=intel-xe1-discrete-gemm-mmq-lo`) or
measures both. The `128x128` width is already known negative on discrete Xe1
(`gemm.mmq_wide` stays `128x64` there).

Evidence: issue #246 table 1 (`@netkid4ever`, Arc A770 16 GB, Mesa 26.2.4 ANV,
`ubatch 1024`, `kv f16`, `-r 3`); `Q5_K` parity against `native_gemm_mmq_q5k` in
`mmq_wide_matches_mmq_and_decomposition_across_all_builds`, and the adapter
routing in `mmq_lo_joint_picks_the_joint_builds_through_the_adapter`.
