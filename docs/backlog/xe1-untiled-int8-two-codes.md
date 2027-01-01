# Integrated Xe1 runs Qwen3.5's untiled int8 `Linear`s on a build nobody has measured there

2027-01-01.

**Kind:** measurement (an integrated Intel Xe1 under Mesa ANV).

Integrated Xe1 under Mesa ANV has both `mmv_mrow.untiled_int8` and `gemm.mmq_lo`
on, so Qwen3.5's `ssm_alpha` and `ssm_beta` (Q8_0, 16 outputs) now take
`native_mmv_mrow_q8_0_m16_rt_lo`: one dispatch over all rows, on two activation
codes. The accuracy and speed recorded for that card
(`docs/kernel-tuning/gemv.md` under `mmv_mrow.untiled_int8`,
`docs/perf/devices/xe1-anv.md`) are from the earlier build: 16 rows to a
dispatch, one code. Only two discrete cards, the Arc A750 and A770, have run the
new one.

- **Accuracy:** `gpu_seam_tolerance_qwen35`, and `gpu_deep_tolerance_qwen35`
  with `INFR_TOL_DEPTH=8192`, at default tuning.
- **Speed:** Qwen3.5-0.8B `Q4_K_M` at `pp33`, `pp512` and `pp2048` at depth 0,
  and `pp512` at 16,384 and 32,768, with `INFR_TUNE=mmv_mrow.untiled_int8=false`
  against default tuning, and against a build from before the change.
- **Card tests:** `an_untiled_linear_runs_two_codes_where_its_format_does`,
  `untiled_linears_on_one_activation_share_its_codes` and
  `row_tiles_gemv_split_grid_matches_unsplit`.
