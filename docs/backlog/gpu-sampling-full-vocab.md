# Requests with penalties leave the GPU sampling path

2026-11-08.

`gpu_sample` (`seam/runner/setup.rs`) now covers bounded `top_k`
(`2..=SAMPLE_KMAX`), full-vocabulary `top_k = 0` with `top_p < 1.0` or
`min_p > 0.0` (falling back to the host only when the kept support overflows
`SAMPLE_KMAX`), and `min_p`, and host sampling no longer allocates per token in
`Penalties::apply` or full-vocab `truncated_softmax`. Requests with
repetition/presence/frequency penalties or `logit_bias` still fall back to host
sampling and never chain.

- **Penalties on the device,** over a device-side token history buffer wired
  into decode chaining (Plan 49 S3b-2).

To measure: penalized decode on a 0.6B and an 8B model once S3b-2 lands.
