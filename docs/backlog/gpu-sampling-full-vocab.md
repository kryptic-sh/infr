# Requests with penalties or `min_p` leave the GPU sampling path

2026-11-08.

`gpu_sample` (`seam/runner/setup.rs`) now covers bounded `top_k`
(`2..=SAMPLE_KMAX`) and full-vocabulary `top_k = 0` with `top_p < 1.0` (falling
back to the host only when the nucleus overflows `SAMPLE_KMAX`), and host
sampling no longer allocates per token in `Penalties::apply` or full-vocab
`truncated_softmax`. Requests with repetition/presence/frequency penalties,
`logit_bias`, or `min_p` still fall back to host sampling and never chain.

- **Penalties and `min_p` on the device,** over a device-side token history
  buffer wired into decode chaining (Plan 49 S3b).

To measure: penalized and `min_p` decode on a 0.6B and an 8B model once S3b
lands.
