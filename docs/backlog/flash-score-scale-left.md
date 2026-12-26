# What the score-scale input to the flash kernels left

2026-12-07.

The flash prefill kernels take the score scale as a push constant (`0.0` = their
own `1/√hd`), so a YaRN file's `gain/√hd` takes the flash route. Left:

- **`attn_flash_cm2` has not run on any device.** It reads the scale like the
  other builds, but no device here passes the coopmat2 gate
  ([`nvidia-coopmat2-unrun`](nvidia-coopmat2-unrun.md)), so
  `attention_prefill_flash_coopmat2_matches_cpu` skips, and
  `attention_prefill_flash_takes_any_score_scale` has no coopmat2 route.
- **`attn_flash_reg` keeps its fixed `1/√hd`.** `attention_prefill_flash_reg`
  has no production caller (tests only); it needs a scale input before anything
  routes a non-default scale to it.
- **Not measured:** the Raphael iGPU (no f16 coopmat, so it never takes flash)
  and GPUs other than the RX 7900 XTX and RX 9060 XT. A YaRN prefill past depth
  32768 was not run.
