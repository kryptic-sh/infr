# 16-row turns trail llama.cpp on some MX550 models

2026-12-29.

**Kind:** Vulkan performance, measured; fix not written. `pp16@d4k` on the
[device page](../perf/devices/mx550.md) trails on Bonsai-1.7B (0.689),
Ternary-Bonsai-1.7B (0.741), Qwen3-0.6B (0.71), ERNIE (0.503, behind at `pp8`
and `pp512` too) and Qwen3.5-0.8B (0.997); LFM3 and Bonsai-2 lead. 9 to 15 rows
are unmeasured.

A/B at 16 rows, t/s (`544593e7f`, `-r 40` at d0 and 12 at d4096, ABCD DCBA,
first quarter of each run's reps dropped):

| Model (d0 / d4096) | default   | GEMM      | one 16-row | two 8-row |
| ------------------ | --------- | --------- | ---------- | --------- |
| Qwen3-0.6B         | 632 / 263 | 584 / 250 | 632 / 262  | 799 / 280 |
| LFM3-1.7B          | 230 / 205 | 168 / 154 | 293 / 254  | 306 / 261 |
| Bonsai-1.7B        | 326 / 187 | 284 / 173 | 341 / 191  | 368 / 202 |
| Ternary 1.7B       | 311 / 182 | 264 / 166 | 336 / 189  | 351 / 197 |
| ERNIE F16          | 529 / 312 | 530 / 313 | 529 / 312  | 494 / 297 |

`infr bench <gguf> --dev Vulkan1 -p 16 -n 0 -d <0 or 4096> -r <n> --json`, plus
`--set kernels.vulkan.tune.mmv_mrow.max_m=8` (GEMM),
`…mmv_mrow.m16_wide_out_f_max=65536` (one 16-row) or `--ubatch 8` (two 8-row).

Device ms per 16 tokens at d4096 (per-op profile): Qwen3-0.6B 61.0, attention
34.1, Linears 25.3 against 18.5 with two dispatches of 8; LFM3 76.7, Linears
67.1 against 47.5, nearly all from its 2048x15360 weights. gemma-3-1b-it
(default / one 16-row / two 8-row; only 1152x13824 takes the GEMM by default,
the rest one 16-row dispatch): 1152x13824 17.04 / 22.18 / 15.45, 1024x1152 2.08
/ 2.09 / 1.57, 1152x1024 1.99 / 1.99 / 1.48, 1152x256 1.35 / 1.36 / 1.15,
6912x1152 5.92 / 5.96 / 6.58.

The GEMM on wide outputs is picked by the row `nvidia-mx550-mrow-wide-out-f`
(LFM3 at d0: 230 against 293 t/s); [`bonsai-gpu-speed`](bonsai-gpu-speed.md)
lists that ceiling as open.

**Next:** Linears first (two dispatches where the input is narrow, behind a
tuning parameter, no change by default), then attention at 9 to 16 rows.
