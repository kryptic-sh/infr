# On the Xe1 the four-output int8 GEMV is slower than the two-output one

2026-12-24.

**Tag:** vulkan · perf · intel · **Waits for:** the speed round

`mmv_mrow.o4_all_widths` is on by default on an integrated GPU, from
measurements on the Raphael iGPU. On the Xe1 (Mesa ANV 26.3.1) the four-output
layout is the slower one at every row count run. Q4_K, kernel level,
prequantized activations, 1024 outputs, median of 6 alternated samples under
`gatr perf`:

| Rows | 1536 wide, four / two outputs | 2048 wide, four / two outputs |
| ---- | ----------------------------- | ----------------------------- |
| 1    | 433 / 352 us                  | 498 / 378 us                  |
| 2    | 516 / 393 us                  | 601 / 471 us                  |
| 4    | 663 / 494 us                  | 785 / 521 us                  |
| 8    | 959 / 619 us                  | 999 / 669 us                  |

Single-row Q4_K decode takes `gemv.kq_warp` there, so a gain is expected only in
short turns of 2 to 8 rows. **To do:** the same for the other formats, a
model-level A/B (`o4_all_widths=false` with `o4_max_in_f=0`), then the tolerance
rows, since the layout changes the order of the sums
(`docs/plan/41-gpu-order-emulation.md`). Only then a device row.
