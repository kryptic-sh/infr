# Qwen3.6-35B prefill trails llama.cpp on the RX 7900 XTX

2026-12-26.

**Tag:** vulkan · perf · **Blocked on:** nothing

`Qwen3.6-35B-A3B` `UD-Q4_K_M` under RADV, Run 14 of
[`rx7900xtx-radv.md`](../perf/devices/rx7900xtx-radv.md) (infr `25f3a9b5`,
llama.cpp `7b923e60af`, t/s):

| Shape           |  infr | llama.cpp | infr/llama |
| --------------- | ----: | --------: | ---------: |
| pp2@d0          |   142 |       224 |      0.633 |
| pp4@d0          |   228 |       387 |      0.589 |
| pp8@d0          |   340 |       560 |      0.607 |
| pp16@d0         |   392 |       505 |      0.775 |
| pp8k@d0         | 2,950 |     3,636 |      0.811 |
| pp16k@d0        | 1,913 |     3,251 |      0.588 |
| pp32k@d0        | 1,117 |     2,700 |      0.414 |
| pp512@d16k      | 1,808 |     2,377 |      0.761 |
| pp4k@d16k       | 1,797 |     2,527 |      0.711 |
| pg2048,256@d16k |   804 |       960 |      0.838 |
| pp512@d32k      |   564 |     1,756 |      0.321 |
| pp4k@d32k       | 1,027 |     1,891 |      0.543 |
| pg2048,256@d32k |   407 |       822 |      0.495 |

Short turns at 32k and `tg256@d32k` lag too (the page's lagging table), while
`pp512@d0` is ahead (1.054).

**Not diagnosed.** No profile of these cells has been taken: neither which
kernels, copies or expert paging the time goes to, nor whether the experts and
KV stayed in VRAM. The run's 1-minute load at cell start reached 22.94, and
which cells that hit is not recorded, so re-measure before trusting a single
figure. Start with `INFR_PROF_OPS=1` and `INFR_PROF_VRAM=1` at `pp512@d32k` and
`pp32k@d0`.
