# RX 9060 XT (RDNA4, 16 GB) — AMD Windows driver

Performance figures recorded on this device. No full sweep has been run here
yet, so this file carries the individual measurements that exist: kernel and
tuning A/Bs, depth-shaped runs, and the rows copied out of the backlog where the
figure was first recorded. Each entry names its metric, the model or shape, the
driver version and the date, and keeps the raw number beside any ratio
(AGENTS.md, "Performance claims").

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Measurements

### Flash prefill per-op profile

AMD proprietary driver 26.11.2 (driverVersion 2.0.416), `main` at `d82a7611`,
Qwen3-1.7B Q4_K_M, pp512 at d8192. Source: `perf/rdna4-amdwin/README.md`, its
d8192 per-op profile.

| Metric                         | Value                                      |
| ------------------------------ | ------------------------------------------ |
| pp512 @ d8192                  | 4502.3 t/s                                 |
| device total                   | 108.8 ms                                   |
| flash                          | `attn_flash_warp_bm32` 2.1 ms × 28 (55.1%) |
| `native_gemm_warp_q4k_n128_ag` | 280.9 µs × 98                              |

The same kernel source under RADV takes about 40% longer per dispatch. See
`perf/devices/rx9060xt-radv.md` for the RADV column.
