# RX 7900 XTX (RDNA3, 24 GB) — AMD Windows driver

Performance figures recorded on this device. No full sweep has been run here
yet, so this file carries the individual measurements that exist: kernel and
tuning A/Bs, depth-shaped runs, and the rows copied out of the backlog where the
figure was first recorded. Each entry names its metric, the model or shape, the
driver version and the date, and keeps the raw number beside any ratio
(AGENTS.md, "Performance claims").

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Measurements

### ERNIE-4.5-21B-A3B MoE against llama.cpp

Entry dated 2026-11-14; driver not stated in the source.

- Q4_K_M tg128: 187 t/s, against llama.cpp's 213 t/s.
- `native_idm_q4k` per-op: 27.5 us, against llama.cpp's 24.5 / 22.3 us.
- `native_idm_q6k_sg2` per-op: 39.5 us, against llama.cpp's 30.3 us.
- Per-token device time: 5.0 ms (no replay), below the 5.35 ms wall time.

### Streamed at resident speed

Entry dated 2026-11-15; driver not stated in the source.

- ERNIE-4.5-0.3B F16 at `INFR_CACHE=1G`: pp512 22614 / 22707 t/s against 22763 /
  22134 resident; tg128 385.3 / 383.4 t/s against 449.8 / 449.6 resident.
- Qwen3-1.7B Q4_K_M at `INFR_CACHE=2G`: pp512 12122 / 12037 t/s against 11841 /
  11798 resident; decode 387 t/s (was 308; resident 479).
- Streamed decode holding every block: Qwen3 469.4 / 469.1 t/s against 479.0 /
  478.8 resident; ERNIE 444.3 / 444.2 t/s against 449.7 / 449.9 resident.

### dp4a K-quant tile without coopmat

AMD Windows driver 2.0.353, 2026-11-29; `infr bench -r 3` pp512, 4 rounds
flipped, load 0.1 to 9.7%, with `INFR_NO_COOPMAT=1`.

- Two codes: Qwen3-1.7B 5227.80 → 5813.48 t/s (+11.2%); gemma-3-1b 8003.77 →
  8645.35 t/s (+8.0%).
- One code: +2.7% and +3.3%.

### Tuning A/Bs, Qwen3-1.7B Q4_K_M

AMD Windows driver, entry dated 2026-11-22 (driver version not stated in the
source); 6 interleaved rounds, one process per sample, two copies of one binary
rotated between the arms, context 8192. Each cell is the mean with the lowest
and highest sample; the load column is the machine's total CPU over 3 s before
and after the row.

| Parameter                     | Metric              | First value                               | Second value                             | Change | Load before / after |
| ----------------------------- | ------------------- | ----------------------------------------- | ---------------------------------------- | ------ | ------------------- |
| `attn_split.decode_min_chunk` | tg128 at depth 16   | 64: 469.06 (465.46 to 471.96)             | 16: 488.36 (485.96 to 492.29)            | +4.1%  | 0.7% / 2.0%         |
| `attn_split.decode_min_chunk` | tg128 at depth 64   | 64: 464.17 (461.33 to 465.64)             | 16: 485.65 (479.86 to 489.07)            | +4.6%  | 1.7% / 1.1%         |
| `attn_split.decode_min_chunk` | tg128 at depth 256  | 64: 458.27 (456.26 to 459.51)             | 16: 474.52 (471.32 to 476.39)            | +3.5%  | 1.7% / 0.7%         |
| `attn_split.decode_min_chunk` | tg128 at depth 1024 | 64: 449.79 (447.41 to 451.51)             | 16: 449.33 (445.67 to 451.13)            | -0.1%  | 2.2% / 1.5%         |
| `attn_split.decode_min_chunk` | tg128 at depth 4096 | 64: 379.85 (379.24 to 380.52)             | 16: 379.20 (377.64 to 380.88)            | -0.2%  | 1.7% / 0.8%         |
| `gemv.kq_fma`                 | tg128               | off: 473.20 (467.43 to 475.37)            | on: 428.54 (425.17 to 434.90)            | -9.4%  | 1.9% / 1.8%         |
| `queue.family`                | tg128               | graphics: 474.86 (474.34 to 475.66)       | compute: 454.79 (454.20 to 455.17)       | -4.2%  | 1.7% / 2.2%         |
| `queue.family`                | pp512               | graphics: 11611.42 (11508.54 to 11743.71) | compute: 11482.28 (11426.91 to 11527.87) | -1.1%  | 1.5% / 2.4%         |

### Bonsai-1.7B Q2_0_g64 against llama-bench

2026-12-02; driver not stated in the source. llama.cpp `5676dfbe0`,
`llama-bench -ngl 99 -fa auto`.

| Phase | infr  | llama-bench |
| ----- | ----- | ----------- |
| pp512 | 6,269 | 10,599      |
| tg64  | 372   | 509         |

### gemma-3-1b tg128 across three RoPE builds

AMD Windows driver 2.0.353, 2026-11-28; builds `72e8d84f`, `0642de45`,
`100302da`, `infr bench -r 3`, six rounds: 420.96 / 404.29 / 418.93 t/s.

### Coopmat flash prefill at depth

Measured 2026-11-30 on the RX 7900 XTX under the AMD Windows driver (driver
version not stated in the source); Qwen3-1.7B Q4_K_M,
`infr bench -p 512 -n 0 -d D -r 2`, `INFR_PROF_OPS=1`, f16 and Q8_0 KV
alternated twice under `agent-lock perf`:

- `attn_flash_warp_bm32` is 80 to 82% of the device time at d8192 and 93 to 94%
  at d32768, about 17.3 to 18.2 ms a dispatch there.
- pp512 runs 2900.5 to 3030.7 t/s at d8192 and 933.7 to 964.8 t/s at d32768.
