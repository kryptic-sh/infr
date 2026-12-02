# Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU) — AMD Windows driver

Performance figures recorded on this device. No full sweep has been run here
yet, so this file carries the individual measurements that exist: kernel and
tuning A/Bs, depth-shaped runs, and the rows copied out of the backlog where the
figure was first recorded. Each entry names its metric, the model or shape, the
driver version and the date, and keeps the raw number beside any ratio
(AGENTS.md, "Performance claims").

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Measurements

### Tuning A/Bs, Qwen3-1.7B Q4_K_M

AMD Windows driver, entry dated 2026-11-22 (driver version not stated in the
source); 6 interleaved rounds, one process per sample, two copies of one binary
rotated between the arms, context 8192. Each cell is the mean with the lowest
and highest sample; the load column is the machine's total CPU over 3 s before
and after the row.

| Parameter                     | Metric              | First value                         | Second value                       | Change | Load before / after |
| ----------------------------- | ------------------- | ----------------------------------- | ---------------------------------- | ------ | ------------------- |
| `attn_split.decode_min_chunk` | tg128 at depth 16   | 64: 27.07 (26.92 to 27.31)          | 16: 26.93 (26.80 to 27.02)         | -0.5%  | 1.2% / 1.7%         |
| `attn_split.decode_min_chunk` | tg128 at depth 64   | 64: 26.84 (26.76 to 26.92)          | 16: 26.72 (26.49 to 26.94)         | -0.4%  | 2.0% / 0.9%         |
| `attn_split.decode_min_chunk` | tg128 at depth 256  | 64: 26.30 (26.26 to 26.34)          | 16: 25.87 (25.76 to 25.94)         | -1.6%  | 1.2% / 1.4%         |
| `attn_split.decode_min_chunk` | tg128 at depth 1024 | 64: 24.44 (24.36 to 24.58)          | 16: 23.95 (23.92 to 23.97)         | -2.0%  | 0.6% / 2.7%         |
| `attn_split.decode_min_chunk` | tg128 at depth 4096 | 64: 19.08 (18.98 to 19.18)          | 16: 19.13 (19.05 to 19.19)         | +0.3%  | 1.6% / 2.0%         |
| `gemv.kq_fma`                 | tg128               | off: 27.15 (27.06 to 27.36)         | on: 22.75 (22.64 to 22.80)         | -16.2% | 2.6% / 3.9%         |
| `queue.family`                | tg128               | graphics: 27.12 (26.98 to 27.22)    | compute: 27.12 (27.07 to 27.15)    | +0.0%  | 3.6% / 1.3%         |
| `queue.family`                | pp512               | graphics: 230.94 (230.67 to 231.16) | compute: 230.84 (230.58 to 231.25) | -0.0%  | 0.6% / 1.8%         |

### dp4a K-quant tile without coopmat

AMD Windows driver 2.0.353; date not stated in the source. The Ryzen iGPU wants
the tile on: −13.6% and −5.5% off with two codes (models not named in the
source).

### Int8 decode GEMV for the small k/v projections

Entry dated 2026-11-14 (profiled 2026-11-15); AMD Windows driver, version not
stated in the source. LFM3-1.7B, with `mmv_mw_choice`'s 2M-element floor dropped
when `Capabilities::integrated`:

- 2048x512 k/v: 64.4 / 80.0 us (Q4_K / Q6_K, dequant GEMV) to 19.7 us on
  average.
- tg128: 26.7 → 27.5 t/s.

### Qwen3-0.6B decode at the first submit cap

Entry dated 2026-09-23; driver not stated in the source. Qwen3-0.6B decodes at
52.5 tok/s with the integrated default (`initial_submit_dispatch_cap`, 128
dispatches per submit) and 55.0 with `INFR_SUBMIT_DISPATCHES=256` or `0`;
prefill is unchanged.

### gemma-3-1b tg128 across three RoPE builds

AMD Windows driver 2.0.353, 2026-11-28; builds `72e8d84f`, `0642de45`,
`100302da`, `infr bench -r 3`, six rounds: 20.40 / 20.40 / 20.44 t/s.

### Bonsai-1.7B Q2_0_g64 against llama-bench

2026-12-02; driver not stated in the source. llama.cpp `5676dfbe0`,
`llama-bench -ngl 99 -fa auto`.

| Phase | infr | llama-bench |
| ----- | ---- | ----------- |
| pp512 | 169  | 186         |
| tg64  | 9.0  | 40.0        |

### Small-model iGPU baseline

Measured headlessly on `Vulkan1`, this iGPU with AMD's proprietary Windows
driver, 2026-10-08, using the cached `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` model. The
infr baseline was `af2355a`, built with Rust 1.98.1; the comparison used
llama.cpp's `b11491` Windows Vulkan release. Both tools used `-r 3`, depth zero
and f16 KV. infr used `--ctx 2048` and its default `ubatch=128`,
`submit_cap=128`; llama-bench used `-ub 128 -fa on`. Prefill used `-p 128 -n 0`;
decode used `-p 0 -n 64`.

| Workload | Tool        | Leg | Individual repetitions (tok/s) |
| -------- | ----------- | --- | ------------------------------ |
| Prefill  | infr        | 1   | 356.57, 356.41, 356.23         |
| Prefill  | llama-bench | 1   | 434.433, 433.707, 435.839      |
| Prefill  | infr        | 2   | 355.83, 355.44, 355.47         |
| Prefill  | llama-bench | 2   | 434.356, 434.082, 433.67       |
| Decode   | infr        | 1   | 53.86, 53.80, 53.91            |
| Decode   | llama-bench | 1   | 56.057, 55.7353, 56.135        |
| Decode   | infr        | 2   | 53.82, 53.77, 53.78            |
| Decode   | llama-bench | 2   | 55.7126, 56.6712, 56.5547      |
