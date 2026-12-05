# Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU) — AMD Windows driver

Every sweep number below is from this device under the AMD Windows proprietary
driver 2.0.353 (`AMD_PROPRIETARY`, `driver_version=0x800161`,
`INFR_DEV=Vulkan1`, Ryzen 9 9950X3D host, 64 GB DDR5-6000 MT/s unified memory, 2
CUs, 32 KB compute shared memory, `f16cm:n`, `i8dot:y`, `tune:3854f17c`),
against native `llama-bench.exe` built from `ref/llama.cpp` (`5676dfbe0`,
`-DGGML_VULKAN=ON`, release). The `diff` column is `(infr / llama.cpp - 1)` in
percent (+N% = infr faster, -N% = slower), computed from `infr compare`'s
unrounded throughput ratio; the raw `t/s` sit beside every diff because a
comparison alone does not survive a move of the oracle, the driver or the tree
(AGENTS.md, "Performance claims"). How to reproduce a sweep, and the methodology
a comparison has to respect, is [`../results.md`](../results.md); the
prefill-at-depth analysis is
[`../vulkan-long-context.md`](../vulkan-long-context.md), and the decode
analysis is [`../vulkan-decode.md`](../vulkan-decode.md).

**2026-12-05 sweep** (`infr` release at `e22018c0` for `Qwen3-1.7B` `Q4_K_M` and
`Q8_0`, after `amd-proprietary-rdna2-integrated-mrow-int8-small` and
`amd-proprietary-rdna2-integrated-attn-depth-short` landed in `dcf4d07a`;
`Qwen3-0.6B`, `Qwen3-8B`, and `Qwen3-30B-A3B` remain from `4c3febe3`; `--config`
empty file, f16 KV, `ubatch 128`, submit split/128 default for 2-CU integrated
parts). **Shallow rows** (`pp512`, `tg128`, `tg64@d4096`, `pp4@d4096`) are
`infr compare --sweep --dev Vulkan1` (`r=3`). **Depth rows** are
`infr compare --dev Vulkan1 --ctx 8192 --turn 2048,256 --reps 1` on `Qwen3-0.6B`
and `Qwen3-1.7B`, plus `load@16k` and `tg256@16k` on `Qwen3-0.6B` (matching
`xe1-anv.md`'s practical iGPU matrix; a full 16k/32k matrix across larger models
takes many hours on a 2-CU part).

| Model               | Quant  | Shape              | infr | llama.cpp |  diff |
| ------------------- | ------ | ------------------ | ---: | --------: | ----: |
| Qwen3-0.6B          | Q4_K_M | pp512              |  524 |       449 |  +17% |
| Qwen3-0.6B          | Q4_K_M | tg128              |   61 |        58 |   +4% |
| Qwen3-0.6B          | Q4_K_M | tg64@d4096         |   34 |        35 |   -4% |
| Qwen3-0.6B          | Q4_K_M | pp4@d4096          |   21 |        58 |  -64% |
| Qwen3-0.6B          | Q4_K_M | pp2@d0             |   36 |        81 |  -55% |
| Qwen3-0.6B          | Q4_K_M | pp4@d0             |   38 |       125 |  -70% |
| Qwen3-0.6B          | Q4_K_M | pp8@d0             |   38 |       148 |  -74% |
| Qwen3-0.6B          | Q4_K_M | pp16@d0            |  161 |       217 |  -26% |
| Qwen3-0.6B          | Q4_K_M | load@8k            |  117 |       134 |  -12% |
| Qwen3-0.6B          | Q4_K_M | load@16k           |   64 |        78 |  -19% |
| Qwen3-0.6B          | Q4_K_M | tg256@8k           |   24 |        25 |   -4% |
| Qwen3-0.6B          | Q4_K_M | tg256@16k          |   16 |        15 |   +4% |
| Qwen3-0.6B          | Q4_K_M | pp2@8k             |   14 |        31 |  -54% |
| Qwen3-0.6B          | Q4_K_M | pp4@8k             |   15 |        37 |  -60% |
| Qwen3-0.6B          | Q4_K_M | pp8@8k             |   12 |        39 |  -69% |
| Qwen3-0.6B          | Q4_K_M | pp16@8k            |   29 |        33 |  -13% |
| Qwen3-0.6B          | Q4_K_M | turn pg2048,256@8k |   48 |        57 |  -15% |
| Qwen3-1.7B          | Q4_K_M | pp512              |  212 |       187 |  +13% |
| Qwen3-1.7B          | Q4_K_M | tg128              |   32 |        25 |  +27% |
| Qwen3-1.7B          | Q4_K_M | tg64@d4096         |   23 |        20 |  +15% |
| Qwen3-1.7B          | Q4_K_M | pp4@d4096          |   47 |        34 |  +38% |
| Qwen3-1.7B          | Q4_K_M | pp2@d0             |   73 |        38 |  +93% |
| Qwen3-1.7B          | Q4_K_M | pp4@d0             |  103 |        51 | +103% |
| Qwen3-1.7B          | Q4_K_M | pp8@d0             |   43 |        52 |  -17% |
| Qwen3-1.7B          | Q4_K_M | pp16@d0            |   70 |        81 |  -13% |
| Qwen3-1.7B          | Q4_K_M | load@8k            |   88 |        94 |   -7% |
| Qwen3-1.7B          | Q4_K_M | tg256@8k           |   18 |        15 |  +18% |
| Qwen3-1.7B          | Q4_K_M | pp2@8k             |   18 |        20 |  -11% |
| Qwen3-1.7B          | Q4_K_M | pp4@8k             |   29 |        24 |  +21% |
| Qwen3-1.7B          | Q4_K_M | pp8@8k             |   18 |        25 |  -27% |
| Qwen3-1.7B          | Q4_K_M | pp16@8k            |   34 |        38 |  -12% |
| Qwen3-1.7B          | Q4_K_M | turn pg2048,256@8k |   40 |        42 |   -6% |
| Qwen3-1.7B          | Q8_0   | pp512              |  196 |       191 |   +2% |
| Qwen3-1.7B          | Q8_0   | tg128              |   20 |        20 |   -1% |
| Qwen3-1.7B          | Q8_0   | tg64@d4096         |   15 |        15 |   +5% |
| Qwen3-1.7B          | Q8_0   | pp4@d4096          |   38 |        30 |  +26% |
| Qwen3-8B            | Q6_K   | pp512              |   45 |        30 |  +50% |
| Qwen3-8B            | Q6_K   | tg128              |    3 |         3 |   -2% |
| Qwen3-8B            | Q6_K   | tg64@d4096         |    3 |         2 |  +20% |
| Qwen3-8B            | Q6_K   | pp4@d4096          |    6 |         4 |  +35% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp512              |   39 |        51 |  -25% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg128              |    3 |         4 |  -29% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg64@d4096         |    3 |         3 |  -23% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d4096          |    4 |         6 |  -41% |

## What the table says

- **Dense prefill (`pp512`) and decode (`tg128`, `tg256@8k`/`@16k`) are ahead or
  level**: `pp512` +2% to +50% across `0.6B`/`1.7B` (`Q4_K_M` and `Q8_0`)/`8B`,
  `tg128` +4% to +27% on `0.6B`/`1.7B` `Q4_K_M` (-1% on `1.7B` `Q8_0`, -2% on
  `8B`), `tg256@8k` +18% on `1.7B` (-4% on `0.6B`), and `tg256@16k` +4% on
  `0.6B` (15.5 vs 14.9 t/s).
- **Short-turn ingest on `Qwen3-1.7B` turned around after `dcf4d07a`**: `pp2@d0`
  jumped from 12 to 73 t/s (+93%), `pp4@d0` from 36 to 103 t/s (+103%),
  `pp4@d4096` from 20 to 47 t/s (+38%), `pp4@8k` from 14 to 29 t/s (+21%), and
  `Q8_0` `pp4@d4096` is +26% (38 vs 30 t/s), with `tg256@8k` at +18%.
- **Remaining gaps**: `Qwen3-1.7B` `pp8`/`pp16` still trail by -27% to -12%
  (cold and at 8k), while `Qwen3-0.6B` (not yet re-swept on `e22018c0`) and
  `Qwen3-30B-A3B` MoE shallow (-41% to -23% on 2 CUs) remain to be re-swept or
  tuned.

## Earlier point measurements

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
