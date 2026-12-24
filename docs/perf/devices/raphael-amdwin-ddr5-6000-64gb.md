# Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU) — AMD Windows driver

| Row                  | Value                                                                                                                                                                                                                                                                                    |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Raphael iGPU, RDNA2, 2 CUs                                                                                                                                                                                                                                                               |
| Device memory        | carve-out 2048 MiB (BIOS setting, as on the Linux page); device-local heap 31.56 GiB plus a 256 MiB device-local host-visible heap (`../vulkan-uma-memory.md`)                                                                                                                           |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB                                                                                                                                                                                             |
| Driver               | AMD Software 25.10.42 (Vulkan driverVersion 2.0.353, driver package 32.0.21042.62), installed 2026-10-22 (`AMD_PROPRIETARY`, `driver_version=0x800161`, `INFR_DEV=Vulkan1`). Figures recorded before that date as 2.0.353 may be from 25.10.36, which has the same Vulkan driver version |
| OS                   | Windows 11 (`../cpu.md` names it for this host); build not recorded                                                                                                                                                                                                                      |
| Owner                | the 9950X3D PC, Windows install                                                                                                                                                                                                                                                          |
| Last full sweep      | 2026-12-05 at `9c47268e` (1.7B Q4_K_M / Q8_0, Ternary-Bonsai) and `4c3febe3` (0.6B, 8B, 30B-A3B); llama.cpp `5676dfbe0`                                                                                                                                                                  |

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

## Summary table

**2026-12-05 sweep** (`infr` release at `9c47268e` for `Qwen3-1.7B` `Q4_K_M` and
`Q8_0` plus `Ternary-Bonsai-1.7B` `Q2_0_g64`, with
`mmv_mrow.{wide_out_f_max,m16_wide_out_f_max} = 65536` defaults and
`amd-proprietary-rdna2-integrated-mmq-wide` `128x64` active; `Qwen3-0.6B`,
`Qwen3-8B`, and `Qwen3-30B-A3B` remain from `4c3febe3`; `--config` empty file,
f16 KV, `ubatch 128`, submit split/128 default for 2-CU integrated parts).
**Shallow rows** (`pp512`, `tg128`, `tg64@d4096`, `pp4@d4096`) are
`infr compare --sweep --dev Vulkan1` (`r=3`). **Depth rows** are
`infr compare --dev Vulkan1 --ctx 8192 --turn 2048,256 --reps 1` on
`Qwen3-0.6B`, `Qwen3-1.7B`, and `Ternary-Bonsai-1.7B`, plus `load@16k` and
`tg256@16k` on `Qwen3-0.6B` (matching `xe1-anv.md`'s practical iGPU matrix; a
full 16k/32k matrix across larger models takes many hours on a 2-CU part).

| Model               | Quant    | Shape              | infr | llama.cpp |  diff |
| ------------------- | -------- | ------------------ | ---: | --------: | ----: |
| Qwen3-0.6B          | Q4_K_M   | pp512              |  524 |       449 |  +17% |
| Qwen3-0.6B          | Q4_K_M   | tg128              |   61 |        58 |   +4% |
| Qwen3-0.6B          | Q4_K_M   | tg64@d4096         |   34 |        35 |   -4% |
| Qwen3-0.6B          | Q4_K_M   | pp4@d4096          |   21 |        58 |  -64% |
| Qwen3-0.6B          | Q4_K_M   | pp2@d0             |   36 |        81 |  -55% |
| Qwen3-0.6B          | Q4_K_M   | pp4@d0             |   38 |       125 |  -70% |
| Qwen3-0.6B          | Q4_K_M   | pp8@d0             |   38 |       148 |  -74% |
| Qwen3-0.6B          | Q4_K_M   | pp16@d0            |  161 |       217 |  -26% |
| Qwen3-0.6B          | Q4_K_M   | load@8k            |  117 |       134 |  -12% |
| Qwen3-0.6B          | Q4_K_M   | load@16k           |   64 |        78 |  -19% |
| Qwen3-0.6B          | Q4_K_M   | tg256@8k           |   24 |        25 |   -4% |
| Qwen3-0.6B          | Q4_K_M   | tg256@16k          |   16 |        15 |   +4% |
| Qwen3-0.6B          | Q4_K_M   | pp2@8k             |   14 |        31 |  -54% |
| Qwen3-0.6B          | Q4_K_M   | pp4@8k             |   15 |        37 |  -60% |
| Qwen3-0.6B          | Q4_K_M   | pp8@8k             |   12 |        39 |  -69% |
| Qwen3-0.6B          | Q4_K_M   | pp16@8k            |   29 |        33 |  -13% |
| Qwen3-0.6B          | Q4_K_M   | turn pg2048,256@8k |   48 |        57 |  -15% |
| Qwen3-1.7B          | Q4_K_M   | pp512              |  211 |       187 |  +13% |
| Qwen3-1.7B          | Q4_K_M   | tg128              |   32 |        25 |  +27% |
| Qwen3-1.7B          | Q4_K_M   | tg64@d4096         |   23 |        20 |  +15% |
| Qwen3-1.7B          | Q4_K_M   | pp4@d4096          |   47 |        34 |  +37% |
| Qwen3-1.7B          | Q4_K_M   | pp2@d0             |   73 |        38 |  +93% |
| Qwen3-1.7B          | Q4_K_M   | pp4@d0             |  103 |        51 | +103% |
| Qwen3-1.7B          | Q4_K_M   | pp8@d0             |  127 |        52 | +146% |
| Qwen3-1.7B          | Q4_K_M   | pp16@d0            |  111 |        81 |  +38% |
| Qwen3-1.7B          | Q4_K_M   | load@8k            |   88 |        94 |   -7% |
| Qwen3-1.7B          | Q4_K_M   | tg256@8k           |   18 |        15 |  +21% |
| Qwen3-1.7B          | Q4_K_M   | pp2@8k             |   18 |        20 |  -12% |
| Qwen3-1.7B          | Q4_K_M   | pp4@8k             |   30 |        25 |  +22% |
| Qwen3-1.7B          | Q4_K_M   | pp8@8k             |   26 |        25 |   +4% |
| Qwen3-1.7B          | Q4_K_M   | pp16@8k            |   42 |        38 |  +12% |
| Qwen3-1.7B          | Q4_K_M   | turn pg2048,256@8k |   39 |        41 |   -4% |
| Qwen3-1.7B          | Q8_0     | pp512              |  220 |       191 |  +15% |
| Qwen3-1.7B          | Q8_0     | tg128              |   20 |        20 |   -2% |
| Qwen3-1.7B          | Q8_0     | tg64@d4096         |   15 |        13 |  +15% |
| Qwen3-1.7B          | Q8_0     | pp4@d4096          |   37 |        29 |  +27% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp512              |  226 |       186 |  +21% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg128              |   37 |        40 |   -6% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg64@d4096         |   25 |        27 |   -8% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d4096          |   48 |        45 |   +5% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp2@d0             |   73 |        59 |  +24% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d0             |  106 |        79 |  +34% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8@d0             |  134 |        91 |  +47% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16@d0            |  121 |        81 |  +49% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | load@8k            |   88 |        94 |   -6% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg256@8k           |   19 |        21 |   -8% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp2@8k             |   18 |        27 |  -33% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@8k             |   31 |        32 |   -2% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8@8k             |   27 |        34 |  -20% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16@8k            |   44 |        40 |  +10% |
| Ternary-Bonsai-1.7B | Q2_0_g64 | turn pg2048,256@8k |   41 |        47 |  -13% |
| Qwen3-8B            | Q6_K     | pp512              |   45 |        30 |  +50% |
| Qwen3-8B            | Q6_K     | tg128              |    3 |         3 |   -2% |
| Qwen3-8B            | Q6_K     | tg64@d4096         |    3 |         2 |  +20% |
| Qwen3-8B            | Q6_K     | pp4@d4096          |    6 |         4 |  +35% |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp512              |   39 |        51 |  -25% |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg128              |    3 |         4 |  -29% |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg64@d4096         |    3 |         3 |  -23% |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d4096          |    4 |         6 |  -41% |

## What the table says

- **`Qwen3-1.7B` `Q4_K_M` now wins 12 of 15 cells at `9c47268e`**: `pp8@d0`
  jumped to +146% (127 vs 52 t/s), `pp16@d0` to +38% (111 vs 81 t/s), `pp8@8k`
  to +4% (26 vs 25 t/s), `pp16@8k` to +12% (42 vs 38 t/s), `tg256@8k` to +21%
  (18 vs 15 t/s), and `pp4@8k` to +22% (30 vs 25 t/s), alongside `pp512` (+13%),
  `tg128` (+27%), `tg64@d4096` (+15%), `pp4@d4096` (+37%), `pp2@d0` (+93%), and
  `pp4@d0` (+103%). Only `load@8k` (-7%), `pp2@8k` (-12%), and
  `turn pg2048,256@8k` (-4%) trail slightly.
- **`Qwen3-1.7B` `Q8_0` `pp512` jumped to +15%**: 220 vs 191 t/s (up from +2% on
  `e22018c0`), with `tg64@d4096` at +15% (15 vs 13 t/s), `pp4@d4096` at +27% (37
  vs 29 t/s), and `tg128` level at -2% (20 vs 20 t/s).
- **`Ternary-Bonsai-1.7B` `Q2_0_g64` leads prefill and cold short turns**:
  `pp512` (+21%, 226 vs 186 t/s), all cold short turns (`pp2@d0` +24%, `pp4@d0`
  +34%, `pp8@d0` +47%, `pp16@d0` +49%), `pp4@d4096` (+5%), and `pp16@8k` (+10%,
  44 vs 40 t/s) beat `llama.cpp`, while decode (`tg128` -6%, `tg64@d4096` -8%,
  `tg256@8k` -8%), `load@8k` (-6%), `turn pg2048,256@8k` (-13%), and narrow 8k
  short turns (`pp2@8k` -33%, `pp4@8k` -2%, `pp8@8k` -20%) trail.
- **Older `4c3febe3` rows**: `Qwen3-0.6B` (not yet re-swept on `9c47268e`) and
  `Qwen3-30B-A3B` MoE shallow (-41% to -23% on 2 CUs) remain to be re-swept or
  tuned.

## Dated sweeps and A/Bs

None recorded on this page beyond the sweep above.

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

Each leg ran infr prefill/decode, then llama-bench prefill/decode, serially on
the same iGPU. These are baseline measurements, not an optimization result.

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

A separate `INFR_PROF_OPS=1` prefill run attributed 61.16% of device time to
`native_gemm_mmq_q4k_streamed`, 14.48% to `native_gemm_mmq_q6k_streamed`, and
17.67% to `attn_nc_fa_hd128`. The packed-Q4_K follow-up below targets the
largest measured cost;
[`windows-unverified`](../../backlog/windows-unverified.md) records remaining
coverage gaps.

After matching CI's Rust 1.99 toolchain, workspace formatting, Clippy, tests
with `INFR_DEV=Vulkan1 --test-threads 1`, the release CLI build, and the
Apple-target cross-lint passed. The explicitly enabled GPU suites
`nc_gemm_parity`, `pager_mmq_parity`, and `mmq_wide_bn_determinism` also passed
on the iGPU. Cached Qwen3-0.6B, Gemma-3-1B, and Qwen3.5-0.8B Q4_K_M models
answered the capital-of-France smoke prompt correctly. This does not cover the
entire ignored GPU suite or other GPU vendors.

### Packed Q4_K follow-up (2026-10-08)

The `native_gemm_mmq_q4k.comp` packed-word unpack change in `67c31e9` was
compared with baseline `7c79a95`, both built with Rust 1.99.0 and the same
shader compiler. Runs were headless and serial on `Vulkan1`, the AMD RDNA2
integrated GPU, using the cached Qwen3-0.6B Q4_K_M GGUF pathname. No model was
downloaded. Profiling was disabled.

Each leg ran prefill then decode, alternating baseline and candidate. Both used
`--ctx 2048 -u 128 -d 0 -r 3`, f16 KV and the unchanged submit cap. Prefill used
`-p 128 -n 0`; decode used `-p 0 -n 64`. Values below are the benchmark's
printed throughput and repetition range, in tok/s.

| Leg         | Prefill | Prefill range | Decode | Decode range |
| ----------- | ------- | ------------- | ------ | ------------ |
| Baseline 1  | 354.3   | 353.6–354.8   | 53.7   | 53.6–53.8    |
| Candidate 1 | 362.3   | 361.9–362.9   | 54.0   | 53.7–54.4    |
| Baseline 2  | 356.9   | 355.1–357.9   | 54.0   | 53.6–54.2    |
| Candidate 2 | 362.7   | 361.9–363.6   | 53.4   | 53.3–53.5    |

Prefill improved in both comparisons; decode results were mixed. This is not a
cross-model or cross-driver performance claim. The optimization changes only
packed quant reads, not scales, accumulation order, tile sizes or watchdog
budgets.

`nc_gemm_parity` now compares bound SSBO, offset resident-BDA and paged Q4_K
weights after actual eviction/reload against every output bit of a host-checked
dense result. The selected `nc_gemm_parity`, `pager_mmq_parity`,
`weight_addr_parity` and `mmq_wide_bn_determinism` suites passed serially on the
iGPU, as did the workspace gate, workspace tests/doctests and warning-denied
intra-doc-link build. The full ignored GPU suite and other vendors were not run;
see [`windows-unverified`](../../backlog/windows-unverified.md).

The Windows Job Object headroom tests also passed under native AddressSanitizer
using the installed nightly toolchain and MSVC ASan runtime. Application
Verifier could not run without elevation; ASan is not equivalent coverage of
Win32 API contracts.
