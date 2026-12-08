# RX 7900 XTX (RDNA3, 24 GB) — Vulkan / RADV

| Row                  | Value                                                                                                 |
| -------------------- | ----------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 7900 XTX, RDNA3, 96 CUs                                                                 |
| Device memory        | 24 GB VRAM; device-local heap size under RADV not recorded                                            |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB          |
| Driver               | Mesa RADV 26.3.1 (`INFR_DEV=Vulkan0`)                                                                 |
| OS                   | Linux (Arch); kernel at the sweep not recorded                                                        |
| Owner                | the 9950X3D PC, Linux                                                                                 |
| Last full sweep      | shallow rows 2026-12-02 at `acecae1a`, depth rows 2026-12-03 (sha not recorded); llama.cpp `89a6a470` |

Every number here is from this device under Mesa RADV 26.3.1
(`INFR_DEV=Vulkan0`, Ryzen 9 9950X3D host), against `llama-bench` built from
`ref/llama.cpp` (`89a6a470`, `-DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=OFF`,
release, static). The `diff` column is `(infr / llama.cpp - 1)` in percent (+N%
= infr faster, -N% = slower); the raw `t/s` sit beside every ratio because a
ratio alone does not survive a move of the oracle, the driver or the tree
(AGENTS.md, "Performance claims"). How to reproduce a sweep, and the methodology
a comparison has to respect, is [`../results.md`](../results.md); the analysis
behind each row is [`../vulkan-long-context.md`](../vulkan-long-context.md), and
the slices that moved the depth rows are
[plan 27](../../plan/27-attention-at-depth.md).

## Summary table

**Shallow rows** are the 2026-12-02 sweep (`infr compare --sweep`, r=3, tree
`acecae1a`). **Depth rows** (everything with `@16k`/`@32k`, and the `load` ones)
are 2026-12-03, after the split-K chunk ceiling, the flash tier at 8–23 rows,
the accumulator-O prefill and Q in A fragments — so their infr side is newer
than the shallow side and their llama.cpp side is the same oracle. Do not diff a
ratio across the two halves; run an infr-vs-infr A/B instead.

| Model               | Quant  | Shape               |   infr | llama.cpp | diff |
| ------------------- | ------ | ------------------- | -----: | --------: | ---: |
| Qwen3-0.6B          | Q4_K_M | pp512               | 35,323 |    23,803 | +48% |
| Qwen3-0.6B          | Q4_K_M | tg128               |    689 |       745 |  -8% |
| Qwen3-0.6B          | Q4_K_M | tg64@d4096          |    510 |       473 |  +8% |
| Qwen3-0.6B          | Q4_K_M | pp4@d4096           |  1,134 |       879 | +29% |
| Qwen3-0.6B          | Q4_K_M | pp2@d0              |    721 |       824 | -12% |
| Qwen3-0.6B          | Q4_K_M | pp4@d0              |  1,220 |     1,469 | -17% |
| Qwen3-0.6B          | Q4_K_M | pp8@d0              |  1,852 |     2,154 | -14% |
| Qwen3-0.6B          | Q4_K_M | pp16@d0             |  2,648 |     2,396 | +11% |
| Qwen3-0.6B          | Q4_K_M | load@16k            | 10,858 |     9,892 | +10% |
| Qwen3-0.6B          | Q4_K_M | load@32k            |  6,182 |     5,795 |  +7% |
| Qwen3-0.6B          | Q4_K_M | tg256@16k           |    277 |       277 |   0% |
| Qwen3-0.6B          | Q4_K_M | tg256@32k           |    177 |       171 |  +4% |
| Qwen3-0.6B          | Q4_K_M | pp2@16k             |    451 |       303 | +49% |
| Qwen3-0.6B          | Q4_K_M | pp4@16k             |    605 |       561 |  +8% |
| Qwen3-0.6B          | Q4_K_M | pp8@16k             |    560 |       967 | -42% |
| Qwen3-0.6B          | Q4_K_M | pp16@16k            |  1,006 |     1,085 |  -7% |
| Qwen3-0.6B          | Q4_K_M | pp2@32k             |    270 |       192 | +41% |
| Qwen3-0.6B          | Q4_K_M | pp4@32k             |    328 |       362 |  -9% |
| Qwen3-0.6B          | Q4_K_M | pp8@32k             |    342 |       667 | -49% |
| Qwen3-0.6B          | Q4_K_M | pp16@32k            |    636 |       804 | -21% |
| Qwen3-0.6B          | Q4_K_M | turn pg2048,256@16k |  1,727 |     1,607 |  +7% |
| Qwen3-0.6B          | Q4_K_M | turn pg2048,256@32k |  1,063 |     1,032 |  +3% |
| Qwen3-0.6B          | Q4_K_M | turn pg8192,512@16k |  2,170 |     2,079 |  +4% |
| Qwen3-0.6B          | Q4_K_M | turn pg8192,512@32k |  1,381 |     1,338 |  +3% |
| Qwen3-1.7B          | Q4_K_M | pp512               | 15,058 |    11,765 | +28% |
| Qwen3-1.7B          | Q4_K_M | tg128               |    465 |       454 |  +2% |
| Qwen3-1.7B          | Q4_K_M | tg64@d4096          |    367 |       339 |  +8% |
| Qwen3-1.7B          | Q4_K_M | pp4@d4096           |    927 |       653 | +42% |
| Qwen3-1.7B          | Q4_K_M | pp2@d0              |    491 |       576 | -15% |
| Qwen3-1.7B          | Q4_K_M | pp4@d0              |  1,043 |       960 |  +9% |
| Qwen3-1.7B          | Q4_K_M | pp8@d0              |  1,154 |     1,566 | -26% |
| Qwen3-1.7B          | Q4_K_M | pp16@d0             |  1,945 |     1,496 | +30% |
| Qwen3-1.7B          | Q4_K_M | load@16k            |  7,947 |     6,834 | +16% |
| Qwen3-1.7B          | Q4_K_M | load@32k            |  5,100 |     4,587 | +11% |
| Qwen3-1.7B          | Q4_K_M | tg256@16k           |    227 |       226 |   0% |
| Qwen3-1.7B          | Q4_K_M | tg256@32k           |    156 |       134 | +16% |
| Qwen3-1.7B          | Q4_K_M | pp2@16k             |    371 |       246 | +51% |
| Qwen3-1.7B          | Q4_K_M | pp4@16k             |    519 |       468 | +11% |
| Qwen3-1.7B          | Q4_K_M | pp8@16k             |    471 |       746 | -37% |
| Qwen3-1.7B          | Q4_K_M | pp16@16k            |    870 |       793 | +10% |
| Qwen3-1.7B          | Q4_K_M | pp2@32k             |    253 |       190 | +33% |
| Qwen3-1.7B          | Q4_K_M | pp4@32k             |    301 |       330 |  -9% |
| Qwen3-1.7B          | Q4_K_M | pp8@32k             |    311 |       611 | -49% |
| Qwen3-1.7B          | Q4_K_M | pp16@32k            |    594 |       628 |  -5% |
| Qwen3-1.7B          | Q4_K_M | turn pg2048,256@16k |  1,433 |     1,319 |  +9% |
| Qwen3-1.7B          | Q4_K_M | turn pg2048,256@32k |    950 |       844 | +13% |
| Qwen3-1.7B          | Q4_K_M | turn pg8192,512@16k |  1,860 |     1,686 | +10% |
| Qwen3-1.7B          | Q4_K_M | turn pg8192,512@32k |  1,252 |     1,130 | +11% |
| Qwen3-8B            | Q6_K   | pp512               |  3,286 |     3,063 |  +7% |
| Qwen3-8B            | Q6_K   | tg128               |    122 |       118 |  +3% |
| Qwen3-8B            | Q6_K   | tg64@d4096          |    112 |       108 |  +4% |
| Qwen3-8B            | Q6_K   | pp4@d4096           |    316 |       227 | +39% |
| Qwen3-8B            | Q6_K   | pp2@d0              |    169 |       196 | -14% |
| Qwen3-8B            | Q6_K   | pp4@d0              |    399 |       350 | +14% |
| Qwen3-8B            | Q6_K   | pp8@d0              |    547 |       505 |  +8% |
| Qwen3-8B            | Q6_K   | pp16@d0             |    984 |       502 | +96% |
| Qwen3-8B            | Q6_K   | load@16k            |  2,050 |     2,206 |  -7% |
| Qwen3-8B            | Q6_K   | load@32k            |  1,580 |     1,688 |  -6% |
| Qwen3-8B            | Q6_K   | tg256@16k           |     89 |        89 |   0% |
| Qwen3-8B            | Q6_K   | tg256@32k           |     61 |        71 | -14% |
| Qwen3-8B            | Q6_K   | pp2@16k             |    116 |       122 |  -5% |
| Qwen3-8B            | Q6_K   | pp4@16k             |    196 |       200 |  -2% |
| Qwen3-8B            | Q6_K   | pp8@16k             |    198 |       279 | -29% |
| Qwen3-8B            | Q6_K   | pp16@16k            |    383 |       261 | +47% |
| Qwen3-8B            | Q6_K   | pp2@32k             |     82 |       105 | -22% |
| Qwen3-8B            | Q6_K   | pp4@32k             |    112 |       180 | -38% |
| Qwen3-8B            | Q6_K   | pp8@32k             |    117 |       237 | -51% |
| Qwen3-8B            | Q6_K   | pp16@32k            |    246 |       233 |  +6% |
| Qwen3-8B            | Q6_K   | turn pg2048,256@16k |    526 |       532 |  -1% |
| Qwen3-8B            | Q6_K   | turn pg2048,256@32k |    338 |       418 | -19% |
| Qwen3-8B            | Q6_K   | turn pg8192,512@16k |    683 |       731 |  -7% |
| Qwen3-8B            | Q6_K   | turn pg8192,512@32k |    422 |       556 | -24% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp512               |  3,921 |     4,192 |  -6% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg128               |    217 |       243 | -11% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg64@d4096          |    184 |       200 |  -8% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d4096           |    264 |       259 |  +2% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@d0              |    234 |       279 | -16% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d0              |    274 |       433 | -37% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@d0              |    416 |       543 | -23% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@d0             |    469 |       430 |  +9% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | load@16k            |  2,140 |     2,508 | -15% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | load@32k            |  1,395 |     1,748 | -20% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg256@16k           |    122 |       154 | -21% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg256@32k           |     78 |       120 | -35% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@16k             |    134 |       158 | -15% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@16k             |    159 |       209 | -24% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@16k             |    212 |       284 | -25% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@16k            |    214 |       288 | -26% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@32k             |     90 |       130 | -31% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@32k             |    102 |       172 | -41% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@32k             |    139 |       232 | -40% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@32k            |    158 |       244 | -35% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg2048,256@16k |    623 |       767 | -19% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg2048,256@32k |    383 |       543 | -29% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg8192,512@16k |    735 |       941 | -22% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg8192,512@32k |    463 |       664 | -30% |

## What the table says

- **Shallow prefill is ahead almost everywhere**: `pp512` +7% to +48% and
  `pp4@d4096` (the multi-turn ingest) +29% to +42% on the three dense models.
- **Shallow decode is at parity**: `tg128` -8% to +3%, with the 0.6B at -8% the
  one loss.
- **Context loads** are +7% to +16% on the 0.6B and 1.7B, -6% on the 8B Q6_K and
  -20% to -15% on the MoE.
- **The short suffix at depth is the weakest family, and 8 rows is its floor**:
  8-row prefills at 32k sit at -51% to -40%, 4 rows at -41% to -9%, while 2 rows
  are ahead on the 0.6B and 1.7B (+33% to +41% — their span is short enough that
  the split-K partial wins) and behind on the 8B and MoE (-31% to -22%). At 16
  rows the dense models are -21% to +6%, ahead of the old tier, because they now
  take the coopmat flash prefill.
- **The MoE is behind on every shape** (-41% to -6%): under RADV the experts'
  int8 prefill tier stays off, where the AMD Windows driver runs it
  (`docs/perf/devices/rx7900xtx-amdwin.md`, and B184 in the backlog).

The per-shape analysis, and the measurements behind the depth rows, are in
[`../vulkan-long-context.md`](../vulkan-long-context.md) ("Flash prefill at
depth", "The split-chunk fix", "The rows-batched tier at 8 rows"); the
memory-path figures in [`../vulkan-uma-memory.md`](../vulkan-uma-memory.md).

## Dated sweeps and A/Bs

### 2026-12-07: the decode logits row, `logits.decode_row` auto against direct

- **Arms:** A is the tree of `631b91d3` (docs-only on top of `4e0a17e2`) with no
  device row, so the LM head writes a device-local buffer (`HostLogits`,
  `8915c110`); B is that tree plus the `logits.decode_row` change and the row
  `radv-rx7900xtx-logits-direct` (the commit that adds this entry). C is
  `abdda370`, the parent of `8915c110`, on `tg128` only.
- **Command:**
  `infr bench Qwen3-0.6B-Q4_K_M.gguf --dev Vulkan0 --ctx 33536 -r 1 --json -p P -n N -d D`
  (`-p 512 -n 0 -d 0`; `-p 0 -n 128 -d 0`; `-p 0 -n 64 -d 16384`;
  `-p 0 -n 64 -d 32768`), release builds, no `--config`, no env knobs, Mesa RADV
  26.3.1, model from the unsloth `Qwen3-0.6B-GGUF` cache.
- **Order and load:** `A B B A A B` per cell (`tg128` d0 also had C, as
  `A B C C B A A B C C B A`), one run each, under `agent-lock perf`, nothing
  else on the machine.

| cell        | A runs (t/s)                | B runs (t/s)                | A mean   | B mean   | B / A |
| ----------- | --------------------------- | --------------------------- | -------- | -------- | ----- |
| tg128 d0    | 617.93 618.92 619.25 618.91 | 655.09 653.35 653.81 653.60 | 618.75   | 653.96   | +5.7% |
| pp512       | 28508.83 28948.28 27743.51  | 28804.40 28407.40 28230.45  | 28400.21 | 28480.75 | +0.3% |
| tg64 d16384 | 272.38 271.56 272.01        | 277.59 278.21 277.17        | 271.98   | 277.66   | +2.1% |
| tg64 d32768 | 171.62 171.56 171.53        | 174.00 174.11 174.45        | 171.57   | 174.19   | +1.5% |

`abdda370` on `tg128` d0: 653.18 652.73 654.17 653.74, mean 653.45 t/s, so B is
within 0.1% of the build before the device row. The `pp512` runs spread wider
(27743 to 28948) than the difference, so it is no change.

Earlier the same day, release builds of `abdda370` (A) and `8915c110` (B), which
added the device row for the decode logits, gave `tg128` 652.8 to 617.9 t/s
(-5.3%): 3 alternated rounds, `--ctx 33536 -r 1`, under `agent-lock perf`, raw A
656.1 652.2 650.0 and B 620.3 617.8 615.7 t/s. The cause is not found
(`docs/backlog.md`, `B-LM-HEAD-VRAM-WRITE-REPLAY`).

### 2026-12-08: math microbenchmarks (`d9e509ba`)

> Removed 2026-12-08, see plan 24: `math.glsl` and its benchmark are gone, so
> this table cannot be re-run on current code.

Release build of `d9e509ba` (`main`), 3 rounds, each the GPU run on this card
(`Vulkan0`) and then the CPU run, all in one script under `gatr perf`. The
1-minute load was 0.90 at the start and 0.90 at the end, and the script's marker
before every one of the 6 runs read 0.90.

`math.glsl` against the GLSL built-ins (plan 24) on the AMD Radeon RX 7900 XTX
(RADV NAVI31), Mesa RADV 26.3.1,
`INFR_DEV=Vulkan0 cargo nextest run -p infr-vulkan --release --locked --run-ignored all --no-capture -E 'test(=ops::math_glsl_bench::tests::measure_math_glsl_against_the_builtins)'`.
With the test's default size (524288 elements, 1024 chained calls per dispatch,
9 timed reps per arm after one warm-up each, arms alternated), every figure
device time from GPU timestamps, and its check "all 17 chains match the host at
one call per element" passing in every run. As the test prints, `math_two_prod`
and `math_two_sum` also add their two halves, which the plain baseline does not
(the fma baseline does), and every chain but `exp2` pays the same operand
re-derivation in both arms, so those ratios understate the difference; the
`exp2` ratio is not comparable to the others.

| Function          | Built-in            | `math_*` ns/call (runs 1/2/3) | Built-in ns/call (runs 1/2/3) | Ratio (runs 1/2/3)       |
| ----------------- | ------------------- | ----------------------------- | ----------------------------- | ------------------------ |
| `math_div`        | `a / b`             | 0.00936 / 0.00933 / 0.00883   | 0.00045 / 0.00043 / 0.00043   | 20.82x / 21.70x / 20.53x |
| `math_sqrt`       | `sqrt`              | 0.00691 / 0.00721 / 0.00710   | 0.00035 / 0.00035 / 0.00034   | 19.98x / 20.70x / 20.74x |
| `math_rsqrt`      | `inversesqrt`       | 0.01277 / 0.01271 / 0.01282   | 0.00036 / 0.00036 / 0.00036   | 35.48x / 35.35x / 35.40x |
| `math_round`      | `round`             | 0.00130 / 0.00132 / 0.00136   | 0.00029 / 0.00029 / 0.00030   | 4.52x / 4.48x / 4.50x    |
| `math_round_even` | `roundEven`         | 0.00094 / 0.00097 / 0.00095   | 0.00029 / 0.00028 / 0.00029   | 3.28x / 3.41x / 3.29x    |
| `math_exp2`       | `exp2`              | 0.00184 / 0.00182 / 0.00186   | 0.00032 / 0.00032 / 0.00033   | 5.79x / 5.66x / 5.69x    |
| `math_two_prod`   | `a * b`             | 0.00096 / 0.00098 / 0.00100   | 0.00026 / 0.00026 / 0.00026   | 3.71x / 3.78x / 3.86x    |
| `math_two_prod`   | `a * b + fma error` | 0.00106 / 0.00103 / 0.00107   | 0.00027 / 0.00027 / 0.00028   | 3.91x / 3.86x / 3.85x    |
| `math_two_sum`    | `a + b`             | 0.00060 / 0.00061 / 0.00062   | 0.00026 / 0.00027 / 0.00027   | 2.28x / 2.28x / 2.28x    |

`infr_core::math` against std
([docs/internals/math.md](../../internals/math.md)) on this machine's CPU, an
AMD Ryzen 9 9950X3D (16 cores, one thread), Linux 7.3.7, compiled-in features
`sse4.2 avx avx2 fma avx512f avx512dq avx512vl avx512bw`, slice tiers
`baseline`, `avx2` and `avx512`,
`cargo nextest run -p infr-core --release --locked --test math_bench --run-ignored all --no-capture -E 'test(=measure_math_against_std)'`,
with the test's default size (65536 inputs per case, 15 timed reps per arm after
one warm-up each, arms alternated), the check "all 36 cases agree with their
baselines" passing in every run. Each figure is the median ns per call (per
element for a slice function) of its run:

| Case                                            | `infr_core::math` ns (runs 1/2/3) | Baseline ns (runs 1/2/3) | Ratio (runs 1/2/3) |
| ----------------------------------------------- | --------------------------------- | ------------------------ | ------------------ |
| exp (softmax, -20..0)                           | 2.40 / 2.41 / 2.41                | 1.18 / 1.18 / 1.18       | 2.03 / 2.04 / 2.04 |
| ln (1e-6..4)                                    | 5.92 / 5.97 / 5.96                | 1.35 / 1.37 / 1.35       | 4.39 / 4.37 / 4.41 |
| ln_1p (-0.9..4)                                 | 6.70 / 6.70 / 6.74                | 2.38 / 2.39 / 2.39       | 2.82 / 2.81 / 2.82 |
| tanh (-6..6)                                    | 4.51 / 4.52 / 4.53                | 2.75 / 2.75 / 2.76       | 1.64 / 1.65 / 1.64 |
| sin (RoPE angles)                               | 7.38 / 7.36 / 7.41                | 2.04 / 2.14 / 2.05       | 3.62 / 3.44 / 3.61 |
| cos (RoPE angles)                               | 7.38 / 7.37 / 7.40                | 2.11 / 2.10 / 2.12       | 3.51 / 3.51 / 3.49 |
| sin_cos (RoPE angles; two calls)                | 7.53 / 7.50 / 7.58                | 3.73 / 3.73 / 3.75       | 2.02 / 2.01 / 2.02 |
| powf (RoPE theta^e)                             | 21.50 / 21.49 / 21.61             | 2.93 / 2.92 / 2.94       | 7.33 / 7.35 / 7.35 |
| powf (0.01..100 ^ -8..8)                        | 22.38 / 22.34 / 22.46             | 2.84 / 2.84 / 2.86       | 7.88 / 7.87 / 7.85 |
| sigmoid (-6..6)                                 | 3.15 / 3.15 / 3.17                | 1.50 / 1.49 / 1.51       | 2.11 / 2.11 / 2.10 |
| silu (-6..6)                                    | 3.26 / 3.25 / 3.28                | 1.54 / 1.54 / 1.55       | 2.12 / 2.11 / 2.12 |
| gelu_tanh (-6..6)                               | 6.59 / 6.57 / 6.63                | 4.16 / 4.19 / 4.23       | 1.59 / 1.57 / 1.57 |
| softplus (-20..20)                              | 10.49 / 10.46 / 10.58             | 3.70 / 3.69 / 3.72       | 2.84 / 2.84 / 2.84 |
| rope_sin_cos (pos, freq, divisor; two calls)    | 4.19 / 4.11 / 4.14                | 2.32 / 2.31 / 2.33       | 1.80 / 1.77 / 1.78 |
| rope_freqs (theta, rope_dim 128; per row of 64) | 1417.72 / 1413.44 / 1421.63       | 148.82 / 147.96 / 148.79 | 9.53 / 9.55 / 9.55 |
| exp_slice (-20..0) [baseline]                   | 0.64 / 0.64 / 0.64                | 0.99 / 0.98 / 0.98       | 0.65 / 0.65 / 0.65 |
| exp_slice_to (-20..0) [baseline]                | 0.65 / 0.65 / 0.65                | 1.01 / 1.00 / 1.01       | 0.65 / 0.65 / 0.65 |
| exp_sub_slice (-10..10, m = 3) [baseline]       | 0.70 / 0.69 / 0.69                | 1.09 / 1.09 / 1.09       | 0.64 / 0.63 / 0.64 |
| tanh_slice (-6..6) [baseline]                   | 0.90 / 0.90 / 0.90                | 2.27 / 2.26 / 2.27       | 0.40 / 0.40 / 0.40 |
| sigmoid_slice (-6..6) [baseline]                | 0.74 / 0.74 / 0.74                | 1.18 / 1.18 / 1.18       | 0.63 / 0.63 / 0.62 |
| silu_slice (-6..6) [baseline]                   | 0.75 / 0.75 / 0.75                | 1.19 / 1.18 / 1.19       | 0.63 / 0.63 / 0.63 |
| gelu_tanh_slice (-6..6) [baseline]              | 1.07 / 1.07 / 1.07                | 3.45 / 3.44 / 3.46       | 0.31 / 0.31 / 0.31 |
| exp_slice (-20..0) [avx2]                       | 0.64 / 0.64 / 0.64                | 1.01 / 1.00 / 1.01       | 0.64 / 0.64 / 0.64 |
| exp_slice_to (-20..0) [avx2]                    | 0.65 / 0.64 / 0.65                | 1.02 / 1.01 / 1.01       | 0.64 / 0.64 / 0.64 |
| exp_sub_slice (-10..10, m = 3) [avx2]           | 0.68 / 0.68 / 0.68                | 1.10 / 1.09 / 1.10       | 0.62 / 0.62 / 0.62 |
| tanh_slice (-6..6) [avx2]                       | 0.89 / 0.88 / 0.89                | 2.28 / 2.27 / 2.28       | 0.39 / 0.39 / 0.39 |
| sigmoid_slice (-6..6) [avx2]                    | 0.72 / 0.71 / 0.72                | 1.19 / 1.18 / 1.19       | 0.60 / 0.60 / 0.60 |
| silu_slice (-6..6) [avx2]                       | 0.72 / 0.71 / 0.72                | 1.19 / 1.18 / 1.20       | 0.60 / 0.60 / 0.60 |
| gelu_tanh_slice (-6..6) [avx2]                  | 1.10 / 1.09 / 1.10                | 3.46 / 3.43 / 3.45       | 0.32 / 0.32 / 0.32 |
| exp_slice (-20..0) [avx512]                     | 0.64 / 0.64 / 0.64                | 1.01 / 1.00 / 1.01       | 0.64 / 0.64 / 0.63 |
| exp_slice_to (-20..0) [avx512]                  | 0.65 / 0.65 / 0.65                | 1.02 / 1.01 / 1.02       | 0.64 / 0.64 / 0.64 |
| exp_sub_slice (-10..10, m = 3) [avx512]         | 0.68 / 0.68 / 0.68                | 1.10 / 1.10 / 1.10       | 0.62 / 0.62 / 0.62 |
| tanh_slice (-6..6) [avx512]                     | 0.90 / 0.89 / 0.90                | 2.28 / 2.27 / 2.29       | 0.39 / 0.39 / 0.39 |
| sigmoid_slice (-6..6) [avx512]                  | 0.72 / 0.71 / 0.72                | 1.19 / 1.18 / 1.19       | 0.60 / 0.60 / 0.60 |
| silu_slice (-6..6) [avx512]                     | 0.72 / 0.71 / 0.72                | 1.19 / 1.21 / 1.20       | 0.60 / 0.59 / 0.60 |
| gelu_tanh_slice (-6..6) [avx512]                | 1.10 / 1.09 / 1.10                | 3.46 / 3.43 / 3.47       | 0.32 / 0.32 / 0.32 |

## Earlier point measurements

None recorded on this page.
