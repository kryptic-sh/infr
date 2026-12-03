# RX 7900 XTX (RDNA3, 24 GB) — Vulkan / RADV

Every number here is from this device under Mesa RADV 26.3.1
(`INFR_DEV=Vulkan0`, Ryzen 9 9950X3D host), against `llama-bench` built from
`ref/llama.cpp` (`89a6a470`, `-DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=OFF`,
release, static). Ratios are `infr / llama.cpp`, >1.0 = infr faster; the raw
`t/s` sit beside every ratio because a ratio alone does not survive a move of
the oracle, the driver or the tree (AGENTS.md, "Performance claims"). How to
reproduce a sweep, and the methodology a comparison has to respect, is
[`../results.md`](../results.md); the analysis behind each row is
[`../vulkan-long-context.md`](../vulkan-long-context.md), and the slices that
moved the depth rows are [plan 27](../../plan/27-attention-at-depth.md).

**Shallow rows** are the 2026-12-02 sweep (`infr compare --sweep`, r=3, tree
`acecae1a`). **Depth rows** (everything with `@16k`/`@32k`, and the `load` ones)
are 2026-12-03, after the split-K chunk ceiling, the flash tier at 8–23 rows,
the accumulator-O prefill and Q in A fragments — so their infr side is newer
than the shallow side and their llama.cpp side is the same oracle. Do not diff a
ratio across the two halves; run an infr-vs-infr A/B instead.

| Model               | Quant  | Shape               |   infr | llama.cpp |     ratio |
| ------------------- | ------ | ------------------- | -----: | --------: | --------: |
| Qwen3-0.6B          | Q4_K_M | pp512               | 35,323 |    23,803 | **1.48×** |
| Qwen3-0.6B          | Q4_K_M | tg128               |    689 |       745 | **0.92×** |
| Qwen3-0.6B          | Q4_K_M | tg64@d4096          |    510 |       473 | **1.08×** |
| Qwen3-0.6B          | Q4_K_M | pp4@d4096           |  1,134 |       879 | **1.29×** |
| Qwen3-0.6B          | Q4_K_M | pp2@d0              |    721 |       824 | **0.88×** |
| Qwen3-0.6B          | Q4_K_M | pp4@d0              |  1,220 |     1,469 | **0.83×** |
| Qwen3-0.6B          | Q4_K_M | pp8@d0              |  1,852 |     2,154 | **0.86×** |
| Qwen3-0.6B          | Q4_K_M | pp16@d0             |  2,648 |     2,396 | **1.11×** |
| Qwen3-0.6B          | Q4_K_M | load@16k            | 10,858 |     9,892 | **1.10×** |
| Qwen3-0.6B          | Q4_K_M | load@32k            |  6,182 |     5,795 | **1.07×** |
| Qwen3-0.6B          | Q4_K_M | tg256@16k           |    277 |       277 |     1.00× |
| Qwen3-0.6B          | Q4_K_M | tg256@32k           |    177 |       171 |     1.04× |
| Qwen3-0.6B          | Q4_K_M | pp2@16k             |    451 |       303 | **1.49×** |
| Qwen3-0.6B          | Q4_K_M | pp4@16k             |    605 |       561 | **1.08×** |
| Qwen3-0.6B          | Q4_K_M | pp8@16k             |    560 |       967 | **0.58×** |
| Qwen3-0.6B          | Q4_K_M | pp16@16k            |  1,006 |     1,085 | **0.93×** |
| Qwen3-0.6B          | Q4_K_M | pp2@32k             |    270 |       192 | **1.41×** |
| Qwen3-0.6B          | Q4_K_M | pp4@32k             |    328 |       362 | **0.91×** |
| Qwen3-0.6B          | Q4_K_M | pp8@32k             |    342 |       667 | **0.51×** |
| Qwen3-0.6B          | Q4_K_M | pp16@32k            |    636 |       804 | **0.79×** |
| Qwen3-0.6B          | Q4_K_M | turn pg2048,256@16k |  1,727 |     1,607 | **1.07×** |
| Qwen3-0.6B          | Q4_K_M | turn pg2048,256@32k |  1,063 |     1,032 |     1.03× |
| Qwen3-0.6B          | Q4_K_M | turn pg8192,512@16k |  2,170 |     2,079 |     1.04× |
| Qwen3-0.6B          | Q4_K_M | turn pg8192,512@32k |  1,381 |     1,338 |     1.03× |
| Qwen3-1.7B          | Q4_K_M | pp512               | 15,058 |    11,765 | **1.28×** |
| Qwen3-1.7B          | Q4_K_M | tg128               |    465 |       454 |     1.02× |
| Qwen3-1.7B          | Q4_K_M | tg64@d4096          |    367 |       339 | **1.08×** |
| Qwen3-1.7B          | Q4_K_M | pp4@d4096           |    927 |       653 | **1.42×** |
| Qwen3-1.7B          | Q4_K_M | pp2@d0              |    491 |       576 | **0.85×** |
| Qwen3-1.7B          | Q4_K_M | pp4@d0              |  1,043 |       960 | **1.09×** |
| Qwen3-1.7B          | Q4_K_M | pp8@d0              |  1,154 |     1,566 | **0.74×** |
| Qwen3-1.7B          | Q4_K_M | pp16@d0             |  1,945 |     1,496 | **1.30×** |
| Qwen3-1.7B          | Q4_K_M | load@16k            |  7,947 |     6,834 | **1.16×** |
| Qwen3-1.7B          | Q4_K_M | load@32k            |  5,100 |     4,587 | **1.11×** |
| Qwen3-1.7B          | Q4_K_M | tg256@16k           |    227 |       226 |     1.00× |
| Qwen3-1.7B          | Q4_K_M | tg256@32k           |    156 |       134 | **1.16×** |
| Qwen3-1.7B          | Q4_K_M | pp2@16k             |    371 |       246 | **1.51×** |
| Qwen3-1.7B          | Q4_K_M | pp4@16k             |    519 |       468 | **1.11×** |
| Qwen3-1.7B          | Q4_K_M | pp8@16k             |    471 |       746 | **0.63×** |
| Qwen3-1.7B          | Q4_K_M | pp16@16k            |    870 |       793 | **1.10×** |
| Qwen3-1.7B          | Q4_K_M | pp2@32k             |    253 |       190 | **1.33×** |
| Qwen3-1.7B          | Q4_K_M | pp4@32k             |    301 |       330 | **0.91×** |
| Qwen3-1.7B          | Q4_K_M | pp8@32k             |    311 |       611 | **0.51×** |
| Qwen3-1.7B          | Q4_K_M | pp16@32k            |    594 |       628 | **0.95×** |
| Qwen3-1.7B          | Q4_K_M | turn pg2048,256@16k |  1,433 |     1,319 | **1.09×** |
| Qwen3-1.7B          | Q4_K_M | turn pg2048,256@32k |    950 |       844 | **1.13×** |
| Qwen3-1.7B          | Q4_K_M | turn pg8192,512@16k |  1,860 |     1,686 | **1.10×** |
| Qwen3-1.7B          | Q4_K_M | turn pg8192,512@32k |  1,252 |     1,130 | **1.11×** |
| Qwen3-8B            | Q6_K   | pp512               |  3,286 |     3,063 | **1.07×** |
| Qwen3-8B            | Q6_K   | tg128               |    122 |       118 |     1.03× |
| Qwen3-8B            | Q6_K   | tg64@d4096          |    112 |       108 |     1.04× |
| Qwen3-8B            | Q6_K   | pp4@d4096           |    316 |       227 | **1.39×** |
| Qwen3-8B            | Q6_K   | pp2@d0              |    169 |       196 | **0.86×** |
| Qwen3-8B            | Q6_K   | pp4@d0              |    399 |       350 | **1.14×** |
| Qwen3-8B            | Q6_K   | pp8@d0              |    547 |       505 | **1.08×** |
| Qwen3-8B            | Q6_K   | pp16@d0             |    984 |       502 | **1.96×** |
| Qwen3-8B            | Q6_K   | load@16k            |  2,050 |     2,206 | **0.93×** |
| Qwen3-8B            | Q6_K   | load@32k            |  1,580 |     1,688 | **0.94×** |
| Qwen3-8B            | Q6_K   | tg256@16k           |     89 |        89 |     1.00× |
| Qwen3-8B            | Q6_K   | tg256@32k           |     61 |        71 | **0.86×** |
| Qwen3-8B            | Q6_K   | pp2@16k             |    116 |       122 |     0.95× |
| Qwen3-8B            | Q6_K   | pp4@16k             |    196 |       200 |     0.98× |
| Qwen3-8B            | Q6_K   | pp8@16k             |    198 |       279 | **0.71×** |
| Qwen3-8B            | Q6_K   | pp16@16k            |    383 |       261 | **1.47×** |
| Qwen3-8B            | Q6_K   | pp2@32k             |     82 |       105 | **0.78×** |
| Qwen3-8B            | Q6_K   | pp4@32k             |    112 |       180 | **0.62×** |
| Qwen3-8B            | Q6_K   | pp8@32k             |    117 |       237 | **0.49×** |
| Qwen3-8B            | Q6_K   | pp16@32k            |    246 |       233 | **1.06×** |
| Qwen3-8B            | Q6_K   | turn pg2048,256@16k |    526 |       532 |     0.99× |
| Qwen3-8B            | Q6_K   | turn pg2048,256@32k |    338 |       418 | **0.81×** |
| Qwen3-8B            | Q6_K   | turn pg8192,512@16k |    683 |       731 | **0.93×** |
| Qwen3-8B            | Q6_K   | turn pg8192,512@32k |    422 |       556 | **0.76×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp512               |  3,921 |     4,192 | **0.94×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg128               |    217 |       243 | **0.89×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg64@d4096          |    184 |       200 | **0.92×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d4096           |    264 |       259 |     1.02× |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@d0              |    234 |       279 | **0.84×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d0              |    274 |       433 | **0.63×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@d0              |    416 |       543 | **0.77×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@d0             |    469 |       430 | **1.09×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | load@16k            |  2,140 |     2,508 | **0.85×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | load@32k            |  1,395 |     1,748 | **0.80×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg256@16k           |    122 |       154 | **0.79×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg256@32k           |     78 |       120 | **0.65×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@16k             |    134 |       158 | **0.85×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@16k             |    159 |       209 | **0.76×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@16k             |    212 |       284 | **0.75×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@16k            |    214 |       288 | **0.74×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@32k             |     90 |       130 | **0.69×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@32k             |    102 |       172 | **0.59×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@32k             |    139 |       232 | **0.60×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@32k            |    158 |       244 | **0.65×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg2048,256@16k |    623 |       767 | **0.81×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg2048,256@32k |    383 |       543 | **0.71×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg8192,512@16k |    735 |       941 | **0.78×** |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg8192,512@32k |    463 |       664 | **0.70×** |

## What the table says

- **Shallow prefill is ahead almost everywhere**: `pp512` 1.07–1.48× and
  `pp4@d4096` (the multi-turn ingest) 1.29–1.42× on the three dense models.
- **Shallow decode is at parity**: `tg128` 0.92–1.04×, with the 0.6B at 0.92×
  the one loss.
- **Context loads** are 1.07–1.16× on the 0.6B and 1.7B, 0.94× on the 8B Q6_K
  and 0.80–0.85× on the MoE.
- **The short suffix at depth is the weakest family, and 8 rows is its floor**:
  8-row prefills at 32k sit at 0.49–0.60×, 4 rows at 0.59–0.91×, while 2 rows
  are ahead on the 0.6B and 1.7B (1.33–1.40× — their span is short enough that
  the split-K partial wins) and behind on the 8B and MoE (0.69–0.78×). At 16
  rows the dense models are 0.79–1.06×, ahead of the old tier, because they now
  take the coopmat flash prefill.
- **The MoE is behind on every shape** (0.60–0.94×): under RADV the experts'
  int8 prefill tier stays off, where the AMD Windows driver runs it
  (`docs/perf/devices/rx7900xtx-amdwin.md`, and B184 in the backlog).

The per-shape analysis, and the measurements behind the depth rows, are in
[`../vulkan-long-context.md`](../vulkan-long-context.md) ("Flash prefill at
depth", "The split-chunk fix", "The rows-batched tier at 8 rows"); the
memory-path figures in [`../vulkan-uma-memory.md`](../vulkan-uma-memory.md).
