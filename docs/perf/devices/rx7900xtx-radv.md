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

## Earlier point measurements

None recorded on this page.
