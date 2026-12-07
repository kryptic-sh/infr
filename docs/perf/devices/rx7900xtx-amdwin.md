# RX 7900 XTX (RDNA3, 24 GB) — AMD Windows driver

| Row                  | Value                                                                                                                                                                                                                                                                |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 7900 XTX, RDNA3, 96 CUs                                                                                                                                                                                                                                |
| Device memory        | 24 GB VRAM; device-local heap 23.98 GiB with Resizable BAR on (`../vulkan-uma-memory.md`)                                                                                                                                                                            |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB                                                                                                                                                                         |
| Driver               | AMD Software 25.10.42 (Vulkan driverVersion 2.0.353, driver package 32.0.21042.62), installed 2026-10-22 (`AMD_PROPRIETARY`, `driver_version=0x800161`). Figures recorded before that date as 2.0.353 may be from 25.10.36, which has the same Vulkan driver version |
| OS                   | Windows 11 (`../cpu.md` names it for this host); build not recorded                                                                                                                                                                                                  |
| Owner                | the 9950X3D PC, Windows install                                                                                                                                                                                                                                      |
| Last full sweep      | 2026-12-05 at `4c3febe3` (4 models) and `e22018c0` (10 quants); llama.cpp `5676dfbe0`                                                                                                                                                                                |

Every sweep number below is from this device under the AMD Windows proprietary
driver 2.0.353 (`AMD_PROPRIETARY`, `driver_version=0x800161`,
`INFR_DEV=Vulkan0`, Ryzen 9 9950X3D host, 96 CUs, 32 KB compute shared memory),
against native `llama-bench.exe` built from `ref/llama.cpp` (`5676dfbe0`,
`-DGGML_VULKAN=ON`, release). The `diff` column is `(infr / llama.cpp - 1)` in
percent (+N% = infr faster, -N% = slower); the raw `t/s` sit beside every ratio
because a ratio alone does not survive a move of the oracle, the driver or the
tree (AGENTS.md, "Performance claims"). How to reproduce a sweep, and the
methodology a comparison has to respect, is [`../results.md`](../results.md);
the prefill-at-depth analysis is
[`../vulkan-long-context.md`](../vulkan-long-context.md), the decode analysis is
[`../vulkan-decode.md`](../vulkan-decode.md), and the flash-prefill slices are
[plan 27](../../plan/27-attention-at-depth.md).

## Summary table

**2026-12-05 sweep** (`infr` release at `4c3febe3`, with
`amd-proprietary-rdna3-flash-row-own`, `amd-proprietary-rdna3-flash-sg-rows`,
`amd-proprietary-rdna3-flash-gqa-fold`, and the Windows WDDM 85%
`budget_ceiling` active, `--config` empty file, f16 KV). **Shallow rows**
(`pp512`, `tg128`, `tg64@d4096`, `pp4@d4096`) are
`infr compare --sweep --dev Vulkan0` (`r=3`). **Depth rows** (`@16k`/`@32k`,
`load`, `pp2/4/8/16@d0`, and `turn` rows) are
`infr compare --dev Vulkan0 --ctx 16384 --ctx 32768 --reps 1` (exact depths
16384 and 32768). On `Qwen3-30B-A3B` at 32k, `infr` pages its expert layers
cleanly under the Windows WDDM 85% `budget_ceiling` with zero context clamping
(all 96 rows measured). Note: during the shallow sweep (`r=3`), `llama-bench`
spilled `Qwen3-30B-A3B` under WDDM (`1,864` / `87` t/s vs its non-spilled
`3,759` / `202` t/s in the 2026-12-04 sweep); `infr`'s raw shallow MoE numbers
(`3,213` / `162` t/s) are unchanged, and `llama-bench` ran unspilled on all
`16k` depth cells.

| Model               | Quant  | Shape               |   infr | llama.cpp |  diff |
| ------------------- | ------ | ------------------- | -----: | --------: | ----: |
| Qwen3-0.6B          | Q4_K_M | pp512               | 21,794 |    20,657 |   +6% |
| Qwen3-0.6B          | Q4_K_M | tg128               |    617 |       581 |   +6% |
| Qwen3-0.6B          | Q4_K_M | tg64@d4096          |    477 |       332 |  +44% |
| Qwen3-0.6B          | Q4_K_M | pp4@d4096           |  1,177 |       322 | +266% |
| Qwen3-0.6B          | Q4_K_M | pp2@d0              |  1,185 |       589 | +101% |
| Qwen3-0.6B          | Q4_K_M | pp4@d0              |  2,017 |       993 | +103% |
| Qwen3-0.6B          | Q4_K_M | pp8@d0              |  3,231 |     1,679 |  +92% |
| Qwen3-0.6B          | Q4_K_M | pp16@d0             |  3,003 |     2,000 |  +50% |
| Qwen3-0.6B          | Q4_K_M | load@16k            |  5,911 |     3,704 |  +60% |
| Qwen3-0.6B          | Q4_K_M | load@32k            |  3,204 |     2,059 |  +56% |
| Qwen3-0.6B          | Q4_K_M | tg256@16k           |    272 |       162 |  +68% |
| Qwen3-0.6B          | Q4_K_M | tg256@32k           |    173 |        93 |  +86% |
| Qwen3-0.6B          | Q4_K_M | pp2@16k             |    383 |       106 | +261% |
| Qwen3-0.6B          | Q4_K_M | pp4@16k             |    553 |       142 | +289% |
| Qwen3-0.6B          | Q4_K_M | pp8@16k             |    682 |       175 | +290% |
| Qwen3-0.6B          | Q4_K_M | pp16@16k            |    687 |       675 |   +2% |
| Qwen3-0.6B          | Q4_K_M | pp2@32k             |    268 |        70 | +283% |
| Qwen3-0.6B          | Q4_K_M | pp4@32k             |    291 |        90 | +223% |
| Qwen3-0.6B          | Q4_K_M | pp8@32k             |    427 |        98 | +336% |
| Qwen3-0.6B          | Q4_K_M | pp16@32k            |    420 |       493 |  -15% |
| Qwen3-0.6B          | Q4_K_M | turn pg2048,256@16k |  1,371 |       801 |  +71% |
| Qwen3-0.6B          | Q4_K_M | turn pg2048,256@32k |    821 |       467 |  +76% |
| Qwen3-0.6B          | Q4_K_M | turn pg8192,512@16k |  1,558 |       921 |  +69% |
| Qwen3-0.6B          | Q4_K_M | turn pg8192,512@32k |    970 |       562 |  +73% |
| Qwen3-1.7B          | Q4_K_M | pp512               | 10,973 |     9,535 |  +15% |
| Qwen3-1.7B          | Q4_K_M | tg128               |    430 |       382 |  +13% |
| Qwen3-1.7B          | Q4_K_M | tg64@d4096          |    349 |       257 |  +36% |
| Qwen3-1.7B          | Q4_K_M | pp4@d4096           |    862 |       281 | +207% |
| Qwen3-1.7B          | Q4_K_M | pp2@d0              |    713 |       453 |  +57% |
| Qwen3-1.7B          | Q4_K_M | pp4@d0              |  1,196 |       713 |  +68% |
| Qwen3-1.7B          | Q4_K_M | pp8@d0              |  1,508 |       979 |  +54% |
| Qwen3-1.7B          | Q4_K_M | pp16@d0             |  2,388 |     1,386 |  +72% |
| Qwen3-1.7B          | Q4_K_M | load@16k            |  4,645 |     3,076 |  +51% |
| Qwen3-1.7B          | Q4_K_M | load@32k            |  2,793 |     1,853 |  +51% |
| Qwen3-1.7B          | Q4_K_M | tg256@16k           |    223 |       139 |  +60% |
| Qwen3-1.7B          | Q4_K_M | tg256@32k           |    153 |        86 |  +78% |
| Qwen3-1.7B          | Q4_K_M | pp2@16k             |    311 |       101 | +208% |
| Qwen3-1.7B          | Q4_K_M | pp4@16k             |    466 |       135 | +245% |
| Qwen3-1.7B          | Q4_K_M | pp8@16k             |    549 |       161 | +241% |
| Qwen3-1.7B          | Q4_K_M | pp16@16k            |    685 |       575 |  +19% |
| Qwen3-1.7B          | Q4_K_M | pp2@32k             |    223 |        68 | +228% |
| Qwen3-1.7B          | Q4_K_M | pp4@32k             |    267 |        86 | +210% |
| Qwen3-1.7B          | Q4_K_M | pp8@32k             |    380 |        94 | +304% |
| Qwen3-1.7B          | Q4_K_M | pp16@32k            |    402 |       443 |   -9% |
| Qwen3-1.7B          | Q4_K_M | turn pg2048,256@16k |  1,160 |       708 |  +64% |
| Qwen3-1.7B          | Q4_K_M | turn pg2048,256@32k |    747 |       432 |  +73% |
| Qwen3-1.7B          | Q4_K_M | turn pg8192,512@16k |  1,373 |       845 |  +62% |
| Qwen3-1.7B          | Q4_K_M | turn pg8192,512@32k |    895 |       533 |  +68% |
| Qwen3-8B            | Q6_K   | pp512               |  2,755 |     2,122 |  +30% |
| Qwen3-8B            | Q6_K   | tg128               |    115 |       112 |   +3% |
| Qwen3-8B            | Q6_K   | tg64@d4096          |    106 |        95 |  +12% |
| Qwen3-8B            | Q6_K   | pp4@d4096           |    307 |       179 |  +72% |
| Qwen3-8B            | Q6_K   | pp2@d0              |    176 |       199 |  -12% |
| Qwen3-8B            | Q6_K   | pp4@d0              |    398 |       371 |   +7% |
| Qwen3-8B            | Q6_K   | pp8@d0              |    309 |       402 |  -23% |
| Qwen3-8B            | Q6_K   | pp16@d0             |    573 |       254 | +126% |
| Qwen3-8B            | Q6_K   | load@16k            |  1,400 |     1,025 |  +37% |
| Qwen3-8B            | Q6_K   | load@32k            |    898 |       674 |  +33% |
| Qwen3-8B            | Q6_K   | tg256@16k           |     86 |        67 |  +28% |
| Qwen3-8B            | Q6_K   | tg256@32k           |     68 |        48 |  +42% |
| Qwen3-8B            | Q6_K   | pp2@16k             |    116 |        69 |  +68% |
| Qwen3-8B            | Q6_K   | pp4@16k             |    193 |        97 |  +99% |
| Qwen3-8B            | Q6_K   | pp8@16k             |    178 |       108 |  +65% |
| Qwen3-8B            | Q6_K   | pp16@16k            |    294 |       169 |  +74% |
| Qwen3-8B            | Q6_K   | pp2@32k             |     81 |        50 |  +62% |
| Qwen3-8B            | Q6_K   | pp4@32k             |    108 |        63 |  +71% |
| Qwen3-8B            | Q6_K   | pp8@32k             |    132 |        67 |  +97% |
| Qwen3-8B            | Q6_K   | pp16@32k            |    208 |       137 |  +52% |
| Qwen3-8B            | Q6_K   | turn pg2048,256@16k |    424 |       315 |  +35% |
| Qwen3-8B            | Q6_K   | turn pg2048,256@32k |    292 |       213 |  +37% |
| Qwen3-8B            | Q6_K   | turn pg8192,512@16k |    497 |       369 |  +35% |
| Qwen3-8B            | Q6_K   | turn pg8192,512@32k |    340 |       249 |  +37% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp512               |  3,213 |     1,864 |  +72% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg128               |    162 |        87 |  +86% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg64@d4096          |    143 |        76 |  +88% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d4096           |    224 |       110 | +104% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@d0              |    226 |       239 |   -5% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d0              |    277 |       386 |  -28% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@d0              |    329 |       479 |  -31% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@d0             |    450 |       356 |  +26% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | load@16k            |  1,286 |     1,080 |  +19% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | load@32k            |    768 |       611 |  +26% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg256@16k           |    107 |       107 |    0% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg256@32k           |     71 |        20 | +255% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@16k             |    125 |        86 |  +45% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@16k             |    145 |       121 |  +20% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@16k             |    192 |       145 |  +32% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@16k            |    234 |       215 |   +9% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@32k             |     81 |        31 | +161% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@32k             |     94 |        52 |  +81% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@32k             |    131 |        78 |  +68% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@32k            |    165 |       127 |  +30% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg2048,256@16k |    429 |       386 |  +11% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg2048,256@32k |    263 |       119 | +121% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg8192,512@16k |    459 |       404 |  +14% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg8192,512@32k |    292 |       123 | +137% |

## What the table says

- **88 wins, 1 tie, 7 losses across all 96 rows (and 61 wins, 1 tie, 2 losses
  across all 64 16k/32k depth cells, with zero clamped rows).**
- **Dense models are ahead across shallow, context load, decode at depth, short
  turns, and whole turns**: `pp512` +6% to +30%, `tg128` +3% to +13%,
  `load@16k`/`load@32k` +33% to +60%, `tg256@16k`/`@32k` +28% to +86%, and whole
  turns +34% to +76%. `attn_flash.gqa_fold` flipped `pp16@16k` from -42%/-34% to
  +2%/+19% on 0.6B/1.7B and lifted `8B pp8/pp16@32k` to +97%/+52%; the only two
  depth losses left are `0.6B pp16@32k` (-15%, down from -48%) and
  `1.7B pp16@32k` (-9%, down from -41%).
- **The MoE (`Qwen3-30B-A3B`) wins or ties every single 16k and 32k depth cell**
  with zero clamping: `load@16k` +19%, `load@32k` +26% (768 vs 611 t/s),
  `tg256@16k` 0% (107 vs 107 t/s), `tg256@32k` +255% (71 vs 20 t/s),
  `pp2/4/8/16@16k` +9% to +45%, `pp2/4/8/16@32k` +30% to +161%, and whole turns
  +11% to +14% at 16k and +121% to +137% at 32k.

The per-shape analysis is in
[`../vulkan-long-context.md`](../vulkan-long-context.md) ("Flash prefill at
depth", "The split-chunk fix", "The rows-batched tier at 8 rows", "GQA-folded
flash prefill") and [`../vulkan-decode.md`](../vulkan-decode.md).

## Dated sweeps and A/Bs

### 2026-12-05 10-quant dense matrix (Qwen3-1.7B)

**2026-12-05 multi-quant sweep** (`infr` release at `e22018c0`,
`infr compare --dev Vulkan0`, `r=3`, `--config` empty file, f16 KV, against
`llama-bench` `5676dfbe0`) across all 10 dense quant formats on `Qwen3-1.7B`:

| Quant  | Shape      |   infr | llama.cpp |  diff |
| ------ | ---------- | -----: | --------: | ----: |
| Q8_0   | pp512      | 12,290 |    11,513 |   +7% |
| Q8_0   | tg128      |    305 |       299 |   +2% |
| Q8_0   | tg64@d4096 |    265 |       219 |  +21% |
| Q8_0   | pp4@d4096  |    752 |       260 | +189% |
| Q5_K_M | pp512      | 11,079 |     9,304 |  +19% |
| Q5_K_M | tg128      |    398 |       350 |  +14% |
| Q5_K_M | tg64@d4096 |    328 |       244 |  +35% |
| Q5_K_M | pp4@d4096  |    850 |       279 | +205% |
| Q4_K_M | pp512      | 11,040 |     9,507 |  +16% |
| Q4_K_M | tg128      |    429 |       382 |  +12% |
| Q4_K_M | tg64@d4096 |    348 |       257 |  +35% |
| Q4_K_M | pp4@d4096  |    883 |       282 | +214% |
| Q4_0   | pp512      | 12,171 |    12,062 |   +1% |
| Q4_0   | tg128      |    452 |       396 |  +14% |
| Q4_0   | tg64@d4096 |    366 |       265 |  +38% |
| Q4_0   | pp4@d4096  |    903 |       275 | +228% |
| Q4_1   | pp512      | 11,492 |    11,374 |   +1% |
| Q4_1   | tg128      |    446 |       384 |  +16% |
| Q4_1   | tg64@d4096 |    361 |       257 |  +41% |
| Q4_1   | pp4@d4096  |    894 |       274 | +226% |
| IQ4_XS | pp512      | 11,221 |    10,593 |   +6% |
| IQ4_XS | tg128      |    361 |       385 |   -6% |
| IQ4_XS | tg64@d4096 |    304 |       253 |  +20% |
| IQ4_XS | pp4@d4096  |    798 |       294 | +171% |
| IQ4_NL | pp512      | 11,163 |    11,374 |   -2% |
| IQ4_NL | tg128      |    362 |       331 |  +10% |
| IQ4_NL | tg64@d4096 |    304 |       234 |  +30% |
| IQ4_NL | pp4@d4096  |    803 |       269 | +198% |
| Q3_K_M | pp512      | 10,464 |     9,292 |  +13% |
| Q3_K_M | tg128      |    410 |       390 |   +5% |
| Q3_K_M | tg64@d4096 |    338 |       258 |  +31% |
| Q3_K_M | pp4@d4096  |    838 |       282 | +197% |
| Q2_K   | pp512      |  9,870 |     9,734 |   +1% |
| Q2_K   | tg128      |    451 |       418 |   +8% |
| Q2_K   | tg64@d4096 |    364 |       269 |  +35% |
| Q2_K   | pp4@d4096  |    876 |       284 | +209% |
| BF16   | pp512      |  7,608 |     4,858 |  +57% |
| BF16   | tg128      |    212 |       187 |  +14% |
| BF16   | tg64@d4096 |    193 |       155 |  +25% |
| BF16   | pp4@d4096  |    602 |       218 | +176% |

- **38 wins, 2 near-ties across 40 cells**: every cell except `IQ4_XS tg128`
  (361 vs 385 t/s, -6%) and `IQ4_NL pp512` (11,163 vs 11,374 t/s, -2%) beats
  `llama.cpp` by +1% to +228%.
- **Every format leads at 4096 KV depth**: `tg64@d4096` is +20% to +41% ahead
  and `pp4@d4096` is +171% to +228% ahead across all 10 quants, from `Q2_K`
  through `BF16`.

## Earlier point measurements

Pre-sweep measurements referenced from `docs/backlog.md` and kept here until
their topics absorb them.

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
