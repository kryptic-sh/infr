# RX 7900 XTX (RDNA3, 24 GB) — AMD Windows driver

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

**2026-12-04 sweep** (`infr` release at `85955f54`, with
`amd-proprietary-rdna3-flash-row-own` active, `tune:0a192087`, `--config` empty
file, f16 KV). **Shallow rows** (`pp512`, `tg128`, `tg64@d4096`, `pp4@d4096`)
are `infr compare --sweep --dev Vulkan0` (`r=3`). **Depth rows** (`@16k`/`@32k`,
`load`, `pp2/4/8/16@d0`, and `turn` rows) are
`infr compare --dev Vulkan0 --ctx 16384 --ctx 32768 --reps 1` (exact depths
16384 and 32768). On `Qwen3-30B-A3B` at 32k, the AMD Windows driver reports 3.01
GiB free VRAM after the 17.3 GiB weights are resident, so `infr`'s measured
context clamp caps f16 KV at 28,928 tokens rather than spilling to host RAM
(marked `clamped` below; `llama-bench` spills to host RAM and drops to 12 t/s at
`tg256@32k`).

| Model               | Quant  | Shape               |    infr | llama.cpp |  diff |
| ------------------- | ------ | ------------------- | ------: | --------: | ----: |
| Qwen3-0.6B          | Q4_K_M | pp512               |  23,463 |    20,267 |  +16% |
| Qwen3-0.6B          | Q4_K_M | tg128               |     623 |       586 |   +6% |
| Qwen3-0.6B          | Q4_K_M | tg64@d4096          |     478 |       329 |  +45% |
| Qwen3-0.6B          | Q4_K_M | pp4@d4096           |   1,191 |       317 | +276% |
| Qwen3-0.6B          | Q4_K_M | pp2@d0              |   1,145 |       595 |  +92% |
| Qwen3-0.6B          | Q4_K_M | pp4@d0              |   1,711 |     1,003 |  +71% |
| Qwen3-0.6B          | Q4_K_M | pp8@d0              |   3,260 |     1,665 |  +96% |
| Qwen3-0.6B          | Q4_K_M | pp16@d0             |   2,984 |     2,099 |  +42% |
| Qwen3-0.6B          | Q4_K_M | load@16k            |   5,227 |     3,644 |  +43% |
| Qwen3-0.6B          | Q4_K_M | load@32k            |   2,811 |     2,027 |  +39% |
| Qwen3-0.6B          | Q4_K_M | tg256@16k           |     263 |       160 |  +64% |
| Qwen3-0.6B          | Q4_K_M | tg256@32k           |     166 |        92 |  +80% |
| Qwen3-0.6B          | Q4_K_M | pp2@16k             |     452 |       101 | +348% |
| Qwen3-0.6B          | Q4_K_M | pp4@16k             |     597 |       140 | +326% |
| Qwen3-0.6B          | Q4_K_M | pp8@16k             |     250 |       172 |  +45% |
| Qwen3-0.6B          | Q4_K_M | pp16@16k            |     401 |       689 |  -42% |
| Qwen3-0.6B          | Q4_K_M | pp2@32k             |     268 |        71 | +277% |
| Qwen3-0.6B          | Q4_K_M | pp4@32k             |     237 |        88 | +169% |
| Qwen3-0.6B          | Q4_K_M | pp8@32k             |     116 |        99 |  +17% |
| Qwen3-0.6B          | Q4_K_M | pp16@32k            |     254 |       484 |  -48% |
| Qwen3-0.6B          | Q4_K_M | turn pg2048,256@16k |   1,298 |       800 |  +62% |
| Qwen3-0.6B          | Q4_K_M | turn pg2048,256@32k |     771 |       466 |  +65% |
| Qwen3-0.6B          | Q4_K_M | turn pg8192,512@16k |   1,448 |       921 |  +57% |
| Qwen3-0.6B          | Q4_K_M | turn pg8192,512@32k |     890 |       563 |  +58% |
| Qwen3-1.7B          | Q4_K_M | pp512               |  11,291 |     9,425 |  +20% |
| Qwen3-1.7B          | Q4_K_M | tg128               |     428 |       380 |  +13% |
| Qwen3-1.7B          | Q4_K_M | tg64@d4096          |     349 |       258 |  +35% |
| Qwen3-1.7B          | Q4_K_M | pp4@d4096           |     874 |       280 | +212% |
| Qwen3-1.7B          | Q4_K_M | pp2@d0              |     741 |       451 |  +64% |
| Qwen3-1.7B          | Q4_K_M | pp4@d0              |   1,015 |       748 |  +36% |
| Qwen3-1.7B          | Q4_K_M | pp8@d0              |   1,515 |       949 |  +60% |
| Qwen3-1.7B          | Q4_K_M | pp16@d0             |   2,588 |     1,327 |  +95% |
| Qwen3-1.7B          | Q4_K_M | load@16k            |   4,195 |     3,068 |  +37% |
| Qwen3-1.7B          | Q4_K_M | load@32k            |   2,488 |     1,852 |  +34% |
| Qwen3-1.7B          | Q4_K_M | tg256@16k           |     224 |       138 |  +62% |
| Qwen3-1.7B          | Q4_K_M | tg256@32k           |     153 |        85 |  +80% |
| Qwen3-1.7B          | Q4_K_M | pp2@16k             |     273 |        95 | +187% |
| Qwen3-1.7B          | Q4_K_M | pp4@16k             |     423 |       131 | +223% |
| Qwen3-1.7B          | Q4_K_M | pp8@16k             |     198 |       161 |  +23% |
| Qwen3-1.7B          | Q4_K_M | pp16@16k            |     383 |       579 |  -34% |
| Qwen3-1.7B          | Q4_K_M | pp2@32k             |     184 |        65 | +183% |
| Qwen3-1.7B          | Q4_K_M | pp4@32k             |     237 |        85 | +179% |
| Qwen3-1.7B          | Q4_K_M | pp8@32k             |     108 |        93 |  +16% |
| Qwen3-1.7B          | Q4_K_M | pp16@32k            |     250 |       424 |  -41% |
| Qwen3-1.7B          | Q4_K_M | turn pg2048,256@16k |   1,108 |       706 |  +57% |
| Qwen3-1.7B          | Q4_K_M | turn pg2048,256@32k |     699 |       435 |  +61% |
| Qwen3-1.7B          | Q4_K_M | turn pg8192,512@16k |   1,280 |       830 |  +54% |
| Qwen3-1.7B          | Q4_K_M | turn pg8192,512@32k |     803 |       524 |  +53% |
| Qwen3-8B            | Q6_K   | pp512               |   2,743 |     2,119 |  +29% |
| Qwen3-8B            | Q6_K   | tg128               |     112 |       111 |   +1% |
| Qwen3-8B            | Q6_K   | tg64@d4096          |     105 |        95 |  +11% |
| Qwen3-8B            | Q6_K   | pp4@d4096           |     308 |       178 |  +73% |
| Qwen3-8B            | Q6_K   | pp2@d0              |     177 |       196 |  -10% |
| Qwen3-8B            | Q6_K   | pp4@d0              |     396 |       370 |   +7% |
| Qwen3-8B            | Q6_K   | pp8@d0              |     311 |       398 |  -22% |
| Qwen3-8B            | Q6_K   | pp16@d0             |     574 |       251 | +129% |
| Qwen3-8B            | Q6_K   | load@16k            |   1,332 |     1,019 |  +31% |
| Qwen3-8B            | Q6_K   | load@32k            |     872 |       665 |  +31% |
| Qwen3-8B            | Q6_K   | tg256@16k           |      82 |        65 |  +26% |
| Qwen3-8B            | Q6_K   | tg256@32k           |      66 |        47 |  +40% |
| Qwen3-8B            | Q6_K   | pp2@16k             |     114 |        70 |  +63% |
| Qwen3-8B            | Q6_K   | pp4@16k             |     194 |        93 | +109% |
| Qwen3-8B            | Q6_K   | pp8@16k             |      92 |       108 |  -15% |
| Qwen3-8B            | Q6_K   | pp16@16k            |     178 |       168 |   +6% |
| Qwen3-8B            | Q6_K   | pp2@32k             |      78 |        50 |  +56% |
| Qwen3-8B            | Q6_K   | pp4@32k             |     108 |        61 |  +77% |
| Qwen3-8B            | Q6_K   | pp8@32k             |      53 |        66 |  -20% |
| Qwen3-8B            | Q6_K   | pp16@32k            |     103 |       135 |  -24% |
| Qwen3-8B            | Q6_K   | turn pg2048,256@16k |     405 |       307 |  +32% |
| Qwen3-8B            | Q6_K   | turn pg2048,256@32k |     288 |       213 |  +35% |
| Qwen3-8B            | Q6_K   | turn pg8192,512@16k |     488 |       368 |  +33% |
| Qwen3-8B            | Q6_K   | turn pg8192,512@32k |     336 |       247 |  +36% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp512               |   3,208 |     3,759 |  -15% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg128               |     162 |       202 |  -20% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg64@d4096          |     142 |       153 |   -7% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d4096           |     230 |       206 |  +12% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@d0              |     223 |       253 |  -12% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d0              |     281 |       389 |  -28% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@d0              |     330 |       480 |  -31% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@d0             |     462 |       357 |  +29% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | load@16k            |   1,269 |     1,031 |  +23% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | load@32k            | clamped |       601 |     — |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg256@16k           |     107 |        35 | +206% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg256@32k           | clamped |        12 |     — |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@16k             |     122 |        49 | +149% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@16k             |     145 |        81 |  +79% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@16k             |     196 |       121 |  +62% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@16k            |     143 |       187 |  -24% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@32k             | clamped |        13 |     — |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@32k             | clamped |        26 |     — |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@32k             | clamped |        45 |     — |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@32k            | clamped |        80 |     — |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg2048,256@16k |     439 |       179 | +145% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg2048,256@32k | clamped |        80 |     — |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg8192,512@16k |     465 |       213 | +118% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg8192,512@32k | clamped |        97 |     — |

## What the table says

- **Dense models are ahead across shallow, context load, decode at depth, and
  whole turns**: `pp512` +16% to +29%, `tg128` +1% to +13%,
  `load@16k`/`load@32k` +31% to +43%, `tg256@16k`/`@32k` +26% to +80%, and whole
  turns +32% to +65%.
- **Short suffixes at 16 rows at depth are the clear dense-model gap**:
  `pp16@16k` and `pp16@32k` sit at -48% to -34% on 0.6B and 1.7B and -24% at 32k
  on 8B, and `pp8@16k`/`@32k` on 8B sit at -20% to -15%, whereas `pp2` and `pp4`
  at depth are +56% to +348% ahead. On this driver's 32 KB compute shared
  memory, the flash tier runs the 32-row tile (`attn_flash_own_bm32`), so 8–16
  rows pad heavily; plan 27 S5 (`B-PLAN27-S5-GQA-FOLD`) targets these cells.
- **The MoE is behind shallow (`pp512` -15%, `tg128` -20%, `pp2/4/8@d0` -31% to
  -12%), and well ahead at 16k depth**: `load@16k` +23%, `tg256@16k` +206% (107
  vs 35 t/s), `pp2/4/8@16k` +62% to +149%, and whole turns at 16k +118% to +145%
  (`pp16@16k` is -24%). At 32k, Windows WDDM leaves 3.01 GiB free VRAM after the
  17.3 GiB weights load, so `infr` clamps f16 KV to 28,928 tokens instead of
  spilling to host RAM.

The per-shape analysis is in
[`../vulkan-long-context.md`](../vulkan-long-context.md) ("Flash prefill at
depth", "The split-chunk fix", "The rows-batched tier at 8 rows") and
[`../vulkan-decode.md`](../vulkan-decode.md).

## Post-sweep point measurements (pending next full sweep)

Three slices landed after the `85955f54` sweep above; these point measurements
(same device, AMD Windows driver 2.0.353, `INFR_DEV=Vulkan0`, empty config) are
recorded here until the next full 96-row sweep replaces the table above:

- **`attn_flash.sg_rows` (`bc93421d`, `amd-proprietary-rdna3-flash-sg-rows`)** —
  3-round ABBAAB vs `attn_flash_own_bm32` (`85955f54`): `Qwen3-1.7B pp512@16k`
  2,347 → 2,734 t/s (+17%), `pp512@32k` 1,288 → 1,521 t/s (+18%),
  `Qwen3-8B pp512@16k` 1,354 → 1,490 t/s (+10%), `pp512@32k` 834 → 903 t/s
  (+8%), `pp32000` 886 → 911 t/s (+3%), `pp8@32k` 53 → 68 t/s (+27%), `pp16@32k`
  105 → 132 t/s (+25%).
- **Windows WDDM 85% `budget_ceiling` + 2% pre-load overhead (`14c49034`)** —
  `Qwen3-30B-A3B Q4_K_M` at 32k no longer clamps (`ctx=32784`, 48/48 experts
  paged cleanly; 16k stays 100% resident at `ubatch 512`, `load@16k` 1,278 t/s):
  `load@32k` **767 t/s** (vs `llama-bench` 491 t/s in the sweep above, +56%) and
  `tg64@d32768` **70 t/s** (vs `llama-bench` 18 t/s at `tg256@32k`).
- **`attn_flash.gqa_fold` (`amd-proprietary-rdna3-flash-gqa-fold`)** — 3-round
  ABBAAB vs unfolded `attn_flash_sg` on all flash-admitted cells
  (`rows * nkv >= 64`, zero regressions, `8B pp32000` flat at 911 → 912 t/s):

| Model               | Quant  | Shape    | unfolded | `gqa_fold` |  diff |
| ------------------- | ------ | -------- | -------: | ---------: | ----: |
| Qwen3-0.6B          | Q4_K_M | pp8@16k  |    219.3 |      658.8 | +200% |
| Qwen3-0.6B          | Q4_K_M | pp16@16k |    414.6 |      712.9 |  +72% |
| Qwen3-0.6B          | Q4_K_M | pp8@32k  |    115.5 |      418.3 | +262% |
| Qwen3-0.6B          | Q4_K_M | pp16@32k |    229.2 |      418.7 |  +83% |
| Qwen3-1.7B          | Q4_K_M | pp8@16k  |    198.9 |      550.8 | +177% |
| Qwen3-1.7B          | Q4_K_M | pp16@16k |    381.1 |      687.9 |  +81% |
| Qwen3-1.7B          | Q4_K_M | pp8@32k  |    109.3 |      373.8 | +242% |
| Qwen3-1.7B          | Q4_K_M | pp16@32k |    213.2 |      402.6 |  +89% |
| Qwen3-8B            | Q6_K   | pp8@32k  |     67.7 |      131.7 |  +95% |
| Qwen3-8B            | Q6_K   | pp16@32k |    132.2 |      206.9 |  +57% |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@16k |    170.3 |      234.3 |  +38% |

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
