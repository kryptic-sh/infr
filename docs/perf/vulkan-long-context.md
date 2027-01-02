# Vulkan at depth against llama.cpp (2026-12-01)

[`long-context-priority`](../backlog/long-context-priority.md) step 1
([`deep-context-model-matrix`](../backlog/deep-context-model-matrix.md)):
prefill and decode at depth against llama.cpp on the same GGUF and device, and a
per-op profile at depth. Measurement only, except the sections that record
kernel changes: "Flash prefill at depth: what limits the kernel", and the three
fixes of 2026-12-03 at the end. The decode half — grouped decode attention and
the cache-aware ladder — is [`vulkan-decode.md`](vulkan-decode.md).

## Setup

- **Devices.**
  - RX 9060 XT (RDNA4, 32 CUs, 16 GB) as Vulkan0.
  - Under Mesa 25.3.5 RADV, Arch Linux.
  - The Ryzen 5 7600's Raphael iGPU as Vulkan1, for Qwen3-1.7B only ("Raphael
    iGPU" below).
- **Builds.**
  - infr: a release build at `cf9a274b`.
  - llama.cpp: `llama-bench` built with Vulkan at `db11654`.
- **Models.** All Q4_K_M from the HF cache:
  - Qwen3-1.7B;
  - Qwen3-8B;
  - gemma-3-4b-it;
  - ERNIE-4.5-21B-A3B-PT (13.3 GB). It fits whole in 16 GB at d0 and d8192. At
    d32768 infr pages its experts (`MoE pager: 28/28 expert layers PAGED` in the
    logs; `native_idm_*_paged` and 1201 `copy_buffer` dispatches in the prefill
    profile, 1908 in the decode one), while llama.cpp keeps the whole model and
    its KV on the card. That, and the decode workload below, made the table's
    ERNIE rows not like for like. Both are fixed on `main`, and ERNIE was
    re-measured: see "ERNIE re-measured" below.
  - Qwen3-30B-A3B (18.6 GB) does not fit.
- **Commands.** Each tool ran with its own defaults:
  - infr: its adaptive ubatch, 1024 here; f16 KV; flash attention where the
    device takes it. Prefill and decode ran separately, because `infr bench`
    with both `-p` and `-n` reports only decode:
    - `infr --config <empty file> bench --dev VulkanN MODEL -p 512 -n 0 -d D -r 3`
    - `infr --config <empty file> bench --dev VulkanN MODEL -p 0 -n 64 -d D -r 3`
  - llama.cpp: ubatch 512, f16 KV, `-fa` auto:
    `llama-bench -m GGUF -dev VulkanN -ngl 99 -p 512 -n 64 -d D -r 3`.
- **Workload.** Both tools prefill, and fill the depth, with random ids. Decode
  differs: `llama-bench` feeds random ids, while `infr bench` at this build
  decodes the model's own tokens. For the dense models that is the same work,
  since the token ids do not change what a decode step computes. For ERNIE, an
  MoE, the ids pick the experts, so its tg figures are not like for like at any
  depth. `infr bench` has since decoded random ids by default (its `llama-bench`
  workload, `docs/perf/benchmarking.md`, "Workloads"), which makes them
  comparable; ERNIE's tg rows here predate that.
- **Rounds.**
  - Three rounds on the 9060 XT, with the tool order flipped each round.
  - Each cell below is the mean of the three rounds' 3-rep averages, in t/s,
    with the range across rounds.
  - Nothing else ran on the machine; runs were serialized by hand, with no
    `agent-lock` on this box. Clocks and temperatures were not recorded; the
    card reached its 91 °C limit at d32768 on Mesa 25.3.5 (the measurement
    behind `radv-rdna4-flash-bm32`, `CHANGELOG.md` 0.4.0).

## RX 9060 XT

| Model               | Depth | pp512 infr             | pp512 llama.cpp        | infr/llama | tg64 infr           | tg64 llama.cpp      | infr/llama |
| ------------------- | ----- | ---------------------- | ---------------------- | ---------- | ------------------- | ------------------- | ---------- |
| Qwen3-1.7B          | 0     | 7754.1 (6481.9–8415.3) | 6267.6 (6152.2–6492.7) | +23.7%     | 210.1 (205.6–212.7) | 196.7 (195.9–197.8) | +6.8%      |
| Qwen3-1.7B          | 8192  | 3760.5 (3745.1–3790.4) | 5729.3 (4913.6–6140.9) | −34.4%     | 130.1 (130.0–130.3) | 126.5 (125.7–127.0) | +2.8%      |
| Qwen3-1.7B          | 32768 | 1384.2 (1383.1–1386.3) | 3021.4 (3007.1–3034.4) | −54.2%     | 58.3 (58.2–58.3)    | 59.5 (59.5–59.5)    | −2.1%      |
| Qwen3-8B            | 0     | 1872.4 (1859.1–1880.1) | 2264.1 (2262.8–2266.3) | −17.3%     | 60.9 (60.9–60.9)    | 60.3 (60.2–60.3)    | +1.1%      |
| Qwen3-8B            | 8192  | 1077.6 (1077.1–1078.0) | 1660.4 (1565.9–1707.8) | −35.1%     | 48.6 (48.6–48.6)    | 48.8 (48.8–48.9)    | −0.5%      |
| Qwen3-8B            | 32768 | 475.4 (475.3–475.6)    | 987.8 (985.3–990.2)    | −51.9%     | 20.8 (20.8–20.8)    | 31.3 (31.2–31.3)    | −33.5%     |
| gemma-3-4b-it       | 0     | 3548.4 (3209.6–3744.1) | 4132.6 (4127.6–4139.7) | −14.1%     | 100.3 (100.1–100.4) | 99.8 (99.6–100.1)   | +0.5%      |
| gemma-3-4b-it       | 8192  | 2480.6 (2478.2–2483.1) | 3937.5 (3929.9–3949.6) | −37.0%     | 91.9 (91.9–92.0)    | 90.8 (90.7–90.8)    | +1.3%      |
| gemma-3-4b-it       | 32768 | 1772.8 (1772.2–1773.4) | 3414.5 (3370.3–3439.9) | −48.1%     | 79.8 (79.8–79.8)    | 78.8 (78.7–78.9)    | +1.3%      |
| gemma-3-4b-it       | 65536 | 1246.3 (1245.0–1247.8) | 2715.3 (2242.4–2967.2) | −54.1%     | 67.2 (67.2–67.2)    | 66.9 (66.8–66.9)    | +0.5%      |
| ERNIE-4.5-21B-A3B † | 0     | 2003.2 (1981.3–2015.8) | 2450.7 (2320.2–2625.8) | −18.3%     | 96.9 (96.9–96.9)    | 106.7 (106.4–106.9) | −9.2%      |
| ERNIE-4.5-21B-A3B † | 8192  | 1503.2 (1501.3–1504.2) | 2188.9 (2186.2–2193.2) | −31.3%     | 78.3 (78.3–78.3)    | 91.2 (91.1–91.3)    | −14.1%     |
| ERNIE-4.5-21B-A3B † | 32768 | 787.8 (787.8–787.9)    | 1330.7 (1329.3–1331.5) | −40.8%     | 36.3 (36.3–36.3)    | 34.9 (34.8–35.0)    | +4.0%      |

† Superseded: not like for like at `cf9a274b`; see "ERNIE re-measured" below.

gemma-3-4b-it at d65536 ran two reps a round instead of three. In every cell the
infr/llama sign held in all three rounds, except Qwen3-1.7B pp512 at d0, where
infr was ahead in two rounds of three.

Round 1 read low in a few cells:

- **Qwen3-1.7B at d0:** infr's round 1 was 6482 t/s against about 8400 in the
  next two.
- **llama.cpp's round 1:** 4914 against about 6137 on Qwen3-1.7B at d8192, and
  2242 against about 2950 on gemma at d65536.

Without those llama.cpp rounds, the d8192 cell reads −38.7% and the d65536 cell
−57.8%. infr's d0 pp512 reps also spread 10 to 30% within a run on Qwen3-8B,
gemma and ERNIE (under 8% on Qwen3-1.7B). llama.cpp's Qwen3-1.7B d0 round 1 read
high instead (6493 against about 6155); without it that cell is about +26%.

**Prefill falls behind with depth on every model, decode mostly does not.**

Headline figures are the three dense models; ERNIE's are listed after them.

- **Prefill.**
  - At d0 infr is ahead on Qwen3-1.7B (+23.7%) and behind on Qwen3-8B and
    gemma-3-4b (−17.3% and −14.1%).
  - At d8192 it loses 34 to 37%.
  - At d32768 it loses 48 to 54%.
- **Decode.**
  - Qwen3-1.7B: +6.8% at d0, within 3% deeper.
  - gemma-3-4b: within 1.3% at every depth.
  - Qwen3-8B: level until d32768, where it loses 33.5%.
  - **ERNIE**, re-measured like for like (below): prefill −18.5%, −31.3% and
    −38.7% at d0, d8192 and d32768; decode −9.8%, −15.5% and +30.2%.

### ERNIE re-measured (2026-12-01)

The table's ERNIE rows are from `cf9a274b`. There ERNIE ran paged at d32768, and
decode ran on its own tokens. Both are fixed on `main`:

- `a105c29b` makes default `infr bench` decode random ids, as `llama-bench`
  does.
- `d1b25939` holds back the MoE model's own activation reserve instead of a
  fixed 2 GiB, so ERNIE stays resident at d32768 on 16 GB. No `MoE pager` line
  appears in any log; ubatch is 512 there, and the submit splitter does not arm.

The re-measure used a release build at `440c828e`, with the same commands, three
alternated rounds and `[workload llama-bench]`.

| Depth | pp512 infr             | pp512 llama.cpp        | infr/llama | tg64 infr        | tg64 llama.cpp      | infr/llama |
| ----- | ---------------------- | ---------------------- | ---------- | ---------------- | ------------------- | ---------- |
| 0     | 2044.0 (2008.1–2115.6) | 2507.4 (2279.4–2622.2) | −18.5%     | 96.6 (96.4–96.7) | 107.0 (106.7–107.6) | −9.8%      |
| 8192  | 1503.9 (1497.3–1509.9) | 2188.9 (2185.5–2194.1) | −31.3%     | 77.1 (77.0–77.1) | 91.2 (91.1–91.2)    | −15.5%     |
| 32768 | 812.1 (811.7–812.6)    | 1325.8 (1320.4–1330.8) | −38.7%     | 45.6 (45.5–45.6) | 35.0 (35.0–35.0)    | +30.2%     |

llama.cpp was ahead in every round, except tg64 at d32768, where infr was ahead
in every round. The d32768 rounds were run again after a first attempt failed,
for the reason below.

- **The decode win at d32768 comes from staying resident.** Before the fix, at
  `a105c29b`, it paged there and read 36.4 t/s; the paging mechanism is in
  `docs/internals/disk-streaming.md` §3.8, and the bisect (`c95d6166` to
  `440c828e`) is in `docs/backlog.md` at `62d39ce7`, under "Readings" in what is
  now [`paged-experts-slow-start`](../backlog/paged-experts-slow-start.md).
- **Why the first d32768 attempt failed.** Its tg runs refused at startup in all
  three rounds: the dense weights and KV "exceed the allocatable VRAM" (1.53 to
  2.56 GB). They had started right after the same depth's pp run exited, and the
  card still showed that process's VRAM as used
  (`docs/internals/disk-streaming.md` §3.8 has the mechanism; the readings are
  in `docs/backlog.md` at `62d39ce7`, under the same "Readings"). With every run
  waiting until the card shows under 1 GiB in use, which took at most a second,
  all rounds ran.
- **The random-id decode moved d0 and d8192 little** against the own-token
  figures: −9.8% against −9.2%, and −15.5% against −14.1%.

## Where the time goes (RX 9060 XT)

The command was:

```sh
INFR_PROF_OPS=1 infr --config <empty file> bench --dev Vulkan0 MODEL -p 512 -n 0 -d D -r 1
```

Decode used the same with `-p 0 -n 64` and `INFR_SEAM_NO_REPLAY=1`, so each op
dispatches visibly. Replay off can change decode timing, but at d32768 the
profiled device time matched the timed runs' wall time: 47.8 ms a token on
Qwen3-8B against 48.1 ms timed. So at d32768 the per-op times can be read as
absolute; at d0, where profiled device time runs 5 to 40% above the timed wall
time, only their ranking. Each run was profiled once, at d0 and d32768, at
`cf9a274b`; ERNIE's d32768 profiles are therefore of paged runs. The figures
below are each run's aggregate per-op report: device time, all submits. "Q4_K
GEMM" and "Q4_K GEMV" name the single largest kernel; their `_sk_ag` and `_res`
variants add more (Qwen3-8B d0 decode: 48.6% for the one kernel, 66.1% with its
variants).

| Model             | Phase   | d0: device time, top op                                      | d32768: device time, top ops                                                                                    |
| ----------------- | ------- | ------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| Qwen3-1.7B        | prefill | 69.9 ms; Q4_K GEMM 52.7%, `attn_flash_warp_bm32` 6.9%        | 369.4 ms; `attn_flash_warp_bm32` 85.2% (11.2 ms a layer), Q4_K GEMM 7.9%                                        |
| Qwen3-8B          | prefill | 293.1 ms; Q4_K GEMM 62.0%, `attn_flash_warp_bm32` 4.2%       | 1.07 s; `attn_flash_warp_bm32` 76.0% (22.6 ms a layer), Q4_K GEMM 14.5%                                         |
| gemma-3-4b-it     | prefill | 153.3 ms; Q4_K GEMM 54.7%                                    | 287.3 ms; Q4_K GEMM 21.6%, `attn_partial_bda` 21.5% (window layers), `attn_qk_warp` 21.0%, `attn_pv_warp` 12.7% |
| ERNIE-4.5-21B-A3B | prefill | 281.3 ms; `expert_gateup` 40.5%, `expert_down` 25.4%         | 661.9 ms; `attn_flash_warp_bm32` 62.6% (14.8 ms a layer), `expert_gateup` 13.5%                                 |
| Qwen3-1.7B        | decode  | 427.5 ms for 64 tokens; Q4_K GEMV 34.7%, `attn_kv_bda` 18.3% | 1.11 s; `attn_decode` 72.2% (448 µs a layer per token)                                                          |
| Qwen3-8B          | decode  | 1.10 s; Q4_K GEMV 48.6%                                      | 3.06 s; `attn_decode` 65.2% (865 µs a layer per token)                                                          |
| gemma-3-4b-it     | decode  | 746.2 ms; Q4_K GEMV 49.4%                                    | 828.4 ms; Q4_K GEMV 44.2%, `attn_decode_hd256` 16.9% (global layers)                                            |
| ERNIE-4.5-21B-A3B | decode  | 724.0 ms; `native_idm_q4k` 30.3%                             | 1.78 s; `attn_decode` 42.5% (421 µs a layer per token)                                                          |

What the profiles say, step 2's inputs
([`long-context-priority`](../backlog/long-context-priority.md) and
[`long-context-prefill-audit`](../backlog/long-context-prefill-audit.md)):

1. **The prefill gap at depth is the coopmat flash kernel.**
   - On Qwen3-1.7B at d32768, `attn_flash_warp_bm32` alone takes 315 ms of the
     forward's 369 ms. llama.cpp's whole pp512 at that depth takes 169 ms (3021
     t/s).
   - By `4 · rows · kv · hd · nh`, the kernel runs at about 12 TFLOP/s on the
     9060 XT (12.2 on Qwen3-8B). llama.cpp's whole forward being 169 ms puts its
     attention at least 1.9 times faster. It is about 2.7 to 3.6 times faster if
     llama.cpp's non-attention time there is like infr's (54 ms) or like its own
     d0 forward (82 ms), an estimate.
   - The 32-row tile is a measured choice, not a fallback: the
     `radv-rdna4-flash-bm32` tuning row took it as 6.5 to 10% faster than the
     64-row tile at depth
     ([`radv-rdna4-flash-gap`](../backlog/radv-rdna4-flash-gap.md)), on Mesa
     25.3.5. Re-measured on Mesa 26.3.1 (2026-12-07) it held: pp512 4373.74 →
     4609.31 t/s at d8192 (+5.4%) and 1730.69 → 1860.76 at d32768 (+7.5%)
     ([`devices/rx9060xt-radv.md`](devices/rx9060xt-radv.md)).
   - So the lever is not the tile choice. It is inside the kernel or in how RADV
     compiles it: the same source takes about 40% longer per dispatch under RADV
     than under the AMD Windows driver
     ([`radv-rdna4-flash-gap`](../backlog/radv-rdna4-flash-gap.md), whose first
     step is to compare the compilers' statistics).
2. **gemma-3-4b's global layers take the non-flash path.**
   - Its 5 global layers run `attn_qk_warp` and `attn_pv_warp`, materializing
     the score matrix (audit item 4). They take 12.1 and 7.3 ms a layer at
     d32768, and use the same path at d0.
   - Its 29 window layers run `attn_partial_bda`; every layer has head dim 256.
   - Flash for those global layers on this card is the candidate.
3. **Decode attention is bandwidth-bound on Qwen3-1.7B, but not on Qwen3-8B.**
   - Qwen3-1.7B: at d32768 one layer's f16 K and V are 134 MB (8 KV heads × 128
     × 32768 × 2 × 2 bytes). `attn_decode` reads them in 448 µs, about 300 GB/s,
     near the card's 320 GB/s.
   - Qwen3-8B has the same KV per layer but takes 865 µs, about 155 GB/s. Over
     its 36 layers that is 31.1 ms a token, about llama.cpp's whole token (32
     ms), so the 33.5% loss is this kernel.
   - The likely cause is GQA. `attn_decode.comp`'s header gives one workgroup
     per query head and chunk, the heads of one KV group kept consecutive, so
     each query head reads its group's K/V.
     - Qwen3-8B has 4 query heads per KV head. Qwen3-1.7B has 2, and its repeats
       must be served from cache: counted per query head it would be reading 600
       GB/s.
     - ERNIE, with 5 query heads per KV head, reads about 159 GB/s.
   - That the repeated reads cause the loss is an inference from the figures and
     that header; it was not measured on this card. On the RX 7900 XTX, grouping
     the query heads of a KV head into one workgroup took `attn_decode` on
     Qwen3-8B at d32768 from 353 to 234 µs a layer ("Decode attention with GQA
     groups" below).
4. **The submit splitter arms at depth on the discrete card, at little cost.**
   - On Qwen3-8B and ERNIE at d32768, a forward kept the GPU busy past the 1000
     ms danger threshold. On ERNIE that forward included expert page-ins.
   - So the timed runs and the profiles both ran split: 92 or 93 dispatches a
     submit on Qwen3-8B, and 379 to 395 on ERNIE (at `cf9a274b`, paged; on
     `main` ERNIE stays resident and the splitter does not arm).
   - Device time matches the timed wall time within about 1% (1.07 s against
     1077 ms for Qwen3-8B's prefill, 47.8 against 48.1 ms a token for its
     decode), so the split costs about that much.
5. **ERNIE: an inference, not shown.** At d0 the expert GEMMs (`expert_gateup`,
   `expert_down`) are 66% of its prefill, and `native_idm_*` leads its decode.
   Neither was profiled against llama.cpp, so these are the top ops, not shown
   to be the cause of the gap. The decode loss grows from 9.8% at d0 to 15.5% at
   d8192 (re-measured above; 9.2% and 14.1% at `cf9a274b`), which MoE work alone
   does not explain.

## RX 9060 XT RADV: the 2026-12-13 sweep and the 2026-12-14 deep prefill, read

Moved here on 2026-12-15 from `perf/devices/rx9060xt-radv.md`; the figures are
in that page's summary table and `Runs` list at `56a4c56ba`. "The table" below
is that page's summary table as it stood on 2026-12-14, whose last column was
`diff`, the ratio less one; "the 2026-12-13 section" is its Run 1 and Run 3.

**What the sweep says.**

- **Shallow, the 0.6B and 1.7B are ahead**: `pp512` +6% and +19%, `tg128` +9%
  and +1%, `tg64@d4096` +9% and +2%, `pp4@d4096` +2% and +11%. The 8B trails on
  prefill: `pp512` -17% and `pp4@d4096` -21%; its decode is -3% (`tg128`) and
  -4% (`tg64@d4096`).
- **Context loads at 16k and 32k** are behind on all three models, at 0.83x to
  0.94x of llama.cpp (-17% to -6%; the 8B is the low end, -17% and -15%).
- **Decode replies at depth** are at 0.85x to 0.99x: `tg256@16k` -1% to -7% and
  `tg256@32k` -7% to -15% (0.6B -8%, 1.7B -7%, 8B -15%).
- **The biggest depth gap is the short turn of 2 and 4 rows at 16k and 32k**:
  `pp2` and `pp4` at both depths, on all three models, are 0.40x to 0.70x (-60%
  to -30%), with `pp4` the lowest on each model (0.40x at `pp4@32k` on the 0.6B,
  0.45x at `pp4@32k` on the 1.7B, 0.51x at `pp4@16k` on the 8B). `pp8` at the
  same depths is 1.18x to 2.19x (+18% to +119%), and `pp16` is 0.96x to 1.25x.
  The pattern is rows 2 to 4 falling behind at 16k and 32k (0.6B `pp4`: 0.77x at
  d0, 1.02x at d4096, 0.52x at 16k, 0.40x at 32k; the d4096 figure is from the
  separate `--sweep` run) while `pp8` at depth is well ahead; the cause is not
  yet diagnosed.
- **Shallow short turns** (`@d0`) are mixed: `pp2` is -3% (0.6B), -17% (1.7B)
  and -29% (8B); `pp4` and `pp8` are -23% and -32% on the 0.6B, -2% and -11% on
  the 1.7B, and +6% and +6% on the 8B.
- **Whole turns** are 0.89x to 0.97x on the 0.6B and 1.7B, and 0.85x to 0.93x on
  the 8B except `pg8192,512@32k`, the low point at 0.68x (230 vs 337 t/s).
- **The `Qwen3-30B-A3B` offload row** (a 16 GB card cannot hold the 18.55 GB
  model): infr's automatic expert paging against `llama-bench -ncmoe 12`, two
  different offload strategies. As measured, at a 1-minute load above 1 for most
  runs (0.68 to 1.49), round 2 `pp512` is 939.9 vs 891.73 t/s and decode is
  0.76x to 0.86x; see the 2026-12-13 section.

**Deep prefill on v0.8.0 (2026-12-14), the cells read.**

§ **Qwen3-0.6B pp512@d32768: no ratio, the llama.cpp side is unstable here.**
Its two rounds differ by more than the spread inside either: round 1's samples
are 3363.01, 3397.08 and 3688.08 t/s (average 3482.72), round 2's are 4270.22,
4315.21 and 4406.29 (average 4330.57). An earlier run the same day, outside this
window, read 3073.28, 3105.64 and 3119.11 (average 3099.34). infr was steady
across both rounds (4088.58 and 4088.54). The cause of the llama.cpp spread is
not diagnosed, so no infr lead or trail is claimed for this cell. As a bound
only: against the faster llama.cpp round (4330.57) infr's mean is 0.944x;
against the slower round (3482.72) it would read 1.174x, which is why the cell
is not summarised by a ratio.

Reading the other cells:

- infr trails llama.cpp on prefill at depth on all three models, in all five
  cells with a ratio: 0.939x and 0.940x on the 0.6B and 1.7B at 16k, 0.953x on
  the 1.7B at 32k, 0.863x and 0.902x on the 8B at 16k and 32k.
- **The 8B gap is the largest**: 0.863x at 16k (1331.2 against 1542.7 t/s,
  -13.7%) and 0.902x at 32k (1002.5 against 1111.3 t/s, -9.8%). Its rounds and
  reps agree within about 1% (of the larger value) on both tools at 16k, so the
  gap is not noise.
- infr's runs are steady: each cell's two rounds agree within 0.6% of the larger
  value (1.7B at 16k, 4903.01 and 4928.93, is the widest). llama.cpp's two
  rounds agree within 3.1% of the larger value at the cells with a ratio (0.6B
  at 16k, 7433.87 and 7205.77, is the widest), with spread inside a round up to
  6.1% of the larger value (0.6B at 16k round 2, 7474.12 to 7019.47).
- **The 8B d32768 infr cell ran with split submits.** The stderr of both infr
  rounds logs `submit splitter ARMED`: round 1 "a forward kept the GPU busy 1009
  ms over 793 dispatches (past the 1000 ms danger threshold), so forwards now
  split every 196 dispatches for the rest of this process" (14:25:41), round 2
  the same with 1008 ms (14:28:16). The splitter is infr's default behaviour and
  it arms within the process, so the timed reps of that cell probably ran with
  split submits (which rep it armed on is not recorded in the logs). No other
  run's stderr has the line (all 24 were searched), so no other cell ran split.
  It bears on the 0.902x figure; whether it costs throughput was not measured
  here (no run with `INFR_SUBMIT_DISPATCHES=0`).
- Two rounds per tool, one device, one driver, one load level: the ratios carry
  the spread of those runs and are not a sweep. The 2026-12-13 sweep below is at
  another infr tree (`b97fc69c`) and does not carry these cells.

**The sweep's loads.**

The 5- and 15-minute loads at the start were high (10.61 and 13.39) while the
1-minute load was 0.80, so the machine had been busy shortly before. The load
during each run was not logged, only at the stage starts (the stage table is in
Run 1 on the device page).

**The sweep's caveat.**

The 1-minute load was below 1 at every stage start. The `compare` tables print
one figure per cell and not the reps' spread, and no cell was re-run, so the
single-cell noise is not measured; the `pp2` to `pp8` rows at depth are the
cells to re-run before any conclusion rests on them.

## Raphael iGPU

### Attention at depth against llama.cpp (2026-12-01)

Moved back here on 2026-12-15 from
`perf/devices/raphael-radv-ddr5-5600-32gb.md`, where the figures stay (its
summary table and Run 1, with the ranges across rounds). It shares this
document's "Setup": Mesa RADV 25.3.5, Arch Linux; infr a release build at
`cf9a274b`, llama.cpp's `llama-bench` built with Vulkan at `db11654`; each tool
with its own defaults:

- infr, prefill and decode run separately:
  `infr --config <empty file> bench --dev Vulkan1 MODEL -p 512 -n 0 -d D -r 3`
  and
  `infr --config <empty file> bench --dev Vulkan1 MODEL -p 0 -n 64 -d D -r 3`
  (f16 KV; decode on the model's own tokens at this build, the same work as
  random ids for a dense model);
- llama.cpp: `llama-bench -m GGUF -dev Vulkan1 -ngl 99 -p 512 -n 64 -d D -r 3`
  (ubatch 512, f16 KV, `-fa` auto).

`-r 1` at d32768 (below). Runs were serialized by hand, with no `agent-lock` on
this box; clocks and temperatures were not recorded.

Qwen3-1.7B Q4_K_M only. The Ryzen 5 7600's iGPU (RDNA2, 2 CUs, no usable
cooperative matrix) as Vulkan1, under the same driver and builds. It ran three
alternated rounds at d0 and d8192; each cell there is the mean of the three
rounds' 3-rep averages, in t/s, with the range across rounds.

d32768 ran one round of one rep per tool. infr fills the cache at about 12 t/s
here, so each infr run took about 45 minutes (47.6 for pp, 46.5 for tg, from the
logs' timestamps). llama-bench's whole d32768 cell, fill, pp512 and tg64
together, took 9.5 minutes. So on this device infr's depth fill is at least
about five times slower than llama.cpp's, a gap of its own beside the timed
cells.

At d0 and d8192 llama.cpp was ahead in all three rounds.

**The prefill chunk differs, by design.** infr prefilled in 128-row chunks at
every depth, d0 included; `llama-bench` used its 512-row default.

- 128 rows is infr's default chunk on an integrated GPU (`default_ubatch_rows`
  in `infr-llama`'s seam). It keeps each command buffer under the GPU watchdog's
  timeout, rather than being a clamp at depth.
- The pp cells are therefore infr as it runs on this device, not the same chunk
  as llama.cpp's.
- A forced `-ub 512` row at d32768 would compare the same chunk. It was not run:
  it needs another 45-minute fill, and it risks the watchdog this default
  avoids. At d8192 it was run, and the chunk height does not matter there (see
  "The chunk height on Raphael", below).
- The submit splitter was armed throughout: 128, 50 to 54 and 16 dispatches a
  submit at d0, d8192 and d32768.

**Where the time goes at d32768** (the profile commands of "Where the time goes
(RX 9060 XT)" above, on Vulkan1):

- **Prefill:** 44.3 s of device time. `attn_nc_fa_hd128` takes 95.2% of it, at
  377 ms a dispatch over 112 dispatches (4 chunks × 28 layers). That matches the
  figure in
  [`long-context-prefill-audit`](../backlog/long-context-prefill-audit.md) item
  2 (now the section "The non-coopmat flash prefill has no KV split", below):
  the non-coopmat flash kernel accounts for the gap here, since infr's other
  prefill work is 2.1 s against llama.cpp's 15.4 s total. Part of its time may
  come from the 128-row chunk rather than the kernel alone: each chunk re-reads
  the whole 32K K/V prefix, four times for 512 rows, where llama.cpp reads it
  once. At d8192 a `-ub 512` row separated the two: the chunk height does not
  matter, the kernel does (see "The chunk height on Raphael", below); d32768 was
  not run.
- **Decode:** 14.0 s for 64 tokens, which is 219 ms a token. That run, profiled
  and with replay off, timed 4.1 t/s (244 ms); the unprofiled run above timed
  222 ms. `attn_decode` takes 77.3%, at 6.0 ms a layer per token. That is about
  22 GB/s for one layer's 134 MB of K and V. Over 28 layers it is 168 ms a
  token, more than llama.cpp's whole token (150 ms; 6.65 t/s from its jsonl).
  Whether the per-query-head read seen on the 9060 XT (2 query heads per KV head
  here) is the cause is an inference, not shown: 22 GB/s is well below the
  memory bandwidth this iGPU shares with the CPU. A fix that shares the read
  across a KV group would reach this path too.

## The non-coopmat flash prefill has no KV split

Recorded 2026-11-30, by a read-only audit of the path a prefill chunk takes onto
a long KV cache, then measured:

**`attn_nc_fa` has no split over the KV length (read, certain; cost likely, not
profiled).** The non-coopmat flash prefill (the recorder's
`attention_prefill_nc_fa`, `shaders/attn_nc_fa.comp`) launches
`ceil(rows/32) × nh` workgroups, each walking its whole causal prefix in 64-key
blocks; every 32-row tile re-reads the whole K/V prefix, and q-heads sharing a
KV head read it separately. It is 78.7% of prefill at d8192 and 94.1% at d32768
on Raphael, at an estimated 109 GFLOP/s (its FLOP formula over the profiled
time, not a measurement). Its shared memory sits just under a 32 KiB limit,
which caps occupancy. A split-K form (partials plus the existing combine, as the
coopmat flash path does) and GQA-shared K/V tiles are the candidates; measured
on Raphael and the RX 580-class devices
[reference-kernels](../plan/reference-kernels.md) sends to the reference tier.
**Split-K not built; GQA-shared tiles built, no gain (2026-11-30).** The rate
above is `attn_nc_fa`'s own, falling with depth: one `INFR_PROF_OPS` profile per
depth
(`INFR_DEV=Vulkan1 INFR_PROF_OPS=1 infr bench unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0 -d D -r 1`,
`main` at 07f85355, Raphael under RADV, Mesa 25.3.5, the iGPU's 128-row ubatch,
nh 16 / nkv 8 / hd 128, each depth profiled once) put `attn_nc_fa_hd128` at
80.1% of device time at d8192 (112 dispatches × 75.6 ms); the d32768 share and
rate are on the Raphael iGPU's device page (linked under "Raphael iGPU", above).
That is about 117 GFLOP/s at d8192 by `4 · rows · kv · hd · nh`, about 21% of an
estimated 563 GFLOP/s peak. At that ubatch the grid is 4 tiles × 16 heads = 64
workgroups, 32 for each of Raphael's 2 CUs, many more than either holds at once,
so there is no occupancy shortfall for a K split to fill, and split-K was not
built. GQA-shared tiles are now the tuning parameter `attn_nc_fa.gqa_heads` (1,
2 or 4; default 2 today, 1 when this was written): a workgroup takes 2 or 4
heads of one KV group, 16 or 8 rows each (8 or 4 at head dim 512), so each
staged K/V block serves that many heads (`_g2`/`_g4` builds, bit-identical to
the one-head tiles, `attention_prefill_nc_fa_gqa_is_bit_identical`). Neither
device gained from them at 512 rows:

- Raphael (RADV, Mesa 25.3.5), `attention_prefill_nc_fa_bench`, 3 alternated
  runs per value: within about 1% of the one-head tiles at every cell
  (Qwen3-1.7B shape 243.6 / 245.7 / 246.2 ms at d8192 and 993 / 1002 / 1002 ms
  at d32768 for 1 / 2 / 4; Qwen3-8B shape 2010 / 2006 / 2023 ms at d32768; about
  136 GFLOP/s over live keys, 24% of the estimated peak).
- RX 9060 XT (RDNA4, RADV, Mesa 25.3.5), where `nc_fa` would run on RDNA4
  without its coopmat path, as evidence only:
  `INFR_MEASURE=1 INFR_DEV=Vulkan0 INFR_TUNE=attn_nc_fa.gqa_heads=G cargo test -p infr-vulkan --release --lib -- --ignored --exact recorder::tests::attention_nc_fa::attention_prefill_nc_fa_bench --nocapture`,
  6 rounds per value in rotating order (1 2 4, 4 1 2, 2 4 1, twice), each
  round's cell the median of 5 dispatches (3 at d32768). Medians of the six
  rounds, ms, G = 1 / 2 / 4, range over the rounds in brackets: Qwen3-1.7B shape
  d512 0.64 [0.59–0.82] / 0.66 [0.59–0.75] / 0.61 [0.58–0.67], d8192 14.41
  [13.98–18.22] / 14.27 [14.01–18.29] / 14.41 [13.99–16.35], d32768 65.44
  [63.02–75.16] / 64.09 [62.25–75.22] / 66.53 [62.83–75.32]; Qwen3-8B shape d512
  1.13 [1.13–1.46] / 1.13 [1.10–1.34] / 1.18 [1.14–1.34], d8192 27.73
  [27.19–36.09] / 27.05 [26.82–32.28] / 28.07 [26.94–31.16], d32768 104.39
  [103.36–145.99] / 102.27 [100.76–116.19] / 104.43 [100.58–108.48]; windowed
  Gemma shape (hd 256, window 1024) d512 0.95 / 0.95 / 0.92, d8192 3.10 / 3.08 /
  3.09, d32768 3.13 / 3.15 / 3.15. Every median is within about 4% of G = 1 and
  inside G = 1's range; an earlier 3-run pass that showed 10 to 17% gains was
  noise.

So the kernel is not bound by its K/V reads; the lever is inside the tile (fewer
shared-memory reads per FMA, occupancy under the 32 KiB shared limit). The tiles
landed at `gqa_heads = 1` under the keep-kernels rule (AGENTS.md); the default
is 2 now. Four more devices were measured the same way (the bench above; ms G =
1 / 2 / 4, the mean over rounds of each run's median; bit identity,
`matches_cpu` and the cut test passed on each):

- **Intel Xe1** (i7-1355U, Mesa ANV 26.3.1, the office laptop; four rounds
  rotated): Qwen3-1.7B shape d512 4.94 / 4.45 / 4.49 (G = 1's range 4.25 to
  6.26, so not trusted), d8192 93.00 / 92.08 / 92.02, d32768 378.02 / 374.61 /
  374.91; the nh 32/8 shape d32768 744.96 / 738.64 / 739.36; the windowed Gemma
  shape flat. About +1% at depth.
- **NVIDIA MX550** (TU117, driver 620.73.04; four rounds rotated): Qwen3-1.7B
  shape d512 1.64 / 1.35 / 1.30, d8192 36.13 (one first-run outlier of 47.36
  dropped) / 35.62 / 35.60, d32768 146.60 / 144.61 / 144.75; the nh 32/8 shape
  d512 2.81 / 2.91 / 2.72, d8192 69.47 / 69.58 / 70.68 (G = 4's range clear of G
  = 1's), d32768 284.03 / 286.57 / 287.50; the windowed Gemma shape d512 2.90 /
  2.64 / 2.80, flat at depth.
- **RX 7900 XTX and Raphael iGPU under the AMD Windows driver** (this box, three
  rounds, G order 1 2 4 / 4 2 1 / 1 2 4): every XTX cell within about 3% of G =
  1 and inside its spread (Qwen3-1.7B shape d32768 25.31 / 25.58 / 25.78); on
  the iGPU G > 1 is 0.5 to 0.9% slower with ranges that do not overlap
  (Qwen3-1.7B shape d32768 976.37 / 981.71 / 981.26).

Under the depth rule as revised (a change that matches at depth and is faster
shallow is taken), the MX550's G = 2 (+21% at d512 on the Qwen3-1.7B shape,
matching at depth) and Xe1's G = 2 were row candidates, so each got an
end-to-end A/B. Neither won, so neither device gets a row; nor do the two AMD
Windows devices or RADV. The A/B:
`infr bench <gguf> --dev D -p 512 -n 0 -d DEPTH -r REPS` (pp512) and
`-p 0 -n 64` (tg64), with `INFR_TUNE=attn_nc_fa.gqa_heads=G`, G = 1 and 2 in
three rounds ordered 1 2 / 2 1 / 1 2. Each model ran under its own
`agent-lock perf` lock, with no other agent jobs. It used a release build of
main from 2026-11-30 carrying the tiles as they landed. The figures are t/s: the
mean of the three rounds' results, then G = 2 against G = 1, with each value's
range over the rounds in brackets.

- **Intel Xe1** (Vulkan0, i7-1355U, Mesa ANV 26.3.1; 128-row prefill chunks; pp
  reps 3 / 2 / 1 at d0 / d8192 / d32768, tg reps 3 / 2):
  - Qwen3-1.7B (16/8 heads): the cells are in `perf/devices/xe1-anv.md`.
  - gemma-3-1b and Qwen3-4B: the cells are in "Prefill GQA-shared tiles on the
    Xe1 and MX550 (2026-11-30)", below.

  So the 32/8 model loses at depth, and no model wins shallow outside the noise.

- **NVIDIA MX550** (Vulkan1, TU117, driver 620.73.04). Qwen3-1.7B does not fit
  its 2.24 GiB, so Qwen3-0.6B and gemma-3-1b at depths each fits: the cells are
  in "Prefill GQA-shared tiles on the Xe1 and MX550 (2026-11-30)", below.

  The microbench's shallow gain does not reach the end-to-end rate.

## Prefill GQA-shared tiles on the Xe1 and MX550 (2026-11-30)

The prefill counterpart of the decode parameter above: `attn_nc_fa.gqa_heads`
has one workgroup take 2 or 4 query heads of a KV group, so each staged K/V
block serves that many heads. Measured 2026-11-30; release build of `main` from
that date; Intel Xe1 under Mesa ANV 26.3.1 (i7-1355U) and NVIDIA MX550 (TU117,
driver 620.73.04). `infr bench <gguf> --dev D -p 512 -n 0 -d DEPTH -r REPS`,
`INFR_TUNE=attn_nc_fa.gqa_heads=G`, G = 1 and 2 in three rounds ordered 1 2 / 2
1 / 1 2, 128-row prefill chunks; pp reps 3 / 2 / 1 at d0 / d8192 / d32768.

| Device | Model      | Depth | G=1 → G=2     | Change |
| ------ | ---------- | ----- | ------------- | ------ |
| Xe1    | gemma-3-1b | 0     | 379.5 → 380.5 | +0.3%  |
| Xe1    | gemma-3-1b | 8192  | —             | +0.3%  |
| Xe1    | gemma-3-1b | 32768 | 180.9 → 181.0 | +0.1%  |
| Xe1    | Qwen3-4B   | 0     | 123.4 → 123.5 | +0.1%  |
| Xe1    | Qwen3-4B   | 8192  | 44.3 → 44.4   | +0.3%  |
| Xe1    | Qwen3-4B   | 32768 | 13.4 → 13.2   | −1.5%  |
| MX550  | Qwen3-0.6B | 0     | 898.3 → 901.1 | +0.3%  |
| MX550  | Qwen3-0.6B | 4096  | 381.9 → 385.6 | +1.0%  |
| MX550  | gemma-3-1b | 0     | —             | +0.0%  |
| MX550  | gemma-3-1b | 8192  | 535.7 → 532.6 | −0.6%  |
| MX550  | gemma-3-1b | 16384 | —             | +0.0%  |

The Xe1's Qwen3-1.7B pp512 cells are in
[`devices/xe1-anv.md`](devices/xe1-anv.md) (d0 296.8 → 287.4, d8192 114.1 →
115.1, d32768 34.1 → 34.5 t/s); its tg64 change there is +0.0% at d0 and +0.3%
at d8192. Qwen3-4B tg64 was flat. MX550 tg64 moved +0.1% at d0 and d4096
(Qwen3-0.6B) and stayed within 0.5% (gemma-3-1b). At d32768 on the Xe1 the
Qwen3-4B ranges do not overlap (13.4 to 13.4 against 13.2 to 13.2); the gemma
cells are within 0.6%.

So the 32/8 model loses at depth, and no model wins shallow outside the noise.
The tiles land at `gqa_heads = 1` under the keep-kernels rule.

## Flash prefill at depth: what limits the kernel (2026-12-01)

[`long-context-priority`](../backlog/long-context-priority.md) step 2 on the RX
9060 XT: what in the coopmat flash prefill (`attn_flash_warp_bm32`, 85% of
Qwen3-1.7B's pp512 at d32768 above) moves with the knobs, what the compiler
makes of it, and how llama.cpp's kernel differs. Release build at `440c828e`,
Vulkan0 under RADV (Mesa 25.3.5), Qwen3-1.7B Q4_K_M pp512, one rep per run and,
on Vulkan0, two passes over every setting:

```sh
INFR_PROF_OPS=1 [INFR_TUNE=...] infr --config <empty file> bench --dev Vulkan0 \
  unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0 -d D -r 1
```

### The split count and the tile

`attn_flash_warp_bm32`'s total over its 28 dispatches, ms, pass 1 / pass 2. The
default split count is the `attn_flash` policy's: 4 at d8192 (8704 keys, at
least `kv_per_split` 2048 each) and 8 at d32768 (`max_splits`).

| Setting                                                        | d8192       | d32768        |
| -------------------------------------------------------------- | ----------- | ------------- |
| default (4 splits at d8192, 8 at d32768)                       | 81.6 / 82.4 | 314.0 / 314.7 |
| `attn_flash.splits=1`                                          | 85.4 / 85.9 | 322.5 / 322.9 |
| `attn_flash.splits=2`                                          | 83.7 / 83.6 | 322.5 / 323.0 |
| `attn_flash.splits=4`                                          | 82.4 / 82.9 | 320.8 / 321.0 |
| `attn_flash.force_bm32=false` (64-row tile, `attn_flash_warp`) | 88.0 / 88.5 | 335.4 / 335.8 |

- The split count moves the kernel by 1 to 5%, and the policy's pick is the
  fastest at both depths (at d8192 the default and `splits=4` are the same
  setting, so their 1% apart is the run-to-run spread).
- The 64-row tile is 7 to 8% slower at d8192 and 7% at d32768, as the
  `radv-rdna4-flash-bm32` row found on Mesa 25.3.5. The row's re-measure on Mesa
  26.3.1 (2026-12-07, pp512 at `-r 2`, 3 alternated pairs, `attn_flash.sg_rows`
  off in both arms) put the 32-row tile 5.4% ahead at d8192 (4373.74 → 4609.31
  t/s) and 7.5% at d32768 (1730.69 → 1860.76); the per-run figures are in
  [`devices/rx9060xt-radv.md`](devices/rx9060xt-radv.md).
- So neither knob is the lever: the time is inside the kernel.

### What RADV makes of it

`RADV_DEBUG=shaderstats` on the d8192 run. The one pipeline with 31744 B of LDS
(the kernel's 31104 B of shared memory, rounded up to the allocation granule) is
`attn_flash_warp_bm32`:

- 256 VGPRs (69 before scheduling), 128 SGPRs, no spills, no scratch;
- 4 subgroups per SIMD;
- 1880 instructions: 816 VALU, 278 SALU, 191 VMEM, 12 SMEM, 47 branches.

Reading, an inference and not measured: shared memory sets the occupancy. A
workgroup is four 32-lane subgroups, so four workgroups of 31 KiB in a WGP's 128
KiB give 16 subgroups over its four SIMDs, 4 per SIMD. With no room for more
waves, ACO is free to take all 256 VGPRs, though the code needs 69. The AMD
Windows side of [`radv-rdna4-flash-gap`](../backlog/radv-rdna4-flash-gap.md)'s
comparison (Radeon GPU Analyzer) is not done.

### Flash prefill per-op profile, Mesa 25.3.5 (2026-11-30)

Moved here on 2026-12-15 from `perf/devices/rx9060xt-radv.md`.

Mesa RADV 25.3.5, `main` at `07f85355`, recorded 2026-11-30, Qwen3-1.7B Q4_K_M,
pp512 at d8192, Vulkan0, default config (the 64-row tile;
`INFR_PROF_OPS=1 infr bench <model> -p 512 -n 0 -d 8192 -r 1`, one run, 1-minute
load 0.36); the bm32 figure is the A/B that landed the row (release at
`14549709`; between runs the junction read 63 to 85 °C at d8192, below the
card's 91 °C limit, which the d32768 runs reached).

| Metric                         | Value                                                    |
| ------------------------------ | -------------------------------------------------------- |
| pp512 @ d8192                  | 3444.8 t/s                                               |
| device total                   | 146.0 ms                                                 |
| flash                          | bm64 `attn_flash_warp` 3.3 ms × 28 (63.9%); bm32 2.97 ms |
| `native_gemm_warp_q4k_n128_ag` | 298.8 µs × 98                                            |

### Notes on the 2026-12-07 re-measure of the three RDNA4 RADV rows

Moved here on 2026-12-15 from `perf/devices/rx9060xt-radv.md`; the A/Bs
(`attn_flash.sg_rows`, `attn_flash.force_bm32`) stay there.

**`attn_flash.sg_rows`.**

The Qwen3-1.7B d0 cell's first `false` run, the session's first run, is
unexplained: it ran faster than every later run of the cell (even its slowest
rep, 8044.90, beats them), its reps rising within the run (8044.90, 8439.73,
8761.46). sclk read after each of that cell's six runs was 1201 to 1418 MHz, and
the 1-minute load read 0.98 at each of their starts. Without that run `false`
averages 7212.035 (7219.53, 7204.54) and true/false is +2.4%. The row's case
rests on depth, where every round agrees. At Qwen3-8B d32768 the JSON's
`submit_cap` reads 121 on the `false` runs and 191 on the `true` runs (0 on
every other run of the session).

**`attn_flash.force_bm32`.**

The `true` arm is the configuration the `sg_rows` A/B's `false` arm ran, and the
two agree (4609.31 against 4614.01 at d8192, 1860.76 against 1860.76 at d32768).

### Flash score-scale input on Bonsai-1.7B Q1_0 (2026-12-07)

Moved here on 2026-12-15 from `perf/devices/rx9060xt-radv.md` (the RX 9060 XT
under RADV; a code change with no tuning row on this card, so no A/B stays
there).

A = `8915c110`, B = `47a42c3b` ("perf(vulkan)!: give flash prefill a score-scale
input"). Model `prism-ml/Bonsai-1.7B-gguf` `Bonsai-1.7B-Q1_0.gguf` (snapshot
`210a9e99`), Vulkan0, Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, under
`agent-lock perf`; VRAM settled below 1 GiB before each run. Command, the
default `llama-bench` workload at ubatch 1024:

```sh
infr bench <model> --dev Vulkan0 --ctx 33536 -r R --json -p 512 -n 0 -d D
```

Order A B B A A B at each depth. d16384 and d32768 ran with `-r 1`, 2026-12-07
09:41 to 09:47. d0 ran with `-r 3`, re-taken once the 1-minute load was under 1
(0.94 at the start, 0.86 throughout), 2026-12-07 09:54:50 to 09:54:56.

| Depth | A pp512 t/s (mean) | B pp512 t/s (mean) | B/A    |
| ----- | -----------------: | -----------------: | ------ |
| 0     |            3147.66 |            3264.60 | +3.7%  |
| 16384 |            1331.75 |            2402.06 | +80.4% |
| 32768 |             627.92 |            1914.89 | +205%  |

Raw t/s per run, in run order, with the 1-minute load read beside each:

- **d0** (`-r 3`; each run's mean, then its reps):
  - A 3093.74 (2920.33, 3175.87, 3185.03), load 0.86
  - B 3271.63 (3260.01, 3267.01, 3287.87), load 0.86
  - B 3272.39 (3259.29, 3278.69, 3279.20), load 0.86
  - A 3177.97 (3186.85, 3173.20, 3173.86), load 0.86
  - A 3171.28 (3170.50, 3165.22, 3178.12), load 0.86
  - B 3249.77 (3248.00, 3253.66, 3247.65), load 0.86
- **d16384** (`-r 1`): A 1335.40 (load 2.46), B 2406.19 (2.08), B 2402.92
  (1.69), A 1333.84 (1.21), A 1326.00 (1.09), B 2397.08 (0.91).
- **d32768** (`-r 1`): A 627.78 (load 0.41), B 1915.18 (0.27), B 1915.78 (0.29),
  A 627.18 (0.37), A 628.81 (0.40), B 1913.72 (0.24). The JSON's `submit_cap`
  reads 73 on A's three runs at this depth and 0 on B's (0 on every other run).

At d0, A's first rep of the sequence's first run read 2920.33; A's other eight
reps read 3165.22 to 3186.85. Without that rep A's mean is 3176.08, and B/A
+2.8%.

Checks run for that change on this card (tree `7772c0f1`, Mesa 26.3.1):

```sh
INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --lib flash -- --ignored --test-threads=1
INFR_DEV=Vulkan0 INFR_TOL_REFCACHE=on cargo nextest run --release -p infr-llama --test gpu_tolerance --run-ignored only -E 'test(=gpu_seam_tolerance_bonsai_q1_0)' --no-capture
```

- The flash tests: 11 passed, 1 failed.
  `attention_prefill_flash_takes_any_score_scale` passed. The failure was
  `attention_prefill_flash_gqa_fold_matches_cpu` at q=6 ("folded and unfolded
  outputs are bit-identical; the fold did not run"): both builds took 4 splits
  there, and `7fca4085` changed the test to check the fold by its dispatch.
- `gpu_seam_tolerance_bonsai_q1_0` passed (reference cache `on`, greedy check
  included). Worst over the Float configurations: KL 4.684168e-6 (mean
  4.719524e-7), logit deviation 4.560187e-4 (`gpu-ub32`, prompt 2, prefill). The
  `gpu` and `gpu-float-static` configurations' own worst: KL 2.686190e-6 (mean
  3.794613e-7), logit deviation 4.264863e-4 (prompt 2, prefill). On prompt 2 the
  top-1 token agrees 2 of 2 (first), 147 of 147 (prefill) and 25 of 25 (decode)
  above a 0.25-nat margin, in every configuration; the greedy check took the
  reference's token 116 of 116.

### The chunk height on Raphael

Moved back here on 2026-12-15 from
`perf/devices/raphael-radv-ddr5-5600-32gb.md`. It shares the release build
(`440c828e`), driver (Mesa RADV 25.3.5), model (Qwen3-1.7B Q4_K_M pp512) and
command of "Flash prefill at depth: what limits the kernel" above, on Vulkan1.
The default arm, then the 512-row arm (the source names it by `INFR_UBATCH=512`
on the same command):

```sh
INFR_PROF_OPS=1 infr --config <empty file> bench --dev Vulkan1 \
  unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0 -d 8192 -r 1
INFR_PROF_OPS=1 INFR_UBATCH=512 infr --config <empty file> bench --dev Vulkan1 \
  unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0 -d 8192 -r 1
```

At d8192, the iGPU's default 128-row chunk against `INFR_UBATCH=512`, one run of
one rep each (not the two passes the topic doc's RX 9060 XT figures took):
`attn_nc_fa_hd128` took 8.09 s over 112 dispatches against 8.24 s over 28, and
pp512 49.7 against 48.4 t/s. Re-reading the K/V prefix once per 128-row chunk
costs nothing measurable there; the kernel's own rate is the gap. With one run
each, a difference of a few percent would not show. d32768 was not run.

### llama.cpp's kernel, read from the code

Read, not measured, from `ref/llama.cpp` at `db11654`. On RDNA3 and RDNA4 under
RADV (not the AMD proprietary driver), a prefill of at least 64 rows over an f16
cache takes `flash_attn_cm1_flip.comp`, and on a discrete GPU with GQA its
`FLIP_DIRECT` form, which loads K and V straight from global memory
(`ggml-vulkan.cpp`, lines 1336 to 1357):

- **Tile.** Each of 4 subgroups owns 16 query rows, so 64 rows (`Br`) against 32
  keys (`Bc`) a step.
- **Registers.** Q is held as coopmat A fragments (`Qa`, line 238) and O as
  accumulator fragments (`Oacc`, line 263), so neither round-trips shared memory
  each step. The kernel these measurements ran, `attn_flash_warp`, reloads Q
  from global memory every key block and keeps O in shared memory (`Os`); its
  2026-12-03 successor `attn_flash_own` holds O in accumulators and stages Q
  once per tile, on discrete RDNA3 under RADV and under the AMD Windows driver
  (CHANGELOG).
- **Barriers.** Inside the key loop the direct form has only subgroup-scope
  barriers (`fl_sg_barrier`, line 192); workgroup barriers appear only in the
  staged form (lines 299 to 303). Its shared memory is a per-subgroup score and
  P slab, about 10 KB. `attn_flash_warp` takes four workgroup barriers per
  64-key block (after the scores, after the softmax, after the O rescale, after
  P·V), three when no row's correction differs from 1 (below).
- **Softmax.** Row max and sum by `subgroupShuffleXor` (lines 196 to 207). The O
  rescale is lazy: a subgroup rescales only when some row's max rises by more
  than `FL_TAU` = 8 (lines 103 to 105 and 382), so its running max may lag the
  true one, which changes the arithmetic. infr's skip below is the exact form
  only.
- **Split-K.** Chosen from the device's shader core count (from line 9356); the
  earlier read put it at 1 for this shape, not checked at run time.

The candidates this leaves, in the order the read ranks them: subgroups that own
their rows with Q and O in registers (the largest, and the most work to keep
bit-identical), Q in registers alone, and sharing one K/V read across the two
query heads of a KV group.

### Skipping the rescale when no row's max moved (2026-12-01)

The first change from this read. The shared-memory flash kernels (`attn_flash`,
`attn_flash_partial`, `attn_flash_warp` and all their builds) multiplied the
whole O tile by each row's correction after every 64-key block, behind a
workgroup barrier of its own. A row whose max held has a correction of exactly
1.0, and O·1.0 is O bit for bit, so a block where every row's correction is 1.0
now skips the pass and its barrier. That deep in a prefix most blocks raise no
row's max is inferred from the speedup below, not counted. The output is
unchanged: every build's output bits were compared against `main`'s shaders on
the same inputs, and `gpu_deep_tolerance_qwen3` (reference cache `on`) reads the
same figures (CHANGELOG). Bit identity and speed were shown on the RX 9060 XT
under RADV. The 8 ignored flash tests also pass on the RX 7900 XTX under the AMD
Windows driver (tested, not timed; run on the Windows box). NVIDIA and Intel,
which also run these kernels, are not yet verified. The ignored flash tests that
passed on the RX 9060 XT: `attention_prefill_flash_matches_cpu`,
`attention_prefill_flash_masked_nonfinite_v`,
`attention_prefill_flash_reg_matches_cpu`, `attn_flash_coopmat_bda_parity`,
`attn_flash_stage_dequant_parity`, `attn_flash_warp_bm32_matches_bm64_bitwise`,
`attn_flash_warp_dequant_parity`, and the new
`attention_prefill_flash_rescale_skip_matches_cpu`.

Release builds of `main` (`62d39ce7`) and of the change, alternated, three
rounds (round 2 ran the change first), RX 9060 XT under RADV (Mesa 25.3.5):
`infr --config <empty file> bench --dev Vulkan0 MODEL -p 512 -n 0 -d D -r 3`.
t/s, the mean of the rounds' 3-rep averages, range over the rounds in brackets:

| Model      | Depth | main                   | change                 | change/main         |
| ---------- | ----- | ---------------------- | ---------------------- | ------------------- |
| Qwen3-1.7B | 0     | 7179.9 (6475.6–7688.5) | 7234.8 (6492.5–7790.5) | +0.8%, inside noise |
| Qwen3-1.7B | 8192  | 3761.7 (3747.7–3785.8) | 3941.7 (3926.3–3968.6) | +4.8%               |
| Qwen3-1.7B | 32768 | 1385.0 (1383.6–1387.1) | 1532.5 (1531.0–1533.8) | +10.6%              |
| Qwen3-8B   | 32768 | 475.5 (475.4–475.6)    | 530.8 (530.7–530.9)    | +11.6%              |

One `INFR_PROF_OPS=1` run each on Qwen3-1.7B at d32768 (`-r 1`):
`attn_flash_warp_bm32` took 314.4 ms over 28 dispatches on `main` (11.2 ms each)
and 278.2 ms with the change (9.9 ms each), 11.5% less.

### Q in A fragments, and what did not move the kernel

Holding Q in A fragments (0bcbdb9d, output bit-identical) took Qwen3-8B Q6_K on
the RX 7900 XTX (RADV) from 1543-1553 to 1577-1584 t/s at pp32000 and from 123.0
to 125.8-126.2 at pp8@d32000.

Measured before the own-rows tier, so on `attn_flash_warp`: Qwen3-8B pp16000,
baseline 2040.6 t/s: `attn_flash.splits` 0/1/2/4/8 2002 to 2045;
`attn_flash.full_wg` 512/1024/1536 2008 to 2040; `force_bm32=true` 2066.6
(+1.3%); `INFR_SUBMIT_DISPATCHES=0` at small m and the split-K chunk, no change.

Declined, for reasons that still hold: a `BN=128` flash tile (two 64-key blocks
a round need 32 KB of scores plus 16 KB of probabilities at `BM=64`, past the
shared-memory budget), and llama.cpp's lazy `FL_TAU` rescale (it changes the
arithmetic; the exact skip is in place). `attn_flash.kv_bda` measured about
0.8x.

## Depth measurements moved from the RX 7900 XTX device file

The device file keeps the numbers; these are the runs, profiles and A/Bs behind
them, with the reasoning that went into each change.

## Individual measurements moved from the backlog

Each entry names its metric, model, driver and date as the source gave them.

### Decode at depth, pre-slice-3a

Measured 2026-08-02; driver not stated in the source. Qwen3-30B-A3B Q4_K_M on
the RX 7900 XTX against `llama-bench c629da5`, `tg128` infr / llama.cpp:

| Depth | infr  | llama.cpp |
| ----- | ----- | --------- |
| 8192  | 138.7 | 165.1     |
| 16384 | 106.5 | 140.3     |
| 32768 | 66.9  | 112.1     |

That is 0.60× at depth while `pp512` holds parity. These are the PRE-slice-3a
baselines; `INFR_NO_ATTN_DECODE=1` reproduced them then
(`attn_decode.enabled=false` now).

### Why the `attn_decode` gains are model-shaped

Measured 2026-08-02 with `infr bench -p 0 -n 128 -r 3` on the RX 7900 XTX;
driver not stated in the source.

**Why the gains are model-shaped:** 4–7% on Qwen3-30B-A3B but ~0.5–1% on gemma
and a wash on Qwen3.5-9B, because attention SHARE differs (2.9% of decode GPU
time on qwen35 at d4096, 8.7% on gemma-3-12b), not because the kernel is worse —
at d32768 `attn_decode_hd256` beats `attn_partial_bda` 152.9 vs 167.0 µs on
qwen35. Gemma's 40 SWA layers are window-capped (18.4 µs flat from d4096 to
d32768), so most of its layers cannot grow with depth.

On 2026-08-02 the one place the specialization lost was gemma above d16384. Its
8 global layers scaled hard enough that `attn_decode` scaled 14% worse with
depth than the kernel it replaced there; it crossed over between d16384 and
d32768 and lost 1.5% at d32768 (gemma-3-12b tg128 70.8 against 71.9).
Re-measured 2026-12-20 at `b506b08d`, the loss is gone: `ON/OFF` is 1.009 at
d16384 and 1.000 at d32768
([`devices/rx7900xtx-radv.md`](devices/rx7900xtx-radv.md) at `f65ba697`,
"2026-12-20: `attn_decode.enabled` A/B (gemma-3-12b)").

Recorded 2026-08-02, for the crossover study, from the profiled runs
(`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`) of the same 2026-08-02 A/B: ON is the
decode-only `attn_decode` family, OFF the general `attn_partial_bda`
(`INFR_NO_ATTN_DECODE=1` then, `attn_decode.enabled=false` now).

**Where the time goes.** At d32768 the specialized family costs 128 × 335.7 µs +
640 × 18.1 µs = **54.6 ms** across the same 768 pass-1 dispatches that
`attn_partial_bda` serves in **51.0 ms** — 7.1% slower on attention, which lands
as +1.4% on the device total (229.8 vs 226.6 ms) and shows up as the 1.5%
throughput loss. `attn_combine` is untouched (9.3 ms both legs), so the whole
difference is pass 1.

**The global (non-SWA) layers are the regressor, and the argument needs no
modelling.** Because the SWA kernel is flat in depth, the d8192 → d32768 DELTA
belongs entirely to the 128 global dispatches: ON `attn_decode_hd256` goes 79.2
→ 335.7 µs (**+256.5**), OFF `attn_partial_bda`'s total goes 22.3 → 51.0 ms
(**+224.4 µs** per global dispatch). The specialized kernel scales **14% worse
with depth**. Taking the SWA cost as equal in both legs (18.4 / 18.4 / 18.5 /
18.1 µs, measured on the ON leg) the implied per-dispatch global cost is:

| depth | `attn_decode_hd256` | implied `attn_partial_bda` global | ratio |
| ----- | ------------------- | --------------------------------- | ----- |
| 4096  | 40.1                | ~43                               | 1.08× |
| 8192  | 79.2                | ~82                               | 1.04× |
| 16384 | 153.4               | ~163                              | 1.06× |
| 32768 | 335.7               | ~308                              | 0.92× |

**Crossover is between d16384 and d32768**, and end-to-end tg128 agrees: 1.008×
at d16384, 0.985× at d32768.

The `d_split` sweep behind the same change is in
[`vulkan-decode.md`](vulkan-decode.md), "Attention at decode depth".

### The Q8_0 KV dequant prepass at depth

Measured 2026-11-30 in the runs of "Coopmat flash prefill at depth" in
[`devices/rx7900xtx-amdwin.md`](devices/rx7900xtx-amdwin.md) (RX 7900 XTX, AMD
Windows driver, Qwen3-1.7B Q4_K_M, `INFR_PROF_OPS=1`, f16 and Q8_0 KV alternated
twice).

With a Q8_0 cache, `dequant_q8_f16` is 1.2 to 1.5% of the device time of one
512-row chunk at d8192 and d32768 on the RX 7900 XTX (about 115 µs a dispatch at
d32768, two per layer), and pp512 was no slower than with f16 KV.

### The 64-row coopmat flash tile under the AMD Windows driver

Read by a read-only audit and declined on 2026-11-30.

`attention_prefill_flash` picks `bm` 64 only when its shared memory fits, and
that driver reports `max_shared_memory` 32768 on the RX 9060 XT too, so
`attn_flash_warp_bm32` runs even at 1024-row chunks (81.8% of pp512 at d32768
there), reusing each K/V tile over half as many rows. A 64-row tile that fits 32
KiB, or a different staging split, was the candidate; compare with RADV's limit
on the same card first. **Declined 2026-11-30:** on the RX 9060 XT under RADV
(Mesa 25.3.5), which allows both tiles, the 64-row tile was about 10% slower
than the 32-row one in the flash kernel at d8192 and d32768 (Qwen3-1.7B pp512,
`attn_flash.force_bm32` against the default, 3 alternated pairs,
linux-9060xt-infr). So a 64-row tile in 32 KiB (output kept in the coopmat
accumulators, about 25 KB, bit-identical by design) was not built.

This is the run the "What the profiles say" section gives as the
`radv-rdna4-flash-bm32` row's "6.5 to 10% faster" (seen from the other side:
pp512 +6.5% at d8192 and +9.9% at d32768 for the 32-row tile, the flash kernel's
time 9.9% and 10.4% shorter; `CHANGELOG.md`, Mesa RADV 25.3.5, release at `main`
14549709). The "7 to 8% slower" of "The split count and the tile" is a separate,
later run of the same comparison, and the Mesa 26.3.1 re-measure is a third.

### Split-K window and tile defaults

2026-12-02; driver not stated in the source. Qwen3-0.6B Q4_K_M pp512 with
`INFR_TUNE_NO_ROWS=1`, under `agent-lock perf`; the card's `llc` is 102,112,680
B (97.4 MiB).

- `split_k.scale_by_cu`: generic `false` 13,053 t/s against `true` 12,649
  (−3.1%).
- `split_k.fixed_grid` (with `scale_by_cu=false`, interleaved in one window):
  128 (generic) 13,056 t/s, 256 13,347 t/s, 512 13,368 t/s. So 256 and 512 both
  beat 128 by ≈ 2.2%, and 512 is +0.2% over 256; 64 (an earlier run) was 11,780
  t/s.
- The Raphael iGPU (`llc` 410,528 B = 0.4 MiB), same cell and flags:
  `split_k.scale_by_cu` is flat (559.3 against 559.3); `split_k.fixed_grid` 128
  = 558.5, 256 = 559.3, 512 = 559.4, so 256 and 512 are best-or-tied there and
  256 against 512 is flat. At this measurement a generic default of 256 (or 512)
  would beat 128 on the XTX and be best-or-tied on the Raphael, so the same
  values win at both cache sizes and the choice is not an `llc_bytes`-derived
  rule. No separate GEMM tile parameter exists (the tile is chosen by the kernel
  and the shape), so there is nothing tunable to derive from `llc` for the "tile
  defaults" half.
- One model, pp512, no accuracy check yet. Owner decision (2026-12-02): do not
  move the 128/256/512 default now, since the choice may get better or worse as
  other kernel work lands; re-measure it once the current kernel work is in,
  then decide. Any move needs the tolerance gate, because split-K reorders the
  reduction and the output bits move.

### DeepSeek-V2-Lite MLA scalar tier

Re-measured 2026-08-12 on the RX 7900 XTX under RADV;
`JenniSD/DeepSeek-V2-Lite-Chat-Q4_K_M-GGUF`; oracle `llama-bench` Vulkan,
`build: c629da5 (417)`. infr rows are the means of three reps with the arms
alternated (`INFR_NO_MLA_SG` toggled between reps):

| bench       | before (scalar `mla`) | after (`mla_sg`)       | gain | llama.cpp Vulkan | diff vs llama |
| ----------- | --------------------- | ---------------------- | ---: | ---------------- | ------------: |
| pp512       | 965.8 [963.3–969.7]   | 1035.5 [1030.2–1042.8] |  +7% | 4470.77 ± 100.32 |          -77% |
| pp2048      | 671.3 [670.6–672.0]   | 851.1 [847.2–855.4]    | +27% | 4001.94 ± 13.56  |          -79% |
| tg64        | 111.6 [111.5–111.8]   | 128.7 [127.9–129.4]    | +15% | 225.73 ± 7.17    |          -43% |
| tg64 @ 2048 | 6.3 [6.3–6.3]         | 11.9 [11.9–11.9]       | +89% | 216.52 ± 2.95    |          -95% |

### The held-K MLA variant

Entry dated 2026-08-11, re-measured 2026-08-12. DeepSeek-V2-Lite-Chat Q4_K_M on
the RX 7900 XTX under RADV; holding the fetched K across the barrier at
`MLA_SG_KB` = 8, against the shipped re-reading form:

| Metric    | Held-K | Change against shipped |
| --------- | ------ | ---------------------- |
| pp512     | 857.2  | −18%                   |
| pp2048    | 955.3  | +12%                   |
| tg64      | 130.9  | —                      |
| tg64@2048 | 13.8   | +17%                   |

The shipped form regresses nothing; the trade was not taken.

## Deep context, 16k and 32k — the three fixes (2026-12-03)

The numbers are in `devices/rx7900xtx-radv.md` at `0896dcde` ("2026-12-02 /
2026-12-03 sweep"); this is what was wrong and what each change bought, measured
on Qwen3-1.7B Q4_K_M unless said otherwise.

### The split-chunk fix (2026-12-03) and what it bought

A 4/8/16-row suffix prefill at 32k depth spent **92%** of its device time in
`attn_partial_bda` (1.49 ms per layer against 82 µs at 4k — 18× for 7.8× the
depth), because the split-K chunk policy capped a chunk at 512 keys while the
kernel stages 1024: past a 16k span the chunk stopped growing and the count grew
instead, doubling the partials. `ATTN_SPLIT.max_chunk` is now the kernel's own
stage bound, so the chunk keeps growing with depth (32k span: 1000-key chunks,
32 of them, instead of 63).

Before → after on this box (`infr bench` and `infr compare`, m = rows):

| model         |       pp2@32k |       pp4@32k |       pp8@32k |  pp16@32k |
| ------------- | ------------: | ------------: | ------------: | --------: |
| Qwen3-0.6B    | 179 → **270** | 184 → **328** | 186 → **317** | 295 → 296 |
| Qwen3-1.7B    | 164 → **253** | 178 → **301** | 179 → **290** | 294 → 292 |
| Qwen3-8B Q6_K |   53 → **82** |  60 → **112** |  67 → **108** | 137 → 138 |

**pp16@32k did not move, and that is a second tier**: rows ≥ 16 take the
rows-batched `attn_partial_mrows_c256`, whose chunk is a fixed build define (256
keys), so the policy change cannot reach it. Measured separately, that tier is
already the right one: 289.4 t/s for the shipped `mrows` kernel against 241.8
for the per-row split path and 228.0 with a 512-key chunk at pp16/32k (1.7B), so
the remaining cost is the kernel, not the tier.

As of 2026-12-03 the 16-row cell takes the flash tier of the section below, so
the 289.4 t/s comparison above is closed (1.7B `pp16@32k` 288.5 → 594.4 t/s
there); the current reading, from 2026-12-21: `pp16@d32k` is 1,517 against 834
t/s (1.820×) on Qwen3-0.6B, 1,330 against 641 (2.073×) on 1.7B and 487 against
274 (1.781×) on 8B Q4_K_M
([`devices/rx7900xtx-radv.md`](devices/rx7900xtx-radv.md) at `f65ba697`, run 5).

### The flash tier at depth (2026-12-03): what pp8/pp16 were missing

With the chunk at the kernel's bound, a profile put the whole short-suffix
prefill on `attn_partial`: 125.7 of 137.1 ms (91.7%) at 8 rows on Qwen3-1.7B,
and 13.96 of 16.6 ms (84.3%) on Qwen3-8B Q6_K. The coopmat flash prefill
(`attn_flash_partial`) does the same work faster, but two gates kept it away
from these rows. `attn_flash.min_rows` — the row floor — was 24, and the tier's
KV read is padded to its 64-row tile, so a 32000-token cache (32024 rows) could
not hold the 32064 rows a 32008-key span reads. Vulkan simply never aligned its
KV rows the way Metal does (`infr_metal::policy::KV_ROW_ALIGN`); the backend now
rounds to its largest attention tile for a context of `attn_flash.min_kv_deep`
keys or more (a shallower cache keeps its rows: padded, its last prefill chunk
moved from the f32 split-K partial to the f16 three-pass coopmat tier, which the
synthetic f32 tolerance row does not admit), so the flash tier is read-fit at
every depth the short-suffix rows reach it, and the row floor is 8.

The floor is 8 and not lower because flash loses below it, and it is paired with
a `rows * KV heads ≥ 64` gate because the fixed cost is amortized over those
tiles — measured at a 32k depth:

| model (KV heads)  | pp8 before | pp8 after | pp16 before | pp16 after |
| ----------------- | ---------: | --------: | ----------: | ---------: |
| Qwen3-0.6B (8)    |      313.2 | **341.9** |       294.7 |  **636.0** |
| Qwen3-1.7B (8)    |      289.4 | **311.3** |       288.5 |  **594.4** |
| Qwen3-8B Q6_K (8) |      108.4 | **116.8** |       137.8 |  **246.3** |
| Qwen3-30B-A3B (4) |      114.1 |     114.1 |       142.7 |  **158.4** |

At a 16k depth the same cells moved with it: 0.6B pp8/pp16 560.5 / 1005.8, 1.7B
470.9 / 869.8, 8B 198.0 / 382.9 t/s.

Rows below the floor stay on the split-K partial, which is right: 2 and 4 rows
with flash are 85.3 and 167.4 t/s against 253.4 and 301.5 (1.7B, 32k), and the
4-KV-head MoE's 8 rows lose 11% (100.7 against 113.9) while its 16 rows win 12%.
On 2026-12-03 the iGPU was held to the 24-row floor by the row
`radv-igpu-flash-min-rows` (9950X3D iGPU, Mesa 26.3.1 RADV, `7a706517`, one pair
per shape, before `attn_nc_fa`'s two-head build): with 8 it ran pp8 10.6 against
14.7 t/s and pp16 24.4 against 31.6 at an 8k depth, and with the row applied it
was back to 14.8 / 31.7. **The row is gone as of 2026-12-07**: re-measured with
the two-head `attn_nc_fa` tile in place, 8 wins on both RADV iGPUs, pp8 17.50 →
17.91 t/s (+2.3%) and pp16 35.93 → 42.40 (+18.0%) on the 9950X3D
([`devices/raphael-radv-ddr5-6000-64gb.md`](devices/raphael-radv-ddr5-6000-64gb.md)),
12.12 → 13.28 (+9.6%) and 26.58 → 33.54 (+26.2%) on the Ryzen 5 7600
([`devices/raphael-radv-ddr5-5600-32gb.md`](devices/raphael-radv-ddr5-5600-32gb.md)),
(24-row floor to 8-row floor, pp8 and pp16 at d8192, Qwen3-1.7B Q4_K_M). Every
RADV iGPU now takes the default 8-row floor.

**Detail of the 2026-12-07 Ryzen 5 7600 A/Bs.** Moved here on 2026-12-15 from
`perf/devices/raphael-radv-ddr5-5600-32gb.md`; the A/Bs stay there.

Two tuning decisions on this iGPU (Vulkan1 on the RX 9060 XT box), both from one
run on 2026-12-07 between 11:24 and 14:41 +08:00. Decisions: the row
`radv-igpu-flash-min-rows` (`attn_flash.min_rows` = 24 on every RADV iGPU) was
deleted (`d09859d6`), so the default 8-row floor applies; `attn_nc_fa.gqa_heads`
gets no row.

The ranges do not overlap at either shape. A profile of Qwen3-1.7B pp16 at d8192
(`INFR_PROF_OPS=1`, `--dev Vulkan1 -p 16 -n 0 -d 8192 -r 1`) confirmed the
dispatches: `24` ran `attn_partial_mrows_c256_bda` and `attn_combine` (12 each),
`8` ran `attn_nc_fa_hd128_g2` (12). The row's own evidence (2026-12-03,
`7a706517`, one pair per shape, before `attn_nc_fa`'s two-head build) read the
other way, pp8 14.7 → 10.6 and pp16 31.6 → 24.4 t/s for 8 against 24, and no
longer holds. The 9950X3D iGPU gives the same answer
([`devices/raphael-radv-ddr5-6000-64gb.md`](devices/raphael-radv-ddr5-6000-64gb.md)).
The decision follows the two iGPUs measured: 8 wins on both, so the row is gone
and the default stands for every RADV iGPU.

Flat: every cell is within 0.8% of `1` except Qwen3-1.7B pp512 d0, where `2`
reads −2.0% from one slow run (203.93 t/s, against 211.35 in its other round)
and its rep range (203.83 to 211.44) overlaps `1`'s (210.92 to 212.59). Qwen3-8B
does not move (−0.5% to +0.4%). Dispatches (`INFR_PROF_OPS=1`,
`--dev Vulkan1 -p 512 -n 0 -d 0 -r 1`): `1` runs `attn_nc_fa_hd128`, `2` and (on
Qwen3-0.6B) `4` run `attn_nc_fa_hd128_g2`, and on Qwen3-8B `4` runs
`attn_nc_fa_hd128_g4` (73 dispatches). The default `2` stays, since `1`, `2` and
`4` are level here, and no row is added; `4` stays behind `attn_nc_fa.gqa_heads`
under the keep-a-correct-kernel rule.

**2026-12-03: the prefill's O in the loop-carried accumulators.**
`attn_flash_warp` keeps the output tile in a 32 KB shared slab, reloads it into
the accumulators every 64-key block and rescales it there; `attn_flash_own`
holds it in the accumulators across the whole KV loop and scales it through a
per-subgroup scratch when any row's correction moved. Output is bit-identical on
five shapes (2/4/8 splits, 33k keys, masked-V) by
`attn_flash_warp_bm32_matches_bm64_bitwise`, and the tile's shared memory falls
from 62,208 to 37,632 B at 64 rows. Qwen3-8B Q6_K, three alternated rounds:
pp32000 1495.4 / 1487.3 / 1486.5 → 1546.9 / 1543.0 / 1542.6 t/s (+3.7%) and
pp8@d32000 116.8 / 116.3 / 116.1 → 123.7 / 122.5 / 122.9 (+5.7%). The row
`radv-rdna3-flash-row-own` turns it on for the discrete RDNA3 parts it was
measured on.

**The same switch under the AMD Windows driver (2026-12-04).** On the RX 7900
XTX under AMD Windows driver 2.0.353 (`AMD_PROPRIETARY`, driverVersion
0x800161), which reports 32 KB of compute shared memory and so runs the 32-row
tile (31,104 B for `attn_flash_warp_bm32`, 18,816 B for `attn_flash_own_bm32`),
the accumulator-O build gains far more at depth than it did under RADV. Command:
`infr --config <empty file> bench --dev Vulkan0 MODEL --ctx 34000 -p P -n 0 -d D -r R --json`
with `INFR_TUNE=attn_flash.row_own=false|true`, release at main `fb6506d1`,
three alternated rounds (false, true / true, false / false, true) under
`agent-lock perf`, `-r 3` at d0 and `-r 1` at depth (round 1 of the Qwen3-1.7B
depth cells `-r 2`). Each cell lists the three rounds' t/s, then the mean:

| Model             | Cell         | `row_own = false`                       | `row_own = true`                        | Change |
| ----------------- | ------------ | --------------------------------------- | --------------------------------------- | ------ |
| Qwen3-1.7B Q4_K_M | pp512 d0     | 10817.78 / 10953.65 / 10610.47: 10794.0 | 11252.17 / 11209.16 / 11296.35: 11252.6 | +4.2%  |
| Qwen3-1.7B Q4_K_M | pp512 d16384 | 1813.19 / 1719.76 / 1715.92: 1749.6     | 2348.77 / 2355.37 / 2354.79: 2353.0     | +34.5% |
| Qwen3-1.7B Q4_K_M | pp512 d32768 | 926.59 / 927.07 / 925.81: 926.5         | 1285.59 / 1290.16 / 1290.71: 1288.8     | +39.1% |
| Qwen3-1.7B Q4_K_M | pp8 d32768   | 68.92 / 68.59 / 68.86: 68.79            | 108.52 / 108.51 / 108.36: 108.46        | +57.7% |
| Qwen3-1.7B Q4_K_M | pp16 d32768  | 153.04 / 135.91 / 136.85: 141.93        | 212.96 / 213.24 / 213.41: 213.20        | +50.2% |
| Qwen3-8B Q6_K     | pp512 d0     | 2706.28 / 2658.56 / 2676.60: 2680.5     | 2711.73 / 2779.47 / 2694.06: 2728.4     | +1.8%  |
| Qwen3-8B Q6_K     | pp512 d16384 | 624.77 / 621.41 / 620.98: 622.4         | 838.90 / 841.83 / 839.02: 839.9         | +35.0% |
| Qwen3-8B Q6_K     | pp512 d32768 | 357.34 / 359.73 / 360.61: 359.2         | 501.79 / 500.66 / 498.50: 500.3         | +39.3% |
| Qwen3-8B Q6_K     | pp32000      | 667.16 / 666.62 / 666.05: 666.6         | 885.51 / 883.16 / 888.05: 885.6         | +32.8% |
| Qwen3-8B Q6_K     | pp8 d32768   | 39.56 / 39.56 / 39.56: 39.56            | 53.44 / 53.36 / 53.29: 53.36            | +34.9% |
| Qwen3-8B Q6_K     | pp16 d32768  | 78.16 / 78.29 / 78.29: 78.25            | 105.68 / 105.54 / 105.49: 105.57        | +34.9% |

A per-op profile (`INFR_PROF_OPS=1`, Qwen3-1.7B pp512 at d32768, one run per
value) puts the gain in the flash kernel: `attn_flash_warp_bm32` takes 18.4 ms a
dispatch (516.3 ms over 28, 93.7% of the device time) and `attn_flash_own_bm32`
12.9 ms (360.8 ms, 91.2%). The output is bit-identical
(`attn_flash_warp_bm32_matches_bm64_bitwise`). The row
`amd-proprietary-rdna3-flash-row-own` turns it on for discrete RDNA3 under that
driver; the integrated RDNA2 part and RDNA4 under it are unmeasured.

**2026-12-04: subgroups that own their rows (`attn_flash_sg`).**
`attn_flash.sg_rows` routes the bound f16 `hd == 128` coopmat flash prefill to
`attn_flash_sg`, where each of a workgroup's four subgroups owns 16 query rows
outright: O stays in loop-carried accumulators, S and P share a 4 KB
per-subgroup slab (16 KB total shared memory, no workgroup barrier in the key
loop), and `attn_flash_softmax.glsl` (`precise float fs_s`) keeps the output
bit-identical to `attn_flash_warp`, `attn_flash_warp_bm32` and `attn_flash_own`
(`attn_flash_sg_matches_warp_bitwise`). The row `radv-rdna4-flash-sg-rows` turns
it on for AMD RDNA4 under RADV (RX 9060 XT, Mesa 25.3.5, `attn_flash_warp_bm32`
→ `attn_flash_sg`: Qwen3-1.7B Q4_K_M pp512 1531.9 → 2214.3 t/s at d32768,
+44.5%; Qwen3-8B Q4_K_M pp512 530.8 → 775.3 t/s at d32768, +46.0%). Re-measured
on Mesa 26.3.1 (2026-12-07, three alternated rounds of `-r 3`) the row held, by
more at depth: Qwen3-1.7B 1860.76 → 3297.83 t/s at d32768 (+77.2%), Qwen3-8B
616.74 → 997.13 (+61.7%); the per-run figures and the d0 and d8192 cells are in
[`devices/rx9060xt-radv.md`](devices/rx9060xt-radv.md), and the unexplained fast
first run at Qwen3-1.7B d0 is under "Notes on the 2026-12-07 re-measure of the
three RDNA4 RADV rows" above.

On the RX 7900 XTX under AMD Windows driver 2.0.353 (`AMD_PROPRIETARY`,
0x800161), A/B of `INFR_TUNE=attn_flash.sg_rows=false|true`
(`attn_flash_own_bm32` → `attn_flash_sg`, three alternated ABBAAB rounds under
`agent-lock perf`) wins across the depth cells at the cost of -4.4% on shallow
1.7B `pp512@d0`:

| Model             | Cell         | `sg_rows = false`                       | `sg_rows = true`                        | Change |
| ----------------- | ------------ | --------------------------------------- | --------------------------------------- | ------ |
| Qwen3-1.7B Q4_K_M | pp512 d0     | 11255.93 / 11208.69 / 11065.52: 11176.7 | 10759.59 / 10556.36 / 10727.95: 10681.3 | -4.4%  |
| Qwen3-1.7B Q4_K_M | pp512 d16384 | 2357.27 / 2346.54 / 2336.12: 2346.6     | 2740.29 / 2719.33 / 2741.96: 2733.9     | +16.5% |
| Qwen3-1.7B Q4_K_M | pp512 d32768 | 1287.78 / 1288.44 / 1288.08: 1288.1     | 1523.26 / 1519.28 / 1520.75: 1521.1     | +18.1% |
| Qwen3-1.7B Q4_K_M | pp8 d32768   | 108.41 / 108.35 / 108.49: 108.42        | 109.30 / 108.79 / 117.56: 111.88        | +3.2%  |
| Qwen3-1.7B Q4_K_M | pp16 d32768  | 212.34 / 212.96 / 213.30: 212.87        | 213.24 / 212.04 / 212.58: 212.62        | -0.1%  |
| Qwen3-8B Q6_K     | pp512 d0     | 2727.66 / 2687.69 / 2717.11: 2710.8     | 2698.62 / 2709.41 / 2695.04: 2701.0     | -0.4%  |
| Qwen3-8B Q6_K     | pp512 d16384 | 835.07 / 832.60 / 839.86: 835.8         | 919.47 / 917.12 / 920.67: 919.1         | +10.0% |
| Qwen3-8B Q6_K     | pp512 d32768 | 500.37 / 500.80 / 499.69: 500.3         | 543.51 / 538.62 / 543.80: 542.0         | +8.3%  |
| Qwen3-8B Q6_K     | pp32000 d0   | 889.62 / 887.41 / 888.44: 888.5         | 914.09 / 912.33 / 914.82: 913.8         | +2.8%  |
| Qwen3-8B Q6_K     | pp8 d32768   | 53.42 / 53.34 / 53.32: 53.36            | 67.56 / 67.59 / 67.66: 67.60            | +26.7% |
| Qwen3-8B Q6_K     | pp16 d32768  | 105.48 / 105.35 / 105.50: 105.44        | 131.04 / 132.63 / 132.62: 132.10        | +25.3% |

A per-op profile (`INFR_PROF_OPS=1`, Qwen3-1.7B pp512 at d32768) shows
`attn_flash_own_bm32` at 12.9 ms/dispatch (361.4 ms over 28, 91.3% of device
time, 1277.8 t/s) dropping to `attn_flash_sg` at 10.7 ms/dispatch (299.3 ms over
28, 89.7%, -17.2%, 1513.8 t/s). The row `amd-proprietary-rdna3-flash-sg-rows`
turns it on for discrete RDNA3 under AMD Windows.

On the RX 7900 XTX under Mesa RADV 26.3.1 (`Vulkan0`, release build of
`bf49abc7`, 2026-12-17), A/B of `INFR_TUNE=attn_flash.sg_rows=false|true`
against `attn_flash.row_own=true` (`attn_flash_own` 64-row tile →
`attn_flash_sg`, ABBA order `false true true false`, `-r 3` / `-r 2` for
`pp32000`, `--ctx 34000`, under `gatr perf`, 1-min load 2.19 start and 0.36 end)
wins across every prompt-heavy and deep cell (+12.9% to +44.5%) with a small
-3.4% loss on 0.6B `pp8@d16384`:

| Model             | Cell         | `sg_rows = false`           | `sg_rows = true`            | Ratio | Change |
| ----------------- | ------------ | --------------------------- | --------------------------- | ----: | -----: |
| Qwen3-0.6B Q4_K_M | pp2048@d0    | 31984.26/31965.01: 31974.63 | 36369.61/36460.66: 36415.14 | 1.139 | +13.9% |
| Qwen3-0.6B Q4_K_M | pp512@d16384 | 6206.75/6180.10: 6193.43    | 8954.82/8942.97: 8948.90    | 1.445 | +44.5% |
| Qwen3-0.6B Q4_K_M | pp512@d32768 | 3427.88/3410.90: 3419.39    | 4582.90/4576.11: 4579.50    | 1.339 | +33.9% |
| Qwen3-0.6B Q4_K_M | pp8@d16384   | 715.10/713.90: 714.50       | 686.13/693.78: 689.95       | 0.966 |  -3.4% |
| Qwen3-0.6B Q4_K_M | pp16@d16384  | 1248.67/1230.79: 1239.73    | 1239.30/1229.42: 1234.36    | 0.996 |  -0.4% |
| Qwen3-0.6B Q4_K_M | pp16@d32768  | 732.08/728.58: 730.33       | 732.06/739.48: 735.77       | 1.007 |  +0.7% |
| Qwen3-0.6B Q4_K_M | pp32000@d0   | 6585.52/6586.65: 6586.09    | 8758.58/8768.85: 8763.72    | 1.331 | +33.1% |
| Qwen3-8B Q4_K_M   | pp2048@d0    | 3701.82/3692.62: 3697.22    | 3790.12/3796.02: 3793.07    | 1.026 |  +2.6% |
| Qwen3-8B Q4_K_M   | pp512@d16384 | 1663.12/1662.23: 1662.67    | 2021.19/2023.33: 2022.26    | 1.216 | +21.6% |
| Qwen3-8B Q4_K_M   | pp512@d32768 | 1076.94/1078.43: 1077.68    | 1284.35/1283.95: 1284.15    | 1.192 | +19.2% |
| Qwen3-8B Q4_K_M   | pp16@d16384  | 433.08/440.63: 436.86       | 500.68/504.95: 502.81       | 1.151 | +15.1% |
| Qwen3-8B Q4_K_M   | pp16@d32768  | 278.95/279.66: 279.31       | 328.40/326.59: 327.50       | 1.173 | +17.3% |
| Qwen3-8B Q4_K_M   | pp32000@d0   | 1731.31/1729.86: 1730.59    | 1954.41/1952.63: 1953.52    | 1.129 | +12.9% |

`attn_flash_sg_matches_warp_bitwise` passes all 9 shapes on `Vulkan0`
(bit-identical to `attn_flash_warp`, `attn_flash_warp_bm32` and
`attn_flash_own`). The row `radv-rdna3-flash-sg-rows` turns it on for discrete
RDNA3 under RADV (`devices/rx7900xtx-radv.md` at `f65ba697`).

### GQA-folded flash prefill on AMD Windows (`attn_flash.gqa_fold`, 2026-12-04)

The GQA fold (`attn_flash_own_fold{,_bm32,_bm16}`, `attn_flash.gqa_fold`) folds
the `g = nh / nkv` query heads of one KV head into consecutive tile rows and
raises the split-K count up to 32 (`attn_flash.fold_max_splits`) to refill the
shrunken grid across all 96 CUs. On `Vulkan0` (RX 7900 XTX, AMD Windows driver
`2.0.353`, `attn_flash.sg_rows=true`), 3 alternated ABBAAB rounds (`-r 1`)
across 15 cells:

| Cell            | `rows * nkv` | `off` (med t/s) | `on` (med t/s) |    Diff |
| --------------- | -----------: | --------------: | -------------: | ------: |
| `0.6B pp8@16k`  |           64 |           219.3 |          658.8 | +200.4% |
| `0.6B pp16@16k` |          128 |           414.6 |          712.9 |  +72.0% |
| `0.6B pp8@32k`  |           64 |           115.5 |          418.3 | +262.2% |
| `0.6B pp16@32k` |          128 |           229.2 |          418.7 |  +82.7% |
| `1.7B pp8@16k`  |           64 |           198.9 |          550.8 | +176.9% |
| `1.7B pp16@16k` |          128 |           381.1 |          687.9 |  +80.5% |
| `1.7B pp8@32k`  |           64 |           109.3 |          373.8 | +242.0% |
| `1.7B pp16@32k` |          128 |           213.2 |          402.6 |  +88.8% |
| `8B pp2@32k`    |           16 |            81.0 |           62.1 |  -23.3% |
| `8B pp4@32k`    |           32 |           107.4 |          127.4 |  +18.6% |
| `8B pp8@32k`    |           64 |            67.7 |          131.7 |  +94.5% |
| `8B pp16@32k`   |          128 |           132.2 |          206.9 |  +56.5% |
| `8B pp32000`    |         8192 |           910.9 |          912.0 |   +0.1% |
| `30B pp8@16k`   |           32 |           191.8 |          162.6 |  -15.2% |
| `30B pp16@16k`  |           64 |           170.3 |          234.3 |  +37.6% |

Every cell already admitted by `flash_row_gate` (`rows * nkv >= 64`, 10/10
cells) wins by +37.6% to +262.2% while `8B pp32000` stays flat (+0.1%, routed to
`attn_flash_sg`). Admitting `rows * nkv < 64` off `attn_partial` regressed
`8B pp2@32k` (-23.3%) and `30B pp8@16k` (-15.2%), so
`adapter/lower/attention/route.rs` keeps `flash_geom` gated on `flash_row_gate`.
The row `amd-proprietary-rdna3-flash-gqa-fold` turns it on for discrete RDNA3
under AMD Windows, and `radv-rdna3-flash-gqa-fold` turns it on for discrete
RDNA3 under RADV (2026-12-17, +20.5% to +139.2% on `pp8`/`pp16` at
`d16384`/`d32768` across Qwen3-0.6B/1.7B/8B; `devices/rx7900xtx-radv.md` at
`f65ba697`).

### The rows-batched tier at 8 rows (2026-12-03)

Qwen3-30B-A3B has 4 KV heads, so 8 query rows are 32 row-head tiles — below the
flash prefill's floor — and the rows-batched `attn_partial_mrows` tier started
at 12 rows, which left that cell on the per-row split-K grid that re-reads the
whole 32k span once a row. Admitted at 8 rows (`14430f2a`) where flash refuses
for exactly that reason (`hd == 128`, a deep cache,
`rows × KV heads < FLASH_MIN_HEAD_ROWS`): the MoE's pp8 is 113.8 → 140.0 / 138.9
t/s at d=32000 (+22.8%, 0.49× → 0.60× of llama.cpp) and 183.8 → 212.1 at
d=16000. The dense models are untouched because flash takes their 8 rows first
(1.7B 346.7, 8B 122.5 t/s, both unchanged), and 2- and 4-row shapes stay on the
per-row grid, where forcing this tier costs (8B pp2 81.0 → 54.7 t/s).

**The iGPU did not regress.** Same cells on the Raphael (`INFR_DEV=Vulkan1`,
`-r 1`) with the pre-fix and post-fix binaries: pp512 232.3 vs 232.4 t/s,
pp8@d8192 14.6 vs 14.8, pp16@d8192 31.9 vs 32.1, tg64@d8192 19.5 vs 19.5.

The two fixes above move the depth rows of all four models, with the tables
re-measured after them (the MoE's pp8/pp16 cells are post-fix; its context-load
and decode rows are from the first run).

**What still loses at depth:** Qwen3-8B Q6_K's context load (0.88–0.93×) and its
2- and 4-row suffixes (0.78× / 0.62× at 32k, where the split-K partial is still
the only tier); and the MoE at every depth and shape (0.49–0.85×,
[`moe-gap-rx7900xtx`](../backlog/moe-gap-rx7900xtx.md)'s gap under RADV where
the experts' int8 prefill tier stays off — and its first run's placement was not
captured, so whether it paged at 32k is unrecorded). Its 2-row suffix at 32k (90
t/s against 130) and its 8-row one (114 against 232) are the widest, and both
are below the flash tier's row floor.

## The MoE's gap under RADV (2026-12-04)

Qwen3-30B-A3B Q4_K_M is the one model of the four-model set behind llama.cpp on
every shape, and it is behind by more at depth than at the surface. From
`devices/rx7900xtx-radv.md` at `0896dcde` ("2026-12-02 / 2026-12-03 sweep"):
`pp512` 0.94×, `tg128` 0.90×, `tg64@d4096` 0.92×, `pp4@d4096` 1.02×; the context
loads 0.85× at 16k and 0.80× at 32k; decode at depth 0.79× / 0.65×; and the
short prefills 0.85 / 0.76 / 0.75 / 0.74× at 16k and 0.69 / 0.59 / 0.60 / 0.65×
at 32k for 2, 4, 8 and 16 rows — 8 rows being the worst until the rows-batched
tier was admitted there on 2026-12-03 (113.8 → 140.0 t/s).

**Where the time goes.**
`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 infr bench ... -p 8 -n 0 -d 32000` on the
RX 7900 XTX under RADV, one dispatch per layer:

| op                             | share | dispatches | per dispatch |
| ------------------------------ | ----: | ---------: | -----------: |
| `attn_partial_bda`             | 74.1% |         14 |      1.03 ms |
| `native_idm_q4k` (expert GEMV) | 11.3% |         34 |      65.0 µs |
| `native_idm_q6k` (expert GEMV) |  7.7% |          8 |     187.0 µs |
| everything else                |  6.9% |        272 |  under 18 µs |

So the MoE's short prefill is its attention, not its experts — the opposite of
what the model's name suggests, and the reason the 8-row fix was a tier choice
(`batched_attn_ok`) rather than a kernel.

**Why the experts are not the first suspect, yet.** Under the AMD Windows driver
the experts' int8 coopmat prefill tier runs, and
[`moe-gap-rx7900xtx`](../backlog/moe-gap-rx7900xtx.md)'s Windows profile put the
distance elsewhere; under RADV that tier is **off**, because it lost 11.5% on
Qwen3-1.7B Q4_K_M and 7.5% on Qwen3-8B Q6_K (`docs/kernel-tuning/gemm.md`, the
`gemm_i8cm_kq` RADV paragraph; it passes its parity, so this is a RADV
throughput result, not an accuracy one). That measurement was of the dense GEMM,
not the expert GEMV, so whether an int8 expert tier would pay under RADV is
**unmeasured** — it is the one experiment that could move the MoE's prefill
without touching attention.

**What is left, in order:**

1. Measure the experts' int8 tier on the MoE itself under RADV (the dense result
   does not transfer: the expert GEMV's shape and its routing differ).
2. The attention share is still 74% at 8 rows, and that tier is the split-K
   partial: the GQA fold (parked on `wip/plan27-s5-gqa-fold`) is what would move
   it, since the MoE's 4 KV heads are what keeps it off the flash tier.
3. Decode (0.90× shallow, 0.65× at 32k) has no profile in this doc yet; take one
   before attributing it.

## The AMD Windows driver at depth: the RX 9060 XT and the Ryzen 5 7600 iGPU

Moved here on 2026-12-15 from `perf/devices/rx9060xt-amdwin.md` and
`perf/devices/raphael-amdwin-ddr5-5600-32gb.md`.

### Attention kernels of the short turns at 32k, RX 9060 XT (2026-12-14)

From "2026-12-14 — attention kernels of the short turns at 32k" on
`perf/devices/rx9060xt-amdwin.md`.

Which attention kernel the 2- to 16-row prefill takes at depth, measured on the
RX 9060 XT machine after the 2026-12-14 sweep (runs 1 and 2 of
`perf/devices/rx9060xt-amdwin.md`).

- Build: the sweep's release build, `633b548e`. Device: `Vulkan0`, RX 9060 XT,
  AMD Windows driver (driverVersion 2.0.416).
- Command, for P = 2, 4, 8 and 16, one run each:
  `INFR_DEV=Vulkan0 INFR_PROF_OPS=1 infr --config <empty.toml> bench <Qwen3-1.7B-Q4_K_M.gguf> -p P -n 0 -d 32768 -r 1`.
  The runs were wrapped in `gatr job`, not taken under the perf lock, so the
  per-op times are not a perf-lock measurement. The profiler slows the run, so
  no `t/s` is quoted: only the attention kernel the per-op report names and its
  average time per dispatch, over 28 dispatches (one per layer).

| P   | Attention kernel       | Average per dispatch | Share of GPU time |
| --- | ---------------------- | -------------------: | ----------------: |
| 2   | `attn_partial_bda`     |             992.8 µs |             88.0% |
| 4   | `attn_partial_bda`     |            1800.4 µs |             92.0% |
| 8   | `attn_flash_warp_bm32` |             914.8 µs |             79.8% |
| 16  | `attn_flash_warp_bm32` |             919.7 µs |             76.4% |

`infr tune show --dev Vulkan0` reports `attn_mrows.min_rows` 12,
`attn_mrows.min_kv` 8192 and `attn_flash.min_rows` 8, all at their defaults,
with no `AMD_PROPRIETARY` row setting them.

What it shows: `attn_partial_bda` takes 1.8x the time per dispatch at 4 rows
that it takes at 2 (one decode pass per row), and `attn_mrows` is not taken
below its `min_rows` default of 12. `attn_flash_warp_bm32` takes nearly the same
time at 8 and 16 rows. So on this cell, the 1.7B at 32k, a `min_rows` row can
reach only 2 to 7 rows, and `pp8` and `pp16` spend 76% to 80% of their GPU time
in `attn_flash_warp_bm32`. llama.cpp's attention time was not measured. The
other models and depths were not profiled.

**Repeated on driver 26.12.1 (2027-01-02)**, the same commit, rebuilt, and the
same command, under `gatr perf`: `attn_partial_bda` 987.1 µs at P = 2 and
1,797.7 µs at P = 4, as before; `attn_flash_warp_bm32` 1,058.3 µs at P = 8 and
1,070.7 µs at P = 16, 16% more
([known issue](../known-issues.md#amds-windows-driver-26121-slows-a-coopmat-attention-shader)).

### The split-K partial's cost per dispatch at 32k (`a1381780`, 2026-12-03)

Open work: [`short-turns-at-depth`](../backlog/short-turns-at-depth.md). The
figures are as `a1381780` recorded them, measured before 8 rows moved to flash
and not re-measured. RX 7900 XTX under RADV,
`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 infr bench <model> -p 8 -n 0 -d 32000`
(depth 32,000). Qwen3-1.7B at 8 rows: `attn_partial_bda` takes 125.7 ms of 137.1
ms, which is 1.5 ms per dispatch for a 32k-key span, against llama.cpp finishing
the same 8-row prefill in 11.7 ms (0.42 ms a layer).

**The batched route against the split-K partial on 2 to 4 rows (2026-12-20).**
RX 7900 XTX, Mesa RADV 26.3.2, release build of `c9230ca6`, an
`attn_mrows.min_rows` A/B under `gatr perf`, the default `12` against `4`, `3`
and `2`, ubatch 1024:
`infr bench <model> --dev Vulkan0 -p P -d 32768 -r 5 --ctx 33280 --json --set kernels.vulkan.tune.attn_mrows.min_rows=N`.
Q4_K_M models, `t/s`, each the mean of two readings of five reps:

| Cell       | Model | `12`  | `4`   | `3`   | `2`   |
| ---------- | ----- | ----- | ----- | ----- | ----- |
| pp4@d32768 | 0.6B  | 303.7 | 264.0 | 261.1 | 260.3 |
| pp4@d32768 | 1.7B  | 291.2 | 246.6 | 251.3 | 251.0 |
| pp4@d32768 | 8B    | 114.1 | 109.0 | 109.9 | 109.6 |
| pp2@d32768 | 0.6B  | 259.4 |       |       | 133.4 |
| pp2@d32768 | 1.7B  | 236.7 |       |       | 128.6 |
| pp2@d32768 | 8B    | 94.6  |       |       | 57.9  |

At 2 rows only `min_rows=2` changes the route. So the default `min_rows` stayed
on this card (other devices have rows that lower it). Its 4-row turns have since
moved to the flash tier by `radv-rdna3-flash-few-rows` (2026-12-25).

### Short-turn cells at 16k and 32k, RX 9060 XT (2026-12-08 sweep)

Open work: [`short-turns-at-depth`](../backlog/short-turns-at-depth.md). RX 9060
XT, AMD Windows driver 2.0.416, Qwen3-0.6B / 1.7B / 8B, infr / llama.cpp t/s
(ratio), from the 2026-12-08 sweep. The 8B Q6_K cells are run 3 of
`perf/devices/rx9060xt-amdwin.md`; the 0.6B and 1.7B cells are superseded by
later sweeps there and exist only here and in `docs/backlog.md` at `90540239`,
in the entry of the AMD Windows sweep, which held the whole 2026-12-08 table.

- pp2@32768: 66/110 (0.60x), 62/95 (0.65x), 32/48 (0.67x)
- pp4@32768: 75/229 (0.33x), 72/179 (0.40x), 39/90 (0.43x)
- pp4@16384: 141/322 (0.44x), 133/232 (0.58x), 64/106 (0.61x)

### Qwen3-1.7B at depth, RX 9060 XT (2026-11-28/29 bring-up)

From "2026-11-28/29 — bring-up at `d82a7611`" on
`perf/devices/rx9060xt-amdwin.md` (the build, device, toolchain and load notes
stay there).

Qwen3-1.7B Q4_K_M, ubatch 1024, kv f16, one run each:

| Cell           | t/s    |
| -------------- | ------ |
| pp512 @ d8192  | 4502.3 |
| pp512 @ d32768 | 1801.2 |
| tg32 @ d8192   | 135.6  |
| tg32 @ d32768  | 59.4   |

Per-op profile of the timed pp512 (the exit `== per-op device report`):

- d8192, device total 108.8 ms: `attn_flash_warp_bm32` 55.1% (2.1 ms × 28),
  `native_gemm_warp_q4k_n128_ag` 25.3% (280.9 µs × 98),
  `native_gemm_warp_q6k_n128_ag` 4.7%, `silu_mul_fused` 3.5%.
- d32768, device total 279.6 ms: `attn_flash_warp_bm32` 81.8% (8.2 ms × 28),
  `native_gemm_warp_q4k_n128_ag` 9.8% (279.8 µs × 98),
  `native_gemm_warp_q6k_n128_ag` 1.8%, `attn_flash_combine` 1.6%.
- Only attention grows with depth: 2.1 to 8.2 ms per dispatch for 4x the depth.
  The GEMMs stay flat.

For the d8192 profile, the same kernel source under RADV takes about 40% longer
per dispatch. See "Flash prefill per-op profile, Mesa 25.3.5 (2026-11-30)" above
for the RADV column.

### Qwen3-1.7B at depth, Ryzen 5 7600 iGPU (2026-11-28/29 bring-up)

From "2026-11-28/29 — bring-up and ubench at `d82a7611`" on
`perf/devices/raphael-amdwin-ddr5-5600-32gb.md`; the build, device and load
notes are under "Microbenchmarks at the AMD Windows bring-up" in
[`vulkan-decode.md`](vulkan-decode.md).

Qwen3-1.7B Q4_K_M, ubatch 128, kv f16, one run each:

| Cell           | t/s     |
| -------------- | ------- |
| pp512 @ d8192  | 50.4    |
| pp512 @ d32768 | 13.5    |
| tg32 @ d8192   | 7.5     |
| tg32 @ d32768  | skipped |

Per-op profile of the timed pp512:

- d8192, device total 9.99 s: `attn_nc_fa_hd128` 78.7% (70.2 ms × 112),
  `native_gemm_dp4a_q4k` 16.3% (2.9 ms × 560), `native_gemm_dp4a_q6k` 2.9%.
- d32768, device total 37.6 s: `attn_nc_fa_hd128` 94.1% (316.3 ms × 112),
  `native_gemm_dp4a_q4k` 4.3% (2.9 ms × 560), `native_gemm_dp4a_q6k` 0.8%.
- Attention grows 4.5x for 4x the depth, and the GEMMs stay flat. The
  non-coopmat flash attention is the iGPU's whole long-context cost.
- The untimed 32K depth fill took about 41 minutes of wall time, against about
  21 minutes from the per-dispatch costs above over the fill's 256 chunks of 128
  rows. Explained since: the bench refills the depth on every rep, the discarded
  warm rep included, so `-r 1` ran two fills .

## Multi-vendor Vulkan routing and prefill gaps

What remains from the 2026-07-31 multi-vendor review of per-vendor kernel
routing in `crates/infr-vulkan/` (condensed 2026-12-08; tracked in
[`vulkan-vendor-routing-questions`](../backlog/vulkan-vendor-routing-questions.md)).
The review's main finding — replace vendor detection with capability detection —
was carried out: `vendor_intel` no longer exists, `Capabilities` has no vendor
field, and the decode tier takes the same `rows == 1` kernel on every vendor.
The 2026-08-11 hardware-capability audit added `caps::coopmat_trust`
([`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md), `gemm.cm8`) so drivers
that misreport cooperative-matrix support are not trusted blindly; what stays
unchecked on non-RADV hardware is in
[`coopmat-vendor-rules-unrun`](../backlog/coopmat-vendor-rules-unrun.md).

- **Intel Arc `gemm.cm8` has never been measured.** Intel Arc (Mesa ANV,
  Alchemist) enumerates f16 cooperative matrix only at the 8×8×16 shape.
  `gemm.cm8` (default `false`) switches on the `native_gemm_warp` `_cm8` prefill
  GEMM; without it every prefill GEMM goes through the non-coopmat tier
  (`nc_mmq` dp4a for quantized weights, `nc_fma` for f16/bf16/f32). The default
  follows llama.cpp's documented regression on Intel pre-Xe2, which has never
  been measured in infr and may be stale on current Mesa. Needs an Arc
  A770-class card; the Xe1 iGPU ([`devices/xe1-anv.md`](devices/xe1-anv.md)) is
  not it.
- **`attn_nc_fa` has no `bm=64` build.** `attn_nc_fa_spv` (`kernels/attn.rs`)
  builds `bm=32` for `hd<=256` and `bm=16` for `hd<=512` only, while the coopmat
  flash-warp kernel (16×16×16 only) has `bm=64`. If `gemm.cm8` stays opt-in on
  Arc, a `bm=64` `nc_fa` build gated on shared memory (as `flash_bm` does for
  coopmat) is the lever for Arc prefill attention, pending an Intel measurement.
- **NVIDIA flash attention tile size.** NVIDIA exposes 48 KB of shared memory
  (RADV: 64 KB), so `flash_bm` picks `bm=32` where `bm=64` needs ~61 KB, and
  `flash_reg_br` picks `BR=64` where `BR=128` needs ~62 KB — twice the
  workgroups for the same rows. Unmeasured: profile `pp512` with
  `INFR_PROF_OPS=1` on an NVIDIA coopmat GPU (under ~20% attention share the
  tile is not the lever; over ~40%, a register-heavy redesign is class 6 in
  [`playbook.md`](playbook.md); [`devices/mx550.md`](devices/mx550.md) covers
  only the non-coopmat `nc_fa` path).
- **Not traced by that review:** MoE dispatch overhead (the batched-MoE
  dispatch-collapse win is in [`playbook.md`](playbook.md), "Where the time
  went"), dense layer streaming (`paging.cache` / `paging.dram`), the
  `AttnMask::Canvas` DiffusionGemma path (`dg-step`), and Metal parity (verified
  on macOS CI only).

## Qwen3.6-35B-A3B at depth on the RX 7900 XTX (2026-12-29 and 30)

`UD-Q4_K_M` under RADV. Its deep prefill had been 0.32x to 0.76x of llama.cpp at
16k and 32k (Run 14 of the device page), for two reasons:

- **The experts were paged though they fit.** At `pp512@d32768` all 40 expert
  layers were paged and about 950 of 1,275 ms went to host-to-GPU staging,
  against 328.5 ms of device time. The activation reserve had charged a score
  tile that `attn_flash.hd256` never allocates, and the op-local scratch of
  every layer at once (2,940 MiB reserved). `9ea33e5f5` prices both as they are
  (230.9 MiB against a peak of 201.0), and all layers stay resident:
  `pp512@d32768` went from 564 to 2,895.8 t/s, `pp32768@d0` from 1,117 to
  3,865.9, `pp512@d16384` from 1,808 to 3,454.4.
- **Turns of 4 to 16 rows at depth** took no GQA-folded flash build at head
  dim 256. The `attn_flash_own_fold*_hd256` builds cut their attention time 2.7x
  to 4.2x (Qwen3.5-4B `pp4@d16k` 138.5 to 329.8 t/s).

Shallow turns gained from the int8 `Q5_K` expert GEMV (`native_mmv_idm_q5k`,
33.8 against 72.0 µs a dispatch): `pp2` +2.3%, `pp4` +3.0%, `pp8` +4.7%.

After both, t/s (`ubatch 1024`, f16 KV, no expert paged) against Run 14's
llama.cpp `7b923e60af`:

| Shape          |    infr | llama.cpp | infr/llama |
| -------------- | ------: | --------: | ---------: |
| `pp4@d0`       |   326.4 |       387 |      0.843 |
| `pp8@d0`       |   482.5 |       560 |      0.862 |
| `pp16@d0`      |   520.9 |       505 |      1.031 |
| `pp512@d0`     | 4,305.9 |     3,994 |      1.078 |
| `tg128@d0`     |   180.0 |       180 |      1.000 |
| `tg256@d32768` |   146.3 |       151 |      0.969 |

At `pp4@d0` the routed experts take 35% of device time and the `Q8_0` dense and
shared projections 23%; at `tg256@d32768` the `Q8_0` GEMVs take 29% and
`attn_decode_hd256_dynac` 19%.
