# Vulkan at depth against llama.cpp (2026-12-01)

B-LONG-CONTEXT-PRIORITY step 1 (`backlog.md`, B63): prefill and decode at depth
against llama.cpp on the same GGUF and device, and a per-op profile at depth.
Measurement only, except the last two sections, which record kernel changes:
"Decode attention with GQA groups" and "Flash prefill at depth: what limits the
kernel", which starts step 2.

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
    card reaches its 91 °C limit at d32768 (`radv-rdna4-flash-bm32`'s source).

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
  `a105c29b`, it paged there and read 36.4 t/s; B-PP-SLOW-RUNS has the bisect
  over both builds.
- **Why the first d32768 attempt failed.** Its tg runs refused at startup in all
  three rounds: the dense weights and KV "exceed the allocatable VRAM" (1.53 to
  2.56 GB). They had started right after the same depth's pp run exited, and the
  card still showed that process's VRAM as used (B-PP-SLOW-RUNS, which has the
  readings). With every run waiting until the card shows under 1 GiB in use,
  which took at most a second, all rounds ran.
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

| Model             | Phase   | d0: device time, top op                                           | d32768: device time, top ops                                                                                    |
| ----------------- | ------- | ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Qwen3-1.7B        | prefill | 69.9 ms; Q4_K GEMM 52.7%, `attn_flash_warp_bm32` 6.9%             | 369.4 ms; `attn_flash_warp_bm32` 85.2% (11.2 ms a layer), Q4_K GEMM 7.9%                                        |
| Qwen3-8B          | prefill | 293.1 ms; Q4_K GEMM 62.0%, `attn_flash_warp_bm32` 4.2%            | 1.07 s; `attn_flash_warp_bm32` 76.0% (22.6 ms a layer), Q4_K GEMM 14.5%                                         |
| gemma-3-4b-it     | prefill | 153.3 ms; Q4_K GEMM 54.7%                                         | 287.3 ms; Q4_K GEMM 21.6%, `attn_partial_bda` 21.5% (window layers), `attn_qk_warp` 21.0%, `attn_pv_warp` 12.7% |
| ERNIE-4.5-21B-A3B | prefill | 281.3 ms; `expert_gateup` 40.5%, `expert_down` 25.4%              | 661.9 ms; `attn_flash_warp_bm32` 62.6% (14.8 ms a layer), `expert_gateup` 13.5%                                 |
| Qwen3-1.7B        | decode  | 427.5 ms for 64 tokens; Q4_K GEMV 34.7%, `attention_kv_bda` 18.3% | 1.11 s; `attn_decode` 72.2% (448 µs a layer per token)                                                          |
| Qwen3-8B          | decode  | 1.10 s; Q4_K GEMV 48.6%                                           | 3.06 s; `attn_decode` 65.2% (865 µs a layer per token)                                                          |
| gemma-3-4b-it     | decode  | 746.2 ms; Q4_K GEMV 49.4%                                         | 828.4 ms; Q4_K GEMV 44.2%, `attn_decode_hd256` 16.9% (global layers)                                            |
| ERNIE-4.5-21B-A3B | decode  | 724.0 ms; `native_idm_q4k` 30.3%                                  | 1.78 s; `attn_decode` 42.5% (421 µs a layer per token)                                                          |

What the profiles say, step 2's inputs (`backlog.md`, B-LONG-CONTEXT-PRIORITY
and B-LONG-CONTEXT-AUDIT):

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
     64-row tile at depth (B-RADV-RDNA4-FLASH).
   - So the lever is not the tile choice. It is inside the kernel or in how RADV
     compiles it: the same source takes about 40% longer per dispatch under RADV
     than under the AMD Windows driver (B-RADV-RDNA4-FLASH, whose first step is
     to compare the compilers' statistics).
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

## Raphael iGPU

Qwen3-1.7B Q4_K_M only. The Ryzen 5 7600's iGPU (RDNA2, 2 CUs, no usable
cooperative matrix) as Vulkan1, under the same driver and builds. It ran three
alternated rounds at d0 and d8192.

d32768 ran one round of one rep per tool. infr fills the cache at about 12 t/s
here, so each infr run took about 45 minutes (47.6 for pp, 46.5 for tg, from the
logs' timestamps). llama-bench's whole d32768 cell, fill, pp512 and tg64
together, took 9.5 minutes. So on this device infr's depth fill is at least
about five times slower than llama.cpp's, a gap of its own beside the timed
cells.

| Depth | pp512 infr          | pp512 llama.cpp     | infr/llama | tg64 infr        | tg64 llama.cpp   | infr/llama |
| ----- | ------------------- | ------------------- | ---------- | ---------------- | ---------------- | ---------- |
| 0     | 219.0 (218.4–219.4) | 233.6 (233.5–233.6) | −6.3%      | 21.6 (21.5–21.7) | 23.5 (23.5–23.5) | −8.2%      |
| 8192  | 49.7 (49.1–50.3)    | 97.4 (97.4–97.4)    | −49.0%     | 11.4 (11.3–11.4) | 14.4 (14.4–14.4) | −21.1%     |
| 32768 | 11.5                | 33.3                | −65.5%     | 4.5              | 6.7              | −32.8%     |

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
  "Flash prefill at depth: what limits the kernel").
- The submit splitter was armed throughout: 128, 50 to 54 and 16 dispatches a
  submit at d0, d8192 and d32768.

**Where the time goes at d32768** (the same profile commands as above, on
Vulkan1):

- **Prefill:** 44.3 s of device time. `attn_nc_fa_hd128` takes 95.2% of it, at
  377 ms a dispatch over 112 dispatches (4 chunks × 28 layers). That matches the
  figure in B-LONG-CONTEXT-AUDIT item 2: the non-coopmat flash kernel accounts
  for the gap here, since infr's other prefill work is 2.1 s against llama.cpp's
  15.4 s total. Part of its time may come from the 128-row chunk rather than the
  kernel alone: each chunk re-reads the whole 32K K/V prefix, four times for 512
  rows, where llama.cpp reads it once. At d8192 a `-ub 512` row separated the
  two: the chunk height does not matter, the kernel does (see "Flash prefill at
  depth: what limits the kernel"); d32768 was not run.
- **Decode:** 14.0 s for 64 tokens, which is 219 ms a token. That run, profiled
  and with replay off, timed 4.1 t/s (244 ms); the unprofiled run above timed
  222 ms. `attn_decode` takes 77.3%, at 6.0 ms a layer per token. That is about
  22 GB/s for one layer's 134 MB of K and V. Over 28 layers it is 168 ms a
  token, more than llama.cpp's whole token (150 ms; 6.65 t/s from its jsonl).
  Whether the per-query-head read seen on the 9060 XT (2 query heads per KV head
  here) is the cause is an inference, not shown: 22 GB/s is well below the
  memory bandwidth this iGPU shares with the CPU. A fix that shares the read
  across a KV group would reach this path too.

## Decode attention with GQA groups (2026-12-01)

`attn_decode.comp` ran one workgroup per query head and chunk, so each query
head of a KV group loaded that group's K and V rows again: four loads of every
row on Qwen3-8B (32 query heads over 8 KV heads), two on Qwen3-1.7B (16 over 8).
The tuning parameter `attn_split.decode_gqa_heads` (`docs/config.md`) has one
workgroup take 2 or 4 heads of a KV head, loading each row once for all of them,
with each head's arithmetic unchanged: the output is bit-identical
(`attn_decode_gqa_heads_are_bit_identical`). llama.cpp's Vulkan flash attention
does the same at decode: it makes the query rows of a workgroup the `gqa_ratio`
heads of one KV head (`ggml_vk_flash_attn`, `flash_attn_decode_phase_1.comp`).

The earlier attempt at grouping (`backlog.md`, B7) measured 1.87 times slower on
the RX 7900 XTX with Qwen3-30B-A3B. That model's K/V is 67 MB a layer at d32768
and fits the card's 96 MB Infinity Cache, so the repeated loads were nearly
free. Qwen3-8B's is 134 MB a layer, past the cache, and there the repeated loads
reach memory.

### RX 7900 XTX

- **Setup.** AMD Windows driver; infr release at `a105c29b` (base) against this
  change's build with `INFR_TUNE=attn_split.decode_gqa_heads=G`; Q6_K models
  from the HF cache; f16 KV; the default llama-bench workload;
  `infr --config <empty file> bench --dev Vulkan0 MODEL -p 0 -n 64 -d D -r 3`.
  Three rounds, the legs alternated within each round, under `agent-lock perf`;
  another session's builds ran between the measurements, none during them.
- **Cells.** The mean of the three rounds' 3-rep means, in t/s.

| Model      | Depth | base  | G=1   | G=2   | G=4   |
| ---------- | ----- | ----- | ----- | ----- | ----- |
| Qwen3-8B   | 0     | 117.2 | 117.3 | 116.3 | 114.7 |
| Qwen3-8B   | 8192  | 99.7  | 99.1  | 99.4  | 98.0  |
| Qwen3-8B   | 32768 | 47.4  | 47.3  | 58.9  | 58.3  |
| Qwen3-1.7B | 0     | 382.5 | —     | 378.3 | 376.7 |
| Qwen3-1.7B | 8192  | 267.0 | —     | 268.2 | 268.2 |
| Qwen3-1.7B | 32768 | 142.3 | —     | 142.4 | 142.4 |

Per-op profile at d32768
(`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1 ... -p 0 -n 64 -d 32768 -r 1`, one run
per value):

| Model      | G   | pass 1 kernel          | µs a layer | K/V read (134 MB a layer) |
| ---------- | --- | ---------------------- | ---------- | ------------------------- |
| Qwen3-8B   | 1   | `attn_decode_dynac`    | 353.0      | 380 GB/s                  |
| Qwen3-8B   | 2   | `attn_decode_g2_dynac` | 234.3      | 573 GB/s                  |
| Qwen3-8B   | 4   | `attn_decode_g4_dynac` | 239.9      | 559 GB/s                  |
| Qwen3-1.7B | 1   | `attn_decode_dynac`    | 158.5      | 847 GB/s                  |
| Qwen3-1.7B | 2   | `attn_decode_g2_dynac` | 159.7      | 840 GB/s                  |

(Qwen3-1.7B at G=4 takes 2, its heads per KV head.)

- **Qwen3-8B at d32768 gains 24.3% at G=2** and pass 1 runs a third shorter.
  llama.cpp (`llama-bench` at `5676dfbe0`, `-ngl 99 -p 0 -n 64 -d D -r 3`, run
  once with the baseline) read 111.86, 82.84 and 47.96 t/s at d0, d8192 and
  d32768, so infr goes from level to 23% ahead there.
- **Qwen3-1.7B does not gain**: its single-head pass already reads at about 850
  GB/s, near the card's memory bandwidth, so its two loads of each row were
  served by cache. Nor does Qwen3-8B at d8192, where a layer's K/V (34 MB) fits
  the Infinity Cache.
- **The cost is shallow**: G=2 is 0.8% (Qwen3-8B) and 1.1% (Qwen3-1.7B) behind
  at d0, where fewer workgroups cover a short cache. On Qwen3-8B G=4 is behind
  G=2 at every cell; Qwen3-1.7B takes the same `_g2` build at both.
- So the table row `amd-proprietary-rdna3-decode-gqa2` sets 2 on discrete RDNA3
  under the AMD Windows driver.

### Raphael iGPU

- **Setup.** The Ryzen 9 9950X3D's integrated RDNA2 GPU (2 CUs) as Vulkan1, AMD
  Windows driver, same builds and command with `--dev Vulkan1`, under
  `agent-lock perf`. Qwen3-1.7B: 2 rounds of `-r 2` at d0 and d8192. Qwen3-8B: 3
  rounds of `-r 3` at d0, and a per-op profile at d8192 per value. d32768 was
  not run: one Qwen3-8B run at d8192 takes 14 minutes here, most of it filling
  the depth.

| Model      | Depth | base  | G=2   | G=4   |
| ---------- | ----- | ----- | ----- | ----- |
| Qwen3-8B   | 0     | 3.07  | 3.00  | 2.93  |
| Qwen3-1.7B | 0     | 19.45 | 19.40 | 19.45 |
| Qwen3-1.7B | 8192  | 11.5  | 12.3  | 12.3  |

The Qwen3-8B d0 rounds drifted (base 3.3, 3.0, 2.9 t/s; G=2 3.2, 2.9, 2.9), so
that row is within its spread. Qwen3-8B's profile at d8192: `attn_decode` 4.1 ms
a layer at G=1, 2.7 ms at G=2, 2.8 ms at G=4; device total 33.6, 30.1 and 30.9 s
for the 64 tokens. Here even Qwen3-1.7B gains (+7.0% at d8192): the iGPU's cache
is far smaller than a layer's K/V. The table row
`amd-proprietary-rdna2-integrated-decode-gqa2` sets 2 on it.

### RX 9060 XT under RADV

Measured on `main` at `93f4ce23`, release, on Vulkan0 under RADV (Mesa 25.3.5).
The command was
`INFR_TUNE=attn_split.decode_gqa_heads=G infr --config <empty file> bench --dev Vulkan0 MODEL -p 0 -n 64 -d D -r 3`,
the default llama-bench workload, with G = 1, 2 and 4 rotated (1 2 4, 2 4 1, 4
1 2) over three rounds. Every run waited until the card showed under 1 GiB in
use. Means in t/s, with the range over rounds:

| Model      | Depth | G=1                 | G=2                       | G=4                       |
| ---------- | ----- | ------------------- | ------------------------- | ------------------------- |
| Qwen3-1.7B | 0     | 209.0 (202.8–212.2) | 209.3 (205.7–211.2) +0.1% | 208.7 (203.4–211.9) −0.2% |
| Qwen3-1.7B | 8192  | 129.3 (129.1–129.4) | 130.4 (130.2–130.6) +0.9% | 130.1 (129.7–130.5) +0.7% |
| Qwen3-1.7B | 32768 | 57.2 (57.1–57.2)    | 56.1 (56.1–56.2) −1.8%    | 56.2 (56.2–56.2) −1.7%    |
| Qwen3-8B   | 0     | 59.8 (59.7–59.8)    | 59.7 (59.7–59.7) −0.1%    | 59.4 (59.3–59.5) −0.7%    |
| Qwen3-8B   | 8192  | 47.9 (47.8–47.9)    | 46.8 (46.7–46.8) −2.3%    | 45.8 (45.8–45.9) −4.2%    |
| Qwen3-8B   | 32768 | 20.8 (20.8–20.8)    | 26.1 (26.1–26.1) +25.5%   | 26.8 (26.8–26.8) +28.8%   |

Rounds in which G beat G=1:

- **Qwen3-1.7B:** G=2 and G=4 were ahead in every round at d8192 and behind in
  every round at d32768; d0 is inside its spread.
- **Qwen3-8B:** both were behind in every round at d8192 and ahead in every
  round at d32768. At d0, G=4 was behind in every round, and G=2 was behind in
  two and tied in one.
- Qwen3-1.7B has two query heads per KV head, so G=4 runs the G=2 build there.

Per-op profiles at d32768 (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`, one run
each, 64 tokens):

- **Qwen3-8B:** `attn_decode` went from 867.5 µs a layer at G=1 to 596.7 at G=2
  (`attn_decode_g2_dynac`) and 569.4 at G=4 (`attn_decode_g4_dynac`).
- **Qwen3-1.7B:** it went from 447.8 µs to 460.1 µs at G=2, 2.7% slower. Its
  one-head pass already reads about 300 GB/s against the card's 320 GB/s, so
  there is nothing for the grouping to save, and the grouped build costs a
  little more.

**No row on this card.** The Qwen3-8B win at d32768 is large, but two cells lose
outside the spread: Qwen3-1.7B at d32768 (−1.8%), and Qwen3-8B at d8192 (−2.3%
and −4.2%). Read conservatively, AGENTS.md's depth rule trades shallow losses
for deep gains, but it does not cover one model losing at depth while another
gains there. So the conservative call is no row.

A rule on layer size alone would not separate these cases. At d32768 both models
have a 134 MB layer (8 KV heads × 128 × 32768 × 2 × 2 bytes), far past the
card's 32 MB, yet one gains and the other loses. Qwen3-8B has 4 query heads per
KV head and Qwen3-1.7B has 2, so the group ratio looks like the other input.

d8192 runs the other way, though. Both models have a 33.5 MB (32 MiB) layer
there, about the cache's size, and Qwen3-1.7B (ratio 2) gains 0.9% while
Qwen3-8B (ratio 4) loses. So neither input settles it alone. Plan 26 S2
(`plan/26-cache-aware-gpu-sizing.md`) is the slice for that rule; see
B-DECODE-GQA-LEFT. RADV on the Raphael and the RX 9060 XT under the AMD Windows
driver are not timed.

The parity tests (`attn_decode_parity`, `attn_split_host`, `--include-ignored`)
pass in parallel on both GPUs under RADV: once on the RX 9060 XT (`INFR_DEV=0`),
and in six logged runs on the Raphael iGPU (`INFR_DEV=1`). The tests do not
print the device; `infr devices` maps 0 and 1 to those cards. Under the AMD
Windows driver the same tests fail in parallel on the Raphael
(B-IGPU-STAGED-UPLOAD-CORRUPT).

### Intel Xe1 iGPU and NVIDIA MX550

- **Setup.** A laptop with 15 GiB of RAM: the Raptor Lake-U integrated Xe1 (Mesa
  26.3.1 ANV) as Vulkan0, and the NVIDIA MX550 (2 GiB, driver 620.73.04) as
  Vulkan1. Command:
  `infr bench --dev VulkanN MODEL -p 0 -n 64 -d D -r 1 --set kernels.vulkan.tune.attn_split.decode_gqa_heads=G`.
  Settings: Q4_K_M models, f16 KV, the default llama-bench workload. G=1 and G=2
  ran in three rounds, with the order flipped each round, under
  `agent-lock perf`.
- **Builds.** Qwen3-0.6B ran on `main` at `d586cbea`, Qwen3-1.7B at `138ae757`.
- **Cells.** The three runs, in t/s, and the change in the means.

| Device | Model      | Depth | G=1               | G=2               | Change |
| ------ | ---------- | ----- | ----------------- | ----------------- | ------ |
| Xe1    | Qwen3-0.6B | 0     | 38.8/38.9/39.0    | 37.9/37.9/37.8    | −2.7%  |
| Xe1    | Qwen3-0.6B | 4096  | 21.5/21.6/21.6    | 21.2/21.2/21.2    | −1.7%  |
| Xe1    | Qwen3-0.6B | 16384 | 8.4/8.1/8.1       | 9.1/9.1/9.1       | +11%   |
| Xe1    | Qwen3-0.6B | 32768 | 3.5/3.6/3.6       | 5.1/5.1/5.1       | +43%   |
| Xe1    | Qwen3-1.7B | 0     | 17.8/17.3/17.6    | 17.3/17.0/17.4    | −1.9%  |
| Xe1    | Qwen3-1.7B | 16384 | 6.7/6.6/6.6       | 7.1/7.1/7.1       | +7.0%  |
| MX550  | Qwen3-0.6B | 0     | 109.9/110.5/110.6 | 108.3/108.9/110.1 | −1.1%  |
| MX550  | Qwen3-0.6B | 4096  | 67.7/66.7/66.8    | 69.6/69.4/69.2    | +3.5%  |

At d16384 and d32768 on the Xe1 and at d4096 on the MX550, every G=2 run beat
every G=1 run; at d0 on both devices and at d4096 on the Xe1, G=2 lost. Unlike
the RX 9060 XT, no model loses at depth here. So the table rows
`intel-xe-lp-anv-integrated-decode-gqa2` and `nvidia-mx550-decode-gqa2` set 2
and take the shallow cost under the depth rule.
`attn_decode_gqa_heads_are_bit_identical` passes on both devices.

What was not measured:

- **G=4.** Both models have two query heads per KV head. Qwen3-4B (four) did not
  run cleanly in the shared memory this host leaves the iGPU: one run was
  refused by the unified-memory budget, and the others spread from 5.7 to 8.0
  t/s at d0.
- **The MX550 past d4096.** At d8192 Qwen3-0.6B exceeds the session's KV
  capacity on its 2 GiB.

On the Xe1, part of the d32768 gain makes up for a slow one-head replay build.
At that depth the one-head pass 1 runs 7.7 ms a call as the static build
(`attn_decode`) and 9.8 ms as the replay's (`attn_decode_dynac`). At G=2 both
grouped builds run 6.4 ms. Where the one-head build is slow is
B-DECODE-ATTN-REPLAY-DEPTH.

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

B-LONG-CONTEXT-PRIORITY step 2 on the RX 9060 XT: what in the coopmat flash
prefill (`attn_flash_warp_bm32`, 85% of Qwen3-1.7B's pp512 at d32768 above)
moves with the knobs, what the compiler makes of it, and how llama.cpp's kernel
differs. Release build at `440c828e`, Vulkan0 under RADV (Mesa 25.3.5),
Qwen3-1.7B Q4_K_M pp512, one rep per run and, on Vulkan0, two passes over every
setting:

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
  `radv-rdna4-flash-bm32` row found.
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
Windows side of B-RADV-RDNA4-FLASH's comparison (Radeon GPU Analyzer) is not
done.

### The chunk height on Raphael

The same command on Vulkan1 at d8192, the iGPU's default 128-row chunk against
`INFR_UBATCH=512`, one run of one rep each (not the two passes above):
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
  each step. infr's kernel reloads Q from global memory every key block and
  keeps O in shared memory (`Os`).
- **Barriers.** Inside the key loop the direct form has only subgroup-scope
  barriers (`fl_sg_barrier`, line 192); workgroup barriers appear only in the
  staged form (lines 299 to 303). Its shared memory is a per-subgroup score and
  P slab, about 10 KB. infr's kernel takes four workgroup barriers per 64-key
  block (after the scores, after the softmax, after the O rescale, after P·V),
  three when no row's correction differs from 1 (below).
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

## Cache-aware decode grouping (`auto`, 2026-12-02)

Plan 26 S2 makes `attn_split.decode_gqa_heads` a ladder: `auto` (the default)
takes one query head a workgroup while a layer's K and V together fit
`device.llc_bytes`, two from one cache's worth, and four from four. A fixed
1/2/4 still forces, and a row, config, `INFR_TUNE` or `--set` may carry its own
ladder (`1@0;2@1;4@4`; see `docs/config.md`, "Ladder values"). The grouped
builds are bit-identical to one head, so this measures only the build choice.

**Setup.** infr release at `plan26s2` (2026-12-02), AMD Windows driver, under
`agent-lock perf`, Qwen3-8B and Qwen3-1.7B Q6_K from the HF cache, f16 KV, the
default llama-bench workload:
`INFR_TUNE=attn_split.decode_gqa_heads=G infr --config <empty file> bench --dev Vulkan0 MODEL -p 0 -n 64 -d D -r 3`.
`G` was `auto`, 1, 2 and 4, run one after another in one perf acquisition; the
numbers are the bench's 3-rep averages. The RX 7900 XTX's cache is its 96 MiB
row; the Raphael iGPU's was measured by the sweep at 410,528 B.

### RX 7900 XTX

| Model      | Depth | auto      | G=1       | G=2       | G=4        |
| ---------- | ----- | --------- | --------- | --------- | ---------- |
| Qwen3-8B   | 0     | 116.4 t/s | 116.8 t/s | 115.8 t/s | 114.6 t/s  |
| Qwen3-8B   | 32768 | 58.4 t/s  | 47.3 t/s  | 58.9 t/s  | 58.3 t/s   |
| Qwen3-1.7B | 0     | 383.8 t/s | 382.1 t/s | 379.6 t/s | 2 by clamp |
| Qwen3-1.7B | 32768 | 141.2 t/s | 141.1 t/s | 141.2 t/s | 2 by clamp |

At depth 32768 a Qwen3-8B layer's K and V are 134,221,824 B, 1.33 times the 96
MiB cache, so `auto` takes 2: 58.4 against 47.3 t/s at one head (+23.5%), with
G=4 level at 58.3. Qwen3-1.7B has the same K/V size but two query heads a KV
head, so its top step clamps to 2, and the measured cells are level. At depth 0
every layer's K/V fits the cache and `auto` takes 1; the cells sit inside the
run-to-run spread (the 8B's auto 116.4 against 116.8, and the 1.7B's 383.8
against 382.1).

### Raphael iGPU

| Model      | Depth | auto     | G=1      | G=2      |
| ---------- | ----- | -------- | -------- | -------- |
| Qwen3-1.7B | 0     | 19.5 t/s | 19.5 t/s | 19.5 t/s |
| Qwen3-8B   | 0     | 3.2 t/s  | 3.4 t/s  | 3.2 t/s  |

The measured cache is 410,528 B, so at depth 0 (K/V 4 KiB to 256 KiB a layer)
`auto` takes 1; the 8B's 3.2 against 3.4 t/s is the drift the earlier runs on
this iGPU showed between rounds (3.3, 3.0, 2.9). Depth 32768 was not measured:
one `-r 1` `auto` run did not finish inside 30 minutes and was killed.

### Not measured

The RX 9060 XT under RADV (32 MiB), the Intel Xe1 and the NVIDIA MX550 cells are
owed (B-LLC-DECODE-GQA-CELLS). On the 9060 XT an XTX-like 1.33-cache ratio sits
below the built-in 4-cache G=4 step; its measured cells from the earlier
fixed-value runs were +25.5% at G=2 and +28.8% at G=4 at d32768, so a ladder or
a row may refine that card's top step.

### The tape re-records as depth grows

The bench's first record-once decode tape is built at a warmup position
(`kv_len` 8, one head). It is recorded again at the target depth: `execute`
keeps each group decision and re-evaluates it at the live count, and drops the
tape when a layer has moved into another band (`DecodeReplay::gqa`,
`gqa_current`), so the decision follows the live count rather than a figure
frozen at load. A chained decode is re-checked only at the chain's first
position, so a band crossed inside a chain waits for the next one; it then
declines and lets the per-token execute re-record.

## Depth measurements moved from the RX 7900 XTX device file

The device file keeps the numbers; these are the runs, profiles and A/Bs behind
them, with the reasoning that went into each change.

## Individual measurements moved from the backlog

Each entry names its metric, model, driver and date as the source gave them.

### Decode at depth, pre-slice-3a (`backlog.md` B7)

Measured 2026-08-02; driver not stated in the source. Qwen3-30B-A3B Q4_K_M on
the RX 7900 XTX against `llama-bench c629da5`, `tg128` infr / llama.cpp:

| Depth | infr  | llama.cpp |
| ----- | ----- | --------- |
| 8192  | 138.7 | 165.1     |
| 16384 | 106.5 | 140.3     |
| 32768 | 66.9  | 112.1     |

That is 0.60× at depth while `pp512` holds parity. These are the PRE-slice-3a
baselines; `INFR_NO_ATTN_DECODE=1` reproduces them.

### Split-K window and tile defaults (`backlog.md` B-LLC-S3-S5-LEFT)

2026-12-02; driver not stated in the source. Qwen3-0.6B Q4_K_M pp512 with
`INFR_TUNE_NO_ROWS=1`, under `agent-lock perf`; the card's `llc` is 102,112,680
B (97.4 MiB).

- `split_k.scale_by_cu`: generic `false` 13,053 t/s against `true` 12,649
  (−3.1%).
- `split_k.fixed_grid` (with `scale_by_cu=false`, interleaved in one window):
  128 (generic) 13,056 t/s, 256 13,347 t/s, 512 13,368 t/s. So 256 and 512 both
  beat 128 by ≈ 2.2%, and 512 is +0.2% over 256; 64 (an earlier run) was 11,780
  t/s.

### DeepSeek-V2-Lite MLA scalar tier (`backlog.md` B-DSHW-MLA-SCALAR-TIER)

Re-measured 2026-08-12 on the RX 7900 XTX under RADV;
`JenniSD/DeepSeek-V2-Lite-Chat-Q4_K_M-GGUF`; oracle `llama-bench` Vulkan,
`build: c629da5 (417)`. infr rows are the means of three reps with the arms
alternated (`INFR_NO_MLA_SG` toggled between reps):

| bench       | before (scalar `mla`) | after (`mla_sg`)       | gain  | llama.cpp Vulkan | ratio now |
| ----------- | --------------------- | ---------------------- | ----- | ---------------- | --------- |
| pp512       | 965.8 [963.3–969.7]   | 1035.5 [1030.2–1042.8] | 1.07× | 4470.77 ± 100.32 | 4.3×      |
| pp2048      | 671.3 [670.6–672.0]   | 851.1 [847.2–855.4]    | 1.27× | 4001.94 ± 13.56  | 4.7×      |
| tg64        | 111.6 [111.5–111.8]   | 128.7 [127.9–129.4]    | 1.15× | 225.73 ± 7.17    | 1.8×      |
| tg64 @ 2048 | 6.3 [6.3–6.3]         | 11.9 [11.9–11.9]       | 1.89× | 216.52 ± 2.95    | 18×       |

## Deep context, 16k and 32k — the three fixes (2026-12-03)

The numbers are in `devices/rx7900xtx-radv.md`; this is what was wrong and what
each change bought, measured on Qwen3-1.7B Q4_K_M unless said otherwise.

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

### The flash tier at depth (2026-12-03): what pp8/pp16 were missing

With the chunk at the kernel's bound, a profile put the whole short-suffix
prefill on `attn_partial`: 125.7 of 137.1 ms (91.7%) at 8 rows on Qwen3-1.7B,
and 13.96 of 16.6 ms (84.3%) on Qwen3-8B Q6_K. The coopmat flash prefill
(`attn_flash_partial`) does the same work faster, but two gates kept it away
from these rows. `attn_flash.min_rows` — the row floor — was 24, and the tier's
KV read is padded to its 64-row tile, so a 32000-token cache (32024 rows) could
not hold the 32064 rows a 32008-key span reads. Vulkan simply never aligned its
KV rows the way Metal does (`infr_metal::policy::KV_ROW_ALIGN`); the backend now
rounds to its largest attention tile, so the flash tier is read-fit for any
context, and the row floor is 8.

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
The iGPU is held to the 24-row floor by the row `radv-igpu-flash-min-rows`: with
8 it runs pp8 10.6 against 14.7 t/s and pp16 24.4 against 31.6 at an 8k depth,
and with the row applied it is back to 14.8 / 31.7.

**Plan 27 S1 (2026-12-03): the prefill's O in the loop-carried accumulators.**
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

**The rows-batched tier at 8 rows (2026-12-03).** Qwen3-30B-A3B has 4 KV heads,
so 8 query rows are 32 row-head tiles — below the flash prefill's floor — and
the rows-batched `attn_partial_mrows` tier started at 12 rows, which left that
cell on the per-row split-K grid that re-reads the whole 32k span once a row.
Admitted at 8 rows where flash refuses for exactly that reason (`hd == 128`, a
deep cache, `rows × KV heads < FLASH_MIN_HEAD_ROWS`): the MoE's pp8 is 113.8 →
140.0 / 138.9 t/s at d=32000 (+22.8%, 0.49× → 0.60× of llama.cpp) and 183.8 →
212.1 at d=16000. The dense models are untouched because flash takes their 8
rows first (1.7B 346.7, 8B 122.5 t/s, both unchanged), and 2- and 4-row shapes
stay on the per-row grid, where forcing this tier costs (8B pp2 81.0 → 54.7
t/s).

**The iGPU did not regress.** Same cells on the Raphael (`INFR_DEV=Vulkan1`,
`-r 1`) with the pre-fix and post-fix binaries: pp512 232.3 vs 232.4 t/s,
pp8@d8192 14.6 vs 14.8, pp16@d8192 31.9 vs 32.1, tg64@d8192 19.5 vs 19.5.

The two fixes above move the depth rows of all four models, with the tables
re-measured after them (the MoE's pp8/pp16 cells are post-fix; its context-load
and decode rows are from the first run).

**What still loses at depth:** Qwen3-8B Q6_K's context load (0.88–0.93×) and its
2- and 4-row suffixes (0.78× / 0.62× at 32k, where the split-K partial is still
the only tier); and the MoE at every depth and shape (0.49–0.85×, `B184`'s gap
under RADV where the experts' int8 prefill tier stays off — and its first run's
placement was not captured, so whether it paged at 32k is unrecorded). Its 2-row
suffix at 32k (90 t/s against 130) and its 8-row one (114 against 232) are the
widest, and both are below the flash tier's row floor.
