# Performance results — index

One summary per device, and how to reproduce any of it. The full tables — every
model × quant, with the `Runs` list naming each figure's build, driver and
command — live in [`devices/`](devices/), one file per device, all with the same
columns:

| column        | what it is                                                      |
| ------------- | --------------------------------------------------------------- |
| `pp512`       | 512-token prefill throughput, t/s (short prompt)                |
| `tg128`       | 128-token decode throughput, t/s (short prompt)                 |
| `tg64@d4096`  | decode at 4096 tokens of KV depth, t/s                          |
| `pp4@d4096`   | short-turn prefill at 4096 KV depth (the multi-turn shape), t/s |
| `tg64@d16384` | decode at 16384 tokens of KV depth, t/s                         |
| `tg64@d32768` | decode at 32768 tokens of KV depth, t/s                         |
| `pp4@d16384`  | short-turn prefill at 16384 KV depth, t/s                       |
| `pp4@d32768`  | short-turn prefill at 32768 KV depth, t/s                       |

A sweep carries **both ends of the context range** (AGENTS.md, "Performance
claims"): the shallow cells and the 16384 / 32768 ones, because the project
competes on coding-agent workloads where a shallow win that costs deep
throughput is a loss.

Every row carries **infr t/s, oracle t/s and the ratio** side by side: a ratio
alone cannot be compared across sweeps once the oracle build, the driver or the
tree has moved (AGENTS.md, "Performance claims").

## Devices

| device                       | driver             | file                                                                                   | latest sweep                                                                                                                                                                                                                                                                                                     |
| ---------------------------- | ------------------ | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| RX 7900 XTX (RDNA3, 24 GB)   | Mesa RADV 26.3.3   | [`devices/rx7900xtx-radv.md`](devices/rx7900xtx-radv.md)                               | 2026-12-26 (`--standard` at `25f3a9b5` for 8B `Q6_K`, 30B-A3B and Qwen3.6-35B-A3B, and `Bonsai-1.7B`/`Ternary-Bonsai-2-2B PTQ1_0` against the Bonsai fork; at `4f919cdc` for ERNIE and the multi-family `--sweep`); 0.6B/1.7B/8B `Q4_K_M` 2027-01-02 at `6250bde24`; Bonsai `Q2_0`/`PQ2_0`/`Q2_0_g64` 2026-12-22 |
| RX 7900 XTX (RDNA3, 24 GB)   | AMD Windows driver | [`devices/rx7900xtx-amdwin.md`](devices/rx7900xtx-amdwin.md)                           | 2026-12-05                                                                                                                                                                                                                                                                                                       |
| RX 9060 XT (RDNA4, 16 GB)    | Mesa RADV 26.3.1   | [`devices/rx9060xt-radv.md`](devices/rx9060xt-radv.md)                                 | 2027-01-02 (infr at `52f1da56e`: Qwen3-0.6B) and 2026-12-28 (`--standard` at `1a45735d4`: Qwen3 1.7B and 8B, ERNIE, Gemma-3-1B, and four Bonsai models against the Bonsai fork)                                                                                                                                  |
| RX 9060 XT (RDNA4, 16 GB)    | AMD Windows driver | [`devices/rx9060xt-amdwin.md`](devices/rx9060xt-amdwin.md)                             | 2027-01-02 (`--standard` at `52f1da56e`: Qwen3 0.6B and 8B `Q4_K_M`); 1.7B 2026-12-14, 8B `Q6_K` 2026-12-08                                                                                                                                                                                                      |
| Ryzen iGPU (Raphael, RDNA2)  | Mesa RADV 26.3.3   | [`devices/raphael-radv-ddr5-6000-64gb.md`](devices/raphael-radv-ddr5-6000-64gb.md)     | 2026-12-26 (`--standard --ctx 4096` for 0.6B, 1.7B and ERNIE; 0.6B `pp512@d16k`/`tg128@d16k` from 2026-12-17)                                                                                                                                                                                                    |
| Ryzen iGPU (Raphael, RDNA2)  | AMD Windows driver | [`devices/raphael-amdwin-ddr5-6000-64gb.md`](devices/raphael-amdwin-ddr5-6000-64gb.md) | 2026-12-05                                                                                                                                                                                                                                                                                                       |
| Ryzen iGPU (Raphael, RDNA2)  | AMD Windows driver | [`devices/raphael-amdwin-ddr5-5600-32gb.md`](devices/raphael-amdwin-ddr5-5600-32gb.md) | 2026-12-08 (partial)                                                                                                                                                                                                                                                                                             |
| Ryzen iGPU (Raphael, RDNA2)  | Mesa RADV 26.3.1   | [`devices/raphael-radv-ddr5-5600-32gb.md`](devices/raphael-radv-ddr5-5600-32gb.md)     | no sweep                                                                                                                                                                                                                                                                                                         |
| Intel Xe1 (RPL-U iGPU)       | Mesa ANV 26.3.1    | [`devices/xe1-anv.md`](devices/xe1-anv.md)                                             | 2027-01-02 (at `91554a7c8`: `--standard` for `Qwen3-1.7B` and `gemma-3-1b-it` `Q4_K_M`, some `Qwen3-0.6B` cells); 2026-12-28 (`--standard` at `5aa099387`: Qwen3-0.6B); a few older rows 2026-12-05 to 07                                                                                                        |
| Intel Arc A750 (DG2, 8 GB)   | Mesa ANV 26.3.3    | [`devices/arc-a750-anv.md`](devices/arc-a750-anv.md)                                   | 2026-12-31 (partial, at `4b6542248`: `pp512` and `tg64` to d32k, four `Q4_K_M` models); other shapes and quants 2026-12-26 to 28                                                                                                                                                                                 |
| Intel Arc A770 (DG2, 16 GB)  | Mesa ANV 26.2.4    | [`devices/arc-a770-anv.md`](devices/arc-a770-anv.md)                                   | 2027-01-01 (`--standard` at `e1444ac9` (v0.12.0): `Qwen3-1.7B` `Q4_K_M` and `gemma-4-E2B-it-qat-UD` `Q4_K_XL`; llama.cpp `96585a55b` build 13741)                                                                                                                                                                |
| NVIDIA MX550 (TU117, 2 GB)   | NVIDIA 620.85.02   | [`devices/mx550.md`](devices/mx550.md)                                                 | 2026-12-28 (`--standard` at `1a45735d4`, nine model files; five `Qwen3-0.6B` cells at `544593e7f`)                                                                                                                                                                                                               |
| Apple M3 Pro (18 GB unified) | Metal 4            | [`devices/apple-m3-pro-metal.md`](devices/apple-m3-pro-metal.md)                       | 2026-12-30 (`--standard` at `50733b6bc`, six model files; llama.cpp `ggml-org/llama.cpp` 1.2.0 build 13368 `7b923e60a` packaged by Homebrew)                                                                                                                                                                     |

**Deep cells taken 2026-12-03 for all four models** (16384 and 32768). They
exposed [`short-turns-at-depth`](../backlog/short-turns-at-depth.md) — a
2–16-row turn at 32k depth at 0.27–0.58× of llama.cpp on the dense models while
a 32k context load is 1.07–1.11× ahead — and, for the MoE, a gap at every depth
and shape (0.49–0.85×, [`moe-gap-rx7900xtx`](../backlog/moe-gap-rx7900xtx.md)'s
gap under RADV). The split-K half of the short-turn defect was fixed the same
day (chunk ceiling raised to the kernel's stage bound): pp2/pp4/pp8 at 32k went
179/184/186 → 270/328/317 t/s on Qwen3-0.6B and 164/178/179 → 253/301/290 on
1.7B, with the iGPU unchanged.

RX 7900 XTX / RADV, headline from its latest sweeps (2026-12-26 at `25f3a9b5` on
Mesa 26.3.3 for `Qwen3-8B Q6_K`, `Qwen3-30B-A3B`, `Qwen3.6-35B-A3B`,
`Bonsai-1.7B Q1_0` and `Ternary-Bonsai-2-2B PTQ1_0`, and at `4f919cdc` for
`ERNIE-4.5-0.3B-PT F16` and the `--sweep` of `Qwen3.5-0.8B`, `gemma-3-1b-it` and
`gemma-4-E2B-it`; Qwen3-0.6B/1.7B/8B `Q4_K_M` 2027-01-02 at `6250bde24`, with
infr's reps at depth paused as long as llama.cpp's restore, which the runs of
2026-12-26 were not; Bonsai `Q2_0`/`PQ2_0`/`Q2_0_g64` 2026-12-22 at `6101a09f`;
against llama.cpp `7b923e60af` build 13368 for the upstream runs from 2026-12-26
on, `89a6a470` for the rest, and Bonsai fork `ba8becb`;
`infr compare --standard`, ABBA, `-r 3`, except the multi-family `--sweep`).
`pp512@d0`, infr vs llama.cpp t/s: Qwen3-0.6B 41,974 vs 27,068 (1.551x), 1.7B
16,854 vs 12,567 (1.341x), 8B 4,193 vs 3,300 (1.270x), 30B-A3B 4,028 vs 4,070
(0.990x), Qwen3.6-35B-A3B 4,210 vs 3,994 (1.054x), ERNIE 24,770 vs 36,301
(0.682x). `tg128@d0`: 757 vs 882 (0.859x), 461 vs 486 (0.948x), 150 vs 144
(1.041x), 217 vs 245 (0.885x), Qwen3.6-35B-A3B 176 vs 180 (0.977x), ERNIE 823 vs
721 (1.141x). `pp512@d32k`: 3,734 vs 2,673 (1.397x), 3,092 vs 2,364 (1.308x),
1,134 vs 1,055 (1.075x), 1,090 vs 977 (1.115x), Qwen3.6-35B-A3B 564 vs 1,756
(0.321x), ERNIE 6,441 vs 4,373 (1.473x). Among the Qwen3 `Q4_K_M` cells, those
below 0.9x are 0.6B `tg128@d0` (0.859x), `pp2@d0` (0.757x), `pp4@d0` (0.845x)
and its turns of 2 to 8 rows at depth (0.667x to 0.832x); 1.7B turns of 2 to 8
rows at depth (0.741x to 0.883x); 8B `pp4@d4k` (0.827x), `pp2`/`pp4`/`pp8@d16k`
(0.669x/0.840x/0.899x), `pp2`/`pp4@d32k` (0.571x/0.826x), `tg256@d32k` (0.853x)
and `pg2048,256@d32k` (0.828x); and 30B-A3B `tg128@d0` (0.885x), `pp2@d0`
(0.787x), `pp4@d0` (0.812x), `tg64@d4k` (0.878x), `pp2@d16k` (0.858x),
`tg256@d16k` (0.753x), `pg2048,256@d16k` (0.853x), `pp2@d32k` (0.661x),
`tg256@d32k` (0.649x) and `pg2048,256@d32k` (0.784x). At depth the 8B is level
at `pp16` (1.006x at 16k, 1.015x at 32k) and behind at 2 to 8 rows, and the
30B-A3B, timed warm, beats it on `pp4`/`pp8`/`pp16` (1.030x–1.349x at 16k,
1.094x–1.291x at 32k) while trailing on `pp2`, `tg256` and `pg2048,256`.
`Qwen3-8B Q6_K` leads `pp512@d0` 3,216 vs 2,924 (1.100x), `tg128@d0` 121 vs 118
(1.022x), `pp32k@d0` 1,752 vs 1,686 (1.039x), `pp512@d16k` 1,804 vs 1,458
(1.238x) and `pp512@d32k` 1,189 vs 1,023 (1.163x), trailing on `pp2@d16k`
(0.989x), `tg256@d16k` (0.974x), `pp2@d32k` (0.804x), `tg256@d32k` (0.805x) and
`pg2048,256@d32k` (0.778x). `Qwen3.6-35B-A3B` leads only `pp512@d0` (1.054x),
`pp8@d16k` (1.008x) and `pp16@d16k` (1.268x), trailing elsewhere
(0.321x–0.990x), deepest at `pp512@d32k` (0.321x), `tg256@d32k` (0.464x),
`pp4@d32k` (0.496x) and `pg2048,256@d32k` (0.495x). ERNIE leads `tg128@d0`
(1.141x), `pp4`/`pp8@d0` (1.004x–1.028x), `pp4@d4k` (1.129x), `pp32k@d0`
(1.107x), `pp512`/`pp4k` at d16k (1.253x–1.405x) and `pp8`/`pp16` at d16k/d32k
(1.217x–1.646x), and trails `pp512@d0` (0.682x), `pp2`/`pp16@d0`
(0.891x/0.850x), `tg64@d4k` (0.947x), `pp8k@d0` (0.827x), `pp16k@d0` (0.961x),
short turns at depth (`pp2`/`pp4` 0.665x–0.740x, `tg256` 0.760x/0.839x) and
`pg2048,256` (0.894x at 16k, 0.998x at 32k). On Bonsai (`25f3a9b5` vs
`ba8becb`), `Bonsai-1.7B Q1_0` leads decode `tg128@d0` 690 vs 628 (1.099x),
`pp8`/`pp16@d0` (1.026x/1.460x), `tg64@d4k` (1.271x), `pp4@d4k` (1.929x),
`pp32k@d0` (1.015x) and all `d16k` cells (1.070x–3.621x), trailing `pp512@d0`
(0.496x), `pp2`/`pp4@d0` (0.815x/0.882x), `pp8k@d0` (0.699x) and `pp16k@d0`
(0.839x); `Ternary-Bonsai-2-2B PTQ1_0` leads `tg128@d0` 583 vs 455 (1.283x),
`pp16@d0` (2.936x), `tg64@d4k` (1.257x), `pp4@d16k`–`pp16@d32k` (1.077x–5.217x),
`pp512@d32k` (1.083x), `pp4k@d32k` (1.112x) and `pg2048,256` at d16k/d32k
(1.076x/1.169x), trailing `pp512@d0` (0.668x), `pp2`–`pp8@d0` (0.666x–0.784x),
`pp4@d4k` (0.967x), `pp8k`/`pp16k`/`pp32k@d0` (0.783x–0.881x),
`pp512`/`pp4k`/`pp2@d16k` (0.903x–0.978x) and `pp2@d32k` (0.889x). On the
multi-family `--sweep` (`4f919cdc`), `Qwen3.5-0.8B` leads `pp512@d0` 23,182 vs
16,187 (1.432x), `tg128@d0` 647 vs 584 (1.108x) and `tg64@d4k` (1.079x),
trailing `pp4@d4k` (0.988x); `gemma-3-1b-it` leads `tg128@d0` 443 vs 431
(1.027x), trailing `pp512@d0` (0.952x), `tg64@d4k` (0.955x) and `pp4@d4k`
(0.853x); `gemma-4-E2B-it` trails all four measured cells (0.629x–0.940x),
lowest `pp512@d0` 10,050 vs 15,969 (0.629x). The page has the raw `t/s` of every
cell, the load of recorded runs and the commands.

RX 9060 XT / Mesa RADV 26.3.1, headline from its first full sweep (2026-12-13,
infr release `b97fc69c`, llama.cpp `db11654`, `-r 3`, three dense Qwen3 models
at `Q4_K_M`): the 0.6B and 1.7B are ahead shallow (`pp512` +6% and +19%, `tg128`
+9% and +1%), the 8B trails on `pp512` (-17%) and `pp4@d4096` (-21%). Context
loads at 16k and 32k are 0.83x to 0.94x, replies at depth 0.85x to 0.99x. The
biggest gap is the 2- and 4-row short turn at 16k and 32k on all three models
(`pp2`/`pp4`, 0.40x to 0.70x) while `pp8` at the same depths is 1.18x to 2.19x,
a pattern of rows 2 to 4 falling behind at 16k and 32k (cause not yet
diagnosed); the 8B's `pg8192,512@32k` whole turn is at 0.68x. A `Qwen3-30B-A3B`
offload row (infr's automatic expert paging against `llama-bench -ncmoe 12`, two
different placements, taken at a load above 1) is on the page with both rounds'
raw `t/s`.

RX 9060 XT / AMD Windows driver 2.0.424 (26.12.1), headline from its
`--standard` sweep of Qwen3-0.6B and Qwen3-8B at `Q4_K_M` (2027-01-02, infr
release `52f1da56e`, llama.cpp `89a6a470`): `pp512` on an empty context is near
parity (0.98x and 0.99x), and so is most decode (`tg256@16k` 0.99x and 0.95x),
with the 0.6B's `tg128` at 0.89x and the 8B's `tg256@32k` at 0.84x. `pp2` to
`pp16` on an empty context are 0.87x to 0.93x on the 0.6B, except `pp8` at
1.02x, and 0.98x to 1.25x on the 8B. The gaps are at depth: `pp4` at 4k 0.72x
and 0.73x, 2 to 16 rows at 16k and 32k at 0.30x to 0.64x on both, `pp512` at 16k
and 32k 0.71x to 0.80x, and the context loads at 16k and 32k 0.74x to 0.86x. The
coopmat attention shader is 77% of the 0.6B's GPU time on a 16k prompt
([`amdwin-long-prompt-loss`](../backlog/amdwin-long-prompt-loss.md)). A per-op
profile in [`vulkan-long-context.md`](vulkan-long-context.md) ("Attention
kernels of the short turns at 32k, RX 9060 XT") covers the 1.7B's short turns.

The 1.7B is still from the sweep of 2026-12-14 (infr `633b548e`, llama.cpp
`b3dceab`, the driver before): `pp512` 0.89x, the context loads 0.85x and 0.86x,
`pp4@32k` 0.35x, `tg256@32k` 0.95x. The page has the raw `t/s`, the commands and
the load.

The page also has `Qwen3-8B` `Q6_K` from the 2026-12-08 sweep (infr `a26f2606`,
same llama.cpp): `pp512` 1365 vs 1804 t/s (0.76x), `pp16k@d0` 976 vs 1318
(0.74x), `pp32k@d0` 783 vs 1031 (0.76x), `tg128` 47 vs 48 (0.99x) and
`tg256@d32k` 23 vs 27 (0.85x).

Ryzen 5 7600 iGPU (Raphael, RDNA2, 2 CU, 32 GB DDR5-5600 MT/s) / AMD Windows
driver 2.0.353, headline from its 2026-12-08 partial sweep (infr `a26f2606`,
llama.cpp `b3dceab`, `-r 3` shallow and `--reps 1` at depth): `Qwen3-0.6B` and
`Qwen3-1.7B` are ahead of llama.cpp on the shallow cells: `Qwen3-0.6B` `pp512`
481 vs 437 t/s (1.10x) and `tg128` 43 vs 25 (1.70x), `Qwen3-1.7B` `pp512` 201 vs
182 (1.10x) and `tg128` 16 vs 11 (1.42x). `Qwen3-8B` `Q6_K` is ahead on `pp512`
(40 vs 29, 1.39x) but behind on `tg128` (2 vs 3, 0.90x). The `Qwen3-0.6B` depth
cells that finished trail on the long prefills: `pp16k@d0` 56 vs 72 (0.77x) and
`pp32k@d0` 28 vs 39 (0.70x). The depth run was stopped partway, so the 1.7B and
8B depth cells and the rest of the 0.6B's are owed; the integer t/s at these
rates hide the ratio's precision, so read the deep cells as orders of magnitude.

Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU, 64 GB DDR5-6000 MT/s) / Mesa RADV
26.3.3, headline from its 2026-12-26 `--standard --ctx 4096` run (infr release
`4f919cdc`, llama.cpp `7b923e60af` build 13368, `-r 3`, `kv_k/kv_v: f16`) and
its 2026-12-17 run for the two retained `Qwen3-0.6B` depth cells (`d05d32ad`,
llama.cpp `1579b02545`, `-ngl 99 -fa 1`): `Qwen3-0.6B` leads decode (`tg128@d0`
78.4 vs 66.9 t/s, 1.173x; `pp2@d0`–`pp8@d0` 1.477x–1.595x; `pp2@d4k` 1.020x;
`tg128@d16k` 18 vs 17, 1.05x) while trailing `pp512@d0` (639 vs 640, 0.998x),
`pp16@d0` (277 vs 281, 0.984x), `tg64@d4k` (40.5 vs 40.9, 0.990x), `pp4@d4k`
(61.3 vs 92.4, 0.664x), `pp4k@d0` (318 vs 371, 0.857x), `pp8k@d0` (202 vs 246,
0.821x), `pp512@d4k` (193 vs 237, 0.815x), `pp4k@d4k` (148 vs 184, 0.804x),
`pp8@d4k` (69.3 vs 114, 0.608x), `pp16@d4k` (69.5 vs 146, 0.476x), `tg256@d4k`
(40.1 vs 40.6, 0.988x), `pg2048,256@d4k` (118 vs 134, 0.876x) and `pp512@d16k`
(61 vs 79, 0.77x). `Qwen3-1.7B` leads `tg128@d0` (30.4 vs 30.0, 1.014x),
`pp2@d0`–`pp16@d0` (1.363x–1.505x) and `pp2@d4k` (34.2 vs 32.2, 1.063x),
trailing the remaining measured prefill cells (0.746x–0.986x), lowest at
`pp16@d4k` (0.746x). `ERNIE-4.5-0.3B-PT` leads only `tg128@d0` (81.8 vs 81.7,
1.001x) and `pp2@d0` (166 vs 152, 1.094x), trailing every other measured cell
(0.334x–0.861x), lowest `pp16@d4k` (90.7 vs 272, 0.334x). `@d16k`/`@d32k` cells
remain owed apart from the two retained `Qwen3-0.6B` rows.

RX 7900 XTX / AMD Windows driver 2.0.353, headline from its 2026-12-05 sweeps
(`4c3febe3` 4-model depth sweep and `e22018c0` 10-quant `Qwen3-1.7B` sweep,
llama.cpp `5676dfbe0`): **88 wins, 1 tie, 7 losses across all 96 4-model rows**
(zero clamped rows). Dense models ahead on prefill (`pp512` +6% to +30%), decode
(`tg128` +3% to +13%, `tg256@16k`/`@32k` +28% to +86%), context loads
(`load@16k`/`@32k` +33% to +60%) and whole turns (+34% to +76%), with only
`0.6B`/`1.7B pp16@32k` (-15% / -9%) behind at depth; `Qwen3-30B-A3B` MoE wins or
ties every 16k and 32k depth cell (`load@32k` +26%, `tg256@32k` +255%, whole
turns +11% to +137%). In the `e22018c0` 10-quant `Qwen3-1.7B` sweep (`Q8_0`
through `Q2_K` plus `BF16`), **38 wins and 2 near-ties across 40 cells**: +1% to
+228% on 38 cells, with only `IQ4_XS tg128` (-6%) and `IQ4_NL pp512` (-2%)
trailing.

Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU, 64 GB DDR5-6000 MT/s) / AMD Windows
driver 2.0.353, headline from its 2026-12-05 sweeps (`9c47268e` for `Qwen3-1.7B`
`Q4_K_M` + `Q8_0` and `Ternary-Bonsai-1.7B` `Q2_0_g64`, `4c3febe3` for
`0.6B`/`8B`/`30B-A3B`, llama.cpp `5676dfbe0`): `Qwen3-1.7B` `Q4_K_M` wins **12
of 15 cells**, including `pp512` (+13%), `tg128` (+27%), `tg256@8k` (+21%),
`pp2@d0` (+93%), `pp4@d0` (+103%), `pp8@d0` (+146%), `pp16@d0` (+38%), `pp4@8k`
(+22%), `pp8@8k` (+4%), and `pp16@8k` (+12%), with only `load@8k` (-7%),
`pp2@8k` (-12%), and `turn pg2048,256@8k` (-4%) trailing slightly; `Qwen3-1.7B`
`Q8_0` runs -2% to +27% with `pp512` at +15% (220 vs 191 t/s). On
`Ternary-Bonsai-1.7B` `Q2_0_g64`, `pp512` (+21%), all cold short turns (+24% to
+49%), `pp4@d4096` (+5%), and `pp16@8k` (+10%) lead `llama.cpp`, while decode
(`tg128` -6%, `tg256@8k` -8%) and narrow 8k short turns (`pp2`/`pp8@8k` -33% /
-20%) trail. `Qwen3-0.6B` (not yet re-swept on `9c47268e`) and `Qwen3-30B-A3B`
shallow (-41% to -23%) remain the main gaps.

Intel Xe1 (RPL-U iGPU) / Mesa ANV 26.3.1. `Qwen3-0.6B` was swept on 2026-12-28
at `5aa099387` (`infr compare --standard`, ABBA, `-r 3`) against llama.cpp
`89a6a470`, and some cells were measured again on 2027-01-02 at `91554a7c8`
(`Q4_K_M` both tools at depth, infr alone at depth 0; `Q4_0` infr alone). Over
every `Qwen3-0.6B` row of the page, `Q4_K_M` is ahead in 26 of 29 cells and
`Q4_0` is ahead in 14 of 19 cells. `Q4_K_M` trails on `pp512@d0` (0.908x),
`pp2@d4k` (0.963x) and `pp2@d8k` (0.954x); `Q4_0` on `pp512@d0` (0.977x),
`pp16@d0` (0.973x), `tg64@d4k` (0.993x, 0.975x to 1.010x by infr's round),
`pp2@d4k` (0.976x) and `tg64@d16k` (0.990x). `Q4_0`'s `pp512@d0` ratio lies
between 0.90x and 1.07x by llama.cpp's round. `pp512` at depth leads by 1.966x
to 2.163x; the 16k and 32k cells are single `infr bench` and `llama-bench`
cells, not `--standard`, and the 32k one (1.966x) is one rep of one round. Turns
of 9 to 16 rows are slowed by a subgroup width pin, a cost measured on `Q4_K_M`
only ([`xe1-16-row-prefill-width`](../backlog/xe1-16-row-prefill-width.md)).
Some long-prompt and 8k to 16k `Qwen3-0.6B` rows are still from 2026-12-05,
against `d8c5a344f`.

`Qwen3-1.7B` and `gemma-3-1b-it` (`Q4_K_M`) were measured on 2027-01-02 at
`91554a7c8` against llama.cpp `89a6a470`. Over every row of the page,
`Qwen3-1.7B` is ahead in 24 of 25 cells, trailing on `pp512@d0` (0.713x), and
`gemma-3-1b-it` in 21 of 24, trailing on `pp512@d0` (0.980x), `pp4@d16k`
(0.963x) and `pp8@d16k` (0.804x). `gemma-3-1b-it`'s `pp512@d0` ratio lies
between 0.87x and 1.12x by llama.cpp's round. Some 8k rows of these two models
are still from 2026-12-05 to 07 (llama.cpp `d8c5a344f`); all predate
`30fb72b01`'s width pin, which matters for the one 16-row turn among them,
`gemma-3-1b-it` `pp16@8k` (Run 2). On Ternary-Bonsai `Q2_0_g64` (**11 wins, 0
ties, 15 losses across 26 compared rows**, up from 5/0/21 at `dcf4d07a`; 9W / 9L
across the 18 re-measured `706a435c` compared rows), `infr` beats `llama.cpp` on
**5/5 re-measured Bonsai decode cells across all four models** (`1.7B` `tg128`
38.0 vs 35 t/s +8.6% and `tg64@d4096` 21.1 vs 20 t/s +5.5%, `4B` `tg128` 16.8 vs
15 t/s +12.0%, `8B` `tg128` 9.2 vs 8 t/s +15.0%, `2.5-27B` `tg32` 2.5 vs 1.84
t/s +35.9%) plus `1.7B` `load@8k` (199.3 vs 161 t/s, +23.8%), `1.7B` `pp16@d0`
(172.7 vs 94 t/s, +83.7%), `1.7B` `pp16@8k` (66.5 vs 44 t/s, +51.1%), and
`2.5-27B` `pp512` (26.5 vs 25.92 t/s, +2.2%). Short turns at depth trailed on
2026-12-05 to 07 (`attn_partial_mrows`): `Bonsai-1.7B` by 49.1% on `pp4@8k` and
31.5% on `pp8@8k`. Shallow `pp512` trails on every `Q4_K_M` and `Q4_0` model
here, all on two int8 codes per activation (`gemm.mmq_lo`), which `gemma-3`
needs for its accuracy bounds, and on `Bonsai-1.7B`/`4B`/`8B` (-17.6% to
-10.5%).

NVIDIA MX550 (2 GB) / NVIDIA 620.85.02, headline from the 2026-12-28 sweep at
`1a45735d4` (`infr compare --standard`, ABBA, `-r 3`), against llama.cpp
`89a6a470` and, for the Bonsai models, the fork `ba8becb`; five `Qwen3-0.6B`
cells are infr-only re-measures at `544593e7f`. Cells ahead of those compared:
`Ternary-Bonsai-2-2B` `PTQ1_0` 16 of 16 and `PQ2_0` 16 of 16, `gemma-3-1b-it`
`Q4_K_M` 13 of 14, `Bonsai-1.7B` `Q1_0` 12 of 14, `Ternary-Bonsai-1.7B`
`Q2_0_g64` 10 of 14 (lowest `pp16@d4k` at 0.741x), `Qwen3.5-0.8B` `Q4_K_M` 10 of
15, `LFM3-1.7B` `Q4_K_M` 10 of 16, `Qwen3-0.6B` `Q4_K_M` 8 of 14 (lowest
`pp16@d4k` at 0.71x), `ERNIE-4.5-0.3B-PT` `F16` 3 of 15 (lowest `pp16@d4k` at
0.503x). `pp512@d0`, infr vs llama.cpp t/s: `Qwen3-0.6B` 2,901 vs 2,579
(1.125x), `gemma-3-1b-it` 2,108 vs 1,797 (1.173x), `ERNIE-4.5-0.3B-PT` 2,448 vs
3,452 (0.709x). Cells in the card's
[slow mode](../known-issues.md#the-nvidia-mx550-drops-into-a-slow-mode-under-sustained-prefill)
are not compared; they are listed on the [device page](devices/mx550.md). The
figures of the 2026-12-05 sweeps are in `docs/perf/devices/mx550.md` and this
file at `357517f72`.

Apple M3 Pro (18 GB unified) / Metal 4, headline from the 2026-12-30
`--standard` sweep at `50733b6bc` (six model files, Runs 1-6; ABBA, `-r 3`,
llama.cpp `ggml-org/llama.cpp` 1.2.0 build 13368 `7b923e60a` packaged by
Homebrew as `llama-bench` `Release`): `infr` records `infr/llama >= 1.0` on 27
of 154 compared cells (8 shallow at `@d0` and 19 at depth, where #199 applies
because llama-bench restores state with no shader work while infr did not pause)
and below 1.0 on 127. By model (Runs 1–6): Qwen3-0.6B 9 of 27, Qwen3-1.7B 9 of
27, gemma-3-1b-it `Q4_K_M` 0 of 19, Qwen3.5-0.8B 8 of 27, Llama-3.2-1B-Instruct
`Q4_K_M` 1 of 27 (`pp2@d0`, 1.260x) and Llama-3.2-1B-Instruct `Q8_0` 0 of 27.
`pp512@d0` ratios (Runs 1–6): 0.958, 0.961, 0.908, 0.975, 0.919 and 0.883. At
depth the long cells record ratios above 1.0 on the Qwen3 0.6B/1.7B files
(`pp512`/`pp4k@d32k` 1.034/1.063 and 1.009/1.056; `tg256@d16k` 1.200/1.160;
subject to the #199 depth caveat, where llama-bench restores state with no
shader work and infr did not pause), while short turns record below 1.0
(`pp8@d32k` 0.476/0.447/0.416 on 0.6B/1.7B/0.8B). gemma-3-1b-it's 32k shapes
were not run (context 32768). The device page carries all 154 rows, the
llama-bench depth caveat and the Runs.

Two rules that outlived the snapshots they came from:

- **Never diff two snapshots' ratios.** The oracle build, the driver and the
  tree all move between them, so a ratio change across snapshots is not an infr
  result. Answer "did infr get faster" with an infr-vs-infr A/B on one tree.
- **`pp4@*` before `2241e60` is not comparable.** `bench_vulkan`'s untimed warm
  rep used to be a different shape from the measured one, so rep 1 paid that
  shape's one-time costs inside the window (a cold rep at 1.8–3.5× steady state,
  moving the column by up to +26%). The warm rep is now the measured shape.

## How to reproduce

The oracle is a `llama-bench` built from the checkout the docs reference for
porting (`ref/llama.cpp`, gitignored). Build it **static** so the binary runs
without an `LD_LIBRARY_PATH` shim — the distro's `llama-cpp` package on this box
is broken by a ggml version mismatch and no system binary runs at all:

```sh
cmake -S ref/llama.cpp -B ref/llama.cpp/build-vulkan \
  -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_MTMD=OFF \
  -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build ref/llama.cpp/build-vulkan --target llama-bench -j "$(nproc)"
```

For Prism ML Bonsai models, build and pass `llama-bench` from the Bonsai fork
(`ref/llama.cpp-bonsai`, https://github.com/PrismML-Eng/llama.cpp) instead of
upstream `ref/llama.cpp`, because the fork carries better overall Bonsai
support. Record the fork and commit in the run's provenance alongside the
device, driver and `-r`.

Then sweep every model at once (the recurring "where are we behind llama.cpp"
shape: `pp512@d0`, `tg128@d0`, `tg64@d4k`, `pp4@d4k`), run the standard set
(`--standard`, below), or run one model through the coding-agent scenarios
(context loads and replies at the `--ctx` depths, 16k and 32k by default, short
turns, whole turns):

```sh
infr compare --sweep --dev Vulkan0 \
  --llama-bench ref/llama.cpp/build-vulkan/bin/llama-bench <models...>

infr compare --dev Vulkan0 \
  --llama-bench ref/llama.cpp/build-vulkan/bin/llama-bench <model>

infr compare --standard --dev Vulkan0 \
  --llama-bench ref/llama.cpp/build-vulkan/bin/llama-bench <models...>
```

`infr bench`'s default workload feeds exactly what `llama-bench` feeds, so the
default numbers are directly comparable; `--workload text` is the opt-in
realistic mode and is **not** comparable with `llama-bench`. Take the device
from `infr devices` (`INFR_DEV` for the test suite), run the GPU serially, and
record the device, driver, Mesa/kernel version, oracle commit and `-r` with
every sweep — see [`benchmarking.md`](benchmarking.md) for the harness itself
and [`playbook.md`](playbook.md) for the per-kernel method.
