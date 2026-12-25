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

| device                      | driver             | file                                                                                   | latest sweep                                                                                                                                                                                                                                                              |
| --------------------------- | ------------------ | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| RX 7900 XTX (RDNA3, 24 GB)  | Mesa RADV 26.3.3   | [`devices/rx7900xtx-radv.md`](devices/rx7900xtx-radv.md)                               | 2026-12-26 (`--standard` for 8B Q4_K_M, 30B-A3B Q4_K_M and 8B Q6_K through `pp16@d16k` at `e3ac7e51`, the remaining 8B Q6_K cells from 2026-12-12 at `c3367895`; ERNIE and Bonsai Q1_0/PTQ1_0 at `f65ba697`); 0.6B/1.7B 2026-12-21; Bonsai Q2_0/PQ2_0/Q2_0_g64 2026-12-22 |
| RX 7900 XTX (RDNA3, 24 GB)  | AMD Windows driver | [`devices/rx7900xtx-amdwin.md`](devices/rx7900xtx-amdwin.md)                           | 2026-12-05                                                                                                                                                                                                                                                                |
| RX 9060 XT (RDNA4, 16 GB)   | Mesa RADV          | [`devices/rx9060xt-radv.md`](devices/rx9060xt-radv.md)                                 | 2026-12-13                                                                                                                                                                                                                                                                |
| RX 9060 XT (RDNA4, 16 GB)   | AMD Windows driver | [`devices/rx9060xt-amdwin.md`](devices/rx9060xt-amdwin.md)                             | 2026-12-14                                                                                                                                                                                                                                                                |
| Ryzen iGPU (Raphael, RDNA2) | Mesa RADV 26.3.1   | [`devices/raphael-radv-ddr5-6000-64gb.md`](devices/raphael-radv-ddr5-6000-64gb.md)     | 2026-12-17 (0.6B shallow+d16k, 1.7B shallow)                                                                                                                                                                                                                              |
| Ryzen iGPU (Raphael, RDNA2) | AMD Windows driver | [`devices/raphael-amdwin-ddr5-6000-64gb.md`](devices/raphael-amdwin-ddr5-6000-64gb.md) | 2026-12-05                                                                                                                                                                                                                                                                |
| Ryzen iGPU (Raphael, RDNA2) | AMD Windows driver | [`devices/raphael-amdwin-ddr5-5600-32gb.md`](devices/raphael-amdwin-ddr5-5600-32gb.md) | 2026-12-08 (partial)                                                                                                                                                                                                                                                      |
| Ryzen iGPU (Raphael, RDNA2) | Mesa RADV 26.3.1   | [`devices/raphael-radv-ddr5-5600-32gb.md`](devices/raphael-radv-ddr5-5600-32gb.md)     | no sweep                                                                                                                                                                                                                                                                  |
| Intel Xe1 (RPL-U iGPU)      | Mesa ANV 26.3.1    | [`devices/xe1-anv.md`](devices/xe1-anv.md)                                             | 2026-12-05                                                                                                                                                                                                                                                                |
| NVIDIA MX550 (TU117, 2 GB)  | NVIDIA 620.85.02   | [`devices/mx550.md`](devices/mx550.md)                                                 | 2026-12-05                                                                                                                                                                                                                                                                |

**Deep cells taken 2026-12-03 for all four models** (16384 and 32768). They
exposed [`short-turns-at-depth`](../backlog/short-turns-at-depth.md) — a
2–16-row turn at 32k depth at 0.27–0.58× of llama.cpp on the dense models while
a 32k context load is 1.07–1.11× ahead — and, for the MoE, a gap at every depth
and shape (0.49–0.85×, [`moe-gap-rx7900xtx`](../backlog/moe-gap-rx7900xtx.md)'s
gap under RADV). The split-K half of the short-turn defect was fixed the same
day (chunk ceiling raised to the kernel's stage bound): pp2/pp4/pp8 at 32k went
179/184/186 → 270/328/317 t/s on Qwen3-0.6B and 164/178/179 → 253/301/290 on
1.7B, with the iGPU unchanged.

RX 7900 XTX / RADV, headline from its latest sweeps (2026-12-26 at `e3ac7e51` on
Mesa 26.3.3 for `Qwen3-8B Q4_K_M`, `Qwen3-30B-A3B Q4_K_M` and `Qwen3-8B Q6_K`
against llama.cpp `7b923e60af`; 2026-12-25 at `f65ba697` for
`ERNIE-4.5-0.3B-PT F16`, `Bonsai-1.7B Q1_0`, and `Ternary-Bonsai-2-2B PTQ1_0`;
2026-12-21 at `f8907437` on Mesa 26.3.2 for `Qwen3-0.6B` and `1.7B Q4_K_M`;
against llama.cpp `89a6a470` for the rest, and Bonsai fork `ba8becb`;
`infr compare --standard`, ABBA, `-r 3`). `pp512@d0`, infr vs llama.cpp t/s:
Qwen3-0.6B 34,940 vs 22,061 (1.584x), 1.7B 14,892 vs 11,465 (1.299x), 8B 3,915
vs 3,155 (1.241x), 30B-A3B 4,025 vs 4,025 (1.000x), ERNIE 25,140 vs 38,703
(0.650x). `tg128@d0`: 666 vs 746 (0.894x), 430 vs 451 (0.953x), 148 vs 146
(1.019x), 218 vs 245 (0.889x), ERNIE 812 vs 710 (1.143x). `pp512@d32k`: 4,560 vs
2,621 (1.740x), 3,852 vs 2,343 (1.644x), 1,292 vs 1,062 (1.216x), 1,091 vs 983
(1.110x), ERNIE 6,514 vs 4,302 (1.514x). Among the Qwen3 `Q4_K_M` cells, those
below 0.9x are 0.6B `pp2@d0` (0.830x), `pp4@d0` (0.870x), `pp4@d32k` (0.857x)
and `tg128@d0` (0.894x); 8B `pp2@d0` (0.878x), `pp2@d32k` (0.785x), `tg256@d32k`
(0.826x) and `pg2048,256@d32k` (0.811x); and 30B-A3B `tg128@d0` (0.889x),
`pp2@d0` (0.678x), `pp4@d0` (0.778x), `tg64@d4k` (0.873x), `pp2@d16k` (0.733x),
`pp4@d16k` (0.835x), `tg128@d16k` (0.80x), `tg256@d16k` (0.753x),
`pg2048,256@d16k` (0.868x), `pg8192,512@d16k` (0.84x), `pp2@d32k` (0.653x),
`tg128@d32k` (0.71x), `tg256@d32k` (0.652x), `pg2048,256@d32k` (0.787x) and
`pg8192,512@d32k` (0.72x). At 16k and 32k the 8B beats llama.cpp on
`pp4`/`pp8`/`pp16` (1.080x–1.886x at 16k, 1.084x–1.783x at 32k), and the 30B-A3B
beats on `pp8`/`pp16` (1.038x–1.271x) while trailing on `pp4` (0.835x at 16k,
0.954x at 32k); the remaining open standard-sweep gaps at depth are `pp2`,
`tg256` and `pg2048,256` on both models, plus `pp4` on 30B-A3B. The
`Qwen3-8B Q6_K` rows come from Run 10 through `pp16@d16k` and from the
2026-12-12 run at `c3367895` for the remaining cells; on its Run 10 cells it
leads `pp512@d0` 3,230 vs 2,940 (1.099x), `tg128@d0` 121 vs 118 (1.022x) and
`pp32k@d0` 1,753 vs 1,689 (1.038x). ERNIE leads on `tg128@d0` (1.143x),
`pp2`–`pp8@d0` (1.002x–1.085x), `d4k` (1.039x–1.162x), `pp32k@d0` (1.126x),
`pp512`/`pp4k` at d16k/d32k (1.275x–1.514x) and `pg2048,256@d32k` (1.081x), and
trails on `pp512@d0` (0.650x) and short turns at depth (0.693x–0.853x except
`pp2@d16k` 1.029x). On Bonsai (`f65ba697` vs `ba8becb`), `Bonsai-1.7B Q1_0` and
`Ternary-Bonsai-2-2B PTQ1_0` lead decode (`tg128@d0` 1.083x and 1.255x,
`tg256@d16k`/`d32k` 1.078x–1.173x) and deep short turns (1.344x–6.285x) while
trailing on `pp512@d0` (0.462x and 0.664x). The page has the raw `t/s` of every
cell, the load of recorded runs (Run 10's 1-minute load was not recorded) and
the commands.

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

RX 9060 XT / AMD Windows driver 2.0.416, headline from its first full sweep
(2026-12-14, infr release `633b548e`, llama.cpp `b3dceab`, `-r 3`, three dense
Qwen3 models at `Q4_K_M`): the biggest gap is the few-row prefill at depth,
`pp2` to `pp16` at 16k and 32k at 0.31x to 0.80x on all three models (`pp4@32k`
0.31x on the 0.6B). Prefill throughput trails too: `pp512` 0.84x to 0.89x and
the context loads at 16k and 32k 0.79x to 0.86x. Decode is near parity except
the 8B at 32k (`tg256@32k` 0.84x) and the 0.6B `tg128` (0.88x); the 8B's
`pg8192,512@32k` whole turn is 0.69x. At or above parity are the 1.7B
`pp4@d4096` (1.20x), the `pp2@d0` and `pp4@d0` of the 1.7B and the `pp4@d0`,
`pp8@d0` and `pp16@d0` of the 8B, and the 8B `tg128` (1.00x). A per-op profile
in [`vulkan-long-context.md`](vulkan-long-context.md) ("Attention kernels of the
short turns at 32k, RX 9060 XT") covers the 1.7B at 32k only (`attn_partial_bda`
at 2 and 4 rows, `attn_flash_warp_bm32` at 8 and 16); the other models and
depths, the prefill throughput and the deep decode are not diagnosed. The page
has the raw `t/s`, the commands and the load.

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
26.3.1, headline from its 2026-12-17 clean-load ABBA run (infr release
`d05d32ad`, llama.cpp `1579b02545`, `-ngl 99 -fa 1`, `-r 3`, `kv_k/kv_v: f16`):
`Qwen3-0.6B` leads decode (`tg128` 85 vs 67 t/s, 1.27x; `tg64@d4k` 43 vs 41,
1.04x; `tg128@d16k` 18 vs 17, 1.05x) and cold short turns (`pp2`/`pp4`/`pp8@d0`
1.71x–1.76x, `pp16@d0` 1.00x), while trailing `pp512@d0` (622 vs 640, 0.97x),
`pp4@d4k` (64 vs 92, 0.69x) and `pp512@d16k` (61 vs 79, 0.77x). `Qwen3-1.7B`
leads shallow decode (`tg128` 34 vs 30, 1.14x; `tg64@d4k` 24 vs 23, 1.04x) and
trails `pp512@d0` (243 vs 251, 0.97x) and `pp4@d4k` (46 vs 49, 0.94x). Remaining
shapes (`1.7B` short turns and depth, remaining `0.6B` depth,
`ERNIE-4.5-0.3B-PT`) are owed.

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

Intel Xe1 (RPL-U iGPU) / Mesa ANV 26.3.1, headline from its 2026-12-05 sweeps
(`e723a3e3` base for `Qwen3-0.6B`/`1.7B` and `gemma-3-1b-it` `Q4_K_M`, with
seven Slice 12 `pp8`/`pp16` cells and the
`Ternary-Bonsai-1.7B`/`4B`/`8B`/`2.5-27B` `Q2_0_g64` sweep updated at
`706a435c`, two `gemma-3` `pp8` cells re-measured on 2026-12-07, llama.cpp
`d8c5a344f`): **39 wins, 0 ties, 16 losses across all 55 Qwen3/Gemma3 rows** (up
from 35/0/20 at `e723a3e3`) — every decode cell beats `llama.cpp` across shallow
(`tg128` +4% to +9%, `tg64@d4096` +3% to +5%) and 8k–16k depth
(`tg256@8k`/`@16k` +1% to +4%), every whole turn wins (`pg2048,256@8k` +3% to
+23%, `gemma-3` `@16k` +6%), context loads win on Qwen3 (`load@8k` +12% to +38%,
`0.6B` `load@16k`/`@32k` +47% / +43%) and `gemma-3` `load@8k` (+2%), and Slice
12 flipped `Qwen3-1.7B` `pp8@d0` (91.4 vs 84 t/s, +8.8%), `gemma-3` `pp8@d0`
(139.4 vs 109 t/s, +27.9%), and `gemma-3` `pp16@8k` (135.7 vs 124 t/s, +9.4%)
into wins. On Ternary-Bonsai `Q2_0_g64` (**11 wins, 0 ties, 15 losses across 26
compared rows**, up from 5/0/21 at `dcf4d07a`; 9W / 9L across the 18 re-measured
`706a435c` compared rows), `infr` beats `llama.cpp` on **5/5 re-measured Bonsai
decode cells across all four models** (`1.7B` `tg128` 38.0 vs 35 t/s +8.6% and
`tg64@d4096` 21.1 vs 20 t/s +5.5%, `4B` `tg128` 16.8 vs 15 t/s +12.0%, `8B`
`tg128` 9.2 vs 8 t/s +15.0%, `2.5-27B` `tg32` 2.5 vs 1.84 t/s +35.9%) plus
`1.7B` `load@8k` (199.3 vs 161 t/s, +23.8%), `1.7B` `pp16@d0` (172.7 vs 94 t/s,
+83.7%), `1.7B` `pp16@8k` (66.5 vs 44 t/s, +51.1%), and `2.5-27B` `pp512` (26.5
vs 25.92 t/s, +2.2%). Remaining gaps are shallow `pp512` (-33% to -18% on
`Q4_K_M`, -17.6% to -10.5% on `Bonsai-1.7B`/`4B`/`8B`) under the two-code
`-DACT_LO` tax required for `gemma-3` ANV int8 accuracy, plus `pp2`/`pp4@depth`
on Qwen3/Bonsai (`attn_partial_mrows`, -49.1% to -24%) and residual `pp8@depth`
(-31.5% to -12.9%).

NVIDIA MX550 (2 GB) / NVIDIA 620.85.02 (the 2026-12-05 sweeps ran on 620.73.04),
headline from its 2026-12-05 sweeps (`e723a3e3` base for `Qwen3-0.6B` to 4k and
`gemma-3-1b-it` to 16k, with one Slice 12 `gemma-3` `pp8` cell and the
`Ternary-Bonsai-1.7B` `Q2_0_g64` sweep to 2k updated at `706a435c`, four
`gemma-3` `pp8`/`pp16` cells re-measured on 2026-12-07, llama.cpp `d8c5a344f`;
`Qwen3-1.7B` and `Bonsai-4B` do not fit resident in 2.24 GiB VRAM): **24 wins, 1
tie, 12 losses across all 37 Qwen3/Gemma3 rows**, with the gemma-3 16k device
loss fixed (zero device lost). Both `pp512` (+4% / +8%) and all cold short turns
(`pp2`–`pp16@d0` +3% to +73.1%, with `gemma-3` `pp8@d0` at 507.3 vs 293 t/s,
+73.1%) beat `llama.cpp`, and `gemma-3-1b-it` wins every decode cell (+5% to +8%
from shallow to 16k), ties/matches whole turns (`0%` / `-1%`), and leads
`load@16k` (1,305 vs 151 t/s, +762%). On `Ternary-Bonsai-1.7B` `Q2_0_g64` (**6
wins, 0 ties, 9 losses across 15 compared rows**, up from 2/0/13 at `dcf4d07a`;
5W / 6L across the 11 re-measured `706a435c` compared rows), Slices 11–13 pushed
prefill and cold `pp8`/`pp16` ahead of `llama.cpp` (`pp512` 1,323.5 vs 1,037.21
t/s +27.6%, `pp128` 1,370.4 t/s, `load@2k` 1,041.7 vs 914 t/s +14.0%, `pp8@d0`
380.5 vs 309 t/s +23.1%, `pp16@d0` 316.6 vs 308 t/s +2.8%), narrowed `pp8@2k` to
-4.1% (258.8 vs 270 t/s), and closed decode to near-parity (`tg128` 124.4 vs 127
t/s -2.0%, `tg64@d2048` 93.9 vs 94.36 t/s -0.5%, `tg256@2k` 92.8 vs 95 t/s
-2.3%). Remaining gaps are `load@4k` (-16%, 1,237 vs 1,479 t/s at the default
chunk, re-measured 2026-12-13, load 1.68 at the start; attention-bound;
`docs/perf/devices/mx550.md`, "2026-12-13: `load@4k` at the default chunk"),
`load@8k` (-53%, 768 vs 1,628 t/s, measured at the old 128-row chunk, re-measure
owed), `Qwen3-0.6B` `tg128` (132 vs 155 t/s, -15%), deep short turns
(`Qwen3-0.6B` `pp4@d4096` -6%, `pp4@4k` -3%, `pp8@4k` -15%, `pp16@4k` -32% (263
vs 387 t/s) and its whole turn `pg512,256@4k` -11%; `gemma-3` `pp16@16k` 282.7
vs 306 t/s, -7.6%, while its `pp8@8k` and `pp8@16k` are wins since Slice 14A,
342.0 vs 259 t/s +32.0% and 283.8 vs 252 t/s +12.6%), and `Bonsai-1.7B` `pp16`
where `m16_wide_out_f_max` stays at `8192` because raising it regressed
`gemma-3` `pp16` (-16.8%).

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
