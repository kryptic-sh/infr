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

## Lagging (infr/llama < 1.0)

| Model               | Quant  | Shape    | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------------- | ------ | -------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B          | Q4_K_M | pp16@32k | 420      | 493           | 0.852      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp16@32k | 402      | 443           | 0.907      | 1   |
| Qwen3-8B            | Q6_K   | pp2@d0   | 176      | 199           | 0.884      | 1   |
| Qwen3-8B            | Q6_K   | pp8@d0   | 309      | 402           | 0.769      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@d0   | 226      | 239           | 0.946      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d0   | 277      | 386           | 0.718      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@d0   | 329      | 479           | 0.687      | 1   |

## Winning (infr/llama >= 1.0)

| Model               | Quant  | Shape               | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------------- | ------ | ------------------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B          | Q4_K_M | pp512               | 21,794   | 20,657        | 1.055      | 1   |
| Qwen3-0.6B          | Q4_K_M | tg128               | 617      | 581           | 1.062      | 1   |
| Qwen3-0.6B          | Q4_K_M | tg64@d4096          | 477      | 332           | 1.437      | 1   |
| Qwen3-0.6B          | Q4_K_M | pp4@d4096           | 1,177    | 322           | 3.655      | 1   |
| Qwen3-0.6B          | Q4_K_M | pp2@d0              | 1,185    | 589           | 2.012      | 1   |
| Qwen3-0.6B          | Q4_K_M | pp4@d0              | 2,017    | 993           | 2.031      | 1   |
| Qwen3-0.6B          | Q4_K_M | pp8@d0              | 3,231    | 1,679         | 1.924      | 1   |
| Qwen3-0.6B          | Q4_K_M | pp16@d0             | 3,003    | 2,000         | 1.502      | 1   |
| Qwen3-0.6B          | Q4_K_M | load@16k            | 5,911    | 3,704         | 1.596      | 1   |
| Qwen3-0.6B          | Q4_K_M | load@32k            | 3,204    | 2,059         | 1.556      | 1   |
| Qwen3-0.6B          | Q4_K_M | tg256@16k           | 272      | 162           | 1.679      | 1   |
| Qwen3-0.6B          | Q4_K_M | tg256@32k           | 173      | 93            | 1.860      | 1   |
| Qwen3-0.6B          | Q4_K_M | pp2@16k             | 383      | 106           | 3.613      | 1   |
| Qwen3-0.6B          | Q4_K_M | pp4@16k             | 553      | 142           | 3.894      | 1   |
| Qwen3-0.6B          | Q4_K_M | pp8@16k             | 682      | 175           | 3.897      | 1   |
| Qwen3-0.6B          | Q4_K_M | pp16@16k            | 687      | 675           | 1.018      | 1   |
| Qwen3-0.6B          | Q4_K_M | pp2@32k             | 268      | 70            | 3.829      | 1   |
| Qwen3-0.6B          | Q4_K_M | pp4@32k             | 291      | 90            | 3.233      | 1   |
| Qwen3-0.6B          | Q4_K_M | pp8@32k             | 427      | 98            | 4.357      | 1   |
| Qwen3-0.6B          | Q4_K_M | turn pg2048,256@16k | 1,371    | 801           | 1.712      | 1   |
| Qwen3-0.6B          | Q4_K_M | turn pg2048,256@32k | 821      | 467           | 1.758      | 1   |
| Qwen3-0.6B          | Q4_K_M | turn pg8192,512@16k | 1,558    | 921           | 1.692      | 1   |
| Qwen3-0.6B          | Q4_K_M | turn pg8192,512@32k | 970      | 562           | 1.726      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp512               | 10,973   | 9,535         | 1.151      | 1   |
| Qwen3-1.7B          | Q4_K_M | tg128               | 430      | 382           | 1.126      | 1   |
| Qwen3-1.7B          | Q4_K_M | tg64@d4096          | 349      | 257           | 1.358      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp4@d4096           | 862      | 281           | 3.068      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp2@d0              | 713      | 453           | 1.574      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp4@d0              | 1,196    | 713           | 1.677      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp8@d0              | 1,508    | 979           | 1.540      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp16@d0             | 2,388    | 1,386         | 1.723      | 1   |
| Qwen3-1.7B          | Q4_K_M | load@16k            | 4,645    | 3,076         | 1.510      | 1   |
| Qwen3-1.7B          | Q4_K_M | load@32k            | 2,793    | 1,853         | 1.507      | 1   |
| Qwen3-1.7B          | Q4_K_M | tg256@16k           | 223      | 139           | 1.604      | 1   |
| Qwen3-1.7B          | Q4_K_M | tg256@32k           | 153      | 86            | 1.779      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp2@16k             | 311      | 101           | 3.079      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp4@16k             | 466      | 135           | 3.452      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp8@16k             | 549      | 161           | 3.410      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp16@16k            | 685      | 575           | 1.191      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp2@32k             | 223      | 68            | 3.279      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp4@32k             | 267      | 86            | 3.105      | 1   |
| Qwen3-1.7B          | Q4_K_M | pp8@32k             | 380      | 94            | 4.043      | 1   |
| Qwen3-1.7B          | Q4_K_M | turn pg2048,256@16k | 1,160    | 708           | 1.638      | 1   |
| Qwen3-1.7B          | Q4_K_M | turn pg2048,256@32k | 747      | 432           | 1.729      | 1   |
| Qwen3-1.7B          | Q4_K_M | turn pg8192,512@16k | 1,373    | 845           | 1.625      | 1   |
| Qwen3-1.7B          | Q4_K_M | turn pg8192,512@32k | 895      | 533           | 1.679      | 1   |
| Qwen3-8B            | Q6_K   | pp512               | 2,755    | 2,122         | 1.298      | 1   |
| Qwen3-8B            | Q6_K   | tg128               | 115      | 112           | 1.027      | 1   |
| Qwen3-8B            | Q6_K   | tg64@d4096          | 106      | 95            | 1.116      | 1   |
| Qwen3-8B            | Q6_K   | pp4@d4096           | 307      | 179           | 1.715      | 1   |
| Qwen3-8B            | Q6_K   | pp4@d0              | 398      | 371           | 1.073      | 1   |
| Qwen3-8B            | Q6_K   | pp16@d0             | 573      | 254           | 2.256      | 1   |
| Qwen3-8B            | Q6_K   | load@16k            | 1,400    | 1,025         | 1.366      | 1   |
| Qwen3-8B            | Q6_K   | load@32k            | 898      | 674           | 1.332      | 1   |
| Qwen3-8B            | Q6_K   | tg256@16k           | 86       | 67            | 1.284      | 1   |
| Qwen3-8B            | Q6_K   | tg256@32k           | 68       | 48            | 1.417      | 1   |
| Qwen3-8B            | Q6_K   | pp2@16k             | 116      | 69            | 1.681      | 1   |
| Qwen3-8B            | Q6_K   | pp4@16k             | 193      | 97            | 1.990      | 1   |
| Qwen3-8B            | Q6_K   | pp8@16k             | 178      | 108           | 1.648      | 1   |
| Qwen3-8B            | Q6_K   | pp16@16k            | 294      | 169           | 1.740      | 1   |
| Qwen3-8B            | Q6_K   | pp2@32k             | 81       | 50            | 1.620      | 1   |
| Qwen3-8B            | Q6_K   | pp4@32k             | 108      | 63            | 1.714      | 1   |
| Qwen3-8B            | Q6_K   | pp8@32k             | 132      | 67            | 1.970      | 1   |
| Qwen3-8B            | Q6_K   | pp16@32k            | 208      | 137           | 1.518      | 1   |
| Qwen3-8B            | Q6_K   | turn pg2048,256@16k | 424      | 315           | 1.346      | 1   |
| Qwen3-8B            | Q6_K   | turn pg2048,256@32k | 292      | 213           | 1.371      | 1   |
| Qwen3-8B            | Q6_K   | turn pg8192,512@16k | 497      | 369           | 1.347      | 1   |
| Qwen3-8B            | Q6_K   | turn pg8192,512@32k | 340      | 249           | 1.365      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp512               | 3,213    | 1,864         | 1.724      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg128               | 162      | 87            | 1.862      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg64@d4096          | 143      | 76            | 1.882      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d4096           | 224      | 110           | 2.036      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@d0             | 450      | 356           | 1.264      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | load@16k            | 1,286    | 1,080         | 1.191      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | load@32k            | 768      | 611           | 1.257      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg256@16k           | 107      | 107           | 1.000      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg256@32k           | 71       | 20            | 3.550      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@16k             | 125      | 86            | 1.453      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@16k             | 145      | 121           | 1.198      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@16k             | 192      | 145           | 1.324      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@16k            | 234      | 215           | 1.088      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@32k             | 81       | 31            | 2.613      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@32k             | 94       | 52            | 1.808      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@32k             | 131      | 78            | 1.679      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@32k            | 165      | 127           | 1.299      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg2048,256@16k | 429      | 386           | 1.111      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg2048,256@32k | 263      | 119           | 2.210      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg8192,512@16k | 459      | 404           | 1.136      | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | turn pg8192,512@32k | 292      | 123           | 2.374      | 1   |

How to reproduce a sweep, and the methodology a comparison has to respect, is
[`../results.md`](../results.md); the prefill-at-depth analysis is
[`../vulkan-long-context.md`](../vulkan-long-context.md), the decode analysis is
[`../vulkan-decode.md`](../vulkan-decode.md), and the flash-prefill slices are
[the flash tier at depth](../vulkan-long-context.md).

The per-shape analysis is in
[`../vulkan-long-context.md`](../vulkan-long-context.md) ("Flash prefill at
depth", "The split-chunk fix", "The rows-batched tier at 8 rows", "GQA-folded
flash prefill") and [`../vulkan-decode.md`](../vulkan-decode.md).

### Runs

- **Run 1 — 2026-12-05 sweep, `Qwen3-0.6B` `Q4_K_M`, `Qwen3-1.7B` `Q4_K_M`,
  `Qwen3-8B` `Q6_K` and `Qwen3-30B-A3B (MoE)` `Q4_K_M`.**
  - infr: release at `4c3febe3`, with `amd-proprietary-rdna3-flash-row-own`,
    `amd-proprietary-rdna3-flash-sg-rows`,
    `amd-proprietary-rdna3-flash-gqa-fold`, and the Windows WDDM 85%
    `budget_ceiling` active; `--config` empty file, f16 KV.
  - llama.cpp: native `llama-bench.exe` built from `ref/llama.cpp` (`5676dfbe0`,
    `-DGGML_VULKAN=ON`, release).
  - Driver: AMD Software 25.10.42 (Vulkan driverVersion 2.0.353, driver package
    32.0.21042.62), `AMD_PROPRIETARY`, `driver_version=0x800161`,
    `INFR_DEV=Vulkan0`, Ryzen 9 9950X3D host, 96 CUs, 32 KB compute shared
    memory.
  - Commands: shallow rows `infr compare --sweep --dev Vulkan0` (`r=3`); depth
    rows `infr compare --dev Vulkan0 --ctx 16384 --ctx 32768 --reps 1` (exact
    depths 16384 and 32768).
  - Arm order: not recorded. Reps: `-r 3` shallow, `--reps 1` depth. Load: not
    recorded. Ubatch: not recorded.
  - Note: during the shallow sweep (`r=3`), `llama-bench` spilled
    `Qwen3-30B-A3B` under WDDM (`1,864` / `87` t/s vs its non-spilled `3,759` /
    `202` t/s in the 2026-12-04 sweep); `infr`'s raw shallow MoE numbers
    (`3,213` / `162` t/s) are unchanged, and `llama-bench` ran unspilled on all
    `16k` depth cells. On `Qwen3-30B-A3B` at 32k, `infr` pages its expert layers
    cleanly under the Windows WDDM 85% `budget_ceiling` with zero context
    clamping (all 96 rows measured).
