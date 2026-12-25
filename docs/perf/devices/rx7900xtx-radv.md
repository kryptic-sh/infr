# RX 7900 XTX (RDNA3, 24 GB) — Vulkan / RADV

| Row                  | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 7900 XTX, RDNA3, 96 CUs                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Device memory        | 24 GB VRAM; device-local heap size under RADV not recorded                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Driver               | Mesa RADV 26.3.3 (`vulkaninfo --summary`; earlier runs 1–4 on Mesa 26.3.1, runs 5–6 on Mesa 26.3.2)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| OS                   | Linux (Arch); kernel `7.3.10-arch1-1` (2026-12-25; runs 5–6 on `7.3.9-arch1-1`, run 4 on `7.3.8-arch1-1`, runs 1–3 not recorded)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Owner                | the 9950X3D PC, Linux                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Last full sweep      | 2026-12-25 at `5721c1df` (`--standard` for `Qwen3-8B Q4_K_M` and `Qwen3-30B-A3B Q4_K_M` against llama.cpp `7b923e60af`, build 13368), and at `f65ba697` (`--standard` for `ERNIE-4.5-0.3B-PT F16` against llama.cpp `89a6a470`, and for `Bonsai-1.7B Q1_0` and `Ternary-Bonsai-2-2B PTQ1_0` against Bonsai fork `ba8becb`); Bonsai `Q2_0`/`PQ2_0`/`Q2_0_g64` 2026-12-22 at `6101a09f` (Bonsai fork `ba8becb`, `--standard`); Qwen3-0.6B/1.7B `Q4_K_M` 2026-12-21 at `f8907437` (llama.cpp `89a6a470`, `--standard`); Qwen3-8B `Q6_K` 2026-12-12 at `c3367895` (`89a6a470`); Qwen3-0.6B `tg128@d16k`/`tg128@d32k` 2026-12-17 at `d05d32ad` (`1579b02545`, `-ngl 99 -fa 1`) |

## Summary table

| Model               | Quant    | Shape           |         infr t/s |    llama.cpp t/s | infr/llama | Run |
| ------------------- | -------- | --------------- | ---------------: | ---------------: | ---------: | --- |
| Qwen3-0.6B          | Q4_K_M   | pp512@d0        |           34,940 |           22,061 |      1.584 | 5   |
| Qwen3-0.6B          | Q4_K_M   | tg128@d0        |              666 |              746 |      0.894 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp2@d0          |              681 |              821 |      0.830 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp4@d0          |            1,280 |            1,473 |      0.870 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp8@d0          |            2,210 |            2,196 |      1.006 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp16@d0         |            3,243 |            2,665 |      1.217 | 5   |
| Qwen3-0.6B          | Q4_K_M   | tg64@d4k        |              511 |              475 |      1.075 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp4@d4k         |            1,180 |              934 |      1.262 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp8k@d0         |           23,211 |           14,829 |      1.565 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp16k@d0        |           15,180 |            9,699 |      1.565 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp32k@d0        |            8,588 |            5,656 |      1.518 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp512@d16k      |            8,561 |            4,552 |      1.881 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp4k@d16k       |            7,905 |            4,858 |      1.627 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp2@d16k        |              347 |              313 |      1.109 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp4@d16k        |              582 |              598 |      0.973 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp8@d16k        |            1,405 |              923 |      1.521 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp16@d16k       |            2,227 |            1,094 |      2.037 | 5   |
| Qwen3-0.6B          | Q4_K_M   | tg256@d16k      |              281 |              276 |      1.019 | 5   |
| Qwen3-0.6B          | Q4_K_M   | tg128@d16k      |              281 |              276 |       1.02 | 4   |
| Qwen3-0.6B          | Q4_K_M   | pg2048,256@d16k |            1,890 |            1,632 |      1.158 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pg8192,512@d16k |            2,225 |            2,067 |       1.08 | 3   |
| Qwen3-0.6B          | Q4_K_M   | pp512@d32k      |            4,560 |            2,621 |      1.740 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp4k@d32k       |            4,256 |            2,818 |      1.510 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp2@d32k        |              278 |              198 |      1.405 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp4@d32k        |              321 |              375 |      0.857 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp8@d32k        |              953 |              672 |      1.418 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp16@d32k       |            1,517 |              834 |      1.820 | 5   |
| Qwen3-0.6B          | Q4_K_M   | tg256@d32k      |              176 |              174 |      1.016 | 5   |
| Qwen3-0.6B          | Q4_K_M   | tg128@d32k      |              177 |              174 |       1.02 | 4   |
| Qwen3-0.6B          | Q4_K_M   | pg2048,256@d32k |            1,152 |            1,016 |      1.134 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pg8192,512@d32k |            1,425 |            1,320 |       1.08 | 3   |
| Qwen3-1.7B          | Q4_K_M   | pp512@d0        |           14,892 |           11,465 |      1.299 | 5   |
| Qwen3-1.7B          | Q4_K_M   | tg128@d0        |              430 |              451 |      0.953 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp2@d0          |              535 |              585 |      0.914 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp4@d0          |            1,016 |              984 |      1.033 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp8@d0          |            1,667 |            1,599 |      1.042 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp16@d0         |            2,518 |            1,514 |      1.663 | 5   |
| Qwen3-1.7B          | Q4_K_M   | tg64@d4k        |              358 |              339 |      1.056 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp4@d4k         |              938 |              657 |      1.427 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp8k@d0         |           13,324 |            8,955 |      1.488 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp16k@d0        |           10,174 |            6,781 |      1.500 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp32k@d0        |            6,686 |            4,519 |      1.480 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp512@d16k      |            6,541 |            3,742 |      1.748 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp4k@d16k       |            6,273 |            3,983 |      1.575 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp2@d16k        |              368 |              241 |      1.526 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp4@d16k        |              491 |              436 |      1.126 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp8@d16k        |            1,163 |              735 |      1.583 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp16@d16k       |            1,852 |              782 |      2.368 | 5   |
| Qwen3-1.7B          | Q4_K_M   | tg256@d16k      |              225 |              224 |      1.004 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pg2048,256@d16k |            1,525 |            1,335 |      1.143 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pg8192,512@d16k |            1,907 |            1,671 |       1.14 | 2   |
| Qwen3-1.7B          | Q4_K_M   | pp512@d32k      |            3,852 |            2,343 |      1.644 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp4k@d32k       |            3,715 |            2,510 |      1.480 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp2@d32k        |              243 |              179 |      1.356 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp4@d32k        |              300 |              331 |      0.905 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp8@d32k        |              865 |              573 |      1.509 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp16@d32k       |            1,330 |              641 |      2.073 | 5   |
| Qwen3-1.7B          | Q4_K_M   | tg256@d32k      |              154 |              135 |      1.138 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pg2048,256@d32k |            1,008 |              824 |      1.223 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pg8192,512@d32k |            1,289 |            1,112 |       1.16 | 2   |
| Qwen3-8B            | Q4_K_M   | pp512@d0        |            3,979 |            3,174 |      1.253 | 9   |
| Qwen3-8B            | Q4_K_M   | tg128@d0        |              149 |              145 |      1.028 | 9   |
| Qwen3-8B            | Q4_K_M   | pp2@d0          |              201 |              218 |      0.922 | 9   |
| Qwen3-8B            | Q4_K_M   | pp4@d0          |              379 |              367 |      1.033 | 9   |
| Qwen3-8B            | Q4_K_M   | pp8@d0          |              664 |              632 |      1.050 | 9   |
| Qwen3-8B            | Q4_K_M   | pp16@d0         |              995 |              564 |      1.765 | 9   |
| Qwen3-8B            | Q4_K_M   | tg64@d4k        |              136 |              131 |      1.034 | 9   |
| Qwen3-8B            | Q4_K_M   | pp4@d4k         |              314 |              266 |      1.183 | 9   |
| Qwen3-8B            | Q4_K_M   | pp8k@d0         |            3,244 |            2,730 |      1.188 | 9   |
| Qwen3-8B            | Q4_K_M   | pp16k@d0        |            2,669 |            2,300 |      1.160 | 9   |
| Qwen3-8B            | Q4_K_M   | pp32k@d0        |            1,937 |            1,739 |      1.114 | 9   |
| Qwen3-8B            | Q4_K_M   | pp512@d16k      |            2,021 |            1,531 |      1.320 | 9   |
| Qwen3-8B            | Q4_K_M   | pp4k@d16k       |            1,832 |            1,620 |      1.131 | 9   |
| Qwen3-8B            | Q4_K_M   | pp2@d16k        |              127 |              133 |      0.950 | 9   |
| Qwen3-8B            | Q4_K_M   | pp4@d16k        |              258 |              224 |      1.152 | 9   |
| Qwen3-8B            | Q4_K_M   | pp8@d16k        |              436 |              336 |      1.297 | 9   |
| Qwen3-8B            | Q4_K_M   | pp16@d16k       |              631 |              321 |      1.963 | 9   |
| Qwen3-8B            | Q4_K_M   | tg256@d16k      |              105 |              104 |      1.007 | 9   |
| Qwen3-8B            | Q4_K_M   | pg2048,256@d16k |              637 |              602 |      1.057 | 9   |
| Qwen3-8B            | Q4_K_M   | pp512@d32k      |            1,278 |            1,064 |      1.201 | 9   |
| Qwen3-8B            | Q4_K_M   | pp4k@d32k       |            1,199 |            1,113 |      1.078 | 9   |
| Qwen3-8B            | Q4_K_M   | pp2@d32k        |             87.6 |              111 |      0.786 | 9   |
| Qwen3-8B            | Q4_K_M   | pp4@d32k        |              217 |              193 |      1.123 | 9   |
| Qwen3-8B            | Q4_K_M   | pp8@d32k        |              366 |              288 |      1.273 | 9   |
| Qwen3-8B            | Q4_K_M   | pp16@d32k       |              487 |              274 |      1.776 | 9   |
| Qwen3-8B            | Q4_K_M   | tg256@d32k      |             66.4 |             80.2 |      0.828 | 9   |
| Qwen3-8B            | Q4_K_M   | pg2048,256@d32k |              367 |              452 |      0.812 | 9   |
| ERNIE-4.5-0.3B-PT   | F16      | pp512@d0        |           25,140 |           38,703 |      0.650 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | tg128@d0        |              812 |              710 |      1.143 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp2@d0          |              944 |              943 |      1.002 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4@d0          |            1,672 |            1,559 |      1.073 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp8@d0          |            2,803 |            2,582 |      1.085 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp16@d0         |            4,032 |            4,485 |      0.899 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | tg64@d4k        |              657 |              632 |      1.039 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4@d4k         |            1,394 |            1,200 |      1.162 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp8k@d0         |           22,713 |           27,215 |      0.835 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp16k@d0        |           17,266 |           17,668 |      0.977 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp32k@d0        |           11,530 |           10,236 |      1.126 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp512@d16k      |           10,349 |            7,213 |      1.435 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4k@d16k       |           10,760 |            8,440 |      1.275 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp2@d16k        |              542 |              527 |      1.029 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4@d16k        |              727 |              916 |      0.794 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp8@d16k        |            1,021 |            1,409 |      0.724 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp16@d16k       |            1,515 |            1,776 |      0.853 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | tg256@d16k      |              420 |              493 |      0.853 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pg2048,256@d16k |            2,868 |            3,107 |      0.923 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp512@d32k      |            6,514 |            4,302 |      1.514 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4k@d32k       |            6,485 |            4,864 |      1.333 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp2@d32k        |              362 |              437 |      0.829 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4@d32k        |              497 |              717 |      0.693 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp8@d32k        |              815 |            1,022 |      0.798 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp16@d32k       |              912 |            1,241 |      0.735 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | tg256@d32k      |              382 |              390 |      0.980 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pg2048,256@d32k |            2,329 |            2,155 |      1.081 | 7   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp512@d0        |            4,053 |            4,034 |      1.005 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg128@d0        |              214 |              245 |      0.873 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp2@d0          |              197 |              259 |      0.762 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d0          |              322 |              375 |      0.859 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp8@d0          |              444 |              474 |      0.936 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp16@d0         |              456 |              416 |      1.095 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg64@d4k        |              183 |              212 |      0.863 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d4k         |              275 |              268 |      1.026 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp8k@d0         |            3,339 |            3,182 |      1.049 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp16k@d0        |            2,725 |            2,498 |      1.091 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp32k@d0        |            1,812 |            1,741 |      1.041 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp512@d16k      |            1,766 |            1,541 |      1.146 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4k@d16k       |            1,700 |            1,592 |      1.068 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp2@d16k        |              115 |              149 |      0.772 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d16k        |              224 |              215 |      1.041 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp8@d16k        |              311 |              291 |      1.067 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp16@d16k       |              371 |              296 |      1.252 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg128@d16k      |              120 |              151 |       0.80 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg256@d16k      |              115 |              163 |      0.706 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pg2048,256@d16k |              687 |              794 |      0.865 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pg8192,512@d16k |              783 |              928 |       0.84 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp512@d32k      |            1,097 |              984 |      1.115 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4k@d32k       |            1,020 |            1,015 |      1.005 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp2@d32k        |             81.6 |              124 |      0.657 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d32k        |              184 |              176 |      1.047 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp8@d32k        |              275 |              233 |      1.181 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp16@d32k       |              311 |              251 |      1.241 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg128@d32k      |               83 |              117 |       0.71 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg256@d32k      |             80.1 |              124 |      0.648 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pg2048,256@d32k |              432 |              557 |      0.776 | 9   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pg8192,512@d32k |              469 |              653 |       0.72 | 2   |
| Qwen3-8B            | Q6_K     | pp512@d0        |            3,251 |            3,092 |       1.05 | 1   |
| Qwen3-8B            | Q6_K     | tg128@d0        |              121 |              118 |       1.02 | 1   |
| Qwen3-8B            | Q6_K     | pp2@d0          |              165 |              197 |       0.83 | 2   |
| Qwen3-8B            | Q6_K     | pp4@d0          |              398 |              362 |       1.10 | 2   |
| Qwen3-8B            | Q6_K     | pp8@d0          |              681 |              506 |       1.34 | 2   |
| Qwen3-8B            | Q6_K     | pp16@d0         |            1,078 |              504 |       2.14 | 2   |
| Qwen3-8B            | Q6_K     | tg64@d4k        |              111 |              108 |       1.03 | 1   |
| Qwen3-8B            | Q6_K     | pp4@d4k         |              297 |              230 |       1.29 | 1   |
| Qwen3-8B            | Q6_K     | pp16k@d0        |            2,109 |            2,218 |       0.95 | 2   |
| Qwen3-8B            | Q6_K     | pp32k@d0        |            1,544 |            1,688 |       0.91 | 2   |
| Qwen3-8B            | Q6_K     | pp2@d16k        |              111 |              120 |       0.92 | 2   |
| Qwen3-8B            | Q6_K     | pp4@d16k        |              188 |              206 |       0.91 | 2   |
| Qwen3-8B            | Q6_K     | pp8@d16k        |              247 |              272 |       0.91 | 2   |
| Qwen3-8B            | Q6_K     | pp16@d16k       |              440 |              271 |       1.62 | 2   |
| Qwen3-8B            | Q6_K     | pp2@d32k        |               81 |              102 |       0.79 | 2   |
| Qwen3-8B            | Q6_K     | pp4@d32k        |              107 |              176 |       0.61 | 2   |
| Qwen3-8B            | Q6_K     | pp8@d32k        |              136 |              241 |       0.56 | 2   |
| Qwen3-8B            | Q6_K     | pp16@d32k       |              285 |              240 |       1.19 | 2   |
| Qwen3-8B            | Q6_K     | tg256@d16k      |               88 |               89 |       0.99 | 2   |
| Qwen3-8B            | Q6_K     | tg256@d32k      |               60 |               72 |       0.84 | 2   |
| Qwen3-8B            | Q6_K     | pg2048,256@d16k |              526 |              539 |       0.98 | 2   |
| Qwen3-8B            | Q6_K     | pg2048,256@d32k |              325 |              417 |       0.78 | 2   |
| Qwen3-8B            | Q6_K     | pg8192,512@d16k |              699 |              729 |       0.96 | 2   |
| Qwen3-8B            | Q6_K     | pg8192,512@d32k |              429 |              551 |       0.78 | 2   |
| Bonsai-1.7B         | Q1_0     | pp512@d0        |            5,816 |           12,591 |      0.462 | 8   |
| Bonsai-1.7B         | Q1_0     | tg128@d0        |              681 |              629 |      1.083 | 8   |
| Bonsai-1.7B         | Q1_0     | pp2@d0          |              524 |              582 |      0.900 | 8   |
| Bonsai-1.7B         | Q1_0     | pp4@d0          |              898 |              875 |      1.026 | 8   |
| Bonsai-1.7B         | Q1_0     | pp8@d0          |            1,569 |            1,346 |      1.166 | 8   |
| Bonsai-1.7B         | Q1_0     | pp16@d0         |            2,343 |            1,550 |      1.511 | 8   |
| Bonsai-1.7B         | Q1_0     | tg64@d4k        |              518 |              404 |      1.285 | 8   |
| Bonsai-1.7B         | Q1_0     | pp4@d4k         |              978 |              448 |      2.184 | 8   |
| Bonsai-1.7B         | Q1_0     | pp8k@d0         |            6,917 |            9,716 |      0.712 | 8   |
| Bonsai-1.7B         | Q1_0     | pp16k@d0        |            5,934 |            6,948 |      0.854 | 8   |
| Bonsai-1.7B         | Q1_0     | pp32k@d0        |            4,522 |            4,409 |      1.026 | 8   |
| Bonsai-1.7B         | Q1_0     | pp512@d16k      |            4,148 |            3,492 |      1.188 | 8   |
| Bonsai-1.7B         | Q1_0     | pp4k@d16k       |            4,351 |            3,833 |      1.135 | 8   |
| Bonsai-1.7B         | Q1_0     | pp2@d16k        |              316 |              182 |      1.739 | 8   |
| Bonsai-1.7B         | Q1_0     | pp4@d16k        |              458 |              233 |      1.965 | 8   |
| Bonsai-1.7B         | Q1_0     | pp8@d16k        |            1,021 |              295 |      3.457 | 8   |
| Bonsai-1.7B         | Q1_0     | pp16@d16k       |            1,798 |              786 |      2.287 | 8   |
| Bonsai-1.7B         | Q1_0     | tg256@d16k      |              280 |              260 |      1.078 | 8   |
| Bonsai-1.7B         | Q1_0     | pg2048,256@d16k |            1,618 |            1,459 |      1.109 | 8   |
| Bonsai-1.7B         | Q1_0     | pp512@d32k      | not run: context | not run: context |          - | 8   |
| Bonsai-1.7B         | Q1_0     | pp4k@d32k       | not run: context | not run: context |          - | 8   |
| Bonsai-1.7B         | Q1_0     | pp2@d32k        | not run: context | not run: context |          - | 8   |
| Bonsai-1.7B         | Q1_0     | pp4@d32k        | not run: context | not run: context |          - | 8   |
| Bonsai-1.7B         | Q1_0     | pp8@d32k        | not run: context | not run: context |          - | 8   |
| Bonsai-1.7B         | Q1_0     | pp16@d32k       | not run: context | not run: context |          - | 8   |
| Bonsai-1.7B         | Q1_0     | tg256@d32k      | not run: context | not run: context |          - | 8   |
| Bonsai-1.7B         | Q1_0     | pg2048,256@d32k | not run: context | not run: context |          - | 8   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp512@d0        |            6,294 |           13,775 |      0.457 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg128@d0        |              700 |              602 |      1.163 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp2@d0          |              578 |              646 |      0.895 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d0          |            1,082 |            1,080 |      1.002 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8@d0          |            1,779 |            1,749 |      1.017 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16@d0         |            2,604 |            1,603 |      1.624 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg64@d4k        |              526 |              404 |      1.301 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d4k         |            1,058 |              496 |      2.132 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8k@d0         |            6,945 |            9,765 |      0.711 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16k@d0        |            5,976 |            6,985 |      0.856 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp32k@d0        |            4,585 |            4,430 |      1.035 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp512@d16k      |            4,298 |            3,634 |      1.183 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4k@d16k       |            4,372 |            3,894 |      1.123 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp2@d16k        |              348 |              184 |      1.889 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d16k        |              489 |              242 |      2.015 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8@d16k        |            1,263 |              312 |      4.051 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16@d16k       |            1,814 |              770 |      2.357 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg256@d16k      |              275 |              255 |      1.078 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pg2048,256@d16k |            1,598 |            1,448 |      1.104 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp512@d32k      | not run: context | not run: context |          - | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4k@d32k       | not run: context | not run: context |          - | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp2@d32k        | not run: context | not run: context |          - | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d32k        | not run: context | not run: context |          - | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8@d32k        | not run: context | not run: context |          - | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16@d32k       | not run: context | not run: context |          - | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg256@d32k      | not run: context | not run: context |          - | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pg2048,256@d32k | not run: context | not run: context |          - | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp512@d0        |            5,657 |            8,522 |      0.664 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | tg128@d0        |              571 |              455 |      1.255 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp2@d0          |              424 |              490 |      0.865 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4@d0          |              736 |              830 |      0.886 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp8@d0          |            1,179 |            1,234 |      0.955 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp16@d0         |            1,855 |              518 |      3.583 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | tg64@d4k        |              531 |              431 |      1.232 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4@d4k         |            1,021 |              711 |      1.436 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp8k@d0         |            7,038 |            8,740 |      0.805 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp16k@d0        |            6,595 |            8,166 |      0.808 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp32k@d0        |            5,840 |            7,066 |      0.826 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp512@d16k      |            5,047 |            5,524 |      0.914 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4k@d16k       |            5,700 |            6,289 |      0.906 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp2@d16k        |              481 |              338 |      1.421 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4@d16k        |              870 |              540 |      1.612 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp8@d16k        |            1,372 |              685 |      2.002 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp16@d16k       |            1,992 |              317 |      6.285 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | tg256@d16k      |              423 |              385 |      1.100 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pg2048,256@d16k |            2,388 |            2,321 |      1.029 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp512@d32k      |            4,168 |            4,246 |      0.982 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4k@d32k       |            4,490 |            4,969 |      0.904 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp2@d32k        |              409 |              304 |      1.344 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4@d32k        |              743 |              415 |      1.791 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp8@d32k        |            1,061 |              550 |      1.929 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp16@d32k       |            1,362 |              310 |      4.389 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | tg256@d32k      |              398 |              340 |      1.173 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pg2048,256@d32k |            2,101 |            1,967 |      1.068 | 8   |
| Ternary-Bonsai-2-2B | Q2_0     | pp512@d0        |            6,054 |           12,067 |      0.502 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | tg128@d0        |              400 |              446 |      0.895 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp2@d0          |              479 |              497 |      0.964 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp4@d0          |              855 |              897 |      0.953 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp8@d0          |            1,391 |            1,499 |      0.928 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp16@d0         |            2,152 |            1,365 |      1.576 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | tg64@d4k        |              370 |              423 |      0.874 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp4@d4k         |            1,261 |              760 |      1.658 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp8k@d0         |            7,128 |           12,077 |      0.590 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp16k@d0        |            6,679 |           10,849 |      0.616 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp32k@d0        |            5,909 |            9,008 |      0.656 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp512@d16k      |            5,255 |            6,786 |      0.774 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp4k@d16k       |            5,782 |            8,030 |      0.720 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp2@d16k        |              557 |              343 |      1.624 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp4@d16k        |              970 |              574 |      1.691 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp8@d16k        |            1,545 |              803 |      1.924 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp16@d16k       |            2,216 |              873 |      2.538 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | tg256@d16k      |              320 |              378 |      0.848 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pg2048,256@d16k |            1,995 |            2,459 |      0.812 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp512@d32k      |            4,343 |            5,122 |      0.848 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp4k@d32k       |            4,538 |            6,004 |      0.756 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp2@d32k        |              473 |              307 |      1.538 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp4@d32k        |              883 |              479 |      1.845 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp8@d32k        |            1,220 |              609 |      2.002 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp16@d32k       |            1,442 |              823 |      1.752 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | tg256@d32k      |              313 |              336 |      0.934 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pg2048,256@d32k |            1,826 |            2,084 |      0.876 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp512@d0        |            6,070 |           12,149 |      0.500 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | tg128@d0        |              401 |              454 |      0.885 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp2@d0          |              485 |              501 |      0.968 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp4@d0          |              859 |              903 |      0.951 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp8@d0          |            1,415 |            1,512 |      0.936 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp16@d0         |            2,208 |            1,372 |      1.609 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | tg64@d4k        |              374 |              431 |      0.867 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp4@d4k         |            1,331 |              787 |      1.692 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp8k@d0         |            7,119 |           12,069 |      0.590 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp16k@d0        |            6,679 |           10,854 |      0.615 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp32k@d0        |            5,904 |            9,010 |      0.655 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp512@d16k      |            5,253 |            6,809 |      0.771 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp4k@d16k       |            5,767 |            7,990 |      0.722 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp2@d16k        |              565 |              343 |      1.645 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp4@d16k        |            1,010 |              579 |      1.744 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp8@d16k        |            1,577 |              787 |      2.003 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp16@d16k       |            2,208 |              912 |      2.420 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | tg256@d16k      |              319 |              383 |      0.833 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pg2048,256@d16k |            1,998 |            2,480 |      0.806 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp512@d32k      |            4,285 |            5,121 |      0.837 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp4k@d32k       |            4,524 |            5,996 |      0.754 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp2@d32k        |              477 |              309 |      1.545 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp4@d32k        |              849 |              474 |      1.789 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp8@d32k        |            1,231 |              615 |      2.002 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp16@d32k       |            1,457 |              800 |      1.822 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | tg256@d32k      |              314 |              339 |      0.924 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pg2048,256@d32k |            1,821 |            2,096 |      0.869 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp512@d0        |            1,640 |            3,333 |      0.492 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | tg128@d0        |              274 |              248 |      1.105 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp2@d0          |              328 |              331 |      0.990 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp4@d0          |              596 |              538 |      1.107 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp8@d0          |              930 |              806 |      1.153 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp16@d0         |            1,273 |              753 |      1.689 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | tg64@d4k        |              231 |              199 |      1.160 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp4@d4k         |              458 |              281 |      1.629 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp8k@d0         |            1,523 |            2,745 |      0.555 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp16k@d0        |            1,387 |            2,194 |      0.632 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp32k@d0        |            1,163 |            1,563 |      0.744 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp512@d16k      |            1,178 |            1,374 |      0.858 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp4k@d16k       |            1,121 |            1,432 |      0.783 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp2@d16k        |              174 |              130 |      1.342 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp4@d16k        |              238 |              175 |      1.363 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp8@d16k        |              621 |              225 |      2.755 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp16@d16k       |              755 |              349 |      2.165 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | tg256@d16k      |              149 |              144 |      1.038 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pg2048,256@d16k |              646 |              700 |      0.922 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp512@d32k      |              889 |              906 |      0.981 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp4k@d32k       |              852 |              941 |      0.905 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp2@d32k        |              110 |             93.0 |      1.187 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp4@d32k        |              124 |              121 |      1.026 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp8@d32k        |              473 |              155 |      3.055 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp16@d32k       |              551 |              288 |      1.917 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | tg256@d32k      |             83.0 |              104 |      0.799 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pg2048,256@d32k |              369 |              487 |      0.756 | 6   |

### Runs

Models of runs 1 to 3: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`,
`unsloth/Qwen3-1.7B-GGUF:Q4_K_M`, `unsloth/Qwen3-8B-GGUF:Q6_K` and
`unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M`, blobs checked against their `sha256` names.
The ratio is the one `infr compare` printed (two decimals).

1. **2026-12-12, shallow sweep, all four models.**
   - infr: release at `c3367895`.
   - llama.cpp: `89a6a470`, `ref/llama.cpp/build-vulkan/bin/llama-bench`
     (`-DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=OFF`, release, static).
   - Driver: Mesa 26.3.1-arch1.3 RADV, `--dev Vulkan0`; kernel not recorded.
   - Command:
     `infr compare --sweep --dev Vulkan0 -r 3 --llama-bench <llama-bench> <model>`.
   - Arm order: not recorded. Reps: `-r 3`.
   - Load: each model's runs under one `gatr perf` lock; 1-minute load at the
     start in the table under run 3.
   - Ubatch: not recorded.
2. **2026-12-12, depth run, Qwen3-1.7B, Qwen3-8B Q6_K and Qwen3-30B-A3B.** Same
   builds, driver and reps as run 1; each model's runs under one `gatr perf`
   lock.
   - Command:
     `infr compare <model> --dev Vulkan0 -r 3 --gen 256 --turn 2048,256 --turn 8192,512 --llama-bench <llama-bench> --ctx 16384,32768`.
   - Arm order: not recorded.
   - Load: in the table under run 3.
   - Ubatch: each tool's default (the raw output prints `ubatch: tool-default`).
3. **2026-12-12, depth rerun, Qwen3-0.6B, `pg8192,512@d16k` and `@d32k`, taken
   under load; only `@d16k` is to be re-measured.** Same builds, driver,
   command, reps and ubatch as run 2, under its own `gatr perf` lock. It started
   at a 1-minute load of 9.95, which fell to 1.10 by the end. `@d32k` is not
   re-measured: plan 40 drops `pg8192,512@d32k`, as 32768 + 8704 exceeds Qwen3's
   40,960-token trained context. Rerun `@d16k` at a load below 1
   ([`tunable-shape-cells-behind`](../../backlog/tunable-shape-cells-behind.md)).

   The 1-minute load (`/proc/loadavg`, read by the harness script before and
   after each run), for the runs whose rows still cite them:

   | Model       | Shallow sweep start (run 1) | Depth run start (runs 2, 3) | Depth run end |
   | ----------- | --------------------------: | --------------------------: | ------------: |
   | 0.6B        |                           — |                        9.95 |          1.10 |
   | 1.7B        |                           — |                        0.80 |          0.57 |
   | 8B Q6_K     |                        0.37 |                        0.89 |          0.32 |
   | 30B-A3B MoE |                        0.68 |                        2.17 |          0.27 |

4. **2026-12-17, deep-cell ABBA sweep, Qwen3-0.6B and Qwen3-30B-A3B
   (`tg128@d16k` and `tg128@d32k` only; its `pp512@d16k`, `pp512@d32k` and
   `pp8@d32k` rows were superseded by Run 9).**
   - infr: release at `d05d32ad`.
   - llama.cpp: `1579b02545`, `/usr/bin/llama-bench` (Arch system Vulkan build,
     `-ngl 99 -fa 1`).
   - Driver: Mesa RADV 26.3.1, `--dev Vulkan0`; kernel `7.3.8-arch1-1`.
   - Models: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` and
     `unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M`.
   - Command: `infr bench <model> --dev Vulkan0 -p P -n N -d D -r 3 --json` vs
     `llama-bench -m <file> -dev Vulkan0 -ngl 99 -fa 1 -p P -n N -d D -r 3 -o json`.
   - Arm order: ABBA (`infr`, `llama-bench`, `llama-bench`, `infr`, 2 rounds per
     arm per cell). Reps: `-r 3` each.
   - Load: under `gatr perf`, 1-minute load 0.24 at start to 0.38 at end.
   - Ubatch: `infr` `ubatch=1024` on `Qwen3-0.6B` and `Qwen3-30B-A3B`
     (`pp512@d16k`, `pp512@d32k`, `tg128@d32k`, `pp8@d32k`), `ubatch=256` on
     `Qwen3-30B-A3B` `tg128@d16k`; `llama-bench` `n_ubatch=512`, `n_batch=2048`.
   - Placement and KV dtype: `kv_k: f16, kv_v: f16` on all cells;
     `experts_paged: 0/48` (resident in VRAM at both 16k and 32k) on all 5
     `Qwen3-30B-A3B` cells.

   | Cell                     | infr rounds (t/s) | llama.cpp rounds (t/s) | ratio |
   | ------------------------ | ----------------- | ---------------------- | ----: |
   | Qwen3-0.6B tg128@d16k    | 281.52 / 281.30   | 275.94 / 277.01        | 1.018 |
   | Qwen3-0.6B tg128@d32k    | 177.17 / 177.11   | 173.74 / 173.72        | 1.020 |
   | Qwen3-30B-A3B tg128@d16k | 120.53 / 120.41   | 151.01 / 151.38        | 0.797 |
   | Qwen3-30B-A3B tg128@d32k | 82.60 / 82.62     | 116.93 / 117.29        | 0.705 |

5. **2026-12-21, `--standard` sweep, Qwen3-0.6B and Qwen3-1.7B (`Q4_K_M`;
   `Qwen3-8B Q4_K_M` from this sweep was superseded by Run 9, and
   `ERNIE-4.5-0.3B-PT F16` by Run 7).**
   - infr: release at `f8907437`.
   - llama.cpp: build `89a6a470` (number 3138),
     `ref/llama.cpp/build-vulkan/bin/llama-bench`
     (`-DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=OFF`, release, static; from that
     build directory's `CMakeCache.txt`: `CMAKE_BUILD_TYPE=Release`,
     `BUILD_SHARED_LIBS=OFF`, `GGML_VULKAN=ON`).
   - Driver: Mesa RADV 26.3.2, `--dev Vulkan0`; kernel `7.3.9-arch1-1`. Packages
     `mesa` and `vulkan-radeon` 26.3.2-1 and `linux` 7.3.9.arch1-1, installed
     2026-12-18 with no later upgrade of either; booted 2026-12-18 00:12:37
     +0800, after that upgrade.
   - Models: `unsloth/Qwen3-0.6B-GGUF` and `unsloth/Qwen3-1.7B-GGUF` (`Q4_K_M`;
     the sweep also ran `unsloth/Qwen3-8B-GGUF` and
     `unsloth/ERNIE-4.5-0.3B-PT-GGUF:F16`, now in Run 7).
   - Command:
     `infr compare --standard <models> --dev Vulkan0 -r 3 --llama-bench ref/llama.cpp/build-vulkan/bin/llama-bench`.
   - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3` after each tool's warm-up.
   - Load: under `gatr perf` (start 2026-12-21T08:24:31Z, end 09:16:58Z);
     1-minute load 0.89 at the start and 0.49 at the end, and 0.12 to 3.25 at
     the start of individual cells (current models in the table below).
   - Ubatch: `infr` 1024, `llama-bench` 512; KV `k f16 v f16` on every model.
   - Ratios are the three-decimal ones `infr compare` printed. Per-rep spread
     and the 1-minute load at each cell's start, verbatim from its output:

   | Model      | Shape           | infr reps (min-max) | llama.cpp reps (min-max) | 1-min load |
   | ---------- | --------------- | ------------------: | -----------------------: | ---------: |
   | Qwen3-0.6B | pp512@d0        |         29243-38685 |              12561-26065 |       0.89 |
   | Qwen3-0.6B | tg128@d0        |             664-669 |                  705-771 |       0.90 |
   | Qwen3-0.6B | pp2@d0          |             649-712 |                  809-829 |       0.90 |
   | Qwen3-0.6B | pp4@d0          |           1146-1317 |                1457-1491 |       0.91 |
   | Qwen3-0.6B | pp8@d0          |           2042-2355 |                2097-2356 |       0.91 |
   | Qwen3-0.6B | pp16@d0         |           3109-3475 |                2041-3186 |       0.91 |
   | Qwen3-0.6B | tg64@d4k        |             509-514 |                  468-482 |       0.91 |
   | Qwen3-0.6B | pp4@d4k         |           1095-1273 |                 715-1033 |       0.92 |
   | Qwen3-0.6B | pp8k@d0         |         23055-23328 |              14815-14843 |       0.92 |
   | Qwen3-0.6B | pp16k@d0        |         15135-15205 |                9680-9714 |       0.86 |
   | Qwen3-0.6B | pp32k@d0        |           8565-8619 |                5653-5661 |       0.69 |
   | Qwen3-0.6B | pp512@d16k      |           8421-8622 |                4397-4644 |       0.42 |
   | Qwen3-0.6B | pp4k@d16k       |           7861-7957 |                4835-4872 |       1.77 |
   | Qwen3-0.6B | pp2@d16k        |             290-393 |                  275-357 |       1.42 |
   | Qwen3-0.6B | pp4@d16k        |             561-600 |                  525-669 |       1.30 |
   | Qwen3-0.6B | pp8@d16k        |           1321-1476 |                  876-999 |       1.26 |
   | Qwen3-0.6B | pp16@d16k       |           2024-2326 |                1057-1116 |       1.24 |
   | Qwen3-0.6B | tg256@d16k      |             281-281 |                  275-276 |       1.13 |
   | Qwen3-0.6B | pg2048,256@d16k |           1886-1893 |                1626-1634 |       0.95 |
   | Qwen3-0.6B | pp512@d32k      |           4528-4607 |                2563-2661 |       0.62 |
   | Qwen3-0.6B | pp4k@d32k       |           4243-4270 |                2801-2833 |       1.42 |
   | Qwen3-0.6B | pp2@d32k        |             267-288 |                  189-207 |       2.24 |
   | Qwen3-0.6B | pp4@d32k        |             316-330 |                  355-403 |       1.67 |
   | Qwen3-0.6B | pp8@d32k        |             877-989 |                  634-720 |       1.17 |
   | Qwen3-0.6B | pp16@d32k       |           1486-1556 |                  773-876 |       0.91 |
   | Qwen3-0.6B | tg256@d32k      |             176-177 |                  173-174 |       0.74 |
   | Qwen3-0.6B | pg2048,256@d32k |           1150-1153 |                1015-1017 |       0.58 |
   | Qwen3-1.7B | pp512@d0        |         14622-15513 |              11306-11674 |       0.93 |
   | Qwen3-1.7B | tg128@d0        |             429-431 |                  442-457 |       1.02 |
   | Qwen3-1.7B | pp2@d0          |             495-563 |                  567-615 |       0.94 |
   | Qwen3-1.7B | pp4@d0          |            979-1037 |                 927-1065 |       0.94 |
   | Qwen3-1.7B | pp8@d0          |           1601-1727 |                1437-1761 |       0.94 |
   | Qwen3-1.7B | pp16@d0         |           2393-2665 |                1334-1662 |       0.94 |
   | Qwen3-1.7B | tg64@d4k        |             357-358 |                  334-342 |       0.94 |
   | Qwen3-1.7B | pp4@d4k         |             918-953 |                  493-745 |       0.86 |
   | Qwen3-1.7B | pp8k@d0         |         13272-13358 |                8945-8960 |       0.79 |
   | Qwen3-1.7B | pp16k@d0        |         10147-10190 |                6775-6789 |       0.62 |
   | Qwen3-1.7B | pp32k@d0        |           6680-6692 |                4516-4523 |       0.43 |
   | Qwen3-1.7B | pp512@d16k      |           6440-6611 |                3550-3825 |       0.81 |
   | Qwen3-1.7B | pp4k@d16k       |           6256-6299 |                3961-3994 |       0.71 |
   | Qwen3-1.7B | pp2@d16k        |             358-381 |                  227-262 |       0.58 |
   | Qwen3-1.7B | pp4@d16k        |             426-536 |                  416-456 |       0.64 |
   | Qwen3-1.7B | pp8@d16k        |           1143-1204 |                  699-769 |       0.54 |
   | Qwen3-1.7B | pp16@d16k       |           1821-1888 |                  758-815 |       0.42 |
   | Qwen3-1.7B | tg256@d16k      |             224-225 |                  223-224 |       0.36 |
   | Qwen3-1.7B | pg2048,256@d16k |           1518-1530 |                1333-1337 |       0.36 |
   | Qwen3-1.7B | pp512@d32k      |           3807-3882 |                2296-2370 |       0.20 |
   | Qwen3-1.7B | pp4k@d32k       |           3706-3741 |                2499-2516 |       0.32 |
   | Qwen3-1.7B | pp2@d32k        |             218-257 |                  168-192 |       0.72 |
   | Qwen3-1.7B | pp4@d32k        |             298-302 |                  314-357 |       0.75 |
   | Qwen3-1.7B | pp8@d32k        |             828-882 |                  553-592 |       0.72 |
   | Qwen3-1.7B | pp16@d32k       |           1222-1380 |                  608-659 |       0.54 |
   | Qwen3-1.7B | tg256@d32k      |             153-154 |                  135-135 |       0.33 |
   | Qwen3-1.7B | pg2048,256@d32k |           1007-1009 |                  822-825 |       0.27 |

6. **2026-12-22, `--standard` sweep of the Bonsai models against the Bonsai fork
   (`Q2_0`, `PQ2_0`, and `Q2_0_g64`; `Bonsai-1.7B Q1_0` and
   `Ternary-Bonsai-2-2B PTQ1_0` from this sweep were superseded by Run 8).**
   - infr: release at `6101a09f`, ubatch 1024.
   - llama.cpp: the Bonsai fork (`PrismML-Eng/llama.cpp`) at `ba8becb`, release,
     Vulkan, shared libraries, ubatch 512.
   - Models: `prism-ml/Ternary-Bonsai-1.7B-gguf` and
     `prism-ml/Ternary-Bonsai-8B-gguf` (`Q2_0_g64`), and
     `prism-ml/Ternary-Bonsai-2-2B-gguf` (`Q2_0`, `PQ2_0`; the sweep also ran
     `Bonsai-1.7B` `Q1_0` and `Ternary-Bonsai-2-2B` `PTQ1_0`, now in Run 8). The
     1.7B models' trained context is 32,768 tokens, so their `d32k` cells cannot
     run. KV cache `f16` on both tools.
   - Driver: Mesa 26.3.2 RADV, `--dev Vulkan0`; kernel `7.3.9-arch1-1`.
   - Command:
     `infr compare --dev Vulkan0 --llama-bench <fork llama-bench> --standard <models>`.
   - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3` after each tool's warm-up.
   - Load: one `gatr perf` lock; 1-minute load at cell start 0.10 to 1.47.

   | Model                     | Shape           | infr reps (min-max) | llama.cpp reps (min-max) | 1-min load |
   | ------------------------- | --------------- | ------------------: | -----------------------: | ---------: |
   | Ternary-Bonsai-1.7B       | pp512@d0        |           6176-6412 |              13634-13938 |       0.52 |
   | Ternary-Bonsai-1.7B       | tg128@d0        |             695-703 |                  562-621 |       0.52 |
   | Ternary-Bonsai-1.7B       | pp2@d0          |             543-627 |                  632-670 |       0.48 |
   | Ternary-Bonsai-1.7B       | pp4@d0          |           1050-1137 |                1035-1169 |       0.48 |
   | Ternary-Bonsai-1.7B       | pp8@d0          |           1725-1868 |                1591-1936 |       0.48 |
   | Ternary-Bonsai-1.7B       | pp16@d0         |           2507-2839 |                1390-1784 |       0.48 |
   | Ternary-Bonsai-1.7B       | tg64@d4k        |             525-527 |                  393-422 |       0.48 |
   | Ternary-Bonsai-1.7B       | pp4@d4k         |           1009-1115 |                  452-540 |       0.44 |
   | Ternary-Bonsai-1.7B       | pp8k@d0         |           6929-6960 |                9749-9780 |       0.40 |
   | Ternary-Bonsai-1.7B       | pp16k@d0        |           5965-5980 |                6980-6991 |       0.39 |
   | Ternary-Bonsai-1.7B       | pp32k@d0        |           4580-4592 |                4427-4434 |       0.28 |
   | Ternary-Bonsai-1.7B       | pp512@d16k      |           4282-4321 |                3483-3711 |       0.19 |
   | Ternary-Bonsai-1.7B       | pp4k@d16k       |           4364-4391 |                3883-3904 |       0.15 |
   | Ternary-Bonsai-1.7B       | pp2@d16k        |             310-381 |                  172-193 |       1.06 |
   | Ternary-Bonsai-1.7B       | pp4@d16k        |             442-520 |                  227-256 |       0.97 |
   | Ternary-Bonsai-1.7B       | pp8@d16k        |           1190-1317 |                  285-331 |       0.89 |
   | Ternary-Bonsai-1.7B       | pp16@d16k       |           1726-1889 |                  727-808 |       0.75 |
   | Ternary-Bonsai-1.7B       | tg256@d16k      |             275-276 |                  254-256 |       0.59 |
   | Ternary-Bonsai-1.7B       | pg2048,256@d16k |           1598-1600 |                1442-1451 |       0.39 |
   | Ternary-Bonsai-1.7B       | pp512@d32k      |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B       | pp4k@d32k       |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B       | pp2@d32k        |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B       | pp4@d32k        |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B       | pp8@d32k        |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B       | pp16@d32k       |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B       | tg256@d32k      |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B       | pg2048,256@d32k |                   - |                        - |       0.36 |
   | Ternary-Bonsai-2-2B       | pp512@d0        |           5925-6195 |              12023-12098 |       0.38 |
   | Ternary-Bonsai-2-2B       | tg128@d0        |             399-401 |                  429-456 |       0.43 |
   | Ternary-Bonsai-2-2B       | pp2@d0          |             461-490 |                  476-532 |       0.40 |
   | Ternary-Bonsai-2-2B       | pp4@d0          |             837-873 |                  836-984 |       0.40 |
   | Ternary-Bonsai-2-2B       | pp8@d0          |           1374-1426 |                1316-1690 |       0.40 |
   | Ternary-Bonsai-2-2B       | pp16@d0         |           2120-2168 |                1175-1533 |       0.40 |
   | Ternary-Bonsai-2-2B       | tg64@d4k        |             367-374 |                  415-429 |       0.44 |
   | Ternary-Bonsai-2-2B       | pp4@d4k         |           1131-1373 |                  708-802 |       0.38 |
   | Ternary-Bonsai-2-2B       | pp8k@d0         |           7110-7138 |              12059-12114 |       0.51 |
   | Ternary-Bonsai-2-2B       | pp16k@d0        |           6647-6702 |              10833-10864 |       0.39 |
   | Ternary-Bonsai-2-2B       | pp32k@d0        |           5900-5918 |                9001-9012 |       0.41 |
   | Ternary-Bonsai-2-2B       | pp512@d16k      |           5194-5346 |                6346-7434 |       0.28 |
   | Ternary-Bonsai-2-2B       | pp4k@d16k       |           5761-5801 |                7933-8213 |       0.18 |
   | Ternary-Bonsai-2-2B       | pp2@d16k        |             513-598 |                  274-376 |       0.35 |
   | Ternary-Bonsai-2-2B       | pp4@d16k        |            656-1107 |                  474-622 |       0.50 |
   | Ternary-Bonsai-2-2B       | pp8@d16k        |           1458-1599 |                  664-904 |       0.58 |
   | Ternary-Bonsai-2-2B       | pp16@d16k       |           2101-2353 |                  827-954 |       0.38 |
   | Ternary-Bonsai-2-2B       | tg256@d16k      |             318-322 |                  373-383 |       0.68 |
   | Ternary-Bonsai-2-2B       | pg2048,256@d16k |           1991-2004 |                2432-2483 |       0.49 |
   | Ternary-Bonsai-2-2B       | pp512@d32k      |           4305-4410 |                4827-5325 |       0.53 |
   | Ternary-Bonsai-2-2B       | pp4k@d32k       |           4510-4548 |                5888-6081 |       0.35 |
   | Ternary-Bonsai-2-2B       | pp2@d32k        |             458-488 |                  252-337 |       0.12 |
   | Ternary-Bonsai-2-2B       | pp4@d32k        |             783-931 |                  400-522 |       0.16 |
   | Ternary-Bonsai-2-2B       | pp8@d32k        |           1186-1240 |                  541-646 |       0.16 |
   | Ternary-Bonsai-2-2B       | pp16@d32k       |           1295-1510 |                  724-863 |       0.36 |
   | Ternary-Bonsai-2-2B       | tg256@d32k      |             311-316 |                  332-339 |       0.30 |
   | Ternary-Bonsai-2-2B       | pg2048,256@d32k |           1812-1836 |                2072-2094 |       0.45 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp512@d0        |           5950-6210 |              12044-12248 |       0.14 |
   | Ternary-Bonsai-2-2B-PQ2_0 | tg128@d0        |             400-402 |                  436-464 |       0.21 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp2@d0          |             463-521 |                  475-542 |       0.35 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp4@d0          |             841-876 |                 832-1014 |       0.35 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp8@d0          |           1379-1454 |                1332-1688 |       0.35 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp16@d0         |           2114-2247 |                1187-1536 |       0.40 |
   | Ternary-Bonsai-2-2B-PQ2_0 | tg64@d4k        |             369-381 |                  428-437 |       0.40 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp4@d4k         |           1207-1369 |                  720-850 |       0.34 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp8k@d0         |           7100-7130 |              12062-12079 |       0.31 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp16k@d0        |           6673-6691 |              10843-10868 |       0.24 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp32k@d0        |           5892-5915 |                9006-9018 |       0.25 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp512@d16k      |           5213-5350 |                6194-7178 |       0.59 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp4k@d16k       |           5761-5777 |                7792-8245 |       0.43 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp2@d16k        |             522-596 |                  275-378 |       0.85 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp4@d16k        |            875-1107 |                  497-623 |       0.77 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp8@d16k        |           1465-1690 |                  664-833 |       1.13 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp16@d16k       |           2154-2299 |                 842-1140 |       0.75 |
   | Ternary-Bonsai-2-2B-PQ2_0 | tg256@d16k      |             318-321 |                  379-389 |       0.49 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pg2048,256@d16k |           1992-2008 |                2449-2507 |       0.49 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp512@d32k      |           4258-4330 |                4841-5304 |       0.31 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp4k@d32k       |           4511-4542 |                5907-6065 |       0.72 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp2@d32k        |             460-493 |                  251-339 |       0.58 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp4@d32k        |             767-892 |                  398-519 |       0.49 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp8@d32k        |           1220-1254 |                  543-658 |       0.38 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pp16@d32k       |           1265-1515 |                  710-858 |       0.65 |
   | Ternary-Bonsai-2-2B-PQ2_0 | tg256@d32k      |             311-316 |                  335-343 |       0.45 |
   | Ternary-Bonsai-2-2B-PQ2_0 | pg2048,256@d32k |           1818-1831 |                2080-2104 |       0.25 |
   | Ternary-Bonsai-8B         | pp512@d0        |           1607-1660 |                3260-3415 |       0.15 |
   | Ternary-Bonsai-8B         | tg128@d0        |             273-275 |                  245-249 |       0.14 |
   | Ternary-Bonsai-8B         | pp2@d0          |             320-342 |                  284-373 |       0.20 |
   | Ternary-Bonsai-8B         | pp4@d0          |             565-610 |                  442-611 |       0.20 |
   | Ternary-Bonsai-8B         | pp8@d0          |             878-980 |                  712-883 |       0.42 |
   | Ternary-Bonsai-8B         | pp16@d0         |           1179-1364 |                  680-803 |       0.42 |
   | Ternary-Bonsai-8B         | tg64@d4k        |             230-231 |                  193-201 |       0.71 |
   | Ternary-Bonsai-8B         | pp4@d4k         |             411-480 |                  254-303 |       0.68 |
   | Ternary-Bonsai-8B         | pp8k@d0         |           1521-1526 |                2744-2748 |       0.66 |
   | Ternary-Bonsai-8B         | pp16k@d0        |           1386-1389 |                2192-2198 |       0.32 |
   | Ternary-Bonsai-8B         | pp32k@d0        |           1163-1165 |                1563-1564 |       0.14 |
   | Ternary-Bonsai-8B         | pp512@d16k      |           1177-1182 |                1338-1390 |       0.22 |
   | Ternary-Bonsai-8B         | pp4k@d16k       |           1118-1126 |                1431-1434 |       0.10 |
   | Ternary-Bonsai-8B         | pp2@d16k        |             149-188 |                  121-136 |       0.21 |
   | Ternary-Bonsai-8B         | pp4@d16k        |             229-245 |                  156-184 |       0.35 |
   | Ternary-Bonsai-8B         | pp8@d16k        |             606-632 |                  204-236 |       0.65 |
   | Ternary-Bonsai-8B         | pp16@d16k       |             732-788 |                  308-373 |       0.43 |
   | Ternary-Bonsai-8B         | tg256@d16k      |             149-150 |                  143-144 |       0.40 |
   | Ternary-Bonsai-8B         | pg2048,256@d16k |             643-648 |                  699-701 |       0.53 |
   | Ternary-Bonsai-8B         | pp512@d32k      |             884-895 |                  895-913 |       0.23 |
   | Ternary-Bonsai-8B         | pp4k@d32k       |             849-855 |                  940-942 |       0.18 |
   | Ternary-Bonsai-8B         | pp2@d32k        |             109-112 |                83.9-98.2 |       0.35 |
   | Ternary-Bonsai-8B         | pp4@d32k        |             121-127 |                  113-129 |       0.25 |
   | Ternary-Bonsai-8B         | pp8@d32k        |             463-483 |                  139-164 |       0.63 |
   | Ternary-Bonsai-8B         | pp16@d32k       |             545-560 |                  261-309 |       1.47 |
   | Ternary-Bonsai-8B         | tg256@d32k      |           82.9-83.0 |                  103-104 |       0.87 |
   | Ternary-Bonsai-8B         | pg2048,256@d32k |             368-369 |                  487-488 |       0.23 |

7. **2026-12-25, `--standard` sweep, `ERNIE-4.5-0.3B-PT F16` (`Qwen3-8B Q4_K_M`
   from this sweep was superseded by Run 9).**
   - infr: release at `f65ba697`, ubatch 1024.
   - llama.cpp: build `89a6a470`, `ref/llama.cpp/build-vulkan/bin/llama-bench`
     (Vulkan), ubatch 512.
   - Models: `unsloth/ERNIE-4.5-0.3B-PT-GGUF:F16`; KV `f16/f16`.
   - Driver: Mesa RADV 26.3.3, `--dev Vulkan0`; kernel `7.3.10-arch1-1`.
   - Command:
     `infr compare --dev Vulkan0 --llama-bench ref/llama.cpp/build-vulkan/bin/llama-bench --standard unsloth/ERNIE-4.5-0.3B-PT-GGUF:F16`.
   - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3` after each tool's warm-up.
   - Load: 1-minute load 0.13 to 4.29.
8. **2026-12-25, `--standard` sweep of `Bonsai-1.7B Q1_0` and
   `Ternary-Bonsai-2-2B PTQ1_0` against the Bonsai fork.**
   - infr: release at `f65ba697`, ubatch 1024.
   - llama.cpp: Bonsai fork (`PrismML-Eng/llama.cpp`, `llama.cpp-bonsai`) at
     `ba8becb`, `ref/llama.cpp-bonsai/build/bin/llama-bench` (Vulkan),
     ubatch 512.
   - Models: `prism-ml/Bonsai-1.7B-gguf` (`Q1_0`; trained context 32,768 tokens,
     so `d32k` cells are `not run: context`) and
     `prism-ml/Ternary-Bonsai-2-2B-gguf` (`PTQ1_0`, file
     `Ternary-Bonsai-2-2B-PQ2_0.gguf`, `PTQ1_0` quant); KV `f16/f16`.
   - Driver: Mesa RADV 26.3.3, `--dev Vulkan0`; kernel `7.3.10-arch1-1`.
   - Command:
     `infr compare --dev Vulkan0 --llama-bench ref/llama.cpp-bonsai/build/bin/llama-bench --standard prism-ml/Bonsai-1.7B-gguf prism-ml/Ternary-Bonsai-2-2B-gguf`.
   - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3` after each tool's warm-up.
   - Load: 1-minute load 0.11 to 1.89.
9. **2026-12-25, `--standard` sweep, `Qwen3-8B Q4_K_M` and
   `Qwen3-30B-A3B Q4_K_M`.**
   - infr: release at `5721c1df`, ubatch 1024.
   - llama.cpp: `llama-bench` on `PATH` (`/usr/sbin/llama-bench`), build commit
     `7b923e60af`, build 13368 (`llama-bench` does not report its build type),
     ubatch 512.
   - Models: `unsloth/Qwen3-8B-GGUF:Q4_K_M` and
     `unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M`; KV f16, `-fa auto`.
   - Driver: Mesa RADV 26.3.3, `--dev Vulkan0`; kernel `7.3.10-arch1-1` (Arch
     Linux).
   - Command:
     `gatr perf -- target/release/infr compare --dev Vulkan0 -r 3 --standard unsloth/Qwen3-8B-GGUF:Q4_K_M unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M`.
   - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3`.
   - Load: 1-minute load 0.44–7.28 on `Qwen3-8B` and 0.33–6.98 on
     `Qwen3-30B-A3B`; several early cells started while the 1-minute load was
     above 1 (residual from the prior build and concurrent agents).
   - Ratios are computed from the unrounded tool means. Per-rep spread and the
     1-minute load at each cell's start, verbatim from its output:

   | Model         | Shape           | infr reps (min-max) | llama.cpp reps (min-max) | 1-min load |
   | ------------- | --------------- | ------------------: | -----------------------: | ---------: |
   | Qwen3-8B      | pp512@d0        |           3881-4116 |                3083-3269 |       6.29 |
   | Qwen3-8B      | tg128@d0        |             149-150 |                  145-146 |       7.28 |
   | Qwen3-8B      | pp2@d0          |             191-211 |                  195-251 |       5.95 |
   | Qwen3-8B      | pp4@d0          |             365-391 |                  304-429 |       5.64 |
   | Qwen3-8B      | pp8@d0          |             636-684 |                  537-712 |       5.27 |
   | Qwen3-8B      | pp16@d0         |            921-1063 |                  413-679 |       5.00 |
   | Qwen3-8B      | tg64@d4k        |             135-136 |                  130-132 |       4.92 |
   | Qwen3-8B      | pp4@d4k         |             302-321 |                  248-276 |       4.05 |
   | Qwen3-8B      | pp8k@d0         |           3233-3251 |                2728-2732 |       3.57 |
   | Qwen3-8B      | pp16k@d0        |           2660-2675 |                2298-2301 |       3.05 |
   | Qwen3-8B      | pp32k@d0        |           1930-1946 |                1717-1745 |       1.36 |
   | Qwen3-8B      | pp512@d16k      |           2001-2050 |                1514-1551 |       0.68 |
   | Qwen3-8B      | pp4k@d16k       |           1830-1835 |                1617-1623 |       1.07 |
   | Qwen3-8B      | pp2@d16k        |             118-132 |                  126-140 |       0.61 |
   | Qwen3-8B      | pp4@d16k        |             247-269 |                  212-237 |       0.44 |
   | Qwen3-8B      | pp8@d16k        |             419-456 |                  299-362 |       1.79 |
   | Qwen3-8B      | pp16@d16k       |             617-641 |                  271-348 |       2.83 |
   | Qwen3-8B      | tg256@d16k      |             104-105 |                  104-104 |       1.88 |
   | Qwen3-8B      | pg2048,256@d16k |             635-638 |                  601-603 |       1.90 |
   | Qwen3-8B      | pp512@d32k      |           1266-1285 |                1049-1070 |       1.40 |
   | Qwen3-8B      | pp4k@d32k       |           1196-1203 |                1109-1115 |       1.04 |
   | Qwen3-8B      | pp2@d32k        |           83.7-90.4 |                  104-116 |       0.64 |
   | Qwen3-8B      | pp4@d32k        |             206-225 |                  183-204 |       0.47 |
   | Qwen3-8B      | pp8@d32k        |             351-377 |                  273-299 |       0.87 |
   | Qwen3-8B      | pp16@d32k       |             476-495 |                  257-283 |       1.38 |
   | Qwen3-8B      | tg256@d32k      |           66.2-66.6 |                80.0-80.4 |       2.72 |
   | Qwen3-8B      | pg2048,256@d32k |             366-368 |                  451-453 |       1.02 |
   | Qwen3-30B-A3B | pp512@d0        |           3954-4113 |                3846-4221 |       2.30 |
   | Qwen3-30B-A3B | tg128@d0        |             212-215 |                  241-247 |       6.03 |
   | Qwen3-30B-A3B | pp2@d0          |             184-212 |                  234-285 |       5.72 |
   | Qwen3-30B-A3B | pp4@d0          |             316-331 |                  294-456 |       5.08 |
   | Qwen3-30B-A3B | pp8@d0          |             415-471 |                  395-549 |       4.75 |
   | Qwen3-30B-A3B | pp16@d0         |             393-492 |                  330-462 |       6.98 |
   | Qwen3-30B-A3B | tg64@d4k        |             182-184 |                  209-216 |       6.50 |
   | Qwen3-30B-A3B | pp4@d4k         |             265-280 |                  233-286 |       4.73 |
   | Qwen3-30B-A3B | pp8k@d0         |           3126-3550 |                3177-3189 |       4.00 |
   | Qwen3-30B-A3B | pp16k@d0        |           2723-2727 |                2493-2503 |       2.38 |
   | Qwen3-30B-A3B | pp32k@d0        |           1811-1814 |                1738-1745 |       1.91 |
   | Qwen3-30B-A3B | pp512@d16k      |           1746-1776 |                1523-1561 |       0.74 |
   | Qwen3-30B-A3B | pp4k@d16k       |           1696-1703 |                1586-1598 |       1.80 |
   | Qwen3-30B-A3B | pp2@d16k        |             111-122 |                  127-161 |       1.36 |
   | Qwen3-30B-A3B | pp4@d16k        |             193-242 |                  192-230 |       1.20 |
   | Qwen3-30B-A3B | pp8@d16k        |             276-337 |                  266-305 |       4.49 |
   | Qwen3-30B-A3B | pp16@d16k       |             330-393 |                  275-310 |       5.40 |
   | Qwen3-30B-A3B | tg256@d16k      |             107-122 |                  163-164 |       3.45 |
   | Qwen3-30B-A3B | pg2048,256@d16k |             681-692 |                  793-795 |       1.83 |
   | Qwen3-30B-A3B | pp512@d32k      |           1095-1099 |                  976-991 |       2.85 |
   | Qwen3-30B-A3B | pp4k@d32k       |           1018-1022 |                1012-1016 |       0.94 |
   | Qwen3-30B-A3B | pp2@d32k        |           78.0-84.0 |                  114-130 |       0.33 |
   | Qwen3-30B-A3B | pp4@d32k        |             174-193 |                  158-186 |       0.45 |
   | Qwen3-30B-A3B | pp8@d32k        |             268-280 |                  203-247 |       0.55 |
   | Qwen3-30B-A3B | pp16@d32k       |             297-318 |                  239-260 |       0.65 |
   | Qwen3-30B-A3B | tg256@d32k      |           79.9-80.2 |                  123-124 |       2.70 |
   | Qwen3-30B-A3B | pg2048,256@d32k |             427-438 |                  554-558 |       0.97 |

Analysis, profiles, and lever A/Bs live in
[`../vulkan-long-context.md`](../vulkan-long-context.md),
[`../vulkan-decode.md`](../vulkan-decode.md),
[`../benchmarking.md`](../benchmarking.md), and
[`../../kernel-tuning.md`](../../kernel-tuning.md).
