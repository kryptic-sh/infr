# RX 7900 XTX (RDNA3, 24 GB) — Vulkan / RADV

| Row                  | Value                                                                                                                                                                                                                                                                                                                                                   |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 7900 XTX, RDNA3, 96 CUs                                                                                                                                                                                                                                                                                                                   |
| Device memory        | 24 GB VRAM; device-local heap size under RADV not recorded                                                                                                                                                                                                                                                                                              |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB                                                                                                                                                                                                                                                            |
| Driver               | Mesa RADV 26.3.2 (`vulkaninfo --summary`)                                                                                                                                                                                                                                                                                                               |
| OS                   | Linux (Arch); kernel `7.3.9-arch1-1` (2026-12-20; kernel at runs 1–3 not recorded)                                                                                                                                                                                                                                                                      |
| Owner                | the 9950X3D PC, Linux                                                                                                                                                                                                                                                                                                                                   |
| Last full sweep      | Bonsai models 2026-12-22 at `6101a09f` (Bonsai fork `ba8becb`; `--standard`); 2026-12-21 at `f8907437` (llama.cpp `89a6a470`; `--standard`, Qwen3-0.6B, 1.7B, 8B Q4_K_M and ERNIE-4.5-0.3B F16); earlier full sweep 2026-12-12 at `c3367895` (llama.cpp `89a6a470`); deep-cell rerun 2026-12-17 at `d05d32ad` (llama.cpp `1579b02545`, `-ngl 99 -fa 1`) |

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
| Qwen3-8B            | Q4_K_M   | pp512@d0        |            3,902 |            3,131 |      1.246 | 5   |
| Qwen3-8B            | Q4_K_M   | tg128@d0        |              146 |              143 |      1.023 | 5   |
| Qwen3-8B            | Q4_K_M   | pp2@d0          |              244 |              242 |      1.008 | 5   |
| Qwen3-8B            | Q4_K_M   | pp4@d0          |              450 |              415 |      1.083 | 5   |
| Qwen3-8B            | Q4_K_M   | pp8@d0          |              749 |              672 |      1.114 | 5   |
| Qwen3-8B            | Q4_K_M   | pp16@d0         |            1,035 |              651 |      1.591 | 5   |
| Qwen3-8B            | Q4_K_M   | tg64@d4k        |              132 |              127 |      1.040 | 5   |
| Qwen3-8B            | Q4_K_M   | pp4@d4k         |              360 |              256 |      1.404 | 5   |
| Qwen3-8B            | Q4_K_M   | pp8k@d0         |            3,214 |            2,723 |      1.180 | 5   |
| Qwen3-8B            | Q4_K_M   | pp16k@d0        |            2,637 |            2,285 |      1.154 | 5   |
| Qwen3-8B            | Q4_K_M   | pp32k@d0        |            1,926 |            1,723 |      1.117 | 5   |
| Qwen3-8B            | Q4_K_M   | pp512@d16k      |            1,986 |            1,505 |      1.320 | 5   |
| Qwen3-8B            | Q4_K_M   | pp4k@d16k       |            1,822 |            1,591 |      1.145 | 5   |
| Qwen3-8B            | Q4_K_M   | pp2@d16k        |              147 |              131 |      1.127 | 5   |
| Qwen3-8B            | Q4_K_M   | pp4@d16k        |              207 |              224 |      0.926 | 5   |
| Qwen3-8B            | Q4_K_M   | pp8@d16k        |              497 |              346 |      1.439 | 5   |
| Qwen3-8B            | Q4_K_M   | pp16@d16k       |              624 |              322 |      1.938 | 5   |
| Qwen3-8B            | Q4_K_M   | tg256@d16k      |              101 |              101 |      0.997 | 5   |
| Qwen3-8B            | Q4_K_M   | pg2048,256@d16k |              623 |              590 |      1.057 | 5   |
| Qwen3-8B            | Q4_K_M   | pp512@d32k      |            1,283 |            1,041 |      1.233 | 5   |
| Qwen3-8B            | Q4_K_M   | pp4k@d32k       |            1,196 |            1,093 |      1.094 | 5   |
| Qwen3-8B            | Q4_K_M   | pp2@d32k        |             96.1 |              109 |      0.883 | 5   |
| Qwen3-8B            | Q4_K_M   | pp4@d32k        |              114 |              190 |      0.600 | 5   |
| Qwen3-8B            | Q4_K_M   | pp8@d32k        |              393 |              286 |      1.375 | 5   |
| Qwen3-8B            | Q4_K_M   | pp16@d32k       |              487 |              274 |      1.781 | 5   |
| Qwen3-8B            | Q4_K_M   | tg256@d32k      |             66.1 |             79.0 |      0.836 | 5   |
| Qwen3-8B            | Q4_K_M   | pg2048,256@d32k |              365 |              444 |      0.824 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp512@d0        |           16,972 |           37,668 |      0.451 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | tg128@d0        |              365 |              702 |      0.520 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp2@d0          |              163 |              945 |      0.172 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4@d0          |              329 |            1,560 |      0.211 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp8@d0          |              642 |            2,576 |      0.249 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp16@d0         |            1,165 |            4,515 |      0.258 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | tg64@d4k        |              334 |              630 |      0.530 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4@d4k         |              377 |            1,167 |      0.323 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp8k@d0         |           16,428 |           26,229 |      0.626 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp16k@d0        |           13,180 |           17,309 |      0.761 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp32k@d0        |            9,536 |           10,085 |      0.946 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp512@d16k      |            8,622 |            7,357 |      1.172 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4k@d16k       |            8,990 |            8,350 |      1.077 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp2@d16k        |              159 |              530 |      0.300 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4@d16k        |              249 |              909 |      0.273 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp8@d16k        |              461 |            1,410 |      0.327 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp16@d16k       |              763 |            1,757 |      0.434 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | tg256@d16k      |              253 |              489 |      0.517 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pg2048,256@d16k |            1,873 |            3,093 |      0.605 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp512@d32k      |            5,805 |            4,291 |      1.353 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4k@d32k       |            5,745 |            4,806 |      1.195 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp2@d32k        |              137 |              442 |      0.309 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4@d32k        |              247 |              712 |      0.346 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp8@d32k        |              413 |            1,016 |      0.407 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pp16@d32k       |              552 |            1,200 |      0.460 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | tg256@d32k      |              245 |              390 |      0.629 | 5   |
| ERNIE-4.5-0.3B-PT   | F16      | pg2048,256@d32k |            1,655 |            2,149 |      0.770 | 5   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp512@d0        |            3,883 |            4,149 |       0.94 | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg128@d0        |              214 |              242 |       0.88 | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp2@d0          |              224 |              284 |       0.79 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d0          |              277 |              440 |       0.63 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp8@d0          |              435 |              548 |       0.79 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp16@d0         |              480 |              433 |       1.11 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg64@d4k        |              182 |              200 |       0.91 | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d4k         |              269 |              260 |       1.03 | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp16k@d0        |            2,294 |            2,494 |       0.92 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp32k@d0        |            1,517 |            1,728 |       0.88 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp512@d16k      |            1,767 |            1,643 |       1.08 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp512@d32k      |            1,090 |            1,020 |       1.07 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp2@d16k        |              131 |              156 |       0.84 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d16k        |              159 |              208 |       0.76 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp8@d16k        |              213 |              283 |       0.75 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp16@d16k       |              258 |              287 |       0.90 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp2@d32k        |               84 |              131 |       0.65 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d32k        |              103 |              169 |       0.61 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp8@d32k        |              135 |              244 |       0.55 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp16@d32k       |              177 |              246 |       0.72 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg128@d16k      |              120 |              151 |       0.80 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg128@d32k      |               83 |              117 |       0.71 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg256@d16k      |              120 |              153 |       0.78 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg256@d32k      |               79 |              119 |       0.67 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pg2048,256@d16k |              637 |              774 |       0.82 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pg2048,256@d32k |              411 |              536 |       0.77 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pg8192,512@d16k |              783 |              928 |       0.84 | 2   |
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
| Bonsai-1.7B         | Q1_0     | pp512@d0        |            4,894 |           12,174 |      0.402 | 6   |
| Bonsai-1.7B         | Q1_0     | tg128@d0        |              254 |              629 |      0.404 | 6   |
| Bonsai-1.7B         | Q1_0     | pp2@d0          |             82.0 |              581 |      0.141 | 6   |
| Bonsai-1.7B         | Q1_0     | pp4@d0          |              165 |              884 |      0.186 | 6   |
| Bonsai-1.7B         | Q1_0     | pp8@d0          |              312 |            1,335 |      0.233 | 6   |
| Bonsai-1.7B         | Q1_0     | pp16@d0         |              555 |            1,607 |      0.345 | 6   |
| Bonsai-1.7B         | Q1_0     | tg64@d4k        |              225 |              415 |      0.542 | 6   |
| Bonsai-1.7B         | Q1_0     | pp4@d4k         |              166 |              448 |      0.371 | 6   |
| Bonsai-1.7B         | Q1_0     | pp8k@d0         |            5,590 |            9,742 |      0.574 | 6   |
| Bonsai-1.7B         | Q1_0     | pp16k@d0        |            4,938 |            6,994 |      0.706 | 6   |
| Bonsai-1.7B         | Q1_0     | pp32k@d0        |            3,947 |            4,433 |      0.890 | 6   |
| Bonsai-1.7B         | Q1_0     | pp512@d16k      |            3,730 |            3,529 |      1.057 | 6   |
| Bonsai-1.7B         | Q1_0     | pp4k@d16k       |            3,786 |            3,896 |      0.972 | 6   |
| Bonsai-1.7B         | Q1_0     | pp2@d16k        |             75.6 |              183 |      0.413 | 6   |
| Bonsai-1.7B         | Q1_0     | pp4@d16k        |              142 |              237 |      0.597 | 6   |
| Bonsai-1.7B         | Q1_0     | pp8@d16k        |              283 |              296 |      0.956 | 6   |
| Bonsai-1.7B         | Q1_0     | pp16@d16k       |              494 |              786 |      0.629 | 6   |
| Bonsai-1.7B         | Q1_0     | tg256@d16k      |              164 |              260 |      0.630 | 6   |
| Bonsai-1.7B         | Q1_0     | pg2048,256@d16k |            1,077 |            1,467 |      0.734 | 6   |
| Bonsai-1.7B         | Q1_0     | pp512@d32k      | not run: context | not run: context |          - | 6   |
| Bonsai-1.7B         | Q1_0     | pp4k@d32k       | not run: context | not run: context |          - | 6   |
| Bonsai-1.7B         | Q1_0     | pp2@d32k        | not run: context | not run: context |          - | 6   |
| Bonsai-1.7B         | Q1_0     | pp4@d32k        | not run: context | not run: context |          - | 6   |
| Bonsai-1.7B         | Q1_0     | pp8@d32k        | not run: context | not run: context |          - | 6   |
| Bonsai-1.7B         | Q1_0     | pp16@d32k       | not run: context | not run: context |          - | 6   |
| Bonsai-1.7B         | Q1_0     | tg256@d32k      | not run: context | not run: context |          - | 6   |
| Bonsai-1.7B         | Q1_0     | pg2048,256@d32k | not run: context | not run: context |          - | 6   |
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
| Ternary-Bonsai-2-2B | PTQ1_0   | pp512@d0        |            3,272 |            8,540 |      0.383 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | tg128@d0        |              130 |              453 |      0.288 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp2@d0          |             48.9 |              475 |      0.103 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4@d0          |             97.7 |              825 |      0.118 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp8@d0          |              190 |            1,310 |      0.145 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp16@d0         |              355 |              518 |      0.684 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | tg64@d4k        |              134 |              428 |      0.313 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4@d4k         |             96.4 |              709 |      0.136 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp8k@d0         |            3,365 |            8,767 |      0.384 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp16k@d0        |            3,261 |            8,125 |      0.401 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp32k@d0        |            3,071 |            7,062 |      0.435 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp512@d16k      |            2,959 |            5,563 |      0.532 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4k@d16k       |            3,033 |            6,310 |      0.481 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp2@d16k        |             47.3 |              342 |      0.138 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4@d16k        |             94.8 |              528 |      0.180 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp8@d16k        |              182 |              650 |      0.280 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp16@d16k       |              333 |              318 |      1.047 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | tg256@d16k      |              123 |              386 |      0.319 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pg2048,256@d16k |              835 |            2,327 |      0.359 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp512@d32k      |            2,632 |            4,282 |      0.615 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4k@d32k       |            2,656 |            4,999 |      0.531 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp2@d32k        |             46.4 |              303 |      0.153 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4@d32k        |             93.2 |              410 |      0.228 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp8@d32k        |              175 |              548 |      0.319 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp16@d32k       |              318 |              301 |      1.055 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | tg256@d32k      |              123 |              339 |      0.363 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pg2048,256@d32k |              814 |            1,970 |      0.413 | 6   |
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

4. **2026-12-17, deep-cell ABBA sweep, Qwen3-0.6B and Qwen3-30B-A3B.**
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
   | Qwen3-0.6B pp512@d16k    | 9054.08 / 8970.40 | 4896.04 / 4868.84      | 1.846 |
   | Qwen3-0.6B tg128@d16k    | 281.52 / 281.30   | 275.94 / 277.01        | 1.018 |
   | Qwen3-0.6B pp512@d32k    | 4639.72 / 4610.06 | 2791.66 / 2799.91      | 1.654 |
   | Qwen3-0.6B tg128@d32k    | 177.17 / 177.11   | 173.74 / 173.72        | 1.020 |
   | Qwen3-30B-A3B pp512@d16k | 1768.89 / 1765.17 | 1643.46 / 1641.70      | 1.076 |
   | Qwen3-30B-A3B tg128@d16k | 120.53 / 120.41   | 151.01 / 151.38        | 0.797 |
   | Qwen3-30B-A3B pp512@d32k | 1090.04 / 1089.89 | 1019.61 / 1019.69      | 1.069 |
   | Qwen3-30B-A3B tg128@d32k | 82.60 / 82.62     | 116.93 / 117.29        | 0.705 |
   | Qwen3-30B-A3B pp8@d32k   | 134.85 / 135.84   | 245.71 / 242.81        | 0.554 |

5. **2026-12-21, `--standard` sweep, Qwen3-0.6B, Qwen3-1.7B, Qwen3-8B Q4_K_M and
   ERNIE-4.5-0.3B-PT F16.**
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
   - Models: `unsloth/Qwen3-0.6B-GGUF`, `unsloth/Qwen3-1.7B-GGUF`,
     `unsloth/Qwen3-8B-GGUF` (all `Q4_K_M`) and
     `unsloth/ERNIE-4.5-0.3B-PT-GGUF:F16`.
   - Command:
     `infr compare --standard <models> --dev Vulkan0 -r 3 --llama-bench ref/llama.cpp/build-vulkan/bin/llama-bench`.
   - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3` after each tool's warm-up.
   - Load: under `gatr perf` (start 2026-12-21T08:24:31Z, end 09:16:58Z);
     1-minute load 0.89 at the start and 0.49 at the end, and 0.12 to 3.25 at
     the start of individual cells (in the table below).
   - Ubatch: `infr` 1024, `llama-bench` 512; KV `k f16 v f16` on every model.
   - Ratios are the three-decimal ones `infr compare` printed. Per-rep spread
     and the 1-minute load at each cell's start, verbatim from its output:

   | Model             | Shape           | infr reps (min-max) | llama.cpp reps (min-max) | 1-min load |
   | ----------------- | --------------- | ------------------: | -----------------------: | ---------: |
   | Qwen3-0.6B        | pp512@d0        |         29243-38685 |              12561-26065 |       0.89 |
   | Qwen3-0.6B        | tg128@d0        |             664-669 |                  705-771 |       0.90 |
   | Qwen3-0.6B        | pp2@d0          |             649-712 |                  809-829 |       0.90 |
   | Qwen3-0.6B        | pp4@d0          |           1146-1317 |                1457-1491 |       0.91 |
   | Qwen3-0.6B        | pp8@d0          |           2042-2355 |                2097-2356 |       0.91 |
   | Qwen3-0.6B        | pp16@d0         |           3109-3475 |                2041-3186 |       0.91 |
   | Qwen3-0.6B        | tg64@d4k        |             509-514 |                  468-482 |       0.91 |
   | Qwen3-0.6B        | pp4@d4k         |           1095-1273 |                 715-1033 |       0.92 |
   | Qwen3-0.6B        | pp8k@d0         |         23055-23328 |              14815-14843 |       0.92 |
   | Qwen3-0.6B        | pp16k@d0        |         15135-15205 |                9680-9714 |       0.86 |
   | Qwen3-0.6B        | pp32k@d0        |           8565-8619 |                5653-5661 |       0.69 |
   | Qwen3-0.6B        | pp512@d16k      |           8421-8622 |                4397-4644 |       0.42 |
   | Qwen3-0.6B        | pp4k@d16k       |           7861-7957 |                4835-4872 |       1.77 |
   | Qwen3-0.6B        | pp2@d16k        |             290-393 |                  275-357 |       1.42 |
   | Qwen3-0.6B        | pp4@d16k        |             561-600 |                  525-669 |       1.30 |
   | Qwen3-0.6B        | pp8@d16k        |           1321-1476 |                  876-999 |       1.26 |
   | Qwen3-0.6B        | pp16@d16k       |           2024-2326 |                1057-1116 |       1.24 |
   | Qwen3-0.6B        | tg256@d16k      |             281-281 |                  275-276 |       1.13 |
   | Qwen3-0.6B        | pg2048,256@d16k |           1886-1893 |                1626-1634 |       0.95 |
   | Qwen3-0.6B        | pp512@d32k      |           4528-4607 |                2563-2661 |       0.62 |
   | Qwen3-0.6B        | pp4k@d32k       |           4243-4270 |                2801-2833 |       1.42 |
   | Qwen3-0.6B        | pp2@d32k        |             267-288 |                  189-207 |       2.24 |
   | Qwen3-0.6B        | pp4@d32k        |             316-330 |                  355-403 |       1.67 |
   | Qwen3-0.6B        | pp8@d32k        |             877-989 |                  634-720 |       1.17 |
   | Qwen3-0.6B        | pp16@d32k       |           1486-1556 |                  773-876 |       0.91 |
   | Qwen3-0.6B        | tg256@d32k      |             176-177 |                  173-174 |       0.74 |
   | Qwen3-0.6B        | pg2048,256@d32k |           1150-1153 |                1015-1017 |       0.58 |
   | Qwen3-1.7B        | pp512@d0        |         14622-15513 |              11306-11674 |       0.93 |
   | Qwen3-1.7B        | tg128@d0        |             429-431 |                  442-457 |       1.02 |
   | Qwen3-1.7B        | pp2@d0          |             495-563 |                  567-615 |       0.94 |
   | Qwen3-1.7B        | pp4@d0          |            979-1037 |                 927-1065 |       0.94 |
   | Qwen3-1.7B        | pp8@d0          |           1601-1727 |                1437-1761 |       0.94 |
   | Qwen3-1.7B        | pp16@d0         |           2393-2665 |                1334-1662 |       0.94 |
   | Qwen3-1.7B        | tg64@d4k        |             357-358 |                  334-342 |       0.94 |
   | Qwen3-1.7B        | pp4@d4k         |             918-953 |                  493-745 |       0.86 |
   | Qwen3-1.7B        | pp8k@d0         |         13272-13358 |                8945-8960 |       0.79 |
   | Qwen3-1.7B        | pp16k@d0        |         10147-10190 |                6775-6789 |       0.62 |
   | Qwen3-1.7B        | pp32k@d0        |           6680-6692 |                4516-4523 |       0.43 |
   | Qwen3-1.7B        | pp512@d16k      |           6440-6611 |                3550-3825 |       0.81 |
   | Qwen3-1.7B        | pp4k@d16k       |           6256-6299 |                3961-3994 |       0.71 |
   | Qwen3-1.7B        | pp2@d16k        |             358-381 |                  227-262 |       0.58 |
   | Qwen3-1.7B        | pp4@d16k        |             426-536 |                  416-456 |       0.64 |
   | Qwen3-1.7B        | pp8@d16k        |           1143-1204 |                  699-769 |       0.54 |
   | Qwen3-1.7B        | pp16@d16k       |           1821-1888 |                  758-815 |       0.42 |
   | Qwen3-1.7B        | tg256@d16k      |             224-225 |                  223-224 |       0.36 |
   | Qwen3-1.7B        | pg2048,256@d16k |           1518-1530 |                1333-1337 |       0.36 |
   | Qwen3-1.7B        | pp512@d32k      |           3807-3882 |                2296-2370 |       0.20 |
   | Qwen3-1.7B        | pp4k@d32k       |           3706-3741 |                2499-2516 |       0.32 |
   | Qwen3-1.7B        | pp2@d32k        |             218-257 |                  168-192 |       0.72 |
   | Qwen3-1.7B        | pp4@d32k        |             298-302 |                  314-357 |       0.75 |
   | Qwen3-1.7B        | pp8@d32k        |             828-882 |                  553-592 |       0.72 |
   | Qwen3-1.7B        | pp16@d32k       |           1222-1380 |                  608-659 |       0.54 |
   | Qwen3-1.7B        | tg256@d32k      |             153-154 |                  135-135 |       0.33 |
   | Qwen3-1.7B        | pg2048,256@d32k |           1007-1009 |                  822-825 |       0.27 |
   | Qwen3-8B          | pp512@d0        |           3797-3980 |                3045-3206 |       0.57 |
   | Qwen3-8B          | tg128@d0        |             146-146 |                  142-143 |       0.71 |
   | Qwen3-8B          | pp2@d0          |             241-247 |                  217-268 |       0.63 |
   | Qwen3-8B          | pp4@d0          |             440-461 |                  369-447 |       1.06 |
   | Qwen3-8B          | pp8@d0          |             720-783 |                  593-734 |       1.06 |
   | Qwen3-8B          | pp16@d0         |            979-1086 |                  604-688 |       1.29 |
   | Qwen3-8B          | tg64@d4k        |             132-132 |                  127-128 |       1.29 |
   | Qwen3-8B          | pp4@d4k         |             343-375 |                  237-271 |       3.25 |
   | Qwen3-8B          | pp8k@d0         |           3208-3222 |                2723-2724 |       3.07 |
   | Qwen3-8B          | pp16k@d0        |           2634-2640 |                2284-2287 |       1.56 |
   | Qwen3-8B          | pp32k@d0        |           1924-1928 |                1721-1726 |       0.81 |
   | Qwen3-8B          | pp512@d16k      |           1969-2004 |                1470-1519 |       0.73 |
   | Qwen3-8B          | pp4k@d16k       |           1817-1828 |                1588-1595 |       0.54 |
   | Qwen3-8B          | pp2@d16k        |             146-149 |                  123-137 |       0.39 |
   | Qwen3-8B          | pp4@d16k        |             204-210 |                  211-228 |       0.29 |
   | Qwen3-8B          | pp8@d16k        |             475-510 |                  316-365 |       0.30 |
   | Qwen3-8B          | pp16@d16k       |             614-639 |                  271-348 |       0.23 |
   | Qwen3-8B          | tg256@d16k      |             101-101 |                  101-102 |       1.11 |
   | Qwen3-8B          | pg2048,256@d16k |             623-624 |                  589-591 |       0.74 |
   | Qwen3-8B          | pp512@d32k      |           1275-1295 |                1031-1048 |       0.43 |
   | Qwen3-8B          | pp4k@d32k       |           1195-1197 |                1090-1095 |       0.38 |
   | Qwen3-8B          | pp2@d32k        |           95.5-97.2 |                  102-114 |       0.77 |
   | Qwen3-8B          | pp4@d32k        |             114-115 |                  183-195 |       0.30 |
   | Qwen3-8B          | pp8@d32k        |             356-407 |                  273-294 |       1.20 |
   | Qwen3-8B          | pp16@d32k       |             483-490 |                  264-282 |       0.69 |
   | Qwen3-8B          | tg256@d32k      |           66.0-66.3 |                78.9-79.2 |       0.30 |
   | Qwen3-8B          | pg2048,256@d32k |             365-366 |                  443-444 |       0.29 |
   | ERNIE-4.5-0.3B-PT | pp512@d0        |         16578-17556 |              29146-44955 |       0.12 |
   | ERNIE-4.5-0.3B-PT | tg128@d0        |             363-369 |                  672-719 |       0.19 |
   | ERNIE-4.5-0.3B-PT | pp2@d0          |             148-175 |                  936-950 |       0.17 |
   | ERNIE-4.5-0.3B-PT | pp4@d0          |             307-350 |                1540-1575 |       0.17 |
   | ERNIE-4.5-0.3B-PT | pp8@d0          |             595-690 |                2532-2651 |       0.17 |
   | ERNIE-4.5-0.3B-PT | pp16@d0         |           1079-1252 |                4398-4722 |       0.17 |
   | ERNIE-4.5-0.3B-PT | tg64@d4k        |             330-336 |                  600-644 |       0.17 |
   | ERNIE-4.5-0.3B-PT | pp4@d4k         |             365-385 |                 953-1267 |       0.16 |
   | ERNIE-4.5-0.3B-PT | pp8k@d0         |         16081-16703 |              25636-26694 |       0.16 |
   | ERNIE-4.5-0.3B-PT | pp16k@d0        |         13096-13510 |              17227-17362 |       0.21 |
   | ERNIE-4.5-0.3B-PT | pp32k@d0        |           9486-9631 |              10074-10093 |       0.23 |
   | ERNIE-4.5-0.3B-PT | pp512@d16k      |           8567-8671 |                7167-7602 |       0.27 |
   | ERNIE-4.5-0.3B-PT | pp4k@d16k       |           8970-9002 |                8151-8565 |       0.38 |
   | ERNIE-4.5-0.3B-PT | pp2@d16k        |             127-186 |                  405-595 |       0.39 |
   | ERNIE-4.5-0.3B-PT | pp4@d16k        |             219-272 |                 725-1007 |       0.36 |
   | ERNIE-4.5-0.3B-PT | pp8@d16k        |             427-482 |                1177-1548 |       0.31 |
   | ERNIE-4.5-0.3B-PT | pp16@d16k       |             737-854 |                1634-1823 |       0.28 |
   | ERNIE-4.5-0.3B-PT | tg256@d16k      |             253-254 |                  483-496 |       0.34 |
   | ERNIE-4.5-0.3B-PT | pg2048,256@d16k |           1870-1876 |                3076-3123 |       0.26 |
   | ERNIE-4.5-0.3B-PT | pp512@d32k      |           5787-5821 |                4108-4358 |       0.19 |
   | ERNIE-4.5-0.3B-PT | pp4k@d32k       |           5734-5758 |                4753-4855 |       0.95 |
   | ERNIE-4.5-0.3B-PT | pp2@d32k        |             123-144 |                  357-505 |       0.74 |
   | ERNIE-4.5-0.3B-PT | pp4@d32k        |             239-254 |                  598-815 |       1.68 |
   | ERNIE-4.5-0.3B-PT | pp8@d32k        |             384-441 |                 884-1109 |       1.37 |
   | ERNIE-4.5-0.3B-PT | pp16@d32k       |             548-558 |                1013-1304 |       1.07 |
   | ERNIE-4.5-0.3B-PT | tg256@d32k      |             244-246 |                  389-392 |       0.91 |
   | ERNIE-4.5-0.3B-PT | pg2048,256@d32k |           1652-1659 |                2140-2154 |       0.67 |

6. **2026-12-22, `--standard` sweep of the Bonsai models against the Bonsai
   fork, before the block unpacking of `Q1_0` and `PTQ1_0`.**
   - infr: release at `6101a09f`, ubatch 1024.
   - llama.cpp: the Bonsai fork (`PrismML-Eng/llama.cpp`) at `ba8becb`, release,
     Vulkan, shared libraries, ubatch 512.
   - Models: `prism-ml/Bonsai-1.7B-gguf` (`Q1_0`),
     `prism-ml/Ternary-Bonsai-1.7B-gguf` and `prism-ml/Ternary-Bonsai-8B-gguf`
     (`Q2_0_g64`), `prism-ml/Ternary-Bonsai-2-2B-gguf` (`PTQ1_0`, `Q2_0`,
     `PQ2_0`). The 1.7B models' trained context is 32,768 tokens, so their
     `d32k` cells cannot run. KV cache `f16` on both tools.
   - Driver: Mesa 26.3.2 RADV, `--dev Vulkan0`; kernel `7.3.9-arch1-1`.
   - Command:
     `infr compare --dev Vulkan0 --llama-bench <fork llama-bench> --standard <models>`.
   - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3` after each tool's warm-up.
   - Load: one `gatr perf` lock; 1-minute load at cell start 0.10 to 1.47.

   | Model                      | Shape           | infr reps (min-max) | llama.cpp reps (min-max) | 1-min load |
   | -------------------------- | --------------- | ------------------: | -----------------------: | ---------: |
   | Bonsai-1.7B                | pp512@d0        |           4762-5023 |              11734-12506 |       0.97 |
   | Bonsai-1.7B                | tg128@d0        |             252-256 |                  580-658 |       0.97 |
   | Bonsai-1.7B                | pp2@d0          |           75.4-86.0 |                  563-618 |       0.89 |
   | Bonsai-1.7B                | pp4@d0          |             154-173 |                 809-1000 |       0.90 |
   | Bonsai-1.7B                | pp8@d0          |             296-330 |                1077-1620 |       0.90 |
   | Bonsai-1.7B                | pp16@d0         |             513-587 |                1413-1807 |       0.90 |
   | Bonsai-1.7B                | tg64@d4k        |             224-225 |                  405-425 |       0.90 |
   | Bonsai-1.7B                | pp4@d4k         |             164-168 |                  409-473 |       0.76 |
   | Bonsai-1.7B                | pp8k@d0         |           5576-5602 |                9733-9750 |       0.76 |
   | Bonsai-1.7B                | pp16k@d0        |           4934-4944 |                6988-6997 |       0.62 |
   | Bonsai-1.7B                | pp32k@d0        |           3939-3958 |                4429-4438 |       0.41 |
   | Bonsai-1.7B                | pp512@d16k      |           3703-3751 |                3326-3631 |       0.43 |
   | Bonsai-1.7B                | pp4k@d16k       |           3781-3797 |                3887-3903 |       0.41 |
   | Bonsai-1.7B                | pp2@d16k        |           69.0-78.3 |                  166-195 |       0.42 |
   | Bonsai-1.7B                | pp4@d16k        |             140-143 |                  221-248 |       0.33 |
   | Bonsai-1.7B                | pp8@d16k        |             269-291 |                  272-308 |       0.42 |
   | Bonsai-1.7B                | pp16@d16k       |             470-514 |                  734-827 |       0.47 |
   | Bonsai-1.7B                | tg256@d16k      |             164-164 |                  255-261 |       0.66 |
   | Bonsai-1.7B                | pg2048,256@d16k |           1076-1079 |                1463-1470 |       0.52 |
   | Bonsai-1.7B                | pp512@d32k      |                   - |                        - |       0.39 |
   | Bonsai-1.7B                | pp4k@d32k       |                   - |                        - |       0.39 |
   | Bonsai-1.7B                | pp2@d32k        |                   - |                        - |       0.39 |
   | Bonsai-1.7B                | pp4@d32k        |                   - |                        - |       0.39 |
   | Bonsai-1.7B                | pp8@d32k        |                   - |                        - |       0.39 |
   | Bonsai-1.7B                | pp16@d32k       |                   - |                        - |       0.39 |
   | Bonsai-1.7B                | tg256@d32k      |                   - |                        - |       0.39 |
   | Bonsai-1.7B                | pg2048,256@d32k |                   - |                        - |       0.39 |
   | Ternary-Bonsai-1.7B        | pp512@d0        |           6176-6412 |              13634-13938 |       0.52 |
   | Ternary-Bonsai-1.7B        | tg128@d0        |             695-703 |                  562-621 |       0.52 |
   | Ternary-Bonsai-1.7B        | pp2@d0          |             543-627 |                  632-670 |       0.48 |
   | Ternary-Bonsai-1.7B        | pp4@d0          |           1050-1137 |                1035-1169 |       0.48 |
   | Ternary-Bonsai-1.7B        | pp8@d0          |           1725-1868 |                1591-1936 |       0.48 |
   | Ternary-Bonsai-1.7B        | pp16@d0         |           2507-2839 |                1390-1784 |       0.48 |
   | Ternary-Bonsai-1.7B        | tg64@d4k        |             525-527 |                  393-422 |       0.48 |
   | Ternary-Bonsai-1.7B        | pp4@d4k         |           1009-1115 |                  452-540 |       0.44 |
   | Ternary-Bonsai-1.7B        | pp8k@d0         |           6929-6960 |                9749-9780 |       0.40 |
   | Ternary-Bonsai-1.7B        | pp16k@d0        |           5965-5980 |                6980-6991 |       0.39 |
   | Ternary-Bonsai-1.7B        | pp32k@d0        |           4580-4592 |                4427-4434 |       0.28 |
   | Ternary-Bonsai-1.7B        | pp512@d16k      |           4282-4321 |                3483-3711 |       0.19 |
   | Ternary-Bonsai-1.7B        | pp4k@d16k       |           4364-4391 |                3883-3904 |       0.15 |
   | Ternary-Bonsai-1.7B        | pp2@d16k        |             310-381 |                  172-193 |       1.06 |
   | Ternary-Bonsai-1.7B        | pp4@d16k        |             442-520 |                  227-256 |       0.97 |
   | Ternary-Bonsai-1.7B        | pp8@d16k        |           1190-1317 |                  285-331 |       0.89 |
   | Ternary-Bonsai-1.7B        | pp16@d16k       |           1726-1889 |                  727-808 |       0.75 |
   | Ternary-Bonsai-1.7B        | tg256@d16k      |             275-276 |                  254-256 |       0.59 |
   | Ternary-Bonsai-1.7B        | pg2048,256@d16k |           1598-1600 |                1442-1451 |       0.39 |
   | Ternary-Bonsai-1.7B        | pp512@d32k      |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B        | pp4k@d32k       |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B        | pp2@d32k        |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B        | pp4@d32k        |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B        | pp8@d32k        |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B        | pp16@d32k       |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B        | tg256@d32k      |                   - |                        - |       0.36 |
   | Ternary-Bonsai-1.7B        | pg2048,256@d32k |                   - |                        - |       0.36 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp512@d0        |           3170-3358 |                8446-8656 |       0.36 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | tg128@d0        |             130-131 |                  432-464 |       0.41 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp2@d0          |           48.6-49.1 |                  456-525 |       0.35 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp4@d0          |           97.0-98.5 |                  737-939 |       0.40 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp8@d0          |             190-191 |                1118-1487 |       0.40 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp16@d0         |             348-360 |                  478-542 |       0.40 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | tg64@d4k        |             133-135 |                  418-434 |       0.37 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp4@d4k         |           95.0-96.8 |                  664-752 |       0.36 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp8k@d0         |           3357-3367 |                8676-8832 |       0.35 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp16k@d0        |           3257-3265 |                8035-8171 |       0.43 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp32k@d0        |           3067-3076 |                7055-7066 |       0.16 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp512@d16k      |           2933-2987 |                5317-6029 |       0.35 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp4k@d16k       |           3025-3037 |                6117-6490 |       0.25 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp2@d16k        |           47.0-47.6 |                  275-369 |       0.13 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp4@d16k        |           93.8-95.5 |                  444-570 |       0.24 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp8@d16k        |             180-183 |                  563-720 |       0.38 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp16@d16k       |             318-338 |                  314-321 |       0.21 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | tg256@d16k      |             122-127 |                  381-392 |       0.22 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pg2048,256@d16k |             832-841 |                2300-2354 |       0.16 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp512@d32k      |           2612-2655 |                4091-4400 |       0.29 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp4k@d32k       |           2649-2665 |                4926-5058 |       0.11 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp2@d32k        |           44.4-46.9 |                  249-332 |       0.30 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp4@d32k        |           92.3-93.9 |                  355-445 |       0.28 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp8@d32k        |             171-176 |                  491-583 |       0.42 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pp16@d32k       |             316-320 |                  259-324 |       0.34 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | tg256@d32k      |             122-124 |                  334-343 |       0.20 |
   | Ternary-Bonsai-2-2B-PTQ1_0 | pg2048,256@d32k |             810-817 |                1961-1977 |       0.33 |
   | Ternary-Bonsai-2-2B        | pp512@d0        |           5925-6195 |              12023-12098 |       0.38 |
   | Ternary-Bonsai-2-2B        | tg128@d0        |             399-401 |                  429-456 |       0.43 |
   | Ternary-Bonsai-2-2B        | pp2@d0          |             461-490 |                  476-532 |       0.40 |
   | Ternary-Bonsai-2-2B        | pp4@d0          |             837-873 |                  836-984 |       0.40 |
   | Ternary-Bonsai-2-2B        | pp8@d0          |           1374-1426 |                1316-1690 |       0.40 |
   | Ternary-Bonsai-2-2B        | pp16@d0         |           2120-2168 |                1175-1533 |       0.40 |
   | Ternary-Bonsai-2-2B        | tg64@d4k        |             367-374 |                  415-429 |       0.44 |
   | Ternary-Bonsai-2-2B        | pp4@d4k         |           1131-1373 |                  708-802 |       0.38 |
   | Ternary-Bonsai-2-2B        | pp8k@d0         |           7110-7138 |              12059-12114 |       0.51 |
   | Ternary-Bonsai-2-2B        | pp16k@d0        |           6647-6702 |              10833-10864 |       0.39 |
   | Ternary-Bonsai-2-2B        | pp32k@d0        |           5900-5918 |                9001-9012 |       0.41 |
   | Ternary-Bonsai-2-2B        | pp512@d16k      |           5194-5346 |                6346-7434 |       0.28 |
   | Ternary-Bonsai-2-2B        | pp4k@d16k       |           5761-5801 |                7933-8213 |       0.18 |
   | Ternary-Bonsai-2-2B        | pp2@d16k        |             513-598 |                  274-376 |       0.35 |
   | Ternary-Bonsai-2-2B        | pp4@d16k        |            656-1107 |                  474-622 |       0.50 |
   | Ternary-Bonsai-2-2B        | pp8@d16k        |           1458-1599 |                  664-904 |       0.58 |
   | Ternary-Bonsai-2-2B        | pp16@d16k       |           2101-2353 |                  827-954 |       0.38 |
   | Ternary-Bonsai-2-2B        | tg256@d16k      |             318-322 |                  373-383 |       0.68 |
   | Ternary-Bonsai-2-2B        | pg2048,256@d16k |           1991-2004 |                2432-2483 |       0.49 |
   | Ternary-Bonsai-2-2B        | pp512@d32k      |           4305-4410 |                4827-5325 |       0.53 |
   | Ternary-Bonsai-2-2B        | pp4k@d32k       |           4510-4548 |                5888-6081 |       0.35 |
   | Ternary-Bonsai-2-2B        | pp2@d32k        |             458-488 |                  252-337 |       0.12 |
   | Ternary-Bonsai-2-2B        | pp4@d32k        |             783-931 |                  400-522 |       0.16 |
   | Ternary-Bonsai-2-2B        | pp8@d32k        |           1186-1240 |                  541-646 |       0.16 |
   | Ternary-Bonsai-2-2B        | pp16@d32k       |           1295-1510 |                  724-863 |       0.36 |
   | Ternary-Bonsai-2-2B        | tg256@d32k      |             311-316 |                  332-339 |       0.30 |
   | Ternary-Bonsai-2-2B        | pg2048,256@d32k |           1812-1836 |                2072-2094 |       0.45 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp512@d0        |           5950-6210 |              12044-12248 |       0.14 |
   | Ternary-Bonsai-2-2B-PQ2_0  | tg128@d0        |             400-402 |                  436-464 |       0.21 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp2@d0          |             463-521 |                  475-542 |       0.35 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp4@d0          |             841-876 |                 832-1014 |       0.35 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp8@d0          |           1379-1454 |                1332-1688 |       0.35 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp16@d0         |           2114-2247 |                1187-1536 |       0.40 |
   | Ternary-Bonsai-2-2B-PQ2_0  | tg64@d4k        |             369-381 |                  428-437 |       0.40 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp4@d4k         |           1207-1369 |                  720-850 |       0.34 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp8k@d0         |           7100-7130 |              12062-12079 |       0.31 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp16k@d0        |           6673-6691 |              10843-10868 |       0.24 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp32k@d0        |           5892-5915 |                9006-9018 |       0.25 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp512@d16k      |           5213-5350 |                6194-7178 |       0.59 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp4k@d16k       |           5761-5777 |                7792-8245 |       0.43 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp2@d16k        |             522-596 |                  275-378 |       0.85 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp4@d16k        |            875-1107 |                  497-623 |       0.77 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp8@d16k        |           1465-1690 |                  664-833 |       1.13 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp16@d16k       |           2154-2299 |                 842-1140 |       0.75 |
   | Ternary-Bonsai-2-2B-PQ2_0  | tg256@d16k      |             318-321 |                  379-389 |       0.49 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pg2048,256@d16k |           1992-2008 |                2449-2507 |       0.49 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp512@d32k      |           4258-4330 |                4841-5304 |       0.31 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp4k@d32k       |           4511-4542 |                5907-6065 |       0.72 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp2@d32k        |             460-493 |                  251-339 |       0.58 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp4@d32k        |             767-892 |                  398-519 |       0.49 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp8@d32k        |           1220-1254 |                  543-658 |       0.38 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pp16@d32k       |           1265-1515 |                  710-858 |       0.65 |
   | Ternary-Bonsai-2-2B-PQ2_0  | tg256@d32k      |             311-316 |                  335-343 |       0.45 |
   | Ternary-Bonsai-2-2B-PQ2_0  | pg2048,256@d32k |           1818-1831 |                2080-2104 |       0.25 |
   | Ternary-Bonsai-8B          | pp512@d0        |           1607-1660 |                3260-3415 |       0.15 |
   | Ternary-Bonsai-8B          | tg128@d0        |             273-275 |                  245-249 |       0.14 |
   | Ternary-Bonsai-8B          | pp2@d0          |             320-342 |                  284-373 |       0.20 |
   | Ternary-Bonsai-8B          | pp4@d0          |             565-610 |                  442-611 |       0.20 |
   | Ternary-Bonsai-8B          | pp8@d0          |             878-980 |                  712-883 |       0.42 |
   | Ternary-Bonsai-8B          | pp16@d0         |           1179-1364 |                  680-803 |       0.42 |
   | Ternary-Bonsai-8B          | tg64@d4k        |             230-231 |                  193-201 |       0.71 |
   | Ternary-Bonsai-8B          | pp4@d4k         |             411-480 |                  254-303 |       0.68 |
   | Ternary-Bonsai-8B          | pp8k@d0         |           1521-1526 |                2744-2748 |       0.66 |
   | Ternary-Bonsai-8B          | pp16k@d0        |           1386-1389 |                2192-2198 |       0.32 |
   | Ternary-Bonsai-8B          | pp32k@d0        |           1163-1165 |                1563-1564 |       0.14 |
   | Ternary-Bonsai-8B          | pp512@d16k      |           1177-1182 |                1338-1390 |       0.22 |
   | Ternary-Bonsai-8B          | pp4k@d16k       |           1118-1126 |                1431-1434 |       0.10 |
   | Ternary-Bonsai-8B          | pp2@d16k        |             149-188 |                  121-136 |       0.21 |
   | Ternary-Bonsai-8B          | pp4@d16k        |             229-245 |                  156-184 |       0.35 |
   | Ternary-Bonsai-8B          | pp8@d16k        |             606-632 |                  204-236 |       0.65 |
   | Ternary-Bonsai-8B          | pp16@d16k       |             732-788 |                  308-373 |       0.43 |
   | Ternary-Bonsai-8B          | tg256@d16k      |             149-150 |                  143-144 |       0.40 |
   | Ternary-Bonsai-8B          | pg2048,256@d16k |             643-648 |                  699-701 |       0.53 |
   | Ternary-Bonsai-8B          | pp512@d32k      |             884-895 |                  895-913 |       0.23 |
   | Ternary-Bonsai-8B          | pp4k@d32k       |             849-855 |                  940-942 |       0.18 |
   | Ternary-Bonsai-8B          | pp2@d32k        |             109-112 |                83.9-98.2 |       0.35 |
   | Ternary-Bonsai-8B          | pp4@d32k        |             121-127 |                  113-129 |       0.25 |
   | Ternary-Bonsai-8B          | pp8@d32k        |             463-483 |                  139-164 |       0.63 |
   | Ternary-Bonsai-8B          | pp16@d32k       |             545-560 |                  261-309 |       1.47 |
   | Ternary-Bonsai-8B          | tg256@d32k      |           82.9-83.0 |                  103-104 |       0.87 |
   | Ternary-Bonsai-8B          | pg2048,256@d32k |             368-369 |                  487-488 |       0.23 |

How far single short-turn cells reproduce, from the `.cells.txt` re-runs:
[`../benchmarking.md`](../benchmarking.md), "Short-turn cells re-run one at a
time (2026-12-12)". The analysis behind the depth rows:
[`../vulkan-long-context.md`](../vulkan-long-context.md).

## Dated A/Bs

### 2026-12-20: `attn_mrows.min_rows` A/B (Qwen3)

- Tree: release build of `c9230ca6`.
- Device and driver: `Vulkan0`, Mesa RADV 26.3.2 (`vulkaninfo --summary`),
  kernel `7.3.9-arch1-1`.
- Models: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`, `unsloth/Qwen3-1.7B-GGUF:Q4_K_M` and
  `unsloth/Qwen3-8B-GGUF:Q4_K_M`.
- Command:
  `infr bench <model> --dev Vulkan0 -p P -d D -r 5 --ctx 33280 --json --set kernels.vulkan.tune.attn_mrows.min_rows=N`;
  `min_kv` stays at its default `8192`.
- Arm order: `12 4 3 2 2 3 4 12` per cell (each arm twice, mirrored); the cells
  below list each arm's two readings, first order then mirrored order.
- Paths: the tier is admitted at `kv_len >= min_kv` and `rows >= min_rows`
  (`batched_attn_ok` in `crates/infr-vulkan/src/adapter/choose.rs`, read from
  the code), so at d0 no arm reaches the tier, at pp2 only `2` changes path (`4`
  and `3` run what `12` runs), and at pp4 arms `4`, `3` and `2` all take the
  same batched path.
- Reps: `-r 5` each; a reading is the mean of its 5 reps. Ubatch 1024.
- Load: under `gatr perf`, 1-minute load 0.93 at start to 0.60 at end.

| Model (Q4_K_M) | Shape      | `12` (default) runs (mean) t/s | `4` runs (mean) t/s      | `3` runs (mean) t/s      | `2` runs (mean) t/s      | `4/12` | `3/12` | `2/12` |
| -------------- | ---------- | ------------------------------ | ------------------------ | ------------------------ | ------------------------ | ------ | ------ | ------ |
| Qwen3-0.6B     | pp2@d0     | 679.0 / 720.8 (699.9)          | 714.6 / 722.4 (718.5)    | 716.4 / 702.6 (709.5)    | 719.0 / 718.0 (718.5)    | 1.027  | 1.014  | 1.027  |
| Qwen3-0.6B     | pp4@d0     | 1252.1 / 1349.8 (1300.9)       | 1357.1 / 1251.2 (1304.1) | 1322.5 / 1344.9 (1333.7) | 1315.7 / 1335.5 (1325.6) | 1.002  | 1.025  | 1.019  |
| Qwen3-0.6B     | pp2@d16384 | 359.4 / 375.9 (367.6)          | 341.3 / 373.5 (357.4)    | 361.4 / 313.0 (337.2)    | 228.2 / 251.2 (239.7)    | 0.972  | 0.917  | 0.652  |
| Qwen3-0.6B     | pp4@d16384 | 568.1 / 531.9 (550.0)          | 537.6 / 494.9 (516.3)    | 495.2 / 499.0 (497.1)    | 535.4 / 470.0 (502.7)    | 0.939  | 0.904  | 0.914  |
| Qwen3-0.6B     | pp2@d32768 | 261.2 / 257.5 (259.4)          | 247.7 / 279.9 (263.8)    | 228.3 / 263.7 (246.0)    | 133.7 / 133.2 (133.4)    | 1.017  | 0.949  | 0.514  |
| Qwen3-0.6B     | pp4@d32768 | 311.0 / 296.5 (303.7)          | 264.1 / 264.0 (264.0)    | 262.1 / 260.1 (261.1)    | 258.6 / 262.1 (260.3)    | 0.869  | 0.860  | 0.857  |
| Qwen3-1.7B     | pp2@d0     | 530.6 / 550.1 (540.4)          | 578.5 / 579.4 (578.9)    | 583.6 / 581.6 (582.6)    | 571.6 / 562.5 (567.1)    | 1.071  | 1.078  | 1.049  |
| Qwen3-1.7B     | pp4@d0     | 1047.1 / 1044.5 (1045.8)       | 1039.0 / 988.3 (1013.7)  | 1031.0 / 1069.9 (1050.5) | 1052.0 / 1057.2 (1054.6) | 0.969  | 1.004  | 1.008  |
| Qwen3-1.7B     | pp2@d16384 | 312.0 / 339.6 (325.8)          | 335.1 / 335.4 (335.2)    | 342.3 / 313.7 (328.0)    | 232.6 / 236.1 (234.4)    | 1.029  | 1.007  | 0.719  |
| Qwen3-1.7B     | pp4@d16384 | 469.9 / 526.9 (498.4)          | 486.9 / 453.9 (470.4)    | 404.2 / 401.7 (402.9)    | 456.8 / 424.6 (440.7)    | 0.944  | 0.808  | 0.884  |
| Qwen3-1.7B     | pp2@d32768 | 225.8 / 247.5 (236.7)          | 209.8 / 221.5 (215.7)    | 246.1 / 244.2 (245.2)    | 129.6 / 127.6 (128.6)    | 0.911  | 1.036  | 0.543  |
| Qwen3-1.7B     | pp4@d32768 | 294.4 / 288.0 (291.2)          | 243.4 / 249.8 (246.6)    | 251.1 / 251.4 (251.3)    | 252.3 / 249.6 (251.0)    | 0.847  | 0.863  | 0.862  |
| Qwen3-8B       | pp2@d0     | 243.9 / 244.0 (243.9)          | 247.9 / 244.9 (246.4)    | 246.3 / 245.2 (245.8)    | 245.4 / 244.8 (245.1)    | 1.010  | 1.007  | 1.005  |
| Qwen3-8B       | pp4@d0     | 458.6 / 445.4 (452.0)          | 459.4 / 458.5 (459.0)    | 457.1 / 441.8 (449.5)    | 458.1 / 448.2 (453.1)    | 1.015  | 0.994  | 1.002  |
| Qwen3-8B       | pp2@d16384 | 142.5 / 142.8 (142.6)          | 142.4 / 144.6 (143.5)    | 134.2 / 144.9 (139.6)    | 113.4 / 110.8 (112.1)    | 1.006  | 0.979  | 0.786  |
| Qwen3-8B       | pp4@d16384 | 204.1 / 208.8 (206.5)          | 208.5 / 209.4 (208.9)    | 208.3 / 207.9 (208.1)    | 212.8 / 211.5 (212.2)    | 1.012  | 1.008  | 1.028  |
| Qwen3-8B       | pp2@d32768 | 94.6 / 94.6 (94.6)             | 94.3 / 94.5 (94.4)       | 95.2 / 94.5 (94.8)       | 57.8 / 58.0 (57.9)       | 0.998  | 1.002  | 0.612  |
| Qwen3-8B       | pp4@d32768 | 114.0 / 114.2 (114.1)          | 109.4 / 108.6 (109.0)    | 109.8 / 109.9 (109.9)    | 109.7 / 109.4 (109.6)    | 0.956  | 0.963  | 0.961  |

Verdict: at pp2 only `2` takes the batched path and costs 21% to 49% at d16384
and d32768; at pp4 the batched path (arms `4`, `3` and `2` pooled) costs 14% at
d32768 on 0.6B and 1.7B (0.862 and 0.857) and 4% on 8B (0.960), costs 8% and 12%
at d16384 on 0.6B and 1.7B (0.919 and 0.879) and gains 2% on 8B (1.016), so the
default stays `12` on this card
([`../../kernel-tuning.md`](../../kernel-tuning.md)).

### 2026-12-20: `attn_decode.enabled` A/B (gemma-3-12b)

- Tree: release build of `b506b08d`.
- Device and driver: `Vulkan0`, Mesa RADV 26.3.2, kernel `7.3.9-arch1-1`.
- Model: `unsloth/gemma-3-12b-it-GGUF:Q4_K_M`.
- Command:
  `infr bench <model> --dev Vulkan0 -p 0 -n 128 -d D -r 3 --ctx 33280 --json`;
  the `OFF` arm adds `--set kernels.vulkan.tune.attn_decode.enabled=false`
  (`infr tune show` confirmed it), the `ON` arm is the default.
- Arm order: ABBA per cell (`ON OFF OFF ON ON OFF OFF ON`, 4 runs per arm per
  cell).
- Reps: `-r 3` each; a run is the mean of its 3 reps.
- Load: under `gatr perf`, 1-minute load 3.26 at start (left over from the
  release build just before) to 0.38 at end.

| Cell                     | `OFF` runs (mean) t/s                 | `ON` runs (mean) t/s                  | `ON/OFF` |
| ------------------------ | ------------------------------------- | ------------------------------------- | -------: |
| gemma-3-12b tg128@d16384 | 81.63 / 81.57 / 81.56 / 81.37 (81.53) | 82.45 / 82.26 / 82.26 / 82.08 (82.26) |    1.009 |
| gemma-3-12b tg128@d32768 | 72.92 / 72.98 / 72.85 / 72.86 (72.90) | 72.95 / 72.64 / 72.94 / 73.06 (72.90) |    1.000 |

Verdict: `attn_decode` (`ON`) is `+0.9%` at d16384 and level at d32768
(`1.000x`), so the 2026-08-02 loss of 1.5% at d32768 is gone; the default stays
on ([`../vulkan-long-context.md`](../vulkan-long-context.md)).

### 2026-12-17: `attn_flash.gqa_fold` A/B

- Tree: release build of `d05d32ad` (with `radv-rdna3-flash-sg-rows` active).
- Device and driver: `Vulkan0`, Mesa RADV 26.3.1, kernel `7.3.8-arch1-1`.
- Models: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`, `unsloth/Qwen3-1.7B-GGUF:Q4_K_M`,
  and `unsloth/Qwen3-8B-GGUF:Q6_K`.
- Command:
  `INFR_TUNE=attn_flash.gqa_fold=false|true infr bench <model> --dev Vulkan0 -p P -n 0 -d D -r 3 --json`.
- Arm order: ABBA (`false true true false`, 2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.35 at start to 0.20 at end.

| Cell                       | `false` runs (mean) t/s        | `true` runs (mean) t/s         | `true/false` |
| -------------------------- | ------------------------------ | ------------------------------ | -----------: |
| Qwen3-0.6B pp512@d0        | 33231.61 / 34052.81 (33642.21) | 33325.97 / 33328.61 (33327.29) |        0.991 |
| Qwen3-0.6B pp512@d16384    | 8906.48 / 8768.96 (8837.72)    | 8784.71 / 8982.28 (8883.50)    |        1.005 |
| Qwen3-0.6B pp8@d16384      | 762.50 / 759.54 (761.02)       | 1378.30 / 1168.35 (1273.33)    |        1.673 |
| Qwen3-0.6B pp16@d16384     | 1358.60 / 1378.48 (1368.54)    | 2232.04 / 1931.12 (2081.58)    |        1.521 |
| Qwen3-0.6B pp8@d32768      | 436.25 / 425.61 (430.93)       | 963.11 / 930.45 (946.78)       |        2.197 |
| Qwen3-0.6B pp16@d32768     | 793.87 / 787.44 (790.66)       | 1313.19 / 1515.09 (1414.14)    |        1.789 |
| Qwen3-1.7B pp512@d0        | 15522.81 / 15596.24 (15559.53) | 15445.59 / 15521.56 (15483.58) |        0.995 |
| Qwen3-1.7B pp512@d16384    | 6732.91 / 6740.92 (6736.92)    | 6744.78 / 6761.60 (6753.19)    |        1.002 |
| Qwen3-1.7B pp8@d16384      | 674.94 / 679.41 (677.18)       | 1039.26 / 988.41 (1013.84)     |        1.497 |
| Qwen3-1.7B pp16@d16384     | 1119.74 / 1217.83 (1168.79)    | 1747.62 / 1648.71 (1698.17)    |        1.453 |
| Qwen3-1.7B pp8@d32768      | 404.98 / 400.69 (402.84)       | 821.68 / 880.10 (850.89)       |        2.112 |
| Qwen3-1.7B pp16@d32768     | 747.12 / 732.80 (739.96)       | 1358.13 / 1342.39 (1350.26)    |        1.825 |
| Qwen3-8B Q6_K pp512@d0     | 3277.35 / 3363.52 (3320.44)    | 3330.29 / 3286.91 (3308.60)    |        0.996 |
| Qwen3-8B Q6_K pp512@d16384 | 1812.44 / 1799.11 (1805.78)    | 1832.58 / 1817.66 (1825.12)    |        1.011 |
| Qwen3-8B Q6_K pp8@d16384   | 299.74 / 296.35 (298.05)       | 471.23 / 473.93 (472.58)       |        1.586 |
| Qwen3-8B Q6_K pp16@d16384  | 519.51 / 516.73 (518.12)       | 626.34 / 622.02 (624.18)       |        1.205 |
| Qwen3-8B Q6_K pp8@d32768   | 158.12 / 159.46 (158.79)       | 379.27 / 380.40 (379.84)       |        2.392 |
| Qwen3-8B Q6_K pp16@d32768  | 329.62 / 331.01 (330.32)       | 490.32 / 489.55 (489.94)       |        1.483 |

Verdict: `true` wins all 12 deep short-turn cells by +20.5% to +139.2% while
keeping `pp512` flat (`0.991x`–`1.011x`), and passes `gpu_deep_tolerance_*` and
`gpu_seam_tolerance_gemma3`; backs `radv-rdna3-flash-gqa-fold`
([`../vulkan-long-context.md`](../vulkan-long-context.md)).

### 2026-12-17: `attn_split.rows_x` A/B

- Tree: `main` (`0c578d35`) + Plan 27 S6 (`attn_split.rows_x`), release build.
- Device and driver: `Vulkan0`, Mesa RADV 26.3.1.
- Models: `unsloth/Qwen3-8B-GGUF:Q6_K`, `unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M`
  (`experts_paged=0/48`), and `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`.
- Command:
  `INFR_TUNE=attn_split.rows_x=false|true infr bench <model> --dev Vulkan0 -p P -n 0 -d D -r 3 --json`.
- Arm order: ABBA (`false true true false`, 2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.88 at start to 0.51 at end.
- Dispatch, profile-checked (`INFR_PROF_OPS=1`): `attn_partial_bda_rx` on
  `Qwen3-8B pp4@d32768` (76.1% of device time); bit-identical on
  `attn_partial_rows_x_matches_bitwise`.

| Cell                     | `false` runs (mean) t/s  | `true` runs (mean) t/s   | `true/false` |
| ------------------------ | ------------------------ | ------------------------ | -----------: |
| Qwen3-8B pp2@d32768      | 93.37 / 92.19 (92.78)    | 93.96 / 94.90 (94.43)    |        1.018 |
| Qwen3-8B pp4@d32768      | 113.01 / 111.81 (112.41) | 119.98 / 119.64 (119.81) |        1.066 |
| Qwen3-30B-A3B pp4@d32768 | 101.63 / 101.14 (101.39) | 95.65 / 95.54 (95.60)    |        0.943 |
| Qwen3-30B-A3B pp8@d32768 | 138.28 / 137.01 (137.65) | 138.03 / 137.14 (137.59) |        1.000 |
| Qwen3-0.6B pp4@d16384    | 553.80 / 556.68 (555.24) | 535.31 / 538.86 (537.09) |        0.967 |

Verdict: mixed (`+1.8%` to `+6.6%` on 8B, `-5.7%` on 30B-A3B `pp4`, `-3.3%` on
0.6B); keeps `attn_split.rows_x = false` on RX 7900 XTX.

### 2026-12-17: `gemm.float_coopmat` A/B (LFM3-1.7B-F16)

- Tree: release build of `3afff3b0`.
- Device and driver: `Vulkan0`, Mesa RADV 26.3.1.
- Model: `LFM3-1.7B-F16.gguf`.
- Command:
  `INFR_TUNE=gemm.float_coopmat=true|false infr bench LFM3-1.7B-F16.gguf --dev Vulkan0 -p 512 -n 0 [-d 16384 --ctx 17408] -r 3 --json`.
- Arm order: ABBA (`true false false true`, 2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`.

| Cell                       | `true` runs (mean) t/s      | `false` runs (mean) t/s     | `false/true` |
| -------------------------- | --------------------------- | --------------------------- | -----------: |
| LFM3-1.7B-F16 pp512@d0     | 5328.45 / 5315.79 (5322.12) | 4208.24 / 4203.48 (4205.86) |        0.790 |
| LFM3-1.7B-F16 pp512@d16384 | 4789.57 / 4760.68 (4775.13) | 3811.76 / 3803.05 (3807.41) |        0.797 |

Verdict: `false` costs 20.3–21.0% F16 prefill (K-quant unaffected) and clears
all 9 `lfm3-f16` shadow cells on `gpu_seam_tolerance_lfm3` (321x lower first-pos
KL); backs `radv-rdna3-float-coopmat-off`
([`../../kernel-tuning.md`](../../kernel-tuning.md),
[`lfm3-f16-coopmat-prefill`](../../backlog/lfm3-f16-coopmat-prefill.md)).

### 2026-12-17: `mmv_mrow.min_elems` and `mmv_mrow.min_m` A/B

- Tree: release build of `4318159e`.
- Device and driver: `Vulkan0`, Mesa 26.3.1 RADV.
- Models: `Qwen3-0.6B`, `Qwen3-1.7B`, and `Qwen3-8B` (`Q4_K_M`).
- Command: `INFR_TUNE=mmv_mrow.min_elems=8388608,mmv_mrow.min_m=3` against
  `INFR_TUNE=mmv_mrow.min_elems=0,mmv_mrow.min_m=2` with
  `infr bench <model> --dev Vulkan0 -p P -n 0 [-d D] -r 3 --json`.
- Arm order: ABBA (2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.64 at start.

| Cell                 | `8M / 3` runs (mean) t/s    | `0 / 2` runs (mean) t/s     | `new/old` |
| -------------------- | --------------------------- | --------------------------- | --------: |
| Qwen3-0.6B pp2@d0    | 697.64 / 765.65 (731.64)    | 701.95 / 724.14 (713.05)    |     0.975 |
| Qwen3-1.7B pp2@d0    | 543.95 / 523.47 (533.71)    | 574.29 / 577.13 (575.71)    |     1.079 |
| Qwen3-0.6B pp4@d0    | 1289.77 / 1311.12 (1300.44) | 1354.02 / 1387.29 (1370.65) |     1.054 |
| Qwen3-1.7B pp4@d0    | 979.99 / 1014.37 (997.18)   | 1060.30 / 1112.97 (1086.63) |     1.090 |
| Qwen3-0.6B pp8@d0    | 1959.84 / 2020.19 (1990.01) | 2348.52 / 2361.82 (2355.17) |     1.183 |
| Qwen3-1.7B pp8@d0    | 1516.27 / 1536.80 (1526.53) | 1783.80 / 1637.62 (1710.71) |     1.121 |
| Qwen3-0.6B pp4@d4096 | 1135.92 / 1119.37 (1127.64) | 1098.06 / 1125.63 (1111.85) |     0.986 |
| Qwen3-0.6B pp8@d4096 | 1554.78 / 1573.74 (1564.26) | 1688.00 / 1704.07 (1696.03) |     1.084 |
| Qwen3-8B pp2@d0      | 213.43 / 219.72 (216.57)    | 242.97 / 240.58 (241.78)    |     1.116 |
| Qwen3-8B pp4@d0      | 445.59 / 442.78 (444.18)    | 458.90 / 460.86 (459.88)    |     1.035 |
| Qwen3-8B pp8@d0      | 742.12 / 722.24 (732.18)    | 785.09 / 778.67 (781.88)    |     1.068 |

Verdict: `0 / 2` wins 9/11 cells (+3.5% to +18.3%, two small-0.6B cells within
spread); backs promoting `mmv_mrow.min_elems = 0` and `mmv_mrow.min_m = 2` to
cross-tier defaults.

### 2026-12-17: `mmv_mw.min_elems` A/B

- Tree: release build of `4318159e`.
- Device and driver: `Vulkan0`, Mesa 26.3.1 RADV.
- Models: `Qwen3-0.6B`, `Qwen3-1.7B`, and `gemma-3-1b-it` (`Q4_K_M`).
- Command:
  `INFR_TUNE=mmv_mw.min_elems=2097152|0 infr bench <model> --dev Vulkan0 -p 0 -n 128 -r 3 --json`.
- Arm order: ABBA (2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.64 at start.

| Cell                | `min_elems=2097152` runs (mean) t/s | `min_elems=0` runs (mean) t/s | `0/2M` |
| ------------------- | ----------------------------------- | ----------------------------- | -----: |
| Qwen3-0.6B tg128    | 662.49 / 659.78 (661.13)            | 671.88 / 666.99 (669.43)      |  1.013 |
| Qwen3-1.7B tg128    | 435.23 / 434.38 (434.81)            | 435.95 / 435.34 (435.64)      |  1.002 |
| gemma-3-1b-it tg128 | 426.86 / 427.15 (427.00)            | 422.36 / 423.45 (422.90)      |  0.990 |

Verdict: `+1.3%` on `Qwen3-0.6B`, flat on `Qwen3-1.7B`, `-1.0%` on
`gemma-3-1b-it`; backs promoting `mmv_mw.min_elems = 0` to the cross-tier
default.

### 2026-12-17: attn_flash.sg_rows A/B

- Tree: release build of `bf49abc7`.
- Device and driver: `Vulkan0`, Mesa 26.3.1 RADV.
- Models: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` and `unsloth/Qwen3-8B-GGUF:Q4_K_M`.
- Command:
  `INFR_TUNE=attn_flash.sg_rows=false|true infr bench <model> --dev Vulkan0 --ctx 34000 -p P -n 0 -d D -r R --json`
  (against `attn_flash.row_own=true`).
- Arm order: ABBA (`false true true false`, 2 rounds per arm per cell).
- Reps: `-r 3` (`-r 2` for `pp32000`).
- Load: under `gatr perf`, 1-minute load 2.19 at start, 0.36 at end.

| Cell                    | `sg_rows=false` runs (mean) t/s | `sg_rows=true` runs (mean) t/s | `true/false` |
| ----------------------- | ------------------------------- | ------------------------------ | -----------: |
| Qwen3-0.6B pp2048@d0    | 31984.26 / 31965.01 (31974.63)  | 36369.61 / 36460.66 (36415.14) |        1.139 |
| Qwen3-0.6B pp512@d16384 | 6206.75 / 6180.10 (6193.43)     | 8954.82 / 8942.97 (8948.90)    |        1.445 |
| Qwen3-0.6B pp512@d32768 | 3427.88 / 3410.90 (3419.39)     | 4582.90 / 4576.11 (4579.50)    |        1.339 |
| Qwen3-0.6B pp8@d16384   | 715.10 / 713.90 (714.50)        | 686.13 / 693.78 (689.95)       |        0.966 |
| Qwen3-0.6B pp16@d16384  | 1248.67 / 1230.79 (1239.73)     | 1239.30 / 1229.42 (1234.36)    |        0.996 |
| Qwen3-0.6B pp16@d32768  | 732.08 / 728.58 (730.33)        | 732.06 / 739.48 (735.77)       |        1.007 |
| Qwen3-0.6B pp32000@d0   | 6585.52 / 6586.65 (6586.09)     | 8758.58 / 8768.85 (8763.72)    |        1.331 |
| Qwen3-8B pp2048@d0      | 3701.82 / 3692.62 (3697.22)     | 3790.12 / 3796.02 (3793.07)    |        1.026 |
| Qwen3-8B pp512@d16384   | 1663.12 / 1662.23 (1662.67)     | 2021.19 / 2023.33 (2022.26)    |        1.216 |
| Qwen3-8B pp512@d32768   | 1076.94 / 1078.43 (1077.68)     | 1284.35 / 1283.95 (1284.15)    |        1.192 |
| Qwen3-8B pp16@d16384    | 433.08 / 440.63 (436.86)        | 500.68 / 504.95 (502.81)       |        1.151 |
| Qwen3-8B pp16@d32768    | 278.95 / 279.66 (279.31)        | 328.40 / 326.59 (327.50)       |        1.173 |
| Qwen3-8B pp32000@d0     | 1731.31 / 1729.86 (1730.59)     | 1954.41 / 1952.63 (1953.52)    |        1.129 |

Verdict: `true` is bit-identical (`attn_flash_sg_matches_warp_bitwise`, 9 shapes
pass) and wins prompt-heavy and deep prefill by +12.9% to +44.5% (-3.4% on 0.6B
pp8@d16384); backs the row `radv-rdna3-flash-sg-rows`
([`../vulkan-long-context.md`](../vulkan-long-context.md)).

### 2026-12-17: nonfa f32 scores A/B (Qwen3.5-0.8B)

- Trees: `main` (`e3157fa9`, f16 scores), `fix` (`e3157fa9` + rebased
  `7744b422`, landed as `bf49abc7`, f32 scores with f16 P in place), `full_f32`
  (f32 scores and f32 P in place). Release builds.
- Device and driver: `Vulkan0`, Mesa 26.3.1 RADV.
- Models: `unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M` (non-flash coopmat tier) and
  `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` (flash tier sanity check).
- Command: `infr bench <model> --dev Vulkan0 --ctx 34000 -r 3 -p P -n 0 -d D`.
- Arm order: `M F U U F M` (2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.70 at start, 0.25 at end.

| Cell                      | `main` runs (mean) t/s         | `fix` runs (mean) t/s          | `fix/main` | `full_f32` runs (mean) t/s     | `full_f32/main` |
| ------------------------- | ------------------------------ | ------------------------------ | ---------: | ------------------------------ | --------------: |
| Qwen3.5-0.8B pp512@d0     | 27699.07 / 28605.62 (28152.35) | 26264.47 / 28542.05 (27403.26) |      0.973 | 27706.74 / 28312.27 (28009.51) |           0.995 |
| Qwen3.5-0.8B pp512@d16384 | 15453.70 / 15464.76 (15459.23) | 14201.32 / 14342.93 (14272.13) |      0.923 | 13515.63 / 13393.71 (13454.67) |           0.870 |
| Qwen3.5-0.8B pp512@d32768 | 10376.60 / 10171.71 (10274.16) | 9031.79 / 9116.25 (9074.02)    |      0.883 | 8508.00 / 8570.61 (8539.31)    |           0.831 |
| Qwen3.5-0.8B pp64@d16384  | 7884.71 / 7851.33 (7868.02)    | 7476.10 / 7504.06 (7490.08)    |      0.952 | 7261.84 / 7622.01 (7441.93)    |           0.946 |
| Qwen3-0.6B pp512@d16384   | 6143.66 / 6138.22 (6140.94)    | 6127.33 / 6141.35 (6134.34)    |      0.999 | 6129.70 / 6117.32 (6123.51)    |           0.997 |

Verdict: `fix` passes `gpu_deep_tolerance_qwen35` on this card (`5.123e-4`
against `1.3e-3`, down from `1.3912e-3` on `main`; an earlier `full_f32` build
passed at `7.25e-4`), beats `full_f32` at depth, and lands as the default
non-flash path at a 5–12% deep-prefill cost.

### 2026-12-10: `exl3_mmv.fuse_had`, `false` against `true`

- Tree: not recorded (the switch was added by `b6092a70`).
- Device and driver: `Vulkan0`, Mesa 26.3.1 RADV.
- Model: `Qwen3-0.6B-exl3` (3.0 bpw).
- Command (the row `radv-rdna3-exl3-fuse-had`'s `command` in `table.toml`):
  `infr bench <Qwen3-0.6B-exl3 3.0bpw> --dev Vulkan0 -p 0 -n 128 [-d 4096|-d 16384] -r 3 --ctx 20480 --json --set kernels.vulkan.tune.exl3_mmv.fuse_had=false|true`
  (plus a `-p 512 -n 0` sanity check).
- Arm order: two ABBA blocks (`false, true, true, false` twice), so 4 runs per
  arm per cell.
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.51 at the start and 0.44 at the end.

Means, with [min to max], `t/s`; the ratio is `true / false`:

| Cell              | `fuse_had=false`          | `fuse_had=true`           | `true/false` |
| ----------------- | ------------------------- | ------------------------- | ------------ |
| EXL3 tg128        | 124.14 [123.99-124.23]    | 131.71 [131.69-131.75]    | 1.061        |
| EXL3 tg128@d4096  | 117.14 [116.97-117.25]    | 123.83 [123.74-123.96]    | 1.057        |
| EXL3 tg128@d16384 | 98.72 [98.55-98.87]       | 103.30 [103.21-103.40]    | 1.046        |
| EXL3 pp512        | 8637.85 [8586.99-8699.95] | 8643.45 [8619.37-8684.88] | 1.001        |

Verdict: `true` wins decode on this card; backs the row
`radv-rdna3-exl3-fuse-had` (discrete RDNA3 under RADV) over the default `false`.

### 2026-12-07: `logits.decode_row`, auto against direct

- Trees: A is `631b91d3` (docs-only on top of `4e0a17e2`) with no device row, so
  the LM head writes a device-local buffer (`HostLogits`, `8915c110`); B is that
  tree plus the `logits.decode_row` change and the row
  `radv-rx7900xtx-logits-direct`. C is `abdda370`, the parent of `8915c110`, on
  `tg128` only. Release builds.
- Device and driver: `Vulkan0`, Mesa RADV 26.3.1.
- Model: `Qwen3-0.6B` `Q4_K_M` from the unsloth `Qwen3-0.6B-GGUF` cache.
- Command:
  `infr bench Qwen3-0.6B-Q4_K_M.gguf --dev Vulkan0 --ctx 33536 -r 1 --json -p P -n N -d D`
  (`-p 512 -n 0 -d 0`; `-p 0 -n 128 -d 0`; `-p 0 -n 64 -d 16384`;
  `-p 0 -n 64 -d 32768`), no `--config`, no env knobs.
- Arm order: `A B B A A B` per cell (`tg128` d0 also had C, as
  `A B C C B A A B C C B A`), one run each.
- Load: under `agent-lock perf`, nothing else on the machine.
- C runs on `tg128` d0: 653.18 652.73 654.17 653.74, mean 653.45 t/s.

| cell        | A runs (t/s)                | B runs (t/s)                | A mean   | B mean   | B / A |
| ----------- | --------------------------- | --------------------------- | -------- | -------- | ----- |
| tg128 d0    | 617.93 618.92 619.25 618.91 | 655.09 653.35 653.81 653.60 | 618.75   | 653.96   | +5.7% |
| pp512       | 28508.83 28948.28 27743.51  | 28804.40 28407.40 28230.45  | 28400.21 | 28480.75 | +0.3% |
| tg64 d16384 | 272.38 271.56 272.01        | 277.59 278.21 277.17        | 271.98   | 277.66   | +2.1% |
| tg64 d32768 | 171.62 171.56 171.53        | 174.00 174.11 174.45        | 171.57   | 174.19   | +1.5% |

Verdict: `direct` wins decode and is within 0.1% of C; backs the row
`radv-rx7900xtx-logits-direct` (the cause is open:
[`lm-head-vram-write`](../../backlog/lm-head-vram-write.md)).
