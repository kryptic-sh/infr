# RX 7900 XTX (RDNA3, 24 GB) — Vulkan / RADV

| Row                  | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 7900 XTX, RDNA3, 96 CUs                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Device memory        | 24 GB VRAM; device-local heap size under RADV not recorded                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Driver               | Mesa RADV 26.3.3 (`vulkaninfo --summary`; earlier runs 2–4 on Mesa 26.3.1, runs 5–6 on Mesa 26.3.2)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| OS                   | Linux (Arch); kernel `7.3.10-arch1-1` (2026-12-25; runs 5–6 on `7.3.9-arch1-1`, run 4 on `7.3.8-arch1-1`, runs 2–3 not recorded)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Owner                | the 9950X3D PC, Linux                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Last full sweep      | 2026-12-26 at `e3ac7e51` (`--standard` for `Qwen3-8B Q4_K_M` and `Qwen3-30B-A3B Q4_K_M`, and for `Qwen3-8B Q6_K` partial through `pp16@d16k`, against llama.cpp `7b923e60af`, build 13368); the remaining Q6_K cells from 2026-12-12 at `c3367895`, against llama.cpp `89a6a470`; and at `f65ba697` (`--standard` for `ERNIE-4.5-0.3B-PT F16` against llama.cpp `89a6a470`, and for `Bonsai-1.7B Q1_0` and `Ternary-Bonsai-2-2B PTQ1_0` against Bonsai fork `ba8becb`); Bonsai `Q2_0`/`PQ2_0`/`Q2_0_g64` 2026-12-22 at `6101a09f` (Bonsai fork `ba8becb`, `--standard`); Qwen3-0.6B/1.7B `Q4_K_M` 2026-12-21 at `f8907437` (llama.cpp `89a6a470`, `--standard`); Qwen3-0.6B `tg128@d16k`/`tg128@d32k` 2026-12-17 at `d05d32ad` (`1579b02545`, `-ngl 99 -fa 1`) |

## Lagging (infr/llama < 1.0)

| Model               | Quant    | Shape           | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------------- | -------- | --------------- | -------: | ------------: | ---------: | --- |
| Qwen3-0.6B          | Q4_K_M   | tg128@d0        |      666 |           746 |      0.894 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp2@d0          |      681 |           821 |      0.830 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp4@d0          |    1,280 |         1,473 |      0.870 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp4@d16k        |      582 |           598 |      0.973 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp4@d32k        |      321 |           375 |      0.857 | 5   |
| Qwen3-1.7B          | Q4_K_M   | tg128@d0        |      430 |           451 |      0.953 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp2@d0          |      535 |           585 |      0.914 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp4@d32k        |      300 |           331 |      0.905 | 5   |
| Qwen3-8B            | Q4_K_M   | pp2@d0          |      189 |           215 |      0.878 | 10  |
| Qwen3-8B            | Q4_K_M   | pp2@d16k        |      126 |           138 |      0.913 | 10  |
| Qwen3-8B            | Q4_K_M   | pp2@d32k        |     86.6 |           110 |      0.785 | 10  |
| Qwen3-8B            | Q4_K_M   | tg256@d32k      |     66.3 |          80.3 |      0.826 | 10  |
| Qwen3-8B            | Q4_K_M   | pg2048,256@d32k |      367 |           452 |      0.811 | 10  |
| ERNIE-4.5-0.3B-PT   | F16      | pp512@d0        |   25,140 |        38,703 |      0.650 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp16@d0         |    4,032 |         4,485 |      0.899 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp8k@d0         |   22,713 |        27,215 |      0.835 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp16k@d0        |   17,266 |        17,668 |      0.977 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4@d16k        |      727 |           916 |      0.794 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp8@d16k        |    1,021 |         1,409 |      0.724 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp16@d16k       |    1,515 |         1,776 |      0.853 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | tg256@d16k      |      420 |           493 |      0.853 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pg2048,256@d16k |    2,868 |         3,107 |      0.923 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp2@d32k        |      362 |           437 |      0.829 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4@d32k        |      497 |           717 |      0.693 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp8@d32k        |      815 |         1,022 |      0.798 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp16@d32k       |      912 |         1,241 |      0.735 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | tg256@d32k      |      382 |           390 |      0.980 | 7   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg128@d0        |      218 |           245 |      0.889 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp2@d0          |      173 |           255 |      0.678 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d0          |      293 |           377 |      0.778 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp8@d0          |      421 |           445 |      0.947 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg64@d4k        |      185 |           212 |      0.873 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp2@d16k        |      108 |           148 |      0.733 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d16k        |      180 |           216 |      0.835 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg128@d16k      |      120 |           151 |       0.80 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg256@d16k      |      123 |           164 |      0.753 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pg2048,256@d16k |      691 |           796 |      0.868 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pg8192,512@d16k |      783 |           928 |       0.84 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp2@d32k        |     80.5 |           123 |      0.653 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d32k        |      169 |           177 |      0.954 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg128@d32k      |       83 |           117 |       0.71 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg256@d32k      |     80.7 |           124 |      0.652 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pg2048,256@d32k |      439 |           558 |      0.787 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pg8192,512@d32k |      469 |           653 |       0.72 | 2   |
| Qwen3-8B            | Q6_K     | pp2@d0          |      185 |           190 |      0.972 | 10  |
| Qwen3-8B            | Q6_K     | pp4@d0          |      343 |           345 |      0.994 | 10  |
| Qwen3-8B            | Q6_K     | pp2@d16k        |      110 |           127 |      0.863 | 10  |
| Qwen3-8B            | Q6_K     | pp2@d32k        |       81 |           102 |       0.79 | 2   |
| Qwen3-8B            | Q6_K     | pp4@d32k        |      107 |           176 |       0.61 | 2   |
| Qwen3-8B            | Q6_K     | pp8@d32k        |      136 |           241 |       0.56 | 2   |
| Qwen3-8B            | Q6_K     | tg256@d16k      |       88 |            89 |       0.99 | 2   |
| Qwen3-8B            | Q6_K     | tg256@d32k      |       60 |            72 |       0.84 | 2   |
| Qwen3-8B            | Q6_K     | pg2048,256@d16k |      526 |           539 |       0.98 | 2   |
| Qwen3-8B            | Q6_K     | pg2048,256@d32k |      325 |           417 |       0.78 | 2   |
| Qwen3-8B            | Q6_K     | pg8192,512@d16k |      699 |           729 |       0.96 | 2   |
| Qwen3-8B            | Q6_K     | pg8192,512@d32k |      429 |           551 |       0.78 | 2   |
| Bonsai-1.7B         | Q1_0     | pp512@d0        |    5,816 |        12,591 |      0.462 | 8   |
| Bonsai-1.7B         | Q1_0     | pp2@d0          |      524 |           582 |      0.900 | 8   |
| Bonsai-1.7B         | Q1_0     | pp8k@d0         |    6,917 |         9,716 |      0.712 | 8   |
| Bonsai-1.7B         | Q1_0     | pp16k@d0        |    5,934 |         6,948 |      0.854 | 8   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp512@d0        |    6,294 |        13,775 |      0.457 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp2@d0          |      578 |           646 |      0.895 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8k@d0         |    6,945 |         9,765 |      0.711 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16k@d0        |    5,976 |         6,985 |      0.856 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp512@d0        |    5,657 |         8,522 |      0.664 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp2@d0          |      424 |           490 |      0.865 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4@d0          |      736 |           830 |      0.886 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp8@d0          |    1,179 |         1,234 |      0.955 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp8k@d0         |    7,038 |         8,740 |      0.805 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp16k@d0        |    6,595 |         8,166 |      0.808 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp32k@d0        |    5,840 |         7,066 |      0.826 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp512@d16k      |    5,047 |         5,524 |      0.914 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4k@d16k       |    5,700 |         6,289 |      0.906 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp512@d32k      |    4,168 |         4,246 |      0.982 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4k@d32k       |    4,490 |         4,969 |      0.904 | 8   |
| Ternary-Bonsai-2-2B | Q2_0     | pp512@d0        |    6,054 |        12,067 |      0.502 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | tg128@d0        |      400 |           446 |      0.895 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp2@d0          |      479 |           497 |      0.964 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp4@d0          |      855 |           897 |      0.953 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp8@d0          |    1,391 |         1,499 |      0.928 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | tg64@d4k        |      370 |           423 |      0.874 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp8k@d0         |    7,128 |        12,077 |      0.590 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp16k@d0        |    6,679 |        10,849 |      0.616 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp32k@d0        |    5,909 |         9,008 |      0.656 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp512@d16k      |    5,255 |         6,786 |      0.774 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp4k@d16k       |    5,782 |         8,030 |      0.720 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | tg256@d16k      |      320 |           378 |      0.848 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pg2048,256@d16k |    1,995 |         2,459 |      0.812 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp512@d32k      |    4,343 |         5,122 |      0.848 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp4k@d32k       |    4,538 |         6,004 |      0.756 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | tg256@d32k      |      313 |           336 |      0.934 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pg2048,256@d32k |    1,826 |         2,084 |      0.876 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp512@d0        |    6,070 |        12,149 |      0.500 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | tg128@d0        |      401 |           454 |      0.885 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp2@d0          |      485 |           501 |      0.968 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp4@d0          |      859 |           903 |      0.951 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp8@d0          |    1,415 |         1,512 |      0.936 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | tg64@d4k        |      374 |           431 |      0.867 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp8k@d0         |    7,119 |        12,069 |      0.590 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp16k@d0        |    6,679 |        10,854 |      0.615 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp32k@d0        |    5,904 |         9,010 |      0.655 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp512@d16k      |    5,253 |         6,809 |      0.771 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp4k@d16k       |    5,767 |         7,990 |      0.722 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | tg256@d16k      |      319 |           383 |      0.833 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pg2048,256@d16k |    1,998 |         2,480 |      0.806 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp512@d32k      |    4,285 |         5,121 |      0.837 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp4k@d32k       |    4,524 |         5,996 |      0.754 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | tg256@d32k      |      314 |           339 |      0.924 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pg2048,256@d32k |    1,821 |         2,096 |      0.869 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp512@d0        |    1,640 |         3,333 |      0.492 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp2@d0          |      328 |           331 |      0.990 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp8k@d0         |    1,523 |         2,745 |      0.555 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp16k@d0        |    1,387 |         2,194 |      0.632 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp32k@d0        |    1,163 |         1,563 |      0.744 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp512@d16k      |    1,178 |         1,374 |      0.858 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp4k@d16k       |    1,121 |         1,432 |      0.783 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pg2048,256@d16k |      646 |           700 |      0.922 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp512@d32k      |      889 |           906 |      0.981 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp4k@d32k       |      852 |           941 |      0.905 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | tg256@d32k      |     83.0 |           104 |      0.799 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pg2048,256@d32k |      369 |           487 |      0.756 | 6   |

## Winning (infr/llama >= 1.0)

| Model               | Quant    | Shape           | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------------- | -------- | --------------- | -------: | ------------: | ---------: | --- |
| Qwen3-0.6B          | Q4_K_M   | pp512@d0        |   34,940 |        22,061 |      1.584 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp8@d0          |    2,210 |         2,196 |      1.006 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp16@d0         |    3,243 |         2,665 |      1.217 | 5   |
| Qwen3-0.6B          | Q4_K_M   | tg64@d4k        |      511 |           475 |      1.075 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp4@d4k         |    1,180 |           934 |      1.262 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp8k@d0         |   23,211 |        14,829 |      1.565 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp16k@d0        |   15,180 |         9,699 |      1.565 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp32k@d0        |    8,588 |         5,656 |      1.518 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp512@d16k      |    8,561 |         4,552 |      1.881 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp4k@d16k       |    7,905 |         4,858 |      1.627 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp2@d16k        |      347 |           313 |      1.109 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp8@d16k        |    1,405 |           923 |      1.521 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp16@d16k       |    2,227 |         1,094 |      2.037 | 5   |
| Qwen3-0.6B          | Q4_K_M   | tg256@d16k      |      281 |           276 |      1.019 | 5   |
| Qwen3-0.6B          | Q4_K_M   | tg128@d16k      |      281 |           276 |       1.02 | 4   |
| Qwen3-0.6B          | Q4_K_M   | pg2048,256@d16k |    1,890 |         1,632 |      1.158 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pg8192,512@d16k |    2,225 |         2,067 |       1.08 | 3   |
| Qwen3-0.6B          | Q4_K_M   | pp512@d32k      |    4,560 |         2,621 |      1.740 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp4k@d32k       |    4,256 |         2,818 |      1.510 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp2@d32k        |      278 |           198 |      1.405 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp8@d32k        |      953 |           672 |      1.418 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pp16@d32k       |    1,517 |           834 |      1.820 | 5   |
| Qwen3-0.6B          | Q4_K_M   | tg256@d32k      |      176 |           174 |      1.016 | 5   |
| Qwen3-0.6B          | Q4_K_M   | tg128@d32k      |      177 |           174 |       1.02 | 4   |
| Qwen3-0.6B          | Q4_K_M   | pg2048,256@d32k |    1,152 |         1,016 |      1.134 | 5   |
| Qwen3-0.6B          | Q4_K_M   | pg8192,512@d32k |    1,425 |         1,320 |       1.08 | 3   |
| Qwen3-1.7B          | Q4_K_M   | pp512@d0        |   14,892 |        11,465 |      1.299 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp4@d0          |    1,016 |           984 |      1.033 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp8@d0          |    1,667 |         1,599 |      1.042 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp16@d0         |    2,518 |         1,514 |      1.663 | 5   |
| Qwen3-1.7B          | Q4_K_M   | tg64@d4k        |      358 |           339 |      1.056 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp4@d4k         |      938 |           657 |      1.427 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp8k@d0         |   13,324 |         8,955 |      1.488 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp16k@d0        |   10,174 |         6,781 |      1.500 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp32k@d0        |    6,686 |         4,519 |      1.480 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp512@d16k      |    6,541 |         3,742 |      1.748 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp4k@d16k       |    6,273 |         3,983 |      1.575 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp2@d16k        |      368 |           241 |      1.526 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp4@d16k        |      491 |           436 |      1.126 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp8@d16k        |    1,163 |           735 |      1.583 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp16@d16k       |    1,852 |           782 |      2.368 | 5   |
| Qwen3-1.7B          | Q4_K_M   | tg256@d16k      |      225 |           224 |      1.004 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pg2048,256@d16k |    1,525 |         1,335 |      1.143 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pg8192,512@d16k |    1,907 |         1,671 |       1.14 | 2   |
| Qwen3-1.7B          | Q4_K_M   | pp512@d32k      |    3,852 |         2,343 |      1.644 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp4k@d32k       |    3,715 |         2,510 |      1.480 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp2@d32k        |      243 |           179 |      1.356 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp8@d32k        |      865 |           573 |      1.509 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pp16@d32k       |    1,330 |           641 |      2.073 | 5   |
| Qwen3-1.7B          | Q4_K_M   | tg256@d32k      |      154 |           135 |      1.138 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pg2048,256@d32k |    1,008 |           824 |      1.223 | 5   |
| Qwen3-1.7B          | Q4_K_M   | pg8192,512@d32k |    1,289 |         1,112 |       1.16 | 2   |
| Qwen3-8B            | Q4_K_M   | pp512@d0        |    3,915 |         3,155 |      1.241 | 10  |
| Qwen3-8B            | Q4_K_M   | tg128@d0        |      148 |           146 |      1.019 | 10  |
| Qwen3-8B            | Q4_K_M   | pp4@d0          |      378 |           369 |      1.024 | 10  |
| Qwen3-8B            | Q4_K_M   | pp8@d0          |      654 |           617 |      1.061 | 10  |
| Qwen3-8B            | Q4_K_M   | pp16@d0         |      960 |           561 |      1.709 | 10  |
| Qwen3-8B            | Q4_K_M   | tg64@d4k        |      135 |           131 |      1.026 | 10  |
| Qwen3-8B            | Q4_K_M   | pp4@d4k         |      314 |           261 |      1.204 | 10  |
| Qwen3-8B            | Q4_K_M   | pp8k@d0         |    3,237 |         2,732 |      1.185 | 10  |
| Qwen3-8B            | Q4_K_M   | pp16k@d0        |    2,666 |         2,305 |      1.157 | 10  |
| Qwen3-8B            | Q4_K_M   | pp32k@d0        |    1,938 |         1,747 |      1.110 | 10  |
| Qwen3-8B            | Q4_K_M   | pp512@d16k      |    2,014 |         1,523 |      1.322 | 10  |
| Qwen3-8B            | Q4_K_M   | pp4k@d16k       |    1,820 |         1,615 |      1.127 | 10  |
| Qwen3-8B            | Q4_K_M   | pp4@d16k        |      249 |           230 |      1.080 | 10  |
| Qwen3-8B            | Q4_K_M   | pp8@d16k        |      418 |           346 |      1.208 | 10  |
| Qwen3-8B            | Q4_K_M   | pp16@d16k       |      600 |           318 |      1.886 | 10  |
| Qwen3-8B            | Q4_K_M   | tg256@d16k      |      104 |           104 |      1.001 | 10  |
| Qwen3-8B            | Q4_K_M   | pg2048,256@d16k |      634 |           602 |      1.054 | 10  |
| Qwen3-8B            | Q4_K_M   | pp512@d32k      |    1,292 |         1,062 |      1.216 | 10  |
| Qwen3-8B            | Q4_K_M   | pp4k@d32k       |    1,196 |         1,111 |      1.077 | 10  |
| Qwen3-8B            | Q4_K_M   | pp4@d32k        |      209 |           193 |      1.084 | 10  |
| Qwen3-8B            | Q4_K_M   | pp8@d32k        |      343 |           284 |      1.206 | 10  |
| Qwen3-8B            | Q4_K_M   | pp16@d32k       |      477 |           267 |      1.783 | 10  |
| ERNIE-4.5-0.3B-PT   | F16      | tg128@d0        |      812 |           710 |      1.143 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp2@d0          |      944 |           943 |      1.002 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4@d0          |    1,672 |         1,559 |      1.073 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp8@d0          |    2,803 |         2,582 |      1.085 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | tg64@d4k        |      657 |           632 |      1.039 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4@d4k         |    1,394 |         1,200 |      1.162 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp32k@d0        |   11,530 |        10,236 |      1.126 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp512@d16k      |   10,349 |         7,213 |      1.435 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4k@d16k       |   10,760 |         8,440 |      1.275 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp2@d16k        |      542 |           527 |      1.029 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp512@d32k      |    6,514 |         4,302 |      1.514 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pp4k@d32k       |    6,485 |         4,864 |      1.333 | 7   |
| ERNIE-4.5-0.3B-PT   | F16      | pg2048,256@d32k |    2,329 |         2,155 |      1.081 | 7   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp512@d0        |    4,025 |         4,025 |      1.000 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp16@d0         |      436 |           411 |      1.059 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d4k         |      268 |           266 |      1.005 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp8k@d0         |    3,532 |         3,181 |      1.110 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp16k@d0        |    2,718 |         2,501 |      1.087 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp32k@d0        |    1,809 |         1,741 |      1.039 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp512@d16k      |    1,769 |         1,553 |      1.139 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4k@d16k       |    1,694 |         1,598 |      1.060 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp8@d16k        |      302 |           291 |      1.038 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp16@d16k       |      364 |           287 |      1.271 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp512@d32k      |    1,091 |           983 |      1.110 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4k@d32k       |    1,019 |         1,016 |      1.003 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp8@d32k        |      261 |           234 |      1.117 | 10  |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp16@d32k       |      307 |           242 |      1.266 | 10  |
| Qwen3-8B            | Q6_K     | pp512@d0        |    3,230 |         2,940 |      1.099 | 10  |
| Qwen3-8B            | Q6_K     | tg128@d0        |      121 |           118 |      1.022 | 10  |
| Qwen3-8B            | Q6_K     | pp8@d0          |      590 |           492 |      1.201 | 10  |
| Qwen3-8B            | Q6_K     | pp16@d0         |      845 |           516 |      1.638 | 10  |
| Qwen3-8B            | Q6_K     | tg64@d4k        |      112 |           110 |      1.020 | 10  |
| Qwen3-8B            | Q6_K     | pp4@d4k         |      276 |           241 |      1.145 | 10  |
| Qwen3-8B            | Q6_K     | pp8k@d0         |    2,761 |         2,594 |      1.064 | 10  |
| Qwen3-8B            | Q6_K     | pp16k@d0        |    2,325 |         2,206 |      1.054 | 10  |
| Qwen3-8B            | Q6_K     | pp32k@d0        |    1,753 |         1,689 |      1.038 | 10  |
| Qwen3-8B            | Q6_K     | pp512@d16k      |    1,793 |         1,472 |      1.218 | 10  |
| Qwen3-8B            | Q6_K     | pp4k@d16k       |    1,662 |         1,565 |      1.062 | 10  |
| Qwen3-8B            | Q6_K     | pp4@d16k        |      223 |           210 |      1.059 | 10  |
| Qwen3-8B            | Q6_K     | pp8@d16k        |      382 |           277 |      1.382 | 10  |
| Qwen3-8B            | Q6_K     | pp16@d16k       |      572 |           275 |      2.083 | 10  |
| Qwen3-8B            | Q6_K     | pp16@d32k       |      285 |           240 |       1.19 | 2   |
| Bonsai-1.7B         | Q1_0     | tg128@d0        |      681 |           629 |      1.083 | 8   |
| Bonsai-1.7B         | Q1_0     | pp4@d0          |      898 |           875 |      1.026 | 8   |
| Bonsai-1.7B         | Q1_0     | pp8@d0          |    1,569 |         1,346 |      1.166 | 8   |
| Bonsai-1.7B         | Q1_0     | pp16@d0         |    2,343 |         1,550 |      1.511 | 8   |
| Bonsai-1.7B         | Q1_0     | tg64@d4k        |      518 |           404 |      1.285 | 8   |
| Bonsai-1.7B         | Q1_0     | pp4@d4k         |      978 |           448 |      2.184 | 8   |
| Bonsai-1.7B         | Q1_0     | pp32k@d0        |    4,522 |         4,409 |      1.026 | 8   |
| Bonsai-1.7B         | Q1_0     | pp512@d16k      |    4,148 |         3,492 |      1.188 | 8   |
| Bonsai-1.7B         | Q1_0     | pp4k@d16k       |    4,351 |         3,833 |      1.135 | 8   |
| Bonsai-1.7B         | Q1_0     | pp2@d16k        |      316 |           182 |      1.739 | 8   |
| Bonsai-1.7B         | Q1_0     | pp4@d16k        |      458 |           233 |      1.965 | 8   |
| Bonsai-1.7B         | Q1_0     | pp8@d16k        |    1,021 |           295 |      3.457 | 8   |
| Bonsai-1.7B         | Q1_0     | pp16@d16k       |    1,798 |           786 |      2.287 | 8   |
| Bonsai-1.7B         | Q1_0     | tg256@d16k      |      280 |           260 |      1.078 | 8   |
| Bonsai-1.7B         | Q1_0     | pg2048,256@d16k |    1,618 |         1,459 |      1.109 | 8   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg128@d0        |      700 |           602 |      1.163 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d0          |    1,082 |         1,080 |      1.002 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8@d0          |    1,779 |         1,749 |      1.017 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16@d0         |    2,604 |         1,603 |      1.624 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg64@d4k        |      526 |           404 |      1.301 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d4k         |    1,058 |           496 |      2.132 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp32k@d0        |    4,585 |         4,430 |      1.035 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp512@d16k      |    4,298 |         3,634 |      1.183 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4k@d16k       |    4,372 |         3,894 |      1.123 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp2@d16k        |      348 |           184 |      1.889 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d16k        |      489 |           242 |      2.015 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8@d16k        |    1,263 |           312 |      4.051 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16@d16k       |    1,814 |           770 |      2.357 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg256@d16k      |      275 |           255 |      1.078 | 6   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pg2048,256@d16k |    1,598 |         1,448 |      1.104 | 6   |
| Ternary-Bonsai-2-2B | PTQ1_0   | tg128@d0        |      571 |           455 |      1.255 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp16@d0         |    1,855 |           518 |      3.583 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | tg64@d4k        |      531 |           431 |      1.232 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4@d4k         |    1,021 |           711 |      1.436 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp2@d16k        |      481 |           338 |      1.421 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4@d16k        |      870 |           540 |      1.612 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp8@d16k        |    1,372 |           685 |      2.002 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp16@d16k       |    1,992 |           317 |      6.285 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | tg256@d16k      |      423 |           385 |      1.100 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pg2048,256@d16k |    2,388 |         2,321 |      1.029 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp2@d32k        |      409 |           304 |      1.344 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp4@d32k        |      743 |           415 |      1.791 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp8@d32k        |    1,061 |           550 |      1.929 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pp16@d32k       |    1,362 |           310 |      4.389 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | tg256@d32k      |      398 |           340 |      1.173 | 8   |
| Ternary-Bonsai-2-2B | PTQ1_0   | pg2048,256@d32k |    2,101 |         1,967 |      1.068 | 8   |
| Ternary-Bonsai-2-2B | Q2_0     | pp16@d0         |    2,152 |         1,365 |      1.576 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp4@d4k         |    1,261 |           760 |      1.658 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp2@d16k        |      557 |           343 |      1.624 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp4@d16k        |      970 |           574 |      1.691 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp8@d16k        |    1,545 |           803 |      1.924 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp16@d16k       |    2,216 |           873 |      2.538 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp2@d32k        |      473 |           307 |      1.538 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp4@d32k        |      883 |           479 |      1.845 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp8@d32k        |    1,220 |           609 |      2.002 | 6   |
| Ternary-Bonsai-2-2B | Q2_0     | pp16@d32k       |    1,442 |           823 |      1.752 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp16@d0         |    2,208 |         1,372 |      1.609 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp4@d4k         |    1,331 |           787 |      1.692 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp2@d16k        |      565 |           343 |      1.645 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp4@d16k        |    1,010 |           579 |      1.744 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp8@d16k        |    1,577 |           787 |      2.003 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp16@d16k       |    2,208 |           912 |      2.420 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp2@d32k        |      477 |           309 |      1.545 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp4@d32k        |      849 |           474 |      1.789 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp8@d32k        |    1,231 |           615 |      2.002 | 6   |
| Ternary-Bonsai-2-2B | PQ2_0    | pp16@d32k       |    1,457 |           800 |      1.822 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | tg128@d0        |      274 |           248 |      1.105 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp4@d0          |      596 |           538 |      1.107 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp8@d0          |      930 |           806 |      1.153 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp16@d0         |    1,273 |           753 |      1.689 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | tg64@d4k        |      231 |           199 |      1.160 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp4@d4k         |      458 |           281 |      1.629 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp2@d16k        |      174 |           130 |      1.342 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp4@d16k        |      238 |           175 |      1.363 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp8@d16k        |      621 |           225 |      2.755 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp16@d16k       |      755 |           349 |      2.165 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | tg256@d16k      |      149 |           144 |      1.038 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp2@d32k        |      110 |          93.0 |      1.187 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp4@d32k        |      124 |           121 |      1.026 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp8@d32k        |      473 |           155 |      3.055 | 6   |
| Ternary-Bonsai-8B   | Q2_0_g64 | pp16@d32k       |      551 |           288 |      1.917 | 6   |

Analysis, profiles, and lever A/Bs live in
[`../vulkan-long-context.md`](../vulkan-long-context.md),
[`../vulkan-decode.md`](../vulkan-decode.md),
[`../benchmarking.md`](../benchmarking.md), and
[`../../kernel-tuning.md`](../../kernel-tuning.md).

### Runs

- **Run 2 — 2026-12-12, depth run, Qwen3-1.7B, Qwen3-8B Q6_K and
  Qwen3-30B-A3B.** Each model's runs under one `gatr perf` lock.
  - Models: `unsloth/Qwen3-1.7B-GGUF:Q4_K_M`, `unsloth/Qwen3-8B-GGUF:Q6_K` and
    `unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M`, blobs checked against their `sha256`
    names.
  - infr: release at `c3367895`.
  - llama.cpp: `89a6a470`, `ref/llama.cpp/build-vulkan/bin/llama-bench`
    (`-DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=OFF`, release, static).
  - Driver: Mesa 26.3.1-arch1.3 RADV, `--dev Vulkan0`; kernel not recorded.
  - Ratio: the one `infr compare` printed (two decimals). Reps: `-r 3`.
  - Command:
    `infr compare <model> --dev Vulkan0 -r 3 --gen 256 --turn 2048,256 --turn 8192,512 --llama-bench <llama-bench> --ctx 16384,32768`.
  - Arm order: not recorded.
  - Load: 1-minute load 0.80 to 0.57 on `Qwen3-1.7B`, 0.89 to 0.32 on
    `Qwen3-8B Q6_K` and 2.17 to 0.27 on `Qwen3-30B-A3B`.
  - Ubatch: each tool's default (the raw output prints `ubatch: tool-default`).
- **Run 3 — 2026-12-12, depth rerun, Qwen3-0.6B, `pg8192,512@d16k` and `@d32k`,
  taken under load; only `@d16k` is to be re-measured.** Model
  `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`; infr release at `c3367895`; llama.cpp
  `89a6a470` (`ref/llama.cpp/build-vulkan/bin/llama-bench`, Vulkan release
  static); driver Mesa 26.3.1-arch1.3 RADV, `--dev Vulkan0`, kernel not
  recorded; ratio as `infr compare` printed (two decimals); reps `-r 3`; command
  and ubatch as run 2; under its own `gatr perf` lock. It started at a 1-minute
  load of 9.95, which fell to 1.10 by the end. `@d32k` is not re-measured: plan
  40 drops `pg8192,512@d32k`, as 32768 + 8704 exceeds Qwen3's 40,960-token
  trained context. Rerun `@d16k` at a load below 1
  ([`tunable-shape-cells-behind`](../../backlog/tunable-shape-cells-behind.md)).
- **Run 4 — 2026-12-17, deep-cell ABBA sweep, Qwen3-0.6B and Qwen3-30B-A3B
  (`tg128@d16k` and `tg128@d32k` only; its `pp512@d16k`, `pp512@d32k` and
  `pp8@d32k` rows were superseded by Run 10).**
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
- **Run 5 — 2026-12-21, `--standard` sweep, Qwen3-0.6B and Qwen3-1.7B (`Q4_K_M`;
  `Qwen3-8B Q4_K_M` from this sweep was superseded by Run 10, and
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
    `unsloth/ERNIE-4.5-0.3B-PT-GGUF:F16`, now in Run 10 and Run 7).
  - Command:
    `infr compare --standard <models> --dev Vulkan0 -r 3 --llama-bench ref/llama.cpp/build-vulkan/bin/llama-bench`.
  - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3` after each tool's warm-up.
  - Load: under `gatr perf` (start 2026-12-21T08:24:31Z, end 09:16:58Z);
    1-minute load 0.89 at the start and 0.49 at the end, and 0.12 to 3.25 at the
    start of individual cells.
  - Ubatch: `infr` 1024, `llama-bench` 512; KV `k f16 v f16` on every model.
  - Ratios are the three-decimal ones `infr compare` printed.
- **Run 6 — 2026-12-22, `--standard` sweep of the Bonsai models against the
  Bonsai fork (`Q2_0`, `PQ2_0`, and `Q2_0_g64`; `Bonsai-1.7B Q1_0` and
  `Ternary-Bonsai-2-2B PTQ1_0` from this sweep were superseded by Run 8).**
  - infr: release at `6101a09f`, ubatch 1024.
  - llama.cpp: the Bonsai fork (`PrismML-Eng/llama.cpp`) at `ba8becb`, release,
    Vulkan, shared libraries, ubatch 512.
  - Models: `prism-ml/Ternary-Bonsai-1.7B-gguf` and
    `prism-ml/Ternary-Bonsai-8B-gguf` (`Q2_0_g64`), and
    `prism-ml/Ternary-Bonsai-2-2B-gguf` (`Q2_0`, `PQ2_0`; the sweep also ran
    `Bonsai-1.7B` `Q1_0` and `Ternary-Bonsai-2-2B` `PTQ1_0`, now in Run 8). KV
    cache `f16` on both tools.
  - Driver: Mesa 26.3.2 RADV, `--dev Vulkan0`; kernel `7.3.9-arch1-1`.
  - Command:
    `infr compare --dev Vulkan0 --llama-bench <fork llama-bench> --standard <models>`.
  - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3` after each tool's warm-up.
  - Load: one `gatr perf` lock; 1-minute load at cell start 0.10 to 1.47.
  - Not run: `Ternary-Bonsai-1.7B Q2_0_g64` `@d32k` cells (`pp512`, `pp4k`,
    `pp2`, `pp4`, `pp8`, `pp16`, `tg256`, `pg2048,256`) exceed the 32,768
    trained context.
- **Run 7 — 2026-12-25, `--standard` sweep, `ERNIE-4.5-0.3B-PT F16`
  (`Qwen3-8B Q4_K_M` from this sweep was superseded by Run 10).**
  - infr: release at `f65ba697`, ubatch 1024.
  - llama.cpp: build `89a6a470`, `ref/llama.cpp/build-vulkan/bin/llama-bench`
    (Vulkan), ubatch 512.
  - Models: `unsloth/ERNIE-4.5-0.3B-PT-GGUF:F16`; KV `f16/f16`.
  - Driver: Mesa RADV 26.3.3, `--dev Vulkan0`; kernel `7.3.10-arch1-1`.
  - Command:
    `infr compare --dev Vulkan0 --llama-bench ref/llama.cpp/build-vulkan/bin/llama-bench --standard unsloth/ERNIE-4.5-0.3B-PT-GGUF:F16`.
  - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3` after each tool's warm-up.
  - Load: 1-minute load 0.13 to 4.29.
- **Run 8 — 2026-12-25, `--standard` sweep of `Bonsai-1.7B Q1_0` and
  `Ternary-Bonsai-2-2B PTQ1_0` against the Bonsai fork.**
  - infr: release at `f65ba697`, ubatch 1024.
  - llama.cpp: Bonsai fork (`PrismML-Eng/llama.cpp`, `llama.cpp-bonsai`) at
    `ba8becb`, `ref/llama.cpp-bonsai/build/bin/llama-bench` (Vulkan),
    ubatch 512.
  - Models: `prism-ml/Bonsai-1.7B-gguf` (`Q1_0`) and
    `prism-ml/Ternary-Bonsai-2-2B-gguf` (`PTQ1_0`, file
    `Ternary-Bonsai-2-2B-PQ2_0.gguf`, `PTQ1_0` quant); KV `f16/f16`.
  - Driver: Mesa RADV 26.3.3, `--dev Vulkan0`; kernel `7.3.10-arch1-1`.
  - Command:
    `infr compare --dev Vulkan0 --llama-bench ref/llama.cpp-bonsai/build/bin/llama-bench --standard prism-ml/Bonsai-1.7B-gguf prism-ml/Ternary-Bonsai-2-2B-gguf`.
  - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3` after each tool's warm-up.
  - Load: 1-minute load 0.11 to 1.89.
  - Not run: `Bonsai-1.7B Q1_0` `@d32k` cells (`pp512`, `pp4k`, `pp2`, `pp4`,
    `pp8`, `pp16`, `tg256`, `pg2048,256`) exceed the 32,768 trained context.
- **Run 10 — 2026-12-26, `--standard` sweep, `Qwen3-8B Q4_K_M`,
  `Qwen3-30B-A3B Q4_K_M` and `Qwen3-8B Q6_K`; `Qwen3-8B Q6_K` stopped after
  `pp16@d16k`.**
  - infr: release at `e3ac7e51`, ubatch 1024.
  - llama.cpp: `/usr/sbin/llama-bench` on `PATH`, build commit `7b923e60af`,
    build 13368, ubatch 512 (`llama-bench` does not report its build type).
  - Models: `unsloth/Qwen3-8B-GGUF:Q4_K_M`, `unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M`
    and `unsloth/Qwen3-8B-GGUF:Q6_K`; KV `f16/f16`.
  - Driver: Mesa RADV 26.3.3, `--dev Vulkan0`; kernel `7.3.10-arch1-1`.
  - Command:
    `gatr perf -- target/release/infr compare --dev Vulkan0 -r 3 --standard unsloth/Qwen3-8B-GGUF:Q4_K_M unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M unsloth/Qwen3-8B-GGUF:Q6_K`.
  - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3` after each tool's warm-up.
  - Load: under `gatr perf`; 1-minute load not recorded.
  - Ratios are computed from the unrounded tool means.
