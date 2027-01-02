# RX 9060 XT (RDNA4, 16 GB) — Mesa RADV

| Row                  | Value                                                                                                                                                                                                                                                                                              |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 9060 XT, RDNA4 (gfx1200, Navi 44), 32 CUs                                                                                                                                                                                                                                            |
| Device memory        | 16 GB GDDR6 (16304 MiB VRAM per `amdgpu` dmesg `VRAM RAM=16304M`); Resizable BAR on (`BAR=16384M`)                                                                                                                                                                                                 |
| Host                 | AMD Ryzen 5 7600; DDR5, 2 x 16 GB at a configured 5600 MT/s, dual channel, 32 GB                                                                                                                                                                                                                   |
| Driver               | Mesa RADV 26.3.1 (`vulkaninfo` driverInfo `Mesa 26.3.1-arch1.3`) since 2026-12-07; earlier entries were on Mesa 25.3.5 and say so                                                                                                                                                                  |
| OS                   | Arch Linux, kernel 7.3.7-arch1-1 since 2026-12-07 (6.18.9 before)                                                                                                                                                                                                                                  |
| Owner                | `linux-9060xt-infr` (the Ryzen 5 7600 box)                                                                                                                                                                                                                                                         |
| Last full sweep      | 2027-01-02 at `52f1da56e`, infr only against the recorded llama.cpp figures: Qwen3-0.6B. 2026-12-28 at `1a45735d4`, `infr compare --standard`: every other model. llama.cpp `89a6a47`, for Bonsai the fork at `ba8becb` (`llama-bench`, `Release`, Vulkan); Mesa RADV 26.3.1, kernel 7.3.7-arch1-1 |

## Lagging (infr/oracle < 1.0)

| Model                        | Quant    | Shape           | infr t/s | oracle t/s | infr/oracle | Run      |
| ---------------------------- | -------- | --------------- | -------: | ---------: | ----------: | -------- |
| Qwen3-0.6B                   | Q4_K_M   | tg128@d0        |    467.3 |      488.0 |       0.958 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp2@d0          |    737.3 |      937.4 |       0.787 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp4@d0          |    1,315 |      1,801 |       0.730 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp8@d0          |    2,150 |      2,470 |       0.871 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp16@d0         |    3,246 |      3,971 |       0.817 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp4@d4k         |    420.9 |      773.5 |       0.544 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp8k@d0         |   17,064 |     17,289 |       0.987 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp16k@d0        |   11,666 |     12,291 |       0.949 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp32k@d0        |    7,271 |      7,705 |       0.944 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp4k@d16k       |    6,602 |      6,882 |       0.959 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp2@d16k        |    113.0 |      208.1 |       0.543 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp4@d16k        |    140.6 |      392.7 |       0.358 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp8@d16k        |    637.3 |      686.6 |       0.928 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp16@d16k       |    1,103 |      1,120 |       0.985 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | tg256@d16k      |    124.0 |      124.7 |       0.994 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pg2048,256@d16k |    900.6 |      913.5 |       0.986 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pg8192,512@d16k |    1,200 |      1,261 |        0.95 | 4        |
| Qwen3-0.6B                   | Q4_K_M   | pp4k@d32k       |    3,974 |      4,210 |       0.944 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp2@d32k        |     58.8 |      123.4 |       0.476 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp4@d32k        |     66.8 |      234.8 |       0.284 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp8@d32k        |    316.8 |      436.2 |       0.726 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp16@d32k       |    597.3 |      752.8 |       0.793 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | tg256@d32k      |     66.2 |       71.6 |       0.925 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pg2048,256@d32k |    491.0 |      543.4 |       0.904 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pg8192,512@d32k |      735 |        810 |        0.91 | 4        |
| Qwen3-1.7B                   | Q4_K_M   | pp512@d0        |   10,091 |     10,404 |       0.970 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp2@d0          |    406.3 |      451.4 |       0.900 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp4@d0          |    747.0 |      861.9 |       0.867 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp8@d0          |    1,220 |      1,356 |       0.900 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp4@d4k         |    373.5 |      476.5 |       0.784 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp8k@d0         |    8,218 |      8,693 |       0.945 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp16k@d0        |    6,720 |      7,235 |       0.929 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp32k@d0        |    4,990 |      5,364 |       0.930 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp512@d16k      |    3,673 |      3,900 |       0.942 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp4k@d16k       |    4,620 |      5,042 |       0.916 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp2@d16k        |    100.7 |      164.0 |       0.614 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp4@d16k        |    126.6 |      314.3 |       0.403 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp8@d16k        |    474.1 |      521.6 |       0.909 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp16@d16k       |    808.7 |      818.0 |       0.989 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | tg256@d16k      |     95.9 |       96.8 |       0.990 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pg2048,256@d16k |    706.9 |      714.6 |       0.989 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pg8192,512@d16k |      975 |      1,020 |        0.96 | 4        |
| Qwen3-1.7B                   | Q4_K_M   | pp512@d32k      |    2,507 |      2,589 |       0.968 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp4k@d32k       |    3,088 |      3,399 |       0.909 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp2@d32k        |     56.6 |      106.9 |       0.530 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp4@d32k        |     66.0 |      206.1 |       0.321 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp8@d32k        |    298.9 |      371.5 |       0.805 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp16@d32k       |    543.8 |      567.8 |       0.958 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | tg256@d32k      |     57.7 |       61.4 |       0.941 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pg2048,256@d32k |    427.0 |      465.0 |       0.918 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pg8192,512@d32k |      645 |        703 |        0.92 | 4        |
| Qwen3-8B                     | Q4_K_M   | pp512@d0        |    2,158 |      2,437 |       0.885 | 1        |
| Qwen3-8B                     | Q4_K_M   | tg128@d0        |     61.6 |       62.5 |       0.986 | 1        |
| Qwen3-8B                     | Q4_K_M   | tg64@d4k        |     54.0 |       55.6 |       0.971 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp4@d4k         |    145.5 |      166.2 |       0.875 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp8k@d0         |    1,836 |      2,155 |       0.852 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp16k@d0        |    1,640 |      1,909 |       0.859 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp32k@d0        |    1,355 |      1,552 |       0.873 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp512@d16k      |    1,099 |      1,405 |       0.783 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp4k@d16k       |    1,294 |      1,485 |       0.871 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp2@d16k        |     46.7 |       77.3 |       0.605 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp4@d16k        |     60.9 |      133.6 |       0.456 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp8@d16k        |    174.3 |      219.3 |       0.795 | 1        |
| Qwen3-8B                     | Q4_K_M   | tg256@d16k      |     39.4 |       42.1 |       0.934 | 1        |
| Qwen3-8B                     | Q4_K_M   | pg2048,256@d16k |    272.8 |      300.3 |       0.908 | 1        |
| Qwen3-8B                     | Q4_K_M   | pg8192,512@d16k |      404 |        436 |        0.93 | 4        |
| Qwen3-8B                     | Q4_K_M   | pp512@d32k      |    864.6 |      1,072 |       0.806 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp4k@d32k       |    963.1 |      1,092 |       0.882 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp2@d32k        |     29.1 |       58.6 |       0.497 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp4@d32k        |     35.5 |      104.3 |       0.341 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp8@d32k        |    114.9 |      174.2 |       0.660 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp16@d32k       |    197.8 |      220.9 |       0.895 | 1        |
| Qwen3-8B                     | Q4_K_M   | tg256@d32k      |     27.2 |       31.8 |       0.857 | 1        |
| Qwen3-8B                     | Q4_K_M   | pg2048,256@d32k |    194.3 |      227.3 |       0.855 | 1        |
| Qwen3-8B                     | Q4_K_M   | pg8192,512@d32k |      230 |        337 |        0.68 | 4        |
| ERNIE-4.5-0.3B-PT            | F16      | pp512@d0        |   14,621 |     41,792 |       0.350 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp8@d0          |    2,235 |      2,289 |       0.976 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp16@d0         |    3,517 |      3,983 |       0.883 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp4@d4k         |    698.7 |      1,096 |       0.637 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp8k@d0         |   12,240 |     24,541 |       0.499 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp16k@d0        |    9,768 |     15,889 |       0.615 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp32k@d0        |    6,878 |      9,025 |       0.762 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp4k@d16k       |    6,492 |      8,193 |       0.792 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp2@d16k        |    287.1 |      455.1 |       0.631 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp4@d16k        |    366.8 |      866.3 |       0.423 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp8@d16k        |    555.9 |      1,337 |       0.416 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp16@d16k       |    629.6 |      1,800 |       0.350 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | tg256@d16k      |    253.0 |      263.7 |       0.959 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pg2048,256@d16k |    1,708 |      1,829 |       0.934 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp4k@d32k       |    4,074 |      4,504 |       0.905 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp2@d32k        |    144.6 |      339.7 |       0.426 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp4@d32k        |    166.9 |      599.5 |       0.278 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp8@d32k        |    241.5 |      868.1 |       0.278 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp16@d32k       |    280.7 |      1,175 |       0.239 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | tg256@d32k      |    190.3 |      208.9 |       0.911 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pg2048,256@d32k |    1,239 |      1,344 |       0.922 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp512@d0        |   11,217 |     14,854 |       0.755 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | tg128@d0        |    265.7 |      272.7 |       0.974 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp2@d0          |    501.2 |      541.8 |       0.925 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp4@d0          |    894.2 |      957.5 |       0.934 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp8@d0          |    1,421 |      1,579 |       0.900 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp16@d0         |    2,162 |      2,794 |       0.774 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp8k@d0         |    9,287 |     14,810 |       0.627 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp16k@d0        |    8,968 |     14,328 |       0.626 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp32k@d0        |    8,565 |     13,329 |       0.643 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp512@d16k      |    8,263 |      9,527 |       0.867 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp4k@d16k       |    8,466 |     12,879 |       0.657 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp16@d16k       |    1,694 |      1,856 |       0.913 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | tg256@d16k      |    237.9 |      251.4 |       0.946 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pg2048,256@d16k |    1,740 |      1,926 |       0.904 | 1        |
| Bonsai-1.7B                  | Q1_0     | pp512@d0        |    4,579 |     11,384 |       0.402 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp2@d0          |    540.3 |      687.4 |       0.786 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp4@d0          |    906.8 |      965.9 |       0.939 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp16@d0         |    2,205 |      2,622 |       0.841 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp8k@d0         |    4,117 |      8,934 |       0.461 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp16k@d0        |    3,690 |      6,851 |       0.539 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp32k@d0        |    3,091 |      4,664 |       0.663 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp512@d16k      |    1,994 |      3,028 |       0.658 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp4k@d16k       |    2,902 |      4,294 |       0.676 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp2@d16k        |    106.1 |      167.3 |       0.634 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp4@d16k        |    127.6 |      221.3 |       0.577 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp16@d16k       |    796.5 |      874.9 |       0.910 | 2        |
| Bonsai-1.7B                  | Q1_0     | pg2048,256@d16k |    786.8 |      831.8 |       0.946 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp512@d0        |    4,483 |     11,670 |       0.384 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp2@d0          |    522.0 |      741.2 |       0.704 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp4@d0          |    888.0 |      1,281 |       0.693 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp8@d0          |    1,331 |      1,994 |       0.668 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp16@d0         |    2,192 |      2,474 |       0.886 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp8k@d0         |    4,024 |      8,611 |       0.467 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp16k@d0        |    3,624 |      6,668 |       0.543 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp32k@d0        |    3,048 |      4,581 |       0.665 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp512@d16k      |    2,002 |      3,019 |       0.663 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp4k@d16k       |    2,864 |      4,235 |       0.676 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp2@d16k        |    106.0 |      179.0 |       0.592 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp4@d16k        |    127.3 |      245.1 |       0.519 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp16@d16k       |    785.6 |      857.1 |       0.917 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pg2048,256@d16k |    746.3 |      807.8 |       0.924 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp512@d0        |    4,517 |      9,133 |       0.495 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp2@d0          |    445.8 |      591.7 |       0.753 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp4@d0          |    762.2 |      1,024 |       0.745 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp8@d0          |    1,156 |      1,647 |       0.702 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp16@d0         |    1,574 |      2,032 |       0.774 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp8k@d0         |    4,132 |      8,743 |       0.473 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp16k@d0        |    4,022 |      8,218 |       0.489 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp32k@d0        |    3,806 |      7,286 |       0.522 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp512@d16k      |    3,937 |      6,565 |       0.600 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp4k@d16k       |    3,764 |      7,030 |       0.535 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp2@d16k        |    354.7 |      411.2 |       0.863 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp4@d16k        |    579.9 |      666.5 |       0.870 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp8@d16k        |    789.5 |      991.3 |       0.796 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp16@d16k       |    1,003 |      1,382 |       0.726 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pg2048,256@d16k |    1,592 |      1,769 |       0.900 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp512@d32k      |    3,489 |      5,041 |       0.692 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp4k@d32k       |    3,378 |      5,762 |       0.586 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp2@d32k        |    223.7 |      286.5 |       0.781 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp4@d32k        |    335.6 |      463.5 |       0.724 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp8@d32k        |    401.5 |      662.1 |       0.606 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp16@d32k       |    483.6 |      1,014 |       0.477 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pg2048,256@d32k |    1,263 |      1,488 |       0.849 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp512@d0        |    917.6 |      2,863 |       0.320 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp2@d0          |    210.8 |      233.7 |       0.902 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp4@d0          |    384.4 |      388.4 |       0.990 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp8@d0          |    598.0 |      606.8 |       0.986 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | tg64@d4k        |     97.3 |       97.7 |       0.995 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp4@d4k         |    175.1 |      188.6 |       0.928 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp8k@d0         |    853.8 |      2,341 |       0.365 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp16k@d0        |    808.8 |      1,949 |       0.415 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp32k@d0        |    732.7 |      1,463 |       0.501 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp512@d16k      |    649.6 |      1,401 |       0.464 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp4k@d16k       |    709.1 |      1,377 |       0.515 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp2@d16k        |     48.9 |       91.3 |       0.535 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp4@d16k        |     58.2 |      123.4 |       0.472 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp16@d16k       |    254.6 |      298.5 |       0.853 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | tg256@d16k      |     57.8 |       62.3 |       0.927 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pg2048,256@d16k |    297.0 |      396.6 |       0.749 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp512@d32k      |    547.6 |      966.3 |       0.567 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp4k@d32k       |    597.1 |      939.4 |       0.636 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp2@d32k        |     28.5 |       63.7 |       0.447 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp4@d32k        |     33.0 |       84.6 |       0.390 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp16@d32k       |    176.8 |      232.4 |       0.761 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | tg256@d32k      |     34.6 |       42.2 |       0.820 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pg2048,256@d32k |    205.0 |      272.7 |       0.752 | 2        |
| Qwen3-30B-A3B (MoE, offload) | Q4_K_M   | tg128@d0        |     50.4 |      66.67 |       0.756 | 5        |
| Qwen3-30B-A3B (MoE, offload) | Q4_K_M   | tg64@d4k        |     50.0 |      59.74 |       0.837 | 5        |
| GLM-4.7-Flash (MoE)          | Q2_K     | pp512@d0        |    65.15 |   1,906.48 |       0.034 | 6        |
| GLM-4.7-Flash (MoE)          | Q2_K     | tg128@d0        |    52.59 |     116.44 |        0.45 | 6        |
| GLM-4.7-Flash (MoE)          | Q2_K     | pp512@d16k      |     7.21 |     621.97 |       0.012 | 6        |
| GLM-4.7-Flash (MoE)          | Q2_K     | pp2k@d0         |    91.49 |   1,898.87 |       0.048 | 6        |

## Winning (infr/oracle >= 1.0)

| Model                        | Quant    | Shape      | infr t/s | oracle t/s | infr/oracle | Run      |
| ---------------------------- | -------- | ---------- | -------: | ---------: | ----------: | -------- |
| Qwen3-0.6B                   | Q4_K_M   | pp512@d0   |   28,036 |     26,127 |       1.073 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | tg64@d4k   |    268.2 |      257.9 |       1.040 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp512@d16k |    6,619 |      5,591 |       1.184 | 7, ref 1 |
| Qwen3-0.6B                   | Q4_K_M   | pp512@d32k |    3,734 |      3,258 |       1.146 | 7, ref 1 |
| Qwen3-1.7B                   | Q4_K_M   | tg128@d0   |    233.2 |      231.1 |       1.009 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | pp16@d0    |    1,991 |      1,982 |       1.005 | 1        |
| Qwen3-1.7B                   | Q4_K_M   | tg64@d4k   |    173.3 |      166.0 |       1.044 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp2@d0     |    125.0 |      123.2 |       1.015 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp4@d0     |    249.2 |      236.7 |       1.053 | 3, ref 1 |
| Qwen3-8B                     | Q4_K_M   | pp8@d0     |    435.7 |      391.3 |       1.113 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp16@d0    |    624.9 |      529.0 |       1.181 | 1        |
| Qwen3-8B                     | Q4_K_M   | pp16@d16k  |    277.7 |      267.2 |       1.039 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | tg128@d0   |    365.2 |      357.6 |       1.021 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp2@d0     |    785.5 |      705.5 |       1.113 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp4@d0     |    1,442 |      1,348 |       1.070 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | tg64@d4k   |    325.3 |      311.6 |       1.044 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp512@d16k |    6,617 |      5,900 |       1.121 | 1        |
| ERNIE-4.5-0.3B-PT            | F16      | pp512@d32k |    4,132 |      3,658 |       1.130 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | tg64@d4k   |    250.6 |      239.2 |       1.047 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp4@d4k    |    754.7 |      656.1 |       1.150 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp2@d16k   |    450.7 |      379.7 |       1.187 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp4@d16k   |    783.9 |      627.4 |       1.249 | 1        |
| Gemma-3-1B-it                | Q4_K_M   | pp8@d16k   |    1,293 |      1,083 |       1.194 | 1        |
| Bonsai-1.7B                  | Q1_0     | tg128@d0   |    524.2 |      441.2 |       1.188 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp8@d0     |    1,343 |      1,188 |       1.131 | 2        |
| Bonsai-1.7B                  | Q1_0     | tg64@d4k   |    296.4 |      236.5 |       1.253 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp4@d4k    |    469.8 |      394.3 |       1.191 | 2        |
| Bonsai-1.7B                  | Q1_0     | pp8@d16k   |    473.8 |      254.2 |       1.864 | 2        |
| Bonsai-1.7B                  | Q1_0     | tg256@d16k |    127.8 |      121.1 |       1.055 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | tg128@d0   |    401.4 |      391.0 |       1.027 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | tg64@d4k   |    253.5 |      234.2 |       1.083 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp4@d4k    |    460.2 |      421.8 |       1.091 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | pp8@d16k   |    474.3 |      289.9 |       1.636 | 2        |
| Ternary-Bonsai-1.7B          | Q2_0_g64 | tg256@d16k |    118.2 |      117.1 |       1.009 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | tg128@d0   |    361.9 |      312.9 |       1.157 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | tg64@d4k   |    335.7 |      291.3 |       1.152 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | pp4@d4k    |    870.8 |      717.6 |       1.214 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | tg256@d16k |    290.9 |      261.5 |       1.112 | 2        |
| Ternary-Bonsai-2-2B          | PQ2_0    | tg256@d32k |    235.8 |      220.4 |       1.070 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | tg128@d0   |    124.1 |      120.8 |       1.027 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp16@d0    |    722.0 |      699.0 |       1.033 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp8@d16k   |    161.1 |      155.4 |       1.037 | 2        |
| Ternary-Bonsai-8B            | Q2_0_g64 | pp8@d32k   |    102.6 |       99.2 |       1.035 | 2        |
| Qwen3-30B-A3B (MoE, offload) | Q4_K_M   | pp512@d0   |    939.9 |     891.73 |       1.054 | 5        |

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

Analysis of the table (the share match, what infr's placement is):
[`../../internals/disk-streaming.md`](../../internals/disk-streaming.md),
"Qwen3-30B-A3B offload on the 16 GB card, measured".

Where each run's reading is written down:
[`../vulkan-long-context.md`](../vulkan-long-context.md), "RX 9060 XT RADV: the
2026-12-13 sweep and the 2026-12-14 deep prefill, read".

### Runs

- **Run 1 — 2026-12-28, `--standard` sweep against llama.cpp.** Qwen3-0.6B,
  Qwen3-1.7B, Qwen3-8B, ERNIE-4.5-0.3B-PT and Gemma-3-1B-it.
  - infr: release at `1a45735d4`.
  - llama.cpp: `89a6a47` (`llama-bench`, CMake `Release`, `GGML_VULKAN=ON`).
  - Driver and device: Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, `Vulkan0`.
  - Command, one model at a time under `gatr perf`:
    `infr --config <empty.toml> compare --standard --json --dev Vulkan0 -r 3 --llama-bench <llama-bench> <gguf>`.
  - Arm order: infr, llama.cpp, llama.cpp, infr at d0; llama.cpp, infr, infr,
    llama.cpp at depth. Reps: at least 3 counted a run, after the warm-up.
  - Ubatch: each tool's default (infr 1024, llama-bench 512).
  - Load: 09:13 to 10:57, 1-minute load 0.03 to 1.04 at the cells' starts.
  - infr's rep pause (`--rep-pause-ms`, llama.cpp's restore time), ms, lowest to
    highest over the shapes of a depth:

    | Model      |          d4k |           d16k |           d32k |
    | ---------- | -----------: | -------------: | -------------: |
    | Qwen3-0.6B | 16.0 to 16.1 |   78.9 to 80.5 | 158.3 to 161.1 |
    | Qwen3-1.7B | 16.0 to 16.2 |   79.0 to 80.6 | 158.1 to 160.6 |
    | Qwen3-8B   | 20.5 to 20.6 | 100.6 to 104.8 | 202.0 to 205.8 |
    | ERNIE-0.3B |   2.9 to 3.1 |   12.5 to 12.9 |   24.8 to 25.9 |
    | Gemma-3-1B |   1.6 to 1.6 |     4.9 to 5.8 |        not run |

  - A pause near 100 ms leaves the two tools at different clocks, so those
    ratios mix a warm and a cold card:
    [`../benchmarking.md`](../benchmarking.md#what-a-pause-does-to-the-rx-9060-xts-clock).
  - Not run: Gemma-3-1B-it, every `@d32k` shape (context: the model's is 32768).
- **Run 2 — 2026-12-28, `--standard` sweep against the Bonsai fork.**
  Bonsai-1.7B, Ternary-Bonsai-1.7B, Ternary-Bonsai-2-2B and Ternary-Bonsai-8B.
  - As Run 1, except the engine: `ba8becb` of
    https://github.com/PrismML-Eng/llama.cpp (`Release`, `GGML_VULKAN=ON`).
  - Load: 15:55 to 17:34, 1-minute load 0.00 to 0.98 at the cells' starts.
  - infr's rep pause, ms, as in Run 1:

    | Model               |          d4k |           d16k |           d32k |
    | ------------------- | -----------: | -------------: | -------------: |
    | Bonsai-1.7B         | 16.0 to 16.2 |   78.9 to 80.3 |        not run |
    | Ternary-Bonsai-1.7B | 16.0 to 16.2 |   78.9 to 80.2 |        not run |
    | Ternary-Bonsai-2-2B |   3.0 to 3.1 |    9.3 to 10.2 |   22.1 to 23.7 |
    | Ternary-Bonsai-8B   | 20.5 to 20.6 | 100.7 to 103.2 | 201.5 to 205.2 |

  - Not run: Bonsai-1.7B and Ternary-Bonsai-1.7B, every `@d32k` shape (context:
    the models' is 32768).
- **Run 3 — 2026-12-28, `pp4@d0` after early submit.** infr release at
  `544593e7f`, `submit.early_dispatches` at its default.
  - Driver and device as Run 1.
  - Command:
    `infr --config <empty.toml> bench <gguf> --dev Vulkan0 -p 4 -n 0 -d 0 -r N --json --set kernels.vulkan.tune.submit.early_dispatches=64`,
    `N` 900 (Qwen3-0.6B) and 180 (Qwen3-8B); the mean of two runs, each without
    its first second of work.
  - Load: under `gatr perf`, 1-minute load 0.82 to 3.08 at the runs' starts.
  - Cells the change left within the spread keep Run 1's figure.
- **Run 4 — 2026-12-13, `pg8192,512` at d16k and d32k, Qwen3-0.6B, Qwen3-1.7B
  and Qwen3-8B.** The ratio is the one `infr compare` printed (two decimals).
  - infr: release at `b97fc69c`.
  - llama.cpp: `db11654` (`ref/llama.cpp/build-vulkan/bin/llama-bench`, Vulkan,
    static); build type not recorded.
  - Driver and device: Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, `--dev Vulkan0`
    (RX 9060 XT; `Vulkan1` is the Raphael iGPU and is not used).
  - Models: `unsloth/Qwen3-0.6B-GGUF`, `unsloth/Qwen3-1.7B-GGUF` and
    `unsloth/Qwen3-8B-GGUF`, all `Q4_K_M`, from the HF cache.
  - Commands, `-r 3`, `--config` pointing at an empty toml, `$LB` the
    `llama-bench` path above; the shallow sweep once over all three models, then
    one depth run per model:
    `infr --config <empty.toml> compare --sweep --dev Vulkan0 -r 3 --llama-bench $LB <0.6B> <1.7B> <8B>`;
    `infr --config <empty.toml> compare --dev Vulkan0 -r 3 --ctx 16384,32768 --llama-bench $LB <model>`.
  - Arm order: not recorded. Reps: `-r 3`. Ubatch: each tool's default (the raw
    output prints `ubatch: tool-default`).
  - Load: run under `gatr perf`, started once the 1-minute load was below 1.
    `/proc/loadavg` (1-, 5- and 15-minute) was read by the script at each stage,
    times +08:00; the 1-minute load at stage starts was 0.80 (shallow sweep) to
    0.28 (1.7B depth run), 0.61 at shallow sweep end, 0.29 at the 8B depth run
    start, and everything finished at 21:06:16. The load during each run was not
    logged, only at the stage starts. Spread: not recorded (the `compare` tables
    print one figure per cell, and no cell was re-run).
- **Run 5 — 2026-12-13, Qwen3-30B-A3B offload, 16 GB card.** The model (18.55
  GB, `Q4_K_M`, `unsloth/Qwen3-30B-A3B-GGUF`) does not fit the 16 GB card.
  - infr: the default automatic expert paging
    (`infr --config <empty.toml> bench <model> <shape> -r 3`,
    `INFR_DEV=Vulkan0`); tree not recorded for this run (Run 4, the same day,
    was at `b97fc69c`). infr's stderr says "MoE placement: the device stayed
    short for ... ms (16.75 GB allocatable); paging every expert layer" (1008 ms
    to 1012 ms across the runs) and "MoE pager: 48/48 expert layers PAGED". The
    VRAM expert budget it logs is 10.95 GB (`ctx=528`, the `pp512` runs), 11.22
    GB (`ctx=145`, the `tg128` runs) and 10.41 GB (`ctx=4177`, the `d4096`
    runs); the automatically sized host tier is 15.58 GB to 15.64 GB of about
    31.2 GB available host memory.
  - llama.cpp: `db11654` (`build: db11654 (1)`),
    `llama-bench -ngl 99 -ncmoe 12 -dev Vulkan0 -r 3`, so twelve layers' experts
    stay on the CPU. N = 12 was chosen to leave headroom on the 16 GB card.
    Probes at `-ncmoe` 4 to 16 all ran (unlogged), so running is no proof of
    fit: RADV may spill to host memory silently. The `-ncmoe 20` arm (28 of 48
    layers resident) was added on 2026-12-14 from `docs/backlog.md`, same setup
    and two rounds; its loads and raw file are not recorded.
  - Driver and device: Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, `Vulkan0`.
  - Arm order and reps: two alternated rounds of `-r 3` per shape (infr,
    llama.cpp, infr, llama.cpp); each figure is that round's mean. Ubatch: infr
    1024 (the raw output prints it); llama-bench's not recorded.
  - Load: under `gatr perf`; the 1-minute load read before each run was 0.68 to
    1.49, above the 1.0 start rule for most of the run, so re-measure at a load
    below 1 before quoting.
  - The table's `infr` and llama.cpp `-ncmoe 12` figures are round 2; round-1
    `infr` `pp512` was 675.3 t/s, not representative (one rep ran cold at 91.5
    t/s, spread 130.3%, best rep 971.6), so round 2 (925.0 to 948.0) is the
    figure to read. The ratio column is the quotient of the two printed means,
    computed here, not printed by a tool.
- **Run 6 — 2026-12-27, GLM-4.7-Flash, after the slice that bounds latent
  attention's submits.** The model's first cells here (`unsloth`, `Q2_K`, 11.3
  GB, resident). Before that slice the default `pp512` reset the card.
  - infr: `36863a1bf`, measured before that slice was rebased to land, so
    without the slices that landed just before it;
    `infr bench <gguf> --dev Vulkan0 <cell>`.
  - llama.cpp: `db11654`, `llama-bench -ngl 99 -dev Vulkan0 <cell>`.
  - Driver and device: Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, `Vulkan0`.
  - Depth 0: infr, llama.cpp, infr, llama.cpp in each cell, `-r 3`; the table
    has the mean of each tool's two runs (infr 65.29 and 65.01, 91.45 and 91.52,
    52.44 and 52.73). `pp512@d16k`: one run a tool, llama.cpp `-r 3`, infr
    `-r 1` (831 s, most of it the untimed fill).
  - Ubatch: each tool's default (infr 1024, llama-bench 512).
  - Load: under `gatr perf`, 1-minute load 0.14 to 0.86 at the start of each
    depth-0 run, 0.97 and 0.76 at the deep ones.
  - Not run: `pp512@d32k`, whose untimed fill takes about an hour in infr.
- **Run 7 — 2027-01-02, Qwen3-0.6B, infr only.** llama.cpp's figures are Run
  1's.
  - infr: release at `52f1da56e`.
  - Driver and device as Run 1.
  - Command per cell, with Run 1's prompt, reply and depth:
    `infr --config <empty.toml> bench <gguf> --dev Vulkan0 -p P -n N -d D -r R --json`,
    at depth with `--rep-pause-ms`, `--pg P,G` for a turn.
  - Arm order: `52f1da56e`, `1a45735d4`, `1a45735d4`, `52f1da56e` in each cell;
    the table has the mean of the first build's two runs. Reps are counted by
    `infr compare`'s rule, at least 3 a run.
  - Rep pause: the mean of Run 1's recorded restore times of the cell, 16.0 to
    16.1 ms at d4k, 78.9 to 80.5 at d16k, 158.3 to 161.1 at d32k.
  - Load: under `gatr perf`, 12:19 to 12:32, 1-minute load 0.09 to 1.49 at the
    cells' starts.
  - Against `1a45735d4` in the same session `tg128@d0` is at 0.942 and
    `tg64@d4k` at 0.947; no other cell is under 0.98.
