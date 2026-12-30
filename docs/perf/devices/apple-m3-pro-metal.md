# Apple M3 Pro (Apple GPU family 9, 18 GB unified) — Metal 4

| Row                  | Value                                                                                                                                                                                                                                                                                                                             |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Apple M3 Pro (Mac15,7), Apple GPU family 9 (`MTLGPUFamilyApple9`) and Metal 4 (`MTLGPUFamilyMetal4`), 18 GPU cores (`system_profiler`)                                                                                                                                                                                            |
| Device memory        | 19,327,352,832 B (18.0 GiB) unified memory (`sysctl hw.memsize`); `llama-bench` reports `recommendedMaxWorkingSetSize` 14,302.25 MB; device-local heap and carve-out not recorded                                                                                                                                                 |
| Host                 | Apple M3 Pro, 12 CPU cores (6 performance and 6 efficiency, `system_profiler`); 18 GB unified memory; memory type, configured speed and channel count not recorded                                                                                                                                                                |
| Driver               | Metal 4 (`system_profiler`); `infr compare` records backend Metal and device `Apple M3 Pro`, but index, vendor, driver name and version not recorded; `llama-bench` reports `MTLGPUFamilyApple9` and `MTLGPUFamilyMetal4`, backends `BLAS,MTL`                                                                                    |
| OS                   | macOS 26.7.1 (build 25G241, `sw_vers`); Darwin 25.6.0 (`infr compare` host record)                                                                                                                                                                                                                                                |
| Owner                | the Apple M3 Pro MacBook                                                                                                                                                                                                                                                                                                          |
| Last full sweep      | 2026-12-30, six model files, `standard` mode (Runs 1–6) at `50733b6bc` (tree `9c7a59f52663254b2cc1e2bba52050ff4fa5d5a9`; the binary records `50733b6b-dirty` for one untracked unrelated file); llama.cpp `ggml-org/llama.cpp` 1.2.0 `7b923e60a` (build 13368, packaged by Homebrew as `llama-bench`, `Release`), Metal; see Runs |

## Lagging (infr/llama < 1.0)

| Model                 | Quant  | Shape           | infr t/s | llama.cpp t/s | infr/llama | Run |
| --------------------- | ------ | --------------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B            | Q4_K_M | pp512@d0        | 4,166    | 4,347         | 0.958      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp4@d0          | 571      | 638           | 0.894      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp8@d0          | 631      | 1,159         | 0.544      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp16@d0         | 1,103    | 1,573         | 0.701      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp4@d4k         | 247      | 372           | 0.663      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp8k@d0         | 1,953    | 2,129         | 0.917      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp16k@d0        | 1,237    | 1,364         | 0.907      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp32k@d0        | 703      | 781           | 0.900      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp512@d16k      | 677      | 781           | 0.867      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp4k@d16k       | 628      | 709           | 0.885      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp2@d16k        | 58.2     | 81.6          | 0.714      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp4@d16k        | 93.0     | 153           | 0.608      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp8@d16k        | 158      | 313           | 0.506      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp16@d16k       | 299      | 366           | 0.818      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp2@d32k        | 30.4     | 43.2          | 0.705      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp4@d32k        | 50.7     | 66.4          | 0.764      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp8@d32k        | 90.2     | 189           | 0.476      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp16@d32k       | 174      | 213           | 0.815      | 1   |
| Qwen3-1.7B            | Q4_K_M | pp512@d0        | 1,596    | 1,660         | 0.961      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp4@d0          | 251      | 326           | 0.768      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp8@d0          | 250      | 635           | 0.393      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp16@d0         | 537      | 875           | 0.614      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp4@d4k         | 161      | 243           | 0.662      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp8k@d0         | 1,119    | 1,202         | 0.932      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp16k@d0        | 840      | 921           | 0.913      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp32k@d0        | 555      | 610           | 0.911      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp512@d16k      | 544      | 613           | 0.888      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp4k@d16k       | 511      | 573           | 0.892      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp2@d16k        | 51.6     | 66.5          | 0.777      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp4@d16k        | 76.6     | 124           | 0.620      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp8@d16k        | 113      | 250           | 0.451      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp16@d16k       | 230      | 301           | 0.762      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp2@d32k        | 27.8     | 38.6          | 0.718      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp4@d32k        | 45.5     | 60.5          | 0.751      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp8@d32k        | 73.4     | 164           | 0.447      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp16@d32k       | 148      | 190           | 0.777      | 2   |
| gemma-3-1b-it         | Q4_K_M | pp512@d0        | 2,846    | 3,135         | 0.908      | 3   |
| gemma-3-1b-it         | Q4_K_M | tg128@d0        | 120      | 122           | 0.986      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp2@d0          | 168      | 216           | 0.781      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp4@d0          | 300      | 427           | 0.703      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp8@d0          | 442      | 840           | 0.526      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp16@d0         | 686      | 1,321         | 0.519      | 3   |
| gemma-3-1b-it         | Q4_K_M | tg64@d4k        | 111      | 119           | 0.937      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp4@d4k         | 271      | 374           | 0.724      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp8k@d0         | 2,716    | 2,967         | 0.915      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp16k@d0        | 2,578    | 2,811         | 0.917      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp32k@d0        | 2,336    | 2,533         | 0.922      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp512@d16k      | 2,235    | 2,475         | 0.903      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp4k@d16k       | 2,282    | 2,467         | 0.925      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp2@d16k        | 142      | 190           | 0.744      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp4@d16k        | 243      | 365           | 0.666      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp8@d16k        | 362      | 658           | 0.550      | 3   |
| gemma-3-1b-it         | Q4_K_M | pp16@d16k       | 501      | 981           | 0.510      | 3   |
| gemma-3-1b-it         | Q4_K_M | tg256@d16k      | 98.0     | 113           | 0.871      | 3   |
| gemma-3-1b-it         | Q4_K_M | pg2048,256@d16k | 649      | 739           | 0.878      | 3   |
| Qwen3.5-0.8B          | Q4_K_M | pp512@d0        | 3,315    | 3,398         | 0.975      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp4@d0          | 393      | 432           | 0.910      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp8@d0          | 537      | 873           | 0.615      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp16@d0         | 794      | 1,337         | 0.594      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp4@d4k         | 349      | 433           | 0.805      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp8k@d0         | 2,874    | 2,924         | 0.983      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp16k@d0        | 2,463    | 2,508         | 0.982      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp512@d16k      | 1,838    | 1,910         | 0.962      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp4k@d16k       | 1,813    | 1,825         | 0.993      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp2@d16k        | 180      | 209           | 0.861      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp4@d16k        | 262      | 370           | 0.709      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp8@d16k        | 318      | 640           | 0.497      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp16@d16k       | 490      | 851           | 0.576      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | tg256@d16k      | 113      | 115           | 0.982      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pg2048,256@d16k | 668      | 674           | 0.991      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp2@d32k        | 147      | 176           | 0.831      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp4@d32k        | 194      | 307           | 0.633      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp8@d32k        | 207      | 498           | 0.416      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp16@d32k       | 356      | 623           | 0.572      | 4   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp512@d0        | 2,292    | 2,494         | 0.919      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | tg128@d0        | 136      | 139           | 0.973      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp4@d0          | 368      | 479           | 0.769      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp8@d0          | 369      | 923           | 0.400      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp16@d0         | 794      | 1,281         | 0.619      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | tg64@d4k        | 121      | 124           | 0.975      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp4@d4k         | 270      | 381           | 0.709      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp8k@d0         | 1,620    | 1,842         | 0.879      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp16k@d0        | 1,226    | 1,433         | 0.856      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp32k@d0        | 815      | 985           | 0.828      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp512@d16k      | 803      | 974           | 0.825      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp4k@d16k       | 756      | 916           | 0.825      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp2@d16k        | 123      | 163           | 0.754      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp4@d16k        | 152      | 277           | 0.550      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp8@d16k        | 216      | 399           | 0.541      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp16@d16k       | 415      | 469           | 0.885      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | tg256@d16k      | 84.0     | 90.9          | 0.925      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pg2048,256@d16k | 397      | 452           | 0.877      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp512@d32k      | 480      | 600           | 0.801      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp4k@d32k       | 463      | 577           | 0.803      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp2@d32k        | 70.2     | 123           | 0.572      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp4@d32k        | 96.4     | 204           | 0.472      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp8@d32k        | 150      | 266           | 0.565      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp16@d32k       | 281      | 295           | 0.953      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | tg256@d32k      | 59.3     | 66.9          | 0.886      | 5   |
| Llama-3.2-1B-Instruct | Q4_K_M | pg2048,256@d32k | 262      | 311           | 0.842      | 5   |
| Llama-3.2-1B-Instruct | Q8_0   | pp512@d0        | 2,290    | 2,595         | 0.883      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | tg128@d0        | 91.9     | 94.4          | 0.973      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp2@d0          | 130      | 181           | 0.720      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp4@d0          | 259      | 356           | 0.729      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp8@d0          | 484      | 690           | 0.701      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp16@d0         | 838      | 1,236         | 0.679      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | tg64@d4k        | 84.9     | 87.2          | 0.974      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp4@d4k         | 207      | 297           | 0.695      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp8k@d0         | 1,615    | 1,899         | 0.851      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp16k@d0        | 1,221    | 1,468         | 0.832      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp32k@d0        | 814      | 1,002         | 0.813      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp512@d16k      | 803      | 989           | 0.812      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp4k@d16k       | 755      | 930           | 0.812      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp2@d16k        | 78.8     | 128           | 0.614      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp4@d16k        | 130      | 230           | 0.564      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp8@d16k        | 251      | 347           | 0.722      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp16@d16k       | 426      | 460           | 0.926      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | tg256@d16k      | 64.7     | 69.3          | 0.934      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pg2048,256@d16k | 341      | 387           | 0.881      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp512@d32k      | 481      | 606           | 0.794      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp4k@d32k       | 462      | 583           | 0.793      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp2@d32k        | 52.4     | 102           | 0.515      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp4@d32k        | 86.7     | 177           | 0.489      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp8@d32k        | 170      | 242           | 0.702      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pp16@d32k       | 285      | 292           | 0.977      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | tg256@d32k      | 48.2     | 54.2          | 0.889      | 6   |
| Llama-3.2-1B-Instruct | Q8_0   | pg2048,256@d32k | 235      | 280           | 0.841      | 6   |

## Winning (infr/llama >= 1.0)

| Model                 | Quant  | Shape           | infr t/s | llama.cpp t/s | infr/llama | Run |
| --------------------- | ------ | --------------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B            | Q4_K_M | tg128@d0        | 199      | 194           | 1.025      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp2@d0          | 420      | 348           | 1.207      | 1   |
| Qwen3-0.6B            | Q4_K_M | tg64@d4k        | 118      | 113           | 1.044      | 1   |
| Qwen3-0.6B            | Q4_K_M | tg256@d16k      | 52.3     | 43.5          | 1.200      | 1   |
| Qwen3-0.6B            | Q4_K_M | pg2048,256@d16k | 273      | 246           | 1.108      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp512@d32k      | 364      | 352           | 1.034      | 1   |
| Qwen3-0.6B            | Q4_K_M | pp4k@d32k       | 351      | 330           | 1.063      | 1   |
| Qwen3-0.6B            | Q4_K_M | tg256@d32k      | 30.0     | 21.9          | 1.369      | 1   |
| Qwen3-0.6B            | Q4_K_M | pg2048,256@d32k | 160      | 125           | 1.279      | 1   |
| Qwen3-1.7B            | Q4_K_M | tg128@d0        | 101      | 97.8          | 1.031      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp2@d0          | 214      | 178           | 1.203      | 2   |
| Qwen3-1.7B            | Q4_K_M | tg64@d4k        | 76.0     | 73.2          | 1.038      | 2   |
| Qwen3-1.7B            | Q4_K_M | tg256@d16k      | 41.1     | 35.4          | 1.160      | 2   |
| Qwen3-1.7B            | Q4_K_M | pg2048,256@d16k | 217      | 200           | 1.084      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp512@d32k      | 317      | 314           | 1.009      | 2   |
| Qwen3-1.7B            | Q4_K_M | pp4k@d32k       | 308      | 291           | 1.056      | 2   |
| Qwen3-1.7B            | Q4_K_M | tg256@d32k      | 25.9     | 19.6          | 1.323      | 2   |
| Qwen3-1.7B            | Q4_K_M | pg2048,256@d32k | 139      | 119           | 1.168      | 2   |
| Qwen3.5-0.8B          | Q4_K_M | tg128@d0        | 158      | 149           | 1.063      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp2@d0          | 232      | 231           | 1.005      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | tg64@d4k        | 145      | 141           | 1.027      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp32k@d0        | 1,920    | 1,902         | 1.009      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp512@d32k      | 1,275    | 1,215         | 1.049      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pp4k@d32k       | 1,272    | 1,192         | 1.067      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | tg256@d32k      | 87.9     | 83.1          | 1.058      | 4   |
| Qwen3.5-0.8B          | Q4_K_M | pg2048,256@d32k | 503      | 469           | 1.072      | 4   |
| Llama-3.2-1B-Instruct | Q4_K_M | pp2@d0          | 322      | 256           | 1.260      | 5   |

How to reproduce a sweep, and the methodology a comparison has to respect, is
[`../results.md`](../results.md); the depth cells are discussed in
[`../benchmarking.md`](../benchmarking.md).

### Runs

- **Run 1 — 2026-12-30 04:11:25–05:19:43 UTC, `standard`, Qwen3-0.6B `Q4_K_M`.**
  - infr: `50733b6b-dirty` (v0.12.0); the `-dirty` is `git status --porcelain`
    showing 1 untracked unrelated file (`docs/code-review.md`), with no tracked
    modifications relative to `50733b6bc`; release binary sha256
    `7c97b923cf2bbd93bd14db84ef4541a68ecb5cc8b62d39e0f7c2335616c95af8`; ubatch
    not recorded, KV not recorded.
  - llama.cpp: `ggml-org/llama.cpp` 1.2.0 at `build_commit` `7b923e60a` (build
    13368, AppleClang 21.0.0.21000401), packaged by Homebrew as `llama-bench`
    (sha256 `68e4b9dd708dfd4ec2c2800e828c4312494cf1c85b6e38ef0e44211620eb968e`);
    Homebrew loads Metal from its separate `ggml 1.3.0` package
    (`libggml-metal.so`); the tool's recorded `fork`
    `https://github.com/Homebrew/brew` and `checkout` `32a8866f7` are Homebrew's
    own repository, not llama.cpp's; `Release`, ubatch 512, KV f16/f16.
  - Device: infr Metal (name `Apple M3 Pro`, index, vendor, driver not
    recorded); llama.cpp `gpu_info` `Apple M3 Pro`, backends `BLAS,MTL`,
    `cpu_info` `Accelerate, Apple M3 Pro`.
  - Host: macOS 26.7.1 (Darwin 25.6.0), CPU `Apple M3 Pro`, RAM 18.0 GiB
    (19327352832 B), label `Apple M3 Pro (18 GB)`.
  - Command:
    `infr compare --standard --format md --config /dev/null --dev MTL0 --llama-bench llama-bench --llama-build-type Release --host-label "Apple M3 Pro (18 GB)" unsloth/Qwen3-0.6B-GGUF:Q4_K_M`
  - Arm order: ABBA, reps `-r 3` (2 rounds per cell); warm-up rule: leading reps
    up to 1 s of timed work, first rep at depth.
  - Settings: ubatch tool-default, threads tool-default, config `/dev/null`,
    tuning hash and match not recorded, `--set` none, `INFR_TUNE` none.
  - `gatr perf`: not recorded; load: start 6.55, end 0.59, range 0.59–6.55
    (1-minute load).
  - Rep pauses: not recorded (`--rep-pause-ms` not passed). Cells at depth:
    llama-bench restores its saved state before each rep with no shader work,
    and infr's reps did not pause (the restore is read on Vulkan only), so on a
    card that clocks down a ratio may flatter infr. (#199)
  - Models: `Qwen3-0.6B Q4_K_M` (`unsloth/Qwen3-0.6B-GGUF` revision
    `50968a4468ef4233ed78cd7c3de230dd1d61a56b`, trained context 40960).
  - Not run: `Q2_K` and `Q3_K` with `kernels.metal.kquant_native` on and off;
    larger models that do not fit the 18 GB unified memory; other standard model
    files (`Qwen3-8B` `Q4_K_M`, `ERNIE-4.5-0.3B-PT` `F16`, optional
    `Qwen3-30B-A3B` and `Qwen3.6-35B-A3B`); optional `pg8192,512@d16k`.

- **Run 2 — 2026-12-30 05:19:43–06:47:56 UTC, `standard`, Qwen3-1.7B `Q4_K_M`.**
  - infr: `50733b6b-dirty` (v0.12.0); the `-dirty` is `git status --porcelain`
    showing 1 untracked unrelated file (`docs/code-review.md`), with no tracked
    modifications relative to `50733b6bc`; release binary sha256
    `7c97b923cf2bbd93bd14db84ef4541a68ecb5cc8b62d39e0f7c2335616c95af8`; ubatch
    not recorded, KV not recorded.
  - llama.cpp: `ggml-org/llama.cpp` 1.2.0 at `build_commit` `7b923e60a` (build
    13368, AppleClang 21.0.0.21000401), packaged by Homebrew as `llama-bench`
    (sha256 `68e4b9dd708dfd4ec2c2800e828c4312494cf1c85b6e38ef0e44211620eb968e`);
    Homebrew loads Metal from its separate `ggml 1.3.0` package
    (`libggml-metal.so`); the tool's recorded `fork`
    `https://github.com/Homebrew/brew` and `checkout` `32a8866f7` are Homebrew's
    own repository, not llama.cpp's; `Release`, ubatch 512, KV f16/f16.
  - Device: infr Metal (name `Apple M3 Pro`, index, vendor, driver not
    recorded); llama.cpp `gpu_info` `Apple M3 Pro`, backends `BLAS,MTL`,
    `cpu_info` `Accelerate, Apple M3 Pro`.
  - Host: macOS 26.7.1 (Darwin 25.6.0), CPU `Apple M3 Pro`, RAM 18.0 GiB
    (19327352832 B), label `Apple M3 Pro (18 GB)`.
  - Command:
    `infr compare --standard --format md --config /dev/null --dev MTL0 --llama-bench llama-bench --llama-build-type Release --host-label "Apple M3 Pro (18 GB)" unsloth/Qwen3-1.7B-GGUF:Q4_K_M`
  - Arm order: ABBA, reps `-r 3` (2 rounds per cell); warm-up rule: leading reps
    up to 1 s of timed work, first rep at depth.
  - Settings: ubatch tool-default, threads tool-default, config `/dev/null`,
    tuning hash and match not recorded, `--set` none, `INFR_TUNE` none.
  - `gatr perf`: not recorded; load: start 0.59, end 0.34, range 0.16–2.63
    (1-minute load).
  - Rep pauses: not recorded (`--rep-pause-ms` not passed). Cells at depth:
    llama-bench restores its saved state before each rep with no shader work,
    and infr's reps did not pause (the restore is read on Vulkan only), so on a
    card that clocks down a ratio may flatter infr. (#199)
  - Models: `Qwen3-1.7B Q4_K_M` (`unsloth/Qwen3-1.7B-GGUF` revision
    `d7f544eead698dbd1f15126ef60b45a1e1933222`, trained context 40960).

- **Run 3 — 2026-12-30 06:47:56–07:07:35 UTC, `standard`, gemma-3-1b-it
  `Q4_K_M`.**
  - infr: `50733b6b-dirty` (v0.12.0); the `-dirty` is `git status --porcelain`
    showing 1 untracked unrelated file (`docs/code-review.md`), with no tracked
    modifications relative to `50733b6bc`; release binary sha256
    `7c97b923cf2bbd93bd14db84ef4541a68ecb5cc8b62d39e0f7c2335616c95af8`; ubatch
    not recorded, KV not recorded.
  - llama.cpp: `ggml-org/llama.cpp` 1.2.0 at `build_commit` `7b923e60a` (build
    13368, AppleClang 21.0.0.21000401), packaged by Homebrew as `llama-bench`
    (sha256 `68e4b9dd708dfd4ec2c2800e828c4312494cf1c85b6e38ef0e44211620eb968e`);
    Homebrew loads Metal from its separate `ggml 1.3.0` package
    (`libggml-metal.so`); the tool's recorded `fork`
    `https://github.com/Homebrew/brew` and `checkout` `32a8866f7` are Homebrew's
    own repository, not llama.cpp's; `Release`, ubatch 512, KV f16/f16.
  - Device: infr Metal (name `Apple M3 Pro`, index, vendor, driver not
    recorded); llama.cpp `gpu_info` `Apple M3 Pro`, backends `BLAS,MTL`,
    `cpu_info` `Accelerate, Apple M3 Pro`.
  - Host: macOS 26.7.1 (Darwin 25.6.0), CPU `Apple M3 Pro`, RAM 18.0 GiB
    (19327352832 B), label `Apple M3 Pro (18 GB)`.
  - Command:
    `infr compare --standard --format md --config /dev/null --dev MTL0 --llama-bench llama-bench --llama-build-type Release --host-label "Apple M3 Pro (18 GB)" unsloth/gemma-3-1b-it-GGUF:Q4_K_M`
  - Arm order: ABBA, reps `-r 3` (2 rounds per cell); warm-up rule: leading reps
    up to 1 s of timed work, first rep at depth.
  - Settings: ubatch tool-default, threads tool-default, config `/dev/null`,
    tuning hash and match not recorded, `--set` none, `INFR_TUNE` none.
  - `gatr perf`: not recorded; load: start 0.34, end 1.28, range 0.34–2.57
    (1-minute load).
  - Rep pauses: not recorded (`--rep-pause-ms` not passed). Cells at depth:
    llama-bench restores its saved state before each rep with no shader work,
    and infr's reps did not pause (the restore is read on Vulkan only), so on a
    card that clocks down a ratio may flatter infr. (#199)
  - Models: `gemma-3-1b-it Q4_K_M` (`unsloth/gemma-3-1b-it-GGUF` revision
    `f0b45be0aac41bd6a100a4b5734cad5f67255bfb`, trained context 32768).
  - Not run: `pp512@d32k`, `pp4k@d32k`, `pp2@d32k`, `pp4@d32k`, `pp8@d32k`,
    `pp16@d32k`, `tg256@d32k` and `pg2048,256@d32k` (context: trained context
    32768).

- **Run 4 — 2026-12-30 07:07:35–07:55:24 UTC, `standard`, Qwen3.5-0.8B
  `Q4_K_M`.**
  - infr: `50733b6b-dirty` (v0.12.0); the `-dirty` is `git status --porcelain`
    showing 1 untracked unrelated file (`docs/code-review.md`), with no tracked
    modifications relative to `50733b6bc`; release binary sha256
    `7c97b923cf2bbd93bd14db84ef4541a68ecb5cc8b62d39e0f7c2335616c95af8`; ubatch
    not recorded, KV not recorded.
  - llama.cpp: `ggml-org/llama.cpp` 1.2.0 at `build_commit` `7b923e60a` (build
    13368, AppleClang 21.0.0.21000401), packaged by Homebrew as `llama-bench`
    (sha256 `68e4b9dd708dfd4ec2c2800e828c4312494cf1c85b6e38ef0e44211620eb968e`);
    Homebrew loads Metal from its separate `ggml 1.3.0` package
    (`libggml-metal.so`); the tool's recorded `fork`
    `https://github.com/Homebrew/brew` and `checkout` `32a8866f7` are Homebrew's
    own repository, not llama.cpp's; `Release`, ubatch 512, KV f16/f16.
  - Device: infr Metal (name `Apple M3 Pro`, index, vendor, driver not
    recorded); llama.cpp `gpu_info` `Apple M3 Pro`, backends `BLAS,MTL`,
    `cpu_info` `Accelerate, Apple M3 Pro`.
  - Host: macOS 26.7.1 (Darwin 25.6.0), CPU `Apple M3 Pro`, RAM 18.0 GiB
    (19327352832 B), label `Apple M3 Pro (18 GB)`.
  - Command:
    `infr compare --standard --format md --config /dev/null --dev MTL0 --llama-bench llama-bench --llama-build-type Release --host-label "Apple M3 Pro (18 GB)" unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M`
  - Arm order: ABBA, reps `-r 3` (2 rounds per cell); warm-up rule: leading reps
    up to 1 s of timed work, first rep at depth.
  - Settings: ubatch tool-default, threads tool-default, config `/dev/null`,
    tuning hash and match not recorded, `--set` none, `INFR_TUNE` none.
  - `gatr perf`: not recorded; load: start 1.28, end 0.64, range 0.48–2.71
    (1-minute load).
  - Rep pauses: not recorded (`--rep-pause-ms` not passed). Cells at depth:
    llama-bench restores its saved state before each rep with no shader work,
    and infr's reps did not pause (the restore is read on Vulkan only), so on a
    card that clocks down a ratio may flatter infr. (#199)
  - Models: `Qwen3.5-0.8B Q4_K_M` (`unsloth/Qwen3.5-0.8B-GGUF` revision
    `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0`, trained context 262144).

- **Run 5 — 2026-12-30 07:55:24–08:49:50 UTC, `standard`, Llama-3.2-1B-Instruct
  `Q4_K_M`.**
  - infr: `50733b6b-dirty` (v0.12.0); the `-dirty` is `git status --porcelain`
    showing 1 untracked unrelated file (`docs/code-review.md`), with no tracked
    modifications relative to `50733b6bc`; release binary sha256
    `7c97b923cf2bbd93bd14db84ef4541a68ecb5cc8b62d39e0f7c2335616c95af8`; ubatch
    not recorded, KV not recorded.
  - llama.cpp: `ggml-org/llama.cpp` 1.2.0 at `build_commit` `7b923e60a` (build
    13368, AppleClang 21.0.0.21000401), packaged by Homebrew as `llama-bench`
    (sha256 `68e4b9dd708dfd4ec2c2800e828c4312494cf1c85b6e38ef0e44211620eb968e`);
    Homebrew loads Metal from its separate `ggml 1.3.0` package
    (`libggml-metal.so`); the tool's recorded `fork`
    `https://github.com/Homebrew/brew` and `checkout` `32a8866f7` are Homebrew's
    own repository, not llama.cpp's; `Release`, ubatch 512, KV f16/f16.
  - Device: infr Metal (name `Apple M3 Pro`, index, vendor, driver not
    recorded); llama.cpp `gpu_info` `Apple M3 Pro`, backends `BLAS,MTL`,
    `cpu_info` `Accelerate, Apple M3 Pro`.
  - Host: macOS 26.7.1 (Darwin 25.6.0), CPU `Apple M3 Pro`, RAM 18.0 GiB
    (19327352832 B), label `Apple M3 Pro (18 GB)`.
  - Command:
    `infr compare --standard --format md --config /dev/null --dev MTL0 --llama-bench llama-bench --llama-build-type Release --host-label "Apple M3 Pro (18 GB)" unsloth/Llama-3.2-1B-Instruct-GGUF:Q4_K_M`
  - Arm order: ABBA, reps `-r 3` (2 rounds per cell); warm-up rule: leading reps
    up to 1 s of timed work, first rep at depth.
  - Settings: ubatch tool-default, threads tool-default, config `/dev/null`,
    tuning hash and match not recorded, `--set` none, `INFR_TUNE` none.
  - `gatr perf`: not recorded; load: start 0.64, end 0.72, range 0.53–1.81
    (1-minute load).
  - Rep pauses: not recorded (`--rep-pause-ms` not passed). Cells at depth:
    llama-bench restores its saved state before each rep with no shader work,
    and infr's reps did not pause (the restore is read on Vulkan only), so on a
    card that clocks down a ratio may flatter infr. (#199)
  - Models: `Llama-3.2-1B-Instruct Q4_K_M` (`unsloth/Llama-3.2-1B-Instruct-GGUF`
    revision `b69aef112e9f895e6f98d7ae0949f72ff09aa401`, trained context
    131072).

- **Run 6 — 2026-12-30 08:49:50–09:44:56 UTC, `standard`, Llama-3.2-1B-Instruct
  `Q8_0`.**
  - infr: `50733b6b-dirty` (v0.12.0); the `-dirty` is `git status --porcelain`
    showing 1 untracked unrelated file (`docs/code-review.md`), with no tracked
    modifications relative to `50733b6bc`; release binary sha256
    `7c97b923cf2bbd93bd14db84ef4541a68ecb5cc8b62d39e0f7c2335616c95af8`; ubatch
    not recorded, KV not recorded.
  - llama.cpp: `ggml-org/llama.cpp` 1.2.0 at `build_commit` `7b923e60a` (build
    13368, AppleClang 21.0.0.21000401), packaged by Homebrew as `llama-bench`
    (sha256 `68e4b9dd708dfd4ec2c2800e828c4312494cf1c85b6e38ef0e44211620eb968e`);
    Homebrew loads Metal from its separate `ggml 1.3.0` package
    (`libggml-metal.so`); the tool's recorded `fork`
    `https://github.com/Homebrew/brew` and `checkout` `32a8866f7` are Homebrew's
    own repository, not llama.cpp's; `Release`, ubatch 512, KV f16/f16.
  - Device: infr Metal (name `Apple M3 Pro`, index, vendor, driver not
    recorded); llama.cpp `gpu_info` `Apple M3 Pro`, backends `BLAS,MTL`,
    `cpu_info` `Accelerate, Apple M3 Pro`.
  - Host: macOS 26.7.1 (Darwin 25.6.0), CPU `Apple M3 Pro`, RAM 18.0 GiB
    (19327352832 B), label `Apple M3 Pro (18 GB)`.
  - Command:
    `infr compare --standard --format md --config /dev/null --dev MTL0 --llama-bench llama-bench --llama-build-type Release --host-label "Apple M3 Pro (18 GB)" unsloth/Llama-3.2-1B-Instruct-GGUF:Q8_0`
  - Arm order: ABBA, reps `-r 3` (2 rounds per cell); warm-up rule: leading reps
    up to 1 s of timed work, first rep at depth.
  - Settings: ubatch tool-default, threads tool-default, config `/dev/null`,
    tuning hash and match not recorded, `--set` none, `INFR_TUNE` none.
  - `gatr perf`: not recorded; load: start 0.72, end 1.02, range 0.35–2.44
    (1-minute load).
  - Rep pauses: not recorded (`--rep-pause-ms` not passed). Cells at depth:
    llama-bench restores its saved state before each rep with no shader work,
    and infr's reps did not pause (the restore is read on Vulkan only), so on a
    card that clocks down a ratio may flatter infr. (#199)
  - Models: `Llama-3.2-1B-Instruct Q8_0` (`unsloth/Llama-3.2-1B-Instruct-GGUF`
    revision `b69aef112e9f895e6f98d7ae0949f72ff09aa401`, trained context
    131072).
