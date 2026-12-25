# Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU) — Mesa RADV

| Row                  | Value                                                                                                                                                     |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Raphael iGPU, RDNA2, 2 CUs                                                                                                                                |
| Device memory        | carve-out 2048 MiB (`amdgpu` reports `VRAM RAM=2048M`); device-local heap size not recorded                                                               |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB                                                              |
| Driver               | Mesa RADV, 26.3.2 on 2026-12-20 (`vulkaninfo --summary`); 26.3.1 installed on 2026-12-07; the version of each entry below is in the entry or not recorded |
| OS                   | Linux (Arch), kernel `7.3.9-arch1-1` (2026-12-20; `7.3.8-arch1-1` on 2026-12-17; `7.3.7-arch1-1` on 2026-12-07)                                           |
| Owner                | the 9950X3D PC, Linux                                                                                                                                     |
| Last full sweep      | partial (`Qwen3-0.6B` shallow + `@d16k`, `Qwen3-1.7B` shallow), 2026-12-17 at `d05d32ad` (release); llama.cpp `1579b02545` (`-ngl 99 -fa 1`)              |

## Lagging (infr/llama < 1.0)

| Model      | Quant  | Shape      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ---------- | ------ | ---------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B | Q4_K_M | pp512@d0   | 622      | 640           | 0.97       | 1   |
| Qwen3-0.6B | Q4_K_M | pp4@d4k    | 64       | 92            | 0.69       | 1   |
| Qwen3-0.6B | Q4_K_M | pp512@d16k | 61       | 79            | 0.77       | 1   |
| Qwen3-1.7B | Q4_K_M | pp512@d0   | 243      | 251           | 0.97       | 1   |
| Qwen3-1.7B | Q4_K_M | pp4@d4k    | 46       | 49            | 0.94       | 1   |

## Winning (infr/llama >= 1.0)

| Model      | Quant  | Shape      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ---------- | ------ | ---------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B | Q4_K_M | tg128@d0   | 85       | 67            | 1.27       | 1   |
| Qwen3-0.6B | Q4_K_M | pp2@d0     | 203      | 119           | 1.71       | 1   |
| Qwen3-0.6B | Q4_K_M | pp4@d0     | 285      | 165           | 1.72       | 1   |
| Qwen3-0.6B | Q4_K_M | pp8@d0     | 355      | 202           | 1.76       | 1   |
| Qwen3-0.6B | Q4_K_M | pp16@d0    | 281      | 282           | 1.00       | 1   |
| Qwen3-0.6B | Q4_K_M | tg64@d4k   | 43       | 41            | 1.04       | 1   |
| Qwen3-0.6B | Q4_K_M | tg128@d16k | 18       | 17            | 1.05       | 1   |
| Qwen3-1.7B | Q4_K_M | tg128@d0   | 34       | 30            | 1.14       | 1   |
| Qwen3-1.7B | Q4_K_M | tg64@d4k   | 24       | 23            | 1.04       | 1   |

The cells still owed:
[`tunable-shape-cells-behind`](../../backlog/tunable-shape-cells-behind.md).

### Runs

- **Run 1 — 2026-12-17, ABBA sweep, Qwen3-0.6B (shallow + `@d16k`) and
  Qwen3-1.7B (shallow).**
  - infr: release at `d05d32ad`.
  - llama.cpp: `1579b02545`, `/usr/bin/llama-bench` (Arch system Vulkan build,
    `-ngl 99 -fa 1`).
  - Driver: Mesa RADV 26.3.1, `--dev Vulkan1` (Ryzen 9 9950X3D iGPU); kernel
    `7.3.8-arch1-1`.
  - Models: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` and
    `unsloth/Qwen3-1.7B-GGUF:Q4_K_M`.
  - Command: `infr bench <model> --dev Vulkan1 -p P -n N -d D -r 3 --json` vs
    `llama-bench -m <file> -dev Vulkan1 -ngl 99 -fa 1 -p P -n N -d D -r 3 -o json`.
  - Arm order: ABBA (`infr`, `llama-bench`, `llama-bench`, `infr`, 2 rounds per
    arm per cell). Reps: `-r 3` each.
  - Load: under `gatr perf`, 1-minute load 0.28 at start to 0.35 at end.
  - Ubatch: `infr` `ubatch=128` on all cells (`submit_cap=128`, except `66` on
    `pp512@d16k` and `68` on `tg128@d16k`); `llama-bench` `n_ubatch=512`,
    `n_batch=2048`.
  - KV dtype: `kv_k: f16, kv_v: f16` on all cells.
  - Not run: `Qwen3-0.6B` `Q4_K_M` every other required shape (first prompt,
    remaining `@d16k`, `@d32k`), `Qwen3-1.7B` `Q4_K_M` every other required
    shape (`pp2`–`pp16@d0`, first prompt, `@d16k`/`@d32k`), and
    `ERNIE-4.5-0.3B-PT` `F16` every required shape — still owed (not yet
    measured).
