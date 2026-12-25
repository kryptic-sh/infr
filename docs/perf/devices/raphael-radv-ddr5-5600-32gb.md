# Ryzen 5 7600 iGPU (Raphael, RDNA2, DDR5-5600 32 GB) — Mesa RADV

| Row                  | Value                                                                                                                                                                                                            |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Ryzen 5 7600 integrated GPU (Raphael, RDNA2, `RADV RAPHAEL_MENDOCINO`), 2 CUs                                                                                                                                |
| Device memory        | carve-out 512 MiB (`amdgpu` dmesg `VRAM RAM=512M`); Vulkan device-local heap 10.49 GiB (`vulkaninfo` memoryHeaps[1], 11259473920 B, `MEMORY_HEAP_DEVICE_LOCAL_BIT`); the non-device-local heap 5.24 GiB (heap 0) |
| Host                 | Ryzen 5 7600; DDR5, 2 x 16 GB at a configured 5600 MT/s (rated 5600; `dmidecode -t 17`), dual channel, 32 GB                                                                                                     |
| Driver               | Mesa RADV 26.3.1 (`vulkaninfo` driverInfo `Mesa 26.3.1-arch1.3`) since 2026-12-07; each entry below names its version (25.3.5) or says it is not stated                                                          |
| OS                   | Arch Linux, kernel 7.3.7-arch1-1 since 2026-12-07                                                                                                                                                                |
| Owner                | `linux-9060xt-infr` (the Ryzen 5 7600 box)                                                                                                                                                                       |
| Last full sweep      | none yet; Qwen3-1.7B `Q4_K_M` `pp512` and `tg64` at d0, d8192 and d32768 only, 2026-12-01 at `cf9a274b` (Mesa RADV 25.3.5); llama.cpp `db11654`                                                                  |

## Lagging (infr/llama < 1.0)

| Model      | Quant  | Shape      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ---------- | ------ | ---------- | -------- | ------------- | ---------- | --- |
| Qwen3-1.7B | Q4_K_M | pp512@d0   | 219.0    | 233.6         | 0.938      | 1   |
| Qwen3-1.7B | Q4_K_M | tg64@d0    | 21.6     | 23.5          | 0.919      | 1   |
| Qwen3-1.7B | Q4_K_M | pp512@d8k  | 49.7     | 97.4          | 0.510      | 1   |
| Qwen3-1.7B | Q4_K_M | tg64@d8k   | 11.4     | 14.4          | 0.792      | 1   |
| Qwen3-1.7B | Q4_K_M | pp512@d32k | 11.5     | 33.3          | 0.345      | 1   |
| Qwen3-1.7B | Q4_K_M | tg64@d32k  | 4.5      | 6.7           | 0.672      | 1   |

## Winning (infr/llama >= 1.0)

None yet.

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

Reading (the chunk, the d32768 profile and the fill time):
[`../vulkan-long-context.md`](../vulkan-long-context.md), "Attention at depth
against llama.cpp".

### Runs

- **Run 1 — 2026-12-01, attention at depth, Qwen3-1.7B `Q4_K_M` only.** Raw
  file: not recorded. The mean of three alternated rounds' 3-rep averages at d0
  and d8192; one round of one rep per tool at d32768.
  - infr: a release build at `cf9a274b`.
  - llama.cpp: `llama-bench` built with Vulkan at `db11654` (build type not
    recorded); each tool with its own defaults.
  - Driver and device: Mesa RADV 25.3.5, Arch Linux (kernel not recorded),
    `Vulkan1` (the Ryzen 5 7600's iGPU, RDNA2, 2 CUs, no usable cooperative
    matrix).
  - Commands: infr prefill and decode run separately,
    `infr --config <empty file> bench --dev Vulkan1 MODEL -p 512 -n 0 -d D -r 3`
    and
    `infr --config <empty file> bench --dev Vulkan1 MODEL -p 0 -n 64 -d D -r 3`
    (f16 KV; decode on the model's own tokens at this build); llama.cpp,
    `llama-bench -m GGUF -dev Vulkan1 -ngl 99 -p 512 -n 64 -d D -r 3` (f16 KV,
    `-fa` auto). `-r 1` at d32768.
  - Arm order: three alternated rounds at d0 and d8192; one round at d32768.
  - Ubatch: infr 128 rows at every depth (its default on an integrated GPU),
    llama-bench its 512-row default; the submit splitter was armed throughout,
    at 128, 50 to 54 and 16 dispatches a submit at d0, d8192 and d32768.
  - Load: runs serialized by hand, with no `agent-lock` on the box; clocks and
    temperatures were not recorded.
  - The table's ratio is the quotient of the printed means, computed here (the
    raw output was not kept).
  - Not run: `Qwen3-0.6B` `Q4_K_M` every required shape, `Qwen3-1.7B` `Q4_K_M`
    every other required shape, and `ERNIE-4.5-0.3B-PT` `F16` every required
    shape — still owed (not yet measured).
