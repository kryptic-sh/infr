# EXL3 trellis kernels

Vulkan tuning parameters for EXL3 native trellis models (`exl3.*`,
`exl3_dequant.*`, `exl3_mmv.*`). See
[`../kernel-tuning.md`](../kernel-tuning.md) for resolution levels, CLI
inspection, and overrides.

## Overview

The EXL3 trellis kernels (`exl3_dequant`, the trellis to the exact fp16 rotated
weight for the f16 GEMM, and `exl3_mmv`, the decode GEMV over the trellis) take
four parameters, and `exl3.native` chooses whether a model uses them. The native
path runs `exl3_mmv` for one row, `exl3_mmv_mrow` (its multi-row build) for 2 to
`EXL3_MROW_MAX` rows, and `exl3_dequant` for more, followed by the multi-row f16
GEMV up to `GEMV_MROW_M16_ROWS` rows and the f16 GEMM beyond;
`exl3_dequant.tiles`, `exl3_mmv.warps` and `exl3_mmv.split_k` are unmeasured and
no row sets them, while `exl3_mmv.fuse_had` is measured on four devices and
enabled by a built-in row where it wins.

## Native execution and prefill GEMM

### `exl3.native`

- **Type / default:** `bool`, default `true` everywhere.

Keeps an EXL3 model's trellis packed in VRAM and runs it on those kernels, the
rotations around each projection being graph ops. `false` dequantizes every
weight to dense F16 at load, which takes `16 / bits` times the VRAM (a 3 bpw
0.6B model does not fit a 2 GiB card that way). Both routes are held to one
tolerance row. Native is the default because it is closer to the f32 reference
and is about 1.9 times smaller in VRAM for the Qwen3-0.6B test model (the
projections about 5 times; the head and embedding stay F16). Its prefill is
slower than the dense route on the Xe1 and its decode at depth is faster.

**Intel Xe1 measurements.** Measured on the Intel Xe1 (RPL-U, Mesa
26.3.1-arch1.3 ANV), Qwen3-0.6B EXL3 3.0 bpw (the dir model),
`infr bench <model> --dev Vulkan0 <cell> --json --set kernels.vulkan.tune.exl3.native=true|false`,
two ABBA blocks of `-r 2` per cell (native, dense, dense, native; four runs per
arm), under `gatr perf` (load 0.95 at the start, 0.02 at the end); means with
[min to max], `t/s`:

| Cell                        | native (`t/s`)         | dense (`t/s`)          | native/dense |
| --------------------------- | ---------------------- | ---------------------- | ------------ |
| pp512 (`-p 512 -n 0`)       | 297.98 [297.25-298.75] | 380.26 [380.02-380.44] | 0.784        |
| pp2048 (`-p 2048 -n 0`)     | 259.47 [259.18-259.75] | 319.27 [318.42-319.65] | 0.813        |
| pp512 at d4096              | 166.55 [166.48-166.63] | 188.32 [188.21-188.39] | 0.884        |
| pp512 at d16384 (ctx 17408) | 66.51 [66.42-66.59]    | 69.82 [69.81-69.85]    | 0.953        |
| tg128 at d16384             | 6.86 [6.85-6.87]       | 6.75 [6.73-6.75]       | 1.017        |

The gap narrows with depth as attention takes over the time. Where it goes, from
`INFR_PROF_OPS=1` on the same device and model (`-p 512 -n 0 -r 1`, one profiled
graph segment each; profiling slows the run, so these are shares, not `t/s`):
native spends 70.6% of device time in `native_gemm_fma_f16` (29.99 ms, the dense
route's 30.76 ms), 14.7% in `hadamard` (21 dispatches, 297 us each) and 7.6% in
`exl3_dequant_t4` (11 dispatches, 294 us each); dense spends 91.4% in the GEMM.
So the rotations cost about twice the dequantization, and the GEMM itself is not
slower.

**RX 7900 XTX measurements** (2026-12-09, after `18d0cdb9`, so native prefill
takes the f32 fma GEMM; `Vulkan0`, Mesa 26.3.1-arch1.3 RADV NAVI31, the same
model, `infr bench <model> <cell> -r 3 --ctx 20480 --json` with `INFR_TUNE`
setting each arm, under `gatr perf`, the arms interleaved over two rounds; the
best of the two rounds' means, `t/s`). The 1-minute load was 1.29 to 1.67: a
desktop program held one CPU core throughout. `native coopmat` is
`exl3.prefill_coopmat=true`, the route that fails the tolerance row on this
device, shown only for the cost of the fix:

| Cell            | native (`t/s`) | native coopmat (`t/s`) | dense (`t/s`) | native/dense |
| --------------- | -------------- | ---------------------- | ------------- | ------------ |
| pp512           | 7856.6         | 10962.4                | 16357.5       | 0.480        |
| pp2048          | 9480.7         | 13228.2                | 17108.1       | 0.554        |
| pp512 at d4096  | 6452.3         | 8168.7                 | 10958.5       | 0.589        |
| pp512 at d16384 | 3914.6         | 4439.4                 | 5138.8        | 0.762        |
| tg128           | 125.5          | not run                | 243.7         | 0.515        |
| tg128 at d16384 | 99.6           | not run                | 157.8         | 0.631        |

So on a card with cheap bandwidth the native path loses at decode too (the
dispatch count, estimated in
[`internals/model-formats.md`](../internals/model-formats.md), "Decode dispatch
cost"), and its prefill pays the fma GEMM on top of the rotations: the fix costs
0.72x of the coopmat route at pp512, narrowing to 0.88x at d16384. Native stays
the default on every Vulkan device and no tuning row turns `exl3.native` off
(orchestrator, 2026-12-08), even where a card measures it slower; these are the
figures the open work in [`exl3-native-speed`](../backlog/exl3-native-speed.md)
has to win back. Not measured: d32768 (skipped on the Xe1 for its time budget,
as a d16384 cell already takes minutes per run on the iGPU; not run on the RX
7900 XTX), the RX 9060 XT, and the MX550's dense arm (the dense model does not
fit its 2 GiB).

### `exl3.prefill_coopmat`

- **Type / default:** `bool`, default `false` everywhere.

Lets the native path's linear past `EXL3_MROW_MAX` rows take the f16
cooperative-matrix GEMM on a device that has it (`native_gemm_f16`, or
`native_gemm_warp_f16_sk` split along k). The coopmat GEMM rounds the
activations to f16 after the `suh` rotation, which spreads a first token's
massive activation over every lane; off, the linear takes `native_gemm_fma_f16`
(f32 activations, the same f16 `W_hat`), the GEMM a device without f16
cooperative matrices already runs. With `kernels.vulkan.mmq_fallback` off, the
non-coopmat tier is off too and these rows take the per-row GEMV instead,
slower. It reaches only this linear: no other model's GEMM choice changes. On
the RX 7900 XTX (Vulkan0, RADV) with it on, `gpu_seam_tolerance_exl3_qwen3`
fails at prefill position 0 and with it off passes
([`internals/model-formats.md`](../internals/model-formats.md), "On Vulkan").
Its cost in prefill speed on the RX 7900 XTX is the native coopmat column above
(the fma route costs 0.72x of it at pp512, 0.88x at d16384); the RX 9060 XT is
not measured here.

## Trellis dequantization and decode GEMV

### `exl3_dequant.tiles`

- **Type / default:** `{2, 4, 8}`, default `4`.

The 16x16 trellis tiles per workgroup of `exl3_dequant`, one 32-lane fragment
each, so 64, 128 or 256 invocations (the `exl3_dequant_t{2,4,8}` builds).
Unmeasured; the middle build (`4`) is the default.

### `exl3_mmv.warps`

- **Type / default:** `{1, 2, 4}`, default `2`.

The 16-column output strips per workgroup of the decode GEMV, one warp each: the
`exl3_mmv_had_w{1,2,4}` builds when `exl3_mmv.fuse_had` folds the rotations in,
the `exl3_mmv_w{1,2,4}` builds otherwise. Unmeasured; the middle build (`2`) is
the default.

### `exl3_mmv.split_k`

- **Type / default:** `1..=16`, default `4`.

The most k ranges `exl3_mmv` cuts the input into, each its own workgroups; the
count is clamped to the input's 16-row tiles. A fused projection's
`exl3_reduce_had` sums the partial planes (with `1` it is the inverse rotation
alone); when `exl3_mmv.fuse_had` is off or the rotations cannot fold in,
`splitk_reduce` sums them and `1` writes the output directly with no reduce
pass.

### `exl3_mmv.fuse_had`

- **Type / default:** `bool`, default `false`; built-in row
  `radv-rdna3-exl3-fuse-had` sets `true` for discrete RDNA3 under Mesa RADV.

Folds a one-row EXL3 projection's forward and inverse Hadamard rotations into
`exl3_mmv_had_w*` and `exl3_reduce_had` (two dispatches instead of up to four,
bit-identical). Off runs `hadamard`, `exl3_mmv_w*`, `splitk_reduce` (while
`split_k > 1`) and `hadamard` separately.

In the folded kernels each `exl3_mmv_had` workgroup rotates the 128-blocks of
its k range itself, so every workgroup of a split repeats the same rotation (the
price of no extra dispatch and no intermediate write). A range that is not a
whole number of 128-blocks rotates the blocks it overlaps and reads only its own
tiles, so any `exl3_mmv.split_k` stays bit-identical
(`the_rotated_gemv_is_the_four_dispatches_bit_for_bit`). The blocks per
shared-memory pass (`EXL3_HAD_CHUNK` in `exl3_mmv.comp`) is a fixed constant,
not tuned.

**Measurements (2026-12-10).** The fold loses on slow/bandwidth-bound GPUs and
wins on RX 7900 XTX. First measured on office-infr with `gatr perf`, three
builds interleaved (before, fix, fold, fold, fix, before) over two blocks,
`-r 2` each, so four runs per arm per cell; 1-minute load 0.97 at the start,
0.20 at the end. Before is `17cf6224` (ahead of the faster Hadamard), fix is
`47f6a28d` (the faster Hadamard and the wide-block fix), fold is `9a96868c`
(plus the decode fold). Models: Qwen3-0.6B EXL3 3.0 bpw and Ternary-Bonsai-2-2B
PQ2_0 (prism-ml). Means, with [min to max], `t/s`:

| Device                                | Cell                 | before                 | fix                    | fold                   | ratio             |
| ------------------------------------- | -------------------- | ---------------------- | ---------------------- | ---------------------- | ----------------- |
| Xe1 (Vulkan0, RPL-U, Mesa 26.3.1 ANV) | EXL3 pp512           | 292.65 [287.09-297.92] | 322.84 [321.16-326.13] | 324.27 [321.54-326.93] | fix/before 1.103  |
| Xe1                                   | EXL3 tg128           | 16.90 [16.84-16.92]    | 16.99 [16.93-17.14]    | 15.81 [15.74-15.89]    | fold/fix 0.931    |
| Xe1                                   | EXL3 tg128 at d4096  | 12.51 [12.28-12.69]    | 12.47 [12.36-12.70]    | 11.74 [11.29-11.95]    | fold/fix 0.941    |
| Xe1                                   | Bonsai-2 PQ2_0 tg128 | 7.74 [7.21-8.46]       | 7.66 [7.51-7.89]       | 7.72 [7.50-8.28]       | too noisy to read |
| MX550 (Vulkan1, NVIDIA 620.85.02)     | EXL3 pp512           | 777.07 [774.26-782.11] | 831.76 [827.76-835.81] | 831.21 [829.57-833.22] | fix/before 1.070  |
| MX550                                 | EXL3 tg128           | 48.75 [48.54-49.00]    | 48.55 [48.40-48.73]    | 46.50 [46.40-46.67]    | fold/fix 0.958    |
| MX550                                 | Bonsai-2 PQ2_0 tg128 | 7.11 [7.11-7.12]       | 7.11 [7.11-7.12]       | 7.11 [7.11-7.11]       | 1.000             |

Then measured on RX 7900 XTX (`Vulkan0`, Mesa 26.3.1-arch1.3 RADV, 96 CUs) and
Raphael iGPU (`Vulkan1`, Mesa 26.3.1-arch1.3 RADV, 2 CUs) with
`--set kernels.vulkan.tune.exl3_mmv.fuse_had=false|true`, `Qwen3-0.6B-exl3` (3.0
bpw), two ABBA blocks (`false, true, true, false` x 2 = 4 runs per arm per
cell), `-r 3` each, under `gatr perf` (1-minute load 0.51 at the start, 0.44
between the two devices, 0.31 at the end). Means, with [min to max], `t/s`:

| Device                                     | Cell              | `fuse_had=false`          | `fuse_had=true`           | `true/false` |
| ------------------------------------------ | ----------------- | ------------------------- | ------------------------- | ------------ |
| RX 7900 XTX (`Vulkan0`, Mesa 26.3.1 RADV)  | EXL3 tg128        | 124.14 [123.99-124.23]    | 131.71 [131.69-131.75]    | 1.061        |
| RX 7900 XTX                                | EXL3 tg128@d4096  | 117.14 [116.97-117.25]    | 123.83 [123.74-123.96]    | 1.057        |
| RX 7900 XTX                                | EXL3 tg128@d16384 | 98.72 [98.55-98.87]       | 103.30 [103.21-103.40]    | 1.046        |
| RX 7900 XTX                                | EXL3 pp512        | 8637.85 [8586.99-8699.95] | 8643.45 [8619.37-8684.88] | 1.001        |
| Raphael iGPU (`Vulkan1`, Mesa 26.3.1 RADV) | EXL3 tg128        | 8.66 [8.66-8.67]          | 7.62 [7.61-7.62]          | 0.879        |
| Raphael iGPU                               | EXL3 tg128@d4096  | 7.85 [7.85-7.86]          | 6.97 [6.97-6.97]          | 0.888        |

The Xe1's Bonsai-2 ranges overlap and span about 1 `t/s`, so it shows nothing.
The faster Hadamard's first version (`3c7658c2`) had cost Bonsai-2 decode (same
protocol, `t/s`, means [min to max]: Xe1 8.75 [8.75-8.75] to 8.65 [8.65-8.65],
0.989; MX550 7.07 [7.05-7.12] to 7.03 [7.02-7.04], 0.994; the ranges do not
overlap). The decode profile (`INFR_PROF_OPS`, `INFR_SEAM_NO_REPLAY`) showed
`hadamard` going from about 8.5 us to about 24 us per dispatch on the Xe1, which
is what the wide-block fix addresses; it is gone on the MX550 (1.000 above). Xe1
Bonsai-2 decode differs by about 1 `t/s` across sessions (8.75 and 8.71 in other
runs against 7.7 in this table), so compare only within one run.

`hadamard.comp`'s padding-workgroup guards are both tested
(`hadamard_vulkan_is_the_cpu_bits`: the narrow build's by a shape of more chunks
than a grid row holds, the wide build's, one block per workgroup, by 70,001
blocks of 256).

Not measured for `exl3_mmv.fuse_had`: RDNA4 (RX 9060 XT), Windows drivers, Intel
Arc, newer NVIDIA.
