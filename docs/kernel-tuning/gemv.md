# Decode and multi-row GEMVs, norms, and quantization

Vulkan tuning parameters for decode GEMVs, small-batch multi-row GEMVs, RMSNorm,
and int8 activation quantization (`gemv.*`, `gemv_kq_fma.*`, `gemv_f32.*`,
`gemv_rm.*`, `gemv_sg.*`, `gemv_id_sg.*`, `mmv_mw.*`, `mmv_mrow.*`,
`mmv_decode.*`, `rmsnorm.*`, `quant_q8.*`). See
[`../kernel-tuning.md`](../kernel-tuning.md) for resolution levels, CLI
inspection, and overrides.

## Multi-row and RM GEMV selection

### `gemv.variant`

- **Type / default:** `{"reg", "sg", "dbuf", "wg128", "none"}`, default `"reg"`.

Multi-row decode GEMV build tried before the RM path (`"none"` goes straight to
the RM path).

### `gemv_rm.enabled`

- **Type / default:** `bool`, default `true`.

Multi-output-row `Q4_K`/`Q6_K` decode GEMV; `false` keeps one row per workgroup.

### `gemv_rm.rows`

- **Type / default:** `uint` (`0..=u32::MAX`), default `2`.

Output rows per workgroup of the RM GEMV; only `2` and `4` have builds, and any
other value keeps one row per workgroup.

### `gemv_rm.min_out` and `gemv_rm.max_out`

- **Type / default:** `uint` (`0..=usize::MAX`), defaults `2048` (`min_out`) and
  `max` (no ceiling, `max_out`).

Smallest and largest output widths (`out_f`) that take the RM GEMV.

## FP32 and 1-warp K-quant decode GEMVs

### `gemv.kq_fma`

- **Type / default:** `bool`, default `true` where the driver does not report an
  accelerated packed int8 dot (`dot_accelerated = false` in
  `infr tune show --json`), else `false`. Built-in rows turn it on for the
  NVIDIA MX550 (`nvidia-mx550-gemv-kq-fma`) and integrated Intel Xe1 under Mesa
  ANV (`intel-xe-lp-anv-integrated-gemv-kq-fma`).

Turns on the fp32 decode GEMVs written for devices without an accelerated int8
dot: `native_gemv_kq_fma` for `Q4_K`/`Q6_K` (and its multi-row twin for MTP
verify batches), `native_gemv_f32_mo`, and the one-row bf16 reduction GEMV
(`native_gemv_bf16_anyk`). Decode and MTP verify take the K-quant kernels from
one predicate ahead of every int8 route (`kq_fma_choice`), and the kernels' sums
are `precise`, without which the verify twin was one ULP off its decode kernel
on the RX 7900 XTX.

**Forced configurations on `Vulkan0` (RX 7900 XTX, RADV, 2026-11-22 to
2026-11-23).** On the RX 7900 XTX under RADV with `INFR_TUNE=gemv.kq_fma=true`
forced, every model's `gpu_seam_tolerance_*` test passes (only
`gpu_seam_tolerance_float_runs_build_no_int8_kernel` fails at its own guard when
forced together with `attn_split.decode_min_chunk=16`, because the shipped
configuration then builds no int8 kernel under RADV). Results of
`infr tune check` on Qwen3-0.6B `Q4_K_M` on the RX 7900 XTX (RADV):

| Forced                                                     | Verdict | Closest to a bound                                                          | Decode worst KL, `gpu` (Int8) | Decode worst KL, `gpu-float` (Float, bound 8.5e-5) |
| ---------------------------------------------------------- | ------- | --------------------------------------------------------------------------- | ----------------------------- | -------------------------------------------------- |
| nothing                                                    | PASS    | 0.49 of it: `gpu-float` prefill mean KL 3.575e-6 against 7.3e-6             | 4.626e-3                      | 1.602e-5                                           |
| `--set kernels.vulkan.tune.attn_split.decode_min_chunk=16` | PASS    | 0.53 of it: `gpu-float-ub32` decode logit deviation 1.014e-3 against 1.9e-3 | 7.588e-3                      | 1.411e-5                                           |
| `INFR_TUNE=gemv.kq_fma=true`                               | PASS    | 0.57 of it: `gpu-float-ub32` decode logit deviation 1.091e-3 against 1.9e-3 | 1.564e-5                      | 1.564e-5                                           |

With `gemv.kq_fma=true`, the shipped configuration's decode lands at the
int8-free one's distance (its decode GEMVs are then the fp32 ones).

### `gemv_kq_fma.rows` and `gemv_kq_fma.min_wg_per_cu`

- **`gemv_kq_fma.rows`:** `{"auto", "4", "8"}`, default `"auto"`. Pins the
  output rows per workgroup of `native_gemv_kq_fma` and its multi-row MTP-verify
  twin. `auto` takes `8` only where that fills the last pass of k-items at least
  10% better than `4` and leaves `gemv_kq_fma.min_wg_per_cu` workgroups per
  compute unit.
- **`gemv_kq_fma.min_wg_per_cu`:** `0..=256`, default `4`. Fewest 8-row
  workgroups per compute unit `gemv_kq_fma.rows = auto` needs before taking `8`
  rows.

### `gemv_f32.mo_tpo_log2`

- **Type / default:** `{"auto", "0", "1", "2", "3", "4", "5", "6", "7", "8"}`,
  default `"auto"`.

Pins log2 of the threads per output of `native_gemv_f32_mo` (taken under
`gemv.kq_fma`). `auto` takes `6` (64 threads) where a row gives every thread two
vec4s (`in_f / 4 >= 128`), else `5` (32 threads).

### `gemv_f32.mrow` and `gemv_f32.v4`

- **`gemv_f32.mrow`:** `bool`, default `true`. Enables the row-tiled builds
  (several rows per workgroup, `native_gemv_f32_mrow*`) of the f32 GEMV when
  `rows > 1`; `false` keeps single-row dispatches.
- **`gemv_f32.v4`:** `bool`, default `true`. Enables the vec4 K stream of the
  f32 GEMV (`native_gemv_f32_mo`, `native_gemv_f32_v4`, and
  `native_gemv_f32_mrow*_v4`) when `in_f` is a multiple of `4`; `false` falls
  back to scalar K-reads.

### `gemv.kq_warp`

- **Type / default:** `bool`, default `false`; enabled on the NVIDIA MX550
  (`nvidia-mx550-gemv-kq-warp`) and integrated Intel Xe1 under Mesa ANV
  (`intel-xe-lp-anv-integrated-gemv-kq-warp`).

Turns on the 1-warp (32-lane), zero-barrier fp32 `Q4_K`/`Q6_K` decode GEMV
(`native_gemv_kq_warp`) and its bit-identical multi-row MTP verify twin
(`native_gemv_kq_warp_mrow`), taking precedence over `gemv.kq_fma` for
`Q4_K`/`Q6_K` decode and MTP verify while leaving `native_gemv_f32_mo` and
one-row `native_gemv_bf16_anyk` under `gemv.kq_fma`. The rows stay on because
they win decode on these devices (evidence in each row in
`crates/infr-vulkan/src/tuning/table.toml`), at the cost of F32 Linears beside
the int8 ones in Qwen3.5's and gemma-3-1b's decode and the Qwen prefill tail,
which the known-defect entries of
[`qwen35-mixed-decode`](../backlog/qwen35-mixed-decode.md) hold.
`gemv.kq_warp_act = exp_int8` is the experimental int8 alternative, off on every
device.

### `gemv.kq_warp_rows`

- **Type / default:** `{2, 4}`, default `2`.

Selects the number of output rows per workgroup for `native_gemv_kq_warp` and
`native_gemv_kq_warp_mrow`.

### `gemv.kq_warp_act`

- **Type / default:** `{"f32", "exp_int8"}`, default `"f32"` on every device; no
  built-in row selects `"exp_int8"`.

Selects the activation format of the 1-warp GEMV:

- `f32` (default) reads the f32 activations.
- `exp_int8` (**experimental**) reads `quant_q8`'s int8 codes and block scales
  and dots them with dp4a on the same lane geometry (the
  `exp_native_gemv_kq_warp_i8_*` and `exp_native_gemv_kq_warp_mrow_i8_*` builds,
  declared Int8 like the other int8 GEMVs, so a run that is Int8 stays Int8
  through its decode Linears). It needs what the other int8 decode GEMVs need
  (an accelerated int8 dot, `kernels.vulkan.mmv`, `mmv_mw.decode_int8` for the
  format, no `mmv_mw.moe_float` graph) and runs the `f32` build where one is
  missing. Decode and the MTP verify twin share one choice, and agree bit for
  bit row by row in either format. The `Q4_K` min term and the `Q6_K` `-32`
  rebias use the exact integer sum of the lane's codes (one dp4a against ones),
  not the `sact` buffer, so `sact` is not read.

**Experimental status and accuracy/speed measurements (2026-12-21, `f32` CPU
reference, `exp_int8` vs `f32` `kq_warp`):**

- Xe1, gemma3-1b: the TABLE row breaks, prompt 1 decode mean KL `4.1573e-2`
  against the row's `2.7e-2` (top-k cos `0.655` against `0.711`).
- MX550, gemma3-1b: prompt 0 decode `kl_max` against the emulated reference is
  `1.9171e-2`, over the known-defect entry's `max_measured` of `1.6e-2`.
- Both cards: decode KL mean is `1.7x` to `1729x` worse on ERNIE, qwen3-0.6b and
  qwen35-0.8b, while staying inside their TABLE rows.
- Speed: decode is within `-1.3%` to `+1.4%` of `f32`, and the Xe1 `Q6_K` build
  is slower per call (per-call times, achieved bandwidth, and the 128-token
  device time are in [`perf/vulkan-decode.md`](../perf/vulkan-decode.md), "The
  int8 `kq_warp` GEMV is memory-bound on the Xe1 and the MX550"). Decode
  `kq_warp` is memory-bound on both cards: the int8 build reads the same weight
  bytes, and its `quant_q8` pass cancels the per-call gain. The parameter stays
  for hardware where `kq_warp` is compute-bound.
- Shadow gate against its own emulation (Xe1, gemma3-1b `gpu`, decode,
  `gpu_seam_tolerance_gemma3` with `INFR_TOL_REFCACHE=on`): `exp_int8` decode is
  pure int8 (`mixed=false` on all three prompts). Prompts 0 and 2 pass (p0
  `kl_max` `8.8717e-3` vs `1.2709e-2`, `kl_mean` `3.1283e-3` vs `4.3633e-3`; p2
  `kl_max` `4.1682e-3` vs `1.0000e-2`, `kl_mean` `3.1239e-4` vs `2.0000e-3`).
  Prompt 1 fails on `kl_mean`, `2.3440e-2` vs `1.6934e-2` (emulated offset
  `6.7736e-3`, a sixth of `4.1573e-2`), while `kl_max` `1.2738e-1` is inside
  `2.0821e-1`. The default `f32` arm is mixed (`mixed=true`, F32 `kq_warp` with
  int8 `native_mmv_mrow_*`) and fails prompt 1 shadow on `kl_mean` (`9.6546e-3`
  vs `3.7666e-3`, and on `c04bf9276` on 2026-12-26 still over `kl_mean` bound at
  `5.9520e-3` with no `kl_max` row over limit) and `kl_max` (`3.6062e-2` at pos
  53 vs row limit `3.2494e-2` / shadow bound `1.7367e-2`), the known gemma3
  prompt-1 sensitivity
  ([`shadow-gate-findings`](../backlog/shadow-gate-findings.md)). Emulation does
  not model the `exp_` kernels' own lane order
  ([`per-kernel-int8-cases`](../backlog/per-kernel-int8-cases.md)). Planned
  work: [`experimental-int8-kq-warp`](../backlog/experimental-int8-kq-warp.md).

## Float and BF16 decode GEMVs

### `gemv.bf16_dot`

- **Type / default:** `bool`, default `false`.

Opt-in native bfloat16 dot-product BF16 decode/multi-row GEMV
(`native_bf16_dot`, `native_bf16_dot_res`, `native_mrow_bf16_dot`, built from
`native_gemv_bf16.comp -DUSE_BF16_DOT`), gated on
`caps.f16 && caps.bf16 && caps.bf16_dot`. Takes precedence over
`gemv.subgroup_rotate` when both are enabled.

**Discrete Intel Xe1 measurement (Arc A770, Mesa 26.2.4 ANV, `#208`,
`@netkid4ever` ABBA):** on `Qwen3-0.6B-BF16`, `gemv.bf16_dot = true` regressed
decode `tg128@d0` `200.7 -> 165.3 t/s` (`-17.6%`) with `pp512@d0` flat (`0.0%`),
so it is kept `false` on discrete Xe1.

### `gemv.subgroup_rotate`

- **Type / default:** `bool`, default `false`.

Opt-in `VK_KHR_shader_subgroup_rotate` butterfly reduction for the BF16
decode/multi-row GEMV (`native_bf16_sgrot`, `native_bf16_sgrot_res`,
`native_mrow_bf16_sgrot`, built from `native_gemv_bf16.comp -DUSE_SGROT`), gated
on `caps.subgroup_rotate`. Overridden by `gemv.bf16_dot` when both are enabled.

**Discrete Intel Xe1 measurement (Arc A770, Mesa 26.2.4 ANV, `#208`, `3b96386`,
`@netkid4ever` ABBA):** `gemv.subgroup_rotate = true` was neutral (`Qwen3-1.7B`
`tg128`: `162.0` vs `162.0 t/s`; `gemma-4-E4B-it` `tg128`: `59.1` vs
`58.9 t/s`), so it stays `false`.

### `gemv.f16_rows`

- **Type / default:** `{"1", "2", "4"}`, default `"1"` (the geometry of the BF16
  builds).

Output rows one workgroup owns in the F16 builds of `native_gemv_bf16.comp`
(`native_f16`, `native_f16_res`, `native_mrow_f16`, built with `-DFMT_F16`; `2`
and `4` take the `_rm2` and `_rm4` builds, `-DNR`). F16 decode and `m=2..8` take
these builds when `in_f` is a multiple of 32; `m=9..16` takes
`native_mrow_f16_m16`, which always owns one output row per workgroup and
ignores this parameter. No speed has been measured for `2` or `4`.

### `gemv.coopvec`

- **Type / default:** `bool`, default `false`.

Opt-in `VK_NV_cooperative_vector` F16 decode (`m = 1`) GEMV
(`native_f16_coopvec`, `native_f16_coopvec_res`, built from
`native_gemv_f16_coopvec.comp`, `M = 16, K = 32`), gated on
`caps.f16 && caps.coopvec_f16_f32`, `in_f % 32 == 0 && out_f % 16 == 0`, and
64-byte BDA alignment (unsupported shapes fall through cleanly to
`native_gemv_f16_anyk` / `native_gemv_f16_anyk_res`). `caps.coopvec_f16_f32`
(`cvecf16:y` on the startup banner) means the device lists an F16-input /
F16-matrix / F32-result entry in
`vkGetPhysicalDeviceCooperativeVectorPropertiesNV` and has the
`vulkanMemoryModel` feature, beyond the `cooperativeVector` feature bit
(`cvec:y`). Activations are rounded to f16 on the way in, after an exact
power-of-two scale per 32-element block whose largest magnitude is past 32768,
so a loud one stays finite.

The same switch selects `Q8_0` and `Q4_K` builds (`native_coopvec_q8_0`,
`native_coopvec_q4k`) on a device that lists the INT8-input / INT32-result
combination. Builds for a raw INT8 and a raw FP8 matrix exist with no route: no
weight is stored that way. No parity test runs a quantized build.

**Caveats (shared with [`moe.coopvec`](moe.md#moecoopvec)):** each invocation
points `coopVecMatMulNV` at its own 16-row matrix tile with `RowMajor` layout,
not one shared matrix in `InferencingOptimal` layout (which needs a
`vkConvertCooperativeVectorMatrixNV` repack at load), so measure that layout too
before concluding coopvec does not pay. `probe_coopvec_combos` and the
`caps.coopvec_f16_f32` gate have only run their extension-absent path. RADV does
not list `VK_NV_cooperative_vector` (Mesa 26.1.4 in default and driconf modes;
Mesa 26.3.3 on the RX 7900 XTX and Raphael, `vulkaninfo`), so AMD under RADV
cannot run it.

## Subgroup decode GEMVs (`gemv_sg.*`, `gemv_id_sg.*`)

### `gemv_sg.*`

- **`gemv_sg.enabled`:** `bool`, default `true`. Turns on the dense subgroup
  decode GEMV for `Q6_K` projections in its band (`false` also turns off
  `gemv_id_sg`).
- **`gemv_sg.rows`:** `uint` (`0..=u32::MAX`), default `2`. Output rows per
  workgroup of the dense subgroup GEMV (`2`, `4`, or `8` are taken; any other
  value keeps the tree kernel).
- **`gemv_sg.width`:** `{8, 16, 32, 64}`, default is the width `device.sg_pref`
  resolves to, except `64` on a wave64-only device (or under
  `kernels.vulkan.force_wave64`). See
  [Subgroup width and rows of a `params.glsl` kernel](#subgroup-width-and-rows-of-a-paramsglsl-kernel)
  below.
- **`gemv_sg.min_out` / `gemv_sg.max_out`:** `0..=usize::MAX`, defaults `2048`
  and `8192`. Smallest and largest output width the dense subgroup GEMV takes.

### `gemv_id_sg.*`

- **`gemv_id_sg.enabled`:** `bool`, default `true`. Subgroup expert (id-indexed)
  decode GEMV for `Q6_K`/`Q5_K`/`IQ3_S`, in its own band
  (`gemv_sg.enabled = false` also turns it off).
- **`gemv_id_sg.rows`:** `uint` (`0..=u32::MAX`), default `2`. Output rows per
  workgroup of the subgroup expert decode GEMV (`2`, `4`, or `8` have builds;
  any other value keeps the tree id kernel).
- **`gemv_id_sg.min_out` / `gemv_id_sg.max_out`:** `0..=usize::MAX`, defaults
  `2048` and `8192`. Smallest and largest output width the subgroup expert
  decode GEMV takes.

### Subgroup width and rows of a `params.glsl` kernel

A kernel whose source includes `shaders/params.glsl` takes its subgroup width
(`P_SG`) and, if it reads them, its rows per workgroup (`P_ROWS`) as
specialization constants: one SPIR-V module serves every value, the workgroup is
exactly one subgroup of `P_SG` invocations, pinned to that width with full
subgroups, and nothing is emulated or built per width. The dense subgroup decode
GEMV (`native_gemv_sg.comp`, `Q6_K` projections) is the one kernel converted so
far.

`gemv_sg.width` (`8`, `16`, `32`, `64`) picks its width. Left alone it is the
width `device.sg_pref` resolves to, except on a wave64-only device (or under
`kernels.vulkan.force_wave64`), where it is `64`, the only width accepted there:
the 32-lane wave64 emulation that the figures below compare with was removed on
2026-12-30 (`026213273`). On any other device the width must be in the device's
subgroup range. A width the device cannot pin is refused when the backend opens,
naming `gemv_sg.width`; a built-in table row that asks for one is dropped with a
warning. A device whose compute stage cannot require a subgroup size is refused
as one without size control, unless it has only one width, 32 or 64: it is
accepted and no size is required there (`requiredSubgroupSizeStages` lists all 8
stages on the MX550 under NVIDIA 620.85.02, and COMPUTE, TASK and MESH on the
Xe1 under Mesa 26.3.1).

Each width splits the K sum over a different number of lanes, so widths are not
bit-identical to each other. Each is held to its own order (`Order::LaneBlocks`,
the `sg_gemv` cases of the per-kernel harness), which sets the RMS floor: the
shader's sums are not `precise`, so which multiplies and adds are contracted is
the compiler's choice. `measure_reduction_orders` reports both readings; RADV on
Raphael (Mesa 26.3.2) matches the fused one bit for bit. At one width the rows
per workgroup (`gemv_sg.rows`) leave the output bits alone, and so does running
32 lanes as the wave64 emulation
(`rows_and_the_emulation_leave_the_output_bits_alone`).

**Machine code against the `-D` builds it replaced**, from
`RADV_DEBUG=shaders,nocache` on Raphael (RDNA2, Mesa 26.3.2), rows 2, 4 and 8
with and without the residual:

- At width 32, native and as the wave64 emulation, the specialized module's
  final ISA is identical to the old build's.
- On the wave64 path the old default was the 32-lane emulation and the new one
  is native 64. Its code has 4 to 16 fewer instructions, all scalar mask moves,
  the same vector registers, loads, multiplies and branches, no scratch use, and
  the row loop stays unrolled. It has not been timed there.

**The other drivers** (2026-12-22, `d60f5658` or the builds of `4a7b1800`
against the width change as it was before it landed as `d94c9ca43`; on the RX
7900 XTX, `f105a818` without and with that change; the `sg_gemv` cases pass on
each, at every width the GPU can pin):

| GPU, driver                     | Default width                                                                                            | Native 64 under `INFR_FORCE_WAVE64=1` against the emulated 32                                              |
| ------------------------------- | -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| RX 9060 XT, RADV (Mesa 26.3.1)  | 32: identical code, rows 2, 4, 8                                                                         | faster, below                                                                                              |
| RX 9060 XT, AMD Windows 26.11.2 | 32: level, below                                                                                         | slower, below                                                                                              |
| RX 7900 XTX, RADV (Mesa 26.3.2) | 32: identical code, rows 2, 4, 8, with and without the residual                                          | not timed: 4 to 10 fewer instructions, no scratch use, but RADV's own latency estimate is 12 to 13% higher |
| Xe1 (RPL-U), Mesa ANV           | 16: identical code at rows 2, and at 4 and 8 once the binding-table slots are renumbered; the same at 32 | cannot pin 64                                                                                              |
| MX550, NVIDIA 620.85.02         | 32: `decode_gemv_bw` medians within -0.2% to +0.8%, spread up to 2.1%                                    | cannot pin 64                                                                                              |

Decode, tg128, `INFR_TUNE=mmv_mw.decode_int8@q6_k=false`, under `gatr perf`,
builds alternated, old then new in t/s:

| GPU, driver, model                     | Path          | d0              | d16384        | d32768        |
| -------------------------------------- | ------------- | --------------- | ------------- | ------------- |
| RX 9060 XT, RADV, Qwen3-1.7B Q6_K      | forced wave64 | 171.01 / 174.94 | 83.82 / 86.29 | 53.89 / 54.19 |
| RX 9060 XT, AMD Windows, Qwen3-8B Q6_K | default       | 38.38 / 38.37   | 29.27 / 29.27 | -             |
| RX 9060 XT, AMD Windows, Qwen3-8B Q6_K | forced wave64 | 36.07 / 30.58   | 27.83 / 24.22 | -             |

The Windows loss on the forced path holds nothing back: the card runs 32, and
the switch is for tests. Whether a wave64-only card loses the same way under
that driver is open ([tunable-kernels](../plan/tunable-kernels.md) S4). Off
RADV, neither reading of the sums matches bit for bit (AMD's Windows driver
matches the fused one at width 64 on one of two shapes); the fused one is the
closer on the Xe1 and the MX550.

#### No conversion costs speed

At the values a device runs today, the converted kernel must be no slower than
the build it replaces. If it is slower, the kernel keeps its `-D` builds for
those values, still from the one shader source, and the specialized module
serves only the other widths. Cleaner code is not evidence for making a
conversion the default.

To show it, for each driver:

1. **Machine code first.** A driver on which the old and new builds compile to
   identical code needs no timing (see
   [Comparing machine code](#comparing-machine-code) below).
2. Otherwise, or where the driver has no way to dump it, time both builds
   alternated under `gatr perf` on that device and driver, at both ends of the
   context range where the route is reached there. "No slower" means the medians
   differ by less than the run-to-run spread of the same binary against itself.
   A default that changes on the wave64 path is timed there too: on a card that
   can pin both 32 and 64, `INFR_FORCE_WAVE64=1` takes that path.
3. Show that the kernel ran: `RUST_LOG=infr_vulkan::kernels=debug` prints
   `kernel built: <name>` for every pipeline built.

A driver nobody could check is named in the plan as unchecked.

#### Comparing machine code

Both modules must be built as pipelines in one process: a test in
`spec_tests.rs`, `#[ignore]`d and removed afterwards, that calls
`ops::try_make_compute_kernel` with a null `vk::PipelineCache` twice per value,
once on the old module (read from the old commit's build,
`<dir>/target/debug/build/infr-vulkan/<hash>/out/<stem>.spv`, `<dir>` as below)
with `Shape::Pinned(sg)` and once on the new one with `Shape::Params`, printing
a marker line to stderr before each. Which old stem and shape pair with which
new ones is the converted kernel's to say, in its backlog entry. The old commit
is built beside the checkout, in a new directory under `~/.cache`:

```sh
mkdir -p <dir>/head && git archive <old sha> | tar -x -C <dir>/head
cd <dir>/head && CARGO_TARGET_DIR=<dir>/target gatr job -- cargo build -p infr-vulkan --locked
```

Then, in the checkout, run the test alone, with the driver's dump variables:

```sh
INFR_DEV=<dev> <dump variables> gatr job -- cargo nextest run -p infr-vulkan \
  --locked --run-ignored all --no-capture -E 'test(<the test>)' 2> <dir>/isa.txt
```

- RADV: `RADV_DEBUG=shaders,nocache`; compare the text from `disasm:` to
  `s_endpgm` under each marker, without the `;` comments.
- ANV (Intel): `INTEL_DEBUG=cs MESA_SHADER_CACHE_DISABLE=true`; compare the
  `Native code for` listing under each marker, after renaming the `bti(N)`
  slots, which are also the last byte of the send descriptor.
- NVIDIA and AMD's Windows driver: no dump method is known here. Go straight to
  timing.

#### Converting the next kernel

This fits a kernel whose workgroup is one subgroup. A workgroup of several
(`native_mmv_mrow`, `native_gemv_mrow`, `native_gemv_id`, softmax,
`native_mmv_mw`) waits for a subgroups-per-workgroup constant, which the first
of those slices adds to `params.glsl`, `spec.rs` and `spec_tests`.

1. In the shader, define `P_SG_DEFAULT`, and `P_ROWS_DEFAULT` only if it reads
   `P_ROWS`; include `params.glsl` after `wave64.glsl`; delete the literal
   `local_size`; use `P_SG` for lane strides and `P_ROWS` where the rows were a
   `-D`. A width-dependent clustered operation cannot be a specialization
   constant and stays a `-D` build.
2. In `build/shaders/`, build it once per source, format and structural define.
   `params.glsl` sources are compiled for SPIR-V 1.5 by themselves. Drop the
   source from `SG16_SOURCES`, and remove the `_sg16` selectors and the per-rows
   selectors that picked its old builds.
3. Search for names of the old builds, `format!`-built ones included (tests and
   benches under `crates/infr-vulkan/tests/` too).
4. Add the width parameter in `tuning/families/` with its `Tuning` field, and
   list it in `tuning/width.rs` (`WIDTHS`). A kernel pinned to 32 today keeps
   32, on Intel too, where `device.sg_pref` is 16: its default is 32 (64 on the
   wave64 path) and `follows_sg_pref` is false. Only a kernel that already
   followed `device.sg_pref` follows it.
5. Dispatch it through `VulkanBackend::kernel_params`, which keys the pipeline
   cache on the name and the parameters. A new constant goes in `params.glsl`
   and `spec.rs`.
6. Add its stems to `PARAMS_STEMS` in `spec_tests.rs`. A kernel that declares
   `shared` arrays sized by a constant also needs its shared-memory use checked
   against `maxComputeSharedMemorySize` before the pipeline is built.
7. Add an `Order` for each new summation shape and a harness case that runs
   every width the device can pin, a wave64-path comparison, and a cut-dispatch
   case if the op is tagged for the work bound; then a row in
   `precision_table/table.rs`.
8. Regenerate the snapshots (`INFR_TUNING_SNAPSHOT_UPDATE=1`) and
   `precision_tokens/*.snap` (`INFR_TEST_TOKENS_UPDATE=1`), and read the diffs.
9. Update `docs/config.md`, `infr.example.toml`, and `docs/kernel-tuning/`.
10. Show the defaults are the old kernel. Freeze the constants with
    `spirv-opt --set-spec-const-default-value "1010:<width> 1014:<rows>" --freeze-spec-const --fold-spec-const-op-composite --unify-const -O --unify-const --canonicalize-ids`,
    do the same to the old `-D` build (which has `W64` to freeze), and diff the
    two disassemblies: only the `WorkgroupSize` constant, the literal
    `LocalSize` it overrides, the order of constants and the numbering of types
    should differ. Then show the conversion costs no speed, as under
    [No conversion costs speed](#no-conversion-costs-speed) above.

What glslang and SPIR-V allow (read or run on 2026-11-17):

1. `layout(local_size_x_id = N)` compiled for SPIR-V 1.6 emits `LocalSizeId`,
   which needs the `maintenance4` device feature; compiled for SPIR-V 1.5 it
   emits a `WorkgroupSize`-decorated specialization constant that overrides the
   literal `LocalSize`. `build/glslc.rs` targets 1.5 for every source that
   includes `params.glsl`, so no feature is required, and
   `spirv::local_size_with` reads the constant.
2. Writing only `local_size_x_id = N` gives a default of 1. The default must be
   written in both forms
   (`layout(local_size_x = 32) in; layout(local_size_x_id = N) in;`), and the
   host should always supply every declared constant.
3. `spirv-opt --freeze-spec-const -O --canonicalize-ids` on a spec-constant
   module, compared with the `-D` module of the same values, differs only in the
   `WorkgroupSize` constant, the order of constants and the numbering of types.
   This is the basis of the "defaults are today's kernels" proof.

## Int8 decode GEMVs (`mmv_mw.*`, `mmv_decode.*`)

### `mmv_mw.decode_int8@<format>`

- **Type / default:** `bool` per format (`q4_k`, `q6_k`, `q2_k`, `q3_k`, `q5_k`,
  `q8_0`, `q4_0`, `q5_0`, `q4_1`, `q5_1`, `iq4_nl`, `iq4_xs`, `q2_0`, `pq2_0`,
  `q1_0`, `pq1_0`, `tq1_0`, `ptq1_0`). Default `true` for all 18 formats; a
  table row turns `q4_k` off on AMD RDNA4 under RADV
  (`radv-rdna4-q4k-decode-float`, where the float GEMV measured faster).

Decides, per weight format, whether a one-row `Linear` takes the int8 decode
GEMV (`native_mmv_mrow_*` at one row, its activations quantized to int8 per
32-element block) on a device with an int8 dot, and an MTP verify batch the int8
multi-row GEMV, so that the two streams match; off, both take the dequantizing
float GEMVs. `INFR_TUNE=mmv_mw.decode_int8=false` takes every format off the
int8 decode GEMVs, `=true` puts every one on; `mmv_mw.decode_int8@q4_k=false`
sets one format. Ordinary prefill does not read it.

### `mmv_mw.moe_float`

- **Type / default:** `bool`, default `true` on every device.

On a graph with routed experts, every one-row `Linear` takes the dequantizing
float GEMVs instead of the int8 ones, exactly as `mmv_mw.decode_int8 = false`
does for every format on every graph. Float activations keep a MoE model's
routers closer to the CPU reference, at some decode speed on some devices
(accuracy first).

### `mmv_mw.min_elems`

- **Type / default:** `0..=usize::MAX`, default `0`.

Fewest weight elements (`in_f * out_f`) that take the one-row int8 decode GEMV
(`0` removes the floor; `max` disables it). Promoted cross-tier win across
integrated Intel Xe1 under Mesa ANV, NVIDIA MX550, Raphael iGPU under Mesa RADV,
and RX 7900 XTX under Mesa RADV.

### `mmv_mw.fuse_quant`

- **Type / default:** `bool`, default `false`.

Has the one-row int8 decode GEMV quantize its activations inline (the `_fuseq`
builds) instead of a separate `quant_q8` dispatch, for the formats that have a
fused build.

Discrete Intel Xe1 (Arc A770, Mesa 26.2.4 ANV, `#246`, `8990958`,
`@netkid4ever`): `true` costs decode — `Qwen3.5-0.8B-Q4_K_M` `tg64` `246 -> 164`
t/s (`-33.5%`; `@d2048` `-31.9%`) and `gemma-4-E2B-it-Q4_K_M` `96 -> 59` t/s
(`-38.2%`; `@d2048` `-34.0%`), with `Ternary-Bonsai-2-2B-Q2_0` unaffected — so
no discrete Xe1 row sets it.

### `mmv_mw.q2_warp`

- **Type / default:** `{"off", "nr2", "k16_nr1", "k16_nr2"}`, default `"off"`.
  Built-in rows set `nr2` on integrated Intel Xe1 under Mesa ANV
  (`intel-xe-lp-anv-integrated-mmv-q2-warp`) and `k16_nr1` on the NVIDIA MX550
  (`nvidia-mx550-mmv-q2-warp`).

Selects the 1-warp (32-lane) int8 dp4a `Q2_0` / `PQ2_0` / `Q1_0` / `PQ1_0` /
`TQ1_0` / `PTQ1_0` decode GEMV (`native_mmv_q2_warp`) and its bit-identical
multi-row MTP-verify twin (`native_mmv_q2_warp_mrow`) for `Q2_0`
(`in_f % 64 == 0`, `w_base % 64 == 0`), `PQ2_0` (`in_f % 128 == 0`,
`w_base % 128 == 0`), `Q1_0` (`in_f % 128 == 0`, `w_base % 128 == 0`), `PQ1_0`
(`in_f % 64 == 0`, `w_base % 64 == 0`), `TQ1_0` (`in_f % 256 == 0`,
`w_base % 256 == 0`), and `PTQ1_0` (`in_f % 128 == 0`, `w_base % 128 == 0`)
weights, controlled by
`mmv_mw.decode_int8@{q2_0,pq2_0,q1_0,pq1_0,tq1_0,ptq1_0}`, `mmv_mw.moe_float`,
and `mmv_mw.min_elems`. Accepted values: `off` (keeps `native_mmv_mrow`), `nr2`
(32 K-lanes/output, 2 outputs/WG), `k16_nr1` (2x16 K-lanes/output, 2
outputs/WG), or `k16_nr2` (2x16 K-lanes/output, 4 outputs/WG).

### `mmv_decode.enabled` and `mmv_decode.min_elems`

- **`mmv_decode.enabled`:** `bool`, default `false`. The legacy `m=1` int8
  decode GEMV (`native_mmv_*.comp`: `linear_mmv_at`, and `linear_add_mmv` for
  the fused `Linear+Add`), the route `mmv_mw.decode_int8` leaves when it
  declines a one-row `Linear`. Folded from `kernels.vulkan.mmv_decode`
  (`INFR_MMV_DECODE`, default off) and still ANDed with `kernels.vulkan.mmv`
  (`INFR_MMV`, default on): off (the default), a one-row `Linear` the legacy
  GEMV would have taken keeps the int8 multi-row GEMV's `rows=1` dispatch or the
  scalar dequant GEMV.
- **`mmv_decode.min_elems`:** `0..=usize::MAX`, default `50331648` (`48 Mi`,
  promoted from `MMV_MIN_ELEMS` in `adapter/choose.rs`). Fewest weight elements
  (`in_f * out_f`) that take the legacy `m=1` int8 decode GEMV (`0` removes the
  floor); below it the extra `quant_q8` dispatch costs more than the kernel
  saves. (`mmv_mrow.min_elems`, default `0`, separately gates the `2..=16`
  multi-row int8 GEMV.)

## Int8 multi-row GEMVs (`mmv_mrow.*`)

`mmv_mrow.min_elems`, `mmv_mrow.min_m`, `mmv_mrow.narrow_max_m`,
`mmv_mrow.max_m`, `mmv_mrow.max_out_f`, `mmv_mrow.wide_out_f_max`, and
`mmv_mrow.m16_wide_out_f_max` set the entry gates and band width ceilings (and
`mmv_mrow.m16_width` the 16-row builds' subgroup width) for the multi-row GEMV
(`native_mmv_mrow_*` for int8 on devices with an int8 dot, and
`native_gemv_mrow` for float). A shape in the `2..=8` multi-row band that misses
an int8 gate keeps the dequantizing float multi-row GEMV (`native_gemv_mrow`),
while a shape outside its band (`m > narrow_max_m` with `out_f > wide_out_f_max`
or `out_f > m16_wide_out_f_max`, or `m > max_m`) or in the `9..=16` band that
misses an int8 gate falls through to the tiled GEMM.

### `mmv_mrow.enabled`

- **Type / default:** `bool`, default `true`.

The int8 multi-row GEMV arm itself (`native_mmv_mrow_*`, the `2..=8` band and
its `9..=16` twin); off, every band keeps the dequantizing float multi-row GEMV
(`native_gemv_mrow`) where its kernel serves the shape, and the `9..=16` band,
which has no float arm, falls through to the tiled GEMM.

### `mmv_mrow.min_elems`

- **Type / default:** `0..=usize::MAX`, default `0`.

Fewest weight elements (`in_f * out_f`) that take the int8 multi-row GEMV (`0`
removes the floor). Promoted cross-tier win across integrated Intel Xe1 under
Mesa ANV, integrated AMD RDNA2 under `AMD_PROPRIETARY` and Mesa RADV, NVIDIA
MX550, and RX 7900 XTX under Mesa RADV.

**RX 9060 XT (Mesa 26.3.1 RADV, LFM3-1.7B `Q4_K_M`, `8388608` vs `0`):**

- Accuracy (`70cb7b8e`, `measure_gpu_tolerance`, config `gpu`, prompt 0 of 12
  tokens, against f32 reference): Linears that ran in float at `8388608` run in
  int8 at `0`, staying inside Int8 bounds:
  - First positions KL max: `5.70e-3` -> `2.43e-2` (top-1 matches `1/2` ->
    `2/2`).
  - Prefill KL max / mean: `1.57e-3` -> `2.83e-3` / `7.43e-4` -> `1.34e-3`.
  - Decode KL max: `4.86e-4` -> `1.01e-3`.
- Prefill t/s (`25e1b4a2e`, `infr bench <model> -p P -n 0 -d D -r 20`, mean of
  last 10 reps, 4 runs per arm): `pp2` `333.83` -> `330.88` (`-0.9%`), `pp4`
  `588.90` -> `605.19` (`+2.8%`), `pp8` `914.31` -> `1008.73` (`+10.3%`), `pp12`
  `1172.91` -> `1253.77` (`+6.9%`), `pp16` `1378.12` -> `1432.31` (`+3.9%`),
  `pp24`..`pp512` within 0.5%, `pp12@d16384` `855.39` -> `900.61` (`+5.3%`),
  `pp32`/`pp64`/`pp512` at `d16384` flat. Default stays `0`, with no RX 9060 XT
  row.

### `mmv_mrow.min_m`, `narrow_max_m`, `max_m`

- **`mmv_mrow.min_m`:** `2..=16`, default `2`. Fewest token rows `m` that take
  the int8 multi-row GEMV (promoted cross-tier win).
- **`mmv_mrow.narrow_max_m`:** `1..=16`, default `4`. Max token rows `m` taking
  the narrow multi-row GEMV sub-band at any output width before `wide_out_f_max`
  / `m16_wide_out_f_max` apply (matches `MR=4` `m4` build ceiling).
- **`mmv_mrow.max_m`:** `2..=16`, default `16`. Max token rows `m` admitted to
  the multi-row GEMV bands (`8` disables the `9..=16` two-slice int8 band).

### `mmv_mrow.max_out_f`, `wide_out_f_max`, `m16_wide_out_f_max`

- **`mmv_mrow.max_out_f`:** `0..=usize::MAX`, default `65536`. Strict upper
  bound on output width (`out_f < max_out_f`; `max` removes the ceiling, `0`
  turns the int8 multi-row GEMV off); keeps vocab-sized `lm_head` projections on
  the float multi-row GEMV.
- **`mmv_mrow.wide_out_f_max`:** `0..=usize::MAX`, default `65536`. Inclusive
  output-width ceiling (`out_f <= wide_out_f_max`; `max` removes the ceiling,
  `0` restricts `MROW_BAND` to `m = 2..=4`) for `5..=8` rows (`m = 2..=4`
  ignores this ceiling; the int8 arm still checks `mmv_mrow.max_out_f`).
  Promoted cross-tier win; keeps fused `gate+up` projections on multi-row GEMV
  at `pp8`.
- **`mmv_mrow.m16_wide_out_f_max`:** `0..=usize::MAX`, default `65536`.
  Inclusive output-width ceiling (`out_f <= m16_wide_out_f_max`; `max` removes
  the ceiling, `0` turns the `9..=16`-row int8 band off) for `9..=16` rows.
  Built-in row `nvidia-mx550-mrow-wide-out-f` sets `8192` on the NVIDIA MX550,
  where 64x64 MMQ beats `m16` at `out_f = 13824`.

### `mmv_mrow.prefill_int8@<format>`

- **Type / default:** `bool` per format (all 18 formats with an int8 multi-row
  arm), default `true`.

Lets an ordinary (non-verify) batched forward of a `Linear` of that weight
format take the int8 multi-row GEMV, subject to the gates above; `false` keeps
it on the dequantizing multi-row GEMV. An MTP verify batch follows
`mmv_mw.decode_int8` instead, so its stream matches decode. Unqualified, it sets
every format.

### `mmv_mrow.o4_max_in_f` and `mmv_mrow.o4_all_widths`

- **`mmv_mrow.o4_max_in_f`:** `0..=usize::MAX`, default `2048`. The int8
  multi-row GEMV takes its four-outputs-per-workgroup build below this input
  width (`in_f`).
- **`mmv_mrow.o4_all_widths`:** `bool`, default `true` on an integrated GPU,
  else `false`. Takes the four-outputs-per-workgroup build at every input width.

### `mmv_mrow.m4` and `mmv_mrow.m16`

- **`mmv_mrow.m4`:** `bool`, default `true`. Takes the four-row build
  (`-DMRV=4`) of the int8 multi-row GEMV for up to four rows; `false` keeps the
  eight-row build.
- **`mmv_mrow.m16`:** `bool`, default `true`. Enables the 16-row build of the
  multi-row GEMV (both int8 and f32) for the `9..=16` row band; `false` falls
  through to the tiled GEMM above eight rows.

### `mmv_mrow.m16_width`

- **Type / default:** `4`, `8`, `16`, `32`, `64`; the width `device.sg_pref`
  resolves to (`64` on a wave64-only device), `8` on integrated Intel Xe1 under
  Mesa ANV (row `intel-xe-lp-anv-integrated-mmv-mrow-m16-width`).

The subgroup width of the int8 multi-row GEMV's builds past eight rows
(`native_mmv_mrow_*_m16`) in ordinary batches, the full chunks of a long one
included. A width the device cannot pin is refused, naming the key; native
wave64 takes only `64`. Decode, every verify batch and every build up to eight
rows keep `device.sg_pref`: a speculative verify batch's rows are scored against
one-row decode's, and widths add the partial sums in different orders, so a
16-row build at another width is not bit-identical. The row-tile builds
(`native_mmv_mrow_q8_0_m16_rt` and `_rt_lo`, `mmv_mrow.untiled_int8` below),
which serve batches past the bands, keep `device.sg_pref` too: their speed at
another width has not been measured.

Pinned to 16 lanes, the 16-row builds lose time on integrated Xe-LP, where ANV
left to itself takes 8 (`INTEL_DEBUG=cs`). With the pin, Qwen3-0.6B `Q4_K_M`
`pp16@d0` fell from 382.7 t/s on v0.10.0 to 296.7 at `5aa099387`
(`infr bench -p 16 -n 0 -r 60`, first 20 dropped, two mirrored runs under
`gatr perf`, 1-minute load 0.94). t/s at each width, Xe1 (Vulkan0), Mesa ANV
26.3.1, `5aa099387` with a throwaway patch taking the width of every multi-row
build from the environment, Q4_K_M, `infr bench -p N -n 0 -d D -r 36` (9 at
d4096), first third of the reps dropped, mean of two runs per arm in mirrored
order, under `gatr perf`; `driver` is the width left to ANV. llama.cpp was not
measured for this table.

| Model      | Cell       |    16 | driver |     8 |    32 |
| ---------- | ---------- | ----: | -----: | ----: | ----: |
| Qwen3-0.6B | pp4@d0     | 163.1 |  163.4 | 167.7 | 115.4 |
| Qwen3-0.6B | pp8@d0     | 214.7 |  215.1 | 202.8 | 152.1 |
| Qwen3-0.6B | pp12@d0    | 278.0 |  358.3 | 357.4 |  83.5 |
| Qwen3-0.6B | pp16@d0    | 294.8 |  386.6 | 388.6 |  90.1 |
| Qwen3-0.6B | pp8@d4096  |  90.2 |   90.2 |  87.4 |  75.6 |
| Qwen3-0.6B | pp16@d4096 | 151.3 |  173.4 | 173.4 |  71.6 |
| Qwen3-1.7B | pp4@d0     |  72.2 |   72.1 |  62.3 |  51.2 |
| Qwen3-1.7B | pp8@d0     |  87.2 |   87.1 |  80.7 |  58.6 |
| Qwen3-1.7B | pp12@d0    | 129.7 |  153.3 | 153.4 |  43.0 |
| Qwen3-1.7B | pp16@d0    | 141.1 |  167.4 | 167.6 |  46.9 |
| Qwen3-1.7B | pp8@d4096  |  56.1 |   56.2 |  53.2 |  42.4 |
| Qwen3-1.7B | pp16@d4096 |  97.4 |  110.0 | 109.9 |  40.8 |
| gemma-3-1b | pp4@d0     | 108.5 |  108.7 | 110.2 |  88.1 |
| gemma-3-1b | pp8@d0     | 141.5 |  141.6 | 137.3 | 105.2 |
| gemma-3-1b | pp12@d0    | 208.3 |  239.9 | 237.4 |  74.2 |
| gemma-3-1b | pp16@d0    | 231.4 |  269.5 | 268.5 |  80.3 |
| gemma-3-1b | pp8@d4096  | 106.8 |  107.0 | 105.9 |  85.3 |
| gemma-3-1b | pp16@d4096 | 172.2 |  193.0 | 193.0 |  72.2 |

The `pp4` and `pp8` columns were measured with every multi-row build at the
width, so they are not what the parameter does: those rows stay at
`device.sg_pref`. At 8 lanes `pp8` is slower there, and `pp4` is mixed.

Decode stays at `device.sg_pref`. On this card Q4_K and Q6_K decode does not
take this shader (row `intel-xe-lp-anv-integrated-gemv-kq-warp` picks
`native_gemv_kq_warp`), so the Qwen3 models say nothing about its width, but
gemma-3-1b's Q5_0 and Q8_0 weights do decode through it (58% of the decode's
device time) and `tg128` is 2% slower with all rows at 8 (16 against 8 lanes: d0
21.5 against 21.1 t/s, d4096 20.7 against 20.4).

A discrete Xe1 card, an Arc A750 (Mesa ANV 26.3.3), shows no loss from the pin:
Qwen3-0.6B Q4_K_M `pp16@d0`, `infr bench -p 16 -n 0 -r 20`, order old, new, new,
old, v0.10.0 (the driver's choice) 1,477 and 1,403 t/s, `5aa099387` (pinned 16)
1,468 and 1,448, 1.013 on average; load about 12 and the reps still climbed. So
the row stays on the integrated class, and a discrete card gets one only after a
measurement.

### `mmv_mrow.q4k_packed_meta`

- **Type / default:** `bool`, default `true` across all Vulkan devices.

Makes the `Q4_K` and `Q5_K` four-output int8 decode GEMV
(`native_mmv_mrow_q4k_o4`, `_o4_m4`, `_o4_m4_res`, etc.) read each super-block
header with one 16-byte load instead of six or eight byte reads, by sub-block;
the output is bit-identical (`packed_metadata_matches_scalar_exact`). Promoted
after proving bit-identical wins across AMD RDNA2 iGPUs under AMD Windows and
RADV, integrated Intel Xe1 under Mesa ANV, and NVIDIA MX550, while flat on
discrete RX 7900 XTX
([`perf/vulkan-q4k-packed-meta.md`](../perf/vulkan-q4k-packed-meta.md)).

### `mmv_mrow.m1_decode`

- **Type / default:** `bool`, default `false`; row
  `intel-xe1-discrete-one-row-decode` turns it on for discrete Xe1 cards under
  Mesa ANV.

Runs a one-row dispatch of a `Q4_K` or `Q6_K` weight (decode) on a build of the
int8 GEMV compiled for one row (`native_mmv_mrow_*_m1`) instead of four, with
either header read, either output layout, and the fused residual. The lanes and
the order of the sums are the same; `int8_mmv_matches_its_emulation` holds each
one-row build to an f64 reference. Dispatches of two rows or more, verify
batches and prefill, keep their builds, as do the other formats; a prefill chunk
of a single row, which `mmv_mrow.untiled_int8` can leave last, takes the one-row
build too; `mmv_mw.fuse_quant` takes a one-row dispatch first, and
`mmv_mrow.m4 = false` turns the parameter off. Speculative decoding needs decode
(one row) and verify (more rows) to give the same bits, and with the parameter
on they come from different builds. On the cards tested (Arc A750 under Mesa ANV
26.3.3, RX 7900 XTX and Raphael iGPU under RADV) the one-row builds gave the
bits of the four-row ones; elsewhere that is unproven, since a driver may
contract the two builds differently. On the A750 the four-row `Q6_K` build
spills registers (11 spills and 16 fills in the two-output layout) and the
one-row build does not.

**Arc A750 measurements (2026-12-27, `a9ae8b88`, branch `measured/m1-decode` of
`digitaloten/infr`, `Q4_K_M`, `tg64`):**

| Model         | Shape         | off t/s | on t/s | llama.cpp t/s | on/off | on/llama.cpp |
| ------------- | ------------- | ------- | ------ | ------------- | ------ | ------------ |
| Qwen3-0.6B    | `tg64`        | 243.44  | 254.81 | 174.98        | 1.05   | 1.46         |
| Qwen3-0.6B    | `tg64@d4096`  | 157.85  | 165.02 | 128.88        | 1.05   | 1.28         |
| Qwen3-0.6B    | `tg64@d16384` | 79.72   | 81.30  | 71.33         | 1.02   | 1.14         |
| Qwen3-0.6B    | `tg64@d32768` | 44.87   | 45.37  | 45.15         | 1.01   | 1.00         |
| Qwen3-1.7B    | `tg64`        | 132.36  | 140.97 | 145.21        | 1.07   | 0.97         |
| Qwen3-1.7B    | `tg64@d4096`  | 103.59  | 109.33 | 112.22        | 1.06   | 0.97         |
| Qwen3-1.7B    | `tg64@d16384` | 62.40   | 64.25  | 66.45         | 1.03   | 0.97         |
| Qwen3-1.7B    | `tg64@d32768` | 39.18   | 39.84  | 42.92         | 1.02   | 0.93         |
| gemma-3-1b-it | `tg64`        | 155.66  | 159.61 | 116.93        | 1.03   | 1.37         |
| gemma-3-1b-it | `tg64@d4096`  | 130.94  | 133.85 | 114.13        | 1.02   | 1.17         |
| gemma-3-1b-it | `tg64@d16384` | 111.92  | 114.04 | 107.74        | 1.02   | 1.06         |
| gemma-3-1b-it | `tg64@d32768` | 105.53  | 107.37 | 97.15         | 1.02   | 1.11         |

Mean of two runs per arm in order llama.cpp, off, on, on, off, llama.cpp after
one discarded run of each infr arm (`-r 5`, first dropped; 1-minute load 0.37 to
1.87). Gemma 3 gains less because only 52 of 157 matrices are `Q4_K`/`Q6_K` (the
rest `Q5_0`/`Q8_0`), whereas all 169 in Qwen3 are `Q4_K`/`Q6_K`. On the A750,
`gpu_seam_tolerance_ernie_q4`, `_qwen3`, `_qwen3_1_7b` and `_gemma3` and
`gpu_deep_tolerance_qwen3` at 8,192 pass with identical figures;
`gpu_deep_tolerance_gemma3` fails at the same figures off and on (mean KL
`8.3483e-3` over `6.6e-3`).

```sh
INFR_DEV=Vulkan0 INFR_TUNE=mmv_mrow.m1_decode=<false|true> infr bench <model>-Q4_K_M.gguf --dev Vulkan0 -p 0 -n 64 -d <depth> -r 5 --json
llama-bench -m <model>-Q4_K_M.gguf -dev Vulkan0 -ngl 999 -fa auto -p 0 -n 64 -d <depth> -r 5 -o json
```

### `mmv_mrow.untiled_int8`

- **Type / default:** `bool`, default `false`; on for Intel Xe1 under Mesa ANV,
  integrated and discrete (two `table.toml` rows). The NVIDIA MX550 row is held
  for the accuracy margin below
  ([`mx550-untiled-int8-margin`](../backlog/mx550-untiled-int8-margin.md)).

Keeps an int8 prefill phase int8 on a `Linear` the tiled tier cannot take (such
as Qwen3.5's `ssm_alpha` and `ssm_beta`, `out_f = 16`, not a multiple of 64).
On, rows past `mmv_mrow.max_m` go through the int8 multi-row GEMV after the same
`quant_q8` activation pass. A Q8_0 weight takes one dispatch for all rows, the
row-tile build `native_mmv_mrow_q8_0_m16_rt`, whose workgroups each serve 16 of
them. Where `gemm.mmq_lo` is on for Q8_0, as on Xe1 under ANV, it takes two
activation codes like the phase's tiled GEMMs, both in that one dispatch
(`native_mmv_mrow_q8_0_m16_rt_lo`): with one code these Linears were the
coarsest step of a two-code prefill (below). The other formats run on one code
in chunks of `mmv_mrow.max_m` rows (the last chunk the remainder, whatever
`mmv_mrow.min_m` says), one dispatch each. Each chunk's activation, scale and
output offsets must be a multiple of 256 bytes, and a shape that misses that
keeps the per-row f32 GEMV. The row-tile build has no chunks, but its shapes
pass the same check on the strides of `mmv_mrow.max_m` rows. The fp32 K-quant
tile's demotion (`gemm.kq_fma`) takes this route off together with the in-band
int8 GEMV. On a cooperative-matrix device it swaps an f32 `Linear` for an int8
one inside a phase that stays f16-operand mixed, so it buys no consistency there
and is unmeasured.

Speed A/Bs are on the device pages
[`perf/devices/xe1-anv.md`](../perf/devices/xe1-anv.md) and
[`perf/devices/mx550.md`](../perf/devices/mx550.md) (at `357517f72`): `true`
measured faster on prefill at every depth on both cards (`xe1` `pp33@d0` -0.2%,
deep prefill wins). Both pages' figures are from before the Q8_0 row-tile build,
which has not been timed on either card. The Arc A750 is below. Every other
device (Raphael RDNA2 iGPU among them) is unmeasured.

**Accuracy (`gpu_seam_tolerance_qwen35`, `INFR_TOL_REFCACHE=on`, `bd72a545`,
2026-12-21):** all four runs passed on Xe1 and MX550, eliminating all three
`native_q8_0=F32` mixed-phase warnings per card (`gpu` p1/p2, `gpu-ub32` p2).
Prefill KL of the four changed cells (`false` -> `true`):

| Card  | Cell          | `kl_max`, emulated (bound)                      | f32 worst KL           | f32 mean KL          |
| ----- | ------------- | ----------------------------------------------- | ---------------------- | -------------------- |
| Xe1   | `gpu` p1      | 9.9540e-8 -> 2.8773e-7 (1.0000e-2)              | 1.8858e-7 -> 4.6434e-6 | 2.870e-8 -> 1.082e-6 |
| Xe1   | `gpu` p2      | 3.4339e-7 -> 8.2421e-7 (1.0000e-2)              | 2.6066e-7 -> 1.6784e-5 | 4.081e-8 -> 1.475e-6 |
| Xe1   | `gpu-ub32` p1 | 8.3955e-6 -> 4.4703e-5 (1.0000e-2)              | 8.6799e-5 -> 7.6785e-5 | 2.828e-6 -> 3.473e-6 |
| Xe1   | `gpu-ub32` p2 | 1.7851e-7 -> 7.5342e-7 (1.0000e-2)              | 4.0209e-7 -> 1.5009e-5 | 4.027e-8 -> 1.431e-6 |
| MX550 | `gpu` p1      | 3.5748e-3 -> 2.7212e-3 (1.0000e-2 -> 1.0092e-2) | 3.0780e-3 -> 5.1074e-3 | 8.593e-4 -> 7.861e-4 |
| MX550 | `gpu` p2      | 4.3517e-3 -> 4.0265e-3 (1.3198e-2 -> 1.0000e-2) | 3.2462e-3 -> 2.8289e-3 | 6.170e-4 -> 6.422e-4 |
| MX550 | `gpu-ub32` p1 | 3.5748e-3 -> 2.7212e-3 (1.0000e-2 -> 1.0092e-2) | 3.0780e-3 -> 5.1074e-3 | 8.590e-4 -> 7.775e-4 |
| MX550 | `gpu-ub32` p2 | 3.8110e-3 -> 9.2400e-3 (1.3198e-2 -> 1.0000e-2) | 3.4358e-3 -> 5.7472e-3 | 6.047e-4 -> 6.751e-4 |

MX550 `gpu-ub32` p2 reached `92.4%` of its `1.0000e-2` emulated bound (up from
`28.9%`), likely due to GPU-order effects not tracked by emulation
([gpu-order-emulation](../plan/gpu-order-emulation.md)); this is why the MX550
row is held
([`mx550-untiled-int8-margin`](../backlog/mx550-untiled-int8-margin.md)). All of
this is from when Q8_0 went in chunks too. The chunks' dispatch test, and
`mmv_mrow_chunked_rows_match_host_reference_and_separate_calls` as it was then,
passed on both `Vulkan0` (Xe1) and `Vulkan1` (MX550) (worst abs diff: Xe1 m33
`7.388e-5` / m180 `3.438e-4`, MX550 m33 `7.598e-5` / m180 `2.388e-4`). The
row-tile build has run on the Arc A750 only.

**Discrete Xe1 (Arc A750, Mesa ANV 26.3.3, 2027-01-01).** On here so that a
prefill stays int8, not for speed. Qwen3.5-0.8B `Q4_K_M`, t/s, mean of two
rounds, everything else at the card's defaults:

| Cell           | off     | on      | on/off | llama.cpp |
| -------------- | ------- | ------- | ------ | --------- |
| `pp33@d0`      | 1,438.6 | 1,413.5 | 0.983  | 963.6     |
| `pp512@d0`     | 5,166.4 | 5,095.3 | 0.986  | 5,701.1   |
| `pp2048@d0`    | 5,088.6 | 5,121.5 | 1.006  | 5,188.9   |
| `pp512@d16384` | 2,451.1 | 2,435.2 | 0.994  | 1,681.0   |
| `pp512@d32768` | 1,603.6 | 1,597.6 | 0.996  | 986.1     |
| `tg64@d0`      | 239.3   | 239.5   | 1.001  | 141.1     |

infr's repetitions did not pause at depth, so the depth rows compare a warm infr
with a cold llama.cpp
([depth cells](../perf/benchmarking.md#depth-cells-start-from-an-idle-card)).

`gpu_seam_tolerance_qwen35` passes on both arms. Off, its log reports mixed
`Linear` data types in four prefill cells (`gpu` and `gpu-ub32`, p1 and p2); on,
in none. The highest KL is 51% of its bound off and 28% on, and the highest mean
KL 57% and 49%. `gpu_deep_tolerance_qwen35` at depth 8192 passes on both arms as
well; its prefill KL goes from 4.81e-7 to 7.73e-7 at worst (mean 6.96e-8 to
7.40e-8) and its decode KL from 1.13e-3 to 2.14e-3 (mean 2.07e-4 to 2.54e-4). No
other discrete Xe1 card was measured.

## RMSNorm and int8 activation quantization (`rmsnorm.*`, `quant_q8.*`)

### `rmsnorm.wide` and `rmsnorm.wide_min_dim`

- **`rmsnorm.wide`:** `bool`, default `true`. Runs one-row decode RMSNorm on the
  1024-wide build where the device's workgroup limits (`maxComputeWorkGroupSize`
  / invocations) hold it.
- **`rmsnorm.wide_min_dim`:** `0..=usize::MAX`, default `2048`. Smallest row
  width (`dim`) the wide RMSNorm build takes.

### `rmsnorm.fuse_q8`, `fuse_q8_max_dim`, `fuse_q8_max_rows`, `fuse_q8_wide_min_rows`

- **`rmsnorm.fuse_q8`:** `bool`, default `true`. Quantizes an RMSNorm's output
  in the norm's own dispatch when the next `Linear` takes int8 activations.
- **`rmsnorm.fuse_q8_max_dim`:** `0..=usize::MAX`, default `8192`. Widest row
  that fuses `quant_q8` into RMSNorm below `rmsnorm.fuse_q8_wide_min_rows` rows;
  wide Q8 shards pass 2 across 1024-element workgroups.
- **`rmsnorm.fuse_q8_max_rows`:** `0..=usize::MAX`, default `max` (no ceiling);
  `1` on discrete RDNA3 under RADV (`radv-rdna3-rmsnorm-fuse-q8-max-rows`). Most
  rows that fuse `quant_q8` into RMSNorm (`1` keeps single-row decode fused on
  sharded `rmsnorm_wide_q8` while leaving multi-row prefill unfused; `0` turns
  norm Q8 fusion off).
- **`rmsnorm.fuse_q8_wide_min_rows`:** `2..=usize::MAX`, default `32`. Fewest
  rows at which a row wider than `rmsnorm.fuse_q8_max_dim` still fuses
  `quant_q8` (still capped by `rmsnorm.fuse_q8_max_rows`).

On the RX 7900 XTX under RADV (`Vulkan0`), multi-row `rmsnorm_q8` runs one
256-thread workgroup per row with a serial `exact_div` loop, losing to separate
`rmsnorm` + `quant_q8` (which fans `quant_q8` out across all 96 CUs): capping
`rmsnorm.fuse_q8_max_rows = 1` gains +1.9% to +9.6% across `pp2`..`pp16` on
Qwen3-{0.6B,1.7B,8B} `Q4_K_M` while keeping single-row decode fused on sharded
`rmsnorm_wide_q8` ([`vulkan-decode.md`](../perf/vulkan-decode.md)). On 2-CU
Raphael iGPU (`Vulkan1`), multi-row fusion gains +0.3% to +0.7%, so the generic
default stays `max`. Both `rmsnorm_q8` and `add_rmsnorm_q8` gate their wide
builds on `dim >= rmsnorm.wide_min_dim`, matching `rmsnorm` and `add_rmsnorm`,
so `y` and the int8 blocks stay bit-identical whether fusion is on or off.

### `quant_q8.blocks_per_wg` and `quant_q8.experts_hi`

- **`quant_q8.blocks_per_wg`:** fixed at `8` (cannot be overridden). Number of
  32-element blocks `quant_q8` quantizes per workgroup (`quant_q8.comp`'s
  `QUANT_Q8_BLOCKS_PER_WG`).
- **`quant_q8.experts_hi`:** `bool`, default `true` on every device. Runs the
  routed experts' batched `Q4_K`/`Q6_K` GEMMs on the outlier quantizer, which
  carries a block's largest activation exactly when it stands far above the rest
  (`quant_q8.comp`'s `-DHI` build). Plain int8 rounds a block's other
  activations to zero beside a massive one, which puts a MoE model's first rows
  far from the CPU reference (accuracy first).
