# Vulkan kernels with per-device tunable parameters

Every hardware-shaped number in a Vulkan compute kernel (workgroup size,
subgroup width, rows per group, tile sizes, split counts) becomes a parameter
chosen per device at pipeline creation, so tuning for a card means choosing
values in one central table, not writing a shader. People with other hardware
can sweep the values on their card and send the result as a small data change.

Scoped on 2026-11-17 by reading every shader and its host dispatch, with a few
throwaway `glslc`/`spirv-opt` experiments (shaderc 2026.3). Tags: **[R]** read
or run, **[I]** inferred, **[U]** unknown until measured.

**Status:** the table, the resolver, `infr tune`, the specialization-constant
mechanism (including `P_WARPS` / `P_WG_X`), the `native_gemv_sg` conversion, S6
(Class 2 batch A decode GEMVs), S7 (Class 2 batch B norms, softmax, and
quantizers), S8 (Class 2 batch C DeltaNet/KDA small-workgroup kernels), S11
(Class 3 attention split family), S14 (narrower-width devices `8`/`16`, opt-in
`4`, and `kernels.vulkan.subgroup_width` override), S15/S16 (native
subgroup-width dispatch across all converted `C1` `params.glsl` kernels and
hardware-matched per-family defaults), S17 (Wave 5 final cleanup: removed
`wave64.glsl`, `W64`, `SubgroupMode::Wave64`, and `wave64_probe` so every
subgroup kernel runs natively at its specialized width), and about half of S13
are built (`docs/kernel-tuning.md`, `crates/infr-vulkan/src/tuning/`). What is
below is left; S10 moved to [reference-kernels](reference-kernels.md).

## Every subgroup width (owner, 2026-12-22)

Every kernel that uses subgroups runs at every width devices report, from one
source each: the width is a specialization constant (S3), never a copied shader.

**No conversion costs speed** (owner, 2026-12-22: "We can't sacrifice perf for
code cleanliness or convenience"). At the values a device runs today, a
converted kernel must be no slower than the build it replaces, in S3/S4 and
every later conversion. Where it is slower, that kernel keeps its `-D` builds
for those values, still from the one shader source, and the specialized module
serves only the other widths. A conversion does not land as the default on
evidence of cleaner code. It is shown per driver: identical machine code needs
no timing there; otherwise both builds alternated under `gatr perf`, at both
ends of the context range where the route is reached, with medians differing by
less than the same binary's run-to-run spread, and proof the kernel ran
(`docs/kernel-tuning.md`, "No conversion costs speed"). A driver nobody could
check is named as unchecked in the slice's row.

What Vulkan 1.3 devices report, from the reports on vulkan.gpuinfo.org read on
2026-12-22 (reports, not units sold; all platforms):

| Width | Reports with it as the smallest | Reports with it as the largest |
| ----: | ------------------------------: | -----------------------------: |
|     1 |                              26 |                             26 |
|     4 |                             590 |                            151 |
|     8 |                            1394 |                            533 |
|    16 |                             659 |                            497 |
|    32 |                            3955 |                           4194 |
|    64 |                            1221 |                           1933 |
|   128 |                               3 |                            514 |

Today `caps::subgroup_mode` refuses a device that can use neither 32 nor 64, so
one whose largest width is 1, 4, 8 or 16 does not run at all. A device with 64
and not 32 (GCN) runs everything through the `wave64.glsl` emulation.

|                  Width | Today                                                        | Goal                                                                    | Checked on                                                                |
| ---------------------: | ------------------------------------------------------------ | ----------------------------------------------------------------------- | ------------------------------------------------------------------------- |
|                     32 | native, every kernel                                         | stays                                                                   | every machine we have                                                     |
|                     64 | emulated as two halves of 32                                 | native, every kernel (S4, S6 to S8, S11, S17); the emulation is removed | RX 7900 XTX, RX 9060 XT and Raphael pin 64; speed on GCN needs the RX 580 |
|                     16 | the `_sg16` builds (`-DSG=16`), only beside 32               | native, and enough on its own (S14)                                     | the Xe1                                                                   |
|                      8 | no build: the `_sg8` names are 8 rows a workgroup (`-DNR=8`) | native, and enough on its own (S14)                                     | the Xe1                                                                   |
|                      4 | refused                                                      | native (S14)                                                            | no GPU here; Mesa's llvmpipe if it reports 4, checked in S14              |
| 1, or no width control | refused                                                      | the kernels without subgroup operations (S15)                           | any GPU here, with the subgroup operations masked off                     |
|                    128 | runs at 64 where the range holds it                          | native only if a device that has nothing smaller turns up (3 reports)   | no device here                                                            |

- **Native, never emulated (owner, 2026-12-22).** A kernel at width N is pinned
  to N lanes and uses all of them. Two halves of 32 inside a 64-lane wave, or a
  32-lane kernel left half idle, does not count as support for 64. The emulation
  only bridges until the last kernel is converted, then S17 deletes it.
- **Accuracy per width.** A width changes the order a sum is added in, so each
  width gets its own emulated order and per-kernel case
  ([gpu-order-emulation](gpu-order-emulation.md)'s descriptors); no bound is
  widened for one.
- **Shared memory and workgroup limits** shrink with the class of device that is
  only 4, 8 or 16 wide: a tile that does not fit falls to the next one by the
  existing limit checks, and the smallest must fit the Vulkan minimum (16 KiB,
  128 invocations).
- **The default is the width that matches the hardware (owner, 2026-12-22)**,
  once that width is ready: 64 on wave64-only AMD (GCN), 32 on RDNA and NVIDIA,
  16 on Intel, and the device's own width where it has one. It is a derived
  default in `families/`, from the vendor, the architecture and the reported
  range, not a row per card. S16 sets it, kernel by kernel.
- **Ready** means every kernel at that width passed its accuracy checks on a
  real GPU running that width, ours or a user's. 8, 16, 32 and 64 can be checked
  here, so they become defaults without waiting for each card. Width 4 and the
  route without subgroups on hardware that needs it stay opt-in until someone
  runs them: the refusal names the setting to try (S14, S15).
- **A measurement beats the match.** Where another width is faster on a card, a
  row in `table.toml` sets it, as for any parameter. On the Xe1, which we can
  measure, a kernel moves from 32 to 16 with its A/B at both ends of the context
  range; one that loses keeps 32 by a row.
- **Support first, then tuning (owner, 2026-12-22).** These slices make every
  width correct. After that, changing a kernel family's subgroup width or
  workgroup size on a card is a tuning change only: a parameter per family,
  tried with `INFR_TUNE` or a tuning file and kept as a row, with no shader edit
  and no rebuild.
- **New kernels are born with it:** [float-lineup](float-lineup.md)'s float
  kernels use S3's mechanism.

## 0. Constraints from the toolchain

### What glslang and SPIR-V allow [R]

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
3. A cluster size cannot be a spec constant (`subgroupClusteredAdd(x, SPEC)` is
   refused). A width-dependent cluster needs literal arms or a `-D`.
4. Spec constants do work for array sizes, `shared` arrays, loop bounds and
   cooperative-matrix dimensions (driver acceptance of the last is **[U]**).
5. `spirv-opt --freeze-spec-const -O --canonicalize-ids` on a spec-constant
   module, compared with the `-D` module of the same values, differs only in the
   `WorkgroupSize` constant, the order of constants and the numbering of types.
   This is the basis of the "defaults are today's kernels" proof.
6. Specialization data is not in the SPIR-V, so the shader fingerprint does not
   change with parameters; the driver's pipeline cache keys on the create info
   **[I]**, so the on-disk cache gains entries per parameter set.

## 1. Kernel classes

Many literal 32s are quant block sizes (Q8_0, Q4_K sub-blocks), not lane counts,
and must not be parameterized.

The authority is now `crates/infr-vulkan/src/tuning/classes.rs`: every `.comp`
source has a class there, and a test fails when one is missing or when an
assignment disagrees with what the source uses (class 4 exactly the
cooperative-matrix kernels, class 2 only kernels with subgroup operations, class
5 none with any). Corrections S1 made to the lists below: `attn_pv_reduce` and
`attn_flash_combine` use no cooperative matrix (class 5a, not 4: the `attn_pv*`
and `attn_flash*` globs were too wide; `attn_flash_combine` only enables the
subgroup extension); `native_gemm*` in class 4 means the coopmat builds only
(`native_gemm`, `native_gemm_warp`, `native_gemm_f8cm_q8_0`,
`native_gemm_i8cm_q8_0`, `native_gemm_i8cm_kq`), the mmq/dp4a/fma ones are 5b;
`attn_combine` was unclassified and is class 3 (its `wexp[1024]` is the host's
`ATTN_MAX_CHUNKS`); `attn_ktile` uses no subgroup operation at all (still class
1). `moe_topk`, `wave64_probe` and `native_gemm_i8cm_kq` use subgroup operations
without including `wave64.glsl`.

- **Class 1 — already parameterized or width-agnostic:** `native_gemv_sg`
  (`params.glsl`), `spec_probe`, `native_gemv_id_multi_sg`, `native_mmv_mw`
  (`WARPS*SG`), `quant_q8_row`, `moe_topk`, `wave64_probe`, and the probe-only
  `attn_partial_dsplit` and `attn_ktile`. Selection goes through `caps.sg_pref`.
- **Class 2 — width only in local size, strides or per-subgroup arrays
  (mechanical):** `rmsnorm` (incl. `_wide`), `layernorm`, `softmax`,
  `native_gemv_id`, `native_gemv_id_multi`, `native_gemv_mrow`,
  `native_gemv_rm_v2`, `native_mmv_mrow` (the default AMD decode GEMV; its
  `MAX_SG` sizes partials for a minimum 8-wide subgroup), `dg_eb_sample`,
  `quant_f8_row`, `quant_q8` (lane = element of a Q8 block; blocks per workgroup
  is the knob, with a host group count and a drift test), `store_q8`,
  `deltanet_norm`, `deltanet_seq` (register arrays sized `kd/32`). The unpinned
  ones already run at whatever width the driver picks; which width AMD's Windows
  driver picks is **[U]**.
- **Class 3 — shape baked into a layout shared with the host or other kernels:**
  `attn_decode`, `attn_partial`, `attn_partial_mrows` (64 = two subgroups of 32;
  head dim 128 = 32 lanes × vec4; `sc[512]`; the chunk policy duplicated in GLSL
  and host; a partials layout `attn_combine` consumes), `attn_live`,
  `deltanet_gates` and `deltanet_scan` (chunk 32 is an algorithm parameter that
  changes numerics; `deltanet_gates` needs a scan in invocation order), `mla`
  (`MLA_SG_WIDTH`).
- **Class 4 — cooperative matrix:** the `gemm_*`, `native_gemm*` (f16, bf16, i8,
  f8, `_cm8`), `attn_flash*`, `attn_qk*`, `attn_pv*` kernels, `deltanet_prep`
  and the `coopmat_i8_layout` probe. Shapes come from the driver's enumerated
  matrix shapes; all pin 32; all are off on the wave64 path.
- **Class 5 — no subgroup operations:** (a) element-wise, gather and copy
  kernels where local size is the only, arbitrary, knob; (b) shared-memory tree
  or tiled kernels whose workgroup or tile is a real knob independent of width
  (the `native_gemm_mmq_*` family, `native_gemm_dp4a_kq`, `native_gemm_fma`,
  `attn_nc_fa`, the tree GEMVs, `native_gemv_f16_anyk*`, `native_gemv_f32*`,
  `attn_kv`, `lightning_indexer` and others).

**Where GCN loses time today [I]:** workgroups of 64 or more already fill each
wave under the emulation. The waste is workgroups of at most 32 invocations,
which leave half of each wave idle: `native_gemv_id_multi_sg`, `deltanet_seq`,
`deltanet_norm`, `deltanet_gates`, `store_q8`. The class-3 attention kernels are
the opposite case: their 32 is the head dimension, and two 32-lane halves of a
64-lane wave already is the natural algorithm there. They still get a native
64-lane form (S11), since the emulation goes.

## 2. Mechanism: spec constants for sizes, `-D` for code structure

- **Spec constants** for every size that only affects local size, loop bounds,
  strides, array sizes, rows or blocks per workgroup and split counts: one
  SPIR-V per (source, format, structural define), specialized at pipeline
  creation as `requiredSubgroupSize` and `W64` already are. Any value in the
  declared range can be swept without a rebuild, and the `_sg16` twins and probe
  width builds collapse.
- **`-D` variants stay** for quant format, `STREAMED`, `USE_RES`, `KV_BDA`,
  cooperative-matrix element types, any width-dependent clustered operation, and
  algorithm switches. Cooperative-matrix tile dimensions stay `-D`; the host's
  choice among those builds becomes an enum parameter in the table.
- A `-D` build per width instead would add roughly three quarters again to the
  module count **[I]**.

**Conventions.** Reserved `constant_id` ranges: 1000–1009 backend-global (1000
is `W64`); 1010–1019 standard shape parameters (1010 `P_SG`, 1011–1013
`P_WG_X/Y/Z`, 1014 `P_ROWS`, then `P_WARPS`, `P_BLOCKS`, `P_SPLITS`, `P_UNROLL`,
`P_TILE`); 1020–1099 further standard ones; 1100–1999 kernel-private. Only the
constants a kernel reads are declared, and the host supplies exactly those:
`P_SG`, `P_WG_X`, `P_ROWS`, and `P_WARPS`. A shared header
`shaders/params.glsl`, included after `wave64.glsl`, declares the constants from
per-kernel defaults, writes the local size in the double form, and derives
dependent sizes. The first kernel that needs a clustered add at a specialized
width adds a helper that switches over literal arms. The SPIR-V `SpecId` set is
the shader-side declaration; a unit test (`spec_tests`) holds it equal to what
the host supplies.

**Composition with the emulation.** A parameterized kernel specialized to 64
lanes runs with `W64` false, pinned 64, with plain subgroup operations. If its
resolved width is 32 on a wave64-only device, the host sets `W64` and today's
emulation runs. The emulation serves that case and the unconverted kernels only
until S17 removes it. Full subgroups are requested when the SPECIALIZED
`local_size_x` is a multiple of the pin.

## 3. Host side

The table and its resolution are built: `crates/infr-vulkan/src/tuning/` and
`docs/kernel-tuning.md`.

### 3.5 Tools: `infr tune`

- `show [--dev] [--json]`: the device header, the match key the table uses, the
  matched rows, then each parameter with its value and the level it came from. A
  short hash of the set goes in the device banner.
- `list [family]`: each tunable parameter with its range, default rule and the
  value on this device.
- `check [family]`: each family's known-answer or parity check at the resolved
  parameters.
- `sweep <family.param> --values … | --range …`: per value, a correctness gate
  (a failing value prints FAIL and is never ranked), an op-level microbench with
  values interleaved in one process, optionally model-level `infr bench` child
  runs; output is a table, a paste-ready report and a candidate row with
  provenance filled in.

## 4. Verification

- **Defaults are today's kernels.** (a) Structural, per converted family:
  compile the old source and the new one, freeze the new module's constants at
  the default values with `spirv-opt`, and diff; expected empty apart from the
  `WorkgroupSize` constant, the order of constants and the numbering of types.
  Then the driver's machine code at those values against the old build's: a
  difference is explained and fixed, or the kernel keeps its `-D` builds there
  ("No conversion costs speed" above). (b) Runtime, on both GPUs: the family's
  op-parity tests bit-identical to the old build at defaults, and the full GPU
  gate with its exact-token goldens, native and with `INFR_FORCE_WAVE64=1`. If a
  family drifts because the driver specializes differently **[U]**, keep a `-D`
  build for the default and use spec constants for non-default values. (c)
  Resolver: the snapshot test, and the per-op kernel-name list of a prefill and
  a decode identical before and after.
- **Across values:** bit-identical where the per-output summation order is
  unchanged, tolerance where a width change regroups a reduction; the
  decode-equals-verify contract (`mmv_row1_bit_identical`) holds under every
  pin.
- **Static test:** `subgroup_kernels_are_wave64_safe` learns the specialized
  local size and checks each allowed specialization; its width-agnostic list
  becomes a family attribute.
- **Performance guard:** defaults must not move pp512 or tg128 on either GPU
  beyond noise.

## 5. Slices

Each is green on Linux and Windows CI and needs no macOS verification.

A kernel slice (the kernel conversions, S6 to S8, S11 and S12 here, and S3 to S6
of [float-lineup](float-lineup.md)) is the kernels, their precision rows and
their per-kernel tests, with no routing, so several machines write them at once,
each owning the shader files it names. It lands off by default once its accuracy
cases pass on one of our GPUs with the width or lineup forced
(`docs/kernel-tuning.md`, "Subgroup width and rows of a `params.glsl` kernel").
Widths 8 and 16 are checked on the Xe1/MX550 laptop, 64 on any AMD GPU.

| #   | Slice                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Verification                                                                                                                                                                                                                                                                                                                             |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S2  | Contributor doc v0 (`docs/kernel-tuning.md`) and an issue form for tuning reports; links from the README and perf docs                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | reads true against S1                                                                                                                                                                                                                                                                                                                    |
| S4  | Left of `native_gemv_sg` on `P_SG`/`P_ROWS`: no wave64-only card has timed native 64. Every GPU here is done (`docs/kernel-tuning.md`, "Subgroup width and rows of a `params.glsl` kernel"). How to reach the kernel, and the old builds to compare with, are in [`subgroup-gemv-widths`](../backlog/subgroup-gemv-widths.md)                                                                                                                                                                                                                                                                                                                                                        | the `sg_gemv` cases and `measure_reduction_orders` (under `INFR_MEASURE=1`); machine code, or an A/B at both ends of the context range                                                                                                                                                                                                   |
| S5  | `infr tune sweep` and `check`, the parity and microbench harness, the report and row generator; doc v1                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | a sweep on both GPUs; a deliberately bad value shows FAIL and is never ranked                                                                                                                                                                                                                                                            |
| S6  | **Done (kernel slice, off by default at existing defaults):** Class 2 batch A decode GEMVs (`native_mmv_mrow`, `native_gemv_mrow`, `native_gemv_id`, `native_gemv_id_multi`, `native_gemv_id_multi_sg`, `native_gemv_rm_v2`, `native_mmv_mw`) converted to `params.glsl` with `P_WARPS` (`constant_id = 1015`) and `P_WG_X` (`constant_id = 1011`) added to `params.glsl`, `spec.rs`, `spec_tests`, and `subgroup_kernels_are_wave64_safe`. Live RX 7900 XTX verified at default `P_SG = 32` (native and wave64-emulated bit-identical, `mmv_row1_bit_identical` exact) and native `P_SG = 64` (`W64 = false`) across all 7 kernels (`decode_gemv_sg_tests`)                         | RX 7900 XTX RADV live parity passed (`P_SG = 32` bit-identical, native `P_SG = 64` verified, `mmv_row1` exact at both 32 and 64); widths 8/16 on Intel Xe1 and GCN perf guard unchecked here                                                                                                                                             |
| S7  | **Done (kernel slice, off by default at existing defaults):** Class 2 batch B norms, softmax, and quantizers (`rmsnorm`, `add_rmsnorm`, `act_quant`, `layernorm`, `softmax`, `quant_q8`, `store_q8`, `quant_f8_row`, plus `kv_q8_store.glsl` for 32-element block scales) converted to `params.glsl` using `P_SG` / `P_WARPS` / `P_WG_X`, with `quant_q8`'s blocks-per-workgroup derived from `P_WG_X >> 5` and `store_q8` handling two 32-element blocks per 64-lane wave. Live RX 7900 XTX verified at default `P_SG = 32` (native and wave64-emulated bit-identical) and native `P_SG = 64` (`W64 = false`) across norms, softmax, and quantizers (`norm_softmax_quant_sg_tests`) | RX 7900 XTX RADV live parity passed (`P_SG = 32` bit-identical, native `P_SG = 64` verified across norms/softmax/quantizers, `quant_q8` and `store_q8` bit-identical at 32/64 and alternate blocks-per-wg); `quant_f8_row` statically validated (RX 7900 XTX lacks fp8 e4m3); widths 8/16 on Intel Xe1 and GCN perf guard unchecked here |
| S8  | **Done (kernel slice, off by default at existing defaults):** Class 2 batch C small-workgroup DeltaNet and KDA kernels (`deltanet_norm`, `deltanet_gates`, `deltanet_seq` incl. `-DQ8`, `deltanet_decode` incl. `-DQ8`, `kda_seq`, `kda_decode`) converted to `params.glsl` (`P_SG` for single-subgroup workgroups, `P_SG`/`P_WARPS`/`P_WG_X` for 16-warp `-DQ8` builds; `deltanet_gates` packs two 32-token chunks per 64-lane subgroup with independent half-scans). Wired through `kernel_params`, `spec_tests`, `tuning/classes.rs`, and `deltanet_sg_tests`                                                                                                                     | RX 7900 XTX RADV live parity passed (`P_SG = 32` native vs wave64-emulated bit-identical; native `P_SG = 64` verified across all 6 kernels including `-DQ8` and `deltanet_gates` bit-identical); widths 8/16 on Intel Xe1 and GCN perf guard unchecked here                                                                              |
| S9  | Rows for the two local GPUs from sweeps of everything converted so far, native 32 against native 64 against unpinned included                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | the protocol below                                                                                                                                                                                                                                                                                                                       |
| S11 | **Done (kernel slice, off by default at existing defaults):** Class 3 attention split family (`attn_decode`, `attn_partial`, `attn_partial_mrows`, and `attn_combine -DQ8`) converted to `params.glsl` (`P_SG`/`P_WARPS`/`P_WG_X` for the 64-thread pass-1 kernels; `P_SG` for `attn_combine -DQ8`). Native `P_SG = 64` spreads the head dimension across all 64 lanes (1 scalar/lane at `hd=64`, 1 `vec2`/lane at `hd=128`, 1 `vec4`/lane at `hd=256`, 2 `vec4`/lane at `hd=512`; two 32-element Q8 blocks per 64-lane wave in `attn_combine -DQ8`). Wired through `kernel_params`, `spec_tests`, `tuning/classes.rs`, and `attn_split_sg_tests`                                    | RX 7900 XTX RADV live parity passed (`P_SG = 32` native vs wave64-emulated bit-identical; native `P_SG = 64` verified against `P_SG = 32` and host reference across all 4 shaders, `attn_combine_q8` bit-identical); widths 8/16 on Intel Xe1 and GCN/gemma-3-12b perf guard unchecked here                                              |
| S12 | Class 5b in batches, as Intel or NVIDIA numbers ask for it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | parity; perf guard                                                                                                                                                                                                                                                                                                                       |

**S14 (Done): devices only 4, 8 or 16 wide.** `caps::subgroup_mode` now accepts
devices whose largest usable subgroup width is `8` or `16` natively
(`SubgroupMode::Narrow`, logging an untested-class startup warning), refuses
width-4-only devices by default naming `kernels.vulkan.subgroup_width=4`
(`INFR_SUBGROUP_WIDTH=4`), and honors `kernels.vulkan.subgroup_width` (`4`, `8`,
`16`, `32`, or `64`) alongside `force_wave64` to force any supported narrower
width or native `64` on a wider device. Verified by unit tests in `caps_tests`,
`subgroup::tests`, `tuning::tests`, and `spec_tests`; live Intel Xe1 forced to
`8`/`16` remains unchecked on this box.

**S15 (Done for C1 native-width dispatch; no-subgroup fallback route still
open):** All converted `C1` `params.glsl` kernels (S4 `native_gemv_sg`, S6
decode GEMVs, S7 norms/softmax/quantizers, S8 DeltaNet/KDA, S11 attention split
family) now route through the device's resolved native subgroup width (`P_SG` /
`P_WARPS` / `P_WG_X`), capping `P_WARPS` against
`maxComputeWorkGroupInvocations`, `maxComputeWorkGroupSize[0]`, and
`maxComputeWorkgroupSubgroups`. On wave64-only (GCN) cards and under
`force_wave64` / `subgroup_width=64`, converted `C1` kernels run natively at
`P_SG = 64` (`W64 = false`) while unconverted `C2`/`C3` kernels remain safely on
`wave64.glsl` until S17 removes it. Verified live on RX 7900 XTX RADV at native
`P_SG = 64`. The width-1 / no-subgroup-ops fallback route stays open until a
device needing it is tested.

**S16 (Done): defaults that match the hardware.** `device.sg_pref`,
`gemv_sg.width`, and `attn_mrows.subgroup` default to native `64` on wave64-only
(GCN) devices, `32` on RDNA and NVIDIA, `16` where appropriate on Intel
(preserving every tested RDNA3/4, Xe1, and MX550 snapshot), and `subgroup_max`
on narrower-only devices (`4`, `8`, `16`). Verified by `tuning::tests` across
all 13 checked-in fixtures (only `rx580-gcn-radv` moves to `64`) and synthetic
narrow-16/8/4 fixtures.

**S17 (Done): remove the wave64 emulation.** Deleted `shaders/wave64.glsl`,
`shaders/wave64_probe.comp`, `WAVE64_SPEC_ID` (`W64`), `EMULATED_WIDTH`,
`SubgroupMode::Wave64`, `check_wave64_layout`, and `run_wave64_probe`.
`params.glsl` now declares the subgroup extensions directly; the remaining 16
Class-4 cooperative-matrix `.comp` shaders and `kv_q8_store.glsl` no longer
include `wave64.glsl`; `SubgroupMode::Native { width: 64, forced }` handles
wave64-only devices and `force_wave64` / `subgroup_width=64` natively at 64
lanes. `spec_tests` and `subgroup_kernels_are_wave64_safe` verify that every
non-coopmat subgroup kernel is either `params.glsl`-specialized (with its pinned
width equal to its specialized width and 64-aligned at `P_SG = 64`) or
width-agnostic. Live RX 7900 XTX RADV parity verified via `params_wave_parity`.

Class 4 gets no slice: its tile shapes stay builds, and the host's choice among
them becomes a variant parameter in the table (S1, S10).

**Thresholds S1 did not migrate**, because no device rule chooses them today and
each is a measurement away from mattering: `MMV_MIN_ELEMS`, the `2 << 20` mmv_mw
floor, the wide-tile grid floor, the dense small-tile bands, the dp4a KQ row
floor, the split-K clamp of 8, and the integrated ubatch rows and submit
splitter (not kernel parameters); the flash tile's shared-memory pick is a
limit, not a choice. All of these thresholds are now parameters (`7e755dd1`
migrated `mmv_mw.min_elems`, `gemm_warp.wide_min_grid`, `gemm_warp.bm32_max_m`
and `bm16_max_m`, `gemm.dp4a_kq_min_rows`, `split_k.max_splits`; a follow-up
promoted `MMV_MIN_ELEMS` to `mmv_decode.min_elems` and `mla.sg_width` to a
tunable subgroup-width pin). `attn_split.{target_chunks,min_chunk,max_chunk}`,
`attn_decode.{dsw,wg}`, `quant_q8.blocks_per_wg`, and `deltanet_seq.ncol` remain
reported as `fixed`.

**S13: every kernel and perf switch through `INFR_TUNE`, with no aliases.** An
audit of every `INFR_*` read on 2026-11-29 found the kernel switches split three
ways: tuning parameters, aliases of them (22 config paths in `TUNE_ALIASES`),
and plain `kernels.vulkan.*` config keys that `infr tune show` and the tuning
hash never see. The tolerance harness saw only part of the environment:
`carry_gpu_knobs` in `crates/infr-testkit/src/gpu_env.rs` copied `force_wave64`,
the rows switch, the coopmat and int8-dot masks, the aliases and the `INFR_TUNE`
entries, and test helpers read `INFR_DEV` raw. Since S13a it also carries the
tuning file, the disabled rows and the f16 mask, the rows switch only when the
environment sets it, and the helpers read `INFR_DEV` (and the CPU goldens'
`INFR_CPU_OP_HASH` and `INFR_CPU_MAX_TIER`) through the config's environment
layer; the plain `kernels.vulkan.*` keys still do not reach it. Pre-1.0 there is
no backward compatibility (`AGENTS.md`), so each slice deletes the old key, env
variable and manifest row outright, adds the parameter, regenerates the
snapshots, adds a default-and-override test over the fixtures plus a test that
the removed variable is not read, a GPU bit-identity test for an A/B switch (or
tolerance rows where it changes accuracy), and the docs, with a `Breaking` entry
for anything v0.3.0 shipped. In order:

| #    | Slice                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S13c | **Done:** `nc_fa` → `attn_nc_fa.enabled`. Deleted `kernels.vulkan.nc_fa`, `INFR_NC_FA`, and its manifest row; wired `attn_nc_fa.enabled` (`bool`, default `true`) through `Tuning`, `nc_fa_admits`, `static_route_with`, and `attn_scratch_grows_with_depth`; regenerated snapshots and updated `config` / `tuning` / `adapter` tests and docs                                                                                                                                                                                                                                                                                                        |
| S13e | **Done for `mmv_o4`, `mmv_m4`, `mrow16`, and `mmv_decode`:** deleted `kernels.vulkan.mmv_o4` / `INFR_MMV_O4` outright (`mmv_mrow.o4_*` already express it); migrated `mmv_m4` → `mmv_mrow.m4` (`bool`, default `true`) and `mrow16` → `mmv_mrow.m16` (`bool`, default `true`); folded `mmv_decode` (`INFR_MMV_DECODE`) into `mmv_decode.enabled` (default `false`); earlier `mmv_mw.fuse_quant` and `mmv_mrow.prefill_int8@dtype` already landed. The shared `kernels.vulkan.mmv` and `kernels.vulkan.mrow` switches (which also gate `kq_warp`/`q2_warp` and `f16`/`f32` multi-row GEMVs) stay for S13j / follow-up                                  |
| S13f | **Done:** GEMM tiles: earlier `gemm_warp.{wide_tile, direct_a, bm32_max_m, bm16_max_m}` replaced `gemm_wide_tile`, `gemm_direct_a`, `small_bm` and `bm16`; `gemm_warp.enabled` (`bool`, default `true`) and `gemm.mmq_fallback` (`bool`, default `true`) now replace `kernels.vulkan.gemm_warp` / `INFR_GEMM_WARP` and `kernels.vulkan.mmq_fallback` / `INFR_MMQ_FALLBACK`, wired through `Tuning`, `recorder`, `adapter` (`linear_route`, `arena_scratch`), and tests, with config/tuning/snapshot tests and docs updated                                                                                                                            |
| S13g | **Done:** Attention: earlier `attn_flash.{warp, stage, dequant, kv_bda}`, `attn_nonfa.{qk_warp, pv_warp}`, `mla.sg_enabled`, `attn_mrows.mode`, and `attn_decode.enabled` replaced their switches; `attn_split.hd_spec` (`bool`, default `true`) and `kv.inline_decode` (`bool`, default `false`) now replace `kernels.vulkan.attn_hd_spec` / `INFR_ATTN_HD_SPEC` and `kv.inline_decode` / `INFR_KV_INLINE`, wired through `Tuning`, `recorder`, `adapter`, `eligibility`, and `arena_scratch`, with config/tuning/snapshot tests and docs updated                                                                                                    |
| S13i | **Done:** Folded `device.submit_dispatches` (`INFR_SUBMIT_DISPATCHES`) into `submit.initial_dispatches` (`0..=usize::MAX`); an explicit non-default `0` (`submit_split_kill_switch` via `INFR_TUNE`, `[kernels.vulkan.tune]`, `--set`, tuning file, or row) acts as the kill switch that prevents measurement from arming the splitter and disables the work bound, distinguished from the derived discrete `0` default                                                                                                                                                                                                                               |
| S13j | **Done:** The f32 GEMV switches and the default-off coopmat opt-ins: earlier `gemm_bf16cm.enabled`, `gemm_f8cm.enabled` and `gemm.i8_coopmat_q8` replaced their `kernels.vulkan` switches and `gemm.cm8` replaced `kernels.vulkan.coopmat_8x8` (the device probe picks the f16 tile after the tuning set resolves); `gemv_f32.mrow` (`bool`, default `true`) and `gemv_f32.v4` (`bool`, default `true`) now replace `kernels.vulkan.f32_mrow` / `INFR_F32_MROW` and `kernels.vulkan.f32_v4` / `INFR_F32_V4`, wired through `Tuning` and `recorder` (`linear_f32_kernel` / `f32_gemv_kernel_name`), with config/tuning/snapshot tests and docs updated |

**Stay config, not tuning (owner decision, 2026-12-11):** capability masks stay
config; opt-ins and kernel choices are tuning. This supersedes
[reference-kernels](reference-kernels.md)'s `device.i8_dot` / `device.coopmat`
design: capability masks (`coopmat`, `f16`, `force_wave64`, `i8_dot`) are for
simulating hardware without those features, while per-route tuning parameters
cover perf turn-offs and the reference tier's kernel choices. A mask makes the
backend behave like a device without the feature, whereas a tuning parameter
chooses between correct kernels on the hardware present (`gemm.cm8` showed even
a probe-read opt-in can move: the probe resolves tuning first, picks the tile
twice — once without the opt-in for the tuning facts — and `settle_gemm_cm8`
turns it off where unusable). Specifically:

- **Device capability masks applied in the probe (for hardware simulation):**
  - `coopmat` (and `f16`, `force_wave64`): the device facts that select tuning
    rows depend on them, so a tuning parameter would choose its own rows; and
    masking `coopmat` must also switch on the tiers that run only where coopmat
    is absent (`nc_gemm_choice` — where `prefill_is_f32_only` also consults
    `moe_prefill_runs_int8`, which itself reads `moe.small_m` and `caps.i8_dot`,
    not coopmat — and `nc_fa` admission). Computing the facts unmasked and
    masking afterwards (the `cm8` trick) would give a coopmat device's rows with
    coopmat kernels missing — no real device — so it would no longer simulate
    one. Among the default coopmat tiers, `deltanet.prefill_mode` already routes
    around DeltaNet's coopmat `ChunkedSplit` path (`deltanet_route` takes it
    only when `mode != Chunked && f16_coopmat`); the f16-operand prefill GEMM /
    `native_gemm_f16` (tuning `gemm_warp.enabled` only) and coopmat flash /
    non-flash attention have no tuning off switch today, so routing around them
    still needs the mask; per-tier coopmat switches (true runs the coopmat tier)
    belong with S13f/S13g.
  - `i8_dot`: stays a config mask (`kernels.vulkan.i8_dot` / `INFR_I8_DOT=0`,
    applied in the probe with the integer-dot feature and extension left off the
    device) — the single simulation mask, matching `coopmat` and `f16`, while
    per-route tuning parameters cover perf turn-offs.
  - `push_desc`: capability/binding mask controlling how dispatches bind their
    buffers.
- **Other non-tuning config:** graph switches read across backends (`replay`,
  `gpu_pos`, `fuse_add`, `qkv_fuse`, `gated_rmsnorm`, `spec.*`), the Metal and
  CPU switches (no tuning layer there), and paths, budgets, profiling, debug and
  serving.

**S9 protocol.** Quiet machine: run the baseline five times interleaved first
and abort if its spread exceeds 3%. Warm pipeline cache; discard the first
repetition; op microbenches interleave values in one process; model benches are
separate processes with a cooldown, candidates interleaved, never in blocks.
Decode GEMVs on tg128 at depth 0 and 4096 (Qwen3-1.7B Q4_K_M, SmolLM3-3B);
attention on gemma-3-1b tg128 at depth; DeltaNet on Qwen3.5-0.8B; prefill
parameters on pp512. Noise is the larger of the baseline's interquartile spread
and the difference between two independent baseline rounds; a value is better
only if its median improves by more than max(2 × noise, 1.5%) in two independent
rounds without regressing the other metric. A tuned value must also pass the
parity checks and the goldens on that device; a value that changes a golden is
rejected for existing devices.

## 7. Risks, non-goals, what must not change

- **Must not change:** wave32 behaviour bit for bit on the RX 7900 XTX and the
  integrated GPU; decode equal to verify under any pin. The `wave64.glsl`
  emulation and its `wave64_probe` startup check stay until S17 removes them.
- **Non-goals:** cooperative-matrix shapes as free parameters; DeltaNet's chunk
  length (it changes numerics); spec-constant cluster sizes; converting class 5a
  without a measurement asking for it.
- **Risks:** a driver specializing to different machine code than the `-D`
  compile **[U]**; register-pressure cliffs at wider rows, which only the
  sweep's timing can see; the on-disk pipeline cache growing during sweeps;
  contributed rows nobody here can verify (marked, logged, and switchable off).
- **Needs real GCN hardware (issue 94):** how fast native 64 is, and whether GCN
  drivers list compute among the required-subgroup-size stages. Native 64
  becomes the GCN default on its accuracy checks alone (S16).
