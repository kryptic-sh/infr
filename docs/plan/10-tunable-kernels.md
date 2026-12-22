# 10 — Vulkan kernels with per-device tunable parameters

Every hardware-shaped number in a Vulkan compute kernel (workgroup size,
subgroup width, rows per group, tile sizes, split counts) becomes a parameter
chosen per device at pipeline creation, so tuning for a card means choosing
values in one central table, not writing a shader. People with other hardware
can sweep the values on their card and send the result as a small data change.

Scoped on 2026-11-17 by reading every shader and its host dispatch, with a few
throwaway `glslc`/`spirv-opt` experiments (shaderc 2026.3). Tags: **[R]** read
or run, **[I]** inferred, **[U]** unknown until measured.

**Status:** S1 (the table, the resolver, `infr tune show/list`, the fixtures),
S3 (the specialization-constant mechanism) and the S4 conversion of
`native_gemv_sg` shipped (`docs/kernel-tuning.md`, "Subgroup width and rows of a
`params.glsl` kernel"), S13a, S13b and S13h shipped; S13k shipped 2026-12-12
(steps (a)-(d): the route map, the four per-route switches `gemm.mmq`,
`mmv_mrow.enabled`, `moe.int8_experts` and `mmv_decode.enabled`, the Intel
no-regression check, and the `device.i8_dot` deletion); S10 moved to plan 20.
Left from S13k: the paged `moe.int8_experts` arm is wired but not behaviourally
tested, because the test needs a paged arena. What remains is below. The slice
write-ups are in `git log` for this file; `crates/infr-vulkan/src/tuning/` and
`infr tune list` describe the tree.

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

Today `caps::subgroup_mode` refuses a device that can pin neither 32 nor 64, so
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
  width gets its own emulated order and per-kernel case (plan 41's descriptors);
  no bound is widened for one.
- **Shared memory and workgroup limits** shrink with the class of device that is
  only 4, 8 or 16 wide: a tile that does not fit falls to the next one by the
  existing limit checks, and the smallest must fit the Vulkan minimum (16 KiB,
  128 invocations).
- **The default is the width that matches the hardware (owner, 2026-12-22)**,
  once that width is ready: 64 on wave64-only AMD (GCN), 32 on RDNA and NVIDIA,
  16 on Intel, and the device's own width where it has one. It is a derived
  default in `families.rs`, from the vendor, the architecture and the reported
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
- **New kernels are born with it:** plan 16's float kernels use S3's mechanism.

## 0. Constraints from the toolchain

### What glslang and SPIR-V allow [R]

1. `layout(local_size_x_id = N)` compiled for SPIR-V 1.6 emits `LocalSizeId`,
   which needs the `maintenance4` device feature; compiled for SPIR-V 1.5 it
   emits a `WorkgroupSize`-decorated specialization constant that overrides the
   literal `LocalSize`. `build.rs` targets 1.5 for every source that includes
   `params.glsl`, so no feature is required, and `spirv::local_size_with` reads
   the constant.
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
  `attn_nc_fa`, the tree GEMVs, `linear_*`, `attn_kv`, `lightning_indexer` and
  others).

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
`P_SG` and `P_ROWS` today. A workgroup of several subgroups needs a
subgroups-per-workgroup constant, which `params.glsl` does not have yet. A
shared header `shaders/params.glsl`, included after `wave64.glsl`, declares the
constants from per-kernel defaults, writes the local size in the double form,
and derives dependent sizes. The first kernel that needs a clustered add at a
specialized width adds a helper that switches over literal arms. The SPIR-V
`SpecId` set is the shader-side declaration; a unit test (`spec_tests`) holds it
equal to what the host supplies.

**Composition with the emulation.** A parameterized kernel specialized to 64
lanes runs with `W64` false, pinned 64, with plain subgroup operations. If its
resolved width is 32 on a wave64-only device, the host sets `W64` and today's
emulation runs. The emulation serves that case and the unconverted kernels only
until S17 removes it. Full subgroups are requested when the SPECIALIZED
`local_size_x` is a multiple of the pin.

## 3. Host side

### 3.1 One central place: `crates/infr-vulkan/src/tuning/`

- `families.rs` (Rust): one descriptor per kernel family with its parameters
  (name, kind: spec constant / host value / build variant / pin, declared range,
  qualifier axis such as dtype), the DERIVED generic default as a function of
  the device's facts, a validator, and the functions that turn parameters into
  local size, shared-memory bytes and group counts.
- `table.toml` (data, compiled in): every VALUE, as generic overrides and
  device-class and device rows with provenance. Contributors edit this file
  only. The same parser loads a user's file at run time, so a row can be tried
  without rebuilding.
- `resolve.rs` and `report.rs`.

The device's facts are gathered once at backend creation: vendor, `DeviceArch`,
driver id and version, device id, name, integrated, VRAM, compute units,
subgroup range, required-subgroup-size stages, the compute workgroup limits
(including `maxComputeWorkgroupSubgroups`), cooperative-matrix shapes, wave64
mode.

### 3.2 Resolution: most specific wins, per parameter

1. Built-in generic default (derived from the device's facts).
2. Class rows: vendor plus architecture, driver, integrated, subgroup range or
   compute-unit range.
3. Device rows: vendor plus PCI device ids (or a name pattern, discouraged),
   optionally a driver and version range.
4. The user's tuning file (`kernels.vulkan.tuning.file` / `INFR_TUNE_FILE`).
5. Config (`[kernels.vulkan.tune]`).
6. Environment (`INFR_TUNE="family.param=value,…"`).
7. Command line (`--set kernels.vulkan.tune.…`).

A row sets only the parameters it names; the rest fall through. Device rows beat
class rows; within a level the row matching more key fields wins; two built-in
rows that tie on a fixture and disagree fail the table test. Existing knobs
(`flash_splits`, `pv_splits`, `mmv_mw_warps`, `gemv.*`, `moe_small_m`,
`flash_min_rows`, `flash_bm32`, `device.subgroup_pref`) become aliases of the
matching parameter. `kernels.vulkan.tuning.rows = false` uses defaults only, and
`kernels.vulkan.tuning.disable = [ids]` drops named rows. A row marked
`verified = "contributor"` logs once at startup that it is in use and how to
turn it off.

### 3.3 One source of truth

A typed per-family parameter struct is resolved once per backend. The recorder
hands the same struct to pipeline creation (which builds the specialization
info, merged with `W64`, and the pin) and to the family's group-count and
scratch-size functions, so the shader receives the number the host divides by.
The kernel cache key becomes (name, parameter key).

### 3.4 Validation at startup

Per family: value in range; specialized local size and invocation count within
the device limits; pin within the subgroup range and compute among the
required-subgroup-size stages; invocations within pin × subgroups per workgroup;
full subgroups only where the local size divides; shared memory within the
limit; family constraints. A ROW value that fails is dropped with a warning and
falls through, so a bad row cannot brick a device; a USER value that fails is a
hard error naming the key. No known-answer dispatch at every startup (init
latency); it is `infr tune check`, and mandatory inside a sweep.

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

### 3.6 Table schema and tests

```toml
[[row]]
id = "amd-rdna3-amdwin"
match = { vendor = "amd", arch = "AmdRdna3", driver = "AMD_PROPRIETARY" }
verified = "maintainer"            # or "contributor"
source = { by = "…", device = "…", driver = "…", date = "…", command = "…", evidence = "…" }
params = { "gemv_sg.rows" = 2, "mmv_mw.decode_int8@q4_k" = false }
```

Tests: schema; every parameter exists and is in range; every row names a vendor
and at least one more key field and never matches the `unknown` fixture; no
ambiguous ties; every row cites its source; each family's spec parameters equal
the `SpecId` set of every build; and a snapshot test that resolves the full set
for fixture devices (the two local GPUs under each driver, a GCN card, Intel,
NVIDIA, unknown) against checked-in files. A PR adding a row may only change the
snapshots of fixtures its key matches: "a row cannot change defaults for
hardware it does not name", made mechanical.

### 3.7 Ladder values

Some parameters are not one number: the best value moves as the work grows.
`attn_split.decode_gqa_heads` is the first — one query head a workgroup while a
layer's K/V fits the GPU's last-level cache, more past it. Such a parameter
resolves to a **ladder** (`crates/infr-vulkan/src/tuning/ladder.rs`): steps from
a threshold to a value, written `value@threshold;value@threshold;…`, e.g.
`1@0;2@1;4@4`. A threshold is a multiple of the parameter's unit and may be a
decimal to three places; the first is 0 and they ascend. `auto` selects the
parameter's built-in ladder, and a fixed number sets every step alike. Steps are
separated by `;` because the tuning lists (`INFR_TUNE`, the `--set` list) split
their entries on `,`.

The typed value is `ladder::Schedule` (`Auto | Fixed | Ladder`). A consumer
evaluates it with the live measurement and the unit:
`Schedule::eval(&builtin, measure, unit)` returns the step in force.
`attn_decode_gqa_heads` passes the layer's K and V bytes together and
`device.llc_bytes` as the unit; a later adopter can pass a depth in tokens
(unit 1) or a model size. The value is a string parameter (`Ty::Schedule`), so a
row, the tuning file, config, `INFR_TUNE` and `--set` all carry it, it parses to
one canonical spelling, and the tuning hash covers that spelling. A fixed value
or a ladder at a user level overrides a row. For `attn_split.decode_gqa_heads`,
the generic default was later promoted to `2` (cross-tier win), while `auto`
remains selectable via `INFR_TUNE`, config, `--set`, or a table row.

Tests: the parser round-trips every spelling it writes and refuses a malformed
ladder; the evaluator's bands and unit scaling; the consumer's clamping to the
builds that exist; and the resolved default/override/row order in
`tuning::tests`.

**Next adopters.** `attn_nc_fa.gqa_heads` (prefill; the recorder knows the
prefix length and layer dims, and a prefill forward is recorded per execute, so
no replay tape to re-record), then the decode chunk
(`attn_split.decode_min_chunk`), the prefill flash tile and the GEMM split-K
picks.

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

| #   | Slice                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Verification                                                                                                              |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| S2  | Contributor doc v0 (`docs/kernel-tuning.md`) and an issue form for tuning reports; links from the README and perf docs                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | reads true against S1                                                                                                     |
| S4  | Left of `native_gemv_sg` on `P_SG`/`P_ROWS`: widths 8 and 16 checked on the Xe1; its accuracy cases on the RX 7900 XTX, the RX 9060 XT, the MX550 (width 32) and AMD's Windows driver; which reading of its sums each driver compiles (RADV on Raphael, Mesa 26.3.2, runs the fused one bit for bit: the unfused one differs on 89 of 131 and 51 of 67 outputs at width 32, 92 of 131 and 50 of 67 at 64); no-slower on the drivers unchecked so far (RADV on the RX 7900 XTX, RX 9060 XT and RX 580; AMD's Windows driver; ANV on the Xe1; NVIDIA on the MX550), only RADV on Raphael having been checked (machine code identical at width 32, native 64 untimed). By default the route reaches the kernel in routed-expert Q6_K models on the XTX, 9060 XT and Raphael (`mmv_mw.moe_float`), only for streamed weights in such models on the MX550 and Xe1, and only for streamed weights on the RX 580. With a dense model `infr bench` reaches it only with `INFR_TUNE=mmv_mw.decode_int8@q6_k=false` (XTX, 9060 XT, Raphael), plus `gemv.kq_warp=false,gemv.kq_fma=false` (MX550, Xe1), or with `gemv.kq_fma=false` (RX 580). The old builds to compare with are listed in B-SG-GEMV-SPEC-UNTIMED | the `sg_gemv` cases and `measure_reduction_orders`; `decode_gemv_bw`'s SG columns; A/Bs at both ends of the context range |
| S5  | `infr tune sweep` and `check`, the parity and microbench harness, the report and row generator; doc v1                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | a sweep on both GPUs; a deliberately bad value shows FAIL and is never ranked                                             |
| S6  | Class 2 batch A: the decode GEMVs (`native_mmv_mrow`, `native_gemv_mrow`, `native_gemv_id*`, `native_gemv_rm_v2`, `native_mmv_mw`) with a pin parameter. `native_mmv_mrow`, `native_gemv_mrow`, `native_gemv_id` and `native_mmv_mw` run several subgroups a workgroup: the first of these slices adds the subgroups-per-workgroup constant to `params.glsl`, `spec.rs` and `spec_tests`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | equivalence; bit-identity at defaults; tolerance across pins; the decode-verify contract per pin; perf guard              |
| S7  | Class 2 batch B: norms, softmax (after S6's subgroups-per-workgroup constant), quantization (`quant_q8`'s blocks per workgroup as the one-source group-count exemplar)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | as S6                                                                                                                     |
| S8  | Class 2 batch C: the small-workgroup DeltaNet kernels                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Qwen3.5-0.8B; GCN gated                                                                                                   |
| S9  | Rows for the two local GPUs from sweeps of everything converted so far, native 32 against native 64 against unpinned included                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | the protocol below                                                                                                        |
| S11 | Class 3: the attention split family, at every width: a native 64-lane form spreads the head dimension over all 64 lanes, in place of two halves of 32 (chunk policy as push constants read by `attn_live`, `SC_MAX`, workgroup size, the per-key reduction width)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | parity; gemma-3-12b at d16384/d32768 (`docs/perf/vulkan-long-context.md`, "Why the `attn_decode` gains are model-shaped") |
| S12 | Class 5b in batches, as Intel or NVIDIA numbers ask for it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | parity; perf guard                                                                                                        |

**S14: devices only 4, 8 or 16 wide.** Once S6, S7 and S11 are in,
`caps::subgroup_mode` accepts them: 8 and 16 by default once S16's condition
holds, with a line at start that the card's class is untested, and 4 under an
opt-in width setting. That setting, beside `force_wave64`, also forces a
narrower width on a device that has it. Checks: the whole tolerance gate on the
Xe1 forced to 8 and to 16, and a CPU test that every kernel a model can reach
resolves to a build on a fixture of each width.

**S15: no usable subgroup.** A route of kernels without subgroup operations
(class 5, plus shared-memory reductions for what has none) for width 1, for a
device without subgroup size control and for one without the arithmetic
operations. Checks: the tolerance gate with the operations masked off. Opt-in
until a device that needs it has run it.

**S16: defaults that match the hardware**, by the rule in "Every subgroup
width". Checks: a test over the device fixtures that names the width each kernel
family resolves to; the tolerance gate on each of our GPUs whose default moves;
the A/B on the Xe1. RDNA and NVIDIA already run 32, so their fixtures must not
change.

**S17: remove the wave64 emulation.** Once every subgroup kernel a wave64-only
device can reach has a native 64-lane form: delete `wave64.glsl`, `W64`,
`SubgroupMode::Wave64` and `wave64_probe`, and make `force_wave64` pin
native 64. What a kernel gets wrong at 64 is fixed, not sent back to 32. Checks:
a CPU test that, for each fixture and width, every reachable subgroup kernel's
pinned width is the width it was specialized for; the tolerance gate with 64
forced on the RX 7900 XTX and Raphael.

Class 4 gets no slice: its tile shapes stay builds, and the host's choice among
them becomes a variant parameter in the table (S1, S10).

**Thresholds S1 did not migrate**, because no device rule chooses them today and
each is a measurement away from mattering: `MMV_MIN_ELEMS`, the `2 << 20` mmv_mw
floor, the wide-tile grid floor, the dense small-tile bands, the dp4a KQ row
floor, the split-K clamp of 8, and the integrated ubatch rows and submit
splitter (not kernel parameters); the flash tile's shared-memory pick is a
limit, not a choice. Of these only `MMV_MIN_ELEMS` is still a constant:
`7e755dd1` made the rest parameters (`mmv_mw.min_elems`,
`gemm_warp.wide_min_grid`, `gemm_warp.bm32_max_m` and `bm16_max_m`,
`gemm.dp4a_kq_min_rows`, `split_k.max_splits`). `attn_split.*`, `mla.sg_width`
and `quant_q8.blocks_per_wg` are still reported as `fixed`.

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

| #    | Slice                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| S13c | `nc_fa` → `attn_nc_fa.enabled`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| S13d | The gate's int8 set: `gemm.mmq`, `mmv_mrow.enabled`, `mmv_mw.decode_int8@dtype` (today's per-format vendor policy as its default), and delete the dead `mmv_mw.warps@dtype` in the same slice. **Done:** `mmv_mw.decode_int8@dtype` replaces `kernels.vulkan.mmv_mw` / `INFR_MMV_MW` (the old unset set as its default, the gate's Float class pins it off), and `mmv_mw.warps@dtype` is deleted with the dead `linear_mmv_mw` arms and `unified_mmv_row1`. `gemm.mmq` and `mmv_mrow.enabled` exist too (`tuning/families.rs`), so S13d is done; the legacy config key `kernels.vulkan.mmq` that also gated the coopmat Q4_K mmq arm is removed, and `gemm.mmq` alone gates it |
| S13e | Delete `mmv_o4` (the `o4_*` parameters already express it); the mrow sub-switches `mmv_mrow.m4`, `.m16`, `.int8`, `.decode`, and `mmv_mw.fuse_quant`. **Partly done:** `mmv_mw.fuse_quant` replaces `kernels.vulkan.mmv_fuse_quant` / `INFR_MMV_FUSE_QUANT`, and `mmv_mrow.prefill_int8@dtype` is the ordinary-prefill int8 set; the rest are open                                                                                                                                                                                                                                                                                                                             |
| S13f | GEMM tiles: a `gemm_tile` family (`warp`, `wide`, `small_bm`, `bm16`, `direct_a`, `mmq_fallback`). **Partly done:** `gemm_warp.{wide_tile, direct_a, bm32_max_m, bm16_max_m}` replace `gemm_wide_tile`, `gemm_direct_a`, `small_bm` and `bm16`; `gemm_warp` itself and `mmq_fallback` are open                                                                                                                                                                                                                                                                                                                                                                                 |
| S13g | Attention: `attn_flash.warp`/`stage`/`dequant`/`kv_bda`, `attn_pv.qk_warp`/`warp`, `attn_split.mrows` with its thresholds, `decode_spec`, `hd_spec`, `kv_inline`, `mla.sg` (tolerance, not bit-identical). **Partly done:** `attn_flash.{warp, stage, dequant, kv_bda}`, `attn_nonfa.{qk_warp, pv_warp}`, `mla.sg_enabled`, `attn_mrows.mode` and `attn_decode.enabled` replace their switches; `hd_spec` and `kv_inline` are open                                                                                                                                                                                                                                             |
| S13i | Fold `device.submit_dispatches` into `submit.initial_dispatches`, once a `0` kill switch is shown to be expressible                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| S13j | The f32 GEMV switches and the default-off coopmat opt-ins. **Partly done:** `gemm_bf16cm.enabled`, `gemm_f8cm.enabled` and `gemm.i8_coopmat_q8` replace their `kernels.vulkan` switches and `gemm.cm8` replaces `kernels.vulkan.coopmat_8x8` (the device probe picks the f16 tile after the tuning set resolves). The f32 GEMV switches are open                                                                                                                                                                                                                                                                                                                               |

**S13k route map: every production `caps.i8_dot` gate.** Owner decision
(2026-12-11): `device.i8_dot` is deleted, so every route below needs a per-route
parameter, or a recorded alternative where it cannot have one, before the config
mask is the only way to turn it off. Read on 2026-12-11 at `020b7500`.

| #   | Gate site                                     | Selects                                                                                                | Switch that turns it off today                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| --- | --------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | `adapter.rs:977` `q2_warp_choice`             | `native_mmv_q2_warp[_mrow]` (Q2_0/PQ2_0 1-warp decode + MTP verify)                                    | `kernels.vulkan.mmv` (the whole route), `mmv_mw.moe_float` (routed graphs; its default is on, so a routed graph is already off this route), `mmv_mw.q2_warp` (off → m = 1 falls to row 2's one-row `linear_mmv_mrow_at` where `mmv_mw.decode_int8@q2_0` / `@pq2_0` and the shape floor leave it on, else the scalar `linear_native_routed_at` (a fused `Linear+Add`, row 3, goes to `linear_add_native` / `linear_add`); row 10's `linear_mmv_at` has no Q2_0/PQ2_0 build; an MTP-verify batch falls to `mrow_arm`: `linear_mmv_mrow_at` when Int8, else the F32 mrow or the tiled tier); `mmv_mw.decode_int8@q2_0` / `@pq2_0` |
| 2   | `adapter.rs:1092` `mmv_mw_choice`             | one-row int8 decode GEMV `linear_mmv_mrow`                                                             | `mmv_mw.decode_int8@dtype`; `mmv_mw.moe_float` for every one-row Linear of a routed graph                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| 3   | `adapter.rs:2053` fused `Linear+Add`          | int8 residual GEMV `linear_add_mmv` (the legacy `native_mmv` route)                                    | **MISSING** → `mmv_decode.enabled`, today the config keys `kernels.vulkan.mmv_decode` + `kernels.vulkan.mmv`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| 4   | `adapter.rs:4611` `Op::MoeFfn` resident       | `matmul_mmq_experts` (dp4a expert GEMM; no coopmat sibling)                                            | **MISSING** → `moe.int8_experts`; `moe_mmq.{bm32_max_avg_rows,wide_bn_max_k,wide_bn_small_tile}` only pick a tile                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| 5   | `adapter.rs:7042` `moe_prefill_runs_int8`     | whether the phase's MoE GEMM is int8, for `prefill_is_f32_only`                                        | **MISSING** → the same `moe.int8_experts`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| 6   | `adapter.rs:7067` `mrow_arm` / `mmv_gate`     | `MrowArm::Int8`: `linear_mmv_mrow_at` / `_m16`                                                         | the per-dtype `mmv_mrow.prefill_int8@dtype` (ordinary prefill) and `mmv_mw.decode_int8@dtype` (MTP verify) gate `mrow_int8_dtype_ok` (`adapter.rs:7072`); `kernels.vulkan.mmv` (`t.vk.mmv`, `adapter.rs:7074`) turns the Int8 arm off and leaves F32; `kernels.vulkan.mrow` kills the whole tier and `mrow16` its m = 9..=16 band. **MISSING** the tuning parameter → `mmv_mrow.enabled` (S13d), default `true`, gating only `mmv_gate`; the shared `mmv` key cannot be deleted until rows 1, 3 and 10 move                                                                                                                    |
| 7   | `adapter.rs:7174` `prefill_is_f32_only`       | whether the non-coopmat int8 mmq tile claims a Linear, which decides whether `gemm.kq_fma` is eligible | `gemm.mmq` (S13d, default `true`) gates it (`t.tuning.gemm_mmq`); a per-dtype `gemm.mmq@dtype` is not built; also `kernels.vulkan.mmq_fallback` (`adapter.rs:7172`) takes the whole tier away, and S13f plans `gemm_tile.mmq_fallback` — sequence the two                                                                                                                                                                                                                                                                                                                                                                      |
| 8   | `adapter.rs:7245` `nc_gemm_choice`            | `NcGemm::Mmq`, the dense non-coopmat dp4a GEMM                                                         | `gemm.mmq` (S13d, default `true`) gates it (`t.tuning.gemm_mmq`); also `kernels.vulkan.mmq_fallback` (`adapter.rs:7220`) turns the tier off, and `gemm.dp4a_kq` / `gemm.mmq_lo` / `gemm.mmq_wide` are sub-switches only; sequence with S13f's `gemm_tile.mmq_fallback`                                                                                                                                                                                                                                                                                                                                                         |
| 9   | `adapter.rs:7791` `quant_linear` coopmat tier | `matmul_mmq_q4k` inside the coopmat tier                                                               | `gemm.mmq` gates it (`be_.tuning().gemm_mmq`); the config key `kernels.vulkan.mmq` that once also gated it is removed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 10  | `adapter.rs:7923` `quant_linear` m=1          | int8 `linear_mmv_at` (non-fused-add twin of row 3)                                                     | **MISSING** tuning switch → `mmv_decode.enabled`; today the config keys `kernels.vulkan.mmv_decode` + `kernels.vulkan.mmv` (`mmv_decode_enabled`, `adapter.rs:724-725`), the same pair as row 3                                                                                                                                                                                                                                                                                                                                                                                                                                |
| 11  | `adapter.rs:8889` `execute_paged_moe`         | paged batched arm `matmul_mmq_experts_paged`                                                           | **MISSING** → `moe.int8_experts`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 12  | `multi.rs:125` `merge_conservative`           | budgeting: ANDs `i8_dot` across ranks so one rank without it caps the world's MoE chunk                | no switch: it consumes `Capabilities` only, so it must learn `moe.int8_experts` (the plan's route: a backend query for the chunk cap)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 13  | `seam/mod.rs:1413` `moe_small_m_chunk_cap`    | budgeting: caps `MOE_SMALL_M_CHUNK_CAP` when the batched/paged arms cannot run                         | no switch: it takes `&Config` and `&Capabilities` with no tuning access, so it must learn `moe.int8_experts` (the same backend query)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |

The int8 cooperative-matrix kernels do **not** read `caps.i8_dot`: they gate on
`caps.i8_coopmat()` with `gemm.i8_coopmat_q8` / `gemm_i8cm_kq.enabled`, so they
are out of this deletion. Among the test-only and report-only reads
(`adapter.rs` ignored tests and `kq_gemm_tests`, the `crates/*/tests/` suites,
`recorder.rs` test registration, `uma_probe.rs`, `kernel_precision.rs` and its
`kernel_precision/{int8,moe_mmq}.rs` submodules, `tolerance/gate.rs`,
`tolerance/oracle.rs`, `tolerance/known_defects/`,
`infr-testkit/src/gpu_env.rs`, `seam/mod.rs` forced-run reports) none route, so
none needs a switch.

**Stay config, not tuning (owner decision, 2026-12-11):** capability masks stay
config; opt-ins and kernel choices are tuning. This supersedes
[plan 20](20-reference-kernels.md)'s `device.i8_dot` / `device.coopmat` design:
capability masks (`coopmat`, `f16`, `force_wave64`, `i8_dot`) are for simulating
hardware without those features, while per-route tuning parameters cover perf
turn-offs and the reference tier's kernel choices. A mask makes the backend
behave like a device without the feature, whereas a tuning parameter chooses
between correct kernels on the hardware present (`gemm.cm8` showed even a
probe-read opt-in can move: the probe resolves tuning first, picks the tile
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
    `gemm_proj` (config `kernels.vulkan.gemm_warp` only) and coopmat flash /
    non-flash attention have no tuning off switch today, so routing around them
    still needs the mask; per-tier coopmat switches (true runs the coopmat tier)
    belong with S13f/S13g.
  - `i8_dot`: stays a config mask (`kernels.vulkan.i8_dot` / `INFR_NO_I8DOT`,
    applied in the probe with the integer-dot feature and extension left off the
    device) — the single simulation mask, matching `coopmat` and `f16`, while
    per-route tuning parameters cover perf turn-offs.
  - `push_desc`: capability/binding mask controlling how dispatches bind their
    buffers.
- **Other non-tuning config:** graph switches read across backends (`no_replay`,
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

## 6. Defaults for an unknown card

Superseded by [plan 20](20-reference-kernels.md): the generic default of every
kernel choice is the most accurate kernel, and today's tuned values are rows.
Where the right value for an unknown card cannot be known, the conservative
choice is the one that is correctness-neutral and leaves RDNA3-specific fast
tiers off.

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
