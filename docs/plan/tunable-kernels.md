# Vulkan kernels with per-device tunable parameters

Every hardware-shaped number in a Vulkan compute kernel (workgroup size,
subgroup width, rows per group, tile sizes, split counts) becomes a parameter
chosen per device at pipeline creation, so tuning for a card means choosing
values in one central table, not writing a shader. People with other hardware
can sweep the values on their card and send the result as a small data change.

Scoped on 2026-11-17 by reading every shader and its host dispatch, with a few
throwaway `glslc`/`spirv-opt` experiments (shaderc 2026.3). Tags: **[R]** read
or run, **[I]** inferred, **[U]** unknown until measured.

**Status:** the mechanism is built: the table, the resolver, `infr tune show`,
`list` and `check`, the specialization constants (S3), every kernel with
subgroup operations on `params.glsl` or independent of the width (S6 to S8,
S11), devices 8 and 16 wide and `kernels.vulkan.subgroup_width` (S14), the
default width per architecture (S16), the removal of the wave64 emulation (S17),
and the kernel switches as tuning parameters (S13). Left: S2's issue form, S4's
timing on GCN, S5, S9, S12, S15's route without subgroups, and the last two
switches of S13. S10 moved to [reference-kernels](reference-kernels.md).

## Every subgroup width (owner, 2026-12-22)

Every kernel that uses subgroups runs at every width devices report, from one
source each: the width is a specialization constant (S3), never a copied shader.

**No conversion costs speed** (owner, 2026-12-22: "We can't sacrifice perf for
code cleanliness or convenience"). At the values a device runs today, a
converted kernel must be no slower than the build it replaces, in every
conversion. Where it is slower, that kernel keeps its `-D` builds for those
values, still from the one shader source, and the specialized module serves only
the other widths. A conversion does not land as the default on evidence of
cleaner code. It is shown per driver: identical machine code needs no timing
there; otherwise both builds alternated under `gatr perf`, at both ends of the
context range where the route is reached, with medians differing by less than
the same binary's run-to-run spread, and proof the kernel ran
(`docs/kernel-tuning/gemv.md`, "No conversion costs speed"). A driver nobody
could check is named as unchecked in the slice's row.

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

|                  Width | Today                                                                        | Left                                                                                                                                                                     |
| ---------------------: | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
|                     32 | native, every kernel                                                         |                                                                                                                                                                          |
|                     64 | native on GCN, and under `subgroup_width=64` elsewhere                       | speed and accuracy on GCN: S4, [`wave64-gcn-unverified`](../backlog/wave64-gcn-unverified.md)                                                                            |
|                  16, 8 | accepted as the only width, with a startup warning that the class is untried | no converted kernel but `native_gemv_sg` has run at 16 or 8 on a GPU: run the `*_sg_tests` cases and a model with `kernels.vulkan.subgroup_width` set to each on the Xe1 |
|                      4 | refused by default; `kernels.vulkan.subgroup_width=4` tries it               | no GPU here; Mesa's llvmpipe if it reports 4                                                                                                                             |
| 1, or no width control | refused                                                                      | the kernels without subgroup operations (S15)                                                                                                                            |
|                    128 | runs at 64 where the range holds it                                          | native only if a device that has nothing smaller turns up (3 reports)                                                                                                    |

- **Native, never emulated (owner, 2026-12-22).** A kernel at width N is pinned
  to N lanes and uses all of them. Two halves of 32 inside a 64-lane wave, or a
  32-lane kernel left half idle, does not count as support for 64.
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
  range, not a row per card.
- **Ready** means every kernel at that width passed its accuracy checks on a
  real GPU running that width, ours or a user's. 8, 16, 32 and 64 can be checked
  here, so they become defaults without waiting for each card. Width 4 and the
  route without subgroups on hardware that needs it stay opt-in until someone
  runs them: the refusal names the setting to try (S14, S15).
- **A measurement beats the match.** Where another width is faster on a card, a
  row in `table.toml` sets it, as for any parameter. On the Xe1, which we can
  measure, a kernel moves from 32 to 16 with its A/B at both ends of the context
  range; one that loses keeps 32 by a row.
- **Support first, then tuning (owner, 2026-12-22).** With every width correct,
  changing a kernel family's subgroup width or workgroup size on a card is a
  tuning change only: a parameter per family, tried with `INFR_TUNE` or a tuning
  file and kept as a row, with no shader edit and no rebuild.
- **New kernels are born with it:** [float-lineup](float-lineup.md)'s float
  kernels use the same mechanism.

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

`crates/infr-vulkan/src/tuning/classes.rs` assigns every `.comp` source a class
and says what each means; a test fails when one is missing or disagrees with
what the source uses. What is not class 1 already:

- **Class 3, a shape baked into a layout shared with the host or other
  kernels:** `deltanet_gates` and `deltanet_scan`, whose chunk of 32 is an
  algorithm parameter that changes numerics, and the partials layout the
  `attn_partial*` kernels write and `attn_combine` reads.
- **Class 4, cooperative matrix:** the shapes come from the driver's enumerated
  matrix shapes and stay `-D` builds; all pin 32.
- **Class 5, no subgroup operations:** (a) element-wise, gather and copy
  kernels, where the local size is the only, arbitrary, knob; (b) shared-memory
  tree or tiled kernels whose workgroup or tile is a real knob independent of
  the width. S12 is about these.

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

**Conventions.** `constant_id` ranges: 1000 to 1009 backend-global; 1010 to 1019
standard shape parameters (`P_SG`, `P_WG_X`, `P_ROWS` and `P_WARPS` exist, in
`params.glsl` and `spec.rs`); 1020 to 1099 further standard ones; 1100 to 1999
private to a kernel. Only the constants a kernel reads are declared, and the
host supplies exactly those (`spec_tests`). The first kernel that needs a
clustered add at a specialized width adds a helper that switches over literal
arms. Full subgroups are requested when the SPECIALIZED `local_size_x` is a
multiple of the pin.

## 3. Host side

The table and its resolution are built: `crates/infr-vulkan/src/tuning/` and
`docs/kernel-tuning.md`.

### 3.5 Tools: `infr tune`

`show`, `list [family]` and `check` exist (`check` runs the tolerance gate on a
whole model). Left for S5:

- a **per-family check**: each family's known-answer or parity check at the
  resolved parameters, under another name or as an argument of `check`;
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
  gate, native and with `INFR_FORCE_WAVE64=1`. If a family drifts because the
  driver specializes differently **[U]**, keep a `-D` build for the default and
  use spec constants for non-default values. (c) Resolver: the snapshot test,
  and the per-op kernel-name list of a prefill and a decode identical before and
  after.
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

A kernel slice (S12 here, and S3 to S6 of [float-lineup](float-lineup.md)) is
the kernels, their precision rows and their per-kernel tests, with no routing,
so several machines write them at once, each owning the shader files it names.
It lands off by default once its accuracy cases pass on one of our GPUs with the
width or lineup forced (`docs/kernel-tuning.md`, "Subgroup width and rows of a
`params.glsl` kernel"). Widths 8 and 16 are checked on the Xe1/MX550 laptop, 64
on any AMD GPU.

| #   | Slice                                                                                                                                                                                                           | Verification                                                                                                                           |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| S2  | An issue form for tuning reports, and links from the README and the perf docs (`docs/kernel-tuning.md` is written)                                                                                              | reads true against the table                                                                                                           |
| S4  | No wave64-only card has timed `native_gemv_sg` at native 64. Every GPU here is done (`docs/kernel-tuning/gemv.md`). How to reach the kernel: see "The specialized subgroup GEMV" below                          | the `sg_gemv` cases and `measure_reduction_orders` (under `INFR_MEASURE=1`); machine code, or an A/B at both ends of the context range |
| S5  | `infr tune sweep` and the per-family check (section 3.5), the microbench harness, the report and row generator                                                                                                  | a sweep on both GPUs; a deliberately bad value shows FAIL and is never ranked                                                          |
| S9  | Rows for the two local GPUs from sweeps of everything converted, native 32 against native 64 against unpinned included                                                                                          | the protocol below                                                                                                                     |
| S12 | Class 5b in batches, as Intel or NVIDIA numbers ask for it                                                                                                                                                      | parity; perf guard                                                                                                                     |
| S13 | The shared `kernels.vulkan.mmv` and `kernels.vulkan.mrow` switches, which also gate the `kq_warp` / `q2_warp` and the f16 and f32 multi-row GEMVs, and off switches for coopmat attention (flash and non-flash) | see below                                                                                                                              |
| S15 | The route for a device of width 1 or with no subgroup operations, once one needs it                                                                                                                             | any GPU here, with the subgroup operations masked off                                                                                  |

Class 4 gets no slice: its tile shapes stay builds, and the host's choice among
them becomes a variant parameter in the table (S1, S10).

**The specialized subgroup GEMV** (`native_gemv_sg`, S4 and S9; its width is a
specialization constant, `docs/kernel-tuning/gemv.md`, "Subgroup width and rows
of a `params.glsl` kernel"):

- **S4, a wave64-only card (GCN)** runs it at 64 lanes, the only width it has
  since the wave64 emulation was removed (`026213273`), and waits for a GCN
  owner. Under AMD's Windows driver the RX 9060 XT lost 13 to 15% at 64 against
  the emulated 32, on the forced path.
- **S9, width 8 on the Xe1.** `decode_gemv_bw` at the default 2 rows reads 13 to
  22% more GB/s than width 16 on every shape the default route takes
  (12288x4096: 13.23 against 11.56), 32 reads 34 to 58% less, and at 4 or 8 rows
  8 wins on few shapes. Next: a model-level A/B of `gemv_sg.width=8`, then a
  row.
- **How to reach it.** By default the route takes it in routed-expert Q6_K
  models on the RX 7900 XTX, RX 9060 XT and Raphael (`mmv_mw.moe_float` is on).
  A dense Q6_K model runs another decode GEMV; with one, `infr bench -p 0`
  reaches this kernel with `INFR_TUNE=mmv_mw.decode_int8@q6_k=false` on those
  three, with
  `mmv_mw.decode_int8@q6_k=false,gemv.kq_warp=false,gemv.kq_fma=false` on the
  MX550 and Xe1, and with `gemv.kq_fma=false` on the RX 580. The kernel-level
  A/B is `decode_gemv_bw`'s SG columns
  (`crates/infr-vulkan/tests/decode_gemv_bw.rs`), which dispatch the kernel by
  name whatever the routing.
- **`decode_gemv_bw` on a small card** panics on the VRAM budget (MX550: each
  column holds its own 200 MB of weights) and prints whole GB/s, which hides
  several percent there. Fix both before S9 reads it on such a card.

**Reported as `fixed`,** so not yet choices:
`attn_split.{target_chunks,min_chunk,max_chunk}`, `attn_decode.{dsw,wg}`,
`quant_q8.blocks_per_wg` and `deltanet_seq.ncol`.

**S13: every kernel and perf switch through `INFR_TUNE`, with no aliases.** The
tuning hash, `infr tune show` and the tolerance harness (`carry_gpu_knobs` in
`crates/infr-testkit/src/gpu_env.rs`) see only tuning parameters and the
capability masks, so a switch left in `kernels.vulkan.*` is invisible to them.
Converting one deletes the old key, env variable and manifest row outright,
regenerates the snapshots, and adds a default-and-override test over the
fixtures, a GPU bit-identity test for an A/B switch (or tolerance rows where it
changes accuracy), the docs, and a `Breaking` entry.

**Stay config, not tuning (S13k, owner decision, 2026-12-11):** capability masks
stay config; opt-ins and kernel choices are tuning. This supersedes
[reference-kernels](reference-kernels.md)'s `device.i8_dot` / `device.coopmat`
design: capability masks (`coopmat`, `f16`, `force_wave64`, `i8_dot`) are for
simulating hardware without those features, while per-route tuning parameters
cover perf turn-offs and the reference tier's kernel choices. A mask makes the
backend behave like a device without the feature, whereas a tuning parameter
chooses between correct kernels on the hardware present (`gemm.cm8` showed even
a probe-read opt-in can move: the probe resolves tuning first, picks the tile
twice — once without the opt-in for the tuning facts — and `settle_cm8` turns it
off where unusable). Specifically:

- **Device capability masks applied in the probe (for hardware simulation):**
  - `coopmat` (and `f16`, `force_wave64`): the device facts that select tuning
    rows depend on them, so a tuning parameter would choose its own rows; and
    masking `coopmat` must also switch on the tiers that run only where coopmat
    is absent (`nc_gemm_choice` — where `prefill_is_f32_only` also consults
    `moe_prefill_runs_int8`, which itself reads `moe.small_m` and `caps.i8_dot`,
    not coopmat — and `nc_fa` admission). Computing the facts unmasked and
    masking afterwards (the `cm8` trick) would give a coopmat device's rows with
    coopmat kernels missing — no real device — so it would no longer simulate
    one. Two default coopmat tiers can be routed around without the mask:
    DeltaNet's (`deltanet.prefill_mode`) and the prefill GEMMs
    (`gemm.float_coopmat`, `gemm.quant_coopmat`). Coopmat attention cannot; its
    switches (S13f, S13g) are in the table above, where true runs the coopmat
    tier.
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
  integrated GPU; decode equal to verify under any pin.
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
