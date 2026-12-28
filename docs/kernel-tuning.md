# Vulkan kernel tuning

The tuning parameters of the Vulkan kernels: how they are named, where their
values come from, and how to set them. The rest of the configuration (layers,
file format, `--set`, the other sections) is in [`config.md`](config.md).

Every hardware-shaped number a Vulkan kernel choice depends on — a split count,
a size threshold, rows per workgroup, a pinned subgroup width — is a **tuning
parameter**, named `family.param` (and `family.param@qualifier` where it varies
by quant format, e.g. `mmv_mw.decode_int8@q4_k`). `infr tune list` names every
one, with its range, its default rule and its value on your device;
`infr tune show` prints the device, its memory budget (including any configured
`INFR_MAX_VRAM` / `kernels.vulkan.max_vram` alongside the device's real total),
the key the table matched it by, the matched table rows, and each value with the
level it came from:

```
$ infr tune show --dev Vulkan0
device:  AMD Radeon RX 7900 XTX (AmdRdna3, AMD_PROPRIETARY)
memory:  23.40 GiB available / 24.00 GiB total
match:   vendor=amd arch=AmdRdna3 driver=AMD_PROPRIETARY integrated=false device_id=0x744c cu=96 subgroup=32-64 driver_version=0x800161
hash:    2eafd209
rows:
  amd-proprietary-split-k [class row, maintainer] sets split_k.scale_by_cu
  amd-proprietary-i8cm-kq [class row, maintainer] sets gemm_i8cm_kq.enabled
  amd-proprietary-rx7900xtx-llc [device row, maintainer] sets device.llc_bytes

device.sg_pref               32         default
device.llc_bytes             100663296  device row amd-proprietary-rx7900xtx-llc
...
```

`--json` prints the same as a document (with a `"memory"` object carrying
`total_bytes`, `available_bytes`, `device_total_bytes`, `limit_bytes`, `live`
and `unified`, matching `GET /status`). The `hash` is also in the device banner
(`tune:` followed by the same 8 hex digits — `tune:2eafd209` for this sample),
so a log says whether two runs tuned alike. It covers every value the facts, the
rows and the settings decide, and leaves out a measured figure at its default
(`device.llc_bytes`, below), so the same card, driver and settings hash alike
however a measurement came out.

`infr tune check <model>` says whether the device, with the values in effect, is
still within tolerance of the CPU reference on that model: run it after forcing
a parameter (`INFR_TUNE=…` or `--set kernels.vulkan.tune.…` on the same command
line), after a driver update, or on hardware no table row was written for. It
needs a model that has rows in the tolerance table, exits 0 within tolerance and
3 outside it, and takes `--dev` and `--json` like `show`
([`testing/gpu-tolerance.md`](testing/gpu-tolerance.md), "The command").

`infr tune check` has no measuring mode: a model with no row is an error.
Printing distances with no verdict (`--measure`) was left out, since without a
row there is no class to pick the runs by and no near-tie margin to score top-1
at, so it would be `measure_gpu_tolerance` rebuilt in the command (every
configuration, margins at 0, the three-way comparison) rather than a flag. Worth
doing when someone without a checkout has to set a row.

`infr tune audit` audits the built-in Vulkan tuning table (`table.toml`) offline
against the built-in device fixtures without opening a GPU. It warns on
redundant row entries that already equal the resolved value without the entry,
and lists non-default `(param, value)` pairs set by two or more rows (marking
cross-tier integrated + discrete spans) whose generic default should be reviewed
for promotion.

An experimental kernel may land even if it fails its accuracy checks. Its kernel
names and the tuning value that selects it start with `exp_`; a bool parameter
whose only effect is an experimental kernel is itself named `exp_…`. It is off
by default, no `table.toml` row may select it (the test
`no_builtin_row_selects_an_experimental_kernel` fails on a row that sets a value
or a parameter starting with `exp_`, and
`no_parameter_resolves_to_an_experimental_kernel_on_any_device` fails on a
fixture device whose resolved report shows an `exp_` value, such as a flipped
family default, or an `exp_` parameter that is not at its default or is on), its
parameter docs say it is experimental, what it fails, by how much and on which
devices, and a backlog entry names the planned work.

Four parameters carry kernels and choices contributed from an RX 580 under RADV
(PRs 105 to 107 and 112). `gemv.kq_fma` and `attn_split.decode_min_chunk`
default to what was measured there on that class of device only, so every other
device runs what it ran before them (but for the NVIDIA MX550 and integrated
Intel Xe1 `gemv.kq_fma` rows below); `gemm.kq_fma` is off everywhere unless set;
`queue.family` is on wherever it applies:

- `gemv.kq_fma` turns on the fp32 decode GEMVs (`native_gemv_kq_fma` for
  Q4_K/Q6_K with its MTP verify twin, `native_gemv_f32_mo`, one-row bf16).
  Default: on where the driver does not report an accelerated packed int8 dot
  (`dot_accelerated` in `infr tune show --json`), on the NVIDIA MX550 by a
  device row (`nvidia-mx550-gemv-kq-fma`), and on integrated Intel Xe1 under
  Mesa ANV by a class row (`intel-xe-lp-anv-integrated-gemv-kq-fma`).
- `gemv.kq_warp` turns on the 1-warp (32-lane), zero-barrier fp32 Q4_K/Q6_K
  decode GEMV (`native_gemv_kq_warp`) and its bit-identical multi-row MTP verify
  twin (`native_gemv_kq_warp_mrow`), taking precedence over `gemv.kq_fma` for
  Q4_K/Q6_K decode and MTP verify while leaving `native_gemv_f32_mo` and one-row
  `native_gemv_bf16_anyk` under `gemv.kq_fma`. Default: off, enabled on the
  NVIDIA MX550 by a device row (`nvidia-mx550-gemv-kq-warp`) and on integrated
  Intel Xe1 under Mesa ANV by a class row
  (`intel-xe-lp-anv-integrated-gemv-kq-warp`). The rows stay on because they win
  decode on these devices (evidence in each row in
  `crates/infr-vulkan/src/tuning/table.toml`), at the cost of F32 Linears beside
  the int8 ones in Qwen3.5's and gemma-3-1b's decode and the Qwen prefill tail,
  which the known-defect entries of
  [`qwen35-mixed-decode`](backlog/qwen35-mixed-decode.md) hold.
  `gemv.kq_warp_act = exp_int8` (below) is the experimental int8 alternative,
  off on every device.
- `gemv.kq_warp_rows` selects the number of output rows per workgroup for
  `native_gemv_kq_warp` and `native_gemv_kq_warp_mrow` (`2` or `4`). Default:
  `2`.
- `gemv.kq_warp_act` selects the activation format of the 1-warp GEMV: `f32`
  (default) reads the f32 activations as before; `exp_int8` is **experimental**
  and reads `quant_q8`'s int8 codes and block scales and dots them with dp4a on
  the same lane geometry (the `exp_native_gemv_kq_warp_i8_*` and
  `exp_native_gemv_kq_warp_mrow_i8_*` builds, declared Int8 like the other int8
  GEMVs, so a run that is Int8 stays Int8 through its decode Linears). It needs
  what the other int8 decode GEMVs need (an accelerated int8 dot,
  `kernels.vulkan.mmv`, `mmv_mw.decode_int8` for the format, no
  `mmv_mw.moe_float` graph) and runs the `f32` build where one is missing. The
  decode and the MTP verify twin share one choice, and agree bit for bit row by
  row in either format. The Q4_K min term and the Q6_K `-32` rebias use the
  exact integer sum of the lane's codes (one dp4a against ones), not the `sact`
  buffer, so `sact` is not read. Default: `f32` on every device, and no built-in
  row sets `exp_int8`. It fails its accuracy checks, measured 2026-12-21 against
  the f32 CPU reference, `exp_int8` against `f32` `kq_warp`, on a pre-rename
  build whose kernel sources equal those of the commit that added the
  `exp_native_gemv_kq_warp_*` kernels, apart from the `exp_` rename and
  comment-only edits:
  - Xe1, gemma3-1b: the TABLE row breaks, prompt 1 decode mean KL 4.1573e-2
    against the row's 2.7e-2 (top-k cos 0.655 against 0.711).
  - MX550, gemma3-1b: prompt 0 decode kl_max against the emulated reference is
    1.9171e-2, over the known-defect entry's `max_measured` of 1.6e-2.
  - Both cards: decode KL mean is 1.7× to 1729× worse on ERNIE, qwen3-0.6b and
    qwen35-0.8b, while staying inside their TABLE rows.
  - Speed: decode is within -1.3% to +1.4% of `f32`, and the Xe1 Q6_K build is
    slower per call (the A/B and the per-call figures are in
    `docs/perf/vulkan-decode.md`).
  - Decode `kq_warp` is memory-bound on both cards: the int8 build reads the
    same weight bytes, and its `quant_q8` pass cancels the per-call gain.
    Per-call times, achieved bandwidth and the 128-token device time are in
    `docs/perf/vulkan-decode.md`, "The int8 `kq_warp` GEMV is memory-bound on
    the Xe1 and the MX550". So int8 activations cannot speed decode up on these
    cards; a decode win there needs fewer bytes per weight, which is a different
    lever. The parameter stays for hardware where `kq_warp` is compute-bound.
  - Against its own emulation (Xe1, gemma3-1b `gpu`, decode, the shadow check of
    `gpu_seam_tolerance_gemma3` with `INFR_TOL_REFCACHE=on`). `exp_int8` decode
    is pure int8 (`mixed=false` on all three prompts) and emulated, so the
    reference models the int8 path. Prompts 0 and 2 pass: prompt 0 kl_max
    8.8717e-3 against bound 1.2709e-2 and kl_mean 3.1283e-3 against 4.3633e-3;
    prompt 2 kl_max 4.1682e-3 against 1.0000e-2 and kl_mean 3.1239e-4 against
    2.0000e-3. Prompt 1 fails on kl_mean, 2.3440e-2 against bound 1.6934e-2
    (emulated offset 6.7736e-3, a sixth of the 4.1573e-2 above); its kl_max
    1.2738e-1 is inside bound 2.0821e-1 (offset 8.3283e-2). The default `f32`
    arm is mixed (`mixed=true`, F32 `kq_warp` with int8 `native_mmv_mrow_*`) and
    so not faithfully emulated; prompt 1 fails its shadow on two counts there:
    kl_mean 9.6546e-3 against bound 3.7666e-3 (offset 1.5066e-3), and kl_max
    3.6062e-2 at pos 53 over its row limit 3.2494e-2 (shadow bound 1.7367e-2,
    emulated offset 6.9467e-3), the known gemma3 prompt-1 sensitivity
    ([`shadow-gate-findings`](backlog/shadow-gate-findings.md)). On main
    `c04bf9276` (2026-12-26) the default arm on `gpu` and `gpu-ub32` alike is
    still over the kl_mean bound (5.9520e-3) on prompt 1, with no kl_max row
    over its limit. Each arm's kl_mean is 1.38 times its own bound for
    `exp_int8` (2.3440e-2 / 1.6934e-2) and 2.56 times for `f32` (9.6546e-3 /
    3.7666e-3), scored against different references. The emulation does not
    model the `exp_` kernels' own lane order
    ([`per-kernel-int8-cases`](backlog/per-kernel-int8-cases.md)), so the
    `exp_int8` figure points at the kernel or the ops around it without proving
    it. The planned work is
    [`experimental-int8-kq-warp`](backlog/experimental-int8-kq-warp.md).
- `gemv.bf16_dot` turns on the opt-in native bfloat16 dot-product BF16
  decode/multi-row GEMV (`native_bf16_dot`, `native_bf16_dot_res`,
  `native_mrow_bf16_dot`, built from `native_gemv_bf16.comp -DUSE_BF16_DOT`),
  gated on `caps.f16 && caps.bf16 && caps.bf16_dot`. Takes precedence over
  `gemv.subgroup_rotate` when both are enabled. Default: `false`.
- `gemv.subgroup_rotate` turns on the opt-in `VK_KHR_shader_subgroup_rotate`
  butterfly reduction for the BF16 decode/multi-row GEMV (`native_bf16_sgrot`,
  `native_bf16_sgrot_res`, `native_mrow_bf16_sgrot`, built from
  `native_gemv_bf16.comp -DUSE_SGROT`), gated on `caps.subgroup_rotate`.
  Overridden by `gemv.bf16_dot` when both are enabled. Default: `false`.
- `gemv.f16_rows` is the output rows one workgroup owns in the F16 builds of
  `native_gemv_bf16.comp` (`native_f16`, `native_f16_res`, `native_mrow_f16`,
  built with `-DFMT_F16`; `2` and `4` take the `_rm2` and `_rm4` builds,
  `-DNR`). F16 decode and `m=2..8` take these builds when `in_f` is a multiple
  of 32; `m=9..16` takes `native_mrow_f16_m16`, which always owns one output row
  per workgroup and ignores this parameter. No speed has been measured for `2`
  or `4`. Choices: `1`, `2`, `4`. Default: `1`, the geometry of the BF16 builds.
- `gemv.coopvec` turns on the opt-in `VK_NV_cooperative_vector` F16 decode
  (`m = 1`) GEMV (`native_f16_coopvec`, `native_f16_coopvec_res`, built from
  `native_gemv_f16_coopvec.comp`, `M = 16, K = 32`), gated on
  `caps.f16 && caps.coopvec_f16_f32`, `in_f % 32 == 0 && out_f % 16 == 0`, and
  64-byte BDA alignment (unsupported shapes fall through cleanly to
  `native_gemv_f16_anyk` / `native_gemv_f16_anyk_res`). `caps.coopvec_f16_f32`
  (`cvecf16:y` on the startup banner) means the device lists an F16-input /
  F16-matrix / F32-result entry in
  `vkGetPhysicalDeviceCooperativeVectorPropertiesNV` and has the
  `vulkanMemoryModel` feature, beyond the `cooperativeVector` feature bit
  (`cvec:y`). Activations are rounded to f16 on the way in, so one past 65504
  becomes inf. Default: `false`.
- `moe.coopvec` turns on the opt-in `VK_NV_cooperative_vector` MoE expert GEMV
  over an F16 expert bank (`native_idm_f16_coopvec`, built from
  `native_gemv_id_f16_coopvec.comp`, `M = 16, K = 32`), for MoE decode and the
  small-batch MoE path (`moe.small_m`) alike, in place of the float
  `native_idm_f16` build. Gated on `caps.f16 && caps.coopvec_f16_f32`,
  `in_f % 32 == 0 && out_f % 16 == 0`, and a 64-byte aligned arena base and
  per-expert byte stride; anything else keeps `native_idm_f16`. As with
  `gemv.coopvec`, activations are rounded to f16 on the way in, so one past
  65504 (an unnormalised down-projection input can get there) becomes inf.
  Unvalidated on hardware (compile-checked and `spirv-val`-validated;
  `moe_f16_coopvec_gemv_matches_host` is the parity test). Default: `false`.
- Before reading a result of `gemv.coopvec` or `moe.coopvec`: each invocation
  points `coopVecMatMulNV` at its own 16-row matrix tile with `RowMajor` layout,
  not one shared matrix in `InferencingOptimal` layout (which needs a
  `vkConvertCooperativeVectorMatrixNV` repack at load), so measure that layout
  too before concluding coopvec does not pay. `probe_coopvec_combos` and the
  `caps.coopvec_f16_f32` gate have only run their extension-absent path. Not
  covered: quantized expert banks (coopvec takes f16, fp8 or int8 matrices, so a
  Q8_0 or K-quant bank needs a repack or an int8 path), the paged pager arena
  and the single-slot `linear_native_id`. RADV does not list
  `VK_NV_cooperative_vector` (Mesa 26.1.4 in default and driconf modes; Mesa
  26.3.3 on the RX 7900 XTX and Raphael, `vulkaninfo`), so AMD under RADV cannot
  run them.
- `moe.paged_decode_handoff` turns on the opt-in GPU-resident paged-MoE decode
  handoff. A small-m paged layer whose unrouted experts are not all resident
  records `moe_paged_hit` over the router's routed ids and the layer's frozen
  LUT tape window, then gates its paged id-GEMVs through
  `linear_native_id_multi_paged_indirect`: a full hit skips the synchronous
  router-id readback (`sync_stream` and the download), while any miss zeroes the
  GEMV workgroups, rolls the forward's written KV rows and recurrent state back
  from a snapshot, and reruns the synchronous `execute_static` path. Only graphs
  whose persistent state is dense F16/F32/BF16 `WriteKv` rows plus whole-buffer
  recurrent state are eligible; a quantized KV cache or another writer declines
  the handoff. Unvalidated on hardware; parity test
  `paged_moe_decode_handoff_full_hit_and_forced_miss_match_execute_static`.
  Default: `false`.
- `gemm_bf16cm.enabled` turns on the opt-in native bfloat16 cooperative-matrix
  prefill GEMM (`native_gemm_warp -DBF16CM`), gated on `caps.bf16_coopmat`.
  Default: `false`.
- `gemm_f8cm.enabled` turns on the opt-in experimental FP8 (E4M3)
  cooperative-matrix Q8_0 prefill GEMM (`native_gemm_f8cm_q8_0`), gated on
  `caps.f8_coopmat`. Default: `false`.
- `gemm_f8cm.coopmat2` turns on the opt-in `VK_NV_cooperative_matrix2`
  in-fragment descale epilogue for the FP8 cooperative-matrix Q8_0 prefill GEMM
  (`native_gemm_f8cm_cm2_q8_0`, `native_gemm_f8cm_cm2_q8_0_n128`, built from
  `native_gemm_f8cm_q8_0.comp -DUSE_CM2`), gated on
  `caps.f8_coopmat && caps.coopmat2 && gemm_f8cm.enabled`. Default: `false`.
- **Native FP4 (`E2M1`) cooperative-matrix GEMM for MXFP4 / NVFP4: blocked on
  the shader toolchain** (checked 2026-12-06 and again 2026-12-15).
  `GL_EXT_float_e2m1` (`GL_EXT_ocp_microscaling_types`) adds `floate2m1_t` but
  forbids it in buffer and shared memory, has no conversion from wider floats
  and says nothing about cooperative matrices; glslang (shaderc v2026.3 in
  Vulkan SDK 1.4.357.0, and upstream `main` at `235879694a`) rejects
  `coopmat<floate2m1_t, ...>` as an invalid basic type. A hand-built SPIR-V type
  through `GL_EXT_spirv_intrinsics` was declined as unverifiable without
  hardware. The only FP4 matrix change found upstream is SPIRV-Headers #648
  (Intel's `SPV_INTEL_subgroup_matrix_multiply_accumulate`). What a kernel would
  have to handle is in [`perf/playbook.md`](perf/playbook.md), "Why no 8-bit
  operand swap wins".
- `gemm.kq_fma` turns on the fp32 quantized-weight prefill GEMM
  (`native_gemm_kq_fma`: Q4_K/Q6_K weights whose `in_f` is a multiple of 256,
  and Q4_0/Q5_0/Q8_0/Q4_1/Q5_1/IQ4_NL weights whose `in_f` is a multiple of 32,
  dequantized in-shader, f32 activations; each 32-element run of `k` summed with
  FMAs from zero and the run sums added in order) on a device without
  cooperative matrices, in place of the int8 GEMMs where the int8 dot is live
  and of the per-row f32 GEMV where it is not. Default: off on every device.
  Where int8 arms run, only those Linears move to f32, and gemma-3 measured
  further from the CPU reference with that mix than all-int8; where none run,
  the tile passed the whole-model shadow gate but reopened gemma-3's
  `FloatNoCoopmat` `TABLE` row, both measured with its earlier single running
  sum over `k`; the full gate has not been recorded for the current order; the
  per-row GEMV meets that row
  ([`testing/gpu-tolerance.md`](testing/gpu-tolerance.md), "Mixing f32 and int8
  prefill Linears" and "The fp32 K-quant prefill GEMM in the float runs"). Set,
  it still leaves a shape to the kernels it ran without it when the device's
  shared memory cannot hold the tile, the tile grid would pass
  `maxComputeWorkGroupCount[0]`, or the weight is past the 2³² addressing cap.
  Its split-k sum pass splits its grid in two dimensions past 65,535 workgroups,
  Vulkan's guaranteed minimum, on every device, whatever limit the device
  reports. When it is chosen for a prefill, no row of that prefill runs int8:
  the int8 multi-row GEMV (`mmv_mrow.enabled`, rows 2 to 16 of a weight past
  `mmv_mrow.min_elems`) gives up its int8 arm for every Linear of the graph, of
  any format (the formats the tile has no build for lose it at rows 2 to 8 too),
  so rows 2 to 8 take the f32 dequantizing multi-row GEMV and rows 9 and up the
  tile. The decision is the graph's: if any Linear would still run an int8 arm
  after that, the whole graph keeps its int8 routes, as without the parameter.
  That covers a weight the tile cannot cover that goes to the `mmq` tile and
  int8 routed experts. An MTP verify batch is never demoted, since its int8
  multi-row GEMV must match the m = 1 decode's. The `native_gemm_kq_fma` tile's
  sums of 32-element runs cost registers: on RADV the `q4k_t128` build went from
  128 to 192 VGPRs and from 3002 to 3065 instructions against one running sum
  (2026-12-22, before the tile landed in `60b4e837a`), which matters most on
  GCN, where fewer waves then fit. The two orders have not been timed against
  each other.
- `gemm.kq_fma_split_k` lets that GEMM split its k range across workgroups when
  its tiles alone would leave compute units idle, each slice a whole number of
  the format's blocks (256 elements for Q4_K/Q6_K, 32 for the rest);
  `splitk_reduce` sums the slices. Off, every shape runs one slice, which
  changes the last bits. Default: on for every device. On the NVIDIA MX550 one
  slice measured faster, but no row sets it there, since `gemm.kq_fma` has no
  row on that card either
  ([`mx550-float-forward`](backlog/mx550-float-forward.md)). The MX550 run used
  Qwen3-0.6B Q4_K_M with `gemm.kq_fma` on (the tile then kept one running sum
  over `k` per slice), three alternated rounds of `infr bench -r 3` under
  `agent-lock perf`:
  - **pp512:** 1415.7, 1385.2 and 1373.5 t/s with one slice, against 1308.0,
    1275.4 and 1267.6 split.
  - **pp2048:** 1081.7 to 1093.8 t/s with one slice. Split, every round hit the
    card's slow mode ([`mx550-slow-mode`](backlog/mx550-slow-mode.md)) in one
    rep, with clean reps of 1018.7 to 1047.6. One slice reaches that mode too,
    only later: it stalled in 3 of 3 longer runs (`-r 6`).
  - **Accuracy:** on Qwen3-0.6B, `infr tune check` passes every row both ways.
    That is the only model measured with this parameter alone. gemma-3-1b fails
    its int8 rows under `gemm.kq_fma` with one slice
    ([`mx550-float-forward`](backlog/mx550-float-forward.md)), the fp32/int8
    mix, not the slice count. One slice moved each configuration's checks both
    ways, the largest moves away being decode `kl_max` 8.3e-6 to 1.4e-5 on
    `gpu-float` (bound 8.5e-5) and 5.3e-3 to 6.1e-3 on `gpu-kv-q8-float` (bound
    0.039).
- `gemm_kq_fma.wide_fill_per_cu` (`0..=64`, default `1`) is the workgroups per
  compute unit the wide (`BN=128`) tile's grid must reach before that GEMM takes
  it over the narrow one; it is taken only where its shared memory fits and
  `out_f` is a multiple of 128 (`0`: whenever those hold). And
  `gemm_kq_fma.split_k_per_cu` (`0..=64`, default `8`) is the workgroups per
  compute unit its split-K aims at (a power of two capped by the kernel, each
  slice whole blocks of the weight's format; one slice when the grid already
  reaches the aim, and always at `0`).
- `gemv_kq_fma.rows` (`auto`, `4` or `8`) pins the output rows per workgroup of
  `native_gemv_kq_fma` and its MTP verify twin. `auto` (the default) takes 8
  only where that fills the last pass of k-items at least 10% better than 4 and
  leaves `gemv_kq_fma.min_wg_per_cu` (`0..=256`, default `4`) workgroups per
  compute unit.
- `gemv_f32.mo_tpo_log2` (`auto` or `0`..`8`) pins log2 of the threads per
  output of `native_gemv_f32_mo`. `auto` (the default) takes 6 (64 threads)
  where a row gives every thread two vec4s (`in_f / 4 >= 128`), else 5.
- `attn_split.decode_min_chunk` is the fewest keys per chunk of decode split-K
  attention. Default: 16 on a discrete device in the slow class (wave64-only, or
  neither matrix units nor an accelerated int8 dot), 64 elsewhere. It changes
  the last bits of decode attention for every context under 32 times its value.
- `queue.family` chooses the queue family inference submits on (`auto`,
  `compute` or `graphics`). Default: `auto` on every discrete device (PR 106's
  rule, kept by the project owner's decision so that the desktop stays
  responsive), and on an integrated GPU under the AMD Windows driver by a table
  row; described under "Which queue inference runs on" below.
- `memory.wddm_budget_pct` (1 to 100) is the share of each device-local heap
  that a Windows discrete device's memory budget is held at. The driver's idle
  `heapBudget` starts near 97% of the heap and can contract once the weights are
  allocated, so placement, the context fit and the pager are sized against this
  share; 100 turns the cap off. It is read only on Windows, on a discrete device
  that reports `VK_EXT_memory_budget`, and `infr tune show` says so where it is
  not. Default: 85 on every device; the row
  `amd-proprietary-rdna4-wddm-budget-90` sets 90 for RDNA4 under the AMD Windows
  driver. The device log says at info level when the cap is below the driver's
  idle budget.
- `memory.guard_headroom_mib` (0 to 4096) is the headroom, in MiB, below the
  true heap that the allocation guard and the VRAM-first KV placement share. It
  covers allocation slop (alignment, and the pool's block rounding where the
  driver reports no live budget) and driver-internal memory; every subtraction
  reads the one value the snapshot carries (`VramInfo::guard_headroom`), so the
  guard and the placement cannot disagree. Default: 256 on every device. The
  NVIDIA MX550 keeps the generic value: a smaller headroom was not measured on
  it.
- `memory.post_kv_reserve_mib` (0 to 4096) is the device memory, in MiB, a live
  session commits after its KV cache: the compute pipelines, descriptor pools
  and command buffers the driver builds while recording the first forwards. It
  is held back from the post-load context re-clamp and every placement budget
  that follows the cache, read from the snapshot's `VramInfo::post_kv_reserve`.
  Default: 256, the 181 MiB measured on the RX 7900 XTX during a deep
  gemma-4-31B prefill rounded up. Every device uses the default: a 32 MiB value
  on the NVIDIA MX550 was tried and removed, because a deep prefill there
  outgrew it ("The MX550's reserves, measured", below).
- `memory.weight_overhead_bp` (0 to 10000) is the share, in parts per ten
  thousand, that every pre-load fit and placement adds to the bytes the weight
  arena commits (`weight_arena_floor`) for first-fit tails past the floor and
  the driver's own memory during the load: the dense and paged fits, the
  streaming and paged arena grants, and the spill budgets all read the one value
  the snapshot carries (`VramInfo::weight_overhead_bp`), so they cannot
  disagree. Parts per ten thousand express a share below one percent exactly
  (the RX 7900 XTX's measured 0.8% is 80; a driver whose overhead is a few
  hundredths of a percent is a few). The arena commits at least its floor, so 0
  prices exactly the floor and under-prices any load that commits past it.
  Default: 200 (2%) on every device but the MX550 (31, below). Reading the room
  hides part of a load: on the MX550 the device-local heap's usage rose
  396,361,728 bytes over the load of Qwen3-0.6B, the floor (396,061,696) plus
  300,032 of the driver's own, while its `heapBudget` rose 983,040, so the room
  fell by 395,378,688, less than the floor. `weight_commit_over_floor_by_model`
  (`crates/infr-llama/src/seam/model/max_vram_tests/load_checks.rs`, ignored)
  prints that commitment over the floor per cached model, in parts per ten
  thousand of the floor, to size a device's row from the models it runs.

  Measured on the NVIDIA MX550 (Vulkan1, driver 620.85.02), three runs,
  byte-identical, with `weight_commit_over_floor_by_model`: the device-local
  heap's usage between the session open and the cold init's room reading, less
  the arena floor (`weight_arena_floor`), and as parts per ten thousand of the
  floor:

  | model                        | over the floor (bytes) | bp    |
  | ---------------------------- | ---------------------- | ----- |
  | Qwen3-0.6B `Q4_K_M`          | +300,032               | 7.58  |
  | Qwen3-1.7B `Q4_K_M`          | +600,064               | 5.32  |
  | Qwen3.5-0.8B `Q4_K_M`        | +1,126,400             | 20.70 |
  | Ternary-Bonsai-1.7B Q2_0_g64 | +718,848               | 14.67 |
  | Ternary-Bonsai-4B Q2_0_g64   | +1,947,136             | 16.46 |
  | Ternary-Bonsai-2-2B Q2_0     | +1,671,168             | 30.63 |

  `heapBudget` of that heap rose 983,040 bytes during every load. Ternary-Bonsai
  8B did not fit and Qwen3-30B-A3B is not cached, so no MoE and no model past 2
  GiB was measured. The row `nvidia-mx550-weight-overhead` sets 31, the largest
  value rounded up; every other device keeps the default 200.

- `memory.staging_ring` chooses the memory the weight-load upload staging ring
  (four 32 MiB slots) lives in: `auto`, `bar` or `system`. `bar` is the
  device-local host-visible heap (the BAR); a ring that does not fit it, slot by
  slot, lands in system memory regardless. A slot is as large as the size a
  buffer gets a block of its own at (`RING_SLOT_BYTES` equals `DEDICATED_MIN`),
  so it is a dedicated block, which the block-size cap on shared blocks never
  touches: a slot bigger than the BAR's heap is refused there with no driver
  call and goes to system memory, and a slot bigger than the system heap too
  fails the load as too big for its heap, where gpu-allocator, which placed the
  pool before heapr, asked the driver. `system` is host-visible system memory
  outside device-local memory, which no counted heap holds on a discrete device
  (on unified memory the guard counts every heap, so a pinned `system` ring is
  priced and admitted like the BAR ring), so the context fit prices the ring at
  0 and a load fails, naming the setting, on a device with no such memory type.
  `auto` (the default) takes `system` only where the driver itself reports a
  small separate BAR heap's budget (the raw `heapBudget`, no ceiling applied)
  below the heap's size and the guard prices the ring at twice its bytes (the
  NVIDIA MX550, 246 MiB BAR, driver 620.85.02), and `bar` everywhere else, so
  the Windows `memory.wddm_budget_pct` cap alone never moves it and a ReBAR
  staging type in the card's own heap never does either. That is a proxy
  measured on the MX550 only: another device with a separate BAR heap whose
  driver reports its budget below its size would move too, and `bar` pins it.
  The BAR ring fills faster: filling the ring measured 5.03 GB/s in the BAR
  against 3.74 GB/s in system memory there. A whole Qwen3-1.7B `Q4_K_M` load on
  the MX550 took 0.780, 0.783, 0.792, 0.857, 0.787 s with the ring in the BAR
  and 0.836, 0.834, 0.825, 0.847, 0.820 s with it in system memory (about 4%
  longer, 6 alternated reps per arm with the first dropped). The placement is
  resolved once per device, so the price a fit reads and the ring the load
  allocates agree. It does not move the pager's and the dense stream's rings,
  which have their own allocations.
- `memory.upload` chooses how host weight bytes reach device-local memory:
  `auto`, `direct`, or `staged`. `auto` (the default) uses direct mapped writes
  through a full-VRAM Resizable BAR heap on discrete GPUs
  (`DEVICE_LOCAL | HOST_VISIBLE` on a heap at least as large as the largest
  device-local heap, never on a small BAR window), and staged uploads through
  host-visible system RAM otherwise. `direct` forces direct mapped writes on any
  device-local host-visible heap (including small BAR windows), falling back per
  allocation to staged device-local memory when heap capacity or live budget
  runs out, and issuing atom-aligned flushes/invalidates when the chosen type
  lacks `HOST_COHERENT`. `staged` keeps weights in unmapped device-local memory
  and pins staging buffers and the weight-upload ring to system RAM (when
  available, never in a small BAR window). Pager arenas, activations, and KV
  caches stay in unmapped device-local memory under all three modes.
- `memory.placement` chooses which memory weights, KV cache, and activations
  live in on an integrated GPU: `auto`, `device_local`, or `system`. `auto` (the
  default) uses `device_local` unless a device/driver tuning row selects
  `system`. `device_local` places weights, KV cache, activations, and pager
  arenas in device-local memory, folding the unified-memory overflow type into
  `MemoryPlan` as their per-allocation fallback. `system` places those buffers
  directly in host-visible non-device-local system memory (preferring uncached
  `HOST_VISIBLE | HOST_COHERENT`, falling back to `HOST_CACHED`), falling back
  per allocation to device-local memory when the system heap fills (without
  allocating past heap size), and disables MoE paging, dense layer streaming,
  and the host tier because the weights are already in GPU-accessible system
  memory. On discrete GPUs and single-heap integrated GPUs (such as Intel Xe1
  under ANV, which exposes no non-device-local system heap), `system` is a no-op
  and resolves to `device_local`; the startup log and `infr tune show` say so,
  with the reason. No built-in row selects `system`: it remains opt-in through
  `memory.placement=system`. On the Ryzen 9 9950X3D's RDNA2 integrated GPU under
  Mesa RADV 26.3.3 (kernel `7.3.10-arch1-1`, release at `25f3a9b5b`), an
  end-to-end ABBA run (`system` / `device_local` / `device_local` / `system`,
  under `gatr perf`) had `device_local` ahead on every cell: Qwen3-0.6B Q4_K_M
  `tg128@d0` 60.19 t/s (60.17 / 60.20) against 78.39 t/s (78.40 / 78.38)
  (+30.2%), `pp512@d0` 621.99 (622.17 / 621.80) against 638.73 (638.99 / 638.47)
  (+2.7%); Qwen3-1.7B Q4_K_M `tg128@d0` 23.28 (23.28 / 23.27) against 30.40
  (30.39 / 30.40) (+30.6%), `pp512@d0` 239.89 (239.96 / 239.82) against 247.45
  (247.43 / 247.46) (+3.2%). System reads matched device-local bandwidth in the
  earlier probe ([vulkan-uma-memory.md](perf/vulkan-uma-memory.md)), but the
  end-to-end result decides the default; AMD Windows Raphael (where system reads
  are 2.0 to 3.4x slower) also stays on `device_local`.
- `memory.block_min_mib` and `memory.block_max_mib` (1 to 4096 each) are the
  block schedule of the Vulkan pool (heapr) for a memory type that is not
  host-visible: a type's first shared block is the minimum, each further open
  block doubles it (at most seven times), and the maximum caps it, as do the
  device's `maxMemoryAllocationSize` and the size of the type's heap. A buffer
  below 32 MiB (`DEDICATED_MIN`) larger than the block its type would open next
  gets a block of its own; a buffer of `DEDICATED_MIN` or more is dedicated
  instead. Where the allocation guard refuses the block a pooled buffer would
  open, the pool plans it once more with a shared block of exactly the buffer's
  size (counted among the type's open blocks, so it advances the doubling
  schedule), and refuses the buffer only if that block is refused too; this
  needs no parameter. A minimum above the maximum opens every block at the
  maximum. Host-visible types keep their own 4 to 64 MiB schedule. Default: 4
  and 256 on every device (`pool::MIN_DEVICE_BLOCK` and
  `pool::MAX_DEVICE_BLOCK`), the doubling schedule infr has run since `aad0c0d6`
  (gpu-allocator 0.28), which the heapr pool kept.
- `memory.retain_mib` (0 to 65536) is how many MiB of emptied shared blocks the
  pool keeps open per memory type that is device-local and not host-visible (the
  types the two block sizes apply to; a ReBAR window or a unified-memory
  host-visible type keeps only its last block), so the next forward reuses them
  instead of making them again. A type with one block open keeps it whatever
  this says; while a type has more than one open, a block that empties is kept
  while the type's empty blocks, it included, fit this budget, and destroyed
  otherwise. It is forced to 0 on a device that does not report
  `VK_EXT_memory_budget`, because the allocation guard there counts allocations
  by their own size and would never see a kept block; `infr tune show` says so
  there. Default: 0 on every device, which keeps only each type's last block,
  gpu-allocator's rule, which the heapr pool kept. The kept bytes show in
  `empty kept` on `INFR_PROF_VRAM=1`'s per-forward lines. They are counted as
  reclaimable room (`VramInfo::held`, the unified-memory spill and the
  `kv.overflow` placement), and an allocation the guard or the driver refuses
  destroys them before it is tried again.
- `rmsnorm.fuse_q8` (bool, default `true`) quantizes an RMSNorm's output in the
  norm's own dispatch when the next `Linear` takes int8 activations.
  `rmsnorm.fuse_q8_max_dim` (default `1024`) is the widest row that does so,
  except in a batch of at least `rmsnorm.fuse_q8_wide_min_rows` rows (default
  `32`): the fused kernel quantizes a row in one workgroup, serially. On the RX
  7900 XTX under RADV (`Vulkan0`), prefill with fusion on against
  `rmsnorm.fuse_q8=false` ran at 0.93 to 0.99 of the speed for 2 to 16 rows and
  0.995 to 1.01 for 32 and 64 (`pp2` to `pp64`, Qwen3-1.7B, Qwen3-8B and
  gemma-3-1b `Q4_K_M`, rows 2048, 4096 and 1152 wide). At several rows the int8
  blocks and scales are the same either way. At one row, 288 to 1024 wide, the
  fused route takes the wide build and the separate one the narrow build, so `y`
  can differ in its last bits ([backlog](backlog/rmsnorm-q8-wide-sum-order.md)).
- `memory.act_arena` (bool) packs a static forward's used `Internal` activation
  tensors and op-internal `ScratchPool` scratch, including batched MoE routing
  and DeltaNet split-scan scratch, into one lifetime-planned arena buffer
  (`infr_core::graph::plan_arena_with_scratch`) instead of allocating one buffer
  per tensor, explicitly zeroing only tensors read before a clean full write and
  falling back to `Internal`-only or separate buffers when the planned arena
  exceeds `maxStorageBufferRange`. The recorder places barriers by the byte
  range each command binds or copies (`Recorder::sync`), so views of the arena
  that share no bytes do not wait for each other. Default: `true` on every
  device. Validated bit-identical across Qwen3-8B, Qwen3-30B-A3B, gemma-3-12b,
  Qwen3.5-4B-MTP, and LFM3-1.7B on the RX 7900 XTX (`Vulkan0`, RADV): `pp2048`
  is +0.1–0.2% faster, `tg128` at `d0` and `d16384` is within 0.2%, and the
  activation reserve drops by ~55% on Qwen3-8B and ~64% on Qwen3-30B-A3B.
- `logits.decode_row` chooses where the LM head writes a session's decode logits
  row (`auto` or `direct`). `auto` (the default) writes a device-local buffer
  that the host reads through one copy per row it reads (recorded in-graph as an
  `Op::Copy` inside the forward command buffer on host-sampled decode steps, or
  via `HostLogits::read` otherwise), unless the `Readback` buffer is itself
  mapped device-local memory (the Intel Xe1 iGPU), which the head writes
  directly. The Raphael iGPU's `Readback` is not, so `auto` copies there, at no
  measured cost. `direct` always writes the host buffer, with no device copy,
  and the context fit prices no device bytes for the row. Default: `auto`; the
  row `radv-rx7900xtx-logits-direct` sets `direct` for the RX 7900 XTX under
  RADV, whose LM head loses its overlap with the work around it when it writes
  VRAM (Qwen3-0.6B `Q4_K_M` `tg128` 618.75 → 653.96 t/s). The per-call outputs
  (the prefill tap, the MTP verify batch and head) always write the host buffer.
  The output is bit-identical either way.

  Evidence from the diagnosis (measured on the XTX, decode replay):

  - The LM head dispatch itself is what slows: it costs about 80 us on the
    critical path per token writing host memory and about 160 us writing VRAM,
    so the head loses its overlap with the work around it under replay.
  - Excluded: clocks, host submit and wait, the argmax, and the allocation kind
    (pool, dedicated, `KvCache`, host-visible BAR VRAM).
  - Memory type does not predict the winner: a BAR-mapped VRAM row is as slow as
    a device-local one, so neither a memory-type nor a ReBAR rule can choose.

**`attn_split.decode_min_chunk` and `gemv.kq_fma`, forced.** Recorded 2026-11-22
and 2026-11-23, when PRs 105 to 107 became tuning parameters:

**Forced configurations, `Vulkan0`.** The GPU test set of the slice that made
them tuning parameters (49 tests: the golden, `gpu_seam_tolerance_*`, the split
and parity binaries, the new kernel tests) passed whole at the defaults on both
devices and under `INFR_NO_I8DOT=1`, `INFR_NO_COOPMAT=1`, both together and
`INFR_FORCE_WAVE64=1`. The two capability masks do not reach the whole-model
tests of `infr-llama` (`docs/testing/gpu-tolerance.md`), so those runs exercise
them in `infr-vulkan`'s tests only. Under `INFR_TUNE=gemv.kq_fma=true`, which
does reach them, 48 passed and `gpu_seam_golden_qwen3` did not: the fp32 decode
kernels give the continuation `0x94f246b09d34db5d`, the same one the 16-key
floor gives, where the blessed hash is of the int8 decode path. Every tolerance
test passed with it on, so the fp32 path is inside the CPU-reference tolerance;
the golden is a hash of one device's default path and is not expected to hold
under a forced kernel.

Measured 2026-11-23 on the RX 7900 XTX under RADV with
`INFR_TUNE=gemv.kq_fma=true,attn_split.decode_min_chunk=16` (both forced
together; the built kernels show `native_gemv_kq_fma_*`): every model's
`gpu_seam_tolerance_*` case passes, greedy check included. One test of the set
fails under the two together,
`gpu_seam_tolerance_float_runs_build_no_int8_kernel`, at its own guard: with
`gemv.kq_fma` forced the shipped configuration builds no int8 kernel under RADV
(the int8 prefill GEMM does not run there either: the `gemm_i8cm_kq` RADV
paragraph below), so the check says it cannot fail. Each alone, the same day,
device and driver, with `infr tune check` on Qwen3-0.6B Q4_K_M (every check of
the model's six configurations and the greedy check; no default was changed):

| Forced                                                     | Verdict | Closest to a bound                                                          | Decode worst KL, `gpu` (Int8) | Decode worst KL, `gpu-float` (Float, bound 8.5e-5) |
| ---------------------------------------------------------- | ------- | --------------------------------------------------------------------------- | ----------------------------- | -------------------------------------------------- |
| nothing                                                    | PASS    | 0.49 of it: `gpu-float` prefill mean KL 3.575e-6 against 7.3e-6             | 4.626e-3                      | 1.602e-5                                           |
| `--set kernels.vulkan.tune.attn_split.decode_min_chunk=16` | PASS    | 0.53 of it: `gpu-float-ub32` decode logit deviation 1.014e-3 against 1.9e-3 | 7.588e-3                      | 1.411e-5                                           |
| `INFR_TUNE=gemv.kq_fma=true`                               | PASS    | 0.57 of it: `gpu-float-ub32` decode logit deviation 1.091e-3 against 1.9e-3 | 1.564e-5                      | 1.564e-5                                           |

Each override is seen in the values. Against the unforced run's table, 27 decode
lines, one prefill line (`gpu-ub32`'s logit deviation) and one greedy token
count differ with the floor at 16; 23 decode lines, the same prefill line and
one token count with `gemv.kq_fma`, where the shipped configuration's decode
lands at the int8-free one's distance (its decode GEMVs are then the fp32 ones).
So on this device and driver, for this model, each is inside the rows on its
own.

**The RX 580 fork's contributions (recorded 2026-11-22 to 2026-11-28).** Phase
12 of the plans (`docs/plan/12-low-capability-vulkan.md`, last present at
`90540239`) brought kernels from the KessokuNet/infr fork for GCN-class devices
(issue 94). How its S3, S5, S6 and S7 became the parameters above, what was
declined and the rule for the fork's authorship, as the plan wrote them
("section 3" is the plan's rule that default kernel selection and output bits on
the RX 7900 XTX and the integrated GPU must not change). The watchdog
measurements and the work bound (its S1 and S2) are in
`docs/internals/dispatch.md`.

**S3, S5 and S7 arrived as PRs 105 to 107 and are now tuning parameters (branch
`fix/pr-followups`, 2026-11-22).** The fork's author opened the three as pull
requests and they were merged as written; on top of them each choice became a
parameter. For S3 and S5 the default is what was measured on the RX 580, on that
class of device only, so "must not change" (section 3) holds again for the RX
7900 XTX and the integrated GPU; S7 changes the queue they submit on, which
changes no output bit:

- **S3** (PR 107): `gemv.kq_fma`, on where the driver does not report an
  accelerated packed int8 dot. It selects the fp32 K-quant decode GEMV and its
  verify twin, `native_gemv_f32_mo` and the one-row bf16 reduction GEMV. Decode
  and MTP verify take the K-quant kernels from one predicate ahead of every int8
  route (`kq_fma_choice`), and the kernels' sums are `precise`, without which
  the verify twin was one ulp off its decode kernel on the RX 7900 XTX.
- **S5** (PR 105): `attn_split.decode_min_chunk`, 16 on a discrete slow-class
  device and 64 elsewhere. The floor moves every span under 32 times its value,
  so 16 changed decode up to 2047 keys and moved a GPU golden on the RX 7900
  XTX; with the parameter at 64 there the golden passes unchanged.
- **S7** (PR 106): `queue.family` (`auto`, `compute` or `graphics`), with `auto`
  taking a compute-only family by default wherever the device has a compute-only
  family that writes timestamps, by the project owner's decision (it keeps the
  desktop responsive): every discrete device, and an integrated GPU under the
  AMD Windows driver. On the RX 7900 XTX that costs 4.2% of decode and 1.1% of
  prefill. A compute-only family that writes no timestamps is refused.

The measurements on the two GPUs here are in the device pages and in the
sections above and below. The decision they leave open and what was not verified
(the RX 580 above all) are in the backlog
([`rx580-pr-parameters-open`](backlog/rx580-pr-parameters-open.md)).

**S6 done (PR 121, branch `fix/pr121-q4k-meta`, 2026-11-28).** The fork's packed
Q4_K header load landed as PR 121 and is the tuning parameter
`mmv_mrow.q4k_packed_meta`, on by default on every Vulkan device. It was
measured first on AMD RDNA2 integrated GPUs (the AMD Windows driver, measured
here, and RADV, the contributor's measurement). The output is bit-identical
(`packed_metadata_matches_scalar_exact` on both GPUs here, and identical
tolerance rows on and off); tg128 on both GPUs is in
[`perf/vulkan-q4k-packed-meta.md`](perf/vulkan-q4k-packed-meta.md). What it left
is in the backlog
([`q4k-packed-metadata-left`](backlog/q4k-packed-metadata-left.md)).

Declined: the fork's opt-in SSBO weight binding, which its own config doc marks
as producing wrong output in a model on the RX 580, and its GQA decode pass,
which its own commit measured as a 5–7% loss on its target. Native 64-lane
subgroup decode stays with plan 10's S4; the reporter measured no gain from it
on Q4_K_M (123.3 against 123.1 t/s), because K-quant decode never selects the
kernel family it switches.

Not analysed in the fork: KV paging, EXL3, vision and MTP additions, server
features, the extra CLI commands.

The fork's 203 non-merge commits are by its author, and many carry that author's
own trailers. They are taken as cherry-picks of the re-land hashes (the hashes
above), or as PRs the author opens, with every line of their messages kept as
written.

The hashes "above" refers to are the fork's, from plan 12's slice table (last
present at `90540239`): S1 `a35dac2f`; S3 `e600b702`, `23cda86d`, `d90b1c97`,
`688fdbca`, `26d639d6`, `ad2256df`, `a6929cd1` and `67582783`, plus the Vulkan
hunks of `244cd37c` and `6c0293a1` (not `ca67e1ee`); S5 `6b63767b` and
`a8e0977d`; S6 `ea3008ca` and `7a6147b3`; S7 `a9c50bce`.

**The MX550's reserves, measured.** Recorded 2026-12-09 and 2026-12-12 to
2026-12-16, as the post-load fit was ported and measured on the Intel Xe1 and
the NVIDIA MX550 (driver 620.85.02), and the MX550 was tried with a 32 MiB
post-KV reserve and the reserves were sized:

Run:
`INFR_DEV=Vulkan1 INFR_TUNE=memory.post_kv_reserve_mib=32 INFR_TEST_REQUIRE_MODELS=1 cargo nextest run -p infr-llama --release --run-ignored only --no-fail-fast --test-threads 1 -E 'test(vram_limit_tests)'`
(driver 620.85.02): 17/19 at 32 MiB; 19/19 at the default 256 MiB on the MX550
(`Vulkan1`) and 19/19 on the Xe1 (`Vulkan0`). Run the set serially — parallel
nextest on this box loses cross-test GPU contention (15/19 parallel, 19/19
serial).

- **S2a ported onto `main` (2026-12-09): the post-load fit no longer counts the
  upload staging ring.** The runner's cold init ends the weight-load scope
  (which drains and frees the ring, then waits in `drain_staging_ring` for
  asynchronous kernel BO reclaim) before `reclamp_ctx_to_live_room`, and every
  pre-load fit and budget holds back only `staging_past_reserve` (the ring past
  `POST_KV_DEVICE_RESERVE`, `0` today) instead of the ring beside the reserve.
  Live post-`gpu-allocator 0.28.0` measurements (2026-12-09):
  - **NVIDIA MX550 (`Vulkan1`, driver 620.85.02, `Qwen3-0.6B` Q4_K_M,
    `INFR_PROF_VRAM=1`):** at
    `'after the weight load and context fit, before the KV cache'`,
    `driver budget` rose 1,800.6 to 1,928.6 MiB (+128.0 MiB), `driver usage`
    fell 645.8 to 389.8 MiB (-256.0 MiB), `usage - by_type` fell 136.1 to 8.1
    MiB, and `open pool blocks` sat at 4.0 MiB (8.0 MiB at
    `after the session init` / `after the first forward` / end of run,
    `usage - by_type` 8.1–8.5 MiB). `Qwen3-0.6B` default context rose 5,120 to
    8,192 tokens (zero post-load re-clamp); `Qwen3-1.7B` went from refused at
    every context to 2,048 tokens in F16 KV (zero post-load re-clamp);
    `Qwen3-0.6B -p 4096 -n 0` stayed at `ubatch 1024` (1,280.8 t/s) instead of
    dropping to `ubatch 128` (555–616 t/s slow mode). `VK_EXT_memory_budget`
    updated synchronously at +0 ms (+384 MiB immediately, 0 ms wait).
  - **Intel Xe1 (`Vulkan0`, Mesa 26.3.1 ANV, `i915` UMA):** dropping the
    `4 × 32 MiB` staging ring updates `heapUsage` (-128 MiB) immediately, while
    `i915`'s async BO-free workqueue takes ~2 ms to return the `shmem` pages to
    Linux `MemAvailable`, so `heapBudget` transiently dips -128 MiB at +0 ms
    (net 0 MiB reclaimed) before rebounding +114–128 MiB at +2 ms.
    `VulkanShared::drain_staging_ring` now polls raw driver availability
    (`max_vram = None`, `held = false`) every 2 ms up to 100 ms until at least
    3/4 of the counted ring bytes reappear (0 sleeps on synchronous drivers).
  - **GPU `vram_limit_tests` verification (2026-12-09):** **19/19 PASS** on
    Intel Xe1 (`Vulkan0`: `auto_ctx_before_the_load_is_the_ctx_after_it`
    `excess = 0` on all 24 rooms, `unused = +14.2 / +17.2 MiB`;
    `clamped_kv_opens_no_pooled_block` (now
    `clamped_kv_commits_no_more_than_its_buffers_price`) `+0` on every room;
    `explicit_ctx_short_of_the_room_after_the_weights_is_refused` PASS) and
    **17/19 PASS** on NVIDIA MX550 (`Vulkan1`: `auto_ctx` `excess = 0` on all 24
    rooms, `unused = +7.3 / +9.3 MiB`;
    `overflow_spills_the_minimum_when_nothing_fits` PASS exact to the byte;
    `explicit_ctx_short_of_the_room_after_the_weights_is_refused` PASS). The 2
    streamed-spill failures on MX550 exposed a separate pre-existing non-ReBAR
    BAR accounting gap (fixed by pricing pager upload rings against VRAM only
    when they fit the device's `DEVICE_LOCAL | HOST_VISIBLE` BAR).

- **The 256 MiB post-fit pool-block caveat is gone.** `gpu-allocator 0.28.0`
  (`aad0c0d6`, 4 MiB first blocks) landed on `main`, and live MX550
  `INFR_PROF_VRAM=1` confirms `open pool blocks` stay at 4.0 MiB at the fit and
  8.0 MiB through session init and forward (`usage - by_type` 8.1–8.5 MiB),
  instead of opening a 256 MiB block behind the re-clamp's back.

**The two gaps that blocked it, closed 2026-12-12:**

- **A whole-buffer placement past the price.**
  `overflow_spills_an_explicit_ctx_that_does_not_fit` left 109,445,120 bytes
  free against a 111,232,512 reserve: the split priced 1,174,405,120 bytes and
  the backend committed 1,180,368,896. The 5,963,776 bytes are the 42 spilled KV
  buffers' GPU page tables — host-mapped but device-addressed, so the driver
  charges device heap 0 for them. Nothing priced it. `kv_stays_in_vram` now
  keeps one more buffer's commitment free past the reserve, which is the
  placement's granularity; the case passes at 32 MiB.
- **The fit planned room the guard did not have.** Not the activation cache,
  which read 0 at the refusal. The 128 MiB upload staging ring is allocated on
  the device's small device-local host-visible heap, and that driver lowers
  `heapBudget` by what is allocated there, so the guard's free figure for that
  heap fell by 232,783,872 bytes (222 MiB) while the ring stood. The weight load
  is now priced at twice the ring's bytes where the driver reports the heap's
  budget below its size (`staging_ring_price`), and `VramInfo::held` keeps the
  activation memory the backend holds out of every plan; the 892 MiB case now
  loads instead of being refused mid-way.

**The ring lever, done 2026-12-13:** `memory.staging_ring` (`auto`, `bar`,
`system`) places the weight-load ring in host-visible system memory, and `auto`
does so where the driver itself reports a small separate BAR heap's budget (no
ceiling) below its size and the guard prices the ring twice
(`staging_heap_lowers_budget_from`, the MX550; the Windows budget cap alone does
not move it), so `WeightLoadCost::staging` is 0 there and the fit,
`staging_past_reserve` and the guard's held bytes agree. Measured on the MX550
(driver 620.85.02): filling the ring runs 3.74 GB/s in system memory against
5.03 GB/s in the BAR (`uma_probe`, 479 MiB, 7 rounds); a whole `infr run` load
of Qwen3-1.7B `Q4_K_M` took 0.780, 0.783, 0.792, 0.857, 0.787 s with the BAR
ring and 0.836, 0.834, 0.825, 0.847, 0.820 s with the system ring (6 alternated
reps per arm, the first dropped), and 0.779, 0.793, 0.785, 0.823, 0.809 s with a
32 MiB BAR ring. The 32 MiB set was 17/19 before, 18/19 with either alternative
ring; with the system ring both premise cases below pass.

**Finding, settled 2026-12-13 (the one remaining failure of the 32 MiB set):**
`auto_ctx_before_the_load_is_the_ctx_after_it` bounded what the fit priced and
the load did not take by the ring's price, which is 0 with a system ring. For
Qwen3-0.6B it reported 8,604,242 bytes at every room. The diagnostic row showed
what that figure was: the fit priced the arena floor (396,061,696) plus the 2%
allowance (7,921,234); the load committed 396,361,728 bytes of heap usage on the
device-local heap (the floor and 300,032 of the driver's own), and that heap's
`heapBudget` rose 983,040 during the load. `alloc_room` reads `budget - usage`,
so the room fell by 395,378,688, less than the floor: the 683,008-byte gap was
the budget drift plus the driver's overhead, not an over-price in the floor. The
test now measures the load as the usage delta and holds it to the fit (committed
at most priced; priced at most committed plus the ring's price and the allowance
the fit used), printing the budget drift. The allowance is now
`memory.weight_overhead_bp` (default 200, 2%); the MX550's value comes from the
`weight_commit_over_floor_by_model` probe (committed over floor, in parts per
ten thousand, per cached model; it needs `INFR_MEASURE=1`), which ran on the
MX550 (Vulkan1, driver 620.85.02) three times, byte-identical: over the floor,
Qwen3-0.6B +300,032 bytes (7.58 bp), Qwen3-1.7B +600,064 (5.32), Qwen3.5-0.8B
+1,126,400 (20.70), Ternary-Bonsai-1.7B +718,848 (14.67), Ternary-Bonsai-4B
+1,947,136 (16.46), Ternary-Bonsai-2-2B +1,671,168 (30.63); `heapBudget`
+983,040 every time. Bonsai-8B did not fit and no MoE was cached, so none was
measured. The row `nvidia-mx550-weight-overhead` sets 31 (the largest, rounded
up); every other device keeps 200.

**The 32 MiB row, shipped and removed 2026-12-13:** with the system ring and the
31 row, the whole `vram_limit_tests` set, run serially on the MX550 (Vulkan1,
driver 620.85.02) with `memory.post_kv_reserve_mib=32`, ran 20 tests and passed
all 20, the probe included, and the row `nvidia-mx550-post-kv-reserve` set 32.

That set is shallow, and a deep fill then showed 32 MiB undercuts real use. The
row was removed; the MX550 is back at the generic 256.

Verification of the removal, 2026-12-13: on the MX550 (Vulkan1, driver
620.85.02) with the row removed (`memory.post_kv_reserve_mib` at the default
256), the `vram_limit_tests` set ran 20 tests and passed all 20. Command:
`INFR_DEV=Vulkan1 INFR_TEST_REQUIRE_MODELS=1 cargo nextest run -p infr-llama --release --locked --run-ignored only --no-fail-fast --test-threads 1 -E 'test(vram_limit_tests)'`.

The fill:
`INFR_DEV=Vulkan1 INFR_PROF_VRAM=1 infr bench <model> -p 512 -n 16 -d 16384 -r 1`
on the MX550, driver 620.85.02, release build of 7ec7fa86.

- With the row, Qwen3-0.6B-Q4_K_M and Ternary-Bonsai-1.7B-Q2_0_g64 both get past
  the context fit (q8_0 KV, resident) and then fail mid-prefill. The error is
  "VRAM budget exceeded: 128.0 MiB requested (the new shared block a 24.0 MiB
  buffer opens) + 1.89 GiB already in use (live driver budget) > 1.99 GiB
  budget" for Qwen3-0.6B, and 1.98 GiB in use (26.5 MiB buffer) for Bonsai-1.7B.
- The VRAM checkpoints for Qwen3-0.6B show three things during the deep prefill:
  the driver's own memory (usage − device_used) grew from 26.9 MiB after session
  init to 85.3 MiB at its high, at forward 16; activations peaked at 115.5 MiB,
  served from a 128 MiB pool block; and the driver budget fell from 1928.8 to
  1886.9 MiB. Highest usage was 1525.8 MiB at forward 16. These reconcile with
  the error: the guard's "already in use" is the device-local total minus the
  free figure the driver's budget reports (`budget_snapshot_of` in
  `crates/infr-vulkan/src/alloc/guard.rs`), so a fall in the budget counts as
  use. The 2294.0 MiB is both device-local heaps summed (the 2.00 GiB VRAM heap
  plus the 246 MiB BAR heap), and 2294.0 − 1886.9 + 1525.8 ≈ 1932.9 MiB ≈ 1.89
  GiB.
- With `INFR_TUNE=memory.post_kv_reserve_mib=256`, the same two cells are
  refused cleanly up front: "prompt 16385 + gen 0 exceeds the session KV
  capacity" of 15360 and 13312 tokens.
- Six other cells (Qwen3.5-0.8B, gemma-3-1b-it, Ternary-Bonsai-2-2B, each at
  d16384 and d32768) ran to completion with no error, with the 32 MiB row in
  place; only the two failing cells were re-run at 256.
- Every remaining cell was refused up front with "context N does not fit this
  device" under both reserves: Qwen3-1.7B, Bonsai-4B and Bonsai-8B at both
  depths, plus Qwen3-0.6B and Bonsai-1.7B at d32768.

**Finding, settled 2026-12-13: the up-front "context N does not fit this device"
refusals.** At 16k and 32k on dense models whose KV exceeds the card, the fit
gives up on weight streaming: "context N does not fit this device: after its KV
cache (...) and the activation reserve, 0.00 GB is left for streaming the X GB
of dense weights, below the streaming floor". It predates the 32 MiB row. The
automatic q8 rung that sat before it in `vulkan_moe_binder` is gone (the owner
decided 2026-12-13 that the KV precision is never lowered on its own), so the
refusal prices the session's own format (f16 unless the user set one) and, where
the spill is armed (the default now), the same placement spills the cache or
refuses with "even with its whole KV cache in system RAM". The streaming-floor
refusal is what remains where the spill cannot arm (unified memory, no
`VK_EXT_memory_budget`, an `INFR_CACHE` override) or the user set
`INFR_KV_OVERFLOW=0`; it now names a smaller `--ctx`, an explicit q8_0 cache,
`INFR_DEV=cpu` and `kv.overflow`.

**Finding, re-checked 2026-12-13: the pre-load check and the load do not price
different KV formats; the late refusal is by design.** The earlier reading was
that `vulkan_session(ctx)` accepted windows up to 28160 through a q8 pin the
load did not see. The pin is gone, so both read one pair, `kv_fit_fmts()` (f16
unless the user set a format). What survives is that the pre-load refusal
(`refuse_unallocatable_kv`) is provable only: it prices the cheapest cache the
window could allocate (`kv_floor_alloc_bytes`), so an explicit window between
the f16 fit and that floor passes it and is refused at the load, with exact
numbers. Evidence, MX550 (Vulkan1), driver 620.85.02, an f16 cache and the spill
off, the probe lines of
`a_fitted_ctx_fills_to_its_length_without_a_guard_refusal` run with
`--no-capture` before that test was moved to a user-set q8_0 cache. Qwen3-0.6B:
40960 refused before the load ("its KV cache alone needs at least 2.32 GiB
(requested F16/F16), and only 1.60 GiB can be allocated"); 24576, 16384, 12288
and 11776 refused at the load ("does not fit this device", caches of 2.82, 1.88,
1.41 and 1.41 GB priced F16/F16); 10240 and 11264 accepted and served 8192 after
the load. Ternary-Bonsai-1.7B: 32768 refused before the load, 19968, 13312,
10240 and 9728 at the load, 8704 and 9216 accepted and served 7168. With the
spill on such windows spill instead of being refused late. No test pins the late
refusal's wording, and none is owed: the format both sides price is one value
now.

**Reserve sizing, measured and decided 2026-12-13.**

Bisection: 111f53fc's deep-fill test
`a_fitted_ctx_fills_to_its_length_without_a_guard_refusal` on the MX550
(Vulkan1, driver 620.85.02), with `INFR_TUNE=memory.post_kv_reserve_mib=N`:

| Reserve (MiB) | Result |
| ------------- | ------ |
| 144           | FAIL   |
| 200           | FAIL   |
| 214           | FAIL   |
| 228           | PASS   |

- The smallest passing reserve is in (214, 228] MiB.
- Every failure was "128.0 MiB requested (the new shared block a 20.5–29.0 MiB
  buffer opens)".
- Served ctx at 214: Qwen3-0.6B 17152, Ternary-Bonsai-1.7B 15360.
- Served ctx at 228: Qwen3-0.6B 15360, Ternary-Bonsai-1.7B 13312.

Components at 228 MiB, measured with
`INFR_PROF_VRAM=1 infr bench <model> -p 512 -n 4 -d D -r 1`: Qwen3-0.6B at
D=14800 (ubatch 512, q8_0 KV), Bonsai-1.7B at D=12750 (ubatch 256, q8_0 KV).

| Component                          | Qwen3-0.6B                     | Bonsai-1.7B                    |
| ---------------------------------- | ------------------------------ | ------------------------------ |
| Activation peak                    | 125.5 MiB                      | 105.6 MiB                      |
| Open pool blocks at the end        | 248.0 MiB (62.7 sub-allocated) | 120.0 MiB (45.7 sub-allocated) |
| Usage after session init → highest | 1289.8 → 1541.8 MiB            | 1267.8 → 1517.8 MiB            |
| Driver budget                      | 1928.8 → 1898.8 MiB            | 1928.8 → 1887.1 MiB            |
| Highest usage − device_used        | 205.3 MiB                      | 220.5 MiB                      |

- "Usage − device_used" counts the free space inside open pool blocks. So the
  driver's own growth is small, and the earlier 26.9 → 85.3 MiB "driver growth"
  was mostly block slack.
- What the reserve pays for: the activation peak, rounded up into 128 MiB shared
  blocks (a second block can open for a 20–29 MiB buffer), plus 30–42 MiB of
  budget drift.

Decision (orchestrator, 2026-12-13):

- Keep the generic 256 MiB default. It is measured adequate on the MX550 with
  28–42 MiB of margin, and the deep-fill test guards it.
- No component formula now. Its biggest term is the pool's block growth
  ([`pool-growing-blocks`](backlog/pool-growing-blocks.md)), which was
  gpu-allocator's when this was decided and is heapr's since then, on the same
  block schedule.
- No interim dedicated-allocation retry: heapr would build it twice.
- The requirement: near the budget, an allocation must not commit a block much
  larger than itself (size the block to need, or fall back to an allocation of
  its own). The deep-fill test was heapr's acceptance check, with a target
  reserve of about the activation peak plus drift, 140–170 MiB on the MX550.
- Also decided (owner, 2026-12-07, through the orchestrator, carried over from
  the backlog's old `load@4k` entry): the post-load re-clamp keeps lowering the
  chunk when the requested context needs it, and `infr bench`'s `+16` stays,
  because its untimed warmup turn runs through the same session.

- **The default context's spill rung is now refused before the load when the
  weights leave it no room.** `auto_ctx_before_the_load_is_the_ctx_after_it`
  went red once the spill defaulted on (its Qwen3.5-0.8B case at 1100 MiB, run
  on the MX550, a discrete NVIDIA card: opened at the 1024-token minimum, then
  refused after the weights took 544,276,480 bytes, 0.01 GiB short of the spill
  reserve). `SeamModel::refuse_spill_short_of_room` prices the reserve against
  the room the resident footprint leaves, and the paged or streamed footprint's
  only when the resident spill fails, and refuses before the load, with the
  re-clamp's own message (`refuse_spill_short_of_reserve`). The explicit-context
  spill has no room check: placement may stream the weights where the check
  would price them resident
  (`a_streamed_spill_is_priced_before_an_automatic_host_tier` and two other
  tests failed when it was applied there), so an explicit window whose weights
  leave less than the reserve is still refused after the load. Its host check
  (`refuse_unhostable_ctx`) does try the paged and streamed footprints, but only
  when the resident one is refused.
- **The deep-fill test runs a user-set q8_0 cache.** It guards the post-KV
  reserve at the deepest fill the card serves; with no automatic q8 an f16 cache
  fits half that depth (Qwen3-0.6B 8192 and Bonsai-1.7B 7168 against 15360 and
  13312 at 256 MiB), so the test now sets `kv.type_k` / `kv.type_v` to q8_0
  itself and heapr's acceptance depth is unchanged.

**The post-KV reserve after fit-to-request (office-infr, 2026-12-16, on
`land/heapr-s4` at `3caa274e`).** S4c sizes a refused shared block to its
request. With it, the smallest `memory.post_kv_reserve_mib` with which
`a_fitted_ctx_fills_to_its_length_without_a_guard_refusal` passes on the MX550
is in (124, 128] MiB; before S4c it was in (214, 228] MiB. The bisection went
256, 128 pass, then 64, 96, 112, 120, 124 fail, one run per step. The failing
steps were refused at a 32.0 MiB request (Qwen3-0.6B) or a 23.5 to 26.8 MiB new
shared block (Bonsai-1.7B). A row lands only in 140 to 170 MiB, so no row landed
and the default stays 256. At 128 Qwen3-0.6B served 17152 tokens against 15360
at 256, and Bonsai-1.7B 18944 against 13312. Re-confirmed on `main` (`5800d299`,
2026-12-16: `128` pass on `Qwen3-0.6B` `17152` and `Ternary-Bonsai-1.7B`
`18944`, `124` fail on `Ternary-Bonsai-1.7B` at a `32.0 MiB` request), where
`INFR_PROF_VRAM=1` `infr run`/`infr bench` at `128` on `Ternary-Bonsai-1.7B` ctx
`18944` hit a `12.8–13.8 MiB` right-sized refusal on forward 54–56, confirming
`128` sits right on the edge.

**Premise cases, as found before the ring lever:** with the ring held back, the
room a minimum-context session needs to load is above the room at which its
cache would spill, so two cases fail on their premise rather than on the
placement: `overflow_spills_the_minimum_when_nothing_fits` (the 1024-token
minimum now runs whole in f16 VRAM — 56 buffers resident, 0 host) and
`overflow_streams_weights_beside_a_wholly_spilled_cache` (the split keeps 2 of
56 buffers in VRAM, 167,772,160 bytes, where the test wants a whole spill). The
lever was the ring's placement, which landed (above).

**The red test exists, 2026-12-13:**
`a_fitted_ctx_fills_to_its_length_without_a_guard_refusal`
(`seam/model/vram_fill_tests.rs`, ignored). It searches the largest explicit ctx
that opens and survives a one-token load (512-token steps, auto ctx to the
trained ctx, acceptance assumed monotone; the device's memory in use is settled
before every session), fills the capacity the session serves, decodes 4 tokens,
and asserts at least one token decoded and at least the prompt's rows cached. On
the MX550 (Vulkan1), driver 620.85.02, Qwen3-0.6B and Bonsai-1.7B, both on q8_0
KV: at `INFR_TUNE=memory.post_kv_reserve_mib=32` it FAILS with the guard
refusal. Qwen3-0.6B: ctx 20992 requested, 19200 served, filling 19195 tokens:
"VRAM budget exceeded: 64.0 MiB requested (the new shared block a 16.0 MiB
buffer opens) + 1.95 GiB already in use (live driver budget) > 1.99 GiB budget".
Bonsai-1.7B: 16896 requested, 16896 served, filling 16891 tokens: 128.0 MiB
requested (a 22.5 MiB buffer) + 1.98 GiB. At the default 256 it PASSES:
Qwen3-0.6B 20992 requested, 15360 served, 15355 tokens filled (15358 rows
cached); Bonsai-1.7B 16896 requested, 13312 served, 13307 tokens filled (13310
rows cached). The Xe1 (Vulkan0, unified memory) was tried before the skip and
passed in 1209 s: the fit accepts the whole trained window (Qwen3-0.6B 40952 of
40960 tokens, Bonsai-1.7B 32760 of 32768, f16 KV), so there is no boundary
search and no reserve to undercut. The test now skips there, printing why.

Recorded 2026-12-13 and 2026-12-14, on the Xe1 (`Vulkan0`, Mesa ANV 26.3.1),
where the `vram_limit_tests` read a system-wide `VK_EXT_memory_budget` figure
that moved under them. `auto_ctx_before_the_load_is_the_ctx_after_it`, whose
2026-12-13 flake is open in
[`unified-budget-drift-tests`](backlog/unified-budget-drift-tests.md):

Six more back-to-back runs of the vram_limit suite on a quiet machine, with
`--no-capture`, all passed (26/26 each), so the failure text is still not
captured. A passing run shows the mechanism: at 1400 MiB Qwen3.5-0.8B the budget
moved −14,680,064 bytes across the load (+13 to +28 MiB at every other room),
the session opened 14848 and ran 14592, an excess of 3,932,160 bytes, within
`AGREEMENT_SLACK` that time. On 2026-12-14, with a 96 MiB host-memory churn
running beside it, it passed 6 of 6 reps, and `retry_if_moved` re-ran a room in
4 of them (Qwen3-0.6B at 1200 and 1300 MiB, at 1200 MiB, at 1300 MiB, and at
1800 MiB), after the reading moved 44 to 113 MiB (the "re-run:" lines). The
retry is what absorbed the drift there.

The clamped tests (`clamped_default_ctx_allocates_its_estimate`,
`clamped_kv_commits_no_more_than_its_buffers_price`) and their probe
(`usable_room`), recorded 2026-12-14 with `2527e50d`, which made the probe
return its own run as the sweep's tightest result and start the seeded rooms
`ROOM_MARGIN` above it ("the change" below), with a 96 MiB host-memory churn
running beside them:

Under the same churn, 4 of the 6 clamped test runs (3 reps) retried the 1182 MiB
run (moves of 28 to 49 MiB), and the probe retried at 1150 MiB in 2 reps (39 and
45 MiB). The retry saved the four 1182 MiB runs; the two at 1150 MiB were
refused again, and `usable_room` then stepped up to 1182 MiB, which ran. All 3
reps passed. Before the change, one clamped test failed in 3 of 3 reps under
that churn. On a quiet Xe1 the reading moved up to 28 MiB across a weight load,
which is what the margin is sized to; the margin is slack for that, not a bound
on larger moves.

`gemv_sg.rows` (2, 4 or 8; default 2), `gemv_sg.min_out` and `gemv_sg.max_out`
set the dense subgroup GEMV's rows per workgroup and output band, and
`gemv_sg.width` its subgroup width ("Subgroup width and rows of a `params.glsl`
kernel", below).

`gemv_id_sg.rows`, `gemv_id_sg.min_out` and `gemv_id_sg.max_out` set the
subgroup expert (id-indexed) decode GEMV's own rows per workgroup (only 2, 4 and
8 have builds; any other value keeps the tree id kernel) and output band.
Defaults: `2`, `2048` and `8192`, the values the dense `gemv_sg.*` parameters
default to, which used to govern this route too. `gemv_sg.enabled = false` still
turns both routes off.

`mmv_mw.fuse_quant` (default `false`) has the one-row int8 decode GEMV quantize
its activations inline (the `_fuseq` builds) instead of a separate `quant_q8`
dispatch, for the formats that have a fused build.

`gemm_proj.warp_min_m` (`1..=max`, default `768`) is the fewest rows that take
the 8-warp `BN=256` f16 projection GEMM (`native_gemm_warp_f16`) over the 64x64
`native_gemm_f16`, where `out_f` is a multiple of 256.

`gemm.i8_coopmat_q8` (default `false`) turns on the int8 cooperative-matrix Q8_0
prefill GEMM (`native_gemm_i8cm_q8_0`) where `caps.i8_coopmat` holds and the
accumulator-layout probe recognised the driver's layout.

`gemm_i8cm_kq.enabled` (default `false`) turns on the int8 cooperative-matrix
prefill GEMM (`native_gemm_i8cm_kq`) for the K-quants (Q2_K to Q6_K), Q2_0,
PQ2_0, IQ4_NL, IQ4_XS, Q8_0, Q4_0 and Q4_1 weights. It still needs int8
cooperative matrices and an accumulator layout the init-time probe recognised
(`i8cm_kq_ready`); a shape off every tile, or one whose grid passes the
workgroup-count limit, falls back to the GEMM it would otherwise take (the f16
cooperative-matrix GEMM, or for Q4_K the dp4a mmq GEMM where no warp tile fits);
for Q8_0, `gemm_f8cm.enabled` and `gemm.i8_coopmat_q8` sit earlier in the
dispatch chain and take a resident weight first when on. Two rows set it, and
`INFR_TUNE=gemm_i8cm_kq.enabled=…` or
`--set kernels.vulkan.tune.gemm_i8cm_kq.enabled=…` overrides them:
`amd-proprietary-i8cm-kq` sets it `true` under the AMD proprietary driver
(`AMD_PROPRIETARY`), measured on 2026-11-15 on an RX 7900 XTX under the Windows
driver (Qwen3-1.7B Q4_K_M pp512 7580.6 and 7504.5 to 11901.5 and 11869.9 t/s,
two interleaved runs); the row matches Linux AMDGPU-PRO too, where nothing was
measured. `amd-proprietary-rdna4-i8cm-kq-off` sets it back to `false` on RDNA4
under that driver, because the speedup was measured on RDNA3 and RDNA4 runs the
gfx12 build of the kernel. Under RADV no row sets it: it arms there but loses
prefill (below).

Recorded 2026-12-23 for `Q2_0` under the RDNA4 row's driver (RX 9060 XT, AMD
Windows 26.11.2): this GEMM is much further from the CPU reference than the
64x64 `native_gemm_q2_0` tile, and no faster than an f16 warp GEMM
(`gemm.q2_warp`, below). Ternary-Bonsai-8B `Q2_0_g64`, a 1089-token prompt,
64x64 tile then this GEMM: prefill KL max 3.70e-5 and 1.54e-2, mean 9.28e-7 and
2.76e-4; decode KL mean 9.87e-5 and 2.47e-4; top-1 equal. pp512 at depth 0 on
the 8B ran 942 t/s with the 64x64 tile, 2507 with this GEMM and 2576 with the
f16 warp GEMM. The other formats are unmeasured there.

`gemm_i8cm_kq.l_fill_per_cu` (`0..=max`, default `2`) is the workgroups per
compute unit the large tile's grid (`I8cmTile::L`, 128 tokens x 128 weight rows)
must reach before `native_gemm_i8cm_kq` takes it over the medium tile
(`I8cmTile::M`, 64 x 64; `i8cm_kq_choice`). Below that fill the medium tile's
fourfold grid keeps more compute units busy; a shape only the large tile fits
takes it whatever the fill, and `0` takes the large tile wherever it fits. No
row sets it; the tile figures are below.

Recorded 2026-11-15, when the int8 K-quant prefill GEMM (`gemm_i8cm_kq`) landed,
on the AMD Windows driver. Tiles: two (`I8cmTile::L` 128x128, `M` 64x64) chosen
by grid fill (`i8cm_kq_choice`). Forcing one tile everywhere on Qwen3-1.7B
pp512: the fused gate/up 417.1 us (L) against 491.6 us (M); the 2048-wide
projections 103.6 against 101.5 us; `ffn_down` 347.6 / 304.7 against 354.7 /
298.8 us (Q6_K / Q4_K); the 1024-wide K/V 101.4 against 64.2 us.

Recorded 2026-12-02, when `gemm_i8cm_kq` was run under RADV (RX 7900 XTX, Mesa
RADV 26.3.1): the tier arms there — the layout probe recognises this driver's
fragment layout, and `i8cm_kq_matches_its_decomposition` passes for Q4K/Q5K/Q6K
(worst error / term sum 3.79e-8 to 4.46e-8) when forced with
`INFR_TUNE=gemm_i8cm_kq.enabled=true` — and it LOSES prefill: pp512 falls from
14,721–14,829 to 13,012–13,141 t/s on Qwen3-1.7B Q4_K_M (−11.5%) and from
3,258–3,279 to 3,007–3,017 on Qwen3-8B Q6_K (−7.5%), three interleaved runs
each; tg128 is unchanged (120.2–121.0 against 120.4–121.4). So RADV gets no
performance row for it and the gate stays as it is: the int8 tolerance
configurations keep preflighting on the f16 cooperative-matrix GEMMs there.

Recorded 2026-11-30 on RDNA4: the int8 coopmat GEMMs have a `_gfx12` build each,
which the layout probe selects (`caps::I8cmLayout`): RDNA4 blocks its
accumulator fragments (component `i` of lane `l` holds row `8*(l>>4) + i`),
RDNA3 interleaves them (`2*i + (l>>4)`). RX 9060 XT, Mesa RADV 25.3.5,
`5ac0d13f`, Qwen3-1.7B Q4_K_M, `infr bench <model> -p 2048 -n 0 -r 10`, order A
B B A A B B A, each run started below 50 °C, 1-minute load 0.09 to 0.62. B
turned on the Q8_0 and the K-quant tier (today
`INFR_TUNE=gemm.i8_coopmat_q8=true,gemm_i8cm_kq.enabled=true`):

| Variant     | pp2048 t/s, the four runs      | Mean   |
| ----------- | ------------------------------ | ------ |
| A, i8cm off | 7896.1, 7885.1, 7880.3, 7881.4 | 7885.7 |
| B, i8cm on  | 7942.2, 7936.7, 7932.8, 7936.5 | 7937.1 |

B is +0.65%, higher in every pair, but its shader clock read 2 to 3% higher
after the runs, so the gain cannot be told from the clocks. No row turns the
tier on under RADV. The op parity tests pass there with it forced on, and
`gpu_seam_tolerance` passed 13 of 14, the one failure a VRAM-budget refusal that
`main` showed without the tier. A decision would need pinned clocks or many more
pairs. The AMD Windows driver has not run these builds on RDNA4.

`gemm.float_coopmat` (default `true`) lets float-weight prefill Linears (F16,
and BF16 through the quantised-weight route) take the cooperative-matrix GEMMs
(`native_gemm_f16`, `native_gemm_warp_f16`, `native_gemm_warp_f16_sk`,
`native_gemm_warp_bf16*`). Off, those Linears take the non-coopmat fma GEMM
(`native_gemm_fma_f16`, `native_gemm_fma_bf16`) instead, while attention,
K-quant and int8 coopmat GEMMs stay on coopmat. It exists because the RDNA3
(RADV) and RDNA4 (RADV, AMD Windows) float coopmat GEMMs produce large
first-position KL excess on LFM3-F16 that the fma GEMMs do not (resolved
2026-12-25: intrinsic to `Act::F16` activation narrowing, below), so the switch
gives a clean accuracy and speed A/B of the two routes. Three rows set it:

**Row (2026-12-12): `radv-rdna4-float-coopmat-off` sets it to `false` on RDNA4
under RADV** (`vendor = amd`, `arch = AmdRdna4`, `driver = MESA_RADV`), the
owner's choice of accuracy: RDNA4's coopmat accumulate floors every term toward
minus infinity, a one-signed bias that LFM3-F16 failed the tolerance gate on
([`rdna4-coopmat-accumulate`](backlog/rdna4-coopmat-accumulate.md)); set the key
to `true` to get the coopmat GEMMs back on RADV. The AMD Windows driver on the
same card has its own row, below. Every figure below is from F16 models; BF16
takes the same route and is unmeasured.

Setup: RX 9060 XT (RADV GFX1200, Mesa 26.3.1, kernel 7.3.7-arch1-1), `Vulkan0`,
release build of `c5ea4e31`, `--config` an empty file,
`INFR_TUNE=gemm.float_coopmat=true|false`, runs alternated ON OFF OFF ON,
`infr bench <model> -p P -n 0 [-d D] -r 3 (-r 2 at depth) --dev Vulkan0 --json`,
1-minute load 0.28 to 0.93 at the start, 2026-12-12. The two ERNIE ON runs at
pp512 and pp2048 spread widely, so those ratios are loose. One-row decode is
unchanged (it takes the GEMV path), but multi-row F16 Linears (such as an MTP
verify, `m` of 2 or more) take the fma GEMM too (`float_linear` and
`gemm_route_caps` in the adapter); for BF16, small `m` takes the multi-row arm
first. Decode throughput was not measured.

The speed it costs, prefill t/s per run, ON (coopmat) then OFF (fma):

| Model, cell                        | ON (coopmat) t/s   | OFF (fma) t/s    | Mean ON  | Mean OFF | OFF / ON |
| ---------------------------------- | ------------------ | ---------------- | -------- | -------- | -------- |
| LFM3-1.7B-F16 pp512                | 2401.22, 2200.45   | 1520.39, 1522.39 | 2300.84  | 1521.39  | 0.661    |
| LFM3-1.7B-F16 pp2048               | 2346.78, 2344.69   | 1602.11, 1600.81 | 2345.74  | 1601.46  | 0.683    |
| LFM3-1.7B-F16 pp512@d16384         | 2326.55, 2322.58   | 1532.42, 1534.70 | 2324.57  | 1533.56  | 0.660    |
| ERNIE-4.5-0.3B-PT-F16 pp512        | 12841.42, 10658.61 | 6238.98, 6066.02 | 11750.01 | 6152.50  | 0.524    |
| ERNIE-4.5-0.3B-PT-F16 pp2048       | 13080.50, 16475.12 | 8595.00, 9219.51 | 14777.81 | 8907.26  | 0.603    |
| ERNIE-4.5-0.3B-PT-F16 pp512@d16384 | 7124.33, 7092.72   | 5388.13, 5373.61 | 7108.52  | 5380.87  | 0.757    |

Accuracy, GPU against the plain f32 reference, max KL over positions, config
`gpu`, ON then OFF per phase:

| Model, prompt            | First, ON | First, OFF | Prefill, ON | Prefill, OFF |
| ------------------------ | --------- | ---------- | ----------- | ------------ |
| LFM3-1.7B-F16 p0         | 1.3794e-4 | 3.8309e-7  | 2.8058e-5   | 3.4986e-7    |
| LFM3-1.7B-F16 p1         | 1.9099e-4 | 6.6130e-7  | 1.0537e-5   | 7.2119e-7    |
| LFM3-1.7B-F16 p2         | 5.3191e-5 | 1.2305e-7  | 2.5402e-5   | 1.6784e-6    |
| ERNIE-4.5-0.3B-PT-F16 p0 | 2.8803e-6 | 7.9442e-7  | 3.4242e-6   | 1.8385e-6    |
| ERNIE-4.5-0.3B-PT-F16 p1 | 1.2655e-5 | 1.0156e-6  | 1.8213e-5   | 4.6233e-6    |
| ERNIE-4.5-0.3B-PT-F16 p2 | 9.2532e-5 | 6.3805e-7  | 1.6033e-5   | 3.3368e-5    |

The Q4_K_M models' KL is equal to the digits shown: `gemm.float_coopmat` does
not reroute K-quant dtypes, so the switch does not reach their GEMMs (that is
`gemm.quant_coopmat`, below). ERNIE-F16 prompt 2 prefill is the one cell that
worsens (2.1x). The row goes when a coopmat variant lands within the fma GEMM's
accuracy class.

Moved here on 2026-12-15 from `perf/devices/rx9060xt-radv.md` (its 2026-12-12
A/B of `gemm.float_coopmat`, whose speed table stays there; the accuracy table
above is the page's table too). The page's lead-in to that table, and the
paragraph after it:

> Accuracy, GPU against the plain f32 reference, max KL over positions, config
> `gpu` (the tolerance harness; `gpu-float-static` reads the same, `gpu-ub32`
> differs only at prompt 2), ON then OFF per phase:

Five of six ERNIE-F16 cells and all six LFM3-F16 cells improve, by 14x to 432x
on LFM3-F16; ERNIE-F16 prompt 2 prefill worsens 2.1x. The Q4_K_M LFM3 and ERNIE
models' KL is equal to the digits shown (`gemm.float_coopmat` does not reroute
K-quant dtypes). Disposition (2026-12-25): `radv-rdna3-float-coopmat-off` stays
permanent (see the `Act::F16` diagnosis and `FmaWide` A/B below).

**Row (2026-12-13): `amd-proprietary-rdna4-float-coopmat-off` sets it to `false`
on RDNA4 under the AMD Windows driver** (`vendor = amd`, `arch = AmdRdna4`,
`driver = AMD_PROPRIETARY`), the same accuracy-first choice on the same card.
The accumulate bias is there too: on the RX 9060 XT (AMD Software 26.11.2,
`3760c705`, ABBA, `Vulkan0`) LFM3-1.7B-F16 first-position max KL reads
2.1543e-5, 2.9733e-4 and 4.1926e-5 with coopmat (prompts 0 to 2) and 3.8276e-7,
6.8992e-7 and 1.1104e-7 without. It costs prefill, F16 models only:
LFM3-1.7B-F16 pp512 2003.82 to 1498.58 t/s (-25.2%), pp2048 2293.57 to 1492.45
(-34.9%), pp512@d16384 1822.97 to 1418.96 (-22.2%), pp512@d32768 1729.27 to
1342.61 (-22.4%); ERNIE-4.5-0.3B-PT-F16 pp512 15955.56 to 8300.37 (-48.0%),
pp2048 15479.57 to 8363.34 (-46.0%), pp512@d16384 5219.39 to 3989.36 (-23.6%),
pp512@d32768 3175.06 to 2682.81 (-15.5%). Every run and the full KL table are in
[`perf/devices/rx9060xt-amdwin.md`](perf/devices/rx9060xt-amdwin.md). Getting
the speed back without the bias is
[`rdna4-coopmat-accumulate`](backlog/rdna4-coopmat-accumulate.md)'s target.

**Row (2026-12-17): `radv-rdna3-float-coopmat-off` sets it to `false` on RDNA3
under RADV** (`vendor = amd`, `arch = AmdRdna3`, `driver = MESA_RADV`), the same
accuracy-first choice on RDNA3. On the RX 7900 XTX (Mesa RADV 26.3.1,
`3afff3b0`, `Vulkan0`), a 3-arm `measure_gpu_tolerance` check on `lfm3-f16`
prompt 0 (`gpu`, `INFR_TOL_REFCACHE=on`) showed that
`gemm.coopmat_fresh_acc=true` worsens first-position max KL by +28% (`1.2284e-4`
to `1.5718e-4`) and prefill max KL by 2.2x (`1.1512e-5` to `2.5408e-5`),
confirming RDNA3's excess is not the RDNA4 accumulate-bias bug
(`docs/testing/gpu-tolerance.md`, "The RDNA3 cooperative-matrix accumulate"),
whereas `gemm.float_coopmat=false` drops first-position max KL 321x
(`3.8309e-7`, `cos_min=1.000000`), prefill max KL 33x (`3.4986e-7`), and decode
max KL 9.5x (`3.0951e-7`), and passes the full `gpu_seam_tolerance_lfm3` gate
(all 9 `lfm3-f16` shadow cells PASS, `lfm3-f16` greedy `116/116`, `lfm3-q4`
passes with zero stale defects). Prefill cost on `LFM3-1.7B-F16` (ABBA, `-r 3`,
under `gatr perf`): `pp512@d0` `5322.12` to `4205.86` t/s (`0.790x`, `-21.0%`),
`pp512@d16384` `4775.13` to `3807.41` t/s (`0.797x`, `-20.3%`); K-quant models
are unaffected. The per-run table is in `perf/devices/rx7900xtx-radv.md` at
`f65ba697`. Set `gemm.float_coopmat=true` to restore the coopmat GEMMs on RDNA3
RADV.

**Resolved (2026-12-25): `radv-rdna3-float-coopmat-off` stays permanently.** On
the RX 7900 XTX (RADV Mesa 26.3.3, release build, `Vulkan0`), a Python
simulation confirmed the `1.2284e-4` KL divergence under
`gemm.float_coopmat = true` on `LFM3-1.7B-F16` is intrinsic to `Act::F16`
activation narrowing amplified across LFM3's 13 ShortConv + sandwich-norm +
SwiGLU layers: splitting the activations into two terms (`a_hi + a_lo`) drops
the simulated KL from `1.38e-4` to `2.74e-8` (5,047x). A live `Vulkan0`
`pp512@d0` A/B (`gemm.float_coopmat = false` `FmaWide` against `true` 64x64 F16
coopmat) has `FmaWide` **beating** F16 coopmat by **+21.0%** on `LFM3-1.7B-F16`
(`6,111.1` against `5,049.2 t/s`) with 321x lower KL, while
`ERNIE-4.5-0.3B-PT F16` effectively ties (`24,435` against `24,994 t/s`,
`-2.2%`) without the F16 narrowing penalty. The row therefore stays the default
on discrete RDNA3 under RADV, and an Ozaki / 2-term `a_hi + a_lo` F16 coopmat
split is declined as unnecessary on RDNA3.

`gemm.quant_coopmat` (default `true` everywhere, no row) is the same switch for
quantized-weight prefill Linears: the K-quants (Q4_K, Q5_K, Q6_K and the rest),
Q8_0 and every other native block format; BF16 follows `gemm.float_coopmat`.
Off, those Linears see the device as one without f16 coopmat, so they leave the
cooperative-matrix GEMMs (`native_gemm_warp*`, and the int8 and fp8 coopmat
tiers beside them, `gemm_i8cm_kq` among them: it is on by default on AMD Windows
outside RDNA4, where this switch turns it off) for the non-coopmat tier: the
dp4a int8 mmq GEMM where the device has the packed int8 dot (Q4_K, Q5_K, Q6_K,
Q8_0 and the other `MOE_MMQ_DTYPES`), the fp32 K-quant tile first where
`gemm.kq_fma` is on and covers the shape, and the scalar GEMV for a format with
neither build (the TQ, 1-bit and the larger grid i-quant formats outside that
list, or any format on a device without the packed int8 dot). Attention,
float-weight Linears, EXL3 weights (they dequantize to F16 and run through
`float_linear`, which `exl3.prefill_coopmat` governs, so they do not follow this
switch), decode and `gemm.cm8` (the Intel Arc tile, which is not the 16x16x16
tile) are unaffected. It exists to measure the RDNA4 coopmat accumulate bias on
K-quant GEMMs
([`rdna4-coopmat-accumulate`](backlog/rdna4-coopmat-accumulate.md); masking
coopmat for the whole model took LFM3-Q4 prompt 1's first-position KL from
3.27e-4 to 2.39e-6, but that also changes attention) with attention untouched.

It was measured on 2026-12-13 on the RX 9060 XT (RADV, Mesa 26.3.1), on
LFM3-1.7B Q4_K_M and Qwen3-1.7B Q6_K, as three arms: ON (the default, the
coopmat K-quant GEMMs), OFF (`gemm.quant_coopmat=false`: the int8 dp4a mmq
GEMMs) and KQ (`gemm.quant_coopmat=false,gemm.kq_fma=true`: the fp32 K-quant
tile). Speed is `infr bench` on a release build, ABBA (`ON OFF KQ KQ OFF ON`)
inside one `gatr perf` call, `-r 3` at depth 0 and `-r 2` at depth, the warm-up
rep kept, 1-minute load 0.05 to 0.94. The KQ arm's speed and accuracy figures,
here and in the full account below, were taken with the tile's single running
sum over `k`, not its current sums of 32-element runs. Prefill t/s, the mean of
the two runs of each arm, ratio to ON:

| Model, cell             | ON t/s  | OFF t/s | OFF / ON | KQ t/s  | KQ / ON |
| ----------------------- | ------- | ------- | -------- | ------- | ------- |
| LFM3 pp512              | 8545.05 | 4770.00 | 0.56     | 2844.43 | 0.33    |
| LFM3 pp2048             | 8891.40 | 5719.48 | 0.64     | 3009.14 | 0.34    |
| LFM3 pp512@d16384       | 7267.48 | 4814.69 | 0.66     | 2707.43 | 0.37    |
| LFM3 pp512@d32768       | 6288.69 | 4356.93 | 0.69     | 2557.11 | 0.41    |
| Qwen3-Q6_K pp512        | 5953.24 | 4038.49 | 0.68     | 2504.32 | 0.42    |
| Qwen3-Q6_K pp2048       | 6529.29 | 5440.60 | 0.83     | 2973.76 | 0.46    |
| Qwen3-Q6_K pp512@d16384 | 4135.24 | 3494.76 | 0.85     | 2263.44 | 0.55    |
| Qwen3-Q6_K pp512@d32768 | 2951.81 | 2598.64 | 0.88     | 1849.28 | 0.63    |

LFM3 pp512's two OFF runs were 4205.28 and 5334.72 t/s, 27% apart, and that
spread sits behind its 0.56. Accuracy, GPU against the f32 reference, config
`gpu`: at the longer prompts (1 and 2) KQ is 68x to 1095x closer than ON in the
first-position cells (lfm3-q4 p1 first kl_max 3.2739e-4 ON against 2.9897e-7 KQ)
and 2.9x to 36x closer in the prefill cells (lfm3-q4 p1 1.9411e-5 against
5.3810e-7), while OFF is farther than ON (lfm3-q4 p1 first 1.1088e-2, its int8
activations). At prompt 0 (12 tokens) the run behind these tables, taken before
the fix below, ran int8 in both OFF and KQ: the big weights on the int8
multi-row GEMV (`mmvr_streamed`) and the small ones on
`native_gemm_mmq_*_streamed`, because the int8 multi-row GEMV makes the prefill
an int8 phase and `gemm.kq_fma` is only chosen into an f32 one (not because the
`kq_fma` plan misses m = 12, which it covers), so their columns are equal and
both are farther than ON (lfm3-q4 p0 first 2.6836e-2 against 6.4004e-3).
`gemm.kq_fma` now demotes that int8 arm for the whole prefill, so the KQ arm's
p0 cells run f32 (lfm3-q4 p0 first 2.6836e-2 to 6.9259e-8, measured on the
change with `gemm.quant_coopmat=false,gemm.kq_fma=true` and no `mmv_mrow`
override; the 12-token kernel list is the `native_gemm_kq_fma_*` tiles with no
`mmvr_streamed` and no `mmq`). Decision (owner, 2026-12-13): keep coopmat as the
RDNA4 K-quant default and contain the bias in the kernel instead, by
`gemm.coopmat_fresh_acc` (row `radv-rdna4-coopmat-fresh-acc`, RDNA4 under RADV
only, below); no K-quant default moves to OFF or KQ. The default is `true` and
no row sets `gemm.quant_coopmat`. The tables and kernels are below, in "The
K-quant three-arm measurement in full"; the per-run figures are there too.
`INFR_TUNE=gemm.quant_coopmat=false` switches it for a run.

**The K-quant three-arm measurement in full (2026-12-13).** Recorded when
RDNA4's accumulate bias was measured on the K-quant GEMMs (the speed table is
the one above). RX 9060 XT, RADV, Mesa 26.3.1. Arms: ON (the default: coopmat
K-quant GEMMs), OFF (`gemm.quant_coopmat=false`: the int8 dp4a mmq GEMMs) and KQ
(`gemm.quant_coopmat=false,gemm.kq_fma=true`: the fp32 K-quant tile). Accuracy
is from `measure_gpu_tolerance` (`INFR_DEV=Vulkan0`, `INFR_TOL_REFCACHE=on`,
`INFR_TOL_MODELS=lfm3-q4,qwen3-1.7b-q6k`, one run per arm) at tree `7a6f2047`
plus a local diff (`29ebf381d23b`), release build; speed is a release build of
`5fec828b` (`cargo build --release -p infr-cli`), `infr bench`, ABBA
`ON OFF KQ KQ OFF ON`, the script launched inside one
`gatr perf --what "quant_coopmat 3-arm speed A/B"` call (the kernel lists ran
inside it too), `-r 3` at depth 0 and `-r 2` at depth, the warm-up kept, load
0.05 to 0.94; each run waited up to 10 minutes for the 1-minute load to fall
below 1.0. The dispatched kernels come from `infr bench <model> -p P -n 0 -r 1`
at P = 512 and 12 in each arm (`INFR_PROF_OPS=1`, `INFR_PROF_OP_SHAPES=1`).

Prefill t/s of each arm's two runs, in run order, each the `-r` mean:

| Model, cell             | ON t/s           | OFF t/s          | KQ t/s           |
| ----------------------- | ---------------- | ---------------- | ---------------- |
| LFM3 pp512              | 8524.62, 8565.47 | 4205.28, 5334.72 | 2705.92, 2982.93 |
| LFM3 pp2048             | 8753.96, 9028.85 | 5736.40, 5702.55 | 3012.18, 3006.11 |
| LFM3 pp512@d16384       | 7292.12, 7242.83 | 4822.50, 4806.89 | 2707.06, 2707.80 |
| LFM3 pp512@d32768       | 6305.64, 6271.75 | 4356.39, 4357.46 | 2553.92, 2560.30 |
| Qwen3-Q6_K pp512        | 5988.13, 5918.35 | 3658.76, 4418.23 | 2411.98, 2596.67 |
| Qwen3-Q6_K pp2048       | 6429.03, 6629.55 | 5444.86, 5436.34 | 2975.41, 2972.12 |
| Qwen3-Q6_K pp512@d16384 | 4137.45, 4133.03 | 3493.42, 3496.10 | 2264.23, 2262.66 |
| Qwen3-Q6_K pp512@d32768 | 2953.00, 2950.62 | 2597.44, 2599.85 | 1849.99, 1848.56 |

GPU vs the f32 reference, config `gpu`, kl_max (the `first` phase is the first
position; the other columns are the prefill phase). Prompts p0 to p2 are the
tolerance prompts: p0 is 12 tokens, which takes the int8 mmq GEMMs in both OFF
and KQ (below), so those two columns are equal at p0.

| Model, phase           | ON           | OFF (int8 dp4a) | KQ           |
| ---------------------- | ------------ | --------------- | ------------ |
| lfm3-q4 first          | p0 6.4004e-3 | p0 2.6836e-2    | p0 2.6836e-2 |
|                        | p1 3.2739e-4 | p1 1.1088e-2    | p1 2.9897e-7 |
|                        | p2 9.6261e-6 | p2 1.9878e-2    | p2 5.1910e-8 |
| lfm3-q4 prefill        | p0 1.3751e-3 | p0 3.6567e-3    | p0 3.6567e-3 |
|                        | p1 1.9411e-5 | p1 3.7514e-3    | p1 5.3810e-7 |
|                        | p2 7.9258e-6 | p2 8.3213e-3    | p2 1.5865e-6 |
| qwen3-1.7b-q6k first   | p0 1.2257e-3 | p0 1.2685e-3    | p0 1.2685e-3 |
|                        | p1 6.0594e-6 | p1 2.0433e-3    | p1 8.9421e-8 |
|                        | p2 4.9944e-6 | p2 1.7926e-3    | p2 2.3589e-8 |
| qwen3-1.7b-q6k prefill | p0 1.1149e-3 | p0 2.1710e-3    | p0 2.1710e-3 |
|                        | p1 8.7538e-6 | p1 4.7703e-3    | p1 3.0323e-6 |
|                        | p2 4.8347e-5 | p2 1.6969e-2    | p2 1.1561e-5 |

On `gpu-float` (float activations, so the int8 arms are not int8) OFF and KQ
span 2.3169e-8 to 2.3896e-6 over the first-position cells, 2.0858e-7 to
1.1561e-5 over the prefill cells and 2.8931e-7 to 4.2626e-6 over the decode
cells (2.3169e-8 to 1.1561e-5 overall; the top is qwen3-1.7b-q6k p2 prefill, KQ
1.1561e-5, OFF 8.4183e-6, ON 4.8347e-5), while ON keeps the bias at the first
position: lfm3-q4 first p0 5.6931e-5 and p1 3.2739e-4 against OFF 5.1837e-8 and
2.3896e-6 and KQ 6.9259e-8 and 2.9897e-7; qwen3-1.7b-q6k first p0 6.6497e-6
against 2.5450e-7 and 2.3594e-7. `gpu-float-nocoopmat` is the arms' common
floor.

Kernels: ON runs `native_gemm_warp_q4k_n128_ag`, `native_gemm_warp_q6k_n128_ag`
and the `_sk_ag` tiles; OFF runs `native_gemm_dp4a_q4k` and
`native_gemm_dp4a_q6k` at 512 tokens; KQ runs `native_gemm_kq_fma_q4k_t128`,
`_q6k_t128` and the `t64` tiles. At 12 tokens both OFF and KQ run int8
throughout: `mmvr_streamed` (the int8 multi-row GEMV) on the big weights and
`native_gemm_mmq_q4k_streamed` and `native_gemm_mmq_q6k_streamed` on the small
ones. The `mmvr_streamed` rows are absent from that kernel list because its grep
(`gemm|mmq|kq|gemv|linear|native`, case-insensitive) does not match that label.
ON runs `native_gemm_warp_q4k_sk_ag` and `q6k_sk_ag`.

Reading: at p1 and p2 of config `gpu`, KQ is 68x to 1095x closer to the
reference than ON in the first-position cells (lfm3-q4 p1 3.2739e-4 over
2.9897e-7 is 1095x; qwen3-1.7b-q6k p1 6.0594e-6 over 8.9421e-8 is 68x) and 2.9x
to 36x closer in the prefill cells (lfm3-q4 p1 1.9411e-5 over 5.3810e-7 is 36x;
qwen3-1.7b-q6k p1 8.7538e-6 over 3.0323e-6 is 2.9x), ratios of the kl_max values
above, but it runs at 0.33 to 0.63x of ON, and OFF alone is both slower and far
worse than ON at p1 and p2 (its int8 activations). **Decision (owner,
2026-12-13): keep coopmat as the RDNA4 K-quant default and fix the bias in the
kernel**, which is `gemm.coopmat_fresh_acc`; no K-quant default moves to OFF or
KQ. The `kq_fma` plan does cover m = 12; the earlier note that it did not was
wrong. The p0 cells of KQ ran int8 because the 12-token rows take the int8
multi-row GEMV (`MrowArm::Int8`, rows 3 to 16 on a weight past
`mmv_mrow.min_elems`) and the fp32 tile is never chosen beside an int8 Linear
(the mixed-phase rule, `prefill_is_f32_only`). Fix: with `gemm.kq_fma` on,
`kq_f32_prefill` demotes the int8 multi-row arm for the whole graph when every
Linear would then be f32, and keeps today's routes for a graph with any Linear
still on an int8 arm after that, and for MTP verify graphs. Measured on 23739571
plus this change (`measure_gpu_tolerance`,
`INFR_TUNE=gemm.quant_coopmat=false,gemm.kq_fma=true` with no `mmv_mrow`
override, `INFR_TOL_REFCACHE=on`, Vulkan0 RX 9060 XT RADV; the run predates the
verify-graph guard, which touches only verify and decode), config `gpu`,
`kl_max` before (the old KQ arm) to after: lfm3-q4 p0 first 2.6836e-2 to
6.9259e-8 and prefill 3.6567e-3 to 4.5670e-7; qwen3-1.7b-q6k p0 first 1.2685e-3
to 2.3594e-7 and prefill 2.1710e-3 to 2.7096e-7; p1 and p2 unchanged from the
old KQ arm, and every gpu-ref line is identical to the `mmv_mrow.enabled=false`
run. The 12-token kernel list shows only `native_gemm_kq_fma_q4k` and `q6k`
tiles and `splitk_reduce`, with no `mmvr_streamed` and no `mmq`. Cost, from the
profiler at 12 tokens (one rep, `INFR_PROF_OPS`, not a measurement): device time
60.3 ms for LFM3 and 67.8 ms for Qwen3 with the change. The same figure without
it is not on record
([`kq-fma-short-prefill-cost`](backlog/kq-fma-short-prefill-cost.md)).

`gemm.coopmat_fresh_acc` (default `false`; the row
`radv-rdna4-coopmat-fresh-acc` sets it `true` on RDNA4 under RADV) selects the
fresh-accumulator twins (suffix `_fa`) of the cooperative-matrix f16 prefill
GEMMs that float, K-quant, `Q2_0` and `PQ2_0` weights take: `native_gemm_f16`
and `native_gemm_warp_f16`, the `native_gemm_warp` F16 split-K and BF16 tiles,
and the Q2_K, Q3_K, Q4_K, Q5_K and Q6_K tiles of every variant (plain, narrow,
A_GLOBAL, split-K, direct and the bm32 and bm16 row tiles), and the `Q2_0` and
`PQ2_0` warp tiles of `gemm.q2_warp`. Tiles of the other formats (Q4_0, Q5_0,
Q5_1, Q8_0 and the i-quants), the 64x64 `native_gemm_q2_0` / `native_gemm_pq2_0`
tile, the opt-in `_cm8` and `_bf16cm` tiles and the int8 and fp8 coopmat tiers
have no twin and keep their accumulate with the switch on. In a twin each BK
k-tile multiply-accumulates into zero-initialised tile accumulators, and after
the tile's k loop they are added into the running accumulators with an
elementwise f32 add (round to nearest even); split-K applies it within each
split. Everything else about the kernel is the same, and a default build is
byte-identical to what it was before the variant existed.

Why: RDNA4's WMMA accumulate floors every term toward minus infinity relative to
the accumulator's exponent
([`rdna4-coopmat-accumulate`](backlog/rdna4-coopmat-accumulate.md)), and the
bias grows with the length of the accumulation run, which in the plain tile is
the whole K. A twin cuts the run to the tile's BK. The run-length model (a
model, not a measurement) and the harness error measured on the RX 9060 XT are
below, in "The coopmat accumulate bias and the fresh accumulators, measured".
The tiles' BK is 32 (`native_gemm_f16`), 16 (`native_gemm_warp_f16`), 64 for the
narrow `native_gemm_warp` tiles (split-K included; 32 under `BK32`) and 32 for
the wide ones (64 under `BK64W`). The cost is a second accumulator set live per
tile (the tile's accumulator fragments twice) and one f32 add per fragment per
tile. No build uses the bm128 row tile; its accumulator set would be expected
not to fit alongside the second one. On the RX 9060 XT (RADV, release build,
`RADV_DEBUG=shaderstats,nocache`, pipeline and shader caches off) every twin
built at the time (the `Q2_0` and `PQ2_0` ones are newer and were not in that
run) compiles without spills: the ignored test `every_fresh_acc_twin_builds`
created all 51 `_fa` pipelines and its 52 stat blocks (every twin plus one
12-VGPR helper) show no spilled VGPRs or SGPRs and no scratch. VGPR counts
(count x VGPRs): 1 x 12, 4 x 72, 10 x 96, 10 x 120, 14 x 144, 2 x 168, 10 x 192,
1 x 240; the one 240-VGPR shader costs occupancy, does not spill, and is
unattributed to a twin because the stats do not name shaders. Real prefills
(pp512 and pp2048 on LFM3-F16, ERNIE-0.3B-F16, LFM3-Q4_K_M and Qwen3-1.7B-Q6_K,
26 to 50 blocks per run) and the `gemm_warp.direct_a` runs also show no spills,
with a highest VGPR count of 192. At p2048 with the parameter off and on the
LFM3-Q4_K_M histograms are identical, and in LFM3-F16 one shader goes from 120
to 168 VGPRs. The per-kernel harness takes the matching order for each twin
(`kernel_precision`,
`infr_core::emulate::order::Order::CoopmatRdna4 { fresh_bk }`), and
`INFR_TUNE=gemm.coopmat_fresh_acc=true` switches it for a run.

**The coopmat accumulate bias and the fresh accumulators, measured.** Recorded
2026-12-12, when LFM3's first-position excess on RDNA4 was localised to the
coopmat GEMMs, and 2026-12-13, when the fresh-accumulator twins were measured:

**Per-kernel S5 cases.**
`INFR_DEV=Vulkan0 cargo nextest run -p infr-vulkan --release --locked --run-ignored all --test-threads 1 --no-capture --no-fail-fast -E 'test(matches_its_emulation)'`
gave `Summary [  22.572s] 30 tests run: 29 passed, 1 failed, 968 skipped`. The
one failure is `float_gemm_coopmat_matches_its_emulation`. RMS / floor / mean,
in u·Σ|t|:

| Kernel                     | Case            | RMS    | Floor  | Mean                    |
| -------------------------- | --------------- | ------ | ------ | ----------------------- |
| native_gemm_f16            | F16 m=4 k=512   | 5.8067 | 2.6812 | −3.6705                 |
| native_gemm_f16            | F16 m=64 k=512  | 3.1004 | 1.4184 | −2.5394                 |
| native_gemm_f16            | F16 m=130 k=512 | 3.0695 | 1.4259 | −2.5377                 |
| native_gemm_warp_f16_sk    | F16 m=64 k=4096 | 2.5968 | 1.4351 | −2.5110 (passes, 1.81x) |
| native_gemm_warp_bf16_n128 | m=64 k=512      | 2.9222 | 1.3857 | −2.3427                 |
| native_gemm_warp_bf16_n128 | m=130 k=512     | 2.8263 | 1.3726 | −2.3120                 |
| native_gemm_warp_bf16_n128 | m=64 k=4096     | 8.0985 | 1.4116 | −6.6295                 |

The fma GEMMs (`float_gemm_fma_matches_its_emulation`) sit at 0.98 to 1.005x
their floor.

**Reading.** RDNA4's coopmat accumulate error is one-signed: the mean is −0.63
(`native_gemm_f16` m=4) to −0.97 (`native_gemm_warp_f16_sk`) of the RMS. The RX
7900 XTX's RDNA3 unit is zero-mean (means −0.186 to +0.210 in
`docs/testing/gpu-tolerance.md`, "The RDNA3 cooperative-matrix accumulate").
RDNA4's accumulate is now fitted and modelled as `CoopmatUnit::Rdna4` in the
per-kernel harness
([`rdna4-coopmat-accumulate`](backlog/rdna4-coopmat-accumulate.md), the
one-signed bias is its plain floor on every addend); the whole-model emulation
(infr-cpu) still models no coopmat unit. The earlier inference, that a bias adds
up across layers where zero-mean noise averages out, no longer explains the XTX
result: the XTX fails `lfm3-f16`'s first position too
(`docs/testing/gpu-tolerance.md`, "linux-xtx"), and its unit is zero-mean.

The run length below is a **model, not a measurement**: the fitted rule
(`CoopmatUnit::Rdna4`) over f16-rounded `N(0,1)` activations times `0.02 N(0,1)`
weights, K = 4096, N = 4096 outputs, numpy `default_rng(7)` (the K = 4096 set is
drawn after a K = 2048 one from the same generator), each run of the length
below starting from a zero accumulator and the runs' results summed in f32; the
fma row is a sequential f32 round-to-nearest loop on the same data. Mean and RMS
of the error in u·Σ|t|:

| Run length     | Mean  | RMS  |
| -------------- | ----- | ---- |
| one run over K | −1.51 | 1.91 |
| 512            | −0.36 | 0.39 |
| 128            | −0.14 | 0.16 |
| 64             | −0.10 | 0.12 |
| fma GEMM       | ≈ 0   | 0.46 |

**Measured (2026-12-13)** on the RX 9060 XT with
`INFR_TUNE=gemm.coopmat_fresh_acc=true,gemm.float_coopmat=true`, the per-kernel
harness: `float_gemm_coopmat_matches_its_emulation` ran 13 cases at a worst RMS
over its floor of 1.000, and every fresh-accumulator class of
`measure_reduction_orders` matches its model bit for bit. RMS / mean in u·Σ|t|,
fresh against the plain coopmat tile (the "Per-kernel S5 cases" table above, run
at `9d93d266`):

| Kernel, case                            | Fresh (`_fa`)    | Plain            |
| --------------------------------------- | ---------------- | ---------------- |
| native_gemm_f16, F16 m=4 k=512          | 0.9499 / −0.8055 | 5.8067 / −3.6705 |
| native_gemm_f16, F16 m=64 k=512         | 0.8604 / −0.7882 | 3.1004 / −2.5394 |
| native_gemm_f16, F16 m=130 k=512        | 0.8650 / −0.7922 | 3.0695 / −2.5377 |
| native_gemm_warp_f16_sk, m=64 k=4096    | 1.0128 / −1.0011 | 2.5968 / −2.5110 |
| native_gemm_warp_bf16_n128, m=64 k=512  | 0.9479 / −0.8655 | 2.9222 / −2.3427 |
| native_gemm_warp_bf16_n128, m=130 k=512 | 0.9665 / −0.8866 | 2.8263 / −2.3120 |
| native_gemm_warp_bf16_n128, m=64 k=4096 | 0.8992 / −0.8708 | 8.0985 / −6.6295 |

Register budget, on the RX 9060 XT (Vulkan0, RADV, Mesa 26.3.1, release build of
the tree that added the twins, `INFR_NO_PIPELINE_CACHE=1`,
`MESA_SHADER_CACHE_DISABLE=true`, `RADV_DEBUG=shaderstats,nocache`; blocks are
counted by the `*** SHADER STATS ***` header):

- **Every twin**: the ignored test
  `adapter::tests::gemm_dispatch::every_fresh_acc_twin_builds` creates the
  pipeline of every `_fa` build (the generated `FRESH_ACC_STEMS`, so the plain
  and wide BN=256 tiles, the bm16 and bm32 row tiles, the bk32 tiles and the
  BF16 twins too): `51 pipelines created`, `1 test run: 1 passed`. 52 stat
  blocks, every twin plus one 12-VGPR helper; 49 distinct driver pipeline
  hashes, against 48 distinct SPIR-V binaries plus the helper. No spilled VGPRs,
  no spilled SGPRs, no scratch. VGPR histogram, count x VGPRs: 1 x 12, 4 x 72,
  10 x 96, 10 x 120, 14 x 144, 2 x 168, 10 x 192, 1 x 240. One shader reaches
  240 VGPRs, which costs occupancy but does not spill; the stats do not name
  shaders, so the 240 is unattributed to a twin. An earlier run without
  `nocache` printed 41 blocks, because RADV's in-memory cache skipped repeats.
  So every built `_fa` twin compiles without spills on RDNA4 RADV.
- **Real prefills** (`RADV_DEBUG=shaderstats` without `nocache`,
  `INFR_TUNE=gemm.coopmat_fresh_acc=true,gemm.float_coopmat=true`,
  `infr bench <model> -p P -n 0 -r 1` at P = 512 and 2048 on LFM3-F16,
  ERNIE-0.3B-F16, LFM3-Q4_K_M and Qwen3-1.7B-Q6_K, eight runs): 26 to 50 stat
  blocks per run, no spills, no scratch, and a highest VGPR count of 192 in all
  eight. The `_fa` kernels that ran were `native_gemm_f16_fa`,
  `native_gemm_warp_f16_fa`, `native_gemm_warp_f16_sk_fa`,
  `native_gemm_warp_{q4k,q6k}_n128_ag_fa` and `_sk_ag_fa`.
- **`gemm_warp.direct_a=true`** (fresh on, p512, LFM3-Q4_K_M and
  Qwen3-1.7B-Q6_K): 48 and 29 blocks, no spills, no scratch. The `_fa` kernels
  it added were `native_gemm_warp_{q4k,q6k}_n128_direct_fa` and
  `native_gemm_warp_{q4k,q6k}_sk_fa`.
- **Fresh off against on**, p2048, `gemm.float_coopmat=true`: LFM3-Q4_K_M has 51
  blocks in both and identical histograms (13 x 12, 16 x 24, 4 x 48, 3 x 60, 1 x
  72, 2 x 84, 4 x 96, 5 x 120, 1 x 144, 2 x 192); LFM3-F16 has 40 blocks in both
  and one shader moves from 120 to 168 VGPRs (off 2 x 120 and 1 x 168, on 1 x
  120 and 2 x 168). The two 192-VGPR shaders are present with fresh off too. No
  spills anywhere.
- An earlier `RADV_DEBUG=shaders` check over the 20 shaders the flip test builds
  (one m=64, 256x256 Linear) found no `scratch_store` or `scratch_load` and a
  highest VGPR index of v135.

**Row (2026-12-13): `radv-rdna4-coopmat-fresh-acc` sets it to `true` on RDNA4
under RADV** (`vendor = amd`, `arch = AmdRdna4`, `driver = MESA_RADV`), the
owner's decision to keep coopmat as the K-quant route and contain its bias in
the kernel. `gemm.float_coopmat` stays `false` there
(`radv-rdna4-float-coopmat-off`), so the row reaches the K-quant GEMMs (the
`_fa` stems of `native_gemm_warp_q*k*`); F16 and BF16 take the fma GEMM, which
has no twin. The AMD Windows driver on RDNA4 is unmeasured and keeps `false`. On
the RX 9060 XT (`fa312854`, ABBA) K-quant prefill is faster at depth:
LFM3-Q4_K_M and Qwen3-1.7B-Q6_K pp512 at depth 16384 and 32768 read +2.1% to
+3.2% (runs within 1%), the pp2048 gains carry a warm-up caveat and the pp512
cells are unresolved; the row costs no speed in any cell. Accuracy: the
`qwen3-1.7b` `gpu-float` and `gpu-float-static` prompt 2 first mean KL against
f32 goes from 7.212370e-6 over its 7.0e-6 row to 3.583064e-6, and the three
`lfm3-q4` prompt 0 first `kl_mean` shadow cells (2.8232e-5 over the 2.0000e-5
bound) go to 3.1913e-6, so their `KNOWN_DEFECTS` entries are now `-nofa` entries
that apply only with `gemm.coopmat_fresh_acc=false` (and `gemm.quant_coopmat`
on); a run on the row's tree passed both tests (`gpu_seam_tolerance_lfm3` and
`gpu_seam_tolerance_qwen3_1_7b`) with no `UNEXPECTED` and no `STALE`. One-row
K-quant decode takes the GEMV and is unaffected, small-`m` K-quant Linears take
the multi-row GEMV bands first (`mrow_arm`, ahead of `gemm_ok` in the adapter)
and only shapes that reach the coopmat GEMM take the `_fa` twins; decode
throughput was not measured. The fresh accumulators do not explain the F16
first-position excess of LFM3-F16 under float coopmat, now resolved as intrinsic
to `Act::F16` activation narrowing (`gemm.float_coopmat` above). Measurements:
`docs/perf/devices/rx9060xt-radv.md` (the speed A/B) and
`docs/testing/gpu-tolerance.md`, "The RDNA4 cooperative-matrix accumulate" (the
accuracy runs).

Moved here on 2026-12-15 from `perf/devices/rx9060xt-radv.md` (the 2026-12-13
A/B of `gemm.coopmat_fresh_acc`):

**Decode.** One-row K-quant decode takes the GEMV and is unaffected. Small-`m`
K-quant Linears take the multi-row GEMV bands first (`mrow_arm`, ahead of
`gemm_ok` in the adapter); only shapes that reach the coopmat GEMM take the
`_fa` twins. Only that routing order was read, not the tile choice per `m`, and
decode throughput was not measured.

`gemm.cm8` (default `false`) selects the 8x8x16 f16 cooperative-matrix tile, and
with it the `native_gemm_warp` `_cm8` prefill GEMM, on a device whose only
trusted f16 tile it is and that can pin a subgroup of 16 (Intel Arc / ANV XMX).
The device probe reads it when it picks the f16 tile, after the tuning set is
resolved; where the device has the 16x16x16 tile, or no usable 8x8x16 one, it
changes nothing, and both its line in `infr tune show` and the startup log say
why. Every other cooperative-matrix kernel is built only at 16x16x16 and stays
on its non-coopmat fallback on an 8x8x16 device. Cooperative matrix on Intel
pre-Xe2 is a documented regression in llama.cpp, so it stays off everywhere.

Recorded 2026-08-11, when the cooperative-matrix driver rules landed
(`95fa3cea`):

The capability-first design has exactly one vendor-keyed exception, landed as
`caps::coopmat_trust` + `caps::device_architecture`
(`crates/infr-vulkan/src/caps/coopmat.rs`), applied by device init
(`crates/infr-vulkan/src/init/capabilities.rs` and `init/coopmat.rs`) as a
FILTER over the enumerated coopmat shape list. Both rules are transcriptions of
llama.cpp's `ggml_vk_khr_cooperative_matrix_support` / `get_device_architecture`
(read at pin 030ebb5): AMD proprietary + AMDVLK are believed only on RDNA3+, and
Intel pre-Xe2 loses the 16x16x16 tier while keeping the 8x8x16 tile that already
sits behind `gemm.cm8=true`.

**Considered and declined:** generalizing the known-answer validation (option 3
of the former B-HWDET-DRIVERID backlog entry, `docs/backlog.md` at `27c911a0`)
to the f16/bf16/f8 coopmat tiers. The int8 one was built because that kernel
reads accumulator elements at an implementation-defined mapping; every other
coopmat kernel here moves data in and out of fragments only through
`coopMatLoad`/`coopMatStore` with an explicit layout enum, so there is no
per-element assumption to falsify — a known-answer GEMM there would test the
driver's arithmetic, not infr's assumption, and would cost init latency on every
run.

`deltanet.prefill_mode` picks the DeltaNet kernels a batched (two or more rows)
forward takes: `seq` (the default) the token-serial scan with the state in
registers (`deltanet_seq`), `chunked_split` the chunked delta rule with its prep
pass split out, `chunked` the monolithic chunked kernel, and `serial` the
one-token recurrence per row that decode runs. Each falls down that list when
its kernel cannot serve the shape: `deltanet_seq` needs `head_k` 128 and
`head_v` a multiple of `deltanet_seq.ncol`, and the split prep pass needs f16
cooperative matrices. It replaces `kernels.vulkan.dn_chunk_scan`, `dn_chunk` and
`dn_split` (`INFR_DN_CHUNK_SCAN`, `INFR_NO_DN_CHUNK`, `INFR_NO_DN_SPLIT`):
`serial` is what `INFR_NO_DN_CHUNK` did, `chunked` what `INFR_NO_DN_SPLIT` did,
and `chunked_split` what `INFR_DN_CHUNK_SCAN` did.

`attn_decode.enabled` (default `true`) lets the decode split-K pass 1 take the
decode-only `attn_decode` builds where one serves the shape. They do the
arithmetic of the general `attn_partial` builds, which `false` keeps for an A/B,
and both are held to the CPU reference within its bound
(`attn_decode_builds_match_their_emulation`); a driver may round them apart in
the last bits. It replaces `kernels.vulkan.attn_decode` (`INFR_NO_ATTN_DECODE`).

`deltanet_seq.ncol` (2, the state columns one `deltanet_seq` workgroup owns),
`attn_decode.dsw` (32, the lanes that share one key's dot in the decode split-K
pass `attn_decode`) and `attn_decode.wg` (64, that pass's workgroup size) are
`fixed`: `infr tune list` reports them, and only the one value compiled into the
shader has a build.

`mmv_mw.decode_int8@<format>` decides, per weight format, whether a one-row
`Linear` takes the int8 decode GEMV (`native_mmv_mrow_*` at one row, its
activations quantized to int8 per 32-element block) on a device with an int8
dot, and an MTP verify batch the int8 multi-row GEMV, so that the two streams
match; off, both take the dequantizing float GEMVs. The formats are `q4_k`,
`q6_k`, `q2_k`, `q3_k`, `q5_k`, `q8_0`, `q4_0`, `q5_0`, `q4_1`, `q5_1`,
`iq4_nl`, `iq4_xs`, `q2_0`, `pq2_0`, `q1_0`, `pq1_0`, `tq1_0` and `ptq1_0`.
Default: on for all 18 formats, with a table row turning `q4_k` off on AMD RDNA4
under RADV (`radv-rdna4-q4k-decode-float`, where the float GEMV measured faster;
`CHANGELOG.md`). `INFR_TUNE=mmv_mw.decode_int8=false` takes every format off the
int8 decode GEMVs, `=true` puts every one on; `mmv_mw.decode_int8@q4_k=false`
one format. Ordinary prefill does not read it.

`mmv_mw.min_elems` is the fewest weight elements (`in_f * out_f`) that take the
one-row int8 decode GEMV (`0` removes the floor; `max` disables it). Default:
`0` (promoted cross-tier win across integrated Intel Xe1 under Mesa ANV, NVIDIA
MX550, Raphael iGPU under Mesa RADV, and RX 7900 XTX under Mesa RADV).

`gemm.q2_warp@<format>` (`q2_0`, `pq2_0`; default `false`, no row sets it) gives
that format's prefill the `native_gemm_warp` tiles in place of the 64x64
`native_gemm_q2_0` / `native_gemm_pq2_0` tile; unqualified, it sets both. The
tiles are `_n128_ag` (A converted to f16 once, 128 columns a workgroup),
`_sk_ag` where the split-K window takes the shape, `_ag` under
`gemm_warp.wide_tile`, and their `_fa` twins under `gemm.coopmat_fresh_acc`.
They need `kernels.vulkan.gemm_warp` (on by default), a `K` that is a multiple
of 64 and an output width that is a multiple of 128; other shapes keep the 64x64
tile. There is no residual build, so a `Linear+Add` pair these tiles take runs
unfused. Where the int8 coopmat tier is on (`gemm_i8cm_kq.enabled`), it takes
the shapes it has a tile for ahead of them, and by default a prefill chunk of 2
to 16 rows takes the int8 multi-row GEMV (`mmv_mrow.max_m`), so the GEMM starts
at 17 rows. The per-kernel cases are `q2_gemm_coopmat_matches_its_emulation`.
`INFR_TUNE=gemm.q2_warp=true` switches both formats for a run.

Measured on a prototype of these builds on `75d7209b`, not on the code as it
landed: RX 9060 XT, AMD Windows driver 26.11.2, Ternary-Bonsai-8B `Q2_0_g64`,
2026-12-23, `infr bench -n 0 -r 6` with the first rep dropped, under
`gatr perf`. The arms are the 64x64 tile, the warp tile and the warp tile with
fresh accumulators:

| Cell (t/s)   | 64x64 tile | warp  | warp, fresh accumulators |
| ------------ | ---------- | ----- | ------------------------ |
| pp512@d0     | 942        | 2,576 | 2,383                    |
| pp2048@d0    | 912        | 2,328 | 2,164                    |
| pp512@d16384 | 627        | 1,079 | 1,044                    |
| pp512@d32768 | 479        | 702   | 687                      |

The same day and device, `measure_gpu_tolerance` on the 8B with a 1089-token
prompt, 128 prefill and 32 decode rows, each figure the distance from the CPU
reference; top-1 was equal in every arm:

| Figure                  | 64x64 tile | warp    | warp fresh |
| ----------------------- | ---------- | ------- | ---------- |
| prefill KL max          | 3.70e-5    | 3.70e-5 | 1.08e-5    |
| prefill KL mean         | 9.28e-7    | 8.05e-7 | 4.58e-7    |
| decode KL max           | 1.25e-3    | 3.93e-4 | 9.55e-4    |
| decode KL mean          | 9.87e-5    | 6.52e-5 | 8.34e-5    |
| all-float decode KL max | 3.90e-6    | 3.14e-6 | 1.93e-6    |
| all-float decode mean   | 6.17e-7    | 5.63e-7 | 4.45e-7    |

The default decode rows cannot rank the arms, their error being the int8 GEMV's;
the prefill rows, and the all-float decode, which reads the cache the prefill
wrote, are what this kernel controls. The same on Ternary-Bonsai-2-2B `Q2_0`
(`PQ2_0` gave the same figures), the 64x64 tile against the warp tile with fresh
accumulators, by prompt length in tokens (at 12 the int8 multi-row GEMV runs the
prefill, not the GEMM). The plain warp tile was not measured there:

| Figure                       | 12 tokens | 34 tokens | 180 tokens |
| ---------------------------- | --------- | --------- | ---------- |
| prefill KL max, 64x64 tile   | 1.107e-4  | 5.20e-7   | 1.57e-6    |
| prefill KL max, warp fresh   | 1.107e-4  | 3.43e-6   | 1.98e-6    |
| prefill KL mean, 64x64 tile  | 4.111e-5  | 1.45e-7   | 2.18e-7    |
| prefill KL mean, warp fresh  | 4.112e-5  | 2.30e-7   | 2.29e-7    |
| all-float decode mean, 64x64 | 1.36e-8   | 3.26e-8   | 1.19e-7    |
| all-float decode mean, fresh | 1.68e-8   | 3.04e-8   | 7.77e-8    |

The prototype's per-kernel run (the same RX 9060 XT, AMD Windows driver 26.11.2
and `75d7209b`; its own date is not recorded; `Q2_0` and `PQ2_0`, 64 rows by 128
columns, `K` 4096 and 12288, no split-K, in units of u·Σ|t|) put the RMS error
at 9.47 to 16.91 on the 64x64 tile and 0.45 to 0.48 on the warp tile with fresh
accumulators, and the mean at -13.57 to -7.10 and -0.39 to -0.38: what is left
is still mostly one-signed.

`mmv_mw.q2_warp` selects the 1-warp (32-lane) int8 dp4a `Q2_0` / `PQ2_0` /
`Q1_0` / `PQ1_0` / `TQ1_0` / `PTQ1_0` decode GEMV (`native_mmv_q2_warp`) and its
bit-identical multi-row MTP-verify twin (`native_mmv_q2_warp_mrow`) for `Q2_0`
(`in_f % 64 == 0`, `w_base % 64 == 0`), `PQ2_0` (`in_f % 128 == 0`,
`w_base % 128 == 0`), `Q1_0` (`in_f % 128 == 0`, `w_base % 128 == 0`), `PQ1_0`
(`in_f % 64 == 0`, `w_base % 64 == 0`), `TQ1_0` (`in_f % 256 == 0`,
`w_base % 256 == 0`), and `PTQ1_0` (`in_f % 128 == 0`, `w_base % 128 == 0`)
weights, controlled by `mmv_mw.decode_int8@q2_0` / `mmv_mw.decode_int8@pq2_0` /
`mmv_mw.decode_int8@q1_0` / `mmv_mw.decode_int8@pq1_0` /
`mmv_mw.decode_int8@tq1_0` / `mmv_mw.decode_int8@ptq1_0`, `mmv_mw.moe_float`,
and `mmv_mw.min_elems`. Accepted values: `off` (default, keeping
`native_mmv_mrow`), `nr2` (32 K-lanes/output, 2 outputs/WG), `k16_nr1` (2×16
K-lanes/output, 2 outputs/WG), or `k16_nr2` (2×16 K-lanes/output, 4 outputs/WG).
Built-in rows set `nr2` on integrated Intel Xe1 under Mesa ANV
(`intel-xe-lp-anv-integrated-mmv-q2-warp`) and `k16_nr1` on the NVIDIA MX550
(`nvidia-mx550-mmv-q2-warp`).

`mmv_decode.enabled` (default `true`) is the legacy `m=1` int8 decode GEMV
(`native_mmv_*.comp`: `linear_mmv_at`, and `linear_add_mmv` for the fused
`Linear+Add`), the route `mmv_mw.decode_int8` leaves when it declines a one-row
`Linear`. It is a third, independent AND with the two older config keys that
gate the same route, `kernels.vulkan.mmv_decode` (`INFR_MMV_DECODE`, default
off) and `kernels.vulkan.mmv` (`INFR_MMV`, default on): off, a one-row `Linear`
the legacy GEMV would have taken keeps the int8 multi-row GEMV's `rows=1`
dispatch or the scalar dequant GEMV. Both keys on with the parameter at its
default is exactly what ran before it existed.

`mmv_mrow.min_elems`, `mmv_mrow.min_m`, `mmv_mrow.narrow_max_m`,
`mmv_mrow.max_m`, `mmv_mrow.max_out_f`, `mmv_mrow.wide_out_f_max` and
`mmv_mrow.m16_wide_out_f_max` set the entry gates and band width ceilings for
the multi-row GEMV (`native_mmv_mrow_*` for int8 on devices with an int8 dot,
and `native_gemv_mrow` for float); a shape in the 2..=8 multi-row band that
misses an int8 gate keeps the dequantizing float multi-row GEMV
(`native_gemv_mrow`), while a shape outside its band (`m > narrow_max_m` with
`out_f > wide_out_f_max` or `out_f > m16_wide_out_f_max`, or `m > max_m`) or in
the 9..=16 band that misses an int8 gate falls through to the tiled GEMM:

- `mmv_mrow.enabled` (default `true`) is the int8 multi-row GEMV arm itself
  (`native_mmv_mrow_*`, the 2..=8 band and its 9..=16 twin); off, every band
  keeps the dequantizing float multi-row GEMV (`native_gemv_mrow`) where its
  kernel serves the shape, and the 9..=16 band, which has no float arm, falls
  through to the tiled GEMM.
- `mmv_mrow.min_elems` is the fewest weight elements (`in_f * out_f`) that take
  the int8 multi-row GEMV (`0` removes the floor). Default: `0` (promoted
  cross-tier win across integrated Intel Xe1 under Mesa ANV, integrated AMD
  RDNA2 under `AMD_PROPRIETARY` and Mesa RADV, NVIDIA MX550, and RX 7900 XTX
  under Mesa RADV).

  On the RX 9060 XT (Mesa 26.3.1 RADV, LFM3-1.7B Q4_K_M), from `8388608` to `0`:

  - Accuracy, one model, one prompt, one card (`70cb7b8e`,
    `measure_gpu_tolerance`, config `gpu`, prompt 0 of 12 tokens, against the
    f32 reference). Linears that ran in float at `8388608` run in int8 at `0`,
    which is where the added distance comes from; the output stays inside the
    Int8 bounds.

    | Figure                         | `8388608` | `0`     |
    | ------------------------------ | --------- | ------- |
    | First positions, KL max        | 5.70e-3   | 2.43e-2 |
    | Prefill, KL max                | 1.57e-3   | 2.83e-3 |
    | Prefill, KL mean               | 7.43e-4   | 1.34e-3 |
    | Decode, KL max                 | 4.86e-4   | 1.01e-3 |
    | First positions, top-1 matches | 1 of 2    | 2 of 2  |

    The top-1 miss at `8388608` is a near tie (0.138 nats).

  - Prefill t/s (`25e1b4a2e`, `infr bench <model> -p P -n 0 -d D -r 20` under
    `gatr perf`, mean of the last 10 reps; per cell one unmeasured `-r 3`
    warm-up, then 4 runs per value in the order `0`, `8388608`, `8388608`, `0`,
    `0`, `8388608`, `8388608`, `0`): `pp2` 333.83 to 330.88 (-0.9%), `pp4`
    588.90 to 605.19 (+2.8%), `pp8` 914.31 to 1008.73 (+10.3%), `pp12` 1172.91
    to 1253.77 (+6.9%), `pp16` 1378.12 to 1432.31 (+3.9%), `pp24` 1759.40 to
    1758.22, `pp32` 2297.00 to 2295.24, `pp48` 3289.64 to 3300.32, `pp64`
    4353.95 to 4355.27, `pp512` 9749.61 to 9700.77 (-0.5%); at depth 16384,
    `pp12` 855.39 to 900.61 (+5.3%), `pp32` 2434.30 to 2434.82, `pp64` 3003.69
    to 3011.57, `pp512` 7467.80 to 7463.34. Depth 32768 was not run.
  - `pp2` is slower at `0`, and the arms do not overlap (330.13 to 331.74 t/s at
    `0`, 332.64 to 334.97 at `8388608`).

  On this card `0` wins only at 4 to 16 rows. The default stays `0`, since the
  output is inside the Int8 bounds, and there is no row for this card.

- `mmv_mrow.min_m` (`2..=16`) is the fewest token rows `m` that take the int8
  multi-row GEMV. Default: `2` (promoted cross-tier win across integrated Intel
  Xe1 under Mesa ANV, integrated AMD RDNA2 under `AMD_PROPRIETARY` and Mesa
  RADV, NVIDIA MX550, and RX 7900 XTX under Mesa RADV).
- `mmv_mrow.narrow_max_m` (`1..=16`) is the max token rows `m` taking the narrow
  multi-row GEMV sub-band at any output width before `wide_out_f_max` /
  `m16_wide_out_f_max` apply. Default: `4`.
- `mmv_mrow.max_m` (`2..=16`) is the max token rows `m` admitted to the
  multi-row GEMV bands (setting `8` disables the 9..=16 two-slice int8 band).
  Default: `16`.
- `mmv_mrow.max_out_f` is the strict upper bound on output width
  (`out_f < max_out_f`; `max` removes the ceiling, `0` turns the int8 multi-row
  GEMV off). Default: `65536` (keeps vocab-sized `lm_head` projections on the
  float multi-row GEMV).
- `mmv_mrow.wide_out_f_max` is the inclusive output-width ceiling
  (`out_f <= wide_out_f_max`; `max` removes the ceiling, `0` restricts
  `MROW_BAND` to `m = 2..=4`) for 5..=8 rows (`m = 2..=4` ignores this ceiling;
  the int8 arm still checks `mmv_mrow.max_out_f`). Default: `65536` (promoted
  cross-tier win across RX 7900 XTX, integrated AMD RDNA2 under
  `AMD_PROPRIETARY`, integrated Intel Xe1 under Mesa ANV, and NVIDIA MX550;
  keeps fused `gate+up` projections on multi-row GEMV at `pp8`).
- `mmv_mrow.m16_wide_out_f_max` is the inclusive output-width ceiling
  (`out_f <= m16_wide_out_f_max`; `max` removes the ceiling, `0` turns the
  9..=16-row int8 band off) for 9..=16 rows (the int8 arm still checks
  `mmv_mrow.max_out_f`). Default: `65536` (promoted cross-tier win across RX
  7900 XTX, integrated AMD RDNA2 under `AMD_PROPRIETARY`, and integrated Intel
  Xe1 under Mesa ANV); built-in row `nvidia-mx550-mrow-wide-out-f` explicitly
  opts out to `8192` on the NVIDIA MX550 where 64x64 MMQ beats `m16` at
  `out_f = 13824`.
- `mmv_mrow.prefill_int8@<format>` lets an ordinary (non-verify) batched forward
  of a `Linear` of that weight format take the int8 multi-row GEMV, subject to
  the gates above; `false` keeps it on the dequantizing multi-row GEMV. An MTP
  verify batch follows `mmv_mw.decode_int8` instead, so its stream matches
  decode. Unqualified, it sets every format. Default: `true` for all 18 formats
  with an int8 multi-row arm.

`mmv_mrow.q4k_packed_meta` makes the Q4_K four-output int8 decode GEMV
(`native_mmv_mrow_q4k_o4`, `_o4_m4`, `_o4_m4_res`) read each super-block header
with one 16-byte load instead of six or eight byte reads, by sub-block; the
output is bit-identical. Default: on across all Vulkan devices (promoted after
proving bit-identical wins across AMD RDNA2 iGPUs under AMD Windows and RADV,
integrated Intel Xe1 under Mesa ANV, and NVIDIA MX550, while flat on discrete RX
7900 XTX; [`perf/vulkan-q4k-packed-meta.md`](perf/vulkan-q4k-packed-meta.md)).

`mmv_mrow.m1_decode` (default `false`; the row
`intel-xe1-discrete-one-row-decode` turns it on for discrete Xe1 cards under
Mesa ANV) runs a one-row dispatch of a Q4_K or Q6_K weight, which decode is, on
a build of the int8 GEMV compiled for one row (`native_mmv_mrow_*_m1`) instead
of four, with either header read, either output layout and the fused residual.
The lanes and the order of the sums are the same;
`int8_mmv_matches_its_emulation` holds each one-row build to an f64 reference.
Dispatches of two rows or more, verify batches and prefill, keep their builds,
as do the other formats; a prefill chunk of a single row, which
`mmv_mrow.untiled_int8` can leave last, takes the one-row build too;
`mmv_mw.fuse_quant` takes a one-row dispatch first, and `INFR_MMV_M4=0` turns
the parameter off. Speculative decoding needs decode (one row) and verify (more
rows) to give the same bits, and with the parameter on they come from different
builds. On the cards tested (Arc A750 under Mesa ANV 26.3.3, RX 7900 XTX and
Raphael iGPU under RADV) the one-row builds gave the bits of the four-row ones;
elsewhere that is unproven, since a driver may contract the two builds
differently. On the A750 the four-row Q6_K build spills registers (11 spills and
16 fills in the two-output layout) and the one-row build does not.

Measured on that card on 2026-12-27 at `a9ae8b88` (branch `measured/m1-decode`
of the fork `digitaloten/infr`), an earlier version with the same one-row and
four-row GEMV builds, against itself with the parameter off, with llama.cpp
`5090ef2` run in turn, on Q4_K_M files:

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

Each figure is the mean of two runs, in the order llama.cpp, off, on, on, off,
llama.cpp after one discarded run of each infr arm. A run has five repetitions,
the first of them dropped for both tools; the two runs of an arm agree within
0.4%. llama.cpp's two runs at depth 32768 are 2.6% (Qwen3-0.6B) and 2.3%
(Qwen3-1.7B) apart. The 1-minute load was 0.37 to 1.87. Gemma 3 gains little: of
the 157 matrices a decode step multiplies, 52 are Q4_K or Q6_K (`attn_output`
and `ffn_down`), the rest Q5_0 and Q8_0, which keep the four-row builds. In the
two Qwen3 files all 169 are Q4_K or Q6_K, the output layer included. Not
measured yet: files in other formats and other cards. The commands:

```
INFR_DEV=Vulkan0 INFR_TUNE=mmv_mrow.m1_decode=<false|true> infr bench <model>-Q4_K_M.gguf --dev Vulkan0 -p 0 -n 64 -d <depth> -r 5 --json
llama-bench -m <model>-Q4_K_M.gguf -dev Vulkan0 -ngl 999 -fa auto -p 0 -n 64 -d <depth> -r 5 -o json
```

The row reaches only what decode multiplies by a Q4_K or Q6_K weight. A file in
another format gains where it holds such weights (a `Q5_K_M` file has some in
Q6_K) and pays nothing elsewhere: Q5_K, Q8_0 and the rest keep their builds, and
so does prefill. On the A750, with the row's setting on:
`gpu_seam_tolerance_ernie_q4`, `_qwen3`, `_qwen3_1_7b` and `_gemma3` and
`gpu_deep_tolerance_qwen3` at 8,192 pass, and no figure of theirs moves.
`gpu_deep_tolerance_gemma3` fails there with the parameter off and on, at the
same figures (mean KL 8.3483e-3 over 6.6e-3).

`mmv_mrow.untiled_int8` keeps an int8 prefill phase int8 on a `Linear` the tiled
tier cannot take. A weight whose `out_f` is not a multiple of 64 (Qwen3.5's
`ssm_alpha` and `ssm_beta`, `out_f = 16`) has no tiled GEMM, and past the
multi-row bands (more rows than `mmv_mrow.max_m`) it used to fall to the per-row
f32 dequantising GEMV, so a prefill of more than `mmv_mrow.max_m` rows ran one
f32 `Linear` among int8 ones and the plan 23 precision report called the phase
"mixed Linear data types". On, the rows go through the int8 multi-row GEMV in
chunks of `mmv_mrow.max_m` rows (the last chunk the remainder, whatever
`mmv_mrow.min_m` says), after the same `quant_q8` activation pass the in-band
arm runs; the chunks need each activation, scale and output offset to be a
multiple of 256 bytes, and a shape that misses that keeps the per-row GEMV. The
fp32 K-quant tile's demotion (`gemm.kq_fma`) takes this route off together with
the in-band int8 GEMV, so on a device without a cooperative matrix tier this
`Linear` no longer mixes an int8 prefill phase (a tileable `Linear` of another
type, or an F16 or BF16 weight, can still run the f32 tile). On a
cooperative-matrix device the route swaps an f32 `Linear` for an int8 one inside
a phase that stays f16-operand mixed, so there it buys no consistency and is
unmeasured. Off keeps the per-row f32 GEMV. Default: off; on for integrated
Intel Xe1 under Mesa ANV (its `table.toml` row), the device class it was
measured on. The NVIDIA MX550 row is held for the accuracy margin below
([`mx550-untiled-int8-margin`](backlog/mx550-untiled-int8-margin.md)).

The A/Bs are the "`mmv_mrow.untiled_int8`" sections of
[`perf/devices/xe1-anv.md`](perf/devices/xe1-anv.md) and
[`perf/devices/mx550.md`](perf/devices/mx550.md): `true` measured faster on
prefill at every depth on both cards, more on the MX550. Decode is flat on the
MX550 and, on the Xe1, shows one low `true` run (30.02 against about 30.7); Xe1
`pp33@d0` is -0.2% (the project rule is that deep prefill outweighs shallow).
Every other device, Raphael's RDNA2 iGPU among them, is unmeasured.

Accuracy, on the office-infr machine: `gpu_seam_tolerance_qwen35` with
`INFR_TOL_REFCACHE=on` and `INFR_TUNE=mmv_mrow.untiled_int8=false|true` passed
on both cards (all four runs), on `bd72a545`, the branch's round-2 tip (pushed,
since replaced), clean tree; it differs from 4d7aa504 in the MX550 row
(table.toml, its snapshot and test), the Xe1 row's source fields, the
device-page A/B sections and the wording of CHANGELOG.md, infr.example.toml,
kernel-tuning.md and the families.rs rule string; both arms set `INFR_TUNE`
explicitly. The runs took 2026-12-21 06:55:22 to 08:10:02 +08:00. With `true`,
the Int8 prefill phases the `false` arm flags as mixed (`native_q8_0=F32`) are
unmixed, three per card (`gpu` prompts 1 and 2, `gpu-ub32` prompt 2). On the Xe1
all three are `UNEXPECTED` shadow lines in the `false` arm; on the MX550 two
are, and `gpu-ub32` prompt 2 was a known entry. No `UNEXPECTED` line remains.
`gpu-ub32` prompt 1 prefill stays mixed in both arms through the `kq_warp` F32
tail (a known entry). The printed figures of prompt 0 and of every float
configuration are unchanged between the arms (the gate prints 5 to 7 significant
digits and runs no bit-identity check).

Prefill KL of the four changed cells, `false` -> `true`: `kl_max` against the
emulated reference (the shadow lines, with their bound in parentheses) and the
worst and mean KL against the f32 (CPU) reference (the "distance from the GPU"
blocks). Every `kl_mean` bound is 2.0000e-3, except 2.1663e-3 (`gpu`) and
2.1678e-3 (`gpu-ub32`) in the `false` arm of MX550 prompt 1.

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

Against the f32 reference these cells move away on the Xe1: `gpu` p1, `gpu` p2
and `gpu-ub32` p2 worst KL rise from 1.9e-7..4.0e-7 to 4.6e-6..1.7e-5, and their
mean KL rises 35 to 38 times; `gpu-ub32` p1 improves. On the MX550 `gpu` and
`gpu-ub32` prompt 1 move away, worst 3.0780e-3 -> 5.1074e-3 (+66%), while their
emulated `kl_max` improves; `gpu-ub32` prompt 2 worst rises 3.4358e-3 ->
5.7472e-3 and `gpu` prompt 2 improves. One cell comes near its bound: MX550
`gpu-ub32` prompt 2 prefill `kl_max` against the emulated reference goes from
3.8110e-3 (bound 1.3198e-2) to 9.2400e-3 (bound 1.0000e-2), that is 92.4% of the
bound against 28.9% before, from one run per arm, so the spread is unknown. Both
moves count: the bound is `max(offset * 2.5, class floor)` with the Int8 floor
1.0e-2 (`docs/testing/gpu-tolerance.md`, the shadow gate), the `false` offset
5.2791e-3 gives 1.3198e-2 and the `true` offset 3.4861e-3 gives 8.715e-3, under
the floor, so 1.0000e-2 (the `true` arm's emulated reference sits closer to
f32); and `kl_max` itself rises 2.4 times. (The `false` arm's one lifted row,
position 155 of 177, floor 1.3922e-2 set by the `Reversed/LaneTree64` order,
raises only that row's own bound.) The likely cause (untested) is GPU-order
effects the emulation does not track: the int8 GEMV's lane layouts and, per
[`int8-floor-lane-layouts`](backlog/int8-floor-lane-layouts.md), mainly the ops
outside the int8 Linears (attention, norms); that evidence comes from the XTX
and Raphael under RADV, not the MX550 (plan 41 is the full GPU-order emulation).
This is why the MX550 row is held
([`mx550-untiled-int8-margin`](backlog/mx550-untiled-int8-margin.md)). `gpu` and
`gpu-ub32` prompt 1 match in `kl_max`, bound and f32 worst KL in both arms and
differ only in the means: the worst rows are at positions 6 (emulated) and 7
(f32), inside the first 32 rows.

The `first` and `decode` shadow lines of prompts 1 and 2 move too, since decode
starts from the KV cache the prefill wrote. Emulated `kl_max`, `false` -> `true`
over the four cells: Xe1 `first` 6.16e-8..8.38e-8 -> 4.57e-8..6.57e-7 and
`decode` 1.9765e-4..3.3055e-4 -> 4.6721e-4..5.7022e-4 (largest, `gpu-ub32`
prompt 2, against a bound of 1.0000e-2); MX550 `first` 1.4038e-3..2.3618e-3 ->
2.1038e-3..2.3336e-3 (bounds 1.0000e-2 and 1.6335e-2 -> 1.0000e-2 and 1.1383e-2)
and `decode` 6.6011e-4..2.1375e-3 -> 7.8532e-4..2.4676e-3 (largest, `gpu` prompt
2, against 1.0000e-2). MX550 `first` `kl_mean` on prompt 2 rises 8.4856e-4 ->
1.4982e-3 (bound 8.9650e-3 -> 6.3643e-3).

Against the f32 reference, worst and mean KL of `first` and `decode`, these
cells move away (`gpu-ub32` `first` equals `gpu` `first`), and every other
`first` and `decode` cell of prompts 1 and 2 improves on both cards:

- Xe1 `first`, prompt 1 (`gpu` and `gpu-ub32`): worst 2.8285e-7 -> 2.4764e-6,
  mean 1.8559e-7 -> 1.9486e-6. Prompt 2: worst 8.3741e-7 -> 1.5684e-6 (1.87
  times), mean 4.2094e-7 -> 8.2672e-7 (1.96 times).
- Xe1 `decode`, `gpu` prompt 1: worst 9.0960e-4 -> 1.3446e-3, mean 2.3619e-4 ->
  2.5739e-4.
- MX550 `first`, prompt 2 (`gpu` and `gpu-ub32`): worst 5.8730e-3 -> 6.9182e-3,
  mean 3.0839e-3 -> 3.5826e-3 (about 1.17 times).
- MX550 `decode`, `gpu` prompt 2: worst 9.7836e-4 -> 3.1885e-3, mean 2.2341e-4
  -> 5.1174e-4; `gpu-ub32` prompt 2: worst 1.4554e-3 -> 2.7812e-3, mean
  2.6025e-4 -> 4.1265e-4.

The two new ignored GPU tests,
`an_untiled_q8_linear_dispatches_the_int8_gemv_in_chunks`
(`adapter/adapter_tests/gemv_choice.rs`) and
`mmv_mrow_chunked_rows_match_host_reference_and_separate_calls`
(`tests/mmv_mrow_legacy_formats.rs`), passed on `Vulkan0` (Xe1) and `Vulkan1`
(MX550) (2026-12-21 11:39:04 and 11:41:00 +08:00, `2 tests run: 2 passed` each),
on the code of 4d7aa504 (the tree differed from it only in docs and the Xe1
row's source text in `crates/infr-vulkan/src/tuning/table.toml`); captured with
`--no-capture`, and neither test printed a skip line. The recorder-level test
prints the worst absolute difference against its host reference: Xe1 m33
7.388e-5 and m180 3.438e-4, MX550 m33 7.598e-5 and m180 2.388e-4.

`attn_nc_fa.pv_unroll8` picks the P·V loop of the non-coopmat flash prefill
attention (`attn_nc_fa_hd128`, `_hd256`, `_hd512`, the path a device without a
usable f16 cooperative matrix takes). On, it unrolls `PV_UNROLL` keys at a time
(in groups of four, each group reading one vec4 of a row's probabilities) inside
a loop the driver must not unroll, which avoids the register spill that the full
unroll causes on RADV GCN; off, it takes the `_pvfull` twins
(`-DPV_FULL_UNROLL`), whose plain loop over a block's groups of four keys the
driver may unroll whole. Both sum the same products in the same order. Default:
on, on every device; no table row turns it off yet (`CHANGELOG.md` has the
measurements). On the MX550 on and off are equal (`docs/perf/devices/mx550.md`).
Not measured on the Raphael iGPU, nor on the RX 7900 XTX with coopmat off.

`attn_nc_fa.gqa_heads` (1, 2 or 4) is how many query heads of one KV group a
workgroup of the non-coopmat flash prefill attention takes. At 1 each workgroup
takes one head's 32-row query tile (16 rows at head dim 512), so the heads that
share a KV head each read the whole K/V prefix; at 2 or 4 (the `_g2` and `_g4`
builds) it takes 16 or 8 rows of each of 2 or 4 heads, 8 or 4 at head dim 512,
so each K/V block it stages serves that many heads. A layer whose heads per KV
head the value does not divide takes the largest of 2 and 1 that does (MHA takes
1). The output is bit-identical to 1. Default: 2 across all Vulkan devices
(promoted after proving bit-identical across all three measured non-coopmat
hardware classes: integrated Intel Xe1 under Mesa ANV, integrated AMD RDNA2
under the AMD Windows driver, and NVIDIA MX550).

`attn_nc_fa.rows` (32 or 64) is the query rows of a non-coopmat flash prefill
workgroup. At 64 (the `_r64` builds, `-DROWS64`) a GQA tile holds 32 or 16 rows
of each of 2 or 4 heads instead of 16 or 8, so each K/V block it stages serves
twice the rows. The tile's rows of one head still fall in one 32-row one-head
tile, so every row walks the same 64-key blocks from the same window base and
sums in the same order: for finite inputs the output is bit-identical to 32,
windowed layers and ring caches included. The softmax keeps 8 threads a row
(each takes two rows in turn), so a row's sum keeps its association. A one-head
64-row tile would span two one-head tiles' window bases, which differ by 32
keys, so there is no such build; head dim 512 keeps its 16-row tile. The `_r64`
builds declare 46848 bytes (head dim 128) and 35072 bytes (head dim 256) of
shared memory, over the 32 KB every device guarantees, so a layer takes them
only where `maxComputeSharedMemorySize` covers the larger (46848;
`NC_FA_ROWS64_SHARED_BYTES` in `crates/infr-vulkan/src/kernels/attn.rs`) and
`gqa_heads` narrows to 2 or 4; any other layer takes the 32-row build. Default:
32 on every device, with no table row: 64 loses at depth on both devices
measured. A masked key's non-finite V leaves a row finite in both row counts, on
the Xe1 and the MX550 alike (`attention_prefill_nc_fa_masked_nonfinite_v` runs
both); only the output for finite inputs is held bit-identical.

Measured on 2d29dc53 with the `_r64` builds, 3 alternating rounds of `-r 1`, raw
tokens per second, rows=32 then rows=64:

| Device, model                           | Cell         | rows=32 t/s                 | rows=64 t/s                 | Change |
| --------------------------------------- | ------------ | --------------------------- | --------------------------- | ------ |
| MX550 (NVIDIA 620.85.02), Qwen3-0.6B    | pp4096       | 1275.49 / 1255.51 / 1232.78 | 1272.81 / 1251.95 / 1246.88 | +0.2%  |
| MX550, gemma-3-1b-it Q4_K_M             | pp512@d16384 | 1249.94 / 1248.32 / 1229.70 | 1033.48 / 1015.87 / 1021.68 | -18%   |
| MX550, gemma-3-1b-it Q4_K_M             | pp512@d32768 | 913.82 / 898.16 / 906.96    | 709.09 / 707.85 / 708.52    | -22%   |
| Xe1 RPL-U (Mesa ANV 26.3.1), Qwen3-0.6B | pp4096       | 445.84 / 446.27 / 446.31    | 427.51 / 427.19 / 426.98    | -4%    |
| Xe1 RPL-U, Qwen3-0.6B                   | pp512@d16384 | 77.80 / 77.72 / 77.85       | 75.56 / 75.50 / 75.54       | -3%    |
| Xe1 RPL-U, Qwen3-0.6B                   | pp512@d32768 | 36.66 / 36.70 / 36.68       | 40.30 / 40.29               | +10%   |

Both models are Q4_K_M. For Xe1 pp512@d32768, rows=32 had 3 rounds and rows=64
had 2: the third rows=64 round ran past the perf lock and was discarded. Not
measured: Qwen3-0.6B (g2) at depth on the MX550, gemma-3-1b (g4) on the Xe1, and
pp512 at depth 0. It is off because it loses at depth on both devices; the one
win is Xe1 at d32768, and Xe1 loses at d16384.

The diagnosis of `attn_nc_fa.comp` as it stood before the f16 K/V/Q staging of
`e3157fa9` ("Slice 14B", whose cells were `MX550 Q06 load@4k` -59%, `G3 load@8k`
-53% and `Xe1 G3 load@16k` -7%):

- Status 2026-12-13: the `-59%` and this profile were the slow mode at a 128-row
  chunk. At the default chunk `load@4k` is -16% and attention is still the gap
  (`perf/devices/mx550.md` at `357517f72`).
- `INFR_PROF_OPS=1` on `MX550 Q06 load@4k` proved `attn_nc_fa_hd128_g2` takes
  **62.1% of total GPU time (4.29 s, 4.8 ms/dispatch)** — not submit-cap
  throttling.
- Root cause: `attn_nc_fa.comp` re-loads `Qs` from global memory on every `b0`
  KV block × `hd/32` chunks, stages `Qs`/`KVs` in `f32` `vec4` (> 24 KB shared →
  1 WG/SM on MX550), burns 15 barriers (`hd=128`) / 27 barriers (`hd=256`) per
  64 keys, and has low register blocking (`4×2` QK, `2×4` PV).
- Fix: stage `Qs` ONCE before the `b0` loop in `f16vec4` + stage `K`/`V` in
  `f16vec4` (`BN = 32`, ~22.4 KB shared → 2 WGs/SM on MX550, 0 `k0`/`VC` chunk
  loops for `hd=128`, 4–5 barriers/block instead of 15, higher `4×4`/`4×8`
  register blocking).

`attn_nc_fa.min_head_rows` is the fewest `query rows * KV heads` tiles that take
the non-coopmat flash prefill below 64 query rows, once the cache holds
`attn_flash.min_kv_deep` keys; a smaller prompt stays on the split-K tier, which
spreads its keys over many more workgroups than a few query tiles fill. Models
with few KV heads (gemma-3) are the ones it moves; the unit is rows times KV
heads, so a model with more KV heads crosses it at fewer rows (the measurements
behind the defaults all used a 1-KV-head model). Default: `24`; lowered to `16`
for integrated Intel Xe1 under Mesa ANV
(`intel-xe-lp-anv-integrated-nc-fa-head-rows`) and raised to `28` for the NVIDIA
GeForce MX550 (`nvidia-mx550-nc-fa-head-rows`). The coopmat tiers' floor is
`attn_flash.min_head_rows`, below.

- **Where `attn_nc_fa.min_head_rows` stands (2026-12-07).** Default `24`, Xe1
  row `16`, MX550 row `28`. `gemma-3-1b-it` `Q4_K_M`,
  `infr bench <gguf> --dev <dev> -p P -n 0 -d D -r 1 --set kernels.vulkan.tune.attn_nc_fa.min_head_rows=V`,
  mean of 3 alternated rounds, raw t/s, release build of `8915c110`:
  - Raphael iGPU (`Vulkan1`, Mesa 26.3.1 RADV, `--ctx 16640`, the `24` default
    against `32` on one binary), `32` / `24`: `pp16@8k` 112.1 / 112.2,
    `pp16@16k` 97.4 / 97.3, `pp24@8k` 137.0 / 138.6, `pp24@16k` 115.6 / 116.7,
    `pp28@8k` 151.9 / 160.8, `pp28@16k` 126.2 / 135.5 t/s.

`attn_flash.min_rows`, `attn_flash.min_head_rows` and `attn_flash.min_kv_deep`
set the small-m deep-KV entry floors for the flash prefill tiers (64+ query rows
take flash at any depth):

- `attn_flash.min_rows` is the fewest query rows that take flash attention (and
  the non-coopmat flash tier) at `attn_flash.min_kv_deep+` keys. Default: `8`;
  lowered to `4` for discrete AMD RDNA3 under Mesa RADV
  (`radv-rdna3-flash-few-rows`).
- `attn_flash.min_head_rows` is the fewest `query rows * KV heads` tiles that
  take coopmat flash attention below 64 query rows (and also the ceiling below
  which `attn_mrows` widens to 8 rows at `hd == 128`). Default: `64`; lowered to
  `16` for discrete AMD RDNA3 under Mesa RADV (`radv-rdna3-flash-few-rows`).
- `attn_flash.min_kv_deep` is the fewest cached keys for the small-m flash tier
  across coopmat flash, GQA-folded flash (`flash_fold_plan`), and non-coopmat
  flash (`attn_nc_fa`). Default: `8192`; lowered to `1024` for integrated Intel
  Xe1 under Mesa ANV (`intel-xe-lp-anv-integrated-attn-depth-short`) and
  integrated AMD RDNA2 under the AMD Windows driver
  (`amd-proprietary-rdna2-integrated-attn-depth-short`).

`attn_mrows.mode`, `attn_mrows.min_rows`, `attn_mrows.min_kv`,
`attn_mrows.gqa_heads`, and `attn_mrows.subgroup` control the rows-batched
split-K attention tier (`attn_partial_mrows_c256`) for small-m deep-KV prefills:

- `attn_mrows.mode` picks when the tier runs: `auto` where the `min_rows` /
  `min_kv` heuristic below admits the shape, `off` never, `force` wherever the
  kernel serves the shape, bypassing the heuristic (a diagnostic escape).
  Default: `auto`. It replaces `kernels.vulkan.mrows_attn`: `off` is what
  `INFR_NO_MROWS_ATTN` did and `force` what `INFR_MROWS_ATTN` did.
- `attn_mrows.min_rows` (`2..=64`) is the fewest query rows that take the
  rows-batched split-K tier at `attn_mrows.min_kv+` keys (`hd == 128` shapes
  with `rows * nkv < attn_flash.min_head_rows` also enter from 8 rows). Default:
  `12`; lowered to `2` for integrated Intel Xe1 under Mesa ANV
  (`intel-xe-lp-anv-integrated-attn-depth-short`, lowered from `4` once
  `intel-xe-lp-anv-integrated-mrows-sg16` enabled `attn_mrows.subgroup = 16`,
  lifting `pp2` by `+24.8%` to `+56.5%` at `d2048`/`d8192`;
  [`perf/devices/xe1-anv.md`](perf/devices/xe1-anv.md)), to `4` for integrated
  AMD RDNA2 under the AMD Windows driver
  (`amd-proprietary-rdna2-integrated-attn-depth-short`), and to `2` for the
  NVIDIA MX550 (`nvidia-mx550-attn-depth-short`). On the RX 9060 XT (RADV), a
  per-op profile of Qwen3-1.7B at depth 16384 put 78 to 84% of device time in
  `attn_partial_bda`, whose time grows with the row count (496 µs per layer at 2
  rows, 881 µs at 4), where 8 rows take `attn_flash_sg` at 240 µs per layer;
  `attn_flash.min_rows = 2` changed nothing there; the rows-batched tier takes
  those shapes once `min_rows` admits them (an RDNA4 RADV row at `3` is held
  back, not in `table.toml`). On the RX 7900 XTX (RADV, Mesa 26.3.2) a
  2026-12-20 A/B of `12`, `4`, `3` and `2` at pp2 and pp4 at d0, d16384 and
  d32768 on Qwen3-0.6B, 1.7B and 8B, per kernel path: at pp2 only `2` takes the
  batched path and it costs 21% to 49% at d16384 and d32768; at pp4 the batched
  path (arms `4`, `3` and `2` pooled) costs 14% at d32768 on 0.6B and 1.7B and
  4% on 8B, costs 8% and 12% at d16384 on 0.6B and 1.7B and gains 2% on 8B; d0
  is unchanged. A lower default does not hold on the RX 7900 XTX, so `12` stays
  (`perf/devices/rx7900xtx-radv.md` at `f65ba697`). A partial 2026-12-20 A/B of
  `12` against `2` on the Raphael iGPU (RADV, Mesa 26.3.2) on Qwen3-0.6B at
  d16384 and d32768 points at `3` (`3` runs `12`'s route at pp2 and `2`'s at pp3
  and up; not run as an arm): `2` loses at pp2 (0.745, 0.807), as on the XTX,
  and wins at pp3 (1.079, 1.097; the XTX has no pp3 cell) and pp4@d16384 (1.420,
  where the XTX's is 0.914 on 0.6B). No Raphael RADV row exists
  ([`perf/devices/raphael-radv-ddr5-6000-64gb.md`](perf/devices/raphael-radv-ddr5-6000-64gb.md)).
- `attn_mrows.min_kv` is the fewest cached keys that take the rows-batched
  split-K tier. Default: `8192`; lowered to `2048` for integrated Intel Xe1
  under Mesa ANV (`intel-xe-lp-anv-integrated-attn-depth-short`) and integrated
  AMD RDNA2 under the AMD Windows driver
  (`amd-proprietary-rdna2-integrated-attn-depth-short`), and to `1024` for the
  NVIDIA MX550 (`nvidia-mx550-attn-depth-short`).
- `attn_mrows.gqa_heads` (1, 2 or 4) is how many query heads of one KV group a
  rows-batched workgroup takes. At 1 each of a KV head's `g` query heads streams
  the same K/V chunk in a workgroup of its own; at 2 or 4 one workgroup loads
  each K/V element once and applies it to its heads (`-DGQA_G`, the
  `attn_partial_mrows_c256_g2` / `_g4` builds and their `_bda` twins). Every
  head keeps its own scores, reductions and accumulators in the order the
  one-head build uses, so the output is bit-identical to 1. The masked re-sum,
  which runs where a sum is not finite, is `precise` (`mrows_resum_step`), since
  a compiler may order that loop differently per build. A layer whose heads per
  KV head the value does not divide takes the largest of 2 and 1 that does, and
  a device whose shared memory does not hold the build
  (`attn_mrows_shared_bytes`, which depends on the subgroup width in use) takes
  the next one down. Default: `1`; `radv-rdna3-mrows-gqa4` sets `4` on discrete
  AMD RDNA3 under Mesa RADV. Sharing lost on both devices it was measured on
  (below), so it is kept for devices it may help, not enabled anywhere else.

  Measured 2026-12-15, release build,
  `infr bench <model> -p P -n 0 -d D -r 3 --json` with
  `INFR_TUNE=attn_mrows.gqa_heads=1` against `=2` (and `=4`), under `gatr perf`,
  unsloth Q4_K_M, f16 KV. Both arms are one binary. Mean prompt-processing t/s
  over two rounds; the first run (the Qwen3 cells) ran ABBA at 1-minute load
  0.03 to 1.06, the second (the Llama and matched pp2 cells) at 0.00 to 0.95.
  Qwen3-0.6B and 1.7B have two query heads per KV head, so only `gqa_heads` 2
  applies; Llama-3.2-1B (unsloth Instruct, 32 query heads over 8 KV heads, head
  dim 64) has four, and ran `1`, `2`, `4` in ABCCBA order.

  | Device and driver                    | Model      | Cell        | 1 (t/s) | 2 (t/s) | Change |
  | ------------------------------------ | ---------- | ----------- | ------- | ------- | ------ |
  | NVIDIA MX550 (Vulkan1), 620.85.02    | Qwen3-0.6B | pp2@d4096   | 130.32  | 116.48  | -10.6% |
  | NVIDIA MX550 (Vulkan1), 620.85.02    | Qwen3-0.6B | pp4@d4096   | 233.72  | 211.10  | -9.7%  |
  | NVIDIA MX550 (Vulkan1), 620.85.02    | Qwen3-0.6B | pp8@d4096   | 287.88  | 260.07  | -9.7%  |
  | Intel Xe1 (Vulkan0), Mesa ANV 26.3.1 | Qwen3-0.6B | pp2@d8192 ¹ | 13.61   | 4.81    | -64.6% |
  | Intel Xe1 (Vulkan0), Mesa ANV 26.3.1 | Qwen3-0.6B | pp4@d8192   | 26.19   | 9.44    | -63.9% |
  | Intel Xe1 (Vulkan0), Mesa ANV 26.3.1 | Qwen3-0.6B | pp8@d8192   | 43.92   | 43.76   | -0.4%  |
  | Intel Xe1 (Vulkan0), Mesa ANV 26.3.1 | Qwen3-0.6B | pp4@d16384  | 15.35   | 5.27    | -65.7% |
  | Intel Xe1 (Vulkan0), Mesa ANV 26.3.1 | Qwen3-1.7B | pp4@d8192   | 21.47   | 8.80    | -59.0% |
  | Intel Xe1 (Vulkan0), Mesa ANV 26.3.1 | Qwen3-1.7B | pp8@d8192   | 34.10   | 34.02   | -0.2%  |

  ¹ `attn_mrows.min_rows=2` in both arms, so both take this tier. At the time of
  this 2026-12-15 32-lane measurement, Xe1's row held `min_rows = 4`, so `pp2`
  took the per-row `attn_partial` instead (16.68 and 16.46 t/s in the first
  run). Once `intel-xe-lp-anv-integrated-mrows-sg16` set `subgroup = 16`, the
  matched 2026-12-17 ABBA A/B showed `min_rows = 2` beating `4` by `+24.8%` to
  `+56.5%` on `pp2` ([`perf/devices/xe1-anv.md`](perf/devices/xe1-anv.md)), so
  `intel-xe-lp-anv-integrated-attn-depth-short` now sets `2`.

  `gqa_heads` 4, Llama-3.2-1B (`1` / `2` / `4`, t/s, change against `1`):

  | Device                               | Cell      | 1      | 2               | 4               |
  | ------------------------------------ | --------- | ------ | --------------- | --------------- |
  | NVIDIA MX550 (Vulkan1), 620.85.02    | pp4@d4096 | 192.03 | 169.61 (-11.7%) | 144.30 (-24.9%) |
  | NVIDIA MX550 (Vulkan1), 620.85.02    | pp8@d4096 | 230.73 | 199.41 (-13.6%) | 167.64 (-27.3%) |
  | Intel Xe1 (Vulkan0), Mesa ANV 26.3.1 | pp4@d8192 | 26.32  | 9.00 (-65.8%)   | 4.86 (-81.5%)   |
  | Intel Xe1 (Vulkan0), Mesa ANV 26.3.1 | pp8@d8192 | 55.09  | 54.98 (-0.2%)   | 55.03 (-0.1%)   |

  Per-round t/s (round 1 / round 2), in the order the columns read.

  | Device | Model        | Cell        | 1               | 2               | 4               |
  | ------ | ------------ | ----------- | --------------- | --------------- | --------------- |
  | MX550  | Qwen3-0.6B   | pp2@d4096   | 133.55 / 127.09 | 117.56 / 115.40 |                 |
  | MX550  | Qwen3-0.6B   | pp4@d4096   | 235.06 / 232.38 | 210.77 / 211.43 |                 |
  | MX550  | Qwen3-0.6B   | pp8@d4096   | 289.10 / 286.65 | 261.31 / 258.82 |                 |
  | Xe1    | Qwen3-0.6B   | pp2@d8192 ¹ | 13.59 / 13.62   | 4.82 / 4.80     |                 |
  | Xe1    | Qwen3-0.6B   | pp4@d8192   | 26.19 / 26.18   | 9.46 / 9.42     |                 |
  | Xe1    | Qwen3-0.6B   | pp8@d8192   | 43.97 / 43.86   | 43.85 / 43.67   |                 |
  | Xe1    | Qwen3-0.6B   | pp4@d16384  | 15.33 / 15.36   | 5.27 / 5.27     |                 |
  | Xe1    | Qwen3-1.7B   | pp4@d8192   | 21.76 / 21.17   | 8.80 / 8.80     |                 |
  | Xe1    | Qwen3-1.7B   | pp8@d8192   | 34.07 / 34.13   | 33.95 / 34.09   |                 |
  | MX550  | Llama-3.2-1B | pp4@d4096   | 193.83 / 190.22 | 169.28 / 169.94 | 145.30 / 143.29 |
  | MX550  | Llama-3.2-1B | pp8@d4096   | 231.11 / 230.35 | 199.83 / 198.99 | 167.89 / 167.38 |
  | Xe1    | Llama-3.2-1B | pp4@d8192   | 26.32 / 26.31   | 8.99 / 9.00     | 4.86 / 4.86     |
  | Xe1    | Llama-3.2-1B | pp8@d8192   | 55.29 / 54.88   | 54.95 / 55.00   | 54.97 / 55.08   |

  Depth coverage is thin: the MX550 cells are at d4096, the Xe1 cells at d8192
  with one d16384 cell, and nothing was run at d32768. The MX550 Qwen3 pp2
  rounds started at 1-minute load 1.01 (`gqa_heads` 1, round 1) and 1.06
  (`gqa_heads` 2, round 2), above the others'. Not measured: the RX 7900 XTX
  under RADV and every other device, d32768, and why pp8@d8192 is flat on the
  Xe1 (not checked; whether that cell takes this tier at all is one open
  question). The Xe1 loss is consistent with register pressure (a shared
  workgroup holds the query registers, accumulators and scores of every head it
  takes, and the Slice 16 root cause (the paragraph below) already blamed SIMD32
  register spills on that device); `attn_mrows.subgroup` below is the lever for
  testing it.

  Root cause: `attn_partial_mrows.comp` has `g = 1` head/workgroup (re-streaming
  K/V 2×–4× across GQA heads) and pins `requiredSubgroupSize = 32` (forcing
  SIMD32 register spilling on Intel Xe1).

- `attn_mrows.subgroup` (16 or 32) is the lanes of the subgroup the rows-batched
  workgroup is pinned to (`requiredSubgroupSize`). At 32 (the 32-lane builds)
  the workgroup is two 32-lane subgroups and a lane owns one vec4 of the head
  dim. At 16 (`-DSG=16`, the `attn_partial_mrows_c256_sg16` builds in the one,
  two and four head shapes, bound and `_bda`) it is four 16-lane subgroups: a
  lane owns two vec4 of the head dim, adds its two partial dots, and the key's
  reduction spans 16 lanes; the four subgroups' V partials are then added in
  order. The same products are summed in a different order, so the 16-lane
  output is **not** bit-identical to the 32-lane one. It is held to the f64 host
  reference and to the per-row route in the host-reference tests
  (`attn_partial_mrows_sg16_*`) and in the per-kernel precision harness
  (`kernel_precision::attention::attn_mrows_matches_its_emulation`,
  `a_planted_mrows_*`). The harness models `sg32` as `Lanes32` + 2-subgroup PV
  and `sg16` as `Lanes16` + 4-subgroup PV. No test fails when a device adds in
  another order; `measure_reduction_orders` reports it under `INFR_MEASURE=1`:
  bit for bit on `exact_inputs` for both on Intel Xe1 ANV, and for `sg32` on
  NVIDIA MX550, where `sg16` is skipped cleanly. The emulation test measured
  within `1.011x` floor on Xe1 ANV and `sg32` within `1.019x` floor on the
  MX550. The shared builds are bit-identical to the one-head build at the same
  width. The 32-lane builds are unchanged. The 16-lane builds take more shared
  memory (`attn_mrows_shared_bytes`), so `gqa_heads` narrows further on a device
  with less. A device that cannot pin 16 (its subgroup size range excludes it,
  as on the NVIDIA MX550's fixed 32) or that runs the wave64 path resolves 16 to
  32 and says why; `infr tune show` reports the width in use. Default: `32`;
  built-in row `intel-xe-lp-anv-integrated-mrows-sg16` sets `16` on integrated
  Intel Xe1 under Mesa ANV.

  On Intel Xe1 under Mesa ANV 26.3.1, `INTEL_DEBUG=cs` reports 66 spills and 268
  fills for the 32-lane one-head BDA build (and 492 spills / 814 fills for the
  two-head build), dropping to 13 spills and 89 fills for the 16-lane one-head
  build.

  In the diagnosis probe the two-head 16-lane build still spilled
  (`INTEL_DEBUG=cs`, ANV), so `gqa_heads` is not expected to win there.

  Measured 2026-12-15 on Intel Xe1 (`Vulkan0`, Mesa ANV 26.3.1), same release
  binary, `INFR_TUNE=attn_mrows.subgroup=32` against `=16`, ABBA, two rounds of
  `infr bench <model> -p P -n 0 -d D -r 3`, under `gatr perf`, 1-minute load
  0.02 to 0.72, Qwen3 Q4_K_M (unsloth), f16 KV (means and ratios in
  [`docs/perf/devices/xe1-anv.md`](perf/devices/xe1-anv.md)):

  | Model      | Cell       | 32 lanes (t/s) | 16 lanes (t/s) |
  | ---------- | ---------- | -------------- | -------------- |
  | Qwen3-0.6B | pp4@d8192  | 26.16, 26.18   | 46.81, 46.99   |
  | Qwen3-0.6B | pp8@d8192  | 44.51, 44.13   | 44.11, 43.96   |
  | Qwen3-0.6B | pp4@d16384 | 15.33, 15.31   | 27.83, 27.91   |
  | Qwen3-0.6B | pp8@d16384 | 24.84, 24.70   | 24.82, 24.63   |
  | Qwen3-1.7B | pp4@d8192  | 21.78, 21.74   | 34.55, 34.60   |
  | Qwen3-1.7B | pp8@d8192  | 34.14, 34.02   | 34.33, 34.40   |

  Not measured: `pp512@d16384`/`d32768` against llama.cpp, and whether `pp8` at
  these depths enters this tier on the Xe1.

  Accuracy measured 2026-12-15 (`measure_gpu_tolerance`, Qwen3-0.6B deep case at
  `INFR_TOL_DEPTH=4096`, Intel Xe1 `Vulkan0`, `attn_mrows.mode=force` with
  `attn_nc_fa.min_head_rows=1000000` so the chunks take the tier;
  `INFR_TOL_ROWS` confirmed `_sg16` built in every 16-lane cell), worst values,
  32 → 16:

  - `gpu` (Int8), ub8 and ub4: prefill `kl_max` 7.79e-3 → 2.60e-2, `cos_min`
    0.99336 → 0.98449, `dev_max` 1.72e-2 → 2.64e-2, top-1 127/128 → 126/128;
    decode `dev_max` 2.37e-2 → 2.98e-2.
  - `gpu-ub32` (Int8): prefill `kl_max` 9.26e-6 → 1.79e-5; decode `dev_max`
    6.92e-4 → 1.12e-3.
  - `gpu-float`: `kl_max` 2.08e-5 → 1.65e-5, `dev_max` 7.75e-4 → 1.04e-3.

  Against the Qwen3-0.6B Int8 `DEEP_TABLE` row (measured at 16384 on other
  devices), 16 lanes passes every check except decode logit deviation (2.98e-2
  against 2.9e-2), while the kernel's host-reference error is about 3e-6.

  Deep shadow gate verdict (`gpu_deep_tolerance_qwen3`, 2026-12-16/17 on Intel
  Xe1 `Vulkan0`, Mesa `26.3.1-arch1.3` ANV, `main` `bbf05063`,
  `INFR_TOL_DEPTH=4096 INFR_TOL_DEEP_EMULATE=1 INFR_TOL_REFCACHE=on`,
  `INFR_TUNE=attn_mrows.mode=force,attn_nc_fa.min_head_rows=1000000,attn_mrows.subgroup={32,16}`,
  `TableWithShadow` + S9 order floor): run at `d4096` because `16384` is out of
  reach on this 15 GiB host (`DEEP_TABLE` rows were measured at `16384`); the
  verdict is the shadow's S9 order floor, where the emulation currently models
  `attn_partial_mrows*` as generic F32 FMA. Both `32` and `16` pass the gate
  (`exit 0`):

  - `gpu-float-ub32` (Float, `ubatch = 32`, exercises `attn_partial_mrows*`):
    - prefill `[F32]`: `32` `kl_max = 2.3190e-5` (pos `4130`,
      `offset = 2.0045e-5`, `bound = 5.0112e-5`, order floor width `6.2956e-5`,
      `Forward/LaneTree64`, `kl_mean = 1.6822e-6`, `top1 = 117/117`,
      `mixed = false`) → `16` `kl_max = 5.3609e-5` (shadow PASS;
      `floor_rows: lifted=1/128 saved=1 max_floor/bound=1.26` at pos `4130`;
      `16`'s excess over `32` is `+3.0419e-5` against the `6.2956e-5` order
      floor width, leaving `9.347e-6` headroom; `kl_mean = 2.1751e-6`,
      `top1 = 117/117`, `mixed = false`).
    - decode `[F32]`: `32` `kl_max = 4.4570e-6` (pos `4180`,
      `bound = 5.0000e-5`, order floor width `1.7660e-5`, `kl_mean = 9.1193e-7`,
      `top1 = 27/27`, `mixed = false`) → `16` `kl_max = 7.7330e-6` (shadow PASS;
      `16`'s excess over `32` is `+3.276e-6` against the `1.7660e-5` order floor
      width and `5.0000e-5` shadow bound; `kl_mean = 9.8213e-7`, `top1 = 27/27`,
      `mixed = false`).
  - Default-`ubatch` configurations (`gpu` Int8, `gpu-float` Float,
    `gpu-kv-q8-float` KvQ8) run at Xe1's default `ubatch = 256`, which takes
    `attn_flash`, so `32` and `16` are identical there (`gpu` shadow PASS
    `kl_max = 1.4486e-5`, `gpu-kv-q8-float` shadow PASS `kl_max = 1.3495e-2`,
    `gpu-float` pre-existing shadow FAIL `7.6298e-5 > 6.2956e-5` on both arms).

  This backs `intel-xe-lp-anv-integrated-mrows-sg16`.

Recorded 2026-12-14, `attn_mrows.min_rows` 12 (the default) against 3 on the RX
9060 XT under AMD Windows 26.11.2: infr `633b548e`, llama.cpp `b3dceab`,
`infr bench` and `llama-bench` `-r 2`, Qwen3 `Q4_K_M`, f16 KV, `min_kv` 8192,
two runs per arm (in the order 12, 3, 3, 12 for pp3 and 12, 4, 3, 2, 2, 3, 4, 12
for pp4), llama.cpp before and after. The load was not recorded. t/s:

| Model | Cell       | 12            | 3             | llama.cpp     |
| ----- | ---------- | ------------- | ------------- | ------------- |
| 0.6B  | pp3@d16384 | 129.0 / 134.8 | 221.0 / 223.0 | 270.8 / 298.1 |
| 0.6B  | pp4@d16384 | 142.8 / 142.8 | 293.7 / 290.8 | 383.1 / 396.7 |
| 0.6B  | pp3@d32768 | 71.2 / 71.2   | 113.1 / 114.1 | 186.6 / 173.3 |
| 0.6B  | pp4@d32768 | 74.4 / 74.9   | 148.0 / 148.6 | 237.4 / 241.9 |
| 1.7B  | pp3@d16384 | 124.2 / 124.0 | 193.7 / 196.1 | 233.3 / 231.6 |
| 1.7B  | pp4@d16384 | 132.9 / 133.5 | 255.0 / 255.8 | 280.4 / 298.3 |
| 1.7B  | pp3@d32768 | 68.6 / 68.7   | 106.5 / 106.6 | 152.6 / 151.7 |
| 1.7B  | pp4@d32768 | 72.0 / 71.9   | 138.0 / 138.3 | 193.0 / 197.3 |
| 8B    | pp3@d16384 | 64.2 / 64.1   | 77.7 / 77.8   | 101.9 / 107.5 |
| 8B    | pp4@d16384 | 69.2 / 69.6   | 100.8 / 101.1 | 133.4 / 137.0 |
| 8B    | pp3@d32768 | 39.2 / 38.7   | 50.7 / 50.5   | 82.9 / 83.1   |
| 8B    | pp4@d32768 | 41.2 / 41.2   | 66.0 / 65.8   | 107.7 / 107.8 |

pp2 is unchanged at 3 (at `2` it gained on 0.6B and 1.7B at d16384 and d32768
and not on 8B). At `min_rows = 3`, lowering `min_kv` from 8192 to 4096 at d4096
(`-r 3`, t/s, two runs each; 2048 reads about the same as 4096):

| Model | Cell | `min_kv` 8192 | `min_kv` 4096 |
| ----- | ---- | ------------- | ------------- |
| 0.6B  | pp3  | 498 / 483     | 596 / 594     |
| 0.6B  | pp4  | 540 / 550     | 743 / 745     |
| 1.7B  | pp3  | 383 / 385     | 433 / 427     |
| 1.7B  | pp4  | 445 / 447     | 548 / 552     |
| 8B    | pp3  | 131 / 130     | 136 / 136     |
| 8B    | pp4  | 157 / 157     | 175 / 175     |

At `min_rows = 2`, 8B pp2 at d4096 loses a little to the lower `min_kv` (85.5 /
85.3 to 83.2 / 83.0). The row (`min_rows` 3, `min_kv` 4096) against the default
takes pp8, pp16 and pp32 at d4096 up by 18% to 53% on the three models, and
leaves pp512 at d4096 and those three at d8192 within 1.1%.

`attn_flash.row_own` puts the cooperative-matrix flash prefill's O tile in
loop-carried accumulators (`attn_flash_own`) instead of the shared `Os` slab.
The online-softmax rescale goes through a 1 KB per-subgroup scratch, which drops
the tile's shared memory from 62,208 to 37,632 bytes at 64 query rows and lets
another workgroup fit a WGP. The output is bit-identical to `attn_flash_warp` at
the same split boundaries. Default: off, except on discrete RDNA3, where the
rows `radv-rdna3-flash-row-own` (RADV) and `amd-proprietary-rdna3-flash-row-own`
(the AMD Windows driver) turn it on.

At head dim 256 the coopmat flash prefill takes the dedicated
`attn_flash_own_bm16_hd256` build (`BM=16`, `HD_TILE=256`): the accumulator-O
kernel with the head split across the same two column bands, so its shared
memory stays 588 B a query row (9,408 B at `BM=16`, inside every 32 KiB device)
while `ATTN_FLASH_MAX_HD` stays 128 for the shared-O hd<=128 builds' 32 KiB `Os`
slab. It is taken only with `attn_flash.hd256` on (the default), for causal
prefill on the bound direct-read path (`attn_flash.stage`, `attn_flash.dequant`
and `attn_flash.kv_bda` stay hd=128-only), with f16 K/V (a quantized cache
reaches it through the `dequant_kv_f16` prepass), padded scratch, and a 64-key
tile-padded K read that fits the cache's row capacity; `attn_flash_combine`
loops over the head when `hd > 128`, so split-K merges hd=256 partials too.
Shapes outside those gates fall through to `attn_nc_fa`, the non-FA coopmat tier
or split-K as before.

`attn_flash.sg_rows` sends the coopmat flash prefill at head dim 128 over a
bound f16 KV cache to `attn_flash_sg`, in which each of a workgroup's four
subgroups owns 16 query rows outright: their scores and probabilities in a 4 KB
slab of its own, their O in coopmat accumulators across the whole key loop, and
no workgroup barrier. It sums the same products in the same order as
`attn_flash_warp` and `attn_flash_warp_bm32`, so the output is bit-identical,
and it takes 16 KB of shared memory where `attn_flash_warp_bm32` takes 31 KB. At
one split and at several it replaces the warp and `attn_flash.row_own` kernels;
every other flash build keeps the one it takes with the parameter off: another
head dim (`attn_flash`, `attn_flash_partial`), the BDA builds
(`attn_flash.kv_bda`), the staged and dequant-in-flash builds, and
`attn_flash.warp = false`. A device without subgroup shuffle and vote in compute
shaders keeps it off, and the tuning report says so. Default: off, and on for
AMD RDNA4 under RADV (`radv-rdna4-flash-sg-rows`), discrete AMD RDNA3 under RADV
(`radv-rdna3-flash-sg-rows`) and discrete AMD RDNA3 under the AMD Windows driver
(`amd-proprietary-rdna3-flash-sg-rows`)
([`perf/vulkan-long-context.md`](perf/vulkan-long-context.md)).

`attn_flash.gqa_fold` makes a flash-prefill tile row a `(token, query head)`
pair: the `g = nh/nkv` query heads of one KV head take the tile's consecutive
rows, so a handful of tokens fills a 16-, 32- or 64-row tile instead of one
token a row. On flash-admitted small-m GQA calls
(`rows * nkv >= attn_flash.min_head_rows`, `rows < 64`,
`kv_len >= attn_flash.min_kv_deep`, bound f16 cache at head dim 128 with
`attn_flash.warp = true`), it selects the folded `attn_flash_own` build
(`attn_flash_own_fold{,_bm32,_bm16}`), taking precedence over
`attn_flash.sg_rows` and `attn_flash.row_own` while keeping unfolded prefill on
those builds, and raises the split-K count up to `attn_flash.fold_max_splits` as
the shrunken grid needs to fill the device's compute units, with at least
`attn_flash.fold_kv_per_split` keys a split (sizing the partials scratch for the
resolved count). Shapes below `attn_flash.min_head_rows` stay on `attn_partial`.
K/V reads, the online softmax and the split partial layout are unchanged; the
output bits may move: the tile row mapping alone keeps them, but the raised
split boundaries change them where the folded and unfolded partials pick
different split counts. Default: off, and on for discrete AMD RDNA3 under RADV
(`radv-rdna3-flash-gqa-fold`) and discrete AMD RDNA3 under the AMD Windows
driver (`amd-proprietary-rdna3-flash-gqa-fold`)
([`perf/vulkan-long-context.md`](perf/vulkan-long-context.md)).

- `attn_flash.fold_max_splits` (`2..=64`, default `32`) is the most split-K
  partials the GQA fold raises to.
- `attn_flash.fold_kv_per_split` (`1..=max`, default `256`) is the fewest keys a
  raised GQA-fold split covers.

`attn_flash.warp`, `attn_flash.kv_bda`, `attn_flash.stage`, `attn_flash.dequant`
and `attn_flash.hd256` select among the cooperative-matrix flash prefill's
builds:

- `attn_flash.warp` (default `true`) takes the register-tiled warp builds
  (`attn_flash_warp*`, and the `attn_flash_own`, `attn_flash_sg` and GQA-fold
  builds that run in their place) at head dim 128; off, the prefill takes
  `attn_flash` or `attn_flash_partial`.
- `attn_flash.kv_bda` (default `false`) reads the f16 KV cache by 64-bit device
  address (the `_bda` builds) instead of bound buffers; the staged and
  dequant-in-flash builds have no such arm and keep the bound read. Measured
  slower on RDNA3 under RADV: 0.83x at pp512@d8192 (`39032c6f`, 2026-07-21,
  which gives no raw t/s, model or rep count).
- `attn_flash.stage` (default `false`) stages the f16 KV through shared memory
  (`attn_flash_partial`'s staged builds, always split-K partial and combine).
- `attn_flash.dequant` (default `false`) decodes a `Q4_0`, `Q4_1`, `Q5_0` or
  `Q5_1` KV cache (K and V in the same format) inside the flash kernel instead
  of a `dequant_kv_f16` prepass, and wins over `attn_flash.stage`.
- `attn_flash.hd256` (default `true`) serves a head-dim-256 prefill from
  `attn_flash_own_bm16_hd256`. Off, the flash gate refuses it and the shape
  takes the tier it would take without the build: from 64 rows the non-FA
  cooperative-matrix path (`attn_qk_warp`, `attn_softmax`, `attn_pv_warp`),
  below that split-K, and split-K or `attn_kv` where those do not serve (a cache
  too short for the non-FA tier's 256-key read, for one). Measured on an RX 9060
  XT (RADV, Mesa 26.3.1, 2026-12-26, commit `33035fedb`). That commit has no
  such parameter: "off" is the commit with a local patch that made the flash
  gate refuse head dim 256, which `INFR_TUNE=attn_flash.hd256=false` gives now.
  - Speed: Qwen3.5-0.8B Q4_K_M,
    `infr bench <gguf> --dev Vulkan0 -p 512 -n 0 -d D -r 8`, order on off off on
    after a warm-up, mean of the last 6 reps, t/s, the two runs of each arm
    (q8_0 KV cache: `--set kv.type_k=q8_0 --set kv.type_v=q8_0`):

    | KV cache | d     | on               | off            |
    | -------- | ----- | ---------------- | -------------- |
    | f16      | 16384 | 11816.4, 11740.9 | 7014.6, 7013.6 |
    | f16      | 32768 | 8980.0, 8964.6   | 3500.6, 3495.5 |
    | q8_0     | 16384 | 11331.8, 11250.8 | 6846.6, 6837.2 |
    | q8_0     | 32768 | 8548.1, 8533.6   | 3427.2, 3422.4 |

  - Accuracy per op: relative L2 of the output against an f64 host attention on
    inputs with 8 query heads, 2 KV heads and head dim 256, Gaussian K, V and
    queries, each query leaning on one key, at 180 rows over 180 keys and 512
    rows over 1900 keys:

    | Path      | f16, 180 keys | f16, 1900 keys | q8_0, 180 keys | q8_0, 1900 keys |
    | --------- | ------------- | -------------- | -------------- | --------------- |
    | flash     | 1.05e-5       | 2.25e-5        | 2.13e-4        | 2.54e-4         |
    | non-FA    | 1.69e-4       | 2.12e-4        | 2.72e-4        | 3.31e-4         |
    | `attn_kv` | 3.3e-7        | not measured   | 2.13e-4        | not measured    |
    | split-K   | not measured  | 4.4e-7         | not measured   | 2.53e-4         |

    With a q8_0 cache, rounding the dequantised cache to f16 alone gives 2.13e-4
    and 2.53e-4.

  So with the switch off, from 64 rows the non-FA path replaces the build
  wherever the key count rounded up to 256 fits the cache, unless its score tile
  is too large for one storage binding, which takes split-K. Where the cache is
  too short, a span longer than split-K's 512-key chunk takes split-K and a
  shorter one `attn_kv`. Accuracy was measured at 180 and 1900 keys only, not at
  the depths the speed was measured at, and nothing is claimed for deeper: with
  an f16 cache the flash error about doubled from the one to the other (with
  q8_0 it went from 2.13e-4 to 2.54e-4). At those two depths the build was more
  accurate than the non-FA path, and with an f16 cache `attn_kv` and split-K
  were more accurate than the build.

`attn_flash.fresh_acc` (default `false`; no built-in row sets it yet) selects
the fresh-accumulator twins (suffix `_fa`) of the hd=128 coopmat flash prefill
builds over an f16 KV cache: `attn_flash_sg`, `attn_flash_warp` and
`attn_flash_warp_bm32` with their `_bda` twins, `attn_flash_own{,_bm32,_bm16}`
and the GQA-fold `attn_flash_own_fold{,_bm32,_bm16}`. In a twin each 64-key
block's P.V sums, per 16-column tile of O, in a zero-initialised accumulator
over the block's four 16-key steps, and the tile is then added into the running
O with an elementwise f32 add (round to nearest even). The rescale by the
softmax correction, the masked V tiles, the split boundaries and everything else
are the plain build's, and the plain builds are byte-identical to what they were
before the variant existed. `attn_flash_sg_fa` and the warp twins sum the same
products in the same order, so they stay bit-identical to each other, as the
plain pair is. The score accumulate `Q.K^T` is not changed: it runs over the
head dim within one block, a run whose length does not grow with the keys a
split covers.

Why: RDNA4's WMMA accumulate floors every term toward minus infinity
([`rdna4-coopmat-accumulate`](backlog/rdna4-coopmat-accumulate.md)), and the
plain flash kernels carry O in the accumulators across every block of a split,
so the one-signed error grows with the keys a split covers: on the RX 9060 XT
the plain `attn_flash_sg` reads a mean error against f64 of about -3.1e-6 at
16449 keys over 8 splits, and doubles each time the split count halves
(`attn_flash_few_rows_bias_by_split_count`). A twin restarts the accumulator
each block, so that error no longer compounds inside it. It does not vanish:
each block's rounding is still one-signed and the blocks add. On the RX 9060 XT
it removes 86 to 99% of the bias at the policy split counts and leaves a small
negative residual (-4.3e-7 at 16449 keys over 8 splits, resolved at 3.5 standard
errors; +6.9e-8 at 8269 over 4 and -1.5e-7 at 32833 over 8, both unresolved)
with no trend in the keys per split or the split count and no monotone trend
with depth in the pinned-split study; the per-row pass sits at about -1e-8. That
shape fits a per-block one-signed chain (the within-block P.V chain, the score
accumulate, the f16 rounding of P and exp are the candidates; the data do not
separate them). The twin is not unbiased. The cost is one f32 add per O fragment
per block; in the full-block arm P is loaded once and the column tiles run
outermost, so one tile is live at a time, and the masked arm reloads P per
column. The VGPR count, occupancy and (zero) spills of each twin equal its plain
build's on the RX 9060 XT under RADV. The `attn_flash_few_rows_tests` gate runs
both. For the twins it asserts, per cache depth, a derived worst-case guard on
the signed mean of `flash - per-row`, which is wide and neither resolves the
residual nor excludes the plain bias, and the gate that carries the weight:
where the plain build's mean error against f64 is resolved (past 4 standard
errors of zero, as on RDNA4) the twin must read below it by more than 4 standard
errors of both. On a device that rounds to nearest the plain build shows no such
bias, and the gate is printed, not asserted. A partly broken twin whose residual
falls between about 1e-6 and the plain level passes both. The staged and
dequant-in-flash builds (`attn_flash.stage`, `attn_flash.dequant`),
`attn_flash_cm2`, the non-warp `attn_flash_partial` (`attn_flash.warp = false`),
`attn_flash` and the other head dims have no twin and keep their accumulate with
the switch on. The throughput of the twins against the plain builds is not
measured yet, which is why no row turns it on.

`attn_flash.coopmat2` sends the coopmat flash prefill at head dim 128 over a
bound f16 KV cache to `attn_flash_cm2`, a `VK_NV_cooperative_matrix2` build that
holds the 64-row tile's scores, probabilities and O as workgroup-scope
cooperative matrices and does the online softmax in-fragment
(`coopMatPerElementNV` for the mask and exp, `coopMatReduceNV` for the row max
and sum), loading Q/K/V through tensor layouts clamped at the row and key
counts. It writes the same split partials as the other builds, for
`attn_flash_combine`. It takes precedence over `attn_flash.gqa_fold`,
`attn_flash.sg_rows` and `attn_flash.row_own`; every other flash build keeps the
one it takes with the parameter off. It only runs where the device passed the
coopmat2 gate (`cm2:y` on the startup banner) and has the 16x16x16 f16
cooperative-matrix tier, and with `attn_flash.warp` on (the path it replaces).
On a device without coopmat2 or the f16 tier the tuning report marks it off and
says why; `gemm_f8cm.coopmat2` gets the same note on a device without coopmat2
or the fp8 tier. It always takes the 64-row tile, whatever
`attn_flash.force_bm32` or the shared-memory tile pick would choose (which
matters on the 48 KB-shared NVIDIA parts that otherwise take the 32-row warp
build). Its output bits move against the warp builds (a different accumulation
order, and masked keys weigh 0 rather than being erased by a later correction),
within the same CPU-reference bound. Unvalidated on hardware: no device it has
been built on has coopmat2, so it is compile-checked and `spirv-val`-validated
only, and `attention_prefill_flash_coopmat2_matches_cpu` is the parity test for
an NVIDIA Ada or Blackwell run. Its routing in
`Recorder::attention_prefill_flash` (the precedence and the tile pick) is
exercised only by that ignored test; the unit test covers the gate function
`flash_coopmat2_ok`, not the routing. Default: off.

`attn_flash_reg.force_br64` is deliberately not a parameter (2026-12-06): the
register-O flash prefill (`Recorder::attention_prefill_flash_reg`, tile picked
by `flash_reg_br`) has no production caller, only the recorder's GPU tests, so a
parameter would change nothing a user runs. Expose it in the change that routes
a production prefill to `attn_flash_reg`. It also keeps a fixed `1/√hd` score
scale, so it needs a scale input before anything routes a non-default scale to
it.

`attn_nonfa.qk_warp` and `attn_nonfa.pv_warp` (both default `true`) pick the
8-warp builds of the non-flash cooperative-matrix attention prefill (prefills of
64 or more rows the flash tier does not take, such as head dims other than 128):
`attn_qk_warp` (BN=256) for Q·Kᵀ and, at a head dim that is a multiple of 128,
`attn_pv_warp` (BN=128) for P·V. Off, each stage takes its 4-warp build
(`attn_qk`, `attn_pv`).

Not a parameter: the route of the non-flash coopmat attention tier (the
adapter's `nonfa_route`) picks, for a chunk that passes its other gates, the
4-byte f32 score tile where it and the split-K partial scratch bind; else
split-K (f32 scores) where its partials bind, with the smallest chunk of 512 or
1024 keys that fits (`nonfa_refused_split_chunk`); else the f16-score build of
the tier (`attn_qk{,_warp}_s16`, `attn_softmax_s16`, 2 bytes a score), which are
the kernels and the accuracy the tier had before the 4-byte tile; else the tiers
below it, which fail where the f16 tile does not bind either, as they did
before: an error from `lower_op` where split-K cannot stage the chunk either (64
rows of 16 heads past 2,096,896 keys).

`mla.sg_enabled` (default `true`) lets DeepSeek MLA attention take the subgroup
single-pass tier (`mla.comp`'s `-DMLA_SG` builds) on a device that can pin
`mla.sg_width`; off, it takes the scalar two-pass builds. The two are not
bit-identical (the tier's online softmax sums in another order). The tier sums
its keys a batch at a time and adds each batch into the running sums of the
weights and of the weighted V, and marks those two adds `precise` so that a
driver keeps the order (AMD's Windows driver 26.12.1 did not on an RX 9060 XT).
The scalar builds add key by key.

`attn_decode.short_pipeline` (`off`, `hd128`, `hd256` or `all`; default `off`,
`hd128` on a discrete Intel Xe1 under Mesa's ANV, measured faster on an Arc
A750) names the head dims whose decode split-K attention holds half as many keys
in registers at a time in its Q·K loop: two instead of four at head dim 128 with
2 query heads a workgroup, one instead of two at head dim 256 (the
`attn_decode_*_short` builds). Other shapes have no such build and keep theirs.
It is for a GPU whose threads have few registers: at the 32 lanes these kernels
pin, ANV gives an Intel Xe1 thread 128 of them. The short builds do the default
ones' arithmetic and are held to the CPU reference within its bound
(`attn_decode_builds_match_their_emulation`); their output was bit-identical to
the default ones' on an Arc A750 under ANV, which no test requires. At head dim
256 the short loop still advances by pairs of keys, because the tail loop that
takes an odd last key keeps the driver from fusing its two dots and the main
loop does not.

On that A750, where a build spills decides whether this helps, not how much.
Compiled by Mesa 26.3.3 ANV (`INTEL_DEBUG=cs` on an Arc A750), the two-head
build at head dim 128 spills inside its Q·K loop (32 spills and 156 fills in
all, 55 fills in that loop), and the short one nowhere. The head-dim-256 builds
that decode replays spill 4:5 (4:6 with a window), none of it in the Q·K loop:
the short loop has nothing to remove there and is 8 to 13% more instructions per
key (ANV's listing of the loop, `sync` left out, over the keys one trip scores;
8% without a window, 13% with one), and gemma-3 decodes at 0.93 to 0.96 of its
speed. A per-kernel profile at depth 4096 (commit `8c92028a` on the
contributor's fork (pull request 194), not in this repository, 2026-12-26, 32
tokens, `INFR_PROF_OPS=1` with `INFR_SEAM_REPLAY=0`, order off, short, short,
off, one repetition each; the 1-minute load was 2.75 at the start, above the
limit of 1) puts gemma-3-1b's loss in the windowed layers: 58.7 and 58.2 us a
dispatch off against 85.2 and 85.2 us short (1.46 times slower), and 123.1 and
124.0 us off against 126.1 and 124.9 us short for the global ones (1.02 times
slower). Qwen3-0.6B's attention goes from 145.9 and 145.3 us to 93.9 and 93.7
us. All kernels other than `attn_decode` together take less in the short arm,
5.8 of 152 ms on Qwen3-0.6B and 5.5 of 218 ms on gemma-3-1b, spread over many
kernels, unexplained. Code size does not explain the loss in the windowed
layers. The likely reason, not tested, is that the short loop has the loads of
one key in flight instead of two, which a dispatch over few keys cannot hide
behind other threads. The one-head head-dim-128 build does not spill. With 4
heads a workgroup half the keys were not enough (147:568 to 69:244), so there is
no short build of it; `attn_split.decode_gqa_heads` is 2 by default, so a model
with 4 query heads to a kv head, such as Qwen3-8B, runs the two-head build
unless 4 is asked for.

Decode on that A750 (`tg64`, 2026-12-26, commit `8c92028a` on the branch
`measured/decode-short-pipeline` of the contributor's fork, not in this
repository; order off, short, short, off after a discarded warm-up of both, 6
repetitions (4 from depth 16384), the first dropped for both tools; mean of two
alternated runs an arm). llama.cpp is `5090ef2882aa`, run before and after each
cell:

| Model                | Head dim | Depth | llama.cpp t/s | Full loop t/s | Short loop t/s | short/full | full/llama.cpp | short/llama.cpp |
| -------------------- | -------- | ----- | ------------- | ------------- | -------------- | ---------- | -------------- | --------------- |
| Qwen3-0.6B Q4_K_M    | 128      | 0     | 174.85        | 210.08        | 242.69         | 1.155      | 1.201          | 1.388           |
| Qwen3-0.6B Q4_K_M    | 128      | 4096  | 128.69        | 128.59        | 158.05         | 1.229      | 0.999          | 1.228           |
| Qwen3-0.6B Q4_K_M    | 128      | 16384 | 71.12         | 59.26         | 79.53          | 1.342      | 0.833          | 1.118           |
| Qwen3-0.6B Q4_K_M    | 128      | 32768 | 45.48         | 33.33         | 44.90          | 1.347      | 0.733          | 0.987           |
| Qwen3-1.7B Q4_K_M    | 128      | 0     | 144.97        | 120.81        | 132.22         | 1.094      | 0.833          | 0.912           |
| Qwen3-1.7B Q4_K_M    | 128      | 4096  | 111.95        | 88.83         | 103.40         | 1.164      | 0.793          | 0.924           |
| Qwen3-1.7B Q4_K_M    | 128      | 16384 | 66.26         | 48.75         | 62.29          | 1.278      | 0.736          | 0.940           |
| Qwen3-1.7B Q4_K_M    | 128      | 32768 | 43.55         | 30.10         | 39.14          | 1.300      | 0.691          | 0.899           |
| Qwen3-8B Q4_K_M      | 128      | 0     | 49.64         | 44.99         | 47.73          | 1.061      | 0.906          | 0.962           |
| Qwen3-8B Q4_K_M      | 128      | 4096  | 41.00         | 33.13         | 37.09          | 1.120      | 0.808          | 0.905           |
| Qwen3-8B Q4_K_M      | 128      | 16384 | 26.89         | 19.16         | 23.73          | 1.238      | 0.713          | 0.882           |
| gemma-3-1b-it Q4_K_M | 256      | 0     | 116.68        | 155.17        | 148.63         | 0.958      | 1.330          | 1.274           |
| gemma-3-1b-it Q4_K_M | 256      | 4096  | 113.97        | 130.69        | 121.01         | 0.926      | 1.147          | 1.062           |
| gemma-3-1b-it Q4_K_M | 256      | 16384 | 107.47        | 111.85        | 103.79         | 0.928      | 1.041          | 0.966           |
| gemma-3-1b-it Q4_K_M | 256      | 32768 | 96.94         | 105.54        | 98.23          | 0.931      | 1.089          | 1.013           |

Qwen3-8B: at d16384 both arms ran at a 128-row prefill chunk with the submit
splitter off: pre-load placement logged a 0.54 GiB spill warning and pinned 128
rows against ANV's 90%-capped pre-load budget, while post-load measured room
kept all 2.29 GiB of f16 KV cache in VRAM with zero bytes spilled; d32768 was
not run (memory). The row `intel-xe1-discrete-decode-short-pipeline` turns
`hd128` on for the class, not only for that card: the output is the same bits,
and the spill comes from the 128 registers and the compiler the class shares. No
other discrete card has been timed.

The row is for discrete cards only: an integrated Xe1 has the same 128 registers
a thread, but was slower with the short loop at depth. Core i7-1355U, commit
`8de72ce62` (the head of pull request 194, not a commit on `main`), Mesa 26.3.1,
2026-12-26, under `gatr perf`, f16 KV, Q4_K_M, `tg64`;
`INFR_TUNE="attn_decode.short_pipeline=off|hd128" infr bench <model> --dev Vulkan0 -p 0 -n 64 -d <depth> --ctx <ctx> -r 2 --json`,
one warm-up discarded, arms in the order off, `hd128`, `hd128`, off, each the
mean of 2 repetitions; 1-minute load 0.00 to 0.93 at the cells' starts. The
context (`--ctx`) was 1024, 5120, 17408 and 33792 tokens at the four depths
(Qwen3-1.7B: 17408 and 33792 at its two). At depths 0 and 4096 the `hd128` arm
ran with
`INFR_TUNE="attn_decode.short_pipeline=hd128,attn_split.decode_gqa_heads=2"`.
llama.cpp was not run beside these.

| Model      | Depth | off t/s (two arms) | hd128 t/s (two arms) | hd128/off            |
| ---------- | ----- | ------------------ | -------------------- | -------------------- |
| Qwen3-0.6B | 0     | 45.65, 45.69       | 45.05, 45.01         | 0.986                |
| Qwen3-0.6B | 4096  | 22.47, 22.39       | 22.42, 22.44         | 1.000                |
| Qwen3-0.6B | 16384 | 8.97, 8.93         | 8.37, 8.38           | 0.936                |
| Qwen3-0.6B | 32768 | 4.36, 4.92         | 3.59, 3.58           | 0.773                |
| Qwen3-1.7B | 16384 | 6.70, 6.57         | 6.39, 6.27           | 0.954                |
| Qwen3-1.7B | 32768 | 4.15, not run      | 3.11, not run        | 0.749 (one arm each) |

The two off arms of Qwen3-0.6B at depth 32768 differ by 13%, so read the size of
that loss loosely; both `hd128` arms are below both. The added setting at depths
0 and 4096 is needed because the short build does not run at one head, which the
iGPU's ladder takes there: those two cells compare two heads short against one
head full. Qwen3-1.7B was not measured at those two depths. Why the integrated
part loses is not explained ([open](backlog/xe-anv-register-spills.md)).

`attn_split.decode_gqa_heads` (`auto`, 1, 2, 4, or a ladder) is how many query
heads of one KV group a workgroup of the decode split-K attention
(`attn_decode`) takes. At 1 each workgroup takes one head and one chunk of keys,
so the heads that share a KV head each load that chunk's K and V rows; at 2 or 4
(the `attn_decode_g2` and `attn_decode_g4` builds) each K and V row a workgroup
loads serves that many heads. It applies at head dim 128 without a sliding
window, where those builds exist; other layers take 1, and a layer whose heads
per KV head the value does not divide takes the largest of 2 and 1 that does.
Each head's arithmetic is that of 1, and both are held to the CPU reference
within its bound. It pays where a layer's K/V no longer fits the device's
last-level cache: on the RX 7900 XTX, Qwen3-8B decode at depth 32768 is 24.3%
faster at 2 than at 1, on the Raphael iGPU Qwen3-1.7B at depth 8192 is 7.0%
faster, on integrated Intel Xe1 Qwen3-0.6B is 11% to 43% faster at depths 16384
to 32768, and on the NVIDIA MX550 Qwen3-0.6B at depth 4096 is 3.5% faster
([`perf/vulkan-long-context.md`](perf/vulkan-long-context.md)). Default: `2` (a
cross-tier win across discrete AMD RDNA3, integrated AMD RDNA2, integrated Intel
Xe1, and NVIDIA MX550). `auto` selects the built-in ladder `1@0;2@1;4@4` over
the layer's K and V bytes together (`kv_len · nkv · hd · element size · 2`)
against `device.llc_bytes`: one head while the K/V fits the cache, two from one
cache's worth, four from four (two query heads a KV head clamp the top step to
2; an unknown cache figure keeps 1). An explicit `auto`, fixed value, or ladder
in the tuning file, config, `INFR_TUNE` or `--set` replaces the default.
Built-in ladder rows override the default where measured: `auto` (`1@0;2@1;4@4`)
on the RX 7900 XTX under Mesa RADV (`radv-rx7900xtx-decode-gqa-ladder`),
`"2@0;4@4"` on the RX 9060 XT under RADV (`radv-rx9060xt-decode-gqa-ladder`),
and `"1@0;2@1"` on integrated Intel Xe1 under Mesa ANV
(`intel-xe-lp-anv-integrated-decode-gqa-ladder`) and on the NVIDIA MX550
(`nvidia-mx550-decode-gqa-ladder`), taking `1` while the layer fits cache and
`2` past it, without `auto`'s `4@4` step, which loses on those two devices.

`attn_split.rows_x` (`false` or `true`, default `false`) switches static small-m
(`rows > 1`) split-K attention pass 1 (`attn_partial.comp`) to the row-major
`-DROWS_X` grid `(rows * group, n_chunks, nkv)` (where `group = nh / nkv`),
decoding `(row, head)` from `gl_WorkGroupID.x`, `chunk` from `gl_WorkGroupID.y`,
and `kvh` from `gl_WorkGroupID.z`. Every reader of one `(kvh, chunk)` K/V slice
runs consecutively along `x` for L2 reuse. Single-row decode (`rows == 1`),
`attn_decode`, and `attn_mrows` are untouched. Output is bit-identical to the
default grid (`attn_partial_rows_x_matches_bitwise`). On the RX 7900 XTX under
RADV (`perf/devices/rx7900xtx-radv.md` at `f65ba697`), results are mixed
(`+1.8%` to `+6.6%` on Qwen3-8B `pp2`/`pp4@d32768`, `-5.7%` on Qwen3-30B-A3B
`pp4@d32768`, `-3.3%` on Qwen3-0.6B `pp4@d16384`), so the generic default stays
`false`. On integrated AMD RDNA2 under RADV (Raphael iGPU,
`perf/devices/raphael-radv-ddr5-6000-64gb.md`), it wins all 4 measured cells by
`+4.9%` to `+30.0%` (Qwen3-0.6B `pp2`/`pp4`/`pp8@d4096` and `pp4@d16384`), so
the built-in row `radv-rdna2-integrated-attn-split-rows-x` enables it there. On
the NVIDIA MX550 (`perf/devices/mx550.md`), it wins all 5 measured cells by
`+8.3%` to `+24.3%` (`gemma-3-1b-it` `pp4`/`pp8`/`pp16@d16384` and
`Qwen3.5-0.8B` `pp4`/`pp8@d8192`), so the built-in row
`nvidia-mx550-attn-split-rows-x` enables it there. On integrated Intel Xe1 under
Mesa ANV (`perf/devices/xe1-anv.md`), it stays `false`: with
`attn_mrows.min_rows = 4` it lifted `hd = 128` `pp2` by `+10.4%` to `+19.2%`
(`Qwen3-0.6B` `pp2@d8192`/`d16384`, `Ternary-Bonsai-1.7B` `pp2@d8192`) while
regressing `hd = 256` `gemma-3-1b-it` `pp4`/`pp8@d16384` by `-2.4%` to `-2.7%`;
once `intel-xe-lp-anv-integrated-attn-depth-short` lowers `attn_mrows.min_rows`
to `2` with `subgroup = 16`, `attn_mrows` beats `attn_partial` + `rows_x` by
`+27.7%` to `+37.0%` on `hd <= 128` `pp2` and leaves deep `attn_partial` mainly
serving `hd = 256`.

## Subgroup width and rows of a `params.glsl` kernel

A kernel whose source includes `shaders/params.glsl` takes its subgroup width
(`P_SG`) and, if it reads them, its rows per workgroup (`P_ROWS`) as
specialization constants: one SPIR-V module serves every value, the workgroup is
exactly one subgroup of `P_SG` invocations, pinned to that width with full
subgroups, and nothing is emulated or built per width. The dense subgroup decode
GEMV (`native_gemv_sg.comp`, Q6_K projections) is the one kernel converted so
far.

`gemv_sg.width` (`8`, `16`, `32`, `64`) picks its width. Left alone it is the
width `device.sg_pref` resolves to, except on a wave64-only device (or under
`kernels.vulkan.force_wave64`), where it is `64`: this kernel runs the whole
wave natively there, while every other kernel keeps the `wave64.glsl` emulation.
There `32` is still accepted and runs the emulation; `8` and `16` are not. On
any other device the width must be in the device's subgroup range. A width the
device cannot pin is refused when the backend opens, naming `gemv_sg.width`; a
built-in table row that asks for one is dropped with a warning. A device whose
compute stage cannot require a subgroup size is refused as one without size
control, unless it has only one width, 32 or 64: it is accepted and no size is
required there (`requiredSubgroupSizeStages` lists all 8 stages on the MX550
under NVIDIA 620.85.02, and COMPUTE, TASK and MESH on the Xe1 under Mesa
26.3.1).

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
that driver is open ([`subgroup-gemv-widths`](backlog/subgroup-gemv-widths.md)).
Off RADV, neither reading of the sums matches bit for bit (AMD's Windows driver
matches the fused one at width 64 on one of two shapes); the fused one is the
closer on the Xe1 and the MX550.

**No conversion costs speed.** At the values a device runs today, the converted
kernel must be no slower than the build it replaces. If it is slower, the kernel
keeps its `-D` builds for those values, still from the one shader source, and
the specialized module serves only the other widths. Cleaner code is not
evidence for making a conversion the default.

To show it, for each driver:

1. **Machine code first.** A driver on which the old and new builds compile to
   identical code needs no timing (see "Comparing machine code" below).
2. Otherwise, or where the driver has no way to dump it, time both builds
   alternated under `gatr perf` on that device and driver, at both ends of the
   context range where the route is reached there. "No slower" means the medians
   differ by less than the run-to-run spread of the same binary against itself.
   A default that changes on the wave64 path is timed there too: on a card that
   can pin both 32 and 64, `INFR_FORCE_WAVE64=1` takes that path.
3. Show that the kernel ran: `RUST_LOG=infr_vulkan::kernels=debug` prints
   `kernel built: <name>` for every pipeline built.

A driver nobody could check is named in the plan as unchecked.

**Comparing machine code.** Both modules must be built as pipelines in one
process: a test in `spec_tests.rs`, `#[ignore]`d and removed afterwards, that
calls `ops::try_make_compute_kernel` with a null `vk::PipelineCache` twice per
value, once on the old module (read from the old commit's build,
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

**Converting the next kernel.** This fits a kernel whose workgroup is one
subgroup. A workgroup of several (`native_mmv_mrow`, `native_gemv_mrow`,
`native_gemv_id`, softmax, `native_mmv_mw`) waits for a subgroups-per-workgroup
constant, which the first of those slices adds to `params.glsl`, `spec.rs` and
`spec_tests`.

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
9. Update `docs/config.md`, `infr.example.toml` and `CHANGELOG.md`.
10. Show the defaults are the old kernel. Freeze the constants with
    `spirv-opt --set-spec-const-default-value "1010:<width> 1014:<rows>" --freeze-spec-const --fold-spec-const-op-composite --unify-const -O --unify-const --canonicalize-ids`,
    do the same to the old `-D` build (which has `W64` to freeze), and diff the
    two disassemblies: only the `WorkgroupSize` constant, the literal
    `LocalSize` it overrides, the order of constants and the numbering of types
    should differ. Then show the conversion costs no speed, as under "No
    conversion costs speed" above.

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

## Ladder values

A tuning parameter may take a **ladder**: steps chosen by how far a measured
axis has grown. The value is `value@threshold;value@threshold;…`, e.g.
`1@0;2@1;4@4` — the value in force once the axis has reached the threshold times
the parameter's unit. The first threshold is 0 (below every later one),
thresholds ascend, and a threshold is a decimal with up to three places
(`2@1.5`). Steps are separated by `;`, not `,`, because the tuning lists
(`INFR_TUNE`, `--set kernels.vulkan.tune=<list>`) already split their entries on
commas; the single-value form `--set kernels.vulkan.tune.<param>=<value>` takes
its value verbatim. `auto` selects the parameter's built-in ladder; a fixed
number is one value at every size. A ladder is a string value, so it round-trips
through a table row, the tuning file, `INFR_TUNE` and `--set`, and the tuning
hash sees its canonical spelling.

For `attn_split.decode_gqa_heads` the axis is the layer's K/V bytes divided by
`device.llc_bytes`, so the same ladder over another card reads:

```
INFR_TUNE=attn_split.decode_gqa_heads='1@0;2@0.5;4@2' \
  infr bench --dev Vulkan0 Qwen3-8B-Q6_K.gguf -p 0 -n 64 -d 32768 -r 3
```

which takes 1 while the K/V is under half a cache, 2 from half to two caches,
and 4 past two. A device row can carry its own ladder the same way
(`params = { "attn_split.decode_gqa_heads" = "1@0;2@1;4@4" }`).

The mechanism (`crates/infr-vulkan/src/tuning/ladder.rs`) is generic: a consumer
supplies the measured scalar and the unit its thresholds are counted in, so the
same value form can size a choice by cache ratio, by depth in tokens, or by a
model's size. `attn_split.decode_gqa_heads` is the first adopter. The next
natural one is `attn_nc_fa.gqa_heads`: the prefill recorder already knows the
prefix length and the layer's dims, so it can evaluate a ladder over the
prefix's K/V bytes against the same figure (a static forward, so no replay tape
to re-record). The decode chunk (`attn_split.decode_min_chunk`), the prefill
flash tile and the GEMM split-K picks can follow the same way; a parameter that
adopts it names its axis and unit in its `rule` and `doc`.

The packed int8 dot is a **config capability mask**, not a tuning parameter:
`kernels.vulkan.i8_dot` (`INFR_I8_DOT`), like `kernels.vulkan.coopmat` and
`kernels.vulkan.f16`. `caps.i8_dot` requires hardware-accelerated 4x8 signed
packed int8 dot (`integerDotProduct4x8BitPackedSignedAccelerated`), so
software-emulated integer dot paths are treated as unavailable (`i8dot:n` in the
banner). Off, the probe leaves the integer dot feature off the device (and the
`VK_KHR_shader_integer_dot_product` extension too, where the driver lists it: on
Vulkan 1.3 or later the feature is core and the extension string is not needed),
so the backend runs what a device without the dot runs; the banner shows
`i8dot:y(off)` there. Turning one int8 route off without simulating a device is
each route's own parameter: `gemm.mmq`, `mmv_mrow.enabled`, `moe.int8_experts`,
`mmv_decode.enabled` and `mmv_mw.decode_int8@dtype`.

`device.llc_bytes` is the GPU's last-level cache size in bytes, for the kernel
choices that size their work by it; 0 means not known. On an RDNA2 or later
discrete AMD card that is the Infinity Cache. Elsewhere the sweep below finds
whatever level the GPU's reads fall from last: on the Raphael iGPU a level below
1 MiB, on integrated Intel Xe1 (RPL-U, Mesa ANV) a ~29 MiB roll-off across its
L3 and shared CPU LLC, and on the NVIDIA MX550 (TU117) a ~1.2–1.4 MiB knee for
its 1 MiB L2. The cache-aware decode ladder reads it:
`attn_split.decode_gqa_heads`'s `auto` (or custom ladder) value compares a
layer's K/V bytes against it, and a decode forward settles it before recording
when `auto` or a ladder is selected (`docs/perf/vulkan-decode.md`, "Cache-aware
decode grouping"); `infr tune show` reads it too. It comes from the first of:

1. a setting: `INFR_TUNE=device.llc_bytes=<bytes>`,
   `--set kernels.vulkan.tune.device.llc_bytes=<bytes>` or
   `[kernels.vulkan.tune]` (0 says not known and turns the measurement off);
2. a device row holding the card's published figure: the RX 7900 XTX's 96 MiB
   and the RX 9060 XT's 32 MiB, under the AMD Windows driver and RADV, from
   AMD's product specifications (each row cites its page);
3. a measurement: a read-bandwidth sweep over buffers from 64 KiB to 1 GiB (or
   less: a fifth of the largest device-local heap, the device's largest storage
   buffer and allocation, and a quarter of the device memory free to the process
   after `kernels.vulkan.max_vram`, so a `<= 4 GiB` discrete GPU leaves 20% idle
   headroom for OS/driver VRAM reserves and still completes a full cached
   sweep), four sizes to a doubling, each read until 256 MiB have gone by, the
   fastest of three reads counting. The figure is the size where the rate
   crosses halfway from the last cache level's to the memory's; 0 when the rates
   show no such drop inside the sweep. A sweep whose buffer does not land in
   device-local memory is refused (0 for that process).

A setting or row resolves when the device opens, with every other parameter. The
measurement does not: it is settled the first time something reads the figure,
so opening a device costs nothing for it. `infr tune show` reads it, and so does
a decode forward of a graph with a one-row attention when
`attn_split.decode_gqa_heads` is `auto` or a ladder: the grouped ladder is
chosen from it, so the first such forward (the adapter's
`settle_llc_for_decode`) settles it before recording, running the sweep then
when no figure is kept yet. `infr devices` prints a row, a setting or the kept
figure without settling. A figure is kept in
`~/.cache/infr/vk-llc-<vendor>-<device>-<name-hash>.bin` (beside the pipeline
cache, keyed by the driver version and the device name) only when the sweep
found a positive drop and read up to its fixed limits, the ones that do not move
with load: a sweep the free memory cut short, or one that found no drop, holds
for that process only, and the next process to read the figure measures again.
Once a figure is kept, a later read takes it from there until a new driver
version, or until the file is deleted, which measures again.
`kernels.vulkan.pipeline_cache_disk = false` (`INFR_PIPELINE_CACHE=0`) turns the
file off too: every process that reads the figure then sweeps.

**Considered and declined (2026-12-02, `3bef0ce8`):** Reading the kept figure
while writing nothing was considered and not done, to keep the switch's meaning
(no cache file touched) whole.

`infr tune show` prints the figure and where it came from: the row, the setting,
or `default; measured by the bandwidth sweep` with the file it is kept in (or,
when that run measured it, the knee and the two rates). `infr devices` prints it
without opening the device, from a setting, a row or the kept file, and says
`not measured yet` otherwise, or `not known: the tuning does not resolve (…)`
when the tuning file does. It resolves the tuning per device as an open does: a
conflicting tuning-file row and an unmatched `disable` id are a property of the
file and the config, so it warns about each once for the whole listing, and a
dropped row value or a contributed row in use once per device, where it applies.
The listing reads the subgroup range as the properties report it, where an open
takes it only with the subgroup-size-control feature enabled, and leaves
`matrix_units` false and `wave64` at the forced setting, which no row can match
on. No built-in row that sets the figure matches on the subgroup range
(`llc::tests::rows_giving_the_figure_match_only_on_listed_facts`), so the listed
figure is exact for them; a user tuning file's row that does could list another
figure than an open settles. Any code that reads `VulkanBackend::llc` must read
it after open or before or between forwards, never with segments in flight (the
sweep submits its own command buffers and may block every other reader for up to
about a second; its segments and a forward's also add to one backend-wide
GPU-time counter that the submit splitter and the sweep both read as a
difference, so each would be charged for the other), and settle it before
recording, as the adapter's `settle_llc_for_decode` does for the decode ladder.
To measure a card that has a row, bypass the row
(`--set kernels.vulkan.tuning.disable=<row id>`). The tuning hash leaves the
measured figure out (see above). The sweep reads the whole device's cache while
nothing else runs, so on a card shared with other work the cache a model can
count on is smaller; a fixed value is the override for that. A GPU cache is
shared by every compute unit and whatever else runs, so a fits-in-cache test is
a threshold, not a guarantee.

The sweep on the 9950X3D PC, moved here on 2026-12-15 from its Mesa RADV device
pages:

RX 7900 XTX (`perf/devices/rx7900xtx-radv.md`). Measured 2026-12-02 with the
rows bypassed (`llc::tests::llc_sweep`), Mesa RADV 26.3.1 (commit `96b75260`).

- Knee at 100.26 MiB; the row is the published 96 MiB, and the AMD Windows
  driver's sweep read 98.7 to 100.5 MiB, so the three agree within the step.
- 3399 GB/s in cache against 846 GB/s from memory.
- 57 sizes from 0.06 to 1024 MiB in 0.07 s.
- The knee sits between two steps of the sweep (90.5 and 107.6 MiB), so a step
  finer than four to a doubling would place it closer.

Raphael iGPU (`perf/devices/raphael-radv-ddr5-6000-64gb.md`). Measured
2026-12-02; Mesa RADV, driver version not stated in the source.

- `device.llc_bytes`: 463,621 bytes.
- Knee at 0.44 MiB.
- 198 GB/s in cache against 64 GB/s from memory.
- 57 sizes from 0.06 to 1024 MiB in 0.90 s.
- The same two-step shape was seen under RADV (`9982284a`); the figures in the
  next bullet are the AMD Windows driver's.
- Under the AMD Windows driver, not RADV (2026-12-02): six runs 0.33 to 0.41
  MiB; the knee moves within its shallow step between 0.25 and 0.6 MiB
  (`3bef0ce8`). Two-step curve: about 190 GB/s up to 0.25 MiB, then about 85 to
  90 GB/s from 0.7 to 1.4 MiB, then 63 GB/s from 2.8 MiB. The knee rule takes
  the first drop.

The sweeps under the AMD Windows driver: RX 7900 XTX, five runs: knee 99.90,
99.46, 99.84, 98.67, 100.50 MiB, 3326 to 3359 GB/s in cache against 839 to 851
from memory, 0.08 to 0.47 s a sweep. Raphael iGPU, six runs: 0.41, 0.40, 0.33,
0.38, 0.40, 0.40 MiB, 192 to 193 against 63 GB/s, 0.93 to 0.97 s.

`gemm.mmq` (default `true`) is the non-coopmat tier's dense dp4a prefill GEMM
(the `native_gemm_mmq_*` tile, `NcGemm::Mmq`) and the coopmat tier's Q4_K
`matmul_mmq_q4k` arm. Off, a `Linear` the non-coopmat tier would give that tile
takes `gemm.kq_fma` where its plan covers the shape, else the fma warptile or
the scalar GEMV; the coopmat tier's Q4_K `Linear` keeps `native_warp_gemm`.
`kernels.vulkan.mmq_fallback` (`INFR_MMQ_FALLBACK=0`) turns the whole
non-coopmat tier off.

`gemm.mmq_lo@<format>` decides, per weight format, whether the non-coopmat
tier's int8 prefill GEMMs (the dense `mmq` tiles and the dp4a K-quant GEMM) run
on two int8 codes per activation: the quantizer also writes a second code for
what the first leaves, and the GEMMs dot both, for about 16-bit activation
precision at the cost of a second int8 dot. The formats are the 18 `MMQ_DTYPES`
(`MOE_MMQ_DTYPES`): `q4_k`, `q6_k`, `q2_k`, `q3_k`, `q5_k`, `q8_0`, `q4_0`,
`q5_0`, `q4_1`, `q5_1`, `iq4_nl`, `iq4_xs`, `iq2_s`, `iq3_s`, `mxfp4`, `nvfp4`,
`q2_0` and `pq2_0`. A format with a `-DACT_LO` build reads both codes in one
dispatch; any other format without a block-sum term runs its plain GEMM once per
code. Default: off for all 18 formats, since one code is faster, except on an
integrated Intel Xe1 GPU (Xe-LP and Xe-LPG) under Mesa ANV, where
`intel-xe-lp-anv-integrated-mmq-lo` turns it on (`gemm.mmq_lo = true`) because
one code fails gemma-3's Int8 row there (`CHANGELOG.md`), and
`intel-xe-lp-anv-integrated-mmq-lo-q2-off` turns `gemm.mmq_lo@q2_0` and
`gemm.mmq_lo@pq2_0` back off (`+41.6%` to `+50.5%` on Bonsai `Q2_0`/`PQ2_0`
`pp512`, with both `gpu_seam_tolerance_bonsai2` and
`gpu_seam_tolerance_bonsai2_pq2_0` passing single-code); and on a discrete Intel
Xe1 GPU under Mesa ANV, where `intel-xe1-discrete-gemm-mmq-lo` turns it on for
the 16 formats other than `@q2_0` and `@pq2_0`, leaving those two off because
both pass their gates on one code there and two codes cost speed. The row costs
speed; its reason is accuracy: the deep Qwen3 test
([`testing/gpu-tolerance.md`](testing/gpu-tolerance.md), "Two int8 codes per
activation"). Unqualified `INFR_TUNE=gemm.mmq_lo=false` or `=true` sets all 18
formats; a qualified key such as `gemm.mmq_lo@q2_0=true` overrides one format.
Cooperative-matrix devices, the decode GEMVs and the routed experts' GEMMs do
not read it. `intel-xe1-discrete-gemm-mmq-lo` matches every discrete Xe1 card
under Mesa ANV, like its sibling rows `intel-xe1-discrete-no-dp4a-kq` and
`intel-xe1-discrete-gemm-mmq-wide`; among the discrete cards only the Arc A750
was measured, and a figure from an A770, A580 or A380 is welcome. The accuracy
and the prefill cost measured are in
[`testing/gpu-tolerance.md`](testing/gpu-tolerance.md), "Two int8 codes per
activation", and the row `intel-xe1-discrete-gemm-mmq-lo` in `table.toml`.

Outside Q4_K_M, `gemm.dp4a_kq=false` acts only on Q4_K, Q5_K and Q6_K; the other
formats were on the mmq tile already and mostly pay for the second code (Q8_0
also takes the wide 128x64 two-code tile on the rows, so its figures are not the
fused tile alone), and the seven without a `native_gemm_mmq_lo_spv` build
(`Q2_K`, `Q3_K`, `IQ4_NL`, `IQ2_S`, `IQ3_S`, `MXFP4`, `NVFP4`) run the whole
GEMM twice; Q4_0 and IQ4_XS have fused builds now
([`testing/gpu-tolerance.md`](testing/gpu-tolerance.md)). Measured on the A750,
previous defaults A against the rows, with fused build C where one exists, and
llama.cpp (order A B C C B A with llama.cpp before and after, after a discarded
`-r 1` warm-up; A ran base binary 64c810e43 with
`INFR_TUNE=gemm.dp4a_kq=true,gemm.mmq_wide=off,gemm.mmq_lo=false`, B base
default rows, C fused): Qwen3-0.6B `Q4_0` `pp512@d0` A 8,017.09, B 4,800.06, C
6,430.49 and llama.cpp 9,055.74 t/s (C/B 1.340x, C/A 0.802x; llama.cpp's mean is
about 2% low from dips inside its counted repetitions: its two counted-run
medians are 9,260 and 9,249, and 24 of 160 counted repetitions are more than 3%
under them, the lowest at 7,281; attempt 1's after run measured 9,266 and #202's
price run 9,273; infr runs flat, so C's t/s and its table ratio stand),
`pp2048@d0` A 6,451.68, B 4,087.57, C 5,343.39, llama.cpp 6,772.93 (C/B 1.307x,
C/A 0.828x), `pp512@d16384` A 820.41, B 792.60, C 812.58, llama.cpp 941.71
(1.025x, 0.991x), `pp512@d32768` A 390.32, B 367.95, C 375.97, llama.cpp 495.95
(1.022x, 0.963x). `IQ4_XS` `pp512@d0` A 7,638.65, B 4,549.22, C 6,061.00,
llama.cpp 6,139.46 (C/B 1.332x, C/A 0.794x), `pp2048@d0` A 6,192.62, B 3,913.86,
C 5,091.47, llama.cpp 5,011.33 (1.301x, 0.822x), `pp512@d16384` A 819.44, B
781.51, C 797.14, llama.cpp 889.91 (1.020x, 0.973x), `pp512@d32768` A 385.56, B
374.02, C 372.58, llama.cpp 481.35 (0.996x, 0.966x; level, two-pass rounds 376.6
and 371.4, fused 372.6 and 372.5); llama.cpp's `pp512@d0` mean 6,139.46 is also
about 2% low (its counted-run medians are 6,267 and 6,263, and 24 of 160 counted
repetitions are more than 3% under them), so 0.987 is about 0.967 against the
median; the mean and the table ratio stand as logged. Q4_0's Run 4 fused build
is `4e794b7c2` (a commit on the contributor's fork, not in this repo); Run 5 and
IQ4_XS used `ae6d2411d` (a commit on the contributor's fork, not in this repo);
base `64c810e43`. The `Q8_0` and `Q4_K_M` figures are Run 3's (build
`6d0264b2d`, order A D D A, with A = previous defaults and D = the rows): `Q8_0`
(fused wide tile) 0.9372x, 1.0087x and 1.0039x D/A; `Q4_K_M` at
`pp32@d0`/`pp64@d0` 0.8313x/0.8434x on Qwen3-0.6B and 0.8368x/0.8370x on
Qwen3-1.7B. The four `Q4_K_M` repeated cells count the last 20 of `-r 40`,
leaving out llama.cpp's slow first repetitions; the `Q8_0` cells count every
repetition except the first. Run 4 ran `-r 41/21/9` (40, 20 and 8 counted, first
dropped), with `pp512@d0` and `pp512@d16384` repeated at `-r 81/17` (80/16
counted), halves within 2%, load 0.92 to 2.79 over the counted attempts,
2026-12-27 23:16:04 to 23:28:46 UTC. Run 5 ran `-r 41/21/9/9` (40, 20, 8 and 8
counted), `IQ4_XS` `pp512@d0` repeated at `-r 81` (80 counted), halves within
2%, load 0.77 to 2.43 over the counted attempts, 2026-12-28 00:51:08 to 01:19:51
UTC. infr's reps did not pause at depth in Run 4 or Run 5 (no `--rep-pause-ms`),
so the depth cells' ratios to llama.cpp compare a warm infr with a cold
llama.cpp; those ratios are in the table of
[`perf/devices/arc-a750-anv.md`](perf/devices/arc-a750-anv.md). The Raphael iGPU
under RADV was timed too (2026-12-28, Mesa RADV 26.3.3, build `c484bafc7`, the
head of pull request 206 and a commit on the contributor's fork, not in this
repo, against `main` at `357517f72`): Qwen3-0.6B
`infr bench <model> -p 512 -n 0` with `INFR_TUNE=gemm.mmq_lo=true`, under
`gatr perf`, order two passes, fused, fused, two passes, 5 reps, spread at most
0.2%, with the 1-minute load decaying from 8.4 to 2.3, so the figures are rough.
Two passes to fused: `Q4_0` 360.4 to 420.0 t/s, `IQ4_XS` 339.2 to 401.0 t/s. One
code runs 632.5 and 602.7 t/s, and the Raphael runs one code by default, so the
fused build is a gain there only with `gemm.mmq_lo` on, at about 0.66x of one
code. `INFR_TUNE=gemm.mmq_lo@q4_0=false` (or `gemm.mmq_lo@iq4_xs=false`) keeps
that format on one code; plain `gemm.mmq_lo=false` also takes Q4_K_M to one
code, which failed the deep Qwen3 test. An integrated Intel Xe1 (Mesa ANV
26.3.1, two codes by default) was timed too (2026-12-28): Qwen3-0.6B
`infr bench <model> -p 512 -n 0 -r 10` with an empty `--config` file, first
three reps of each run dropped, `544593e7f` (A) against `56a4c56ba` (B), three
rounds of A B B A per model, under `gatr perf`, 1-minute load 0.99 at the start.
`Q4_0` 724.8 to 959.5 t/s (1.324x), `IQ4_XS` 667.4 to 886.5 t/s (1.328x). The
figures span every change between the two commits, not the fused tile alone. No
tolerance gate runs a Q4_0 or IQ4_XS model in this repository.

`gemm.dp4a_kq` and `gemm.dp4a_kq_min_rows` control the non-coopmat tier's Q4_K,
Q5_K and Q6_K prefill GEMMs on the register-blocked int8-dot GEMM
(`native_gemm_dp4a_kq`) wherever its shape contract holds and
`m > gemm.dp4a_kq_min_rows` (`1..=4096`, default `64`); at or below that row
floor, or with `gemm.dp4a_kq = false`, they take the per-dtype
`native_gemm_mmq_*` tile instead, on one int8 code or on two (`gemm.mmq_lo`)
alike. Default: `gemm.dp4a_kq = true` (except on Intel Xe1 under Mesa ANV via
`intel-xe-lp-anv-integrated-no-dp4a-kq` and `intel-xe1-discrete-no-dp4a-kq`, and
on the NVIDIA MX550 via `nvidia-mx550-no-dp4a-kq`, where table rows turn it off)
and `gemm.dp4a_kq_min_rows = 64`. `INFR_TUNE=gemm.dp4a_kq=false` turns it off
everywhere; it has no older spelling. The floor of 64 was measured on Qwen3
only: pp64 139.3 t/s on the dp4a GEMM against 145.3 on the mmq tile, pp80 162.6
against 93.8.

`gemm_warp.bm32_max_m`, `gemm_warp.bm16_max_m`, `gemm_warp.wide_min_grid`,
`gemm_warp.wide_tile`, and `gemm_warp.direct_a` control tile selection for the
cooperative-matrix warp prefill GEMM (`native_gemm_warp`):

- `gemm_warp.bm32_max_m` (`0..=256`, default `24`) is the max token rows `m`
  selecting the `BM=32` tile over `BM=64` (`0` disables `BM=32`).
- `gemm_warp.bm16_max_m` (`0..=256`, default `16`) is the max token rows `m`
  selecting the `BM=16` tile over `BM=32` within the `BM=32` band (`0` disables
  `BM=16`).
- `gemm_warp.wide_min_grid` (`0..=65536`, default `128`) is the minimum `BN=256`
  tile grid count before taking the wide `BN=256` tile instead of narrow
  `BN=128`.
- `gemm_warp.wide_tile` (default `false`) enables the wide `BN=256` `A_GLOBAL`
  tile when its grid reaches `gemm_warp.wide_min_grid`.
- `gemm_warp.direct_a` (default `false`) fuses the `store_f16` pass into the
  warp GEMM by reading f32 activations directly and casting to f16 in shared
  memory.

The `Q4_K` wide `BN=256` `A_GLOBAL` build, the tile `gemm_warp.wide_tile` turns
on, is compiled with `-DBK64W` (a double K stage, half the barriers). It was
+14% on Qwen3.5-4B-UD-Q4_K_XL's wide prefill GEMMs (pp512 3811 to 4330 t/s, RX
7900 XTX, 3 reps, `51a35c81`, 2026-07-07). With it in the `Q5_K`, `Q6_K` and
`Q8_0` builds too, the same prompt was slower (4000 against 4330 t/s), so only
`Q4_K` has it.

`split_k.min_k` (`128..=65536`, default `1024`) and `split_k.max_splits`
(`1..=32`, default `8`) set the minimum input width `k` eligible for coopmat
prefill GEMM split-K and the maximum K split count (`1` disables split-K),
alongside `split_k.fixed_grid`, `split_k.fill_per_cu`, and
`split_k.scale_by_cu`.

The EXL3 trellis kernels (`exl3_dequant`, the trellis to the exact fp16 rotated
weight for the f16 GEMM, and `exl3_mmv`, the decode GEMV over the trellis; plan
31 S7d) take four parameters, and `exl3.native` chooses whether a model uses
them. The native path (plan 31 S7d-3) runs `exl3_mmv` for one row,
`exl3_mmv_mrow` (its multi-row build) for 2 to `EXL3_MROW_MAX` rows, and
`exl3_dequant` for more, followed by the multi-row f16 GEMV up to
`GEMV_MROW_M16_ROWS` rows and the f16 GEMM beyond; `exl3_dequant.tiles`,
`exl3_mmv.warps` and `exl3_mmv.split_k` are unmeasured and no row sets them,
while `exl3_mmv.fuse_had` is measured on four devices and enabled by a built-in
row where it wins:

- `exl3.native` (default `true` everywhere) keeps an EXL3 model's trellis packed
  in VRAM and runs it on those kernels, the rotations around each projection
  being graph ops. `false` dequantizes every weight to dense F16 at load, which
  takes `16 / bits` times the VRAM (a 3 bpw 0.6B model does not fit a 2 GiB card
  that way). Both routes are held to one tolerance row. Native is the default
  because it is closer to the f32 reference and is about 1.9 times smaller in
  VRAM for the Qwen3-0.6B test model (the projections about 5 times; the head
  and embedding stay F16). Its prefill is slower than the dense route on the Xe1
  and its decode at depth is faster. Measured at round 2 of S7d-3 (the
  provisioning-at-compile change of round 3 moves a one-time allocation only) on
  the Intel Xe1 (RPL-U, Mesa 26.3.1-arch1.3 ANV), Qwen3-0.6B EXL3 3.0 bpw (the
  dir model),
  `infr bench <model> --dev Vulkan0 <cell> --json --set kernels.vulkan.tune.exl3.native=true|false`,
  two ABBA blocks of `-r 2` per cell (native, dense, dense, native; four runs
  per arm), under `gatr perf` (load 0.95 at the start, 0.02 at the end); means
  with [min to max], `t/s`:

  | Cell                        | native (`t/s`)         | dense (`t/s`)          | native/dense |
  | --------------------------- | ---------------------- | ---------------------- | ------------ |
  | pp512 (`-p 512 -n 0`)       | 297.98 [297.25-298.75] | 380.26 [380.02-380.44] | 0.784        |
  | pp2048 (`-p 2048 -n 0`)     | 259.47 [259.18-259.75] | 319.27 [318.42-319.65] | 0.813        |
  | pp512 at d4096              | 166.55 [166.48-166.63] | 188.32 [188.21-188.39] | 0.884        |
  | pp512 at d16384 (ctx 17408) | 66.51 [66.42-66.59]    | 69.82 [69.81-69.85]    | 0.953        |
  | tg128 at d16384             | 6.86 [6.85-6.87]       | 6.75 [6.73-6.75]       | 1.017        |

  The gap narrows with depth as attention takes over the time. Where it goes,
  from `INFR_PROF_OPS=1` on the same device and model (`-p 512 -n 0 -r 1`, one
  profiled graph segment each; profiling slows the run, so these are shares, not
  `t/s`): native spends 70.6% of device time in `native_gemm_fma_f16` (29.99 ms,
  the dense route's 30.76 ms), 14.7% in `hadamard` (21 dispatches, 297 us each)
  and 7.6% in `exl3_dequant_t4` (11 dispatches, 294 us each); dense spends 91.4%
  in the GEMM. So the rotations cost about twice the dequantization, and the
  GEMM itself is not slower.

  **RX 7900 XTX** (2026-12-09, after `18d0cdb9`, so native prefill takes the f32
  fma GEMM; `Vulkan0`, Mesa 26.3.1-arch1.3 RADV NAVI31, the same model,
  `infr bench <model> <cell> -r 3 --ctx 20480 --json` with `INFR_TUNE` setting
  each arm, under `gatr perf`, the arms interleaved over two rounds; the best of
  the two rounds' means, `t/s`). The 1-minute load was 1.29 to 1.67: a desktop
  program held one CPU core throughout. `native coopmat` is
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
  dispatch count, estimated in `docs/internals/model-formats.md`, "Decode
  dispatch cost"), and its prefill pays the fma GEMM on top of the rotations:
  the fix costs 0.72x of the coopmat route at pp512, narrowing to 0.88x at
  d16384. Native stays the default on every Vulkan device and no tuning row
  turns `exl3.native` off (orchestrator, 2026-12-08), even where a card measures
  it slower; these are the figures the open work in
  [`exl3-native-speed`](backlog/exl3-native-speed.md) has to win back. Not
  measured: d32768 (skipped on the Xe1 for its time budget, as a d16384 cell
  already takes minutes per run on the iGPU; not run on the RX 7900 XTX), the RX
  9060 XT, and the MX550's dense arm (the dense model does not fit its 2 GiB).

- `exl3.prefill_coopmat` (default `false` everywhere) lets the native path's
  linear past `EXL3_MROW_MAX` rows take the f16 cooperative-matrix GEMM on a
  device that has it (`native_gemm_f16`, or `native_gemm_warp_f16_sk` split
  along k). The coopmat GEMM rounds the activations to f16 after the `suh`
  rotation, which spreads a first token's massive activation over every lane;
  off, the linear takes `native_gemm_fma_f16` (f32 activations, the same f16
  `W_hat`), the GEMM a device without f16 cooperative matrices already runs.
  With `kernels.vulkan.mmq_fallback` off, the non-coopmat tier is off too and
  these rows take the per-row GEMV instead, slower. It reaches only this linear:
  no other model's GEMM choice changes. On the RX 7900 XTX (Vulkan0, RADV) with
  it on, `gpu_seam_tolerance_exl3_qwen3` fails at prefill position 0 and with it
  off passes ([`internals/model-formats.md`](internals/model-formats.md), "On
  Vulkan"). Its cost in prefill speed on the RX 7900 XTX is the native coopmat
  column above (the fma route costs 0.72x of it at pp512, 0.88x at d16384); the
  RX 9060 XT is not measured here.
- `exl3_dequant.tiles` (`2`, `4` or `8`, default `4`) is the 16x16 trellis tiles
  per workgroup of `exl3_dequant`, one 32-lane fragment each, so 64, 128 or 256
  invocations (the `exl3_dequant_t{2,4,8}` builds).
- `exl3_mmv.warps` (`1`, `2` or `4`, default `2`) is the 16-column output strips
  per workgroup of the decode GEMV, one warp each: the `exl3_mmv_had_w{1,2,4}`
  builds when `exl3_mmv.fuse_had` folds the rotations in, the
  `exl3_mmv_w{1,2,4}` builds otherwise.
- `exl3_mmv.split_k` (`1..=16`, default `4`) is the most k ranges `exl3_mmv`
  cuts the input into, each its own workgroups; the count is clamped to the
  input's 16-row tiles. A fused projection's `exl3_reduce_had` sums the partial
  planes (with `1` it is the inverse rotation alone); when `exl3_mmv.fuse_had`
  is off or the rotations cannot fold in, `splitk_reduce` sums them and `1`
  writes the output directly with no reduce pass.
- `exl3_mmv.fuse_had` (default `false`; built-in row `radv-rdna3-exl3-fuse-had`
  sets `true` for discrete RDNA3 under Mesa RADV) folds a one-row EXL3
  projection's forward and inverse Hadamard rotations into `exl3_mmv_had_w*` and
  `exl3_reduce_had` (two dispatches instead of up to four, bit-identical). Off
  runs `hadamard`, `exl3_mmv_w*`, `splitk_reduce` (while `split_k > 1`) and
  `hadamard` separately.

  In the folded kernels each `exl3_mmv_had` workgroup rotates the 128-blocks of
  its k range itself, so every workgroup of a split repeats the same rotation
  (the price of no extra dispatch and no intermediate write). A range that is
  not a whole number of 128-blocks rotates the blocks it overlaps and reads only
  its own tiles, so any `exl3_mmv.split_k` stays bit-identical
  (`the_rotated_gemv_is_the_four_dispatches_bit_for_bit`). The blocks per
  shared-memory pass (`EXL3_HAD_CHUNK` in `exl3_mmv.comp`) is a fixed constant,
  not tuned.

  Recorded 2026-12-10, when `exl3_mmv.fuse_had` landed:

  **The fold loses on slow/bandwidth-bound GPUs and wins on RX 7900 XTX; gated
  behind `exl3_mmv.fuse_had` (done 2026-12-10).** First measured on office-infr
  with `gatr perf`, three builds interleaved (before, fix, fold, fold, fix,
  before) over two blocks, `-r 2` each, so four runs per arm per cell; 1-minute
  load 0.97 at the start, 0.20 at the end. Before is `17cf6224` (ahead of the
  faster Hadamard), fix is `47f6a28d` (the faster Hadamard and the wide-block
  fix), fold is `9a96868c` (plus the decode fold). Models: Qwen3-0.6B EXL3 3.0
  bpw and Ternary-Bonsai-2-2B PQ2_0 (prism-ml). Means, with [min to max], `t/s`:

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
  Raphael iGPU (`Vulkan1`, Mesa 26.3.1-arch1.3 RADV, 2 CUs) with the new switch
  `--set kernels.vulkan.tune.exl3_mmv.fuse_had=false|true`, `Qwen3-0.6B-exl3`
  (3.0 bpw), two ABBA blocks (`false, true, true, false` x 2 = 4 runs per arm
  per cell), `-r 3` each, under `gatr perf` (1-minute load 0.51 at the start,
  0.44 between the two devices, 0.31 at the end). Means, with [min to max],
  `t/s`:

  | Device                                     | Cell              | `fuse_had=false`          | `fuse_had=true`           | `true/false` |
  | ------------------------------------------ | ----------------- | ------------------------- | ------------------------- | ------------ |
  | RX 7900 XTX (`Vulkan0`, Mesa 26.3.1 RADV)  | EXL3 tg128        | 124.14 [123.99-124.23]    | 131.71 [131.69-131.75]    | 1.061        |
  | RX 7900 XTX                                | EXL3 tg128@d4096  | 117.14 [116.97-117.25]    | 123.83 [123.74-123.96]    | 1.057        |
  | RX 7900 XTX                                | EXL3 tg128@d16384 | 98.72 [98.55-98.87]       | 103.30 [103.21-103.40]    | 1.046        |
  | RX 7900 XTX                                | EXL3 pp512        | 8637.85 [8586.99-8699.95] | 8643.45 [8619.37-8684.88] | 1.001        |
  | Raphael iGPU (`Vulkan1`, Mesa 26.3.1 RADV) | EXL3 tg128        | 8.66 [8.66-8.67]          | 7.62 [7.61-7.62]          | 0.879        |
  | Raphael iGPU                               | EXL3 tg128@d4096  | 7.85 [7.85-7.86]          | 6.97 [6.97-6.97]          | 0.888        |

  The Xe1's Bonsai-2 ranges overlap and span about 1 `t/s`, so it shows nothing.
  The faster Hadamard's first version (`3c7658c2`) had cost Bonsai-2 decode
  (same protocol, `t/s`, means [min to max]: Xe1 8.75 [8.75-8.75] to 8.65
  [8.65-8.65], 0.989; MX550 7.07 [7.05-7.12] to 7.03 [7.02-7.04], 0.994; the
  ranges do not overlap). The decode profile (`INFR_PROF_OPS`,
  `INFR_SEAM_NO_REPLAY`) showed `hadamard` going from about 8.5 us to about 24
  us per dispatch on the Xe1, which is what the wide-block fix addresses; it is
  gone on the MX550 (1.000 above). Xe1 Bonsai-2 decode differs by about 1 `t/s`
  across sessions (8.75 and 8.71 in other runs against 7.7 in this table), so
  compare only within one run.

  `hadamard.comp`'s padding-workgroup guards are both tested
  (`hadamard_vulkan_is_the_cpu_bits`: the narrow build's by a shape of more
  chunks than a grid row holds, the wide build's, one block per workgroup, by
  70,001 blocks of 256).

  **Resolution (2026-12-10).** Added tuning parameter `exl3_mmv.fuse_had`
  (checked by `exl3_linear::fold_of`), default `false` so integrated and
  entry-discrete GPUs (Xe1 ANV, MX550, Raphael iGPU) keep the faster
  four-dispatch path, and added built-in row `radv-rdna3-exl3-fuse-had` setting
  `true` for discrete RDNA3 under RADV (`RX 7900 XTX`: +4.6 to +6.1% across all
  depths). Not measured: RDNA4 (RX 9060 XT), Windows drivers, Intel Arc, newer
  NVIDIA.

`moe.int8_experts` (default `true`) is the routed experts' batched and paged
int8 expert GEMMs (`matmul_mmq_experts` and `matmul_mmq_experts_paged`) past
`moe.small_m`, and also gates the resident small-batch `Q4_K` id-GEMV
(`native_mmv_id_multi`) for `rows > 1` (decode `rows == 1` and the paged
small-batch arm stay on the f32 id-GEMV), on a device with an accelerated int8
dot; off, every MoE prefill keeps the small-batch f32 expert path at any row
count. `native_mmv_id_multi`'s output rows per workgroup is fixed at
`NATIVE_MMV_IDM_NR = 2` for now (not a tuning parameter). The seam reads it
through `Backend::moe_experts_int8` and holds such a model's prefill chunk at
`MOE_SMALL_M_CHUNK_MAX_ROWS`, the rows that path was measured at, exactly as it
does for a device without the int8 dot (a full chunk through the path can hang
the GPU). `moe_mmq.*` only picks a tile inside the arms.

Recorded 2026-11-25, when the fix for the synthetic deepseek2 Q8_0 NaN landed:

The batched `MoeFfn` arms' expert GEMMs (`Recorder::matmul_mmq_experts` and
`matmul_mmq_experts_paged`, every `native_gemm_mmq_*` EXPERT_GRID build) cover
`n` in whole `MOE_EXPERT_GEMM_TILE_N` tiles (`tilesN = n / BN` in the shaders,
`expert_grid_x` on the host). An `n_ff_exp` of 32 got no workgroups and 96 lost
its last 32 columns, so the synthetic deepseek2 file with Q8_0 banks
(`n_ff_exp` 32) prefilled to NaN from the first chunk past `moe.small_m`. The
fix sends such a width to the small-m id-GEMV arm
(`infr_core::tensor::moe_expert_gemm_widths_ok`, read by both adapter arms),
makes `expert_grid_x_or_refuse` refuse it by name, and caps the model's Vulkan
prefill chunk at `MOE_SMALL_M_CHUNK_MAX_ROWS` through the placement pins
(`moe_small_m_chunk_cap`, read by `ubatch_rows`).

The pre-fix repro ran clean under `VK_LAYER_KHRONOS_validation` on the discrete
GPU: a zero-workgroup dispatch is legal and an uninitialised read is not
flagged. The debug build's `alloc_uninit` poison (0xFF, NaN as f32) is what made
the symptom a deterministic NaN.

Follow-up resolution (2026-12-25):

- `linear_native_id_multi`, `linear_native_id_multi_at`, and
  `linear_native_id_multi_paged` now tag `work_next` when `rows > 1`
  (`c05d5b86e`, verified by `gpu_seam_work_split_moe_id_multi`), so small-m MoE
  chunks obey the work-bounded submit splitter instead of relying only on
  `MOE_SMALL_M_CHUNK_MAX_ROWS`.
- **Declined:** per-load `min()` and per-store tail-tile guards in the 17
  `EXPERT_GRID` `native_gemm_mmq_*.comp` shaders. No known shipped MoE model has
  unaligned `n_ff_exp`, and the host width gate (`moe_expert_gemm_widths_ok` ->
  `linear_native_id_multi`) keeps aligned MoE shapes free of inner-loop shader
  overhead while matching the f64 host reference to `<= 1.02e-6` of RMS on
  `Vulkan0` (`moe_batched_ffn_widths`).

`moe_mmq.bm32_max_avg_rows`, `moe_mmq.wide_bn_max_k`, and
`moe_mmq.wide_bn_small_tile` control tile selection for batched MoE expert MMQ
GEMMs (`native_gemm_mmq_*_xp*`):

- `moe_mmq.bm32_max_avg_rows` (`0..=256`, default `24`) is the max average rows
  per active expert (`rows * n_used / n_expert`) selecting `BM=32` over `BM=64`
  (`0` disables `BM=32`). The small tile's fixed cost per workgroup is spread
  over less work. The default of `24` came in with real model runs (`b3285b53`,
  2026-07-08, RX 7900 XTX, 3 interleaved reps): Qwen3.6-MoE, at about 16 rows
  per expert, went from 2714 to 2840 t/s at pp512 (llama.cpp 2979.5), and
  Qwen3-30B-A3B, at about 32, stayed within noise, its tile unchanged (both arms
  ran `BM=64`). So the small tile at about 16 rows is supported end to end.
  Where the crossover lies, between about 16 and 32, rests on micro-benches that
  passed each expert's weight stride too small, so experts read overlapping
  weights: it needs re-measuring.
  - Tried and declined: a separate, higher threshold for the gate/up stage than
    for the down stage. An end-to-end interleaved `infr bench` pp512 A/B with
    the split threshold wired in showed no measurable difference (about 3040 t/s
    either way), with Qwen3-30B-A3B and Qwen3.6-MoE (`81378a0b`, 2026-07-08);
    the record names neither the device nor the model of the figure.
  - Down-stage against gate/up compute rate at production counts, profiled on a
    DiffusionGemma Q4_K_M run on `Vulkan0` (2026-07-06, `8e01cb1e`): about 8.1
    against 10.2 TFLOPS.
- `moe_mmq.wide_bn_max_k` (`0..=65536`, default `1024`) is the max input width
  `k` for the `BM=64` expert tile to take the wide `BN=128` kernel (`_xp128`) on
  `Q4_K`/`Q6_K` (`0` disables `BM=64` wide-N).
- `moe_mmq.wide_bn_small_tile` (default `true`) controls whether the `BM=32`
  expert tile is eligible for the wide `BN=128` kernel (`_xp32w`) on
  `Q4_K`/`Q6_K`. It came in with `50059c9a` (2026-07-11, interleaved, 3 reps;
  the record names no device): pp512 went from 2413-2467 to 2588-2612 t/s on
  Ornith-1.0-35B `Q4_K_M` and from 2957-2962 to 3084-3096 on Qwen3.6-35B-A3B
  `Q4_K_M`.

`gemm.mmq_wide` and `gemm.mmq_wide_min_m` select the wide, register-cached,
bank-conflict-free non-coopmat dp4a prefill MMQ GEMM (`native_gemm_mmq_wide`:
`Q4_K`, `Q6_K`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_0`, `PQ2_0`, `Q1_0`, `PQ1_0`,
`TQ1_0`, and `PTQ1_0`, plain and `-DACT_LO` two-code alike) when `gemm.dp4a_kq`
does not take the shape. Those measured on the Arc A750 are `Q4_K`, `Q6_K`,
`Q5_0`, and `Q8_0` (in the `Q4_K_M` models); the rest take the wide tile too and
have no timing cell on discrete Intel Xe1: `Q5_1`, `Q2_0`, `PQ2_0`, `Q1_0`,
`PQ1_0`, `TQ1_0`, and `PTQ1_0`. `gemm.mmq_wide` accepts `off`, `128x64`, or
`128x128` (default `off`; built-in rows set `128x64` on Intel Xe1 under Mesa ANV
via `intel-xe-lp-anv-integrated-gemm-mmq-wide` and
`intel-xe1-discrete-gemm-mmq-wide`, on integrated AMD RDNA2 under
`AMD_PROPRIETARY` via `amd-proprietary-rdna2-integrated-mmq-wide`, and on the
NVIDIA MX550 via `nvidia-mx550-gemm-mmq-wide`). `gemm.mmq_wide_min_m`
(`1..=max`, default `65`) is the fewest rows `m` that take the wide tile;
smaller batches stay on the 64×64 `mmq` tile. Requires `in_f` a multiple of 64
(`128` for `PQ2_0`/`Q1_0`/`PTQ1_0`, `256` for `TQ1_0`), `out_f % bn == 0`,
block-aligned weight offsets (`256` for `Q4_K`/`Q6_K`/`TQ1_0`, `128` for
`PQ2_0`/`Q1_0`/`PTQ1_0`, `64` for `Q2_0`/`PQ1_0`, `32` for
`Q5_0`/`Q5_1`/`Q8_0`), and shared memory within the device's limit.

Five parameters are not kernel choices; they decide a forward's default prefill
chunk height and how a forward is cut into submits. The splitter's cuts are
there so that no submit runs long enough for a driver's watchdog to reset the
GPU and drop the work. That limit is a time, about 2 s by default on both
systems measured: Windows' `TdrDelay`, and amdgpu's `lockup_timeout` on Linux
(2000 ms, issue 94). Vulkan does not report either, so the defaults assume it.

`submit.initial_dispatches` is the submit splitter's dispatch cap before any
forward has been measured (`0` = no cap). Its default is 128 on an integrated
GPU, 64 on a discrete device that is wave64-only or has neither 16x16x16 f16
cooperative matrices nor an accelerated int8 dot (the device facts
`matrix_units` and `dot_accelerated` in `infr tune show --json`), and 0
otherwise. A device that reports neither fact, an unknown card included, starts
at 64: splitting a fast card's first forward costs a few submits, while not
splitting a slow one's lost the device (issue 94). The default spares
single-token forwards on a discrete card; a value set at any other level, or
`device.submit_dispatches`, applies to every forward. Whatever the starting
value, after each forward the splitter lowers the cap to what would have kept
that forward's submits at 250 ms each (never below 16), and never raises it
again in that process. So `device.submit_dispatches = N`
(`INFR_SUBMIT_DISPATCHES=N`) sets where the cap STARTS, not where it ends: on
issue 94's RX 580, 128 and 256 both ended on the 62 the measured forwards asked
for. `device.submit_dispatches = 0` is the splitter's kill switch: nothing is
measured, and neither the splitter nor the work bound below cuts a forward. The
early submits have counts of their own, so one submit per forward also needs
`submit.early_dispatches = 0` and, for a paged model,
`paging.early_submit_dispatches = 0`.

`submit.early_dispatches` (default 64, `0` = off) is not a bound but a head
start. A short forward left as one command buffer keeps the GPU idle while the
host plans and records it, and in back-to-back forwards a card can clock down in
the gaps. So a resident forward submits its open segment once, at the first op
boundary where it holds that many dispatches, and records the rest while the GPU
runs it; after a cut between ops there is no early one (a cut the work bound
makes inside an op does not count, so an early one can follow it, which is
harmless). It does not change which kernels run or their output. A decode replay
and a chained decode record their own way and do not take it, and a profiled
forward (`prof.stages`, `prof.ops`) is not cut, since its submit waits for the
GPU. A paged forward takes `paging.early_submit_dispatches` instead
([config](config.md)). The measurements are in
[`internals/vulkan-memory.md`](internals/vulkan-memory.md#the-early-submit-of-a-resident-forward).

`submit.budget_ms` bounds work rather than dispatches, on every device and from
the first forward. Its default is 250 on an integrated GPU or a slow-class
device (the ones above that start with a dispatch cap) and 500 elsewhere. The
heavy kernels estimate their GPU time before they are recorded: the prefill
GEMMs and the per-row GEMV over more than one row, the non-coopmat flash prefill
attention, and latent attention (`mla.comp`) at any row count, so a decode step
of it too ([`work-bound-gaps`](backlog/work-bound-gaps.md) names the GEMMs that
carry no estimate yet). A dispatch estimated past the budget is cut into ranges
of its workgroup grid, each in a submit of its own, with output bit-identical to
the whole dispatch; and a submit is closed at the next op boundary once the work
recorded into it reaches the budget. So the budget is where cutting starts, not
a ceiling: a submit that was just under it takes one more op and can hold about
twice the budget, and a dispatch has at most one range per workgroup along the
dimension that is cut, so a range of a very coarse grid can still pass it. The
watchdog counts a submit's time, not a dispatch's (on the integrated GPU
measured, eight dispatches of 0.39 s in one submit were reset like one dispatch
of 3.1 s, and the same eight in eight submits completed), so the ranges need
their own submits. 250 is an eighth of the 2 s limit: the estimate before a
kernel has been measured is a guess, a second program using the GPU stretches a
submit (by about a second in one measurement), and 250 ms is what the
dispatch-count splitter already aims at. 500 is a quarter of it: Windows'
`TdrDelay` is not per adapter, so a fast discrete card is under the same limit,
and once its estimates have been corrected to what its submits measure, a submit
of twice the budget is twice the budget of real work, 1 s, the forward time from
which the dispatch-count splitter treats any device as in danger. `0` turns the
work bound off; the dispatch-count splitter still applies.

The estimate is the op's FLOPs over a throughput: the one learned for that
kernel earlier in the process when there is one, else `submit.prior_gflops`, 8
GFLOP/s per compute unit (16 on a device that reports none), scaled up for the
faster kernel families (8 times for an accelerated int8 dot, 16 for matrix
units) and down for latent attention, whose FLOPs are also weighted
(`internals/dispatch.md`, "The work model"). The prior is meant to be
pessimistic, so a device's first forward is cut more than it needs, not less,
and only what the GPU measured replaces it, in two ways. A dispatch estimated at
a thirty-second of the budget or more is timed, and the kernel's rate is the
slowest of its last four such samples, with the prior counted for the ones it
does not have yet: one slow reading is forgotten after four more, and the rate
only comes down when four in a row read faster, from the first sample on. And
the GPU time of every submit of a forward is set against the estimate of the
kernels in it that have no timed dispatch, as if they had taken all of that
time: when even so they ran faster than estimated, they are scaled to it by one
shared factor. Taken together, in the mix that submit ran, those kernels are
then never estimated under what was measured; one of them that is slower against
its prior than the others can still come out too fast, within the bound below. A
submit that ran slower changes nothing, and one made mostly of timed kernels
corrects nothing.

No measurement raises a kernel's throughput past a bound over its prior, so one
bad reading cannot take a kernel out of the work bound. The bound follows from
the budget: a submit holding twice the budget of work estimated at that floor
must still run within 1.5 s on an integrated or slow-class device if the prior
was exact, and within the 2 s limit itself, with no margin, on any other. That
is 3 times the prior at a budget of 250 and 2 times at 500; from a budget of 750
on the first kind, or 1000 on the others, no measurement lowers an estimate
below the prior (a slow timed sample still raises it). The bound covers what the
estimate covers: a submit holds more than twice the budget when work without an
estimate, a tagged dispatch that stays whole, or a range held to one workgroup
goes into it. A sample is bounded on the slow side too, at 64 times slower than
the prior. A kernel that cannot be cut the way it is tagged, and any dispatch
recorded where no submit can be opened (a decode replay, or under
`device.submit_dispatches = 0`), stays whole. Dispatches without an estimate
(everything but the kernels above, and every single-row forward) count as free:
the dispatch cap is what bounds those.

What that costs is in [`internals/dispatch.md`](internals/dispatch.md), "S1 and
S2, as built and measured", with the runs: the bound holds a kernel's estimate
above its real time wherever the kernel is more than that much faster than its
prior, which is extra cuts, not lost work. On the integrated GPU measured the
int8 GEMMs and the flash attention are, so its estimates read about twice the
GPU time and a `pp512` forward of Qwen3-1.7B is cut by work where the dispatch
cap cut it before, at the same number of submits and the same throughput. On the
RX 7900 XTX a small or mid-sized model's forward at the default batch takes no
cut. SmolLM3-3B at `-u 4096`, which really runs longer than the budget, takes
two cuts on every pass: one is owed, the other comes from its estimate standing
above the real time.

`submit.ubatch_rows` (range `16..=4096`) is the default prefill chunk height
(rows per forward) when `device.ubatch` / `INFR_UBATCH` / `--ubatch` is unset.
Its generic default is `1024` on a discrete GPU and
`infr_core::integrated_ubatch_rows(compute_units)` on an integrated GPU (`128`
at `<= 2` compute units or unknown, scaling up with compute units to at most
`1024`). Table row `intel-xe-lp-anv-integrated-submit-ubatch-rows` raises
integrated Intel Xe1 under Mesa ANV to `256`, where larger chunks amortize
dispatch and weight-streaming overhead across prefill (`+3.1%` to `+19.2%`
across `Qwen3-0.6B`, `Qwen3-1.7B`, and `gemma-3-1b-it`). Explicit
`device.ubatch` / `INFR_UBATCH` / `--ubatch` still takes precedence over
`submit.ubatch_rows`, and adaptive VRAM placement and multi-GPU conservative
capability merging may still clamp the chunk lower.

**Which queue inference runs on.** A GPU takes work on queues, and most devices
have at least two kinds: a universal one that does graphics and compute, which
is the one your desktop's compositor draws its frames on, and often a
compute-only one. `queue.family` says which of them infr submits its work to:

- **`auto`** (the default on a discrete GPU): the compute-only queue when the
  device has one that infr can use, otherwise the universal one. On the
  compute-only queue a long forward does not sit in front of the compositor's
  frames, so the desktop stays responsive while a model runs: an RX 580 under
  RADV held 130 fps in glxgears through a prefill that used to drop it to 7.
- **`compute`**: the same choice, asked for by name. If the device has no
  compute-only queue, or has one infr cannot use, infr falls back to the
  universal queue and logs a warning that says which of the two it was.
- **`graphics`**: always the universal queue. Choose it when throughput matters
  more than the desktop, for example on a headless machine or a dedicated
  inference box.

This is a trade-off, and the default sides with the desktop. On the compute-only
queue the model can run a few percent slower and the desktop stays usable. On
`graphics` the model gets that speed back, and on a machine whose GPU also draws
the desktop, windows and video may stutter or freeze for as long as a forward
runs. infr does not try to detect whether a GPU drives a display: if you want
the speed and can live with a laggy desktop, set `graphics`.

The difference in speed is measured, not assumed: on an RX 7900 XTX under the
AMD Windows driver the compute-only queue cost 4.2% of decode speed and 1.1% of
prefill speed, on a Ryzen integrated GPU under the same driver nothing
measurable, and the contributor measured about 6% of decode on an RX 580 under
RADV (the figures are below and in the changelog). An integrated GPU defaults to
`graphics` unless a table row for its driver says otherwise (the AMD Windows
driver's sets `auto`): under RADV the compute ring's hang budget measured
tighter on one.

Set it in any of the three places every tuning parameter is set from:

```toml
# infr.toml
[kernels.vulkan.tune]
"queue.family" = "graphics"   # auto | compute | graphics
```

```sh
INFR_TUNE=queue.family=graphics infr run model.gguf
infr bench model.gguf --set kernels.vulkan.tune.queue.family=graphics
```

`--set` is accepted by `infr run`, `infr bench`, `infr serve` and
`infr tune show`. Any other word is an error that lists the three.
`infr tune show` prints the value, where it came from and the family that was
picked, and the startup log has the same line:

```
queue.family                 auto   default; picked queue family 1 (compute-only, timestampValidBits 64): a compute-only family that writes timestamps
```

"A queue infr cannot use" is one that writes no timestamps (`timestampValidBits`
0): the submit splitter, the work bound, the dropped-work check and
`INFR_PROF_OPS` all read timestamps from the submit queue. `auto` and `compute`
pass such a family over for the universal queue and log a warning. It is taken
only as a last resort, on a device where no other queue can compute, and `auto`
and `compute` warn there too. `graphics` asks for the universal queue; on a
device without one it takes a compute-only queue, one that writes timestamps if
there is one, and does not warn. Either way the line above names the family that
was taken and says why. The choice also decides which of the driver's watchdogs
applies. amdgpu documents a longer job timeout for its compute rings than for
the graphics ring, but the work budget does not count on it: the 2 s figure is
the tighter one, and it is the one that was measured, on the graphics ring.

Recorded 2026-11-22 to 2026-12-02, as `queue.family` was measured on Windows and
Linux:

**Measured on Windows** (in the slice that made `queue.family` a tuning
parameter; AMD proprietary driver, desktop running, Qwen3-1.7B Q4_K_M, 6
interleaved rounds, the universal family against the compute-only one):

The `Vulkan0` rows are in `perf/devices/rx7900xtx-amdwin.md`; the `Vulkan1` rows
are in `perf/devices/raphael-amdwin-ddr5-6000-64gb.md`. Both devices expose
queue family 1, compute-only, with 64 valid timestamp bits, read from the
startup log. The `queue.family` rows in the device files compare `graphics` with
`compute`; they were taken while the parameter was still a switch, whose two
positions are those two families.

So on Windows it costs 4.2% of decode and 1.1% of prefill on the discrete card
and nothing measurable on the integrated one (the device files have the samples'
ranges and the load). **Desktop responsiveness was not measured there**: no
objective method was found in that session (no frame-time or compositor
statistic was taken while a forward ran), so on Windows the benefit the default
is for is unmeasured, and with a desktop running on Linux it is too, beyond the
contributor's glxgears figure.

On the compute-only family, on each device, `first_forward_split`,
`work_split_parity`, `gpu_seam_golden_qwen3` (a golden since retired; the hash
unchanged, so the queue does not change generated output) and
`gpu_seam_tolerance_qwen3` / `_qwen35` passed. The integrated GPU's row in
`table.toml` (`amd-proprietary-integrated-compute-queue`) rests on the two
`Vulkan1` rows in `perf/devices/raphael-amdwin-ddr5-6000-64gb.md`.

**Measured on Linux (2026-12-02).** RX 7900 XTX under Mesa RADV 26.3.1, kernel
7.3.6-arch1-2, Qwen3-1.7B Q4_K_M, three interleaved rounds of `-r 3` per arm,
with a desktop session running (Hyprland; whether it drives the measured GPU was
not recorded):

| Arm                      | tg128, t/s          | pp512, t/s                |
| ------------------------ | ------------------- | ------------------------- |
| compute-only (`compute`) | 463.8, 462.4, 463.3 | 14839.8, 14891.8, 14780.5 |
| universal (`graphics`)   | 467.5, 466.4, 464.4 | 15090.8, 14893.0, 14859.1 |

So the compute-only family costs 0.6% of decode (mean 463.2 against 466.1) and
0.7% of prefill (14837.4 against 14947.6) here — an order of magnitude less than
the 4.2% the same card shows under the AMD Windows driver. The startup line
picked queue family 1, compute-only, with 64 valid timestamp bits. Desktop
responsiveness was still not measured (no frame-time statistic taken while a
forward ran), and the headless arm was not run: it needs the display manager
stopped, which this session could not do. The work bound's checks pass on the
compute family — `work_split_parity`'s and `first_forward_split`'s 8 GPU tests,
run with `--run-ignored all`. `amdgpu.lockup_timeout` exists here with the
`[GFX,Compute,SDMA,Video]` format and a 2000 ms default, and
`/sys/module/amdgpu/parameters/lockup_timeout` is empty (the default applies),
so `submit.budget_ms`'s 500 ms assumption against a ~2 s reset holds on the
compute ring as it does on the graphics ring.

**Measured on Linux, headless (2026-11-23).** infr at `a66f3d06`, RADV (Mesa
26.3.1, kernel 7.3.5), no display server running (Hyprland closed; the monitor
is cabled to the RX 7900 XTX and nothing drew to it), Qwen3-1.7B Q4_K_M, context
8192, 6 interleaved rounds with the first arm alternating, one process per
sample, `graphics` against `compute`. Each cell is the mean with the lowest and
highest sample. The machine's CPU was between 89.8% and 96.8% idle over 3 s
before each sample; no build, test or GPU work of ours was running, and what
used the rest was not identified.

| Device                                    | What, t/s | `graphics`                      | `compute`                       | Change |
| ----------------------------------------- | --------- | ------------------------------- | ------------------------------- | ------ |
| RX 7900 XTX (RADV NAVI31)                 | tg128     | 476.53 (476.07 to 477.22)       | 466.97 (466.56 to 467.36)       | -2.0%  |
| RX 7900 XTX (RADV NAVI31)                 | pp512     | 15155.32 (15106.65 to 15308.38) | 15122.66 (14917.06 to 15278.53) | -0.2%  |
| Ryzen integrated (RADV RAPHAEL_MENDOCINO) | tg128     | 28.84 (28.68 to 28.88)          | 28.86 (28.85 to 28.87)          | +0.1%  |
| Ryzen integrated (RADV RAPHAEL_MENDOCINO) | pp512     | 240.44 (240.03 to 240.61)       | 240.28 (240.02 to 240.36)       | -0.1%  |

So the owner's hypothesis, that the compute-only queue costs nothing headless,
does not hold on the RX 7900 XTX: decode is 2.0% slower with samples that do not
overlap, so part of the cost is the ring and not contention with a compositor.
Prefill and the integrated GPU show nothing beyond the samples' spread. On both
devices `compute` picked queue family 1 (compute-only, `timestampValidBits` 64),
read from the startup line. A profiled pp512 (`INFR_PROF_OPS=1`) reported a
device total of 31.8 ms on the universal family and 33.1 ms on the compute-only
one on the RX 7900 XTX, and 2.12 s on both on the integrated GPU, so timestamps
work on the compute-only family under RADV. `lockup_timeout` reads empty in
`/sys/module/amdgpu/parameters`, and `modinfo amdgpu` gives its default as 2000
ms with the format `[GFX,Compute,SDMA,Video]`: on this kernel one default covers
every ring.

**Measured on Linux, in a desktop session (2026-11-24).** The same pinned binary
(`a66f3d06`) and script, RADV (Mesa 26.3.1, kernel 7.3.5), Hyprland running
(Wayland, Xwayland beside it), DP-1 connected on the RX 7900 XTX, Qwen3-1.7B
Q4_K_M, 6 rounds with the first arm alternating, the CPU 99.4% to 99.7% idle in
every reading before a sample. Medians, with the lowest and highest sample; the
headless arm's medians beside them (a different window, so compare the changes,
not the absolute figures):

| Device                                    | What, t/s | `graphics`                      | `compute`                       | Change | Headless change (medians) |
| ----------------------------------------- | --------- | ------------------------------- | ------------------------------- | ------ | ------------------------- |
| RX 7900 XTX (RADV NAVI31)                 | tg128     | 476.02 (475.26 to 476.96)       | 466.11 (465.31 to 467.62)       | -2.1%  | 476.55 to 466.99, -2.0%   |
| RX 7900 XTX (RADV NAVI31)                 | pp512     | 14805.47 (14611.26 to 14887.35) | 14718.94 (14636.36 to 14984.77) | -0.6%  | 15124.48 to 15134.65      |
| Ryzen integrated (RADV RAPHAEL_MENDOCINO) | tg128     | 28.66 (28.64 to 28.68)          | 28.66 (28.65 to 28.69)          | 0      |                           |
| Ryzen integrated (RADV RAPHAEL_MENDOCINO) | pp512     | 239.25 (239.04 to 239.31)       | 238.97 (238.83 to 239.13)       | -0.1%  |                           |

So the compute-only family's decode cost on the RX 7900 XTX under RADV, about
2%, is the same with and without a desktop session: it is not caused by the
desktop sharing the GPU, and the hypothesis that it vanishes headless is
refuted.

The only other Linux figure is the contributor's, on an RX 580 under RADV
(Polaris10), in the description of pull request 106 under "Cost": qwen2.5-0.5b
Q4_K_M, pp512 1311.6 to 1299.9 t/s and tg256 161.6 to 152.2 t/s, "about 6%
decode", prefill unchanged; and in the same description and the changelog,
zeta-2.1 Q4_K_M, prefill 153 to 166 tok/s and decode 31.2 to 30.7 tok/s while
glxgears held 130 fps where it had dropped to 7. Whether a desktop was running
during the qwen2.5 re-measurement is not stated (glxgears implies one for the
zeta run).

**Commands.** The recipe for repeating the queue A/B on a GPU not yet measured.
Build `infr` in release. The model is `Qwen3-1.7B-Q4_K_M.gguf` from the
`unsloth/Qwen3-1.7B-GGUF` repository (`$M` below). Pick the device with
`infr devices` and put its name in `$DEV` (`Vulkan0`, ...).

```sh
infr devices
infr tune show --dev $DEV    # the queue.family line: value, source, family picked

# The setting itself is set from the three places shown earlier in this
# section; the loop below uses the environment one.
infr tune show --dev $DEV --set kernels.vulkan.tune.queue.family=compute  | grep queue.family
infr tune show --dev $DEV --set kernels.vulkan.tune.queue.family=graphics | grep queue.family

# Interleave the two arms, at least 6 rounds, one process per sample.
for r in 1 2 3 4 5 6; do
  for q in graphics compute; do
    echo "round $r queue.family=$q"
    INFR_TUNE=queue.family=$q infr bench $M --dev $DEV -p 512 -n 0 -r 1 --json
    INFR_TUNE=queue.family=$q infr bench $M --dev $DEV -p 0 -n 128 -r 1 --json
  done
done
```

Run the whole loop twice: once headless (stop the display manager, or boot to a
text console, and check that no compositor is running) and once inside a desktop
session. Alternate which arm goes first between rounds if the samples drift.
Record with the numbers: the GPU, the Mesa version and the kernel version
(`uname -r`), whether a display server was running and which, whether the
measured GPU is the one driving the display, and the machine's load
(`top -b -n 2 -d 3`) before and after. A figure taken beside another build or
benchmark is labelled with that load or retaken.

**What else to check on a GPU not yet measured.** All four checks below were
made on the RX 7900 XTX under RADV (above); no reset was provoked on the compute
ring.

- **The family in use.** The startup log line
  `[infr] vulkan: queue.family = auto, picked queue family N (compute-only, timestampValidBits B): ...`
  names it and says why, and the `queue.family` line of `infr tune show` carries
  the same text after the value's source. Use `compute` for the measured arm,
  not `auto`, so that a fallback to the universal family is a warning and not a
  silent second `graphics` arm. `B` must not be 0: a compute-only family with no
  valid timestamp bits is refused with a warning that says so, and the universal
  family is used.
- **Timestamps on it.**
  `INFR_PROF_OPS=1 infr bench $M --dev $DEV -p 512 -n 0 -r 1` prints a per-op
  device report; its `device total` should be a little under the forward's wall
  time (512 divided by the reported t/s). On the RX 7900 XTX under Windows it
  was 42.1 ms of 47.0 ms on the compute-only family and 41.3 ms of 46.7 ms on
  the universal one. A total far off the wall time, or zero, means the segment
  timing the submit splitter and the work bound (`crate::work`) rely on is wrong
  on that family.
- **The work bound's times.** `crates/infr-vulkan/tests/work_split_parity.rs`
  and `first_forward_split.rs` pass on that family
  (`INFR_DEV=$DEV cargo nextest run --release --run-ignored all -E 'binary(work_split_parity) | binary(first_forward_split)'`;
  the first builds its config from the environment without `INFR_TUNE`, so it
  follows the device's default, which is `auto` on a discrete card).
- **The watchdog that applies.** amdgpu's `lockup_timeout` module parameter
  takes per-ring values (graphics, compute, and others; `modinfo amdgpu`
  describes the order, and `/sys/module/amdgpu/parameters/lockup_timeout` holds
  what is set). The work bound assumes a submit is reset after about 2 s
  (`submit.budget_ms`, `internals/dispatch.md` section 0d), which was measured
  on a graphics ring. Record the value that applies to the compute ring on that
  kernel. If it is longer, the bound is merely conservative there; if a reset is
  ever seen on the compute ring, the time the submit had run is the missing
  number (a failure lists the last forward segments with their GPU times).

**Decided (owner, 2026-11-22): no display detection.** The compute-only queue is
the default, and a user who wants the last of the throughput at the desktop's
expense sets `queue.family = graphics` (the model runs faster, the desktop may
lag while it does). The trade-off is stated above. Detecting whether a GPU
drives a display, and switching queues on it, was **considered and declined**:
the setting already gives the choice to the one person who knows which they
want, and detection would be per-platform code (Vulkan has no direct query;
`VK_KHR_display`, DRM connector status and DXGI outputs were the candidates,
none researched) for a queue family that is chosen once, at device creation. The
measurements above were taken as figures for the docs, not to decide a
mechanism.

llama.cpp makes the same default choice (`ggml-vulkan.cpp`,
`ggml_vk_find_queue_family_index` avoiding the graphics bit) and has the same
escape hatch, `GGML_VK_ALLOW_GRAPHICS_QUEUE`, commented "it can increase
performance on RADV"; it does nothing else about the cost.

Each value is resolved once, when the backend is created, from these levels —
the last one that sets a parameter wins, per parameter:

1. the **generic default**, derived from the device's facts;
2. **class rows** of the built-in table
   (`crates/infr-vulkan/src/tuning/table.toml`) — a vendor plus an architecture,
   driver, integrated flag, subgroup range or compute-unit range;
3. **device rows** of that table (PCI device ids, or a name);
4. your **tuning file**, `kernels.vulkan.tuning.file` / `INFR_TUNE_FILE`: rows
   in the same schema (device rows beat class rows, as in the built-in table),
   so a row can be tried without rebuilding;
5. the **config file**, `[kernels.vulkan.tune]`;
6. the **environment**, `INFR_TUNE="family.param=value,…"`;
7. the **command line**, `--set kernels.vulkan.tune.family.param=value`.

```toml
[kernels.vulkan.tune]
"gemv_sg.rows" = 4
"mmv_mw.decode_int8@q4_k" = false

[kernels.vulkan.tuning]
rows = false              # INFR_TUNE_ROWS=0: generic defaults only, no table rows
disable = ["amd-proprietary-split-k"]   # INFR_TUNE_DISABLE: drop rows by id
```

A value you set that is not a parameter, is out of range, or targets a `fixed`
parameter (one that must equal a literal compiled into a shader) refuses the
device with an error naming where it came from. A range is what the code after
it can hold: the attention prefill split counts stop at
`ATTN_PREFILL_MAX_SPLITS` because the default partials scratch holds that many
(`attn_flash.fold_max_splits` is the exception: it sizes the scratch for the
count resolved, and takes 2 to 64), `gemv.variant` takes only the names that
have a build (`infr tune list` prints them). A built-in row value that fails
validation is dropped with a warning instead, so a bad row cannot brick a
device. Within one level a qualified setting (`@q4_k`) beats an unqualified one.
A tuning-file row whose `driver`, `arch` or `vendor` is not a known name is an
error (a typo would otherwise match nothing); `name` is a free substring and
cannot be checked.

**`rows = false` means generic defaults only, everywhere.** It drops every
built-in row, including the two the AMD proprietary driver's GEMM choices come
from: on that driver it turns off the int8 cooperative-matrix K-quant
(`Q2_K`–`Q6_K`) / `Q2_0` / `PQ2_0` / `IQ4_NL` / `IQ4_XS` / legacy (`Q8_0`,
`Q4_0`, `Q4_1`) prefill GEMM and the compute-unit-scaled split-K window, so
prefill takes the f16 coopmat GEMM — about a third slower pp512 on the RX 7900
XTX (11.9k against 7.5k t/s on Qwen3-1.7B Q4_K_M when that GEMM landed). On an
integrated Intel Xe1 GPU (Xe-LP and Xe-LPG) under ANV it puts the non-coopmat
prefill GEMMs back on one int8 code, which fails gemma-3's tolerance rows there,
and the K-quant ones back on the dp4a tile, which ran pp512 about 3.8x slower
there on Qwen3-1.7B Q4_K_M. `infr tune show` says `rows: off` when it is set. To
drop just one row, use `disable` with its id.

**`tuning.file` paths.** A relative path in a config file is relative to that
config file's folder; from `INFR_TUNE_FILE` or `--set` it is relative to the
working directory.

**What the device can use wins over what was asked.** A `device.sg_pref` of 16
on a device that cannot pin a 16-wide subgroup runs at 32, as it always has;
`infr tune show` reports 32 with the reason, and the banner hash is of 32.
`gemv_sg.width` does not fall back: a width the device cannot pin is refused
(above).
