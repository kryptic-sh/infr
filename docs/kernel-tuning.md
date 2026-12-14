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
`INFR_VRAM_LIMIT` / `kernels.vulkan.vram_limit` alongside the device's real
total), the key the table matched it by, the matched table rows, and each value
with the level it came from:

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

`infr tune audit` audits the built-in Vulkan tuning table (`table.toml`) offline
against the built-in device fixtures without opening a GPU. It warns on
redundant row entries that already equal the resolved value without the entry,
and lists non-default `(param, value)` pairs set by two or more rows (marking
cross-tier integrated + discrete spans) whose generic default should be reviewed
for promotion.

Four parameters carry kernels and choices contributed from an RX 580 under RADV
(PRs 105 to 107 and 112). `gemv.kq_fma` and `attn_split.decode_min_chunk`
default to what was measured there on that class of device only, so every other
device runs what it ran before them (but for the NVIDIA MX550 and integrated
Intel Xe1 `gemv.kq_fma` rows below); `gemm.kq_fma` is off everywhere unless set;
`queue.family` is on wherever it applies:

- `gemv.kq_fma` turns on the fp32 decode GEMVs (`native_gemv_kq_fma` for
  Q4_K/Q6_K with its MTP verify twin, `linear_f32_mo`, one-row bf16). Default:
  on where the driver does not report an accelerated packed int8 dot
  (`dot_accelerated` in `infr tune show --json`), on the NVIDIA MX550 by a
  device row (`nvidia-mx550-gemv-kq-fma`), and on integrated Intel Xe1 under
  Mesa ANV by a class row (`intel-xe-lp-anv-integrated-gemv-kq-fma`).
- `gemv.kq_warp` turns on the 1-warp (32-lane), zero-barrier fp32 Q4_K/Q6_K
  decode GEMV (`native_gemv_kq_warp`) and its bit-identical multi-row MTP verify
  twin (`native_gemv_kq_warp_mrow`), taking precedence over `gemv.kq_fma` for
  Q4_K/Q6_K decode and MTP verify while leaving `linear_f32_mo` and one-row
  `linear_bf16` under `gemv.kq_fma`. Default: off, enabled on the NVIDIA MX550
  by a device row (`nvidia-mx550-gemv-kq-warp`) and on integrated Intel Xe1
  under Mesa ANV by a class row (`intel-xe-lp-anv-integrated-gemv-kq-warp`).
- `gemv.kq_warp_rows` selects the number of output rows per workgroup for
  `native_gemv_kq_warp` and `native_gemv_kq_warp_mrow` (`2` or `4`). Default:
  `2`.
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
- `gemv.coopvec` turns on the opt-in `VK_NV_cooperative_vector` F16 decode
  (`m = 1`) GEMV (`native_f16_coopvec`, `native_f16_coopvec_res`, built from
  `native_gemv_f16_coopvec.comp`, `M = 16, K = 32`), gated on
  `caps.f16 && caps.coopvec_f16_f32`, `in_f % 32 == 0 && out_f % 16 == 0`, and
  64-byte BDA alignment (unsupported shapes fall through cleanly to `linear_f16`
  / `linear_res`). `caps.coopvec_f16_f32` (`cvecf16:y` on the startup banner)
  means the device lists an F16-input / F16-matrix / F32-result entry in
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
- `gemm.kq_fma` turns on the fp32 K-quant prefill GEMM (`native_gemm_kq_fma`:
  Q4_0/Q4_K/Q6_K weights dequantized in-shader, f32 activations) on a device
  without cooperative matrices, in place of the int8 GEMMs where the int8 dot is
  live and of the per-row f32 GEMV where it is not. Default: off on every
  device. Where int8 arms run, only those Linears move to f32, and gemma-3
  measured further from the CPU reference with that mix than all-int8; where
  none run, the plain tile passes the S7 whole-model shadow gate but still
  reopens gemma-3's pre-plan-23 `FloatNoCoopmat` `TABLE` row until S9 retires
  `TABLE`; the per-row GEMV meets that row
  ([`testing/gpu-tolerance.md`](testing/gpu-tolerance.md), "Mixing f32 and int8
  prefill Linears" and "The fp32 K-quant prefill GEMM in the float runs"). Set,
  it still leaves a shape to the kernels it ran without it when the device's
  shared memory cannot hold the tile, the tile grid would pass
  `maxComputeWorkGroupCount[0]`, or the weight is past the 2³² addressing cap.
  Its split-k sum pass splits its grid in two dimensions past 65,535 workgroups,
  Vulkan's guaranteed minimum, on every device, whatever limit the device
  reports. When it is chosen for a prefill, no row of that prefill runs int8:
  the int8 multi-row GEMV (`mmv_mrow.enabled`, rows 3 to 16 of a weight past
  `mmv_mrow.min_elems`) gives up its int8 arm for every Linear of the graph, of
  any format (Q5_0 and the other non-K-quants lose it at rows 3 to 8 too), so
  rows 3 to 8 take the f32 dequantizing multi-row GEMV and rows 9 and up the
  tile. The decision is the graph's: if any Linear would still run an int8 arm
  after that, the whole graph keeps its int8 routes, as without the parameter.
  That covers a weight the tile cannot cover that goes to the `mmq` tile and
  int8 routed experts. An MTP verify batch is never demoted, since its int8
  multi-row GEMV must match the m = 1 decode's.
- `gemm.kq_fma_split_k` lets that GEMM split its k range across workgroups when
  its tiles alone would leave compute units idle; `splitk_reduce` sums the
  slices. Off, every shape runs one slice, which changes the last bits. Default:
  on for every device. On the NVIDIA MX550 one slice measured faster, but no row
  sets it there, since `gemm.kq_fma` has no row on that card either
  (B-MX550-FLOAT-FORWARD). The MX550 run used Qwen3-0.6B Q4_K_M with
  `gemm.kq_fma` on, three alternated rounds of `infr bench -r 3` under
  `agent-lock perf`:
  - **pp512:** 1415.7, 1385.2 and 1373.5 t/s with one slice, against 1308.0,
    1275.4 and 1267.6 split.
  - **pp2048:** 1081.7 to 1093.8 t/s with one slice. Split, every round hit the
    card's slow mode (B-MX550-SLOW-MODE) in one rep, with clean reps of 1018.7
    to 1047.6. One slice reaches that mode too, only later: it stalled in 3 of 3
    longer runs (`-r 6`).
  - **Accuracy:** on Qwen3-0.6B, `infr tune check` passes every row both ways.
    That is the only model measured with this parameter alone. gemma-3-1b fails
    its int8 rows under `gemm.kq_fma` with one slice (B-MX550-FLOAT-FORWARD),
    the fp32/int8 mix, not the slice count. One slice moved each configuration's
    checks both ways, the largest moves away being decode `kl_max` 8.3e-6 to
    1.4e-5 on `gpu-float` (bound 8.5e-5) and 5.3e-3 to 6.1e-3 on
    `gpu-kv-q8-float` (bound 0.039).
- `gemm_kq_fma.wide_fill_per_cu` (`0..=64`, default `1`) is the workgroups per
  compute unit the wide (`BN=128`) tile's grid must reach before that GEMM takes
  it over the narrow one; it is taken only where its shared memory fits and
  `out_f` is a multiple of 128 (`0`: whenever those hold). And
  `gemm_kq_fma.split_k_per_cu` (`0..=64`, default `8`) is the workgroups per
  compute unit its split-K aims at (a power of two capped by the kernel, each
  slice whole 256-element blocks; one slice when the grid already reaches the
  aim, and always at `0`).
- `gemv_kq_fma.rows` (`auto`, `4` or `8`) pins the output rows per workgroup of
  `native_gemv_kq_fma` and its MTP verify twin. `auto` (the default) takes 8
  only where that fills the last pass of k-items at least 10% better than 4 and
  leaves `gemv_kq_fma.min_wg_per_cu` (`0..=256`, default `4`) workgroups per
  compute unit.
- `gemv_f32.mo_tpo_log2` (`auto` or `0`..`8`) pins log2 of the threads per
  output of `linear_f32_mo`. `auto` (the default) takes 6 (64 threads) where a
  row gives every thread two vec4s (`in_f / 4 >= 128`), else 5.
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
  covers allocation slop (alignment, and gpu-allocator's block rounding where
  the driver reports no live budget) and driver-internal memory; every
  subtraction reads the one value the snapshot carries
  (`VramInfo::guard_headroom`), so the guard and the placement cannot disagree.
  Default: 256 on every device. The NVIDIA MX550 keeps the generic value: a
  smaller headroom was not measured on it.
- `memory.post_kv_reserve_mib` (0 to 4096) is the device memory, in MiB, a live
  session commits after its KV cache: the compute pipelines, descriptor pools
  and command buffers the driver builds while recording the first forwards. It
  is held back from the post-load context re-clamp and every placement budget
  that follows the cache, read from the snapshot's `VramInfo::post_kv_reserve`.
  Default: 256, the 181 MiB measured on the RX 7900 XTX during a deep
  gemma-4-31B prefill rounded up. Every device uses the default: a 32 MiB value
  on the NVIDIA MX550 was tried and removed, because a deep prefill there
  outgrew it (`B-MX550-VRAM-RESERVES` in `docs/backlog.md`).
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
  (`crates/infr-llama/src/seam/model/vram_limit_tests.rs`, ignored) prints that
  commitment over the floor per cached model, in parts per ten thousand of the
  floor, to size a device's row from the models it runs.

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
  device-local host-visible heap (the BAR); a ring that does not fit it lands in
  system memory regardless. `system` is host-visible system memory outside
  device-local memory, which no counted heap holds on a discrete device (on
  unified memory the guard counts every heap, so a pinned `system` ring is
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
- `logits.decode_row` chooses where the LM head writes a session's decode logits
  row (`auto` or `direct`). `auto` (the default) writes a device-local buffer
  that the host reads through one copy per row it reads, unless the `Readback`
  buffer is itself mapped device-local memory (the Intel Xe1 iGPU), which the
  head writes directly. The Raphael iGPU's `Readback` is not, so `auto` copies
  there, at no measured cost. `direct` always writes the host buffer, with no
  device copy, and the context fit prices no device bytes for the row. Default:
  `auto`; the row `radv-rx7900xtx-logits-direct` sets `direct` for the RX 7900
  XTX under RADV, whose LM head loses its overlap with the work around it when
  it writes VRAM (Qwen3-0.6B `Q4_K_M` `tg128` 618.75 → 653.96 t/s). The per-call
  outputs (the prefill tap, the MTP verify batch and head) always write the host
  buffer. The output is bit-identical either way.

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
the 8-warp `BN=256` f16 projection GEMM (`gemm_proj_warp`) over the 64x64
`gemm_proj`, where `out_f` is a multiple of 256.

`gemm.i8_coopmat_q8` (default `false`) turns on the int8 cooperative-matrix Q8_0
prefill GEMM (`native_gemm_i8cm_q8_0`) where `caps.i8_coopmat` holds and the
accumulator-layout probe recognised the driver's layout.

`gemm.float_coopmat` (default `true`) lets float-weight prefill Linears (F16,
and BF16 through the quantised-weight route) take the cooperative-matrix GEMMs
(`gemm_proj`, `gemm_proj_warp`, `native_gemm_warp_f16_sk`,
`native_gemm_warp_bf16*`). Off, those Linears take the non-coopmat fma GEMM
(`native_gemm_fma_f16`, `native_gemm_fma_bf16`) instead, while attention,
K-quant and int8 coopmat GEMMs stay on coopmat. It exists because the RDNA4
(RADV) coopmat accumulate carries a one-signed error that the fma GEMMs do not
(`B-LFM3-F16-COOPMAT-PREFILL-FIRST`), so the switch gives a clean accuracy and
speed A/B of the two routes. Two rows set it:

**Row (2026-12-12): `radv-rdna4-float-coopmat-off` sets it to `false` on RDNA4
under RADV** (`vendor = amd`, `arch = AmdRdna4`, `driver = MESA_RADV`), the
owner's choice of accuracy: RDNA4's coopmat accumulate floors every term toward
minus infinity, a one-signed bias that LFM3-F16 failed the tolerance gate on
(`B-RDNA4-COOPMAT-ACCUM`, `B-LFM3-F16-COOPMAT-PREFILL-FIRST`); set the key to
`true` to get the coopmat GEMMs back on RADV. The AMD Windows driver on the same
card has its own row, below. Every figure below is from F16 models; BF16 takes
the same route and is unmeasured.

Setup: RX 9060 XT (RADV GFX1200, Mesa 26.3.1, kernel 7.3.7-arch1-1), `Vulkan0`,
release build of `c5ea4e31`, `--config` an empty file,
`INFR_TUNE=gemm.float_coopmat=true|false`, runs alternated ON OFF OFF ON,
`infr bench <model> -p P -n 0 [-d D] -r 3 (-r 2 at depth) --dev Vulkan0 --json`,
1-minute load 0.28 to 0.93 at the start, 2026-12-12. The two ERNIE ON runs at
pp512 and pp2048 spread widely, so those ratios are loose. One-row decode is
unchanged (it takes the GEMV path), but multi-row F16 Linears (such as an MTP
verify, `m` of 2 or more) take the fma GEMM too (`float_linear` and
`gemm_route_caps` in `adapter.rs`); for BF16, small `m` takes the multi-row arm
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
accuracy class (`B-LFM3-F16-COOPMAT-PREFILL-FIRST`).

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
the speed back without the bias is `B-RDNA4-COOPMAT-ACCUM`'s target.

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
K-quant GEMMs (`B-RDNA4-COOPMAT-ACCUM`; masking coopmat for the whole model took
LFM3-Q4 prompt 1's first-position KL from 3.27e-4 to 2.39e-6, but that also
changes attention) with attention untouched.

It was measured on 2026-12-13 on the RX 9060 XT (RADV, Mesa 26.3.1), on
LFM3-1.7B Q4_K_M and Qwen3-1.7B Q6_K, as three arms: ON (the default, the
coopmat K-quant GEMMs), OFF (`gemm.quant_coopmat=false`: the int8 dp4a mmq
GEMMs) and KQ (`gemm.quant_coopmat=false,gemm.kq_fma=true`: the fp32 K-quant
tile). Speed is `infr bench` on a release build, ABBA (`ON OFF KQ KQ OFF ON`)
inside one `gatr perf` call, `-r 3` at depth 0 and `-r 2` at depth, the warm-up
rep kept, 1-minute load 0.05 to 0.94. Prefill t/s, the mean of the two runs of
each arm, ratio to ON:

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
no row sets `gemm.quant_coopmat`. The full tables, the kernels each arm ran and
the per-run figures are in `B-RDNA4-COOPMAT-ACCUM`, "K-quant three-arm
measurement". `INFR_TUNE=gemm.quant_coopmat=false` switches it for a run.

`gemm.coopmat_fresh_acc` (default `false`; the row
`radv-rdna4-coopmat-fresh-acc` sets it `true` on RDNA4 under RADV) selects the
fresh-accumulator twins (suffix `_fa`) of the cooperative-matrix f16 prefill
GEMMs that float and K-quant weights take: `gemm_proj` and `gemm_proj_warp`, the
`native_gemm_warp` F16 split-K and BF16 tiles, and the Q2_K, Q3_K, Q4_K, Q5_K
and Q6_K tiles of every variant (plain, narrow, A_GLOBAL, split-K, direct and
the bm32 and bm16 row tiles). Tiles of the other formats (Q4_0, Q5_0, Q5_1, Q8_0
and the i-quants), the opt-in `_cm8` and `_bf16cm` tiles and the int8 and fp8
coopmat tiers have no twin and keep their accumulate with the switch on. In a
twin each BK k-tile multiply-accumulates into zero-initialised tile
accumulators, and after the tile's k loop they are added into the running
accumulators with an elementwise f32 add (round to nearest even); split-K
applies it within each split. Everything else about the kernel is the same, and
a default build is byte-identical to what it was before the variant existed.

Why: RDNA4's WMMA accumulate floors every term toward minus infinity relative to
the accumulator's exponent (`B-RDNA4-COOPMAT-ACCUM`), and the bias grows with
the length of the accumulation run, which in the plain tile is the whole K. A
twin cuts the run to the tile's BK. The run-length model (a model, not a
measurement) and the harness error measured on the RX 9060 XT are in
`B-LFM3-F16-COOPMAT-PREFILL-FIRST`, "What remains" (`docs/backlog.md`). The
tiles' BK is 32 (`gemm_proj`), 16 (`gemm_proj_warp`), 64 for the narrow
`native_gemm_warp` tiles (split-K included; 32 under `BK32`) and 32 for the wide
ones (64 under `BK64W`). The cost is a second accumulator set live per tile (the
tile's accumulator fragments twice) and one f32 add per fragment per tile. No
build uses the bm128 row tile; its accumulator set would be expected not to fit
alongside the second one. On the RX 9060 XT (RADV, release build,
`RADV_DEBUG=shaderstats,nocache`, pipeline and shader caches off; logs in
`~/infr-logs/qcm/`) every built twin compiles without spills: the ignored test
`every_fresh_acc_twin_builds` created all 51 `_fa` pipelines
(`fa-every-nocache.log`) and its 52 stat blocks (every twin plus one 12-VGPR
helper) show no spilled VGPRs or SGPRs and no scratch. VGPR counts (count x
VGPRs): 1 x 12, 4 x 72, 10 x 96, 10 x 120, 14 x 144, 2 x 168, 10 x 192, 1 x 240;
the one 240-VGPR shader costs occupancy, does not spill, and is unattributed to
a twin because the stats do not name shaders. Real prefills (pp512 and pp2048 on
LFM3-F16, ERNIE-0.3B-F16, LFM3-Q4_K_M and Qwen3-1.7B-Q6_K, 26 to 50 blocks per
run, `spill-*.log`) and the `gemm_warp.direct_a` runs (`spill2-direct-q4.log`,
`spill2-direct-q6.log`) also show no spills, with a highest VGPR count of 192.
At p2048 with the parameter off and on (`spill2-q4-fafalse.log` and
`spill2-q4-fatrue.log`, `spill2-f16-fafalse.log` and `spill2-f16-fatrue.log`)
the LFM3-Q4_K_M histograms are identical, and in LFM3-F16 one shader goes from
120 to 168 VGPRs. The per-kernel harness takes the matching order for each twin
(`kernel_precision`, `Order::CoopmatRdna4 { fresh_bk }`), and
`INFR_TUNE=gemm.coopmat_fresh_acc=true` switches it for a run.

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
the multi-row GEMV bands first (`mrow_arm`, ahead of `gemm_ok` in `adapter.rs`)
and only shapes that reach the coopmat GEMM take the `_fa` twins; decode
throughput was not measured. The fresh accumulators do not explain the F16
first-position excess of LFM3-F16 under float coopmat
(`B-LFM3-F16-COOPMAT-PREFILL-FIRST`). Measurements:
`docs/perf/devices/rx9060xt-radv.md`.

`gemm.cm8` (default `false`) selects the 8x8x16 f16 cooperative-matrix tile, and
with it the `native_gemm_warp` `_cm8` prefill GEMM, on a device whose only
trusted f16 tile it is and that can pin a subgroup of 16 (Intel Arc / ANV XMX).
The device probe reads it when it picks the f16 tile, after the tuning set is
resolved; where the device has the 16x16x16 tile, or no usable 8x8x16 one, it
changes nothing, and both its line in `infr tune show` and the startup log say
why. Every other cooperative-matrix kernel is built only at 16x16x16 and stays
on its non-coopmat fallback on an 8x8x16 device. Cooperative matrix on Intel
pre-Xe2 is a documented regression in llama.cpp, so it stays off everywhere.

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
decode-only `attn_decode` builds where one serves the shape; their output is
bit-identical to the general `attn_partial` builds, which `false` keeps for an
A/B. It replaces `kernels.vulkan.attn_decode` (`INFR_NO_ATTN_DECODE`).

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
`iq4_nl`, `iq4_xs`, `q2_0` and `pq2_0`. Default: on for all 14 formats, with a
table row turning `q4_k` off on AMD RDNA4 under RADV
(`radv-rdna4-q4k-decode-float`, where the float GEMV measured faster;
`CHANGELOG.md`). `INFR_TUNE=mmv_mw.decode_int8=false` takes every format off the
int8 decode GEMVs, `=true` puts every one on; `mmv_mw.decode_int8@q4_k=false`
one format. Ordinary prefill does not read it.

`mmv_mw.min_elems` is the fewest weight elements (`in_f * out_f`) that take the
one-row int8 decode GEMV (`0` removes the floor; `max` disables it). Default:
`2097152` (2M, keeping tiny `k`/`v` projections off the int8 decode path where
per-dispatch `quant_q8` overhead dominated on RDNA3), lowered to `0` by built-in
rows for integrated Intel Xe1 under Mesa ANV
(`intel-xe-lp-anv-integrated-mmv-mw-min-elems`) and the NVIDIA MX550
(`nvidia-mx550-mmv-mw-min-elems`).

`mmv_mw.q2_warp` selects the 1-warp (32-lane) int8 dp4a `Q2_0` / `PQ2_0` decode
GEMV (`native_mmv_q2_warp`) and its bit-identical multi-row MTP-verify twin
(`native_mmv_q2_warp_mrow`) for `Q2_0` (`in_f % 64 == 0`, `w_base % 64 == 0`)
and `PQ2_0` (`in_f % 128 == 0`, `w_base % 128 == 0`) weights, controlled by
`mmv_mw.decode_int8@q2_0` / `mmv_mw.decode_int8@pq2_0`, `mmv_mw.moe_float`, and
`mmv_mw.min_elems`. Accepted values: `off` (default, keeping `native_mmv_mrow`),
`nr2` (32 K-lanes/output, 2 outputs/WG), `k16_nr1` (2×16 K-lanes/output, 2
outputs/WG), or `k16_nr2` (2×16 K-lanes/output, 4 outputs/WG). Built-in rows set
`nr2` on integrated Intel Xe1 under Mesa ANV
(`intel-xe-lp-anv-integrated-mmv-q2-warp`) and `k16_nr1` on the NVIDIA MX550
(`nvidia-mx550-mmv-q2-warp`).

`mmv_decode.enabled` (default `true`) is the legacy `m=1` int8 decode GEMV
(`native_mmv_*.comp`: `linear_mmv_at`, and `linear_add_mmv` for the fused
`Linear+Add`), the route `mmv_mw.decode_int8` leaves when it declines a one-row
`Linear`. It is a third, independent AND with the two older config keys that
gate the same route, `kernels.vulkan.mmv_decode` (`INFR_MMV_DECODE`, default
off) and `kernels.vulkan.mmv` (`INFR_NO_MMV`, default on): off, a one-row
`Linear` the legacy GEMV would have taken keeps the int8 multi-row GEMV's
`rows=1` dispatch or the scalar dequant GEMV. Both keys on with the parameter at
its default is exactly what ran before it existed.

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
  the int8 multi-row GEMV (`0` removes the floor). Default: `8388608` (8M),
  lowered to `0` by built-in rows for integrated Intel Xe1 under Mesa ANV
  (`intel-xe-lp-anv-integrated-mrow-int8-small`), integrated AMD RDNA2 under the
  AMD Windows driver (`amd-proprietary-rdna2-integrated-mrow-int8-small`), and
  the NVIDIA MX550 (`nvidia-mx550-mrow-int8-small`).
- `mmv_mrow.min_m` (`2..=16`) is the fewest token rows `m` that take the int8
  multi-row GEMV. Default: `3` (`m = 2` keeps the float multi-row GEMV), lowered
  to `2` by `intel-xe-lp-anv-integrated-mrow-int8-small`,
  `amd-proprietary-rdna2-integrated-mrow-int8-small`, and
  `nvidia-mx550-mrow-int8-small`.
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
  decode. Unqualified, it sets every format. Default: `true` for all 14 formats
  with an int8 multi-row arm.

`mmv_mrow.q4k_packed_meta` makes the Q4_K four-output int8 decode GEMV
(`native_mmv_mrow_q4k_o4`, `_o4_m4`, `_o4_m4_res`) read each super-block header
with one 16-byte load instead of six or eight byte reads, by sub-block; the
output is bit-identical. Default: on across all Vulkan devices (promoted after
proving bit-identical wins across AMD RDNA2 iGPUs under AMD Windows and RADV,
integrated Intel Xe1 under Mesa ANV, and NVIDIA MX550, while flat on discrete RX
7900 XTX; [`perf/vulkan-q4k-packed-meta.md`](perf/vulkan-q4k-packed-meta.md)).

`attn_nc_fa.pv_unroll8` picks the P·V loop of the non-coopmat flash prefill
attention (`attn_nc_fa_hd128`, `_hd256`, `_hd512`, the path a device without a
usable f16 cooperative matrix takes). On, it unrolls `PV_UNROLL` keys at a time
(in groups of four, each group reading one vec4 of a row's probabilities) inside
a loop the driver must not unroll, which avoids the register spill that the full
unroll causes on RADV GCN; off, it takes the `_pvfull` twins
(`-DPV_FULL_UNROLL`), whose plain loop over a block's groups of four keys the
driver may unroll whole. Both sum the same products in the same order. Default:
on, on every device; no table row turns it off yet (`CHANGELOG.md` has the
measurements).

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
builds declare 47872 bytes of shared memory, over the 32 KB every device
guarantees, so a layer takes them only where `maxComputeSharedMemorySize` covers
that (`NC_FA_ROWS64_SHARED_BYTES` in `crates/infr-vulkan/src/gemm.rs`) and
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

`attn_flash.min_head_rows` and `attn_flash.min_kv_deep` set the small-m deep-KV
entry floors for the flash prefill tiers (64+ query rows take flash at any
depth):

- `attn_flash.min_head_rows` is the fewest `query rows * KV heads` tiles that
  take coopmat flash attention below 64 query rows (and also the ceiling below
  which `attn_mrows` widens to 8 rows at `hd == 128`). Default: `64`.
- `attn_flash.min_kv_deep` is the fewest cached keys for the small-m flash tier
  across coopmat flash, GQA-folded flash (`flash_fold_plan`), and non-coopmat
  flash (`attn_nc_fa`). Default: `8192`; lowered to `1024` for integrated Intel
  Xe1 under Mesa ANV (`intel-xe-lp-anv-integrated-attn-depth-short`) and
  integrated AMD RDNA2 under the AMD Windows driver
  (`amd-proprietary-rdna2-integrated-attn-depth-short`).

`attn_mrows.mode`, `attn_mrows.min_rows`, `attn_mrows.min_kv`, and
`attn_mrows.gqa_heads` control the rows-batched split-K attention tier
(`attn_partial_mrows_c256`) for small-m deep-KV prefills:

- `attn_mrows.mode` picks when the tier runs: `auto` where the `min_rows` /
  `min_kv` heuristic below admits the shape, `off` never, `force` wherever the
  kernel serves the shape, bypassing the heuristic (a diagnostic escape).
  Default: `auto`. It replaces `kernels.vulkan.mrows_attn`: `off` is what
  `INFR_NO_MROWS_ATTN` did and `force` what `INFR_MROWS_ATTN` did.
- `attn_mrows.min_rows` (`2..=64`) is the fewest query rows that take the
  rows-batched split-K tier at `attn_mrows.min_kv+` keys (`hd == 128` shapes
  with `rows * nkv < attn_flash.min_head_rows` also enter from 8 rows). Default:
  `12`; lowered to `4` for integrated Intel Xe1 under Mesa ANV
  (`intel-xe-lp-anv-integrated-attn-depth-short`) and integrated AMD RDNA2 under
  the AMD Windows driver (`amd-proprietary-rdna2-integrated-attn-depth-short`),
  and to `2` for the NVIDIA MX550 (`nvidia-mx550-attn-depth-short`).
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
  one-head build uses, so the output is bit-identical to 1. A layer whose heads
  per KV head the value does not divide takes the largest of 2 and 1 that does,
  and a device whose shared memory does not hold the build (7168 bytes a head;
  14336 at 2, 28672 at 4) takes the next one down. Default: `1`, and no device
  row sets it: sharing lost on both devices it was measured on (below), so it is
  kept for devices it may help, not enabled anywhere.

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

  ¹ `attn_mrows.min_rows=2` in both arms, so both take this tier. At the default
  `min_rows` (4 on this device) pp2 takes the per-row `attn_partial` instead,
  which read 16.68 and 16.46 t/s in the first run (a different measurement run,
  given only as context). That suggests the one-head batched tier is slower than
  the per-row path for pp2 on the Xe1, but it is not a matched A/B: running
  `min_rows` 2 against 4 at `gqa_heads` 1 in one run would confirm it.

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
  takes, and the slice 16 profile in `docs/backlog.md` already blamed SIMD32
  register spills on that device), but this is a hypothesis: no spill count was
  taken.

`attn_flash.row_own` puts the cooperative-matrix flash prefill's O tile in
loop-carried accumulators (`attn_flash_own`) instead of the shared `Os` slab.
The online-softmax rescale goes through a 1 KB per-subgroup scratch, which drops
the tile's shared memory from 62,208 to 37,632 bytes at 64 query rows and lets
another workgroup fit a WGP. The output is bit-identical to `attn_flash_warp` at
the same split boundaries. Default: off, except on discrete RDNA3, where the
rows `radv-rdna3-flash-row-own` (RADV) and `amd-proprietary-rdna3-flash-row-own`
(the AMD Windows driver) turn it on.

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
AMD RDNA4 under RADV (`radv-rdna4-flash-sg-rows`) and discrete AMD RDNA3 under
the AMD Windows driver (`amd-proprietary-rdna3-flash-sg-rows`)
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
different split counts. Default: off, and on for discrete AMD RDNA3 under the
AMD Windows driver (`amd-proprietary-rdna3-flash-gqa-fold`)
([`perf/vulkan-long-context.md`](perf/vulkan-long-context.md)).

- `attn_flash.fold_max_splits` (`2..=64`, default `32`) is the most split-K
  partials the GQA fold raises to.
- `attn_flash.fold_kv_per_split` (`1..=max`, default `256`) is the fewest keys a
  raised GQA-fold split covers.

`attn_flash.warp`, `attn_flash.kv_bda`, `attn_flash.stage` and
`attn_flash.dequant` select among the cooperative-matrix flash prefill's builds:

- `attn_flash.warp` (default `true`) takes the register-tiled warp builds
  (`attn_flash_warp*`, and the `attn_flash_own`, `attn_flash_sg` and GQA-fold
  builds that run in their place) at head dim 128; off, the prefill takes
  `attn_flash` or `attn_flash_partial`.
- `attn_flash.kv_bda` (default `false`) reads the f16 KV cache by 64-bit device
  address (the `_bda` builds) instead of bound buffers; the staged and
  dequant-in-flash builds have no such arm and keep the bound read. Measured
  slower on RDNA3 under RADV.
- `attn_flash.stage` (default `false`) stages the f16 KV through shared memory
  (`attn_flash_partial`'s staged builds, always split-K partial and combine).
- `attn_flash.dequant` (default `false`) decodes a `Q4_0`, `Q4_1`, `Q5_0` or
  `Q5_1` KV cache (K and V in the same format) inside the flash kernel instead
  of a `dequant_kv_f16` prepass, and wins over `attn_flash.stage`.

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
(`B-RDNA4-COOPMAT-ACCUM`), and the plain flash kernels carry O in the
accumulators across every block of a split, so the one-signed error grows with
the keys a split covers: on the RX 9060 XT the plain `attn_flash_sg` reads a
mean error against f64 of about -3.1e-6 at 16449 keys over 8 splits, and doubles
each time the split count halves (`attn_flash_few_rows_bias_by_split_count`). A
twin restarts the accumulator each block, so that error no longer compounds
inside it. It does not vanish: each block's rounding is still one-signed and the
blocks add. On the RX 9060 XT it removes 86 to 99% of the bias at the policy
split counts and leaves a small negative residual (-4.3e-7 at 16449 keys over 8
splits, resolved at 3.5 standard errors; +6.9e-8 at 8269 over 4 and -1.5e-7 at
32833 over 8, both unresolved) with no trend in the keys per split or the split
count and no monotone trend with depth in the pinned-split study; the per-row
pass sits at about -1e-8. That shape fits a per-block one-signed chain (the
within-block P.V chain, the score accumulate, the f16 rounding of P and exp are
the candidates; the data do not separate them). The twin is not unbiased. The
cost is one f32 add per O fragment per block; in the full-block arm P is loaded
once and the column tiles run outermost, so one tile is live at a time, and the
masked arm reloads P per column. The VGPR count, occupancy and (zero) spills of
each twin equal its plain build's on the RX 9060 XT under RADV. The
`attn_flash_few_rows_tests` gate runs both. For the twins it asserts, per cache
depth, a derived worst-case guard on the signed mean of `flash - per-row`, which
is wide and neither resolves the residual nor excludes the plain bias, and the
gate that carries the weight: where the plain build's mean error against f64 is
resolved (past 4 standard errors of zero, as on RDNA4) the twin must read below
it by more than 4 standard errors of both. On a device that rounds to nearest
the plain build shows no such bias, and the gate is printed, not asserted. A
partly broken twin whose residual falls between about 1e-6 and the plain level
passes both. The staged and dequant-in-flash builds (`attn_flash.stage`,
`attn_flash.dequant`), `attn_flash_cm2`, the non-warp `attn_flash_partial`
(`attn_flash.warp = false`), `attn_flash` and the other head dims have no twin
and keep their accumulate with the switch on. The throughput of the twins
against the plain builds is not measured yet, which is why no row turns it on.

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
an NVIDIA Ada or Blackwell run. Default: off.

`attn_nonfa.qk_warp` and `attn_nonfa.pv_warp` (both default `true`) pick the
8-warp builds of the non-flash cooperative-matrix attention prefill (prefills of
64 or more rows the flash tier does not take, such as head dims other than 128):
`attn_qk_warp` (BN=256) for Q·Kᵀ and, at a head dim that is a multiple of 128,
`attn_pv_warp` (BN=128) for P·V. Off, each stage takes its 4-warp build
(`attn_qk`, `attn_pv`).

`mla.sg_enabled` (default `true`) lets DeepSeek MLA attention take the subgroup
single-pass tier (`mla.comp`'s `-DMLA_SG` builds) on a device that can pin
`mla.sg_width`; off, it takes the scalar two-pass builds. The two are not
bit-identical (the tier's online softmax sums in another order).

`attn_split.decode_gqa_heads` (`auto`, 1, 2, 4, or a ladder) is how many query
heads of one KV group a workgroup of the decode split-K attention
(`attn_decode`) takes. At 1 each workgroup takes one head and one chunk of keys,
so the heads that share a KV head each load that chunk's K and V rows; at 2 or 4
(the `attn_decode_g2` and `attn_decode_g4` builds) each K and V row a workgroup
loads serves that many heads. It applies at head dim 128 without a sliding
window, where those builds exist; other layers take 1, and a layer whose heads
per KV head the value does not divide takes the largest of 2 and 1 that does.
The output is bit-identical to 1. It pays where a layer's K/V no longer fits the
device's last-level cache: on the RX 7900 XTX, Qwen3-8B decode at depth 32768 is
24.3% faster at 2 than at 1, on the Raphael iGPU Qwen3-1.7B at depth 8192 is
7.0% faster, on integrated Intel Xe1 Qwen3-0.6B is 11% to 43% faster at depths
16384 to 32768, and on the NVIDIA MX550 Qwen3-0.6B at depth 4096 is 3.5% faster
([`perf/vulkan-long-context.md`](perf/vulkan-long-context.md)). Default: `2`
(proven bit-identical cross-tier win across discrete AMD RDNA3, integrated AMD
RDNA2, integrated Intel Xe1, and NVIDIA MX550). `auto` selects the built-in
ladder `1@0;2@1;4@4` over the layer's K and V bytes together
(`kv_len · nkv · hd · element size · 2`) against `device.llc_bytes`: one head
while the K/V fits the cache, two from one cache's worth, four from four (two
query heads a KV head clamp the top step to 2; an unknown cache figure keeps 1).
An explicit `auto`, fixed value, or ladder in the tuning file, config,
`INFR_TUNE` or `--set` replaces the default. Built-in ladder rows override the
default where measured: `"2@0;4@4"` on the RX 9060 XT under RADV, and
`"1@0;2@1"` on integrated Intel Xe1 under Mesa ANV and on the NVIDIA MX550
(taking `1` while the layer fits cache and `2` past it, without `auto`'s `4@4`
step, which loses on those two devices).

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
`kernels.vulkan.i8_dot` (`INFR_NO_I8DOT`), like `kernels.vulkan.coopmat` and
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
when `auto` or a ladder is selected
([`plan/26-cache-aware-gpu-sizing.md`](plan/26-cache-aware-gpu-sizing.md));
`infr tune show` reads it too. It comes from the first of:

1. a setting: `INFR_TUNE=device.llc_bytes=<bytes>`,
   `--set kernels.vulkan.tune.device.llc_bytes=<bytes>` or
   `[kernels.vulkan.tune]` (0 says not known and turns the measurement off);
2. a device row holding the card's published figure: the RX 7900 XTX's 96 MiB
   and the RX 9060 XT's 32 MiB, under the AMD Windows driver and RADV, from
   AMD's product specifications (each row cites its page);
3. a measurement: a read-bandwidth sweep over buffers from 64 KiB to 1 GiB (or
   less: a fifth of the largest device-local heap, the device's largest storage
   buffer and allocation, and a quarter of the device memory free to the process
   after `kernels.vulkan.vram_limit`, so a `<= 4 GiB` discrete GPU leaves 20%
   idle headroom for OS/driver VRAM reserves and still completes a full cached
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
chosen from it, so the first such forward (`adapter::settle_llc_for_decode`)
settles it before recording, running the sweep then when no figure is kept yet.
`infr devices` prints a row, a setting or the kept figure without settling. A
figure is kept in `~/.cache/infr/vk-llc-<vendor>-<device>-<name-hash>.bin`
(beside the pipeline cache, keyed by the driver version and the device name)
only when the sweep found a positive drop and read up to its fixed limits, the
ones that do not move with load: a sweep the free memory cut short, or one that
found no drop, holds for that process only, and the next process to read the
figure measures again. Once a figure is kept, a later read takes it from there
until a new driver version, or until the file is deleted, which measures again.
`kernels.vulkan.pipeline_cache_disk = false` (`INFR_NO_PIPELINE_CACHE`) turns
the file off too: every process that reads the figure then sweeps.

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
about a second), and settle it before recording, as
`adapter::settle_llc_for_decode` does for the decode ladder. To measure a card
that has a row, bypass the row (`--set kernels.vulkan.tuning.disable=<row id>`).
The tuning hash leaves the measured figure out (see above). The sweep reads the
whole device's cache while nothing else runs, so on a card shared with other
work the cache a model can count on is smaller; a fixed value is the override
for that.

`gemm.mmq` (default `true`) is the non-coopmat tier's dense dp4a prefill GEMM
(the `native_gemm_mmq_*` tile, `NcGemm::Mmq`) and the coopmat tier's Q4_K
`matmul_mmq_q4k` arm. Off, a `Linear` the non-coopmat tier would give that tile
takes `gemm.kq_fma` where its plan covers the shape, else the fma warptile or
the scalar GEMV; the coopmat tier's Q4_K `Linear` keeps `native_warp_gemm`. It
is an additional AND with the older config keys: `kernels.vulkan.mmq`
(`INFR_NO_MMQ`) turns the coopmat arm off, and `kernels.vulkan.mmq_fallback`
(`INFR_NO_MMQ_FALLBACK`) turns the whole non-coopmat tier off.

`gemm.mmq_lo` runs the non-coopmat tier's int8 prefill GEMMs (the dense `mmq`
tiles and the dp4a K-quant GEMM) on two int8 codes per activation: the quantizer
also writes a second code for what the first leaves, and the GEMMs dot both, for
about 16-bit activation precision at the cost of a second int8 dot. A format
with a `-DACT_LO` build reads both codes in one dispatch; any other format
without a block-sum term runs its plain GEMM once per code. Default: off, since
one code is faster, except on an integrated Intel Xe1 GPU (Xe-LP and Xe-LPG)
under Mesa ANV, where a class row turns it on because one code fails gemma-3's
Int8 row there (`CHANGELOG.md`). Cooperative-matrix devices, the decode GEMVs
and the routed experts' GEMMs do not read it. The accuracy and the prefill cost
measured are in [`testing/gpu-tolerance.md`](testing/gpu-tolerance.md), "Two
int8 codes per activation".

`gemm.dp4a_kq` and `gemm.dp4a_kq_min_rows` control the non-coopmat tier's Q4_K,
Q5_K and Q6_K prefill GEMMs on the register-blocked int8-dot GEMM
(`native_gemm_dp4a_kq`) wherever its shape contract holds and
`m > gemm.dp4a_kq_min_rows` (`1..=4096`, default `64`); at or below that row
floor, or with `gemm.dp4a_kq = false`, they take the per-dtype
`native_gemm_mmq_*` tile instead, on one int8 code or on two (`gemm.mmq_lo`)
alike. Default: `gemm.dp4a_kq = true` (except on integrated Intel Xe1 under Mesa
ANV via `intel-xe-lp-anv-integrated-no-dp4a-kq` and on the NVIDIA MX550 via
`nvidia-mx550-no-dp4a-kq`, where table rows turn it off) and
`gemm.dp4a_kq_min_rows = 64`. `INFR_TUNE=gemm.dp4a_kq=false` turns it off
everywhere; it has no older spelling.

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

`split_k.min_k` (`128..=65536`, default `1024`) and `split_k.max_splits`
(`1..=32`, default `8`) set the minimum input width `k` eligible for coopmat
prefill GEMM split-K and the maximum K split count (`1` disables split-K),
alongside `split_k.fixed_grid`, `split_k.fill_per_cu`, and
`split_k.scale_by_cu`.

The EXL3 trellis kernels (`exl3_dequant`, the trellis to the exact fp16 rotated
weight for the f16 GEMM, and `exl3_mmv`, the decode GEMV over the trellis; plan
31 S7d) take four parameters, and `exl3.native` chooses whether a model uses
them. The native path (plan 31 S7d-3) runs `exl3_mmv` for one row and
`exl3_dequant` plus the f16 GEMM for more; `exl3_dequant.tiles`,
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
  and its decode at depth is faster. Measured at round 2 of S7d-3 on the Intel
  Xe1 (RPL-U, Mesa 26.3.1-arch1.3 ANV), Qwen3-0.6B EXL3 3.0 bpw,
  `infr bench <model> --dev Vulkan0 <cell> --json --set kernels.vulkan.tune.exl3.native=true|false`,
  two ABBA blocks of `-r 2` per cell (four runs per arm), under `gatr perf`
  (load 0.95 at the start, 0.02 at the end); means, `t/s`:

  | Cell                        | native | dense  | native/dense |
  | --------------------------- | ------ | ------ | ------------ |
  | pp512                       | 297.98 | 380.26 | 0.784        |
  | pp2048                      | 259.47 | 319.27 | 0.813        |
  | pp512 at d4096              | 166.55 | 188.32 | 0.884        |
  | pp512 at d16384 (ctx 17408) | 66.51  | 69.82  | 0.953        |
  | tg128 at d16384             | 6.86   | 6.75   | 1.017        |

  Not measured: d32768 (skipped for the Xe1's time budget, as a d16384 cell
  already takes minutes per run on the iGPU), the MX550's dense arm (the dense
  model does not fit its 2 GiB), and the RX 7900 XTX and RX 9060 XT. The min and
  max of every cell are in `B-EXL3-NATIVE-SPEED` (`docs/backlog.md`).

- `exl3.prefill_coopmat` (default `false` everywhere) lets the native path's
  multi-row linear take the f16 cooperative-matrix GEMM on a device that has it
  (`gemm_proj`, or `native_gemm_warp_f16_sk` split along k). The coopmat GEMM
  rounds the activations to f16 after the `suh` rotation, which spreads a first
  token's massive activation over every lane; off, the linear takes
  `native_gemm_fma_f16` (f32 activations, the same f16 `W_hat`), the GEMM a
  device without f16 cooperative matrices already runs. With
  `kernels.vulkan.mmq_fallback` off, the non-coopmat tier is off too and these
  rows take the per-row GEMV instead, slower. It reaches only this linear: no
  other model's GEMM choice changes. On the RX 7900 XTX (Vulkan0, RADV) with it
  on, `gpu_seam_tolerance_exl3_qwen3` fails at prefill position 0 and with it
  off passes (`B-EXL3-VULKAN-NATIVE`, `docs/backlog.md`). Its cost in prefill
  speed is not measured here.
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
  `hadamard` separately. Measured on `Qwen3-0.6B-exl3` (3.0 bpw), two ABBA
  blocks per cell under `gatr perf`:
  - **RX 7900 XTX (`Vulkan0`, Mesa 26.3.1-arch1.3 RADV, 96 CUs, `-r 3`, 1-min
    load 0.51 start / 0.44 end):** `tg128` 124.14 [123.99–124.23] → 131.71
    [131.69–131.75] `t/s` (`1.061x`), `tg128@d4096` 117.14 [116.97–117.25] →
    123.83 [123.74–123.96] `t/s` (`1.057x`), `tg128@d16384` 98.72 [98.55–98.87]
    → 103.30 [103.21–103.40] `t/s` (`1.046x`), `pp512` 8637.85 → 8643.45 `t/s`
    (`1.001x`, unchanged).
  - **Raphael iGPU (`Vulkan1`, Mesa 26.3.1-arch1.3 RADV, 2 CUs, `-r 3`, 1-min
    load 0.44 start / 0.31 end):** `tg128` 8.66 [8.66–8.67] → 7.62 [7.61–7.62]
    `t/s` (`0.879x`), `tg128@d4096` 7.85 [7.85–7.86] → 6.97 [6.97–6.97] `t/s`
    (`0.888x`).
  - **Intel Xe1 (`Vulkan0`, Mesa 26.3.1 ANV, `-r 2`, earlier build comparison in
    `B-EXL3-NATIVE-SPEED`):** `tg128` 16.99 → 15.81 `t/s` (`0.931x`),
    `tg128@d4096` 12.47 → 11.74 `t/s` (`0.941x`).
  - **NVIDIA MX550 (`Vulkan1`, NVIDIA 620.85.02, `-r 2`):** `tg128` 48.55 →
    46.50 `t/s` (`0.958x`). Not measured: RDNA4 (RX 9060 XT), Windows drivers,
    Intel Arc, newer NVIDIA.

`moe.int8_experts` (default `true`) is the routed experts' batched and paged
int8 expert GEMMs (`matmul_mmq_experts` and `matmul_mmq_experts_paged`) past
`moe.small_m`, on a device with an accelerated int8 dot; off, every MoE prefill
keeps the small-batch expert path at any row count. The seam reads it through
`Backend::moe_experts_int8` and holds such a model's prefill chunk at
`MOE_SMALL_M_CHUNK_CAP`, the rows that path was measured at, exactly as it does
for a device without the int8 dot (a full chunk through the path can hang the
GPU). `moe_mmq.*` only picks a tile inside the arms.

`moe_mmq.bm32_max_avg_rows`, `moe_mmq.wide_bn_max_k`, and
`moe_mmq.wide_bn_small_tile` control tile selection for batched MoE expert MMQ
GEMMs (`native_gemm_mmq_*_xp*`):

- `moe_mmq.bm32_max_avg_rows` (`0..=256`, default `24`) is the max average rows
  per active expert (`rows * n_used / n_expert`) selecting `BM=32` over `BM=64`
  (`0` disables `BM=32`).
- `moe_mmq.wide_bn_max_k` (`0..=65536`, default `1024`) is the max input width
  `k` for the `BM=64` expert tile to take the wide `BN=128` kernel (`_xp128`) on
  `Q4_K`/`Q6_K` (`0` disables `BM=64` wide-N).
- `moe_mmq.wide_bn_small_tile` (default `true`) controls whether the `BM=32`
  expert tile is eligible for the wide `BN=128` kernel (`_xp32w`) on
  `Q4_K`/`Q6_K`.

`gemm.mmq_wide` and `gemm.mmq_wide_min_m` select the wide, register-cached,
bank-conflict-free non-coopmat dp4a prefill MMQ GEMM (`native_gemm_mmq_wide`:
`Q4_K`, `Q6_K`, `Q5_0`, `Q8_0`, `Q2_0`, and `PQ2_0`, plain and `-DACT_LO`
two-code alike) when `gemm.dp4a_kq` does not take the shape. `gemm.mmq_wide`
accepts `off`, `128x64`, or `128x128` (default `off`; built-in rows set `128x64`
on integrated Intel Xe1 under Mesa ANV via
`intel-xe-lp-anv-integrated-gemm-mmq-wide`, on integrated AMD RDNA2 under
`AMD_PROPRIETARY` via `amd-proprietary-rdna2-integrated-mmq-wide`, and on the
NVIDIA MX550 via `nvidia-mx550-gemm-mmq-wide`). `gemm.mmq_wide_min_m`
(`1..=max`, default `65`) is the fewest rows `m` that take the wide tile;
smaller batches stay on the 64×64 `mmq` tile. Requires `in_f % 64 == 0`
(`in_f % 128 == 0` for `PQ2_0`), `out_f % bn == 0`, block-aligned weight offsets
(`256` for `Q4_K`/`Q6_K`, `128` for `PQ2_0`, `64` for `Q2_0`, `32` for
`Q5_0`/`Q8_0`), and shared memory within the device's limit.

Four parameters are not kernel choices; they decide a forward's default prefill
chunk height and how a forward is cut into submits, so that no submit runs long
enough for a driver's watchdog to reset the GPU and drop the work. That limit is
a time, about 2 s by default on both systems measured: Windows' `TdrDelay`, and
amdgpu's `lockup_timeout` on Linux (2000 ms, issue 94). Vulkan does not report
either, so the defaults assume it.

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
for. `device.submit_dispatches = 0` is the kill switch: one submit per forward,
nothing measured, and no cut from the work bound below either.

`submit.budget_ms` bounds work rather than dispatches, on every device and from
the first forward. Its default is 250 on an integrated GPU or a slow-class
device (the ones above that start with a dispatch cap) and 500 elsewhere. The
heavy prefill kernels estimate their GPU time before they are recorded: the
prefill GEMMs and the per-row GEMV over more than one row, and the non-coopmat
flash prefill attention (backlog B226 names the GEMMs that carry no estimate
yet). A dispatch estimated past the budget is cut into ranges of its workgroup
grid, each in a submit of its own, with output bit-identical to the whole
dispatch; and a submit is closed at the next op boundary once the work recorded
into it reaches the budget. So the budget is where cutting starts, not a
ceiling: a submit that was just under it takes one more op and can hold about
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
units). The prior is meant to be pessimistic, so a device's first forward is cut
more than it needs, not less, and only what the GPU measured replaces it, in two
ways. A dispatch estimated at a thirty-second of the budget or more is timed,
and the kernel's rate is the slowest of its last four such samples, with the
prior counted for the ones it does not have yet: one slow reading is forgotten
after four more, and the rate only comes down when four in a row read faster,
from the first sample on. And the GPU time of every submit of a forward is set
against the estimate of the kernels in it that have no timed dispatch, as if
they had taken all of that time: when even so they ran faster than estimated,
they are scaled to it by one shared factor. Taken together, in the mix that
submit ran, those kernels are then never estimated under what was measured; one
of them that is slower against its prior than the others can still come out too
fast, within the bound below. A submit that ran slower changes nothing, and one
made mostly of timed kernels corrects nothing.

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

What that costs is in [plan 12](plan/12-low-capability-vulkan.md), with the
runs: the bound holds a kernel's estimate above its real time wherever the
kernel is more than that much faster than its prior, which is extra cuts, not
lost work. On the integrated GPU measured the int8 GEMMs and the flash attention
are, so its estimates read about twice the GPU time and a `pp512` forward of
Qwen3-1.7B is cut by work where the dispatch cap cut it before, at the same
number of submits and the same throughput. On the RX 7900 XTX a small or
mid-sized model's forward at the default batch takes no cut. SmolLM3-3B at
`-u 4096`, which really runs longer than the budget, takes two cuts on every
pass: one is owed, the other comes from its estimate standing above the real
time.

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
RADV (the figures are in the changelog and in backlog B227 and B228; Linux
headless is not measured yet). An integrated GPU defaults to `graphics` unless a
table row for its driver says otherwise (the AMD Windows driver's sets `auto`):
under RADV the compute ring's hang budget measured tighter on one.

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
rows = false              # INFR_TUNE_NO_ROWS: generic defaults only, no table rows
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
