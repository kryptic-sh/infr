# Device, queue, memory, logits, and submit tuning

Vulkan tuning parameters for device subgroup preference, last-level cache
sizing, queue family selection, VRAM budgets/reserves/pools/arenas, decode
logits placement, and submit splitting / work bounds (`device.*`, `linear.*`,
`queue.*`, `memory.*`, `logits.*`, `submit.*`). See
[`../kernel-tuning.md`](../kernel-tuning.md) for resolution levels, CLI
inspection, and overrides.

## Device subgroup preference and last-level cache (`device.*`)

### `device.sg_pref`

- **Type / default:** `{16, 32}`, default `16` (or the minimum, if above 16)
  when the device can pin 16 or less, else `32`. A `16` on a device that cannot
  pin 16 falls back to `32` (reported by `infr tune show` and reflected in the
  banner hash).

Subgroup width the decode GEMV and reduction kernels that take one are pinned to
(the dense subgroup GEMV `gemv_sg.width` has its own parameter that follows this
one).

### `device.llc_bytes`

- **Type / default:** `0..=u64::MAX`, default `0` (meaning measured at runtime
  when needed; `0` explicitly configured disables the sweep).

The GPU's last-level cache size in bytes, used by cache-aware tuning choices
(e.g., `attn_split.decode_gqa_heads` with `auto` or a ladder,
[`perf/vulkan-decode.md`](../perf/vulkan-decode.md)). On discrete RDNA2+ AMD
GPUs this is the Infinity Cache; elsewhere the bandwidth sweep finds the last
cache knee (~0.44 MiB on Raphael iGPU, ~29 MiB across L3/CPU LLC on Xe1 RPL-U,
~1.2–1.4 MiB on NVIDIA MX550). Resolved from the first of:

1. An explicit setting (`INFR_TUNE=device.llc_bytes=<bytes>`, `--set`, or
   `[kernels.vulkan.tune]`; `0` disables measurement).
2. A device row with published specs (RX 7900 XTX `96 MiB`, RX 9060 XT `32 MiB`,
   under AMD Windows and RADV).
3. A runtime read-bandwidth sweep (64 KiB up to 1 GiB, capped at 1/5 largest
   device-local heap, max storage buffer/allocation, and 1/4 free VRAM after
   `max_vram`; four sizes per doubling, fastest of three 256 MiB reads, halfway
   knee between cache and memory rates). Settled lazily on first read
   (`infr tune show` or `settle_llc_for_decode` before a decode graph using a
   ladder; `infr devices` prints without sweeping) and cached in
   `~/.cache/infr/vk-llc-<vendor>-<device>-<name-hash>.bin` unless disabled by
   `kernels.vulkan.pipeline_cache_disk = false` (never cached when cut short by
   free memory or showing no drop). Reading the cache file while skipping writes
   was considered and declined (`3bef0ce8`).

Do not read `VulkanBackend::llc` while segments are in flight (the sweep submits
its own command buffers and shares the backend GPU-time counter). To sweep a
card that has a device row, bypass the row with
`--set kernels.vulkan.tuning.disable=<row id>`.

**Sweeps (2026-12-02, moved from device pages):**

- **RX 7900 XTX (`perf/devices/rx7900xtx-radv.md`, Mesa RADV 26.3.1, rows
  bypassed):** knee `100.26 MiB` (row is `96 MiB`; AMD Windows five runs read
  `98.67`–`100.50 MiB`), `3399 GB/s` in cache vs `846 GB/s` from memory (`3326`–
  `3359` vs `839`–`851 GB/s` under AMD Windows), 57 sizes in `0.07 s`.
- **Raphael iGPU (`perf/devices/raphael-radv-ddr5-6000-64gb.md`, Mesa RADV):**
  `463,621 bytes` (knee `0.44 MiB`), `198 GB/s` in cache vs `64 GB/s` from
  memory (two-step curve: `~190 GB/s` up to `0.25 MiB`, `85`–`90 GB/s`
  `0.7`–`1.4 MiB`, `63 GB/s` from `2.8 MiB`; AMD Windows six runs
  `0.33`–`0.41 MiB`).

## Linear activation lineup (`linear.*`)

### `linear.lineup`

- **Type / default:** `{"auto", "float", "int8"}`, default `"float"` when
  `!dot_accelerated`, else `"auto"`.

Activation lineup for quantized `Op::Linear` and `Op::MoeFfn` lowering: `float`
keeps prefill, decode, multi-row (`m = 2..=16`), MTP verify, and resident/paged
MoE on f32 activations with no int8 dp4a or int8 cooperative-matrix routes (and
turns on `gemm.kq_fma` and `gemv.kq_fma` unless individually overridden); `int8`
allows int8 activation paths when hardware supports them; `auto` chooses `float`
without an accelerated packed int8 dot and `int8` otherwise.

**Discrete Intel Xe1 measurement (Arc A770, Mesa 26.2.4 ANV, `#208`, `3b96386`,
`@netkid4ever`):** `linear.lineup = "float"` is clearly slower than `int8` even
with `mmq_lo=true` (`gemma-4-E4B-it`: `477.4 / 39.2 t/s`; `Qwen3-1.7B`:
`1594.6 / 94.6 t/s`), so discrete Xe1 keeps `auto` (`int8`).

## Queue family selection (`queue.family`)

### `queue.family`

- **Type / default:** `{"auto", "compute", "graphics"}`, default `"auto"` on
  discrete GPUs and `"graphics"` on integrated GPUs; built-in row
  `amd-proprietary-integrated-compute-queue` sets `"auto"` on integrated GPUs
  under the AMD Windows driver.

Selects which Vulkan queue family inference submits work to:

- **`auto`:** picks a compute-only family that writes timestamps
  (`timestampValidBits > 0`) when available, else the universal graphics+compute
  family. Keeps the desktop compositor responsive while a model runs (e.g., an
  RX 580 under RADV held 130 fps in glxgears through a prefill that dropped
  `graphics` to 7 fps).
- **`compute`:** asks for a timestamp-capable compute-only family by name,
  logging a warning if falling back to the universal family.
- **`graphics`:** always picks the universal family (higher throughput on some
  cards at the expense of desktop lag while a forward runs).

The startup log and `infr tune show` print the resolved value and picked family
index. Display detection was **considered and declined** (owner, 2026-11-22):
the user knows whether a machine is headless or driving a display. On amdgpu,
`lockup_timeout` defaults to 2000 ms across rings (`[GFX,Compute,SDMA,Video]`),
so `submit.budget_ms` treats both queues under the same ~2 s reset assumption.

**Measured queue costs (2026-11-22 to 2026-12-02):**

- **Windows (AMD proprietary, Qwen3-1.7B `Q4_K_M`, 6 interleaved rounds):** on
  RX 7900 XTX (`perf/devices/rx7900xtx-amdwin.md`), `compute` cost `4.2%` of
  decode and `1.1%` of prefill; on Raphael iGPU
  (`perf/devices/raphael-amdwin-ddr5-6000-64gb.md`), `27.12` vs `27.12 t/s`
  decode and `230.94` vs `230.84 t/s` prefill (desktop responsiveness and which
  GPU drove the display were not recorded;
  [`compute-queue-on-linux`](../backlog/compute-queue-on-linux.md)).
- **Linux headless vs desktop (RADV, Mesa 26.3.1, `a66f3d06` & 2026-12-02,
  Qwen3-1.7B `Q4_K_M`):**
  - RX 7900 XTX headless (`graphics` -> `compute`): `tg128` `476.53` ->
    `466.97 t/s` (`-2.0%`), `pp512` `15155.32` -> `15122.66` (`-0.2%`).
  - RX 7900 XTX desktop (Hyprland): `tg128` `476.02` -> `466.11` (`-2.1%`, and
    `466.1` -> `463.2` `-0.6%` on 2026-12-02), `pp512` `14805.47` -> `14718.94`
    (`-0.6%`). The ~2% decode cost on XTX under RADV is present both headless
    and with a desktop.
  - Raphael iGPU (RADV): `tg128` `28.84` -> `28.86` headless, `28.66` -> `28.66`
    desktop; `pp512` `240.44` -> `240.28` headless, `239.25` -> `238.97` desktop
    (within spread).

**Recipe and checks for an unmeasured GPU:** run at least 6 interleaved rounds
of
`INFR_TUNE=queue.family=graphics|compute infr bench $M --dev $DEV -p 512 -n 0 -r 1 --json`
and `-p 0 -n 128 -r 1 --json` (both headless and desktop), verify
`timestampValidBits > 0` in the startup log, verify `INFR_PROF_OPS=1`
`device total` is slightly under wall time (`512 / t_s`), run
`work_split_parity` and `first_forward_split`, and check the driver's per-ring
watchdog timeout.

## VRAM budgets, reserves, upload, placement, and pool blocks (`memory.*`)

### `memory.wddm_budget_pct`

- **Type / default:** `1..=100`, default `85`;
  `amd-proprietary-rdna4-wddm-budget-90` sets `90` for RDNA4 under AMD Windows.

Share (in percent) of each device-local heap that a Windows discrete device's
memory budget is held at (`100` disables the cap). Read only on Windows on a
discrete device reporting `VK_EXT_memory_budget` (`infr tune show` notes when
inactive; info log when below idle driver budget).

### `memory.guard_headroom_mib`

- **Type / default:** `0..=4096`, default `256`.

Headroom in MiB below the true heap shared by the allocation guard and
VRAM-first KV placement (`VramInfo::guard_headroom`), covering allocation slop
and driver-internal memory.

### `memory.post_kv_reserve_mib`

- **Type / default:** `0..=4096`, default `256` (the `181 MiB` measured on RX
  7900 XTX during a deep gemma-4-31B prefill, rounded up).

Device memory in MiB a live session commits after its KV cache (compute
pipelines, descriptor pools, command buffers), held back from the post-load
context re-clamp and placement budgets (`VramInfo::post_kv_reserve`).

**MX550 reserve sizing and fit-to-request findings (2026-12-09 to 2026-12-16,
driver 620.85.02):**

- An earlier `32 MiB` MX550 row passed shallow `vram_limit_tests` (`20/20`)
  after stopping the count of the drained upload staging ring, accounting for
  GPU page-table buffer slack (`kv_stays_in_vram`), and moving BAR ring doubling
  to `system`. However, deep fills (`-d 16384` on `Qwen3-0.6B` and
  `Ternary-Bonsai-1.7B`) and
  `a_fitted_ctx_fills_to_its_length_without_a_guard_refusal` failed mid-prefill
  at `32 MiB`, so the row was removed and MX550 returned to `256 MiB`.
- Before fit-to-request, bisection placed the smallest passing MX550 reserve in
  `(214, 228] MiB`; with fit-to-request (`5800d299`, sizing refused shared
  blocks to the request), the smallest passing reserve dropped to
  `(124, 128] MiB`, while the generic default stays `256 MiB` (target reserve
  `140`–`170 MiB`).
- **Pre-load vs post-load and KV format pricing (2026-12-13):** KV precision is
  never lowered automatically; pre-load checks (`refuse_unallocatable_kv`,
  `refuse_spill_short_of_room`) and placement read the same `kv_fit_fmts()`,
  spilling to system RAM when armed or refusing cleanly.
- **Unified-memory budget drift (Xe1 Mesa ANV 26.3.1, 2026-12-13 to
  2026-12-14):** `retry_if_moved` and `usable_room` absorb up to `28`–`113 MiB`
  `VK_EXT_memory_budget` drift across weight loads under churn
  ([`unified-budget-drift-tests`](../backlog/unified-budget-drift-tests.md)).

### `memory.weight_overhead_bp`

- **Type / default:** `0..=10000`, default `200` (`2%`, covering the `0.8%`
  measured on RX 7900 XTX); `nvidia-mx550-weight-overhead` sets `31` on MX550.

Share in parts per ten thousand (`VramInfo::weight_overhead_bp`) added to
`weight_arena_floor` and to a streaming or paged arena by every pre-load fit,
streaming/paged grant, and spill budget for what is committed past the floor and
driver overhead during weight load. A resident weight load is never priced below
what the arena's first-fit commits for its uploads (`weight_arena_price`),
whatever this share says.

**MX550 measurement (`weight_commit_over_floor_by_model`, driver 620.85.02,
three byte-identical runs):** `heapBudget` rose `983,040` bytes on every load:

| Model                        | Over the floor (bytes) | bp    |
| ---------------------------- | ---------------------- | ----- |
| Qwen3-0.6B `Q4_K_M`          | +300,032               | 7.58  |
| Qwen3-1.7B `Q4_K_M`          | +600,064               | 5.32  |
| Qwen3.5-0.8B `Q4_K_M`        | +1,126,400             | 20.70 |
| Ternary-Bonsai-1.7B Q2_0_g64 | +718,848               | 14.67 |
| Ternary-Bonsai-4B Q2_0_g64   | +1,947,136             | 16.46 |
| Ternary-Bonsai-2-2B Q2_0     | +1,671,168             | 30.63 |

`30.63` rounded up gives row `31` (Ternary-Bonsai-8B did not fit and no MoE was
cached).

### `memory.staging_ring`

- **Type / default:** `{"auto", "bar", "system"}`, default `"auto"`.

Chooses where the weight-load upload staging ring (four 32 MiB slots,
`RING_SLOT_BYTES == DEDICATED_MIN`) lives:

- `auto`: uses `system` only where the driver itself reports a small separate
  BAR heap's raw `heapBudget` below its size and the guard prices the ring at
  twice its bytes (NVIDIA MX550, 246 MiB BAR, driver 620.85.02), and `bar`
  elsewhere (Windows `wddm_budget_pct` alone or ReBAR never moves it).
- `bar`: device-local host-visible heap (falls back to `system` per slot if it
  does not fit).
- `system`: host-visible system memory outside device-local memory (priced at 0
  in discrete context fits; fails if no such memory type exists).

On MX550 (620.85.02), BAR ring fills at `5.03 GB/s` vs `3.74 GB/s` in system
memory; full Qwen3-1.7B `Q4_K_M` load took `0.780`–`0.857 s` in BAR vs
`0.820`–`0.847 s` in system (~4% slower). Does not move pager or dense stream
rings.

### `memory.upload`

- **Type / default:** `{"auto", "direct", "staged"}`, default `"auto"`.

Chooses how host weight bytes reach device-local memory:

- `auto`: direct mapped writes through a full-VRAM Resizable BAR heap on
  discrete GPUs (`DEVICE_LOCAL | HOST_VISIBLE` on a heap at least as large as
  the largest device-local heap, never on a small BAR window), and staged
  uploads through host-visible system RAM otherwise.
- `direct`: forces direct mapped writes on any device-local host-visible heap
  (including small BAR windows), falling back per allocation to staged
  device-local memory when capacity/budget runs out and issuing atom-aligned
  flushes/invalidates when lacking `HOST_COHERENT`.
- `staged`: keeps weights in unmapped device-local memory and pins staging
  buffers and the weight-upload ring to system RAM. Pager arenas, activations,
  and KV caches stay in unmapped device-local memory under all three modes.

### `memory.placement`

- **Type / default:** `{"auto", "device_local", "system"}`, default `"auto"`
  (resolves to `device_local` on every built-in device; `system` is opt-in).

Chooses which memory weights, KV cache, and activations live in on an integrated
GPU:

- `device_local`: places them in device-local memory, folding unified-memory
  overflow into `MemoryPlan` as per-allocation fallback.
- `system`: places them in host-visible non-device-local system memory
  (preferring uncached `HOST_VISIBLE | HOST_COHERENT`, falling back to
  `HOST_CACHED` and then per-allocation to device-local when full) and disables
  MoE paging, dense streaming, and the host tier. No-op (resolves to
  `device_local`) on discrete GPUs and single-heap iGPUs (e.g., Intel Xe1 ANV).

**Ryzen 9 9950X3D RDNA2 iGPU ABBA (Mesa RADV 26.3.3, `25f3a9b5b`):**
`device_local` beat `system` on every cell: Qwen3-0.6B `Q4_K_M` `tg128@d0`
`78.39` vs `60.19 t/s` (`+30.2%`), `pp512@d0` `638.73` vs `621.99` (`+2.7%`);
Qwen3-1.7B `Q4_K_M` `tg128@d0` `30.40` vs `23.28` (`+30.6%`), `pp512@d0`
`247.45` vs `239.89` (`+3.2%`), deciding the `device_local` default despite
equal raw read bandwidth
([`perf/vulkan-uma-memory.md`](../perf/vulkan-uma-memory.md)).

### `memory.block_min_mib` and `memory.block_max_mib`

- **Type / default:** `1..=4096` each, defaults `4` and `256`
  (`pool::MIN_DEVICE_BLOCK` / `pool::MAX_DEVICE_BLOCK`).

Block schedule of the Vulkan pool (`heapr`) for non-host-visible memory types:
first shared block is `block_min_mib`, each further open block doubles it (at
most 7 times), capped by `block_max_mib`, `maxMemoryAllocationSize`, and heap
size. Buffers `< 32 MiB` (`DEDICATED_MIN`) larger than the next block get a
dedicated-sized shared block; `>= 32 MiB` buffers are dedicated. If the guard
refuses a shared block, the pool retries once at the buffer's exact size
(advancing the schedule). Host-visible types keep their 4 to 64 MiB schedule.

### `memory.retain_mib`

- **Type / default:** `0..=65536`, default `0`.

MiB of emptied shared blocks per non-host-visible device-local memory type kept
open across forwards (ReBAR/UMA host-visible types keep only their last block).
A type with one open block always keeps it; `0` keeps only that last block.
Forced to `0` on devices without `VK_EXT_memory_budget` (`infr tune show` says
so). Kept bytes appear as `empty kept` in `INFR_PROF_VRAM=1`, count as
reclaimable room (`VramInfo::held`), and are destroyed before retrying refused
allocations.

### `memory.act_arena`

- **Type / default:** `bool`, default `true` on every device.

Packs a static forward's used `Internal` activation tensors and `ScratchPool`
scratch (including batched MoE routing and DeltaNet split-scan scratch) into one
lifetime-planned arena buffer (`infr_core::graph::plan_arena_with_scratch`),
explicitly zeroing only tensors read before a clean full write and falling back
to `Internal`-only or separate buffers past `maxStorageBufferRange`.
`Recorder::sync` places barriers by byte range so non-overlapping views do not
stall each other. Validated bit-identical across Qwen3-8B, Qwen3-30B-A3B,
gemma-3-12b, Qwen3.5-4B-MTP, and LFM3-1.7B on RX 7900 XTX (`Vulkan0`, RADV):
`pp2048` `+0.1`–`+0.2%`, `tg128` within `0.2%`, activation reserve down `~55%`
on Qwen3-8B and `~64%` on Qwen3-30B-A3B.

## Decode logits placement (`logits.decode_row`)

### `logits.decode_row`

- **Type / default:** `{"auto", "direct"}`, default `"auto"`; built-in row
  `radv-rx7900xtx-logits-direct` sets `"direct"` on RX 7900 XTX under RADV.

Chooses where the LM head writes a session's decode logits row (per-call outputs
— prefill tap, MTP verify batch and head — always write host buffer; output is
bit-identical):

- `auto`: writes a device-local buffer copied once per host-read row (in-graph
  `Op::Copy` on host-sampled decode steps, else `HostLogits::read`), unless the
  `Readback` buffer is itself mapped device-local memory (Intel Xe1 iGPU), which
  is written directly. (Raphael iGPU's `Readback` copies at no measured cost.)
- `direct`: always writes the host buffer directly, with no device copy and 0
  device bytes priced in context fit.

On RX 7900 XTX under RADV, writing VRAM (including BAR-mapped VRAM) costs ~160
us on the critical path vs ~80 us writing host memory, losing overlap with
surrounding work (`Qwen3-0.6B Q4_K_M` `tg128` `618.75` -> `653.96 t/s`).

## Submit splitter and work bounds (`submit.*`)

These parameters protect against driver watchdog resets (~2 s default on Windows
`TdrDelay` and Linux `amdgpu.lockup_timeout`) and tune chunking:

### `submit.initial_dispatches`

- **Type / default:** `0..=usize::MAX`, default `128` on integrated GPUs, `64`
  on discrete slow-class GPUs (`!matrix_units && !dot_accelerated`, or
  wave64-only, or unknown), and `0` otherwise (`0` = no dispatch cap).

Initial dispatch cap per submit before any forward has been measured; after each
forward the splitter lowers the cap to keep submits at ~250 ms (never below 16)
and never raises it. Where the default is `0`, prefill and decode each have a
cap of their own, so a slow prefill does not split the decode after it
([`dispatch`](../internals/dispatch.md#the-dispatch-cap)). Setting
`submit.initial_dispatches` explicitly (via a tuning row, tuning file,
`[kernels.vulkan.tune]`, `INFR_TUNE`, or `--set`) overrides the starting cap
(applying to decode as well on slow-class discrete devices), and an explicit `0`
(distinguished from the derived discrete `0` default) is the kill switch that
prevents measurement from arming the splitter and disables the work bound.

An explicit value does not pin the cap: the splitter still lowers it from there.
The owner kept it so on 2027-01-02, as the safer choice over letting a user hold
submits longer than the measured loop allows.

### `submit.early_dispatches`

- **Type / default:** `0..=usize::MAX`, default `64` (`0` = off).

Not a safety bound but a head start: a resident forward submits its open segment
once at the first op boundary reaching this many dispatches so the GPU starts
while the host records the rest (ignored if a cut between ops already happened,
in decode replay/chained decode, or when `prof.stages`/`prof.ops` is on; paged
forwards use `paging.early_submit_dispatches`, [`../config.md`](../config.md),
and measurements are in
[`../internals/vulkan-memory.md`](../internals/vulkan-memory.md#the-early-submit-of-a-resident-forward)).

### `submit.budget_ms` and `submit.prior_gflops`

- **`submit.budget_ms`:** `0..=60000`, default `250` on integrated or slow-class
  devices, `500` elsewhere (`0` turns off the work bound; the dispatch-count
  splitter still applies).
- **`submit.prior_gflops`:** `1..=u32::MAX`, default `8` GFLOP/s per compute
  unit (`16` when unknown).

Heavy kernels (prefill GEMMs, multi-row per-row GEMVs, non-coopmat flash
prefill, and MLA at any row count; gaps listed in
[`../backlog/work-bound-gaps.md`](../backlog/work-bound-gaps.md)) estimate GPU
time before recording using learned per-kernel throughput or
`submit.prior_gflops` (scaled up for int8 dot / matrix units, down for MLA;
[`../internals/dispatch.md`](../internals/dispatch.md), "The work model"). A
dispatch past `budget_ms` is cut into workgroup-grid ranges in separate submits
(bit-identical), and a submit closes at the next op boundary once estimated work
reaches `budget_ms` (so a submit holds up to ~`2 * budget_ms`). Learned rates
are capped at `3x` prior (`250 ms` budget) / `2x` prior (`500 ms` budget) on the
fast side and `1/64x` on the slow side so a bad reading cannot defeat the
watchdog.

### `submit.ubatch_rows`

- **Type / default:** `16..=4096`, default `1024` on discrete GPUs and
  `infr_core::integrated_ubatch_rows(compute_units)` (`128` at `<= 2` CU or
  unknown, scaling with CU up to `1024`) on integrated GPUs;
  `intel-xe-lp-anv-integrated-submit-ubatch-rows` raises integrated Intel Xe1
  under Mesa ANV to `256` (`+3.1%` to `+19.2%` across `Qwen3-0.6B`, `1.7B`,
  `gemma-3-1b-it`).

Default prefill chunk height (rows per forward) when `device.ubatch` /
`INFR_UBATCH` / `--ubatch` is unset; adaptive VRAM placement and multi-GPU
merging may still clamp lower.

## DiffusionGemma sampler reduction layout

DiffusionGemma's `Op::EbSample` (`dg_eb_sample.comp`) is folded into the denoise
graph since the one-read rewrite, so the sampler reduction runs in the same
submit as the forward (`build_graph`'s `eb_sample`); its draw upload and small
readbacks are session buffers (`SeamKv::eb_bufs`), not per-step allocations.

The one-pass loop over the row's `WG_X` contiguous chunks (256 on a device that
admits a 256-thread workgroup) is written warp-cooperatively: a warp owns `P_SG`
chunks and its lanes stride one chunk by the subgroup width (coalesced loads),
reducing the chunk's online `(max, sum_e, sum_ez)` and lowest-index argmax with
subgroup ops. The earlier one-thread-per-chunk layout (thread `t` sequentially
scanning `[t*csz, (t+1)*csz)`) was tried and declined: its 4 KB-strided
per-thread streams plus the max-dependent branch are latency-bound and measured
11.2 ms/step on the RX 7900 XTX (RADV 26.3.3), 2× the old three-pass kernel. The
warp-cooperative layout measures 0.60 ms/step (one 268 MB read, 30.0 ms over 50
calls against 293.7 ms for the three-pass version); the selected chunk's rescan
is staged over contiguous sub-blocks summed in index order so the draw stays
deterministic. Measurements and the rest of the slice are in
[`../plan/diffusion-gemma-beyond-vulkan.md`](../plan/diffusion-gemma-beyond-vulkan.md).

## DiffusionGemma canvas step kernel (`dg_canvas_step`)

`Backend::canvas_step` runs one entropy-bound canvas step's acceptance, renoise
choice, canvas update and adaptive stop test in a 256-thread workgroup
(`dg_canvas_step.comp`, `Backend::device_canvas_step(rows)` gating it): the loop
it serves is `infr_core::eb_step`'s, and `infr_core::eb_step::canvas_step` is
the reference the host loop and the CPU backend run. The arithmetic is the
reference's exactly:

- the entropy order is Rust's `total_cmp` order with ties by ascending position:
  the f32 bit pattern maps to an ascending u32 key (`~bits` when the sign bit is
  set, else `bits | 0x8000_0000`), which puts `-NaN < -inf < … < +inf < +NaN` in
  ascending order as the reference's sort does, and a bitonic sort over the
  `(key, position)` pairs in shared memory reproduces a stable sort's order;
- the cumulative bound sums in **f64**, the host's own operation sequence:
  `cum = cum + double(e)`, then `(cum - double(e)) <= double(bound)`, stopping
  at the first rejection. `cum <= bound` would differ by up to an ulp, which is
  why the kernel needs `shaderFloat64` (the device feature is enabled at device
  creation when present, and a device without it keeps the host step). A NaN or
  infinite entropy and a NaN or infinite bound follow the host's ordered
  comparison — a non-finite entropy stops the scan, a NaN or `-inf` bound admits
  nothing, a `+inf` bound admits every finite entropy — and the kernel tests
  those f32 inputs directly, because RADV answers a comparison of a NaN `double`
  true ([`known-issues`](../known-issues.md), "RADV accepts a NaN in an ordered
  double comparison");
- the mean entropy sums in f32 in index order and divides by the row count, so
  the confidence test is the host's bit for bit;
- `stable` compares the whole argmax canvas with the previous step's (only once
  a previous step exists in the block), `held` counts consecutive stable steps,
  and the block stops when `held >= stability_threshold` and the mean entropy is
  below the confidence threshold.

The kernel is subgroup-free (`local_size_x = 256`, class C5b) and takes a canvas
of up to `infr_core::eb_step::MAX_ROWS` (256) rows, one per thread; it is
dispatched as its own submit right after the step's forward, one dispatch per
step, so the step's logits still never leave the device.

The buffers a step writes are a ping-pong pair per field (`SeamKv::eb_bufs`):
`argmax[step % 2]`, `accepted[step % 2]`, `state[step % 2]` (the `[STATE_WORDS]`
f32 words a driver reads back) and the next canvas's ids in
`canvas[1 - step % 2]`, which the next step's `Op::EmbedGather` reads. That is
what lets the driver enqueue step `s + 1` before it reads step `s`'s stop flag:
the speculative step overwrites nothing the unread state or the host's readback
needs, and on a stop its draws are taken back from the snapshotted generator
(`Rng::restore`) along with the ping slot and sampler statistics its forward
moved, so `DeviceBlockResult::rng_state` carries only the executed steps' draws.

The driver's per-step readback — the `[STATE_WORDS]` state words and the argmax
canvas from the host-mapped buffers, plus the accepted mask where a renderer
hook is attached — happens in `denoise_block_on_device` after `denoise_forward`
returns, so `INFR_PROF_STAGES`'s `dl` stage (and its `total`) leaves it out: the
bench reads `dl 0.000 s` for the device path while those two or three small
mapped reads still run every step. The per-step wall time and the op profile's
whole-step device total bracket it.

`Backend::device_canvas_step` answers `false` on Metal (no f64 arithmetic) and
the session keeps the host step, which is the same reference; the multi-GPU
Vulkan wrappers do not forward the hook and fall back to the host loop the same
way. The gate is `runner::device_step_loop`, and it also requires the
experimental `kernels.exp_device_step_loop` (`INFR_EXP_DEVICE_STEP_LOOP`), **off
by default**: measured ~0 on the full-schedule bench and a wasted speculative
step on each block that stops early (−9.6% decode on a 7-step block), so the
default path keeps the host loop
([`plan`](../plan/diffusion-gemma-beyond-vulkan.md), S9).

## Experimental sparse self-conditioning (`exp_sparse_sc`)

`Op::ExpSparseSoft` (`exp_sparse_sc.comp`, the experimental
`kernels.exp_sparse_sc` / `INFR_EXP_SPARSE_SC` knob, off by default and selected
by no table row) replaces DiffusionGemma's dense full-vocab SC softmax and
`sc_embT` GEMM. One 256-thread workgroup per canvas row streams the row for its
softmax normaliser and a 256-bin histogram of the top bits of the
order-preserving float key, narrows the threshold bucket one byte per pass until
the top-`k` count is certain (at most four passes, usually two), collects the
`k` candidates, sorts them and writes `p_k = exp(z_k - m) / Z` and
`dropped = max(0, 1 - Σ p_k)`, then gathers those `k` embedding rows from the
row-major f16 table (read as 32-bit words) and sums `p_k · E_k` per column. The
kernel is subgroup-free (`local_size_x = 256`, `tuning/classes.rs` class C5b),
so it carries no `params.glsl`.

The dropped mass is the accuracy statement: a row's sparse soft-embed error is
bounded by `dropped · max_v ||E_v||_2`, logged each step the knob is on along
with `dropped_max`. On the RX 7900 XTX (RADV 26.3.3,
`diffusiongemma-26B-A4B Q4_K_M`, the max embedding-row norm is `6.5335`) the
bench (`-p 0 -n 128 -r 1`) measures `exp_sparse_sc` at 2.0 ms/step (95.4 ms over
48 calls) against `lin_vocab_in` 20.5 ms/step and `softmax_dyn` 1.9 ms/step
(measured before S4 fused the dense pair into one `sc_embT` GEMM, see the plan):
device total 4.54 → 3.53 s, gen128 28.6 → 36.6 t/s. A greedy 64-token prompt run
has bounds 0.0013–0.188 over its 6 steps and produces the dense run's tokens;
the bench's random canvases reach a bound of 2.44 (dropped mass 0.373), which is
why the knob stays off. Details are in
[`../plan/diffusion-gemma-beyond-vulkan.md`](../plan/diffusion-gemma-beyond-vulkan.md).

## DiffusionGemma session start on the device (`embed_transpose`)

`embed_transpose.comp` (`Backend::build_sc_embt`, picked where
`Backend::embed_transpose(dtype, n_embd, vocab)` answers yes) builds the
transposed f16 `sc_embT` weight (`[n_embd, vocab]`) straight from the resident
`token_embd` table: `dst[e, v] = f16(table[v, e])`. One workgroup per (64-token
tile, 32-element sub-block) — lane `l` decodes token `v = tile*64 + l`'s
sub-block through `native_decode.glsl`'s `dqblk` (the same per-format decode
`embed_gather` reads, `-DFMT_*` per table dtype, read from the arena by device
address: the STREAMED build only) and writes its 32 f16 values down column `v`,
so each of the 32 stores is coalesced across the 64 lanes. It is subgroup-free
with a fixed 64-lane workgroup (`tuning/classes.rs` class C5a), so it carries no
`params.glsl`.

The f16 cast is `float16_t(x)` (`OpFConvert`, round-to-nearest-even) rather than
`packHalf2x16`: RADV lowers `packHalf2x16` to the round-toward-zero pack
instruction, which on a midpoint-heavy f32 table differed from the host
`half::f16::from_f32` on 136 of 320 entries (truncating values below the
midpoint, not only ties). With the cast, f16 and f32 tables are bitwise the host
transpose, and a Q6_K table matches the GPU's own `embed_gather` decode bit for
bit and the host dequant's f16 rounding except at exact zeros with a negative
scale (`dsc · 0 = -0.0` against the host's `a + (-a) = +0.0`).

On the RX 7900 XTX (RADV 26.3.3, `unsloth/diffusiongemma-26B-A4B-it-GGUF`
`Q4_K_M`, `ne = 2816`, `vocab = 262144`) the single `embed_transpose_q6k`
dispatch measures 7.49 ms in the op profile, and the build line
(`built the SC soft-embedding weight (1476 MB) on device in 0.131 s`) includes
the pipeline creation, the 1.48 GB allocation and the wait: the host path it
replaces reads 1.008–1.035 s, and the session's `setup` line drops 1.27/1.23 →
0.35/0.35 s. The canvas rows themselves come from `Op::EmbedGather` in the
denoise graph on the same table (`sc::device_session_start`), so the 2.95 GB
host f32 table is never materialized. The measurements and the gate list are in
[`../plan/diffusion-gemma-beyond-vulkan.md`](../plan/diffusion-gemma-beyond-vulkan.md)
(S1); Metal's port is S6 of
[`../plan/metal-diffusion-gemma-perf.md`](../plan/metal-diffusion-gemma-perf.md).
