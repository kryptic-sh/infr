# iGPU support — integrated-GPU correctness campaign

Campaign log for running infr on integrated GPUs (this box's AMD Ryzen 9 9950X3D
iGPU / RADV RAPHAEL_MENDOCINO, and the Intel iGPU / Strix Halo-class APU target
class generally). Consolidated from the working notes; kept for the durable
findings and the root-cause trail. Point-in-time operational state (box-wedged
alarms, per-reboot recipes) has been dropped.

## Status

Correctness is done: every README-table model that fits loads and generates
coherent text on the iGPU, the seam suite passes on the non-coopmat tier, and
UMA support landed (`4771cda`). The remaining work is perf (beat llama.cpp's
Vulkan backend on the iGPU) and lives in
[`tunable-shape-cells-behind`](../backlog/tunable-shape-cells-behind.md).

## The hardware (this box)

- `GPU1` = **AMD Ryzen 9 9950X3D integrated (RADV RAPHAEL_MENDOCINO)**, RDNA2,
  `--dev Vulkan1`.
- `GPU0` = RX 7900 XTX (RDNA3) — the discrete card everything else is tuned for.

Known iGPU facts (`vulkaninfo`), each a suspected breakage source the survey had
to confirm or kill:

| property                     | iGPU (Vulkan1) | dGPU (Vulkan0) | verdict                                                                                    |
| ---------------------------- | -------------- | -------------- | ------------------------------------------------------------------------------------------ |
| `subgroupSize`               | base 64        | base 64        | `minSubgroupSize=32` on BOTH; sg32 pins fine — **not a problem**                           |
| dedicated VRAM               | ~2 GB carveout | 24 GB          | carveout is NOT the ceiling — models live in GTT (below)                                   |
| system RAM                   | shared DDR     | —              | **the key lever** (UMA, below)                                                             |
| `maxMemoryAllocationSize`    | ~4 GiB         | ~4 GiB         | identical — not iGPU-specific                                                              |
| `maxStorageBufferRange`      | ~4 GiB         | ~4 GiB         | >4 GiB SSBO silent-zeros trap; not observed here                                           |
| `maxComputeSharedMemorySize` | 64 KB          | 64 KB          | same                                                                                       |
| cooperative matrix           | **absent**     | present        | RDNA2 has NO coopmat (`f16cm:n i8cm:n`) → fallback tier; a perf hit, not a correctness one |

**Prefill without coopmat, measured.** Moved here on 2026-12-15 from
`perf/devices/raphael-radv-ddr5-6000-64gb.md` ("No-coopmat prefill tier"): iGPU
campaign figure, not re-measured since 2026-11-10; driver not stated in the
source. Prefill on the iGPU reads pp 11–200 tok/s against thousands on the dGPU.

## The UMA insight (the solid deliverable)

On an APU the "VRAM" carveout is not a real boundary — it is the same physical
DDR. Under RADV the "device-local" heap is itself GTT (the heap table and
placement evidence below), so weights land in the same system RAM either way,
and the placement probe measured system memory reading as fast as device-local
there. Under the AMD Windows driver the host-visible types read at a fraction of
the device-local one
([perf/vulkan-uma-memory.md](../perf/vulkan-uma-memory.md)). The goal is NOT to
squeeze models into 2 GB; it is to make placement carveout-agnostic and let the
model live in system RAM.

The heap table on this iGPU:

    heap[0]  10.73 GiB   (no flags)
    heap[1]  21.47 GiB   DEVICE_LOCAL      <- every GpuOnly buffer lands here
    type[0]  heap=1  DEVICE_LOCAL
    type[2]  heap=0  HOST_VISIBLE|HOST_COHERENT
    type[3]  heap=1  DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT

- `10.73 + 21.47 = 32.20 GiB` = EXACTLY `vram_total` (2 GiB carveout) +
  `gtt_total` (30.20 GiB). **RADV synthesizes the "DEVICE_LOCAL" heap as ~2/3 of
  (carveout + GTT).** It is neither VRAM nor the carveout, and it is **not
  enforced** — 41 GiB allocated from the "21.47 GiB" heap all succeeded, landing
  in GTT. infr's weights were already in system RAM on this device.
- The dGPU has a superficially identical two-heap shape, but over-committing
  there spills across PCIe (a real bandwidth cliff). **So the device-local-only
  guard is LOAD-BEARING on discrete and must stay.** That asymmetry is the whole
  design.
- Widening the budget is not enough alone: the pool
  (`heapr_vulkan::memory_type_for`) resolves `GpuOnly` to the first DEVICE_LOCAL
  type and never falls back, so a full heap silently oversubscribes until a
  submit dies with "Not enough memory for command submission". Overflow must be
  PLACED (`probe_uma_overflow_type` + spill), not merely counted.

Verified on the real iGPU (`--dev Vulkan1`): Gemma-4-31B UD-Q5_K_XL loads
(UNIFIED MEMORY banner, 32.20 GiB budget, weights 20.37 GiB fit) and decodes
coherently — slow (prefill ~3 t/s, decode ~0.4 t/s on 2 CU) but correct.

## The blocker that dominated the campaign: the per-submit watchdog

Known issue:
[A watchdog reset signals the fence and drops the work](../known-issues.md#a-watchdog-reset-signals-the-fence-and-drops-the-work).

**The GPU hang watchdog is armed per SUBMIT, and infr recorded an entire forward
pass into ONE command buffer.** On the 2-CU iGPU a Qwen3-8B prefill chunk is
~2.05 s of GPU work in a single job, and the device kills a job at ~2.06 s — a
~1% margin, hence an intermittent coin-flip hang (~3 fails in 15 long runs).

Diagnosis trail:

- Nailed by timeline correlation: the kernel resets the ring 2.06 s after the
  submit; the reset FORCE-SIGNALS the fence, so `vkQueueWaitIdle` returns
  _success_ — a killed chunk reports a plausible ~2046 ms and the process only
  dies on the NEXT submit. That is why the failure never pointed at itself.
  `INFR_PROF_OPS` timestamps confirm the GPU is busy the whole window: a job too
  long, NOT a hung shader.
- **Rows are the wrong knob.** Submit time is nearly flat in rows (a forward is
  757 dispatches + 684 barriers + one weight sweep, none of which shrink with
  rows): 8→1163 ms, 16→1199, 32→1861, 64→2047, 128→2048. A 16× row cut buys only
  1.76×. This is why an early 128-row prefill cap could not fix it.

**The fix (`0ea6600`, nit `0c14f26`): bound DISPATCHES PER SUBMIT** and cut the
forward into several back-to-back command buffers (same work, `finish_nowait`;
the watchdog only ever sees short jobs). Seeded from device class (**unlimited
on discrete — dGPU path untouched**) then re-tuned from each forward's measured
per-dispatch cost so it holds on unsurveyed hardware. `INFR_SUBMIT_DISPATCHES`
overrides. Chained decode (`replay_n`) is clamped by the same budget in the
runner. **llama.cpp does the same thing** (`max_nodes_per_submit`, plus a
CU-scaled FLOP budget — the more general bound, noted as the upgrade path).

Proof: 10/10 clean long runs (was ~3 fails in 15), gemma-3-12b 3/3, **dGPU
unchanged** (pp512 3562.7→3547.1, tg128 143.5→143.1 = noise), gpu_seam 25/25.

**Null results — disproved with evidence, do NOT re-open:** wave64 codegen
(`RADV_PERFTEST=cswave32` still hangs 3/3); VRAM overcommit/eviction (only 0.48
MiB `amdgpu_bo_move` across a run); clock throttling (SCLK pinned 2200 MHz
through the hang); a compute-only queue family (on this part it makes the hang
DETERMINISTIC — the `comp` ring budget is TIGHTER, which is why integrated GPUs
keep the universal family under RADV; discrete GPUs submit on the compute ring
on purpose, and so does an integrated GPU under the AMD Windows driver, where it
was measured; see the `queue.family` tuning parameter). `RADV_DEBUG=hang` is a
**red herring**: syncshaders serializes the IB so the job itself blows the
budget, "naming" whatever shader ran at the 2 s mark.

### The dense-decode routing bug (found while chasing the above)

A branch once routed dense single-token decode to `execute_static` (the
prefill/paged path) to dodge the unsplittable replay tape. That skips the
decode-specific `record_decode_replay` (`_dyn` params-driven pos kernels +
self-advancing ring) ⇒ wrong logits ⇒ repeated-token garbage (`1.1.1…`,
`))))))`). **Reproducible on the dGPU** with `INFR_SUBMIT_DISPATCHES=64`, across
gemma-4 AND qwen3-8b ⇒ not gemma-specific, breaks all dense decode. The correct
fix was to make the **replay path itself splittable**
(`RecordedCmd → Vec<RecordedSegment>`, separate submits) keeping the decode
kernels — landed with the UMA slice (`4771cda`).

## Survey — the full README table on `--dev Vulkan1`

Prompt "What is the capital of France? Answer in one short sentence.",
`INFR_MAX_NEW=40`. Banner:
`INTEGRATED (cu:2) — prefill chunk 128 rows, forward split every 128 dispatches`.
The `t/s` figures are from that sweep and have not been re-measured; no device
page under `docs/perf/devices/` records these models, so they live here. PQ2_0
(ggml type 142) is not a row because it loads now (below).

| #   | Model                 | Quant      | Loads | Coherent | Notes                                      |
| --- | --------------------- | ---------- | ----- | -------- | ------------------------------------------ |
| 1   | Gemma-4-26B-A4B (MoE) | UD-Q4_K_M  | yes   | yes      | pager 30/30 PAGED; tg 2.3 t/s              |
| 2   | Qwen3.6-27B           | Q4_K_M     | yes   | yes      | dense resident; tg 1.0 t/s (slowest)       |
| 3   | Qwen3-30B-A3B (MoE)   | Q4_K_M     | yes   | yes      | pager 48/48; ctx clamp 40960→24893         |
| 4   | Gemma-4-31B           | UD-Q5_K_XL | yes¹  | yes¹     | ¹with UMA slice; VRAM guard blocks pre-UMA |
| 5   | Ornith-1.0-35B        | Q4_K_M     | yes   | yes      | DeltaNet; tg 2.2 t/s                       |
| 6   | Qwen3.6-35B-A3B (MoE) | UD-IQ3_S   | yes   | yes      | resident 12.68 GiB; tg 3.7 t/s             |
| 7   | Qwen3.6-35B-A3B (MoE) | UD-Q4_K_M  | yes   | yes      | tg 1.8 t/s                                 |
| 8   | DiffusionGemma-26B    | Q4_K_M     | yes   | yes²     | ²after the DG seam test fix (`feb61b5`)    |
| 9   | Ternary-Bonsai-1.7B   | Q2_0_g64   | yes   | yes      |                                            |
| 10  | Ternary-Bonsai-4B     | Q2_0_g64   | yes   | yes      |                                            |
| 11  | Ternary-Bonsai-8B     | Q2_0_g64   | yes   | yes      |                                            |
| 12  | Ternary-Bonsai-1.7B   | plain Q2_0 | no    | —        | loader; device-independent known limit     |

### Resolved failure classes

- **DiffusionGemma non-coopmat (`feb61b5`) — an over-strict TEST, not a kernel
  bug.** The prefill last-token top-5 overlap assert tripped on a near-tie
  (whole-vocab cosine 0.80 non-coopmat / 0.811 coopmat, the expected
  int8<f16<f32 laddering). The gate is now on the distribution
  (`overlap || cos > 0.78`, hard floor `cos > 0.7`), mirroring the sibling
  `_denoise` check, whose floor went 0.7 to 0.75 (measured healthy minimum
  0.789). `gpu_seam` passed 25/25 on both tiers after it.
- **`--dev` was decorative (`c05b526`):** the backend hardcoded "first discrete
  GPU", so `infr bench --dev Vulkan1` silently benched the dGPU. It is real now,
  with a hard error on an unknown device.
- **Vacuous-green test harness (`0a353c6`):** a failing device made the seam
  tests skip silently and report "passed" (`INFR_DEV=Vulkan9` gave "1 passed" in
  0.02 s). It is a hard failure now when `INFR_DEV` is set explicitly.

### Device-independent, not iGPU bugs

- Bonsai plain `Q2_0` (34B/128 elems) vs `Q2_0_g64` (18B/64) declare the
  **identical `ggml type 42` with no metadata discriminator**, so upstream made
  them indistinguishable — infr hardcodes g64 (`infr-gguf/src/layout.rs`).
  README pins `:Q2_0_g64`. `PQ2_0` (ggml type 142) was not implemented at the
  time of this sweep; it loads since S3 of
  [`models/bonsai.md`](../models/bonsai.md), and `PTQ1_0` (143) since S4.
- Qwen3-0.6B-Q2_K degenerates into repetition on the dGPU too = model quality.

## Operational rule (learned the hard way)

Known issue:
[A process that dies mid-submit wedges an integrated AMD GPU](../known-issues.md#a-process-that-dies-mid-submit-wedges-an-integrated-amd-gpu).

**NEVER let a `timeout`/SIGTERM kill `infr` mid-GPU-submit on the iGPU.** It
leaves an unkillable D-state task in `dma_fence_wait` holding the device, and
RADV then drops the iGPU from enumeration until reboot
(`no such Vulkan device`). Give iGPU runs a generous `timeout` (they are 30-60×
slower than the dGPU — a long prompt + decode is minutes) and never wrap them in
a tool call that can time out first. GPU runs are **serial**; on UMA, two big
models concurrently = GTT exhaustion = wedge.

## Tuning rows the Ryzen 5 7600 iGPU matches under the AMD Windows driver (2026-11-28/29)

Moved here on 2026-12-15 from `perf/devices/raphael-amdwin-ddr5-5600-32gb.md`
("2026-11-28/29 — bring-up and ubench at `d82a7611`", "`infr tune show`"): the
build was `main` `d82a7611`, release, on AMD proprietary 26.11.2.

The iGPU matches `amd-proprietary-split-k`, `amd-proprietary-i8cm-kq`,
`amd-proprietary-integrated-compute-queue` and
`amd-proprietary-rdna2-integrated-q4k-packed-meta`. Its f16 coopmat is refused,
as expected for this driver on RDNA2. The dump is
[`../perf/rdna4-amdwin/tune-show-Vulkan1.json`](../perf/rdna4-amdwin/tune-show-Vulkan1.json)
(`infr tune show --json` from that build).
