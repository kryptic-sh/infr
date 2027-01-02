# Known issues

Faults in software infr depends on and cannot fix here: compilers, build tools,
CI runners, drivers, operating systems and dependencies. Each entry says what is
affected, what it looks like, what causes it, how to avoid it, where it stands
upstream, and what lets us delete the entry. Work of ours that follows from one
is a [backlog](backlog/README.md) item. A version is the one a run or a document
recorded, not the only one affected. The entries are grouped as build and tools,
CI, drivers (any vendor, AMD, Mesa, NVIDIA, Metal), the likelier first.

## Ubuntu 24.04's `glslc` cannot compile the shaders

- **Affects:** shaderc 2023.8, Ubuntu 24.04's `glslc` package.
- **Looks like:** `glslc failed to compile shaders/...`.
- **Cause:** issue #93 shows its optimizer rejecting `deltanet_prep.comp`'s
  cooperative-matrix multiply-add. Whether it also lacks
  `GL_EXT_integer_dot_product` is unverified.
- **Avoid it:** a current Vulkan SDK, or Ubuntu 26.04's package
  ([setup](setup.md), [CI](testing/ci-matrix.md)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## An older `glslc` rejects `uintBitsToFloat` in a global `const`

- **Affects:** shaderc 2026.3's glslang; the newer local one built it.
- **Looks like:** a shader that builds here fails in CI.
- **Cause:** it does not fold `uintBitsToFloat(...)` in the initializer of a
  global `const`.
- **Avoid it:** keep global `const` initializers to plain literals
  ([shader rules](internals/shader-guidelines.md)); `gen_rope_limits`
  (`crates/infr-vulkan/build/codegen.rs`) writes `ROPE_SINCOS_MAX` as a decimal
  literal for it.
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## `glslang` puts no `NoContraction` on an explicit `fma`

- **Affects:** shaderc v2026.4 (glslang 11.1.0-1566-ge1b562a8), at `-O` and
  `-O0`.
- **Looks like:** `precise float x = fma(a, b, c);` gets no `NoContraction` in
  `spirv-dis`, unlike `precise float y = a * b + c;`.
- **Cause:** seen in the SPIR-V: the decoration is on `OpFMul` and `OpFAdd`
  only, not on `OpExtInst ... Fma`.
- **Avoid it:** where the order of a sum must hold, spell its multiply-add
  `a * b + c` ([shader rules](internals/shader-guidelines.md),
  [kernels that still use `fma`](backlog/mla-sg-batch-order.md)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## Cargo reuses a stale build of sources with older file times

- **Affects:** two source trees sharing one `CARGO_TARGET_DIR`, such as two
  commits exported with `git archive`.
- **Looks like:** one commit fails to compile against the other's `infr-vulkan`,
  or a build "succeeds" and tests the wrong code.
- **Cause:** `git archive` stamps files with the commit time, older than the
  other tree's build output, so cargo takes them as unchanged.
- **Avoid it:** one target directory per tree; otherwise
  `find <dir>/crates -type f -exec touch {} +` before each build, and `cmp` the
  binaries ([AGENTS.md](../AGENTS.md), "How work is run").
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## `rustdoc` before 1.101.0 loses links in a module's inner docs

- **Affects:** `rustdoc` 1.95.0, 1.98.1 and 1.100.1; 1.101.0 accepts the same
  source.
- **Looks like:** ``unresolved link to `...` `` under
  `-D rustdoc::broken_intra_doc_links`, for a link in a `//!` comment naming an
  item of that module. `infr-core` got eight, in `config` and `precision`.
- **Cause:** seen: it happens when the `mod` declaration also has a `///`
  comment; without one the same link resolves. The fix,
  [#162862](https://github.com/rust-lang/rust/pull/162862), splits a module's
  outer and inner doc comments to resolve them.
- **Avoid it:** run the doc check on current stable, as CI does.
- **Upstream:**
  [rust-lang/rust#134904](https://github.com/rust-lang/rust/issues/134904),
  fixed in 1.101.0.
- **Delete when:** `rust-version` in `Cargo.toml` is 1.101 or newer.

## Prettier versions disagree on the same file

- **Affects:** `npx prettier` on the markdown docs.
- **Looks like:** different versions disagree on the same file.
- **Cause:** not diagnosed.
- **Avoid it:** `npx --yes prettier@3.10.3`.
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## Miri rejects a retag inside `rayon_core`

- **Affects:** Miri under its default Stacked Borrows model, with `rayon`.
- **Looks like:** the Miri job fails inside `rayon_core`'s thread registry,
  reached from `rayon::current_num_threads()`.
- **Cause:** code upstream of us; Tree Borrows accepts it.
- **Avoid it:** `-Zmiri-tree-borrows`, as `.github/workflows/cron.yml` does.
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## A GitHub macOS job never gets a runner

- **Affects:** the `macos` job on GitHub-hosted runners.
- **Looks like:** the job is cancelled with no steps.
- **Cause:** no runner was assigned. The check run's annotations say why.
- **Avoid it:** read the annotations before looking for a bug. It does not hold
  a slice that is not macOS- or Metal-specific, but it still blocks a release
  ([AGENTS.md](../AGENTS.md), "Branch and delivery").
- **Upstream:** none known.
- **Delete when:** unknown.

## A package-feed outage fails the `glslc` install, and the run

- **Affects:** Linux and Windows CI runners: apt on Ubuntu, Chocolatey on
  Windows.
- **Looks like:** every Linux and Windows job fails at the install step; a
  release is skipped. On 2026-11-11 the runners could not resolve the Ubuntu
  mirrors for three runs in a row.
- **Cause:** the feed is unreachable from the runner.
- **Avoid it:** `.github/actions/install-glslc` retries and caches on Linux and
  Windows ([CI](testing/ci-matrix.md)). macOS builds CPU and Metal only and does
  not install `glslc`.
- **Upstream:** none known.
- **Delete when:** unknown.

## Creating a temp file on a Windows runner is denied

- **Affects:** `windows-2025` runners, `tempfile` 3.27.
- **Looks like:** `PermissionDenied`, "Access is denied" (os error 5), from
  `NamedTempFile::new()` or `tempdir()` in the shared temp root.
- **Cause:** not reproduced. Inferred: antivirus or the indexer holds the fresh
  path; `tempfile` does not try another name after a denial.
- **Avoid it:** wrap the call in `infr_plat::test_support::retry_denied`
  ([history](testing/ci-matrix.md#temp-files-on-windows)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## A watchdog reset signals the fence and drops the work

- **Affects:** AMD's Windows driver (integrated GPU), and `amdgpu` on Linux
  under RADV: the integrated GPU, and the RX 9060 XT (Mesa 26.3.1, kernel
  7.3.7), last seen on 2026-12-27.
- **Looks like:** a wait returns success after about 2 s or more, then the next
  submit reports a lost device; or a timestamp read with `WAIT` never returns
  and spins a core. infr's error reads "complete but never wrote its closing
  timestamp". On the RX 9060 XT the kernel log has `ring comp_1.0.1 timeout`,
  `Starting comp_1.0.1 ring reset`, then
  `device wedged, but no recovery needed`; the next process runs normally.
- **Cause:** seen: the reset force-signals the fence of the work it threw away.
  On Windows it is logged as `LiveKernelEvent` 0x141, not event 4101.
- **Avoid it:** keep submits short; read timestamps without waiting and treat a
  missing closing one as a lost device ([dispatch](internals/dispatch.md),
  [iGPU](backends/igpu.md);
  [what is unchecked](backlog/bounded-gpu-waits-unverified.md)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## A process that dies mid-submit wedges an integrated AMD GPU

- **Affects:** `amdgpu` on Linux, integrated GPUs.
- **Looks like:** a task stuck unkillable in D state (`drm_suballoc_insert`, or
  `dma_fence_wait`), its buffers never released, so later clients get `ENOMEM`
  opening the render node; the GPU leaves the Vulkan enumeration
  (`no such Vulkan device`) until reboot. Two `amdgpu_gpu_recover` cycles did
  not free it.
- **Cause:** seen after a `SIGTERM` with a prefill submit in flight. That there
  are driver bugs underneath is inferred, not diagnosed.
- **Avoid it:** the CLI drains the GPU on the first `SIGINT` or `SIGTERM`
  (`infr_core::shutdown`). `SIGKILL`, a second signal, or a host without the
  handler still dies mid-submit; give a GPU job a generous `timeout`
  ([iGPU](backends/igpu.md#operational-rule-learned-the-hard-way)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## RADV's memory usage figure lags a process's own frees

- **Affects:** Mesa RADV: the Raphael iGPU (Mesa 25.3.5), the RX 7900 XTX and
  the RX 9060 XT. Not checked again on the last under Mesa 26.3.1.
- **Looks like:** the next `VK_EXT_memory_budget` reading still counts freed
  memory. On the RX 7900 XTX a dropped session settled half a second later; on
  the Raphael a dropped backend's 52 MiB was gone 100 ms later. On the RX 9060
  XT a paged run opened right after a resident one was refused, with about 11 to
  14 GiB of freed memory still counted.
- **Cause:** seen: the driver's reported usage falls late.
- **Avoid it:** settle the reading before sizing on it (`infr_testkit::settle`);
  [pooled blocks](backlog/pooled-block-charge-left.md),
  [shared instance](backlog/shared-instance-loose-ends.md),
  [budget ceiling](backlog/anv-uma-budget-guard.md).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## AMD's proprietary and AMDVLK drivers report cooperative matrix on every GPU

- **Affects:** `AMD_PROPRIETARY` and `AMD_OPEN_SOURCE` (AMDVLK) drivers, GPUs
  older than RDNA3.
- **Looks like:** coopmat support reported by a card with no matrix unit.
- **Cause:** not our observation: llama.cpp's comment on its own rule, which
  infr follows.
- **Avoid it:** infr refuses it there (`coopmat_trust`); Mesa RADV is believed.
- **Upstream:** none known.
- **Delete when:** unknown, retry at the next upgrade.

## AMD's Windows driver returns NaN from `tanh` of a large argument

- **Affects:** the AMD Windows driver (`driver_version=0x800161`) on the Ryzen
  9950X3D iGPU. The RX 7900 XTX under the same driver family returns ±1, as does
  RADV on the same chip.
- **Looks like:** NaN logits deep into a long prompt: a gemma-3-1b GELU gate of
  16.8 reached it.
- **Cause:** inferred: Vulkan lets a driver compute `tanh` from `exp`, which
  would overflow to inf / inf. Seen: NaN at 16.8, correct up to 12.
- **Avoid it:** `safe_tanh.glsl`, which every shader takes
  ([math](internals/math.md#what-stays-exact-and-why)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## AMD's Windows driver 26.12.1 slows a coopmat attention shader

- **Affects:** AMD Software 26.12.1 (`driver_version=0x8001a8`) on the RX 9060
  XT, against 26.11.2. Not checked on another card.
- **Looks like:** long prompts slower with the same infr commit. Qwen3-0.6B
  `Q4_K_M` `pp16k@d0` at `633b548e` read 7,155 t/s on 2026-12-14 and 6,298 to
  6,336 on 2027-01-02, rebuilt.
- **Cause:** seen: in one profile run each of Qwen3-1.7B at 32k with 8 and with
  16 rows, `attn_flash_warp_bm32` takes 16% longer a dispatch than on
  2026-12-14, and `attn_partial_bda` with 2 and 4 rows does not
  ([profiles](perf/vulkan-long-context.md#attention-kernels-of-the-short-turns-at-32k-rx-9060-xt-2026-12-14)).
  llama.cpp `b3dceab` reads what it read before (8,367 t/s then, 8,352 to 8,400
  now), so the PC is not slower. Inferred: the driver, the known change between
  the dates; 26.11.2 was not run again.
- **Avoid it:** nothing landed;
  [what is being tried](backlog/amdwin-long-prompt-loss.md).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## Staged uploads land wrong under AMD Windows on one Raphael iGPU

- **Affects:** the AMD Windows driver on one machine's Raphael iGPU. The driver
  of the corrupted runs is not recorded; a probe on 25.10.42 came back right 20
  of 20 ([measurements](perf/vulkan-uma-memory.md)). A second Raphael (Ryzen 5
  7600, 26.11.2) had 0 of 160 bad, but it has no separate 256 MiB heap, so that
  does not clear the bug.
- **Looks like:** a 40 MiB upload comes back wrong in 19 to 20 of 40 round
  trips: a 2 MiB block lands 64 KiB or 1.6 MiB further on.
- **Cause:** seen with staging in the separate 256 MiB device-local host-visible
  heap; none from system RAM. The sequence that triggers it is not pinned down.
- **Avoid it:** infr keeps staging in host-visible system memory
  ([measurements](perf/vulkan-uma-memory.md);
  [check owed](backlog/igpu-staged-upload-corrupt.md)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## RADV's int8 cooperative matrix hung the GPU

- **Affects:** an older Mesa RADV (commit `ad82a77`'s time; version not
  recorded).
- **Looks like:** the GPU hangs when an int8 (`SINT8` x `UINT8` to `SINT32`)
  cooperative matrix kernel runs; validation flags nothing.
- **Cause:** seen at execution; not diagnosed. It enumerated as supported.
  infr's kernels now multiply `SINT8` x `SINT8`: on the RX 9060 XT under Mesa
  26.3.1 their tests ran without a hang (2026-12-24). The `UINT8` pair was not
  run again.
- **Avoid it:** the int8 tiers stay opt-in, or on by table row for the AMD
  Windows driver only ([kernel tuning](kernel-tuning/gemm.md)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## A `barrier()` in a function called from a loop deadlocks RADV on RDNA3

- **Affects:** Mesa RADV (ACO) on RDNA3; version not recorded.
- **Looks like:** the workgroup deadlocks.
- **Cause:** seen with `mla.comp`'s sum reduction as a helper; the same tree in
  `argmax.comp`'s `main` works. Not diagnosed.
- **Avoid it:** write the reduction inline (`mla.comp`,
  `lightning_indexer.comp`).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## RADV accepts a NaN in an ordered double comparison

- **Affects:** Mesa RADV, RX 7900 XTX (RDNA3), Mesa 26.3.3, seen 2027-01-01.
- **Looks like:** a `<=` on `double` whose operands came from a NaN answers
  true; `dg_canvas_step.comp`'s entropy-bound scan accepted a NaN entropy row
  the reference rejects (`dg_canvas_step_matches_the_reference`).
- **Cause:** seen: the scan's
  `cum = cum + double(e); (cum - e) <= double(bound)` compiles to
  `OpFAdd`/`OpFSub`/`OpFOrdLessThanEqual` on `%double` with no fast-math, and
  answers true for a NaN `e` while `finite <= NaN` answers false. Whether the
  NaN is lost in the f64 arithmetic or in the comparison is not isolated. Vulkan
  requires IEEE 754 doubles, so this is a driver fault.
- **Avoid it:** test the f32 inputs for NaN and infinity before the f64 path
  (`dg_canvas_step.comp`).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## Mesa folds an f16 round trip back to f32

- **Affects:** Mesa NIR, seen on ANV 26.3.1 (Raptor Lake-U iGPU), recorded
  2026-11-28; `attn_partial.comp` records RADV's ACO folding the scalar form
  too.
- **Looks like:** `float(float16_t(x))` returns `x` unrounded, so GPU and host
  codes differ.
- **Cause:** NIR folds `f2f32(f2f16(x))` unless the conversions are exact, and
  GLSL cannot mark them so.
- **Avoid it:** round on the bits, or stage as `uint16_t`. `mlround` in
  `attn_partial.comp` still relies on the round trip: one NIR dump of an inline
  Q4_0 build on ANV shows it folded, and the effect on results is inferred
  ([what is left](backlog/anv-f16-round-trip-fold.md)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## ANV rounds an f32 to bf16 toward zero

- **Affects:** Mesa ANV 26.3.3 on an Arc A750, `VK_KHR_shader_bfloat16`; other
  versions and cards not checked.
- **Looks like:** `bfloat16_t(x)` returns `x` with its low 16 bits cut, so a
  bf16 kernel's error is one-signed and larger than its bound allows.
- **Cause:** not looked for.
- **Avoid it:** round on the bits first, so that the cast is exact (`round_act`
  in `native_gemm_warp_f16.comp`).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## ANV returns `VK_SUCCESS` with a null pipeline

- **Affects:** Mesa ANV, a cooperative-matrix tile size the device does not
  support; on an Arc A770, recorded 2026-07-08, Mesa version not recorded.
- **Looks like:** a segmentation fault when the pipeline is bound or dispatched.
- **Cause:** seen: `vkCreateComputePipelines` succeeds and returns
  `VK_NULL_HANDLE`.
- **Avoid it:** pick only enumerated tile shapes, and check the handle.
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## ANV's memory budget ignores unwritten allocations

- **Affects:** Mesa ANV 26.3.1 on a unified-memory iGPU (RPL-U, `i915`); last
  seen 2026-12-26.
- **Looks like:** `heapBudget` minus `heapUsage` does not drop when memory is
  allocated, only once it is written.
- **Cause:** it reports the budget as `heapUsage` plus about 0.9 of
  `MemAvailable`.
- **Avoid it:** infr probes this at open and holds readings to a ceiling
  ([what is left](backlog/anv-uma-budget-guard.md)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## ANV's free memory figure comes back late after a free

- **Affects:** Mesa ANV 26.3.1 on a unified-memory iGPU (RPL-U, `i915`).
- **Looks like:** a backend opened right after another closes, or a reading
  taken right after a large free, sees less room than there is.
- **Cause:** seen: the usage drops on the free at once, and the free figure
  (from the budget) comes back later: about 2 s after a written 512 MiB buffer
  (recorded 2026-11-27), about 2 ms after the 128 MiB upload staging ring
  (2026-12-09). Why the two differ is not known.
- **Avoid it:** after dropping the upload staging ring, infr polls briefly for
  the reading to show it. Nothing covers a backend that closes
  ([what is left](backlog/anv-uma-budget-guard.md)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## ANV loses the device after importing a read-only file mapping

- **Affects:** Mesa ANV 26.3.1 (RPL-U, `i915`), `VK_EXT_external_memory_host`;
  seen 2026-12-07.
- **Looks like:** the import succeeds and the device is lost at the next submit,
  even one that does not use it.
- **Cause:** seen with `HOST_ALLOCATION` on a read-only `mmap`; a copy-on-write
  mapping works. `HOST_MAPPED_FOREIGN_MEMORY` is refused for it, with
  `ERROR_INVALID_EXTERNAL_HANDLE`.
- **Avoid it:** infr tries the import on a throwaway backend first
  ([measurements](perf/vulkan-uma-memory.md#intel-xe1-igpu-mesa-anv)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## Sharing a dma-buf between ANV and the NVIDIA driver fails

- **Affects:** Intel RPL-U Xe-LP on Mesa ANV 26.3.1-arch1.3 with an NVIDIA MX550
  on driver 620.73.04, kernel 7.3.6-arch1-1, recorded 2026-11-30.
- **Looks like:** NVIDIA memory imported by ANV: the copy loses the Intel device
  with "intel: the execbuf ioctl keeps returning ENOMEM". ANV memory imported by
  NVIDIA: no error, and 498265 of 1048576 bytes read back wrong, the wrong ones
  zero.
- **Cause:** unknown. Each import itself succeeds, so Vulkan reports nothing.
- **Avoid it:** `p2p_import` refuses an export from another driver, and the
  transports stage through host RAM. The repro is `p2p_external_memory_probe`
  (`crates/infr-vulkan/tests/interconnect_probe.rs`) with the refusal disabled;
  it runs every direction in one process, so those after the loss report a lost
  device. The per-direction results above came from a throwaway test, not in the
  tree, that ran one direction per process.
  [What is left](backlog/dmabuf-cross-driver.md).
- **Upstream:** not reported.
- **Delete when:** both directions move verified bytes across repeated copies,
  in separate processes, on a named driver pair and version, and that pair is
  allowed.

## NVIDIA stops listing its GPU after 21 `VkInstance` lifetimes

- **Affects:** NVIDIA driver 620.73.04 (MX550, Linux), recorded 2026-11-29.
- **Looks like:** the GPU disappears from the enumeration partway through a test
  suite or `infr tune check`.
- **Cause:** seen: 21 instances created and destroyed in one process.
- **Avoid it:** one `VkInstance` per process (`SharedVk`).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## The NVIDIA MX550 drops into a slow mode under sustained prefill

- **Affects:** MX550 (TU117), drivers 620.73.04 (with GSP firmware, kernel
  7.3.6) and 620.85.02; last seen 2026-12-28. `llama-bench` meets it too: build
  `89a6a470` in most long-prefill cells of that day's sweep.
- **Looks like:** one forward takes 17.2 to 24.0 s of GPU time against 0.4 to
  0.8 s, with no Xid, and no throttle reason in the 2026-12-01 traces (the 16k
  slow reps of 2026-12-28, not certainly this mode, ran under `sw_power_cap`, as
  the fast ones did).
- **Cause:** not pinned down; device or driver.
- **Avoid it:** the submit splitter bounds it
  ([diagnosis](internals/dispatch.md#the-mx550s-slow-mode-under-sustained-prefill-2026-12-01-to-2026-12-28);
  [next steps](backlog/mx550-slow-mode.md)). `infr compare` marks a cell where a
  counted rep fell under half of the fastest and gives it no ratio
  ([the rule](perf/benchmarking.md#the-warm-up-before-a-figure)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## Two frees on the NVIDIA MX550 moved the room about three times their size

- **Affects:** NVIDIA driver 620.85.02 on an MX550 (no resizable BAR), Linux.
- **Looks like:** the room summed over the two device-local heaps moved by more
  than was freed: freeing the 128 MiB upload ring gave back 384 MiB
  (2026-12-09), one 4 MiB block about 12 MiB (recorded 2026-12-16; its driver
  was not noted, 620.85.02 being installed since 2026-12-07). A weight load did
  not show it (2026-12-13): 396,361,728 bytes committed, room down 395,378,688.
- **Cause:** seen: the driver lowers the 246 MiB BAR heap's budget by what is
  allocated there, and a free in VRAM also moves that heap's usage and budget.
  Why is not known.
- **Avoid it:** `memory.staging_ring = auto` keeps the ring out of the BAR heap
  ([kernel tuning](kernel-tuning/device-memory-submit.md),
  `memory.staging_ring`). The overstated room is not handled
  ([what is left](backlog/nvidia-bar-room-overstated.md)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## A process can hang at exit after the NVIDIA driver loses the device

- **Affects:** NVIDIA driver 620.85.02 on an MX550, Linux; seen once, on
  2026-12-23, in one of seven logged runs of a bench that lost the device (by
  our own bug, since fixed).
- **Looks like:** the test reports the lost device and fails, then the process
  stays; it was killed after 7208 s.
- **Cause:** seen in the core: the main thread waits inside `libnvidia-eglcore`,
  reached from `exit()` through `libEGL_nvidia`. The `VK_EXT_device_fault` count
  query had also failed there, with `VK_ERROR_UNKNOWN`. infr leaves a lost
  device undestroyed; whether that plays a part is not known.
- **Avoid it:** nothing in infr; run GPU work under a short timeout.
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## Metal fails or crashes when two archives are serialized at once

- **Affects:** Metal's `MTLBinaryArchive`; versions not recorded.
- **Looks like:** `serializeToURL:` fails with "cannot pack", or the process
  crashes on a null pointer.
- **Cause:** seen with several threads saving together; Apple documents no
  threading rule for the call.
- **Avoid it:** one save at a time in a process (`SERIALIZE` in
  `crates/infr-metal/src/pcache.rs`; [Metal](backends/metal.md)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## A crash while Metal saves an archive leaves `<UUID>.metallib` files

- **Affects:** Apple M3 Pro, macOS 26.7.1.
- **Looks like:** stray `.metallib` files in infr's cache directory, 0.4 to 0.6
  MB or empty.
- **Cause:** `serializeToURL:` writes a temporary file of its own beside the
  target.
- **Avoid it:** `sweep_stale_temps` (`crates/infr-metal/src/pcache.rs`) removes
  `<UUID>.metallib` files older than `TEMP_TTL` on a later launch.
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.

## Each Metal archive save leaves a folder in Apple's GPU archiver cache

- **Affects:** Apple M3 Pro, macOS 26.7.1.
- **Looks like:** `gpuarchiver-<6 hex digits>` folders under
  `com.apple.gpuarchiver`, about 764 KiB each in a sample, that do not go away.
- **Cause:** Metal writes them, one per save.
- **Avoid it:** nothing yet ([backlog](backlog/metal-gpuarchiver-folders.md)).
- **Upstream:** not reported.
- **Delete when:** unknown, retry at the next upgrade.
