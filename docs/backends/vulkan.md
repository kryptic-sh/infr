# infr-vulkan — Vulkan GPU backend architecture

`crates/infr-vulkan` implements the `Backend` seam (`infr_core::Backend`) over
`ash` and compute shaders compiled from GLSL to SPIR-V at build time
(`build/glslc.rs`, no prebuilt fallback). It is the default GPU backend on Linux
and Windows across AMD, NVIDIA, and Intel GPUs, discrete and integrated. On
macOS, `infr-vulkan` is compiled out in favor of [`infr-metal`](metal.md)
(MoltenVK lacks `bufferDeviceAddress`).

For per-vendor hardware status see
[`hardware-features.md`](../hardware-features.md); for tuning parameters see
[`kernel-tuning.md`](../kernel-tuning.md); for measured oracle comparisons see
[`perf/devices/`](../perf/devices/) (indexed in
[`perf/results.md`](../perf/results.md)). For the historical integrated-GPU
bring-up trail see [`igpu.md`](igpu.md).

## Capability probing vs. pure decisions

Hardware detection is split into two layers:

- **`src/init/`** probes the live `VkPhysicalDevice` (extension strings, feature
  structs, property chains, cooperative-matrix shapes, and memory heaps).
- **`src/caps/`** (`caps.rs`, `caps/arch.rs`, `caps/coopmat.rs`,
  `caps/subgroup.rs`) holds pure capability decisions over plain structs with no
  Vulkan handle or config/env reads, so vendor rules (including synthetic
  NVIDIA, Intel Arc, and AMD GCN shapes) are unit-tested without physical cards
  on hand.

Hard requirements checked at probe time (`init/features.rs`):
`VK_KHR_buffer_device_address` (Vulkan 1.2+ or 1.1 with
`VkMemoryAllocateFlagsInfo`) and `basic`, `arithmetic`, and `clustered` subgroup
operations (`REQUIRED_SUBGROUP_OPS`). Probed features (`init/features.rs` and
`init/device.rs`): `shaderInt8` and `computeFullSubgroups` (validated before
device creation via `check_required_features`), `storageBuffer16BitAccess`
(`VK_KHR_16bit_storage`), `storageBuffer8BitAccess` (`VK_KHR_8bit_storage`),
Vulkan 1.3 core `synchronization2` (with legacy `vkCmdPipelineBarrier` fallback
on older devices), `shaderFloat16` (`INFR_F16`),
`VK_KHR_shader_integer_dot_product` (`i8_dot` — requires
`integerDotProduct4x8BitPackedSignedAccelerated`; software-emulated paths are
treated as absent), `VK_KHR_cooperative_matrix`, `VK_KHR_push_descriptor` (with
pooled descriptor fallback via `INFR_PUSH_DESC=0`), `VK_EXT_memory_budget`,
`VK_EXT_external_memory_host`, and `VK_EXT_device_fault`.

- **Subgroups (`SubgroupMode`):** Wave32-capable devices pin subgroup size 32
  via `VK_EXT_subgroup_size_control` (`device.sg_pref`); the Intel
  `native_gemm_warp` `_cm8` builds pin 16 (`pins_16`), the `_cm8_sg8` ones and
  `attn_flash_cm8` 8; wave64-only devices (AMD GCN) run
  `SubgroupMode::Native { width: 64, .. }` with cooperative matrix off (testable
  on RDNA via `kernels.vulkan.force_wave64` / `INFR_FORCE_WAVE64=1`).
  Subgroups-using shaders include `params.glsl` and specialize `P_SG` /
  `P_WARPS` at pipeline creation instead of baking wave32 assumptions.
- **Cooperative-matrix trust (`CoopmatTrust`):** 16×16×16 F16 cooperative
  matrices (`Enumerated`) are enabled by default on trusted drivers (AMD RDNA3+,
  NVIDIA Turing+, Intel Xe2+); Intel Xe1/Alchemist refuses 16×16×16
  (`Tile8Only`: 8×8×16 XMX is opt-in through `gemm.cm8` and `gemm.float_cm8`,
  and `attn_flash.cm8` is on by default on discrete Xe1 via
  `intel-xe1-discrete-attn-flash-cm8`); non-coopmat parts (RDNA2 iGPUs, GCN,
  NVIDIA Pre-Turing such as MX550, and Xe1 iGPUs) take the `gemm.mmq` / `dp4a`
  and non-coopmat flash attention (`attn_nc_fa` / `attn_mrows`) tiers.

## Memory architecture, BDA arenas, and UMA vs. discrete

Every Vulkan buffer allocation runs through `heapr` (`pool.rs`, `memory.rs`,
`memory_plan.rs`, except cross-GPU P2P imports and the UMA probe). At device
open, `MemoryPlan` classifies heaps and resolves `(primary_type, fallback_type)`
per `BufferClass` (`Weights`, `PagerArena`, `Activations`, `KvCache`,
`KvCacheHost`, `UmaSpill`, `Staging`, `StagingRing`, `Readback`, `HostWeights`).
Full placement and scratch rules live in
[`internals/vulkan-memory.md`](../internals/vulkan-memory.md).

- **Resident-BDA weight arena:** All bulk weight allocations live in a 64-bit
  `bufferDeviceAddress` arena indexed via scalar-base `(lo, hi)` push constants
  (`saddr`) rather than per-tensor descriptor bindings. Weights exceeding
  `bda_chunk_elems` or `bda_chunk_bytes` split along `out_f`
  (`check_bda_chunk_cap`).
- **Discrete GPUs:** `UploadSetting::Auto` selects `UploadMode::Direct` on
  Resizable BAR heaps (`is_rebar_heap`) and `Staged` otherwise. The VRAM budget
  guard (`kernels.vulkan.vram_guard`) is load-bearing because over-committing
  spills across PCIe. When models exceed VRAM, `MoePagerSession` (LRU per
  `(layer, role, expert)` block) and `DensePagerSession` (cyclic-sweep
  `Pager::schedule` per-layer streaming over a pipelined pinned staging ring)
  stream weights from host/disk
  ([`internals/disk-streaming.md`](../internals/disk-streaming.md)), while
  `KvCacheHost` can spill KV blocks to host-coherent BDA memory.
- **Integrated GPUs and UMA:** On an APU, the small VRAM carveout (e.g. 2 GiB)
  is backed by the same physical DDR as system RAM: RADV synthesizes its
  `DEVICE_LOCAL` heap as roughly two-thirds of `(carveout + GTT)`. `MemoryPlan`
  switches to `PlacementMode::System` (or arms `UmaSpill` overflow fallback via
  `probe_uma_overflow_type`) so models load up to the unified RAM budget without
  spilling onto PCIe. Under Mesa ANV, `BudgetCeiling::AnvTracked` skips spinning
  on driver reclaim counters when releasing empty blocks.

## Execution, submit splitting, and decode replay

The adapter (`adapter.rs`, `adapter/exec.rs`) lowers `Graph` ops onto `Recorder`
compute dispatches ordered by storage-only barriers (Vulkan 1.3 core
`synchronization2`, with legacy `vkCmdPipelineBarrier` fallback on older
devices).

- **Submit and work-bound splitting:** Drivers enforce an approximately 2 s
  per-submit hang watchdog (RADV `lockup_timeout`, Windows TDR), and a reset
  force-signals the fence and drops GPU work silently until a later submit fails
  ([`known-issues.md`](../known-issues.md#a-watchdog-reset-signals-the-fence-and-drops-the-work)).
  `SegmentLimits::cut` (`segmenter.rs`) cuts forwards into sequential
  `submit_nowait` segments (up to `MAX_INFLIGHT` unwaited) with precedence
  Watchdog > Work > Early ([`internals/dispatch.md`](../internals/dispatch.md)):
  - _Watchdog cap:_ `initial_submit_dispatch_cap` seeds 128 on integrated GPUs,
    64 on slow discrete GPUs, and 0 (unlimited) on fast discrete GPUs, then
    ratchets downward from measured GPU-busy time (`ForwardClock` timestamps,
    never host wall time so paged loads do not spuriously trigger it).
  - _Work bound:_ `WorkModel` (`work.rs`) prices tagged prefill GEMMs, multi-row
    GEMVs, non-coopmat flash attention, and MLA against `submit.budget_ms` (250
    ms integrated/slow-class, 500 ms otherwise), splitting over-budget
    dispatches along workgroup ranges via `DISPATCH_BASE` twins.
  - _Early submit:_ Resident forwards flush their first segment after
    `submit.early_dispatches` (default 64) so the GPU begins executing while the
    host records the remaining layers.
- **Queue family selection (`queue.family = auto`):** Discrete GPUs and AMD
  Windows iGPUs submit on a compute-only queue family; RADV integrated GPUs keep
  the universal/graphics family because the compute ring has a tighter hang
  budget there.
- **Bounded host waits and AMD iGPU rule:** Host waits respect
  `device.gpu_wait_timeout_ms`, and non-persistent forward segments verify
  closing GPU timestamps to catch silent watchdog resets. On Linux AMD iGPUs
  (RADV), never let a timeout or `SIGTERM` kill `infr` mid-submit — it leaves an
  unkillable `dma_fence_wait` task that drops the iGPU until reboot
  ([`known-issues.md`](../known-issues.md#a-process-that-dies-mid-submit-wedges-an-integrated-amd-gpu));
  run iGPU workloads serially with generous timeouts.
- **Record-once decode replay (`VkDecodePlan`, `adapter/replay.rs`):** Eligible
  single-token decode graphs record once into persistent `RecordedSegment`s
  (splittable under the decode submit cap so iGPUs and slow cards stay under the
  watchdog without falling back to `execute_static`) using `_dyn` kernels that
  read `[pos, kv_len]` from a `params` SSBO. With `self_advancing` enabled
  (`INFR_GPU_POS`), a leading `params_advance` dispatch increments
  `[pos, kv_len]` on-device and `execute_chain` runs multi-token steps into a
  host-visible `id_log` ring (`argmax` / `sample_topk`) with no per-token host
  round-trip. On streamed dense models, `DecodeReplay` checks
  `DensePagerSession::placement_epoch` before each submit and re-records if a
  block moves.

## Kernels, activations, and shader discipline

Every weight format in `ALL_DTYPES` (`linear.rs`) has a native kernel on Vulkan
([`perf/kernels.md`](../perf/kernels.md)), alongside EXL3 trellis support
(`adapter/exl3_linear.rs`, single-device).

- **Prefill GEMM:** Selects between 16×16×16 F16 cooperative matrix (`dqblk` /
  `gemm_warp`), int8 cooperative-matrix K-quant (`gemm_i8cm_kq`), or non-coopmat
  `gemm.mmq` / `dp4a` (`gemm.mmq_lo` two-code mode on Intel Xe1 to meet
  tolerance). Int8 paths quantize activations in 32-element blocks via
  `quant_q8.comp` (plus `quant_q8.experts_hi` outlier splitting on routed MoE
  inputs — [`internals/int8-activations.md`](../internals/int8-activations.md)).
- **Decode GEMV and small batches:** Unified `mmv_mrow` kernels cover
  `m = 1..8`, alongside `dp4a` `mmq` / `mmv_decode` and `gemv.kq_fma` /
  `gemv.kq_warp` for non-`i8_dot` / non-coopmat cards, with fused RMSNorm + int8
  quant, residual adds, and QK-norm + RoPE + KV-write producers.
- **Attention and recurrent ops:** Coopmat flash (`attn_flash`) and non-FA
  coopmat (`attn_nonfa`, with f32 scores and split-K / f16-score fallbacks when
  scratch exceeds `maxStorageBufferRange`) vs. non-coopmat flash
  (`attn_flash_own` / `attn_nc_fa`), small-batch `attn_mrows`, split-K decode
  (`attn_decode` with cache-ratio `attn_split.decode_gqa_heads` ladders),
  bidirectional `attn_canvas` (DiffusionGemma), `mla` (DeepSeek), and `deltanet`
  / `deltanet_seq` (Qwen3.5).
- **Ops of the newer families**, each a variant of an existing body where there
  was one, and each with a decode-replay form:
  - **DeltaNet with grouped heads** (`qwen3next`): `deltanet*_grouped` builds,
    the key head from `deltanet_head.glsl`.
  - **`Op::Kda`** (Kimi): the DeltaNet tiers again, as `kda_decode`, `kda_seq`
    with `kda_gates_seq`, `kda_chunked` up to a key dimension of 128, and the
    serial `kda`.
  - **`Op::Mamba2`** (Nemotron-H and the hybrids): `mamba2_d128` for a state of
    128, `mamba2` for any other.
  - **MLA** takes sinks and no rope (`mla_sg_sinks`, `mla_sg_norope`), and every
    attention combine and flash build has a `-DSINKS` form, so sinks no longer
    force the scalar kernel.
  - **Sparse attention:** `lightning_indexer` with the top-k mask fused in
    (`lightning_indexer_mask`, block-sparse included) or over candidate blocks
    (`lightning_indexer_cand_*`), `msa_indexer` with `msa_attention`, and
    `index_pool` with `index_pool_select`.
  - **Elementwise and residual:** `ssmax`, `ple_gate`, `hyper_*`, `attn_res`,
    `relu_squared`, and the post-activation clamp and Situ builds of `silu_mul`.
    The gates keep their fused int8 quantization (`-DQ8`).
  - **MoE** runs hash-routed, ungated and latent experts resident and paged.
- **Shader rules:** All shaders under `crates/infr-vulkan/shaders/` follow the
  eight rules in
  [`internals/shader-guidelines.md`](../internals/shader-guidelines.md)
  (subgroup-first reductions, coalesced 64/128-bit loads, BDA `saddr`
  addressing, storage-only bindings enforced by
  `every_built_shader_reads_memory_as_storage`, single-body `#ifdef` variants,
  and deterministic rounding without `uintBitsToFloat` in global `const`s).

## Tuning, pipeline cache, and multi-GPU

- **Tuning (`src/tuning/`):** Every dispatch threshold, tile geometry, split-K
  count, and queue/memory policy is a `family.param` key resolved once at open:
  generic defaults < built-in class rows < built-in device rows <
  `INFR_TUNE_FILE` < `[kernels.vulkan.tune]` < `INFR_TUNE` < `--set`. Inspect
  and validate with `infr tune list`, `infr tune show`,
  `infr tune check <model>`, and `infr tune audit`; experimental paths are
  isolated behind `exp_*` naming and off by default
  ([`kernel-tuning.md`](../kernel-tuning.md)).
- **On-disk pipeline cache (`pcache.rs`):** Persists `VkPipelineCache` via
  `infr_core::kernel_cache` to
  `~/.cache/infr/vk-pipeline-cache-{vendor:08x}-{device:08x}.bin`, keyed by
  `driverVersion ++ pipelineCacheUUID ++ SHADER_SET_FINGERPRINT`, saved
  debounced mid-run and on drop, with a checksum and hung-blob tripwire.
- **Multi-GPU (`pipeline.rs`, `tp.rs`, `ep.rs`):** Supports pipeline parallel
  (`PipelineBackend`), dense tensor parallel (`TensorParallelBackend`), and MoE
  expert parallel (`ExpertParallelBackend`). Cross-GPU transfers use
  `VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf` when ranks
  share driver and extensions (`use_p2p`), and a host bounce otherwise. What the
  three share, or differ in on purpose:
  - **Ranks run a segment at the same time** (`multi::run_ranks_parallel`), then
    meet in the all-reduce, which records a rank's gather copies and its sum in
    one submission (`tp_gather_and_reduce`).
  - **The all-reduce orders ranks on the host**: it waits for every rank's
    publish fence in short slices, with a bound, before it submits a gather. No
    GPU wait on another device is ever pending, so a lost rank cannot hang the
    healthy ones. The opaque-fd timeline semaphores in `tp_sem.rs` would save
    that round trip, and nothing selects them
    ([`bounded-all-reduce-wait`](../backlog/bounded-all-reduce-wait.md)).
  - **Decode replay, GPU sampling and argmax stay on**, one step per chain. The
    embedding gather is on in tensor and expert parallel only: a tied LM head
    puts `token_embd` on the pipeline's last device. The GPU penalties are on in
    the pipeline only: in the other two the LM head's segment has no rope or
    attention to drive them under replay.
  - **Tensor parallel shards the fused QKV and gate+up weights**, each rank
    holding its slice of every part.
  - **The wire type is `multi.allreduce_dtype`**: `f16` and `bf16` halve the
    traffic and still sum in `f32`. `f32` is the default until the others are
    measured and held to the tolerance gate.
  - **Speed:** timed by a reporter only
    ([#219](https://github.com/kryptic-sh/infr/issues/219), `84be4fb5`, 2x Arc
    A770, Mesa 26.2.4, `-r 3`, t/s; an empty cell was not measured). The two
    cards shared a dma-buf in system memory; with the host bounce tensor
    parallel `pp512` was 524.7 (`994ec6e`). On a model that fits one card,
    tensor parallel is slower than the single card. What is left to measure is
    in [`multi-gpu-speed-unmeasured`](../backlog/multi-gpu-speed-unmeasured.md).

| Model, mode                                  | `pp512` `f32` | `pp512` `f16` | `tg128` `f32` | `tg128` `f16` |
| -------------------------------------------- | ------------- | ------------- | ------------- | ------------- |
| Qwen3-1.7B `Q4_K_M`, one card (`994ec6e`)    | 2,908.9       |               | 162.5         |               |
| Qwen3-1.7B `Q4_K_M`, `tensor_parallel`       | 1,547.1       | 1,745.6       | 21.6          | 19.2          |
| Qwen3-1.7B `Q4_K_M`, `pipeline`              |               |               | 127.0         |               |
| gemma-4-26B-A4B `Q4_K_XL`, `expert_parallel` | 898.2         | 951.3         | 22.5          | 21.7          |

One A770 alone gave 668.7 `pp512` on the same MoE model, at micro-batch 128
instead of the table's 1024, so the two do not compare directly.

One A770 with an integrated Vega 7 (7 CUs), the same MoE model, the host bounce
(`ep_p2p = false`), micro-batch 64, `-r 2`: equal expert bands 43.2 `pp512` and
7.1 `tg128`, `[112, 16]` 54.0 and 7.1, primary offload (`"auto"`) 94.4 and 9.5.

## Testing and verification

- **Accuracy and tuning gates:** `gpu_tolerance` (and `infr tune check`) holds
  models against the CPU reference across shallow and deep contexts
  ([`testing/gpu-tolerance.md`](../testing/gpu-tolerance.md));
  `work_split_parity` verifies bit-identical outputs under forced 1 ms
  work-split cuts.
- **Offline / CI-safe checks:** `caps_tests` checks synthetic multi-vendor
  capability matrices, `spec_tests` and `precision_tests` validate parameter
  specialization and precision tables,
  `no_builtin_row_selects_an_experimental_kernel` guards `table.toml`, and
  `shader_builtin_lint` runs `spirv-val` and checks storage-only descriptor
  usage on every compiled SPIR-V module.
