# Multi-GPU performance optimization (TP, EP, Pipeline, and replicas)

**Status:** in progress (2026-12-30): S1 (parallel rank execution) started;
S2–S6 planned.

After fixing per-forward `AllReduce` re-initialization
(commit `ec19043bb`,
via `AllReduceCache` in `crates/infr-vulkan/src/tp_allreduce.rs`), multi-GPU
Vulkan execution still leaves major throughput on the table across tensor
parallelism (`TensorParallelBackend`), expert parallelism
(`ExpertParallelBackend`), layer-split pipeline (`PipelineBackend`), and
multi-device serving (`infr multi`): serial per-rank dispatch, multiple host
round-trips per all-reduce, disabled GPU-resident decode fast paths, unfused
QKV/Gate+Up projections in TP, `F32`-only boundary transfers, and missing
load-balanced replica routing.

## S1 — Parallel rank execution in TP and EP (started)

**Files:** `crates/infr-vulkan/src/tp.rs`, `crates/infr-vulkan/src/ep.rs`,
`crates/infr-vulkan/src/multi.rs`

- **Problem:** `TensorParallelBackend::execute` and
  `ExpertParallelBackend::execute` iterate `for r in 0..w` sequentially, calling
  `self.ranks[r].execute(seg.plans[r].as_ref(), &sub)?` one device at a time.
  Because `VulkanBackend::execute` blocks until each segment submission completes
  and synchronizes, the `W` GPUs serialize instead of overlapping compute across
  ranks.
- **Change:** Extract a shared concurrent segment-execution helper in
  `crates/infr-vulkan/src/multi.rs` (inline fast path when `w == 1`,
  `std::thread::scope` across ranks when `w > 1`) and drive both
  `TensorParallelBackend::execute` and `ExpertParallelBackend::execute` through
  it, so all `W` ranks execute each segment simultaneously before the boundary
  `AllReduce::reduce` step. `Buffer: Send + Sync` and per-rank disjoint
  `VulkanBackend` state allow scoped worker threads to borrow `bindings` and
  `prep.boundary` directly without extra copies.
- **Verification:** Add a barrier-synchronized concurrency unit test proving
  `w > 1` ranks enter execution simultaneously (no regression to serial
  dispatch) plus a 2-GPU benchmark and bit-identity check against `w == 1` /
  single-device execution (`tensor_parallel_matches_single_device`).

## S2 — All-reduce sync & submit consolidation

**Files:** `crates/infr-vulkan/src/tp_allreduce.rs`,
`crates/infr-vulkan/src/tp_sem.rs`

- **Problem:** `AllReduce::reduce_p2p_fenced` currently performs two separate
  sliced host-fence waits per boundary (`Phase::Publish` then `Phase::Gather`)
  followed by `AllReduce::run_reduce_plans`, which executes each rank's
  `reduce_plans[r]` (`Op::Add` chain) and calls `ranks[r].sync()` sequentially
  rank-by-rank. Every transformer layer hits two all-reduce boundaries, adding
  multiple host round-trips and sequential queue drains per layer.
- **Change:**
  1. Consolidate each rank's gather copies (`tp_submit_gather_fenced` /
     `tp_record_copies`) and `Op::Add` reduction chain (`build_reduce_graph`)
     into a single command buffer / submission per rank with a transfer-to-compute
     pipeline barrier, and run the per-rank publish/reduce submissions
     concurrently across ranks.
  2. Restore opt-in / bounded `VK_KHR_external_semaphore_fd` GPU-side ordering
     (`AllReduceMode::P2pSemaphore` using `TpExportSemaphore` /
     `TpImportSemaphore` via `tp_export_timeline`, `tp_import_timeline`,
     `tp_submit_copy_signal`, and `tp_submit_copies_wait` in `tp_sem.rs`) where
     cross-device `OPAQUE_FD` timeline semaphore import is supported and safe,
     preserving bounded wait/poisoning semantics so a lost or hung rank cannot
     stall healthy ranks indefinitely. Keep `AllReduceMode::P2pHostFence` and
     `AllReduceMode::Host` as automatic fallbacks when external semaphores or
     dma-buf P2P are rejected.
- **Verification:** Extend the `P2pWorld` state-machine unit tests in
  `crates/infr-vulkan/src/tp_allreduce.rs` for consolidated gather+reduce and
  bounded semaphore timeout/poisoning, and benchmark 2-GPU TP/EP decode before
  flipping any opt-in default.

## S3 — GPU-resident fast paths on multi-GPU

**Files:** `crates/infr-vulkan/src/tp.rs`, `crates/infr-vulkan/src/ep.rs`,
`crates/infr-vulkan/src/pipeline.rs`, `crates/infr-vulkan/src/multi.rs`,
`crates/infr-vulkan/src/adapter/exec.rs`,
`crates/infr-vulkan/src/adapter/replay.rs`

- **Problem:** `TensorParallelBackend::capabilities()`,
  `ExpertParallelBackend::capabilities()`, and `PipelineBackend::capabilities()`
  force `decode_replay`, `embed_gather`, `gpu_sample`, `gpu_sample_full_vocab`,
  `gpu_penalties`, `argmax_rows`, and `argmax_prob` to `false`, and
  `multi::segment` stamps `sub.no_decode_replay = true`. Consequently, the
  runner (`crates/infr-llama/src/seam/runner/`) falls back to per-token graph
  building, per-token host embedding uploads, per-token command-buffer
  re-recording, and full-vocab logit readbacks over PCIe.
- **Change:**
  1. Re-enable per-segment record-once `decode_replay` across ranks and pipeline
     stages (`multi::segment` preserves replay eligibility where supported, and
     each wrapper implements `Backend::decode_replay_ready` delegating to
     `adapter::decode_replay_ready` across its active rank/stage plans).
  2. Re-enable `embed_gather` and `gpu_sample` / `gpu_sample_full_vocab` /
     `gpu_penalties` / `argmax_rows` / `argmax_prob`: run on the first/last
     stage in `PipelineBackend` (replicated input token IDs or first-device
     embed, last-device logits/sampling), and replicated / rank-0 readback in
     `TensorParallelBackend` and `ExpertParallelBackend`.
- **Verification:** Multi-GPU decode replay and GPU-sampling parity tests
  comparing token-for-token output against the static host-embed / host-sample
  path, plus 2-GPU decode throughput measurements.

## S4 — Fused QKV and fused Gate+Up sharding in TP

**Files:** `crates/infr-vulkan/src/tp.rs`, `crates/infr-vulkan/src/tp/lower.rs`,
`crates/infr-vulkan/src/tp/buffer.rs`,
`crates/infr-llama/src/seam/binders/tp.rs`

- **Problem:** `TensorParallelBackend::capabilities()` sets
  `combined_gu = false`, which forces both `fuse_qkv_decision_of` and
  `fuse_gu_decision_of` off in `crates/infr-llama/src/seam/runner.rs`. Each
  layer therefore runs separate Q, K, V `Op::Linear` projections and separate
  Gate, Up `Op::Linear` + `Op::GatedAct` dispatches instead of fused projections,
  costing 3 extra dispatches and redundant input-activation reads per layer.
- **Change:**
  1. Lift `combined_gu = false` in `TensorParallelBackend::capabilities()` (when
     the underlying ranks support it).
  2. Extend `tp_weight_role` / `tensor_parallel_binder`
     (`crates/infr-llama/src/seam/binders/tp.rs`) to shard `WBytes::Concat` /
     fused weight groups (`attn_q` + `attn_k` + `attn_v` and `ffn_gate` +
     `ffn_up`) per rank: each rank receives its contiguous head slice of Q, K,
     and V concatenated into `[(qrow + 2 * kvrow) / W, ne]` for fused QKV, and
     its channel slice of Gate and Up concatenated into `[2 * (nff / W), ne]`
     for fused Gate+Up (`TpRole::Column`).
  3. Update `lower_tp_graph` in `crates/infr-vulkan/src/tp/lower.rs` to shard
     column-parallel `Op::Linear` `w_off` offsets by `1 / W` (for decode Q/K/V
     slices off the fused QKV weight) and shard prefill `Op::CopyStrided` offsets
     and strides over the fused `qkvbuf` (`Op::GatedActFused` already supports
     `Shard::Sharded` in `lower_tp_graph`).
- **Verification:** CPU unit tests for fused Gate+Up and fused QKV weight
  slicing and `lower_tp_graph` (`tp_tests.rs` and `binders/tp.rs`), plus 2-GPU
  parity and throughput comparison with and without fusion.

## S5 — Half-precision (`F16`/`BF16`) all-reduce transport

**Files:** `crates/infr-vulkan/src/tp_allreduce.rs`,
`crates/infr-vulkan/src/tp.rs`, `crates/infr-vulkan/src/ep.rs`

- **Problem:** `allreduce_elems` and `build_reduce_graph` in
  `crates/infr-vulkan/src/tp_allreduce.rs` currently accept `DType::F32` only.
  During prefill (and large-`n_embd` decode), transferring full `F32` partials
  doubles PCIe dma-buf / host-bounce traffic across all-reduce boundaries.
- **Change:** Add optional `F16` / `BF16` boundary transport in `AllReduce`
  (cast/narrow partials before publish and widen/accumulate in `F32` inside the
  per-rank reduce chain), gated behind a config/tuning knob (defaulting to
  `F32` until tolerance-verified across target models).
- **Verification:** CPU and GPU numerical tolerance tests comparing `F16` and
  `BF16` all-reduce transport against the `F32` transport, plus 2-GPU prefill
  (`pp512` / `pp2048`) throughput measurements before changing any default.

## S6 — `infr multi` load-balanced model replicas

**Files:** `crates/infr-server/src/state.rs`, `crates/infr-server/src/lib.rs`,
`crates/infr-server/src/admit.rs`, `crates/infr-cli/src/cmd/serve.rs`

- **Problem:** `cmd_multi` in `crates/infr-cli/src/cmd/serve.rs` currently
  disambiguates duplicate model specs into distinct IDs (`{stem}@Vulkan{dev}`),
  and `AppState::route` (`crates/infr-server/src/state.rs`) picks the first
  `ModelEntry` matching `id`, preventing multiple GPUs from serving one shared
  model ID behind a single load-balanced OpenAI/Anthropic endpoint (tracked in
  [`multi-gpu-modes-missing`](../backlog/multi-gpu-modes-missing.md)).
- **Change:**
  1. Allow multiple `ModelEntry` replicas to share one wire `id` (e.g.
     `infr multi model.gguf@Vulkan0 model.gguf@Vulkan1` under an explicit
     replica flag or shared-ID policy while keeping `/v1/models` and `/status`
     accurate).
  2. Update `AppState::route` (and admission/status/metrics helpers) to select
     among matching replicas using least-loaded scheduling (`ModelEntry::busy()`,
     `available_permits()`, `working()`, and slot capacity), with a
     prefix-affinity hook for future KV-cache-aware replica selection.
- **Verification:** Server unit and golden tests in `crates/infr-server/`
  covering multi-replica routing under concurrent slot saturation, `/v1/models`
  deduplication, `/status` / `/metrics` reporting, and prefix-affinity hook
  selection, then close the replica item in
  [`multi-gpu-modes-missing`](../backlog/multi-gpu-modes-missing.md).
