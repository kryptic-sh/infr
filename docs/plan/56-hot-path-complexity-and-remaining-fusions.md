# Plan 56 — Host Hot-Path Complexity and Remaining Kernel Fusions

Created 2026-12-26 after the post-Plan-54/55 codebase audit. Tracks the
uncovered host `O(N^2)` / per-forward allocation bottlenecks and remaining
unfused kernel dispatch opportunities across Vulkan, CPU, Metal, and the shared
runner.

Already tracked elsewhere (not repeated here):

- `rmsnorm.fuse_q8_max_dim > 1024` and `rows > 1` `Attention`/`Mla` `-DQ8`
  fusion: `docs/backlog/int8-quantize-fusion.md`
- Bonsai `gdn_v_grouped` head-permutation fold and `Q1_0`/`PTQ1_0` GPU prefill
  speed: `docs/backlog/bonsai-gpu-speed.md`
- Metal int8 activation quantization / `-DQ8` fusion:
  `docs/plan/50-metal-kernel-speed.md`
- Immediate Plan 55 S3/S4 fix (`fusion.rs` CSR `LivenessIndex` +
  `linear_q8_consumer_for` prefill `is_fused_add`): landing before Plan 54/55
  retirement.

## Track A — Host Hot-Path Complexity and Allocations

### S1 — Zero-alloc `Op::visit_io`, single `plan_fusions` per `execute_static`, and `O(1)` `zero_fill_due`

- Add a zero-alloc `Op::visit_io` visitor in `crates/infr-core/src/graph/op.rs`
  and migrate hot-path callers (`ssa_split_internals`,
  `plan_arena_with_scratch`, `unfuse_arena_aliasing_adds`,
  `paged_handoff::state_plan`, `PipelineBackend::prepare`) off `Op::io()`'s
  per-op `Vec<TensorId>` allocations; hoist loop-local `touched`/`split_done`
  scratch `Vec`s.
- Eliminate the 2 redundant `graph_decode_refusal` → `plan_fusions` calls per
  `execute_static_inner` (`exec.rs`) by reusing the `FusionPlan` / eligibility
  already computed for the SSA graph.
- Replace `ArenaRuntime::zero_fill_due`'s `O(N * S)` scan over all arena slots
  on every op with a pre-filtered, `first_op`-sorted `pending_zf: Vec<usize>`
  plus a monotonic cursor (`O(1)` amortized, single branch when empty).
- Precompute `needed: Vec<TensorId>` per `Segment` once in
  `PipelineBackend::prepare()` instead of rebuilding a `HashSet` per forward in
  `PipelineBackend::execute()`.

### S2 — Bucketed `greedy_place` and `O(N)` `exl3_linear` fold table

- Bucket placed intervals in `crates/infr-core/src/graph/arena.rs`
  (`greedy_place`) by op-index blocks (32 or 64 ops per bucket) so each interval
  checks only buckets overlapping `[first_op..=last_op]`, reducing placement
  from `O(I^2)` to `O(I * peak_live)`.
- Precompute EXL3 `Fold` decisions once per forward/recording in a single `O(N)`
  pass in `crates/infr-vulkan/src/adapter/exl3_linear.rs`, replacing the 5×
  per-projection × up to 4 `O(N)` `op.io()` scans across `arena_scratch` and
  `lower/{linear,arithmetic}`.

### S3 — CPU `plan_cpu_fusions` `O(N)` liveness, `pin_op_weights` fast-path, and layer-major prefill scoping

- Replace the 3 `O(N^2)` `op.io()` loops in `crates/infr-cpu/src/exec/fusion.rs`
  (`dst_only_read_by_next`, `classify_quant_consumers`, `has_later_quant_read`)
  with a single `O(N)` pass using `Op::visit_io`.
- Early-return in `crates/infr-cpu/src/paged_weights.rs` (`pin_op_weights`)
  before `Instant::now()` and `Op::io()` when the backend has no paged weights.
- Scope `declare_kv`, `declare_weights`, and `bind_layer_io` in
  `crates/infr-llama/src/seam/runner/{prefill,build}.rs` to the active
  `l_first..l_end` span so layer-major prefill is `O(L * C)` rather than
  `O(L^2 * C)`.

## Track B — Remaining Vulkan and Shared-IR Kernel Fusions

### S4 — Coopmat prefill `Linear(m > 1) + Add` (`-DUSE_RES`)

- Add `-DUSE_RES` residual epilogues to `native_gemm_warp`,
  `native_gemm_i8cm_kq`, and `native_gemm_warp_cm8` so coopmat GPUs
  (RDNA3/RDNA4/NVIDIA/Arc) stop falling back to separate `Linear` + `Add` on
  prefill `o_proj` and `down_proj` (2 dispatches and one `[m, ne]` global-memory
  round-trip saved per layer).

### S5 — Fused-QKV prefill strided consumers and Qwen2 `AddBias` prologue

- Give `QkNormRope`, `Rope`, and `WriteKv` `x_off` + `x_stride` directly into
  `qkvbuf` so fused-QKV prefill drops 3 `CopyStrided` dispatches per layer.
- Fold Qwen2/Qwen2.5 Q/K/V `AddBias` into `Rope` and `WriteKv` prologues (3
  dispatches saved per layer in decode and prefill without duplicating GEMV/GEMM
  shaders).

### S6 — Model-family norm, scale, shared-expert MoE, and BitNet folds

- **DiffusionGemma router input:** pre-scale `router_scale` by `1/sqrt(ne)` at
  load so `RmsNorm → Scale → MulVec` collapses to 1 `RmsNorm` (2 dispatches per
  layer).
- **Gemma4 `post_ffw` and `layer_scale`:** reuse `Op::RmsNormAdd` when
  `per_layer_inp` / `layer_scale` blocks `Add + RmsNorm`, and fold standalone
  end-of-layer `Op::Scale` (1–2 dispatches per layer).
- **Shared-expert MoE (`qwen35moe`, `llama4`) and Llama4 `weight_before`:** fuse
  `MoeSharedExpertAdd` + `Add` and shared-expert `wgate`/`wup` (`wgu`), and fold
  Llama4 `weight_before` scale into `silu_mul` (2–4 dispatches per layer).
- **BitNet `RmsNorm → ActQuant`:** fuse the 3–4 per-layer `RmsNorm` + `ActQuant`
  pairs (decode and prefill).

### S7 — DeepSeek MLA `mla_kv_norm_rope_write` and Indexer folds

- Collapse MLA `emit_kv_row`'s 7 post-`Linear` dispatches (`CopyStrided × 4` +
  `RmsNorm` + `Rope` + `WriteKv`) into one `mla_kv_norm_rope_write` kernel (6
  dispatches saved per layer in decode and prefill).
- Fuse DeepSeek V3.2 Indexer `LayerNorm → Rope → WriteKv`, `Rope → MulVec`, and
  `LightningIndexer → TopkMask` (4 dispatches saved per layer).

## Track C — Metal Fusion Parity

### S8 — Metal `Add + RmsNorm`, `MoeFfn + Add`, `Iq4Nl` `Linear + Add`, and `deltanet_strided`

- Enable `add_rms_norm: true` (`add_rmsnorm` MSL kernel), `moe_add: true`
  (`moe_reduce` residual epilogue), `Iq4Nl` in `linear_add_weight_ok`, and
  `Backend::deltanet_strided()` in `crates/infr-metal` (1–3 dispatches saved per
  layer; verified via `aarch64-apple-darwin` cross-clippy and macOS CI).

### S9 — Metal prefill `Linear(m > 1) + Add` and `KvWriteMode::Full`

- Add residual epilogues to Metal multi-row/tiled GEMMs (`allow_prefill: true`,
  2 dispatches saved per layer in prefill) and `KvWriteMode::Full` (`Q8_0`
  K-cache, Gemma4 V-norm + `Copy` fold, Llama4 `Rope → QkNorm → WriteKv`, 1–3
  dispatches saved per layer).

## Verification

- Track A slices: unit tests proving bit-identical outputs/plans +
  `execute_static` `pp2`/`pp4`/`pp8` ABBA host-overhead checks on `Vulkan0` (and
  CPU bench for S3).
- Track B slices: GPU bit-identity / tolerance parity tests on `Vulkan0` +
  `INFR_PROF_OPS=1` verifying dispatch reduction and zero lost `-DQ8` producers.
- Track C slices:
  `cargo clippy --target aarch64-apple-darwin -p infr-metal --all-targets -- -D warnings`
  and green macOS CI job.
