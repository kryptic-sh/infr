# 55 — Remaining kernel op fusions across Vulkan and Metal

**Date:** 2026-12-25

**Status:** scoped (2026-12-25); follows plan 54

## Goal

Close the remaining op-fusion gaps across the Vulkan and Metal backends,
following [the kernel optimization loop](../perf/kernel-optimization-loop.md):

1. Every slice holds accuracy: bit-identical where the fused arithmetic is
   identical, or within existing CPU-reference tolerance bounds in
   [docs/testing/gpu-tolerance.md](../testing/gpu-tolerance.md) without widening
   bounds.
2. Intermediate slices go through a coder + independent reviewer loop and a
   light gate (`cargo fmt --all -- --check`, scoped `cargo clippy`, targeted
   crate tests, `INFR_TEST_TOKENS_UPDATE=1` when precision tokens or snapshots
   change, and `no_local_file_citations` for doc changes).
3. After S1–S5 land, run one end-of-plan pass on `Vulkan0`: the full `AGENTS.md`
   gate, GPU seam tolerance with `INFR_TEST_REQUIRE_MODELS=1`, ABBA
   `infr compare --standard` against the pre-plan baseline, and in-place
   device-page updates under [docs/perf/devices/](../perf/devices/).
4. Check `gatr mode` before heavy local build, lint, or test work: run heavy
   jobs under `gatr job` in `normal` mode, or use CI in `low-compute` mode.

## Gap matrix and dependencies

| Area                     | Open gap                                                                                                                                                                                    | Target / tuning lever                                                                                                                                                        | Slice |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----- |
| `Add + RmsNorm`, MoE add | CPU fuses `Add + RmsNorm` (`CpuFusionPlan::add_rms_norm`) and `MoeFfn + Add`; Vulkan has neither, and `small_m` zeroes `dst` before `moe_accumulate(_scaled)`                               | Vulkan `add_rmsnorm` kernel (optional `-DQ8`), residual epilogue on `moe_accumulate(_scaled)` and `moe_scatter_reduce`, drop the separate `zero`                             | S1    |
| `-DQ8` producers         | `mul_sigmoid`, split `gelu_mul_off`, MoE `small_m` activation, LFM3 `head_gate` / `shortconv` still emit f32 and run a separate `quant_q8` before the next `Linear`                         | Add `-DQ8` builds and `next_linear_q8_consumer` gating matching `gated_act.rs`, plus `mmv_memo` reuse for `xb` in `small_m`                                                  | S2    |
| `Linear + Add`           | Streamed decode weights unconditionally lose the fused residual via `unfuse_streamed_adds`; GPU `allow_prefill` is `false` and multi-row GEMVs lack a residual epilogue                     | Route fused add through `_at` BDA recorders, remove the streamed unfuse, add gated `-DUSE_RES` to `native_mmv_mrow` / `native_gemv_mrow` / `exl3_mmv_mrow` and prefill GEMMs | S3    |
| KV write fusion          | `plan_kv_write` fuses only f16 `Rope`/`QkNormRope -> WriteKv`; Q8_0 K caches keep the `k16` round-trip, V-side `QkNorm -> WriteKv` is split, and Llama4 post-RoPE L2-norm blocks the K pair | Extend `plan_kv_write` for Q8_0 K cache, fuse V-side `QkNorm -> WriteKv` (and Gemma4 `Copy` when `wv == None`), collapse Llama4 L2-norm + `WriteKv`                          | S4    |
| DeltaNet / Metal         | Qwen3.5/3.6 prefill emits 3 `CopyStrided` per DeltaNet layer; Metal disables `kv_write` and runs `Op::RmsNormAdd` on the host                                                               | Strided prefill reads in DeltaNet shaders; Metal `kv_write: true` and on-GPU `RmsNormAdd`                                                                                    | S5    |

## Ordered slices

### S1 — `Op::Add + Op::RmsNorm` (`add_rmsnorm`) and MoE residual-add epilogue

Fuse the pre-norm residual add into the RMSNorm and fuse `MoeFfn`'s residual add
into its accumulate/scatter epilogue. The new `add_rmsnorm` kernel computes
`dst = rmsnorm(a + b)`, distinct from the existing `rmsnorm_add`
(`Op::RmsNormAdd`, `dst += rmsnorm(x) * w` in `recorder/norm.rs`).

- **Targets:**
  - `crates/infr-vulkan/shaders/add_rmsnorm.comp` (new `dst = rmsnorm(a + b)`
    kernel with optional `-DQ8` output matching `quant_q8` / `rmsnorm_q8` bit
    for bit), registered in `crates/infr-vulkan/build/accessors.rs` and
    `crates/infr-vulkan/build/shaders/misc.rs`; or an `-DADD_IN` build of
    `crates/infr-vulkan/shaders/rmsnorm.comp` if it keeps one body and the
    existing `GATE` / `ADD` / `F16IO` / `NO_WEIGHT` / `WIDE` / `Q8` matrix
    clean.
  - `crates/infr-vulkan/src/recorder/norm.rs` (and
    `crates/infr-vulkan/src/recorder/elementwise.rs` if elementwise is touched)
    (recorder method and push constants) and
    `crates/infr-vulkan/src/adapter/lower/norm_rope.rs` (lowering and Q8 gating
    through `next_linear_q8_consumer` + `mmv_memo`, mirroring `rmsnorm`'s `-DQ8`
    path).
  - Shared planning: mirror the CPU match in
    `crates/infr-cpu/src/exec/fusion.rs` (`CpuFusionPlan::add_rms_norm`, built
    by `plan_cpu_fusions`) and `CpuBackend::op_add_rms_norm` in
    `crates/infr-cpu/src/exec/norm_rope.rs`, adding an `Add` → `RmsNorm` fusion
    to `crates/infr-core/src/fusion.rs` (or the Vulkan planner) with the same
    `x == add_dst`, `add_dst != norm_dst`, `n == rows * dim`, and live-range
    checks; guard against arena aliasing alongside `unfuse_arena_aliasing_adds`
    in `crates/infr-vulkan/src/adapter/exec.rs`.
  - `crates/infr-vulkan/shaders/moe_accumulate.comp`,
    `crates/infr-vulkan/shaders/moe_accumulate_scaled.comp`,
    `crates/infr-vulkan/shaders/moe_scatter_reduce.comp`,
    `crates/infr-vulkan/src/recorder/moe.rs`,
    `crates/infr-vulkan/src/adapter/lower/moe/small_m.rs`,
    `crates/infr-vulkan/src/adapter/lower/moe/batched.rs`, and
    `crates/infr-vulkan/src/adapter/paged_moe.rs`: add a residual-add epilogue
    (`dst = residual + acc`, or overwrite `=` on the first pass) and drop
    `rec.zero(dstb, rows * ne)` in `small_m.rs` by writing `=` / `+ residual`.
    Extend the fusion plan with `MoeFfn → Add` (the CPU `moe_add` shape) so the
    residual operand reaches the lowering.
- **Preconditions:**
  - `add_rmsnorm`: `rows > 0`, `dim > 0`, f32 `a`, `b`, `weight`, and output;
    for `-DQ8`, `dim % 32 == 0`, `rows * dim` fits `u32`, and a valid
    `next_linear_q8_consumer` with no raw-f32 reader; preserve operand order and
    `quant_only` semantics where applicable.
  - MoE epilogue: `n` matches the `MoeFfn` output width, the `Add` operand order
    is preserved (as `add_ordered` / `dst_is_a` do), and `dst_only_read_by_next`
    holds before the fusion is planned.
- **Verification:**
  - Unit tests: fusion planner matches and rejects the aliasing / multi-reader
    cases; shader precision checks show `add_rmsnorm` bit-identical to `add` +
    `rmsnorm` and its `-DQ8` output bit-identical to `quant_q8`; MoE residual
    epilogues bit-identical to zero + accumulate + add for both `prescaled`
    modes and `moe_accumulate_scaled`.
  - GPU parity on `Vulkan0` for decode (`m = 1`, `small_m` and `moe_accumulate`)
    and prefill (`rows > 1`, `small_m`, `batched`, `paged_moe`), plus the
    matching `gpu_seam_tolerance` cases.
  - `cargo test -p infr-core --test no_local_file_citations` passes; light gates
    pass on touched crates.

### S2 — Remaining `-DQ8` activation producers (`mul_sigmoid`, split `gelu_mul_off`, MoE `small_m`, LFM3 `head_gate` / `shortconv`)

Fuse activation quantization into the remaining producers that immediately feed
an int8 `Linear`, removing one `quant_q8` dispatch and the f32 activation
round-trip where the consumer already accepts Q8.

- **Targets:**
  - `crates/infr-vulkan/shaders/mul_sigmoid.comp` and
    `crates/infr-vulkan/build/shaders/misc.rs`: add a `-DQ8` build
    (`mul_sigmoid_q8`) that honors the existing `gate_stride` / `gate_row_width`
    / `gate_block_width` interleaved read and writes `(qa, dact, sact)`
    bit-identically to `quant_q8`; wire it in
    `crates/infr-vulkan/src/recorder/elementwise.rs` and the
    `Activation::Sigmoid` arm of
    `crates/infr-vulkan/src/adapter/lower/gated_act.rs` (Qwen3.5 `attn_out_gate`
    in `crates/infr-llama/src/seam/runner/attention.rs` before `wo`).
  - `crates/infr-vulkan/shaders/silu_mul.comp`: add the split GeGLU Q8 build
    (`silu_mul.comp -DGELU -DQ8`, recorder twin of `gelu_mul_fused_q8`) and
    route `gelu_mul_off` in `crates/infr-vulkan/src/adapter/lower/gated_act.rs`
    and `crates/infr-vulkan/src/recorder/elementwise.rs` through it when the
    next op is an eligible `Linear`.
  - `crates/infr-vulkan/src/adapter/lower/moe/small_m.rs` and
    `crates/infr-vulkan/src/adapter/lower/moe.rs`: for `rows > 1` `Q4_K` roles,
    emit the activation directly into the `down_q8` buffers via `silu_mul_q8` /
    `silu_mul_fused_q8` / `gelu_mul_fused_q8` (and the split GeGLU Q8 build),
    skipping the separate `quant_q8(abuf, ...)`; thread `mmv_memo` through
    `MoeFfnCx` so `small_m` reuses an already-quantized `xb` instead of calling
    `quant_q8(xb, ...)` unconditionally, and publishes its Q8 buffers for a
    following consumer. Keep `small_m_int8_roles` and `prefill_is_f32_only`
    consistent.
  - `crates/infr-vulkan/shaders/head_gate.comp` and
    `crates/infr-vulkan/shaders/conv1d_silu.comp -DSHORTCONV` (plus
    `crates/infr-vulkan/shaders/conv1d_silu_par.comp -DSHORTCONV` if the batch
    path is the one wired): add `-DQ8` builds feeding LFM3's `wo` and `out_proj`
    `Linear`; wire
    `crates/infr-vulkan/src/adapter/lower/attention.rs::head_gate` and
    `crates/infr-vulkan/src/adapter/lower/recurrent.rs::short_conv`, and their
    emitters in `crates/infr-llama/src/seam/runner/attention.rs` and
    `crates/infr-llama/src/seam/runner/shortconv.rs`.
- **Preconditions (matching `gated_act.rs`):**
  - `rows > 0`, `nff > 0`, `nff % 32 == 0` (or `n % 32 == 0` for the flat
    `head_gate` / `conv1d_silu` outputs), `rows * nff` fits `u32`, f32 inputs
    and output, and `next_linear_q8_consumer` returns an eligible int8 consumer
    (including the `!streamed` check in
    `crates/infr-vulkan/src/adapter/linear_route/quantized.rs`).
  - Keep the existing strided / interleaved read layouts in the Q8 builds; for
    `head_gate` and `shortconv` in-place or token-serial outputs, quantize each
    contiguous 32-element block from the same values written to `y`, using
    wave32 subgroups and `exact_div` / `roundEven` as `silu_mul.comp` does.
- **Verification:**
  - Per-kernel precision and GPU parity tests prove each `-DQ8` producer
    bit-identical to its f32 kernel followed by `quant_q8` on `Vulkan0`,
    including strided gate inputs, in-place `head_gate`, and the token-serial
    and batch `shortconv` paths.
  - Multi-row MoE `small_m` parity on `Vulkan0` (rows 2–8, `Q4_K`,
    `small_m_int8_roles` on/off) and `mmv_memo` reuse tests; LFM3 and Qwen3.5
    seam tolerance cases without widening bounds.
  - Refresh `crates/infr-vulkan/src/precision_table/` and
    `crates/infr-vulkan/src/precision_tokens/` snapshots with
    `INFR_TEST_TOKENS_UPDATE=1` for every new kernel build; light gates pass on
    touched crates.

### S3 — Prefill / multi-row `Linear(m > 1) + Op::Add` epilogue and streamed decode `Linear + Add`

Make the residual-add fusion hold for streamed decode weights and for
prefill/multi-row GEMMs instead of unfusing the pair.

- **Targets:**
  - `crates/infr-vulkan/src/adapter/replay.rs` (`unfuse_streamed_adds`),
    `crates/infr-vulkan/src/adapter/exec.rs` (`execute_static`'s `plan_for` and
    `unfuse_arena_aliasing_adds`), and
    `crates/infr-vulkan/src/adapter/lower/linear.rs` (`fused_add_gemv`): the
    fused-add recorders `linear_add_mmv_at`, `linear_add_native_at`,
    `linear_add_at`, `linear_kq_warp_at`, `linear_exp_kq_warp_i8_at`, and
    `linear_mmv_q2_warp_mode_at` already take the weight's 64-bit BDA address,
    so pass the streamed slot address through the fused path (handle `wsub`
    before the fused-add branch instead of rejecting it) and remove the
    unconditional streamed unfuse; keep an explicit refusal only for weights
    without a device address.
  - `crates/infr-vulkan/build/shaders/mmv.rs`,
    `crates/infr-vulkan/shaders/native_mmv_mrow.comp`,
    `crates/infr-vulkan/shaders/native_gemv_mrow.comp`,
    `crates/infr-vulkan/shaders/exl3_mmv.comp`, and the recorders
    `crates/infr-vulkan/src/recorder/linear_mmv.rs`, `linear_native.rs`,
    `linear_kq.rs`, `linear.rs`, `exl3.rs`: add opt-in / gated `-DUSE_RES`
    epilogues to the multi-row GEMV builds (`native_mmv_mrow` currently has
    `-DUSE_RES` only for the `rows == 1` m4 builds; `native_gemv_mrow` and
    `exl3_mmv_mrow` have none) and lift the `rows == 1` residual restriction in
    `linear_mmv_mrow_at` / variant selection.
  - Prefill GEMMs: add a gated residual epilogue to the prefill matmul routes
    used by `crates/infr-vulkan/src/adapter/lower/linear.rs` and
    `crates/infr-vulkan/src/adapter/linear_route/` (`native_gemm*` /
    `native_gemm_mmq*`) and set `LinearAddCfg::allow_prefill` in
    `crates/infr-vulkan/src/adapter.rs::fusion_cfg` only where the selected
    route has a residual build; mirror the config in
    `crates/infr-metal/src/exec.rs` where Metal's prefill route can fuse. Keep
    `unfuse_arena_aliasing_adds` covering x/dst arena overlap and zero-fill
    requirements for the absorbed `Add`.
- **Verification:**
  - Fusion-planner tests cover `allow_prefill` true/false, operand order,
    live-range rejection, and the arena-aliasing unfuse; recorder tests assert
    the `_res` variant is dispatched for multi-row and streamed shapes.
  - Per-kernel and adapter parity on `Vulkan0`: fused `Linear + Add`
    bit-identical to `Linear` + `Add` for `m = 1`, `m = 2..8`, and prefill
    `m > 8`, on streamed decode weights and resident weights, for every format
    that gains a residual build.
  - `gpu_seam_tolerance` decode and prefill cells pass; light gates pass on
    touched crates.

### S4 — `Q8_0` KV cache & V-side `WriteKv` fusion

Extend `plan_kv_write` beyond f16 K rows so quantized K caches and V-side
norm/write pairs stop taking extra dispatches and intermediate scratch.

- **Targets:**
  - `crates/infr-core/src/fusion.rs` (`plan_kv_write`) and
    `crates/infr-vulkan/src/adapter/lower/norm_rope.rs` (`qk_norm_rope`,
    `rope`): fuse `QkNormRope` / `Rope` → `WriteKv` directly into a `Q8_0` K
    cache, eliminating the `k16` intermediate and the separate `store_q8` /
    `store_q8_dyn` dispatch
    (`crates/infr-vulkan/src/recorder/attention_kv_store.rs`,
    `crates/infr-vulkan/shaders/store_q8.comp`). Preserve the SWA ring wrap rule
    (`pos % cap_rows`, split writes when a batch crosses the wrap) and require
    `row_stride % 32 == 0` for the Q8 block layout; cover static and dynamic
    decode paths, and update the Q8-cache gate in
    `crates/infr-vulkan/src/adapter/lower/attention.rs::write_kv` and the replay
    checks in `crates/infr-vulkan/src/adapter/eligibility.rs` /
    `crates/infr-llama/src/seam/runner/decode/replay.rs`.
  - V-side `QkNorm` → `WriteKv`: extend the planner and
    `crates/infr-vulkan/src/adapter/lower/` (norm/write lowering and
    `crates/infr-vulkan/src/adapter/lower/attention.rs`) so Gemma4's weightless
    V-norm writes the f16 or Q8_0 V cache directly, absorbing its `WriteKv`;
    when `aw.wv == None` (Gemma4 full layers), fold the preceding `Op::Copy` of
    the raw K projection into the QkNorm read
    (`crates/infr-llama/src/seam/runner/attention.rs`), eliminating both `Copy`
    and `WriteKv`.
  - Llama4 post-RoPE L2 norm: `crates/infr-llama/src/seam/runner/attention.rs`
    emits `Rope` → weightless `QkNorm` → `WriteKv`; teach `plan_kv_write` (and
    the rope/qk-norm lowering) to collapse that chain into the K cache write (L2
    norm + store in the rope write path or a fused post-rope norm/write kernel),
    removing the standalone norm and `WriteKv` and clearing the `llama4` /
    `no_rope_step` replay refusals in
    `crates/infr-vulkan/src/adapter/eligibility.rs` /
    `crates/infr-llama/src/seam/runner/decode/replay.rs` where the fused kernel
    provides the dyn path.
- **Verification:**
  - Fusion-planner unit tests cover Q8_0 block alignment, f16 vs Q8_0 cache
    dtype, SWA ring wrap, V-side and Llama4 chain matching, liveness, and the
    existing f16 negative cases.
  - Bit-identity tests on `Vulkan0`: fused Q8_0 K write matches unfused
    `QkNormRope`/`Rope` + `store_q8`; V-side fused write matches `QkNorm` +
    `WriteKv`; Gemma4 `wv == None` and Llama4 K-cache contents match the unfused
    path in static and replay decode.
  - `gpu_seam_tolerance` for Qwen3/Gemma4/Llama4 Q8_0 KV cases passes; refresh
    precision tokens/snapshots if new kernel variants are added; light gates
    pass on touched crates.

### S5 — DeltaNet prefill `CopyStrided` x3 elimination and Metal `plan_kv_write` + `Op::RmsNormAdd` GPU kernel

Remove the per-layer DeltaNet prefill copies and bring Metal to parity on the
KV-write fusion and `RmsNormAdd`.

- **Targets (Vulkan / seam):**
  - `crates/infr-llama/src/seam/runner/deltanet.rs`: emit
    `Op::DeltaNet { src_stride }` for prefill as well as decode (drop the
    `batch == 1` gate on backends reporting `Backend::deltanet_strided`, as
    declared in `crates/infr-core/src/backend.rs` and
    `crates/infr-vulkan/src/lib.rs`), eliminating the three `Op::CopyStrided`
    dispatches per DeltaNet layer.
  - `crates/infr-vulkan/shaders/deltanet_norm.comp`,
    `crates/infr-vulkan/shaders/deltanet_prep.comp`,
    `crates/infr-vulkan/shaders/deltanet_seq.comp`, and the chunked path in
    `crates/infr-vulkan/shaders/deltanet_chunked.comp` /
    `deltanet_strided.comp`: support strided Q/K/V reads from the single
    `conv1d` output (`q` at 0, `k` at `n_khead * head_k`, `v` at
    `2 * n_khead * head_k` within each row, stride `src_stride`) in the
    multi-row kernels; alternatively have
    `crates/infr-vulkan/shaders/conv1d_silu_par.comp` (and `conv1d_silu.comp`)
    write split Q/K/V outputs directly, removing the copies without changing
    DeltaNet reads.
  - `crates/infr-vulkan/src/adapter/lower/recurrent.rs` (remove the
    `src_stride > 0 && chunked` refusal and select the strided multi-row
    kernels), `crates/infr-vulkan/src/recorder/recurrent.rs` (push constants and
    dispatch for the strided variants), and
    `crates/infr-vulkan/src/adapter/linear_route/recurrent.rs`.
- **Targets (Metal):**
  - `crates/infr-metal/src/exec.rs`: set `kv_write: true` in `fusion_cfg()` and
    thread `plan.kv_write` into the op walk (`RunCtx` / `MetalDispatch`) like
    Vulkan's `fused_kv_write`; `crates/infr-metal/src/exec/norm_rope.rs`
    (`qk_norm_rope`, `rope`), `crates/infr-metal/src/exec/kv_write.rs`, and
    `crates/infr-metal/shaders/rope_ffn.metal` (and `kv_cache.metal` if needed):
    write the f16 KV cache row directly from the fused rope/norm kernel,
    skipping the standalone `WriteKv` for eligible pairs, keeping the existing
    `check_kv_write` bounds check and the f16-cache dtype gate.
  - `crates/infr-metal/src/exec/norm_rope.rs::rmsnorm_add`,
    `crates/infr-metal/shaders/elementwise_norms.metal`,
    `crates/infr-metal/src/policy.rs`, and
    `crates/infr-metal/src/exec/exec_tests.rs`: implement `Op::RmsNormAdd` as an
    on-GPU Metal kernel instead of `ensure_host` + host scalar loop; update
    policy/eligibility and the `replay_refuses_graphs_with_host_computed_ops`
    assertion that currently pins `RmsNormAdd` as host-only (replace it with
    another genuinely host-only op so the refusal coverage stays).
- **Verification:**
  - DeltaNet: seam op parity
    (`crates/infr-llama/tests/seam_op_parity/recurrent.rs`) and
    `crates/infr-llama/src/seam/runner/runner_tests/deltanet.rs` pass for both
    strided and unstrided graphs; Qwen3.5/3.6 prefill on `Vulkan0` shows no
    `CopyStrided` for Q/K/V and matches the CPU reference within tolerance;
    recorder tests assert the expected strided kernel names and dispatch counts.
  - Metal: `RmsNormAdd` and fused KV-write parity tests in
    `crates/infr-metal/tests/parity/` (including `recurrent.rs` and
    `attention.rs` suites) pass on macOS CI
    (`cargo clippy -p infr-metal -p infr-llama --all-targets --locked -- -D warnings`
    and the `infr-metal` lib + parity + replay test set), since Metal kernels
    cannot run on the Linux `Vulkan0` host; local Linux checks cover the non-GPU
    policy/replay tests.
  - Refresh precision tokens/snapshots for new Vulkan strided kernels; light
    gates pass on touched crates.

## End-of-plan gate and measurement pass (Step 4)

Once S1–S5 are all landed:

1. Run the full `AGENTS.md` gate: `cargo fmt --all -- --check`,
   `cargo clippy --workspace --all-targets --locked -- -D warnings` (plus the
   `infr-llama/mutations` and `infr-cli/profile` feature-matrix clippy
   commands), `cargo build --workspace --locked`,
   `cargo nextest run --workspace --locked`,
   `cargo test --doc --workspace --locked`, the `RUSTDOCFLAGS` intra-doc-link
   check, the planted GPU-tolerance CPU tests, `cargo audit`, `cargo machete`,
   the cross-target Apple/Windows `cfg` clippy commands, and
   `cargo test -p infr-core --test no_local_file_citations`.
2. Run the GPU seam tolerance suite serially on `Vulkan0` with
   `INFR_DEV=Vulkan0 INFR_TEST_REQUIRE_MODELS=1` and `INFR_TOL_REFCACHE=on`,
   covering the fused ops' models and configurations (Qwen3, Qwen3.5/3.6,
   Gemma4, Llama4, MoE `small_m`/batched/paged, Q8_0 KV).
3. Run ABBA `infr compare --standard` against the pre-plan baseline on
   `Vulkan0`, with shallow and `d16k` / `d32k` cells, both tools' raw `t/s`
   beside every ratio, and the baseline commit and device/driver recorded; run
   heavy work under `gatr job` and timings under `gatr perf` as the project
   rules require. Run the equivalent Metal parity/benchmark check on macOS CI or
   the Metal machine.
4. Update the device page under [docs/perf/devices/](../perf/devices/) (for
   example [rx7900xtx-radv.md](../perf/devices/rx7900xtx-radv.md)) in place with
   the latest summary rows and `Runs` provenance, replacing superseded entries;
   record technical findings in [docs/kernel-tuning.md](../kernel-tuning.md),
   [docs/perf/vulkan-long-context.md](../perf/vulkan-long-context.md),
   [docs/perf/vulkan-decode.md](../perf/vulkan-decode.md), and
   [docs/perf/results.md](../perf/results.md).
5. Retire this plan once closed: move any leftovers to `docs/backlog/`, delete
   this file, and mark line `55` done without a link in
   [docs/plan/README.md](README.md).
