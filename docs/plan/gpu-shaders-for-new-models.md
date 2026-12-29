# Performant Vulkan GPU shaders for new models

**Status:** in progress (2026-12-29): **S1–S9 100% done** — S1
(`SwigluClamp::PostAct`, `step35` Vulkan refusal lifted), S2
(`Op::DeltaNet { grouped_heads: true }`, `qwen3next` Vulkan refusal lifted), S3
(`Op::Ssmax`, `mistral-large4` Vulkan refusal lifted), S4 (fast `Op::Mla`
`-DSINKS`/`-DNO_ROPE` and fast-kernel `attn_sinks` across
decode/partial/flash/nonfa/`nc_fa` + `_dyn` replay), S5 (hyper-connections &
elementwise gates), S6 (block-sparse `TopkMask`, `LightningIndexerCand`, paged
MoE `expert_ids` + `SwigluClamp::PreAct`; `qwen4exp` and `deepseek41` Vulkan
refusals lifted with synthetic Vulkan-vs-CPU parity verified on `Vulkan0`), S7
(`Op::Conv1dSilu { bias }`, `Op::ReluSquared`, ungated/LatentMoE ReLU²
`Op::MoeFfn`, `Op::Mamba2`, `nemotron_h` / `nemotron_h_moe` Vulkan refusal
lifted), S8 (`Op::Kda` Vulkan shaders & replay; `kimi-linear`, `hy_v4`, and
`glm5-next` Vulkan refusals lifted and synthetic Vulkan-vs-CPU parity verified),
and S9 (`S9a` `Op::MsaIndexer`/`Op::MsaAttention`/dense `SwigluOai` with
`minimax-m3` refusal lifted; `S9b` `Op::IndexPool`/`Op::IndexPoolSelect` with
`hy_v4_flash` refusal lifted and synthetic Vulkan-vs-CPU parity verified; `S9c`
`Activation::Situ`/`Op::AttnRes` with `kimi-k3`/`kimi-k31` refusals lifted);
**S10 is in progress** (`7c53196e` RX 7900 XTX `--standard --ctx 16384` ABBA
sweep recorded for `Ministral-3-3B-Instruct-2512` `Q4_K_M` and `gpt-oss-20b`
`MXFP4` on
[`docs/perf/devices/rx7900xtx-radv.md`](../perf/devices/rx7900xtx-radv.md) as
Run 19; `gpt-oss-20b` deep-prefill `hd=64` FlashAttention cliff resolved with
`attn_flash_sg_hd64` (`449 -> 2,295 t/s`, 5.1×), and batched/decode `MXFP4` MoE
speed remains tracked in
[`mxfp4-moe-vulkan-speed`](../backlog/mxfp4-moe-vulkan-speed.md); remaining
real-file sweeps stay open). Executes **after** all CPU reference and CPU
production implementations for `mistral-large4`,
[deepseek-v4-compressed](deepseek-v4-compressed.md),
[`models/qwen4exp.md`](../models/qwen4exp.md), `mistral4` / `mistral3` /
`minimax-m2` / `glm-dsa` / `minimax-m3` / `kimi-linear`,
[tencent-hunyuan-and-hy4-flash](tencent-hunyuan-and-hy4-flash.md), and
[frontier-and-emerging-models](frontier-and-emerging-models.md) are complete.

## Goal & Execution Order

Deliver performant, production-grade Vulkan compute shaders for every newly
landed and in-flight model architecture, verify all supported architectures in a
full GPU sweep, update the RX 7900 XTX device performance page with standardized
speed ratios, and open targeted follow-up optimization plans for any lagging
ops.

### Mandatory Engineering Rules

1. **CPU first:** every slice in this plan executes only after the corresponding
   CPU op contract, CPU reference, and synthetic `llama.cpp` CPU parity are
   complete.
2. **Performant production shaders from day one:** no naive scalar prototypes.
   Every kernel follows
   [`docs/internals/shader-guidelines.md`](../internals/shader-guidelines.md):
   - single-body `#ifdef` variants fused into existing fast shaders wherever
     possible, with shared helpers in `.glsl` includes;
   - coalesced 128-bit/64-bit loads (`vec4`/`uvec4`, `NW4`/`NW2`) and
     subgroup-first reductions via `wave64.glsl`;
   - shared-memory tiling with sub-32 KB LDS safety and compile-time
     specialization;
   - scalar-base BDA (`saddr`) addressing and storage-only bindings;
   - `precise` FMA ordering (`a * b + c` where sum order is pinned) and
     deterministic math includes;
   - decode-replay eligibility (`eligibility.rs`, `params.glsl`, `-DUSE_PARAMS`,
     zero per-step host readbacks);
   - `crates/infr-vulkan/src/precision_table.rs` and
     `crates/infr-vulkan/src/precision_tokens/*.snap` kept in sync.
3. **Verification gate per slice:**
   - `seam_op_parity` against CPU / `f64` reference across all active routes;
   - `gpu_tolerance` and `infr compare` where real files are runnable;
   - `INFR_PROF_OPS=1` dispatch verification confirming zero unintended scalar
     or quantized fallbacks on hot paths;
   - record-once decode replay bit-identity against re-recorded decode.
4. **Metal policy:** keep macOS CI green (`policy.rs`, `exec.rs`, `op_name`,
   `static_walk_live_positions`, and explicit backend refusals for unported
   ops/architectures). Full Metal shader ports and Apple Silicon perf slices
   remain under deferred [metal-parity-through-ci](metal-parity-through-ci.md).

## Models Already 100% Ready on Vulkan Today

The following architectures require **zero missing Vulkan shaders** — every op
they emit is already implemented on Vulkan. They need GPU seam parity,
`gpu_tolerance` rows, real-file verification, and perf measurement (folded into
S10, with fast-kernel sinks in S4 lifting `mimo2`'s scalar fallback):

- `hunyuan-dense` and `hunyuan-moe`
  ([tencent-hunyuan-and-hy4-flash](tencent-hunyuan-and-hy4-flash.md) Track 1)
- `hy_v3` ([tencent-hunyuan-and-hy4-flash](tencent-hunyuan-and-hy4-flash.md)
  Track 1)
- `seed_oss` ([frontier-and-emerging-models](frontier-and-emerging-models.md)
  S1)
- `mimo2` ([frontier-and-emerging-models](frontier-and-emerging-models.md) S4;
  fast-kernel sinks in S4 lifts the scalar `attn_kv -DSINKS` fallback)
- `minimax-m2` (CPU + Vulkan landed)
- `glm-dsa` (CPU + Vulkan landed)
- Real-file, tolerance, and sweep follow-ups on `mistral4` and `mistral3` (CPU +
  Vulkan landed), `qwen35` ([`models/qwen35.md`](../models/qwen35.md),
  [`qwen38-27b-real-file-checks`](../backlog/qwen38-27b-real-file-checks.md)),
  and `gpt-oss` ([frontier-and-emerging-models](frontier-and-emerging-models.md)
  S2)

## Deduplicated Performant Shader Slices (S1–S10)

### S1 — `SwigluClamp::PostAct` in Fused Gated-Act & MoE Shaders (`step35`) — done 2026-12-29

- **Scope:** added `-DPOST_ACT_CLAMP` to `silu_mul.comp` and
  `silu_mul_fused.comp` (`silu_mul_post_clamp`, `silu_mul_q8_post_clamp`,
  `silu_mul_fused_post_clamp`, `silu_mul_fused_q8_post_clamp`), wired
  `SwigluClamp::PostAct` across `GatedAct`, `GatedActFused`, and all Vulkan
  `MoeFfn` routes (small-M, batched, paged, EP/TP/PP), updated
  `crates/infr-vulkan/src/precision_table.rs`, `precision_tokens/misc.snap`, and
  `kernel_precision` activation cases.
- **Performance & invariants:** `-DQ8` activation-quantization fusion stays
  intact so clamped activations quantize in-register without an extra dispatch
  or global-memory round trip; decode-replay eligibility preserved.
- **Refusal lift:** lifted the `step35` Vulkan refusal in
  `crates/infr-llama/src/seam/runner/refusals.rs` (Metal stays refused until it
  supports `PostAct`).
- **Verification:** `seam_op_parity` on gated-act (`-DQ8` included) and MoE
  (small-M, batched `-DQ8`, paged) routes, `silu_mul_q8_parity`,
  `precision_marks`, `kernel_precision` activation cases, `INFR_PROF_OPS=1`
  dispatch check, and synthetic `step35` Vulkan-vs-CPU parity + decode-replay
  bit-identity. Real-file `step35` checks remain under S10.

### S2 — `Op::DeltaNet { grouped_heads: true }` (`qwen3next`) — done 2026-12-29

- **Scope:** added `-DGROUPED_HEADS` (`kh = h / (nv / nk)` via
  `deltanet_head.glsl`) across all Vulkan DeltaNet value-head tiers:
  `deltanet.comp`, `deltanet_strided.comp`, `deltanet_decode.comp`,
  `deltanet_chunked.comp`, `deltanet_scan.comp`, and `deltanet_seq.comp` (both
  contiguous and `-DSTRIDED`; `deltanet_prep.comp`, `deltanet_norm.comp`,
  `deltanet_gates.comp`, and `deltanet_gates_seq.comp` iterate over `0..nk` or
  `0..nv` directly and share one build across head layouts), updated
  `precision_table.rs` and `precision_tokens/misc.snap`.
- **Performance & invariants:** preserves decode-replay eligibility
  (`recordings == 1`, zero host readbacks, bit-identical against static decode)
  and chunked/seq prefill speed across arbitrary `nv / nk` ratios with a single
  `deltanet_khid` calculation outside inner loops.
- **Refusal lift:** lifted the `qwen3next` Vulkan refusal in
  `crates/infr-llama/src/seam/runner/refusals.rs` (Metal and `expert_parallel`
  remain refused).
- **Verification:** `seam_op_parity` (`deltanet_grouped_parity` across decode,
  seq, chunked_split, chunked, serial fallback, and strided), `ssm_tests`
  (`deltanet_grouped_heads_matches_cpu_and_differs_from_tiled`),
  `INFR_PROF_OPS=1` dispatch check confirming `deltanet_seq_grouped*` and
  `deltanet_decode_grouped*`, and `synthetic_qwen3next` Vulkan-vs-CPU parity +
  decode-replay bit-identity.

### S3 — `Op::Ssmax` (`mistral-large4`) — done (Vulkan)

- **Scope:** vectorized `vec4` per-head `s[h] * ln(pos + r + 1) + b[h]` shader
  (`ssmax.comp`) with `-DUSE_PARAMS` dynamic position support (`ssmax_dyn`) for
  decode replay, covering both attention queries and indexer queries before
  ReLU.
- **Refusal lift:** lifted the `mistral-large4` Vulkan refusal in
  `crates/infr-llama/src/seam/runner/refusals.rs` (Metal remains refused until
  Metal supports `Op::Ssmax`).
- **Verification:** `seam_op_parity` (`elementwise::ssmax_parity`),
  `ssmax_replays_bit_identically_to_static` (decode replay bit-identity),
  `INFR_PROF_OPS=1` dispatch check (`ssmax` + `mla_sg_ff_bias` +
  `lightning_indexer`), and `synthetic_mistral_large4` Vulkan-vs-CPU parity
  (uniform and mixed NoPE / `kv_source_map` / shared-indexer layers, prefill and
  decode).

### S4 — Fast `Op::Mla` (`-DSINKS`, `-DNO_ROPE`) & Fast-Kernel `attn_sinks` — done 2026-12-29

Covers `hy_v4`, `hy_v4_flash`, `kimi-linear`, `kimi-k3`/`kimi-k31`, `glm5-next`,
`mimo2`, `gpt-oss`, and `deepseek4`:

- **MLA extensions:** extended `mla.comp` (both `mla_sg*` subgroup single-pass
  and `mla*` scalar two-pass builds) with `-DSINKS` (online softmax denominator
  fold via `running_sum` in `mla_sg` and pass-1/pass-2 fold in scalar) and
  `-DNO_ROPE` (`theta == 0.0` omitting `rf` and copying `q_pe` unrotated),
  lifted both `Op::Mla` Vulkan refusals in
  `crates/infr-vulkan/src/adapter/lower/attention_mla.rs`, and updated
  `precision_table/table.rs` + `precision_tokens/attn.snap`.
- **Fast-kernel `attn_sinks`:** added `-DSINKS` to `attn_combine.comp` (covering
  all static split-K and record-once `_dyn` decode replay builds including
  `attn_decode`, `attn_partial*`, `attn_partial_mrows*`, quantized KV, and
  `-DQ8` fused output quant), `attn_flash_combine.comp` (covering all coopmat
  flash prefill builds at both `n_splits == 1` and `n_splits > 1`),
  `attn_softmax.comp` (non-FA prefill), `attn_nc_fa.comp` (non-coopmat flash
  prefill), and `attn_kv.comp` (`-DUSE_PARAMS`, `-DKV_BDA`, `-DKQ8`/`-DVQ8`
  scalar fallbacks); lifted `sinks` off the scalar shortcut and decode-replay
  refusal (while keeping `Op::Rope` non-Q8 sliding-window ring caches out of
  replay in `eligibility.rs`). Also closes the fast `Op::Attention` `sinks`
  work.
- **Verification:** `seam_op_parity` for `Op::Mla` (`-DSINKS`, `-DNO_ROPE`, and
  both + `key_bias`, prefill & decode, `mla_sg` & scalar) and `Op::Attention`
  with `sinks` across decode (`attn_decode`, `attn_decode_swa`,
  `attn_partial_q8_bda`), small-M partial (`attn_partial_bda`), flash
  (`attn_flash_sg` + `attn_flash_combine_sinks`), non-FA (`attn_softmax_sinks`),
  and non-coopmat (`attn_nc_fa_hd128_sinks`) with `INFR_PROF_OPS=1` confirming
  zero scalar `attn_kv` fallback; decode-replay bit-identity verified across
  causal + SWA layers; `synthetic_gpt_oss_vulkan_matches_cpu` passed.

### S5 — Performant Hyper-Connections & Elementwise Gates (`qwen4exp`, `hy_v4`, `hy_v4_flash`, `deepseek41`) — done (Vulkan kernels & replay)

- **Scope:** coalesced `vec4` + subgroup-reduction (`wave64.glsl`) kernels for:
  - `Op::Silu` (`silu.comp`);
  - `Op::PleGate { copysign, hc_scale, valid }` (`ple_gate.comp`) — single-pass
    per-`(row, hc)` dot +
    `sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)) * value` with optional
    `hc_scale` and `valid` mask;
  - `Op::HyperConnectPreGated` (`hyper_pre_gated.comp`) and
    `Op::HyperConnectPostGated` (`hyper_post_indep.comp -DGATED`) (`qwen4exp`);
  - `Op::HyperConnectMixIndep` (`hyper_mix.comp -DINDEP`) and
    `Op::HyperConnectPostIndep` (`hyper_post_indep.comp`) (`hy_v4` /
    `hy_v4_flash`).
- **Performance & invariants:** all 6 ops wired for decode replay
  (`eligibility.rs`, static arena offsets, zero host readbacks) and 2-D
  `dispatch_wide` grids, with `precision_table/table.rs` and
  `precision_tokens/*.snap` in sync.
- **Refusal lift:** lifted the `hy_v4`, `qwen4exp`, and `deepseek41` Vulkan
  refusals in `crates/infr-llama/src/seam/runner/refusals.rs` alongside S4's
  `Op::Mla` `-DSINKS` and S6's QSA/indexer support (Metal and EP remain
  refused).
- **Verification:** `seam_op_parity` (`silu_parity`, `ple_gate_parity`,
  `hyper_connect_pre_gated_parity`, `hyper_connect_post_gated_parity`,
  `hyper_connect_indep_parity`), `elementwise_ops_split_wide_grids`,
  `hyper_connect_and_gates_replay_bit_identically_to_static`,
  `synthetic_hy_v4_vulkan_matches_cpu` (DSA `f32`/`Q8_0` and no-DSA `f32`
  prefill + decode), and `INFR_PROF_OPS=1` dispatch verification (`silu`,
  `ple_gate`, `hyper_pre_gated`, `hyper_post_gated`, `hyper_mix_indep`,
  `hyper_post_indep`, `mla_sg_bias_sinks`, `mla_sg_sinks`,
  `lightning_indexer_mask`).

### S6 — Block-Sparse `Op::TopkMask { block_ratio > 1, pos }` & `Op::LightningIndexerCand` — done 2026-12-29 (Vulkan shaders, paged MoE, `qwen4exp` & `deepseek41` refusal lifts)

Covers `qwen4exp` QSA, `deepseek41`, `hy_v4_flash`, and `glm5-next`:

- **Fused block-sparse mask:** extended `topk_mask.comp` and fused
  `block_ratio > 1` expansion (with coalesced scatter and `select_tail`
  handling) into `lightning_indexer.comp -DTOPK_MASK` (`lightning_indexer_mask`)
  plus `infr_core::fusion::plan_indexer_mask` so the hot path pays zero extra
  dispatch; lifted the `block_ratio != 1 || select_tail` refusal in
  `crates/infr-vulkan/src/adapter/lower/attention_mla.rs`.
- **Candidate block selection:** implemented single-body `-DCAND_DST` /
  `-DCAND_SRC` builds in `lightning_indexer.comp` (`wave64.glsl` subgroup-first
  reductions, paired `unpackHalf2x16` key reads, subgroup block-max pool with
  `+1e30` newest-block pin, and block-restricted consumer scoring), wired into
  `recorder/mla_indexer.rs`, `adapter/lower/attention_mla.rs`,
  `adapter/arena_scratch.rs`, `precision_tokens/sample.snap`, and
  `adapter/eligibility.rs`.
- **Paged MoE:** wired paged MoE `expert_ids` (hash routing) alongside
  `SwigluClamp::PreAct` in `crates/infr-vulkan/src/adapter/paged_moe.rs`
  ([deepseek-v4-compressed](deepseek-v4-compressed.md) S9).
- **Refusal lift & whole-model fixes:** lifted the Vulkan refusals for
  `qwen4exp`, `deepseek41`, and `glm5-next` in
  `crates/infr-llama/src/seam/runner/refusals.rs` (Metal and `expert_parallel`
  remain refused; `refuse_dsv4_compressed_on_gpu` scoped to
  `deepseek4 && !deepseek41`), widened
  `engram_{gate,kv_b,lookup_norm,hc_scale}.weight` to `F32` on load, enabled
  batched prefill for quantized `deepseek41` MoE, aligned `qsa.rs`
  `Op::QkNormRope` (`F16` `pooled_normed`) / `Op::RmsNorm + Op::Rope` (`F32`
  `sel.q`), and wired non-unit `pos_stride` in `rope.comp` and
  `qk_norm_rope.comp` for compressed/pooled block positions.
- **Verification:** `seam_op_parity` (`topk_mask_block_sparse_parity`,
  `lightning_indexer_cand_parity`,
  `paged_moe_hash_routing_and_preact_clamp_parity` across small-M and batched
  `-DQ8` routes), `strided_rope_and_qk_norm_rope_positions_match_cpu`,
  `synthetic_glm5_next_vulkan_matches_cpu` (`select_tail=true` at `kd=128`
  `f32`/`Q8_0` and `select_tail=false` at `kd=16` `f32`),
  `synthetic_qwen4exp_vulkan_matches_cpu` (main, PLE, QSA across block edges),
  and `synthetic_deepseek41_vulkan_matches_cpu` (mHC, shared KV/indexer,
  `LightningIndexerCand`, Engram PLE) + `INFR_PROF_OPS=1` dispatch checks
  confirming `ple_gate`, `silu`, `hyper_pre_gated`, `hyper_post_gated`,
  `hyper_pre`, `hyper_post`, `hyper_mix_gates`, `lightning_indexer_mask`,
  `lightning_indexer_cand_dst`, `lightning_indexer_cand_src`, `topk_mask`,
  `compress_pool`, `silu_mul`, `silu_mul_q8`, and `silu_mul_fused_q8`.

### S7 — `Op::Conv1dSilu { bias }`, `Op::ReluSquared`, Latent/Ungated ReLU² MoE, & `Op::Mamba2` — done 2026-12-29

Covers `nemotron_h`, `nemotron_h_moe`, and LatentMoE for `hy_v4_flash` /
`kimi-k3` / `glm5-next`:

- **Biased conv1d:** added `-DBIAS` to `conv1d_silu.comp` (`conv1d_silu_bias`)
  and `conv1d_silu_par.comp` (`conv1d_silu_par_bias`), plus strided-gate
  `silu_mul` / `silu_mul_q8` lowering for Mamba-2 `z`-gates.
- **ReLU² & LatentMoE:** added coalesced `vec4` `relu_squared.comp` and
  `-DQ8`-fused `relu_squared_q8`, and extended `Op::MoeFfn` Vulkan routes
  (small-M, batched with `relu_squared_q8` fusion, and paged) for
  `act: Activation::ReluSquared`, `ungated: true`, and `router_ne != ne`
  (LatentMoE).
- **Performant `Op::Mamba2`:** implemented single-body `mamba2.comp` with a
  wave-portable `mamba2` build (register-resident state for `d_state <= 256`,
  streaming for larger `d_state`, subgroup-first reduction) and a pinned-32
  0-LDS `mamba2_d128` (`-DFAST128`, `NCOL = 2`, `RPL = 4`) fast build; wired
  decode-replay eligibility (`eligibility.rs`), `precision_table/table.rs`, and
  `precision_tokens/*.snap`.
- **Refusal lift:** lifted `nemotron_h` and `nemotron_h_moe` Vulkan refusals in
  `crates/infr-llama/src/seam/runner/refusals.rs` (Metal and `expert_parallel`
  remain refused;
  [frontier-and-emerging-models](frontier-and-emerging-models.md) S7).
- **Verification:** `seam_op_parity` (`relu_squared_parity`,
  `conv1d_silu_bias_parity`, `mamba2_parity` including `6+3+1` chunked state
  continuity, `moe_ungated_latent_relu2_parity` across small-M, batched
  `relu_squared_q8`, and paged), decode-replay bit-identity
  (`mamba2_conv_bias_relu2_and_latent_moe_replay_bit_identically_to_static`),
  `INFR_PROF_OPS=1` dispatch check, and `synthetic_nemotron_h` Vulkan-vs-CPU
  parity (dense F32/Q8_0, latent MoE F32/Q8_0, unlatent MoE Q8_0, prefill +
  decode). Real-file checks remain under S10.

### S8 — Performant `Op::Kda` (`kimi-linear`, `kimi-k3` / `kimi-k31`, `glm5-next`) — done (Vulkan kernels, replay & refusal lifts)

- **Scope:** implemented fast Vulkan KDA tiers mirroring DeltaNet:
  - `kda_decode.comp` (`kda_decode`, `kda_decode_strided`): 0-LDS, 0-barrier
    single-warp (`Shape::Pinned(32)`, `kd == 128`, `NCOL = 2`) register-resident
    decode;
  - `kda_gates_seq.comp` + `kda_seq.comp` (`kda_seq`, `kda_seq_strided`) paired
    with `deltanet_norm[_strided]` (`qscale = 1.0`): 0-LDS, 0-barrier
    register-resident token-serial prefill;
  - `kda_chunked.comp` (`kda_chunked`, `kda_chunked_strided`): chunk size
    `C = 16` sub-32 KB LDS (28,800 B at `DN_MAX_KD = 128`) chunkwise delta rule
    for arbitrary `kd <= 128`;
  - `kda.comp` (`kda`, `kda_strided`): general serial fallback;
  - shared `kda_gate.glsl` helper supporting per-key-dim decay with optional
    `gate_lower_bound`, plus `1/sqrt(head_k)` post-scale;
  - decode-replay eligibility (`eligibility.rs`), `arena_scratch.rs` op-local
    booking for `KdaRoute::Seq`, `precision_table/table.rs`, and
    `precision_tokens/*.snap` kept in sync.
- **Refusal lift:** lifted the `kimi-linear` Vulkan refusal in
  `crates/infr-llama/src/seam/runner/refusals.rs` alongside S4's unroped
  `Op::Mla { theta == 0.0 }` support (Metal and EP remain refused).
- **Verification:** `seam_op_parity` (`recurrent::kda_parity` across decode,
  serial, seq, and chunked tiers, contiguous and strided, with and without
  `gate_lower_bound`, plus multi-step prefill-to-decode state continuity),
  `kda_replays_bit_identically_to_static` (decode-replay bit-identity),
  `kda_route_follows_prefill_mode`, `synthetic_kimi_linear_vulkan_matches_cpu`
  (`kd=128` `f32` and fused-QKV `Q8_0` plus `kd=16` `f32` prefill and decode),
  and `INFR_PROF_OPS=1` dispatch check confirming `kda_decode*`,
  `deltanet_norm*` + `kda_gates_seq` + `kda_seq*`, `kda_chunked*`, `kda*`, and
  `mla_sg_norope`.

### S9 — Emerging Architecture Primitives (`hy_v4_flash`, `minimax-m3`, `kimi-k3` / `kimi-k31`) — done 2026-12-29

Executed as each architecture's CPU slice finishes:

- **S9b — `IndexPool` & `IndexPoolSelect` (`hy_v4_flash`) — done 2026-12-29:**
  implemented `index_pool.comp` (coalesced `vec2` / `unpackHalf2x16` packed
  `[value | gate]` f16 gather + APE + per-channel softmax, 0 LDS,
  `dispatch_wide`) and `index_pool_select.comp` (plain + `-DTAIL_IDXS`,
  subgroup-first top-`n_top_pool` pool selection via `wave64.glsl`, early exit
  on `-inf` pools, parallel pool-to-cell and optional tail-cell causal mask
  expansion, op-local `index_pool_scores` arena scratch), wired
  `recorder/index_pool.rs`, `adapter/lower/index_pool.rs`, `tuning/classes.rs`,
  `precision_table/table.rs`, and `precision_tokens/sample.snap`, kept the
  trailing unused `pool_pos` slot in `HyV4FlashKpool` on the `kpool` stride for
  Vulkan uniform-step `Op::Rope`, and lifted the `hy_v4_flash` Vulkan refusal in
  `crates/infr-llama/src/seam/runner/refusals.rs` (Metal and `expert_parallel`
  remain refused). Verified with `seam_op_parity` (`index_pool::*`),
  `synthetic_hy_v4_flash_vulkan_matches_cpu` (short, tail+dead-token, non-tail,
  IMROPE, and `Q8_0` prefill + 4-step decode), and `INFR_PROF_OPS=1` confirming
  `index_pool`, `index_pool_select_tail`, `index_pool_select`, `ple_gate`,
  `hyper_mix_indep`, `hyper_post_indep`, `mla_sg_bias_sinks`, and
  `mla_sg_sinks`.
- **S9a — MiniMax Sparse Attention (`MSA`, `minimax-m3`) — done 2026-12-29:**
  implemented `msa_indexer.comp` (`msa_indexer` / `msa_indexer_q16`, subgroup
  block max-pool + local-block forcing + top-k block selection via
  `wave64.glsl`, coalesced `uvec4`/`uint` f16 key reads, sub-32 KB LDS) and
  `msa_attention.comp` (per-KV-head sparse GQA over selected blocks with tiled
  online softmax, subgroup reductions, register-resident `vec2` accumulators,
  and packed f16 loads), wired dense `Op::GatedAct`/`Op::GatedActFused`
  `Activation::SwigluOai` onto `swiglu_oai_mul*` (with `-DQ8` fusion), switched
  `MsaTier` `ik`/`iq` to `F16` so `QkNormRope -> WriteKv` fuses into
  `qk_norm_rope_bda`, updated `precision_table/table.rs` and
  `precision_tokens/{attn,sample}.snap`, and lifted the `minimax-m3` Vulkan
  refusal in `crates/infr-llama/src/seam/runner/refusals.rs` (Metal and
  `expert_parallel` remain refused). Verified with `seam_op_parity`
  (`msa_indexer_and_attention_parity`), `synthetic_minimax_m3` Vulkan-vs-CPU
  prefill (`<= 4.38e-4`) + 4-token session decode parity, and `INFR_PROF_OPS=1`
  confirming `msa_indexer_q16`, `msa_attention`, `qk_norm_rope_bda`, and
  `swiglu_oai_mul*`.
- **S9c — `situ` activation & cross-layer `attn_res` (`kimi-k3` / `kimi-k31`) —
  done 2026-12-29:** added `-DSITU` to `silu_mul.comp` and `silu_mul_fused.comp`
  (`situ_mul`, `situ_mul_q8`, `situ_mul_fused`, `situ_mul_fused_q8`), preserving
  `-DQ8` activation-quantization fusion, LatentMoE (`router_ne != ne`), paged
  MoE, and decode-replay eligibility; implemented `attn_res.comp` (single-pass
  coalesced `vec4` + `wave64.glsl` subgroup reductions for checkpoint RMSNorm
  scoring, parallel softmax across `0..=n_ckpt`, and weighted residual mix,
  4,352 B LDS, `dispatch_wide`, decode-replay eligible); updated
  `precision_table/table.rs`, `precision_tokens/misc.snap`, and
  `kernel_precision` activation cases; lifted `kimi-k3` and `kimi-k31` Vulkan
  refusals in `crates/infr-llama/src/seam/runner/refusals.rs` (Metal and
  `expert_parallel` remain refused). Verified via `seam_op_parity`
  (`situ_gated_act_parity`, `attn_res_parity`, `moe_situ_latent_parity`),
  `attn_res_and_situ_replay_bit_identically_to_static`, `precision_marks`,
  `INFR_PROF_OPS=1` dispatch check (`attn_res`, `situ_mul`, `situ_mul_fused`),
  and `synthetic_kimi_k3` Vulkan-vs-CPU parity for both `kimi-k3` and `kimi-k31`
  (F32 and Q8_0, prefill + decode).
- **Refusal lift:** all S1–S9 Vulkan refusals (`step35`, `qwen3next`,
  `mistral-large4`, `hy_v4`, `hy_v4_flash`, `qwen4exp`, `deepseek41`,
  `nemotron_h`, `nemotron_h_moe`, `kimi-linear`, `glm5-next`, `minimax-m3`,
  `kimi-k3`, `kimi-k31`) are lifted (S1–S9 100% done; Metal and
  `expert_parallel` remain refused where unsupported).

### S10 — Full GPU Verification Sweep, RX 7900 XTX Perf Page & Post-Perf Optimization Plans — in progress 2026-12-29

1. **Full GPU verification sweep:** run Vulkan seam parity, `gpu_tolerance`,
   decode-replay bit-identity, and `INFR_PROF_OPS=1` dispatch checks across
   every supported architecture (both existing families and all newly enabled
   ones from S1–S9).
2. **RX 7900 XTX benchmarking & perf page update:** benchmark all runnable
   models on the RX 7900 XTX under `gatr perf` (using `infr compare --standard`
   / `--sweep` per [benchmark-standard](benchmark-standard.md) and
   [`docs/perf/README.md`](../perf/README.md)) and record the results on
   [`docs/perf/devices/rx7900xtx-radv.md`](../perf/devices/rx7900xtx-radv.md)
   using standardized `infr/llama` speed ratios.
   - **Recorded (2026-12-29, Run 19 at `7c53196e`, Mesa RADV 26.3.3, `llama.cpp`
     `7b923e60af` build 13368, `--standard --ctx 16384`, `-r 3`):**
     - `Ministral-3-3B-Instruct-2512` (`Q4_K_M`): 14 winning (`pp512@d0`
       `1.295×`, `tg128@d0` `1.013×`, `pp8k@d0` `1.233×`, `pp16k@d0` `1.185×`,
       `pp512@d16k` `1.223×`, `pp4k@d16k` `1.133×`, `pp16@d16k` `1.267×`,
       `tg256@d16k` `1.006×`, `pg2048,256@d16k` `1.042×`) and 4 lagging
       (`pp4@d4k` `0.774×`, `pp2@d16k` `0.659×`, `pp4@d16k` `0.833×`, `pp8@d16k`
       `0.959×`).
     - `gpt-oss-20b` (`MXFP4`): 18 lagging (`0.123×`–`0.865×`; `pp512@d0`
       `0.458×`, `tg128@d0` `0.687×`, `pp4k@d16k` `0.123×`, `pg2048,256@d16k`
       `0.247×`).
   - Remaining architectures' real-file sweeps and verification checks stay
     open.
3. **Post-perf gap-closing optimization plans:** audit every lagging model and
   shape (`infr/llama < 1.0`), profile bottlenecks with `INFR_PROF_OPS=1`, and
   create targeted follow-up optimization plans for the slow kernels/ops.
   - `gpt-oss-20b` `INFR_PROF_OPS=1` follow-ups: the `pp4k@d16k`
     `attn_partial_mrows` cliff on `head_dim = 64` + `sinks` is resolved by
     admitting `hd <= 128` (multiple of 16) to FlashAttention + adding
     `attn_flash_sg_hd64` (`449 -> 2,295 t/s`, 5.1×); batched/decode `MXFP4` MoE
     speed remains open in
     [`mxfp4-moe-vulkan-speed`](../backlog/mxfp4-moe-vulkan-speed.md)
     (`pp512@d0`: `expert_gateup` 52.7% + `expert_down` 27.3% = 80.0%, 2.2ms/ea;
     `tg128@d0`: `native_idm_mxfp4` 50.4%, 37.9us/ea, no multi-SG `MXFP4`
     id-GEMV yet).
