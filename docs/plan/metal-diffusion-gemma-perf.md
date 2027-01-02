# Metal DiffusionGemma performance optimization

Date: 2026-12-31 Tracking issue:
[#224](https://github.com/kryptic-sh/infr/issues/224) (follow-up to
[#215](https://github.com/kryptic-sh/infr/issues/215))

## Context & baseline

In [#215](https://github.com/kryptic-sh/infr/issues/215), Metal `head_dim = 512`
bidirectional and causal split-KV attention landed (`4026cdede`), unblocking
`unsloth/diffusiongemma-26B-A4B-it-GGUF` on Apple Silicon. Real M3 Max (96 GiB)
results on `bfc2e5a`:

- `pp512`: `216.9 t/s`
- `gen128` (`-p 0 -n 128`): `1.7 t/s` end-to-end (`48.0` steps, `165.4 t/s`
  in-step parallel; 1476 MB SC soft-embedding weight built in ~0.89s per rep)
- Interactive chat (`infr run --dev metal`): prefill 20 tok @ `42 tok/s`, decode
  407 tok @ `7.8 tok/s`

Code inspection shows four concrete gaps between Vulkan's DiffusionGemma path
and Metal's current path:

1. **No GPU-resident ping-pong self-conditioning (`ScMode::Uploaded`):**
   `sc_mode` in `crates/infr-llama/src/seam/runner/denoise.rs` routes `"metal"`
   to `ScMode::Uploaded` instead of `ScMode::Ping`, so every denoising step
   downloads `[canvas, vocab]` (`[128, 262144]` f32 = ~134 MB) to host,
   multiplies all elements by `temp_inv` on CPU, and re-uploads 134 MB back to
   GPU (~13 GB of host traffic across 48 steps) — even though Metal's
   `softmax_wide_f32` (`crates/infr-metal/src/exec/norm_rope.rs`) already
   supports `scale_buf`.
2. **CPU host `Op::EbSample`:** `crates/infr-metal/src/exec/sample.rs`
   (`eb_sample`) runs `infr_core::sampling::eb_sample_row` on the host, and
   Metal callers leave `req.u = None`, forcing a full `[canvas, vocab]` logits
   download and CPU reduction on every step instead of reducing on GPU into
   `[canvas]` outputs.
3. **1.48 GB F16 `sc_embT` weight handling and per-rep bench rebuild:**
   `sc_embT` (`[n_embd, vocab]` `DType::F16`, 1476 MB) should hit Metal's native
   F16 linear kernel (`cmm`/`hmm`/`linear_f16`) rather than dequant-caching to
   2.95 GB F32, and `crates/infr-cli/src/cmd/bench/diffusion.rs` currently
   recreates the session (rebuilding `sc_embt`) on every repetition.
4. **Canvas `head_dim = 512` attention is 1 query row per threadgroup:**
   `attention_canvas_hd512_{f32,f16kv}`
   (`crates/infr-metal/shaders/attention.metal`, `NSG = 8`) reads the full K/V
   context independently for every canvas query row. For a DiffusionGemma canvas
   (`M = 16..128` simultaneous query rows), tiling Q across 8–16 rows per
   threadgroup amortizes K/V bandwidth by ~8–16×.

## Slices

Each slice ships independently through coder + reviewer with parity tests.

### S0 — Real-hardware diagnostics on M3 Max ([#224](https://github.com/kryptic-sh/infr/issues/224)) _(completed)_

M3 Max (96 GiB, `bfc2e5a`) `INFR_PROF_STAGES=1` +
`INFR_PROF_OPS=1 INFR_PROF_METAL_DEVICE_TIME=counters` on
`unsloth/diffusiongemma-26B-A4B-it-GGUF` (`-p 0 -n 128 -r 1`, 48 steps, 67.7s
total GPU device time):

| Op                                          | Total GPU | Share    | Dispatches | Avg        | Note                                                                                                     |
| ------------------------------------------- | --------- | -------- | ---------- | ---------- | -------------------------------------------------------------------------------------------------------- |
| `MoeFfn`                                    | `46.2s`   | `68.24%` | `1530`     | `30.2 ms`  | Disqualified from grouped `cmm_id` by `fused_gate_up` + `down_scale` (falling back to single-row GEMVs!) |
| `row_scale_f16` (dense `cmm` linears)       | `8.36s`   | `12.35%` | `1`        | `8.36 s`   | Dense `cmm` linear attribution across 51 forwards (~164 ms/forward)                                      |
| `Attention`                                 | `5.93s`   | `8.76%`  | `1530`     | `3.9 ms`   | `attention_canvas_hd512_f16kv` (1 query row per threadgroup)                                             |
| `linear_f16_cmm` (`sc_embT`)                | `5.57s`   | `8.23%`  | `47`       | `118.5 ms` | Native F16 `cmm` on `[128, 262144] × [262144, 2816]`                                                     |
| `RmsNorm` + `QkNormRope` + `Softmax` + rest | `1.64s`   | `2.42%`  | `24070`    | —          | Minor (`Softmax` CPU encode was 1.19s before S1+S2)                                                      |

Counters mode then charged a whole op to the label set when its encoder opened,
so the `row_scale_f16` row above is mostly the `cmm` GEMMs after it, and its
dispatch count is a host-encode count. Counters mode now gives each dispatch its
own sample, named for its kernel; re-measure before comparing against this
table.

### S1 — Metal GPU `Op::EbSample` kernel (`dg_eb_sample`) — **implemented**

- **Code:**
  - Add a 256-thread-per-row MSL compute kernel `dg_eb_sample` (mirroring
    `crates/infr-vulkan/shaders/dg_eb_sample.comp`):
    1. Pass 1: strided argmax over `z = logits[row, i] * temp_inv` with
       lowest-index tie-breaking.
    2. Pass 2: simdgroup-reduced `Z = sum(exp(z - m))` and
       `S = sum(exp(z - m) * (z - m))`, writing `entropy[row] = log(Z) - S / Z`.
    3. Pass 3: 256 contiguous vocab chunks in thread order for deterministic
       forward CDF inversion against `u[row] * Z`, writing `sampled_id[row]`.
  - Wire `crates/infr-metal/src/exec/sample.rs` (`eb_sample`) to dispatch
    `dg_eb_sample` on GPU (keeping host fallback only when the 256-thread
    threadgroup cap does not fit).
  - The three-pass kernel landed here was replaced in S5 by the one-read kernel
    and the row `max`/`Z` statistics ported from Vulkan's S2.
- **Verified by:** `eb_sample_matches_cpu` in
  `crates/infr-metal/tests/parity/resident_decode.rs`, `eb_sample_parity` in
  `crates/infr-llama/tests/seam_op_parity/eb_sample.rs`, and Linux
  `aarch64-apple-darwin` cross-clippy + Metal static MSL lints.

### S2 — GPU-resident ping-pong self-conditioning on Metal (`ScMode::Ping`) — **implemented**

- **Code:**
  - Switch `"metal"` in `sc_mode`
    (`crates/infr-llama/src/seam/runner/denoise.rs`) from `ScMode::Uploaded` to
    `ScMode::Ping` so `[canvas, vocab]` logits stay GPU-resident in `sc_ping`
    across steps and `Op::Softmax` reads `temp_inv` from `scale_buf`.
  - Enable GPU `Op::EbSample` (`req.u = Some(...)`) for Metal sessions in
    `crates/infr-llama/src/seam/model/diffusion_gemma.rs` /
    `crates/infr-llama/src/diffusion.rs` so only `[canvas]` argmax/entropy/id
    scalars are read back each step. The sampler op now runs folded into the
    denoise graph (the separate reducer graph was removed by the Vulkan-first
    beyond-Vulkan plan).
- **Verified by:** unit/synthetic parity tests confirming `ScMode::Ping` + GPU
  `Op::EbSample` match CPU reference logits/tokens on Metal, and real-hardware
  `INFR_PROF_STAGES=1` showing `sc` and `dl` drop to ~0 ms.

### S3 — Native F16 `sc_embT` linear check & persistent bench session reuse _(implemented)_

- **Code:**
  - Audit `crates/infr-metal/src/exec/linear.rs` for
    `[M, 262144] × [262144, n_embd]` `DType::F16` weights (`sc_embT`) to verify
    it takes native F16 `cmm`/`hmm`/ `linear_f16` (no 2.95 GB F32 dequant cache
    copy) and add a kernel-name assertion test.
  - Reuse a single `DiffusionGemmaSession` (resetting KV between reps) in
    `crates/infr-cli/src/cmd/bench/diffusion.rs` so `sc_embt` (1.48 GB) is built
    once per `infr bench` invocation rather than once per rep.
- **Verified by:** `infr-metal` `linear` kernel-name unit test and `infr-cli`
  bench tests.

### S4a — Metal grouped `cmm_id` MoE for `fused_gate_up`, `down_scale`, and additional quant formats _(implemented)_

- **Code (targets 68.24% of M3 Max GPU time — 46.2s / 30.2 ms per layer):**
  - Lift the `!fused_gate_up` and `down_scale.is_none()` exclusions from
    `grouped_eligible` in `crates/infr-metal/src/exec/moe.rs`:
    - For `fused_gate_up`: pass `expert_stride = 2 * nffx * row_bytes` (or
      explicit byte-offset + stride in `MOE_CMM_KERNEL` params) so gate reads
      half `[0..nffx)` and up reads half `[nffx..2*nffx)` of each expert slab.
    - For `down_scale`: multiply per-expert routing weights by
      `down_scale[expert]` (either in `moe_route` / a lightweight scale pass on
      `tbl` or inside `MOE_CMM_KERNEL` weighted down-projection).
  - Expand `MOE_CMM_KERNEL` (`crates/infr-metal/shaders/moe.metal`) and
    `cmm_id_kernels` (`crates/infr-metal/src/exec/moe_grouped.rs`) beyond
    `Q4_K`/`Q6_K` to cover `Q8_0`, `Q5_0`, `Q5_K`, and `Q4_0` (matching the
    quant formats present in Unsloth DiffusionGemma / Gemma 4 26B-A4B GGUFs).
- **Verified by:** Metal unit tests in `crates/infr-metal/tests/policy.rs` +
  `crates/infr-metal/tests/parity/moe.rs` (fused gate+up + `down_scale` grouped
  `cmm_id` parity vs CPU), Linux `aarch64-apple-darwin` cross-clippy + MSL
  lints, and M3 Max before/after `infr bench` numbers on `#224`.

### S4b — Zero-copy F32 graph-input binding & tiled `head_dim = 512` Metal canvas attention _(implemented)_

- **Code (targets 1.83s CPU encode host-copy + 5.89s / 20.4% M3 Max `Attention`
  GPU time):**
  - Direct-bind `DType::F32` `TensorKind::Input` `MTLBuffer`s in
    `crates/infr-metal/src/exec.rs` (`direct_bind_f32_input`), eliminating the
    5× 134 MB host copy for `[128, 262144]` `sc_ping` in `Softmax`/`EbSample`.
  - Add `attention_canvas_hd512_q4_f16kv` (4 query rows per threadgroup, 8
    simdgroups / 256 threads, 2 KV splits per query row, 16 KiB `half` K/V +
    merge threadgroup staging) amortizing K/V loads 4× across canvas query rows
    for all 4 bidirectional mask types + optional `sinks`.
- **Verified by:** `crates/infr-metal/tests/parity/attention.rs` parity tests
  (`rows = 1, 4, 10, 17` across all 4 masks + sinks), `device_facts`,
  `kernel_names`, `msl_shader_lint`, `aarch64-apple-darwin` cross-clippy, and
  before/after M3 Max `infr bench` numbers on `#224`.

### S4c — `attention_canvas_hd512_q4_f16kv` `kv_len >= 512` gate & zero-realloc `dev_dst` _(implemented)_

- **Code (targets `cd2b7f2` M3 Max profile on `#224` — `Softmax` 542 ms +
  `linear_q6k_cmm` 531 ms CPU encode + short-context `q4` regression):**
  - Gate `attention_canvas_hd512_q4_f16kv` in
    `crates/infr-metal/src/exec/attention.rs` (`policy::prefer_canvas_hd512_q4`)
    to `kv_len >= 512` so short contexts where K/V is already L2-resident stay
    on the 8-way split `attention_canvas_hd512_f16kv`.
  - Pre-bind non-aliasing `DType::F32` `TensorKind::Output` `MTLBuffer`s into
    `Resident::dev` in `crates/infr-metal/src/exec.rs`
    (`direct_bind_f32_output`), so LM-head writes go directly into
    `sc_ping[write]` with no 134 MiB destination allocation and no `write_back`
    copy.
  - Pool non-recording `dev_dst` buffers in a generation-aged
    `MetalBackend::dev_pool` (`crates/infr-metal/src/exec/resident.rs`,
    `policy::pick_pooled_buf_index`, `policy::POOL_IDLE_FORWARDS_MAX`),
    re-tagging each forward's checkouts after `flush` and evicting entries idle
    for more than `POOL_IDLE_FORWARDS_MAX` forwards (preserving reuse across
    interleaved graphs (e.g. a `denoise` graph with a standalone sampler graph)
    while bounding growth on monotonically growing intermediates), and skipping
    release-build CPU zero-fills on `dev_dst` allocations (debug builds poison
    with `0xFF`).
- **Verified by:** Linux host + `aarch64-apple-darwin` cross-clippy
  (`-D warnings`), `cargo doc -D warnings`, and local unit/policy tests
  (`crates/infr-metal/src/policy/policy_tests.rs`, `kernel_names`, `pcache`,
  `device_facts`); GPU-gated tests (`#[ignore = "requires a Metal GPU"]` in
  `crates/infr-metal/src/exec/exec_tests.rs` — direct-bound F32 output,
  repeated-forward reuse, interleaved direct-bound graph reuse, and growing-size
  eviction — and `crates/infr-metal/tests/parity/attention.rs` — `kv_len < 512`
  vs `>= 512` routing assertions) run in `ci.yml`'s macOS job with
  `--include-ignored` on push; the real-model M3 Max runs posted on `#224`
  exercised the same kernels.

### S4d — Float-staged split-K cooperative F16 GEMM (`linear_f16_cmm_ks`) for deep-K `sc_embT` _(implemented)_

- **Code (targets `sc_embT` `[128, 262144] × [262144, 2816]` — 5.57s / 8.23% in
  the S0 baseline table above; 5.05s, now 17.2% of M3 Max GPU time in the
  post-S4b `cd2b7f2` `INFR_PROF_OPS` run on `#224`):**
  - Vectorize `DEC16_F16` (`crates/infr-metal/shaders/linear_decode.metal`) to
    4× 64-bit `half4` loads with 64-bit `ulong` block indexing.
  - Generalize `CMMKS_KERNEL` in `crates/infr-metal/shaders/moe.metal` into
    `CMMKS_KERNEL_TYPED` (keeping all quantized `CMMKS_KERNEL` instantiations
    identical) and add float-staged
    `CMMKS_F16_KERNEL(linear_f16_cmm_ks, DEC16_F16)` plus
    `cmm_ks_reduce_unscaled` so `x` stays in `float` (`simdgroup_float8x8`,
    preserving small softmax probabilities without a `row_scale_f16` pass).
  - Add pure `f16_cmm_ksplit(m, in_f, out_f)` in
    `crates/infr-metal/src/exec/float_shapes.rs` (triggers for `in_f >= 32768`,
    `in_f % 32 == 0`, `out_f % 64 == 0`, capping partial scratch at 32 MiB;
    selects `ksplit = 8, kchunk = 32768` for `sc_embT`, skipping LM head) and
    wire `linear_float` in `crates/infr-metal/src/exec/linear.rs` to dispatch
    `linear_f16_cmm_ks` + `cmm_ks_reduce_unscaled` with clean fallback to
    `linear_f16_cmm`.
- **Verified by:**
  `f16_cmm_ksplit_triggers_only_on_deep_k_shapes_within_scratch_budget` in
  `crates/infr-metal/tests/policy.rs`,
  `linear_f16_cmm_ks_deep_k_matches_reference` in
  `crates/infr-metal/tests/parity/linear.rs` (`in_f = 32768` at `m = 16, 37` and
  `in_f = 32800` at `m = 16` with non-half-exact softmax-like activations),
  `device_facts`, `kernel_names`, `msl_shader_lint`, `aarch64-apple-darwin`
  cross-clippy, and `cargo doc -p infr-metal`.

### S4e — Bidirectional cooperative flash attention for `head_dim = 256` canvas layers _(implemented)_

- **Code (targets canvas `Attention` on the 25 `head_dim = 256` sliding-window
  layers of DiffusionGemma 26B-A4B, which ran the 8-way split
  `attention_canvas_f16kv` because the cooperative flash kernel was causal
  only):**
  - Move the body of `attnflash2_f16kv_t` in
    `crates/infr-metal/shaders/attention.metal` into
    `attnflash2_body<hd, NSG, C, BIDIR>`, with per-row `[lo, hi)` ranges from
    `flash2_kv_range` (the causal range unchanged for `BIDIR = false`), and add
    `attnflash2_canvas_f16kv_hd256`: the same body over `AttnBidirParams`, with
    `bidir_kv_range` for all 4 bidirectional mask types, the ALiBi score bias,
    and optional per-head `sinks` folded into the final softmax denominator,
    matching `ATTNSPLIT_CANVAS_KERNEL`.
  - Route wide f16 `head_dim = 256` bidirectional launches to it in
    `attention_bidir` (`crates/infr-metal/src/exec/attention.rs`) through
    `policy::prefer_canvas_flash2` (`rows * n_head >= 128`, `kv_len >= 64`, and
    K/V buffers holding the 8-row boundary past `kv_len - 1` that its K
    fragments read), gated on the 128-thread pipeline cap; everything else keeps
    the split kernels.
  - Hoist each lane's `q` slice into registers in `ATTNSPLIT_CANVAS_KERNEL`
    (bit-identical arithmetic). Vectorizing its `q`/`k`/`v` loads to `half4` /
    `float4` was left out: it changes the lane-to-column mapping and the merge
    layout of all 6 instantiations and needs a `head_dim % 4` fallback.
- **Verified by:** locally, `cargo fmt --check`, `cargo clippy -p infr-metal` on
  the host and `--target aarch64-apple-darwin` (`-D warnings`),
  `cargo doc -p infr-metal` (`-D warnings`), and `cargo test -p infr-metal`
  (`canvas_flash2_takes_wide_f16_hd256_launches_whose_buffers_hold_its_reads` in
  `crates/infr-metal/src/policy/policy_tests.rs`, `device_facts`,
  `kernel_names`, `msl_shader_lint`). The shader compile, the GPU-gated tests in
  `crates/infr-metal/tests/parity/attention.rs` —
  `attention_canvas_flash2_hd256_matches_reference` (all 4 masks, with and
  without sinks, `rows = 1` to `128`, `kv_len` off the 8- and 64-row blocks,
  windows starting mid-block, interior blocks, an empty canvas with sinks, and
  the split fallback for a cache without the rows past `kv_len`; f16-exact Q at
  a `1e-4` tolerance) and the bidirectional case of
  `attention_prefill_flash_masked_nonfinite_v` — and the existing causal flash
  parity tests run in `ci.yml`'s macOS job (`--include-ignored`); the real-model
  M3 Max runs posted on `#224` exercised the same kernels.

### S5 — One-read `dg_eb_sample` and row `max`/`Z` statistics (Vulkan S2 port) _(implemented)_

- **Code:**
  - Rewrite `dg_eb_sample` in
    `crates/infr-metal/shaders/elementwise_norms.metal` as the one-read kernel
    `crates/infr-vulkan/shaders/dg_eb_sample.comp` is: one coalesced pass over
    the row's 256 contiguous chunks, each of the 8 simdgroups owning
    `EB_SG = 32` chunks with its 32 lanes striding a chunk by the simdgroup
    width and `simd_max`/`simd_min`/`simd_sum` reducing the chunk's online
    `(max, sum_e, sum_ez)` and lowest-index argmax, then the combine
    (`Z = sum exp(m_c - m)*z_c`, `S = sum exp(m_c - m)*(s_c + (m_c - m)*z_c)`,
    `entropy = ln(Z) - S/Z`) and a rescan of only the chunk the CDF draw lands
    in. The kernel writes the optional `dst_max`/`dst_z` statistics
    (`m = max_v logits[v] * temp_inv`, `Z = sum_v exp(z - m)` — the
    `infr_core::sampling::eb_sample_row_stats` definition) on every launch.
  - `crates/infr-metal/src/exec/sample.rs` binds `max_z`/`z_sum` (buffers 5/6,
    ahead of the param block at 7) to the declared outputs or unused pooled
    scratch (tags 28/29) on the GPU path, gates that path on a 256-thread
    threadgroup of 32-lane simdgroups (`eb_sample_tier`, reading
    `Pso::thread_execution_width`), and runs `eb_sample_host_rows` (the
    `eb_sample_row` / `eb_sample_row_stats` row loop) on the host fallback; the
    refusal of the optional stats outputs is gone. The fallback is reached only
    when the pipeline is missing, its threadgroup cap is under 256, or its
    simdgroup width is not 32.
  - `MetalBackend::eb_sample_stats()` returns `true`
    (`crates/infr-metal/src/lib.rs`). Metal does not fuse the self-conditioning
    softmax (`Backend::sc_softmax_linear` stays `false`), so the denoise plan
    (`crates/infr-llama/src/seam/runner/denoise.rs`) declares and writes the
    statistics while keeping the split `Op::Softmax` + `Op::Linear` and never an
    `Op::SoftmaxLinear`; the written `max`/`Z` wait in `EbBufs` for Metal's
    fused-softmax port.
- **Verified by:** locally on Linux on 2027-01-01: `cargo fmt --all -- --check`;
  host and `aarch64-apple-darwin` workspace clippy (`-D warnings`);
  `cargo doc -D warnings` for `infr-vulkan`/`infr-llama`/`infr-cpu` and the
  workspace with broken/private intra-doc link lints plus `infr-metal`'s docs on
  the `aarch64-apple-darwin` target (where its crate compiles);
  `cargo nextest run -p infr-metal --locked` (105 passed: `msl_shader_lint`,
  `kernel_names`, `policy`, and `device_facts`'s two source-scan tests);
  `cargo nextest run -p infr-vulkan --locked` (1018 passed);
  `cargo nextest run --workspace --locked -E 'rdeps(infr-vulkan)'` (3227 passed
  with the external-`llama-embedding` test excluded: that test fails on this
  host's installed `llama-embedding` binary, which exits 0 with empty stdout for
  one synthetic model, and is unrelated to this change);
  `cargo nextest run -p infr-llama --locked --lib` for
  `a_backend_without_sampler_stats_gets_no_stats_outputs` and
  `a_stats_backend_without_the_fused_softmax_keeps_the_split_plan` (2 passed);
  `cargo nextest run -p infr-core --locked --test measurements_on_request` and
  `--test no_local_file_citations` (2 and 6 passed);
  `cargo build --release --workspace --locked`;
  `cargo test --release -p infr-llama --test cpu_backend --locked -- --test-threads=1 --color never`
  (36 passed, 90 ignored);
  `cargo test -p infr-llama --lib --locked tolerance::known_defects::tests` (24
  passed, the backlog list matches its files); and on `INFR_DEV=Vulkan0` the
  Vulkan `dg_eb_sample` tests (3 passed), `eb_sample_parity` (1 passed) and the
  synthetic DiffusionGemma tolerance tests
  (`gpu_seam_tolerance_synthetic_diffusion_gemma`,
  `gpu_seam_tolerance_synthetic_diffusion_gemma_exp_sparse_sc`,
  `synthetic_diffusion_gemma_emulated_gate_and_refcache_query`: 3 passed). The
  MSL compile and GPU paths run in `ci.yml`'s macOS job and are not observed on
  a Linux host; the real-model M3 Max runs posted on `#224` exercised the GPU
  `dg_eb_sample` kernel at real shapes, not the tests below:
  `eb_sample_matches_cpu`, `dg_eb_sample_holds_near_ties_and_chunk_boundaries`,
  `eb_sample_writes_the_row_max_and_z_statistics`, the unit tests
  `dg_eb_sample_msl_entrypoint_present`,
  `eb_sample_tier_requires_256_threads_and_32_lane_simdgroups` and
  `eb_sample_host_fallback_writes_the_stats_too` (in a
  `#![cfg(target_os = "macos")]` crate) and `device_facts`'s one GPU test. The
  host-fallback branch only runs when the pipeline is missing, its cap is under
  256 or its simdgroup width is not 32 — none of which is true of the M3 Max —
  so its row loop, exercised through `eb_sample_host_rows` by
  `eb_sample_host_fallback_writes_the_stats_too`, is covered by that macOS unit
  test alone.

### S6 — Session start on the GPU (Vulkan S1 port) _(implemented)_

- **Code:** `crates/infr-metal/shaders/embed_transpose.metal` dequantizes and
  transposes the resident `token_embd` table into the f16 `sc_embT`
  `[n_embd, vocab]` weight, one thread per token and 16-element chunk over the
  `DEC16_*` decoders, in one dispatch. `MetalBackend::embed_transpose` answers
  for every format the Metal gather decodes, so `sc::device_session_start` also
  gathers the canvas rows in the denoise graph (`Op::EmbedGather`), and neither
  the host f32 table nor the host f16 build buffer is made.
- **Rounding:** `half(float)` rounds to nearest even by the MSL specification,
  so f16, BF16 and f32 tables match the host build bit for bit. A quantized
  table is decoded in f32 on each side, where Metal does not promise the host's
  rounding, so its bound is the f16 rounding of the host decode plus that slack.
- **Verified by:** `crates/infr-metal/tests/parity/embed_transpose.rs` (macOS CI
  job) and the Linux tests of the kernel list and the refusals in
  `crates/infr-metal/tests/policy.rs`. Timed on the real 26B on an M3 Max
  (#224): weight 0.11 s instead of 1.1 s, setup about 1.0 s instead of 2.0 to
  2.6 s
  ([diffusion-gemma.md](../models/diffusion-gemma.md#session-start-on-the-device)).
- **Left:** `build_sc_embt` (`seam/sc.rs`) gets the weight from `alloc`, so
  Metal zero-fills 1.48 GB that `embed_transpose` then overwrites;
  `alloc_uninit` would not. Vulkan's `alloc` zero-fills here too. The saving is
  not measured: the whole build is 0.11 s on an M3 Max and 0.13 s on the RX 7900
  XTX. Metal's `alloc_uninit` does not advance the weight-load progress bar
  while `alloc` does, so a switch has to handle that.
