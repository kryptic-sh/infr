# What float dense streaming left

2026-11-15.

**Tag:** streaming · **Blocked on:** nothing; each is its own slice

What dense streaming still lacks after steps 0 to 4 and 6 of the
streamed-at-resident-speed plan; the record is
`docs/internals/disk-streaming.md` §9.

- **Step 5, Linear+Add fused for streamed weights**, f16 pairs included:
  `unfuse_streamed_adds` (adapter) drops the fusion in the static path and the
  replay though `Recorder::linear_add_at` and its native and mmv variants take
  an address. Bar: token-identical to resident on a holds-all budget and on an
  evicting one, no regression on the Qwen3-14B evicting shape
  (`docs/internals/disk-streaming.md`, "Prefill order decides what a sweep
  costs").
- **Step 7, only if a gap remains after step 5:** early submit off for the
  static forwards of a session that holds every block, decided by measurement;
  same bar.
- **Not known:** what a barrier that names the transfer stage costs on the AMD
  driver, apart from the per-forward totals; whether address-taking variants
  exist for the multi-weight GEMV route of other vendors' drivers; the Qwen3-14B
  evicting shape (`docs/internals/disk-streaming.md`, "Prefill order decides
  what a sweep costs"), not re-measured (the session was held to models under 4
  GB; a multi-chunk prompt on an evicting cache still runs layer-major, so step
  1 does not touch it, and step 2 removes barriers only on hits).
- **The resident footprint misprices some load-time widenings.**
  `weights::tensor_resident_bytes` counts most dtypes at file bytes (`I2S` and
  `Exl3` aside), but `wload` widens f16/bf16 depthwise conv kernels, deepseek2's
  quantised `attn_k_b`/`attn_v_b` and bf16/f16 `.bias` or norm weights from a
  safetensors directory to f32. Small tensors; the estimate is low by the
  difference.
- **The MTP head's norm widening is unverified at run time.**
  `upload_mtp_head_bufs` (`mtp/weights.rs`) widens a non-F32 norm; only the name
  matcher (`the_norm_matcher_takes_exactly_the_listed_norm_tensors`) is tested.
  Needs a qwen35 MTP GGUF with F16 norms on a GPU backend.
- **The norm guard cannot name the file tensor.**
  `infr_core::graph::check_norm_weights_f32` reports "tensor 17" because `wpush`
  (`seam/runner/weight_order.rs`) declares weights with no label; label them
  there or carry the name in `wspecs`, whose hand-pushed entries for the globals
  would need names too. The loader widens every norm, so the guard is a
  backstop.
- **Replayed streamed decode steps count no pager hits.** No `stage` call, so
  `paging.stats` omits a session's decode; crediting hits needs a counter-only
  entry point on `infr_core::pager::Pager`.
- **Streamed quantised Linears skip four opt-in tiers** (`gemm.cm8`,
  `gemm_f8cm.enabled`, `gemm.i8_coopmat_q8`, `gemm_bf16cm.enabled`) because
  their dispatches bind the resident buffer, so with one on the output is not
  bit-identical to resident (on the default configuration no route differs).
  `_cm8` and BF16CM already compile under `-DSTREAMED` (`native_gemm_warp`'s
  arena reads); `dead_streamed_twin` in `build/main.rs` drops their twins only
  because nothing calls them, so emit them and add `_at` recorder methods. Int8
  Q8_0 has `Recorder::matmul_i8cm_q8_0_at`, compiled for its parity test only;
  its row-scale variant's `_streamed` SPV is built with no `_at` method. fp8
  needs a shader change: `native_gemm_f8cm_q8_0.comp` reads a bound weight. None
  is measured or tested on a streamed weight.
- **SmolLM3's resident decode has not been compared with its streamed one since
  resident static forwards got an early submit** (`submit.early_dispatches`).
  Resident was about 10% slower (RX 7900 XTX, tg128: 251.3 streamed against
  228.3 resident); the early submit, a single cut where the streamed cadence
  makes several, took resident tg64 from 209.36 to 233.24 t/s
  (`docs/internals/vulkan-memory.md`). Evidence of the gap:
  `docs/internals/disk-streaming.md` §9, "Checks and measurements not in the
  step results".
- **The paged MoE path still records arena barriers on a hit**
  (`execute_paged_moe` in `adapter/paged_moe.rs`); applying the copies-only rule
  there is a possible later step, not measured.
- **The arena-barrier and replay ordering are checked by output only.** A
  working syncval recipe, checked against `INFR_BARRIER=0`, is still to find.
  Evidence: `docs/internals/disk-streaming.md` §9.
- **Streamed replay under `serve --parallel` rests on the step baton.** A new
  execute site added without the baton would break it silently; nothing checks
  it mechanically. Evidence: `docs/internals/disk-streaming.md` §9.
- **The placement epoch is global to the session.** A placement of a block no
  recording reads still forces a re-record per sequence; a per-block check would
  remove it. Only matters while blocks are first placed.
- **A session whose cache holds every block still reserves the layer-major
  activation** (`stream_layer_major_bytes` / `layer_major_act_bytes` in
  `seam/stream_fit.rs`, `seam/placement/layer_major.rs`, `ctx * n_embd * 4`
  bytes), which can keep a borderline budget from holding every block. Not
  measured.
- **Not verified:** a slot placed past 4 GiB of an arena (no test allocates
  one); an f16 or f32 model larger than VRAM under AUTO placement (the f32
  pricing fix is unit-tested only); an f16 `w_off` (refused, as resident); the
  Metal backend (no pager).
