# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Breaking

- **A chat completion tool is checked more strictly:** one without
  `type: "function"`, with a `description` that is neither a string nor `null`,
  or with a `defer_loading` that is not a boolean now answers `400` naming
  `tools`.
- **`infr bench` on a DiffusionGemma model given none of `-p`, `-n` and `-d` no
  longer times a 512-token prefill.** It runs three fixed chat prompts through
  the model's chat template (a coding task as the main figure, a short question
  and a long document; replies of at most 512 tokens, one run per seed from 42),
  then the worst case, which is `-p 0 -n 128`. Pass `-p 512` for the old run.
- **`infr_llama::grammar::ToolConstrainer::constraint` and
  `OaiRenderer::tool_constraint` gained `single_tool_call: bool`** — the
  Cohere2MoE forced-call grammar honours `parallel_tool_calls` through it
  (#239).
- **`infr bench` runs and prints the MTP arm only with `--mtp`** — plain
  `infr bench` matches `llama-bench` (which has no MTP option) and loads no MTP
  head, so a head-bearing model's default output no longer prints the `mtp<n>`
  segment or the `mtp_ts`/`mtp_ratio`/`alpha`/`draft_pct`/`verify_pct`/
  `catchup_pct`/`mtp_workload` JSON fields; `--mtp` restores them and is refused
  by name for `-n 0`, `--pg`, `[multi]`, the CPU backend, diffusion-gemma, or a
  GGUF without a loadable MTP head. A plain bench no longer fails on a model
  whose MTP head infr refuses to load (#230).
- **`infr_core::precision::Precision::Attention` and
  `infr_cpu::emulation::AttnEmu` gained `kv_tile_aligned: bool`**, and
  **`infr_core::precision::Round` gained `F16Exp15`** (a value scaled by 2^15,
  rounded to f16 and scaled back) (#227).
- **`infr_llama::seam::GreedyTail` gained `pub chain_declined: u64`** — the
  steps a generation ran alone because no chain fitted yet (#225).
- **`infr_vulkan::RecordedCmd::replay` and `replay_n` return the replay's host
  time** (`Result<Duration>`) instead of `Result<()>` (#225).
- **Removed `kernels.vulkan.gemm_warp` (`INFR_GEMM_WARP`),
  `kernels.vulkan.mmq_fallback` (`INFR_MMQ_FALLBACK`), `kernels.vulkan.f32_mrow`
  (`INFR_F32_MROW`), and `kernels.vulkan.f32_v4` (`INFR_F32_V4`)** — replaced by
  Vulkan tuning parameters `gemm_warp.enabled`, `gemm.mmq_fallback`,
  `gemv_f32.mrow`, and `gemv_f32.v4` (all `bool`, default `true`) under
  `INFR_TUNE`, `[kernels.vulkan.tune]`, and `--set kernels.vulkan.tune.*`.
- **Removed `kernels.vulkan.attn_hd_spec` (`INFR_ATTN_HD_SPEC`),
  `kv.inline_decode` (`INFR_KV_INLINE`), and `device.submit_dispatches`
  (`INFR_SUBMIT_DISPATCHES`)** — replaced by Vulkan tuning parameters
  `attn_split.hd_spec` (`bool`, default `true`), `kv.inline_decode` (`bool`,
  default `false`), and `submit.initial_dispatches` (where an explicit `0` acts
  as the kill switch disabling the splitter and work bound, while a derived
  discrete `0` default remains armable).
- **Removed `kernels.vulkan.mmv_o4`, `mmv_m4`, `mrow16`, and `mmv_decode`
  (`INFR_MMV_O4`, `INFR_MMV_M4`, `INFR_MROW16`, `INFR_MMV_DECODE`)** — `mmv_o4`
  was superseded by `mmv_mrow.o4_max_in_f` and `mmv_mrow.o4_all_widths` (set
  `mmv_mrow.o4_all_widths=false,mmv_mrow.o4_max_in_f=0` to disable four-output
  builds); `mmv_m4` moved to `mmv_mrow.m4` (`bool`, default `true`); `mrow16`
  moved to `mmv_mrow.m16` (`bool`, default `true`); and `mmv_decode` folded into
  `mmv_decode.enabled` (`bool`, default `false`, opt-in via
  `INFR_TUNE=mmv_decode.enabled=true`).
- **Removed `kernels.vulkan.nc_fa` (`INFR_NC_FA`)** — replaced by the Vulkan
  tuning parameter `attn_nc_fa.enabled` (`bool`, default `true`), controlling
  the non-coopmat flash attention tier (`attn_nc_fa`) on devices without f16
  cooperative matrices and bidirectional masks. Set
  `INFR_TUNE=attn_nc_fa.enabled=false` (or `"attn_nc_fa.enabled" = false` under
  `[kernels.vulkan.tune]`) to disable it and fall through to split-K or scalar
  attention.
- **`infr compare` self-describing output** — replaced `--json` with
  `--format md|json` (default `md`), moved `--standard` top-level metadata
  fields under `"run"`, and changed Markdown output to the 7-column device-page
  table (`Run` key `1`) with `### Runs` provenance.
- **`infr_core::graph::MoeGating::SoftmaxWeight` added** (top-k on biased
  logits, softmax over selected unbiased logits) for `zonos3`; Vulkan and Metal
  explicitly refuse it until GPU support lands.
- **`infr_core::DType::I64` and `AttnMask::BidirectionalLeftWindow(usize)`
  added** for `d2t` draft-to-target token maps and DFlash left-windowed
  bidirectional attention; Vulkan and Metal explicitly refuse
  `BidirectionalLeftWindow` until Stage 2 GPU shaders land.
- **`infr_core::Op::GeluErf`, `Activation::GeluErf`, and
  `AttnMask::BidirectionalAlibi` added** (plus pure-Rust `infr_core::math::erf`
  and `gelu_erf`) for `modern-bert` and `jina-bert-v2`; Vulkan and Metal
  explicitly refuse them until Stage 2 GPU shaders land.
- **`infr_core::AttnMask::BidirectionalSwa(usize)` added** for symmetric
  bidirectional sliding-window attention (`gemma-embedding` /
  `gemma-embedding2`); Vulkan and Metal explicitly refuse it until Stage 2 GPU
  shaders land.
- **`infr_core::Op::Gelu` added** (`ggml_gelu` tanh approximation) for
  `nomic-bert-moe`; Vulkan and Metal explicitly refuse `Op::Gelu` until Stage 2
  GPU shaders land.
- **`infr_core::Op::GaussianTopk`, `Op::MatchMagnitude`, and `Op::AltupPredict`
  added** for Google `gemma3n`; Vulkan and Metal explicitly refuse all three
  until Stage 2 GPU shaders land.
- **`infr_core::Op::Xielu` added** for Swiss AI `apertus`
  (softplus-parameterized xIELU activation using deterministic
  `infr_core::math::expm1`); Vulkan and Metal explicitly refuse `Op::Xielu`
  until GPU shaders land.
- **`infr_core::Activation::Situ` and `infr_core::Op::AttnRes` added** for
  Moonshot `kimi-k3` / `kimi-k31` (gated SiTU activation and cross-layer
  residual attention); Vulkan and Metal explicitly refuse both until GPU kernels
  land.
- **`infr_core::Op::PleGate` gains optional `hc_scale` and `valid`** (alongside
  new `Op::IndexPool` and `Op::IndexPoolSelect`) for `hy_v4_flash` pooled sparse
  MLA and Engram n-gram lookup; Vulkan and Metal explicitly refuse the new ops
  and fields until GPU kernels land.
- **`infr_core::Op::Conv1dSilu` gains `bias: Option<TensorId>` and `Op::MoeFfn`
  gains `ungated: bool` and `router_ne: u32`** (alongside new `Op::Mamba2`,
  `Op::ReluSquared`, and `Op::Kda`, plus unroped `Op::Mla` with `theta == 0.0`)
  for `nemotron_h` / `nemotron_h_moe` and `kimi-linear`; Vulkan and Metal refuse
  the new ops and fields until GPU support lands.
- **`infr_core::Op::PleGate` gains `copysign: bool`** (and
  `Op::LightningIndexerCand` is added) for `deepseek41` Engram PLE gating and
  two-stage candidate-block indexer selection; Vulkan and Metal refuse both
  until GPU support lands.
- **`infr_core::Op::Mla` gains `sinks: Option<TensorId>`** for learned per-head
  softmax denominator sinks (used by `hy_v4`); Vulkan and Metal refuse
  `sinks.is_some()` until GPU support lands.
- **`infr_core::Op::DeltaNet` gains `grouped_heads: bool`** (`false` = tiled
  `h % n_khead` for `qwen35`/`qwen4exp`, `true` = grouped
  `h / (n_vhead / n_khead)` for `qwen3next`); Vulkan and Metal refuse
  `grouped_heads: true` until GPU support lands.
- **`infr_core::Op::GatedAct`, `Op::GatedActFused`, and `Op::MoeFfn` replace
  `Option<f32>` clamp fields with `Option<SwigluClamp>`** (`PreAct` vs
  `PostAct`), so post-SiLU clamps (`step35`) are distinct from pre-SiLU clamps
  (`deepseek4`); Vulkan and Metal refuse `PostAct` until GPU support lands.
- **`infr_core::Op::TopkMask` gains `block_ratio: u32`, `pos: u32`, and
  `select_tail: bool`** for block-sparse mask expansion (`qwen4exp` QSA and
  `glm5-next` `kpool`); Vulkan and Metal refuse
  `block_ratio != 1 || select_tail` until GPU support lands.
- **`infr_chat::fold_system_messages` takes a third argument**,
  `renders_tool_result`: whether the template renders a `tool` result message,
  so a folded system message is kept out of a result the template drops.
- **`ToolConstrainer::response_constraint` and
  `OaiRenderer::response_constraint` take `single_tool_call`**, a `bool`
  limiting the grammar's tool-call branch to at most one call
  (`OaiRenderer::encode_ids` is added as well).
- **`infr_server::ChatGenerator::prepare_completion` returns
  `anyhow::Result<Option<PreparedRequest>>`** instead of
  `anyhow::Result<Option<(u32, Option<u32>)>>`, paired with
  `ChatGenerator::complete_prepared` and `ChatModel::generate_ids` so
  `/v1/completions` tokenizes its prompt once during admission and passes the
  token IDs straight into generation.

### Added

- **`infr serve` and `infr multi` listen on a Unix socket with
  `--addr unix:/absolute/path`** (Linux and macOS). Only your user can open it,
  and it is removed on exit; a `<path>.lock` file beside it stays.
- **`infr bench` times embedding-only models:** `-p N` reports prompt tokens and
  embeddings per second. `-p` has to fit the model's context.
- **Long chats read faster on Metal:** wide prefill deep in a context takes
  cooperative flash attention over 256 KV positions per step instead of 64
  (`attnflash2_c256_f16kv_hd64` and `_hd128`; launches of at least 256 rows on
  an f16 KV cache without a sliding window, past 4,096 or 8,192 positions). On
  an M3 Pro `pp512` gains 3.9% at 16k and 5.1% at 32k on Llama-3.2-1B, and 2.5%
  and 3.0% on Qwen3-1.7B (#253).
- **`infr bench --workload prompt:coding|question|document`** runs one of the
  fixed chat prompts on a DiffusionGemma model, and its `--json` objects carry
  the step count and its range, the tokens kept, and the prefill and in-step
  rates wherever the run decodes.
- **Idle exit for `infr serve`** — `serve.idle_exit_secs`
  (`INFR_SERVE_IDLE_EXIT_SECS`, default `0`) exits the process after that many
  seconds with no request in flight and no generation still running. It does not
  set the process shutdown latch, so a request already running finishes. A model
  load and every request, `/health` probes included, count as activity;
  `infr launch` ignores the key (#183).
- **Linux systemd socket activation** — `infr_plat::socket::activated_listener`
  imports one inherited TCP or filesystem Unix listener (`LISTEN_PID` /
  `LISTEN_FDS` / `LISTEN_PIDFDID`). `infr serve` and `infr multi` pass it to
  `serve_activated` / `serve_multi_activated` / `serve_manager_activated`;
  `serve`, `serve_multi` and `serve_manager` still bind `--addr` and do not read
  those variables. A keyless Unix listener keeps the loopback `Host` policy.
  Abstract Unix sockets are refused. Off Linux, a `LISTEN_PID` that names this
  process is an error. User units live in `pkg/systemd`; see `docs/systemd.md`
  (#182).
- **`Q2_0` and `PQ2_0` weights can use the fp32 prefill tile** (`gemm.kq_fma`,
  on by default without an accelerated int8 dot), batched MoE experts included.
  On GPUs without cooperative matrices this replaces the per-row GEMV; not timed
  on such a card yet (#248).
- **Shorter second pass for replayed decode attention
  (`attn_split.combine_fast`, default `false`; on for discrete Intel Arc Xe1
  (DG2) under Mesa ANV via `intel-xe1-discrete-decode-combine-fast`)**:
  `attn_combine_live_fast{,_q8}` combine the chunks of a deep cache with one
  `subgroupMax` and packed scratch buffers. On an Arc A750, `Q4_K_M` `tg64` is
  1.05× as fast on Qwen3-0.6B at depth 4096 and 1.02× on gemma-3-1b at
  depth 16384. On an Arc A770, Qwen3-1.7B gains 4.1% and gemma-4-E2B 3.4% at
  depth 4096, and gemma-3-1b loses 0.8% (#212).
- **`attn_decode.g4_rowsplit` Vulkan tuning parameter** (default `false`;
  enabled on discrete Intel Arc Xe1 (DG2) under Mesa ANV via
  `intel-xe1-discrete-decode-g4-rowsplit`) selecting two-phase row-split 4-head
  decode attention (`attn_decode_g4_rowsplit{,_dynac}`, 4×SIMD32, 1 head per
  subgroup) at head dim 128 without SWA. Resolves `false` without pinned SIMD32
  or on wave64. Arc A750 `tg64` is 1.013×–1.320× as fast on Qwen3-8B,
  ERNIE-4.5-0.3B-PT (to 32k), and Ternary-Bonsai-8B (to 32k) (#213).
- **Opt-in F16/BF16 matrix prefill GEMMs for Intel Arc Alchemist**
  (`gemm.float_cm8`, default `false`): `native_gemm_warp_f16_cm8_sg8` and
  `native_gemm_warp_bf16_cm8_sg8` run float-weight prefill on the 8x8x16
  cooperative-matrix tile at a subgroup of 8, for any shape the multi-row GEMV
  band does not take, on grids of at least `gemm.float_cm8_min_grid` tiles
  (default `64`). Quantized weights never follow it. Added
  `infr_core::Capabilities::bf16_coopmat_8x8()` (#229).
- **Metal GQA-packed split-KV cooperative flash attention**
  (`attnflash2_gqa_f16kv_hd{64,128,256}` and `attnflash2_gqa_reduce_f32`) for
  small-batch causal `f16` attention (`rows in 2..=16`, `pos + rows >= 4096`, or
  `>= 8192` for `9..=16`-row `hd <= 128` launches with `rows * n_head >= 128`
  and `2..=3`-row `hd == 256` launches, unwrapped cache, `window == 0`) (#226).
- **Constrained decoding for the Cohere2MoE dialect**: a forced `tool_choice`
  (`"required"` or a named function) and `response_format` are now lark grammars
  over the format's markers instead of a `400` — the calls array between
  `<|START_ACTION|>`/`<|END_ACTION|>` (one call, or several as
  `parallel_tool_calls` allows) and a `response_format` answer as JSON between
  `<|START_TEXT|>`/`<|END_TEXT|>` or as the calls block; the forced path emits
  every call of its block (#239).
- **Cohere2MoE (North Mini Code) tool-call dialect** in chat serving:
  `OutputFormat::Cohere2Moe` detects a template writing `<|START_TEXT|>` and
  `<|START_ACTION|>` with those control tokens in its vocabulary; the decoder
  keeps `<|START_THINKING|>`/`<|END_THINKING|>`, `<|START_TEXT|>`/`<|END_TEXT|>`
  and `<|START_ACTION|>`/`<|END_ACTION|>` as noncharacters (U+FDDC–U+FDE1), and
  the reader turns
  `<|START_ACTION|>[{"tool_call_id", "tool_name", "parameters"}]<|END_ACTION|>`
  into tool calls, a text block into content and the thinking block into
  reasoning. The tool-call grammar for a forced `tool_choice` or
  `response_format` is not built yet and is refused by name (#239).
- **MTP**: `qwen35moe` MTP head support — a `qwen35moe` file with
  `nextn_predict_layers = 1` (e.g. `ornith-ai/Ornith-1.5-35B-A3B-GGUF`) now
  loads its head and self-speculates under `INFR_MTP=1`: the head's FFN is the
  routed-expert bank (`ffn_gate_inp`, `ffn_gate_exps`, `ffn_up_exps`,
  `ffn_down_exps`) plus the sigmoid-gated shared expert (`ffn_gate_inp_shexp`,
  `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`). Checked on a synthetic
  qwen35moe fixture on CPU and Vulkan; untested on Metal, and the real
  Ornith-1.5-35B file is still to be run (#230).
- **Matrix-unit prefill attention for Intel Arc Alchemist (`attn_flash.cm8`)** —
  prompt attention on the card's XMX units for 128- and 256-wide heads, off by
  default except on discrete Intel Xe1 (below) (#227).
- **Experimental sparse self-conditioning for DiffusionGemma (`exp_sparse_sc`,
  off by default)** — `Op::ExpSparseSoft` and `exp_sparse_sc.comp` keep each
  row's top-K self-conditioning probabilities (`EXP_SPARSE_SC_K`) and gather
  those K embedding rows instead of the `[256, 262144]` GEMM, behind
  `kernels.exp_sparse_sc` (`INFR_EXP_SPARSE_SC`); the dropped mass and its bound
  are logged per step. On the RX 7900 XTX, knob-on ran 4.54 to 3.53 s device
  time and gen128 28.6 to 36.6 t/s with identical text at temperature 0. Metal
  runs a host fallback until its kernel is ported; the accuracy decision is open
  in the backlog (#224).
- **DiffusionGemma bench excludes one-time session setup** —
  `DiffusionGemmaSession::prepare` builds the per-session state (host
  `token_embd` table, `sc_embT` or host self-cond weights, denoise plans,
  `sc_ping`, entropy-bound reducer plan) ahead of the first timed step;
  `infr bench` calls it before the clock, prints `| setup X.XXs`, and
  `DgBenchResult`, `--json` and `infr compare`'s `dg-e2e` output carry
  `setup_secs`. `DenoiseCache` now keeps one plan per self-conditioning state so
  plans are not rebuilt when SC toggles; generated output is unchanged (#224).
- **Metal pooled intermediate buffers and direct-bound F32 outputs
  (DiffusionGemma S4c)** — F32 graph outputs that do not alias an input are now
  written straight into the caller's buffer (no 134 MiB destination allocation
  or copy-back for DiffusionGemma's `[128, 262144]` logits), and internal device
  destinations are reused across forwards from a pool that drops buffers idle
  for more than `POOL_IDLE_FORWARDS_MAX` forwards, skipping the per-forward CPU
  zero-fill. `attention_canvas_hd512_q4_f16kv` now runs only at `kv_len >= 512`;
  shorter contexts, whose K/V already fits in cache, stay on
  `attention_canvas_hd512_f16kv`, which was faster there (#224).
- **Metal split-K F16 linear for deep-K shapes (DiffusionGemma S4d)** — added
  float-staged `linear_f16_cmm_ks` + `cmm_ks_reduce_unscaled`, which split the K
  dimension of DiffusionGemma's `sc_embT` projection
  (`[128, 262144] × [262144, 2816]`) across 8 partial planes so the GPU fills
  instead of running a few long threadgroups; activations stay exact `float` (no
  half rounding of softmax probabilities). `DEC16_F16` now decodes with `half4`
  loads. The LM head and other shallow-K linears keep `linear_f16_cmm` (#224).
- **Metal bidirectional cooperative flash attention for `head_dim = 256` canvas
  layers (DiffusionGemma S4e)** — added `attnflash2_canvas_f16kv_hd256` (the
  shared `attnflash2_body` with bidirectional kv ranges for all 4 mask types,
  ALiBi bias, and optional per-head `sinks`), so the 25 sliding-window canvas
  layers run one cooperative flash kernel instead of the 8-way split
  `attention_canvas_f16kv` when `rows * n_head >= 128` and `kv_len >= 64`; also
  hoisted each lane's `q` slice into registers in `ATTNSPLIT_CANVAS_KERNEL`
  (#224).
- **Metal zero-copy F32 graph-input binding and 4-row tiled `head_dim = 512`
  canvas attention (DiffusionGemma S4b)** — direct-bound `DType::F32`
  `TensorKind::Input` `MTLBuffer`s in `MetalBackend::execute` (eliminating the
  41 ms/step host copy in `Softmax` + `EbSample` on `[128, 262144]` `sc_ping`
  while preserving `ensure_host` / `write_back` safety), and added
  `attention_canvas_hd512_q4_f16kv` (4 query rows per threadgroup, 2 KV splits
  per row, 16 KiB `half` K/V + merge staging) cutting bidirectional `hd = 512`
  K/V DRAM bandwidth by 4× (#224).
- **Metal grouped `cmm_id` MoE for `fused_gate_up`, `down_scale`, and 6 quant
  formats (DiffusionGemma S4a)** — lifted the `!fused_gate_up` and
  `down_scale.is_none()` exclusions from Metal's expert-grouped cooperative GEMM
  path (`crates/infr-metal/src/exec/moe.rs`), added single-dispatch
  `out_f = 2 * nffx` fused gate+up grouped execution and epilogue-folded
  `down_scale[e]`, and instantiated `*_cmm_id` / `*_cmm_id_w` for `Q4_K`,
  `Q6_K`, `Q8_0`, `Q5_0`, `Q5_K`, and `Q4_0` with `ulong` per-expert byte
  offsets (targeting 68.2% of M3 Max DiffusionGemma GPU time; also accelerates
  Gemma 4 26B-A4B on Metal, #224).
- **Persistent `DiffusionGemmaSession` reuse in `infr bench` and Metal F16
  `sc_embT` verification (DiffusionGemma S3)** — exposed
  `DiffusionGemmaSession::reset()` (clearing KV and ping validity while
  preserving `sc_embt`, `denoise_cache`, `sc_ping`, and `eb_plan`) and updated
  `infr bench` to reuse one session across repetitions on CPU, Vulkan, and Metal
  (avoiding rebuilding the 1.48 GB soft-embedding weight per rep), plus
  extracted `select_float_linear` and added cross-platform/Metal tests
  confirming `sc_embT` hits native F16 kernels (#224).
- **Metal GPU `dg_eb_sample` kernel and `ScMode::Ping` self-conditioning
  (DiffusionGemma S1–S2)** — added a 256-thread-per-row `dg_eb_sample` MSL
  compute kernel in `infr-metal` (mirroring Vulkan's 3-pass argmax / entropy /
  forward-CDF reduction), switched Metal DiffusionGemma sessions from
  `ScMode::Uploaded` to GPU-resident `ScMode::Ping`, and enabled GPU `EbPlan`
  reduction on Metal, eliminating per-step `[canvas, vocab]` host download, CPU
  `temp_inv` premultiply, and re-upload (#224).
- **Per-device residency ledger, shares, placement verification, and failure
  paths (Model Manager Slice M3)** — added per-device residency tracking
  (`crates/infr-server/src/manager/ledger.rs`) with `share_bytes` co-residency
  vs. whole-device exclusive LRU eviction (awaiting in-flight sibling teardown
  via `wait_while_parking`), recorded `PlacementFingerprint` reload verification
  refusing drifted reloads, poisoned/park-timeout `suspect` device isolation
  with permanent `leaked_bytes` accounting, and per-device `devices` reporting
  on `GET /status`.
- **Asymmetric EP `<= 4` CU offload guardrail and dGPU + iGPU docs (Slice S3)**
  — added a startup warning in `open_ep_backend` when primary-offload mode
  targets an integrated offload GPU with `1..=4` CUs (noting CPU AVX-512/VNNI
  offload may be faster on DDR5 while honoring explicit user config), and
  documented `multi.expert_parallel_split` and the dGPU + iGPU MoE offload
  workflow in `docs/config.md`, `infr.example.toml`, and `docs/setup.md`.
- **Multi-model `infr serve` and `[serve.models.<id>]` configuration (Model
  Manager Slice M2b)** — added keyed `[serve.models.<id>]` config tables
  (`path`, `dev`, `ctx`, `parallel`, `vram`, `min_vram`, `pin`, `priority`,
  `idle_secs`) reachable via TOML and `--set`, top-level `serve.max_resident`,
  `serve.min_resident_secs`, `serve.switch_hold_secs`, and
  `serve.queue_timeout_secs` (bounding prepare, wait-for-model, and slot wait
  without cutting short generation), multi-model `infr serve A B` with per-model
  sampling defaults and eager-pinned vs lazy-unpinned loading, and updated
  `docs/config.md`, `infr.example.toml`, and `docs/server.md`.
- **Server lazy model loading, idle parking, and wait-for-model stage (Model
  Manager Slice M2a)** — added `ModelLoader`, `ModelPolicy`, `ParkReason`,
  serialized `spawn_blocking` lazy loading (`Declared -> Loading -> Resident`),
  the cancellable wait-for-model stage (`waiting_model` RAII tracking, `503`
  `FailureKind::ModelLoadFailed` with retry backoff), the `acquire_many_owned`
  park invariant with in-flight teardown protection (`ParkingGuard`),
  `Slot::drop`-anchored `idle_sweeper`, omitted `context_length` for
  non-resident models in `/v1/models`, and residency fields/series in `/status`
  and `/metrics`.
- **Primary-only dense/attention/KV execution with MoE offload ranks (Asymmetric
  EP Slice S2)** — added `ExpertParallelBackend::new_primary_offload` and
  `EpBuffer::primary_only` (`crates/infr-vulkan/src/ep/primary_offload.rs`),
  running dense, attention, KV cache, norm, embedding, and LM-head ops solely on
  rank 0 while offload ranks compile and execute only their sharded `Op::MoeFfn`
  bands over `dma-buf` P2P / host-bounce with zero KV allocated on offload
  ranks, auto-enabled when `multi.expert_parallel_split = "auto"` pairs a
  discrete rank 0 with integrated offload ranks.
- **Vulkan joint two-code `mmq_wide` tiles (`gemm.mmq_joint_lo`)** — added
  single-pass joint two-code quantized prefill MMQ tiles across `Q4_1`, `Q4_K`,
  `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, and `Q8_0` with emulated precision bounds
  (#217).
- **Metal register-tiled small-M linear kernel (`smm`)** — added a
  register-tiled small-M (`M = 2..=8`) Metal linear kernel family covering
  quantized, i-quant, and float formats with parity tests (#222).
- **Metal wide RMSNorm kernel (`prefer_rmsnorm_wide`)** — added a wider
  threadgroup RMSNorm kernel on Apple Silicon for large hidden dimensions
  (#220).
- **Asymmetric expert parallel bands (`multi.expert_parallel_split` /
  `INFR_MULTI_EP_SPLIT`, Slice S1)** — generalized `ExpertParallelBackend`,
  `lower_ep_graph`, and `expert_parallel_binder` from equal `E / W` bands to
  arbitrary contiguous per-rank bands (lifting `n_expert % world == 0`), adding
  `"equal"`, explicit counts (`24,8` / `[24, 8]`), and `"auto"` VRAM-first
  dGPU→iGPU band planning with live 2-rank `[6, 2]` vs 1-rank `[8]` Vulkan GPU
  parity.
- **Shared system-memory `dma-buf` P2P fallback tier** — added
  `P2pPlacement::HostSysmem` (`HOST_VISIBLE | HOST_COHERENT`,
  non-`DEVICE_LOCAL`) and `p2p_export_and_import_pair` in `infr-vulkan`,
  negotiating direct VRAM P2P → shared sysmem `dma-buf` (zero CPU copy) → CPU
  host-bounce across `tp_allreduce`, `PipelineBackend`, and
  `infr doctor [--json]`.
- **Server `ModelManager` and `ManagedModel` lifecycle split (Model Manager
  Slice M1)** — split `ModelEntry` in `infr-server` into always-present
  metadata/semaphores and a resident engine behind `ModelManager` /
  `ManagedModel` (`ModelState::{Declared, Parked, Loading, Resident, Failed}`),
  preserving exact-id routing, default fallback, and `ReplicaGroup`
  load-balancing with zero behavior change.
- **`infr doctor [--json]` diagnostics and multi-GPU P2P probe** — prints
  build/host/CPU/SIMD/RAM info, compiled backends, Vulkan/Metal GPU
  capabilities, a live 64 KiB `DmaBuf` P2P export→import matrix across GPU
  pairs, Linux PCIe/ReBAR/IOMMU hints, and multi-GPU mode guidance when P2P
  falls back to host-bounce (plus P2P troubleshooting docs in `docs/setup.md`).
- **Per-device residency ledger, budgets, and lease protection (Model Manager
  Slice T3)** — added `DeviceKey`, `ResidencyBudget`, `DeviceLedger`,
  `Residency::with_budget` / `with_device_budget` /
  `with_max_residents_per_device`, `device_ledger`, and `evict_unleased` in
  `infr_llama::residency`, protecting actively leased residents from eviction
  and evicting unleased residents in deterministic LRU order outside the lock.
- **Per-run dispatch config reuse in `infr_llama::residency` (Model Manager
  Slice T2)** — split construction-time config from per-run dispatch knobs via
  `VulkanBackend::set_run_cfg` and `construction_config`, collapsing all 12
  tolerance-gate `GPU_CONFIGS` into 3 resident Vulkan backends per device/model
  while verifying bit-for-bit identity against fresh backends.
- **Multi-KV-set (`fork` / MTP checkpoint) support on `PipelineBackend`** —
  added layer-aware `Backend::alloc_kv(bytes, layer)` so forked slots, MTP
  checkpoints, DeepSeek V4 compressed buffers, and depth snapshots allocate each
  layer's KV buffer directly on its owning pipeline stage while still refusing
  cross-stage copies and misplaced KV buffers.
- **Model residency core (`infr_llama::residency`, Model Manager Slice T1)** —
  keeps a loaded backend and `BoundWeights` alive across prompts and greedy runs
  of the same model instance and configuration
  (`ResidencyMode::{Off, On, Verify}`, `INFR_TOL_RESIDENT`), resets per-run
  Vulkan state (`used_kernels`, `kv_spill`, `precision`, decode replay,
  telemetry) between runs, and inverts the tolerance gate loop (configurations
  outside, prompts inside) with bit-for-bit verification.
- **Multi-GPU Vulkan EP, TP, and pipeline support for `gpt-oss` gated biases and
  attention sinks** — band-sharded `ffn_{gate,up,down}_exps.bias` alongside
  expert weights in `ExpertParallelBackend` while keeping `ffn_gate_inp.bias`
  and `attn_sinks.weight` replicated, added column-sharded `attn_sinks.weight`
  support in tensor parallel and owning-stage forwarding in pipeline parallel,
  and lifted the `gpt-oss` EP and dense multi-GPU load guards (verified with
  2-rank vs 1-rank EP GPU parity).
- **Expanded `infr launch` harness presets and `exec` escape hatch** — added
  built-in `infr launch` presets for `aider`, `goose`, `qwen`, `openhands`,
  `hermes`, `pi`, `omp`, `crush`, and `vibe` (using env/flags or owner-only
  temporary config overlays via `HERMES_HOME`, `PI_CODING_AGENT_DIR`,
  `PI_CONFIG_DIR`, `XDG_CONFIG_HOME`, and `VIBE_HOME`), plus
  `infr launch exec <model> -- <cmd...>` exporting standard OpenAI, Anthropic,
  and `INFR_*` environment variables for any custom harness (#223).
- **Pure CPU-only builds (`vulkan` / `metal` Cargo feature gates)** — made
  `infr-vulkan` and `infr-metal` optional default-on features in `infr-llama`
  and `infr-cli`, so `cargo build --release -p infr-cli --no-default-features`
  builds a pure CPU-only `infr` binary on Linux, macOS, and Windows with zero
  Vulkan SDK, `glslc`, or Metal SDK dependencies (`docs/feature-gates.md`,
  #221).
- **Multi-GPU (`[multi]`) support in `infr serve` and interactive chat** — added
  `MultiGpuVulkanSession` and `MultiGpuVulkanChat` with persistent weight/KV
  reuse and tenant-scoped KV resets, validated `[multi]` configs via shared
  `BenchMulti::resolve`, wired `[multi]` into `build_chat_model` for interactive
  `infr run` and `infr serve`, and bypassed single-GPU `ParallelSeam` when a
  `[multi]` split is configured.
- **Load-balanced model replicas in `infr multi`** — multiple distinct-device
  specs sharing a model ID (`infr multi model.gguf@Vulkan0 model.gguf@Vulkan1`)
  now group into one logical model with least-loaded + round-robin request
  routing (deprioritizing poisoned replicas), deduplicated `/v1/models`, and
  aggregated Prometheus `/metrics` without duplicate label series.
- **Vulkan multi-GPU performance optimizations (`multi-gpu-perf` S1–S5)** —
  parallelized per-rank segment and all-reduce execution across GPUs in TP and
  EP (`multi::run_ranks_parallel`), consolidated P2P gather copies + ascending
  peer-order `f32` Add reduction into one command buffer/submit/fence wait per
  rank (plus parallelized host-bounce transfers), enabled GPU-resident decode
  fast paths (`decode_replay`, `gpu_sample`, `argmax_rows`, `embed_gather` on
  TP/EP, `gpu_penalties` on Pipeline), sharded fused QKV and Gate+Up projections
  (`WBytes::Concat` and flat fused weights) in TP, and added opt-in
  `multi.allreduce_dtype` (`INFR_MULTI_ALLREDUCE_DTYPE`, default `f32`, opt-in
  `f16`/`bf16`) half-precision wire transport with `f32` accumulation.
- **Multi-GPU (`[multi]`) support in `infr bench`** — wired `multi.pipeline`,
  `multi.tensor_parallel`, and `multi.expert_parallel` (with `*_p2p` flags and
  `infr run` precedence/validation rules) into `infr bench`, uploading weights
  once into a persistent `SeamKv` across `pp`/`tg`/`pg`/`depth` reps and
  reporting `device.multi` in `--json` output while keeping single-device JSON
  byte-identical (#219).
- **Windows GNU (`x86_64-pc-windows-gnu`) toolchain support and CI job** —
  formatted all 35 non-`%Z` C99 `strftime` conversions in pure Rust from
  `CalendarTm` on Windows (delegating only C89 `%Z` to `strftime` and computing
  `%z` from local-vs-UTC `CalendarTm`, avoiding `msvcrt.dll` CRT aborts),
  enabled `windows-gnu` alongside `msvc` and `gnullvm` in `infr-plat`, and added
  a `windows-gnu` CI job mirroring the MSVC build/test flow (#216).
- **Metal `head_dim = 512` bidirectional and causal split-KV attention** — added
  dedicated `NSG=8, MAXHD=512` MSL kernels (`attention_canvas_hd512_{f32,f16kv}`
  and `attnsplit_hd512_{f32,f16kv}`) using 16 registers/lane and 16.06 KiB
  threadgroup memory (leaving `head_dim <= 256` kernels untouched), unblocking
  DiffusionGemma and Gemma 4 global attention layers on Apple Silicon (#215).
- **Metal text-diffusion support and M0 synthetic parity tests** — added
  `text_diffusion_logits_metal`, `MetalMaskedDiffusionSession`,
  `TextDiffusionChat::new_metal`, and `infr` CLI Metal routing for
  `dream`/`llada`/`llada-moe`, plus synthetic Metal-vs-CPU parity tests
  asserting dispatched kernel names across all 15 zero-new-op M0 architectures.
- **Tunable `mla.sg_width` and `mmv_decode.min_elems` Vulkan parameters** —
  promoted `mla.sg_width` from `fixed` (`32`) to a tunable subgroup-width pin
  (`{4, 8, 16, 32, 64}`, defaulting to `64` on wave64-only GCN, `subgroup_max`
  on narrower-only devices, and `32` elsewhere) wired into `mla` /
  `mla_absorbed` `params.glsl` specialization, and promoted `MMV_MIN_ELEMS`
  (`48 Mi`) to `mmv_decode.min_elems` (`0..=usize::MAX`, default `50331648`).
- **Vulkan fused two-code `*_q8_lo` producer kernels** — added 15 single-body
  `-DQ8 -DACT_LO` shader builds (`rmsnorm_q8_lo`, `rmsnorm_gate_q8_lo`,
  `add_rmsnorm_q8_lo`, and split/fused `silu`/`gelu`/`gelu_erf`/`situ`/
  `swiglu_oai` gated activations) sharing `f16_ceil.glsl` with `quant_q8.comp`
  and wired `Q8Consumer.lo_tags` / `mmq_nc_lo` memo separation so
  `gemm.mmq_lo = true` prefill graphs eliminate standalone `quant_q8_lo`
  dispatches bit-identically.
- **Vulkan opt-in `VK_NV_cooperative_matrix2` and quantized/overflow-safe
  `VK_NV_cooperative_vector` builds** — added default-off, `spirv-val`-gated
  `coopmat2` builds for `hd=64`/`256`/`512` and MLA `576/512` flash attention,
  workgroup-scope F16/BF16 GEMMs, and layout-independent `Q4_K`/`Q6_K` dense and
  MoE expert GEMMs, plus per-32-block exact power-of-two overflow protection and
  64-byte-aligned quantized (`Q8_0`/`Q4_K`/INT8/FP8) `coopvec` decode and MoE
  GEMV builds.
- **Dedicated `--rope-scaling`, `--rope-scale`, and `--yarn-orig-ctx` CLI
  flags** — added `RopeOpts` to `infr run`, `infr serve`, `infr launch`, and
  `infr bench` mapping to `rope.scaling`, `rope.scale`, and `rope.yarn_orig_ctx`
  above `INFR_ROPE_*` and `--set`, with early cross-field YaRN validation before
  model resolution.
- **Vulkan Intel Arc/Xe2 XMX (`_cm8`) format parity** — extended the opt-in
  `8×8×16` cooperative-matrix prefill GEMM (`gemm.cm8`, default off) and its
  fused `Linear+Add` (`_res`) twins from `Q4_K`/`Q6_K`/`Q8_0` to `F16`, `BF16`,
  `Q4_0`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`,
  `NVFP4`, and Bonsai (`Q2_0`, `PQ2_0`, `Q1_0`, `PQ1_0`, `TQ1_0`, `PTQ1_0`)
  weights, including `F16` routing through `float_linear` and fused prefill
  residual lowering.
- **Engine-wide `[sampling]` penalty/min-p defaults & GGUF `general.sampling.*`
  / `{arch}.embedding_length_out` support** — added
  `sampling.{min_p,repeat_penalty,repeat_last_n,frequency_penalty,presence_penalty}`
  config/env keys layered under per-request overrides, applied GGUF
  `general.sampling.{min_p,penalty_repeat,penalty_last_n}`, and honored
  `{arch}.embedding_length_out` for sequence embeddings without resizing logits
  or MTP hidden taps.
- **Jinja2/Python chat template filters (`int`, `float`, `round`, `center`,
  `wordcount`, `striptags`, and `replace` with `count`)** — added Python/Jinja2
  filter parity in `infr-chat` with width-bounded `center` and ties-to-even
  `round`.
- **Metal RoPE accuracy, masked-V NaN guards, and dense EXL3 support** — added
  host `rope_freqs` table caching + `rope_sincos` (`exact_div` / Cody-Waite
  range reduction) across Metal RoPE, QK-norm-RoPE, and MLA kernels, guarded
  masked-V NaN loads across Metal vector/decode/flash/bias attention kernels,
  and enabled `Exl3Weights::DenseF16Unpadded` on Metal (awaiting Apple Silicon
  CI).
- **Metal SWA ring KV (`Capabilities::kv_swa_ring`) and plain `Op::Rope` decode
  replay** — added modulo-`cap_rows` ring wrapping across all static and `_dyn`
  KV writers, fused RoPE writers, and attention kernels in `infr-metal`, and
  added `rope_f32_dyn` so single-row plain `Op::Rope` replays on the decode tape
  (awaiting Apple Silicon CI).
- **Per-model `/metrics` and `/status` counters under `infr multi`** — tracked
  per-model `ServeStats` alongside server-wide aggregates and exposed
  `infr_model_*` Prometheus families and `/status` `models[].stats` when serving
  multiple models (single-model `/metrics` and `/status` output unchanged).
- **Metal `Op::MoeRoute` (`dst_scores`), MoE error hygiene, and multi-row
  `Argmax` / `ArgmaxProb`** — implemented `Op::MoeRoute` (GPU + host fallback
  with `dst_scores` and `router_b` across all 4 `MoeGating` modes), replaced MoE
  runtime panics/unwraps with clean errors, and added multi-row `Op::Argmax` and
  `Op::ArgmaxProb` (`Capabilities::{argmax_rows, argmax_prob}`, awaiting Apple
  Silicon CI).
- **Metal `_dyn` decode-replay coverage** — admitted `Q4_1`/`Q5_0`/`Q5_1`/
  `BF16`/`F32` KV writes, `Penalties`, `AttnTemp`, `Ssmax`, `Mla`, `TopkMask`,
  `LightningIndexer*`, `Msa*`, `IndexPool*`, strided `QkNorm`/`Rope`/`WriteKv`/
  `DeltaNet`, and `Softmax { scale_buf }` to Metal decode replay (`replay_shape`
  and `_dyn` MSL kernels), with record-once parity tests awaiting Apple Silicon
  CI.
- **Vulkan frontier `_dyn` decode replay, `F32`/`BF16` KV replay, and
  `Op::MoeRoute` score emission** — added `-DUSE_PARAMS` decode-replay builds
  and eligibility for `LightningIndexer*`, `MsaIndexer`, `MsaAttention`, and
  `IndexPoolSelect`, wired `F32`/`BF16` KV replay readers into `attn_kv` and
  `attn_partial` while keeping fast `Q8_0` GQA replay active, and added
  `-DWRITE_SCORES` score output to `moe_topk.comp`, verified live on Vulkan GPU.
- **Metal large-activation overflow protection, IQ `embed_gather`, and expanded
  `_mrv` multi-row GEMVs** — added exact power-of-two per-row scaling
  (`row_scale_f16`, `cast_f32_f16_srow`) across `HGEMM`, `CMM`, `CMMKS`, and
  `MOE_CMM` prefill GEMMs in `infr-metal` (bit-identical for `amax <= 65504`),
  verified all 7 grid-table IQ `embed_gather` kernels with parity tests, and
  expanded `_mrv` (`m = 2..=8`) multi-row GEMVs to 14 quantized formats plus
  `F16`/`BF16`/`F32`.
- **Vulkan codebook (`IQ1`/`IQ2`/`IQ3`) and `TQ2_0` prefill & int8 multi-row
  parity** — added `IQ2_S`/`IQ3_S` `native_gemm_warp` and `native_gemm_mmq_wide`
  prefill tiles, `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ3_XXS` dense `mmq` tiles,
  and `native_mmv_mrow` int8 multi-row kernels across all 8 formats (expanding
  `MMV_MW_DTYPES` to all 28 quantized formats), verified live on Vulkan GPU.
- **Self-describing `infr compare` runs & `--out-dir` archival** — added
  structured JSON and device-page Markdown output for `--sweep` (`models`,
  `biggest_gaps`) and single-model mode (`sections`), `--out-dir` no-replace
  archival (`<utc>-<sha>[-dirty]-<device>.<md|json>`), `--host-label`, and
  `--llama-build-type`, removed `scripts/perf-sweep.sh`, and added
  `persist::commit_file_noreplace` and `proc::headless` in `infr-plat`.
- **Full aarch64 NEON format coverage (49 quantized families + `f32`/`f16`/
  `bf16` dots)** — added bit-identical aarch64 NEON `dotprod` kernels for
  `MXFP4`, `NVFP4`, `Q3_K`, `Q2_K`, `IQ4_XS`, ternary/Bonsai (`TQ2_0`, `TQ1_0`,
  `PTQ1_0`, `Q1_0`, `PQ1_0`, `Q2_0`, `PQ2_0`), and all seven `IQ1`/`IQ2`/`IQ3`
  grid formats plus ARMv8.0-A NEON 8-lane `f32`/`f16`/`bf16` dot products in
  `infr-cpu`.
- **aarch64 NEON `dotprod` multi-row `Q4_K` tiles, `Q5_K`, and `block32`
  kernels** — replaced the row-by-row `Q4_K` 2-row and 8-row tile fallbacks on
  aarch64 with register-resident multi-row NEON tiles (`vec_dot_q4k_batch2`,
  `vec_dot_q4k_batch8`) and added bit-identical NEON `dotprod` kernels for
  `Q5_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, narrow `Q8_0`, and `IQ4_NL` in
  `infr-cpu`.
- **Re-enabled self-speculative MTP (`mtp_enabled() == true`) with greedy
  identity, `RequestCtx` parity, and shared Vulkan session** — fixed greedy
  verify identity (`prime` frontier split, `MTP_REPRIME_MAX_M = 8`, tight-margin
  `m = 1` re-verify, and MoE verify float-tier parity), propagated `RequestCtx`
  sampling overrides/penalties/logit bias/min-p/logprobs/`natural_stop` and
  deterministic `draft_rng`, removed `DenseSeamChat`'s duplicate `VulkanBackend`
  via cached `MtpHeadCache` with graceful alloc-refusal fallback and KV budget
  accounting, and added `hy_v4_flash` optional `nextn.*` trunk skip with named
  draft refusal.
- **Metal `MsaIndexer`, `MsaAttention`, `LightningIndexerCand`, `GatherI32`, and
  compressed `Attention` (`85/85` architectures on Metal)** — implemented all
  five remaining ops plus `MAX_HD = 512` single-simdgroup attention and raw
  `i32` device buffer helpers (`ensure_device_i32` / `read_i32`) in
  `infr-metal`, lifting the last Metal load refusals (`minimax-m3`,
  `deepseek41`, and `deepseek4` compressed layers) so all 85 registered
  architectures run on CPU, Vulkan, and Metal.
- **Metal MLA sinks/NoPE, index pooling, block-sparse `TopkMask`, `Ssmax`,
  `Kda`, and `AttnRes`** — implemented `sinks` and `theta == 0.0` (NoPE) on
  `Op::Mla`, `Op::IndexPool`, `Op::IndexPoolSelect`, `block_ratio` and
  `select_tail` on `Op::TopkMask`, `Op::Ssmax`, `Op::Kda`, and `Op::AttnRes` in
  `infr-metal`, lifting Metal load refusals for 10 more architectures
  (`mistral-large4`, `hy_v4`, `hy_v4_flash`, `qwen4exp`, `kimi-linear`,
  `bailingmoe3`, `glm5-next`, `zonos3`, `kimi-k3`, `kimi-k31`).
- **Specialized speculative drafters (`eagle3`, `dflash`, `gemma4-assistant`) in
  `SpecChat`** — added zero-overhead target multi-layer residual (`LayerTaps`)
  and shared-KV (`SharedKvTap`) tap extraction across CPU, Vulkan, and Metal,
  `DrafterCore::open_metal` and Metal drafter session entry points, and
  `Eagle3Drafter`, `DflashDrafter`, and `Gemma4AssistantDrafter` auto-dispatched
  in `SpecChat` and `infr-cli` with upfront compatibility validation and target
  embedding / LM-head inheritance.
- **Vulkan, Metal, and CPU kernel build and lint parity** — added `spirv-val`
  validation over every compiled Vulkan `.spv` module, static Metal MSL lints
  (`msl_shader_lint`: no `fast::` intrinsics, no unclamped `tanh`, no
  `#pragma clang fp`) plus explicit `compile_options()` fast-math opt-out in
  `infr-metal`, and thread-safe `SimdTierGuard` (`STATE: AtomicU8`) in
  `infr-core` eliminating parallel test races in `infr-cpu` and `cpu_emulation`.
- **Metal Gemma 3n, independent/gated Hyper-Connections, and `PleGate`** —
  implemented `gaussian_topk_f32`, `match_magnitude_f32`, `altup_predict_f32`,
  `hyper_mix_indep_f32`, `hyper_post_indep_f32`, `hyper_pre_gated_f32`,
  `hyper_post_gated_f32`, and `ple_gate_f32` in `infr-metal` (with decode replay
  admission), lifting the Metal load refusal for `gemma3n`.
- **Metal `Op::Mamba2` and `Op::Conv1dSilu` bias support** — implemented
  `mamba2_f32` (32-lane simdgroup kernel with `d_state <= 128` register fast
  path + streaming/host fallbacks) and `Conv1dSilu` optional bias in
  `infr-metal`, lifting Metal load refusals for 5 more architectures
  (`falcon-h1`, `granitehybrid`, `plamo2`, `nemotron_h`, `nemotron_h_moe`).
- **Metal bidirectional attention masks and sinks** — extended
  `attention_canvas*` in `infr-metal` with `AttnBidirParams` supporting
  `AttnMask::BidirectionalSwa`, `BidirectionalAlibi`, `BidirectionalLeftWindow`,
  and optional `sinks`, lifting Metal load refusals for 5 more architectures
  (`gemma-embedding`, `gemma-embedding2`, `modern-bert`, `jina-bert-v2`,
  `dflash`).
- **Draft-free prompt-lookup / n-gram speculative decoding (`--spec-ngram`)** —
  added `PromptLookupDrafter` (zero-VRAM rolling suffix index, longest-match
  with most-recent tie-break, supporting both greedy and unbiased stochastic
  rejection sampling) wired into `SpecChat` across CPU, Vulkan, and Metal via
  `spec.ngram`, `spec.ngram_min`, `spec.ngram_max`, `INFR_SPEC_NGRAM*`, and
  `--spec-ngram`.
- **Metal unary activations, `GeluErf`/`SwigluOai`/`Situ`, and F32
  `embed_gather`** — implemented
  `Op::{Silu, Gelu, GeluErf, ReluSquared, Xielu}`, `safe_tanh`, polynomial
  `infr_erf`, gated/MoE `GeluErf`/`SwigluOai`/ `Situ`, and `embed_gather_f32` in
  `infr-metal`, lifting Metal load refusals for 5 more architectures (`apertus`,
  `pockettts`, `jina-bert-v3`, `kokoro`, `nomic-bert-moe`).
- **Unified CPU, Vulkan, and Metal draft-model speculative decoding** —
  generalized speculative decoding into `SpecChat` (`SpecTarget` +
  `SpecDrafter` + `ModelDrafter` with adaptive `k` EMA) supporting both greedy
  and stochastic rejection sampling (`spec_accept_stochastic`), wired
  `--draft <PATH>` and `--spec-k <N>` into `infr run`, `infr serve`, and
  `infr launch`, and verified greedy token-identity on CPU and live Vulkan GPU.
- **Metal MoE routing, `SwigluClamp::PostAct`, `Op::MoeSharedExpertAdd`, and
  `Op::DeltaNet` `grouped_heads`** — implemented `Sigmoid`, `SqrtSoftplus`, and
  `SoftmaxWeight` gating, `norm_w: false`, `weight_before`, group-limited
  routing, ungated experts, LatentMoE `router_ne`, `PostAct` clamp, shared
  expert add, and grouped DeltaNet heads in `infr-metal`, lifting Metal load
  refusals for 12 more architectures (`deepseek2-ocr`, `cohere2moe`,
  `bailingmoe2`, `dots1`, `dots3note`, `minicpm5_moe`, `afmoe`, `mellum`,
  `lfm2moe`, `llada-moe`, `step35`, `qwen3next`).
- **Metal load support for 15 newly added architectures** — lifted Metal load
  refusals for `qwen2vl`, `paddleocr`, `qwen3vl`, `qwen3vlmoe`, `qwen3tts`,
  `hunyuan_vl`, `moshi`, `cohere2`, `lfm2`, `nomic-bert`, `llama-embed`,
  `dream`, `llada`, `eagle3`, and `gemma4-assistant` (whose emitted ops are
  already implemented in `infr-metal`), keeping expert-parallel and non-M0
  variants refused.
- **Vulkan `store_f16` deduplication memo** — extended `MmvMemo` with
  `MemoScratch::F16` and arena slot sharing so cooperative-matrix warp GEMMs
  reading the same activation tensor (such as Q/K/V and gate/up projections)
  record one `store_f16` cast instead of one per projection, verified
  bit-identical on Vulkan GPU.
- **Vulkan GPU support for `kokoro` phoneme encoder** — added `-DFMT_F32`
  (`embed_gather_f32`) to `embed_gather.comp` for arbitrary-width F32
  `position_embd.weight` tables, lifted the Vulkan load refusal (keeping Metal
  and expert-parallel refused), and verified live Vulkan-vs-CPU embedding parity
  (`cosine >= 0.999999980` on F32); all 85 registered architectures now run on
  CPU and Vulkan.
- **Vulkan GPU support for `zonos3` speech decoder** — added
  `MoeGating::SoftmaxWeight` (`gating == 3u`) to `moe_topk.comp`, wired it in
  `lower/moe.rs` and `paged_moe.rs`, lifted the Vulkan load refusal (keeping
  Metal and expert-parallel refused), and verified `seam_op_parity`
  (`1.5e-7`–`1.8e-7`) and live Vulkan-vs-CPU prefill and 4-step decode parity
  across F32 and Q8_0 models.
- **Kokoro phoneme encoder (`kokoro`) on CPU** — added the PL-BERT / ALBERT
  phoneme encoder backbone (bottleneck `n_embd_tok <= n_embd` embeddings with
  `token_embd_norm` + `token_embd_proj`, weight-tied `blk.0` layers, NoPE
  bidirectional attention, post-norm LayerNorms, and ungated `Op::Gelu` FFN),
  verified against `llama-debug` on CPU; non-CPU backends are explicitly refused
  pending GPU support.
- **Vulkan GPU support for `qwen3tts` and `hunyuan_vl` decoders** — lifted
  Vulkan load refusals (keeping Metal and expert-parallel refused) and added
  live Vulkan-vs-CPU prefill and multi-step decode parity tests (including
  `qwen3tts` smaller codec-head leading `-inf` padding and `hunyuan_vl`
  post-RoPE QK-norm + `rope.scaling.alpha` + fused QKV).
- **Speech decoder (`zonos3`) on CPU** — added `MoeGating::SoftmaxWeight`,
  SuperBPE `zonos3` pre-tokenizer regex, hybrid gated-DeltaNet + NORM-RoPE GQA
  attention (`attn_q_norm`, per-head sigmoid `attn_gate`), full cross-layer
  `Op::AttnRes` bank, leading dense SiLU + LatentMoE, and tied embeddings,
  verified against `llama-debug` on CPU; non-CPU backends are explicitly refused
  pending GPU support.
- **Speech & VLM decoders (`qwen3tts`, `hunyuan_vl`) on CPU** — added `qwen3tts`
  (`qwen3vl` lineage with smaller `output.weight` leading `-inf` padding and CLI
  sampling defaults) and `hunyuan_vl` (post-RoPE QK-norm, `rope.scaling.alpha`,
  optional M-RoPE `dimension_sections`, fused/split QKV, and tied embeddings),
  verified against `llama-debug` on CPU; non-CPU backends are explicitly refused
  pending GPU support.
- **Vulkan GPU support for `moshi` and `pockettts` speech decoders** — lifted
  Vulkan load refusals (keeping Metal and expert-parallel refused), sized
  `Op::Penalties` state buffers to `effective_output_vocab()` for truncated
  `moshi` vocabularies, and added live Vulkan-vs-CPU prefill and multi-step
  decode parity tests; all 81 registered architectures now run on CPU and
  Vulkan.
- **Vulkan GPU support for `qwen2vl`, `qwen3vl`, `qwen3vlmoe`, `paddleocr`, and
  `deepseek2-ocr` text decoders** — lifted Vulkan load refusals (keeping Metal
  and expert-parallel refused) and added live Vulkan-vs-CPU prefill and
  multi-step decode parity tests across all five architectures.
- **Speech decoders (`moshi`, `pockettts`) on CPU** — added `moshi` all-layer
  SWA, NORM RoPE, and truncated `output.weight` logits `-inf` padding plus
  `pockettts` mean-centered LayerNorm with learned biases, ungated `Op::Gelu`
  FFN, and tied embeddings, verified against `llama-debug` on CPU; non-CPU
  backends are explicitly refused pending GPU support.
- **VLM text decoders (`qwen3vl`, `qwen3vlmoe`) on CPU** — added IMRoPE
  `rope.dimension_sections` and `n_deepstack_layers` parsing, tied-embedding and
  per-layer `expert_feed_forward_length` array support, and CLI sampling
  defaults, verified against `llama-debug` on CPU; non-CPU backends are
  explicitly refused pending GPU support.
- **VLM / OCR text decoders (`qwen2vl`, `paddleocr`, `deepseek2-ocr`) on CPU** —
  added M-RoPE `rope.dimension_sections` parsing and unrotated-pair checks,
  `paddleocr` optional `attn_output.bias`, and `deepseek2-ocr` non-MLA MoE with
  leading dense layers and shared expert, verified against `llama-debug`
  (`6.18e-7`–`2.26e-6`, `qwen2vl` text-only bit-identical to `qwen2`); non-CPU
  backends are explicitly refused pending Stage 2 GPU support.
- **Vulkan GPU support for `eagle3`, `dflash`, and `gemma4-assistant` drafters**
  — added `AttnMask::BidirectionalLeftWindow` (`mask_type == 3u`) to Vulkan
  `-DBIDIR` attention (`attn_nc_fa` and `attn_kv`), generalized `DrafterCore`
  over `Arc<dyn Backend>` with `eagle3_vulkan_session`, `dflash_vulkan_session`,
  and `gemma4_assistant_vulkan_session`, lifted Vulkan load refusals (keeping
  Metal and expert-parallel refused), and verified `seam_op_parity` (`1.19e-7`)
  and synthetic Vulkan-vs-CPU parity; all 74 registered architectures now run on
  CPU and Vulkan.
- **Speculative drafters (`eagle3`, `dflash`, `gemma4-assistant`) on CPU** —
  added `DType::I64`, `AttnMask::BidirectionalLeftWindow`, metadata/tensor
  validation, and stateful CPU drafter sessions (`Eagle3CpuSession`,
  `DflashCpuSession`, `Gemma4AssistantCpuSession`) plus standalone bidirectional
  `dflash` logits verified against `llama-debug`; non-CPU backends are
  explicitly refused pending Stage 2 GPU support.
- **Vulkan GPU support for `dream`, `llada`, and `llada-moe` text diffusion** —
  wired on-device `Op::EmbedGather`, persistent `DenseVulkanSession` / `SeamKv`,
  `VulkanMaskedDiffusionSession`, and `TextDiffusionChat::new_vulkan` (used by
  `infr run` and `infr serve`), lifted Vulkan load refusals (keeping Metal and
  expert-parallel refused), and verified synthetic Vulkan-vs-CPU bidirectional
  logits and token-identical `masked_diffusion_generate` parity; all 71
  registered architectures now run on CPU and Vulkan.
- **Vulkan bidirectional/GELU shaders and GPU support for all 8 embedding
  encoders** — added single-body `gelu.comp` (`Op::Gelu` and `-DERF`
  `Op::GeluErf` with `-DQ8` fusion and binary32 Chebyshev `erf.glsl`),
  `-DGELU_ERF` in `silu_mul` / `silu_mul_fused`, `-DBIDIR` FlashAttention and
  scalar attention (`attn_nc_fa` / `attn_kv` + `alibi.glsl` for `Canvas`,
  `BidirectionalSwa`, and `BidirectionalAlibi`), static `OUT_F16` NEOX RoPE
  builds, and ungated `Gelu`/`GeluErf` MoE, lifting Vulkan load refusals for
  `nomic-bert`, `nomic-bert-moe`, `modern-bert`, `jina-bert-v2`, `jina-bert-v3`,
  `gemma-embedding`, `gemma-embedding2`, and `llama-embed`
  (`cosine >= 0.999999804` vs CPU; Metal and expert-parallel remain refused).
- **Text diffusion (`dream`, `llada`, `llada-moe`) on CPU** — added single-pass
  bidirectional `AttnMask::Canvas` forward, `CpuMaskedDiffusionSession`
  (timestep and block schedules, `Origin`/`Entropy`/`Margin`/`Random`/
  `Confidence` unmasking algorithms, shifted and unshifted logits, optional
  low-confidence remasking), `TextDiffusionChat` wired into `infr run` and
  `infr serve`, and CPU reference support for `dream`, `llada`, and `llada-moe`
  verified against `llama-debug` (`2.29e-6`–`2.77e-6`); non-CPU backends are
  explicitly refused pending Stage 2 GPU support.
- **ModernBERT (`modern-bert`) and JinaBERT (`jina-bert-v2`, `jina-bert-v3`) on
  CPU** — added pure-Rust IEEE-754 `erf`/`gelu_erf`, `Op::GeluErf`,
  `Activation::GeluErf`, `AttnMask::BidirectionalAlibi`, and CPU reference
  support for `modern-bert` (pre-norm biasless LayerNorm, alternating symmetric
  SWA, fused `GeluErf`/`Gelu`/`Silu` FFN), `jina-bert-v2` (bidirectional ALiBi
  NoPE, full-projection QK LayerNorm, `attn_norm_2`, split/fused/ungated FFN),
  and `jina-bert-v3` (post-norm NEOX RoPE ungated GELU), verified against
  `llama-embedding` (`3.8e-5`–`7.1e-5`, cosine `>= 0.999999933`); non-CPU
  backends are explicitly refused pending Stage 2 GPU shaders.
- **Gemma Embedding (`gemma-embedding`, `gemma-embedding2`) and `llama-embed` on
  CPU** — added `AttnMask::BidirectionalSwa` and CPU reference support for
  bidirectional `gemma3`/`gemma4`/`llama` embedding encoders (optional
  `dense_2`/`dense_3` projection heads, `gemma-embedding2` projection PLE
  without `per_layer_token_embd` + `layer_output_scale` + `output.weight`
  projection, `llama-embed` optional `attention.causal` / biases /
  `rope_freqs.weight`, and `Mean`/`Cls`/`Last` pooling + L2 normalization),
  verified against `llama-embedding` (`1.07e-7`–`1.10e-4`, cosine
  `>= 0.999999955`); non-CPU backends are explicitly refused pending Stage 2 GPU
  shaders.
- **Vulkan GPU support for `cohere2`, `cohere2moe`, `bailingmoe2`,
  `bailingmoe3`, `dots1`, `dots3note`, `minicpm5_moe`, `mellum`, and `afmoe`** —
  lifted Vulkan load refusals (keeping Metal and expert-parallel refused), fixed
  NoPE + QK-norm F32-to-F16 lowering (`Op::QkNorm` stays same-dtype with an
  explicit dtype-mismatch refusal guard in Vulkan), and verified synthetic
  Vulkan-vs-CPU parity across all nine architectures; all 60 decoder
  architectures now run on Vulkan.
- **Nomic Embed (`nomic-bert`, `nomic-bert-moe`) on CPU** — added `Op::Gelu`,
  single-pass bidirectional embedding evaluation (`Mean`/`Cls`/`Last` pooling
  and L2 normalization, no KV prefix reuse, text generation refused), and CPU
  reference support for `nomic-bert` and `nomic-bert-moe` (optional
  `token_types.weight`, `token_embd_norm`, bidirectional `AttnMask::Canvas` +
  NEOX RoPE, post-attention/post-FFN `LayerNorm`, dense SwiGLU or GELU/ungated
  softmax MoE), verified against `llama-embedding` (`<= 6.34e-5`, cosine
  `>= 0.999999958`); non-CPU backends are explicitly refused pending Stage 2 GPU
  shaders.
- **Vulkan `gemma3n` shaders and Google Gemma 3n GPU support** — added coalesced
  `vec4` Vulkan shaders for `Op::GaussianTopk`, `Op::MatchMagnitude`, and
  `Op::AltupPredict` (with `wave64` subgroup reductions, in-place
  `controlBarrier` safety, register-cached `n_altup == 4` fast path, and
  bit-identical record-once decode replay), lifted the `gemma3n` Vulkan load
  refusal (keeping Metal and expert-parallel refused), and verified
  `seam_op_parity` and synthetic 12L/25L Vulkan-vs-CPU parity.
- **Vulkan `Op::Xielu` shaders and Swiss AI `apertus` GPU support** — added
  single-body `xielu.comp` (`xielu` and fused `-DQ8` `xielu_q8` with record-once
  decode replay and zero standalone `quant_q8` after `xielu`), lifted the
  `apertus` Vulkan load refusal (keeping Metal and expert-parallel refused), and
  verified `seam_op_parity` and synthetic Vulkan-vs-CPU parity across
  split/fused+bias F32 and Q8_0 models.
- **Vulkan GPU support for `lfm2`, `lfm2moe`, `falcon-h1`, `granitehybrid`, and
  `plamo2`** — lifted Vulkan load refusals (keeping Metal and expert-parallel
  refused), enabled load-time NEOX-to-NORM QK/norm weight permutation for
  `plamo2` so it runs on Vulkan's f16-out and record-once decode-replay RoPE
  kernels, and verified synthetic Vulkan-vs-CPU parity across prefill, 4-step
  decode, chunking, and F32/Q8_0 weights.
- **Google Gemma 3n (`gemma3n`) on CPU** — added `Op::GaussianTopk`,
  `Op::MatchMagnitude`, `Op::AltupPredict`, and CPU reference support for
  `gemma3n` (AltUp 4-stream widening/predict/correct/unembed, LAUREL low-rank
  residual, per-layer token/model input embeddings on inactive streams,
  leading-layer Gaussian top-k FFN sparsity, SWA pattern 5 with dual-RoPE and
  weightless per-head V-norm, KV sharing past layer 20, and final logit softcap
  `30.0`), verified against `llama.cpp` synthetic fixtures; non-CPU backends are
  explicitly refused pending Stage 2 GPU shaders.
- **Swiss AI Apertus (`apertus`) on CPU** — added `Op::Xielu` and CPU reference
  support for `apertus` (scalar or per-layer `xielu.{alpha_n,alpha_p,beta,eps}`,
  per-head pre-RoPE Q/K RMSNorm + full-head NEOX RoPE, optional
  `rope_freqs.weight`, fused/split QKV with optional Q/K/V and `attn_output`
  biases, ungated xIELU FFN, and required `output.weight`), verified against
  `llama.cpp` (`<= 5.96e-7`); non-CPU backends are explicitly refused pending
  Stage 2 GPU shaders.
- **RedNote Dots3Note (`dots3note`) on CPU** — added CPU reference support for
  absorbed MLA with per-layer SWA MLA geometry (`kv_lora_rank_swa`,
  `key_length_mla_swa`, `value_length_mla_swa`, `rope.freq_base_swa`), per-layer
  `head_count`, pre-RoPE RMSNorm `attn_k_norm`, head-wise sigmoid `attn_gate`,
  DSA lightning indexer on full-attention layers, leading dense + routed MoE
  (`exp_probs_b.bias`) + ungated shared expert, optional tied `output.weight`,
  and skipped NextN blocks, verified against `llama.cpp` (`<= 1.64e-6`); non-CPU
  backends are explicitly refused pending GPU verification.
- **BailingMoe3 (`bailingmoe3`) on CPU** — added CPU reference support for
  hybrid KDA recurrent layers (full-rank `ssm_f_a`/`ssm_g_a`, `kda.safe_gate`,
  negative `kda.gate_lower_bound`) interleaved with NORM-RoPE / M-RoPE absorbed
  MLA layers (optional `q_lora_rank`, head-wise `attn_gate`), dense lead +
  routed MoE (`exp_probs_b.bias`) + ungated shared expert, optional tied
  `output.weight`, and skipped NextN blocks, verified against `llama.cpp`
  (`<= 9.18e-6`); non-CPU backends are explicitly refused pending GPU
  verification.
- **JetBrains Mellum (`mellum`) on CPU** — added CPU reference support for
  `mellum` (per-head pre-RoPE Q/K RMSNorm + full-head NEOX RoPE, optional
  `dense_first = false` SWA with `rope.freq_base_swa`, fused/split QKV with
  optional biases, routed MoE with default softmax gating and
  `expert_weights_norm = true`, skipped trailing NextN blocks, and `mellum2`
  tokenizer pre-type), verified against `llama.cpp` (`<= 4.77e-7`); non-CPU
  backends are explicitly refused pending GPU verification.
- **MiniCPM5 MoE & AFMoE (CPU)** — added CPU reference support for OpenBMB
  `minicpm5_moe` and Arcee `afmoe` MoE decoders (elementwise sigmoid
  `attn_gate`, NEOX RoPE, `sqrt(n_embd)` embedding scaling + SWA/NoPE + pre-RoPE
  QK RMSNorm + sandwich norms on `afmoe`, dense lead + routed MoE with
  `exp_probs_b.bias`, default-sigmoid gating, ungated shared SwiGLU expert,
  optional tied `output.weight`, and `minicpm5`/`afmoe` tokenizer pre-types),
  verified against `llama.cpp` (`<= 2.86e-6`); non-CPU backends are explicitly
  refused pending GPU verification.
- **BailingMoE2 & Dots1 (CPU)** — added CPU reference support for Ant Group
  `bailingmoe2` and RedNote `dots1` MoE decoders (per-head pre-RoPE QK RMSNorm
  - NEOX RoPE, fused/split QKV, routed MoE with optional `exp_probs_b.bias` and
    ungated shared expert, skipped NextN blocks on `bailingmoe2`, and
    `bailingmoe`/`bailingmoe2`/`llada-moe` tokenizer pre-types), verified
    against `llama.cpp` (`<= 1.07e-6`); non-CPU backends are explicitly refused
    pending GPU verification.
- **Cohere2 & Cohere2-MoE (CPU)** — added CPU reference support for `cohere2`
  and `cohere2moe` (parallel attention + SwiGLU FFN sharing `attn_norm`,
  LayerNorm/RMSNorm modes, per-layer SWA + NoPE patterns, multiplied
  `logit_scale`, routed MoE with `0.5 * (moe + shared_expert)` averaging, and
  `"command-r"` / `"tiny_aya"` / `"cohere2moe"` tokenizer pre-types), verified
  against `llama.cpp` (`<= 2.38e-6`); non-CPU backends are explicitly refused
  pending GPU verification.
- **PLaMo-2 (CPU)** — added CPU reference support for Preferred Networks
  `plamo2` interleaved Mamba-2 + NEOX-RoPE GQA models (per-head interleaved
  `(z, x)` `ssm_in`, RMS-normed `B`/`C`/`dt`, per-head QK RMSNorm, bare sandwich
  norms, disk-fused `ffn_up.weight` SwiGLU FFN, optional tied `output.weight`),
  verified against `llama.cpp` (`<= 1.01e-5`); non-CPU backends are explicitly
  refused pending GPU verification.
- **Granite Hybrid (CPU)** — added CPU reference support for IBM `granitehybrid`
  interleaved Mamba-2 + NORM-RoPE GQA models (RoPE/NoPE toggle, optional Granite
  embedding/residual/attention/logit scales, optional attention/FFN biases,
  dense and MoE FFN with optional ungated experts and shared expert), verified
  against `llama.cpp` (`<= 5.36e-7`); non-CPU backends are explicitly refused
  pending GPU verification.
- **Falcon-H1 (CPU)** — added CPU reference support for TII `falcon-h1` parallel
  Mamba-2 + NEOX-RoPE GQA hybrid models (`MixerW::AttnMamba2`, bare
  `blk.{i}.ffn_norm`, optional `ssm_norm.weight`/QKV/FFN biases), verified
  against `llama.cpp` (`<= 2.38e-6`); non-CPU backends are explicitly refused
  pending GPU verification.
- **Vulkan paged MoE parity** — wired `Activation::SwigluOai` and router/expert
  biases into paged MoE layers (unblocking paged `gpt-oss` models on
  smaller-VRAM GPUs), added planar `Q8_0` KV row-range snapshot/rollback support
  to `moe.paged_decode_handoff`, and added `-DPAGED` multi-row (`rows > 1`) int8
  `dp4a` id-GEMV (`native_mmv_idm_*_paged` across all 7 formats) with
  `fuses_act_q8`.
- **LFM2 & LFM2-MoE (CPU)** — added CPU reference support for Liquid AI `lfm2`
  and `lfm2moe` hybrid short-convolution/GQA models (`token_embd_norm.weight`,
  optional uniform SWA on `lfm2`, and routed MoE with `exp_probs_b.bias` on
  `lfm2moe`), verified against `llama.cpp` (`<= 2.38e-6`); non-CPU backends are
  explicitly refused pending GPU verification.
- **Vulkan shallow SWA prefill fix and 7-architecture GPU parity** — restricted
  `split_k_fixed_chunk` in `attention/route.rs` to `nonfa_too_big || span > 512`
  so shallow `cap_short`/`ring_past` SWA prefills stay on `SplitK` instead of
  dropping to scalar `attn_kv`, and verified Vulkan-vs-CPU parity for
  `hunyuan-dense`, `hunyuan-moe`, `hy_v3`, `seed_oss`, `mimo2` (zero `attn_kv`
  fallback + bit-identical decode replay), `minimax-m2`, and `glm-dsa`.
- **Vulkan `hy_v4_flash` GPU support** — lifted the final Vulkan load refusal
  and fixed `HyV4FlashKpool` `pool_pos` uniform RoPE stride, verifying synthetic
  Vulkan-vs-CPU parity across tail, non-tail, IMROPE, and Q8_0 (`<= 2.55e-4` F32
  / `7.02e-5` Q8_0); all 44 supported architectures now run on Vulkan (Metal and
  expert-parallel remain refused for newly added models).
- **Vulkan `qwen4exp` and `deepseek41` GPU support + strided RoPE** — lifted
  Vulkan load refusals and verified synthetic Vulkan-vs-CPU parity for
  `qwen4exp` (including QSA past block boundaries and PLE) and `deepseek41`
  (single-pass mHC, shared KV/indexer, `LightningIndexerCand`, Engram PLE),
  fixing strided `pos_stride` in `rope.comp` / `qk_norm_rope.comp`, Engram
  `f32_wide` weights, QSA `QkNormRope` dtype alignment, and `deepseek41` Q8_0
  batched prefill; Metal and expert-parallel remain refused.
- **Vulkan `Activation::Situ`, `Op::AttnRes`, and `kimi-k3` / `kimi-k31` GPU
  support** — added `-DSITU` (with `-DQ8` fusion) to `silu_mul*` across dense,
  LatentMoE, and paged MoE paths, added single-pass `attn_res` with
  bit-identical decode replay, and lifted the `kimi-k3` / `kimi-k31` Vulkan load
  refusals (`<= 3.83e-5` F32 / `<= 1.58e-4` Q8_0 vs CPU); Metal and
  expert-parallel remain refused.
- **Vulkan `hy_v4`, `kimi-linear`, and `glm5-next` GPU support** — lifted Vulkan
  load refusals and verified synthetic Vulkan-vs-CPU parity (F32 & Q8_0
  prefill + 4-step decode) for `hy_v4` (`<= 3.02e-5`), `kimi-linear`
  (`<= 3.11e-4`), and `glm5-next` (`<= 2.99e-5`); Metal and expert-parallel
  remain refused.
- **Vulkan `Op::IndexPool` and `Op::IndexPoolSelect` shaders** — added 0-LDS
  packed `[value | gate]` F16 `index_pool` (`<= 5.96e-7` vs CPU) and
  subgroup-parallel `index_pool_select` / `index_pool_select_tail` shaders
  (exact bit-for-bit parity vs CPU).
- **Vulkan `Op::MsaIndexer`, `Op::MsaAttention`, dense `SwigluOai`, and
  `minimax-m3` GPU support** — added subgroup-parallel `msa_indexer` /
  `msa_indexer_q16` and tiled online-softmax `msa_attention` shaders, wired
  dense `Activation::SwigluOai` (with `-DQ8` fusion), and lifted the
  `minimax-m3` Vulkan load refusal with synthetic Vulkan-vs-CPU parity
  (`<= 4.38e-4`, exact greedy decode); Metal and expert-parallel remain refused.
- **Vulkan `Op::Mamba2`, `Op::ReluSquared`, biased `Op::Conv1dSilu`,
  Latent/Ungated ReLU² MoE, and `nemotron_h` / `nemotron_h_moe` GPU support** —
  added `-DBIAS` to `conv1d_silu*`, coalesced `relu_squared` /
  `relu_squared_q8`, 0-LDS `mamba2_d128` + general `mamba2`, and Latent/Ungated
  ReLU² support across small-M, batched, and paged MoE with bit-identical decode
  replay, lifting the `nemotron_h` / `nemotron_h_moe` Vulkan load refusals;
  Metal and expert-parallel remain refused.
- **Vulkan `Op::Kda` shaders with decode replay** — added 0-LDS
  register-resident `kda_decode` / `kda_seq`, sub-32 KB LDS `kda_chunked`,
  `kda_gates_seq`, and general `kda` shaders (contiguous and strided, unbounded
  and `gate_lower_bound`, `1/sqrt(kd)` post-scale) verified within `1.19e-7` vs
  CPU with bit-identical record-once decode replay.
- **Vulkan `Op::Mla` sinks/NoPE and fast-kernel `Op::Attention` sinks with
  decode replay** — extended `mla.comp` (`mla_sg*` and scalar `mla*`) with
  `-DSINKS` and `-DNO_ROPE` (`<= 1.49e-7` vs CPU), and folded `Op::Attention`
  sinks into `attn_combine`, `attn_flash_combine`, `attn_softmax`, `attn_nc_fa`,
  and `attn_kv` so `mimo2` and `gpt-oss` stay on fast tiers and record-once
  `_dyn` decode replay bit-identically with zero scalar fallback.
- **Vulkan block-sparse `Op::TopkMask`, `Op::LightningIndexerCand`, and paged
  MoE hash routing** — extended `topk_mask` and fused `lightning_indexer_mask`
  with `block_ratio > 1` and `select_tail`, added two-stage
  `lightning_indexer_cand_dst` / `lightning_indexer_cand_src` shaders (exact
  bit-for-bit parity vs CPU), and wired `expert_ids` hash routing in paged MoE.
- **Vulkan `Op::Silu`, `Op::PleGate`, and hyper-connection shaders** — added
  coalesced `vec4` / subgroup-reduced Vulkan shaders (`silu`, `ple_gate` across
  all `(copysign, hc_scale, valid)` flags, `hyper_pre_gated`,
  `hyper_post_indep`, `hyper_post_gated`, and `hyper_mix_indep`) with
  `dispatch_wide` 2-D grid splitting and bit-identical decode replay, verified
  against CPU (`<= 2.38e-7`).
- **Vulkan grouped-head `Op::DeltaNet` shaders and `qwen3next` GPU support** —
  added `-DGROUPED_HEADS` (`h / (nv / nk)`) variants across all 10 Vulkan
  DeltaNet tiers (`deltanet`, `deltanet_decode`, `deltanet_chunked`,
  `deltanet_scan`, `deltanet_seq` × packed/strided) via `deltanet_head.glsl`,
  lifting the `qwen3next` Vulkan load refusal with synthetic Vulkan-vs-CPU
  parity (`<= 9.21e-5`) and bit-identical decode replay; Metal and
  expert-parallel remain refused.
- **Vulkan `Op::Ssmax` shader and `mistral-large4` GPU support** — added
  vectorized `ssmax` and `-DUSE_PARAMS` `ssmax_dyn` Vulkan shaders (with
  in-place safety, `dispatch_wide` indexing, and bit-identical decode replay),
  lifting the `mistral-large4` Vulkan load refusal with synthetic Vulkan-vs-CPU
  parity (`<= 8.94e-7` across uniform and mixed NoPE / shared-KV /
  shared-indexer configs); Metal and expert-parallel remain refused.
- **Vulkan `SwigluClamp::PostAct` shaders and `step35` GPU support** — added
  `-DPOST_ACT_CLAMP` variants to `silu_mul` and `silu_mul_fused` (preserving
  in-register `-DQ8` activation quantization fusion and decode-replay
  eligibility) across dense, small-M, batched, paged, and multi-device MoE
  paths, lifting the `step35` Vulkan load refusal with synthetic Vulkan-vs-CPU
  parity and bit-identical decode replay; Metal remains refused until Metal
  supports `PostAct`.
- **Moonshot Kimi-K3 and Kimi-K3.1 (`kimi-k3`, `kimi-k31`) CPU & synthetic
  support** — registered `kimi-k3` and `kimi-k31` in `infr-llama` with
  `Activation::Situ`, `Op::AttnRes` cross-layer residual attention, single-gate
  `ssm_g` / `kda.gate_lower_bound` KDA, NoPE gated MLA, LatentMoE with
  `ffn_routed_{down,norm,up}`, and K3.1 unroped `attention.indexer.types`
  full/shared DSA indexer. Synthetic CPU logits match `llama.cpp` within
  `2.00e-5` (`kimi-k3`) and `7.90e-7` (`kimi-k31`), with `Q8_0` chunked
  bit-identity and 13 planted ablations; non-CPU backends refuse both arches
  until GPU kernels land.
- **Z.ai GLM-5.3-Flash / GLM-5.4 (`glm5-next`) CPU & synthetic support** —
  registered `glm5-next` in `infr-llama` with KDA (`kda.gate_lower_bound`, 1-D
  `ssm_a`), nope-only absorbed MLA, Sinkhorn hyper-connections with mean head
  collapse, `kpool` pooled-key DSA indexers (`full`/`shared` mask reuse, raw
  key/gate tail rings, APE + `Op::CompressPool`,
  `Op::TopkMask { select_tail }`), leading dense FFN, pre-SiLU clamped sigmoid
  MoE (`swiglu_clamp_exp` / `swiglu_clamp_shexp`) + ungated shared expert, and
  skipped NextN blocks. Synthetic CPU logits match `llama.cpp` within `2.32e-6`
  (`select_tail=true`) and `6.81e-4` (`select_tail=false`), with `Q8_0` chunked
  bit-identity and 12 planted ablations; non-CPU backends refuse `glm5-next`
  until GPU kernels land.
- **Tencent Hy4-Flash (`hy_v4_flash`, Hy4-Flash / Hy4.1-Flash) CPU & synthetic
  support** — registered `hy_v4_flash` in `infr-llama` with hybrid SWA + pooled
  sparse MLA (`Op::IndexPool` / `Op::IndexPoolSelect` packed `[value | gate]`
  indexer cache with per-channel softmax and optional tail cells), per-layer
  head counts, sandwich norms (`post_attention_norm`, `post_ffw_norm`),
  independent hyper-connections, LatentMoE (`ffn_routed_down`/`ffn_routed_up`
  with full-width router), optional IMROPE `rope.dimension_sections`, and Engram
  PLE n-gram lookup (`engram_lookup_norm`, `engram_kv_b`, `engram_pre_gamma`,
  `engram_hc_scale` via `Op::PleGate`). Synthetic CPU logits match `llama.cpp`
  within `5.01e-6`; non-CPU backends refuse `hy_v4_flash` and the new ops until
  GPU kernels land.
- **MiniMax M3 (`minimax-m3`) CPU & synthetic support** — registered
  `minimax-m3` in `infr-llama` with `Op::MsaIndexer` and `Op::MsaAttention`
  (MiniMax Sparse Attention: dedicated non-ring indexer K cache, block
  max-pooling with local-block forcing, and per-KV-head sparse GQA), per-head
  pre-RoPE QK-norm, partial NEOX RoPE, and `swigluoai` leading-dense plus
  routed/shared-expert MoE; synthetic CPU logits match `llama.cpp` within
  `3.81e-6`, while non-CPU backends explicitly refuse `minimax-m3` and the MSA
  ops until GPU kernels land.
- **Moonshot Kimi-Linear (`kimi-linear`, Kimi-Linear-48B-A3B) CPU & synthetic
  support** — registered `kimi-linear` in `infr-llama` with `Op::Kda`
  (per-key-dimension decay and optional `gate_lower_bound`), unroped `Op::Mla`
  (`theta == 0.0`), and shared-expert MoE; synthetic CPU logits match
  `llama.cpp` within `4.05e-6`, while non-CPU backends refuse `kimi-linear`,
  `Op::Kda`, and unroped `Op::Mla` until GPU kernels land.
- **NVIDIA Nemotron-H & Nemotron-3 (`nemotron_h`, `nemotron_h_moe`) CPU &
  synthetic support** — registered `nemotron_h` and `nemotron_h_moe` in
  `infr-llama` with `Op::Mamba2`, `Op::ReluSquared`, optional `Op::Conv1dSilu`
  bias, `Op::MoeFfn` `ungated` / `router_ne` support, heterogeneous Mamba-2 /
  NoPE GQA / ReLU² dense FFN & latent sigmoid MoE + shared-expert layers, and
  skipped inline NextN blocks; synthetic CPU logits match `llama.cpp` within
  `2.15e-6`, while non-CPU backends refuse both arches and the new ops until GPU
  kernels land.
- **Mistral Large 4 (`mistral-large4`) CPU & synthetic support** — registered
  `mistral-large4` in `infr-llama` with `Op::Ssmax` (`s * ln(pos + 1) + b` on
  attention and indexer queries before ReLU), `LayerNorm` indexer queries with
  NORM RoPE, mixed RoPE/NoPE layers (`attention.rope_pattern` with zero-padded
  NoPE tails), cross-layer MLA KV sharing (`attention.kv_source_map`), shared
  indexer layers (`attention.indexer.types`), learned `rope_freqs.weight`
  combined with YaRN and raw `yarn_log_multiplier`, plain
  `1/sqrt(key_length_mla)` score scale, and `final_logit_softcapping`. Synthetic
  CPU logits match `llama.cpp` within `1.21e-6` across uniform and mixed
  configs; non-CPU backends refuse `mistral-large4` and `Op::Ssmax` until GPU
  kernels land.
- **DeepSeek-V4.1 (`deepseek41`, V4.1 / V4.1-Flash) CPU & synthetic support** —
  registered `deepseek41` in `infr-llama` with single-pass mHC (omitting
  `output_hc_*`), shared KV/indexer source layers (`compress_ratios` 0/1/2),
  two-stage candidate-block indexer selection (`Op::LightningIndexerCand`), and
  Engram PLE n-gram hash modules (`Op::PleGate { copysign: true }`). Synthetic
  CPU logits match `llama.cpp` within `6.32e-6` at 1, 4, and 15 tokens; non-CPU
  backends refuse `deepseek41` at load until GPU kernels are wired.
- **Tencent Hy4 (`hy_v4`) CPU & synthetic support** — registered `hy_v4` in
  `infr-llama` with comb-free iHC ops (`Op::HyperConnectMixIndep`,
  `Op::HyperConnectPostIndep`), absorbed NORM-RoPE MLA with `attn_sinks`
  (`Op::Mla { sinks }`) and elementwise sigmoid `attn_gate`, optional DSA
  lightning indexer (`full`/`shared` layer mask reuse and LayerNorm `k_norm`),
  leading dense blocks, and shared-expert MoE with pre-SiLU `swiglu_clamp_exp`.
  Synthetic CPU logits match `llama.cpp` within `2.4e-6` across DSA and no-DSA
  configs; GPU backends refuse `hy_v4` and the new ops until GPU kernels land.
- **Z.ai GLM-5 / GLM-5.2 (`glm-dsa`) CPU & synthetic support** — registered
  `glm-dsa` in `infr-llama` with absorbed MLA (mandatory `q_lora_rank`),
  NORM-RoPE DeepSeek Sparse Attention (DSA) lightning indexer
  (`f_norm_eps = 0.0`, `attention.indexer.types` supporting both full-indexer
  every layer and shared-indexer layers that reuse the preceding full layer's
  top-k mask), leading dense SiLU blocks, default-sigmoid MoE with optional
  `exp_probs_b.bias` and ungated shared expert, optional `output.weight`
  fallback, and skipped trailing NextN blocks. Synthetic CPU logits for both
  full and shared configs match `llama.cpp` within `1.49e-6` max abs diff (with
  prompt length exceeding `indexer_top_k`); GPU and real-file checks remain
  open.
- **Qwen3-Next (`qwen3next`, Qwen3-Next-80B-A3B) CPU & synthetic support** —
  registered `qwen3next` with grouped-head DeltaNet (`Op::DeltaNet`
  `grouped_heads` broadcast `h / (n_vhead / n_khead)`), grouped `ssm_ba`
  de-interleaving, modern `attn_qkv`+`attn_gate` and legacy `ssm_in` loading,
  Q-gated full attention with partial NEOX RoPE, `post_attention_norm`,
  softmax-gated MoE (split or fused `ffn_gate_up_exps`) with sigmoid-gated
  shared expert, tied `output.weight` fallback, and skipped inline NextN/MTP
  blocks; synthetic CPU logits match `llama.cpp` within `1.71e-6` at 1 token
  (`1.67e-6` at 7 tokens), while GPU `grouped_heads` DeltaNet kernels and
  real-file checks remain open.
- **StepFun Step-3.5-Flash (`step35`) CPU & synthetic support** — registered
  `step35` in `infr-llama` with per-layer SWA/full attention, per-layer query
  and KV head counts, per-layer partial NEOX RoPE (with `rope_freqs.weight` on
  full layers), optional per-head Q/K RMSNorm, head-wise sigmoid attention
  output gate (`attn_gate` via `Op::HeadGate`), post-SiLU SwiGLU clamps
  (`SwigluClamp::PostAct` for `swiglu_clamp_exp`/`swiglu_clamp_shexp`), dense
  lead + sigmoid MoE with optional `exp_probs_b.bias` and ungated shared expert,
  and skipped inline NextN blocks; synthetic CPU logits match `llama.cpp` within
  `1.2e-5` at 1 and 7 tokens, while GPU and real-file checks remain open.
- **Xiaomi MiMo-V2 (`mimo2`) CPU & synthetic support** — registered `mimo2` in
  `infr-llama` with alternating SWA/full GQA attention, per-layer KV head
  counts, dual SWA/full RoPE bases, partial NEOX RoPE (supporting both fused
  `attn_qkv.weight` and split `attn_q/k/v.weight` per layer), optional per-layer
  `attn_sinks.weight`, `attention.value_scale`, dense and sigmoid-routed MoE
  (`exp_probs_b.bias`), and skipped inline NextN blocks. Synthetic CPU logits
  match `llama.cpp` at 1 and 11 tokens (`<= 1.55e-6` max abs diff); GPU and
  real-file checks remain open.
- **Tencent Hy3 / Hy-MT3 (`hy_v3`) CPU & synthetic support** — GQA attention
  with pre-RoPE per-head Q/K RMSNorm (`Op::QkNormRope`) and NEOX RoPE, optional
  leading dense SiLU FFN layers, routed MoE with default-sigmoid gating,
  `exp_probs_b` selection bias, fused `ffn_gate_up_exps` or split expert banks,
  optional ungated shared SiLU FFN, `output.weight` fallback, and skipped inline
  NextN/MTP blocks; synthetic CPU logits match `llama.cpp` within `2.35e-6` at 7
  tokens (`1.19e-6` at 1 token), while real-file, CPU golden, and GPU checks
  remain open.
- **Qwen4 (`qwen4exp`, Qwen4-35B-A3B / Qwen3.8-Flash-Next) CPU & synthetic
  support** — registered `qwen4exp` with merged/split tensor loading
  (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`, `ffn_gate_up_exps`),
  gated hyper-connections (`Op::HyperConnectPreGated`,
  `Op::HyperConnectPostGated`, `Op::Silu`), sigmoid GDN output gate, gated full
  attention, MoE + shared expert, per-layer n-gram embeddings (PLE: host-side
  quantized hash gather, `Op::PleGate`, and dilated depthwise causal
  `ple_conv1d` with dedicated recurrent state), and QSA block-sparse lightning
  indexer (per-layer pooled indexer cache + raw-key tail ring, mean pooling +
  `index_k_norm` + RoPE, and `Op::TopkMask` block-to-token expansion, lifting
  the 2,051-token CPU cap). Synthetic CPU logits match `llama.cpp` across base,
  PLE, and QSA fixtures; GPU backends and real-file checks remain open.
- **Tencent Hunyuan (`hunyuan-dense` and `hunyuan-moe`) CPU & synthetic
  support** — registered `hunyuan-dense` and `hunyuan-moe` (Hunyuan-A13B) on the
  CPU with post-RoPE per-head Q/K RMSNorm, NEOX RoPE (including optional
  `rope.scaling.alpha` base scaling), and softmax top-k MoE summed with an
  ungated shared SwiGLU FFN; synthetic CPU logits match `llama.cpp` to
  `1.19e-6`–`2.26e-6` (GPU and real-file checks remain open).
- **OpenAI-compatible embeddings endpoint (`POST /v1/embeddings`)** in
  `infr serve`
  ([`docs/server.md`](https://github.com/kryptic-sh/infr/blob/main/docs/server.md#v1embeddings)):
  supports string, string-array, token-ID-array, and batch token-ID inputs,
  `"float"` and packed little-endian `"base64"` encodings, Matryoshka
  `dimensions` truncation with L2 re-normalization, and per-model
  `<arch>.pooling_type` (`mean`, `cls`, `last`, defaulting to `last` on causal
  decoders) without evaluating the LM head.
- **ByteDance Seed-OSS (`seed_oss`) CPU & synthetic support** — registered
  `seed_oss` in `infr-llama` as a dense GQA transformer with NEOX RoPE (via
  load-time Q/K row permutation), `post_attention_norm` RMSNorm as the pre-FFN
  norm, SiLU SwiGLU FFN, optional Q/K/V biases, and optional `output.weight`
  fallback to `token_embd.weight`. Synthetic CPU logits match `llama.cpp` at 1
  and 7 tokens (`<= 9.54e-7` max abs diff); GPU and real-file checks remain
  open.
- **Session-affinity KV slot preference (`--parallel`)** — `infr serve` hashes
  `prompt_cache_key` (on `/v1/chat/completions` and `/v1/responses`),
  `metadata.user_id` (on `/v1/messages`), or `x-session-id` / `session_id` HTTP
  headers (body fields taking precedence) into a soft session hint
  (`RequestCtx::with_session`, `GenParams::session`). Within the same tenant,
  `infr-llama`'s slot selector breaks equal-prefix ties by session affinity and
  recycles slots empty → same session → unowned → LRU owned, keeping unkeyed
  side requests from evicting an active session's warm prefix slot while
  preserving cross-slot prefix sharing.
- **MiniMax M2 (`minimax-m2`) CPU & synthetic support** — registered
  `minimax-m2` in `infr-llama`, added full-projection QK-norm (`Op::RmsNorm`
  over flat Q/K before head reshape and partial NEOX RoPE via load-time Q/K/norm
  row permutation), routed-only MoE with required `exp_probs_b.bias` and
  `expert_gating_func` selection, EOG marker verification (`[e~[`), and
  synthetic CPU logit parity against `llama.cpp` (`8.94e-7` max abs diff) and an
  analytical reference (`2.15e-6`). GPU checks and real-file verification remain
  open.
- **`kimi-k2` pre-tokenizer (`Kimi-K2` / `Kimi-K2.5`)** mapped in
  `BPE_PRE_TYPES` (`KIMI_K2_PRE_RE`) without a GPT-2 fallback warning, matching
  llama.cpp's `unicode_regex_split_custom_kimi_k2` splits (including Han-block
  exclusion, non-case-split non-Han letter runs, trailing contractions, and
  optional `tokenizer.ggml.merges` when loading `kimi-k2` GGUFs) and verified
  against `llama.cpp`'s EOG markers (`<|im_end|>`, `[EOT]`, `[EOS]`). No real
  Kimi-K2 / Kimi-K2.5 GGUF was available locally to check token IDs end-to-end.
- **`mistral3`** (Ministral 3, Mistral Small 3.1/3.2, Devstral Small) loads:
  YaRN with its log multiplier and every `rope.scaling` knob llama.cpp reads for
  it, `rope_freqs.weight`, optional `attn_output.bias`, and the query
  temperature past the original context (`attention.temperature_scale`). Checked
  on the CPU against llama.cpp on synthetic files and on Ministral 3 3B Instruct
  `Q4_K_M`, and the synthetic and real-file Vulkan seam tests pass on an RX 7900
  XTX; the tolerance gate, GPU serve, `infr compare` and speed figures are still
  open, and no Mistral Small or Devstral file has been run. llama.cpp's
  converter writes the YaRN and temperature keys only where the checkpoint's
  config has them, so a Mistral Small or Devstral file may be `mistral3` without
  them, or `llama`. MoE, Voxtral realtime, MLP-bias and non-causal files
  (`attention.causal = false`, Nemotron Embed) are refused, and so is a model
  with an attention temperature under `INFR_TENSOR_PARALLEL`.
- **`infr launch <claude|codex|hrdr|opencode> <model>`** starts `infr serve` on
  a free loopback port (`--port` names one) and opens the chosen coding harness
  pointed at it. It serves two slots by default (`--slots`, or
  `--parallel`/`--np`/`-n`; `--slots 1` is honoured with a warning), configures
  the harness for the bound endpoint, API key, served model and slot context
  (Claude Code's `ANTHROPIC_*` / `CLAUDE_CODE_*` environment, Codex's `-c`
  Responses overrides and `OPENAI_API_KEY`, `hrdr`'s `[providers.local]` overlay
  and `HRDR_MODEL`, or `opencode`'s `OPENCODE_CONFIG_CONTENT` and
  `-m infr/<model>`), passes anything after `--` to the harness, and stops the
  server and exits with the child's status when it exits. `--bin <PATH>` (or
  `INFR_LAUNCH_BIN`) selects the binary
  ([`docs/server.md`](https://github.com/kryptic-sh/infr/blob/main/docs/server.md#launching-a-coding-harness)).
- **`infr_server::serve_listener_with_shutdown`** serves on an already-bound
  listener until a caller-supplied future resolves or the process shutdown latch
  is set, draining in-flight requests first.
- **OpenAI Responses API (`POST /v1/responses`, plain and streamed) and
  token-counting routes (`POST /v1/responses/input_tokens`,
  `POST /v1/chat/completions/input_tokens`)** in `infr serve`
  ([`docs/server.md`](https://github.com/kryptic-sh/infr/blob/main/docs/server.md#responses-the-openai-responses-api)):
  stateless Responses replies (with `stream: true` SSE opening early headers,
  `response.in_progress` keepalives, monotonic `sequence_number`,
  `response.incomplete`, and `response.failed`) supporting `instructions`,
  `message` / `function_call` / `function_call_output` / `reasoning` items,
  Codex `encrypted_content` replay, `tools` / `tool_choice` (hosted tools
  dropped with a warning unless forced), `parallel_tool_calls`,
  `max_output_tokens`, `temperature`, `top_p`, `reasoning.effort`,
  `text.format`, `store: false`, and `400` refusals for `previous_response_id`,
  `conversation`, and image inputs; both `input_tokens` routes return
  `{"object": "response.input_tokens", "input_tokens": N}` without generating.
  Includes a Codex setup guide in `docs/server.md`.
- **`POST /v1/responses` custom tools with grammars:** `tools` now accepts
  `{"type": "custom", "name", "description"?, "format"?}` (`format` defaulting
  to `{"type": "text"}`, or
  `{"type": "grammar", "syntax": "lark" | "regex", "definition": "..."}`),
  `tool_choice` supports `{"type": "custom", "name"}` (enforcing Lark/regex
  grammars via `llguidance`, and validating malformed grammars with `400` naming
  `tools`), `input` replays `custom_tool_call` and `custom_tool_call_output`,
  and replies emit `custom_tool_call` items in both JSON responses and SSE
  streams (`response.custom_tool_call_input.delta` and
  `response.custom_tool_call_input.done`).

### Changed

- **Chat templates get each tool as llama-server rebuilds it** (`name`,
  `description`, `parameters`; a `null` description reads as empty), so prompts
  match its prompts where a request had other keys or another key order. An
  empty `tools` array reaches the template as no tools.
- **`infr compare` refuses an embedding model by name.**
- **Metal K-quant prefill decodes blocks with aligned `uint4` loads and `uchar4`
  unpacking** (`decode16_q4k`, `decode16_q5k`, `DEC16_Q6K` in
  `linear_decode.metal`), with the same bits as before. On an M3 Pro, `pp512`
  and `pp2048` gain 0.56% to 0.84% on Llama-3.2-1B, Qwen3-1.7B, Qwen3-0.6B and
  Qwen3.5-0.8B, and `pp512` at depths 16384 and 32768 gains 0.21% to 0.36%;
  gemma-3-1b and decode don't change beyond the spread (#252).
- **Metal builds DiffusionGemma's `sc_embT` weight on the GPU** and gathers the
  canvas rows there, so a session start no longer makes the host f32
  `token_embd` table or the host f16 copy. On an M3 Max with the 26B the weight
  takes 0.11 s instead of 1.09-1.12 s, and bench setup about 1.0 s instead of
  2.0-2.6 s (#224).
- **Metal prefill fuses the half-cast row scale into its producers** — the
  per-row scale (`row_scale_f16`) ahead of a quantized matrix prefill is now
  written by the norm or gated activation before it (`rmsnorm_srow_f32`,
  `gatedactfused_srow_f32`) and reused across projections of the same input,
  with the same bits. Medians on an M3 Pro: `+1.8%`–`4.4%` at `pp24`,
  `+3.7%`–`7.6%` at `pp32`, `+2.6%`–`6.3%` at `pp64`, `+1.0%`–`2.0%` at `pp512`,
  `+1.0%`–`2.3%` at `pp2048`; flat at depth 32768 (#247).
- **Paged batched int8 MoE arm hoists the Q8 activation quantize** — each input
  row is quantized once (`quant_q8` into the arm's row buffer) and the packed
  slots gathered by `bucket_rows` through the resident arm's shared
  `QuantRowGather` instead of the fused `quant_q8_gather`. On DiffusionGemma
  `Q4_K_M` (`INFR_CACHE=8g` paged, RX 7900 XTX RADV) `quant_q8_gather`
  `240.9/247.5 ms` became `quant_q8` `35.9/36.4 ms` + `gather_rows`
  `32.5/32.2 ms`, device total `8.35/8.47` → `8.34/8.29 s` (#224).
- **Vulkan `native_gemm_mmq_wide` gains a `Q5_K` arm** — the wide-tile MMQ
  prefill GEMM now covers `Q5_K` (builds `native_gemm_mmq_wide_q5k_128x64`,
  `_128x64_lo`, `_128x64_lo_joint`, `_128x128` and `_128x128_lo`), selected
  beside `Q4_K`/`Q6_K` at `in_f % 64 == 0` and `w_off % 256 == 0`, so a `Q5_K`
  dense `Linear` no longer falls to the 64x64 `native_gemm_mmq_q5k` tile where
  `gemm.mmq_wide` is on; bit-identical to the 64x64 tile on the four shapes ×
  three builds tested on RADV (#246).
- **Metal `DEC16_Q5_0`/`Q5_1`/`Q4_0`/`Q4_1` decode:** replaced the `bi & 1u`
  branch and `hi4` ternary with branch-free shifts, unrolled the 8-iteration
  loop, and folded the `-16`/`-8` offset into a single exact f32 FMA (only the
  sign of zero can differ; `gemma-3-1b-it-Q4_K_M` on M3 Pro: `linear_q5_0_cmm`
  `-8.3%`, `pp512@d0` `+5.1%`, `pp2048@d0` `+4.8%`, `pp512@d4096` `+4.7%`,
  `pp512@d16384` `+3.7%`, `pp512@d32768` `+3.2%` by medians; decode flat)
  (#250).
- **Metal DeltaNet tiles four value columns per simdgroup**: the
  `deltanet_f32_t` and `deltanet_norm_f32_t` kernels now hold 4 value columns
  (`float4`) per simdgroup and index keys as `j * 32 + lane` for coalesced
  `q`/`k` reads and norm stores (means on `ccfe753ac`: 0.8B `+3.1%`–`8.3%`
  prefill, `+0.8%`–`1.4%` decode; 4B `+2.9%`–`3.9%` prefill, `+0.9%` decode; M3
  Pro) (#249).
- **Qwen3.5 prompts stay int8 on discrete Intel Arc Alchemist cards**: the
  untiled int8 row is now on there under Mesa ANV, so its two small SSM
  projections no longer run as f32 inside an int8 prefill (speed within 2% on an
  Arc A750). Where `gemm.mmq_lo` is on for Q8_0, integrated Xe1 included, they
  use two activation codes (#243).
- **Metal `Q8_0`/`Q5_0`/`Q5_1` weight decode:** switched `DEC16_Q8_0`,
  `DEC16_Q5_0`, `DEC16_Q5_1`, and `linear_q8_0_body` to 2-byte aligned `ushort`
  loads (`Llama32-1B-Q8`: `pp2048@d0` `+2.1%`, `pp512@d4096` `+1.5%`,
  `pp512@d16384` `+0.8%`, `pp512@d32768` `+0.5%` on M3 Pro; `pp512@d0` and
  `gemma-3-1b` reps overlap; decode flat) (#241).
- **Metal cooperative GEMM (`cmm`/`cmm_ks`):** token tiles now run fastest for
  `m <= 512`, `any_scaled` is reduced through `simd_any` in the unused `shraw`
  tail, and the final barrier is skipped on full unscaled tiles (`+0.8%`–`2.6%`
  `pp512@d0`, `+0.7%`–`2.3%` `pp48`/`pp64`/`pp100`, `+0.1%`–`0.7%`
  `pp2048`/`pp8192` by medians on M3 Pro) (#244).
- **Vectorized the Q5_0 `dqblk` decode on Vulkan** (`native_decode.glsl`): the
  16-byte `qs` body now loads as one `rw4` quad with a `bitfieldExtract` per
  element instead of the byte-at-a-time 32-iteration loop. The decode is
  bit-identical, pinned by the new ignored GPU guard
  `q5_0_dqblk_copies_the_host_dequant_bit_for_bit` against the host dequant. On
  the RX 7900 XTX the dense `m = 256` FFN-down call went 76.5/76.9 → 63.9/63.9
  µs a call, DiffusionGemma 26B's `native_gemm_warp_q5_0_n128_ag` 81.8 → 70.8
  µs/call and the MoE decode `native_idm_q5_0` 169.5 → 152.8 µs/call (#224).
- **K-aware split-K depth gate for the coopmat prefill GEMM on Vulkan**
  (`split_k.min_k_per_split`, `0..=65536`, default `0`; set to `1152` by the new
  `radv-rdna3-split-k-depth` row on discrete RDNA3 under Mesa RADV): a grid
  above half the split-K window must keep `k / splits` at or above the
  parameter, while a grid at or below half the window still always splits. With
  the default `0` the plan is unchanged. On the RX 7900 XTX DiffusionGemma 26B's
  88-workgroup `k = 2112` dense FFN down shapes take the direct A_GLOBAL tile
  (gen128 29.9 vs 30.2 t/s, device total 4.36 vs 4.32 s, 68,116 → 66,568
  dispatches), while `k = 4096`/`8192` and the 64-workgroup shapes keep their
  split (#224).
- **Q5_0/Q8_0 int8 cooperative-matrix expert tier on Vulkan**
  (`moe.coopmat_q5_0_q8_0`, default off; on for discrete RDNA3 RADV through
  `radv-rdna3-moe-coopmat-legacy`): batched MoE `expert_down` for Q5_0/Q8_0
  expert banks now runs int8 coopmat `EXPERT_GRID` kernels
  (`native_gemm_i8cm_q5_0_xp`/`_xp32`, `_q8_0_xp`/`_xp32`) instead of dp4a. On
  the RX 7900 XTX DiffusionGemma `expert_down` went 11.50 → 10.54 ms/step
  (−8.3%), gen128 29.4 → 29.8 t/s, whole-run device total 4.45 → 4.39 s; the
  parameter also covers Q5_0/Q8_0 gate/up banks (unmeasured) (#224).
- **DiffusionGemma LM-head `softcap` folds into the warp-tile GEMM epilogue on
  Vulkan** (`kernels.vulkan.fuse_softcap` / `INFR_FUSE_SOFTCAP`, default on): an
  in-place `Softcap` on a `Linear`'s `dst` becomes one dispatch on the plain
  BM=64 `A_GLOBAL` n128 route (`native_gemm_warp_*_n128_ag_softcap` twins);
  other routes keep the split op. On the RX 7900 XTX the `softcap` row drops
  from 503 µs a call (53 calls, 0.55 ms/step) to the epilogue's ~0.15–0.20
  ms/step, whole-run device total 4.42/4.45 → 4.41/4.41 s, 50 fewer dispatches
  (#224).
- **Metal quantized split-K cooperative GEMM (`linear_*_cmm_ks`)** extended from
  `m < 16` to `m <= 64` (partial scratch `<= 1.25 MiB` via `TARGET_TGS=160` in
  `policy::quant_cmm_ksplit`, cap-gated at 128 threads) with `CMM_UNROLL` on
  `CMMKS_KERNEL_TYPED`'s fixed tile loops (`pp24..pp64`: `+2.1%` to `+39.9%`
  across five models; `pp32@d4096`: `+8.6%` Qwen3-1.7B, `+9.2%` Llama32-1B-Q8;
  `pp128` flat at `1.000x–1.002x` on M3 Pro) (#238).
- **MTP**: speculative verify runs MoE layers for a `qwen35moe` trunk (every
  other MoE arch keeps the refusal), and refuses a verify batch taller than the
  placement scope's small-m expert row cap (`MOE_SMALL_M_CHUNK_MAX_ROWS`) by
  name instead of scheduling one at that height (#230).
- **Metal `attnflash2` prefill (`f16` KV, `hd 64/128/256`, `c128`, `canvas`)**:
  base-2 softmax (`exp2`), `2^15`-scaled `half` `P` (`FLASH2_P_EXP_BIAS=15.0f`,
  summing stored `half2` into `S`) for `half`×`half`→`f32` P·V, paired QK^T with
  two barriers per KV step (plus one post-loop barrier), and `q_reg[hd/8]` in
  registers for `hd=64` (`pp512@d32768`: `+5.0%` Llama32-1B-Q8, `+5.0%`
  Qwen3-1.7B, `+1.7%` gemma-3-1b, `+3.2%` Qwen3.5-0.8B; `Qwen3-0.6B`
  `pp4@d16384`: `+3.3%`, `pp16@d4096`: `+3.6%` on M3 Pro) (#235).
- **Experimental DiffusionGemma device step loop
  (`kernels.exp_device_step_loop`, off by default)** — `dg_canvas_step.comp`
  runs the entropy-bound acceptance, renoise choice, canvas update and stop test
  on the card, with step s+1 enqueued before step s's stop flag is read and the
  RNG snapshotted so a stop discards the speculative step's draws. Measured net
  is ~0 on a full 48-step schedule and −9.6% decode on an early-stopping 7-step
  block (one discarded step), so the host loop stays the default;
  `docs/known-issues.md` gains RADV's ordered `double` comparison accepting NaN
  (#224).
- **Metal's `dg_eb_sample` reads the logits once and writes the row `max`/`Z`
  statistics**: the shader is now the one-read simdgroup kernel (a rescan of
  only the drawn chunk for the sample) and writes `Op::EbSample`'s optional
  `dst_max`/`dst_z`, so `MetalBackend::eb_sample_stats()` is true; Metal's
  denoise plan keeps the split `Op::Softmax` + `Op::Linear` until its fused
  self-conditioning port lands (#224).
- **Metal split-KV decode attention for `f16` `head_dim = 256`**
  (`attnvec_split_f16kv_hd256`, `attnvec_dyn_split_f16kv_hd256`,
  `attnvec_split_reduce_f32`): splits 32-key blocks across
  `(32 / n_head).clamp(2, 32)` threadgroups per head for `1 <= n_head <= 8`,
  `window == 0 || >= 2048` (`gemma-3-1b` `tg128@d32768`: `+23.8%`,
  `Qwen3.5-0.8B`: `+23.1%` on M3 Pro) (#234).
- **DiffusionGemma session start on the GPU (`embed_transpose`)**: the first
  step builds `sc_embT` from the resident Q6_K `token_embd` on the card through
  a dequant-and-transpose kernel, and the canvas rows are gathered in the
  denoise graph instead of the host, so Vulkan no longer materialises the 2.95
  GB f32 table; the build line drops from 1.01 s to 0.131 s (7.49 ms dispatch)
  and bench setup from 1.27 to 0.35 s on the RX 7900 XTX (DiffusionGemma S1,
  #224).
- **Fused DiffusionGemma self-conditioning softmax (`Op::SoftmaxLinear`,
  `native_gemm_fma_wide_f16_t64_sc`/`_t128_sc`)** — the next step's
  self-conditioning softmax is computed inside the `sc_embT` GEMM, normalised by
  the previous step's `dg_eb_sample` row `max` and `Z`; `softmax_dyn` and the
  268 MB probability buffer are gone. The seam refuses a fused step whose
  previous call did not reduce at the same sampler temperature (or whose logits
  were seeded). On the RX 7900 XTX, gen128 29.2 → 29.8 t/s and whole-run device
  4.46 → 4.38 s (~1.7 ms/step); folding `softcap` into the LM-head epilogue is
  still open in the backlog (DiffusionGemma S4, #224).
- **Tiled canvas attention for `hd512` on RDNA3 RADV (`attn_nc_fa.canvas_tile`,
  `radv-rdna3-canvas-attn-tile`)** — an `attn_nc_fa_bidir_hd512_r32` build
  (BM=32) takes the Canvas mask at hd 257..=512 and rows ≥ 32. On the RX 7900
  XTX the hd512 calls drop from 325 to 300 µs at kv 257 (−0.12 ms/step) and from
  1091 to 972 µs at kv 1025 (−0.59 ms/step), with bit-identical output
  (DiffusionGemma S8) (#224).
- **`attn_flash.cm8` is on by default on discrete Intel Xe1 (Arc A750/A770,
  `intel-xe1-discrete-attn-flash-cm8`)** — prefill attention of head dims 128
  and 256 now runs on the cards' 8x8x16 f16 XMX units under Mesa ANV, every
  other device keeping the generic default off (#227). On an Intel Arc A770 with
  Mesa 26.2.4 ANV (`Qwen3-1.7B Q4_K_M`, ABBA) `pp512@d32768` rose 421.9 → 755.2
  t/s (+79.0%) and `pp512@d16384` 738.2 → 1206.3 t/s (+63.4%), and on an Arc
  A750 (Mesa 26.3.3 ANV, `Qwen3-0.6B Q4_K_M`) `pp512@d16384` is 1.27× and
  `pp512@d32768` 1.46× faster; one `infr run` on `Qwen3-1.7B` stays
  byte-identical. Its output is not `attn_nc_fa`'s bit for bit, and greedy text
  changes on gemma-3-1b (`docs/kernel-tuning/attention.md`).
- **Metal cooperative flash on wrapped sliding-window rings**
  (`attnflash2_f16kv_*`, including `attnflash2_f16kv_rego_t` and
  `attnflash2_c128_f16kv_hd128`): runs on launches with `rows * n_head >= 256`
  when `cap_rows` is a multiple of the KV block (`64`/`128`) and covers the
  call's live key span, avoiding the vector kernel `attnvec_f16kv_*` at depth
  (e.g. `gemma-3-1b` `pp512@d4096`–`d32768`: `+9.6%` to `+13.4%` on M3 Pro)
  (#231).
- **Swizzled warp GEMM grid and direct whole-pad output for DiffusionGemma's
  `m = 256` LM head (DiffusionGemma S7)** — `native_gemm_warp.comp` walks the M
  tiles of one N column in groups of four so the 64-row tiles of `m = 256` share
  each weight column in L2, and a GEMM whose destination buffer holds its whole
  64-row pad is written directly (no padded temp or `copy_buffer`). The LM head
  `2816 × 262144` Q6_K call drops from 8.12 to 6.99 ms; gen128 28.5 → 29.4 t/s
  and whole-run device 4.54 → 4.45 s on the RX 7900 XTX (#224).
- **Faster `head_dim = 64` Metal flash attention (`attnflash2_f16kv_hd64`)** —
  keeps both `O` fragments in registers, pairs `Q·Kᵀ` loads, and uses separate
  score/probability scratch buffers for a two-barrier loop (+5.5–5.6%
  `pp512@d16k`, +7.0% `pp512@d32k` on Apple M3 Pro) (#228).
- **One-read `dg_eb_sample` folded into the denoise step (DiffusionGemma S2)** —
  `Op::EbSample` now runs inside the denoise graph (one submit and one small
  readback per step, sampler buffers allocated once per session) and gained
  optional `dst_max`/`dst_z` row statistics outputs (CPU and Vulkan; Metal
  refuses them for now). The Vulkan shader makes one coalesced pass over its
  chunks plus a short second pass over only the drawn chunk. On the RX 7900 XTX
  `dg_eb_sample` drops from 5.9 ms to 0.60 ms a call and the host `dl` from 6.0
  ms to 0 (gen128 27.1 → 28.3 t/s, whole-run device 4.78 → 4.62 s) (#224).
- **Q5_0 A_GLOBAL warp family (`gemm_warp.q5_0_ag`,
  `radv-rdna3-dense-q5-0-ag`)** — Q5_0 dense GEMMs gain the A_GLOBAL warp tile
  that Q8_0 already had, gated on by the new row for discrete RDNA3 RADV only
  (other devices keep the staged tile). The Q5_0 dense FFN-down calls drop from
  197.6 µs to 72.1 µs plus a 5.8 µs reduce (3.36 → 1.33 ms/step; steady-step
  gen128 27.1 → 27.4 t/s on the RX 7900 XTX) (#224).
- **MoE Q8 activation quantize hoisted and a 16-row expert tile on RDNA3 RADV
  (`moe_mmq.bm16_max_avg_rows`, `radv-rdna3-moe-xp16`)** — the resident batched
  MoE arm quantizes each input row once and gathers the packed slots instead of
  `quant_q8_gather` per row and expert (bit-identical), and the i8cm Q4_K/Q6_K
  expert GEMM gains a 16-row build selected at 16 average rows per expert; on
  the RX 7900 XTX this saves about 3.3 ms per DiffusionGemma step (gen128 26.2 →
  27.15 t/s) (#224).
- **Metal counters profiling charges each dispatch to its own kernel
  (`prof.metal_device_time=counters`)** — every dispatch now gets a sampled
  stage-boundary timestamp pair named for the kernel that ran (`row_scale_f16`,
  `linear_q4k_cmm`, `cmm_ks_reduce`), instead of charging the whole op to the
  first labelled dispatch; a row's count is its dispatch count, and spill
  buffers are sized from the dispatch count. The host-encode table names ops in
  both modes (#224).
- **Added `rmsnorm.fuse_q8_max_rows` (default `max`) and capped discrete RDNA3
  under RADV at `1` (`radv-rdna3-rmsnorm-fuse-q8-max-rows`)** — multi-row
  prefill (`pp2`–`pp16`) on RX 7900 XTX now uses unfused `rmsnorm` + `quant_q8`
  (`+1.9%` to `+9.6%` across Qwen3-0.6B/1.7B/8B `Q4_K_M`) while single-row
  decode keeps sharded `rmsnorm_wide_q8` and 2-CU iGPUs keep multi-row fusion.
- **Replaced `ring` with `rustls-graviola` for HTTPS in `infr-hub`** — switched
  `reqwest` to `rustls-tls-webpki-roots-no-provider` with
  `rustls_graviola::default_provider()`, eliminating the last `cc` / C /
  external-assembly build dependency across the workspace.
- **Optimized `native_mmv_q2_warp` and enabled `mmv_mw.q2_warp = "nr2"` on
  discrete RDNA3 RADV** — added precomputed activation sub-block sums (`sum_a`)
  with unsigned 2-bit unpack (`mmv_unpack_q2_u`), switched `-DK16`
  `Q2_0`/`PQ2_0` to branchless 1-lane-per-64-element `NW4`+`NW` loads, and added
  `radv-rdna3-mmv-q2-warp`. On RX 7900 XTX, `tg128@d0` rises `+16.5%`
  (`Bonsai-1.7B-Q1_0`), `+10.0%` (`2-2B-Q2_0`), `+8.2%` (`2-2B-PQ2_0`), `+6.2%`
  (`27B-PQ2_0`), and `+4.9%` (`2-2B-PTQ1_0`).
- **Split `moe.coopmat_mxfp4` off from `moe.coopmat_experts` and enabled
  `Q4_K`/`Q6_K` coopmat experts on discrete RDNA3 RADV** — added
  `moe.coopmat_mxfp4` (`bool`, default `false`) so
  `radv-rdna3-moe-coopmat-experts` enables `Q4_K`/`Q6_K` int8 cooperative-matrix
  experts without regressing `MXFP4`. On RX 7900 XTX (`Qwen3.6-35B-A3B`),
  `pp512@d0` rises `+6.75%` (`4,404` to `4,701 t/s`) and `pp2048@d0` `+4.88%`
  (`4,968` to `5,211 t/s`).
- **Vulkan small-M `Q5_K` MoE experts on `native_mmv_idm_q5k`** — enabled
  `DType::Q5K` in `small_m_int8_dtype_ok` so `rows > 1` resident and paged
  `Q5_K` routed experts run on the multi-row int8 `dp4a` id-GEMV
  (`native_mmv_idm_q5k` / `native_mmv_idm_q5k_paged`) instead of float
  `native_idm_q5k_sg2`. On RX 7900 XTX (`Qwen3.6-35B-A3B`), `Q5_K` expert
  dispatch drops `2.13×` (`72.0` to `33.8 us/ea`) and `pp2`/`pp4`/`pp8` rise
  `+2.3%` to `+4.7%`.
- **Cross-block vector accumulators and 4-token L1 tiling for Bonsai CPU
  kernels** — unified x86_64 `Q2_0`, `PQ2_0`, `PTQ1_0`, `Q1_0`, and `PQ1_0` onto
  cross-block `f32` vector accumulators (`__m256` on AVX2/AVX-VNNI, `__m512` on
  AVX-512BW/AVX-512 VNNI) and 4-token batched tiling across `q8x32` and `q8_256`
  (`TQ2_0`, `TQ1_0`) while preserving exact `reference = true` cross-tier
  bit-identity. On Ryzen 9 9950X3D, `pp512` rises `+88.4%` (`1.88×`) on
  `Ternary-Bonsai-2-2B` (`Q2_0`), `+108.1%` (`2.08×`) on `Ternary-Bonsai-8B`
  (`Q2_0`), and `+109.4%` (`2.09×`) on `Ternary-Bonsai-2.5-27B` (`PQ2_0`), with
  `tg128` `+4.8%` to `+5.7%`.
- **AVX-512 VNNI & pure-512-bit AVX-512BW `Q8_0` CPU dot kernels** — added
  AVX-512 VNNI dispatch (`vec_dot_q8_0_vnni` and 512-bit `vec_dot_q8_0_dec_vnni`
  with `+128` XOR bias and vector `bsums` subtraction) and rewrote the AVX-512BW
  `Q8_0` paths with pure 512-bit abs/sign, parallel 8-sub-block reduction, and
  4-token in-order `f32` accumulation (preserving exact L2 bit-identity). On
  Ryzen 9 9950X3D (`Llama-3.2-1B-Instruct-Q8_0`), `pp512` rises from `356.2` to
  `705.0 t/s` (`+97.9%`, `1.98×`) and `pp2048` from `336.0` to `625.4 t/s`
  (`+86.1%`, `1.86×`).
- **Replaced `llguidance`, `toktrie`, and `derivre` with `mskr`** — JSON Schema,
  regex, and Lark grammar-constrained decoding in `infr-llama` now run on our
  pure-Rust `mskr` (`0.2.0`, `features = ["tknz"]`) crate, deleting
  `grammar/caps.rs` and `grammar/shape.rs`, dropping 22 packages from
  `Cargo.lock` (272 total alongside `tknz` and `jnjr`), and retiring both
  `llguidance` entries from `docs/known-issues.md`.
- **Replaced `minijinja` and `minijinja-contrib` with `jnjr`** — chat template
  compilation and rendering in `infr-chat` now run on our pure-Rust `jnjr`
  (`0.1.0`, `features = ["serde"]`) crate, deleting all 6 `minijinja` shim
  modules (`generation.rs`, `pyformat.rs`, `pynum.rs`, `pystr.rs`, `pyvalue.rs`,
  `tojson.rs`), removing `minijinja`, `minijinja-contrib`, and `memo-map` from
  `Cargo.lock`, and closing all 48 previously recorded Python `KNOWN_GAPS` in
  `jinja2_text.json`.
- **Expanded dense per-layer weight streaming to all eligible linear
  projections** — `dense_stream_groups` (now in `seam/stream_groups.rs`) now
  streams LFM3 short-conv (`shortconv.{in_proj,out_proj}`), Qwen3.5 DeltaNet /
  KDA / Mamba-2 linear projections, Gemma 4 per-layer input (`inp_gate`,
  `proj`), and MLA + indexer linear projections (while keeping load-time
  rewritten and non-`Linear` tensors resident).
- **Migrated `infr-metal` from legacy `metal` (`0.33`) and `objc` (`0.2`) to
  `objc2-metal`** — switched to minimal-feature `objc2` (`0.6.5`), `objc2-metal`
  (`0.3.2`), and `objc2-foundation` (`0.3.2`) matching `crcbl-mtl`, eliminating
  all raw `msg_send!` shims, dropping 7 net lockfile packages, removing the
  `cargo-clippy` `unexpected_cfgs` workaround from `Cargo.toml`, and removing
  `RUSTSEC-2024-0436` (`paste`) from `deny.toml`.
- **Replaced `tokenizers` and `toktrie_hf_tokenizers` with `tknz`** — GGUF and
  HuggingFace `tokenizer.json` tokenization, streaming decode routing, and
  `llguidance` `TokTrie` construction now use `tknz` (`0.1`) directly without
  JSON re-serialization. Drops 43 packages from `Cargo.lock` (including both
  `tokenizers` 0.20 and 0.23) and reaches 100% parity across all 15 `llama.cpp`
  vocabulary fixtures (694/694 cases, adding `bert-bge`, `falcon`, `refact`, and
  `starcoder`).
- **Discrete Intel Xe1 ANV `gemm.mmq_wide_min_m = 321` (#208)** — added
  `intel-xe1-discrete-gemm-mmq-wide-min-m` for discrete Intel Xe1 GPUs under
  Mesa ANV (`gemm.mmq_wide_min_m = 321`, keeping `native_gemm_mmq_*_lo` through
  `pp320` for +10% to +36% prefill gains with `mmq_lo=true` while preserving the
  `pp512` `wide_128x64_lo` win), and recorded the discrete-Xe1 negative checks
  for `gemm.mmq_wide = "128x128"`, `gemv.subgroup_rotate`, and
  `linear.lineup = "float"` in `docs/kernel-tuning/`.
- **Removed Vulkan `wave64.glsl` emulation in favor of native `params.glsl`
  subgroups** — deleted `wave64.glsl`, `wave64_probe.comp`, `W64` spec
  constants, `SubgroupMode::Wave64`, and the startup wave64 probe; wave64-only
  GPUs (AMD GCN/CDNA) and `force_wave64` now run natively via
  `SubgroupMode::Native { width: 64, .. }` and `params.glsl` specialization.
- **Dropped C `onig` / `onig_sys` dependency from `tokenizers`** — switched
  `tokenizers` to pure-Rust `fancy-regex` (`unstable_wasm` feature, zero
  `wasm-bindgen`/`js-sys` on native targets), removing `onig`, `onig_sys`, and
  `pkg-config` from `Cargo.lock` while keeping every vocabulary fixture passing.
- **CPU 32-element activation outlier split (`Q8x32`)** — split spiky 32-element
  activation blocks in `infr-cpu`'s `quantize_q8_32` across all 13 `blk32`
  formats (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `MXFP4`, `NVFP4`,
  `Q2_0`, `PQ2_0`, `Q1_0`, `PQ1_0`, `PTQ1_0`), preserving bit-identity and zero
  overhead on normal-range rows while keeping precision on outlier blocks.
- **Per-row quantized compressed KV dequant & bounded CPU indexer score
  buffers** — updated `infr-cpu`'s `attn_kv::comp_rows` to dequantize only the
  unique kept rows across all 12 KV formats (including TurboQuant rotated
  blocks), and bounded `Op::LightningIndexer` / `Op::LightningIndexerCand` and
  MLA indexer prefill score buffers to 64 MiB while staying bit-identical.
- **Multi-turn CPU MTP KV prefix reuse** — kept per-slot `MtpHeadCache` and
  `MtpDraftState` beside `CpuSession`, carried `SeamKv::mtp_snapshot_delta`
  across cache growth, and reused both trunk and MTP-head KV prefixes across
  turns instead of reloading and prefilling from scratch.
- **Grouped CPU GQA attention across shared KV heads (`1.17×–1.58×` faster)** —
  grouped query heads sharing a KV head in `infr-cpu`'s `Op::Attention`
  (`dot_mn_f16`, `axpy_m`, `axpy_m_f16`), amortizing each KV row load across
  query-head panels while staying bit-for-bit identical across all SIMD tiers
  and thread counts.
- **Unified single-pass CPU affine block decoders (`Q8_0`, `Q2_K`, `Q3_K`
  3.5×–11× faster)** — replaced duplicate block decoders in
  `infr-cpu/src/dequant_row.rs` with register-resident single-pass
  `infr_gguf::dequant::dequant_affine_into` across all 10 affine formats.
- **Native subgroup-width Vulkan dispatch and hardware-matched defaults** —
  parameterized decode GEMVs, norms, softmax, quantizers, DeltaNet/KDA, and
  split attention over `params.glsl` (`P_SG` / `P_WARPS` / `P_WG_X`), enabled
  native 64-lane defaults on GCN/wave64 AMD cards, accepted 8- and 16-lane-only
  devices (and opt-in 4-lane via `kernels.vulkan.subgroup_width` /
  `INFR_SUBGROUP_WIDTH`), and kept RDNA, NVIDIA, and Intel defaults intact.
- **All-float Vulkan lineup default on GPUs without accelerated int8 dot** —
  added `linear.lineup` (`auto` | `float` | `int8`) and defaulted cards without
  accelerated int8 dot (GCN, Vega, Polaris, older GPUs) to the full fp32 lineup
  (`gemm.kq_fma`, `gemv.kq_fma`, `m = 2..=16` multi-row f32 GEMVs, and
  batched/paged fp32 MoE expert tiles) instead of emulated int8 paths.
- **Cleaner `infr pull` progress and quiet `infr launch` handoff** — replaced
  raw `tracing` pull status lines with clean stderr summaries, high-contrast
  `█▓░` progress bars with percentages, live `Verifying` (SHA-256) and
  `Finalizing` progress stages, and fixed the initial `0 B/...` glued-line
  glitch; `infr launch` now mutes `infr` tracing output while the child harness
  runs.
- **macOS builds are CPU + Metal only (no Vulkan or `glslc`/shaderc required)**
  — gated `infr-vulkan` out of `target_os = "macos"` builds, switched the macOS
  default backend to Metal (`--dev vulkan` returns a clear error on macOS),
  removed `install-glslc` from macOS CI jobs, and updated `docs/setup.md` and
  related docs.
- **Long chats read a new message much faster on Metal**, with the default f16
  KV cache. On an Apple M3 Pro, with 16,384 tokens of context, Qwen3-0.6B reads
  4 new tokens about 2.5 times as fast and 512 about 1.5 times. Since 0.5.0 the
  f16 prefill kernels for head widths 64, 128 and 256 masked unused cache rows
  in every step of their innermost loop; now only where there can be any. The
  output is the same, bit for bit.
- **Vulkan `hd=64` GQA-grouped decode, folded flash prefill, and SWA ring
  `Op::Rope` replay** — added `-DGQA_GROUP` `attn_decode_hd64*` builds (full
  `_dyn`, `_sinks`, `_bda`, and `_dynac_ml` variants), GQA-folded `hd=64` flash
  prefill (`attn_flash_own_fold{,_bm32,_bm16}_hd64` + `_fa`), and record-once
  decode replay for SWA ring `Op::Rope`, lifting RX 7900 XTX `gpt-oss-20b`
  (`MXFP4`) `tg64@d0` `220.65 -> 236.90 t/s` (`+7.4%`), `tg64@d4096`
  `181.26 -> 218.45 t/s` (`+20.5%`), `tg64@d16384` `126.31 -> 179.53 t/s`
  (`+42.1%`), and `pp2..pp8@d16384` by `+24.7%` to `+48.8%`.
- **Vulkan `MXFP4` MoE prefill and decode speedup** — rewrote
  `native_gemm_mmq_mxfp4.comp` with a 128-thread `BK_BLKS=2` register-blocked
  tile (~10 KB LDS), fused 5-word `MXFP4` block prefetching, `uvec4` staging,
  and a 256-entry `KV_MXFP4_PAIR` byte-pair LUT, and added subgroup id-GEMV
  builds (`native_idm_mxfp4_sg{2,4,8}` + `_sg16` twins), lifting RX 7900 XTX
  `gpt-oss-20b` (`MXFP4`) from `2,757` to `4,765 t/s` on `pp512@d0` (`+72.8%`),
  `2,373` to `3,226 t/s` on `pp4096@d16384` (`+35.9%`), and `171` to
  `218–221 t/s` on `tg64@d0` (`+28%`).
- **Vulkan `mmq_wide` formats and Bonsai warp prefill tiles** — extended
  `native_gemm_mmq_wide` to `Q4_0`, `IQ4_NL`, `IQ4_XS`, and `MXFP4` (`+15.5%` on
  `Qwen3-0.6B-Q4_0` and `+17.2%` on `Qwen3-0.6B-IQ4_XS` `pp512` on Raphael
  iGPU), added coopmat `A_GLOBAL` warp prefill tiles (`_ag`, `_n128_ag`,
  `_sk_ag`, `_fa`, and fused `-DUSE_RES` `_res` twins) for Bonsai `Q1_0`,
  `PQ1_0`, `TQ1_0`, and `PTQ1_0` plus `_res` builds for `Q2_0`/`PQ2_0`, and
  added `radv-rdna3-q2-warp` (`2.19×–2.68×` on Bonsai `pp512` on RX 7900 XTX).
- **Vulkan 4-bit KV inline decode replay and planar `Q8_0` / `IQ4_NL` in-flash
  prefill dequant** — added coalesced inline `IQ4_NL` KV decode
  (`attn_partial_ml_iq4_nl*_bda`), record-once decode replay for coupled `Q4_0`
  and `IQ4_NL` KV caches (`attn_partial_dynac_ml_*_bda` + ring-wrapping
  `quant_kv_*_dyn` under `kv.inline_decode`; `+13.7%–14.4%` on RX 7900 XTX
  `tg64@d16k` and `+15.9%–27.4%` on Raphael `tg32@d4k`), and planar `Q8_0` /
  `IQ4_NL` in-flash prefill dequantization at `hd=128` and `hd=256` under opt-in
  `attn_flash.dequant`.
- **Vulkan non-coopmat `deltanet_prep_nc` and fused `-DQ8` `Op::DeltaNet`** —
  added a sub-32 KB (25,920 B LDS) non-coopmat FMA `deltanet_prep_nc` path for
  `DeltaNetRoute::ChunkedSplit` (lifting `f16_coopmat` and `head_k % 16 == 0`
  gates) and 20 fused `-DQ8` DeltaNet kernel builds across all routes to
  eliminate standalone `quant_q8` dispatches (verified bit-for-bit on RX 7900
  XTX and Raphael iGPU).
- **Vulkan `head_dim == 256` GQA-folded FlashAttention, in-flash KV dequant, and
  forced `attn_partial_mrows`** — added
  `attn_flash_own_fold{,_bm32,_bm16}_hd256` (plus `_fa` twins), opt-in
  `-DSTAGE -DDEQUANT` builds (12,480 B LDS), and `HD_MAX=256`
  `attn_partial_mrows` (`Mode::Force`), accelerating `Qwen3.5-4B` small-M deep
  prefill on RX 7900 XTX by `+32.5%` to `+138.1%` (`pp4@d16k`
  `138.5 -> 329.8 t/s`, `pp8@d16k` `336.6 -> 518.9 t/s`, `pp16@d16k`
  `577.6 -> 765.5 t/s`).
- **Vulkan float prefill (`F32` `FmaWide` & `gemm.fma_wide_min_m`)** — routed
  `F32` weights to `NcGemm::Fma` / `NcGemm::FmaWide` (including fused
  `Linear+Add`) when `gemm.float_coopmat` is disabled while keeping `m = 2..=8`
  on row-tiled `native_gemv_f32_mrow{4,8}_v4`, exposed `gemm.fma_wide_min_m`
  (default `65`), and added `radv-rdna3-fma-wide-min-m = 9` (`1.93×–2.17×` on
  `ERNIE-4.5-0.3B-PT` F16 `pp17..pp64`, `+36.6%` to `+65.9%` on `LFM3-1.7B` F16,
  and `2.0×–2.77×` faster `F32` projections on `gemma-4-E2B`).
- **Vulkan `AttnTemp` & F16 `WriteKv` decode replay and wider `rmsnorm` Q8
  fusion** — added `-DUSE_PARAMS` decode replay for `Op::AttnTemp`
  (`attn_temp_dyn`) and standalone F16 `WriteKv` (`store_f16_f16_dyn` / `_bda`)
  for `Mistral 3` and `SmolLM3` (`decode_recordings == 1`, bit-identical vs
  static), and raised `rmsnorm.fuse_q8_max_dim` default from `1024` to `8192`.
- **Vulkan `hd <= 128` FlashAttention routing and `attn_flash_sg_hd64`** —
  admitted `head_dim <= 128` (multiple of 16) causal prefill to Vulkan
  FlashAttention and parameterized `attn_flash_sg.comp` with `HD_TILE=64u`
  (`attn_flash_sg_hd64` / `attn_flash_sg_hd64_fa`), lifting `gpt-oss-20b`
  `pp4096@d16384` on RX 7900 XTX from `449` to `2,295 t/s` (`5.11×`).
- **Vulkan small-M int8 MoE formats and `EXPERT_GRID` live row masks** —
  extended `small_m_int8_dtype_ok` and `native_mmv_id_multi.comp` beyond `Q4_K`
  to `MXFP4`, `Q6_K`, `Q8_0`, `Q4_0`, and `IQ4_NL` (+49.4% on `gpt-oss-20b`
  `pp4` on RX 7900 XTX), and added `EXPERT_GRID` `live` row masking to the
  remaining 11 `native_gemm_mmq_*.comp` shaders so partial expert tiles skip
  dead-row math.

### Fixed

- **A terminal or stderr that cannot be written no longer panics or aborts
  infr:** progress displays carry on, and commands keep their exit status.
- **Replayed tool-call arguments that are not JSON are refused with `400`**
  where the chat template takes an object. A JSON string is not mistaken for
  one, and an empty string reads as `{}`.
- **`infr serve` and `infr multi` start embedding-only models on Vulkan**
  (`gemma-embedding`, `gemma-embedding2`, `llama-embed`, `nomic-bert`,
  `modern-bert`, `jina-bert`) instead of exiting with "embedding-only encoder
  without an LM head" (#248). Chat and completion requests to them answer `400`
  naming `model`. `infr run` refuses them before opening a chat, and
  `infr launch` refuses them for every harness but `exec`.
- **`infr launch` no longer draws progress bars over the harness's screen**, for
  example DiffusionGemma's "loading weights" on the first request (#224).
- **`infr run` now says on stderr when `--max-new` cut a reply**, as it already
  did when the context ran out (#224).
- **The MoE prefill chunk cap now follows the arm that serves the chunk** — a
  device without an accelerated int8 dot was held at
  `MOE_SMALL_M_CHUNK_MAX_ROWS` rows even when its MoE experts run on the batched
  fp32 K-quant expert GEMM, capping e.g. `pp512` on a Vega 7;
  `seam::moe_expert_arm` now picks the batched int8 arm, the batched fp32
  K-quant arm (`Backend::moe_experts_kq_fma`, Vulkan answering through the
  lowering's own `batched_kq_fma_ok`), or the small-m path the cap still bounds
  (#248).
- **`prof.ops=true` no longer prints a `[prof:vulkan]` table per submit or slows
  expert-parallel decode** — per-op rows fold into one process-wide collector
  per backend and unit across every submit and print once at exit, instead of a
  fresh table per finished segment (56,121 stderr lines and 4.8× slower decode
  on a 2× Arc A770 EP world); the missing-stamp and dropped-timestamp warnings
  fire once per run, and the per-segment timestamp readback stays (#245).
- **`multi.expert_parallel_split = "auto"` no longer gives an integrated GPU a
  share of the experts when the discrete ranks cover them all** — when the
  discrete ranks' headroom fits every expert, the auto plan splits them across
  the discrete ranks alone and drops the integrated rank from the EP world
  (logging the dropped `Vulkan<idx>`), so the cross-driver all-reduce no longer
  bounces through host memory and collapses prefill; the overflow spill path and
  the `Equal`/`Counts` splits are unchanged (#245).
- **`infr launch hrdr` no longer leaves hrdr's replies capped at the server's
  2048-token default** — the temporary `config.toml` overlay now writes hrdr's
  top-level `max_tokens` from the launch reservation (`HRDR_MAX_TOKENS`, capped
  by half the slot context and `serve.max_reply_tokens`), keeping a value the
  user's config already sets; `serve.max_reply_tokens = 0` now means the
  server's default for every harness overlay instead of a one-token reply
  (#240).
- **`moe_mmq.bm32_max_avg_rows = 0` no longer selects the BM=32 expert tile on
  the int8 coopmat expert GEMM** (it falls to BM=64, or `_xp16` where that
  tile's threshold admits it): a decode shape with zero mean rows per active
  expert still picked BM=32 there, though the parameter documents `0` as
  disabling it. Both routes now share one `moe_mmq_small_tile` helper (#224).
- **A slow prompt no longer slows the reply after it on discrete GPUs** — a
  prefill that kept the GPU busy for over a second made every later decode step
  run in several submits and ended chained decode for the rest of the process.
  Decode is now split only when its own steps are that slow, and a chain holds
  only as many steps as fit in half a second; integrated GPUs, slow discrete
  ones and a set `submit.initial_dispatches` work as before. `infr bench`
  reports the timed phase's cap (decode's for a decode-only run) (#225).
- **Vulkan multi-GPU (`[multi]`) TP/EP all-reduce caching, Gemma-4 MoE EP grid
  sizing, and `dma-buf` P2P import** — cached `Arc<AllReduce>` across plans on
  `TensorParallelBackend` and `ExpertParallelBackend` (latching host-bounce on
  P2P refusal and serializing `reduce` via `reduce_lock`, fixing the ~120 ms/tok
  per-forward re-initialization), sized batched MoE expert M-tile grids by
  `n_pairs = rows * n_used` when `ep_band` is active (fixing blank EP decode
  output on `gemma-4-26B-A4B`), and iterated all `vkGetMemoryFdPropertiesKHR`
  memory-type bits in `p2p_import` for `DmaBuf` handles (#219).
- **Removed ~2.74 GiB activation over-reserve on `hd=256` flash and `act_arena`
  MoE/DeltaNet models** — `dense_act_reserve_for_kv` now skips the dense
  `nonfa_s` score matrix when `Backend::attn_flash_hd256` is active (pricing the
  flash-fold + split-K shortfall instead) and keeps `add_op_local` MoE routing
  and DeltaNet split-scan scratch to one live layer inside `phase_peak` under
  `act_arena = true`. Keeps `Qwen3.6-35B-A3B-UD-Q4_K_M` fully resident (`0/40`
  experts paged, `ubatch 1024`) through `d32k` on 24 GiB RX 7900 XTX, lifting
  `pp512@d32768` from `564` to `2,895.8 t/s` (`5.13×`) and `pp32768@d0` from
  `1,117` to `3,865.9 t/s` (`3.46×`).
- **Vulkan `rmsnorm_q8` / `add_rmsnorm_q8` wide-build gate aligned with
  `rmsnorm.wide_min_dim`** — gated both fused wide builds and all four adapter
  Q8 fusion predicates on `dim >= rmsnorm.wide_min_dim`, keeping
  `rmsnorm.fuse_q8` bit-identical to unfused `rmsnorm` / `add_rmsnorm` +
  `quant_q8` below `wide_min_dim` without dispatching the narrow looping kernel
  at intermediate single-row widths.
- **Refuse missing `attn_v.weight` on split-QKV models outside `gemma4` and
  `dflash`** — `SessionStable::has_wv` is now gated by architecture rather than
  tensor presence alone, so non-`gemma4` split-QKV models missing
  `blk.{l}.attn_v.weight` fail at load instead of silently running with `V = K`.
- **Driver-independent masked-V handling in `attn_partial_mrows`** — replaced
  the exponent-bit (`0x7f800000`) non-finite re-sum loop and `precise` helper in
  `attn_partial_mrows.comp` with explicit-`fma` V accumulation selecting `0.0`
  for masked keys' V on masked chunks, matching `attn_nc_fa` without relying on
  Vulkan NaN preservation.
- **Vulkan `kvdeq_k`/`kvdeq_v` activation reserve pricing** — priced Vulkan
  prefill dequantization scratch for non-f16 KV sides across context fit, spill,
  MoE fit, and decode reserve checks (bounded by SWA ring capacity where ringed,
  leaving f16 KV reserves unchanged).
- **Binary64 logprobs normalizer (`infr_core::math::ln_f64`)** — added
  deterministic pure-Rust double-double `ln_f64` (and `NAN_F64`) and switched
  `token_logprob` from binary32 `math::ln` to `math::ln_f64`, removing ~`1e-7`
  normalization rounding error.
- **Vulkan UMA fallback budget and replay binding-mismatch diagnostics** —
  `budget_snapshot` now accounts for spilled/host-backed mapped allocations
  (`spilled_used`) on unified-memory devices without `VK_EXT_memory_budget`
  while keeping `device_local_room` isolated to device-local usage, and
  `execute` / `execute_chain` log a one-time `tracing::debug!` per backend when
  dropping a decode replay tape due to rebound buffers.
- **Bounded host publish-fence wait and poisoning in Vulkan TP `AllReduce`** —
  `AllReduce` now waits for every rank's publish fence on the host in 1 ms
  slices up to the configured GPU wait bound before submitting gathers,
  preventing pending cross-device waits from hanging healthy ranks or teardown
  on a lost GPU, poisoning the world (`AllReduce::poisoned`) and every failing
  rank with an error naming the offending rank, and failing subsequent calls
  fast.
- **Vulkan `Recorder` drop cleanup** — implemented `Drop` for `Recorder` so
  dropping an unfinished recording (for example after an op refusal or early
  error return) drains rolled-over segments and destroys its timestamp query
  pools (`seg_query_pool`, `query_pool`, watch stamps) and descriptor pools
  instead of leaking them (`VUID-vkDestroyDevice-device-05137`), while keeping
  poisoned-backend intentional leaks intact.
- **Multi-GPU Vulkan KV cache format selection** — `kv_ladder_fmts` now
  recognizes multi-GPU Vulkan backend names (`vulkan-pipeline`,
  `vulkan-tensor-parallel`, `vulkan-expert-parallel`) so named KV cache formats
  (`INFR_KV_TYPE_K` / `INFR_KV_TYPE_V`) are honored instead of silently falling
  back to `f16`.
- **Mistral tool-call ID normalization** — client-minted tool-call IDs
  (`call_…`, `toolu_…`, etc.) are now deterministically normalized 1-to-1 to
  nine-character ASCII alphanumeric IDs when rendering Mistral chat templates
  that require them, keeping already-valid IDs and non-Mistral templates
  unchanged.
- **CLI weight watches now track the loaded model's own handles** — exposed
  `SeamModel::weight_watch`, `ParallelSeam::weight_watch`, and
  `ChatModel::weight_watch` (backed by `WeightWatch::for_model`) and threaded
  them through `infr run`, `infr serve`, `infr multi`, `infr bench`, and
  `infr tune check`, eliminating the second file open/mmap and the rename race
  window between model load and watch creation.
- **Linear-time speculative `residual_dist`, `--min-p` CLI flag, and named
  `top_k` 400 errors** — indexed `residual_dist` by token ID in `infr-llama` so
  two full-vocabulary supports run in O(V) instead of O(V²) with identical order
  and tie-break behavior, added `--min-p` to `infr run` / `infr serve` /
  `infr launch` (`SamplingOpts`), and switched `top_k` request parsing in
  `infr-server` to `whole_number` so non-integer or string values return a 400
  naming `top_k`.
- **DeepSeek / GLM-DSA YaRN scaling metadata keys** — `Config::from_gguf` now
  reads `rope.scaling.yarn_beta_fast`, `yarn_beta_slow`, `yarn_ext_factor`, and
  `yarn_attn_factor` for `deepseek2`, `deepseek32`, and `glm-dsa` (matching
  `mistral4`/`mistral-large4` and current `llama.cpp`), preserving defaults when
  omitted.
- **`deepseek2` models with trailing MTP layers (such as GLM 4.7 Lite) now load
  cleanly** — allowed `nextn_predict_layers` on `deepseek2`
  (`n_layer = block_count - nextn_predict_layers`, skipping trailing `blk.{l}.*`
  and `nextn.*` tensors instead of refusing the file).
- **Multi-turn tool-call KV prefix reuse** — `ChatStream` holds pure leading
  whitespace (up to `REASONING_WS_MAX_BYTES`) before `<tool_call>` /
  `<|tool_call>` openers and settles it with the call instead of emitting a
  spurious whitespace `Delta::Content` (preserving it verbatim if the block
  fails to parse), preventing templates such as Qwen3 from inserting an extra
  newline after `</think>` and breaking Turn N+1 prefix reuse across
  `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`.
- **Gemma 4 `<eos>` stop and special-token handling**: treat `<eos>` as an
  end-of-generation and special control token on `gemma4` vocabularies even when
  `tokenizer.ggml.token_type` types it `NORMAL` (as in `gemma-4-E2B-it` and
  `gemma-4-12b-it` GGUFs while declaring `<turn|>` as `eos_token_id`), matching
  `llama.cpp` so generation stops on `<eos>` instead of printing literal `<eos>`
  text beside tool calls.
- **A `response_format` reply with `parallel_tool_calls: false` (or
  `disable_parallel_tool_use`) stops at its first tool call.** The request
  grammar now admits at most one call across tagged and Mistral formats (harmony
  already admitted one at most), so generation ends at the first call instead of
  generating dropped calls counted in `usage`.
- **A folded system message or a tool result is no longer lost with two
  templates.** The chat route probes whether the template renders a `tool`
  result (`infr_chat::renders_tool_result`, `OaiRenderer::renders_tool_result`)
  and, where it does not (rwkv-world), waits for the following user turn or a
  user turn of its own instead of folding the note into the dropped result. It
  also probes whether a system message between a call and its result loses the
  result (`infr_chat::renders_tool_result_across_system`,
  `OaiRenderer::renders_tool_result_across_system`) and, where it does
  (gemma-4), folds only the system messages inside that tool exchange
  (`infr_chat::fold_system_messages_in_tool_exchanges`), leaving other later
  system messages rendered in place.

## [0.12.0] - 2026-12-29

### Breaking

- **`infr serve` honours `parallel_tool_calls: false`**, which it ignored: the
  reply carries the first tool call only, generation stops once that call is
  complete (a bare-JSON call and a `response_format` reply run to their own
  end), and a value that is not a bool is a `400`. `infr_server`'s `ChatRequest`
  gains `parallel_tool_calls` and `GenParams` gains `single_tool_call`.
- **Reasoning on or off, and how hard, per chat request:** `infr serve` acts on
  `reasoning_effort` and `chat_template_kwargs.enable_thinking` of a
  `/v1/chat/completions` request, which it ignored: they override
  `sampling.think`, a bad value or a level the model cannot take is a `400`, and
  any other key of `chat_template_kwargs` that asks for something is refused by
  name
  ([`docs/server.md`](https://github.com/kryptic-sh/infr/blob/v0.12.0/docs/server.md#reasoning-per-request)).
  `infr_server`'s `ChatRequest` gains `reasoning_effort` and
  `chat_template_kwargs`, and `GenParams` gains `thinking` (`ThinkingAsk`).
  `infr_chat::render_chat_oai_thinking_with` takes `ThinkingVars` in place of
  the `enable_thinking` bool, so that a render can name a `reasoning_effort`
  too. What a chat template does with them is learnt by rendering it:
  `infr_chat::thinking_support`, `Thinking`, `Effort`, and
  `infr_llama::chat::OaiRenderer`'s `thinking_support`, `may_reason` and
  `render_as`.
- **`/v1/chat/completions` folds a later `system` or `developer` message** into
  the turn beside it where the chat template does not render one wherever it
  stands, as `/v1/messages` does. Such a request answered `400` with a template
  that raises on one (Qwen3.5), and lost the message without a word with one
  that drops it. Requests that worked give another prompt with a template that
  moves one to the front (DeepSeek R1 and V3.1) or takes one at some places only
  (`[user, system]` on gemma-3): each template gets one verdict, so that a
  conversation's prompt only grows. One such request is now refused:
  `[user, call, tool, system, user]` on Mistral-Small-3.2, which counted the
  system message as the assistant's turn, fails as the same chat without it does
  ("conversation roles must alternate"). With any of these templates, system
  messages that open the conversation are joined into one with a blank line,
  also where the template joined them itself (Hy3, without one). Templates that
  take a later one wherever it stands, and requests with none, get the same
  prompt as before
  ([`docs/server.md`](https://github.com/kryptic-sh/infr/blob/v0.12.0/docs/server.md#system-messages-inside-a-conversation)).
- **A chat template's refusal is repeated in part.** The `400` naming `messages`
  carries the template's message as one line of up to 512 characters, a cut one
  ending in `…`, and leaves it out where it reads as an unsupported parameter,
  which a client takes as "drop the field".
- **`infr compare` prints no ratio for a cell with slow reps:** a counted rep of
  either tool under half of that tool's fastest rep of the cell, counted or not.
  Its figures carry a `§`, the `--standard` ratio column and the end of the
  other modes' rows say `not comparable: slow reps` and name the tool, `--sweep`
  leaves the cell out of its ranking, and no MTP speedup is taken of such a
  figure. `--standard --json` gives such a cell a `null` ratio and gains
  `slow_rep_share` at the top, `not_comparable` in every cell, `slow_reps` in
  every side that ran and `fastest_t_s` in every round.
- **`infr_chat::OutputFormat` gains `Harmony`** and **`infr_chat::Marker`**
  harmony's `Start`, `End`, `Channel`, `Message`, `Constrain`, `Return` and
  `Call` (decoded as U+FDD5 to U+FDDB where a vocabulary has harmony's markers,
  and removed from every other reply as U+FDD0 to U+FDD4 are).
- **`infr_llama::tolerance::oracle::Mode` has a `Stored` variant**, for a
  reference cache that serves stored entries only, without the canary.
- **`SeamModel::bench_vulkan` takes a `rep_pause`**, the time it busy-waits
  before each rep, and `BenchPlacement` gains the field `rep_pause`.
- **`infr_core::graph::ArenaPlan::live_lower_bound` is a method**, not a field,
  so that planning an arena on every static forward no longer works it out.
- **`infr_core::precision::Phase` gains `Denoise` and `PrecisionReport` gains a
  `denoise` field:** a DiffusionGemma canvas step's dispatches are reported
  there, no longer under `decode`. A `match` on `Phase` needs a `Phase::Denoise`
  arm and a `PrecisionReport` literal the new field; its `Display` can print a
  third line, `denoise: …`. `Phase::ALL`, `Phase::name` and
  `PrecisionReport::phase_mut` are public, and the `precision` object of
  `infr tune check --json` has a `denoise` member.
- **`infr_llama::seam::GraphShape` gains `canvas_in_graph`:** whether the run's
  DiffusionGemma canvas steps held their norm and self-conditioning in the graph
  (Vulkan and Metal). A `GraphShape` literal needs the field (or
  `..Default::default()`, which keeps the CPU's host path), and
  `forced_logits_emulated` now builds the GPU run's canvas graph from it. An
  emulated CPU backend built by hand takes the same choice with
  `CpuBackend::with_canvas_in_graph`, which the runner reads through the new
  `Backend::asks_canvas_in_graph` (default `false`).
- **`Activation` gains `SwigluOai`, and `Op::MoeFfn` and `Op::MoeRoute` gain
  biases.** `Op::MoeFfn` has the new fields `router_b`, `gate_exps_b`,
  `up_exps_b` and `down_exps_b`, and `Op::MoeRoute` has `router_b`: a caller
  that builds either op sets them to `None`, and one that matches every field or
  every `Activation` adds them. The CPU backend computes them all. The Vulkan
  backend computes them for experts that are resident on one device. It refuses
  them when it compiles a graph for paged or expert-parallel experts, for the
  expert-parallel, tensor-parallel and pipeline backends, and for
  `Activation::SwigluOai` on a dense gated op. The Metal backend refuses them
  all. `infr_core::graph` gains `GatedFields`,
  `check_unimplemented_gated_fields`, `SWIGLU_OAI_ALPHA` and `SWIGLU_OAI_LIMIT`.
- **`infr_server::GenParams` gains `messages_api`, `thinking_beside_effort` and
  `unlisted_tools`**, set on the Messages route: the generator then leaves out
  reasoning the model cannot follow (`PreparedRequest::ignoring`) instead of
  refusing it, and lists `GenParams::prompt_tools` of the request's tools in the
  prompt. It also gains `stop_outside_reasoning`, set on that route too, which
  matches the stop sequences only outside the reply's reasoning; the chat and
  completions routes leave it off.
- **The tolerance gate accepts a model whose decode does not replay.**
  `infr_llama::tolerance::gate::Case` gains `decode_refusal`, the reason the
  backend is expected to refuse the replay for, and
  `infr_llama::seam::GreedyTail` gains `decode_refusal`, the reason it gave.
  `infr_vulkan::VulkanBackend::decode_refusal` reports it. `Case` also gains
  `emulated_prompts` (`gate::EmulatedPrompts`), the prompts scored against the
  emulated CPU reference too. Under an opt-in YaRN rope only the emulated gate
  applies, so a case that leaves prompts out of it is refused there.
- **`infr_llama::Config` gains the field `gpt_oss`.**
- **`infr_core::emulate::order::Order` gains `CoopmatXe1`**, the order in which
  the matrix unit of an Intel Arc A750 adds on its 8x8x16 tile; an exhaustive
  `match` on `Order` needs an arm for it. New beside it: `coopmat_xe1_step` and
  `coopmat_xe1_dot`.
- **`infr_core::emulate::quantize_summing`, `emulate::order::BlockSum`,
  `Quantized::sum` and `ReduceOrder::Int8Lanes`'s `block_sum` are gone.** The
  GPU quantizers store a block's sum as the integer sum of its codes, one value
  in every order: use `emulate::quantize`. `Quantized::sact` and `slo` changed
  meaning: `sact` is what a kernel reads for a block, the integer code sum times
  the f16 scale (`fuse_quant` keeps its f32 sum), and `slo` is the second codes'
  sum alone, no longer with what `sact` left of the block.
- **`infr_hub::Store::snapshot_file` is no longer public.** Look a file up with
  `Store::resolve_repo`.

### Added

- **OpenAI gpt-oss** (`gpt-oss`: gpt-oss-20b and 120b) loads and runs on the CPU
  and on one Vulkan device with its experts resident: attention sinks,
  alternating sliding-window layers, q/k/v and output biases and a biased routed
  MoE. Paged or streamed experts, expert, tensor and pipeline parallelism, and
  Metal refuse it. Its replies are read as OpenAI's harmony format
  (`docs/server.md`, "Harmony format"), in `infr run` and on both chat APIs: the
  `analysis` channel is reasoning, `final` and a `commentary` preamble are
  content, and a message `to=functions.NAME` is a tool call; no header or marker
  reaches the client. History goes to the template as llama.cpp puts it, and a
  forced `tool_choice` and `response_format` constrain the call or the `final`
  message, without reasoning first.
- **`infr serve` speaks Anthropic's Messages API:** `POST /v1/messages`, plain
  or with `stream: true` in Anthropic's events, and
  `POST /v1/messages/count_tokens`, with tool use, `thinking`, `output_config`
  and Anthropic's error shape. Claude Code can work on a model `infr serve`
  hosts
  ([Using Claude Code](https://github.com/kryptic-sh/infr/blob/v0.12.0/docs/server.md#using-claude-code)).
  A stream opens before the request has a slot and is pinged while it is quiet.
  An image becomes a note that the model cannot see it. A `document` or
  `search_result` block is read as its text, and a document that holds none,
  such as a PDF, becomes a note too. Claude Code's attribution line is left out
  of `system`. Stop sequences are matched only outside reasoning, and a system
  message inside `messages` takes `clear_at` and an effort of its own. Where the
  chat template takes a system message only at the start, a later one is folded
  into the turn beside it between `<system>` tags. A `thinking` or
  `output_config.effort` the model cannot follow is left out and logged once,
  not refused. Tool search works: a tool with `defer_loading` stays out of the
  prompt, and a `tool_reference` in a tool result is read as the named tool's
  definition and makes it callable, so the prompt's start stays the same. The
  API key is also taken from `x-api-key`, on every route that needs one
  ([`docs/server.md`](https://github.com/kryptic-sh/infr/blob/v0.12.0/docs/server.md#messages-the-anthropic-api)).
- **`infr compare --standard --json-out <FILE>`** keeps the `--json` object in a
  file while the run goes on, replaced whole before the first cell and after
  every cell, so that a run that is killed or crashes leaves what it measured.
  The object, on stdout and in the file, gains a `complete` flag: `false` while
  the run goes on, and where it was stopped, with the cells not measured listed
  as `not run: not reached` or `not run: stopped`.
- **`infr bench --rep-pause-ms`** busy-waits before each rep with no GPU work
  (Vulkan, off by default). The result line and `--json` show it where it was
  set.
- **One-row int8 decode GEMV for Q4_K and Q6_K weights (`mmv_mrow.m1_decode`;
  default `false`, on for discrete Intel Arc Xe1 (DG2) cards under Mesa ANV)**:
  decode takes a build of `native_mmv_mrow.comp` compiled for one row
  (`native_mmv_mrow_*_m1`) instead of the four-row one. On an Arc A750, the only
  card timed, the output is the same, and Qwen3-0.6B, Qwen3-1.7B and gemma-3-1b
  `Q4_K_M` decode 1.01 to 1.07 times as fast. Weights in other formats keep
  their kernels and their speed.
- **Warp-tile cooperative-matrix prefill GEMMs for `Q2_0` and `PQ2_0`**, behind
  the Vulkan tuning parameter `gemm.q2_warp@<format>` (`q2_0`, `pq2_0`; default
  `false`, no row sets it): the `native_gemm_warp` narrow, split-K and wide
  tiles and their fresh-accumulator twins (`gemm.coopmat_fresh_acc`), in place
  of the 64x64 `native_gemm_q2_0` / `native_gemm_pq2_0` tile. `infr tune show`
  and `tune list` print the two new lines, so the device's tuning hash changes.
- **The tolerance gate can take its runs from any device:**
  `infr_llama::tolerance::gate` gains the `Device` trait, the calls it answers
  (`CtxCall`, `ForcedCall`, `DriverCall`, `TailCall`), `Live`, which answers
  them as they are asked, `check_on`, which judges the runs a given device
  answers with, and `ask_on`, which asks a device for those runs and judges
  none.
- **A precision report serializes.** `infr_core::precision::PrecisionReport` and
  the types in it implement `Serialize` and `Deserialize`, in a format that is
  not stable, and `infr_core::precision::intern` gives the names in it their
  `'static` form. `infr_llama::tolerance::oracle` exports `encode_run`,
  `decode_run` and `weights_lines`, and `infr_vulkan` exports
  `resolve_infr_dev_index`.

### Changed

- **A resident Vulkan forward submits its first segment early**: once it holds
  `submit.early_dispatches` dispatches (a new tuning parameter, default 64, `0`
  = off) its open segment is submitted, so the GPU starts on it while the host
  records the rest. Short prompts and other short forwards are faster on an RX
  7900 XTX under RADV; output is unchanged. Paged forwards keep
  `paging.early_submit_dispatches`, and `device.submit_dispatches = 0` alone no
  longer means one submit per forward.
- **The CPU backend keeps its conversations' KV caches** (`INFR_DEV=cpu`,
  `infr run` and `infr serve` on a machine without a usable GPU): a turn reads
  only what follows the prefix its slot holds, where it read the whole
  conversation each time, and `cached_tokens` and `cache_read_input_tokens` say
  how much was reused. It has up to `kv.slots` slots, apart per API key where
  the GPU's are; each cache is sized to what its conversation has needed and
  grows, and another slot or a growth only takes memory the host can spare.
- **`infr bench` on Vulkan rounds its context up to a multiple of 256**, as
  `llama-bench`'s is, no further than `--ctx` or the trained context. Below
  `attn_flash.min_kv_deep`, a cell ending off the attention kernels' key tiles
  lost the coopmat kernel for its last chunk (split-K past 512 keys, the scalar
  kernel up to there), and a short decode took another kernel than it does now,
  so such figures recorded before do not compare with later ones. Contexts from
  that floor up were padded already. `infr compare` measures through the same
  bench.
- **`infr bench -d` prefills the depth once per cell** for recurrent (Qwen3.5,
  Qwen3.6, LFM3), sliding-window (gemma 3 and 4) and DeepSeek V4 models too,
  instead of before every rep: it copies the state the reps overwrite after the
  fill and restores it, on the CPU and Vulkan benches. On Vulkan a card without
  room for the copy, and paged or streamed weights, still refill, as the Metal
  bench does for the models it cannot truncate.
- **Planning a forward costs less host time:** each fusion pass looks the
  absorbed ops up only for an op of its own kind, and a prefill chunk's compile
  refuses decode replay at its attention rows without planning the KV fusions
  first.
- **Faster Q4_K_M prompts on discrete Intel Arc Xe1 (DG2) cards under Mesa ANV**
  (`gemm.dp4a_kq=false`, `gemm.mmq_wide=128x64`, `gemm.mmq_lo=true` on the 16
  formats other than `q2_0` and `pq2_0`): on an Arc A750, the only discrete card
  timed, Qwen3-0.6B, Qwen3-1.7B and gemma-3-1b-it `Q4_K_M` prefill level to 1.99
  times faster (`pp512` at depths 0, 16384 and 32768 and `pp2048` at depth 0),
  and Qwen3-0.6B's int8 prompts pass the 8,192-token deep-context accuracy check
  that the previous default failed. Other formats pay for it: Q4_0 and IQ4_XS
  prompts run at 0.79 to 0.80 of the previous speed at `pp512@d0`, 0.82 to 0.83
  at `pp2048@d0`, and 0.96 to 0.99 at 16k to 32k depth; Q8_0 at 0.94 to 1.01,
  and Q4_K_M prompts of 32 or 64 tokens at about 0.83. Set
  `INFR_TUNE=gemm.mmq_lo@q4_0=false` (or `gemm.mmq_lo@iq4_xs=false`) to keep
  that format on one code.
- **`gemm.mmq_lo` reads both activation codes in one `mmq` GEMM for `Q4_0` and
  `IQ4_XS` on the non-coopmat tier**: their dense 64x64 tiles gain `-DACT_LO`
  builds (`native_gemm_mmq_q4_0_lo`, `native_gemm_mmq_iq4_xs_lo`), where their
  two-code prefill ran the plain GEMM once per code and added the second output
  scaled. The one-code path is unchanged.
- **Vulkan: compute barriers name storage accesses only.** On a Vulkan 1.3
  device the barrier between dependent dispatches uses `synchronization2` and
  orders storage reads and writes, where it named every kind of shader read
  before. Mesa ANV answered the wider barrier with a second stalling flush of
  the constant and texture caches. Devices below Vulkan 1.3 keep the old
  barrier. Decode also covers the indirect-dispatch read once per set of
  arguments instead of on every layer's attention pass. On an Arc A750 (Mesa ANV
  26.3.3), decode is 1.6% to 6.4% faster in the nine cells measured, and prefill
  is level.
- **For library users: a generation the process's shutdown ends with an error
  returns `infr_core::Error::Aborted`**, not plain text: one stopped during its
  prompt's prefill, or inside a forward before its first token.
  `infr_core::shutdown::is_shutdown_abort` tells such an error from a failure,
  and `infr_core::shutdown::ensure_not_requested` returns it once a shutdown is
  requested. `SeamModel::bench_vulkan`, `bench_cpu` and `bench_metal` now return
  it for a run the shutdown reached.

### Fixed

- **AMD GCN cards (Polaris, Vega, Renoir) on RADV start on Vulkan again.** Since
  0.10.0 they were refused at init ("requires a pinnable subgroup size of 32 or
  64", range `[64, 64]`) and the command ended with `Error: vulkan init: …`: the
  driver lists no stage in `requiredSubgroupSizeStages` for them, their one
  width needing no pin. A device with a single width of 32 or 64 is now
  accepted, and no required size is chained to its pipelines.
- **Large activations no longer turn Vulkan int8 output into NaN or inf.** The
  quantizers stored each 32-element block's sum in f16, which is inf from about
  65520 (elements averaging about 2048, or one that large), and `Q4_K`, `Q5_K`,
  `Q4_1` and `Q5_1` weights subtract their minimum times it, in the dense int8
  GEMV and GEMM and in the MoE expert kernels. The sum is now stored as an exact
  integer. Int8 outputs on those formats change in the last bits, and decode is
  up to 0.5% slower on an RX 7900 XTX. Metal is not fixed, nor are the
  cooperative-matrix prefill GEMMs that read their activations as f16 (cast by a
  pass before them or in their own staging), which an element past 65504 still
  overflows: `Q4_K` among them, wherever the output count is a multiple of 128
  and the int8 cooperative-matrix GEMM is not taken (by default it is under
  AMD's Windows driver below RDNA4).
- **`qwen35` and `qwen35moe` GGUFs with merged DeltaNet weights load**, such as
  ggml-org's Qwen3.8-27B, which failed with
  `tensor not found: blk.0.attn_qkv.weight`. `attn_qkv_gate` and
  `ssm_beta_alpha` are read as `attn_qkv` and `attn_gate`, and `ssm_beta` and
  `ssm_alpha`, without a copy; `Gguf::tensors` lists the split names. The new
  `infr_gguf::qwen35_conv_channels` gives the rows of a DeltaNet `attn_qkv`.
- **Tool calls are read from a reply front to back.** Text quoted inside a
  call's arguments is no longer read as a call where the format marks where the
  argument ends, and calls written in different formats are returned in the
  order they were written. A `<|"|>` string that is never closed ends the
  reading of calls.
- **Faster prompts on dense models that nearly fill VRAM and no false KV-spill
  warnings.** When a dense model's weights stay resident on a driver with a live
  memory budget (`VK_EXT_memory_budget`), the prefill chunk height is now chosen
  from the free memory reported after the weights upload rather than pinned
  before the load. On drivers whose pre-load budget is lower than post-load room
  (such as Mesa ANV on i915), sessions whose whole KV cache fits in VRAM no
  longer stay stuck at a 128-row chunk or warn about a spill that does not
  happen. Because a taller chunk can arm the GPU submission splitter, which also
  turns off chained decode, replies deep in a long context can be slower: about
  2% on one model measured on one Intel Arc A750, and not measured on other
  cards.
- **A forced `tool_choice` and `response_format` switch reasoning off on a
  template that only `reasoning_effort: "none"` switches off**, which kept
  reasoning into the constrained reply's prompt: they were told
  `enable_thinking` alone.
- **A matched stop sequence stays one past the request deadline.** A reply that
  a stop sequence ended while the deadline passed was reported as cut by the
  length limit (`finish_reason: "length"`), on chat and text completions.
- **A stop of `infr serve` or `infr multi` no longer fails a reply that has
  tokens** when it arrives inside a Vulkan forward, diffusion-gemma included:
  the reply is sent with what it has, with `finish_reason: "length"`. A request
  the stop ends before its first token is answered `503` (`overloaded_error` on
  the Messages routes), or an error frame on a started stream, instead of a
  `500` or an empty `length` reply.
- **`infr serve` counts a request waiting to be prepared as waiting**
  (`infr_requests_waiting`, `/status`'s `requests.waiting`, the stats line's
  `queued`), where only the wait for a slot counted. The deadline warning of a
  streamed request now carries its `req` id.
- **`GET /status` and `GET /metrics` report device memory for Metal and
  DiffusionGemma models**, and a diffusion model's `ctx_per_slot` follows its
  session when a longer turn reopens it, once that turn ends, rather than
  staying at the size it first opened at.
- **`infr compare` starts both tools from an idle card at depth** on a Vulkan
  device. `llama-bench` restores its state before each rep with no shader work,
  so on a card that clocks down its reps started cold while infr's followed each
  other. infr's reps now pause as long as that restore, and the tables say so or
  say that it was not read. `--standard --json` gives each round a
  `rep_pause_ms`, `null` where infr's reps did not pause. Ratios at depth
  recorded before compare a busy infr with an idle llama.cpp.
- **`SIGINT` and `SIGTERM` stop `infr compare`.** It latched the signal and went
  on: a child that the signal ended was reported as that cell's error, and the
  next one started. Now no further process, retry or replacement run is started,
  and `--standard` still prints the whole plan, a cell cut in the middle keeping
  its whole rounds as `partial: stopped` with no ratio. The running child is not
  signalled; where only `compare` is, it waits for that run to end.
- **An interrupted `infr bench` or `infr compare` no longer reports a rate** for
  work the stop cut short.
- **`infr tune show` marks `memory.placement=system` a no-op on a single-heap
  integrated GPU**, as on a discrete one, and gives the reason. It printed plain
  `system` there, although the device uses `device_local`.
- **Vulkan refuses a graph whose bound buffers do not fit, before anything is
  recorded:** a tensor nothing binds, a buffer another backend allocated, one
  shorter than its tensor, and an op that writes a weight.

## [0.11.1] - 2026-12-28

### Changed

- **For library users: `infr_llama::diffusion::diffusion_generate` polls only
  your `should_stop` when you pass one**, so it must answer yes once the process
  is shutting down, as `infr_llama::sampling::abort_requested` (now public)
  does. Without one the function still polls the shutdown itself. The new
  `RequestCtx::cut_by_shutdown` says whether such a poll saw the shutdown. The
  signature of `diffusion_generate` is unchanged.

### Fixed

- **`infr serve` and `infr multi` close leftover connections when they stop.**
  Once no request is being prepared or generated, a connection with nothing left
  to write is closed after 3 seconds, and one whose reply its client is behind
  on after 30 seconds in which no byte of it is accepted, which a slow enough
  client can reach while still reading. On Windows that limit does not apply to
  a reply that isn't streamed: it is handed to the system at once, which
  delivers it after the server has closed the connection.
- **A reply cut by the server's stop finishes as `length`** on
  `/v1/chat/completions` and `/v1/completions`, streamed or not, instead of
  `stop`, which told the client the model had ended it. A forced tool call cut
  this way is answered with no call, not a `500`. On Vulkan, a stop that arrives
  while a forward is being recorded still fails the request.

## [0.11.0] - 2026-12-28

### Breaking

- **`infr compare --standard --json` lists each round's reps as objects.** A
  side's `rounds` entry is
  `{"reps": [{"t_s", "secs", "counted"}], "drift", "short"}` instead of an array
  of rates, a side gains `drift` and `short`, and the object gains
  `warmup_work_secs`, `max_run_reps`, `drift_max` and `depth_note`.
- **`infr_server` reports how a reply ended in full.** `Finish` gains
  `StopSequence` (the index of the request's stop sequence that fired) and
  `ContextFull`; `ChatOutcome` gains `reasoning_tokens` and `first_token` (the
  new `FirstToken`), and implements `Default`, as `Finish` does;
  `CompletionChoice` and `ChunkChoice` gain `context_full`, and `UsageInfo`
  gains `completion_tokens_details`.
- **A request whose client leaves is `result="cancelled"`** in
  `infr_requests_total`, logs one `request cancelled` line and is counted as
  `cancelled` in the periodic stats line. A hung-up stream was `ok` or `error`,
  an `ok` one with its tokens, and a hung-up non-streaming request or a queued
  one was not counted at all. A cancelled request adds nothing to the token
  counters or the latency histograms.
- **`infr serve` and `infr multi` need an API key or an allow list off
  loopback.** On a non-loopback `--addr` (`0.0.0.0`, `[::]`, a LAN address) they
  now refuse to start without one. Set `serve.api_keys` (`INFR_API_KEYS`), or
  list the names and addresses clients use in `serve.allowed_hosts`
  (`INFR_SERVE_ALLOWED_HOSTS=llm.example.com,192.168.1.10`); `*` accepts every
  name, as before. The list checks the name a client sends; only a key limits
  who may use the server. `infr_server`'s `serve`, `serve_listener` and
  `serve_multi` check the same; a caller that serves `build_router` itself runs
  the new `check_serve_config`.
- **A `500` no longer carries the error's text.** Replies and stream error
  frames hold a fixed message with a request id; the detail is in the server's
  log, in the lines whose `req` is that id.
- **The prefix cache is kept apart per API key when more than one key is
  configured.** Keys no longer reuse each other's cached prompts; set
  `serve.prefix_cache_per_key = false` to share one cache again. Metal
  speculative decoding and diffusion-gemma (on every backend) keep one cache and
  clear it when the key changes, so keys that take turns there lose the reuse.
  v0.10.0 ignored the setting on diffusion-gemma and refused it with Metal
  speculative decoding. `ServeCfg::prefix_cache_per_key` is now `Option<bool>`.
- **The `Host` check no longer accepts names under `localhost`** such as
  `app.localhost`. List the ones clients use in `serve.allowed_hosts`.
- **In the config file, each element of `serve.api_keys` and
  `serve.allowed_hosts` is one entry**: a comma no longer splits it, and
  `["none"]` is now an entry called `none` where it used to mean unset (leave
  the key out, or write `[]`). A host entry holding a comma is refused at
  startup. The other list settings read an array the same way, and a nested
  array is refused. So is a section written as anything but a table, such as
  `serve = 5` or `[[serve]]`.
- **A `tokenizer.json` beside a GGUF is refused** when its decoder cannot be
  streamed as it reads. A `ByteLevel` decoder may only be followed by `Fuse`;
  `ByteFallback` may only follow a `Replace` of `▁` by a space, and may only be
  followed by `Fuse` and then a `Strip` of one leading space.
- **`infr_chat::ChatStream::new` takes the model's `infr_chat::OutputFormat`**
  as a third argument, which says how the reply's calls and reasoning are
  marked. `Tagged` where there is no template.
- **`infr_llama::chat::Chat::new` takes the model's `infr_chat::OutputFormat`**
  as a third argument, so that the chat keeps a reply's reasoning out of its
  history. `output_format_of` reads it from the model's file; `Tagged` where
  there is no template.
- **`Op::RmsNormAdd` gained `scale: f32`**
  (`dst = (dst + rmsnorm(x) * weight) * scale`); `scale == 1.0` leaves the
  arithmetic unchanged.
- **`Op::MoeSharedExpertAdd::gate` is now `Option<TensorId>`**: `Some` is
  qwen35moe's sigmoid gate and `None` is Llama4's plain `moe + shexp` sum.
- **`infr_server::ContextLengthExceeded` holds the counts, not a message.** Its
  `message` field is replaced by `input`, `maximum`, `prompt_tokens` and `reply`
  (the new `infr_server::RequestedReply`); `to_string()` gives the text a client
  is told. The constructors are unchanged.
- **`infr_server` builds on axum 0.8.** `build_router` returns an axum 0.8
  `Router`, so an embedder that mounts it must take axum 0.8 as well. axum 0.8
  drops `axum-core`'s `async-trait` dependency and adds a generic `Listener` for
  `axum::serve`.
- **`top_p` nucleus cutoff now runs on raw probabilities before `temperature`**
  across CPU, Vulkan, and Metal, matching `llama.cpp` instead of Hugging Face
  `transformers` (where `temperature` was applied first, keeping fewer tokens
  below `temperature = 1.0`). Note that `arch_sampling` defaults come from
  Hugging Face `generation_config.json` files.
- **`infr_llama::Config::eos` is now `Option<u32>`**, and
  `infr_chat::render_chat_jinja`, `render_chat_oai`, `render_chat_oai_thinking`
  and `render_chat_user` now take `eos: Option<u32>`. Added
  `infr_llama::Config::is_eos` for checking whether a token id ends generation.
- **`infr_chat::ChatMessage` gained `pub reasoning_content: Option<String>`**
  (already `Default`).
- **Typed `ToolChoice` enum (`infr_chat::ToolChoice`, re-exported from
  `infr_server`)**: `ChatGenerator::{chat, prepare, chat_prepared}`,
  `infr_llama::grammar::{ToolConstrainer::constraint, forces_tool_call}`, and
  `infr_llama::chat::OaiRenderer::tool_constraint` now take
  `Option<&ToolChoice>` instead of `Option<&str>`.
- **The activation recycler is removed.** `kernels.vulkan.act_recycle_mib`
  (`INFR_ACT_RECYCLE_MIB`), `memory.act_pool_max_mib`, and
  `VulkanBackend::activations_held` are gone. Activation buffers are allocated
  directly or in the planned activation arena, and batched MoE routing and
  DeltaNet split-scan scratch now use `ScratchPool`. `VramInfo::held` now counts
  only the pool's empty device-local blocks.
- **Known-defect scoping sees integrated GPUs and device ids.**
  `infr_llama::seam::ForcedLogits` gains `pub device_integrated: Option<bool>`
  and `pub device_id: Option<u32>`, and
  `infr_llama::tolerance::known_defects::RunEnv` and `DeviceScope::Targeted`
  each gain `integrated` and `device_id`. Code that builds these by field, or
  matches `Targeted` without `..`, needs the new fields.
- **`/v1/chat/completions` refuses what it cannot give** instead of answering as
  if it were not there: `functions`, `function_call` (other than `"none"`),
  `modalities` with `"audio"`, `audio`, `web_search_options` and `moderation`
  answer `400` with `unsupported parameter` and the field's name, as do a
  message with role `function` or a `function_call`. A message role other than
  `system`, `developer`, `user`, `assistant` or `tool` answers `400` naming
  `messages[i].role`.
- **`infr_server` types gained fields.** `ChatRequest` has `functions`,
  `function_call`, `modalities`, `audio`, `web_search_options` and `moderation`,
  `ChatMessageDto` has `function_call` and `reasoning_content`, and `ModelCard`
  has `created` and `context_length`.
- **`infr_llama::Config` gained `pub rope_yarn_attn_factor: f32`**
  (`rope.scaling.yarn_attn_factor`). Code that builds `Config` field by field
  needs it.
- **`infr_llama::seam::ForcedOn` has a new variant, `Metal`.** Code that matches
  it without `_` needs the new arm. Off macOS a run on it is an error.
- **`infr_core` types gained variants and fields.** `graph::Op` has `ActQuant`,
  `HadamardPerm` and `Penalties`; `Rope` gains `x_off` and `bias`, `QkNormRope`
  `x_off` and `x_head_stride`, `WriteKv` `src_off`, `src_stride` and `bias`, and
  `Sample` `min_p`. `Capabilities` gains `gpu_penalties` and
  `gpu_sample_full_vocab`, and `emulate::order::Order` has `BlockedFma`. In
  `infr_core::fusion`, `LinearAddCfg`, `FusionCfg` and `FusionPlan` gain fields,
  and `kv_write` changes type in both (`Option<KvWriteMode>`, `KvWrite`). The
  config structs gain a field for each new setting. Code that builds these by
  field or matches them without `..` or `_` needs updating.
- **`infr_vulkan::Recorder` methods changed signature**: `hadamard`,
  `rmsnorm_add`, `sample_topk`, `sample_topk_chain`, `linear_native_mrow`,
  `linear_native_mrow_at`, `matmul_fma_at`, `qk_norm_rope`, `qk_norm_rope_at`,
  `qk_norm_rope_dyn`, `qk_norm_rope_dyn_at`, `deltanet_chunked`,
  `deltanet_chunked_split`, `deltanet_seq_split` and `moe_shared_expert_add`,
  which now also returns a `Result`.
- **`infr serve` refuses two requests it used to take**, with `400`:
  `stream_options` without `stream: true`, on `/v1/chat/completions` and
  `/v1/completions`, and a `tool_choice` string other than `auto`, `none` or
  `required`, where a function's bare name used to force that tool.

### Added

- **FlashAttention-2 prefill at head dim 256 on cooperative matrices** (Vulkan,
  `attn_flash_own_bm16_hd256`): causal prefill with a bound f16 K/V takes a
  build with 16 query rows a tile, and `attn_flash_combine` merges its split-K
  partials; shapes outside the flash gates still fall through to the other
  tiers. `attn_flash.hd256` (default `true`; `INFR_TUNE=attn_flash.hd256=false`)
  switches it off, for A/B runs and for a device where it loses.
- **A reply cut by a full context says so.** Its choice carries
  `"context_full": true` beside `finish_reason: "length"`, on
  `/v1/chat/completions` and `/v1/completions`, whole and streamed.
- **`usage.completion_tokens_details.reasoning_tokens`** on
  `/v1/chat/completions` counts the reply's tokens inside its reasoning; it is
  left off a reply without reasoning. `infr_chat::ChatStream::reasoning_tokens`,
  `infr_llama::sampling::RequestCtx::{with_reply_tokens, token_generated, take_reply_tokens, first_token}`
  and `infr_server::StopMatcher::matched` are what it and the other facts of a
  reply's end are read with.
- **Mistral Small 4 (`mistral4`) support:** the arch string joins the
  `deepseek2` family (MLA, YaRN, group-limited MoE and shared expert). As in
  llama.cpp it takes the generic YaRN factor rule and reads
  `mistral4.rope.scaling.yarn_beta_fast` / `yarn_beta_slow` / `yarn_ext_factor`
  / `yarn_attn_factor`, and the fused `ffn_gate_up_exps` expert bank its
  converter writes. Covered by synthetic files only, compared on the CPU with
  llama.cpp's logits and with infr's own `deepseek2` path. It has not been run
  from a real file, and GPU runs of one may overflow on large expert
  activations. Prompt reading is slow, as on every latent-attention model.
- **Mistral's tool-call and reasoning format** (`[TOOL_CALLS]name[ARGS]{json}`,
  `[CALL_ID]`, `[THINK]…[/THINK]`) is read by `infr serve` and `infr run` for a
  model whose template writes it: streamed calls, parallel ones included,
  reasoning split from content, forced and `required` tool choice,
  `response_format` with tools, and `reasoning_content` replayed as `thinking`
  blocks where the template takes them. These markers are control tokens, which
  a reply left out, so a call reached the client as its name and arguments in
  `content`. New `infr_chat::{OutputFormat, Marker, MarkerIds, strip_markers}`,
  `output_format_of` and `ToolConstrainer::for_format`. For a vocabulary with
  `[TOOL_CALLS]` and `[ARGS]`, the pieces of `ChatModel::generate` and
  `Chat::turn` hold the markers as the noncharacters of `infr_chat::Marker`.
  Those code points, U+FDD0 to U+FDD4, written as text are removed from every
  model's reply and from `stop` strings. The `mistral3` architecture
  (Ministral 3) does not load yet, so this applies to these templates on a
  supported architecture.
- **Fewer GPU dispatches per layer on DiffusionGemma, Gemma 4 and the
  shared-expert MoE models (`qwen35moe`, `llama4`)**: neighbouring norm, scale,
  gate, residual-add and routing steps now run in one kernel.
- **`gemm.kq_fma` takes five more weight formats.** The fp32 quantized-weight
  prefill GEMM (`native_gemm_kq_fma`) has tiles for Q5_0, Q8_0, Q4_1, Q5_1 and
  IQ4_NL, and takes an `in_f` (and weight offset) that is a multiple of 32 for
  them and for Q4_0, so gemma-3's 1152 and Qwen2.5's 896 fit. Q4_K and Q6_K keep
  the multiple-of-256 rule. Split-K slices of the 32-element formats are whole
  32-element blocks, so with the parameter set a Q4_0 Linear can split into more
  slices than before. The parameter stays off by default.
- **Fused DeepSeek MLA and V3.2 indexer kernels on Vulkan and CPU**:
  `mla_kv_norm_rope_write`, `indexer_kv_write`, `rope_gain`, and
  `lightning_indexer_mask` collapse the MLA key-row, indexer key/query, and
  indexer top-k mask chains into single dispatches.
- **Opt-in GPU-resident paged-MoE decode handoff (`moe.paged_decode_handoff`,
  default `false`)**: a small-m paged layer whose unrouted experts are not all
  resident records a GPU hit-check (`moe_paged_hit`) over the router's routed
  ids against the layer's frozen LUT tape window and gates its paged expert
  GEMVs through indirect dispatch. A full hit skips the synchronous router-id
  readback; a miss zeroes the GEMV workgroups, rolls the forward's written KV
  rows and recurrent state back from a snapshot, and reruns the synchronous
  `execute_static` path. Scope: dense F16/F32/BF16 `WriteKv` caches plus
  recurrent state; a quantized KV cache declines the handoff.
- **Vulkan KV-write fusions for Q8_0 K caches and V-norms**: `plan_kv_write` now
  fuses `QkNormRope`/`Rope` into a planar Q8_0 K cache (with SWA ring handling),
  fuses Gemma4's unit-weight V-norm `QkNorm → WriteKv` (folding a dead `Copy` of
  the raw K projection), and collapses Llama4's `Rope → QkNorm → WriteKv` chain
  into one kernel; fused writes stay bit-identical to the unfused paths.
- **Faster decode attention on discrete Intel Arc Xe1 (DG2) cards under Mesa
  ANV** (`attn_decode.short_pipeline`, `hd128` there by default): on an Arc
  A750, the only discrete card timed, Qwen3-0.6B, Qwen3-1.7B and Qwen3-8B Q4_K_M
  decode 1.06 to 1.35 times faster (`tg64`, depths 0 to 32k; 8B to 16k), with
  output unchanged bit for bit. It applies at head size 128 with two query heads
  a workgroup.
- **Vulkan EXL3 multi-row GEMV (`exl3_mmv_mrow_w{1,2,4}` for `m = 2..=8`)**:
  added `-DMROW` to `exl3_mmv.comp` so small multi-row EXL3 projections (`2..=8`
  rows) decode each trellis tile once per `(kt, strip)` and multiply all active
  rows in registers, skipping `exl3_dequant`, the `W_hat` scratch buffer, and
  `float_linear` while matching per-row `exl3_mmv` bit for bit.
- **16-wide AVX-512F F16 and BF16 CPU dots on x86_64.** On a CPU with AVX-512F,
  `Op::Linear` and MoE router and expert GEMMs over F16 and BF16 weights sum 16
  lanes wide over f32 activations, so their last bits differ from the narrower
  tiers'; `CpuBackend::reference()` and `kernels.cpu.max_tier=avx2` keep the
  8-lane order.
- **Under `memory.placement=system`, Vulkan can use the mapped model file as
  weight memory** instead of copying it (`VK_EXT_external_memory_host`). A
  weight the driver, its alignment or a memory limit refuses is copied to system
  memory. `infr_core::Backend::import_weight` is the new method.
- **Strictly bit-identical CPU op fusion (`kernels.cpu.fuse` / `INFR_CPU_FUSE`,
  default `true`)**: `CpuBackend::compile` now returns a `CpuPlan` that plans
  per-tensor `Q8`/`Q8x32` activation caching, fused
  `RmsNorm`/`GatedAct`/`GatedActFused` quantization in L1, decode and prefill
  `Linear + Add`, `Add + RmsNorm`, `RmsNorm + Add`, and `MoeFfn + Add` while
  keeping the IR graph unchanged and automatically bypassing fusion under
  emulation or observation taps.
- **`--chat-template-file <PATH>`** on `infr run` and `infr serve`, backed by
  config key `chat.template_file` (`[chat]` in `infr.toml` / `--set`) and
  `INFR_CHAT_TEMPLATE_FILE`: replaces a model's embedded
  `tokenizer.chat_template` (and lets models without one run). The file is read
  and syntax-checked once at startup (UTF-8, ≤ 256 KiB), surfacing errors that
  name the path. `infr-chat` adds `load_template_file`, `TemplateFileError`,
  `CHAT_TEMPLATE_BYTES_MAX`, and `render_chat_{jinja,user,oai_thinking}_with`.
- **One man page per subcommand (`--man-dir <DIR>`):** writes `infr.1` and
  `infr-<sub>[-<sub>].1` for every visible subcommand via
  `clap_mangen::generate_to`, before reading config, initializing logs, or
  touching the GPU (`--man` still prints the root page to stdout). Packaging
  metadata (`man = "dir"`) and the GitHub Release completions/man archive now
  ship the full directory.
- **Cached prompt token counter and latency histograms on `GET /metrics`**:
  added `infr_prompt_tokens_cached_total` (counter) and Prometheus histograms
  `infr_time_to_first_token_seconds` and `infr_request_duration_seconds`.
- **Vulkan `memory.placement` (`auto | device_local | system`) for integrated
  GPUs**: weights, KV cache, activations and pager arenas can be placed in
  host-visible system memory on two-heap integrated GPUs, falling back per
  allocation to device-local memory when the system heap fills. `auto`, the
  default, is `device_local` on every device; `system` is opt-in and switches
  off MoE paging, dense layer streaming and the host tier.
- **Weights load straight into video memory on discrete GPUs with a full-size
  Resizable BAR** (`memory.upload = auto | direct | staged`, default `auto`),
  with no staging copy. `direct` also writes through a small BAR window, falling
  back when it is full. Under `auto`, a buffer that does not fit, and any device
  without such a BAR, goes through a staging buffer in system memory, as
  everything does under `staged`.
- **`infr compare` forwards configured KV cache types (`-ctk` / `-ctv`)**:
  `kv.type_k` / `kv.type_v` (e.g. `--set kv.type_k=q8_0 --set kv.type_v=q8_0`)
  reach `llama-bench`, `llama-cli` and `llama-diffusion-cli` as `-ctk` / `-ctv`,
  omitted for unset/`f16`; formats llama.cpp cannot hold (`turbo*`) are refused.
  `infr` can still fall back to `f16` (Metal mixed caches, MLA), and the
  `--standard` provenance records each tool's actual KV formats.
- **Vulkan int8 multi-row MoE id-GEMV (`native_mmv_id_multi`)**: added a dp4a
  id-indexed expert GEMV for small-batch `Op::MoeFfn` (`rows > 1`, at or below
  `moe.small_m`), quantizing the shared activation once across gate and up.
  `native_mmv_id_multi.comp` builds for `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0`;
  `Op::MoeFfn` currently wires `Q4_K` banks (`rows > 1`) when `caps.i8_dot` and
  `moe.int8_experts` are on, while decode (`rows == 1`) and the paged
  small-batch arm stay on the float id-GEMV.
- **Vulkan `Add + RmsNorm` and `MoeFfn + Add` op fusions**: `Op::Add` into
  `Op::RmsNorm` now runs one `add_rmsnorm` kernel (with `-DWIDE` and `-DQ8`
  builds), and a following residual `Op::Add` folds into `Op::MoeFfn`'s
  epilogue. `moe_accumulate` and `moe_accumulate_scaled` dropped the separate
  zero-fill and overwrite `dst`, and all three (`moe_accumulate`,
  `moe_accumulate_scaled`, `moe_scatter_reduce`) gained `-DUSE_RES` residual
  epilogues.
- **Vulkan int8 prefill GEMMs for Bonsai 1-bit and ternary formats (`Q1_0`,
  `PQ1_0`, `TQ1_0`, `PTQ1_0`)**: added dp4a `mmq` dense tiles
  (`native_gemm_mmq_*`), wide low-register tiles (`native_gemm_mmq_wide_*`), and
  int8 cooperative-matrix K-quant prefill GEMMs (`native_gemm_i8cm_*`) for these
  formats.
- **`GET /v1/models/{id}`** returns one model's card, or `404`
  `model_not_found`. An `org/repo:quant` id needs no escaping.
- **Model cards carry `created`** (when the server started) **and
  `context_length`**, the tokens one request may use, prompt and reply together.
  `infr_server::ChatGenerator` gained `context_length`, `None` by default.
- **A fixed clock for chat templates**:
  `infr_chat::{render_template_at, render_chat_jinja_at, render_chat_user_at}`
  (and the `_with_at` forms) and `infr_llama::SeamModel::render_chat_at` take
  the time `strftime_now` reads.
- **`infr_server::serve_listener`** serves on a `TcpListener` the caller has
  already bound.

### Changed

- **The `tekken` and `pixtral` pre-tokenizers split as llama.cpp does**, not as
  the regex in Mistral's `tokenizer.json`: only ASCII letters have a case, so a
  run such as `ПриветМир` or `éAb` stays one pre-token. Ids are unchanged on the
  Ministral 3 vocabulary; a vocabulary with merges across such a boundary now
  gets llama.cpp's ids.
- **`gemm.kq_fma`'s tile sums differently.** `native_gemm_kq_fma` sums each
  32-element run from zero and adds the run sums in order, where one running sum
  went over `k` in each split-K slice. This reaches the existing Q4_0, Q4_K and
  Q6_K tiles too, so their last bits change with the parameter on.
- **The last bits of `rmsnorm`, `layernorm` and `qk_norm_rope_interleaved`
  output can differ.** Their mean square (`layernorm`'s variance) plus `eps` is
  now `precise`, so that builds of a norm that must agree round it alike, and
  `glslc` carries that back to the squares and the row sum, which a driver may
  no longer contract.
- Fused-QKV prefill consumers (`QkNormRope`, `Rope`, `WriteKv`) read their
  strided slices directly, and Qwen2/2.5 Q/K/V biases fold into the Rope/WriteKv
  prologues on CPU and Vulkan.
- **The `KvQ8` tolerance row of `Ternary-Bonsai-2-2B-PQ2_0.gguf` takes a cosine
  of 0.9999**, the `Q2_0` file's, where it asked 0.99996: the RX 9060 XT under
  RADV measures 0.999948, inside every other bound of the row. `infr tune check`
  judges that file by it.
- **`Ternary-Bonsai-2-2B-PTQ1_0.gguf` and `Bonsai-1.7B-Q1_0.gguf` have `Int8`
  tolerance rows.** `infr tune check` and the tolerance gate held their int8
  runs to the `Float` row, which they could not meet; they now judge them by the
  `Int8` one and add the `gpu-float` and `gpu-float-ub32` runs against the
  `Float` row.
- **Vulkan producers quantize their own activations.** The kernels that feed an
  int8 `Linear` (RMSNorm, alone or fused with `Add` or a gate, the gated
  activations, `head_gate`, the short convolution, Hadamard, attention combine
  and MoE FFN) now write the Q8 blocks in the same dispatch, so the separate
  `quant_q8` pass is skipped. This covers decode and several of them in
  multi-row prefill; the wide RMSNorm and attention combine builds are
  decode-only. `rmsnorm.fuse_q8` (default `true`) switches the RMSNorm ones, and
  `rmsnorm.fuse_q8_max_dim` (default `1024`) bounds their width in batches below
  `rmsnorm.fuse_q8_wide_min_rows` rows (default `32`), one row included. The
  int8 blocks and scales are bit-identical to `quant_q8` of the fused output,
  which can differ in its last bits from the separate norm's where a wide Q8
  build replaces the narrow `rmsnorm`.
- **Vulkan `Linear + Add` fusion now covers streamed decode weights, multi-row
  GEMVs and supported prefill GEMMs**: dense streamed decode weights route
  through the arena-addressed `_at` residual recorders instead of unfusing;
  `native_mmv_mrow`, `native_gemv_mrow` and `exl3_mmv_mrow` gain row-indexed
  `-DUSE_RES` epilogues (`m = 1..=16`); dense `mmq`, `fma` and
  cooperative-matrix (`native_gemm_warp`, `native_gemm_i8cm_kq`) prefill GEMMs
  gain residual epilogues, and `LinearAddCfg::allow_prefill` is enabled for
  Vulkan, with routes lacking a residual build keeping the same pair unfused. A
  one-row EXL3 projection folded by `exl3_mmv.fuse_had` takes its trailing
  residual add too.
- **Discrete AMD RDNA3 under Mesa RADV lowers the flash-attention entry floors
  to `attn_flash.min_rows = 4` and `attn_flash.min_head_rows = 16`** (new row
  `radv-rdna3-flash-few-rows`): `pp4` at 16k / 32k depth rises +40.0% / +54.5%
  on Qwen3-0.6B, +13.2% / +35.4% on Qwen3-1.7B and +48.7% / +122.5% on Qwen3-8B;
  on these models `pp2`, `pp8` and `pp512` take the same route as before.
- **`flash_fold_plan` steps `bm` down to fill compute units, the discrete AMD
  RDNA3 RADV class row `radv-rdna3-mrows-gqa4` (`integrated = false`) sets
  `attn_mrows.gqa_heads = 4`, and the RX 7900 XTX RADV device row
  `radv-rx7900xtx-decode-gqa-ladder` sets
  `attn_split.decode_gqa_heads = "auto"`**: folded flash attention now admits
  high-GQA / low-`nkv` shapes, the rows-batched prefill shares K/V across 4
  heads (bit-identical to 1), and decode steps `1@0;2@1;4@4` against the 96 MiB
  last-level cache (bit-identical across `1`, `2` and `4` as measured on that
  card under Mesa RADV).
- **Vulkan MoE `small_m` `native_gemv_id_multi_sg` serves `rows > 1`**: subgroup
  id-GEMV now takes multi-row MoE small-m dispatches with `Split::WideGrid` work
  splitting, with GPU parity coverage for `Q6_K`, `Q5_K` and `IQ3_S` at rows 1,
  2, 4 and 8. `Q4_K` banks take the int8 kernel instead where `moe.int8_experts`
  is on and the device has int8 dot products.
- **On-device repetition, presence, and frequency penalties (`Op::Penalties`)**:
  added `Op::Penalties` with `Capabilities::gpu_penalties` (enabled on Vulkan
  and CPU) and a device token history buffer (`penalties.comp` /
  `hist_log.comp`), keeping penalized decode requests (without `logit_bias`,
  grammar constraints, or `logprobs`) on the GPU sampling and chained-decode
  paths instead of downloading logits every token.
- **On-device `min_p` sampling across CPU, Vulkan, and Metal**: `Op::Sample` now
  carries `min_p` and applies `min(maxl + ln(min_p), maxl)` on raw logits before
  temperature (always keeping the top token), enabling GPU sampling and chained
  decode for `min_p > 0` requests under both bounded `top_k` and full-vocabulary
  `top_k = 0` (even with `top_p = 1.0`, falling back to host only on candidate
  overflow). Full-vocabulary `top_k = 0` samples on the device on Vulkan and on
  the CPU backend; Metal needs a bounded `top_k` and samples `top_k = 0` on the
  host.
- **Full-vocabulary GPU `top_p` sampling (`top_k = 0`) and host sampling
  allocation cleanup**: Vulkan `Op::Sample` (`sample_topk.comp`) now supports
  `top_k = 0` with `top_p < 1.0` on-device (including chained decode for
  stateless KV models), reducing per-workgroup `(max, sum_exp)` pairs for the
  full-vocabulary denominator and falling back to host sampling only when the
  nucleus overflows `SAMPLE_KMAX`; on the host path, `Penalties::apply` now
  tracks repeat-window multiplicities without a per-token `HashSet` allocation
  and full-vocabulary `truncated_softmax` reuses thread-local scratch buffers.
- **Vulkan planned activation arena enabled by default (`memory.act_arena`)**:
  static Vulkan forwards now pack used `Internal` activation tensors and
  op-internal `ScratchPool` scratch into one lifetime-planned arena buffer
  instead of allocating one buffer per tensor (falling back to `Internal`-only
  or separate buffers when a forward exceeds `maxStorageBufferRange`), and
  placement's `dense_act_reserve_at` sizes the activation reserve from the
  planned arena peak. Bit-identical across all tested model families while
  cutting the activation reserve by ~55% on Qwen3-8B and ~64% on Qwen3-30B-A3B.
- **F16 decode and steps of up to 16 rows on Vulkan read their weights in wide
  loads**, where a row is a multiple of 32 wide and the device can fix the
  subgroup width at 32 or 64. `gemv.f16_rows` (default `1`) sets the builds used
  for up to 8 rows. These kernels and their BF16 twins now fix that width.
- **Vulkan paged MoE whole-layer A/B ReBAR prefill streaming**: `touch_all`
  prefills now stage one whole expert layer directly into alternating halves of
  the host-visible paged staging ring when the layer fits one half and the ring
  is device-local (ReBAR/UMA), overlapping CPU writes with the previous layer's
  GPU execution and dispatching non-LUT expert kernels via contiguous BDA
  addressing; `ExpertBytes::Mmap` and bounded-RAM `ExpertBytes::Host` sources
  both work, and layers that do not fit or a non-ReBAR ring keep the existing
  per-expert ring/LUT path.
- **Metal writes its f16 KV cache from the RoPE kernels and runs
  `Op::RmsNormAdd` on the GPU** instead of in a host loop. The experimental
  `kernels.vulkan.delta_strided` (`INFR_DELTA_STRIDED`, still off by default)
  now covers DeltaNet prefill as well as decode.
- **`GET /status` and `GET /metrics` report the device and context per slot of a
  single-slot server** as well, and host memory on the CPU backend, without
  waiting for a running generation.
- **CPU kernels for more formats use SIMD**: x86_64 dots for the ternary and
  1-bit formats (`TQ2_0`, `TQ1_0`, `PTQ1_0`, `Q1_0`, `PQ1_0`), `Q2_0` / `PQ2_0`
  codes unpacked without allocating, and an AVX-512 VNNI tier for `IQ4_XS`. The
  worker threads' shared counters no longer share a cache line.
- **Reworked Vulkan kernels and graph planning.** 1-bit and ternary files
  (`Q1_0`, `PQ1_0`, `TQ1_0`, `PTQ1_0`) now decode with int8 activations on
  devices with int8 dot products. F16, BF16 and F32 prefill without a
  cooperative matrix gets wider matmul tiles, Q4, Q5, Q6, Q2 and IQ4 prefill and
  the `attn_kv` attention read weights and keys in wider loads, single-split
  flash prefill skips its combine pass, DeltaNet decode and Hadamard use less
  shared memory, and graph planning no longer grows with the square of the op
  count.
- **Some short prompts, and two cells deep in a session, are slower than in
  0.10.0**, as measured with `infr bench` on an RX 7900 XTX under RADV (Q4_K_M):
  4-token prompts on Qwen3-1.7B by about 7% and on Qwen3-8B by about 5%, and at
  16,384 tokens of depth gemma-3-1b's 4-token prompts by about 15% and
  Qwen3-1.7B's 512-token prompts by about 5%.

### Fixed

- **`infr compare` no longer counts a tool's slow start.** `llama-bench`'s first
  reps can be far slower than the rest, which made short cells' ratios too high
  (#199). Both tools' reps are now treated by one rule: at depth 0 the leading
  reps up to 1 s of timed work are left out, at depth the first, `-r` is the
  least number counted, and at depth 0 short reps are counted at least 20 times.
  A figure is the mean of its runs' means, the details table of `--standard` and
  the other modes' tables show each tool's first rep beside it, and a run whose
  halves differ is marked. The tables say that a ratio at depth may flatter infr
  on a card that clocks down while `llama-bench` restores its state. Ratios
  recorded before include the left-out reps.
- **GGUF files written by llama.cpp 1.2.0 and later now load.** They were
  refused with
  `weight token_embd.weight has shape [2048, 102400, 1, 1], but this model's metadata implies [2048, 1]`,
  or the same for `output.weight`. llama.cpp's C++ code, `llama-quantize`
  included, now writes all four dimensions of every tensor, and infr took the
  last 1 for the vocabulary. The trailing 1s of a four-dimension shape are now
  dropped as the file is read; a shorter shape is kept as written.
- **Latent attention's GPU work is split into several submits** (Vulkan:
  `deepseek2` and `deepseek32`). `mla.comp` carried no cost estimate, so a whole
  forward could go in one submit past the driver's 2 s limit: a 512-token prompt
  of GLM-4.7-Flash (a `deepseek2` file) lost the device on an RX 9060 XT under
  RADV, where the same prompt now completes. Prompt reading on these models is
  still slow.
- **The time to first token ends at the first generated token** on every
  generation route, in place of the first piece of reply: a reply of tool calls
  only reported about its whole duration, since its calls arrive as generation
  ends, and its completion line now reports its decode speed. Diffusion models,
  which generate a block at a time, log no decode speed.
- **DeepSeek latent attention no longer loses accuracy at depth on AMD's Windows
  driver 26.12.1 (Vulkan, `mla.sg_enabled`)**: on an RX 9060 XT it added the
  keys' weights up in another order, which made the kernel's rounding error
  about five times as large at 4,096 keys. The `mla_sg*` kernels now fix the
  order.
- **DeepSeek rope keys read as llama.cpp reads them.** On `deepseek2`,
  `deepseek32` and `deepseek4`, a `rope.scaling.original_context_length` of 0
  falls back to the trained context. On `deepseek2` and `deepseek32`, a rope
  factor that is not a finite positive number (unless the scaling type is
  `none`), or a magnitude or score scale that overflows, is refused at load.
- **`deepseek2` files with a fused `ffn_gate_up_exps` expert bank load.** The
  bank was looked for only as the split gate and up pair, so a file in the form
  llama.cpp's Mistral Small 4 converter writes failed.
- **Longer prefill chunks on Vulkan devices without the 16x16x16 f16 cooperative
  matrix**: with the default f16 KV cache and `nc_fa` on, the activation reserve
  no longer charges models for an attention score tile these devices never
  allocate, so long-context models that were charged it keep a taller prefill
  chunk.
- **Saving Metal pipeline caches from several backends at once (`infr-metal`)**:
  a program that embeds `infr-metal` and saves the pipeline caches of several
  Metal backends at the same time could crash or fail with "cannot pack". The
  saves now take turns.
- **Float Q4_K decode GEMV on 8-lane subgroups**: the default single-row kernel
  (`native_q4k_rm2_reg`, with its residual build) had shared slots for subgroups
  of 16 lanes or more only, and would have written past them on a driver that
  ran it at 8. It pins no width, so it now has a slot for each.
- **Streamed detokenization does work linear in the reply's length** (the
  server, `infr run` and diffusion replies). A character goes out as soon as its
  last byte arrives, even from a token that also starts the next one, and bytes
  that can no longer make a character go out as U+FFFD while the reply still
  runs. A reply that ends inside a character keeps the characters already
  complete, and a U+FFFD the model wrote itself is sent at once.
- **Metal KV cache bounds**: a decode position taken from the bound positions
  buffer is checked against the KV cache and score bias before anything is
  submitted, and a position outside them (or a negative one) is refused with an
  error. A KV write past the writers' 32-bit element index is refused too, and
  `Op::TopkMask` no longer fills its whole key range from one thread per row.
- **`tokenizer.ggml.pre = "tekken-num3"` is supported.** Such files fell back to
  the GPT-2 regex with a warning and could tokenize differently from llama.cpp;
  they now split digit runs in groups of three from the right.
- **BitNet per-token 8-bit activation rounding (`Op::ActQuant`)**: BitNet
  (`bitnet`, `bitnet-b1.58`) now rounds the input of every ternary linear layer
  to 8 bits per token scaled by its max absolute value (`ActQuant` in Hugging
  Face `transformers`), across CPU (`f32::round_ties_even`), Vulkan
  (`act_quant.comp`, bit-identical via `roundEven` and `exact_div`, with a
  1024-thread vec4 decode twin `act_quant_wide`), and Metal (`act_quant_f32` /
  `act_quant_wide_f32` using `rint`), tightening `bitnet-b1.58-2B-4T` parity
  against the published reference (64-token cosine 0.9335 → 0.9983, max logit
  diff 1.47 → 0.46). On Vulkan and the CPU it runs inside the norm before it,
  with the same bits.
- **Replayed `reasoning_content` in `/v1/chat/completions`**: `ChatMessageDto`
  now accepts `reasoning_content` and forwards it through `ChatMessage` and
  `infr-chat` to the model's chat template (omitting the key when `None`), so
  thinking-model multi-turn tool loops (e.g. Qwen3) preserve prior `<think>`
  traces.
- **Per-model EOS fallback when `tokenizer.ggml.eos_token_id` is absent**:
  `Config::from_gguf` and `OaiRenderer::open_with_tokenizer` now default a
  missing EOS id by `tokenizer.ggml.model` (`2` for `llama`/`plamo2`/`plamo3`,
  `11` for `gpt2`/`hybriddna`/`whitespace`, `1` for `t5`, `None` otherwise)
  instead of hardcoding `2`, which is an ordinary token (e.g. `#`) in byte-level
  BPE vocabularies.
- **`infr serve` `role: "developer"` messages**: `infr_chat::render_template`
  now maps `"developer"` to `"system"` unless the chat template contains
  `<|channel|>`, matching llama.cpp so templates that only render `system`,
  `user`, `assistant`, and `tool` do not silently drop developer instructions.
- **`infr serve` `tool_choice` policy vs. function name**: a forced
  `tool_choice` naming a function literally called `"auto"`, `"none"`, or
  `"required"` now stays `ToolChoice::Function` and forces that tool instead of
  being misread as the policy.
- **A reply that finishes before its request deadline stays finished**
  (`infr serve`): a racing timeout can no longer relabel it
  `finish_reason: "length"`, or warn `request deadline hit` for a streamed
  tool-call reply that was done.
- **XML tool-call framed values containing undeclared `<parameter=NAME>` tags**:
  when a tool declares parameters in `ToolSchemas`, a newline-framed value now
  keeps `\n</parameter>` followed by an undeclared `<parameter=NAME>` inside the
  value instead of closing it early (adding `ToolSchemas::has_params` and
  `ToolSchemas::declares_param`).
- `infr serve` accepts `null` for `stream`, `echo`,
  `stream_options.include_usage` and `model`, and a request without `model` is
  answered by the default model.
- A request refused for a bad field is now in the log and in the request and
  error counts, and a generation that fails on a request field logs the field's
  name in place of the error's text, which can quote the request.
- **`infr pull` recovers from a partial download of the wrong length**: it
  discards it and starts again once, where every rerun failed. A refused worker
  thread no longer panics the download.
- **`infr tune check` refuses an uncached model that has no tolerance row before
  downloading it.**
- **A big-endian GGUF is refused as one**, not as an unknown GGUF version.
- **A multi-model `infr compare` no longer overwrites one `prof.out` file** with
  each child's report: each model gets its own path.
- **`infr_llama::grammar::Constraint::new` applies the schema depth and size
  limits** to the schemas embedded in a grammar.
- **Vulkan prefill buffers are padded to whole 64-row tiles.** For a chunk whose
  row count is not a multiple of 64, the kernels could write past the end of an
  activation buffer.
- **A speculative reply that ends itself on its last allowed token reports
  `stop`**, not `length` (Metal speculative decoding; MTP stays switched off).

## [0.10.0] - 2026-12-24

### Breaking

#### Settings

- **Many settings have a new name, and no old name is kept.** An old `INFR_*`
  variable that is still set is ignored, with a warning. An old key in a config
  file is warned about as unknown and ignored, and `--set` refuses it. The new
  names are below; `docs/config.md` describes the current ones. The public
  fields of `infr_core::config` are renamed with their keys.
- **Every boolean `INFR_*` variable reads one grammar.** Unset leaves the
  setting alone; an empty value, `0`, `false`, `off` and `no` are off; `1`,
  `true`, `on` and `yes` are on (ASCII case ignored); any other value is refused
  with an error naming the variable. `--set` and the config file take the same
  words (but `--set paging.layer_major=`, empty, unsets that optional key, where
  `INFR_LAYER_MAJOR=` turns it off), and the boolean test and probe variables do
  too. What this changes for a variable that 0.9.1 had:
  - `INFR_KV_OVERFLOW`, `INFR_DRAM_BYPASS` and `INFR_SERVE_PREFIX_CACHE_PER_KEY`
    were off for an empty value or `0` and on for anything else: `false`, `off`
    and `no` are now off.
  - `INFR_IGNORE_EOS`, `INFR_KV_INLINE`, `INFR_PAGER_STATS`, `INFR_F8_PREPACK`,
    `INFR_I8_ROW_SCALE`, `INFR_FORCE_WAVE64`, `INFR_MMV_DECODE`,
    `INFR_DELTA_STRIDED`, `INFR_METAL_LMHEAD_MRV`, `INFR_SPEC_DEBUG`,
    `INFR_PROF_OPS`, `INFR_PROF_OP_SHAPES`, `INFR_PROF_STAGES`,
    `INFR_PROF_VRAM`, `INFR_PROF_DIFFUSION_TRACE`, `INFR_PROF_METAL_DEBUG`,
    `INFR_DEBUG_BDA_CHUNK`, `INFR_DEBUG_COOPMAT`, `INFR_DEBUG_WIDE_DISPATCH`,
    `INFR_DEBUG_CHAT`, `INFR_MOE_COUNTS_DEBUG`, `INFR_MOE_COUNTS_DUMP`,
    `INFR_POISON_UNINIT` and `INFR_FULLBARRIER` (now `INFR_FULL_BARRIER`) turned
    their feature on whatever the value: an off word now turns it off.
  - `INFR_MTP` took only `1`: `true`, `on` and `yes` now mean the same. MTP
    decoding stays switched off in this release, so each of them is ignored with
    a warning.
  - `INFR_LAYER_MAJOR` was chunk-major for `0` and layer-major for anything
    else: every off word is now chunk-major.
  - `INFR_DIFFUSION_VISUAL` and `--diffusion-visual` are not booleans: they take
    `1` or `force` as before, and now refuse any other value instead of ignoring
    it.
- **Every `INFR_NO_*` variable is replaced by a positive one that reads its
  value**, in the words every boolean variable takes: unset leaves it to the
  config file. Before, the old variable turned it off whatever its value, so
  `INFR_NO_X=1` is now `INFR_X=0`. Two did not: `INFR_NO_THINK=0` and
  `INFR_CPU_NO_SPINPOOL=0` left the feature on, so drop those settings rather
  than carrying the `0` over.
  - `INFR_NO_COOPMAT` is `INFR_COOPMAT`
  - `INFR_NO_F16` is `INFR_F16`
  - `INFR_NO_GEMM_WARP` is `INFR_GEMM_WARP`
  - `INFR_NO_MMQ_FALLBACK` is `INFR_MMQ_FALLBACK`
  - `INFR_NO_MMV` is `INFR_MMV`
  - `INFR_NO_MMV_M4` is `INFR_MMV_M4`
  - `INFR_NO_MMV_O4` is `INFR_MMV_O4`
  - `INFR_NO_MROW` is `INFR_MROW`
  - `INFR_NO_MROW16` is `INFR_MROW16`
  - `INFR_NO_F32_MROW` is `INFR_F32_MROW`
  - `INFR_NO_F32_V4` is `INFR_F32_V4`
  - `INFR_NO_NC_FA` is `INFR_NC_FA`
  - `INFR_NO_PUSH_DESC` is `INFR_PUSH_DESC`
  - `INFR_NO_PIPELINE_CACHE` is `INFR_PIPELINE_CACHE`
  - `INFR_NO_GPU_POS` is `INFR_GPU_POS`
  - `INFR_NO_FUSE_ADD` is `INFR_FUSE_ADD`
  - `INFR_NO_KV_RING` is `INFR_KV_RING`
  - `INFR_NO_QKV_FUSE` is `INFR_QKV_FUSE`
  - `INFR_NO_GATED_RMSNORM` is `INFR_GATED_RMSNORM`
  - `INFR_NO_MTP_CKPT` is `INFR_MTP_CKPT`
  - `INFR_NO_MTP_REPRIME` is `INFR_MTP_REPRIME`
  - `INFR_NO_MTP_DRAFT_CHAIN` is `INFR_MTP_DRAFT_CHAIN`
  - `INFR_NO_GPU_DRAFT_PROB` is `INFR_GPU_DRAFT_PROB`
  - `INFR_NO_GPU_MTP_ACCEPT` is `INFR_GPU_MTP_ACCEPT`
  - `INFR_NO_GPU_ARGMAX` is `INFR_GPU_ARGMAX`
  - `INFR_NO_GPU_SAMPLE` is `INFR_GPU_SAMPLE`
  - `INFR_NO_GPU_EMBED` is `INFR_GPU_EMBED`
  - `INFR_NO_THINK` is `INFR_THINK`
  - `INFR_NO_VRAM_GUARD` is `INFR_VRAM_GUARD`
  - `INFR_NO_MOE_SM_POOL` is `INFR_MOE_SM_POOL`
  - `INFR_METAL_NO_F16_NATIVE` is `INFR_METAL_F16_NATIVE`
  - `INFR_METAL_NO_F32_NATIVE` is `INFR_METAL_F32_NATIVE`
  - `INFR_METAL_NO_BF16_NATIVE` is `INFR_METAL_BF16_NATIVE`
  - `INFR_METAL_NO_F16_CMM` is `INFR_METAL_F16_CMM`
  - `INFR_METAL_NO_BF16_CMM` is `INFR_METAL_BF16_CMM`
  - `INFR_METAL_NO_F32_CMM` is `INFR_METAL_F32_CMM`
  - `INFR_METAL_NO_F16_RT` is `INFR_METAL_F16_RT`
  - `INFR_METAL_NO_BF16_RT` is `INFR_METAL_BF16_RT`
  - `INFR_METAL_NO_F32_RT` is `INFR_METAL_F32_RT`
  - `INFR_METAL_NO_KQUANT_NATIVE` is `INFR_METAL_KQUANT_NATIVE`
  - `INFR_METAL_NO_Q5K_RT` is `INFR_METAL_Q5K_RT`
  - `INFR_METAL_NO_RMSNORM_VEC4` is `INFR_METAL_RMSNORM_VEC4`
  - `INFR_METAL_NO_CONV1D_PAR` is `INFR_METAL_CONV1D_PAR`
  - `INFR_METAL_NO_DN_GATE_PREP` is `INFR_METAL_DN_GATE_PREP`
  - `INFR_METAL_NO_DN_NORM_PREP` is `INFR_METAL_DN_NORM_PREP`
  - `INFR_NO_I8DOT` is `INFR_I8_DOT`
  - `INFR_NO_ATTN_HD` is `INFR_ATTN_HD_SPEC`
  - `INFR_METAL_NODELTA` is `INFR_METAL_DELTANET`
  - `INFR_METAL_NOMOE` is `INFR_METAL_MOE`
  - `INFR_CPU_NO_SPINPOOL` is `INFR_CPU_SPINPOOL`
  - `INFR_TUNE_NO_ROWS` is `INFR_TUNE_ROWS`
  - `INFR_SEAM_NO_REPLAY` is `INFR_SEAM_REPLAY`
  - `INFR_NOBARRIER` is `INFR_BARRIER`
  - the test variables `INFR_TOL_NO_REPLAY` and `INFR_L4_NOBOS` are
    `INFR_TOL_REPLAY` and `INFR_L4_BOS`
- **A boolean config key states the positive.** Each of these is on by default
  now, so invert the value you had (`--think` and `--no-think` keep their
  names):
  - `sampling.no_think` is `sampling.think`
  - `debug.no_barrier` is `debug.barrier`
  - `kernels.vulkan.no_replay` is `kernels.vulkan.replay`
  - `kernels.vulkan.no_vram_guard` is `kernels.vulkan.vram_guard`
  - `kernels.vulkan.no_attn_hd_spec` is `kernels.vulkan.attn_hd_spec`
  - `kernels.vulkan.no_moe_sm_pool` is `kernels.vulkan.moe_sm_pool`
- **The multi-GPU transport variables are named for their keys.**
  `INFR_PIPELINE_HOST`, `INFR_TP_HOST` and `INFR_EP_HOST` are
  `INFR_PIPELINE_P2P`, `INFR_TP_P2P` and `INFR_EP_P2P`, with the opposite
  meaning: the old variable set to anything staged through host RAM, which is
  now `0`.
- **Ceilings are named `max_*` and durations name their unit.** Same values and
  meanings:
  - `kernels.vulkan.vram_limit` (`INFR_VRAM_LIMIT`) is `kernels.vulkan.max_vram`
    (`INFR_MAX_VRAM`), and `infr_vulkan`'s `DeviceInfo::vram_limit` is
    `max_vram`
  - `serve.max_tokens_cap` (`INFR_MAX_TOKENS_CAP`) is `serve.max_reply_tokens`
    (`INFR_SERVE_MAX_REPLY_TOKENS`)
  - `kernels.cpu.spin` (`INFR_CPU_SPIN`) is `kernels.cpu.max_spins`
    (`INFR_CPU_MAX_SPINS`)
  - `kernels.cpu.prefill_span` (`INFR_CPU_PREFILL_SPAN`) is
    `kernels.cpu.prefill_span_tokens` (`INFR_CPU_PREFILL_SPAN_TOKENS`)
  - `paging.early_submit` is `paging.early_submit_dispatches`
  - `kernels.metal.lmhead_mrv_uncapped` is `kernels.metal.lmhead_mrv`
    (`INFR_METAL_LMHEAD_MRV` is unchanged)
  - the probe variables `INFR_WDDM_PROBE_HOLD_S` and `_WAIT_S` are
    `INFR_WDDM_PROBE_HOLD_SECS` and `_WAIT_SECS`
- **Settings that hold MiB are named `_mib`.** Same values:
  - `kv.overflow_vram_mb` (`INFR_KV_OVERFLOW_VRAM_MB`) is `kv.overflow_vram_mib`
    (`INFR_KV_OVERFLOW_VRAM_MIB`)
  - `kv.overflow_reserve_mb` (`INFR_KV_OVERFLOW_RESERVE_MB`) is
    `kv.overflow_reserve_mib` (`INFR_KV_OVERFLOW_RESERVE_MIB`)
  - `kernels.vulkan.act_recycle_mb` (`INFR_ACT_RECYCLE_MB`) is
    `kernels.vulkan.act_recycle_mib` (`INFR_ACT_RECYCLE_MIB`)
  - `kernels.cpu.repack_mb` (`INFR_CPU_REPACK_MB`) is `kernels.cpu.repack_mib`
    (`INFR_CPU_REPACK_MIB`)
- **`INFR_FULLBARRIER` is `INFR_FULL_BARRIER`** (same meaning).

#### Server and devices

- **A `stop` sequence sent to `infr serve` is limited to 4096 bytes.** A longer
  one was accepted; it is now answered `400` naming `stop`.
- **The Vulkan backend refuses a device that cannot fix a kernel's subgroup size
  in compute shaders** (`requiredSubgroupSizeStages` without `COMPUTE`), as it
  already refused one without subgroup size control. It used to ask such a
  device for a size anyway.

#### Rust API

- **`infr-engine` is no longer published.** It only re-exported `infr-chat`; use
  `infr-chat` for the same items (`ChatMessage`, `Delta`, `ChatStream`,
  `ToolCall`, `ToolSchemas`, `TokenLogprob` and the rest). Its released versions
  stay on crates.io.
- **`infr-gguf` has an error type of its own, `infr_gguf::Error`** (`Io`,
  `Malformed`, `Unsupported`, `NoTensor`, `Changed`). `Gguf::open`,
  `Gguf::tensor_file_range`, `Gguf::tensor_bytes_arc`, `watch::WeightWatch`,
  `hf_layout::read_index_files` and `hf_layout::check_shard_file_name` return it
  in place of `infr_core::Error`, and `dequant::dequant_block`,
  `dequant::dequant_factored`, `exl3::dequant_exl3` and
  `exl3::dequant_exl3_rotated` in place of `anyhow::Error`. It converts into
  `infr_core::Error`. A GGUF version or a `tokenizer.json` infr does not read,
  the legacy Q2_0 layout, and `tensor_file_range` of a tensor built at load are
  `Unsupported`, where they were `Loader`. A missing shard of a split model, and
  a side file or the shard index of a Hugging Face directory that cannot be
  read, are `Io`, where they were `Loader`.
- **`infr_core::Error::Loader` is replaced by `Malformed`, `Changed` and
  `NoTensor`**, each displayed as its bare text. `blockio::FileBlockIo` reports
  a length or range that does not hold as `Malformed`, a file that changed as
  `Changed`, a failed read or re-check as `Io` with the system's `ErrorKind`,
  and a read from a model with no files as `Backend`.
- **`infr_core::blockio::FileStamp::of` returns `std::io::Result`.**
- **`infr_gguf::dequant::dequant_codebook` is private** (call `dequant_block`),
  and `dequant_block` and `dequant_factored` return an error for a length that
  is not whole elements or blocks, where the rest used to be dropped.
- **`infr_llama::diffusion::is_diffusion_gemma` returns
  `infr_gguf::Result<bool>`** in place of `bool`: a model file that cannot be
  read or breaks its format is an error, not "not a diffusion model".
- **`infr_llama::arch::arch_of`, `declared_sampling` and
  `unapplied_sampling_keys` are one read, `sampling_header`, and it and
  `infr_llama::mtp::has_mtp_head` return `infr_gguf::Result`.** A file infr does
  not read still answers "no"; one that cannot be read or is damaged is an
  error.
- **`infr_core::backend::Backend` no longer has the ten device-memory methods.**
  They are on the new `DeviceMemory` trait, reached through a required
  `Backend::memory() -> Option<&dyn DeviceMemory>`; a backend without device
  memory returns `None`. `device_alloc_room` is now `alloc_room` and
  `device_reclaimable` is `reclaimable`; `release_reclaimable`, `live_budget`,
  `post_kv_reserve`, `activation_peak`, `kv_spill_armed`,
  `set_kv_spill_reserve`, `moe_paged_layers` and `promote_paged_moe_layer` keep
  their names. `alloc_room`, `reclaimable`, `post_kv_reserve` and
  `activation_peak` return `u64` instead of `Option<u64>`, and no method has a
  default.
- **Public structs and enums have new members**, which a struct literal or an
  exhaustive `match` has to handle:
  - `infr_core::graph`: the variants `Activation::ReluSquared` and
    `Op::EbSample`
  - `infr_core::precision`: `DispatchTag::order`, `OpEntry::orders`,
    `Inconsistent::weight`, `PrecisionReport::unplaced`, and in `PhaseMath` the
    fields `f32_weight`, `forwards`, `graph_forwards`, `dispatched` and
    `unclassified`
  - `infr_llama`: `Config::ffn_act`, `seam::GraphShape::gated_rmsnorm`,
    `seam::GreedyTail::paged_layers`, and `f32_offset` in
    `tolerance::gate::EmulatedOutcome::Scored`
- **`infr_core::precision` files two things differently.**
  `PhaseMath::conflicts` holds only an op that declared two precisions within
  one forward, or broke the router's precision contract; one that differs
  between forwards is in `forwards`. A Linear over F32-stored weights is in
  `f32_weight` instead of `linear` and `kernels`.
  `PrecisionReport::from_forward_tags` builds a report from tags numbered by
  forward.
- **`infr_core::backend::Backend::eb_sample_reduce` is removed.** `Op::EbSample`
  takes its place, and every backend runs it through `compile` and `execute`.
- **`infr_cpu::CpuBackend::reference_emulating` takes a fourth argument,
  `gated_rmsnorm: bool`**, which says whether the GPU run it emulates fused
  `Op::GatedRmsNorm`.
- **`infr_core::config::manifest::KnobKey` has no `migrated` field.** Every key
  had it set. Code that builds or matches a `KnobKey` drops the field.
- **`infr_core::budget::flag_from` is gone**: `parse_switch` returns `None` for
  a word it does not take. In `infr_core::config::manifest::Grammar`,
  `Presence`, `PresenceInv`, `Flag`, `SetNotZero`, `SetNotZeroInv`, `TriState`
  and `Literal` are gone, and a boolean is `Switch`.
- **`infr_core::config`'s `get_path` getter is `path_value`** on `Config` and
  its sections.
- **Public constants say what they bound.** `infr_core`'s `MIN_BDA_CHUNK_CAP` is
  `MIN_BDA_CHUNK_SIZE` and `MOE_SMALL_M_CHUNK_CAP` is
  `MOE_SMALL_M_CHUNK_MAX_ROWS`.
- **`infr_core::pager::trace::replay` returns `ReplayError`**, `Divergence` or a
  refusal of the trace: a call that no pager can serve, or a slot or group count
  too large to allocate. A damaged trace used to panic it.
- **`infr_core::fusion::dst_only_read_by_next` is private.** Nothing outside the
  module called it.
- **`infr_core::backend::Capabilities` has no `buffer_device_address` field.**
  The Vulkan backend refuses a device without that feature at init, so it was
  always true there.
- **Replaced `DiffusionGemmaCpuSession`, `DiffusionGemmaVulkanSession` and
  `DiffusionGemmaMetalSession` (`infr_llama::seam::model`) with one generic
  `DiffusionGemmaSession<B>`.**
  `SeamModel::diffusion_gemma_{cpu,vulkan,metal}_session` now return
  `DiffusionGemmaSession<CpuBackend>`, `DiffusionGemmaSession<VulkanBackend>`
  and `DiffusionGemmaSession<MetalBackend>`. `denoise` is one method on every
  backend, `denoise(model, canvas, sc_logits, temp_inv, sample_temp_inv, u)`,
  and returns a `DenoiseOutcome`: the CPU and Metal sessions used to take four
  arguments and return the logits, and now ignore `sample_temp_inv` and `u` and
  always return `DenoiseOutcome::Logits`. `infr_llama::chat::DiffusionGemmaChat`
  is generic over the backend too (`DiffusionGemmaChat<B>`); `new`, `new_cpu`
  and `new_metal` are unchanged.
- **`infr_llama::chat::Chat` loses its lifetime parameter, and `Chat::new` takes
  a `Box<dyn ChatModel>`.** Every `ChatModel` owns its model, so a borrowing one
  is no longer expressible.
- **`SeamModel::generate_dense_vulkan_pipeline`, `generate_dense_vulkan_tp` and
  `generate_moe_vulkan_ep` return `(String, GenStats)`** in place of `String`,
  so a caller can see that the context cut the reply.
- **`infr_llama::is_llama4` is removed.** Nothing called it: llama4 runs on
  Vulkan like any other model. A caller that needs the architecture reads
  `general.architecture` and compares it with `infr_llama::arch::LLAMA4`.
- **Removed the `infr_llama::qwen35` module, with `Cfg`, `render_chat`,
  `render_chat_messages` and `is_qwen35`.** Nothing but their own tests called
  them; the `qwen35` fields of `Config::from_gguf` and `SeamModel::render_chat`
  / `render_chat_messages` replace them.
- **`infr_llama::chat::CpuDenseChat::new_metal` is removed, and
  `DiffusionGemmaChat::new_metal` exists only on macOS.** Off macOS both could
  only fail.
- **`infr_chat::render_chat_jinja` and `infr_chat::render_chat_user` return
  `Result<String, TemplateError>`** where they returned `Option<String>`.
- **`infr_chat::render_template` returns `RenderError`, and
  `infr_chat::TemplateError::Render` holds one**, in place of
  `minijinja::Error`: the message, and what the template raised
  (`RenderError::raised`).
- **The Vulkan backend's one-shot op runners are no longer public:**
  `VulkanBackend::rmsnorm`, `rope`, `silu_mul`, `add`, `attention`,
  `matmul_f16`, `matmul_warp`, `bench_tiled_gemm` and `bench_warp_gemm`. They
  served the crate's own tests.
- **`infr_vulkan::Recorder::sample` and its `moe_sample` shader are removed.**
  Nothing called it: `Op::Sample` runs on `Recorder::sample_topk`.
- **`infr_vulkan::Recorder::linear_kq_warp_mrow` is removed.** Call
  `linear_kq_warp_mrow_at` with the weight's device address, which also serves a
  streamed weight.
- **`infr_vulkan::Recorder::attn_kv_split_dynac` and `attn_kv_split_dynac_at`
  are `unsafe fn`.** Their first pass takes its group counts from the `args`
  buffer; their docs say what it has to hold.
- **`infr_vulkan::VulkanBackend::tp_free_cmds` is an `unsafe fn`.** Nothing can
  check that its command buffers are this backend's and no longer pending.
- **`infr_vulkan::RecordedCmd` and `PendingSegment` are not `Sync`.** Each owns
  its command buffer and the pool it came from, which one thread uses at a time.
  They are still `Send`; code that shared one between threads puts it behind a
  `Mutex`.
- **`infr_plat::signal::install_handlers` is an `unsafe fn`.** The latch it
  takes runs in signal context and must be async-signal-safe, which the type
  cannot say.
- **`infr_prof_rt::set_profile_out` takes `Option<&Path>`** in place of
  `Option<&str>`.
- **`infr_core::hostpager::HostPager::register` returns an error for an id
  already registered with another descriptor**, where it replaced the old one.

### Changed

- **A one-shot reply follows a session's context rule.** This covers
  `INFR_DEV=cpu` (`run`, `serve`), `generate_cpu` and its siblings, and the
  multi-GPU paths. The reply is held to the context (`--ctx`, else the model's
  trained one), however large `--max-new` is, and `infr run` warns when the
  context cut it, in the REPL too. It could run past the context, and a very
  large `--max-new` overflowed. A prompt that fills the context is refused with
  `ContextOverflow`, which `serve` answers `400 context_length_exceeded`.
- **A model that fails to load names the file once, and its message no longer
  starts with `loader: `.** The name stands in front, except that
  `unsupported: ` precedes it. A file that cannot be opened or read is reported
  as `<file> could not be read`, with the system's reason as the cause below it.
- **On Windows no program can open a model's weight files for writing while infr
  has them open**, so a tool that rewrites a model in place is refused until
  infr lets go. Renaming a new file over one, as `infr pull` does, still works.
  A file another program already holds open or mapped for writing, or does not
  share for reading, now fails to load, and the error says so and names it.
- **Vulkan decodes `Q1_0`, `PQ1_0`, `TQ1_0`, `PTQ1_0`, `TQ2_0` and `MXFP4`
  weights 32 at a time**, with the same output, where it read the scale and one
  byte for every weight. On an RX 9060 XT under AMD Windows, `Q1_0` (Bonsai
  1.7B) and `PTQ1_0` (Ternary-Bonsai-2 2B) gained 8.2x and 3.1x in pp512 and
  2.4x and 3.7x in tg128; at depth 16384, 4.7x and 2.3x, and 1.5x and 3.3x. The
  output was compared on AMD GPUs only.
- **On a wave64-only device, or with `kernels.vulkan.force_wave64`, the Q6_K
  subgroup decode GEMV runs natively at 64 lanes** instead of the 32-lane
  emulation, so its output differs from before by summation order.
  `gemv_sg.width=32` brings the emulation back. That GEMV runs only where no
  other decode kernel takes the projection, as in a model with routed experts.
  Forced onto that path, an RX 9060 XT decodes (tg128) up to 3% faster under
  RADV and 13 to 15% slower under AMD Windows 26.11.2; no wave64-only (GCN) card
  has run it. The figures are in `docs/kernel-tuning.md`.
- **A kernel pinned to a subgroup width is now held to
  `maxComputeWorkgroupSubgroups`:** a workgroup larger than that many subgroups
  is refused by name at pipeline build instead of building an invalid pipeline,
  and the wide `rmsnorm` falls back to the narrow one. A driver that reports 0
  is not checked.
- **`infr serve` warns about refused `Host` headers at most once a minute**,
  with the count of those it did not log (`unlogged`).
- **`infr run`, `infr serve` and `infr bench` on a non-macOS build refuse
  `--dev metal` before opening a model file**, with the same "the Metal backend
  is only available on macOS" message.
- **`infr tune check` judges int8 runs more closely.**
  - A Linear whose weight the model file stores as F32 (Bonsai-2's `ssm_alpha`
    and `ssm_beta`) no longer makes a run "mixed", on every device. It is still
    scored, as F32.
  - On RDNA2, RDNA3 and RDNA4 under RADV, the int8 multi-row GEMVs over Q2_0,
    PQ2_0, Q4_0, Q5_0, Q8_0, Q4_K and Q6_K are scored against a CPU reference
    that sums in the kernel's own order. The cached references of those runs are
    computed again once.
- **A Vulkan dispatch past the device's `maxComputeWorkGroupCount` is an error**
  that names the kernel and the dimension, instead of being recorded.
- **The Vulkan recorder's copies and fills are held to their buffers.** One that
  runs past the end of a buffer, or copies onto an overlapping range of the same
  buffer, fails the recording instead of being recorded.
- **Vulkan kernel names in logs and profiles changed for the float GEMV and GEMM
  shaders**, which now carry the newer family names, op first: `linear_*` is
  `native_gemv_*` (`linear_f16`, `linear_bf16`, `linear_res` and
  `linear_f16_noext` are `native_gemv_{f16,bf16}_anyk[_res|_noext]`;
  `linear_f32r*` and `linear_f32_mo` are `native_gemv_f32*`), `gemm_proj*` is
  `native_gemm_f16` and `native_gemm_warp_f16`, and the untransposed
  `matmul_f32`, `gemm_coopmat_tiled` and `gemm_warp` are `native_gemm_ab_f32`,
  `native_gemm_ab_f16` and `native_gemm_warp_ab_f16`. Tuning parameters, config
  keys and the shaders' code are unchanged.
- **Log targets follow the modules the code moved to.** A `tracing` target is
  the module path, so a `RUST_LOG` filter naming a full path may need its new
  one (`infr_server::stats`, `infr::cmd::serve`); a filter on a crate name
  matches as before.
- **The crates, the Homebrew formula and the Scoop manifest name
  `https://www.kryptic.sh/projects/infr/` as the homepage**, and the crates name
  their author.

### Added

- **A set `INFR_*` variable that infr does not know is named in a warning at
  startup**, so a misspelt or removed one no longer passes in silence.
- **`infr tune check --json` prints two more fields:** `f32_weight` in each
  phase, the kernels that ran over F32-stored weights, and `weight` in each
  inconsistent dispatch.
- **Tuning parameter `gemv_sg.width` (`8`, `16`, `32` or `64`)** sets the
  subgroup width of the dense subgroup decode GEMV (Q6_K projections). It
  defaults to the width `device.sg_pref` resolves to, and to 64 on the wave64
  path.
- **Tuning parameter `mmv_mrow.untiled_int8` (default `false`; `true` on
  integrated Intel Xe1 under Mesa ANV)** keeps a quantized `Linear` whose output
  width is not a multiple of 64 on the int8 multi-row GEMV when a prefill chunk
  has more than `mmv_mrow.max_m` rows, instead of an f32 GEMV per row. An int8
  prefill of Qwen3.5, whose `ssm_alpha` and `ssm_beta` are such, then mixes no
  f32 in. Set it with `INFR_TUNE=mmv_mrow.untiled_int8=true` to try it on
  another device.
- **Tuning parameter `gemv.kq_warp_act` (`f32` or `exp_int8`, default `f32`)**:
  the activation format of the 1-warp Q4_K/Q6_K decode GEMV. `exp_int8` is
  experimental: it fails its accuracy checks on gemma-3-1b and was no faster on
  the Intel Xe1 and the NVIDIA MX550, so no device selects it. It needs an
  accelerated int8 dot product and falls back to `f32` without one. The figures
  are in `docs/kernel-tuning.md`.
- **Tuning parameter `gemv.f16_rows` (`1`, `2` or `4`, default `1`)** for new
  F16 builds of the BF16 decode GEMV. No model run selects those builds yet, so
  it changes nothing for now.
- **`infr_core::emulate::order`, a public module that models the order a GPU
  kernel sums in**: `Order`, `ReduceOrder`, `Int8Order`, `BlockSum`, `AttnOrder`
  and their evaluators. `infr_core::emulate::quantize_summing` takes a
  `BlockSum`, and `infr_cpu::emulation::Emulation` gains `with_uniform_order`,
  `computes_declared_orders` and `without_declared_orders`.

### Fixed

- **Microsoft's BitNet (`bitnet-b1.58`) gave wrong answers.** Its feed-forward
  layers ran with SiLU; they now use the squared ReLU the model was trained
  with, on the CPU, Vulkan and Metal. infr still differs from the published
  model in not rounding the input of each ternary layer to 8 bits. With
  Microsoft's own GGUF, `infr run` and `/v1/chat/completions` still answer
  beside the question, because of the file's chat template
  (`docs/models/bitnet.md`).
- **The Metal backend produced wrong results for runs of several rows, such as
  prefill, through an F16, BF16 or F32 weight of some row widths.** The
  cooperative `linear_*_cmm` kernels need a width that is a multiple of 32 and
  the row-tiled `linear_*_rt` kernels a multiple of 16, and both were picked
  without looking at it. Other widths now take a kernel that accepts them.
  Single-row decode was not affected.
- **The Metal backend's expert-grouped MoE prefill checks the thread limit of
  every kernel it dispatches, not only the gate's.** A device allowing fewer for
  the up or down experts' kernel would have run it in a narrowed threadgroup and
  produced wrong output; it now takes the GEMV route.
- **A streamed model decodes on the same fp32 K-quant kernels as a resident
  one.** With `gemv.kq_warp` or `gemv.kq_fma` on (the NVIDIA MX550 and
  integrated Intel Xe1 rows turn both on, and `gemv.kq_fma` defaults on where
  the int8 dot is not accelerated), a streamed `Q4_K` or `Q6_K` weight skipped
  them, so its decode rows and MTP verify batches ran another GEMV than the
  resident model's: an int8 one, less accurate, where the device takes it, else
  the dequantising one. A streamed model's output changes on those devices.
- **Metal speculative decoding refuses a request with a `presence_penalty` or
  `frequency_penalty` other than 0, or a `repeat_penalty` other than 1.0 with a
  non-zero `repeat_last_n`, with a `400`,** as it already did for `logit_bias`,
  `min_p` and `logprobs`, instead of generating with the penalties dropped.
  DiffusionGemma, which also applies none, refuses them the same way.
- **`infr tune check` can judge Qwen3.5 and Bonsai-2 runs on the GPU.** It could
  not score them against the emulated reference ("the CPU built another graph
  than the GPU ran"), because only the GPU fused the gated RMSNorm.
- **`infr tune check` scores a prefill whose last chunk is short.** The last
  chunk can take other kernels than the ones before it, and the check refused
  such a run as "N conflicted ops in one run".
- **A model file that changes while it is loaded is an error in more commands.**
  `infr tune check`, the diffusion-gemma arm of `infr compare`, and `infr run`
  across several GPUs (`INFR_PIPELINE`, `INFR_TENSOR_PARALLEL`,
  `INFR_EXPERT_PARALLEL`) did not notice.
- **`infr serve` accepts a whole-number float (`5.0`) in every integer field, on
  both generation routes.** `top_k`, `seed`, `max_tokens` and
  `max_completion_tokens` answered `400`, as did `n`, `best_of` and `logprobs`
  on `/v1/completions`. A fraction is still a `400`, and for `n`, `best_of` and
  `logprobs` it now names the field.
- **`/v1/completions` answers `prompt: []` with "prompt is required"**, not
  "batched prompts are not supported".
- **`infr serve`'s log line for a failed or refused request names the causes of
  the error**, not only its outermost message. The reply is unchanged.
- **A slot's reset runs in its turn.** Under `--parallel` above 1, zeroing a
  slot's recurrent state holds the step gate, as each prefill chunk and decode
  step does.
- **A chat template that fails to render in `infr run` or `infr bench` reports
  its own error**, where it was reported as a model without a usable template.
- **A chat template larger than 256 KiB is refused with an error. So is one that
  needs more stack, memory or time than a render may take.** `infr` renders
  templates in a worker process, which it keeps for the next render; the
  rendered text is unchanged. After an upgrade on macOS or Windows, restart a
  running `infr serve`. A program built on `infr-chat` calls
  `infr_chat::worker::init` first in its `main` to get the same.
- **A chat template whose format string asks for more digits of precision than
  the formatter takes is refused with an error**, where it used to panic.
- **A `generation_config.json` that could not be read or parsed was ignored
  without a word.** It is logged now; the other sampling defaults still apply.
- **Errors of `infr` keep their cause.** Those from the model hub and from
  Vulkan, a failed turn in the `infr run` REPL and a model that did not resolve
  in `infr compare --sweep` now print the step that failed and what caused it.
- **`infr compare` says what went wrong, and sooner.**
  - A llama.cpp run that could not start or printed no figure (`NA`), and a
    failed infr run (`ERR`), are logged with the reason.
  - A malformed `--turn` is refused before any cell runs.
  - `INFR_LLAMA_DIFFUSION_CLI`, `PATH` and a model path that are not UTF-8 are
    used as they are.
  - `llama-cli` is found beside a `--llama-bench` whose directory is itself
    named `llama-bench`.
- **`infr bench` and `infr compare` overflowed on huge `-p`, `-n`, `-d`, `--pg`,
  `--ctx` or `--turn` values** (a panic in a debug build, a wrapped size
  otherwise). Such sizes are refused.
- **An I/O error is said once.** A printed error chain repeated the system's
  message. `infr_gguf::Error::Io` shows as the path and that it could not be
  read, `infr_core::Error::Io` as the I/O error itself with no `io: ` in front,
  and an unreadable config file by its path; the reason is the source.
- **An environment variable that is not UTF-8 is an error.** It read as unset,
  so the setting was silently left out.
- **A damaged or unreadable model file is reported where its header is only
  peeked at.** The sampling defaults and `compare`'s MTP check took any failure
  to open a file for a model that declares nothing.
- **A model file that states a count or a width it cannot back is refused,
  naming the key.** This covers the block and expert counts, the rope dimension,
  widths whose tensor sizes pass 32 bits, DeepSeek's
  `attention.indexer.key_length`, the iteration counts
  `hyper_connection.sinkhorn_iterations` and `diffusion.eb_max_steps`, a
  `prism.hadamard` weight with no dimensions, and a token embedding with a zero
  one. Such a file could load, stop the program or make the loader reserve far
  more memory than the file holds.
- **A GGUF or safetensors tensor with an empty dimension beside dimensions too
  large to multiply is refused** when the file is opened; it could be accepted.
  The refusal of a `gguf-split` shard whose `split.no` is the largest possible
  number names that shard's number instead of "shard 0".
- **A rope frequency table of the wrong length is refused.** gemma4's
  `rope_freqs.weight` must hold half the attention head dimension, the length
  LFM3's is now held to as well; the other architectures' holds half
  `rope.dimension_count`. Vulkan and Metal refuse a graph whose `Op::Rope`,
  `Op::QkNormRope` or `Op::Mla` takes a shorter or non-F32 `freq_factors`.
- **A safetensors header is checked as it is read.** The first thing refused
  ends the parse, so the memory it takes grows with the number of tensors, not
  with what an entry holds. A file whose header names a tensor, `__metadata__`
  or an entry's field twice is refused, where the last one written was used.
- **A safetensors tensor may have at most 8 dimensions**, a limit as GGUF
  tensors have.
- **Loading a split GGUF model takes less memory:** each later shard's metadata
  is dropped once its position is checked.
- **An intact cached blob is kept when the hub states another size for it.** Its
  sha256 decides; it was downloaded again on every pull.
- **A Hugging Face repo id whose owner or name contains `--`, or starts or ends
  with `-`, is refused.** The cache directory writes `/` as `--`, so two such
  ids could share a directory.
- **A paged MoE layer's expert banks are paged all together or not at all.** A
  layer with a bank the load rewrites on the host (BitNet `I2S`) stays resident
  as a whole, and the VRAM plan counts it so.
- **A block read survives a thread the system refuses.** The streaming reader
  panicked; it now reads the pieces on the threads it has.
- **A host paging arena that cannot be allocated is an error.** It aborted the
  process.
- **Metal runs a model with a Q2_K, Q3_K or Q5_K token embedding.** It had no
  gather kernel for them and failed as unsupported at the first token.
- **Metal refuses a mixture-of-experts routing it does not implement** (sigmoid
  gating, expert groups) with an error. It panicked while commands were still
  being encoded, which can abort the process.
- **Speculative decoding on Metal no longer panics** on the request after one
  whose draft session failed to open.
- **Two threads can share a Metal backend.** An upload, download or graph run
  could read or write a buffer while another one was writing it, and a chained
  decode could replay the other thread's recorded tape. Uploads, downloads and
  runs now go one at a time.
- **Metal refuses a buffer that another `MetalBackend` allocated** with an
  error, at upload, download and graph execution.
- **Metal returns an error for a strided `QkNorm`, `Rope` or `DeltaNet` input
  and for a softmax scale buffer**, which no Metal kernel reads; they panicked.
- **Every graph allocated a query-wide f32 tensor that nothing read.** It is
  gone, which frees 8 MiB for Qwen3.5-0.8B at 1024-row prefill chunks, and
  qwen35's activation reserve no longer counts it, which can change an
  auto-sized context.
- **A Vulkan kernel that fails to build at run time (out of device memory, a
  driver error) no longer panics.** The forward that needed it returns an error
  naming the kernel, and the next request tries the build again. The panic ended
  `infr run`; under `infr serve` it failed the request and leaked its command
  recorder.
- **A failed Vulkan descriptor set allocation** (devices without push
  descriptors) fails the forward with an error instead of panicking.
- **Vulkan refuses a model whose attention heads are wider than its kernels take
  (512)** with an error that names the width. Only the compressed-cache route
  checked it.
- **A graph shape the Vulkan backend's kernels cannot read is an error, not a
  panic:** a MoE expert stride that is not a whole number of blocks and of
  4-byte words, or past a `u32`, an embedding row that is not a multiple of 32
  elements and of its dtype's block, and, on a native-block GEMV, GEMM or expert
  dispatch, a row width that is not a nonzero multiple of 32.
- **A Vulkan expert GEMV refuses a buffer too short for its rows and experts**,
  resident and paged, where it read or wrote past the end of it.
- **Vulkan refuses a strided `x` on `Op::QkNorm` and `Op::Rope`,** which it read
  densely.
- **A Vulkan decode replay is held to its KV cache's rows.** A step or chain
  that would decode past them, or from a negative position, returns an error.
- **`GpuPager::schedule_staged` returns an error** for a block larger than its
  slot, or a slot whose ring region passes the ring's end.
- **`VulkanBackend::matmul_f32` takes a shape with a zero dimension:** its
  product is `m` by `n` zeros.
- **A Vulkan transfer refuses another backend's buffer.** `upload`, `download`,
  `copy_buffer` and the P2P copies took a `VkBuffer` of any backend and handed
  its handle to their own device.
- **A Vulkan 1.0 device is refused, or listed, without a 1.1 query.** The
  feature and property queries that need 1.1 ran before the version was checked.
- **A failed decode setup leaked a Vulkan command recorder.** A decode on the
  non-replayed path that could not set up its live parameters now frees the
  recorder it had opened.
- **diffusion-gemma on Vulkan recovers from a failed memory allocation.** If an
  allocation failed while a session was setting up self-conditioning, a later
  denoise step on that session could crash infr. A library caller that starts
  with self-conditioning on, whose first upload failed, got wrong output from
  the next step instead. The session now stays as it was, and the next step sets
  everything up again.
- **With the tuning parameter `attn_mrows.gqa_heads` at 2 or 4, attention could
  differ in the last bit from the default 1** where the cache held a non-finite
  value. All three now sum in the same order.
- **The CPU backend returns an error for a graph or a buffer it cannot run**,
  where it panicked: a missing buffer, one of another backend or of the wrong
  size, a read-only buffer the graph writes, one buffer bound to two operands
  that an expert FFN, router, MLA or attention op has to lock apart, a `Linear`
  with an empty weight, or arguments an op refuses. A graph with an empty
  output, or a `Linear` of no tokens, runs. A worker thread the system refuses
  leaves a smaller pool.
- **The CPU backend's per-op profile (`INFR_PROF_OPS`) left out `Linear` ops**
  computed by the reference arm or by an emulated kernel arm, which in reference
  mode is the largest op.
- **The MTP functions of `infr-llama` hold a reply to the context** (`--ctx`,
  else the trained one), and their draft head refuses a token id with no
  embedding row. `infr` itself keeps MTP switched off.

### Removed

- **Prebuilt Intel macOS (`x86_64-apple-darwin`) binaries and the Intel Homebrew
  bottle.** The last release with them is v0.9.1. The Homebrew formula is arm64
  only; on an Intel Mac, build from source.

## [0.9.1] - 2026-12-18

### Fixed

- **`publish-crates` in `.github/workflows/ci.yml` now passes an explicit
  `crates:` publish order to `kryptic-sh/actions/crates-publish` so `infr-cpu`
  publishes before `infr-metal`.** `infr-metal` declares a versioned `infr-cpu`
  dev-dependency that Cargo retains in published manifests, while
  `crates-publish`'s automatic topological sort omits dev-dependency edges,
  which caused the `v0.9.0` `infr-metal` publish to fail resolving
  `infr-cpu = "^0.9.0"`.

## [0.9.0] - 2026-12-18

### Breaking

- **`gemm.mmq_lo` gains a per-dtype `@<format>` qualifier axis (`MMQ_DTYPES`),
  splitting its `TuningReport` / `infr tune show` entry into 18
  `gemm.mmq_lo@<format>` keys** (replacing bare `gemm.mmq_lo`) and changing
  resolved tuning report keys and tuning hashes on every device. Unqualified
  `gemm.mmq_lo=true|false` overrides still apply to all 18 formats.
- **`Recorder::linear_mmv_mw` and `Recorder::linear_mmv_mw_at` now return
  `infr_core::Result<()>`** (previously `()`), returning `Error::Backend` when a
  weight lacks a BDA device address or no `native_mmv_mw` SPIR-V build exists
  for `(dtype, residual.is_some(), warps, self.sg16())` instead of panicking.
- **`kernels.vulkan.mmq` and `INFR_NO_MMQ` are removed**, with no alias. They
  duplicated `gemm.mmq`, which now alone gates the coopmat tier's Q4_K
  `matmul_mmq_q4k` arm as well as the non-coopmat tier's dense dp4a tile. Use
  `kernels.vulkan.tune.gemm.mmq=false` or `INFR_TUNE=gemm.mmq=false` instead;
  the default (arm on) is unchanged. `kernels.vulkan.mmq_fallback` is untouched.
- **`infr compare` prints different numbers and labels.** Tokens per second
  print to one decimal below 100 and as integers from 100 (they were rounded to
  integers), the infr/llama ratio prints as `0.000` (it was `0.00x`), and cells
  carry canonical names with `@d` always present and D, and a `pp` size, in k
  only when exactly divisible by 1024: `pp512@d0`, `tg64@d4k`, `pp4k@d16k`,
  `pg2048,256@d16k` (they were `pp512`, `tg64@d4096`, `pp16000`,
  `pg2048,256@16000`). Anything that parses the old table or compares its rows
  to an archive breaks. `--ctx` defaults to `16384,32768` (it was
  `8000,16000,32000`) and `--turn` to `2048,256` alone (it also ran `8192,512`;
  pass `--turn 8192,512` for it).
- **`tolerance::shadow::ShadowClass::takes_order_floor` takes `kv_quant: bool`**
  (it was `takes_order_floor(self)`), because `Int8` takes the floor only on a
  float KV cache, and `ShadowClass::phase_takes_order_floor(report, phase)` is
  new and public. Callers pass whether the phase's KV cache is quantized.
- **`tolerance::gate::Case` adds `pub deep_emulate: bool`** (default `false` in
  `Case::of_model`), opting a deep case (`tail.is_some()`) into running its
  emulated CPU reference and S7/S9 shadow + order-floor verdict.

### Added

- **`attn_split.rows_x` Vulkan tuning parameter** (default `false`; enabled on
  integrated AMD RDNA2 under Mesa RADV via
  `radv-rdna2-integrated-attn-split-rows-x`, and on NVIDIA MX550 via
  `nvidia-mx550-attn-split-rows-x` — see Changed below): switches static small-m
  (`rows > 1`) split-K attention pass 1 (`attn_partial.comp`) to the row-major
  `-DROWS_X` grid `(rows * group, n_chunks, nkv)` so every reader of one
  `(kvh, chunk)` K/V slice runs consecutively along `x` for L2 reuse, while
  leaving `rows == 1` decode, `attn_decode`, and `attn_mrows` untouched.
  Bit-identical to the default grid (`attn_partial_rows_x_matches_bitwise`).
  Measured `+4.9%` to `+30.0%` on Raphael iGPU RADV (`Qwen3-0.6B`
  `pp2`/`pp4`/`pp8@d4096` and `pp4@d16384`), `+8.3%` to `+24.3%` on NVIDIA
  MX550, and mixed on RX 7900 XTX RADV (`+1.8%` to `+6.6%` on `Qwen3-8B`
  `pp2`/`pp4@d32768`, `-5.7%` on `Qwen3-30B-A3B` `pp4@d32768`, `-3.3%` on
  `Qwen3-0.6B` `pp4@d16384`) and Intel Xe1 ANV (`+10.4%` to `+19.2%` on
  `hd = 128` `pp2`, `-2.4%` to `-2.7%` on `gemma-3-1b-it` `pp4`/`pp8@d16384`,
  kept `false`).
- **`infr_core::backend::Backend::device_reclaimable`**, defaulted to `None`: an
  estimate of the device memory a backend holds that nothing uses and gives back
  before it refuses an allocation or sends a KV buffer to system RAM. The Vulkan
  backend returns the held activation buffers and, with `VK_EXT_memory_budget`,
  the pool's empty device-local blocks. The seam adds it to
  `Backend::device_alloc_room` where the room prices the `kv.overflow` spill
  split (the forks' host check, the re-clamp's spill rung, the pre-load spill
  check and dense placement's resident spill rung), so the priced split is the
  one the backend places, and where the cold init refuses a KV cache that cannot
  be allocated, so it refuses nothing the guard's release-and-retry admits. The
  served context does not take it, and the differences of two room readings (the
  KV cache's measured commitment, the MoE promotion's room freed since the load)
  take it on both readings. Where the cache can spill, the cold init, the
  re-clamp's spill rung and the forks' check first give it back through
  `Backend::release_reclaimable` (defaulted to nothing; the Vulkan backend gives
  back its held activation buffers and empty pool blocks) and read the room
  after, since a release returns what the driver counts, which is not the
  estimate (on an NVIDIA MX550 a 4 MiB empty block read as 12 MiB of room), so
  the split is priced from the room the placement decides on. That release also
  runs when the cache is then served whole. It drops every empty pool block, the
  `memory.retain_mib` ones included, and may wait up to the settle bound for the
  driver's reading. It runs at each cold init where the cache can spill and, in
  a server with more than one slot, at the forks' check after the warmup, where
  it also drops the warmup's recycled activations.

- **The Vulkan pool's block schedule and block retention are tuning parameters:
  `memory.block_min_mib`, `memory.block_max_mib` and `memory.retain_mib`.** The
  first two set the first and the largest shared block of a memory type that is
  not host-visible (default 4 and 256 MiB, the schedule so far);
  `memory.retain_mib` keeps emptied shared blocks of a memory type that is
  device-local and not host-visible for the next forward: while the type has
  more than one block open, it caps the type's empty bytes, the last block's
  included, at that many MiB (default 0, which keeps only each type's last
  block, as before). It is forced to 0 on a device without
  `VK_EXT_memory_budget`. At the defaults the pool allocates exactly as before.
  `docs/kernel-tuning.md` describes them.
- **`memory.act_pool_max_mib` tuning parameter** (default 32): the size, in MiB,
  from which a Vulkan activation buffer gets a dedicated `VkDeviceMemory`
  instead of a range of the pool's shared blocks. Raised, the larger activations
  are pooled, held by the activation cache and kept by `memory.retain_mib`
  rather than allocated and freed every forward; a pooled activation of 32 MiB
  or more opens a shared block at least its own size, and the allocation guard
  is charged that block. KV cache, weight and arena buffers stay dedicated, and
  every other buffer is pooled below 32 MiB as before. At the default the pool
  allocates exactly as before. `docs/kernel-tuning.md` describes it.
- **`infr compare --standard <models...>`** runs the standard benchmark set of
  `docs/plan/40-benchmark-standard.md` on infr and llama.cpp: each cell twice
  per tool in ABBA order, `-r` reps each, printed as a
  `Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama` markdown table
  with a per-rep spread and load table and the build and placement of both tools
  after it. `--json` prints one JSON object with each round's reps (infr's at
  the 2 decimals `infr bench --json` reports, llama.cpp's at full precision) and
  the means computed from them unrounded. A cell whose depth + prompt + reply
  passes the model's `context_length`, or that does not fit the device, is
  listed as `not run: context` or `not run: memory`, a tool failure as
  `error: …`, and a cell where one tool failed on its second round keeps the
  first as `<t/s> (partial: <cause>)` with no ratio; none is dropped. A model
  that does not resolve, is not supported (diffusion-gemma) or whose context
  cannot be read is a row of its own (`error: …`, `not run: unsupported`,
  `not run: context unknown (…)`) and an entry in the JSON. The infr build is
  recorded as `INFR_BUILD_SHA`, set by a new `crates/infr-cli/build.rs` from git
  (`unknown` outside a checkout).
- **`infr_llama::trained_context(path)`** returns a model's trained context
  length, as `Config::n_ctx_train` reads it.
- **`attn_mrows.gqa_heads`** (`INFR_TUNE=attn_mrows.gqa_heads=2|4`, default `1`,
  no built-in row sets it): the rows-batched split-K attention pass 1
  (`attn_partial_mrows_c256`) can take 2 or 4 query heads of one KV head in a
  workgroup, so each K/V element is loaded once for them instead of once per
  head (`attn_partial_mrows_c256_g2` / `_g4` and their `_bda` twins). The output
  is bit-identical to 1; a layer whose heads per KV head the value does not
  divide, or a device whose shared memory does not hold the build, takes the
  next smaller count. It loses where it was measured, so it stays off: on the
  Xe1 under Mesa ANV Qwen3-0.6B pp4@d8192 went from 26.19 to 9.44 t/s (gqa_heads
  1 to 2, -63.9%) and on the NVIDIA MX550 pp4@d4096 from 233.72 to 211.10 t/s
  (-9.7%); 4 heads (Llama-3.2-1B) lost more still, on the MX550 pp4@d4096 192.03
  to 144.30 t/s (-24.9%). It is kept for devices it may help, such as wave64
  parts with large register files. `docs/kernel-tuning.md` has the cells, both
  arms' t/s and what was not measured.
- **Per-kernel precision coverage for `attn_partial_mrows` (`sg32` and
  `sg16`):** added the `attn_mrows` case family in
  `crates/infr-vulkan/src/kernel_precision/attention.rs`
  (`attn_mrows_matches_its_emulation`,
  `a_planted_mrows_missing_q_scale_exceeds_the_bound`,
  `a_planted_mrows_wrong_p_precision_exceeds_the_bound`, `QkOrder::Lanes16`,
  `PvOrder::BlockSubgroups(4)` and `measure_reduction_orders` order classes for
  `attn_partial_mrows_c256` and `attn_partial_mrows_c256_sg16`), wired both
  stems in `precision_table.rs`, and verified graceful `_sg16` skipping on
  fixed-32 devices.
- **`attn_mrows.subgroup`** (`INFR_TUNE=attn_mrows.subgroup=16`, default `32`;
  built-in row `intel-xe-lp-anv-integrated-mrows-sg16` sets `16` on integrated
  Intel Xe1 under Mesa ANV, see Changed below): the rows-batched split-K
  attention pass 1 can run as four 16-lane subgroups instead of two 32-lane ones
  (`attn_partial_mrows_c256_sg16` and its `_g2` / `_g4` and `_bda` variants,
  pinned to `requiredSubgroupSize` 16), each lane owning two vec4 of the head
  dim. It sums in a different order from the 32-lane builds, so it is not
  bit-identical to them; its tests hold it to the f64 reference and to the
  per-row route. A device that cannot pin 16, or runs the wave64 path, takes 32
  whatever the setting, and the 32-lane builds are unchanged.
- **`attn_flash.fresh_acc`** (`INFR_TUNE=attn_flash.fresh_acc=true`, default
  `false`, no built-in row sets it yet): the hd=128 cooperative-matrix flash
  prefill takes fresh-accumulator `_fa` builds (`attn_flash_sg_fa`,
  `attn_flash_warp{,_bm32}{,_bda}_fa`, `attn_flash_own{,_bm32,_bm16}_fa` and the
  GQA-fold `attn_flash_own_fold{,_bm32,_bm16}_fa`), in which each 64-key block's
  P.V sums in a zeroed accumulator tile added into the running O in f32. RDNA4's
  matrix unit rounds its accumulate toward minus infinity, so the plain builds,
  which carry O in the accumulators across every block of a split, are biased
  low by an error that grows with the keys a split covers; the twins restart the
  accumulator each block, as `gemm.coopmat_fresh_acc` does for the GEMMs, which
  removes 86 to 99% of the bias (a small one-signed residual remains). The
  staged, dequant-in-flash, cm2 and non-hd=128 builds keep the plain accumulate.
  Output bits move against the plain builds where the switch is on.

- **`INFR_PROF_VRAM=1` reports the live `VkDeviceMemory` object count** on
  Vulkan: every `vram checkpoint` line ends its own fields with
  `live memory objects N` (before the end-of-run peaks), and each forward logs
  one
  `vram forward N on <device>: live memory objects BEFORE -> AFTER, opened K, empty kept X MiB`
  line to stderr, so two builds' per-forward counts can be diffed. K counts the
  blocks the pool made during the call, which the net change hides when a
  forward opens a block and destroys it again, and X is the bytes of the
  device-local empty blocks the pool holds after it. The count is the `heapr`
  pool's live blocks plus the backend's raw allocations (P2P and UMA-probe
  imports), read at the start and end of the backend's `execute` call alone:
  allocations between forwards show as a gap from one `AFTER` to the next
  `BEFORE`, while a forward that opens and frees a block nets to 0 in
  `BEFORE -> AFTER` and still reports the open in `opened K`. Reading the count
  takes the pool lock to sum its block counters; with the switch off nothing is
  read.

### Changed

- **Release publish jobs in `.github/workflows/ci.yml`
  (`publish-github-release`, `publish-crates`, `aur-bin`, `brew-tap`,
  `scoop-bucket`) now use the shared `kryptic-sh/actions` actions pinned at
  `v0.6.4`** (`70a74f0c11e1d292a9f60511fd4e47a1ee1da217`). `aur-bin`,
  `brew-tap`, and `scoop-bucket` now skip prerelease tags
  (`!contains(github.ref_name, '-')`) and generate their package files directly
  from action inputs (including `aur-bin`'s non-empty check on generated
  completions/man output and `brew-tap`'s `brew style` validation), removing the
  obsolete `pkg/aur/PKGBUILD-bin.in`, `pkg/homebrew/infr.rb.in`, and
  `pkg/scoop/infr.json.in` templates while keeping `pkg/aur/LICENSE` and
  `pkg/aur/.gitignore`.
- **Host-sampled decode steps with a staged device-local logits row now record
  the device-to-host copy inside the forward command buffer as an in-graph
  `Op::Copy`** (`HostLogits::host_copy_target` / `HostLogits::read_copied`),
  eliminating the per-step `be.copy_buffer` (`one_shot` submit + fence wait) on
  both the record-once decode replay and static per-token paths while leaving
  GPU-sampled steps and standalone `HostLogits::read` callers unchanged.
  Bit-identical to direct placement (`seam::logits` 9/9 PASS on `Vulkan1` and
  `Vulkan0`); measured on NVIDIA MX550 (driver `620.85.02`, `gatr perf`,
  `A, B, B, A, A, B` 3 rounds/arm): `Qwen3-0.6B` `Q4_K_M` `tg128` host-sample
  `142.05` → `145.45` t/s (`+2.40%`), `tg64@d4096` host-sample `82.04` → `82.92`
  (`+1.08%`), `gemma-3-1b-it` `Q4_K_M` `tg128` host-sample `77.09` → `78.63`
  (`+2.00%`), with `Qwen3-0.6B` GPU-greedy control flat (`150.43` → `150.83`,
  `+0.27%`) (`docs/perf/devices/mx550.md`, `docs/kernel-tuning.md`).
- **`gemm.mmq_lo` now supports per-dtype `@<format>` overrides (`MMQ_DTYPES`),
  and integrated Intel Xe1 under Mesa ANV disables two-code activations for
  `Q2_0` and `PQ2_0` (`intel-xe-lp-anv-integrated-mmq-lo-q2-off`).** Single-code
  prefill passes both `gpu_seam_tolerance_bonsai2` and
  `gpu_seam_tolerance_bonsai2_pq2_0` on `Vulkan0` and speeds Bonsai
  `Q2_0`/`PQ2_0` `pp512` by `+41.6%` to `+50.5%` (`Ternary-Bonsai-1.7B` `412.42`
  → `598.51`, `4B` `163.97` → `241.86`, `8B` `91.58` → `137.81`,
  `Ternary-Bonsai-2-2B` `PQ2_0` `396.92` → `561.94` t/s, ABBA `-r 3` means),
  while `Q4_K_M` keeps `gemm.mmq_lo = true` via
  `intel-xe-lp-anv-integrated-mmq-lo` because `gpu_seam_tolerance_gemma3` fails
  single-code (`docs/kernel-tuning.md`, `docs/perf/devices/xe1-anv.md`).
- **NVIDIA MX550 now enables `attn_split.rows_x = true`
  (`nvidia-mx550-attn-split-rows-x`).** Switching static small-m (`rows > 1`)
  split-K attention pass 1 (`attn_partial.comp`) to the bit-identical `-DROWS_X`
  grid (`attn_partial_rows_x_matches_bitwise` PASS on `Vulkan1`) speeds all 5
  measured cells on the MX550 (driver `620.85.02`, ABBA `-r 3` means) by `+8.3%`
  to `+24.3%`: `gemma-3-1b-it` `Q4_K_M` `pp4@d16384` `209.77` → `227.12` t/s
  (`+8.3%`), `pp8@d16384` `252.98` → `295.71` (`+16.9%`), `pp16@d16384` `258.99`
  → `313.29` (`+21.0%`); `Qwen3.5-0.8B` `Q4_K_M` `pp4@d8192` `170.16` → `192.88`
  (`+13.4%`), `pp8@d8192` `215.88` → `268.36` (`+24.3%`)
  (`docs/kernel-tuning.md`, `docs/perf/devices/mx550.md`).
- **Integrated Intel Xe1 under Mesa ANV now lowers `attn_mrows.min_rows` from
  `4` to `2` (`intel-xe-lp-anv-integrated-attn-depth-short`) and keeps
  `attn_split.rows_x = false`.** Now that
  `intel-xe-lp-anv-integrated-mrows-sg16` sets `attn_mrows.subgroup = 16`,
  routing 2-row prefills at `kv >= 2048` to `attn_partial_mrows_c256_sg16`
  speeds `pp2` by `+24.8%` to `+56.5%` over `min_rows = 4` (`Qwen3-0.6B`
  `pp2@d2048` `44.70` → `55.80` t/s, `pp2@d8192` `15.94` → `24.43`;
  `Ternary-Bonsai-1.7B` `pp2@d8192` `13.18` → `20.63`) and beats
  `min_rows = 4, attn_split.rows_x = true` head-to-head by `+27.7%` to `+37.0%`
  (`Qwen3-0.6B` `pp2@d8192` `18.68` → `25.38`, `pp2@d16384` `10.42` → `14.27`;
  `Ternary-Bonsai-1.7B` `pp2@d8192` `16.13` → `20.59`), while passing all 7
  `attn_mrows` GPU tests and `gpu_deep_tolerance_qwen3` at `d4096`.
  `attn_split.rows_x` stays `false` on Xe1 because deep `attn_partial` now
  mainly serves `hd = 256` (`gemma-3-1b-it`), where `rows_x = true` regresses
  `-2.4%` to `-2.7%` (`docs/kernel-tuning.md`, `docs/perf/devices/xe1-anv.md`).
- **Discrete AMD RDNA3 under Mesa RADV now enables `attn_flash.gqa_fold = true`
  (`radv-rdna3-flash-gqa-fold`).** Routing flash-admitted small-m GQA calls to
  `attn_flash_own_fold` speeds all 12 deep short-turn cells on the RX 7900 XTX
  (Mesa 26.3.1 RADV, ABBA `-r 3` means over `radv-rdna3-flash-sg-rows`) by
  `+20.5%` to `+139.2%` while keeping `pp512` flat (`0.991x`–`1.011x`):
  `Qwen3-0.6B` `pp8@d16384` `761.02` → `1273.33` t/s (`+67.3%`), `pp16@d16384`
  `1368.54` → `2081.58` (`+52.1%`), `pp8@d32768` `430.93` → `946.78`
  (`+119.7%`), `pp16@d32768` `790.66` → `1414.14` (`+78.9%`); `Qwen3-1.7B`
  `pp8@d16384` `677.18` → `1013.84` (`+49.7%`), `pp16@d16384` `1168.79` →
  `1698.17` (`+45.3%`), `pp8@d32768` `402.84` → `850.89` (`+111.2%`),
  `pp16@d32768` `739.96` → `1350.26` (`+82.5%`); `Qwen3-8B` `Q6_K` `pp8@d16384`
  `298.05` → `472.58` (`+58.6%`), `pp16@d16384` `518.12` → `624.18` (`+20.5%`),
  `pp8@d32768` `158.79` → `379.84` (`+139.2%`), `pp16@d32768` `330.32` →
  `489.94` (`+48.3%`). Passes `gpu_deep_tolerance_{gemma3,qwen3,qwen35}` and
  `gpu_seam_tolerance_gemma3` (`measure_gpu_tolerance` at `d16384` on
  `qwen3-0.6b` `ub=8`/`16` lowers `gpu-float` prefill `kl_max` `1.0392e-4` →
  `3.7604e-5` and `1.2027e-4` → `5.8372e-5` and `gpu-kv-q8-float` prefill/decode
  on both) (`docs/kernel-tuning.md`, `docs/perf/devices/rx7900xtx-radv.md`,
  `docs/perf/vulkan-long-context.md`).

- **`infr bench -d` now fills `depth` once per run instead of on every rep** on
  models whose session state is strictly append-only per token position
  (`Config::can_truncate_to_depth`, e.g. Llama, Qwen2/3, DeepSeek MLA/V3.2):
  `SeamModel::bench_vulkan`, `SeamModel::bench_cpu`, and `cmd_bench_metal`
  prefill `depth` once before the rep loop (and before the shape-warm rep on
  Vulkan/CPU) and truncate the KV cache back to `depth` between reps, avoiding
  repeated untimed depth refills while leaving timed `pp`/`tg`/`pg` work
  identical. Models with sliding-window / ring caches or unrewindable
  recurrent/compressed state (Gemma3/4, Qwen3.5 DeltaNet, LFM3, DeepSeek V4,
  DiffusionGemma) keep the full reset-and-refill path.
- **`measure_gpu_tolerance` (`forced::measure`) now uses the tolerance reference
  cache (`INFR_TOL_REFCACHE`)** for both the main CPU reference (shallow and
  deep) and each configuration's `reference_kv` CPU reference (`gpu-kv-*`),
  keyed and canaried identically to `forced::gate` and `forced::gate_deep`, and
  reports KV reference compute/cache-read time and the three reference summary
  timing lines (`weights hashed`, `computed`, `read from the cache`).
- **Promoted `mmv_mw.min_elems = 0`, `mmv_mrow.min_elems = 0`, and
  `mmv_mrow.min_m = 2` to cross-tier Vulkan defaults** (previously `2097152`,
  `8388608`, and `3`) and removed the five now-redundant per-device rows from
  `table.toml` (`intel-xe-lp-anv-integrated-mmv-mw-min-elems`,
  `intel-xe-lp-anv-integrated-mrow-int8-small`,
  `amd-proprietary-rdna2-integrated-mrow-int8-small`,
  `nvidia-mx550-mmv-mw-min-elems`, and `nvidia-mx550-mrow-int8-small`). Already
  verified on Intel Xe1 ANV, NVIDIA MX550, and Raphael iGPU under AMD Windows;
  now verified on RX 7900 XTX (`Vulkan0`) and Raphael iGPU (`Vulkan1`) under
  Mesa 26.3.1 RADV (ABBA `-r 3`): `mmv_mw.min_elems = 0` lifts `Vulkan1`
  `Qwen3-0.6B` `tg128` `68.96` → `85.00` t/s (`+23.3%`) and `gemma-3-1b-it`
  `32.26` → `37.40` (`+15.9%`) while `Vulkan0` `Qwen3-0.6B` rises `661.13` →
  `669.43` (`+1.3%`); `mmv_mrow.min_elems = 0` and `mmv_mrow.min_m = 2` lift
  `Vulkan1` short-prompt prefill `2.23x`–`9.47x` (`Qwen3-0.6B` `pp8@d0` `37.52`
  → `355.12` t/s, `pp4@d4096` `23.63` → `52.59`) and `Vulkan0` `+3.5%` to
  `+18.3%` across 9/11 cells (`Qwen3-0.6B` `pp8@d0` `1990.01` → `2355.17`,
  `Qwen3-8B` `pp2@d0` `216.57` → `241.78`). Eliminating the small-projection
  decode mixing and non-coopmat 2-row tail conflict also narrows five RADV
  `KNOWN_DEFECTS` entries (`gemma3-1b-gpu-decode-mixed`,
  `gemma3-1b-gpu-ub32-decode-mixed`, `qwen3-0.6b-gpu-decode-mixed-radv`, and
  `qwen3-0.6b-gpu-ub32-decode-mixed-radv` to `AmdRdna4` where
  `radv-rdna4-q4k-decode-float` still mixes F32 Q4_K with Int8/b32 dtypes, and
  `qwen3-0.6b-gpu-ub32-tail-conflict-radv` to `coopmat: Some(true)`)
  (`docs/kernel-tuning.md`, `docs/perf/devices/rx7900xtx-radv.md`,
  `docs/perf/devices/raphael-radv-ddr5-6000-64gb.md`).

- **Discrete AMD RDNA3 under Mesa RADV now enables `attn_flash.sg_rows = true`
  (`radv-rdna3-flash-sg-rows`).** Routing the bound f16 `hd == 128` coopmat
  flash prefill to `attn_flash_sg` (bit-identical to `attn_flash_warp`,
  `attn_flash_warp_bm32` and `attn_flash_own`, verified by
  `attn_flash_sg_matches_warp_bitwise` on `Vulkan0`) speeds deep prefill on the
  RX 7900 XTX (Mesa 26.3.1 RADV, ABBA means against `attn_flash.row_own = true`)
  by `+12.9%` to `+44.5%`: `Qwen3-0.6B` `pp512@d16384` `6193.43` → `8948.90` t/s
  (`+44.5%`), `pp512@d32768` `3419.39` → `4579.50` (`+33.9%`), `pp32000@d0`
  `6586.09` → `8763.72` (`+33.1%`), `pp8@d16384` `714.50` → `689.95` (`-3.4%`,
  subsequently lifted to `1273.33` t/s on GQA models by
  `radv-rdna3-flash-gqa-fold` above); `Qwen3-8B` `pp512@d16384` `1662.67` →
  `2022.26` (`+21.6%`), `pp512@d32768` `1077.68` → `1284.15` (`+19.2%`),
  `pp16@d32768` `279.31` → `327.50` (`+17.3%`), `pp32000@d0` `1730.59` →
  `1953.52` (`+12.9%`) (`docs/kernel-tuning.md`,
  `docs/perf/devices/rx7900xtx-radv.md`, `docs/perf/vulkan-long-context.md`).

- **Integrated Intel Xe1 under Mesa ANV now enables `attn_mrows.subgroup = 16`
  (`intel-xe-lp-anv-integrated-mrows-sg16`).** Switching the rows-batched
  split-K attention pass 1 from two 32-lane subgroups to four 16-lane subgroups
  cuts ANV SIMD32 spills on the one-head BDA build (`66/268` → `13/89`
  spills/fills) and speeds deep `pp4` by `+59%` to `+82%` (`Qwen3-0.6B`
  `pp4@d8192` `26.17` → `46.90` t/s, `pp4@d16384` `15.32` → `27.87` t/s,
  `Qwen3-1.7B` `pp4@d8192` `21.76` → `34.58` t/s; `pp8` flat). Both `32` and
  `16` pass `gpu_deep_tolerance_qwen3` at `d4096` (`TableWithShadow` + S9 order
  floor, `gpu-float-ub32` prefill `kl_max` `2.3190e-5` → `5.3609e-5` inside the
  `6.2956e-5` floor, decode `4.4570e-6` → `7.7330e-6` inside the `1.7660e-5`
  floor). Default remains `32` elsewhere (`docs/kernel-tuning.md`,
  `docs/perf/devices/xe1-anv.md`).

- **`gpu_deep_tolerance_*` (`forced::gate_deep`) now honours `INFR_TOL_DEPTH`
  and `INFR_TOL_DEEP_EMULATE=1`.** `INFR_TOL_DEPTH` (a positive token count)
  overrides the deep prompt's depth as in `measure_gpu_tolerance`
  (`forced::measure`); when unset, the deep gate still runs at `DEEP_DEPTH`
  (16384), and `DEEP_TABLE` rows are unchanged. `INFR_TOL_DEEP_EMULATE=1` (or
  `true`; unset, `0`, or `false` keeps the default) sets `Case::deep_emulate` so
  `forced::gate_deep` runs each configuration's emulated CPU reference and S7/S9
  shadow + order-floor verdict on the deep tail and decode rows (cached through
  `INFR_TOL_REFCACHE`; short-prompt `KNOWN_DEFECTS` matching and the greedy
  check stay off on deep cases). When `INFR_TOL_DEEP_EMULATE` is unset, deep
  cases still skip emulated shadow runs identically to before
  (`docs/testing/gpu-tolerance.md`).

- **Near the Vulkan allocation guard's budget, a pooled buffer opens a block its
  own size.** When the guard refuses the shared block a pooled `GpuOnly` buffer
  would open (the whole block counts against the budget, so a 24 MiB buffer
  could be refused for the 128 MiB block of the `memory.block_min_mib` to
  `memory.block_max_mib` schedule), the pool plans the allocation once more with
  a shared block holding exactly that buffer, and the buffer is refused only if
  that block does not fit either. A refusal the smaller block cures no longer
  gives back the held activation buffers (`kernels.vulkan.act_recycle_mb`), as
  every refused allocation did before; they are given back only when that block
  is refused too. The guard is asked once more per such refusal, and a block
  made this way counts among the type's open blocks, so the schedule's next
  block is larger by one doubling step. Nothing changes while the schedule's
  block fits the room.

- **A refused Vulkan allocation now also frees the pool's empty blocks, and the
  backend counts them as room it can reclaim.** When the allocation guard or the
  driver refuses an allocation, the backend gave back the held activation
  buffers (`kernels.vulkan.act_recycle_mb`) and tried again; it now also
  destroys every empty shared block the pool keeps (each memory type's last
  block, at the default `memory.retain_mib` of 0, and the blocks a non-zero
  value keeps) and, with `VK_EXT_memory_budget`, waits briefly for the driver's
  `heapBudget - heapUsage`, summed over the heaps the allocation guard counts
  (every heap on unified memory, the device-local heaps on a discrete card), to
  show them gone, so the retry is judged on the release. On such a device
  `VramInfo::held`, and so the `available` figure of `infr serve`'s `/status`
  and `infr tune show`, also counts the empty device-local blocks;
  `VramInfo::alloc_room` itself is unchanged (context fitting still budgets
  against it directly, while `kv.overflow` spill pricing and cold-init refusal
  add `Backend::device_reclaimable` on top; see Added above). The `kv.overflow`
  placement (`INFR_KV_OVERFLOW`) and the unified-memory spill now give back the
  held buffers and the empty blocks before they send a buffer off the device for
  want of room, so memory the backend held but did not use no longer pushes a KV
  buffer to system RAM.

- **The non-coopmat flash prefill (`attn_nc_fa`, the path where cooperative
  matrix is unavailable) runs its P·V sum faster.** Each V row is now read once
  per key for all of a thread's query rows, and the probabilities sit in shared
  memory as vec4 read four keys at a time; the output is bit-identical. At the
  deepest cell measured, 3 alternated rounds each: NVIDIA MX550 `gemma-3-1b-it`
  `pp512@d32768` 757.32 → 922.87 t/s, Intel Xe1 `Qwen3-0.6B` `pp512@d32768`
  37.01 → 38.98 t/s. Not yet measured on AMD.
- **The non-coopmat flash prefill (`attn_nc_fa`) stages K, V and Q in shared
  memory as raw 16-bit pairs (`uvec2`, four values each) and widens them to f32
  where they are read.** Q, K and V arrive as f16, so the widening is exact and
  the output is bit-identical: 55,976,960 words compared in each of two input
  sets (standard, and a third of Q, K and V scaled into the f16 subnormal
  range), 0 differing in each, on Intel Xe1 and NVIDIA MX550, and confirmed on
  AMD RADV (`Vulkan0` RX 7900 XTX and `Vulkan1` Raphael iGPU: 223,907,840-byte
  standard and 21,790,720-byte subnormal outputs, 0 differing bytes). The hd=128
  and hd=512 builds stage the tile's whole Q once instead of restaging a chunk
  per key block. The hd=128 one-head tile drops from 32128 to 27520 shared
  bytes, the hd=512 one rises from 25280 to 31168 (still under 32 KB), and the
  `_r64` builds now need 46848 bytes (47872 before), the gate
  `maxComputeSharedMemorySize` is compared with. The modules declare no 16-bit
  capability, so the tier no longer needs 16-bit storage
  (`StorageBuffer16BitAccess`) or `shaderFloat16`. Prefill throughput, 2
  alternated rounds each, mean of 3 timed reps, raw t/s base → new: Intel Xe1
  `Qwen3-0.6B` `pp512` 873.44 → 893.81, `pp4096` 491.20 → 568.83, `pp512@d16384`
  88.01 → 111.06, `pp512@d32768` 39.00 → 52.05; NVIDIA MX550 `Qwen3-0.6B`
  `pp512` 2795.84 → 2890.23, `gemma-3-1b-it` `pp512@d16384` 1226.86 → 1335.34
  (`llama.cpp` 1229.37) and `pp512@d32768` 921.55 → 1021.24 (`llama.cpp`
  951.43). MX550 `pp4096` is not reported: its reps were unstable on both builds
  (`docs/perf/devices/mx550.md`). Throughput not yet measured on AMD.
- **The tolerance gate's order floor now also applies to `Int8` on a float KV
  cache.** In 0.8.0 the floor covered the float classes only (`F32`,
  `F16-operand`, `BF16-operand`); the quantized-KV and `FP8` classes keep plain
  `kl_max` against the bound and print `floor=n/a`, and a run with no phase that
  takes the floor (an `Int8` run on a quantized KV cache among them) computes
  the `Forward` reference alone. `Int8` is in by owner decision (2026-12-13):
  the emulated reference's own choice of order moves ERNIE-4.5-0.3B Q4_K_M's
  decode row at position 36 by up to `4.8e-2` on the RX 7900 XTX, past a
  `1.69e-2` limit and the GPU's `2.63e-2`, with no kernel defect. A fault
  smaller than the spread at a row is not seen at that row. `Int8` on a
  quantized KV cache takes no floor (its KV codes flip on rounding boundaries,
  as `KV8`'s do). A planted scale error in an int8-read weight (`ffn_down`) is
  caught with the floor on down to x1.10 on llama32-1b and ernie-0.3b-q4 and
  x1.05 on qwen3-0.6b, on the RX 9060 XT (RDNA4, RADV; the floor lifted no row
  there); the RX 7900 XTX and the Raphael iGPU ran ERNIE only. On the XTX the
  clean ERNIE copy already fails the floor-off verdict at decode position 36,
  which is the overrun the floor absorbs, so a row counts as a detection only
  where it passes in the clean copy; the corrected test passed on both the XTX
  and the Raphael iGPU, so the floor cost no fault a detection the floor-off
  gate made. The two `ernie-0.3b-q4` RDNA3 `kl_max` known defects are removed
  (the `gpu` one rests on the XTX planted clean arm, the `gpu-ub32` one was
  confirmed by the XTX `gpu_seam_tolerance_ernie` run, both configurations,
  passing on the landing tree) (`docs/testing/gpu-tolerance.md`). The two
  `gemma3-1b` `Int8` first-position `kl_max` known defects on the NVIDIA MX550
  (`gpu` and `gpu-ub32`) are removed too: the floor passes those cells, and the
  four Xe1 and MX550 `Int8` decode `kl_max` ones stay. The two `ernie-0.3b-q4`
  `Int8` decode `kl_max` known defects on AMD Windows RDNA4 (`gpu` and
  `gpu-ub32`) are removed as well: the floor passes those cells, and the three
  RDNA2 `Int8` `kl_max` ones stay. The verdict line of an Int8 phase gains
  `floor=` and `floor_rows:` like the float classes', and each prompt with a
  float-class or Int8 phase costs five more emulated runs and cache entries on a
  cold cache (`docs/testing/gpu-tolerance.md`).
- **The Vulkan backend's memory pool allocates through `heapr` instead of
  gpu-allocator.** The VRAM guard now reads the heap's own plan of what an
  allocation commits instead of a copy of gpu-allocator's blocks. The memory
  type of every request, the 4 MiB doubling to 256 MiB (64 MiB for host-visible
  types) block schedule, the personal block for a request larger than the next
  block, the kept last block of a type and the dedicated blocks are unchanged.
  Two things differ, both only on a device whose heap is smaller than a block or
  a request. A `CpuToGpu` request bigger than its first memory type's heap still
  falls back to host memory (the MX550's 256 MiB pager ring against its 246 MiB
  BAR, and a `memory.staging_ring` = `bar` ring whose 32 MiB slots are bigger
  than the BAR), but one bigger than the fallback's heap too now fails as too
  big for its heap without asking the driver. A shared block is capped at its
  heap, so a request smaller than a heap that is smaller than the block
  schedule's next block stays in that heap, where gpu-allocator asked the driver
  for the bigger block and, once it refused, sent a `CpuToGpu` request to host
  memory and failed any other (a dedicated block, such as a staging ring slot,
  is never capped). A shared block is also capped at `maxMemoryAllocationSize`,
  which no block of the schedule reaches.
- **The unified-memory spill, `kv.overflow` host KV buffers and a system-placed
  upload staging ring are now blocks of the same `heapr` heap** (heapr-vulkan
  0.2, in the exact memory type the backend picks for them), not memory the
  backend allocated beside it. Each is still a `VkDeviceMemory` of its own, now
  made with `VkMemoryDedicatedAllocateInfo` and the device-address flag like
  every other dedicated block, and its budget treatment is unchanged: the spill
  is checked by the VRAM guard before it is made, the host KV is not, and a
  system ring is charged only on unified memory. In `INFR_PROF_VRAM=1` (see
  Added above), these allocations count as `heapr` heap blocks alongside every
  other pooled or dedicated block, leaving only P2P and UMA-probe imports
  outside the heap.

### Fixed

- **Streamed Q5_K multi-warp GEMV (`native_mmv_mw`) no longer panics on
  16-lane-subgroup devices (Intel Xe1 ANV).** Wired the four compiled
  `native_mmv_mw_q5k_w{4,8}{,_res}_sg16` SPIR-V builds in
  `gemm::native_mmv_mw_spv` and replaced the `.expect` calls in
  `Recorder::linear_mmv_mw_at` and `Recorder::linear_mmv_mw` with
  `Error::Backend` returns.
- **BDA chunk caps (`kernels.vulkan.bda_chunk_elems`, `bda_chunk_bytes`) no
  longer panic at record time.** Config resolution now refuses `0` and `1` from
  config files and `--set` as well as the environment; Vulkan model load checks
  every 2-D dense weight against the active caps and returns an error naming the
  config key and minimum required value when a breaching weight cannot be split
  into 64-row chunks; and `bda_out_f_chunks` / `dispatch_gemv_chunked` now fold
  nonzero `w_base` slice offsets (such as fused-QKV decode and quantized DSV4
  `wo_a`) into each chunk's 4-byte-aligned device address instead of panicking.
- **RDNA3 under RADV: F16 and BF16 prefill GEMMs run the fma GEMM.** The tuning
  row `radv-rdna3-float-coopmat-off` sets `gemm.float_coopmat = false` for
  `AmdRdna3` on `MESA_RADV`, matching `radv-rdna4-float-coopmat-off`. On the RX
  7900 XTX (Mesa RADV 26.3.1), `gemm.coopmat_fresh_acc=true` worsens `lfm3-f16`
  prompt 0 first-position max KL by +28% (`1.2284e-4` to `1.5718e-4`, confirming
  the excess is not the RDNA4 accumulate-bias bug), while
  `gemm.float_coopmat=false` drops it 321x (`3.8309e-7`, `cos_min=1.000000`) and
  passes all 9 `lfm3-f16` shadow cells on `gpu_seam_tolerance_lfm3`. Prefill
  cost on `LFM3-1.7B-F16`: `pp512@d0` `5322.12` to `4205.86` t/s (`0.790x`,
  `-21.0%`), `pp512@d16384` `4775.13` to `3807.41` t/s (`0.797x`, `-20.3%`);
  K-quant models are unaffected. Set `gemm.float_coopmat=true` to restore the
  coopmat GEMMs.
- **ReBAR discrete GPUs no longer double-charge the staging ring in VRAM
  budgeting.** `staging_heap_budget_below_size_from` previously returned `true`
  whenever the staging heap's `heapBudget` was below its size, so on ReBAR
  discrete GPUs where the staging type lives in the card's main VRAM heap,
  desktop VRAM usage falsely set `staging_ring_doubled` to `true` and charged 2x
  for the upload staging ring. It now returns `false` when the staging heap is
  the largest `DEVICE_LOCAL` heap (`size >= largest_local`), doubling only for a
  separate small BAR window.
- **`wait_for_reclaim` no longer returns with the last staging-ring slot still
  unreclaimed.** Its threshold was raised from 3/4 (96 MiB = 3 of the 4 x 32 MiB
  ring slots) to 15/16 (120 MiB), strictly above `(RING_SLOTS - 1) / RING_SLOTS`
  so all four ring BOs must reclaim under async TTM reclaim (such as RADV /
  `amdgpu`) before the post-load context fit reads VRAM room, while still
  tolerating up to 1/16 (8 MiB) of concurrent desktop VRAM noise.
- **Qwen3.5 and other head-dim-256 models lost accuracy in the last, short batch
  of a deep prefill, on the non-flash cooperative-matrix attention (shipped
  since 0.6.0).** That tier (`attn_qk`/`attn_qk_warp`, `attn_softmax`,
  `attn_pv`/`attn_pv_warp`) stored each score as f16, so a score of magnitude 30
  carried a step of about 0.016 into `exp`, which pushed a deep Qwen3.5 prefill
  past its logit bound on an RX 7900 XTX. Aligning the KV cache rows to the
  tier's 256-row tile sent that tail batch to this tier, where it used to take
  the f32 split-K kernel. The scores are f32 now, and `attn_softmax` overwrites
  each row of them with its f16 probabilities, so the `nonfa_s` scratch is 4
  bytes per score now (it was 2; the placement reserve `dense_act_reserve_at`
  prices the difference). On the RX 7900 XTX (RADV), `gpu_deep_tolerance_qwen35`
  prefill logit deviation drops from `1.3912e-3` to `5.123e-4` (bound `1.3e-3`),
  at a `Qwen3.5-0.8B` deep-prefill cost of `0.923x` (`pp512@d16384`), `0.883x`
  (`pp512@d32768`) and `0.952x` (`pp64@d16384`), with the `Qwen3-0.6B` flash
  tier unchanged (`0.999x`). Output bits move for every model that takes this
  tier (head dim other than 128, or sliding-window layers) on a
  cooperative-matrix device.
- **A deep prefill chunk whose non-flash score tile cannot be bound no longer
  fails the forward.** The tier's scratch (`nonfa_s`, and the split-K partials
  `nonfa_pv`) is bound whole, and a buffer past the device's
  `maxStorageBufferRange` is refused. A chunk whose 4-byte tile does not bind
  (for example 1024 rows of 16 heads at 65,536 keys) takes split-K, with the
  smallest of the 512 or 1024-key chunks whose partials bind; where split-K
  cannot bind or stage either (1024 rows of 16 heads at head dim 512, 130,049 to
  130,816 keys; 64 rows past 1,048,576 keys), it takes new f16-score builds of
  the tier (`attn_qk_s16`, `attn_qk_warp_s16`, `attn_softmax_s16`, 2 bytes a
  score), which are the kernels and the accuracy the tier had before this fix.
  Chunks whose tile fit the old 2-byte layout but not the 4-byte one and whose
  split-K partials bind (at 1024 rows, 65,536 to 130,816 padded keys for 16
  heads) now take split-K.
- **The Metal working-set refusal now names the right cause and the full list.**
  When a weight cached at f32 would pass the GPU working set, the error used to
  say the dtype "has no native Metal kernel" and listed a stale set of
  quantizations. It now says the native float kernel is switched off
  (`kernels.metal.{f16,bf16,f32}_native`) for an F16, BF16 or F32 weight, or
  that a quantization has no native kernel (naming `kernels.metal.kquant_native`
  when that switch is off), or that an op which always reads its weights at f32
  (norms, biases, router, Mla) has no native path. It lists every native format
  from the kernel table.
- **A failed Metal command buffer is now an error instead of being ignored.**
  Every wait in the Metal executor checks its status and returns the buffer's
  error description, where a faulted GPU run used to hand back whatever was left
  in memory.

- **A per-layer `feed_forward_length`, `swiglu_clamp_exp` or
  `swiglu_clamp_shexp` array without exactly `block_count` entries is now
  refused**, as llama.cpp refuses it (`get_key_or_arr`). `infr` used to take a
  prefix of a longer clamp array, and a longer or shorter `feed_forward_length`
  array went unchecked (a shorter one fell back silently).

- **A forced tool call is generated with thinking off.** A request whose
  `tool_choice` is `"required"` or names a function (with `tools`) rendered its
  prompt with thinking on (unless `sampling.no_think`), so on a template that
  prefills `<think>` the call was written inside an unclosed reasoning block. It
  now renders as `response_format` does, with thinking off.
- **A failed `DISPATCH_BASE` pipeline build returns an error.** Cutting a
  dispatch into ranges panicked the forward's thread when the twin pipeline
  could not be created (for example out of memory); the forward now returns an
  `Err`.
- **An XML tool-call block that does not parse completely is shown, not
  called.** `<function=f><parameter=a>1</parameter><parameter=b>2</function>`
  used to fire `f` with `{"a":1}`. Now an unclosed `<parameter=…>`, a compact
  value (no leading newline) containing another `<parameter=` opener, and any
  text other than whitespace between `<function=NAME>`, the parameters and an
  optional trailing `</function>` each leave the block as content. A
  newline-framed value ends at the first `\n</parameter>` followed only by
  whitespace, then the next parameter, `</function>` or the end, so it may
  contain `<parameter=` and a `</parameter>` mid-line; `</function>` is still
  not required.
- **The KV allocation-count check now counts P2P export and import memory.**
  `VulkanBackend::device_memory_allocations`, which the check against
  `maxMemoryAllocationCount` reads before each KV buffer, left out the
  `VkDeviceMemory` of every P2P export and import (`p2p.rs`, used by the
  pipeline and tensor-parallel runs on several GPUs). A KV allocation near the
  limit on such a run could pass the check and then fail inside the driver,
  instead of getting the named refusal. The count is now the heap's live blocks
  plus the memory the backend allocates itself, P2P included.
- **`attn_nc_fa` returned NaN on NVIDIA for rows whose blocks held a non-finite
  V at a masked key.** The shader summed P·V as `p · V` and re-summed with the
  masked keys' V replaced by 0 only if the sum came out non-finite; that check
  never fired on the NVIDIA GeForce MX550 (driver 620.85.02), so the NaN from
  `0 · V` stayed. A block that holds a key masked for some row of the tile (the
  causal diagonal, a window edge, the `kv_len` tail) now drops that key's V by a
  select, so it contributes nothing whatever the driver does with a NaN or an
  inf; blocks fully live for every row of the tile keep the plain sum. A rewound
  cache's stale rows or a planted `inf` leave the row finite as on the other
  devices. Both sums accumulate with an explicit `fma`. The output for finite V
  is unchanged bit for bit on the Xe1 (Mesa ANV 26.3.1) and the MX550, whose
  drivers fused the old multiply and add; on a driver that did not, each term's
  rounding may now differ by an ulp, expected within the tolerance rows.
  Measured at parity with the previous kernel on the Xe1 and the MX550, shallow
  and at depth. A tolerance run on AMD Windows RDNA2 (the Ryzen 5 7600 iGPU)
  reported the four gemma-3-1b float prefill `kl_max` known-defect entries
  (`gpu-float`, `gpu-float-static`, `gpu-float-nocoopmat` and
  `gpu-float-nocoopmat-static`) STALE, so the fix clears them and they are
  removed.

### Removed

- **`gpu-allocator` dependency** (replaced by `heapr`; see Changed above).

## [0.8.0] - 2026-12-14

### Breaking

- **New public field `KvCfg::overflow_specified`.** It is true when any config
  layer (file, environment or `--set`) named `kv.overflow`; code that builds a
  `KvCfg` by struct literal must add it, and
  `infr_vulkan::kv_overflow_no_budget_warning` takes it as a new `specified`
  argument.
- **`kv.overflow` (`INFR_KV_OVERFLOW`) defaults to on.** A context whose KV
  cache does not fit VRAM beside the weights used to be refused, or served in a
  q8_0 cache (see Removed); it now keeps its window in f16 with the part that
  does not fit placed in system RAM, and the warning says decode reads that part
  over PCIe, which is slower, and names `INFR_KV_OVERFLOW=0`. An explicit
  `--ctx` is kept as asked; a default or auto-sized one is clamped to what f16
  fits first and spills only at the 1024-token minimum. `INFR_KV_OVERFLOW=0` (or
  an empty value, or `kv.overflow = false`) restores the old behaviour: such a
  context is refused. Where the spill cannot arm the default changes nothing: on
  a unified-memory GPU (host RAM is the same memory) and on a driver without
  `VK_EXT_memory_budget`, where the startup warning that the flag has no effect
  appears only if the key was set (the TOML file, `INFR_KV_OVERFLOW` or
  `--set kv.overflow=`). The refusals now name every way out that remains: a
  smaller `--ctx` / `INFR_CTX`, an explicit q8_0 cache
  (`INFR_KV_TYPE_K=q8_0 INFR_KV_TYPE_V=q8_0`), the CPU backend (`INFR_DEV=cpu`),
  and, where the spill is off, `kv.overflow`. `infr serve --parallel N` warns at
  startup, naming the amount, the PCIe cost and `INFR_KV_OVERFLOW=0`, when the
  slots forked off the first placed part of their cache in system RAM.
- **The KV cache is never quantized on its own.** See the entry under Removed: a
  q8_0 cache is now only what `INFR_KV_TYPE_K` / `INFR_KV_TYPE_V` name.
- **`infr_vulkan::VramInfo` gains `pub weight_overhead_bp: u32`** (the
  snapshot's `memory.weight_overhead_bp`, default
  `infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP`, 200). A struct literal that names
  every field no longer compiles; the other public additions are
  `VulkanBackend::weight_overhead_bp` and the constant.
- **Known-defect scoping sees `gemm.float_coopmat`, `gemm.quant_coopmat` and
  `gemm.coopmat_fresh_acc`.** `infr_llama::seam::ForcedLogits` and
  `infr_llama::tolerance::known_defects::RunEnv` each gain
  `pub float_coopmat: bool`, `pub quant_coopmat: bool` and
  `pub coopmat_fresh_acc: bool` (the backend's resolved values; `false` on CPU
  runs), and `DeviceScope::Targeted` gains `float_coopmat`, `quant_coopmat` and
  `coopmat_fresh_acc`, each an `Option<bool>`. Code that builds these by field,
  or matches `Targeted` without `..`, needs the new fields.
  `synthetic-f16-gpu-ub32-tail-conflict` now applies only where the float GEMMs
  run on coopmat, so it no longer applies on RDNA4 (RADV or the AMD Windows
  driver).
- **`tolerance::shadow::evaluate_prompt` takes the floor** as a new last
  argument (`Option<&OrderFloor>`), and the shadow verdicts' public types
  changed with it: `EmulatedOutcome::Scored` gains `floor: Box<OrderFloor>`,
  `ShadowPhaseResult` gains `floor: FloorUse`, the new `tolerance::order_floor`
  module holds `OrderFloor`, and `RunScore` gains `kl_rows: Vec<(usize, f64)>`
  (each scored row's KL by position). Pass `None` to keep every row at the
  bound.

### Added

- **`infr_cpu::emulation::SumOrder`** (`Forward`, `Reversed`, `Pairwise`,
  `LaneTree64`, `Blocked32`, `Strided8`; `SumOrder::ALL`), with
  `Emulation::with_sum_order` and `Emulation::sum_order`: the accumulation order
  of an emulated Linear's dot, which the shadow gate's per-row floor (see
  Changed) runs the reference under.
- **`MetalBackend::observe_dispatches`, `dispatched_kernel_names`,
  `replayed_kernel_names`, `kernel_fits`, `assert_kernel_dispatched` and
  `assert_kernel_replayed`.** Test-side route observation for the Metal backend:
  with observing on, every dispatch records its kernel's name, so a test can say
  which kernel ran, and `kernel_fits` says why a device whose pipeline cap is
  too small for a kernel cannot take it, instead of the test passing on the
  fallback. Off by default.
- **`attn_nc_fa.rows` tuning parameter** (32 or 64; default 32, no device row).
  At 64 the non-coopmat flash prefill attention takes its `_r64` builds, which
  hold 64 query rows a workgroup instead of 32, so each staged K/V block serves
  twice the rows. They exist for a GQA tile (`attn_nc_fa.gqa_heads` 2 or 4,
  after narrowing to the layer) of head dim up to 256 only, and are taken only
  where `maxComputeSharedMemorySize` holds their tile (47872 bytes, above the 32
  KB every device guarantees); every other layer, one-head tiles and head dim
  512 included, takes its existing build as before. For finite inputs the output
  is bit-identical to 32, windowed and ring-cache layers included; on the NVIDIA
  MX550 the output for non-finite V differs from 32's
  (B-NC-FA-NONFINITE-V-NVIDIA in `docs/backlog.md`).
- **`memory.weight_overhead_bp` tuning parameter** (0 to 10000, parts per ten
  thousand; default 200, the 2% allowance the fit always added). It replaces the
  fixed `ceil(bytes / 50)` that every pre-load fit and placement added to the
  weight arena's committed bytes for first-fit tails and driver memory; the
  dense, paged and streamed fits, the streaming and paged arena grants and the
  spill budgets all read the one value (`VramInfo::weight_overhead_bp`,
  `VulkanBackend::weight_overhead_bp`). Parts per ten thousand express a share
  below one percent exactly. The NVIDIA MX550 (driver 620.85.02) row
  `nvidia-mx550-weight-overhead` sets 31, the largest of six cached models'
  measured commitments over the arena floor (5.32 to 30.63, rounded up); every
  other device keeps 200. `docs/kernel-tuning.md` documents it and the table.
- **`memory.staging_ring` tuning parameter** (`auto`, `bar` or `system`; default
  `auto`). It chooses the memory the weight-load upload staging ring lives in:
  `bar` is the device-local host-visible heap, `system` is host-visible system
  memory outside device-local memory (priced at 0 in the context fit and by
  `VulkanBackend::weight_load_cost`, and a load fails naming the setting on a
  device with no such memory type), and `auto` takes `system` only where the
  driver itself reports a small separate BAR heap's budget (no ceiling applied)
  below its size and the guard prices the ring at twice its bytes
  (`VulkanBackend::staging_ring_doubled`), and `bar` everywhere else, so the
  Windows `memory.wddm_budget_pct` cap alone never moves it. On unified memory a
  pinned `system` ring is counted and admitted by the guard like the BAR ring.
  `docs/kernel-tuning.md` documents it.
- **`gemm.float_coopmat` tuning parameter** (default `true`, except where the
  built-in rows `radv-rdna4-float-coopmat-off` and
  `amd-proprietary-rdna4-float-coopmat-off` set it `false`: RDNA4 under RADV and
  the AMD Windows driver). Set to `false`, float-weight prefill Linears (F16 and
  BF16) take the non-coopmat fma GEMM (`native_gemm_fma_f16` /
  `native_gemm_fma_bf16`) instead of the cooperative-matrix GEMMs; attention,
  K-quant and int8 coopmat GEMMs are unchanged.
- **`gemm.quant_coopmat` tuning parameter** (default `true` on every device; no
  row sets it). Set to `false`, quantized-weight prefill Linears (K-quants, Q8_0
  and the other native block formats) take the non-coopmat tier (the dp4a mmq
  GEMM, the fp32 K-quant tile under `gemm.kq_fma`, else the scalar GEMV) instead
  of the cooperative-matrix GEMMs; attention and float-weight GEMMs are
  unchanged. It also turns off the int8 and fp8 coopmat tiers beside them (such
  as `gemm_i8cm_kq`, on by default on AMD Windows outside RDNA4). It exists to
  measure the RDNA4 coopmat accumulate bias on K-quant GEMMs on its own.
- **`gemm.coopmat_fresh_acc` tuning parameter** (default `false`; the row
  `radv-rdna4-coopmat-fresh-acc` sets it `true` on RDNA4 under RADV, see
  Changed). Set to `true`, the cooperative-matrix f16 prefill GEMMs that F16,
  BF16 and K-quant (Q2_K to Q6_K) weights take run their `_fa` twins
  (`gemm_proj_fa`, `gemm_proj_warp_fa`, `native_gemm_warp_f16_sk_fa`,
  `native_gemm_warp_bf16*_fa`, `native_gemm_warp_q2k` to `q6k` `*_fa`): each BK
  k-tile multiply-accumulates into zeroed accumulators that are added into the
  running ones in f32, so the matrix unit's accumulate runs over BK elements of
  K at a time rather than the whole K range. RDNA4's accumulate floors every
  term toward minus infinity, a bias that grows with that run length; this
  variant keeps the speed of the coopmat GEMMs with the bias contained. It holds
  a second accumulator set per tile and adds one f32 add per fragment per tile.
  Other formats keep the plain accumulate. The per-kernel error against the host
  model is measured on the RX 9060 XT (RMS 0.86 to 1.01 u·Σ|t| against 2.60 to
  8.10 for the plain tiles in the harness cases). The default build of every
  kernel is unchanged.

### Changed

- **infr now depends on the new crates `rngr`, `heapr` and `heapr-vulkan`**
  (`rngr` supplies the PRNGs, `heapr-vulkan` the `Location` enum `infr-vulkan`
  uses in place of `gpu_allocator::MemoryLocation`); behaviour is unchanged:
  every random sequence and every placement is the same, and gpu-allocator still
  does the allocating.
- **`gemm.kq_fma` now runs the whole prefill on f32, short prompts included.**
  On a device the int8 dot serves, a prompt of 3 to 16 tokens still ran the int8
  multi-row GEMV (`mmv_mrow.enabled`) on the weights past `mmv_mrow.min_elems`,
  and the fp32 K-quant tile is never chosen beside an int8 Linear, so every
  other Linear of the prompt ran the int8 `mmq` tile: a 12-token prefill under
  `gemm.quant_coopmat=false,gemm.kq_fma=true` was int8 end to end. The int8
  multi-row arm is now given up for the whole graph, for every weight format
  (Q5_0 and the other non-K-quants lose it at rows 3 to 8 too): rows 3 to 8 take
  the f32 dequantizing multi-row GEMV, rows 9 and up the tile. If any Linear
  would still run an int8 arm after that (a weight the tile cannot cover that
  goes to `mmq`, int8 routed experts), the whole graph keeps its int8 routes,
  and an MTP verify batch is never demoted. `gemm.kq_fma` is off by default and
  no built-in row sets it, so no default route moves. Prompt 0 (12 tokens)
  `kl_max` under config `gpu`, `gemm.quant_coopmat=false` with
  `gemm.kq_fma=true`, on the RX 9060 XT (RADV), before to after: `lfm3-q4` first
  2.6836e-2 to 6.9259e-8 and prefill 3.6567e-3 to 4.5670e-7; `qwen3-1.7b-q6k`
  first 1.2685e-3 to 2.3594e-7 and prefill 2.1710e-3 to 2.7096e-7; prompts 1 and
  2 are unchanged. The cost is device time at 12 tokens: about 6x by the
  profiler (one rep, not a measurement).
- **RDNA4 under RADV runs the K-quant coopmat GEMMs with per-tile fresh
  accumulators** (new built-in tuning row `radv-rdna4-coopmat-fresh-acc`, which
  sets `gemm.coopmat_fresh_acc = true` for AMD RDNA4 with the RADV driver; the
  AMD Windows driver keeps `false`). `gemm.float_coopmat` stays `false` there,
  so the row reaches the Q2_K to Q6_K `_fa` GEMMs; F16 and BF16 keep the fma
  GEMM. It fixes the `qwen3-1.7b` `gpu-float` and `gpu-float-static` prompt 2
  first mean KL (7.212370e-6 over the 7.0e-6 tolerance row before, 3.583064e-6
  now) and the first `kl_mean` of `lfm3-q4` prompt 0 under `gpu-float`,
  `gpu-float-ub32` and `gpu-float-static` (2.8232e-5 over the 2.0e-5 shadow
  bound). Prefill on the RX 9060 XT (Mesa 26.3.1) is faster at depth:
  LFM3-1.7B-Q4_K_M pp512@d16384 7262.5 to 7444.6 t/s (+2.5%) and pp512@d32768
  6295.2 to 6425.5 (+2.1%), Qwen3-1.7B-Q6_K pp512@d16384 4133.3 to 4267.1
  (+3.2%) and pp512@d32768 2949.2 to 3012.9 (+2.2%), runs within 1%; pp2048
  reads +3.5% (LFM3-Q4) and +6.1% (Qwen3-Q6_K) against the second default run,
  the shallow pp512 cells are noisy, and decode throughput was not measured
  (one-row decode takes the GEMV). Set `gemm.coopmat_fresh_acc = false` for the
  previous routing.
- **NVIDIA MX550: the weight-load upload ring is in system memory.** Under
  `memory.staging_ring = auto` the MX550 (driver 620.85.02), whose 246 MiB BAR
  heap's budget the driver lowers by what is allocated there, no longer places
  the four 32 MiB ring slots in the BAR, where the guard charged them twice (222
  MiB of room for a 128 MiB ring). The fit prices the ring at 0. Filling the
  ring is slower there (3.74 GB/s in system memory against 5.03 GB/s in the BAR,
  `uma_probe`, 479 MiB, 7 rounds); the whole `infr run` load of Qwen3-1.7B
  `Q4_K_M` took 0.780, 0.783, 0.792, 0.857, 0.787 s with the ring in the BAR and
  0.836, 0.834, 0.825, 0.847, 0.820 s with it in system memory (6 alternated
  reps per arm, the first dropped). `memory.staging_ring = bar` restores the BAR
  ring. `auto` moves the ring to system memory wherever its predicate holds (the
  price doubles, and a separate, smaller staging heap's raw `heapBudget` is
  below its size); the MX550 is the device that was measured, not the only one
  it can apply to.
- **RDNA4 under RADV: F16 and BF16 prefill GEMMs run the fma GEMM.** The tuning
  row `radv-rdna4-float-coopmat-off` sets `gemm.float_coopmat = false` for
  `AmdRdna4` on `MESA_RADV`, because RDNA4's cooperative-matrix accumulate
  floors every term toward minus infinity and the one-signed bias failed
  LFM3-F16 against the f32 reference (first-position KL up to 1.9099e-4, now
  6.6130e-7). The cost, measured on the RX 9060 XT with F16 models only: prefill
  LFM3-1.7B-F16 pp512 2300.84 to 1521.39 t/s (0.66x), pp512@d16384 2324.57 to
  1533.56 t/s; ERNIE-4.5-0.3B-PT-F16 pp512 11750.01 to 6152.50 t/s (0.52x). BF16
  takes the same route and is unmeasured. One-row decode is unchanged, but
  multi-row float Linears (such as an MTP verify, `m` of 2 or more) take the fma
  GEMM too; for BF16, small `m` takes the multi-row arm first. K-quant models
  are unchanged. Set `gemm.float_coopmat=true` to restore the coopmat GEMMs.
- **RDNA4 under the AMD Windows driver: F16 and BF16 prefill GEMMs run the fma
  GEMM too.** The tuning row `amd-proprietary-rdna4-float-coopmat-off` sets
  `gemm.float_coopmat = false` for `AmdRdna4` on `AMD_PROPRIETARY`, the same
  accuracy-first choice as the RADV row: the one-signed coopmat accumulate bias
  shows under this driver too (LFM3-1.7B-F16 first-position KL up to 2.9733e-4,
  now 6.8992e-7). The cost, measured on the RX 9060 XT (AMD Software 26.11.2)
  with F16 models only: prefill LFM3-1.7B-F16 pp512 2003.82 to 1498.58 t/s
  (0.75x), pp512@d32768 1729.27 to 1342.61 t/s; ERNIE-4.5-0.3B-PT-F16 pp512
  15955.56 to 8300.37 t/s (0.52x), pp512@d32768 3175.06 to 2682.81 t/s. BF16
  takes the same route and is unmeasured. One-row decode is unchanged, but
  multi-row float Linears (such as an MTP verify, `m` of 2 or more) take the fma
  GEMM too; for BF16, small `m` takes the multi-row arm first. K-quant models
  are unaffected. Set `gemm.float_coopmat=true` to restore the coopmat GEMMs.
- **The shadow gate's `kl_max` has a per-row floor from the emulation's own
  spread of accumulation orders.** A GPU accumulates each Linear's dot in an
  order of its own, and its compiler may or may not contract each multiply-add
  into an FMA; both are freedoms a valid kernel has. The emulated reference now
  runs once per `SumOrder::ALL` (six: the CPU's fused-FMA dot forward and
  reversed, then four unfused orders that round each product first; the GPU run
  is still scored against the `Forward` one), and at each scored row the floor
  is the largest KL between any two of those runs (each pair scored in one
  direction). A row passes `kl_max` when it is at most
  `max(kl_max bound, floor at that row)`: no multiple, no fitted constant. The
  floor reads only the emulated runs, so a GPU defect cannot raise its own
  limit, and it never lowers a bound, `kl_mean`, top-1 or routing check. A known
  defect's `max_measured` is held to the largest KL among the failing rows. The
  floor applies to the float classes only (`F32`, `F16-operand`,
  `BF16-operand`); the quantized-KV, `Int8` and `FP8` classes keep plain
  `kl_max` against the bound, print `floor=n/a`, and a run with no float phase
  computes the `Forward` reference alone. Every float-class verdict line gains
  `floor=` (at the worst row) and
  `floor_rows: lifted=L/N saved=S max_floor/bound=R worst_lifted=pos P ... set_by=A/B`:
  how many rows the floor raised above the bound, how many passed only because
  of it, the largest floor over bound, and which pair of orders set the largest
  lifted floor. On the Xe1 it passes gemma3-1b's `gpu-float-ub32` and
  `gpu-float-nocoopmat-ub32` prompt 2 prefill row, so the two S8 entries for
  them (`gemma3-1b-gpu-float-ub32-prefill-kl-max-xe1`,
  `gemma3-1b-gpu-float-nocoopmat-ub32-prefill-kl-max-xe1`) are removed. The
  orders are part of each emulated run's cache key (`Forward` keeps its table's
  fingerprint), but `infr-cpu` and `infr-llama` are part of the reference
  cache's code fingerprint, so every cached reference is recomputed once, and
  each prompt with a float-class phase then costs five more emulated runs and
  cache entries on a cold cache (`docs/testing/gpu-tolerance.md`).
- **The tolerance gate's watchdog excuses CPU reference compute.** The 20-minute
  `GATE_TIMEOUT` no longer counts the time the process spends computing CPU
  reference runs (`tolerance::oracle::reference_compute_time`), so a cold cache
  can fill without tripping it while a hung GPU run still does.

### Removed

- **The automatic q8_0 KV rung (`kv auto-quant`).** Where an f16 cache did not
  fit, the default-context clamp, the explicit-context fit, the post-load
  re-clamp and the dense resident placement switched both KV sides to q8_0 on
  their own (decode about 10 to 16% slower on q8_0). None does now: the cache
  stays f16, so such a context is clamped to what f16 fits, spilled (see
  `kv.overflow` above) or refused. Unified memory, which cannot spill, now
  refuses or streams a context the q8_0 rung used to serve. Set
  `INFR_KV_TYPE_K=q8_0 INFR_KV_TYPE_V=q8_0` to ask for a q8_0 cache.

## [0.7.0] - 2026-12-12

### Breaking

- **Removed the `device.i8_dot` tuning parameter.** `kernels.vulkan.i8_dot` /
  `INFR_NO_I8DOT` is the only int8-dot switch now — a config capability mask
  like `coopmat` and `f16`, applied in the probe so a masked device never
  enables the integer-dot feature or extension. The old name is refused from
  `INFR_TUNE`, a config file's tuning table and `--set`, with no alias or
  fallback. The per-route switches `gemm.mmq`, `mmv_mrow.enabled`,
  `moe.int8_experts` and `mmv_decode.enabled` cover perf turn-offs.
- **`Backend` gains `moe_experts_int8(&self) -> Option<bool>`.** The default
  `None` reads as the `moe.int8_experts` parameter's default, on; a multi-device
  wrapper answers the AND over its ranks. The seam's prefill chunk cap uses it,
  because it decides from `Capabilities` alone.
- **`VramInfo` carries its backend's two VRAM reserves.**
  `infr_vulkan::VramInfo` gains `pub guard_headroom: u64` and
  `pub post_kv_reserve: u64` (the generic 256 MiB pair come from
  `VramInfo::default()`), and `infr_core::backend::Backend` gains
  `post_kv_reserve(&self) -> Option<u64>` (default `None`). Struct literals and
  exhaustive constructions need the new fields.
- **`VramInfo` gains `held`.** The activation memory the recycler keeps back
  (`kernels.vulkan.act_recycle_mb`), which `available` counts as room but the
  allocation guard counts as used; `alloc_room` now leaves it out, so a plan no
  longer budgets memory the guard refuses. Struct literals and exhaustive
  constructions need the field (`VramInfo::default()` supplies 0).
- **Plan 23 S8 known-defects and device-fact fields on tolerance/seam structs:**
  `infr_llama::seam::ForcedLogits` gains `pub f16_coopmat: bool`,
  `pub device_arch: Option<&'static str>`, and
  `pub device_driver: Option<String>` (populated from Vulkan capabilities and
  `DeviceFacts`; `false`/`None` on CPU runs).
  `infr_llama::tolerance::shadow::ShadowPhaseResult` gains
  `pub linear_math: Vec<Math>`, `ShadowVerdict::Fail` gains
  `structured_failures: Vec<ShadowFailure>`, `ShadowRunStatus` gains
  `ShadowRunStatus::KnownDefect`, and `ShadowRunOutcome` gains
  `pub known_defects: KnownDefectReport`. Code constructing these structs field
  by field or matching exhaustively on `ShadowVerdict` / `ShadowRunStatus` needs
  the new fields and variants.
- **Removed `infr_llama::tolerance::gate::RopeRuns::gating` and report-only YaRN
  gating (plan 23 S7, retiring `B-YARN-REPORT-ONLY`).** Under an opt-in YaRN
  override (`INFR_ROPE_*`), float runs (`Float` and `FloatNoCoopmat`) are now
  gated against their emulated CPU reference (`GateMode::Emulated`) instead of
  running report-only. `gate::Comparison` gains `pub gate_mode: GateMode`,
  `gate::RunOutcome` gains `pub shadow: Option<ShadowRunOutcome>`, and
  `gate::EmulatedOutcome::Scored` changes from a tuple variant to a struct
  variant
  `{ scored: Box<Scored>, offset: Box<Scored>, routing: Option<RouteScore> }`.
  `Reference` emulation signatures changed to compute the emulated offset and
  per-phase shadow evaluation: `Reference::emulated_outcome` and
  `Reference::emulated_outcome_with` add `reference_run: &ForcedLogits` and
  remove `near: (f64, f64)`; `Reference::emulate_and_log` adds
  `reference_run: &ForcedLogits`, removes `near: (f64, f64)`, and returns
  `Result<(EmulatedOutcome, ShadowVerdict)>` instead of
  `Result<EmulatedOutcome>`; and `Reference::emulated_scored` adds
  `reference_run: &ForcedLogits`, changes `near` from `(f64, f64)` to
  `(f64, f64, f64)`, and adds `route_share: f64`.

### Added

- **Windows release smoke check in `docs/setup.md`:** a short path to verify a
  prebuilt Windows ZIP's Vulkan device selection and run a local GGUF without
  building from source.
- **Per-route int8 switches for the kernels `caps.i8_dot` gates (plan 10 S13k
  step (b)):** `gemm.mmq` (the non-coopmat dense dp4a tile and the coopmat
  tier's Q4_K `matmul_mmq_q4k` arm), `mmv_mrow.enabled` (the int8 multi-row GEMV
  arm, leaving the f32 one), `moe.int8_experts` (the batched and paged expert
  GEMMs) and `mmv_decode.enabled` (the legacy m1 int8 decode GEMV). All default
  `true`, so every default route is unchanged; each is an additional AND with
  the config keys that gated the same route, and each is documented in
  `docs/kernel-tuning.md`. `moe.int8_experts` also reaches the seam's prefill
  chunk cap through `Backend::moe_experts_int8`.
- **Per-kernel precision coverage for `native_gemm_kq_fma` and `splitk_reduce`
  (plan 23 S5d / S10):** added the `kq_fma_gemm` case family
  (`kernel_precision::kq_fma_gemm_matches_its_emulation`,
  `a_planted_dropped_kq_fma_k_slice_exceeds_the_bound`, `Order::SequentialFma`)
  covering `Q4_0`, `Q4_K`, and `Q6_K` across both tile widths (`t64`, `t128`),
  direct (including gemma-3's `k = 6912`) and split-K (`2`, `4`, and `8` slices
  with exact dispatched grid width and `splitk_reduce` verified), and wired
  `native_gemm_kq_` and `splitk_reduce` in `precision_table.rs`.
- **Known-defects list and staleness enforcement for the shadow GPU tolerance
  gate (plan 23 S8):**
  - `infr_llama::tolerance::known_defects` (`KnownDefect`, `KNOWN_DEFECTS`,
    `DeviceScope`, `RunEnv`, `DefectMatch`, `MatchedDefect`, `StaleDefect`,
    `KnownDefectReport`, `evaluate_run`, `evaluate_default_run`,
    `open_backlog_ids`, `validate_table`), keying every tracked defect by exact
    `TABLE` model name, exact `GPU_CONFIGS` name, device/capability scope,
    narrow failure signature (`MixedPhase` exact sorted canonical linear math,
    `Numeric` bounded by `max_measured`, `NotEmulated` refusal substring), and
    an open `### B-...` heading in `docs/backlog.md`.
  - Integrated into `infr_llama::tolerance::shadow` (`ShadowFailure`,
    `ShadowRunOutcome::finalize_for`,
    `ShadowRunOutcome::format_known_defect_lines`) and
    `infr_llama::tolerance::gate` (`Verdict::stale_known_defects`,
    `Verdict::unexpected_shadow_failures`): matched defects log as
    `known, <backlog> (<id>)` and do not fail `GateMode::Emulated`, while
    unexpected failures, worse numeric regressions, wrong mixing signatures, and
    stale known defects fail loudly (including `forced::settle` on live GPU
    runs, while skipping Metal `precision: None` and deep cases cleanly).
  - CI table-integrity and staleness tests in
    `infr_llama::tolerance::known_defects::tests` and
    `crates/infr-llama/tests/gpu_tolerance.rs`.
- **Shadow whole-model GPU tolerance gate (plan 23 S7):**
  - `infr_llama::tolerance::shadow` (`ShadowClass`, `ShadowFloor`, `floor`,
    `SHADOW_FLOORS`, `SHADOW_KL_MULTIPLE`, `ShadowBound`, `ShadowPhaseResult`,
    `ShadowVerdict`, `ShadowPhaseTotals`, `ShadowRouteTotals`,
    `ShadowRunOutcome`, `ShadowRunStatus`, `evaluate_prompt`), judging every
    emulated GPU run against its emulated CPU reference by the data type derived
    solely from its `PrecisionReport` (`kl_max` and `kl_mean` bounded by
    `(offset * SHADOW_KL_MULTIPLE).max(floor)`, fixed per-class near-tie `top1`
    agreement with `MIN_TOP1_SCORED` anti-vacuity, uniform-share MoE
    `route_flips`, and unmixed `PhaseMath::mixed()` honoring S5i's declared
    f32-router exemption).
  - `infr_llama::tolerance::gate::GateMode` (`TableWithShadow` logs shadow
    verdicts beside `TABLE` rows without altering the `TABLE` verdict;
    `Emulated` gates directly on the S7 shadow check, used automatically by
    `check_cached` when `rope.scaling != RopeScaling::File`) and
    `infr_llama::tolerance::gate::try_score_phases`.
  - `gpu_seam_tolerance_qwen3_1_7b` in
    `crates/infr-llama/tests/gpu_tolerance.rs` plus CI unit tests covering
    shadow bounds, anti-vacuity, mixing, `NotEmulated`, Metal `precision: None`,
    and gated opt-in YaRN runs.
- **Data-type offset report and per-data-type budgets (plan 23 S6):**
  - `infr_cpu::emulation::DataTypeProfile` (`f32`, `f16-operand`,
    `bf16-operand`, `int8`, `kv8`) and `Emulation::for_profile`, reusing
    `infr_core::emulate` and `CpuBackend::reference_emulating` (with routers on
    `Op::MoeRoute` and `Op::MoeFfn` kept in f32 per S5i).
  - `infr_llama::tolerance::offsets` (`OffsetReport`, `OffsetEntry`,
    `OffsetBudget`, depth-invariant `BUDGETS` per
    `(DataTypeProfile, OffsetPhase)` over `kl_max`, `kl_mean`, fixed near-tie
    top-1 agreement, and uniform-share MoE routing flips) and the checked-in
    generated report `crates/infr-llama/src/tolerance/offsets.toml` (80 entries
    across `Qwen3-0.6B-Q4_K_M.gguf` short + 16K, `gemma-3-1b-it-Q4_K_M.gguf`
    short + 16K, `Qwen3-1.7B-Q4_K_M.gguf` short, and `Bonsai-1.7B-Q1_0.gguf`
    short).
  - CI verification in `crates/infr-llama/tests/tolerance_offsets.rs` holding
    the checked-in report to its recorded inputs and budgets, plus the
    `INFR_UPDATE_OFFSETS=1` generator test (`generate_tolerance_offsets`).

### Changed

- **GitHub releases now use the version's `CHANGELOG.md` section as the release
  body.** `publish-github-release` extracts the tagged version's section and
  fails the release when it is missing, empty, or duplicated, replacing GitHub's
  generated notes, which list only merged pull requests and therefore omit
  changes pushed directly to `main`. The heading must match the tag's version
  without the leading `v` (a prerelease tag needs its suffix in the heading).
- **The pager and dense-streaming upload rings are priced at what the guard
  charges for them.** A ring that fits a device's staging heap is held at twice
  its bytes where the driver's budget for that heap, as the guard reads it, is
  below the heap's size — the rule the weight-load ring already follows — so a
  streamed or paged load plans the room the guard will really lack. A device the
  guard charges once is unaffected. On a device it charges twice, a streamed
  load can now choose the wholly-spilled cache where it previously kept part of
  it in VRAM.
- **The KV placement holds one buffer of room past the spill reserve, and the
  upload ring is priced at what the guard charges for it.** A cache places whole
  buffers, so the room one more buffer needs now stays free past the reserve —
  what a device that commits more than a buffer's price (the MX550 measured)
  takes out of it otherwise. Where a driver reports its staging heap's budget
  below the heap's size, the ring is priced at twice its bytes, the upper bound
  on what the guard's free figure loses to it.
- **The VRAM reserves that were fixed at 256 MiB are device parameters
  (`memory.guard_headroom_mib`, `memory.post_kv_reserve_mib`).** The allocation
  guard's headroom and the memory a live session commits after its KV cache are
  now read from the snapshot: the guard and the VRAM-first KV placement subtract
  one value (`VramInfo::guard_headroom`), the seam holds back the snapshot's
  `post_kv_reserve` on every budget after the cache, and a backend reports its
  value through `Backend::post_kv_reserve`. Both default to 256 MiB and no
  device row ships a smaller one yet; the MX550's measured lowering, and the two
  placement gaps that block it, are in `docs/backlog.md`
  (`B-MX550-VRAM-RESERVES`). `docs/kernel-tuning.md` documents both parameters.
- **Plain f32 FMA accumulation in `native_gemm_kq_fma` and plain `splitk_reduce`
  on its split-K path (plan 23 S10, `B-ACCURACY-HACKS-AFTER-PLAN-23`):** removed
  `kahanStep` and the second accumulator array `part[8][TNV]` from
  `crates/infr-vulkan/shaders/native_gemm_kq_fma.comp` so each slice accumulates
  directly into `acc[8][TNV]` with `fma(...)`, and switched
  `Recorder::matmul_kq_fma_splitk_at` to plain `splitk_reduce`. Per-op error
  against an f64 reference returns to the single running f32 FMA sum form
  (previously measured under RADV at `7.85e-7` RMS vs `native_gemv`'s `1.10e-7`
  — ~7.1× — on `gemma-3-1b` and `1.00e-5` vs `8.02e-7` — ~12.5× — on
  `Qwen3-0.6B`), held to its own `SequentialFma` emulation floor in
  `kq_fma_gemm_matches_its_emulation` (RMS `1.000×` floor on both RADV RX 7900
  XTX and Raphael iGPU). With `gemm.kq_fma=true`, `gemma3-1b`'s pre-plan-23
  `FloatNoCoopmat` `TABLE` row (against the unemulated f32 CPU reference) misses
  again on prompt 1 (`4.01e-3` on `Vulkan1` Raphael iGPU, `2.56e-3` on `Vulkan0`
  RX 7900 XTX vs `1.8e-3`) while the S7 shadow gate passes on both GPUs
  (`4.67e-4` / `8.62e-5` vs `4.34e-3`). Overflowing sums write `±inf` again
  rather than Kahan's `NaN` (`inf − inf`). Prefill with the tile forced
  (gemma-3-1b-it Q4_K_M,
  `INFR_NO_I8DOT=1 INFR_NO_COOPMAT=1 INFR_TUNE=gemm.kq_fma=true`, RADV Mesa
  26.3.1, under `gatr perf`, builds alternated): RX 7900 XTX pp512 1468.2 to
  1479.8 t/s (+0.8%), pp2048 1496.1 to 1501.5 (+0.4%), pp512 at depth 4096
  1425.0 to 1434.4 (+0.7%) and at depth 16384 1338.7 to 1350.3 (+0.9%), 3 rounds
  of `-r 3`; Raphael iGPU pp512 23.53 to 23.73 (+0.9%, 3 rounds) and at depth
  4096 23.2 to 23.4 (+0.9%, 2 rounds), `-r 1`, taken at a 1-minute load of about
  1.9 and so indicative only (within the spread of so few rounds); there the
  Q6_K tile's device time fell 25% and the Q4_K tile's 11%.

### Removed

- **`splitk_reduce_kahan` (`splitk_reduce.comp -DKAHAN`) and pre-plan-23
  Kahan-enforcement parity tests (plan 23 S10):** retired the `-DKAHAN` build of
  `splitk_reduce.comp` (`splitk_reduce_kahan_spv`, `precision_tokens.txt` entry)
  and removed `nc_kq_fma_gemm_is_as_accurate_as_the_gemv` and
  `nc_kq_fma_splitk_is_as_accurate_as_the_gemv` from
  `crates/infr-vulkan/tests/nc_gemm_parity.rs` (replaced by
  `kernel_precision::kq_fma_gemm_matches_its_emulation`).

## [0.6.0] - 2026-12-11

### Breaking

- **`infr_vulkan::Recorder::linear_mmv_q2_warp_at`,
  `linear_mmv_q2_warp_mode_at`, `linear_mmv_q2_warp_mrow_at`, and
  `linear_mmv_q2_warp_mrow_mode_at` now take `dtype: infr_core::DType` as their
  first parameter** (`DType::Q2_0` or `DType::Pq2_0`) so the 1-warp int8 `dp4a`
  GEMV and its multi-row MTP-verify twin dispatch both block sizes (`64` and
  `128`) without separate recorder entry points.
- **`infr_core::precision` router exemption API (plan 23 S5i):** `OpRole` gains
  `OpRole::Router` (`Op::MoeRoute`, and `Part::Router` of `Op::MoeFfn`),
  `Weight` gains `Weight::F32` (native f32 weights distinct from
  `Weight::Widened`), `DispatchTag` gains `pub router_row: bool` (with
  `is_router_exempt` and `is_router_conflict`), `Precision` gains
  `is_f32_linear`, and `PhaseMath` gains `pub router: Vec<Math>`. Code matching
  exhaustively on `OpRole` or `Weight`, or constructing `DispatchTag` /
  `PhaseMath` field by field, needs the new variants and fields;
  `infr tune check --json` also emits `"router"` per precision phase.
- **`infr_prof_rt::Guard` is now `!Send + !Sync`.** Dropping a span guard pops
  from the dropping thread's thread-local stack, so moving or sharing a `Guard`
  across threads is now refused at compile time.
- **Removed `infr_core::tier::EnvRows`.** The row-count knob clamp table had no
  remaining callers after the Vulkan knobs it served moved to tuning parameters
  (whose parameter ranges carry the clamp), and is removed with no alias.
- **`infr_vulkan::VramInfo` gains a public field
  `configured_limit: Option<u64>`** (alongside
  `VramInfo::device_total(&self) -> u64`) and **`infr_server::DeviceMemory`
  gains two public fields, `device_total_bytes: u64` and
  `limit_bytes: Option<u64>`.** Code that builds either struct field by field
  needs the new fields.
- **A bare Hugging Face model reference (`org/repo`, without `:quant`) now
  resolves only the default quant (`Q4_K_M`) in the local cache and fetches it
  when absent**, matching `llama-cli -hf` instead of silently running another
  cached quant (`Q8_0`, `Q5_K_M`, etc.). Cached safetensors model directories
  (with no model GGUF) still resolve for bare refs, and remote repositories that
  ship no `Q4_K_M` still fall back on download with a log notice naming the
  chosen file (reusing the cached blob when already on disk).
- **`infr_server::GenParams` and `infr_server::ChatRequest` have a new public
  field, `repeat_last_n`** (`Option<usize>` on `GenParams`,
  `Option<serde_json::Value>` on `ChatRequest`). Code that builds either struct
  field by field needs the field (`..Default::default()` covers `GenParams`).
- **`infr_llama::BenchPlacement::kv_q8` is replaced by `kv_k: DType` and
  `kv_v: DType`, and `infr bench --json` emits `"kv_k"` and `"kv_v"` strings
  instead of `"kv_q8"`.** `BenchPlacement` now carries the actual K and V cache
  element dtypes the Vulkan session built (covering explicit `kv.type_k` /
  `kv.type_v`, the placement ladder's auto-Q8 pin, and live-room re-clamps) with
  no alias kept for `kv_q8`.
- **`infr_gguf::hf_layout::index_files(&Value)` is replaced by
  `hf_layout::read_index_files(reader, max_bytes)`.** The old helper took a
  pre-parsed `serde_json::Value` tree; callers now stream directly from an
  `io::Read` under a byte cap (normally `hf_layout::MAX_INDEX_BYTES`, 64 MiB),
  with no alias kept for `index_files`.
- **`infr_core::Capabilities` has a new public field, `exl3`**, an
  `infr_core::Exl3Weights` (new, exported from the crate root: `Refused`, the
  default, `DenseF16`, `DenseF16Unpadded`, `DenseF32`, `Native`) saying how a
  backend takes an EXL3 weight. Code that builds a `Capabilities` field by field
  names it, or takes `..Default::default()`, which refuses EXL3. The CPU backend
  answers `DenseF32` in reference mode (not when emulating a GPU) and `DenseF16`
  otherwise, Vulkan `Native` (`DenseF16Unpadded` with `exl3.native` off), Metal
  `Refused`.
- **Host profiling is the `profile` cargo feature, not `INFR_PROFILE=1`.** The
  build-time `INFR_PROFILE` variable and the five `build.rs` inputs that turned
  it into `cfg(infr_profile)` are gone; build the instrumented binary with
  `cargo build --release -p infr-cli --features profile` instead. The feature
  exists on `infr-core`, `infr-gguf`, `infr-cpu`, `infr-vulkan`, `infr-llama`
  and `infr-cli`, each enabling the others' below it, and makes `infr-prof` an
  optional dependency, which ends the `unused dependency infr-prof` warning on
  `infr-core`. The exit report's heading reads `== profile report: ...` and the
  runtime profilers (`INFR_PROF_OPS`, `INFR_PROF_STAGES`, ...) are unchanged.
- **A `sampling.temp` or `sampling.top_p` outside its range is a hard error.**
  `--temp nan` used to sample at temperature 1 and `--top-p nan` never cut, with
  no message; a value from the config file, `INFR_TEMP` / `INFR_TOP_P`, a flag
  or `--set` is now refused with `ConfigError::Value` naming `sampling.temp`
  (accepted: 0 to 2) or `sampling.top_p` (0 to 1), as the server already refuses
  a request outside them. A recommendation read from a model file
  (`generation_config.json`, the GGUF) that is outside them is skipped with a
  warning and the earlier layer's value, ultimately the arch table's, stays.
  `Config::load` and `Config::load_from_env` run the check; the new
  `Config::resolve` does it for a list of layers, and `Config::load_from_layers`
  stays unchecked. New public items in `infr_core::config`:
  `SamplingCfg::validate`, `TEMPERATURE_RANGE`, `TOP_P_RANGE`.
- **A malformed `INFR_*` number, size or MiB count is a hard error.** An
  unparseable value for a numeric knob (`INFR_CTX=banana`,
  `INFR_REQUEST_TIMEOUT_SECS=30s`, an empty `INFR_KV_OVERFLOW_VRAM_MB`) used to
  be dropped silently and left the default in place, which for a serve limit
  meant no limit and no message. `ConfigLayer::env()` now returns
  `ConfigError::Env` naming the variable and the value. `0` is refused where it
  means nothing: `INFR_UBATCH_PARALLEL`, `INFR_KV_SLOTS`, `INFR_MAX_TOKENS_CAP`,
  `INFR_SERVE_MAX_BODY_BYTES`, and `INFR_BDA_CHUNK_ELEMS` / `_BYTES` below 2
  (these were dropped before). `INFR_UBATCH=0` stays accepted.
  `infr_core::config::Config::load_from_env` returns
  `Result<Config, ConfigError>` instead of `Config`, and no longer falls back to
  the defaults on a rejected layer. `infr_cpu::CpuBackend::new`, `reference` and
  `Default` panic with that message on a rejected environment; build the config
  with `load_from_env` and call `new_with` to handle it.
- **`infr_core::config::VulkanCfg` has a new public field, `act_recycle_mb`, and
  `infr_vulkan::VulkanBackend` a new public method, `activations_held`.** Code
  that builds a `VulkanCfg` field by field needs the field (`..Default` covers
  it); the method returns the bytes the activation cache holds.
- **`infr_llama::GenStats` has a new public field, `grammar_stuck`**, set when a
  constrained generation ended on a grammar that was not accepting and allowed
  no token. Code that builds a `GenStats` field by field needs it; `..Default`
  covers it.
- **`serve.api_key` is now `serve.api_keys`, a list.** The single bearer token
  (`[serve] api_key`, `INFR_API_KEY`, `--set serve.api_key=…`) is gone, with no
  alias; `INFR_API_KEYS` takes a comma-separated list, the file a list, and any
  one listed key is accepted. Unset, empty or only empty entries still means no
  auth. `infr_server::GenParams` has a new public field, `tenant`, and
  `infr_llama::sampling::RequestCtx` a `with_tenant` method that sets it.
- **Tool-call parsing takes the request's tool schemas.**
  `infr_chat::ChatStream::new` takes `Option<ToolSchemas>` instead of
  `allow_tools: bool` (`None` parses no calls) and a second argument, `thinking`
  (whether thinking is on for the request; see Fixed), `infr_chat::split_think`
  and `split_reasoning` (also re-exported by `infr_engine`) take the same flag
  as a second argument, `infr_llama::chat::Chat::new` takes it as a second
  argument, and `infr_chat::parse_any_tool_calls` and `parse_hermes_tool_calls`
  (also re-exported by `infr_engine`) take a `&ToolSchemas` second argument; the
  pipe dialect's `parse_tool_calls` is unchanged. An empty `ToolSchemas` parses
  the marked dialects but never a bare-JSON call.
- **Removed `infr_vulkan::linear::native_dense_dtypes()`**; the roster is now
  `infr_core::tensor::NATIVE_DENSE_DTYPES`, beside a new `EMBED_GATHER_DTYPES`.
  `native_dense_supported` and `embed_gather_supported` moved to
  `infr_core::tensor` too, and `infr_vulkan::linear` re-exports both. The CPU
  reference of the tolerance gate decides from these tables, so they sit in a
  crate the reference cache's fingerprint hashes.
- **Unsupported message content is a `400`, not dropped.**
  `POST /v1/chat/completions` answers `400 invalid_request_error` with
  `param: "messages"` for an `image_url`, `input_audio`, `file` or any other
  non-text content part, and for a `content` that is a number, a boolean or an
  object; both used to answer `200` with the part dropped or the value pasted
  into the prompt as JSON text. `null` content, string content and `text` parts
  are unchanged, and an assistant `refusal` part is read as its text. Malformed
  parts (a bare string element, a part with no `type`, a text part whose `text`
  is not a string) and a `refusal` part outside an assistant message are refused
  too. `infr_server::flatten_content` takes the message's role and returns
  `Result<String, ParamError>`.
- **`Backend::kv_row_align` returns a `KvRowAlign`, not a `usize`.** The
  alignment now says from which context length it pads (`KvRowAlign::always`,
  `KvRowAlign::from_ctx`, `KvRowAlign::capacity`; a `usize` converts with
  `From`), and `infr_llama::seam::kv_rows_at` and `window_ring_rows` take it.
  Metal pads every context as before; the CPU backend pads none.
- **`infr_core::config::Config` and `PartialConfig` have a new public field,
  `rope`** (a `RopeCfg` and a `PartialRopeCfg`; the new `RopeScaling` and
  `YarnOptIn` types and `RopeCfg::yarn_opt_in` sit beside them), so a struct
  literal of either needs it; `Config::default()` and the layers are unchanged.
  `infr_llama::Config` gains `from_gguf_with_rope` and `yarn_score_gain_for`;
  `from_gguf` and `yarn_score_gain` keep their signatures.
- **`infr_llama::tolerance::gate::Evaluation` and
  `infr_llama::tolerance::greedy::GreedyOutcome` each have a new public field,
  `bound_failures`**: the part of `failures` that is a comparison with a bound
  (a metric past its row's limit, an expert selection off the reference's, a
  greedy token off the reference's); `failures` still holds everything, so a
  struct literal that names every field no longer compiles but a reader of
  `failures` is unchanged. `Verdict::bound_failures()` and
  `Verdict::harness_failures()` are new and split `Verdict::failures()` the same
  way.

- **`GenParams::stream` and `req: Option<&RequestCtx>` on the MTP and Metal
  speculative drivers.** `infr_server::GenParams` has a new public field,
  `stream`, set from the request. `SeamModel::generate_metal_spec` (macOS) and
  `infr_llama::mtp::generate_mtp_spec_{vulkan,vulkan_timed,vulkan_timed_on,metal,metal_timed,cpu_timed}`
  now take `req: Option<&RequestCtx>` before `on_piece`; pass `None` for the
  previous behaviour.
- **`DType::Exl3`, and `Gguf::exl3_weights`.** `infr_core::DType` has a new
  variant, `Exl3` (ExLlamaV3's trellis tiles), so an exhaustive `match` on it
  needs an arm. It has no block geometry: `decode_spec::block_layout` returns
  `(0, 0)`, `infr_gguf::dequant::dequant_block` refuses it by name,
  `infr_gguf::nbytes` panics with a message naming it, and no per-row path takes
  it. `infr_gguf::Gguf` has a new public accessor `exl3_weights()` and a new
  public type `infr_gguf::Exl3Weight`.
- **Four contributor knobs gained the `INFR_` prefix** that every variable the
  project reads now carries (a guard in `infr-core`'s config tests enforces it):
  `TUNING_SNAPSHOT_UPDATE` is `INFR_TUNING_SNAPSHOT_UPDATE` (regenerates the
  tuning snapshots), `BW_SCAN_MIB` is `INFR_BW_SCAN_MIB` (the `bw_scan` test's
  source size), `MATH_HARD_OUT` is `INFR_MATH_HARD_OUT` (the exhaustive math
  test's hard-case file) and `N` is `INFR_LOGITS_TAIL_N` (the `logits_tail`
  timing's vocabulary size). No alias: the old names are ignored. They only
  affect `cargo test` runs; the build-time `REFCACHE_CODE_FINGERPRINT` and
  `REFCACHE_CODE_CRATES`, which `infr-llama/build.rs` sets itself, became
  `INFR_REFCACHE_CODE_FINGERPRINT` and `INFR_REFCACHE_CODE_CRATES` and are not
  user-settable.

### Added

- **Full int8 `dp4a` Vulkan kernel tier for `DType::Pq2_0` (Prism ML Bonsai-2
  group-128 ternary, ggml id 142, `34 B/128 elems`)**: parameterized
  `native_mmv_q2_warp.comp`, `native_mmv_q2_warp_mrow.comp`,
  `native_mmv_mrow.comp`, `native_gemm_mmq_q2_0.comp`,
  `native_gemm_mmq_wide.comp`, and `kq_stage.glsl` (`native_gemm_i8cm_kq.comp`)
  on `-DQ2_0_QK=128u` (29 new `pq2_0` shader stems), added `DType::Pq2_0` to
  `MOE_MMQ_DTYPES` / `MOE_MMQ_PAGED_DTYPES` and `MMV_MW_DTYPES`
  (`mmv_mw.decode_int8@pq2_0` and `mmv_mrow.prefill_int8@pq2_0`, both defaulting
  to `true`), enforced 128-element `in_f`/`w_off` alignment on the wide, 1-warp,
  and int8-coopmat tiers, and added `Int8` and `KvQ8` tolerance rows for
  `Ternary-Bonsai-2-2B-PQ2_0.gguf` (passing `gpu_seam_tolerance_bonsai2_pq2_0`
  on Intel Xe1 `Vulkan0` and NVIDIA MX550 `Vulkan1`). Measured on
  `Ternary-Bonsai-2-2B-PQ2_0.gguf` (`gatr perf`, alternated int8 default vs
  `kernels.vulkan.i8_dot=false`): NVIDIA MX550 (`Vulkan1`, driver 620.85.02)
  `pp512` `9.89 → 1156.46 t/s` (`116.9×`), `pp2048` `9.89 → 1104.53 t/s`
  (`111.7×`), `tg128` `7.12 → 111.11 t/s` (`15.6×`); Intel Xe1 (`Vulkan0`, Mesa
  26.3.1 ANV) `pp512` `15.30 → 366.19 t/s` (`23.9×`), `pp2048`
  `16.30 → 376.13 t/s` (`23.1×`), `tg128` `8.43 → 28.32 t/s` (`3.36×`).
- **CI `dist` baseline-CPU check for all `x86_64-*` release artifacts**
  (`.github/scripts/check-x86-baseline.sh`, run before packaging on
  `x86_64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`, and
  `x86_64-apple-darwin`): streams `llvm-tools`'s `llvm-objdump` over the built
  binary and fails the release job if legacy-SSE move instructions are absent or
  VEX/EVEX moves exceed 25% of legacy-SSE moves, catching accidental
  `-C target-cpu=native` release builds.
- **`GET /status` and `infr tune show` report `INFR_VRAM_LIMIT` and real device
  totals.** `GET /status` keeps `total_bytes` and `available_bytes` as the
  budget in force and adds `device_total_bytes` (the device's real total) and
  `limit_bytes` (the configured `INFR_VRAM_LIMIT` / `kernels.vulkan.vram_limit`
  in bytes, or `null` when unset). `infr tune show` inserts a `memory:` line
  right after `device:` (and adds a `"memory"` object under `--json` with the
  same fields as `/status`).
- **One-line startup warning when `kv.overflow` (`INFR_KV_OVERFLOW`) is set on a
  discrete Vulkan driver without `VK_EXT_memory_budget`**
  (`infr_vulkan::kv_overflow_no_budget_warning`), explaining that the flag has
  no effect because live VRAM headroom cannot be measured and KV spill stays
  off.
- **`repeat_last_n` request field on `/v1/chat/completions` and
  `/v1/completions`**: non-negative integer (`0..=i32::MAX`, default `64`, `0`
  to disable `repeat_penalty`) controlling the window size for `repeat_penalty`.
  Invalid values (negative, non-integer, out of range) answer
  `400 invalid_request_error` naming `repeat_last_n`.

- **`exl3.prefill_coopmat` tuning key**
  (`--set kernels.vulkan.tune.exl3.prefill_coopmat=V`,
  `INFR_TUNE=exl3.prefill_coopmat=V`, default `false`): whether the native EXL3
  multi-row linear's f16 GEMM may take the f16 cooperative-matrix tier on a
  device that has one. Defaulting to `false` takes `native_gemm_fma_f16` on f32
  activations, keeping native EXL3 prefill within its tolerance bounds on GPUs
  with f16 cooperative matrices (coopmat rounds the rotated activations to f16,
  which spread Qwen3's first-token outlier activation across lanes and pushed
  `gpu_seam_tolerance_exl3_qwen3` past its row at position 0 on an RX 7900 XTX
  under RADV). No other model's GEMM choice is read from it.

- **`exl3_mmv.fuse_had` tuning key**
  (`--set kernels.vulkan.tune.exl3_mmv.fuse_had=V`,
  `INFR_TUNE=exl3_mmv.fuse_had=V`, default `false`; built-in row
  `radv-rdna3-exl3-fuse-had` sets `true` for discrete RDNA3 under Mesa RADV):
  whether a one-row native EXL3 projection folds its forward and inverse
  Hadamard rotations into two dispatches (`exl3_mmv_had_w{1,2,4}`, which rotates
  in shared memory the 128-blocks each k range reads, and `exl3_reduce_had`,
  which fuses split-K reduction with the inverse rotation whatever
  `exl3_mmv.split_k` is) instead of running up to four (`hadamard`,
  `exl3_mmv_w{1,2,4}`, `splitk_reduce` while `exl3_mmv.split_k > 1`, and
  `hadamard`); prefill is unchanged. Output is bit-identical across both paths
  (sharing `hadamard.glsl` with `hadamard.comp` and summing planes in
  `splitk_reduce`'s order), with `exl3_mmv.warps` selecting the `w{1,2,4}` build
  and `exl3_mmv.split_k` setting the plane count. Defaulting to `false` avoids
  the 4 to 12% decode regression measured on bandwidth-bound integrated and
  entry-discrete GPUs (Intel Xe1 ANV `0.931x` at `tg128` / `0.941x` at `d4096`,
  NVIDIA MX550 `0.958x`, AMD Raphael iGPU RADV `0.879x` at `tg128` / `0.888x` at
  `d4096`), where each split-K workgroup repeats its block rotations, while
  keeping the +4.6 to +6.1% win across `d0`, `d4096`, and `d16384` on
  dispatch-bound RX 7900 XTX RADV. Every tuning hash and snapshot updates with
  the new key.

- **`infr_vulkan::bench::run`**, a runner that keeps a GPU bench's submits under
  the time budget a forward runs under. It probes the op's GPU time and cuts
  segments by the largest per-op segment average measured so far (the probe's,
  then each completed segment's), under `submit.budget_ms` (at most
  `infr_core::SUBMIT_BUDGET_NS`), and pipelines them as a forward does. An op
  that turns out costlier than estimated overruns the segments cut before it was
  measured, for a few segments with no fixed count, until a segment of the new
  cost has been measured; a cost that rises continuously overruns without bound,
  so ops must cost the same or step rarely (one `run` per point of a sweep). It
  returns a `BenchReport`: per-segment GPU ns, the GPU and host windows,
  dispatches, `segments()`, `host_per_op()`, `max_segment_ns()` and
  `over_budget()`. Warm up before calling: the probe assumes steady clocks.

- **`infr_vulkan::Recorder::finish_timed` and `PendingSegment::wait_timed`**
  return the last segment's GPU time in nanoseconds (`Result<Option<u64>>`),
  from the same timestamps the submit splitter reads; `None` on a queue that
  writes no timestamps. `finish` and `wait` are unchanged and discard it.

- **Tuning parameters `exl3_dequant.tiles`, `exl3_mmv.warps` and
  `exl3_mmv.split_k`**, for the EXL3 trellis kernels `exl3_dequant` (the trellis
  to the exact fp16 `W_hat`) and `exl3_mmv` (the decode GEMV over the trellis),
  settable like any tuning parameter (`INFR_TUNE=exl3_mmv.warps=4`,
  `--set kernels.vulkan.tune.exl3_mmv.warps=4`, or the config file): `2`, `4` or
  `8` tiles per dequant workgroup (default `4`), `1`, `2` or `4` strips of 16
  columns per GEMV workgroup (default `2`), and `1..=16` k ranges (default `4`).
  The native EXL3 path runs them (below); no device has measured them. Every
  tuning hash and snapshot changes once, as it does when any parameter is added.
- **EXL3 models run on Vulkan on their packed trellis** (plan 31 S7d-1, S7d-3).
  Each attention and feed-forward projection is the graph `Hadamard` (forward,
  `suh`), `Linear` on the trellis, `Hadamard` (inverse, `svh / 128`): one row
  takes the trellis GEMV `exl3_mmv` (or the fused `exl3_mmv_had` /
  `exl3_reduce_had` pair when `exl3_mmv.fuse_had` is enabled), and more rows
  dequantize the trellis into a scratch `W_hat` (`exl3_dequant`) for the f16
  GEMM (`native_gemm_fma_f16` by default; see `exl3.prefill_coopmat`). A 3 bpw
  0.6B model now loads on the 2 GiB MX550, which could not hold its dense F16
  weights. The LM head stays a dense F16 weight. A width padded by ExLlamaV3 to
  a multiple of 128, an EXL3 weight that is not such a projection, and a model
  whose graph does not wrap every trellis `Linear` in its rotations are refused
  with a message, and Metal still refuses EXL3 (plan 31 S7e). Native is the
  default because it is closer to the f32 reference and is about 1.9 times
  smaller for the `Qwen3-0.6B-exl3` 3.0 bpw test model (projections about 5
  times smaller; 593,002,496 bytes packed vs 1,503,133,696 bytes dense, with the
  head and embedding F16 either way). Its prefill is slower than the dense route
  on the Xe1 (0.78 at pp512, narrowing to 0.95 at a depth of 16384) and its
  decode at depth is faster; `exl3.native=false` selects the dense F16 fallback
  dequantized at load (`DenseF16Unpadded`, taking `16 / bits` times the packed
  VRAM and refusing on cards without room). `Gguf::hf_dir()` gives the directory
  a Hugging Face model was read from, and `hf_layout::IDENTITY_FILES` and
  `hf_layout::QUANTIZATION_CONFIG` name the files beside its weights.
- **`infr_llama::weight_footprint_for(g, mode)`** prices a model's weights for a
  backend's EXL3 mode (the packed trellis, its f32 sign vectors and one `W_hat`
  scratch in `Native` mode); `weight_footprint` is the dense pricing.
- **Tuning parameter `exl3.native`** (default `true`;
  `--set kernels.vulkan.tune.exl3.native=false`, `INFR_TUNE=exl3.native=false`):
  off runs the dense F16 weights dequantized at load instead, which take about
  `16 / bits` times the VRAM.

- **Tuning parameter `memory.wddm_budget_pct`: the share of each device-local
  heap that a Windows discrete device's memory budget is held at.** It replaces
  the fixed 85% constant (`WDDM_DISCRETE_BUDGET_NUM` / `_DEN`), so the cap is
  named in `infr tune show`, settable (`INFR_TUNE=memory.wddm_budget_pct=100`,
  `--set kernels.vulkan.tune.memory.wddm_budget_pct=100`, or the config file)
  and 1 to 100, where 100 turns the cap off. The default stays 85 for every
  driver; the new row `amd-proprietary-rdna4-wddm-budget-90` sets 90 for RDNA4
  under the AMD Windows driver. The cap was measured on the RX 7900 XTX only
  (commit `14c49034`: `heapBudget` about 97% of the heap idle, about 85% once
  the weights are allocated); on the RX 9060 XT under AMD Windows 26.11.2
  (2.0.416), with the cap off, it read 15419.5 MiB idle (94.6% of the 16304 MiB
  heap), about 15080 MiB (92.5%) once the weights were allocated, and held at
  15082.8 MiB over about 8.5 minutes of `tg128` at d12288 (Qwen3-14B `Q6_K`, 15
  reps at 21.42 to 21.44 t/s, no demotion), so 90% sits under what the driver
  keeps granting. The device log says at info level when the cap is below the
  driver's idle budget. The parameter is read only on Windows, on a discrete
  device that reports `VK_EXT_memory_budget`; `infr tune show` says so where it
  is not. Every tuning hash, snapshot and `tune:` banner changes once, each
  gaining the new line.
- **EXL3 models run on the CPU backend** (plan 31 S7c). An ExLlamaV3 directory
  no longer stops at load on the CPU backend: each EXL3 linear is dequantized
  once at load (`infr_gguf::exl3::dequant_exl3`) into a dense F16 weight, and a
  stored width ExLlamaV3 padded to a multiple of 128 is sliced back to the
  config's. **Memory:** the dense F16 copy made at load replaces the packed
  trellis in RAM at `16 / K` times its size, the known limit of this path; peak
  RSS was 2,153,216 KiB (about 2.05 GiB), about 3.7 times the 594,777,400-byte
  `model.safetensors`, against 471,608 KiB, about 1.2 times the 396,705,472-byte
  file, for the same model as a Q4_K_M GGUF (unsloth). One run each, on an
  i7-1355U laptop under Linux, a release build, peak RSS from the kernel's
  maxrss for the child, command
  `infr run <model> "The capital of France is" --dev cpu --ctx 512 --max-new 4 --temp 0 --no-think`.
  A native trellis dot that removes this is not written yet. Metal still refuses
  an EXL3 model with "EXL3 on the metal backend is not implemented yet" until
  its kernels land (plan 31 S7e). Scored against ExLlamaV3 on the `3.0bpw`
  model's last row: top-1 ` Paris` agrees, logit deviation 0.0008, KL 1.2e-5,
  inside the limits of the tolerance table's ERNIE-4.5-0.3B-PT-F16 `Float` row
  (borrowed, not derived).

- **`infr_gguf::exl3`, the host dequant of an EXL3 matrix** (plan 31 S7b-2):
  `dequant_exl3_rotated` gives the fp16 rotated weight, bit-exact with
  ExLlamaV3's `reconstruct`, and `dequant_exl3` the full `[in, out]` f32 weight
  with the 128-block Hadamards and the `suh` / `svh` scales applied, for integer
  bit widths 1 to 8 and the 3inst codebook. `codebook_3inst`, `TILE_PERM` and
  `tile_words` expose the pieces. The per-row `dequant_block` still refuses the
  dtype (a row has no meaning). `infr_core::graph::hadamard_block`, the
  butterfly `Op::Hadamard` defines (it panics on a length that is not a power of
  two), is now public (the CPU backend's own copy moved there).
  `scripts/exl3_dump_tensors.py` dumps the oracle tensors.

- **`infr_cpu::emulation::Emulation::cpu_production_int8`, `ActSim::CPU_Q8` and
  `ActSim::CPU_Q8_32`** (plan 23 S4): the production CPU's own activation
  quantizers (the 256-element one with its outlier split, the 32-element one) as
  an emulation, for a reference that computes what production does up to the
  order of each dot's sum. Held in CI by `cpu_emulation.rs` on a synthetic
  quantized model: production is bit-identical over thread counts and SIMD
  tiers, and 2.5e3 times closer to this reference than to the f32 one on Q4_K
  and Q6_K.

- **EXL3 model directories are recognised and validated** (plan 31 S7b-1). A
  Hugging Face directory whose `config.json` has a `quantization_config` with
  `quant_method` `exl3` (ExLlamaV3, e.g. `turboderp/Qwen3-0.6B-exl3`) now opens:
  each linear's `.trellis`, `.suh` and `.svh` tensors are grouped into one
  `Exl3` weight with its scale vectors, the stored `lm_head` is the output head
  whatever `tie_word_embeddings` says, and `quantization_config.json`'s
  `tensor_storage` is checked against the weight files. Refused at open, by
  name: another `quantization_config` version or an unknown key, half-integer or
  out-of-range bit widths, the `mcg` and `mul1` codebooks (only the default
  3inst is read), a linear's `.bias`, `.scale` or legacy packed `.su` / `.sv`,
  an incomplete linear, and a width that is not a multiple of 128. Such models
  run on the CPU backend (dense F16, see above) and the Vulkan backend (packed
  trellis by default, or dense F16 with `exl3.native=false`, see above); Metal
  still refuses EXL3. The safetensors reader accepts `I16` only for a `.trellis`
  tensor and `I32` only for a codebook marker.

- **`RequestCtx::with_tail_flush` and `flushes_tail`** make a decode emit the
  incomplete UTF-8 tail it still holds when it ends (see Fixed). It is off
  unless set, so a generation with no request, such as `infr run`, `infr bench`
  and the goldens, is unchanged. `infr serve` sets it for a request that is not
  streamed.

- **Run-time YaRN: `rope.scaling`, `rope.scale`, `rope.yarn_orig_ctx`**
  (`INFR_ROPE_SCALING`, `INFR_ROPE_SCALE`, `INFR_ROPE_YARN_ORIG_CTX`,
  `--set rope.…`) is llama.cpp's
  `--rope-scaling yarn --rope-scale N --yarn-orig-ctx M`, for the extended
  context Qwen2.5 (qwen2), Qwen3 (qwen3, qwen3moe) and SmolLM3 (smollm3)
  document. It runs through the one YaRN path a file declaring YaRN takes, so a
  file with no scaling plus `rope.scale = F` and `rope.yarn_orig_ctx = M` gives
  the same CPU logits, bit for bit, as that file declaring `yarn` with `F` and
  `M`. On smollm3 YaRN's score gain applies on the rope layers only, since its
  NoPE layers rope nothing. The original context is `rope.yarn_orig_ctx`, else
  the file's `rope.scaling.original_context_length`, else its `context_length`,
  and the file's `rope.scaling.yarn_ext_factor` and `yarn_beta_fast` /
  `yarn_beta_slow` are honoured, as llama.cpp does. The default,
  `rope.scaling = file`, leaves every model exactly as its file declares it. A
  request is refused at load, naming the key, when `rope.scale` or
  `rope.yarn_orig_ctx` is set without `yarn`, when `rope.scale` is missing or
  not above 1, on any other arch, on a file that already declares `yarn` or
  carries `rope_freqs.weight`, on a file whose `yarn_ext_factor` is 0, and on a
  rope narrower than the head. The speculative draft model loads under the same
  configuration, so the opt-in applies to it too and a draft of another arch is
  refused. Every KV type and compute path is allowed under it, as in llama.cpp,
  with no auto-disabling: its attention gain amplifies arithmetic error, so
  infr's q8_0 KV cache and int8 activations carry more error under YaRN than
  without it while its float path stays tight (with q8_0 KV, llama.cpp and infr
  are of the same order of magnitude, with or without YaRN). The tolerance
  harness reports YaRN's accuracy against the rows and does not gate it until
  plan 23 S7: its float runs print every figure (against the f32 and the
  emulated reference; the deep gate, the f32 reference only) and a bound they
  cross is a report line, not a failure, while a harness fault (a run that
  errors, a non-finite logit, a greedy chain failure) still fails; its quantized
  runs are skipped. See `docs/config.md`.

- **`serve.prefix_cache_per_key`** (`INFR_SERVE_PREFIX_CACHE_PER_KEY=1`,
  `--set serve.prefix_cache_per_key=true`), off by default, partitions the KV
  prefix cache per API key. A request then reuses only a prefix its own key
  cached (no continuing, seeding from or recycling another key's slot), so a
  client can no longer tell from `cached_tokens` or the time to first token
  whether another client's prompt starts with a prefix it guessed. With it on
  and no key in `serve.api_keys`, `infr serve` refuses to start. Metal
  speculative decoding refuses such a request.

- **`infr_chat::ToolSchemas`** (re-exported by `infr_engine`) holds the tools a
  request offers, with the kinds each parameter's schema admits (`type`,
  `enum`/`const`, `anyOf`/`oneOf`/`allOf`, local `$ref`), built with
  `ToolSchemas::from_tools(&tools)`.
- **`infr_chat::TemplateError::raised()`** returns the message a template passed
  to `raise_exception`, or `None` for any other render failure, and
  `infr_engine` now re-exports `TemplateError`.
- **`infr_gguf::hf_layout::MAX_INDEX_BYTES`** is the size cap for a shard index,
  and **`hf_layout::check_shard_file_name`** is now public: the rule that a
  shard named by an index is a plain `.safetensors` file name in the model
  directory.
- **`kernels.vulkan.act_recycle_mb` (`INFR_ACT_RECYCLE_MB`): the Vulkan backend
  keeps dropped per-forward activation buffers for the next forward.**
  gpu-allocator 0.28 destroys a shared block as soon as its last buffer is freed
  (unless it is the memory type's last open block), so a forward whose transient
  buffers fill several growing blocks opened and destroyed them every time (5
  blocks a forward on Qwen3.5-0.8B on the Intel Xe1, 2 to 5% of prefill). A
  dropped activation buffer in a shared block is now held, allocated, and the
  next request of exactly its size takes it back. The budget is 64 MiB by
  default; `0` turns the cache off. Buffers over the budget are freed oldest
  first, and everything is given back when an allocation is refused (it is then
  tried once more), when a unified-memory spill decision counts on it, and at
  teardown. `VulkanBackend::vram` adds the held bytes to the room it reports, as
  an upper bound, and drains nothing; `INFR_PROF_VRAM=1` prints them as
  `held for reuse`. KV, weights, staging, readback and dedicated buffers are
  never held.

### Changed

- **Built-in cache-aware decode GQA ladder rows (`"1@0;2@1"`) for Intel Xe1 ANV
  and NVIDIA MX550** (`intel-xe-lp-anv-integrated-decode-gqa-ladder` and
  `nvidia-mx550-decode-gqa-ladder` in
  `crates/infr-vulkan/src/tuning/table.toml`). Both GPUs now take
  `attn_split.decode_gqa_heads = 1` while a layer's K/V fits in the swept
  last-level cache (+2.4% to +3.3% at `d0` on Xe1 ANV; +0.9% to +2.6% at `d0` on
  MX550) and `2` past one cache (+15.9% at `d16384` on Xe1 ANV; +6.5% to +9.9%
  at `d4096`/`d7168` on MX550), while dropping `auto`'s `4@4` step, which
  regressed 4:1 GQA decode on both devices (-64% to -67% on Xe1 ANV, -4.5% on
  MX550). Output is bit-identical across `1`, `2`, and `4`. Updates the
  `intel-rplu-igpu-anv` and `mx550-nvidia` tuning snapshots and hashes.
- **MoE f32 routers are exempt from `PhaseMath::mixed` by declaration (plan 23
  S5i, completing S5).** A dispatch is exempt from the mixed-data-type check
  (and filed under `PhaseMath::router` rather than `PhaseMath::linear`) only
  when all three hold: its precision-table row marks it the router (strictly the
  six `linear_f32*` builds in `crates/infr-vulkan/src/precision_table.rs`), its
  kernel allows only f32 activations with f32 weights (`Weight::F32`), and its
  `OpRole` is `OpRole::Router`. An f32 dense `Op::Linear` on the exact same
  `linear_f32*` kernel still marks an int8 phase mixed, a router on a non-router
  or widened-weight kernel is not exempt, and a router declared non-f32 (such as
  int8) conflicts in `PhaseMath::conflicts` (refused by
  `Emulation::from_report`) and fails `precision_table::check_tag`.

- **`infr_testkit::gguf::Fill::Quant` now supports every GGUF quantized weight
  format** (all 28 `WEIGHT_QUANTS` plus BitNet `DType::I2S`, matching
  `infr_gguf`'s `ggml_type_to_dtype` 1-for-1 instead of only seven dtypes), and
  `infr_testkit::synth_weight` synthesizes valid `I2S` tensors (packed ternary
  codes plus trailing per-tensor `f32` scale). Non-GGUF (`Exl3`), KV-cache-only
  (`Turbo2`..`4`), and scalar (`F32`/`F16`/`Bf16`/`I32`/`U32`) dtypes panic
  explicitly on `Fill::Quant`.

- **`repeat_penalty` is now seeded from the prompt and windowed to
  `repeat_last_n`, while `presence_penalty` and `frequency_penalty` keep OpenAI
  generated-token semantics.** Before decoding starts, the seam runner now seeds
  `repeat_penalty`'s sliding window with the trailing `repeat_last_n` tokens of
  the full prompt (including cached prefixes), matching llama.cpp's server,
  while `presence_penalty` and `frequency_penalty` continue to count generated
  tokens only without windowing.

- **`Op::Hadamard` is faster on Vulkan, with the same bits.** `hadamard.comp`
  now has two builds, picked from the block width: blocks up to 128 (EXL3's, and
  the small Prism ones) run one thread per butterfly pair over a chunk of whole
  blocks in a small shared array, and the wider ones, up to
  `HADAMARD_MAX_BLOCK`, keep the full-width build and take one block per
  workgroup. Every element still goes through the same adds and subtractions in
  the same order as the CPU backend. There is no tuning parameter: the build
  follows from the block alone. Native EXL3 prefill is about 1.10 times faster
  at pp512 on the Intel Xe1 and 1.07 times on the MX550, EXL3 decode is
  unchanged on the Xe1 and the MX550, and Bonsai 2 decode is unchanged on the
  MX550.

- **CPU attention reads an f16 or f32 KV cache in place.** `Op::Attention` used
  to widen the whole valid prefix of an f16 K and V cache to fresh f32 buffers
  on every call (and copy an f32 one); it now widens f16 rows inside the QK dot
  and the weighted value sum (the new `Dots::dot_n_f16` and `Dots::axpy_f16`,
  with the existing `Dots::dot_f16`) and borrows an f32 cache as it is. The
  output is bit-identical. Rounded K or V (the GPU emulation), the emulated
  score paths, other cache dtypes (Q8_0, Turbo, bf16, the low-bit quants) and
  DeepSeek's compressed rows keep the materialized f32 path.
- **The Vulkan shaders use the GLSL built-ins again, `math.glsl` is gone.** On
  the owner's decision of 2026-12-08, every call of `math_round_even`,
  `math_rsqrt` and `math_exp2` is the hardware operation: `roundEven` for the
  int8 codes, `inversesqrt` for `attn_flash_cm2`'s fallback scale, `ldexp` for
  the NVFP4 scale decode's powers of two (exact for an integer exponent), and
  every other `math_div` and `math_two_prod` outside the two exceptions below.
- **Two things stay exact, held to the CPU rather than to the driver.** The RoPE
  angle (`rope_angle.glsl`) carries a Dekker two-product for its reduction and
  takes `exact_div` (the shared include `exact_div.glsl`, a correctly rounded
  divide) for the angle's division by the frequency factor (`rope`,
  `qk_norm_rope`, `qk_norm_rope_interleaved`, `mla`), because the driver's `/`
  there moved Bonsai-1.7B Q1_0's logit KL on RADV past its bound (8.1247e-6
  against 7.1e-6; exact 3.5577e-6). The int8 and KV quantizers' scales and
  reciprocals (`quant_q8`, `quant_q8_row`, `store_q8`, `quant_kv` in every
  format, `quant_f8_row`, `quant_turbo`, `native_mmv_mrow`'s fused quantizer)
  take `exact_div` too, because the native `/` took gemma3's int8 decode past
  its bound on the AMD Windows driver (mean KL 2.788e-2 against 2.7e-2; exact
  1.07e-2) and because the GPU codes must equal the host emulation bit for bit
  on every driver. The quantizers' codes and scales therefore stay the CPU's bit
  for bit.
- **The GPU quantizer parity tests hold equality again.**
  `the_gpu_kv_stores_match_the_host_quantizers` (`quant_kv_parity.rs`),
  `the_gpu_quantizers_match_their_emulation` (`quant_emulation_parity.rs`) and
  `quant_q8_matches_the_hosts_ties_to_even_exactly` (was
  `quant_q8_rounds_ties_to_even_like_the_host`) require the stored scales and
  codes to equal the host's bit for bit, with rounding ties of both kinds (the
  even code toward zero and away from it) in the fixtures so they still tell
  `roundEven` from half-away, half-toward-zero, half-up and truncation. All of
  them, and
  `quant_q8_matches_the_host_on_blocks_a_last_bit_of_the_scale_decides`, also
  hold blocks with a scale that is not a power of two and elements within a few
  ULP of a tie (`infr_testkit::near_tie_block`), which is where a native
  divide's last bit changes a code. The quantizers' multiplies and adds that
  feed a compared value (`quant_kv`'s `x * id + 0.5`, `iq4_nl`'s scaled value
  and sums, `quant_q8`'s remainders, `native_mmv_mrow`'s block sum) are
  `precise`, so a compiler cannot fuse them into an fma and round once where the
  host rounds twice. Mesa RADV does fuse a single-use `x * id + 8.5`: without
  `precise` on one `q4_0` temporary the KV parity test fails.
- **`shader_builtin_lint.rs` keeps three rules**: no `tanh` outside
  `safe_tanh.glsl`, no `dotPacked4x8AccSatEXT`, and the quantizer shaders
  (`quant_q8`, `quant_q8_row`, `store_q8`, `quant_kv`, `quant_f8_row`,
  `quant_turbo`, `native_mmv_mrow`) include `exact_div.glsl` and divide only by
  integers or `16777216.0` with a bare `/`, every other division being
  `exact_div` (`quantizers_divide_floats_only_with_exact_div`). For
  `quant_f8_row` and `quant_turbo` that is a policy, not a bit-exact claim: no
  test holds their output to a host reference. The built-in allowlist it carried
  is gone with `math.glsl` (see Removed).
- **A `tokenizer.json` beside the GGUF that spells the GGUF's vocabulary
  differently is no longer used.** `load_tokenizer` compares a sample of the
  sidecar's token ids with `tokenizer.ggml.tokens`; on a mismatch it warns
  (naming the id, both spellings and the fallback) and uses the GGUF's embedded
  tokenizer. A sidecar is still used, with a warning, when it cannot be compared
  (the GGUF has no token list) or when the GGUF's embedded tokenizer cannot be
  built (for example a tokenizer model other than gpt2, llama or gemma4).
- **gpu-allocator 0.28.0, and the Vulkan backend's shared blocks start small.**
  gpu-allocator 0.27 ignored the block sizes it was asked for and kept a 256 MiB
  shared block per device-local memory type and a 64 MiB one per host-visible
  type, held for the whole session once opened. 0.28 honours them, and the
  backend now asks for 4 MiB first blocks that double with each block a memory
  type has open, up to the same 256 MiB and 64 MiB. Small buffers no longer hold
  a 2 GiB card's room: with `infr bench --pg 4096,64` on Qwen3-0.6B Q4_K_M the
  open pool blocks fall from 320 MiB to 8 MiB on the MX550 and from 384 MiB to
  12 MiB on the Xe1. A pooled buffer larger than the block its type would open
  next now gets a `VkDeviceMemory` of its own, as a buffer of 32 MiB or more
  always did; the VRAM guard's ledger follows both rules.
- **`tokenizers` is built without its trainer features** (`esaxx_fast`,
  `progressbar`). `esaxx-rs` is now pure Rust, so the build no longer compiles
  C++ for it and, on MSVC, no longer mixes the static CRT (`LNK4098`) into the
  binary. Tokenization is unchanged; infr never trains a tokenizer.
- **A forced tool call that did not finish answers `200` with
  `finish_reason: "length"` and no `tool_calls`, not a `500`.** With
  `tool_choice: "required"` or a named function, a call cut off by `max_tokens`,
  a full context, the request deadline after prefill or a hang-up used to fail
  the request, which OpenAI clients retry unchanged. It now ends as `length`,
  streamed or not, with no partial text in its place, so a client that forces a
  call must read `finish_reason`. A call the grammar let end early is still a
  `500`.

- **A sampling seed is mixed through SplitMix64 before it seeds the RNG**, for a
  request's `seed`, `--seed` / `sampling.seed` (`INFR_SEED`) and the clock
  fallback alike. A seed passed straight into xorshift64 left a small seed's
  first draw at 0, so any seed below 1024 (`"seed": 42` included) always opened
  with the most likely token, and a sweep over small seeds shared its first
  token. Every seeded sampled output changes once, seeded MTP output included;
  the same seed still reproduces the same output. Greedy output, DiffusionGemma
  and `infr bench`'s prompt ids are unchanged.
- **AMD integrated GPUs under RADV take the default 8-row flash floor
  (`attn_flash.min_rows`).** The row `radv-igpu-flash-min-rows`, which held them
  at 24, is gone: with the two-head `attn_nc_fa` tile in place, 8 is faster on
  both iGPUs measured, Qwen3-1.7B at an 8k depth running pp8 and pp16 +9.6% and
  +26.2% on the Ryzen 5 7600 and +2.3% and +18.0% on the Ryzen 9 9950X3D.
- **The RX 9060 XT under RADV takes the decode GQA ladder `2@0;4@4`
  (`attn_split.decode_gqa_heads`)**, from the new row
  `radv-rx9060xt-decode-gqa-ladder`, instead of the default `2`: two query heads
  per workgroup, four from a 128 MiB K/V layer (four of the card's 32 MiB
  caches). Qwen3-8B tg64 at d32768 runs 26.37 → 27.09 t/s (+2.7%); the other
  cells measured are within their spread, and Qwen3-1.7B runs the same kernels
  as with `2`. The output is bit-identical to `1` and `2`. Other RDNA4 cards
  keep `2`.

### Removed

- **`math.glsl` and what only existed for it** (see Changed): the
  `math_glsl_matches_cpu`, `math_glsl_matches_cpu_on_every_input` and
  `math_corrections_stay_below_their_bound` GPU tests, the probe kernel
  `math_test.comp`, and the built-in lint
  `no_shader_calls_a_loose_builtin_outside_math_glsl` with its allowlist.

### Fixed

- **Expanded load-time weight-shape validation across all remaining model
  families, the host-only embedding path, and the MTP head.**
  `crates/infr-llama/src/seam/wshape.rs` now validates shapes derived from
  `Config` for qwen35 DeltaNet (`attn_qkv`, `attn_gate`, `ssm_conv1d`,
  `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt.bias`, `ssm_norm`, `ssm_out`),
  dual-FFN MoE (`post_ffw_norm_1`, `pre_ffw_norm_2`, `post_ffw_norm_2`,
  `ffn_gate_inp`, `ffn_gate_inp.scale`, `ffn_gate_up_exps`, `ffn_down_exps`,
  `ffn_down_exps.scale`), Gemma 4 E2B/E4B per-layer embeddings
  (`per_layer_token_embd`, `per_layer_model_proj`, `per_layer_proj_norm`,
  `inp_gate`, `proj`, `post_norm`), Gemma 4 / DiffusionGemma per-layer output
  scales (`layer_output_scale`, `enc_layer_output_scale`, validated in
  `session_stable`), DiffusionGemma's self-conditioning MLP
  (`self_cond_pre_norm`, `self_cond_gate`, `self_cond_up`, `self_cond_down`),
  DeepSeek MLA absorbed K/V banks (`attn_k_b`, `attn_v_b`), DeepSeek V3.2's
  lightning indexer (`indexer.k_norm.{weight,bias}`, `indexer.proj`,
  `indexer.attn_k`, `indexer.attn_q_b`), DeepSeek V4's `ffn_gate_tid2eid` hash
  table, shipped KV-sharing `attn_k`/`attn_v` tensors, and the qwen35 /
  qwen35moe MTP head (`blk.{n_layer}.*`). `mtp::load_mtp_head` now routes all
  required, optional, and fallback tensors through `wshape::check_weight_shape`
  (gaining GGML trailing unit-dim tolerance), and the host-only
  `token_embd.weight` path (CPU backend with untied `output.weight`) validates
  `token_embd.weight` both during `generate_dense_backend` cold init and in
  `TokenEmbd::get` before dequantizing.

- **`device.llc_bytes` bandwidth sweep now completes as `full` and caches to
  disk on `<= 4 GiB` discrete Vulkan GPUs.** `Caps::fixed` in
  `crates/infr-vulkan/src/llc.rs` now caps the fixed sweep ceiling at `1/5` of
  the largest device-local heap (`FIXED_HEAP_SHARE = 5`) while `Caps::live`
  keeps `1/4` of live free VRAM (`LIVE_HEAP_SHARE = 4`), leaving 20% headroom
  for OS and driver VRAM reserves reported via `VK_EXT_memory_budget` (unchanged
  `SWEEP_MAX = 1 GiB` on `>= 5 GiB` GPUs). Previously `heap / 4` always exceeded
  `available / 4` on `<= 4 GiB` discrete GPUs such as the 2 GiB NVIDIA MX550,
  leaving `Sweep::full == false`, preventing the measured knee from being saved
  to disk, re-sweeping every process, and failing `llc::tests::llc_sweep`.

- **`infr-vulkan` and `infr-metal` host safety, Vulkan `pNext` feature-chain
  gating, tuning precedence, and multi-device lowering fixes.**
  `VulkanBackend::new_with` now gates every `pNext` feature and property struct
  (`PhysicalDeviceSubgroupSizeControlFeatures`/Properties,
  `PhysicalDeviceCooperativeMatrixFeaturesKHR`,
  `PhysicalDevice16BitStorageFeatures`, `PhysicalDevice8BitStorageFeatures`,
  `PhysicalDeviceShaderFloat16Int8Features`,
  `PhysicalDeviceVulkanMemoryModelFeatures`,
  `PhysicalDeviceBufferDeviceAddressFeatures`,
  `PhysicalDeviceTimelineSemaphoreFeatures`,
  `PhysicalDeviceHostQueryResetFeatures`,
  `PhysicalDeviceMaintenance3Properties`,
  `PhysicalDeviceFloatControlsProperties`, and
  `PhysicalDeviceSubgroupProperties`) on core API version promotion or extension
  presence via `caps::ChainSupport`, probes `storageBuffer16BitAccess` /
  `storageBuffer8BitAccess` instead of assuming them from extension names,
  validates `gpu_wait::checked_timeout_ms` before creating device/cache
  resources, and tracks `pipeline_cache` and `.seeded.*` tripwire disarmament in
  `DeviceCleanup` on init errors. `llc::set_by` now handles `device.llc_bytes`
  resolving to `"max"` (`u64::MAX`) without panicking. User tuning files now
  apply `FileClassRow < FileDeviceRow` precedence matching the built-in table
  and `table::conflicts`. `staging_ring_with`, `one_shot`, and
  `Recorder::new_inner` clean up partially created Vulkan handles on error
  paths; `upload`, `download`, `Recorder::copy`, and `tp_record_copies` skip
  0-byte copies (`VUID-VkBufferCopy-size-01988`);
  `GpuPager::validate_pager_dims` rejects `slot_bytes == 0` and overflowing
  `n_slots * slot_bytes`; `gpu_wait::fault_report` passes `NULL` instead of a
  dangling `Vec::as_mut_ptr` when counts are 0 and clamps driver-returned counts
  before slicing; `PipelineBackend::new` rejects an empty `layer_device` slice;
  `Recorder::finish_nowait`, `recorder/work_cut.rs`, and `tp_sem.rs` call
  `submit_failed()` to poison the backend on `ERROR_DEVICE_LOST` before freeing
  submit handles; and `tp.rs`/`ep.rs` graph lowering keeps a trailing
  row-parallel all-reduce (leaving caller-bound `Output` boundaries unshadowed),
  rejects `Shard::Sharded` in `Op::Add`, and validates uniform boundary dtypes
  deterministically. In `infr-metal`, `resolve_counters` guards
  `n == 0 || bytes.is_null()` before `ptr::copy_nonoverlapping`,
  `ArchiveCache::pipeline` never reports `hit = true` on load failure and
  short-circuits broken archives instead of retrying them, and `zeros_buf`
  zero-initializes its allocated buffer. All `Drop`-path mutex locks across
  `infr-vulkan` and `infr-metal` now recover from poisoned mutexes instead of
  double-panicking during unwind.
- **`infr-llama` grammar logprobs, EOG handling, GGUF/config validation, and
  tolerance harness fixes.** Grammar-constrained decode in `seam::runner` now
  pushes `logprobs` via `RequestCtx::push_logprob` before emitting each token
  (computed from the masked logits for sampled tokens, and certainty `0.0` for
  deterministically fast-forwarded forced tokens).
  `OaiRenderer::tool_constraint` and `OaiRenderer::response_constraint` now pass
  the model's full end-of-generation ID set (from `util::eog_ids`, including
  chat stop tokens such as `<|im_end|>` and `eot_token_id`) to `llguidance`
  instead of only `&[self.eos]`, and `grammar::build_tok_env` now validates and
  deduplicates `eos_ids` against the tokenizer vocabulary size instead of
  panicking on out-of-range IDs. `Config::from_gguf` now rejects invalid
  `rope.dimension_count` and `rope.dimension_count_swa` (`0`, odd, or
  `> head_dim`), and invalid MoE counts (`expert_count == 0`,
  `expert_used_count == 0` or `> expert_count`, non-dividing
  `expert_group_count`, or invalid `expert_group_used_count`), backed by
  defensive guards in `yarn_freq_divisors`, `Dsv4Rope`, `permute_neox_rows`,
  `Routing::positions`, `assemble_routing`, and `infr-cpu`'s MoE router
  (`selection_scores`, `Op::MoeFfn`, `Op::MoeRoute`). `build_per_layer_embd` now
  requires an exact 2-D `per_layer_token_embd.weight` shape before computing row
  stride. In the tolerance harness, `RouteScore::add` now refuses out-of-range
  expert IDs with an error instead of indexing out of bounds, and
  `tolerance::greedy::greedy`'s boundary-resume `ignore_eos` retry now applies
  `chain_verdict` / `chain_off_failures` so `!test.chains` and
  `chain_allowed < 2` are respected rather than failing unconditionally when
  `full.chained == 0`.
- **`infr-llama` session lifecycle, `StepGate` teardown, cold-init re-clamp,
  DiffusionGemma, and profiling guard fixes.** `SeamKv::seed_from` (and sibling
  `SeamKv::mtp_restore_delta`) now clear `cached`/`written_end` and invalidate
  recurrent snapshots before copying layers, preventing stale prefix metadata
  over partially overwritten layers on mid-layer copy failure (and
  `SeamKv::reset` now clears `written_end` alongside `cached`). `SlotPool::pick`
  now borrows the source and destination slots via `split_at_mut` instead of
  `.take()` across `seed_from(...)?`, preserving the source slot on copy errors.
  The record-once decode plan `ro` in `seam::runner` is now wrapped in a
  `GatedPlan` RAII guard declared outside per-step `StepGate` passes so teardown
  always acquires the `StepGate` baton on normal exit, `?`, and panic unwind
  without double-locking. Cold-init `reclamp_ctx_to_live_room` shrinking
  `want_ctx` now trims `max_new` via `reply_budget` instead of raising a
  spurious `ContextOverflow` when the prompt fits, and `DenseSession` refreshes
  `max_ctx` unconditionally (even on error) and computes `ctx_full` against the
  post-clamp budget. `DiffusionGemmaChat::ensure_sess` now updates `max_ctx`
  only after session creation succeeds; `plan_turn` rejects
  `n_ctx_train < canvas + SESSION_MARGIN` with `ContextOverflow` instead of
  underflowing or planning zero blocks; `diffusion_generate` returns immediately
  when `n_predict == 0`, polls `shutdown_requested()` and per-request
  cancellation at block and denoise-step boundaries, and sets `natural_stop` and
  `ctx_full` accurately (and `DiffusionGemmaChat` forwards
  `sampling::abort_requested`). `util::with_profiling_suppressed` now uses an
  RAII `Drop` guard so panics restore the prior suppression state on unwind.
- **CPU backend (`infr-cpu`) soundness, deadlock, and correctness fixes.**
  `SpinPool` worker and caller wait loops now use saturating arithmetic
  (`saturating_add(1)` on spin counters and `saturating_mul(4)` on the adaptive
  worker budget), preventing `u32` overflow panics/deadlocks when
  `kernels.cpu.spin >= 1 << 30`. All 19 x86 SIMD `vec_dot` kernels (`q8_0`,
  `q8_0_32_batch`, `q4_0_32`, `q2_0`, `q4_1_32`, `q5_1_32`, `iq4nl_32`,
  `mxfp4_32`, `nvfp4`) and decoded-row batch helpers now enforce hoisted runtime
  `assert!` slice-length checks before `unsafe` wide loads, preventing
  release-mode out-of-bounds reads on short slices. `Op::Attention` now rejects
  owned buffers aliased between `k_cache`/`v_cache` and `comp.cache`/`sinks`
  with an error instead of self-deadlocking on a non-reentrant mutex.
  `Op::RmsNormAdd` now honors `rows` (validating operand lengths and updating
  only `0..rows`, leaving trailing rows untouched). `Op::EmbedGather`,
  `Op::GatherI32`, `Op::GatherRows`, and hash-routed `Op::MoeFfn` now validate
  widened indices against negatives, non-finite values (`NaN`/`±inf`),
  fractional values, overflow (`tok + 1`), and bounds instead of silently
  clamping to `0`. `quant::quantize_q8`, `quant::quantize_q8_32`, and
  `linear_tap::ActSim::round_trip` now guard against subnormal underflow where
  `1.0 / d` overflows to `+inf`, producing finite `0.0` scales and zero codes.
  Uncapped `simd::avx512::<false>()` and `simd::vnni::<false>()` now require the
  full cumulative x86 feature sets matching `SimdTier::supported()` (`avx2`,
  `avx512f`, `avx512dq`, `avx512vl`, `avx512bw`, plus `avx512vnni`).
- **CLI, server, and chat validation and wiring fixes.**
  `parse_llama_diffusion_cli_output` in `infr-cli` now walks UTF-8
  `char_indices()` instead of indexing `rfind(...) + 1`, avoiding panics when
  multi-byte UTF-8 precedes the step count or `" steps over "`. `infr serve` and
  `infr multi` now derive `model_id` via `model_id_of`, preserving `org/repo`
  for Hub references and cached HF snapshot directories and using the full
  directory `file_name()` (canonicalizing `.`/`..`) for local HF directories so
  names like `Qwen3-0.6B` keep `.6B` instead of stripping it via `file_stem()`.
  `infr multi` now resolves each hosted model's `generation_config.json` / GGUF
  sampling defaults independently instead of sharing model 0's defaults across
  all models; `infr tune show`, `list`, and `check` now refuse `cpu`, `metal`,
  and invalid `device.dev` (`INFR_DEV` / `[device] dev`) via
  `ensure_vulkan_backend`; and `infr compare` now gates its MTP arm on
  `infr_llama::mtp::mtp_enabled()` matching `--sweep`. In `infr-server` and
  `infr-chat`, `validate_tools`, `tool_choice_str`, and `parse_hermes_body` now
  reject empty `""` tool names; `top_k` now validates `0..=i32::MAX` via checked
  `i32`/`usize` conversion (returning HTTP 400 on overflow instead of narrowing
  with `as usize`); and `Authorization` bearer scheme matching is now
  case-insensitive per RFC 9110 (`BEARER`, `BeArEr`, etc.).
- **`infr-gguf` and `infr-hub` HF directory, metadata, and dequant hardening.**
  `infr-gguf`'s HF side-file reads (`hf::read_json` and `chat_template.jinja` in
  `hf::tokenizer`) now share a bounded optional reader using `File::open`,
  `symlink_metadata` dangling-symlink detection, and `Read::take(cap + 1)`
  (capping `chat_template.jinja` at `hf_layout::MAX_CHAT_TEMPLATE_BYTES`, 16
  MiB) instead of `metadata`/`is_file` followed by unbounded `fs::read`.
  `hf::exl3::declared` now treats `"quantization_config": null` as unquantized;
  `hf::lfm3` validates that `rope_parameters` is an object and inspects legacy
  `"type"` and non-string `"rope_type"` values instead of defaulting;
  `hf::config::f32_key` rejects JSON numbers that overflow `f32` to non-finite
  values; `Reader::read_gguf_str` converts `u64` string lengths with
  `usize::try_from`; and `dequant_block` / `dequant_codebook` validate
  `DType::I2S` slice length and 32-byte group alignment instead of panicking out
  of bounds. `hf_layout::SIDE_FILES` now includes `quantization_config.json` so
  `infr-hub`'s `hf_dir::populate` fetches and links EXL3 storage manifests;
  `hf_dir::index_file_names` delegates to `hf_layout::read_index_files` for
  buffered streaming and duplicate `"weight_map"` rejection; and
  `ModelRef::parse` recognizes existing relative HF model directories containing
  `config.json` as `ModelRef::Path` without letting plain directories shadow Hub
  refs.
- **`infr-core` config, arithmetic, durability, and parser edge cases.**
  `INFR_DRAM_BYPASS` now uses the `flag` (`budget::flag_from`) grammar matching
  the manifest and `docs/internals/disk-streaming.md`, so `""` and `"0"` turn
  `paging.dram_bypass` off instead of on. `blockio::plan_pieces` and
  `FileBlockIo::read_block` now validate extent `offset + len` and total byte
  lengths with checked arithmetic (returning `Error::Loader` on overflow, while
  `BlockDesc::nbytes` saturates). `kernel_cache::write_sealed` now delegates to
  `infr_plat::persist::commit_file` (restoring crash-durable replacement on
  Windows and `.` parent-directory sync on bare relative paths) and cleans up
  its temp file on error. `graph::check_gather_rows` now uses checked arithmetic
  for destination row and element counts, `infr_core::parse_size` rejects
  non-finite and `>= 2^64` values instead of saturating to `u64::MAX`, and
  `pager::trace::parse` rejects pool headers with `n_slots == 0` or
  `n_slots >= u32::MAX` so `trace::replay` cannot panic on a parsed trace.
- **Release CI gate now requires `audit` and validates package-manager SHA256
  downloads.** `publish-github-release.needs` in `.github/workflows/ci.yml` now
  includes `audit` (`cargo audit`), and the `aur-bin`, `brew-tap`, and
  `scoop-bucket` publish jobs now fetch `.sha256` files with
  `curl -fsSL --retry 3` under `set -euo pipefail` and reject any checksum that
  does not match 64 lowercase hex digits before rendering `PKGBUILD`, `infr.rb`,
  or `infr.json`.
- **`HostPager` arena sizing, short-buffer `fill`, and `Pin::drop` unwind
  safety.** `HostPager::new` and `Arena::new` now validate `n_slots <= u32::MAX`
  and check `n_slots * slot_bytes` against `usize` and allocation layout limits
  instead of wrapping into an undersized allocation, and `plan_slots` uses
  overflow-safe `u128` arithmetic. `HostPager::fill` now validates
  `dst.len() >= desc.nbytes()` before mutating state and wakes parked waiters
  immediately after marking a slot `Ready` and releasing the lock (before
  copying into `dst`), and `Pin::drop` recovers from a poisoned mutex instead of
  double-panicking.
- **`infr-plat` link fallback, `EINTR`/overflow handling, and non-positive
  `pid_alive`.** `link_blob`'s copy fallback now creates `link` exclusively with
  `create_new(true)` (returning `AlreadyExists` directly and only unlinking
  `link` on a write failure if this call created it), never overwriting or
  deleting a pre-existing file. `read_exact_at` and Windows `write_all_at` now
  retry `ErrorKind::Interrupted` and reject `u64` offset overflows with
  `InvalidInput`, Unix `FileLock::acquire` (`Blocking::Wait`) and `unlock` retry
  `EINTR`, and `pid_alive` returns `true` for `pid <= 0` without probing Unix
  process groups.
- **`infr-prof-rt` exit-handler safety, JSON flush, and `OpProf::ranked` NaN
  ordering.** `infr_prof_rt`'s `extern "C"` `atexit` hook now catches unwinds,
  recovers from poisoned locks, writes its JSON status line via best-effort
  `writeln!` instead of panicking `eprintln!`, and explicitly flushes its
  `BufWriter` in `write_json` so flush errors propagate. `OpProf::ranked` now
  sorts with `f64::total_cmp` and breaks ties by label instead of panicking on
  `NaN`.
- **Pager upload rings larger than a discrete GPU's BAR are no longer deducted
  from the counted VRAM arena budget.** On non-ReBAR cards whose
  `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` BAR heap is smaller than the
  pager's `CpuToGpu` upload ring (for example, an NVIDIA MX550 with a 246 MiB
  BAR and a 256 MiB ring), `gpu-allocator` falls back to uncounted host RAM,
  leaving the full ring size unspent in VRAM. `VulkanBackend::staging_vram_cap`
  and `VulkanBackend::staging_vram_bytes` now price staging allocations against
  VRAM only when they fit the BAR (or on unified-memory devices), restoring the
  full streaming arena capacity and whole-cache `kv.overflow` spill on non-ReBAR
  GPUs. Alongside this, `SeamModel::clamp_default_ctx` now pins its
  streamed-dense decision in `PlacementPins` so placement does not override a
  streamed fit back to resident, and dense streaming's pool-slot split now
  reserves each pool's floor before sharing excess budget (matching MoE paging)
  so heterogeneous pools never overshoot a tight budget.
- **`infr-llama`'s build script no longer triggers unconditional rebuilds.**
  `hash_workspace_sources` used to emit `cargo:rerun-if-changed=` for
  `<crate>/build.rs` of every reference crate even when that crate had no
  `build.rs`, which Cargo treats as always dirty. It now watches each crate
  directory and emits `cargo:rerun-if-changed=` only for existing `build.rs`
  files, so unchanged `cargo` runs stay fresh while adding or removing a
  `build.rs` still invalidates the fingerprint.
- **`no_bare_print` no longer truncates files at the first `#[cfg(test)]`
  attribute, and ten newly uncovered production `eprintln!` sites now route
  through `tracing`.** `crates/infr-core/tests/no_bare_print.rs` now skips
  individual `#[cfg(test)]` / `#[cfg(all(..., test, ...))]` items and
  out-of-line test module files instead of ignoring everything below an early
  `#[cfg(test)] mod …;` declaration; the diagnostics uncovered in
  `infr_core::config::Config::load` (`announce_file_diagnostics`),
  `infr_metal::exec` (`prof.metal_debug`), and `infr_vulkan::Recorder`
  (`debug.wide_dispatch`, `debug.bda_chunk`, `prof.stages`, and `prof_ops`
  warnings) now emit via `tracing::info!` / `tracing::warn!`.
- **MTP (`cpu`, `vulkan`, `metal`) and Metal speculative decoding now honour
  `RequestCtx` cancellation.** `generate_mtp_spec_*` and
  `SeamModel::generate_metal_spec` poll `abort_requested(req)` before
  prime/prefill (and across Metal speculative decoding's initial chunked
  prefill), between speculative phases and rounds, and after each emitted token,
  stopping promptly on a client disconnect, request deadline, stop-sequence hit
  or shutdown instead of running to `max_new`, and skipping the held UTF-8 tail
  flush when aborted.
- **A model refused on a small Vulkan card for want of room now fits**: the
  session's post-load context fit counted the weight upload's staging ring as
  held, though the ring is freed once the weights are uploaded. The weight-load
  scope now closes, frees the ring, and waits (up to 100 ms in 2 ms polls; 0 ms
  on drivers that reclaim synchronously) for asynchronous kernel BO reclaim
  (such as `i915` on Intel UMA, ~2 ms) before the fit reads the device's room;
  fits and budgets priced before the load no longer hold the ring back beside
  the post-load reserve, which it never coexists with. On an NVIDIA MX550 (2
  GiB, post-`gpu-allocator 0.28.0`), Qwen3-1.7B Q4_K_M was refused at every
  context and now runs at 2,048 tokens in F16 KV (zero post-load re-clamp);
  Qwen3-0.6B's default context goes from 5,120 to 8,192 tokens (zero post-load
  re-clamp) and its `-p 4096` prefill stays at `ubatch 1024` (1,280.8 t/s vs
  555–616 t/s at `ubatch 128`); gemma-3-1b reaches its trained 32,768. The
  `prof.vram` `post-load vram in use` line and `after the session init`
  checkpoint still come at the end of the session's init.
- **Mistyped tokenizer/EOG metadata and overflowing narrow metadata integers are
  now refused by name.** Wrong-typed `tokenizer.ggml.*` keys (`model`, `tokens`,
  `merges`, `scores`, `token_type`, `pre`, `add_space_prefix`,
  `unknown_token_id`, `metaspace.prepend_scheme`), `general.name` and
  `general.architecture` in tokenizer special-strip detection, `OaiRenderer`'s
  `tokenizer.ggml.add_bos_token` (validated in `open_with_tokenizer`, keeping
  `with_bos` infallible), `bos_token_id` in `SeamModel` / `qwen35` chat
  rendering, and EOG stop metadata (`token_type`, `eot_token_id`,
  `eom_token_id`) now return an error naming the key and offending type instead
  of silently falling back to defaults or dropping elements. Narrowed metadata
  reads (`bos_token_id`, `eos_token_id`, `mask_token_id`, `unknown_token_id`,
  `eot_token_id`, `eom_token_id`, `expert_group_count`,
  `expert_group_used_count`, and `expert_gating_func`) now use checked
  `u32`/`u8` conversions and reject values above `u32::MAX` / `u8::MAX` instead
  of wrapping silently, and `infr-chat`'s template renderer guards
  `tokenizer.ggml.bos_token_id` with `u32::try_from` so out-of-range values
  never wrap to token `0`.

- **Chat output and tool-call parsing (`infr-chat`, `infr-llama::chat`,
  `infr-llama::grammar`, `infr-cli`).**
  - `parse_hermes_tool_calls` now accepts `"parameters"` when `"arguments"` is
    absent (with `"arguments"` taking precedence if both are present), matching
    the bare-JSON dialect; both Hermes and bare-JSON stringified non-object
    arguments now wrap in `{"value": ...}`, matching the pipe-marker dialect.
  - `infr_llama::chat::Chat`'s history stripper now feeds replies through
    `infr_chat::ChatStream` instead of `infr_chat::split_reasoning`, sharing one
    splitter with `infr run` and `infr serve` so a reply quoting `<|channel>`
    mid-answer is kept in history while a leading `<|channel>thought` reply
    still strips its reasoning.
  - `ChatStream::tool_open_at` now ignores tool-call openers quoted inside a
    leading JSON object (closed or unclosed), matching `ThinkGate` so a JSON
    answer mentioning `<tool_call>` and `<think>` streams as content without a
    spurious reasoning split while bare-JSON calls and tool calls after a closed
    object still fire.
  - `parse_tool_calls` / `parse_any_tool_calls` no longer strip channel markers
    from prose beside a parsed call (matching prose streamed before the opener
    and prose with no call); removed the unreachable fallbacks in `settle_held`
    and `ConstrainedReply::finish`, and updated stale crate/module docs in
    `infr-chat` and `infr-llama::grammar`.
- **`infr-server` request validation, queue-inclusive deadlines, and `/metrics`
  help text.**
  - `GenParams::from_request` (shared by `/v1/chat/completions` and
    `/v1/completions`) now refuses subnormal positive `repeat_penalty` values
    whose reciprocal `1.0 / p` overflows to infinity
    (`400 invalid_request_error` naming `repeat_penalty`, matching llama.cpp).
  - `serve.request_timeout_secs` is now armed when a request is admitted rather
    than after a slot is acquired, bounding preparation wait, slot queue wait,
    and generation under one wall-clock deadline; a request whose deadline
    expires while queued returns `504 Gateway Timeout` and folds a failure.
  - `/v1/chat/completions` now returns `400 invalid_request_error` naming
    `messages` for an empty `"messages": []` array and for replayed `tool_calls`
    that are not an array or omit a string `function.name` (instead of passing
    an empty list to the chat template or silently dropping a malformed call
    beside its `tool` reply).
  - Removed the redundant `auth_gate` check inside `completions_handler`
    (already layered with `require_auth`), corrected `/metrics` `# HELP` text
    for `infr_requests_total` (covers both `/v1/chat/completions` and
    `/v1/completions`) and `infr_prompt_tokens_total` (`cached_tokens` is
    subtracted on every backend), and updated the SSE channel comment in
    `run_streamed`.
- **`infr bench` now reports the actual K and V cache formats built by the
  session.** `placement_note` prints `kv <fmt>` when K and V match (`kv f16`,
  `kv q8_0`, `kv turbo3`, …) and `kv <k>/<v>` when they differ (`kv q8_0/f16`),
  and `--json` emits `"kv_k"` and `"kv_v"`, reflecting explicit
  `--set kv.type_k=...` / `kv.type_v=...` settings as well as placement-ladder
  auto-Q8 pins and live-room re-clamps (previously explicit Q8 KV printed
  `kv f16`). Added a headless subprocess test verifying `infr bench --json`
  writes pure parseable JSON to `stdout`.
- **Reference-cache (`infr_llama::tolerance::oracle`) read logging, cleanup
  race, and fingerprint walk coverage.** `RefCache::read` now logs
  non-`NotFound` I/O errors, malformed entries, and key mismatches instead of
  turning them into silent misses; `remove_generation_if_bare` restores
  `gen.mark` if `remove_dir` fails after a concurrent writer lands an entry so
  the generation is not orphaned on disk; and `build.rs`'s source-tree walk is
  shared with unit tests that verify editing or adding nested files changes the
  fingerprint.
- **The safetensors directory loader now streams `model.safetensors.index.json`
  under `hf_layout::MAX_INDEX_BYTES` (64 MiB) without building a
  `serde_json::Value` tree.** `infr_gguf::hf::weight_files` used to read the
  index through `read_json` (up to the 256 MiB side-file cap) into a `Value`,
  multiplying memory on a hostile index and silently keeping the last entry on
  duplicate keys. It now streams via `hf_layout::read_index_files` (skipping
  unknown top-level keys without allocating a value tree), refuses duplicate
  `weight_map` or tensor keys (pointing to the same or a different shard) and
  trailing bytes, and falls back to `model.safetensors` only when the index is
  genuinely absent (propagating permission errors, directories, and dangling
  symlinks).

- **`infr-hub` download safety and error-path fixes.**
  - A fresh ranged-eligible download with neither an LFS sha256 nor a strong
    `If-Range` validator (`ETag` or `Last-Modified`; weak `W/...` ETags are
    skipped) now falls back to a single stream instead of sending unguarded
    range GETs that could splice chunks across a same-size re-upload.
  - Digestless `ranged::probe` HEAD requests now use the same-host client (with
    metadata timeout), refusing off-host redirects at the probe instead of
    planning from an off-host server whose chunk GETs will fail; and
    `fetch_companions` now retries transient HEAD failures before falling back,
    so a transient 5xx on an LFS companion does not drop its sha256 and get
    refused on the CDN's off-host 302.
  - `hf_dir::weight_files` now falls back to `model.safetensors` only when
    `model.safetensors.index.json` is genuinely absent, propagating permission
    errors, directories, and dangling symlinks with their real cause.
  - `pull::pick` (and cached snapshot resolution) no longer lets `mmproj-*`
    projector GGUFs block pulling a safetensors model directory, and reports an
    accurate error when a repo contains only `mmproj` GGUFs and no safetensors
    directory.
  - `download::present_blob` now hash-verifies an existing on-disk blob when
    `X-Linked-Size` is missing or malformed instead of reusing a truncated blob
    by name alone.

- **Mistyped model metadata keys are refused by name instead of falling back to
  defaults.** A GGUF metadata key carrying the wrong type (or a negative integer
  where a non-negative integer is required) used to fall through to `None` and
  silently take its default — disabling SwiGLU clamping, dropping shared
  experts, treating a non-boolean `expert_weights_norm` or `attention.causal` as
  default, or skipping unapplied-rope checks. `infr-llama`'s metadata readers
  now return an error naming the key and the type found (without dumping large
  arrays) across all model config, YaRN, and renderer token-id reads, while
  missing optional keys continue to use their defaults.

- **GGUF parser hardening against crafted headers and metadata.** Up-front
  `with_capacity` reservations for the KV map, tensor directory, and metadata
  arrays are now capped at `1024` entries instead of scaling with the remaining
  file length, preventing a crafted count on a large file from reserving tens of
  GiB before reading anything; `tensor_count`, `kv_count`, and tensor dimensions
  above `i64::MAX` (negative in ggml's signed format, including dimensions
  paired with a zero dimension) are refused up front. Metadata arrays now
  validate the element type tag, enforce a per-shard budget of 16 Mi elements
  across all arrays in the file, and check
  `count * min_encoded_size <= remaining` before reading or reserving. Duplicate
  metadata keys and any `general.alignment` whose GGUF type tag is not `UINT32`
  are refused at parse time (matching `llama.cpp`), and unsupported `ggml_type`
  errors now name the tensor carrying the type.

- **`infr tune check`'s precision report no longer lists a false inconsistent
  dispatch on devices with `gemm.mmq_lo` on** (the Intel Xe1 rows). For every
  format with a dense `mmq` build and no two-code (`_lo`) one (Q4_0, Q2_K, Q3_K,
  Q2_0 where the wide tile is not taken, the IQ formats, MXFP4 and NVFP4), the
  two-pass `mmq` prefill arm declared the plain int8 quantizer while reading the
  two-code quantizer's codes, so the report (text and `--json`) showed an
  inconsistent-dispatch line for those Linears. It now declares the two-code
  quantizer. Output values were unaffected: only the declaration was wrong.
- **Metal `WriteKv` bounds check and threadgroup-size guards.** Metal's
  `WriteKv` arm now returns `Unsupported` when `pos + rows` exceeds the KV cache
  capacity (`rows <= capacity` at record time for replay tapes whose position is
  read on the GPU) instead of writing past the cache end, and `hadamard_f32` and
  the DeltaNet norm-prep kernels now check the pipeline's max threadgroup width
  (refusing a narrower pipeline for Hadamard and taking the host fallback for
  DeltaNet) instead of assuming 256 or 128 threads.

- **`infr bench --ngl 0` fills `-d` for prefill and `--pg`.** Before, only the
  decode figure took the depth: `-p 512 -d 4096` and `--pg p,g -d D` timed the
  prompt from an empty KV cache while the result line still said `@ dD`, so
  every CPU `pp@d` and `pg@d` figure was a depth-0 one. Each rep now resets the
  KV, warms it to the depth untimed and times only the prefill or turn on top of
  it, as the GPU benches do. Two smaller shifts come with it. The CPU pp figure
  at depth 0 now times all `n_prompt` rows: it used to time `n_prompt - 1` rows
  (the prompt's last token is only fed by the decode that follows) and divide by
  `n_prompt`, so it moves by about `n_prompt / (n_prompt - 1)` on the time per
  row, and `pp2` used to time one row. The decode figure at a depth above 0
  follows the GPU benches' `depth + 1` frontier: the first decode step attends
  `depth + 1` rows instead of `depth` and the fed ids shift by one, which is
  negligible at depth and identical at depth 0.
- **The `INFR_PROF_*` reports survive a non-finite device time.** A bad
  timestamp delta fed to `infr_prof_rt::gpu_add` as NaN made every row's `gpu%`
  in the per-op device report read as a huge number and put a bare `NaN` in the
  `INFR_PROF_OUT` JSON, which is not JSON. The sample is now dropped; the text
  report says how many were (`dropped N device samples ...`) and the JSON
  carries the count as `nonfinite_gpu_samples`. The JSON also escapes control
  characters in names now, and the host table's header says its wall time runs
  from profiler init.
- **`#[inline(never)]` functions are profiled** by `#[infr_prof::instrument]`
  (the `profile` feature). The skip for `#[inline]` fns matched
  `#[inline(never)]` too, so those never appeared in the host table; only
  `#[inline]` and `#[inline(always)]` are skipped.
- **`GET /health` answers 503 once a Vulkan backend is poisoned.** A fence
  timeout, a lost device or a missing closing timestamp leaves the backend
  unusable until the process restarts, and every request on it already failed
  with a 500; `/health` still answered 200, so a supervisor saw a healthy
  server. Any hosted model on a poisoned backend turns the probe 503, with the
  same empty body and no authentication. `infr_server::ChatGenerator` gains a
  defaulted `poisoned()` (false), and `infr_vulkan::any_backend_poisoned()` is
  the process-wide flag the CLI's generators read.

- **The tolerance gate's reference cache keyed a Hugging Face directory by its
  weights alone.** Two directories with the same shards and another
  `config.json`, tokenizer or EXL3 `quantization_config.json` shared one cached
  CPU reference, so a changed rope or norm setting was scored against the old
  run's logits. The key now also covers every such file the loader reads (name,
  length and SHA-256, or `absent`); a GGUF's key is unchanged. The tolerance
  harness also scores a model directory (`forced::DIR_MODELS`), and the CPU
  reference mode takes an EXL3 weight as the unrounded f32 `W` rather than the
  F16 one production uses.
- **Vulkan misread F16/BF16 norm weights from safetensors directories.** A
  directory (plain HF F16/BF16, and EXL3) stores norm weights narrower than the
  F32 a GGUF holds, and the Vulkan `rmsnorm` kernels read the weight as plain
  floats, so a norm of `dim` halves was read as `dim` floats: wrong values and
  reads past the buffer's end (an EXL3 Qwen3-0.6B printed token 0 with NaN
  logits). `wload` now widens every norm weight (`attn_norm`, `ffn_norm`,
  `attn_q_norm`, `attn_k_norm`, the post/sub/pre norms, `output_norm`,
  DeepSeek's q/kv/compressor/indexer norms, `ssm_norm`, and gemma4's per-layer
  norms) to F32 at load, exactly, on every backend; the MTP head's norms
  (`nextn.enorm`, `nextn.hnorm`, `nextn.shared_head_norm`) are widened too. The
  new `infr_core::graph::check_norm_weights_f32` backs it: the Vulkan and Metal
  backends refuse to compile a graph whose norm op reads a non-F32 weight (an
  error naming the op, the weight and its dtype) instead of running it. Metal's
  norm kernels read f32 weights too, so it had the same defect. The CPU backend
  reads any dtype and is unchanged.

- **A gemma4 GGUF whose `per_layer_token_embd.weight` is not
  `n_embd_per_layer * n_layer` wide, or has no rows, is refused at load**,
  naming the tensor and both widths. The width was never checked, so a wrong one
  gave every gather the wrong row stride, and a zero-row table (with a zero
  vocabulary) divided by zero.

- **The GGUF loader refuses a block-quantised tensor whose row width is not a
  whole number of blocks** (`ne[0] % block_elems`, as llama.cpp does), naming
  the tensor, dtype and shape. It checked only the total element count, so 2
  rows of 192 `PQ2_0` elements loaded and decoded wrong. `I2_S` keeps its group
  check.

- **A quant selector no longer picks an `mmproj` projector as the weights.**
  `org/repo:F16` or `:Q8_0` returned an `mmproj-…-f16.gguf` when it listed
  first; quant selectors (and the bare-repo download fallback) now skip every
  `mmproj` file, while an explicit `org/repo:mmproj-….gguf` filename still
  selects it. A quant-style selector naming the projector (`org/repo:mmproj`)
  now finds nothing: to get a projector, name its file. `mmproj` is also
  recognised as a token anywhere in the name (`name.mmproj-Q8_0.gguf`,
  `model-mmproj-f16.gguf`), not only as a prefix. The pick no longer depends on
  the order the cache directory or the Hub API lists files in: `infr_hub`'s
  `pick_gguf` sorts the names first. A bare `infr run org/repo` that falls back
  on download when the remote repo ships no `Q4_K_M` now logs which file it
  chose and why.
- **A `min_p` above 1 no longer panics the sampler.** With `top_k` 0 and `top_p`
  1, `infr_llama::sampling::RequestSampling { min_p: 1.5, .. }` (or infinity)
  left no candidates and the draw indexed an empty list; the top token is now
  kept, as on the other paths. The server already refused such a value.
- **Metal's `sample_f32` breaks exact logit ties by the lower token index**, as
  the host sampler and the Vulkan `sample_topk` do, rather than leaving the
  order open.

- **Logprob bytes of a byte-level vocabulary's literal `<0xXX>` piece.** A
  GPT-2-style vocabulary holding a token spelled `<0x41>` reported one byte
  (`0x41`) for it; it now reports the six bytes of its text. Only
  SentencePiece-style vocabularies read `<0xXX>` as a byte-fallback token.

- **A stuck grammar is no longer reported as a normal stop.** A constrained
  reply whose grammar allowed no token while not accepting ended as
  `finish_reason: "stop"` with incomplete JSON under `response_format`, and as
  the generic "did not produce a parseable call" `500` on a forced tool call. It
  now has its own outcome (`GenStats::grammar_stuck`) and answers `500` in both
  cases, `json_object` included: a grammar that compiled is not the client's
  fault, and a schema that accepts nothing is already refused when it compiles
  (`400 invalid_request_error`). A reply cut by its budget stays
  `finish_reason: "length"`. These status codes are provisional pending the
  owner's confirmation.
- **A short Vulkan context no longer pads its KV cache to 256 rows, which sent a
  prefill's last chunk to f16 attention (since 0.5.0).** Rounding every Vulkan
  cache to the largest attention tile (the 8-23-row flash change) admitted the
  f16 three-pass coopmat attention (`attn_qk`, `attn_softmax`, `attn_pv`) for
  any chunk of 64 or more rows ending within 256 rows of the context's end,
  where an unpadded cache had sent it to the split-K partial (f32 scores and
  probabilities). On the synthetic f32 model's 180-token prompt that moved the
  prefill's worst KL from within `6.7e-4` to `1.854e-3`, the logit deviation
  from within `3.9e-3` to `9.11e-3`, and the decode that follows
  (`gpu_seam_tolerance_synthetic_f32`, `gpu` and `gpu-float-static`, RX 7900 XTX
  and RX 9060 XT). The padding now applies only to a context of
  `attn_flash.min_kv_deep` keys or more, where the short-suffix flash prefill it
  was added for runs, so the deep-context speed-up is unchanged and the shorter
  contexts are back on their previous kernels. It also keeps a sliding-window
  ring at its own length: a 256-token context's ring was rounded up to the
  context (the `lfm3_chain_stopped_early_resumes_past_the_window_vulkan` setup).

- **A non-streamed reply that ends inside a multi-byte character keeps those
  bytes.** The incremental detokenizer held an incomplete UTF-8 tail back and
  never emitted it, so a reply cut off by `max_tokens` after the first bytes of
  a character lost them. A non-streamed `/v1/chat/completions` or
  `/v1/completions` reply now ends with U+FFFD for them (one per held byte on a
  SentencePiece vocabulary, one per incomplete sequence on a byte-level one), as
  llama.cpp's does, and their `logprobs` entries are returned with it. A
  streamed reply drops the tail, as llama.cpp's final chunk is empty, and so
  does a reply stopped by a stop sequence or a cancel.

- **The embedded SentencePiece tokenizer reads
  `tokenizer.ggml.metaspace.prepend_scheme`.** With `first`, the word-boundary
  `▁` goes only before raw text at the very start of the input, as in llama.cpp,
  so `"<s>[INST] Hello [/INST]"` gives `▁Hello▁` rather than `▁▁Hello▁`, and
  nothing is prefixed after a special or user-defined token. `llama` models
  still need `add_space_prefix`; `gemma4` prefixes whatever `add_space_prefix`
  says. An absent, `never` or `always` key behaves as before; an unknown value
  logs a warning and does the same.

- **`logprobs` `bytes` and `token` of SentencePiece tokens are their UTF-8.** A
  piece whose characters all fall in GPT-2's byte alphabet (Gemma 3's `ón`) was
  read as byte-level text and came back as `"\u{FFFD}n"` with the wrong bytes;
  the mapping now follows the tokenizer's decoder, not the characters.

- **A `<think>` written in an answer no longer swallows it when thinking is
  off.** `ChatStream` took a `<think>` anywhere in a reply as the start of its
  reasoning, so with thinking off (`sampling.no_think`, whose template closes
  the reasoning block itself) an answer that quoted the tag lost what followed
  it to `reasoning_content`. `ChatStream::new` now takes whether thinking is on
  (`infr_engine::thinking_enabled`, which `infr run` and `infr serve` pass from
  the config the prompt was rendered with): off, only a `<think>` the reply
  opens with (after whitespace) is reasoning and every later one is content; on,
  a `<think>` after some content still opens reasoning as before. `infr run`'s
  history follows the same rule (via `ChatStream`; the batch helpers
  `split_think` and `split_reasoning` take the flag too), so a quoted late
  `<think>` stays in the stored answer when thinking is off.

- **BPE pre-types follow llama.cpp's table.** `tokenizer.ggml.pre` names
  `domyn-edge`, `qwen4`, `glm5` and `inkling2` map to their regex and
  `ignore_merges` setting, and `hunyuan-dense` and `hy_v4` to DeepSeek V3's
  split with merges kept, instead of falling back to GPT-2; `tekken` (GPT-2
  fallback before) and `pixtral` (the Llama 3 regex before) take Tekken's
  pre-tokenizer, one digit at a time and split on case, with `ignore_merges`;
  `glm4` ignores merges, as llama.cpp does.

- **A fixed seed gives the same tokens whether or not a decode chain ran.** With
  temperature sampling on the GPU, the runner drew a uniform for every step of a
  chained decode before submitting it, and kept those draws when the backend
  declined the chain (a stale attention band, a weight alias install, a rebound
  buffer, a watchdog cap re-tuned mid-request) or returned fewer ids than asked.
  Every later token then sampled further along the stream than a per-token run
  would, so a seeded request could change its output from one run to the next.
  The stream now advances only by the steps the chain ran.

- **A `<think>` inside a tool call's arguments no longer splits the reply.** A
  file being written that contains the text `<think>` made `ChatStream` take it
  for the start of reasoning: the call was lost, its text came out as content
  and reasoning, and the reply finished with `stop`. A `<think>` inside a
  Hermes/Qwen `<tool_call>` block, a Gemma 4 `<|tool_call>` block (a string may
  hold `<tool_call|>`) or the reply's leading JSON object is now argument text,
  and the call fires with it intact. A call cut off before its closer (by
  `max_tokens`) is no call, and its `<think>` still opens reasoning as before.
  Reasoning that follows a tool opener with no closer, such as prose quoting
  `<tool_call>`, now reaches the client at the end of the reply, not as it
  streams.
- **Gemma 4 string arguments are read raw.** A `<|"|>`-delimited string in a
  `<|tool_call>` block is the text up to the closing delimiter, as in
  llama.cpp's `gemma4.cpp`: a `"` inside it no longer cuts the argument short
  (`echo "hi"` was `echo `), and backslash sequences stay as written (`C:\new`
  no longer gains a newline). `<tool_call|>` inside a string no longer ends the
  call, a delimited key is read raw, and a string or key whose closing delimiter
  is missing makes that block no call (it stays in the reply) while later calls
  still fire.
- **A JSON reply with a `name` field is no longer taken for a tool call.** With
  tools offered, a reply that was one JSON object with a string `name`, such as
  `{"name": "Alice", "age": 30}`, fired a call to a tool named `Alice` with
  `finish_reason: "tool_calls"`. A markerless JSON object is now a call only
  when its `name` is one of the request's declared tools; any other streams as
  content. Calls inside `<tool_call>` or `<|tool_call>` markers are unchanged.
- **Qwen3.5/3.6 XML tool parameters are typed by the request's schema.** Every
  `<parameter=...>` value was parsed as JSON when it could be, so a `write_file`
  whose `content` was `123`, `true` or a JSON document reached the client as a
  number, a boolean or an object. A parameter the schema declares a `string` now
  stays the literal text, with one framing newline stripped at each end
  (indentation and trailing blank lines survive), as llama.cpp's qwen3-coder
  parser does; one that also admits other kinds takes the JSON value only when
  its kind is declared. A parameter or tool the request does not declare keeps
  the old rule.
- **`caps.i8_dot` no longer needs the `VK_KHR_shader_integer_dot_product`
  extension string on Vulkan 1.3 or later**, where the feature is core. A 1.3
  driver that exposes the dot without listing the extension had the int8 kernels
  off while the tuning layer assumed them on. The features query now chains the
  integer dot struct, and device creation enables the extension, only where the
  driver exposes it. No device on this project's hardware changes.
- **`infr pull` of a sharded safetensors repo no longer parses the shard index
  into memory.** `model.safetensors.index.json` was read whole, up to the 256
  MiB side-file cap, into a `serde_json::Value`. It is now streamed, keeping
  only the shard file names, and capped at `hf_layout::MAX_INDEX_BYTES` (64
  MiB), for the download and for reading a cached snapshot; an index over it is
  refused (a snapshot already cached with one reads as not cached).
- **`infr pull` refuses a bad repo id before contacting the Hub.** An id such as
  `a/b/c` or one with `..` in it used to be sent to `huggingface.co/api/models/`
  with `HF_TOKEN` and came back as an HTTP error; it is now refused as an
  invalid repo id with no request made. A `refs/main` in the cache that is not a
  40-digit lowercase commit sha is ignored when the cache is read, as a missing
  one is, instead of being joined onto `snapshots/`.
- **A chat template's `raise_exception` answers `400`, not `500`.** A
  conversation the template refuses (roles that do not alternate, a system
  message it forbids, a malformed Mistral tool-call id) is the client's fault,
  but `/v1/chat/completions` answered `500 server_error`, which clients retry.
  It now answers `400 invalid_request_error` with `param: "messages"` and the
  template's message, streamed or not; every other template failure stays a
  `500`.

- **`infr pull` no longer fetches a file with no sha256 from another host.** The
  HEAD refused an off-host redirect for such a file, but a companion such as
  `generation_config.json` was then downloaded anyway through a client that
  follows redirects anywhere. The download of a file without a digest now
  follows a redirect only to the origin it asked (a renamed repo still works),
  in the single stream and in the ranged path; a file with a digest still
  follows its redirect to the CDN. A refused redirect is reported with its cause
  (`redirected off-host without an LFS sha256`) instead of "error following
  redirect", and the ranged path does not retry it.

- **`infr pull` no longer resumes a file with no sha256 onto a partial it cannot
  identify.** A file outside LFS (such as `config.json`) whose partial had no
  saved `If-Range` validator was resumed with a bare `Range`, so a changed
  upstream file was spliced onto the old bytes and committed with no digest to
  catch it. Such a partial is now discarded and the file fetched from byte 0;
  the ranged path likewise refuses a partial with no validator on either side
  when the run has no digest. A failed write of the validator is now a warning
  instead of being ignored.

- **`infr pull` refuses a commit id that is not 40 lowercase hex digits.** The
  Hub API's commit sha names `snapshots/<commit>/`; one such as `a/b` was
  accepted and left every snapshot link dangling, so the pull returned a path
  that did not open. It now fails with `HF API returned an invalid commit sha`,
  and `pull_repo_latest` falls back to the cached copy as for any API error.

### Security

- **`serde_json` is 1.0.157** (was 1.0.156), the release that fixes
  RUSTSEC-2026-0649: deserializing a `RawValue` from a map skipped JSON
  validation. infr is not exposed: it never names `RawValue` and deserializes no
  `Box<RawValue>` field. The `raw_value` feature is on only because axum enables
  it. `cargo audit` no longer reports the advisory.

## [0.5.0] - 2026-12-07

### Breaking

- **`infr_vulkan::Recorder::attention_prefill_flash` takes a trailing
  `scale: f32`**, the attention score scale (`0.0` = the kernels' own `1/√hd`).
  The flash prefill kernels' push constants gained that field, so the
  `attn_flash`, `attn_flash_partial`, `attn_flash_warp`, `attn_flash_own`,
  `attn_flash_sg` and `attn_flash_cm2` builds read it.
  `attention_prefill_flash_reg` keeps its fixed `1/√hd`.

- **`infr_gguf::TensorBytes::file_range` returns `Option<(u64, usize)>`**:
  `None` for a tensor the loader built rather than mapped (a Hugging Face
  directory's `rope_freqs.weight`), which is in no file.
  `Gguf::tensor_file_range` refuses such a tensor by name.

- **Removed `infr_llama::qwen35::Cfg::rope_sections`**: nothing read it, and its
  lenient parse of `qwen35.rope.dimension_sections` was a second reader beside
  `Config::rope_sections`, which reads the key as llama.cpp does.

- **A model whose rope infr does not apply is refused at load** instead of
  running on plain RoPE, which drifts from llama.cpp at every position. Refused:
  a declared `<arch>.rope.scaling.type` and factor that change an angle on an
  arch infr does not apply them on (an absent type reads as `linear`, as in
  llama.cpp; `none` or an absent, 0 or 1 factor scales nothing), `longrope`, an
  unknown scaling type, the `rope_factors_long` / `rope_factors_short` tensors,
  `rope.scaling.attn_factor` other than 1 outside deepseek2, deepseek32 and
  deepseek4, `rope.dimension_count_swa` other than the rope dimension outside
  gemma4, `rope.freq_base_swa` other than `rope.freq_base` where llama.cpp reads
  it and infr does not (llama4's chunked layers; gemma files without a sliding
  window), qwen35 / qwen35moe `rope.dimension_sections` that is missing, holds a
  non-integer or a length other than four, or leaves a rotary pair unrotated,
  and a `rope.scaling.type` that is not a string. deepseek2 / deepseek32 now
  read their factor from `rope.scale_linear` when `rope.scaling.factor` is
  absent, as llama.cpp does. The error names the arch and the key, type or
  factor. Models that loaded before and are refused now: a `deepseek2` /
  `deepseek32` file declaring a non-YaRN factor, or `yarn` on any arch that does
  not apply it (below). Applying them is the backlog's `B-ROPE-SCALING`.

- **`infr_llama::Config` has two new public fields**: `rope_yarn_ext_factor`,
  the `rope.scaling.yarn_ext_factor` of a qwen2 / qwen3 / qwen3moe file
  declaring YaRN (1 when absent), 0 on every other model; and
  `rope_linear_factor`, the `linear` factor of a gemma3 file (1 when it declares
  none). A `Config` built with a struct literal needs them.

- **Removed `kernels.vulkan.attn_decode` (`INFR_NO_ATTN_DECODE`) and
  `kernels.vulkan.mrows_attn` (`INFR_NO_MROWS_ATTN` / `INFR_MROWS_ATTN`)**: the
  tuning parameters `attn_decode.enabled` and `attn_mrows.mode` replace them,
  set through `INFR_TUNE` or `[kernels.vulkan.tune]`. `INFR_NO_ATTN_DECODE` is
  `attn_decode.enabled=false`, `INFR_NO_MROWS_ATTN` is `attn_mrows.mode=off` and
  `INFR_MROWS_ATTN` is `attn_mrows.mode=force`.
- **Removed the kernel switches kept beside the Vulkan tuning parameters that
  replaced them**; the parameter alone decides now. Each removed config key and
  variable, with what to set instead (`INFR_TUNE` or `[kernels.vulkan.tune]`):
  - `kernels.vulkan.flash_warp` (`INFR_NO_FLASH_WARP`): `attn_flash.warp=false`.
  - `kv.coopmat_bda` (`INFR_KV_COOPMAT_BDA`): `attn_flash.kv_bda=true`.
  - `kernels.vulkan.flash_stage` (`INFR_FLASH_STAGE`): `attn_flash.stage=true`.
  - `kernels.vulkan.flash_dequant` (`INFR_FLASH_DEQUANT`):
    `attn_flash.dequant=true`.
  - `kernels.vulkan.qk_warp` (`INFR_NO_QK_WARP`): `attn_nonfa.qk_warp=false`.
  - `kernels.vulkan.pv_warp` (`INFR_NO_PV_WARP`): `attn_nonfa.pv_warp=false`.
  - `kernels.vulkan.mla_sg` (`INFR_NO_MLA_SG`): `mla.sg_enabled=false`.
  - `kernels.vulkan.gemm_wide_tile` (`INFR_GEMM_WIDE_TILE`):
    `gemm_warp.wide_tile=true`.
  - `kernels.vulkan.gemm_direct_a` (`INFR_GEMM_DIRECT_A`):
    `gemm_warp.direct_a=true`.
  - `kernels.vulkan.small_bm` (`INFR_NO_SMALL_BM`): `gemm_warp.bm32_max_m=0`.
  - `kernels.vulkan.bm16` (`INFR_NO_BM16`): `gemm_warp.bm16_max_m=0`.
- **Removed `kernels.vulkan.dn_chunk_scan`, `dn_chunk` and `dn_split`
  (`INFR_DN_CHUNK_SCAN`, `INFR_NO_DN_CHUNK`, `INFR_NO_DN_SPLIT`)**: the tuning
  parameter `deltanet.prefill_mode` replaces them. `INFR_NO_DN_CHUNK` is
  `deltanet.prefill_mode=serial`, `INFR_NO_DN_SPLIT` is `chunked` and
  `INFR_DN_CHUNK_SCAN` is `chunked_split`, set through `INFR_TUNE` or
  `[kernels.vulkan.tune]`.
- **`infr_core::graph::Op` has a new variant, `Op::Hadamard`**: Prism's block
  Walsh-Hadamard transform with its sign vector, forward or inverse, which the
  CPU, Vulkan and Metal backends run. Its geometry is checked on the host by the
  new `infr_core::graph::check_hadamard`, and its block is at most the new
  `infr_core::graph::HADAMARD_MAX_BLOCK`. A `match` over `Op` must handle it.
- **`infr_llama::seam::GreedyTail` has a new public field,
  `resumed_at_boundary`**: set where the step after a generation resumed a
  recurrent model from its prefill-boundary snapshot, so `row` reads nothing the
  generation left. A struct literal of `GreedyTail` must set it.
- **Removed `kernels.vulkan.mmv_fuse_quant` (`INFR_MMV_FUSE_QUANT`)**: the
  one-row int8 decode GEMV's fused activation quantization is the tuning
  parameter `mmv_mw.fuse_quant` (default `false`). Set
  `INFR_TUNE=mmv_mw.fuse_quant=true` or the key under `[kernels.vulkan.tune]`
  instead.
- **Removed `kernels.vulkan.i8_coopmat` (`INFR_I8_COOPMAT`)**: the int8
  cooperative-matrix Q8_0 prefill GEMM is the tuning parameter
  `gemm.i8_coopmat_q8` (default `false`). Set
  `INFR_TUNE=gemm.i8_coopmat_q8=true` or the key under `[kernels.vulkan.tune]`
  instead.
- **Removed `kernels.vulkan.coopmat_8x8` (`INFR_CM_8X8`)**: the 8x8x16 f16
  cooperative-matrix tile and its `native_gemm_warp` `_cm8` prefill GEMM (Intel
  Arc / ANV XMX) are the tuning parameter `gemm.cm8` (default `false`). Set
  `INFR_TUNE=gemm.cm8=true` or the key under `[kernels.vulkan.tune]` instead.
  The device probe now resolves the tuning set before it picks the f16 tile, so
  a table row or a tuning file can set it too, and `infr tune show` notes why it
  is off on a device where it cannot engage (one with the 16x16x16 tile, or no
  usable 8x8x16 one). The default tile is unchanged on every device.
- **`gemv_sg.{rows, min_out, max_out}` no longer govern the subgroup expert
  (id-indexed) decode GEMV**: it reads its own
  `gemv_id_sg.{rows, min_out, max_out}`, whose defaults equal the old shared
  values. A tuning file, config or `INFR_TUNE` that set `gemv_sg.*` to move the
  expert route must set `gemv_id_sg.*` instead. `gemv_sg.enabled = false` still
  turns both off.
- **`infr_core::backend::Capabilities` has a new public `bool` field,
  `f4_coopmat`** (with a matching `f4_coopmat(&self) -> bool` accessor): reports
  hardware-accelerated FP4 (`E2M1`) cooperative-matrix support
  (`VK_KHR_cooperative_matrix`, `VK_EXT_shader_ocp_microscaling_types`'s
  `shaderFloat4`, and an enumerated `VK_COMPONENT_TYPE_FLOAT4_E2M1_EXT` A/B
  coopmat config). `Default` gives `false`, so a struct literal that names every
  field no longer compiles.
- **Removed legacy `kernels.vulkan.bf16_coopmat` (`INFR_BF16_COOPMAT`) and
  `kernels.vulkan.f8_coopmat` (`INFR_F8_COOPMAT`) config keys / environment
  variables**: migrated into the Vulkan tuning table as `gemm_bf16cm.enabled`
  and `gemm_f8cm.enabled` (both `bool`, default `false`, gated on
  `caps.bf16_coopmat()` and `caps.f8_coopmat()` respectively). Set them via
  `INFR_TUNE=gemm_bf16cm.enabled=true` / `INFR_TUNE=gemm_f8cm.enabled=true` or
  `[kernels.vulkan.tune]`. The old keys are now unknown keys and the old
  environment variables are no longer read.
- **`infr_core::backend::Capabilities` has five new public `bool` fields**:
  `bf16_dot` (`VK_KHR_shader_bfloat16`'s `shaderBFloat16DotProduct`), `coopmat2`
  (`VK_NV_cooperative_matrix2` passing the full feature and flexible-dimensions
  gate), `coopvec` (`VK_NV_cooperative_vector`'s `cooperativeVector`),
  `coopvec_f16_f32` (`coopvec` plus an F16-input / F16-matrix / F32-result entry
  in `vkGetPhysicalDeviceCooperativeVectorPropertiesNV` and the
  `vulkanMemoryModel` feature, which the coopvec kernels gate on), and
  `subgroup_rotate` (`VK_KHR_shader_subgroup_rotate`'s `shaderSubgroupRotate`,
  core in Vulkan 1.4). `Default` gives `false` for each, so a struct literal
  that names every field no longer compiles.
- **`infr_core::backend::Capabilities` has a new public field,
  `default_ubatch: Option<usize>`** (the backend's default prefill chunk height;
  `Default` gives `None`), so a struct literal that names every field no longer
  compiles.
- **`infr_vulkan::Recorder::attn_kv*` and compiled `attn_kv*` SPIR-V kernel
  names**: renamed all `Recorder::attention_kv*` methods (including
  `attention_kv_split*`, `_at`, `_dyn`, `_dynac`, `_sinks`, `_bias`, `_comp`)
  and compiled Vulkan `attention_kv*` kernel variant names to `attn_kv*` so
  shader source filenames (`attn_kv.comp`), SPIR-V names, logs, and Rust
  `Recorder` methods follow the `attn_` convention consistently.
- **`infr_vulkan::DeviceInfo` has a new public field, `llc`**, of the new public
  type `infr_vulkan::LlcFigure` (the device's last-level cache figure as a
  listing knows it, see Added), so a struct literal that names every field no
  longer compiles.
- **`infr_vulkan::Recorder::attn_live_prologue`'s `nh` parameter is now
  `wg_per_chunk`**, the pass-1 workgroups per chunk: the query heads divided by
  the new `Recorder::attn_split_replay_gqa_heads` for the same shape. A caller
  pairing it with `attn_kv_split_dynac_at` on a device where
  `attn_split.decode_gqa_heads` is above 1 (see Added) must pass `nh / gqa`, or
  the grid launches the wrong number of workgroups.
  `attn_split_replay_gqa_heads` and `attn_kv_split_dynac`/`_at` also take a
  `kv_len` argument ahead of `nh`, the layer's live depth for a ladder-valued
  `decode_gqa_heads`; pass 0 when the count is unknown, which keeps one head.
- **`SeamModel::bench`, `SeamModel::bench_vulkan` and `SeamModel::bench_metal`
  take a `&infr_llama::BenchWorkload`** (new; see Added) ahead of their shape
  arguments, saying what the run feeds. `BenchWorkload::LlamaBench` feeds random
  ids for the prefill, the depth fill and every decode step (see Changed).
- **The GPU tolerance gate's run results carry a precision report**: new public
  fields `precision` on `infr_llama::seam::ForcedLogits` (`Option`, `None` on
  the CPU), `infr_llama::seam::GreedyTail`,
  `infr_llama::tolerance::gate::RunOutcome` (`Option`) and
  `infr_llama::tolerance::greedy::GreedyRun`, of the new type
  `infr_core::precision::PrecisionReport` (see Added), so a struct literal that
  names every field no longer compiles.
- **`infr_core::tensor::DType` has new variants, `Pq2_0`, `Ptq1_0`, `Q1_0` and
  `Pq1_0`**: the `PQ2_0`, `PTQ1_0`, `Q1_0` and `PQ1_0` weight formats (see
  Added). A `match` that names every variant no longer compiles.
- **`infr_llama::seam::PrefillHead` has a new variant, `From(usize)`**: a
  teacher-forced run that scores the prompt rows from a position on, the head
  running over only those rows of each prefill chunk. A `match` that names every
  variant no longer compiles. **`infr_llama::tolerance::gate::Case` has a new
  public field, `tail`** (the deep case's scored tail; `None` for every case
  before it), so a struct literal that names every field no longer compiles.
  **`infr_llama::seam::ForcedLogits` has a new public field, `chunk_starts`**
  (where each batched-prefill chunk began), which the reference cache stores
  too. With the `mutations` feature, `infr_llama::mutation::Planted` has a new
  variant, `FullAttentionWindow(usize)`.
- **`infr_llama::seam::ForcedLogits` has a new public field, `shape`**
  (`infr_llama::seam::GraphShape`, see Added), which the tolerance gate's
  reference cache stores too: its entries change format, so references cached
  before are recomputed once. **`infr_cpu::linear_tap::simulate` is removed**: a
  candidate activation quantizer (`ActSim`) is now an emulation kind,
  `infr_cpu::emulation::ActEmu::Candidate`, run through
  `SeamModel::forced_logits_emulated`, and it now reaches a routed-expert FFN's
  router and experts as well as the dense Linears.
- **`infr_llama::tolerance::gate::Comparison` has a new public field,
  `emulated`, and `RunOutcome` a new public field, `emulated`** (see Added), so
  a struct literal of either that names every field no longer compiles.
  `Comparison::emulated` is `false` to keep an evaluation as it was.
- **`infr_core::config::CpuCfg` has a new public field, `packed_tile`**, of the
  new public type `infr_core::config::PackedTile` (see Added), so a struct
  literal that names every field no longer compiles.
- **`infr_vulkan::FLASH_SHARED_PER_ROW` is 972 (was 908) and
  `infr_vulkan::FLASH_REG_SHARED_PER_ROW` 492 (was 460)**: the flash prefill
  tiles hold a shared-memory slot per subgroup for the masked V tiles (see
  Fixed), so a 64-row flash tile needs 62208 B and a 128-row register-O tile
  62976 B.
- **`infr_core::config::CpuCfg` has two new public fields**, `moe_blocking` and
  `moe_largest_first` (see Added), so a struct literal that names every field no
  longer compiles.
- **`kernels.vulkan.mmv_mw` (`INFR_MMV_MW`) is removed**, with
  `infr_core::config::VulkanCfg::mmv_mw`, and replaced by the Vulkan tuning
  parameter **`mmv_mw.decode_int8@<format>`** (`q4_k`, `q6_k`, `q2_k`, `q3_k`,
  `q5_k`, `q8_0`, `q4_0`, `q5_0`, `q4_1`, `q5_1`, `iq4_nl`, `iq4_xs`, `q2_0`):
  whether a one-row `Linear` of that weight format takes the int8 decode GEMV,
  and an MTP verify batch the int8 multi-row GEMV. Its default is on for every
  format (before, the unset default was on for Q2_K, Q4_K, Q6_K, Q4_0, Q5_0,
  Q5_1 and IQ4_NL only, so Q3_K, Q5_K, Q8_0, Q4_1, IQ4_XS and Q2_0 decode now
  takes the int8 GEMV where it took the float one; AMD RDNA4 under RADV keeps
  Q4_K on the float GEMV through a table row). The old `INFR_MMV_MW=0` /
  `kernels.vulkan.mmv_mw=false` is `INFR_TUNE=mmv_mw.decode_int8=false` (or
  `--set kernels.vulkan.tune.mmv_mw.decode_int8=false`), which sets every
  format; `INFR_MMV_MW=1` is `mmv_mw.decode_int8=true`; one format is
  `mmv_mw.decode_int8@q4_k=false`. The tolerance gate's Float class and the
  `gpu-dense-decode-float` configuration pin it off and build the kernels they
  built before. The old key is an unknown key and the old variable is not read.
- **The Vulkan tuning parameter `mmv_mw.warps@<format>` is removed**: it reached
  no dispatch, since every decode takes `native_mmv_mrow` at one row. A setting
  of it is now an unknown parameter and refuses the device. The adapter's dead
  `linear_mmv_mw` decode arms and `unified_mmv_row1` go with it; the recorder's
  `linear_mmv_mw` stays for its parity tests. Every tuning hash and snapshot
  changes once: each loses the `mmv_mw.warps` lines and gains the
  `mmv_mw.decode_int8` ones.

### Added

- **`infr_vulkan::decode_logits_direct(&VulkanBackend)` and
  `decode_logits_direct_for(&dyn Buffer)`** (public): whether the device's
  `logits.decode_row` tuning is `direct`; the second returns `None` for a buffer
  the Vulkan backend did not allocate. The seam reads the parameter through
  them.
- **`prof.vram` (`INFR_PROF_VRAM`) logs memory checkpoints on Vulkan**: one
  `vram checkpoint '…' on <device>` line at backend open, after the weight load
  and context fit (before the session's KV cache), after the session init, after
  the first forward and at the end of the run. Each gives the heaps the VRAM
  guard counts, the driver's `VK_EXT_memory_budget` budget and usage over them,
  the backend's own `device_used` tally and the difference, the open
  gpu-allocator pool blocks and how much of them is sub-allocated, and the live
  and peak activation bytes. The difference is the driver's own memory plus what
  the tally leaves out: the free space of open pool blocks, non-device-only
  allocations, unified-memory spill buffers, `kv.overflow` host KV buffers on
  unified memory and P2P allocations. Every forward is also sampled after it
  completes, and the end-of-run line gives the highest driver usage,
  `device_used` and difference any checkpoint or forward saw, with where. Each
  checkpoint also breaks the backend's live memory down by Vulkan memory type
  (its flags and heap): the open pool blocks with what they hold by memory
  location, gpu-allocator's own blocks, and the backend's own mapped and spilled
  allocations, then their sum on the counted heaps beside the driver's usage and
  gpu-allocator's blocks checked against its own report. The existing
  `post-load vram in use` line is unchanged.

- **YaRN rope scaling is applied on `qwen2`, `qwen3` and `qwen3moe`**, as
  llama.cpp applies it, on every backend through the rope's frequency-factor
  input: a file declaring `rope.scaling.type = "yarn"` (Prism's Bonsai-1.7B,
  Ternary-Bonsai-1.7B and 8B) loads again and rotates the low-frequency pairs by
  the ramp between `yarn_beta_fast` and `yarn_beta_slow` over
  `rope.scaling.original_context_length`, with `rope.scaling.factor`,
  `yarn_ext_factor` and `attn_factor` read as `llama_model::load_hparams` and
  `llama-context.cpp` read them, and the magnitude
  `attn_factor · (1 + 0.1·ln factor)` on q and k. A YaRN file whose rope is
  narrower than its head, or whose `yarn_ext_factor` is 0, is refused. Every
  other arch keeps its refusal, and deepseek2, deepseek32 and deepseek4 run the
  same divisor code with unchanged output. Verified on the CPU against
  llama.cpp, and Bonsai-1.7B against the Prism fork (`ba8becb`) on a 13-token
  prompt, last row: the fork's CPU sits KL 1.891e-4 (logit deviation 0.0042)
  from infr's reference and its Vulkan KL 4.582e-4 (0.0083), infr's production
  CPU sits KL 3.024e-4 from the fork's CPU and 5.509e-4 from its Vulkan, and the
  top-1 token agrees in all six (the fork's own CPU and Vulkan differ by up to
  0.274 in a logit). Bonsai-1.7B's tolerance row is unchanged with YaRN applied:
  `gpu_seam_tolerance_bonsai_q1_0` passes on both GPUs (the RX 7900 XTX's worst
  KL 4.1278e-6 and logit deviation 4.1921e-4, with no top-1 miss; see the flash
  scale entry under Changed). One prompt, not a sweep. Still owed: Metal on a
  YaRN file, how the gap grows with depth, and a real qwen2 or qwen3moe YaRN
  file (they share the path and have only config tests).

- **`linear` rope scaling is applied on `gemma3`'s global layers**, as llama.cpp
  applies it: a file declaring `linear` with a factor other than 1 (gemma3 4B,
  12B and 27B declare 8) loads, and the angles of its non-sliding-window layers
  are divided by the factor through the rope's frequency-factor input while its
  sliding-window layers stay unscaled. `linear` has no magnitude term and leaves
  the attention score scale alone. `linear` on any other arch stays refused, and
  so does a gemma3 `linear` file that sets a non-zero
  `rope.scaling.yarn_ext_factor` or a `rope.scaling.yarn_attn_factor` other
  than 1. Verified on the CPU against llama.cpp on a synthetic gemma3, and on
  gemma3 4B `Q4_K_M` with a 1487-token prompt past the sliding window, last row:
  llama.cpp's CPU sits KL 1.757e-2 (logit deviation 0.0305) from infr's
  reference and its Vulkan (the Prism fork's build, RX 7900 XTX) KL 8.020e-3
  (0.0159), the top-1 token agrees in all five runs, and the same dump run with
  `--rope-scaling none` sits KL 1.242, about 70 times farther, so the file's
  factor is applied. One prompt, not a sweep. Not checked: infr's own Vulkan on
  a `linear` file, and Metal.

- **The workspace declares `rust-version = "1.98"`** and ships a
  `rust-toolchain.toml` that selects `stable` with clippy and rustfmt. 1.98 is
  the floor because `infr-cpu`'s aarch64 kernels use the NEON dot-product
  intrinsics, which 1.97 does not have stable. An older `rustc` now gets cargo's
  version error instead of a compile error.

- **Hugging Face safetensors directories load for `qwen2`, `qwen3` and `lfm3`,
  and `infr pull` fetches them** (plan 31, S1, S2a and S2b): `infr run <dir>`
  (and `infr_gguf::Gguf::open` on a directory) reads a checkout's `config.json`,
  `tokenizer.json`, `tokenizer_config.json` (chat template) and unquantised F32
  / F16 / BF16 weights, single-file `model.safetensors` or sharded through
  `model.safetensors.index.json`. The weights stay mapped in place; names,
  metadata keys and the tokenizer vocabulary are mapped onto what llama.cpp's
  converter writes. With `tie_word_embeddings` set, a stored `lm_head.weight` is
  left out and the embedding serves as the head, as in transformers. The
  vocabulary is sized by the token embedding's rows (`vocab_size` must agree).
  On `Qwen/Qwen3-0.6B` (single file) and `Qwen/Qwen3-1.7B` (two shards) every
  tensor equals unsloth's BF16 GGUF byte for byte (the norms, which the
  converter widens to F32, value for value), and CPU logits are bit-identical.
  The safetensors header is parsed here with the workspace's `serde_json` (no
  new crate) and checked strictly: header length cap, tensors covering the data
  region with no gap or overlap, sizes matching shape and dtype. Another
  architecture, a quantized or unknown dtype, an unrecognised tensor name, a
  pre-tokenizer other than the one the architecture's row names, and pickle
  weights (`pytorch_model.bin` and the like) are refused by name. A
  `generation_config.json` inside the directory sets the sampling defaults, as
  it does beside a GGUF. `qwen2` / Qwen2.5 checkouts load too: their bf16 q/k/v
  biases are widened to f32 at load, as the converter writes them; on
  `Qwen/Qwen2.5-0.5B-Instruct` every tensor and the CPU logits match a BF16 GGUF
  made from it with llama.cpp's converter. `infr pull org/repo` on a repo that
  has no GGUF fetches its model directory into the HF cache (the weight files
  the index names, the side files the loader reads, `generation_config.json`;
  nothing else, pickle never), and `infr run org/repo` then runs the cached
  snapshot. `infr_gguf::hf_layout` names those files and parses a shard index
  for such callers. `lfm3` (`Lfm3ForCausalLM`) checkouts load as well (plan 31,
  S2b): the per-layer KV head counts, sliding-window pattern and both rope bases
  come from `layer_types` and `rope_parameters`, the conv weight's size-1
  dimension is dropped, and the `rope_freqs.weight` llama.cpp's converter
  computes for the full-attention layers' partial rope is built at load. On
  `LiquidAI/LFM3-1.7B` every tensor matches LiquidAI's `LFM3-1.7B-BF16.gguf`
  (the norms and conv weights value for value after the F32 widening) and CPU
  logits are bit-identical.
- **Opt-in `VK_NV_cooperative_vector` MoE expert GEMV (`moe.coopvec`, default
  `false`)**: `native_gemv_id_f16_coopvec.comp` (`native_idm_f16_coopvec`) runs
  the id-indexed expert GEMV over an F16 expert bank with `coopVecMatMulNV`
  (`M = 16, K = 32`, one invocation per 16 output rows of a `(token, slot)`
  pair), for MoE decode and the small-batch MoE path, taking the same push
  constants and bindings as `native_idm_f16`. Gated on
  `caps.f16 && caps.coopvec_f16_f32`, `in_f % 32 == 0 && out_f % 16 == 0` and a
  64-byte aligned arena base and per-expert stride. Activations are rounded to
  f16 on the way in, so one past 65504 becomes inf. Compile-checked and
  `spirv-val`-validated only; the ignored `moe_f16_coopvec_gemv_matches_host`
  test validates it on NVIDIA hardware with the extension.
- **Opt-in `VK_NV_cooperative_matrix2` flash-attention prefill
  (`attn_flash.coopmat2`, default `false`)**: a new hd=128 flash partial,
  `attn_flash_cm2.comp`, holds the 64-row tile's S, P and O as workgroup-scope
  cooperative matrices and does the online softmax in-fragment
  (`coopMatPerElementNV`, `coopMatReduceNV`), with Q/K/V loaded through tensor
  layouts clamped at the row and key counts. It writes the usual split partials
  for `attn_flash_combine`. Gated on `caps.coopmat2` and the f16 coopmat tier,
  over a bound f16 KV cache with `attn_flash.warp` on, taking precedence over
  `attn_flash.gqa_fold`, `attn_flash.sg_rows` and `attn_flash.row_own`; it
  always takes the 64-row tile (ignoring `attn_flash.force_bm32`), and its
  output bits move against the warp builds. On a device without coopmat2 or the
  f16 tier the tuning report turns it off with an `off:` note. Compile-checked
  and `spirv-val`-validated only; the ignored
  `attention_prefill_flash_coopmat2_matches_cpu` test validates it on NVIDIA Ada
  or Blackwell.
- **Prism ML's `PQ2_0` weight format (ggml type id 142).** `DType::Pq2_0` is
  `Q2_0`'s 2-bit codec on 128-element blocks (34 B: an f16 `d` and 32 B of
  codes, `y = (q − 1)·d`), so Ternary-Bonsai 2's `*-PQ2_0.gguf` files now load
  and run. Each backend runs it through `Q2_0`'s own code with the block size as
  a parameter rather than a copy: the host dequant (`dequant_block`), the CPU
  int8 kernel (`vec_dot_q2_0_batch::<CAP, 128>`, its AVX-512 VNNI and AVX2 tiers
  bit-identical to the scalar oracle), the Vulkan decode in `native_decode.glsl`
  (`-DQ2_0_QK=128u`: `native_pq2_0`, `native_mrow_pq2_0`, `native_gemm_pq2_0`,
  the id, multi-slot and paged expert GEMVs and `embed_gather_pq2_0`), and
  Metal's `DEC16_PQ2_0` (`linear_pq2_0` and its row-tiled and cooperative GEMMs,
  `embed_gather_pq2_0`). The int8 Vulkan tiers `Q2_0` has (the dp4a decode
  GEMVs, `mmq`, `i8cm`, the wide mmq) do not take `PQ2_0` yet, so its GPU decode
  and prefill run the float-activation kernels. Ternary-Bonsai-2-2B's `PQ2_0`
  file matches the Prism fork's logits on a 13-token prompt: same top-5,
  probability cosine 0.99990 and max |Δlogit| 0.115 on the CPU against the
  fork's CPU, 0.99990 and 0.094 on Vulkan (RX 7900 XTX) against the fork's
  Vulkan. The load error for a legacy group-128 `Q2_0` file now names the
  `*-PQ2_0.gguf` file as loadable.
- **The 1-bit `Q1_0` weight format (ggml type id 41) and Prism ML's `PQ1_0`
  (144).** `DType::Q1_0` is one sign bit per weight on 128-element blocks (18 B:
  an f16 `d` and 16 B of bits, `y = ±d`), as upstream llama.cpp and Prism ML's
  1-bit Bonsai files use it; `DType::Pq1_0` is the same codec on 64-element
  blocks (10 B). One parameterised code path serves both: the host dequant
  (`dequant_block`), the CPU kernel `vec_dot_q1_0_batch::<QK>` on the 32-element
  int8 activation (as the fork pairs both with `Q8_0`; scalar, sharing its dot
  with `PTQ1_0`), the Vulkan decode in `native_decode.glsl` (`FMT_Q1_0`, with
  `-DQ1_0_QK=64u` for `PQ1_0`: the dense GEMV, coopmat GEMM, the id, multi-slot
  and paged expert GEMVs and the embedding gather) and Metal's
  `DEC16_Q1_0_CODEC`. The one real file, `Bonsai-1.7B-Q1_0.gguf` (`qwen3`),
  declares YaRN rope scaling, which is applied (the YaRN entry above). With YaRN
  applied its logits match the Prism fork's, KL 1.891e-4 against the fork's CPU
  and 4.582e-4 against its Vulkan on a 13-token prompt, top-1 agreeing; with
  YaRN left out of both, they matched the fork's run with `--rope-scaling none`
  to probability cosine 0.99989 and max |Δlogit| 0.180 on the CPU. No real
  `PQ1_0` file was tested: its dequant is held to the fork's on synthetic
  blocks.
- **Prism ML's `PTQ1_0` weight format (ggml type id 143).** `DType::Ptq1_0` is
  `TQ1_0`'s base-3 trit packing on 128-element blocks (28 B: 24 B of five-trit
  bytes, 2 B of four-trit bytes and the f16 `d` at the tail, 1.75 bpw), so
  Ternary-Bonsai 2's `*-PTQ1_0.gguf` files now load and run. The host dequant
  (`dequant_block`), the CPU row expansion (`tq1_0_expand_row::<QK>`), the
  Vulkan decode in `native_decode.glsl` (`-DTQ1_0_QK=128u`: `native_ptq1_0`,
  `native_gemm_ptq1_0`, the id, multi-slot and paged expert GEMVs and
  `embed_gather_ptq1_0`) and Metal's `DEC16_TQ1_0_CODEC` (`linear_ptq1_0` and
  its row-tiled and cooperative GEMMs, `embed_gather_ptq1_0`) are `TQ1_0`'s own
  code with the block size as a parameter. On the CPU it runs a new scalar
  kernel, `vec_dot_ptq1_0_batch`, on the 32-element int8 activation, as the fork
  pairs it with `Q8_0`. Ternary-Bonsai-2-2B's `PTQ1_0` file matches the Prism
  fork's logits on a 13-token prompt: the same top-5 ids, probability cosine
  0.99959 and max |Δlogit| 0.097 on the CPU against the fork's CPU (top-1
  differs there, a near tie: the top two ids are 0.02 apart in infr and 0.05 in
  the fork, in swapped order), 0.99990 and 0.094 on Vulkan (RX 7900 XTX) against
  the fork's Vulkan.
- **Prism ML's `prism.hadamard` weight contract (Bonsai 2) on `qwen35`.** A file
  carrying `prism.hadamard.*` metadata (versions 1 and 2, `sign_mode` `identity`
  or `explicit`, `gdn_v_grouped`, `inverse_weight_names`, `tied_output`) now
  runs: each folded weight reads its input through the ±1 signs and the
  block-diagonal normalized Sylvester-Walsh-Hadamard transform, `ssm_out`'s
  value heads are regrouped first where `gdn_v_grouped` asks, and a version-2
  file's latent `token_embd` rows take the inverse transform after the lookup
  and serve as the tied output head. Before, such a file loaded and ran with its
  weights still folded, and produced unrelated text. Ternary-Bonsai-2-2B's
  `Q2_0` file now matches the Prism fork's logits (same top-5, max |Δlogit| 0.12
  on the CPU, 0.13 on Vulkan). Every malformed or unsupported contract the fork
  refuses is refused, and so is the contract on any arch but `qwen35`, a folded
  weight infr's graph does not transform the input of (routed or shared experts,
  the MTP draft head), a fold that covers only some of the weights reading one
  activation, and the MTP head of such a model. The transform runs as one
  `Op::Hadamard` per folded input, the butterfly rather than the dense
  `block × block` matmul the fork uses, so a block wider than
  `HADAMARD_MAX_BLOCK` is refused too. Against the dense form on the RX 7900
  XTX, Ternary-Bonsai-2-2B `Q2_0` runs pp512 at 10387 t/s (from 6313), tg128 at
  385.7 (from 350.8), pp512 at depth 16384 at 6852 (from 4836) and tg128 there
  at 295.6 (from 277.7). The GPU tolerance gate holds that file to the CPU
  reference too: `TABLE` has Float, Int8 and KvQ8 rows for
  `Ternary-Bonsai-2-2B-Q2_0.gguf`, scored by `gpu_seam_tolerance_bonsai2` and by
  `infr tune check` on that file.
- **Exposed 13 Vulkan kernel-shape and dispatch-threshold tuning parameters
  (`B-TUNABLE-KERNEL-SHAPES`, Slice 1)**:
  - `gemm_warp.{bm32_max_m, bm16_max_m, wide_min_grid, wide_tile, direct_a}`
    (defaults `24`, `16`, `128`, `false`, `false`), replacing the
    `kernels.vulkan` switches `small_bm`, `bm16`, `gemm_wide_tile` and
    `gemm_direct_a` (see Breaking).
  - `gemm.dp4a_kq_min_rows` (`1..=4096`, default `64`).
  - `mmv_mrow.{narrow_max_m, max_m}` (`1..=16` default `4`, `2..=16` default
    `16`).
  - `moe_mmq.{bm32_max_avg_rows, wide_bn_max_k, wide_bn_small_tile}` (defaults
    `24`, `1024`, `true`).
  - `split_k.{min_k, max_splits}` (`128..=65536` default `1024`, `1..=32`
    default `8`).
  - All defaults match the prior hardcoded constants verbatim so existing GPU
    behavior is unchanged unless overridden via `table.toml`, config, or
    `INFR_TUNE`.
- **Exposed the Vulkan attention, flash and MLA build switches as tuning
  parameters (`B-TUNABLE-KERNEL-SHAPES`, Slice 2)**:
  - `attn_flash.fold_max_splits` (`2..=64`, default `32`) and
    `attn_flash.fold_kv_per_split` (`1..=max`, default `256`): the GQA-folded
    flash prefill's split-count ceiling and keys-per-split floor.
  - `attn_flash.{warp, kv_bda, stage, dequant}` (defaults `true`, `false`,
    `false`, `false`): the coopmat flash prefill's warp, device-address KV,
    shared-memory stage and dequant-in-flash builds.
  - `attn_nonfa.{qk_warp, pv_warp}` (defaults `true`): the non-flash coopmat
    attention prefill's 8-warp `attn_qk_warp` / `attn_pv_warp` builds.
  - `mla.sg_enabled` (default `true`): the subgroup single-pass MLA tier.
  - They replace the `kernels.vulkan` switches `flash_warp`, `flash_stage`,
    `flash_dequant`, `qk_warp`, `pv_warp` and `mla_sg`, and `kv.coopmat_bda`
    (see Breaking). Every default matches the prior behaviour, so no device
    changes kernel unless a table row, config or `INFR_TUNE` overrides it.
- **Exposed the Vulkan GEMM and GEMV shape thresholds and switches as tuning
  parameters (`B-TUNABLE-KERNEL-SHAPES`, Slice 3a)**:
  - `gemm_kq_fma.{wide_fill_per_cu, split_k_per_cu}` (`0..=64`, defaults `1`,
    `8`): the fp32 K-quant prefill GEMM's wide-tile grid floor and split-K aim,
    in workgroups per compute unit.
  - `gemm_proj.warp_min_m` (default `768`): fewest rows for `gemm_proj_warp`.
  - `gemv_kq_fma.{rows, min_wg_per_cu}` (`auto|4|8`, default `auto`; default
    `4`): the fp32 K-quant decode GEMV's rows per workgroup.
  - `gemv_id_sg.{rows, min_out, max_out}` (defaults `2`, `2048`, `8192`): the
    subgroup expert decode GEMV's own rows and band (see Breaking).
  - `gemv_f32.mo_tpo_log2` (`auto|0..8`, default `auto`): threads per output of
    `linear_f32_mo`.
  - `mmv_mw.fuse_quant` (default `false`) and `gemm.i8_coopmat_q8` (default
    `false`), replacing two `kernels.vulkan` switches (see Breaking).
  - `mmv_mrow.prefill_int8@<format>` (default `true` for all 13 formats): which
    formats an ordinary batched forward may run on the int8 multi-row GEMV.
  - Every default matches the prior behaviour on every device and table row.
- **Exposed the DeltaNet prefill kernel choice and the decode-attention and
  DeltaNet scan shapes as tuning parameters (`B-TUNABLE-KERNEL-SHAPES`, Slice
  3b)**:
  - `deltanet.prefill_mode` (`seq`, `chunked_split`, `chunked` or `serial`,
    default `seq`): the DeltaNet kernels a batched forward takes, each falling
    back down that list where its kernel cannot serve the shape, as before.
  - `deltanet_seq.ncol` (`2`), `attn_decode.dsw` (`32`) and `attn_decode.wg`
    (`64`) are reported as `fixed`: each has one build.
  - The defaults match the prior behaviour on every device and table row.
- **1-warp int8 `dp4a` `Q2_0` decode GEMV + MTP-verify twin (`mmv_mw.q2_warp`)
  and branchless `NW`/`NW2` + `ARM_NO_MIN` `native_mmv_mrow` optimization**:
  - Upgraded `native_mmv_mrow.comp` with branchless aligned `NW`/`NW2` loads in
    `FMT_Q2_0::wdec` and `ARM_NO_MIN` (skipping dead `sact` global loads and
    `- 0.0 * sa` math for the 6 symmetric `ARM_SINGLE_DP` formats: `Q8_0`,
    `Q4_0`, `Q5_0`, `IQ4_NL`, `IQ4_XS`, `Q2_0`), lifting Intel Xe1 `Q2_0`
    `native_mmv_mrow` baseline decode (`B17 tg128` 27.0 → 29.8 t/s, +10.4%;
    `B4 tg128` 13.7 → 14.9 t/s, +8.8%).
  - Added `native_mmv_q2_warp.comp` and its bit-identical MR=4 MTP-verify twin
    `native_mmv_q2_warp_mrow.comp` (gated by `mmv_mw.q2_warp` = `off` | `nr2` |
    `k16_nr1` | `k16_nr2`, default `off`, sharing one decode/verify choice
    predicate and `Q2_0` `in_f % 64 == 0 && w_base % 64 == 0` contract):
    branchless hoisted `NW`/`NW2` weight loads, on-the-fly SWAR 2-bit unpack
    into `dotPacked4x8EXT`, no `sact` binding, and zero-barrier subgroup
    reduction (`subgroupAdd` for 32-K-lane `nr2`,
    `subgroupClusteredAdd(..., 16)` for 2×16-K-lane `k16_nr1`/`k16_nr2`).
  - Built-in verified rows (3-round ABBAAB, `--config` empty, f16 KV, under
    `agent-lock perf`; `mmv_q2_warp_and_mrow_parity` PASS with Khronos
    validation on both GPUs):
    - `intel-xe-lp-anv-integrated-mmv-q2-warp` (`nr2` on integrated Intel Xe1
      under Mesa ANV 26.3.1): `Ternary-Bonsai-1.7B` `Q2_0_g64` `tg128` 29.8 →
      36.3 t/s (+21.9%, +34.4% vs 27.0 baseline, surpassing `llama.cpp` 35.12),
      `tg64@d4096` 18.1 → 20.6 t/s (+13.8%, surpassing `llama.cpp` 20.22);
      `Ternary-Bonsai-4B` `tg128` 14.9 → 16.8 t/s (+12.5%, +11.0% over
      `llama.cpp` 15.10); `Ternary-Bonsai-8B` `tg128` 8.8 → 9.3 t/s (+5.7%,
      +26.4% over `llama.cpp` 7.36); `Ternary-Bonsai-2.5-27B` `tg32` 2.4 → 2.5
      t/s (+4.2%, +33.0% over `llama.cpp` 1.88); 5-prompt greedy outputs
      identical to `off`.
    - `nvidia-mx550-mmv-q2-warp` (`k16_nr1` on NVIDIA MX550 driver 620.73.04):
      `Ternary-Bonsai-1.7B` `Q2_0_g64` `tg128` 106.7 → 122.4 t/s (+14.8%, +16.6%
      vs 105.0 baseline), `tg64@d2048` 83.4 → 93.8 t/s (+12.4%), `tg256@d2048`
      82.8 → 91.8 t/s (+10.8%).
- **Vulkan native FP4 (`E2M1`) cooperative-matrix capability probe and NVIDIA
  post-Turing `DeviceArch` bucketing**:
  - Added `ShaderOcpMicroscalingFeatures`
    (`VkPhysicalDeviceShaderOCPMicroscalingTypesFeaturesEXT`) to
    `crates/infr-vulkan/src/vkext.rs`, `CT_E2M1`
    (`VK_COMPONENT_TYPE_FLOAT4_E2M1_EXT = 1000672002`) and
    `select_coopmat_f4_shape` to `crates/infr-vulkan/src/caps.rs`, wired
    `Capabilities::f4_coopmat` across `infr-core`, `infr-cpu`, `infr-metal`, and
    `infr-vulkan` (enabling `VK_EXT_shader_ocp_microscaling_types` +
    `shaderFloat4` on `VkDevice` only when
    `has_coop_matrix && has_ocp_ext && post_ash.f4 && coopmat_f4.is_some()`),
    and surfaced `f4cm:y/n` in the Vulkan startup banner.
  - Separated NVIDIA post-Turing GPUs in `crates/infr-vulkan/src/caps.rs` and
    `crates/infr-vulkan/src/tuning/mod.rs` into `NvidiaAmpere`
    (GA100/102/104/106/107), `NvidiaAda` (AD102..AD107), and `NvidiaBlackwell`
    (GB100/GB20x) by PCI device ID range while keeping `!has_coopmat_ext` →
    `NvidiaPreTuring` (preserving MX550) and Turing (`warps_per_sm == 32` or
    Turing PCI IDs) → `NvidiaTuring`, so `table.toml` rows can target individual
    NVIDIA generations via `match.arch`.
- **Vulkan tuning parameters `mmv_mrow.wide_out_f_max` and
  `mmv_mrow.m16_wide_out_f_max`, default `65536`**: expose `MROW_BANDS`'s
  previously hardcoded `wide_out_f_max = 8192` ceilings separately for
  `MROW_BAND` (`m = 5..=8`, `mmv_mrow.wide_out_f_max`) and `MROW16_BAND`
  (`m = 9..=16`, `mmv_mrow.m16_wide_out_f_max`), so wide fused `gate+up`
  projections (`out_f = 12288` on `Bonsai-1.7B`/`Qwen3-1.7B`, `out_f = 13824` on
  `gemma-3-1b-it`) stay on `native_mmv_mrow` instead of falling onto 64×64
  `native_gemm_mmq` at short-turn `pp8`/`pp16`. Both default to `65536` on every
  device (they were `8192`), measured over 3-round ABBAAB (`8192` → `65536`,
  `--config` empty, f16 KV, under `agent-lock perf`; `infr tune check` PASS with
  0 greedy token misses on `gemma-3-1b-it` and `Qwen3-0.6B` on both GPUs):
  - `wide_out_f_max` wins on all four measured hardware classes: RX 7900 XTX
    `Qwen3-1.7B Q4_K_M` `pp8` 1,597.3 → 1,908.5 t/s (+19.5%); Ryzen 9 9950X3D
    Raphael iGPU `Qwen3-1.7B Q4_K_M` `pp8` 42.8 → 126.4 t/s (+195.3%) and
    `Ternary-Bonsai-1.7B Q2_0_g64` `pp8` 38.8 → 133.8 t/s (+244.8%); integrated
    Intel Xe1 under Mesa ANV 26.3.1: 15/15 wins across `pp8` and `pp16`,
    `Ternary-Bonsai-1.7B` `Q2_0_g64` `pp8` 47.33 → 95.20 t/s (+101.1%), `pp16`
    92.86 → 169.90 t/s (+83.0%), `pp8@8k` 25.37 → 34.79 t/s (+37.1%), `pp16@8k`
    49.91 → 66.49 t/s (+33.2%); `Ternary-Bonsai-4B` `Q2_0_g64` `pp8` 18.99 →
    37.31 t/s (+96.5%), `pp16` 37.26 → 69.99 t/s (+87.9%); `Qwen3-1.7B` `Q4_K_M`
    `pp8` 57.57 → 91.40 t/s (+58.8%), `pp16` 111.26 → 156.57 t/s (+40.7%),
    `pp8@8k` 28.23 → 34.40 t/s (+21.8%), `pp16@8k` 55.36 → 64.76 t/s (+17.0%);
    `gemma-3-1b-it` `Q4_K_M` `pp8` 108.96 → 139.15 t/s (+27.7%), `pp16` 220.40 →
    268.25 t/s (+21.7%), `pp8@8k` 61.00 → 69.54 t/s (+14.0%), `pp16@8k` 122.75 →
    136.02 t/s (+10.8%), `pp8@16k` 45.95 → 50.50 t/s (+9.9%); and NVIDIA MX550
    (driver 620.73.04), 5/5 wins on `pp8`: `Ternary-Bonsai-1.7B` `Q2_0_g64`
    `pp8` 203.26 → 366.06 t/s (+80.1%), `pp8@2k` 162.85 → 258.76 t/s (+58.9%);
    `gemma-3-1b-it` `Q4_K_M` `pp8` 329.02 → 504.77 t/s (+53.4%), `pp8@8k` 158.19
    → 188.35 t/s (+19.1%), `pp8@16k` 118.93 → 135.06 t/s (+13.6%).
  - `m16_wide_out_f_max` wins on three of the four: RX 7900 XTX
    `Qwen3-1.7B Q4_K_M` `pp16` 2,201.5 → 2,640.8 t/s (+20.0%; `pp16@32k` flat
    within spread 409.0 → 400.4 t/s), Raphael iGPU `pp16` 70.2 → 112.0 t/s
    (+59.5%) and Intel Xe1 (+21.7% to +87.9%). The row
    `nvidia-mx550-mrow-wide-out-f` keeps it at `8192` on the MX550, where
    `gemma-3-1b-it` regressed at `pp16` (514.05 → 427.58 t/s, -16.8%) and
    `pp16@8k` (282.56 → 260.51 t/s, -7.8%).
- **Opt-in `VK_NV_cooperative_matrix2` (`gemm_f8cm.coopmat2`) and
  `VK_NV_cooperative_vector` (`gemv.coopvec`) Vulkan kernels**:
  - Added `-DUSE_CM2` builds of `native_gemm_f8cm_q8_0.comp`
    (`native_gemm_f8cm_cm2_q8_0`, `native_gemm_f8cm_cm2_q8_0_n128`) using
    `GL_NV_cooperative_matrix2` (`coopMatPerElementNV`) to descale each 16×16
    accumulator fragment in-register by `srow[rowOff + row]` and `coopMatStore`
    full interior tiles directly to `c[]` (falling back to `tile16` with
    subgroup barriers only for partial tail tiles), gated behind
    `gemm_f8cm.coopmat2` (default `false`) and
    `caps.f8_coopmat() && caps.coopmat2 && gemm_f8cm.enabled`. On a device
    without coopmat2 or the fp8 coopmat tier the tuning report turns
    `gemm_f8cm.coopmat2` off with an `off:` note.
  - Added `native_gemv_f16_coopvec.comp` (`native_f16_coopvec` and `-DUSE_RES`
    twin `native_f16_coopvec_res`) using `GL_NV_cooperative_vector`
    (`coopVecMatMulNV`, `M = 16, K = 32`) for `m = 1` F16 decode GEMV (16
    outputs per invocation, 64-byte aligned resident-BDA weight addressing),
    gated behind `gemv.coopvec` (default `false`) and
    `caps.f16 && caps.coopvec_f16_f32` (the device must list the F16-input /
    F32-result combination and have `vulkanMemoryModel`; the startup banner
    shows it as `cvecf16:y/n`) plus
    `rows == 1 && in_f % 32 == 0 && out_f % 16 == 0` and 64-byte BDA alignment
    (unsupported shapes fall through cleanly to `linear_f16` / `linear_res`).
    Activations are rounded to f16 on the way in, so one past 65504 becomes inf.
  - Both kernels are compile-checked with `glslc --target-env=vulkan1.3`,
    validated with `spirv-val --target-env vulkan1.3`, and ready for testing on
    NVIDIA Ada/Blackwell hardware.
- **Opt-in next-gen Vulkan BF16 decode/mrow GEMV variants (`gemv.bf16_dot` and
  `gemv.subgroup_rotate`) and tuning-table migration for `gemm_bf16cm.enabled` /
  `gemm_f8cm.enabled`**:
  - Added `-DUSE_BF16_DOT` builds of `native_gemv_bf16.comp` (`native_bf16_dot`,
    `native_bf16_dot_res`, `native_mrow_bf16_dot`) using `GL_EXT_bfloat16`
    native `bf16vec4` BDA loads and `dot(bf16vec4, bf16vec4)` accumulating into
    `float`, gated behind `gemv.bf16_dot` (default `false`) and
    `caps.f16 && caps.bf16 && caps.bf16_dot`.
  - Added `-DUSE_SGROT` builds of `native_gemv_bf16.comp` (`native_bf16_sgrot`,
    `native_bf16_sgrot_res`, `native_mrow_bf16_sgrot`) replacing `subgroupAdd`
    with a width-agnostic `GL_KHR_shader_subgroup_rotate` (`subgroupRotate`)
    butterfly reduction over `gl_SubgroupSize` (8/16/32/64), gated behind
    `gemv.subgroup_rotate` (default `false`) and `caps.subgroup_rotate`
    (`gemv.bf16_dot` takes precedence when both are enabled).
  - Migrated `gemm_bf16cm.enabled` and `gemm_f8cm.enabled` into
    `crates/infr-vulkan/src/tuning/families.rs` and updated all tuning
    snapshots.
- **Vulkan `Q2_0` wide non-coopmat `dp4a` prefill MMQ GEMM (`FMT_Q2_0` in
  `native_gemm_mmq_wide.comp`)**: adds the 4 `native_gemm_mmq_wide_q2_0_*`
  (`128x64` / `128x128` × plain / `-DACT_LO`) SPIR-V builds for Bonsai ternary
  `Q2_0` (18-byte, 64-element blocks with borrow-free SWAR 2-bit unpack), wired
  into `mmq_wide_ok` (64-element weight offset alignment) and
  `Recorder::matmul_mmq_wide_at` / `matmul_mmq_wide_lo_at` so non-coopmat GPUs
  with `gemm.mmq_wide` enabled accelerate `Q2_0` prefill — including fused
  single-pass `-DACT_LO` when `gemm.mmq_lo` is on (eliminating the two-pass
  `native_gemm_mmq_q2_0` + `add_scaled` path; 100% bitwise plain parity with
  64×64 `native_gemm_mmq_q2_0` and `<= 8.57e-8` `-DACT_LO` f64 decomposition
  error across all 20 builds on both GPUs). Three-round ABBAAB (`gemm.mmq_wide`
  `off` → `128x64`, `--config` empty, f16 KV, under `agent-lock perf`): NVIDIA
  MX550 (driver 620.73.04) `Ternary-Bonsai-1.7B` `Q2_0_g64` `pp512` (`r=3`)
  911.11 → 1,318.80 t/s (+44.7%), `load@2k` (`r=1`) 757.34 → 1,032.94 t/s
  (+36.4%); Intel Xe1 (Mesa ANV 26.3.1, `gemm.mmq_lo = true`)
  `Ternary-Bonsai-1.7B` `Q2_0_g64` `pp512` (`r=3`) 226.66 → 407.12 t/s (+79.6%),
  `load@8k` (`r=1`) 143.34 → 199.21 t/s (+39.0%), `Ternary-Bonsai-4B` `Q2_0_g64`
  `pp512` (`r=2`) 89.03 → 162.79 t/s (+82.9%), `Ternary-Bonsai-8B` `Q2_0_g64`
  `pp512` (`r=1`) 49.77 → 91.38 t/s (+83.6%), `Ternary-Bonsai-2.5-27B`
  `Q2_0_g64` `pp128` (`r=1`) 14.43 → 26.79 t/s (+85.7%), `pp512` (`r=1`) 14.42 →
  26.28 t/s (+82.3%).
- **Next-gen Vulkan hardware capability probes (`infr_core::Capabilities` +
  `infr-vulkan` `vkext.rs` / `lib.rs`)**: probes and enables on `VkDevice` when
  supported (never chaining unrecognized structs) `shaderBFloat16DotProduct`
  (`Capabilities::bf16_dot`), `VK_NV_cooperative_matrix2`
  (`Capabilities::coopmat2`, gated by `check_coopmat2_support` and
  `has_coop_matrix`), `VK_NV_cooperative_vector` (`Capabilities::coopvec`,
  enabling `cooperativeVector` only), and `VK_KHR_shader_subgroup_rotate`
  (`Capabilities::subgroup_rotate`, enabling `shaderSubgroupRotate` only).
  Surfaces all four in the Vulkan startup banner (`bf16dot:y/n`, `cm2:y/n`,
  `cvec:y/n`, `sgrot:y/n`).
- **Vulkan `Q3_K` and `Q2_K` int8 cooperative-matrix prefill GEMM (`FMT_Q3K`,
  `FMT_Q2K` in `kq_stage.glsl` / `native_gemm_i8cm_kq.comp`)**: adds the 8
  `native_gemm_i8cm_{q3k,q2k}_{l,m}{,_gfx12}` SPIR-V builds (`Q3_K` 110-byte
  2-byte-aligned symmetric 256-element superblocks with 6-bit per-16-element
  scales via `read8` + `join8` + `arena_word4`; `Q2_K` 84-byte word-aligned
  asymmetric 256-element superblocks with 4-bit per-16-element scales/mins and
  exact SWAR per-16-element int8 activation sums in `Asum`), wired into
  `i8cm_kq_choice` (256-element alignment) and `Recorder::matmul_i8cm_kq` (RX
  7900 XTX, AMD Windows 2.0.353, 3-round ABBAAB on `unsloth/Qwen3-1.7B-GGUF`:
  `Q3_K_M` `pp512@d0` 6,831.3 → 10,506.8 t/s, +53.8%, `pp512@16k` 2,381.0 →
  2,707.9 t/s, +13.7%; `Q2_K` `pp512@d0` 6,781.6 → 9,605.1 t/s, +41.6%,
  `pp512@16k` 2,385.2 → 2,668.2 t/s, +11.9%; both greedy identical).
- **Vulkan `IQ4_NL` and `IQ4_XS` int8 cooperative-matrix prefill GEMM
  (`FMT_IQ4_NL`, `FMT_IQ4_XS` in `kq_stage.glsl` / `native_gemm_i8cm_kq.comp`)
  and `mmv_mw.decode_int8@iq4_xs` (default `true`)**: adds the 8
  `native_gemm_i8cm_{iq4_nl,iq4_xs}_{l,m}{,_gfx12}` SPIR-V builds using the
  byte-packed signed int8 LUT `KV_IQ4NL_W` (`IQ4_NL` 18-byte 2-byte-aligned
  32-element blocks via `read8` + `join8` + `half16`; `IQ4_XS` 136-byte
  word-aligned 256-element superblocks with 6-bit per-sub-block scales), wired
  into `i8cm_kq_choice` (32-element alignment for `IQ4_NL`, 256-element for
  `IQ4_XS`) and `Recorder::matmul_i8cm_kq`; also adds the fused-residual decode
  builds (`native_mmv_mrow_iq4xs_{m4,o4_m4}_res`) and promotes `iq4_xs` into
  `mmv_mw.decode_int8` (all 13 formats on by default) so `IQ4_XS` decode and
  MTP-verify share the unified int8 `native_mmv_mrow` path (RX 7900 XTX, AMD
  Windows 2.0.353, 3-round ABBAAB on `unsloth/Qwen3-1.7B-GGUF`: `IQ4_NL`
  `pp512@d0` 6,942.7 → 11,044.8 t/s, +59.1%, `pp512@16k` 2,394.3 → 2,740.1 t/s,
  +14.4%; `IQ4_XS` `pp512@d0` 6,899.7 → 11,024.4 t/s, +59.8%, `pp512@16k`
  2,401.0 → 2,742.0 t/s, +14.2%, `tg128@d0` 272.4 → 359.2 t/s, +31.8%,
  `tg64@16k` 172.3 → 203.1 t/s, +17.9%; `IQ4_XS` greedy identical).
- **Vulkan `Q8_0`, `Q4_0`, and `Q4_1` int8 cooperative-matrix prefill GEMM
  (`FMT_Q8_0`, `FMT_Q4_0`, `FMT_Q4_1` in `kq_stage.glsl` /
  `native_gemm_i8cm_kq.comp`)**: adds the 12
  `native_gemm_i8cm_{q8_0,q4_0,q4_1}_{l,m}{,_gfx12}` SPIR-V builds (`Q8_0`
  34-byte and `Q4_0` 18-byte symmetric 2-byte-aligned blocks via `read8` +
  `join8` + `half16`, with carry-free SWAR `(q - 8)` for `Q4_0`; `Q4_1` 20-byte
  word-aligned asymmetric blocks with `+m` in `Bmin`); wired into
  `i8cm_kq_choice` (32-element block alignment with `_l` fallback on odd
  64-multiples of `k`) and `Recorder::matmul_i8cm_kq` (RX 7900 XTX, AMD Windows
  2.0.353, 3-round ABBAAB on `unsloth/Qwen3-1.7B-GGUF`: `Q8_0` `pp512@d0`
  7,364.1 → 12,352.3 t/s, +67.7%, `pp512@16k` 2,436.7 → 2,801.5 t/s, +15.0%;
  `Q4_0` `pp512@d0` 7,199.8 → 11,883.9 t/s, +65.1%, `pp512@16k` 2,429.7 →
  2,783.9 t/s, +14.6%; `Q4_1` `pp512@d0` 6,360.4 → 11,285.9 t/s, +77.4%,
  `pp512@16k` 2,308.4 → 2,760.7 t/s, +19.6%).
- **Verified integrated AMD RDNA2 (AMD Windows) short-turn Vulkan tuning rows
  (`amd-proprietary-rdna2-integrated-mrow-int8-small` and
  `amd-proprietary-rdna2-integrated-attn-depth-short`)**: enables
  `mmv_mrow.min_elems = 0`, `mmv_mrow.min_m = 2`, `attn_mrows.min_rows = 4`,
  `attn_mrows.min_kv = 2048`, `attn_flash.min_kv_deep = 1024`, and
  `attn_nc_fa.gqa_heads = 2` for integrated AMD RDNA2 GPUs under
  `AMD_PROPRIETARY` (Ryzen 9 9950X3D iGPU, Raphael, 2 CUs, 64 GB DDR5-6000, AMD
  Windows driver `2.0.353`, 3-round ABBAAB on `unsloth/Qwen3-1.7B-GGUF:Q4_K_M`):
  `mrow-int8-small` improves `pp2@d0` 11.59 → 73.14 t/s (+531%), `pp4@d0` 35.70
  → 103.21 t/s (+189%), and `pp8@d0` 23.86 → 42.77 t/s (+79%);
  `attn-depth-short` on top of `mrow-int8-small` improves `pp4@d4096` 31.80 →
  47.20 t/s (+48.4%).
- **Programmatic Vulkan tuning-table audit (`infr tune audit` and
  `infr_vulkan::tuning::audit_builtin_table`)**: adds `TableAudit`,
  `RedundantDefault`, `DefaultAuditCandidate`, and `audit_builtin_table()` in
  `infr-vulkan` to check `table.toml` against the built-in device fixtures for
  (1) redundant row entries whose removal leaves every matching device with the
  same resolved value (enforced to be empty in unit tests while preserving
  legitimate overrides of broader rows), and (2) non-default `(param, value)`
  pairs set by two or more rows (ignoring per-card measured facts like
  `device.llc_bytes`) with cross-tier integrated + discrete span detection.
  Exposed offline via `infr tune audit` (no GPU required).
- **Vulkan tuning parameter `submit.ubatch_rows` (`16..=4096`) and Intel Xe1 row
  (`intel-xe-lp-anv-integrated-submit-ubatch-rows`)**: exposes the backend's
  default prefill chunk height through `crates/infr-vulkan/src/tuning/` via
  `Capabilities::default_ubatch` (conservatively merged across multi-GPU ranks
  in `multi::merge_conservative`; explicit `device.ubatch` / `INFR_UBATCH` /
  `--ubatch` and adaptive VRAM placement clamps still apply on top). Generic
  defaults keep `1024` on discrete GPUs and
  `infr_core::integrated_ubatch_rows(compute_units)` (`128` at `<= 2` CU or
  unknown) on integrated GPUs. Verified row
  `intel-xe-lp-anv-integrated-submit-ubatch-rows` sets `256` on integrated Intel
  Xe1 under Mesa ANV (3 alternated rounds, round 2 flipped, `--config <empty>`,
  `u=128` → `u=256`): `Qwen3-0.6B-Q4_K_M` `pp512` 802.2 → 928.8 t/s (+15.8%),
  `pp8192` 261.3 → 274.2 t/s (+4.9%); `Qwen3-1.7B-Q4_K_M` `pp512` 353.1 → 364.2
  t/s (+3.1%), `pp4096` 248.4 → 256.1 t/s (+3.1%); `gemma-3-1b-it-Q4_K_M`
  `pp512` 606.2 → 679.5 t/s (+12.1%), `pp8192` 481.1 → 573.4 t/s (+19.2%).
- **Wide non-coopmat `dp4a` prefill MMQ GEMM (`native_gemm_mmq_wide.comp`,
  tuning parameters `gemm.mmq_wide` and `gemm.mmq_wide_min_m`)**: adds 16
  register-cached, bank-conflict-free, resident-BDA SPIR-V builds (`Q4_K`,
  `Q6_K`, `Q5_0`, `Q8_0` × `128x64` / `128x128` × plain / `-DACT_LO`, using
  non-saturating `dotPacked4x8EXT`, transposed `Bs[16 * BN]`, `uvec4` activation
  streaming, and 100% bitwise parity with the 64×64 MMQ kernels across all 16
  builds). Enabled at `128x64` (`gemm.mmq_wide_min_m = 65`) via verified rows on
  NVIDIA MX550 (`nvidia-mx550-gemm-mmq-wide`) and integrated Intel Xe1 under
  Mesa ANV (`intel-xe-lp-anv-integrated-gemm-mmq-wide`). Three alternated rounds
  each (`off` → `128x64`): MX550 `Qwen3-0.6B` `pp128` 1,480.2 → 2,882.2 t/s
  (+94.7%), `pp512` 1,393.0 → 2,730.9 t/s (+96.0%, surpassing `llama.cpp`'s
  2,634 t/s), `pp4096` 547.4 → 599.7 t/s (+9.6%), `gemma-3-1b-it` `pp512`
  1,025.1 → 1,945.5 t/s (+89.8%, surpassing `llama.cpp`'s 1,865 t/s), `pp8192`
  (`INFR_SUBMIT_DISPATCHES=128`) 924.8 → 1,228.7 t/s (+32.9%); Intel Xe1
  (`gemm.mmq_lo = true`) `Qwen3-0.6B` `pp128` 878.6 → 895.5 t/s (+1.9%), `pp512`
  789.8 → 802.9 t/s (+1.7%), `pp8192` 259.7 → 260.9 t/s (+0.5%), `Qwen3-1.7B`
  `pp512` 304.4 → 352.9 t/s (+15.9%), `pp4096` 223.0 → 248.3 t/s (+11.3%),
  `gemma-3-1b-it` `pp512` 576.1 → 603.0 t/s (+4.7%), `pp8192` 461.7 → 480.9 t/s
  (+4.2%); `infr tune check` passes every configuration and greedy check on both
  GPUs (4/4 runs, 0 token misses).
- **Vulkan 1-warp fp32 K-quant decode GEMV (`native_gemv_kq_warp.comp`,
  `native_gemv_kq_warp_mrow.comp`, tuning parameters `gemv.kq_warp` and
  `gemv.kq_warp_rows`)**: adds a 32-lane, zero-barrier (at 1 subgroup per
  workgroup, with SIMD8/SIMD16 fallback), low-register fp32 `Q4_K`/`Q6_K` decode
  GEMV (with hoisted multi-row weight loads, branchless `NW2` `Q6_K` loads, and
  explicit `fma()` under `precise`) and its bit-identical multi-row MTP-verify
  twin (`NR` ∈ {2, 4}, default 2), enabled via verified rows on NVIDIA MX550
  (`nvidia-mx550-gemv-kq-warp`) and integrated Intel Xe1 under Mesa ANV
  (`intel-xe-lp-anv-integrated-gemv-kq-warp`). Three alternated rounds each
  (`gemv.kq_warp` false → true): MX550 `Qwen3-0.6B` `tg128` 107.5 → 131.8 t/s
  (+22.6%), `tg64@d4096` 69.2 → 78.7 t/s (+13.8%), `gemma-3-1b-it` `tg128` 76.8
  → 81.8 t/s (+6.6%), `tg64@d4096` 73.3 → 77.6 t/s (+5.8%), `tg256@d8192` 71.7 →
  75.8 t/s (+5.7%); Intel Xe1 `Qwen3-0.6B` `tg128` 35.0 → 43.5 t/s (+24.3%),
  `tg64@d4096` 19.4 → 22.5 t/s (+15.6%), `tg256@d8192` 13.2 → 14.8 t/s (+12.1%),
  `Qwen3-1.7B` `tg128` 15.3 → 16.6 t/s (+8.5%), `tg64@d4096` 11.3 → 12.1 t/s
  (+7.4%), `gemma-3-1b-it` `tg128` 20.3 → 21.2 t/s (+4.4%); `infr tune check`
  passes every configuration and greedy check on both GPUs (0 token misses).
- **Vulkan `Q2_0` int8 cooperative-matrix prefill GEMM (`FMT_Q2_0` in
  `kq_stage.glsl` / `native_gemm_i8cm_kq.comp`)**: adds the 4
  `native_gemm_i8cm_q2_0_{l,m}{,_gfx12}` SPIR-V builds using 2-byte-aligned word
  loads (`arena_word` + `half16`) for 18-byte 64-element Bonsai ternary blocks,
  carry-free SWAR `(q - 1)` signed int8 unpack, and symmetric (no-`Asum`/`Bmin`)
  scale accumulation; wired into `i8cm_kq_choice` (64-element block alignment
  with `_l` fallback on odd 64-multiples of `k`) and `Recorder::matmul_i8cm_kq`
  (RX 7900 XTX, AMD Windows, 3-round ABBAAB: Bonsai 1.7B `pp512@d0` 6,661.2 →
  12,424.5 t/s, +87%, `pp512@16k` 2,341.3 → 2,802.2 t/s, +20%; Bonsai 8B
  `pp512@d0` 1,954.4 → 3,431.7 t/s, +76%, `pp512@16k` 797.1 → 997.5 t/s, +25%;
  Bonsai 2.5-27B `pp512@d0` 556.7 → 966.2 t/s, +74%, `pp512@16k` 463.5 → 729.8
  t/s, +57%; greedy output identical).
- **Vulkan `Q2_0` int8 `dp4a` decode & multi-row GEMV (`FMT_Q2_0` in
  `native_mmv_mrow.comp`, tuning qualifier `mmv_mw.decode_int8@q2_0`)**: adds
  the 7 `native_mmv_mrow_q2_0*` SPIR-V builds (`base`, `_m4`, `_o4`, `_o4_m4`,
  `_m4_res`, `_o4_m4_res`, `_m16`) using unaligned `ru32u` loads for the 18-byte
  64-element Bonsai ternary blocks and borrow-free SWAR `(q - 1)` int8 unpack
  into `dp4a`, wired into `mmv_mrow` / `mmv_mw_choice` with
  `mmv_mw.decode_int8@q2_0` enabled by default on devices with packed int8 dot
  (RX 7900 XTX, AMD Windows, 3-round ABBAAB: Bonsai 1.7B `tg128` 365.6 → 575.9
  t/s, +58%, `tg64@16k` 205.6 → 257.6 t/s, +25%; Bonsai 8B `tg128` 99.0 → 239.0
  t/s, +141%, `tg64@16k` 76.1 → 138.6 t/s, +82%; Bonsai 2.5-27B `tg128` 27.9 →
  69.6 t/s, +150%; greedy output identical).
- **GQA-folded coopmat flash prefill (`attn_flash_own_fold{,_bm32,_bm16}`,
  tuning parameter `attn_flash.gqa_fold`)**: on flash-admitted small-m GQA
  prefill calls at depth (`rows * nkv >= 64` per `FLASH_MIN_HEAD_ROWS`,
  `rows < 64`, `kv_len >= 8192`, bound f16 `hd == 128` with warp enabled), folds
  the `g = nh/nkv` query heads of each KV head into consecutive tile rows so a
  handful of tokens fill a 16-, 32- or 64-row tile, raises the split-K count up
  to 32 (`FLASH_FOLD_MAX_SPLITS`) to refill the shrunken grid across the
  device's compute units, and sizes the `flash_po` / `flash_pm` / `flash_pl`
  partials scratch for the resolved split count. Shapes below
  `FLASH_MIN_HEAD_ROWS` stay on `attn_partial`. Takes precedence over
  `attn_flash.sg_rows` and `attn_flash.row_own` where the fold activates while
  keeping unfolded prefill on those builds; also wires `bm16` selection into
  `flash_bm` for small (`n <= 16`) `attn_flash_own` prefills. Enabled by default
  for discrete AMD RDNA3 under AMD Windows via
  **`amd-proprietary-rdna3-flash-gqa-fold`** (RX 7900 XTX, driver `2.0.353`,
  3-round ABBAAB medians over `attn_flash_sg`: Qwen3-0.6B pp8/pp16@d16k 219.3 →
  658.8 / 414.6 → 712.9 t/s, +200.4% / +72.0%; pp8/pp16@d32k 115.5 → 418.3 /
  229.2 → 418.7, +262.2% / +82.7%; Qwen3-1.7B pp8/pp16@d16k 198.9 → 550.8 /
  381.1 → 687.9, +176.9% / +80.5%; pp8/pp16@d32k 109.3 → 373.8 / 213.2 → 402.6,
  +242.0% / +88.8%; Qwen3-8B pp8/pp16@d32k 67.7 → 131.7 / 132.2 → 206.9, +94.5%
  / +56.5%; pp32000 910.9 → 912.0, +0.1%; Qwen3-30B-A3B pp16@d16k 170.3 → 234.3,
  +37.6%).
- **Subgroup-owned coopmat flash prefill (`attn_flash_sg`, tuning parameter
  `attn_flash.sg_rows`)** and shared softmax include
  **`attn_flash_softmax.glsl`**: each of a workgroup's four subgroups owns 16
  query rows outright (O in loop-carried accumulators, a 4 KB per-subgroup S/P
  slab, 16 KB shared memory, no workgroup barrier in the key loop). Takes
  precedence over `attn_flash.row_own` and `attn_flash_warp` on the bound f16
  `hd == 128` path when enabled; devices without compute subgroup shuffle and
  vote keep it off and note why in the tuning report. All coopmat flash prefill
  kernels (`attn_flash`, `attn_flash_partial`, `attn_flash_warp`,
  `attn_flash_own`, `attn_flash_reg`, `attn_flash_sg`, `attn_flash_combine`) now
  share `attn_flash_softmax.glsl`, with `precise float fs_s` (`NoContraction`)
  so compilers do not contract `raw * scale - fs_rmax` differently between
  register-held and shared-memory scores; `attn_flash_sg_matches_warp_bitwise`
  verifies bit identity against `attn_flash_warp`, `attn_flash_warp_bm32` and
  `attn_flash_own`. Enabled by default via two built-in rows:
  - `radv-rdna4-flash-sg-rows` (AMD RDNA4 under RADV, RX 9060 XT Mesa 25.3.5,
    `attn_flash_warp_bm32` → `attn_flash_sg`, 3-round means): Qwen3-1.7B Q4_K_M
    pp512 6160.2 → 6388.0 t/s at d0 (+3.7%), 3958.7 → 5562.7 at d8192 (+40.5%),
    1531.9 → 2214.3 at d32768 (+44.5%); Qwen3-8B Q4_K_M pp512 1894.4 → 1921.1 at
    d0 (+1.4%), 1128.1 → 1451.3 at d8192 (+28.7%), 530.8 → 775.3 at d32768
    (+46.0%).
  - `amd-proprietary-rdna3-flash-sg-rows` (discrete AMD RDNA3 under AMD Windows
    driver 2.0.353, RX 7900 XTX, `attn_flash_own_bm32` → `attn_flash_sg`,
    3-round ABBAAB means): Qwen3-1.7B Q4_K_M pp512 11176.71 → 10681.30 t/s at d0
    (-4.4% shallow trade-off), 2346.64 → 2733.86 at d16384 (+16.5%), 1288.10 →
    1521.10 at d32768 (+18.1%), pp8@d32768 108.42 → 111.88 (+3.2%), pp16@d32768
    212.87 → 212.62 (-0.1%); Qwen3-8B Q6_K pp512 2710.82 → 2701.02 at d0
    (-0.4%), 835.84 → 919.09 at d16384 (+10.0%), 500.29 → 541.98 at d32768
    (+8.3%), pp32000 888.49 → 913.75 (+2.8%), pp8@d32768 53.36 → 67.60 (+26.7%),
    pp16@d32768 105.44 → 132.10 (+25.3%); per-op Qwen3-1.7B pp512@d32768 flash
    time 12.9 → 10.7 ms/dispatch (361.4 → 299.3 ms over 28, -17.2%).
- **`infr_vulkan::VulkanBackend::promote_moe_layer`** moves one paged MoE
  layer's expert banks into resident `Weights` buffers and aliases the layer's
  placeholder bindings to them, so the resident `MoeFfn` arm runs for a layer
  the pager had been serving. It is atomic with respect to the pager: every bank
  is allocated and filled before any alias is installed or registration removed,
  so a refused allocation leaves the layer registered and paged exactly as
  before. A promoted run is bit-identical to a resident one, and decode replay
  is refused once any alias exists (a recording bakes the bound handles, which
  do not move). A paged MoE run promotes layers through it when VRAM frees (see
  Fixed).
- **Ladder-valued tuning parameters**: a parameter may now be `auto` (its
  built-in ladder), a fixed number, or a ladder written
  `value@threshold;value@threshold;…` (a threshold is a multiple of the
  parameter's unit, up to three decimals; the first threshold is 0 and they
  ascend). A ladder is a string value, so a tuning-table row, the tuning file,
  config, `INFR_TUNE` and `--set` carry it, it parses to one canonical spelling,
  and the tuning hash covers that spelling. The generic mechanism is
  `tuning::ladder` (`Schedule`, `Ty::Schedule`), documented in `docs/config.md`
  ("Ladder values") and `docs/plan/10-tunable-kernels.md` §3.7.
  `attn_split.decode_gqa_heads` is the first adopter (below).
- **Tuning parameter `device.llc_bytes`: the GPU's last-level cache size**, in
  bytes (0 = not known), for the Vulkan choices that size their work by it (plan
  26; S2's decode grouping below reads it). A setting
  (`INFR_TUNE=device.llc_bytes=<bytes>`) wins; else a device row with the card's
  published figure, under the AMD Windows driver and RADV: the RX 7900 XTX's 96
  MiB and the RX 9060 XT's 32 MiB (`amd-proprietary-rx7900xtx-llc`,
  `radv-rx7900xtx-llc`, `amd-proprietary-rx9060xt-llc`, `radv-rx9060xt-llc`);
  else a measurement: a read-bandwidth sweep over buffers from 64 KiB to 1 GiB,
  which takes the size where the rate falls halfway from the last cache level's
  to the memory's. A setting or row resolves at device open; the measurement is
  settled the first time the figure is read (`VulkanBackend::llc`, new), so an
  open never sweeps, and, when the sweep found a positive drop and read up to
  its fixed size limits (not cut short by the memory free at the time), is kept
  beside the pipeline cache (`vk-llc-<vendor>-<device>-<name-hash>.bin` in the
  infr cache directory; delete it to measure again;
  `kernels.vulkan.pipeline_cache_disk = false` turns it off too). With the rows
  bypassed, under the AMD Windows driver, it found 98.7 to 100.5 MiB on the RX
  7900 XTX over five runs (about 3,330 GB/s in cache and 845 GB/s from memory,
  0.08 to 0.47 s a sweep) and 0.33 to 0.41 MiB on the Raphael iGPU over six (192
  and 63 GB/s, about 1 s). `infr tune show` settles the figure, measuring it if
  needed (`VulkanBackend::tuning_report_measured`, new), and prints it with its
  source. The tuning hash leaves a measured figure out, so it changes only on
  the devices whose rows give the figure (the RX 7900 XTX and RX 9060 XT).
- **`infr devices` prints each device's last-level cache figure** and where it
  came from (a setting, a row or the kept measurement), without opening the
  device; a device with none reads `not measured yet`.

- **Tuning parameter `attn_split.decode_gqa_heads` (`1`, `2`, `4`, `auto` or a
  ladder)**: one Vulkan decode split-K attention workgroup takes that many query
  heads of one KV head (the new `attn_decode_g2` and `attn_decode_g4` builds,
  and their replay twins), so each K and V row it loads serves them all instead
  of being loaded once per query head. Head dim 128 without a sliding window;
  the output is bit-identical to 1. Default 2 on every device, a cross-tier win
  measured on discrete AMD RDNA3, integrated AMD RDNA2, integrated Intel Xe1 and
  the NVIDIA MX550. `auto` is the cache-aware ladder `1@0;2@1;4@4` over a
  layer's K and V bytes together against `device.llc_bytes`: one query head a
  workgroup while the K/V fits the cache, two from one cache's worth, four from
  four; a 2:1 head ratio clamps the top step to 2, and an unknown cache figure
  keeps 1. A row, the tuning file, config, `INFR_TUNE` or `--set` can force 1, 2
  or 4, or carry its own ladder. A record-once decode tape keeps its group
  decisions and is recorded again when the live depth moves a layer into another
  ladder band, so the choice follows the live count. On the RX 7900 XTX,
  Qwen3-8B Q6_K tg64 at depth 32768 goes from 47.4 to 58.9 t/s (`attn_decode`
  353 to 234 µs a layer; +24.3%), level at depth 8192 and within 1% at depth 0;
  Qwen3-1.7B is level at depth and about 1% slower at depth 0. On the Raphael
  integrated GPU Qwen3-1.7B at depth 8192 goes from 11.5 to 12.3 t/s (+7.0%). On
  an Intel Xe1 GPU under Mesa ANV, Qwen3-0.6B Q4_K_M tg64 goes from 3.6 to 5.1
  t/s at depth 32768 and from 8.2 to 9.1 at depth 16384, and Qwen3-1.7B from 6.6
  to 7.1 at depth 16384; the cost is shallow: 2.7% (Qwen3-0.6B) and 1.9%
  (Qwen3-1.7B) slower at depth 0, 1.7% at depth 4096. On the MX550, Qwen3-0.6B
  goes from 67.1 to 69.4 t/s at depth 4096, the deepest that card holds, and is
  1.1% slower at depth 0 (`docs/perf/vulkan-long-context.md`).
  `Recorder::attn_split_replay_gqa_heads` gives the heads per workgroup a replay
  pass takes.
- **`infr bench --workload text` and `--workload text:FILE`**: prefill, and fill
  the depth, from real text, and decode the model's own greedy tokens, as a real
  session does, for MoE figures that route like real use. `text` is a built-in
  text, the GPU tolerance gate's frozen deep-context prompt
  (`crates/infr-llama/tests/fixtures/deep_context.txt`, infr's own docs and
  code, embedded as `infr_llama::BENCH_TEXT_BUILTIN`). A text shorter than the
  run feeds is refused with its token count, never repeated. In the library:
  `infr_llama::BenchWorkload` and `SeamModel::bench_text`.
- **Tuning parameter `gemm.kq_fma_split_k`**: whether the Vulkan fp32 K-quant
  prefill GEMM (`gemm.kq_fma`) may split its k range across workgroups. Default:
  on for every device, so nothing changes unless it is set. Off, every shape
  runs one slice, which changes the last bits. On the NVIDIA MX550 with
  Qwen3-0.6B, one slice measured about 8% faster at pp512, took longer to reach
  the card's slow mode at pp2048 (B-MX550-SLOW-MODE), and kept every
  `infr tune check` row passing (`docs/config.md`).
- **The precision report** (`docs/gpu-tolerance.md`, "The precision report"):
  for every Vulkan run the tolerance gate scores, which data type each phase's
  Linear and attention dispatches computed in (F32, F16 operand, BF16 operand,
  Int8 with its activation quantizer, FP8), the KV cache formats read and
  written, the phase's effective class (the coarsest it ran) and whether its
  Linears mixed classes. The Vulkan backend marks each dispatch where it chooses
  the kernel, with its data type or as doing no arithmetic, and reports a
  dispatch carrying neither as untagged rather than as one without arithmetic.
  Each kernel of arithmetic declares its full precision
  (`infr_core::precision::Precision`: what its activations were rounded to, with
  the int8 quantizer's block, variant, scale type and rounding; what its weights
  became, and for an int8 kernel where it takes the activation sum a weight's
  minimum multiplies (`MinSum`, a declaration of the kernel whatever format it
  runs on: every int8 kernel over a 32-block quantizer declares the quantizer's
  stored block sum, which changes a term only on a format with a minimum per
  32-element block, Q4_K, Q5_K, Q4_1 and Q5_1; the row quantizer's GEMM declares
  none); its accumulator; attention's Q, its K and V reads, whether it stores
  scores or probabilities in f16, whether it scales Q and rounds it to f16 again
  before the product (`q_scaled`) and the keys per block of its online softmax
  (`kv_tile`)), each dispatch that only rounds what it writes declares that
  rounding (`Rounds`: a quantize, an f16 store, a KV store or dequantize), and
  every tag carries its graph (`precision::graph_id`), the op index in it and,
  in a routed-expert FFN, the part of the op (`Part`). A RoPE that writes the
  f16 KV cache itself is filed as the `WriteKv` it absorbed, so every KV store
  in the graph has a tag. `infr_core::precision::classify` names the ops the
  report files. The report keeps each op's precisions by graph and index
  (`PhaseMath::ops`), an op whose kernels declared two precisions in one run as
  a conflict, and a dispatch whose declared precision disagrees with what wrote
  the buffers it read as inconsistent (an int8 GEMM declared with another
  quantizer than wrote its input, say); `infr tune check` adds both to its line
  and its `--json`. Metal records none (`precision` stays `None` on a Metal
  run). New: `infr_core::precision`, `VulkanBackend::record_precision` and
  `VulkanBackend::precision`, and `Backend::op_phase` (a provided method, a
  no-op by default), which the runner calls before the batched prefill and
  before the per-token forwards. The gate logs each run's report, and
  `infr tune check` prints a `precision` line per phase under each configuration
  and adds a `precision` object per configuration to `--json`. Report only: no
  bound, row or verdict changes.

- **`infr_core::emulate`: the GPU's declared roundings on the host** (plan 23
  S3a): `round` (to f16 or bf16, ties to even), `f16_ceil` and `f16_read_ceil`,
  and `quantize`, each GPU int8 activation quantizer bit for bit — the 32-block
  plain build (`quant_q8.comp`) with its f16 or, for the fused GEMV, f32 scale,
  the outlier build (`-DHI`), the two-code build (`-DLO`) and the row build
  (`quant_q8_row.comp`) — returning the codes, scales and sums each writes and
  each block's f32 sum before it is stored (`Quantized`, with `min_sum`: the
  block sum a min term reads, outlier remainder and second codes included), and
  refusing a quantizer no kernel runs (`Unsupported`). The Vulkan recorder's
  `QUANT_Q8_HI_RATIO` and `QUANT_Q8_LO_DIV` now take their values from
  `emulate::HI_RATIO` and `emulate::LO_DIV`. The emulated CPU reference (below)
  applies it.

- **An emulated CPU reference** (plan 23 S3b): the CPU reference computing what
  a GPU run declared it computed, op by op. `infr_cpu::emulation::Emulation` is
  built from a Vulkan run's precision report (`Emulation::from_report`), which
  it refuses whole for an op that declared two precisions in one run (a 32-row
  prefill's short last chunk), a dispatch inconsistent with its inputs, an
  untagged kernel, or a precision it does not reproduce (FP8 activations or
  weights, a weight rounding on a routed-expert FFN's parts). It rounds a
  Linear's activations to f16 or bf16 or through the GPU's int8 quantizer
  (decoded as its consumers read it), its weights to the operand a kernel stages
  them as, a routed-expert FFN's router, gate/up and down inputs each as
  declared, a min-carrying weight's (Q4_K, Q5_K, Q4_1, Q5_1) term against the
  quantizer's stored block sum where the kernel reads it (`MinSum::Stored`), and
  a KV store's source before the cache's quantizer, and an attention op's Q, K,
  V, scores and probabilities (below). New:
  `infr_cpu::CpuBackend::reference_emulating`,
  `infr_llama::SeamModel::forced_logits_emulated` and
  `infr_llama::seam::GraphShape`, the backend choices (`combined_gu`, the
  prefill chunk height) a GPU run's graphs were built with, which the emulated
  run builds the same way; it refuses a graph, op or part of an op the report
  did not file. New `infr_cpu::kvquant::quantize_q8_0_row`, the CPU backend's
  Q8_0 KV store, computes what the GPU's `store_q8.comp` does (held to it byte
  for byte by the ignored `quant_kv_parity` test).

- **The emulated CPU reference rounds attention** (plan 23 S3c2):
  `infr_cpu::emulation::AttnEmu` and `Emulation::attention` /
  `Emulation::with_attention`. Q is rounded to f16 as every kernel but MLA's
  reads it; K and V to f16 where a kernel reads them `F16Inline` or from an f16
  scratch the op wrote (an op whose K and V are in different formats and wrote
  one is refused, since the report does not say which side it holds). The
  three-pass cooperative-matrix attention (`attn_qk`, `attn_softmax`, `attn_pv`)
  scales Q and rounds it to f16 again, rounds the scores to f16 and the
  normalised probabilities to f16; the flash kernels run an online softmax over
  `kv_tile` keys, rounding each probability to f16 against its block's running
  max while the row sum stays over the unrounded ones. A declaration that rounds
  nothing else is the reference's own arithmetic bit for bit. MLA accepts only
  an all-f32 declaration. Scores or probabilities rounded over sinks, a
  compressed segment or a key bias, and a block width over a window or a
  bidirectional mask, are refused. Summation order, split-K boundaries, `exp`
  and the reciprocal are not reproduced. `docs/gpu-tolerance.md` has the
  measurement on Qwen3-0.6B and gemma-3-1b.

- **The tolerance gate scores the emulated reference beside the f32 one** (plan
  23 S3d), as a report: it changes no verdict and no bound. With
  `gate::Comparison::emulated` (`gate::check_cached`, so the
  `gpu_seam_tolerance_*` tests and `infr tune check`, set it), each GPU run's
  precision report becomes an emulated reference (`Reference::emulated_outcome`)
  forced along the same tokens at the GPU's graph shape, and the gate logs, per
  prompt and phase, the KL divergence and logit deviation of the GPU from each
  reference side by side. A run the emulation cannot reproduce keeps today's
  rows and logs why (`RunOutcome::emulated`, `EmulatedOutcome::NotEmulated`): no
  report (Metal), a report `Emulation::from_report` refuses (a conflicted op,
  FP8), a deep case, or an op the table refuses when the CPU reaches it
  (`infr_llama::seam::EmulationRefused`, which `CpuBackend::emulation_refusal`
  reads back). Report only covers the distances and those refusals: any other
  failure of the emulated run (a cache error, a `verify` or canary mismatch, a
  defect in the run, a run that cannot be scored) fails `gate::check_cached` and
  so `infr tune check` (an error, exit status 1) and the `gpu_seam_tolerance_*`
  tests. `infr tune check` pays one more CPU run per configuration and prompt,
  logs the distances at debug level and does not put them in its `--json`. The
  emulated run goes through the reference cache
  (`oracle::Oracle::run_emulated`), keyed by a digest of the table
  (`Emulation::fingerprint`) and the graph shape, so another table or shape
  misses and the plain reference's entries are untouched; with the cache on, the
  first run pays one more CPU run per configuration and prompt and the cache
  gains an entry for each. The measurement on Qwen3-0.6B and gemma-3-1b is not
  taken yet (`docs/plan/23-tolerance-by-data-type.md`, S3d).

- **A deep-context tolerance check**: the `gpu_deep_tolerance_*` tests (ignored,
  opt-in, outside the GPU gate's `test(gpu_seam)` filter; select them with
  `-E 'test(gpu_deep_tolerance)'`) score Qwen3-0.6B, gemma-3-1b and Qwen3.5-0.8B
  on a prompt `DEEP_DEPTH` tokens deep against the CPU reference: the last
  `DEEP_TAIL` prefill rows and the decode after them, where attention reads a
  cache that deep, held to new rows (`infr_llama::tolerance::DEEP_TABLE`,
  `lookup_in`, `gate::deep_runs_for`) without touching the short prompts' rows.
  The prompt is a frozen in-tree text, `tests/fixtures/deep_context.txt`. Before
  computing a reference it skips, saying why, a model the host cannot hold at
  that depth or one whose runs the device grants less KV context than the depth
  asks for (`SeamModel::forced_ctx_vulkan`, `infr_llama::seam::forced_want_ctx`,
  `gate::capacity_verdict`). A change to the attention kernels, the KV formats
  or paths, or the chunked prefill runs them on the devices it reaches
  (`docs/gpu-tolerance.md`, "At depth"). `measure_gpu_tolerance` measures at any
  depth with `INFR_TOL_DEPTH`. The reference cache's key now holds a prompt and
  the tokens forced along it as a length and a SHA-256 of their ids, not the ids
  themselves, so a deep prompt's entry fits the envelope's key limit; existing
  entries go cold once.
- **`kernels.cpu.packed_tile`** (no env twin; `4`, `6` or `8`, any other value a
  config error at load): the token tile of the packed AVX-512 VNNI GEMM (Q4_K,
  Q5_K, Q6_K prefill `Op::Linear`, MoE expert GEMMs and router), how many tokens
  one pass over a packed 8-row weight group feeds. Unset it is eight (see
  Changed). Every width gives the same bits. `RUST_LOG=infr_cpu=debug`'s
  `cpu prefill blocks:` line now names the tile.
- **Tuning parameter `attn_nc_fa.gqa_heads`: GQA-shared tiles in the Vulkan
  non-coopmat flash prefill attention.** At 2 or 4, one `attn_nc_fa` workgroup
  takes 16 or 8 query rows (8 or 4 at head dim 512) of each of 2 or 4 heads that
  share a KV head (the new `_g2` and `_g4` builds of `attn_nc_fa_hd128`,
  `_hd256`, `_hd512` and their `_pvfull` twins), so each K/V block it stages
  serves that many heads instead of one. The output is bit-identical to the
  one-head tiles (`attention_prefill_nc_fa_gqa_is_bit_identical`). A layer whose
  heads per KV head the value does not divide takes the largest of 2 and 1 that
  does. Default 2 on every device, promoted after the short-turn attention rows
  of integrated Intel Xe1 under Mesa ANV, integrated AMD RDNA2 under AMD Windows
  and the NVIDIA MX550 measured it across the three non-coopmat hardware
  classes. Alone it measured no gain at a shallow, an 8K and a 32K context
  (`attention_prefill_nc_fa_bench`): within about 1% of 1 on the Raphael iGPU
  and within about 4% on the RX 9060 XT, both under RADV (3 and 6 alternated
  runs per value), nor end to end on an Intel Xe1 or an NVIDIA MX550
  (`infr bench` pp512 and tg64, 2 against 1; `docs/backlog.md`
  B-LONG-CONTEXT-AUDIT).
- **A microbenchmark of the Vulkan non-coopmat flash prefill attention.** The
  ignored test `attention_prefill_nc_fa_bench` (`crates/infr-vulkan`) times
  `attn_nc_fa` on Qwen3-1.7B-, Qwen3-8B- and windowed Gemma-shaped heads at a
  shallow, an 8K and a 32K context, and prints the milliseconds per dispatch
  (recording, submit and the fence wait included), GFLOP/s over all keys and
  over the live keys, and the live rate as a fraction of an estimated fp32 peak
  (compute units × 64 lanes × 2 × the highest shader clock amdgpu lists; "peak
  unknown" where that cannot be read).
- **`kernels.cpu.moe_blocking` and `kernels.cpu.moe_largest_first`**, both off
  by default (no env twins). With `moe_blocking` the prefill `Op::MoeFfn` expert
  GEMMs take the prefill cache blocking (`prefill_rows`, `prefill_tokens`) per
  bucket of tokens routed to one expert, on the packed AVX-512 VNNI GEMM, the
  cached Q4_K pack and the decode-once kernels; with `moe_largest_first` their
  tasks are claimed largest bucket first instead of in expert order. Both give
  the same bits. On a Ryzen 9 9950X3D the blocking gained up to +3.5% on
  `infr bench`'s old prompt, which sent nearly every token to one expert (see
  Changed), with AVX2 forced, but stayed within ±1% on real-text prefill of
  Qwen3-30B-A3B and ERNIE-4.5-21B-A3B, and largest-first lost about 3% on real
  text against at most +1.2% on the old bench prompt, so both are off and kept
  for other CPUs to try (`docs/perf/cpu.md`, "MoE expert GEMMs").
  `CpuBackend::moe_blocked_tasks` counts the tasks that ran blocked.
  `infr_core::config::CpuCfg` gains the two public fields (see Breaking).
- **Two tuning fixtures and a `tested` field.** `raphael-igpu-radv` (the Ryzen
  RDNA2 iGPU under Mesa RADV) and `rx9060xt-amdwin` (the RX 9060 XT under the
  AMD Windows driver) are measured fixtures with snapshots, and every fixture in
  `fixtures.toml` now says whether its class is `tested` (`maintainer`,
  `contributor` or `no`).

### Changed

- **A session's decode logits row goes through device memory where the host
  buffer is system memory, and crosses to the host in one copy, only on a step
  that reads it.** The row lived in a `Readback` buffer, which the allocator
  places in host-cached system memory on a discrete GPU (resizable BAR or not),
  so every decode step's LM head wrote 151,936 floats (Qwen3) across PCIe and
  on-device argmax read them back the same way. The choice is read from the
  memory type the buffer landed in (`infr_vulkan::mapped_device_local`, new):
  where it is mapped device-local memory (the Intel Xe1 iGPU), the head still
  writes it directly; the Raphael iGPU's `Readback` is not, so `auto` copies
  there, with no measured cost (below). The new tuning parameter
  `logits.decode_row` (`auto`, the default, is that rule; `direct` always writes
  the host buffer, with no device copy and no device bytes in the fit) is set to
  `direct` by the new row `radv-rx7900xtx-logits-direct` for the RX 7900 XTX
  under RADV (see below). The prefill logits tap, the MTP verify batch and the
  MTP head still write the host buffer directly. The context fit prices the row
  (`seam::logits_row_bytes`, in the activation reserve) unless the session's
  `logits.decode_row` is `direct`, and the parallel fit and the forks' spill
  check price one more per slot beyond the first, so a fit is that many bytes
  shorter. Output is bit-identical. NVIDIA GeForce MX550 (driver 620.85.02),
  Qwen3-0.6B `Q4_K_M`, 3 alternated rounds, mean t/s before → after: `tg128`
  133.6 → 148.8 (+11.4%). An earlier build that also sent the per-call outputs
  through device buffers measured `tg128` 131.6 → 148.8 (+13.1%), `tg64@d4096`
  78.6 → 84.9 (+8.1%), `tg128` with host temperature sampling 130.1 → 136.6
  (+5.0%), `pp512` 2680.4 → 2677.2 (-0.1%). The Intel Xe1 iGPU keeps the direct
  write (`tg128` 44.8 → 45.0, `tg64@d16384` 9.2 → 9.2, `tg64@d32768` 5.1 → 5.1).
  The RX 7900 XTX under RADV loses by it: its LM head writing VRAM loses its
  overlap with the surrounding work under replay (about 160 us a token against
  about 80 us writing host memory; the memory type does not predict it, a
  BAR-mapped VRAM row is as slow), so `radv-rx7900xtx-logits-direct` sets
  `logits.decode_row = direct` there. RX 7900 XTX (`Vulkan0`, RADV, Mesa
  26.3.1), Qwen3-0.6B `Q4_K_M`, `infr bench --dev Vulkan0 --ctx 33536 -r 1`, the
  release builds alternated `A B B A A B` under `agent-lock perf`, mean raw t/s,
  the device row absent → `direct` (the build before the device row, `abdda370`,
  in brackets): `tg128` 618.75 → 653.96 (+5.7%) (653.45); `tg64@d16384` 271.98 →
  277.66 (+2.1%); `tg64@d32768` 171.57 → 174.19 (+1.5%); `pp512` 28400.21 →
  28480.75 (+0.3%, within the run spread). Raphael (`Vulkan1`) keeps `auto` and
  is unchanged: `tg128` 67.98 → 68.08 (+0.1%), `pp512` 553.84 → 553.68 (-0.0%).
  The RX 9060 XT under RADV measured flat (-0.6 to +0.6%) and the AMD Windows
  driver -0.76% at depth 0 and -0.25% deeper, so neither has a row.
- **A prefill whose attention score scale is not `1/√hd` takes the flash
  kernels**, where it took the non-flash tiers (`attn_qk` → `attn_pv`, the
  split-K kernel): the gate's scale condition is gone and the scale rides the
  flash kernels' push constant. The default scale rides as `0.0`, which the
  kernels resolve to their own `1/√hd`, so the default output is bit-identical
  (checked once, while making the change, against the tree before it and not
  kept as a test: on the RX 7900 XTX over the default, `attn_flash.row_own`,
  `attn_flash.sg_rows`, `attn_flash.gqa_fold`, `attn_flash.force_bm32`,
  `attn_flash.warp=false`, `attn_flash.kv_bda` and `Stage` builds, five shapes
  each, the output bytes were identical). The files it reaches are the YaRN ones
  (scale `gain/√hd`: Bonsai-1.7B's `qwen3`). gemma4 gains nothing: its scale of
  1.0 is allowed, but its head widths (256 and 512) keep it off the `hd == 128`
  flash tiers. `attn_flash_cm2` was changed by reading only: no device here has
  coopmat2. Bonsai-1.7B `Q1_0`, RX 7900 XTX (`Vulkan0`, RADV, Mesa 26.3.1),
  `infr bench -p 512 -n 0 -d D -r 1` (decode: `-p 0 -n 128 -d D`), 3 rounds
  interleaved with the build before, under `agent-lock perf`, mean of 3, t/s
  before → after: `pp512` 4971.7 → 5117.2 at `-d 0` (+2.9%, inside the spread of
  the build before: 4804.6 to 5063.7), 4372.7 → 4645.2 at `-d 4096` (+6.2%),
  2154.6 → 3159.0 at `-d 16384` (+46.6%), 1293.3 → 2198.4 at `-d 32768`
  (+70.0%); `tg128` 248.2 → 248.4 at `-d 0` and 163.2 → 163.3 at `-d 16384`
  (unchanged). Control, a model on the default scale (Qwen3-0.6B `Q4_K_M`,
  `pp512`, same GPU, RADV, Mesa 26.3.1): 6133.5 → 6137.2 at `-d 16384` (+0.1%).
  Bonsai-1.7B's tolerance row (unchanged): the worst GPU-against-reference KL on
  the XTX went 1.5855e-5 → 4.1278e-6 and the logit deviation 1.0100e-3 →
  4.1921e-4, which removes most of the rise YaRN had caused there and leaves a
  residual above the unapplied row's 3.543e-6; the Raphael iGPU, which never
  takes flash, rose about fourfold with YaRN (3.2e-7 → 1.22e-6) for no
  established reason. `gpu_seam_tolerance_bonsai_q1_0` passes on both GPUs.

- **The non-coopmat flash prefill (`attn_nc_fa`) has a head-rows floor of its
  own, `attn_nc_fa.min_head_rows`** (default `24`; `16` on integrated Intel Xe1
  under Mesa ANV, row `intel-xe-lp-anv-integrated-nc-fa-head-rows`; `28` on the
  NVIDIA MX550, row `nvidia-mx550-nc-fa-head-rows`). Below 64 query rows on a
  deep cache, a prefill whose `rows * KV heads` is under it now stays on the
  split-K tier instead of launching a few query tiles across the whole GPU.
  Models with few KV heads (gemma-3) are the ones it moves. The coopmat tiers
  keep `attn_flash.min_head_rows`. `gemma-3-1b-it` `Q4_K_M`,
  `infr bench -p P -n 0 -d D -r 1`, 3 rounds interleaved with
  `attn_nc_fa.min_head_rows=1` (the routing before), under `agent-lock perf`:
  - Intel Xe1 (`Vulkan0`, Mesa 26.3.1 ANV): `pp8@8k` 69.4 → 94.3 t/s (+35.8%),
    `pp8@16k` 50.6 → 70.8 t/s (+39.9%); `pp16` and `pp32` route as before.
  - NVIDIA MX550 (`Vulkan1`, 620.73.04): `pp8@8k` 187.6 → 342.0 t/s (+82.3%),
    `pp16@8k` 280.5 → 351.3 t/s (+25.2%), `pp8@16k` 135.6 → 283.8 t/s (+109.3%),
    `pp16@16k` 220.0 → 282.7 t/s (+28.5%).
  - Why `24` and not `32`: `24` is the lowest floor measured without a loss on a
    device taking the default (Raphael, where nothing below `24` was measured;
    the Xe1 has its own row, and the MX550 loses at 24 rows on it, hence its row
    of `28`). The unit is `rows * KV heads` and every measurement used
    `gemma-3-1b-it`, which has 1 KV head, so a model with more KV heads crosses
    the floor at fewer rows. On the Raphael iGPU the 24-row gains (+1.2%, +1.0%)
    are within the run spread; its gain is at 28 rows. `-p P -n 0 -d D -r 1`,
    mean of 3 alternated rounds, raw t/s with the ratio of the default `24` over
    `32`:
    - Raphael iGPU (`Vulkan1`, RADV, release build of `8915c110` plus this
      change, `--set kernels.vulkan.tune.attn_nc_fa.min_head_rows=32|24`):
      `pp24@8k` 137.0 → 138.6 t/s (+1.2%), `pp28@8k` 151.9 → 160.8 (+5.9%),
      `pp24@16k` 115.6 → 116.7 (+1.0%), `pp28@16k` 126.2 → 135.5 (+7.4%); `pp16`
      unchanged (112.1 → 112.2 at 8k, 97.4 → 97.3 at 16k).
    - Intel Xe1 (`Vulkan0`, Mesa 26.3.1 ANV), `1` / `16` / `32`: `pp24@8k` 139.9
      / 139.8 / 124.1, `pp28@8k` 162.9 / 162.8 / 135.4, `pp24@16k` 112.0 / 112.1
      / 88.1, `pp28@16k` 130.4 / 130.4 / 93.0 t/s, so its row stays at `16`.
    - NVIDIA MX550 (`Vulkan1`, 620.85.02), `1` / `32`: `pp24@8k` 352.1 / 371.5,
      `pp28@8k` 408.3 / 407.2, `pp24@16k` 285.0 / 295.8, `pp28@16k` 333.4 /
      316.6 t/s: split-K wins at 24 rows and `attn_nc_fa` from 28, so its row is
      `28`.
  - Why not the coopmat floor (`64`): measured against the routing before, it
    lost on the MX550 at `pp32@8k` (464.5 → 434.9 t/s, -6.4%), `pp32@16k` (371.7
    → 329.4, -11.4%) and `pp48@16k` (546.3 → 371.1, -32.1%), and on the Xe1 at
    `pp16@16k` (99.8 → 94.6) and `pp32@16k` (148.1 → 97.3, against `16`).
  - Not measured: any other device without f16 coopmat, which takes the default.

- **Optimized `FMT_IQ4XS` and `FMT_IQ4NL` in `native_mmv_mrow.comp` with an LDS
  codebook LUT and fused header loads**:
  - Staged the 16-entry `KV_IQ4NL` codebook once per workgroup into
    `shared uint iq4_lut[16]` (16 distinct 4-byte LDS slots, avoiding bank
    conflicts) before any early return, replacing 32× per-sub-block 4-way
    register-select + `bitfieldExtract` cascades with direct LDS table gathers.
  - Replaced `FMT_IQ4XS`'s 3 scalar BDA header loads (`ru16(bd)`,
    `ru16(bd + 2u)`, `rb(...)`) with a single aligned 64-bit `NW2(bd >> 2u)`
    load, and replaced `FMT_IQ4NL`'s `ru16(bd)` with a single `NW(bd >> 2u)`
    halfword extract. Output is bit-identical to the prior decoder.
  - Measured on RX 7900 XTX (`Vulkan0`, `AMD_PROPRIETARY`, `r=3`, empty config):
    `Qwen3-1.7B-IQ4_XS` `tg128` 358.2 → 460.7 t/s (+28.6%), `pp4@d4096` 796.0 →
    900.2 t/s (+13.1%); `Qwen3-1.7B-IQ4_NL` `tg128` 361.0 → 429.4 t/s (+18.9%),
    `pp4@d4096` 815.0 → 879.4 t/s (+7.9%).

- **Eliminated the dedicated `Qs` shared-memory slab in GQA-folded
  `attn_flash_own` (`attn_flash_own_fold{,_bm32,_bm16}`) and aligned
  `AttnSplit::fold_count` to `compute_units`**:
  - `attn_flash_own.comp` (`-DGQA_FOLD`) now stages `Q` in `BN`-column (64-col)
    passes through `Ps[BM * BN]` before the KV loop instead of allocating
    `shared float16_t Qs[BM * HD]`, lowering `FLASH_OWN_FOLD_SHARED_PER_ROW`
    from `844` to `588` bytes/row (matching the unfolded `attn_flash_own` build:
    `BM=64` 54,016 → 37,632 B, `BM=32` 27,008 → 18,816 B, `BM=16` 13,504 → 9,408
    B). Output is bit-identical to the prior folded staging (all 6 ignored
    flash/fold GPU parity tests pass on RX 7900 XTX under
    `VK_LAYER_KHRONOS_validation`).
  - `AttnSplit::fold_count` now caps at `max(2, 2 * compute_units / base_wg)`
    and snaps down to a whole CU-wave multiple
    (`compute_units / gcd(base_wg, compute_units)`) when one fits, eliminating
    33% partial tail waves and excess `attn_flash_combine` traffic (e.g., on
    96-CU RDNA3: `base_wg = 8` selects 24 splits = 192 WGs instead of 32 splits
    = 256 WGs; `base_wg = 16` selects 12 splits = 192 WGs).
  - Measured on RX 7900 XTX (`Vulkan0`, `AMD_PROPRIETARY`, `Qwen3-1.7B-Q4_K_M`,
    `--ctx 34000 -r 2`): `pp16@32k` 596.9 t/s (592.0–601.7), `pp8@32k` 356.8 t/s
    (356.8–356.9), `pp16@16k` 918.6 t/s (912.3–924.9), `pp32768` (`load@32k`)
    2,794.7 t/s (2,791.2–2,798.1).

- **`gemm.mmq_wide = "128x64"` is on for integrated AMD RDNA2 under
  `AMD_PROPRIETARY`** (row `amd-proprietary-rdna2-integrated-mmq-wide`):
  `Ternary-Bonsai-1.7B Q2_0_g64` `pp512` 154.7 → 226.0 t/s (+46.1%),
  `Qwen3-1.7B Q4_K_M` `pp512` 211.5 → 211.3 t/s (-0.1%, flat).
- **`mmv_mrow.q4k_packed_meta` now defaults to `true`** (promoted from
  per-device rows in `crates/infr-vulkan/src/tuning/families.rs` after proving
  bit-identical across all tested hardware tiers):
  `packed_metadata_matches_scalar_exact` passes on RX 7900 XTX, Raphael iGPU and
  NVIDIA MX550, and packed against scalar is 100% bit-identical on Intel Xe1.
  Wins on the Raphael iGPU (+5.7% to +20.7% AMD Windows, +14.4% to +24.8% RADV)
  and, in 3-round ABBAAB, on Intel Xe1 (`Qwen3-0.6B` `pp2` 90.04 → 93.99 t/s
  +4.39%, `pp4` 156.57 → 168.10 +7.36%, `pp8` 193.55 → 200.65 +3.67%, `pp4@4k`
  45.47 → 46.27 +1.76%, `Qwen3-1.7B` `pp4` 66.71 → 71.13 +6.63%, `0.6B` `tg128`
  `kq_warp=false` 35.14 → 35.36 +0.63%) and NVIDIA MX550 (`Qwen3-0.6B` `pp2`
  298.87 → 314.75 +5.31%, `pp8` 736.55 → 774.74 +5.18%, flat on `pp4` / `pp4@4k`
  / `tg128`), and flat on RX 7900 XTX. The two per-device rows
  `amd-proprietary-rdna2-integrated-q4k-packed-meta` and
  `radv-rdna2-integrated-q4k-packed-meta` are gone from `table.toml`.
- **Coalesced `uvec4` Vulkan BF16 decode and multi-row GEMV (`native_bf16`,
  `native_bf16_res`, `native_mrow_bf16`, `linear_bf16`) and vectorized
  `FMT_BF16` decode**: replaces the generic `native_gemv`/`native_gemv_mrow`
  BF16 builds (whose `FMT_BF16::dqblk` issued 32 `ru16` calls = 64 scalar BDA
  `NW` loads per 32-element sub-block with a 64-byte per-lane stride, and whose
  `native_gemv` used a 6-barrier shared-memory reduction tree while
  `native_gemv_mrow` already used subgroup reduction) with a dedicated coalesced
  16-byte `uvec4` (8 BF16 elements per load) 2x-unrolled subgroup-reduced shader
  (`crates/infr-vulkan/shaders/native_gemv_bf16.comp`), upgrades
  `linear_bf16.comp` with the same coalesced `uvec4` fast path for
  `in_f % 8 == 0` (keeping its scalar fallback for `in_f % 8 != 0`), and
  vectorizes `FMT_BF16` in `native_decode.glsl` (`dq` -> single `NW()` load,
  `dqblk` -> 4 `rw4()` `global_load_b128` loads). On RX 7900 XTX (`Vulkan0`),
  `float_gemv_bw` `per_layer_model_proj` (`2560x10752`) improves from 482 to 874
  GB/s (+81%), Qwen3-1.7B BF16 shapes reach 584–904 GB/s (`lm_head`
  `2048x151936` at 895–904 GB/s, `qo_proj` `2048x2048` at 878–885 GB/s,
  `gate_up` `2048x6144` at 754–778 GB/s, `down_proj` `6144x2048` at 705–721
  GB/s), and end-to-end `Qwen3-1.7B-GGUF:BF16` jumps to `tg128` 113 → 213 t/s
  (+88.5%, +14% vs `llama-bench` 186), `tg64@d4096` 106 → 193 t/s (+82.1%, +25%
  vs `llama-bench` 155), `pp4@d4096` 171 → 595 t/s (+248%, +173% vs
  `llama-bench` 218), `pp512` 7,041 → 7,587 t/s (+56% vs `llama-bench` 4,852),
  and `tg64@16k` 147.2 t/s.
- **Vulkan `Capabilities::i8_dot` now requires hardware-accelerated 4x8 signed
  packed int8 dot**: `has_i8_dot` in `crates/infr-vulkan/src/lib.rs` (via
  `caps::i8_dot_available`) now requires
  `VkPhysicalDeviceShaderIntegerDotProductProperties::integerDotProduct4x8BitPackedSignedAccelerated`
  in addition to `VK_KHR_shader_integer_dot_product` and
  `shaderIntegerDotProduct`, so GPUs whose driver emulates integer dot product
  in software no longer enable the extension or dispatch dp4a kernels.
- **`mmv_mw.decode_int8` now defaults to `true` for every format** (`q8_0`,
  `q5_k`, `q4_1` and `q3_k` promoted, beside the `q2_0` and `iq4_xs` entries
  under Added): flips `decode_int8_default` in
  `crates/infr-vulkan/src/tuning/families.rs` to `true` for `Q8_0` (cross-tier
  win across all four hardware classes: RX 7900 XTX 276.0 → 303.6 t/s +10.0%,
  Raphael iGPU 7.76 → 20.29 t/s +161.5%, Intel Xe1 +12.3% to +14.4%, NVIDIA
  MX550 +121.2% to +127.1%, where `gemma-3-1b-it`'s `[262144, 1152]` tied
  `lm_head` was 66.6% of GPU time on `native_q8_0`), `Q5_K` (RX 7900 XTX
  `Qwen3-1.7B Q5_K_M` `tg128` 331.8 → 394.9 t/s +19.0%), `Q4_1` (RX 7900 XTX
  `Qwen3-1.7B Q4_1` `tg128` 299.1 → 440.5 t/s +47.3%), and `Q3_K` (RX 7900 XTX
  `Qwen3-1.7B Q3_K_M` `tg128` 349.6 → 401.7 t/s +14.9%). `infr tune check`
  passes every configuration and greedy check on the MX550 and Xe1 with `Q8_0`
  on (0 token misses). `radv-rdna4-q4k-decode-float` turns `q4_k` off on AMD
  RDNA4 under RADV.
- **Non-saturating `dotPacked4x8EXT` across all remaining int8 `dp4a` Vulkan
  compute shaders**: replaced every `dotPacked4x8AccSatEXT(a, b, acc)`
  (`OpSDotAccSatKHR`) call across the 22 remaining int8 MMQ/GEMM and MMV/GEMV
  shaders (`native_gemm_mmq_*.comp`, `native_gemm_dp4a_kq.comp`,
  `native_mmv*.comp`) with `acc += dotPacked4x8EXT(a, b)` (`OpSDotKHR`), guarded
  against regression by the new `no_shader_calls_dot_packed_4x8_acc_sat` test in
  `shader_builtin_lint.rs`. Every `int` block accumulator sums at most 32 signed
  `int8 × int8` products (`|acc| <= 524,288 << i32::MAX`), so overflow is
  impossible and outputs are 100% bitwise identical while avoiding software
  saturating-accumulate emulation on GPUs without hardware AccSat. Three
  alternated rounds against `afafc120` on NVIDIA MX550 (`--config <empty>`):
  `Qwen3-0.6B` `pp16` 512.2 → 610.4 t/s (+19.2%), `pp32` 746.3 → 1,020.2 t/s
  (+36.7%), `pp64` 1,401.0 → 1,946.0 t/s (+38.9%); `gemma-3-1b-it` `pp16` 393.2
  → 503.8 t/s (+28.1%), `pp32` 502.7 → 731.3 t/s (+45.5%), `pp64` 934.8 →
  1,343.3 t/s (+43.7%), `tg128` 81.9 → 82.5 t/s (+0.7%).
- **`gemm.kq_fma` is only selected into a prefill that is f32 throughout.**
  Mixing its fp32 K-quant GEMM with int8 activation arms in one prefill measured
  further from the CPU reference than either path alone (gemma-3-1b prefill KL
  0.7447 against the row's 0.52 bound, with the fp32 tile beside the int8 `mmq`
  tile), so the choice now refuses that graph: the tile is picked only when no
  prefill `Linear` takes an int8 arm and no `Op::MoeFfn` past `moe.small_m` can
  run the batched int8 experts (`prefill_is_f32_only`, with the multi-row
  decision behind one shared `mrow_arm` predicate). Decode rows do not count.
  The parameter stays off by default on every device — no class has a measured
  row yet — and forcing it now simply has no effect on an int8 prefill instead
  of making it less accurate.
- **The GPU quantizers round and divide as the CPU does, so a quantized value is
  the same on every driver (plan 24 S4).** `math.glsl` gained `math_round` (ties
  away from zero, built from the exponent and significand bits) and `math_exp2`
  (exact for integer exponents, the NVFP4 scale decode's `powi(2.0, n)`), and
  the int8 activation quantizers, the Q8_0 KV writer and the fused quantizer in
  `native_mmv_mrow` now use `math_round` where they used the driver's `round`,
  whose tie direction Vulkan leaves implementation-defined. Every block scale in
  `quant_q8`, `quant_q8_row`, `store_q8`, `quant_kv`, `quant_f8_row`,
  `quant_turbo` and `native_mmv_mrow` moved from the hardware division to the
  correctly rounded `math_div`, and the NVFP4 decode's `/ 8` became the exact
  `* 0.125` with `math_exp2` in place of the driver's. On a driver whose `round`
  already went away from zero the codes are unchanged; where it did not, they
  now match the CPU's.
- **The int8 activation quantizers round ties to even, not away from zero.**
  `math_round_even` joins `math.glsl` and replaces `math_round` in `quant_q8`,
  `quant_q8_row`, `store_q8` and `native_mmv_mrow`'s fused quantizer. With the
  correctly rounded scale and reciprocal (above), exact ties became common, and
  rounding each away from zero biased the block: gemma-3-1b's Int8 prefill row
  went from KL 0.41 to 0.52 worst and 2.03e-2 to 6.38e-2 mean, 2.4× over its
  bound. Ties-to-even is deterministic (the point of the change), returns that
  row to 0.14 worst and 2.31e-2 mean — measured on the same cell with the scale
  division kept — and is what the hardware's own `round` does on RADV. The
  built-in lint's allowlist drops from 87 entries / 157 calls to 81 / 148, with
  `round` and `exp2` fully banned outside `math.glsl`.

- **The coopmat flash prefill skips its O rescale for a key block where no row's
  max moved.** `attn_flash`, `attn_flash_partial` and `attn_flash_warp` (every
  tile, `_bda`, `-DSTAGE` and dequant build) multiplied the whole shared-memory
  O tile by each row's softmax correction after every 64-key block, behind a
  workgroup barrier. A row whose max held has a correction of exactly 1.0, so
  each subgroup now reduces the tile's corrections and the workgroup skips the
  pass and its barrier when all are 1.0. Same bits: every build's output was
  compared with `main`'s shaders on the same inputs (causal, key counts off the
  64-key block, 1 to 4 splits, a late key far above the rest, NaN in a Q row,
  NaN and infinity in V rows, and non-finite K and V rows past the keys) and
  matched byte for byte on the RX 9060 XT, and `gpu_deep_tolerance_qwen3`
  (reference cache `on`) reads the same figures. The new test
  `attention_prefill_flash_rescale_skip_matches_cpu` plants a key far above the
  rest (blocks that rescale, then blocks that skip) and holds every finite row
  to the CPU reference. It also plants a `+inf` key, which runs the
  NaN-correction path but cannot tell its skip from its rescale (those rows are
  NaN either way); it checks that the NaN stays confined to that KV head's query
  heads. On the RX 9060 XT under RADV, three alternated rounds, pp512 on
  Qwen3-1.7B Q4_K_M moved +4.8% at d8192 and +10.6% at d32768 (d0 within its
  run-to-run spread), and Qwen3-8B Q4_K_M +11.6% at d32768;
  `attn_flash_warp_bm32` went from 11.2 to 9.9 ms a dispatch at d32768
  (`docs/perf/vulkan-long-context.md`). Bit identity and speed were shown on the
  RX 9060 XT under RADV. The 8 ignored flash tests also pass on the RX 7900 XTX
  under the AMD Windows driver (tested, not timed). NVIDIA and Intel, which also
  run these kernels, are not yet verified. `attn_flash_reg` keeps O in registers
  and rescales it in a register loop with no barrier, and `attn_nc_fa` folds the
  rescale into its O update, so neither has a pass to skip and both are
  unchanged.
- **`infr bench` feeds `llama-bench`'s workload by default: random token ids for
  the prefill, the depth fill and every decode step** (`--workload llama-bench`,
  see Added for the alternative). The ids are seeded random ids across the
  model's whole vocabulary (every row of `token_embd.weight`), where the prompt
  was ids 0 to 99 repeating and the decode fed the model's own tokens. An MoE
  model routes by token, so both gave a load of their own and not the one
  `llama-bench` measures; a decode step's input now never depends on the model's
  output. The ids are drawn as `llama-bench` draws them, not the same ids: a
  fixed-seed xorshift where `llama-bench` runs its C library's `rand()`, the
  embedding rows where it takes the tokenizer's count, no BOS where
  `llama-bench` starts each prefill and its decode with one, and no `RAND_MAX`
  bound (32767 under MSVC keeps a Windows `llama-bench` to ids below 32768).
  Special ids are not excluded. Every arm takes it: CPU, Vulkan and Metal. On a
  GPU this workload decodes one step per submit, since a chained decode feeds
  each step the id the device sampled, which costs the dense figures too: tg64
  on the RX 7900 XTX reads 2.6% lower on Qwen3-1.7B and 1.6% lower on Qwen3-8B
  than the chained decode (`infr bench --workload text` keeps the chain). **MoE
  bench figures change once and are not comparable with earlier ones**: on
  Qwen3-30B-A3B Q4_K_M (CPU, Ryzen 9 9950X3D) a median layer now routes the
  prompt to 91 of 128 experts instead of 57, and pp2048 moved −1.1% (239.2
  against 241.8 t/s, three alternated rounds); on the RX 7900 XTX its tg64 reads
  165.0 t/s against 168.5 decoding its own tokens (`docs/perf/benchmarking.md`,
  "The workloads on an MoE"). Random ids are still not real text: the hottest
  expert takes more than 900 of 1024 prompt tokens in 39 of 48 layers, where
  real text's takes 330 to 834 (`docs/perf/cpu.md`, "The bench prompt's routing,
  before and after"). Dense models do the same arithmetic.
  `SeamModel::bench_prompt` returns the ids.
- **Every `infr bench` result names its workload**: a text line ends with
  `[workload llama-bench]` (or `text`, `text:FILE`; a diffusion-gemma run
  reports `sentence`, as does the MTP segment of a line, `mtp_workload` in
  JSON), and the `--json` object has a `"workload"` field after `reps_ts`.
- **The packed AVX-512 VNNI GEMM runs eight tokens a pass over a weight group
  instead of four**, and a call's last few tokens as one narrower pass instead
  of one pass each; its automatic token blocks are whole numbers of the tile.
  Same bits. On a Ryzen 9 9950X3D, six alternated rounds on Qwen3-1.7B,
  SmolLM3-3B and Qwen3-8B Q4_K_M: +2.5 to +4.8% at pp2048, +2.3 to +7.6% at
  pp512, and +0.2 to +2.8% on real-text prefill (Qwen3-30B-A3B included).
  `kernels.cpu.packed_tile = 4` runs four-token tiles again (`docs/perf/cpu.md`,
  "Packed GEMM token tiles").
- **The NVIDIA MX550 runs Q4_K and Q6_K decode on the fp32 GEMVs.** A device
  row, `nvidia-mx550-gemv-kq-fma` (vendor `nvidia`, driver `NVIDIA_PROPRIETARY`,
  device id 0x1f9f), sets `gemv.kq_fma = true` there; prefill is unchanged.
  Measured on the MX550 (driver 620.73.04), `infr bench -p 0 -n 64 -r 3` at
  depth 0 and 4096, three alternated rounds, means: Qwen3-0.6B Q4_K_M tg64 93.77
  to 112.87 t/s (+20.4%) at d0 and 57.77 to 66.17 (+14.5%) at d4096;
  gemma-3-1b-it Q4_K_M 26.07 to 26.90 (+3.2%) and 24.87 to 25.60 (+2.9%); pp512
  within noise. `infr tune check` passes every row with it on six models
  (Qwen3-0.6B, gemma-3-1b-it, Llama-3.2-1B, Qwen3.5-0.8B and ERNIE-4.5-0.3B at
  Q4_K_M, and ERNIE-4.5-0.3B at F16), and only decode checks move. Checks that
  moved away from the CPU reference, with their bounds: on `gpu`, Qwen3-0.6B
  decode `kl_max` 0.003585 to 0.004248 (0.045) and gemma-3 decode `kl_mean`
  0.009955 to 0.01121 (0.027); gemma-3's `gpu-ub32` decode on all four, `kl_max`
  0.07575 to 0.0822 (0.52), `kl_mean` 0.008155 to 0.01121 (0.027),
  `topk_cos_min` 0.9618 to 0.946 (at least 0.7106), `logit_dev_max` 0.05826 to
  0.06922 (0.15); Llama-3.2-1B's `gpu-kv-q8-float` decode on all four, `kl_max`
  0.002822 to 0.002852 (0.012), `kl_mean` 0.000562 to 0.0006105 (0.0014),
  `topk_cos_min` 0.9982 to 0.9977 (at least 0.9915), `logit_dev_max` 0.009066 to
  0.01068 (0.023); Qwen3-0.6B's `gpu-kv-q8-float` decode `kl_mean` 0.0008096 to
  0.0008192 (0.0025); on the float `-static` configurations, Qwen3-0.6B decode
  `kl_max` 1.095e-05 to 1.332e-05 (8.5e-05) and `kl_mean` 1.186e-06 to 1.557e-06
  (7.3e-06), and gemma-3 decode `kl_max` 3.073e-04 to 3.463e-04 (0.0018 without
  coopmat); the other float configurations by less, both ways. On `gpu`,
  Llama-3.2-1B, Qwen3.5-0.8B and ERNIE Q4 decode are closer on every changed
  check.
- **AMD RDNA4 under RADV decodes Q4_K on the float GEMV.** The new table row
  `radv-rdna4-q4k-decode-float` (vendor `amd`, arch `AmdRdna4`, driver
  `MESA_RADV`) sets `mmv_mw.decode_int8@q4_k = false`, so a Q4_K one-row
  `Linear` takes `native_q4k_rm2_reg` / `_res` instead of the int8
  `native_mmv_mrow_q4k_m4` / `_res`; Q6_K and the other formats keep int8
  decode, and the AMD Windows driver is not matched. Measured on an RX 9060 XT
  (`Vulkan0`), Mesa RADV 25.3.5, Linux, with
  `infr bench <model> -p 0 -n 256 -d D -r 3`, A = `main` at `5ac0d13f` (int8
  Q4_K decode) against B = the same commit with Q4_K out of the default int8
  decode set (float Q4_K decode, Q6_K still int8, profile-confirmed), A B B A A
  B B A per cell, 32 runs, all exit 0. Before each run the script waited until
  the junction read below 50 °C, then sampled it: 45 to 50 °C (one reading of 50
  °C). The 1-minute load average was 0.99 before the first run and fell to 0.00,
  no other jobs ran, and sclk was sampled after each run. tg256 in t/s, the mean
  of four runs (their range):

  | model               | depth | A int8              | B float             | B/A   | sclk after, mean (range), A / B, MHz |
  | ------------------- | ----- | ------------------- | ------------------- | ----- | ------------------------------------ |
  | Qwen3-1.7B Q4_K_M   | 0     | 203.2 (202.4–203.7) | 213.2 (212.4–214.5) | +5.0% | 3022 (2970–3053) / 2953 (2921–2983)  |
  | Qwen3-1.7B Q4_K_M   | 4096  | 155.8 (155.6–155.9) | 161.5 (161.3–161.7) | +3.7% | 3088 (3062–3117) / 3044 (3024–3063)  |
  | Llama-3.2-1B Q4_K_M | 0     | 267.1 (265.6–267.6) | 277.2 (276.8–277.4) | +3.8% | 3005 (2669–3120) / 3001 (2861–3057)  |
  | Llama-3.2-1B Q4_K_M | 4096  | 192.8 (192.7–192.9) | 197.5 (197.4–197.5) | +2.4% | 3229 (3213–3260) / 3176 (3172–3179)  |

  The throughput ranges never overlap. The clocks were comparable: B's mean sclk
  was lower in three cells and level in the fourth (Llama-3.2-1B at depth 0,
  about 3005 against 3001 MHz, where B's lowest reading is above A's). Float
  Q4_K decode is not bit-identical to int8: it no longer quantizes the
  activations to int8, so it is held to the tolerance gate, not a bit-identity
  check. On the same card (reference cache on, `INFR_TOL_REFCACHE` unset):
  - `gpu_seam_tolerance` with the row on: 14 tests run, 14 passed, 13 skipped.
  - The gate's Float class (`forced::vulkan_float`) builds a byte-identical
    kernel list before (`main` at `dfbd289d`) and after this change, on
    Qwen3-0.6B in `gpu_seam_tolerance_float_runs_build_no_int8_kernel`; the
    `gpu-dense-decode-float` list is identical too.
  - Decode KL against the CPU reference for the shipped `gpu` (Int8-class)
    configuration, on the five Q4_K models of the gate and prompts 0 to 2. The
    before run is `ba02b816` (int8 Q4_K decode, with the `radv-rdna4-flash-bm32`
    row of the flash-tile branch, which `main` does not have); the after run is
    this change (float Q4_K decode). The two compare because nothing else moved
    between their logs: every `first:` and `prefill:` block of the 15 `gpu`
    cells is identical, as are all 102 printed decode blocks (99 cells) of the
    Float, FloatNoCoopmat and KvQ8 classes; what changed is the Int8 decode
    blocks of `gpu` and `gpu-ub32`, and the prefill blocks of two `gpu-ub32`
    cells (Qwen3-0.6B and Qwen3.5-0.8B prompt 1: the last prompt token goes to
    the decode loop, so their 33 prefilled rows split into 32 and a one-row
    chunk, which takes the decode GEMV; a true two-row chunk takes the float
    multi-row GEMV and does not move, as LFM3 prompt 1 shows). The mean KL is
    lower in 14 of 15 cells, often by 2 to 5 times (LFM3 prompt 1 5.39e-4 to
    1.56e-4, Qwen3-0.6B prompt 2 1.09e-3 to 1.71e-4), and slightly higher in
    one, gemma-3-1b prompt 0 (3.13e-4 to 3.48e-4). The worst-position KL is
    lower in 13 of 15 and higher in ERNIE-0.3B prompt 0 (5.94e-3 to 1.095e-2,
    while its mean fell from 1.05e-3 to 7.71e-4) and gemma-3-1b prompt 0
    (1.02e-3 to 1.65e-3). Both worst positions are decode positions, past
    `FIRST_ROWS`, so the Int8 rows' steady `kl_max` bounds them: ERNIE-0.3B's
    4.9e-2, from 12.1% to 22.3% of it, and gemma-3-1b's 5.2e-1, from 0.20% to
    0.32%. The top-1 token agreed at every scored position in every cell, before
    and after. Among the near-tie positions, which top-1 does not score, those
    where the GPU's top token is not the reference's went from 5 to 6 in all:
    ERNIE-0.3B prompt 0 from 0 to 2 of 32 (reference top-1 rank worst 1, mean
    6.25e-2), prompt 2 from 2 to 1, the other three unchanged at 1.
  - The Float class itself (`gpu-float`, every decode GEMV float) stays far
    below both: Qwen3-0.6B's worst decode KL is 2.6e-6 to 2.2e-5.

  Not measured: any other RDNA4 card, any other model, prefill (which does not
  read the parameter), an MTP verify batch (the speculative path is parked).

- **The Vulkan dense-streaming refusals name how the device prices a KV
  buffer.** "context N does not fit this device" and "context N cannot be served
  on this device" now carry the backend's measured allocation cost
  (`KvAllocCost`: the rounding step of each size class and the overhead per
  buffer), so a cache priced far past its rows shows that the allocation probe's
  figure, not the context, is what refused it.

- **A 8-row prefill of a model with few KV heads takes the rows-batched
  attention tier.** The tier started at 12 rows, which left Qwen3-30B-A3B's
  8-row suffix (4 KV heads: 32 row-head tiles, below the flash prefill's floor)
  on the per-row split-K grid that re-reads the whole span once a row. It is now
  admitted at 8 rows where that is exactly why flash refuses, so the MoE's pp8
  at d=32000 is 113.8 → 140.0 t/s (+22.8%) and at d=16000 183.8 → 212.1. Shapes
  flash takes, and 2/4-row shapes, are unchanged.
- **The coopmat flash prefill keeps its output in loop-carried accumulators**
  (new `attn_flash.row_own`, `attn_flash_own.comp`): the 32 KB shared `Os` slab,
  its per-block reload and its whole-tile rescale pass are gone, and a tile
  needs 37,632 B of shared at 64 rows instead of 62,208. Output is bit-identical
  to `attn_flash_warp` at the same split boundaries (checked on five shapes,
  including 33k keys and a masked-V tile). On the RX 7900 XTX under RADV,
  Qwen3-8B Q6_K pp32000 is 1495.4/1487.3/1486.5 → 1546.9/1543.0/1542.6 t/s
  (+3.7%) and pp8@d32000 116.8/116.3/116.1 → 123.7/122.5/122.9 (+5.7%); the row
  `radv-rdna3-flash-row-own` turns it on for discrete RDNA3 under RADV (and
  `amd-proprietary-rdna3-flash-row-own` under the AMD Windows driver, below),
  and it is off elsewhere until measured there.
- **The coopmat flash prefill stages its Q in coopmat A fragments once per
  tile** instead of reloading each row's Q from global memory before every
  64-key block. On the RX 7900 XTX under RADV, Qwen3-8B Q6_K's 32k context load
  is 1,547 → 1,580 t/s, 0.94× of llama.cpp.
- **The accumulator-O flash prefill is on for discrete RDNA3 under the AMD
  Windows driver too**: the new row `amd-proprietary-rdna3-flash-row-own` sets
  `attn_flash.row_own = true` there. On the RX 7900 XTX (driver 2.0.353, its
  32-row tile), means of three alternated rounds: Qwen3-1.7B Q4_K_M pp512 at
  d32768 926.5 → 1288.8 t/s (+39.1%), at d16384 1749.6 → 2353.0 (+34.5%), at d0
  10794.0 → 11252.6 (+4.2%), and pp8@d32768 68.8 → 108.5 (+57.7%); Qwen3-8B Q6_K
  pp512 at d32768 359.2 → 500.3 (+39.3%) and pp32000 666.6 → 885.6 (+32.8%).
  Output is bit-identical. The integrated RDNA2 part and RDNA4 under that driver
  stay off until measured.
- **A built-in Vulkan tuning row for the NVIDIA MX550 (TU117, proprietary driver
  620.73.04)** in `crates/infr-vulkan/src/tuning/table.toml` (measured over 3
  alternated rounds with round 2 flipped under `agent-lock perf`, release build
  of `d48e9b9c`, f16 KV):
  - `nvidia-mx550-no-dp4a-kq` (`gemm.dp4a_kq = false`): routes K-quant prefill
    off `native_gemm_dp4a_kq` onto `native_gemm_mmq_*`. Means: `Qwen3-0.6B`
    `Q4_K_M` `pp512` `894.1` → `1406.2 t/s` (`+57.3%`), `pp4096` `415.9` →
    `675.7 t/s` (`+62.5%`); `gemma-3-1b-it` `Q4_K_M` `pp512` `613.9` →
    `834.5 t/s` (`+35.9%`), `pp8192` `562.5` → `742.1 t/s` (`+31.9%`).
- **Tunable int8 multi-row GEMV thresholds (`mmv_mrow.min_elems`,
  `mmv_mrow.min_m`, `mmv_mrow.max_out_f`) and built-in rows for integrated Intel
  Xe1 (Mesa 26.3.1 ANV) and NVIDIA MX550 (proprietary driver 620.73.04)** in
  `crates/infr-vulkan/src/tuning/table.toml`. The three thresholds that gate
  `mrow_arm` into `native_mmv_mrow_*` are now Vulkan tuning parameters with
  exact prior defaults (`8388608`, `3`, `65536`; zero behavior change on other
  GPUs; all tuning snapshots updated). Two new built-in rows lower
  `mmv_mrow.min_elems` to `0` and `mmv_mrow.min_m` to `2` (keeping
  `mmv_mrow.max_out_f` at `65536`), measured over 3 alternated rounds with round
  2 flipped under `agent-lock perf`, release build of `5879322a` plus these
  parameters, f16 KV:
  - `intel-xe-lp-anv-integrated-mrow-int8-small` (`Vulkan0`, means of 3 rounds):
    `Qwen3-0.6B` `Q4_K_M` `pp2` `43.2` → `88.0 t/s` (`+103.9%`), `pp4` `50.6` →
    `156.5 t/s` (`+209.1%`), `pp8` `55.0` → `195.0 t/s` (`+254.9%`), `pp16`
    `194.1` → `376.6 t/s` (`+94.0%`), `pp4@d4096` `23.2` → `33.5 t/s`
    (`+44.5%`), `pp8@d4096` `24.4` → `35.8 t/s` (`+46.9%`); `Qwen3-1.7B`
    `Q4_K_M` `pp2` `16.1` → `42.7 t/s` (`+165.7%`), `pp4` `39.8` → `66.7 t/s`
    (`+67.5%`), `pp8` `36.0` → `57.3 t/s` (`+59.1%`), `pp16` `94.4` →
    `112.9 t/s` (`+19.6%`); `gemma-3-1b-it` `Q4_K_M` `pp2` `21.2` → `56.8 t/s`
    (`+167.6%`), `pp4` `50.1` → `86.7 t/s` (`+73.2%`), `pp8` `41.2` → `62.7 t/s`
    (`+52.2%`), `pp16` `87.3` → `127.5 t/s` (`+46.0%`), `pp4@d8192` `43.4` →
    `64.1 t/s` (`+47.8%`). `infr tune check --dev Vulkan0`
    (`INFR_TOL_REFCACHE=on`) passes every configuration and greedy check on
    `Qwen3-0.6B` and `gemma-3-1b-it` (0 token misses; movements away from CPU
    reference within Int8 bounds from moving `m <= 16` short prompts off
    two-code `mmq_lo` onto one-code `native_mmv_mrow`: `Qwen3-0.6B`
    `gpu`/`gpu-ub32` `first kl_max` `1.665e-6` → `0.03510` vs `0.070`,
    `first kl_mean` `1.158e-6` → `0.01832` vs `0.039`, `first logit_dev_max`
    `2.558e-4` → `0.03423` vs `0.052`, `first rank_max` `0` → `1` vs `5`,
    `first topk_cos_min` `1.0` → `0.9958` vs `0.9687`, `prefill kl_max`
    `6.034e-6`/`1.047e-5` → `0.005552` vs `0.045`, `prefill kl_mean`
    `1.084e-6`/`1.123e-6` → `0.001670` vs `0.0041`, `prefill logit_dev_max`
    `4.971e-4`/`0.006006` → `0.01187` vs `0.049`, `prefill topk_cos_min` `1.0` →
    `0.9956` vs `0.9687`, `gpu` `decode logit_dev_max` `0.01474` → `0.01668` vs
    `0.049`, `decode rank_max` `0` → `1` vs `5`; `gemma-3-1b-it`
    `gpu`/`gpu-ub32` `first kl_max` `4.391e-5` → `0.006297` vs `1.800`,
    `first kl_mean` `4.026e-5` → `0.003222` vs `1.200`, `first logit_dev_max`
    `9.659e-4` → `0.02722` vs `0.190`, `first topk_cos_min` `0.999958` →
    `0.999650` vs `>= 0.010`, `prefill kl_max` `9.298e-4` → `0.03688` vs
    `0.520`, `prefill kl_mean` `4.239e-5` → `0.006090` vs `0.027`,
    `prefill logit_dev_max` `0.002796` → `0.02405` vs `0.150`,
    `prefill rank_max` `0` → `1` vs `5`, `prefill topk_cos_min` `0.9989` →
    `0.9566` vs `0.7106`; `docs/perf/devices/xe1-anv.md`).
  - `nvidia-mx550-mrow-int8-small` (`Vulkan1`, means of 3 rounds): `Qwen3-0.6B`
    `Q4_K_M` `pp2` `83.9` → `324.3 t/s` (`+286.6%`), `pp4` `102.4` → `506.4 t/s`
    (`+394.6%`), `pp8` `105.2` → `635.7 t/s` (`+504.2%`), `pp16` `416.1` →
    `538.9 t/s` (`+29.5%`), `pp4@d4096` `58.2` → `125.3 t/s` (`+115.4%`),
    `pp8@d4096` `60.2` → `131.3 t/s` (`+118.2%`); `gemma-3-1b-it` `Q4_K_M` `pp2`
    `53.1` → `201.6 t/s` (`+279.6%`), `pp4` `113.2` → `327.5 t/s` (`+189.3%`),
    `pp8` `86.7` → `176.2 t/s` (`+103.1%`), `pp16` `210.9` → `297.2 t/s`
    (`+40.9%`), `pp4@d4096` `91.9` → `248.7 t/s` (`+170.7%`), `pp4@d8192` `91.7`
    → `234.1 t/s` (`+155.4%`). `infr tune check --dev Vulkan1`
    (`INFR_TOL_REFCACHE=on`) passes every configuration and greedy check on
    `Qwen3-0.6B` and `gemma-3-1b-it` (0 token misses; `Qwen3-0.6B`
    `gpu`/`gpu-ub32` `first logit_dev_max` `0.03424` → `0.03442` vs `0.052`
    while `first kl_max` improved `0.03353` → `0.03337` and
    `decode logit_dev_max` improved `0.01119` → `0.01062`; `gemma-3-1b-it` had
    zero regressions with `gpu`/`gpu-ub32` `prefill kl_mean` improving
    `0.009445` → `0.008699` vs `0.027`; `docs/perf/devices/mx550.md`).
- **4-block K-tiled vectorized staging in `native_gemm_mmq_q5_0.comp` and
  `native_gemm_mmq_q8_0.comp`.** Both shaders now stage 4 K-blocks
  (`BK_BLKS = 4`, 128 elements, `SP = 33`, under 32 KB shared memory with and
  without `ACT_LO`) per barrier with 128-bit `uvec4` activation loads
  (`qa4`/`qlo4`) and word-level block weight loads
  (`arena_word4`/`arena_word2`/`arena_word`, one block per thread per iteration
  with SWAR Q5_0 unpacking, handling any `k % 32 == 0` and both `bd % 4 == 0` /
  `bd % 4 == 2` block alignments) while keeping the exact bit-identical inner
  dp4a and scale-accumulation order. Verified against exact host f64
  decompositions across plain, `-DACT_LO`, and `EXPERT_GRID` (`BM = 64` and
  `BM = 32`) builds at `k = 96, 160, 1152` and `w_base = 0, 32` on both
  `Vulkan0` and `Vulkan1`
  (`kq_gemm_tests::tests::q5_0_and_q8_0_mmq_match_decomposition_across_k_tilings_and_alignments`),
  and 100% bit-identical on `infr tune check` (`INFR_TOL_REFCACHE=on`, `0`
  metric differences across all 164 metrics on each GPU, `PASS`, `0` greedy
  token misses). Means of 3 alternated rounds with round 2 flipped under
  `agent-lock perf` against `0aa27fb7` on `gemma-3-1b-it` `Q4_K_M` (f16 KV):
  - NVIDIA MX550 (`Vulkan1`, driver `620.73.04`): `pp512` `865.7` → `1067.7 t/s`
    (`+23.3%`), `pp8192` `691.5` → `863.9 t/s` (`+24.9%`), `pp16384` `708.4` →
    `866.2 t/s` (`+22.3%`; `docs/perf/devices/mx550.md`).
  - Intel Xe1 (`Vulkan0`, Mesa ANV `26.3.1`): `pp512` `371.8` → `577.5 t/s`
    (`+55.3%`), `pp8192` `320.2` → `462.7 t/s` (`+44.5%`), `pp16384` `288.3` →
    `398.6 t/s` (`+38.3%`; `docs/perf/devices/xe1-anv.md`).
- **Clustered subgroup reduction in `native_mmv_mrow.comp` (`OUTS4`), tunable
  `mmv_mw.min_elems`, and three decode tuning rows for integrated Intel Xe1
  (Mesa 26.3.1 ANV) and NVIDIA MX550 (proprietary driver 620.73.04)** in
  `crates/infr-vulkan/src/tuning/table.toml`. `native_mmv_mrow.comp`'s `OUTS4`
  build replaces its 5-barrier shared-memory reduction tree
  (`part4[4 * MR * 16]`) with `subgroupClusteredAdd(acc[r], 16u)` directly in
  registers (zero barriers and zero shared memory traffic when
  `gl_SubgroupSize >= 16`, plus a single-barrier 8-wide subgroup fallback in
  `part4[4 * MR * 2]`), keeping per-row reduction independent of `pc.rows` and
  passing `ops::tests::subgroup_kernels_are_wave64_safe`. On the MX550
  (`Vulkan1`), `OUTS4` clustered reduction lifts `Qwen3-0.6B` `Q4_K_M` `pp8`
  from `592.5` → `756.7 t/s` (`+27.7%`; `gemma-3-1b-it` `pp4` `354.3` →
  `343.0 t/s`, `-3.2%` within thermal spread). The one-row int8 decode size
  floor in `mmv_mw_choice` is now exposed as **`mmv_mw.min_elems`** (default
  `2097152`, preserving prior behavior on every other GPU; all 12 tuning
  snapshots updated), with three new built-in rows measured over 3 alternated
  rounds with round 2 flipped under `agent-lock perf` (release build of
  `530f02b0` plus Slice 4A, f16 KV):
  - `intel-xe-lp-anv-integrated-mmv-mw-min-elems` (`Vulkan0`,
    `mmv_mw.min_elems = 0`, means of 3 rounds): `gemma-3-1b-it` `Q4_K_M` `tg128`
    `20.2` → `21.5 t/s` (`+6.3%`), `tg64@d4096` `19.8` → `20.9 t/s` (`+5.2%`),
    `tg256@d8192` `19.5` → `20.5 t/s` (`+5.3%`); `Qwen3-0.6B` `Q4_K_M` `tg128`
    `37.1` → `40.6 t/s` (`+9.4%`; `docs/perf/devices/xe1-anv.md`).
  - `intel-xe-lp-anv-integrated-gemv-kq-fma` (`Vulkan0`, `gemv.kq_fma = true`
    over `mmv_mw.min_elems = 0`, means of 3 rounds): `Qwen3-0.6B` `Q4_K_M`
    `tg128` `40.5` → `43.4 t/s` (`+7.1%`), `tg64@d4096` `21.7` → `22.8 t/s`
    (`+4.8%`), `tg256@d8192` `14.4` → `14.8 t/s` (`+2.8%`); `Qwen3-1.7B`
    `Q4_K_M` `tg128` `17.2` → `17.8 t/s` (`+3.7%`), `tg64@d4096` `12.4` →
    `12.8 t/s` (`+3.2%`); `gemma-3-1b-it` `Q4_K_M` `tg128` `21.5` → `21.6 t/s`
    (`+0.3%`). Combined with `mmv_mw.min_elems = 0`,
    `infr tune check --dev Vulkan0` passes every configuration and greedy check
    on `Qwen3-0.6B` and `gemma-3-1b-it` (0 token misses; tolerance movements
    recorded in `table.toml` and `docs/perf/devices/xe1-anv.md`).
  - `nvidia-mx550-mmv-mw-min-elems` (`Vulkan1`, `mmv_mw.min_elems = 0`, means of
    3 rounds): `gemma-3-1b-it` `Q4_K_M` `tg128` `60.9` → `77.1 t/s` (`+26.7%`),
    `tg64@d4096` `58.1` → `73.7 t/s` (`+27.0%`), `tg256@d8192` `57.1` →
    `71.9 t/s` (`+25.9%`), routing `< 2M`-element `Q5_0`/`Q8_0` `q`/`k`/`v`/`o`
    projections onto `native_mmv_mrow_*_o4_m4`. `infr tune check --dev Vulkan1`
    passes every configuration and greedy check on `Qwen3-0.6B` (bit-identical,
    0 metric changes) and `gemma-3-1b-it` (0 token misses; movements within
    bounds in `table.toml` and `docs/perf/devices/mx550.md`).
- **Tunable small-m / deep-KV attention thresholds (`attn_flash.min_head_rows`,
  `attn_flash.min_kv_deep`, `attn_mrows.mode`, `attn_mrows.min_rows`,
  `attn_mrows.min_kv`) and two verified tuning rows for integrated Intel Xe1
  (Mesa 26.3.1 ANV) and NVIDIA MX550 (proprietary driver 620.73.04)** in
  `crates/infr-vulkan/src/tuning/table.toml`. The hardcoded
  `FLASH_MIN_HEAD_ROWS` (`64`), deep-KV flash floor (`8192` in
  `flash_prefill_covers`, `nc_fa_ok`, and `flash_fold_plan`), and
  `batched_attn_ok` heuristic (`rows >= 12`, `kv_len >= 8192`, with
  `attn_mrows.mode` choosing `auto` (the heuristic), `off` or `force`) are now
  Vulkan tuning parameters with identical generic defaults (zero behavior change
  on other GPUs; all 12 tuning snapshots updated). Two new built-in rows
  (measured over 3 alternated rounds with round 2 flipped under
  `agent-lock perf`, release build of `fe731f7f` plus these parameters, f16 KV;
  all 4 GPU attention parity tests —
  `attention_prefill_nc_fa_gqa_is_bit_identical`,
  `attention_prefill_nc_fa_matches_cpu`,
  `attn_kv_split_mrows_masked_nonfinite_v`,
  `attn_partial_mrows_bda_matches_bound` — pass on both GPUs):
  - `intel-xe-lp-anv-integrated-attn-depth-short` (`Vulkan0`,
    `attn_mrows.min_rows = 4`, `attn_mrows.min_kv = 2048`,
    `attn_flash.min_kv_deep = 1024`, `attn_nc_fa.gqa_heads = 2`, means of 3
    rounds): `Qwen3-0.6B` `Q4_K_M` `pp4@d4096` `33.8` → `45.5 t/s` (`+34.6%`),
    `pp8@d4096` `36.3` → `69.8 t/s` (`+92.3%`), `pp16@d4096` `40.3` →
    `138.2 t/s` (`+243.3%`), `pp4@d8192` `18.0` → `26.7 t/s` (`+47.9%`),
    `pp8@d8192` `24.4` → `42.9 t/s` (`+76.0%`), `pp16@d8192` `48.6` → `84.5 t/s`
    (`+73.8%`); `Qwen3-1.7B` `Q4_K_M` `pp4@d8192` `15.7` → `21.7 t/s`
    (`+38.5%`), `pp8@d8192` `18.8` → `28.2 t/s` (`+49.7%`), `pp16@d8192` `37.5`
    → `55.6 t/s` (`+48.2%`); `gemma-3-1b-it` `Q4_K_M` (5:1 SWA, 1 KV head) stays
    flat within noise (`pp4@d8192` `65.2` → `64.6 t/s`, `-1.0%`; `pp8@d8192`
    `61.6` → `61.6 t/s`, `+0.0%`; `pp16@d8192` `124.5` → `124.1 t/s`, `-0.3%`;
    `load@8k` `462.6` → `461.6 t/s`, `-0.2%`; `docs/perf/devices/xe1-anv.md`).
  - `nvidia-mx550-attn-depth-short` (`Vulkan1`, `attn_mrows.min_rows = 2`,
    `attn_mrows.min_kv = 1024`, `attn_nc_fa.gqa_heads = 2`, keeping
    `attn_flash.min_kv_deep = 8192` because `attn_mrows` beat `attn_nc_fa` at
    `d4096`, means of 3 rounds): `Qwen3-0.6B` `Q4_K_M` `pp2@d4096` `111.4` →
    `131.0 t/s` (`+17.6%`), `pp4@d4096` `130.8` → `235.2 t/s` (`+79.8%`),
    `pp8@d4096` `138.1` → `277.3 t/s` (`+100.7%`), `pp16@d4096` `126.8` →
    `247.0 t/s` (`+94.8%`), `load@4k` `584.4` → `586.3 t/s` (`+0.3%`);
    `gemma-3-1b-it` `Q4_K_M` `load@8k` `831.8` → `859.8 t/s` (`+3.4%`),
    `pp4@d8192` `256.5` → `254.8 t/s` (`-0.6%`; `docs/perf/devices/mx550.md`).

### Fixed

- **The GPU tolerance gate's greedy check no longer errors on a recurrent model
  (`qwen35`) whose chained generation ends on an end token.** Such a chain runs
  its remaining steps on the device past the stop, so the session resumes the
  next step from the prefill-boundary snapshot by design, and
  `SeamModel::greedy_tail_vulkan` refused that as a re-prefill, failing the gate
  on a device that chains (Ternary-Bonsai-2-2B on the RX 7900 XTX). It now
  accepts exactly that resume, after a chained generation only, and any other
  reuse is still an error. The check then runs the same generation again with
  end tokens ignored and holds that run's tail row to the per-token path's, so
  what a chain leaves behind is still compared.
- **`infr-gguf` refuses a file whose tensor offsets do not match their computed
  sizes**, by gguf.cpp's rule: tensors in header order, each starting where the
  one before it ends, padded to `general.alignment`, the first at offset 0; and
  each tensor must end inside the file (an `i2_s` tensor occupies `numel/4 + 32`
  bytes, as BitNet's ggml sizes it). Before, `Gguf::open` never compared offsets
  with sizes, so a tensor sized differently from how its producer wrote it
  loaded and decoded its neighbours' bytes without an error. That is what Prism
  ML's older group-128 `*-Q2_0.gguf` Bonsai files did (the `PQ2_0` layout stored
  under type id 42, which is group-64 `Q2_0`; `Ternary-Bonsai-27B-Q2_0` is one):
  they are now refused, and the error names the legacy layout and the group-64
  `*-Q2_0_g64.gguf` file to use instead, as the Prism fork does, also when the
  file's `Q2_0` tensors come last and it only shows as running short. A file out
  of header order, with gaps between tensors, or truncated is refused too;
  llama.cpp refuses the same files.
- **Vulkan `VK_KHR_shader_bfloat16` / `VK_EXT_shader_float8` device enablement
  and E4M3-only `coopmat_f8` selection (`infr-vulkan`)**: decoupled
  `VK_KHR_shader_bfloat16` and `VK_EXT_shader_float8` extension + feature-struct
  enablement on `VkDevice` from `coopmat_bf16.is_some()` /
  `coopmat_f8.is_some()` so scalar/dot `bf16` (`caps.bf16`, `caps.bf16_dot`) and
  `f8` (`caps.f8`) capabilities are genuinely enabled on the logical device
  without requesting `shader*CooperativeMatrix` when cooperative matrix is
  masked off; tightened `coopmat_f8` (`caps::select_coopmat_f8_shape`) to
  require `VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT` on both A and B operands (matching
  `native_gemm_f8cm_q8_0.comp`'s `floate4m3_t`) instead of accepting E5M2-only
  or mixed configs.
- **Near-ceiling Vulkan loads now account for pre-load arena-tail/driver memory
  overhead (`PRELOAD_WEIGHT_OVERHEAD_DIV = 50`, 2%) and the Windows WDDM
  discrete heap budget ceiling (85%) so MoE models page experts instead of
  over-committing resident and clamping 32k context.** `resident_load_held`,
  `paged_load_held`, `dense_stream_load_held`, `moe_expert_budget`,
  `dense_stream_budget_at`, and `dense_stream_spill_budget_at` now include a
  proportional 2% pre-load allowance (`with_preload_weight_overhead` /
  `net_of_preload_weight_overhead`) for BDA first-fit fragmentation tails past
  `weight_arena_floor` and Vulkan driver overhead during weight/arena
  allocation. On Windows WDDM discrete GPUs, `VulkanBackend` also installs an
  85% (`17/20`) per-heap `budget_ceiling` on device-local heaps
  (`wddm_discrete_budget_ceiling`) so pre-load placement, pager sizing, and
  post-load re-clamp do not budget against idle WDDM `heapBudget` (~97% of
  physical VRAM) that dynamically contracts to ~85% under heavy allocation.
  Small models and models with ample headroom remain 100% resident, while
  near-ceiling runs like Qwen3-30B-A3B Q4_K_M at 32k context on a 24 GiB card
  page experts cleanly instead of loading all 48 layers resident and getting
  clamped below 32k by `reclamp_ctx_to_live_room`.
- **An 8–23-row prefill at deep context runs up to 2.2× faster on the coopmat
  flash tier.** Two gates kept those rows on the split-K partial, which profiled
  at 84–92% of a short suffix prefill's device time. Vulkan never aligned its KV
  rows to its own attention tiles, so a 32000-token cache (32024 rows) refused
  the flash tier's padded 32064-row read that Metal's caches already admitted;
  `Backend::kv_row_align` now rounds Vulkan caches to the largest attention
  tile. The flash row floor (`attn_flash.min_rows`) drops from 24 to 8, paired
  with a `rows × KV heads ≥ 64` term, because the fixed per-chunk cost is
  amortized over those tiles. Measured on the RX 7900 XTX under RADV at d=32000,
  pp8 and pp16: Qwen3-0.6B 313.2/294.7 → 341.9/636.0 t/s, Qwen3-1.7B 289.4/288.5
  → 311.3/594.4, Qwen3-8B Q6_K 108.4/137.8 → 116.8/246.3; Qwen3-30B-A3B's 16
  rows 142.7 → 158.4 and its 8 rows (4 KV heads, below the floor) take the
  rows-batched tier (see Changed). The row `radv-igpu-flash-min-rows` holds
  integrated AMD RADV at 24, where flash is 23–28% slower.
- **A 2–8-row prefill at deep context runs up to 90% faster.** The split-K
  attention chunk was capped at 512 keys while the kernel stages 1024, so past a
  16k-token span the chunk stopped growing and the partial count grew instead: a
  short suffix prefill at 32k spent 92% of its device time in `attn_partial_bda`
  (1.49 ms per layer against 82 µs at 4k). The ceiling is now the kernel's own
  stage bound, so the chunk keeps growing with depth. Measured on the RX 7900
  XTX under RADV at d=32000: Qwen3-0.6B pp2/pp4/pp8 179/184/186 → 270/328/317
  t/s, Qwen3-1.7B 164/178/179 → 253/301/290, Qwen3-8B Q6_K 53/60/67 →
  82/112/108, with shallow prefill, decode and the integrated GPU unchanged.
  Rows of 12 or more take the rows-batched `attn_partial_mrows` tier with its
  own fixed chunk (8 or more on a model with few KV heads, see Changed) and are
  unaffected — that row is still 0.37–0.59× of llama.cpp. Only prefill split-K
  takes the 1024-key ceiling: decode split-K keeps 512
  (`ATTN_DECODE_MAX_CHUNK`), which `attn_decode.comp`'s shared score slab holds.
- **Metal's flash prefill no longer turns a row into NaN from a masked key's
  V.** The f16 flash kernels (`attnflash_f16kv`, `attnflash2_f16kv_*`, the C=128
  build) and the q8*0 one multiplied every key of their KV block by P, including
  keys no query row of the tile can read, so a non-finite V there (`0 × inf`)
  poisoned the whole row where the CPU reference never reads it. Those keys now
  stage a V of zero (`flash_v_frag` in `attention.metal`; the staging loop of
  `attnflash2_q8kv_t` in `kv_cache.metal`), and live keys keep their exact f16
  bits, so live rows are unchanged. The rows past the newest key must still
  exist — the K loads read them before any mask applies — but they need not be
  finite. A macOS-only test plants `inf`/`NaN` at those keys (a non-finite block
  scale for q8_0) and asserts a finite result matching the CPU reference, then
  that two different finite values there leave the output bit-identical. Two
  cases stay open and are recorded in the backlog: a key the diagonal masks for
  part of a tile, and the `attnvec*\*` decode family.
- **The default-context fit and the placement that follows it now price the same
  prefill chunk, and a spill is priced from the footprint the retake actually
  holds.** The fit accepted a context if any height on the prefill ladder
  fitted, while placement prices the chunk it runs, so a model whose activation
  or sliding window differs by hundreds of MiB between chunks could have a grant
  below the pager's floors. The paged fit now prices exactly the placement's
  chunk, the streamed fit pins the tallest height its admitted window fits at,
  and the streaming sweep may only lower that pin. Separately, the `Spill` rung
  under `INFR_KV_OVERFLOW` was priced with every expert bank (or every dense
  tensor) resident, refusing a paged or streamed model whose own footprint would
  host the spill; it is now priced from the retake's footprint, with the
  layer-major prefill in its reserve exactly when the dense pager runs.
- **A paged MoE run now promotes layers back into VRAM when room frees.** A run
  that had to page its experts because another process held VRAM pages for its
  whole life, even after that memory returns: measured on the RX 7900 XTX with
  all 48 layers of Qwen3-30B-A3B paged, decode runs at 88.4 t/s against 217.9
  resident (prefill 3793.3 against 3929.2), because a paged layer cannot use the
  decode replay. At the end of a generate call (inside the serve step gate) and
  once between the bench warm-up and its timed reps, the run now checks the room
  freed since it loaded, and promotes the next layer whose banks that room holds
  beside the observed activation peak and a 64 MiB slack — confirmed by a second
  reading 25 ms later, one layer at a time, backing off 5 s after a refused
  allocation and never demoting. It is disarmed on unified memory, without a
  live budget, and under an explicit `INFR_CACHE` (which pins paging). Unlike
  the earlier paged-expert placement, the bench label now reads the live paged
  set, so a partly promoted run says so. When the last paged layer is promoted
  the pager session is dropped entirely and decode replay returns: a recording
  is stamped with the alias map's revision and only the live revision replays,
  so a tape made before a promotion is discarded and the next execute records
  one that is then replayed. Verified end to end on the RX 7900 XTX under Mesa
  RADV 26.3.1: a ballast allocation forces the pager, is dropped, and the next
  call promotes a layer and decodes the same ids as the all-resident run; with
  every layer promoted the session is gone, `decode_replay_ready` is true again,
  and the promoted run replays.
- **A MoE run started right after another infr process exits no longer pages its
  experts for its whole life (or is refused).** The device's free VRAM is
  `heapBudget - heapUsage`, which keeps counting a process that has just exited
  until the driver releases its buffers, so a run reaching the first-load
  placement decision within about 150 ms of another exiting could read the old
  process's 16.7 GB as in use and page every expert layer (848–2999 t/s prefill
  against 4050–4500, 21.7–36.2 t/s decode against 217.5 on Qwen3-30B-A3B, RX
  7900 XTX under RADV), or refuse the run on a smaller card. When — and only
  when — the first reading would page or refuse, placement now re-reads the live
  figure for at most a second and decides on the settled reading; a reading that
  already keeps the experts resident costs no extra read, and a device that
  stays short pages or refuses exactly as before, with a line saying so.
  Verified with twelve back-to-back `pp512` runs on the RX 7900 XTX under Mesa
  RADV 26.3.1: none paged (3910–3944 t/s), one logged the rescue
  (`10.19 GB → 24.88 GB allocatable after 75 ms`); at `INFR_VRAM_LIMIT=10g` the
  wait expires, warns, pages 48/48 and runs at 965.6 t/s as it did before.
- **The bench line and its JSON report the expert placement.** A run now says
  `experts paged N/M` (and `experts_paged`/`expert_layers` in `--json` for a MoE
  model), read off the live pager session, so a paged run labels itself instead
  of looking like a slow resident one.
- **A dense model larger than `INFR_VRAM_LIMIT` now streams its layer weights at
  its default context instead of being refused.** The refusal retake only knew
  the paged-expert fit, which prices expert banks a dense model does not have,
  so a dense model that did not fit resident was refused even though an explicit
  `--ctx` streamed it. The fit now also prices a streamed dense load: the
  tensors no streamable group covers at their arena floor, the streaming arenas'
  slot floor and their upload ring, the upload staging and the post-load
  reserve; a context placement can stream at is served instead. Placement's
  dense streaming budget was aligned to the same terms (arena floor, staging,
  reserve, and the ring `DensePagerSession::new` allocates,
  `max(ring_bytes, 2 · max_slot)`), and a refusal now says whether expert banks
  were paged or layer weights streamed. Measured under Mesa RADV 26.3.1,
  `Qwen3-8B-Q6_K`, `INFR_VRAM_LIMIT=3g`, no `--ctx`: RX 7900 XTX opens 4144
  tokens, the Raphael iGPU 3592, both streaming and decoding.
- **A default context just past the VRAM limit is no longer accepted and then
  refused after the whole weight load.** The paged default-context fit held back
  the resident weights, the pager's arena floor and upload ring, the upload
  staging and the post-load reserve, but placement's pager budget took
  everything left after the dense weights, the KV cache and the activations — so
  the pager arena also spent the staging and reserve the fit had kept for the
  re-clamp, and the room the re-clamp measured came up short by them.
  Placement's budget now holds back the same bytes the fit does (the resident
  weights at the arena floor they commit, the upload staging and the post-load
  reserve), and the fit also holds the pager's upload ring, so the pager gets
  the arena floor the fit priced and the re-clamp keeps the window the clamp
  accepted. Measured on the RX 7900 XTX at `INFR_VRAM_LIMIT=10g` on
  Qwen3-30B-A3B Q4_K_M: the pager budget is 2.80 GB (3.18 GB before), and the
  served window is the 40960 placement want.
- **Vulkan host reads, staged weight uploads and mapped memory follow the
  specification's rules (plan 25 S1).** Every command buffer whose writes the
  host reads now ends with a dependency that makes the GPU's writes available to
  the host (destination stage `HOST`, access `HOST_READ`), which the
  specification requires before the host reads what the device wrote:
  `download`'s staging copy, the logits and ids the runner reads through a
  mapping, and the paged MoE router ids. Each staging-ring copy of a weight load
  ends with a barrier to later compute and copies, and opening a recorder waits
  for the ring's copies still in flight, so nothing recorded inside a
  weight-load scope can read a weight before it lands. A host-accessed
  allocation on memory that is not host-coherent is refused with an error naming
  its flags, and a device-local buffer whose memory is mapped but not coherent
  is filled and read through a staging copy, since nothing flushes or
  invalidates a mapping. Buffers the GPU writes and only the host reads moved
  from `BufferUsage::Staging` to `BufferUsage::Readback`: the speculative-verify
  logits and hidden state, the decode hidden-state tap, the batched prefill's
  logits, the diffusion denoise logits on the CPU and Metal. They now sit in
  host-cached system memory instead of device-local host-visible memory (the BAR
  window on a discrete card, the 256 MiB heap on the Raphael iGPU). Every other
  buffer's placement is unchanged, the paged MoE router ids included (the GPU
  reads them too). The AMD drivers measured worked without these rules; others
  are unmeasured, and one that needs them would have read stale or partial data.
- **An MoE model's default context is sized the way its placement prices it.**
  Before the load, the Vulkan context fit held back a flat
  `max(total / 12, 1 GiB)` for an MoE model, while its placement held back the
  model's activation reserve. On a model whose reserve grows with the context,
  the fit could admit a window at which the placement then paged every expert
  layer. The fit now prices an MoE model as it prices a dense one: the weights
  as the arena commits them, the upload staging, the post-KV reserve and the
  activation reserve on the same chunk ladder (a forced layer-major prefill's
  residual stream included, for dense models too). What users see is the default
  MoE context changing. It is smaller where the reserve grows with the context
  and VRAM is moderate (a gemma-4 MoE, ERNIE-4.5-21B on 16 GB), and larger on
  big cards for head-dim-128 MoE models (Qwen3-MoE, Llama 4 Scout), whose
  reserve is below the old flat share.
- **An MoE model's experts stay resident wherever its own activations leave them
  room.** The Vulkan placement held back a fixed 2 GiB beside an MoE model's
  dense weights and KV cache before keeping its experts resident. That left a 2
  GiB card no room for any expert: the NVIDIA MX550 paged even a few-MB model,
  which then never replays its decode. It now holds back the model's own
  activation reserve at the session's context and prefill chunk, the reserve the
  dense placement charges, expert scratch included. Where the session's chunk
  would page the experts, it takes the tallest shorter chunk that keeps them
  resident, as the dense placement does. At a 1024-row chunk the reserve is
  about 1.51 GB for Llama 4 Scout's shape and 1.03 GB for ERNIE-4.5-21B-A3B's at
  a 32K context. Neither model was re-run on hardware.
- **Gemma models no longer turn NaN on the AMD Windows driver's Raphael
  integrated GPU** when a GELU gate is large. That driver's `tanh` returns NaN
  for a large argument (a gemma-3-1b gate value of 16.8 on real text was
  enough), and one NaN in an early position's K/V spread to every later row.
  Every Vulkan shader that takes a `tanh` (the fused and strided GeGLU and the
  E2B per-layer gate; the logit softcap takes the same clamp) now clamps its
  argument to where `tanh` is already exactly ±1, which changes no value on a
  correct driver.
- **A Vulkan decode no longer changes its bits with the path that ran it.** A
  decode the record-once replay could serve, run on the static per-token path
  instead (`kernels.vulkan.no_replay`, or a paged MoE model, which never
  replays), now takes the replay's own lowering, its E2B gate fusion included.
  Before, its RoPE, KV write and attention kernels were only
  reassociation-equivalent to the replay's, so a paged MoE model's output moved
  with the device's VRAM headroom. Against the static path's own kernels before
  this, Qwen3-0.6B tg64 on that path measured +2.3% at d0 and −1.5% at d4096 on
  the Intel Xe1, and within the noise at d0 and −0.8% at d4096 on the NVIDIA
  MX550; on the RX 7900 XTX +18% at d0 and level at d4096, on the Raphael iGPU
  +8% at d0 and −0.6% at d4096 (both under the AMD Windows driver, three
  alternated rounds). A paged MoE model's decode was not measured. The replayed
  path, the default, is unchanged.
- **A Gemma-4 E2B file whose `per_layer_token_embd.weight` has fewer rows than
  `token_embd.weight` is refused at load**, naming both counts. Every token id
  is gathered from that table, so a short one (llama.cpp's gemma4 loader
  requires `n_vocab` rows) would be read past its end, and the host gather
  panicked on such an id. The host gather also checks each row and errors
  instead of panicking.
- **Multi-GPU runs no longer share memory between GPUs on different drivers.**
  The pipeline, tensor-parallel and expert-parallel transports moved data
  between two GPUs by importing one's dma-buf on the other whenever both offered
  the extensions. Between the NVIDIA proprietary driver and Intel's ANV, the
  import succeeded but using it lost the Intel GPU in one direction and read
  wrong bytes in the other, so a run on such a pair crashed or could compute
  from corrupt data. `p2p_import` now refuses memory from a device on another
  driver, or from one that reports no driver, and each transport stages through
  host RAM instead, as it already did when an import was rejected.
- **A masked key's non-finite V no longer turns a prefill attention row into
  NaN.** A key the causal, window or `kv_len` mask removes gets probability
  exactly 0, but the Vulkan prefill kernels still added `0 · V` for it, and
  `0 · inf` and `0 · NaN` are NaN, so a non-finite V there poisoned rows the CPU
  reference computes finite (it never reads that V). Fixed in full for
  `attn_nc_fa` (every build, `_pvfull` and `_g2`/`_g4` included) and the
  rows-batched split-K pass `attn_partial_mrows` (opt-in,
  `attn_mrows.mode=force`): a row's P·V sum that comes out non-finite is summed
  again with 0 in place of its masked keys' V. Fixed for keys masked for a whole
  tile in the other coopmat prefill kernels, which no longer read V past
  `kv_len`:
  - the flash direct-read arms (`attn_flash`, `attn_flash_warp`,
    `attn_flash_partial`, `attn_flash_reg`, with their `_bm32`, `_br64` and
    `_bda` builds) stage the 16-key V tile that straddles the end of a
    subgroup's live keys through shared memory with zeros, and skip the tiles
    past it: keys at or past `kv_len` (rows a rewind or an earlier, longer
    sequence left) and keys past the causal end of all 16 rows of the subgroup;
  - the flash `-DSTAGE` builds (`attn_flash_partial_stage*`,
    `attn_flash_partial_deq_*`, `attn_flash_warp_deq_*`) zero the keys past the
    last row of the tile;
  - the non-FA P·V (`attn_pv`, `attn_pv_warp`) stages zeros for, and skips the
    blocks of, keys past `kv_len`, past the causal end of all 64 rows of its
    tile, or below their window base.

  The output is bit-identical wherever V is finite (on the flash path up to the
  sign of an exact zero, see `attn_flash_vtile.glsl`). Left open: a key masked
  for some rows of a tile and live for others (a flash subgroup's 16 rows, a
  `-DSTAGE` or `attn_pv` tile's) still multiplies its V by P = 0
  (docs/backlog.md B-MASKED-V-NAN).

- **`Caches::share` no longer counts more users of a cache than there are
  workers.** An instance shared by more processors than the affinity allows was
  divided by its whole sharing count: two workers on two processors of a 16-way
  L3 were each given a sixteenth of it, not half. For prefill, which reads
  `Caches::per_thread`, that share is the L2's: a process allowed one SMT
  sibling of a core had its L2 share halved, now whole, and one allowed two
  E-cores of a four-core cluster had that cluster's share quartered, now halved
  (a hybrid part still takes its smallest share across core types), so prefill
  blocks could be sized for less cache than the process had. `Caches::detect`
  also holds each instance's sharing count to the processors it reports, so a VM
  guest that reports its host's wider cluster no longer overcounts.
- **The Vulkan KV allocation-cost probe measures beside a held allocation.** It
  measured each allocation as the only one in its heap, freeing it before the
  next round, so memory a driver sets up for a heap's first allocation was
  priced into every KV buffer. On the RX 7900 XTX (AMD Windows driver) the probe
  measured about 18 MiB for every allocation while eight live 16-byte KV buffers
  committed 32 KiB, so a cache of small buffers was priced far past what it
  commits and contexts that fit were refused. The probe now holds a warm-up
  allocation of the same size and type while it measures, counts an attempt only
  when its rounds agree and none lies more than `KV_COST_PROBE_MAX_OVER` past
  the allocation's size, and takes the largest of them. Inside one GPU test on
  the same card it had measured 3.85 GiB per buffer, which priced a 2015-token
  cache at 305.94 GB; agreeing rounds can carry such a figure, so the cap, not
  the agreement, refuses it. The cost it derives also no longer reads a driver's
  coarser page for larger allocations as a cost per allocation: the size classes
  split just past a probe a word past 32 KiB where that probe was measured,
  committed less than 64 KiB, and the split prices the probes lower, and the
  overhead is the least any probe committed past its size, which a cost every
  allocation pays can never exceed. That last change is not yet run on the XTX.

## [0.4.0] - 2026-11-30

### Breaking

- **Five public items changed shape.** `infr_llama::grammar::constrained_step`
  is no longer public (`pub(crate)`); `infr_core::initial_submit_dispatch_cap`
  takes `(integrated, slow)` instead of `(integrated)`;
  `infr_vulkan::Recorder::lightning_indexer` takes a trailing
  `block_ratio: u32`; `infr_vulkan::pager::DensePoolSpec` gains a public `dtype`
  field, so a struct literal of it must set it; and
  `infr_core::pager::shapes::Zipf::new` takes its exponent as `u32` instead of
  `f64`.
- **`VulkanN` numbers the Vulkan GPUs only**, so an existing `INFR_DEV` /
  `--dev VulkanN` can name a different GPU than before on a box with a CPU
  device. CPU devices (llvmpipe, lavapipe) are left out of `infr devices`,
  `--dev`/`INFR_DEV`, the discrete-default rule and `VulkanBackend::new_on`, as
  llama.cpp leaves them out; every one seen here (subgroup range 8 to 8) was
  refused by the backend anyway. On a box with a CPU device listed before a GPU,
  that GPU's index drops by one.
- **A `VulkanN` index names the same GPU for the whole process.** The first
  backend creation or `enumerate_devices` takes a snapshot of the GPU list by
  `deviceUUID`, and every later `INFR_DEV=VulkanN`, `new_on(N)` and the discrete
  default resolve through it: the device is found again wherever it now
  enumerates, or the backend fails with "the selected Vulkan device … is no
  longer enumerated". Before, a GPU dropping out of the enumeration mid-run (the
  NVIDIA driver (620.73.04) stops listing its GPU after 21 VkInstance lifetimes
  in one process, which the shared instance under Fixed now avoids) silently
  moved its index, and every index after it, onto another device, llvmpipe
  included. `infr devices` keeps the snapshot's indices and leaves out a GPU
  that has gone, and `infr multi` finds a `MODEL@VulkanN` device by that index.
  A device that reports no UUID keeps its position, and only while the same
  UUID-less device (class and name) is still there; otherwise it is the same
  error.
- **`infr_core::config`'s structs gain public fields**, so a struct literal of
  one must set them or use `..Default::default()`: `CpuCfg` gains
  `prefill_rows`, `prefill_tokens` and `prefill_span` (the prefill `Op::Linear`
  cache-blocking knobs, under Added), `max_tier` and `core_spread`; `DeviceCfg`
  gains `gpu_wait_timeout_ms`; `PagingCfg` gains `early_submit`,
  `layer_major_rows` and `release_uploaded`; `VulkanCfg` gains `force_wave64`,
  `tune`, `tuning` (the new `TuningCfg`) and `vram_limit`; `DebugCfg` gains
  `cpu_op_hash`; and `ServeCfg` gains `allowed_hosts`, `max_body_bytes` and
  `sse_keepalive_secs`. Each is described with its key under Added, except
  `core_spread` (under Changed) and `gpu_wait_timeout_ms` (under Fixed).
- **`infr_llama::GenStats` gains `n_chained` and `decode_chain_allowed`**: the
  tokens that came back from chained decode submits, and the longest chain the
  backend allowed where the runner clamped one (`Backend::max_decode_chain`, the
  smallest it reported over the generation; `None` where no chain was reached).
  A struct literal of it must set them or use `..Default::default()`.
- **The config keys and variables that were aliases of Vulkan tuning parameters
  are removed**, with the fields that held them (`DeviceCfg::subgroup_pref`, and
  `VulkanCfg`'s `canvas_chunk_n`, `flash_bm32`, `flash_min_rows`,
  `flash_splits`, `moe_small_m` and `pv_splits`); set the parameter instead
  (`INFR_TUNE=<param>=<value>`, `[kernels.vulkan.tune]` or
  `--set kernels.vulkan.tune.<param>=<value>`). The old keys are unknown keys
  and the old variables are not read:
  - `device.subgroup_pref` (`INFR_SG`): `device.sg_pref`.
  - The `[kernels.vulkan.gemv]` group, and with it `infr_core::config::GemvCfg`
    and `VulkanCfg::gemv`: `no_rm` (`INFR_NO_GEMV_RM`) is
    `gemv_rm.enabled=false`, `rm` (`INFR_GEMV_RM`) `gemv_rm.rows`, `rm_maxout` /
    `rm_minout` (`INFR_GEMV_RM_MAXOUT` / `_MINOUT`) `gemv_rm.max_out` /
    `min_out`, `no_sg` (`INFR_NO_GEMV_SG`) `gemv_sg.enabled=false`, `no_id_sg`
    (`INFR_NO_GEMV_ID_SG`) `gemv_id_sg.enabled=false`, `sg_minout` / `sg_maxout`
    / `sg_nr` (`INFR_GEMV_SG_MINOUT` / `_MAXOUT` / `INFR_GEMV_SG_NR`)
    `gemv_sg.min_out` / `max_out` / `rows`, and `variant` (`INFR_GEMV_VARIANT`,
    `INFR_NO_GEMV_REG`) `gemv.variant` (`none` for the RM path), which refuses a
    name with no build where the old knob fell back to the RM path.
  - `kernels.vulkan.moe_small_m` (`INFR_MOE_SMALL_M`): `moe.small_m`, which
    refuses a value past 64 where the old knob clamped it.
  - `kernels.vulkan.canvas_chunk_n` (`INFR_CANVAS_CHUNK_N`):
    `attn_canvas.chunks`, which refuses 0 where the old knob floored it at 1.
  - `kernels.vulkan.flash_splits` (`INFR_FLASH_SPLITS`): `attn_flash.splits`.
  - `kernels.vulkan.flash_bm32` (`INFR_FLASH_BM=32`): `attn_flash.force_bm32`.
  - `kernels.vulkan.flash_min_rows` (`INFR_FLASH_MIN_ROWS`):
    `attn_flash.min_rows`.
  - `kernels.vulkan.pv_splits` (`INFR_PV_SPLITS`): `attn_pv.splits`.
  - `kernels.vulkan.mmv_mw_warps` (`INFR_MMV_MW_WARPS`), with
    `VulkanCfg::mmv_mw_warps`: `mmv_mw.warps` (or `mmv_mw.warps@<format>`),
    which no dispatch reads today: the decode always takes the unified rows=1
    kernel.

  `infr_core::config::manifest::Grammar` loses `PresenceClears`, which only
  `INFR_NO_GEMV_REG` used.

- **`kv.force_q8` (`INFR_KV_Q8`) is removed**, with
  `infr_core::config::KvCfg::force_q8`. It made q8_0 the fallback of each KV
  side that named no format; set `q8_0` with `kv.type_k` / `kv.type_v` (or
  `INFR_KV_TYPE_K` / `INFR_KV_TYPE_V`) on each side you had not named instead. A
  named turbo2/3/4 side whose rows cannot hold it but can hold q8_0 now falls
  back to f16, where `force_q8` made it q8_0. The old key is an unknown key and
  the old variable is not read.
- **A tuning row's `match.arch = "AmdRdna3"` no longer matches an RDNA4 card.**
  RDNA4 parts now resolve as the new architecture name `AmdRdna4` (below), so a
  user row written for `AmdRdna3` stops applying to them; a row meant for both
  leaves `arch` out or is written once per name. `infr tune show` prints
  `AmdRdna4` for them in its `device:` and `match:` lines and in the
  `device.arch` field of `--json`. No built-in row matches `AmdRdna3`; two match
  `AmdRdna4`: `amd-proprietary-rdna4-i8cm-kq-off` (under Added) and
  `radv-rdna4-flash-bm32` (under Changed).
- **`Delta` gains `Logprob`** (defined in `infr_chat`, re-exported as
  `infr_engine::Delta`), so an exhaustive match on it must handle the variant.
  It carries one answer token's log probability, emitted ahead of the `Content`
  delta that carries the token's text; reasoning, marker and parsed tool-call
  tokens get none.
- **`infr_server`'s request and sampling types gain public fields.**
  `ChatRequest` gains `min_p`, `logit_bias` (a `LogitBiasArg`), `n`, `logprobs`,
  `top_logprobs` and `response_format`; its `n` and `top_logprobs` are raw JSON
  values validated by `GenParams::from_request`. It does not implement
  `Default`, so a struct literal of it must set every one. `GenParams` gains
  `min_p`, `logit_bias`, `logprobs`, `top_logprobs` and `response_format`, and
  `infr_llama::sampling::RequestSampling` gains `min_p`, `logit_bias` and
  `logprobs`, so a struct literal of either must set them or use
  `..Default::default()`. `infr_llama::sampling::Sampler` gains `min_p`, which a
  struct literal of it must set or take from `..Default::default()`.
- **`infr_server`'s `CompletionChoice` and `ChunkChoice` gain a public
  `logprobs` field**, so a struct literal of them must set it.
- **`infr_server::ChatGenerator::vocab_size`** is a new required method: the
  length of the logits row a `logit_bias` is applied to. The server checks a
  request's `logit_bias` ids against it before generation, so a streaming
  request gets the `400` too; it asks only when the request carries a bias.
- **`infr_llama::ChatModel::generate_constrained`'s default now fails with the
  typed `grammar::ConstraintUnsupported`**, and `ConstraintEnv::constraint`
  fails with `grammar::GrammarRejected` for a schema the grammar engine refuses.
- **The rotary `infr_vulkan::Recorder` methods take a `freqs` buffer** after
  `theta`: `rope`, `rope_f16`, `rope_f16_dyn`, `rope_f16_at`, `rope_f16_dyn_at`,
  every `qk_norm_rope` form and `mla`. Pass the new
  `VulkanBackend::rope_freq_table(theta, rope_dim)` (`qk_rope_dim` for `mla`):
  the device buffer of the CPU reference's per-pair RoPE frequencies
  (`rope_freqs`), built once per (theta, rope width) and kept for the backend's
  life, which the kernels now read instead of deriving them.
- **`infr_core::graph::Op` gains `AttnTemp`, `GatherRows`, `HeadGate`,
  `ShortConv` and `MoeRoute`**, so an exhaustive match on `Op` must handle them.
  The first four are described under Added. `MoeRoute` is the selection half of
  `Op::MoeFfn` on its own, for the tolerance harness's teacher-forced runs; no
  generation path emits it.
- **`Op::Attention` gains `comp` and `Op::LightningIndexer` gains
  `block_ratio`**, so a literal of either variant must set them: `comp: None`
  and `block_ratio: 1` build the graph 0.3.0 built, with the same bits (DeepSeek
  V4's compressed segment, under Added). `Op::Attention::key_bias` and
  `Op::Mla::key_bias` must now be exactly `[rows, kv_len]` f32
  (`infr_core::graph::check_score_bias`): a longer one was read at the wrong row
  offset. `Op::LightningIndexer` and `Op::TopkMask` refuse `kv_len` or
  `top_k` 0.
- **`infr_llama::Config` gains public fields**, so a struct literal of it must
  set them or use `..Default::default()`: `attn_temp_scale` and
  `attn_temp_floor_scale` (Mistral-Large-3's attention temperature); `lfm3`,
  `shortconv_layers`, `shortconv_l_cache`, `swa_layers` (a per-layer window
  pattern `is_swa_layer` answers from) and `sandwich_norm`, with the new methods
  `is_shortconv_layer`, `is_recurrent_layer`, `has_recurrent_state` and
  `recurrent_state_elems` (LFM3); and `optional_router_bias`, whether the arch's
  reference loads `blk.N.exp_probs_b.bias` as optional on its MoE layers
  (deepseek2 and ernie4_5-moe).
- **`infr_core::budget::reserve_bytes` takes only the override.** It returns
  `kv.overflow_reserve_mb` in bytes, `0` when unset, where it took the device's
  total memory and defaulted to max(12% of it, 2 GiB).
- **`infr serve` checks the `Host` header on a keyless loopback server.** A
  request whose `Host` is not a loopback name (`localhost`, `*.localhost`,
  `127.0.0.1`, `[::1]`, or the bind host, on any port) now gets a `403` naming
  `serve.allowed_hosts`. A same-host reverse proxy that forwards the public
  hostname, or a container reaching the server as `host.docker.internal`, must
  list that name in `serve.allowed_hosts` (`INFR_SERVE_ALLOWED_HOSTS`), set an
  API key, or set `["*"]`. A request with no `Host` passes. `/health` is never
  checked.
- **`infr serve` answers `n > 1` with a `400`** saying it is not supported,
  instead of returning one choice as if the request had been honoured. `n: 1`
  and `null` are accepted, and a whole-number float (`n: 1.0`) reads as that
  integer; any other non-integer `n` or `top_logprobs` is a `400` naming the
  parameter.
- **`strftime_now` in chat templates is formatted by the C library, and accepts
  fewer conversions.** The date a template stamps (Llama 3.x and SmolLM3 write
  `Today Date:` with it) now comes from the C library's local-time conversion
  and `strftime`, as llama.cpp's does; the `chrono` crate, flagged unmaintained
  by RUSTSEC-2026-0543, is no longer a dependency. Accepted: literal text, `%%`,
  the C99 conversions
  `%a %A %b %B %c %C %d %D %e %F %g %G %h %H %I %j %m %M %n %p %r %R %S %t %T %u %U %V %w %W %x %X %y %Y %z %Z`,
  and `%-` (no padding) before a numeric one. Those render as before, in English
  whatever the system locale, except `%Z`, which is now the zone's name as the C
  library gives it (`PST`, or `Pacific Standard Time` on Windows) where it used
  to be the UTC offset (`-08:00`); on Windows a localized zone name that is not
  UTF-8 in the system's ANSI code page makes `%Z` a template error. No longer
  accepted, and a template error as any unknown conversion already was: `%q`,
  `%v`, `%k`, `%l`, `%P`, `%s`, `%+`, the fractional seconds (`%f`, `%.f`,
  `%.3f`, `%3f` and the like), `%:z` and its longer forms, `%#z`, and the
  padding flags `%_` and `%0`. A format longer than 1024 bytes is also a
  template error. The error message now names the conversion at fault.

- **Host paging API.** `infr_cpu::paged::plan_pools` takes the model's weights
  as `Pageable`s (size and read pattern, an expert bank's with its layer)
  instead of `TensorInfo`s; `PoolPlan` gains a public `experts` field, so struct
  literals of it must set one; `PagedWeights::pool_stats` returns `PoolReport`s;
  `infr_core::hostmem::cpu_arena_plan` takes the run's `committed` host bytes,
  and `infr_core::hostmem::streaming_arena_plan` takes them between `unified`
  and `pageable`, which an automatic arena is sized after (a Vulkan session's KV
  cache spilled to system RAM); `HostPagerStats` gains `read_ns`, `rereads` and
  `reread_ns`, so struct literals of it must set them;
  `infr_core::pager::trace::Call` gains a `Demote` variant (trace op `d`), so an
  exhaustive match on it must handle one. New: `PagedWeights::register_experts`
  / `pin_expert`, `CpuBackend::paged_experts_weight`,
  `infr_cpu::q4k_expert_repack_available`, `infr_core::blockio::IO_FANOUT` and
  `HANDLES_PER_FILE` are public.

- **`infr_vulkan::VramInfo` gains `limited_from`** and **`DeviceInfo` gains
  `vram_limit`**, both public, so struct literals of either must set them (both
  structs have only public fields, so callers can build them).

- **`infr_vulkan::DeviceClass` and `infr_vulkan::device_class()` are removed.**
  The process-wide record of the first Vulkan device's class is gone; a
  backend's class is its `Capabilities::integrated` and
  `Capabilities::compute_units` (`Backend::capabilities`), which is what the
  seam now sizes the default prefill chunk from.

- **Weight files are read through the descriptors the model was mapped from.**
  `infr_gguf::Gguf::shards` is replaced by `Gguf::shard_handles`, which returns
  each shard's open `File`, path and `infr_core::blockio::FileStamp` (its length
  and mtime when it was mapped) as an `infr_core::blockio::ShardHandle`.
  `infr_core::blockio::FileBlockIo::open_shards` is replaced by
  `FileBlockIo::from_handles`, and `FileBlockIo::verify_unchanged` is removed:
  every block read now checks the file itself. `WeightWatch::check` now says
  "modification time moved, size unchanged" where it said "contents were
  rewritten in place". New: `infr_plat::fileio::reopen_for_reads`,
  `infr_gguf::watch::WeightWatch::for_model`, which watches a loaded `Gguf`'s
  own files against the stamps it took when mapping them.

### Added

- **Weight-residency hints and demotion in the host pager.** New:
  `infr_cpu::paged::expert_insert`, which takes the graph's
  `infr_core::graph::WeightReuse`; `Graph::weight_reuse`, `Graph::touched`,
  `Pager::demote`, `HostPager::demote`,
  `PagedWeights::{pin_as, demote, demote_experts, streams, done_keep_share}`,
  `paged::{whole_insert, done_keep, DONE_KEEP_EXPERTS}`, `Backend::host_streams`
  (default `false`) and `sim::Policy::demote` (default no-op). A cloned `Graph`
  does not carry its memoized handle sets, `Graph::push` resets them, and a
  query after the public `ops` changed length panics.
- **`infr_server::ContextLengthExceeded::prompt_too_long` and
  `reply_too_long`**, which word a context overflow caused by the prompt or by
  the reply budget, naming the request field (`"messages"` or `"prompt"`).

- **`INFR_PROF_OPS` says when it timed nothing.** Vulkan decode replays a
  recording that carries no timestamps, so a decode run printed no profile and
  no reason. Now the first replayed forward under `prof.ops` logs one warning
  naming `INFR_SEAM_NO_REPLAY=1`, which times decode. With `prof.ops` on, the
  exit report of a command that runs a model (`run`, `serve`, `multi`, `bench`,
  `tune check`, and `compare` for a diffusion-gemma model, the one it measures
  in its own process) prints `== per-op device report: empty. …` with the reason
  when it has no rows, on every backend (also on Metal without
  `prof.metal_device_time`, which used to print nothing), and a line under its
  table counting the replayed forwards it is missing when it has some: decode
  steps and MTP draft-head forwards. The `INFR_PROF_OUT` JSON gains an
  `untimed_replays` count, and is now written for a profiled run that timed
  nothing. New public functions carry it: `infr_core::prof::note_untimed_replay`
  and, in `infr_prof_rt`, `arm_device_report` and `note_untimed_replay`.
- **The int8 cooperative-matrix GEMMs have a build for RDNA4's accumulator
  layout.** The init-time layout probe (`coopmat_i8_layout.comp`) now writes
  every lane's raw accumulator components, and the host decodes them and names
  the layout: RDNA3's, where component `i` of lane `l` is row `2*i + (l>>4)`, or
  gfx12's, where it is row `8*(l>>4) + i` (the column is `l&15` in both). The RX
  9060 XT's readback under Mesa RADV 25.3.5 is the gfx12 layout, and the AMD
  Windows driver 2.0.416 refused the old probe at the same element. Each int8
  coopmat GEMM (`native_gemm_i8cm_q8_0` with its row-scale and arena-addressed
  builds, and the six `native_gemm_i8cm_q4k/q5k/q6k_l/_m`) gains a `_gfx12`
  build (`-DI8CM_GFX12`), which the recorder dispatches when the probe found
  that layout; the startup log names the layout it verified. Any other layout
  still refuses the tier. The RDNA3 SPIR-V is byte-identical to before. RDNA4
  does not take these GEMMs by default: the Q8_0 one stays behind
  `INFR_I8_COOPMAT=1`, the K-quant one's `gemm_i8cm_kq.enabled` stays off under
  RADV, and a new built-in row, `amd-proprietary-rdna4-i8cm-kq-off`, keeps it
  off under the AMD proprietary driver, whose driver-wide
  `amd-proprietary-i8cm-kq` row was measured on RDNA3 only.
  `INFR_TUNE=gemm_i8cm_kq.enabled=true` opts in. One exception: an RDNA4 card
  whose driver predates `VK_EXT_shader_float8` classifies as `AmdRdna3`, so
  under the AMD proprietary driver `amd-proprietary-i8cm-kq` turns the K-quant
  GEMM on there, in the gfx12 build. Its numbers are right, since the probe
  picks the build, but its speed is unmeasured. New
  `VulkanBackend::int8_coopmat_gfx12` says which build a backend dispatches, for
  tests that assert the kernel a Linear took.
- **`infr_plat::cache`: the host's data caches.** `Caches::detect` reads each
  cache level's size and the logical processors sharing each instance from the
  OS (`GetLogicalProcessorInformationEx` on Windows, `/sys/devices/system/cpu`
  on Linux, `sysctlbyname` on macOS, per performance level on Apple silicon),
  then from CPUID leaf 4 / `0x8000001D` on x86, then falls back to a stated 32
  KiB L1d and 256 KiB L2 per processor; `Caches::source` says which answered.
  `Caches::share` gives the bytes of a level one of _n_ worker threads gets: an
  instance is divided among the workers spread over it (both SMT siblings
  working halve a core's L1d and L2), and a hybrid part answers with its smaller
  core type's share. `infr_plat::cpu::allowed_logical` counts the processors
  inside the process affinity, which `std::thread::available_parallelism` does
  not read on Windows.
- **`kernels.cpu.prefill_rows`, `prefill_tokens` and `prefill_span`**
  (`INFR_CPU_PREFILL_ROWS`, `INFR_CPU_PREFILL_TOKENS`, `INFR_CPU_PREFILL_SPAN`)
  force the CPU prefill `Op::Linear` cache blocking (below, under Changed): the
  weight rows a task holds, the tokens it runs over them at a time, and the
  tokens one pass over the whole weight takes. Unset, each is sized from the
  caches. They change speed only.
- **Tuning parameter `attn_nc_fa.pv_unroll8`: the P·V loop shape of the Vulkan
  non-coopmat flash prefill attention.** On, the default on every device,
  `attn_nc_fa_hd128`, `_hd256` and `_hd512` unroll the P·V loop `PV_UNROLL` keys
  at a time inside a loop the driver must not unroll (below, under Changed).
  Off, they take `_pvfull` twins built with `-DPV_FULL_UNROLL`, which run the
  plain loop over a block's keys that the driver may unroll whole, as before
  PR 123. `INFR_TUNE=attn_nc_fa.pv_unroll8=false` (or
  `--set kernels.vulkan.tune.attn_nc_fa.pv_unroll8=false`) turns it off; no
  table row sets it.
- **Tuning parameter `gemm.dp4a_kq`: the dp4a K-quant prefill GEMM, per device
  class.** It decides whether the non-coopmat tier's Q4*K, Q5_K and Q6_K prefill
  GEMMs above the dp4a tile's row floor (`DP4A_KQ_MIN_ROWS`) take the
  register-blocked `native_gemm_dp4a_kq.comp` or the per-dtype
  `native_gemm_mmq*\*` tile, on one int8 code or two (`gemm.mmq_lo`) alike, so a
  tuning-table row can turn it off for a device class. On by default, as before,
  except on integrated Intel Xe1 under Mesa ANV, where a row turns it off (see
  Changed). `INFR_TUNE=gemm.dp4a_kq=false` turns it off.
- **Tuning parameter `mmv_mrow.q4k_packed_meta`: packed Q4_K header loads in the
  four-output int8 decode GEMV.** It selects a twin of `native_mmv_mrow_q4k_o4`,
  `_o4_m4` and `_o4_m4_res` that reads each super-block header with one 16-byte
  load instead of six or eight byte reads (two each for `d` and `dmin`, then two
  or four scale bytes, by sub-block); the output is bit-identical. On by default
  on AMD RDNA2 integrated GPUs under the AMD Windows driver and RADV, through
  two tuning-table rows; the generic default is off. It reaches the four-output
  builds only, which a discrete GPU takes below `mmv_mrow.o4_max_in_f` and an
  integrated GPU at every width. On the Ryzen integrated GPU under the AMD
  Windows driver it makes Qwen3 Q4_K_M decode 5.7% to 20.7% faster; on an RX
  7900 XTX and an RX 580 it changes decode by at most 0.4%.
  `INFR_TUNE=mmv_mrow.q4k_packed_meta=true|false` sets it either way. Figures in
  `docs/perf/vulkan-q4k-packed-meta.md`.
- **Tuning parameter `gemm.mmq_lo`: two int8 codes per activation in the Vulkan
  non-coopmat tier's prefill GEMMs.** On a device without cooperative matrices
  but with a packed int8 dot, every quantized `Linear` of a prefill chunk runs
  its `mmq` or dp4a K-quant GEMM on one 8-bit code per activation, which puts
  gemma-3's int8 runs outside their tolerance rows on some devices. With the
  parameter on, the quantizer also writes a second code for what the first
  leaves, and the GEMMs dot both against each staged weight tile: about 16-bit
  activation precision. The quantizer rounds each block sum to f16 on its bits,
  so the part of the sum the f16 store loses still reaches the GEMMs on a driver
  that folds an f16 round trip back to f32 (Mesa's, on Intel). The prefill cost
  is measured in `docs/gpu-tolerance.md` ("Two int8 codes per activation"). Off
  by default, except on integrated Intel Xe1 under Mesa ANV, where the class row
  `intel-xe-lp-anv-integrated-mmq-lo` turns it on because one code was measured
  outside the bounds there (see Changed); `INFR_TUNE=gemm.mmq_lo=true` or
  `--set kernels.vulkan.tune.gemm.mmq_lo=true` turns it on. Cooperative-matrix
  devices and the decode GEMVs are unchanged either way.
- **`infr_plat::mem::total`**, the host's physical memory (`MemTotal` on Linux,
  `ullTotalPhys` on Windows, `hw.memsize` on macOS, `None` elsewhere). The GPU
  model tests on an integrated GPU use it to size the host memory they leave
  free: the smaller of the fixed margin and a quarter of total memory, so a 16
  GB laptop runs them on small models instead of skipping every one.
- **The GPU tolerance gate caches its CPU reference on disk**
  (`infr_llama::tolerance::oracle`, `docs/gpu-tolerance.md` "The reference
  cache"). The `gpu_seam_tolerance_*` cases read it through the new
  `gate::check_cached`; `INFR_TOL_REFCACHE` (`on` by default, `off`, `verify`,
  `refresh`, `clear`) picks what a lookup does, and it is off when `CI` is set.
  A cache that cannot be opened (a read-only or full cache directory) is
  reported in one line and the gate runs without it. Entries live under
  `~/.cache/infr/tolerance-reference`, one directory per build-time fingerprint
  of the CPU reference's crates and build settings, each keyed by a hash of
  every model shard, the run's inputs and the engine configuration; a served
  reference is recomputed once per case and compared bit for bit. Each gate
  case, and `infr tune check`, now logs the seconds the reference spent hashing
  the weights, computing and reading. The envelope
  `infr_core::kernel_cache::KernelCache` writes is now also public: `seal`,
  `unseal` (refusing with the new `Rejected`), `sealed_header`, `sealed_parts`,
  `write_sealed`, and the constants `FORMAT_VERSION` and `HEADER_LEN`, with
  `KernelCache`'s file format unchanged.
- **`POST /v1/completions`**, the legacy OpenAI text-completion endpoint: a raw
  prompt continued without a chat template, which is what FIM
  (`<|fim_prefix|>…`) and autocompletion clients speak. It takes `prompt` as a
  string or a one-element array, and supports `stream`, `stop`, `echo`,
  `stream_options.include_usage`, the usual sampling fields and request-level
  `logit_bias`; `-1` for `max_tokens` or `seed` means unset, as on the chat
  route, and `user` is accepted and ignored. It shares the chat route's
  validation, typed `400` bodies, preparation bound, queue accounting, deadline
  and client-hangup cancellation; `usage.prompt_tokens` counts the whole prompt,
  KV-cache hits included. A prompt that is no tokens at all, and one longer than
  the model's context, answer `400` naming `prompt`, before the request queues
  when the backend can count the prompt (the second with
  `context_length_exceeded`, the limit and the prompt's token count). A
  generator signals an empty prompt with the new
  `infr_server::ParamError::empty_prompt`, the same `400`. `suffix`, token-array
  prompts, `n > 1` and `best_of > 1` answer `400`. The route is always
  registered — it cannot be switched off in the configuration. A generator
  serves it through the new defaulted `infr_server::ChatGenerator::complete`
  (default: a `400` naming `model`) and `prepare_completion`, which counts the
  prompt before a slot is taken.
- **OpenAI `logprobs` and `top_logprobs` on both generation endpoints**, in the
  chat response shape (`logprobs.content[]`, on `/v1/completions` too rather
  than the legacy `tokens`/`token_logprobs` arrays) and streaming: each returned
  token's log probability and its most likely alternatives, the log-softmax of
  the model's logits row after `logit_bias` and the penalties, before
  temperature and the truncating samplers (llama.cpp's server reports from the
  raw logits instead, without bias or penalties). `top_logprobs` defaults to 20
  when absent, as in llama.cpp, and `top_logprobs: 0` returns entries with no
  alternatives; on `/v1/completions` the legacy integer spelling
  (`"logprobs": 5`) is accepted as that count, `0` included. The entries cover
  exactly the returned text: a stop sequence's tokens get none, a token a stop
  sequence cut keeps its whole-token entry, reasoning and parsed tool calls are
  not in `content` and get none (prose around a call keeps its tokens' entries),
  nor does a special token the reply leaves out; echoed prompt text has none
  either. A value with no finite logarithm is reported as the lowest finite
  float, as llama.cpp does, never as `null`. A request that asks for them reads
  the full logits row back each token and takes the host sampling path, with GPU
  sampling and MTP off: it is slower, greedy output is the same, and a sampled
  request draws from the same distribution but, on a backend that samples on the
  GPU or runs MTP, may not reproduce the tokens a seed gives without `logprobs`.
  A backend that cannot report them (the Metal backends served on macOS,
  diffusion) answers `400` naming `logprobs`, as does a grammar-constrained
  request (`tool_choice` or `response_format`), whose constrained decode has no
  tap. New public API: `infr_engine::{TokenLogprob, TokenLogprobAlt}`,
  `ChatStream::push_with_logprobs`,
  `infr_server::{ChatLogprobs, ChatTokenLogprob, ChatTokenLogprobAlt, LogprobStops, TokenText}`,
  the `ChatGenerator` methods `supports_logprobs` and `complete_with_logprobs`
  (both with defaults), `RequestCtx::{push_logprob, take_logprobs}` and
  `OaiRenderer::{token_text, token_is_hidden}`.
- **The Vulkan tuning parameter `quant_q8.experts_hi`** (on by default, see
  Changed). With it on, a MoE model's batched prefill quantizes the routed
  experts' activations with an outlier-aware int8 quantizer: a 32-element block
  whose largest value stands over 16 times above the rest is quantized on the
  scale of the rest, and that value's remainder is carried in f32 and added back
  in the expert GEMM. Q4_K and Q6_K expert weights only, resident (not paged)
  experts only; another format keeps the shipped quantizer for its stage. A
  block that splits is marked by the sign bit of its f16 scale, so the expert
  GEMMs read a remainder only for those blocks; decode is unchanged. What it
  buys in accuracy and costs in prefill is under Changed
  (`docs/gpu-tolerance.md`, "The routed experts' outlier quantizer").
  `Recorder::quant_q8_with`, `quant_q8_gather_with` and
  `matmul_mmq_experts_with` take the carried remainders as an `Option`.
- **The Vulkan tuning parameter `mmv_mw.moe_float`** (on by default, see
  Changed). With it on, a model with routed experts runs every one-row `Linear`
  (attention, shared expert, LM head) on the dequantizing float GEMVs instead of
  the int8 ones, exactly as `kernels.vulkan.mmv_mw = false` does for every
  model; a dense model is unchanged. It brings a MoE model's decode closer to
  the CPU reference (`docs/gpu-tolerance.md`, "(d) The dense decode GEMVs on
  float"); its decode cost is under Changed.
- **The Vulkan tuning parameter `device.i8_dot`** (on by default). Off, the
  device takes none of the packed int8 dot kernels (the dp4a decode GEMVs and
  prefill GEMMs, and every other arm gated on `caps.i8_dot`) and runs what a
  device without the dot runs. It is ANDed with `kernels.vulkan.i8_dot`
  (`INFR_NO_I8DOT`), which keeps working: either one off is enough. Unlike that
  switch it leaves `VK_KHR_shader_integer_dot_product` enabled on the device,
  and the `dot_accelerated` device fact still reports the driver's answer. Set
  it with `INFR_TUNE=device.i8_dot=true` or
  `--set kernels.vulkan.tune.device.i8_dot=true`.
- **`Op::AttnTemp`** on the CPU, Vulkan and Metal backends: llama.cpp's
  position-dependent attention temperature (`llm_graph_input_attn_temp`), which
  scales each row by `ln(floor((pos + offset) / floor_scale) + 1) * scale + 1`.
  Mistral-Large-3 emits it (below). A graph holding it does not take the Vulkan
  or Metal decode replay, since its position is baked in; a DeepSeek MLA model's
  decode does not replay on either backend anyway. The Metal kernel has never
  been compiled or run: MSL is compiled at run time on a Mac, and only the Rust
  side of the Metal backend has been type-checked.
- **DeepSeek-family files whose YaRN magnitude is not 1 load and run.** ggml's
  rope scales the rotary halves of the MLA query and key (and V3.2's indexer
  query and key) by that magnitude; infr now multiplies the query's rotary
  columns by its square, which gives the same scores. 0.3.0 refused these files.
  Every published DeepSeek V2, V3, V3.2, Kimi K2 and Mistral-Large-3 file has
  magnitude 1 and builds the same graph as before.
- **`Backend::set_kv_spill_reserve`** and **`Backend::kv_spill_armed`**; on
  Vulkan **`kv_spill_armed`**, **`kv_stays_in_vram`**, **`kv_vram_bytes`**,
  **`kv_overflow_vram_cap`** and **`VulkanBackend::kv_spill_counts`**; and
  **`infr_core::hostmem::spare_bytes`**: the device memory a `kv.overflow` spill
  must leave free (default no-op), whether a backend spills at all (not on
  unified memory, nor without a live memory budget), the placement rule a KV
  buffer is placed by under it and the bytes of a whole cache it keeps in device
  memory, the `kv.overflow_vram_mb` cap in bytes, where the backend has placed
  its KV buffers so far, and the host memory a run may take beside the headroom
  host arenas leave (`auto_arena_bytes` without its worth-building floor).
- **`infr_vulkan::VulkanBackend::weight_load_cost`** returns a `WeightLoadCost`:
  the resident weight arena's upload alignment and block size, and the upload
  staging ring's bytes where the device's budget counts them, which the context
  fit prices before a load.
- **`INFR_VRAM_LIMIT` (`kernels.vulkan.vram_limit`): run as if the GPU had less
  memory.** A size (`4g`, `1536m`, or a percentage) that caps the total and free
  memory a Vulkan device reports, so the context fit, the KV format rungs, the
  placement budgets and the allocation guard all decide as they would on a
  device that small, on the real GPU. It only lowers: a limit at or above the
  device's memory does nothing. It applies to each device a run opens, to the
  figure the guard counts there (every heap on an integrated GPU).
  `infr devices` prints the limit under each device it lowers, the startup log
  says what a run budgets against beside the device's own figure, and a guard
  refusal under a limit names both, as do the `ctx clamp` warning and the "no
  usable KV cache fits" refusal. Zero, or a value that is not a size, is an
  error. For testing memory pressure. With debug logging on, the
  `KV cache allocated` line now also prints `kv_committed_bytes`, what the KV
  allocation took from the device's budget. New: `VramInfo::limit_note`.

- **`infr tune check <model>`: is this GPU still within tolerance of the CPU
  reference?** It scores a Vulkan device, under the tuning in effect (table
  rows, the tuning file, `INFR_TUNE`, `--set kernels.vulkan.tune.…`), against
  the CPU reference on a model that has rows in the GPU tolerance table, and
  prints every limit with the measured value, its bound and a verdict: the
  logits at every position of the gate's prompts, in each of the model's gate
  configurations, then the device's greedy decode held to its per-token path and
  its tokens to the reference. It is the evaluation the `gpu_seam_tolerance_*`
  tests run, for a changed tuning parameter or a new driver, without the test
  suite. The report also says which of your settings a configuration ran without
  (each configuration sets the ones it is about), what the verdict does not
  cover on the device (a run whose backend allowed no chain has no chained
  decode to compare), and which row it matched: rows are found by the GGUF's
  file name alone, so a renamed or re-quantized file is scored against another
  file's rows, and only a float file under a quantized model's name (or the
  reverse) is refused. `--json` prints one document; the exit status is 0 within
  tolerance, 3 outside it, 1 when the check could not run (a model with no row
  is an error, never a pass, and is refused before any download when the
  reference names its file) and 2 on a usage error. `--against cpu-reference` is
  the default and the only reference. A `gpu` or `gpu-ub32` run on a device that
  uses no packed int8 dot adds a `not_exercised` line, since its Int8 row was
  met by the float kernels; the diagnosis configurations (`DIAGNOSIS_CONFIGS`),
  which split the int8 kernels, set `device.i8_dot` on over any lower layer. See
  `docs/gpu-tolerance.md`, "The command". For developers, the evaluation is
  public as `infr_llama::tolerance::gate` and `infr_llama::tolerance::greedy`,
  with `SeamModel::engine_config`, `tolerance::lookup` and
  `tolerance::{Check, Limit}`.
- **`response_format` is enforced by `infr serve`.** `{"type":"json_object"}`
  constrains the reply to a JSON object and
  `{"type":"json_schema","json_schema":{"schema":…}}` to that schema, streamed
  or not, through the grammar engine that already forces tool calls. With tools
  offered and `tool_choice` unset or `auto`, the model may answer in the format
  or call a tool; a forced `tool_choice` wins; `none` leaves only the format. A
  `json_schema` with no schema means any JSON value, and `oneOf` is read as
  `anyOf`. Thinking is switched off for such a request. A number the schema
  leaves unbounded is limited in length and exponent form is not produced, so a
  reply cannot run digits to `max_tokens`; strings and nesting are not bounded.
  A type infr does not know, a schema the grammar engine cannot enforce or a
  backend that cannot constrain (DiffusionGemma, a Metal speculative draft) is a
  `400` naming the field. It was accepted and ignored before.
- **Schemas are checked before they reach the grammar engine**, for
  `response_format` and for every tool's `parameters`. A `400` naming the field
  now answers: a schema nested too deep counting the references it follows, or
  with too many references or values (a long `$ref` chain in a small request
  used to overflow the compiler's stack and take the server down); a `$ref` that
  is not a plain local pointer (`#` or `#/…`), and `$id`, `$anchor` and the
  dynamic and recursive reference keywords; a `$schema` other than draft-06,
  draft-07, 2019-09 or 2020-12; a keyword the engine does not implement, such as
  `not` or `if`; a `multipleOf` too fine or too large for it to match, alone or
  combined with another in the same schema; and an integer bound past what its
  arithmetic holds. Grammars compile on a thread with its own large stack.
- **`serve.allowed_hosts`, `serve.sse_keepalive_secs`, `serve.max_body_bytes`**
  (`INFR_SERVE_ALLOWED_HOSTS`, `INFR_SERVE_SSE_KEEPALIVE_SECS`,
  `INFR_SERVE_MAX_BODY_BYTES`). The first extends or disables the `Host` check
  above; an entry that could never match stops the server at startup. The second
  sets how long a streamed reply may stay silent before the server sends an SSE
  comment line, so an idle-timeout proxy does not cut a long prefill; it is on
  by default and `0` turns it off. The third is the largest request body
  accepted, defaulting to the limit that already applied.
- **A request is prepared before it takes a slot.** New defaulted
  `infr_server::ChatGenerator::prepare` and `chat_prepared`, with
  `PreparedRequest`: the prompt is rendered and counted and any grammar built
  once, up front, and generation starts from that result. A generator that
  implements only `chat` keeps working. New in `infr_llama`:
  `ChatModel::supports_constraint` and `max_prompt_tokens` (both defaulted),
  `ToolConstrainer::response_constraint`, `grammar::forces_tool_call`, and
  `OaiRenderer::{render_no_think, response_constraint, count_tokens}`; in
  `infr_chat`, `render_chat_oai_thinking` and a public `thinking_enabled`.

- **Tuning parameter `queue.family`: which queue family inference submits on,
  `auto` by default.** Three values. `auto` takes a COMPUTE-only queue family
  where the device has one that writes timestamps (amdgpu's `comp` rings), and
  otherwise the universal family. `compute` asks for the COMPUTE-only family and
  warns, saying why, when it has to fall back. `graphics` always takes the
  universal family, the one the compositor renders its frames on. The point of
  the default is a desktop that stays responsive while a long forward runs: on
  an RX 580 under RADV with zeta-2.1 Q4_K_M, glxgears held 130 fps through a
  prefill that used to drop it to 7 (153 → 166 tok/s prefill, 31.2 → 30.7 tok/s
  decode; the contributor's figures, PR 106). `auto` is the default on every
  discrete GPU, and on an integrated GPU under the AMD Windows driver, where it
  was measured; an integrated GPU under any other driver defaults to `graphics`,
  because the `comp` ring's hang budget measured tighter on one under RADV. What
  the compute-only family costs on the devices measured here, Qwen3-1.7B Q4_K_M
  under the AMD Windows driver with a desktop running: on the RX 7900 XTX tg128
  474.86 → 454.79 t/s (-4.2%) and pp512 11611.42 → 11482.28 t/s (-1.1%); on a
  Ryzen integrated GPU nothing measurable (tg128 27.12 → 27.12, pp512 230.94 →
  230.84). Desktop responsiveness itself was not measured here. Set it in the
  config file (`"queue.family" = "graphics"` under `[kernels.vulkan.tune]`), in
  the environment (`INFR_TUNE=queue.family=graphics`) or on the command line
  (`--set kernels.vulkan.tune.queue.family=graphics`, on `infr run`, `bench`,
  `serve` and `tune show`); any other word is an error that lists the three.
  `infr tune show` prints the value, where it came from and the family picked,
  and the startup log says the same. A COMPUTE-only family that writes no
  timestamps is passed over for the universal one, with a warning, since the
  submit splitter, the work bound, the dropped-work check and `INFR_PROF_OPS`
  read timestamps from the submit queue; it is taken only where no other family
  can compute. The generation golden and the tolerance tests run on both devices
  pass unchanged on the compute-only family.

- **Tuning parameter `gemv.kq_fma`: fp32 decode GEMVs for GPUs without an
  accelerated int8 dot.** Three decode (one-row) kernels, on by default where
  the driver does not report the packed int8 dot as accelerated (AMD GCN under
  RADV), where it is emulated in ALU and they were measured:
  `native_gemv_kq_fma` reads Q4_K/Q6_K blocks against the f32 activations
  directly, in place of the activation quantize plus the int8 GEMV, with a
  multi-row twin (`native_gemv_kq_fma_mrow`) for MTP verify batches;
  `linear_f32_mo` is a multi-output f32 GEMV; and one-row bf16 weights take the
  bf16 reduction GEMV. On an RX 580 the K-quant kernel took tg128 of
  Qwen2.5-Coder-3B from 55.4 to 62.9 t/s and of Gemma 4 E4B at depth 4096 from
  30.9 to 36.8 t/s (the contributor's figures, PR 107). Devices with an
  accelerated dot keep the kernels they were tuned with, so their output is
  unchanged; `INFR_TUNE=gemv.kq_fma=true|false` sets it either way, and
  `infr tune show` says which a device runs. A verify batch takes the multi-row
  twin wherever the decode row takes the fp32 kernel, at any output width, so a
  verify row is bit-identical to its decode row; the Q4_K and Q6_K kernels' dot
  sums are `precise` so that this holds on drivers that contract the two shaders
  differently (the AMD Windows driver on RDNA3 did, by one ulp).
  `linear_f32_mo`'s grid splits past 65535 workgroups, which a 262144-wide f32
  output reaches.

- **Tuning parameter `gemm.kq_fma`: an opt-in fp32 K-quant prefill GEMM for GPUs
  without cooperative matrices.** `native_gemm_kq_fma` dequantizes Q4_0, Q4_K
  and Q6_K weights into shared memory and multiplies them against the f32
  activations, in place of the activation quantize plus the dp4a GEMM, which a
  device with an emulated int8 dot runs in ALU, or of the per-row f32 GEMV on a
  device with no int8 dot; a grid too small to fill the device is cut along k
  within the one dispatch. On an RX 580 it took pp512 of Qwen2.5-Coder-3B Q4_K_M
  from 123.6 to 628.5 t/s and pp2048 from 122.8 to 560.3 t/s, tg128 unchanged
  (the contributor's figures, PR 112, taken before the compensated summation
  below was added; no speed figure exists for the tile as shipped). It is off by
  default on every device, for accuracy. Where int8 arms run, only the
  Q4_0/Q4_K/Q6_K Linears move to f32 while the rest of the prefill stays int8,
  and that mix measured further from the CPU reference than all-int8: on
  gemma-3-1b Q4_K_M (forced onto that tier on an RX 7900 XTX,
  `INFR_NO_COOPMAT=1`) the worst prefill KL of a prompt went from 0.31 to 0.74,
  past its tolerance of 0.52. The tile sums each output in 32-element partials
  that it adds into the running sum with Kahan compensation, and its split-K
  path sums the k slices with a compensated reduce (`splitk_reduce_kahan`, a
  build of `splitk_reduce.comp` the cooperative-matrix split-K GEMM does not
  use); a sum that overflows f32 comes out NaN. On every Linear of gemma-3-1b
  and Qwen3-0.6B Q4_K_M that takes it (one prompt each, the integrated GPU under
  RADV), directly and at each k-slice count its plan can pick for them, it is at
  least as close to an f64 host reference as the per-row GEMV it replaces; that
  is a measurement on those two models, not a bound. Where no int8 arm runs,
  gemma-3-1b's worst KL against its tightest float row (bound 1.8e-3) is, under
  RADV, 3.4e-4 on the integrated GPU and 1.5e-4 on the RX 7900 XTX, where the
  GEMV gives 7.1e-4 on both; under the AMD Windows driver, 7.8e-4 on the
  integrated GPU (GEMV 1.6e-3) and 4.8e-4 on the RX 7900 XTX (GEMV 3.0e-4),
  where the tile is the further of the two from the reference, inside the bound.
  The GCN tier itself could not be measured here. `INFR_TUNE=gemm.kq_fma=true`
  turns it on and `infr tune show` reports it; a device whose shared memory
  cannot hold the kernel's tile, a shape whose tile grid would pass the device's
  `maxComputeWorkGroupCount[0]` even without splitting k, or a weight past the
  2³² addressing cap keeps the kernels it ran without it. The split-k sum pass,
  one thread per output, splits its grid in two dimensions past 65,535
  workgroups, Vulkan's guaranteed minimum, on every device, whatever limit the
  device reports.

- **Tuning parameter `attn_split.decode_min_chunk`: the chunk floor of decode
  split-K attention.** Decode attention cuts each head's keys into chunks of
  `max(keys / 32, floor)`, one workgroup per chunk. The floor is 16 on a
  discrete device in the slow class (no matrix units and no accelerated int8
  dot, or wave64-only): on an RX 580 under RADV that took
  gemma-4-E4B-it-qat-UD-Q4_K_XL decode from 39.24 to 45.74 tok/s at depth 16 and
  from 43.09 to 43.50 at depth 512 (`docs/perf/vulkan-decode-attn-chunk.md`; its
  depth-2048 row, 40.73 to 41.45, is not an effect of the floor, since from 2048
  keys up the chunk is the same at either floor). Every other device keeps 64,
  the floor before this, so its decode output is unchanged. The floor sets the
  chunk of every span under 32 times its value, so 16 changes the last bits of
  decode attention up to 2047 keys of context, not only under 512. MTP verify
  batches take the same floor as decode. The combine pass (`attn_combine.comp`)
  now issues the partial loads of 8 chunks before testing their weights, on
  every device, with the same sums in the same order.

- **GPU logits held to the CPU reference within a tolerance.** New public module
  `infr_llama::tolerance`: `score_row` and `RunScore` (KL divergence, top-set
  probability cosine, centred logit deviation, top-1 agreement above a near-tie
  margin, the reference's top-1 rank) and the per-model tolerance `TABLE` with
  its `PathClass`es. New `SeamModel::forced_logits` with
  `seam::{ForcedOn, ForcedLogits, PrefillHead}`: drive a prompt and forced
  tokens through the CPU reference, CPU or Vulkan backend and read the logits at
  every position. The ignored `gpu_seam_tolerance_*` tests use them; see
  `docs/gpu-tolerance.md`. Nothing on the inference path changes. The table's
  rows cover, among others, Llama-3.2-1B-Instruct Q4_K_M and Qwen3-1.7B Q4_K_M
  (Float, Int8 and KvQ8 each), set from `measure_gpu_tolerance` on the RX 7900
  XTX (at its defaults and with `INFR_NO_COOPMAT=1`), the Ryzen integrated GPU
  under the AMD Windows driver and the Intel Raptor Lake-U integrated GPU under
  Mesa ANV. With them comes `gpu_planted_llama32`, the planted-bug demonstration
  for the llama architecture (`--features mutations`, ignored: needs the model
  and a GPU).

- **`kernels.cpu.max_tier` (`INFR_CPU_MAX_TIER`): a ceiling on the CPU's SIMD
  tier**, `scalar`, `avx2`, `avx512` or `avx512vnni`, and on aarch64 `dotprod`
  (`infr_core::simd::SimdTier::Dotprod`; `SimdTier::ALL` lists the running
  architecture's tiers and `SimdTier::NAMED` every name, which loads on every
  architecture; another architecture's tier runs the CPU's widest, with a
  warning). Every run-time dispatch in the CPU backend (each quantized dot
  kernel, the packed VNNI GEMMs, the MoE expert tiles, the int8 path's routes)
  and `infr_core::math`'s slice functions ask one process-wide tier,
  `infr_core::simd::active`: the widest the CPU has, or the ceiling when it is
  lower; a ceiling above what the CPU has runs the CPU's widest. The ceiling
  selects which hand-written kernel of a family runs (the scalar, AVX2, AVX-512
  or VNNI one); it does not change the instruction set the compiler may use, so
  on a `target-cpu=native` build the scalar kernels are still compiled for, and
  auto-vectorized with, the machine's features. A debug and testing switch:
  every tier gives the same bits, so it changes only speed. With no ceiling set
  it has no measurable cost: the CPU backend's graph interpreter is compiled
  twice and picks once per graph, and the uncapped copy dispatches exactly as
  before (a compile-time constant on a native build). It is process-wide: each
  CPU backend applies its value when built, unset meaning no ceiling, so the
  last backend built decides. A misspelt tier is a config error at load in the
  file, `--set` and the environment alike. New: `infr_core::simd` (`SimdTier`,
  `active`, `allows`, `capped`, `set_max`); `infr_cpu::turbo::QK` is public.

- **`CpuBackend::pool_threads`**: the size of the backend's thread pool once a
  graph has built it. `crates/infr-cpu/tests/op_hashes.rs` uses it: every `Op`
  variant's CPU result is hashed against one checked-in value at every SIMD tier
  the host has and at 1, 2, 3, 7, 33 and the machine's thread count, in the
  normal test job on Linux, Windows and macOS.

- **`INFR_CPU_OP_HASH=<path>`** (`debug.cpu_op_hash`), a debugging aid: the CPU
  backend appends one line per tensor each op reads and writes (backend, graph
  and op number, the op's profiler label, element count, an FNV-1a hash of the
  bits), so two runs that should agree, such as one model on two operating
  systems, can be diffed to the first op that does not. Each execute's lines are
  appended in one write under a process-wide lock, so backends sharing a file
  never splice lines; separate processes must not share one. The CPU golden
  tests in `infr-llama/tests/cpu_backend.rs` honour it.

- **DeepSeek V4 prefills layer-major on the CPU when its experts stream from
  disk.** A sole request's prompt of more than one chunk, the first at least 256
  rows, over a host arena (`paging.dram`, `INFR_DRAM_CACHE`) that cannot hold
  every block runs every chunk through a layer before the next, so each routed
  expert is read once per prompt instead of once per chunk: on DeepSeek-V4-Flash
  Q2_K_S with a 12 GB arena a 1443-token prompt in two default chunks read 64.1
  GB of experts, each once, and prefilled in 195 to 207 s, where chunk-major had
  taken 209.5 s on its first chunk alone. In 32-row chunks it measured slower
  (98.96 s against 91.59 s on a 69-token prompt), so shorter chunks keep
  chunk-major by default; `INFR_LAYER_MAJOR` / `paging.layer_major` forces
  either order. Bit-identical to the chunk-major prefill. The span graphs carry
  V4's widened residual between layers, a prompt longer than 1 GiB of carried
  rows runs in segments (`paging.layer_major_rows`, config only, sets the cap),
  and the CPU arena keeps a layer's weights hot across its chunks, lets them go
  first after its last, and keeps the experts the prompt's last row used for the
  decode (the first decode pass after that prompt hit 470 of its 774 expert
  pins). Other families are unchanged on the CPU. `INFR_PAGER_STATS` now also
  prints each pool's re-reads and their read time.
- **One table for the Vulkan kernels' per-device tuning, and `infr tune`.**
  Every hardware-shaped number a Vulkan kernel choice depends on (split counts,
  size bands, rows per workgroup, the decode subgroup pin, which build runs) is
  now a named parameter, `family.param`, resolved once per device from a generic
  default, rows of a built-in table for device classes and specific cards, an
  optional tuning file (`kernels.vulkan.tuning.file` / `INFR_TUNE_FILE`), and
  `[kernels.vulkan.tune]` / `INFR_TUNE=family.param=value,…` /
  `--set kernels.vulkan.tune.family.param=value`, each later level winning per
  parameter. `kernels.vulkan.tuning.rows = false` (`INFR_TUNE_NO_ROWS`) uses the
  defaults alone and `kernels.vulkan.tuning.disable` (`INFR_TUNE_DISABLE`) drops
  rows by id. `infr tune show [--dev VulkanN] [--json]` prints each value and
  the level it came from; `infr tune list [family]` prints every parameter's
  range, default rule and value on the device; the device banner carries a short
  hash of the set (`tune:…`). A value you set that is unknown or out of range
  refuses the device naming its source. Bringing in the table changed no
  default: it started from the previous rules verbatim (the kernel set
  dispatched for prefill and decode was identical on the RX 7900 XTX and the
  Raphael iGPU); the defaults this release moves are listed with each parameter.
  The older knobs these parameters replace are removed (see Breaking). Code that
  builds a config pins a parameter with `infr_core::config::TuneMap::pin`, which
  wins over every config layer and shows as `code pin <key>`.

- **`infr_core::math`**: binary32 `exp`, `ln`, `ln_1p`, `tanh`, `sin`, `cos` and
  `sin_cos`, correctly rounded on every input (each checked on all 2^32 against
  an independent reference), and `powf`, correctly rounded on every input tested
  (the known-answer table, a grid, and in review the whole RoPE domain and three
  sets of 2^32 random pairs) but not proven so; plus `sigmoid`, `silu`,
  `gelu_tanh` and `softplus` written as the CPU backend's call sites write them,
  and slice forms (`exp_slice`, `exp_slice_to`, `exp_sub_slice`, `tanh_slice`,
  `sigmoid_slice`, `silu_slice`, `gelu_tanh_slice`) that vectorize and equal the
  scalar functions element for element. Every NaN result is the one `math::NAN`.
  Built from IEEE basic operations only (no FMA, no C runtime), so the bits do
  not depend on the C library, unlike the `f32` methods, which differ in the
  last bit between UCRT and glibc: the grid hashes are identical on Windows
  (native and baseline x86-64 builds) and Linux under WSL, and aarch64 runs in
  CI's macOS job. See `docs/math.md`. The slice functions run at the widest SIMD
  tier the CPU has, chosen at run time (baseline, AVX2 or AVX-512 on x86-64), so
  a baseline x86-64 build still runs them four or eight binary64 lanes wide
  (`math::Tier`, `math::slice_fns`; `kernels.cpu.max_tier` caps them, above).
  Also `rope_freqs` and `rope_sin_cos`, the RoPE angles every CPU RoPE variant
  now shares. A new lint, `crates/infr-core/tests/no_platform_libm.rs`, fails on
  any platform math call in production code.

- **Wave64-only AMD GPUs (GCN: Polaris, Vega) run on the Vulkan backend** (issue
  #94), ported from korewaChino's KessokuNet fork. A device that cannot pin a
  32-wide subgroup but can pin 64 used to be refused at startup; it now runs the
  same kernels on 64-lane subgroups (`crates/infr-vulkan/shaders/wave64.glsl`,
  behind a specialization constant: a workgroup of up to 32 invocations is one
  subgroup, a larger one is split into 32-lane halves), with the
  cooperative-matrix tiers off, after a startup known-answer dispatch confirms
  the driver lays small workgroups out the way that needs. A device must now
  report the clustered subgroup operations (both AMD drivers on this project's
  RDNA GPUs do). Verified on this project's hardware only through the new
  `kernels.vulkan.force_wave64` testing knob (`INFR_FORCE_WAVE64`), which runs
  the same path on an RDNA GPU. The maintainers have no GCN card; GCN has run
  only on contributors' RX 580s under RADV (figures in the `queue.family`,
  `gemv.kq_fma`, `gemm.kq_fma`, `attn_split.decode_min_chunk` and P·V-unroll
  entries). Wave32 devices run the same kernels as before, but the SPIR-V of
  every shader that uses subgroups changed, so the on-disk pipeline cache is
  rebuilt once.

- **DeepSeek V4 with compressed layers generates on the CPU backend.** Every
  `deepseek4` layer tier now runs: a ratio-128 (HCA) layer pools every completed
  block of 128 positions into its compressed cache (`attn_compressor_*`, a
  softmax over the block per channel, the norm, the compressed-layer YaRN rope)
  and attends it beside the sliding window; a ratio-4 (CSA) layer pools
  overlapping windows of 8 positions into its own cache and, with
  `indexer_compressor_*`, into the lightning indexer's key cache, and its
  attention output weighs only the `attention.indexer.top_k` blocks the indexer
  scores highest. On synthetic files llama.cpp also runs, infr's CPU logits
  match llama.cpp's to within 9.4e-5 at every stored length: all-HCA and
  every-tier files from 7 to 520 tokens, and an all-CSA file from 7 to 131
  tokens with a `top_k` of 5, so the top-k drops blocks; at every row of those
  runs infr's indexer keeps the blocks llama.cpp keeps, but for two listed
  f16-rounding near-ties. The shipped DeepSeek-V4-Flash file (98.6 GB) now runs
  on the CPU of a 64 GB machine through the host weight arena and generated
  coherent text for two prompts, but no oracle has checked its numbers
  (llama.cpp cannot load it there); nor is the top-k selection checked past 131
  tokens. The compressed caches default to f16 on the CPU; a quantized KV format
  applies only when asked for by name and is unverified against the reference,
  which rotates those rows before quantizing them. Such a session cannot rewind:
  a prompt that does not extend the previous one exactly re-prefills from the
  start, as on qwen35. A compressed V4 layer on Vulkan or Metal is refused by
  name, and the GPU backends prefill V4 one position per graph (the CPU prefills
  it in chunks; see Changed). Its compressed caches and compressor state are
  counted in the KV footprint, the context fit and the `--ctx` clamp.
  `Op::Attention` attends only the compressed blocks the top-k keeps, skipping a
  masked one before its dot as llama.cpp does, and converts only the cache rows
  it reads. Measured op-level on synthetic caches at V4-Flash's geometry, one
  decode row, 32 threads on a Ryzen 9 9950X3D: a ratio-4 (CSA) layer costs 1.15
  / 1.05 ms per token at a 64k context (indexer 0.39 ms, attention 0.77 ms) and
  0.77 / 0.76 ms at 8k. On the shipped file a decode token is nearly all expert
  reads from disk (figures under Changed).

- **`Op::GatherRows` — DeepSeek V4's compressor source gather — on CPU and
  Vulkan, with a Metal kernel.** Gathers f32 rows by i32 index, a column window
  of each, into a grouped destination, so the overlapping compressor's previous
  and current windows (columns `[0, d)` and `[d, 2d)` of a `2d`-wide state row)
  land as one `[blocks, window, d]` slab `Op::CompressPool` reads; the HCA
  compressor's gather is the plain case. A negative index writes the op's `fill`
  (`0` for values, `-inf` for scores: the reference's sentinel row). An index
  past the source is refused on CPU and written as `fill` by the GPU kernels,
  which cannot see index values when recording. The HCA compressor emits it; the
  Metal kernel runs only on the macOS CI job.

- **`Op::Attention::comp` — DeepSeek V4's compressed key segment — on CPU and
  Vulkan, and `Op::LightningIndexer::block_ratio`.** A `CompSegment` attends a
  compressed cache beside the raw window in the same softmax as the per-head
  sink: block `j` is visible to the query at position `p` once
  `j < (p + 1) / ratio`, scores `q·c[j]·scale` plus an optional `[rows, len]`
  bias (the indexer's top-k mask, as `Op::TopkMask` writes it) and is its own
  value. This is the reference's attention over a concatenated
  `[raw | compressed]` cache without the copy. Vulkan serves it with `-DCOMP`
  builds of the scalar `attention_kv` kernel (f16 caches, head dim up to 512, no
  decode replay); Metal refuses it. The indexer's `block_ratio` makes key `j`
  eligible iff `j < (p + 1) / block_ratio`, so it scores V4's LID blocks; 1 is
  V3.2's per-token rule. Every existing graph passes `comp: None` and
  `block_ratio: 1` and computes the same bits. V4's compressed layers emit
  `comp`, and its CSA layers the indexer at `block_ratio` 4. The new fields and
  the `key_bias` shape rule are under Breaking.

- **`infr serve` honours `logit_bias` and `min_p`.** `logit_bias` (OpenAI: token
  id to a bias in -100..=100) is added to the logits before the penalties, as
  llama.cpp's chain does, on every path of the dense seam decode loop (Vulkan,
  CPU and Metal): host sampling, greedy (a biased argmax, so a -100 ban holds at
  temperature 0) and grammar-constrained tool calls, where a bias reorders the
  tokens the grammar allows and never unmasks one. `min_p` (llama.cpp's rule:
  drop tokens whose probability is below `min_p` times the top token's, on the
  raw logits) cuts beside top-k and top-p; `0` is bit-identical to before. Both
  take the sequence off device sampling and chained decode the way a penalty
  does — a `logit_bias`, at any temperature; `min_p`, when the device sampler
  would otherwise run, since it has no min-p cut (greedy keeps device argmax,
  which min-p cannot change). A key that is not a token id in canonical decimal
  (`"5"`, not `"+5"` or `"05"`) below the model's vocabulary, an id given twice,
  a bias outside -100..=100 or a `min_p` outside 0..=1 is a `400` naming the
  parameter. DiffusionGemma and Metal speculative decoding, whose samplers read
  neither field, refuse a request carrying a `logit_bias` or a non-zero `min_p`
  with a `400` naming it (`UnsupportedSampling`, which serve maps to
  `infr_server::ParamError`; a generator returning a `ParamError` is now
  answered `400`, or a terminal error frame naming the parameter when
  streaming). `infr run` has no `--min-p`. A request carrying a `logit_bias`
  skips the MTP draft-verify loop, which applies no bias, and runs the ordinary
  decode (on the CPU, Vulkan and Metal backends).

- **`paging.release_uploaded`** (config only, default on): once a resident
  weight is uploaded to a discrete GPU, its mapped file pages are released from
  the process's resident set on a background thread; the mapping stays valid and
  a later host read faults them back in. Before, the whole model stayed in the
  working set beside its VRAM copy for as long as it was loaded, which on
  Windows counts as memory in use. Measured on an RX 7900 XTX under
  `infr serve`, available host memory fell by 0.33 GB instead of 3.6 GB for
  LFM3-1.7B F16 (3.47 GB), 0.31 instead of 2.1 for SmolLM3-3B Q4_K_M and 0.29
  instead of 1.34 for Qwen3-1.7B Q4_K_M, with identical output and no change in
  load time, pp512 or tg128. Not applied on unified-memory devices, the CPU
  backend, or paged and streamed weights.
- **`infr_plat::mem::release_mapped` / `resident_bytes`** and
  **`infr_gguf::TensorBytes::release_resident` / `resident_bytes`**: release a
  file mapping's pages from the resident set and count those still in it.
  Implemented on Windows and Linux; other platforms return
  `ErrorKind::Unsupported`.
- **`VulkanBackend::linear_tier_counts`** (`LinearTierCounts`): how many int8
  and dequant multi-row GEMVs and dp4a K-quant GEMMs a backend has recorded,
  beside `i8cm_kq_counts`, so a test can see which Linear kernel ran.
- **LFM3 (`lfm3`).** Liquid AI's LFM3-1.7B runs on the CPU and Vulkan backends
  and decodes on the record-once replay: gated short-convolution layers (`B ⊙ X`
  through a causal depthwise conv, then `C ⊙`) between QK-normed attention
  layers that mix full and sliding-window attention by a per-layer pattern and
  scale each head by a sigmoid gate, with sandwich norms on every layer. Its CPU
  prefill logits match llama.cpp's to within 0.004 on the F16 file, including a
  1092-token prompt past the 256-token window, and greedy continuations of a
  multi-turn chat and of that long prompt are token-identical. A session that
  extends the previous turn keeps the convolution history, and one that resumes
  at the previous turn's prefill boundary restores the snapshot taken there; any
  other turn starts it from zero, as for qwen35. A file declaring the non-causal
  variant (`attention.causal = false`) is refused, and so, as in llama.cpp, is a
  file without `attention.layer_norm_rms_epsilon` or, when it has a
  full-attention layer, without `rope_freqs.weight`. On the CPU its
  `Op::ShortConv` forms `B ⊙ X` as it reads it and shares the transposed-kernel
  convolution with qwen35's `Op::Conv1dSilu` (see Changed): 389.8-435.3 us per
  layer on a 512-token chunk (`INFR_PROF_OPS`, 16 threads, warm reps). The Metal
  backend has the two new ops too; that path has not been run on Apple hardware.
- **`Op::ShortConv` and `Op::HeadGate`** (`infr_core::graph`): LFM's gated short
  convolution and a per-head sigmoid output gate, on the CPU, Vulkan and Metal
  backends.
- **`infr_llama::seam::window_ring_rows`**: the rows a session's shortest
  sliding-window ring holds at a given context and prefill chunk.
- **`paging.early_submit`** (config only, default 8; `0` = off): on Vulkan, a
  paged forward (MoE experts or dense layers streamed through the VRAM cache) is
  cut into segments that the GPU starts on while the host records the rest. The
  first segment closes at this many dispatches and each later one at twice the
  last. It starts over each time a paged MoE layer drains the queue for its
  router ids and each time the staging ring rotates, so a forward takes a
  logarithmic number of cuts between two of those, not in all. Separate from the
  submit splitter (`device.submit_dispatches`), whose watchdog cap is still
  checked first, so it never lengthens a submit.
  `infr_vulkan::VulkanBackend::segment_cuts` counts that backend's watchdog
  cuts, early cuts and ring rotations, and (`SegmentCuts::drain`) the blocking
  router-id readbacks of paged MoE layers that were not wholly resident.
- **ERNIE 4.5 MoE (`ernie4_5-moe`).** Baidu's ERNIE-4.5-21B-A3B runs on the CPU
  and Vulkan backends, with its experts resident or paged, and decodes on the
  record-once replay: the dense `ernie4_5` attention, a routed FFN (6 of 64
  experts) on every layer past the leading dense one and on the interleave step,
  a softmax router whose `exp_probs_b` bias picks the experts while the unbiased
  probabilities weight them, and a shared expert summed in. Its prefill logits
  share llama.cpp's top-5, and a chat answer's 64 greedy tokens are the same
  text as llama.cpp's, CPU against CPU and Vulkan against Vulkan. A file missing
  a tensor this layout needs, or carrying one it does not use, is refused naming
  it. The Metal backend applies the router bias too, on the same rule; that path
  has not been run on Apple hardware. For it, Vulkan MoE routing
  (`moe_topk.comp`) now ranks the full-row softmax probabilities, as llama.cpp
  does, when a router bias or expert groups take part, where it ranked a
  softmax-gated router by raw logit before adding the bias and scored expert
  groups by summing logits. No file infr ran before reaches the changed rule:
  the bias-carrying `deepseek2` / `deepseek32` / `deepseek4` files are sigmoid
  or sqrt-softplus gated, and softmax routing without a bias or groups is
  unchanged. A softmax-gated `deepseek2` file with `expert_group_count` > 1
  would have routed differently on Vulkan; none was run. Expert-parallel calls
  the same kernel, by reading the code, but was not run.
- **`infr_gguf::dequant::{factor_block, expand_factored, has_factored_form}`**:
  one affine quant block decoded into its factored parts, and their expansion to
  f32 — the two halves `dequant_factored` and `dequant_block` are now built
  from, for a caller that wants a block at a time.
- **`infr_core::hostpager::HostPager::read`**: a block's bytes into the caller's
  buffer without taking a slot or a pin, so a background reader beside the
  tier's pinning callers can never make a `pin` fail. It comes with the paged
  MoE session's filling API (`MoePagerSession`'s `request_fills`,
  `stage_ready_fills`, `fills_copied`, `end_forward` returning a
  `StoppedFillReader`, `fills_layer`, `fill_reader_active`, `fill_slots_held`,
  `fills_pending` and `fills`; `GpuPager::fill_staged` and `GpuPager::fills`;
  `infr_vulkan::pager::FILL_AHEAD_BYTES`), with
  `VulkanBackend::moe_pager_totals`, and with `segment_cuts` and
  `moe_pager_totals` on `infr_llama`'s `DenseVulkanSession`.
- **`VulkanBackend::dense_pager_totals`** (and `dense_pager_totals` on
  `infr_llama`'s `DenseVulkanSession`): the dense streaming cache's VRAM
  counters, the blocks its host tier read off the model file, and how many
  weight groups stream, as an `infr_vulkan::pager::DenseTotals`; `None` when
  nothing streams. With `infr_vulkan::linear::dense_stream_supported` and
  `dense_stream_slot_align`, the dtypes the dense streaming planner accepts and
  the slot alignment each needs.

- **`infr_core::config::vulkan_dev_spec` and `PartialConfig::copy_path_to`.**
  `vulkan_dev_spec` says which `INFR_DEV` / `--dev` values name a Vulkan device
  (anything but unset, empty, `metal` and `cpu`); the Vulkan backend's device
  resolver now decides that through it, with the same results as before.
  `copy_path_to` copies what a config layer set at one dotted path onto another
  layer as the typed value.

### Changed

- **The Vulkan loader's environment is read once per process.** Every Vulkan
  backend and device listing now shares one `VkInstance` (see Fixed), so what
  the loader reads at instance creation (`VK_LOADER_LAYERS_ENABLE`,
  `VK_INSTANCE_LAYERS`, `VK_DRIVER_FILES` and the like) is read when the first
  backend or listing in the process creates it. Changing it later in the process
  no longer changes the layers or drivers the next backend gets; set it before
  the first Vulkan call.

- **RDNA4 under Mesa RADV takes the 32-row flash attention tile by default.** A
  new tuning row, `radv-rdna4-flash-bm32` (vendor `amd`, arch `AmdRdna4`, driver
  `MESA_RADV`), sets `attn_flash.force_bm32 = true`, so coopmat flash prefill
  runs `attn_flash_warp_bm32` where it ran the 64-row `attn_flash_warp` whenever
  shared memory allowed. The row moves the opt-in flash paths to their 32-row
  builds too: `INFR_KV_COOPMAT_BDA` to `attn_flash_warp_bm32_bda`,
  `INFR_FLASH_DEQUANT` to `attn_flash_warp_deq_*_bm32`, `INFR_FLASH_STAGE` to
  `attn_flash_partial_stage_bm32` and `INFR_NO_FLASH_WARP` to
  `attn_flash_partial_bm32` (or the fused `attn_flash_bm32` at one split); none
  of those was measured. Measured on an RX 9060 XT (Vulkan0), Mesa RADV 25.3.5,
  Linux, release at `main` 14549709, with
  `INFR_DEV=Vulkan0 INFR_PROF_OPS=1 infr bench Qwen3-1.7B-Q4_K_M.gguf -p 512 -n 0 -d D -r 2`,
  the default (A) against `INFR_TUNE=attn_flash.force_bm32=true` (B), alternated
  A B A B A B at each depth, 12 runs, all exit 0, each run's per-op report
  confirming its kernel (56 dispatches each):

  | depth | pair | A bm64 pp512 t/s | B bm32 pp512 t/s | A flash ms | B flash ms |
  | ----- | ---- | ---------------- | ---------------- | ---------- | ---------- |
  | 8192  | 1    | 3487.2           | 3704.4           | 183.5      | 165.3      |
  | 8192  | 2    | 3460.7           | 3692.1           | 184.9      | 166.5      |
  | 8192  | 3    | 3454.1           | 3679.3           | 185.2      | 167.2      |
  | 32768 | 1    | 1245.1           | 1368.7           | 706.0      | 631.7      |
  | 32768 | 2    | 1246.0           | 1369.1           | 705.2      | 632.0      |
  | 32768 | 3    | 1245.1           | 1368.4           | 705.6      | 632.7      |

  The flash columns are each run's total over its 56 dispatches, about 3.30 ms
  -> 2.97 ms a dispatch at d8192 and 12.60 -> 11.29 ms at d32768. On the means,
  pp512 is +6.5% at d8192 and +9.9% at d32768, and the flash kernel's time is
  9.9% and 10.4% shorter. Conditions, read between runs as point samples: the
  1-minute load average fell from 1.89 before the first run to 0.01 after the
  last, with no other jobs; sclk read 2954 to 3420 MHz, apart from an idle 0 MHz
  before the first run. The junction read 36 °C before the first run and 67 °C
  after it; the other d8192 runs started at 63 to 74 °C, and the d8192 runs
  ended at 67 to 85 °C. At d32768 every run started at 75 to 79 °C and ended at
  90 or 91 °C, the card's thermal limit, so both tiles ran into it there; no
  reading was taken during a run.

  Accuracy. `attention_prefill_flash_matches_cpu` holds the 32-row warp kernel
  to the CPU, but at 200 and 2000 keys, below `attn_flash.min_kv` (4096), so at
  one split; on this card, where the row now sets the tile, its cases with four
  forced splits (`attn_flash.splits`) run the 32-row kernel too.
  `attn_flash_warp_dequant_parity`, `attn_flash_stage_dequant_parity` and
  `attn_flash_coopmat_bda_parity` compare kernels with each other, not with the
  CPU: the first the warp dequant-in-flash build with the warp kernel on the
  dequant prepass, the second the staged and dequant partial builds with the
  direct partial, the third each `_bda` build with its bound twin, where only
  its forced-bm32 case runs a 32-row build on every device. The new ignored test
  `attn_flash_warp_bm32_matches_bm64_bitwise` compares the two tiles byte for
  byte on one device at Qwen3-1.7B's prefill shapes (512 query rows, 16 heads
  over 8 KV heads, hd 128, a non-zero position offset), at 2, 4 and 8 splits,
  bound and BDA: on the RX 9060 XT under RADV 25.3.5 it passes, the two tiles
  byte-identical at all four cases (q 512 kv 4608, 2 splits; q 512 kv 8704 and q
  500 kv 8692, 4 splits; q 512 kv 33280, 8 splits), and it was seen to fail with
  the 32-row build's softmax scale nudged by 5e-7. Not covered at the model
  level: the tolerance gate's prompts, at most 185 tokens, stay far below 4096
  keys, so no gate run takes the split-K flash prefill (`docs/backlog.md`
  B-TOL-FLASH-SPLITK).

  One model on one card; RDNA4 under the AMD proprietary driver already took the
  32-row tile, since that driver reports 32 KiB of shared memory. Why RADV's
  flash dispatch is still slower than that driver's on the same source is open
  (`docs/backlog.md` B-RADV-RDNA4-FLASH).

- **The CPU prefill `Op::Linear` is cache-blocked for the CPU it runs on, on the
  packed AVX-512 VNNI GEMM (Q4_K, Q5_K, Q6_K) and on new decode-once per-row
  kernels for Q6_K and Q5_0 (x86-64, AVX2 and up) and Q8_0 and Q4_K (x86-64,
  AVX2 below AVX-512).** With AVX-512, Q4*K keeps its 8- and 2-row tiles and
  Q8_0 its batch kernel on the fixed schedule (below). A packed task holds
  several 8-row groups and runs them over the tokens a block at a time, so the
  block's activations are read from L2 once per group; a decode-once task
  decodes its eight rows once per span and runs the token blocks over them,
  where the batch kernels decoded a row on every call. The tokens go through the
  whole weight in spans sized to the smallest last-level cache instance. The
  sizes come from `infr_plat::cache` (above, under Added) for the compute pool's
  thread count, and `kernels.cpu.prefill*\*`force them;`RUST_LOG=infr_cpu=debug`
  logs each route's chosen sizes once per route, format and weight shape
  (`cpu prefill blocks: …`). The other per-row kernels keep their schedule
  unless forced. Output is bit-identical under every blocking. Six alternated
  rounds each: on a Ryzen 9 9950X3D Qwen3-1.7B Q4_K_M pp2048 went from 643.3 to
  656.0 t/s, about 2%, as in two earlier runs (+1.6%, +2.0%; pp512 read 1081.9
  to 1131.1, but the old build's rounds spread wide there and the earlier runs
  gave +0.5% and +2.0%), and gemma-3-1b-it Q4_K_M from 593.8 to 644.8 t/s at
  pp512 and 517.7 to 589.3 at pp2048 (+8.6%, +13.8%; its Q5_0 projections); on a
  Ryzen 5 7600 gemma-3-1b-it from 212.4 to 228.1 and 200.8 to 215.6 (+7.4%,
  +7.3%); on an AVX2-only Intel i7-1355U gemma-3-1b-it from 79.23 to 84.63 and
  74.35 to 80.78 (+6.8%, +8.7%) and Qwen3-1.7B from 46.35 to 47.32 and 34.35 to
  35.72 (+2.1%, +4.0%). Q8_0 below AVX-512 trades a small loss on short prompts
  for a larger gain on long ones, which is where prefill speed matters more:
  Llama-3.2-1B-Instruct Q8_0 on the i7-1355U went from 78.25 to 77.74 t/s at
  pp512 (−0.65%) and 61.05 to 64.04 at pp2048 (+4.9%), and on the 9950X3D held
  to AVX2 (`INFR_CPU_MAX_TIER=avx2`) from 395.6 to 410.9 and 334.6 to 356.2
  (+3.9%, +6.5%). At AVX-512 the route lost at both sizes on the 7600 (pp512
  118.2 to 114.9, pp2048 104.1 to 102.1), so Q8_0 keeps the batch kernel's fixed
  schedule there, with the same kernels and bits as before.
- **AMD RDNA4 cards resolve as their own architecture, `AmdRdna4`**, instead of
  `AmdRdna3`. The bucket is told apart by `VK_EXT_shader_float8` in the device's
  extension list, checked before the mixed-signedness packed-dot bit RDNA4
  shares with RDNA3, as llama.cpp's `get_device_architecture` does; a user mask
  such as `INFR_NO_*` cannot move it. The RX 9060 XT (GFX1200) advertises the
  extension, with `shaderFloat8` true, under Mesa RADV 25.3.5 and under the AMD
  Windows driver 2.0.416. A driver too old to advertise it still classifies an
  RDNA4 card as `AmdRdna3`, as upstream does. What a user row and
  `infr tune show` see changes (see Breaking). The cooperative-matrix trust rule
  for the AMD proprietary and AMDVLK drivers believes RDNA4 as it believes
  RDNA3, so their coopmat tiers stay live. No built-in row names `AmdRdna3`, but
  two driver-wide rows, `amd-proprietary-split-k` and `amd-proprietary-i8cm-kq`,
  match on vendor and driver only: measured on an RDNA3 RX 7900 XTX, the first
  still applies to RDNA4 cards under the AMD proprietary driver (Windows and
  amdgpu-pro) until it is measured there, and
  `amd-proprietary-rdna4-i8cm-kq-off` overrides the second (above, under Added).
  A new tuning fixture, `rx9060xt-radv`, is the RX 9060 XT's
  `infr tune show --json` dump under Mesa RADV 25.3.5.
- **The non-coopmat flash prefill attention unrolls P·V in 8-key groups** by
  default, instead of leaving its loop over all 64 keys of a block for the
  driver to unroll whole (`attn_nc_fa.comp`, contributed in PR 123), which stops
  the register spill that the full unroll causes on RADV GCN. It is the default
  of the new tuning parameter `attn_nc_fa.pv_unroll8` (above) on every device
  that takes this path, so a table row can turn the full unroll back on where it
  measures faster; no row does yet. The two loops sum the same products in the
  same order, and the two builds gave bit-identical output on the Ryzen RDNA2
  integrated GPU, on an RX 7900 XTX under the AMD Windows driver and on a Raptor
  Lake-U integrated GPU under Mesa 26.3.1 ANV
  (`attention_prefill_nc_fa_pv_unroll_is_bit_identical`). Measured on an RX 580
  (RADV POLARIS10, Mesa 26.2.7): Qwen2.5-Coder-3B Q4*K_M pp512 124.0 to 124.4
  t/s over three alternated runs and pp2048 122.85 to 124.3 over two (the
  contributor's figures). Under the AMD Windows driver 2.0.353, the full unroll
  against the 8-key loop, with
  `infr --config <empty> bench --dev <dev> unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p {512,2048} -n 0 -r 3`
  over six rounds, the build order alternated each round, under
  `agent-lock perf` at a total CPU load of 1.2–9.5%: on the Ryzen RDNA2
  integrated GPU pp512 229.88 to 231.38 t/s (+0.65%) and pp2048 176.55 to 179.78
  (+1.83%); on an RX 7900 XTX with `INFR_NO_COOPMAT=1`, which sends it to this
  path, pp512 9536.52 to 9421.52 (−1.21%) and pp2048 8997.90 to 8711.75
  (−3.18%). On a Raptor Lake-U integrated GPU (Intel Xe1, Mesa 26.3.1-arch1.3
  ANV on the i915 kernel driver), the tree with the pre-PR `attn_nc_fa.comp`
  against this one, with no config file and no `INFR*\*`tuning set, so at the
  built-in table (which on that class turns on`gemm.mmq_lo`through
  the`intel-xe-lp-anv-integrated-mmq-lo`row),
  with`infr bench --dev Vulkan0 -p {512,2048} -n 0 -r 3 unsloth/Qwen3-1.7B-GGUF:Q4_K_M`over
  three alternated rounds under`agent-lock perf` (load average 0.1–3.3): pp512
  80.26 to 80.48 t/s (+0.28%) and pp2048 76.60 to 77.22 (+0.81%), means of the
  three rounds.
- **A MoE model's prefill chunk on a Vulkan device that uses no packed int8 dot
  is capped at `infr_core::tensor::MOE_SMALL_M_CHUNK_CAP` rows**, as a model
  whose expert widths the batched expert GEMMs cannot cover now is (see Fixed).
  Without the dot (`kernels.vulkan.i8_dot`, `device.i8_dot`, or a device that
  lacks it) every chunk takes the small-m expert path, which was measured only
  up to that height and can hang the GPU above it; the chunk used to stay at the
  device's default (128 rows on the Raptor Lake-U iGPU). A multi-device world
  caps it when any rank lacks the dot.
- **The device banner shows `i8dot:y(off)`** where the device has the packed
  int8 dot and a switch keeps the backend from using it.
- **On an integrated Intel Xe1 GPU (Xe-LP and Xe-LPG) under Mesa ANV the
  non-coopmat K-quant prefill GEMMs run the per-dtype `mmq` tiles on two int8
  codes per activation by default**, through two table rows:
  `intel-xe-lp-anv-integrated-mmq-lo` sets `gemm.mmq_lo = true`, because one
  code fails gemma-3's tolerance rows there that the float kernels pass, and
  `intel-xe-lp-anv-integrated-no-dp4a-kq` sets `gemm.dp4a_kq = false`, because
  the dp4a tile took 98% of Qwen3-1.7B's pp512 device time there. The rows match
  every integrated part the backend classes as `IntelXe1` (Meteor Lake and Arrow
  Lake too, which run the same dp4a kernels); they were measured on the Raptor
  Lake-U iGPU (PCI 0xa721, Mesa 26.3.1 ANV, driverVersion 0x6803001) only. There
  `infr tune check` passes gemma-3-1b, Qwen3-0.6B and LFM3-1.7B Q4_K_M in every
  configuration with both rows, where one code fails gemma-3-1b (the `gpu` run's
  prefill mean KL 5.69e-2 against a bound of 2.7e-2). No MoE model was checked:
  the routed experts' GEMMs keep one code. With both rows, `infr bench -r 3`,
  two rounds alternated under `agent-lock perf`, all Q4_K_M: pp512 on Qwen3-1.7B
  306.73/306.43 t/s, Llama-3.2-1B 442.48/442.10, gemma-3-1b 371.42/370.79; tg128
  16.00/16.50, 21.78/21.79 and 17.01/16.94. 0.3.0 was not measured on this
  device. Every other device, the discrete Arc A770 under the same driver
  included, is unchanged. `INFR_TUNE=gemm.mmq_lo=false` /
  `INFR_TUNE=gemm.dp4a_kq=true`, or `kernels.vulkan.tuning.rows = false`, turns
  them off.
- **A context whose RoPE angles would pass 2^24 rad is refused at session
  sizing**, on every backend, where it used to be accepted. The largest angle is
  the last position over the smallest rope frequency divisor
  (`rope_freqs.weight` or the YaRN ramp), so the limit is 2^24 tokens plus one,
  lowered in proportion when a divisor is below 1. Past it a binary32 position
  is no longer an exact integer, so neither the CPU reference nor the Vulkan
  rotary shaders compute the rotation faithfully; the session used to open and
  rotate silently wrong. The error names the limit; open the session with a
  smaller `--ctx` / `INFR_CTX`. The limit is the new
  `infr_core::math::ROPE_ANGLE_MAX`, which the shaders read too.
- **A MoE model on Vulkan runs closer to the CPU reference by default: the
  tuning parameters `quant_q8.experts_hi` and `mmv_mw.moe_float` are now on** on
  every device, integrated GPUs included (see Added). Both reach only a model
  with routed experts; a dense model builds the same kernels and gets the same
  logits as before. With both on, the tolerance harness's forced runs (the
  reference's tokens and expert selections, three prompts) measure against the
  CPU reference, before and after: Qwen3-30B-A3B's first two positions from KL
  3.8e-2 to 2.5e-4 on the RX 7900 XTX and to 1.3e-3 on the integrated GPU; its
  decode rows from a worst KL of 2.2e-3 to 1.0e-4 (RX 7900 XTX) and 1.9e-3 to
  4.3e-4 (integrated GPU); ERNIE-4.5-21B-A3B's decode rows from 1.0e-3 to 1.1e-4
  and its prefill rows from 3.6e-3 to 8.8e-4 (RX 7900 XTX). Expert selections
  that differ from the reference's fall from 339 to 262 of 15312 (Qwen3-30B-A3B)
  and 242 to 126 of 8802 (ERNIE) on the RX 7900 XTX, 564 to 467 and 425 to 405
  on the integrated GPU. Where the defaults measure worse (all figures in
  `docs/gpu-tolerance.md`, "On by default"): forced, ERNIE's first two positions
  on the integrated GPU (worst 1.7e-3 to 2.3e-3, mean 1.3e-3 to 1.4e-3; its int8
  dense prefill GEMM sets them), Qwen3-30B-A3B's widest margin of a differing
  selection on the RX 7900 XTX (6.0e-4 to 1.7e-3) and top-1 agreement on the RX
  7900 XTX (319 to 318 on Qwen3-30B-A3B, 323 to 321 on ERNIE); unforced, where a
  run takes the reference's tokens but its own routers' selections, so a router
  near a tie carries a different expert into every later position, Qwen3-30B-A3B
  on the RX 7900 XTX (selections differing 974 to 1075, top-1 318 to 314, decode
  worst KL 4.75e-3 to 1.06e-2) and smaller moves on both models and GPUs listed
  in that section. The known cost, from the earlier measurement in
  `docs/gpu-tolerance.md` ("Speed"): 1.1% (Qwen3-30B-A3B) and 1.4% (ERNIE) of
  pp512 on the RX 7900 XTX for `quant_q8.experts_hi`, measured before the Q4_K
  `mmq` staging rewrite of PR 111 (below), re-measurement owed (not timed on the
  integrated GPU), and for `mmv_mw.moe_float` 3.3% of ERNIE-4.5-21B-A3B's tg128
  on the RX 7900 XTX and 18.4% on the integrated GPU (Qwen3-30B-A3B's tg128
  unchanged on the RX 7900 XTX, not timed on the integrated GPU). Turn either
  off with `--set kernels.vulkan.tune.quant_q8.experts_hi=false` /
  `INFR_TUNE=quant_q8.experts_hi=false`, or
  `--set kernels.vulkan.tune.mmv_mw.moe_float=false` /
  `INFR_TUNE=mmv_mw.moe_float=false`. Not run on Windows, NVIDIA or Intel, where
  both switch on as well. The tolerance harness's diagnosis configurations now
  hold the off side (`gpu-no-experts-hi`, `gpu-ub32-no-experts-hi`,
  `gpu-moe-decode-int8`, `gpu-moe-switches-off`) in place of `gpu-experts-hi`,
  `gpu-ub32-experts-hi`, `gpu-experts-hi-dense-decode-float` and
  `gpu-moe-decode-float`.
- **Faster Q4_K prefill on the int8 `mmq` kernels** (`native_gemm_mmq_q4k`, the
  dense tier without matrix units and every batched MoE expert GEMM). A block's
  activations, scales and weight nibbles are staged with 16-byte loads instead
  of byte by byte, and the next block's loads are issued before the current
  block's dot products so they overlap (contributed in PR 111). On an RX 7900
  XTX under RADV, pp512 of Qwen3-30B-A3B Q4_K_M went from 4080 to 4340 t/s
  (means of three alternated runs, load average 1.5 to 2.6); the logits are
  unchanged (every line of the tolerance harness's ERNIE run is identical). Not
  measured on NVIDIA, Intel or Windows.
- **Mistral-Large-3's context is no longer capped at its
  `attention.temperature_length`.** infr now applies the model's attention
  temperature (`deepseek2.attention.temperature_scale`) the way llama.cpp does,
  so a session can open past that length. Below it the factor is exactly 1 and
  the graph is the one 0.3.0 built. Checked against llama.cpp on a synthetic
  file of that shape; no real Mistral-Large-3 file has been run.
- **A `deepseek32` file with a YaRN multiplier other than 1 gets llama.cpp's
  `deepseek32` attention factor**, where it got the `deepseek2` one with a load
  warning. llama.cpp keys that rule on the arch string, and only `deepseek2`
  cancels the multiplier's ratio, so such a file now runs at a different score
  scale and rope magnitude than in 0.3.0. DeepSeek V3.2 declares a multiplier of
  1, where the two rules agree, and is unchanged.
- **A batched-MoE prefill chunk whose expert GEMM grid passes the device's
  workgroup limit is refused by name.**
  `vulkan recorder: batched-MoE expert GEMM … needs N workgroups in one grid dimension, past this device's maxComputeWorkGroupCount[0] of L — run prefill in smaller batches (a smaller INFR_UBATCH)`.
  The limit is the one the device reports, so a driver with a higher limit (RADV
  reports 4,294,967,295) runs every shape it ran before. On a device at the
  65,535 the spec guarantees (Intel ANV), such a grid was an invalid dispatch
  the driver could truncate or reject; it is now this error. Only a chunk far
  above the default reaches it there (a Llama 4 Scout-shaped expert up
  projection passes 65,535 above 32,704 rows).

- **`INFR_KV_OVERFLOW` spills the KV cache on a dense model, and no longer keeps
  a default context that does not fit VRAM.** On Vulkan, with `kv.overflow` on,
  a context infr sizes itself (no `--ctx` / `INFR_CTX`) is clamped to what fits
  in VRAM, exactly as without the flag; it used to keep the model's whole
  trained window and fail at load with a "below the streaming floor" error
  (Qwen3-0.6B Q4_K_M under `INFR_VRAM_LIMIT` with 1880 MiB of room now opens at
  6 174 tokens on the integrated GPU and 6 956 on the RX 7900 XTX). Below the
  1024-token minimum (see Fixed) the session opens at the minimum with its cache
  spilled to system RAM when neither f16 nor q8_0 holds it. A context you set is
  never cut: q8_0 is tried first, then it is kept as asked with its cache
  spilled. A spilled cache now runs, where on a dense model it failed at weight
  placement or at the first allocation after the cache: placement keeps the
  weights resident when they fit without the cache, and streams them with the
  whole cache in system RAM when they do not and the cache would leave the
  streaming arenas less than their floor, pricing that cache in system RAM
  before the weights' host tier: an automatic tier (`paging.dram` unset) takes
  what the cache leaves of the host memory a run may take, an explicit
  `paging.dram` / `INFR_DRAM_CACHE` keeps its size and a cache that does not fit
  beside it is refused naming both, and the check after the upload does not
  refuse again the part placement already priced; the cache takes only the
  device memory the rest of the run is priced to need after it leaves free (the
  activation reserve, the driver's own later allocations and
  `kv.overflow_reserve_mb`), and runs at the shortest prefill chunk unless
  `INFR_UBATCH` pins one. On the RX 7900 XTX, Qwen3-0.6B's 40960-token trained
  window at 1880 MiB of room ran with 755 MB of its f16 cache in VRAM and 3.94
  GB in system RAM, and gave the logits of the same cache wholly in VRAM bit for
  bit. What cannot be served even spilled is refused, naming the sizes: before
  the load, a spilled part larger than what the host can spare a run (after the
  headroom host weight arenas leave the rest of the machine); before any weight
  is uploaded, weights that leave the streaming arenas less than their floor
  with the whole cache spilled; and after the weights are uploaded but before
  any of the cache is allocated, a device whose measured free memory is below
  what the run needs after the cache, or a spilled part that no longer fits the
  host beside the weights' host tier. A cache the ladder serves whole is
  allocated as without the flag; with more than one `infr serve` slot, a slot
  that does not fit spills past the same reserve, its host part checked before
  it is forked. `kv.overflow` does nothing (no context decision changes and no
  KV buffer is placed in system RAM) on a unified-memory device (an integrated
  GPU), where system RAM counts in the same budget as device memory so a spill
  frees nothing, nor on a driver without `VK_EXT_memory_budget`, where the free
  memory measured after the load does not see what infr has allocated. Without
  `kv.overflow` nothing changes.
- **An `INFR_CACHE` (`paging.cache`) percentage is of the allocatable VRAM.**
  `INFR_CACHE=80%` now means 80% of what the Vulkan allocator can still hand out
  when placement runs (free VRAM less the allocation guard's 256 MiB headroom),
  the same room every other placement budget uses, where it used to be 80% of
  the free figure, so `INFR_CACHE=100%` no longer asks for memory the guard
  refuses. Each percentage now yields 256 MiB times the percentage less than
  before. An absolute size (`INFR_CACHE=8g`) is unchanged.
- **An over-long prompt is a real `400` on a stream.** `infr serve` counts the
  prompt before it queues the request, so a streamed request whose prompt does
  not fit gets `400 context_length_exceeded` where it used to get a `200`
  followed by an error frame, and it no longer waits for a slot first. The
  `request start` log line now carries `prompt_tokens`. A session with no fixed
  context (CPU, MTP) is still refused by the runner.
- **Request errors name the field at fault.** A tool with no `function.name`, a
  tool schema the grammar engine rejects, a `tool_choice` naming a tool that was
  not offered, and a forced `tool_choice` on a backend that cannot constrain are
  `400`s naming `tools` or `tool_choice`; some were `500`s. Forced tool calls
  now read `oneOf` as `anyOf` and bound the whitespace between JSON tokens, as
  `response_format` replies do, and a tool whose `parameters` use `#/$defs/…`
  references (the shape Pydantic generates) now compiles: its references are
  rewritten to where the parameters sit in the call schema. They did not resolve
  before.
- **DiffusionGemma under `serve` trims its reply to the room left.** A session
  is capped at the model's trained context; a reply that would not fit is cut to
  the whole blocks that do and finishes `length`, and only a prompt that leaves
  no room for one block is refused, with `400 context_length_exceeded`. An
  over-long prompt used to open an arbitrarily large session.

- **NEON int8 kernels on aarch64 (Apple Silicon, Arm Linux).** Q4_K, Q6_K and
  Q8_0 weights, one-row and batch (the default `Q4_K_M` quantization is Q4_K and
  Q6_K), run NEON kernels with the dot-product extension (`sdot`) instead of
  their scalar kernels, where the CPU has it (every Apple M-series core). Same
  bits as the scalar kernels, so outputs do not change. On a GitHub-hosted Apple
  Silicon runner (2026-11-19, shared, so the ratios are the result and not the
  absolute times), Qwen3-0.6B Q4_K_M decodes about 8.5x faster than with the
  scalar kernels (roughly 7 to 11x: the scalar rounds varied) and prefills about
  1.9x faster (pp512 54 to 102 t/s, medians of three rounds). Per kernel, over
  two runs: Q4_K 5.5 to 7.6x one-row and 2.6 to 3.0x batch, Q6_K 18 to 23x and
  about 5x, Q8_0 1.2 to 1.5x and 1.3 to 1.7x (`docs/math.md`, aarch64). Every
  other quantized format still runs its scalar kernel there.

- **One-row `Op::MoeFfn` takes int8 activations.** Quantized expert banks got
  f32 activations at one row (every decode step) and int8 at two or more, so MoE
  models were the one exception to the CPU's row-count identity. One row now
  takes the int8 expert kernels too (reference mode keeps f32), and a prompt
  prefilled in any chunk height gives the same bits. With the activation split
  (Fixed, below) Qwen3-30B-A3B's first token, run as a one-row graph, is at KL
  9e-4 and 9e-3 from the reference on two prompts; with the old quantizer it was
  0.16 and 1.21. Decode is about 2% faster (tg64 medians +2.0% on Qwen3-30B-A3B,
  ten paired rounds on a quiet machine, measured across this change and the
  activation split together). **Upgrade note:** MoE models' CPU decode output
  changes once (`cpu_golden_qwen3moe` re-blessed, the same on Windows and Linux
  under WSL; CI does not run the MoE goldens).

- **The Vulkan backend cuts a forward by the estimated GPU time of its heavy
  dispatches and of its submits (issue 94, plan 12 S2).** A driver's watchdog
  resets the GPU when one submit runs for about 2 s (Windows' `TdrDelay`,
  amdgpu's `lockup_timeout`) and drops its work; the dispatch cap could not see
  a dispatch that is heavy on its own, so a large `-u` on a slow device ended in
  an error. Now the heavy prefill kernels (the prefill GEMMs and the per-row
  GEMV over more than one row, and the non-coopmat flash prefill attention)
  estimate their GPU time before they are recorded: FLOPs over a throughput,
  which is a pessimistic prior from the compute-unit count until the GPU has
  measured the kernel. A dispatch estimated past the budget is recorded as
  ranges of its workgroup grid, each in a submit of its own and bit-identical to
  the whole dispatch, and a submit is closed at the next op boundary once its
  estimated work reaches the budget. The budget is where cutting starts, not a
  ceiling: a submit that was just under it takes one more op and can hold about
  twice the budget, a dispatch has at most one range per workgroup along the cut
  dimension, and some prefill GEMMs carry no estimate yet (the batched MoE
  expert GEMM among them; backlog B226 has the list). The prior is replaced only
  by measurement: the slowest of a kernel's last four timed heavy dispatches, or
  the GPU time of a completed submit set against the estimate of its untimed
  kernels. Neither raises a kernel's throughput past a bound that follows from
  the budget (3 times the prior at 250 ms, 2 times at 500), so that a submit
  whose estimates one bad reading took to that floor still runs within the
  limit. Two new tuning parameters: `submit.budget_ms` (250 on an integrated or
  slow-class device, 500 elsewhere; `0` = off) and `submit.prior_gflops` (8
  GFLOP/s per compute unit). On a Ryzen integrated GPU, `infr bench` of
  SmolLM3-3B Q4_K_M with `-u 512` and `INFR_NO_I8DOT=1`, which was reset in
  every run before, completed five runs of five (5.1 t/s: the per-row GEMV's own
  speed), `-u 2048 -p 2048` five of five, and `-u 2048` with the int8 kernels
  off, whose heaviest dispatch is about 6 s whole, completed its one run; no
  engine reset was logged. **Upgrade note:** on an integrated GPU a prefill
  forward is now cut by work where the dispatch cap cut it, as many times
  (Qwen3-1.7B, `pp512`: four a forward). Throughput against the build without
  the budget, interleaved, two file copies of each binary, the first copy
  rotating every round, on 2026-11-22: on an RX 7900 XTX, Qwen3-1.7B Q4_K_M at
  default settings takes no cut and reads pp512 11669.40 against 11662.84 t/s
  (+0.06%, eight rounds, the copies of one binary 0.3% apart); SmolLM3-3B at
  `-u 4096`, a forward of about 850 ms of GPU time, takes two cuts a forward and
  reads pp4096 4557.78 against 4556.24 (+0.03%, six rounds); on the integrated
  GPU Qwen3-1.7B pp512 reads 230.98 against 231.09 (-0.05%, six rounds).
  `device.submit_dispatches = 0` still means one submit per forward and turns
  this off as well. `RUST_LOG=infr_vulkan=debug` prints one line per forward
  with its dispatches, GPU time and estimated work, the splitter's cut counts
  and the throughput learned per kernel. `docs/config.md` has the rules.

- **A slow discrete GPU splits its first forward (issue 94).** A device that is
  wave64-only, or has neither 16x16x16 f16 cooperative matrices nor an
  accelerated int8 dot (GCN such as the RX 580), now starts the submit splitter
  at 64 dispatches per submit instead of sending its first prefill forward as
  one command buffer; single-token forwards stay whole until a measured forward
  tightens the cap (from the KessokuNet fork's `a35dac2f`). The initial cap is
  the tuning parameter `submit.initial_dispatches` (`infr tune show`), derived
  from the new device facts `matrix_units` and `dot_accelerated` (also in
  `infr tune show --json`). Default devices are unchanged: 0 on the RX 7900 XTX,
  128 on the integrated GPU. A discrete device reporting neither fact starts at
  64 as well. A cap set by a tuning row, a tuning file or the user
  (`INFR_TUNE=submit.initial_dispatches=N`) applies to decode too, like
  `device.submit_dispatches`. Work per submit is bounded separately
  (`submit.budget_ms`, above).

- **Baseline x86-64 builds (the released binaries) run the f32 dots on FMA.**
  `mul_add` compiled to a call to the C runtime's `fmaf` per element on a build
  without the `fma` target feature, so attention's scores and value sums, MLA's
  value sum, f16/bf16/f32 weights and reference mode ran several times slower
  than on a native build. The dots now run an AVX2+FMA+F16C compilation of the
  same source where the CPU has those, chosen once per graph, with the same
  bits. The f16 KV cache write and the f16 dot convert eight values at a time on
  every build (the same bits as `half`'s conversion, checked on all 2^32
  inputs), and the bf16 dot reads its weights in chunks. Measured on a Ryzen 9
  9950X3D, 16 threads, twelve interleaved rounds on a quiet machine (every run
  is in `docs/math.md`), baseline build before against after: Qwen3-1.7B Q4_K_M
  pp512 331.7-335.2 to 1021.7-1044.8 tok/s (a native build: 1114.2-1158.2),
  gemma-3-1b-it pp512 369.3-383.9 to 578.8-592.7 (native 588.7-601.7),
  Qwen3-0.6B tg64 in reference mode 14.7-15.0 to 27.8-28.4 (native 25.7-26.2);
  `WriteKv` into an f16 cache 744-794 to 128-142 µs per call (a profile taken
  with another agent's test running). Production decode is level, and so is a
  native build, whose f16 dot is about four times faster and whose f16 KV write
  is faster.

- **CPU outputs are identical on every operating system, and change once.**
  Every transcendental function the CPU backend uses (`exp`, `ln`, `ln_1p`,
  `tanh`, `powf`, `sin`, `cos`: softmaxes, SiLU/GELU/sigmoid, RoPE, the MoE
  router, DeltaNet, sampling, YaRN scales) now comes from `infr_core::math`,
  correctly rounded, instead of the C runtime, whose last bit differs between
  Windows (UCRT), Linux (glibc, by version) and macOS. So CPU logits are the
  same bits on Windows and Linux (checked on one machine, natively and under
  WSL), and the CPU golden hashes have one value per case on every platform.
  Upgrading, expect CPU results to differ from earlier releases in the last bit
  of these functions, and greedy text to fork where two tokens were nearly tied:
  five of the 17 cached golden cases changed text, each still coherent (for
  example Qwen3-0.6B's ocean paragraph now says "brainstorming key elements"
  where it said "brainstorming the key elements"). Distances to llama.cpp are
  unchanged (the synthetic DeepSeek V4 and LFM3 oracles, a Qwen3-0.6B logits
  dump). The GPU kernels are unchanged; values the host computes for a GPU (YaRN
  divisors and scales, host-side sampling) move by the same last bits. The MXFP4
  E8M0 scale exponent is now computed exactly from the float's bits rather than
  from `log2`.

- **Faster activations and RoPE on the CPU.** SiLU, GELU and the softmaxes run
  as vectorized slices, picked per CPU at run time. Measured on a Ryzen 9
  9950X3D, 16 threads, one warm pp512 forward (`INFR_PROF_OPS=1`, two forwards
  each): gemma-3-1b's `GatedAct` from 46.5-47.8 to 18.5-19.0 ms and `QkNormRope`
  from 7.1 to 4.0-4.2 ms; Qwen3-1.7B's `GatedAct` from 17.4-18.1 to 16.3-16.6 ms
  and `QkNormRope` from 9.1-9.4 to 7.9-8.6 ms; whole forwards 845-867 to 832-847
  ms and 450-455 to 443-448 ms. Whole-prefill throughput (pp512) on Qwen3-1.7B
  did not change measurably. A second, independent measurement saw gemma-3-1b
  decode go from 39.4-40.8 to 43.5-44.7 t/s, with `GatedAct` at about 1.8 to
  0.73 ms per call in prefill and 52 to 11.7 µs in decode. A build for baseline
  x86-64 gets the same: its gemma `GatedAct` went from 47.9-48.4 to 18.4-18.8
  ms. RoPE frequency tables are built once per backend, so a decode `QkNormRope`
  call went from 4.0-4.1 to 2.3-2.4 µs on gemma-3-1b and from 3.3 to 2.5 µs on
  Qwen3-0.6B.

- **Qwen3.5 decodes about 15% faster on the CPU.** The DeltaNet scan updates
  each head's recurrent state in place instead of scanning a copy and copying
  every head back, so a decode `DeltaNet` call on Qwen3.5-0.8B went from 113-118
  to 40-41 µs and tg64 from 56.2-56.9 to 64.7-65.3 t/s (four interleaved rounds
  against `main` before the math migration).

- **The CPU backend pages MoE expert banks per expert.** With a host weight
  arena (`paging.dram`, or the automatic one when a model does not fit memory)
  an expert bank is one block per expert, and `Op::MoeFfn` pins only the experts
  its router picked, all banks' reads in flight at once on threads of their own.
  A bank used to be one block, so a routed expert read the whole bank. The arena
  now goes first to the weights every token reads (attention, shared experts,
  the output head), then to experts; it used to be split by file size, which
  left most dense weights to be re-read every token. Experts a decode step reads
  are kept by recency; a prefill chunk that routes to half or more of a bank is
  inserted at the cold end instead, so a long prompt's chunks keep the resident
  set rather than each evicting what the next needs (synthetic: 0 hits a chunk
  before, about 135 of 576 after). On Windows each model file is opened once per
  concurrent read, because Windows runs a handle's reads one at a time. On
  `ggml-org/DeepSeek-V4-Flash-0731-GGUF:Q2_K_S` (98.6 GB, CPU, 12 GB arena, a 64
  GB Windows box) a 5-token prompt prefills in 16.2 s and decodes at 1.28 s a
  token.

- **DeepSeek V4 prefills in chunks on the CPU backend.** A `deepseek4` prompt
  used to prefill one position per graph (0.3.0 ran only ratio-0 V4 files; the
  compressed layers are new in this release, so for them this is the only
  prefill there has been), walking every layer's weights (and on the real model
  every routed expert a token picks) once per prompt token; it now prefills like
  every other model, in chunks of `INFR_UBATCH` rows, through every layer tier
  (the sliding window, the HCA and CSA compressors, the lightning indexer),
  hash- and bias-routed layers and the hyper-connection streams. Output is
  bit-identical to one position per graph on the synthetic V4 files at every
  chunk height tried (logits, every indexer selection, every compressed cache
  and ring, and the decode after), and the llama.cpp comparisons are unchanged.
  `INFR_UBATCH=1` keeps one position per graph; the GPU backends still prefill
  V4 that way. On a file whose expert banks take the CPU's int8-activation path
  (Q4_K, Q5_K, Q6_K, Q8_0) chunked prefill differs from one position per graph
  by that rounding, as on every MoE model (1.7e-4 on a synthetic Q8_0-bank
  file); the shipped file's banks are Q2_K, which do not. The chunk shrinks as
  the context grows on a file with ratio-4 layers, so each of a layer's two
  `rows × blocks` buffers stays within 64 MiB (1008 rows at 64k, 408 at 160k, 63
  at 1M). Measured on a Ryzen 9 9950X3D (32 threads): the synthetic file's
  512-token prefill went from 1589 / 1620 ms to 27.9 / 27.5 ms (per-graph
  overhead, nearly all of it), and one V4-Flash routed-expert layer with Q2_K
  banks costs 0.62-0.63 ms per position in a 1024-row chunk, the default height,
  against 5.7 ms one position at a time. On the shipped file a 5-token prompt
  prefills in 16.2 s at a 12 GB host arena, most of it the first read of every
  dense weight; a long prompt's gain there was not measured. The new
  `infr_cpu::indexer_tap` records what each lightning-indexer row scored and
  kept, for tests; the new `infr_cpu::op_tap` records each graph's attention row
  counts and embedding gathers for tests, and `infr_testkit::gguf::Fill::Quant`
  writes a quantized tensor into a synthetic GGUF.

- **DeepSeek V3.2's lightning indexer scores a decode row across every core**
  and keeps its top-k by a partial selection instead of a linear scan per slot,
  over whole batches in prefill too. Output is bit-identical; no V3.2 model was
  timed.

- **DeepSeek V4 (`deepseek4`) stores its attention row once.** V4's attention
  reads the same row as K and V (`build_attn_mha(q, k_all, k_all, …)`), and the
  KV cache kept a second, identical copy for V. That copy is gone: a ratio-0 V4
  layer writes one cache and attends over it as both sides, so the KV cache, the
  context-fit math and the default-context clamp that size it are half what they
  were for V4, and a fitted context grows to match. Output is bit-identical.
  `INFR_KV_TYPE_V` no longer applies to deepseek4: its one cache takes
  `INFR_KV_TYPE_K`'s format, and a V setting no longer blocks the SWA ring, the
  Metal mixed-format clamp or auto-q8 for it.

- **A streamed dense model whose cache holds every block decodes through the
  record-once replay and the decode chain** (Vulkan), as a resident one does,
  instead of re-recording and waiting on every token. The recording bakes each
  streamed weight's slot address and is recorded again whenever the dense
  pager's new placement epoch (`DensePagerSession::placement_epoch`) moves; a
  decode that starts on an empty cache stages its weights in a pass of its own
  first. A cache that cannot hold every block keeps the per-token path. On the
  RX 7900 XTX, two interleaved rounds, host CPU load 0-4% at all but one start:
  Qwen3-1.7B Q4_K_M at `INFR_CACHE=2G` went from tg128 386.4 / 385.5 to 469.4 /
  469.1 t/s (resident: 479.0 / 478.8), and ERNIE-4.5-0.3B F16 at `INFR_CACHE=1G`
  from 384.7 / 384.8 to 444.3 / 444.2 (resident: 449.7 / 449.9); on the
  integrated GPU (one round) Qwen3 went from 26.81 to 27.54 (resident 27.42).
  Prefill, the evicting budgets and SmolLM3-3B (which does not replay) are
  unchanged within noise. A replayed step stages nothing, so `paging.stats` and
  `dense_pager_totals` no longer count hits for it. New
  `VulkanBackend::force_dense_epoch_move_after` (a test hook) and
  `ParallelSeam::backend`.
- **A streamed quantised Linear runs the kernel its resident twin would**
  (Vulkan). Streamed dense weights had a routing of their own that left out the
  int8 K-quant coopmat GEMM, the multi-row GEMVs and every decode GEMV but the
  plain one; resident and streamed now share one decision, reading a streamed
  weight from its arena slot. On the RX 7900 XTX, two interleaved rounds, host
  CPU load 0-9%: Qwen3-1.7B Q4_K_M at `INFR_CACHE=2G` went from pp512 7659 /
  7576 to 12122 / 12037 t/s (resident: 11841 / 11798) and tg128 from 308.3 /
  308.0 to 387.4 / 387.5; SmolLM3-3B Q4_K_M at `INFR_CACHE=2G` from pp512 4033 /
  4042 to 6344 / 6320 (resident: 6299 / 6260) and tg128 from 172.2 / 172.1 to
  251.6 / 250.7. An evicting cache prefills at the same rate (Qwen3 at 800M:
  7508 / 7480 to 11893 / 11889); evicting decode is unchanged within noise. On
  the integrated GPU (one round) streamed decode holding every block went from
  9.28 to 26.85 t/s for Qwen3 (resident 27.45) and from 4.64 to 12.68 for
  SmolLM3 (resident 12.66); prefill there already took the resident GEMMs. On
  the default configuration streamed output is now bit-identical to resident
  where it used to differ by the int8 activation rounding; with `INFR_CM_8X8`,
  `INFR_F8_COOPMAT`, `INFR_I8_COOPMAT` or `INFR_BF16_COOPMAT` a streamed Linear
  still skips that opt-in tier and runs a different-precision kernel than
  resident. A weight past the u32 addressing cap at 2 to 16 rows now takes the
  chunked per-row GEMV, resident and streamed: the multi-row GEMVs used to take
  it unchunked. At more rows a streamed one takes that GEMV too, and a resident
  one still fails loudly.
- **A streamed dense model whose cache holds every block no longer pays for
  streaming it does not do** (Vulkan). Layer-major prefill now runs only for a
  prompt of more than one chunk on a cache that cannot hold every block
  (`paging.layer_major` still forces it either way; new
  `Backend::dense_holds_every_block`), and the two arena barriers around a
  streamed Linear's staging copy are recorded only when a copy is, not on every
  hit. On the RX 7900 XTX, two interleaved rounds, host CPU load 0-7%:
  ERNIE-4.5-0.3B F16 at `INFR_CACHE=1G` went from pp512 8505 / 8236 to 22614 /
  22707 t/s (resident: 22763 / 22134) and tg128 from 357.5 / 358.3 to 385.3 /
  383.4 (resident: 449.8 / 449.6); Qwen3-1.7B Q4_K_M at `INFR_CACHE=2G` from
  pp512 4148 / 4226 to 7711 / 7666 and tg128 from 292.3 / 291.9 to 307.7 /
  307.8. A 512-token prompt on an evicting cache, one chunk, gains the same way
  (ERNIE at 512M: 6533 / 6676 to 21733 / 21903); evicting decode is unchanged.
  Tokens are unchanged. New counters `VulkanBackend::static_executes` and
  `arena_barriers` (also on the Vulkan session) show which path ran.
- **A CPU model keeps its backend and bound weights between requests.**
  `SeamModel::generate_cpu`, `generate_cpu_constrained`, `generate_cpu_ids` and
  `bench` (so `infr run`/`infr serve`/`infr bench` with `--ngl 0`) used to build
  a new `CpuBackend`, bind every weight and, with `paging.dram` set, open a new
  host arena on every call, so the arena re-read the whole model from disk per
  request. They now share one per model: the weights are bound once, the
  backend's derived-weight caches (and the fused-MoE repack cache, up to
  `kernels.cpu.repack_mb`) and the paged arena last as long as the model. With
  `INFR_DRAM_CACHE` set, warm-request time to first token went from 245.3-289.7
  to 79.6-88.0 ms on Qwen3-1.7B Q4_K_M (2 GB arena), 16 threads, two interleaved
  rounds of five warm requests with 2-6% of the box busy elsewhere; without
  paging nothing measurable changed. Every generation's tokens are unchanged.
  The spin pool is still built per generation: kept, it prefilled ERNIE about
  10% slower (new `CpuBackend::release_pool`, called after each generation). A
  second generation running while another holds the model's backend gets one of
  its own, as before, and drops it at the end: it never replaces the model's.
  Weights the loader rewrote into owned memory, the backend's caches and the
  paged arena are now held while the model is idle. `paging.stats` now counts
  since the model's first CPU generation.
- **`infr bench --ngl 0` warms up with a whole timed rep.** The warmup used to
  be shorter than a rep: a pp run's warmup ran no forward, so its first rep paid
  the weight page-in (Qwen3-1.7B pp512 first reps of 156.74 and 140.11 t/s
  against 628.43-733.11 warm), a tg run's generated one token and a pg run's
  took `p` prompt tokens and one generated. A MoE model's first tg rep no longer
  reads experts the warmup never routed to: Qwen3-30B-A3B Q4_K_M tg64 reps 3.68,
  26.24, 25.24 before, 26.53, 27.02, 27.20 after. With `paging.dram` set, every
  rep now runs on the arena the warmup already filled, where each rep used to
  fill its own, so CPU bench numbers under paging (such as those in
  `docs/perf/results.md`) do not compare with earlier ones.
- **CPU prefill of dense K-quant models is level with llama.cpp's CPU on
  Windows, and decode within about 6%** (Ryzen 9 9950X3D, 16 threads; two
  interleaved rounds of four reps against the previous build and
  `llama-bench -ngl 0 -t 16` on the same files, taken with each pool thread
  pinned to a core of its own, which the CPU-set placement below matched within
  noise). pp512 warm reps: Qwen3-1.7B Q4_K_M 692.96-709.05 and 628.43-733.11 t/s
  to 1078.38-1111.61 and 1026.68-1143.06 (llama.cpp 1128.14-1141.88 and
  1120.53-1151.13); LFM3-1.7B Q4_K_M (new in this release) 1226.86-1251.96 and
  1069.51-1206.10 (llama.cpp 1135.79-1193.56 and 1112.89-1159.61). tg128:
  Qwen3-1.7B 51.11 and 51.12 to 56.83 and 56.72 (llama.cpp 59.88-60.24);
  LFM3-1.7B 59.36 and 59.62 (llama.cpp 53.95-61.40). Every result is
  bit-identical to before; the CPU goldens are unchanged. Also measured, one run
  each: SmolLM3-3B Q4_K_M pp512 warm reps 435.77-436.57 to 654.70-680.70, tg64
  30.71 to 33.06; Qwen3-30B-A3B Q4_K_M pp512 warm reps 285.90-288.06 to
  414.52-418.84, tg64 warm reps 24.03-24.07 to 27.81-27.95. What changed:
  - **Pool threads keep off each other's SMT siblings on Windows.** Left to the
    OS, the spin pool's 16 threads ended up on SMT siblings of each other: a
    process restricted to one logical processor per core ran Qwen3-1.7B pp512 at
    1120.55-1154.06 t/s against 725.65-746.13 unrestricted, and an unrestricted
    run started near 1072 and fell to about 750 within four reps. When a pool's
    threads (workers and the dispatching thread) fit one per allowed core, each
    pool thread, and the thread running the graph for the length of the walk,
    now selects CPU sets naming one logical processor of every such core, the OS
    still placing the threads among those; with more threads than cores (`-t 32`
    here) nothing is selected and the OS keeps every allowed logical processor.
    It never widens an affinity: only cores inside the process's affinity (and
    the pool-building thread's own, when narrower) are named, a thread that
    already has CPU sets keeps them, and a process with default CPU sets is left
    alone. The placement is worked out once per pool, so an affinity change
    after that is not picked up by it. Several processes or sessions share the
    whole set, so they do not stack: two concurrent `infr bench --ngl 0 -t 4`
    runs of Qwen3-1.7B pp512 measured 399.21-413.06 t/s each, against
    230.22-240.99 left to the OS. Single process, two interleaved rounds against
    `kernels.cpu.core_spread = false`: Qwen3-1.7B pp512 1109.62-1135.26 against
    743.41-753.98, LFM3-1.7B 1217.95-1270.19 against 862.84-891.19; three rounds
    of tg128: Qwen3-1.7B 55.60, 55.81 and 55.82 against 53.95, 54.02 and 54.07,
    LFM3-1.7B 56.93-58.02 against 52.47-53.79; `-t 32` pp512 1025.83-1055.54
    against 1027.26-1062.36 (no placement either way).
    `kernels.cpu.core_spread = false` turns it off. The default thread count
    (one per physical core) now counts only the cores inside the process's
    affinity, of every efficiency class. Platforms other than Windows have no
    placement yet and keep the OS's.
    `infr_plat::cpu::{spread_placement, apply_placement, clear_placement, current_placement, Placement}`
    are new.
  - **Decode's Q4_K and Q6_K dots fold the scales into the widening multiply**
    (`vec_dot_q4k`, `vec_dot_q6k` on AVX-512BW) and take one horizontal sum per
    super-block instead of one per sub-block (Q4_K) or per 16 elements (Q6_K);
    the Q4_K scales unpack eight at a time. Single-thread throughput over a 64
    MB weight matrix: Q6_K 14.7-14.9 to 40.0-45.5 GB/s, Q4_K 26.4-27.2 (after
    the scale fold alone) to 34.2-37.4. Qwen3-1.7B tg32 on one thread: 11.11 to
    31.66 t/s (llama.cpp 31.82).
  - **A single-token Linear claims up to 128 weight rows per pool task**
    (`out_f / (2 · threads)`, at least 16) instead of always 16: Qwen3-1.7B
    tg128 54.96 and 55.20 to 56.34 and 56.77; LFM3-1.7B unchanged within noise.
  - **Prefill attention runs a block of 16 query rows per task for one head**,
    latest block first, so the rows of a block share that head's K/V rows in
    their core's cache: 3.56-3.64 to 2.84-2.91 ms per Qwen3-1.7B layer at pp512.
    The f16 KV prefix is widened to f32 across the pool instead of on the
    dispatching thread.
- **Vulkan prefill and decode on GPUs without a cooperative matrix are faster,
  and ahead of llama.cpp on the integrated GPU measured** (RDNA2 iGPU, AMD
  Windows driver; two interleaved runs of three reps each against the previous
  build): Qwen3-1.7B Q4_K_M pp512 126.2 and 126.2 t/s to 231.9 and 232.0, tg128
  23.8 and 23.8 to 27.5 and 27.4; LFM3-1.7B Q4_K_M (new in this release) pp512
  236.7 and 236.8, tg128 26.7 and 26.7 (llama.cpp on the same files and device:
  187.04 / 25.46 and 195.95 / 25.27). What changed:
  - **K-quant prefill GEMM.** Q4*K, Q5_K and Q6_K Linears past 64 rows (except
    on Intel Xe1 under ANV, row above) take a new register-blocked int8-dot GEMM
    (`native_gemm_dp4a_kq.comp`: 128 tokens by 64 weight rows per workgroup, 8
    by 8 outputs per thread, two 32-element k blocks per barrier pair, on the
    int8 coopmat GEMM's staging) where the per-dtype `native_gemm_mmq*\*`tile
    computed 4 by 4 outputs per thread and synchronized every k block. The
    integer sums are the old kernel's; only the float association of the
    per-block scaling moved. Per call on Qwen3-1.7B pp512: the fused gate/up
    13.6 to 8.0 ms, the Q6_K`ffn_down`8.0 to 4.1 ms, the 2048-wide projections
    2.3 to 1.3 ms. Turn it off with`INFR_TUNE=gemm.dp4a_kq=false`.
  - **Non-coopmat prefill attention (`attn_nc_fa.comp`)** register-blocks the
    score and output tiles, runs the softmax on every thread and keeps the
    output accumulator in registers: 6.5 to 2.3 ms per call on Qwen3-1.7B pp512.
    It now fits the 32768 bytes of shared memory every Vulkan device guarantees;
    it used to ask for 37632 (hd 128), 54016 (hd 256) and 47616 (hd 512).
  - **The int8 decode GEMV on an integrated GPU** computes four outputs per
    workgroup at every width (a discrete GPU keeps that below 2048 wide): on
    LFM3-1.7B (new in this release) the fused gate/up runs 544.4 us, `ffn_down`
    363.1 us and the lm_head 7.6 ms per token.
  - **Sibling Linears share one quantized input** on the non-coopmat GEMMs and
    on the m=1 int8 GEMV, and the Q6_K int8 GEMV reads a block's `d` and its two
    scales with one load each. On the RX 7900 XTX this is the only change that
    runs: Qwen3-1.7B tg128 447.5 and 447.3 to 479.6 and 479.1 t/s (the k and v
    GEMVs reuse the q projection's quantized input: 5376 to 3584 quant passes
    over 32 tokens); LFM3-1.7B tg128 and both pp512 are unchanged within noise.
- **Vulkan prefill of Q4_K, Q5_K and Q6_K weights now quantizes the activations
  to int8, as llama.cpp's Vulkan backend does, on devices running the AMD
  proprietary driver** (`DriverId::AMD_PROPRIETARY`; measured on the Windows
  driver only). Each 32-element block of activations is quantized to int8 once
  (shared by sibling projections that read the same input) and an integer
  cooperative-matrix GEMM (`native_gemm_i8cm_kq.comp`) reads the weight blocks
  raw, where the f16 coopmat GEMM rounded activations to f16 and dequantized
  every weight. The device must also pass the int8 accumulator-layout check at
  init, which now runs by default there. RDNA4 under that driver is excepted
  (`amd-proprietary-rdna4-i8cm-kq-off`, see Added). RADV and every other device
  keep their GEMMs. Turn it off with `INFR_TUNE=gemm_i8cm_kq.enabled=false`.
  pp512 on the RX 7900 XTX, two interleaved runs of three reps each against the
  previous build: Qwen3-1.7B Q4_K_M 7580.6 and 7504.5 t/s to 11901.5 and
  11869.9; LFM3-1.7B Q4_K_M (new in this release) 12098.1 and 12075.9;
  SmolLM3-3B Q4_K_M 4000.9 and 3994.2 to 6258.9 and 6253.3 (llama.cpp on the
  same files: 9612.77, 10172.32, 5437.08). Per call on LFM3 the fused gate/up
  runs 576.2 us and `ffn_down` 397.6 / 457.4 us (Q4_K / Q6_K). Decode and the
  integrated GPU are unchanged (Qwen3-1.7B there: 126.2 t/s pp512 before and
  after). **What it costs in accuracy**, over 1530 positions of wikitext-2
  against the f32 CPU reference: next-token top-1 agreement falls from 0.9987 to
  0.9765 (Qwen3-1.7B) and from 0.9987 to 0.9863 (SmolLM3-3B), mean KL divergence
  rises from 0.000003 to 0.001722 and from 0.000002 to 0.000730, and perplexity
  from 16.3126 to 16.3407 (+0.17%) and from 8.2475 to 8.2575 (+0.12%).
  llama.cpp's Vulkan backend on the same tokens: top-1 0.9824 and 0.9863, KL
  divergence 0.001792 and 0.000328 as scored from its `--kl-divergence-base`
  dump, whose 16-nat floor biases that score low; infr's logits scored through
  the same encoding give 0.001479 and 0.000335. Details in `docs/backlog.md`
  B192.
- **`quant_q8` quantizes eight blocks per workgroup** instead of one, with the
  same per-block arithmetic, so its results are unchanged. On a Qwen3-1.7B pp512
  forward on the RX 7900 XTX the quant passes took 3.35 ms over six per layer
  and now take 1.5 ms over four (the two repeats on the K and V inputs reuse the
  Q projection's).
- **CPU prefill of qwen35's causal convolution is several times faster.**
  `Op::Conv1dSilu` runs each tap across a whole row against a transposed kernel
  (a convolution LFM3's `Op::ShortConv` shares); the results are bit-identical
  to before. Per layer on a 512-token chunk (`INFR_PROF_OPS`, 16 threads, warm
  reps): 4137.6-4237.1 us to 690.4-698.2 us on Qwen3.5-0.8B. pp512 on the
  Windows box, two interleaved runs of four reps each: Qwen3.5-0.8B Q4_K_M 913.6
  and 882.6 t/s to 1052.8 and 1022.6. Decode is unchanged.
- **The KV-cache estimate is the allocation, and auto-sized Qwen3.5 / Qwen3.6
  contexts are about 3.4 to 3.5 times larger.** The context fit, the placement
  sweeps and the MoE expert budget used to price a model of the cache: every
  layer as per-token K and V rows, plus 64 spare rows per layer. They now sum
  the buffers a session allocates, through the functions that allocate them, at
  the backend's own row alignment, each buffer priced at what the device commits
  for it (the new `Backend::kv_alloc_cost`, which Vulkan measures; see the
  dedicated KV allocations under Fixed). A qwen35 DeltaNet layer (and an LFM3
  short-convolution layer) is priced at its fixed-size state, twice over: the
  live state and the one snapshot of it a slot keeps for MTP rollback and for
  resuming at a prefill boundary, so a context fitted to fill the device leaves
  room for the snapshot. Where the default context is clamped to VRAM it grows:
  computed from the files' own geometry, Qwen3.5-0.8B Q4_K_M with 4 GiB free
  fits 221 497 tokens where the old pricing gave 65 860, and Qwen3.5-4B
  UD-Q4_K_XL with 8 GiB free fits 131 265 where it gave 37 924 (the old figures
  are the old KV pricing under today's activation reserve). A device with room
  for the trained context is unchanged, and a qwen35moe model keeps more experts
  resident. Every other model's fit moves by the 64 rows per layer it no longer
  reserves.
- **Paged MoE decode on Vulkan reaches its no-readback path from a short prompt
  when the expert cache can hold the whole model.** A MoE layer decodes without
  reading its router ids back only once every one of its experts is in VRAM, and
  until now only a long prefill put the experts no token routes to there:
  decoding from a short prompt read router ids back on every layer of every
  token for as long as it ran. Now, when every expert pool has a slot for every
  expert, a background thread reads the experts no token has routed to (from
  wherever a miss reads them, straight into a host staging buffer) while the
  decode runs, and the decode copies them into free slots — never evicting —
  until each layer is wholly resident; the thread stops once nothing is left to
  fill. Reads start only after a whole forward without a miss, so they do not
  compete with the experts a decode is still routing to; a cache that cannot
  hold the model never fills. A fill whose read fails turns filling off for the
  session with a warning instead of failing the decode; only a token that routes
  to that expert fails, as before. On the RX 7900 XTX at `paging.cache=20g` with
  no prefill, interleaved runs: tg2048 Qwen3-30B-A3B 123.7, 123.8 to 167.6,
  168.6 t/s, ERNIE-4.5-21B-A3B (new in this release) 174.4, 174.5 (the bench's
  untimed warm-up run of the same length is where the fills land). The reads
  still cost a short decode a little before it gains: tg128 there goes from
  121.4, 119.8 to 117.0, 117.7 (Qwen3). After a 365-token prefill, at
  `paging.cache=4g paging.dram=12g`, and resident, throughput is unchanged.
  `paging.stats` prints each pool's `fills`.
- **Paged MoE decode on Vulkan is up to 11% faster** where the expert cache
  holds every layer: a paged decode token is re-recorded each time, and the GPU
  used to wait for the whole recording before starting. On the RX 7900 XTX,
  interleaved with the previous build, tg128 after a 365-token prefill at
  `paging.cache=20g`: Qwen3-30B-A3B 160.4, 158.7 to 176.8, 177.1 t/s,
  ERNIE-4.5-21B-A3B (new in this release) 177.9, 178.1 (resident: 186.4 and
  184.4). At `paging.cache=4g paging.dram=12g` Qwen3-30B-A3B goes from 76.7,
  79.8 to 82.5, 82.1; ERNIE decoding with no prefill at `paging.cache=20g` runs
  139.8, 139.1. Streamed dense prefill on the integrated GPU gains too
  (Qwen3-1.7B pp128 at `paging.cache=200m`: 117.3, 117.2 to 130.5, 130.2).
  Resident runs take no early cut.
- **Prefill on the CPU backend is 2.6-3.6× faster, and ahead of llama.cpp's CPU
  at 512 tokens.** Warm pp512 on a Ryzen 9 9950X3D, 16 threads, interleaved with
  the previous build: SmolLM3-3B Q4_K_M from 175-184 to 622-636 tok/s
  (llama.cpp: 579), Qwen3-30B-A3B Q4_K_M from 147-151 to 395-400 (llama.cpp:
  231); ERNIE-4.5-21B-A3B Q4_K_M, new in this release, runs 374-449 (llama.cpp:
  246). Short prompts gain too: pp16 SmolLM3 54-68 to 292-309 (llama.cpp: 381),
  Qwen3-30B-A3B 54-63 to 155-160 (llama.cpp: 120); ERNIE runs 101-121
  (llama.cpp: 111). Every result is bit-identical to before and every CPU golden
  is unchanged. The causes, in order of size: each op wrote a fresh
  multi-megabyte buffer, so the forward spent much of its time faulting in
  zeroed pages (`execute` now reuses the buffers the previous layer freed);
  Q4_K, Q5_K and Q6_K prefill Linears and MoE expert GEMMs run a packed AVX-512
  VNNI GEMM that carries four tokens per pass over an 8-row weight group (Q6_K
  from three tokens up, below which its per-row kernels are as fast), packs each
  group into per-thread scratch instead of allocating per call, and writes the
  row-major output directly instead of through a transposed temporary (Q5_K had
  no packed path at all; the dense Q6_K path rebuilt its whole-weight pack on
  every request); `Rope` ran on one thread and recomputed its angles per head;
  attention's q·k dots, and an f32 MoE router's, waited on one FMA chain at a
  time; and the MoE down stage un-transposed a whole layer's output with a cache
  line per element. The dense Q6_K pack cache is gone, so
  `kernels.cpu.repack_mb` now bounds only the fused-gate/up MoE Q4_K packs.
  Decode is unchanged.
- **MoE decode on the CPU backend is 3.4-3.5× faster.** A single-token MoE step
  runs its routed experts on f32 activations, and dequantized every expert
  weight row through the general host dequant first: four allocations and two
  passes per row. Expert rows in every affine quant (Q4_0, Q4_1, Q5_0, Q5_1,
  Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) are now decoded 256 elements at a time on
  the stack and fed straight into the dot, with the same bits as before, so
  every output is unchanged. The codebook and fp4 formats (the IQ and TQ quants,
  MXFP4 as gpt-oss's experts use, NVFP4, Q2_0) still take the old path. Warm
  decode on a Ryzen 9 9950X3D, 16 threads: Qwen3-30B-A3B Q4_K_M from 7.5 to 26.1
  tok/s (llama.cpp: 31.01); ERNIE-4.5-21B-A3B Q4_K_M, new in this release, runs
  25.2 tok/s (llama.cpp's CPU: 29.70). Prefill is unchanged.
- **Vulkan MoE prefill and decode are faster, and so is dense prefill on the AMD
  Windows driver.** Interleaved with the previous build on an RX 7900 XTX (AMD
  Windows driver, idle machine), pp512 / tg128 tok/s: ERNIE-4.5-21B-A3B Q4_K_M
  (new in this release) 3021-3043 and 187.5-187.6 (llama.cpp Vulkan: 4032 /
  213.3); Qwen3-30B-A3B Q4_K_M 2855-2858 → 3118-3131 and 173.8 → 191.7
  (llama.cpp: 3798 / 202.8); SmolLM3-3B Q4_K_M 3615-3640 → 4020-4022 prefill,
  decode unchanged (229.9-230.1 → 229.4-229.6; llama.cpp: 5462 / 256.6). The
  Q6_K int8 GEMM (most Q4_K_M MoE quants' `ffn_down_exps`, and dense Q6_K
  prefill on GPUs without f16 coopmat) stepped through k 16 elements per barrier
  pair and decoded every weight byte with its own load, running 3.7× slower than
  the Q4_K one on ERNIE's down shape; it now stages 32 elements per step from
  word loads (3309 → 1080 us per layer at pp512; on the Raphael iGPU
  Qwen3-0.6B's Q6_K GEMMs 152.5 → 113.9 ms per pp512, prefill 273.5-273.6 →
  280.5-280.6). Its outputs move at ulp level against the old kernel (float
  accumulation order; the integer sums are unchanged). On the AMD proprietary
  driver only, the prefill GEMM's narrow-grid split-K window also scales with
  the compute-unit count (never below the old 128 workgroups), so
  128-192-workgroup projections on a 96-CU GPU split too (`attn_output` 458 →
  302 us on Qwen3-30B-A3B); every other driver, RADV included, keeps the old
  window. The router top-k picks each expert with subgroup operations instead of
  a seven-step shared-memory tree and reads the row from shared memory (13.1 →
  8.8 us per layer on ERNIE decode), and the one-row f32 router GEMV streams
  vec4 (12.0 → 4.5 us). Router logits and the reordered split-K sums move
  results within the existing GPU-vs-CPU parity tolerances; the top-k picks
  experts by the same rule (highest score, then lowest id).
- **Chat templates turn non-strings into text as Python's Jinja2 does**, which
  is what Hugging Face's `apply_chat_template` renders with and so what models
  were trained on: `True`, `False`, `None`; floats as Python's `repr` (`1e-07`,
  `1e+16`, `2.0`, `0.30000000000000004`); lists and dicts as Python's `repr`
  (`{'a': [1, 'x', True]}`). This covers bare `{{ }}`, `| string`, `| join`,
  `upper` / `lower` / `capitalize` / `title` / `trim` / `replace`, `%s` and
  spec-less `{}` fields of `| format` and `str.format`, and `~` on a list or
  dict from the request. They used to print `true`, `none`, `0.0000001` and
  JSON-style containers. Prompts that change where a template prints such a
  value: Qwen3.5, StepFun 3.5, ByteDance Seed-OSS, MiniCPM5 and MiniMax-M3 in a
  replayed tool call's arguments (a bool, null or exponent-range float now reads
  `True`, `None`, `1e-07`); Apriel 1.5 and 1.6 in their tool block
  (`tool | string`); Gemma 4 for a parameter typed `["string", "null"]`
  (`['STRING', 'NULL']`); functionary v3.2 for a bool default (`False`) and
  GigaChat3 for a list default. Plain chat renders as before for every cached
  template. `~` on a float still writes Rust's digits (`0.000001`,
  `10000000000000000.0`), which GigaChat3 and functionary v3.2 print for a float
  default or bound.
- **`tojson` and every other float print break ties as Python does.** When two
  shortest digit strings are equally close, Python's `repr` and `json.dumps`
  keep the even one (`1125899906842624.25` prints `1125899906842624.2`); infr
  printed the odd one (`…4.3`). Other floats print as before.
- **`minijinja` and `minijinja-contrib` move to 2.24.0**, which also changes how
  templates run: `{% set %}` inside a `for` loop no longer leaks into the next
  iteration; `.items()`, `.get()` and `.keys()` on a mapping with a key of the
  same name call the method (2.21 refused "object is not callable" on any tool
  schema with an `items` key, which is every array parameter, wherever a
  template iterated it with `.items()`); a keyword argument takes an inline `if`
  (`tojson(indent=2 if x else none)`); a string repeated past 100,000,000 bytes
  is refused. GigaChat3 and 3.1 (`.items()` on a tool's parameters) and
  muse-glimmer and muse-spark (the inline `if`) were refused for every
  conversation with tools, and every conversation, respectively, and now render.

### Fixed

- **`kv.overflow_reserve_mb` (`INFR_KV_OVERFLOW_RESERVE_MB`) is read.** It is
  the device memory, in MiB, a cache `kv.overflow` spills leaves free on top of
  what the run is priced to need after it; unset adds nothing, and a cache that
  fits is sized without it. Nothing read the key before, so the documented
  default of max(12% of VRAM, 2 GiB) was never applied.
- **`gemv.variant = wg128` computes the right Q4_K decode GEMV**, in both its
  plain build and the fused-residual build the decode Linear+Add takes. Its
  128-thread workgroup reduced its partial sums through a 64-slot shared array
  starting at stride 32, so threads 64 to 127 wrote past the array and their
  half of the dot product was dropped. The reduction in `native_gemv_rm_v2.comp`
  now spans the workgroup. The default variant (`reg`) and the other variants
  compile to the same SPIR-V as before.
- **A process that builds many Vulkan backends keeps its GPU.** Every
  `VulkanBackend` and every `VulkanBackend::enumerate_devices` (`infr devices`)
  created and destroyed a `VkInstance` of its own, and the NVIDIA driver
  (620.73.04) stops listing its GPU after 21 instance lifetimes in one process,
  so a test suite or `infr tune check` that built more backends than that lost
  the device partway through. The process now creates one instance, on first
  use, and shares it: a backend creates and destroys only its own `VkDevice`,
  and the instance is never destroyed, which also saves its creation cost on
  every backend after the first. A failed creation (no loader, no driver) is not
  kept, so the next backend tries again. How the loader's environment is read
  now is under Changed.
- **The Vulkan memory guard counts an allocation from the moment it is made on
  Mesa ANV.** On a unified-memory Intel iGPU, ANV reports
  `VK_EXT_memory_budget`'s budget as about nine tenths of the host's available
  memory plus the process's usage, so a new allocation raised the budget and the
  usage together and the free figure did not drop until its pages were written.
  The allocation guard (shared-block charging included), the context fit before
  and after the weight load, the `kv.overflow` placement and the unified-memory
  spill all read that figure, so the guard admitted any number of unwritten
  allocations and a context sized from the room could come out larger than the
  device could hold. A backend on Mesa ANV with unified memory now makes three
  unwritten 64 MiB allocations when it opens and measures the free figure of the
  heap they land in. Where the median drop is under half of one (32 MiB), every
  later reading is held at the per-heap budget read then, so the room is that
  budget less what the process holds, or the live figure when that is lower.
  Where the drop is at least that, where the device refuses the allocation, and
  on a device without `VK_EXT_memory_budget`, no ceiling is set and the reading
  is used as before. Where that heap has under 96 MiB free before a round, the
  probe is skipped and no ceiling is set either; on ANV that means under about
  107 MiB of host memory available at open, and that backend is then left
  unguarded as before for its life, so the defect returns if the host frees
  memory later. `kernels.vulkan.vram_limit` caps the result as before. On ANV
  the guard now refuses allocations it used to admit, and an auto-sized context
  can come out smaller: memory the host frees after the backend opens, including
  pages a backend closed just before freed, is not seen by it. Every other
  driver skips the probe and keeps its reading as before. The probe was run only
  on the Intel iGPU so far.
- **Vulkan RoPE takes the CPU reference's angle, and accurate sine and cosine of
  it, on drivers with loose transcendental built-ins.** Every rotary shader
  (`rope.comp`, `qk_norm_rope.comp`, `qk_norm_rope_interleaved.comp`,
  `mla.comp`) took its frequency from GLSL `pow`, its YaRN / `rope_freqs` divide
  from `/` and its rotation from `sin` and `cos`, which Vulkan lets be off by
  several ulp and by 2^-11 absolute. Mesa ANV on Intel uses that slack: `pow`
  was up to 11 ulp off, `sin`/`cos` up to 3.4e-5 below 1000 rad and meaningless
  past it, so a llama3-style rope at position 131070 missed the reference by 2.7
  times its tolerance. They now share `rope_angle.glsl`, which takes no
  transcendental built-in. The angle is bit for bit the CPU's `pos * freq`, then
  `/ divisor`: the divide equals binary32 `/`, and the frequencies are the CPU's
  own `rope_freqs` table, built once per (theta, rope width) on the host and
  bound to the shaders (`VulkanBackend::rope_freq_table`). Sine and cosine are
  not bit-identical: they are within 2^-22 absolute of the exact values for
  angles up to 2^24 rad (1.8 × 2^-24 measured on Intel), which is the domain the
  GPU test `rope_angle_matches_f64` covers; a session that could reach a larger
  angle is refused (see Changed). The extra arithmetic costs some prefill speed.
  On the Intel iGPU (Mesa ANV, packed int8 dot on for every build, two
  alternated rounds of `infr bench -r 3`), against the build before this fix,
  Qwen3-1.7B Q4_K_M pp512 went from 152.4 / 152.5 to 150.4 / 150.0 t/s and tg128
  from 17.6 / 17.5 to 17.4 / 17.5; gemma-3-1b-it Q4_K_M pp512 from 353.4 / 352.9
  to 352.7 / 352.6 and tg128 from 15.1 / 15.0 to 17.8 / 17.7. That decode gain
  is larger than anything RoPE cost before, and its cause is not known yet
  (B-GEMMA-DECODE-ROPE-GAIN). On the RX 7900 XTX (AMD Windows driver 2.0.353,
  six alternated rounds of `infr bench -r 3`), against the build before this
  fix, Qwen3-1.7B Q4_K_M tg128 went from 451.76 to 452.67 t/s and pp512 from
  11542.20 to 11514.98, and gemma-3-1b-it Q4_K_M tg128 from 420.96 to 418.93.
- **Expert-parallel MoE prefill on Vulkan stays inside the guaranteed workgroup
  limit.** The band remap after each MoE layer's top-k (`moe_ep_band_remap`)
  dispatched one workgroup per (token, slot) assignment where each workgroup
  covers 64 of them, so `INFR_EXPERT_PARALLEL` with a top-8 model at an 8192-row
  chunk (`INFR_UBATCH=8192`) asked for 65,536 workgroups in one dimension, past
  the 65,535 that a device enforcing Vulkan's minimum (Mesa ANV) accepts. It now
  dispatches 64 times fewer; the output is unchanged.
- **A `</think>` with no `<think>` before it no longer panics `infr serve`.** A
  reply that streamed content and then emitted a stray closer panicked the
  reasoning/content splitter (`ChatStream`), failing the request; pushed in one
  piece, the same reply silently lost the text before the closer. Only a closer
  after an opener ends reasoning now, and a stray one is shown as content text,
  so the split no longer depends on how the reply was chunked. The non-streaming
  history parser (`split_think`) still reads the text before a stray closer as
  reasoning, which a stream cannot do once that text has gone out.
- **An MTP-enabled model applies a request's penalties.** The MTP draft-verify
  loop applies none, so a request that carries `presence_penalty`,
  `frequency_penalty` or `repeat_penalty` now runs the ordinary decode instead
  (on the CPU, Vulkan and Metal backends); requests without them still take MTP.
- **Qwen3.5 files that write `attention.head_count_kv` per block load.** The key
  may be one entry per block, 0 on the gated-DeltaNet blocks, where infr read
  only the scalar form. The full-attention blocks must agree on one positive
  count, which becomes the model's KV head count; the recurrent blocks' entries
  are not read (contributed in PR 113). A wrong-length array, a non-integer
  entry, disagreeing attention blocks or a file with no attention block is
  refused by name, and so is `full_attention_interval = 0`. A `recurrent_layers`
  layout infr cannot place is reported before any of these. Such a per-block
  array is accepted by infr only: llama.cpp shapes every attention layer's K and
  V by block 0's entry, which is a recurrent block's 0 in these files. The other
  architectures that read one KV head count read such an array too: a uniform
  array is that one count; an array whose attention blocks disagree is refused
  by name. Such a file used to fall back to the query head count without a word.
  gemma4 and diffusion-gemma read their array per layer kind and LFM3 reads its
  own (zeros mark its short-convolution layers); the deepseek2 and deepseek32
  MLA attention has one KV head and reads no count.
- **A malformed `attention.head_count_kv` is refused instead of crashing or
  reading past the KV cache.** Attention maps query head `h` to KV head
  `h / (head_count / head_count_kv)`, so a KV head count above
  `attention.head_count` divided by zero and one that does not divide it (32
  query heads over 24 KV heads) read K and V heads past the cache, on the CPU
  and in the Vulkan shaders. Every reader of `{arch}.attention.head_count_kv`
  (the scalar, a per-block array entry, gemma4's and diffusion-gemma's per-layer
  array, LFM3's array) now refuses such a count when the model config is built,
  naming the key, the layer and both values. gemma4 and diffusion-gemma used to
  read two entries of their array (the first sliding-window layer's and the
  first full-attention layer's) and fall back to `attention.head_count` for a
  value that is not an integer; they now refuse an array whose length is not
  `block_count`, an entry that disagrees with the other layers of its kind (infr
  builds one count per kind where llama.cpp builds each layer at its own), and a
  value of the wrong type. A zero `attention.key_length` or
  `attention.key_length_swa`, or an `embedding_length` smaller than
  `attention.head_count` with no `key_length`, is refused too, where it left the
  attention a zero head dimension. So is a head count, KV head count or head
  dimension past 32 bits, or `attention.head_count` times the head dimension
  past 32 bits: the graph's ops carry these as `u32`, where a head count of 2^33
  over 2^32 KV heads passed the divisibility check and truncated to 0. A gemma
  `attention.sliding_window_pattern` array that does not repeat the period infr
  reads from it (one past its first `false`), or has other than `block_count`
  entries, is refused by that key, naming the first entry that breaks the
  period; infr places sliding-window layers by that period alone, so such a file
  was built with other layers windowed than it declares.
- **Vulkan placement prices the KV cache formats the session allocates.** Dense
  placement priced an explicit `kv.type_k`/`kv.type_v` pair as f16 (or as q8_0
  on its auto-q8 rung), so an f32 pair could be placed resident against half the
  cache it then allocated and a q8_0 pair could be refused a tier it fitted
  (contributed in PR 114). The MoE expert budget priced both sides as one format
  in the same way (contributed in PR 116). Every estimate (the context fit, the
  spill rung, dense placement, the MoE budget) and the runner now resolve the
  pair through one function, so a format the runner falls back from — turbo2/3/4
  on heads that are not a multiple of 128, q8_0 or a low-bit block quant on rows
  that are not whole 32-element blocks — is priced as the f16 it allocates
  rather than as the format named.
- **The CPU arena budget holds back an explicit KV format.** A CPU run priced
  its KV cache at f16 whatever `kv.type_k`/`kv.type_v` said, so an f32 cache was
  reserved at half its size; it is now priced in the formats the CPU runner
  allocates.

- **Vulkan prefill of a MoE model whose expert width (`n_ff_exp`, or the model
  width) is not a multiple of 64 no longer gives NaN or wrong logits.** The
  batched expert GEMMs that run prefill chunks of more than `moe.small_m` rows
  cover their output width in whole 64-column tiles; a width under one tile got
  no workgroups and a longer one lost its last partial tile, so the expert FFN
  read uninitialised scratch there. Shorter chunks were right. Such a model now
  prefills on Vulkan in chunks of at most 64 rows (an explicit `INFR_UBATCH`
  included), all through the small-m expert path, which is slower than the
  batched GEMMs, and the recorder refuses a partial-tile width by name. Files
  whose widths are multiples of 64 are unchanged — Qwen3-30B-A3B (768 and 2048)
  and ERNIE-4.5-21B-A3B (1536 and 2560) are; no shipped MoE file is known that
  is not. The failure was seen on a synthetic DeepSeek-V2 file with
  `n_ff_exp` 32.
- **`infr pull` gives the connections a finished file frees to the files still
  downloading, whatever mode they started in.** A file of more than one 64 MiB
  range now starts as ranges whenever the server serves them, even when every
  connection is busy on other files; on one connection it is one request for the
  whole file. It used to stream in that case, and a stream never takes a second
  connection, so the tail of a shard set finished on one connection per file
  while the rest of `hub.pull_jobs` sat idle. Now a file still downloading takes
  freed connections at its chunk boundaries, up to one per 64 MiB range it has
  left. Files that start together also split the spare connections
  (`ceil(spare / starting files)` each) instead of the first one taking them
  all. A server that answers a range with fewer bytes than asked keeps the whole
  ranges it sent and is asked again for the rest. `hub.pull_jobs` of 0 or 1
  still means one stream and one request per file for a fresh download (a ranged
  partial already on disk is finished as ranges on that one connection).
  Measured on `Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M` (4.68 GB, two shards),
  cold, two alternated runs each: at `hub.pull_jobs = 2`, 62.3 / 91.2 s before
  against 64.5 / 62.7 s after; at the default 8, 58.3 / 59.3 s against 59.0 /
  64.4 s. The link (about 80 MB/s) capped both, so the gain shows only when one
  connection is slow.
- **A weight file that changes under a streaming run now fails the read that
  touches it, instead of serving other bytes as weights.** With host or disk
  paging on (`INFR_DRAM_CACHE`, or the streamed Vulkan tiers), each block read
  re-stats the shard it read and fails with
  `model file changed while it was being streamed: <path> (size changed A -> B bytes | modification time moved, size unchanged) …`
  when the file was truncated or rewritten in place since the model was loaded
  (`cp new.gguf live.gguf` is both). The pager's reader also no longer re-opens
  the model by path: a model replaced by rename (`infr pull`'s way of installing
  a file) between the load and the first paged read used to be read at the old
  file's offsets when the two were the same size; it now keeps reading the file
  that was loaded, as the mapping does. A file changed between the load and the
  reader's creation is refused with
  `model file changed after it was loaded, before it was streamed`.

- **A prefill on a Vulkan GPU without cooperative matrices no longer refuses a
  wide GEMM.** The tiled GEMMs that tier runs (the int8-dot `mmq` builds of
  every quantised format, and the float `fma` GEMM for f16 / bf16 / f32 weights)
  failed with
  `vulkan adapter: non-coopmat prefill GEMM (m=…, out_f=…) needs N workgroups in one grid dimension, past the 65535 every Vulkan device guarantees`
  once `ceil(m/64) * (out_f/64)` passed that limit, which a user-set
  `INFR_UBATCH` on a very wide projection could reach. They now split such a
  grid in two dimensions, as the other wide kernels do, with byte-identical
  output. The resident Q4_K `mmq` GEMM a coopmat device takes for some Q4_K
  shapes had no check at all and could be truncated by a driver that enforces
  the limit (Intel ANV); it splits too (as does its Q6_K twin, which only tests
  call). Grids under the limit are dispatched as before.

- **Each backend in a process gets the default prefill chunk of its own device
  class.** The default chunk came from the class of the first Vulkan device the
  process opened, so a session on an integrated GPU opened after one on a
  discrete card (`infr multi` with a model on each) prefilled at the discrete
  chunk, which can trip the integrated GPU's watchdog, and a CPU run after an
  integrated GPU took the integrated GPU's smaller chunk. A process with one
  backend gets the same chunk as before.
- **gemma4 files whose KV-sharing layers omit their K/V tensors now load.** A
  file that declares `gemma4.attention.shared_kv_layers` may leave `attn_k`,
  `attn_v` and `attn_k_norm` out of the layers that read an earlier layer's
  cache, as llama.cpp allows; the `gemma-4-E4B-it-qat-GGUF` files checked
  (unsloth UD-Q2_K_XL, prithivMLmods Q2_K) drop them from 18 of 42 layers. The
  loader required `attn_k` and `attn_k_norm` on every attention layer and
  refused such a file with `tensor not found: blk.24.attn_k.weight`. They are
  now loaded on a sharing layer only when present; a layer that computes its own
  K/V still refuses a missing one by name, and files that ship them on every
  layer (gemma-4-E2B) load exactly as before.
- **A Vulkan context is sized before the weights load as the load will leave it,
  so a device too small for a usable window is refused before the weights load,
  and no run keeps a context too small to use.** The fit before the load (the
  default context's clamp and its q8_0 and refuse rungs, the explicit `--ctx`
  q8_0 rung, `--ctx N%`, and `infr serve --parallel`'s per-slot window) held
  back only the weights' file bytes, so it promised a window that the re-clamp
  after the load then cut, or refused after a full weight load. It now also
  holds back the weight arena's block rounding (at the least), the upload
  staging ring and the reserve the re-clamp keeps for the driver's later
  allocations. The re-clamp never keeps less than 1024 tokens, or the window
  asked for when that is smaller: below it, a session whose cache format is
  unset is served with a q8_0 cache if that holds the minimum,
  `INFR_KV_OVERFLOW` keeps the minimum with the cache spilled, and otherwise the
  run is refused naming what fits and what to try. On the integrated GPU under
  `INFR_VRAM_LIMIT`, Qwen3-0.6B Q4_K_M was refused after a full load at 1000 MiB
  above what was in use and ran with 524 and 980 tokens at 1100 and 1150 MiB; it
  is now refused before the load at 1000 and 1100 MiB and runs with 1641 tokens
  in q8_0 at 1150. Qwen3.5-0.8B Q4_K_M was refused after a full load at 1100 and
  1200 MiB and is now refused before it. Where the clamp binds, the context is
  now 108 tokens (Qwen3-0.6B) and 780 to 816 tokens (Qwen3.5-0.8B) smaller than
  before, because that device charges about 12.4 MB less for the staging ring
  than its size; on the RX 7900 XTX, which charges the ring in full, the sweep's
  contexts end within 276 tokens of the old ones, above or below, varying
  between runs. Two format choices move with the honest figure: a default
  context whose q8_0 cache used to reach the trained window before the load (so
  q8_0 was pinned, then cut after it) may now miss it, and then stays f16 at
  fewer tokens; and an explicit `--ctx` close to the device's limit gets a q8_0
  cache where it got f16, which would have used the driver's reserve. Without a
  limit both models keep their trained window. A session with no room for even
  that minimum is refused at load ("this model does not fit the device's free
  memory..."), where it used to load and then fail every request with "prompt N
  - gen M exceeds the session KV capacity 0".
- **Vulkan KV cache buffers each get their own device allocation, so a context
  the fit accepts is no longer refused, or over-committed, over a shared
  block.** A KV buffer below the 32 MiB dedicated threshold (every buffer of a
  context clamped small, recurrent states, snapshots) was sub-allocated from
  gpu-allocator's shared 256 MiB blocks, and a buffer that opened a new block
  committed all of it, which neither the context fit nor the VRAM guard priced.
  Every `BufferUsage::KvCache` buffer is now its own `vkAllocateMemory`, and
  `Backend::kv_alloc_cost` (an `infr_core::KvAllocCost`) prices one: its size
  rounded up by a step for small buffers and one for buffers of 2 MiB and more,
  plus a fixed cost per allocation, all measured when the backend is built off
  the process heap usage of a few probe allocations. On the integrated GPU
  (RADV, RAPHAEL_MENDOCINO) that is a 4096-byte step in both classes and no
  overhead; that is the only device it was measured on: under the AMD Windows
  driver the probe over-prices each buffer (see Known issues), and a device that
  cannot report its heap usage is priced by a guess (a 64 KiB and a 2 MiB step).
  On the integrated GPU with Qwen3-0.6B Q4_K_M, `INFR_VRAM_LIMIT` from 2660 to
  2730 MiB used to refuse the run at the guard and now runs (2640 to 2740 MiB,
  contexts 13 060 to 13 974); what the KV allocation took from the device beyond
  the estimate fell from 112 779 264 and 276 389 888 bytes (at 2640 and 2740
  MiB) to 335 872 at every limit. A KV allocation that would pass the device's
  `maxMemoryAllocationCount` is refused with the count and the limit.
- **The Vulkan VRAM guard charges a pooled buffer what it commits.** A
  device-local buffer below the dedicated threshold (activations, attention and
  MoE scratch) is sub-allocated from one of gpu-allocator's shared blocks, which
  the driver's live budget counts whole from the moment the block is opened. The
  guard charged the buffer its own size on top, so near the budget it refused a
  buffer that fit in an open block and committed nothing, and admitted one that
  opened a new 256 MiB block when only the buffer's size was left. Under
  `INFR_VRAM_LIMIT` on the RX 7900 XTX, an 8 MiB activation buffer was refused
  with 4 186 112 bytes of room in a block that had room for it, and one that
  opened a block left the device 130 027 520 bytes past the budget; the
  integrated GPU did the same. The guard now keeps a copy of gpu-allocator's
  shared blocks and charges nothing for a buffer that fits an open block and the
  whole block for one that opens a block, whatever the buffer's size; its
  refusal names the block. A device without `VK_EXT_memory_budget` is charged as
  before.
- **The production CPU's int8 activations keep the rest of a block that holds an
  outlier.** The int8 activation quantizer for K-quant, IQ, TQ and 256-wide Q8_0
  weights (`quantize_q8`) took one scale per 256 activations from the block's
  largest magnitude, so a few very large activations rounded the rest of their
  block to 0 or ±1. The first token's massive-activation dimensions do that in
  every projection: against the CPU reference (`kernels.cpu.reference`),
  position 0's KL was 5.58 and 1.92 on SmolLM3-3B (top-1 changed on a chat
  prompt), 0.60 on ERNIE-4.5-0.3B and 0.086 on Qwen3-0.6B; llama.cpp's CPU,
  whose `Q8_K` activations are the same scheme, measures 1.85 on SmolLM3-3B's. A
  block whose one or two largest magnitudes stand sixteen times above the rest
  now carries them in a sparse part on their own scale, and its dense codes take
  the scale of what is left. Position 0 is at 4e-5 to 1.3e-2 on the same models;
  away from position 0 the distance is level to slightly lower (geometric-mean
  KL ratio 0.70 to 0.98 per model), with single positions moving both ways. The
  split is not only a first-token event: on the inputs of the FFN down
  projections it fires all through a sequence (1.6 to 38% of rows, by model and
  weight format). The sparse part is dotted from the weight elements at its
  codes alone, the one-row kernel's own expression: per weight row about 6 ns
  against 115 for a K-quant part, and in a prefill the elements are decoded once
  per weight row for every row's parts, inside the packed GEMM's group tasks.
  Against the build before the split, prefill medians are now -0.69% / +1.43%
  (Qwen3-1.7B native / baseline), -0.03% / -0.06% (gemma-3-1b), +1.30% / +0.64%
  (ERNIE-4.5-21B-A3B) and -0.30% / +0.57% (Qwen3-30B-A3B), inside the protocol's
  noise of about 1.2%. Decode is level. The quantizer also clears an ordinary
  block from its max pass (a bound on the sum of magnitudes) instead of a second
  pass. The grid formats (IQ1/IQ2/IQ3) gain less (backlog B223). Blocks without
  such outliers quantize to the same bits as before. Measurements and the
  options weighed are in `docs/cpu-activations.md`. **Upgrade note:** the
  production CPU's output changes once for every model whose activations carry
  such outliers (the CPU goldens were re-blessed, Windows and Linux under WSL
  agreeing); one-token llama.cpp parity dumps now differ at position 0 by design
  (B212).

- **A lost GPU reported one submit late now names the forward before it (issue
  94).** After a watchdog cuts a forward short, some drivers let that submit
  finish and report the lost device only on the next one (RADV after amdgpu's
  soft recovery; AMD's Windows driver just past its limit), so the error named a
  copy or the following forward. Every fatal GPU error now also lists the last
  forward segments submitted, newest first, each with its dispatch count, first
  and last kernel, how long before the failure it was submitted and how long it
  ran on the GPU.

- **A GPU submit that never completes is an error, not a hang.** Every Vulkan
  host wait (segment fences, replays, one-shot copies, `Backend::sync`,
  teardown) now waits at most `device.gpu_wait_timeout_ms`
  (`INFR_GPU_WAIT_TIMEOUT_MS`, default 120 s, at least 5 s; `0` waits forever).
  Before, a submit whose work the GPU dropped left the process spinning one core
  forever. A wait past the bound, or a lost device, now returns an error naming
  the submit (dispatch count, first and last kernel), the time waited, the fence
  state and, where the device offers `VK_EXT_device_fault` (now enabled when
  offered), the driver's fault report; the backend then fails every later call
  with that error without touching the device, and leaks rather than frees what
  the GPU may still be using, so teardown cannot hang either. Waiting no longer
  needs a submit of its own: the fence rides on the submit that carries the
  work. **Known cost:** on AMD's Windows driver this costs decode about 0.4%
  (Qwen3-1.7B tg128: 476.87 against 478.59 t/s on an RX 7900 XTX, 27.20 against
  27.31 on a Ryzen integrated GPU) and prefill up to 0.5%, because the driver
  reports a fence signalled later than the old unbounded `vkQueueWaitIdle` sees
  the work complete: waiting with `vkQueueWaitIdle` recovers it on both GPUs.
  Accepted for now, since an error beats a hang; backlog B222 has the
  measurements and the alternatives. **Dropped work is detected on forward
  segments only:** after a watchdog reset AMD's Windows driver signals the fence
  of work it threw away, and a forward segment (prefill chunks, the static
  decode path) whose fence signals without its closing GPU timestamp is the same
  error, where before a timestamp read waited on it forever (the runs that hit
  it, SmolLM3-3B at `-u 2048` on the Ryzen integrated GPU among them, now
  complete: see the work-budget entry under Changed). Replayed and chained
  decode tokens, one-shot copies, staging copies and queues without timestamps
  have no such check: a reset there is reported by the next submit, and the step
  it hit may return wrong output first (backlog B222).

- **Equal logits sample the same token on every toolchain.** The CPU backend's
  `Op::Sample` and the host sampler's top-k path ordered equal logits by
  unstable sorts with no tie-break, so which of two equal tokens a draw picked
  depended on the standard library's sort; ties now go to the lower token id, as
  the nucleus path already did. The q4_1 and q5_1 KV cache quantizers took a
  block's least value with `f32::min`, which may return either zero when a block
  holds both `+0` and `-0` (x86 and AArch64 lowerings differ), so the stored
  minimum's sign bit could differ by architecture; they now take the first of
  equal values. The decoded values were the same either way.

- **Q8_0 weights give the same CPU result on an AVX-512 machine as on any
  other.** The AVX-512 one-row and batch Q8_0 kernels (a whole number of
  256-element super-blocks) summed each pair of blocks before scaling them,
  `d8 * (d0 * i0 + d1 * i1)`, where the scalar and AVX2 kernels add `d8 * d * i`
  block by block, so their results differed in the last bits and greedy text
  could fork on near ties. They now compute the scalar expression; Qwen3.5-0.8B,
  whose Q8_0 tensors take it, prefills and decodes on the CPU at the same speed
  within run-to-run noise. Upgrade note: CPU output on AVX-512 machines changes
  wherever a model has such Q8_0 tensors; of the cached CPU goldens only
  Qwen3.5-0.8B Q4_K_M changed (both cases, re-blessed). Every kernel family is
  now held to its scalar kernel's bits at every tier the host has
  (`kernels/tier_tests.rs`).

- **A fixed attention split count above 8 is refused** instead of dispatched:
  the coopmat attention prefill sizes its split partials for 8 splits, so a
  larger count wrote past the end of that buffer. The `attn_flash.splits`,
  `attn_pv.splits` and `*.max_splits` tuning parameters carry the bound, and the
  startup error names the setting; 0 selects the split policy.

- **Q5_0 weights give the same result on the CPU at one row as at several.** A
  one-row `Op::Linear` on a Q5_0 weight (every decode step, and the prompt's
  last token, whose logits pick the first generated token) dequantized the row
  and took an f32 dot, while prefill quantized the activations to int8 and ran
  `vec_dot_q5_0_32_batch`, so a token's projection depended on how many tokens
  shared its graph, and a chunked prefill differed from one token at a time. One
  row now runs the same int8 kernel, as Q4_0, Q4_1 and Q5_1 already did.
  **Output changes on every model with Q5_0 tensors**, among the cached ones
  gemma-3-1b Q4_K_M (its `attn_q`, `attn_k`, `ffn_gate`, `ffn_up`) and
  Qwen2.5-0.5B q4_k_m (including its tied embedding and output head). The cost
  is accuracy: on gemma-3-1b Q4_K_M against llama.cpp's CPU logits (50 prompt
  lengths) mean KL rose from 7.04e-3 to 8.64e-3 and top-1 agreement fell from
  48/50 to 45/50. The gain is decode speed, 2.2 to 8.8 times on the measured
  shapes (one-row `Op::Linear`, median per shape of each round, three rounds
  interleaved with the previous build while other builds shared the machine, in
  × out: 4096×4096 1.03-1.10 ms to 0.39 ms, 4096×14336 3.22-3.56 ms to 1.15-1.48
  ms, 14336×4096 9.9-11.9 ms to 1.33-1.63 ms). `docs/backlog.md` B201 records
  the trade and the f32 alternative declined.
- **`Op::Mla`'s `io()` now lists its `freq_factors`**, which the CPU arm reads.
  Since the CPU and Metal interpreters load only the inputs some op's `io()`
  names, an MLA layer whose YaRN divisors no `Op::Rope` of the same graph also
  read would have read an empty vector. A test now holds every op's `io()` to
  every tensor field it has (`io_names_every_tensor_an_op_holds`).

- **A panic inside a CPU kernel now fails the forward with its own message.**
  The CPU thread pool replaced a task's panic with a generic
  `spin-pool: a task panicked`, and kept running every remaining task of the
  job, each of which usually panicked the same way and paid the panic hook
  again. It now re-raises the first task's own panic on the calling thread (an
  out-of-bounds slice reports its index and length) once every thread has
  stopped, and skips the tasks no thread had started. The expert read lanes and
  multi-shard block reads re-raise their thread's own panic as well.
- **A `CpuBackend` can be reused after a forward panicked.** The panic left
  every owned buffer the op held poisoned, so a library caller that caught it
  and ran the same backend again failed on the first lock. The locks now
  recover; the buffers' contents after a panic are unspecified, so such a caller
  must discard or rewind its session state. Nothing changes for `infr serve`: it
  never reused a CPU backend after a panic (the resident is dropped, and each
  dense generation allocates its own KV cache).
- **The CPU backend refuses a graph that binds one owned buffer to two operands
  `Op::MoeFfn` or `Op::Mla` holds locked at once** (two expert banks, the router
  and a bank, the MLA cache and `wk_b`/`wv_b`). Such a graph used to hang the
  forward with no message; it now panics naming the op and both operands.
- **A shader that fails to compile now stops the build with one clear message**
  (#93). A `glslc` too old for infr's shaders used to surface as a bare
  `glslc failed for shaders/...` panic per worker thread, with the real
  diagnostic buried above it (shaderc 2023.8, Ubuntu 24.04's package, failed
  inside its optimizer on `deltanet_prep.comp`). `infr-vulkan`'s build script
  now reports the first failure only, naming the shader and its defines, the
  `glslc` that ran and its version, and what `glslc` printed, with what is
  known: shaderc 2026.1, 2026.3 and 2026.4 build every shader, 2023.8 does not.
  A `glslc` that printed nothing or could not be started is reported as that,
  not as a too-old toolchain. The shaders most likely to trip an old `glslc`
  (`deltanet_prep` and one each for E4M3, bf16 and int8 cooperative matrices,
  packed integer dot products, buffer references and clustered subgroups)
  compile first, so such a toolchain fails within seconds.
- **The automatic host weight arena no longer starves the machine.** It left an
  eighth of available memory, so a 98.6 GB model on a box with 43.97 GB
  available got a 38.47 GB arena and available memory fell to 10957 MB within a
  minute. It now leaves half of what is available. On the CPU it first prices
  the run's KV cache, the weights too small to page, an activation reserve and,
  where the fused Q4_K expert path can fill it, the repack cache
  (`kernels.cpu.repack_mb`); and a model counts as fitting memory, keeping the
  mapping, only when its weights fit beside that same run memory. The same
  V4-Flash run now takes a 21.6 GB arena; available memory stayed above 19 GB
  over a 48-token generation. `INFR_DRAM_CACHE` still names a size outright.
- **The GPU backends' automatic host tier is smaller on a machine short of
  memory.** The same half rule sizes the DRAM tier under Vulkan dense streaming
  and the paged MoE cache (`paging.dram` unset), so where little memory is
  available that tier is about half the size it was: on a 16 GB machine with 9
  GB available, about 4.5 GB instead of about 7.9 GB. Measured with those two
  budgets forced on Qwen3-30B-A3B Q4_K_M (RX 7900 XTX, `paging.cache` 2 GiB, 41
  tokens): decode 7.96 → 7.53 tokens/s, host-tier hit rate 53-55% → 37-39%.
  Where the model's expert banks fit within half of what is available (this 64
  GB box), nothing changes.
- **DeepSeek V4's tokenizer matches llama.cpp.**
  `tokenizer.ggml.pre = "joyai-llm"` had no mapping, so infr warned and split
  with the GPT-2 regex; it now uses the DeepSeek V3 regex list llama.cpp gives
  it, and twelve adversarial strings tokenize to `llama-tokenize`'s ids.

- **A prefill chunk is never taller than the session's sliding-window ring.** A
  window layer's ring holds the window plus the prefill chunk height the session
  was created with, but the prefill read the chunk height again on every call,
  from whatever placement pin was current then. A session created under a
  shorter pinned chunk and extended outside that pin prefilled in taller chunks
  than its ring holds, overwriting rows the chunk's own earlier positions still
  attend, on every model with sliding-window layers. The chunk is now capped at
  the session's own height.

- **A uniform draw of exactly 0 no longer picks an arbitrary low-id token** when
  sampling with `top_k` 0 and `top_p` 1. That support is kept in id order, so a
  zero draw (one in 2^24) took the lowest id with any probability at all — for
  example a token pushed 100 below the top, whose probability only fails to
  underflow. It now takes the most likely token, as the sorted paths already
  did.

- **Penalties apply under a forced tool call.** With `tool_choice` set to
  `"required"` or a named function, `frequency_penalty`, `presence_penalty` and
  `repeat_penalty` were silently ignored: the grammar-constrained step neither
  applied them to the logits nor recorded the tokens it emitted. It now does
  both, forced tokens included, as llama.cpp does. A penalty extreme enough to
  overflow a logit (a `repeat_penalty` near zero passes validation) now
  saturates it instead of turning it to ±inf, which made every probability NaN
  so the draw fell through to the least likely token.
- **`top_p: 1` with top-k off no longer sorts the vocabulary every token.** With
  no top-k cut (the default for Llama-3.x, Llama-4 and SmolLM3) and `top_p` of
  1, the host sampler sorted the whole vocabulary on each token to build a
  nucleus that keeps everything. It now takes the whole distribution in one
  pass, as llama.cpp does. The sampling distribution is the same up to tail
  tokens whose mass is below f32 resolution, which the sorted pass could cut and
  this one keeps; the token drawn for a given `seed` changes in this case.
- **F16 and F32 dense weights stream on Vulkan.** The dense streaming planner
  took only the native quant and bf16 formats, so an f16 or f32 checkpoint had
  no streamable weights: a capped `paging.cache` (`INFR_CACHE`) was silently
  ignored and the whole model loaded resident, and a model larger than VRAM had
  nowhere to go but resident. Their per-layer projections now stream like a
  quant model's, through the VRAM arena and the host tier, and run the resident
  float kernels at the arena slot's address, so the output is token-identical to
  the resident run (ERNIE-4.5-0.3B and LFM3-1.7B F16, synthetic f16 and f32
  llamas, on the RX 7900 XTX and the integrated GPU). Resident throughput is
  unchanged: pp512/tg128 on the RX 7900 XTX, interleaved, before 22609/449.9 and
  22278/449.7 t/s, after 22508/449.7 and 22046/450.0 for ERNIE-4.5-0.3B F16;
  before 5673/160.6 and 5697/160.5, after 5706/160.6 and 5716/160.5 for
  LFM3-1.7B F16 (host CPU 3% busy). Streamed at `paging.cache=200m`,
  ERNIE-4.5-0.3B F16 runs pp512 5751 t/s and tg128 42.7 t/s, LFM3-1.7B F16 1982
  and 9.1.
- **An f32 weight is priced at f32 in the VRAM placement.** The weight footprint
  (`weight_footprint`) counted every non-quant tensor at two bytes an element,
  but f32 tensors upload as f32, so an all-f32 model was priced at half its size
  and placed resident on a device it does not fit. The fix reaches every model
  with f32 tensors — norms, biases, f32 MoE routers, SSM tensors, gemma E2B's
  per-layer projections — so placement now sees slightly more weight bytes than
  before: a clamped default context can come out a little shorter, and a model
  on the edge of fitting can now stream where it went resident. Measured with
  the same formula over the cached files: Qwen3-1.7B Q4_K_M +0.25 MB (1.1012 →
  1.1015 GB), Qwen3-30B-A3B Q4_K_M +25.59 MB (18.5251 → 18.5507 GB, its f32
  routers), ERNIE-4.5-21B-A3B Q4_K_M +9.14 MB.
- **A qwen35 file that stores `ssm_conv1d` in f16 or bf16 is widened to f32 at
  load.** The Vulkan conv shaders read the kernel as f32 whatever the file's
  dtype, so such a file read half-precision bits as floats there. LFM3's
  `shortconv.conv` takes the same path.
- **A paged model's first forward no longer cuts every later Vulkan forward into
  16-dispatch submits.** The submit splitter, which keeps each submit under the
  driver's GPU hang timeout, judged a forward by its wall time, so the seconds a
  cold paged forward spends reading weights in (8 s over 75 dispatches for
  ERNIE-4.5-21B-A3B with `paging.cache=4g`) armed it on a discrete GPU for the
  rest of the process. It now judges the GPU time each submit actually ran,
  timed with two timestamps per command buffer (wall time only where the queue
  writes none). Paged Qwen3-30B-A3B on the RX 7900 XTX: pp512 483-485 → 482-487,
  but tg128 53.4-53.7 → 51.2-51.3, because its paged decode had been profiting
  from the accidental split (see docs/backlog.md B184).
  `INFR_SUBMIT_DISPATCHES=0` now disables the splitter for good, as documented;
  before, the first slow forward re-armed it.
- **`{% break %}` and `{% continue %}` work in chat templates** (minijinja's
  `loop_controls` feature; Hugging Face loads `jinja2.ext.loopcontrols`).
  Cohere2MoE, Cohere's command-r7b tool-use template, Kimi-K3 and Reka-Edge were
  refused for every conversation.
- **Chat templates that use Hugging Face's `{% generation %}` tag render.**
  transformers registers the tag (`AssistantTracker`) and renders its body
  unchanged, in a scope of its own; minijinja has no custom tags, so infr
  refused every such template. Each tag is now compiled as a `{% with %}` block,
  which scopes a `{% set %}` in its body the same way, with its whitespace
  control kept, and a misused one (unclosed, closing nothing, crossed with
  another block, given arguments) is refused as Jinja2 refuses it.
  IFM-K2-Horizon, LFM2.5-8B-A1B, LFM3 and poolside's Laguna S 2.1 / XS 2.1 /
  XS.2 templates now render each conversation checked as Hugging Face renders
  it.
- **`is iterable` and `is sequence` answer as Jinja2 does**: none is not
  iterable, and a string, a dict and an undefined value are sequences. Nemotron
  3 Nano and Qwen3-Coder ask `tools is iterable and tools | length > 0` and were
  refused for every conversation without tools.
- **`trim`, `title` and `capitalize` follow Python's string methods**: `trim`
  strips what `str.strip()` strips (U+001C–U+001F too), and a final `Σ` is
  lower-cased to `ς` (`'ΟΔΟΣ' | title` is `Οδος`). `is sequence` is false for
  `reverse`'s result, as for Python's iterators. `'%s' | format(a=0)` formats
  the whole mapping (`{'a': 0}`), and positional and keyword arguments together
  are refused, as Jinja2 refuses them.
- **A float in a request reaches the chat template exactly.** serde_json now
  parses with `float_roundtrip`; a replayed tool-call argument such as `1e-25`
  had been read one ulp off and printed back as `9.999999999999999e-26`.
- **`str.format` fields that look up an attribute or an index**
  (`'{a.b}'.format(a=…)`) get their argument unconverted, and a non-empty spec
  on none, a list or a dict is refused as Python refuses it. `| format` with
  more or fewer positional arguments than conversions is refused, and `%.3s`
  cuts Python's `str()` of a bool or a container.

### Security

- Update `url` 2.5.8 → 2.5.9 for RUSTSEC-2026-0592 (a stack overflow, which
  aborts the process, in `Url::origin()` on a deeply nested `blob:` URL).
  Reached through `reqwest` and `tower-http`, the HTTP stack model downloads and
  `infr serve` use.
- Drop the `chrono` dependency, flagged unmaintained by RUSTSEC-2026-0543:
  `strftime_now` in chat templates now formats through the C library (see
  Breaking).

### Known issues

- **KV over-pricing on the AMD Windows driver.** The Vulkan backend's KV
  allocation-cost probe measures each probe allocation alone, and on the RX 7900
  XTX the driver's usage rose by about 18 MiB per probe allocation where a live
  KV buffer commits a few KiB, so every KV buffer is priced far past what it
  commits and a context that fits can be refused or clamped smaller. A process
  that just dropped a backend can also catch a transient worth gigabytes in the
  probe. Related: `vram_limit_tests` fail on both GPUs under that driver
  (B-WIN-VRAM-LIMIT), not yet diagnosed.
- **Bounded GPU waits** cost about 0.4% of decode under the AMD Windows driver
  (B222); dropped work is detected on forward segments only, and the work budget
  has no estimate for some prefill GEMMs, the batched MoE expert GEMM among them
  (B226).
- **RDNA4 is largely unmeasured** (B-RDNA4-UNMEASURED, B-RDNA4-I8CM-LAYOUT), and
  an RDNA4 card on a driver too old to report `VK_EXT_shader_float8` classifies
  as RDNA3.
- **Metal:** the kernels for the new ops (`AttnTemp`, `ShortConv`, `HeadGate`,
  the router bias) have not run on Apple hardware, and Metal's RoPE still uses
  the built-in `pow`, `sin` and `cos` (B-METAL-ROPE-BUILTINS).
- **DeepSeek V4:** compressed layers run on the CPU only; V4-Flash output has
  not been checked against a reference; such a session cannot rewind; quantized
  KV for the compressed caches is unverified.
- **NVIDIA MX550:** opening a backend costs about 205 MiB of a 2 GB card
  (B-NV-BACKEND-OPEN-COST).
- **Gate tests failing under the AMD Windows driver**, not yet diagnosed:
  gemma-3's float greedy check on the integrated GPU
  (B-GEMMA3-FLOAT-GREEDY-WIN-IGPU) and the routed-expert decode switch test on
  the RX 7900 XTX (B-MOE-FLOAT-BITS-WIN-XTX).
- **Deliberate trade-offs:** Q5_0 one-row int8 activations cost some accuracy
  for decode speed (B201); llama.cpp parity at position 0 differs by design
  (B212); the prefill cost of `quant_q8.experts_hi` was measured before PR
  #111's Q4_K `mmq` staging rewrite and is owed a re-measurement.

## [0.3.0] - 2026-11-13

### Breaking

- **`infr_server::ChatOutcome` has a new field, `cached_tokens`.** An
  out-of-tree `ChatGenerator` that builds it with a struct literal must set it
  (0 when no KV prefix was reused). `UsageInfo`, `ChatCompletionChunk` and
  `ChatRequest` also gained fields (`prompt_tokens_details`, `usage`,
  `stream_options`), and `infr_llama::GenStats` gained `n_cached`, `ctx_full`
  and `natural_stop`; `GenStats` has a `Default`, the others do not.
- **`infr_chat::ToolCall` has a new field, `id`**; `infr_plat::link::link_blob`
  returns the kind of link it made; `infr_hub::Store::repo_dir` returns a
  `Result`.
- **`infr_core::fusion` loses two patterns no backend planned**:
  `RmsNormLinearCfg`, `MoeAddCfg`, `ExpertsOk`, and the `rmsnorm_linear` /
  `moe_add` fields of `FusionCfg` and `FusionPlan`.
- **`infr_vulkan::pager`: `GpuPager::touch_staged` takes the block's bytes as a
  fill closure that runs only on a miss**, and replaces `touch_staged_read`.
  `MoePagerSession::touch_role`, which nothing in the engine called, is gone;
  `stage_role` is the MoE session's entry point.
- **`infr_cpu::paged::PagedWeights::new` takes a third argument**, the
  `paging.trace` file its pools record into (`None` for no trace).
- **`infr_core::Backend` has a new method, `decode_replay_ready`, and `Graph` a
  new field, `replay_only`.** The seam runner now asks the backend, after
  compiling the position-0 decode plan, whether executing that one plan per
  token with the bound positions advanced decodes every position correctly (by a
  recorded replay, or by a static walk that takes every position from live
  state), instead of trusting its own copy of the backend's rules. It marks the
  plan `replay_only`, which a backend must refuse to run any other way. The
  method defaults to `false`: an out-of-tree backend that sets
  `Capabilities::decode_replay` must override it or its decode takes the
  per-token path, and must return an error for a `replay_only` graph it would
  run at the baked positions.
- **`infr_core::pager::trace::Call` has a new variant, `TouchGroup`, and
  `Outcome` a new variant, `Grouped`** (a pager's group touch, written `g` in a
  trace); an exhaustive match on either must handle them, and a trace reader
  built before this rejects traces that contain one.
- **`infr_vulkan::pager::MoePagerSession::register` now refuses a layer whose
  `layer_base` is not a multiple of its expert count, or whose expert count
  differs from another layer's in the same pool.** Each layer is one block group
  of its pool.

### Added

- **`paging.trace` (`INFR_PAGER_TRACE`): a pager touch trace.** Set it to a file
  path and every pager pool of the run (the VRAM expert and streaming arenas,
  the DRAM tier under them, the CPU backend's host pools) records each call it
  serves there: the entry point, the block, batch boundaries and the outcome
  (hit, or miss and the block it evicted). The format is documented in
  `infr_core::pager::trace`; a pool's trace replays to exactly the hit, miss and
  eviction counts `paging.stats` prints. Unset, it costs one test per pager
  call. For developers, `infr_core::pager::sim` replays a trace under other
  eviction policies (Belady's among them, a lower bound on traces without
  probes), `infr_core::pager::shapes` generates the access patterns real
  sessions make, and `infr-core`'s `pager_bench` test times the pager on both.
- **SmolLM3 (`smollm3`).** Hugging Face's SmolLM3-3B runs on the CPU and Vulkan
  backends: the llama block with rope skipped on every fourth layer, as
  llama.cpp hardcodes it. Its NoPE layers keep it off the Vulkan record-once
  decode replay, so decode re-records each token. The template's `/think` and
  `/no_think` modes follow `--think` / `--no-think`; its tool definitions
  (`xml_tools`) are not passed yet.
- **ERNIE 4.5 dense (`ernie4_5`).** Baidu's ERNIE-4.5-0.3B runs on the CPU and
  Vulkan backends, including the record-once decode replay: the llama block with
  heads wider than `n_embd / n_head`, its SentencePiece vocabulary and its chat
  template. Its logits match llama.cpp's on the F16 file. The MoE sibling
  `ernie4_5-moe` (21B-A3B) is not supported yet.
- **`VulkanBackend::decode_recordings` and
  `DenseVulkanSession::decode_recordings`**: how many record-once decode
  recordings the backend has made, which tells a decode replayed from one
  recording from one recorded per token.
- **`stream_options.include_usage` on `infr serve`.** A streaming request that
  sets it gets one more chunk before `[DONE]`, with an empty `choices` and the
  request's `usage`.
- **`usage.prompt_tokens_details.cached_tokens`**: the part of the prompt served
  from the KV prefix cache.
- **A GGUF's own sampling recommendation is honoured.** `infr run` and
  `infr serve` take `general.sampling.temp`, `top_k` and `top_p` from the file
  for any of those you did not set yourself, above the built-in per-family
  defaults and a `generation_config.json`, as llama.cpp does. The startup banner
  shows `+gguf` when they apply. Other `general.sampling.*` keys (`min_p`,
  repeat penalties, mirostat) are not applied, and are named in a warning at
  load. A `top_k` of `-1` in `generation_config.json` now means "keep all", as
  it does in the GGUF.
- **`seed: -1` and `max_tokens: -1` are accepted** and mean "not set", for
  clients written against llama.cpp. `max_tokens: -1` therefore takes the
  server's default budget; it does not mean "until the context is full".

### Changed

- **The pager no longer scans its whole cache to pick an eviction victim.**
  `infr_core::pager::Pager` keeps its state by slot, with recency as a linked
  list, so a miss costs the protected blocks it walks past instead of every
  resident block, and a hit costs about half what it did. Every eviction
  decision is unchanged (checked call by call against the old implementation).
  Measured on Qwen3-30B-A3B with `paging.cache=4g` and `paging.dram=12g` on an
  RX 7900 XTX: decode 75.1–76.1 → 82.5–82.7 tok/s.
- **Decoding a paged MoE model does far less pager bookkeeping for layers whose
  experts are all in VRAM.** Each such layer used to check and touch every one
  of its experts, for each of its roles, on every token; it is now one check and
  one touch per layer and role, through a new block-group mechanism in
  `infr_core::pager::Pager` (`group_by`, `group_is_resident`, `touch_group`).
  Eviction decisions are unchanged: on Qwen3-30B-A3B with `paging.cache=18g`,
  which keeps most layers wholly resident, the VRAM pools' pager calls per
  decode token fell from 16,905 to 522 with identical output and identical
  `paging.stats` counters. Decode throughput on an RX 7900 XTX did not change
  measurably.
- **Tokenization now follows llama.cpp for more models, so their prompt token
  ids change.** Llama 3 (`llama-bpe` and its aliases) and Qwen3.5 / Qwen3.6
  (`qwen35`) GGUFs were split with the GPT-2 regex; they now use their own, and
  Llama 3 also ignores merges for whole-vocabulary words. Runs of spaces
  (indented code) in a SentencePiece-style GGUF without a `tokenizer.json` now
  reach the multi-space tokens. Several more `tokenizer.ggml.pre` names are
  mapped, and an unknown one logs a warning instead of silently getting the
  GPT-2 regex. Qwen3 and Gemma 3 prompts are unchanged.
- **Llama 3.1, 3.2, 3.3 and Llama 4 output changes: their RoPE frequency factors
  are now applied.** These files carry a `rope_freqs.weight` tensor that
  llama.cpp divides each rotary angle by; infr applied it only for Gemma 4, so
  many rotary pairs turned too fast and the error grew with position. Llama 3.0
  has no such tensor and is unchanged.
- **Llama 4's context is capped at 8191 tokens, and Mistral-Large-3's at its
  temperature length.** Past those points the reference changes its attention
  (chunking, and a position-dependent temperature) in ways infr does not
  implement, so a longer context computed something else. A larger `--ctx` is
  lowered with a warning.
- **Models infr would compute wrongly are refused at load, by name**: a GGUF
  with a per-tensor `.scale` that the reference applies (NVFP4 / ModelOpt
  conversions); a DeepSeek-family file whose YaRN magnitude is not 1; a Qwen3.5
  file with a non-periodic recurrent-layer layout. A `.scale` the reference
  ignores still loads.
- **SentencePiece GGUFs without a `tokenizer.ggml.add_space_prefix` key — Llama
  2-style, Mistral v0.x, Phi-3 — now get the leading-space prefix, as in
  llama.cpp**, before the text and after every special token, and Phi-3 drops
  the whitespace that follows its special tokens. Their prompt token ids change.
  A file that set the key to `true` used to decode with every space removed; it
  now decodes correctly.
- **Generation stops on more end-of-turn tokens.** The stop set was the declared
  EOS plus three fixed names; it now follows llama.cpp's list (`<end_of_turn>`,
  `<|end|>`, `<|eom_id|>`, `<turn|>` and the rest) and the GGUF's `eot` / `eom`
  ids. A listed name counts only where the vocabulary marks it as a control or
  user-defined token, so a literal `</s>` in a Qwen reply still prints.
- **Tool-call ids on `infr serve` are nine alphanumeric characters** (they were
  `call_…`), and an id the client sends back with a tool result now reaches the
  chat template. Templates that pair calls with results by id, Mistral's among
  them, need both.
- **The model cache works on filesystems without symlinks**: a snapshot entry
  falls back to a hard link, then a copy. A copy doubles the disk space that
  model takes, and says so once.
- **`infr pull` refuses a model file it cannot verify.** If the request that
  fetches a file's sha256 keeps failing, the pull stops instead of downloading
  unchecked; a definitive answer (401, 403, 404) fails at once and says why. An
  empty `HF_TOKEN=` is treated as unset.
- **A `tokenizer.json` beside the GGUF that does not match the model's
  vocabulary now logs a warning.** It is still used.
- **A GGUF whose weight shapes disagree with its own metadata is refused at
  load**, with the tensor's name and both shapes. Such a file used to load and
  then compute garbage or read out of bounds. DeepSeek V4's tensors are covered;
  not every tensor of every architecture is yet.
- **Vulkan: a kernel whose workgroup is larger than the device allows is refused
  by name**, and the wide RMS-norm kernel is chosen only on a device that can
  run it; a smaller device uses the narrow one.
- **DiffusionGemma: even seeds no longer repeat the next odd seed.** The seeded
  RNG forced its state odd, so `--seed 2` and `--seed 3` gave the same output.
  Every even seed and seed 0 now draw a different stream — including the default
  seed, 42, so default DiffusionGemma output changes. Odd seeds are unchanged.
- **Memory headroom inside a cgroup no longer counts reclaimable file cache as
  used.** A container that had read a lot of files looked nearly full, and infr
  sized its host weight cache too small.
- **Vulkan: prefill of a streamed dense model uses the tiled GEMM on a device
  without f16 cooperative matrix** (integrated GPUs, Intel Arc). A weight
  streamed through `paging.cache` took the per-row GEMV for every prefill chunk,
  re-reading the whole weight once per prompt row; it now takes the same dp4a or
  fma GEMM the weight would take resident, and its output matches the resident
  run's. On a cooperative-matrix device with int8 dot, a streamed Q4_K weight
  now takes the dp4a GEMM wherever the resident one does — an output width that
  is a multiple of 64 but not of 128, or any width under `INFR_NO_GEMM_WARP` —
  instead of the GEMV. A weight too large for the tiled GEMM's addressing (a
  big-vocab output projection) keeps the chunked GEMV, as before.
- **The host (DRAM) weight tier evicts by last use.** A hit did not refresh a
  block's position, so eviction followed load order. Output is unchanged; MoE
  models paged from disk should re-read fewer blocks.

### Removed

- **`infr_llama::grammar::tool_constraint_for`.** `ToolConstrainer`, which
  `OaiRenderer` holds, does the same and builds the grammar tokenizer once per
  model instead of once per request.

### Fixed

- **Attention q/k/v projection biases are added on every arch that carries them,
  not only `qwen2`.** llama.cpp loads `attn_q.bias` / `attn_k.bias` /
  `attn_v.bias` as optional for the llama-shaped families (`llama`, `llama4`,
  `qwen2`, `qwen3`, `qwen3moe`, `gemma3`, `deepseek`, `smollm3`, `ernie4_5`) and
  adds whichever are present; infr read them for `qwen2` only and ran any other
  file that carried them without them. They are now added when every layer
  carries all three; a file with only some of them is refused naming the first
  missing one, and `qwen35` / `qwen35moe` refuse them. A `qwen2` file without
  biases now loads instead of failing.
- **Chat templates render their whitespace the way llama.cpp renders it.** The
  newline after a `{% %}` or `{# #}` tag and the indentation before one are now
  dropped (Jinja's `trim_blocks` and `lstrip_blocks`, which llama.cpp's template
  engine always applies). Of the templates checked, only SmolLM3's prompt
  changes: it no longer starts with a stray newline token, so SmolLM3's output
  can differ from earlier infr versions. Qwen2.5, Qwen3, Qwen3.5, Gemma 3 and
  Llama 3.2 render as before for the conversations checked. The prompt of any
  other model whose template leaves a newline after a tag, or indents a tag,
  changes too.
- **Tool definitions and replayed tool calls reach the model in llama.cpp's JSON
  layout.** A chat template's `tojson` now writes what llama.cpp's writes
  (Python's `json.dumps` with `ensure_ascii=False`): `", "` and `": "`
  separators where infr wrote compact JSON, floats as Python writes them
  (`1e-05`, `1e+16`), and the `ensure_ascii`, `separators` and positional
  arguments templates may pass, which used to be a render error. The tools
  prompt of Qwen2.5, Qwen3, Qwen3.5 and Llama 3.2 changes (for Llama 3.2, whose
  tool definitions were already indented, in a replayed tool call's arguments
  and in any float written in exponent form), so tool-calling output can differ
  from earlier infr versions; prompts without tools are unchanged.
- **DeepSeek V2/V3.2 GGUFs route and rope the way llama.cpp loads them.** A
  `deepseek2` file without `expert_gating_func` and GLM 4.7 Lite's shape (47 or
  48 layers, a 154880-token vocabulary) now routes its experts with sigmoid, as
  llama.cpp chooses, instead of softmax. `rope.scaling.yarn_beta_fast` / `_slow`
  are no longer read for `deepseek2` and `deepseek32`: llama.cpp ignores them on
  those architectures, so a file declaring other values now ropes as it does
  there. A `deepseek32` file with `expert_gating_func = 0` (no gating function)
  is refused at load instead of routing as softmax; llama.cpp aborts on it.
- **Paging an MoE model through the host RAM tier no longer reads experts the
  GPU already holds.** Every routed expert used to be looked up in the host tier
  before the GPU cache was checked, so an expert resident on the GPU but not in
  host RAM was read from disk and thrown away, possibly evicting one host RAM
  needed, and the host tier's hit and miss counts in `paging.stats` tracked GPU
  traffic rather than its own. The host tier is now asked only on a GPU cache
  miss, as it already was for dense models.
- **Streaming no longer re-decodes the whole reply for every token.** Output is
  byte-identical; the work per token no longer grows with the reply's length.
- **A tool call quoted inside a model's reasoning is no longer run as a call,
  and no longer hides the real call from the stream.**
- **`infr serve` with tools: a plain JSON answer streams as it is generated**
  (it was held until the end in case it was a tool call), text before a late
  `<think>` block is no longer dropped, and a tool call that follows such text
  now runs. A tool-call block that cannot be parsed, for instance one cut off by
  `max_tokens`, is shown as content instead of disappearing. Text and reasoning
  around a tool call arrive in the order the model wrote them, and removing a
  call no longer leaves stray blank lines or joins the paragraphs on either side
  of it.
- **Forced tool calls on SentencePiece models (Llama 2, Mistral, Phi-3, Gemma
  3): the grammar now sees spaces.** It saw the `▁` marker instead, so it could
  not accept a space before or inside the JSON.
- **`infr serve --parallel`: a panic while seeding a slot from another no longer
  leaves both slots busy forever.**
- **Qwen3.5 / Qwen3.6 on Vulkan: a multi-turn chat no longer continues from
  recurrent state that ran ahead of the conversation.** Chained decode feeds
  several tokens per submit, so a reply that ended part-way through a chain left
  the state past the stop; the next turn reused it. The engine now tracks how
  far the state was written and, when it is ahead, restores a snapshot taken at
  the previous turn's prompt and prefills from there. The snapshot is one more
  copy of the recurrent state per slot (about 19 MiB for Qwen3.5-0.8B).
- **Sliding-window models (Gemma 3 / 4): a turn that rewinds after a longer
  earlier one no longer reads window rows that have been recycled.**
- **A NaN logit or router score no longer panics the sampler or the CPU MoE
  routing.** The output is still NaN.
- **Qwen3.5 / Qwen3.6: a snapshot restore that fails part-way can no longer be
  followed by a turn that reuses the half-restored state.**
- **DeepSeek on the CPU with paged weights, and on multi-GPU: the MoE router
  bias is now pinned and bound like the other weights.** It was missing from the
  list of tensors an MoE layer reads.
- **The pipeline-cache crash tripwire no longer trusts a process id alone.** In
  a container every run can be pid 1, so a crashed run looked alive and its
  poisoned cache was kept. Each run now holds a file lock on its marker.
- **Metal: temperature sampling on llama-family models was close to greedy.**
  The sampler read a random draw that was refreshed only once every 64 tokens
  and started at zero.
- **Metal: memory no longer grows with the square of the reply length** for
  quantised KV formats. A scratch pool kept one buffer per size requested, and
  the size grew every token.
- **Metal: a failed buffer allocation is an error naming the size** instead of a
  crash, and a large `max_tokens` on a small context truncates the reply (and
  reports `finish_reason: "length"`) instead of failing the request.
- **Metal: a DeltaNet key-head width other than 32, 64, 128 or 256 no longer
  reads into the neighbouring head's state.**
- **Vulkan: compute grids no longer exceed the device's workgroup limit on wide
  layers.** At the default 1024-row prefill chunk, an elementwise kernel over a
  4096-wide layer needed one workgroup more than the 65,535 the spec guarantees,
  which RADV tolerated and other drivers need not. The elementwise, KV-store,
  rope and attention kernels now split such a grid in two dimensions.
- **Vulkan: three crashes behind configuration.** An F16-weight model on a GPU
  without `shaderFloat16` (or with `INFR_NO_F16`) ran a float16 shader for its
  fused residual add; `INFR_MMV_FUSE_QUANT=1` panicked on any quant but Q4_K and
  Q6_K; `INFR_NO_MMV_M4` panicked on decode. Each now takes a kernel that
  exists.
- **Vulkan: shapes a kernel cannot hold are refused by name** in release builds
  too (DeltaNet head width, QK-norm head size, sampler top-k range, a Q8 KV row
  that is not a whole number of blocks). They were debug-only assertions.
- **`INFR_DELTA_STRIDED=1` computed garbage** on Vulkan (the kernel wrote its
  output at the wrong offset) and on the CPU (which does not implement the mode
  and was handed its input layout anyway).
- **Sliding-window models under `serve --parallel`: a slot forked or seeded from
  another could size its KV ring from the wrong prefill chunk**, losing the
  extra slot or seeding stale rows.
- **Vulkan sampling: an exact tie at the top-k boundary could drop a token that
  belonged in the top-k**, and which tied tokens survived depended on thread
  scheduling. The strictly greater values are taken first now and ties go to the
  lowest token id. Output with no exact ties is unchanged.
- **Vulkan: attention over a very long span no longer overruns a kernel's shared
  memory** (a DiffusionGemma canvas past a few thousand keys; batched attention
  past 262,144 keys).
- **Multi-GPU: `INFR_EXPERT_PARALLEL` refuses gemma-4-26B-A4B**, which it
  computed wrongly (the dense FFN branch was dropped at each cut). A mixed
  integrated + discrete world now sizes prefill for the integrated GPU, and any
  graph that would read a scratch tensor across a device cut is refused by name.
- **A chat template inside a GGUF can no longer crash infr** through
  `strftime_now` with a bad format, or ask for a multi-gigabyte pad through a
  helper's width argument; both are template errors. (String repetition inside a
  template is still unbounded.)
- **`infr pull`: a moved or renamed repo is still verified**, a download is
  flushed to disk before it is renamed into the cache, a cached file whose size
  disagrees with the hub is fetched again, and two pulls of the same model at
  once both succeed.
- **`infr pull` on Windows no longer stalls when a late part of a large file
  arrives first.** NTFS filled everything below such a write with zeros before
  it returned, which for the last chunk of a model meant writing the whole file
  once just to place it. The partial download is now a sparse file.
- **A repo id with a backslash, `..` or a drive prefix is refused**; on Windows
  it could write outside the cache.
- **`generation_config.json` is found for a GGUF in a subdirectory** of its
  repo, so those models get their recommended sampling again.
- **`infr compare` passes `--config` and `--set` to the runs it starts**, and a
  failing run reports its error; `infr multi` honours `INFR_CTX` and
  `[device] ctx`.
- **Metal: out-of-bounds reads.** The flash attention kernels read whole blocks
  of keys past the newest one with nothing guaranteeing those rows existed; the
  two-row Q4_K / Q6_K kernels read a weight row past the end for an odd output
  width; and the MoE router used an invalid expert index when no router logit
  was finite. KV caches on Metal are now padded to the attention block, and a
  kernel is chosen only when the rows it reads exist.
- **Metal: ties.** `argmax` returns the lowest tied token id, and the Q4_0 /
  Q5_0 KV cache picks its block scale the way the CPU does when two values tie
  for largest.
- **`infr serve`: `usage.prompt_tokens` counts the whole prompt.** It reported
  only the tokens prefilled for this request, so a KV prefix cache hit made a
  long prompt look short. `/metrics` still counts prefilled tokens only.
- **`infr serve`: a reply cut off because the context window filled finishes
  with `finish_reason: "length"`**, not `"stop"`; and a reply whose end token
  lands exactly on the `max_tokens` limit now says `"stop"`, not `"length"`.
- **`infr serve`: an over-long prompt is `400 context_length_exceeded`**, with
  `type: "invalid_request_error"`, instead of a 500. On a streaming request the
  same error arrives as a typed error frame. An oversized body is a 413 and a
  missing JSON content type a 415; both were 400.
- **`infr serve`: a client that disconnects stops its generation**, during
  prefill too, and frees its `--parallel` slot. It used to run to completion.
- **`infr serve` on CPU, Metal or DiffusionGemma: one panicking generation no
  longer makes every later request fail.** The model lock stayed poisoned.
- **`infr serve`: the API key is checked before the request body is read**, and
  a 401 body now has `type: "invalid_request_error"` and
  `code: "invalid_api_key"` (it said `server_error`).

- **Qwen3.5 / Qwen3.6: the first prompt after a reset no longer inherits the
  previous generation's state.** The gated-DeltaNet recurrent state was only
  zeroed when the slot's token list was non-empty, so the prompt after a KV
  reset, or after the GPU warmup generation, ran on top of stale state. A
  prefill that fails or is cancelled part-way now also forces the state to be
  rebuilt on the next request.
- **Vulkan with a Q8_0 KV cache: a conversation seeded from another slot's
  shared prefix decoded that prefix wrongly.** The seed copied the int8 codes
  but not their scales, which Vulkan stores separately. This is the shared
  system prompt case under `infr serve --parallel` with `Q8_0` KV. The backend
  trait gains `Backend::copy_kv_prefix`, with a default that out-of-tree
  backends inherit.
- **Malformed GGUF files now fail with an error instead of a panic**: a tensor
  offset that is not a multiple of `general.alignment`, an F32 tensor that is
  not 4-byte aligned (legal with an alignment of 1 or 2, and now read
  correctly), an i2_s tensor with a partial code group, a zero
  `qwen35.ssm.conv_kernel`, and a Gemma 4 `shared_kv_layers` that leaves fewer
  than two layers with their own KV.
- **DeepSeek and Llama 4 files with `expert_weights_scale` absent or 0 no longer
  lose their routed experts.** infr multiplied by the raw value; llama.cpp
  treats 0 as "unscaled", and infr now does the same.
- **A panic while reading a paged weight block no longer hangs later requests
  for that block.** The block was left marked as loading for good; it is now
  released, and only the request that hit the panic fails.
- **Vulkan with a quantised KV cache: prefill attention read past its scratch
  buffer** when the context length was not a multiple of the kernel's tile. The
  scratch now covers the rows the selected kernel reads.
- **Vulkan MoE models without an expert bias no longer grow the weight arena on
  every graph lowering**, and no longer bind a buffer that is destroyed before
  the command buffer runs.
- **Vulkan weight paging: a request that fails part-way no longer leaves the
  pager believing weights were uploaded.** The next request used whatever the
  slot held before; it now re-uploads them.
- **Vulkan: models with a very large vocabulary and a narrow embedding (the
  small Gemma 3 files) no longer read past the output weight on every decoded
  token**, which also roughly doubled the work of the final projection.
- **Vulkan: a weight whose input width is an odd multiple of 32 gave wrong
  prefill results** on GPUs with the f16 cooperative-matrix tier, for the
  32-element-block quants (Q4_0, Q5_0, Q5_1, Q8_0, IQ4_NL) and BF16 / F16. Those
  shapes now use a kernel that handles the width.
- **Vulkan: a GPU missing `shaderInt8` or `computeFullSubgroups` is refused at
  startup with the feature named**, instead of an unnamed device-creation error.
- **`kernels.vulkan.pv_splits = 0` or `kernels.vulkan.flash_splits = 0` no
  longer panics with a division by zero**; zero now means the adaptive default.

## [0.2.0] - 2026-10-29

### Breaking

- **`infr_server::ChatGenerator` has a new required method, `status()`**,
  returning a `GeneratorStatus` (backend, device, context per slot, device
  memory) for `/status` and `/metrics`. An out-of-tree generator must implement
  it; it must not wait on a running generation.

### Added

- **`GET /metrics` on `infr serve`**, in the Prometheus text format: request
  counts by result, prompt tokens prefilled and tokens generated, time spent in
  prefill and decode, running and queued requests, and slots per model (total
  and busy). Counters only grow, so `rate()` gives throughput over any window.
  Like `/v1/models`, it needs the bearer token when `serve.api_key` is set.

- **`GET /status` on `infr serve`**: one JSON snapshot with the version, uptime,
  running and queued requests, and for each hosted model its backend, device,
  context per slot, slots (total and busy) and device memory (total and still
  allocatable, from the driver's live budget). `/metrics` carries the same
  context and memory figures as gauges. Only the Vulkan multi-slot engine (the
  default `infr serve` path) reports a device, context and memory; the CPU,
  Metal and diffusion paths report their backend and `null` for the rest. Gated
  by the API key like `/metrics`.

- **Releases now publish to crates.io, Homebrew, the AUR and Scoop.** A `v*` tag
  publishes every workspace crate except `infr-testkit` to crates.io, in
  dependency order; install the binary with `cargo install infr-cli` (the `infr`
  name there belongs to another project). It also pushes the `infr` formula to
  `kryptic-sh/homebrew-tap`, `infr-bin` to the AUR and the `infr` manifest to
  `kryptic-sh/scoop-bucket`, all from the release's own archives and checksums.
  Templates live in `pkg/`.

### Changed

- **`infr pull` retries a failed chunk of a ranged download** instead of failing
  the whole file. A dropped connection, a short body, or an HTTP `5xx` or `429`
  for one range is retried in place with a short backoff, a few times, before
  the file fails as before (keeping its partial for the next run). A re-uploaded
  object, a server that stopped serving ranges and local disk errors still fail
  at once.

- **An explicit `--ctx` / `INFR_CTX` whose KV cache cannot fit on the Vulkan
  device is refused before the weights load**, with the cache size, the room the
  device has and a window that would fit. It used to fail during placement with
  "dense weights exceed VRAM … streaming floor", which blamed the weights, or
  after the weights had loaded with the allocation guard's generic message. The
  check counts only the KV buffers the VRAM guard checks, at the cheapest format
  the cache could still use, so it never refuses a window that would have run.
  `INFR_KV_OVERFLOW=1` and `INFR_NO_VRAM_GUARD=1` skip it. A window whose cache
  fits on its own but not beside the weights still stops at placement, and that
  message now names the context and the KV cache size too.

## [0.1.0] - 2026-10-28

### Added

- **Prebuilt release binaries.** A `v*` tag now builds `infr` for
  `x86_64`/`aarch64-unknown-linux-gnu` (glibc 2.28 and up),
  `x86_64-pc-windows-msvc`, and `aarch64`/`x86_64-apple-darwin`. It attaches
  each one to a GitHub Release as a `.tar.gz` or `.zip` with a `.sha256`
  sidecar, together with a `SHA256SUMS` file and a shell-completions plus man
  page tarball. Installing no longer means building from source with `glslc`.

- **`infr-plat`, the platform seam.** Every direct use of an operating system —
  file locks, positioned reads and writes, the content-addressed store's link
  step, the host-memory probe, process liveness, signal handlers, config/cache
  directory resolution, an interruptible stdin read — now lives in one leaf
  crate with an arm per platform, and a test forbids any other crate from
  depending on `libc` or the `windows` crate (`infr-vulkan` is allow-listed with
  its reason). `infr-core`, `infr-hub` and `infr-cli` no longer name an OS
  library at all, and `infr-hub`'s hand-written `LockFileEx` bindings and
  `#[repr(C)] OVERLAPPED` are replaced by the `windows` crate's generated ones.
  `infr_plat::mem::available` reports where its figure came from, so the Linux
  cgroup clamp, the unclamped Windows figure, and macOS having no probe at all
  are distinguishable instead of hidden behind one `Option<u64>`.
- **CI runs clippy and the test suite on Linux, macOS and Windows.** Previously
  one platform wide, and every platform arm had something sitting in it.
  Bringing the matrix up found, in order: a constant that is dead on aarch64,
  two Windows-only lint failures, a profiler test asserting a wall-clock ceiling
  that a loaded runner blows past, the `link_blob` symlink bug above, a download
  test whose hub over-counted bodies in flight and could fail on two cores, and
  two tests that hard-coded a POSIX path separator or `$HOME` and so asserted
  the behaviour Windows never had. Only the symlink bug affected shipped code;
  the rest were checks that could not have run, or could not have passed, where
  nothing was running them.

- **`infr` builds and runs natively on Windows** (thanks to
  [@Headmaster218](https://github.com/Headmaster218), PR #91). `infr-hub` and
  `infr-core` previously called `libc::flock`,
  `std::os::unix::fs::FileExt::write_all_at` and `/proc/meminfo`
  unconditionally, so the crates did not compile for a Windows target at all.
  Each is now a `cfg(unix)` arm paired with a Windows one:
  `LockFileEx`/`UnlockFileEx` for the blob-store lock, a `seek_write` retry loop
  for ranged downloads (Windows' positional write can return short where
  `write_all_at` cannot), a hard-link fallback in `link_blob`, and
  `GlobalMemoryStatusEx` for available memory. Unix and macOS behaviour is
  unchanged. CI now builds, lints and runs the workspace suite on a Windows
  runner, and the file lock has a test that runs on every platform; what is
  still unexercised there is anything above unit-test level — no job downloads a
  model or runs a generation on Windows. See `docs/backlog.md` § B66.
- **`Op::CompressPool` — DeepSeek V4's compressor pooling — on CPU, Vulkan and
  Metal.** One op for the four ggml nodes both V4 compressor variants share
  (`build_hca_compressed_kv_from_state` and
  `build_overlap_compressed_kv_from_state` differ only in their gathers): a
  softmax-weighted average that collapses a `window` of cached KV rows into one
  compressed row. The softmax runs **per channel over the window axis**, which
  the reference buys with a pair of `ggml_permute` + `ggml_cont` around its
  `ggml_soft_max`; here both permutes are folded into the op's indexing, so
  nothing is materialised. The max-subtract form is required, not an
  optimisation: the overlapping compressor pads short windows with an
  `-INFINITY` sentinel row, and those lanes must weigh exactly zero. A window
  that is entirely `-inf` is `0/0` and every backend writes `0.0` — a deliberate
  deviation from ggml, which propagates `NaN` there (see `Op::CompressPool`'s
  doc for why). Nothing emits this op yet; it is the third V4 op-level slice,
  like the two before it. Its Vulkan dispatch splits a wide grid
  (`Recorder::dispatch_wide`), because one thread per output element puts
  `blocks * n_embd` past the guaranteed `maxComputeWorkGroupCount[0]` at a real
  V4 context length. Metal is parity-tested too: its kernel is `#[ignore]`d
  locally for want of Apple hardware, but the macOS CI job runs the ignored
  tests, so `compress_pool_f32` compiled and matched CPU on a real device.
- **`Op::Attention` gained an optional `key_bias` — an additive per-(query row,
  key) score mask, on CPU, Vulkan and Metal.** Ordinary attention could not
  previously carry the top-k mask `Op::TopkMask` produces; only `Op::Mla` had a
  `key_bias` field, and DeepSeek V4's CSA (compressed/selective attention)
  layers need the same mask on plain attention instead. The new field is the
  identical contract MLA's `key_bias` already has — added to the scaled score
  `q·K[j]*scale` BEFORE the softmax max, indexed by key POSITION (never the
  ring-cache row), `-inf` at unselected keys — and combines independently with
  `sinks` on the same op, since a V4 CSA layer carries both at once. Landed in
  the SAME kernel family sinks already uses on every backend (Vulkan's
  `attention_kv.comp` `-DBIAS`/`-DSINKS -DBIAS` builds, Metal's
  `ATTN_BIAS_KERNEL`/`ATTN_SINKS_BIAS_KERNEL` macros, one CPU interpreter arm)
  rather than a second kernel, so a layer using both never has one field
  silently dropped by whichever kernel happens to run. `key_bias: None` is
  byte-identical to before this field existed on every model in the tree. Note
  for anyone porting the op to a fourth backend: a `-inf` on the FIRST key of a
  row is the case that separates the three softmax formulations — a running max
  seeded at `-inf` evaluates `exp(-inf - -inf)` and NaNs the whole row, which
  the Metal kernels guard explicitly and the CPU (separate max pass) and Vulkan
  (finite tile-max seed) arms cannot reach. Not yet wired into the DeepSeek V4
  model builder — see `docs/backlog.md`.
- **DeepSeek V4's hash-routed MoE layers run, on CPU and Vulkan.** Such a layer
  takes its experts from an i32 `blk.N.ffn_gate_tid2eid`
  `[n_expert_used, n_vocab]` table indexed by TOKEN ID rather than from the
  router's top-k, and nothing in the tree could gather that selection, so `infr`
  refused the layer by name rather than silently running a different set of
  experts. A new `Op::GatherI32` (`ggml_get_rows` on an integer table — CPU
  interpreter arm and the `gather_i32.comp` Vulkan kernel) produces the
  `[batch, n_expert_used]` selection that `Op::MoeFfn::expert_ids` already
  consumed, and the seam emits it per hash-routed layer. `Op::EmbedGather` could
  not serve this: its kernel walks the table in whole 32-element sub-blocks, so
  a 6- or 8-wide row gathers nothing. The graph's token-id Input is now declared
  whenever a hash-routed layer needs it, not only when the token EMBEDDING is
  gathered on-device — a model whose `token_embd` dtype has no gather kernel is
  still hash-routed. A `ffn_gate_tid2eid` that is not
  `expert_used_count * vocab` entries is refused, because the gather indexes it
  by token id with no clamp. Metal refuses `Op::GatherI32` by name (its device
  MoE path already refuses V4's mandatory sqrt-softplus gating). This does NOT
  make the shipped `DeepSeek-V4-Flash-0731-GGUF` generate: every layer of that
  file past 1 is compressed (ratio 4/128), which is still unimplemented, and it
  refuses there.

- **GGUFs carrying `GGML_TYPE_I32` tensors open.** Integer tensors are lookup
  tables a kernel indexes with rather than weights, and `Gguf::open` refused
  them outright (`unsupported: ggml type 26`). The first shipped model to need
  one is DeepSeek-V4, whose hash-routed layers each carry an i32
  `blk.N.ffn_gate_tid2eid.weight` token-id → expert-id table: the reference
  conversion `ggml-org/DeepSeek-V4-Flash-0731-GGUF` would not open at all,
  failing before a single tensor shape was read. It now loads end to end — the
  config parses, every one of its 1328 tensors resolves, and the model reaches
  the existing designed refusal naming its compressed (ratio 4/128) layers,
  which are still unimplemented.

- **`infr pull` splits ONE file across connections too.** Shard-level
  concurrency did nothing for a model that ships as a single file, which most
  do: `unsloth/DeepSeek-V3.2-GGUF`'s `UD-TQ1_0` is one 161 GB GGUF and still
  went over one connection. It is now fetched as a grid of 64 MiB byte ranges,
  several at a time, and reassembled — measured on that object, in the same
  60-second window: 11.4 MB/s before, 80.5 MB/s after, and the whole 161 GB pull
  ran at 80.0 MB/s end to end (33.6 minutes against a projected 3.9 hours).
  `hub.pull_jobs` (default `8`) is now the TOTAL connection bound rather than a
  file count, so shards and ranges share one allowance and a 236-shard repo
  cannot turn into 64 sockets; `0` and `1` still mean strictly one connection,
  never split. An interrupted ranged download resumes from a per-range sidecar
  next to the partial, and a partial whose object was re-published upstream is
  discarded rather than continued — a resumed splice of two uploads is a
  plausible-sized corrupt file, and it is bound to HF's LFS sha256 rather than
  to an `ETag` so a different CDN edge cannot look like a different file.
  Servers that do not serve ranges (no `Accept-Ranges`, or a `200` where a `206`
  was asked for) fall back to the single stream, files of 64 MiB or less are
  never split, and the end-of-download sha256 gate is unchanged: one bar per
  file, one digest, one decision.

- **`infr pull` fetches a split model's shards concurrently.** A single
  connection to the HF CDN is what caps a download, not the link — measured
  against the same objects, one connection sustained 8.8 MB/s and five sustained
  78.7 MB/s — so the shards of a `-NNNNN-of-MMMMM` set are now fetched several
  at a time. A 245 GB five-shard `unsloth/DeepSeek-V3.2-GGUF:Q2_K` pull ran at
  80 MB/s end to end. Bounded by the new `hub.pull_jobs` (`INFR_PULL_JOBS`,
  `--set hub.pull_jobs=N`, default `8`), because shard counts come from the repo
  rather than from the user (`DeepSeek-V3.2-REAP` ships 236); `0` and `1` both
  keep the old strictly sequential behaviour. Resume, the LFS-sha256 gate and
  the refusal to link a mismatched blob are unchanged and per-file. Concurrent
  downloads each get their own progress line (`infr_core::progress::group`)
  instead of overwriting one another, and a failed file stops the others from
  claiming more work instead of pulling the rest of a model that cannot load.

- **Multi-shard (`gguf-split`) models load.** `Gguf::open` on any member of a
  `-NNNNN-of-MMMMM.gguf` set follows `split.count` to the whole set, maps every
  shard separately (each keeping the shared file mapping that makes a
  larger-than-RAM model runnable), takes the metadata from shard 1 and unions
  the tensor index across all of them — so a tensor resolves against the file
  that actually holds it instead of failing with `tensor not found`. Opening a
  LATER shard works too: it carries no model metadata, so the set is re-rooted
  at shard 1. The set is validated rather than trusted — the filename's
  `-of-MMMMM` must equal `split.count`, every shard's `split.no` must match the
  position its filename claims, all shards must agree on `split.count`, the
  assembled index must be exactly `split.tensors.count` entries with no repeated
  name, and a missing shard fails naming the file. Tested against a 5-shard 229
  GB DeepSeek-V3.2-Q2_K.
- `infr_core::gguf_split` — the `-NNNNN-of-MMMMM.gguf` naming convention, parsed
  in one place instead of two. `infr-hub` (is the cached set complete?) and
  `infr-gguf` (which files is this model?) now share it.
- `infr_core::blockio::FileBlockIo::open_shards` — the weight pager's disk tier
  reads a shard set as one address space, refusing at open any shard whose
  length is no longer the one the weights were loaded against (which would shift
  every offset in every later shard).

- **A DeepSeek V4 model whose `compress_ratios` are all zero now GENERATES**
  (stage 4, slice A). The `ratio == 0` tier — hyper-connections wrapping both
  sublayers, single-head MQA attention with a weightless per-head Q norm, a
  `[nope | rope]` tail rope, attention sinks, a de-roped grouped low-rank output
  projection, and sqrt-softplus MoE with the per-layer SwiGLU clamps — is
  emitted end to end and runs on CPU and Vulkan. Compressed layers (ratio 4
  or 128) are refused by name, the message saying which layer and what is
  missing, rather than approximated by the ratio-0 graph. Two supporting changes
  ship with it: Vulkan's `Op::Linear` now accepts `w_off` on an **F32** weight
  (by shifting the weight's `bufferDeviceAddress` base — the float GEMVs already
  address their weight by pointer, and `w_off` is row-aligned), which is what
  lets the grouped output projection run there at all; and V4 is excluded from
  the record-once decode replay tape, like `deepseek2`, because its ops have no
  dynamic twins. See `docs/deepseek.md` § Stage 4.
- **DeepSeek V4 hash-routed MoE and per-layer SwiGLU clamping** (stage 4, op
  level). `Op::MoeFfn` gains `expert_ids`: an optional pre-gathered
  `[rows, n_expert_used]` I32 handle (llama.cpp's `selected_experts_in`,
  gathered from `ffn_gate_tid2eid` by token id) that replaces the top-k
  selection on V4's first `hash_layer_count` layers. The router matmul and
  gating still run — the routing WEIGHTS remain the router's own probabilities
  at the hash-chosen experts, renormalised and scaled — while `argsort_top_k`,
  `exp_probs_b` and group-limited routing are skipped; the last two are refused
  alongside `expert_ids` rather than silently ignored. `Op::GatedAct`,
  `Op::GatedActFused` and `Op::MoeFfn` also gain `swiglu_clamp: Option<f32>`,
  built through the new `infr_core::graph::swiglu_clamp(limit)` which carries
  llama.cpp's `limit > 1e-6` disabled gate so no caller can pass a layer's `0.0`
  through as a real clamp. V4 clamps `up` symmetrically and the gate one-sided
  and **pre**-activation, where every other arch clamps post-SiLU. All of it
  runs on CPU, Vulkan and Metal; `None` leaves every existing model's numerics
  bit-identical. See `docs/deepseek.md` § Stage 4.
- **DeepSeek V4 Sinkhorn hyper-connections** (stage 4, op level): three new ops
  that replace `x = x + f(x)` with `hc_mult` parallel residual streams.
  `Op::HyperConnectMix` turns the mixing matmul's output into the `pre` collapse
  weights, the `post` output gates and the `comb` mixing matrix
  (Sinkhorn-normalised to approximately doubly stochastic);
  `Op::HyperConnectPre` collapses the streams to one vector for a sublayer; and
  `Op::HyperConnectPost` re-expands that sublayer's output back across the
  streams. `Op::HyperConnectMix`'s `gates` is `None` for the model head
  (llama.cpp's `build_hc_head`), which is the same arithmetic over a narrower
  `mixes`. All three run on CPU, Vulkan and Metal; `hc_mult` is accepted in
  `1..=infr_core::graph::HYPER_CONNECT_MAX_MULT` (8) and refused loudly on the
  host beyond that. See `docs/deepseek.md` § "Sinkhorn hyper-connections".
- **DeepSeek V4 attention primitives** (stage 4, op level): `Op::QkNorm`'s
  `weight` became optional, so a weightless per-head RMSNorm is expressible
  without a fake ones-vector operand; `Op::Attention` gained an optional
  per-head `sinks` input (one extra logit per head joining the softmax max and
  denominator, contributing no value); and `Op::Rope` gained a `backward` flag
  for de-roping (llama.cpp's `ggml_rope_ext_back` — the forward rotation with
  `sin` negated). All three run on CPU, Vulkan and Metal; `sinks: None` /
  `backward: false` / `weight: Some(..)` reproduce the previous code path
  exactly, so no existing model's numerics move. V4's grouped low-rank output
  projection needs no new op — it composes from `Op::CopyStrided` and
  `Op::Linear`'s existing `w_off`.
- **DeepSeek V2 architecture support** (stage 2): registered `deepseek2` arch
  string, parsed MLA hyperparameters (`q_lora_rank`, `kv_lora_rank`,
  `qk_rope_dim`, `head_k_mla`, `v_head_dim`, lite detection via tensor
  presence), configurable MoE gating (`expert_gating_func` → softmax / sigmoid /
  sqrt-softplus), `expert_weights_norm`, group-limited routing fields, and
  `rope_yarn_log_mul` (with the convert-script ÷0.1 fix). Added
  `MoeGating::SqrtSoftplus` variant and wired it in CPU + Vulkan backends. See
  `docs/deepseek.md` § Stage 2.

- **MLA attention kernels** (DeepSeek V2/V3 absorbed form, `Op::Mla`): Vulkan
  `mla.comp` and Metal `mla_f16kv` compute kernels implement the full per-head
  pipeline — `wk_b` absorption of q_nope, internal q_pe RoPE (NORM interleaved),
  two-pass SDPA over the unified f16 KV cache (one row per token, V aliased from
  the first `kv_lora_rank` columns of K), and the `wv_b` output projection.
  Ring-buffer, causal / sliding-window / canvas masks supported. CPU math
  covered by `mla_parity` in `seam_op_parity.rs`; Metal dispatch covered by
  `mla_parity`/`mla_ff_parity` in the Metal parity suite, executed on the macOS
  CI job (a real Metal device).

- **DeepSeek V3 MoE routing** (Vulkan): `moe_topk` now selects on
  `probs + exp_probs_b` while weighting from the unbiased probs (the noaux_tc
  router bias), supports sqrt-softplus gating (`gating=2`), and enforces
  group-limited routing (per-group top-2, top `n_expert_groups_used` groups,
  mask the rest). The `blk.%d.exp_probs_b.bias` tensor loads from V3 GGUFs and
  threads into `Op::MoeFfn`.

- **DeepSeek V2-Lite tests**: `cpu_deepseek2_config`,
  `cpu_deepseek2_prefill_finite`, `cpu_deepseek2_prefill_paris` (CPU oracle +
  finiteness over the vocab) and `gpu_seam_matches_cpu_deepseek2` (Vulkan vs
  CPU, `#[ignore]`d behind a GPU) — gated behind a V2-Lite GGUF in the HF cache.

- **DeepSeek V1 support** (`deepseek` architecture): plain MHA attention +
  softmax-gated MoE with ungated shared expert, following llama.cpp's
  `src/models/deepseek.cpp`. First `n_layer_dense_lead` layers are dense FFN,
  the rest are MoE. Tokenizer pre-processing added for `deepseek-llm`,
  `deepseek-coder`, and `deepseek-v3` pre-types (see `docs/deepseek.md` § Stage
  1). Works on CPU + Vulkan backend via the existing `FfnW::Moe` with `shexp`
  path (same as llama4's plain-summed shared expert).

- `infr run`, `infr bench` and `infr serve` now notice the model file being
  overwritten underneath the live weight mapping and fail with a named error
  instead of serving output from weights that no longer match the file. `run`
  checks at both ends of every turn, `bench` before reporting any numbers, and
  `serve` at the start of each request. New `infr_gguf::watch::WeightWatch`,
  re-exported as `infr_llama::WeightWatch`.

- **A model that does not fit now streams from disk on its own.** Weights that
  fit stay exactly as they were — resident on the GPU, or zero-copy mmap on the
  CPU backend, with no arena and no copies. Only when they do not fit does the
  engine page them `DISK → DRAM → VRAM` (`DISK → DRAM` on the CPU backend),
  sizing the DRAM arena from the host memory actually available rather than
  requiring a budget nobody could guess. Measured on Qwen3-14B Q8_0 under an 8
  GB cap, the automatic budget lands on the same 7.4 GB that measured **2.17x
  faster decode than the mmap path** it replaces.
  - The probe honours **cgroup memory limits** (v2 and v1, tightest ancestor),
    not just `/proc/meminfo` — inside an 8 GiB container the host file still
    reports the whole machine, and sizing an anonymous arena from that is an OOM
    kill. Linux only; other platforms report "unknown" and keep the mmap path
    unless a budget is set by hand.
  - **Unified-memory devices (iGPU, APU) stream `DISK → GPU-accessible RAM` with
    no host cache between.** Their streaming arena is already host RAM, so a
    cache beneath it would hold a second copy the GPU cannot read in place;
    instead its misses are served by block-granular positioned reads rather than
    through the GGUF mapping, whose page cache thrashes on a forward pass's
    cyclic sweep. That is what lets a model far larger than the machine run on
    those parts at all. **Untested on unified hardware** — none was available —
    but the mechanism is covered on a discrete GPU by `INFR_DRAM_BYPASS`
    (below). Metal has no pager at all yet and is unaffected.
- `INFR_DRAM_CACHE` / `paging.dram`: the host weight cache's budget. **Unset now
  means "size it automatically"**; a value pins the arena and wins over every
  automatic decision (including on a machine where the model would have fit,
  which is how the streaming path gets exercised at all); and **`0` turns it off
  entirely**, which is what an A/B against the mmap path needs. A budget too
  small to seat a weight class leaves that class mapped and says so.
  - **CPU backend**: every weight above 1 MiB. Measured on a memory-capped
    Llama-3.2-1B F16: decode 2.06x faster at a 1.5 GB cap with 210x fewer major
    faults, prefill 3-7.5% slower (`docs/perf/results.md`).
  - **Vulkan backend**: a third tier under both dense weight streaming and the
    paged MoE expert cache, so a VRAM miss resolves against the arena and
    reaches the file only when that misses too. MoE pages ONE EXPERT at a time
    rather than a whole bank. A block the arena has no room for is read straight
    into the staging ring instead of evicting one, so the streaming majority
    costs one copy rather than two. Measured on a memory-capped Qwen3-14B Q8_0
    under a forced 2 GB VRAM budget: **decode 2.17x faster than the mmap path it
    replaces** at an 8 GB cap with a 7 GB arena (1.41x with a 3 GB one), 38x
    fewer major faults, 232 → 110 GB read, and parity when memory is plentiful
    (`docs/perf/results.md`). The arena budget is the dominant factor — 3 GB → 7
    GB is worth 1.6x on its own — which is why it is now sized automatically
    rather than left to a guess. The measurement covers one GPU, one drive and
    Linux only.
  - `INFR_PAGER_STATS=1` reports hit rate, reads and bytes for each tier.
  - The host arena admits a block on its SECOND miss, not its first. A tier
    above only calls down on its own misses, so first-miss admission filled the
    arena with the prefix the VRAM pager was about to keep resident forever —
    blocks that then never call down again. Measured on Qwen3-14B: 4 of 9 slots
    per pool were dead, and the rule turns useful hits per pass from 5 into 9
    while cutting bytes read ~9% at the same budget.
  - One paged block is read with several concurrent positioned reads rather than
    one, which is what puts the tier ahead of the mapping it replaces: a drive
    delivers its bandwidth on queue depth (measured 1.2-1.5 GB/s for a single
    read against a 2.2 GB/s device ceiling), while the page cache gets its
    readahead issued in parallel by the kernel for free. Reads stay correct on
    every platform, but the speedup is measured on Linux/NVMe only — a Windows
    handle not opened for overlapped I/O serializes them.
- `INFR_DRAM_BYPASS` / `paging.dram_bypass`: read paged blocks straight from
  disk into GPU memory with no host cache — the shape a unified-memory device
  takes automatically. It exists as a flag so that behaviour can be exercised on
  a discrete GPU, which is the only hardware it can be tested on here, and is
  also the honest choice on a machine whose RAM is better spent elsewhere. No
  effect on the CPU backend, where that arena is the only tier there is.
- `INFR_LAYER_MAJOR` / `paging.layer_major`: force the prefill loop order. `1` =
  layer-major, `0` = chunk-major, unset = layer-major exactly when the weights
  stream (see the Changed entry below). Both overrides are for A/B; forcing it
  on is the only way to put a resident model on the layer-major path.

### Changed

- **An explicit `--ctx N` that an f16 KV cache cannot hold now gets q8_0.** The
  default context already tried a q8_0 cache before clamping. A window the user
  chose (`--ctx N` / `INFR_CTX=N`, including per slot under `--parallel`) was
  taken as given and failed at allocation if f16 did not fit. It now switches
  the cache to q8_0 when that holds the whole window, with a warning, and keeps
  the window as asked. A window that fits in neither format still fails at the
  VRAM guard, and setting `INFR_KV_TYPE_K/V` still wins.

- **Q4_K Vulkan MMQ unpacks weights with aligned word reads.**
  `native_gemm_mmq_q4k.comp` masks packed nibbles instead of reconstructing each
  word byte by byte, preserving scales, accumulation order and watchdog limits.
  Alternating cached Qwen3-0.6B benchmarks improved prefill on the Windows AMD
  RDNA2 iGPU; decode results were mixed. Bound-buffer, resident-BDA and paged
  reload parity are covered in `nc_gemm_parity`; measurements and scope are in
  [the Windows iGPU measurements](docs/perf/devices/raphael-amdwin-ddr5-6000-64gb.md#packed-q4_k-follow-up-2026-10-08).

- **On Windows, `-t` defaults to one thread per physical core.** It defaulted to
  every logical processor, so with SMT the CPU backend's spin pool put two
  workers on each core's hyperthreads, where they contend instead of helping. On
  a Ryzen 9 9950X3D (16 cores, 32 threads), Qwen3-0.6B Q4_K_M on `--dev cpu`
  decodes at ~127 tok/s by default instead of ~65, and prefills at ~660 tok/s
  instead of ~580; GPU runs are unaffected. `-t` or `RAYON_NUM_THREADS` still
  set it explicitly. The core count comes from the new
  `infr_plat::cpu::physical_cores`; other platforms keep the logical-count
  default until the same measurement is made there.
- **Windows builds target the host CPU, like Linux builds.**
  `.cargo/config.toml` set `target-cpu=native` for Linux only, so on Windows the
  CPU backend's dequant and matvec loops never vectorized to AVX2/AVX-512. On a
  Ryzen 9 9950X3D, Qwen3-0.6B Q4_K_M on `--dev cpu` went from ~380 to ~580 tok/s
  prefill (pp256) and ~48 to ~61 tok/s decode (tg64). As on Linux, the binary is
  then specific to the CPU it was built on.
- **Shaders compile in parallel, and the build finds the Vulkan SDK's `glslc`.**
  `infr-vulkan`'s build script ran one `glslc` per shader variant sequentially;
  it now spreads them across cargo's job allowance (`NUM_JOBS`) — a release
  rebuild of `infr-vulkan` after a shader edit took 148 s with `-j 1` and 14 s
  at the default 32 jobs on a Ryzen 9 9950X3D. When `glslc` is not on `PATH` it
  falls back to `$VULKAN_SDK/Bin`, so a shell opened before the Vulkan SDK was
  installed still builds.
- **`infr serve --parallel` (`-n`, `--np`) defaults to 1 slot, was 4.** Each
  slot owns a full KV cache and, with `--ctx` unset, the per-slot window is the
  VRAM-fit context divided by N — so the old default handed every user a quarter
  of the context window whether or not they ever issued a concurrent request.
  Concurrency is now opt-in and a single request gets the whole window; pass
  `--parallel N` for the previous behaviour. `infr multi` already defaulted to
  1, so the two now agree. The engine is unchanged: the concurrent seam runs at
  one slot exactly as before.

- **DeepSeek MLA attention gained a subgroup kernel tier, and it is the whole
  DeepSeek frame.** `mla.comp` was the only MLA kernel at any depth, and
  `INFR_PROF_OPS` measured it at 97.3% of decode GPU time at `-d 2048` and 89.4%
  of prefill. Its `-DMLA_SG` builds now walk the key range ONCE with an online
  softmax instead of twice, and score eight keys per `barrier()` with
  `subgroupAdd` instead of running a 128-lane shared-memory tree costing 18
  barriers per key. On an RX 7900 XTX with
  `JenniSD/DeepSeek-V2-Lite-Chat-Q4_K_M-GGUF`, three reps with the arms
  alternated: pp512 965.8 → 1035.5, pp2048 671.3 → 851.1, tg64 111.6 → 128.7,
  and tg64 at depth 2048 **6.3 → 11.9** t/s. Output is not bit-identical to the
  kernel it replaces (the online softmax sums the same terms in a different
  order); the CPU/Vulkan whole-vocab cosine on the 55-token seam test is
  0.99872, against 0.99861 for the kernel it replaces. `INFR_NO_MLA_SG` selects
  the scalar builds, which are unchanged and are also what a device that cannot
  pin a 32-wide subgroup gets.

- `Gguf::path()` → `Gguf::shards()`, which returns `(path, length)` per shard in
  order. `TensorBytes::file_range` / `Gguf::tensor_file_range` now report
  offsets in the model's concatenated file address space; for a single-file
  model that is the file offset it always was.

- **A streamed model now prefills LAYER-MAJOR: the prompt sweeps the weight set
  once instead of once per prefill chunk.** Prefill runs in `device.ubatch`
  chunks and every chunk used to run the whole model, so a P-token prompt paid
  `ceil(P/ubatch)` complete weight sweeps — invisible when the weights are
  resident and the entire bill when they stream. The chunk loop now runs INSIDE
  the layer loop, which reads each weight once per prompt at the same
  chunk-sized dispatches. (Raising `device.ubatch` to the prompt length reaches
  the same I/O and is not a substitute: it bakes a single multi-second submit
  that trips the GPU hang watchdog.) Measured on a memory-capped Qwen3-14B Q8_0
  (`MemoryMax=8G`, `paging.cache=2g`, `paging.dram=6g`, P=4096, RX 7900 XTX) at
  the 1024-row default chunk: **prefill reads 25.27 → 6.31 GB from disk (4.00x)
  and runs 341.9 → 779.9 tok/s (2.28x)**, with the read volume now identical to
  a single-chunk prefill's. The cost is holding every chunk's residual stream at
  once (`ctx * n_embd` f32), which the streaming budget reserves for. Resident
  models keep the chunk-major order, where the reorder would buy nothing and
  only add activation residency, and so does gemma4-E2B on any backend — its
  per-layer token embeddings are built by the graph prologue, which a span
  starting past layer 0 cannot see.

- The Vulkan context window is now re-decided against the memory the device
  reports free once the weights are resident, instead of only against a pre-load
  estimate of them. That estimate is systematically light — the weight footprint
  prices tensor bytes while the resident-BDA arena commits them into ≥64 MiB
  blocks (measured +2.20% on gemma-4-31B, +2.43% on gemma-3-12b, +1.16% on
  Qwen3-14B), and no footprint has a term for the driver's own pipeline and
  descriptor memory. Sessions whose window used to be advertised and then fail
  mid-prefill on a `VRAM budget exceeded` now get a window they can fill. The
  clamp logs what it measured, only ever shrinks, and leaves a context set
  explicitly via `--ctx`/`INFR_CTX` alone.
- The activation reserve is re-fit to measured peaks and its interim 1.5x safety
  margin is gone, so gemma-3-12b now serves its full 131072-token f16 window at
  the default 1024-row prefill chunk (780 t/s, was 760 at the 256-row rung it
  used to be pushed onto). The reserve gained explicit terms for MoE expert
  scratch and for qwen35's DeltaNet mixer, both of which it previously
  under-counted.
- New `Backend::device_alloc_room` and `Backend::activation_peak`, both
  defaulting to `None` for backends that cannot report them (CPU, Metal — those
  keep their existing behaviour unchanged). The second is a high-water mark of
  live activation bytes that the runner compares against what it reserved,
  warning when a generation's real peak exceeds the prediction.

### Fixed

- **tokio 1.54.1** (from 1.52.3) for
  [RUSTSEC-2026-0386](https://rustsec.org/advisories/RUSTSEC-2026-0386)
  (`AsyncFd::new` and related constructors violated I/O safety), and **rustls
  0.23.46**, **rustls-webpki 0.103.16** and **webpki-roots 1.0.11** for
  RUSTSEC-2026-0346 to -0349 (TLS secrets in `Debug` output, data sent after an
  ECH rejection, unbounded Brotli certificate decompression, a ServerHello
  key-exchange downgrade) and RUSTSEC-2026-0381/-0382 (distrusted emSign
  intermediates accepted). tokio runs `infr serve` and every `infr pull`, and
  rustls is the TLS stack under `infr pull`.

- **The weight-file watch covers every shard of a split model.** `run`, `serve`
  and `bench` stamp the model's files at load and refuse to continue if one is
  truncated or rewritten in place. On a `gguf-split` set only the shard named on
  the command line was stamped, so shards 2..N could change unnoticed under the
  live mapping. `WeightWatch::open_model` now stamps every file `Gguf::open`
  maps.

- **Each GPU gets one `VulkanN` index, however many drivers claim it.** The
  Vulkan loader lists a device once per ICD that reports it, so a machine with
  two installs of the same vendor driver (one AMD package per GPU, say) listed
  every card twice and shifted every later index. On such a box `--dev Vulkan1`
  bound the discrete card instead of the iGPU. `infr devices` and device
  selection now keep the first entry for each `deviceUUID`.

- **A forced `tool_choice` never returns ordinary text instead of the call.**
  With `tool_choice: "required"` or a named function, a constrained decode that
  failed or produced no parseable call used to retry unconstrained and could
  answer with plain text and no tool call. It now fails the request, saying the
  call did not complete within `max_tokens` or did not parse. The CPU backend
  (`--dev cpu`) now supports the constrained decode, so forced tool calls work
  there instead of always taking that fallback. Diffusion and speculative Metal
  models still have no constrained path, and a forced `tool_choice` on them now
  fails rather than returning plain text.

- **`serve.request_timeout_secs` now stops a request during prompt prefill.**
  The server's cancel latch reached the generation only through the first
  generated piece, so a deadline shorter than the prefill let every chunk run
  (on CPU, a 3,512-token prompt with a 1 s deadline still took 31.8 s and held
  its slot throughout). `RequestCtx::with_cancel` now links the latch into the
  per-request abort that the prefill loop polls between chunks, so the request
  ends at the next chunk boundary. A deadline that fires before any output
  returns an `aborted: request cancelled during prompt prefill` error instead of
  the misleading `shutdown requested`. `ChatGenerator::chat` now takes
  `cancel: &Arc<AtomicBool>`.

- **A resumed single-stream download no longer gets stuck or splices the wrong
  bytes.** A partial that already held the whole file (interrupted after the
  last byte, before the commit) got `416 Range Not Satisfiable` on every retry
  and never finished. It now goes through the sha256 gate and is committed when
  the server's reported size matches, and is downloaded again otherwise. A `206`
  whose `Content-Range` is missing, starts somewhere other than the resume
  offset, or reports a different total is no longer appended. That matters most
  for non-LFS files such as `generation_config.json`, which have no digest to
  catch a splice.

- **Selected Vulkan benchmarks use bounded integrated-GPU profiles.**
  `small_m_bench`, `attn_dsplit_probe`, `attn_ktile_probe`, `gemm_bench` and
  `moe_id_gemv_real_dims` select small synthetic workloads before dispatch,
  enforce submission bounds, and report unavailable timings and unsupported
  kernels explicitly. Kernel overrides preserve `INFR_DEV`; Q6_K expert-bank
  sizing uses the format layout. MoE parity checks every exercised bank after
  timing, while discrete performance budgets remain required on their original
  paths. Production kernels, submission policy and Windows TDR settings are
  unchanged.

- **Windows memory budgets use remaining Job Object headroom.**
  `infr_plat::mem::available` subtracts current job commit usage and process
  private usage from their enabled limits before choosing the tighter budget.
  Failed probes return unknown instead of treating already committed memory as
  available. Native child-process regression tests cover both limit types.

- **Ctrl-C on Windows drains the GPU instead of killing infr mid-submit.**
  `infr_plat::signal::install_handlers` was a no-op off unix, so the first
  Ctrl-C terminated the process with a submit still in flight. It now registers
  a console control handler: Ctrl-C and Ctrl-Break latch the same graceful
  shutdown as `SIGINT`, closing the console window (or logoff/shutdown) latches
  it as `SIGTERM`, a second event force-exits, and the exit status is 130/143 as
  on unix. A Ctrl-C at an idle `infr run` prompt also takes effect immediately,
  where it used to wait for Enter: console input is now read with
  `ReadConsoleW`, which reports the aborted read that `Stdin` silently retries.
- **The GPU kernel-cache tripwire works on Windows.** A cached pipeline binary
  whose seeding run died (the signature of a GPU hang) is discarded on the next
  start — but `infr_plat::proc::pid_alive` answered "alive" for every pid on
  Windows, so the dead run was never noticed, the suspect blob was fed back to
  the driver on every launch, and `.seeded.*` markers piled up in the cache
  directory. It now probes with `OpenProcess` / `GetExitCodeProcess`.
- **f16 values round to nearest on AMD's proprietary driver.** SPIR-V leaves the
  rounding of a conversion to `float16_t` up to the driver unless the shader
  declares one, and AMD's Windows driver truncates on RDNA2 (a Ryzen iGPU) — so
  every f16 the shaders wrote, KV-cache entries and activation scales included,
  came out up to one ulp low, and that device's results drifted from every
  other's (`copy_f32_to_f16_cast_matches_host` and the expert-parallel test
  failed on it). A known-answer dispatch at device creation now checks how the
  driver rounds; where it truncates, every kernel with an f16 type declares
  `RoundingModeRTE` for 16-bit floats, patched into the module at pipeline
  creation (`infr_vulkan::spirv`). Devices that already round to nearest keep
  their modules unchanged — declaring the mode there is not neutral, and moved a
  GPU golden on an RDNA3 card.
- **`infr compare` finds `llama-diffusion-cli` on Windows.** The `PATH` and
  fork-build lookups probed for the file without `.exe`, so the diffusion
  comparison always reported the binary missing. Fork-build lookup also checks
  `bin/Release/` for multi-config CMake builds, retaining `bin/` precedence.
- **rustls 0.23.45** (from 0.23.41) for
  [RUSTSEC-2026-0285](https://rustsec.org/advisories/RUSTSEC-2026-0285): rustls
  accepted TLS 1.3 handshake messages sent at the wrong encryption level. It is
  the TLS stack under every `infr pull`; the weekly `cargo-deny` job had failed
  on it.
- **`infr` can find a global config file on Windows.** `config::file::discover`
  resolved `$XDG_CONFIG_HOME`, else `$HOME/.config`, else nothing — and Windows
  sets neither variable, so the third lookup step silently never found anything
  there. It now resolves through `dirs::home_dir()`, which reads the
  `FOLDERID_Profile` Known Folder. `--config <path>` and `./infr.toml` were
  unaffected and are unchanged. The layout stays `~/.config/infr/config.toml` on
  every platform, deliberately: adopting `dirs::config_dir()` would have moved
  the file to `~/Library/Application Support` for existing macOS users. An
  absolute `$XDG_CONFIG_HOME` still wins; a relative or empty one is now ignored
  rather than honoured, per the spec.
- **The Hugging Face cache is in the right place on macOS and Windows.**
  `Store::discover` fell back to `dirs::cache_dir()`, which is
  `~/Library/Caches` on macOS and `%LOCALAPPDATA%` on Windows —
  `huggingface_hub` uses `$XDG_CACHE_HOME`, else `~/.cache`, on every platform
  with no native-directory arm, so infr agreed with it only on Linux and would
  re-download models `hf download` had already fetched. The resolution now
  matches `huggingface_hub`'s exactly, including the `HUGGINGFACE_HUB_CACHE`
  legacy variable, which was not read at all, and treating an empty `HF_HOME=`
  as unset rather than resolving the cache to the relative path `hub`. A cache
  an older infr left in the OS-native directory is still used while the standard
  one does not exist, with a warning naming both, so upgrading does not silently
  re-fetch gigabytes.

- **macOS reports host memory, and Windows respects a container limit.**
  `infr_plat::mem::available` returned `None` on macOS, so anything sizing a
  host arena from it — the DRAM paging tier — stayed off on every Mac however
  much RAM it had. It now probes `host_statistics64` and reports what is
  reclaimable without swapping (`free - speculative + inactive + purgeable`;
  `free_count` already includes speculative pages, so adding them again would
  double-count). On Windows, `ullAvailPhys` is machine-wide and knew nothing
  about a Job Object's commit limit, so a process inside a Windows container
  could size an arena from far more memory than it was allowed — it is now
  clamped by `QueryInformationJobObject`'s binding limit, the same policy the
  Linux cgroup clamp already applied and now literally the same code. Both
  figures carry their provenance in `Available::source`.

- **The GPU MoE router no longer corrupts routing above 256 experts.**
  `moe_topk.comp` sized its per-expert scratch `ssel_adj` for 256 while the
  selection scan beside it was written for the chunked headroom above that, and
  filled and read the array across the full expert count unconditionally — so a
  model with more experts than the array holds wrote and read past it, which is
  undefined behaviour in GLSL (corrupt routing weights or a driver hang, not a
  clean failure). The array is now sized from the same constants the scan uses,
  and `Recorder::moe_topk` refuses an expert count above the ceiling with a
  message naming both numbers instead of dispatching. No supported model
  exceeded the old bound, so nothing shipped was affected; the Qwen3.8 MoE
  models, at 512 experts, are the first that would have been.

- **Ctrl-C stops a download.** `infr pull` installed the `SIGINT`/`SIGTERM`
  handlers but nothing on the download path read the latch, so the first Ctrl-C
  appeared to do nothing and only `SIGKILL` ended a multi-gigabyte pull. Every
  loop that moves bytes now polls it: `pull::fetch_all` stops claiming files,
  `ranged::worker` stops claiming chunks, and both `download::stream_into` and
  the ranged chunk reader stop mid-body per 64 KiB — the last one matters
  because a chunk is 64 MiB, so checking only between chunks left the process
  running for seconds after the signal. The partial and its resume sidecar are
  kept in every case, so the next `infr pull` continues where it stopped; the
  exit status is the conventional 130 / 143. An interrupted transfer reports
  `Error::Aborted` rather than a download failure.

- **Cached models are readable on Windows.** `link_blob` wrote its snapshot
  symlink with the forward-slash target `../../blobs/<hex>` that
  `huggingface_hub` and llama.cpp use. Windows accepts that in an ordinary path
  but not inside a symlink's reparse point: the link was created and every read
  through it failed with `ERROR_INVALID_NAME`. The target now uses the
  platform's own separator.

- **Every DeepSeek V2/V3 model added its attention output to the residual stream
  twice.** The MLA mixer arm in `seam/runner.rs` pushed its own `hidden += sub`
  and then fell through to the shared post-mixer residual add, so every layer of
  every `deepseek2`-family model (V2, V2-Lite, V3, V3.1, V3.2) ran
  `x + 2·Wo·attn` instead of `x + Wo·attn` — on the CPU, Vulkan and Metal
  backends alike, because the defect was in the shared graph rather than in a
  kernel. V4 is NOT affected: it builds `MixerW::Dsv4`, whose hyper-connection
  POST closes the residual wrap in place of the shared add, so it never emitted
  the second one. It never produced obviously broken text, which is why it
  survived: the only thing that catches it is an external oracle. Scored against
  llama.cpp 030ebb5's own logits over its own token ids, on
  `JenniSD/DeepSeek-V2-Lite-Chat-Q4_K_M-GGUF`, next-token probability cosine
  (CPU / Vulkan) goes 0.956/0.955 → 0.997/0.995 at 2 tokens, 0.334/0.316 →
  0.9998/0.99998 at 10, 0.862/0.862 → 0.997/0.999 at 27, and 0.980/0.920 →
  0.9999/0.9997 at 56. `infr`'s greedy continuation of "The capital of France
  is" is now llama.cpp's token for token, and the Vulkan repetition loop that
  DeepSeek-V2-Lite fell into after a dozen tokens is gone.

- **Every DeepSeek model prefilled one token per submit.** The batched-prefill
  eligibility scan (`moe_batched_ok` in `seam/runner.rs`) demanded a dp4a-mmq
  expert bank on EVERY layer, but DeepSeek's leading dense blocks ship a plain
  `ffn_gate/up/down` and no `ffn_*_exps` tensor at all — the missing lookup read
  as "unsupported dtype" and disqualified the whole model, so the entire prompt
  went through the per-token decode path. The scan now covers the layers that
  actually hold expert banks (`Config::is_moe_layer`), which also picks up
  llama4 checkpoints with a non-`1` `interleave_moe_layer_step`. Measured on an
  RX 7900 XTX: DeepSeek-V2-Lite-Chat Q4_K_M pp512 39.1 → 975.5 t/s and pp2048
  12.3 → 673.4 t/s; DeepSeek-MoE-16B-Chat Q4_K_M pp512 229.0 → 4185.0 t/s, level
  with llama.cpp's Vulkan backend on the same file. Decode is unchanged.
- **The int8 cooperative-matrix prefill GEMM assumed a fragment layout no device
  was ever asked about.** `native_gemm_i8cm_q8_0.comp` reads its accumulator
  elements at `(row, col) = (2*i + (lane>>4), lane&15)`, a mapping
  `KHR_cooperative_matrix` fixes per IMPLEMENTATION and which was derived
  empirically on RADV/RDNA3 — on a driver that lays the fragment out differently
  the kernel would have returned plausible wrong numbers with no error. The
  Vulkan backend now multiplies two known matrices on the device and reads the
  product back through that same mapping before arming the tier
  (`INFR_I8_COOPMAT=1` runs the check at init; a mismatch logs the offending
  element and leaves the tier off). Verified passing on an RX 7900 XTX, and
  verified to REFUSE when the mapping is perturbed.
- **Two drivers that misreport cooperative-matrix support are no longer
  believed.** AMD's proprietary and AMDVLK drivers advertise the unit on all
  GPUs, and Intel pre-Xe2 regresses on it (both documented upstream in
  llama.cpp). Cooperative matrix is now refused on `AMD_PROPRIETARY` /
  `AMD_OPEN_SOURCE` below RDNA3, and Intel pre-Xe2 keeps only the 8x8x16 tile
  that already required `INFR_CM_8X8=1`. The device is bucketed by probes (wave
  mode, wavefronts/SIMD, packed-dot bits, subgroup width, warps/SM), never by
  PCI device id, and the bucket plus driver id are printed in the GPU banner.
  Mesa RADV and NVIDIA are unaffected.
- **bf16 and fp8 were gated on an extension STRING with no feature bit, and the
  features were never enabled on the device.** `VK_KHR_shader_bfloat16` /
  `VK_EXT_shader_float8` now go through their feature structs like every other
  capability: `Capabilities::bf16` / `f8` mean the device will run it, the bf16
  and fp8 coopmat tiers additionally require `shaderBFloat16CooperativeMatrix` /
  `shaderFloat8CooperativeMatrix`, and both extension and feature are enabled on
  the logical device when a tier is live — without which those kernels' SPIR-V
  violated its VUID.
- **`maxPushConstantsSize` and `maxStorageBufferRange` are queried instead of
  assumed.** A kernel whose push block exceeds the device limit is refused by
  name at build time rather than failing a driver-side VUID, and the
  descriptor-range bind check now runs in RELEASE builds against the limit the
  device reported (it was a `debug_assert!` against an assumed 4 GiB).
- **DeepSeek `deepseek-llm` pre-tokenizer split on the wrong character
  classes**: `DEEPSEEK_LLM_PRE_RES[2]` opened its quote range with `'` (U+0027)
  instead of `‘` (U+2018), so the class covered U+0027–U+201F — most of the BMP,
  including the ASCII digits, Hebrew, Arabic and Devanagari — rather than the
  eight quote characters; and `DEEPSEEK_LLM_PRE_RES[1]` had `ℹ-ℿ` where
  llama.cpp has `ℹℼ-ℿ`, adding U+213A and U+213B to the letter class. Both moved
  chunk boundaries silently, with no error: on DeepSeek-V2-Lite-Chat the first
  one changed real token ids wherever a non-ASCII space (U+00A0, U+0085)
  preceded punctuation, e.g. `"a \u{00A0}. b"` tokenized as
  `[64, 30683, 13, 270]` where llama.cpp gives `[64, 207, 1202, 13, 270]`. All
  fourteen DeepSeek regexes now match `llama-vocab.cpp` codepoint for codepoint,
  `infr` agrees with `llama-tokenize` on every text tried, and
  `deepseek_pre_split_boundaries_match_the_reference_lists` pins the chunk
  boundaries of all three lists without needing a model file.
- **DeepSeek V3 router bias applied to the wrong scores (Vulkan)**: `moe_topk`
  added `exp_probs_b` to the raw router LOGITS, but llama.cpp (and the CPU
  interpreter) add it to the gated PROBS
  (`selection_probs = ggml_add(probs, exp_probs_b)`). `probs + bias` is not
  monotone in `logits + bias`, so a real V3/V3.1 model (sigmoid gated, noaux_tc
  bias) routed to different experts than the reference. The shader now selects
  on `gating(logit) + bias`; the no-bias paths are unchanged. Caught by the new
  `moe_groups_bias_parity` op test, whose data makes the two semantics disagree.
- **Metal `mla_f16kv_ff` (YaRN twin) bound its buffers at the wrong indices**:
  the kernel declared `MlaParams` at buffer(5) and `freq_factors` at buffer(6),
  but `exec.rs` binds `[q, k, wk_b, wv_b, dst, ff]` with params at
  `bufs.len() = 6` — the shader would have read the 4-byte divisor buffer as its
  params struct. Never executed until the new `mla_parity`/`mla_ff_parity` tests
  ran it on the macOS CI job; buffer declarations swapped to match the binding
  convention.

- **DeepSeek V2/V3 decode writes every token's K to row 0**: the seam's
  `dyn_replay` gate (which must mirror the Vulkan adapter's record-once-replay
  eligibility) had no `Op::Mla` exclusion, so a DeepSeek MLA model built the
  replay tape with `pos = 0` baked into every `WriteKv`. The adapter rejects the
  MLA graph as ineligible and falls back to the static path — executing that
  baked `pos = 0` tape for every decode token, so each token's K row landed in
  row 0 and rows 1.. never got populated. Attention then ran against a one-row
  cache: logits diverged wholesale (GPU top-1 was unrelated to the CPU's, cosine
  ~0.5). Added the `c.deepseek2` exclusion to the gate so MLA models take the
  per-token static decode path.
- **GPU MoE routing nondeterminism**: `Recorder::moe_topk` bound
  `[logits, ids, wts, bias]` with `n_out = 2`, so the hazard tracker treated
  `ids` as a read and `bias` as a write — but the shader writes `ids` and only
  reads `bias`. The `ids` write never reached the RAW check, so the per-expert
  GEMVs that index the weight bank by `ids[slot]` got no barrier before reading
  it, and the pooled ids buffer (reused across layers) fed stale/torn expert ids
  into the routing — DeepSeek V2/V3 GPU logits changed run-to-run. Reordered the
  dispatch to `[logits, bias, ids, wts]` (and the shader bindings to match) so
  the two written buffers sit in the trailing write slots.
- **DeepSeek MLA absorption transposition**: the CPU/Vulkan/Metal MLA kernels
  read the per-head `attn_k_b` weight transposed, computing `W @ q_nope` where
  the absorbed-form math needs `Wᵀ @ q_nope` — the file stores it as
  `[qk_nope_dim, kv_lora_rank]` per head with the qk_nope dim fastest. The
  regression entered with the `6adb2de` "transpose fix" (which applied its own
  diagnosis backwards: the diff flipped `i` from fast to slow) and was then
  pinned by parity-test references written to the same wrong layout. The `wv_b`
  output projection had the identical transpose (`[kv_lora, v_head_dim]` read
  with the v_head_dim dim fastest) — invisible to every test because the parity
  synthetic `wv_b` is an identity. Both are now read file-order (the fast dim
  contracted) in all three backends and both parity references; the A/B check on
  `wv_b` shows the transposed orientation collapses the pearson correlation with
  llama.cpp from 0.79 to 0.10 and turns generation into `"ARSARSARS…"` garbage.
  The `mla_matches_cpu_reference` parity test dispatches two attended keys with
  random K rows so the absorbed-query scores actually shape the output (at
  `kv_len=1` softmax is trivial and the old test could not detect a
  transposition).
- **DeepSeek V2/V3 YaRN frequency ramp missing**: the GGUF declares
  `rope.scaling.type = yarn`, `factor = 40`, `original_context_length = 4096`,
  `yarn_log_multiplier = 0.0707` — which makes llama.cpp set
  `yarn_ext_factor = 1.0` and run the full per-dimension frequency ramp at EVERY
  context length. infr roped with plain `θ^(−2p/d)`, so its q_pe/k_pe
  frequencies were up to 40× off: the model output was coherent-looking but
  wrong (`"Reply Collabor…"` garbage, top-1 unrelated to llama.cpp's). The seam
  now computes the corr_dims spectral ramp divisors and feeds them through
  `Op::Rope.freq_factors` (k_pe) and the MLA kernels' internal q_pe rope (Vulkan
  `mla_ff`/`rope_ff` builds, Metal twin); the YaRN mscale² is a constant folded
  into `mla_scale = mscale²/√(qk_nope + qk_rope)` (√192 for V2-Lite, not √576 —
  `qk_nope = head_k_mla = 128`), replacing the previous context-length-gated
  approximation. The rope vector mscale cancels to `rope_attn_factor` for
  deepseek2, so the kernels need no vector scaling. Greedy output now matches
  llama.cpp's continuation " Paris." in content.
- **Vulkan hazard tracker mis-scoped the YaRN freq_factors dispatch**: the
  `mla_ff`/`rope_ff` dispatches bound the read-only ff divisors AFTER the output
  buffer with `n_out = 1`, so the tracker marked ff as the write and left the
  real output (dst / y) untracked — no store→read barrier before the
  wo-projection consumed the attention output, making DeepSeek V2 GPU logits
  nondeterministic run-to-run. Reordered both dispatches to `[.., ff, dst]` /
  `[x, ff, y]` and the shader bindings to match, so the trailing write slot is
  the actual output.
- Reject GGUF tensors whose encoded byte count overflows `usize` and model
  metadata with zero attention heads.
- Stop malformed pipe-format tool arrays from entering a non-progress allocation
  loop.
- Treat model JSON as a tool call only when the request offers a non-empty tool
  list.
- Publish graceful-shutdown state and its signal number atomically so
  interrupted CLI commands retain the correct exit status.
- Drop completed CPU spin-pool results when a sibling task panics.
- The CPU backend's dequantized-weight and Q4_K/Q6_K repack caches now key on a
  never-reused buffer id instead of a memory address. A `CpuBackend` that
  outlives a model — `infr serve` reloading one — could otherwise return a
  cached weight built from the PREVIOUS model, because both the allocator and a
  fresh mmap hand out addresses that were just freed.

### Security

- Update `crossbeam-epoch` 0.9.18 → 0.9.20 for RUSTSEC-2026-0204 (invalid
  pointer dereference in the `fmt::Pointer` impl for `Atomic`/`Shared`). Reached
  through `rayon`, so it applies to every CPU-backend build.

[Unreleased]: https://github.com/kryptic-sh/infr/compare/v0.12.0...HEAD
[0.12.0]: https://github.com/kryptic-sh/infr/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/kryptic-sh/infr/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/kryptic-sh/infr/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/kryptic-sh/infr/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/kryptic-sh/infr/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/kryptic-sh/infr/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/kryptic-sh/infr/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/kryptic-sh/infr/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/kryptic-sh/infr/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/kryptic-sh/infr/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/kryptic-sh/infr/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/kryptic-sh/infr/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/kryptic-sh/infr/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/kryptic-sh/infr/releases/tag/v0.1.0
