# Metal parity for all 85 registered architectures

**Status:** in progress (2026-12-30; M0–M7 refusals lifted and ops implemented;
M0 synthetic Metal-vs-CPU parity tests landed; `macos-15` CI verification
pending). Complements [metal-parity-through-ci](metal-parity-through-ci.md)
(Metal CI parity, op fusions, and kernel speed).

Lifts every Metal refusal in `crates/infr-llama/src/seam/runner/refusals.rs` so
all 85 architectures in `arch::ALL` (`crates/infr-llama/src/arch.rs`) run on
Apple Silicon with CPU parity.

## Verification workflow

- **Local lint on Linux:**
  `cargo clippy --target aarch64-apple-darwin -p infr-metal --all-targets --locked -- -D warnings`
  and `rustfmt` check on touched files.
- **Apple GPU verification:** red-first test commit followed by implementation
  commit via `gh workflow run metal.yml --ref <branch> -f filter=...` on
  `macos-15` (`.github/workflows/metal.yml`), with `clippy: true` covering
  `infr-llama`, and full `.github/workflows/ci.yml` macOS run before landing.
- **Route discipline:** every new op test asserts the Metal kernel ran via
  `MetalBackend::dispatched_kernel_names`
  ([metal-parity-through-ci](metal-parity-through-ci.md) S1) and never passes
  via a silent host fallback.

## Groups, in build order

### M0 — 15 architectures with zero new Metal ops (audit + parity tests landed; `macos-15` CI pending)

All 15 architectures were audited against `crates/infr-metal/src/exec/` and
confirmed to require zero new Metal ops; Metal refusals are lifted in
`refusals.rs`, Metal text-diffusion seam support (`text_diffusion_logits_metal`,
`MetalMaskedDiffusionSession`, `TextDiffusionChat::new_metal`) and dispatch
observation hooks are wired, and synthetic `#[cfg(target_os = "macos")]`
Metal-vs-CPU parity tests asserting `MetalBackend::dispatched_kernel_names` are
in place (`macos-15` CI run pending):

- **Multimodal / audio text decoders (7):** `qwen2vl`, `paddleocr`, `qwen3vl`,
  `qwen3vlmoe`, `qwen3tts`, `hunyuan_vl`, `moshi`
- **Dense / hybrid decoders (2):** `cohere2`, `lfm2`
- **Encoders (2):** `nomic-bert`, `llama-embed`
- **Text diffusion (2):** `dream`, `llada`
- **Speculative drafters (2):** `eagle3`, `gemma4-assistant`

### M1 — MoE routing extensions, `SwigluClamp::PostAct`, `MoeSharedExpertAdd`, and `DeltaNet::grouped_heads`

Unlocks **12 new architectures** (`deepseek2-ocr`, `cohere2moe`, `bailingmoe2`,
`dots1`, `dots3note`, `minicpm5_moe`, `afmoe`, `mellum`, `lfm2moe`, `llada-moe`,
`step35`, `qwen3next`) plus `qwen35moe` parity completeness:

- `MoeGating::{Sigmoid, SoftmaxWeight, SqrtSoftplus}`, `norm_w: false`,
  `weight_before: true`, `n_expert_groups > 1`, `ungated: true`, and
  `router_ne != ne` (LatentMoE) in `crates/infr-metal/src/exec/moe.rs` and
  `crates/infr-metal/shaders/moe.metal`
- `SwigluClamp::PostAct` in `GatedAct` / `GatedActFused` / `MoeFfn`
- `Op::MoeSharedExpertAdd` in Metal executor and shaders
- `Op::DeltaNet { grouped_heads: true }` in
  `crates/infr-metal/src/exec/recurrent.rs` and MSL recurrent kernels

### M2 — Unary activations, `Activation::{GeluErf, SwigluOai, Situ}`, and `EmbedGather` F32

Unlocks **5 architectures** (`apertus`, `pockettts`, `jina-bert-v3`, `kokoro`,
`nomic-bert-moe`):

- `Op::{Silu, Gelu, GeluErf, ReluSquared, Xielu}`
- `Activation::{GeluErf, SwigluOai, Situ}` in `GatedAct` / `GatedActFused` /
  `MoeFfn`
- `embed_gather_f32` in `crates/infr-metal/src/exec/embed_kernels.rs` and
  `crates/infr-metal/shaders/embed_gather.metal`

### M3 — Bidirectional attention masks and Canvas sinks

Unlocks **5 architectures** (`gemma-embedding`, `gemma-embedding2`,
`modern-bert`, `jina-bert-v2`, `dflash`):

- `AttnMask::{BidirectionalSwa, BidirectionalLeftWindow, BidirectionalAlibi}` in
  `crates/infr-metal/src/exec/attention.rs` and `attention.metal`
- `sinks` support on `AttnMask::Canvas` and `AttnMask::BidirectionalLeftWindow`

### M4 — Mamba-2 and `Conv1dSilu` bias

Unlocks **5 architectures** (`falcon-h1`, `granitehybrid`, `plamo2`,
`nemotron_h`, `nemotron_h_moe`):

- `Op::Mamba2` in `crates/infr-metal/src/exec/recurrent.rs` and MSL recurrent
  kernels
- `Op::Conv1dSilu { bias: Some(_) }` in recurrent conv kernels

### M5 — Gemma 3n ops, independent/gated Hyper-Connections, and `PleGate`

Unlocks `gemma3n` plus prerequisites for M6 and M7:

- `Op::GaussianTopk`, `Op::MatchMagnitude`, `Op::AltupPredict`
- `Op::{HyperConnectMixIndep, HyperConnectPostIndep, HyperConnectPreGated, HyperConnectPostGated}`
- `Op::PleGate`

### M6 — MLA sinks/NoPE, index pooling, block-sparse `TopkMask`, `Ssmax`, `Kda`, and `AttnRes`

Unlocks **10 architectures** (`mistral-large4`, `hy_v4`, `hy_v4_flash`,
`qwen4exp`, `kimi-linear`, `bailingmoe3`, `glm5-next`, `zonos3`, `kimi-k3`,
`kimi-k31`):

- `Op::Mla` with `sinks` and `theta == 0.0` (NoPE) in
  `crates/infr-metal/src/exec/attention_mla.rs`
- `Op::IndexPool` and `Op::IndexPoolSelect`
- `Op::TopkMask` with `block_ratio` and `select_tail`
- `Op::Ssmax`, `Op::Kda`, and `Op::AttnRes`

### M7 — Multi-scale attention and DeepSeek V4 / V4.1 compressed layers

Unlocks `minimax-m3`, `deepseek41`, and `deepseek4` compressed layers on Metal:

- `Op::MsaIndexer` and `Op::MsaAttention`
- `Op::LightningIndexerCand`, `Op::GatherI32`, and
  `Op::Attention { comp: Some(_), .. }`

## Remaining doc sync

Known-false "Metal refuses" statements still in docs outside the synced model
matrix:

- `docs/backlog/tolerance-gate-blind-spots.md` — says Metal refuses
  `Op::MoeRoute`; `Op::MoeRoute` is implemented in `infr-metal`.
- `docs/plan/gpu-shaders-for-new-models.md` — the past refusal-lift entries for
  `step35`, `qwen3next`, `mistral-large4`, `qwen4exp`/`deepseek41`/`glm5-next`,
  `kimi-linear`, `hy_v4_flash`, `minimax-m3`, and `kimi-k3`/`kimi-k31` still say
  Metal stays or remains refused.
- `docs/backlog/metal-replay-leftovers.md` — the S11 "DeepSeek MoE layer on
  Metal" note; the router gating variants it names are implemented on Metal.
- `docs/models/diffusion-gemma.md` points here for a macOS check of a tapped
  canvas step on Metal, which has not been run yet.
