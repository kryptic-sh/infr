//! Model hyper-parameters: [`Config`], what a GGUF's metadata says about a model, and the
//! getters derived from it. `config/parse.rs` reads it from the file.

mod apertus;
mod bailingmoe2;
mod bailingmoe3;
mod cohere2;
mod deepseek;
mod deepseek41;
mod dflash;
mod dimensions;
mod dots3note;
mod dream_llada;
mod eagle3;
mod ernie;
mod falcon_h1;
mod gemma;
mod gemma3n;
mod gemma4_assistant;
mod gemma_embed;
mod glm5_next;
mod glm_dsa;
mod gpt_oss;
mod granite_hybrid;
mod hunyuan;
mod hy_v3;
mod hy_v4;
mod hy_v4_flash;
mod jina_bert;
mod kimi_k3;
mod kimi_linear;
mod kokoro;
mod lfm2;
mod lfm3;
mod mellum;
mod mimo2;
mod minicpm5_afmoe;
mod minimax_m2;
mod minimax_m3;
mod mistral3;
mod mistral_large4;
mod modern_bert;
mod moe;
mod moshi_pockettts;
mod nemotron_h;
mod nomic_bert;
mod parse;
mod plamo2;
mod qwen35;
mod qwen3next;
mod qwen3vl;
mod qwen4exp;
mod refusals;
mod rope;
mod seed_oss;
mod step35;
mod vlm_ocr;
mod zonos3;

pub use deepseek::mla_score_mscale;
#[cfg(test)]
use deepseek::yarn_mscale_ratio;
pub use deepseek41::Dsv41EngramConfig;
use gemma::periodic_swa_layer;
use infr_core::graph::Activation;
pub use moe::MoeConfig;
use parse::ArchCtx;
pub use parse::trained_context;
pub use qwen4exp::{MAX_PLE_NGRAM, Qwen4PleConfig};
#[cfg(test)]
pub use qwen35::qwen35_text_sections;

/// llama4's attention chunk: the `n_swa` its rope layers attend within and the
/// `n_attn_temp_floor_scale` of its NoPE temperature — both hardcoded in
/// `llama_model_llama4::load_arch_hparams` (`llama.cpp/src/models/llama4.cpp`), not read from the
/// file. See [`Config::faithful_ctx_limit`].
pub const LLAMA4_ATTN_CHUNK: usize = 8192;

/// smollm3's `n_no_rope_layer_step`: hardcoded in `llama_model_smollm3::load_arch_hparams`
/// (`llama.cpp/src/models/smollm3.cpp`), not read from the file, so it lives here rather than in
/// the metadata parse. See [`Config::no_rope_step`].
pub const SMOLLM3_NO_ROPE_STEP: usize = 4;

/// How token hidden states are pooled into a single sequence embedding vector
/// (`<arch>.pooling_type` in GGUF metadata, matching llama.cpp's `llama_pooling_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolingType {
    /// 0: per-token embeddings (not pooled).
    None,
    /// 1: mean across all tokens.
    Mean,
    /// 2: first token (`CLS`, index 0).
    Cls,
    /// 3: last token (`index = len - 1`, used by Qwen3-Embedding).
    Last,
    /// 4: rerank classification head.
    Rank,
}

/// `Config` trunk layer role for `nemotron_h` / `nemotron_h_moe`: each trunk block is
/// exclusively Mamba-2 SSM, NoPE GQA attention, or FFN/MoE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemotronLayerRole {
    Mamba2,
    Attention,
    Ffn,
}

/// `Default` is an ALL-ZERO placeholder, not a runnable model: [`Config::from_gguf`] is the only
/// source of a real one. It exists so a test can name the two or three fields the arithmetic it is
/// checking actually reads (`Config { n_layer: 48, n_kv: 8, ..Default::default() }`) instead of
/// spelling out every irrelevant one — see `seam_helper_tests`' KV-fit cases.
#[derive(Clone, Debug, Default)]
pub struct Config {
    pub n_layer: usize,
    pub n_head: usize,
    /// Query head count for SWA (local) layers when it differs from full (global) layers
    /// (`step35`). Equal to `n_head` for uniform-head-count models.
    pub n_head_swa: usize,
    pub n_kv: usize,
    pub n_embd: usize,
    /// Dense FFN inner width. For models with a uniform FFN this is the width every layer uses; for
    /// gemma4 E2B (per-layer FFN array) it's the MAX over layers, used to size shared FFN scratch.
    pub n_ff: usize,
    /// Per-layer FFN inner width. gemma4 E2B stores `feed_forward_length` as an array (most 6144, the
    /// late layers 12288); every other model is uniform (all entries equal `n_ff`).
    pub n_ff_layers: Vec<usize>,
    /// gemma4 gemma3n-style per-layer input embeddings: the width of each layer's extra input vector
    /// (`embedding_length_per_layer_input`, 256 for E2B). `0` = the model has no per-layer embeddings.
    pub n_embd_per_layer: usize,
    /// gemma4 E2B KV sharing (gemma3n): only the first `n_layer_kv_from_start` layers compute + cache
    /// their own K/V; later layers reuse an earlier layer's cache (SWA→`from_start-2`, full→`-1`).
    /// Equal to `n_layer` (every layer owns its KV) for models without sharing.
    pub n_layer_kv_from_start: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub vocab: usize,
    /// Primary EOS token id (`tokenizer.ggml.eos_token_id`, or the per-tokenizer-model default).
    /// `None` when the GGUF omits it and its tokenizer model defines no default.
    pub eos: Option<u32>,
    /// All tokens that end generation (the GGUF eos, when in-vocab, plus `<|im_end|>` /
    /// `<|endoftext|>` when present in the vocab). A chat model can emit any of these; stopping
    /// only on `eos` lets it ramble.
    pub eos_ids: Vec<u32>,
    /// Qwen3-style per-head RMSNorm on Q and K before RoPE (or full-projection QK-norm when
    /// [`Config::full_proj_qk_norm`] is set).
    pub qk_norm: bool,
    /// Full-projection QK-norm (`minimax-m2`): `attn_q_norm` (`[n_head * head_dim]`) and
    /// `attn_k_norm` (`[n_kv * head_dim]`) normalize the flat Q and K projections via `Op::RmsNorm`
    /// BEFORE reshaping to heads and applying `Op::Rope`, instead of per-head `Op::QkNormRope`.
    pub full_proj_qk_norm: bool,
    /// Post-RoPE per-head Q/K RMSNorm (`hunyuan-dense`, `hunyuan-moe`): `attn_q_norm` and
    /// `attn_k_norm` (`[head_dim]`) normalize Q and K AFTER `Op::Rope` via `Op::QkNorm`, instead
    /// of before RoPE (`Op::QkNormRope`).
    pub post_rope_qk_norm: bool,
    /// The file carries a learned bias on every layer's q/k/v projections (`Wx + b`), which the
    /// seam adds; o-proj and FFN stay bias-free. Decided by the tensors, as llama.cpp decides it,
    /// for every arch whose reference builds through `build_qkv` — see `qkv_projection_biases`.
    /// Qwen2/2.5 are the files that ship them.
    pub qkv_bias: bool,
    /// The file carries a learned bias on every layer's attention output projection (`wo`,
    /// `blk.*.attn_output.bias`), which the seam adds after `wo` (`AttnW::out_bias`). Required on
    /// gpt-oss and optional, all-or-none, on mistral3 (`attn_output_biases`); `false` otherwise.
    pub attn_output_bias: bool,
    /// qwen2 needs the NEOX (rotate-half) RoPE but rides the no-qknorm path, whose `Op::Rope` is the
    /// INTERLEAVED (NORM) rotation — llama-arch GGUFs get that layout from the converter's q/k row
    /// permute, qwen2's GGUF stays in HF order. Rather than a NEOX kernel variant on every backend,
    /// the loader applies the same permute (new\[2p\]=old\[p\], new\[2p+1\]=old\[p+rd/2\] per head) to
    /// attn_q/attn_k rows + biases: NORM rope over permuted rows == NEOX over the originals, and q·k
    /// dots are permutation-invariant (K cached permuted, Q permuted identically; V untouched).
    /// qwen3/gemma rotate NEOX inside QkNormRope directly — no permute.
    pub permute_qk_neox: bool,
    /// Whether the arch divides its rope angles by `rope_freqs.weight` when the file carries one —
    /// the archs whose llama.cpp builder passes `get_rope_factors` into `ggml_rope_ext` AND whose
    /// loader creates the tensor: llama (Llama 3.1+, written for every `rope_type: llama3`
    /// checkpoint), mistral3, llama4 (rope layers only; NoPE layers do not rope), and gemma4
    /// (full-attention layers only). `deepseek` passes `get_rope_factors` too but never loads the
    /// tensor, so it is not here.
    pub rope_freq_factors: bool,
    /// gemma family: scale input embeddings by √n_embd and sandwich norms (post-attn / post-ffw
    /// RMSNorm before the residual add).
    pub gemma: bool,
    /// The activation of the gated FFN, `arch::ffn_activation`'s for the file's architecture.
    /// `None` only in the `Default` placeholder.
    pub ffn_act: Option<Activation>,
    /// Gemma 3n (`arch::GEMMA3N`): AltUp (`hc_mult = 4`), LAUREL (`laurel_rank = 64`),
    /// per-layer embeddings (`n_embd_per_layer = 256`), activation sparsity (`n_layer_sparsity =
    /// 10`), weightless per-head V-norm, attention scale `1.0`, SWA pattern `5`, KV sharing
    /// (`n_layer_kv_from_start = 20`), and final logit softcap `30.0`.
    pub gemma3n: bool,
    /// `gemma3n` LAUREL bottleneck rank (`64`). `0` for every other arch.
    pub laurel_rank: usize,
    /// `gemma3n` number of leading layers applying `Op::GaussianTopk` activation sparsity on the
    /// FFN gate (`10`). `0` for every other arch.
    pub n_layer_sparsity: usize,
    /// `gemma3n` standard deviation multiplier (`normal_dist.icdf(0.95)`) for `Op::GaussianTopk`.
    pub sparsity_std_mul: f32,
    /// gemma4: adds per-layer heterogeneous head dims (the `*_swa` fields), a weightless RMSNorm on V,
    /// attention scale 1.0 (no 1/√d — QK-norm handles magnitude), a final logit softcap, and
    /// proportional RoPE (freq_factors) on the full-attention layers. `true` for gemma4 AND
    /// diffusion-gemma (its backbone is gemma4's, verbatim — see `docs/models/diffusion-gemma.md`); use
    /// `diffusion_gemma` below to gate the DIFFERENCES (dual FFN, encoder/decoder output scalars).
    pub gemma4: bool,
    /// diffusion-gemma (block text-diffusion MoE on the gemma4 backbone): `true` only for
    /// `arch == "diffusion-gemma"`. Gates the dual per-layer FFN (dense GeGLU ∥ 128-expert MoE,
    /// summed) and the encoder-scalar tensor name (`enc_layer_output_scale` vs gemma4's
    /// `layer_output_scale`); everything else reuses the `gemma4` backbone gate above.
    pub diffusion_gemma: bool,
    /// gemma4 MoE (26B-A4B): `true` for a plain `gemma4` arch that carries routed-expert tensors.
    /// Shares diffusion-gemma's dual-FFN wiring (`FfnW::DiffusionMoe`) — gate the FFN build with
    /// [`Config::dual_moe`], NOT `diffusion_gemma`, so both variants take it — but runs the standard
    /// autoregressive decode (no canvas/denoise). `false` for gemma4 dense (E2B/E4B).
    pub gemma4_moe: bool,
    /// diffusion-gemma: the canvas (denoise-target) length — `[prompt | canvas]` splits at
    /// `n_tokens - canvas_length`. `0` for every non-diffusion-gemma model.
    pub canvas_length: usize,
    /// diffusion-gemma: the vocab id used to pad an unfinished canvas block (`tokenizer.ggml.
    /// mask_token_id`). `0` for every other model.
    pub mask_token_id: u32,
    /// diffusion-gemma: the entropy-bound sampler's parameters (see
    /// `docs/models/diffusion-gemma.md`'s "Decode loop" section and `diffusion_generate_entropy_bound` in
    /// the reference `examples/diffusion/diffusion.cpp`). Parsed from `diffusion.eb_*` GGUF
    /// metadata with the reference's own fallbacks (`diffusion-cli.cpp`'s `meta_f`/`meta_i`
    /// defaults) when a key is absent. All zero/unused for every non-diffusion-gemma model.
    pub eb_max_steps: usize,
    pub eb_t_min: f32,
    pub eb_t_max: f32,
    pub eb_entropy_bound: f32,
    pub eb_stability_threshold: usize,
    pub eb_confidence_threshold: f32,
    /// Per-layer dims for the SWA (local) layers when they differ from the full (global) layers
    /// (gemma4). Equal to `head_dim` / `n_kv` / `rope_dim` for uniform-dim models.
    pub head_dim_swa: usize,
    pub n_kv_swa: usize,
    pub rope_dim_swa: usize,
    /// Final logit softcap (gemma2/gemma4): `logits = cap * tanh(logits / cap)`. `0` = no softcap.
    pub final_softcap: f32,
    /// Sliding-window attention size (gemma); `0` = full causal attention everywhere. SWA layers
    /// only attend to the last `swa_window` keys.
    pub swa_window: usize,
    /// SWA layer pattern (gemma): every `swa_pattern`-th layer uses FULL attention, the rest SWA.
    /// `0`/`1` = no pattern. llama.cpp `set_swa_pattern(p)`: layer `il` is full iff `(il+1) % p == 0`.
    pub swa_pattern: usize,
    /// RoPE base for the SWA (local) layers (gemma3 dual-rope): SWA layers use this, full layers use
    /// `rope_theta`. Defaults to 10000 (llama.cpp's `rope_freq_base_train_swa` default) when gemma's
    /// GGUF omits an explicit `rope.freq_base_swa`. Equal to `rope_theta` for non-SWA models.
    pub swa_rope_theta: f32,
    /// MoE config (qwen3moe): `Some` enables the routed-expert FFN. `None` = dense FFN.
    pub moe: Option<MoeConfig>,
    /// The model's trained/default maximum context length (`<arch>.context_length`). Used as the
    /// default KV-cache size when the caller doesn't request a custom context (overridable). Falls
    /// back to 8192 if the GGUF omits it. This is the FILE's value: a session never opens past
    /// [`Config::faithful_ctx_limit`], whichever way its context was asked for
    /// (`SeamModel::session_ctx`).
    pub n_ctx_train: usize,
    /// qwen35 (Qwen3.5/3.6 gated-DeltaNet hybrid): `true` only for `arch == "qwen35"`. Gates every
    /// field below plus the `MixerW::DeltaNet` mixer branch in `seam`'s layer loop — the same
    /// shared transformer skeleton every other architecture runs through.
    pub qwen35: bool,
    /// qwen35moe (Qwen3.6 MoE): `true` only for `arch == "qwen35moe"`, the routed-expert sibling
    /// of `qwen35` (which is `true` for it too). The MoE-only pieces of that skeleton key off it:
    /// `shexp_gated` is set alongside it at parse, and the speculative VERIFY path
    /// (`seam/runner/verify.rs`) runs MoE layers for this arch alone.
    pub qwen35_moe: bool,
    /// qwen3next (Qwen3-Next-80B-A3B): `true` only for `arch == "qwen3next"`. Hybrid 3:1
    /// grouped-head gated-DeltaNet (`ssm_ba`, `attn_qkv`+`attn_gate` or legacy `ssm_in`) and
    /// Q-gated full attention with partial NEOX RoPE, `post_attention_norm`, routed + gated
    /// shared MoE, and optional skipped inline NextN/MTP blocks.
    pub qwen3next: bool,
    /// qwen4exp (Qwen4 / Qwen3.8-Flash-Next): `true` only for `arch == "qwen4exp"`. Hybrid 3:1
    /// gated-DeltaNet (sigmoid gate) and QSA full attention, hyper-connections, routed + shared
    /// MoE, and optional PLE n-gram hash embeddings ([`Config::qwen4_ple`]).
    pub qwen4exp: bool,
    /// `qwen4exp` hyper-connection bottleneck width (`{arch}.hyper_connection.low_rank`). `0` for
    /// every other arch (`deepseek4` uses full-rank Sinkhorn HC).
    pub hc_low_rank: usize,
    /// `qwen4exp` QSA block-pooling ratio (`attention.compress_ratios`'s shared non-zero value),
    /// or `glm5-next` `attention.indexer.kpool`; `0` when k-pool pooling is inactive.
    pub indexer_kpool: usize,
    /// `glm5-next` / `hy_v4_flash` (`{arch}.attention.indexer.kpool_select_tail`, default `true`):
    /// unmask each token's incomplete trailing pool beside the selected pools in `Op::TopkMask`
    /// (`glm5-next`) or `IndexPoolSelect` (`hy_v4_flash`).
    pub indexer_kpool_select_tail: bool,
    /// `qwen4exp` per-layer n-gram hash embeddings (`{arch}.ple.*`), `None` when absent. Kept
    /// separate from [`Config::n_embd_per_layer`] so Gemma E2B's paths are never triggered.
    pub qwen4_ple: Option<Qwen4PleConfig>,
    /// qwen35: attention layers sit at `i` where `(i+1) % full_attn_interval == 0`; every other
    /// layer is gated-DeltaNet linear attention. `0` for every non-qwen35 model (never read).
    pub full_attn_interval: usize,
    /// qwen35 SSM (gated-DeltaNet) dims — see `docs/models/qwen35.md`. `0` for non-qwen35 models.
    pub ssm_d_conv: usize,
    pub ssm_d_state: usize,
    pub ssm_d_inner: usize,
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    /// Prism ML's `prism.hadamard` folded-weight contract (Bonsai 2), when the file carries one:
    /// which weights read a transformed input, and the transform. See `crate::hadamard`.
    pub(crate) hadamard: Option<crate::hadamard::PrismHadamard>,
    /// Sectioned RoPE (`rope.dimension_sections`, e.g. `[11,11,10,0]` or `[16,24,24,0]`). Parsed
    /// for `qwen35`/`qwen35moe`/`qwen4exp`/`qwen3vl`/`qwen3vlmoe`/`hy_v4_flash`/`bailingmoe3`/
    /// `dflash`/`qwen2vl`/`paddleocr`. On text-only prompts, the first three M-RoPE / IMROPE
    /// streams take the same 1-D position, so a rotation whose rotary pairs all land in those
    /// three collapses to standard NEOX RoPE; sections leaving a pair to the fourth stream (never
    /// rotated for text) are refused at load. `[0;4]` for models without sectioned RoPE.
    pub rope_sections: [u32; 4],
    /// Qwen3-VL dense, Qwen3-TTS, and Qwen3-VL MoE (`arch::QWEN3VL`, `arch::QWEN3TTS`, and
    /// `arch::QWEN3VLMOE`): Qwen3 / Qwen3-MoE decoder backbone with required IMROPE
    /// `rope.dimension_sections` and optional `n_deepstack_layers` (no-op on text-only prompts).
    /// `false` for every other arch.
    pub qwen3vl: bool,
    /// Qwen3-TTS (`arch::QWEN3TTS`): shares [`Config::qwen3vl`] and allows smaller codec
    /// `output.weight` heads (or tied `token_embd.weight` when `vocab >= 3072`).
    /// `false` for every other arch.
    pub qwen3tts: bool,
    /// `qwen3vl` / `qwen3vlmoe` (`{arch}.n_deepstack_layers`): number of leading decoder layers
    /// that receive deepstack vision feature injections when multimodal vision features are
    /// present; `0` when omitted or on non-deepstack models. No-op on text-only prompts.
    pub n_deepstack_layers: usize,
    /// qwen35 attention layers pack `q` and an output SIGMOID gate INTERLEAVED per head in
    /// `attn_q` (`[h0 q(hd) | h0 gate(hd) | h1 q | h1 gate | …]`, NOT two contiguous blocks) —
    /// the one real trap in `docs/models/qwen35.md`. `true` only for qwen35.
    pub attn_out_gate: bool,
    /// LFM2 / LFM2-MoE (`arch == "lfm2"` or `"lfm2moe"`): gated short-convolution layers
    /// ([`Config::is_shortconv_layer`]) interleaved with QK-normed NEOX-RoPE attention layers
    /// (optional uniform SWA on `lfm2` at global `rope_theta`, no `attn_gate`, no sandwich norms,
    /// final norm `token_embd_norm.weight`, plus `leading_dense_block_count` + routed MoE on
    /// `lfm2moe`). `false` for every other arch.
    pub lfm2: bool,
    /// LFM3 (`arch == "lfm3"`): gated short-convolution layers ([`Config::is_shortconv_layer`])
    /// interleaved with attention layers that carry QK-norm and a per-head sigmoid output gate
    /// (`attn_gate`), sandwich norms, and a per-layer sliding-window pattern
    /// ([`Config::swa_layers`]). `false` for every other arch.
    pub lfm3: bool,
    /// gpt-oss (`arch::GPT_OSS`): every layer's attention carries an output bias and a per-head
    /// sink, and every MoE bank and router a bias. `false` for every other arch.
    pub gpt_oss: bool,
    /// MiniMax M2 (`arch::MINIMAX_M2`): GQA with full-projection QK-norm, partial NEOX RoPE, and
    /// a routed-only MoE FFN with required `exp_probs_b.bias`. `false` for every other arch.
    pub minimax_m2: bool,
    /// MiniMax M3 (`arch::MINIMAX_M3`): GQA with per-head pre-RoPE QK-norm, partial NEOX RoPE,
    /// MiniMax Sparse Attention (MSA) on `is_msa_layer(il)` layers, leading dense + routed and
    /// ungated shared-expert MoE with `swigluoai` activation. `false` for every other arch.
    pub minimax_m3: bool,
    /// ByteDance Seed-OSS (`arch::SEED_OSS`): dense GQA with NEOX RoPE, `post_attention_norm` as
    /// the pre-FFN RMSNorm, SiLU FFN, and optional `output.weight`. `false` for every other arch.
    pub seed_oss: bool,
    /// Hunyuan Dense (`arch::HUNYUAN_DENSE`): GQA with post-RoPE per-head QK-norm, full-head
    /// NEOX RoPE, and SwiGLU dense FFN. `false` for every other arch.
    pub hunyuan_dense: bool,
    /// Hunyuan MoE (`arch::HUNYUAN_MOE`): GQA with post-RoPE per-head QK-norm, full-head NEOX
    /// RoPE, and softmax-gated MoE summed with an ungated shared SwiGLU FFN. `false` for every
    /// other arch.
    pub hunyuan_moe: bool,
    /// Hunyuan-VL / HunyuanOCR (`arch::HUNYUAN_VL`): GQA with post-RoPE per-head QK-norm,
    /// NEOX or M-RoPE `rope.dimension_sections`, optional `rope.scaling.alpha`, and SwiGLU dense
    /// FFN. `false` for every other arch.
    pub hunyuan_vl: bool,
    /// Tencent Hy3 / Hy-MT3 (`arch::HY_V3`): GQA with per-head pre-RoPE Q/K RMSNorm and NEOX RoPE,
    /// optional leading dense FFN blocks, routed MoE with default-sigmoid gating and optional
    /// `exp_probs_b` selection bias + ungated shared FFN, and skipped inline NextN blocks.
    /// `false` for every other arch.
    pub hy_v3: bool,
    /// Tencent Hy4 (`arch::HY_V4`): independent Hyper-Connections (`hc_mult`, `hc_eps`,
    /// `hc_magnitude`), absorbed gated MLA with `attn_sinks` and `attn_gate`, NORM RoPE, optional
    /// DSA lightning indexer (`indexer_types` full/shared), and dense lead + routed/shared MoE.
    /// `false` for every other arch.
    pub hy_v4: bool,
    /// Tencent Hy4-Flash / Hy4.1-Flash (`arch::HY_V4_FLASH`): hybrid SWA + pooled-sparse-indexer
    /// MLA, sandwich norms, iHC, optional LatentMoE projection, and optional Engram PLE modules.
    /// `false` for every other arch.
    pub hy_v4_flash: bool,
    /// `hy_v4_flash` (`{arch}.expert_latent_length`): bottleneck width of routed MoE experts
    /// (`ffn_routed_down`/`ffn_routed_up`); `0` when routed experts take full `n_embd`.
    pub expert_latent_length: usize,
    /// `hy_v4` (`{arch}.hyper_connection.magnitude`): post-mix gate multiplier for
    /// `Op::HyperConnectMixIndep`. `0.0` for every other arch.
    pub hc_magnitude: f32,
    /// Xiaomi MiMo-V2 (`arch::MIMO2`): alternating SWA/full GQA with partial NEOX RoPE, optional
    /// per-layer `attn_sinks`, `attention.value_scale`, optional fused `attn_qkv`, dense or
    /// sigmoid-routed MoE layers, and skipped trailing NextN blocks. `false` for every other arch.
    pub mimo2: bool,
    /// `mimo2`: attention output scale (`attention.value_scale` when present and neither 0 nor 1;
    /// `0.0` = disabled).
    pub attn_value_scale: f32,
    /// `mimo2`: per-layer flag indicating whether trunk layer `il` uses a dense FFN (when
    /// `ffn_gate_inp.weight` is absent) instead of the routed MoE FFN. Empty for every other arch.
    pub mimo2_dense_layers: Vec<bool>,
    /// StepFun Step-3.5-Flash (`arch::STEP35`): SWA pattern, per-layer query/KV head counts,
    /// per-layer partial NEOX RoPE, head-wise attention gate, post-SiLU SwiGLU clamps, leading
    /// dense layers, and sigmoid-default MoE with plain-summed shared expert. `false` for every
    /// other arch.
    pub step35: bool,
    /// `step35` per-layer MoE flags (`blk.{l}.ffn_gate_inp.weight` present). Empty for every
    /// other arch.
    pub moe_layers: Vec<bool>,
    /// NVIDIA Nemotron-H & Nemotron-3 (`arch::NEMOTRON_H` / `arch::NEMOTRON_H_MOE`): hybrid
    /// Mamba-2 + NoPE GQA + ungated ReLU² dense FFN / latent MoE.
    pub nemotron_h: bool,
    /// Per-trunk-layer role (`Mamba2`, `Attention`, or `Ffn`) for `nemotron_h` /
    /// `nemotron_h_moe`. Empty for every other arch.
    pub nemotron_layers: Vec<NemotronLayerRole>,
    /// Optional latent MoE projection width (`{arch}.moe_latent_size`, `nemotron_h_moe`);
    /// `0` means routed experts operate at full `n_embd`.
    pub moe_latent_size: usize,
    /// TII Falcon-H1 (`arch::FALCON_H1`): every trunk block runs parallel Mamba-2 SSM + NEOX-RoPE
    /// GQA attention sharing `attn_norm` and summed into the residual before `blk.{l}.ffn_norm`
    /// and a parallel SiLU FFN. `false` for every other arch.
    pub falcon_h1: bool,
    /// IBM Granite Hybrid (`arch::GRANITE_HYBRID`): sequential Mamba-2 + NORM-RoPE/NoPE GQA +
    /// dense/MoE FFN with Granite's four scale factors. `false` for every other arch.
    pub granite_hybrid: bool,
    /// Preferred Networks PLaMo-2 (`arch::PLAMO2`): sequential Mamba-2 (`ssm.group_count == 0`,
    /// `ssm_x` -> RMS-normed `B`/`C`/`dt`) + NEOX-RoPE GQA (per-head QK RMSNorm) + sandwich norms
    /// + fused `ffn_up.weight` (`[n_embd, 2*n_ff]`) SwiGLU FFN. `false` for every other arch.
    pub plamo2: bool,
    /// Cohere 2 (`arch::COHERE2` / `arch::COHERE2MOE`): parallel attention + FFN sharing
    /// `attn_norm` (no `ffn_norm`), SWA + NoPE layers (`swa_layers` / `rope_pattern`),
    /// `logit_scale` multiplier on output logits, and `0.5 * (moe + shexp)` averaging when
    /// `cohere2moe` carries a shared expert. `false` for every other arch.
    pub cohere2: bool,
    /// Ant Group / InclusionAI Ling 2.0 & Ring 2.0 (`arch::BAILINGMOE2`): GQA with fused
    /// `attn_qkv.weight`, per-head pre-RoPE QK-norm, NEOX RoPE, leading dense + routed MoE with
    /// optional `exp_probs_b.bias`, ungated shared expert, and skipped trailing NextN blocks.
    /// `false` for every other arch.
    pub bailingmoe2: bool,
    /// Ant Group / InclusionAI Ling 3.0 (`arch::BAILINGMOE3`): hybrid KDA recurrent layers
    /// (full-rank `ssm_f_a`/`ssm_g_a`, positive `ssm_a` + `kda.gate_lower_bound`) interleaved with
    /// NORM-RoPE absorbed MLA layers (optional `q_lora_rank`, head-wise `attn_gate`), dense lead +
    /// routed MoE (`exp_probs_b.bias`) + ungated shared expert, optional tied `output.weight`, and
    /// skipped trailing NextN blocks. `false` for every other arch.
    pub bailingmoe3: bool,
    /// RedNote dots.llm1 (`arch::DOTS1`): MHA (`head_count_kv == head_count`), per-head pre-RoPE
    /// QK-norm, full-head NEOX RoPE, leading dense + routed MoE with optional `exp_probs_b.bias`,
    /// and ungated shared expert. `false` for every other arch.
    pub dots1: bool,
    /// RedNote dots3note (`arch::DOTS3NOTE`): absorbed MLA with per-layer SWA MLA geometry
    /// (`kv_lora_rank_swa`, `key_length_mla_swa`, `value_length_mla_swa`) and DSA lightning
    /// indexer on full-attention layers (`f_norm_eps = 1e-6`), RMSNorm `attn_k_norm` on shared
    /// `k_pe` before NORM RoPE, head-wise sigmoid `attn_gate` (`Op::HeadGate`), required dense
    /// lead + routed MoE (`exp_probs_b.bias`) + ungated shared expert, optional tied
    /// `output.weight`, and skipped trailing NextN blocks. `false` for every other arch.
    pub dots3note: bool,
    /// OpenBMB MiniCPM5 MoE (`arch::MINICPM5_MOE`): GQA with NEOX RoPE (`permute_qk_neox`),
    /// elementwise sigmoid `attn_gate` before `attn_output`, required `leading_dense_block_count`
    /// and routed MoE (`exp_probs_b.bias`, `expert_weights_norm`/`scale`) + ungated shared expert.
    /// `false` for every other arch.
    pub minicpm5_moe: bool,
    /// Arcee AFMoE (`arch::AFMOE`): `sqrt(n_embd)` embedding scale, SWA + NoPE (`no_rope_step =
    /// 4`), pre-RoPE QK-norm, sandwich norms, elementwise sigmoid `attn_gate`, optional dense lead
    /// and routed MoE (`exp_probs_b.bias`) + ungated shared expert. `false` for every other arch.
    pub afmoe: bool,
    /// JetBrains Mellum (`arch::MELLUM`): GQA with per-head pre-RoPE QK-norm, full-head NEOX
    /// RoPE, optional SWA (`dense_first = false`, `rope.freq_base_swa`), routed MoE without
    /// `exp_probs_b.bias` or shared expert, required `output.weight`, and skipped trailing NextN
    /// blocks. `false` for every other arch.
    pub mellum: bool,
    /// Swiss AI Apertus (`arch::APERTUS`): GQA with per-head pre-RoPE QK-norm, full-head NEOX
    /// RoPE, optional `rope_freqs.weight`, fused or split QKV with optional Q/K/V and
    /// `attn_output` biases, ungated `Op::Xielu` FFN, and required `output.weight`. `false` for
    /// every other arch.
    pub apertus: bool,
    /// Nomic BERT family (`arch::NOMIC_BERT` and `arch::NOMIC_BERT_MOE`): bidirectional non-causal
    /// embedding encoder with `token_embd_norm`, optional `token_types.weight`, NEOX RoPE,
    /// post-attention and post-FFN LayerNorms (`attn_output_norm`, `layer_output_norm`), and no
    /// LM head. `false` for every other arch.
    pub nomic_bert: bool,
    /// Nomic BERT MoE (`arch::NOMIC_BERT_MOE`): interleaved ungated GELU dense FFN and ungated
    /// GELU softmax-routed MoE (`il % moe_every_n_layers == 1`). `false` for every other arch.
    pub nomic_bert_moe: bool,
    /// Gemma Embedding (`arch::GEMMA_EMBEDDING`): Gemma 3 bidirectional encoder with optional
    /// post-pooling `dense_2` / `dense_3` linear projection layers. `false` for every other arch.
    pub gemma_embedding: bool,
    /// Gemma Embedding 2 (`arch::GEMMA_EMBEDDING2`): Gemma 4 bidirectional encoder with per-layer
    /// model projection (without `per_layer_token_embd.weight`) and `output.weight` projection to
    /// `n_embd_out`. `false` for every other arch.
    pub gemma_embedding2: bool,
    /// Llama Embed (`arch::LLAMA_EMBED`): Llama-family embedding-only encoder (causal by default,
    /// or non-causal bidirectional when `{arch}.attention.causal = false`). `false` for every
    /// other arch.
    pub llama_embed: bool,
    /// Dream (`arch::DREAM`): bidirectional non-causal Qwen2-backbone text diffusion with shifted
    /// logits (`shift_logits = true`). `false` for every other arch.
    pub dream: bool,
    /// LLaDA (`arch::LLADA`): bidirectional non-causal Llama-backbone text diffusion with
    /// unshifted logits (`shift_logits = false`). `false` for every other arch.
    pub llada: bool,
    /// LLaDA-MoE (`arch::LLADA_MOE`): bidirectional non-causal MoE text diffusion with pre-RoPE
    /// QK-norm, NEOX RoPE, and softmax-gated routed experts (`norm_w = false`). `false` for every
    /// other arch.
    pub llada_moe: bool,
    /// EAGLE-3 (`arch::EAGLE3`): single-layer speculative drafter (`norm_before_residual`,
    /// `norm_before_fc`, 3 target layer taps fused via `fc.weight`, 2x width concatenated input
    /// projections, NORM RoPE, optional `d2t` draft vocab). `false` for every other arch.
    pub eagle3: bool,
    /// DFlash (`arch::DFLASH`): block-diffusion speculative drafter (`VARIANT_DFLASH` +
    /// `BACKBONE_BASE`, target layer taps fused via `fc.weight` + `enc.output_norm.weight`,
    /// bidirectional non-causal or SWA left-window noise-block attention, QK-norm + NEOX RoPE,
    /// optional shared KV / sinks / `d2t`). `false` for every other arch.
    pub dflash: bool,
    /// Gemma 4 Assistant (`arch::GEMMA4_ASSISTANT`): multi-token speculative drafter sharing the
    /// target KV cache (no own `attn_k`/`attn_v`/`attn_k_norm`), heterogeneous SWA/full Q-only
    /// layers, `nextn.pre_projection` / `nextn.post_projection`, sandwich norms, and
    /// `layer_output_scale`. `false` for every other arch.
    pub gemma4_assistant: bool,
    /// EAGLE-3 / DFlash target layer indices extracted from the target model (`{arch}.target_layers`).
    /// Empty for non-drafter arches.
    pub target_layers: Vec<u32>,
    /// EAGLE-3 target model hidden size (`eagle3.target_hidden_size`). `0` for other arches.
    pub target_hidden_size: usize,
    /// EAGLE-3 (`eagle3.norm_before_residual`): pass normalized `inp_g` into the attention
    /// residual instead of raw `inp_g`. `false` elsewhere.
    pub norm_before_residual: bool,
    /// EAGLE-3 (`eagle3.norm_before_fc`): apply `enc.output_norm.weight` before `fc.weight` in
    /// the encoder. `false` elsewhere.
    pub norm_before_fc: bool,
    /// Draft vocabulary size when the model carries a `d2t` mapping (`d2t.ne[0]`); `0` when no
    /// `d2t` remapping is used (output logits use `vocab` directly).
    pub draft_vocab: usize,
    /// Explicit LM-head output row count (`output.weight.ne[1]`) when smaller than `vocab`
    /// (`qwen3tts` / `qwen3vl` codec/aligner heads padded with leading `-inf`, or `moshi`
    /// truncated output padded with trailing `-inf`); `0` when `output.weight` covers the full
    /// `vocab` (or is tied).
    pub output_vocab: usize,
    /// DFlash noise block size (`dflash.block_size`), `0` when omitted or unused.
    pub dflash_block_size: usize,
    /// Text diffusion shifted-logit prediction (`diffusion.shift_logits`): `true` when position
    /// `i - 1`'s logits predict token `i` (`dream`), `false` when position `i` predicts token `i`
    /// (`llada`, `llada-moe`).
    pub shift_logits: bool,
    /// Declared or tokenizer-resolved mask token ID (`tokenizer.ggml.mask_token_id` or special
    /// mask token); `None` when undeclared on non-diffusion or unannotated synthetic models.
    pub mask_token: Option<u32>,
    /// `{arch}.embedding_length_out` (`0` = default `n_embd`). On `gemma-embedding2` this is
    /// the projected `output.weight` width; on `gemma4-assistant` it is the required target
    /// model `n_embd`; on other architectures (e.g. `deepseek4`), it sizes sequence-embedding
    /// outputs while leaving logits sized by `vocab` / `n_embd`.
    pub n_embd_out: usize,
    /// `gemma-embedding`: `{arch}.dense_2_feat_out` (`0` = no `dense_2.weight`).
    pub dense_2_feat_out: usize,
    /// `gemma-embedding`: `{arch}.dense_3_feat_in` (`0` = no `dense_3.weight`).
    pub dense_3_feat_in: usize,
    /// ModernBERT (`arch::MODERN_BERT`): non-causal bidirectional pre-norm LayerNorm encoder
    /// without norm biases, alternating global / symmetric-SWA NEOX RoPE attention, and fused
    /// gated FFN (`Op::GeluErf` by default). `false` for every other arch.
    pub modern_bert: bool,
    /// JinaBERT v2 (`arch::JINA_BERT_V2`): non-causal bidirectional ALiBi (NoPE) post-norm
    /// LayerNorm encoder with optional full-projection QK LayerNorm, `attn_norm_2`, and three
    /// GELU/GeGLU FFN shapes. `false` for every other arch.
    pub jina_bert_v2: bool,
    /// JinaBERT v3 (`arch::JINA_BERT_V3`): non-causal bidirectional NEOX RoPE post-norm
    /// LayerNorm encoder with ungated GELU FFN. `false` for every other arch.
    pub jina_bert_v3: bool,
    /// Qwen2-VL / Qwen2.5-VL (`arch::QWEN2VL`): Qwen2 text decoder with 3D M-RoPE sections.
    /// `false` for every other arch.
    pub qwen2vl: bool,
    /// PaddleOCR-VL (`arch::PADDLEOCR`): ERNIE-4.5-shaped text decoder with optional
    /// `attn_output.bias` and 3D M-RoPE sections (`permute_qk_neox = true`). `false` for every
    /// other arch.
    pub paddleocr: bool,
    /// DeepSeek-OCR / DeepSeek-OCR-2 (`arch::DEEPSEEK2_OCR`): DeepSeek2 dense-lead + MoE +
    /// ungated shared-expert decoder without MLA (`n_head_kv == n_head`, NEOX RoPE). `false` for
    /// every other arch.
    pub deepseek2_ocr: bool,
    /// Moshi (`arch::MOSHI`): full-duplex speech backbone with RMSNorm, NORM RoPE, all-layer
    /// sliding-window attention, SwiGLU FFN, and optional truncated `output.weight`. `false` for
    /// every other arch.
    pub moshi: bool,
    /// PocketTTS (`arch::POCKETTTS`): streaming TTS backbone with pre-norm mean-centered
    /// LayerNorm + learned biases, NORM RoPE, ungated GELU FFN, and `token_embd`-tied output.
    /// `false` for every other arch.
    pub pockettts: bool,
    /// Zonos3 TTS backbone (`arch::ZONOS3`): hybrid gated-DeltaNet + NORM-RoPE GQA attention,
    /// cross-layer residual attention (`attn_res_*`), leading dense SiLU blocks + LatentMoE with
    /// `SoftmaxWeight` gating, and `output` tied to `token_embd.weight`. `false` for every other
    /// arch.
    pub zonos3: bool,
    /// Per-trunk-layer recurrent (gated-DeltaNet) flags for `zonos3`. Empty for every other arch.
    pub zonos3_recr_layers: Vec<bool>,
    /// Kokoro (`arch::KOKORO`): PL-BERT / ALBERT phoneme encoder with bottleneck `n_embd_tok`
    /// token+position embeddings, `token_embd_norm` + `token_embd_proj`, weight-tied `blk.0.*`
    /// layers repeated `n_layer` times, NoPE bidirectional attention, post-norm LayerNorms, and
    /// ungated GELU FFN. `false` for every other arch.
    pub kokoro: bool,
    /// `kokoro`: token/position embedding width from `position_embd.ne[0]` (`<= n_embd`); `0` for
    /// every other arch.
    pub n_embd_tok: usize,
    /// Maximum ALiBi head slope bias (`8.0` for `jina-bert-v2`, `0.0` elsewhere).
    pub max_alibi_bias: f32,
    /// Non-causal bidirectional attention (`!attention.causal`): full sequence runs in one pass
    /// with `AttnMask::Canvas { lo: 0 }` (or `AttnMask::BidirectionalSwa` / `BidirectionalAlibi`)
    /// and no causal chunking / KV prefix reuse.
    pub non_causal: bool,
    /// Vocabulary token-type count (`tokenizer.ggml.token_type_count`), required > 0 on
    /// `nomic-bert` / `nomic-bert-moe`.
    pub n_token_types: usize,
    /// `nomic-bert-moe`: `{arch}.moe_every_n_layers` (`0` = all dense; `> 0` = layer `il` is MoE
    /// iff `il % moe_every_n_layers == 1`).
    pub moe_every_n_layers: usize,
    /// Per-layer `xielu.alpha_n`, `xielu.alpha_p`, `xielu.beta`, `xielu.eps` parameters for
    /// `arch::APERTUS` (`n_layer` entries each when `apertus` is true, empty otherwise).
    pub xielu_alpha_n: Vec<f32>,
    pub xielu_alpha_p: Vec<f32>,
    pub xielu_beta: Vec<f32>,
    pub xielu_eps: Vec<f32>,
    /// Whether `attn_norm` and `output_norm` run mean-centered `Op::LayerNorm` with zero bias
    /// (`eps = norm_eps`) instead of `Op::RmsNorm` (`eps = rms_eps`). Set for `cohere2` and for
    /// `cohere2moe` when `attention.layer_norm_rms_epsilon` is absent or `0.0`.
    pub layer_norm: bool,
    /// `granitehybrid` / `plamo2`: which trunk layers are Mamba-2 recurrent layers
    /// (`attention.head_count_kv[il] == 0`). Empty for every other arch.
    pub mamba2_layers: Vec<bool>,
    /// `granitehybrid`: `true` when `rope.scaling.finetuned = false` disables RoPE across all
    /// attention layers (`granite-hybrid.cpp`). `false` by default (RoPE enabled).
    pub granite_nope: bool,
    /// Granite `embedding_scale` (`0.0` = unscaled = `1.0`).
    pub embedding_scale: f32,
    /// Granite `residual_scale` (`0.0` = unscaled).
    pub residual_scale: f32,
    /// Granite `attention.scale` (`0.0` = default `1 / sqrt(head_dim)`).
    pub attention_scale: f32,
    /// Output `logit_scale` (`0.0` = unscaled; Granite divides logits by `logit_scale`, while
    /// `cohere2` / `cohere2moe` multiply logits by `logit_scale`).
    pub logit_scale: f32,
    /// LFM3: which layers are short-convolution layers (`attention.head_count_kv[il] == 0`, as
    /// `lfm3.cpp::load_arch_hparams` decides). Empty for every other arch.
    pub shortconv_layers: Vec<bool>,
    /// LFM3: the short convolution's kernel width (`shortconv.l_cache`); its rolling history holds
    /// one fewer row. `0` for every other arch.
    pub shortconv_l_cache: usize,
    /// LFM3: the per-layer sliding-window flags (`attention.sliding_window_pattern`, read as an
    /// array the way `lfm3.cpp` reads it), which [`Config::is_swa_layer`] answers from when it is
    /// non-empty. Empty for every other arch, whose window layers follow `swa_pattern`.
    pub swa_layers: Vec<bool>,
    /// The file carries a post-mixer and a post-FFN RMSNorm on every layer (`post_attention_norm`,
    /// `post_ffw_norm`), applied to the sublayer output before its residual add: every gemma, and
    /// an LFM3 file that ships them.
    pub sandwich_norm: bool,
    /// MTP/NextN (Qwen3.5/3.6, issue #33 — see `docs/models/mtp.md`): the number of extra decoder blocks
    /// `{arch}.block_count` includes BEYOND the trunk (`{arch}.nextn_predict_layers`). `n_layer`
    /// above is already the TRUNK count (`block_count - n_layer_nextn`) — every existing field/
    /// helper on this `Config` keeps working unmodified. `0` for every model without an MTP head
    /// (which is every arch except qwen35 today). The MTP head layer itself sits at GGUF index
    /// `blk.{n_layer}`; the head weights load separately (see `crate::mtp`).
    pub n_layer_nextn: usize,
    /// Raw tensor byte size of the MTP head's device-side embedding table (`build_embed_chain_buf`,
    /// preferring `blk.{n_layer}.nextn.embed_tokens.weight` and falling back to `token_embd.weight`)
    /// when this is a dense qwen35 MTP model whose embedding table qualifies for on-device
    /// `Op::EmbedGather`. `0` otherwise. Counted in `kv_bytes_estimate_fmt` so VRAM-fit budgets
    /// include the head's device embedding copy.
    pub mtp_embed_chain_bytes: usize,
    /// qwen35moe (Qwen3.6 MoE) shared-expert FFN inner width (`expert_shared_feed_forward_length`)
    /// — a Qwen2-MoE-style DENSE SwiGLU branch run on the same per-layer input as the routed MoE
    /// bank, gated by a per-token sigmoid (`ffn_gate_inp_shexp`) and summed with the routed
    /// output (see `FfnW::Moe`'s `shexp` field in `seam::weights` and its graph wiring in
    /// `seam::runner`). `0` = no shared expert — every non-qwen35moe model, and any qwen35moe
    /// model without `ffn_*_shexp` tensors.
    pub shexp_ff: usize,
    /// llama4 (Scout etc.): `true` only for `arch == "llama4"`. Gates every field below plus the
    /// per-layer NoPE / weightless-L2-norm attention wiring and the sigmoid-gated MoE in `seam`.
    pub llama4: bool,
    /// `interleave_moe_layer_step` (llama4, ernie4_5-moe): a MoE layer must satisfy
    /// `(il+1) % step == 0` (`step == 1` on Scout and ERNIE 4.5 21B-A3B → every layer). Other
    /// layers are dense FFN. `0` for every other model (no step condition; see
    /// [`Config::is_moe_layer`]).
    pub moe_interleave_step: usize,
    /// The NoPE layer step: layer `il` SKIPS rope iff `(il+1) % step == 0`. llama4 iRoPE's
    /// `no_rope_layer_step` (4 on Scout — pattern "3 local-rope, 1 global-NoPE"), where the NoPE
    /// layers are also global attention, and smollm3's `SMOLLM3_NO_ROPE_STEP`, where skipping rope
    /// is the only difference. `0` = every layer uses rope (every other model, and a llama4
    /// checkpoint with `attention.sliding_window==0`).
    pub no_rope_step: usize,
    /// See [`Config::faithful_ctx_limit`], which reads it.
    pub ctx_limit: Option<usize>,
    /// llama.cpp's attention temperature on a `deepseek2` (Mistral-Large-3) or `mistral3`
    /// (Ministral 3) file: `attention.temperature_scale`, the reference's `f_attn_temp_scale`.
    /// Every layer's query at position `p` is multiplied by
    /// `ln(floor(p / attn_temp_floor_scale) + 1) * scale + 1` (`llm_graph_input_attn_temp`, with
    /// the offset of 0 both builders use), which the runner emits as `Op::AttnTemp`. `0.0` is the
    /// reference's "off" and every other model's value.
    pub attn_temp_scale: f32,
    /// The reference's `n_attn_temp_floor_scale`: `attention.temperature_length` on `deepseek2`,
    /// the original context on `mistral3` (`rope.scaling.original_context_length`, else the
    /// context length). Nonzero whenever [`Config::attn_temp_scale`] is, `0` otherwise.
    pub attn_temp_floor_scale: u32,
    /// llama4 `Llama4TextL2Norm`: a WEIGHTLESS per-head RMS/L2-norm applied to Q and K AFTER rope,
    /// on the rope (non-NoPE) layers only. `use_kq_norm = n_expert != 128` in the reference (`true`
    /// for Scout 16E). `false` for every non-llama4 model.
    pub kq_l2norm: bool,
    /// Whether the MoE shared expert is GATED by a per-token sigmoid (qwen35moe, Qwen2-MoE style)
    /// or summed in PLAIN (llama4). Only meaningful when `shexp_ff > 0`. `false` for llama4.
    pub shexp_gated: bool,
    /// BitNet SubLN: `true` only for `arch::is_bitnet` architectures. Loads two extra per-layer
    /// RMSNorm weights (`attn_sub_norm` `[n_embd]`, `ffn_sub_norm` `[n_ff]`) and inserts them in the
    /// seam's block graph — `attn_sub_norm` on the concatenated-heads attention output BEFORE the
    /// o-projection (`wo`), and `ffn_sub_norm` on the FFN intermediate BEFORE `ffn_down`. Confirmed
    /// against llama.cpp's `build_bitnet` (`src/models/bitnet.cpp`). `false` for every other arch
    /// (their block graphs stay byte-identical).
    pub sub_norm: bool,
    /// DeepSeek V1 (and later): `true` only for `arch == "deepseek"`. Gates the MoE with
    /// no-renormalization softmax gating, threshold-mode `is_moe_layer`, and an ungated
    /// shared expert (summed in plain, like llama4). See docs/models/deepseek.md § Stage 1.
    pub deepseek: bool,
    /// DeepSeek V1/V2/V3.2 and ernie4_5-moe (`leading_dense_block_count`): the first
    /// `n_layer_dense_lead` layers use a DENSE FFN; the rest are MoE where the interleave step
    /// allows (see [`Config::is_moe_layer`]), unless the model has no MoE (`Config::moe` is
    /// `None`), in which case every layer is dense regardless. `0` for every other model.
    pub n_layer_dense_lead: usize,
    /// The arch's reference loads `blk.N.exp_probs_b.bias` (the MoE router's selection bias) as
    /// OPTIONAL on each MoE layer and applies it where present: deepseek2 (whose pre-V3 files have
    /// none) and ernie4_5-moe. deepseek4 requires it per layer and is handled on its own; every
    /// other arch's reference never loads it.
    pub optional_router_bias: bool,
    /// DeepSeek V2+: `true` for `arch == "deepseek2"`, `arch == "deepseek32"` (V3.2 is the same
    /// skeleton plus an indexer — see [`Config::deepseek32`]) and `arch == "mistral4"` (Mistral
    /// Small 4's class subclasses `llama_model_deepseek2` and reuses its loaders and graph).
    /// Gates MLA attention (absorbed form with asymmetric K/V dims + single K row), YaRN rope
    /// scaling, and group-limited MoE routing with router bias correction. See
    /// docs/models/deepseek.md § Stage 2.
    pub deepseek2: bool,
    /// `true` only for `arch == "deepseek2"` itself: `llama_model_deepseek2::get_yarn_attn_factor`
    /// applies its `mscale = mscale_all_dim` cancellation only when the arch string equals
    /// `LLM_ARCH_DEEPSEEK2`; `deepseek32` and `mistral4` use the generic ratio. `false` from
    /// `Default`.
    pub(crate) deepseek2_arch: bool,
    /// The routed layers whose file ships the gate and up experts as one `ffn_gate_up_exps` bank
    /// (`[n_embd, 2*n_ff_exp, n_expert]`, gate rows first) instead of the `ffn_gate_exps` /
    /// `ffn_up_exps` pair. llama.cpp's `deepseek2` loader tries the fused bank first, per layer;
    /// its Mistral Small 4 converter writes it. Only filled for `deepseek2` and `mistral4`
    /// (`deepseek32`'s loader takes the pair alone); the dual-FFN archs always fuse and are
    /// covered by [`Config::dual_moe`] instead.
    pub(crate) fused_exps_layers: std::collections::BTreeSet<usize>,
    /// DeepSeek V3.2: `true` only for `arch == "deepseek32"`, which also sets
    /// [`Config::deepseek2`] (every MLA/KV/MoE gate is shared verbatim). This flag alone gates what
    /// V3.2 adds: the three `indexer_*` hyperparameters below, the per-layer lightning-indexer
    /// tensors the loader consumes, and the keys the reference reads UNCONDITIONALLY where
    /// `deepseek2` tolerates their absence (`attention.q_lora_rank`, `expert_gating_func`) plus its
    /// refusal of a non-MLA file. See docs/models/deepseek.md § Stage 3.
    pub deepseek32: bool,
    /// Z.ai GLM-5 / GLM-5.2 (`arch == "glm-dsa"`): also sets [`Config::deepseek2`] for the shared
    /// absorbed MLA + MoE machinery, and uses the DSA lightning indexer with NORM RoPE
    /// (`neox = false`), `f_norm_eps = 0.0`, default-sigmoid MoE gating, and per-layer
    /// `attention.indexer.types` ([`Config::indexer_types`]).
    pub glm_dsa: bool,
    /// Mistral Large 4 (`arch == "mistral-large4"`): also sets [`Config::deepseek2`] for the
    /// shared absorbed MLA + MoE machinery, and adds SSMax on attention Q and indexer Q,
    /// LayerNorm indexer Q with `attention.layer_norm_epsilon`, NORM RoPE on the indexer,
    /// per-layer `attention.rope_pattern` (`NoPE` layers zero-pad the rope tail), cross-layer
    /// `attention.kv_source_map`, `attention.indexer.types`, required `rope_freqs.weight`, raw
    /// `yarn_log_multiplier`, plain `1/sqrt(key_length_mla)` score scale, and
    /// `final_logit_softcapping`.
    pub mistral_large4: bool,
    /// Per-trunk-layer DSA indexer flags (`{arch}.attention.indexer.types`): `true` = full
    /// lightning indexer (computes and caches keys and updates the top-k mask); `false` = shared
    /// indexer layer reusing the previous full layer's selected mask. Populated for `glm-dsa`,
    /// `mistral-large4`, and `hy_v4` (when `indexer_top_k > 0`), and for `minimax-m3` (`true` =
    /// MSA sparse attention, `false` = dense GQA); empty elsewhere.
    pub indexer_types: Vec<bool>,
    /// `minimax-m3` MSA block size (`attention.indexer.block_size`). `0` for every other arch.
    pub indexer_block_size: usize,
    /// `minimax-m3` MSA local forced block count (`attention.indexer.local_blocks`). `0` for every
    /// other arch.
    pub indexer_local_blocks: usize,
    /// Per-trunk-layer RoPE flags (`{arch}.attention.rope_pattern`): `true` = RoPE active,
    /// `false` = NoPE. Empty outside `mistral-large4`.
    pub rope_pattern: Vec<bool>,
    /// Per-trunk-layer MLA KV source index (`{arch}.attention.kv_source_map`): `kv_source_map[il]
    /// == il` when layer `il` owns its MLA cache, else `< il` pointing to an earlier own-KV
    /// layer. Empty outside `mistral-large4`.
    pub kv_source_map: Vec<usize>,
    /// Moonshot Kimi-Linear (`arch == "kimi-linear"`): hybrid Kimi Delta Attention (KDA) recurrent
    /// layers ([`Config::is_kda_layer`]) interleaved with unroped absorbed MLA layers, leading
    /// dense SiLU blocks, and routed MoE + ungated shared expert. `false` for every other arch.
    pub kimi_linear: bool,
    /// Z.ai GLM-5.3-Flash / GLM-5.4 (`arch == "glm5-next"`): hybrid KDA recurrent layers
    /// interleaved with nope-only absorbed MLA layers carrying a pooled-key DSA indexer (`kpool`),
    /// 4-stream Sinkhorn mHC with mean head collapse, clamped SwiGLU, sigmoid MoE + ungated shared
    /// expert, and skipped NextN blocks. `false` for every other arch.
    pub glm5_next: bool,
    /// Moonshot Kimi-K3 / Kimi-K3.1 Pro (`kimi-k3` / `kimi-k31`): hybrid KDA + NoPE MLA (optional
    /// Q-LoRA and `attn_gate`), cross-layer residual attention (`attn_res_block_size`), LatentMoE,
    /// and `situ` activation.
    pub kimi_k3: bool,
    /// Moonshot Kimi-K3.1 Pro (`kimi-k31`): adds unroped DSA lightning indexer on full MLA layers
    /// (`attention.indexer.*`, `attention.indexer.types`).
    pub kimi_k31: bool,
    /// Optional KDA decay lower bound (`{arch}.kda.gate_lower_bound`), used when `glm5-next` or
    /// `kimi-k3` clamps `g1 = lb * sigmoid(-a * (f_b(f_a(x)) + dt_bias))`.
    pub kda_gate_lower_bound: Option<f32>,
    /// Cross-layer residual attention checkpoint interval (`{arch}.attn_res.block_size`). `0` = off.
    pub attn_res_block_size: usize,
    /// `situ` gate tanh saturation scale (`{arch}.activation.situ_beta`).
    pub situ_beta: f32,
    /// `situ` up-branch tanh saturation scale (`{arch}.activation.situ_linear_beta`; `<= 0` = linear).
    pub situ_linear_beta: f32,
    /// KDA per-head dimension (`{arch}.kda.head_dim`). `0` for every non-KDA model.
    pub kda_head_dim: usize,
    /// Per-trunk-layer KDA flags (`true` = KDA recurrent layer, `false` = MLA attention layer).
    /// Empty for every non-KDA model.
    pub kda_layers: Vec<bool>,
    /// DeepSeek V4: `true` only for `arch == "deepseek4"`, and it sets NEITHER [`Config::deepseek2`]
    /// nor [`Config::deepseek32`] — V4 is not MLA (no `kv_lora_rank`, no `wk_b`/`wv_b`), so every
    /// gate those two drive is wrong for it. What V4 shares with the family is the MoE block, the
    /// shared expert, the Q-LoRA projection, the norms and the generic rope/embedding plumbing;
    /// everything else is new and lives on the `deepseek4`-only fields below. See
    /// docs/models/deepseek-v4.md § "What V4 changes".
    ///
    /// **Every V4 layer is sliding-window** — `deepseek4.cpp::load_arch_hparams` ends with
    /// `set_swa_pattern(0)`, which marks every layer SWA rather than interleaving. [`Config::
    /// is_swa_layer`] special-cases this arch for that reason: `swa_pattern` encodes "every p-th
    /// layer is FULL", and V4 has no full layers to point at.
    ///
    /// `seam::runner::generate_dense_backend` emits every tier; the compressed ones (ratio 4 and
    /// 128) on the CPU backend only.
    pub deepseek4: bool,
    /// DeepSeek V4.1 (`arch == "deepseek41"`): single-pass mHC without `output_hc_*`, shared
    /// KV/indexer source layers, optional two-stage candidate-block selection, and optional
    /// Engram PLE n-gram hash modules (`llama.cpp/src/models/deepseek41.cpp`).
    pub deepseek41: bool,
    /// DeepSeek V4.1: for each compressed layer `il`, which layer computes and stores its KV
    /// compressed cache (`None` when `compress_ratio == 0`). Empty for other arches.
    pub dsv41_kv_src: Vec<Option<usize>>,
    /// DeepSeek V4.1: for each compressed layer `il`, which layer computes its lightning-indexer
    /// top-k selection (`None` when `compress_ratio == 0`). Empty for other arches.
    pub dsv41_topk_src: Vec<Option<usize>>,
    /// DeepSeek V4.1: optional candidate-block selection source layer (`candidate_source_layer >= 0`).
    pub dsv41_cand_src: Option<usize>,
    /// DeepSeek V4.1: number of top candidate blocks kept (`candidate_top_k_blocks`).
    pub dsv41_cand_topk_blocks: usize,
    /// DeepSeek V4.1: block size for candidate pooling (`candidate_block_size`).
    pub dsv41_cand_block_size: usize,
    /// DeepSeek V4.1 Engram PLE n-gram hash embedding config (`None` when `ple.layers` absent/empty).
    pub dsv41_engram: Option<Dsv41EngramConfig>,
    /// DeepSeek V4 (`{arch}.attention.compress_ratios`): the per-layer compression ratio, and the
    /// MASTER per-layer switch — which caches a layer keeps and which tensors it carries both hang
    /// off it. Only `{0, 4, 128}` are accepted (`deepseek4.cpp::load_arch_tensors` throws on
    /// anything else): `0` is a pure sliding-window layer with no compressor at all, `4` adds the
    /// CSA compressor plus the lightning indexer, `128` adds the HCA compressor alone. Read through
    /// [`Config::layer_compress_ratio`], which is the accessor every consumer should use. Empty for
    /// every non-`deepseek4` model.
    pub compress_ratios: Vec<usize>,
    /// DeepSeek V4 (`{arch}.swiglu_clamp_exp`): per-layer clamp on the routed experts' SwiGLU. The
    /// GGUF may carry ONE value (broadcast to every layer) or a full array, which is why this is a
    /// `Vec` even for a uniform model — same shape as [`Config::n_ff_layers`]. Empty for every
    /// non-`deepseek4` model. **V4 clamps the gate PRE-SiLU** where every other arch clamps
    /// post-SiLU; the graph carries that difference.
    pub swiglu_clamp_exp: Vec<f32>,
    /// DeepSeek V4 (`{arch}.swiglu_clamp_shexp`): the same clamp for the SHARED expert. The
    /// reference falls back to [`Config::swiglu_clamp_exp`] when the key is absent, so these two are
    /// equal on a GGUF that declares only the routed one. Empty for every non-`deepseek4` model.
    pub swiglu_clamp_shexp: Vec<f32>,
    /// DeepSeek V4 (`{arch}.hash_layer_count`): the first this-many layers are HASH-routed — they
    /// carry a `ffn_gate_tid2eid` token-id→expert-id table INSTEAD of the `exp_probs_b` router bias
    /// every later layer carries. `0` for every non-`deepseek4` model.
    pub hash_layer_count: usize,
    /// DeepSeek V4 (`{arch}.attention.output_group_count`): how many groups the low-rank output
    /// projection splits the concatenated heads into (`wo_a` is
    /// `[n_head * head_dim / this, o_lora_rank * this]`). `0` for every non-`deepseek4` model.
    pub o_group_count: usize,
    /// DeepSeek V4 (`{arch}.attention.output_lora_rank`): the rank of that output projection's
    /// bottleneck, per group. `0` for every non-`deepseek4` model.
    pub o_lora_rank: usize,
    /// DeepSeek V4 (`{arch}.attention.compress_rope_freq_base`): the rope base the COMPRESSED
    /// (ratio 4 / 128) layers use, with YaRN. Ratio-0 layers use plain unscaled rope at
    /// [`Config::rope_theta`]. `0.0` for every non-`deepseek4` model.
    pub compress_rope_theta: f32,
    /// DeepSeek V4 (`{arch}.hyper_connection.count`): how many parallel residual streams the
    /// hyper-connection block carries. Every per-layer `hc_*` tensor and the model-level
    /// `output_hc_*` triple are shaped by it. `0` for every non-`deepseek4` model.
    pub hc_mult: usize,
    /// DeepSeek V4 (`{arch}.hyper_connection.sinkhorn_iterations`): how many Sinkhorn normalisation
    /// rounds make the stream-mixing matrix approximately doubly stochastic. `0` for every
    /// non-`deepseek4` model.
    pub hc_sinkhorn_iters: usize,
    /// DeepSeek V4 (`{arch}.hyper_connection.epsilon`): the epsilon added inside that Sinkhorn
    /// normalisation. `0.0` for every non-`deepseek4` model.
    pub hc_eps: f32,
    /// DeepSeek lightning indexer: number of indexer QUERY heads
    /// (`{arch}.attention.indexer.head_count`). One KEY head is shared by all of them (MQA) on V3.2;
    /// on V4 the keys come from the compressor instead. `0` for every model that is neither
    /// `deepseek32` nor `deepseek4`.
    pub indexer_n_head: usize,
    /// DeepSeek lightning indexer: per-head key/query width
    /// (`{arch}.attention.indexer.key_length`), the width of V3.2's `indexer.k_norm` and of one
    /// indexer KV-cache row. `0` for every model that is neither `deepseek32` nor `deepseek4`.
    pub indexer_head_size: usize,
    /// DeepSeek lightning indexer: how many keys the indexer's top-k keeps for the real attention
    /// (`{arch}.attention.indexer.top_k`). V4 counts COMPRESSED BLOCKS here, not tokens, because its
    /// indexer keys come from the compressor. `0` for every model that is neither `deepseek32` nor
    /// `deepseek4`.
    pub indexer_top_k: usize,
    /// llama.cpp's `hparams.f_norm_eps` — the epsilon of a non-RMS LayerNorm, DISTINCT from
    /// [`Config::rms_eps`] (`f_norm_rms_eps`, read from the GGUF). Used by lightning-indexer
    /// `k_norm` (`deepseek32`, `mistral-large4`, etc.) and by `cohere2` / `cohere2moe` when
    /// [`Config::layer_norm`] is active. `0.0` for every other arch — none of them emits
    /// `Op::LayerNorm` at all.
    pub norm_eps: f32,
    /// DeepSeek V2+ MLA: Q LoRA rank (wq_a output dim, q_a_norm dim, wq_b input dim). `0` when the
    /// "lite" variant carries a direct `wq` instead.
    pub q_lora_rank: usize,
    /// DeepSeek V2+ MLA: KV LoRA rank (wkv_a_mqa latent dim, attn_kv_a_norm dim, wk_b/wv_b dim-0).
    pub kv_lora_rank: usize,
    /// `dots3note` SWA MLA: `attention.kv_lora_rank_swa` (`0` when uniform across layers).
    pub kv_lora_rank_swa: usize,
    /// DeepSeek V2+ MLA: RoPE dimension on Q and K (q_pe/k_pe width = rope.dimension_count).
    pub qk_rope_dim: usize,
    /// DeepSeek V2+ MLA: the `attention.key_length_mla` GGUF key verbatim — llama.cpp's
    /// `n_embd_head_k_mla`, the FULL per-head key width (192 on V2-Lite), which is also what
    /// [`Config::head_dim`] carries for these models.
    ///
    /// NOT the cached-row width: that is `kv_lora_rank + qk_rope_dim` (576 on V2-Lite), which
    /// `seam::kv_row_elems` and `seam::runner`'s MLA arm each derive from those two fields. Nothing
    /// reads this field today.
    pub key_length: usize,
    /// DeepSeek V2+ MLA: llama.cpp's `n_embd_head_qk_nope` — the per-head NOPE (non-rotary) width
    /// of Q and of `wk_b`'s dim-0, 128 for V2-Lite and V3. Derived as
    /// `attention.key_length_mla - rope.dimension_count`, matching `src/models/deepseek2.cpp`.
    /// Despite the name this is NOT llama.cpp's `n_embd_head_k_mla` (the FULL per-head key width,
    /// 192 for V2-Lite, which is the `attention.key_length_mla` key itself). `0` for
    /// non-DeepSeek2 models.
    pub head_k_mla: usize,
    /// DeepSeek V2+ MLA: per-head V output dim (128 for V2-Lite and V3) — llama.cpp's
    /// `n_embd_head_v_mla`, which is the `attention.value_length_mla` GGUF key used as-is
    /// (`llama_hparams::n_embd_head_v_mla`). `0` for non-DeepSeek2 models.
    pub v_head_dim: usize,
    /// `dots3note` SWA MLA: per-head NOPE width (`attention.key_length_mla_swa -
    /// rope.dimension_count`), `0` when uniform across layers.
    pub head_k_mla_swa: usize,
    /// `dots3note` SWA MLA: per-head V output width (`attention.value_length_mla_swa`), `0` when
    /// uniform across layers.
    pub v_head_dim_swa: usize,
    /// DeepSeek V2+ MoE: gating function enum (1=softmax, 2=sigmoid, 3=softmax-on-weights,
    /// 4=sqrt-softplus). Parsed from `expert_gating_func`, mapped to `MoeConfig::gating` — 3 has
    /// no `MoeGating` and is REFUSED at load rather than approximated by 1.
    /// `0` (the key absent, softmax by llama.cpp's compatibility rule) for non-DeepSeek2 models
    /// (and V1, which hardcodes softmax).
    pub expert_gating_func: u8,
    /// DeepSeek V2+ MoE: group-limited routing — number of expert groups. `0` = no grouping.
    pub n_expert_groups: usize,
    /// DeepSeek V2+ MoE: number of groups selected per routing decision.
    pub n_expert_groups_used: usize,
    /// DeepSeek V2+ YaRN: the `rope.scaling.yarn_log_multiplier` divided by 0.1 on load (the
    /// converter writes `0.1 * mscale_all_dim`; the loader divides it back). `0.0` = no YaRN.
    /// A `mistral3` file's is taken as written, and divides the YaRN magnitude
    /// (`Yarn::magnitude`).
    pub rope_yarn_log_mul: f32,
    /// YaRN: `rope.scaling.type == "yarn"` (the GGUF declares it) on an arch that applies it —
    /// DeepSeek V2+ and the generic archs of `Yarn::declared` (qwen2, qwen3, qwen3moe, gpt-oss,
    /// mistral3) — or the
    /// run-time YaRN of `rope.scaling = yarn` ([`Config::from_gguf_with_rope`]), which also takes
    /// smollm3 and sets every YaRN field below as a declaring file would. Gates the
    /// per-dimension frequency ramp (`freq_scale` interpolation) applied to the rope divisors and
    /// the magnitude that goes with it: DeepSeek's constant mscale² attention boost — see
    /// `docs/models/deepseek.md` § YaRN — and [`Config::yarn_score_gain`] elsewhere.
    /// llama.cpp activates the full ramp whenever this flag is set (`yarn_ext_factor = 1.0` in
    /// `llama-context.cpp`) unless the file sets `rope.scaling.yarn_ext_factor`
    /// ([`Config::rope_yarn_ext_factor`]), regardless of the current context length.
    ///
    /// Also read for `deepseek4`, where it gates the same ramp on the COMPRESSED layers' ropes
    /// only ([`Config::dsv4_compressed_rope_divisors`]); V4 has no MLA score boost.
    pub rope_scaling_yarn: bool,
    /// YaRN: `rope.scaling.factor` — the long-context interpolate factor (40 for
    /// DeepSeek V2-Lite). `1.0` when the GGUF omits it. The per-pair divisor is
    /// `freq_scale = 1/factor` ramped toward 1.0 below `corr_dim` (see `docs/models/deepseek.md`).
    ///
    /// On `deepseek4` it is also the uniform divisor of a `"linear"` file, and it
    /// is forced to `1.0` when the file declares `rope.scaling.type = "none"`.
    pub rope_scaling_factor: f32,
    /// YaRN: `rope.scaling.original_context_length` — the context the model was
    /// TRAINED at, the `n_ctx_orig` of the corr_dim ramp (4096 for DeepSeek V2-Lite). Defaults to
    /// `context_length` when the GGUF omits it (llama.cpp's `n_ctx_orig_yarn` fallback). NOT
    /// `n_ctx_train`: this GGUF sets `context_length = 163840` while the yarn ramp must use 4096.
    /// Read for `deepseek4` too.
    pub rope_scaling_orig_ctx: usize,
    /// YaRN: `rope.scaling.attn_factor` — llama.cpp's `hparams.rope_attn_factor`,
    /// folded into `cparams.yarn_attn_factor` (`llama-context.cpp`) BEFORE the deepseek2 builder
    /// recovers `attn_factor_org` from it, so it lands inside the squared mscale of the MLA score
    /// scale; on the generic archs it multiplies `Yarn::magnitude`. `1.0` (llama.cpp's default)
    /// when the GGUF omits it. Always `1.0` on `deepseek4`, whose ropes take
    /// `dsv4_rope_attn_factor` in place of `cparams.yarn_attn_factor`.
    pub rope_attn_factor: f32,
    /// YaRN: the ramp's high-frequency corner, the `beta_fast` of
    /// `ggml_rope_yarn_corr_dims`'s START dim. `rope.scaling.yarn_beta_fast` on the generic archs
    /// and the `deepseek2` family, else `YARN_BETA_FAST`.
    pub rope_yarn_beta_fast: f32,
    /// YaRN: the ramp's low-frequency corner, the `beta_slow` of
    /// `ggml_rope_yarn_corr_dims`'s END dim. `rope.scaling.yarn_beta_slow` on the generic archs
    /// and the `deepseek2` family, else `YARN_BETA_SLOW`.
    pub rope_yarn_beta_slow: f32,
    /// YaRN: how much of the ramp applies (`cparams.yarn_ext_factor`). On the generic archs and
    /// the `deepseek2` family it is `rope.scaling.yarn_ext_factor`, else 1 for a `"yarn"` file and
    /// 0 for any other. `0.0` on every other model, `deepseek4` among them, whose rope takes
    /// `YARN_EXT_FACTOR` itself.
    pub rope_yarn_ext_factor: f32,
    /// `rope.scaling.yarn_attn_factor` of a `deepseek2`-family or `mistral3` file, which
    /// llama.cpp takes as the rope's attention factor when [`Config::rope_yarn_ext_factor`] is 0
    /// and computes its own over otherwise; `1.0` (llama.cpp's default) on every other model.
    pub rope_yarn_attn_factor: f32,
    /// gemma3's `linear` rope scaling: the factor (`rope.scaling.factor`) that divides every angle
    /// of the global (non-sliding-window) layers, which llama.cpp's
    /// `llama_model::get_rope_freq_scale` applies as `1 / factor` while the sliding-window layers
    /// keep a scale of 1. `1.0` (no scaling) on every other model and on a gemma3 file that
    /// declares none. `linear` has no magnitude term (`ext_factor` is 0) and leaves the attention
    /// score scale alone.
    pub rope_linear_factor: f32,
    /// DeepSeek V2+ "lite" variant: `wq` present ⇒ lite (no wq_a/q_a_norm/wq_b). Detected by
    /// tensor presence, not GGUF key.
    pub is_lite: bool,
    /// Sequence embedding pooling strategy declared in `<arch>.pooling_type`; `None` when absent
    /// in the GGUF (causal decoders default to [`PoolingType::Last`] for embedding requests).
    pub pooling_type: Option<PoolingType>,
    /// A bug a test planted in the graph this model builds ([`crate::SeamModel::plant`]); `None`
    /// from every parse. Exists only with the `mutations` feature.
    #[cfg(feature = "mutations")]
    pub(crate) planted: Option<crate::mutation::Planted>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Config {
    /// Whether this model is a post-norm BERT-style encoder (`nomic-bert`, `nomic-bert-moe`,
    /// `jina-bert-v2`, `jina-bert-v3`, `kokoro`): `token_embd_norm`, post-attention and post-FFN
    /// LayerNorms (`attn_output_norm`, `layer_output_norm`), and no `output_norm` / LM head.
    pub fn is_bert_encoder(&self) -> bool {
        self.nomic_bert || self.jina_bert_v2 || self.jina_bert_v3 || self.kokoro
    }

    /// Whether this model is an embedding-only non-causal encoder (`nomic-bert`, `nomic-bert-moe`,
    /// `modern-bert`, `jina-bert-v2`, `jina-bert-v3`) without an LM head.
    pub fn is_non_causal_encoder(&self) -> bool {
        self.is_bert_encoder() || self.modern_bert
    }

    /// The pooling strategy used when computing embeddings: the GGUF's `<arch>.pooling_type`
    /// when declared, defaulting to [`PoolingType::Mean`] for non-causal bidirectional encoders
    /// and [`PoolingType::Last`] for causal models that omit it.
    pub fn effective_pooling_type(&self) -> PoolingType {
        self.pooling_type.unwrap_or(if self.non_causal {
            PoolingType::Mean
        } else {
            PoolingType::Last
        })
    }

    /// Whether this architecture is an embedding-only encoder without a generative LM head.
    pub fn is_embedding_only(&self) -> bool {
        self.is_non_causal_encoder()
            || self.gemma_embedding
            || self.gemma_embedding2
            || self.llama_embed
    }

    /// Whether this architecture is a non-causal masked text diffusion model (`dream`, `llada`,
    /// `llada-moe`).
    pub fn is_text_diffusion(&self) -> bool {
        self.dream || self.llada || self.llada_moe
    }

    /// GGUF architecture name for masked text-diffusion models, if active.
    pub fn text_diffusion_arch(&self) -> Option<&'static str> {
        if self.dream {
            Some(crate::arch::DREAM)
        } else if self.llada {
            Some(crate::arch::LLADA)
        } else if self.llada_moe {
            Some(crate::arch::LLADA_MOE)
        } else {
            None
        }
    }

    /// Whether this architecture is a speculative drafter (`eagle3`, `dflash`, `gemma4-assistant`).
    pub fn is_speculative_drafter(&self) -> bool {
        self.eagle3 || self.dflash || self.gemma4_assistant
    }

    /// Output vocabulary size projected by `output.weight` (`draft_vocab` when a `d2t` mapping is
    /// present on `eagle3`/`dflash`, `output_vocab` when truncated on `moshi`, otherwise `vocab`).
    pub fn effective_output_vocab(&self) -> usize {
        if self.draft_vocab > 0 {
            self.draft_vocab
        } else if self.moshi && self.output_vocab > 0 {
            self.output_vocab
        } else {
            self.vocab
        }
    }

    /// Row count of `output.weight` (`output_vocab` when an explicit smaller LM head is used on
    /// `qwen3tts`/`qwen3vl`, otherwise [`Config::effective_output_vocab`]).
    pub fn lm_head_vocab(&self) -> usize {
        if self.output_vocab > 0 {
            self.output_vocab
        } else {
            self.effective_output_vocab()
        }
    }

    /// Whether this model carries a host/device-gathered `per_layer_token_embd.weight` table.
    /// `gemma-embedding2` projects per-layer inputs from `per_layer_model_proj.weight` alone and
    /// has no token table.
    pub fn has_per_layer_tok_embd(&self) -> bool {
        self.n_embd_per_layer > 0 && !self.gemma_embedding2
    }

    /// Output hidden dimension written for sequence embeddings before post-pooling dense
    /// projections (`{arch}.embedding_length_out` when set and not `gemma4-assistant`, otherwise
    /// `n_embd`).
    pub fn embed_out_dim(&self) -> usize {
        if !self.gemma4_assistant && self.n_embd_out > 0 {
            self.n_embd_out
        } else {
            self.n_embd
        }
    }

    /// Whether `id` is an end-of-generation token for this model: in [`Config::eos_ids`] or equal
    /// to [`Config::eos`].
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id) || self.eos == Some(id)
    }

    /// Whether layer `il` uses sliding-window (vs full) attention. gemma interleaves SWA with full
    /// attention on a fixed period, as gpt-oss does, and LFM3 names each layer in
    /// [`Config::swa_layers`]; every other model but deepseek4 (below) is always full.
    ///
    /// deepseek4 is neither: `deepseek4.cpp::load_arch_hparams` calls `set_swa_pattern(0)`, whose
    /// `n_pattern == 0 || …` arm marks EVERY layer sliding-window. `swa_pattern` cannot express
    /// that — it names the period at which a layer is FULL, and V4 has no full layers — so the arch
    /// is checked directly. Its long-range recall comes from the compressed caches instead
    /// ([`Config::layer_compress_ratio`]), not from a wider window on some layers.
    pub fn is_swa_layer(&self, il: usize) -> bool {
        if self.deepseek4 || self.moshi {
            return self.swa_window > 0;
        }
        if !self.swa_layers.is_empty() {
            return self.swa_window > 0 && self.swa_layers[il];
        }
        periodic_swa_layer(il, self.swa_window, self.swa_pattern)
    }

    /// Head dim for layer `il`. gemma4 SWA layers are narrower than full layers; uniform elsewhere.
    pub fn layer_head_dim(&self, il: usize) -> usize {
        if self.is_swa_layer(il) {
            self.head_dim_swa
        } else {
            self.head_dim
        }
    }

    /// KV-head count for layer `il` (gemma4 SWA vs full GQA grouping; uniform elsewhere).
    pub fn layer_n_kv(&self, il: usize) -> usize {
        if self.is_swa_layer(il) {
            self.n_kv_swa
        } else {
            self.n_kv
        }
    }

    /// FFN inner width for layer `il`. gemma4 E2B's late layers are wider (12288 vs 6144); uniform
    /// (`n_ff`) for every other model.
    pub fn layer_n_ff(&self, il: usize) -> usize {
        self.n_ff_layers.get(il).copied().unwrap_or(self.n_ff)
    }

    /// Whether layer `il` computes + caches its own K/V. gemma4 E2B's later layers (`il >=
    /// n_layer_kv_from_start`) and mistral-large4 layers with `kv_source_map[il] != il` reuse an
    /// earlier layer's cache instead. `true` for every layer of a non-sharing model.
    pub fn has_own_kv(&self, il: usize) -> bool {
        if self.gemma4_assistant {
            return false;
        }
        if !self.kv_source_map.is_empty() {
            return self.kv_source_map.get(il).is_none_or(|&src| src == il);
        }
        if (self.gemma4 || self.gemma3n) && self.n_layer_kv_from_start > 0 {
            return il < self.n_layer_kv_from_start;
        }
        true
    }

    /// The cache layer whose K/V layer `il` attends to. For an own-KV layer that's `il` itself; for
    /// `mistral-large4` it's `kv_source_map[il]`; for a gemma4 E2B shared layer it's
    /// `n_layer_kv_from_start - (2 if SWA else 1)` (matching llama.cpp's gemma3n/gemma4 reuse:
    /// SWA shared layers reuse the last own SWA layer, full the last own full); for
    /// `gemma4-assistant` it maps SWA layers to the shared SWA slot and full layers to the shared
    /// full slot.
    pub fn kv_src_layer(&self, il: usize) -> usize {
        if self.gemma4_assistant {
            let is_swa = self.is_swa_layer(il);
            return self
                .swa_layers
                .iter()
                .position(|&b| b == is_swa)
                .unwrap_or(il);
        }
        if !self.kv_source_map.is_empty() {
            return self.kv_source_map.get(il).copied().unwrap_or(il);
        }
        if self.has_own_kv(il) {
            il
        } else {
            self.n_layer_kv_from_start - if self.is_swa_layer(il) { 2 } else { 1 }
        }
    }

    /// Query head count for layer `il` (`step35` SWA vs full; uniform elsewhere).
    pub fn layer_n_head(&self, il: usize) -> usize {
        if self.is_swa_layer(il) && self.n_head_swa > 0 {
            self.n_head_swa
        } else {
            self.n_head
        }
    }

    /// The largest per-layer head_dim / n_kv / n_head across all layers — used to size shared
    /// activation and KV scratch that's reused across layers of differing width (gemma4 / step35).
    pub fn max_head_dim(&self) -> usize {
        self.head_dim.max(self.head_dim_swa)
    }
    pub fn max_n_kv(&self) -> usize {
        self.n_kv.max(self.n_kv_swa)
    }
    pub fn max_n_head(&self) -> usize {
        self.n_head.max(self.n_head_swa)
    }

    /// MLA KV LoRA rank for layer `il` (`kv_lora_rank_swa` on SWA layers when non-zero).
    pub fn layer_kv_lora_rank(&self, il: usize) -> usize {
        if self.is_swa_layer(il) && self.kv_lora_rank_swa > 0 {
            self.kv_lora_rank_swa
        } else {
            self.kv_lora_rank
        }
    }

    /// MLA per-head NOPE width for layer `il` (`head_k_mla_swa` on SWA layers when non-zero).
    pub fn layer_head_k_mla(&self, il: usize) -> usize {
        if self.is_swa_layer(il) && self.head_k_mla_swa > 0 {
            self.head_k_mla_swa
        } else {
            self.head_k_mla
        }
    }

    /// MLA per-head V output width for layer `il` (`v_head_dim_swa` on SWA layers when non-zero).
    pub fn layer_v_head_dim(&self, il: usize) -> usize {
        if self.is_swa_layer(il) && self.v_head_dim_swa > 0 {
            self.v_head_dim_swa
        } else {
            self.v_head_dim
        }
    }

    /// Largest MLA `kv_lora_rank` / `head_k_mla` / `v_head_dim` across SWA and full layers.
    pub fn max_kv_lora_rank(&self) -> usize {
        self.kv_lora_rank.max(self.kv_lora_rank_swa)
    }
    pub fn max_head_k_mla(&self) -> usize {
        self.head_k_mla.max(self.head_k_mla_swa)
    }
    pub fn max_v_head_dim(&self) -> usize {
        self.v_head_dim.max(self.v_head_dim_swa)
    }

    /// Token embedding multiplier (`√n_embd` on Gemma, `embedding_scale` on Granite when non-zero,
    /// else `1.0`).
    pub fn embed_scale(&self) -> f32 {
        if self.gemma || self.afmoe {
            (self.n_embd as f32).sqrt()
        } else if self.embedding_scale != 0.0 {
            self.embedding_scale
        } else {
            1.0
        }
    }

    /// Whether layer `il` SKIPS rope (a NoPE layer: every `nemotron_h` / `nemotron_h_moe`
    /// attention layer, `granitehybrid` with `rope.scaling.finetuned = false`,
    /// `mistral-large4`'s `rope_pattern[il] == false`, llama4 iRoPE's global-attention layers, or
    /// smollm3's). `false` for models without NoPE.
    pub fn is_nope_layer(&self, il: usize) -> bool {
        if self.nemotron_h
            || self.glm5_next
            || self.granite_nope
            || self.jina_bert_v2
            || self.kokoro
        {
            return true;
        }
        if !self.rope_pattern.is_empty() {
            return !self.rope_pattern.get(il).copied().unwrap_or(true);
        }
        self.no_rope_step > 0 && (il + 1).is_multiple_of(self.no_rope_step)
    }

    /// The longest context this model's output matches the reference over, when the reference
    /// changes its attention past some position in a way infr does not implement; `None` for
    /// every model infr runs at any length. Every session's context is capped here where it is
    /// resolved (`SeamModel::session_ctx`), and the runner caps a one-shot `want_ctx` the same
    /// way.
    ///
    /// The one case is llama4's iRoPE branch (`no_rope_step > 0`): `llama4.cpp` hardcodes
    /// llama.cpp's attention temperature (`llm_graph_input_attn_temp`) on its NoPE layers, which
    /// multiplies Q at position `p` by `log(floor((p + 1) / LLAMA4_ATTN_CHUNK) + 1) * scale + 1`
    /// (exactly 1 until `p + 1` reaches `LLAMA4_ATTN_CHUNK`), and also gives its rope layers
    /// CHUNKED attention (`LLAMA_SWA_TYPE_CHUNKED`: a query at `p` sees only keys from
    /// `(p / LLAMA4_ATTN_CHUNK) * LLAMA4_ATTN_CHUNK` on). The temperature diverges first, at
    /// `p = LLAMA4_ATTN_CHUNK - 1`, so the limit is `LLAMA4_ATTN_CHUNK - 1` tokens.
    pub fn faithful_ctx_limit(&self) -> Option<usize> {
        self.ctx_limit
    }

    /// Whether layer `il` keeps a fixed-size recurrent state instead of a per-token KV cache: a
    /// qwen35/qwen3next/qwen4exp gated-DeltaNet layer, a `kimi-linear`/`kimi-k3`/`glm5-next` KDA
    /// layer, a `nemotron_h` Mamba-2 layer, or an LFM2/LFM3 short-convolution layer. That state
    /// lives in the layer's two cache slots ([`Config::recurrent_state_elems`]), cannot be rewound
    /// to a shorter prefix, and is what every session path that reuses or rewinds a cache must
    /// reset instead. Note: `falcon-h1` keeps GQA KV in `k_cache`/`v_cache` and Mamba-2 state in
    /// `comp` (`cbufs`), so it has [`Config::has_unrewindable_state`] without replacing its KV
    /// cache here.
    pub fn is_recurrent_layer(&self, il: usize) -> bool {
        self.is_delta_layer(il)
            || self.is_shortconv_layer(il)
            || (!self.falcon_h1 && self.is_mamba2_layer(il))
            || self.is_kda_layer(il)
    }

    /// Whether this model uses Kimi Delta Attention (KDA) recurrent layers (`kimi-linear`,
    /// `kimi-k3`, `kimi-k31`, `glm5-next`, `bailingmoe3`).
    pub fn is_kda(&self) -> bool {
        self.kimi_linear || self.kimi_k3 || self.glm5_next || self.bailingmoe3
    }

    /// Whether layer `il` is a Kimi Delta Attention (KDA) recurrent layer (`kimi-linear`,
    /// `kimi-k3`, `kimi-k31`, `glm5-next`, `bailingmoe3`).
    pub fn is_kda_layer(&self, il: usize) -> bool {
        self.is_kda() && self.kda_layers.get(il).copied().unwrap_or(false)
    }

    /// Whether this model carries absorbed MLA layers (`deepseek2`, `deepseek32`, `mistral4`,
    /// `glm-dsa`, `mistral-large4`, `hy_v4`, `hy_v4_flash`, `kimi-linear`, `kimi-k3`, `kimi-k31`,
    /// `glm5-next`, or `bailingmoe3`).
    pub fn has_mla(&self) -> bool {
        self.deepseek2
            || self.is_hy_v4_core()
            || self.kimi_linear
            || self.kimi_k3
            || self.glm5_next
            || self.bailingmoe3
            || self.dots3note
    }

    /// Whether trunk layer `il` is an absorbed MLA layer (as opposed to a recurrent layer on
    /// hybrid arches like `kimi-linear`).
    pub fn is_mla_layer(&self, il: usize) -> bool {
        self.has_mla() && il < self.n_layer && !self.is_recurrent_layer(il)
    }

    /// Whether layer `il` is a gated-DeltaNet linear-attention layer on any hybrid arch
    /// (`qwen35`/`qwen35moe`, `qwen4exp`, `qwen3next`, `zonos3`).
    pub(crate) fn is_delta_layer(&self, il: usize) -> bool {
        self.is_qwen35_delta_layer(il)
            || self.is_qwen4exp_delta_layer(il)
            || self.is_qwen3next_delta_layer(il)
            || self.is_zonos3_delta_layer(il)
    }

    /// Whether this model uses gated-DeltaNet layers (`qwen35`/`qwen35moe`, `qwen4exp`,
    /// `qwen3next`, `zonos3`).
    pub(crate) fn has_deltanet(&self) -> bool {
        self.qwen35 || self.qwen4exp || self.qwen3next || self.zonos3
    }

    /// Whether any layer keeps a recurrent state ([`Config::is_recurrent_layer`]).
    pub fn has_recurrent_state(&self) -> bool {
        (0..self.n_layer).any(|il| self.is_recurrent_layer(il))
    }

    /// Whether this model uses the `hy_v4` iHC + gated-MLA core (`hy_v4` or `hy_v4_flash`).
    pub fn is_hy_v4_core(&self) -> bool {
        self.hy_v4 || self.hy_v4_flash
    }

    /// Whether a session of this model can only be continued, never rewound: some layer keeps
    /// state that truncating the token list cannot take back. A recurrent layer
    /// ([`Config::has_recurrent_state`]) is one; a DeepSeek V4 compressed layer
    /// ([`Config::layer_compress_ratio`] non-zero) is the other. Its compressor ring holds the
    /// rows of the last `ratio` (HCA) or `2*ratio` (CSA) positions written, whichever turn wrote
    /// them, and its compressed cache holds blocks committed from those rows, so a turn that
    /// rewound to a shared prefix would pool another turn's rows into its next block. llama.cpp
    /// clears the whole cache on such a rewind unless it keeps rollback planes
    /// (`llama_kv_cache_dsv4`'s `n_rs_seq`), which infr does not port.
    ///
    /// Every session path that would truncate a cache reads this: such a session re-prefills from
    /// position 0 instead, and is reused only by a prompt that extends exactly what it holds.
    pub fn has_unrewindable_state(&self) -> bool {
        self.has_recurrent_state()
            || self.falcon_h1
            || (self.deepseek4 && (0..self.n_layer).any(|il| self.layer_compress_ratio(il) != 0))
            || ((self.qwen4exp || self.hy_v4_flash || self.glm5_next) && self.indexer_kpool > 0)
    }

    /// Whether this model carries a DeepSeek32-style, `hy_v4_flash`, `glm5-next`, or `kimi-k31`
    /// lightning indexer.
    pub fn has_indexer(&self) -> bool {
        self.deepseek32
            || self.glm_dsa
            || self.mistral_large4
            || self.glm5_next
            || self.dots3note
            || (self.hy_v4 && self.indexer_top_k > 0)
            || (self.hy_v4_flash && self.indexer_top_k > 0)
            || (self.kimi_k31 && self.indexer_top_k > 0)
    }

    /// Whether trunk layer `il` runs its own full lightning indexer (`true`) vs reusing the
    /// preceding full layer's top-k selection (`false`). Always `true` on `deepseek32`.
    pub fn is_indexer_full(&self, il: usize) -> bool {
        if self.deepseek32 {
            return true;
        }
        if self.glm_dsa || self.mistral_large4 {
            return self.indexer_types.get(il).copied().unwrap_or(true);
        }
        if self.glm5_next {
            return self.is_mla_layer(il) && self.indexer_types.get(il).copied().unwrap_or(true);
        }
        if self.hy_v4 {
            return self.indexer_top_k > 0 && self.indexer_types.get(il).copied().unwrap_or(false);
        }
        if self.hy_v4_flash {
            return self.indexer_top_k > 0
                && !self.is_swa_layer(il)
                && self.indexer_types.get(il).copied().unwrap_or(false);
        }
        if self.kimi_k31 {
            return self.indexer_top_k > 0
                && !self.is_kda_layer(il)
                && self.indexer_types.get(il).copied().unwrap_or(true);
        }
        if self.dots3note {
            return !self.is_swa_layer(il) && self.indexer_types.get(il).copied().unwrap_or(false);
        }
        false
    }

    /// Whether trunk layer `il` owns and executes a full lightning indexer (including its own
    /// indexer cache).
    pub fn has_full_indexer(&self, il: usize) -> bool {
        self.has_indexer() && self.is_mla_layer(il) && self.is_indexer_full(il)
    }

    /// Whether trunk layer `il` of a `minimax-m3` model uses MiniMax Sparse Attention (MSA)
    /// (`true`) vs dense GQA (`false`).
    pub fn is_msa_layer(&self, il: usize) -> bool {
        self.minimax_m3 && self.indexer_types.get(il).copied().unwrap_or(false)
    }

    /// Whether trunk layer `il` shares an earlier full layer's lightning-indexer mask rather than
    /// owning its own indexer (or using plain causal/SWA attention on `hy_v4_flash`).
    pub fn is_indexer_shared(&self, il: usize) -> bool {
        (self.glm_dsa
            || self.mistral_large4
            || (self.glm5_next && self.is_mla_layer(il))
            || (self.hy_v4 && self.indexer_top_k > 0)
            || (self.kimi_k31 && self.indexer_top_k > 0 && self.is_mla_layer(il)))
            && !self.is_indexer_full(il)
    }

    /// Whether any trunk layer shares an earlier full layer's lightning-indexer mask.
    pub fn has_shared_indexer(&self) -> bool {
        (0..self.n_layer).any(|il| self.is_indexer_shared(il))
    }

    /// Whether a session of this model can safely rewind to an earlier depth `d` by truncating the
    /// cached token list to `d` without resetting and refilling from position 0.
    ///
    /// Returns `true` only for models whose session state is strictly append-only per token
    /// position (standard causal KV caches, MLA, DeepSeek V3.2 lightning indexer). Returns `false`
    /// for any model with unrewindable state ([`Config::has_unrewindable_state`]: recurrent
    /// DeltaNet / short-convolution layers or DeepSeek V4 compressed caches), any sliding-window /
    /// ring KV cache (`swa_window > 0` or any SWA layer), or DiffusionGemma.
    pub fn can_truncate_to_depth(&self) -> bool {
        !self.has_unrewindable_state()
            && !self.non_causal
            && self.swa_window == 0
            && !self.swa_layers.iter().any(|&swa| swa)
            && !self.diffusion_gemma
    }

    /// f32 element counts of a recurrent layer's two state buffers, held in its K and V cache
    /// slots: qwen35's conv history and DeltaNet `S` matrix, or LFM3's short-convolution history
    /// and a one-element placeholder (the short convolution has no second state, and the slot is
    /// still bound). `None` for a layer that caches K/V per token.
    pub fn recurrent_state_elems(&self, il: usize) -> Option<(usize, usize)> {
        if self.is_shortconv_layer(il) {
            Some(((self.shortconv_l_cache - 1) * self.n_embd, 1))
        } else if !self.falcon_h1 && self.is_mamba2_layer(il) {
            Some((
                (self.ssm_d_conv - 1) * self.q35_conv_channels(),
                self.ssm_d_inner * self.ssm_d_state,
            ))
        } else if self.is_kda_layer(il) {
            Some((
                3 * (self.ssm_d_conv - 1) * self.n_head * self.kda_head_dim,
                self.n_head * self.kda_head_dim * self.kda_head_dim,
            ))
        } else if self.is_recurrent_layer(il) {
            Some((
                (self.ssm_d_conv - 1) * self.q35_conv_channels(),
                self.q35_num_v_heads() * self.q35_head_k_dim() * self.q35_head_v_dim(),
            ))
        } else {
            None
        }
    }

    /// Per-layer `(alpha_n, alpha_p, beta, eps)` for `arch::APERTUS`'s `Op::Xielu`.
    pub fn xielu_params(&self, layer: usize) -> (f32, f32, f32, f32) {
        (
            self.xielu_alpha_n[layer],
            self.xielu_alpha_p[layer],
            self.xielu_beta[layer],
            self.xielu_eps[layer],
        )
    }
}

#[cfg(test)]
#[path = "config/config_tests.rs"]
mod tests;
