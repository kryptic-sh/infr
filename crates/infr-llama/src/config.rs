//! Model hyper-parameters parsed from GGUF metadata. Mechanically split out of `lib.rs`.

mod deepseek;
mod moe;
mod qwen35;
mod rope;

use crate::yarn::Yarn;
use crate::{check_per_layer_len, meta_bool, meta_f64, meta_u32, meta_u64, meta_value_kind};
use anyhow::{bail, Context, Result};
pub(crate) use deepseek::yarn_mscale_ratio;
use infr_core::config::RopeCfg;
use infr_core::loader::MetaValue;
use infr_core::WeightSource;
use infr_gguf::Gguf;
pub use moe::MoeConfig;
#[cfg(test)]
pub(crate) use qwen35::qwen35_text_sections;
use qwen35::{
    check_recurrent_layers, imrope_unrotated_pair, qwen35_recurrent_block, qwen35_rope_sections,
};
use rope::rope_dimension_count;

/// llama4's attention chunk: the `n_swa` its rope layers attend within and the
/// `n_attn_temp_floor_scale` of its NoPE temperature — both hardcoded in
/// `llama_model_llama4::load_arch_hparams` (`llama.cpp/src/models/llama4.cpp`), not read from the
/// file. See [`Config::faithful_ctx_limit`].
pub(crate) const LLAMA4_ATTN_CHUNK: usize = 8192;

/// smollm3's `n_no_rope_layer_step`: hardcoded in `llama_model_smollm3::load_arch_hparams`
/// (`llama.cpp/src/models/smollm3.cpp`), not read from the file, so it lives here rather than in
/// the metadata parse. See [`Config::no_rope_step`].
pub(crate) const SMOLLM3_NO_ROPE_STEP: usize = 4;

/// `Default` is an ALL-ZERO placeholder, not a runnable model: [`Config::from_gguf`] is the only
/// source of a real one. It exists so a test can name the two or three fields the arithmetic it is
/// checking actually reads (`Config { n_layer: 48, n_kv: 8, ..Default::default() }`) instead of
/// spelling out sixty irrelevant ones — see `seam_helper_tests`' KV-fit cases.
#[derive(Clone, Debug, Default)]
pub struct Config {
    pub n_layer: usize,
    pub n_head: usize,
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
    pub eos: u32,
    /// All tokens that end generation (the GGUF eos plus `<|im_end|>` / `<|endoftext|>` when present
    /// in the vocab). A chat model can emit any of these; stopping only on `eos` lets it ramble.
    pub eos_ids: Vec<u32>,
    /// Qwen3-style per-head RMSNorm on Q and K before RoPE.
    pub qk_norm: bool,
    /// The file carries a learned bias on every layer's q/k/v projections (`Wx + b`), which the
    /// seam adds; o-proj and FFN stay bias-free. Decided by the tensors, as llama.cpp decides it,
    /// for every arch whose reference builds through `build_qkv` — see `qkv_projection_biases`.
    /// Qwen2/2.5 are the files that ship them.
    pub qkv_bias: bool,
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
    /// checkpoint), llama4 (rope layers only; NoPE layers do not rope), and gemma4 (full-attention
    /// layers only). `deepseek` passes `get_rope_factors` too but never loads the tensor, so it
    /// is not here.
    pub rope_freq_factors: bool,
    /// gemma family: scale input embeddings by √n_embd, sandwich norms (post-attn / post-ffw RMSNorm
    /// before the residual add), and a GeGLU (GELU) FFN instead of SwiGLU.
    pub gemma: bool,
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
    /// `n_tokens - canvas_length`. Phase 1 (prompt-only causal prefill) doesn't slice the canvas
    /// off, but the field is parsed now so later phases don't need to touch `Config` again. `0`
    /// for every non-diffusion-gemma model.
    pub canvas_length: usize,
    /// diffusion-gemma: the vocab id used to pad an unfinished canvas block (`tokenizer.ggml.
    /// mask_token_id`). Unused until the denoise decode loop (Phase 3). `0` for every other model.
    pub mask_token_id: u32,
    /// diffusion-gemma: the entropy-bound sampler's parameters (Phase 3 — see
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
    /// qwen35 sectioned RoPE (`rope.dimension_sections`, e.g. `[11,11,10,0]`). Parsed (by
    /// `qwen35_rope_sections`, its one reader), but NOT applied differently from plain NEOX
    /// rope: text feeds the first three interleaved M-RoPE streams the same position, so a
    /// rotation over `rope_dim` whose pairs all land in those three collapses to the standard
    /// `QkNormRope`, and `layer_rope_dim`/`layer_rope_theta` alone drive qwen35's rope emission.
    /// Sections that leave a pair to the fourth stream (never rotated for text) are refused at
    /// load (`imrope_unrotated_pair`). `[0;4]` for non-qwen35 models.
    pub rope_sections: [u32; 4],
    /// qwen35 attention layers pack `q` and an output SIGMOID gate INTERLEAVED per head in
    /// `attn_q` (`[h0 q(hd) | h0 gate(hd) | h1 q | h1 gate | …]`, NOT two contiguous blocks) —
    /// the one real trap in `docs/models/qwen35.md`. `true` only for qwen35.
    pub attn_out_gate: bool,
    /// LFM3 (`arch == "lfm3"`): gated short-convolution layers ([`Config::is_shortconv_layer`])
    /// interleaved with attention layers that carry QK-norm and a per-head sigmoid output gate
    /// (`attn_gate`), sandwich norms, and a per-layer sliding-window pattern
    /// ([`Config::swa_layers`]). `false` for every other arch.
    pub lfm3: bool,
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
    /// llama.cpp's attention temperature on a `deepseek2` file (Mistral-Large-3):
    /// `attention.temperature_scale`, the reference's `f_attn_temp_scale`. Every layer's query at
    /// position `p` is multiplied by `ln(floor(p / attn_temp_floor_scale) + 1) * scale + 1`
    /// (`llm_graph_input_attn_temp`, with `deepseek2.cpp`'s offset of 0), which the runner emits as
    /// `Op::AttnTemp`. `0.0` is the reference's "off" and every other model's value.
    pub attn_temp_scale: f32,
    /// `attention.temperature_length`, the reference's `n_attn_temp_floor_scale`: nonzero whenever
    /// [`Config::attn_temp_scale`] is, `0` otherwise.
    pub attn_temp_floor_scale: u32,
    /// llama4 `Llama4TextL2Norm`: a WEIGHTLESS per-head RMS/L2-norm applied to Q and K AFTER rope,
    /// on the rope (non-NoPE) layers only. `use_kq_norm = n_expert != 128` in the reference (`true`
    /// for Scout 16E). `false` for every non-llama4 model.
    pub kq_l2norm: bool,
    /// Whether the MoE shared expert is GATED by a per-token sigmoid (qwen35moe, Qwen2-MoE style)
    /// or summed in PLAIN (llama4). Only meaningful when `shexp_ff > 0`. `false` for llama4.
    pub shexp_gated: bool,
    /// bitnet (BitNet b1.58) SubLN: `true` only for `arch == "bitnet"`. Loads two extra per-layer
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
    /// DeepSeek V2+: `true` for `arch == "deepseek2"` AND for `arch == "deepseek32"` (V3.2 is the
    /// same skeleton plus an indexer — see [`Config::deepseek32`]). Gates MLA attention (absorbed
    /// form with asymmetric K/V dims + single K row), YaRN rope scaling, and group-limited MoE
    /// routing with router bias correction. See docs/models/deepseek.md § Stage 2.
    pub deepseek2: bool,
    /// DeepSeek V3.2: `true` only for `arch == "deepseek32"`, which also sets
    /// [`Config::deepseek2`] (every MLA/KV/MoE gate is shared verbatim). This flag alone gates what
    /// V3.2 adds: the three `indexer_*` hyperparameters below, the five per-layer lightning-indexer
    /// tensors the loader consumes, and the keys the reference reads UNCONDITIONALLY where
    /// `deepseek2` tolerates their absence (`attention.q_lora_rank`, `expert_gating_func`) plus its
    /// refusal of a non-MLA file. See docs/models/deepseek.md § Stage 3.
    pub deepseek32: bool,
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
    /// post-SiLU; the graph slice owns that difference.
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
    /// [`Config::rms_eps`] (`f_norm_rms_eps`, read from the GGUF). The lightning indexer's
    /// `k_norm` is the only mean-centred norm anywhere in this family, and `deepseek32.cpp`
    /// HARDCODES its epsilon rather than reading a key. `0.0` for every other arch — none of them
    /// emits `Op::LayerNorm` at all.
    pub norm_eps: f32,
    /// DeepSeek V2+ MLA: Q LoRA rank (wq_a output dim, q_a_norm dim, wq_b input dim). `0` when the
    /// "lite" variant carries a direct `wq` instead.
    pub q_lora_rank: usize,
    /// DeepSeek V2+ MLA: KV LoRA rank (wkv_a_mqa latent dim, attn_kv_a_norm dim, wk_b/wv_b dim-0).
    pub kv_lora_rank: usize,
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
    pub rope_yarn_log_mul: f32,
    /// YaRN: `rope.scaling.type == "yarn"` (the GGUF declares it) on an arch that applies it —
    /// DeepSeek V2+ and the generic archs of `Yarn::declared` (qwen2, qwen3, qwen3moe) — or the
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
    /// `ggml_rope_yarn_corr_dims`'s START dim. `rope.scaling.yarn_beta_fast` on the generic archs;
    /// always `YARN_BETA_FAST` on DeepSeek, whose loaders here do not read it.
    pub rope_yarn_beta_fast: f32,
    /// YaRN: the ramp's low-frequency corner, the `beta_slow` of
    /// `ggml_rope_yarn_corr_dims`'s END dim. `rope.scaling.yarn_beta_slow` on the generic archs;
    /// always `YARN_BETA_SLOW` on DeepSeek, whose loaders here do not read it.
    pub rope_yarn_beta_slow: f32,
    /// YaRN on the generic archs: how much of the ramp applies — `rope.scaling.yarn_ext_factor`,
    /// else 1 for a `"yarn"` file. `0.0` on every other model: DeepSeek's ramp is always the full
    /// one (`YARN_EXT_FACTOR`).
    pub rope_yarn_ext_factor: f32,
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
    /// A bug a test planted in the graph this model builds ([`crate::SeamModel::plant`]); `None`
    /// from every parse. Exists only with the `mutations` feature.
    #[cfg(feature = "mutations")]
    pub(crate) planted: Option<crate::mutation::Planted>,
}

/// A model dimension (a head count, a head dimension, a width) from `key`: positive, and within
/// 32 bits, since the graph's ops carry their dimensions as `u32` and a wider value would
/// truncate there (a 2^32 head count to 0).
fn positive_model_dimension(key: &str, value: u64) -> Result<usize> {
    let Ok(value) = u32::try_from(value) else {
        bail!("{key} = {value} does not fit 32 bits");
    };
    if value == 0 {
        bail!("{key} must be positive");
    }
    Ok(value as usize)
}

/// The KV head count `value` read from `entry` (the key, with the layer for a per-layer array),
/// held to the query head count `n_head` that `head_key` names. Every backend's attention maps
/// query head `h` to KV head `h / (n_head / n_kv)`: a count above the query head count divides by
/// zero there, and one that does not divide it reads K and V heads past the cache. So a count that
/// is zero, too wide for [`positive_model_dimension`], or that does not divide the query head
/// count, is refused by name.
fn kv_heads_count(entry: &str, value: u64, head_key: &str, n_head: usize) -> Result<usize> {
    let n_kv = positive_model_dimension(entry, value)?;
    if !n_head.is_multiple_of(n_kv) {
        bail!("{entry} = {n_kv} does not divide {head_key} = {n_head}");
    }
    Ok(n_kv)
}

/// [`kv_heads_count`] for a metadata `value`: a negative integer is refused as not positive, and
/// any other value that is not an unsigned integer as not being `wrong_type`.
fn kv_heads_dimension(
    entry: &str,
    value: &MetaValue,
    wrong_type: &str,
    head_key: &str,
    n_head: usize,
) -> Result<usize> {
    let value = match value {
        MetaValue::I64(v) if *v < 0 => bail!("{entry} must be positive"),
        v => v
            .as_u64()
            .with_context(|| format!("{entry} must be {wrong_type}"))?,
    };
    kv_heads_count(entry, value, head_key, n_head)
}

/// What `{arch}.attention.head_count_kv` (`key`) holds, read the way the reference's generic
/// loader reads it (`llama_model::load_hparams`: `get_key_or_arr` over `n_layer` entries,
/// defaulting to the query head count `n_head` that `head_key` names).
enum KvHeadsKey<'a> {
    /// Every layer's count: the scalar, or `n_head` when the key is absent.
    Uniform(usize),
    /// One entry per layer, its length checked, each entry still to be read with
    /// [`kv_heads_dimension`] by the caller, which knows which layers it builds.
    PerLayer(&'a [MetaValue]),
}

fn read_kv_heads_key<'a>(
    g: &'a dyn WeightSource,
    key: &str,
    n_layer: usize,
    head_key: &str,
    n_head: usize,
) -> Result<KvHeadsKey<'a>> {
    let Some(value) = g.metadata().get(key) else {
        return Ok(KvHeadsKey::Uniform(n_head));
    };
    let MetaValue::Arr(values) = value else {
        let wrong_type = "an integer or per-layer array";
        return kv_heads_dimension(key, value, wrong_type, head_key, n_head)
            .map(KvHeadsKey::Uniform);
    };
    check_per_layer_len(key, values.len(), n_layer)?;
    Ok(KvHeadsKey::PerLayer(values))
}

/// The model's KV head count from `{arch}.attention.head_count_kv` (`key`, see
/// [`read_kv_heads_key`]) over `n_layer_all` blocks.
///
/// infr builds every attention layer with one count, so an array is accepted when the blocks
/// `attention(il)` names agree on one count. The other blocks' entries are not read here: a
/// Qwen3.5 file writes 0 for its recurrent layers. That is wider than the reference accepts (its
/// qwen35 graph shapes K and V by block 0's entry), never narrower.
fn kv_head_count(
    g: &dyn WeightSource,
    key: &str,
    n_layer_all: usize,
    attention: impl Fn(usize) -> bool,
    head_key: &str,
    n_head: usize,
) -> Result<usize> {
    let values = match read_kv_heads_key(g, key, n_layer_all, head_key, n_head)? {
        KvHeadsKey::Uniform(heads) => return Ok(heads),
        KvHeadsKey::PerLayer(values) => values,
    };
    let mut count = None;
    for (layer, value) in values.iter().enumerate().filter(|&(il, _)| attention(il)) {
        let entry = format!("{key}[{layer}]");
        let heads = kv_heads_dimension(&entry, value, "an integer", head_key, n_head)?;
        match count {
            Some(first) if first != heads => {
                bail!("{key}: attention layers with {first} and {heads} KV heads are not supported")
            }
            _ => count = Some(heads),
        }
    }
    count.with_context(|| format!("{key}: no attention layer"))
}

/// gemma4's and diffusion-gemma's `{arch}.attention.head_count_kv` (`key`, see
/// [`read_kv_heads_key`]) over the model's `n_layer` layers, as `(full-attention count,
/// sliding-window count)`.
///
/// The reference builds each layer at its own entry (`n_head_kv(il)`); infr builds every
/// sliding-window layer (`window(il)`) at one count and every full-attention layer at another, so
/// each entry must agree with the first layer of its kind, and a file whose entries do not is
/// refused by name rather than built at counts it does not carry.
fn gemma4_kv_heads(
    g: &dyn WeightSource,
    key: &str,
    n_layer: usize,
    window: impl Fn(usize) -> bool,
    head_key: &str,
    n_head: usize,
) -> Result<(usize, usize)> {
    let values = match read_kv_heads_key(g, key, n_layer, head_key, n_head)? {
        KvHeadsKey::Uniform(heads) => return Ok((heads, heads)),
        KvHeadsKey::PerLayer(values) => values,
    };
    let (mut full, mut swa) = (None, None);
    for (layer, value) in values.iter().enumerate() {
        let entry = format!("{key}[{layer}]");
        let heads = kv_heads_dimension(&entry, value, "an integer", head_key, n_head)?;
        let (kind, count) = if window(layer) {
            ("sliding-window", &mut swa)
        } else {
            ("full-attention", &mut full)
        };
        match *count {
            Some(first) if first != heads => bail!(
                "{entry} = {heads}: {kind} layers with {first} and {heads} KV heads are not \
                 supported"
            ),
            _ => *count = Some(heads),
        }
    }
    // A model with layers of one kind only sizes nothing by the other's count; it takes the one
    // count the file has.
    let full = full.or(swa).unwrap_or(n_head);
    Ok((full, swa.unwrap_or(full)))
}

/// gemma's per-layer `attention.sliding_window_pattern` (`key`, `true` on a sliding-window layer),
/// held to the period infr reads from it (`pattern`, one past its first `false`): infr places
/// sliding-window layers by that period alone ([`periodic_swa_layer`]), so an array with one
/// entry per layer that says otherwise anywhere is refused by name, at the first entry that
/// breaks the period, rather than built with other layers windowed than it declares.
fn check_swa_pattern_periodic(
    key: &str,
    arr: &[MetaValue],
    n_layer: usize,
    pattern: usize,
) -> Result<()> {
    check_per_layer_len(key, arr.len(), n_layer)?;
    for (il, v) in arr.iter().enumerate() {
        let MetaValue::Bool(window) = *v else {
            bail!("{key}[{il}] holds {v:?}, not a bool");
        };
        // Any positive window: only the period decides here.
        if window != periodic_swa_layer(il, 1, pattern) {
            bail!(
                "{key}[{il}] = {window} breaks the period of {pattern} layers infr reads from \
                 the array (its first `false` entry); infr places sliding-window layers by that \
                 period only"
            );
        }
    }
    Ok(())
}

/// Whether layer `il` of a model that interleaves sliding-window attention on a fixed period is a
/// sliding-window layer: every layer but each `swa_pattern`-th, when the model has a window.
fn periodic_swa_layer(il: usize, swa_window: usize, swa_pattern: usize) -> bool {
    swa_window > 0 && swa_pattern > 1 && !(il + 1).is_multiple_of(swa_pattern)
}

/// The `<arch>.context_length` a GGUF declares: the model's trained context, 8192 when the file
/// names none. The one reading both [`Config::from_gguf`] (`n_ctx_train`) and
/// [`trained_context`] use.
fn declared_context_length(g: &Gguf, arch: &str) -> Result<usize> {
    Ok(meta_u64(g, &format!("{arch}.context_length"))?.unwrap_or(8192) as usize)
}

/// The trained context length of the GGUF (or HF model directory) at `path`, as
/// `Config::n_ctx_train` reads it, without building the rest of the configuration.
pub fn trained_context(path: &std::path::Path) -> Result<usize> {
    let g = Gguf::open(path).with_context(|| format!("opening {}", path.display()))?;
    let arch = g
        .metadata()
        .str("general.architecture")
        .unwrap_or("")
        .to_string();
    declared_context_length(&g, &arch)
}

/// What [`Config::from_gguf`]'s readers share: the file, its architecture and the flags the
/// architecture sets.
#[derive(Clone, Copy)]
struct ArchCtx<'a> {
    g: &'a Gguf,
    arch: &'a str,
    deepseek: bool,
    deepseek32: bool,
    deepseek2: bool,
    deepseek4: bool,
    llama4: bool,
    smollm3: bool,
    ernie4_5_moe: bool,
    diffusion_gemma: bool,
    gemma4: bool,
    gemma: bool,
    gemma4_moe: bool,
    qwen35_moe: bool,
    qwen35: bool,
    lfm3: bool,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> ArchCtx<'a> {
    fn new(g: &'a Gguf, arch: &'a str) -> Result<Self> {
        // DeepSeek V1: the llama skeleton (NORM/interleaved rope, no bias, no qk-norm) plus a
        // softmax-gated MoE (no top-k renormalization, shared expert summed in plain). See
        // docs/models/deepseek.md § Stage 1. All the divergent semantics are HARDCODED in the reference
        // loader (`src/models/deepseek.cpp`), not metadata-driven.
        let deepseek = arch == crate::arch::DEEPSEEK;
        // DeepSeek V3.2 IS deepseek2 plus the lightning indexer: the same absorbed MLA, the same
        // one-compressed-row KV geometry, the same group-limited MoE with router bias, the same
        // dense-lead threshold and the same YaRN. So `deepseek2` — which is what every one of those
        // gates reads, here and in `seam` — widens to cover it, exactly as `gemma4` widens over
        // `diffusion-gemma` and `qwen35` over `qwen35moe` below. `deepseek32` alone gates the parts
        // that genuinely differ (mandatory MLA / q_lora_rank / expert_gating_func, the indexer).
        let deepseek32 = arch == crate::arch::DEEPSEEK32;
        let deepseek2 = arch == crate::arch::DEEPSEEK2 || deepseek32;
        // DeepSeek V4 does NOT widen `deepseek2`, and that is the whole point: V4 is not MLA. It
        // has no `kv_lora_rank`, no `wk_b`/`wv_b` and no compressed-KV row, so every `deepseek2`
        // gate — the MLA mixer, `kv_row_elems`' 576-wide row, the f16-only cache, the group-limited
        // router — is wrong for it. Sharing is limited to the MoE block, the shared expert, the
        // Q-LoRA projection and generic plumbing, each of which is picked up by name below.
        let deepseek4 = arch == crate::arch::DEEPSEEK4;
        // llama4 (Scout etc.): shares the llama attention skeleton (NORM/interleaved rope, no bias,
        // converter-permuted q/k) but adds a 16-expert sigmoid top-1 MoE + iRoPE (per-layer NoPE) +
        // a weightless post-rope Q/K L2-norm. All the divergent semantics are HARDCODED for `llama4`
        // in the reference loader (`models/llama4.cpp`), not metadata-driven.
        let llama4 = arch == crate::arch::LLAMA4;
        // smollm3 is the llama block with a hardcoded NoPE step and nothing else (see
        // `arch::SMOLLM3`), so it gates only `no_rope_step` below; every llama4 gate stays off.
        let smollm3 = arch == crate::arch::SMOLLM3;
        // ernie4_5-moe is the dense ernie4_5 (llama) block with an FFN swapped in on its MoE
        // layers; it gates only the MoE parses below (`moe`, `n_layer_dense_lead`,
        // `moe_interleave_step`, `shexp_ff`, `optional_router_bias`).
        let ernie4_5_moe = arch == crate::arch::ERNIE4_5_MOE;
        let diffusion_gemma = arch == crate::arch::DIFFUSION_GEMMA;
        // diffusion-gemma's backbone IS gemma4's (heterogeneous per-layer dims, V-norm,
        // freq_factors, softcap) verbatim — see docs/models/diffusion-gemma.md — so it folds into the same
        // gate as every other gemma4-shared parse below. `diffusion_gemma` gates only what's
        // actually different (dual FFN, canvas/mask fields, encoder-scalar tensor name).
        let gemma4 = arch == crate::arch::GEMMA4 || diffusion_gemma;
        let gemma = arch == crate::arch::GEMMA3 || gemma4;
        // gemma4 MoE (26B-A4B): the same gemma4 backbone with a routed-expert FFN — structurally
        // identical to diffusion-gemma's dual FFN (dense GeGLU ∥ 128-expert MoE, fused `gate_up_exps`
        // + per-expert `down_exps` scale + router-input rmsnorm/scale, summed), minus the diffusion
        // decode. Detected by expert tensors on a plain `gemma4` arch (dense E2B/E4B carry none).
        // Gates the `FfnW::DiffusionMoe` FFN build via `dual_moe()`; every other gemma4-shared field
        // (attention, softcap, `layer_output_scale`) is unchanged.
        let gemma4_moe =
            arch == crate::arch::GEMMA4 && meta_u64(g, &format!("{arch}.expert_count"))?.is_some();
        // qwen35moe (Qwen3.6 MoE) runs the identical DeltaNet/full-attention skeleton as dense
        // qwen35 — `qwen35` gates every shared field below; `qwen35_moe` alone gates the FFN
        // shape (routed-expert bank + shared expert vs plain dense).
        let qwen35_moe = arch == crate::arch::QWEN35_MOE;
        let qwen35 = arch == crate::arch::QWEN35 || qwen35_moe;
        // LFM3 is its own skeleton (short-convolution layers between QK-normed, head-gated
        // attention layers); it gates only its own parses below and shares no other arch's flag.
        let lfm3 = arch == crate::arch::LFM3;
        Ok(Self {
            g,
            arch,
            deepseek,
            deepseek32,
            deepseek2,
            deepseek4,
            llama4,
            smollm3,
            ernie4_5_moe,
            diffusion_gemma,
            gemma4,
            gemma,
            gemma4_moe,
            qwen35_moe,
            qwen35,
            lfm3,
        })
    }

    /// The metadata key `k` of this architecture.
    fn mk(&self, k: &str) -> String {
        format!("{}.{k}", self.arch)
    }

    /// `{arch}.{k}` as an integer the file must carry.
    fn req_u64(&self, k: &str) -> Result<u64> {
        let g = self.g;
        let mk = |k: &str| self.mk(k);
        let key = mk(k);
        meta_u64(g, &key)?.with_context(|| format!("{key} missing"))
    }

    /// [`ArchCtx::req_u64`] as a model dimension ([`positive_model_dimension`]).
    fn req_dim(&self, k: &str) -> Result<usize> {
        let mk = |k: &str| self.mk(k);
        positive_model_dimension(&mk(k), self.req_u64(k)?)
    }

    /// `{arch}.{k}` as a float the file must carry.
    fn req_f32(&self, k: &str) -> Result<f32> {
        let g = self.g;
        let mk = |k: &str| self.mk(k);
        let key = mk(k);
        meta_f64(g, &key)?
            .map(|v| v as f32)
            .with_context(|| format!("{key} missing"))
    }

    /// `(head_dim, rope_dim, head_dim_swa, rope_dim_swa)`: gemma4's sliding-window layers have
    /// their own, every other arch repeats the full layers'.
    fn swa_head_dims(
        &self,
        head_dim: usize,
        rope_dim: usize,
    ) -> Result<(usize, usize, usize, usize)> {
        let Self { g, gemma4, .. } = *self;
        let mk = |k: &str| self.mk(k);
        let (head_dim, rope_dim, head_dim_swa, rope_dim_swa) = if gemma4 {
            let hd_full = head_dim;
            let swa_key = mk("attention.key_length_swa");
            let hd_swa = match meta_u64(g, &swa_key)? {
                Some(value) => positive_model_dimension(&swa_key, value)?,
                None => hd_full,
            };
            let rd_full = rope_dim;
            let rd_swa_key = mk("rope.dimension_count_swa");
            let rd_swa = rope_dimension_count(
                &rd_swa_key,
                meta_u64(g, &rd_swa_key)?.unwrap_or(hd_swa as u64),
                hd_swa,
            )?;
            (hd_full, rd_full, hd_swa, rd_swa)
        } else {
            (head_dim, rope_dim, head_dim, rope_dim)
        };
        Ok((head_dim, rope_dim, head_dim_swa, rope_dim_swa))
    }

    /// LFM3's `(swa_layers, shortconv_l_cache)`, with the checks on its layer layout; empty and
    /// zero on every other arch.
    fn lfm3_extras(&self, n_layer: usize, shortconv_layers: &[bool]) -> Result<(Vec<bool>, usize)> {
        let Self { g, lfm3, .. } = *self;
        let mk = |k: &str| self.mk(k);
        let req_dim = |k: &str| self.req_dim(k);
        // LFM3 extras, read as `lfm3.cpp::load_arch_hparams` reads them.
        let (swa_layers, shortconv_l_cache) = if lfm3 {
            // A file declaring `attention.causal = false` is the non-causal "d1" variant, whose
            // full-attention layers read the prompt both ways with no cache at all — a different
            // model from the causal one this port runs.
            if meta_bool(g, &mk("attention.causal"))? == Some(false) {
                bail!(
                    "{} = false (the non-causal LFM3 variant) is not supported",
                    mk("attention.causal")
                );
            }
            let key = mk("attention.sliding_window_pattern");
            let swa: Vec<bool> = g
                .metadata()
                .get(&key)
                .and_then(MetaValue::as_arr)
                .with_context(|| format!("{key} missing or not an array"))?
                .iter()
                .map(|v| match v {
                    MetaValue::Bool(b) => Ok(*b),
                    other => bail!("{key} holds {other:?}, not a bool"),
                })
                .collect::<Result<_>>()?;
            if swa.len() != n_layer {
                bail!("{key} has {} entries for {n_layer} layers", swa.len());
            }
            if !swa.iter().any(|&w| w) {
                bail!("LFM3 requires sliding window attention layers; {key} marks none");
            }
            // `lfm3.cpp::load_arch_tensors` creates `rope_freqs` as a required tensor on the
            // first full-attention layer (window layers take none), so a file with a full layer
            // and no divisors is refused there rather than roped without them.
            let full_layer = (0..n_layer).find(|&l| !shortconv_layers[l] && !swa[l]);
            if let Some(l) = full_layer {
                if !g.tensors().iter().any(|t| t.name == "rope_freqs.weight") {
                    bail!(
                        "LFM3 full-attention layer {l} needs rope_freqs.weight, which is missing"
                    );
                }
            }
            let l_cache = req_dim("shortconv.l_cache")?;
            if l_cache < 2 {
                bail!(
                    "{} = {l_cache}: the short convolution needs a history",
                    mk("shortconv.l_cache")
                );
            }
            (swa, l_cache)
        } else {
            (Vec::new(), 0)
        };
        Ok((swa_layers, shortconv_l_cache))
    }

    /// diffusion-gemma's `(canvas_length, mask_token_id)`; zero on every other arch.
    fn diffusion_canvas(&self) -> Result<(usize, u32)> {
        let Self {
            g, diffusion_gemma, ..
        } = *self;
        // diffusion-gemma's canvas/mask keys sit at the TOP level (`diffusion.*` /
        // `tokenizer.ggml.*`), not namespaced under `{arch}.*` like everything else above —
        // matches the reference loader (`diffusion-gemma.cpp: load_arch_hparams`) verbatim.
        let canvas_length = if diffusion_gemma {
            let cl = meta_u64(g, "diffusion.canvas_length")?.context("diffusion.canvas_length")?
                as usize;
            if cl == 0 {
                bail!("DiffusionGemma requires a positive diffusion.canvas_length");
            }
            cl
        } else {
            0
        };
        let mask_token_id = if diffusion_gemma {
            meta_u32(g, "tokenizer.ggml.mask_token_id")?.unwrap_or(4)
        } else {
            0
        };
        Ok((canvas_length, mask_token_id))
    }

    /// diffusion-gemma's entropy-bound sampler parameters, in the order of the `Config::eb_*`
    /// fields; zero on every other arch.
    fn diffusion_sampler(&self) -> Result<(usize, f32, f32, f32, usize, f32)> {
        let Self {
            g, diffusion_gemma, ..
        } = *self;
        // Entropy-bound sampler params (`diffusion.eb_*`), fallbacks matching
        // `diffusion-cli.cpp`'s `meta_f`/`meta_i` defaults exactly.
        let (
            eb_max_steps,
            eb_t_min,
            eb_t_max,
            eb_entropy_bound,
            eb_stability_threshold,
            eb_confidence_threshold,
        ) = if diffusion_gemma {
            (
                meta_u64(g, "diffusion.eb_max_steps")?.unwrap_or(48) as usize,
                meta_f64(g, "diffusion.eb_t_min")?.unwrap_or(0.4) as f32,
                meta_f64(g, "diffusion.eb_t_max")?.unwrap_or(0.8) as f32,
                meta_f64(g, "diffusion.eb_entropy_bound")?.unwrap_or(0.1) as f32,
                meta_u64(g, "diffusion.eb_stability_threshold")?.unwrap_or(1) as usize,
                meta_f64(g, "diffusion.eb_confidence_threshold")?.unwrap_or(0.005) as f32,
            )
        } else {
            (0, 0.0, 0.0, 0.0, 0, 0.0)
        };
        Ok((
            eb_max_steps,
            eb_t_min,
            eb_t_max,
            eb_entropy_bound,
            eb_stability_threshold,
            eb_confidence_threshold,
        ))
    }

    /// The period of the sliding-window layer pattern; `0` where the arch has no period.
    fn swa_pattern(&self, swa_window: usize, n_layer: usize) -> Result<usize> {
        let Self {
            g, deepseek4, lfm3, ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        // deepseek4 keeps `swa_pattern` at 0: the field means "every p-th layer is FULL", and V4
        // has no full layers (`set_swa_pattern(0)`). `Config::is_swa_layer` special-cases the arch
        // instead — reading `attention.sliding_window_pattern` here would invent a period the file
        // does not declare and make five layers in six look full.
        // LFM3 names each layer instead (`swa_layers` below), so it has no period either.
        let swa_pattern = if swa_window == 0 || deepseek4 || lfm3 {
            0
        } else if let Some(arr) = g
            .metadata()
            .get(&mk("attention.sliding_window_pattern"))
            .and_then(MetaValue::as_arr)
        {
            let pattern = arr
                .iter()
                .position(|v| matches!(v, MetaValue::Bool(false)))
                .map(|i| i + 1)
                .unwrap_or(6);
            check_swa_pattern_periodic(
                &mk("attention.sliding_window_pattern"),
                arr,
                n_layer,
                pattern,
            )?;
            pattern
        } else {
            meta_u64(g, &mk("attention.sliding_window_pattern"))?.unwrap_or(6) as usize
        };
        Ok(swa_pattern)
    }

    /// gemma4's `(final_softcap, n_embd_per_layer, n_layer_kv_from_start)`; `(0.0, 0, n_layer)` on
    /// every other arch.
    fn gemma4_keys(&self, n_layer: usize) -> Result<(f32, usize, usize)> {
        let Self { g, gemma4, .. } = *self;
        let mk = |k: &str| self.mk(k);
        let final_softcap = if gemma4 {
            meta_f64(g, &mk("final_logit_softcapping"))?.unwrap_or(0.0) as f32
        } else {
            0.0
        };
        let n_embd_per_layer = if gemma4 {
            meta_u64(g, &mk("embedding_length_per_layer_input"))?.unwrap_or(0) as usize
        } else {
            0
        };
        let n_layer_kv_from_start = if gemma4 {
            let key = mk("attention.shared_kv_layers");
            let shared = meta_u64(g, &key)?.unwrap_or(0) as usize;
            let own = n_layer.saturating_sub(shared);
            // `kv_src_layer` points an SWA shared layer at the own-KV layer BEFORE the last one,
            // so any sharing needs at least that many own-KV layers or the index underflows.
            if shared > 0 && own < 2 {
                bail!("{key} = {shared} leaves {own} of {n_layer} layers with their own KV");
            }
            own
        } else {
            n_layer
        };
        Ok((final_softcap, n_embd_per_layer, n_layer_kv_from_start))
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Config {
    /// Whether layer `il` uses sliding-window (vs full) attention. gemma interleaves SWA with full
    /// attention on a fixed period, LFM3 names each layer in [`Config::swa_layers`]; every other
    /// model is always full.
    ///
    /// deepseek4 is neither: `deepseek4.cpp::load_arch_hparams` calls `set_swa_pattern(0)`, whose
    /// `n_pattern == 0 || …` arm marks EVERY layer sliding-window. `swa_pattern` cannot express
    /// that — it names the period at which a layer is FULL, and V4 has no full layers — so the arch
    /// is checked directly. Its long-range recall comes from the compressed caches instead
    /// ([`Config::layer_compress_ratio`]), not from a wider window on some layers.
    pub fn is_swa_layer(&self, il: usize) -> bool {
        if self.deepseek4 {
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
    /// n_layer_kv_from_start`) reuse an earlier layer's cache instead. `true` for every layer of a
    /// non-sharing model.
    pub fn has_own_kv(&self, il: usize) -> bool {
        il < self.n_layer_kv_from_start
    }

    /// The cache layer whose K/V layer `il` attends to. For an own-KV layer that's `il` itself; for a
    /// gemma4 E2B shared layer it's `n_layer_kv_from_start - (2 if SWA else 1)` (matching llama.cpp's
    /// gemma3n/gemma4 reuse: SWA shared layers reuse the last own SWA layer, full the last own full).
    pub fn kv_src_layer(&self, il: usize) -> usize {
        if self.has_own_kv(il) {
            il
        } else {
            self.n_layer_kv_from_start - if self.is_swa_layer(il) { 2 } else { 1 }
        }
    }

    /// The largest per-layer head_dim / n_kv across all layers — used to size shared activation and
    /// KV scratch that's reused across layers of differing width (gemma4).
    pub fn max_head_dim(&self) -> usize {
        self.head_dim.max(self.head_dim_swa)
    }
    pub fn max_n_kv(&self) -> usize {
        self.n_kv.max(self.n_kv_swa)
    }

    /// Whether layer `il` SKIPS rope (a NoPE layer: llama4 iRoPE's global-attention layers, or
    /// smollm3's). `false` for every model with `no_rope_step == 0`.
    pub fn is_nope_layer(&self, il: usize) -> bool {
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
    /// LFM3: whether layer `il` is a gated short-convolution layer (vs attention). `false` for
    /// every layer of every other arch.
    pub fn is_shortconv_layer(&self, il: usize) -> bool {
        self.shortconv_layers.get(il).copied().unwrap_or(false)
    }

    /// Whether layer `il` keeps a fixed-size recurrent state instead of a per-token KV cache: a
    /// qwen35 gated-DeltaNet layer or an LFM3 short-convolution layer. That state lives in the
    /// layer's two cache slots ([`Config::recurrent_state_elems`]), cannot be rewound to a shorter
    /// prefix, and is what every session path that reuses or rewinds a cache must reset instead.
    pub fn is_recurrent_layer(&self, il: usize) -> bool {
        (self.qwen35 && !self.is_qwen35_attn_layer(il)) || self.is_shortconv_layer(il)
    }

    /// Whether any layer keeps a recurrent state ([`Config::is_recurrent_layer`]).
    pub fn has_recurrent_state(&self) -> bool {
        (0..self.n_layer).any(|il| self.is_recurrent_layer(il))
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
            || (self.deepseek4 && (0..self.n_layer).any(|il| self.layer_compress_ratio(il) != 0))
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
        } else if self.is_recurrent_layer(il) {
            Some((
                (self.ssm_d_conv - 1) * self.q35_conv_channels(),
                self.q35_num_v_heads() * self.q35_head_k_dim() * self.q35_head_v_dim(),
            ))
        } else {
            None
        }
    }

    /// [`Config::from_gguf_with_rope`] with `rope.scaling = file`: the file's own rope, as every
    /// model loaded before run-time scaling existed.
    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        Self::from_gguf_with_rope(g, &RopeCfg::default())
    }

    /// [`Config::from_gguf`] with the run-time rope scaling `rope` asks for
    /// (`Config::apply_rope_opt_in`). The loader's entry point: every model an engine
    /// configuration loads goes through here.
    pub fn from_gguf_with_rope(g: &Gguf, rope: &RopeCfg) -> Result<Config> {
        let mut cfg = Self::from_gguf_file(g)?;
        cfg.apply_rope_opt_in(g, rope)?;
        Ok(cfg)
    }

    /// Parse the model config purely from GGUF metadata + tensor shapes — no GPU/Vulkan, no weight
    /// upload. The single source of truth for both the GPU loader (`Llama::load_opt`) and the
    /// CPU-only loader (`SeamModel::load`). `eos_ids` holds only the GGUF `eos` here; chat-end
    /// markers (`<|im_end|>` …) are appended once a tokenizer exists (see `add_chat_eos`).
    fn from_gguf_file(g: &Gguf) -> Result<Config> {
        let arch = g
            .metadata()
            .str("general.architecture")
            .unwrap_or("")
            .to_string();
        let qk_norm = match arch.as_str() {
            // llama4 has no LEARNED q/k-norm weights; its weightless per-head L2-norm on Q/K is
            // applied AFTER rope (see `kq_l2norm` below), not via the qwen3-style QkNormRope.
            // bitnet (BitNet b1.58) is the llama skeleton + SubLN (two extra RMSNorms, gated by
            // `sub_norm` below) — no learned q/k-norm, like llama/qwen2.
            crate::arch::LLAMA
            | crate::arch::LLAMA4
            | crate::arch::QWEN2
            | crate::arch::DEEPSEEK
            | crate::arch::DEEPSEEK2
            | crate::arch::DEEPSEEK32
            | crate::arch::DEEPSEEK4
            | crate::arch::BITNET
            | crate::arch::BITNET_B158
            | crate::arch::SMOLLM3
            | crate::arch::ERNIE4_5
            | crate::arch::ERNIE4_5_MOE => false,
            crate::arch::QWEN3
            | crate::arch::QWEN3_MOE
            | crate::arch::GEMMA3
            | crate::arch::GEMMA4
            | crate::arch::DIFFUSION_GEMMA
            | crate::arch::LFM3 => true,
            // qwen35's full-attention layers are qk-normed like qwen3/gemma (see `docs/models/qwen35.md`).
            // Kept as its own match arm (rather than folded into `arch::TRANSFORMER` above) because
            // `qwen35` gates a handful of qwen35-only fields below it; the error message renders
            // both lists so the supported set can't drift from the match arms above. `QWEN35_MOE`
            // (Qwen3.6 MoE) shares the exact same attention/qk-norm shape as dense `QWEN35` — only
            // its FFN differs (see the `moe`/`shexp_ff` parses below).
            crate::arch::QWEN35 | crate::arch::QWEN35_MOE => true,
            other => bail!(
                "infr-llama supports architecture={} (plus {}|{}), got {other:?}",
                crate::arch::TRANSFORMER.join("|"),
                crate::arch::QWEN35,
                crate::arch::QWEN35_MOE,
            ),
        };
        // Qwen2/2.5 keep the HF rotate-half q/k row order (see the `permute_qk_neox` field doc).
        // Their q/k/v projection biases are found by `qkv_projection_biases` below, as every
        // arch's are.
        // bitnet, like qwen2, uses NEOX rope (llama.cpp maps LLM_ARCH_BITNET to LLAMA_ROPE_TYPE_NEOX)
        // and its GGUF keeps attn_q/attn_k in HF rotate-half order — permute the rows at load so the
        // no-qknorm interleaved `Op::Rope` reproduces NEOX (see the `permute_qk_neox` field doc).
        let permute_qk_neox = arch == crate::arch::QWEN2 || crate::arch::is_bitnet(&arch);
        // bitnet (BitNet b1.58) SubLN: two extra RMSNorms per layer — `attn_sub_norm` on the
        // concatenated-heads attention output BEFORE the o-projection, and `ffn_sub_norm` on the
        // FFN intermediate BEFORE `ffn_down`. Gates both the extra weight loads and the graph ops.
        let sub_norm = crate::arch::is_bitnet(&arch);
        let cx = ArchCtx::new(g, &arch)?;
        let ArchCtx {
            deepseek,
            deepseek32,
            deepseek2,
            deepseek4,
            llama4,
            ernie4_5_moe,
            diffusion_gemma,
            gemma4,
            gemma,
            gemma4_moe,
            qwen35_moe,
            qwen35,
            lfm3,
            ..
        } = cx;
        let mk = |k: &str| format!("{arch}.{k}");
        let (q_lora_rank, kv_lora_rank, key_length_mla, value_length_mla, qk_rope_dim) =
            cx.mla_keys()?;
        let (expert_gating_func, expert_weights_norm, rope_yarn_log_mul) = cx.moe_gating_keys()?;
        // The model's trained context length (its default max context). Default 8192 if absent.
        let n_ctx_train = declared_context_length(g, &arch)?;
        let yarn_file = Yarn::declared(g, &arch, n_ctx_train)?;
        let (
            rope_scaling_yarn,
            rope_scaling_factor,
            rope_scaling_orig_ctx,
            rope_attn_factor,
            rope_yarn_beta_fast,
            rope_yarn_beta_slow,
        ) = cx.rope_scaling(n_ctx_train, yarn_file)?;
        // Only the generic archs read it; DeepSeek ramps in full.
        let rope_yarn_ext_factor = yarn_file.map_or(0.0, |y| y.ext_factor);
        let rope_linear_factor = gemma3_linear_factor(g, &arch)?;
        cx.check_mla_rope(
            rope_scaling_yarn,
            rope_scaling_factor,
            rope_yarn_log_mul,
            rope_attn_factor,
        )?;
        let (head_k_mla, v_head_dim) =
            cx.mla_head_dims(key_length_mla, value_length_mla, qk_rope_dim)?;
        let (n_expert_groups, n_expert_groups_used) = cx.expert_groups()?;
        let (indexer_n_head, indexer_head_size, indexer_top_k) = cx.indexer_keys()?;
        // The indexer's `k_norm` is a real (mean-centred) LayerNorm and `deepseek32.cpp` hardcodes
        // `hparams.f_norm_eps = 1e-6` for it — a SEPARATE epsilon from `f_norm_rms_eps` (`rms_eps`
        // below), which stays whatever the GGUF declares.
        let norm_eps = if deepseek32 { 1e-6 } else { 0.0 };
        let n_layer_all = meta_u64(g, &mk("block_count"))?.context("block_count")? as usize;
        // MTP/NextN (Qwen3.5/3.6, issue #33 — see docs/models/mtp.md): `{arch}.nextn_predict_layers`
        // extra decoder block(s) appended AFTER the trunk — `block_count` INCLUDES them. Ported
        // from the reference loader's `hparams.n_layer_nextn`
        // (`llama.cpp/src/models/qwen35.cpp::load_arch_hparams`). The confirmed 4B MTP GGUF sets
        // `block_count=33`/`nextn_predict_layers=1`: the trunk is 32 layers and `blk.32` is the
        // MTP head — without this split, `n_layer` below would include it and the trunk layer
        // loop (`seam.rs`'s `wload`) would misclassify `blk.32` as a gated-DeltaNet layer
        // (`(32+1) % full_attn_interval != 0`) and fail on missing `ssm_*` tensors.
        let n_layer_nextn = meta_u64(g, &mk("nextn_predict_layers"))?.unwrap_or(0) as usize;
        // The bail exists because a NextN block that is NOT split off the trunk gets fed to the
        // per-layer loop as if it were an ordinary block, and then either fails on missing tensors
        // or (worse) misreads the ones it finds. It is not "MTP is unimplemented": qwen35 splits
        // and USES the block, and `deepseek32` splits and SKIPS it, which is exactly what
        // `deepseek32.cpp::load_arch_tensors` does with its `i >= n_layer` → `TENSOR_SKIP` arm. So
        // the arch list here is "arches that handle the split", and an arch missing from it still
        // fails loudly rather than silently.
        if n_layer_nextn > 0
            && arch != crate::arch::QWEN35
            && arch != crate::arch::QWEN35_MOE
            && !deepseek32
        {
            bail!(
                "{arch}.nextn_predict_layers is only supported on arch={}|{}|{} (MTP/NextN); got \
                 nextn_predict_layers={n_layer_nextn} on arch={arch:?}",
                crate::arch::QWEN35,
                crate::arch::QWEN35_MOE,
                crate::arch::DEEPSEEK32,
            );
        }
        // The reference caps qwen35 at a single MTP block (`GGML_ASSERT(hparams.n_layer_nextn ==
        // 1)` in `graph_mtp`'s ctor) — mirrored here so an unsupported wider value fails loudly
        // instead of silently misreading the tensor layout. deepseek32 has no such cap: it never
        // builds an MTP graph, so any count simply means that many trailing blocks are skipped
        // (`deepseek32.cpp` asserts only `n_layer_nextn < n_layer_all`, which is the next check).
        if n_layer_nextn > 1 && !deepseek32 {
            bail!(
                "qwen35 MTP: nextn_predict_layers={n_layer_nextn} > 1 not supported (the \
                 reference implementation caps at a single MTP block — see docs/models/mtp.md)",
            );
        }
        if n_layer_nextn >= n_layer_all {
            bail!(
                "{arch} NextN: nextn_predict_layers={n_layer_nextn} must be < block_count={n_layer_all}",
            );
        }
        let n_layer = n_layer_all - n_layer_nextn;
        let full_attn_interval = cx.full_attn_interval()?;
        // A layout infr cannot place is refused here, before any per-layer key is read against
        // the periodic layout: a file whose `head_count_kv` zeros follow its own recurrent layers
        // would otherwise be refused for a zero on an "attention" layer, naming the wrong key.
        if qwen35 {
            check_recurrent_layers(
                g,
                &mk("attention.recurrent_layers"),
                n_layer_all,
                n_layer,
                full_attn_interval,
            )?;
        }
        // ── DeepSeek V4 hyperparameters (`deepseek4.cpp::load_arch_hparams`) ──────────────────
        // Everything here is read with a plain `get_key` in the reference, so absence is a broken
        // file rather than an older revision to default around: V4 shipped with all of them.
        let (o_group_count, o_lora_rank, hc_mult, hc_sinkhorn_iters, hash_layer_count) =
            cx.v4_counts()?;
        let (compress_rope_theta, hc_eps) = cx.v4_floats()?;
        let req_dim = |k: &str| cx.req_dim(k);
        let compress_ratios = cx.compress_ratios(n_layer)?;
        let (swiglu_clamp_exp, swiglu_clamp_shexp) = cx.swiglu_clamps(n_layer_all, n_layer)?;
        cx.check_v4_keys(expert_gating_func)?;
        // V4 keeps deepseek2's Q-LoRA shape (`wq_a → q_a_norm → wq_b`) and nothing else of MLA, so
        // it reads `q_lora_rank` here rather than through the MLA tuple above — which is gated on
        // `deepseek2` and also parses `kv_lora_rank` and the two MLA head lengths, none of which
        // exist in a V4 file. Mandatory, like `deepseek32`'s: there is no lite variant.
        let q_lora_rank = if deepseek4 {
            req_dim("attention.q_lora_rank")?
        } else {
            q_lora_rank
        };
        let is_lite = cx.is_lite();
        let n_embd = meta_u64(g, &mk("embedding_length"))?.context("embedding_length")? as usize;
        let n_head = positive_model_dimension(
            &mk("attention.head_count"),
            meta_u64(g, &mk("attention.head_count"))?.context("head_count")?,
        )?;
        let ff_key = mk("feed_forward_length");
        let n_ff_layers: Vec<usize> = match g.metadata().get(&ff_key) {
            Some(MetaValue::Arr(arr)) => {
                // `llama-model.cpp` reads it with `get_key_or_arr(.., n_layer_all)`, which throws
                // "wrong array length" unless the array has exactly `block_count` entries.
                check_per_layer_len(&ff_key, arr.len(), n_layer_all)?;
                let mut widths = Vec::with_capacity(arr.len());
                for (i, v) in arr.iter().enumerate() {
                    let w = match v {
                        MetaValue::U64(n) => *n,
                        MetaValue::I64(n) if *n >= 0 => *n as u64,
                        MetaValue::I64(n) => {
                            bail!(
                                "{ff_key}[{i}] is negative ({n}), expected a non-negative integer"
                            )
                        }
                        other => bail!(
                            "{ff_key}[{i}] is {}, not a non-negative integer",
                            meta_value_kind(other)
                        ),
                    };
                    widths.push(w as usize);
                }
                widths
            }
            Some(_) => {
                let ff = meta_u64(g, &ff_key)?.expect("key present");
                vec![ff as usize; n_layer]
            }
            None if qwen35_moe => {
                // qwen35moe (Qwen3.6 MoE, routed-expert FFN on every layer) carries NO top-level
                // `feed_forward_length` — there's no dense `ffn_*` tensor anywhere in the GGUF, only
                // the routed bank (`ffn_*_exps`, sized by `expert_feed_forward_length` — parsed into
                // `MoeConfig` below) and the optional Qwen2-MoE-style shared expert (`ffn_*_shexp`,
                // sized by `expert_shared_feed_forward_length` — see `shexp_ff`). `n_ff`/`n_ff_layers`
                // only size the shared dense-FFN-SHAPED scratch (`gbuf`/`ubuf`/`actbuf` in
                // `seam::runner`), which the shared-expert branch reuses at ITS width; 0 (no scratch
                // needed) if the model has no shared expert either.
                let shexp =
                    meta_u64(g, &mk("expert_shared_feed_forward_length"))?.unwrap_or(0) as usize;
                vec![shexp; n_layer]
            }
            None if deepseek4 => {
                // V4 has no dense FFN on any layer — no dense lead, every layer routed — so its GGUF
                // need not carry `feed_forward_length` at all, and `load_arch_hparams` never reads one.
                // As for qwen35moe above, `n_ff`/`n_ff_layers` only size the dense-FFN-SHAPED scratch
                // the shared-expert branch reuses at ITS width, which for DeepSeek is
                // `expert_feed_forward_length * expert_shared_count` (see `shexp_ff` below). Both keys
                // were required in the deepseek4 block above, so neither fallback here can fire.
                let n_ff_exp =
                    meta_u64(g, &mk("expert_feed_forward_length"))?.unwrap_or(0) as usize;
                let n_shared = meta_u64(g, &mk("expert_shared_count"))?.unwrap_or(0) as usize;
                vec![n_ff_exp * n_shared; n_layer]
            }
            None => {
                bail!("{ff_key} missing (and not an array)");
            }
        };
        let n_ff = n_ff_layers.iter().copied().max().unwrap_or(0);
        let moe = cx.moe(
            n_layer,
            n_ff,
            n_expert_groups,
            n_expert_groups_used,
            expert_gating_func,
            expert_weights_norm,
        )?;
        let head_dim = if deepseek2 {
            key_length_mla
        } else {
            let key = mk("attention.key_length");
            match meta_u64(g, &key)? {
                Some(value) => positive_model_dimension(&key, value)?,
                // The reference's default (`llama_model::load_hparams`), which truncates: fewer
                // embedding columns than heads leaves no head dimension at all.
                None if n_embd < n_head => bail!(
                    "{} = {n_embd} gives {} = {n_head} heads no head dimension (and {key} is \
                     absent)",
                    mk("embedding_length"),
                    mk("attention.head_count"),
                ),
                None => n_embd / n_head,
            }
        };
        let rope_theta = meta_f64(g, &mk("rope.freq_base"))?
            .map(|f| f as f32)
            // qwen35's GGUF sets this explicitly (1e7); the fallback only matters if it's absent.
            .unwrap_or(if qwen35 { 1e7 } else { 10000.0 });
        let rms_eps = meta_f64(g, &mk("attention.layer_norm_rms_epsilon"))?.map(|f| f as f32);
        // `lfm3.cpp::load_arch_hparams` reads the epsilon with a plain `get_key`: required there.
        if lfm3 && rms_eps.is_none() {
            bail!("{} missing", mk("attention.layer_norm_rms_epsilon"));
        }
        // qwen35's old seam (`Cfg::from_gguf`) defaults this to 1e-6, not the generic 1e-5.
        let rms_eps = rms_eps.unwrap_or(if qwen35 { 1e-6 } else { 1e-5 });
        // deepseek4 reads `attention.sliding_window` with a plain `get_key` — its raw attention is
        // sliding-window on EVERY layer, so the window is not optional decoration there.
        // LFM3 reads it with a plain `get_key` too: every LFM3 mixes window and full layers.
        let swa_window = if deepseek4 || lfm3 {
            req_dim("attention.sliding_window")?
        } else if gemma {
            meta_u64(g, &mk("attention.sliding_window"))?.unwrap_or(0) as usize
        } else {
            0
        };
        let swa_pattern = cx.swa_pattern(swa_window, n_layer)?;
        // gemma3's SWA layers rope at a SMALLER base than its full layers, which is what this
        // field is for. deepseek4's sliding-window layers do not: a ratio-0 layer ropes at the
        // plain `rope_theta`, and the compressed tiers use `compress_rope_theta` (a separate field)
        // — so V4 keeps them equal rather than picking up gemma's 10000 fallback.
        let swa_rope_theta = if lfm3 {
            // Required, as `lfm3.cpp` reads it with a plain `get_key`.
            meta_f64(g, &mk("rope.freq_base_swa"))?
                .with_context(|| format!("{} missing", mk("rope.freq_base_swa")))?
                as f32
        } else if swa_window > 0 && !deepseek4 {
            meta_f64(g, &mk("rope.freq_base_swa"))?
                .map(|f| f as f32)
                .unwrap_or(10000.0)
        } else {
            rope_theta
        };
        let kv_key = mk("attention.head_count_kv");
        let head_key = mk("attention.head_count");
        let (n_kv, n_kv_swa, shortconv_layers) = if deepseek2 {
            // DeepSeek2 MLA: one key head shared by all query heads.
            (1, 1, Vec::new())
        } else if lfm3 {
            // LFM3's `attention.head_count_kv` is a per-layer array whose zeros are the
            // short-convolution layers (`lfm3.cpp`: `is_recr = n_head_kv(il) == 0`); the
            // attention layers' shared count is the model's `n_kv`.
            let (n_kv, shortconv) = lfm3_layer_kinds(g, &kv_key, n_layer, &head_key, n_head)?;
            (n_kv, n_kv, shortconv)
        } else if gemma4 {
            let (full, swa) = gemma4_kv_heads(
                g,
                &kv_key,
                n_layer,
                |il| periodic_swa_layer(il, swa_window, swa_pattern),
                &head_key,
                n_head,
            )?;
            (full, swa, Vec::new())
        } else {
            let n_kv = kv_head_count(
                g,
                &kv_key,
                n_layer_all,
                // A qwen35 file's trailing NextN entries are not held to the trunk's count: what
                // a converter writes there is not known from any real file.
                |il| {
                    !qwen35
                        || (il < n_layer
                            && !qwen35_recurrent_block(il, n_layer, full_attn_interval))
                },
                &head_key,
                n_head,
            )?;
            (n_kv, n_kv, Vec::new())
        };
        let rope_dim = if deepseek2 {
            qk_rope_dim
        } else {
            let key = mk("rope.dimension_count");
            rope_dimension_count(
                &key,
                meta_u64(g, &key)?.unwrap_or(head_dim as u64),
                head_dim,
            )?
        };
        let (head_dim, rope_dim, head_dim_swa, rope_dim_swa) =
            cx.swa_head_dims(head_dim, rope_dim)?;
        refuse_unapplied_rope(
            g,
            &arch,
            RopeReads {
                deepseek2,
                deepseek4,
                gemma4,
                qwen35,
                yarn: yarn_file.is_some(),
                linear: rope_linear_factor != 1.0,
                head_dim,
                swa_base: lfm3 || (swa_window > 0 && !deepseek4),
            },
            rope_dim,
            rope_theta,
        )?;
        // The attention's rows are `heads x head dimension` wide, and the graph's ops carry those
        // widths as `u32`; the KV rows are no wider, since a KV head count divides the head count.
        let key_length = if deepseek2 {
            "attention.key_length_mla"
        } else {
            "attention.key_length"
        };
        for (key, dim) in [
            (mk(key_length), head_dim),
            (mk("attention.key_length_swa"), head_dim_swa),
        ] {
            let row = n_head.checked_mul(dim).map(u32::try_from);
            if !matches!(row, Some(Ok(_))) {
                bail!(
                    "{head_key} = {n_head} heads of head dimension {dim} ({key}) make a row \
                     that does not fit 32 bits"
                );
            }
        }
        let (final_softcap, n_embd_per_layer, n_layer_kv_from_start) = cx.gemma4_keys(n_layer)?;
        let eos = meta_u32(g, "tokenizer.ggml.eos_token_id")?.unwrap_or(2);
        // vocab = token_embd rows (GGUF shape `[n_embd, vocab]`) — read from the tensor header, no load.
        let vocab = g
            .tensors()
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.shape.last().copied())
            .context("token_embd.weight shape")?;
        let (ssm_d_conv, ssm_d_state, ssm_d_inner, ssm_n_group, ssm_dt_rank) = cx.ssm_dims()?;
        let rope_sections: [u32; 4] = if qwen35 {
            qwen35_rope_sections(g, &arch)?
        } else {
            [0u32; 4]
        };
        let attn_out_gate = qwen35;
        let hadamard = crate::hadamard::PrismHadamard::from_gguf(
            g,
            &arch,
            n_layer,
            n_embd,
            (ssm_d_inner, ssm_dt_rank, ssm_n_group),
        )?;
        let (swa_layers, shortconv_l_cache) = cx.lfm3_extras(n_layer, &shortconv_layers)?;
        let sandwich_norm = gemma || (lfm3 && lfm3_sandwich_norm(g, n_layer)?);
        // DeepSeek: first N layers are dense FFN, the rest are MoE.
        // ernie4_5-moe reads the same key, optional (`ernie4-5.cpp::load_arch_hparams`).
        let n_layer_dense_lead = if deepseek || deepseek2 || ernie4_5_moe {
            meta_u64(g, &mk("leading_dense_block_count"))?.unwrap_or(0) as usize
        } else {
            0
        };
        // Shared-expert FFN width. qwen35moe reads `expert_shared_feed_forward_length`; llama4 has
        // NO such key — its shared expert is the SAME width as a routed expert
        // (`models/llama4.cpp`: `n_ff_shexp = n_ff_exp`). DeepSeek's shared expert is
        // `n_ff_exp * n_expert_shared` wide (llama.cpp fuses `n_expert_shared` experts into one
        // wider branch — see docs/models/deepseek.md § Stage 1). `0` = no shared expert.
        // ernie4_5-moe reads `expert_shared_feed_forward_length` as qwen35moe does (optional, 0 = no
        // shared expert) and sums the branch in with no gate.
        let shexp_ff = if qwen35_moe || ernie4_5_moe {
            meta_u64(g, &mk("expert_shared_feed_forward_length"))?.unwrap_or(0) as usize
        } else if llama4 {
            moe.map(|m| m.n_ff_exp).unwrap_or(0)
        } else if deepseek || deepseek2 || deepseek4 {
            let n_shared = meta_u64(g, &mk("expert_shared_count"))?.unwrap_or(0) as usize;
            moe.map(|m| m.n_ff_exp * n_shared).unwrap_or(0)
        } else {
            0
        };
        // llama4 shared expert is summed in PLAIN (no per-token gate); qwen35moe gates by sigmoid.
        // DeepSeek's shared expert is also plain-summed (no gate).
        let shexp_gated = qwen35_moe;
        let (moe_interleave_step, no_rope_step, kq_l2norm) = cx.interleave_step(moe)?;
        let (canvas_length, mask_token_id) = cx.diffusion_canvas()?;
        let (
            eb_max_steps,
            eb_t_min,
            eb_t_max,
            eb_entropy_bound,
            eb_stability_threshold,
            eb_confidence_threshold,
        ) = cx.diffusion_sampler()?;
        refuse_unapplied_weight_scales(g, &arch, gemma4_moe || diffusion_gemma)?;
        let qkv_bias = qkv_projection_biases(g, &arch, n_layer)?;
        // See `Config::faithful_ctx_limit`.
        let ctx_limit = (llama4 && no_rope_step > 0).then_some(LLAMA4_ATTN_CHUNK - 1);
        let (attn_temp_scale, attn_temp_floor_scale) = cx.attn_temperature()?;
        let cfg = Config {
            n_layer,
            n_head,
            n_kv,
            n_embd,
            n_ff,
            n_ff_layers,
            n_embd_per_layer,
            n_layer_kv_from_start,
            head_dim,
            rope_dim,
            rope_theta,
            rms_eps,
            vocab,
            eos,
            eos_ids: vec![eos],
            qk_norm,
            qkv_bias,
            permute_qk_neox,
            rope_freq_factors: arch == crate::arch::LLAMA || llama4 || gemma4 || lfm3,
            gemma,
            gemma4,
            diffusion_gemma,
            gemma4_moe,
            canvas_length,
            mask_token_id,
            eb_max_steps,
            eb_t_min,
            eb_t_max,
            eb_entropy_bound,
            eb_stability_threshold,
            eb_confidence_threshold,
            head_dim_swa,
            n_kv_swa,
            rope_dim_swa,
            final_softcap,
            swa_window,
            swa_pattern,
            swa_rope_theta,
            moe,
            n_ctx_train,
            qwen35,
            hadamard,
            full_attn_interval,
            ssm_d_conv,
            ssm_d_state,
            ssm_d_inner,
            ssm_n_group,
            ssm_dt_rank,
            rope_sections,
            attn_out_gate,
            lfm3,
            shortconv_layers,
            shortconv_l_cache,
            swa_layers,
            sandwich_norm,
            n_layer_nextn,
            shexp_ff,
            llama4,
            moe_interleave_step,
            no_rope_step,
            ctx_limit,
            attn_temp_scale,
            attn_temp_floor_scale,
            kq_l2norm,
            shexp_gated,
            sub_norm,
            deepseek,
            n_layer_dense_lead,
            optional_router_bias: deepseek2 || ernie4_5_moe,
            deepseek2,
            deepseek32,
            deepseek4,
            compress_ratios,
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            hash_layer_count,
            o_group_count,
            o_lora_rank,
            compress_rope_theta,
            hc_mult,
            hc_sinkhorn_iters,
            hc_eps,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            norm_eps,
            q_lora_rank,
            kv_lora_rank,
            qk_rope_dim,
            key_length: key_length_mla,
            head_k_mla,
            v_head_dim,
            expert_gating_func,
            n_expert_groups: n_expert_groups as usize,
            n_expert_groups_used: n_expert_groups_used as usize,
            rope_yarn_log_mul,
            rope_scaling_yarn,
            rope_scaling_factor,
            rope_scaling_orig_ctx,
            rope_attn_factor,
            rope_yarn_beta_fast,
            rope_yarn_beta_slow,
            rope_yarn_ext_factor,
            rope_linear_factor,
            is_lite,
            #[cfg(feature = "mutations")]
            planted: None,
        };
        if ernie4_5_moe {
            ernie4_5_moe_tensors(g, &cfg)?;
        }
        Ok(cfg)
    }
}

/// LFM3's per-layer `attention.head_count_kv` (`key`): `0` marks a short-convolution layer, and
/// every attention layer must carry the same count, one that divides the query head count
/// `head_key` names ([`kv_heads_count`]), which is returned as the model's `n_kv` beside the
/// per-layer short-convolution flags.
fn lfm3_layer_kinds(
    g: &Gguf,
    key: &str,
    n_layer: usize,
    head_key: &str,
    n_head: usize,
) -> Result<(usize, Vec<bool>)> {
    let counts: Vec<u64> = g
        .metadata()
        .get(key)
        .and_then(MetaValue::as_arr)
        .with_context(|| format!("{key} missing or not a per-layer array"))?
        .iter()
        .map(|v| v.as_u64().with_context(|| format!("{key} holds {v:?}")))
        .collect::<Result<_>>()?;
    if counts.len() != n_layer {
        bail!("{key} has {} entries for {n_layer} layers", counts.len());
    }
    for (layer, &count) in counts.iter().enumerate().filter(|&(_, &c)| c > 0) {
        kv_heads_count(&format!("{key}[{layer}]"), count, head_key, n_head)?;
    }
    let mut attn = counts.iter().copied().filter(|&c| c > 0);
    let n_kv = attn
        .next()
        .with_context(|| format!("{key}: no attention layer"))?;
    if let Some(other) = attn.find(|&c| c != n_kv) {
        bail!("{key}: attention layers with {n_kv} and {other} KV heads are not supported");
    }
    Ok((n_kv as usize, counts.iter().map(|&c| c == 0).collect()))
}

/// Whether an LFM3 file carries sandwich norms. `lfm3.cpp` loads `attn_post_norm` and
/// `ffn_post_norm` as optional, but refuses a layer with only one of them; infr also refuses a
/// file whose layers disagree, since the norms are loaded under one flag.
fn lfm3_sandwich_norm(g: &Gguf, n_layer: usize) -> Result<bool> {
    let has = |l: usize, s: &str| {
        let name = format!("blk.{l}.{s}");
        g.tensors().iter().any(|t| t.name == name)
    };
    let per_layer: Vec<(bool, bool)> = (0..n_layer)
        .map(|l| {
            (
                has(l, "post_attention_norm.weight"),
                has(l, "post_ffw_norm.weight"),
            )
        })
        .collect();
    if let Some(l) = per_layer.iter().position(|&(a, f)| a != f) {
        bail!("LFM3 layer {l} carries only one of post_attention_norm / post_ffw_norm");
    }
    let first = per_layer.first().is_some_and(|&(a, _)| a);
    if per_layer.iter().any(|&(a, _)| a != first) {
        bail!("LFM3 layers disagree on carrying sandwich norms");
    }
    Ok(first)
}

/// `build_qkv` (`llama-graph.cpp`): the separate or fused q/k/v projections, each through
/// `build_lora_mm` with its `.scale`.
const QKV_SCALES: [&str; 4] = ["attn_q", "attn_k", "attn_v", "attn_qkv"];
const FFN_SCALES: [&str; 3] = ["ffn_up", "ffn_gate", "ffn_down"];
const EXPS_SCALES: [&str; 3] = ["ffn_up_exps", "ffn_gate_exps", "ffn_down_exps"];
const SHEXP_SCALES: [&str; 3] = ["ffn_up_shexp", "ffn_gate_shexp", "ffn_down_shexp"];

/// The per-tensor `.scale` weights llama.cpp APPLIES for `arch` on the path infr runs — the
/// projections (named as in `blk.N.<projection>.scale`) plus `output` for the LM head.
///
/// llama.cpp's loader creates an optional `.scale` beside EVERY projection generically (the
/// "generic pass" in `llama_model::load_tensors`), but a scale only takes effect where the arch's
/// builder hands it to `build_lora_mm`/`build_lora_mm_id`, `build_attn` (its `wo_s`), `build_ffn`
/// or `build_moe_ffn`; everywhere else the builder passes NULL and the scale is loaded and
/// ignored. Each row transcribes one builder in `src/models/`. NextN/MTP heads (`nextn.eh_proj`,
/// `nextn.shared_head_head`) are left out of every row: they only feed the draft head, never the
/// output infr verifies.
fn applied_weight_scales(arch: &str) -> Vec<&'static str> {
    use crate::arch;
    let mut v: Vec<&'static str> = Vec::new();
    let mut add = |names: &[&'static str]| v.extend_from_slice(names);
    match arch {
        // `llama_model_llama::graph`: build_qkv, build_attn(wo_s), build_ffn(up/gate/down_s),
        // build_moe_ffn(*_exps_s), output_s.
        arch::LLAMA => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&FFN_SCALES);
            add(&EXPS_SCALES);
        }
        // `llama_model_llama4::graph`, `llama_model_qwen2::graph`, `llama_model_gemma3::graph`,
        // `llama_model_deepseek::graph`, `llama_model_smollm3::graph`, `llama_model_ernie4_5::graph`,
        // `llama_model_ernie4_5_moe::graph`: build_qkv, build_attn(wo_s), output_s; every FFN
        // scale NULL (ernie4_5-moe calls the `build_moe_ffn` overload without `*_exps_s`).
        arch::LLAMA4
        | arch::QWEN2
        | arch::GEMMA3
        | arch::DEEPSEEK
        | arch::SMOLLM3
        | arch::ERNIE4_5
        | arch::ERNIE4_5_MOE => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
        }
        // `llama_model_qwen3::graph`: build_qkv, build_attn(wo_s), build_ffn(up/gate/down_s), output_s.
        arch::QWEN3 => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&FFN_SCALES);
        }
        // `llama_model_qwen3moe::graph`: build_qkv, build_attn(wo_s), build_moe_ffn(*_exps_s), output_s.
        arch::QWEN3_MOE => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&EXPS_SCALES);
        }
        // `llama_model_gemma4::graph` (diffusion-gemma shares its backbone; the checkout has no
        // builder of its own): q/k/v/o through build_lora_mm/build_attn, the dense build_ffn, the
        // MoE's build_moe_ffn(*_exps_s), output_s. Its router-input `ffn_gate_inp.scale` is a
        // ggml_mul on the router input, applied by infr, so not listed.
        arch::GEMMA4 | arch::DIFFUSION_GEMMA => {
            add(&["attn_q", "attn_k", "attn_v", "attn_output", "output"]);
            add(&FFN_SCALES);
            add(&EXPS_SCALES);
        }
        // `llama_model_bitnet::graph` (`bitnet-b1.58` is the same arch under another name): build_qkv, wo_s, build_ffn(up/gate_s), the ffn_down build_lora_mm;
        // its LM head takes no scale.
        arch::BITNET | arch::BITNET_B158 => {
            add(&QKV_SCALES);
            add(&["attn_output"]);
            add(&FFN_SCALES);
        }
        // `llama_model_deepseek2::graph`: build_attn(wo_s) and output_s only — the MLA projections
        // and both FFN shapes take no scale.
        arch::DEEPSEEK2 => add(&["attn_output", "output"]),
        // `llama_model_deepseek32::graph`: build_attn(wo_s), the dense build_ffn, build_moe_ffn
        // (*_exps_s), the shared expert's build_ffn(*_shexp_s), output_s.
        arch::DEEPSEEK32 => {
            add(&["attn_output", "output"]);
            add(&FFN_SCALES);
            add(&EXPS_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_qwen35::graph` / `llama_model_qwen35moe::graph`: the DeltaNet in-proj (`attn_qkv`), its z gate
        // (`attn_gate`), `ssm_alpha`/`ssm_beta`/`ssm_out`, the gated attention's q/k/v/o, output_s,
        // and the dense FFN (qwen35) or routed + shared experts (qwen35moe).
        arch::QWEN35 | arch::QWEN35_MOE => {
            add(&["attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out"]);
            add(&["attn_q", "attn_k", "attn_v", "attn_output", "output"]);
            if arch == arch::QWEN35 {
                add(&FFN_SCALES);
            } else {
                add(&EXPS_SCALES);
                add(&SHEXP_SCALES);
            }
        }
        // `llama_model_deepseek4::graph` applies none (its only scale use is the NextN head), and
        // an arch without a row is one infr does not load.
        _ => {}
    }
    v
}

/// Refuse a file carrying a per-tensor `.scale` weight scale that llama.cpp applies for this
/// arch and infr does not (see [`applied_weight_scales`] for which ones apply where). The
/// converter writes them for NVFP4 (ModelOpt) checkpoints whose second-level scale is not 1.
/// infr applies only the two the dual-FFN gemma4 block consumes (`dual_moe`): the router input
/// scale `ffn_gate_inp.scale` and the per-expert `ffn_down_exps.scale`. A scale the reference
/// IGNORES for this arch loads exactly as it always did — ignoring it is what the reference does.
///
/// `.input_scale` (an activation-quantization scale) is never refused: llama.cpp loads it but no
/// graph reads it.
fn refuse_unapplied_weight_scales(g: &Gguf, arch: &str, dual_moe: bool) -> Result<()> {
    let reference = applied_weight_scales(arch);
    let projection = |name: &str| -> Option<String> {
        let stem = name.strip_suffix(".scale")?;
        if stem == "output" {
            return Some(stem.to_string());
        }
        let (layer, proj) = stem.strip_prefix("blk.")?.split_once('.')?;
        layer.parse::<usize>().ok()?;
        Some(proj.to_string())
    };
    let infr_applies = |proj: &str| dual_moe && matches!(proj, "ffn_gate_inp" | "ffn_down_exps");
    let unapplied: Vec<&str> = g
        .tensors()
        .iter()
        .map(|t| t.name.as_str())
        .filter(|name| {
            projection(name).is_some_and(|p| reference.contains(&p.as_str()) && !infr_applies(&p))
        })
        .collect();
    if let Some(first) = unapplied.first() {
        bail!(
            "{first}: this {arch} model carries per-tensor weight scales ({} `.scale` tensors) \
             that llama.cpp multiplies into their matmuls and infr does not apply — it would run \
             with those weights off by their scale",
            unapplied.len()
        );
    }
    Ok(())
}

/// The archs whose llama.cpp builder loads q/k/v through `create_tensor_qkv` and projects them
/// through `build_qkv` on the attention path infr runs for them: the loader takes
/// `attn_q.bias` / `attn_k.bias` / `attn_v.bias` as optional, and `build_qkv` adds each one the
/// file carries, whatever the arch. Qwen2/2.5 are the files that ship them.
const QKV_BIAS_ARCHS: [&str; 10] = [
    crate::arch::LLAMA,
    crate::arch::LLAMA4,
    crate::arch::QWEN2,
    crate::arch::QWEN3,
    crate::arch::QWEN3_MOE,
    crate::arch::GEMMA3,
    crate::arch::DEEPSEEK,
    crate::arch::SMOLLM3,
    crate::arch::ERNIE4_5,
    crate::arch::ERNIE4_5_MOE,
];

/// ernie4_5-moe's routed-expert width from `key` (`expert_feed_forward_length`). The reference
/// reads it per layer (`get_key_or_arr` into `n_ff_exp_arr`, one entry per block) but sizes every
/// layer's expert tensors from the FIRST entry alone (`hparams.n_ff_exp()`), ignoring the rest.
/// infr's single `MoeConfig::n_ff_exp` takes a scalar or an array whose entries all agree, and
/// refuses an array whose entries differ: what such a file means is unclear (the reference's
/// reading of it disagrees with its own metadata), so infr does not pick an entry for it.
fn ernie4_5_moe_expert_ff(g: &Gguf, key: &str, n_layer: usize) -> Result<usize> {
    let value = g
        .metadata()
        .get(key)
        .with_context(|| format!("{key} missing"))?;
    if let Some(arr) = value.as_arr() {
        if arr.len() != n_layer {
            bail!("{key} has {} entries for {n_layer} layers", arr.len());
        }
        let widths: Vec<u64> = arr.iter().filter_map(MetaValue::as_u64).collect();
        if widths.len() != arr.len() || widths.iter().any(|&w| w != widths[0]) {
            bail!(
                "{key} = {widths:?}: infr runs one expert width for every layer, and the \
                 reference sizes every layer's experts from the first entry"
            );
        }
        return Ok(widths[0] as usize);
    }
    value
        .as_u64()
        .map(|w| w as usize)
        .with_context(|| format!("{key} is not an integer"))
}

/// Every tensor an ernie4_5-moe file must carry is there, and it carries nothing else, layer kinds
/// taken from [`Config::is_moe_layer`] — the graph's rule (`ernie4-5-moe.cpp` tests the dense lead
/// AND the interleave step). llama.cpp's loader
/// (`llama_model_ernie4_5::load_arch_tensors`) differs for a step above 1: it creates MoE tensors
/// on every layer past the lead whatever the step, so such a file cannot satisfy both its loader
/// and its graph; infr follows the graph (B175). Like llama.cpp, infr refuses a file carrying
/// tensors it does not use. Dense layers (`!cfg.is_moe_layer(l)`) take
/// `ffn_gate`/`ffn_up`/`ffn_down`; MoE layers take the router, the three expert banks, the shared
/// expert's three when `cfg.shexp_ff > 0`, and an optional `exp_probs_b.bias`. The optional
/// tensors are `output.weight` (else tied to the embedding), `attn_output.bias` (loaded and never
/// applied by the reference, nor by infr) and `attn_q/k/v.bias` (all or none, which
/// `qkv_projection_biases` has already enforced). `.scale` / `.input_scale` siblings are left to
/// `refuse_unapplied_weight_scales`. The reference treats `ffn_gate_exps` as optional (an
/// ungated expert FFN); infr has no ungated expert path, so it is required here. The missing
/// tensor, or the unexpected one, is named in the error.
fn ernie4_5_moe_tensors(g: &Gguf, cfg: &Config) -> Result<()> {
    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let mut optional: Vec<String> = vec!["output.weight".into()];
    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_norm.weight",
        ] {
            required.push(p(n));
        }
        optional.push(p("attn_output.bias"));
        if cfg.qkv_bias {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                required.push(p(n));
            }
        }
        if cfg.is_moe_layer(l) {
            for n in [
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                required.push(p(n));
            }
            if cfg.shexp_ff > 0 {
                for n in [
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    required.push(p(n));
                }
            }
            optional.push(p("exp_probs_b.bias"));
        } else {
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                required.push(p(n));
            }
        }
    }
    if let Some(missing) = required.iter().find(|n| !present.contains(n.as_str())) {
        bail!("ernie4_5-moe: {missing} is missing");
    }
    let known: std::collections::HashSet<&str> = required
        .iter()
        .chain(&optional)
        .map(String::as_str)
        .collect();
    let mut extra: Vec<&str> = present
        .iter()
        .copied()
        .filter(|n| !known.contains(n) && !n.ends_with(".scale") && !n.ends_with(".input_scale"))
        .collect();
    extra.sort_unstable();
    if let Some(first) = extra.first() {
        bail!(
            "ernie4_5-moe: {first} is not a tensor this layer layout uses ({} unexpected) — \
             llama.cpp refuses such a file too",
            extra.len()
        );
    }
    Ok(())
}

/// Whether this file's attention layers carry q/k/v projection biases that infr must add
/// (`Config::qkv_bias`). For a [`QKV_BIAS_ARCHS`] arch that is decided by the tensors, as the
/// reference decides it: all three on every layer turns the bias path on, none leaves it off, and
/// anything in between — which the reference would apply bias by bias and layer by layer, and
/// infr's single flag cannot — is refused naming the first missing tensor. qwen35/qwen35moe also
/// build through `build_qkv`, but infr's gated-Q attention takes no bias, so a file carrying one
/// is refused. The other archs' builders never load these tensors, so they are left unread as the
/// reference leaves them.
fn qkv_projection_biases(g: &Gguf, arch: &str, n_layer: usize) -> Result<bool> {
    const BIASES: [&str; 3] = ["attn_q.bias", "attn_k.bias", "attn_v.bias"];
    let names: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let wanted = (0..n_layer).flat_map(|l| BIASES.map(|b| format!("blk.{l}.{b}")));
    let (present, missing): (Vec<String>, Vec<String>) =
        wanted.partition(|n| names.contains(n.as_str()));
    if present.is_empty() {
        return Ok(false);
    }
    if !QKV_BIAS_ARCHS.contains(&arch) {
        if matches!(arch, crate::arch::QWEN35 | crate::arch::QWEN35_MOE) {
            bail!(
                "{}: this {arch} model carries attention projection biases, which llama.cpp \
                 adds and infr's {arch} attention does not",
                present[0]
            );
        }
        return Ok(false);
    }
    if let Some(first) = missing.first() {
        bail!(
            "{first} is missing while {} is present: infr adds q/k/v projection biases only when \
             every layer carries all three ({} of {} found)",
            present[0],
            present.len(),
            present.len() + missing.len()
        );
    }
    Ok(true)
}

/// What `Config::from_gguf` reads of the rope for this file, for [`refuse_unapplied_rope`].
struct RopeReads {
    deepseek2: bool,
    deepseek4: bool,
    gemma4: bool,
    qwen35: bool,
    /// The file declares YaRN on an arch that applies it on the generic path (`Yarn::declared`).
    yarn: bool,
    /// The file declares `linear` scaling on an arch that applies it (`gemma3_linear_factor`).
    linear: bool,
    /// The attention head width, which the YaRN score gain assumes the rope covers.
    head_dim: usize,
    /// infr reads `rope.freq_base_swa` (`Config::swa_rope_theta`).
    swa_base: bool,
}

/// The `linear` scaling factor a gemma3 file declares for its global layers, or `1.0` for none
/// (llama.cpp's `load_hparams`: an absent type is `linear`, the factor is `rope.scaling.factor`
/// else `rope.scale_linear`, and an absent or zero one is no scaling). Any other type is left to
/// [`refuse_unapplied_rope`]. Other archs read `1.0`: their `linear` stays refused.
fn gemma3_linear_factor(g: &Gguf, arch: &str) -> Result<f32> {
    if arch != crate::arch::GEMMA3 {
        return Ok(1.0);
    }
    let mk = |k: &str| format!("{arch}.{k}");
    let type_key = mk("rope.scaling.type");
    let ty = match g.metadata().get(&type_key) {
        None => "linear",
        Some(v) => {
            let Some(s) = v.as_str() else {
                bail!("{type_key} is {}, not a string", meta_value_kind(v));
            };
            s
        }
    };
    if ty != "linear" {
        return Ok(1.0);
    }
    Ok(match meta_f64(g, &mk("rope.scaling.factor"))? {
        Some(f) => Some(f),
        None => meta_f64(g, &mk("rope.scale_linear"))?,
    }
    .filter(|&f| f != 0.0)
    .map_or(1.0, |f| f as f32))
}

/// Refuse a file whose rope differs from plain RoPE in a way llama.cpp applies and infr does not
/// for this arch (backlog `B-ROPE-SCALING`): running it would drift from the reference at every
/// position, silently. What llama.cpp reads, and so what is checked here:
///
/// - **A scaling type and factor** (`load_hparams`): an absent `rope.scaling.type` is `linear`;
///   an absent or zero factor (`rope.scaling.factor`, else the older `rope.scale_linear`) is no
///   scaling, as is a factor of 1 and the type `none`. Anything else scales. infr applies it on
///   deepseek2 / deepseek32 and qwen2 / qwen3 / qwen3moe for `yarn` (the qwen archs through
///   `Yarn::declared`, whose rope must cover the whole head) and on deepseek4 (whose branch above
///   checks the type itself) and for `linear` on gemma3 (`gemma3_linear_factor`: its global
///   layers), and nowhere else: `linear` on any other arch and `yarn` on any other arch are
///   refused.
/// - **`longrope`**, and the LongRoPE factor tensors `rope_factors_long` / `rope_factors_short`
///   (`get_rope_factors` hands them to `ggml_rope_ext`), on any arch. A type llama.cpp does not
///   know is refused too, as llama.cpp asserts on one.
/// - **`rope.scaling.attn_factor`** other than 1, which multiplies every rope's cos and sin
///   (`cparams.yarn_attn_factor`). The deepseek2 path and the generic YaRN path apply it;
///   deepseek4's reference does not read it.
/// - **`rope.dimension_count_swa`** other than the rope dimension: `get_rope_params` ropes the
///   sliding-window layers over it, and infr reads it only for gemma4.
/// - **`rope.freq_base_swa`** other than `rope.freq_base` on an arch whose llama.cpp loader reads
///   it (gemma3, gemma4, lfm3, llama4: the chunked layers' base) where infr does not
///   (`Config::swa_rope_theta` reads it for lfm3 and for gemma's sliding-window files).
/// - **qwen35 / qwen35moe `rope.dimension_sections`** that leave a rotary pair to the fourth
///   stream: llama.cpp ropes them as interleaved M-RoPE with the text positions `(p, p, p, 0)`,
///   so such a pair is never rotated, where infr rotates every pair (see
///   [`imrope_unrotated_pair`]). The key itself is required and holds integers, as llama.cpp
///   reads it ([`qwen35_rope_sections`]).
/// - **A `rope.scaling.type` that is not a string**: llama.cpp's typed `get_key` throws on it.
///
/// `rope_freqs.weight` is applied wherever llama.cpp applies it (`Config::rope_freq_factors`), and
/// the keys only other archs' loaders read (`rope.scaling.alpha`, the `yarn_*` keys) cannot change
/// these archs' math.
fn refuse_unapplied_rope(
    g: &Gguf,
    arch: &str,
    reads: RopeReads,
    rope_dim: usize,
    rope_theta: f32,
) -> Result<()> {
    let RopeReads {
        deepseek2,
        deepseek4,
        gemma4,
        qwen35,
        yarn,
        linear,
        head_dim,
        swa_base,
    } = reads;
    let mk = |k: &str| format!("{arch}.{k}");
    let type_key = mk("rope.scaling.type");
    if let Some(v) = g.metadata().get(&type_key).filter(|v| v.as_str().is_none()) {
        bail!(
            "{type_key} is {}, not a string: llama.cpp refuses a mistyped key",
            meta_value_kind(v)
        );
    }
    if let Some(t) = g.tensors().iter().find(|t| {
        t.name.starts_with("rope_factors_long") || t.name.starts_with("rope_factors_short")
    }) {
        bail!(
            "{}: this {arch} model carries LongRoPE factors (`rope_factors_long` / \
             `rope_factors_short`), which llama.cpp applies to every rope and infr does not yet \
             (backlog B-ROPE-SCALING)",
            t.name
        );
    }
    if !deepseek4 {
        let declared = g.metadata().get(&type_key).and_then(MetaValue::as_str);
        let ty = declared.unwrap_or("linear");
        if !matches!(ty, "none" | "linear" | "yarn" | "longrope") {
            bail!(
                "{type_key} = {ty:?} is not a rope scaling type llama.cpp knows (none, linear, \
                 yarn, longrope)"
            );
        }
        if ty == "longrope" {
            bail!(
                "{arch}: the file declares rope scaling \"longrope\", which infr does not apply \
                 (backlog B-ROPE-SCALING)"
            );
        }
        let factor = match meta_f64(g, &mk("rope.scaling.factor"))? {
            Some(f) => Some(f),
            None => meta_f64(g, &mk("rope.scale_linear"))?,
        }
        .filter(|&f| ty != "none" && f != 0.0 && f != 1.0);
        let applied = (deepseek2 && ty == "yarn") || yarn || linear;
        if let Some(factor) = factor.filter(|_| !applied) {
            bail!(
                "{arch}: the file declares rope scaling {ty:?} with factor {factor}, which infr \
                 does not apply to this arch yet (backlog B-ROPE-SCALING); on plain RoPE its \
                 output would drift from llama.cpp's, so it is refused"
            );
        }
    }
    let ext_key = mk("rope.scaling.yarn_ext_factor");
    if let Some(v) = meta_f64(g, &ext_key)?.filter(|&v| linear && v > 0.0) {
        bail!(
            "{ext_key} = {v} on a {arch} model with `linear` scaling: llama.cpp then ramps the \
             angles and scales their magnitude as YaRN does, which infr applies only to a \
             `yarn` file (backlog B-ROPE-SCALING)"
        );
    }
    let yarn_attn_key = mk("rope.scaling.yarn_attn_factor");
    if let Some(v) = meta_f64(g, &yarn_attn_key)?.filter(|&v| linear && v != 1.0) {
        bail!(
            "{yarn_attn_key} = {v} on a {arch} model with `linear` scaling: llama.cpp scales \
             every rope's cos and sin by it even without a ramp, which infr applies only to a \
             `yarn` file (backlog B-ROPE-SCALING)"
        );
    }
    if yarn && rope_dim != head_dim {
        bail!(
            "{arch}: the file declares YaRN with a rope of {rope_dim} dims over heads of \
             {head_dim}; infr applies YaRN's magnitude through the attention score, which is \
             exact only when the rope covers the whole head (backlog B-ROPE-SCALING)"
        );
    }
    let attn_key = mk("rope.scaling.attn_factor");
    if let Some(v) =
        meta_f64(g, &attn_key)?.filter(|&v| v != 1.0 && !deepseek2 && !deepseek4 && !yarn)
    {
        bail!(
            "{attn_key} = {v}: llama.cpp scales every rope's cos and sin by it, which infr does \
             not apply to {arch} yet (backlog B-ROPE-SCALING)"
        );
    }
    let swa_key = mk("rope.dimension_count_swa");
    if let Some(v) = meta_u64(g, &swa_key)?.filter(|&v| !gemma4 && v != rope_dim as u64) {
        bail!(
            "{swa_key} = {v} differs from the rope dimension {rope_dim}: llama.cpp ropes the \
             sliding-window layers over it, and infr reads it only for gemma4 (backlog \
             B-ROPE-SCALING)"
        );
    }
    let reference_reads_swa_base = matches!(
        arch,
        crate::arch::GEMMA3 | crate::arch::GEMMA4 | crate::arch::LFM3 | crate::arch::LLAMA4
    );
    let base_key = mk("rope.freq_base_swa");
    if let Some(v) = meta_f64(g, &base_key)?
        .filter(|&v| reference_reads_swa_base && !swa_base && v as f32 != rope_theta)
    {
        bail!(
            "{base_key} = {v} differs from {} = {rope_theta}: llama.cpp ropes this {arch} \
             model's sliding-window or chunked layers at that base, and infr does not read it \
             (backlog B-ROPE-SCALING)",
            mk("rope.freq_base")
        );
    }
    if qwen35 {
        let sections = qwen35_rope_sections(g, arch)?;
        if let Some(pair) = imrope_unrotated_pair(sections, rope_dim / 2) {
            bail!(
                "{} = {sections:?} leaves rotary pair {pair} of {} to the fourth M-RoPE stream, \
                 which llama.cpp never rotates for text and infr does (backlog B-ROPE-SCALING)",
                mk("rope.dimension_sections"),
                rope_dim / 2
            );
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
