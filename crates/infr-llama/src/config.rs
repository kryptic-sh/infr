//! Model hyper-parameters parsed from GGUF metadata. Mechanically split out of `lib.rs`.
use crate::yarn::{yarn_freq_divisors, Yarn, YARN_BETA_FAST, YARN_BETA_SLOW, YARN_EXT_FACTOR};
use crate::{
    check_per_layer_len, md_arr, meta_bool, meta_f32_per_layer, meta_f64, meta_u32, meta_u64,
    meta_u8, meta_value_kind,
};
use anyhow::{bail, Context, Result};
use infr_core::config::RopeCfg;
use infr_core::loader::MetaValue;
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Routed-expert (MoE) shape: expert count, top-k, per-expert FFN width, routed-weight scale, and
/// the gating semantics (`gating`/`norm_w`/`weight_before`) that differ between softmax MoE
/// (qwen3moe/qwen35moe/diffusion-gemma) and llama4's sigmoid top-1.
#[derive(Clone, Copy, Debug)]
pub struct MoeConfig {
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub scale: f32,
    /// Router gating function (softmax over experts vs per-expert sigmoid — `infr_core::graph::MoeGating`).
    pub gating: infr_core::graph::MoeGating,
    /// Renormalize the selected top-k weights to sum to 1 (`true` for softmax MoE; `false` for
    /// llama4's un-normalized sigmoid top-1). Threaded into `Op::MoeFfn.norm_w`.
    pub norm_w: bool,
    /// Apply the routing weight to the expert INPUT (llama4 `weight_before_ffn`) vs the output.
    /// Threaded into `Op::MoeFfn.weight_before`.
    pub weight_before: bool,
    /// DeepSeek V3+: number of expert groups for group-limited routing (0 = no grouping).
    pub n_expert_groups: u32,
    /// DeepSeek V3+: number of groups selected per routing decision.
    pub n_expert_groups_used: u32,
}

/// llama4's attention chunk: the `n_swa` its rope layers attend within and the
/// `n_attn_temp_floor_scale` of its NoPE temperature — both hardcoded in
/// `llama_model_llama4::load_arch_hparams` (`llama.cpp/src/models/llama4.cpp`), not read from the
/// file. See [`Config::faithful_ctx_limit`].
pub(crate) const LLAMA4_ATTN_CHUNK: usize = 8192;

/// smollm3's `n_no_rope_layer_step`: hardcoded in `llama_model_smollm3::load_arch_hparams`
/// (`llama.cpp/src/models/smollm3.cpp`), not read from the file, so it lives here rather than in
/// the metadata parse. See [`Config::no_rope_step`].
pub(crate) const SMOLLM3_NO_ROPE_STEP: usize = 4;

/// GLM 4.7 Lite's shape, which `llama_model_deepseek2::load_arch_hparams`
/// (`llama.cpp/src/models/deepseek2.cpp`) gives SIGMOID routing when the file has no
/// `expert_gating_func`: either trunk depth, and this vocabulary size.
const GLM47_LITE_N_LAYER: [usize; 2] = [47, 48];
const GLM47_LITE_N_VOCAB: u64 = 154_880;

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

/// A rotary dimension count (`rope.dimension_count` or `rope.dimension_count_swa`): positive,
/// fits 32 bits, and even (RoPE rotates pairs of dimensions).
fn even_rope_dimension(key: &str, value: u64) -> Result<usize> {
    let dim = positive_model_dimension(key, value)?;
    if !dim.is_multiple_of(2) {
        bail!("{key} = {dim} must be even (RoPE rotates pairs of dimensions)");
    }
    Ok(dim)
}

/// [`even_rope_dimension`] additionally bounded by the attention head width `head_dim`: rotating
/// more dims than the head carries reads past the head (and overflows `permute_rows` / `Dsv4Rope`).
fn rope_dimension_count(key: &str, value: u64, head_dim: usize) -> Result<usize> {
    let dim = even_rope_dimension(key, value)?;
    if dim > head_dim {
        bail!("{key} ({dim}) exceeds head_dim ({head_dim})");
    }
    Ok(dim)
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

/// Whether qwen35 block `il` is a gated-DeltaNet (recurrent) layer by the periodic rule both
/// `qwen35.cpp` and infr place layers by: one of the `n_layer` trunk blocks that is not every
/// `full_attn_interval`-th; the trailing NextN blocks are full attention.
fn qwen35_recurrent_block(il: usize, n_layer: usize, full_attn_interval: usize) -> bool {
    il < n_layer && full_attn_interval > 0 && !(il + 1).is_multiple_of(full_attn_interval)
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

    /// deepseek4's per-layer compression ratio (`{arch}.attention.compress_ratios[il]`) — the
    /// master switch over which caches and which tensors layer `il` has. One of `{0, 4, 128}`;
    /// `0` for every layer of every other arch, which is also what a ratio-0 V4 layer means (pure
    /// sliding window, no compressor).
    pub fn layer_compress_ratio(&self, il: usize) -> usize {
        self.compress_ratios.get(il).copied().unwrap_or(0)
    }

    /// deepseek4: whether layer `il` is HASH-routed — it carries a `ffn_gate_tid2eid` token-id →
    /// expert-id table and NO `exp_probs_b` router bias. `false` for every layer of every other
    /// arch (`hash_layer_count == 0`).
    pub fn is_hash_moe_layer(&self, il: usize) -> bool {
        il < self.hash_layer_count
    }

    /// deepseek4: the per-pair rope frequency divisors (`rope_dim / 2` floats) of every rope on a
    /// COMPRESSED layer (ratio 4 or 128), at base [`Config::compress_rope_theta`]. `None` for
    /// every other arch. The compressed-layer emit applies it through `Op::Rope::freq_factors` (the runner's
    /// `yarn_ff` Input); ratio-0 layers rope plain at [`Config::rope_theta`] (`deepseek4.cpp`
    /// passes them `freq_scale = 1` and `ext_factor = 0`).
    ///
    /// How the reference's rope maps onto `Op::Rope`. `deepseek4.cpp` ropes the query, the kv
    /// row, the attention output's de-rope, each compressed row and the indexer query of a
    /// compressed layer with `ggml_rope_ext(…, n_rot, rope_type, n_ctx_orig,
    /// compress_rope_base, freq_scale, ext_factor, dsv4_rope_attn_factor(freq_scale, ext_factor),
    /// beta_fast, beta_slow)` and no `freq_factors` tensor, then `ggml_rope_set_offset(…, nope)`:
    /// - **Angle.** `freq_scale = 1/rope.scaling.factor`; `ext_factor` is 1 for a `"yarn"` file
    ///   and 0 otherwise; the betas are `llama_hparams`' defaults. With `ext_factor = 1`, ggml's
    ///   `rope_yarn` angle is the plain angle divided by `yarn_freq_divisors`' entry (the same
    ///   real number; the f32 roundings differ), which is what `Op::Rope::freq_factors` divides
    ///   by (pair `p`, angle `pos · theta^(-2p/rope_dim) / ff[p]`), with
    ///   `theta = compress_rope_theta`. With `ext_factor = 0` the angle is `freq_scale · θe`, a
    ///   uniform divisor of `1/freq_scale`. The divisor is the whole of what `freq_factors`
    ///   expects: the reference passes no `freq_factors` tensor of its own to multiply in.
    /// - **Magnitude.** None is left over: ggml multiplies cos and sin by `attn_factor`, and by
    ///   `1 + 0.1·ln(1/freq_scale)` when `ext_factor != 0`; `dsv4_rope_attn_factor` is the
    ///   reciprocal of that second factor (or 1 when `ext_factor == 0`), so the product is 1 up
    ///   to one f32 rounding — and `Op::Rope` applies no magnitude at all.
    /// - **Pairing and span.** `llama_model::rope_type` puts DEEPSEEK4 in the NORM group, so
    ///   `Op::Rope { neox: false }` (adjacent pairs). `ggml_rope_set_offset(nope)` rotates the
    ///   LAST `n_rot` dims of each head (`[nope, nope + n_rot)`), so the head's tail is gathered
    ///   to a packed `rope_dim`-wide row first, as the ratio-0 arm already does.
    /// - **Width.** Every one of those ropes rotates `hparams.n_rot()` dims, the indexer's too, so
    ///   one vector of `rope_dim / 2` divisors serves all of them.
    pub fn dsv4_compressed_rope_divisors(&self) -> Option<Vec<f32>> {
        if !self.deepseek4 {
            return None;
        }
        let pairs = self.rope_dim / 2;
        Some(if self.rope_scaling_yarn {
            yarn_freq_divisors(
                self.rope_dim,
                self.compress_rope_theta,
                self.rope_scaling_orig_ctx,
                self.rope_scaling_factor,
                YARN_EXT_FACTOR,
                self.rope_yarn_beta_fast,
                self.rope_yarn_beta_slow,
            )
        } else {
            let freq_scale = 1.0 / self.rope_scaling_factor;
            vec![1.0 / freq_scale; pairs]
        })
    }

    /// RoPE base for layer `il`: gemma3 SWA (local) layers use the smaller `swa_rope_theta`, full
    /// (global) layers use `rope_theta`. Non-gemma models return `rope_theta` for every layer.
    pub fn layer_rope_theta(&self, il: usize) -> f32 {
        if self.is_swa_layer(il) {
            self.swa_rope_theta
        } else {
            self.rope_theta
        }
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

    /// RoPE rotation dim for layer `il` (gemma4 SWA vs full; uniform elsewhere).
    pub fn layer_rope_dim(&self, il: usize) -> usize {
        if self.is_swa_layer(il) {
            self.rope_dim_swa
        } else {
            self.rope_dim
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

    /// Whether the per-layer FFN is the dual GeGLU ∥ MoE block (`FfnW::DiffusionMoe`): both
    /// diffusion-gemma and the autoregressive gemma4 MoE (26B-A4B) share that FFN wiring. Gate
    /// FFN structure on this, NOT `diffusion_gemma` (which additionally implies canvas/denoise).
    pub fn dual_moe(&self) -> bool {
        self.diffusion_gemma || self.gemma4_moe
    }

    /// Whether layer `il` uses the routed-expert (MoE) FFN: past the `n_layer_dense_lead` leading
    /// dense layers AND on the `moe_interleave_step` (when one is set), as `ernie4-5-moe.cpp`
    /// tests both. Each other arch sets at most one of the two: DeepSeek V1/V2/V3.2 a dense lead,
    /// llama4 a step, and every other MoE arch (V4 included) neither, which makes every layer MoE.
    /// `false` for dense models (`self.moe` is `None`).
    pub fn is_moe_layer(&self, il: usize) -> bool {
        self.moe.is_some()
            && il >= self.n_layer_dense_lead
            && (self.moe_interleave_step == 0 || (il + 1).is_multiple_of(self.moe_interleave_step))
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

    /// The magnitude ggml's rope gives a DeepSeek MLA model's rotary halves — `q_pe`, `k_pe` and
    /// V3.2's indexer q/k (`mla_rope_mscale`); `1.0` for every non-MLA model. infr's ropes take
    /// frequency divisors only, so the runner applies it itself: `m` on both the query's and the
    /// key's rotary half is `m²` on the query's alone, because the key's rotary half reaches
    /// nothing but its dot product with the query's.
    pub fn mla_rope_magnitude(&self) -> f32 {
        if !self.deepseek2 {
            return 1.0;
        }
        mla_rope_mscale(
            self.deepseek32,
            self.rope_scaling_yarn,
            self.rope_scaling_factor,
            self.rope_yarn_log_mul,
            self.rope_attn_factor,
        )
    }

    /// The YaRN of a model that applies it on the generic rope, declared by its file
    /// (`Yarn::declared`) or asked for at run time (`Yarn::opt_in`): not DeepSeek's, which has its
    /// own magnitude and runs the ramp at its fixed corners.
    fn generic_yarn(&self) -> Option<Yarn> {
        (self.rope_scaling_yarn && !self.deepseek2 && !self.deepseek4).then_some(Yarn {
            factor: self.rope_scaling_factor,
            orig_ctx: self.rope_scaling_orig_ctx,
            attn_factor: self.rope_attn_factor,
            ext_factor: self.rope_yarn_ext_factor,
            beta_fast: self.rope_yarn_beta_fast,
            beta_slow: self.rope_yarn_beta_slow,
        })
    }

    /// The per-pair rope divisors (`rope_dim / 2` floats) of a qwen2, qwen3 or qwen3moe file that
    /// declares YaRN, or of any model taking run-time YaRN (those three and smollm3), which the
    /// runner binds as `Op::Rope::freq_factors` on every layer that ropes (smollm3's NoPE layers
    /// emit no rope); `None` for every other model. The angle half of llama.cpp's `rope_yarn`; the
    /// magnitude half is [`Config::yarn_score_gain_for`].
    pub fn yarn_rope_divisors(&self) -> Option<Vec<f32>> {
        self.generic_yarn()
            .map(|y| y.divisors(self.rope_dim, self.rope_theta))
    }

    /// Whether layer `il` ropes at `1 / rope_linear_factor` (gemma3's global layers under `linear`
    /// scaling): the sliding-window layers keep their angles.
    pub fn layer_linear_rope(&self, il: usize) -> bool {
        self.rope_linear_factor != 1.0 && !self.is_swa_layer(il)
    }

    /// The per-pair rope divisors (`rope_dim / 2` floats, all `rope_linear_factor`) of a gemma3
    /// file declaring `linear` scaling, which the runner binds as `Op::Rope::freq_factors` on the
    /// layers [`Config::layer_linear_rope`] names; `None` for every other model.
    pub fn linear_rope_divisors(&self) -> Option<Vec<f32>> {
        (self.rope_linear_factor != 1.0).then(|| vec![self.rope_linear_factor; self.rope_dim / 2])
    }

    /// The factor the attention score scale takes for the magnitude ggml's rope gives a YaRN
    /// file's `cos` and `sin` (`Yarn::score_gain`); exactly `1.0` for every model whose rope is
    /// not YaRN on the generic path.
    pub fn yarn_score_gain(&self) -> f32 {
        self.generic_yarn().map_or(1.0, |y| y.score_gain())
    }

    /// [`Config::yarn_score_gain`] for layer `il`: exactly `1.0` on a NoPE layer, which ropes
    /// nothing in llama.cpp (`n_rot = 0`), so YaRN's magnitude never reaches its score. Every
    /// other layer takes the whole-model gain, bit for bit.
    pub fn yarn_score_gain_for(&self, il: usize) -> f32 {
        if self.is_nope_layer(il) {
            1.0
        } else {
            self.yarn_score_gain()
        }
    }

    /// qwen35: whether layer `il` is one of the FULL-attention layers (vs gated-DeltaNet linear
    /// attention). `false` for every non-qwen35 model. Mirrors the old seam's `Cfg::is_attn_layer`.
    pub fn is_qwen35_attn_layer(&self, il: usize) -> bool {
        self.qwen35
            && self.full_attn_interval > 0
            && (il + 1).is_multiple_of(self.full_attn_interval)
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

    /// qwen35 gated-DeltaNet derived dims (see `docs/models/qwen35.md`) — ports of the old seam's `Cfg`
    /// helpers of the same name, now living on the shared `Config`.
    pub fn q35_num_k_heads(&self) -> usize {
        self.ssm_n_group
    }
    pub fn q35_num_v_heads(&self) -> usize {
        self.ssm_dt_rank
    }
    pub fn q35_head_k_dim(&self) -> usize {
        self.ssm_d_state
    }
    pub fn q35_head_v_dim(&self) -> usize {
        self.ssm_d_inner / self.ssm_dt_rank.max(1)
    }
    pub fn q35_conv_channels(&self) -> usize {
        self.ssm_d_inner + 2 * self.ssm_n_group * self.ssm_d_state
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

    /// Switch on the run-time YaRN `rope` asks for (`rope.scaling = yarn`), through the same fields
    /// and so the same divisors and score gain a file declaring YaRN gets
    /// ([`Config::yarn_rope_divisors`], [`Config::yarn_score_gain_for`]). `rope.scaling = file`
    /// changes nothing.
    ///
    /// Refused, naming the keys: an invalid request ([`RopeCfg::yarn_opt_in`]); an arch outside
    /// [`crate::yarn::opt_in_supported`]; a file that already changes an angle (declared YaRN or
    /// a `rope_freqs.weight` tensor; a declared `linear` factor other than 1 is refused when the
    /// file loads, on these archs), since two scalings would compound where llama.cpp applies
    /// one; and a rope narrower than the head, as for a file declaring YaRN, since the magnitude
    /// reaches the attention score and is exact only when the rope covers the head.
    fn apply_rope_opt_in(&mut self, g: &Gguf, rope: &RopeCfg) -> Result<()> {
        let Some(want) = rope.yarn_opt_in().map_err(anyhow::Error::msg)? else {
            return Ok(());
        };
        let arch = g.metadata().str("general.architecture").unwrap_or("");
        let yarn = Yarn::opt_in(g, arch, self.n_ctx_train, want.factor, want.orig_ctx)
            .map_err(anyhow::Error::msg)?;
        if self.rope_scaling_yarn {
            bail!(
                "rope.scaling = yarn: the {arch} file already declares YaRN (factor {}); \
                 run-time YaRN needs a file with none (set rope.scaling = file)",
                self.rope_scaling_factor
            );
        }
        if g.tensors().iter().any(|t| t.name == "rope_freqs.weight") {
            bail!(
                "rope.scaling = yarn: the {arch} file carries rope_freqs.weight, which already \
                 divides its rope angles; run-time YaRN needs a file with none (set \
                 rope.scaling = file)"
            );
        }
        if self.rope_dim != self.head_dim {
            bail!(
                "rope.scaling = yarn: {arch} ropes {} dims of heads of {}; YaRN's magnitude \
                 reaches the attention score, which is exact only when the rope covers the whole \
                 head",
                self.rope_dim,
                self.head_dim
            );
        }
        self.rope_scaling_yarn = true;
        self.rope_scaling_factor = yarn.factor;
        self.rope_scaling_orig_ctx = yarn.orig_ctx;
        self.rope_attn_factor = yarn.attn_factor;
        self.rope_yarn_ext_factor = yarn.ext_factor;
        self.rope_yarn_beta_fast = yarn.beta_fast;
        self.rope_yarn_beta_slow = yarn.beta_slow;
        Ok(())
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
        let mk = |k: &str| format!("{arch}.{k}");
        // DeepSeek2-specific metadata: MLA dims, MoE gating function, YaRN (everything EXCEPT
        // "lite" detection, which needs n_layer — added after `n_layer` below).
        let (q_lora_rank, kv_lora_rank, key_length_mla, value_length_mla, qk_rope_dim) =
            if deepseek2 {
                if deepseek32 {
                    // `deepseek32.cpp::load_arch_tensors` opens with
                    // `if (!hparams.is_mla()) throw "DEEPSEEK32 architecture requires MLA"`, and
                    // `llama_hparams::is_mla()` is "both MLA head-length keys are non-zero" (they
                    // default to 0 when absent). V3.2 has NO unabsorbed fallback at all, so say
                    // that, rather than letting the generic deepseek2 message below describe a
                    // derivation this arch never had.
                    for key in ["attention.key_length_mla", "attention.value_length_mla"] {
                        if meta_u64(g, &mk(key))?.unwrap_or(0) == 0 {
                            bail!(
                                "deepseek32 architecture requires MLA: {} is missing or zero",
                                mk(key)
                            );
                        }
                    }
                }
                // `deepseek32.cpp` reads `q_lora_rank` unconditionally — V3.2 has no "lite"
                // variant carrying a direct `wq`, so a file without the key is not a lite model,
                // it is a broken one.
                let qlr = if deepseek32 {
                    meta_u64(g, &mk("attention.q_lora_rank"))?
                        .context("deepseek32.attention.q_lora_rank")? as usize
                } else {
                    meta_u64(g, &mk("attention.q_lora_rank"))?.unwrap_or(0) as usize
                };
                let kvlr = meta_u64(g, &mk("attention.kv_lora_rank"))?
                    .context("deepseek2.attention.kv_lora_rank")?
                    as usize;
                // No default for either MLA length: `head_k_mla`/`v_head_dim` below are derived
                // from them and nothing downstream can detect a wrong guess — the attention is
                // simply mis-shaped. llama.cpp routes a GGUF that carries neither key through
                // `is_mla() == false` (`llama_hparams::is_mla`), the unabsorbed `wkv_b` path,
                // which infr does not implement; refuse the file instead.
                let key_mla = mk("attention.key_length_mla");
                let Some(klen) = meta_u64(g, &key_mla)? else {
                    bail!("{key_mla} missing: deepseek2 MLA head dims cannot be derived");
                };
                let value_mla = mk("attention.value_length_mla");
                let Some(vlen) = meta_u64(g, &value_mla)? else {
                    bail!("{value_mla} missing: deepseek2 MLA head dims cannot be derived");
                };
                let rope_key = mk("rope.dimension_count");
                let qkr = even_rope_dimension(&rope_key, meta_u64(g, &rope_key)?.unwrap_or(64))?;
                (qlr, kvlr, klen as usize, vlen as usize, qkr)
            } else {
                (0, 0, 0, 0, 0)
            };
        let (expert_gating_func, expert_weights_norm, rope_yarn_log_mul) = if deepseek2 || deepseek4
        {
            // deepseek2 tolerates the key's absence (0), which the MoE mapping below fills in by
            // `deepseek2.cpp`'s rule for files written before the key existed. `deepseek32.cpp`
            // and `deepseek4.cpp` read it with no such fallback, and neither arch's real value is
            // softmax — defaulting it would silently re-route.
            let gf = if deepseek32 || deepseek4 {
                let key = mk("expert_gating_func");
                let gf = meta_u8(g, &key)?.with_context(|| format!("{key} missing"))?;
                // An explicit 0 is "no gating function": the reference keeps it, and
                // `build_moe_ffn` (`llama-graph.cpp`) aborts on it at the first MoE layer, so
                // llama.cpp cannot run the file. (deepseek4 refuses every value but
                // sqrt-softplus further down.)
                if deepseek32 && gf == 0 {
                    bail!("{key} = 0 names no gating function (llama.cpp aborts on it)");
                }
                gf
            } else {
                meta_u8(g, &mk("expert_gating_func"))?.unwrap_or(0)
            };
            let norm = meta_bool(g, &mk("expert_weights_norm"))?.unwrap_or(false);
            // `yarn_log_multiplier` is the input to deepseek2's MLA score mscale. V4's three
            // attention call sites all use a plain `1/√head_dim` — none of stage 2's mscale² games
            // — so the key stays unread there rather than feeding an arithmetic V4 does not have.
            let mut ylm = if deepseek2 {
                meta_f64(g, &mk("rope.scaling.yarn_log_multiplier"))?.unwrap_or(0.0) as f32
            } else {
                0.0
            };
            if ylm != 0.0 {
                ylm /= 0.1_f32; // convert-script fix
            }
            (gf, norm, ylm)
        } else {
            (0, false, 0.0)
        };
        // The model's trained context length (its default max context). Default 8192 if absent.
        let n_ctx_train = declared_context_length(g, &arch)?;
        let yarn_file = Yarn::declared(g, &arch, n_ctx_train)?;
        // DeepSeek V2+ YaRN: `rope.scaling.type` (string; `"yarn"` enables the full frequency
        // ramp), `rope.scaling.factor` (the interpolate factor; llama.cpp defaults it to 1.0 when
        // the GGUF omits it), and `rope.scaling.original_context_length` (the corr_dim ramp's
        // `n_ctx_orig`; falls back to `context_length` like llama.cpp's `n_ctx_orig_yarn`).
        // `rope.scaling.attn_factor` and the two ramp corners come along here: all three feed the
        // same YaRN arithmetic (`seam::runner`'s `yarn_ff` ramp and `mla_scale`), and their
        // defaults are llama.cpp's `llama_hparams` initializers. The corners are never read from
        // the file: `deepseek2.cpp` and `deepseek32.cpp` do not read `rope.scaling.yarn_beta_fast`
        // / `_slow` (only grok, k2-horizon, laguna and mistral3 do), so the reference ramps every
        // deepseek2 file between its defaults whatever it declares.
        let (
            rope_scaling_yarn,
            rope_scaling_factor,
            rope_scaling_orig_ctx,
            rope_attn_factor,
            rope_yarn_beta_fast,
            rope_yarn_beta_slow,
        ) = if deepseek2 {
            let type_key = mk("rope.scaling.type");
            let yarn = match g.metadata().get(&type_key) {
                None => false,
                Some(v) => {
                    let Some(s) = v.as_str() else {
                        bail!("{type_key} is {}, not a string", meta_value_kind(v));
                    };
                    s == "yarn"
                }
            };
            // `load_hparams` takes the factor from `rope.scaling.factor`, else the older
            // `rope.scale_linear`, and reads an absent or zero one as no scaling.
            let factor = match meta_f64(g, &mk("rope.scaling.factor"))? {
                Some(f) => Some(f),
                None => meta_f64(g, &mk("rope.scale_linear"))?,
            }
            .filter(|&f| f != 0.0)
            .unwrap_or(1.0) as f32;
            let orig_ctx = meta_u64(g, &mk("rope.scaling.original_context_length"))?
                .map_or(n_ctx_train, |n| n as usize);
            let attn_factor = meta_f64(g, &mk("rope.scaling.attn_factor"))?.unwrap_or(1.0) as f32;
            (
                yarn,
                factor,
                orig_ctx,
                attn_factor,
                YARN_BETA_FAST,
                YARN_BETA_SLOW,
            )
        } else if deepseek4 {
            // V4 reads only what the generic `llama_model::load_hparams` reads — no deepseek4
            // loader key touches rope scaling — and applies it on the compressed tiers alone
            // (`Config::dsv4_compressed_rope_divisors`). Absent, the type is `"linear"` and the
            // factor 0, i.e. no scaling; `"none"` forces `freq_scale = 1` whatever the factor
            // (`llama-context.cpp`); an unknown string trips the reference's
            // `GGML_ASSERT(rope_scaling_type_train != UNSPECIFIED)`. `longrope` is a type the
            // reference knows and V4 does not use, so it is refused here rather than given a
            // meaning no file has been checked against.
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
            let factor = match meta_f64(g, &mk("rope.scaling.factor"))? {
                Some(f) => Some(f),
                None => meta_f64(g, &mk("rope.scale_linear"))?,
            }
            .unwrap_or(0.0) as f32;
            let factor = if factor == 0.0 { 1.0 } else { factor };
            let (yarn, factor) = match ty {
                "yarn" => (true, factor),
                "linear" => (false, factor),
                "none" => (false, 1.0),
                other => bail!("{type_key} = {other:?}: deepseek4 supports none, linear and yarn"),
            };
            let orig_ctx = meta_u64(g, &mk("rope.scaling.original_context_length"))?
                .map_or(n_ctx_train, |n| n as usize);
            // `rope.scaling.attn_factor` is not read: `deepseek4.cpp` passes its own
            // `dsv4_rope_attn_factor` to every rope instead of `cparams.yarn_attn_factor`, the
            // only place that key lands. Nor are the beta keys, as for deepseek2.
            (yarn, factor, orig_ctx, 1.0, YARN_BETA_FAST, YARN_BETA_SLOW)
        } else if let Some(y) = yarn_file {
            (
                true,
                y.factor,
                y.orig_ctx,
                y.attn_factor,
                y.beta_fast,
                y.beta_slow,
            )
        } else {
            (false, 1.0, 0, 1.0, YARN_BETA_FAST, YARN_BETA_SLOW)
        };
        // Only the generic archs read it; DeepSeek ramps in full.
        let rope_yarn_ext_factor = yarn_file.map_or(0.0, |y| y.ext_factor);
        let rope_linear_factor = gemma3_linear_factor(g, &arch)?;
        if deepseek2 {
            let m = mla_rope_mscale(
                deepseek32,
                rope_scaling_yarn,
                rope_scaling_factor,
                rope_yarn_log_mul,
                rope_attn_factor,
            );
            // The runner applies the magnitude as its square (`Config::mla_rope_magnitude`,
            // `mla_q_rope_gain`); a square that is not finite would put NaN or infinity into every
            // score. NaN fails this too.
            if !(m * m).is_finite() {
                bail!(
                    "{arch} MLA rope: ggml_rope_ext would scale the rotary halves of Q and K by \
                     {m} ({} = {rope_attn_factor}, {} = {}, {} = {rope_scaling_factor}, YaRN {})",
                    mk("rope.scaling.attn_factor"),
                    mk("rope.scaling.yarn_log_multiplier"),
                    rope_yarn_log_mul * 0.1,
                    mk("rope.scaling.factor"),
                    if rope_scaling_yarn { "on" } else { "off" },
                );
            }
        }
        // MLA per-head dims, derived exactly as the reference does (`src/models/deepseek2.cpp`
        // and `llama_hparams::n_embd_head_v_mla`): the NOPE width is the full per-head key width
        // minus the rotary part, and the V width is the GGUF key verbatim.
        let (head_k_mla, v_head_dim) = if deepseek2 {
            // Mirrors `GGML_ASSERT(n_embd_head_qk_nope >= 1)`. Clamping instead would hand the
            // MLA kernels a one-wide NOPE dim and produce garbage with no error.
            let Some(qk_nope) = key_length_mla
                .checked_sub(qk_rope_dim)
                .filter(|nope| *nope > 0)
            else {
                bail!(
                    "deepseek2 MLA: attention.key_length_mla ({key_length_mla}) must exceed \
                     rope.dimension_count ({qk_rope_dim})"
                );
            };
            if value_length_mla == 0 {
                bail!("deepseek2 MLA: attention.value_length_mla must be positive");
            }
            (qk_nope, value_length_mla)
        } else {
            (0, 0)
        };
        let n_expert_groups = if deepseek2 {
            meta_u32(g, &mk("expert_group_count"))?.unwrap_or(0)
        } else {
            0
        };
        let n_expert_groups_used = if deepseek2 {
            meta_u32(g, &mk("expert_group_used_count"))?.unwrap_or(0)
        } else {
            0
        };
        // DeepSeek lightning indexer (V3.2 and V4 both). All three keys are REQUIRED (both
        // `load_arch_hparams` read them with a plain `get_key`), and all three are dimensions the
        // per-layer indexer tensors are shaped by — a zero would mis-shape them with nothing
        // downstream able to notice. V4's indexer differs structurally (no `indexer.attn_k`, no
        // `indexer.k_norm` — its keys come from the compressor) but is described by the same three
        // numbers.
        let (indexer_n_head, indexer_head_size, indexer_top_k) = if deepseek32 || deepseek4 {
            let ix = |k: &str| -> Result<usize> {
                let key = mk(k);
                let v = meta_u64(g, &key)?.with_context(|| format!("{key} missing"))?;
                positive_model_dimension(&key, v)
            };
            (
                ix("attention.indexer.head_count")?,
                ix("attention.indexer.key_length")?,
                ix("attention.indexer.top_k")?,
            )
        } else {
            (0, 0, 0)
        };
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
        // Positive: `qwen35.cpp` places layers by `(i + 1) % full_attn_interval`, which a zero
        // turns into a division by zero there and into "every layer recurrent" here.
        let full_attn_interval = if qwen35 {
            let key = mk("full_attention_interval");
            match meta_u64(g, &key)? {
                Some(value) => positive_model_dimension(&key, value)?,
                None => 4,
            }
        } else {
            0
        };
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
        let req_u64 = |k: &str| -> Result<u64> {
            let key = mk(k);
            meta_u64(g, &key)?.with_context(|| format!("{key} missing"))
        };
        let req_dim = |k: &str| -> Result<usize> { positive_model_dimension(&mk(k), req_u64(k)?) };
        let req_f32 = |k: &str| -> Result<f32> {
            let key = mk(k);
            meta_f64(g, &key)?
                .map(|v| v as f32)
                .with_context(|| format!("{key} missing"))
        };
        // Widths that shape a tensor (`hc_dim = hc_mult * n_embd`, `wo_a`'s group split, `wo_b`'s
        // `o_groups * o_lora_rank` input) are held to positive; a zero would divide by zero or
        // silently collapse a dimension. The remaining three are counts and an epsilon, where zero
        // is a legal — if degenerate — value, so they are only required to be PRESENT.
        let (o_group_count, o_lora_rank, hc_mult, hc_sinkhorn_iters, hash_layer_count) =
            if deepseek4 {
                (
                    req_dim("attention.output_group_count")?,
                    req_dim("attention.output_lora_rank")?,
                    req_dim("hyper_connection.count")?,
                    req_u64("hyper_connection.sinkhorn_iterations")? as usize,
                    req_u64("hash_layer_count")? as usize,
                )
            } else {
                (0, 0, 0, 0, 0)
            };
        let (compress_rope_theta, hc_eps) = if deepseek4 {
            (
                req_f32("attention.compress_rope_freq_base")?,
                req_f32("hyper_connection.epsilon")?,
            )
        } else {
            (0.0, 0.0)
        };
        // `compress_ratios` is the master per-layer switch (see `Config::compress_ratios`). The
        // reference reads the array length FIRST and throws when it is shorter than `block_count`,
        // because `load_arch_tensors` then indexes `[il]` for every layer; the extra entries a
        // longer array carries are simply unused, which is why this takes a prefix rather than
        // demanding an exact length.
        let compress_ratios: Vec<usize> = if deepseek4 {
            let key = mk("attention.compress_ratios");
            let arr = g
                .metadata()
                .get(&key)
                .and_then(MetaValue::as_arr)
                .with_context(|| format!("{key} missing (or not an array)"))?;
            if arr.len() < n_layer {
                bail!(
                    "{key} is shorter than block_count: {} entries for {n_layer} layers",
                    arr.len()
                );
            }
            arr[..n_layer]
                .iter()
                .enumerate()
                .map(|(il, v)| {
                    let r = v.as_u64().unwrap_or(u64::MAX) as usize;
                    // `deepseek4.cpp::load_arch_tensors`: "DeepSeek-V4 loader only supports
                    // compression ratios 0, 4, and 128". An unknown ratio is not a wider variant of
                    // a known one — it decides which tensors the layer HAS — so refuse rather than
                    // round it to the nearest tier.
                    if !matches!(r, 0 | 4 | 128) {
                        bail!("{key}[{il}] = {v:?} is not one of 0, 4, 128");
                    }
                    Ok(r)
                })
                .collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        // `get_key_or_arr(.., n_layer_all)` in the reference: ONE scalar broadcast to every layer, or a
        // per-layer array. `swiglu_clamp_shexp` is the same key with `required = 0` and falls back
        // to the routed clamp when absent, which is what a GGUF declaring only `_exp` means.
        // The reference sizes it by `n_layer_all` (`block_count`), so that is the length checked;
        // only the first `n_layer` entries are layers infr runs (the truncate matters once deepseek4
        // NextN is supported; it is refused today, so `n_layer == n_layer_all` here).
        let clamp_arr = |k: &str| -> Result<Option<Vec<f32>>> {
            Ok(meta_f32_per_layer(g, &mk(k), n_layer_all)?.map(|mut v| {
                v.truncate(n_layer);
                v
            }))
        };
        let (swiglu_clamp_exp, swiglu_clamp_shexp) = if deepseek4 {
            let key = mk("swiglu_clamp_exp");
            let exp = clamp_arr("swiglu_clamp_exp")?.with_context(|| format!("{key} missing"))?;
            let shexp = match clamp_arr("swiglu_clamp_shexp")? {
                Some(v) => v,
                None => exp.clone(),
            };
            (exp, shexp)
        } else {
            (Vec::new(), Vec::new())
        };
        if deepseek4 {
            // `deepseek4.cpp::load_arch_hparams` throws on anything but sqrt-softplus. That is not
            // a placeholder for "the others are untested": the router this arch was trained with is
            // the one that must run, and every other value here names a DIFFERENT function.
            const SQRT_SOFTPLUS: u8 = 4;
            if expert_gating_func != SQRT_SOFTPLUS {
                bail!(
                    "deepseek4 requires sqrt-softplus MoE scoring ({}={SQRT_SOFTPLUS}); got {}",
                    mk("expert_gating_func"),
                    expert_gating_func
                );
            }
            // Keys the reference requires that the SHARED parses further down would otherwise
            // default silently — and each default is wrong in a way nothing downstream can detect:
            // `expert_weights_scale` falls back to unscaled, `expert_feed_forward_length` falls
            // back to `n_ff / n_used`, and `attention.layer_norm_rms_epsilon` falls back to the
            // generic 1e-5.
            for key in [
                "attention.layer_norm_rms_epsilon",
                "expert_feed_forward_length",
                "expert_shared_count",
                "expert_weights_scale",
                "expert_weights_norm",
            ] {
                let key = mk(key);
                if g.metadata().get(&key).is_none() {
                    bail!("{key} missing");
                }
            }
        }
        // V4 keeps deepseek2's Q-LoRA shape (`wq_a → q_a_norm → wq_b`) and nothing else of MLA, so
        // it reads `q_lora_rank` here rather than through the MLA tuple above — which is gated on
        // `deepseek2` and also parses `kv_lora_rank` and the two MLA head lengths, none of which
        // exist in a V4 file. Mandatory, like `deepseek32`'s: there is no lite variant.
        let q_lora_rank = if deepseek4 {
            req_dim("attention.q_lora_rank")?
        } else {
            q_lora_rank
        };
        // DeepSeek2 "lite" detection: the direct `wq` is present instead of the
        // wq_a/q_a_norm/wq_b LoRA triple — a tensor-presence test, per docs/models/deepseek.md § Stage 2.
        // llama.cpp reaches the same conclusion from a layer-count table
        // (`deepseek2.cpp::load_arch_hparams`), which misclassifies any other model with the same
        // depth; the tensors say it directly.
        // V3.2 is never lite — `deepseek32.cpp` reads `q_lora_rank` unconditionally and its tensor
        // loader has no `attn_q` arm at all — so the presence test does not run for it. Without
        // this a V3.2 file that happened to carry a `blk.0.attn_q.weight` would drop the whole
        // wq_a/q_a_norm/wq_b path the model actually has.
        let is_lite =
            deepseek2 && !deepseek32 && g.tensors().iter().any(|t| t.name == "blk.0.attn_q.weight");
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
        // diffusion-gemma's MoE shape (128 experts / 8 used, softmax gating, no extra routed-weight
        // scale) is parsed identically to qwen3moe's — only the FFN it feeds differs (dual FFN:
        // dense ∥ MoE, summed, vs qwen3moe's MoE-only), which is a `seam` graph-build detail.
        // qwen35moe's routed bank is parsed the SAME way too (same softmax + top-k-renormalize
        // gating, confirmed against llama.cpp's `qwen35moe.cpp::build_layer_ffn` — hardcoded
        // `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX`/`norm_w=true`, identical to qwen3moe); only its
        // Qwen2-MoE-style SHARED expert (`shexp_ff` below) is genuinely new.
        let moe = if arch == crate::arch::QWEN3_MOE
            || diffusion_gemma
            || qwen35_moe
            || gemma4_moe
            || llama4
            || deepseek
            || deepseek2
            || deepseek4
            || ernie4_5_moe
        {
            let exp_key = mk("expert_count");
            let n_expert = positive_model_dimension(
                &exp_key,
                meta_u64(g, &exp_key)?.with_context(|| format!("{exp_key} missing"))?,
            )?;
            let used_key = mk("expert_used_count");
            let n_used = positive_model_dimension(
                &used_key,
                meta_u64(g, &used_key)?.with_context(|| format!("{used_key} missing"))?,
            )?;
            if n_used > n_expert {
                bail!("{used_key} ({n_used}) exceeds {exp_key} ({n_expert})");
            }
            if n_expert_groups > 0 {
                let grp_key = mk("expert_group_count");
                let grp_used_key = mk("expert_group_used_count");
                if !n_expert.is_multiple_of(n_expert_groups as usize) {
                    bail!(
                        "{exp_key} ({n_expert}) is not divisible by {grp_key} ({n_expert_groups})"
                    );
                }
                if n_expert_groups > 1 {
                    if n_expert_groups_used == 0 || n_expert_groups_used > n_expert_groups {
                        bail!(
                            "{grp_used_key} ({n_expert_groups_used}) must be in \
                             1..={n_expert_groups} when {grp_key} = {n_expert_groups}"
                        );
                    }
                } else if n_expert_groups_used > n_expert_groups {
                    bail!(
                        "{grp_used_key} ({n_expert_groups_used}) exceeds {grp_key} \
                         ({n_expert_groups})"
                    );
                }
            } else if n_expert_groups_used > 0 {
                bail!(
                    "{} ({n_expert_groups_used}) is set without {}",
                    mk("expert_group_used_count"),
                    mk("expert_group_count"),
                );
            }
            let n_ff_exp = if ernie4_5_moe {
                ernie4_5_moe_expert_ff(g, &mk("expert_feed_forward_length"), n_layer)?
            } else {
                meta_u64(g, &mk("expert_feed_forward_length"))?
                    .map(|v| v as usize)
                    .unwrap_or(n_ff / n_used)
            };
            // llama4 hardcodes SIGMOID gating, NO top-k renormalization, and weight-before-FFN
            // (`models/llama4.cpp::build_arch_graph` → `build_moe_ffn(.., norm_w=false, ..,
            // LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID)` with `weight_before_ffn = arch == LLAMA4`).
            // Its routed-weight scale is `expert_weights_scale` (absent on Scout → unscaled).
            // DeepSeek V1 hardcodes SOFTMAX gating, NO top-k renormalization, weight-after-FFN,
            // and scale from `expert_weights_scale` — matching the reference's
            // `build_deepseek` (`src/models/deepseek.cpp`). Every other MoE arch here is softmax
            // + renormalized top-k, output-weighted, scale 1.0.
            // llama4's and DeepSeek's scale both reach llama.cpp's `build_moe_ffn`, which applies
            // it only when it is neither 0 nor 1, so an absent or zero key means "unscaled".
            // Multiplying by the raw 0 instead silently zeroes every routed expert.
            let routed_weights_scale = || -> Result<f32> {
                Ok(meta_f64(g, &mk("expert_weights_scale"))?
                    .filter(|&s| s != 0.0)
                    .unwrap_or(1.0) as f32)
            };
            let (gating, norm_w, weight_before, scale) = if llama4 {
                (
                    infr_core::graph::MoeGating::Sigmoid,
                    false,
                    true,
                    routed_weights_scale()?,
                )
            } else if deepseek2 || deepseek4 {
                // For the GLM 4.7 Lite test below, `deepseek2.cpp::load_arch_hparams` sizes the
                // vocabulary from `{arch}.vocab_size`, else the token list (not the embedding rows
                // `vocab` is read from).
                let glm47_lite =
                    || -> Result<bool> {
                        let n_vocab = match meta_u64(g, &mk("vocab_size"))? {
                            Some(v) => Some(v),
                            None => md_arr(g.metadata(), "tokenizer.ggml.tokens")?
                                .map(|tokens| tokens.len() as u64),
                        };
                        Ok(GLM47_LITE_N_LAYER.contains(&n_layer)
                            && n_vocab == Some(GLM47_LITE_N_VOCAB))
                    };
                let gating = match expert_gating_func {
                    // 0 = the key is absent. `deepseek2.cpp::load_arch_hparams` fills it in for
                    // the GGUFs written before `expert_gating_func` existed: sigmoid for GLM 4.7
                    // Lite's shape, softmax (the old V2/V2.5 files) otherwise. `deepseek32` and
                    // `deepseek4` require the key, so their 0 is never filled in this way.
                    0 => {
                        if deepseek2 && !deepseek32 && glm47_lite()? {
                            infr_core::graph::MoeGating::Sigmoid
                        } else {
                            infr_core::graph::MoeGating::Softmax
                        }
                    }
                    1 => infr_core::graph::MoeGating::Softmax,
                    2 => infr_core::graph::MoeGating::Sigmoid,
                    4 => infr_core::graph::MoeGating::SqrtSoftplus,
                    // 3 is softmax-over-SELECTED-weights, a different function from 1 — there is
                    // no `MoeGating` for it, and falling back to plain softmax would silently
                    // change the routing rather than fail.
                    other => bail!("{arch}.expert_gating_func = {other} is not supported"),
                };
                (
                    gating,
                    expert_weights_norm,
                    false, // weight-before-FFN: always false for deepseek2
                    routed_weights_scale()?,
                )
            } else if deepseek {
                (
                    infr_core::graph::MoeGating::Softmax,
                    false,
                    false,
                    routed_weights_scale()?,
                )
            } else {
                // qwen3moe, qwen35moe, gemma4 MoE, diffusion-gemma and ernie4_5-moe (whose builder
                // passes `hparams.expert_weights_scale`, a key its loader never reads, so it stays
                // at 0 = unscaled).
                (infr_core::graph::MoeGating::Softmax, true, false, 1.0)
            };
            Some(MoeConfig {
                n_expert,
                n_used,
                n_ff_exp,
                scale,
                gating,
                norm_w,
                weight_before,
                n_expert_groups,
                n_expert_groups_used,
            })
        } else {
            None
        };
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
        let eos = meta_u32(g, "tokenizer.ggml.eos_token_id")?.unwrap_or(2);
        // vocab = token_embd rows (GGUF shape `[n_embd, vocab]`) — read from the tensor header, no load.
        let vocab = g
            .tensors()
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.shape.last().copied())
            .context("token_embd.weight shape")?;
        // qwen35 (gated-DeltaNet hybrid) extras. These metadata keys sit directly under `qwen35.*`
        // (NOT `qwen35.attention.*`).
        let (ssm_d_conv, ssm_d_state, ssm_d_inner, ssm_n_group, ssm_dt_rank) = if qwen35 {
            (
                // Positive: the conv state keeps `ssm_d_conv - 1` past steps.
                positive_model_dimension(
                    &mk("ssm.conv_kernel"),
                    meta_u64(g, &mk("ssm.conv_kernel"))?.context("qwen35 ssm.conv_kernel")?,
                )?,
                meta_u64(g, &mk("ssm.state_size"))?.context("qwen35 ssm.state_size")? as usize,
                meta_u64(g, &mk("ssm.inner_size"))?.context("qwen35 ssm.inner_size")? as usize,
                meta_u64(g, &mk("ssm.group_count"))?.context("qwen35 ssm.group_count")? as usize,
                meta_u64(g, &mk("ssm.time_step_rank"))?.context("qwen35 ssm.time_step_rank")?
                    as usize,
            )
        } else {
            (0, 0, 0, 0, 0)
        };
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
        // llama4 iRoPE + MoE interleave. `interleave_moe_layer_step` defaults to 1 (every layer MoE,
        // as on Scout). The NoPE step: the reference forces the chunked-attention branch whenever
        // `attention.sliding_window` is absent or nonzero, in which case `n_no_rope_layer_step`
        // stays its default 4; only an explicit `sliding_window == 0` disables NoPE (all-rope). The
        // chunk size and the NoPE attention temperature are hardcoded on that branch too; infr
        // implements neither, so the context is capped where they start to matter — see
        // `Config::faithful_ctx_limit`.
        let (moe_interleave_step, no_rope_step, kq_l2norm) = if llama4 {
            let step = meta_u64(g, &mk("interleave_moe_layer_step"))?.unwrap_or(1) as usize;
            let no_rope = match meta_u64(g, &mk("attention.sliding_window"))? {
                Some(0) => 0, // all-rope (swa_type NONE)
                _ => 4,       // chunked branch → default no_rope_layer_step
            };
            // `use_kq_norm = type != LLM_TYPE_17B_128E` (i.e. n_expert != 128).
            let l2 = moe.map(|m| m.n_expert != 128).unwrap_or(true);
            (step, no_rope, l2)
        } else if smollm3 {
            (0, SMOLLM3_NO_ROPE_STEP, false)
        } else if ernie4_5_moe {
            // Required, and asserted positive by the graph builder (`ernie4-5-moe.cpp`).
            let key = mk("interleave_moe_layer_step");
            let step = meta_u64(g, &key)?.with_context(|| format!("{key} missing"))? as usize;
            if step == 0 {
                bail!("{key} must be positive");
            }
            (step, 0, false)
        } else {
            (0, 0, false)
        };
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
        refuse_unapplied_weight_scales(g, &arch, gemma4_moe || diffusion_gemma)?;
        let qkv_bias = qkv_projection_biases(g, &arch, n_layer)?;
        // See `Config::faithful_ctx_limit`.
        let ctx_limit = (llama4 && no_rope_step > 0).then_some(LLAMA4_ATTN_CHUNK - 1);
        // See `Config::attn_temp_scale`. deepseek32's builder reads neither temperature key, so
        // only the deepseek2 string is checked.
        let (attn_temp_scale, attn_temp_floor_scale) = if deepseek2 && !deepseek32 {
            let scale_key = mk("attention.temperature_scale");
            match meta_f64(g, &scale_key)? {
                Some(scale) if scale != 0.0 => {
                    let len_key = mk("attention.temperature_length");
                    // `llm_graph_input_attn_temp::set_input` asserts a nonzero floor scale.
                    let len = meta_u64(g, &len_key)?.unwrap_or(0);
                    if len == 0 {
                        bail!(
                            "{scale_key} = {scale} needs a positive {len_key} (the position the \
                             attention temperature starts from); the file has none"
                        );
                    }
                    let Ok(len) = u32::try_from(len) else {
                        bail!("{len_key} = {len} does not fit the reference's u32");
                    };
                    (scale as f32, len)
                }
                _ => (0.0, 0),
            }
        } else {
            (0.0, 0)
        };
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

/// qwen35's `{arch}.attention.recurrent_layers`: which of the `n_layer_all` blocks are
/// gated-DeltaNet (recurrent) rather than full attention.
///
/// `qwen35.cpp`/`qwen35moe.cpp` read this key FIRST (`get_key_or_arr`: a per-block bool array of
/// length `n_layer_all`, or one scalar for every block) and fall back to the periodic
/// `full_attention_interval` rule — block `i` is recurrent iff `i < n_layer` and
/// `(i + 1) % full_attention_interval != 0`, the trailing NextN blocks never — only when it is
/// absent. infr places its layers by that periodic rule alone, so a file carrying the key is
/// accepted only if the key says exactly what the rule would; any other layout is refused by
/// name.
fn check_recurrent_layers(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_layer: usize,
    full_attn_interval: usize,
) -> Result<()> {
    let Some(v) = g.metadata().get(key) else {
        return Ok(());
    };
    let flag = |v: &MetaValue| match v {
        MetaValue::Bool(b) => Some(*b),
        v => v.as_u64().map(|x| x != 0),
    };
    let declared: Vec<bool> = match v {
        MetaValue::Arr(a) => {
            check_per_layer_len(key, a.len(), n_layer_all)?;
            a.iter()
                .map(|x| flag(x).with_context(|| format!("{key}: not a bool array")))
                .collect::<Result<_>>()?
        }
        v => vec![flag(v).with_context(|| format!("{key}: not a bool"))?; n_layer_all],
    };
    let periodic = |i: usize| qwen35_recurrent_block(i, n_layer, full_attn_interval);
    if let Some(i) = (0..n_layer_all).find(|&i| declared[i] != periodic(i)) {
        bail!(
            "{key} marks block {i} {} but infr places qwen35 layers by \
             full_attention_interval = {full_attn_interval}, which makes it {}; only that \
             periodic layout is supported",
            if declared[i] {
                "recurrent"
            } else {
                "full attention"
            },
            if periodic(i) {
                "recurrent"
            } else {
                "full attention"
            },
        );
    }
    Ok(())
}

/// `get_mscale(f, mscale) / get_mscale(f, mscale_all_dims)`: what `llama-context.cpp` sets a
/// YaRN file's `cparams.yarn_attn_factor` to when it declares a `yarn_log_multiplier` (`log_mul`,
/// the `mscale_all_dims` there), before dividing it by `1 + 0.1·ln(f)` and multiplying in
/// `rope.scaling.attn_factor`. `get_mscale(f, m) = 0.1·m·ln(f) + 1` for `f > 1`, else 1.
///
/// The rule is keyed on the arch string: `mscale` is 1, except on `deepseek2` with a multiplier
/// other than 1, where it is the multiplier itself and the ratio is exactly 1. `deepseek32` has no
/// such case, so there a multiplier other than 1 leaves a ratio, in the rope magnitude
/// ([`mla_rope_mscale`]) and in the MLA score scale the runner derives from it both.
pub(crate) fn yarn_mscale_ratio(deepseek32: bool, factor: f32, log_mul: f32) -> f32 {
    let get_mscale = |m: f32| {
        if factor <= 1.0 {
            1.0
        } else {
            0.1 * m * infr_core::math::ln(factor) + 1.0
        }
    };
    let mscale = if !deepseek32 && log_mul != 1.0 {
        log_mul
    } else {
        1.0
    };
    get_mscale(mscale) / get_mscale(log_mul)
}

/// The magnitude ggml's rope gives a DeepSeek MLA model's `q_pe`/`k_pe` (and V3.2's indexer
/// q/k): llama.cpp's `attn_factor_org`.
///
/// `ggml_rope_ext` multiplies both `cos` and `sin` by `mscale = attn_factor`, times
/// `1 + 0.1·ln(1/freq_scale)` when `ext_factor != 0` (`rope_yarn`). `llama-context.cpp` sets
/// `attn_factor` (`cparams.yarn_attn_factor`) for YaRN to [`yarn_mscale_ratio`] —
/// `get_mscale(f, 1)` when there is no `yarn_log_multiplier` — divided by that same
/// `1 + 0.1·ln(f)` and times `rope.scaling.attn_factor`; without YaRN it is
/// `rope.scaling.attn_factor` alone. The two `1 + 0.1·ln(f)` cancel, leaving the ratio times
/// `rope.scaling.attn_factor`, which on `deepseek2` with a multiplier is that factor alone.
///
/// [`Config::mla_rope_magnitude`] hands this to the runner, which applies it.
fn mla_rope_mscale(
    deepseek32: bool,
    yarn: bool,
    factor: f32,
    log_mul: f32,
    attn_factor: f32,
) -> f32 {
    if !yarn {
        return attn_factor;
    }
    let ratio = if log_mul != 0.0 {
        yarn_mscale_ratio(deepseek32, factor, log_mul)
    } else if factor > 1.0 {
        // `get_mscale(f, 1)`.
        0.1 * infr_core::math::ln(factor) + 1.0
    } else {
        1.0
    };
    ratio * attn_factor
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

/// qwen35 / qwen35moe's `rope.dimension_sections`, read as close to llama.cpp's
/// `get_key_or_arr(…, 4, true)` as the metadata lets it: a missing key, an array whose length is
/// not four and a non-integer entry are refused, as there; a scalar is taken for all four only as
/// a signed integer, since llama.cpp's scalar path reads an INT32 and throws on a UINT32. Integer
/// widths are not told apart beyond that: `MetaValue` folds every unsigned width into `U64` and
/// every signed one into `I64`. llama.cpp holds the sections as `int`, so a section outside
/// `0..=i32::MAX` is refused too, which is what keeps every later use of them in range.
fn qwen35_rope_sections(g: &Gguf, arch: &str) -> Result<[u32; 4]> {
    let key = format!("{arch}.rope.dimension_sections");
    rope_sections_from(&key, g.metadata().get(&key))
}

/// [`qwen35_rope_sections`]' rules over the value `key` holds (`None` when it is missing).
fn rope_sections_from(key: &str, v: Option<&MetaValue>) -> Result<[u32; 4]> {
    let Some(v) = v else {
        bail!("{key} is missing: llama.cpp requires it");
    };
    let section = |what: String, n: Option<u64>| -> Result<u32> {
        n.and_then(|n| u32::try_from(n).ok())
            .filter(|&n| i32::try_from(n).is_ok())
            .with_context(|| format!("{what} is not an integer in 0..=i32::MAX"))
    };
    if let MetaValue::I64(one) = v {
        let one = section(format!("{key} = {one}"), u64::try_from(*one).ok())?;
        return Ok([one; 4]);
    }
    let arr = v
        .as_arr()
        .with_context(|| format!("{key} is {v:?}, neither an integer nor an array"))?;
    if arr.len() != 4 {
        bail!("{key} has {} entries, not 4", arr.len());
    }
    let mut sections = [0u32; 4];
    for (i, (s, e)) in sections.iter_mut().zip(arr).enumerate() {
        *s = section(format!("{key}[{i}] = {e:?}"), e.as_u64())?;
    }
    Ok(sections)
}

/// Interleaved M-RoPE sections that rotate every one of `pairs` pairs (none to the fourth
/// stream), as the real qwen35 files' `[11, 11, 10, 0]` does at 32: test fixtures give their
/// qwen35 models these.
#[cfg(test)]
pub(crate) fn qwen35_text_sections(pairs: usize) -> [u32; 4] {
    let p = pairs as u32;
    [p.div_ceil(3), (p + 1) / 3, p / 3, 0]
}

/// The first of `pairs` rotary pairs that ggml's interleaved M-RoPE (`ggml_mrope_cache_init`,
/// `is_imrope`) gives to the fourth stream for these `sections`, or `None` when every pair takes
/// one of the first three. Pair `j`'s sector is `j % Σsections`; a sector `≡ 1 (mod 3)` below
/// `3·sections[1]` takes the second stream, `≡ 2` below `3·sections[2]` the third, `≡ 0` below
/// `3·sections[0]` the first, and any other the fourth. Text feeds `(p, p, p, 0)`, so the first
/// three rotate alike and the fourth not at all. All-zero sections are `Some(0)`: ggml would
/// divide by zero. The arithmetic is in `u64` over `u32` sections, so neither the sum of four nor
/// three times one can overflow.
fn imrope_unrotated_pair(sections: [u32; 4], pairs: usize) -> Option<usize> {
    let sections = sections.map(u64::from);
    let total: u64 = sections.iter().sum();
    if total == 0 {
        return (pairs > 0).then_some(0);
    }
    (0..pairs).find(|&j| {
        let sector = j as u64 % total;
        let lane = match sector % 3 {
            1 => sections[1],
            2 => sections[2],
            _ => sections[0],
        };
        sector >= 3 * lane
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

    /// A dense four-key fixture of `arch` with `meta` added, parsed.
    fn rope_fixture(tag: &str, arch: &str, meta: Vec<(String, Meta)>) -> Result<Config> {
        let mut model = arch_fixture(
            arch,
            &[
                ("block_count", 1),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
            ],
        );
        model.meta.extend(meta);
        config_from_fixture(tag, &model)
    }

    fn refusal(result: Result<Config>) -> String {
        match result {
            Ok(_) => panic!("the file loaded"),
            Err(err) => err.to_string(),
        }
    }

    /// A declared scaling that changes an angle is refused on a plain-RoPE arch, naming the
    /// arch, the type and the factor; an absent type is llama.cpp's `linear`.
    #[test]
    fn a_declared_rope_scaling_infr_does_not_apply_is_refused() {
        let scaling = |ty: Option<&str>, factor: f32| {
            let mut meta = vec![("qwen3.rope.scaling.factor".to_string(), Meta::F32(factor))];
            meta.extend(ty.map(|t| ("qwen3.rope.scaling.type".to_string(), Meta::Str(t.into()))));
            meta
        };
        // `yarn` is applied on qwen2 / qwen3 / qwen3moe and deepseek2 / deepseek32 alone: llama
        // keeps its refusal.
        let why = refusal(rope_fixture(
            "rope-yarn",
            "llama",
            vec![
                (
                    "llama.rope.scaling.type".to_string(),
                    Meta::Str("yarn".into()),
                ),
                ("llama.rope.scaling.factor".to_string(), Meta::F32(4.0)),
            ],
        ));
        for part in ["llama", "\"yarn\" with factor 4", "B-ROPE-SCALING"] {
            assert!(why.contains(part), "{part:?} missing from {why:?}");
        }
        // A qwen3 `linear` factor is still refused, and so is `yarn` whose `ext_factor` is 0 (that
        // is `linear` scaling to llama.cpp).
        let mut no_ramp = scaling(Some("yarn"), 4.0);
        no_ramp.push((
            "qwen3.rope.scaling.yarn_ext_factor".to_string(),
            Meta::F32(0.0),
        ));
        let why = refusal(rope_fixture("rope-yarn-ext0", "qwen3", no_ramp));
        assert!(why.contains("\"yarn\" with factor 4"), "{why:?}");
        let why = refusal(rope_fixture("rope-bare", "qwen3", scaling(None, 4.0)));
        assert!(why.contains("\"linear\" with factor 4"), "{why:?}");
        // gemma3's `linear` loads (below); every other type there is still refused, and so is a
        // qwen3 `linear`, above.
        let why = refusal(rope_fixture(
            "rope-g3-yarn",
            "gemma3",
            vec![
                (
                    "gemma3.rope.scaling.type".to_string(),
                    Meta::Str("yarn".into()),
                ),
                ("gemma3.rope.scaling.factor".to_string(), Meta::F32(8.0)),
            ],
        ));
        assert!(
            why.contains("gemma3") && why.contains("\"yarn\" with factor 8"),
            "{why:?}"
        );
        let old = vec![("llama.rope.scale_linear".to_string(), Meta::F32(2.0))];
        let why = refusal(rope_fixture("rope-old-key", "llama", old));
        assert!(why.contains("\"linear\" with factor 2"), "{why:?}");
    }

    /// A gemma3 file declaring `linear` 8 loads and divides the angles of its global layers alone:
    /// every sliding-window layer gets no divisor (llama.cpp's `get_rope_freq_scale`), and a file
    /// that declares none, `none`, or a unit factor has no divisor anywhere.
    #[test]
    fn gemma3_linear_scaling_divides_the_global_layers_alone() {
        let gemma3 = |tag: &str, meta: Vec<(String, Meta)>| {
            let mut model = arch_fixture(
                "gemma3",
                &[
                    ("block_count", 6),
                    ("embedding_length", 8),
                    ("attention.head_count", 2),
                    ("feed_forward_length", 16),
                    ("attention.sliding_window", 4),
                    ("attention.sliding_window_pattern", 3),
                ],
            );
            model.meta.extend(meta);
            config_from_fixture(tag, &model).unwrap_or_else(|e| panic!("{tag}: {e}"))
        };
        let scaling = |ty: Option<&str>, factor: f32| {
            let mut meta = vec![("gemma3.rope.scaling.factor".to_string(), Meta::F32(factor))];
            meta.extend(ty.map(|t| ("gemma3.rope.scaling.type".to_string(), Meta::Str(t.into()))));
            meta
        };
        for (tag, ty) in [("g3-linear", Some("linear")), ("g3-bare", None)] {
            let cfg = gemma3(tag, scaling(ty, 8.0));
            assert_eq!(cfg.rope_linear_factor, 8.0, "{tag}");
            assert_eq!(
                cfg.linear_rope_divisors(),
                Some(vec![8.0; cfg.rope_dim / 2])
            );
            let scaled: Vec<bool> = (0..6).map(|l| cfg.layer_linear_rope(l)).collect();
            assert_eq!(scaled, [false, false, true, false, false, true], "{tag}");
            assert!(
                !cfg.rope_scaling_yarn && cfg.yarn_score_gain() == 1.0,
                "linear has no magnitude"
            );
        }
        for (tag, ty, factor) in [
            ("g3-none", Some("none"), 8.0),
            ("g3-unit", Some("linear"), 1.0),
            ("g3-zero", Some("linear"), 0.0),
        ] {
            let cfg = gemma3(tag, scaling(ty, factor));
            assert!(cfg.linear_rope_divisors().is_none(), "{tag}");
            assert!((0..6).all(|l| !cfg.layer_linear_rope(l)), "{tag}");
        }
        let mut ext = scaling(Some("linear"), 8.0);
        ext.push((
            "gemma3.rope.scaling.yarn_ext_factor".to_string(),
            Meta::F32(1.0),
        ));
        let why = refusal(rope_fixture("g3-linear-ext", "gemma3", ext));
        assert!(why.contains("yarn_ext_factor = 1"), "{why:?}");
        let mut attn = scaling(Some("linear"), 8.0);
        attn.push((
            "gemma3.rope.scaling.yarn_attn_factor".to_string(),
            Meta::F32(1.25),
        ));
        let why = refusal(rope_fixture("g3-linear-attn", "gemma3", attn));
        assert!(why.contains("yarn_attn_factor = 1.25"), "{why:?}");
        let mut unit = scaling(Some("linear"), 8.0);
        unit.push((
            "gemma3.rope.scaling.yarn_attn_factor".to_string(),
            Meta::F32(1.0),
        ));
        rope_fixture("g3-linear-attn-1", "gemma3", unit).expect("a unit yarn_attn_factor loads");
    }

    /// A qwen3 file declaring YaRN loads, and its knobs are read the way `load_hparams` and
    /// `llama-context.cpp` read them: the original context from its key (else `context_length`),
    /// the ramp corners and `ext_factor` from theirs (else llama.cpp's defaults), the factor from
    /// `rope.scaling.factor`.
    #[test]
    fn a_qwen3_file_declaring_yarn_loads_with_llama_cpps_knobs() {
        let yarn = |extra: Vec<(&str, Meta)>| {
            let mut meta = vec![
                (
                    "qwen3.rope.scaling.type".to_string(),
                    Meta::Str("yarn".into()),
                ),
                ("qwen3.rope.scaling.factor".to_string(), Meta::F32(4.0)),
                ("qwen3.context_length".to_string(), Meta::U32(40960)),
            ];
            meta.extend(extra.into_iter().map(|(k, v)| (format!("qwen3.{k}"), v)));
            meta
        };
        let cfg = rope_fixture("yarn-default", "qwen3", yarn(vec![])).expect("qwen3 YaRN loads");
        assert!(cfg.rope_scaling_yarn);
        assert_eq!(cfg.rope_scaling_factor, 4.0);
        assert_eq!(
            cfg.rope_scaling_orig_ctx, 40960,
            "the trained context, when none is given"
        );
        assert_eq!((cfg.rope_attn_factor, cfg.rope_yarn_ext_factor), (1.0, 1.0));
        assert_eq!(
            (cfg.rope_yarn_beta_fast, cfg.rope_yarn_beta_slow),
            (32.0, 1.0)
        );
        assert_eq!(
            cfg.yarn_rope_divisors().expect("divisors").len(),
            cfg.rope_dim / 2
        );

        let cfg = rope_fixture(
            "yarn-set",
            "qwen3",
            yarn(vec![
                ("rope.scaling.original_context_length", Meta::U32(8192)),
                ("rope.scaling.yarn_beta_fast", Meta::F32(16.0)),
                ("rope.scaling.yarn_beta_slow", Meta::F32(2.0)),
                ("rope.scaling.yarn_ext_factor", Meta::F32(0.5)),
                ("rope.scaling.attn_factor", Meta::F32(1.25)),
            ]),
        )
        .expect("qwen3 YaRN with every knob loads");
        assert_eq!(cfg.rope_scaling_orig_ctx, 8192);
        assert_eq!(
            (cfg.rope_yarn_beta_fast, cfg.rope_yarn_beta_slow),
            (16.0, 2.0)
        );
        assert_eq!(
            (cfg.rope_yarn_ext_factor, cfg.rope_attn_factor),
            (0.5, 1.25)
        );

        // A negative `ext_factor` is llama.cpp's "not set".
        let cfg = rope_fixture(
            "yarn-ext-unset",
            "qwen3",
            yarn(vec![("rope.scaling.yarn_ext_factor", Meta::F32(-1.0))]),
        )
        .expect("loads");
        assert_eq!(cfg.rope_yarn_ext_factor, 1.0);
    }

    /// qwen2 applies YaRN on the same path as qwen3; an arch that does not is refused, and so is
    /// a rope that covers less than the head, where the score cannot carry the magnitude.
    #[test]
    fn yarn_applies_on_the_qwen_archs_and_needs_a_rope_over_the_whole_head() {
        for arch in ["qwen2", "qwen3"] {
            let meta = vec![
                (
                    format!("{arch}.rope.scaling.type"),
                    Meta::Str("yarn".into()),
                ),
                (format!("{arch}.rope.scaling.factor"), Meta::F32(4.0)),
            ];
            let cfg = rope_fixture(&format!("yarn-{arch}"), arch, meta)
                .unwrap_or_else(|e| panic!("{arch}: {e}"));
            assert!(cfg.yarn_rope_divisors().is_some(), "{arch}");
            assert!(cfg.yarn_score_gain() > 1.0, "{arch}");
        }
        let narrow = vec![
            (
                "qwen3.rope.scaling.type".to_string(),
                Meta::Str("yarn".into()),
            ),
            ("qwen3.rope.scaling.factor".to_string(), Meta::F32(4.0)),
            ("qwen3.rope.dimension_count".to_string(), Meta::U32(2)),
        ];
        let why = refusal(rope_fixture("yarn-narrow", "qwen3", narrow));
        assert!(why.contains("rope of 2 dims over heads of 4"), "{why:?}");
    }

    /// A YaRN file's `rope.scaling.attn_factor` is applied (in the magnitude), while without YaRN
    /// it is still refused; a YaRN file of factor 1 and attn_factor 1 is plain RoPE.
    #[test]
    fn yarn_takes_the_attn_factor_the_plain_rope_refuses() {
        let meta = |attn: f32| {
            vec![
                (
                    "qwen3.rope.scaling.type".to_string(),
                    Meta::Str("yarn".into()),
                ),
                ("qwen3.rope.scaling.factor".to_string(), Meta::F32(4.0)),
                (
                    "qwen3.rope.scaling.attn_factor".to_string(),
                    Meta::F32(attn),
                ),
            ]
        };
        let cfg = rope_fixture("yarn-af", "qwen3", meta(1.25)).expect("YaRN applies it");
        assert_eq!(cfg.rope_attn_factor, 1.25);
        let plain = vec![
            (
                "qwen3.rope.scaling.type".to_string(),
                Meta::Str("yarn".into()),
            ),
            ("qwen3.rope.scaling.factor".to_string(), Meta::F32(1.0)),
        ];
        let cfg = rope_fixture("yarn-unit", "qwen3", plain).expect("loads");
        assert!(!cfg.rope_scaling_yarn && cfg.yarn_rope_divisors().is_none());
    }

    /// What scales nothing loads: `none` whatever the factor, and an absent, zero or unit
    /// factor (bitnet's converter writes `linear` 1).
    #[test]
    fn a_rope_scaling_that_scales_nothing_loads() {
        for (tag, ty, factor) in [
            ("rope-none", Some("none"), Some(4.0)),
            ("rope-unit", Some("linear"), Some(1.0)),
            ("rope-zero", Some("linear"), Some(0.0)),
            ("rope-nofactor", Some("yarn"), None),
            ("rope-plain", None, None),
        ] {
            let mut meta = Vec::new();
            meta.extend(ty.map(|t| ("qwen3.rope.scaling.type".to_string(), Meta::Str(t.into()))));
            meta.extend(factor.map(|f| ("qwen3.rope.scaling.factor".to_string(), Meta::F32(f))));
            rope_fixture(tag, "qwen3", meta).unwrap_or_else(|e| panic!("{tag}: {e}"));
        }
    }

    /// `longrope`, and a type llama.cpp does not know, are refused whatever the factor.
    #[test]
    fn longrope_and_unknown_scaling_types_are_refused() {
        let ty = |t: &str| vec![("llama.rope.scaling.type".to_string(), Meta::Str(t.into()))];
        let why = refusal(rope_fixture("rope-longrope", "llama", ty("longrope")));
        assert!(why.contains("\"longrope\""), "{why:?}");
        let why = refusal(rope_fixture("rope-unknown", "llama", ty("ntk")));
        assert!(why.contains("llama.rope.scaling.type = \"ntk\""), "{why:?}");
    }

    /// The LongRoPE factor tensors are refused on any arch, whatever the metadata says.
    #[test]
    fn longrope_factor_tensors_are_refused() {
        for name in ["rope_factors_long.weight", "rope_factors_short.weight"] {
            let mut model = arch_fixture(
                "llama",
                &[
                    ("block_count", 1),
                    ("embedding_length", 8),
                    ("attention.head_count", 2),
                    ("feed_forward_length", 16),
                ],
            );
            model
                .tensors
                .push(TensorSpec::new(name, vec![2], Fill::Exact(vec![1.0; 2])));
            let why = refusal(config_from_fixture("rope-factors", &model));
            assert!(why.starts_with(name) && why.contains("LongRoPE"), "{why:?}");
        }
    }

    /// `rope.scaling.attn_factor` other than 1 is refused where infr does not apply it, and loads
    /// at 1.
    #[test]
    fn an_unapplied_rope_attn_factor_is_refused() {
        let af = |v: f32| vec![("qwen3.rope.scaling.attn_factor".to_string(), Meta::F32(v))];
        let why = refusal(rope_fixture("rope-attn", "qwen3", af(1.25)));
        assert!(
            why.contains("qwen3.rope.scaling.attn_factor = 1.25"),
            "{why:?}"
        );
        rope_fixture("rope-attn-1", "qwen3", af(1.0)).expect("an attn_factor of 1 loads");
    }

    /// A sliding-window rope dimension other than the rope dimension is refused outside gemma4,
    /// and loads when it matches.
    #[test]
    fn an_unread_sliding_window_rope_dimension_is_refused() {
        let dims = |swa: u32| {
            vec![
                ("qwen3.rope.dimension_count".to_string(), Meta::U32(4)),
                ("qwen3.rope.dimension_count_swa".to_string(), Meta::U32(swa)),
            ]
        };
        let why = refusal(rope_fixture("rope-swa-dim", "qwen3", dims(2)));
        assert!(
            why.contains("qwen3.rope.dimension_count_swa = 2"),
            "{why:?}"
        );
        rope_fixture("rope-swa-same", "qwen3", dims(4)).expect("a matching swa dimension loads");
    }

    /// A `rope.scaling.type` that is not a string is refused, as llama.cpp's typed read throws.
    #[test]
    fn a_mistyped_rope_scaling_type_is_refused() {
        let meta = vec![("qwen3.rope.scaling.type".to_string(), Meta::U32(2))];
        let why = refusal(rope_fixture("rope-type-u32", "qwen3", meta));
        assert!(
            why.contains("qwen3.rope.scaling.type is") && why.contains("not a string"),
            "{why:?}"
        );
    }

    /// llama4 reads `rope.freq_base_swa` for its chunked layers and infr does not: a base other
    /// than `rope.freq_base` is refused, the same one loads, and an arch whose reference does not
    /// read the key ignores it as llama.cpp does.
    #[test]
    fn an_unread_sliding_window_rope_base_is_refused() {
        let bases = |arch: &str, swa: f32| {
            vec![
                (format!("{arch}.rope.freq_base"), Meta::F32(5.0e5)),
                (format!("{arch}.rope.freq_base_swa"), Meta::F32(swa)),
            ]
        };
        let llama4 = |tag: &str, swa: f32| {
            let mut model = arch_fixture(
                "llama4",
                &[
                    ("block_count", 1),
                    ("embedding_length", 8),
                    ("attention.head_count", 2),
                    ("feed_forward_length", 16),
                    ("expert_count", 4),
                    ("expert_used_count", 1),
                ],
            );
            model.meta.extend(bases("llama4", swa));
            config_from_fixture(tag, &model)
        };
        let why = refusal(llama4("rope-l4-base", 1.0e4));
        assert!(why.contains("llama4.rope.freq_base_swa = 10000"), "{why:?}");
        llama4("rope-l4-same", 5.0e5).expect("the same base loads");
        rope_fixture("rope-q3-base", "qwen3", bases("qwen3", 1.0e4))
            .expect("qwen3's reference does not read the key");
    }

    /// The real qwen35 sections put every pair in the first three interleaved M-RoPE streams; a
    /// fourth-stream section, or sections out of proportion, leave a pair unrotated.
    #[test]
    fn imrope_sections_that_leave_a_pair_unrotated_are_found() {
        assert_eq!(imrope_unrotated_pair([11, 11, 10, 0], 32), None);
        assert_eq!(imrope_unrotated_pair([12, 10, 10, 0], 32), Some(31));
        assert_eq!(imrope_unrotated_pair([11, 11, 9, 1], 32), Some(29));
        assert_eq!(imrope_unrotated_pair([0, 0, 0, 0], 32), Some(0));
    }

    /// The qwen35 refusal through a parse: the real sections load, the two other shapes do not.
    #[test]
    fn qwen35_rope_sections_with_an_unrotated_pair_are_refused() {
        let with = |tag: &str, sections: Vec<u32>| {
            let mut keys = QWEN35_BASE_KEYS.to_vec();
            keys.retain(|(k, _)| *k != "embedding_length" && *k != "attention.head_count");
            keys.extend([
                ("embedding_length", 128),
                ("attention.head_count", 2),
                ("ssm.conv_kernel", 4),
                ("rope.dimension_count", 64),
            ]);
            let mut model = arch_fixture("qwen35", &keys);
            set_meta(&mut model, "qwen35.rope.dimension_sections", Some(sections));
            config_from_fixture(tag, &model)
        };
        with("rope-q35-real", vec![11, 11, 10, 0]).expect("[11, 11, 10, 0] rotates every pair");
        for (tag, sections, pair) in [
            ("rope-q35-prop", vec![12, 10, 10, 0], 31),
            ("rope-q35-fourth", vec![11, 11, 9, 1], 29),
        ] {
            let why = refusal(with(tag, sections));
            assert!(
                why.contains(&format!("rotary pair {pair} of 32")),
                "{why:?}"
            );
        }
    }

    /// Replace (or, with `None`, remove) one metadata key of a fixture.
    fn set_meta(model: &mut SyntheticModel, key: &str, value: Option<Vec<u32>>) {
        model.meta.retain(|(k, _)| k != key);
        model
            .meta
            .extend(value.map(|v| (key.to_string(), Meta::U32Arr(v))));
    }

    /// `rope.dimension_sections` is required on qwen35 and holds integers, as llama.cpp's
    /// `get_key_or_arr(…, 4, true)` reads it: a missing key, a non-integer entry and a length
    /// other than four are refused; one INT32 stands for all four, and a UINT32 scalar is
    /// refused, as llama.cpp's scalar read throws on it.
    #[test]
    fn qwen35_rope_sections_are_read_as_llama_cpp_reads_them() {
        let mut keys = QWEN35_BASE_KEYS.to_vec();
        keys.push(("ssm.conv_kernel", 4));
        let key = "qwen35.rope.dimension_sections";
        let mut model = arch_fixture("qwen35", &keys);
        config_from_fixture("rope-q35-fixture", &model).expect("the fixture's sections load");

        set_meta(&mut model, key, None);
        let why = refusal(config_from_fixture("rope-q35-missing", &model));
        assert!(
            why.contains("qwen35.rope.dimension_sections is missing"),
            "{why:?}"
        );

        model.meta.push((
            key.to_string(),
            Meta::StrArr(vec!["1".into(), "1".into(), "0".into(), "0".into()]),
        ));
        let why = refusal(config_from_fixture("rope-q35-str", &model));
        assert!(
            why.contains("qwen35.rope.dimension_sections[0] = ") && why.contains("not an integer"),
            "{why:?}"
        );

        set_meta(&mut model, key, Some(vec![1, 1, 0]));
        let why = refusal(config_from_fixture("rope-q35-len", &model));
        assert!(why.contains("has 3 entries, not 4"), "{why:?}");

        model.meta.retain(|(k, _)| k != key);
        model.meta.push((key.to_string(), Meta::U32(1)));
        let why = refusal(config_from_fixture("rope-q35-u32", &model));
        assert!(why.contains("neither an integer nor an array"), "{why:?}");

        model.meta.retain(|(k, _)| k != key);
        model.meta.push((key.to_string(), Meta::I32(1)));
        let cfg = config_from_fixture("rope-q35-scalar", &model).expect("one INT32 for all four");
        assert_eq!(cfg.rope_sections, [1, 1, 1, 1]);
    }

    /// A section outside `0..=i32::MAX` (llama.cpp holds them as `int`) is refused, so the
    /// M-RoPE check's arithmetic never sees one; `i32::MAX` itself is read and checked without
    /// overflowing.
    #[test]
    fn rope_sections_outside_the_int32_range_are_refused() {
        let key = "qwen35.rope.dimension_sections";
        let arr = |v: [u64; 4]| MetaValue::Arr(v.map(MetaValue::U64).to_vec());
        let big = i32::MAX as u64;
        for bad in [
            [u64::MAX, 0, 0, 0],
            [big + 1, 0, 0, 0],
            [0, 0, 0, u32::MAX as u64],
        ] {
            let err = rope_sections_from(key, Some(&arr(bad))).expect_err("out of range");
            assert!(
                err.to_string().contains("not an integer in 0..=i32::MAX"),
                "{err}"
            );
        }
        let err = rope_sections_from(key, Some(&MetaValue::I64(big as i64 + 1))).unwrap_err();
        assert!(
            err.to_string().contains("not an integer in 0..=i32::MAX"),
            "{err}"
        );
        let max = rope_sections_from(key, Some(&arr([big; 4]))).expect("i32::MAX is in range");
        assert_eq!(max, [i32::MAX as u32; 4]);
        assert_eq!(imrope_unrotated_pair(max, 32), None);
        assert_eq!(
            imrope_unrotated_pair([i32::MAX as u32, 0, 0, 0], 32),
            Some(1)
        );
    }

    /// deepseek2 takes its factor where llama.cpp does: `rope.scale_linear` when
    /// `rope.scaling.factor` is absent, and zero as no scaling.
    #[test]
    fn deepseek2_reads_the_rope_factor_where_llama_cpp_does() {
        let parse = |tag: &str, factor: (&str, f32)| {
            let mut model = deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
            model.meta.extend([
                (
                    "deepseek2.rope.scaling.type".to_string(),
                    Meta::Str("yarn".into()),
                ),
                (format!("deepseek2.{}", factor.0), Meta::F32(factor.1)),
            ]);
            config_from_fixture(tag, &model).expect("a yarn deepseek2 file loads")
        };
        let cfg = parse("rope-ds2-old-key", ("rope.scale_linear", 40.0));
        assert_eq!(cfg.rope_scaling_factor, 40.0);
        let cfg = parse("rope-ds2-zero", ("rope.scaling.factor", 0.0));
        assert_eq!(cfg.rope_scaling_factor, 1.0);
    }

    /// deepseek2 applies `yarn` and nothing else: a `linear` factor is refused there.
    #[test]
    fn deepseek2_refuses_a_rope_scaling_other_than_yarn() {
        let mut model = deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
        model.meta.extend([
            (
                "deepseek2.rope.scaling.type".to_string(),
                Meta::Str("linear".into()),
            ),
            ("deepseek2.rope.scaling.factor".to_string(), Meta::F32(4.0)),
        ]);
        let why = refusal(config_from_fixture("rope-ds2-linear", &model));
        assert!(
            why.contains("deepseek2") && why.contains("\"linear\" with factor 4"),
            "{why:?}"
        );
    }

    /// Minimal `deepseek2` GGUF carrying exactly `keys` (each prefixed with `deepseek2.`) plus a
    /// single dummy tensor — enough for `Config::from_gguf` to reach the MLA and MoE parses.
    fn deepseek2_fixture(keys: &[(&str, u32)]) -> SyntheticModel {
        arch_fixture("deepseek2", keys)
    }

    /// Minimal `arch` GGUF carrying exactly `keys` (each prefixed with `{arch}.`) plus a single
    /// dummy tensor.
    fn arch_fixture(arch: &str, keys: &[(&str, u32)]) -> SyntheticModel {
        let mut meta = vec![("general.architecture".to_string(), Meta::Str(arch.into()))];
        meta.extend(
            keys.iter()
                .map(|(key, value)| (format!("{arch}.{key}"), Meta::U32(*value))),
        );
        if arch == crate::arch::QWEN35 || arch == crate::arch::QWEN35_MOE {
            // The sections llama.cpp requires, rotating every pair of the rope dimension.
            let key = |k: &str| keys.iter().find(|(name, _)| *name == k).map(|&(_, v)| v);
            let rope_dim = key("rope.dimension_count").unwrap_or_else(|| {
                let heads = key("attention.head_count").unwrap_or(1).max(1);
                key("embedding_length").unwrap_or(0) / heads
            });
            meta.push((
                format!("{arch}.rope.dimension_sections"),
                Meta::U32Arr(qwen35_text_sections(rope_dim as usize / 2).to_vec()),
            ));
        }
        SyntheticModel {
            meta,
            tensors: vec![dummy_embd()],
        }
    }

    /// The one tensor every fixture carries: a zero `token_embd.weight`.
    fn dummy_embd() -> TensorSpec {
        TensorSpec::new("token_embd.weight", vec![8, 1], Fill::Exact(vec![0.0; 8]))
    }

    /// Write a fixture to a uniquely-named temp file, parse it, and clean up.
    fn config_from_fixture(name: &str, model: &SyntheticModel) -> Result<Config> {
        let tmp = TempGguf::write(name, model);
        let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
        Config::from_gguf(&gguf)
    }

    fn gemma4_zero_kv_heads_fixture() -> SyntheticModel {
        let mut model = arch_fixture(
            "gemma4",
            &[
                ("block_count", 1),
                ("embedding_length", 8),
                ("attention.head_count", 8),
                ("feed_forward_length", 16),
            ],
        );
        model.meta.push((
            "gemma4.attention.head_count_kv".to_string(),
            Meta::U32Arr(vec![0]),
        ));
        model
    }

    /// `trained_context` reads the same `<arch>.context_length` `Config::n_ctx_train` does, with
    /// the same 8192 default when the file names none.
    #[test]
    fn trained_context_is_the_files_context_length() {
        let keys = |ctx: Option<u32>| {
            let mut k = vec![
                ("block_count", 1),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
            ];
            k.extend(ctx.map(|c| ("context_length", c)));
            k
        };
        for (name, ctx, want) in [("tc-named", Some(40960), 40960), ("tc-absent", None, 8192)] {
            let model = arch_fixture("llama", &keys(ctx));
            let tmp = TempGguf::write(name, &model);
            assert_eq!(trained_context(tmp.path()).unwrap(), want, "{name}");
            let cfg = config_from_fixture(name, &model).expect("fixture parses");
            assert_eq!(cfg.n_ctx_train, want, "{name}: Config agrees");
        }
    }

    #[test]
    fn model_dimensions_must_be_positive() {
        assert!(positive_model_dimension("test.head_count", 0).is_err());
        assert_eq!(positive_model_dimension("test.head_count", 1).unwrap(), 1);
    }

    #[test]
    fn gemma4_array_kv_heads_must_be_positive() {
        let tmp = TempGguf::write("gemma4-zero-kv-heads", &gemma4_zero_kv_heads_fixture());
        let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
        drop(tmp);

        let Err(err) = Config::from_gguf(&gguf) else {
            panic!("zero KV heads must fail");
        };
        assert_eq!(
            err.to_string(),
            "gemma4.attention.head_count_kv[0] must be positive"
        );
    }

    /// A deepseek2 GGUF that parses, with V2-Lite's real MLA geometry. `block_count` is 27 — the
    /// depth llama.cpp's heuristic reads as "lite" — while the fixture carries no
    /// `blk.0.attn_q.weight`, so `is_lite` must stay false.
    const DEEPSEEK2_BASE_KEYS: &[(&str, u32)] = &[
        ("attention.kv_lora_rank", 512),
        ("attention.key_length_mla", 192),
        ("attention.value_length_mla", 128),
        ("rope.dimension_count", 64),
        ("block_count", 27),
        ("embedding_length", 2048),
        ("attention.head_count", 16),
        ("feed_forward_length", 10944),
        ("expert_count", 64),
        ("expert_used_count", 6),
    ];

    fn deepseek2_keys_with(extra: &[(&str, u32)]) -> Vec<(&'static str, u32)> {
        let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
        for (key, value) in extra {
            match keys.iter_mut().find(|(k, _)| k == key) {
                Some(slot) => slot.1 = *value,
                None => panic!("{key} is not a base key; add it to DEEPSEEK2_BASE_KEYS"),
            }
        }
        keys
    }

    /// B40: the MLA head dims come from the reference's derivation — `key_length_mla` minus the
    /// rope width for the NOPE dim, `value_length_mla` verbatim for V.
    #[test]
    fn deepseek2_mla_head_dims_match_reference() {
        let cfg = config_from_fixture("ds2-mla-dims", &deepseek2_fixture(DEEPSEEK2_BASE_KEYS))
            .expect("base deepseek2 fixture must parse");
        assert_eq!(cfg.head_k_mla, 192 - 64, "qk_nope = key_length_mla - n_rot");
        assert_eq!(cfg.v_head_dim, 128, "v_head_dim = value_length_mla");
        assert!(!cfg.is_lite, "27 layers alone must not imply lite");
    }

    #[test]
    fn deepseek2_missing_key_length_mla_is_refused() {
        let keys: Vec<_> = DEEPSEEK2_BASE_KEYS
            .iter()
            .filter(|(k, _)| *k != "attention.key_length_mla")
            .copied()
            .collect();
        let Err(err) = config_from_fixture("ds2-no-klen", &deepseek2_fixture(&keys)) else {
            panic!("a deepseek2 GGUF without key_length_mla must fail");
        };
        assert_eq!(
            err.to_string(),
            "deepseek2.attention.key_length_mla missing: deepseek2 MLA head dims cannot be derived"
        );
    }

    #[test]
    fn deepseek2_missing_value_length_mla_is_refused() {
        let keys: Vec<_> = DEEPSEEK2_BASE_KEYS
            .iter()
            .filter(|(k, _)| *k != "attention.value_length_mla")
            .copied()
            .collect();
        let Err(err) = config_from_fixture("ds2-no-vlen", &deepseek2_fixture(&keys)) else {
            panic!("a deepseek2 GGUF without value_length_mla must fail");
        };
        assert_eq!(
            err.to_string(),
            "deepseek2.attention.value_length_mla missing: deepseek2 MLA head dims cannot be derived"
        );
    }

    /// Mirrors `GGML_ASSERT(n_embd_head_qk_nope >= 1)`: an all-rotary key width leaves no NOPE
    /// dim, which the old code clamped to 1 and ran anyway.
    #[test]
    fn deepseek2_zero_qk_nope_is_refused() {
        let keys = deepseek2_keys_with(&[("attention.key_length_mla", 64)]);
        let Err(err) = config_from_fixture("ds2-zero-nope", &deepseek2_fixture(&keys)) else {
            panic!("key_length_mla == rope.dimension_count must fail");
        };
        assert_eq!(
            err.to_string(),
            "deepseek2 MLA: attention.key_length_mla (64) must exceed rope.dimension_count (64)"
        );
    }

    #[test]
    fn deepseek2_zero_v_head_dim_is_refused() {
        let keys = deepseek2_keys_with(&[("attention.value_length_mla", 0)]);
        let Err(err) = config_from_fixture("ds2-zero-vhd", &deepseek2_fixture(&keys)) else {
            panic!("value_length_mla == 0 must fail");
        };
        assert_eq!(
            err.to_string(),
            "deepseek2 MLA: attention.value_length_mla must be positive"
        );
    }

    /// B44: gating 3 is softmax-over-selected-weights, which infr has no `MoeGating` for — it
    /// must refuse rather than quietly route as plain softmax. 0 (key absent) stays softmax.
    #[test]
    fn deepseek2_unsupported_expert_gating_func_is_refused() {
        let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
        keys.push(("expert_gating_func", 3));
        let Err(err) = config_from_fixture("ds2-gating3", &deepseek2_fixture(&keys)) else {
            panic!("expert_gating_func = 3 must fail");
        };
        assert_eq!(
            err.to_string(),
            "deepseek2.expert_gating_func = 3 is not supported"
        );

        let cfg = config_from_fixture("ds2-gating0", &deepseek2_fixture(DEEPSEEK2_BASE_KEYS))
            .expect("absent expert_gating_func must still parse");
        assert_eq!(
            cfg.moe.expect("deepseek2 fixture has experts").gating,
            infr_core::graph::MoeGating::Softmax,
        );
    }

    /// `deepseek2.cpp::load_arch_hparams` fills an absent `expert_gating_func` with SIGMOID for
    /// GLM 4.7 Lite's shape ([`GLM47_LITE_N_LAYER`] trunk layers and a [`GLM47_LITE_N_VOCAB`]
    /// vocabulary, its size taken from `{arch}.vocab_size` or else the token list), with softmax
    /// for every other shape; a key that is present is used as written.
    #[test]
    fn deepseek2_absent_gating_follows_the_reference_rule() {
        use infr_core::graph::MoeGating;
        // `vocab` holds `{arch}.vocab_size` (a `U32`) and/or the token list (a `StrArr`).
        let gating = |tag: &str, block_count: u32, vocab: &[Meta], func: Option<u32>| {
            let mut keys = deepseek2_keys_with(&[("block_count", block_count)]);
            if let Some(f) = func {
                keys.push(("expert_gating_func", f));
            }
            let mut model = deepseek2_fixture(&keys);
            for v in vocab {
                let key = match v {
                    Meta::U32(_) => "deepseek2.vocab_size",
                    _ => "tokenizer.ggml.tokens",
                };
                model.meta.push((key.into(), v.clone()));
            }
            config_from_fixture(tag, &model)
                .unwrap_or_else(|e| panic!("{tag}: {e:#}"))
                .moe
                .expect("deepseek2 fixture has experts")
                .gating
        };
        let tokens = |n: usize| Meta::StrArr((0..n).map(|i| format!("t{i}")).collect());
        let glm = [Meta::U32(154_880)];
        assert_eq!(gating("ds2-glm47", 47, &glm, None), MoeGating::Sigmoid);
        assert_eq!(gating("ds2-glm48", 48, &glm, None), MoeGating::Sigmoid);
        assert_eq!(
            gating("ds2-glm-tokens", 47, &[tokens(154_880)], None),
            MoeGating::Sigmoid
        );
        // `vocab_size` wins over the token list when both are there and disagree.
        assert_eq!(
            gating(
                "ds2-size-wins",
                47,
                &[Meta::U32(154_880), tokens(1000)],
                None
            ),
            MoeGating::Sigmoid
        );
        assert_eq!(
            gating(
                "ds2-size-wins-not",
                47,
                &[Meta::U32(1000), tokens(154_880)],
                None
            ),
            MoeGating::Softmax
        );
        // Any other shape, or no vocabulary size at all, stays softmax.
        assert_eq!(gating("ds2-46", 46, &glm, None), MoeGating::Softmax);
        assert_eq!(
            gating("ds2-vocab", 47, &[Meta::U32(154_881)], None),
            MoeGating::Softmax
        );
        assert_eq!(
            gating("ds2-tokens", 48, &[tokens(1000)], None),
            MoeGating::Softmax
        );
        assert_eq!(gating("ds2-novocab", 47, &[], None), MoeGating::Softmax);
        // The key wins when it is there.
        assert_eq!(
            gating("ds2-glm-key1", 47, &glm, Some(1)),
            MoeGating::Softmax
        );
        assert_eq!(gating("ds2-key2", 27, &[], Some(2)), MoeGating::Sigmoid);
    }

    /// An explicit `expert_gating_func = 0` names no gating function. `deepseek32.cpp` keeps it
    /// and llama.cpp's `build_moe_ffn` then aborts, so the file is refused at load. (`deepseek4`
    /// refuses every value but sqrt-softplus: `synthetic_deepseek4_requires_sqrt_softplus_gating`.)
    #[test]
    fn explicit_zero_gating_is_refused_where_the_reference_cannot_run_it() {
        let keys = deepseek2_keys_with(&[]);
        let mut ds32 = keys.clone();
        ds32.extend([
            ("expert_gating_func", 0),
            ("attention.q_lora_rank", 1536),
            ("attention.indexer.head_count", 64),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
        ]);
        let Err(err) = config_from_fixture("ds32-gating0", &arch_fixture("deepseek32", &ds32))
        else {
            panic!("deepseek32 with expert_gating_func = 0 must fail");
        };
        assert_eq!(
            err.to_string(),
            "deepseek32.expert_gating_func = 0 names no gating function (llama.cpp aborts on it)"
        );
    }

    /// The YaRN knobs: `rope.scaling.attn_factor` is read, while the ramp corners stay at
    /// llama.cpp's `llama_hparams` defaults even when the file declares others, because
    /// `deepseek2.cpp` and `deepseek32.cpp` never read `rope.scaling.yarn_beta_fast` / `_slow`.
    #[test]
    fn deepseek2_yarn_knobs_match_the_reference() {
        let cfg = config_from_fixture("ds2-yarn-default", &deepseek2_fixture(DEEPSEEK2_BASE_KEYS))
            .expect("base deepseek2 fixture must parse");
        assert_eq!(cfg.rope_attn_factor, 1.0);
        assert_eq!(cfg.rope_yarn_beta_fast, 32.0);
        assert_eq!(cfg.rope_yarn_beta_slow, 1.0);

        let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
        keys.push(("rope.scaling.yarn_beta_fast", 16));
        keys.push(("rope.scaling.yarn_beta_slow", 2));
        for arch in ["deepseek2", "deepseek32"] {
            let mut arch_keys = keys.clone();
            if arch == "deepseek32" {
                // deepseek32 requires the keys deepseek2 tolerates the absence of.
                arch_keys.extend([
                    ("expert_gating_func", 2),
                    ("attention.q_lora_rank", 1536),
                    ("attention.indexer.head_count", 64),
                    ("attention.indexer.key_length", 128),
                    ("attention.indexer.top_k", 2048),
                ]);
            }
            let cfg =
                config_from_fixture(&format!("{arch}-yarn-set"), &arch_fixture(arch, &arch_keys))
                    .unwrap_or_else(|e| panic!("{arch} fixture with YaRN betas must parse: {e:#}"));
            assert_eq!(cfg.rope_yarn_beta_fast, 32.0, "{arch}");
            assert_eq!(cfg.rope_yarn_beta_slow, 1.0, "{arch}");
        }

        // A non-unit `rope.scaling.attn_factor` scales the rotary halves of Q and K
        // (`deepseek2_mla_rope_magnitude_matches_the_reference`).
        keys.push(("rope.scaling.attn_factor", 3));
        let cfg = config_from_fixture("ds2-yarn-af3", &deepseek2_fixture(&keys))
            .expect("rope.scaling.attn_factor = 3 must parse");
        assert_eq!(cfg.rope_attn_factor, 3.0);
        assert_eq!(cfg.mla_rope_magnitude(), 3.0);
    }

    /// ggml's rope multiplies MLA's `q_pe`/`k_pe` by llama.cpp's `attn_factor_org`, which reaches
    /// only the rotary half of the score; the runner applies it (`Config::mla_rope_magnitude`).
    /// Every DeepSeek conversion writes `yarn_log_multiplier` with YaRN, which makes it exactly 1
    /// on the `deepseek2` string; YaRN WITHOUT the multiplier leaves `1 + 0.1·ln(factor)`.
    #[test]
    fn deepseek2_mla_rope_magnitude_matches_the_reference() {
        let yarn = |tag: &str, log_mul: Option<f32>| {
            let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
            keys.push(("rope.scaling.factor", 40));
            keys.push(("rope.scaling.original_context_length", 4096));
            let mut m = deepseek2_fixture(&keys);
            m.meta.push((
                "deepseek2.rope.scaling.type".into(),
                Meta::Str("yarn".into()),
            ));
            if let Some(v) = log_mul {
                m.meta.push((
                    "deepseek2.rope.scaling.yarn_log_multiplier".into(),
                    Meta::F32(v),
                ));
            }
            config_from_fixture(tag, &m)
        };
        // V2-Lite's own metadata (`0.1 * mscale_all_dim`, mscale_all_dim 0.707).
        let cfg = yarn("ds2-yarn-v2lite", Some(0.0707)).expect("V2-Lite's YaRN must parse");
        assert!(cfg.rope_scaling_yarn && cfg.rope_yarn_log_mul != 0.0);
        assert_eq!(cfg.mla_rope_magnitude(), 1.0);
        let cfg = yarn("ds2-yarn-nolm", None).expect("YaRN without yarn_log_multiplier must parse");
        assert_eq!(
            cfg.mla_rope_magnitude(),
            1.0 + 0.1 * infr_core::math::ln(40.0)
        );

        // The runner applies `m²`: a finite magnitude whose square overflows f32 is refused.
        let mut m = deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
        m.meta
            .push(("deepseek2.rope.scaling.attn_factor".into(), Meta::F32(1e20)));
        let Err(err) = config_from_fixture("ds2-af-square-overflows", &m) else {
            panic!("rope.scaling.attn_factor = 1e20 must fail: its square is not finite");
        };
        assert!(
            err.to_string()
                .starts_with("deepseek2 MLA rope: ggml_rope_ext would scale the rotary halves"),
            "{err}"
        );

        assert_eq!(mla_rope_mscale(false, true, 40.0, 0.707, 1.0), 1.0);
        assert_eq!(
            mla_rope_mscale(false, true, 1.0, 0.0, 1.0),
            1.0,
            "no stretch, no magnitude"
        );
        assert_eq!(mla_rope_mscale(false, false, 40.0, 0.0, 2.0), 2.0);
    }

    /// `llama-context.cpp`'s YaRN attention factor is keyed on the arch string: its
    /// `mscale = mscale_all_dims` special case is `LLM_ARCH_DEEPSEEK2`'s alone, so a `deepseek32`
    /// file with a multiplier other than 1 keeps the ratio `get_mscale(f, 1) / get_mscale(f, m)`,
    /// in the rope magnitude and in the score scale both. The expected values are that formula in
    /// f64; V3.2's own multiplier (1) and the no-stretch case agree with `deepseek2` exactly.
    #[test]
    fn yarn_mscale_ratio_follows_the_reference_arch_rule() {
        let get_mscale = |f: f64, m: f64| {
            if f <= 1.0 {
                1.0
            } else {
                0.1 * m * f.ln() + 1.0
            }
        };
        let want = get_mscale(40.0, 1.0) / get_mscale(40.0, 0.707);
        let got = yarn_mscale_ratio(true, 40.0, 0.707);
        assert!(
            ((f64::from(got) - want) / want).abs() < 1e-6,
            "deepseek32 at 0.707: {got} against {want}"
        );
        assert!(want > 1.08, "the ratio must be one a test can see: {want}");
        assert_eq!(
            mla_rope_mscale(true, true, 40.0, 0.707, 2.0),
            got * 2.0,
            "the magnitude is the ratio times rope.scaling.attn_factor"
        );

        assert_eq!(yarn_mscale_ratio(false, 40.0, 0.707), 1.0, "deepseek2");
        for deepseek32 in [false, true] {
            assert_eq!(yarn_mscale_ratio(deepseek32, 40.0, 1.0), 1.0, "V3.2's 1");
            assert_eq!(yarn_mscale_ratio(deepseek32, 1.0, 0.707), 1.0, "no stretch");
        }
    }

    /// deepseek2's `attention.temperature_scale` (Mistral-Large-3) scales Q from
    /// `attention.temperature_length` on, which the runner applies, so the context is not capped.
    /// A zero scale is the reference's "off", and a scale with no length is refused by name
    /// (llama.cpp asserts it).
    #[test]
    fn deepseek2_attention_temperature_is_read() {
        let with = |extra: &[(&'static str, u32)]| {
            let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
            keys.extend_from_slice(extra);
            keys
        };
        let off = |cfg: &Config| {
            assert_eq!(cfg.faithful_ctx_limit(), None);
            assert_eq!((cfg.attn_temp_scale, cfg.attn_temp_floor_scale), (0.0, 0));
        };
        let cfg = config_from_fixture("ds2-temp-none", &deepseek2_fixture(&with(&[])))
            .expect("base deepseek2 fixture must parse");
        off(&cfg);

        let cfg = config_from_fixture(
            "ds2-temp-off",
            &deepseek2_fixture(&with(&[("attention.temperature_scale", 0)])),
        )
        .expect("a zero temperature scale must parse");
        off(&cfg);

        let len = 4096;
        let cfg = config_from_fixture(
            "ds2-temp-on",
            &deepseek2_fixture(&with(&[
                ("attention.temperature_scale", 3),
                ("attention.temperature_length", len),
            ])),
        )
        .expect("a temperature with its length must parse");
        assert_eq!(cfg.faithful_ctx_limit(), None, "the temperature is applied");
        assert_eq!((cfg.attn_temp_scale, cfg.attn_temp_floor_scale), (3.0, len));

        let Err(err) = config_from_fixture(
            "ds2-temp-nolen",
            &deepseek2_fixture(&with(&[("attention.temperature_scale", 1)])),
        ) else {
            panic!("a temperature scale without its length must fail");
        };
        assert_eq!(
            err.to_string(),
            "deepseek2.attention.temperature_scale = 1 needs a positive \
             deepseek2.attention.temperature_length (the position the attention temperature \
             starts from); the file has none"
        );
    }

    /// llama4 shares DeepSeek's reading of `expert_weights_scale`: an explicit 0 is unscaled.
    #[test]
    fn llama4_zero_expert_weights_scale_is_unscaled() {
        let keys = |scale: u32| {
            [
                ("block_count", 1),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
                ("expert_count", 4),
                ("expert_used_count", 1),
                ("expert_weights_scale", scale),
            ]
        };
        let scale = |name: &str, s: u32| {
            config_from_fixture(name, &arch_fixture("llama4", &keys(s)))
                .expect("llama4 fixture must parse")
                .moe
                .expect("llama4 fixture has experts")
                .scale
        };
        assert_eq!(scale("l4-scale-zero", 0), 1.0);
        assert_eq!(scale("l4-scale-two", 2), 2.0);
    }

    /// llama4's chunked attention and NoPE temperature are unimplemented, so its faithful context
    /// stops one position short of where the temperature first leaves 1; an explicit
    /// `sliding_window = 0` (the reference's all-rope branch, which has neither) and every other
    /// arch have no cap. `n_ctx_train` stays the file's `context_length` throughout — sessions
    /// apply the cap (`llama4_session_ctx_resolves_to_the_cap`).
    #[test]
    fn llama4_context_stops_before_the_attention_chunk() {
        let keys = |sliding: Option<u32>| {
            let mut k = vec![
                ("block_count", 1),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
                ("expert_count", 4),
                ("expert_used_count", 1),
                ("context_length", 10_485_760),
            ];
            k.extend(sliding.map(|w| ("attention.sliding_window", w)));
            k
        };
        // The temperature `log(floor((p + 1) / chunk) + 1) * 0.1 + 1` (llama-graph.cpp's
        // `llm_graph_input_attn_temp`) at the last position the capped context reaches, and at
        // the next one.
        let temp = |p: usize| ((((p + 1) / LLAMA4_ATTN_CHUNK) as f64 + 1.0).ln() * 0.1) + 1.0;
        let cfg = config_from_fixture("l4-ctx", &arch_fixture("llama4", &keys(None)))
            .expect("llama4 fixture must parse");
        let limit = cfg.faithful_ctx_limit().expect("chunked llama4 is capped");
        assert_eq!(cfg.n_ctx_train, 10_485_760);
        assert_eq!(
            temp(limit - 1),
            1.0,
            "the last position kept must be untouched"
        );
        assert!(
            temp(limit) > 1.0,
            "the first position cut must be one that differs"
        );

        let cfg = config_from_fixture("l4-ctx-8192", &arch_fixture("llama4", &keys(Some(8192))))
            .expect("llama4 fixture must parse");
        assert_eq!(
            cfg.faithful_ctx_limit(),
            Some(limit),
            "a non-zero window is the chunked branch too"
        );

        let cfg = config_from_fixture("l4-ctx-norope", &arch_fixture("llama4", &keys(Some(0))))
            .expect("llama4 fixture must parse");
        assert_eq!(cfg.faithful_ctx_limit(), None);
        assert_eq!(cfg.n_ctx_train, 10_485_760);

        let cfg = config_from_fixture("llama-ctx", &arch_fixture("llama", &keys(None)[..4]))
            .expect("llama fixture must parse");
        assert_eq!(cfg.faithful_ctx_limit(), None);
    }

    /// smollm3 takes its NoPE step from the arch (the reference hardcodes it; the file carries no
    /// key), so layers 3, 7, … skip rope; that is ALL it takes from llama4's iRoPE — no context
    /// cap, no L2-norm, no MoE interleave. The llama arch it otherwise matches ropes every layer.
    #[test]
    fn smollm3_skips_rope_on_every_fourth_layer() {
        let keys = [
            ("block_count", 8),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
        ];
        let cfg = config_from_fixture("smollm3-nope", &arch_fixture("smollm3", &keys))
            .expect("smollm3 fixture must parse");
        assert_eq!(cfg.no_rope_step, SMOLLM3_NO_ROPE_STEP);
        let nope: Vec<usize> = (0..cfg.n_layer).filter(|&l| cfg.is_nope_layer(l)).collect();
        assert_eq!(nope, [3, 7]);
        assert!(!cfg.llama4 && !cfg.kq_l2norm && !cfg.qk_norm);
        assert_eq!(cfg.moe_interleave_step, 0);
        assert_eq!(cfg.faithful_ctx_limit(), None);

        let cfg = config_from_fixture("smollm3-llama", &arch_fixture("llama", &keys))
            .expect("llama fixture must parse");
        assert_eq!(cfg.no_rope_step, 0);
        assert!((0..cfg.n_layer).all(|l| !cfg.is_nope_layer(l)));
    }

    /// The `ernie4_5-moe` keys of a six-layer fixture: two leading dense layers and an interleave
    /// step of 2, so the reference's rule (`il >= lead && (il + 1) % step == 0`) makes layers 3
    /// and 5 MoE, where the dense lead alone would give 2–5 and the step alone 1, 3, 5.
    const ERNIE_MOE_KEYS: &[(&str, u32)] = &[
        ("block_count", 6),
        ("embedding_length", 8),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("feed_forward_length", 16),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 8),
        ("expert_shared_feed_forward_length", 8),
        ("leading_dense_block_count", 2),
        ("interleave_moe_layer_step", 2),
    ];
    const ERNIE_MOE_LAYERS: [usize; 2] = [3, 5];

    /// The tensor names an `ernie4_5-moe` file with `ERNIE_MOE_KEYS` carries when `moe_layers` are
    /// its MoE layers: attention and norms everywhere, the dense trio elsewhere, and the router,
    /// expert banks and shared expert on the MoE layers. Listed here rather than derived from the
    /// code under test, so the fixture says what the file looks like independently of it.
    fn ernie_moe_tensor_names(moe_layers: &[usize]) -> Vec<String> {
        let mut names = vec!["output_norm.weight".to_string()];
        for l in 0..6 {
            let mut layer = vec![
                "attn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_norm.weight",
            ];
            if moe_layers.contains(&l) {
                layer.extend([
                    "ffn_gate_inp.weight",
                    "ffn_gate_exps.weight",
                    "ffn_up_exps.weight",
                    "ffn_down_exps.weight",
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ]);
            } else {
                layer.extend(["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]);
            }
            names.extend(layer.into_iter().map(|n| format!("blk.{l}.{n}")));
        }
        names
    }

    /// An `ernie4_5-moe` fixture with `keys` and exactly the tensors `names` (plus the dummy
    /// embedding every fixture carries). Shapes are placeholders: the parse reads names only.
    fn ernie_moe_fixture(keys: &[(&str, u32)], names: &[String]) -> SyntheticModel {
        let mut m = arch_fixture("ernie4_5-moe", keys);
        m.tensors.extend(
            names
                .iter()
                .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
        );
        m
    }

    /// ernie4_5-moe's layer kinds need BOTH of the reference's conditions, and its router is the
    /// softmax / renormalized / unscaled one with an optional bias and an ungated shared expert.
    #[test]
    fn ernie4_5_moe_layer_kind_needs_lead_and_step() {
        let names = ernie_moe_tensor_names(&ERNIE_MOE_LAYERS);
        let cfg = config_from_fixture("ernie-moe", &ernie_moe_fixture(ERNIE_MOE_KEYS, &names))
            .expect("ernie4_5-moe fixture must parse");
        let moe: Vec<usize> = (0..cfg.n_layer).filter(|&l| cfg.is_moe_layer(l)).collect();
        assert_eq!(moe, ERNIE_MOE_LAYERS);
        let mc = cfg.moe.expect("ernie4_5-moe is MoE");
        assert_eq!(mc.gating, infr_core::graph::MoeGating::Softmax);
        assert!(mc.norm_w && !mc.weight_before);
        assert_eq!((mc.scale, mc.n_ff_exp), (1.0, 8));
        assert_eq!((mc.n_expert_groups, mc.n_expert_groups_used), (0, 0));
        assert_eq!((cfg.shexp_ff, cfg.shexp_gated), (8, false));
        assert!(cfg.optional_router_bias);
        assert!(!cfg.deepseek && !cfg.deepseek2 && !cfg.llama4 && !cfg.qk_norm);
        assert!(!cfg.permute_qk_neox && !cfg.qkv_bias);
    }

    /// Every tensor the layout needs is required and anything else is refused, each by name; the
    /// router bias is optional per MoE layer and refused on a dense one.
    #[test]
    fn ernie4_5_moe_tensors_are_checked_by_name() {
        let names = ernie_moe_tensor_names(&ERNIE_MOE_LAYERS);
        let parse = |tag: &str, names: &[String]| {
            config_from_fixture(tag, &ernie_moe_fixture(ERNIE_MOE_KEYS, names))
        };
        let refused = |tag: &str, names: &[String]| match parse(tag, names) {
            Ok(_) => panic!("{tag}: must be refused"),
            Err(e) => e.to_string(),
        };

        let mut with_bias = names.clone();
        with_bias.push("blk.3.exp_probs_b.bias".into());
        parse("ernie-moe-bias", &with_bias).expect("a router bias on a MoE layer is optional");

        let missing: Vec<String> = names
            .iter()
            .filter(|n| *n != "blk.5.ffn_up_shexp.weight")
            .cloned()
            .collect();
        let err = refused("ernie-moe-missing", &missing);
        assert_eq!(err, "ernie4_5-moe: blk.5.ffn_up_shexp.weight is missing");

        for extra in [
            "blk.2.exp_probs_b.bias",          // a bias on a dense layer
            "blk.1.ffn_gate_inp.weight",       // a router on the step but inside the dense lead
            "blk.4.ffn_gate_inp.weight",       // a router past the dense lead but off the step
            "blk.3.ffn_gate_inp_shexp.weight", // a shared-expert gate this arch never reads
        ] {
            let mut more = names.clone();
            more.push(extra.into());
            let err = refused(&format!("ernie-moe-extra-{extra}"), &more);
            assert!(
                err.starts_with(&format!("ernie4_5-moe: {extra} is not a tensor")),
                "{err}"
            );
        }
    }

    /// The reference requires `interleave_moe_layer_step` (and asserts it positive) and sizes
    /// every layer's experts from the first `expert_feed_forward_length` entry, so infr takes a
    /// scalar or a uniform array and refuses the rest.
    #[test]
    fn ernie4_5_moe_refuses_what_the_reference_cannot_load() {
        let names = ernie_moe_tensor_names(&ERNIE_MOE_LAYERS);
        let keys_without = |drop: &str| -> Vec<(&str, u32)> {
            ERNIE_MOE_KEYS
                .iter()
                .copied()
                .filter(|(k, _)| *k != drop)
                .collect()
        };
        let parse = |tag: &str, m: &SyntheticModel| config_from_fixture(tag, m);

        let m = ernie_moe_fixture(&keys_without("interleave_moe_layer_step"), &names);
        let err = parse("ernie-moe-nostep", &m).expect_err("the step is required");
        assert_eq!(
            err.to_string(),
            "ernie4_5-moe.interleave_moe_layer_step missing"
        );

        let mut zero = keys_without("interleave_moe_layer_step");
        zero.push(("interleave_moe_layer_step", 0));
        let err = parse("ernie-moe-step0", &ernie_moe_fixture(&zero, &names))
            .expect_err("a zero step is refused");
        assert!(err.to_string().ends_with("must be positive"), "{err}");

        let with_widths = |widths: Vec<u32>| {
            let mut m = ernie_moe_fixture(&keys_without("expert_feed_forward_length"), &names);
            m.meta.push((
                "ernie4_5-moe.expert_feed_forward_length".into(),
                Meta::U32Arr(widths),
            ));
            m
        };
        let cfg = parse("ernie-moe-ffarr", &with_widths(vec![8; 6]))
            .expect("a uniform per-layer width parses");
        assert_eq!(cfg.moe.map(|m| m.n_ff_exp), Some(8));
        let err = parse(
            "ernie-moe-ffarr-mixed",
            &with_widths(vec![8, 8, 8, 8, 8, 16]),
        )
        .expect_err("differing per-layer widths are refused");
        assert!(
            err.to_string()
                .starts_with("ernie4_5-moe.expert_feed_forward_length = [8, 8, 8, 8, 8, 16]"),
            "{err}"
        );
    }

    /// `llama-model.cpp` reads `feed_forward_length` with `get_key_or_arr(.., n_layer_all)`, which
    /// throws on an array of any other length than `block_count`, longer or shorter.
    #[test]
    fn a_per_layer_feed_forward_array_must_have_block_count_entries() {
        let parse = |tag: &str, widths: Vec<u32>| {
            let mut m = arch_fixture(
                "llama",
                &[
                    ("block_count", 2),
                    ("embedding_length", 8),
                    ("attention.head_count", 2),
                ],
            );
            m.meta
                .push(("llama.feed_forward_length".into(), Meta::U32Arr(widths)));
            config_from_fixture(tag, &m)
        };
        let cfg = parse("ff-arr-exact", vec![16, 24]).expect("one width per layer parses");
        assert_eq!(cfg.n_ff_layers, vec![16, 24]);
        for (tag, widths) in [
            ("ff-arr-long", vec![16, 24, 32]),
            ("ff-arr-short", vec![16]),
        ] {
            let err = parse(tag, widths.clone()).expect_err("a wrong-length array is refused");
            assert_eq!(
                err.to_string(),
                format!(
                    "llama.feed_forward_length has {} entries; block_count is 2",
                    widths.len()
                )
            );
        }
    }

    /// ernie4_5 is the llama block parsed as written: the head width comes from
    /// `attention.key_length` (wider than `n_embd / n_head` in the 0.3B file), Q/K stay in the
    /// file's row order (its converter does not permute them and the reference ropes them NORM),
    /// and none of the attention extras another arch hangs on this path is switched on.
    #[test]
    fn ernie4_5_parses_as_the_llama_block() {
        let keys = [
            ("block_count", 2),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", 8),
            ("attention.value_length", 8),
            ("feed_forward_length", 16),
        ];
        let cfg = config_from_fixture("ernie4_5", &arch_fixture("ernie4_5", &keys))
            .expect("ernie4_5 fixture must parse");
        assert_eq!(cfg.n_embd / cfg.n_head, 4);
        assert_eq!((cfg.head_dim, cfg.rope_dim), (8, 8));
        assert!(!cfg.permute_qk_neox && !cfg.qkv_bias && !cfg.qk_norm);
        assert!(!cfg.sub_norm && !cfg.llama4 && !cfg.kq_l2norm && !cfg.rope_freq_factors);
        assert!((0..cfg.n_layer).all(|l| !cfg.is_nope_layer(l)));
    }

    /// q/k/v projection biases follow the tensors on every arch whose reference builds through
    /// `build_qkv` (`qkv_projection_biases`): all three on every layer turn the path on, a partial
    /// set is refused naming the missing tensor, qwen35's attention refuses them, and an arch whose
    /// reference never loads them (bitnet) leaves them unread.
    #[test]
    fn qkv_biases_follow_the_tensors() {
        const KEYS: &[(&str, u32)] = &[
            ("block_count", 2),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
        ];
        let bias = |name: String| TensorSpec::new(name, vec![8], Fill::Exact(vec![0.0; 8]));
        let with = |arch: &str, keys: &[(&str, u32)], names: &[String]| {
            let mut m = arch_fixture(arch, keys);
            m.tensors.extend(names.iter().cloned().map(bias));
            m
        };
        let all: Vec<String> = (0..2)
            .flat_map(|l| ["q", "k", "v"].map(|p| format!("blk.{l}.attn_{p}.bias")))
            .collect();

        for arch in ["ernie4_5", "llama", "qwen2"] {
            let cfg = config_from_fixture(&format!("qkvb-{arch}"), &with(arch, KEYS, &all))
                .expect("a full set of biases must parse");
            assert!(cfg.qkv_bias, "{arch}: biases present but not applied");
            let cfg = config_from_fixture(&format!("qkvb-none-{arch}"), &arch_fixture(arch, KEYS))
                .expect("no biases must parse");
            assert!(!cfg.qkv_bias, "{arch}: no biases but the path is on");
        }

        // Layer 1 lacks its v bias.
        let Err(err) = config_from_fixture("qkvb-partial", &with("ernie4_5", KEYS, &all[..5]))
        else {
            panic!("a partial set of biases must be refused");
        };
        assert!(
            err.to_string().starts_with("blk.1.attn_v.bias is missing"),
            "{err}"
        );

        let mut qwen35_keys = QWEN35_BASE_KEYS.to_vec();
        qwen35_keys.push(("ssm.conv_kernel", 4));
        let q_bias = ["blk.0.attn_q.bias".to_string()];
        let Err(err) = config_from_fixture("qkvb-qwen35", &with("qwen35", &qwen35_keys, &q_bias))
        else {
            panic!("qwen35 must refuse an attention bias");
        };
        assert!(err.to_string().starts_with(&q_bias[0]), "{err}");

        let cfg = config_from_fixture("qkvb-bitnet", &with("bitnet", KEYS, &all))
            .expect("bitnet's reference never loads these biases");
        assert!(!cfg.qkv_bias);
    }

    /// A `.scale` weight scale is refused only where the arch's llama.cpp builder APPLIES it and
    /// infr does not. One the builder ignores (passes NULL for) loads as before — one accepted
    /// case per arch family below, each a scale the converter really writes for NVFP4 files —
    /// as do `.input_scale` (never read) and the two scales the dual-FFN gemma4 block applies.
    #[test]
    fn unapplied_weight_scales_are_refused() {
        let scalar = |name: &str| TensorSpec::new(name, vec![1], Fill::Exact(vec![0.5]));
        let model = |arch: &str, keys: &[(&str, u32)], extra: &[&str]| {
            let mut m = arch_fixture(arch, keys);
            m.tensors.extend(extra.iter().map(|n| scalar(n)));
            m
        };
        const DENSE: &[(&str, u32)] = &[
            ("block_count", 1),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
        ];
        let mut llama4_keys = DENSE.to_vec();
        llama4_keys.extend([("expert_count", 4), ("expert_used_count", 1)]);
        let mut qwen35_keys = QWEN35_BASE_KEYS.to_vec();
        qwen35_keys.push(("ssm.conv_kernel", 4));
        let deepseek2_keys = DEEPSEEK2_BASE_KEYS.to_vec();
        let parses = |tag: &str, arch: &str, keys: &[(&str, u32)], extra: &[&str]| {
            config_from_fixture(tag, &model(arch, keys, extra)).map(|_| ())
        };

        parses("scale-none", "llama", DENSE, &[]).expect("no scales must parse");
        parses("scale-input", "llama", DENSE, &["blk.0.attn_q.input_scale"])
            .expect("an unread input_scale must parse");

        // Ignored by the reference, so accepted: (arch, keys, scale, the builder that drops it).
        for (arch, keys, name) in [
            // `llama_model_llama4::graph`: every FFN scale NULL.
            ("llama4", &llama4_keys[..], "blk.0.ffn_up_exps.scale"),
            // `llama_model_qwen2::graph`: build_ffn's scales NULL.
            ("qwen2", DENSE, "blk.0.ffn_down.scale"),
            // `llama_model_smollm3::graph`: build_ffn's scales NULL.
            ("smollm3", DENSE, "blk.0.ffn_down.scale"),
            // `llama_model_ernie4_5::graph`: build_ffn's scales NULL.
            ("ernie4_5", DENSE, "blk.0.ffn_up.scale"),
            // `llama_model_gemma3::graph`: build_ffn's scales NULL.
            ("gemma3", DENSE, "blk.0.ffn_gate.scale"),
            // `llama_model_deepseek2::graph`: build_moe_ffn without the `*_exps_s` arguments —
            // the NVFP4 DeepSeek-V3 case.
            (
                "deepseek2",
                &deepseek2_keys[..],
                "blk.0.ffn_down_exps.scale",
            ),
            // `llama_model_bitnet::graph`: its LM head takes no scale.
            ("bitnet", DENSE, "output.scale"),
            // `llama_model_qwen35::graph`: no `ssm_in` projection reads a scale.
            ("qwen35", &qwen35_keys[..], "blk.0.ssm_in.scale"),
        ] {
            parses(&format!("scale-ignored-{arch}"), arch, keys, &[name])
                .unwrap_or_else(|e| panic!("{arch}: {name} is ignored by the reference: {e}"));
        }

        // Applied by the reference and not by infr, so refused by name.
        for (arch, keys, name) in [
            ("llama", DENSE, "blk.0.attn_q.scale"),
            ("llama", DENSE, "blk.0.ffn_down.scale"),
            ("llama", DENSE, "output.scale"),
            ("llama4", &llama4_keys[..], "blk.0.attn_output.scale"),
            ("smollm3", DENSE, "blk.0.attn_q.scale"),
            ("ernie4_5", DENSE, "blk.0.attn_output.scale"),
            ("deepseek2", &deepseek2_keys[..], "blk.0.attn_output.scale"),
            ("qwen35", &qwen35_keys[..], "blk.0.ssm_out.scale"),
        ] {
            let Err(err) = parses(&format!("scale-refused-{arch}"), arch, keys, &[name]) else {
                panic!("{arch}: {name} must be refused");
            };
            assert!(
                err.to_string()
                    .starts_with(&format!("{name}: this {arch} model")),
                "{arch} {name}: {err}"
            );
        }

        let gemma4_moe: &[(&str, u32)] = &[
            ("block_count", 1),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("feed_forward_length", 16),
            ("attention.sliding_window", 4),
            ("expert_count", 4),
            ("expert_used_count", 1),
        ];
        let cfg = config_from_fixture(
            "scale-dual",
            &model(
                "gemma4",
                gemma4_moe,
                &["blk.0.ffn_gate_inp.scale", "blk.0.ffn_down_exps.scale"],
            ),
        )
        .expect("the dual-FFN block's own scales must parse");
        assert!(cfg.dual_moe());
        assert!(
            parses(
                "scale-dual-up",
                "gemma4",
                gemma4_moe,
                &["blk.0.ffn_up.scale"]
            )
            .is_err(),
            "gemma4's dense build_ffn applies ffn_up.scale"
        );
    }

    /// B133: llama.cpp defaults `expert_weights_scale` to 0 and skips the multiply for 0, so an
    /// absent or zero key routes UNSCALED. Taking the raw 0 zeroed every routed expert.
    #[test]
    fn deepseek_absent_or_zero_expert_weights_scale_is_unscaled() {
        let scale = |name: &str, keys: &[(&str, u32)]| {
            config_from_fixture(name, &deepseek2_fixture(keys))
                .expect("deepseek2 fixture must parse")
                .moe
                .expect("deepseek2 fixture has experts")
                .scale
        };
        assert_eq!(scale("ds2-scale-absent", DEEPSEEK2_BASE_KEYS), 1.0);
        let mut keys = DEEPSEEK2_BASE_KEYS.to_vec();
        keys.push(("expert_weights_scale", 0));
        assert_eq!(scale("ds2-scale-zero", &keys), 1.0);
        keys.last_mut().unwrap().1 = 2;
        assert_eq!(scale("ds2-scale-two", &keys), 2.0);
    }

    /// The smallest dense qwen35 geometry `Config::from_gguf` accepts, minus `ssm.conv_kernel`.
    const QWEN35_BASE_KEYS: &[(&str, u32)] = &[
        ("block_count", 1),
        ("embedding_length", 8),
        ("attention.head_count", 2),
        ("feed_forward_length", 16),
        ("ssm.state_size", 4),
        ("ssm.inner_size", 8),
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 2),
    ];

    /// B133: the conv state keeps `ssm_d_conv - 1` past steps, so a zero kernel underflowed in
    /// the seam instead of failing here.
    #[test]
    fn qwen35_zero_conv_kernel_is_refused() {
        let mut keys = QWEN35_BASE_KEYS.to_vec();
        keys.push(("ssm.conv_kernel", 4));
        let cfg = config_from_fixture("q35-conv4", &arch_fixture("qwen35", &keys))
            .expect("qwen35 fixture must parse");
        assert_eq!(cfg.ssm_d_conv, 4);

        keys.last_mut().unwrap().1 = 0;
        let Err(err) = config_from_fixture("q35-conv0", &arch_fixture("qwen35", &keys)) else {
            panic!("ssm.conv_kernel = 0 must fail");
        };
        assert_eq!(err.to_string(), "qwen35.ssm.conv_kernel must be positive");
    }

    /// qwen35's reference reads `attention.recurrent_layers` before `full_attention_interval`;
    /// infr places layers by the interval alone, so the key is accepted only when it says the
    /// same thing, and a different layout (or a wrong-length array) is refused by name.
    #[test]
    fn qwen35_recurrent_layers_must_match_the_interval() {
        let with = |tag: &str, layers: Meta| {
            let mut keys = QWEN35_BASE_KEYS.to_vec();
            keys.retain(|(k, _)| *k != "block_count");
            keys.push(("block_count", 4));
            keys.push(("ssm.conv_kernel", 4));
            keys.push(("full_attention_interval", 2));
            let mut m = arch_fixture("qwen35", &keys);
            m.meta
                .push(("qwen35.attention.recurrent_layers".into(), layers));
            config_from_fixture(tag, &m)
        };
        let cfg = with(
            "q35-recr-periodic",
            Meta::BoolArr(vec![true, false, true, false]),
        )
        .expect("the interval's own layout must parse");
        assert!(cfg.is_qwen35_attn_layer(1) && !cfg.is_qwen35_attn_layer(0));

        let Err(err) = with(
            "q35-recr-other",
            Meta::BoolArr(vec![true, true, false, false]),
        ) else {
            panic!("a non-periodic layout must be refused");
        };
        assert!(
            err.to_string().starts_with(
                "qwen35.attention.recurrent_layers marks block 1 recurrent but infr places"
            ),
            "{err}"
        );
        let Err(err) = with("q35-recr-short", Meta::BoolArr(vec![true, false])) else {
            panic!("a wrong-length array must be refused");
        };
        assert_eq!(
            err.to_string(),
            "qwen35.attention.recurrent_layers has 2 entries; block_count is 4"
        );
        // One scalar for every block: all-recurrent is not the interval's layout.
        assert!(with("q35-recr-scalar", Meta::Bool(true)).is_err());
    }

    /// A four-block qwen35 fixture with `full_attention_interval = 2` (blocks 1 and 3 attend, 0
    /// and 2 are recurrent) and `head_count_kv` set to `kv`.
    fn qwen35_kv_fixture(kv: Meta) -> SyntheticModel {
        let mut keys = QWEN35_BASE_KEYS.to_vec();
        keys.retain(|(k, _)| !matches!(*k, "block_count" | "attention.head_count"));
        keys.extend([
            ("block_count", 4),
            ("attention.head_count", 4),
            ("full_attention_interval", 2),
            ("ssm.conv_kernel", 4),
        ]);
        let mut model = arch_fixture("qwen35", &keys);
        model
            .meta
            .push(("qwen35.attention.head_count_kv".into(), kv));
        model
    }

    /// Some Qwen3.5 files write `head_count_kv` per block, 0 on the recurrent ones; the scalar
    /// form stays accepted. A recurrent block's entry is never read, whatever it holds. That
    /// array is something only infr accepts: the reference shapes every attention layer's K and V
    /// by block 0's entry (`llm_graph_context`'s `n_head_kv`, read at layer 0), which is a
    /// recurrent block's 0 in such a file.
    #[test]
    fn qwen35_kv_heads_read_the_attention_blocks() {
        let n_kv = |tag: &str, kv: Meta| {
            let cfg = config_from_fixture(tag, &qwen35_kv_fixture(kv)).unwrap();
            assert_eq!(cfg.n_head, 4);
            cfg.n_kv
        };
        assert_eq!(n_kv("q35-kv-arr", Meta::U32Arr(vec![0, 2, 0, 2])), 2);
        assert_eq!(n_kv("q35-kv-scalar", Meta::U32(2)), 2);
        assert_eq!(
            n_kv("q35-kv-recr", Meta::U32Arr(vec![7, 2, 4, 2])),
            2,
            "recurrent blocks' entries are not read"
        );
    }

    /// Every way a per-block `head_count_kv` can fail to give the one count infr builds every
    /// attention layer with, refused by name.
    #[test]
    fn qwen35_kv_heads_refusals() {
        let err = |tag: &str, kv: Meta| {
            let Err(err) = config_from_fixture(tag, &qwen35_kv_fixture(kv)) else {
                panic!("{tag} must be refused");
            };
            err.to_string()
        };
        assert_eq!(
            err("q35-kv-short", Meta::U32Arr(vec![0, 2, 0])),
            "qwen35.attention.head_count_kv has 3 entries; block_count is 4"
        );
        assert_eq!(
            err("q35-kv-disagree", Meta::U32Arr(vec![0, 2, 0, 4])),
            "qwen35.attention.head_count_kv: attention layers with 2 and 4 KV heads are not \
             supported"
        );
        assert_eq!(
            err("q35-kv-zero", Meta::U32Arr(vec![0, 0, 0, 2])),
            "qwen35.attention.head_count_kv[1] must be positive"
        );
        assert_eq!(
            err("q35-kv-float", Meta::F32Arr(vec![0.0, 2.0, 0.0, 2.0])),
            "qwen35.attention.head_count_kv[1] must be an integer"
        );
        assert_eq!(
            err("q35-kv-str", Meta::Str("2".into())),
            "qwen35.attention.head_count_kv must be an integer or per-layer array"
        );

        // One block and the default interval of 4: no block runs attention.
        let mut keys = QWEN35_BASE_KEYS.to_vec();
        keys.push(("ssm.conv_kernel", 4));
        let mut model = arch_fixture("qwen35", &keys);
        model.meta.push((
            "qwen35.attention.head_count_kv".into(),
            Meta::U32Arr(vec![0]),
        ));
        let Err(e) = config_from_fixture("q35-kv-noattn", &model) else {
            panic!("an array with no attention block must be refused");
        };
        assert_eq!(
            e.to_string(),
            "qwen35.attention.head_count_kv: no attention layer"
        );
    }

    /// A `recurrent_layers` layout infr cannot place is the error a file gets, not the
    /// `head_count_kv` zero that layout implies on a block the periodic rule calls attention.
    #[test]
    fn qwen35_recurrent_layout_is_refused_before_kv_heads() {
        let mut model = qwen35_kv_fixture(Meta::U32Arr(vec![2, 0, 2, 0]));
        model.meta.push((
            "qwen35.attention.recurrent_layers".into(),
            Meta::BoolArr(vec![false, true, false, true]),
        ));
        let Err(err) = config_from_fixture("q35-kv-layout", &model) else {
            panic!("a non-periodic layout must be refused");
        };
        assert!(
            err.to_string()
                .starts_with("qwen35.attention.recurrent_layers marks block 0 full attention"),
            "{err}"
        );
    }

    /// `qwen35.cpp` places layers by `(i + 1) % full_attention_interval`, so a zero interval
    /// places nothing.
    #[test]
    fn qwen35_zero_full_attention_interval_is_refused() {
        let mut keys = QWEN35_BASE_KEYS.to_vec();
        keys.extend([("ssm.conv_kernel", 4), ("full_attention_interval", 0)]);
        let Err(err) = config_from_fixture("q35-interval0", &arch_fixture("qwen35", &keys)) else {
            panic!("full_attention_interval = 0 must be refused");
        };
        assert_eq!(
            err.to_string(),
            "qwen35.full_attention_interval must be positive"
        );
    }

    /// Every other arch reads `head_count_kv` as the reference's generic loader does: a scalar,
    /// or one entry per block. A uniform array is that one count; a mixed one is refused, since
    /// infr builds every layer with one count, where it used to fall back to the query head count.
    #[test]
    fn generic_kv_heads_accept_a_uniform_array_only() {
        let keys = [
            ("block_count", 2),
            ("embedding_length", 8),
            ("attention.head_count", 4),
            ("feed_forward_length", 16),
        ];
        let with = |tag: &str, kv: Meta| {
            let mut model = arch_fixture("llama", &keys);
            model
                .meta
                .push(("llama.attention.head_count_kv".into(), kv));
            config_from_fixture(tag, &model)
        };
        let cfg = with("llama-kv-uniform", Meta::U32Arr(vec![2, 2])).expect("uniform array");
        assert_eq!((cfg.n_head, cfg.n_kv), (4, 2));
        let cfg = with("llama-kv-scalar", Meta::U32(2)).expect("scalar");
        assert_eq!(cfg.n_kv, 2);
        let Err(err) = with("llama-kv-mixed", Meta::U32Arr(vec![2, 1])) else {
            panic!("a mixed array must be refused");
        };
        assert_eq!(
            err.to_string(),
            "llama.attention.head_count_kv: attention layers with 2 and 1 KV heads are not \
             supported"
        );
        let Err(err) = with("llama-kv-recr", Meta::U32Arr(vec![2, 0])) else {
            panic!("a zero on a layer that runs attention must be refused");
        };
        assert_eq!(
            err.to_string(),
            "llama.attention.head_count_kv[1] must be positive"
        );
    }

    /// The attention maps query head `h` to KV head `h / (n_head / n_kv)`, so a KV head count
    /// above the query head count divides by zero and one that does not divide it reads K and V
    /// heads past the cache. The generic reader refuses both by name, as a scalar and per block.
    #[test]
    fn generic_kv_heads_must_divide_the_head_count() {
        let keys = [
            ("block_count", 2),
            ("embedding_length", 32),
            ("attention.head_count", 4),
            ("feed_forward_length", 16),
        ];
        let with = |tag: &str, kv: Meta| {
            let mut model = arch_fixture("llama", &keys);
            model
                .meta
                .push(("llama.attention.head_count_kv".into(), kv));
            config_from_fixture(tag, &model)
        };
        for kv in [1, 2, 4] {
            let cfg = with("llama-kv-divides", Meta::U32(kv)).expect("a divisor");
            assert_eq!(cfg.n_kv, kv as usize);
        }
        let err = |tag: &str, kv: Meta| {
            let Err(err) = with(tag, kv) else {
                panic!("{tag} must be refused");
            };
            err.to_string()
        };
        assert_eq!(
            err("llama-kv-3", Meta::U32(3)),
            "llama.attention.head_count_kv = 3 does not divide llama.attention.head_count = 4"
        );
        assert_eq!(
            err("llama-kv-8", Meta::U32(8)),
            "llama.attention.head_count_kv = 8 does not divide llama.attention.head_count = 4"
        );
        assert_eq!(
            err("llama-kv-0", Meta::U32(0)),
            "llama.attention.head_count_kv must be positive"
        );
        assert_eq!(
            err("llama-kv-arr-3", Meta::U32Arr(vec![3, 3])),
            "llama.attention.head_count_kv[0] = 3 does not divide llama.attention.head_count = 4"
        );
        assert_eq!(
            err("llama-kv-arr-8", Meta::U32Arr(vec![8, 8])),
            "llama.attention.head_count_kv[0] = 8 does not divide llama.attention.head_count = 4"
        );
    }

    /// qwen35's per-block array goes through the generic reader with its own block filter: an
    /// attention block's entry is held to the query head count too.
    #[test]
    fn qwen35_kv_heads_must_divide_the_head_count() {
        let Err(err) = config_from_fixture(
            "q35-kv-3",
            &qwen35_kv_fixture(Meta::U32Arr(vec![0, 3, 0, 3])),
        ) else {
            panic!("3 KV heads over 4 query heads must be refused");
        };
        assert_eq!(
            err.to_string(),
            "qwen35.attention.head_count_kv[1] = 3 does not divide qwen35.attention.head_count = 4"
        );
        let Err(err) = config_from_fixture("q35-kv-scalar-8", &qwen35_kv_fixture(Meta::U32(8)))
        else {
            panic!("8 KV heads over 4 query heads must be refused");
        };
        assert_eq!(
            err.to_string(),
            "qwen35.attention.head_count_kv = 8 does not divide qwen35.attention.head_count = 4"
        );
    }

    /// A qwen35 file's trailing NextN block is never read for the trunk's KV head count: its
    /// entry may hold anything, while a trunk attention block's entry is still checked.
    #[test]
    fn qwen35_nextn_kv_entries_are_not_read() {
        let with = |tag: &str, kv: Vec<u32>| {
            let mut model = qwen35_kv_fixture(Meta::U32Arr(kv));
            for (key, value) in &mut model.meta {
                if key == "qwen35.block_count" {
                    *value = Meta::U32(5);
                }
            }
            model
                .meta
                .push(("qwen35.nextn_predict_layers".into(), Meta::U32(1)));
            config_from_fixture(tag, &model)
        };
        for nextn in [0, 2, 3, 8] {
            let cfg = with("q35-nextn-kv", vec![0, 2, 0, 2, nextn])
                .unwrap_or_else(|e| panic!("NextN entry {nextn}: {e}"));
            assert_eq!((cfg.n_layer, cfg.n_layer_nextn, cfg.n_kv), (4, 1, 2));
        }
        let Err(err) = with("q35-nextn-trunk", vec![0, 2, 0, 3, 2]) else {
            panic!("a trunk attention block's entry is still read");
        };
        assert_eq!(
            err.to_string(),
            "qwen35.attention.head_count_kv[3] = 3 does not divide qwen35.attention.head_count = 4"
        );
        let Err(err) = with("q35-nextn-short", vec![0, 2, 0, 2]) else {
            panic!("the array still has one entry per block, NextN included");
        };
        assert_eq!(
            err.to_string(),
            "qwen35.attention.head_count_kv has 4 entries; block_count is 5"
        );
    }

    /// The `feed_forward_length` array is sized by `block_count` (`n_layer_all`), NextN block
    /// included, not by the trunk's `n_layer`: five entries load for four trunk layers and one
    /// NextN block, four and six are refused.
    #[test]
    fn a_feed_forward_array_counts_the_nextn_block() {
        let with = |tag: &str, len: usize| {
            let mut model = qwen35_kv_fixture(Meta::U32Arr(vec![0, 2, 0, 2, 0]));
            for (key, value) in &mut model.meta {
                if key == "qwen35.block_count" {
                    *value = Meta::U32(5);
                }
            }
            model
                .meta
                .retain(|(k, _)| k != "qwen35.feed_forward_length");
            model.meta.push((
                "qwen35.feed_forward_length".into(),
                Meta::U32Arr(vec![16; len]),
            ));
            model
                .meta
                .push(("qwen35.nextn_predict_layers".into(), Meta::U32(1)));
            config_from_fixture(tag, &model)
        };
        let cfg = with("q35-nextn-ff-5", 5).expect("one width per block loads");
        assert_eq!((cfg.n_layer, cfg.n_layer_nextn), (4, 1));
        for len in [4, 6] {
            let Err(err) = with("q35-nextn-ff-bad", len) else {
                panic!("{len} entries for block_count 5 must be refused");
            };
            assert_eq!(
                err.to_string(),
                format!("qwen35.feed_forward_length has {len} entries; block_count is 5")
            );
        }
    }

    /// LFM3's per-layer array: a zero is a short-convolution layer, and every other entry must
    /// divide the query head count.
    #[test]
    fn lfm3_kv_heads_must_divide_the_head_count() {
        let with = |tag: &str, kv: Vec<u32>| {
            let mut model = arch_fixture(
                "lfm3",
                &[
                    ("block_count", 4),
                    ("embedding_length", 32),
                    ("attention.head_count", 4),
                    ("feed_forward_length", 16),
                    ("attention.sliding_window", 4),
                    ("shortconv.l_cache", 4),
                ],
            );
            model.meta.extend([
                ("lfm3.attention.head_count_kv".into(), Meta::U32Arr(kv)),
                (
                    "lfm3.attention.layer_norm_rms_epsilon".into(),
                    Meta::F32(1e-5),
                ),
                ("lfm3.rope.freq_base_swa".into(), Meta::F32(1e4)),
                (
                    "lfm3.attention.sliding_window_pattern".into(),
                    Meta::BoolArr(vec![false, true, false, true]),
                ),
            ]);
            config_from_fixture(tag, &model)
        };
        let cfg = with("lfm3-kv-2", vec![0, 2, 0, 2]).expect("2 divides 4");
        assert_eq!(cfg.n_kv, 2);
        for (kv, want) in [
            (
                vec![0, 3, 0, 3],
                "lfm3.attention.head_count_kv[1] = 3 does not divide lfm3.attention.head_count = 4",
            ),
            (
                vec![0, 8, 0, 8],
                "lfm3.attention.head_count_kv[1] = 8 does not divide lfm3.attention.head_count = 4",
            ),
        ] {
            let Err(err) = with("lfm3-kv-bad", kv) else {
                panic!("{want}");
            };
            assert_eq!(err.to_string(), want);
        }
    }

    /// A four-layer gemma4 fixture at a window period of 2 (layers 0 and 2 sliding-window, 1 and
    /// 3 full attention) with 4 query heads and `head_count_kv` set to `kv`.
    fn gemma4_kv_fixture(arch: &str, kv: Meta) -> SyntheticModel {
        let mut keys = vec![
            ("block_count", 4),
            ("embedding_length", 32),
            ("attention.head_count", 4),
            ("feed_forward_length", 16),
            ("attention.sliding_window", 4),
            ("attention.sliding_window_pattern", 2),
        ];
        if arch == "diffusion-gemma" {
            keys.extend([("expert_count", 4), ("expert_used_count", 1)]);
        }
        let mut model = arch_fixture(arch, &keys);
        model
            .meta
            .push((format!("{arch}.attention.head_count_kv"), kv));
        if arch == "diffusion-gemma" {
            model
                .meta
                .push(("diffusion.canvas_length".into(), Meta::U32(8)));
        }
        model
    }

    /// gemma4 and diffusion-gemma read the whole per-layer array: one count for the
    /// sliding-window layers and one for the full-attention layers, every entry held to its
    /// layer's kind and to the query head count, and the array to one entry per layer.
    #[test]
    fn gemma4_kv_heads_read_every_layer() {
        for arch in ["gemma4", "diffusion-gemma"] {
            let parse =
                |kv: Meta| config_from_fixture(&format!("{arch}-kv"), &gemma4_kv_fixture(arch, kv));
            let cfg = parse(Meta::U32Arr(vec![2, 1, 2, 1])).expect("two counts, one per kind");
            assert!(cfg.is_swa_layer(0) && !cfg.is_swa_layer(1));
            assert_eq!((cfg.n_kv_swa, cfg.n_kv), (2, 1));
            assert_eq!(
                (0..4).map(|il| cfg.layer_n_kv(il)).collect::<Vec<_>>(),
                [2, 1, 2, 1]
            );
            let cfg = parse(Meta::U32(2)).expect("a scalar");
            assert_eq!((cfg.n_kv_swa, cfg.n_kv), (2, 2));
            let cfg = config_from_fixture(&format!("{arch}-kv-absent"), &{
                let mut m = gemma4_kv_fixture(arch, Meta::U32(1));
                m.meta.retain(|(k, _)| !k.ends_with("head_count_kv"));
                m
            })
            .expect("absent");
            assert_eq!(
                (cfg.n_kv_swa, cfg.n_kv),
                (4, 4),
                "absent is the query head count"
            );

            let err = |kv: Meta| {
                let Err(err) = parse(kv) else {
                    panic!("{arch}: must be refused");
                };
                err.to_string()
            };
            let key = format!("{arch}.attention.head_count_kv");
            assert_eq!(
                err(Meta::U32Arr(vec![2, 1, 2])),
                format!("{key} has 3 entries; block_count is 4")
            );
            assert_eq!(
                err(Meta::U32Arr(vec![2, 1, 2, 1, 1])),
                format!("{key} has 5 entries; block_count is 4")
            );
            assert_eq!(
                err(Meta::U32Arr(vec![2, 1, 1, 1])),
                format!(
                    "{key}[2] = 1: sliding-window layers with 2 and 1 KV heads are not supported"
                )
            );
            assert_eq!(
                err(Meta::U32Arr(vec![2, 1, 2, 2])),
                format!(
                    "{key}[3] = 2: full-attention layers with 1 and 2 KV heads are not supported"
                )
            );
            assert_eq!(
                err(Meta::U32Arr(vec![2, 1, 2, 3])),
                format!("{key}[3] = 3 does not divide {arch}.attention.head_count = 4")
            );
            assert_eq!(
                err(Meta::U32Arr(vec![8, 1, 8, 1])),
                format!("{key}[0] = 8 does not divide {arch}.attention.head_count = 4")
            );
            assert_eq!(
                err(Meta::U32(3)),
                format!("{key} = 3 does not divide {arch}.attention.head_count = 4")
            );
            assert_eq!(
                err(Meta::U32Arr(vec![2, 0, 2, 1])),
                format!("{key}[1] must be positive")
            );
            assert_eq!(
                err(Meta::F32(2.0)),
                format!("{key} must be an integer or per-layer array")
            );
            assert_eq!(
                err(Meta::F32Arr(vec![2.0, 1.0, 2.0, 1.0])),
                format!("{key}[0] must be an integer")
            );
        }
    }

    /// The head dimension the attention runs at is never zero: an explicit `key_length` (and
    /// gemma4's `key_length_swa`) of 0 is refused, and so is the derived `n_embd / n_head` of a
    /// file with fewer embedding columns than heads.
    #[test]
    fn head_dimension_must_be_positive() {
        let with = |tag: &str, embd: u32, extra: &[(&str, u32)]| {
            let mut keys = vec![
                ("block_count", 1),
                ("embedding_length", embd),
                ("attention.head_count", 4),
                ("feed_forward_length", 16),
            ];
            keys.extend_from_slice(extra);
            config_from_fixture(tag, &arch_fixture("llama", &keys))
        };
        assert_eq!(with("hd-derived", 32, &[]).expect("derived").head_dim, 8);
        let Err(err) = with("hd-derived-0", 2, &[]) else {
            panic!("2 columns over 4 heads must be refused");
        };
        assert_eq!(
            err.to_string(),
            "llama.embedding_length = 2 gives llama.attention.head_count = 4 heads no head \
             dimension (and llama.attention.key_length is absent)"
        );
        let Err(err) = with("hd-key-0", 32, &[("attention.key_length", 0)]) else {
            panic!("key_length 0 must be refused");
        };
        assert_eq!(
            err.to_string(),
            "llama.attention.key_length must be positive"
        );

        let mut model = gemma4_kv_fixture("gemma4", Meta::U32(2));
        model
            .meta
            .push(("gemma4.attention.key_length_swa".into(), Meta::U32(0)));
        let Err(err) = config_from_fixture("hd-swa-0", &model) else {
            panic!("key_length_swa 0 must be refused");
        };
        assert_eq!(
            err.to_string(),
            "gemma4.attention.key_length_swa must be positive"
        );
    }

    /// The graph's ops carry head counts and head dimensions as `u32`, so a wider value is
    /// refused rather than truncated: a head count of 2^33 over a KV head count of 2^32 divides,
    /// yet both truncate to 0. The test kit writes no 64-bit integer key, so these call the
    /// helpers with the values a GGUF `UINT64` key parses to.
    #[test]
    fn head_counts_and_dimensions_must_fit_32_bits() {
        assert_eq!(
            positive_model_dimension("k", u64::from(u32::MAX)).unwrap(),
            u32::MAX as usize
        );
        assert_eq!(
            positive_model_dimension("k", 1 << 33)
                .unwrap_err()
                .to_string(),
            "k = 8589934592 does not fit 32 bits"
        );
        assert_eq!(
            kv_heads_dimension("kv", &MetaValue::U64(1 << 32), "an integer", "h", 1 << 33)
                .unwrap_err()
                .to_string(),
            "kv = 4294967296 does not fit 32 bits"
        );
        assert_eq!(
            kv_heads_dimension("kv", &MetaValue::U64(2), "an integer", "h", 4).unwrap(),
            2
        );
    }

    /// A query row is `head_count x head dimension` wide and carried as `u32`, so a product past
    /// 32 bits is refused even when each factor fits.
    #[test]
    fn head_rows_must_fit_32_bits() {
        let with = |tag: &str, key_length: u32| {
            let keys = [
                ("block_count", 1),
                ("embedding_length", 32),
                ("attention.head_count", 65536),
                ("attention.key_length", key_length),
                ("rope.dimension_count", 64),
                ("feed_forward_length", 16),
            ];
            config_from_fixture(tag, &arch_fixture("llama", &keys))
        };
        let cfg = with("row-fits", 65535).expect("65536 x 65535 fits 32 bits");
        assert_eq!((cfg.n_head, cfg.head_dim), (65536, 65535));
        let Err(err) = with("row-wide", 65536) else {
            panic!("65536 x 65536 is 2^32");
        };
        assert_eq!(
            err.to_string(),
            "llama.attention.head_count = 65536 heads of head dimension 65536 \
             (llama.attention.key_length) make a row that does not fit 32 bits"
        );
    }

    /// A negative KV head count is refused as not positive, not as a wrong type.
    #[test]
    fn negative_kv_heads_are_not_positive() {
        let keys = [
            ("block_count", 2),
            ("embedding_length", 32),
            ("attention.head_count", 4),
            ("feed_forward_length", 16),
        ];
        let err = |tag: &str, arch: &str, kv: Meta| {
            let mut model = if arch == "llama" {
                arch_fixture("llama", &keys)
            } else {
                gemma4_kv_fixture(arch, Meta::U32(1))
            };
            model.meta.retain(|(k, _)| !k.ends_with("head_count_kv"));
            model
                .meta
                .push((format!("{arch}.attention.head_count_kv"), kv));
            let Err(err) = config_from_fixture(tag, &model) else {
                panic!("{tag} must be refused");
            };
            err.to_string()
        };
        assert_eq!(
            err("neg-llama", "llama", Meta::I32(-2)),
            "llama.attention.head_count_kv must be positive"
        );
        assert_eq!(
            err("neg-llama-arr", "llama", Meta::I32Arr(vec![2, -2])),
            "llama.attention.head_count_kv[1] must be positive"
        );
        assert_eq!(
            err("neg-gemma4", "gemma4", Meta::I32(-1)),
            "gemma4.attention.head_count_kv must be positive"
        );
        assert_eq!(
            err("neg-gemma4-arr", "gemma4", Meta::I32Arr(vec![2, 1, -2, 1])),
            "gemma4.attention.head_count_kv[2] must be positive"
        );
    }

    /// infr reads a gemma `sliding_window_pattern` array as a period (one past its first
    /// `false`), so an array that is not periodic is refused by that key, at the first entry that
    /// breaks the period, before the KV head counts are classified by it.
    #[test]
    fn gemma4_sliding_window_pattern_must_be_periodic() {
        let with = |tag: &str, pattern: Meta, kv: Meta| {
            let mut model = gemma4_kv_fixture("gemma4", kv);
            model
                .meta
                .retain(|(k, _)| k != "gemma4.attention.sliding_window_pattern");
            model
                .meta
                .push(("gemma4.attention.sliding_window_pattern".into(), pattern));
            config_from_fixture(tag, &model)
        };
        let key = "gemma4.attention.sliding_window_pattern";
        let cfg = with(
            "swa-periodic",
            Meta::BoolArr(vec![true, false, true, false]),
            Meta::U32Arr(vec![2, 1, 2, 1]),
        )
        .expect("a periodic pattern");
        assert_eq!(cfg.swa_pattern, 2);
        // Layer 3 is declared sliding-window; the KV counts agree with that declaration, so the
        // only thing wrong is that infr would build layer 3 as full attention.
        let Err(err) = with(
            "swa-aperiodic",
            Meta::BoolArr(vec![true, false, true, true]),
            Meta::U32Arr(vec![2, 1, 2, 2]),
        ) else {
            panic!("a pattern that is not periodic must be refused");
        };
        assert_eq!(
            err.to_string(),
            format!(
                "{key}[3] = true breaks the period of 2 layers infr reads from the array (its \
                 first `false` entry); infr places sliding-window layers by that period only"
            )
        );
        let Err(err) = with("swa-short", Meta::BoolArr(vec![true, false]), Meta::U32(1)) else {
            panic!("a short pattern must be refused");
        };
        assert_eq!(
            err.to_string(),
            format!("{key} has 2 entries; block_count is 4")
        );
    }

    /// B133: a shared gemma4 layer reads its K/V from an earlier own-KV layer
    /// (`kv_src_layer`), so `shared_kv_layers` must leave enough own-KV layers to point at.
    #[test]
    fn gemma4_shared_kv_layers_must_leave_own_kv_layers() {
        let keys = |shared: u32| {
            [
                ("block_count", 4),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("attention.head_count_kv", 1),
                ("feed_forward_length", 16),
                ("attention.sliding_window", 4),
                ("attention.shared_kv_layers", shared),
            ]
        };
        let cfg = config_from_fixture("g4-shared2", &arch_fixture("gemma4", &keys(2)))
            .expect("two own-KV layers must parse");
        assert_eq!(cfg.n_layer_kv_from_start, 2);
        for il in 0..cfg.n_layer {
            assert!(cfg.kv_src_layer(il) < cfg.n_layer_kv_from_start);
        }

        for shared in [3, 4, 5] {
            let name = format!("g4-shared{shared}");
            let Err(err) = config_from_fixture(&name, &arch_fixture("gemma4", &keys(shared)))
            else {
                panic!("shared_kv_layers = {shared} of 4 must fail");
            };
            assert!(
                err.to_string().starts_with(&format!(
                    "gemma4.attention.shared_kv_layers = {shared} leaves"
                )),
                "{err}"
            );
        }
    }

    /// The compressed-tier rope divisors of a V4-Flash-shaped config (compress base 160000,
    /// `n_rot` 64, YaRN factor 16 over an original context of 65536), against ggml's formulas
    /// written out here in f64 rather than through `yarn_freq_divisors`:
    ///
    /// - `ggml_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta, base)
    ///   = n_dims · ln(n_ctx_orig / (2π·beta)) / (2·ln base)`, truncated to
    ///   `[floor(corr(beta_fast = 32)), ceil(corr(beta_slow = 1))]` = `[15, 25]`
    ///   (15.45… and 24.70… before truncation).
    /// - `rope_yarn_ramp(15, 25, 2p) = 1 − clamp((p − 15) / 10, 0, 1)`, and with `ext_factor = 1`
    ///   the angle is `θe·(fs·(1 − ramp) + ramp)` with `fs = 1/16`, so the divisor is
    ///   `1 / (fs + (1 − fs)·ramp)`.
    ///
    /// Pair 0 and the start corner (pair 15) are unscaled (1), the end corner (pair 25) and the
    /// last pair are fully interpolated (16), and the ramp's interior is checked at three pairs.
    #[test]
    fn dsv4_compressed_rope_divisors_match_ggml_yarn_closed_form() {
        let cfg = Config {
            deepseek4: true,
            rope_dim: 64,
            compress_rope_theta: 160000.0,
            rope_theta: 10000.0,
            rope_scaling_yarn: true,
            rope_scaling_factor: 16.0,
            rope_scaling_orig_ctx: 65536,
            rope_yarn_beta_fast: 32.0,
            rope_yarn_beta_slow: 1.0,
            ..Default::default()
        };
        let corr = |beta: f64| {
            64.0 * (65536.0 / (2.0 * std::f64::consts::PI * beta)).ln() / (2.0 * 160000f64.ln())
        };
        assert_eq!((corr(32.0).floor(), corr(1.0).ceil()), (15.0, 25.0));

        let ff = cfg.dsv4_compressed_rope_divisors().expect("deepseek4");
        assert_eq!(ff.len(), 32);
        let fs = 1.0 / 16.0;
        let closed = |p: f64| {
            let ramp = 1.0 - ((p - 15.0) / 10.0).clamp(0.0, 1.0);
            1.0 / (fs + (1.0 - fs) * ramp)
        };
        for (p, want) in [
            (0, 1.0),
            (15, 1.0),
            (16, 1.0 / 0.90625),
            (20, 1.0 / 0.53125),
            (24, 6.4),
            (25, 16.0),
            (31, 16.0),
        ] {
            assert!(
                (closed(p as f64) - want).abs() < 1e-12,
                "closed form at pair {p}"
            );
            let got = ff[p] as f64;
            assert!(
                (got - want).abs() <= 1e-6 * want,
                "pair {p}: got {got}, want {want}"
            );
        }

        // Without YaRN the same config has no ramp: a factor of 1 leaves every pair unscaled, and a
        // "linear" factor divides every pair alike. Neither arch nor base matters to that.
        let plain = Config {
            rope_scaling_yarn: false,
            rope_scaling_factor: 1.0,
            ..cfg.clone()
        };
        assert_eq!(plain.dsv4_compressed_rope_divisors(), Some(vec![1.0; 32]));
        let linear = Config {
            rope_scaling_yarn: false,
            ..cfg.clone()
        };
        assert_eq!(linear.dsv4_compressed_rope_divisors(), Some(vec![16.0; 32]));
        let not_v4 = Config {
            deepseek4: false,
            ..cfg
        };
        assert_eq!(not_v4.dsv4_compressed_rope_divisors(), None);
    }

    /// The run-time YaRN request the tests below make: factor 4 and, when given, an original
    /// context.
    fn run_time_yarn(orig_ctx: Option<usize>) -> RopeCfg {
        RopeCfg {
            scaling: infr_core::config::RopeScaling::Yarn,
            scale: Some(4.0),
            yarn_orig_ctx: orig_ctx,
        }
    }

    /// [`rope_fixture`] with `rope`'s run-time scaling applied.
    fn rope_fixture_with(
        tag: &str,
        arch: &str,
        meta: Vec<(String, Meta)>,
        rope: &RopeCfg,
    ) -> Result<Config> {
        let mut keys = vec![
            ("block_count", 8),
            ("embedding_length", 8),
            ("attention.head_count", 2),
            ("feed_forward_length", 16),
        ];
        if arch == crate::arch::QWEN3_MOE {
            keys.extend([("expert_count", 4), ("expert_used_count", 1)]);
        }
        let mut model = arch_fixture(arch, &keys);
        model.meta.extend(meta);
        let tmp = TempGguf::write(tag, &model);
        let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
        Config::from_gguf_with_rope(&gguf, rope)
    }

    /// The YaRN a file declares for `arch`: factor 4, a trained context of 40960.
    fn declared_yarn(arch: &str) -> Vec<(String, Meta)> {
        vec![
            (
                format!("{arch}.rope.scaling.type"),
                Meta::Str("yarn".into()),
            ),
            (format!("{arch}.rope.scaling.factor"), Meta::F32(4.0)),
            (format!("{arch}.context_length"), Meta::U32(40960)),
        ]
    }

    /// Run-time YaRN resolves as llama.cpp resolves a user-set one, on every arch that takes it
    /// through the generic path: the factor is the request's, the original context is the
    /// request's else the file's `original_context_length` else the trained context, and the
    /// extrapolation mix and ramp corners come from the file's keys (llama.cpp's defaults when
    /// absent). `rope.scaling.attn_factor` cannot reach it: a file that sets it without declaring
    /// YaRN is refused when it loads. The result is the `Yarn` a file declaring the same factor
    /// gets.
    #[test]
    fn run_time_yarn_resolves_as_llama_cpp_resolves_a_user_set_one() {
        for arch in ["qwen2", "qwen3", "qwen3moe"] {
            let key = |k: &str| format!("{arch}.{k}");
            let trained = vec![(key("context_length"), Meta::U32(40960))];
            let tag = |s: &str| format!("rt-{arch}-{s}");
            let cfg =
                rope_fixture_with(&tag("default"), arch, trained.clone(), &run_time_yarn(None))
                    .unwrap_or_else(|e| panic!("{arch}: {e}"));
            let want = Yarn {
                factor: 4.0,
                orig_ctx: 40960,
                attn_factor: 1.0,
                ext_factor: 1.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
            };
            assert!(cfg.rope_scaling_yarn, "{arch}");
            assert_eq!(
                cfg.generic_yarn(),
                Some(want),
                "{arch}: the trained context"
            );
            let declared = rope_fixture_with(
                &tag("declared"),
                arch,
                declared_yarn(arch),
                &RopeCfg::default(),
            )
            .expect("loads");
            assert_eq!(
                cfg.generic_yarn(),
                declared.generic_yarn(),
                "{arch}: as a file's"
            );
            assert_eq!(
                (cfg.yarn_rope_divisors(), cfg.yarn_score_gain()),
                (declared.yarn_rope_divisors(), declared.yarn_score_gain()),
                "{arch}"
            );

            let cfg = rope_fixture_with(
                &tag("orig"),
                arch,
                trained.clone(),
                &run_time_yarn(Some(8192)),
            )
            .expect("loads");
            assert_eq!(cfg.rope_scaling_orig_ctx, 8192, "{arch}: the request's");

            // llama.cpp's `n_ctx_orig_yarn` falls to the file's own key before the trained
            // context.
            let mut filed = trained;
            filed.push((
                key("rope.scaling.original_context_length"),
                Meta::U32(16384),
            ));
            let cfg =
                rope_fixture_with(&tag("file-orig"), arch, filed.clone(), &run_time_yarn(None))
                    .expect("loads");
            assert_eq!(cfg.rope_scaling_orig_ctx, 16384, "{arch}: the file's");
            let cfg = rope_fixture_with(&tag("both"), arch, filed, &run_time_yarn(Some(4096)))
                .expect("loads");
            assert_eq!(cfg.rope_scaling_orig_ctx, 4096, "{arch}: the request wins");
        }
    }

    /// The file's `yarn_ext_factor` and ramp corners reach a run-time YaRN as llama.cpp reads
    /// them whether or not the file declares YaRN, and an `yarn_ext_factor` of 0 (llama.cpp then
    /// runs plain `linear` scaling) is refused naming that key.
    #[test]
    fn run_time_yarn_reads_the_files_ramp_knobs_and_refuses_a_zero_ext_factor() {
        let knob = |k: &str, v: f32| (format!("qwen3.rope.scaling.{k}"), Meta::F32(v));
        let cfg = rope_fixture_with(
            "rt-knobs",
            "qwen3",
            vec![
                knob("yarn_ext_factor", 0.5),
                knob("yarn_beta_fast", 16.0),
                knob("yarn_beta_slow", 2.0),
            ],
            &run_time_yarn(Some(8192)),
        )
        .expect("loads");
        assert_eq!(
            (
                cfg.rope_yarn_ext_factor,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow
            ),
            (0.5, 16.0, 2.0)
        );
        let why = refusal(rope_fixture_with(
            "rt-ext0",
            "qwen3",
            vec![knob("yarn_ext_factor", 0.0)],
            &run_time_yarn(Some(8192)),
        ));
        assert!(
            why.contains("qwen3.rope.scaling.yarn_ext_factor"),
            "{why:?}"
        );
    }

    /// With `rope.scaling = file` the YaRN fields are the file's own, read independently of the
    /// opt-in: no YaRN, no gain on any layer and no divisors for a plain file, and exactly what
    /// `Yarn::declared` reads for a file declaring it.
    #[test]
    fn the_default_rope_scaling_leaves_every_config_as_the_file_declares_it() {
        let file = |tag: &str, meta: Vec<(String, Meta)>| {
            let mut model = arch_fixture(
                "qwen3",
                &[
                    ("block_count", 2),
                    ("embedding_length", 8),
                    ("attention.head_count", 2),
                    ("feed_forward_length", 16),
                ],
            );
            model.meta.extend(meta);
            let tmp = TempGguf::write(tag, &model);
            let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
            let declared = Yarn::declared(&gguf, "qwen3", 40960).expect("declared yarn");
            (
                Config::from_gguf_with_rope(&gguf, &RopeCfg::default()).expect("loads"),
                declared,
            )
        };
        let (plain, declared) = file("rt-file-plain", vec![]);
        assert_eq!(declared, None);
        assert!(!plain.rope_scaling_yarn);
        assert!(plain.yarn_rope_divisors().is_none());
        assert!((0..plain.n_layer).all(|l| plain.yarn_score_gain_for(l) == 1.0));

        // A file with the ramp keys but no YaRN type: the shared knob reader must not leak them
        // into a default load, which keeps the non-YaRN values `from_gguf_file` gives every file.
        let knob = |k: &str, v: f32| (format!("qwen3.rope.scaling.{k}"), Meta::F32(v));
        let (cfg, declared) = file(
            "rt-file-knobs-only",
            vec![
                knob("yarn_ext_factor", 0.5),
                knob("yarn_beta_fast", 16.0),
                knob("yarn_beta_slow", 2.0),
            ],
        );
        assert_eq!(declared, None);
        assert!(!cfg.rope_scaling_yarn);
        assert!(cfg.yarn_rope_divisors().is_none());
        assert!((0..cfg.n_layer).all(|l| cfg.yarn_score_gain_for(l) == 1.0));
        assert_eq!(
            (
                cfg.rope_yarn_ext_factor,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow
            ),
            (0.0, YARN_BETA_FAST, YARN_BETA_SLOW)
        );

        let (cfg, declared) = file("rt-file-yarn", declared_yarn("qwen3"));
        let declared = declared.expect("the file declares YaRN");
        assert!(cfg.rope_scaling_yarn);
        assert_eq!(cfg.generic_yarn(), Some(declared));
        assert_eq!(cfg.rope_scaling_orig_ctx, declared.orig_ctx);
    }

    /// Every way a run-time YaRN request is refused, each error naming what is wrong.
    #[test]
    fn run_time_yarn_is_refused_where_it_cannot_be_applied_exactly() {
        let load = |tag: &str, arch: &str, meta: Vec<(String, Meta)>, rope: &RopeCfg| {
            refusal(rope_fixture_with(tag, arch, meta, rope))
        };
        let yarn = |scale: Option<f32>| RopeCfg {
            scale,
            ..run_time_yarn(None)
        };
        // An invalid request.
        for (scale, key) in [(None, "rope.scale"), (Some(1.0), "rope.scale")] {
            let why = load("rt-bad", "qwen3", vec![], &yarn(scale));
            assert!(why.contains(key), "{why:?}");
        }
        let why = load(
            "rt-orig-only",
            "qwen3",
            vec![],
            &RopeCfg {
                yarn_orig_ctx: Some(8192),
                ..RopeCfg::default()
            },
        );
        assert!(why.contains("rope.yarn_orig_ctx"), "{why:?}");
        // An arch that does not take it names the arch and the key.
        for arch in ["llama", "gemma3"] {
            let why = load("rt-arch", arch, vec![], &run_time_yarn(None));
            assert!(
                why.contains(arch) && why.contains("rope.scaling"),
                "{arch}: {why:?}"
            );
        }
        let tmp = TempGguf::write("rt-ds2", &deepseek2_fixture(DEEPSEEK2_BASE_KEYS));
        let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
        let why = refusal(Config::from_gguf_with_rope(&gguf, &run_time_yarn(None)));
        assert!(
            why.contains("deepseek2") && why.contains("rope.scaling"),
            "{why:?}"
        );
        // A file that already scales: YaRN, or a `linear` factor (refused at load on this arch).
        let why = load(
            "rt-declared",
            "qwen3",
            declared_yarn("qwen3"),
            &run_time_yarn(None),
        );
        assert!(
            why.contains("already declares YaRN") && why.contains("rope.scaling"),
            "{why:?}"
        );
        let linear = vec![
            (
                "qwen3.rope.scaling.type".to_string(),
                Meta::Str("linear".into()),
            ),
            ("qwen3.rope.scaling.factor".to_string(), Meta::F32(2.0)),
        ];
        let why = load("rt-linear", "qwen3", linear, &run_time_yarn(None));
        assert!(
            why.contains("linear") && why.contains("factor 2"),
            "{why:?}"
        );
        // A `rope_freqs` tensor already divides the angles.
        let mut model = arch_fixture(
            "smollm3",
            &[
                ("block_count", 4),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
            ],
        );
        model.tensors.push(TensorSpec::new(
            "rope_freqs.weight",
            vec![2],
            Fill::Exact(vec![1.0; 2]),
        ));
        let tmp = TempGguf::write("rt-freqs", &model);
        let gguf = Gguf::open(tmp.path()).expect("open GGUF fixture");
        let why = refusal(Config::from_gguf_with_rope(&gguf, &run_time_yarn(None)));
        assert!(why.contains("rope_freqs.weight"), "{why:?}");
        // A rope narrower than the head.
        let narrow = vec![("qwen3.rope.dimension_count".to_string(), Meta::U32(2))];
        let why = load("rt-narrow", "qwen3", narrow, &run_time_yarn(None));
        assert!(why.contains("whole head"), "{why:?}");
    }

    /// On smollm3 the YaRN magnitude reaches the score on rope layers only, since llama.cpp ropes
    /// a NoPE layer with `n_rot = 0`; the divisors are the one rope's, bound on rope layers.
    #[test]
    fn run_time_yarn_on_smollm3_gains_the_score_on_rope_layers_only() {
        let cfg = rope_fixture_with("rt-smollm3", "smollm3", vec![], &run_time_yarn(Some(4096)))
            .expect("smollm3 takes run-time YaRN");
        let m = 1.0 + 0.1 * 4f64.ln();
        let nope: Vec<usize> = (0..cfg.n_layer).filter(|&l| cfg.is_nope_layer(l)).collect();
        assert_eq!(nope, [3, 7]);
        for l in 0..cfg.n_layer {
            let gain = cfg.yarn_score_gain_for(l) as f64;
            if nope.contains(&l) {
                assert_eq!(gain, 1.0, "NoPE layer {l}");
            } else {
                assert!((gain - m * m).abs() <= 1e-6, "rope layer {l}: {gain}");
            }
        }
        assert_eq!(
            cfg.yarn_rope_divisors().expect("divisors").len(),
            cfg.rope_dim / 2
        );
    }

    /// The per-layer gain changes nothing for any arch that applied YaRN before it. What this
    /// holds is the two values an arch's runner reads, against independent oracles: on every
    /// layer the gain is `(1 + 0.1·ln factor)²` written out in f64 (a `yarn_score_gain_for` that
    /// gated any layer of these archs, which have no NoPE layer, would miss it), and the
    /// divisors are bit-identical to a direct call of the shared `yarn_freq_divisors`. (That the
    /// gain equals `yarn_score_gain()` is not asserted: the one calls the other off NoPE layers,
    /// so it could not fail.) DeepSeek and deepseek4 keep their own score scale and ramp: they
    /// take no generic gain or divisors on any layer.
    #[test]
    fn the_per_layer_yarn_gain_is_the_whole_model_gain_on_every_layer_of_the_existing_archs() {
        for arch in ["qwen2", "qwen3", "qwen3moe"] {
            let cfg = rope_fixture_with(
                &format!("rt-same-{arch}"),
                arch,
                declared_yarn(arch),
                &RopeCfg::default(),
            )
            .unwrap_or_else(|e| panic!("{arch}: {e}"));
            let m = 1.0 + 0.1 * 4f64.ln();
            assert!(!(0..cfg.n_layer).any(|l| cfg.is_nope_layer(l)), "{arch}");
            for l in 0..cfg.n_layer {
                assert!(
                    (cfg.yarn_score_gain_for(l) as f64 - m * m).abs() <= 1e-6,
                    "{arch} layer {l}"
                );
            }
            let want = yarn_freq_divisors(
                cfg.rope_dim,
                cfg.rope_theta,
                cfg.rope_scaling_orig_ctx,
                cfg.rope_scaling_factor,
                YARN_EXT_FACTOR,
                YARN_BETA_FAST,
                YARN_BETA_SLOW,
            );
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&cfg.yarn_rope_divisors().expect("divisors")),
                bits(&want),
                "{arch}"
            );
        }
        let mut model = deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
        model.meta.extend([
            (
                "deepseek2.rope.scaling.type".to_string(),
                Meta::Str("yarn".into()),
            ),
            ("deepseek2.rope.scaling.factor".to_string(), Meta::F32(40.0)),
        ]);
        let cfg = config_from_fixture("rt-same-deepseek2", &model).expect("loads");
        assert!(cfg.rope_scaling_yarn);
        assert!(cfg.yarn_rope_divisors().is_none());
        assert!((0..cfg.n_layer).all(|l| cfg.yarn_score_gain_for(l) == 1.0));
        // deepseek4 is built field by field, as its closed-form divisor test above is.
        let v4 = Config {
            deepseek4: true,
            n_layer: 4,
            rope_scaling_yarn: true,
            rope_scaling_factor: 16.0,
            rope_scaling_orig_ctx: 65536,
            rope_dim: 64,
            rope_theta: 10000.0,
            rope_yarn_ext_factor: 1.0,
            ..Config::default()
        };
        assert!(v4.yarn_rope_divisors().is_none());
        assert!((0..v4.n_layer).all(|l| v4.yarn_score_gain_for(l) == 1.0));
    }

    /// A metadata key carrying the wrong type (or a negative integer where a non-negative integer
    /// is required) is refused naming the key and the mismatch, rather than falling back to its
    /// default across every architecture family.
    #[test]
    fn a_mistyped_metadata_key_is_refused_by_name() {
        let replace = |mut m: SyntheticModel, key: &str, val: Meta| -> SyntheticModel {
            if let Some((_, existing)) = m.meta.iter_mut().find(|(k, _)| k == key) {
                *existing = val;
            } else {
                m.meta.push((key.to_string(), val));
            }
            m
        };
        let check = |tag: &str, base: SyntheticModel, key: &str, val: Meta, needle: &str| {
            let err = refusal(config_from_fixture(tag, &replace(base, key, val)));
            assert!(
                err.contains(key) && err.contains(needle),
                "{tag}: expected {key:?} and {needle:?}, got {err:?}"
            );
        };

        // qwen3
        let qwen3 = || {
            arch_fixture(
                "qwen3",
                &[
                    ("block_count", 1),
                    ("embedding_length", 8),
                    ("attention.head_count", 2),
                    ("feed_forward_length", 16),
                ],
            )
        };
        config_from_fixture("mistyped-qwen3-base", &qwen3()).expect("qwen3 base loads");
        check(
            "mistyped-qwen3-ctx-neg",
            qwen3(),
            "qwen3.context_length",
            Meta::I32(-1),
            "negative",
        );
        check(
            "mistyped-qwen3-ctx-str",
            qwen3(),
            "qwen3.context_length",
            Meta::Str("8192".into()),
            "not a",
        );
        check(
            "mistyped-qwen3-keylen",
            qwen3(),
            "qwen3.attention.key_length",
            Meta::Str("4".into()),
            "not a",
        );
        check(
            "mistyped-qwen3-ropedim",
            qwen3(),
            "qwen3.rope.dimension_count",
            Meta::F32(4.0),
            "not a",
        );
        check(
            "mistyped-qwen3-freqbase",
            qwen3(),
            "qwen3.rope.freq_base",
            Meta::Str("10000".into()),
            "not a",
        );
        check(
            "mistyped-qwen3-rmseps",
            qwen3(),
            "qwen3.attention.layer_norm_rms_epsilon",
            Meta::Str("1e-5".into()),
            "not a",
        );
        check(
            "mistyped-qwen3-ffarr",
            qwen3(),
            "qwen3.feed_forward_length",
            Meta::StrArr(vec!["16".into()]),
            "not a",
        );
        check(
            "mistyped-qwen3-ropefactor",
            qwen3(),
            "qwen3.rope.scaling.factor",
            Meta::Str("2.0".into()),
            "not a",
        );
        check(
            "mistyped-qwen3-eos",
            qwen3(),
            "tokenizer.ggml.eos_token_id",
            Meta::Str("2".into()),
            "not a",
        );
        check(
            "mistyped-qwen3-yarn-beta",
            replace(qwen3(), "qwen3.rope.scaling.type", Meta::Str("yarn".into())),
            "qwen3.rope.scaling.yarn_beta_fast",
            Meta::Str("32".into()),
            "not a",
        );

        // gemma3
        let gemma3 = || {
            arch_fixture(
                "gemma3",
                &[
                    ("block_count", 2),
                    ("embedding_length", 8),
                    ("attention.head_count", 2),
                    ("feed_forward_length", 16),
                    ("attention.sliding_window", 128),
                ],
            )
        };
        config_from_fixture("mistyped-gemma3-base", &gemma3()).expect("gemma3 base loads");
        check(
            "mistyped-gemma3-swa",
            gemma3(),
            "gemma3.attention.sliding_window",
            Meta::Str("128".into()),
            "not a",
        );
        check(
            "mistyped-gemma3-swapat",
            gemma3(),
            "gemma3.attention.sliding_window_pattern",
            Meta::Str("6".into()),
            "not a",
        );
        check(
            "mistyped-gemma3-swafreq",
            gemma3(),
            "gemma3.rope.freq_base_swa",
            Meta::Str("10000".into()),
            "not a",
        );
        check(
            "mistyped-gemma3-linear",
            gemma3(),
            "gemma3.rope.scaling.factor",
            Meta::Str("2.0".into()),
            "not a",
        );

        // qwen35
        let qwen35 = || qwen35_kv_fixture(Meta::U32(2));
        config_from_fixture("mistyped-qwen35-base", &qwen35()).expect("qwen35 base loads");
        check(
            "mistyped-qwen35-interval",
            qwen35(),
            "qwen35.full_attention_interval",
            Meta::Str("4".into()),
            "not a",
        );
        check(
            "mistyped-qwen35-nextn-neg",
            qwen35(),
            "qwen35.nextn_predict_layers",
            Meta::I32(-1),
            "negative",
        );

        // llama4
        let llama4 = || {
            arch_fixture(
                "llama4",
                &[
                    ("block_count", 1),
                    ("embedding_length", 8),
                    ("attention.head_count", 2),
                    ("feed_forward_length", 16),
                    ("expert_count", 4),
                    ("expert_used_count", 1),
                ],
            )
        };
        config_from_fixture("mistyped-llama4-base", &llama4()).expect("llama4 base loads");
        check(
            "mistyped-llama4-step",
            llama4(),
            "llama4.interleave_moe_layer_step",
            Meta::Str("1".into()),
            "not a",
        );
        check(
            "mistyped-llama4-swa",
            llama4(),
            "llama4.attention.sliding_window",
            Meta::Str("8192".into()),
            "not a",
        );
        check(
            "mistyped-llama4-scale",
            llama4(),
            "llama4.expert_weights_scale",
            Meta::Str("1.0".into()),
            "not a",
        );

        // deepseek2
        let ds2 = || deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
        config_from_fixture("mistyped-ds2-base", &ds2()).expect("deepseek2 base loads");
        check(
            "mistyped-ds2-groups",
            ds2(),
            "deepseek2.expert_group_count",
            Meta::Str("4".into()),
            "not a",
        );
        check(
            "mistyped-ds2-gating",
            ds2(),
            "deepseek2.expert_gating_func",
            Meta::Str("2".into()),
            "not a",
        );
        check(
            "mistyped-ds2-norm",
            ds2(),
            "deepseek2.expert_weights_norm",
            Meta::U32(1),
            "not a",
        );
        check(
            "mistyped-ds2-temp",
            ds2(),
            "deepseek2.attention.temperature_scale",
            Meta::Str("0.1".into()),
            "not a",
        );
        check(
            "mistyped-ds2-vocab",
            ds2(),
            "deepseek2.vocab_size",
            Meta::Str("154880".into()),
            "not a",
        );
        check(
            "mistyped-ds2-glm47-tokens",
            ds2(),
            "tokenizer.ggml.tokens",
            Meta::Str("not-an-array".into()),
            "not an array",
        );

        // lfm3
        let lfm3 = || {
            let mut m = arch_fixture(
                "lfm3",
                &[
                    ("block_count", 4),
                    ("embedding_length", 32),
                    ("attention.head_count", 4),
                    ("feed_forward_length", 16),
                    ("attention.sliding_window", 4),
                    ("shortconv.l_cache", 4),
                ],
            );
            m.meta.extend([
                (
                    "lfm3.attention.head_count_kv".into(),
                    Meta::U32Arr(vec![0, 2, 0, 2]),
                ),
                (
                    "lfm3.attention.layer_norm_rms_epsilon".into(),
                    Meta::F32(1e-5),
                ),
                ("lfm3.rope.freq_base_swa".into(), Meta::F32(1e4)),
                (
                    "lfm3.attention.sliding_window_pattern".into(),
                    Meta::BoolArr(vec![false, true, false, true]),
                ),
            ]);
            m
        };
        config_from_fixture("mistyped-lfm3-base", &lfm3()).expect("lfm3 base loads");
        check(
            "mistyped-lfm3-causal",
            lfm3(),
            "lfm3.attention.causal",
            Meta::U32(0),
            "not a",
        );
    }

    /// Narrowing integer metadata (`eos_token_id`, `mask_token_id`, `expert_gating_func`,
    /// `expert_group_count`, `expert_group_used_count`) rejects values above `u32::MAX` /
    /// `u8::MAX` with an error naming the key and value instead of silently wrapping.
    #[test]
    fn narrowing_metadata_integers_refuse_overflow() {
        let expect_err =
            |tag: &str, mut model: SyntheticModel, key: &str, val: Meta, want: &[&str]| {
                model.meta.retain(|(k, _)| k != key);
                model.meta.push((key.to_string(), val));
                let Err(err) = config_from_fixture(tag, &model) else {
                    panic!("{tag}: overflowing {key} must be refused");
                };
                let msg = format!("{err:#}");
                for needle in want {
                    assert!(
                        msg.contains(needle),
                        "{tag}: error for {key} missing {needle:?}: {msg}"
                    );
                }
            };

        let over32 = u64::from(u32::MAX) + 1;
        let over32_s = over32.to_string();

        // `tokenizer.ggml.eos_token_id` > u32::MAX.
        let qwen3 = arch_fixture(
            "qwen3",
            &[
                ("block_count", 2),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
            ],
        );
        expect_err(
            "overflow-eos",
            qwen3,
            "tokenizer.ggml.eos_token_id",
            Meta::U64(over32),
            &["tokenizer.ggml.eos_token_id", &over32_s, "u32::MAX"],
        );

        // `tokenizer.ggml.mask_token_id` > u32::MAX on diffusion-gemma.
        let dg = gemma4_kv_fixture("diffusion-gemma", Meta::U32Arr(vec![2, 1, 2, 1]));
        expect_err(
            "overflow-mask",
            dg,
            "tokenizer.ggml.mask_token_id",
            Meta::U64(over32),
            &["tokenizer.ggml.mask_token_id", &over32_s, "u32::MAX"],
        );

        // `deepseek2.expert_gating_func` > u8::MAX: 257 used to wrap to 1 (Softmax) and succeed,
        // and 256 wrapped to 0 (absent).
        let ds2 = || deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
        expect_err(
            "overflow-ds2-gating-257",
            ds2(),
            "deepseek2.expert_gating_func",
            Meta::U32(257),
            &["deepseek2.expert_gating_func", "257", "u8::MAX"],
        );
        expect_err(
            "overflow-ds2-gating-256",
            ds2(),
            "deepseek2.expert_gating_func",
            Meta::U32(256),
            &["deepseek2.expert_gating_func", "256", "u8::MAX"],
        );

        // `deepseek32.expert_gating_func` > u8::MAX (258 used to wrap to 2 = Sigmoid).
        let mut ds32_keys = DEEPSEEK2_BASE_KEYS.to_vec();
        ds32_keys.extend([
            ("attention.q_lora_rank", 4),
            ("attention.indexer.head_count", 2),
            ("attention.indexer.key_length", 4),
            ("attention.indexer.top_k", 2),
            ("expert_gating_func", 2),
        ]);
        let ds32 = arch_fixture("deepseek32", &ds32_keys);
        expect_err(
            "overflow-ds32-gating-258",
            ds32,
            "deepseek32.expert_gating_func",
            Meta::U32(258),
            &["deepseek32.expert_gating_func", "258", "u8::MAX"],
        );

        // `deepseek2.expert_group_count` and `expert_group_used_count` > u32::MAX.
        expect_err(
            "overflow-ds2-groups",
            ds2(),
            "deepseek2.expert_group_count",
            Meta::U64(over32),
            &["deepseek2.expert_group_count", &over32_s, "u32::MAX"],
        );
        expect_err(
            "overflow-ds2-groups-used",
            ds2(),
            "deepseek2.expert_group_used_count",
            Meta::U64(over32),
            &["deepseek2.expert_group_used_count", &over32_s, "u32::MAX"],
        );
    }

    #[test]
    fn invalid_rope_dimension_count_is_refused() {
        let check = |tag: &str, mut model: SyntheticModel, key: &str, val: Meta, needle: &str| {
            model.meta.retain(|(k, _)| k != key);
            model.meta.push((key.to_string(), val));
            let Err(err) = config_from_fixture(tag, &model) else {
                panic!("{tag}: {key} must be refused");
            };
            let msg = format!("{err:#}");
            assert!(
                msg.contains(key) && msg.contains(needle),
                "{tag}: unexpected error for {key}: {msg}"
            );
        };

        // Standard arch (head_dim = 8 / 2 = 4): 0, odd, and > head_dim are all refused.
        let qwen3 = || {
            arch_fixture(
                "qwen3",
                &[
                    ("block_count", 2),
                    ("embedding_length", 8),
                    ("attention.head_count", 2),
                    ("feed_forward_length", 16),
                ],
            )
        };
        check(
            "rope-zero",
            qwen3(),
            "qwen3.rope.dimension_count",
            Meta::U32(0),
            "positive",
        );
        check(
            "rope-odd",
            qwen3(),
            "qwen3.rope.dimension_count",
            Meta::U32(3),
            "even",
        );
        check(
            "rope-over",
            qwen3(),
            "qwen3.rope.dimension_count",
            Meta::U32(6),
            "exceeds head_dim",
        );

        // DeepSeek2 MLA: 0 and odd rope.dimension_count are refused cleanly.
        let ds2 = || deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
        check(
            "ds2-rope-zero",
            ds2(),
            "deepseek2.rope.dimension_count",
            Meta::U32(0),
            "positive",
        );
        check(
            "ds2-rope-odd",
            ds2(),
            "deepseek2.rope.dimension_count",
            Meta::U32(3),
            "even",
        );

        // Gemma4 SWA rope.dimension_count_swa: 0, odd, and > head_dim_swa are refused.
        let g4 = || {
            let mut m = gemma4_kv_fixture("gemma4", Meta::U32Arr(vec![2, 1, 2, 1]));
            m.meta
                .push(("gemma4.attention.key_length_swa".into(), Meta::U32(4)));
            m
        };
        check(
            "g4-swa-rope-zero",
            g4(),
            "gemma4.rope.dimension_count_swa",
            Meta::U32(0),
            "positive",
        );
        check(
            "g4-swa-rope-odd",
            g4(),
            "gemma4.rope.dimension_count_swa",
            Meta::U32(3),
            "even",
        );
        check(
            "g4-swa-rope-over",
            g4(),
            "gemma4.rope.dimension_count_swa",
            Meta::U32(6),
            "exceeds head_dim",
        );
    }

    #[test]
    fn invalid_moe_expert_and_group_counts_are_refused() {
        let check =
            |tag: &str, mut model: SyntheticModel, overrides: &[(&str, u32)], needle: &str| {
                for &(k, v) in overrides {
                    model.meta.retain(|(mk, _)| mk != k);
                    model.meta.push((k.to_string(), Meta::U32(v)));
                }
                let Err(err) = config_from_fixture(tag, &model) else {
                    panic!("{tag}: overrides {overrides:?} must be refused");
                };
                let msg = format!("{err:#}");
                assert!(msg.contains(needle), "{tag}: unexpected error: {msg}");
            };

        let q3moe = || {
            arch_fixture(
                "qwen3moe",
                &[
                    ("block_count", 2),
                    ("embedding_length", 8),
                    ("attention.head_count", 2),
                    ("feed_forward_length", 16),
                    ("expert_count", 4),
                    ("expert_used_count", 2),
                ],
            )
        };
        check(
            "moe-zero-experts",
            q3moe(),
            &[("qwen3moe.expert_count", 0)],
            "expert_count must be positive",
        );
        check(
            "moe-zero-used",
            q3moe(),
            &[("qwen3moe.expert_used_count", 0)],
            "expert_used_count must be positive",
        );
        check(
            "moe-used-gt-count",
            q3moe(),
            &[("qwen3moe.expert_used_count", 5)],
            "exceeds qwen3moe.expert_count",
        );

        let ds2 = || deepseek2_fixture(DEEPSEEK2_BASE_KEYS);
        // DEEPSEEK2_BASE_KEYS has expert_count = 64.
        check(
            "ds2-groups-not-divisor",
            ds2(),
            &[
                ("deepseek2.expert_group_count", 3),
                ("deepseek2.expert_group_used_count", 1),
            ],
            "not divisible",
        );
        check(
            "ds2-groups-used-zero",
            ds2(),
            &[
                ("deepseek2.expert_group_count", 4),
                ("deepseek2.expert_group_used_count", 0),
            ],
            "must be in 1..=4",
        );
        check(
            "ds2-groups-used-over",
            ds2(),
            &[
                ("deepseek2.expert_group_count", 4),
                ("deepseek2.expert_group_used_count", 5),
            ],
            "must be in 1..=4",
        );
        check(
            "ds2-groups-used-without-groups",
            ds2(),
            &[
                ("deepseek2.expert_group_count", 0),
                ("deepseek2.expert_group_used_count", 2),
            ],
            "without deepseek2.expert_group_count",
        );

        // Valid group configurations load cleanly: (1, 0), (1, 1), and (8, 4).
        for (tag, g, gu) in [
            ("ds2-groups-1-0", 1u32, 0u32),
            ("ds2-groups-1-1", 1, 1),
            ("ds2-groups-8-4", 8, 4),
        ] {
            let mut m = ds2();
            m.meta
                .push(("deepseek2.expert_group_count".into(), Meta::U32(g)));
            m.meta
                .push(("deepseek2.expert_group_used_count".into(), Meta::U32(gu)));
            let cfg = config_from_fixture(tag, &m).expect("valid group config loads");
            let mc = cfg.moe.expect("moe");
            assert_eq!((mc.n_expert_groups, mc.n_expert_groups_used), (g, gu));
        }
    }

    #[test]
    fn can_truncate_to_depth_admits_only_append_only_kv_configs() {
        // Pure append-only KV models: Llama / Qwen3, DeepSeek V2 MLA, DeepSeek V3.2 indexer.
        let llama = Config {
            n_layer: 4,
            ..Default::default()
        };
        assert!(llama.can_truncate_to_depth());

        let qwen3 = Config {
            n_layer: 4,
            qk_norm: true,
            ..Default::default()
        };
        assert!(qwen3.can_truncate_to_depth());

        let deepseek2 = Config {
            n_layer: 4,
            deepseek2: true,
            kv_lora_rank: 512,
            qk_rope_dim: 64,
            ..Default::default()
        };
        assert!(deepseek2.can_truncate_to_depth());

        let deepseek32 = Config {
            n_layer: 4,
            deepseek2: true,
            deepseek32: true,
            kv_lora_rank: 512,
            qk_rope_dim: 64,
            indexer_head_size: 128,
            ..Default::default()
        };
        assert!(deepseek32.can_truncate_to_depth());

        // SWA / ring KV models (Gemma3/4, Mistral SWA, per-layer SWA flags) must return false.
        let gemma_swa = Config {
            n_layer: 6,
            gemma: true,
            swa_window: 1024,
            swa_pattern: 6,
            ..Default::default()
        };
        assert!(!gemma_swa.can_truncate_to_depth());

        let full_swa = Config {
            n_layer: 4,
            swa_window: 4096,
            ..Default::default()
        };
        assert!(!full_swa.can_truncate_to_depth());

        let per_layer_swa = Config {
            n_layer: 2,
            swa_layers: vec![true, false],
            ..Default::default()
        };
        assert!(!per_layer_swa.can_truncate_to_depth());

        // Recurrent DeltaNet (Qwen3.5) must return false.
        let qwen35 = Config {
            n_layer: 4,
            qwen35: true,
            full_attn_interval: 4,
            ..Default::default()
        };
        assert!(!qwen35.can_truncate_to_depth());

        // Short-convolution (LFM3) must return false, even without SWA.
        let lfm3 = Config {
            n_layer: 2,
            lfm3: true,
            shortconv_layers: vec![true, false],
            ..Default::default()
        };
        assert!(!lfm3.can_truncate_to_depth());

        // DeepSeek V4 (compressed layers or SWA) must return false.
        let deepseek4_comp = Config {
            n_layer: 2,
            deepseek4: true,
            compress_ratios: vec![0, 4],
            ..Default::default()
        };
        assert!(!deepseek4_comp.can_truncate_to_depth());

        // DiffusionGemma must return false.
        let diffusion_gemma = Config {
            n_layer: 2,
            gemma4: true,
            diffusion_gemma: true,
            ..Default::default()
        };
        assert!(!diffusion_gemma.can_truncate_to_depth());
    }
}
