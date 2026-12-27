//! The synthetic absorbed-MLA GGUF (`deepseek2`, `deepseek32`, `mistral4`), shared by the
//! test binaries that build one.

use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};

/// The `deepseek32` lightning indexer's hyperparameters — the only metadata V3.2 adds to
/// [`Ds2Dims`]. See `docs/models/deepseek.md` § Stage 3.
#[derive(Clone, Debug)]
pub struct IndexerDims {
    /// `attention.indexer.head_count` — the indexer's QUERY heads. One key head serves all of them.
    pub n_head: usize,
    /// `attention.indexer.key_length` — the per-head key/query width, and the width of `k_norm`.
    pub head_size: usize,
    /// `attention.indexer.top_k` — how many keys survive to the real attention.
    pub top_k: usize,
}

/// Every dimension of the synthetic `deepseek2` model. The MLA relationships `config/deepseek.rs`
/// derives are spelled out on the fields that bind them; violating one is refused by the loader,
/// which `deepseek2_mla_head_dims_match_reference` (`config_tests/deepseek.rs`) already pins.
#[derive(Clone, Debug)]
pub struct Ds2Dims {
    pub n_layer: usize,
    /// `nextn_predict_layers` — trailing NextN/MTP blocks that `block_count` INCLUDES and that the
    /// trunk loop must not walk. `0` for every deepseek2 case (V2 ships none).
    pub n_layer_nextn: usize,
    /// `attention.layer_norm_rms_epsilon`. Deliberately NOT `deepseek32`'s hardcoded LayerNorm
    /// epsilon, so `Config::norm_eps` and `Config::rms_eps` can be told apart.
    pub rms_eps: f32,
    /// `leading_dense_block_count` — layers `< this` run a plain dense SwiGLU at `n_ff`; the rest
    /// are MoE. DeepSeek's "first N dense, rest MoE" threshold, not a periodic step.
    pub n_dense_lead: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_ff: usize,
    pub vocab: usize,
    /// Non-zero ⇒ the `wq_a → q_a_norm → wq_b` LoRA query path. V2-Lite is the LITE variant
    /// (direct `attn_q`), so this is the branch a real model has never exercised here — and it is
    /// the only one stage 3 has (`deepseek32` makes `q_lora_rank` mandatory).
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    /// `rope.dimension_count` — the decoupled-rope width, shared by `q_pe` and the single `k_pe`.
    pub qk_rope_dim: usize,
    /// `attention.key_length_mla`; `head_k_mla` (the NOPE width) is this MINUS `qk_rope_dim`.
    pub key_length_mla: usize,
    /// `attention.value_length_mla`, which IS `v_head_dim`.
    pub value_length_mla: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    /// `expert_shared_count`; the shared expert's width is `n_ff_exp * this` (llama.cpp fuses the
    /// shared experts into one wider branch).
    pub n_expert_shared: usize,
    /// `expert_group_count` / `expert_group_used_count`. `n_expert` must divide by the count.
    pub n_groups: usize,
    pub n_groups_used: usize,
    /// `blk.*.exp_probs_b.bias` — omitted entirely when `None`, like every V2 GGUF.
    pub exp_probs_b: Option<Vec<f32>>,
}

impl Ds2Dims {
    /// The NOPE width, derived exactly as `config/deepseek.rs` does.
    pub fn qk_nope(&self) -> usize {
        self.key_length_mla - self.qk_rope_dim
    }

    /// The cache row width: ONE row per token per layer, `[latent | rope]`. V is a prefix VIEW of
    /// it, never a second cache.
    pub fn kv_row(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_dim
    }

    pub fn shexp_ff(&self) -> usize {
        self.n_ff_exp * self.n_expert_shared
    }
}

/// Build the whole GGUF description for an absorbed-MLA DeepSeek model of `d` under `arch`
/// (`deepseek2` or `deepseek32` — every model key is `{arch}.`-prefixed, which is the whole reason
/// the arch string is a parameter rather than a literal).
///
/// `indexer` is `Some` only for `deepseek32`: it adds the three `attention.indexer.*` keys and five
/// per-layer tensors and changes NOTHING else, because V3.2 genuinely is V2's absorbed MLA plus the
/// lightning indexer. Keeping one builder is what makes "the deepseek32 model is the deepseek2 one
/// plus the indexer" a property the file can assert rather than a claim in a comment.
pub fn mla_model(arch: &str, d: &Ds2Dims, indexer: Option<&IndexerDims>) -> SyntheticModel {
    assert!(
        d.n_expert.is_multiple_of(d.n_groups.max(1)),
        "expert_group_count must divide expert_count"
    );
    let meta = mla_metadata(arch, d, indexer);

    let w = Fill::Rand(0.25);
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![d.n_embd, d.vocab], w.clone()),
        TensorSpec::new("output_norm.weight", vec![d.n_embd], Fill::Gain),
        TensorSpec::new("output.weight", vec![d.n_embd, d.vocab], w.clone()),
    ];
    for l in 0..d.n_layer {
        mla_layer_tensors(d, l, indexer, &mut tensors);
    }
    SyntheticModel { meta, tensors }
}

/// The metadata of [`mla_model`]: its `{arch}.` hyperparameters and the tokenizer.
fn mla_metadata(arch: &str, d: &Ds2Dims, indexer: Option<&IndexerDims>) -> Vec<(String, Meta)> {
    let u = |k: &str, v: usize| (format!("{arch}.{k}"), Meta::U32(v as u32));
    let f = |k: &str, v: f32| (format!("{arch}.{k}"), Meta::F32(v));
    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str(arch.to_string()),
        ),
        // `block_count` COUNTS the NextN blocks; the trunk is `block_count - nextn_predict_layers`.
        u("block_count", d.n_layer + d.n_layer_nextn),
        u("embedding_length", d.n_embd),
        u("feed_forward_length", d.n_ff),
        u("attention.head_count", d.n_head),
        u("context_length", 256),
        f("attention.layer_norm_rms_epsilon", d.rms_eps),
        // MLA geometry.
        u("attention.q_lora_rank", d.q_lora_rank),
        u("attention.kv_lora_rank", d.kv_lora_rank),
        u("attention.key_length_mla", d.key_length_mla),
        u("attention.value_length_mla", d.value_length_mla),
        u("rope.dimension_count", d.qk_rope_dim),
        f("rope.freq_base", 10000.0),
        // YaRN, in the shape the V2-Lite GGUF declares it (`docs/models/deepseek.md`
        // § "Questions that were open", item 6):
        // `type = yarn` is what makes llama.cpp run the FULL ramp at every context length, and the
        // convert script writes `0.1 * mscale_all_dim`, which the loader divides back out.
        (
            format!("{arch}.rope.scaling.type"),
            Meta::Str("yarn".to_string()),
        ),
        f("rope.scaling.factor", 40.0),
        u("rope.scaling.original_context_length", 128),
        f("rope.scaling.yarn_log_multiplier", 0.0707),
        // MoE.
        u("expert_count", d.n_expert),
        u("expert_used_count", d.n_used),
        u("expert_feed_forward_length", d.n_ff_exp),
        u("expert_shared_count", d.n_expert_shared),
        u("leading_dense_block_count", d.n_dense_lead),
        u("expert_gating_func", 2), // sigmoid — V3's scoring_func
        (format!("{arch}.expert_weights_norm"), Meta::Bool(true)),
        f("expert_weights_scale", 2.5),
        u("expert_group_count", d.n_groups),
        u("expert_group_used_count", d.n_groups_used),
        // The minimum tokenizer `build_tokenizer` accepts: a gpt2-model vocab. `.merges` may be
        // empty (nothing here encodes text — the tests hand token ids straight to the seam), but
        // the key must exist or the build fails. `.token_type` is optional and omitted.
        (
            "tokenizer.ggml.model".to_string(),
            Meta::Str("gpt2".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr((0..d.vocab).map(|i| format!("t{i}")).collect()),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(2)),
    ];
    if d.n_layer_nextn > 0 {
        meta.push(u("nextn_predict_layers", d.n_layer_nextn));
    }
    if let Some(ix) = indexer {
        meta.push(u("attention.indexer.head_count", ix.n_head));
        meta.push(u("attention.indexer.key_length", ix.head_size));
        meta.push(u("attention.indexer.top_k", ix.top_k));
    }
    meta.sort_by(|a, b| a.0.cmp(&b.0));
    meta
}

/// Layer `l`'s tensors of [`mla_model`].
fn mla_layer_tensors(
    d: &Ds2Dims,
    l: usize,
    indexer: Option<&IndexerDims>,
    tensors: &mut Vec<TensorSpec>,
) {
    let w = Fill::Rand(0.25);
    let p = |s: &str| format!("blk.{l}.{s}");
    tensors.push(TensorSpec::new(
        p("attn_norm.weight"),
        vec![d.n_embd],
        Fill::Gain,
    ));
    // MLA, non-lite: the LoRA query path plus the compressed KV path.
    tensors.push(TensorSpec::new(
        p("attn_q_a.weight"),
        vec![d.n_embd, d.q_lora_rank],
        w.clone(),
    ));
    tensors.push(TensorSpec::new(
        p("attn_q_a_norm.weight"),
        vec![d.q_lora_rank],
        Fill::Gain,
    ));
    tensors.push(TensorSpec::new(
        p("attn_q_b.weight"),
        vec![d.q_lora_rank, d.n_head * d.key_length_mla],
        w.clone(),
    ));
    tensors.push(TensorSpec::new(
        p("attn_kv_a_mqa.weight"),
        vec![d.n_embd, d.kv_row()],
        w.clone(),
    ));
    tensors.push(TensorSpec::new(
        p("attn_kv_a_norm.weight"),
        vec![d.kv_lora_rank],
        Fill::Gain,
    ));
    // `wk_b` is TRANSPOSED relative to the HF weight and `wv_b` is not — the conversion script
    // calls `.transpose(1, 2)` on `k_b` only (docs/models/deepseek.md § Stage 2).
    tensors.push(TensorSpec::new(
        p("attn_k_b.weight"),
        vec![d.qk_nope(), d.kv_lora_rank, d.n_head],
        w.clone(),
    ));
    tensors.push(TensorSpec::new(
        p("attn_v_b.weight"),
        vec![d.kv_lora_rank, d.value_length_mla, d.n_head],
        w.clone(),
    ));
    tensors.push(TensorSpec::new(
        p("attn_output.weight"),
        vec![d.n_head * d.value_length_mla, d.n_embd],
        w.clone(),
    ));
    // The lightning indexer sits on EVERY layer, dense-lead included — `deepseek32.cpp` creates
    // these five outside the dense/MoE branch. `k_norm` carries a weight AND a bias under one
    // GGUF name because it is a mean-centred LayerNorm, not an RMSNorm.
    if let Some(ix) = indexer {
        tensors.push(TensorSpec::new(
            p("indexer.k_norm.weight"),
            vec![ix.head_size],
            Fill::Gain,
        ));
        tensors.push(TensorSpec::new(
            p("indexer.k_norm.bias"),
            vec![ix.head_size],
            Fill::Rand(0.1),
        ));
        tensors.push(TensorSpec::new(
            p("indexer.proj.weight"),
            vec![d.n_embd, ix.n_head],
            w.clone(),
        ));
        tensors.push(TensorSpec::new(
            p("indexer.attn_k.weight"),
            vec![d.n_embd, ix.head_size],
            w.clone(),
        ));
        tensors.push(TensorSpec::new(
            p("indexer.attn_q_b.weight"),
            vec![d.q_lora_rank, ix.n_head * ix.head_size],
            w.clone(),
        ));
    }
    tensors.push(TensorSpec::new(
        p("ffn_norm.weight"),
        vec![d.n_embd],
        Fill::Gain,
    ));
    if l < d.n_dense_lead {
        tensors.push(TensorSpec::new(
            p("ffn_gate.weight"),
            vec![d.n_embd, d.n_ff],
            w.clone(),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_up.weight"),
            vec![d.n_embd, d.n_ff],
            w.clone(),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_down.weight"),
            vec![d.n_ff, d.n_embd],
            w.clone(),
        ));
        return;
    }
    tensors.push(TensorSpec::new(
        p("ffn_gate_inp.weight"),
        vec![d.n_embd, d.n_expert],
        w.clone(),
    ));
    tensors.push(TensorSpec::new(
        p("ffn_gate_exps.weight"),
        vec![d.n_embd, d.n_ff_exp, d.n_expert],
        w.clone(),
    ));
    tensors.push(TensorSpec::new(
        p("ffn_up_exps.weight"),
        vec![d.n_embd, d.n_ff_exp, d.n_expert],
        w.clone(),
    ));
    tensors.push(TensorSpec::new(
        p("ffn_down_exps.weight"),
        vec![d.n_ff_exp, d.n_embd, d.n_expert],
        w.clone(),
    ));
    if let Some(bias) = &d.exp_probs_b {
        tensors.push(TensorSpec::new(
            p("exp_probs_b.bias"),
            vec![d.n_expert],
            Fill::Exact(bias.clone()),
        ));
    }
    tensors.push(TensorSpec::new(
        p("ffn_gate_shexp.weight"),
        vec![d.n_embd, d.shexp_ff()],
        w.clone(),
    ));
    tensors.push(TensorSpec::new(
        p("ffn_up_shexp.weight"),
        vec![d.n_embd, d.shexp_ff()],
        w.clone(),
    ));
    tensors.push(TensorSpec::new(
        p("ffn_down_shexp.weight"),
        vec![d.shexp_ff(), d.n_embd],
        w.clone(),
    ));
}
