//! The dims each loaded weight must have, derived from [`Config`] exactly as the decode graph
//! indexes it, so a GGUF whose tensor disagrees with its own metadata is refused at load instead
//! of being read out of bounds (or silently mis-strided) by the first forward pass.
//!
//! Every rule mirrors the `Op` that consumes the tensor in `seam/runner/` (and `mtp/graph.rs` for
//! the qwen35 MTP head) — `Op::Linear`'s `[in_f, out_f]`, an `Op::RmsNorm`'s `dim`, `Op::MoeFfn`'s
//! expert banks, `Op::Mla`'s head-major K/V banks — in GGUF order (`ne0`, the contiguous axis,
//! first). A tensor no rule here covers is NOT checked (see [`expected_weight_shape`]).
use crate::Config;
use anyhow::{Result as AResult, anyhow};

/// The shape `name` must have for `c`'s decode graph (or MTP head), or `None` when no rule covers
/// it.
///
/// The DeepSeek V4 rules transcribe `deepseek4.cpp::load_arch_tensors` at the head width the V4
/// graph indexes by, [`Config::head_dim`] (`attention.key_length`). llama.cpp sizes those tensors
/// with layer 0's head width instead, which on V4 — every layer sliding-window — is
/// `attention.key_length_swa` when a file declares it. No V4 file does; one that did, with tensors
/// shaped to match, is refused here by name rather than read at the wrong stride.
pub fn expected_weight_shape(c: &Config, name: &str) -> Option<Vec<usize>> {
    let ne = c.n_embd;
    match name {
        "token_embd.weight" => return Some(vec![ne, c.vocab]),
        "output.weight" => {
            return Some(vec![
                ne,
                if c.gemma_embedding2 {
                    c.embed_out_dim()
                } else {
                    c.lm_head_vocab()
                },
            ]);
        }
        "fc.weight" if c.eagle3 => return Some(vec![3 * c.target_hidden_size, ne]),
        "fc.weight" if c.dflash => return Some(vec![c.target_layers.len() * ne, ne]),
        "enc.output_norm.weight" if c.eagle3 && c.norm_before_fc => {
            return Some(vec![3 * c.target_hidden_size]);
        }
        "enc.output_norm.weight" if c.dflash => return Some(vec![ne]),
        "d2t" if (c.eagle3 || c.dflash) && c.draft_vocab > 0 => return Some(vec![c.draft_vocab]),
        "nextn.post_projection.weight" if c.gemma4_assistant => {
            return Some(vec![ne, c.n_embd_out]);
        }
        "dense_2.weight" if c.gemma_embedding && c.dense_2_feat_out > 0 => {
            return Some(vec![ne, c.dense_2_feat_out]);
        }
        "dense_3.weight" if c.gemma_embedding && c.dense_3_feat_in > 0 => {
            return Some(vec![c.dense_3_feat_in, ne]);
        }
        "output_norm.weight" if !c.lfm2 && !c.is_bert_encoder() => return Some(vec![ne]),
        "output_norm.bias" if c.pockettts => return Some(vec![ne]),
        "position_embd.weight" if c.kokoro => return Some(vec![c.n_embd_tok, c.n_ctx_train]),
        "token_embd_norm.weight" if c.lfm2 || c.is_non_causal_encoder() || c.dflash => {
            return Some(vec![if c.kokoro { c.n_embd_tok } else { ne }]);
        }
        "token_embd_norm.bias" if c.is_bert_encoder() => {
            return Some(vec![if c.kokoro { c.n_embd_tok } else { ne }]);
        }
        "token_embd_proj.weight" if c.kokoro => return Some(vec![c.n_embd_tok, ne]),
        "token_embd_proj.bias" if c.kokoro => return Some(vec![ne]),
        "token_types.weight" if c.is_bert_encoder() && !c.kokoro => {
            return Some(vec![ne, c.n_token_types]);
        }
        "output.bias" if c.dream => return Some(vec![c.vocab]),
        "output_res_score.weight" if c.attn_res_block_size > 0 || c.zonos3 => {
            return Some(vec![ne]);
        }
        "rope_freqs.weight" if c.mistral_large4 || c.llada => return Some(vec![c.qk_rope_dim / 2]),
        // V4 / Hy4 hyper-connection head, collapsing the `hc_mult` residual streams before
        // `output_norm`.
        "output_hc_fn.weight" | "output_hc_base.weight" | "output_hc_scale.weight"
            if (c.deepseek4 && !c.deepseek41) || c.is_hy_v4_core() =>
        {
            let elems = match name {
                "output_hc_fn.weight" => vec![c.hc_mult * ne, c.hc_mult],
                "output_hc_base.weight" => vec![c.hc_mult],
                _ => vec![1],
            };
            return Some(elems);
        }
        // qwen4exp hyper-connection output head (no `output_norm.weight`).
        "output_hc_norm.weight" if c.qwen4exp => return Some(vec![ne, c.hc_mult]),
        "output_hc_down.weight" if c.qwen4exp => return Some(vec![c.hc_mult * ne, c.hc_low_rank]),
        "output_hc_up.weight" if c.qwen4exp => return Some(vec![c.hc_low_rank, c.hc_mult * ne]),
        // qwen4exp per-layer n-gram hash embedding table + optional FP8 scale.
        "per_layer_token_embd.weight" if c.qwen4_ple.is_some() => {
            let ple = c.qwen4_ple.as_ref()?;
            return Some(vec![ple.head_dim, ple.min_rows()]);
        }
        "per_layer_token_embd.weight" if c.dsv41_engram.is_some() => {
            let engram = c.dsv41_engram.as_ref()?;
            return Some(vec![engram.head_dim, engram.min_rows()]);
        }
        "per_layer_token_embd.scale" if c.qwen4_ple.is_some() => return Some(vec![1]),
        // gemma4 E2B / E4B top-level per-layer embedding tensors.
        "per_layer_token_embd.weight" if c.has_per_layer_tok_embd() => {
            return Some(vec![c.n_embd_per_layer * c.n_layer, c.vocab]);
        }
        "per_layer_model_proj.weight" if c.n_embd_per_layer > 0 => {
            return Some(vec![ne, c.n_embd_per_layer * c.n_layer]);
        }
        "per_layer_proj_norm.weight" if c.n_embd_per_layer > 0 => {
            return Some(vec![c.n_embd_per_layer]);
        }
        // Gemma 3n AltUp widening and unembed projections.
        "altup_proj.weight" | "altup_unembd_proj.weight" if c.gemma3n => {
            return Some(vec![ne, ne, c.hc_mult - 1]);
        }
        // DiffusionGemma top-level self-conditioning gated-GELU MLP.
        "self_cond_pre_norm.weight" if c.diffusion_gemma => return Some(vec![ne]),
        "self_cond_gate.weight" | "self_cond_up.weight" if c.diffusion_gemma => {
            return Some(vec![ne, c.n_ff]);
        }
        "self_cond_down.weight" if c.diffusion_gemma => return Some(vec![c.n_ff, ne]),
        _ => {}
    }
    let rest = name.strip_prefix("blk.")?;
    let (l, role) = rest.split_once('.')?;
    let l: usize = l.parse().ok()?;
    if l >= c.n_layer {
        if c.qwen35 && l < c.n_layer + c.n_layer_nextn {
            return qwen35_mtp_weight_shape(c, role);
        }
        return None;
    }
    if c.kokoro && l > 0 {
        return None;
    }
    let delta = c.is_delta_layer(l);
    let kda = c.is_kda_layer(l);
    let shortconv = c.is_shortconv_layer(l);
    let mamba2 = c.is_mamba2_layer(l);
    let nemotron_ffn = c.is_nemotron_ffn_layer(l);
    let mla = c.is_mla_layer(l) && !c.deepseek4;
    // The standard attention mixer (`MixerW::Attn` / `MixerW::AttnMamba2`): every arch but
    // DeltaNet, KDA, LFM's short convolution, Nemotron Mamba-2 / FFN, MLA, Hy4, and V4.
    let attn = !delta
        && !kda
        && !shortconv
        && (!mamba2 || c.falcon_h1)
        && !nemotron_ffn
        && !mla
        && !c.deepseek4;
    let ple_layer = c.is_qwen4exp_ple_layer(l);
    let (hd, nkv, nh, nff) = (
        c.layer_head_dim(l),
        c.layer_n_kv(l),
        c.layer_n_head(l),
        c.layer_n_ff(l),
    );
    let (qrow, kvrow) = (nh * hd, nkv * hd);
    let dual_moe = c.dual_moe();
    let moe_layer = !dual_moe && c.moe.is_some() && c.is_moe_layer(l);
    let dense_ffn = !moe_layer && (!c.nemotron_h || nemotron_ffn);
    let shape = match role {
        "attn_norm.weight" if !c.qwen4exp && !c.is_bert_encoder() => vec![ne],
        "attn_norm.bias" | "ffn_norm.bias" if c.pockettts => vec![ne],
        "post_attention_norm.weight" | "post_ffw_norm.weight"
            if !c.qwen4exp && !c.nemotron_h && !c.plamo2 =>
        {
            vec![ne]
        }
        "post_attention_norm" | "post_ffw_norm" if c.plamo2 => vec![ne],
        "attn_output_norm.weight"
        | "attn_output_norm.bias"
        | "layer_output_norm.weight"
        | "layer_output_norm.bias"
            if c.is_bert_encoder() =>
        {
            vec![ne]
        }
        "attn_norm_2.weight" | "attn_norm_2.bias" if c.jina_bert_v2 => vec![ne],
        "attn_norm_2.weight" if c.eagle3 => vec![ne],
        "nextn.pre_projection.weight" if l == 0 && c.gemma4_assistant => {
            vec![2 * c.n_embd_out, ne]
        }
        "rope_freqs.weight"
            if c.eagle3 || c.dflash || (c.gemma4_assistant && !c.is_swa_layer(l)) =>
        {
            vec![if c.eagle3 { c.rope_dim / 2 } else { hd / 2 }]
        }
        "ffn_norm.weight"
            if !c.qwen4exp
                && !c.nemotron_h
                && !c.falcon_h1
                && !c.cohere2
                && !c.is_bert_encoder() =>
        {
            vec![ne]
        }
        "ffn_norm" if c.falcon_h1 => vec![ne],
        "attn_res_score.weight" | "ffn_res_score.weight"
            if c.attn_res_block_size > 0 || c.zonos3 =>
        {
            vec![ne]
        }
        // qwen4exp hyper-connections: two mixers per layer (pre-attn, pre-MoE).
        "hc_attn_norm.weight" | "hc_ffn_norm.weight" if c.qwen4exp => vec![ne, c.hc_mult],
        "hc_attn_down.weight" | "hc_ffn_down.weight" if c.qwen4exp => {
            vec![c.hc_mult * ne, c.hc_low_rank]
        }
        "hc_attn_up.weight" | "hc_ffn_up.weight" if c.qwen4exp => {
            vec![c.hc_low_rank, c.hc_mult * ne]
        }
        "hc_attn_inject.weight" | "hc_ffn_inject.weight" if c.qwen4exp => {
            vec![c.hc_mult * ne, c.hc_mult]
        }
        // qwen4exp QSA and minimax-m3 MSA indexers on sparse attention layers.
        "indexer.q_proj.weight" if attn && (c.qwen4exp || c.is_msa_layer(l)) => {
            vec![ne, c.indexer_n_head * c.indexer_head_size]
        }
        "indexer.k_proj.weight" if attn && (c.qwen4exp || c.is_msa_layer(l)) => {
            vec![ne, c.indexer_head_size]
        }
        "indexer.q_norm.weight" | "indexer.k_norm.weight"
            if attn && (c.qwen4exp || c.is_msa_layer(l)) =>
        {
            vec![c.indexer_head_size]
        }
        // qwen4exp PLE n-gram hash module (on its single linear-attention layer).
        "ple_key.weight" if ple_layer => vec![ne, c.hc_mult * ne],
        "ple_value.weight" if ple_layer => vec![ne, ne],
        "ple_norm_key.weight" | "ple_norm_query.weight" | "ple_norm_conv.weight" if ple_layer => {
            vec![ne, c.hc_mult]
        }
        "ple_conv1d.weight" if ple_layer => {
            let ple = c.qwen4_ple.as_ref()?;
            vec![ple.conv_kernel, c.hc_mult * ne]
        }
        // qwen35 packs a per-head sigmoid output gate beside each query head (`attn_out_gate`).
        "attn_q.weight" if attn => vec![
            if c.eagle3 { 2 * ne } else { ne },
            qrow * if c.attn_out_gate { 2 } else { 1 },
        ],
        "attn_qkv.weight" if attn => vec![ne, qrow + 2 * kvrow],
        // Covers a KV-sharing layer's `attn_k`/`attn_v` too when the file ships them
        // (`gemma4.cpp` checks present shared-layer tensors against the same dimensions).
        "attn_k.weight" | "attn_v.weight" if attn => {
            vec![if c.eagle3 { 2 * ne } else { ne }, kvrow]
        }
        "attn_qkv.bias" if attn => vec![qrow + 2 * kvrow],
        "attn_q.bias" if attn => vec![qrow],
        "attn_k.bias" | "attn_v.bias" if attn => vec![kvrow],
        "attn_q_norm.weight" if attn => {
            if c.plamo2 || c.zonos3 {
                vec![hd, nh]
            } else {
                vec![if c.full_proj_qk_norm { qrow } else { hd }]
            }
        }
        "attn_k_norm.weight" if attn && !c.zonos3 => {
            if c.plamo2 {
                vec![hd, nkv]
            } else {
                vec![if c.full_proj_qk_norm { kvrow } else { hd }]
            }
        }
        "attn_q_norm.bias" if attn && c.jina_bert_v2 => vec![qrow],
        "attn_k_norm.bias" if attn && c.jina_bert_v2 => vec![kvrow],
        "attn_output.weight" if attn => vec![qrow, ne],
        "attn_output.bias"
            if attn
                && (c.attn_output_bias
                    || c.paddleocr
                    || c.nemotron_h
                    || c.granite_hybrid
                    || c.apertus
                    || c.is_bert_encoder()
                    || c.llama_embed
                    || c.llada) =>
        {
            vec![ne]
        }
        "attn_sinks.weight"
            if (attn && (c.gpt_oss || c.mimo2 || c.dflash)) || c.is_hy_v4_core() =>
        {
            vec![nh]
        }
        "attn_gate.weight" if c.is_hy_v4_core() || (mla && c.kimi_k3) => {
            vec![ne, nh * c.v_head_dim]
        }
        "attn_gate.weight" if mla && (c.bailingmoe3 || c.dots3note) => vec![ne, nh],
        "hc_attn_fn.weight" | "hc_ffn_fn.weight" if c.is_hy_v4_core() => {
            vec![c.hc_mult * ne, 2 * c.hc_mult]
        }
        "hc_attn_base.weight" | "hc_ffn_base.weight" if c.is_hy_v4_core() => vec![2 * c.hc_mult],
        "hc_attn_scale.weight" | "hc_ffn_scale.weight" if c.is_hy_v4_core() => vec![2],
        "hc_attn_fn.weight" | "hc_ffn_fn.weight" if c.glm5_next => {
            vec![c.hc_mult * ne, (2 + c.hc_mult) * c.hc_mult]
        }
        "hc_attn_base.weight" | "hc_ffn_base.weight" if c.glm5_next => {
            vec![(2 + c.hc_mult) * c.hc_mult]
        }
        "hc_attn_scale.weight" | "hc_ffn_scale.weight" if c.glm5_next => vec![3],
        "attn_sub_norm.weight" if attn => vec![qrow],
        // LFM3's, step35's, and zonos3's per-head output gate: one logit per head (`Op::HeadGate`).
        "attn_gate.weight" if attn && (c.lfm3 || c.step35 || c.zonos3) => vec![ne, nh],
        // MiniCPM5-MoE and AFMoE elementwise attention output gate: one logit per Q lane.
        "attn_gate.weight" if attn && (c.minicpm5_moe || c.afmoe) => vec![ne, qrow],
        // qwen35 / qwen4exp / qwen3next gated-DeltaNet linear-attention mixer.
        "attn_qkv.weight" if delta => vec![ne, c.q35_conv_channels()],
        "attn_gate.weight" if delta => vec![ne, c.ssm_d_inner],
        "ssm_in.weight" if delta && c.qwen3next => {
            vec![
                ne,
                2 * c.q35_num_k_heads() * c.q35_head_k_dim() + 2 * c.ssm_d_inner,
            ]
        }
        "ssm_conv1d.weight" if delta => vec![c.ssm_d_conv, c.q35_conv_channels()],
        "ssm_alpha.weight" | "ssm_beta.weight" if delta && !c.qwen3next => {
            vec![ne, c.q35_num_v_heads()]
        }
        "ssm_ba.weight" if delta && c.qwen3next => vec![ne, 2 * c.q35_num_v_heads()],
        "ssm_a" | "ssm_dt.bias" if delta => vec![c.q35_num_v_heads()],
        "ssm_norm.weight" if delta => vec![c.q35_head_v_dim()],
        "ssm_out.weight" if delta => vec![c.ssm_d_inner, ne],
        // Kimi-Linear KDA recurrent mixer.
        "attn_qkv.weight" if kda => vec![ne, 3 * c.n_head * c.kda_head_dim],
        "attn_q.weight" | "attn_k.weight" | "attn_v.weight" if kda => {
            vec![ne, c.n_head * c.kda_head_dim]
        }
        "ssm_conv1d_q.weight" | "ssm_conv1d_k.weight" | "ssm_conv1d_v.weight" if kda => {
            vec![c.ssm_d_conv, 1, c.n_head * c.kda_head_dim]
        }
        "ssm_f_a.weight" if kda => {
            vec![
                ne,
                if c.bailingmoe3 {
                    c.n_head * c.kda_head_dim
                } else {
                    c.kda_head_dim
                },
            ]
        }
        "ssm_f_b.weight" if kda && !c.bailingmoe3 => {
            vec![c.kda_head_dim, c.n_head * c.kda_head_dim]
        }
        "ssm_g_a.weight" if kda && !c.kimi_k3 => {
            vec![
                ne,
                if c.bailingmoe3 {
                    c.n_head * c.kda_head_dim
                } else {
                    c.kda_head_dim
                },
            ]
        }
        "ssm_g_b.weight" if kda && !c.kimi_k3 && !c.bailingmoe3 => {
            vec![c.kda_head_dim, c.n_head * c.kda_head_dim]
        }
        "ssm_g.weight" if kda && c.kimi_k3 => vec![ne, c.n_head * c.kda_head_dim],
        "ssm_beta.weight" if kda => vec![ne, c.n_head],
        "ssm_a" if kda && (c.kimi_k3 || c.glm5_next) => vec![c.n_head],
        "ssm_a" if kda && !c.kimi_k3 && !c.glm5_next => vec![1, c.n_head],
        "ssm_dt.bias" if kda => vec![c.n_head * c.kda_head_dim],
        "ssm_norm.weight" if kda => vec![c.kda_head_dim],
        "attn_output.weight" if kda => vec![c.n_head * c.kda_head_dim, ne],
        // LFM's short convolution: B | C | X in-projection, the per-channel kernel, the output.
        "shortconv.in_proj.weight" if shortconv => vec![ne, 3 * ne],
        "shortconv.conv.weight" if shortconv => vec![c.shortconv_l_cache, ne],
        "shortconv.out_proj.weight" if shortconv => vec![ne, ne],
        // Nemotron-H / Nemotron-3 / Falcon-H1 / Granite Hybrid / PLaMo-2 Mamba-2 mixer.
        "ssm_in.weight" if mamba2 => vec![ne, c.mamba2_in_proj_dim()],
        "ssm_conv1d.weight" if mamba2 => vec![c.ssm_d_conv, c.q35_conv_channels()],
        "ssm_conv1d.bias" if mamba2 && !c.plamo2 => vec![c.q35_conv_channels()],
        "ssm_x.weight" if mamba2 && c.plamo2 => {
            vec![c.ssm_d_inner, c.plamo2_dt_dim() + 2 * c.ssm_d_state]
        }
        "ssm_dt.weight" if mamba2 && c.plamo2 => vec![c.plamo2_dt_dim(), c.ssm_dt_rank],
        "ssm_dt.bias" if mamba2 => vec![c.ssm_dt_rank],
        "ssm_a" | "ssm_d" if mamba2 => vec![1, c.ssm_dt_rank],
        "ssm_dt_norm" if mamba2 && c.plamo2 => vec![c.plamo2_dt_dim()],
        "ssm_b_norm" | "ssm_c_norm" if mamba2 && c.plamo2 => vec![c.ssm_d_state],
        "ssm_norm.weight" if mamba2 && !c.plamo2 => {
            vec![c.ssm_d_inner / c.ssm_n_group, c.ssm_n_group]
        }
        "ssm_out.weight" if mamba2 => vec![c.ssm_d_inner, ne],
        "ffn_gate.weight"
            if dense_ffn
                && !c.nemotron_h
                && !c.plamo2
                && !c.apertus
                && !c.nomic_bert_moe
                && !c.modern_bert
                && !c.jina_bert_v3
                && !c.pockettts
                && !c.kokoro =>
        {
            vec![ne, nff]
        }
        "ffn_up.weight" if dense_ffn => vec![
            ne,
            if c.plamo2 || c.modern_bert {
                2 * nff
            } else {
                nff
            },
        ],
        "ffn_down.weight" if dense_ffn => vec![nff, ne],
        "ffn_gate.bias"
            if dense_ffn && (c.falcon_h1 || c.granite_hybrid || c.llama_embed || c.llada) =>
        {
            vec![nff]
        }
        "ffn_up.bias"
            if dense_ffn
                && (c.nemotron_h
                    || c.falcon_h1
                    || c.granite_hybrid
                    || c.is_bert_encoder()
                    || c.llama_embed
                    || c.llada) =>
        {
            vec![nff]
        }
        "ffn_down.bias"
            if dense_ffn
                && (c.nemotron_h
                    || c.falcon_h1
                    || c.granite_hybrid
                    || c.is_bert_encoder()
                    || c.llama_embed
                    || c.llada) =>
        {
            vec![ne]
        }
        "ffn_sub_norm.weight" if dense_ffn && !c.nemotron_h => vec![nff],
        // Dual-FFN (gemma4 MoE / DiffusionGemma): dense GeGLU branch (`dense_ffn` above) in
        // parallel with a fused-gate-up routed-expert bank, router input scale, per-expert down
        // scale, and branch norms.
        "post_ffw_norm_1.weight"
        | "pre_ffw_norm_2.weight"
        | "post_ffw_norm_2.weight"
        | "ffn_gate_inp.scale"
            if dual_moe =>
        {
            vec![ne]
        }
        "ffn_gate_inp.weight"
        | "ffn_gate_up_exps.weight"
        | "ffn_down_exps.weight"
        | "ffn_down_exps.scale"
            if dual_moe =>
        {
            let mc = c.moe?;
            match role {
                "ffn_gate_inp.weight" => vec![ne, mc.n_expert],
                "ffn_gate_up_exps.weight" => vec![ne, 2 * mc.n_ff_exp, mc.n_expert],
                "ffn_down_exps.weight" => vec![mc.n_ff_exp, ne, mc.n_expert],
                _ => vec![mc.n_expert],
            }
        }
        "ffn_gate_inp.weight"
        | "ffn_up_exps.weight"
        | "ffn_down_exps.weight"
        | "exp_probs_b.bias"
            if moe_layer =>
        {
            let mc = c.moe?;
            let moe_ne = c.moe_n_embd();
            match role {
                "ffn_gate_inp.weight" => vec![ne, mc.n_expert],
                "ffn_down_exps.weight" => vec![mc.n_ff_exp, moe_ne, mc.n_expert],
                "exp_probs_b.bias" => vec![mc.n_expert],
                _ => vec![moe_ne, mc.n_ff_exp, mc.n_expert],
            }
        }
        "ffn_gate_exps.weight" if moe_layer && !c.nemotron_h && !c.nomic_bert_moe => {
            let mc = c.moe?;
            vec![c.moe_n_embd(), mc.n_ff_exp, mc.n_expert]
        }
        "ffn_routed_down.weight" if moe_layer && c.kimi_k3 && c.moe_latent_size > 0 => {
            vec![ne, c.moe_latent_size]
        }
        "ffn_routed_up.weight" if moe_layer && c.kimi_k3 && c.moe_latent_size > 0 => {
            vec![c.moe_latent_size, ne]
        }
        "ffn_routed_norm.weight" if moe_layer && c.kimi_k3 && c.moe_latent_size > 0 => {
            vec![c.moe_latent_size]
        }
        "ffn_latent_down.weight"
            if moe_layer && (c.nemotron_h || c.zonos3) && c.moe_latent_size > 0 =>
        {
            vec![ne, c.moe_latent_size]
        }
        "ffn_latent_up.weight"
            if moe_layer && (c.nemotron_h || c.zonos3) && c.moe_latent_size > 0 =>
        {
            vec![c.moe_latent_size, ne]
        }
        "ffn_routed_down.weight" if moe_layer && c.hy_v4_flash && c.expert_latent_length > 0 => {
            vec![ne, c.expert_latent_length]
        }
        "ffn_routed_up.weight" if moe_layer && c.hy_v4_flash && c.expert_latent_length > 0 => {
            vec![c.expert_latent_length, ne]
        }
        "exp_probs_b" if moe_layer && c.hy_v3 => vec![c.moe?.n_expert],
        "ffn_gate_inp.bias" if moe_layer && c.gpt_oss => vec![c.moe?.n_expert],
        "ffn_gate_exps.bias" | "ffn_up_exps.bias" if moe_layer && c.gpt_oss => {
            let mc = c.moe?;
            vec![mc.n_ff_exp, mc.n_expert]
        }
        "ffn_down_exps.bias" if moe_layer && c.gpt_oss => vec![ne, c.moe?.n_expert],
        "ffn_gate_up_exps.weight" if moe_layer && c.is_fused_exps_layer(l) => {
            let mc = c.moe?;
            vec![ne, 2 * mc.n_ff_exp, mc.n_expert]
        }
        "ffn_gate_inp_shexp.weight" if moe_layer && !c.nemotron_h => vec![ne],
        "ffn_gate_shexp.weight" if moe_layer && !c.nemotron_h => vec![ne, c.shexp_ff],
        "ffn_up_shexp.weight" if moe_layer => vec![ne, c.shexp_ff],
        "ffn_down_shexp.weight" if moe_layer => vec![c.shexp_ff, ne],
        // gemma4 E2B / E4B per-layer input-embedding application weights.
        "inp_gate.weight" if c.n_embd_per_layer > 0 => vec![ne, c.n_embd_per_layer],
        "proj.weight" if c.n_embd_per_layer > 0 => vec![c.n_embd_per_layer, ne],
        "post_norm.weight" if c.n_embd_per_layer > 0 => vec![ne],
        // Gemma 3n AltUp + LAUREL per-layer tensors.
        "altup_correct_coef.weight" if c.gemma3n => vec![c.hc_mult, c.hc_mult],
        "altup_correct_scale.weight" | "altup_router_norm.weight" | "laurel_post_norm.weight"
            if c.gemma3n =>
        {
            vec![ne]
        }
        "altup_predict_coef.weight" if c.gemma3n => vec![c.hc_mult, c.hc_mult * c.hc_mult],
        "altup_router.weight" if c.gemma3n => vec![ne, c.hc_mult],
        "laurel_l.weight" if c.gemma3n => vec![ne, c.laurel_rank],
        "laurel_r.weight" if c.gemma3n => vec![c.laurel_rank, ne],
        // gemma4 / DiffusionGemma / DFlash / Gemma 4 Assistant per-layer scalar output multiplier(s).
        "layer_output_scale.weight"
            if c.gemma4 || c.diffusion_gemma || c.dflash || c.gemma4_assistant =>
        {
            vec![1]
        }
        "enc_layer_output_scale.weight" if c.diffusion_gemma => vec![1],
        // DeepSeek MLA's query LoRA, joint KV down-projection, head-major absorbed K/V banks,
        // output projection, and (on V3.2 / GLM-DSA / Mistral Large 4) the lightning-indexer
        // tensors.
        "attn_q_a.weight" if mla => vec![ne, c.q_lora_rank],
        "attn_q_a_norm.weight" if mla => vec![c.q_lora_rank],
        "attn_q_b.weight" if mla => vec![c.q_lora_rank, nh * mla_q_head_dim(c, l)],
        "attn_q.weight" if mla => vec![ne, nh * mla_q_head_dim(c, l)],
        "attn_kv_a_mqa.weight" if mla => {
            let rope = if c.is_nope_layer(l) { 0 } else { c.qk_rope_dim };
            vec![ne, c.layer_kv_lora_rank(l) + rope]
        }
        "attn_kv_a_norm.weight" if mla => vec![c.layer_kv_lora_rank(l)],
        "attn_k_norm.weight" if mla && c.dots3note => vec![c.qk_rope_dim],
        "attn_k_b.weight" if mla => {
            let nope = if c.is_nope_layer(l) {
                c.key_length
            } else {
                c.layer_head_k_mla(l)
            };
            vec![nope, c.layer_kv_lora_rank(l), nh]
        }
        "attn_v_b.weight" if mla => vec![c.layer_kv_lora_rank(l), c.layer_v_head_dim(l), nh],
        "attn_output.weight" if mla => vec![nh * c.layer_v_head_dim(l), ne],
        "attn_ssmax.weight" | "attn_ssmax.bias" if mla && c.mistral_large4 => vec![nh],
        "indexer.q_norm.weight" | "indexer.q_norm.bias"
            if mla && c.mistral_large4 && c.has_full_indexer(l) =>
        {
            vec![ne]
        }
        "indexer.k_norm.weight" if c.hy_v4_flash && c.has_full_indexer(l) => {
            vec![c.indexer_head_size]
        }
        "indexer_compressor_value.weight" | "indexer_compressor_gate.weight"
            if c.hy_v4_flash && c.has_full_indexer(l) =>
        {
            vec![c.indexer_head_size, c.indexer_head_size]
        }
        "indexer_compressor_ape.weight" if c.hy_v4_flash && c.has_full_indexer(l) => {
            vec![c.indexer_head_size, c.indexer_kpool]
        }
        "indexer_compressor_norm.weight" if c.hy_v4_flash && c.has_full_indexer(l) => {
            vec![c.indexer_head_size]
        }
        "indexer.k_norm.weight" | "indexer.k_norm.bias"
            if !c.hy_v4_flash && mla && c.has_full_indexer(l) =>
        {
            vec![c.indexer_head_size]
        }
        "indexer.proj.weight" if mla && c.has_full_indexer(l) => vec![ne, c.indexer_n_head],
        "indexer.attn_k.weight" if mla && c.has_full_indexer(l) => vec![ne, c.indexer_head_size],
        "indexer.attn_q_b.weight" if mla && c.has_full_indexer(l) => {
            let in_f = if c.mistral_large4 { ne } else { c.q_lora_rank };
            vec![in_f, c.indexer_n_head * c.indexer_head_size]
        }
        "indexer.ssmax.weight" | "indexer.ssmax.bias"
            if mla && c.mistral_large4 && c.has_full_indexer(l) =>
        {
            vec![c.indexer_n_head]
        }
        "engram_pre_gamma.weight"
            if c.hy_v4_flash
                && c.dsv41_engram
                    .as_ref()
                    .and_then(|e| e.engram_index(l))
                    .is_some() =>
        {
            vec![ne]
        }
        "indexer_compressor_gate.weight" if mla && c.glm5_next && c.has_full_indexer(l) => {
            vec![ne, c.indexer_head_size]
        }
        "indexer_compressor_ape.weight" if mla && c.glm5_next && c.has_full_indexer(l) => {
            vec![c.indexer_head_size, c.indexer_kpool]
        }
        _ if c.deepseek41 => return dsv41_weight_shape(c, l, role),
        _ if c.deepseek4 => return dsv4_weight_shape(c, l, role),
        _ => return None,
    };
    Some(shape)
}

/// The qwen35 / qwen35moe MTP head block (`blk.{n_layer}.*`): a full-attention layer plus the
/// `nextn.*` bridge tensors (`qwen35.cpp` / `qwen35moe.cpp::load_block_mtp`).
fn qwen35_mtp_weight_shape(c: &Config, role: &str) -> Option<Vec<usize>> {
    let (ne, hd) = (c.n_embd, c.head_dim);
    let (qrow, kvrow) = (c.n_head * hd, c.n_kv * hd);
    let shape = match role {
        "attn_norm.weight"
        | "post_attention_norm.weight"
        | "nextn.enorm.weight"
        | "nextn.hnorm.weight"
        | "nextn.shared_head_norm.weight" => vec![ne],
        "attn_q.weight" => vec![ne, qrow * 2],
        "attn_k.weight" | "attn_v.weight" => vec![ne, kvrow],
        "attn_q_norm.weight" | "attn_k_norm.weight" => vec![hd],
        "attn_output.weight" => vec![qrow, ne],
        "nextn.eh_proj.weight" => vec![2 * ne, ne],
        "nextn.embed_tokens.weight" | "nextn.shared_head_head.weight" => vec![ne, c.vocab],
        "ffn_gate.weight" | "ffn_up.weight" if c.moe.is_none() => vec![ne, c.n_ff],
        "ffn_down.weight" if c.moe.is_none() => vec![c.n_ff, ne],
        "ffn_gate_inp.weight"
        | "ffn_gate_exps.weight"
        | "ffn_up_exps.weight"
        | "ffn_down_exps.weight"
            if c.moe.is_some() =>
        {
            let mc = c.moe?;
            match role {
                "ffn_gate_inp.weight" => vec![ne, mc.n_expert],
                "ffn_down_exps.weight" => vec![mc.n_ff_exp, ne, mc.n_expert],
                _ => vec![ne, mc.n_ff_exp, mc.n_expert],
            }
        }
        "ffn_gate_inp_shexp.weight" if c.moe.is_some() => vec![ne],
        "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" if c.moe.is_some() => vec![ne, c.shexp_ff],
        "ffn_down_shexp.weight" if c.moe.is_some() => vec![c.shexp_ff, ne],
        _ => return None,
    };
    Some(shape)
}

/// The DeepSeek V4.1 mixer, shared compressor/indexer, Engram PLE, and hyper-connection
/// tensors of layer `l`.
fn dsv41_weight_shape(c: &Config, l: usize, role: &str) -> Option<Vec<usize>> {
    let (ne, hd, nh) = (c.n_embd, c.head_dim, c.n_head);
    let hc_mix = (2 + c.hc_mult) * c.hc_mult;
    let ratio = c.layer_compress_ratio(l);
    let (ixh, ixd) = (c.indexer_n_head, c.indexer_head_size);
    let is_kv_src = c.dsv41_kv_src.get(l).copied().flatten() == Some(l);
    let is_topk_src = c.dsv41_topk_src.get(l).copied().flatten() == Some(l);
    let has_engram = c
        .dsv41_engram
        .as_ref()
        .and_then(|e| e.engram_index(l))
        .is_some();
    let shape = match role {
        "attn_sinks.weight" => vec![nh],
        "attn_q_a.weight" => vec![ne, c.q_lora_rank],
        "attn_q_a_norm.weight" => vec![c.q_lora_rank],
        "attn_q_b.weight" => vec![c.q_lora_rank, nh * hd],
        "attn_kv.weight" => vec![ne, hd],
        "attn_kv_a_norm.weight" => vec![hd],
        "attn_output_a.weight" => {
            let rows = (nh * hd).checked_div(c.o_group_count)?;
            vec![rows, c.o_lora_rank * c.o_group_count]
        }
        "attn_output_b.weight" => vec![c.o_group_count * c.o_lora_rank, ne],
        "hc_attn_fn.weight" | "hc_ffn_fn.weight" => vec![c.hc_mult * ne, hc_mix],
        "hc_attn_base.weight" | "hc_ffn_base.weight" => vec![hc_mix],
        "hc_attn_scale.weight" | "hc_ffn_scale.weight" => vec![3],
        "attn_compressor_kv.weight" if is_kv_src => vec![ne, hd],
        "attn_compressor_norm.weight" if is_kv_src => vec![hd],
        "attn_compressor_gate.weight" if is_kv_src && ratio > 1 => vec![ne, hd],
        "indexer.attn_k.weight" if is_kv_src => vec![hd, ixd],
        "indexer.k_norm.weight" if is_kv_src => vec![ixd],
        "indexer.attn_q_b.weight" if is_topk_src => vec![c.q_lora_rank, ixh * ixd],
        "indexer.proj.weight" if is_topk_src => vec![ne, ixh],
        "engram_kv.weight" if has_engram => {
            let engram = c.dsv41_engram.as_ref()?;
            vec![engram.row_width(), ne * (c.hc_mult + 1)]
        }
        "engram_gate.weight" if has_engram => vec![ne, c.hc_mult],
        "exp_probs_b_vl.bias" if c.is_moe_layer(l) => vec![c.moe?.n_expert],
        _ => return None,
    };
    Some(shape)
}

/// The DeepSeek V4 mixer, compressor, indexer, hash-routing and hyper-connection tensors of layer
/// `l`.
fn dsv4_weight_shape(c: &Config, l: usize, role: &str) -> Option<Vec<usize>> {
    let (ne, hd, nh) = (c.n_embd, c.head_dim, c.n_head);
    let hc_mix = (2 + c.hc_mult) * c.hc_mult;
    let ratio = c.layer_compress_ratio(l);
    // The CSA (ratio-4) compressor writes two overlapping windows per block, so its projections
    // are twice as wide as the HCA (ratio-128) one's.
    let coff = if ratio == 4 { 2 } else { 1 };
    let (ixh, ixd) = (c.indexer_n_head, c.indexer_head_size);
    let shape = match role {
        "attn_sinks.weight" => vec![nh],
        "attn_q_a.weight" => vec![ne, c.q_lora_rank],
        "attn_q_a_norm.weight" => vec![c.q_lora_rank],
        "attn_q_b.weight" => vec![c.q_lora_rank, nh * hd],
        "attn_kv.weight" => vec![ne, hd],
        "attn_kv_a_norm.weight" => vec![hd],
        // Each of the `o_group_count` groups projects its own `n_head * head_dim / o_group_count`
        // slice of the concatenated heads down to `o_lora_rank`. A count that does not divide the
        // heads has no such slice; `generate_dense_backend` refuses that by name.
        "attn_output_a.weight" => {
            let rows = (nh * hd).checked_div(c.o_group_count)?;
            vec![rows, c.o_lora_rank * c.o_group_count]
        }
        "attn_output_b.weight" => vec![c.o_group_count * c.o_lora_rank, ne],
        "hc_attn_fn.weight" | "hc_ffn_fn.weight" => vec![c.hc_mult * ne, hc_mix],
        "hc_attn_base.weight" | "hc_ffn_base.weight" => vec![hc_mix],
        // One scale each for the `pre`, `post` and `comb` mixes.
        "hc_attn_scale.weight" | "hc_ffn_scale.weight" => vec![3],
        "attn_compressor_kv.weight" | "attn_compressor_gate.weight" if ratio != 0 => {
            vec![ne, coff * hd]
        }
        "attn_compressor_ape.weight" if ratio != 0 => vec![coff * hd, ratio],
        "attn_compressor_norm.weight" if ratio != 0 => vec![hd],
        "indexer.proj.weight" if ratio == 4 => vec![ne, ixh],
        "indexer.attn_q_b.weight" if ratio == 4 => vec![c.q_lora_rank, ixh * ixd],
        "indexer_compressor_kv.weight" | "indexer_compressor_gate.weight" if ratio == 4 => {
            vec![ne, coff * ixd]
        }
        "indexer_compressor_ape.weight" if ratio == 4 => vec![coff * ixd, ratio],
        "indexer_compressor_norm.weight" if ratio == 4 => vec![ixd],
        "ffn_gate_tid2eid.weight" if c.is_hash_moe_layer(l) && c.is_moe_layer(l) => {
            vec![c.moe?.n_used, c.vocab]
        }
        _ => return None,
    };
    Some(shape)
}

/// One MLA query head: the no-RoPE part plus the RoPE part.
fn mla_q_head_dim(c: &Config, l: usize) -> usize {
    c.layer_head_k_mla(l) + c.qk_rope_dim
}

/// Refuse `name` when its GGUF `shape` differs from [`expected_weight_shape`]. Trailing unit dims
/// are ignored on both sides, as GGML does: `[n]` and `[n, 1]` are the same tensor.
///
/// V4's `attn_output_a` is compared with its dims past the first folded into one: llama.cpp loads
/// it as `[rows, o_lora_rank, o_group_count]` from a file that may store either that or the 2-D
/// `[rows, o_lora_rank * o_group_count]` (`TENSOR_ALLOW_RESHAPE`), and the two are the same bytes.
/// The row width is still checked exactly, since that is what the grouped projection strides by.
pub fn check_weight_shape(c: &Config, name: &str, shape: &[usize]) -> AResult<()> {
    let Some(want) = expected_weight_shape(c, name) else {
        return Ok(());
    };
    let trim = |s: &[usize]| -> Vec<usize> {
        let keep = s.iter().rposition(|&d| d != 1).map_or(0, |i| i + 1);
        s[..keep].to_vec()
    };
    if let Some((ple_hd, ple_min_rows)) = c
        .qwen4_ple
        .as_ref()
        .map(|p| (p.head_dim, p.min_rows()))
        .or_else(|| c.dsv41_engram.as_ref().map(|e| (e.head_dim, e.min_rows())))
        && name == "per_layer_token_embd.weight"
    {
        let trimmed = trim(shape);
        let &[width, rows] = trimmed.as_slice() else {
            return Err(anyhow!(
                "weight {name} has shape {shape:?}, but this model's metadata implies {want:?}"
            ));
        };
        if width != ple_hd || rows < ple_min_rows {
            return Err(anyhow!(
                "weight {name} has shape {shape:?}, but this model's metadata implies \
                 [{ple_hd}, >={ple_min_rows}]"
            ));
        }
        return Ok(());
    }
    let is_q4_hc_norm = c.qwen4exp
        && (name == "output_hc_norm.weight"
            || name.ends_with(".hc_attn_norm.weight")
            || name.ends_with(".hc_ffn_norm.weight")
            || name.ends_with(".ple_norm_key.weight")
            || name.ends_with(".ple_norm_query.weight")
            || name.ends_with(".ple_norm_conv.weight"));
    if is_q4_hc_norm && trim(shape) == [c.n_embd * c.hc_mult] {
        return Ok(());
    }
    if (c.nemotron_h || c.falcon_h1 || c.granite_hybrid || c.plamo2)
        && (name.ends_with(".ssm_a") || name.ends_with(".ssm_d"))
    {
        let t = trim(shape);
        if t == [c.ssm_dt_rank] || t == [1, c.ssm_dt_rank] {
            return Ok(());
        }
    }
    if c.jina_bert_v2
        && let Some(l) = name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .and_then(|(l, _)| l.parse::<usize>().ok())
    {
        let nff_l = c.layer_n_ff(l);
        if name.ends_with(".ffn_up.weight") && trim(shape) == [c.n_embd, 2 * nff_l] {
            return Ok(());
        }
        if name.ends_with(".ffn_up.bias") && trim(shape) == [2 * nff_l] {
            return Ok(());
        }
    }
    if (c.nemotron_h || c.falcon_h1 || c.granite_hybrid)
        && name.ends_with(".ssm_norm.weight")
        && trim(shape) == [c.ssm_d_inner]
    {
        return Ok(());
    }
    let folded;
    let got = match shape {
        [rows, rest @ ..] if c.deepseek4 && name.ends_with(".attn_output_a.weight") => {
            folded = [*rows, rest.iter().product()];
            &folded[..]
        }
        [k, 1, cols] if c.qwen4exp && name.ends_with(".ple_conv1d.weight") => {
            folded = [*k, *cols];
            &folded[..]
        }
        _ => shape,
    };
    if trim(got) != trim(&want) {
        return Err(anyhow!(
            "weight {name} has shape {shape:?}, but this model's metadata implies {want:?}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{check_weight_shape, expected_weight_shape};
    use crate::{Config, MoeConfig};
    use infr_core::graph::MoeGating;

    fn moe(n_expert: usize, n_used: usize, n_ff_exp: usize) -> MoeConfig {
        MoeConfig {
            n_expert,
            n_used,
            n_ff_exp,
            scale: 1.0,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        }
    }

    /// Verify `name` has rule `want`, accepts `want` and `[want..., 1]`, and refuses every
    /// single-axis off-by-one growth as well as a transpose of distinct leading axes.
    fn assert_checked(c: &Config, name: &str, want: &[usize]) {
        assert_eq!(
            expected_weight_shape(c, name).as_deref(),
            Some(want),
            "{name}: unexpected rule"
        );
        check_weight_shape(c, name, want)
            .unwrap_or_else(|e| panic!("{name}: valid shape {want:?} refused: {e}"));
        let mut with_unit = want.to_vec();
        with_unit.push(1);
        check_weight_shape(c, name, &with_unit)
            .unwrap_or_else(|e| panic!("{name}: trailing unit dim {with_unit:?} refused: {e}"));
        for axis in 0..want.len() {
            let mut bad = want.to_vec();
            bad[axis] += 1;
            let err = check_weight_shape(c, name, &bad)
                .expect_err(&format!("{name}: bad shape {bad:?} was accepted"))
                .to_string();
            assert!(
                err.contains(&format!("weight {name} has shape"))
                    && err.contains("metadata implies"),
                "{name}: unexpected error: {err}"
            );
        }
        if want.len() >= 2 && want[0] != want[1] {
            let mut swapped = want.to_vec();
            swapped.swap(0, 1);
            let err = check_weight_shape(c, name, &swapped)
                .expect_err(&format!("{name}: swapped shape {swapped:?} was accepted"))
                .to_string();
            assert!(
                err.contains(&format!("weight {name} has shape")),
                "{name}: unexpected error: {err}"
            );
        }
    }

    #[test]
    fn qwen35_deltanet_shapes_are_checked() {
        let cfg = Config {
            qwen35: true,
            attn_out_gate: true,
            n_layer: 2,
            full_attn_interval: 2,
            n_embd: 64,
            n_ff: 128,
            n_head: 4,
            n_kv: 2,
            head_dim: 16,
            ssm_d_conv: 4,
            ssm_d_state: 8,
            ssm_d_inner: 48,
            ssm_n_group: 2,
            ssm_dt_rank: 6,
            vocab: 32,
            ..Config::default()
        };
        let cc = cfg.q35_conv_channels(); // 48 + 2 * 2 * 8 = 80
        let head_v = cfg.q35_head_v_dim(); // 48 / 6 = 8
        assert_eq!((cc, head_v), (80, 8));
        // Layer 0 is DeltaNet; every DeltaNet tensor is checked.
        assert_checked(&cfg, "blk.0.attn_qkv.weight", &[64, 80]);
        assert_checked(&cfg, "blk.0.attn_gate.weight", &[64, 48]);
        assert_checked(&cfg, "blk.0.ssm_conv1d.weight", &[4, 80]);
        assert_checked(&cfg, "blk.0.ssm_alpha.weight", &[64, 6]);
        assert_checked(&cfg, "blk.0.ssm_beta.weight", &[64, 6]);
        assert_checked(&cfg, "blk.0.ssm_a", &[6]);
        assert_checked(&cfg, "blk.0.ssm_dt.bias", &[6]);
        assert_checked(&cfg, "blk.0.ssm_norm.weight", &[8]);
        assert_checked(&cfg, "blk.0.ssm_out.weight", &[48, 64]);
        // Layer 1 is full attention: DeltaNet-only names do not apply there.
        assert_eq!(expected_weight_shape(&cfg, "blk.1.ssm_conv1d.weight"), None);
        assert_eq!(expected_weight_shape(&cfg, "blk.1.attn_gate.weight"), None);
        assert_checked(&cfg, "blk.1.attn_q.weight", &[64, 4 * 16 * 2]);
    }

    #[test]
    fn dual_moe_and_diffusion_self_cond_shapes_are_checked() {
        let cfg = Config {
            gemma4: true,
            diffusion_gemma: true,
            n_layer: 2,
            n_embd: 64,
            n_ff: 96,
            n_head: 4,
            n_kv: 2,
            head_dim: 16,
            n_kv_swa: 2,
            head_dim_swa: 16,
            n_layer_kv_from_start: 2,
            vocab: 128,
            moe: Some(moe(16, 4, 32)),
            ..Config::default()
        };
        assert_checked(&cfg, "self_cond_pre_norm.weight", &[64]);
        assert_checked(&cfg, "self_cond_gate.weight", &[64, 96]);
        assert_checked(&cfg, "self_cond_up.weight", &[64, 96]);
        assert_checked(&cfg, "self_cond_down.weight", &[96, 64]);
        assert_checked(&cfg, "blk.0.ffn_gate.weight", &[64, 96]);
        assert_checked(&cfg, "blk.0.ffn_up.weight", &[64, 96]);
        assert_checked(&cfg, "blk.0.ffn_down.weight", &[96, 64]);
        assert_checked(&cfg, "blk.0.post_ffw_norm_1.weight", &[64]);
        assert_checked(&cfg, "blk.0.pre_ffw_norm_2.weight", &[64]);
        assert_checked(&cfg, "blk.0.post_ffw_norm_2.weight", &[64]);
        assert_checked(&cfg, "blk.0.ffn_gate_inp.weight", &[64, 16]);
        assert_checked(&cfg, "blk.0.ffn_gate_inp.scale", &[64]);
        assert_checked(&cfg, "blk.0.ffn_gate_up_exps.weight", &[64, 64, 16]);
        assert_checked(&cfg, "blk.0.ffn_down_exps.weight", &[32, 64, 16]);
        assert_checked(&cfg, "blk.0.ffn_down_exps.scale", &[16]);
        assert_checked(&cfg, "blk.0.layer_output_scale.weight", &[1]);
        assert_checked(&cfg, "blk.0.enc_layer_output_scale.weight", &[1]);
    }

    #[test]
    fn gemma4_per_layer_embd_and_shared_kv_shapes_are_checked() {
        let cfg = Config {
            gemma4: true,
            n_layer: 4,
            n_layer_kv_from_start: 2,
            swa_pattern: 2,
            n_embd: 64,
            n_embd_per_layer: 16,
            n_ff: 128,
            n_head: 4,
            n_kv: 2,
            head_dim: 32,
            n_kv_swa: 4,
            head_dim_swa: 16,
            vocab: 40,
            ..Config::default()
        };
        assert_checked(&cfg, "per_layer_token_embd.weight", &[16 * 4, 40]);
        assert_checked(&cfg, "per_layer_model_proj.weight", &[64, 16 * 4]);
        assert_checked(&cfg, "per_layer_proj_norm.weight", &[16]);
        assert_checked(&cfg, "blk.0.inp_gate.weight", &[64, 16]);
        assert_checked(&cfg, "blk.0.proj.weight", &[16, 64]);
        assert_checked(&cfg, "blk.0.post_norm.weight", &[64]);
        assert_checked(&cfg, "blk.0.layer_output_scale.weight", &[1]);
        // Layer 2 (SWA) and layer 3 (full) share KV; if the file ships `attn_k`/`attn_v`, their
        // shapes are still checked against that layer's SWA/full KV geometry.
        assert!(!cfg.has_own_kv(2) && !cfg.has_own_kv(3));
        assert_checked(&cfg, "blk.2.attn_k.weight", &[64, 4 * 16]);
        assert_checked(&cfg, "blk.2.attn_v.weight", &[64, 4 * 16]);
        assert_checked(&cfg, "blk.3.attn_k.weight", &[64, 2 * 32]);
        assert_checked(&cfg, "blk.3.attn_v.weight", &[64, 2 * 32]);
        // Non-diffusion gemma4 has no `enc_layer_output_scale` or `self_cond_*`.
        assert_eq!(
            expected_weight_shape(&cfg, "blk.0.enc_layer_output_scale.weight"),
            None
        );
        assert_eq!(expected_weight_shape(&cfg, "self_cond_gate.weight"), None);
    }

    #[test]
    fn mla_absorbed_and_deepseek32_indexer_shapes_are_checked() {
        let mut cfg = Config {
            deepseek2: true,
            deepseek32: true,
            n_layer: 2,
            n_embd: 64,
            n_head: 4,
            q_lora_rank: 24,
            kv_lora_rank: 32,
            head_k_mla: 16,
            qk_rope_dim: 8,
            v_head_dim: 20,
            indexer_n_head: 6,
            indexer_head_size: 12,
            vocab: 32,
            ..Config::default()
        };
        assert_checked(&cfg, "blk.0.attn_k_b.weight", &[16, 32, 4]);
        assert_checked(&cfg, "blk.0.attn_v_b.weight", &[32, 20, 4]);
        assert_checked(&cfg, "blk.0.indexer.k_norm.weight", &[12]);
        assert_checked(&cfg, "blk.0.indexer.k_norm.bias", &[12]);
        assert_checked(&cfg, "blk.0.indexer.proj.weight", &[64, 6]);
        assert_checked(&cfg, "blk.0.indexer.attn_k.weight", &[64, 12]);
        assert_checked(&cfg, "blk.0.indexer.attn_q_b.weight", &[24, 6 * 12]);

        // Plain deepseek2 keeps MLA `attn_k_b`/`attn_v_b`, without V3.2 indexer rules.
        cfg.deepseek32 = false;
        assert_checked(&cfg, "blk.0.attn_k_b.weight", &[16, 32, 4]);
        assert_checked(&cfg, "blk.0.attn_v_b.weight", &[32, 20, 4]);
        assert_eq!(
            expected_weight_shape(&cfg, "blk.0.indexer.proj.weight"),
            None
        );
    }

    #[test]
    fn a_fused_expert_bank_shape_is_checked() {
        let cfg = Config {
            n_layer: 2,
            n_embd: 64,
            fused_exps_layers: [1].into(),
            moe: Some(moe(16, 4, 32)),
            ..Config::default()
        };
        assert_checked(&cfg, "blk.1.ffn_gate_up_exps.weight", &[64, 64, 16]);
        assert_eq!(
            expected_weight_shape(&cfg, "blk.0.ffn_gate_up_exps.weight"),
            None
        );

        let hy_cfg = Config {
            hy_v3: true,
            n_layer: 2,
            n_layer_dense_lead: 1,
            n_embd: 64,
            n_ff: 96,
            shexp_ff: 48,
            moe: Some(moe(16, 4, 32)),
            ..Config::default()
        };
        assert_checked(&hy_cfg, "blk.1.exp_probs_b", &[16]);
        assert_eq!(
            expected_weight_shape(&hy_cfg, "blk.0.exp_probs_b"),
            None,
            "dense leading block has no router bias"
        );
    }

    #[test]
    fn deepseek4_tid2eid_shape_is_checked() {
        let cfg = Config {
            deepseek4: true,
            n_layer: 2,
            hash_layer_count: 1,
            n_embd: 64,
            n_head: 4,
            head_dim: 16,
            vocab: 40,
            moe: Some(moe(8, 3, 32)),
            ..Config::default()
        };
        assert_checked(&cfg, "blk.0.ffn_gate_tid2eid.weight", &[3, 40]);
        assert_eq!(
            expected_weight_shape(&cfg, "blk.1.ffn_gate_tid2eid.weight"),
            None
        );
    }

    #[test]
    fn qwen35_mtp_head_shapes_are_checked() {
        let mut cfg = Config {
            qwen35: true,
            attn_out_gate: true,
            n_layer: 2,
            n_layer_nextn: 1,
            full_attn_interval: 4,
            n_embd: 64,
            n_ff: 128,
            n_head: 4,
            n_kv: 2,
            head_dim: 16,
            vocab: 40,
            ..Config::default()
        };
        // MTP head sits at `blk.{n_layer}` = `blk.2`.
        assert_checked(&cfg, "blk.2.attn_norm.weight", &[64]);
        assert_checked(&cfg, "blk.2.attn_q.weight", &[64, 4 * 16 * 2]);
        assert_checked(&cfg, "blk.2.attn_k.weight", &[64, 2 * 16]);
        assert_checked(&cfg, "blk.2.attn_v.weight", &[64, 2 * 16]);
        assert_checked(&cfg, "blk.2.attn_q_norm.weight", &[16]);
        assert_checked(&cfg, "blk.2.attn_k_norm.weight", &[16]);
        assert_checked(&cfg, "blk.2.attn_output.weight", &[4 * 16, 64]);
        assert_checked(&cfg, "blk.2.post_attention_norm.weight", &[64]);
        assert_checked(&cfg, "blk.2.ffn_gate.weight", &[64, 128]);
        assert_checked(&cfg, "blk.2.ffn_up.weight", &[64, 128]);
        assert_checked(&cfg, "blk.2.ffn_down.weight", &[128, 64]);
        assert_checked(&cfg, "blk.2.nextn.eh_proj.weight", &[128, 64]);
        assert_checked(&cfg, "blk.2.nextn.enorm.weight", &[64]);
        assert_checked(&cfg, "blk.2.nextn.hnorm.weight", &[64]);
        assert_checked(&cfg, "blk.2.nextn.embed_tokens.weight", &[64, 40]);
        assert_checked(&cfg, "blk.2.nextn.shared_head_head.weight", &[64, 40]);
        assert_checked(&cfg, "blk.2.nextn.shared_head_norm.weight", &[64]);
        // Past the MTP block: unchecked.
        assert_eq!(expected_weight_shape(&cfg, "blk.3.attn_norm.weight"), None);

        // qwen35moe MTP head uses MoE FFN instead of dense FFN.
        cfg.moe = Some(moe(8, 2, 32));
        cfg.shexp_ff = 48;
        assert_eq!(expected_weight_shape(&cfg, "blk.2.ffn_gate.weight"), None);
        assert_checked(&cfg, "blk.2.ffn_gate_inp.weight", &[64, 8]);
        assert_checked(&cfg, "blk.2.ffn_gate_exps.weight", &[64, 32, 8]);
        assert_checked(&cfg, "blk.2.ffn_up_exps.weight", &[64, 32, 8]);
        assert_checked(&cfg, "blk.2.ffn_down_exps.weight", &[32, 64, 8]);
        assert_checked(&cfg, "blk.2.ffn_gate_inp_shexp.weight", &[64]);
        assert_checked(&cfg, "blk.2.ffn_gate_shexp.weight", &[64, 48]);
        assert_checked(&cfg, "blk.2.ffn_up_shexp.weight", &[64, 48]);
        assert_checked(&cfg, "blk.2.ffn_down_shexp.weight", &[48, 64]);
    }

    #[test]
    fn qwen4exp_shapes_are_checked() {
        let ple = crate::config::Qwen4PleConfig {
            layer: 1,
            ngram_size: 3,
            heads_per_ngram: 2,
            head_count: 4,
            head_dim: 16,
            conv_kernel: 4,
            eos_token_id: 2,
            image_token_id: 2,
            layer_multipliers: vec![1, 2, 3],
            head_offsets: vec![0, 5, 12, 20],
            head_vocab_sizes: vec![5, 7, 8, 11],
        };
        let min_rows = ple.min_rows();
        assert_eq!(min_rows, 31);
        let cfg = Config {
            qwen4exp: true,
            attn_out_gate: true,
            shexp_gated: true,
            n_layer: 4,
            full_attn_interval: 4,
            n_embd: 32,
            n_ff: 48,
            shexp_ff: 48,
            n_head: 4,
            n_kv: 2,
            head_dim: 16,
            ssm_d_conv: 4,
            ssm_d_state: 8,
            ssm_d_inner: 32,
            ssm_n_group: 2,
            ssm_dt_rank: 4,
            hc_mult: 4,
            hc_low_rank: 8,
            indexer_n_head: 2,
            indexer_head_size: 16,
            indexer_top_k: 8,
            indexer_kpool: 2,
            compress_ratios: vec![0, 0, 0, 2],
            fused_exps_layers: [0].into(),
            moe: Some(moe(4, 2, 24)),
            qwen4_ple: Some(ple),
            vocab: 64,
            ..Config::default()
        };

        // Top-level hyper-connection output head and PLE hash table + scale.
        assert_checked(&cfg, "output_hc_norm.weight", &[32, 4]);
        check_weight_shape(&cfg, "output_hc_norm.weight", &[32 * 4]).expect("1D reshaped norm");
        assert_checked(&cfg, "output_hc_down.weight", &[4 * 32, 8]);
        assert_checked(&cfg, "output_hc_up.weight", &[8, 4 * 32]);
        assert_checked(&cfg, "per_layer_token_embd.scale", &[1]);
        check_weight_shape(&cfg, "per_layer_token_embd.weight", &[16, min_rows])
            .expect("exact min_rows table");
        check_weight_shape(&cfg, "per_layer_token_embd.weight", &[16, min_rows + 9])
            .expect("oversized table rows accepted");
        assert!(
            check_weight_shape(&cfg, "per_layer_token_embd.weight", &[16, min_rows - 1]).is_err()
        );
        assert!(check_weight_shape(&cfg, "per_layer_token_embd.weight", &[15, min_rows]).is_err());

        // Plain `output_norm` / `attn_norm` / `ffn_norm` do not apply on qwen4exp.
        assert_eq!(expected_weight_shape(&cfg, "blk.0.attn_norm.weight"), None);
        assert_eq!(expected_weight_shape(&cfg, "blk.0.ffn_norm.weight"), None);

        // Layer 0 (DeltaNet + fused expert bank): HC, DeltaNet, MoE + shared expert, no PLE/QSA.
        assert_checked(&cfg, "blk.0.hc_attn_norm.weight", &[32, 4]);
        check_weight_shape(&cfg, "blk.0.hc_attn_norm.weight", &[32 * 4]).expect("1D HC norm");
        assert_checked(&cfg, "blk.0.hc_attn_down.weight", &[4 * 32, 8]);
        assert_checked(&cfg, "blk.0.hc_attn_up.weight", &[8, 4 * 32]);
        assert_checked(&cfg, "blk.0.hc_attn_inject.weight", &[4 * 32, 4]);
        assert_checked(&cfg, "blk.0.hc_ffn_norm.weight", &[32, 4]);
        assert_checked(&cfg, "blk.0.hc_ffn_down.weight", &[4 * 32, 8]);
        assert_checked(&cfg, "blk.0.hc_ffn_up.weight", &[8, 4 * 32]);
        assert_checked(&cfg, "blk.0.hc_ffn_inject.weight", &[4 * 32, 4]);
        assert_checked(&cfg, "blk.0.attn_qkv.weight", &[32, 64]);
        assert_checked(&cfg, "blk.0.attn_gate.weight", &[32, 32]);
        assert_checked(&cfg, "blk.0.ssm_conv1d.weight", &[4, 64]);
        assert_checked(&cfg, "blk.0.ffn_gate_up_exps.weight", &[32, 48, 4]);
        assert_checked(&cfg, "blk.0.ffn_down_exps.weight", &[24, 32, 4]);
        assert_checked(&cfg, "blk.0.ffn_gate_inp_shexp.weight", &[32]);
        assert_checked(&cfg, "blk.0.ffn_gate_shexp.weight", &[32, 48]);

        // Layer 1 (DeltaNet + PLE + split expert bank).
        assert_checked(&cfg, "blk.1.ple_key.weight", &[32, 4 * 32]);
        assert_checked(&cfg, "blk.1.ple_value.weight", &[32, 32]);
        assert_checked(&cfg, "blk.1.ple_norm_key.weight", &[32, 4]);
        check_weight_shape(&cfg, "blk.1.ple_norm_key.weight", &[32 * 4]).expect("1D PLE norm");
        assert_checked(&cfg, "blk.1.ple_norm_query.weight", &[32, 4]);
        assert_checked(&cfg, "blk.1.ple_norm_conv.weight", &[32, 4]);
        assert_checked(&cfg, "blk.1.ple_conv1d.weight", &[4, 4 * 32]);
        check_weight_shape(&cfg, "blk.1.ple_conv1d.weight", &[4, 1, 4 * 32])
            .expect("3D conv1d spelling");
        assert!(check_weight_shape(&cfg, "blk.1.ple_conv1d.weight", &[4, 2, 4 * 32]).is_err());
        assert_checked(&cfg, "blk.1.ffn_gate_exps.weight", &[32, 24, 4]);
        assert_checked(&cfg, "blk.1.ffn_up_exps.weight", &[32, 24, 4]);
        assert_eq!(
            expected_weight_shape(&cfg, "blk.0.ple_key.weight"),
            None,
            "PLE tensors only belong on the configured PLE layer"
        );

        // Layer 3 (full attention + QSA lightning indexer).
        assert_checked(&cfg, "blk.3.attn_q.weight", &[32, 4 * 16 * 2]);
        assert_checked(&cfg, "blk.3.attn_k.weight", &[32, 2 * 16]);
        assert_checked(&cfg, "blk.3.attn_v.weight", &[32, 2 * 16]);
        assert_checked(&cfg, "blk.3.attn_q_norm.weight", &[16]);
        assert_checked(&cfg, "blk.3.attn_k_norm.weight", &[16]);
        assert_checked(&cfg, "blk.3.attn_output.weight", &[4 * 16, 32]);
        assert_checked(&cfg, "blk.3.indexer.q_proj.weight", &[32, 2 * 16]);
        assert_checked(&cfg, "blk.3.indexer.k_proj.weight", &[32, 16]);
        assert_checked(&cfg, "blk.3.indexer.q_norm.weight", &[16]);
        assert_checked(&cfg, "blk.3.indexer.k_norm.weight", &[16]);
        assert_eq!(
            expected_weight_shape(&cfg, "blk.0.indexer.q_proj.weight"),
            None
        );
    }

    #[test]
    fn mimo2_shapes_are_checked() {
        let cfg = Config {
            mimo2: true,
            n_layer: 2,
            n_layer_nextn: 1,
            n_embd: 32,
            n_head: 4,
            n_kv: 1,
            n_kv_swa: 2,
            head_dim: 16,
            head_dim_swa: 16,
            n_ff: 64,
            swa_window: 4,
            swa_layers: vec![true, false],
            mimo2_dense_layers: vec![true, false],
            moe: Some(moe(6, 2, 24)),
            vocab: 64,
            ..Config::default()
        };
        assert_checked(&cfg, "blk.0.attn_qkv.weight", &[32, (4 + 2 * 2) * 16]);
        assert_checked(&cfg, "blk.1.attn_qkv.weight", &[32, (4 + 2) * 16]);
        assert_checked(&cfg, "blk.0.attn_sinks.weight", &[4]);
        assert_checked(&cfg, "blk.0.ffn_gate.weight", &[32, 64]);
        assert_checked(&cfg, "blk.1.ffn_gate_exps.weight", &[32, 24, 6]);
        assert_checked(&cfg, "blk.1.exp_probs_b.bias", &[6]);
        assert_eq!(
            expected_weight_shape(&cfg, "blk.2.attn_qkv.weight"),
            None,
            "skipped NextN blocks must not be rejected by trunk shape rules"
        );
    }

    #[test]
    fn hy_v4_shapes_are_checked() {
        let cfg = Config {
            hy_v4: true,
            n_layer: 2,
            n_layer_dense_lead: 1,
            n_embd: 32,
            n_head: 2,
            n_kv: 1,
            n_ff: 48,
            q_lora_rank: 16,
            kv_lora_rank: 12,
            head_k_mla: 8,
            v_head_dim: 10,
            qk_rope_dim: 6,
            hc_mult: 2,
            indexer_n_head: 2,
            indexer_head_size: 10,
            indexer_top_k: 4,
            indexer_types: vec![true, false],
            shexp_ff: 40,
            moe: Some(moe(4, 2, 20)),
            vocab: 64,
            ..Config::default()
        };
        assert_checked(&cfg, "output_hc_fn.weight", &[2 * 32, 2]);
        assert_checked(&cfg, "output_hc_base.weight", &[2]);
        assert_checked(&cfg, "output_hc_scale.weight", &[1]);
        assert_checked(&cfg, "blk.0.attn_sinks.weight", &[2]);
        assert_checked(&cfg, "blk.0.attn_gate.weight", &[32, 2 * 10]);
        assert_checked(&cfg, "blk.0.hc_attn_fn.weight", &[2 * 32, 4]);
        assert_checked(&cfg, "blk.0.hc_attn_base.weight", &[4]);
        assert_checked(&cfg, "blk.0.hc_attn_scale.weight", &[2]);
        assert_checked(&cfg, "blk.0.indexer.attn_q_b.weight", &[16, 2 * 10]);
        assert_checked(&cfg, "blk.0.indexer.attn_k.weight", &[32, 10]);
        assert_checked(&cfg, "blk.0.indexer.k_norm.weight", &[10]);
        assert_checked(&cfg, "blk.0.indexer.k_norm.bias", &[10]);
        assert_checked(&cfg, "blk.0.indexer.proj.weight", &[32, 2]);
        // Layer 1 is a shared indexer layer: no indexer shapes apply there.
        assert_eq!(
            expected_weight_shape(&cfg, "blk.1.indexer.proj.weight"),
            None
        );
        assert_checked(&cfg, "blk.1.ffn_gate_exps.weight", &[32, 20, 4]);
        assert_checked(&cfg, "blk.1.ffn_gate_shexp.weight", &[32, 40]);
    }

    #[test]
    fn deepseek41_weight_shapes_match_source_and_engram_roles() {
        let engram = crate::config::Dsv41EngramConfig {
            layers: vec![0, 3],
            ngram_size: 3,
            heads_per_ngram: 2,
            head_count: 4,
            head_dim: 16,
            pad_token_id: 0,
            token_map: vec![0, 1, -1, 2],
            layer_multipliers: vec![1, 3, 5, 7, 11, 13],
            head_offsets: vec![0, 5, 10, 15, 20, 25, 30, 35],
            head_vocab_sizes: vec![5; 8],
        };
        let min_rows = engram.min_rows();
        let cfg = Config {
            deepseek4: true,
            deepseek41: true,
            n_layer: 5,
            n_embd: 32,
            n_head: 4,
            head_dim: 16,
            q_lora_rank: 16,
            o_group_count: 2,
            o_lora_rank: 8,
            hc_mult: 4,
            indexer_n_head: 4,
            indexer_head_size: 16,
            indexer_top_k: 4,
            compress_ratios: vec![1, 0, 2, 2, 2],
            dsv41_kv_src: vec![Some(0), None, Some(2), Some(2), Some(2)],
            dsv41_topk_src: vec![Some(0), None, Some(2), Some(2), Some(4)],
            dsv41_cand_src: Some(2),
            dsv41_cand_topk_blocks: 2,
            dsv41_cand_block_size: 2,
            dsv41_engram: Some(engram),
            moe: Some(moe(4, 2, 24)),
            shexp_ff: 24,
            vocab: 64,
            ..Config::default()
        };

        // No hc_head tensors in deepseek41.
        assert_eq!(expected_weight_shape(&cfg, "output_hc_fn.weight"), None);
        assert_eq!(expected_weight_shape(&cfg, "output_hc_base.weight"), None);
        assert_eq!(expected_weight_shape(&cfg, "output_hc_scale.weight"), None);

        check_weight_shape(&cfg, "per_layer_token_embd.weight", &[16, min_rows])
            .expect("exact min_rows Engram table");
        check_weight_shape(&cfg, "per_layer_token_embd.weight", &[16, min_rows + 4])
            .expect("oversized Engram table accepted");
        assert!(
            check_weight_shape(&cfg, "per_layer_token_embd.weight", &[16, min_rows - 1]).is_err()
        );

        // Layer 0: ratio-1 KV & indexer source + Engram module 0 (no compressor_gate).
        assert_checked(&cfg, "blk.0.attn_compressor_kv.weight", &[32, 16]);
        assert_checked(&cfg, "blk.0.attn_compressor_norm.weight", &[16]);
        assert_eq!(
            expected_weight_shape(&cfg, "blk.0.attn_compressor_gate.weight"),
            None
        );
        assert_checked(&cfg, "blk.0.indexer.attn_k.weight", &[16, 16]);
        assert_checked(&cfg, "blk.0.indexer.k_norm.weight", &[16]);
        assert_checked(&cfg, "blk.0.indexer.attn_q_b.weight", &[16, 64]);
        assert_checked(&cfg, "blk.0.indexer.proj.weight", &[32, 4]);
        assert_checked(&cfg, "blk.0.engram_kv.weight", &[64, 32 * 5]);
        assert_checked(&cfg, "blk.0.engram_gate.weight", &[32, 4]);

        // Layer 1: ratio-0, no compressor/indexer/engram.
        assert_eq!(
            expected_weight_shape(&cfg, "blk.1.attn_compressor_kv.weight"),
            None
        );
        assert_eq!(expected_weight_shape(&cfg, "blk.1.engram_kv.weight"), None);

        // Layer 2: ratio-2 KV & indexer source.
        assert_checked(&cfg, "blk.2.attn_compressor_kv.weight", &[32, 16]);
        assert_checked(&cfg, "blk.2.attn_compressor_gate.weight", &[32, 16]);
        assert_checked(&cfg, "blk.2.indexer.attn_q_b.weight", &[16, 64]);

        // Layer 3: shared KV & indexer consumer + Engram module 1.
        assert_eq!(
            expected_weight_shape(&cfg, "blk.3.attn_compressor_kv.weight"),
            None
        );
        assert_eq!(
            expected_weight_shape(&cfg, "blk.3.indexer.attn_q_b.weight"),
            None
        );
        assert_checked(&cfg, "blk.3.engram_kv.weight", &[64, 32 * 5]);

        // Layer 4: shared KV consumer, own indexer source.
        assert_eq!(
            expected_weight_shape(&cfg, "blk.4.attn_compressor_kv.weight"),
            None
        );
        assert_checked(&cfg, "blk.4.indexer.attn_q_b.weight", &[16, 64]);
        assert_checked(&cfg, "blk.4.indexer.proj.weight", &[32, 4]);
    }

    #[test]
    fn mistral_large4_shapes_are_checked() {
        let cfg = Config {
            deepseek2: true,
            mistral_large4: true,
            is_lite: true,
            rope_freq_factors: true,
            n_layer: 2,
            n_embd: 32,
            n_head: 4,
            n_kv: 1,
            key_length: 24,
            head_k_mla: 16,
            v_head_dim: 16,
            kv_lora_rank: 16,
            qk_rope_dim: 8,
            indexer_n_head: 2,
            indexer_head_size: 16,
            indexer_top_k: 3,
            rope_pattern: vec![true, false],
            kv_source_map: vec![0, 1],
            indexer_types: vec![true, false],
            moe: Some(moe(6, 2, 24)),
            shexp_ff: 24,
            vocab: 64,
            ..Config::default()
        };
        assert_checked(&cfg, "rope_freqs.weight", &[4]);
        // Layer 0 (RoPE + full indexer):
        assert_checked(&cfg, "blk.0.attn_q.weight", &[32, 4 * 24]);
        assert_checked(&cfg, "blk.0.attn_kv_a_mqa.weight", &[32, 16 + 8]);
        assert_checked(&cfg, "blk.0.attn_k_b.weight", &[16, 16, 4]);
        assert_checked(&cfg, "blk.0.attn_ssmax.weight", &[4]);
        assert_checked(&cfg, "blk.0.attn_ssmax.bias", &[4]);
        assert_checked(&cfg, "blk.0.indexer.q_norm.weight", &[32]);
        assert_checked(&cfg, "blk.0.indexer.q_norm.bias", &[32]);
        assert_checked(&cfg, "blk.0.indexer.attn_q_b.weight", &[32, 2 * 16]);
        assert_checked(&cfg, "blk.0.indexer.ssmax.weight", &[2]);
        assert_checked(&cfg, "blk.0.indexer.ssmax.bias", &[2]);
        // Layer 1 (NoPE + shared indexer): full `key_length = 24` nope, no rope tail on KV.
        assert_checked(&cfg, "blk.1.attn_kv_a_mqa.weight", &[32, 16]);
        assert_checked(&cfg, "blk.1.attn_k_b.weight", &[24, 16, 4]);
    }

    #[test]
    fn nemotron_h_and_moe_shapes_are_checked() {
        use crate::config::NemotronLayerRole;
        let dense_cfg = Config {
            nemotron_h: true,
            n_layer: 3,
            n_layer_nextn: 1,
            nemotron_layers: vec![
                NemotronLayerRole::Mamba2,
                NemotronLayerRole::Attention,
                NemotronLayerRole::Ffn,
            ],
            n_embd: 32,
            n_ff: 64,
            n_ff_layers: vec![0, 0, 64],
            n_head: 4,
            n_kv: 2,
            head_dim: 16,
            ssm_d_conv: 4,
            ssm_d_state: 8,
            ssm_d_inner: 32,
            ssm_n_group: 2,
            ssm_dt_rank: 4,
            vocab: 40,
            ..Config::default()
        };
        assert_checked(
            &dense_cfg,
            "blk.0.ssm_in.weight",
            &[32, dense_cfg.mamba2_in_proj_dim()],
        );
        assert_checked(&dense_cfg, "blk.0.ssm_conv1d.weight", &[4, 32 + 2 * 2 * 8]);
        assert_checked(&dense_cfg, "blk.0.ssm_conv1d.bias", &[32 + 2 * 2 * 8]);
        assert_checked(&dense_cfg, "blk.0.ssm_dt.bias", &[4]);
        assert_eq!(
            expected_weight_shape(&dense_cfg, "blk.0.ssm_a").as_deref(),
            Some(&[1, 4][..])
        );
        check_weight_shape(&dense_cfg, "blk.0.ssm_a", &[1, 4]).expect("2D ssm_a shape accepted");
        check_weight_shape(&dense_cfg, "blk.0.ssm_a", &[4]).expect("1D ssm_a shape accepted");
        assert!(check_weight_shape(&dense_cfg, "blk.0.ssm_a", &[1, 5]).is_err());
        assert!(check_weight_shape(&dense_cfg, "blk.0.ssm_a", &[5]).is_err());
        assert_eq!(
            expected_weight_shape(&dense_cfg, "blk.0.ssm_d").as_deref(),
            Some(&[1, 4][..])
        );
        check_weight_shape(&dense_cfg, "blk.0.ssm_d", &[1, 4]).expect("2D ssm_d shape accepted");
        check_weight_shape(&dense_cfg, "blk.0.ssm_d", &[4]).expect("1D ssm_d shape accepted");
        assert!(check_weight_shape(&dense_cfg, "blk.0.ssm_d", &[1, 5]).is_err());
        assert_checked(&dense_cfg, "blk.0.ssm_norm.weight", &[16, 2]);
        check_weight_shape(&dense_cfg, "blk.0.ssm_norm.weight", &[32])
            .expect("1D ssm_norm shape accepted");
        assert_checked(&dense_cfg, "blk.0.ssm_out.weight", &[32, 32]);
        assert_checked(&dense_cfg, "blk.1.attn_q.weight", &[32, 64]);
        assert_checked(&dense_cfg, "blk.1.attn_k.weight", &[32, 32]);
        assert_checked(&dense_cfg, "blk.1.attn_output.weight", &[64, 32]);
        assert_checked(&dense_cfg, "blk.1.attn_output.bias", &[32]);
        assert_checked(&dense_cfg, "blk.2.ffn_up.weight", &[32, 64]);
        assert_checked(&dense_cfg, "blk.2.ffn_up.bias", &[64]);
        assert_checked(&dense_cfg, "blk.2.ffn_down.weight", &[64, 32]);
        assert_checked(&dense_cfg, "blk.2.ffn_down.bias", &[32]);
        assert_eq!(
            expected_weight_shape(&dense_cfg, "blk.2.ffn_gate.weight"),
            None
        );
        assert_eq!(
            expected_weight_shape(&dense_cfg, "blk.2.ffn_norm.weight"),
            None
        );
        assert_eq!(
            expected_weight_shape(&dense_cfg, "blk.3.attn_norm.weight"),
            None,
            "skipped NextN blocks must not be checked"
        );

        let moe_cfg = Config {
            moe: Some(MoeConfig {
                gating: MoeGating::Sigmoid,
                ..moe(6, 2, 24)
            }),
            moe_latent_size: 16,
            shexp_ff: 48,
            ..dense_cfg
        };
        assert_checked(&moe_cfg, "blk.2.ffn_gate_inp.weight", &[32, 6]);
        assert_checked(&moe_cfg, "blk.2.exp_probs_b.bias", &[6]);
        assert_checked(&moe_cfg, "blk.2.ffn_latent_down.weight", &[32, 16]);
        assert_checked(&moe_cfg, "blk.2.ffn_latent_up.weight", &[16, 32]);
        assert_checked(&moe_cfg, "blk.2.ffn_up_exps.weight", &[16, 24, 6]);
        assert_checked(&moe_cfg, "blk.2.ffn_down_exps.weight", &[24, 16, 6]);
        assert_checked(&moe_cfg, "blk.2.ffn_up_shexp.weight", &[32, 48]);
        assert_checked(&moe_cfg, "blk.2.ffn_down_shexp.weight", &[48, 32]);
        assert_eq!(
            expected_weight_shape(&moe_cfg, "blk.2.ffn_gate_exps.weight"),
            None
        );
    }

    #[test]
    fn lfm2_and_lfm2moe_shapes_are_checked() {
        let lfm2_cfg = Config {
            lfm2: true,
            n_layer: 2,
            n_embd: 32,
            n_ff: 48,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            qk_norm: true,
            shortconv_layers: vec![true, false],
            shortconv_l_cache: 4,
            vocab: 40,
            ..Config::default()
        };
        assert_checked(&lfm2_cfg, "token_embd_norm.weight", &[32]);
        assert_eq!(expected_weight_shape(&lfm2_cfg, "output_norm.weight"), None);
        assert_checked(&lfm2_cfg, "blk.0.shortconv.conv.weight", &[4, 32]);
        assert_checked(&lfm2_cfg, "blk.0.shortconv.in_proj.weight", &[32, 96]);
        assert_checked(&lfm2_cfg, "blk.0.shortconv.out_proj.weight", &[32, 32]);
        assert_checked(&lfm2_cfg, "blk.1.attn_q.weight", &[32, 32]);
        assert_checked(&lfm2_cfg, "blk.1.attn_q_norm.weight", &[8]);
        assert_checked(&lfm2_cfg, "blk.1.attn_k_norm.weight", &[8]);
        assert_eq!(
            expected_weight_shape(&lfm2_cfg, "blk.1.attn_gate.weight"),
            None
        );

        let lfm2moe_cfg = Config {
            moe: Some(MoeConfig {
                gating: MoeGating::Softmax,
                ..moe(6, 2, 24)
            }),
            n_layer_dense_lead: 1,
            ..lfm2_cfg
        };
        assert_checked(&lfm2moe_cfg, "blk.0.ffn_gate.weight", &[32, 48]);
        assert_checked(&lfm2moe_cfg, "blk.1.ffn_gate_inp.weight", &[32, 6]);
        assert_checked(&lfm2moe_cfg, "blk.1.ffn_gate_exps.weight", &[32, 24, 6]);
        assert_checked(&lfm2moe_cfg, "blk.1.ffn_up_exps.weight", &[32, 24, 6]);
        assert_checked(&lfm2moe_cfg, "blk.1.ffn_down_exps.weight", &[24, 32, 6]);
        assert_checked(&lfm2moe_cfg, "blk.1.exp_probs_b.bias", &[6]);
    }

    #[test]
    fn falcon_h1_shapes_are_checked() {
        let cfg = Config {
            falcon_h1: true,
            n_layer: 2,
            n_embd: 32,
            n_ff: 48,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            ssm_d_conv: 4,
            ssm_d_state: 8,
            ssm_d_inner: 32,
            ssm_n_group: 2,
            ssm_dt_rank: 4,
            vocab: 40,
            ..Config::default()
        };
        assert_checked(&cfg, "blk.0.ffn_norm", &[32]);
        assert_eq!(expected_weight_shape(&cfg, "blk.0.ffn_norm.weight"), None);
        assert_checked(&cfg, "blk.0.attn_q.weight", &[32, 32]);
        assert_checked(&cfg, "blk.0.attn_k.weight", &[32, 16]);
        assert_checked(&cfg, "blk.0.attn_v.weight", &[32, 16]);
        assert_checked(&cfg, "blk.0.attn_qkv.weight", &[32, 64]);
        assert_checked(&cfg, "blk.0.attn_output.weight", &[32, 32]);
        assert_checked(&cfg, "blk.0.ssm_in.weight", &[32, 100]);
        assert_checked(&cfg, "blk.0.ssm_conv1d.weight", &[4, 64]);
        assert_checked(&cfg, "blk.0.ssm_conv1d.bias", &[64]);
        assert_checked(&cfg, "blk.0.ssm_dt.bias", &[4]);
        assert_eq!(
            expected_weight_shape(&cfg, "blk.0.ssm_a").as_deref(),
            Some(&[1, 4][..])
        );
        check_weight_shape(&cfg, "blk.0.ssm_a", &[1, 4]).expect("2D ssm_a accepted");
        check_weight_shape(&cfg, "blk.0.ssm_a", &[4]).expect("1D ssm_a accepted");
        assert!(check_weight_shape(&cfg, "blk.0.ssm_a", &[1, 5]).is_err());
        assert_eq!(
            expected_weight_shape(&cfg, "blk.0.ssm_d").as_deref(),
            Some(&[1, 4][..])
        );
        check_weight_shape(&cfg, "blk.0.ssm_d", &[1, 4]).expect("2D ssm_d accepted");
        check_weight_shape(&cfg, "blk.0.ssm_d", &[4]).expect("1D ssm_d accepted");
        assert!(check_weight_shape(&cfg, "blk.0.ssm_d", &[1, 5]).is_err());
        assert_checked(&cfg, "blk.0.ssm_norm.weight", &[16, 2]);
        assert_checked(&cfg, "blk.0.ssm_out.weight", &[32, 32]);
        assert_checked(&cfg, "blk.0.ffn_gate.weight", &[32, 48]);
        assert_checked(&cfg, "blk.0.ffn_gate.bias", &[48]);
        assert_checked(&cfg, "blk.0.ffn_up.bias", &[48]);
        assert_checked(&cfg, "blk.0.ffn_down.bias", &[32]);
    }

    #[test]
    fn granite_hybrid_shapes_are_checked() {
        let dense_cfg = Config {
            granite_hybrid: true,
            mamba2_layers: vec![true, false],
            n_layer: 2,
            n_embd: 16,
            n_ff: 24,
            n_head: 4,
            n_kv: 2,
            head_dim: 4,
            ssm_d_conv: 4,
            ssm_d_state: 8,
            ssm_d_inner: 32,
            ssm_n_group: 2,
            ssm_dt_rank: 4,
            vocab: 40,
            ..Config::default()
        };
        assert_checked(&dense_cfg, "blk.0.ffn_norm.weight", &[16]);
        assert_checked(&dense_cfg, "blk.0.ssm_in.weight", &[16, 100]);
        assert_checked(&dense_cfg, "blk.0.ssm_conv1d.weight", &[4, 64]);
        assert_checked(&dense_cfg, "blk.0.ssm_norm.weight", &[16, 2]);
        assert_checked(&dense_cfg, "blk.0.ssm_out.weight", &[32, 16]);
        assert_checked(&dense_cfg, "blk.1.attn_q.weight", &[16, 16]);
        assert_checked(&dense_cfg, "blk.1.attn_k.weight", &[16, 8]);
        assert_checked(&dense_cfg, "blk.1.attn_v.weight", &[16, 8]);
        assert_checked(&dense_cfg, "blk.1.attn_output.bias", &[16]);
        assert_checked(&dense_cfg, "blk.1.ffn_gate.bias", &[24]);
        assert_checked(&dense_cfg, "blk.1.ffn_up.bias", &[24]);
        assert_checked(&dense_cfg, "blk.1.ffn_down.bias", &[16]);

        let moe_cfg = Config {
            moe: Some(crate::MoeConfig {
                n_expert: 4,
                n_used: 2,
                n_ff_exp: 24,
                scale: 1.0,
                gating: infr_core::graph::MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
            }),
            shexp_ff: 12,
            ..dense_cfg
        };
        assert_checked(&moe_cfg, "blk.0.ffn_gate_inp.weight", &[16, 4]);
        assert_checked(&moe_cfg, "blk.0.ffn_gate_exps.weight", &[16, 24, 4]);
        assert_checked(&moe_cfg, "blk.0.ffn_up_exps.weight", &[16, 24, 4]);
        assert_checked(&moe_cfg, "blk.0.ffn_down_exps.weight", &[24, 16, 4]);
        assert_checked(&moe_cfg, "blk.1.ffn_gate_shexp.weight", &[16, 12]);
        assert_checked(&moe_cfg, "blk.1.ffn_up_shexp.weight", &[16, 12]);
        assert_checked(&moe_cfg, "blk.1.ffn_down_shexp.weight", &[12, 16]);
    }

    #[test]
    fn plamo2_shapes_are_checked() {
        let cfg = Config {
            plamo2: true,
            qk_norm: true,
            sandwich_norm: true,
            mamba2_layers: vec![true, false],
            n_layer: 2,
            n_embd: 32,
            n_ff: 48,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            ssm_d_conv: 4,
            ssm_d_state: 8,
            ssm_d_inner: 64,
            ssm_n_group: 0,
            ssm_dt_rank: 4,
            vocab: 40,
            ..Config::default()
        };
        assert_checked(&cfg, "blk.0.attn_norm.weight", &[32]);
        assert_checked(&cfg, "blk.0.post_attention_norm", &[32]);
        assert_checked(&cfg, "blk.0.ffn_norm.weight", &[32]);
        assert_checked(&cfg, "blk.0.post_ffw_norm", &[32]);
        assert_checked(&cfg, "blk.0.ssm_in.weight", &[32, 128]);
        assert_checked(&cfg, "blk.0.ssm_conv1d.weight", &[4, 64]);
        assert_checked(&cfg, "blk.0.ssm_x.weight", &[64, 80]);
        assert_checked(&cfg, "blk.0.ssm_dt.weight", &[64, 4]);
        assert_checked(&cfg, "blk.0.ssm_dt.bias", &[4]);
        check_weight_shape(&cfg, "blk.0.ssm_a", &[4]).expect("1D ssm_a accepted");
        check_weight_shape(&cfg, "blk.0.ssm_d", &[4]).expect("1D ssm_d accepted");
        assert_checked(&cfg, "blk.0.ssm_dt_norm", &[64]);
        assert_checked(&cfg, "blk.0.ssm_b_norm", &[8]);
        assert_checked(&cfg, "blk.0.ssm_c_norm", &[8]);
        assert_checked(&cfg, "blk.0.ssm_out.weight", &[64, 32]);
        assert_checked(&cfg, "blk.0.ffn_up.weight", &[32, 96]);
        assert_checked(&cfg, "blk.0.ffn_down.weight", &[48, 32]);
        assert_checked(&cfg, "blk.1.attn_qkv.weight", &[32, 64]);
        assert_checked(&cfg, "blk.1.attn_q_norm.weight", &[8, 4]);
        assert_checked(&cfg, "blk.1.attn_k_norm.weight", &[8, 2]);
        assert_checked(&cfg, "blk.1.attn_output.weight", &[32, 32]);
    }

    #[test]
    fn cohere2_and_cohere2moe_shapes_are_checked() {
        let cfg = Config {
            cohere2: true,
            layer_norm: true,
            n_layer: 2,
            n_embd: 32,
            n_ff: 48,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            vocab: 40,
            ..Config::default()
        };
        assert_checked(&cfg, "output_norm.weight", &[32]);
        assert_checked(&cfg, "blk.0.attn_norm.weight", &[32]);
        assert_eq!(expected_weight_shape(&cfg, "blk.0.ffn_norm.weight"), None);
        assert_checked(&cfg, "blk.0.attn_q.weight", &[32, 32]);
        assert_checked(&cfg, "blk.0.attn_k.weight", &[32, 16]);
        assert_checked(&cfg, "blk.0.attn_v.weight", &[32, 16]);
        assert_checked(&cfg, "blk.0.attn_output.weight", &[32, 32]);
        assert_checked(&cfg, "blk.0.ffn_gate.weight", &[32, 48]);
        assert_checked(&cfg, "blk.0.ffn_up.weight", &[32, 48]);
        assert_checked(&cfg, "blk.0.ffn_down.weight", &[48, 32]);

        let moe_cfg = Config {
            cohere2: true,
            n_layer: 2,
            n_layer_dense_lead: 1,
            n_embd: 32,
            n_ff: 48,
            shexp_ff: 24,
            n_head: 4,
            n_kv: 2,
            head_dim: 16,
            vocab: 40,
            fused_exps_layers: [1].into(),
            moe: Some(moe(4, 2, 24)),
            ..Config::default()
        };
        assert_checked(&moe_cfg, "blk.0.attn_q.weight", &[32, 64]);
        assert_checked(&moe_cfg, "blk.0.attn_output.weight", &[64, 32]);
        assert_checked(&moe_cfg, "blk.0.ffn_gate.weight", &[32, 48]);
        assert_checked(&moe_cfg, "blk.1.ffn_gate_inp.weight", &[32, 4]);
        assert_checked(&moe_cfg, "blk.1.ffn_gate_up_exps.weight", &[32, 48, 4]);
        assert_checked(&moe_cfg, "blk.1.ffn_down_exps.weight", &[24, 32, 4]);
        assert_checked(&moe_cfg, "blk.1.ffn_gate_shexp.weight", &[32, 24]);
        assert_checked(&moe_cfg, "blk.1.ffn_up_shexp.weight", &[32, 24]);
        assert_checked(&moe_cfg, "blk.1.ffn_down_shexp.weight", &[24, 32]);
    }

    #[test]
    fn bailingmoe2_and_dots1_shapes_are_checked() {
        let bm_cfg = Config {
            bailingmoe2: true,
            qk_norm: true,
            n_layer: 2,
            n_layer_dense_lead: 1,
            n_layer_nextn: 1,
            n_embd: 32,
            n_ff: 48,
            shexp_ff: 40,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            vocab: 40,
            moe: Some(moe(4, 2, 24)),
            ..Config::default()
        };
        assert_checked(&bm_cfg, "output.weight", &[32, 40]);
        assert_checked(&bm_cfg, "blk.0.attn_qkv.weight", &[32, 64]);
        assert_checked(&bm_cfg, "blk.0.attn_q_norm.weight", &[8]);
        assert_checked(&bm_cfg, "blk.0.attn_k_norm.weight", &[8]);
        assert_checked(&bm_cfg, "blk.0.ffn_gate.weight", &[32, 48]);
        assert_checked(&bm_cfg, "blk.1.ffn_gate_inp.weight", &[32, 4]);
        assert_checked(&bm_cfg, "blk.1.exp_probs_b.bias", &[4]);
        assert_checked(&bm_cfg, "blk.1.ffn_gate_exps.weight", &[32, 24, 4]);
        assert_checked(&bm_cfg, "blk.1.ffn_up_exps.weight", &[32, 24, 4]);
        assert_checked(&bm_cfg, "blk.1.ffn_down_exps.weight", &[24, 32, 4]);
        assert_checked(&bm_cfg, "blk.1.ffn_gate_shexp.weight", &[32, 40]);
        assert_checked(&bm_cfg, "blk.1.ffn_up_shexp.weight", &[32, 40]);
        assert_checked(&bm_cfg, "blk.1.ffn_down_shexp.weight", &[40, 32]);
        assert_eq!(
            expected_weight_shape(&bm_cfg, "blk.2.attn_norm.weight"),
            None
        );

        let d1_cfg = Config {
            dots1: true,
            qk_norm: true,
            qkv_bias: true,
            n_layer: 2,
            n_layer_dense_lead: 1,
            n_embd: 48,
            n_ff: 48,
            shexp_ff: 32,
            n_head: 4,
            n_kv: 4,
            head_dim: 8,
            vocab: 40,
            moe: Some(moe(4, 2, 16)),
            ..Config::default()
        };
        assert_checked(&d1_cfg, "blk.0.attn_q.weight", &[48, 32]);
        assert_checked(&d1_cfg, "blk.0.attn_k.weight", &[48, 32]);
        assert_checked(&d1_cfg, "blk.0.attn_v.weight", &[48, 32]);
        assert_checked(&d1_cfg, "blk.0.attn_q.bias", &[32]);
        assert_checked(&d1_cfg, "blk.0.attn_k.bias", &[32]);
        assert_checked(&d1_cfg, "blk.0.attn_v.bias", &[32]);
        assert_checked(&d1_cfg, "blk.0.attn_output.weight", &[32, 48]);
        assert_checked(&d1_cfg, "blk.1.ffn_gate_shexp.weight", &[48, 32]);
    }

    #[test]
    fn minicpm5_moe_and_afmoe_shapes_are_checked() {
        let mc_cfg = Config {
            minicpm5_moe: true,
            permute_qk_neox: true,
            n_layer: 2,
            n_layer_dense_lead: 1,
            n_embd: 48,
            n_ff: 64,
            shexp_ff: 32,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            vocab: 40,
            moe: Some(moe(4, 2, 16)),
            ..Config::default()
        };
        assert_checked(&mc_cfg, "blk.0.attn_q.weight", &[48, 32]);
        assert_checked(&mc_cfg, "blk.0.attn_k.weight", &[48, 16]);
        assert_checked(&mc_cfg, "blk.0.attn_v.weight", &[48, 16]);
        assert_checked(&mc_cfg, "blk.0.attn_gate.weight", &[48, 32]);
        assert_checked(&mc_cfg, "blk.0.attn_output.weight", &[32, 48]);
        assert_checked(&mc_cfg, "blk.1.exp_probs_b.bias", &[4]);
        assert_checked(&mc_cfg, "blk.1.ffn_gate_shexp.weight", &[48, 32]);

        let af_cfg = Config {
            afmoe: true,
            qk_norm: true,
            sandwich_norm: true,
            n_layer: 2,
            n_layer_dense_lead: 1,
            n_embd: 48,
            n_ff: 64,
            shexp_ff: 32,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            vocab: 40,
            moe: Some(moe(4, 2, 16)),
            ..Config::default()
        };
        assert_checked(&af_cfg, "blk.0.attn_q_norm.weight", &[8]);
        assert_checked(&af_cfg, "blk.0.attn_k_norm.weight", &[8]);
        assert_checked(&af_cfg, "blk.0.attn_gate.weight", &[48, 32]);
        assert_checked(&af_cfg, "blk.0.post_attention_norm.weight", &[48]);
        assert_checked(&af_cfg, "blk.0.post_ffw_norm.weight", &[48]);
        assert_checked(&af_cfg, "blk.1.exp_probs_b.bias", &[4]);
        assert_checked(&af_cfg, "blk.1.ffn_gate_shexp.weight", &[48, 32]);
    }

    #[test]
    fn mellum_shapes_are_checked() {
        let cfg = Config {
            mellum: true,
            qk_norm: true,
            n_layer: 2,
            n_layer_nextn: 1,
            n_embd: 48,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            vocab: 40,
            moe: Some(moe(4, 2, 16)),
            ..Config::default()
        };
        assert_checked(&cfg, "output.weight", &[48, 40]);
        assert_checked(&cfg, "blk.0.attn_q.weight", &[48, 32]);
        assert_checked(&cfg, "blk.0.attn_k.weight", &[48, 16]);
        assert_checked(&cfg, "blk.0.attn_v.weight", &[48, 16]);
        assert_checked(&cfg, "blk.0.attn_qkv.weight", &[48, 64]);
        assert_checked(&cfg, "blk.0.attn_q_norm.weight", &[8]);
        assert_checked(&cfg, "blk.0.attn_k_norm.weight", &[8]);
        assert_checked(&cfg, "blk.0.attn_output.weight", &[32, 48]);
        assert_checked(&cfg, "blk.0.ffn_gate_inp.weight", &[48, 4]);
        assert_checked(&cfg, "blk.0.ffn_gate_exps.weight", &[48, 16, 4]);
        assert_checked(&cfg, "blk.0.ffn_up_exps.weight", &[48, 16, 4]);
        assert_checked(&cfg, "blk.0.ffn_down_exps.weight", &[16, 48, 4]);
        assert_eq!(expected_weight_shape(&cfg, "blk.2.attn_norm.weight"), None);
    }

    #[test]
    fn bailingmoe3_shapes_are_checked() {
        let cfg = Config {
            bailingmoe3: true,
            n_layer: 2,
            n_layer_dense_lead: 1,
            n_layer_nextn: 1,
            n_embd: 48,
            n_ff: 64,
            shexp_ff: 32,
            n_head: 4,
            n_kv: 1,
            head_dim: 16,
            q_lora_rank: 12,
            kv_lora_rank: 8,
            head_k_mla: 12,
            qk_rope_dim: 4,
            v_head_dim: 10,
            kda_head_dim: 8,
            kda_layers: vec![true, false],
            ssm_d_conv: 4,
            vocab: 40,
            moe: Some(moe(4, 2, 16)),
            ..Config::default()
        };
        assert_checked(&cfg, "output.weight", &[48, 40]);
        // Layer 0: KDA + dense lead.
        assert_checked(&cfg, "blk.0.attn_q.weight", &[48, 32]);
        assert_checked(&cfg, "blk.0.attn_k.weight", &[48, 32]);
        assert_checked(&cfg, "blk.0.attn_v.weight", &[48, 32]);
        assert_checked(&cfg, "blk.0.ssm_conv1d_q.weight", &[4, 1, 32]);
        assert_checked(&cfg, "blk.0.ssm_f_a.weight", &[48, 32]);
        assert_eq!(expected_weight_shape(&cfg, "blk.0.ssm_f_b.weight"), None);
        assert_checked(&cfg, "blk.0.ssm_beta.weight", &[48, 4]);
        assert_checked(&cfg, "blk.0.ssm_a", &[1, 4]);
        assert_checked(&cfg, "blk.0.ssm_dt.bias", &[32]);
        assert_checked(&cfg, "blk.0.ssm_g_a.weight", &[48, 32]);
        assert_eq!(expected_weight_shape(&cfg, "blk.0.ssm_g_b.weight"), None);
        assert_checked(&cfg, "blk.0.ssm_norm.weight", &[8]);
        assert_checked(&cfg, "blk.0.attn_output.weight", &[32, 48]);
        assert_checked(&cfg, "blk.0.ffn_gate.weight", &[48, 64]);
        // Layer 1: Q-LoRA MLA + head-wise attn_gate + MoE + shared expert.
        assert_checked(&cfg, "blk.1.attn_q_a.weight", &[48, 12]);
        assert_checked(&cfg, "blk.1.attn_q_a_norm.weight", &[12]);
        assert_checked(&cfg, "blk.1.attn_q_b.weight", &[12, 64]);
        assert_checked(&cfg, "blk.1.attn_kv_a_mqa.weight", &[48, 12]);
        assert_checked(&cfg, "blk.1.attn_kv_a_norm.weight", &[8]);
        assert_checked(&cfg, "blk.1.attn_k_b.weight", &[12, 8, 4]);
        assert_checked(&cfg, "blk.1.attn_v_b.weight", &[8, 10, 4]);
        assert_checked(&cfg, "blk.1.attn_gate.weight", &[48, 4]);
        assert_checked(&cfg, "blk.1.attn_output.weight", &[40, 48]);
        assert_checked(&cfg, "blk.1.ffn_gate_shexp.weight", &[48, 32]);
        // Trailing NextN layer is ignored.
        assert_eq!(expected_weight_shape(&cfg, "blk.2.attn_norm.weight"), None);
    }

    #[test]
    fn gemma_embed_and_llama_embed_shapes_are_checked() {
        let ge = Config {
            gemma_embedding: true,
            n_layer: 1,
            n_embd: 32,
            n_ff: 64,
            n_head: 4,
            n_kv: 2,
            head_dim: 16,
            vocab: 64,
            dense_2_feat_out: 48,
            dense_3_feat_in: 48,
            ..Config::default()
        };
        assert_checked(&ge, "dense_2.weight", &[32, 48]);
        assert_checked(&ge, "dense_3.weight", &[48, 32]);
        assert_checked(&ge, "output.weight", &[32, 64]);

        let ge2 = Config {
            gemma_embedding2: true,
            gemma4: true,
            n_layer: 1,
            n_embd: 32,
            n_embd_out: 24,
            n_embd_per_layer: 16,
            n_ff: 64,
            n_head: 4,
            n_kv: 1,
            head_dim: 16,
            vocab: 64,
            ..Config::default()
        };
        assert_checked(&ge2, "output.weight", &[32, 24]);
        assert_checked(&ge2, "per_layer_model_proj.weight", &[32, 16]);
        assert_checked(&ge2, "per_layer_proj_norm.weight", &[16]);
        assert_eq!(
            expected_weight_shape(&ge2, "per_layer_token_embd.weight"),
            None
        );

        let le = Config {
            llama_embed: true,
            n_layer: 1,
            n_embd: 32,
            n_ff: 64,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            vocab: 64,
            ..Config::default()
        };
        assert_checked(&le, "blk.0.attn_output.bias", &[32]);
        assert_checked(&le, "blk.0.ffn_gate.bias", &[64]);
        assert_checked(&le, "blk.0.ffn_up.bias", &[64]);
        assert_checked(&le, "blk.0.ffn_down.bias", &[32]);
    }

    #[test]
    fn dream_llada_and_llada_moe_shapes_are_checked() {
        let dream = Config {
            dream: true,
            non_causal: true,
            n_layer: 1,
            n_embd: 32,
            n_ff: 48,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            vocab: 24,
            ..Config::default()
        };
        assert_checked(&dream, "output.bias", &[24]);
        assert_checked(&dream, "blk.0.attn_qkv.weight", &[32, 64]);
        assert_checked(&dream, "blk.0.attn_qkv.bias", &[64]);

        let llada = Config {
            llada: true,
            non_causal: true,
            n_layer: 1,
            n_embd: 32,
            n_ff: 48,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            qk_rope_dim: 8,
            vocab: 24,
            ..Config::default()
        };
        assert_checked(&llada, "rope_freqs.weight", &[4]);
        assert_checked(&llada, "blk.0.attn_output.bias", &[32]);
        assert_checked(&llada, "blk.0.ffn_gate.bias", &[48]);
        assert_checked(&llada, "blk.0.ffn_up.bias", &[48]);
        assert_checked(&llada, "blk.0.ffn_down.bias", &[32]);

        let lm = Config {
            llada_moe: true,
            non_causal: true,
            qk_norm: true,
            n_layer: 1,
            n_embd: 32,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            vocab: 24,
            moe: Some(moe(4, 2, 16)),
            ..Config::default()
        };
        assert_checked(&lm, "output.weight", &[32, 24]);
        assert_checked(&lm, "blk.0.attn_q_norm.weight", &[8]);
        assert_checked(&lm, "blk.0.attn_k_norm.weight", &[8]);
        assert_checked(&lm, "blk.0.ffn_gate_exps.weight", &[32, 16, 4]);

        let moshi = Config {
            moshi: true,
            n_layer: 1,
            n_embd: 32,
            n_ff: 48,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            vocab: 24,
            output_vocab: 18,
            ..Config::default()
        };
        assert_checked(&moshi, "token_embd.weight", &[32, 24]);
        assert_checked(&moshi, "output.weight", &[32, 18]);
        assert_checked(&moshi, "blk.0.ffn_gate.weight", &[32, 48]);

        let pockettts = Config {
            pockettts: true,
            layer_norm: true,
            n_layer: 1,
            n_embd: 32,
            n_ff: 48,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            vocab: 24,
            ..Config::default()
        };
        assert_checked(&pockettts, "output_norm.weight", &[32]);
        assert_checked(&pockettts, "output_norm.bias", &[32]);
        assert_checked(&pockettts, "blk.0.attn_norm.bias", &[32]);
        assert_checked(&pockettts, "blk.0.ffn_norm.bias", &[32]);
        assert_checked(&pockettts, "blk.0.ffn_up.weight", &[32, 48]);
        assert_checked(&pockettts, "blk.0.ffn_down.weight", &[48, 32]);
        assert_eq!(
            expected_weight_shape(&pockettts, "blk.0.ffn_gate.weight"),
            None
        );

        let kokoro = Config {
            kokoro: true,
            layer_norm: true,
            n_layer: 2,
            n_ctx_train: 64,
            n_embd: 32,
            n_embd_tok: 16,
            n_ff: 48,
            n_head: 4,
            n_kv: 4,
            head_dim: 8,
            vocab: 24,
            ..Config::default()
        };
        assert_checked(&kokoro, "token_embd.weight", &[32, 24]);
        assert_checked(&kokoro, "position_embd.weight", &[16, 64]);
        assert_checked(&kokoro, "token_embd_norm.weight", &[16]);
        assert_checked(&kokoro, "token_embd_norm.bias", &[16]);
        assert_checked(&kokoro, "token_embd_proj.weight", &[16, 32]);
        assert_checked(&kokoro, "token_embd_proj.bias", &[32]);
        assert_checked(&kokoro, "blk.0.attn_output.bias", &[32]);
        assert_checked(&kokoro, "blk.0.attn_output_norm.weight", &[32]);
        assert_checked(&kokoro, "blk.0.ffn_up.weight", &[32, 48]);
        assert_checked(&kokoro, "blk.0.ffn_up.bias", &[48]);
        assert_checked(&kokoro, "blk.0.ffn_down.weight", &[48, 32]);
        assert_checked(&kokoro, "blk.0.ffn_down.bias", &[32]);
        assert_checked(&kokoro, "blk.0.layer_output_norm.bias", &[32]);
        assert_eq!(
            expected_weight_shape(&kokoro, "blk.0.ffn_gate.weight"),
            None
        );
        assert_eq!(expected_weight_shape(&kokoro, "blk.1.attn_q.weight"), None);
    }
}
