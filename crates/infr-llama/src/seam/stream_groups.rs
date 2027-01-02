//! Per-layer dense weight group enumeration for cyclic-sweep streaming.

use super::*;

/// One streamable dense weight group: the tensors the runner uploads as ONE block (a fused qkv or
/// gate_up concat included — the shared `fuse_*_decision` helpers keep this enumeration and the
/// runner's upload order from drifting), their shared dtype, and the mmap bytes the arena prices
/// them with.
pub struct DenseStreamGroup {
    /// Component tensor names in upload order. `comps[0]` is the name `bind_weight` receives for
    /// the group, and the plan's key.
    pub(crate) comps: Vec<String>,
    pub(crate) dtype: DType,
    /// Raw bytes of the group's tensors, as they sit in the file.
    pub(crate) raw: usize,
}

/// The streamable dense weight groups of a model whose per-layer projections stream, in LAYER
/// ORDER — the cyclic-sweep schedule key. Covers classic attention (`attn_q/k/v`, `attn_qkv`,
/// `attn_output`, `attn_gate`, QSA/MSA `indexer.{q,k}_proj`), MLA (`attn_q_a`, `attn_q_b` /
/// `attn_q`, `attn_kv_a_mqa`, `attn_output`, `attn_gate`, indexer projections), Qwen3.5 DeltaNet
/// (`attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`, `ssm_out`), KDA, Mamba-2, LFM short-conv
/// (`shortconv.in_proj`, `shortconv.out_proj`), dense FFN (`ffn_gate`, `ffn_up`, `ffn_down`), and
/// Gemma 4 per-layer input projections (`inp_gate`, `proj`).
///
/// A group whose tensors are missing, whose tensors disagree on dtype, or whose dtype has no
/// arena-addressed dispatch ([`infr_vulkan::linear::dense_stream_supported`]) stays resident and is
/// not listed. Also kept resident:
/// - Weights rewritten at load: NEOX-permuted `attn_q`/`attn_k`/`attn_qkv` (`cfg.permute_qk_neox`
///   or un-normed `cfg.step35` attention layers; `attn_v` still streams when split), `bailingmoe3`
///   VL M-RoPE MLA weights (`attn_q`/`attn_q_b`/`attn_kv_a_mqa`), and `qwen3next` split
///   `ssm_in`/`ssm_ba`.
/// - Weights consumed by non-`Op::Linear` ops: MLA absorbed `attn_k_b`/`attn_v_b` (`Op::Mla`,
///   widened on non-native-Q8 routes), `shortconv.conv` (`Op::ShortConv`), `ssm_conv1d`
///   (`Op::Conv1dSilu`), `indexer_compressor_ape` (`Op::IndexPool`/`Op::AddBias`), and all
///   norms/biases/scales.
///
/// `combined_gu` is the device's fused-gate_up capability (`Capabilities::combined_gu`), which
/// decides the ffn grouping; the fused qkv decision also reads `ec`.
pub fn dense_stream_groups(
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    combined_gu: bool,
) -> Vec<DenseStreamGroup> {
    dense_stream_groups_of(g.tensors(), cfg, ec, combined_gu)
}

/// Whether layer `l` of `bailingmoe3` rewrites `attn_q`/`attn_q_b`/`attn_kv_a_mqa` at load for
/// VL M-RoPE (`mrope_mla_tail_spec` in `runner/weight_order/bytes.rs`).
fn mrope_mla_tail_rewritten(cfg: &Config, l: usize) -> bool {
    cfg.bailingmoe3 && cfg.rope_sections[0] > 0 && cfg.rope_sections[1] > 0 && cfg.is_mla_layer(l)
}

fn push_mla_stream_groups(groups: &mut Vec<Vec<String>>, l: usize, cfg: &Config) {
    let p = |s: &str| format!("blk.{l}.{s}");
    let mrope_rewritten = mrope_mla_tail_rewritten(cfg, l);
    if !cfg.is_lite {
        groups.push(vec![p("attn_q_a.weight")]);
    }
    if !mrope_rewritten {
        groups.push(vec![p(if cfg.is_lite {
            "attn_q.weight"
        } else {
            "attn_q_b.weight"
        })]);
        if cfg.has_own_kv(l) {
            groups.push(vec![p("attn_kv_a_mqa.weight")]);
        }
    }
    // `attn_k_b.weight` and `attn_v_b.weight` are consumed by `Op::Mla` (and widened to f32 on
    // non-native-Q8 routes) — they stay resident.
    groups.push(vec![p("attn_output.weight")]);
    groups.push(vec![p("attn_gate.weight")]);
    if cfg.has_full_indexer(l) {
        if cfg.hy_v4_flash {
            groups.push(vec![p("indexer_compressor_value.weight")]);
            groups.push(vec![p("indexer_compressor_gate.weight")]);
        } else if cfg.glm5_next {
            groups.push(vec![p("indexer_compressor_gate.weight")]);
        }
        // `indexer_compressor_ape.weight` is read by `Op::IndexPool`/`Op::AddBias`, not
        // `Op::Linear`, so it stays resident.
        groups.push(vec![p("indexer.attn_k.weight")]);
        groups.push(vec![p("indexer.attn_q_b.weight")]);
        groups.push(vec![p("indexer.proj.weight")]);
    }
}

fn push_deltanet_stream_groups(groups: &mut Vec<Vec<String>>, l: usize, cfg: &Config) {
    let p = |s: &str| format!("blk.{l}.{s}");
    // `qwen3next`'s legacy `ssm_in.weight` and `ssm_ba.weight` are split and reordered into owned
    // buffers at load, and `ssm_conv1d.weight` (`Op::Conv1dSilu`, widened to f32) plus
    // `ssm_a`/`ssm_dt.bias`/`ssm_norm` are non-Linear — all stay resident.
    groups.push(vec![p("attn_qkv.weight")]);
    groups.push(vec![p("attn_gate.weight")]);
    if !cfg.qwen3next {
        groups.push(vec![p("ssm_beta.weight")]);
        groups.push(vec![p("ssm_alpha.weight")]);
    }
    groups.push(vec![p("ssm_out.weight")]);
}

fn push_kda_stream_groups(
    groups: &mut Vec<Vec<String>>,
    l: usize,
    cfg: &Config,
    has_t: &impl Fn(usize, &str) -> bool,
) {
    let p = |s: &str| format!("blk.{l}.{s}");
    if has_t(l, "attn_qkv.weight") {
        groups.push(vec![p("attn_qkv.weight")]);
    } else {
        groups.push(vec![p("attn_q.weight")]);
        groups.push(vec![p("attn_k.weight")]);
        groups.push(vec![p("attn_v.weight")]);
    }
    groups.push(vec![p("ssm_f_a.weight")]);
    if !cfg.bailingmoe3 {
        groups.push(vec![p("ssm_f_b.weight")]);
    }
    groups.push(vec![p("ssm_beta.weight")]);
    if cfg.kimi_k3 {
        groups.push(vec![p("ssm_g.weight")]);
    } else {
        groups.push(vec![p("ssm_g_a.weight")]);
        if !cfg.bailingmoe3 {
            groups.push(vec![p("ssm_g_b.weight")]);
        }
    }
    groups.push(vec![p("attn_output.weight")]);
}

fn push_attn_stream_groups(
    groups: &mut Vec<Vec<String>>,
    l: usize,
    cfg: &Config,
    fuse_qkv: bool,
    has_t: &impl Fn(usize, &str) -> bool,
) {
    let p = |s: &str| format!("blk.{l}.{s}");
    if has_t(l, "attn_qkv.weight") {
        if !cfg.permute_qk_neox {
            groups.push(vec![p("attn_qkv.weight")]);
        }
    } else if !cfg.permute_qk_neox {
        let step35_rewritten =
            cfg.step35 && (!has_t(l, "attn_q_norm.weight") || !has_t(l, "attn_k_norm.weight"));
        if fuse_qkv {
            if !step35_rewritten {
                groups.push(vec![
                    p("attn_q.weight"),
                    p("attn_k.weight"),
                    p("attn_v.weight"),
                ]);
            }
        } else {
            if !(cfg.step35 && !has_t(l, "attn_q_norm.weight")) {
                groups.push(vec![p("attn_q.weight")]);
            }
            if !(cfg.step35 && !has_t(l, "attn_k_norm.weight")) {
                groups.push(vec![p("attn_k.weight")]);
            }
            groups.push(vec![p("attn_v.weight")]);
        }
    } else if !fuse_qkv {
        // Permuted q/k stay resident (their upload bytes are load-time rewrites of the mmap); v
        // uploads raw and can still stream.
        groups.push(vec![p("attn_v.weight")]);
    }
    groups.push(vec![p("attn_output.weight")]);
    if cfg.is_qwen4exp_attn_layer(l) || cfg.is_msa_layer(l) {
        groups.push(vec![p("indexer.q_proj.weight")]);
        groups.push(vec![p("indexer.k_proj.weight")]);
    }
    groups.push(vec![p("attn_gate.weight")]);
}

/// [`dense_stream_groups`] over `tensors`, without needing a [`Gguf`] handle.
pub(in crate::seam) fn dense_stream_groups_of(
    tensors: &[infr_core::TensorInfo],
    cfg: &Config,
    ec: &EngineConfig,
    combined_gu: bool,
) -> Vec<DenseStreamGroup> {
    let fuse_gu = runner::fuse_gu_decision_of(combined_gu, tensors, cfg);
    let fuse_qkv = runner::fuse_qkv_decision_of(combined_gu, tensors, cfg, ec);
    let tinfo = |n: &str| tensors.iter().find(|t| t.name == n);
    let has_t = |l: usize, s: &str| tinfo(&format!("blk.{l}.{s}")).is_some();
    // Candidate groups in LAYER ORDER. Key = names[0] (what `bind_weight` receives for the group).
    let mut groups: Vec<Vec<String>> = Vec::new();
    for l in 0..cfg.n_layer {
        if cfg.kokoro && l > 0 {
            continue;
        }
        let p = |s: &str| format!("blk.{l}.{s}");
        if cfg.is_mla_layer(l) && !cfg.deepseek4 {
            push_mla_stream_groups(&mut groups, l, cfg);
        } else if cfg.is_kda_layer(l) {
            push_kda_stream_groups(&mut groups, l, cfg, &has_t);
        } else if cfg.is_delta_layer(l) {
            push_deltanet_stream_groups(&mut groups, l, cfg);
        } else if cfg.is_shortconv_layer(l) {
            // `shortconv.conv.weight` is read by `Op::ShortConv` (widened to f32) and stays resident.
            groups.push(vec![p("shortconv.in_proj.weight")]);
            groups.push(vec![p("shortconv.out_proj.weight")]);
        } else if cfg.falcon_h1 {
            push_attn_stream_groups(&mut groups, l, cfg, fuse_qkv, &has_t);
            groups.push(vec![p("ssm_in.weight")]);
            groups.push(vec![p("ssm_out.weight")]);
        } else if cfg.is_mamba2_layer(l) {
            groups.push(vec![p("ssm_in.weight")]);
            if cfg.plamo2 {
                groups.push(vec![p("ssm_x.weight")]);
                groups.push(vec![p("ssm_dt.weight")]);
            }
            groups.push(vec![p("ssm_out.weight")]);
        } else if !cfg.is_nemotron_ffn_layer(l) && !cfg.deepseek4 {
            push_attn_stream_groups(&mut groups, l, cfg, fuse_qkv, &has_t);
        }
        if fuse_gu {
            groups.push(vec![p("ffn_gate.weight"), p("ffn_up.weight")]);
        } else {
            groups.push(vec![p("ffn_gate.weight")]);
            groups.push(vec![p("ffn_up.weight")]);
        }
        groups.push(vec![p("ffn_down.weight")]);
        if cfg.n_embd_per_layer > 0 {
            // `post_norm.weight` stays resident (`Op::RmsNormAdd`/`Op::RmsNorm`); `per_layer_model_proj`
            // and `per_layer_token_embd` are model-wide prologue/embedding tensors.
            groups.push(vec![p("inp_gate.weight")]);
            groups.push(vec![p("proj.weight")]);
        }
    }
    // Eligible groups with their (dtype, raw bytes, numel) — a group whose tensors are missing
    // or whose dtype has no arena-addressed dispatch simply stays resident.
    groups
        .into_iter()
        .filter_map(|comps| {
            let infos: Vec<_> = comps.iter().map(|n| tinfo(n)).collect::<Option<_>>()?;
            let dtype = infos[0].dtype;
            if !infos.iter().all(|t| t.dtype == dtype)
                || !infr_vulkan::linear::dense_stream_supported(dtype)
            {
                return None;
            }
            let raw: usize = infos.iter().map(|t| t.nbytes).sum();
            Some(DenseStreamGroup { comps, dtype, raw })
        })
        .collect()
}
