//! BailingMoe3 (`bailingmoe3`, e.g. InclusionAI Ling 3.0): metadata invariants and tensor
//! validation matching `llama.cpp/src/models/bailingmoe3.cpp`.

use super::Config;
use crate::meta_u64;
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Detect whether `bailingmoe3` MLA layers use direct `attn_q.weight` (`is_lite = true`,
/// `q_lora_rank == 0`) or Q-LoRA `attn_q_a/q_a_norm/q_b` (`is_lite = false`). Since KDA layers
/// also carry `attn_q.weight`, check for any `.attn_q_a_norm.weight` tensor across the file.
pub(super) fn bailingmoe3_is_lite(g: &Gguf) -> bool {
    !g.tensors()
        .iter()
        .any(|t| t.name.ends_with(".attn_q_a_norm.weight"))
}

/// Validate `bailingmoe3` metadata invariants and per-layer KDA/MLA/dense/MoE tensors matching
/// `llama.cpp/src/models/bailingmoe3.cpp`.
pub(super) fn bailingmoe3_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::BAILINGMOE3;
    let mk = |k: &str| format!("{arch}.{k}");

    cfg.moe
        .with_context(|| format!("{arch} requires MoE metadata"))?;
    let grp_key = mk("expert_group_count");
    if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
        bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
    }
    if cfg.n_layer_dense_lead > cfg.n_layer {
        bail!(
            "{} ({}) exceeds {} ({})",
            mk("leading_dense_block_count"),
            cfg.n_layer_dense_lead,
            mk("block_count"),
            cfg.n_layer,
        );
    }
    if cfg.kda_head_dim == 0 {
        bail!("{} missing or zero", mk("kda.head_dim"));
    }
    if cfg.ssm_d_conv == 0 {
        bail!("{} missing or zero", mk("ssm.conv_kernel"));
    }
    let lb = cfg
        .kda_gate_lower_bound
        .with_context(|| format!("{} missing", mk("kda.gate_lower_bound")))?;
    if !lb.is_finite() || lb >= 0.0 {
        bail!(
            "{} = {lb} must be finite and negative",
            mk("kda.gate_lower_bound")
        );
    }
    if cfg.qk_rope_dim == 0 {
        bail!("{} must be positive on {arch}", mk("rope.dimension_count"));
    }
    if cfg.rope_sections[0] > 0 && cfg.rope_sections[1] > 0 && cfg.rope_sections[3] != 0 {
        bail!(
            "{}: {} = {:?} leaves unrotated fourth-stream pairs",
            arch,
            mk("rope.dimension_sections"),
            cfg.rope_sections,
        );
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let optional: Vec<String> = vec!["output.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        required.push(p("attn_norm.weight"));
        required.push(p("ffn_norm.weight"));
        required.push(p("attn_output.weight"));

        if cfg.is_kda_layer(l) {
            let qkv_name = p("attn_qkv.weight");
            let q_name = p("attn_q.weight");
            let k_name = p("attn_k.weight");
            let v_name = p("attn_v.weight");
            let has_qkv = present.contains(qkv_name.as_str());
            let has_split = present.contains(q_name.as_str())
                || present.contains(k_name.as_str())
                || present.contains(v_name.as_str());
            if has_qkv && has_split {
                bail!(
                    "{arch}: {qkv_name} cannot appear beside split {q_name}/{k_name}/{v_name} on \
                     layer {l}"
                );
            }
            if has_qkv {
                required.push(qkv_name);
            } else {
                required.extend([q_name, k_name, v_name]);
            }
            for forbidden in ["ssm_f_b.weight", "ssm_g_b.weight", "ssm_g.weight"] {
                let name = p(forbidden);
                if present.contains(name.as_str()) {
                    bail!("{arch}: {name} is not used on full-rank KDA layers");
                }
            }
            for n in [
                "ssm_conv1d_q.weight",
                "ssm_conv1d_k.weight",
                "ssm_conv1d_v.weight",
                "ssm_f_a.weight",
                "ssm_beta.weight",
                "ssm_a",
                "ssm_dt.bias",
                "ssm_g_a.weight",
                "ssm_norm.weight",
            ] {
                required.push(p(n));
            }
        } else {
            let kv_b_name = p("attn_kv_b.weight");
            if present.contains(kv_b_name.as_str())
                && (!present.contains(p("attn_k_b.weight").as_str())
                    || !present.contains(p("attn_v_b.weight").as_str()))
            {
                bail!(
                    "{arch}: {kv_b_name} without attn_k_b.weight/attn_v_b.weight (legacy unabsorbed \
                     MLA KV cache) is not supported"
                );
            }
            if cfg.q_lora_rank > 0 {
                if cfg.is_lite {
                    bail!(
                        "{arch}: {} = {} requires attn_q_a/attn_q_a_norm/attn_q_b on layer {l}",
                        mk("attention.q_lora_rank"),
                        cfg.q_lora_rank
                    );
                }
                if present.contains(p("attn_q.weight").as_str()) {
                    bail!(
                        "{arch}: {} cannot appear beside {} > 0 on layer {l}",
                        p("attn_q.weight"),
                        mk("attention.q_lora_rank"),
                    );
                }
                for n in ["attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight"] {
                    required.push(p(n));
                }
            } else {
                if !cfg.is_lite {
                    bail!(
                        "{arch}: attn_q_a_norm.weight present without {} > 0",
                        mk("attention.q_lora_rank")
                    );
                }
                for forbidden in ["attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight"] {
                    let name = p(forbidden);
                    if present.contains(name.as_str()) {
                        bail!(
                            "{arch}: {name} requires {} > 0",
                            mk("attention.q_lora_rank")
                        );
                    }
                }
                required.push(p("attn_q.weight"));
            }
            for n in [
                "attn_kv_a_mqa.weight",
                "attn_kv_a_norm.weight",
                "attn_k_b.weight",
                "attn_v_b.weight",
                "attn_gate.weight",
            ] {
                required.push(p(n));
            }
        }

        if l < cfg.n_layer_dense_lead {
            if cfg.layer_n_ff(l) == 0 {
                bail!(
                    "{arch}: dense layer {l} requires a positive {}",
                    mk("feed_forward_length")
                );
            }
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                required.push(p(n));
            }
        } else {
            for n in [
                "ffn_gate_inp.weight",
                "exp_probs_b.bias",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                required.push(p(n));
            }
        }
    }

    if let Some(missing) = required.iter().find(|n| !present.contains(n.as_str())) {
        bail!("{arch}: {missing} is missing");
    }

    let known: std::collections::HashSet<&str> = required
        .iter()
        .chain(&optional)
        .map(String::as_str)
        .collect();
    let is_skipped_mtp = |name: &str| -> bool {
        if cfg.n_layer_nextn == 0 {
            return false;
        }
        if name.starts_with("nextn.") {
            return true;
        }
        name.strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(idx, _)| idx.parse::<usize>().ok())
            .is_some_and(|l| l >= cfg.n_layer && l < cfg.n_layer + cfg.n_layer_nextn)
    };

    let mut extra: Vec<&str> = present
        .iter()
        .copied()
        .filter(|n| {
            !known.contains(n)
                && !is_skipped_mtp(n)
                && !n.ends_with(".scale")
                && !n.ends_with(".input_scale")
        })
        .collect();
    extra.sort_unstable();
    if let Some(first) = extra.first() {
        bail!(
            "{arch}: {first} is not a tensor this layer layout uses ({} unexpected)",
            extra.len()
        );
    }

    Ok(())
}
