//! MiniMax M2 (`minimax-m2`): its expert-group refusal, head-width checks, and tensor inventory.

use super::Config;
use crate::{meta_bool, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// `minimax-m2.cpp` does not use group-limited routing; refuse `expert_group_count > 1`
/// rather than silently dropping it.
pub(super) fn check_minimax_m2_expert_groups(g: &Gguf, arch: &str) -> Result<()> {
    let key = format!("{arch}.expert_group_count");
    if let Some(n) = meta_u64(g, &key)?.filter(|&n| n > 1) {
        bail!("{key} = {n}: group-limited routing is not supported on {arch}");
    }
    Ok(())
}

/// Every tensor `minimax-m2.cpp::load_arch_tensors` requires is present, and nothing unexpected
/// is carried; `attention.value_length` (when present) matches `head_dim`, and non-causal files
/// are refused.
pub(super) fn minimax_m2_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::MINIMAX_M2;
    let mk = |k: &str| format!("{arch}.{k}");
    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }
    let value = mk("attention.value_length");
    if let Some(v) = meta_u64(g, &value)?.filter(|&v| v != cfg.head_dim as u64) {
        bail!(
            "{value} = {v} differs from the key width {}: {arch} has one head width",
            cfg.head_dim
        );
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "output_norm.weight".into(),
        "output.weight".into(),
    ];
    let mut optional: Vec<String> = Vec::new();
    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
            "exp_probs_b.bias",
        ] {
            required.push(p(n));
        }
        if cfg.qkv_bias {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                required.push(p(n));
            }
        } else {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                optional.push(p(n));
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
    let mut extra: Vec<&str> = present
        .iter()
        .copied()
        .filter(|n| !known.contains(n) && !n.ends_with(".scale") && !n.ends_with(".input_scale"))
        .collect();
    extra.sort_unstable();
    if let Some(first) = extra.first() {
        bail!(
            "{arch}: {first} is not a tensor this layer layout uses ({} unexpected) — \
             llama.cpp refuses such a file too",
            extra.len()
        );
    }
    Ok(())
}
