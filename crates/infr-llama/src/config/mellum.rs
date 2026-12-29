//! JetBrains Mellum (`mellum`) metadata invariant and tensor validation matching
//! `llama.cpp/src/models/mellum.cpp`.

use super::Config;
use super::dimensions::positive_model_dimension;
use crate::meta_u64;
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Validate `mellum` invariants and required/optional tensor inventory against
/// `llama.cpp/src/models/mellum.cpp`.
pub(super) fn mellum_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::MELLUM;
    let mk = |k: &str| format!("{arch}.{k}");

    let val_key = mk("attention.value_length");
    if let Some(raw) = meta_u64(g, &val_key)? {
        let v = positive_model_dimension(&val_key, raw)?;
        if v != cfg.head_dim {
            bail!(
                "{val_key} = {v} differs from key width {}: {arch} requires equal key and value head sizes",
                cfg.head_dim
            );
        }
    }

    if cfg.rope_dim != cfg.head_dim {
        bail!(
            "{arch}: {} ({}) must equal head width ({})",
            mk("rope.dimension_count"),
            cfg.rope_dim,
            cfg.head_dim,
        );
    }

    let grp_key = mk("expert_group_count");
    if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
        bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
    }

    cfg.moe
        .with_context(|| format!("{arch} requires MoE metadata"))?;

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "output_norm.weight".into(),
        "output.weight".into(),
    ];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            required.push(p(n));
        }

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
            required.push(q_name);
            required.push(k_name);
            required.push(v_name);
        }

        let qkv_bias = p("attn_qkv.bias");
        if present.contains(qkv_bias.as_str()) {
            bail!("{arch}: {qkv_bias} (fused QKV bias) is not supported");
        }
        if cfg.qkv_bias {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                required.push(p(n));
            }
        }
    }

    if let Some(missing) = required.iter().find(|n| !present.contains(n.as_str())) {
        bail!("{arch}: {missing} is missing");
    }

    let known: std::collections::HashSet<&str> = required.iter().map(String::as_str).collect();
    let is_skipped_mtp = |name: &str| -> bool {
        if cfg.n_layer_nextn == 0 {
            return false;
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
