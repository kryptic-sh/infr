//! Invariant checks and tensor inventory validation for `dream`, `llada`, and `llada-moe`,
//! matching `llama.cpp/src/models/{dream,llada,llada-moe}.cpp`.

use super::Config;
use super::dimensions::positive_model_dimension;
use crate::{meta_bool, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Validate metadata invariants and required/optional tensor inventory for `dream`, `llada`, and
/// `llada-moe`.
pub(super) fn dream_llada_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = if cfg.llada_moe {
        crate::arch::LLADA_MOE
    } else if cfg.llada {
        crate::arch::LLADA
    } else {
        crate::arch::DREAM
    };
    let mk = |k: &str| format!("{arch}.{k}");

    if meta_bool(g, &mk("attention.causal"))? == Some(true) {
        bail!(
            "{} = true is not supported on {arch} (bidirectional diffusion attention)",
            mk("attention.causal")
        );
    }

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
            "{arch}: rope.dimension_count ({}) must equal key head width ({})",
            cfg.rope_dim,
            cfg.head_dim
        );
    }

    if (cfg.dream || cfg.llada_moe) && cfg.n_head * cfg.head_dim != cfg.n_embd {
        bail!(
            "{arch}: {} ({}) * head_dim ({}) = {} differs from {} ({})",
            mk("attention.head_count"),
            cfg.n_head,
            cfg.head_dim,
            cfg.n_head * cfg.head_dim,
            mk("embedding_length"),
            cfg.n_embd,
        );
    }

    if cfg.llada_moe {
        let mc = cfg
            .moe
            .ok_or_else(|| anyhow::anyhow!("{arch}: missing MoE configuration"))?;
        if mc.n_ff_exp == 0 {
            bail!("{arch}: expert_feed_forward_length must be positive");
        }
    } else {
        if cfg.moe.is_some() {
            bail!("{arch}: routed MoE experts are not supported on {arch}");
        }
        if cfg.n_ff == 0 {
            bail!("{arch}: {} must be positive", mk("feed_forward_length"));
        }
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let mut optional: Vec<String> = Vec::new();

    if cfg.llada_moe {
        required.push("output.weight".into());
    } else {
        optional.push("output.weight".into());
    }
    if cfg.dream {
        optional.push("output.bias".into());
    }
    if cfg.llada {
        optional.push("rope_freqs.weight".into());
    }

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        required.push(p("attn_norm.weight"));
        required.push(p("attn_output.weight"));
        required.push(p("ffn_norm.weight"));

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
                "{arch}: {qkv_name} cannot appear beside split {q_name}/{k_name}/{v_name} on layer {l}"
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
            optional.push(qkv_bias);
        } else if cfg.qkv_bias {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                required.push(p(n));
            }
        }

        if cfg.llada {
            optional.push(p("attn_output.bias"));
            optional.push(p("ffn_gate.bias"));
            optional.push(p("ffn_up.bias"));
            optional.push(p("ffn_down.bias"));
        }

        if cfg.llada_moe {
            for n in [
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                required.push(p(n));
            }
        } else {
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                required.push(p(n));
            }
        }
    }

    if let Some(missing) = required.iter().find(|n| !present.contains(n.as_str())) {
        bail!("{arch}: {missing} is missing");
    }

    let known: std::collections::HashSet<&str> = required
        .iter()
        .chain(optional.iter())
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
            "{arch}: {first} is not a tensor this layer layout uses ({} unexpected)",
            extra.len()
        );
    }

    Ok(())
}
