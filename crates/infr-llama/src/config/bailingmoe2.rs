//! BailingMoe2 (`bailingmoe2`) and Dots1 (`dots1`) metadata invariant and tensor validation
//! matching `llama.cpp/src/models/bailingmoe2.cpp` and `src/models/dots1.cpp`.

use super::Config;
use super::dimensions::positive_model_dimension;
use crate::meta_u64;
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Validate shared and per-arch invariants plus required/optional tensor inventory for
/// `bailingmoe2` (`llama.cpp/src/models/bailingmoe2.cpp`) and `dots1`
/// (`llama.cpp/src/models/dots1.cpp`).
pub(super) fn bailingmoe2_dots1_checks(g: &Gguf, cfg: &Config, is_dots1: bool) -> Result<()> {
    let arch = if is_dots1 {
        crate::arch::DOTS1
    } else {
        crate::arch::BAILINGMOE2
    };
    let mk = |k: &str| format!("{arch}.{k}");

    let val_key = mk("attention.value_length");
    if let Some(raw) = meta_u64(g, &val_key)? {
        let v = positive_model_dimension(&val_key, raw)?;
        if v != cfg.head_dim {
            bail!(
                "{val_key} = {v} differs from key width {}: {arch} requires equal Q/K/V head dims",
                cfg.head_dim
            );
        }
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

    let grp_key = mk("expert_group_count");
    if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
        bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
    }

    cfg.moe
        .with_context(|| format!("{arch} requires MoE metadata"))?;

    if is_dots1 {
        if cfg.rope_dim != cfg.head_dim {
            bail!(
                "{}: {} ({}) must equal head width ({})",
                arch,
                mk("rope.dimension_count"),
                cfg.rope_dim,
                cfg.head_dim,
            );
        }
        if cfg.n_kv != cfg.n_head {
            bail!(
                "{}: {} ({}) must equal {} ({}) because dots1.cpp sizes K/V by head_count",
                arch,
                mk("attention.head_count_kv"),
                cfg.n_kv,
                mk("attention.head_count"),
                cfg.n_head,
            );
        }
    } else if cfg.n_head * cfg.head_dim != cfg.n_embd {
        bail!(
            "{}: {} * {} ({}) must equal {} ({}) because bailingmoe2.cpp sizes attn_qkv by embedding_length",
            arch,
            mk("attention.head_count"),
            mk("attention.key_length"),
            cfg.n_head * cfg.head_dim,
            mk("embedding_length"),
            cfg.n_embd,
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
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
        ] {
            required.push(p(n));
        }

        let qkv_name = p("attn_qkv.weight");
        if is_dots1 {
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
        } else {
            required.push(qkv_name);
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
            optional.push(p("exp_probs_b.bias"));
            if cfg.shexp_ff > 0 {
                for n in [
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    required.push(p(n));
                }
            }
        } else {
            if cfg.layer_n_ff(l) == 0 {
                bail!(
                    "{arch}: dense layer {l} requires a positive {}",
                    mk("feed_forward_length")
                );
            }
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
        .chain(&optional)
        .map(String::as_str)
        .collect();
    let is_skipped_mtp = |name: &str| -> bool {
        if is_dots1 || cfg.n_layer_nextn == 0 {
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
