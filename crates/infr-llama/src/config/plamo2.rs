//! Preferred Networks PLaMo-2 (`plamo2`): hyperparameter invariants and tensor inventory
//! validation matching `llama.cpp/src/models/plamo2.cpp`.

use super::Config;
use crate::meta_u64;
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Validate `plamo2` invariants, SSM/attention/FFN geometry, and tensor inventory against
/// `llama.cpp/src/models/plamo2.cpp`.
pub(super) fn plamo2_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::PLAMO2;
    let mk = |k: &str| format!("{arch}.{k}");

    let has_attn = (0..cfg.n_layer).any(|l| !cfg.is_mamba2_layer(l));
    if has_attn {
        let val_key = mk("attention.value_length");
        if let Some(v) = meta_u64(g, &val_key)?
            && v != cfg.head_dim as u64
        {
            bail!(
                "{val_key} = {v} differs from key width {}: {arch} requires equal Q/K/V head dims",
                cfg.head_dim
            );
        }
    }

    if cfg.ssm_n_group != 0 {
        bail!(
            "{} = {}: {arch} requires ssm.group_count == 0",
            mk("ssm.group_count"),
            cfg.ssm_n_group
        );
    }
    if cfg.ssm_d_conv < 2 {
        bail!(
            "{} = {}: Mamba-2 conv kernel must be at least 2",
            mk("ssm.conv_kernel"),
            cfg.ssm_d_conv
        );
    }
    if !cfg.ssm_d_inner.is_multiple_of(cfg.ssm_dt_rank) {
        bail!(
            "{} ({}) must be a multiple of {} ({})",
            mk("ssm.inner_size"),
            cfg.ssm_d_inner,
            mk("ssm.time_step_rank"),
            cfg.ssm_dt_rank
        );
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let optional: Vec<String> = vec!["output.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        if cfg.layer_n_ff(l) == 0 {
            bail!(
                "{arch}: layer {l} requires a positive {}",
                mk("feed_forward_length")
            );
        }

        required.push(p("attn_norm.weight"));
        if cfg.is_mamba2_layer(l) {
            for n in [
                "ssm_in.weight",
                "ssm_conv1d.weight",
                "ssm_x.weight",
                "ssm_dt.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_d",
                "ssm_out.weight",
                "ssm_dt_norm",
                "ssm_b_norm",
                "ssm_c_norm",
            ] {
                required.push(p(n));
            }
        } else {
            for n in [
                "attn_qkv.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "attn_output.weight",
            ] {
                required.push(p(n));
            }
        }

        for n in [
            "post_attention_norm",
            "ffn_norm.weight",
            "ffn_down.weight",
            "ffn_up.weight",
            "post_ffw_norm",
        ] {
            required.push(p(n));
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
            "{arch}: {first} is not a tensor this layer layout uses ({} unexpected)",
            extra.len()
        );
    }

    Ok(())
}
