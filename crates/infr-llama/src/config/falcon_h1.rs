//! TII Falcon-H1 (`falcon-h1`): hyperparameter invariants and tensor inventory validation matching
//! `llama.cpp/src/models/falcon-h1.cpp`.

use super::Config;
use crate::{meta_bool, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Validate `falcon-h1` invariants, SSM/attention/FFN geometry, and tensor inventory against
/// `llama.cpp/src/models/falcon-h1.cpp`.
pub(super) fn falcon_h1_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::FALCON_H1;
    let mk = |k: &str| format!("{arch}.{k}");

    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }

    let val_key = mk("attention.value_length");
    if let Some(v) = meta_u64(g, &val_key)?
        && v != cfg.head_dim as u64
    {
        bail!(
            "{val_key} = {v} differs from key width {}: {arch} requires equal Q/K/V head dims",
            cfg.head_dim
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
    if !cfg.ssm_d_inner.is_multiple_of(cfg.ssm_n_group) {
        bail!(
            "{} ({}) must be a multiple of {} ({})",
            mk("ssm.inner_size"),
            cfg.ssm_d_inner,
            mk("ssm.group_count"),
            cfg.ssm_n_group
        );
    }
    if !cfg.ssm_dt_rank.is_multiple_of(cfg.ssm_n_group) {
        bail!(
            "{} ({}) must be a multiple of {} ({})",
            mk("ssm.time_step_rank"),
            cfg.ssm_dt_rank,
            mk("ssm.group_count"),
            cfg.ssm_n_group
        );
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let mut optional: Vec<String> = vec!["output.weight".into(), "rope_freqs.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        if cfg.layer_n_ff(l) == 0 {
            bail!(
                "{arch}: layer {l} requires a positive {}",
                mk("feed_forward_length")
            );
        }

        required.push(p("attn_norm.weight"));
        // `falcon-h1.cpp` creates `ffn_norm` via `tn(LLM_TENSOR_FFN_NORM, i)` without `.weight`.
        required.push(p("ffn_norm"));

        for n in [
            "ssm_in.weight",
            "ssm_conv1d.weight",
            "ssm_dt.bias",
            "ssm_a",
            "ssm_d",
            "ssm_out.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            required.push(p(n));
        }
        for n in [
            "ssm_conv1d.bias",
            "ssm_norm.weight",
            "attn_output.bias",
            "ffn_gate.bias",
            "ffn_up.bias",
            "ffn_down.bias",
        ] {
            optional.push(p(n));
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
                "{arch}: {qkv_name} cannot appear beside split {q_name}/{k_name}/{v_name} \
                 on layer {l}"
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
