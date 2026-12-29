//! Zonos3 TTS backbone (`zonos3`): hybrid gated-DeltaNet + NORM-RoPE GQA attention,
//! cross-layer residual attention (`attn_res_*`), leading dense SiLU blocks + LatentMoE with
//! `SoftmaxWeight` gating, and metadata/tensor validation (`llama.cpp/src/models/zonos3.cpp`).

use super::Config;
use super::dimensions::{KvHeadsKey, kv_head_count, positive_model_dimension, read_kv_heads_key};
use super::glm_dsa::glm_dsa_expert_ff;
use crate::{check_per_layer_len, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Resolve per-trunk-layer recurrent (gated-DeltaNet) flags for `zonos3`: reads
/// `{arch}.attention.recurrent_layers` first (`get_key_or_arr(..., n_layer_all, false)`), falling
/// back to `(i + 1) % full_attention_interval != 0` when absent (requiring positive
/// `full_attention_interval`).
pub(super) fn zonos3_recurrent_layers(
    g: &Gguf,
    arch: &str,
    n_layer_all: usize,
    n_layer: usize,
) -> Result<Vec<bool>> {
    let recr_key = format!("{arch}.attention.recurrent_layers");
    let flag = |loc: &str, v: &MetaValue| -> Result<bool> {
        match v {
            MetaValue::Bool(b) => Ok(*b),
            MetaValue::U64(n) => Ok(*n != 0),
            MetaValue::I64(n) if *n >= 0 => Ok(*n != 0),
            MetaValue::I64(n) => {
                bail!("{loc} is negative ({n}), expected a bool or non-negative integer")
            }
            other => bail!(
                "{loc} is {}, expected a bool or non-negative integer",
                meta_value_kind(other)
            ),
        }
    };

    if let Some(v) = g.metadata().get(&recr_key) {
        return match v {
            MetaValue::Arr(arr) => {
                check_per_layer_len(&recr_key, arr.len(), n_layer_all)?;
                arr[..n_layer]
                    .iter()
                    .enumerate()
                    .map(|(i, e)| flag(&format!("{recr_key}[{i}]"), e))
                    .collect()
            }
            other => Ok(vec![flag(&recr_key, other)?; n_layer]),
        };
    }

    let interval_key = format!("{arch}.full_attention_interval");
    let interval = meta_u64(g, &interval_key)?
        .with_context(|| format!("{interval_key} missing (and {recr_key} absent)"))?;
    let interval = positive_model_dimension(&interval_key, interval)?;
    Ok((0..n_layer)
        .map(|i| !(i + 1).is_multiple_of(interval))
        .collect())
}

/// Resolve `zonos3` KV head count over non-recurrent attention layers (`!recr[il]`). When all trunk
/// layers are recurrent, validates the metadata array/scalar shape and defaults `n_kv` to `n_head`.
pub(super) fn zonos3_kv_heads(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_layer: usize,
    recr: &[bool],
    head_key: &str,
    n_head: usize,
) -> Result<usize> {
    if recr.iter().any(|&r| !r) {
        return kv_head_count(
            g,
            key,
            n_layer_all,
            |il| il < n_layer && !recr[il],
            head_key,
            n_head,
        );
    }
    match read_kv_heads_key(g, key, n_layer_all, head_key, n_head)? {
        KvHeadsKey::Uniform(heads) => Ok(heads),
        KvHeadsKey::PerLayer(_) => Ok(n_head),
    }
}

/// Validate `zonos3` metadata invariants and per-layer tensors matching `zonos3.cpp`.
pub(super) fn zonos3_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::ZONOS3;
    let mk = |k: &str| format!("{arch}.{k}");

    if cfg.ssm_n_group != cfg.ssm_dt_rank {
        bail!(
            "{arch}: {} ({}) must equal {} ({})",
            mk("ssm.group_count"),
            cfg.ssm_n_group,
            mk("ssm.time_step_rank"),
            cfg.ssm_dt_rank
        );
    }
    let expected_inner = cfg
        .ssm_dt_rank
        .checked_mul(cfg.ssm_d_state)
        .with_context(|| format!("{arch}: ssm.time_step_rank * ssm.state_size overflows"))?;
    if cfg.ssm_d_inner != expected_inner {
        bail!(
            "{arch}: {} ({}) must equal {} ({}) * {} ({})",
            mk("ssm.inner_size"),
            cfg.ssm_d_inner,
            mk("ssm.time_step_rank"),
            cfg.ssm_dt_rank,
            mk("ssm.state_size"),
            cfg.ssm_d_state
        );
    }

    let val_len_key = mk("attention.value_length");
    if let Some(val_len) = meta_u64(g, &val_len_key)? {
        let val_len = positive_model_dimension(&val_len_key, val_len)?;
        if val_len != cfg.head_dim {
            bail!(
                "{arch}: {val_len_key} ({val_len}) must equal {} ({})",
                mk("attention.key_length"),
                cfg.head_dim
            );
        }
    }

    if cfg.moe_latent_size == 0 {
        bail!("{arch}: {} must be positive", mk("moe_latent_size"));
    }
    if cfg.moe.is_none() {
        let _ = glm_dsa_expert_ff(g, &mk("expert_feed_forward_length"), cfg.n_layer)?;
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "output_norm.weight".into(),
        "output_res_score.weight".into(),
    ];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn_res_score.weight",
            "ffn_res_score.weight",
        ] {
            required.push(p(n));
        }

        if cfg.is_zonos3_delta_layer(l) {
            for n in [
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_alpha.weight",
                "ssm_beta.weight",
                "ssm_norm.weight",
                "ssm_out.weight",
            ] {
                required.push(p(n));
            }
        } else {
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
                required.extend([q_name, k_name, v_name]);
            }
            for n in [
                "attn_output.weight",
                "attn_q_norm.weight",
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
            cfg.moe
                .with_context(|| format!("{arch}: layer {l} requires MoE metadata"))?;
            for n in [
                "ffn_gate_inp.weight",
                "exp_probs_b.bias",
                "ffn_latent_down.weight",
                "ffn_latent_up.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                required.push(p(n));
            }
        }
    }

    if let Some(missing) = required.iter().find(|n| !present.contains(n.as_str())) {
        bail!("{arch}: {missing} is missing");
    }

    let known: std::collections::HashSet<&str> = required.iter().map(String::as_str).collect();
    if let Some(extra) = g
        .tensors()
        .iter()
        .map(|t| t.name.as_str())
        .find(|n| !known.contains(n))
    {
        bail!("{arch}: unexpected tensor {extra}");
    }

    Ok(())
}

impl Config {
    /// Whether trunk layer `il` of a `zonos3` model is a gated-DeltaNet recurrent layer.
    pub(crate) fn is_zonos3_delta_layer(&self, il: usize) -> bool {
        self.zonos3
            && il < self.n_layer
            && self.zonos3_recr_layers.get(il).copied().unwrap_or(false)
    }
}
