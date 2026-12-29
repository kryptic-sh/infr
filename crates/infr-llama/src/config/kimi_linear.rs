//! Kimi-Linear (`kimi-linear` / Kimi-Linear-48B-A3B): KDA recurrent vs MLA layer layout,
//! hyperparameter checks, and required/optional tensor validation
//! (`ref/llama.cpp/src/models/kimi-linear.cpp`).

use super::Config;
use super::dimensions::{kv_heads_count, model_number};
use crate::{check_per_layer_len, meta_u64};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Resolve which trunk layers are KDA recurrent layers (`true`) vs MLA attention layers (`false`)
/// from `{arch}.attention.head_count_kv` (`kimi-linear.cpp`: `is_recr = n_head_kv(i) == 0`).
pub(super) fn kimi_linear_kda_layers(
    g: &Gguf,
    kv_key: &str,
    n_layer_all: usize,
    n_layer: usize,
    head_key: &str,
    n_head: usize,
) -> Result<Vec<bool>> {
    let Some(value) = g.metadata().get(kv_key) else {
        return Ok(vec![false; n_layer]);
    };
    let check_entry = |entry: &str, v: &MetaValue| -> Result<bool> {
        let count = match v {
            MetaValue::I64(n) if *n < 0 => bail!("{entry} must be non-negative (got {n})"),
            other => other
                .as_u64()
                .with_context(|| format!("{entry} must be an integer"))?,
        };
        if count == 0 {
            Ok(true)
        } else {
            let _ = kv_heads_count(entry, count, head_key, n_head)?;
            Ok(false)
        }
    };
    match value {
        MetaValue::Arr(values) => {
            check_per_layer_len(kv_key, values.len(), n_layer_all)?;
            (0..n_layer)
                .map(|il| check_entry(&format!("{kv_key}[{il}]"), &values[il]))
                .collect()
        }
        other => Ok(vec![check_entry(kv_key, other)?; n_layer]),
    }
}

/// Resolve the Kimi-Linear shared-expert FFN width: `n_ff_exp * n_expert_shared` when
/// `expert_shared_count > 0`, or `n_ff_exp` if `expert_shared_count == 0` and MoE layers carry
/// `ffn_gate_shexp.weight` (`kimi-linear.cpp`: `n_ff_exp * (n_expert_shared > 0 ? ... : 1)`).
pub(super) fn kimi_linear_shared_expert_ff(
    g: &Gguf,
    arch: &str,
    n_layer: usize,
    n_layer_dense_lead: usize,
    n_ff_exp: usize,
) -> Result<usize> {
    let key = format!("{arch}.expert_shared_count");
    let raw = meta_u64(g, &key)?.with_context(|| format!("{key} missing"))?;
    let n_shared = model_number(&key, raw)?;
    if n_shared > 0 {
        return model_number(
            &format!("{key} x expert_feed_forward_length"),
            n_ff_exp as u64 * n_shared as u64,
        );
    }
    let has_shexp = (n_layer_dense_lead..n_layer).any(|l| {
        let name = format!("blk.{l}.ffn_gate_shexp.weight");
        g.tensors().iter().any(|t| t.name == name)
    });
    Ok(if has_shexp { n_ff_exp } else { 0 })
}

/// Validate `kimi-linear` metadata invariants and per-layer KDA/MLA/dense/MoE tensors matching
/// `ref/llama.cpp/src/models/kimi-linear.cpp`.
pub(super) fn kimi_linear_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::KIMI_LINEAR;
    let mk = |k: &str| format!("{arch}.{k}");

    cfg.moe.context("kimi-linear requires MoE metadata")?;
    let grp_key = mk("expert_group_count");
    if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
        bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
    }
    if cfg.kda_head_dim == 0 {
        bail!("{} missing or zero", mk("kda.head_dim"));
    }
    if cfg.ssm_d_conv == 0 {
        bail!("{} missing or zero", mk("ssm.conv_kernel"));
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let optional: Vec<String> = vec!["output.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        required.push(p("attn_norm.weight"));
        required.push(p("ffn_norm.weight"));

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
                    "{arch}: {qkv_name} cannot appear beside split {q_name}/{k_name}/{v_name} on layer {l}"
                );
            }
            if has_qkv {
                required.push(qkv_name);
            } else {
                required.extend([q_name, k_name, v_name]);
            }
            for n in [
                "ssm_conv1d_q.weight",
                "ssm_conv1d_k.weight",
                "ssm_conv1d_v.weight",
                "ssm_f_a.weight",
                "ssm_f_b.weight",
                "ssm_beta.weight",
                "ssm_a",
                "ssm_dt.bias",
                "ssm_g_a.weight",
                "ssm_g_b.weight",
                "ssm_norm.weight",
                "attn_output.weight",
            ] {
                required.push(p(n));
            }
        } else {
            for forbidden in ["attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight"] {
                let name = p(forbidden);
                if present.contains(name.as_str()) {
                    bail!("{arch}: {name} (Q-LoRA MLA) is not supported on {arch}");
                }
            }
            let kv_b_name = p("attn_kv_b.weight");
            if present.contains(kv_b_name.as_str())
                && (!present.contains(p("attn_k_b.weight").as_str())
                    || !present.contains(p("attn_v_b.weight").as_str()))
            {
                bail!(
                    "{arch}: {kv_b_name} without attn_k_b.weight/attn_v_b.weight (legacy unabsorbed MLA KV cache) is not supported"
                );
            }
            for n in [
                "attn_q.weight",
                "attn_kv_a_mqa.weight",
                "attn_kv_a_norm.weight",
                "attn_k_b.weight",
                "attn_v_b.weight",
                "attn_output.weight",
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
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "exp_probs_b.bias",
            ] {
                required.push(p(n));
            }
            if cfg.shexp_ff > 0 {
                for n in [
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    required.push(p(n));
                }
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
