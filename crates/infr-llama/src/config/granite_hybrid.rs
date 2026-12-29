//! IBM Granite Hybrid (`granitehybrid`, e.g. Granite 4.0 H Micro / Tiny / Small): hybrid
//! Mamba-2 + GQA attention (with `rope.scaling.finetuned` NoPE toggle and optional `rope_freqs`),
//! dense SiLU or softmax-gated MoE + optional plain-summed shared expert, and Granite's four
//! scale factors (`embedding_scale`, `residual_scale`, `attention.scale`, `logit_scale`), matching
//! `llama.cpp/src/models/granite-hybrid.cpp`.

use super::dimensions::{kv_heads_count, model_number, positive_model_dimension};
use super::{ArchCtx, Config};
use crate::{check_per_layer_len, meta_f64, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Parse `{arch}.attention.head_count` (scalar or uniform per-layer array) for `granitehybrid`.
pub(super) fn granite_hybrid_head_count(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_layer: usize,
) -> Result<usize> {
    let val = g
        .metadata()
        .get(key)
        .with_context(|| format!("{key} missing"))?;
    let Some(arr) = val.as_arr() else {
        let raw = meta_u64(g, key)?.expect("scalar value checked above");
        return positive_model_dimension(key, raw);
    };
    check_per_layer_len(key, arr.len(), n_layer_all)?;
    let mut uniform: Option<usize> = None;
    for (il, v) in arr.iter().take(n_layer).enumerate() {
        let entry = format!("{key}[{il}]");
        let raw = match v {
            MetaValue::U64(n) => *n,
            MetaValue::I64(n) if *n >= 0 => *n as u64,
            MetaValue::I64(n) => bail!("{entry} must be non-negative (got {n})"),
            other => bail!("{entry} is {}, expected an integer", meta_value_kind(other)),
        };
        let nh = positive_model_dimension(&entry, raw)?;
        match uniform {
            Some(prev) if prev != nh => bail!(
                "{entry} = {nh} differs from earlier layer ({prev}); heterogeneous head counts \
                 are not supported"
            ),
            _ => uniform = Some(nh),
        }
    }
    uniform.with_context(|| format!("{key} has no trunk layers"))
}

/// Parse `{arch}.attention.head_count_kv` (absent, scalar, or `n_layer_all` array) for
/// `granitehybrid`, returning `(n_kv, mamba2_layers)` where `0` marks a Mamba-2 recurrent layer
/// (`granite-hybrid.cpp`: `is_recr_impl[i] = n_head_kv(i) == 0`).
pub(super) fn granite_hybrid_layer_kinds(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_layer: usize,
    head_key: &str,
    n_head: usize,
) -> Result<(usize, Vec<bool>)> {
    let Some(val) = g.metadata().get(key) else {
        return Ok((n_head, vec![false; n_layer]));
    };
    if let Some(arr) = val.as_arr() {
        check_per_layer_len(key, arr.len(), n_layer_all)?;
        let mut mamba2_layers = Vec::with_capacity(n_layer);
        let mut uniform_kv: Option<usize> = None;
        for (il, v) in arr.iter().take(n_layer).enumerate() {
            let entry = format!("{key}[{il}]");
            let raw = match v {
                MetaValue::U64(n) => *n,
                MetaValue::I64(n) if *n >= 0 => *n as u64,
                MetaValue::I64(n) => bail!("{entry} must be non-negative (got {n})"),
                other => bail!("{entry} is {}, expected an integer", meta_value_kind(other)),
            };
            if raw == 0 {
                mamba2_layers.push(true);
            } else {
                let nkv = kv_heads_count(&entry, raw, head_key, n_head)?;
                match uniform_kv {
                    Some(prev) if prev != nkv => bail!(
                        "{entry} = {nkv} differs from earlier attention layer ({prev}); \
                         heterogeneous KV head counts are not supported"
                    ),
                    _ => uniform_kv = Some(nkv),
                }
                mamba2_layers.push(false);
            }
        }
        return Ok((uniform_kv.unwrap_or(1), mamba2_layers));
    }
    let raw = meta_u64(g, key)?.expect("scalar value checked above");
    if raw == 0 {
        return Ok((1, vec![true; n_layer]));
    }
    let nkv = kv_heads_count(key, raw, head_key, n_head)?;
    Ok((nkv, vec![false; n_layer]))
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ArchCtx<'_> {
    /// Granite's four optional float scales: `(embedding_scale, residual_scale, attention_scale,
    /// logit_scale)`. `0.0` means absent/unscaled (`granite-hybrid.cpp`).
    pub(super) fn granite_hybrid_scales(&self) -> Result<(f32, f32, f32, f32)> {
        if !self.granite_hybrid {
            return Ok((0.0, 0.0, 0.0, 0.0));
        }
        let read_scale = |k: &str| -> Result<f32> {
            let key = self.mk(k);
            let Some(v) = meta_f64(self.g, &key)? else {
                return Ok(0.0);
            };
            let s = v as f32;
            if !s.is_finite() {
                bail!("{key} = {v} must be finite");
            }
            Ok(s)
        };
        Ok((
            read_scale("embedding_scale")?,
            read_scale("residual_scale")?,
            read_scale("attention.scale")?,
            read_scale("logit_scale")?,
        ))
    }
}

/// Validate `granitehybrid` invariants, SSM/attention/MoE geometry, and tensor inventory against
/// `llama.cpp/src/models/granite-hybrid.cpp`.
pub(super) fn granite_hybrid_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::GRANITE_HYBRID;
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

    if cfg.ssm_d_inner != 2 * cfg.n_embd {
        bail!(
            "{} ({}) must equal 2 * {} ({}) on {arch}",
            mk("ssm.inner_size"),
            cfg.ssm_d_inner,
            mk("embedding_length"),
            2 * cfg.n_embd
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

    if let Some(mc) = cfg.moe {
        if mc.n_ff_exp == 0 {
            bail!(
                "{}: MoE expert FFN width ({}) must be positive",
                arch,
                mk("feed_forward_length")
            );
        }
        if let Some((l, ff)) = (0..cfg.n_layer)
            .map(|l| (l, cfg.layer_n_ff(l)))
            .find(|&(_, ff)| ff != mc.n_ff_exp)
        {
            bail!(
                "{}[{l}] = {ff} differs from layer 0 ({}): {arch} MoE requires uniform expert \
                 FFN width",
                mk("feed_forward_length"),
                mc.n_ff_exp
            );
        }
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
        required.push(p("ffn_norm.weight"));

        if cfg.is_mamba2_layer(l) {
            for n in [
                "ssm_in.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_d",
                "ssm_norm.weight",
                "ssm_out.weight",
            ] {
                required.push(p(n));
            }
            optional.push(p("ssm_conv1d.bias"));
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
            required.push(p("attn_output.weight"));
            optional.push(p("attn_output.bias"));
        }

        if cfg.moe.is_some() {
            for n in [
                "ffn_gate_inp.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                required.push(p(n));
            }
            optional.push(p("ffn_gate_exps.weight"));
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
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                required.push(p(n));
            }
            for n in ["ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"] {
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
            "{arch}: {first} is not a tensor this layer layout uses ({} unexpected)",
            extra.len()
        );
    }

    Ok(())
}

/// Granite Hybrid expert FFN width from `feed_forward_length` (the layer-0 value, matching
/// `llama.cpp/src/models/granite-hybrid.cpp`'s `hparams.n_ff()`).
pub(super) fn granite_hybrid_expert_ff(n_ff_layers: &[usize], key: &str) -> Result<usize> {
    let raw = n_ff_layers.first().copied().unwrap_or(0);
    model_number(key, raw as u64)
}
