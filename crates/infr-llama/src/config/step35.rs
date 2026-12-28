//! StepFun Step-3.5-Flash (`step35`): SWA pattern, per-layer head counts, MoE gating/width, and
//! trunk tensor inventory checks matching `llama.cpp/src/models/step35.cpp`.

use super::Config;
use super::dimensions::{
    kv_heads_dimension, model_number, positive_model_dimension, read_kv_heads_key,
};
use crate::{check_per_layer_len, meta_bool, meta_f64, meta_u8, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Parse `{arch}.attention.sliding_window_pattern` (`is_swa_impl`), which `step35.cpp` reads
/// as a required array of bools (or 0/1 ints in `llama_model_loader::get_arr`) over `n_layer_all`
/// blocks, keeping the `n_layer` trunk entries.
pub(super) fn step35_swa_pattern(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_layer: usize,
) -> Result<Vec<bool>> {
    let arr = g
        .metadata()
        .get(key)
        .and_then(MetaValue::as_arr)
        .with_context(|| format!("{key} missing or not an array"))?;
    check_per_layer_len(key, arr.len(), n_layer_all)?;
    let mut swa = Vec::with_capacity(n_layer);
    for (il, v) in arr[..n_layer].iter().enumerate() {
        let b = match v {
            MetaValue::Bool(b) => *b,
            MetaValue::U64(n) => *n != 0,
            MetaValue::I64(n) if *n >= 0 => *n != 0,
            other => bail!(
                "{key}[{il}] is {}, expected a bool or non-negative integer",
                meta_value_kind(other)
            ),
        };
        swa.push(b);
    }
    Ok(swa)
}

/// Parse `{arch}.attention.head_count` for `step35` (scalar or per-layer array over
/// `n_layer_all` blocks), returning `(n_head_full, n_head_swa, head_count_0)`.
///
/// Full-attention layers must agree on one query head count and sliding-window layers on one
/// query head count (real `Step-3.5-Flash` uses 64 on full layers and 96 on SWA layers).
pub(super) fn step35_head_counts(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    swa_layers: &[bool],
) -> Result<(usize, usize, usize)> {
    let val = g
        .metadata()
        .get(key)
        .with_context(|| format!("{key} missing"))?;
    let Some(arr) = val.as_arr() else {
        let raw = val.as_u64().with_context(|| {
            format!(
                "{key} is {}, expected an integer or array",
                meta_value_kind(val)
            )
        })?;
        let nh = positive_model_dimension(key, raw)?;
        return Ok((nh, nh, nh));
    };
    check_per_layer_len(key, arr.len(), n_layer_all)?;
    let mut full: Option<usize> = None;
    let mut swa: Option<usize> = None;
    let mut first_layer = None;
    for (il, (v, &is_swa)) in arr.iter().zip(swa_layers).enumerate() {
        let entry = format!("{key}[{il}]");
        let raw = match v {
            MetaValue::I64(n) if *n < 0 => bail!("{entry} must be positive"),
            other => other
                .as_u64()
                .with_context(|| format!("{entry} must be an integer"))?,
        };
        let nh = positive_model_dimension(&entry, raw)?;
        if first_layer.is_none() {
            first_layer = Some(nh);
        }
        let (kind, slot) = if is_swa {
            ("sliding-window", &mut swa)
        } else {
            ("full-attention", &mut full)
        };
        match *slot {
            Some(prev) if prev != nh => bail!(
                "{entry} = {nh}: {kind} layers with {prev} and {nh} query heads are not supported"
            ),
            _ => *slot = Some(nh),
        }
    }
    let full = full
        .or(swa)
        .with_context(|| format!("{key}: no trunk layers"))?;
    let swa = swa.unwrap_or(full);
    Ok((full, swa, first_layer.unwrap_or(full)))
}

/// Parse `{arch}.attention.head_count_kv` for `step35`, validating per-layer divisibility
/// against that layer's own query head count (`n_head_swa` for SWA layers, `n_head_full` for
/// full layers). Returns `(n_kv_full, n_kv_swa)`.
pub(super) fn step35_kv_heads(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    swa_layers: &[bool],
    head_key: &str,
    n_head_full: usize,
    n_head_swa: usize,
) -> Result<(usize, usize)> {
    if g.metadata().get(key).is_none() {
        return Ok((n_head_full, n_head_swa));
    }
    let values = match read_kv_heads_key(g, key, n_layer_all, head_key, n_head_full)? {
        super::dimensions::KvHeadsKey::Uniform(heads) => {
            if !n_head_swa.is_multiple_of(heads) {
                bail!("{key} = {heads} does not divide {head_key} (SWA) = {n_head_swa}");
            }
            return Ok((heads, heads));
        }
        super::dimensions::KvHeadsKey::PerLayer(values) => values,
    };
    let mut full: Option<usize> = None;
    let mut swa: Option<usize> = None;
    for (il, (value, &is_swa)) in values.iter().zip(swa_layers).enumerate() {
        let entry = format!("{key}[{il}]");
        let nh = if is_swa { n_head_swa } else { n_head_full };
        let heads = kv_heads_dimension(&entry, value, "an integer", head_key, nh)?;
        let (kind, slot) = if is_swa {
            ("sliding-window", &mut swa)
        } else {
            ("full-attention", &mut full)
        };
        match *slot {
            Some(prev) if prev != heads => bail!(
                "{entry} = {heads}: {kind} layers with {prev} and {heads} KV heads are not supported"
            ),
            _ => *slot = Some(heads),
        }
    }
    let full = full.or(swa).unwrap_or(n_head_full);
    Ok((full, swa.unwrap_or(full)))
}

/// Detect which trunk layers of a `step35` file are MoE (`blk.{l}.ffn_gate_inp.weight` present),
/// matching `step35.cpp`'s `model.layers[il].ffn_gate_inp == nullptr` check.
pub(super) fn step35_moe_layers(g: &Gguf, n_layer: usize) -> Vec<bool> {
    (0..n_layer)
        .map(|l| {
            let name = format!("blk.{l}.ffn_gate_inp.weight");
            g.tensors().iter().any(|t| t.name == name)
        })
        .collect()
}

/// Parse `{arch}.expert_feed_forward_length` for `step35` (required scalar or uniform array over
/// `n_layer_all` blocks, matching `step35.cpp`'s `get_key_or_arr(..., n_layer_all)`).
pub(super) fn step35_expert_ff(g: &Gguf, key: &str, n_layer_all: usize) -> Result<usize> {
    let value = g
        .metadata()
        .get(key)
        .with_context(|| format!("{key} missing"))?;
    if let Some(arr) = value.as_arr() {
        check_per_layer_len(key, arr.len(), n_layer_all)?;
        let mut widths = Vec::with_capacity(arr.len());
        for (i, v) in arr.iter().enumerate() {
            let w = match v {
                MetaValue::U64(n) => *n,
                MetaValue::I64(n) if *n >= 0 => *n as u64,
                MetaValue::I64(n) => {
                    bail!("{key}[{i}] is negative ({n}), expected a non-negative integer")
                }
                other => bail!(
                    "{key}[{i}] is {}, not a non-negative integer",
                    meta_value_kind(other)
                ),
            };
            widths.push(model_number(&format!("{key}[{i}]"), w)?);
        }
        if let Some(&first) = widths.first()
            && widths.iter().any(|&w| w != first)
        {
            bail!(
                "{key} = {widths:?}: infr runs one expert width for every layer, and llama.cpp \
                 sizes every layer's experts from the first entry"
            );
        }
        return Ok(widths.first().copied().unwrap_or(0));
    }
    let width = value
        .as_u64()
        .with_context(|| format!("{key} is not an integer"))?;
    model_number(key, width)
}

/// Read `step35` MoE gating parameters: `(gating, norm_w, scale)`.
/// `step35.cpp` defaults absent/`0` `expert_gating_func` to `SIGMOID` (`2`).
pub(super) fn step35_moe_gating(
    g: &Gguf,
    arch: &str,
) -> Result<(infr_core::graph::MoeGating, bool, f32)> {
    let mk = |k: &str| format!("{arch}.{k}");
    let gf_key = mk("expert_gating_func");
    let gf = meta_u8(g, &gf_key)?.unwrap_or(0);
    let gating = match gf {
        0 | 2 => infr_core::graph::MoeGating::Sigmoid,
        1 => infr_core::graph::MoeGating::Softmax,
        4 => infr_core::graph::MoeGating::SqrtSoftplus,
        other => bail!("{gf_key} = {other} is not supported"),
    };
    let norm_w = meta_bool(g, &mk("expert_weights_norm"))?.unwrap_or(false);
    let scale = meta_f64(g, &mk("expert_weights_scale"))?
        .filter(|&s| s != 0.0)
        .unwrap_or(1.0) as f32;
    Ok((gating, norm_w, scale))
}

/// Validate `step35` metadata invariants and trunk tensor inventory against `step35.cpp`.
/// Trailing NextN/MTP blocks (`blk.{n_layer..n_layer + n_layer_nextn}.*`) are cleanly skipped.
pub(super) fn step35_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::STEP35;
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
    let val_swa_key = mk("attention.value_length_swa");
    if let Some(v) = meta_u64(g, &val_swa_key)?
        && v != cfg.head_dim_swa as u64
    {
        bail!(
            "{val_swa_key} = {v} differs from SWA key width {}: {arch} requires equal Q/K/V head dims",
            cfg.head_dim_swa
        );
    }

    let grp_key = mk("expert_group_count");
    if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
        bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
    }

    if let Some(bad) = cfg
        .swiglu_clamp_exp
        .iter()
        .chain(&cfg.swiglu_clamp_shexp)
        .find(|&&v| !v.is_finite() || v < 0.0)
    {
        bail!("{arch}: SwiGLU clamp limit {bad} must be finite and non-negative");
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "output_norm.weight".into(),
        "output.weight".into(),
    ];
    let mut optional: Vec<String> = vec!["rope_freqs.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_norm.weight",
        ] {
            required.push(p(n));
        }
        for n in [
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "attn_gate.weight",
        ] {
            optional.push(p(n));
        }
        if cfg.qkv_bias {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                required.push(p(n));
            }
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
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                required.push(p(n));
            }
        }
    }

    if let Some(missing) = required.iter().find(|n| !present.contains(n.as_str())) {
        bail!("{arch}: {missing} is missing");
    }

    let is_nextn_tensor = |name: &str| -> bool {
        let Some(rest) = name.strip_prefix("blk.") else {
            return false;
        };
        let Some((idx, _)) = rest.split_once('.') else {
            return false;
        };
        idx.parse::<usize>()
            .ok()
            .is_some_and(|l| l >= cfg.n_layer && l < cfg.n_layer + cfg.n_layer_nextn)
    };

    let known: std::collections::HashSet<&str> = required
        .iter()
        .chain(&optional)
        .map(String::as_str)
        .collect();
    let mut extra: Vec<&str> = present
        .iter()
        .copied()
        .filter(|n| {
            !known.contains(n)
                && !is_nextn_tensor(n)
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
