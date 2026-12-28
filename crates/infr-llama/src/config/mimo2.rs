//! Xiaomi MiMo-V2 (`mimo2`): per-layer SWA pattern, SWA KV heads, attention value scale,
//! dense/MoE layer detection, and tensor/hparam validation matching
//! `llama.cpp/src/models/mimo2.cpp`.

use super::ArchCtx;
use super::Config;
use super::dimensions::{
    KvHeadsKey, kv_heads_dimension, model_number, positive_model_dimension, read_kv_heads_key,
};
use crate::{check_per_layer_len, meta_bool, meta_f64, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Parse `{arch}.attention.sliding_window_pattern` (`n_layer_all` or `n_layer` bool/int entries)
/// into per-trunk-layer SWA flags (`true` = SWA, `false` = full attention).
pub(super) fn mimo2_swa_pattern(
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
    if arr.len() != n_layer_all && !(n_layer_all != n_layer && arr.len() == n_layer) {
        check_per_layer_len(key, arr.len(), n_layer_all)?;
    }
    let mut out = Vec::with_capacity(n_layer);
    for (il, v) in arr.iter().take(n_layer).enumerate() {
        let is_swa = match v {
            MetaValue::Bool(b) => *b,
            MetaValue::U64(n) => *n != 0,
            MetaValue::I64(n) if *n >= 0 => *n != 0,
            MetaValue::I64(n) => {
                bail!("{key}[{il}] is negative ({n}), expected a bool or non-negative integer")
            }
            other => bail!(
                "{key}[{il}] is {}, expected a bool or non-negative integer",
                meta_value_kind(other)
            ),
        };
        out.push(is_swa);
    }
    Ok(out)
}

/// Parse `{arch}.attention.head_count_kv` over trunk layers (`0..n_layer`) using `swa_layers` to
/// separate full-attention and SWA KV head counts: `(n_kv_full, n_kv_swa)`. Trailing NextN
/// entries are ignored.
pub(super) fn mimo2_kv_heads(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_layer: usize,
    swa_layers: &[bool],
    head_key: &str,
    n_head: usize,
) -> Result<(usize, usize)> {
    let values = match read_kv_heads_key(g, key, n_layer_all, head_key, n_head)? {
        KvHeadsKey::Uniform(heads) => return Ok((heads, heads)),
        KvHeadsKey::PerLayer(values) => values,
    };
    let (mut full, mut swa) = (None, None);
    for (layer, value) in values.iter().take(n_layer).enumerate() {
        let entry = format!("{key}[{layer}]");
        let heads = kv_heads_dimension(&entry, value, "an integer", head_key, n_head)?;
        let (kind, count) = if swa_layers[layer] {
            ("sliding-window", &mut swa)
        } else {
            ("full-attention", &mut full)
        };
        match *count {
            Some(first) if first != heads => bail!(
                "{entry} = {heads}: {kind} layers with {first} and {heads} KV heads are not \
                 supported"
            ),
            _ => *count = Some(heads),
        }
    }
    let full = full.or(swa).unwrap_or(n_head);
    Ok((full, swa.unwrap_or(full)))
}

/// Parse `{arch}.expert_feed_forward_length` (required scalar or uniform array of `n_layer_all`
/// entries, matching `mimo2.cpp::load_arch_hparams` and `hparams.n_ff_exp()`).
pub(super) fn mimo2_expert_ff(g: &Gguf, key: &str, n_layer_all: usize) -> Result<usize> {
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
            bail!("{key} = {widths:?}: infr runs one expert width for every layer");
        }
        return widths
            .first()
            .copied()
            .with_context(|| format!("{key} array is empty"));
    }
    let width = value
        .as_u64()
        .with_context(|| format!("{key} is not an integer"))?;
    model_number(key, width)
}

/// Per-trunk-layer dense FFN flags: `true` when `blk.{l}.ffn_gate_inp.weight` is absent, matching
/// `mimo2.cpp`'s `if (model.layers[il].ffn_gate_inp == nullptr)` branch.
pub(super) fn mimo2_dense_layers(g: &Gguf, n_layer: usize) -> Vec<bool> {
    (0..n_layer)
        .map(|l| {
            let name = format!("blk.{l}.ffn_gate_inp.weight");
            !g.tensors().iter().any(|t| t.name == name)
        })
        .collect()
}

/// Refuse `mimo2` configurations with group-limited routing (`expert_group_count > 1`) or an
/// unapplied `expert_weights_scale` (not read by `mimo2.cpp`).
pub(super) fn check_mimo2_moe_keys(g: &Gguf, arch: &str) -> Result<()> {
    let grp_key = format!("{arch}.expert_group_count");
    if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
        bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
    }
    let scale_key = format!("{arch}.expert_weights_scale");
    if let Some(s) = meta_f64(g, &scale_key)?
        && s != 0.0
        && s != 1.0
    {
        bail!("{scale_key} = {s}: mimo2 does not read expert_weights_scale");
    }
    Ok(())
}

impl ArchCtx<'_> {
    /// `mimo2` attention output value scale (`{arch}.attention.value_scale`), or `0.0` when
    /// disabled (absent, `0.0`, or `1.0`) and on every other arch.
    pub(super) fn mimo2_value_scale(&self) -> Result<f32> {
        if !self.mimo2 {
            return Ok(0.0);
        }
        let key = self.mk("attention.value_scale");
        let Some(v) = meta_f64(self.g, &key)? else {
            return Ok(0.0);
        };
        let v = v as f32;
        if !v.is_finite() {
            bail!("{key} = {v} is not finite");
        }
        Ok(if v == 1.0 || v == 0.0 { 0.0 } else { v })
    }
}

/// Validate `mimo2` invariants, head dimensions, required/optional tensors, and skip trailing
/// NextN blocks (`blk.{n_layer..n_layer + n_layer_nextn}`).
pub(super) fn mimo2_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::MIMO2;
    let mk = |k: &str| format!("{arch}.{k}");

    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }

    for sub in [
        "attention.value_length",
        "attention.key_length_swa",
        "attention.value_length_swa",
    ] {
        let key = mk(sub);
        if let Some(raw) = meta_u64(g, &key)? {
            let v = positive_model_dimension(&key, raw)?;
            if v != cfg.head_dim {
                bail!(
                    "{key} = {v} differs from the key width {}: {arch} requires uniform head \
                     dimensions",
                    cfg.head_dim
                );
            }
        }
    }

    if cfg.mimo2_dense_layers.iter().any(|&dense| !dense) && cfg.moe.is_none() {
        bail!(
            "{} missing: MoE layer requires expert_count",
            mk("expert_count")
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
        for n in ["attn_norm.weight", "attn_output.weight", "ffn_norm.weight"] {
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
        optional.push(p("attn_sinks.weight"));

        if cfg.mimo2_dense_layers[l] {
            if cfg.layer_n_ff(l) == 0 {
                bail!(
                    "{} must be positive for dense layer {l}",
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
            ] {
                required.push(p(n));
            }
            optional.push(p("exp_probs_b.bias"));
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
        if cfg.n_layer_nextn == 0 {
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
