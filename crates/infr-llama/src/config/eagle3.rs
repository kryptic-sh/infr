//! Invariant checks and tensor inventory validation for `eagle3`, matching
//! `llama.cpp/src/models/eagle3.cpp`.

use super::Config;
use super::dimensions::model_number;
use crate::{md_arr, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_core::tensor::DType;
use infr_gguf::Gguf;

/// Parse `eagle3.target_layers` (required array of exactly 3 non-negative integers).
pub(super) fn parse_eagle3_target_layers(g: &Gguf, key: &str) -> Result<Vec<u32>> {
    let arr = md_arr(g.metadata(), key)?.with_context(|| format!("{key} missing"))?;
    if arr.len() != 3 {
        bail!("{key} has {} entries, eagle3 requires exactly 3", arr.len());
    }
    let mut out = Vec::with_capacity(3);
    for (i, v) in arr.iter().enumerate() {
        let raw = match v {
            MetaValue::U64(n) => *n,
            MetaValue::I64(n) if *n >= 0 => *n as u64,
            MetaValue::I64(n) => bail!("{key}[{i}] is negative ({n})"),
            other => bail!("{key}[{i}] is {}, expected integer", meta_value_kind(other)),
        };
        let n = model_number(&format!("{key}[{i}]"), raw)?;
        out.push(n as u32);
    }
    Ok(out)
}

/// Validate `d2t` metadata/tensor consistency (`DType::I64`, 1-D `[draft_vocab]`, non-empty).
pub(super) fn read_d2t_vocab(g: &Gguf) -> Result<usize> {
    let Some(t) = g.tensors().iter().find(|t| t.name == "d2t") else {
        return Ok(0);
    };
    if t.dtype != DType::I64 {
        bail!("d2t has dtype {:?}, expected I64", t.dtype);
    }
    if t.shape.len() != 1 || t.shape[0] == 0 {
        bail!("d2t has shape {:?}, expected non-empty 1-D tensor", t.shape);
    }
    model_number("d2t[0]", t.shape[0] as u64)
}

/// Validate `eagle3` config invariants and required/optional tensor inventory.
pub(super) fn eagle3_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::EAGLE3;
    let mk = |k: &str| format!("{arch}.{k}");

    if cfg.n_layer != 1 {
        bail!(
            "{}: block_count = {} must be 1 for eagle3",
            arch,
            cfg.n_layer
        );
    }
    if cfg.moe.is_some() {
        bail!("{arch}: routed MoE experts are not supported on eagle3");
    }
    if cfg.n_ff == 0 {
        bail!("{arch}: {} must be positive", mk("feed_forward_length"));
    }
    if cfg.target_hidden_size == 0 {
        bail!("{arch}: {} must be positive", mk("target_hidden_size"));
    }
    if cfg.target_layers.len() != 3 {
        bail!("{arch}: {} must have 3 entries", mk("target_layers"));
    }
    let val_key = mk("attention.value_length");
    if let Some(raw) = meta_u64(g, &val_key)? {
        let v = super::dimensions::positive_model_dimension(&val_key, raw)?;
        if v != cfg.head_dim {
            bail!(
                "{val_key} = {v} differs from key width {}: eagle3 requires equal key and value head sizes",
                cfg.head_dim
            );
        }
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "fc.weight".into(),
        "output_norm.weight".into(),
        "blk.0.attn_norm.weight".into(),
        "blk.0.attn_norm_2.weight".into(),
        "blk.0.attn_q.weight".into(),
        "blk.0.attn_k.weight".into(),
        "blk.0.attn_v.weight".into(),
        "blk.0.attn_output.weight".into(),
        "blk.0.ffn_norm.weight".into(),
        "blk.0.ffn_gate.weight".into(),
        "blk.0.ffn_up.weight".into(),
        "blk.0.ffn_down.weight".into(),
    ];
    if cfg.norm_before_fc {
        required.push("enc.output_norm.weight".into());
    }
    let mut optional: Vec<String> = vec![
        "token_embd.weight".into(),
        "output.weight".into(),
        "blk.0.rope_freqs.weight".into(),
    ];
    if cfg.draft_vocab > 0 {
        required.push("d2t".into());
    } else {
        optional.push("d2t".into());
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
