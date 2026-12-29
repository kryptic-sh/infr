//! Invariant checks and tensor inventory validation for `gemma4-assistant`, matching
//! `llama.cpp/src/models/gemma4-assistant.cpp`.

use super::Config;
use super::dimensions::positive_model_dimension;
use crate::meta_u64;
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Validate `gemma4-assistant` metadata invariants and required/optional tensor inventory.
pub(super) fn gemma4_assistant_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::GEMMA4_ASSISTANT;
    let mk = |k: &str| format!("{arch}.{k}");

    if cfg.moe.is_some() {
        bail!("{arch}: routed MoE experts are not supported on {arch}");
    }
    if cfg.n_ff == 0 || cfg.n_ff_layers.contains(&0) {
        bail!("{arch}: {} must be positive", mk("feed_forward_length"));
    }
    if cfg.n_embd_out == 0 || cfg.n_embd_out == cfg.n_embd {
        bail!(
            "{arch}: {} ({}) must be positive and differ from {} ({})",
            mk("embedding_length_out"),
            cfg.n_embd_out,
            mk("embedding_length"),
            cfg.n_embd
        );
    }
    if cfg.swa_window == 0 {
        bail!(
            "{arch}: {} must be positive",
            mk("attention.sliding_window")
        );
    }
    if !cfg.swa_layers.iter().any(|&b| b) {
        bail!(
            "{arch}: {} must mark at least one SWA layer",
            mk("attention.sliding_window_pattern")
        );
    }

    let val_key = mk("attention.value_length");
    if let Some(raw) = meta_u64(g, &val_key)? {
        let v = positive_model_dimension(&val_key, raw)?;
        if v != cfg.head_dim {
            bail!(
                "{val_key} = {v} differs from {} = {}: gemma4-assistant requires n_embd_head_k == n_embd_head_v",
                mk("attention.key_length"),
                cfg.head_dim
            );
        }
    }

    let key_swa_key = mk("attention.key_length_swa");
    let val_swa_key = mk("attention.value_length_swa");
    let key_swa = positive_model_dimension(
        &key_swa_key,
        meta_u64(g, &key_swa_key)?.with_context(|| format!("{key_swa_key} missing"))?,
    )?;
    let val_swa = positive_model_dimension(
        &val_swa_key,
        meta_u64(g, &val_swa_key)?.with_context(|| format!("{val_swa_key} missing"))?,
    )?;
    if key_swa != val_swa {
        bail!(
            "{val_swa_key} = {val_swa} differs from {key_swa_key} = {key_swa}: gemma4-assistant requires n_embd_head_k_swa == n_embd_head_v_swa"
        );
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "output_norm.weight".into(),
        "nextn.post_projection.weight".into(),
        "blk.0.nextn.pre_projection.weight".into(),
    ];
    let optional: Vec<String> = vec![
        "masked_embd_centroids.weight".into(),
        "masked_embd_ordering".into(),
    ];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "post_attention_norm.weight",
            "layer_output_scale.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
            "post_ffw_norm.weight",
        ] {
            required.push(p(n));
        }
        if !cfg.is_swa_layer(l) {
            required.push(p("rope_freqs.weight"));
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
