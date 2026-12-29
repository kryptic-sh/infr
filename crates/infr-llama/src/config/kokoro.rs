//! Kokoro (`kokoro`, PL-BERT / ALBERT phoneme encoder) metadata invariant checks and tensor
//! inventory validation matching `llama.cpp/src/models/kokoro.cpp`.

use super::Config;
use super::dimensions::positive_model_dimension;
use crate::{meta_bool, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Validate `kokoro` metadata invariants and required/optional tensor inventory against
/// `llama.cpp/src/models/kokoro.cpp`.
pub(super) fn kokoro_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::KOKORO;
    let mk = |k: &str| format!("{arch}.{k}");

    if meta_bool(g, &mk("attention.causal"))? == Some(true) {
        bail!(
            "{} = true is not supported on {arch} (encoder-only bidirectional attention)",
            mk("attention.causal")
        );
    }

    let val_key = mk("attention.value_length");
    if let Some(raw) = meta_u64(g, &val_key)? {
        let v = positive_model_dimension(&val_key, raw)?;
        if v != cfg.head_dim {
            bail!(
                "{val_key} = {v} differs from key width {}: {arch} requires equal key and value head sizes",
                cfg.head_dim
            );
        }
    }

    if cfg.n_head * cfg.head_dim != cfg.n_embd {
        bail!(
            "{arch}: {} ({}) * head_dim ({}) = {} differs from {} ({})",
            mk("attention.head_count"),
            cfg.n_head,
            cfg.head_dim,
            cfg.n_head * cfg.head_dim,
            mk("embedding_length"),
            cfg.n_embd,
        );
    }

    if cfg.n_ff == 0 {
        bail!("{arch}: {} must be positive", mk("feed_forward_length"));
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "position_embd.weight".into(),
        "token_embd_norm.weight".into(),
        "token_embd_norm.bias".into(),
        "token_embd_proj.weight".into(),
        "token_embd_proj.bias".into(),
        "blk.0.attn_output.weight".into(),
        "blk.0.attn_output.bias".into(),
        "blk.0.attn_output_norm.weight".into(),
        "blk.0.attn_output_norm.bias".into(),
        "blk.0.ffn_up.weight".into(),
        "blk.0.ffn_up.bias".into(),
        "blk.0.ffn_down.weight".into(),
        "blk.0.ffn_down.bias".into(),
        "blk.0.layer_output_norm.weight".into(),
        "blk.0.layer_output_norm.bias".into(),
    ];
    let mut optional: Vec<String> = Vec::new();

    let qkv_name = "blk.0.attn_qkv.weight";
    let q_name = "blk.0.attn_q.weight";
    let k_name = "blk.0.attn_k.weight";
    let v_name = "blk.0.attn_v.weight";
    let has_qkv = present.contains(qkv_name);
    let has_split =
        present.contains(q_name) || present.contains(k_name) || present.contains(v_name);
    if has_qkv && has_split {
        bail!("{arch}: {qkv_name} cannot appear beside split {q_name}/{k_name}/{v_name}");
    }
    if has_qkv {
        required.push(qkv_name.into());
    } else {
        required.push(q_name.into());
        required.push(k_name.into());
        required.push(v_name.into());
    }

    let qkv_bias = "blk.0.attn_qkv.bias";
    if present.contains(qkv_bias) {
        optional.push(qkv_bias.into());
    } else if cfg.qkv_bias {
        for n in [
            "blk.0.attn_q.bias",
            "blk.0.attn_k.bias",
            "blk.0.attn_v.bias",
        ] {
            required.push(n.into());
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
