//! ModernBERT (`modern-bert`) hyperparameter parsing, invariant checks, and tensor inventory
//! validation matching `llama.cpp/src/models/modern-bert.cpp`.

use super::Config;
use super::dimensions::positive_model_dimension;
use crate::{meta_bool, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_core::graph::Activation;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Parse optional `modern-bert.hidden_activation`, matching `LLM_FFN_OP_TYPES_FROM_STRING` in
/// `llama.cpp/src/llama-model.cpp` (`modern-bert.cpp` defaults to `LLM_FFN_GEGLU_ERF`).
pub(super) fn modern_bert_activation(g: &Gguf, arch: &str) -> Result<Activation> {
    let key = format!("{arch}.hidden_activation");
    let Some(val) = g.metadata().get(&key) else {
        return Ok(Activation::GeluErf);
    };
    let Some(name) = val.as_str() else {
        bail!("{key} must be a string, got {val:?}");
    };
    match name {
        "gelu" | "gelu_python" => Ok(Activation::GeluErf),
        "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" | "gelu_accurate" | "gelu_python_tanh"
        | "geglu" => Ok(Activation::Gelu),
        "silu" | "swish" | "swiglu" => Ok(Activation::Silu),
        other => bail!(
            "{key} = {other:?} is not supported on {arch} (supported: gelu/gelu_python, \
             gelu_pytorch_tanh/geglu variants, silu/swish/swiglu)"
        ),
    }
}

/// Validate `modern-bert` metadata invariants and required/optional tensor inventory against
/// `llama.cpp/src/models/modern-bert.cpp`.
pub(super) fn modern_bert_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::MODERN_BERT;
    let mk = |k: &str| format!("{arch}.{k}");

    if meta_bool(g, &mk("attention.causal"))? == Some(true) {
        bail!(
            "{} = true is not supported on {arch} (encoder-only bidirectional attention)",
            mk("attention.causal")
        );
    }

    let dec_key = mk("decision.block_count");
    match g.metadata().get(&dec_key) {
        None => {}
        Some(MetaValue::U64(0) | MetaValue::I64(0)) => {}
        Some(_) => {
            let n_dec = meta_u64(g, &dec_key)?.unwrap_or(1);
            bail!(
                "{dec_key} = {n_dec} is not supported on {arch} (decision/reranker heads are unimplemented)"
            );
        }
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

    if cfg.n_kv != cfg.n_head {
        bail!(
            "{arch}: {} ({}) must equal {} ({}) (attn_qkv.weight is 3*n_embd wide)",
            mk("attention.head_count_kv"),
            cfg.n_kv,
            mk("attention.head_count"),
            cfg.n_head,
        );
    }

    if cfg.n_ff == 0 {
        bail!("{arch}: {} must be positive", mk("feed_forward_length"));
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "token_embd_norm.weight".into(),
        "output_norm.weight".into(),
    ];
    let mut optional: Vec<String> = vec![
        "cls.weight".into(),
        "cls_norm.weight".into(),
        "cls_out.weight".into(),
        "cls_out.bias".into(),
    ];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        if l == 0 {
            optional.push(p("attn_norm.weight"));
        } else {
            required.push(p("attn_norm.weight"));
        }
        for n in [
            "attn_qkv.weight",
            "attn_output.weight",
            "ffn_norm.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            required.push(p(n));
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
