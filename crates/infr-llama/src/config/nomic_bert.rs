//! Nomic BERT (`nomic-bert`, `nomic-bert-moe`) invariant checks and tensor inventory validation
//! matching `llama.cpp/src/models/nomic-bert.cpp`, `nomic-bert-moe.cpp`, and `bert.cpp`.

use super::Config;
use super::dimensions::positive_model_dimension;
use crate::{meta_bool, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Validate `nomic-bert` / `nomic-bert-moe` metadata invariants and required/optional tensor
/// inventory against `llama.cpp/src/models/nomic-bert.cpp` and `nomic-bert-moe.cpp`.
pub(super) fn nomic_bert_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = if cfg.nomic_bert_moe {
        crate::arch::NOMIC_BERT_MOE
    } else {
        crate::arch::NOMIC_BERT
    };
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
        "token_embd_norm.weight".into(),
        "token_embd_norm.bias".into(),
    ];
    let mut optional: Vec<String> = vec!["token_types.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_output.weight",
            "attn_output_norm.weight",
            "attn_output_norm.bias",
            "layer_output_norm.weight",
            "layer_output_norm.bias",
        ] {
            required.push(p(n));
        }
        optional.push(p("attn_output.bias"));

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
            required.push(q_name);
            required.push(k_name);
            required.push(v_name);
        }

        let qkv_bias = p("attn_qkv.bias");
        if present.contains(qkv_bias.as_str()) {
            optional.push(qkv_bias);
        } else if cfg.qkv_bias {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                required.push(p(n));
            }
        }

        if cfg.nomic_bert_moe && cfg.is_moe_layer(l) {
            for n in [
                "ffn_gate_inp.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                required.push(p(n));
            }
        } else if cfg.nomic_bert_moe {
            required.push(p("ffn_up.weight"));
            required.push(p("ffn_down.weight"));
            optional.push(p("ffn_up.bias"));
            optional.push(p("ffn_down.bias"));
        } else {
            required.push(p("ffn_gate.weight"));
            required.push(p("ffn_up.weight"));
            required.push(p("ffn_down.weight"));
            // `nomic-bert.cpp` creates ffn_{up,down}.bias as `TENSOR_NOT_REQUIRED`, while
            // `bert.cpp`'s SwiGLU branch passes NULL; allow them in the file without failing.
            optional.push(p("ffn_up.bias"));
            optional.push(p("ffn_down.bias"));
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
