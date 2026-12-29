//! JinaBERT (`jina-bert-v2`, `jina-bert-v3`) invariant checks and tensor inventory validation
//! matching `llama.cpp/src/models/jina-bert-v2.cpp`, `jina-bert-v3.cpp`, and `bert.cpp`.

use super::Config;
use super::dimensions::positive_model_dimension;
use crate::{meta_bool, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;
use std::collections::HashMap;

/// Validate `jina-bert-v2` and `jina-bert-v3` metadata invariants and required/optional tensor
/// inventory against `llama.cpp/src/models/jina-bert-v2.cpp` and `jina-bert-v3.cpp`.
pub(super) fn jina_bert_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let v2 = cfg.jina_bert_v2;
    let arch = if v2 {
        crate::arch::JINA_BERT_V2
    } else {
        crate::arch::JINA_BERT_V3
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

    let tensors: HashMap<&str, &[usize]> = g
        .tensors()
        .iter()
        .map(|t| (t.name.as_str(), t.shape.as_slice()))
        .collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "token_embd_norm.weight".into(),
        "token_embd_norm.bias".into(),
    ];
    let mut optional: Vec<String> = Vec::new();
    if v2 {
        required.push("token_types.weight".into());
        optional.push("cls.weight".into());
        optional.push("cls.bias".into());
    } else {
        optional.push("token_types.weight".into());
    }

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

        let qkv_name = p("attn_qkv.weight");
        let q_name = p("attn_q.weight");
        let k_name = p("attn_k.weight");
        let v_name = p("attn_v.weight");
        let has_qkv = tensors.contains_key(qkv_name.as_str());
        let has_split = tensors.contains_key(q_name.as_str())
            || tensors.contains_key(k_name.as_str())
            || tensors.contains_key(v_name.as_str());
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
        if tensors.contains_key(qkv_bias.as_str()) {
            optional.push(qkv_bias);
        } else if cfg.qkv_bias {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                required.push(p(n));
            }
        }

        if v2 {
            required.push(p("attn_output.bias"));
            required.push(p("ffn_down.weight"));
            required.push(p("ffn_down.bias"));
            required.push(p("ffn_up.weight"));

            let qn = p("attn_q_norm.weight");
            let qnb = p("attn_q_norm.bias");
            if tensors.contains_key(qnb.as_str()) && !tensors.contains_key(qn.as_str()) {
                bail!("{arch}: {qnb} present without {qn}");
            }
            optional.push(qn);
            optional.push(qnb);

            let kn = p("attn_k_norm.weight");
            let knb = p("attn_k_norm.bias");
            if tensors.contains_key(knb.as_str()) && !tensors.contains_key(kn.as_str()) {
                bail!("{arch}: {knb} present without {kn}");
            }
            if tensors.contains_key(kn.as_str()) && cfg.n_kv != cfg.n_head {
                bail!(
                    "{arch}: {kn} requires {} ({}) == {} ({})",
                    mk("attention.head_count_kv"),
                    cfg.n_kv,
                    mk("attention.head_count"),
                    cfg.n_head,
                );
            }
            optional.push(kn);
            optional.push(knb);

            let n2 = p("attn_norm_2.weight");
            let n2b = p("attn_norm_2.bias");
            if tensors.contains_key(n2.as_str()) != tensors.contains_key(n2b.as_str()) {
                bail!("{arch}: {n2} and {n2b} must appear together");
            }
            optional.push(n2);
            optional.push(n2b);

            let ffn_gate = p("ffn_gate.weight");
            let has_gate = tensors.contains_key(ffn_gate.as_str());
            optional.push(ffn_gate);

            let ffn_up = p("ffn_up.weight");
            let up_out = tensors
                .get(ffn_up.as_str())
                .and_then(|s| s.get(1).copied())
                .unwrap_or(cfg.n_ff);
            if has_gate {
                if up_out != cfg.n_ff {
                    bail!(
                        "{arch}: {ffn_up} has output width {up_out}, expected {} when ffn_gate.weight is present",
                        cfg.n_ff
                    );
                }
            } else if up_out != cfg.n_ff && up_out != 2 * cfg.n_ff {
                bail!(
                    "{arch}: {ffn_up} has output width {up_out}, expected {} or {}",
                    cfg.n_ff,
                    2 * cfg.n_ff
                );
            }
            let ffn_up_bias = p("ffn_up.bias");
            if let Some(bs) = tensors.get(ffn_up_bias.as_str()) {
                let blen: usize = bs.iter().product();
                if blen != up_out {
                    bail!(
                        "{arch}: {ffn_up_bias} has {blen} elements, expected {up_out} to match {ffn_up}"
                    );
                }
            }
            optional.push(ffn_up_bias);
        } else {
            optional.push(p("attn_output.bias"));
            required.push(p("ffn_up.weight"));
            optional.push(p("ffn_up.bias"));
            required.push(p("ffn_down.weight"));
            optional.push(p("ffn_down.bias"));
        }
    }

    if let Some(missing) = required.iter().find(|n| !tensors.contains_key(n.as_str())) {
        bail!("{arch}: {missing} is missing");
    }

    let known: std::collections::HashSet<&str> = required
        .iter()
        .chain(optional.iter())
        .map(String::as_str)
        .collect();
    let mut extra: Vec<&str> = tensors
        .keys()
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
