//! Invariant checks and tensor inventory validation for `gemma-embedding`, `gemma-embedding2`,
//! and `llama-embed`, matching `llama.cpp/src/models/{gemma-embedding,gemma-embedding2,llama-embed}.cpp`.

use super::Config;
use super::dimensions::positive_model_dimension;
use crate::meta_u64;
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Validate metadata invariants and required/optional tensor inventory for `gemma-embedding`,
/// `gemma-embedding2`, and `llama-embed`.
pub(super) fn gemma_embed_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = if cfg.gemma_embedding2 {
        crate::arch::GEMMA_EMBEDDING2
    } else if cfg.gemma_embedding {
        crate::arch::GEMMA_EMBEDDING
    } else {
        crate::arch::LLAMA_EMBED
    };
    let mk = |k: &str| format!("{arch}.{k}");

    if cfg.moe.is_some() {
        bail!("{arch}: routed MoE experts are not supported on {arch}");
    }
    if cfg.n_ff == 0 {
        bail!("{arch}: {} must be positive", mk("feed_forward_length"));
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

    if cfg.gemma_embedding2 {
        let val_swa_key = mk("attention.value_length_swa");
        if let Some(raw) = meta_u64(g, &val_swa_key)? {
            let v = positive_model_dimension(&val_swa_key, raw)?;
            if v != cfg.head_dim_swa {
                bail!(
                    "{val_swa_key} = {v} differs from SWA key width {}: {arch} requires equal SWA key and value head sizes",
                    cfg.head_dim_swa
                );
            }
        }
        if cfg.n_embd_per_layer == 0 {
            bail!(
                "{arch}: {} must be positive",
                mk("embedding_length_per_layer_input")
            );
        }
    }

    if cfg.llama_embed && cfg.rope_dim != cfg.head_dim {
        bail!(
            "{arch}: rope.dimension_count ({}) must equal key head width ({})",
            cfg.rope_dim,
            cfg.head_dim
        );
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let mut optional: Vec<String> = Vec::new();

    if cfg.gemma_embedding2 {
        required.push("per_layer_model_proj.weight".into());
        required.push("per_layer_proj_norm.weight".into());
        required.push("output.weight".into());
    } else {
        optional.push("output.weight".into());
    }
    if cfg.llama_embed {
        optional.push("rope_freqs.weight".into());
    }

    if cfg.gemma_embedding {
        let has_d2 = present.contains("dense_2.weight");
        let has_d3 = present.contains("dense_3.weight");
        if has_d2 && cfg.dense_2_feat_out == 0 {
            bail!(
                "{arch}: dense_2.weight is present but {} is missing or 0",
                mk("dense_2_feat_out")
            );
        }
        if cfg.dense_2_feat_out > 0 {
            required.push("dense_2.weight".into());
        }
        if has_d3 && cfg.dense_3_feat_in == 0 {
            bail!(
                "{arch}: dense_3.weight is present but {} is missing or 0",
                mk("dense_3_feat_in")
            );
        }
        if cfg.dense_3_feat_in > 0 {
            let expected_in = if cfg.dense_2_feat_out > 0 {
                cfg.dense_2_feat_out
            } else {
                cfg.n_embd
            };
            if cfg.dense_3_feat_in != expected_in {
                bail!(
                    "{arch}: {} = {} must match dense input width {expected_in}",
                    mk("dense_3_feat_in"),
                    cfg.dense_3_feat_in
                );
            }
            required.push("dense_3.weight".into());
        }
    }

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        required.push(p("attn_norm.weight"));
        required.push(p("attn_output.weight"));
        required.push(p("ffn_norm.weight"));
        required.push(p("ffn_gate.weight"));
        required.push(p("ffn_up.weight"));
        required.push(p("ffn_down.weight"));

        if cfg.gemma_embedding2 {
            for n in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "post_attention_norm.weight",
                "post_ffw_norm.weight",
                "inp_gate.weight",
                "proj.weight",
                "post_norm.weight",
                "layer_output_scale.weight",
            ] {
                required.push(p(n));
            }
            continue;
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

        if cfg.gemma_embedding {
            for n in [
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "post_attention_norm.weight",
                "post_ffw_norm.weight",
            ] {
                required.push(p(n));
            }
        } else {
            optional.push(p("attn_output.bias"));
            optional.push(p("ffn_gate.bias"));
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
