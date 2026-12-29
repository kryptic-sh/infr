//! Swiss AI Apertus (`apertus`) metadata, xIELU parameters, and tensor inventory validation
//! matching `llama.cpp/src/models/apertus.cpp`.

use super::Config;
use super::dimensions::positive_model_dimension;
use crate::{check_per_layer_len, meta_f64, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

fn read_key_or_arr_f32(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_layer: usize,
) -> Result<Vec<f32>> {
    let val = g
        .metadata()
        .get(key)
        .with_context(|| format!("{key} missing"))?;
    if let Some(arr) = val.as_arr() {
        check_per_layer_len(key, arr.len(), n_layer_all)?;
        let mut out = Vec::with_capacity(n_layer);
        for (i, item) in arr.iter().take(n_layer).enumerate() {
            let f = item
                .as_f64()
                .with_context(|| format!("{key}[{i}] is {}, not a float", meta_value_kind(item)))?
                as f32;
            if !f.is_finite() {
                bail!("{key}[{i}] = {f} must be finite");
            }
            out.push(f);
        }
        return Ok(out);
    }
    let f = meta_f64(g, key)?.with_context(|| format!("{key} missing"))? as f32;
    if !f.is_finite() {
        bail!("{key} = {f} must be finite");
    }
    Ok(vec![f; n_layer])
}

/// Parsed per-layer `xielu.{alpha_n,alpha_p,beta,eps}` vectors for `apertus`.
pub(super) struct XieluParams {
    pub(super) alpha_n: Vec<f32>,
    pub(super) alpha_p: Vec<f32>,
    pub(super) beta: Vec<f32>,
    pub(super) eps: Vec<f32>,
}

/// Read required per-layer or scalar `xielu.{alpha_n,alpha_p,beta,eps}` parameters matching
/// `apertus.cpp::load_arch_hparams` (`LLM_KV_XIELU_*`, unprefixed global keys in
/// `llama-arch.cpp`).
pub(super) fn parse_xielu_params(
    g: &Gguf,
    n_layer_all: usize,
    n_layer: usize,
) -> Result<XieluParams> {
    Ok(XieluParams {
        alpha_n: read_key_or_arr_f32(g, "xielu.alpha_n", n_layer_all, n_layer)?,
        alpha_p: read_key_or_arr_f32(g, "xielu.alpha_p", n_layer_all, n_layer)?,
        beta: read_key_or_arr_f32(g, "xielu.beta", n_layer_all, n_layer)?,
        eps: read_key_or_arr_f32(g, "xielu.eps", n_layer_all, n_layer)?,
    })
}

/// Validate `apertus` invariants and required/optional tensor inventory against
/// `llama.cpp/src/models/apertus.cpp`.
pub(super) fn apertus_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::APERTUS;
    let mk = |k: &str| format!("{arch}.{k}");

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

    if cfg.rope_dim != cfg.head_dim {
        bail!(
            "{arch}: {} ({}) must equal head width ({})",
            mk("rope.dimension_count"),
            cfg.rope_dim,
            cfg.head_dim,
        );
    }

    let vout_key = mk("vocab_output_count");
    if let Some(raw) = meta_u64(g, &vout_key)?
        && raw as usize != cfg.vocab
    {
        bail!(
            "{vout_key} = {raw} differs from vocabulary size {}: padded output vocabularies are not supported on {arch}",
            cfg.vocab
        );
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
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_up.weight",
            "ffn_down.weight",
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
            bail!("{arch}: {qkv_bias} (fused QKV bias) is not supported");
        }
        if cfg.qkv_bias {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                required.push(p(n));
            }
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
