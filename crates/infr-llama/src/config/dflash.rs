//! Invariant checks and tensor inventory validation for base `dflash` (`VARIANT_DFLASH` +
//! `BACKBONE_BASE`), matching `llama.cpp/src/models/dflash.cpp`. Unsupported DFlash sub-variants
//! (`dflash2`, `dspark`, `lilicorr`, `dsv4`, `ml4`, `ctx_mix`) are explicitly refused.

use super::Config;
use super::dimensions::model_number;
use super::qwen35::rope_sections_from;
use crate::{md_arr, meta_f64, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::graph::Activation;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Parse `{arch}.target_layers` (required non-empty array of non-negative integers).
pub(super) fn parse_dflash_target_layers(g: &Gguf, key: &str) -> Result<Vec<u32>> {
    let arr = md_arr(g.metadata(), key)?.with_context(|| format!("{key} missing"))?;
    if arr.is_empty() {
        bail!("{key} must be non-empty");
    }
    let mut out = Vec::with_capacity(arr.len());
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

/// Parse `{arch}.hidden_act` for `dflash` (`"silu"`, `"gelu"`, `"gelu_pytorch_tanh"`, `"swigluoai"`).
pub(super) fn dflash_activation(g: &Gguf, arch: &str) -> Result<Activation> {
    let key = format!("{arch}.hidden_act");
    let Some(val) = g.metadata().get(&key) else {
        return Ok(Activation::Silu);
    };
    let s = val
        .as_str()
        .with_context(|| format!("{key} is {}, expected string", meta_value_kind(val)))?;
    match s {
        "silu" => Ok(Activation::Silu),
        "gelu" | "gelu_pytorch_tanh" => Ok(Activation::Gelu),
        "swigluoai" => Ok(Activation::SwigluOai),
        other => bail!("unsupported DFlash hidden activation: {other:?}"),
    }
}

/// Refuse unsupported `dflash` sub-variants before layer geometry reads misinterpret them.
pub(super) fn refuse_unsupported_dflash_variants(g: &Gguf, arch: &str) -> Result<()> {
    let present = |name: &str| g.tensors().iter().any(|t| t.name == name);
    if present("markov_w1.weight") {
        bail!("{arch}: DSpark variant (markov_w1.weight) is not supported yet (base DFlash only)");
    }
    if present("selector_hidden.weight") {
        bail!(
            "{arch}: DFlash2 variant (selector_hidden.weight) is not supported yet (base DFlash only)"
        );
    }
    if g.metadata()
        .get(&format!("{arch}.lilicorr.hidden_size"))
        .is_some()
    {
        bail!("{arch}: LiLiCorr variant is not supported yet (base DFlash only)");
    }
    if meta_u64(g, &format!("{arch}.hyper_connection.count"))?.unwrap_or(0) > 0 {
        bail!(
            "{arch}: DeepSeek-V4 backbone DFlash variant is not supported yet (base DFlash only)"
        );
    }
    if meta_u64(g, &format!("{arch}.attention.kv_lora_rank"))?.is_some() {
        bail!(
            "{arch}: Mistral-Large-4 MLA backbone DFlash variant is not supported yet (base DFlash only)"
        );
    }
    if present("blk.0.ctx_mix.weight") {
        bail!("{arch}: per-layer ctx_mix DFlash variant is not supported yet (base DFlash only)");
    }
    Ok(())
}

/// Parse optional `dflash.rope.dimension_sections` and reject any layout leaving rotated pairs in
/// the 4th stream (which cannot collapse to 1-D NEOX RoPE).
pub(super) fn dflash_rope_sections(g: &Gguf, arch: &str, rope_dim: usize) -> Result<[u32; 4]> {
    let key = format!("{arch}.rope.dimension_sections");
    let Some(val) = g.metadata().get(&key) else {
        return Ok([0; 4]);
    };
    let sections = rope_sections_from(&key, Some(val))?;
    let active_pairs = (sections[0] + sections[1] + sections[2]) as usize;
    if sections[3] > 0 && active_pairs < rope_dim / 2 {
        bail!(
            "{key} = {sections:?} places rotary pairs in the fourth M-RoPE stream for rope_dim={rope_dim}; only degenerate text sections are supported on {arch}"
        );
    }
    Ok(sections)
}

/// Validate `dflash` metadata invariants and required/optional tensor inventory.
pub(super) fn dflash_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::DFLASH;
    let mk = |k: &str| format!("{arch}.{k}");

    if cfg.moe.is_some() {
        bail!("{arch}: routed MoE experts are not supported on base dflash");
    }
    if cfg.n_ff == 0 {
        bail!("{arch}: {} must be positive", mk("feed_forward_length"));
    }
    if cfg.target_layers.is_empty() {
        bail!("{arch}: {} must be non-empty", mk("target_layers"));
    }
    // Note: partial rotary factor is supported on dflash (`rope_dim <= head_dim`), so only require
    // positive even `rope_dim <= head_dim` (already enforced by `rope_dimension_count`).
    let val_key = mk("attention.value_length");
    if let Some(raw) = meta_u64(g, &val_key)? {
        let v = super::dimensions::positive_model_dimension(&val_key, raw)?;
        if v != cfg.head_dim {
            bail!(
                "{val_key} = {v} differs from key width {}: base dflash requires equal key and value head sizes",
                cfg.head_dim
            );
        }
    }
    // Note: `logit_scale` / `final_logit_softcapping` on base DFlash are read by `llama.cpp`
    // (`dflash.cpp::load_arch_hparams`) and only applied by `DFlash2` (`dflash.cpp:566`), so we
    // validate metadata types if present without altering base DFlash logits.
    let _ = meta_f64(g, &mk("logit_scale"))?;
    let _ = meta_f64(g, &mk("final_logit_softcapping"))?;

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "fc.weight".into(),
        "enc.output_norm.weight".into(),
        "output_norm.weight".into(),
    ];
    let mut optional: Vec<String> = vec![
        "token_embd.weight".into(),
        "token_embd_norm.weight".into(),
        "output.weight".into(),
    ];
    if cfg.draft_vocab > 0 {
        required.push("d2t".into());
    } else {
        optional.push("d2t".into());
    }

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            required.push(p(n));
        }
        for n in [
            "attn_v.weight",
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
            "layer_output_scale.weight",
            "rope_freqs.weight",
            "attn_sinks.weight",
        ] {
            optional.push(p(n));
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
