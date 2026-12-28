//! Tencent Hy4 (`hy_v4`): iHC, gated MLA, optional DSA full/shared indexer, and tensor/metadata
//! validation matching `llama.cpp/src/models/hy-v4.cpp`.

use super::Config;
use super::dimensions::{model_number, positive_model_dimension};
use crate::{check_per_layer_len, meta_bool, meta_f64, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Parse `{arch}.expert_feed_forward_length` (required scalar or uniform `n_layer_all`-entry array
/// of positive integers, matching `hy-v4.cpp::load_arch_hparams` and `hparams.n_ff_exp()`).
pub(super) fn hy_v4_expert_ff(g: &Gguf, key: &str, n_layer_all: usize) -> Result<usize> {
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
            widths.push(positive_model_dimension(&format!("{key}[{i}]"), w)?);
        }
        if let Some(&first) = widths.first()
            && widths.iter().any(|&w| w != first)
        {
            bail!("{key} = {widths:?}: infr runs one expert width across all layers");
        }
        return widths
            .first()
            .copied()
            .with_context(|| format!("{key} array is empty"));
    }
    let width = meta_u64(g, key)?.expect("key present");
    positive_model_dimension(key, width)
}

/// Read `{arch}.hyper_connection.{count,epsilon,magnitude}` for `hy_v4`.
pub(super) fn hy_v4_hc_keys(g: &Gguf, arch: &str) -> Result<(usize, f32, f32)> {
    let mk = |k: &str| format!("{arch}.{k}");
    let count_key = mk("hyper_connection.count");
    let hc_mult = positive_model_dimension(
        &count_key,
        meta_u64(g, &count_key)?.with_context(|| format!("{count_key} missing"))?,
    )?;
    if hc_mult > infr_core::graph::HYPER_CONNECT_MAX_MULT as usize {
        bail!(
            "{count_key} = {hc_mult} exceeds HYPER_CONNECT_MAX_MULT ({})",
            infr_core::graph::HYPER_CONNECT_MAX_MULT
        );
    }
    let eps_key = mk("hyper_connection.epsilon");
    let hc_eps = meta_f64(g, &eps_key)?.with_context(|| format!("{eps_key} missing"))? as f32;
    if !hc_eps.is_finite() {
        bail!("{eps_key} = {hc_eps} is not finite");
    }
    let mag_key = mk("hyper_connection.magnitude");
    let hc_magnitude = meta_f64(g, &mag_key)?.with_context(|| format!("{mag_key} missing"))? as f32;
    if !hc_magnitude.is_finite() {
        bail!("{mag_key} = {hc_magnitude} is not finite");
    }
    Ok((hc_mult, hc_eps, hc_magnitude))
}

/// Validate `hy_v4` invariants, optional DSA indexer bounds, and required/optional tensors
/// matching `llama.cpp/src/models/hy-v4.cpp`.
pub(super) fn hy_v4_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::HY_V4;
    let mk = |k: &str| format!("{arch}.{k}");

    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }
    if cfg.n_layer_dense_lead > cfg.n_layer {
        bail!(
            "{} ({}) exceeds trunk block_count ({})",
            mk("leading_dense_block_count"),
            cfg.n_layer_dense_lead,
            cfg.n_layer
        );
    }
    if cfg.q_lora_rank == 0 {
        bail!("{} must be positive", mk("attention.q_lora_rank"));
    }
    if cfg.kv_lora_rank == 0 {
        bail!("{} must be positive", mk("attention.kv_lora_rank"));
    }
    if cfg.n_layer_dense_lead < cfg.n_layer {
        cfg.moe.context("hy_v4 MoE layers require expert_count")?;
        if cfg.shexp_ff == 0 {
            bail!(
                "{} must be positive when MoE layers are present",
                mk("expert_shared_count")
            );
        }
    }
    for l in 0..cfg.n_layer_dense_lead {
        if cfg.layer_n_ff(l) == 0 {
            bail!(
                "{arch}: dense layer {l} requires a positive {}",
                mk("feed_forward_length")
            );
        }
    }
    for (l, &limit) in cfg.swiglu_clamp_exp.iter().enumerate() {
        if !limit.is_finite() || limit < 0.0 {
            bail!(
                "{}[{l}] = {limit} must be finite and non-negative",
                mk("swiglu_clamp_exp")
            );
        }
    }
    if cfg.indexer_top_k > 0
        && (cfg.indexer_n_head == 0 || cfg.indexer_head_size <= cfg.qk_rope_dim)
    {
        bail!("hy_v4: bad indexer head count / key length");
    }
    // `expert_shared_count` is required in `hy_v4::load_arch_hparams`, even if all layers are dense.
    let shared_key = mk("expert_shared_count");
    let shared = meta_u64(g, &shared_key)?.with_context(|| format!("{shared_key} missing"))?;
    model_number(&shared_key, shared)?;

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "output_norm.weight".into(),
        "output.weight".into(),
        "output_hc_fn.weight".into(),
        "output_hc_base.weight".into(),
        "output_hc_scale.weight".into(),
    ];
    let mut optional: Vec<String> = Vec::new();

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_sinks.weight",
            "attn_q_a.weight",
            "attn_q_a_norm.weight",
            "attn_q_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_kv_a_norm.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
            "attn_output.weight",
            "attn_gate.weight",
            "hc_attn_fn.weight",
            "hc_attn_base.weight",
            "hc_attn_scale.weight",
            "hc_ffn_fn.weight",
            "hc_ffn_base.weight",
            "hc_ffn_scale.weight",
            "ffn_norm.weight",
        ] {
            required.push(p(n));
        }

        if cfg.is_indexer_full(l) {
            for n in [
                "indexer.attn_q_b.weight",
                "indexer.attn_k.weight",
                "indexer.k_norm.weight",
                "indexer.k_norm.bias",
                "indexer.proj.weight",
            ] {
                required.push(p(n));
            }
        }

        if l < cfg.n_layer_dense_lead {
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                required.push(p(n));
            }
        } else {
            for n in [
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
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
