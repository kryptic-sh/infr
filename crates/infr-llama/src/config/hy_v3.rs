//! Tencent Hy3 / Hy-MT3 (`hy_v3`): expert width, leading dense blocks, shared expert width,
//! and full tensor/metadata validation (`llama.cpp/src/models/hy-v3.cpp`).

use super::Config;
use super::dimensions::model_number;
use crate::{check_per_layer_len, meta_bool, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// `hy_v3` routed-expert width from `{arch}.expert_feed_forward_length` (required scalar or
/// `n_layer_all`-entry array whose values agree). When `0`, falls back to `n_ff / n_used` as
/// `hy-v3.cpp::load_arch_tensors` does.
pub(super) fn hy_v3_expert_ff(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_ff: usize,
    n_used: usize,
) -> Result<usize> {
    let value = g
        .metadata()
        .get(key)
        .with_context(|| format!("{key} missing"))?;
    let width = if let Some(arr) = value.as_arr() {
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
            widths.push(model_number(&format!("{key}[{i}]"), w)?);
        }
        if let Some(&first) = widths.first()
            && widths.iter().any(|&w| w != first)
        {
            bail!("{key} = {widths:?}: infr runs one expert width across all layers");
        }
        widths.first().copied().unwrap_or(0)
    } else {
        let w = meta_u64(g, key)?.expect("key present");
        model_number(key, w)?
    };
    if width > 0 {
        return Ok(width);
    }
    let fallback = n_ff / n_used;
    if fallback == 0 {
        bail!("{key} is 0 and feed_forward_length ({n_ff}) / expert_used_count ({n_used}) is 0");
    }
    Ok(fallback)
}

/// Number of leading dense layers for `hy_v3`: reads optional `hy_v3.leading_dense_block_count`
/// when present and verifies it matches the absence of `blk.{l}.ffn_gate_inp.weight`; when
/// absent (`hy-v3.cpp` checks `ffn_gate_inp == nullptr` directly), infers the leading dense run
/// from tensor presence.
pub(super) fn hy_v3_dense_lead(g: &Gguf, arch: &str, n_layer: usize) -> Result<usize> {
    let has_router = |l: usize| {
        let name = format!("blk.{l}.ffn_gate_inp.weight");
        g.tensors().iter().any(|t| t.name == name)
    };
    let inferred = (0..n_layer).take_while(|&l| !has_router(l)).count();
    let key = format!("{arch}.leading_dense_block_count");
    let Some(raw) = meta_u64(g, &key)? else {
        return Ok(inferred);
    };
    let declared = model_number(&key, raw)?;
    if declared > n_layer {
        bail!("{key} ({declared}) exceeds trunk block_count ({n_layer})");
    }
    if declared != inferred {
        bail!(
            "{key} ({declared}) disagrees with blk.*.ffn_gate_inp.weight presence \
             ({inferred} leading dense layers)"
        );
    }
    Ok(declared)
}

/// Shared-expert FFN width for `hy_v3`: reads optional `hy_v3.expert_shared_feed_forward_length`
/// (falling back to `n_ff_exp` when `0`/absent if `ffn_*_shexp.weight` tensors are present on MoE
/// layers, matching `hy-v3.cpp::load_arch_tensors`, or `0` when no shared-expert tensors exist).
pub(super) fn hy_v3_shared_expert_ff(
    g: &Gguf,
    arch: &str,
    n_layer: usize,
    n_layer_dense_lead: usize,
    n_ff_exp: usize,
) -> Result<usize> {
    if n_layer_dense_lead >= n_layer {
        return Ok(0);
    }
    let key = format!("{arch}.expert_shared_feed_forward_length");
    let declared = model_number(&key, meta_u64(g, &key)?.unwrap_or(0))?;
    if declared > 0 {
        return Ok(declared);
    }
    let has_shexp = (n_layer_dense_lead..n_layer).any(|l| {
        [
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ]
        .iter()
        .any(|s| {
            let name = format!("blk.{l}.{s}");
            g.tensors().iter().any(|t| t.name == name)
        })
    });
    Ok(if has_shexp { n_ff_exp } else { 0 })
}

/// Validate `hy_v3` invariants, required/optional tensors, and NextN skip behavior matching
/// `llama.cpp/src/models/hy-v3.cpp`.
pub(super) fn hy_v3_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::HY_V3;
    let mk = |k: &str| format!("{arch}.{k}");

    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }
    let value = mk("attention.value_length");
    if let Some(v) = meta_u64(g, &value)?.filter(|&v| v != cfg.head_dim as u64) {
        bail!(
            "{value} = {v} differs from the key width {}: {arch} has one head width",
            cfg.head_dim
        );
    }
    if cfg.rope_dim != cfg.head_dim {
        bail!(
            "{} = {} differs from the head width {}: {arch} ropes the whole head",
            mk("rope.dimension_count"),
            cfg.rope_dim,
            cfg.head_dim
        );
    }
    cfg.moe.context("hy_v3 requires MoE metadata")?;

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let mut optional: Vec<String> = vec!["output.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
        ] {
            required.push(p(n));
        }
        if cfg.qkv_bias {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                required.push(p(n));
            }
        } else {
            for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                optional.push(p(n));
            }
        }

        if cfg.is_moe_layer(l) {
            required.push(p("ffn_gate_inp.weight"));
            required.push(p("ffn_down_exps.weight"));

            let fused_name = p("ffn_gate_up_exps.weight");
            let gate_name = p("ffn_gate_exps.weight");
            let up_name = p("ffn_up_exps.weight");
            let has_fused = present.contains(fused_name.as_str());
            let has_split =
                present.contains(gate_name.as_str()) || present.contains(up_name.as_str());
            if has_fused && has_split {
                bail!(
                    "{arch}: {fused_name} cannot appear beside split {gate_name}/{up_name} on \
                     layer {l}"
                );
            }
            if cfg.is_fused_exps_layer(l) {
                required.push(fused_name);
            } else {
                required.push(gate_name);
                required.push(up_name);
            }

            let bare_epb = p("exp_probs_b");
            let bias_epb = p("exp_probs_b.bias");
            if present.contains(bare_epb.as_str()) && present.contains(bias_epb.as_str()) {
                bail!("{arch}: {bare_epb} and {bias_epb} cannot both appear on layer {l}");
            }
            optional.push(bare_epb);
            optional.push(bias_epb);

            if cfg.shexp_ff > 0 {
                for n in [
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    required.push(p(n));
                }
            }
        } else {
            if cfg.layer_n_ff(l) == 0 {
                bail!(
                    "{arch}: dense layer {l} requires a positive {}",
                    mk("feed_forward_length")
                );
            }
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                required.push(p(n));
            }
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

    // Inline NextN/MTP blocks (`blk.{l}.*` for `n_layer <= l < n_layer + n_layer_nextn` and
    // top-level `nextn.*`) are skipped cleanly (`load_mtp_head` drives `qwen35` only).
    let is_skipped_mtp = |name: &str| -> bool {
        if cfg.n_layer_nextn == 0 {
            return false;
        }
        if name.starts_with("nextn.") {
            return true;
        }
        name.strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(idx, _)| idx.parse::<usize>().ok())
            .is_some_and(|l| l >= cfg.n_layer && l < cfg.n_layer + cfg.n_layer_nextn)
    };

    let mut extra: Vec<&str> = present
        .iter()
        .copied()
        .filter(|n| {
            !known.contains(n)
                && !is_skipped_mtp(n)
                && !n.ends_with(".scale")
                && !n.ends_with(".input_scale")
        })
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
