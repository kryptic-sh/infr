//! Cohere 2 (`cohere2` and `cohere2moe`) metadata parsing and tensor validation matching
//! `llama.cpp/src/models/cohere2.cpp` and `src/models/cohere2moe.cpp`.

use super::Config;
use super::dimensions::{model_number, positive_model_dimension};
use crate::{check_per_layer_len, meta_f64, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Parse `{arch}.attention.sliding_window_pattern` (array of bool/int or scalar period
/// defaulting to `default_pattern`) matching `llama_model_base::load_swa_pattern`.
pub(super) fn parse_swa_pattern_with_default(
    g: &Gguf,
    arch: &str,
    n_layer_all: usize,
    n_layer: usize,
    default_pattern: usize,
    dense_first: bool,
) -> Result<Vec<bool>> {
    let key = format!("{arch}.attention.sliding_window_pattern");
    match g.metadata().get(&key) {
        Some(MetaValue::Arr(arr)) => {
            if arr.len() != n_layer_all && !(n_layer_all != n_layer && arr.len() == n_layer) {
                check_per_layer_len(&key, arr.len(), n_layer_all)?;
            }
            let mut out = Vec::with_capacity(n_layer);
            for (il, v) in arr.iter().take(n_layer).enumerate() {
                let is_swa = match v {
                    MetaValue::Bool(b) => *b,
                    MetaValue::U64(n) => *n != 0,
                    MetaValue::I64(n) if *n >= 0 => *n != 0,
                    MetaValue::I64(n) => {
                        bail!(
                            "{key}[{il}] is negative ({n}), expected a bool or non-negative integer"
                        )
                    }
                    other => bail!(
                        "{key}[{il}] is {}, expected a bool or non-negative integer",
                        meta_value_kind(other)
                    ),
                };
                out.push(is_swa);
            }
            Ok(out)
        }
        Some(v) => {
            let n_pattern = match v {
                MetaValue::U64(n) => model_number(&key, *n)?,
                MetaValue::I64(n) if *n >= 0 => model_number(&key, *n as u64)?,
                MetaValue::I64(n) => {
                    bail!("{key} is negative ({n}), expected a non-negative integer or array")
                }
                other => bail!(
                    "{key} is {}, expected a non-negative integer or array",
                    meta_value_kind(other)
                ),
            };
            Ok((0..n_layer)
                .map(|il| swa_pattern_at(il, n_pattern, dense_first))
                .collect())
        }
        None => Ok((0..n_layer)
            .map(|il| swa_pattern_at(il, default_pattern, dense_first))
            .collect()),
    }
}

/// Parse `{arch}.attention.sliding_window_pattern` (array of bool/int or scalar period
/// defaulting to `4`) matching `llama_model_base::load_swa_pattern`.
pub(super) fn parse_swa_pattern(
    g: &Gguf,
    arch: &str,
    n_layer_all: usize,
    n_layer: usize,
    dense_first: bool,
) -> Result<Vec<bool>> {
    parse_swa_pattern_with_default(g, arch, n_layer_all, n_layer, 4, dense_first)
}

/// Parse `{arch}.attention.sliding_window_pattern` (array of bool/int or scalar period defaulting
/// to `4`) and derive `(swa_layers, rope_pattern)` for `cohere2` (`dense_first = false`,
/// `rope_pattern[il] = swa_layers[il]`) or `cohere2moe` (`dense_first = true`,
/// `rope_pattern[il] = swa_layers[il] || il < n_layer_dense_lead`).
pub(super) fn cohere2_swa_and_rope(
    g: &Gguf,
    arch: &str,
    n_layer_all: usize,
    n_layer: usize,
    n_layer_dense_lead: usize,
    dense_first: bool,
) -> Result<(Vec<bool>, Vec<bool>)> {
    let swa_layers = parse_swa_pattern(g, arch, n_layer_all, n_layer, dense_first)?;
    let rope_pattern = (0..n_layer)
        .map(|il| swa_layers[il] || (dense_first && il < n_layer_dense_lead))
        .collect();
    Ok((swa_layers, rope_pattern))
}

fn swa_pattern_at(il: usize, n_pattern: usize, dense_first: bool) -> bool {
    if n_pattern == 0 {
        true
    } else if dense_first {
        !il.is_multiple_of(n_pattern)
    } else {
        (il % n_pattern) < (n_pattern - 1)
    }
}

/// Read required `{arch}.logit_scale` (`cohere2.cpp` / `cohere2moe.cpp`).
pub(super) fn cohere2_logit_scale(g: &Gguf, arch: &str) -> Result<f32> {
    let key = format!("{arch}.logit_scale");
    let v = meta_f64(g, &key)?.with_context(|| format!("{key} missing"))?;
    let s = v as f32;
    if !s.is_finite() {
        bail!("{key} = {v} must be finite");
    }
    Ok(s)
}

/// Validate `cohere2` and `cohere2moe` invariants and required/optional tensor inventory against
/// `llama.cpp/src/models/cohere2.cpp` and `src/models/cohere2moe.cpp`.
pub(super) fn cohere2_checks(g: &Gguf, cfg: &Config, is_moe: bool) -> Result<()> {
    let arch = if is_moe {
        crate::arch::COHERE2MOE
    } else {
        crate::arch::COHERE2
    };
    let mk = |k: &str| format!("{arch}.{k}");

    let val_key = mk("attention.value_length");
    if let Some(raw) = meta_u64(g, &val_key)? {
        let v = positive_model_dimension(&val_key, raw)?;
        if v != cfg.head_dim {
            bail!(
                "{val_key} = {v} differs from key width {}: {arch} requires equal Q/K/V head dims",
                cfg.head_dim
            );
        }
    }

    if !is_moe && cfg.n_head * cfg.head_dim != cfg.n_embd {
        bail!(
            "{}: {} * {} ({}) must equal {} ({}) for dense cohere2",
            arch,
            mk("attention.head_count"),
            mk("attention.key_length"),
            cfg.n_head * cfg.head_dim,
            mk("embedding_length"),
            cfg.n_embd,
        );
    }

    if is_moe {
        if cfg.rope_dim != cfg.head_dim {
            bail!(
                "{}: {} ({}) must equal head width ({})",
                arch,
                mk("rope.dimension_count"),
                cfg.rope_dim,
                cfg.head_dim,
            );
        }
        if cfg.n_layer_dense_lead > cfg.n_layer {
            bail!(
                "{} ({}) exceeds {} ({})",
                mk("leading_dense_block_count"),
                cfg.n_layer_dense_lead,
                mk("block_count"),
                cfg.n_layer,
            );
        }
        let grp_key = mk("expert_group_count");
        if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
            bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
        }
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let mut optional: Vec<String> = Vec::new();
    if is_moe {
        optional.push("output.weight".into());
    }

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        required.push(p("attn_norm.weight"));
        required.push(p("attn_output.weight"));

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
                "{arch}: {qkv_name} cannot appear beside split {q_name}/{k_name}/{v_name} on \
                 layer {l}"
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

        if is_moe && cfg.is_moe_layer(l) {
            required.push(p("ffn_gate_inp.weight"));
            required.push(p("ffn_down_exps.weight"));
            if cfg.is_fused_exps_layer(l) {
                required.push(p("ffn_gate_up_exps.weight"));
            } else {
                required.push(p("ffn_gate_exps.weight"));
                required.push(p("ffn_up_exps.weight"));
            }
            if cfg.shexp_ff > 0 {
                required.push(p("ffn_gate_shexp.weight"));
                required.push(p("ffn_up_shexp.weight"));
                required.push(p("ffn_down_shexp.weight"));
            }
        } else {
            if cfg.layer_n_ff(l) == 0 {
                bail!(
                    "{arch}: dense layer {l} requires a positive {}",
                    mk("feed_forward_length")
                );
            }
            required.push(p("ffn_gate.weight"));
            required.push(p("ffn_up.weight"));
            required.push(p("ffn_down.weight"));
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
    let is_skipped_mtp = |name: &str| -> bool {
        if !is_moe || cfg.n_layer_nextn == 0 {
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
