//! RedNote Dots3Note (`dots3note`): per-layer SWA/full MLA geometry, DSA lightning indexer
//! configuration (`attention.indexer.types`), and full metadata/tensor validation matching
//! `llama.cpp/src/models/dots3note.cpp`.

use super::Config;
use super::dimensions::{model_number, positive_model_dimension, size_fits};
use crate::{meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Parse a required per-layer boolean/integer array (`attention.sliding_window_pattern` or
/// `attention.indexer.types`), accepting either `n_layer` (trunk-only) or `n_layer_all`
/// (including NextN) entries and returning the `n_layer` trunk entries.
fn parse_dots3note_layer_flags(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_layer: usize,
) -> Result<Vec<bool>> {
    let arr = g
        .metadata()
        .get(key)
        .and_then(MetaValue::as_arr)
        .with_context(|| format!("{key} missing or not an array"))?;
    if arr.len() != n_layer && arr.len() != n_layer_all {
        bail!(
            "{key} has {} entries; expected {n_layer} (trunk) or {n_layer_all} (block_count)",
            arr.len()
        );
    }
    arr[..n_layer]
        .iter()
        .enumerate()
        .map(|(il, v)| match v {
            MetaValue::Bool(b) => Ok(*b),
            MetaValue::U64(n) => Ok(*n != 0),
            MetaValue::I64(n) if *n >= 0 => Ok(*n != 0),
            MetaValue::I64(n) => {
                bail!("{key}[{il}] is negative ({n}), expected a bool or non-negative integer")
            }
            other => bail!(
                "{key}[{il}] is {}, expected a bool or non-negative integer",
                meta_value_kind(other)
            ),
        })
        .collect()
}

/// Parse `{arch}.attention.sliding_window_pattern` (`is_swa_impl`) for `dots3note`.
pub(super) fn dots3note_swa_pattern(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    n_layer: usize,
) -> Result<Vec<bool>> {
    parse_dots3note_layer_flags(g, key, n_layer_all, n_layer)
}

/// Parse and validate `{arch}.attention.indexer.types` (`is_indexer_full_impl`) for `dots3note`.
///
/// `dots3note.cpp` runs the lightning indexer on every `!is_swa` layer and omits it on every
/// `is_swa` layer, so `indexer.types` must agree with `!is_swa` across all trunk layers.
pub(super) fn dots3note_indexer_types(
    g: &Gguf,
    arch: &str,
    n_layer_all: usize,
    n_layer: usize,
    swa_layers: &[bool],
) -> Result<Vec<bool>> {
    let key = format!("{arch}.attention.indexer.types");
    let types = parse_dots3note_layer_flags(g, &key, n_layer_all, n_layer)?;
    for (il, (&is_swa, &is_full_ix)) in swa_layers.iter().zip(&types).enumerate() {
        if !is_swa && !is_full_ix {
            bail!("{arch}: non-SWA layer {il} must own a full indexer ({key}[{il}] = true/1)");
        }
        if is_swa && is_full_ix {
            bail!("{arch}: SWA layer {il} cannot own a full indexer ({key}[{il}] = false/0)");
        }
    }
    Ok(types)
}

/// Parse SWA MLA parameters `(kv_lora_rank_swa, head_k_mla_swa, v_head_dim_swa)` for `dots3note`.
pub(super) fn dots3note_mla_swa_keys(
    g: &Gguf,
    arch: &str,
    qk_rope_dim: usize,
) -> Result<(usize, usize, usize)> {
    let mk = |k: &str| format!("{arch}.{k}");
    let kv_key = mk("attention.kv_lora_rank_swa");
    let kv_lora_swa = positive_model_dimension(
        &kv_key,
        meta_u64(g, &kv_key)?.with_context(|| format!("{kv_key} missing"))?,
    )?;
    let k_key = mk("attention.key_length_mla_swa");
    let k_mla_swa = model_number(
        &k_key,
        meta_u64(g, &k_key)?.with_context(|| format!("{k_key} missing"))?,
    )?;
    let Some(nope_swa) = k_mla_swa.checked_sub(qk_rope_dim).filter(|&d| d > 0) else {
        bail!(
            "{arch} MLA SWA: {k_key} ({k_mla_swa}) must exceed {} ({qk_rope_dim})",
            mk("rope.dimension_count")
        );
    };
    let v_key = mk("attention.value_length_mla_swa");
    let v_mla_swa = positive_model_dimension(
        &v_key,
        meta_u64(g, &v_key)?.with_context(|| format!("{v_key} missing"))?,
    )?;
    Ok((kv_lora_swa, nope_swa, v_mla_swa))
}

/// Validate `dots3note` metadata invariants and per-layer MLA/DSA/dense/MoE tensors matching
/// `llama.cpp/src/models/dots3note.cpp`.
pub(super) fn dots3note_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::DOTS3NOTE;
    let mk = |k: &str| format!("{arch}.{k}");

    if cfg.q_lora_rank == 0 {
        bail!("{} must be positive", mk("attention.q_lora_rank"));
    }
    if cfg.kv_lora_rank == 0 {
        bail!("{} must be positive", mk("attention.kv_lora_rank"));
    }
    if cfg.kv_lora_rank_swa == 0 {
        bail!("{} must be positive", mk("attention.kv_lora_rank_swa"));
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
    if !size_fits(cfg.n_head.checked_mul(cfg.v_head_dim)) {
        bail!("{arch}: head_count * value_length_mla does not fit 32 bits");
    }
    let k_swa = cfg.head_k_mla_swa + cfg.qk_rope_dim;
    if !size_fits(cfg.n_head_swa.checked_mul(k_swa)) {
        bail!("{arch}: SWA head_count * key_length_mla_swa does not fit 32 bits");
    }
    if !size_fits(cfg.n_head_swa.checked_mul(cfg.v_head_dim_swa)) {
        bail!("{arch}: SWA head_count * value_length_mla_swa does not fit 32 bits");
    }

    let shared_key = mk("expert_shared_count");
    let shared_count =
        meta_u64(g, &shared_key)?.with_context(|| format!("{shared_key} missing"))?;
    model_number(&shared_key, shared_count)?;

    let grp_key = mk("expert_group_count");
    if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
        bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
    }

    if cfg.n_layer_dense_lead < cfg.n_layer {
        cfg.moe
            .with_context(|| format!("{arch} MoE layers require expert_count"))?;
        if cfg.shexp_ff == 0 {
            bail!("{shared_key} must be positive when MoE layers are present on {arch}");
        }
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let optional: Vec<String> = vec!["output.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        let kv_b_name = p("attn_kv_b.weight");
        if present.contains(kv_b_name.as_str())
            && (!present.contains(p("attn_k_b.weight").as_str())
                || !present.contains(p("attn_v_b.weight").as_str()))
        {
            bail!(
                "{arch}: {kv_b_name} without attn_k_b.weight/attn_v_b.weight (legacy unabsorbed \
                 MLA KV cache) is not supported"
            );
        }

        for n in [
            "attn_norm.weight",
            "attn_q_a_norm.weight",
            "attn_kv_a_norm.weight",
            "attn_k_norm.weight",
            "attn_q_a.weight",
            "attn_q_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
            "attn_output.weight",
            "attn_gate.weight",
            "ffn_norm.weight",
        ] {
            required.push(p(n));
        }

        if cfg.is_indexer_full(l) {
            for n in [
                "indexer.k_norm.weight",
                "indexer.k_norm.bias",
                "indexer.proj.weight",
                "indexer.attn_k.weight",
                "indexer.attn_q_b.weight",
            ] {
                required.push(p(n));
            }
        }

        if l < cfg.n_layer_dense_lead {
            if cfg.layer_n_ff(l) == 0 {
                bail!(
                    "{arch}: dense layer {l} requires a positive {}",
                    mk("feed_forward_length")
                );
            }
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                required.push(p(n));
            }
        } else {
            for n in [
                "ffn_gate_inp.weight",
                "exp_probs_b.bias",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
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
