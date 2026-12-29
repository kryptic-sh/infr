//! The LFM2 and LFM2-MoE readers: layer kinds, short-convolution kernel width, optional uniform
//! SWA on attention layers, and full metadata/tensor validation (`llama.cpp/src/models/lfm2.cpp`
//! and `src/models/lfm2moe.cpp`).

use super::dimensions::kv_heads_dimension;
use super::lfm3::lfm_kv_array_kinds;
use super::{ArchCtx, Config};
use crate::{meta_bool, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Parse `{arch}.attention.head_count_kv` for `lfm2` / `lfm2moe`: either a scalar (or absent,
/// defaulting to `n_head`, all attention layers) or a per-layer array where `0` marks a
/// short-convolution layer and every attention layer shares one `n_kv` dividing `n_head`.
pub(super) fn lfm2_layer_kinds(
    g: &Gguf,
    key: &str,
    n_layer: usize,
    head_key: &str,
    n_head: usize,
) -> Result<(usize, Vec<bool>)> {
    let Some(value) = g.metadata().get(key) else {
        return Ok((n_head, vec![false; n_layer]));
    };
    if let Some(arr) = value.as_arr() {
        return lfm_kv_array_kinds(arr, key, n_layer, head_key, n_head);
    }
    let n_kv = kv_heads_dimension(
        key,
        value,
        "an integer or per-layer array",
        head_key,
        n_head,
    )?;
    Ok((n_kv, vec![false; n_layer]))
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ArchCtx<'_> {
    /// LFM2 / LFM2-MoE `(swa_layers, shortconv_l_cache)` and causal/decision-head checks.
    pub(super) fn lfm2_extras(
        &self,
        swa_window: usize,
        shortconv_layers: &[bool],
    ) -> Result<(Vec<bool>, usize)> {
        let Self {
            g, lfm2, lfm2_moe, ..
        } = *self;
        if !lfm2 {
            return Ok((Vec::new(), 0));
        }
        let mk = |k: &str| self.mk(k);
        if meta_bool(g, &mk("attention.causal"))? == Some(false) {
            bail!(
                "{} = false (a non-causal {} model) is not supported",
                mk("attention.causal"),
                self.arch
            );
        }
        if !lfm2_moe && let Some(dec) = meta_u64(g, &mk("decision_block_count"))?.filter(|&n| n > 0)
        {
            bail!(
                "{} = {dec} (LFM2 decision-head model) is not supported",
                mk("decision_block_count")
            );
        }
        let l_cache = self.req_dim("shortconv.l_cache")?;
        if l_cache < 2 {
            bail!(
                "{} = {l_cache}: the short convolution needs a history",
                mk("shortconv.l_cache")
            );
        }
        // `lfm2.cpp`: when `attention.sliding_window > 0`, every non-recurrent (attention) layer
        // uses sliding-window attention; `lfm2moe.cpp` never enables SWA (`swa_window == 0`).
        let swa_layers = if swa_window > 0 {
            shortconv_layers.iter().map(|&sc| !sc).collect()
        } else {
            Vec::new()
        };
        Ok((swa_layers, l_cache))
    }
}

/// Validate `lfm2` / `lfm2moe` invariants and required/optional tensors against
/// `llama.cpp/src/models/lfm2.cpp` and `src/models/lfm2moe.cpp`.
pub(super) fn lfm2_checks(g: &Gguf, cfg: &Config, is_moe: bool) -> Result<()> {
    let arch = if is_moe {
        crate::arch::LFM2MOE
    } else {
        crate::arch::LFM2
    };
    let mk = |k: &str| format!("{arch}.{k}");

    let value_key = mk("attention.value_length");
    if let Some(v) = meta_u64(g, &value_key)?.filter(|&v| v != cfg.head_dim as u64) {
        bail!(
            "{value_key} = {v} differs from the key width {}: {arch} requires equal key and value widths",
            cfg.head_dim
        );
    }
    if is_moe && cfg.n_layer_dense_lead > cfg.n_layer {
        bail!(
            "{} ({}) exceeds block_count ({})",
            mk("leading_dense_block_count"),
            cfg.n_layer_dense_lead,
            cfg.n_layer
        );
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    if present.contains("dense_2_out.weight") || present.contains("dense_2_out.bias") {
        bail!("{arch}: dense_2_out ColBert head tensors are not supported");
    }

    let mut required: Vec<String> =
        vec!["token_embd.weight".into(), "token_embd_norm.weight".into()];
    let optional: Vec<String> = vec!["output.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        required.push(p("attn_norm.weight"));
        required.push(p("ffn_norm.weight"));

        if cfg.is_shortconv_layer(l) {
            for n in [
                "shortconv.conv.weight",
                "shortconv.in_proj.weight",
                "shortconv.out_proj.weight",
            ] {
                required.push(p(n));
            }
        } else {
            for n in [
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "attn_output.weight",
            ] {
                required.push(p(n));
            }
            if present.contains(p("attn_qkv.weight").as_str()) {
                required.push(p("attn_qkv.weight"));
            } else {
                for n in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                    required.push(p(n));
                }
            }
            if cfg.qkv_bias {
                for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                    required.push(p(n));
                }
            }
        }

        if is_moe && cfg.is_moe_layer(l) {
            for n in [
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "exp_probs_b.bias",
            ] {
                required.push(p(n));
            }
        } else {
            if cfg.layer_n_ff(l) == 0 {
                bail!(
                    "{arch}: dense FFN layer {l} requires a positive {}",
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
