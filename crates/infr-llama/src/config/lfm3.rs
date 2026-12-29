//! The LFM3 reader: short-convolution layers, sandwich norms and the window pattern.

use super::dimensions::kv_heads_count;
use super::{ArchCtx, Config};
use crate::meta_bool;
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Validate a per-layer `attention.head_count_kv` array where `0` marks a short-convolution
/// layer and every non-zero entry must share one `n_kv` dividing `n_head` ([`kv_heads_count`]).
pub(super) fn lfm_kv_array_kinds(
    arr: &[MetaValue],
    key: &str,
    n_layer: usize,
    head_key: &str,
    n_head: usize,
) -> Result<(usize, Vec<bool>)> {
    let counts: Vec<u64> = arr
        .iter()
        .map(|v| v.as_u64().with_context(|| format!("{key} holds {v:?}")))
        .collect::<Result<_>>()?;
    if counts.len() != n_layer {
        bail!("{key} has {} entries for {n_layer} layers", counts.len());
    }
    for (layer, &count) in counts.iter().enumerate().filter(|&(_, &c)| c > 0) {
        kv_heads_count(&format!("{key}[{layer}]"), count, head_key, n_head)?;
    }
    let mut attn = counts.iter().copied().filter(|&c| c > 0);
    let n_kv = attn
        .next()
        .with_context(|| format!("{key}: no attention layer"))?;
    if let Some(other) = attn.find(|&c| c != n_kv) {
        bail!("{key}: attention layers with {n_kv} and {other} KV heads are not supported");
    }
    Ok((n_kv as usize, counts.iter().map(|&c| c == 0).collect()))
}

/// LFM3's per-layer `attention.head_count_kv` (`key`): `0` marks a short-convolution layer, and
/// every attention layer must carry the same count, one that divides the query head count
/// `head_key` names ([`kv_heads_count`]), which is returned as the model's `n_kv` beside the
/// per-layer short-convolution flags.
pub(super) fn lfm3_layer_kinds(
    g: &Gguf,
    key: &str,
    n_layer: usize,
    head_key: &str,
    n_head: usize,
) -> Result<(usize, Vec<bool>)> {
    let arr = g
        .metadata()
        .get(key)
        .and_then(MetaValue::as_arr)
        .with_context(|| format!("{key} missing or not a per-layer array"))?;
    lfm_kv_array_kinds(arr, key, n_layer, head_key, n_head)
}

/// Whether an LFM3 file carries sandwich norms. `lfm3.cpp` loads `attn_post_norm` and
/// `ffn_post_norm` as optional, but refuses a layer with only one of them; infr also refuses a
/// file whose layers disagree, since the norms are loaded under one flag.
pub(super) fn lfm3_sandwich_norm(g: &Gguf, n_layer: usize) -> Result<bool> {
    let has = |l: usize, s: &str| {
        let name = format!("blk.{l}.{s}");
        g.tensors().iter().any(|t| t.name == name)
    };
    let per_layer: Vec<(bool, bool)> = (0..n_layer)
        .map(|l| {
            (
                has(l, "post_attention_norm.weight"),
                has(l, "post_ffw_norm.weight"),
            )
        })
        .collect();
    if let Some(l) = per_layer.iter().position(|&(a, f)| a != f) {
        bail!("LFM3 layer {l} carries only one of post_attention_norm / post_ffw_norm");
    }
    let first = per_layer.first().is_some_and(|&(a, _)| a);
    if per_layer.iter().any(|&(a, _)| a != first) {
        bail!("LFM3 layers disagree on carrying sandwich norms");
    }
    Ok(first)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ArchCtx<'_> {
    /// LFM3's `(swa_layers, shortconv_l_cache)`, with the checks on its layer layout; empty and
    /// zero on every other arch.
    pub(super) fn lfm3_extras(
        &self,
        n_layer: usize,
        shortconv_layers: &[bool],
    ) -> Result<(Vec<bool>, usize)> {
        let Self { g, lfm3, .. } = *self;
        let mk = |k: &str| self.mk(k);
        let req_dim = |k: &str| self.req_dim(k);
        // LFM3 extras, read as `lfm3.cpp::load_arch_hparams` reads them.
        let (swa_layers, shortconv_l_cache) = if lfm3 {
            // A file declaring `attention.causal = false` is the non-causal "d1" variant, whose
            // full-attention layers read the prompt both ways with no cache at all — a different
            // model from the causal one this port runs.
            if meta_bool(g, &mk("attention.causal"))? == Some(false) {
                bail!(
                    "{} = false (the non-causal LFM3 variant) is not supported",
                    mk("attention.causal")
                );
            }
            let key = mk("attention.sliding_window_pattern");
            let swa: Vec<bool> = g
                .metadata()
                .get(&key)
                .and_then(MetaValue::as_arr)
                .with_context(|| format!("{key} missing or not an array"))?
                .iter()
                .map(|v| match v {
                    MetaValue::Bool(b) => Ok(*b),
                    other => bail!("{key} holds {other:?}, not a bool"),
                })
                .collect::<Result<_>>()?;
            if swa.len() != n_layer {
                bail!("{key} has {} entries for {n_layer} layers", swa.len());
            }
            if !swa.iter().any(|&w| w) {
                bail!("LFM3 requires sliding window attention layers; {key} marks none");
            }
            // `lfm3.cpp::load_arch_tensors` creates `rope_freqs` as a required tensor on the
            // first full-attention layer (window layers take none), so a file with a full layer
            // and no divisors is refused there rather than roped without them.
            let full_layer = (0..n_layer).find(|&l| !shortconv_layers[l] && !swa[l]);
            if let Some(l) = full_layer
                && !g.tensors().iter().any(|t| t.name == "rope_freqs.weight")
            {
                bail!("LFM3 full-attention layer {l} needs rope_freqs.weight, which is missing");
            }
            let l_cache = req_dim("shortconv.l_cache")?;
            if l_cache < 2 {
                bail!(
                    "{} = {l_cache}: the short convolution needs a history",
                    mk("shortconv.l_cache")
                );
            }
            (swa, l_cache)
        } else {
            (Vec::new(), 0)
        };
        Ok((swa_layers, shortconv_l_cache))
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Config {
    /// LFM3: whether layer `il` is a gated short-convolution layer (vs attention). `false` for
    /// every layer of every other arch.
    pub fn is_shortconv_layer(&self, il: usize) -> bool {
        self.shortconv_layers.get(il).copied().unwrap_or(false)
    }
}
