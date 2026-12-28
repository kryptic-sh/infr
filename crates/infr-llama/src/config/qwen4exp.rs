//! The `qwen4exp` reader: hyper-connections, QSA lightning indexer, PLE n-gram hash
//! embeddings, and tensor/layout validation (`llama.cpp/src/models/qwen4exp.cpp`).

use super::dimensions::model_number;
use super::qwen35::qwen35_recurrent_block;
use super::{ArchCtx, Config};
use crate::{
    check_per_layer_len, md_arr, md_u64_arr, meta_bool, meta_u32, meta_u64, meta_value_kind,
};
use anyhow::{Context, Result, bail};
use infr_core::{DType, WeightSource, loader::MetaValue};
use infr_gguf::Gguf;

/// Maximum n-gram window size supported by `qwen4exp` PLE (`LLAMA_MAX_PLE_NGRAM`).
pub const MAX_PLE_NGRAM: usize = 8;

/// Maximum hash heads supported by `qwen4exp` PLE (`LLAMA_MAX_PLE_HEADS`).
pub const MAX_PLE_HEADS: usize = 64;

/// `qwen4exp` per-layer n-gram hash embedding configuration, read when `{arch}.ple.layers` is
/// present (`None` otherwise). Kept in its own field ([`Config::qwen4_ple`]) so Gemma E2B's
/// [`Config::n_embd_per_layer`] paths are never triggered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4PleConfig {
    /// Trunk linear-attention layer index where PLE runs (`ple.layers[0]`).
    pub layer: usize,
    /// Maximum n-gram length (`ple.ngram_size`, in `2..=MAX_PLE_NGRAM`).
    pub ngram_size: usize,
    /// Hash heads per n-gram order (`ple.heads_per_ngram`).
    pub heads_per_ngram: usize,
    /// Total hash heads: `(ngram_size - 1) * heads_per_ngram`.
    pub head_count: usize,
    /// Width of each row in `per_layer_token_embd.weight` (`embedding_length_per_layer_input`).
    pub head_dim: usize,
    /// Dilated depthwise causal conv1d kernel size (`ple.conv_kernel`).
    pub conv_kernel: usize,
    /// Token id that resets the preceding n-gram window (`ple.eos_token_id`).
    pub eos_token_id: u32,
    /// Placeholder token id for embeddings-only batches (`ple.image_token_id`, falling back to
    /// `eos_token_id` when absent or `0`).
    pub image_token_id: u32,
    /// 64-bit mixing multipliers, one per n-gram position (`ple.layer_multipliers`).
    pub layer_multipliers: Vec<u64>,
    /// Starting row offset of each hash head in `per_layer_token_embd.weight` (`ple.head_offsets`).
    pub head_offsets: Vec<u32>,
    /// Modulus / vocabulary size of each hash head (`ple.head_vocab_sizes`).
    pub head_vocab_sizes: Vec<u32>,
}

impl Qwen4PleConfig {
    /// Minimum row count required of `per_layer_token_embd.weight` to cover every head's
    /// `[offset, offset + vocab_size)` span.
    pub fn min_rows(&self) -> usize {
        self.head_offsets
            .iter()
            .zip(&self.head_vocab_sizes)
            .map(|(&off, &vocab)| off as usize + vocab as usize)
            .max()
            .unwrap_or(0)
    }
}

/// `qwen4exp` routed-expert width (`expert_feed_forward_length`): optional scalar or uniform array
/// of length `n_layer_all` (`qwen4exp.cpp` calls `get_key_or_arr(..., n_layer_all, false)`),
/// falling back to `default_ff` (`n_ff / n_used`) when absent.
pub(super) fn qwen4exp_expert_ff(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    default_ff: usize,
) -> Result<usize> {
    let Some(value) = g.metadata().get(key) else {
        return Ok(default_ff);
    };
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
            widths.push(model_number(&format!("{key}[{i}]"), w)?);
        }
        if let Some(&first) = widths.first()
            && widths.iter().any(|&w| w != first)
        {
            bail!("{key} = {widths:?}: infr requires a uniform expert width across all layers");
        }
        return Ok(widths.first().copied().unwrap_or(default_ff));
    }
    let width = meta_u64(g, key)?.expect("key present");
    model_number(key, width)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ArchCtx<'_> {
    /// `qwen4exp` hyper-connection `(hc_mult, hc_low_rank)`; `(0, 0)` on every other arch (or
    /// `hc_mult` is read by `v4_counts` on `deepseek4`).
    pub(super) fn qwen4exp_hc_keys(&self) -> Result<(usize, usize)> {
        if !self.qwen4exp {
            return Ok((0, 0));
        }
        let count_key = self.mk("hyper_connection.count");
        let hc_mult = model_number(&count_key, self.req_u64("hyper_connection.count")?)?;
        if hc_mult <= 1 {
            bail!("{count_key} must be greater than one, got {hc_mult}");
        }
        let hc_low_rank = self.req_dim("hyper_connection.low_rank")?;
        Ok((hc_mult, hc_low_rank))
    }

    /// `qwen4exp` QSA lightning indexer keys: `(indexer_n_head, indexer_head_size,
    /// indexer_top_k, compress_ratios, indexer_kpool)`.
    pub(super) fn qwen4exp_indexer_keys(
        &self,
        n_layer_all: usize,
        n_layer: usize,
    ) -> Result<(usize, usize, usize, Vec<usize>, usize)> {
        if !self.qwen4exp {
            return Ok((0, 0, 0, Vec::new(), 0));
        }
        let n_head = self.req_dim("attention.indexer.head_count")?;
        let head_size = self.req_dim("attention.indexer.key_length")?;
        let top_k = self.req_dim("attention.indexer.top_k")?;

        let ratios_key = self.mk("attention.compress_ratios");
        let mut ratios = match self.g.metadata().get(&ratios_key) {
            None => vec![0; n_layer_all],
            Some(MetaValue::Arr(arr)) => {
                check_per_layer_len(&ratios_key, arr.len(), n_layer_all)?;
                let mut out = Vec::with_capacity(n_layer_all);
                for (i, v) in arr.iter().enumerate() {
                    let r = match v {
                        MetaValue::U64(n) => *n,
                        MetaValue::I64(n) if *n >= 0 => *n as u64,
                        MetaValue::I64(n) => {
                            bail!("{ratios_key}[{i}] is negative ({n}), expected non-negative")
                        }
                        other => bail!(
                            "{ratios_key}[{i}] is {}, not a non-negative integer",
                            meta_value_kind(other)
                        ),
                    };
                    out.push(model_number(&format!("{ratios_key}[{i}]"), r)?);
                }
                out
            }
            Some(v) => {
                let r = match v {
                    MetaValue::U64(n) => *n,
                    MetaValue::I64(n) if *n >= 0 => *n as u64,
                    MetaValue::I64(n) => {
                        bail!("{ratios_key} is negative ({n}), expected non-negative")
                    }
                    other => bail!(
                        "{ratios_key} is {}, not a non-negative integer or array",
                        meta_value_kind(other)
                    ),
                };
                vec![model_number(&ratios_key, r)?; n_layer_all]
            }
        };

        let mut kpool = 0usize;
        for &r in &ratios {
            if r == 0 {
                continue;
            }
            if kpool != 0 && r != kpool {
                bail!("QSA layers must share one compress ratio, got {kpool} and {r}");
            }
            kpool = r;
        }
        if kpool == 1 || (kpool > 0 && !top_k.is_multiple_of(kpool)) {
            bail!(
                "QSA needs a compress ratio above 1 that divides the budget, got {kpool} and \
                 {top_k}"
            );
        }

        ratios.truncate(n_layer);
        Ok((n_head, head_size, top_k, ratios, kpool))
    }

    /// `qwen4exp` PLE n-gram hash embedding config; `None` when `ple.layers` is absent or empty.
    pub(super) fn qwen4exp_ple(
        &self,
        n_layer_all: usize,
        n_layer: usize,
        full_attn_interval: usize,
    ) -> Result<Option<Qwen4PleConfig>> {
        if !self.qwen4exp {
            return Ok(None);
        }
        let layers_key = self.mk("ple.layers");
        let Some(arr) = md_arr(self.g.metadata(), &layers_key)? else {
            return Ok(None);
        };
        if arr.is_empty() {
            return Ok(None);
        }
        if arr.len() != 1 {
            bail!(
                "{layers_key} lists {} layers, but only one PLE layer is supported",
                arr.len()
            );
        }
        let layer_val = match &arr[0] {
            MetaValue::U64(n) => *n,
            MetaValue::I64(n) if *n >= 0 => *n as u64,
            MetaValue::I64(n) => {
                bail!("{layers_key}[0] is negative ({n}), expected a non-negative integer")
            }
            other => bail!(
                "{layers_key}[0] is {}, not a non-negative integer",
                meta_value_kind(other)
            ),
        };
        let layer = model_number(&format!("{layers_key}[0]"), layer_val)?;
        if layer >= n_layer_all {
            bail!("PLE layer {layer} is out of range (block_count = {n_layer_all})");
        }
        if !qwen35_recurrent_block(layer, n_layer, full_attn_interval) {
            bail!("PLE layer {layer} is not a linear attention layer");
        }

        let ngram_key = self.mk("ple.ngram_size");
        let ngram_size = self.req_dim("ple.ngram_size")?;
        if !(2..=MAX_PLE_NGRAM).contains(&ngram_size) {
            bail!("{ngram_key} = {ngram_size} is out of range (expected 2..={MAX_PLE_NGRAM})");
        }
        let heads_per_ngram = self.req_dim("ple.heads_per_ngram")?;
        let head_count = (ngram_size - 1)
            .checked_mul(heads_per_ngram)
            .filter(|&h| h > 0 && h <= MAX_PLE_HEADS)
            .with_context(|| {
                format!(
                    "PLE head count ({ngram_size} - 1) * {heads_per_ngram} is out of range \
                     (expected 1..={MAX_PLE_HEADS})"
                )
            })?;
        let conv_kernel = self.req_dim("ple.conv_kernel")?;
        let head_dim = self.req_dim("embedding_length_per_layer_input")?;

        let eos_key = self.mk("ple.eos_token_id");
        let eos_token_id =
            meta_u32(self.g, &eos_key)?.with_context(|| format!("{eos_key} missing"))?;
        let img_key = self.mk("ple.image_token_id");
        let raw_img = meta_u32(self.g, &img_key)?.unwrap_or(0);
        let image_token_id = if raw_img != 0 { raw_img } else { eos_token_id };

        let mult_key = self.mk("ple.layer_multipliers");
        let mult_arr = md_u64_arr(self.g.metadata(), &mult_key)?
            .with_context(|| format!("{mult_key} missing"))?;
        if mult_arr.len() < ngram_size {
            bail!(
                "{mult_key} has {} entries, but at least {ngram_size} are required",
                mult_arr.len()
            );
        }
        if mult_arr.len() > MAX_PLE_NGRAM {
            bail!(
                "{mult_key} has {} entries, at most {MAX_PLE_NGRAM} are supported",
                mult_arr.len()
            );
        }
        let layer_multipliers: Vec<u64> = mult_arr[..ngram_size]
            .iter()
            .map(|v| match v {
                MetaValue::U64(n) => *n,
                MetaValue::I64(n) => *n as u64,
                _ => unreachable!("`md_u64_arr` validates non-negative integer entries"),
            })
            .collect();

        let off_key = self.mk("ple.head_offsets");
        let vocab_key = self.mk("ple.head_vocab_sizes");
        let off_arr = md_u64_arr(self.g.metadata(), &off_key)?
            .with_context(|| format!("{off_key} missing"))?;
        let vocab_arr = md_u64_arr(self.g.metadata(), &vocab_key)?
            .with_context(|| format!("{vocab_key} missing"))?;
        for (k, len) in [(&off_key, off_arr.len()), (&vocab_key, vocab_arr.len())] {
            if len < head_count {
                bail!("{k} has {len} entries, but at least {head_count} are required");
            }
            if len > MAX_PLE_HEADS {
                bail!("{k} has {len} entries, at most {MAX_PLE_HEADS} are supported");
            }
        }

        let max_i32 = i32::MAX as u64;
        let mut head_offsets = Vec::with_capacity(head_count);
        let mut head_vocab_sizes = Vec::with_capacity(head_count);
        for h in 0..head_count {
            let off = match &off_arr[h] {
                MetaValue::U64(n) => *n,
                MetaValue::I64(n) => *n as u64,
                _ => unreachable!(),
            };
            let vocab = match &vocab_arr[h] {
                MetaValue::U64(n) => *n,
                MetaValue::I64(n) => *n as u64,
                _ => unreachable!(),
            };
            if vocab == 0 || off > max_i32 || vocab > max_i32 || off.saturating_add(vocab) > max_i32
            {
                bail!("PLE head {h} range (offset={off}, vocab={vocab}) does not fit int32");
            }
            head_offsets.push(off as u32);
            head_vocab_sizes.push(vocab as u32);
        }

        Ok(Some(Qwen4PleConfig {
            layer,
            ngram_size,
            heads_per_ngram,
            head_count,
            head_dim,
            conv_kernel,
            eos_token_id,
            image_token_id,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
        }))
    }
}

/// Validate `qwen4exp` invariants, required/optional tensors, shapes, and refuse unknown layouts
/// or unsupported variants by name (`qwen4exp.cpp::load_arch_hparams` / `load_arch_tensors`).
pub(super) fn qwen4exp_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::QWEN4EXP;
    let mk = |k: &str| format!("{arch}.{k}");

    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }
    let value = mk("attention.value_length");
    if let Some(v) = meta_u64(g, &value)?.filter(|&v| v != cfg.head_dim as u64) {
        bail!(
            "{value} = {v} differs from {}: {arch} requires equal key/value head widths",
            cfg.head_dim
        );
    }
    if cfg.ssm_d_state.checked_mul(cfg.ssm_dt_rank) != Some(cfg.ssm_d_inner) {
        bail!(
            "{} ({}) * {} ({}) != {} ({})",
            mk("ssm.state_size"),
            cfg.ssm_d_state,
            mk("ssm.time_step_rank"),
            cfg.ssm_dt_rank,
            mk("ssm.inner_size"),
            cfg.ssm_d_inner
        );
    }
    if !cfg.indexer_head_size.is_multiple_of(2) {
        bail!(
            "{} = {} must be even",
            mk("attention.indexer.key_length"),
            cfg.indexer_head_size
        );
    }
    if cfg.indexer_kpool > 0 && cfg.indexer_head_size < cfg.rope_dim {
        bail!(
            "{} = {} is narrower than {} = {}",
            mk("attention.indexer.key_length"),
            cfg.indexer_head_size,
            mk("rope.dimension_count"),
            cfg.rope_dim
        );
    }
    let mc = cfg.moe.context("qwen4exp requires MoE metadata")?;
    if mc.n_ff_exp == 0 {
        bail!("{} missing or zero", mk("expert_feed_forward_length"));
    }
    if cfg.shexp_ff == 0 {
        bail!(
            "{} missing or zero",
            mk("expert_shared_feed_forward_length")
        );
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "output_hc_norm.weight".into(),
        "output_hc_down.weight".into(),
        "output_hc_up.weight".into(),
    ];
    let mut optional: Vec<String> = vec!["output.weight".into()];

    if cfg.qwen4_ple.is_some() {
        required.push("per_layer_token_embd.weight".into());
        optional.push("per_layer_token_embd.scale".into());
        if let Some(scale) = g
            .tensors()
            .iter()
            .find(|t| t.name == "per_layer_token_embd.scale")
            && scale.dtype != DType::F32
        {
            bail!(
                "per_layer_token_embd.scale must be F32, got {:?}",
                scale.dtype
            );
        }
    }

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "hc_attn_norm.weight",
            "hc_attn_down.weight",
            "hc_attn_up.weight",
            "hc_attn_inject.weight",
            "hc_ffn_norm.weight",
            "hc_ffn_down.weight",
            "hc_ffn_up.weight",
            "hc_ffn_inject.weight",
        ] {
            required.push(p(n));
        }

        if cfg.is_qwen4exp_attn_layer(l) {
            for n in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "indexer.q_proj.weight",
                "indexer.k_proj.weight",
                "indexer.q_norm.weight",
                "indexer.k_norm.weight",
            ] {
                required.push(p(n));
            }
        } else {
            for n in [
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_beta.weight",
                "ssm_alpha.weight",
                "ssm_norm.weight",
                "ssm_out.weight",
            ] {
                required.push(p(n));
            }
        }

        if cfg.is_qwen4exp_ple_layer(l) {
            for n in [
                "ple_key.weight",
                "ple_value.weight",
                "ple_norm_key.weight",
                "ple_norm_query.weight",
                "ple_norm_conv.weight",
                "ple_conv1d.weight",
            ] {
                required.push(p(n));
            }
        }

        required.push(p("ffn_gate_inp.weight"));
        required.push(p("ffn_down_exps.weight"));
        let fused_name = p("ffn_gate_up_exps.weight");
        let gate_name = p("ffn_gate_exps.weight");
        let up_name = p("ffn_up_exps.weight");
        let has_fused = present.contains(fused_name.as_str());
        let has_split = present.contains(gate_name.as_str()) || present.contains(up_name.as_str());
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

        for n in [
            "ffn_gate_inp_shexp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ] {
            required.push(p(n));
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

    // Inline MTP blocks (`blk.{l}.*` for `n_layer <= l < n_layer + n_layer_nextn` and top-level
    // `nextn.*`) are skipped cleanly like `qwen35`; any other unrecognized tensor is refused.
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

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Config {
    /// `qwen4exp`: whether trunk layer `il` is a QSA full-attention layer (every
    /// `full_attention_interval`-th trunk layer). `false` for every other model.
    pub fn is_qwen4exp_attn_layer(&self, il: usize) -> bool {
        self.qwen4exp
            && il < self.n_layer
            && self.full_attn_interval > 0
            && (il + 1).is_multiple_of(self.full_attn_interval)
    }

    /// `qwen4exp`: whether trunk layer `il` is a gated-DeltaNet linear-attention layer.
    /// `false` for every other model.
    pub(crate) fn is_qwen4exp_delta_layer(&self, il: usize) -> bool {
        self.qwen4exp && il < self.n_layer && !self.is_qwen4exp_attn_layer(il)
    }

    /// `qwen4exp`: whether trunk layer `il` carries the PLE n-gram hash embedding module.
    pub fn is_qwen4exp_ple_layer(&self, il: usize) -> bool {
        self.qwen4exp && self.qwen4_ple.as_ref().is_some_and(|p| p.layer == il)
    }
}
