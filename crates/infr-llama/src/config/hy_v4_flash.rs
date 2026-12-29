//! Tencent Hy4-Flash (`hy_v4_flash`): hybrid SWA + pooled-sparse-indexer MLA, sandwich norms,
//! iHC, optional LatentMoE projection, IMROPE sections, and optional Engram PLE modules matching
//! `llama.cpp/src/models/hy-v4-flash.cpp`.

use super::Config;
use super::deepseek41::{Dsv41EngramConfig, read_signed_i32_scalar, read_u32_layer_list};
use super::dimensions::{model_number, positive_model_dimension, size_fits};
use super::glm_dsa::parse_per_layer_bools;
use super::qwen4exp::MAX_PLE_HEADS;
use crate::{
    check_per_layer_len, md_arr, md_u64_arr, meta_bool, meta_u32, meta_u64, meta_value_kind,
};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Parsed `hy_v4_flash` pooled-indexer parameters:
/// `(n_head, head_size, top_k, kpool, kpool_select_tail, indexer_types)`.
pub(super) type HyV4FlashIndexer = (usize, usize, usize, usize, bool, Vec<bool>);

/// Parse `{arch}.rope.dimension_sections` when present (`[0; 4]` if absent) and validate that
/// active IMROPE sections (`sections[0] > 0 && sections[1] > 0`) are non-negative and sum to
/// `rope_dim / 2`.
pub(super) fn hy_v4_flash_rope_sections(g: &Gguf, arch: &str, rope_dim: usize) -> Result<[u32; 4]> {
    let key = format!("{arch}.rope.dimension_sections");
    let Some(val) = g.metadata().get(&key) else {
        return Ok([0u32; 4]);
    };
    let mut raw = [0i64; 4];
    match val {
        MetaValue::Arr(arr) => {
            if arr.len() != 4 {
                bail!("{key} has {} entries, expected 4", arr.len());
            }
            for (i, v) in arr.iter().enumerate() {
                raw[i] = match v {
                    MetaValue::I64(n) => *n,
                    MetaValue::U64(n) => i64::try_from(*n)
                        .map_err(|_| anyhow::anyhow!("{key}[{i}] = {n} overflows i64"))?,
                    other => bail!(
                        "{key}[{i}] is {}, expected an integer",
                        meta_value_kind(other)
                    ),
                };
            }
        }
        MetaValue::I64(n) => raw = [*n; 4],
        MetaValue::U64(n) => {
            let v = i64::try_from(*n).map_err(|_| anyhow::anyhow!("{key} = {n} overflows i64"))?;
            raw = [v; 4];
        }
        other => bail!(
            "{key} is {}, expected an integer or 4-element array",
            meta_value_kind(other)
        ),
    }
    if raw[0] > 0 && raw[1] > 0 {
        let mut sum = 0i64;
        for (i, &s) in raw.iter().enumerate() {
            if s < 0 || i32::try_from(s).is_err() {
                bail!("hy_v4_flash: {key}[{i}] = {s} is negative or out of range");
            }
            sum = sum
                .checked_add(s)
                .ok_or_else(|| anyhow::anyhow!("hy_v4_flash: {key} sum overflow"))?;
        }
        if 2 * sum != rope_dim as i64 {
            bail!(
                "hy_v4_flash: {key} ({raw:?}) sums to {sum}, expected rope_dim / 2 ({})",
                rope_dim / 2
            );
        }
    }
    Ok(raw.map(|s| s.max(0) as u32))
}

/// Validate `hy_v4_flash` SWA MLA key/value length overrides when present (must match the
/// non-SWA MLA geometry, as `hy-v4-flash.cpp::load_arch_hparams` requires).
pub(super) fn check_hy_v4_flash_mla_swa(
    g: &Gguf,
    arch: &str,
    key_length_mla: usize,
    value_length_mla: usize,
) -> Result<()> {
    let k_swa = meta_u64(g, &format!("{arch}.attention.key_length_mla_swa"))?.unwrap_or(0) as usize;
    let v_swa =
        meta_u64(g, &format!("{arch}.attention.value_length_mla_swa"))?.unwrap_or(0) as usize;
    if (k_swa != 0 && k_swa != key_length_mla) || (v_swa != 0 && v_swa != value_length_mla) {
        bail!(
            "{arch}: needs one MLA geometry for both layer types, but SWA declares key/value \
             {k_swa}/{v_swa} against {key_length_mla}/{value_length_mla}"
        );
    }
    Ok(())
}

/// Validate that `{arch}.attention.head_count_kv` equals `1` on every trunk layer (MLA runs as
/// single-KV-head MQA on both SWA and sparse layers).
pub(super) fn check_hy_v4_flash_kv_heads(
    g: &Gguf,
    arch: &str,
    n_layer_all: usize,
    n_layer: usize,
) -> Result<()> {
    let key = format!("{arch}.attention.head_count_kv");
    let val = g
        .metadata()
        .get(&key)
        .with_context(|| format!("{key} missing"))?;
    let check_one = |loc: String, v: &MetaValue| -> Result<()> {
        let n = match v {
            MetaValue::U64(n) => *n,
            MetaValue::I64(n) if *n >= 0 => *n as u64,
            other => bail!("{loc} is {}, expected 1 for MLA", meta_value_kind(other)),
        };
        if n != 1 {
            bail!("{loc} = {n}, expected 1 for MLA");
        }
        Ok(())
    };
    if let Some(arr) = val.as_arr() {
        check_per_layer_len(&key, arr.len(), n_layer_all)?;
        for (il, v) in arr[..n_layer].iter().enumerate() {
            check_one(format!("{key}[{il}]"), v)?;
        }
    } else {
        check_one(key, val)?;
    }
    Ok(())
}

/// Parse and validate `{arch}.attention.indexer.*` for `hy_v4_flash`.
///
/// Accepts `attention.indexer.types` with either `n_layer` (trunk-only) or `n_layer_all`
/// (trunk + trailing NextN layers) entries, truncating to the `n_layer` trunk entries.
pub(super) fn hy_v4_flash_indexer_keys(
    g: &Gguf,
    arch: &str,
    n_layer_all: usize,
    n_layer: usize,
    swa_layers: &[bool],
    rope_dim: usize,
) -> Result<HyV4FlashIndexer> {
    let mk = |k: &str| format!("{arch}.{k}");
    let req = |k: &str| -> Result<usize> {
        let key = mk(k);
        let raw = meta_u64(g, &key)?.with_context(|| format!("{key} missing"))?;
        positive_model_dimension(&key, raw)
    };
    let top_k = req("attention.indexer.top_k")?;
    let n_head = req("attention.indexer.head_count")?;
    let head_size = req("attention.indexer.key_length")?;
    let kpool = req("attention.indexer.kpool")?;
    let kpool_select_tail =
        meta_bool(g, &mk("attention.indexer.kpool_select_tail"))?.unwrap_or(true);
    let types_key = mk("attention.indexer.types");
    let expected_len = match g.metadata().get(&types_key) {
        Some(MetaValue::Arr(arr)) if arr.len() == n_layer_all => n_layer_all,
        _ => n_layer,
    };
    let mut indexer_types = parse_per_layer_bools(g, &types_key, expected_len, |_| false)?;
    indexer_types.truncate(n_layer);

    if !indexer_types.iter().any(|&b| b) {
        bail!("{arch}: no layer owns an indexer");
    }
    if kpool < 2 || !top_k.is_multiple_of(kpool) {
        bail!("{arch}: indexer top_k {top_k} must be a multiple of kpool {kpool} (>= 2)");
    }
    if kpool_select_tail && top_k / kpool < 2 {
        bail!("{arch}: indexer top_k {top_k} must reserve at least one history pool and one tail");
    }
    if rope_dim >= head_size {
        bail!(
            "{arch}: indexer key_length ({head_size}) must exceed rope.dimension_count ({rope_dim})"
        );
    }
    for (il, (&is_swa, &is_full_ix)) in swa_layers.iter().zip(&indexer_types).enumerate() {
        if is_swa && is_full_ix {
            bail!("{arch}: layer {il} is sliding-window and cannot own an indexer");
        }
        if !is_swa && !is_full_ix {
            bail!("{arch}: non-SWA layer {il} must own a full pooled indexer");
        }
    }
    Ok((
        n_head,
        head_size,
        top_k,
        kpool,
        kpool_select_tail,
        indexer_types,
    ))
}

/// Parse `{arch}` Engram PLE n-gram configuration (`None` when `ple.layers` is absent/empty).
/// Unlike `deepseek41`, `hy-v4-flash.cpp` validates only `n_e * n_cols <= MAX_PLE_HEADS` and
/// does not reject `n_e * ngram_size > MAX_PLE_NGRAM`.
pub(super) fn hy_v4_flash_engram(
    g: &Gguf,
    arch: &str,
    n_layer: usize,
) -> Result<Option<Dsv41EngramConfig>> {
    let mk = |k: &str| format!("{arch}.{k}");
    let layers_key = mk("ple.layers");
    let Some(arr) = md_arr(g.metadata(), &layers_key)? else {
        return Ok(None);
    };
    if arr.is_empty() {
        return Ok(None);
    }
    let layers = read_u32_layer_list(arr, &layers_key)?;
    for (e, &l) in layers.iter().enumerate() {
        if l >= n_layer || (e > 0 && l <= layers[e - 1]) {
            bail!(
                "{layers_key}: Engram layer {l} at index {e} is out of range or not strictly \
                 increasing (block_count = {n_layer})"
            );
        }
    }
    let ngram_key = mk("ple.ngram_size");
    let ngram_size = positive_model_dimension(
        &ngram_key,
        meta_u64(g, &ngram_key)?.with_context(|| format!("{ngram_key} missing"))?,
    )?;
    if ngram_size < 2 {
        bail!("{ngram_key} = {ngram_size} must be >= 2");
    }
    let heads_key = mk("ple.heads_per_ngram");
    let heads_per_ngram = positive_model_dimension(
        &heads_key,
        meta_u64(g, &heads_key)?.with_context(|| format!("{heads_key} missing"))?,
    )?;
    let head_count = (ngram_size - 1)
        .checked_mul(heads_per_ngram)
        .filter(|&h| h > 0)
        .with_context(|| {
            format!("Engram head count ({ngram_size} - 1) * {heads_per_ngram} must be positive")
        })?;
    let dim_key = mk("embedding_length_per_layer_input");
    let head_dim = positive_model_dimension(
        &dim_key,
        meta_u64(g, &dim_key)?.with_context(|| format!("{dim_key} missing"))?,
    )?;

    let mult_key = mk("ple.layer_multipliers");
    let off_key = mk("ple.head_offsets");
    let vocab_key = mk("ple.head_vocab_sizes");
    let mult_arr =
        md_u64_arr(g.metadata(), &mult_key)?.with_context(|| format!("{mult_key} missing"))?;
    let off_arr =
        md_u64_arr(g.metadata(), &off_key)?.with_context(|| format!("{off_key} missing"))?;
    let vocab_arr =
        md_u64_arr(g.metadata(), &vocab_key)?.with_context(|| format!("{vocab_key} missing"))?;

    let n_e = layers.len();
    let total_mults = n_e
        .checked_mul(ngram_size)
        .with_context(|| format!("{mult_key}: size overflow"))?;
    let total_heads = n_e
        .checked_mul(head_count)
        .filter(|&n| n <= MAX_PLE_HEADS)
        .with_context(|| {
            format!(
                "{vocab_key}: {n_e} modules x {head_count} heads exceeds MAX_PLE_HEADS \
                 ({MAX_PLE_HEADS})"
            )
        })?;
    if mult_arr.len() != total_mults {
        bail!(
            "{mult_key} has {} entries, expected {total_mults} ({n_e} * {ngram_size})",
            mult_arr.len()
        );
    }
    if off_arr.len() != total_heads {
        bail!(
            "{off_key} has {} entries, expected {total_heads} ({n_e} * {head_count})",
            off_arr.len()
        );
    }
    if vocab_arr.len() != total_heads {
        bail!(
            "{vocab_key} has {} entries, expected {total_heads} ({n_e} * {head_count})",
            vocab_arr.len()
        );
    }
    let layer_multipliers: Vec<u64> = mult_arr
        .iter()
        .map(|v| v.as_u64().expect("`md_u64_arr` validated integer entries"))
        .collect();
    let max_i32 = i32::MAX as u64;
    let mut head_offsets = Vec::with_capacity(total_heads);
    let mut head_vocab_sizes = Vec::with_capacity(total_heads);
    for (c, (off_v, voc_v)) in off_arr.iter().zip(vocab_arr.iter()).enumerate() {
        let off = off_v.as_u64().expect("`md_u64_arr` validated u64");
        let voc = voc_v.as_u64().expect("`md_u64_arr` validated u64");
        if voc < 2 || off.saturating_add(voc) > max_i32 {
            bail!(
                "{arch} Engram head {c}: bucket range [{off}, {}] invalid (vocab >= 2 and sum <= i32::MAX)",
                off.saturating_add(voc)
            );
        }
        head_offsets.push(off as u32);
        head_vocab_sizes.push(voc as u32);
    }

    let pad_key = mk("engram.pad_token_id");
    let pad_token_id = meta_u32(g, &pad_key)?.with_context(|| format!("{pad_key} missing"))?;
    let map_key = mk("engram.token_map");
    let map_arr = md_arr(g.metadata(), &map_key)?.with_context(|| format!("{map_key} missing"))?;
    let token_map: Vec<i32> = map_arr
        .iter()
        .enumerate()
        .map(|(i, v)| read_signed_i32_scalar(v, &format!("{map_key}[{i}]")))
        .collect::<Result<_>>()?;
    if (pad_token_id as usize) >= token_map.len() {
        bail!(
            "{pad_key} ({pad_token_id}) is out of range for {map_key} ({} entries)",
            token_map.len()
        );
    }

    Ok(Some(Dsv41EngramConfig {
        layers,
        ngram_size,
        heads_per_ngram,
        head_count,
        head_dim,
        pad_token_id,
        token_map,
        layer_multipliers,
        head_offsets,
        head_vocab_sizes,
    }))
}

/// Validate `hy_v4_flash` invariants and required/optional tensors matching
/// `llama.cpp/src/models/hy-v4-flash.cpp`.
pub(super) fn hy_v4_flash_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::HY_V4_FLASH;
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
    if !size_fits(cfg.max_n_head().checked_mul(cfg.v_head_dim)) {
        bail!("{arch}: max_n_head * value_length_mla does not fit 32 bits");
    }
    if cfg.n_layer_dense_lead < cfg.n_layer {
        cfg.moe
            .context("hy_v4_flash MoE layers require expert_count")?;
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
    if cfg.dsv41_engram.is_some() {
        required.push("per_layer_token_embd.weight".into());
    }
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
            "post_attention_norm.weight",
            "hc_attn_fn.weight",
            "hc_attn_base.weight",
            "hc_attn_scale.weight",
            "hc_ffn_fn.weight",
            "hc_ffn_base.weight",
            "hc_ffn_scale.weight",
            "ffn_norm.weight",
            "post_ffw_norm.weight",
        ] {
            required.push(p(n));
        }

        if cfg.is_indexer_full(l) {
            for n in [
                "indexer.attn_k.weight",
                "indexer.k_norm.weight",
                "indexer_compressor_value.weight",
                "indexer_compressor_gate.weight",
                "indexer_compressor_ape.weight",
                "indexer_compressor_norm.weight",
                "indexer.attn_q_b.weight",
                "indexer.proj.weight",
            ] {
                required.push(p(n));
            }
        }

        if cfg
            .dsv41_engram
            .as_ref()
            .is_some_and(|e| e.engram_index(l).is_some())
        {
            for n in [
                "engram_kv.weight",
                "engram_kv_b.weight",
                "engram_gate.weight",
                "engram_lookup_norm.weight",
                "engram_pre_gamma.weight",
                "engram_hc_scale.weight",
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
            if cfg.expert_latent_length > 0 {
                required.push(p("ffn_routed_down.weight"));
                required.push(p("ffn_routed_up.weight"));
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
    let is_nextn_tensor = |name: &str| {
        let Some(rest) = name.strip_prefix("blk.") else {
            return false;
        };
        let Some((idx_str, _)) = rest.split_once('.') else {
            return false;
        };
        idx_str
            .parse::<usize>()
            .is_ok_and(|idx| idx >= cfg.n_layer && idx < cfg.n_layer + cfg.n_layer_nextn)
    };
    let mut extra: Vec<&str> = present
        .iter()
        .copied()
        .filter(|n| {
            !known.contains(n)
                && !is_nextn_tensor(n)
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
