//! VLM / OCR text decoder backbones (`qwen2vl`, `paddleocr`, `deepseek2-ocr`):
//! M-RoPE section validation and metadata/tensor inventory checks matching
//! `llama.cpp/src/models/{qwen2vl,paddleocr,deepseek2ocr}.cpp`.

use super::Config;
use super::dimensions::model_number;
use super::qwen35::{qwen35_rope_sections, rope_sections_from};
use crate::{meta_bool, meta_u64};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Parse `{arch}.rope.dimension_sections` for non-interleaved M-RoPE architectures:
/// required on `qwen2vl`, optional on `paddleocr` (absent returns `[0; 4]`, which
/// [`mrope_unrotated_pair`] then refuses because `paddleocr` always dispatches `MROPE`).
pub(super) fn parse_mrope_sections(g: &Gguf, arch: &str, required: bool) -> Result<[u32; 4]> {
    if required {
        return qwen35_rope_sections(g, arch);
    }
    let key = format!("{arch}.rope.dimension_sections");
    match g.metadata().get(&key) {
        Some(val) => rope_sections_from(&key, Some(val)),
        None => Ok([0u32; 4]),
    }
}

/// The first of `pairs` rotary pairs that ggml's non-interleaved M-RoPE (`ggml_mrope_cache_init`,
/// `is_imrope == false`) assigns to the fourth stream for `sections`, or `None` when every pair
/// takes one of the first three streams (`t`, `h`, `w`). Text feeds `(p, p, p, 0)`, so the first
/// three streams rotate identically and the fourth does not rotate at all.
pub(super) fn mrope_unrotated_pair(sections: [u32; 4], pairs: usize) -> Option<usize> {
    let sections = sections.map(u64::from);
    let total: u64 = sections.iter().sum();
    let active = sections[0] + sections[1] + sections[2];
    if total == 0 || active == 0 {
        return (pairs > 0).then_some(0);
    }
    (0..pairs).find(|&j| (j as u64 % total) >= active)
}

/// Check tensor inventory for standard dense (`qwen2vl` / `paddleocr`) or dense-lead + MoE
/// (`deepseek2-ocr`) layers against the exact set `load_arch_tensors` expects.
fn check_vlm_ocr_tensors(g: &Gguf, cfg: &Config, arch: &str) -> Result<()> {
    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let mut optional: Vec<String> = vec!["output.weight".into()];
    if cfg.qwen2vl {
        optional.push("output.bias".into());
    }

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in ["attn_norm.weight", "attn_output.weight", "ffn_norm.weight"] {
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
        if cfg.paddleocr {
            optional.push(p("attn_output.bias"));
        }
        if cfg.deepseek2_ocr && l >= cfg.n_layer_dense_lead {
            required.push(p("ffn_gate_inp.weight"));
            required.push(p("ffn_down_exps.weight"));
            if present.contains(p("ffn_gate_up_exps.weight").as_str()) {
                required.push(p("ffn_gate_up_exps.weight"));
            } else {
                required.push(p("ffn_gate_exps.weight"));
                required.push(p("ffn_up_exps.weight"));
            }
            for n in [
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                required.push(p(n));
            }
            optional.push(p("exp_probs_b.bias"));
        } else {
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
            "{arch}: {first} is not a tensor this layer layout uses ({} unexpected) — \
             llama.cpp refuses such a file too",
            extra.len()
        );
    }
    Ok(())
}

/// Validate `qwen2vl`, `paddleocr`, and `deepseek2-ocr` metadata invariants and tensor
/// inventories against `llama.cpp/src/models/{qwen2vl,paddleocr,deepseek2ocr}.cpp`.
pub(super) fn vlm_ocr_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = if cfg.qwen2vl {
        crate::arch::QWEN2VL
    } else if cfg.paddleocr {
        crate::arch::PADDLEOCR
    } else {
        crate::arch::DEEPSEEK2_OCR
    };
    let mk = |k: &str| format!("{arch}.{k}");

    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }

    if cfg.qwen2vl || cfg.paddleocr {
        let exp_key = mk("expert_count");
        if meta_u64(g, &exp_key)?.is_some_and(|n| n > 0) {
            bail!("{exp_key}: mixture-of-experts {arch} models are not supported");
        }
        if cfg.qwen2vl && cfg.head_dim * cfg.n_head != cfg.n_embd {
            bail!(
                "{arch}: head_dim ({}) * head_count ({}) != embedding_length ({})",
                cfg.head_dim,
                cfg.n_head,
                cfg.n_embd
            );
        }
        let val_key = mk("attention.value_length");
        if let Some(v) = meta_u64(g, &val_key)?.filter(|&v| v != cfg.head_dim as u64) {
            bail!(
                "{val_key} = {v} differs from key width {}: {arch} requires equal K/V head dims",
                cfg.head_dim
            );
        }
        if cfg.rope_dim != cfg.head_dim {
            bail!(
                "{}: {} ({}) must equal head_dim ({})",
                arch,
                mk("rope.dimension_count"),
                cfg.rope_dim,
                cfg.head_dim
            );
        }
        let sect_sum: u64 = cfg.rope_sections.iter().map(|&s| u64::from(s)).sum();
        if sect_sum > cfg.head_dim as u64 {
            bail!(
                "{}: {} = {:?} sums to {sect_sum}, exceeding head_dim ({})",
                arch,
                mk("rope.dimension_sections"),
                cfg.rope_sections,
                cfg.head_dim
            );
        }
    }

    if cfg.deepseek2_ocr {
        if cfg.n_layer_dense_lead > cfg.n_layer {
            bail!(
                "{} ({}) exceeds trunk block_count ({})",
                mk("leading_dense_block_count"),
                cfg.n_layer_dense_lead,
                cfg.n_layer
            );
        }
        if cfg.n_kv != cfg.n_head {
            bail!(
                "{}: {} ({}) must equal {} ({}) — deepseek2-ocr is full MHA",
                arch,
                mk("attention.head_count_kv"),
                cfg.n_kv,
                mk("attention.head_count"),
                cfg.n_head
            );
        }
        if cfg.head_dim * cfg.n_head != cfg.n_embd {
            bail!(
                "{arch}: head_dim ({}) * head_count ({}) != embedding_length ({})",
                cfg.head_dim,
                cfg.n_head,
                cfg.n_embd
            );
        }
        let val_key = mk("attention.value_length");
        if let Some(v) = meta_u64(g, &val_key)?.filter(|&v| v != cfg.head_dim as u64) {
            bail!(
                "{val_key} = {v} differs from key width {}: {arch} requires equal K/V head dims",
                cfg.head_dim
            );
        }
        if cfg.rope_dim != cfg.head_dim {
            bail!(
                "{}: {} ({}) must equal head_dim ({})",
                arch,
                mk("rope.dimension_count"),
                cfg.rope_dim,
                cfg.head_dim
            );
        }
        if (cfg.rope_theta - 10_000.0).abs() >= 1.0e-4 {
            bail!(
                "{}: {} ({}) must be 10000.0",
                arch,
                mk("rope.freq_base"),
                cfg.rope_theta
            );
        }
        let shexp_key = mk("expert_shared_count");
        model_number(
            &shexp_key,
            meta_u64(g, &shexp_key)?.with_context(|| format!("{shexp_key} missing"))?,
        )?;
        let exp_ff_key = mk("expert_feed_forward_length");
        if g.metadata().get(&exp_ff_key).is_none() {
            bail!("{exp_ff_key} missing");
        }
        if cfg.n_layer_dense_lead > 0 && cfg.n_ff == 0 {
            bail!(
                "{arch}: {} must be positive when leading_dense_block_count ({}) > 0",
                mk("feed_forward_length"),
                cfg.n_layer_dense_lead
            );
        }
        if cfg.n_layer_dense_lead < cfg.n_layer {
            if cfg.moe.is_none() {
                bail!("{arch}: MoE layers require {} > 0", mk("expert_count"));
            }
            if cfg.shexp_ff == 0 {
                bail!(
                    "{arch}: MoE layers require {} > 0",
                    mk("expert_shared_count")
                );
            }
        }
    }

    check_vlm_ocr_tensors(g, cfg, arch)
}
