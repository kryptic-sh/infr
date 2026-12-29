//! Z.ai GLM-5.3-Flash / GLM-5.4 (`glm5-next`): KDA + nope MLA + Sinkhorn mHC + pooled-key
//! DSA indexer (`kpool`), metadata parsing, and tensor/invariant validation matching
//! `llama.cpp/src/models/glm5-next.cpp`.

use super::Config;
use super::dimensions::{loop_count, model_number};
use crate::{meta_bool, meta_f64, meta_u64};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Parse `{arch}.kda.gate_lower_bound` (optional f32, defaulting to `-inf` = unbounded softplus
/// in `glm5-next.cpp`).
pub(super) fn glm5_next_kda_gate_lower_bound(g: &Gguf, arch: &str) -> Result<Option<f32>> {
    let key = format!("{arch}.kda.gate_lower_bound");
    let Some(raw) = meta_f64(g, &key)? else {
        return Ok(None);
    };
    let lb = raw as f32;
    if lb.is_nan() || lb == f32::INFINITY {
        bail!("{key} = {lb} is not a valid lower bound");
    }
    if lb == f32::NEG_INFINITY {
        return Ok(None);
    }
    if lb > 0.0 {
        bail!("{key} = {lb} must be <= 0.0 (KDA log-decay lower bound)");
    }
    Ok(Some(lb))
}

/// Parse `{arch}.attention.indexer.{kpool,kpool_select_tail}` for `glm5-next`.
pub(super) fn glm5_next_kpool_keys(
    g: &Gguf,
    arch: &str,
    indexer_top_k: usize,
) -> Result<(usize, bool)> {
    let kpool_key = format!("{arch}.attention.indexer.kpool");
    let raw = meta_u64(g, &kpool_key)?.with_context(|| format!("{kpool_key} missing"))?;
    let kpool = model_number(&kpool_key, raw)?;
    if kpool <= 1 || !indexer_top_k.is_multiple_of(kpool) {
        bail!(
            "{kpool_key} = {kpool} must be > 1 and divide {}.attention.indexer.top_k ({indexer_top_k})",
            arch
        );
    }
    let tail_key = format!("{arch}.attention.indexer.kpool_select_tail");
    let select_tail = meta_bool(g, &tail_key)?.unwrap_or(true);
    Ok((kpool, select_tail))
}

/// Read `{arch}.hyper_connection.{count,sinkhorn_iterations,epsilon}` for `glm5-next`.
pub(super) fn glm5_next_hc_keys(g: &Gguf, arch: &str) -> Result<(usize, usize, f32)> {
    let mk = |k: &str| format!("{arch}.{k}");
    let count_key = mk("hyper_connection.count");
    let raw_count = meta_u64(g, &count_key)?.with_context(|| format!("{count_key} missing"))?;
    let hc_mult = model_number(&count_key, raw_count)?;
    if hc_mult != 4 {
        bail!("{count_key} = {hc_mult}: glm5-next requires hyper_connection.count == 4");
    }
    let iter_key = mk("hyper_connection.sinkhorn_iterations");
    let raw_iters = meta_u64(g, &iter_key)?.with_context(|| format!("{iter_key} missing"))?;
    let hc_iters = loop_count(&iter_key, raw_iters)?;
    if hc_iters == 0 {
        bail!("{iter_key} must be positive");
    }
    let eps_key = mk("hyper_connection.epsilon");
    let hc_eps = meta_f64(g, &eps_key)?.with_context(|| format!("{eps_key} missing"))? as f32;
    if !hc_eps.is_finite() {
        bail!("{eps_key} = {hc_eps} is not finite");
    }
    Ok((hc_mult, hc_iters, hc_eps))
}

/// Validate `glm5-next` metadata invariants, per-layer KDA / nope-MLA / kpool-indexer / mHC /
/// dense-or-MoE tensors, and NextN skip rules matching `llama.cpp/src/models/glm5-next.cpp`.
pub(super) fn glm5_next_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::GLM5_NEXT;
    let mk = |k: &str| format!("{arch}.{k}");

    cfg.moe.context("glm5-next requires MoE metadata")?;
    let grp_key = mk("expert_group_count");
    if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
        bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
    }
    let shared_key = mk("expert_shared_count");
    let shared_count =
        meta_u64(g, &shared_key)?.with_context(|| format!("{shared_key} missing"))?;
    if cfg.n_layer_dense_lead < cfg.n_layer && shared_count == 0 {
        bail!("{shared_key} must be positive when MoE layers are present");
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
    if cfg.qk_rope_dim != 0 {
        bail!(
            "{} = {}: glm5-next MLA is nope-only and requires rope.dimension_count = 0",
            mk("rope.dimension_count"),
            cfg.qk_rope_dim
        );
    }
    if cfg.kda_head_dim == 0 {
        bail!("{} missing or zero", mk("kda.head_dim"));
    }
    if cfg.ssm_d_conv == 0 {
        bail!("{} missing or zero", mk("ssm.conv_kernel"));
    }
    if !cfg.indexer_head_size.is_multiple_of(2) {
        bail!(
            "{} = {} must be even",
            mk("attention.indexer.key_length"),
            cfg.indexer_head_size
        );
    }
    if let Some(first_mla) = (0..cfg.n_layer).find(|&l| cfg.is_mla_layer(l))
        && !cfg.is_indexer_full(first_mla)
    {
        bail!(
            "{}[{first_mla}] must be full (1 / true): the first MLA layer cannot share an indexer",
            mk("attention.indexer.types")
        );
    }
    for (kname, arr) in [
        ("swiglu_clamp_exp", &cfg.swiglu_clamp_exp),
        ("swiglu_clamp_shexp", &cfg.swiglu_clamp_shexp),
    ] {
        for (l, &limit) in arr.iter().enumerate() {
            if !limit.is_finite() || limit < 0.0 {
                bail!(
                    "{}[{l}] = {limit} must be finite and non-negative",
                    mk(kname)
                );
            }
        }
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "output_norm.weight".into(),
        "output.weight".into(),
    ];
    let mut optional: Vec<String> = Vec::new();

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "hc_attn_fn.weight",
            "hc_attn_base.weight",
            "hc_attn_scale.weight",
            "hc_ffn_fn.weight",
            "hc_ffn_base.weight",
            "hc_ffn_scale.weight",
        ] {
            required.push(p(n));
        }

        if cfg.is_kda_layer(l) {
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
                    "{arch}: {qkv_name} cannot appear beside split {q_name}/{k_name}/{v_name} on layer {l}"
                );
            }
            if has_qkv {
                required.push(qkv_name);
            } else {
                required.extend([q_name, k_name, v_name]);
            }
            for n in [
                "ssm_conv1d_q.weight",
                "ssm_conv1d_k.weight",
                "ssm_conv1d_v.weight",
                "ssm_f_a.weight",
                "ssm_f_b.weight",
                "ssm_beta.weight",
                "ssm_a",
                "ssm_dt.bias",
                "ssm_g_a.weight",
                "ssm_g_b.weight",
                "ssm_norm.weight",
                "attn_output.weight",
            ] {
                required.push(p(n));
            }
        } else {
            for n in [
                "attn_q_a.weight",
                "attn_q_a_norm.weight",
                "attn_q_b.weight",
                "attn_kv_a_mqa.weight",
                "attn_kv_a_norm.weight",
                "attn_k_b.weight",
                "attn_v_b.weight",
                "attn_output.weight",
            ] {
                required.push(p(n));
            }
            let indexer_names = [
                "indexer.k_norm.weight",
                "indexer.k_norm.bias",
                "indexer.proj.weight",
                "indexer.attn_k.weight",
                "indexer.attn_q_b.weight",
                "indexer_compressor_gate.weight",
                "indexer_compressor_ape.weight",
            ];
            if cfg.is_indexer_full(l) {
                for n in indexer_names {
                    required.push(p(n));
                }
            } else {
                for n in indexer_names {
                    optional.push(p(n));
                }
            }
        }

        if cfg.is_moe_layer(l) {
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

    let is_skipped_mtp = |name: &str| -> bool {
        if cfg.n_layer_nextn == 0 {
            return false;
        }
        if name.starts_with("nextn.") {
            return true;
        }
        let Some(rest) = name.strip_prefix("blk.") else {
            return false;
        };
        let Some((layer, _)) = rest.split_once('.') else {
            return false;
        };
        let Ok(l) = layer.parse::<usize>() else {
            return false;
        };
        l >= cfg.n_layer && l < cfg.n_layer + cfg.n_layer_nextn
    };

    if let Some(extra) = g
        .tensors()
        .iter()
        .map(|t| t.name.as_str())
        .find(|n| !known.contains(n) && !is_skipped_mtp(n))
    {
        bail!("{arch}: unexpected tensor {extra}");
    }

    Ok(())
}
