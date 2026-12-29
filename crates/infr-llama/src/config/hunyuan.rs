//! Tencent Hunyuan (`hunyuan-dense` and `hunyuan-moe`): NTK-aware `rope.scaling.alpha` base
//! scaling, head/expert geometry checks, and tensor inventory validation.

use super::Config;
use crate::{meta_bool, meta_f64, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Apply `hunyuan-vl.cpp`'s optional `{arch}.rope.scaling.alpha` NTK-aware base scaling:
/// `base = rope_theta * alpha^(head_dim / (head_dim - 2))` when `alpha > 0.0`.
pub(super) fn hunyuan_dense_alpha_rope_theta(
    g: &Gguf,
    arch: &str,
    rope_theta: f32,
    head_dim: usize,
) -> Result<f32> {
    let key = format!("{arch}.rope.scaling.alpha");
    let Some(alpha) = meta_f64(g, &key)? else {
        return Ok(rope_theta);
    };
    if !alpha.is_finite() {
        bail!("{key} = {alpha} is not a finite number");
    }
    if alpha <= 0.0 {
        return Ok(rope_theta);
    }
    if head_dim <= 2 {
        bail!("{key} = {alpha} requires head_dim > 2 (got {head_dim})");
    }
    let exp = head_dim as f32 / (head_dim - 2) as f32;
    let scaled = rope_theta * infr_core::math::powf(alpha as f32, exp);
    if !scaled.is_finite() || scaled <= 0.0 {
        bail!("{key} = {alpha} produces invalid rope_theta = {scaled}");
    }
    Ok(scaled)
}

/// Refuse unsupported `hunyuan-moe` group-limited routing (`expert_group_count > 1`) and
/// non-softmax or unnormalized expert routing metadata that `hunyuan-moe.cpp` ignores or hardcodes.
pub(super) fn check_hunyuan_moe_routing(g: &Gguf, arch: &str) -> Result<()> {
    let grp_key = format!("{arch}.expert_group_count");
    if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
        bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
    }
    let gf_key = format!("{arch}.expert_gating_func");
    if let Some(gf) = meta_u64(g, &gf_key)?.filter(|&gf| gf != 1) {
        bail!("{gf_key} = {gf}: only softmax gating (1) is supported on {arch}");
    }
    let wn_key = format!("{arch}.expert_weights_norm");
    if meta_bool(g, &wn_key)? == Some(false) {
        bail!("{wn_key} = false: {arch} always renormalizes selected top-k expert weights");
    }
    Ok(())
}

/// Validate `hunyuan-dense`, `hunyuan-moe`, and `hunyuan_vl` metadata invariants and tensor
/// inventories against `llama.cpp`'s `hunyuan-vl.cpp` (also used by `hunyuan-dense`) and
/// `hunyuan-moe.cpp`.
pub(super) fn hunyuan_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = if cfg.hunyuan_moe {
        crate::arch::HUNYUAN_MOE
    } else if cfg.hunyuan_vl {
        crate::arch::HUNYUAN_VL
    } else {
        crate::arch::HUNYUAN_DENSE
    };
    let mk = |k: &str| format!("{arch}.{k}");

    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }

    let val_key = mk("attention.value_length");
    match meta_u64(g, &val_key)? {
        Some(v) if v != cfg.head_dim as u64 => bail!(
            "{val_key} = {v} differs from key width {}: {arch} requires equal Q/K/V head dims",
            cfg.head_dim
        ),
        None if cfg.head_dim * cfg.n_head != cfg.n_embd => bail!(
            "{val_key} is absent while attention.key_length ({}) != embedding_length / head_count ({}): \
             {arch} requires equal Q/K/V head dims",
            cfg.head_dim,
            cfg.n_embd / cfg.n_head
        ),
        _ => {}
    }

    if cfg.rope_dim != cfg.head_dim {
        bail!(
            "{}: rope.dimension_count ({}) must equal head_dim ({})",
            arch,
            cfg.rope_dim,
            cfg.head_dim
        );
    }

    if cfg.hunyuan_dense || cfg.hunyuan_vl {
        let exp_key = mk("expert_count");
        if let Some(n) = meta_u64(g, &exp_key)?.filter(|&n| n > 1) {
            bail!(
                "{exp_key} = {n}: {arch} is dense-only (use arch={})",
                crate::arch::HUNYUAN_MOE
            );
        }
    }

    if cfg.hunyuan_vl && cfg.rope_sections[0] > 0 && cfg.rope_sections[1] > 0 {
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

    if cfg.hunyuan_moe {
        check_hunyuan_moe_routing(g, arch)?;
        let mc = cfg.moe.expect("hunyuan-moe always parses MoeConfig");
        if mc.n_ff_exp != cfg.n_ff {
            bail!(
                "{arch}: expert_feed_forward_length ({}) differs from feed_forward_length ({}); \
                 llama.cpp sizes {arch} expert banks from feed_forward_length",
                mc.n_ff_exp,
                cfg.n_ff
            );
        }
        if cfg.shexp_ff == 0 {
            bail!(
                "{arch}: shared expert width is 0 (set expert_shared_feed_forward_length or \
                 feed_forward_length)"
            );
        }
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let mut optional: Vec<String> = vec!["output.weight".into()];
    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
        ] {
            required.push(p(n));
        }
        let qkv_name = p("attn_qkv.weight");
        let q_name = p("attn_q.weight");
        let k_name = p("attn_k.weight");
        let v_name = p("attn_v.weight");
        let has_qkv = present.contains(qkv_name.as_str());
        let has_split = present.contains(q_name.as_str())
            || present.contains(k_name.as_str())
            || present.contains(v_name.as_str());
        if (cfg.hunyuan_dense || cfg.hunyuan_vl) && has_qkv && has_split {
            bail!(
                "{arch}: {qkv_name} cannot appear beside split {q_name}/{k_name}/{v_name} on layer {l}"
            );
        }
        if (cfg.hunyuan_dense || cfg.hunyuan_vl) && has_qkv {
            required.push(qkv_name);
        } else {
            required.extend([q_name, k_name, v_name]);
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
        if cfg.hunyuan_moe {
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
