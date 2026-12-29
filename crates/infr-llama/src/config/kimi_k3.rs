//! Moonshot Kimi-K3 & Kimi-K3.1 Pro (`kimi-k3`, `kimi-k31`): KDA recurrent vs NoPE MLA layer
//! layout, cross-layer residual attention, LatentMoE + `situ`, optional DSA lightning indexer,
//! and tensor validation (`llama.cpp/src/models/kimi-k3.cpp`, `kimi-k31.cpp`).

use super::Config;
use super::dimensions::model_number;
use crate::meta_u64;
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Resolve the Kimi-K3 / Kimi-K3.1 shared-expert FFN width: `n_ff_exp * n_shared.max(1)` when
/// MoE layers carry `ffn_*_shexp.weight` (`kimi-k3.cpp` marks them `TENSOR_NOT_REQUIRED`), or `0`
/// when all MoE layers omit them.
pub(super) fn kimi_k3_shared_expert_ff(
    g: &Gguf,
    arch: &str,
    n_layer: usize,
    n_layer_dense_lead: usize,
    n_ff_exp: usize,
) -> Result<usize> {
    let key = format!("{arch}.expert_shared_count");
    let raw = meta_u64(g, &key)?.with_context(|| format!("{key} missing"))?;
    let n_shared = model_number(&key, raw)?;
    let has_shexp = (n_layer_dense_lead..n_layer).any(|l| {
        [
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ]
        .iter()
        .any(|role| {
            let name = format!("blk.{l}.{role}");
            g.tensors().iter().any(|t| t.name == name)
        })
    });
    if !has_shexp {
        return Ok(0);
    }
    model_number(
        &format!("{key} x expert_feed_forward_length"),
        n_ff_exp as u64 * n_shared.max(1) as u64,
    )
}

/// Detect whether `kimi-k3` / `kimi-k31` MLA layers use direct `attn_q.weight` (`is_lite = true`)
/// or Q-LoRA `attn_q_a/q_a_norm/q_b` (`is_lite = false`). Since layer 0 is typically KDA (which has
/// its own `attn_q.weight`), check for any `.attn_q_a_norm.weight` tensor across the file.
pub(super) fn kimi_k3_is_lite(g: &Gguf) -> bool {
    !g.tensors()
        .iter()
        .any(|t| t.name.ends_with(".attn_q_a_norm.weight"))
}

/// Validate `kimi-k3` and `kimi-k31` metadata invariants and per-layer tensors matching
/// `kimi-k3.cpp` and `kimi-k31.cpp`.
pub(super) fn kimi_k3_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = if cfg.kimi_k31 {
        crate::arch::KIMI_K31
    } else {
        crate::arch::KIMI_K3
    };
    let mk = |k: &str| format!("{arch}.{k}");

    cfg.moe
        .with_context(|| format!("{arch} requires MoE metadata"))?;
    let grp_key = mk("expert_group_count");
    if let Some(n) = meta_u64(g, &grp_key)?.filter(|&n| n > 1) {
        bail!("{grp_key} = {n}: group-limited routing is not supported on {arch}");
    }
    if cfg.kda_head_dim == 0 {
        bail!("{} missing or zero", mk("kda.head_dim"));
    }
    if cfg.ssm_d_conv == 0 {
        bail!("{} missing or zero", mk("ssm.conv_kernel"));
    }
    if let Some(lb) = cfg.kda_gate_lower_bound
        && !lb.is_finite()
    {
        bail!("{} = {lb} must be finite", mk("kda.gate_lower_bound"));
    }
    if cfg.kimi_k31 && cfg.indexer_top_k > 0 {
        if cfg.indexer_n_head == 0 || cfg.indexer_head_size == 0 {
            bail!(
                "{arch}: {} and {} must be positive when {} > 0",
                mk("attention.indexer.head_count"),
                mk("attention.indexer.key_length"),
                mk("attention.indexer.top_k"),
            );
        }
        if cfg.q_lora_rank == 0 || cfg.is_lite {
            bail!(
                "{arch}: {} > 0 requires positive {} and Q-LoRA MLA tensors",
                mk("attention.indexer.top_k"),
                mk("attention.q_lora_rank"),
            );
        }
        if let Some(first_mla) = (0..cfg.n_layer).find(|&l| !cfg.is_kda_layer(l))
            && !cfg.is_indexer_full(first_mla)
        {
            bail!(
                "{arch}: first MLA layer blk.{first_mla} must have full indexer enabled in {}",
                mk("attention.indexer.types"),
            );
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
    if cfg.attn_res_block_size > 0 {
        required.push("output_res_score.weight".into());
    }

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        required.push(p("attn_norm.weight"));
        required.push(p("ffn_norm.weight"));
        if cfg.attn_res_block_size > 0 {
            required.push(p("attn_res_score.weight"));
            required.push(p("ffn_res_score.weight"));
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
                "ssm_g.weight",
                "ssm_norm.weight",
                "attn_output.weight",
            ] {
                required.push(p(n));
            }
        } else {
            if cfg.is_lite {
                for forbidden in ["attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight"] {
                    let name = p(forbidden);
                    if present.contains(name.as_str()) {
                        bail!("{arch}: {name} conflicts with lite MLA layer {l}");
                    }
                }
                required.push(p("attn_q.weight"));
            } else {
                if cfg.q_lora_rank == 0 {
                    bail!(
                        "{arch}: Q-LoRA MLA layer {l} requires positive {}",
                        mk("attention.q_lora_rank")
                    );
                }
                if present.contains(p("attn_q.weight").as_str()) {
                    bail!("{arch}: blk.{l}.attn_q.weight conflicts with Q-LoRA MLA");
                }
                for n in ["attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight"] {
                    required.push(p(n));
                }
            }
            let kv_b_name = p("attn_kv_b.weight");
            if present.contains(kv_b_name.as_str())
                && (!present.contains(p("attn_k_b.weight").as_str())
                    || !present.contains(p("attn_v_b.weight").as_str()))
            {
                bail!(
                    "{arch}: {kv_b_name} without attn_k_b.weight/attn_v_b.weight (legacy unabsorbed MLA KV cache) is not supported"
                );
            }
            for n in [
                "attn_kv_a_mqa.weight",
                "attn_kv_a_norm.weight",
                "attn_k_b.weight",
                "attn_v_b.weight",
                "attn_output.weight",
            ] {
                required.push(p(n));
            }
            optional.push(p("attn_gate.weight"));
            if cfg.has_full_indexer(l) {
                for n in [
                    "indexer.attn_q_b.weight",
                    "indexer.attn_k.weight",
                    "indexer.k_norm.weight",
                    "indexer.k_norm.bias",
                    "indexer.proj.weight",
                ] {
                    required.push(p(n));
                }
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
            ] {
                required.push(p(n));
            }
            if cfg.moe_latent_size > 0 {
                required.push(p("ffn_routed_down.weight"));
                required.push(p("ffn_routed_up.weight"));
                optional.push(p("ffn_routed_norm.weight"));
            }
            if cfg.shexp_ff > 0 {
                for n in [
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    required.push(p(n));
                }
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
    if let Some(extra) = g
        .tensors()
        .iter()
        .map(|t| t.name.as_str())
        .find(|n| !known.contains(n))
    {
        bail!("{arch}: unexpected tensor {extra}");
    }

    Ok(())
}
