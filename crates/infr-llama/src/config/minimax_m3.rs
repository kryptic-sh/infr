//! MiniMax M3 (`minimax-m3`): MSA indexer hyperparameter parsing, expert-group refusal,
//! head-width checks, and metadata/tensor inventory (`llama.cpp/src/models/minimax-m3.cpp`).

use super::Config;
use super::dimensions::{model_number, positive_model_dimension};
use super::glm_dsa::parse_per_layer_bools;
use crate::{meta_bool, meta_u64};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// MSA indexer hyperparameters parsed for `minimax-m3`:
/// `(indexer_n_head, indexer_head_size, indexer_top_k, indexer_block_size, indexer_local_blocks)`.
pub(super) fn minimax_m3_indexer_keys(
    g: &Gguf,
    arch: &str,
) -> Result<(usize, usize, usize, usize, usize)> {
    let mk = |k: &str| format!("{arch}.{k}");
    let req_pos = |k: &str| -> Result<usize> {
        let key = mk(k);
        let v = meta_u64(g, &key)?.with_context(|| format!("{key} missing"))?;
        positive_model_dimension(&key, v)
    };
    let n_head = req_pos("attention.indexer.head_count")?;
    let head_size = req_pos("attention.indexer.key_length")?;
    let top_k = req_pos("attention.indexer.top_k")?;
    let block_size = req_pos("attention.indexer.block_size")?;
    let local_key = mk("attention.indexer.local_blocks");
    let local_raw = meta_u64(g, &local_key)?.with_context(|| format!("{local_key} missing"))?;
    let local_blocks = model_number(&local_key, local_raw)?;
    Ok((n_head, head_size, top_k, block_size, local_blocks))
}

/// Resolve `minimax-m3.attention.indexer.types`: optional scalar or per-layer bool/int array,
/// defaulting to `il >= n_layer_dense_lead` (`minimax-m3.cpp::load_arch_hparams`).
pub(super) fn minimax_m3_indexer_types(
    g: &Gguf,
    arch: &str,
    n_layer: usize,
    n_layer_dense_lead: usize,
) -> Result<Vec<bool>> {
    let key = format!("{arch}.attention.indexer.types");
    parse_per_layer_bools(g, &key, n_layer, |il| il >= n_layer_dense_lead)
}

/// Validate `minimax-m3` metadata invariants and per-layer tensor inventory against
/// `minimax-m3.cpp::load_arch_hparams` and `load_arch_tensors`.
pub(super) fn minimax_m3_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::MINIMAX_M3;
    let mk = |k: &str| format!("{arch}.{k}");

    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }
    let value = mk("attention.value_length");
    if let Some(v) = meta_u64(g, &value)?.filter(|&v| v != cfg.head_dim as u64) {
        bail!(
            "{value} = {v} differs from the key width {}: {arch} has one head width",
            cfg.head_dim
        );
    }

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

    let any_msa = (0..cfg.n_layer).any(|l| cfg.is_msa_layer(l));
    if any_msa {
        if cfg.indexer_n_head != cfg.n_kv {
            bail!(
                "{} = {} must equal {} = {} (MSA uses one indexer head per GQA group)",
                mk("attention.indexer.head_count"),
                cfg.indexer_n_head,
                mk("attention.head_count_kv"),
                cfg.n_kv
            );
        }
        if !cfg.indexer_head_size.is_multiple_of(2) {
            bail!(
                "{} = {} must be even",
                mk("attention.indexer.key_length"),
                cfg.indexer_head_size
            );
        }
        if cfg.indexer_head_size < cfg.rope_dim {
            bail!(
                "{} = {} is narrower than {} = {}",
                mk("attention.indexer.key_length"),
                cfg.indexer_head_size,
                mk("rope.dimension_count"),
                cfg.rope_dim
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

        if present.contains(p("attn_qkv.weight").as_str()) {
            required.push(p("attn_qkv.weight"));
            for n in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                optional.push(p(n));
            }
        } else {
            for n in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                required.push(p(n));
            }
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

        if cfg.is_msa_layer(l) {
            for n in [
                "indexer.q_proj.weight",
                "indexer.k_proj.weight",
                "indexer.q_norm.weight",
                "indexer.k_norm.weight",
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
