//! Mistral Large 4 (`mistral-large4`): `attention.rope_pattern`, `attention.kv_source_map`,
//! `attention.indexer.types`, SSMax/LayerNorm/YaRN/softcap metadata, and tensor validation
//! (`llama.cpp/src/models/mistral-large4.cpp`).

use super::Config;
use super::glm_dsa::parse_per_layer_bools;
use crate::{check_per_layer_len, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Parse `{arch}.attention.rope_pattern` (`bool` or non-negative integer scalar or `n_layer`-entry
/// array), defaulting to all `true` (every layer uses RoPE).
pub(super) fn mistral_large4_rope_pattern(
    g: &Gguf,
    arch: &str,
    n_layer: usize,
) -> Result<Vec<bool>> {
    let key = format!("{arch}.attention.rope_pattern");
    parse_per_layer_bools(g, &key, n_layer, |_| true)
}

/// Parse `{arch}.attention.kv_source_map` (non-negative integer scalar or `n_layer`-entry array),
/// defaulting to `[0, 1, ..., n_layer - 1]` (every layer owns its own MLA cache).
///
/// Enforces `mistral-large4.cpp`'s invariants: for every layer `il`, `src = map[il]` satisfies
/// `src <= il`, `map[src] == src` (no chaining), and `rope_pattern[src] == rope_pattern[il]`.
pub(super) fn mistral_large4_kv_source_map(
    g: &Gguf,
    arch: &str,
    n_layer: usize,
    rope_pattern: &[bool],
) -> Result<Vec<usize>> {
    let key = format!("{arch}.attention.kv_source_map");
    let parse_elem = |idx: Option<usize>, v: &MetaValue| -> Result<usize> {
        let loc = match idx {
            Some(i) => format!("{key}[{i}]"),
            None => key.clone(),
        };
        let n = match v {
            MetaValue::U64(n) => *n,
            MetaValue::I64(n) if *n >= 0 => *n as u64,
            MetaValue::I64(n) => {
                bail!("{loc} is negative ({n}), expected a non-negative layer index")
            }
            other => bail!(
                "{loc} is {}, expected a non-negative layer index",
                meta_value_kind(other)
            ),
        };
        usize::try_from(n).with_context(|| format!("{loc} = {n} does not fit usize"))
    };

    let map: Vec<usize> = match g.metadata().get(&key) {
        None => (0..n_layer).collect(),
        Some(MetaValue::Arr(arr)) => {
            check_per_layer_len(&key, arr.len(), n_layer)?;
            arr.iter()
                .enumerate()
                .map(|(il, v)| parse_elem(Some(il), v))
                .collect::<Result<_>>()?
        }
        Some(v) => vec![parse_elem(None, v)?; n_layer],
    };

    for (il, &src) in map.iter().enumerate() {
        if src > il {
            bail!(
                "{key}[{il}] = {src}: invalid KV source layer (must be <= {il}, no forward \
                 references)"
            );
        }
        if map[src] != src {
            bail!(
                "{key}[{il}] = {src}: invalid KV source layer (layer {src} itself shares from \
                 {}; chaining is not supported)",
                map[src]
            );
        }
        if rope_pattern[src] != rope_pattern[il] {
            bail!(
                "{key}[{il}] = {src}: invalid KV source layer (layer {il} rope={} differs from \
                 source layer {src} rope={})",
                rope_pattern[il],
                rope_pattern[src]
            );
        }
    }

    Ok(map)
}

/// Validate `mistral-large4` metadata invariants and per-layer required/optional tensors matching
/// `llama.cpp/src/models/mistral-large4.cpp`.
pub(super) fn mistral_large4_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::MISTRAL_LARGE4;
    let mk = |k: &str| format!("{arch}.{k}");

    cfg.moe.context("mistral-large4 requires MoE metadata")?;
    if !cfg.norm_eps.is_finite() || cfg.norm_eps <= 0.0 {
        bail!(
            "{} = {} must be a finite positive number",
            mk("attention.layer_norm_epsilon"),
            cfg.norm_eps
        );
    }
    if !cfg.final_softcap.is_finite() || cfg.final_softcap < 0.0 {
        bail!(
            "{} = {} must be finite and non-negative",
            mk("final_logit_softcapping"),
            cfg.final_softcap
        );
    }

    let shared_key = mk("expert_shared_count");
    let shared_count =
        meta_u64(g, &shared_key)?.with_context(|| format!("{shared_key} missing"))?;
    if cfg.n_layer_dense_lead < cfg.n_layer && shared_count == 0 {
        bail!("{shared_key} must be positive when MoE layers are present");
    }

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(),
        "output_norm.weight".into(),
        "output.weight".into(),
        "rope_freqs.weight".into(),
    ];
    let mut optional: Vec<String> = Vec::new();

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
            "attn_output.weight",
            "attn_ssmax.weight",
            "attn_ssmax.bias",
            "ffn_norm.weight",
        ] {
            required.push(p(n));
        }

        if cfg.has_own_kv(l) {
            required.push(p("attn_kv_a_mqa.weight"));
            required.push(p("attn_kv_a_norm.weight"));
        }

        let indexer_names = [
            "indexer.q_norm.weight",
            "indexer.q_norm.bias",
            "indexer.attn_q_b.weight",
            "indexer.attn_k.weight",
            "indexer.k_norm.weight",
            "indexer.k_norm.bias",
            "indexer.proj.weight",
            "indexer.ssmax.weight",
            "indexer.ssmax.bias",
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

        if cfg.is_moe_layer(l) {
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
