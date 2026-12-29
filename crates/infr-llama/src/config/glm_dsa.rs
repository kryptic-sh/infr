//! Z.ai GLM-5 / GLM-5.2 (`glm-dsa`): `attention.indexer.types` parsing (shared between full
//! and shared indexer layers), expert width checks, and full metadata/tensor validation
//! (`llama.cpp/src/models/glm-dsa.cpp`).

use super::Config;
use super::dimensions::model_number;
use crate::{check_per_layer_len, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// Context-length threshold below which `glm-dsa` defaults every layer to a full indexer (GLM-5 /
/// GLM-5.1 backwards compatibility) instead of [`GLM_5_2_DEFAULT_INDEXER_TYPES`].
const GLM_5_2_CTX_THRESHOLD: usize = 1_048_576;

/// Default per-layer full/shared indexer schedule for GLM-5.2 (`n_ctx_train >= 1_048_576`) when
/// `glm-dsa.attention.indexer.types` is absent (`glm-dsa.cpp`: layers 0, 1, 2, 6, 10, ..., 74 are
/// full; the remaining layers up to 78 share the previous full layer's mask).
const GLM_5_2_DEFAULT_INDEXER_TYPES: [bool; 78] = [
    true, true, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
    true, false, false, false, //
];

/// Parse `{key}` (`bool` or non-negative integer scalar or `n_layer`-entry array) into
/// per-trunk-layer flags, falling back to `default_val(il)` when absent.
pub(super) fn parse_per_layer_bools(
    g: &Gguf,
    key: &str,
    n_layer: usize,
    default_val: impl Fn(usize) -> bool,
) -> Result<Vec<bool>> {
    let parse_elem = |idx: Option<usize>, v: &MetaValue| -> Result<bool> {
        let loc = match idx {
            Some(i) => format!("{key}[{i}]"),
            None => key.to_string(),
        };
        match v {
            MetaValue::Bool(b) => Ok(*b),
            MetaValue::U64(n) => Ok(*n != 0),
            MetaValue::I64(n) if *n >= 0 => Ok(*n != 0),
            MetaValue::I64(n) => {
                bail!("{loc} is negative ({n}), expected a bool or non-negative integer")
            }
            other => bail!(
                "{loc} is {}, expected a bool or non-negative integer",
                meta_value_kind(other)
            ),
        }
    };

    match g.metadata().get(key) {
        None => Ok((0..n_layer).map(default_val).collect()),
        Some(MetaValue::Arr(arr)) => {
            check_per_layer_len(key, arr.len(), n_layer)?;
            arr.iter()
                .enumerate()
                .map(|(il, v)| parse_elem(Some(il), v))
                .collect()
        }
        Some(v) => Ok(vec![parse_elem(None, v)?; n_layer]),
    }
}

/// Parse `{arch}.attention.indexer.types` (`bool` or non-negative integer scalar or `n_layer`-entry
/// array) into per-trunk-layer flags (`true` = full indexer, `false` = shared indexer), falling
/// back to `default_full(il)` when absent.
///
/// Refuses layer 0 being shared (`false`), because a shared indexer layer must follow a previous
/// full indexer layer.
pub(super) fn parse_indexer_types(
    g: &Gguf,
    key: &str,
    n_layer: usize,
    default_full: impl Fn(usize) -> bool,
) -> Result<Vec<bool>> {
    let out = parse_per_layer_bools(g, key, n_layer, default_full)?;
    if n_layer > 0 && !out[0] {
        bail!(
            "{key}[0] must be full (1 / true): a shared indexer layer must follow a previous full indexer layer"
        );
    }
    Ok(out)
}

/// Resolve `glm-dsa.attention.indexer.types` with GLM-5 (all-full for `n_ctx_train < 1048576`)
/// and GLM-5.2 (`GLM_5_2_DEFAULT_INDEXER_TYPES`) defaults when absent.
pub(super) fn glm_dsa_indexer_types(
    g: &Gguf,
    arch: &str,
    n_layer: usize,
    n_ctx_train: usize,
) -> Result<Vec<bool>> {
    let key = format!("{arch}.attention.indexer.types");
    let pre_5_2 = n_ctx_train < GLM_5_2_CTX_THRESHOLD;
    parse_indexer_types(g, &key, n_layer, |il| {
        if pre_5_2 {
            true
        } else {
            GLM_5_2_DEFAULT_INDEXER_TYPES
                .get(il)
                .copied()
                .unwrap_or(false)
        }
    })
}

/// Parse `{arch}.expert_feed_forward_length` for `glm-dsa` (required positive scalar or uniform
/// `n_layer_all`-entry array, matching `glm-dsa.cpp`).
pub(super) fn glm_dsa_expert_ff(g: &Gguf, key: &str, n_layer_all: usize) -> Result<usize> {
    let value = g
        .metadata()
        .get(key)
        .with_context(|| format!("{key} missing"))?;
    let width = if let Some(arr) = value.as_arr() {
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
            bail!("{key} = {widths:?}: infr runs one expert width for every layer");
        }
        widths
            .first()
            .copied()
            .with_context(|| format!("{key} array is empty"))?
    } else {
        let w = value
            .as_u64()
            .with_context(|| format!("{key} is not an integer"))?;
        model_number(key, w)?
    };
    if width == 0 {
        bail!("{key} must be positive");
    }
    Ok(width)
}

/// Validate `glm-dsa` metadata invariants, per-layer indexer/dense/MoE tensors, and NextN skip
/// rules matching `llama.cpp/src/models/glm-dsa.cpp`.
pub(super) fn glm_dsa_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::GLM_DSA;
    let mk = |k: &str| format!("{arch}.{k}");

    cfg.moe.context("glm-dsa requires MoE metadata")?;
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

    let present: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let mut optional: Vec<String> = vec!["output.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_q_a.weight",
            "attn_q_a_norm.weight",
            "attn_q_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_kv_a_norm.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
            "attn_output.weight",
            "ffn_norm.weight",
        ] {
            required.push(p(n));
        }

        let indexer_names = [
            "indexer.k_norm.weight",
            "indexer.k_norm.bias",
            "indexer.proj.weight",
            "indexer.attn_k.weight",
            "indexer.attn_q_b.weight",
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
            optional.push(p("exp_probs_b.bias"));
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
