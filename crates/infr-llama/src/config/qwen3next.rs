//! The `qwen3next` reader: Qwen3-Next-80B-A3B metadata validation, required/optional tensor
//! checks, and layer-kind helpers (`llama.cpp/src/models/qwen3next.cpp`).

use super::Config;
use super::dimensions::model_number;
use crate::{check_per_layer_len, meta_bool, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// `qwen3next` routed-expert width (`expert_feed_forward_length`): optional scalar or uniform
/// array of length `n_layer_all` (`qwen3next.cpp` calls `get_key_or_arr(..., n_layer_all, false)`),
/// falling back to `default_ff` (`n_ff / n_used`) when absent or zero.
pub(super) fn qwen3next_expert_ff(
    g: &Gguf,
    key: &str,
    n_layer_all: usize,
    default_ff: usize,
) -> Result<usize> {
    let Some(value) = g.metadata().get(key) else {
        return Ok(default_ff);
    };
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
            bail!("{key} = {widths:?}: infr requires a uniform expert width across all layers");
        }
        widths.first().copied().unwrap_or(0)
    } else {
        let w = meta_u64(g, key)?.expect("key present");
        model_number(key, w)?
    };
    Ok(if width == 0 { default_ff } else { width })
}

/// Validate `qwen3next` invariants, required/optional tensors, and refuse unsupported layouts or
/// unexpected tensors by name (`qwen3next.cpp::load_arch_hparams` / `load_arch_tensors`).
pub(super) fn qwen3next_checks(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::QWEN3NEXT;
    let mk = |k: &str| format!("{arch}.{k}");

    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!("{causal} = false (a non-causal {arch} model) is not supported");
    }
    let value = mk("attention.value_length");
    if let Some(v) = meta_u64(g, &value)?.filter(|&v| v != cfg.head_dim as u64) {
        bail!(
            "{value} = {v} differs from {}: {arch} requires equal key/value head widths",
            mk("attention.key_length"),
        );
    }
    if cfg.ssm_n_group == 0 {
        bail!("{} missing or zero", mk("ssm.group_count"));
    }
    if cfg.ssm_dt_rank == 0 {
        bail!("{} missing or zero", mk("ssm.time_step_rank"));
    }
    if cfg.ssm_d_state == 0 {
        bail!("{} missing or zero", mk("ssm.state_size"));
    }
    if cfg.ssm_d_inner == 0 {
        bail!("{} missing or zero", mk("ssm.inner_size"));
    }
    if !cfg.ssm_dt_rank.is_multiple_of(cfg.ssm_n_group) {
        bail!(
            "{} ({}) must be a multiple of {} ({})",
            mk("ssm.time_step_rank"),
            cfg.ssm_dt_rank,
            mk("ssm.group_count"),
            cfg.ssm_n_group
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
    let mc = cfg.moe.context("qwen3next requires MoE metadata")?;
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
    let mut required: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
    let optional: Vec<String> = vec!["output.weight".into()];

    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        required.push(p("attn_norm.weight"));
        required.push(p("post_attention_norm.weight"));

        if cfg.is_qwen3next_attn_layer(l) {
            for n in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
            ] {
                required.push(p(n));
            }
        } else {
            let qkv_name = p("attn_qkv.weight");
            let gate_name = p("attn_gate.weight");
            let ssm_in_name = p("ssm_in.weight");
            let has_qkv = present.contains(qkv_name.as_str());
            let has_gate = present.contains(gate_name.as_str());
            let has_ssm_in = present.contains(ssm_in_name.as_str());
            if (has_qkv || has_gate) && has_ssm_in {
                bail!(
                    "{arch}: {ssm_in_name} cannot appear beside {qkv_name}/{gate_name} on layer {l}"
                );
            }
            if has_qkv != has_gate {
                let missing = if has_qkv { &gate_name } else { &qkv_name };
                bail!("{arch}: {missing} is missing");
            }
            if has_qkv {
                required.push(qkv_name);
                required.push(gate_name);
            } else {
                required.push(ssm_in_name);
            }
            for n in [
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_ba.weight",
                "ssm_norm.weight",
                "ssm_out.weight",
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
    // `nextn.*`) are skipped cleanly like `deepseek32`/`hy_v3`; any other unrecognized tensor is
    // refused.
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
    /// `qwen3next`: whether trunk layer `il` is a full-attention layer (every
    /// `full_attention_interval`-th trunk layer). `false` for every other model.
    pub fn is_qwen3next_attn_layer(&self, il: usize) -> bool {
        self.qwen3next
            && il < self.n_layer
            && self.full_attn_interval > 0
            && (il + 1).is_multiple_of(self.full_attn_interval)
    }

    /// `qwen3next`: whether trunk layer `il` is a gated-DeltaNet linear-attention layer.
    /// `false` for every other model.
    pub(crate) fn is_qwen3next_delta_layer(&self, il: usize) -> bool {
        self.qwen3next && il < self.n_layer && !self.is_qwen3next_attn_layer(il)
    }
}
