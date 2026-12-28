//! Mistral 3: its query temperature, and what a file may carry that infr does not run.

use super::{ArchCtx, Config};
use crate::{meta_bool, meta_f64, meta_u64};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ArchCtx<'_> {
    /// `(attn_temp_scale, attn_temp_floor_scale)` of a `mistral3` file
    /// (`llama_model_mistral3::load_arch_hparams`): `attention.temperature_scale`, with the
    /// original context as the floor scale, `rope.scaling.original_context_length` when the
    /// file has it and `n_ctx_train` when it does not.
    pub(super) fn mistral3_temperature(&self, n_ctx_train: usize) -> Result<(f32, u32)> {
        let scale_key = self.mk("attention.temperature_scale");
        let scale = meta_f64(self.g, &scale_key)?.unwrap_or(0.0) as f32;
        if scale == 0.0 {
            return Ok((0.0, 0));
        }
        if !scale.is_finite() {
            bail!("{scale_key} = {scale} is not a finite number");
        }
        let len_key = self.mk("rope.scaling.original_context_length");
        let len = meta_u64(self.g, &len_key)?.unwrap_or(n_ctx_train as u64);
        match u32::try_from(len) {
            Ok(len) if len != 0 => Ok((scale, len)),
            _ => bail!(
                "{scale_key} = {scale} needs a positive 32-bit original context ({len_key}, or \
                 the context length); got {len}"
            ),
        }
    }
}

/// The per-layer weights infr loads for a `mistral3` layer. The q/k/v and attention-output biases
/// are held to all or none by `qkv_projection_biases` and `attn_output_biases`, and the `.scale`
/// weights by `refuse_unapplied_weight_scales`.
const LAYER_TENSORS: [&str; 13] = [
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_output.bias",
    "attn_q.bias",
    "attn_k.bias",
    "attn_v.bias",
    "ffn_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

/// Refuse what `mistral3.cpp` would run, or what contradicts itself, that infr would run
/// differently: each is a silent divergence from the reference.
///
/// - Any tensor outside the dense block, among them the MoE bank (`ffn_*_exps`), the Voxtral
///   realtime time conditioning (`ffn_norm_ada_*`) and the FFN biases.
/// - `expert_count` above 0.
/// - `attention.causal = false`, which llama.cpp honours for every arch: its converter writes
///   the Nemotron embedding models as `mistral3` with it.
/// - A YaRN ramp corner (`yarn_beta_fast` / `yarn_beta_slow`) that is negative or NaN: ggml's
///   rope and infr's divisors do not agree there.
/// - A head whose value width differs from its key width, or a rope narrower than the head
///   (`mistral3.cpp` asserts both).
/// - A rope knob that llama.cpp applies without a `"yarn"` type: `yarn_ext_factor` above 0, or a
///   `yarn_attn_factor` other than 1.
/// - `rope_freqs.weight` beside YaRN, which would divide the angles twice.
/// - A YaRN whose magnitude is not a finite positive number.
pub(super) fn check_mistral3(g: &Gguf, cfg: &Config) -> Result<()> {
    let arch = crate::arch::MISTRAL3;
    let mk = |k: &str| format!("{arch}.{k}");
    let global = |name: &str| {
        matches!(
            name,
            "token_embd.weight" | "output_norm.weight" | "output.weight" | "rope_freqs.weight"
        )
    };
    let layer = |name: &str| {
        name.strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(il, t)| {
                il.parse::<usize>().is_ok_and(|il| il < cfg.n_layer) && LAYER_TENSORS.contains(&t)
            })
    };
    if let Some(t) = g.tensors().iter().find(|t| {
        let name = t.name.as_str();
        // llama.cpp loads an `.input_scale` and no graph reads it.
        !(global(name) || layer(name) || name.ends_with(".scale") || name.ends_with(".input_scale"))
    }) {
        bail!(
            "{}: this {arch} model carries a tensor infr does not apply (mixture-of-experts \
             banks, Voxtral realtime conditioning and FFN biases are not supported)",
            t.name
        );
    }
    let experts = mk("expert_count");
    if meta_u64(g, &experts)?.is_some_and(|n| n != 0) {
        bail!("{experts}: mixture-of-experts {arch} models are not supported");
    }
    let causal = mk("attention.causal");
    if meta_bool(g, &causal)? == Some(false) {
        bail!(
            "{causal} = false (a non-causal {arch} model, such as Nemotron Embed) is not supported"
        );
    }
    let value = mk("attention.value_length");
    if let Some(v) = meta_u64(g, &value)?.filter(|&v| v != cfg.head_dim as u64) {
        bail!(
            "{value} = {v} differs from the key width {}: {arch} has one head width",
            cfg.head_dim
        );
    }
    if cfg.rope_dim != cfg.head_dim {
        bail!(
            "{} = {} differs from the head width {}: {arch} ropes the whole head",
            mk("rope.dimension_count"),
            cfg.rope_dim,
            cfg.head_dim
        );
    }
    let ty_key = mk("rope.scaling.type");
    if g.metadata().get(&ty_key).and_then(MetaValue::as_str) != Some("yarn") {
        let ext = mk("rope.scaling.yarn_ext_factor");
        if let Some(v) = meta_f64(g, &ext)?.filter(|&v| v > 0.0) {
            bail!("{ext} = {v} without {ty_key} = \"yarn\" is not supported");
        }
        let attn = mk("rope.scaling.yarn_attn_factor");
        if let Some(v) = meta_f64(g, &attn)?.filter(|&v| v != 1.0) {
            bail!("{attn} = {v} without {ty_key} = \"yarn\" is not supported");
        }
    }
    if cfg.rope_scaling_yarn {
        if g.tensors().iter().any(|t| t.name == "rope_freqs.weight") {
            bail!("rope_freqs.weight beside YaRN scaling is not supported on {arch}");
        }
        if let Some(y) = cfg.generic_yarn() {
            for (knob, v) in [
                ("yarn_beta_fast", y.beta_fast),
                ("yarn_beta_slow", y.beta_slow),
            ] {
                if v.is_nan() || v < 0.0 {
                    bail!(
                        "{} = {v} is not a ramp corner infr applies (0 or more)",
                        mk(&format!("rope.scaling.{knob}"))
                    );
                }
            }
        }
        // The magnitude, not its square (the score gain), which hides a negative one.
        let magnitude = cfg.generic_yarn().map_or(1.0, |y| y.magnitude());
        let divisors = cfg.yarn_rope_divisors().unwrap_or_default();
        let positive = |v: f32| v.is_finite() && v > 0.0;
        if !(positive(magnitude)
            && positive(cfg.yarn_score_gain())
            && divisors.iter().all(|&d| positive(d)))
        {
            bail!(
                "{arch}: the rope.scaling keys give a YaRN ramp or magnitude that is not a \
                 finite positive number"
            );
        }
    }
    Ok(())
}
