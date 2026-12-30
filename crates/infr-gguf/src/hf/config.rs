//! `config.json` → GGUF metadata and HF tensor names → GGUF tensor names, per architecture.
//!
//! Each architecture is a row of [`ARCHES`]; one without a row is refused by name. The mapping
//! follows llama.cpp's converter for that architecture: `TextModel.set_gguf_parameters`
//! (`conversion/base.py`) for the shared keys, the architecture's own class
//! (`conversion/qwen.py`'s `Qwen2Model` and `Qwen3Model`, `conversion/lfm3.py`'s `LFM3Model`) for
//! anything it adds, and `gguf-py`'s `TensorNameMap` for the tensor names.

use crate::{Error, Result};
use infr_core::loader::{MetaValue, Metadata};
use serde_json::Value;

/// The GGUF name of the output head (`lm_head.weight`).
pub(super) const OUTPUT: &str = "output.weight";
/// The GGUF name of the token embedding (`model.embed_tokens.weight`).
pub(super) const TOKEN_EMBD: &str = "token_embd.weight";

/// An architecture this loader maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    /// Qwen2 / Qwen2.5 dense (`Qwen2ForCausalLM`). The converter only renames (`Qwen2Model`):
    /// the q/k/v biases keep their names, and the NEOX-ordered q/k rows stay in the checkpoint's
    /// order, which infr's `qwen2` loader permutes for its own rope at load as it does a GGUF's.
    Qwen2,
    /// Qwen3 dense (`Qwen3ForCausalLM`). The converter applies no tensor transform to it: Qwen3
    /// is a NEOX-rope model whose q/k rows are written in the checkpoint's own order
    /// (`Qwen3Model` inherits `Qwen2Model.modify_tensors`, which only renames).
    Qwen3,
    /// LFM3 (`Lfm3ForCausalLM`): short-convolution layers between attention layers. The converter
    /// (`LFM3Model`) drops the conv weight's size-1 middle dimension ([`Arch::gguf_shape`]) and
    /// adds a `rope_freqs` tensor for the full-attention layers' partial rope
    /// ([`super::lfm3::built_tensors`]).
    Lfm3,
}

/// Every supported architecture: the `architectures[0]` class name in `config.json`, and the
/// [`Arch`] it maps to.
pub const ARCHES: &[(&str, Arch)] = &[
    ("Qwen2ForCausalLM", Arch::Qwen2),
    ("Qwen3ForCausalLM", Arch::Qwen3),
    ("Lfm3ForCausalLM", Arch::Lfm3),
];

impl Arch {
    /// The architecture `config.json` declares, or a refusal naming it.
    pub(super) fn of(cfg: &Value) -> Result<Self> {
        let class = cfg
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .ok_or_else(|| {
                Error::malformed("config.json: no architectures[0] class name".into())
            })?;
        ARCHES
            .iter()
            .find(|(name, _)| *name == class)
            .map(|&(_, arch)| arch)
            .ok_or_else(|| {
                Error::unsupported(format!(
                    "config.json: architecture {class} is not supported for safetensors loading \
                     (supported: {})",
                    ARCHES
                        .iter()
                        .map(|(n, _)| *n)
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })
    }

    /// The `general.architecture` value.
    pub(super) fn gguf_name(self) -> &'static str {
        match self {
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Lfm3 => "lfm3",
        }
    }

    /// Whether the output head is the embedding (`tie_word_embeddings`). The default when the key
    /// is absent is transformers' default for the architecture's config class.
    pub(super) fn tied_output(self, cfg: &Value) -> Result<bool> {
        let default = match self {
            // `Qwen2Config(tie_word_embeddings=False)`, `Qwen3Config(tie_word_embeddings=False)`.
            Self::Qwen2 | Self::Qwen3 => false,
            // `Lfm3Config(tie_word_embeddings=True)`.
            Self::Lfm3 => true,
        };
        match cfg.get("tie_word_embeddings") {
            None | Some(Value::Null) => Ok(default),
            Some(Value::Bool(b)) => Ok(*b),
            Some(v) => Err(Error::malformed(format!(
                "config.json: tie_word_embeddings = {v} is not a bool"
            ))),
        }
    }

    /// The GGUF name of the HF tensor `name`, `Ok(None)` for one the converter drops, or a refusal
    /// naming a tensor this mapping does not know (which the converter would refuse too).
    pub(super) fn tensor_name(self, name: &str) -> Result<Option<String>> {
        let unknown =
            || Error::unsupported(format!("safetensors: no GGUF name for tensor '{name}'"));
        let mapped = match (self, name) {
            (_, "model.embed_tokens.weight") => TOKEN_EMBD.to_string(),
            (Self::Qwen2 | Self::Qwen3, "model.norm.weight") => "output_norm.weight".to_string(),
            // LFM3 applies its `embedding_norm` after the last layer, as the final norm.
            (Self::Lfm3, "model.embedding_norm.weight") => "output_norm.weight".to_string(),
            (_, "lm_head.weight") => OUTPUT.to_string(),
            _ => {
                let rest = name.strip_prefix("model.layers.").ok_or_else(unknown)?;
                let (layer, leaf) = rest.split_once('.').ok_or_else(unknown)?;
                // Digits only, so the layer index is a plain number (no sign, no `+`), and no
                // leading zero, so one layer has one spelling.
                let plain = !layer.is_empty()
                    && layer.bytes().all(|b| b.is_ascii_digit())
                    && (layer == "0" || !layer.starts_with('0'));
                if !plain {
                    return Err(unknown());
                }
                let (stem, suffix) = leaf.rsplit_once('.').ok_or_else(unknown)?;
                // LFM3's attention and conv biases (`attention_bias`, `conv_bias`) are not mapped:
                // `LiquidAI/LFM3-1.7B` has none, so no pair test could check them.
                let bias_ok = matches!(self, Self::Qwen2 | Self::Qwen3);
                if suffix != "weight" && !(suffix == "bias" && bias_ok) {
                    return Err(unknown());
                }
                let gguf = match (self, stem) {
                    (Self::Qwen2 | Self::Qwen3, "input_layernorm") => "attn_norm",
                    (Self::Qwen2 | Self::Qwen3, "post_attention_layernorm") => "ffn_norm",
                    (_, "self_attn.q_proj") => "attn_q",
                    (_, "self_attn.k_proj") => "attn_k",
                    (_, "self_attn.v_proj") => "attn_v",
                    (_, "self_attn.o_proj") => "attn_output",
                    (Self::Qwen3 | Self::Lfm3, "self_attn.q_norm") => "attn_q_norm",
                    (Self::Qwen3 | Self::Lfm3, "self_attn.k_norm") => "attn_k_norm",
                    (Self::Qwen2 | Self::Qwen3, "mlp.gate_proj") => "ffn_gate",
                    (Self::Qwen2 | Self::Qwen3, "mlp.up_proj") => "ffn_up",
                    (Self::Qwen2 | Self::Qwen3, "mlp.down_proj") => "ffn_down",
                    (Self::Lfm3, "operator_norm") => "attn_norm",
                    (Self::Lfm3, "post_operator_norm") => "post_attention_norm",
                    (Self::Lfm3, "ffn_norm") => "ffn_norm",
                    (Self::Lfm3, "post_ffn_norm") => "post_ffw_norm",
                    (Self::Lfm3, "feed_forward.w1") => "ffn_gate",
                    (Self::Lfm3, "feed_forward.w3") => "ffn_up",
                    (Self::Lfm3, "feed_forward.w2") => "ffn_down",
                    (Self::Lfm3, "self_attn.gate_proj") => "attn_gate",
                    (Self::Lfm3, "conv.conv") => "shortconv.conv",
                    (Self::Lfm3, "conv.in_proj") => "shortconv.in_proj",
                    (Self::Lfm3, "conv.out_proj") => "shortconv.out_proj",
                    _ => return Err(unknown()),
                };
                format!("blk.{layer}.{gguf}.{suffix}")
            }
        };
        Ok(Some(mapped))
    }

    /// The GGUF shape (innermost dimension first) of the tensor GGUF-named `name`, whose
    /// safetensors shape reversed is `shape`. The converter changes only LFM3's conv weight:
    /// `squeeze(1)` drops the HF `[channels, 1, width]` middle dimension. One that is not size 1
    /// is refused, since the runner reads the weight as `[width, channels]`.
    pub(super) fn gguf_shape(self, name: &str, mut shape: Vec<usize>) -> Result<Vec<usize>> {
        if self == Self::Lfm3 && name.ends_with(".shortconv.conv.weight") {
            if shape.len() != 3 || shape[1] != 1 {
                return Err(Error::malformed(format!(
                    "safetensors: {name} has shape {:?}, not [channels, 1, width]",
                    shape.iter().rev().collect::<Vec<_>>()
                )));
            }
            shape.remove(1);
        }
        Ok(shape)
    }
}

/// A `config.json` field, by the first of `keys` present (the converter's `find_hparam`).
pub(super) fn field<'a>(cfg: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    keys.iter()
        .find_map(|k| cfg.get(*k).filter(|v| !v.is_null()))
}

pub(super) fn required_u64(cfg: &Value, keys: &[&str]) -> Result<u64> {
    field(cfg, keys)
        .ok_or_else(|| Error::malformed(format!("config.json: {} is missing", keys[0])))?
        .as_u64()
        .ok_or_else(|| {
            Error::malformed(format!(
                "config.json: {} is not an unsigned integer",
                keys[0]
            ))
        })
}

fn optional_u64(cfg: &Value, keys: &[&str]) -> Result<Option<u64>> {
    field(cfg, keys)
        .map(|v| {
            v.as_u64().ok_or_else(|| {
                Error::malformed(format!(
                    "config.json: {} is not an unsigned integer",
                    keys[0]
                ))
            })
        })
        .transpose()
}

/// A float the converter writes as a GGUF FLOAT32, so the value a GGUF reader sees is the one
/// rounded to f32 (`rms_norm_eps` 1e-6 reads back as 9.99999997e-7).
pub(super) fn f32_key(v: &Value, key: &str) -> Result<MetaValue> {
    let x = v
        .as_f64()
        .ok_or_else(|| Error::malformed(format!("config.json: {key} = {v} is not a number")))?;
    let f = x as f32;
    if !f.is_finite() {
        return Err(Error::malformed(format!(
            "config.json: {key} = {v} overflows f32"
        )));
    }
    Ok(MetaValue::F64(f64::from(f)))
}

/// The GGUF metadata `config.json` maps to for `arch`: `general.architecture` and the
/// `{arch}.*` hyperparameters. The tokenizer's keys come from [`super::tokenizer`].
pub(super) fn metadata(arch: Arch, cfg: &Value) -> Result<Metadata> {
    let a = arch.gguf_name();
    let mut md = Metadata::default();
    let mut put = |k: &str, v: MetaValue| {
        md.kv.insert(k.to_string(), v);
    };
    put("general.architecture", MetaValue::Str(a.to_string()));
    match arch {
        Arch::Lfm3 => {}
        Arch::Qwen2 | Arch::Qwen3 => {
            // Settings the converter does not carry into the GGUF but that change the model's
            // math: a file that sets them would run as something else here.
            if let Some(v) = cfg.get("hidden_act").filter(|v| !v.is_null()) {
                let act = v.as_str().ok_or_else(|| {
                    Error::malformed(format!("config.json: hidden_act = {v} is not a string"))
                })?;
                if act != "silu" {
                    return Err(Error::unsupported(format!(
                        "config.json: {a} with hidden_act = {act:?} (only silu is supported)"
                    )));
                }
            }
            if let Some(v) = cfg.get("use_sliding_window").filter(|v| !v.is_null()) {
                let sw = v.as_bool().ok_or_else(|| {
                    Error::malformed(format!(
                        "config.json: use_sliding_window = {v} is not a bool"
                    ))
                })?;
                if sw {
                    return Err(Error::unsupported(format!(
                        "config.json: {a} with use_sliding_window = true is not supported"
                    )));
                }
            }
        }
    }
    let k = |s: &str| format!("{a}.{s}");
    put(
        &k("block_count"),
        MetaValue::U64(required_u64(
            cfg,
            &["n_layers", "num_hidden_layers", "n_layer", "num_layers"],
        )?),
    );
    for (key, names) in [
        (
            "context_length",
            &[
                "max_position_embeddings",
                "n_ctx",
                "n_positions",
                "max_length",
                "max_sequence_length",
                "model_max_length",
            ][..],
        ),
        ("embedding_length", &["hidden_size", "n_embd", "dim"]),
        (
            "feed_forward_length",
            &[
                "prefix_dense_intermediate_size",
                "dense_intermediate_size",
                "intermediate_size",
                "n_inner",
                "hidden_dim",
            ],
        ),
        (
            "attention.head_count",
            &["num_attention_heads", "n_head", "n_heads"],
        ),
        (
            "attention.head_count_kv",
            &["num_key_value_heads", "n_kv_heads"],
        ),
    ] {
        if let Some(v) = optional_u64(cfg, names)? {
            put(&k(key), MetaValue::U64(v));
        }
    }
    match arch {
        Arch::Qwen2 | Arch::Qwen3 => rope(cfg, &mut put, &k)?,
        Arch::Lfm3 => super::lfm3::metadata(cfg, &mut put, &k)?,
    }
    if let Some(eps) = field(cfg, &["rms_norm_eps", "norm_eps"]) {
        put(
            &k("attention.layer_norm_rms_epsilon"),
            f32_key(eps, "rms_norm_eps")?,
        );
    }
    if let Some(head_dim) = optional_u64(cfg, &["head_dim"])? {
        put(&k("attention.key_length"), MetaValue::U64(head_dim));
        put(&k("attention.value_length"), MetaValue::U64(head_dim));
    }
    Ok(md)
}

/// The rope keys: `rope.freq_base`, and the scaling block the converter writes for a `linear` or
/// `yarn` `rope_scaling` (or `rope_parameters`). A scaling type it has no keys for is refused by
/// name rather than run unscaled.
fn rope(
    cfg: &Value,
    put: &mut impl FnMut(&str, MetaValue),
    k: &impl Fn(&str) -> String,
) -> Result<()> {
    let params = field(cfg, &["rope_parameters", "rope_scaling"]);
    let param = |name: &str| params.and_then(|p| p.get(name)).filter(|v| !v.is_null());
    if let Some(p) = params {
        if !p.is_object() {
            return Err(Error::malformed(format!(
                "config.json: rope_scaling = {p} is not an object"
            )));
        }
        if p.get("full_attention").is_some() || p.get("sliding_attention").is_some() {
            return Err(Error::unsupported(
                "config.json: per-attention-type rope_parameters are not supported".into(),
            ));
        }
    }
    let theta = param("rope_theta").or_else(|| {
        field(
            cfg,
            &[
                "global_rope_theta",
                "rope_global_theta",
                "rope_theta_global",
                "rope_theta",
                "rotary_emb_base",
            ],
        )
    });
    if let Some(theta) = theta {
        put(&k("rope.freq_base"), f32_key(theta, "rope_theta")?);
    }
    let Some(ty) = param("rope_type").or_else(|| param("type")) else {
        return Ok(());
    };
    let ty = ty.as_str().ok_or_else(|| {
        Error::malformed(format!("config.json: rope_type = {ty} is not a string"))
    })?;
    let factor = param("factor");
    match (ty, factor) {
        ("default", _) => {}
        ("linear", Some(f)) => {
            put(&k("rope.scaling.type"), MetaValue::Str("linear".into()));
            put(
                &k("rope.scaling.factor"),
                f32_key(f, "rope_scaling.factor")?,
            );
        }
        ("yarn", Some(f)) => {
            put(&k("rope.scaling.type"), MetaValue::Str("yarn".into()));
            put(
                &k("rope.scaling.factor"),
                f32_key(f, "rope_scaling.factor")?,
            );
            let orig = param("original_max_position_embeddings")
                .or_else(|| field(cfg, &["original_max_position_embeddings"]))
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    Error::malformed(
                        "config.json: yarn rope_scaling needs original_max_position_embeddings"
                            .into(),
                    )
                })?;
            put(
                &k("rope.scaling.original_context_length"),
                MetaValue::U64(orig),
            );
            if let Some(v) = param("truncate") {
                let b = v.as_bool().ok_or_else(|| {
                    Error::malformed(format!(
                        "config.json: rope_scaling.truncate = {v} is not a bool"
                    ))
                })?;
                put(&k("rope.scaling.yarn_truncate"), MetaValue::Bool(b));
            }
            for (name, key) in [
                ("extrapolation_factor", "rope.scaling.yarn_ext_factor"),
                ("beta_fast", "rope.scaling.yarn_beta_fast"),
                ("beta_slow", "rope.scaling.yarn_beta_slow"),
            ] {
                if let Some(v) = param(name) {
                    put(&k(key), f32_key(v, name)?);
                }
            }
            if let Some(v) = param("attention_factor").or_else(|| param("attn_factor")) {
                put(
                    &k("rope.scaling.yarn_attn_factor"),
                    f32_key(v, "attention_factor")?,
                );
            }
        }
        (ty @ ("linear" | "yarn"), None) => {
            return Err(Error::malformed(format!(
                "config.json: {ty} rope scaling has no factor"
            )));
        }
        (other, _) => {
            return Err(Error::unsupported(format!(
                "config.json: rope scaling type {other:?} is not supported for safetensors \
                 loading (supported: linear and yarn)"
            )));
        }
    }
    Ok(())
}
