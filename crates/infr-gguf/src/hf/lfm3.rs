//! What llama.cpp's converter adds for LFM3 (`conversion/lfm3.py`'s `LFM3Model`) beyond the
//! shared keys: the per-layer layout from `layer_types`, the rope of each attention type, and the
//! `rope_freqs` tensor that carries the full-attention layers' partial rope.

use super::config::{f32_key, field, required_u64};
use crate::{Error, Result};
use infr_core::{
    loader::{MetaValue, TensorInfo},
    DType,
};
use serde_json::Value;
use std::sync::Arc;

/// The GGUF name of the rope frequency divisors.
const ROPE_FREQS: &str = "rope_freqs.weight";

/// The divisor `rope_freqs` gives a pair that is not rotated: its angle shrinks to effectively zero.
const UNROTATED: f32 = 1e30;

/// The most rope pairs a head may have: far past any head width in use, and a bound on the
/// buffer a hostile `head_dim` could ask for.
const MAX_PAIRS: u64 = 1 << 16;

/// One layer's kind in `config.json`'s `layer_types`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layer {
    Conv,
    Full,
    Sliding,
}

/// `layer_types`, one entry per layer of `block_count`.
fn layers(cfg: &Value, block_count: u64) -> Result<Vec<Layer>> {
    let types = cfg
        .get("layer_types")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::malformed("config.json: lfm3 needs a layer_types list".into()))?;
    if types.len() as u64 != block_count {
        return Err(Error::malformed(format!(
            "config.json: layer_types has {} entries for {block_count} layers",
            types.len()
        )));
    }
    types
        .iter()
        .map(|t| match t.as_str() {
            Some("conv") => Ok(Layer::Conv),
            Some("full_attention") => Ok(Layer::Full),
            Some("sliding_attention") => Ok(Layer::Sliding),
            _ => Err(Error::unsupported(format!(
                "config.json: lfm3 layer type {t} is not supported"
            ))),
        })
        .collect()
}

/// `rope_parameters[kind]`, an object or absent.
fn rope_params<'a>(cfg: &'a Value, kind: &str) -> Result<Option<&'a Value>> {
    let params = field(cfg, &["rope_parameters"]).ok_or_else(|| {
        Error::malformed("config.json: lfm3 needs rope_parameters per attention type".into())
    })?;
    if !params.is_object() {
        return Err(Error::malformed(format!(
            "config.json: rope_parameters = {params} is not an object"
        )));
    }
    match params.get(kind).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(p) if p.is_object() => Ok(Some(p)),
        Some(p) => Err(Error::malformed(format!(
            "config.json: rope_parameters.{kind} = {p} is not an object"
        ))),
    }
}

/// The rope type of `p`, refused unless it is one of `allowed`.
fn check_rope_type(p: &Value, kind: &str, allowed: &[&str]) -> Result<()> {
    let ty = match p
        .get("rope_type")
        .filter(|v| !v.is_null())
        .or_else(|| p.get("type").filter(|v| !v.is_null()))
    {
        None => "default",
        Some(v) => v.as_str().ok_or_else(|| {
            Error::malformed(format!(
                "config.json: lfm3 {kind} rope_type = {v} is not a string"
            ))
        })?,
    };
    if allowed.contains(&ty) {
        return Ok(());
    }
    Err(Error::unsupported(format!(
        "config.json: lfm3 {kind} rope type {ty:?} is not supported (supported: {})",
        allowed.join(", ")
    )))
}

/// The `{arch}.*` keys LFM3 adds or writes its own way, put after the shared ones (so its
/// per-layer `attention.head_count_kv` replaces the shared scalar).
pub(super) fn metadata(
    cfg: &Value,
    put: &mut impl FnMut(&str, MetaValue),
    k: &impl Fn(&str) -> String,
) -> Result<()> {
    let block_count = required_u64(
        cfg,
        &["n_layers", "num_hidden_layers", "n_layer", "num_layers"],
    )?;
    let layers = layers(cfg, block_count)?;
    let kv = required_u64(cfg, &["num_key_value_heads", "n_kv_heads"])?;
    let kv = i64::try_from(kv).map_err(|_| {
        Error::malformed(format!("config.json: num_key_value_heads = {kv} overflows"))
    })?;
    // `set_gguf_parameters`: the KV head count per layer, 0 on a conv layer, which is how the
    // GGUF tells the two kinds apart.
    put(
        &k("attention.head_count_kv"),
        MetaValue::Arr(
            layers
                .iter()
                .map(|&l| MetaValue::I64(if l == Layer::Conv { 0 } else { kv }))
                .collect(),
        ),
    );
    put(
        &k("rope.dimension_count"),
        MetaValue::U64(required_u64(cfg, &["head_dim"])?),
    );
    put(
        &k("attention.sliding_window_pattern"),
        MetaValue::Arr(
            layers
                .iter()
                .map(|&l| MetaValue::Bool(l == Layer::Sliding))
                .collect(),
        ),
    );
    put(
        &k("attention.sliding_window"),
        MetaValue::U64(required_u64(cfg, &["sliding_window"])?),
    );
    put(
        &k("shortconv.l_cache"),
        MetaValue::U64(required_u64(cfg, &["conv_L_cache"])?),
    );

    // The full-attention rope gives `rope.freq_base`; its partial rotation is `rope_freqs`
    // ([`built_tensors`]), which is all `proportional` rope is. The converter writes no scaling
    // keys for either type, so any other type is refused rather than run unscaled.
    let full = rope_params(cfg, "full_attention")?.ok_or_else(|| {
        Error::malformed("config.json: lfm3 needs rope_parameters.full_attention".into())
    })?;
    check_rope_type(full, "full_attention", &["default", "proportional"])?;
    let theta = full
        .get("rope_theta")
        .filter(|v| !v.is_null())
        .ok_or_else(|| {
            Error::malformed("config.json: rope_parameters.full_attention has no rope_theta".into())
        })?;
    put(&k("rope.freq_base"), f32_key(theta, "rope_theta")?);
    // The sliding layers rotate every pair: the converter has no key for a partial or scaled
    // rope there.
    if let Some(sliding) = rope_params(cfg, "sliding_attention")? {
        check_rope_type(sliding, "sliding_attention", &["default"])?;
        if let Some(f) = sliding
            .get("partial_rotary_factor")
            .filter(|v| !v.is_null())
        {
            if f.as_f64() != Some(1.0) {
                return Err(Error::unsupported(format!(
                    "config.json: lfm3 sliding_attention partial_rotary_factor = {f} is not \
                     supported"
                )));
            }
        }
        if let Some(theta) = sliding.get("rope_theta").filter(|v| !v.is_null()) {
            put(&k("rope.freq_base_swa"), f32_key(theta, "rope_theta")?);
        }
    }
    Ok(())
}

/// The tensors the converter computes for LFM3 (`generate_extra_tensors`): `rope_freqs`, one F32
/// divisor per rope pair of a head, 1 for the first `int(partial_rotary_factor * head_dim) // 2`
/// pairs and [`UNROTATED`] for the rest.
pub(super) fn built_tensors(cfg: &Value) -> Result<Vec<(TensorInfo, Arc<[u8]>)>> {
    let head_dim = required_u64(cfg, &["head_dim"])?;
    let full = rope_params(cfg, "full_attention")?.ok_or_else(|| {
        Error::malformed("config.json: lfm3 needs rope_parameters.full_attention".into())
    })?;
    let partial = match full.get("partial_rotary_factor").filter(|v| !v.is_null()) {
        None => 1.0,
        Some(v) => v.as_f64().ok_or_else(|| {
            Error::malformed(format!(
                "config.json: partial_rotary_factor = {v} is not a number"
            ))
        })?,
    };
    let pairs = head_dim / 2;
    // `int(partial * head_dim) // 2` in f64, as Python computes it.
    let rotated = (partial * head_dim as f64).trunc();
    if !(partial > 0.0 && partial <= 1.0) || rotated < 2.0 {
        return Err(Error::malformed(format!(
            "config.json: partial_rotary_factor = {partial} rotates no pair of a {head_dim}-wide \
             head"
        )));
    }
    let rotated = rotated as u64 / 2;
    let pairs_usize = usize::try_from(pairs)
        .ok()
        .filter(|_| pairs <= MAX_PAIRS)
        .ok_or_else(|| {
            Error::malformed(format!("config.json: head_dim = {head_dim} is too large"))
        })?;
    let bytes: Vec<u8> = (0..pairs)
        .map(|i| if i < rotated { 1.0f32 } else { UNROTATED })
        .flat_map(f32::to_le_bytes)
        .collect();
    let info = TensorInfo {
        name: ROPE_FREQS.to_string(),
        shape: vec![pairs_usize],
        dtype: DType::F32,
        offset: 0,
        nbytes: bytes.len(),
    };
    Ok(vec![(info, bytes.into())])
}
