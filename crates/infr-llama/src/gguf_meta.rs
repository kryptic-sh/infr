//! Typed reads of GGUF metadata values, refusing a wrong type by key.
use anyhow::{Result, anyhow};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Short human-readable kind name of a GGUF metadata value, for type-mismatch errors (never
/// dumping the contents of an array or string).
pub fn meta_value_kind(v: &infr_core::MetaValue) -> &'static str {
    match v {
        infr_core::MetaValue::Bool(_) => "a boolean",
        infr_core::MetaValue::U64(_) => "an unsigned integer",
        infr_core::MetaValue::I64(_) => "a signed integer",
        infr_core::MetaValue::F64(_) => "a float",
        infr_core::MetaValue::Str(_) => "a string",
        infr_core::MetaValue::Arr(_) => "an array",
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn md_u64(md: &infr_core::Metadata, key: &str) -> Result<Option<u64>> {
    let Some(v) = md.get(key) else {
        return Ok(None);
    };
    match v {
        infr_core::MetaValue::U64(n) => Ok(Some(*n)),
        infr_core::MetaValue::I64(n) if *n >= 0 => Ok(Some(*n as u64)),
        infr_core::MetaValue::I64(n) => {
            anyhow::bail!("{key} is negative ({n}), expected a non-negative integer")
        }
        other => anyhow::bail!(
            "{key} is {}, not a non-negative integer",
            meta_value_kind(other)
        ),
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn meta_u64(g: &Gguf, key: &str) -> Result<Option<u64>> {
    md_u64(g.metadata(), key)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn md_u32(md: &infr_core::Metadata, key: &str) -> Result<Option<u32>> {
    let Some(n) = md_u64(md, key)? else {
        return Ok(None);
    };
    u32::try_from(n)
        .map(Some)
        .map_err(|_| anyhow!("{key} is {n}, exceeds u32::MAX ({})", u32::MAX))
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn meta_u32(g: &Gguf, key: &str) -> Result<Option<u32>> {
    md_u32(g.metadata(), key)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn md_u8(md: &infr_core::Metadata, key: &str) -> Result<Option<u8>> {
    let Some(n) = md_u64(md, key)? else {
        return Ok(None);
    };
    u8::try_from(n)
        .map(Some)
        .map_err(|_| anyhow!("{key} is {n}, exceeds u8::MAX ({})", u8::MAX))
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn meta_u8(g: &Gguf, key: &str) -> Result<Option<u8>> {
    md_u8(g.metadata(), key)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn meta_f64(g: &Gguf, key: &str) -> Result<Option<f64>> {
    let Some(v) = g.metadata().get(key) else {
        return Ok(None);
    };
    match v {
        infr_core::MetaValue::F64(x) => Ok(Some(*x)),
        infr_core::MetaValue::U64(n) => Ok(Some(*n as f64)),
        infr_core::MetaValue::I64(n) => Ok(Some(*n as f64)),
        other => anyhow::bail!("{key} is {}, not a number", meta_value_kind(other)),
    }
}

/// Validate that `value` read from `key` is a finite positive `f32`.
pub fn positive_finite_f32(key: &str, value: f64) -> Result<f32> {
    let v = value as f32;
    if !v.is_finite() || v <= 0.0 {
        anyhow::bail!("{key} = {v} must be a finite positive number");
    }
    Ok(v)
}

/// Read `key` as an optional finite positive `f32`, refusing non-finite or non-positive values by
/// key name.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn meta_pos_f32(g: &Gguf, key: &str) -> Result<Option<f32>> {
    meta_f64(g, key)?
        .map(|v| positive_finite_f32(key, v))
        .transpose()
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn md_bool(md: &infr_core::Metadata, key: &str) -> Result<Option<bool>> {
    let Some(v) = md.get(key) else {
        return Ok(None);
    };
    match v {
        infr_core::MetaValue::Bool(b) => Ok(Some(*b)),
        other => anyhow::bail!("{key} is {}, not a boolean", meta_value_kind(other)),
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn meta_bool(g: &Gguf, key: &str) -> Result<Option<bool>> {
    md_bool(g.metadata(), key)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn md_str<'a>(md: &'a infr_core::Metadata, key: &str) -> Result<Option<&'a str>> {
    let Some(v) = md.get(key) else {
        return Ok(None);
    };
    match v {
        infr_core::MetaValue::Str(s) => Ok(Some(s.as_str())),
        other => anyhow::bail!("{key} is {}, not a string", meta_value_kind(other)),
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn md_arr<'a>(
    md: &'a infr_core::Metadata,
    key: &str,
) -> Result<Option<&'a [infr_core::MetaValue]>> {
    let Some(v) = md.get(key) else {
        return Ok(None);
    };
    match v {
        infr_core::MetaValue::Arr(a) => Ok(Some(a.as_slice())),
        other => anyhow::bail!("{key} is {}, not an array", meta_value_kind(other)),
    }
}

/// Read `key` as an array of non-negative integers, validating every element so a mistyped array
/// or negative entry fails with `key` (and index) rather than silently falling back. Returns
/// `Ok(None)` when `key` is absent.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn md_u64_arr<'a>(
    md: &'a infr_core::Metadata,
    key: &str,
) -> Result<Option<&'a [infr_core::MetaValue]>> {
    let Some(arr) = md_arr(md, key)? else {
        return Ok(None);
    };
    for (i, v) in arr.iter().enumerate() {
        match v {
            infr_core::MetaValue::U64(_) => {}
            infr_core::MetaValue::I64(n) if *n >= 0 => {}
            infr_core::MetaValue::I64(n) => {
                anyhow::bail!("{key}[{i}] is negative ({n}), expected a non-negative integer");
            }
            other => {
                anyhow::bail!(
                    "{key}[{i}] is {}, not a non-negative integer",
                    meta_value_kind(other)
                );
            }
        }
    }
    Ok(Some(arr))
}

/// The length rule of llama.cpp's `get_key_or_arr(.., n_layer_all)`: a per-layer metadata array has
/// exactly `block_count` entries, so a longer one is refused as a shorter one is.
pub fn check_per_layer_len(key: &str, len: usize, n_layer_all: usize) -> Result<()> {
    if len != n_layer_all {
        anyhow::bail!("{key} has {len} entries; block_count is {n_layer_all}");
    }
    Ok(())
}

/// llama.cpp's `get_key_or_arr` for a per-layer float array: a numeric scalar broadcast to
/// `n_layer_all` entries, or an array of exactly `n_layer_all` numeric entries (`block_count`,
/// which counts any NextN layers: the reference compares against `n_layer_all`, and throws "wrong
/// array length" on a longer array as on a shorter one). Absent returns `Ok(None)`; a wrong type
/// on the value or any element, or a wrong length, is an error naming `key`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn meta_f32_per_layer(g: &Gguf, key: &str, n_layer_all: usize) -> Result<Option<Vec<f32>>> {
    let Some(v) = g.metadata().get(key) else {
        return Ok(None);
    };
    match v {
        infr_core::MetaValue::Arr(a) => {
            check_per_layer_len(key, a.len(), n_layer_all)?;
            let mut out = Vec::with_capacity(n_layer_all);
            for (i, e) in a.iter().enumerate() {
                let Some(x) = e.as_f64() else {
                    anyhow::bail!("{key}[{i}] is {}, not a number", meta_value_kind(e));
                };
                out.push(x as f32);
            }
            Ok(Some(out))
        }
        other => {
            let Some(x) = other.as_f64() else {
                anyhow::bail!(
                    "{key} is {}, not a number or numeric array",
                    meta_value_kind(other)
                );
            };
            Ok(Some(vec![x as f32; n_layer_all]))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::{MetaValue, Metadata};

    /// `md_u32` and `md_u8` accept values up to their type's maximum and reject overflow with the
    /// key name and offending value.
    #[test]
    fn narrowed_meta_integer_helpers_enforce_bounds() {
        let mut md = Metadata::default();
        assert_eq!(md_u32(&md, "k32").unwrap(), None);
        assert_eq!(md_u8(&md, "k8").unwrap(), None);

        md.kv
            .insert("k32".into(), MetaValue::U64(u64::from(u32::MAX)));
        assert_eq!(md_u32(&md, "k32").unwrap(), Some(u32::MAX));
        let over32 = u64::from(u32::MAX) + 1;
        md.kv.insert("k32".into(), MetaValue::U64(over32));
        let msg = md_u32(&md, "k32").unwrap_err().to_string();
        assert!(
            msg.contains("k32") && msg.contains(&over32.to_string()) && msg.contains("u32::MAX"),
            "{msg}"
        );

        md.kv
            .insert("k8".into(), MetaValue::U64(u64::from(u8::MAX)));
        assert_eq!(md_u8(&md, "k8").unwrap(), Some(u8::MAX));
        let over8 = u64::from(u8::MAX) + 1;
        md.kv.insert("k8".into(), MetaValue::U64(over8));
        let msg = md_u8(&md, "k8").unwrap_err().to_string();
        assert!(
            msg.contains("k8") && msg.contains(&over8.to_string()) && msg.contains("u8::MAX"),
            "{msg}"
        );
    }
}
