//! `logit_bias`: the map as the client sent it, and its validation.

use super::*;

/// A request's `logit_bias` as the client sent it: the object's entries in order with a repeated
/// key kept (a JSON object map would silently merge it), or the JSON type sent instead of an
/// object. `null` deserializes as an absent field.
#[derive(Debug, Clone)]
pub enum LogitBiasArg {
    /// The object's entries in order, a repeated key kept.
    Entries(Vec<(String, serde_json::Value)>),
    /// Not an object; the JSON type it was, for the `400`.
    NotAnObject(&'static str),
}

impl<'de> Deserialize<'de> for LogitBiasArg {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = LogitBiasArg;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON value")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut m: A,
            ) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = m.next_entry::<String, serde_json::Value>()? {
                    entries.push(entry);
                }
                Ok(LogitBiasArg::Entries(entries))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut s: A,
            ) -> Result<Self::Value, A::Error> {
                while s.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(LogitBiasArg::NotAnObject("array"))
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("boolean"))
            }

            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("number"))
            }

            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("number"))
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("number"))
            }

            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("string"))
            }
        }
        d.deserialize_any(V)
    }
}

/// OpenAI's bound on a `logit_bias` value, either sign.
const LOGIT_BIAS_MAX_MAGNITUDE: f64 = 100.0;

/// OpenAI `logit_bias` (`{"<token id>": bias}`) as `(id, bias)` pairs sorted by id. Absent or
/// `null` is no bias.
///
/// A key must be the id in canonical decimal (`"5"`, never `"+5"` or `"05"`), and an id may
/// appear once: otherwise several spellings of one token would stack their biases past the
/// validated range.
pub(super) fn parse_logit_bias(v: Option<&LogitBiasArg>) -> Result<Vec<(u32, f32)>, ParamError> {
    let err = |message: String| ParamError {
        param: "logit_bias",
        message,
    };
    let entries = match v {
        None => return Ok(Vec::new()),
        Some(LogitBiasArg::Entries(e)) => e,
        Some(LogitBiasArg::NotAnObject(t)) => {
            return Err(err(format!(
                "logit_bias must be an object mapping token ids to biases, got a {t}"
            )));
        }
    };
    let mut out = Vec::with_capacity(entries.len());
    for (key, val) in entries {
        let canonical = key.bytes().all(|b| b.is_ascii_digit())
            && (key == "0" || (!key.is_empty() && !key.starts_with('0')));
        let id: u32 = canonical
            .then(|| key.parse().ok())
            .flatten()
            .ok_or_else(|| {
                err(format!(
                    "logit_bias key {key:?} is not a token id (a non-negative integer written \
                     without sign or leading zeros)"
                ))
            })?;
        let bias = val
            .as_f64()
            .ok_or_else(|| err(format!("logit_bias for token {id} must be a number")))?;
        if !(-LOGIT_BIAS_MAX_MAGNITUDE..=LOGIT_BIAS_MAX_MAGNITUDE).contains(&bias) {
            return Err(err(format!(
                "logit_bias for token {id} must be between -{LOGIT_BIAS_MAX_MAGNITUDE} and \
                 {LOGIT_BIAS_MAX_MAGNITUDE}, got {bias}"
            )));
        }
        out.push((id, bias as f32));
    }
    out.sort_by_key(|&(id, _)| id);
    if let Some(w) = out.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(err(format!("logit_bias names token {} twice", w[0].0)));
    }
    Ok(out)
}
