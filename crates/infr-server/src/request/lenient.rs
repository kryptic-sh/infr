//! Lenient reading of optional request fields: `null` as absent, `-1` as unset, a whole float
//! as its integer.

use super::*;

/// A field where `null` means the same as absent.
pub fn null_is_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Option::<T>::deserialize(d).map(Option::unwrap_or_default)
}

/// An optional integer field where `-1` means "not set". llama.cpp-style clients send `-1` for
/// `seed` (random) and `max_tokens` (no explicit budget); refusing it as a negative number would
/// turn those requests into a `400`. Any other negative value is still an error.
pub fn minus_one_is_unset<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: TryFrom<u64>,
{
    use serde::de::Error;
    match integer(d)? {
        None | Some((-1, _)) => Ok(None),
        Some((v, sent)) => u64::try_from(v)
            .ok()
            .and_then(|v| T::try_from(v).ok())
            .map(Some)
            .ok_or_else(|| D::Error::custom(format!("{sent} is out of range (use -1 for unset)"))),
    }
}

/// An optional integer field with no `-1` sentinel.
pub fn whole_or_absent<'de, D>(d: D) -> Result<Option<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    integer(d)?
        .map(|(v, sent)| {
            i64::try_from(v).map_err(|_| D::Error::custom(format!("{sent} is out of range")))
        })
        .transpose()
}

/// An optional [`whole`] JSON number, with the number for errors: as parsed, before conversion,
/// which for a float need not be the client's text.
fn integer<'de, D>(d: D) -> Result<Option<(i128, serde_json::Number)>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    let Some(n) = Option::<serde_json::Number>::deserialize(d)? else {
        return Ok(None);
    };
    match whole(&n) {
        Some(v) => Ok(Some((v, n))),
        None => Err(D::Error::custom(format!("{n} is not an integer"))),
    }
}

/// The integer a JSON number stands for: an integer, or a float with no fraction (`5.0`), which
/// saturates past `i128`. `None` for a number with a fraction.
fn whole(n: &serde_json::Number) -> Option<i128> {
    n.as_i64()
        .map(i128::from)
        .or_else(|| n.as_u64().map(i128::from))
        .or_else(|| n.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i128))
}

/// An integer count field (`n`, `top_logprobs`, `repeat_last_n`): absent or `null` is `None`,
/// and a whole number is that integer — `1.0` reads as `1`, as OpenAI's own validation reads it.
/// Anything else is a 400 naming `param`, where typing the field as an integer made it a
/// body-parse failure that named nothing.
pub fn whole_number(
    param: &'static str,
    v: Option<&serde_json::Value>,
) -> Result<Option<i64>, ParamError> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    // An integer past `i64` is still a count, and every caller rejects one that large; a float
    // that far out is refused here.
    let float_range = i128::from(i64::MIN)..=i128::from(i64::MAX) + 1;
    v.as_number()
        .and_then(|n| whole(n).filter(|w| !n.is_f64() || float_range.contains(w)))
        .map(|w| Some(i64::try_from(w).unwrap_or(i64::MAX)))
        .ok_or_else(|| ParamError {
            param,
            message: format!("{param} must be an integer, got {v}"),
        })
}
