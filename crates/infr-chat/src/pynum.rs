//! Numeric Jinja2 filters (`int`, `float`, `round`) matching Python's semantics, including
//! `default` / `base` on `int`, `default` on `float`, and `precision` / `method` (`common`,
//! `ceil`, `floor`) with round-half-to-even on `round`.

use std::borrow::Cow;

use minijinja::value::{Kwargs, StringInput, ValueKind};
use minijinja::{Error, ErrorKind, State, Value};

use crate::pystr::is_py_space;

#[derive(Clone, Copy)]
enum RoundMethod {
    Common,
    Ceil,
    Floor,
}

/// Extract an optional positional-or-keyword argument at `idx` / `name`, rejecting duplicates.
pub fn take_arg(
    args: &[Value],
    kwargs: &Kwargs,
    idx: usize,
    name: &str,
) -> Result<Option<Value>, Error> {
    let pos = args.get(idx).cloned();
    let kw = if kwargs.has(name) {
        Some(kwargs.get::<Value>(name)?)
    } else {
        None
    };
    match (pos, kw) {
        (Some(_), Some(_)) => Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("got multiple values for argument '{name}'"),
        )),
        (Some(v), None) | (None, Some(v)) => Ok(Some(v)),
        (None, None) => Ok(None),
    }
}

/// Convert `value` to an integer when it is already an integer or bool (rejecting floats).
pub fn as_strict_int(value: &Value, name: &str) -> Result<i128, Error> {
    if value.kind() == ValueKind::Bool {
        return Ok(i128::from(value.is_true()));
    }
    if value.is_integer() {
        return i128::try_from(value.clone());
    }
    Err(Error::new(
        ErrorKind::InvalidOperation,
        format!("{name}: expected an integer, got {}", value.kind()),
    ))
}

/// Jinja2's `int(value, default=0, base=10)` filter.
pub fn int_filter(
    state: &State,
    value: &Value,
    args: &[Value],
    kwargs: Kwargs,
) -> Result<Value, Error> {
    if args.len() > 2 {
        return Err(Error::from(ErrorKind::TooManyArguments));
    }
    let default = take_arg(args, &kwargs, 0, "default")?.unwrap_or_else(|| Value::from(0i64));
    let base = take_arg(args, &kwargs, 1, "base")?;
    kwargs.assert_all_used()?;

    if value.is_undefined() {
        StringInput::new(state, value)?;
        return Ok(default);
    }
    match value.kind() {
        ValueKind::Bool => Ok(Value::from(i64::from(value.is_true()))),
        ValueKind::Number => {
            if value.is_integer() {
                Ok(value.clone())
            } else {
                let f = f64::try_from(value.clone())?;
                Ok(float_to_int_value(f).unwrap_or(default))
            }
        }
        ValueKind::String => {
            let s = value.as_str().unwrap_or_default();
            let base = match base {
                Some(ref b) => as_strict_int(b, "base")
                    .ok()
                    .and_then(|n| u32::try_from(n).ok())
                    .filter(|&n| n == 0 || (2..=36).contains(&n)),
                None => Some(10),
            };
            if let Some(base) = base
                && let Some(parsed) = parse_py_int(s, base)
            {
                return Ok(parsed);
            }
            Ok(parse_py_float(s)
                .and_then(float_to_int_value)
                .unwrap_or(default))
        }
        _ => Ok(default),
    }
}

/// Jinja2's `float(value, default=0.0)` filter.
pub fn float_filter(
    state: &State,
    value: &Value,
    args: &[Value],
    kwargs: Kwargs,
) -> Result<Value, Error> {
    if args.len() > 1 {
        return Err(Error::from(ErrorKind::TooManyArguments));
    }
    let default = take_arg(args, &kwargs, 0, "default")?.unwrap_or_else(|| Value::from(0.0f64));
    kwargs.assert_all_used()?;

    if value.is_undefined() {
        StringInput::new(state, value)?;
        return Ok(default);
    }
    match value.kind() {
        ValueKind::Bool => Ok(Value::from(if value.is_true() { 1.0 } else { 0.0 })),
        ValueKind::Number => Ok(f64::try_from(value.clone()).map_or(default, Value::from)),
        ValueKind::String => {
            Ok(parse_py_float(value.as_str().unwrap_or_default()).map_or(default, Value::from))
        }
        _ => Ok(default),
    }
}

/// Jinja2's `round(value, precision=0, method='common')` filter.
pub fn round_filter(value: &Value, args: &[Value], kwargs: Kwargs) -> Result<Value, Error> {
    if args.len() > 2 {
        return Err(Error::from(ErrorKind::TooManyArguments));
    }
    let precision = match take_arg(args, &kwargs, 0, "precision")? {
        Some(v) => {
            let n = as_strict_int(&v, "precision")?;
            i32::try_from(n).map_err(|_| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    format!("precision out of range: {n}"),
                )
            })?
        }
        None => 0,
    };
    let method = match take_arg(args, &kwargs, 1, "method")? {
        Some(v) => match v.as_str() {
            Some("common") => RoundMethod::Common,
            Some("ceil") => RoundMethod::Ceil,
            Some("floor") => RoundMethod::Floor,
            _ => {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "method must be common, ceil or floor",
                ));
            }
        },
        None => RoundMethod::Common,
    };
    kwargs.assert_all_used()?;

    if value.kind() == ValueKind::Bool {
        let int_val = Value::from(i64::from(value.is_true()));
        return match method {
            RoundMethod::Common => Ok(round_int_common(&int_val, precision)),
            RoundMethod::Ceil | RoundMethod::Floor => {
                round_float(f64::from(u8::from(value.is_true())), precision, method)
            }
        };
    }
    if value.kind() == ValueKind::Number {
        if value.is_integer() {
            return match method {
                RoundMethod::Common => Ok(round_int_common(value, precision)),
                RoundMethod::Ceil | RoundMethod::Floor => {
                    round_float(f64::try_from(value.clone())?, precision, method)
                }
            };
        }
        return round_float(f64::try_from(value.clone())?, precision, method);
    }
    Err(Error::new(
        ErrorKind::InvalidOperation,
        format!("cannot round value ({})", value.kind()),
    ))
}

fn float_to_int_value(f: f64) -> Option<Value> {
    if !f.is_finite() {
        return None;
    }
    let t = f.trunc();
    // `i128::MAX as f64` rounds up to 2^127, so use strict upper bound `< 2^127`.
    const TWO_127: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;
    const TWO_128: f64 = 340_282_366_920_938_463_463_374_607_431_768_211_456.0;
    if (-TWO_127..TWO_127).contains(&t) {
        Some(int_value_from_i128(t as i128))
    } else if (TWO_127..TWO_128).contains(&t) {
        Some(Value::from(t as u128))
    } else {
        None
    }
}

fn int_value_from_i128(n: i128) -> Value {
    i64::try_from(n).map_or_else(|_| Value::from(n), Value::from)
}

fn int_value_from_u128(n: u128) -> Value {
    if let Ok(i) = i64::try_from(n) {
        Value::from(i)
    } else if let Ok(u) = u64::try_from(n) {
        Value::from(u)
    } else {
        Value::from(n)
    }
}

fn parse_py_int(s: &str, base: u32) -> Option<Value> {
    let s = s.trim_matches(is_py_space);
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };

    let (radix, body, had_prefix) = match base {
        0 => {
            if let Some(r) = rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")) {
                (2, r, true)
            } else if let Some(r) = rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")) {
                (8, r, true)
            } else if let Some(r) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
                (16, r, true)
            } else {
                let clean = strip_int_underscores(rest, false)?;
                if clean.starts_with('0') && clean.bytes().any(|b| b != b'0') {
                    return None;
                }
                (10, rest, false)
            }
        }
        2 => match rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")) {
            Some(r) => (2, r, true),
            None => (2, rest, false),
        },
        8 => match rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")) {
            Some(r) => (8, r, true),
            None => (8, rest, false),
        },
        16 => match rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
            Some(r) => (16, r, true),
            None => (16, rest, false),
        },
        r => (r, rest, false),
    };

    let digits = strip_int_underscores(body, had_prefix)?;
    // Reject leading `+` / `-` inside `from_str_radix` (e.g. `0x+1`).
    if !digits.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return None;
    }
    let mag = u128::from_str_radix(&digits, radix).ok()?;
    if neg {
        if mag == 0 {
            Some(Value::from(0i64))
        } else if mag == (i128::MAX as u128) + 1 {
            Some(Value::from(i128::MIN))
        } else {
            let signed = i128::try_from(mag).ok()?.checked_neg()?;
            Some(int_value_from_i128(signed))
        }
    } else {
        Some(int_value_from_u128(mag))
    }
}

fn strip_int_underscores(s: &str, allow_leading: bool) -> Option<Cow<'_, str>> {
    if s.is_empty() {
        return None;
    }
    if !s.contains('_') {
        return Some(Cow::Borrowed(s));
    }
    if (!allow_leading && s.starts_with('_')) || s.ends_with('_') || s.contains("__") {
        return None;
    }
    Some(Cow::Owned(s.replace('_', "")))
}

fn parse_py_float(s: &str) -> Option<f64> {
    let s = s.trim_matches(is_py_space);
    if s.is_empty() {
        return None;
    }
    if !s.contains('_') {
        return s.parse::<f64>().ok();
    }
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'_' {
            let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
            let next_digit = i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
            if !(prev_digit && next_digit) {
                return None;
            }
        }
    }
    s.replace('_', "").parse::<f64>().ok()
}

fn round_int_common(value: &Value, precision: i32) -> Value {
    if precision >= 0 {
        return value.clone();
    }
    let exp = precision.unsigned_abs();
    if exp >= 39 {
        return Value::from(0i64);
    }
    let scale = 10u128.pow(exp);
    if let Ok(v) = i128::try_from(value.clone()) {
        let neg = v < 0;
        let mag = v.unsigned_abs();
        let Some(rounded_mag) = round_u128_ties_even(mag, scale) else {
            return value.clone();
        };
        if neg {
            if rounded_mag == (i128::MAX as u128) + 1 {
                Value::from(i128::MIN)
            } else if let Ok(s) = i128::try_from(rounded_mag) {
                int_value_from_i128(-s)
            } else {
                value.clone()
            }
        } else {
            int_value_from_u128(rounded_mag)
        }
    } else if let Ok(mag) = u128::try_from(value.clone()) {
        round_u128_ties_even(mag, scale).map_or_else(|| value.clone(), int_value_from_u128)
    } else {
        value.clone()
    }
}

fn round_u128_ties_even(mag: u128, scale: u128) -> Option<u128> {
    let q = mag / scale;
    let rem = mag % scale;
    let half = scale / 2;
    let round_up = rem > half || (rem == half && (q & 1) == 1);
    q.checked_add(u128::from(round_up))?.checked_mul(scale)
}

fn round_float(val: f64, precision: i32, method: RoundMethod) -> Result<Value, Error> {
    if !val.is_finite() {
        return match method {
            RoundMethod::Common => Ok(Value::from(val)),
            RoundMethod::Ceil | RoundMethod::Floor => Err(Error::new(
                ErrorKind::InvalidOperation,
                "cannot round non-finite float with ceil or floor",
            )),
        };
    }
    if precision == 0 {
        let r = match method {
            RoundMethod::Common => val.round_ties_even(),
            RoundMethod::Ceil => normalize_zero(val.ceil()),
            RoundMethod::Floor => normalize_zero(val.floor()),
        };
        return Ok(Value::from(r));
    }
    if precision > 0 {
        let scale = pow10_f64(precision as u32);
        if !scale.is_finite() {
            return Ok(Value::from(val));
        }
        let scaled = val * scale;
        if !scaled.is_finite() {
            return Ok(Value::from(val));
        }
        // `10^k` is exact in `f64` for `k <= 22`, so `scaled + err` equals `val * 10^k` exactly.
        let err = if precision <= 22 {
            val.mul_add(scale, -scaled)
        } else {
            0.0
        };
        let r = apply_round_with_err(scaled, err, method) / scale;
        return Ok(Value::from(if matches!(method, RoundMethod::Common) {
            r
        } else {
            normalize_zero(r)
        }));
    }
    let neg_p = precision.unsigned_abs();
    let scale = pow10_f64(neg_p);
    if !scale.is_finite() {
        return Ok(Value::from(match method {
            RoundMethod::Common => 0.0f64.copysign(val),
            RoundMethod::Ceil | RoundMethod::Floor => 0.0,
        }));
    }
    let q = val / scale;
    let err = if neg_p <= 22 {
        (-scale).mul_add(q, val)
    } else {
        0.0
    };
    let r = apply_round_with_err(q, err, method) * scale;
    Ok(Value::from(if matches!(method, RoundMethod::Common) {
        r
    } else {
        normalize_zero(r)
    }))
}

fn apply_round_with_err(x: f64, err: f64, method: RoundMethod) -> f64 {
    match method {
        RoundMethod::Common => {
            if x.fract().abs() == 0.5 && err != 0.0 {
                (x + 0.25_f64.copysign(err)).round_ties_even()
            } else {
                x.round_ties_even()
            }
        }
        RoundMethod::Ceil => {
            let c = x.ceil();
            if x.fract() == 0.0 && err > 0.0 {
                c + 1.0
            } else {
                c
            }
        }
        RoundMethod::Floor => {
            let f = x.floor();
            if x.fract() == 0.0 && err < 0.0 {
                f - 1.0
            } else {
                f
            }
        }
    }
}

fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn pow10_f64(mut exp: u32) -> f64 {
    if exp > 308 {
        return f64::INFINITY;
    }
    let mut base = 10.0_f64;
    let mut acc = 1.0_f64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc *= base;
        }
        exp >>= 1;
        if exp > 0 {
            base *= base;
        }
    }
    acc
}
