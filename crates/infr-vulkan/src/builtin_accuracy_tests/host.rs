//! The correctly rounded binary32 values the measurements compare a GPU with, and the integer
//! checks that prove them.
//!
//! - `a / b` and `sqrt(x)`: Rust's `f32` `/` and `f32::sqrt` are IEEE 754 `roundTiesToEven`
//!   operations, so they ARE the reference. [`is_nearest_quotient`] and [`is_nearest_sqrt`]
//!   check that without floating point: a result is nearest where the exact value lies between
//!   the midpoints to its two neighbours, decided by multiplying those midpoints out as integers
//!   (`lo·b <= a <= hi·b`, `lo² <= x <= hi²`).
//! - `1 / sqrt(x)`: no IEEE operation, and rounding twice in binary32 misses. [`rsqrt`] takes
//!   `1.0 / sqrt(x)` in `f64` and rounds that to binary32. That this is correctly rounded on
//!   EVERY positive binary32 is shown by a test, not by an error bound:
//!   `rsqrt_is_correctly_rounded_on_every_input` checks each `x` in [1, 4) with
//!   [`is_nearest_rsqrt`] (`mid²·x` against 1, in integers), and every other positive binary32
//!   is one of those times a power of 4 (the subnormals included), which scales the `f64`
//!   operations and the normal binary32 result exactly.
//! - `exp`, `ln`, `tanh`: `infr_core::math`, correctly rounded on every binary32 input by its
//!   exhaustive test (`docs/internals/math.md`).

use std::cmp::Ordering;

/// A non-negative finite binary value as `(m, e)` with the value `m·2^e`, `m` odd or zero.
fn parts(v: f64) -> (u128, i32) {
    assert!(v.is_finite() && v >= 0.0);
    let bits = v.to_bits();
    let exp = (bits >> 52) as i32;
    let frac = u128::from(bits & ((1 << 52) - 1));
    let (m, e) = if exp == 0 {
        (frac, -1074)
    } else {
        (frac | (1 << 52), exp - 1075)
    };
    if m == 0 {
        return (0, 0);
    }
    let z = m.trailing_zeros();
    (m >> z, e + z as i32)
}

fn times(a: (u128, i32), b: (u128, i32)) -> (u128, i32) {
    (a.0.checked_mul(b.0).expect("fits 128 bits"), a.1 + b.1)
}

/// Compare two dyadics `m·2^e`.
fn compare(a: (u128, i32), b: (u128, i32)) -> Ordering {
    if a.0 == 0 || b.0 == 0 {
        return a.0.cmp(&b.0);
    }
    let top = |v: (u128, i32)| 128 - v.0.leading_zeros() as i32 + v.1;
    // With equal top bits, the shift below keeps the shifted mantissa as long as the other one.
    top(a).cmp(&top(b)).then_with(|| {
        if a.1 >= b.1 {
            (a.0 << (a.1 - b.1)).cmp(&b.0)
        } else {
            a.0.cmp(&(b.0 << (b.1 - a.1)))
        }
    })
}

/// A non-negative binary32 as an `f64`, infinity standing for the next binade, `2^128`.
pub(super) fn widen(v: f32) -> f64 {
    if v.is_infinite() {
        2f64.powi(128).copysign(f64::from(v))
    } else {
        f64::from(v)
    }
}

/// The midpoints between the non-negative `v` and its neighbours, both exact in `f64`. Zero's
/// lower midpoint is zero.
fn midpoints(v: f32) -> (f64, f64) {
    let here = widen(v);
    let low = if v == 0.0 {
        0.0
    } else {
        (widen(v.next_down()) + here) / 2.0
    };
    let high = if v.is_infinite() {
        f64::MAX
    } else {
        (here + widen(v.next_up())) / 2.0
    };
    (low, high)
}

/// Whether `value` (given by `cmp(mid)`: how the exact value compares with `mid`) rounds to the
/// non-negative `r`, ties to even.
fn rounds_to(r: f32, cmp: impl Fn((u128, i32)) -> Ordering) -> bool {
    let (low, high) = midpoints(r);
    let even = r.to_bits() & 1 == 0;
    let above_low = r == 0.0
        || match cmp(parts(low)) {
            Ordering::Greater => true,
            Ordering::Equal => even,
            Ordering::Less => false,
        };
    let below_high = r.is_infinite()
        || match cmp(parts(high)) {
            Ordering::Less => true,
            Ordering::Equal => even,
            Ordering::Greater => false,
        };
    above_low && below_high
}

/// Whether `q` is the correctly rounded `a / b`, for finite `a` and finite non-zero `b`.
pub(super) fn is_nearest_quotient(a: f32, b: f32, q: f32) -> bool {
    assert!(a.is_finite() && b.is_finite() && b != 0.0);
    if q.is_nan() || q.is_sign_negative() != (a.is_sign_negative() != b.is_sign_negative()) {
        return false;
    }
    let (a, b) = (parts(f64::from(a.abs())), parts(f64::from(b.abs())));
    // value <=> mid is a <=> mid·b.
    rounds_to(q.abs(), |mid| compare(a, times(mid, b)))
}

/// Whether `r` is the correctly rounded square root of the positive finite `x`.
pub(super) fn is_nearest_sqrt(x: f32, r: f32) -> bool {
    assert!(x.is_finite() && x > 0.0);
    let x = parts(f64::from(x));
    r.is_sign_positive() && !r.is_nan() && rounds_to(r, |mid| compare(x, times(mid, mid)))
}

/// Whether `r` is the correctly rounded `1 / sqrt(x)`, for positive finite `x`.
pub(super) fn is_nearest_rsqrt(x: f32, r: f32) -> bool {
    assert!(x.is_finite() && x > 0.0);
    // The value against `mid` is `1` against `mid²·x`.
    let x = parts(f64::from(x));
    r.is_sign_positive()
        && !r.is_nan()
        && rounds_to(r, |mid| compare((1, 0), times(times(mid, mid), x)))
}

/// The correctly rounded `1 / sqrt(x)` for positive `x` (module doc).
pub(super) fn rsqrt(x: f32) -> f32 {
    (1.0 / f64::from(x).sqrt()) as f32
}
