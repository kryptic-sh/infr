//! `ln`, `ln_1p`, `ln_f64`, and the natural-log core they share with `powf`.
//!
//! **Method** (Tang's table-driven logarithm, ACM TOMS 16, 1990, with CORE-MATH's
//! fast-then-accurate structure): for a positive binary64 `u` with at most 33 significant bits,
//! `u = 2^e * m` with `m` in `[1, 2)`. The top 7 bits of `m`'s fraction pick interval `i`; for
//! `i >= 64` (`m >= 1.5`) `m` is halved and `e` raised, so `m` lies in `[0.75, 1.5)` and values
//! near 1 from either side keep `e = 0`. With `R_i` a 20-bit approximation of `1/m`, `m*R_i` is
//! exact (33 + 20 bits) and so is `z = m*R_i - 1` (Sterbenz), `|z| < 1/126`. Then
//! `ln u = e*ln 2 - ln R_i + ln(1 + z)`. The two intervals touching 1 have `R_i = 1`, so for `u`
//! near 1 the result is the polynomial alone and keeps full relative accuracy.
//!
//! **Fast path error bound.** `e*LN2_1 + L_i` is formed exactly (TwoSum); the remaining parts
//! (`e*LN2_2`, `L_i`'s low half, the polynomial) are added into its low half, and one final
//! addition rounds. `ln(1 + z)`'s Taylor polynomial to degree 9 leaves `|z|^10/10`, under
//! `2^-62` relative to `|z|`, and costs about `2^-52` relative to evaluate. Outside the two
//! intervals touching 1 the result is at least `ln(1 + 1/256)` in magnitude and the parts it is
//! summed from are at most twice the result, so the relative error stays below `2^-51`; the
//! allowance [`LN_EPS`] has a margin of 4 over it.
//!
//! **Accurate path.** The same decomposition in double-double, `ln(1 + z)` to degree 17
//! (remainder below `2^-118` relative): relative error below `2^-100`. `ln x` is irrational for
//! binary32 `x != 1` (Lindemann), so no input is an exact rounding boundary.
//!
//! **`ln_f64`.** Accepts arbitrary positive binary64 inputs (scaling subnormals into the normal
//! range) and evaluates the same decomposition in double-double using `two_prod` so full
//! 53-bit significands and 11-bit exponents keep ~100 bits before rounding once to binary64.

use super::dd::{Dd, dd_to_f32, exp2i, horner, horner_dd, round_if_clear, two_prod, two_sum};
use super::tables::{LN2_1, LN2_2, LN2_3, LOG_L, LOG_R, LOG1P_C};
use super::{NAN, NAN_F64};

/// The fast paths' relative error allowance.
pub(super) const LN_EPS: f64 = exp2i(-49);

/// Below this magnitude `ln_1p` evaluates `ln(1 + x)` as the polynomial in `x` directly; at or
/// above it `1 + x` is exact in binary64 with at most 33 significant bits (up to
/// [`LN1P_BIG`]).
const LN1P_SMALL: f32 = exp2i(-8) as f32;
/// From here on `ln_1p(x) = ln(x) + ln(1 + 1/x)`: `1 + x` would need more significant bits than
/// the table reduction keeps exact.
const LN1P_BIG: f32 = exp2i(24) as f32;

/// `(e, i, z)`: `u = 2^e * m`, interval `i`, and the exact reduced argument `z = m*R_i - 1`.
#[inline]
fn decompose(u: f64) -> (i32, usize, f64) {
    let bits = u.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let i = ((bits >> 45) & 127) as usize;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if i >= 64 {
        m *= 0.5;
        e += 1;
    }
    (e, i, m * LOG_R[i] - 1.0)
}

/// `ln(1 + z)` for `|z| < 1/126`, degree 9, binary64.
#[inline]
fn log1p_poly(z: f64) -> f64 {
    z * horner(z, &LOG1P_C[1..10])
}

/// `ln(u) + c` in binary64 for a positive normal binary64 `u` with at most 33 significant bits
/// and a tiny correction `c` (`|c| < 2^-23`).
#[inline]
pub(super) fn ln_fast(u: f64, c: f64) -> f64 {
    let (e, i, z) = decompose(u);
    let ef = e as f64;
    let (lh, ll) = LOG_L[i];
    let s = two_sum(ef * LN2_1, lh);
    s.hi + (s.lo + (ef * LN2_2 + ll) + log1p_poly(z) + c)
}

/// `ln(u)` in double-double, `u` as for [`ln_fast`].
pub(super) fn ln_dd(u: f64) -> Dd {
    let (e, i, z) = decompose(u);
    let ef = e as f64;
    let zd = Dd::new(z, 0.0);
    let p = zd.mul(horner_dd(zd, &LOG1P_C[1..18]));
    two_sum(ef * LN2_1, ef * LN2_2)
        .add_f(ef * LN2_3)
        .add(Dd::from_pair(LOG_L[i]))
        .add(p)
}

/// `ln(u)` as a double-double to about `2^-66` relative, cheaply, for `powf`'s fast path:
/// `z - z^2/2` is formed exactly and only the tail `z^3 * (...)` (to degree 12) is rounded.
pub(super) fn ln_pow_fast(u: f64) -> Dd {
    let (e, i, z) = decompose(u);
    let ef = e as f64;
    let h = two_prod(z, z);
    let lead = two_sum(z, -0.5 * h.hi).add_f(-0.5 * h.lo);
    let tail = z * z * z * horner(z, &LOG1P_C[3..13]);
    two_sum(ef * LN2_1, ef * LN2_2)
        .add_f(ef * LN2_3)
        .add(Dd::from_pair(LOG_L[i]))
        .add(lead)
        .add_f(tail)
}

/// `ln(x)` for binary32 `x`, correctly rounded (ties to even): NaN for NaN and negative `x`,
/// `-inf` at `±0`, `+inf` at `+inf`, `+0` at 1. See the module doc.
#[inline]
pub fn ln(x: f32) -> f32 {
    if x.is_nan() {
        return NAN;
    }
    if x < 0.0 {
        return NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x == f32::INFINITY {
        return x;
    }
    let u = x as f64;
    let y = ln_fast(u, 0.0);
    match round_if_clear(y, abs(y) * LN_EPS) {
        Some(v) => v,
        None => ln_accurate(u),
    }
}

/// `ln(1 + x)` for binary32 `x`, correctly rounded (ties to even): NaN for NaN and `x < -1`,
/// `-inf` at -1, `+inf` at `+inf`, `±0` at `±0`.
///
/// Three regimes. `|x| <` `LN1P_SMALL`: the polynomial in `x` itself (the interval of 1 in
/// [`ln`]'s table, with `z = x`). Up to `LN1P_BIG`: `1 + x` is exact in binary64 with at most
/// 33 significant bits, so [`ln`]'s reduction applies to it unchanged. Beyond: `ln(x) + ln(1 +
/// 1/x)`, the second term (below `2^-24`) as `c - c^2/2` in the fast path and to degree 3 in
/// double-double in the accurate one. Error bounds and the allowance are [`ln`]'s;
/// `ln(1 + x)` is irrational for binary32 `x != 0`.
#[inline]
pub fn ln_1p(x: f32) -> f32 {
    if x.is_nan() {
        return NAN;
    }
    if x == 0.0 {
        return x;
    }
    if x < -1.0 {
        return NAN;
    }
    if x == -1.0 {
        return f32::NEG_INFINITY;
    }
    if x == f32::INFINITY {
        return x;
    }
    let y = ln_1p_fast(x);
    match round_if_clear(y, abs(y) * LN_EPS) {
        Some(v) => v,
        None => ln_1p_accurate(x),
    }
}

/// [`ln_1p`]'s binary64 value for finite `x > -1`, `x != 0`.
#[inline]
pub(super) fn ln_1p_fast(x: f32) -> f64 {
    let xd = x as f64;
    if abs(xd) < LN1P_SMALL as f64 {
        log1p_poly(xd)
    } else if x < LN1P_BIG {
        ln_fast(1.0 + xd, 0.0)
    } else {
        ln_1p_big(xd)
    }
}

/// [`ln_1p_fast`] from `LN1P_BIG` up, kept out of line. Inlined, a baseline x86-64 build of
/// `ln_1p` took about 2.5 times as long per call as a native one on inputs that never reach this
/// branch, and out of line the two are level (docs/internals/math.md); the compiler presumably computed
/// the branch's division speculatively.
#[cold]
#[inline(never)]
fn ln_1p_big(xd: f64) -> f64 {
    let c = 1.0 / xd;
    ln_fast(xd, c - 0.5 * c * c)
}

/// [`ln`]'s accurate path, kept out of line.
#[cold]
#[inline(never)]
fn ln_accurate(u: f64) -> f32 {
    dd_to_f32(ln_dd(u))
}

/// [`ln_1p`]'s accurate path for a finite `x > -1`, `x != 0`, kept out of line.
#[cold]
#[inline(never)]
fn ln_1p_accurate(x: f32) -> f32 {
    let xd = x as f64;
    let d = if abs(xd) < LN1P_SMALL as f64 {
        let zd = Dd::new(xd, 0.0);
        zd.mul(horner_dd(zd, &LOG1P_C[1..18]))
    } else if x < LN1P_BIG {
        ln_dd(1.0 + xd)
    } else {
        let c = Dd::new(1.0, 0.0).div(Dd::new(xd, 0.0));
        ln_dd(xd).add(c.mul(horner_dd(c, &LOG1P_C[1..4])))
    };
    dd_to_f32(d)
}

/// `|v|` by clearing the sign bit.
#[inline]
pub(super) fn abs(v: f64) -> f64 {
    f64::from_bits(v.to_bits() & !(1u64 << 63))
}

/// `ln(x)` for binary64 `x`: [`NAN_F64`] for NaN and negative `x`, `-inf` at `±0`, `+inf` at
/// `+inf`, `+0` at `1`.
///
/// Uses only deterministic IEEE 754 binary64 `+ - * /` and bit operations (no platform `libm`, no
/// `mul_add`), reducing `x` with `LOG_R` and `LOG_L` in double-double arithmetic via Dekker's
/// `two_prod` so full 53-bit inputs evaluate to ~100 bits before rounding once to binary64.
pub fn ln_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return NAN_F64;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return x;
    }
    if x == 1.0 {
        return 0.0;
    }
    let mut u = x;
    let mut e_adj = 0i32;
    if (u.to_bits() >> 52) & 0x7ff == 0 {
        // Subnormal binary64: scale into the normal range before extracting exponent and interval.
        u *= exp2i(54);
        e_adj = -54;
    }
    let bits = u.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i32 - 1023 + e_adj;
    let i = ((bits >> 45) & 127) as usize;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if i >= 64 {
        m *= 0.5;
        e += 1;
    }
    // `m * LOG_R[i]` is exact as a double-double (`0.75 <= m < 1.5`, `LOG_R[i]` in `(0.66, 1.34)`),
    // and `p.hi - 1.0` is exact by Sterbenz's lemma (`0.99 < p.hi < 1.01`).
    let p = two_prod(m, LOG_R[i]);
    let zd = two_sum(p.hi - 1.0, p.lo);
    let poly = zd.mul(horner_dd(zd, &LOG1P_C[1..18]));
    let ef = e as f64;
    // `|ef| <= 1074` (11 bits) and `LN2_1` has 44 significant bits, so `two_prod` keeps the
    // product exact across the entire binary64 exponent range.
    let eln2 = two_prod(ef, LN2_1)
        .add(two_prod(ef, LN2_2))
        .add_f(ef * LN2_3);
    let d = eln2.add(Dd::from_pair(LOG_L[i])).add(poly);
    d.hi + d.lo
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_f64_matches_reference_and_handles_edge_cases() {
        // Exact identity at 1.0 (+0.0, not -0.0).
        assert_eq!(ln_f64(1.0).to_bits(), 0.0f64.to_bits());

        // Zeros and +inf.
        assert_eq!(ln_f64(0.0).to_bits(), f64::NEG_INFINITY.to_bits());
        assert_eq!(ln_f64(-0.0).to_bits(), f64::NEG_INFINITY.to_bits());
        assert_eq!(ln_f64(f64::INFINITY).to_bits(), f64::INFINITY.to_bits());

        // Negative values and all NaN flavors return the canonical binary64 NaN.
        let canon_nan = NAN_F64.to_bits();
        for bad in [
            -1.0,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
            f64::from_bits(0x7ff0_0000_0000_0001),
            f64::from_bits(0xfff1_2345_6789_abcd),
        ] {
            assert_eq!(ln_f64(bad).to_bits(), canon_nan, "bad input {bad:?}");
        }

        // Exact e -> 1.0 within < 1e-15.
        assert!((ln_f64(std::f64::consts::E) - 1.0).abs() < 1e-15);

        // All powers of 2 across the full binary64 exponent range (subnormals included).
        for exp in -1074i32..=1023 {
            let x = if exp < -1022 {
                f64::from_bits(1u64 << (exp + 1074))
            } else {
                f64::from_bits(((exp + 1023) as u64) << 52)
            };
            let got = ln_f64(x);
            let want = (exp as f64) * std::f64::consts::LN_2;
            let tol = if exp == 0 { 0.0 } else { 1e-14 * want.abs() };
            assert!((got - want).abs() <= tol, "2^{exp}: got {got}, want {want}");
        }

        // Large/small positives, near-1 boundaries, and dense sweep across magnitudes.
        let mut samples = vec![
            f64::from_bits(1),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::MIN_POSITIVE,
            f64::MAX,
            1.0 - f64::EPSILON * 0.5,
            1.0 + f64::EPSILON,
            1.0 + 1.0 / 128.0,
            1.5 - f64::EPSILON,
            0.75 - f64::EPSILON * 0.5,
            0.75,
            1.5,
            10.0,
            1e-100,
            1e100,
            1e-300,
            1e300,
        ];
        let mut rng = rngr::XorShift64::new(0x9E37_79B9_7F4A_7C15);
        for _ in 0..10_000 {
            // Random finite positive binary64 across all normal and subnormal exponents.
            let raw = rng.next_u64() & 0x7fff_ffff_ffff_ffff;
            let v = f64::from_bits(raw);
            if v > 0.0 && v.is_finite() && v != 1.0 {
                samples.push(v);
            }
        }
        for x in samples {
            let got = ln_f64(x);
            let want = x.ln();
            let err = (got - want).abs();
            let tol = 1e-14 * want.abs();
            assert!(
                err <= tol,
                "x={x:e} ({:016x}): got={got}, want={want}, err={err:e}",
                x.to_bits()
            );
        }
    }
}
