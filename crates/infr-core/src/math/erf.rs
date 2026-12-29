//! `erf` and `gelu_erf`, deterministic across platforms via binary64 Chebyshev polynomials.
//!
//! Uses only binary64/binary32 `+ - * /`, comparisons, conversions, and [`super::exp::exp_fast`]
//! (no platform `libm`, no `mul_add`) so every SIMD tier and every target computes identical bits
//! (`max_f32_ulp = 0` against `erff` across `[-10, 10]`).

use super::NAN;
use super::exp::exp_fast;

/// `erf(x)/x` on `u = x^2 in [0, 0.25]` (`t = 8 * u - 1 in [-1, 1]`).
const ERF_SMALL: [f64; 12] = [
    1.0830752376761712,
    -0.043642058886687894,
    0.0016130716680666896,
    -4.7623369495486394e-05,
    1.1516037599526839e-06,
    -2.3471653435673073e-08,
    4.1272141260151324e-10,
    -7.507180062778692e-12,
    9.710750722054702e-14,
    9.000207986294602e-13,
    -1.4210854715202004e-14,
    -2.6526928801710404e-13,
];

/// `erfc(|x|) * exp(x^2)` on `|x| in [0.5, 2.0]` (`t = (|x| - 1.25) / 0.75 in [-1, 1]`).
const ERFC_MID: [f64; 17] = [
    0.36782291645236165,
    -0.15661640697344195,
    0.060072508966778,
    -0.021185834511618984,
    0.006964533221172588,
    -0.0021551127944320755,
    0.0006323772160552464,
    -0.00017697074524761677,
    4.7450597865673176e-05,
    -1.2235499499473776e-05,
    3.0438450444592036e-06,
    -7.331156066836073e-07,
    1.7111637576175888e-07,
    -3.8100920554811245e-08,
    8.364020900711802e-09,
    -2.200440182160158e-09,
    4.720411251422346e-10,
];

/// `erfc(|x|) * exp(x^2)` on `|x| in [2.0, 4.5]` (`t = (|x| - 3.25) / 1.25 in [-1, 1]`).
const ERFC_HI: [f64; 16] = [
    0.16633534842680306,
    -0.05899925290145703,
    0.020214517007132442,
    -0.006709904885189685,
    0.0021630970624465645,
    -0.000678657731526467,
    0.00020759778838182197,
    -6.201105679282115e-05,
    1.8111275882359834e-05,
    -5.179314592262951e-06,
    1.455073016298769e-06,
    -4.000071434084873e-07,
    1.0394576577255066e-07,
    -2.7647522493623455e-08,
    9.712724846622223e-09,
    -2.4741027004893112e-09,
];

#[inline(always)]
fn eval_poly(coeffs: &[f64], t: f64) -> f64 {
    let mut acc = 0.0;
    let mut i = coeffs.len();
    while i > 0 {
        i -= 1;
        acc = acc * t + coeffs[i];
    }
    acc
}

/// Error function `erf(x)` for binary32 `x`: `±0.0` preserved, `±inf -> ±1.0`, `NaN -> NAN`.
#[inline]
pub fn erf(x: f32) -> f32 {
    erf_lane(x)
}

/// [`erf`], for inlining into slice loops.
#[inline(always)]
pub(super) fn erf_lane(x: f32) -> f32 {
    if x.is_nan() {
        return NAN;
    }
    if x == 0.0 {
        return x;
    }
    let ax = f32::from_bits(x.to_bits() & 0x7fff_ffff);
    if ax >= 4.5 {
        return if x > 0.0 { 1.0 } else { -1.0 };
    }
    let xf = x as f64;
    let af = ax as f64;
    let y = if af <= 0.5 {
        let t = 8.0 * (af * af) - 1.0;
        xf * eval_poly(&ERF_SMALL, t)
    } else if af <= 2.0 {
        let t = (af - 1.25) / 0.75;
        let r = eval_poly(&ERFC_MID, t) * exp_fast(-(af * af));
        if x > 0.0 { 1.0 - r } else { r - 1.0 }
    } else {
        let t = (af - 3.25) / 1.25;
        let r = eval_poly(&ERFC_HI, t) * exp_fast(-(af * af));
        if x > 0.0 { 1.0 - r } else { r - 1.0 }
    };
    y as f32
}

/// `1 / sqrt(2)` in binary32, matching `ggml`'s `SQRT_2_INV`.
const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Exact GELU using [`erf`]: `0.5 * x * (1.0 + erf(x / sqrt(2)))` (`ggml_gelu_erf`).
/// At `-inf` the expression is `-inf * 0`, NaN, returned as [`NAN`].
#[inline]
pub fn gelu_erf(x: f32) -> f32 {
    gelu_erf_lane(x)
}

/// [`gelu_erf`], for inlining into slice loops.
#[inline(always)]
pub(super) fn gelu_erf_lane(x: f32) -> f32 {
    let y = 0.5 * x * (1.0 + erf_lane(x * FRAC_1_SQRT_2));
    if y.is_nan() { NAN } else { y }
}
