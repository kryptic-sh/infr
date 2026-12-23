//! What an output is held to: the f64 reference over the rounded operands, and the ulp a narrow
//! store adds to the bound.

use super::*;

/// The roundings a Linear's descriptor puts on its operands: `(activation, weight)`.
pub(super) fn operand_roundings(prec: &Precision) -> Result<(Round, Round), String> {
    let Precision::Linear { act, weight, .. } = *prec else {
        return Err(format!("{prec:?} is not a Linear's precision"));
    };
    let act = match act {
        Act::F32 => Round::None,
        Act::F16 => Round::F16,
        Act::Bf16 => Round::Bf16,
        Act::Int8 { .. } | Act::Fp8 => {
            return Err(format!(
                "{act:?} activations are not a float case (plan 23 S5e)"
            ));
        }
    };
    let weight = match weight {
        Weight::F32 | Weight::Widened => Round::None,
        Weight::F16 { .. } => Round::F16,
        Weight::Bf16 { .. } => Round::Bf16,
        Weight::Int8Codes { .. } | Weight::Fp8 => {
            return Err(format!("{weight:?} is not a float weight (plan 23 S5e)"));
        }
    };
    Ok((act, weight))
}

/// The f64 reference of `x · wᵀ` over the operands `prec` rounds, and each output's `Σ|t_i|`, for
/// `m × k` activations against an `n × k` weight.
pub(super) fn reference_n(
    prec: &Precision,
    x: &[f32],
    w: &[f32],
    (m, k, n): (usize, usize, usize),
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let (ra, rw) = operand_roundings(prec)?;
    let x: Vec<f64> = x
        .iter()
        .map(|&v| f64::from(emulate::round(ra, v)))
        .collect();
    let w: Vec<f64> = w
        .iter()
        .map(|&v| f64::from(emulate::round(rw, v)))
        .collect();
    let (mut want, mut mag) = (Vec::with_capacity(m * n), Vec::with_capacity(m * n));
    for r in 0..m {
        for o in 0..n {
            let (mut sum, mut abs) = (0.0f64, 0.0f64);
            for (a, b) in x[r * k..(r + 1) * k].iter().zip(&w[o * k..(o + 1) * k]) {
                sum += a * b;
                abs += (a * b).abs();
            }
            want.push(sum);
            mag.push(abs);
        }
    }
    Ok((want, mag))
}

/// [`reference_n`] for the default width [`N`].
pub(super) fn reference(
    prec: &Precision,
    x: &[f32],
    w: &[f32],
    (m, k): (usize, usize),
) -> Result<(Vec<f64>, Vec<f64>), String> {
    reference_n(prec, x, w, (m, k, N))
}

/// One ulp of `v` in the narrow store `s`. A store this harness has no float spacing for
/// (int8 codes, fp8) is not a float case.
pub(super) fn store_ulp(s: Store, v: f64) -> f64 {
    fn spacing(at: f64, up: f64, down: f64) -> f64 {
        if up.is_finite() {
            up - at
        } else {
            at - down
        }
    }
    match s {
        Store::F16 => {
            let h = f16::from_f64(v.abs());
            let step = |bits: u16| f16::from_bits(bits).to_f64();
            spacing(
                h.to_f64(),
                step(h.to_bits() + 1),
                step(h.to_bits().saturating_sub(1)),
            )
        }
        Store::Bf16 => {
            let h = bf16::from_f64(v.abs());
            let step = |bits: u16| bf16::from_bits(bits).to_f64();
            spacing(
                h.to_f64(),
                step(h.to_bits() + 1),
                step(h.to_bits().saturating_sub(1)),
            )
        }
        Store::Int8 | Store::Fp8 => {
            panic!("{s:?} stores are not a float case: their bound is plan 23 S5e's")
        }
    }
}

/// What the narrow stores of `row` add to an output's bound: one ulp of the widest.
pub(super) fn slack(row: &Row, v: f64) -> f64 {
    row.narrow
        .iter()
        .map(|&s| store_ulp(s, v))
        .fold(0.0, f64::max)
}
