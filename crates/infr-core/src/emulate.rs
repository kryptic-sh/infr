//! The roundings a GPU kernel declares (`crate::precision`), done on the host: the value rounding
//! of an f16 or bf16 operand, and the int8 activation quantizers bit for bit. The
//! emulated reference applies these per op, and the per-kernel tests hold the GPU's own outputs
//! to them.
//!
//! [`order`] holds the reduction-order models and their host f32 evaluators.
//!
//! The quantizers are transcribed from their shaders, which are the specification:
//! `quant_q8.comp` (the plain build, `-DHI` for [`Int8Variant::Outlier`] and `-DLO` for
//! [`Int8Variant::TwoCode`]), `quant_q8_row.comp` ([`Int8Block::Row`]) and `native_mmv_mrow.comp`'s
//! `fuse_quant` ([`ScaleType::F32`]). Division is correctly rounded f32 `/` and rounding to an
//! integer is ties to even. The shaders divide with `exact_div` (`exact_div.glsl`), correctly
//! rounded like the host's `/` where the driver's own is only held to 2.5 ulp, and `roundEven` is
//! exact, so the scales and codes the shaders store equal the emulation's.
//!
//! **Not reproduced:**
//!
//! - The rounding of an f16 store: SPIR-V leaves a conversion to `float16_t` to the driver unless
//!   the module declares a rounding mode, and infr declares round-to-nearest-even only on devices
//!   that support the declaration and were seen to truncate without it
//!   (`infr-vulkan`'s `spirv.rs`). The emulation rounds to nearest even.
//! - Subnormals in float arithmetic: no shader declares `DenormPreserve`, so a driver may flush
//!   a subnormal operand or result; the emulation keeps them.
//! - The rounding direction of float arithmetic, which no shader declares (`RoundingModeRTE` is
//!   declared for f16 conversions at most), and a driver contracting a multiply and an add into an
//!   fma, which none of these shaders forbids.
//! - GLSL's `int()` of a float out of `int`'s range or NaN, undefined on the GPU. It arises for
//!   the outlier build's own lane, against the scale of a much smaller rest, and in every build
//!   but the two-code one for a block whose largest magnitude is below about `127·2^-128`: its
//!   scale's reciprocal is inf, so every nonzero element becomes ±inf and every zero NaN. The
//!   emulation saturates (±127) and reads NaN as 0. The two-code build rounds its scale up to
//!   f16's grid first, so its reciprocal stays finite.
//! - Non-finite inputs (NaN, ±inf), whose handling by `max`, `abs` and the int conversion the
//!   shaders leave to the driver.

use crate::precision::{Int8Block, Int8Quant, Int8Variant, QRound, Round, ScaleType};
use half::{bf16, f16};

pub mod order;

/// How far a block's largest magnitude must stand above every other one for the
/// [`Int8Variant::Outlier`] quantizer to split it: `quant_q8.comp`'s `QUANT_Q8_HI_RATIO`.
pub const HI_RATIO: f32 = 16.0;

/// The second code of [`Int8Variant::TwoCode`] counts in steps of a block's scale over this:
/// `quant_lo.glsl`'s `QUANT_Q8_LO_DIV`.
pub const LO_DIV: f32 = 254.0;

/// The block of [`Int8Block::B32`].
pub const BLOCK: usize = 32;

/// The largest code magnitude every quantizer clamps to.
const QMAX: f32 = 127.0;

/// f16's largest finite value.
const F16_MAX: f32 = 65504.0;

/// f16's smallest normal value, 2^-14.
const F16_MIN_NORMAL: f32 = 1.0 / 16384.0;

/// 2^24: f16's subnormal grid is its reciprocal.
const F16_SUBNORMAL_STEPS: f32 = 16_777_216.0;

/// The factor [`Round::F16Exp15`] rounds under, 2^15.
const F16_EXP15: f32 = 32768.0;

/// `x` rounded as `r` declares: to the nearest value of the narrow type, ties to even, or
/// unchanged.
pub fn round(r: Round, x: f32) -> f32 {
    match r {
        Round::None => x,
        Round::F16 => f16::from_f32(x).to_f32(),
        Round::Bf16 => bf16::from_f32(x).to_f32(),
        Round::F16Exp15 => f16::from_f32(x * F16_EXP15).to_f32() / F16_EXP15,
    }
}

/// The power-of-two exponent `e` a row of activations `x` scales by before rounding to `f16`:
/// `0` when every element's magnitude fits in `f16` (`<= 65504.0`) or any element is non-finite,
/// else `floor(log2(amax)) - 14`, so `amax * 2^-e` sits in `[16384, 32768)` and no element
/// overflows `f16`.
pub fn f16_row_scale_exp(x: &[f32]) -> i32 {
    let mut amax = 0.0f32;
    for &v in x {
        if !v.is_finite() {
            return 0;
        }
        amax = amax.max(v.abs());
    }
    if amax <= F16_MAX {
        return 0;
    }
    let exp = ((amax.to_bits() >> 23) & 0xFF) as i32 - 127;
    exp - 14
}

/// Append one activation row `x` rounded to `f16` with per-row power-of-two scaling
/// (`e = f16_row_scale_exp(x)`): each element is scaled by `2^-e`, rounded to the nearest
/// `f16` (ties to even), and scaled back by `2^e`. When `e == 0`, every element matches
/// `round(Round::F16, v)` bit for bit.
pub fn round_f16_row_into(x: &[f32], out: &mut Vec<f32>) {
    let e = f16_row_scale_exp(x);
    if e == 0 {
        out.extend(x.iter().map(|&v| round(Round::F16, v)));
        return;
    }
    let inv_scale = f32::from_bits(((127 - e) as u32) << 23);
    let scale = f32::from_bits(((127 + e) as u32) << 23);
    out.extend(x.iter().map(|&v| round(Round::F16, v * inv_scale) * scale));
}

/// One activation row `x` rounded to `f16` with per-row power-of-two scaling
/// (`round_f16_row_into`).
pub fn round_f16_row(x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    round_f16_row_into(x, &mut out);
    out
}

/// The least value f16 holds exactly at or above a non-negative `x`: a multiple of 2^-24 in the
/// subnormal range, else `x` with the 13 mantissa bits f16 lacks rounded up. `x` past f16's
/// largest finite value, and NaN, come back unchanged. `quant_q8.comp`'s `f16_ceil`.
pub fn f16_ceil(x: f32) -> f32 {
    if x.is_nan() || x > F16_MAX {
        return x;
    }
    if x < F16_MIN_NORMAL {
        return (x * F16_SUBNORMAL_STEPS).ceil() / F16_SUBNORMAL_STEPS;
    }
    f32::from_bits((x.to_bits() + 0x1FFF) & !0x1FFF)
}

/// The scale a consumer reads for a non-negative `x`: [`f16_ceil`], except that past f16's
/// largest finite value f16's own rounding decides (65504 below 65520, `x` from there, which f16
/// stores as inf). `quant_q8.comp`'s `f16_read_ceil`.
pub fn f16_read_ceil(x: f32) -> f32 {
    if x > F16_MAX && x < 65520.0 {
        F16_MAX
    } else {
        f16_ceil(x)
    }
}

/// One activation row as a GPU int8 quantizer leaves it. Every scale and sum is held as the f32
/// value a consumer reads: for an f16 one ([`ScaleType::F16`]) the f16 it stores, converted back
/// exactly.
#[derive(Clone, Debug, PartialEq)]
pub struct Quantized {
    /// One code per element.
    pub codes: Vec<i8>,
    /// One scale per block (one per row for [`Int8Block::Row`]). An [`Int8Variant::Outlier`]
    /// block that split stores its scale negated, the sign marking the split.
    pub dact: Vec<f32>,
    /// Per block, the activation sum a kernel reads: `Σ dact·code`. The GPU quantizers store the
    /// integer `Σ code` and the reader multiplies it by the stored (f16) scale's magnitude,
    /// which is exact in f32; `fuse_quant` keeps an f32 scale and adds its products in element
    /// order. Empty for [`Int8Block::Row`], whose quantizer writes none.
    pub sact: Vec<f32>,
    /// [`Int8Variant::Outlier`]: per block, for a block that split, what the outlier's code
    /// leaves of it and the outlier's lane; empty for the other variants.
    pub hres: Vec<Option<(f32, u32)>>,
    /// [`Int8Variant::TwoCode`]: the second code of each element; empty otherwise.
    pub qlo: Vec<i8>,
    /// [`Int8Variant::TwoCode`]: per block, the second codes' sum, in second steps; empty
    /// otherwise.
    pub slo: Vec<f32>,
}

impl Quantized {
    /// Block `b`'s activation sum as a kernel reading the stored sum takes it for a weight's
    /// minimum ([`crate::precision::MinSum::Stored`]): [`Self::sact`], plus a split
    /// [`Int8Variant::Outlier`] block's remainder (the kernel adds it times the weight element,
    /// minimum included) and an [`Int8Variant::TwoCode`] block's [`Self::slo`] in second steps of
    /// the block's scale. `None` for a quantizer that stores no sum ([`Int8Block::Row`]).
    pub fn min_sum(&self, b: usize) -> Option<f32> {
        let mut s = *self.sact.get(b)?;
        if let Some(Some((rem, _))) = self.hres.get(b) {
            s += rem;
        }
        if let Some(&slo) = self.slo.get(b) {
            s += self.dact[b] * slo / LO_DIV;
        }
        Some(s)
    }
}

/// A quantizer [`quantize`] has no kernel for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsupported(pub Int8Quant);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no GPU kernel quantizes activations as {:?}", self.0)
    }
}

impl std::error::Error for Unsupported {}

/// `x`, one activation row, quantized as `q` declares. A row of [`Int8Block::B32`] is cut into
/// 32-element blocks and must be a whole number of them.
pub fn quantize(q: Int8Quant, x: &[f32]) -> Result<Quantized, Unsupported> {
    // Every kernel rounds its codes ties to even; a new rule has to be transcribed here.
    let QRound::TiesEven = q.rounding;
    let mut out = Quantized {
        codes: Vec::with_capacity(x.len()),
        dact: Vec::new(),
        sact: Vec::new(),
        hres: Vec::new(),
        qlo: Vec::new(),
        slo: Vec::new(),
    };
    match (q.block, q.variant, q.scale) {
        (Int8Block::Row, Int8Variant::Plain, ScaleType::F16) => {
            let d = amax(x) / QMAX;
            let inv = inverse(amax(x), d);
            out.codes.extend(x.iter().map(|&v| code(v * inv)));
            out.dact.push(round(Round::F16, d));
        }
        (Int8Block::B32, variant, scale) => {
            assert!(
                x.len().is_multiple_of(BLOCK),
                "a row of {} elements is not a whole number of {BLOCK}-element blocks",
                x.len()
            );
            for blk in x.chunks(BLOCK) {
                match (variant, scale) {
                    (Int8Variant::Plain, _) => plain(blk, scale, &mut out),
                    (Int8Variant::Outlier, ScaleType::F16) => outlier(blk, &mut out),
                    (Int8Variant::TwoCode, ScaleType::F16) => two_code(blk, &mut out),
                    _ => return Err(Unsupported(q)),
                }
            }
        }
        _ => return Err(Unsupported(q)),
    }
    Ok(out)
}

/// The largest magnitude in `x`, 0 for an empty one.
fn amax(x: &[f32]) -> f32 {
    x.iter().fold(0f32, |m, v| m.max(v.abs()))
}

/// The multiplier a quantizer rounds by: `1/d`, or 0 when `amax` is 0.
fn inverse(amax: f32, d: f32) -> f32 {
    if amax > 0.0 { 1.0 / d } else { 0.0 }
}

/// `v` (an element times the inverse scale) as a code: ties to even, clamped to ±127.
fn code(v: f32) -> i8 {
    v.round_ties_even().clamp(-QMAX, QMAX) as i8
}

/// `Σ code` over `codes`, what a GPU quantizer stores as `sact`.
fn code_sum(codes: &[i8]) -> f32 {
    codes.iter().map(|&c| i32::from(c)).sum::<i32>() as f32
}

/// `quant_q8.comp`'s plain build (`scale` F16), or `fuse_quant`'s (`scale` F32).
fn plain(blk: &[f32], scale: ScaleType, out: &mut Quantized) {
    let a = amax(blk);
    let d = a / QMAX;
    let inv = inverse(a, d);
    let start = out.codes.len();
    out.codes.extend(blk.iter().map(|&v| code(v * inv)));
    let codes = &out.codes[start..];
    let (stored, sum) = match scale {
        ScaleType::F16 => {
            let stored = round(Round::F16, d);
            (stored, stored * code_sum(codes))
        }
        ScaleType::F32 => (d, codes.iter().fold(0f32, |s, &c| s + d * f32::from(c))),
    };
    out.dact.push(stored);
    out.sact.push(sum);
}

/// `quant_q8.comp -DHI`.
fn outlier(blk: &[f32], out: &mut Quantized) {
    let mut a = amax(blk);
    // The lowest lane holding the largest magnitude, and the largest magnitude of the others.
    let top = blk.iter().position(|v| v.abs() == a).unwrap_or(0);
    let next = blk
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != top)
        .fold(0f32, |m, (_, v)| m.max(v.abs()));
    let split = a > HI_RATIO * next;
    if split {
        a = next;
    }
    let mut d = a / QMAX;
    if split {
        d = f16_read_ceil(d);
    }
    let inv = inverse(a, d);
    let start = out.codes.len();
    out.codes.extend(blk.iter().map(|&v| code(v * inv)));
    let codes = &out.codes[start..];
    out.hres
        .push(split.then(|| (blk[top] - f32::from(codes[top]) * d, top as u32)));
    let stored = round(Round::F16, d);
    out.sact.push(stored * code_sum(codes));
    out.dact.push(if split { -stored } else { stored });
}

/// `quant_q8.comp -DLO`.
fn two_code(blk: &[f32], out: &mut Quantized) {
    let a = amax(blk);
    let dread = f16_read_ceil(a / QMAX);
    let inv = if dread > 0.0 { 1.0 / dread } else { 0.0 };
    let start = out.codes.len();
    out.codes.extend(blk.iter().map(|&v| code(v * inv)));
    let codes = &out.codes[start..];
    let stored = round(Round::F16, dread);
    let sum = stored * code_sum(codes);
    let mut sl = 0f32;
    for (&v, &c) in blk.iter().zip(codes) {
        let r = v - f32::from(c) * dread;
        let ql = code(r * inv * LO_DIV);
        sl += f32::from(ql);
        out.qlo.push(ql);
    }
    out.dact.push(stored);
    out.sact.push(sum);
    out.slo.push(sl);
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: Int8Quant = Int8Quant {
        block: Int8Block::B32,
        variant: Int8Variant::Plain,
        scale: ScaleType::F16,
        rounding: QRound::TiesEven,
    };

    /// One 32-element block: `head`, then zeros.
    fn block(head: &[f32]) -> Vec<f32> {
        let mut b = head.to_vec();
        b.resize(BLOCK, 0.0);
        b
    }

    #[test]
    fn rounding_is_to_the_nearest_with_ties_to_even() {
        // 2049 lies halfway between f16's 2048 and 2050: ties to the even mantissa, 2048.
        assert_eq!(round(Round::F16, 2049.0), 2048.0);
        assert_eq!(round(Round::F16, 2051.0), 2052.0);
        assert_eq!(round(Round::F16, 2049.5), 2050.0);
        // From 65520, halfway to the next power of two, f16 holds only inf.
        assert_eq!(round(Round::F16, 65519.0), 65504.0);
        assert_eq!(round(Round::F16, 65520.0), f32::INFINITY);
        // The subnormal grid is 2^-24.
        assert_eq!(
            round(Round::F16, 1.5 * 2f32.powi(-24)),
            2.0 * 2f32.powi(-24)
        );
        assert_eq!(
            round(Round::F16, 2.5 * 2f32.powi(-24)),
            2.0 * 2f32.powi(-24)
        );
        // bf16 keeps 8 mantissa bits: 257 is halfway between 256 and 258.
        assert_eq!(round(Round::Bf16, 257.0), 256.0);
        assert_eq!(round(Round::Bf16, 259.0), 260.0);
        assert_eq!(round(Round::None, 257.0), 257.0);
    }

    /// `F16Exp15` agrees with f16 where f16 is normal and below 2, where it overflows. It keeps 11
    /// bits down to 2^-29 and has its subnormal grid at 2^-39.
    #[test]
    fn the_scaled_f16_rounding_keeps_small_probabilities() {
        for x in [1.0f32, 0.36787945, 0.1, 1.0 / 3.0, 2f32.powi(-14)] {
            assert_eq!(round(Round::F16Exp15, x), round(Round::F16, x), "{x}");
        }
        assert_eq!(round(Round::F16Exp15, 2.0), f32::INFINITY);
        // e^-10 is subnormal in f16, which keeps about 9 bits of it.
        let x = (-10.0f32).exp();
        let rel = |r| ((round(r, x) - x) / x).abs();
        assert!(rel(Round::F16) > 2f32.powi(-12), "{}", rel(Round::F16));
        assert!(rel(Round::F16Exp15) <= 2f32.powi(-11));
        // Below half of f16's smallest subnormal, f16 holds only zero.
        let tiny = 2f32.powi(-29);
        assert_eq!(round(Round::F16, tiny), 0.0);
        assert_eq!(round(Round::F16Exp15, tiny), tiny);
        assert_eq!(
            round(Round::F16Exp15, 2.5 * 2f32.powi(-39)),
            2.0 * 2f32.powi(-39)
        );
    }

    #[test]
    fn a_ceiling_lands_on_the_next_value_f16_holds() {
        assert_eq!(f16_ceil(1.0), 1.0);
        // f16 steps by 2^-10 above 1.
        assert_eq!(f16_ceil(1.0 + 2f32.powi(-20)), 1.0 + 2f32.powi(-10));
        assert_eq!(f16_ceil(0.0), 0.0);
        assert_eq!(f16_ceil(2f32.powi(-30)), 2f32.powi(-24));
        assert_eq!(f16_ceil(3.5 * 2f32.powi(-24)), 4.0 * 2f32.powi(-24));
        assert_eq!(f16_ceil(65504.5), 65504.5);
        assert!(f16_ceil(f32::NAN).is_nan());
        assert_eq!(f16_read_ceil(65510.0), 65504.0);
        assert_eq!(f16_read_ceil(65520.0), 65520.0);
        assert_eq!(f16_read_ceil(1.0 + 2f32.powi(-20)), 1.0 + 2f32.powi(-10));
    }

    #[test]
    fn a_plain_block_rounds_its_codes_against_the_f32_scale() {
        // amax 127: d = 1, so each code is its element rounded, ties to even.
        let x = block(&[127.0, 2.5, -2.5, 3.5, -0.4, 200.0 / 2.0]);
        let q = quantize(PLAIN, &x).unwrap();
        assert_eq!(&q.codes[..6], &[127, 2, -2, 4, 0, 100]);
        assert_eq!(q.dact, [1.0]);
        assert_eq!(q.sact, [127.0 + 2.0 - 2.0 + 4.0 + 100.0]);
        assert!(q.hres.is_empty() && q.qlo.is_empty() && q.slo.is_empty());
        // A scale f16 does not hold: the codes use it, `dact` stores its f16.
        let x = block(&[100.0, 50.0]);
        let q = quantize(PLAIN, &x).unwrap();
        let d = 100.0f32 / 127.0;
        assert_eq!(q.codes[1], (50.0 * (1.0 / d)).round_ties_even() as i8);
        assert_eq!(q.dact, [f16::from_f32(d).to_f32()]);
        assert_ne!(q.dact[0], d);
        // An all-zero block: scale and codes 0.
        let q = quantize(PLAIN, &[0.0; BLOCK]).unwrap();
        assert_eq!((q.dact[0], q.sact[0]), (0.0, 0.0));
        assert!(q.codes.iter().all(|&c| c == 0));
    }

    #[test]
    fn the_fused_quantizer_keeps_its_scale_in_f32() {
        let x = block(&[100.0, 50.0]);
        let q = quantize(
            Int8Quant {
                scale: ScaleType::F32,
                ..PLAIN
            },
            &x,
        )
        .unwrap();
        assert_eq!(q.dact, [100.0 / 127.0]);
        assert_eq!(q.codes, quantize(PLAIN, &x).unwrap().codes);
    }

    #[test]
    fn an_outlier_splits_its_block_only_past_the_ratio() {
        let outlier = Int8Quant {
            variant: Int8Variant::Outlier,
            ..PLAIN
        };
        // 1000 against a next of 1: split. The rest quantize on 1/127 rounded up to f16.
        let x = block(&[1.0, 1000.0, -0.5]);
        let q = quantize(outlier, &x).unwrap();
        let d = f16_read_ceil(1.0 / 127.0);
        assert_eq!(q.dact, [-d], "a split block's scale is stored negated");
        assert_eq!(q.codes[0], (1.0 * (1.0 / d)).round_ties_even() as i8);
        assert_eq!(q.codes[1], 127, "the outlier's code clamps");
        assert_eq!(q.hres, [Some((1000.0 - 127.0 * d, 1))]);
        // Exactly the ratio does not split, and the block is the plain build's.
        let x = block(&[1.0, HI_RATIO]);
        let q = quantize(outlier, &x).unwrap();
        assert_eq!(q.hres, [None]);
        let p = quantize(PLAIN, &x).unwrap();
        assert_eq!((q.codes, q.dact, q.sact), (p.codes, p.dact, p.sact));
        // Two lanes tie for the largest: the lower is the outlier candidate, and the other one
        // keeps the block from splitting.
        let q = quantize(outlier, &block(&[0.0, 500.0, -500.0])).unwrap();
        assert_eq!(q.hres, [None]);
    }

    #[test]
    fn two_codes_carry_what_the_first_leaves() {
        let two = Int8Quant {
            variant: Int8Variant::TwoCode,
            ..PLAIN
        };
        let x = block(&[100.0, 50.0, -33.3, 0.01]);
        let q = quantize(two, &x).unwrap();
        let dread = f16_read_ceil(100.0 / 127.0);
        assert_eq!(q.dact, [dread], "the scale is already one f16 holds");
        for i in 0..4 {
            let back = dread * (f32::from(q.codes[i]) + f32::from(q.qlo[i]) / LO_DIV);
            assert!(
                (back - x[i]).abs() <= dread / (2.0 * LO_DIV) * 1.0001,
                "element {i}: {back} against {}",
                x[i]
            );
        }
        // `sact` is the first codes' sum on the scale, and `slo` the second codes' sum.
        let codes: i32 = q.codes.iter().map(|&c| i32::from(c)).sum();
        assert_eq!(q.sact, [dread * codes as f32]);
        let second: i32 = q.qlo.iter().map(|&c| i32::from(c)).sum();
        assert_eq!(q.slo, [second as f32]);
    }

    #[test]
    fn a_row_takes_one_scale_and_no_sums() {
        let row = Int8Quant {
            block: Int8Block::Row,
            ..PLAIN
        };
        let x: Vec<f32> = (0..40).map(|i| i as f32 - 20.0).collect();
        let q = quantize(row, &x).unwrap();
        let d = 20.0f32 / 127.0;
        assert_eq!(q.dact, [f16::from_f32(d).to_f32()]);
        assert!(q.sact.is_empty());
        assert_eq!(q.codes[0], -127);
        assert_eq!(q.codes[30], (10.0 * (1.0 / d)).round_ties_even() as i8);
    }

    #[test]
    fn a_quantizer_no_kernel_runs_is_refused() {
        for q in [
            Int8Quant {
                block: Int8Block::Row,
                variant: Int8Variant::Outlier,
                ..PLAIN
            },
            Int8Quant {
                variant: Int8Variant::TwoCode,
                scale: ScaleType::F32,
                ..PLAIN
            },
            Int8Quant {
                block: Int8Block::Row,
                scale: ScaleType::F32,
                ..PLAIN
            },
        ] {
            assert_eq!(quantize(q, &[1.0; BLOCK]), Err(Unsupported(q)));
        }
    }

    /// `sact` is the stored f16 scale times the integer code sum: not the f32 scale, not an f16
    /// of the sum, and finite for a block whose sum is far past f16's range.
    #[test]
    fn a_block_sum_is_the_stored_scale_times_the_code_sum() {
        let x = block(&[100.0, 50.0, 25.0, -12.0]);
        let q = quantize(PLAIN, &x).unwrap();
        let d = 100.0f32 / 127.0;
        let dh = f16::from_f32(d).to_f32();
        assert_ne!(d, dh, "the scale must be one f16 does not hold");
        let codes: i32 = q.codes.iter().map(|&c| i32::from(c)).sum();
        assert_eq!(q.sact, [dh * codes as f32]);
        // A split outlier block sums with its scale after `f16_read_ceil`.
        let x = block(&[1.0, 1000.0, -0.7, 0.33]);
        let outlier = Int8Quant {
            variant: Int8Variant::Outlier,
            ..PLAIN
        };
        let o = quantize(outlier, &x).unwrap();
        let d = f16_read_ceil(1.0 / 127.0);
        let codes: i32 = o.codes.iter().map(|&c| i32::from(c)).sum();
        assert_eq!(o.sact, [d * codes as f32]);
        // Thirty-two elements of 4096: a sum of 131072, past f16's largest finite value.
        let q = quantize(PLAIN, &[4096.0; BLOCK]).unwrap();
        assert_eq!(q.sact, [q.dact[0] * 4064.0]);
        assert!(q.sact[0].is_finite() && q.sact[0] > 65504.0);
    }

    /// A block holding one nonzero element splits against a rest of zero: a scale of zero,
    /// stored negated, every code zero, and the element whole in the remainder.
    #[test]
    fn a_lone_element_is_carried_whole_by_the_outlier_build() {
        let q = quantize(
            Int8Quant {
                variant: Int8Variant::Outlier,
                ..PLAIN
            },
            &block(&[0.0, 0.0, 7.0]),
        )
        .unwrap();
        assert_eq!(q.dact[0].to_bits(), (-0.0f32).to_bits());
        assert!(q.codes.iter().all(|&c| c == 0));
        assert_eq!(q.hres, [Some((7.0, 2))]);
        assert_eq!(q.sact, [0.0]);
    }

    /// The sum a min term reads is the stored one, plus what each variant keeps beside it.
    #[test]
    fn a_min_term_reads_the_stored_sum_and_what_the_variant_keeps_beside_it() {
        let x = block(&[100.0, 50.0, 25.0, -12.0]);
        let p = quantize(PLAIN, &x).unwrap();
        assert_eq!(p.min_sum(0), Some(p.sact[0]));
        assert_eq!(p.min_sum(1), None, "one block only");
        // A split outlier block: the outlier's remainder joins the sum.
        let x = block(&[1.0, 1000.0, -0.7, 0.33]);
        let o = quantize(
            Int8Quant {
                variant: Int8Variant::Outlier,
                ..PLAIN
            },
            &x,
        )
        .unwrap();
        let (rem, _) = o.hres[0].unwrap();
        assert_ne!(rem, 0.0);
        assert_eq!(o.min_sum(0), Some(o.sact[0] + rem));
        // Two codes: the second codes' sum, in steps of the scale over `LO_DIV`.
        let t = quantize(
            Int8Quant {
                variant: Int8Variant::TwoCode,
                ..PLAIN
            },
            &block(&[100.0, 50.0, -33.3, 0.01]),
        )
        .unwrap();
        assert_ne!(t.slo[0], 0.0);
        assert_eq!(
            t.min_sum(0),
            Some(t.sact[0] + t.dact[0] * t.slo[0] / LO_DIV)
        );
        // A row quantizer stores no sum.
        let row = Int8Quant {
            block: Int8Block::Row,
            ..PLAIN
        };
        assert_eq!(quantize(row, &[1.0; 40]).unwrap().min_sum(0), None);
    }

    /// A zero block takes no scale, codes or sums.
    #[test]
    fn two_codes_of_a_zero_block_are_zero() {
        let two = Int8Quant {
            variant: Int8Variant::TwoCode,
            ..PLAIN
        };
        let q = quantize(two, &[0.0; BLOCK]).unwrap();
        assert_eq!((q.dact[0], q.sact[0], q.slo[0]), (0.0, 0.0, 0.0));
        assert!(q.qlo.iter().all(|&c| c == 0));
    }

    #[test]
    fn a_normal_f16_row_keeps_plain_f16_bits() {
        let empty: [f32; 0] = [];
        assert_eq!(f16_row_scale_exp(&empty), 0);
        assert!(round_f16_row(&empty).is_empty());

        let row = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            2049.0,
            2051.0,
            65504.0,
            -65504.0,
            1.5 * 2f32.powi(-24),
            2.5 * 2f32.powi(-24),
        ];
        assert_eq!(f16_row_scale_exp(&row), 0);
        let got = round_f16_row(&row);
        for (g, &x) in got.iter().zip(&row) {
            assert_eq!(g.to_bits(), round(Round::F16, x).to_bits(), "element {x}");
        }
    }

    #[test]
    fn a_loud_f16_row_scales_by_a_power_of_two_and_stays_finite() {
        // 1e5 sits in [2^16, 2^17), so e = 16 - 14 = 2.
        let loud = [
            1.0e5f32,
            -1.0e5,
            65504.0,
            2049.0,
            0.0,
            2f32.powi(-12),
            2f32.powi(-13),
            1.5 * 2f32.powi(-22),
            0.25 * 2f32.powi(-22),
        ];
        assert_eq!(f16_row_scale_exp(&loud), 2);
        assert!(round(Round::F16, loud[0]).is_infinite());
        let got = round_f16_row(&loud);
        assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
        let scale = 4.0f32;
        let inv = 0.25f32;
        for (g, &x) in got.iter().zip(&loud) {
            let want = round(Round::F16, x * inv) * scale;
            assert_eq!(g.to_bits(), want.to_bits(), "element {x}");
        }
        // Elements under 2^(e - 14) = 2^-12 round as f16 subnormals (grid 2^-22).
        assert_eq!(got[6], 2f32.powi(-13));
        assert_eq!(got[7], 2f32.powi(-21));
        assert_eq!(got[8], 0.0);

        // Negative loud value as the row maximum: 1e6 sits in [2^19, 2^20), e = 5.
        let neg_loud = [-1.0e6f32, 1.0, -3.5];
        assert_eq!(f16_row_scale_exp(&neg_loud), 5);
        let got = round_f16_row(&neg_loud);
        assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
        for (g, &x) in got.iter().zip(&neg_loud) {
            let want = f16::from_f32(x * 2f32.powi(-5)).to_f32() * 2f32.powi(5);
            assert_eq!(g.to_bits(), want.to_bits(), "element {x}");
        }

        // Just above 65504.0 (e = 1): 65520.0 stays finite instead of overflowing to inf.
        let border = [65520.0f32, 65504.5];
        assert_eq!(f16_row_scale_exp(&border), 1);
        let got = round_f16_row(&border);
        assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
        assert_eq!(got[0], 65536.0);
        assert_eq!(got[1], 65504.0);
    }

    #[test]
    fn a_non_finite_f16_row_uses_zero_scale_and_preserves_non_finiteness() {
        for row in [
            [1.0e5f32, f32::NAN],
            [f32::INFINITY, 1.0e6],
            [f32::NEG_INFINITY, -1.0e5],
            [1.0, f32::NAN],
        ] {
            assert_eq!(f16_row_scale_exp(&row), 0, "{row:?}");
            let got = round_f16_row(&row);
            for (g, &x) in got.iter().zip(&row) {
                if x.is_nan() {
                    assert!(g.is_nan(), "{row:?}");
                } else {
                    assert_eq!(g.to_bits(), round(Round::F16, x).to_bits(), "{row:?}");
                }
            }
        }
    }
}
