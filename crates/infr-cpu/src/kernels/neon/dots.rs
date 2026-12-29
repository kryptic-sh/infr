//! Baseline aarch64 NEON `f32`, `f16`, and `bf16` dot-product kernels.
//!
//! Every kernel uses two `float32x4_t` accumulators (8 lanes total) with fused `vfmaq_f32` and
//! folds the 8 lanes in the exact left-to-right `acc.iter().sum()` order of `dots.rs`'s scalar
//! definitions, followed by the scalar `mul_add` tail. Because NEON `vfmaq_f32`, `fcvtl`/`fcvtl2`,
//! and `shll`/`shll2` are all baseline ARMv8.0-A instructions and match the scalar lane order,
//! every kernel is bit-identical to its scalar counterpart on every aarch64 CPU.

use std::arch::aarch64::*;

/// Load four `f32` values from `s` at `off`, bounds-checked.
#[inline]
#[target_feature(enable = "neon")]
fn ld_f32(s: &[f32], off: usize) -> float32x4_t {
    let c: &[f32; 4] = s[off..off + 4]
        .try_into()
        .expect("the slice has the array's length");
    // SAFETY: `c` is 4 readable `f32`s.
    unsafe { vld1q_f32(c.as_ptr()) }
}

/// Fold two 4-lane accumulators (`acc0 = lanes 0..4`, `acc1 = lanes 4..8`) in the exact
/// left-to-right `acc.iter().sum()` order of `dots.rs`'s 8-lane scalar definition.
#[inline]
#[target_feature(enable = "neon")]
fn fold8(acc0: float32x4_t, acc1: float32x4_t) -> f32 {
    let mut a = [0f32; 8];
    // SAFETY: `a` has 8 writable `f32`s; `acc0` writes `0..4`, `acc1` writes `4..8`.
    unsafe {
        vst1q_f32(a.as_mut_ptr(), acc0);
        vst1q_f32(a.as_mut_ptr().add(4), acc1);
    }
    a.iter().sum()
}

/// Widen 8 little-endian `f16` values in `b` to two `float32x4_t` vectors using baseline
/// ARMv8.0-A NEON `fcvtl` / `fcvtl2`. Exact conversion (identical bits to `half::f16::to_f32`).
#[inline]
#[target_feature(enable = "neon")]
fn widen8_f16_vecs(b: &[u8; 16]) -> (float32x4_t, float32x4_t) {
    use std::arch::asm;
    // SAFETY: `b` is 16 readable bytes; `fcvtl` / `fcvtl2` are baseline ARMv8.0-A NEON.
    unsafe {
        let raw = vld1q_u8(b.as_ptr());
        let lo: float32x4_t;
        let hi: float32x4_t;
        asm!(
            "fcvtl {lo:v}.4s, {raw:v}.4h",
            "fcvtl2 {hi:v}.4s, {raw:v}.8h",
            raw = in(vreg) raw,
            lo = out(vreg) lo,
            hi = lateout(vreg) hi,
            options(pure, nomem, nostack),
        );
        (lo, hi)
    }
}

/// Widen 8 little-endian `f16` values in `b` to `[f32; 8]` via [`widen8_f16_vecs`].
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::kernels) fn widen8_f16_array(b: &[u8; 16]) -> [f32; 8] {
    let (lo, hi) = widen8_f16_vecs(b);
    let mut out = [0f32; 8];
    // SAFETY: `out` has 8 writable `f32`s.
    unsafe {
        vst1q_f32(out.as_mut_ptr(), lo);
        vst1q_f32(out.as_mut_ptr().add(4), hi);
    }
    out
}

/// Widen 8 little-endian `bf16` values in `b` to two `float32x4_t` vectors via `shll` / `shll2`
/// (`u16 -> u32 << 16`). Exact conversion.
#[inline]
#[target_feature(enable = "neon")]
fn widen8_bf16_vecs(b: &[u8; 16]) -> (float32x4_t, float32x4_t) {
    // SAFETY: `b` is 16 readable bytes.
    let raw = unsafe { vld1q_u8(b.as_ptr()) };
    let u16v = vreinterpretq_u16_u8(raw);
    let lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(u16v)));
    let hi = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(u16v));
    (lo, hi)
}

/// 8-lane NEON `f32` dot product, bit-identical to `dots::dot_scalar`.
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::kernels) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "dot: a and b must have equal length");
    let n = a.len().min(b.len());
    let chunks = n / 8;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    for c in 0..chunks {
        let base = c * 8;
        acc0 = vfmaq_f32(acc0, ld_f32(a, base), ld_f32(b, base));
        acc1 = vfmaq_f32(acc1, ld_f32(a, base + 4), ld_f32(b, base + 4));
    }
    let mut s = fold8(acc0, acc1);
    for i in chunks * 8..n {
        s = a[i].mul_add(b[i], s);
    }
    s
}

/// 8-lane NEON `f16` dot product (`fcvtl`/`fcvtl2` + `vfmaq_f32`), bit-identical to
/// `dots::dot_f16_scalar`.
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::kernels) fn dot_f16(w: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    assert!(
        w.len() >= 2 * n,
        "dot_f16: {} weight bytes for {n} elements",
        w.len()
    );
    let chunks = n / 8;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let (wc, _) = w[..chunks * 16].as_chunks::<16>();
    for (c, wb) in wc.iter().enumerate() {
        let base = c * 8;
        let (w0, w1) = widen8_f16_vecs(wb);
        acc0 = vfmaq_f32(acc0, w0, ld_f32(x, base));
        acc1 = vfmaq_f32(acc1, w1, ld_f32(x, base + 4));
    }
    let mut s = fold8(acc0, acc1);
    for i in chunks * 8..n {
        s = half::f16::from_le_bytes([w[i * 2], w[i * 2 + 1]])
            .to_f32()
            .mul_add(x[i], s);
    }
    s
}

/// 8-lane NEON `bf16` dot product (`shll`/`shll2` + `vfmaq_f32`), bit-identical to
/// `dots::dot_bf16_scalar`.
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::kernels) fn dot_bf16(w: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    assert!(
        w.len() >= 2 * n,
        "dot_bf16: {} weight bytes for {n} elements",
        w.len()
    );
    let chunks = n / 8;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let (wc, _) = w[..chunks * 16].as_chunks::<16>();
    for (c, wb) in wc.iter().enumerate() {
        let base = c * 8;
        let (w0, w1) = widen8_bf16_vecs(wb);
        acc0 = vfmaq_f32(acc0, w0, ld_f32(x, base));
        acc1 = vfmaq_f32(acc1, w1, ld_f32(x, base + 4));
    }
    let mut s = fold8(acc0, acc1);
    for i in chunks * 8..n {
        let wv = f32::from_bits((u16::from_le_bytes([w[i * 2], w[i * 2 + 1]]) as u32) << 16);
        s = wv.mul_add(x[i], s);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::dots::{dot_bf16_scalar, dot_f16_scalar, dot_scalar};

    #[test]
    fn neon_float_dots_match_scalar_bits_across_lengths() {
        for n in 0..=65usize {
            let a: Vec<f32> = (0..n)
                .map(|i| ((i * 31 + n * 7) % 97) as f32 / 13.0 - 3.6875)
                .collect();
            let b: Vec<f32> = (0..n)
                .map(|i| ((i * 37 + n * 11) % 89) as f32 / 17.0 - 2.5)
                .collect();
            let wf16: Vec<u8> = b
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                .collect();
            let wbf16: Vec<u8> = b
                .iter()
                .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                .collect();
            // SAFETY: NEON is part of every aarch64 target.
            unsafe {
                assert_eq!(
                    dot_f32(&a, &b).to_bits(),
                    dot_scalar(&a, &b).to_bits(),
                    "dot_f32 n={n}"
                );
                assert_eq!(
                    dot_f16(&wf16, &a).to_bits(),
                    dot_f16_scalar(&wf16, &a).to_bits(),
                    "dot_f16 n={n}"
                );
                assert_eq!(
                    dot_bf16(&wbf16, &a).to_bits(),
                    dot_bf16_scalar(&wbf16, &a).to_bits(),
                    "dot_bf16 n={n}"
                );
            }
        }
    }
}
