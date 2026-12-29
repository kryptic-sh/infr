//! Q8_0 batch dots over native 32-element blocks.

use super::*;

// What the kernels below load at once fits the pieces they cut it from, as far as the block
// layout decides their lengths (the load helpers only `debug_assert!` it).
const _: () = assert!(Q8_0_BYTES >= 2 + 32);
const _: () = assert!(Q8_0_QK >= 32);

/// AVX512-VNNI variant of [`vec_dot_q8_0_32_batch_avx512bw`]: dpbusd fuses the maddubs+madd pair
/// (sign trick unchanged: `dpbusd(|qw|, sign(q8,qw))`; |qw| ≤128 × |q8| ≤127 never saturated the
/// i16 chain either, so this is bit-identical — same per-4-byte i32 group sums, same hadd and the
/// same two SEPARATE f32 adds per pair as the scalar oracle).
///
/// # Safety
/// The CPU must have AVX-512BW, AVX-512 VNNI and AVX-512VL. No length is the caller's duty:
/// `assert_q8x32_batch_bounds` runs before the first load and bounds the row, every activation and
/// `out`; the load widths and the offset into each weight block rest on the assertions on `Q8_0_QK`
/// and `Q8_0_BYTES` at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q8_0_32_batch_vnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q8_0_QK;
    let bpr = Q8_0_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q8_0_32_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q8_0_QK),
        false,
        out,
    );
    let pairs = nb / 2;
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q8_0_D..b * bpr + Q8_0_D + 2]);
    }
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for k in 0..pairs {
                let (b0, b1) = (2 * k, 2 * k + 1);
                let qw0 = load256(row, b0 * bpr + 2);
                let qw1 = load256(row, b1 * bpr + 2);
                let qx_z = load512(&q8.qs, b0 * Q8_0_QK);
                let qx0 = _mm512_castsi512_si256(qx_z);
                let qx1 = _mm512_extracti64x4_epi64::<1>(qx_z);
                let qw_abs0 = _mm256_abs_epi8(qw0);
                let qw_abs1 = _mm256_abs_epi8(qw1);
                let qx_s0 = _mm256_sign_epi8(qx0, qw0);
                let qx_s1 = _mm256_sign_epi8(qx1, qw1);
                let qw_a_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(qw_abs0), qw_abs1);
                let qx_s_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(qx_s0), qx_s1);
                let sum32_z = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qw_a_z, qx_s_z);
                let lo_ymm = _mm512_castsi512_si256(sum32_z);
                let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
                let iprod0 = hadd_i32_ymm(lo_ymm);
                let iprod1 = hadd_i32_ymm(hi_ymm);
                sumf += d_arr[b0] * q8.d[b0] * iprod0 as f32;
                sumf += d_arr[b1] * q8.d[b1] * iprod1 as f32;
            }
            if nb % 2 == 1 {
                let b = nb - 1;
                let qw = load256(row, b * bpr + 2);
                let q8v = load256(&q8.qs, b * Q8_0_QK);
                let qw_abs = _mm256_abs_epi8(qw);
                let qx_signed = _mm256_sign_epi8(q8v, qw);
                let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qw_abs, qx_signed);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * iprod as f32;
            }
            out[r] = sumf;
        }
    }
}

/// Batched Q8_0 dot at native 32-block granularity: `y = d_w·qw` exactly (no min term — the i8 sign
/// already encodes it, see `dequant_block`'s Q8_0 case), so `Σy·x = d_w·Σ(qw·x) ≈ d_w·d8·Σ(qw·q8)`.
/// The weight row's per-block `d_w` is read once, then dotted against every one of the `count` token
/// activations — same amortization as the other `_batch` kernels, just without an f32 intermediate.
/// Dispatches to the best SIMD path the CPU has (AVX-512 VNNI → AVX-512BW → AVX2 → scalar). It
/// serves a Q8_0 weight whose `in_f` is a multiple of 32 but not of 256, in a dense Linear or a
/// routed-expert part, which the 256-element activation's batch kernels cannot take.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q8_0_32_batch<const CAPPED: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    // Native 32-block weight: `nb = in_f / 32` covers the whole row only when 32-aligned. This
    // guard is the 32-block sibling of the `in_f % 256` asserts on the K-quant kernels — it turns
    // a mis-route (e.g. a non-32-multiple `in_f`, or a wrongly-dispatched dtype) into a loud debug
    // panic instead of a silent truncated dot.
    debug_assert_eq!(
        in_f % Q8_0_QK,
        0,
        "vec_dot_q8_0_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses the VNNI tier (AVX-512BW, AVX-512 VNNI and AVX-512VL). The
            // kernel runs `assert_q8x32_batch_bounds` before its first load, so the row, every
            // activation and `out` are long enough; the load widths and the offset into each weight
            // block rest on the assertions on `Q8_0_QK` and `Q8_0_BYTES` at the top of this file.
            return unsafe { vec_dot_q8_0_32_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW; lengths as on the first arm.
            return unsafe { vec_dot_q8_0_32_batch_avx512bw(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the first arm.
            return unsafe { vec_dot_q8_0_32_batch_avxvnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the first arm.
            return unsafe { vec_dot_q8_0_32_batch_avx2(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q8_0_32_batch(row, q8s, in_f, out) };
    }
    vec_dot_q8_0_32_batch_scalar(row, q8s, in_f, out);
}

/// Scalar fallback for `vec_dot_q8_0_32_batch`; also used on non-x86 targets, and the exactness
/// oracle the SIMD kernels of this module are tested against.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) fn vec_dot_q8_0_32_batch_scalar(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / Q8_0_QK;
    let bpr = Q8_0_BYTES; // f16 d (2B) + 32 × i8 qs
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q8_0_D..b * bpr + Q8_0_D + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let qw = &row[b * bpr + 2..b * bpr + bpr];
            let q8b = &q8.qs[b * Q8_0_QK..b * Q8_0_QK + Q8_0_QK];
            let mut iprod = 0i32;
            for i in 0..Q8_0_QK {
                iprod += qw[i] as i8 as i32 * q8b[i] as i32;
            }
            sumf += d_arr[b] * q8.d[b] * iprod as f32;
        }
        out[r] = sumf;
    }
}

/// AVX2 kernel for `vec_dot_q8_0_32_batch`: one native 32-element Q8_0 block per iteration. Same
/// sign trick as `vec_dot_q8_0_avx2` (`maddubs(abs(qw), sign(qw)·qx)`), just scaled per-block instead
/// of per-256-superblock (each native block carries its own `d_w`, and the activation's own `d[b]`).
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: `assert_q8x32_batch_bounds` runs before
/// the first load and bounds the row, every activation and `out`; the load widths and the offset
/// into each weight block rest on the assertions on `Q8_0_QK` and `Q8_0_BYTES` at the top of this
/// file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q8_0_32_batch_avx2(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q8_0_QK;
    let bpr = Q8_0_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q8_0_32_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q8_0_QK),
        false,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q8_0_D..b * bpr + Q8_0_D + 2]);
    }
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                let qw = load256(row, b * bpr + 2);
                let q8v = load256(&q8.qs, b * Q8_0_QK);
                let qw_abs = _mm256_abs_epi8(qw);
                let qx_signed = _mm256_sign_epi8(q8v, qw);
                let prod = _mm256_maddubs_epi16(qw_abs, qx_signed);
                let sum32 = _mm256_madd_epi16(prod, ones);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * iprod as f32;
            }
            out[r] = sumf;
        }
    }
}

/// 256-bit AVX-VNNI kernel for `vec_dot_q8_0_32_batch`: biases signed weight bytes by `+128`
/// (`xor 0x80`) into `u8`, runs `_mm256_dpbusd_avx_epi32`, and subtracts `128 * q8.bsum[b]`.
/// Exact for all `qw, q8 ∈ i8::MIN..=i8::MAX`, including `(-128, -128)`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: `assert_q8x32_batch_bounds`
/// runs before the first load and bounds the row, every activation (including `bsum`) and `out`;
/// the load widths and the offset into each weight block rest on the assertions on `Q8_0_QK` and
/// `Q8_0_BYTES` at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q8_0_32_batch_avxvnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q8_0_QK;
    let bpr = Q8_0_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q8_0_32_batch_avxvnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q8_0_QK),
        true,
        out,
    );
    let bias = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q8_0_D..b * bpr + Q8_0_D + 2]);
    }
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                let qw_u8 = _mm256_xor_si256(load256(row, b * bpr + 2), bias);
                let q8v = load256(&q8.qs, b * Q8_0_QK);
                let sum32 = _mm256_dpbusd_avx_epi32(zero, qw_u8, q8v);
                let iprod = hadd_i32_ymm(sum32) - 128 * q8.bsum[b];
                sumf += d_arr[b] * q8.d[b] * iprod as f32;
            }
            out[r] = sumf;
        }
    }
}

/// AVX-512BW kernel for `vec_dot_q8_0_32_batch`: TWO native 32-element blocks per iteration (64
/// elems / zmm), mirroring `vec_dot_q8_0_avx512bw`'s pairing trick — sign trick applied at ymm level,
/// then packed into a zmm for one `maddubs512 → madd512` pass. An odd tail block takes one 256-bit
/// step of its own.
///
/// # Safety
/// The CPU must have AVX-512BW. No length is the caller's duty: `assert_q8x32_batch_bounds` runs
/// before the first load and bounds the row, every activation and `out`; the load widths and the
/// offset into each weight block rest on the assertions on `Q8_0_QK` and `Q8_0_BYTES` at the top of
/// this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q8_0_32_batch_avx512bw(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q8_0_QK;
    let bpr = Q8_0_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q8_0_32_batch_avx512bw",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q8_0_QK),
        false,
        out,
    );
    let ones512 = _mm512_set1_epi16(1i16);
    let ones256 = _mm256_set1_epi16(1i16);
    let pairs = nb / 2;
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q8_0_D..b * bpr + Q8_0_D + 2]);
    }
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for k in 0..pairs {
                let (b0, b1) = (2 * k, 2 * k + 1);
                let qw0 = load256(row, b0 * bpr + 2);
                let qw1 = load256(row, b1 * bpr + 2);
                // b0/b1 activation bytes are contiguous (`Q8x32::qs` is laid out
                // `[b*32..b*32+32]`).
                let qx_z = load512(&q8.qs, b0 * Q8_0_QK);
                let qx0 = _mm512_castsi512_si256(qx_z);
                let qx1 = _mm512_extracti64x4_epi64::<1>(qx_z);
                let qw_abs0 = _mm256_abs_epi8(qw0);
                let qw_abs1 = _mm256_abs_epi8(qw1);
                let qx_s0 = _mm256_sign_epi8(qx0, qw0);
                let qx_s1 = _mm256_sign_epi8(qx1, qw1);
                let qw_a_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(qw_abs0), qw_abs1);
                let qx_s_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(qx_s0), qx_s1);
                let prod = _mm512_maddubs_epi16(qw_a_z, qx_s_z);
                let sum32_z = _mm512_madd_epi16(prod, ones512);
                let lo_ymm = _mm512_castsi512_si256(sum32_z);
                let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
                let iprod0 = hadd_i32_ymm(lo_ymm);
                let iprod1 = hadd_i32_ymm(hi_ymm);
                // Two SEPARATE f32 adds (not `sumf += a + b`) — matches the scalar oracle's
                // per-block sequential accumulation order exactly (f32 addition isn't associative).
                sumf += d_arr[b0] * q8.d[b0] * iprod0 as f32;
                sumf += d_arr[b1] * q8.d[b1] * iprod1 as f32;
            }
            if nb % 2 == 1 {
                let b = nb - 1;
                let qw = load256(row, b * bpr + 2);
                let q8v = load256(&q8.qs, b * Q8_0_QK);
                let qw_abs = _mm256_abs_epi8(qw);
                let qx_signed = _mm256_sign_epi8(q8v, qw);
                let prod = _mm256_maddubs_epi16(qw_abs, qx_signed);
                let sum32 = _mm256_madd_epi16(prod, ones256);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * iprod as f32;
            }
            out[r] = sumf;
        }
    }
}
