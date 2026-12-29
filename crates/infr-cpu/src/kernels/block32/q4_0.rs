//! Q4_0 batch dots over native 32-element blocks.

use super::*;

// What the kernels below load at once fits the pieces they cut it from, as far as the block
// layout decides their lengths (the load helpers only `debug_assert!` it).
const _: () = assert!(Q4_0_QK >= 32);

/// Batched Q4_0 dot at native 32-block granularity: `y = d_w·(code−8)`, `code ∈ 0..15` (4 nibble
/// bits from `qs`, per `dequant_block`'s Q4_0 case) — so
/// `Σy·x = d_w·(Σcode·x − 8·Σx) ≈ d_w·d8·(Σcode·q8 − 8·bsum)`. Q4_0 is [`vec_dot_q5_0_32_batch`]
/// without the 5th (`qh`) bit and with offset 8 not 16; block stride is 18 bytes not 22.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q4_0_32_batch<const CAPPED: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % Q4_0_QK,
        0,
        "vec_dot_q4_0_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses the VNNI tier (AVX-512BW, AVX-512 VNNI and AVX-512VL). The
            // kernel runs `assert_q8x32_batch_bounds` before its first load, so the row, every
            // activation and `out` are long enough; the load widths rest on the assertion on
            // `Q4_0_QK` at the top of this file.
            return unsafe { vec_dot_q4_0_32_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the first arm.
            return unsafe { vec_dot_q4_0_32_batch_avxvnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the first arm.
            return unsafe { vec_dot_q4_0_32_batch_avx2(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q4_0_32_batch(row, q8s, in_f, out) };
    }
    vec_dot_q4_0_32_batch_scalar(row, q8s, in_f, out);
}

/// Expand one weight row's Q4_0 codes (4-bit, 0..15, the UNSIGNED pre-`−8` values) into a flat
/// `[nb*32]` u8 buffer ONCE per row (mirrors [`q5_0_expand_codes`] without the `qh` high bit).
/// Shared by the SIMD kernels; layout `flat[b*32 + j]` = code j of block b (j 0..15 = lo nibbles,
/// 16..31 = hi).
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn q4_0_expand_codes(row: &[u8], nb: usize, bpr: usize) -> (Vec<u8>, Vec<f32>) {
    let mut flat = vec![0u8; nb * Q4_0_QK];
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        d_arr[b] = rdf16(&blk[Q4_0_D..Q4_0_D + 2]);
        let qs = &blk[2..Q4_0_BYTES];
        let f = &mut flat[b * Q4_0_QK..b * Q4_0_QK + Q4_0_QK];
        for j in 0..16 {
            f[j] = qs[j] & 0x0F;
            f[j + 16] = qs[j] >> 4;
        }
    }
    (flat, d_arr)
}

/// AVX2 kernel for `vec_dot_q4_0_32_batch`: codes pre-expanded once (see [`q4_0_expand_codes`]),
/// then one `maddubs(code_u8, q8_s8)` block dot per (row, block) — codes ≤15 × |q8| ≤127 can't
/// saturate the i16 pair sums. Bit-identical to the scalar oracle (integer dot exact; the
/// per-block f32 accumulation expression and order are unchanged). Mirrors
/// [`vec_dot_q5_0_32_dec_avx2`] with offset 8 instead of 16.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: `assert_q8x32_batch_bounds` runs before
/// the first load and bounds the row, every activation and `out`; the decoded codes are allocated
/// for this call's blocks. The load widths rest on the assertion on `Q4_0_QK` at the top of this
/// file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q4_0_32_batch_avx2(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q4_0_QK;
    let bpr = Q4_0_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q4_0_32_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q4_0_QK),
        true,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let (flat, d_arr) = q4_0_expand_codes(row, nb, bpr);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                let code = load256(&flat, b * Q4_0_QK);
                let q8v = load256(&q8.qs, b * Q4_0_QK);
                let prod = _mm256_maddubs_epi16(code, q8v);
                let sum32 = _mm256_madd_epi16(prod, ones);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 8.0 * q8.bsum[b] as f32);
            }
            out[r] = sumf;
        }
    }
}

/// 256-bit AVX-VNNI kernel for `vec_dot_q4_0_32_batch`: replaces the AVX2 `maddubs`+`madd` pair
/// with `_mm256_dpbusd_avx_epi32`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: `assert_q8x32_batch_bounds`
/// runs before the first load and bounds the row, every activation and `out`; the decoded codes
/// are allocated for this call's blocks. The load widths rest on the assertion on `Q4_0_QK` at the
/// top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q4_0_32_batch_avxvnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q4_0_QK;
    let bpr = Q4_0_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q4_0_32_batch_avxvnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q4_0_QK),
        true,
        out,
    );
    let zero = _mm256_setzero_si256();
    let (flat, d_arr) = q4_0_expand_codes(row, nb, bpr);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                let code = load256(&flat, b * Q4_0_QK);
                let q8v = load256(&q8.qs, b * Q4_0_QK);
                let sum32 = _mm256_dpbusd_avx_epi32(zero, code, q8v);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 8.0 * q8.bsum[b] as f32);
            }
            out[r] = sumf;
        }
    }
}

/// AVX512-VNNI kernel for `vec_dot_q4_0_32_batch`: two blocks per zmm, `dpbusd` in place of the
/// maddubs+madd pair (see the AVX2 variant's bit-identity note; the two per-block f32 adds stay
/// SEPARATE and in scalar order). Mirrors [`vec_dot_q5_0_32_dec_vnni`] with offset 8.
///
/// # Safety
/// The CPU must have AVX-512BW, AVX-512 VNNI and AVX-512VL. No length is the caller's duty:
/// `assert_q8x32_batch_bounds` runs before the first load and bounds the row, every activation and
/// `out`; the decoded codes are allocated for this call's blocks. The load widths rest on the
/// assertion on `Q4_0_QK` at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q4_0_32_batch_vnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q4_0_QK;
    let bpr = Q4_0_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q4_0_32_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q4_0_QK),
        true,
        out,
    );
    let pairs = nb / 2;
    let (flat, d_arr) = q4_0_expand_codes(row, nb, bpr);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for k in 0..pairs {
                let (b0, b1) = (2 * k, 2 * k + 1);
                let code_z = load512(&flat, b0 * Q4_0_QK);
                let qx_z = load512(&q8.qs, b0 * Q4_0_QK);
                let sum32_z = _mm512_dpbusd_epi32(_mm512_setzero_si512(), code_z, qx_z);
                let lo_ymm = _mm512_castsi512_si256(sum32_z);
                let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
                let iprod0 = hadd_i32_ymm(lo_ymm);
                let iprod1 = hadd_i32_ymm(hi_ymm);
                sumf += d_arr[b0] * q8.d[b0] * (iprod0 as f32 - 8.0 * q8.bsum[b0] as f32);
                sumf += d_arr[b1] * q8.d[b1] * (iprod1 as f32 - 8.0 * q8.bsum[b1] as f32);
            }
            if nb % 2 == 1 {
                let b = nb - 1;
                let code = load256(&flat, b * Q4_0_QK);
                let q8v = load256(&q8.qs, b * Q4_0_QK);
                let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), code, q8v);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 8.0 * q8.bsum[b] as f32);
            }
            out[r] = sumf;
        }
    }
}

/// Scalar oracle for `vec_dot_q4_0_32_batch` (also the non-x86 path).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) fn vec_dot_q4_0_32_batch_scalar(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / Q4_0_QK;
    let bpr = Q4_0_BYTES; // f16 d (2B) + 16 × packed-nibble qs
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q4_0_D..b * bpr + Q4_0_D + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let qs = &blk[2..Q4_0_BYTES];
            let q8b = &q8.qs[b * Q4_0_QK..b * Q4_0_QK + Q4_0_QK];
            let mut iprod = 0i32;
            for j in 0..16 {
                let code0 = (qs[j] & 0x0F) as i32;
                let code1 = (qs[j] >> 4) as i32;
                iprod += code0 * q8b[j] as i32 + code1 * q8b[j + 16] as i32;
            }
            sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 8.0 * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}
