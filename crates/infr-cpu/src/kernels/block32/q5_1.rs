//! Q5_1 batch dots over native 32-element blocks.

use super::*;

// What the kernels below load at once fits the pieces they cut it from, as far as the block
// layout decides their lengths (the load helpers only `debug_assert!` it).
const _: () = assert!(Q5_1_QK >= 32);

/// Batched Q5_1 dot at native 32-block granularity. Q5_1 is the AFFINE sibling of Q5_0: the same
/// 32-weight, 5-bit block (4 nibble bits from `qs` + 1 high bit from `qh`, `code ∈ 0..31`), but
/// `y = d_w·q5 + m_w` (like Q4_1's `+m`, NOT Q5_0's `−16` offset; a separate per-block f16 `m` min
/// is added). Per activation block (`a_i ≈ as·qa_i`, `Q8x32` carries `as` and `bsum = Σqa_i`):
/// `Σy·x = Σ(d_w·q5_i + m_w)·a_i = as·( d_w·Σ(q5_i·qa_i) + m_w·Σqa_i ) = as·( d_w·iprod + m_w·bsum )`.
/// Block stride is 24 bytes (`[f16 d][f16 m][u8 qh[4]][u8 qs[16]]`); the `qh` 5th-bit assembly is
/// identical to [`vec_dot_q5_0_32_batch`] (per `dequant_block`'s Q5_1 case). Reuses the same `Q8x32`
/// activation unchanged; `iprod` is the identical `maddubs/dpbusd` unsigned·signed dot.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q5_1_32_batch<const CAPPED: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % Q5_1_QK,
        0,
        "vec_dot_q5_1_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses the VNNI tier (AVX-512BW, AVX-512 VNNI and AVX-512VL). The
            // kernel runs `assert_q8x32_batch_bounds` before its first load, so the row, every
            // activation and `out` are long enough; the load widths rest on the assertion on
            // `Q5_1_QK` at the top of this file.
            return unsafe { vec_dot_q5_1_32_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the first arm.
            return unsafe { vec_dot_q5_1_32_batch_avxvnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the first arm.
            return unsafe { vec_dot_q5_1_32_batch_avx2(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q5_1_32_batch(row, q8s, in_f, out) };
    }
    vec_dot_q5_1_32_batch_scalar(row, q8s, in_f, out);
}

/// Expand one weight row's Q5_1 codes (5-bit, 0..31, the UNSIGNED values) into a flat `[nb*32]` u8
/// buffer ONCE per row — the affine analogue of [`q5_0_expand_codes`] (`d` AND `m` per block, block
/// stride 24, `qh` at byte 4, `qs` at byte 8). Returns `(flat, d_arr, m_arr)`; `flat[b*32 + j]` =
/// code j of block b (j 0..15 = lo nibbles + `xh0` high bit, 16..31 = hi nibbles + `xh1` high bit).
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn q5_1_expand_codes(row: &[u8], nb: usize, bpr: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let mut flat = vec![0u8; nb * Q5_1_QK];
    let mut d_arr = vec![0f32; nb];
    let mut m_arr = vec![0f32; nb];
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        d_arr[b] = rdf16(&blk[Q5_1_D..Q5_1_D + 2]);
        m_arr[b] = rdf16(&blk[Q5_1_MIN..Q5_1_MIN + 2]);
        let qh = u32::from_le_bytes(
            blk[4..8]
                .try_into()
                .expect("the slice has the array's length"),
        );
        let qs = &blk[8..Q5_1_BYTES];
        let f = &mut flat[b * Q5_1_QK..b * Q5_1_QK + Q5_1_QK];
        for j in 0..16 {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let xh1 = (qh >> (j + 12)) & 0x10;
            f[j] = (qs[j] as u32 & 0x0F | xh0) as u8;
            f[j + 16] = (qs[j] as u32 >> 4 | xh1) as u8;
        }
    }
    (flat, d_arr, m_arr)
}

/// AVX2 kernel for `vec_dot_q5_1_32_batch`: codes pre-expanded once, one `maddubs(code_u8, q8_s8)`
/// block dot per (row, block) — codes ≤31 × |q8| ≤127 can't saturate the i16 pair sums.
/// Bit-identical to the scalar oracle (integer dot exact; the affine per-block f32 accumulation
/// expression `as·(d·iprod + m·bsum)` and order are unchanged). Mirrors
/// [`vec_dot_q5_0_32_dec_avx2`] with `+m·bsum` in place of `−16·bsum`.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: `assert_q8x32_batch_bounds` runs before
/// the first load and bounds the row, every activation and `out`; the decoded codes are allocated
/// for this call's blocks. The load widths rest on the assertion on `Q5_1_QK` at the top of this
/// file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q5_1_32_batch_avx2(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q5_1_QK;
    let bpr = Q5_1_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q5_1_32_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q5_1_QK),
        true,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let (flat, d_arr, m_arr) = q5_1_expand_codes(row, nb, bpr);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                let code = load256(&flat, b * Q5_1_QK);
                let q8v = load256(&q8.qs, b * Q5_1_QK);
                let prod = _mm256_maddubs_epi16(code, q8v);
                let sum32 = _mm256_madd_epi16(prod, ones);
                let iprod = hadd_i32_ymm(sum32);
                sumf += q8.d[b] * (d_arr[b] * iprod as f32 + m_arr[b] * q8.bsum[b] as f32);
            }
            out[r] = sumf;
        }
    }
}

/// 256-bit AVX-VNNI kernel for `vec_dot_q5_1_32_batch`: replaces the AVX2 `maddubs`+`madd` pair
/// with `_mm256_dpbusd_avx_epi32`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: `assert_q8x32_batch_bounds`
/// runs before the first load and bounds the row, every activation and `out`; the decoded codes
/// are allocated for this call's blocks. The load widths rest on the assertion on `Q5_1_QK` at the
/// top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q5_1_32_batch_avxvnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q5_1_QK;
    let bpr = Q5_1_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q5_1_32_batch_avxvnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q5_1_QK),
        true,
        out,
    );
    let zero = _mm256_setzero_si256();
    let (flat, d_arr, m_arr) = q5_1_expand_codes(row, nb, bpr);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                let code = load256(&flat, b * Q5_1_QK);
                let q8v = load256(&q8.qs, b * Q5_1_QK);
                let sum32 = _mm256_dpbusd_avx_epi32(zero, code, q8v);
                let iprod = hadd_i32_ymm(sum32);
                sumf += q8.d[b] * (d_arr[b] * iprod as f32 + m_arr[b] * q8.bsum[b] as f32);
            }
            out[r] = sumf;
        }
    }
}

/// AVX512-VNNI kernel for `vec_dot_q5_1_32_batch`: two blocks per zmm, `dpbusd` in place of the
/// maddubs+madd pair (see the AVX2 variant's bit-identity note; the two per-block f32 adds stay
/// SEPARATE and in scalar order). Mirrors [`vec_dot_q5_0_32_dec_vnni`] with the affine form.
///
/// # Safety
/// The CPU must have AVX-512BW, AVX-512 VNNI and AVX-512VL. No length is the caller's duty:
/// `assert_q8x32_batch_bounds` runs before the first load and bounds the row, every activation and
/// `out`; the decoded codes are allocated for this call's blocks. The load widths rest on the
/// assertion on `Q5_1_QK` at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q5_1_32_batch_vnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q5_1_QK;
    let bpr = Q5_1_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q5_1_32_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q5_1_QK),
        true,
        out,
    );
    let pairs = nb / 2;
    let (flat, d_arr, m_arr) = q5_1_expand_codes(row, nb, bpr);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for k in 0..pairs {
                let (b0, b1) = (2 * k, 2 * k + 1);
                let code_z = load512(&flat, b0 * Q5_1_QK);
                let qx_z = load512(&q8.qs, b0 * Q5_1_QK);
                let sum32_z = _mm512_dpbusd_epi32(_mm512_setzero_si512(), code_z, qx_z);
                let lo_ymm = _mm512_castsi512_si256(sum32_z);
                let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
                let iprod0 = hadd_i32_ymm(lo_ymm);
                let iprod1 = hadd_i32_ymm(hi_ymm);
                sumf += q8.d[b0] * (d_arr[b0] * iprod0 as f32 + m_arr[b0] * q8.bsum[b0] as f32);
                sumf += q8.d[b1] * (d_arr[b1] * iprod1 as f32 + m_arr[b1] * q8.bsum[b1] as f32);
            }
            if nb % 2 == 1 {
                let b = nb - 1;
                let code = load256(&flat, b * Q5_1_QK);
                let q8v = load256(&q8.qs, b * Q5_1_QK);
                let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), code, q8v);
                let iprod = hadd_i32_ymm(sum32);
                sumf += q8.d[b] * (d_arr[b] * iprod as f32 + m_arr[b] * q8.bsum[b] as f32);
            }
            out[r] = sumf;
        }
    }
}

/// Scalar oracle for `vec_dot_q5_1_32_batch` (also the non-x86 path). Affine `as·(d·iprod + m·bsum)`
/// with Q5_0's 5-bit (4 nibble + 1 high) code assembly.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) fn vec_dot_q5_1_32_batch_scalar(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / Q5_1_QK;
    let bpr = Q5_1_BYTES; // f16 d (2B) + f16 m (2B) + u32 qh (4B) + 16 × packed-nibble qs
    let mut d_arr = vec![0f32; nb];
    let mut m_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q5_1_D..b * bpr + Q5_1_D + 2]);
        m_arr[b] = rdf16(&row[b * bpr + Q5_1_MIN..b * bpr + Q5_1_MIN + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let qh = u32::from_le_bytes(
                blk[4..8]
                    .try_into()
                    .expect("the slice has the array's length"),
            );
            let qs = &blk[8..Q5_1_BYTES];
            let q8b = &q8.qs[b * Q5_1_QK..b * Q5_1_QK + Q5_1_QK];
            let mut iprod = 0i32;
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let code0 = ((qs[j] as u32 & 0x0F) | xh0) as i32;
                let code1 = ((qs[j] as u32 >> 4) | xh1) as i32;
                iprod += code0 * q8b[j] as i32 + code1 * q8b[j + 16] as i32;
            }
            sumf += q8.d[b] * (d_arr[b] * iprod as f32 + m_arr[b] * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}
