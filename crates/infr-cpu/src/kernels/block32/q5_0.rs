//! Q5_0 batch dots over native 32-element blocks.

use super::*;

// What the kernels below load at once fits the pieces they cut it from, as far as the block
// layout decides their lengths (the load helpers only `debug_assert!` it).
const _: () = assert!(Q5_0_QK >= 32);

/// Batched Q5_0 dot at native 32-block granularity: `y = d_w·(code−16)`, `code ∈ 0..31` (4 nibble
/// bits from `qs` + 1 high bit from `qh`, per `dequant_block`'s Q5_0 case) — so
/// `Σy·x = d_w·(Σcode·x − 16·Σx) ≈ d_w·d8·(Σcode·q8 − 16·bsum)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q5_0_32_batch<const CAPPED: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % Q5_0_QK,
        0,
        "vec_dot_q5_0_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    if let Some(k) = rows::Q5_0Rows::<CAPPED>::new(in_f) {
        return k.batch(row, q8s, out);
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q5_0_32_batch(row, q8s, in_f, out) };
    }
    vec_dot_q5_0_32_batch_scalar(row, q8s, in_f, out);
}

/// Expand one weight row's Q5_0 codes (5-bit, 0..31, the UNSIGNED pre-`−16` values) into a
/// flat `[nb*32]` u8 buffer (`dec.codes`, with each block's scale in `dec.d`) ONCE per row:
/// decoding nibble+high-bit per (activation-row, block) would multiply the decode cost by the
/// batch size. Shared by the SIMD kernels; layout
/// `flat[b*32 + j]` = code j of block b (j 0..15 = lo nibbles, 16..31 = hi).
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) fn q5_0_expand_codes(row: &[u8], nb: usize, dec: &mut rows::Q5_0Dec) {
    let bpr = Q5_0_BYTES;
    dec.codes.resize(nb * Q5_0_QK, 0);
    dec.d.resize(nb, 0.0);
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        dec.d[b] = rdf16(&blk[Q5_0_D..Q5_0_D + 2]);
        let qh = u32::from_le_bytes(
            blk[2..6]
                .try_into()
                .expect("the slice has the array's length"),
        );
        let qs = &blk[6..Q5_0_BYTES];
        let f = &mut dec.codes[b * Q5_0_QK..b * Q5_0_QK + Q5_0_QK];
        for j in 0..16 {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let xh1 = (qh >> (j + 12)) & 0x10;
            f[j] = (qs[j] as u32 & 0x0F | xh0) as u8;
            f[j + 16] = (qs[j] as u32 >> 4 | xh1) as u8;
        }
    }
}

/// The AVX2 per-token dots of [`vec_dot_q5_0_32_batch`] over a row
/// [`q5_0_expand_codes`] decoded.
///
/// One `maddubs(code_u8, q8_s8)` block dot per (row, block) — codes ≤31 × |q8| ≤127 can't
/// saturate the i16 pair sums. Bit-identical to the scalar oracle (integer dot exact; the
/// per-block f32 accumulation expression and order are unchanged).
///
/// # Safety
/// The CPU must have `avx2`, and `dec` must be a whole decoded row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q5_0_32_dec_avx2(
    dec: &rows::Q5_0Dec,
    q8s: &[Q8x32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = dec.nb();
    assert_q8x32_batch_bounds(
        "vec_dot_q5_0_32_dec_avx2",
        &[],
        0,
        q8s,
        nb.saturating_mul(Q5_0_QK),
        true,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let (flat, d_arr) = (&dec.codes, &dec.d);
    // SAFETY: `dec.nb()` checked the decoded row and `assert_q8x32_batch_bounds` every activation
    // for its blocks, so each load is inside them; the widths rest on the assertion on `Q5_0_QK` in
    // this file. The CPU features the calls need are among this fn's.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                let code = load256(flat, b * Q5_0_QK);
                let q8v = load256(&q8.qs, b * Q5_0_QK);
                let prod = _mm256_maddubs_epi16(code, q8v);
                let sum32 = _mm256_madd_epi16(prod, ones);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 16.0 * q8.bsum[b] as f32);
            }
            out[r] = sumf;
        }
    }
}

/// The 256-bit AVX-VNNI per-token dots of [`vec_dot_q5_0_32_batch`] over a row
/// [`q5_0_expand_codes`] decoded.
///
/// # Safety
/// The CPU must have `avx2,avxvnni`, and `dec` must be a whole decoded row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q5_0_32_dec_avxvnni(
    dec: &rows::Q5_0Dec,
    q8s: &[Q8x32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = dec.nb();
    assert_q8x32_batch_bounds(
        "vec_dot_q5_0_32_dec_avxvnni",
        &[],
        0,
        q8s,
        nb.saturating_mul(Q5_0_QK),
        true,
        out,
    );
    let zero = _mm256_setzero_si256();
    let (flat, d_arr) = (&dec.codes, &dec.d);
    // SAFETY: `dec.nb()` checked the decoded row and `assert_q8x32_batch_bounds` every activation
    // for its blocks, so each load is inside them; the widths rest on the assertion on `Q5_0_QK` in
    // this file. The CPU features the calls need are among this fn's.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                let code = load256(flat, b * Q5_0_QK);
                let q8v = load256(&q8.qs, b * Q5_0_QK);
                let sum32 = _mm256_dpbusd_avx_epi32(zero, code, q8v);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 16.0 * q8.bsum[b] as f32);
            }
            out[r] = sumf;
        }
    }
}

/// The AVX-512 VNNI per-token dots of [`vec_dot_q5_0_32_batch`] over a row
/// [`q5_0_expand_codes`] decoded.
///
/// Two blocks per zmm, `dpbusd` in place of the maddubs+madd pair (see the AVX2 variant's
/// bit-identity note; the two per-block f32 adds stay SEPARATE and in scalar order).
///
/// # Safety
/// The CPU must have `avx512bw,avx512vnni,avx512vl`, and `dec` must be a whole decoded row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q5_0_32_dec_vnni(
    dec: &rows::Q5_0Dec,
    q8s: &[Q8x32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = dec.nb();
    assert_q8x32_batch_bounds(
        "vec_dot_q5_0_32_dec_vnni",
        &[],
        0,
        q8s,
        nb.saturating_mul(Q5_0_QK),
        true,
        out,
    );
    let pairs = nb / 2;
    let (flat, d_arr) = (&dec.codes, &dec.d);
    // SAFETY: `dec.nb()` checked the decoded row and `assert_q8x32_batch_bounds` every activation
    // for its blocks. A 64-byte load starts at an even block below `2 * pairs`, a 32-byte one at
    // the last block; the widths rest on the assertion on `Q5_0_QK` in this file. The CPU features
    // the calls need are among this fn's.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for k in 0..pairs {
                let (b0, b1) = (2 * k, 2 * k + 1);
                let code_z = load512(flat, b0 * Q5_0_QK);
                let qx_z = load512(&q8.qs, b0 * Q5_0_QK);
                let sum32_z = _mm512_dpbusd_epi32(_mm512_setzero_si512(), code_z, qx_z);
                let lo_ymm = _mm512_castsi512_si256(sum32_z);
                let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
                let iprod0 = hadd_i32_ymm(lo_ymm);
                let iprod1 = hadd_i32_ymm(hi_ymm);
                sumf += d_arr[b0] * q8.d[b0] * (iprod0 as f32 - 16.0 * q8.bsum[b0] as f32);
                sumf += d_arr[b1] * q8.d[b1] * (iprod1 as f32 - 16.0 * q8.bsum[b1] as f32);
            }
            if nb % 2 == 1 {
                let b = nb - 1;
                let code = load256(flat, b * Q5_0_QK);
                let q8v = load256(&q8.qs, b * Q5_0_QK);
                let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), code, q8v);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 16.0 * q8.bsum[b] as f32);
            }
            out[r] = sumf;
        }
    }
}

/// Scalar oracle for `vec_dot_q5_0_32_batch` (also the non-x86 path).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) fn vec_dot_q5_0_32_batch_scalar(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / Q5_0_QK;
    let bpr = Q5_0_BYTES; // f16 d (2B) + u32 qh (4B) + 16 × packed-nibble qs
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q5_0_D..b * bpr + Q5_0_D + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let qh = u32::from_le_bytes(
                blk[2..6]
                    .try_into()
                    .expect("the slice has the array's length"),
            );
            let qs = &blk[6..Q5_0_BYTES];
            let q8b = &q8.qs[b * Q5_0_QK..b * Q5_0_QK + Q5_0_QK];
            let mut iprod = 0i32;
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let code0 = ((qs[j] as u32 & 0x0F) | xh0) as i32;
                let code1 = ((qs[j] as u32 >> 4) | xh1) as i32;
                iprod += code0 * q8b[j] as i32 + code1 * q8b[j + 16] as i32;
            }
            sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 16.0 * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}
