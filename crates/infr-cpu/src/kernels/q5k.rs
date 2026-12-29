//! Q5_K dot kernels: one-row and batch variants at every SIMD tier.

use super::*;

// What the kernels below load at once fits the pieces they cut it from, as far as the block
// layout decides their lengths (the load helpers only `debug_assert!` it).
const _: () = assert!(Q5K_BYTES - 48 >= 128);
const _: () = assert!(Q5K_QK >= 256);

#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q5k<const CAPPED: bool>(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % Q5K_QK,
        0,
        "vec_dot_q5k: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW. Lengths are not this caller's duty: the kernel
            // loads only from range-checked sub-slices. The load widths rest on the `const`
            // assertions at the top of this file, `qh`'s on the literal `blk[16..48]`.
            return unsafe { vec_dot_q5k_avx512bw(row, q8, in_f) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the arm above.
            return unsafe { vec_dot_q5k_avxvnni(row, q8, in_f) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the arm above.
            return unsafe { vec_dot_q5k_avx2(row, q8, in_f) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q5k(row, q8, in_f) };
    }
    vec_dot_q5k_scalar(row, q8, in_f)
}

#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q5k_scalar(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let nb = in_f / Q5K_QK;
    let mut sumf = 0f32;
    for b in 0..nb {
        let blk = &row[b * Q5K_BYTES..b * Q5K_BYTES + Q5K_BYTES];
        let d = rdf16(&blk[Q5K_D..Q5K_D + 2]);
        let dmin = rdf16(&blk[Q5K_MIN..Q5K_MIN + 2]);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let ql = &blk[48..Q5K_BYTES];
        let q8b = &q8.qs[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
        let (mut sd, mut sm) = (0i32, 0i32);
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for j in 0..4usize {
            let (sc_e, m_e) = k4(2 * j, scales);
            let (sc_o, m_o) = k4(2 * j + 1, scales);
            let ql_chunk = &ql[j * 32..j * 32 + 32];
            let q8_e = &q8b[2 * j * 32..(2 * j + 1) * 32];
            let q8_o = &q8b[(2 * j + 1) * 32..(2 * j + 2) * 32];
            let bsum_e = q8.bsums[b * 8 + 2 * j];
            let bsum_o = q8.bsums[b * 8 + 2 * j + 1];
            let mut iprod_e = 0i32;
            let mut iprod_o = 0i32;
            for l in 0..32 {
                let v = ql_chunk[l];
                let q5_e = (v & 0xF) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 };
                let q5_o = (v >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 };
                iprod_e += q5_e * q8_e[l] as i32;
                iprod_o += q5_o * q8_o[l] as i32;
            }
            sd += sc_e as i32 * iprod_e + sc_o as i32 * iprod_o;
            sm += m_e as i32 * bsum_e + m_o as i32 * bsum_o;
            u1 <<= 2;
            u2 <<= 2;
        }
        sumf += q8.d[b] * (d * sd as f32 - dmin * sm as f32);
    }
    sumf
}

/// AVX2 kernel for `vec_dot_q5k`: one nibble-pair per iteration (64 elements = two 32-elem
/// sub-blocks).  High bit per element is extracted from `qh` using per-j bit masks: if the
/// bit is set the value adds 16.  `maddubs` works directly since q5 ∈ 0..31 (unsigned).
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: every load is inside a range-checked
/// sub-slice (of the weight row, the activation's codes or a buffer built here) or a fixed array,
/// and the other fields are indexed with checks. The load widths rest on the `const` assertions at
/// the top of this file, `qh`'s on the literal `blk[16..48]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q5k_avx2(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / Q5K_QK;
    let mut sumf = 0f32;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    let sixteen = _mm256_set1_epi8(0x10_u8 as i8);
    let ones = _mm256_set1_epi16(1i16);
    let zero = _mm256_setzero_si256();
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q5K_BYTES..b * Q5K_BYTES + Q5K_BYTES];
            let d = rdf16(&blk[Q5K_D..Q5K_D + 2]);
            let dmin = rdf16(&blk[Q5K_MIN..Q5K_MIN + 2]);
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let ql = &blk[48..Q5K_BYTES];
            let q8b = &q8.qs[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
            let qh_ymm = load256(qh, 0);
            let (mut sd, mut sm) = (0i32, 0i32);
            let mut u1 = 1u8;
            let mut u2 = 2u8;
            for j in 0..4usize {
                let (sc_e, m_e) = k4(2 * j, scales);
                let (sc_o, m_o) = k4(2 * j + 1, scales);
                // Unpack nibbles from ql[j*32..+32]
                let nibbles = load256(ql, j * 32);
                let lo_nib = _mm256_and_si256(nibbles, mask_lo);
                let hi_nib = _mm256_and_si256(_mm256_srli_epi16(nibbles, 4), mask_lo);
                // High-bit extraction: if (qh[l] & u) != 0 → add 16 to that element.
                let u1v = _mm256_set1_epi8(u1 as i8);
                let u2v = _mm256_set1_epi8(u2 as i8);
                let has_e = _mm256_and_si256(qh_ymm, u1v);
                let has_o = _mm256_and_si256(qh_ymm, u2v);
                // andnot(cmpeq_zero, 0x10) = 0x10 where nonzero, 0 otherwise
                let high_e = _mm256_andnot_si256(_mm256_cmpeq_epi8(has_e, zero), sixteen);
                let high_o = _mm256_andnot_si256(_mm256_cmpeq_epi8(has_o, zero), sixteen);
                let q5_e = _mm256_or_si256(lo_nib, high_e);
                let q5_o = _mm256_or_si256(hi_nib, high_o);
                // Load Q8 activation bytes for both sub-blocks
                let q8_e = load256(q8b, 2 * j * 32);
                let q8_o = load256(q8b, (2 * j + 1) * 32);
                // maddubs: q5 is u8 (0..31), q8 is i8 → direct, no sign trick needed
                let prod_e = _mm256_maddubs_epi16(q5_e, q8_e);
                let sum32_e = _mm256_madd_epi16(prod_e, ones);
                let iprod_e = hadd_i32_ymm(sum32_e);
                let prod_o = _mm256_maddubs_epi16(q5_o, q8_o);
                let sum32_o = _mm256_madd_epi16(prod_o, ones);
                let iprod_o = hadd_i32_ymm(sum32_o);
                let isum_e = q8.bsums[b * 8 + 2 * j];
                let isum_o = q8.bsums[b * 8 + 2 * j + 1];
                sd += sc_e as i32 * iprod_e + sc_o as i32 * iprod_o;
                sm += m_e as i32 * isum_e + m_o as i32 * isum_o;
                u1 <<= 2;
                u2 <<= 2;
            }
            sumf += q8.d[b] * (d * sd as f32 - dmin * sm as f32);
        }
    }
    sumf
}

/// 256-bit AVX-VNNI kernel for `vec_dot_q5k`: same nibble + `qh` high-bit unpack as
/// [`vec_dot_q5k_avx2`], replacing the `maddubs`+`madd` pair with `_mm256_dpbusd_avx_epi32`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row or the activation's codes), and the other fields are
/// indexed with checks. The load widths rest on the `const` assertions at the top of this file,
/// `qh`'s on the literal `blk[16..48]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q5k_avxvnni(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / Q5K_QK;
    let mut sumf = 0f32;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    let sixteen = _mm256_set1_epi8(0x10_u8 as i8);
    let zero = _mm256_setzero_si256();
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q5K_BYTES..b * Q5K_BYTES + Q5K_BYTES];
            let d = rdf16(&blk[Q5K_D..Q5K_D + 2]);
            let dmin = rdf16(&blk[Q5K_MIN..Q5K_MIN + 2]);
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let ql = &blk[48..Q5K_BYTES];
            let q8b = &q8.qs[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
            let qh_ymm = load256(qh, 0);
            let (mut sd, mut sm) = (0i32, 0i32);
            let mut u1 = 1u8;
            let mut u2 = 2u8;
            for j in 0..4usize {
                let (sc_e, m_e) = k4(2 * j, scales);
                let (sc_o, m_o) = k4(2 * j + 1, scales);
                let nibbles = load256(ql, j * 32);
                let lo_nib = _mm256_and_si256(nibbles, mask_lo);
                let hi_nib = _mm256_and_si256(_mm256_srli_epi16(nibbles, 4), mask_lo);
                let u1v = _mm256_set1_epi8(u1 as i8);
                let u2v = _mm256_set1_epi8(u2 as i8);
                let has_e = _mm256_and_si256(qh_ymm, u1v);
                let has_o = _mm256_and_si256(qh_ymm, u2v);
                let high_e = _mm256_andnot_si256(_mm256_cmpeq_epi8(has_e, zero), sixteen);
                let high_o = _mm256_andnot_si256(_mm256_cmpeq_epi8(has_o, zero), sixteen);
                let q5_e = _mm256_or_si256(lo_nib, high_e);
                let q5_o = _mm256_or_si256(hi_nib, high_o);
                let q8_e = load256(q8b, 2 * j * 32);
                let q8_o = load256(q8b, (2 * j + 1) * 32);
                let iprod_e = hadd_i32_ymm(_mm256_dpbusd_avx_epi32(zero, q5_e, q8_e));
                let iprod_o = hadd_i32_ymm(_mm256_dpbusd_avx_epi32(zero, q5_o, q8_o));
                let isum_e = q8.bsums[b * 8 + 2 * j];
                let isum_o = q8.bsums[b * 8 + 2 * j + 1];
                sd += sc_e as i32 * iprod_e + sc_o as i32 * iprod_o;
                sm += m_e as i32 * isum_e + m_o as i32 * isum_o;
                u1 <<= 2;
                u2 <<= 2;
            }
            sumf += q8.d[b] * (d * sd as f32 - dmin * sm as f32);
        }
    }
    sumf
}

/// AVX-512BW kernel for `vec_dot_q5k`: identical structure to the Q4_K AVX-512BW kernel but with
/// the 5th bit ORed in from `qh`.  Each iteration (k=0..4) processes one nibble pair (64 elements)
/// via a zmm.  The high bit is extracted from `qh_ymm` using per-k bit masks at ymm width; results
/// are inserted into zmm for the 512-bit `maddubs → madd` pass.
///
/// # Safety
/// The CPU must have AVX-512BW. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row, the activation's codes or a buffer built here) or a
/// fixed array, and the other fields are indexed with checks. The load widths rest on the `const`
/// assertions at the top of this file, `qh`'s on the literal `blk[16..48]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q5k_avx512bw(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / Q5K_QK;
    let mut sumf = 0f32;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    let sixteen = _mm256_set1_epi8(0x10_u8 as i8);
    let ones512 = _mm512_set1_epi16(1i16);
    let zero256 = _mm256_setzero_si256();
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q5K_BYTES..b * Q5K_BYTES + Q5K_BYTES];
            let d = rdf16(&blk[Q5K_D..Q5K_D + 2]);
            let dmin = rdf16(&blk[Q5K_MIN..Q5K_MIN + 2]);
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let ql = &blk[48..Q5K_BYTES];
            let q8b = &q8.qs[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
            let qh_ymm = load256(qh, 0);
            let (mut sd, mut sm) = (0i32, 0i32);
            let mut u1 = 1u8;
            let mut u2 = 2u8;
            for k in 0..4usize {
                let (sc_e, m_e) = k4(2 * k, scales);
                let (sc_o, m_o) = k4(2 * k + 1, scales);
                let nibbles = load256(ql, k * 32);
                let lo_nib = _mm256_and_si256(nibbles, mask_lo);
                let hi_nib = _mm256_and_si256(_mm256_srli_epi16(nibbles, 4), mask_lo);
                // High-bit extraction per bit pair
                let u1v = _mm256_set1_epi8(u1 as i8);
                let u2v = _mm256_set1_epi8(u2 as i8);
                let has_e = _mm256_and_si256(qh_ymm, u1v);
                let has_o = _mm256_and_si256(qh_ymm, u2v);
                let high_e = _mm256_andnot_si256(_mm256_cmpeq_epi8(has_e, zero256), sixteen);
                let high_o = _mm256_andnot_si256(_mm256_cmpeq_epi8(has_o, zero256), sixteen);
                // q5 values (0..31, unsigned)
                let q5_e = _mm256_or_si256(lo_nib, high_e);
                let q5_o = _mm256_or_si256(hi_nib, high_o);
                // Pack into zmm: lower 256 = even sub-block, upper 256 = odd sub-block
                let q5_zmm = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q5_e), q5_o);
                // 64 contiguous Q8 activation bytes for this pair
                let q8_zmm = load512(q8b, k * 64);
                let prod = _mm512_maddubs_epi16(q5_zmm, q8_zmm);
                let sum32_z = _mm512_madd_epi16(prod, ones512);
                let lo_ymm = _mm512_castsi512_si256(sum32_z);
                let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
                let iprod_e = hadd_i32_ymm(lo_ymm);
                let iprod_o = hadd_i32_ymm(hi_ymm);
                let isum_e = q8.bsums[b * 8 + 2 * k];
                let isum_o = q8.bsums[b * 8 + 2 * k + 1];
                sd += sc_e as i32 * iprod_e + sc_o as i32 * iprod_o;
                sm += m_e as i32 * isum_e + m_o as i32 * isum_o;
                u1 <<= 2;
                u2 <<= 2;
            }
            sumf += q8.d[b] * (d * sd as f32 - dmin * sm as f32);
        }
    }
    sumf
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q5k_batch_scalar(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let m = q8s.len();
    let nb = in_f / Q5K_QK;

    // Pre-expand Q5 values (0–31) into flat[b*256..b*256+256].
    // Layout: flat[b*256 + s*32 .. +32] = q5 for sub-block s (same as Q4K flat layout).
    let mut d_arr = vec![0f32; nb];
    let mut dmin_arr = vec![0f32; nb];
    let mut sc_arr = vec![0u32; nb * 8];
    let mut m_arr = vec![0u32; nb * 8];
    let mut q5_flat = vec![0u8; nb * Q5K_QK];

    for b in 0..nb {
        let blk = &row[b * Q5K_BYTES..b * Q5K_BYTES + Q5K_BYTES];
        d_arr[b] = rdf16(&blk[Q5K_D..Q5K_D + 2]);
        dmin_arr[b] = rdf16(&blk[Q5K_MIN..Q5K_MIN + 2]);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let ql = &blk[48..Q5K_BYTES];
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for j in 0..4usize {
            let (sc_e, m_e) = k4(2 * j, scales);
            let (sc_o, m_o) = k4(2 * j + 1, scales);
            sc_arr[b * 8 + 2 * j] = sc_e;
            m_arr[b * 8 + 2 * j] = m_e;
            sc_arr[b * 8 + 2 * j + 1] = sc_o;
            m_arr[b * 8 + 2 * j + 1] = m_o;
            let base_e = b * Q5K_QK + (2 * j) * 32;
            let base_o = b * Q5K_QK + (2 * j + 1) * 32;
            for l in 0..32 {
                let v = ql[j * 32 + l];
                q5_flat[base_e + l] = (v & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 };
                q5_flat[base_o + l] = (v >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }

    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let (mut sd, mut sm) = (0i32, 0i32);
            for j in 0..4usize {
                let mut iprod_e = 0i32;
                let mut iprod_o = 0i32;
                let fe = &q5_flat[b * Q5K_QK + (2 * j) * 32..b * Q5K_QK + (2 * j) * 32 + 32];
                let fo =
                    &q5_flat[b * Q5K_QK + (2 * j + 1) * 32..b * Q5K_QK + (2 * j + 1) * 32 + 32];
                let q8e = &q8.qs[b * Q5K_QK + (2 * j) * 32..b * Q5K_QK + (2 * j) * 32 + 32];
                let q8o = &q8.qs[b * Q5K_QK + (2 * j + 1) * 32..b * Q5K_QK + (2 * j + 1) * 32 + 32];
                for l in 0..32 {
                    iprod_e += fe[l] as i32 * q8e[l] as i32;
                    iprod_o += fo[l] as i32 * q8o[l] as i32;
                }
                sd += sc_arr[b * 8 + 2 * j] as i32 * iprod_e
                    + sc_arr[b * 8 + 2 * j + 1] as i32 * iprod_o;
                sm += m_arr[b * 8 + 2 * j] as i32 * q8.bsums[b * 8 + 2 * j]
                    + m_arr[b * 8 + 2 * j + 1] as i32 * q8.bsums[b * 8 + 2 * j + 1];
            }
            sumf += q8.d[b] * (d_arr[b] * sd as f32 - dmin_arr[b] * sm as f32);
        }
        out[r] = sumf;
    }
}

/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: every load is inside a range-checked
/// sub-slice (of the weight row, the activation's codes or a buffer built here) or a fixed array,
/// and the other fields are indexed with checks. The load widths rest on the `const` assertions at
/// the top of this file, `qh`'s on the literal `blk[16..48]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q5k_batch_avx2(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / Q5K_QK;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    let sixteen = _mm256_set1_epi8(0x10_u8 as i8);
    let ones = _mm256_set1_epi16(1i16);
    let zero = _mm256_setzero_si256();

    // Pre-expand q5 values (0–31) using the same AVX2 logic as the single-token kernel.
    // flat[b*256 + k*64..+32] = even sub-block 2k (lo nibble + high bit),
    // flat[b*256 + k*64+32..+32] = odd sub-block 2k+1 (hi nibble + high bit).
    let mut d_arr = vec![0f32; nb];
    let mut dmin_arr = vec![0f32; nb];
    let mut sc_arr = vec![[0u32; 8]; nb];
    let mut m_arr = vec![[0u32; 8]; nb];
    let mut q5_flat = vec![0u8; nb * Q5K_QK];

    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives. Each store writes
    // 32 bytes of the 256-byte piece `flat`, at `k * 64` or `k * 64 + 32` with `k < 4`. The CPU
    // features the calls need are among this fn's.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q5K_BYTES..b * Q5K_BYTES + Q5K_BYTES];
            d_arr[b] = rdf16(&blk[Q5K_D..Q5K_D + 2]);
            dmin_arr[b] = rdf16(&blk[Q5K_MIN..Q5K_MIN + 2]);
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let ql = &blk[48..Q5K_BYTES];
            for s in 0..8usize {
                let (sc, mv) = k4(s, scales);
                sc_arr[b][s] = sc;
                m_arr[b][s] = mv;
            }
            let qh_ymm = load256(qh, 0);
            let flat = &mut q5_flat[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
            let mut u1 = 1u8;
            let mut u2 = 2u8;
            for k in 0..4usize {
                let nibbles = load256(ql, k * 32);
                let lo_nib = _mm256_and_si256(nibbles, mask_lo);
                let hi_nib = _mm256_and_si256(_mm256_srli_epi16(nibbles, 4), mask_lo);
                let u1v = _mm256_set1_epi8(u1 as i8);
                let u2v = _mm256_set1_epi8(u2 as i8);
                let has_e = _mm256_and_si256(qh_ymm, u1v);
                let has_o = _mm256_and_si256(qh_ymm, u2v);
                let high_e = _mm256_andnot_si256(_mm256_cmpeq_epi8(has_e, zero), sixteen);
                let high_o = _mm256_andnot_si256(_mm256_cmpeq_epi8(has_o, zero), sixteen);
                let q5_e = _mm256_or_si256(lo_nib, high_e);
                let q5_o = _mm256_or_si256(hi_nib, high_o);
                _mm256_storeu_si256(flat[k * 64..].as_mut_ptr() as *mut __m256i, q5_e);
                _mm256_storeu_si256(flat[k * 64 + 32..].as_mut_ptr() as *mut __m256i, q5_o);
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }

    // SAFETY: Each load is inside a range-checked 256-byte piece of the decoded codes or of the
    // activation; the widths rest on the assertion on `Q5K_QK` above. The CPU features the calls
    // need are among this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let (mut sd, mut sm) = (0i32, 0i32);
                let flat = &q5_flat[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
                let q8b = &q8.qs[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
                for j in 0..4usize {
                    let (sc_e, m_e) = (sc_arr[b][2 * j], m_arr[b][2 * j]);
                    let (sc_o, m_o) = (sc_arr[b][2 * j + 1], m_arr[b][2 * j + 1]);
                    let q5_e = load256(flat, j * 64);
                    let q5_o = load256(flat, j * 64 + 32);
                    let q8_e = load256(q8b, 2 * j * 32);
                    let q8_o = load256(q8b, (2 * j + 1) * 32);
                    let prod_e = _mm256_maddubs_epi16(q5_e, q8_e);
                    let sum32_e = _mm256_madd_epi16(prod_e, ones);
                    let iprod_e = hadd_i32_ymm(sum32_e);
                    let prod_o = _mm256_maddubs_epi16(q5_o, q8_o);
                    let sum32_o = _mm256_madd_epi16(prod_o, ones);
                    let iprod_o = hadd_i32_ymm(sum32_o);
                    let isum_e = q8.bsums[b * 8 + 2 * j];
                    let isum_o = q8.bsums[b * 8 + 2 * j + 1];
                    sd += sc_e as i32 * iprod_e + sc_o as i32 * iprod_o;
                    sm += m_e as i32 * isum_e + m_o as i32 * isum_o;
                }
                sumf += q8.d[b] * (d_arr[b] * sd as f32 - dmin_arr[b] * sm as f32);
            }
            out[r] = sumf;
        }
    }
}

/// # Safety
/// The CPU must have AVX-512BW. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row, the activation's codes or a buffer built here) or a
/// fixed array, and the other fields are indexed with checks. The load widths rest on the `const`
/// assertions at the top of this file, `qh`'s on the literal `blk[16..48]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q5k_batch_avx512bw(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / Q5K_QK;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    let sixteen = _mm256_set1_epi8(0x10_u8 as i8);
    let ones512 = _mm512_set1_epi16(1i16);
    let zero256 = _mm256_setzero_si256();

    // Pre-expand q5: same flat layout as AVX2 batch (k*64 = [even 32B, odd 32B]).
    let mut d_arr = vec![0f32; nb];
    let mut dmin_arr = vec![0f32; nb];
    let mut sc_arr = vec![[0u32; 8]; nb];
    let mut m_arr = vec![[0u32; 8]; nb];
    let mut q5_flat = vec![0u8; nb * Q5K_QK];

    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives. Each store writes
    // 32 bytes of the 256-byte piece `flat`, at `k * 64` or `k * 64 + 32` with `k < 4`. The CPU
    // features the calls need are among this fn's.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q5K_BYTES..b * Q5K_BYTES + Q5K_BYTES];
            d_arr[b] = rdf16(&blk[Q5K_D..Q5K_D + 2]);
            dmin_arr[b] = rdf16(&blk[Q5K_MIN..Q5K_MIN + 2]);
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let ql = &blk[48..Q5K_BYTES];
            for s in 0..8usize {
                let (sc, mv) = k4(s, scales);
                sc_arr[b][s] = sc;
                m_arr[b][s] = mv;
            }
            let qh_ymm = load256(qh, 0);
            let flat = &mut q5_flat[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
            let mut u1 = 1u8;
            let mut u2 = 2u8;
            for k in 0..4usize {
                let nibbles = load256(ql, k * 32);
                let lo_nib = _mm256_and_si256(nibbles, mask_lo);
                let hi_nib = _mm256_and_si256(_mm256_srli_epi16(nibbles, 4), mask_lo);
                let u1v = _mm256_set1_epi8(u1 as i8);
                let u2v = _mm256_set1_epi8(u2 as i8);
                let has_e = _mm256_and_si256(qh_ymm, u1v);
                let has_o = _mm256_and_si256(qh_ymm, u2v);
                let high_e = _mm256_andnot_si256(_mm256_cmpeq_epi8(has_e, zero256), sixteen);
                let high_o = _mm256_andnot_si256(_mm256_cmpeq_epi8(has_o, zero256), sixteen);
                let q5_e = _mm256_or_si256(lo_nib, high_e);
                let q5_o = _mm256_or_si256(hi_nib, high_o);
                _mm256_storeu_si256(flat[k * 64..].as_mut_ptr() as *mut __m256i, q5_e);
                _mm256_storeu_si256(flat[k * 64 + 32..].as_mut_ptr() as *mut __m256i, q5_o);
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }

    // SAFETY: Each load is inside a range-checked 256-byte piece of the decoded codes or of the
    // activation; the widths rest on the assertion on `Q5K_QK` above. The CPU features the calls
    // need are among this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let (mut sd, mut sm) = (0i32, 0i32);
                let flat = &q5_flat[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
                let q8b = &q8.qs[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
                for k in 0..4usize {
                    let (sc_e, m_e) = (sc_arr[b][2 * k], m_arr[b][2 * k]);
                    let (sc_o, m_o) = (sc_arr[b][2 * k + 1], m_arr[b][2 * k + 1]);
                    // flat[k*64..+64]: lower 32B = even sub-block, upper 32B = odd
                    let q5_zmm = load512(flat, k * 64);
                    let q8_zmm = load512(q8b, k * 64);
                    let prod = _mm512_maddubs_epi16(q5_zmm, q8_zmm);
                    let sum32_z = _mm512_madd_epi16(prod, ones512);
                    let lo_ymm = _mm512_castsi512_si256(sum32_z);
                    let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
                    let iprod_e = hadd_i32_ymm(lo_ymm);
                    let iprod_o = hadd_i32_ymm(hi_ymm);
                    let isum_e = q8.bsums[b * 8 + 2 * k];
                    let isum_o = q8.bsums[b * 8 + 2 * k + 1];
                    sd += sc_e as i32 * iprod_e + sc_o as i32 * iprod_o;
                    sm += m_e as i32 * isum_e + m_o as i32 * isum_o;
                }
                sumf += q8.d[b] * (d_arr[b] * sd as f32 - dmin_arr[b] * sm as f32);
            }
            out[r] = sumf;
        }
    }
}

/// 256-bit AVX-VNNI batch kernel for Q5_K: decodes the weight row once into `q5_flat`, then uses
/// `_mm256_dpbusd_avx_epi32` per 32-element sub-block.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row, the activation's codes, or a buffer built here),
/// and the other fields are indexed with checks. The load widths rest on the `const` assertions at
/// the top of this file, `qh`'s on the literal `blk[16..48]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q5k_batch_avxvnni(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / Q5K_QK;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    let sixteen = _mm256_set1_epi8(0x10_u8 as i8);
    let zero = _mm256_setzero_si256();

    let mut d_arr = vec![0f32; nb];
    let mut dmin_arr = vec![0f32; nb];
    let mut sc_arr = vec![[0u32; 8]; nb];
    let mut m_arr = vec![[0u32; 8]; nb];
    let mut q5_flat = vec![0u8; nb * Q5K_QK];

    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives. Each store writes
    // 32 bytes of the 256-byte piece `flat`, at `k * 64` or `k * 64 + 32` with `k < 4`. The CPU
    // features the calls need are among this fn's.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q5K_BYTES..b * Q5K_BYTES + Q5K_BYTES];
            d_arr[b] = rdf16(&blk[Q5K_D..Q5K_D + 2]);
            dmin_arr[b] = rdf16(&blk[Q5K_MIN..Q5K_MIN + 2]);
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let ql = &blk[48..Q5K_BYTES];
            for s in 0..8usize {
                let (sc, mv) = k4(s, scales);
                sc_arr[b][s] = sc;
                m_arr[b][s] = mv;
            }
            let qh_ymm = load256(qh, 0);
            let flat = &mut q5_flat[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
            let mut u1 = 1u8;
            let mut u2 = 2u8;
            for k in 0..4usize {
                let nibbles = load256(ql, k * 32);
                let lo_nib = _mm256_and_si256(nibbles, mask_lo);
                let hi_nib = _mm256_and_si256(_mm256_srli_epi16(nibbles, 4), mask_lo);
                let u1v = _mm256_set1_epi8(u1 as i8);
                let u2v = _mm256_set1_epi8(u2 as i8);
                let has_e = _mm256_and_si256(qh_ymm, u1v);
                let has_o = _mm256_and_si256(qh_ymm, u2v);
                let high_e = _mm256_andnot_si256(_mm256_cmpeq_epi8(has_e, zero), sixteen);
                let high_o = _mm256_andnot_si256(_mm256_cmpeq_epi8(has_o, zero), sixteen);
                let q5_e = _mm256_or_si256(lo_nib, high_e);
                let q5_o = _mm256_or_si256(hi_nib, high_o);
                _mm256_storeu_si256(flat[k * 64..].as_mut_ptr() as *mut __m256i, q5_e);
                _mm256_storeu_si256(flat[k * 64 + 32..].as_mut_ptr() as *mut __m256i, q5_o);
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }

    // SAFETY: Each load is inside a range-checked 256-byte piece of the decoded codes or of the
    // activation; the widths rest on the assertion on `Q5K_QK` above. The CPU features the calls
    // need are among this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let (mut sd, mut sm) = (0i32, 0i32);
                let flat = &q5_flat[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
                let q8b = &q8.qs[b * Q5K_QK..b * Q5K_QK + Q5K_QK];
                for j in 0..4usize {
                    let (sc_e, m_e) = (sc_arr[b][2 * j], m_arr[b][2 * j]);
                    let (sc_o, m_o) = (sc_arr[b][2 * j + 1], m_arr[b][2 * j + 1]);
                    let q5_e = load256(flat, j * 64);
                    let q5_o = load256(flat, j * 64 + 32);
                    let q8_e = load256(q8b, 2 * j * 32);
                    let q8_o = load256(q8b, (2 * j + 1) * 32);
                    let iprod_e = hadd_i32_ymm(_mm256_dpbusd_avx_epi32(zero, q5_e, q8_e));
                    let iprod_o = hadd_i32_ymm(_mm256_dpbusd_avx_epi32(zero, q5_o, q8_o));
                    let isum_e = q8.bsums[b * 8 + 2 * j];
                    let isum_o = q8.bsums[b * 8 + 2 * j + 1];
                    sd += sc_e as i32 * iprod_e + sc_o as i32 * iprod_o;
                    sm += m_e as i32 * isum_e + m_o as i32 * isum_o;
                }
                sumf += q8.d[b] * (d_arr[b] * sd as f32 - dmin_arr[b] * sm as f32);
            }
            out[r] = sumf;
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q5k_batch<const CAPPED: bool>(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % Q5K_QK,
        0,
        "vec_dot_q5k_batch: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW. The kernel loads only from range-checked
            // sub-slices of the row, the activations' codes and its own decoded buffers, and
            // indexes `out` with checks. The load widths rest on the `const` assertions at the top
            // of this file, `qh`'s on the literal `blk[16..48]`.
            return unsafe { vec_dot_q5k_batch_avx512bw(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the arm above.
            return unsafe { vec_dot_q5k_batch_avxvnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the arms above.
            return unsafe { vec_dot_q5k_batch_avx2(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q5k_batch(row, q8s, in_f, out) };
    }
    vec_dot_q5k_batch_scalar(row, q8s, in_f, out);
}
