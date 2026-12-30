//! Q8_0 dot kernels over 256-element activations: one-row and batch variants.

use super::*;

// What the kernels below load at once fits the pieces they cut it from, as far as the block
// layout decides their lengths (the load helpers only `debug_assert!` it).
const _: () = assert!(Q8_0_BYTES >= 2 + 32);
const _: () = assert!(Q8_0_QK >= 32 && 8 * Q8_0_QK <= 256);

#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q8_0<const CAPPED: bool>(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % 256,
        0,
        "vec_dot_q8_0: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW, AVX-512 VNNI and AVX-512VL. The `assert!` at
            // the kernel's top bounds `row`, `q8.qs`, `q8.d`, and `q8.bsums`; the offsets inside
            // them rest on the `const` assertions at the top of this file.
            return unsafe { vec_dot_q8_0_vnni(row, q8, in_f) };
        }
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW. The `assert!` at the kernel's top bounds `row`,
            // `q8.qs` and `q8.d`; the offsets inside them rest on the `const` assertions at the top
            // of this file.
            return unsafe { vec_dot_q8_0_avx512bw(row, q8, in_f) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the arm above.
            return unsafe { vec_dot_q8_0_avxvnni(row, q8, in_f) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the arm above.
            return unsafe { vec_dot_q8_0_avx2(row, q8, in_f) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q8_0(row, q8, in_f) };
    }
    vec_dot_q8_0_scalar(row, q8, in_f)
}

#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q8_0_scalar(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let bpr = Q8_0_BYTES; // bytes per Q8_0 weight block (32 elems)
    let nb_super = in_f / 256; // activation super-blocks
    let mut sumf = 0f32;
    for b in 0..nb_super {
        let d8 = q8.d[b];
        for s in 0..8usize {
            let wb = b * 8 + s;
            let blk = &row[wb * bpr..wb * bpr + bpr];
            let d_w = rdf16(&blk[Q8_0_D..Q8_0_D + 2]);
            let qw = &blk[2..Q8_0_BYTES];
            let qx = &q8.qs[b * 256 + s * Q8_0_QK..b * 256 + s * Q8_0_QK + Q8_0_QK];
            let iprod: i32 = (0..Q8_0_QK)
                .map(|i| qw[i] as i8 as i32 * qx[i] as i32)
                .sum();
            sumf += d8 * d_w * iprod as f32;
        }
    }
    sumf
}

/// AVX2 kernel for `vec_dot_q8_0`: one 32-element Q8_0 weight block per iteration.
/// Sign trick: `maddubs(abs(qw), sign(qw)·qx)` handles i8×i8 without overflow.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: the `assert!` at the top bounds `row`,
/// `q8.qs` and `q8.d` for the super-blocks of `in_f`. The offsets the loads take inside them rest
/// on the `const` assertions at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q8_0_avx2(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let bpr = Q8_0_BYTES;
    let nb_super = in_f / 256;
    assert!(
        row.len() >= nb_super.saturating_mul(8 * bpr)
            && q8.qs.len() >= nb_super.saturating_mul(256)
            && q8.d.len() >= nb_super,
        "vec_dot_q8_0_avx2: slice too short for {nb_super} super-blocks"
    );
    let ones = _mm256_set1_epi16(1i16);
    let mut sumf = 0f32;
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb_super {
            let d8 = q8.d[b];
            for s in 0..8usize {
                let wb = b * 8 + s;
                let blk = &row[wb * bpr..wb * bpr + bpr];
                let d_w = rdf16(&blk[Q8_0_D..Q8_0_D + 2]);
                let qw = load256(blk, 2);
                let qx = load256(&q8.qs, b * 256 + s * Q8_0_QK);
                // sign trick: qx_signed = sign(qw) * qx;  abs(qw) stays unsigned
                let qw_abs = _mm256_abs_epi8(qw);
                let qx_signed = _mm256_sign_epi8(qx, qw);
                let prod = _mm256_maddubs_epi16(qw_abs, qx_signed);
                let sum32 = _mm256_madd_epi16(prod, ones);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d8 * d_w * iprod as f32;
            }
        }
    }
    sumf
}

/// 256-bit AVX-VNNI kernel for `vec_dot_q8_0`: biases signed weight bytes by `+128` (`xor 0x80`)
/// into `u8` so `_mm256_dpbusd_avx_epi32` computes `Σ (qw + 128) * qx`, then subtracts
/// `128 * q8.bsums[b * 8 + s]`. Exact for all `qw, qx ∈ i8::MIN..=i8::MAX`, including `(-128, -128)`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: the `assert!` at the top
/// bounds `row`, `q8.qs`, `q8.d`, and `q8.bsums` for the super-blocks of `in_f`. The offsets the
/// loads take inside them rest on the `const` assertions at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q8_0_avxvnni(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let bpr = Q8_0_BYTES;
    let nb_super = in_f / 256;
    assert!(
        row.len() >= nb_super.saturating_mul(8 * bpr)
            && q8.qs.len() >= nb_super.saturating_mul(256)
            && q8.d.len() >= nb_super
            && q8.bsums.len() >= nb_super.saturating_mul(8),
        "vec_dot_q8_0_avxvnni: slice too short for {nb_super} super-blocks"
    );
    let bias = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();
    let mut sumf = 0f32;
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb_super {
            let d8 = q8.d[b];
            for s in 0..8usize {
                let wb = b * 8 + s;
                let blk = &row[wb * bpr..wb * bpr + bpr];
                let d_w = rdf16(&blk[Q8_0_D..Q8_0_D + 2]);
                let qw_u8 = _mm256_xor_si256(load256(blk, 2), bias);
                let qx = load256(&q8.qs, b * 256 + s * Q8_0_QK);
                let sum32 = _mm256_dpbusd_avx_epi32(zero, qw_u8, qx);
                let iprod = hadd_i32_ymm(sum32) - 128 * q8.bsums[b * 8 + s];
                sumf += d8 * d_w * iprod as f32;
            }
        }
    }
    sumf
}

/// Horizontal sum of 4 × 512-bit vectors (`s0..s3`), where each 256-bit half holds 8 × `i32`
/// partial sums for one 32-element sub-block: returns 8 × `i32` in sub-block order `[0..8]`.
///
/// # Safety
/// The CPU must have AVX-512BW.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[inline]
unsafe fn hadd_4zmm_to_ymm(
    s0: std::arch::x86_64::__m512i,
    s1: std::arch::x86_64::__m512i,
    s2: std::arch::x86_64::__m512i,
    s3: std::arch::x86_64::__m512i,
    perm_idx: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let p01 = _mm512_add_epi32(_mm512_unpacklo_epi32(s0, s1), _mm512_unpackhi_epi32(s0, s1));
    let p23 = _mm512_add_epi32(_mm512_unpacklo_epi32(s2, s3), _mm512_unpackhi_epi32(s2, s3));
    let sum4 = _mm512_add_epi32(
        _mm512_unpacklo_epi64(p01, p23),
        _mm512_unpackhi_epi64(p01, p23),
    );
    let lo256 = _mm512_castsi512_si256(sum4);
    let hi256 = _mm512_extracti64x4_epi64::<1>(sum4);
    let t0 = _mm256_permute2x128_si256::<0x20>(lo256, hi256);
    let t1 = _mm256_permute2x128_si256::<0x31>(lo256, hi256);
    _mm256_permutevar8x32_epi32(_mm256_add_epi32(t0, t1), perm_idx)
}

/// Accumulate 4 tokens' 8-sub-block `f32` term vectors (`v0..v3`) into 4-lane `sumf4` in exact
/// sub-block order `0..8`, preserving scalar IEEE-754 addition order bit for bit per token.
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn accum_4x8_in_order(
    mut sumf4: std::arch::x86_64::__m128,
    v0: std::arch::x86_64::__m256,
    v1: std::arch::x86_64::__m256,
    v2: std::arch::x86_64::__m256,
    v3: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let a0 = _mm256_unpacklo_ps(v0, v1);
    let a1 = _mm256_unpackhi_ps(v0, v1);
    let a2 = _mm256_unpacklo_ps(v2, v3);
    let a3 = _mm256_unpackhi_ps(v2, v3);
    let c04 = _mm256_shuffle_ps::<0x44>(a0, a2);
    let c15 = _mm256_shuffle_ps::<0xEE>(a0, a2);
    let c26 = _mm256_shuffle_ps::<0x44>(a1, a3);
    let c37 = _mm256_shuffle_ps::<0xEE>(a1, a3);
    sumf4 = _mm_add_ps(sumf4, _mm256_castps256_ps128(c04));
    sumf4 = _mm_add_ps(sumf4, _mm256_castps256_ps128(c15));
    sumf4 = _mm_add_ps(sumf4, _mm256_castps256_ps128(c26));
    sumf4 = _mm_add_ps(sumf4, _mm256_castps256_ps128(c37));
    sumf4 = _mm_add_ps(sumf4, _mm256_extractf128_ps::<1>(c04));
    sumf4 = _mm_add_ps(sumf4, _mm256_extractf128_ps::<1>(c15));
    sumf4 = _mm_add_ps(sumf4, _mm256_extractf128_ps::<1>(c26));
    sumf4 = _mm_add_ps(sumf4, _mm256_extractf128_ps::<1>(c37));
    sumf4
}

/// AVX-512 VNNI (256-bit VL) kernel for `vec_dot_q8_0`: biases signed weight bytes by `+128`
/// (`xor 0x80`) into `u8`, runs `_mm256_dpbusd_epi32` on each 32-element block (avoiding
/// 256-to-512 lane inserts since 34-byte Q8_0 blocks are non-contiguous), and subtracts
/// `128 * q8.bsums[b * 8 + s]`. Exact for all `qw, qx ∈ i8::MIN..=i8::MAX`, including `(-128, -128)`.
///
/// # Safety
/// The CPU must have AVX-512BW, AVX-512 VNNI and AVX-512VL. No length is the caller's duty: the
/// `assert!` at the top bounds `row`, `q8.qs`, `q8.d`, and `q8.bsums` for the super-blocks of
/// `in_f`. The offsets the loads take inside them rest on the `const` assertions at the top of
/// this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q8_0_vnni(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let bpr = Q8_0_BYTES;
    let nb_super = in_f / 256;
    assert!(
        row.len() >= nb_super.saturating_mul(8 * bpr)
            && q8.qs.len() >= nb_super.saturating_mul(256)
            && q8.d.len() >= nb_super
            && q8.bsums.len() >= nb_super.saturating_mul(8),
        "vec_dot_q8_0_vnni: slice too short for {nb_super} super-blocks"
    );
    let bias = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();
    let mut sumf = 0f32;
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb_super {
            let d8 = q8.d[b];
            for s in 0..8usize {
                let wb = b * 8 + s;
                let blk = &row[wb * bpr..wb * bpr + bpr];
                let d_w = rdf16(&blk[Q8_0_D..Q8_0_D + 2]);
                let qw_u8 = _mm256_xor_si256(load256(blk, 2), bias);
                let qx = load256(&q8.qs, b * 256 + s * Q8_0_QK);
                let sum32 = _mm256_dpbusd_epi32(zero, qw_u8, qx);
                let iprod = hadd_i32_ymm(sum32) - 128 * q8.bsums[b * 8 + s];
                sumf += d8 * d_w * iprod as f32;
            }
        }
    }
    sumf
}

/// AVX-512BW kernel for `vec_dot_q8_0`: TWO 32-element Q8_0 blocks per iteration (64 elems / zmm).
/// Uses 512-bit `abs` and mask-based `sign` on the combined weight pair so activation bytes stay
/// in a single 512-bit load without 512-to-256 extracts.
///
/// # Safety
/// The CPU must have AVX-512BW. No length is the caller's duty: the `assert!` at the top bounds
/// `row`, `q8.qs` and `q8.d` for the super-blocks of `in_f`. The offsets the loads take inside them
/// rest on the `const` assertions at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q8_0_avx512bw(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let bpr = Q8_0_BYTES;
    let nb_super = in_f / 256;
    assert!(
        row.len() >= nb_super.saturating_mul(8 * bpr)
            && q8.qs.len() >= nb_super.saturating_mul(256)
            && q8.d.len() >= nb_super,
        "vec_dot_q8_0_avx512bw: slice too short for {nb_super} super-blocks"
    );
    let ones512 = _mm512_set1_epi16(1i16);
    let zero512 = _mm512_setzero_si512();
    let mut sumf = 0f32;
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb_super {
            let d8 = q8.d[b];
            for k in 0..4usize {
                let s0 = 2 * k;
                let s1 = 2 * k + 1;
                let wb0 = b * 8 + s0;
                let wb1 = b * 8 + s1;
                let d_w0 = rdf16(&row[wb0 * bpr + Q8_0_D..wb0 * bpr + Q8_0_D + 2]);
                let d_w1 = rdf16(&row[wb1 * bpr + Q8_0_D..wb1 * bpr + Q8_0_D + 2]);
                // Load weight i8 bytes (32 each, non-contiguous due to f16 header)
                let qw0 = load256(row, wb0 * bpr + 2);
                let qw1 = load256(row, wb1 * bpr + 2);
                let qw_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(qw0), qw1);
                // Load 64 contiguous activation bytes as zmm (s0*32 and s1*32 are adjacent)
                let qx_z = load512(&q8.qs, b * 256 + s0 * Q8_0_QK);
                // 512-bit sign trick: abs(qw) and mask-based sign(qx, qw)
                let qw_abs = _mm512_abs_epi8(qw_z);
                let neg = _mm512_movepi8_mask(qw_z);
                let nz = _mm512_test_epi8_mask(qw_z, qw_z);
                let qx_s =
                    _mm512_mask_sub_epi8(_mm512_maskz_mov_epi8(nz, qx_z), neg, zero512, qx_z);
                // 512-bit dot
                let prod = _mm512_maddubs_epi16(qw_abs, qx_s);
                let sum32_z = _mm512_madd_epi16(prod, ones512);
                let lo_ymm = _mm512_castsi512_si256(sum32_z);
                let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
                let iprod0 = hadd_i32_ymm(lo_ymm);
                let iprod1 = hadd_i32_ymm(hi_ymm);
                // Block by block, as the scalar kernel's expression: `d8 * d_w * iprod` added to
                // the row sum in block order. (Summing the pair first rounds differently.)
                sumf += d8 * d_w0 * iprod0 as f32;
                sumf += d8 * d_w1 * iprod1 as f32;
            }
        }
    }
    sumf
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q8_0_batch_scalar(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let m = q8s.len();
    let nb_super = in_f / 256;
    let bpr = Q8_0_BYTES;

    // Pre-read weight scales and i8 values (no nibble extraction needed for Q8_0).
    let mut dw_arr = vec![0f32; nb_super * 8];
    let mut qw_flat = vec![0i8; nb_super * 256]; // raw i8 weight bytes

    for b in 0..nb_super {
        for s in 0..8usize {
            let wb = b * 8 + s;
            let blk = &row[wb * bpr..wb * bpr + bpr];
            dw_arr[b * 8 + s] = rdf16(&blk[Q8_0_D..Q8_0_D + 2]);
            let src = &blk[2..Q8_0_BYTES];
            let dst = &mut qw_flat[b * 256 + s * Q8_0_QK..b * 256 + s * Q8_0_QK + Q8_0_QK];
            for i in 0..Q8_0_QK {
                dst[i] = src[i] as i8;
            }
        }
    }

    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb_super {
            let d8 = q8.d[b];
            for s in 0..8usize {
                let qw = &qw_flat[b * 256 + s * Q8_0_QK..b * 256 + s * Q8_0_QK + Q8_0_QK];
                let qx = &q8.qs[b * 256 + s * Q8_0_QK..b * 256 + s * Q8_0_QK + Q8_0_QK];
                let iprod: i32 = (0..Q8_0_QK).map(|i| qw[i] as i32 * qx[i] as i32).sum();
                sumf += d8 * dw_arr[b * 8 + s] * iprod as f32;
            }
        }
        out[r] = sumf;
    }
}

/// Decode one Q8_0 weight row (`nb_super` super-blocks of eight 32-blocks) into `dec`: each
/// block's scale as `f32`, and its codes copied out contiguously so a super-block's 256 are one
/// run. Integer and f16 copies only, so every tier's dot reads the same values.
#[cfg(target_arch = "x86_64")]
pub(super) fn q8_0_decode(row: &[u8], nb_super: usize, dec: &mut rows::Q8_0Dec) {
    let bpr = Q8_0_BYTES;
    dec.dw.resize(nb_super * 8, 0.0);
    dec.qw.resize(nb_super * 256, 0);
    for b in 0..nb_super {
        for s in 0..8usize {
            let wb = b * 8 + s;
            let blk = &row[wb * bpr..wb * bpr + bpr];
            dec.dw[b * 8 + s] = rdf16(&blk[Q8_0_D..Q8_0_D + 2]);
            dec.qw[b * 256 + s * Q8_0_QK..b * 256 + s * Q8_0_QK + Q8_0_QK]
                .copy_from_slice(&blk[2..Q8_0_BYTES]);
        }
    }
}

/// The AVX2 per-token dots of [`vec_dot_q8_0_batch`] over a row [`q8_0_decode`] decoded. The codes
/// stay raw i8; `abs` and `sign` are applied per token.
///
/// # Safety
/// AVX2 must be available, and `dec` must hold whole super-blocks ([`rows::Q8_0Dec::nb`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q8_0_dec_avx2(dec: &rows::Q8_0Dec, q8s: &[Q8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb_super = dec.nb();
    assert_q8_batch_bounds("vec_dot_q8_0_dec_avx2", q8s, nb_super, false, out);
    let (dw_arr, qw_flat) = (&dec.dw, &dec.qw);
    let ones = _mm256_set1_epi16(1i16);

    // SAFETY: `dec.nb()` checked the decoded row and `assert_q8_batch_bounds` every activation for
    // `nb_super` super-blocks; each load is inside them by the assertion on `8 * Q8_0_QK` above.
    // The CPU features the calls need are among this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb_super {
                let d8 = q8.d[b];
                for s in 0..8usize {
                    let qw = load256(qw_flat, b * 256 + s * Q8_0_QK);
                    let qx = load256(&q8.qs, b * 256 + s * Q8_0_QK);
                    let qw_abs = _mm256_abs_epi8(qw);
                    let qx_signed = _mm256_sign_epi8(qx, qw);
                    let prod = _mm256_maddubs_epi16(qw_abs, qx_signed);
                    let sum32 = _mm256_madd_epi16(prod, ones);
                    let iprod = hadd_i32_ymm(sum32);
                    sumf += d8 * dw_arr[b * 8 + s] * iprod as f32;
                }
            }
            out[r] = sumf;
        }
    }
}

/// The 256-bit AVX-VNNI per-token dots of [`vec_dot_q8_0_batch`] over a row [`q8_0_decode`]
/// decoded. Uses the `+128` bias (`xor 0x80`) + `128 * q8.bsums` correction so it is exact even
/// when both `qw` and `qx` hit `i8::MIN`.
///
/// # Safety
/// AVX2 and AVX-VNNI must be available, and `dec` must hold whole super-blocks
/// ([`rows::Q8_0Dec::nb`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q8_0_dec_avxvnni(dec: &rows::Q8_0Dec, q8s: &[Q8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb_super = dec.nb();
    assert_q8_batch_bounds("vec_dot_q8_0_dec_avxvnni", q8s, nb_super, false, out);
    for (r, q8) in q8s.iter().enumerate() {
        assert!(
            q8.bsums.len() >= nb_super.saturating_mul(8),
            "vec_dot_q8_0_dec_avxvnni: activation row {r} bsums too short for {nb_super} super-blocks"
        );
    }
    let (dw_arr, qw_flat) = (&dec.dw, &dec.qw);
    let bias = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();

    // SAFETY: `dec.nb()` checked the decoded row and the assertions above checked every activation
    // for `nb_super` super-blocks; each load is inside them by the assertion on `8 * Q8_0_QK`
    // above. The CPU features the calls need are among this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb_super {
                let d8 = q8.d[b];
                for s in 0..8usize {
                    let qw_u8 = _mm256_xor_si256(load256(qw_flat, b * 256 + s * Q8_0_QK), bias);
                    let qx = load256(&q8.qs, b * 256 + s * Q8_0_QK);
                    let sum32 = _mm256_dpbusd_avx_epi32(zero, qw_u8, qx);
                    let iprod = hadd_i32_ymm(sum32) - 128 * q8.bsums[b * 8 + s];
                    sumf += d8 * dw_arr[b * 8 + s] * iprod as f32;
                }
            }
            out[r] = sumf;
        }
    }
}

/// The 512-bit AVX-512 VNNI per-token dots of [`vec_dot_q8_0_batch`] over a row [`q8_0_decode`]
/// decoded. Biases contiguous decoded weight bytes by `+128` (`xor 0x80`) into `u8`, runs
/// `_mm512_dpbusd_epi32`, reduces all 8 sub-blocks of a super-block in parallel, subtracts
/// `128 * q8.bsums`, and processes 4 tokens at a time so weight loads/XORs are amortized and the
/// `f32` accumulation chain runs 4-wide in exact scalar order.
///
/// # Safety
/// AVX-512BW and AVX-512 VNNI must be available, and `dec` must hold whole super-blocks
/// ([`rows::Q8_0Dec::nb`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q8_0_dec_vnni(dec: &rows::Q8_0Dec, q8s: &[Q8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb_super = dec.nb();
    assert_q8_batch_bounds("vec_dot_q8_0_dec_vnni", q8s, nb_super, false, out);
    for (r, q8) in q8s.iter().enumerate() {
        assert!(
            q8.bsums.len() >= nb_super.saturating_mul(8),
            "vec_dot_q8_0_dec_vnni: activation row {r} bsums too short for {nb_super} super-blocks"
        );
    }
    let (dw_arr, qw_flat) = (&dec.dw, &dec.qw);
    let bias512 = _mm512_set1_epi8(-128i8);
    let zero512 = _mm512_setzero_si512();
    let perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    // SAFETY: `dec.nb()` checked the decoded row and the assertions above checked every activation
    // for `nb_super` super-blocks (including `bsums`); each load is inside them by the assertion
    // on `8 * Q8_0_QK` above. The CPU features the calls need are among this fn's.
    unsafe {
        let mut r = 0usize;
        while r + 4 <= m {
            let (q0, q1, q2, q3) = (&q8s[r], &q8s[r + 1], &q8s[r + 2], &q8s[r + 3]);
            let mut sumf4 = _mm_setzero_ps();
            for b in 0..nb_super {
                let off = b * 256;
                let qw0 = _mm512_xor_si512(load512(qw_flat, off), bias512);
                let qw1 = _mm512_xor_si512(load512(qw_flat, off + 64), bias512);
                let qw2 = _mm512_xor_si512(load512(qw_flat, off + 128), bias512);
                let qw3 = _mm512_xor_si512(load512(qw_flat, off + 192), bias512);
                let dw = _mm256_loadu_ps(dw_arr[b * 8..].as_ptr());

                let terms_for = |q8: &Q8| -> __m256 {
                    let s0 = _mm512_dpbusd_epi32(zero512, qw0, load512(&q8.qs, off));
                    let s1 = _mm512_dpbusd_epi32(zero512, qw1, load512(&q8.qs, off + 64));
                    let s2 = _mm512_dpbusd_epi32(zero512, qw2, load512(&q8.qs, off + 128));
                    let s3 = _mm512_dpbusd_epi32(zero512, qw3, load512(&q8.qs, off + 192));
                    let sums = hadd_4zmm_to_ymm(s0, s1, s2, s3, perm_idx);
                    let bsums = load256(&q8.bsums, b * 8);
                    let iprods = _mm256_sub_epi32(sums, _mm256_slli_epi32::<7>(bsums));
                    let d8_dw = _mm256_mul_ps(_mm256_set1_ps(q8.d[b]), dw);
                    _mm256_mul_ps(d8_dw, _mm256_cvtepi32_ps(iprods))
                };

                let v0 = terms_for(q0);
                let v1 = terms_for(q1);
                let v2 = terms_for(q2);
                let v3 = terms_for(q3);
                sumf4 = accum_4x8_in_order(sumf4, v0, v1, v2, v3);
            }
            _mm_storeu_ps(out[r..].as_mut_ptr(), sumf4);
            r += 4;
        }
        while r < m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb_super {
                let off = b * 256;
                let qw0 = _mm512_xor_si512(load512(qw_flat, off), bias512);
                let qw1 = _mm512_xor_si512(load512(qw_flat, off + 64), bias512);
                let qw2 = _mm512_xor_si512(load512(qw_flat, off + 128), bias512);
                let qw3 = _mm512_xor_si512(load512(qw_flat, off + 192), bias512);
                let s0 = _mm512_dpbusd_epi32(zero512, qw0, load512(&q8.qs, off));
                let s1 = _mm512_dpbusd_epi32(zero512, qw1, load512(&q8.qs, off + 64));
                let s2 = _mm512_dpbusd_epi32(zero512, qw2, load512(&q8.qs, off + 128));
                let s3 = _mm512_dpbusd_epi32(zero512, qw3, load512(&q8.qs, off + 192));
                let sums = hadd_4zmm_to_ymm(s0, s1, s2, s3, perm_idx);
                let bsums = load256(&q8.bsums, b * 8);
                let iprods = _mm256_sub_epi32(sums, _mm256_slli_epi32::<7>(bsums));
                let dw = _mm256_loadu_ps(dw_arr[b * 8..].as_ptr());
                let terms = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_set1_ps(q8.d[b]), dw),
                    _mm256_cvtepi32_ps(iprods),
                );
                let mut tmp = [0f32; 8];
                _mm256_storeu_ps(tmp.as_mut_ptr(), terms);
                for t in tmp {
                    sumf += t;
                }
            }
            out[r] = sumf;
            r += 1;
        }
    }
}

/// The AVX-512BW per-token dots of [`vec_dot_q8_0_batch`] over a row [`q8_0_decode`] decoded.
/// Uses pure 512-bit `abs` and mask-based `sign` (no 256-to-512 lane inserts), parallel 8-block
/// reduction, and 4-token accumulation in exact scalar order.
///
/// # Safety
/// AVX-512BW must be available, and `dec` must hold whole super-blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q8_0_dec_avx512bw(dec: &rows::Q8_0Dec, q8s: &[Q8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb_super = dec.nb();
    assert_q8_batch_bounds("vec_dot_q8_0_dec_avx512bw", q8s, nb_super, false, out);
    let (dw_arr, qw_flat) = (&dec.dw, &dec.qw);
    let ones512 = _mm512_set1_epi16(1i16);
    let zero512 = _mm512_setzero_si512();
    let perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    // SAFETY: `dec.nb()` checked the decoded row and `assert_q8_batch_bounds` every activation for
    // `nb_super` super-blocks; each load is inside them by the assertion on `8 * Q8_0_QK` above.
    // The CPU features the calls need are among this fn's.
    unsafe {
        let mut r = 0usize;
        while r + 4 <= m {
            let (q0, q1, q2, q3) = (&q8s[r], &q8s[r + 1], &q8s[r + 2], &q8s[r + 3]);
            let mut sumf4 = _mm_setzero_ps();
            for b in 0..nb_super {
                let off = b * 256;
                let qw0 = load512(qw_flat, off);
                let qw1 = load512(qw_flat, off + 64);
                let qw2 = load512(qw_flat, off + 128);
                let qw3 = load512(qw_flat, off + 192);
                let qa0 = _mm512_abs_epi8(qw0);
                let qa1 = _mm512_abs_epi8(qw1);
                let qa2 = _mm512_abs_epi8(qw2);
                let qa3 = _mm512_abs_epi8(qw3);
                let neg0 = _mm512_movepi8_mask(qw0);
                let neg1 = _mm512_movepi8_mask(qw1);
                let neg2 = _mm512_movepi8_mask(qw2);
                let neg3 = _mm512_movepi8_mask(qw3);
                let nz0 = _mm512_test_epi8_mask(qw0, qw0);
                let nz1 = _mm512_test_epi8_mask(qw1, qw1);
                let nz2 = _mm512_test_epi8_mask(qw2, qw2);
                let nz3 = _mm512_test_epi8_mask(qw3, qw3);
                let dw = _mm256_loadu_ps(dw_arr[b * 8..].as_ptr());

                let terms_for = |q8: &Q8| -> __m256 {
                    let dot_pair = |qa: __m512i, neg: __mmask64, nz: __mmask64, qx: __m512i| {
                        let qx_s =
                            _mm512_mask_sub_epi8(_mm512_maskz_mov_epi8(nz, qx), neg, zero512, qx);
                        _mm512_madd_epi16(_mm512_maddubs_epi16(qa, qx_s), ones512)
                    };
                    let s0 = dot_pair(qa0, neg0, nz0, load512(&q8.qs, off));
                    let s1 = dot_pair(qa1, neg1, nz1, load512(&q8.qs, off + 64));
                    let s2 = dot_pair(qa2, neg2, nz2, load512(&q8.qs, off + 128));
                    let s3 = dot_pair(qa3, neg3, nz3, load512(&q8.qs, off + 192));
                    let iprods = hadd_4zmm_to_ymm(s0, s1, s2, s3, perm_idx);
                    let d8_dw = _mm256_mul_ps(_mm256_set1_ps(q8.d[b]), dw);
                    _mm256_mul_ps(d8_dw, _mm256_cvtepi32_ps(iprods))
                };

                let v0 = terms_for(q0);
                let v1 = terms_for(q1);
                let v2 = terms_for(q2);
                let v3 = terms_for(q3);
                sumf4 = accum_4x8_in_order(sumf4, v0, v1, v2, v3);
            }
            _mm_storeu_ps(out[r..].as_mut_ptr(), sumf4);
            r += 4;
        }
        while r < m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb_super {
                let off = b * 256;
                let dot_pair = |qw: __m512i, qx: __m512i| {
                    let qa = _mm512_abs_epi8(qw);
                    let neg = _mm512_movepi8_mask(qw);
                    let nz = _mm512_test_epi8_mask(qw, qw);
                    let qx_s =
                        _mm512_mask_sub_epi8(_mm512_maskz_mov_epi8(nz, qx), neg, zero512, qx);
                    _mm512_madd_epi16(_mm512_maddubs_epi16(qa, qx_s), ones512)
                };
                let s0 = dot_pair(load512(qw_flat, off), load512(&q8.qs, off));
                let s1 = dot_pair(load512(qw_flat, off + 64), load512(&q8.qs, off + 64));
                let s2 = dot_pair(load512(qw_flat, off + 128), load512(&q8.qs, off + 128));
                let s3 = dot_pair(load512(qw_flat, off + 192), load512(&q8.qs, off + 192));
                let iprods = hadd_4zmm_to_ymm(s0, s1, s2, s3, perm_idx);
                let dw = _mm256_loadu_ps(dw_arr[b * 8..].as_ptr());
                let terms = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_set1_ps(q8.d[b]), dw),
                    _mm256_cvtepi32_ps(iprods),
                );
                let mut tmp = [0f32; 8];
                _mm256_storeu_ps(tmp.as_mut_ptr(), terms);
                for t in tmp {
                    sumf += t;
                }
            }
            out[r] = sumf;
            r += 1;
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q8_0_batch<const CAPPED: bool>(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % 256,
        0,
        "vec_dot_q8_0_batch: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    if let Some(k) = rows::Q8_0Rows::<CAPPED>::new(in_f) {
        return k.batch(row, q8s, out);
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q8_0_batch(row, q8s, in_f, out) };
    }
    vec_dot_q8_0_batch_scalar(row, q8s, in_f, out);
}
