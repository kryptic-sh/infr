//! `TQ2_0` x86_64 SIMD kernels (`AVX2`, `AVX-VNNI`, `AVX-512BW`, `AVX-512 VNNI`).

use super::*;

/// Unpack one `TQ2_0` block's 64 `qs` bytes into eight 32-byte vectors of unsigned 2-bit codes
/// (`0..=3`) in linear element order `0..256`.
///
/// # Safety
/// `blk` must hold at least `TQ2_0_D` (64) bytes and the CPU must support AVX2.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn tq2_0_unpack_256_avx2(blk: &[u8]) -> [__m256i; 8] {
    use std::arch::x86_64::*;
    let mask3 = _mm256_set1_epi8(0x03);
    // SAFETY: Caller guarantees `blk.len() >= 64` and AVX2.
    unsafe {
        let lo = load256(blk, 0);
        let hi = load256(blk, 32);
        [
            _mm256_and_si256(lo, mask3),
            _mm256_and_si256(_mm256_srli_epi16::<2>(lo), mask3),
            _mm256_and_si256(_mm256_srli_epi16::<4>(lo), mask3),
            _mm256_and_si256(_mm256_srli_epi16::<6>(lo), mask3),
            _mm256_and_si256(hi, mask3),
            _mm256_and_si256(_mm256_srli_epi16::<2>(hi), mask3),
            _mm256_and_si256(_mm256_srli_epi16::<4>(hi), mask3),
            _mm256_and_si256(_mm256_srli_epi16::<6>(hi), mask3),
        ]
    }
}

/// Unpack one `TQ2_0` block's 64 `qs` bytes into four 64-byte vectors of unsigned 2-bit codes
/// (`0..=3`) in linear element order `0..256`.
///
/// # Safety
/// `blk` must hold at least `TQ2_0_D` (64) bytes and the CPU must support AVX-512F and AVX-512BW.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn tq2_0_unpack_256_zmm(blk: &[u8]) -> [__m512i; 4] {
    use std::arch::x86_64::*;
    let mask3 = _mm512_set1_epi8(0x03);
    // SAFETY: Caller guarantees `blk.len() >= 64`, AVX-512F, and AVX-512BW.
    unsafe {
        let raw = load512(blk, 0);
        // `raw` is `[qs[0..32] | qs[32..64]]`, so each shift holds `[sub l | sub l+4]`.
        let q0_4 = _mm512_and_si512(raw, mask3);
        let q1_5 = _mm512_and_si512(_mm512_srli_epi16::<2>(raw), mask3);
        let q2_6 = _mm512_and_si512(_mm512_srli_epi16::<4>(raw), mask3);
        let q3_7 = _mm512_and_si512(_mm512_srli_epi16::<6>(raw), mask3);
        [
            _mm512_shuffle_i64x2::<0x44>(q0_4, q1_5),
            _mm512_shuffle_i64x2::<0x44>(q2_6, q3_7),
            _mm512_shuffle_i64x2::<0xEE>(q0_4, q1_5),
            _mm512_shuffle_i64x2::<0xEE>(q2_6, q3_7),
        ]
    }
}

/// AVX2 kernel for `vec_dot_tq2_0_batch`.
///
/// # Safety
/// The CPU must have AVX2; `assert_q8_row_batch_bounds` bounds every slice before any wide load.
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_tq2_0_batch_avx2(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1i16);
    q8_256_batch_body!(
        "vec_dot_tq2_0_batch_avx2",
        TQ2_0_BYTES,
        TQ2_0_D,
        row,
        q8s,
        in_f,
        out,
        |blk| tq2_0_unpack_256_avx2(blk),
        |w, q8b| dot_u8_256_avx2(w, q8b, ones16)
    );
}

/// 256-bit AVX-VNNI kernel for `vec_dot_tq2_0_batch`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI; `assert_q8_row_batch_bounds` bounds every slice before any
/// wide load.
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_tq2_0_batch_avxvnni(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    q8_256_batch_body!(
        "vec_dot_tq2_0_batch_avxvnni",
        TQ2_0_BYTES,
        TQ2_0_D,
        row,
        q8s,
        in_f,
        out,
        |blk| tq2_0_unpack_256_avx2(blk),
        |w, q8b| dot_u8_256_avxvnni(w, q8b)
    );
}

/// AVX-512BW kernel for `vec_dot_tq2_0_batch`.
///
/// # Safety
/// The CPU must have AVX2, AVX-512F, and AVX-512BW; `assert_q8_row_batch_bounds` bounds every
/// slice before any wide load.
#[target_feature(enable = "avx2,avx512f,avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_tq2_0_batch_avx512bw(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let ones16 = _mm512_set1_epi16(1i16);
    q8_256_batch_body!(
        "vec_dot_tq2_0_batch_avx512bw",
        TQ2_0_BYTES,
        TQ2_0_D,
        row,
        q8s,
        in_f,
        out,
        |blk| tq2_0_unpack_256_zmm(blk),
        |w, q8b| dot_u8_256_avx512bw(w, q8b, ones16)
    );
}

/// AVX-512 VNNI kernel for `vec_dot_tq2_0_batch`.
///
/// # Safety
/// The CPU must have AVX2, AVX-512F, AVX-512BW, AVX-512 VNNI, and AVX-512VL;
/// `assert_q8_row_batch_bounds` bounds every slice before any wide load.
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_tq2_0_batch_vnni(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    q8_256_batch_body!(
        "vec_dot_tq2_0_batch_vnni",
        TQ2_0_BYTES,
        TQ2_0_D,
        row,
        q8s,
        in_f,
        out,
        |blk| tq2_0_unpack_256_zmm(blk),
        |w, q8b| dot_u8_256_vnni(w, q8b)
    );
}
