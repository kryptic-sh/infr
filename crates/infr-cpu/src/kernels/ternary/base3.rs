//! Base-3 ternary (`TQ1_0` and `PTQ1_0`) x86_64 SIMD kernels (`AVX2`, `AVX-VNNI`, `AVX-512BW`,
//! `AVX-512 VNNI`).

use super::*;

/// Pack two 128-bit registers into one 256-bit register `[lo | hi]`.
#[target_feature(enable = "avx2")]
#[inline]
fn pack_m256i(lo: __m128i, hi: __m128i) -> __m256i {
    use std::arch::x86_64::*;
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
}

/// Pack two 256-bit registers into one 512-bit register `[lo | hi]`.
#[target_feature(enable = "avx512f")]
#[inline]
fn pack_m512i(lo: __m256i, hi: __m256i) -> __m512i {
    use std::arch::x86_64::*;
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

/// Multiply 16 bytes by 3 modulo 256 in parallel.
#[target_feature(enable = "sse2")]
#[inline]
fn tq1_mul3_128(x: __m128i) -> __m128i {
    use std::arch::x86_64::*;
    _mm_add_epi8(x, _mm_add_epi8(x, x))
}

/// Multiply 32 bytes by 3 modulo 256 in parallel.
#[target_feature(enable = "avx2")]
#[inline]
fn tq1_mul3_256(x: __m256i) -> __m256i {
    use std::arch::x86_64::*;
    _mm256_add_epi8(x, _mm256_add_epi8(x, x))
}

/// Convert 32 bytes `x = (b * 3^n) mod 256` into ternary digits `((x as u16 * 3) >> 8) ∈ {0, 1, 2}`.
#[target_feature(enable = "avx2")]
#[inline]
fn tq1_digits_256(x: __m256i) -> __m256i {
    use std::arch::x86_64::*;
    // Unsigned x >= 86 <=> (x ^ 0x80) > (85 ^ 0x80); unsigned x >= 171 <=> (x ^ 0x80) > (170 ^ 0x80).
    let sign_bit = _mm256_set1_epi8(0x80_u8 as i8);
    let thr86 = _mm256_set1_epi8((85_u8 ^ 0x80) as i8);
    let thr171 = _mm256_set1_epi8((170_u8 ^ 0x80) as i8);
    let xs = _mm256_xor_si256(x, sign_bit);
    let neg_d = _mm256_add_epi8(_mm256_cmpgt_epi8(xs, thr86), _mm256_cmpgt_epi8(xs, thr171));
    _mm256_sub_epi8(_mm256_setzero_si256(), neg_d)
}

/// Convert 64 bytes `x = (b * 3^n) mod 256` into ternary digits `((x as u16 * 3) >> 8) ∈ {0, 1, 2}`.
#[target_feature(enable = "avx512bw")]
#[inline]
fn tq1_digits_512(x: __m512i) -> __m512i {
    use std::arch::x86_64::*;
    let ones = _mm512_set1_epi8(1);
    let twos = _mm512_set1_epi8(2);
    let m86 = _mm512_cmpge_epu8_mask(x, _mm512_set1_epi8(86));
    let m171 = _mm512_cmpge_epu8_mask(x, _mm512_set1_epi8(171_u8 as i8));
    _mm512_mask_mov_epi8(_mm512_maskz_mov_epi8(m86, ones), m171, twos)
}

/// Arrange one `TQ1_0` block's `qs[0..48]` and `qh[48..52]` into eight 32-byte vectors of
/// `(byte * 3^n) mod 256` values in linear element order `0..256`.
///
/// # Safety
/// `blk` must hold at least `52` bytes and the CPU must support AVX2.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn tq1_0_unpack_pre_avx2(blk: &[u8]) -> [__m256i; 8] {
    use std::arch::x86_64::*;
    // SAFETY: Caller guarantees `blk.len() >= 52` and AVX2.
    unsafe {
        let x0 = load256(blk, 0);
        let x1 = tq1_mul3_256(x0);
        let x2 = tq1_mul3_256(x1);
        let x3 = tq1_mul3_256(x2);
        let x4 = tq1_mul3_256(x3);

        let e0 = load128(blk, 32);
        let e1 = tq1_mul3_128(e0);
        let e2 = tq1_mul3_128(e1);
        let e3 = tq1_mul3_128(e2);
        let e4 = tq1_mul3_128(e3);

        let qh32 = u32::from_le_bytes([blk[48], blk[49], blk[50], blk[51]]) as i32;
        let h0 = _mm_cvtsi32_si128(qh32);
        let h1 = tq1_mul3_128(h0);
        let h2 = tq1_mul3_128(h1);
        let h3 = tq1_mul3_128(h2);
        let h_all = _mm_unpacklo_epi64(_mm_unpacklo_epi32(h0, h1), _mm_unpacklo_epi32(h2, h3));

        [
            x0,
            x1,
            x2,
            x3,
            x4,
            pack_m256i(e0, e1),
            pack_m256i(e2, e3),
            pack_m256i(e4, h_all),
        ]
    }
}

/// Unpack one `TQ1_0` block into eight 32-byte vectors of unsigned ternary digits (`0..=2`).
///
/// # Safety
/// `blk` must hold at least `52` bytes and the CPU must support AVX2.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn tq1_0_unpack_256_avx2(blk: &[u8]) -> [__m256i; 8] {
    // SAFETY: Caller guarantees `blk.len() >= 52` and AVX2.
    unsafe {
        let pre = tq1_0_unpack_pre_avx2(blk);
        [
            tq1_digits_256(pre[0]),
            tq1_digits_256(pre[1]),
            tq1_digits_256(pre[2]),
            tq1_digits_256(pre[3]),
            tq1_digits_256(pre[4]),
            tq1_digits_256(pre[5]),
            tq1_digits_256(pre[6]),
            tq1_digits_256(pre[7]),
        ]
    }
}

/// Unpack one `TQ1_0` block into four 64-byte vectors of unsigned ternary digits (`0..=2`).
///
/// # Safety
/// `blk` must hold at least `52` bytes and the CPU must support AVX2 and AVX-512BW.
#[target_feature(enable = "avx2,avx512bw")]
#[inline]
unsafe fn tq1_0_unpack_256_zmm(blk: &[u8]) -> [__m512i; 4] {
    // SAFETY: Caller guarantees `blk.len() >= 52`, AVX2, and AVX-512BW.
    unsafe {
        let pre = tq1_0_unpack_pre_avx2(blk);
        [
            tq1_digits_512(pack_m512i(pre[0], pre[1])),
            tq1_digits_512(pack_m512i(pre[2], pre[3])),
            tq1_digits_512(pack_m512i(pre[4], pre[5])),
            tq1_digits_512(pack_m512i(pre[6], pre[7])),
        ]
    }
}

/// Arrange one `PTQ1_0` block's `qs[0..24]` and `qh[24..26]` into four 32-byte vectors of
/// `(byte * 3^n) mod 256` values in linear element order `0..128`.
///
/// # Safety
/// `blk` must hold at least `26` bytes and the CPU must support AVX2.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ptq1_0_unpack_pre_avx2(blk: &[u8]) -> [__m256i; 4] {
    use std::arch::x86_64::*;
    // SAFETY: Caller guarantees `blk.len() >= 26` and AVX2.
    unsafe {
        let e0 = load128(blk, 0);
        let e1 = tq1_mul3_128(e0);
        let e2 = tq1_mul3_128(e1);
        let e3 = tq1_mul3_128(e2);
        let e4 = tq1_mul3_128(e3);

        let f0_u64 = u64::from_le_bytes([
            blk[16], blk[17], blk[18], blk[19], blk[20], blk[21], blk[22], blk[23],
        ]);
        let f0 = _mm_cvtsi64_si128(f0_u64 as i64);
        let f1 = tq1_mul3_128(f0);
        let f2 = tq1_mul3_128(f1);
        let f3 = tq1_mul3_128(f2);
        let f4 = tq1_mul3_128(f3);

        let [b0, b1] = [blk[24], blk[25]];
        let (c0, c1) = (b0.wrapping_mul(3), b1.wrapping_mul(3));
        let (d0, d1) = (c0.wrapping_mul(3), c1.wrapping_mul(3));
        let (e0h, e1h) = (d0.wrapping_mul(3), d1.wrapping_mul(3));
        let h_all =
            _mm_cvtsi64_si128(u64::from_le_bytes([b0, b1, c0, c1, d0, d1, e0h, e1h]) as i64);

        [
            pack_m256i(e0, e1),
            pack_m256i(e2, e3),
            pack_m256i(e4, _mm_unpacklo_epi64(f0, f1)),
            pack_m256i(_mm_unpacklo_epi64(f2, f3), _mm_unpacklo_epi64(f4, h_all)),
        ]
    }
}

/// Unpack one `PTQ1_0` block into four 32-byte vectors of unsigned ternary digits (`0..=2`).
///
/// # Safety
/// `blk` must hold at least `26` bytes and the CPU must support AVX2.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ptq1_0_unpack_128_avx2(blk: &[u8]) -> [__m256i; 4] {
    // SAFETY: Caller guarantees `blk.len() >= 26` and AVX2.
    unsafe {
        let pre = ptq1_0_unpack_pre_avx2(blk);
        [
            tq1_digits_256(pre[0]),
            tq1_digits_256(pre[1]),
            tq1_digits_256(pre[2]),
            tq1_digits_256(pre[3]),
        ]
    }
}

/// Unpack one `PTQ1_0` block into two 64-byte vectors of unsigned ternary digits (`0..=2`).
///
/// # Safety
/// `blk` must hold at least `26` bytes and the CPU must support AVX2 and AVX-512BW.
#[target_feature(enable = "avx2,avx512bw")]
#[inline]
unsafe fn ptq1_0_unpack_128_zmm(blk: &[u8]) -> [__m512i; 2] {
    // SAFETY: Caller guarantees `blk.len() >= 26`, AVX2, and AVX-512BW.
    unsafe {
        let pre = ptq1_0_unpack_pre_avx2(blk);
        [
            tq1_digits_512(pack_m512i(pre[0], pre[1])),
            tq1_digits_512(pack_m512i(pre[2], pre[3])),
        ]
    }
}

/// AVX2 kernel for `vec_dot_tq1_0_batch`.
///
/// # Safety
/// The CPU must have AVX2; `assert_q8_row_batch_bounds` bounds every slice before any wide load.
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_tq1_0_batch_avx2(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1i16);
    q8_256_batch_body!(
        "vec_dot_tq1_0_batch_avx2",
        TQ1_0_BYTES,
        TQ1_0_D,
        row,
        q8s,
        in_f,
        out,
        |blk| tq1_0_unpack_256_avx2(blk),
        |w, q8b| dot_u8_256_avx2(w, q8b, ones16)
    );
}

/// 256-bit AVX-VNNI kernel for `vec_dot_tq1_0_batch`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI; `assert_q8_row_batch_bounds` bounds every slice before any
/// wide load.
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_tq1_0_batch_avxvnni(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    q8_256_batch_body!(
        "vec_dot_tq1_0_batch_avxvnni",
        TQ1_0_BYTES,
        TQ1_0_D,
        row,
        q8s,
        in_f,
        out,
        |blk| tq1_0_unpack_256_avx2(blk),
        |w, q8b| dot_u8_256_avxvnni(w, q8b)
    );
}

/// AVX-512BW kernel for `vec_dot_tq1_0_batch`.
///
/// # Safety
/// The CPU must have AVX2, AVX-512F, and AVX-512BW; `assert_q8_row_batch_bounds` bounds every
/// slice before any wide load.
#[target_feature(enable = "avx2,avx512f,avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_tq1_0_batch_avx512bw(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let ones16 = _mm512_set1_epi16(1i16);
    q8_256_batch_body!(
        "vec_dot_tq1_0_batch_avx512bw",
        TQ1_0_BYTES,
        TQ1_0_D,
        row,
        q8s,
        in_f,
        out,
        |blk| tq1_0_unpack_256_zmm(blk),
        |w, q8b| dot_u8_256_avx512bw(w, q8b, ones16)
    );
}

/// AVX-512 VNNI kernel for `vec_dot_tq1_0_batch`.
///
/// # Safety
/// The CPU must have AVX2, AVX-512F, AVX-512BW, AVX-512 VNNI, and AVX-512VL;
/// `assert_q8_row_batch_bounds` bounds every slice before any wide load.
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_tq1_0_batch_vnni(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    q8_256_batch_body!(
        "vec_dot_tq1_0_batch_vnni",
        TQ1_0_BYTES,
        TQ1_0_D,
        row,
        q8s,
        in_f,
        out,
        |blk| tq1_0_unpack_256_zmm(blk),
        |w, q8b| dot_u8_256_vnni(w, q8b)
    );
}

/// AVX2 kernel for `vec_dot_ptq1_0_batch`.
///
/// # Safety
/// The CPU must have AVX2; `assert_q8x32_batch_bounds` bounds every slice before any wide load.
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_ptq1_0_batch_avx2(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1i16);
    q8x32_batch_body!(
        avx2_like:
        "vec_dot_ptq1_0_batch_avx2",
        PTQ1_0_QK,
        PTQ1_0_BYTES,
        26,
        false,
        row,
        q8s,
        in_f,
        out,
        |blk| ptq1_0_unpack_128_avx2(blk),
        |w, a| hadd_i32_ymm(_mm256_madd_epi16(_mm256_maddubs_epi16(w, a), ones16))
    );
}

/// 256-bit AVX-VNNI kernel for `vec_dot_ptq1_0_batch`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI; `assert_q8x32_batch_bounds` bounds every slice before any
/// wide load.
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_ptq1_0_batch_avxvnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    q8x32_batch_body!(
        avx2_like:
        "vec_dot_ptq1_0_batch_avxvnni",
        PTQ1_0_QK,
        PTQ1_0_BYTES,
        26,
        false,
        row,
        q8s,
        in_f,
        out,
        |blk| ptq1_0_unpack_128_avx2(blk),
        |w, a| hadd_i32_ymm(_mm256_dpbusd_avx_epi32(zero, w, a))
    );
}

/// AVX-512BW kernel for `vec_dot_ptq1_0_batch`.
///
/// # Safety
/// The CPU must have AVX2, AVX-512F, and AVX-512BW; `assert_q8x32_batch_bounds` bounds every
/// slice before any wide load.
#[target_feature(enable = "avx2,avx512f,avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_ptq1_0_batch_avx512bw(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let ones16 = _mm512_set1_epi16(1i16);
    q8x32_batch_body!(
        avx512_like:
        "vec_dot_ptq1_0_batch_avx512bw",
        PTQ1_0_QK,
        PTQ1_0_BYTES,
        26,
        false,
        row,
        q8s,
        in_f,
        out,
        |blk| ptq1_0_unpack_128_zmm(blk),
        |w, a| {
            let sum32_z = _mm512_madd_epi16(_mm512_maddubs_epi16(w, a), ones16);
            (
                hadd_i32_ymm(_mm512_castsi512_si256(sum32_z)),
                hadd_i32_ymm(_mm512_extracti64x4_epi64::<1>(sum32_z)),
            )
        }
    );
}

/// AVX-512 VNNI kernel for `vec_dot_ptq1_0_batch`.
///
/// # Safety
/// The CPU must have AVX2, AVX-512F, AVX-512BW, AVX-512 VNNI, and AVX-512VL;
/// `assert_q8x32_batch_bounds` bounds every slice before any wide load.
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_ptq1_0_batch_vnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    q8x32_batch_body!(
        avx512_like:
        "vec_dot_ptq1_0_batch_vnni",
        PTQ1_0_QK,
        PTQ1_0_BYTES,
        26,
        false,
        row,
        q8s,
        in_f,
        out,
        |blk| ptq1_0_unpack_128_zmm(blk),
        |w, a| {
            let sum32_z = _mm512_dpbusd_epi32(zero, w, a);
            (
                hadd_i32_ymm(_mm512_castsi512_si256(sum32_z)),
                hadd_i32_ymm(_mm512_extracti64x4_epi64::<1>(sum32_z)),
            )
        }
    );
}
