//! 1-bit sign (`Q1_0` and `PQ1_0`) x86_64 SIMD kernels (`AVX2`, `AVX-VNNI`, `AVX-512BW`,
//! `AVX-512 VNNI`).

use super::*;

/// Unpack 32 LSB-first sign bits into 32 `u8` flags (`0` or `1`).
#[target_feature(enable = "avx2")]
#[inline]
fn q1_0_unpack_32_avx2(bits: u32) -> __m256i {
    use std::arch::x86_64::*;
    let v = _mm256_set1_epi32(bits as i32);
    let byte_idx = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    let ones = _mm256_set1_epi8(1);
    let shuf = _mm256_shuffle_epi8(v, byte_idx);
    _mm256_min_epu8(_mm256_and_si256(shuf, bit_mask), ones)
}

/// Unpack one `Q1_0`/`PQ1_0` block into up to four 32-byte vectors (`QK / 32`) of `0/1` bytes.
#[target_feature(enable = "avx2")]
#[inline]
fn q1_0_unpack_avx2<const QK: usize>(blk: &[u8]) -> [__m256i; 4] {
    use std::arch::x86_64::*;
    let mut out = [_mm256_setzero_si256(); 4];
    for (sub, dst) in out[..QK / 32].iter_mut().enumerate() {
        let bits = u32::from_le_bytes([
            blk[2 + sub * 4],
            blk[2 + sub * 4 + 1],
            blk[2 + sub * 4 + 2],
            blk[2 + sub * 4 + 3],
        ]);
        *dst = q1_0_unpack_32_avx2(bits);
    }
    out
}

/// Unpack one `Q1_0`/`PQ1_0` block into up to two 64-byte vectors (`QK / 64`) of `0/1` bytes.
#[target_feature(enable = "avx512bw")]
#[inline]
fn q1_0_unpack_zmm<const QK: usize>(blk: &[u8]) -> [__m512i; 2] {
    use std::arch::x86_64::*;
    let mut out = [_mm512_setzero_si512(); 2];
    for (pair, dst) in out[..QK / 64].iter_mut().enumerate() {
        let off = 2 + pair * 8;
        let bits = u64::from_le_bytes([
            blk[off],
            blk[off + 1],
            blk[off + 2],
            blk[off + 3],
            blk[off + 4],
            blk[off + 5],
            blk[off + 6],
            blk[off + 7],
        ]);
        *dst = _mm512_maskz_set1_epi8(bits, 1);
    }
    out
}

/// AVX2 kernel for `vec_dot_q1_0_batch`.
///
/// # Safety
/// The CPU must have AVX2; `assert_q8x32_batch_bounds` bounds every slice before any wide load.
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q1_0_batch_avx2<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const {
        assert!(QK == Q1_0_QK || QK == PQ1_0_QK);
    };
    let ones16 = _mm256_set1_epi16(1i16);
    q8x32_batch_body!(
        avx2_like:
        "vec_dot_q1_0_batch_avx2",
        QK,
        q1_0_block_bytes(QK),
        0,
        true,
        row,
        q8s,
        in_f,
        out,
        |blk| q1_0_unpack_avx2::<QK>(blk),
        |w, a| hadd_i32_ymm(_mm256_madd_epi16(_mm256_maddubs_epi16(w, a), ones16))
    );
}

/// 256-bit AVX-VNNI kernel for `vec_dot_q1_0_batch`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI; `assert_q8x32_batch_bounds` bounds every slice before any
/// wide load.
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q1_0_batch_avxvnni<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const {
        assert!(QK == Q1_0_QK || QK == PQ1_0_QK);
    };
    let zero = _mm256_setzero_si256();
    q8x32_batch_body!(
        avx2_like:
        "vec_dot_q1_0_batch_avxvnni",
        QK,
        q1_0_block_bytes(QK),
        0,
        true,
        row,
        q8s,
        in_f,
        out,
        |blk| q1_0_unpack_avx2::<QK>(blk),
        |w, a| hadd_i32_ymm(_mm256_dpbusd_avx_epi32(zero, w, a))
    );
}

/// AVX-512BW kernel for `vec_dot_q1_0_batch`.
///
/// # Safety
/// The CPU must have AVX2, AVX-512F, and AVX-512BW; `assert_q8x32_batch_bounds` bounds every
/// slice before any wide load.
#[target_feature(enable = "avx2,avx512f,avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q1_0_batch_avx512bw<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const {
        assert!(QK == Q1_0_QK || QK == PQ1_0_QK);
    };
    let ones16 = _mm512_set1_epi16(1i16);
    q8x32_batch_body!(
        avx512_like:
        "vec_dot_q1_0_batch_avx512bw",
        QK,
        q1_0_block_bytes(QK),
        0,
        true,
        row,
        q8s,
        in_f,
        out,
        |blk| q1_0_unpack_zmm::<QK>(blk),
        |w, a| {
            let sum32_z = _mm512_madd_epi16(_mm512_maddubs_epi16(w, a), ones16);
            (
                hadd_i32_ymm(_mm512_castsi512_si256(sum32_z)),
                hadd_i32_ymm(_mm512_extracti64x4_epi64::<1>(sum32_z)),
            )
        }
    );
}

/// AVX-512 VNNI kernel for `vec_dot_q1_0_batch`.
///
/// # Safety
/// The CPU must have AVX2, AVX-512F, AVX-512BW, AVX-512 VNNI, and AVX-512VL;
/// `assert_q8x32_batch_bounds` bounds every slice before any wide load.
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::kernels) unsafe fn vec_dot_q1_0_batch_vnni<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const {
        assert!(QK == Q1_0_QK || QK == PQ1_0_QK);
    };
    let zero = _mm512_setzero_si512();
    q8x32_batch_body!(
        avx512_like:
        "vec_dot_q1_0_batch_vnni",
        QK,
        q1_0_block_bytes(QK),
        0,
        true,
        row,
        q8s,
        in_f,
        out,
        |blk| q1_0_unpack_zmm::<QK>(blk),
        |w, a| {
            let sum32_z = _mm512_dpbusd_epi32(zero, w, a);
            (
                hadd_i32_ymm(_mm512_castsi512_si256(sum32_z)),
                hadd_i32_ymm(_mm512_extracti64x4_epi64::<1>(sum32_z)),
            )
        }
    );
}
