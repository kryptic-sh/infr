//! Q6_K dot kernels: one-row and batch variants at every SIMD tier.

use super::*;

// What the kernels below load at once fits the pieces they cut it from, as far as the block
// layout decides their lengths (the load helpers only `debug_assert!` it).
const _: () = assert!(Q6K_D - 192 >= 16);
const _: () = assert!(Q6K_QK >= 256);

/// `Σ weight·x` for one Q6_K row (210 bytes / 256 elems). Dispatches to the best SIMD path
/// available at runtime (avx512bw → avx2 → scalar). Weight value is `d·sc·(q6−32)` over 16
/// sub-blocks of 16 (int8 scales).
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q6k<const CAPPED: bool>(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % Q6K_QK,
        0,
        "vec_dot_q6k: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW. The `assert!`s at the kernel's top bound the
            // one load whose length is known only at run time (`q8.bsums16`); the rest load from
            // range-checked sub-slices. `scales`' and the activation codes' widths rest on the
            // `const` assertions at the top of this file; `ql`'s and `qh`'s on the literals
            // `blk[0..128]` and `blk[128..192]`.
            return unsafe { vec_dot_q6k_avx512bw(row, q8, in_f) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the arm above.
            return unsafe { vec_dot_q6k_avxvnni(row, q8, in_f) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2. The kernel loads only from range-checked sub-slices.
            // The activation's widths rest on the `const` assertions at the top of this file;
            // `ql`'s and `qh`'s on the literals `blk[0..128]` and `blk[128..192]`.
            return unsafe { vec_dot_q6k_avx2(row, q8, in_f) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q6k(row, q8, in_f) };
    }
    vec_dot_q6k_scalar(row, q8, in_f)
}

/// Scalar fallback for `vec_dot_q6k`; also used on non-x86 targets.
/// Accumulates `Σ q6·q8` and `Σ q8` per 16-element sub-block, then applies int8 scales.
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q6k_scalar(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let nb = in_f / Q6K_QK;
    let mut sumf = 0f32;
    for b in 0..nb {
        let blk = &row[b * Q6K_BYTES..b * Q6K_BYTES + Q6K_BYTES];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..Q6K_D];
        let d = rdf16(&blk[Q6K_D..Q6K_D + 2]);
        let q8b = &q8.qs[b * Q6K_QK..b * Q6K_QK + Q6K_QK];
        let mut sumi = [0i32; 16];
        let mut bsum = [0i32; 16];
        for half in 0..2 {
            let (qlo, qho, sco, base) = (half * 64, half * 32, half * 8, half * 128);
            for l in 0..32 {
                let is = l / 16;
                let q1 = (ql[qlo + l] & 0xF) | ((qh[qho + l] & 3) << 4);
                let q2 = (ql[qlo + l + 32] & 0xF) | (((qh[qho + l] >> 2) & 3) << 4);
                let q3 = (ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4);
                let q4 = (ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4);
                for (off, q, sci) in [(0, q1, 0), (32, q2, 2), (64, q3, 4), (96, q4, 6)] {
                    let sub = sco + is + sci;
                    let v = q8b[base + l + off] as i32;
                    sumi[sub] += q as i32 * v;
                    bsum[sub] += v;
                }
            }
        }
        // INTEGER epilogue (llama.cpp's `ggml_vec_dot_q6_K_q8_K` shape): the scale-weighted
        // sub-block dots accumulate exactly in i32 (|Σ| < 2^29, no overflow possible), ONE f32
        // multiply per super-block — fewer roundings than an f32 chain over the sub-blocks, and
        // the i32 sum is order-free, so SIMD variants need no order-pinned f32 tail.
        let mut isum = 0i32;
        for sub in 0..16 {
            isum += scales[sub] as i8 as i32 * (sumi[sub] - 32 * bsum[sub]);
        }
        sumf += d * q8.d[b] * isum as f32;
    }
    sumf
}

/// AVX2 kernel for `vec_dot_q6k`: processes each of the 4 "columns" of 32 q6 values per half
/// using 256-bit SIMD. Each column maps to two consecutive 16-element sub-blocks (lower/upper
/// 128 bits after `madd`). q6 is reconstructed from `ql`/`qh` via byte-wise mask+shift; the
/// dot uses `maddubs(q6_u8, q8_i8) → madd(-, 1)`. The −32·bsum correction is computed from a
/// parallel `maddubs(1_u8, q8_i8)` sum so no per-element loop is needed.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: every load is inside a range-checked
/// sub-slice (of the weight row, the activation's codes or a buffer built here) or a fixed array,
/// and the other fields are indexed with checks. The activation's widths rest on the `const`
/// assertions at the top of this file; `ql`'s and `qh`'s on the literals `blk[0..128]` and
/// `blk[128..192]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q6k_avx2(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / Q6K_QK;
    let mut sumf = 0f32;

    let mask_0f = _mm256_set1_epi8(0x0F_u8 as i8); // low nibble
    let mask_30 = _mm256_set1_epi8(0x30_u8 as i8); // bits 4-5
    let mask_03 = _mm256_set1_epi8(0x03_u8 as i8); // low 2 bits
    let ones_u8 = _mm256_set1_epi8(1i8); // for bsum via maddubs(1, q8)
    let ones_i16 = _mm256_set1_epi16(1i16);

    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q6K_BYTES..b * Q6K_BYTES + Q6K_BYTES];
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            let scales = &blk[192..Q6K_D];
            let d = rdf16(&blk[Q6K_D..Q6K_D + 2]);
            let q8b = &q8.qs[b * Q6K_QK..b * Q6K_QK + Q6K_QK];

            let mut s = 0i32; // integer epilogue — see `vec_dot_q6k_scalar`

            // Process two halves (each 128 elements = 8 sub-blocks of 16).
            for half in 0..2usize {
                let qlo = half * 64;
                let qho = half * 32;
                let sco = half * 8;
                let base = half * 128;

                // Load qh (32 bytes) and the two ql halves for this block-half.
                let qh_ymm = load256(qh, qho);
                let ql_lo = load256(ql, qlo);
                let ql_hi = load256(ql, qlo + 32);

                // (qh >> 2) & 0x03 per byte — reused in col2 and col6 reconstructions.
                // Trick: _mm256_srli_epi16(v, 2) shifts 16-bit lanes; masking with 0x03 per byte
                // gives the correct byte-wise >>2 result for each byte (cross-byte bleed is masked
                // away: (high_byte << 6) & 0x03 = 0 since high_byte << 6 occupies bits 6-7).
                let qh_sr2 = _mm256_and_si256(_mm256_srli_epi16(qh_ymm, 2), mask_03);

                // Reconstruct 4 × 32 q6 byte columns (values 0–63, stored as u8 in __m256i).
                //
                // col0: (ql_lo & 0x0F) | ((qh & 0x03) << 4)  →  q8b[base..base+32]
                // col2: (ql_hi & 0x0F) | ((qh>>2 & 0x03) << 4) → q8b[base+32..base+64]
                // col4: (ql_lo >> 4) | (qh & 0x30)             → q8b[base+64..base+96]
                // col6: (ql_hi >> 4) | ((qh>>2) & 0x30)        → q8b[base+96..base+128]
                //
                // Left-shift by 4 via _mm256_slli_epi16: for bytes 0–3 in range the low byte
                // result (v << 4) & 0xFF is correct (high byte has no bleed since input ≤ 3).
                let q6_c0 = _mm256_or_si256(
                    _mm256_and_si256(ql_lo, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(qh_ymm, mask_03), 4),
                );
                let q6_c2 = _mm256_or_si256(
                    _mm256_and_si256(ql_hi, mask_0f),
                    _mm256_slli_epi16(qh_sr2, 4),
                );
                // col4: (qh >> 4 & 3) << 4 = qh & 0x30 (bits 4-5 of qh[i]).
                let q6_c4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql_lo, 4), mask_0f),
                    _mm256_and_si256(qh_ymm, mask_30),
                );
                // col6: (qh >> 6 & 3) << 4 = (qh >> 2) & 0x30 (bits 6-7 of qh[i] → positions 4-5).
                let q6_c6 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql_hi, 4), mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16(qh_ymm, 2), mask_30),
                );

                // For each of the 4 columns: dot with the corresponding 32 q8 bytes, then split the
                // 8×i32 ymm result into lower 4×i32 (sub-block `sco+ci*2`) and upper 4×i32
                // (sub-block `sco+ci*2+1`). Reduction order matches scalar sub=0..16, ensuring
                // bit-identical f32 accumulation.
                for (ci, q6_col) in [q6_c0, q6_c2, q6_c4, q6_c6].iter().enumerate() {
                    let q8_ymm = load256(q8b, base + ci * 32);

                    // maddubs: q6_u8 (0–63) × q8_i8 → 16×i16 pair-sums. Each pair sums two adjacent
                    // products, so the bound is 2·63·127 = 16002 (min −16128 at q8 = −128),
                    // < 32767.
                    // madd with 1: widen 16×i16 → 8×i32 (pairs summed).
                    let prod = _mm256_maddubs_epi16(*q6_col, q8_ymm);
                    let sum32 = _mm256_madd_epi16(prod, ones_i16);

                    // bsum: maddubs(1_u8, q8_i8) = q8 pair-sums as i16; madd → 4-group i32 sums.
                    let bsum_i16 = _mm256_maddubs_epi16(ones_u8, q8_ymm);
                    let bsum_i32 = _mm256_madd_epi16(bsum_i16, ones_i16);

                    // Lower 128 bits = elements 0..15 (sub-block `sco+ci*2`).
                    // Upper 128 bits = elements 16..31 (sub-block `sco+ci*2+1`).
                    let sum_lo = _mm256_castsi256_si128(sum32);
                    let sum_hi = _mm256_extracti128_si256::<1>(sum32);
                    let bs_lo = _mm256_castsi256_si128(bsum_i32);
                    let bs_hi = _mm256_extracti128_si256::<1>(bsum_i32);

                    let iprod_0 = hadd_i32_xmm(sum_lo);
                    let iprod_1 = hadd_i32_xmm(sum_hi);
                    let bs_0 = hadd_i32_xmm(bs_lo);
                    let bs_1 = hadd_i32_xmm(bs_hi);

                    let sub_0 = sco + ci * 2;
                    let sub_1 = sco + ci * 2 + 1;
                    s += scales[sub_0] as i8 as i32 * (iprod_0 - 32 * bs_0);
                    s += scales[sub_1] as i8 as i32 * (iprod_1 - 32 * bs_1);
                }
            }
            sumf += d * q8.d[b] * s as f32;
        }
    }
    sumf
}

/// 256-bit AVX-VNNI kernel for `vec_dot_q6k`: same 6-bit column unpack as [`vec_dot_q6k_avx2`],
/// replacing `maddubs`+`madd` with `_mm256_dpbusd_avx_epi32` and reading precomputed `q8.bsums16`
/// for the `−32·bsum` correction.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row or the activation's codes), and the other fields are
/// indexed with checks. The activation's widths rest on the `const` assertions at the top of this
/// file; `ql`'s and `qh`'s on the literals `blk[0..128]` and `blk[128..192]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q6k_avxvnni(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / Q6K_QK;
    assert!(
        q8.bsums16.len() >= nb.saturating_mul(16),
        "vec_dot_q6k_avxvnni: q8.bsums16 too short for {nb} blocks"
    );
    let mut sumf = 0f32;

    let mask_0f = _mm256_set1_epi8(0x0F_u8 as i8);
    let mask_30 = _mm256_set1_epi8(0x30_u8 as i8);
    let mask_03 = _mm256_set1_epi8(0x03_u8 as i8);
    let zero = _mm256_setzero_si256();

    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q6K_BYTES..b * Q6K_BYTES + Q6K_BYTES];
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            let scales = &blk[192..Q6K_D];
            let d = rdf16(&blk[Q6K_D..Q6K_D + 2]);
            let q8b = &q8.qs[b * Q6K_QK..b * Q6K_QK + Q6K_QK];

            let mut s = 0i32;

            for half in 0..2usize {
                let qlo = half * 64;
                let qho = half * 32;
                let sco = half * 8;
                let base = half * 128;

                let qh_ymm = load256(qh, qho);
                let ql_lo = load256(ql, qlo);
                let ql_hi = load256(ql, qlo + 32);

                let qh_sr2 = _mm256_and_si256(_mm256_srli_epi16(qh_ymm, 2), mask_03);

                let q6_c0 = _mm256_or_si256(
                    _mm256_and_si256(ql_lo, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(qh_ymm, mask_03), 4),
                );
                let q6_c2 = _mm256_or_si256(
                    _mm256_and_si256(ql_hi, mask_0f),
                    _mm256_slli_epi16(qh_sr2, 4),
                );
                let q6_c4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql_lo, 4), mask_0f),
                    _mm256_and_si256(qh_ymm, mask_30),
                );
                let q6_c6 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql_hi, 4), mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16(qh_ymm, 2), mask_30),
                );

                for (ci, q6_col) in [q6_c0, q6_c2, q6_c4, q6_c6].iter().enumerate() {
                    let q8_ymm = load256(q8b, base + ci * 32);
                    let sum32 = _mm256_dpbusd_avx_epi32(zero, *q6_col, q8_ymm);
                    let iprod_0 = hadd_i32_xmm(_mm256_castsi256_si128(sum32));
                    let iprod_1 = hadd_i32_xmm(_mm256_extracti128_si256::<1>(sum32));

                    let sub_0 = sco + ci * 2;
                    let sub_1 = sco + ci * 2 + 1;
                    s += scales[sub_0] as i8 as i32 * (iprod_0 - 32 * q8.bsums16[b * 16 + sub_0]);
                    s += scales[sub_1] as i8 as i32 * (iprod_1 - 32 * q8.bsums16[b * 16 + sub_1]);
                }
            }
            sumf += d * q8.d[b] * s as f32;
        }
    }
    sumf
}

/// AVX-512BW kernel for `vec_dot_q6k`: processes BOTH halves of a 256-element block simultaneously
/// using zmm registers (512-bit). The two ql half-lo slices are packed into one zmm via
/// `_mm512_inserti64x4`; qh loads as a single 64-byte zmm (the two halves are contiguous). For
/// each of the 4 q6 columns, both halves' q8 are also packed into one zmm, so a single
/// `maddubs512 → madd512` covers 64 elements at once, the `madd` against the sub-blocks' scales
/// (see the loop), so each super-block takes two horizontal sums (the scaled dots and the
/// activation-sum term) and none per sub-block. Bit-identical to the scalar kernel.
///
/// # Safety
/// The CPU must have AVX-512BW. No length is the caller's duty: the `assert!`s at the top bound
/// `q8.bsums16`, the one load whose length is known only at run time; the other loads are inside
/// range-checked sub-slices. `scales`' and the activation codes' widths rest on the `const`
/// assertions at the top of this file; `ql`'s and `qh`'s on the literals `blk[0..128]` and
/// `blk[128..192]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q6k_avx512bw(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / Q6K_QK;
    let mut sumf = 0f32;

    assert!(
        row.len() >= nb * Q6K_BYTES,
        "vec_dot_q6k: row shorter than {nb} blocks"
    );
    // `vec_dot_q6k`'s `unsafe` call relies on these: `q8.bsums16` is loaded from the whole array.
    assert!(q8.qs.len() >= nb * Q6K_QK && q8.bsums16.len() >= nb * 16 && q8.d.len() >= nb);
    let mask_0f_z = _mm512_set1_epi8(0x0F_u8 as i8);
    let mask_30_z = _mm512_set1_epi8(0x30_u8 as i8);
    let mask_03_z = _mm512_set1_epi8(0x03_u8 as i8);
    // i16 lane groups of eight for column `ci`: scales 2ci, 2ci + 1, 8 + 2ci, 9 + 2ci.
    let pick: [__m512i; 4] = std::array::from_fn(|ci| {
        let lanes: [i16; 32] = std::array::from_fn(|l| {
            let sub = 2 * ci + (l / 8) % 2 + 8 * (l / 16);
            sub as i16
        });
        // SAFETY: `lanes` is the 64 bytes read.
        unsafe { _mm512_loadu_si512(lanes.as_ptr() as *const __m512i) }
    });

    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q6K_BYTES..b * Q6K_BYTES + Q6K_BYTES];
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            let scales = &blk[192..Q6K_D];
            let d = rdf16(&blk[Q6K_D..Q6K_D + 2]);
            let q8b = &q8.qs[b * Q6K_QK..b * Q6K_QK + Q6K_QK];

            // qh is 64 contiguous bytes: h0 in bits 0-255, h1 in bits 256-511 → one zmm load.
            let qh_z = load512(qh, 0);

            // ql_lo_z: lower 256 = ql[0..32] (h0_lo), upper 256 = ql[64..96] (h1_lo).
            // ql_hi_z: lower 256 = ql[32..64] (h0_hi), upper 256 = ql[96..128] (h1_hi).
            // h0 and h1 slices are non-contiguous (separated by 32 bytes), so 2 ymm loads + insert.
            let ql_lo_h0 = load256(ql, 0);
            let ql_lo_h1 = load256(ql, 64);
            let ql_lo_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ql_lo_h0), ql_lo_h1);

            let ql_hi_h0 = load256(ql, 32);
            let ql_hi_h1 = load256(ql, 96);
            let ql_hi_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ql_hi_h0), ql_hi_h1);

            // Same byte-wise shift/mask tricks as AVX2 but on 512-bit registers.
            let qh_sr2_z = _mm512_and_si512(_mm512_srli_epi16(qh_z, 2), mask_03_z);

            let q6_c0_z = _mm512_or_si512(
                _mm512_and_si512(ql_lo_z, mask_0f_z),
                _mm512_slli_epi16(_mm512_and_si512(qh_z, mask_03_z), 4),
            );
            let q6_c2_z = _mm512_or_si512(
                _mm512_and_si512(ql_hi_z, mask_0f_z),
                _mm512_slli_epi16(qh_sr2_z, 4),
            );
            let q6_c4_z = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16(ql_lo_z, 4), mask_0f_z),
                _mm512_and_si512(qh_z, mask_30_z),
            );
            let q6_c6_z = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16(ql_hi_z, 4), mask_0f_z),
                _mm512_and_si512(_mm512_srli_epi16(qh_z, 2), mask_30_z),
            );

            // The scales ride the widening multiply: after `maddubs` (pair sums, at most
            // `2·63·127`) the i16 lanes of column `ci` cover sub-blocks `2ci`, `2ci + 1` (h0) and
            // `8 + 2ci`, `9 + 2ci` (h1), eight lanes each, and `madd` against those scales leaves
            // `Σ sc·sumi` lane-split in i32. The `−32·bsum` offset is `Σ sc·bsums16`, taken once
            // per super-block from the activation's precomputed sums. Integers throughout, exact in
            // any order, so `isum` and the f32 line below are the scalar kernel's bit for bit.
            let sc16 = _mm512_castsi256_si512(_mm256_cvtepi8_epi16(load128(scales, 0)));
            let mut acc = _mm512_setzero_si512();
            for (ci, q6_col_z) in [q6_c0_z, q6_c2_z, q6_c4_z, q6_c6_z].iter().enumerate() {
                // q8 for h0 column ci: q8b[ci*32..ci*32+32]; h1: q8b[128+ci*32..128+ci*32+32].
                let q8_h0 = load256(q8b, ci * 32);
                let q8_h1 = load256(q8b, 128 + ci * 32);
                let q8_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q8_h0), q8_h1);
                let prod = _mm512_maddubs_epi16(*q6_col_z, q8_z);
                let scale = _mm512_permutexvar_epi16(pick[ci], sc16);
                acc = _mm512_add_epi32(acc, _mm512_madd_epi16(prod, scale));
            }
            let corr = _mm512_reduce_add_epi32(_mm512_mullo_epi32(
                _mm512_cvtepi8_epi32(load128(scales, 0)),
                load512(&q8.bsums16, b * 16),
            ));
            let s = _mm512_reduce_add_epi32(acc) - 32 * corr;
            sumf += d * q8.d[b] * s as f32;
        }
    }
    sumf
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q6k_batch_scalar(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let m = q8s.len();
    let nb = in_f / Q6K_QK;

    // Pre-expand Q6 nibbles + high bits into flat[b*256..b*256+256] (values 0–63).
    // Layout: flat[b*256 + half*128 + ci*32 .. +32] = q6 column ci for that half
    // (matches the AVX2 single-token column layout; also usable by scalar per sub-block).
    let mut d_arr = vec![0f32; nb];
    let mut scales_arr = vec![0i8; nb * 16];
    let mut q6_flat = vec![0u8; nb * Q6K_QK];

    for b in 0..nb {
        let blk = &row[b * Q6K_BYTES..b * Q6K_BYTES + Q6K_BYTES];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..Q6K_D];
        d_arr[b] = rdf16(&blk[Q6K_D..Q6K_D + 2]);
        for i in 0..16 {
            scales_arr[b * 16 + i] = scales[i] as i8;
        }
        let flat = &mut q6_flat[b * Q6K_QK..b * Q6K_QK + Q6K_QK];
        for half in 0..2usize {
            let (qlo, qho) = (half * 64, half * 32);
            for l in 0..32usize {
                let q1 = (ql[qlo + l] & 0xF) | ((qh[qho + l] & 3) << 4);
                let q2 = (ql[qlo + l + 32] & 0xF) | (((qh[qho + l] >> 2) & 3) << 4);
                let q3 = (ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4);
                let q4 = (ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4);
                // column-first layout: ci=0→col0(q1), ci=1→col1(q2), ci=2→col2(q3), ci=3→col3(q4)
                flat[half * 128 + l] = q1;
                flat[half * 128 + 32 + l] = q2;
                flat[half * 128 + 64 + l] = q3;
                flat[half * 128 + 96 + l] = q4;
            }
        }
    }

    // Per-token: accumulate sumi/bsum per sub-block, apply int8 scales.
    // sub_off(sub) = (sub/8)*128 + ((sub%8)/2)*32 + ((sub%8)%2)*16
    // This matches both flat q6 and q8.qs layout (same 16-element stride).
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let mut sumi = [0i32; 16];
            let mut bsum = [0i32; 16];
            for sub in 0..16usize {
                let sub_off = (sub / 8) * 128 + ((sub % 8) / 2) * 32 + ((sub % 8) % 2) * 16;
                let q6_ptr = &q6_flat[b * Q6K_QK + sub_off..b * Q6K_QK + sub_off + 16];
                let q8_ptr = &q8.qs[b * Q6K_QK + sub_off..b * Q6K_QK + sub_off + 16];
                for i in 0..16 {
                    let q6v = q6_ptr[i] as i32;
                    let v = q8_ptr[i] as i32;
                    sumi[sub] += q6v * v;
                    bsum[sub] += v;
                }
            }
            // Integer epilogue — see `vec_dot_q6k_scalar`.
            let mut s = 0i32;
            for sub in 0..16 {
                s += scales_arr[b * 16 + sub] as i32 * (sumi[sub] - 32 * bsum[sub]);
            }
            sumf += d_arr[b] * q8.d[b] * s as f32;
        }
        out[r] = sumf;
    }
}

/// Decode one Q6_K weight row into `dec` with AVX2 shifts: per-block `d`, the sixteen i8
/// sub-block scales, and the 6-bit codes (0..63) in column order, `q6[b*256 + half*128 + ci*32
/// .. +32]` for column `ci` of `half`. The same bytes as [`q6k_decode_vnni`] and the scalar
/// batch kernel's decode.
///
/// # Safety
/// AVX2 must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q6k_decode_avx2(row: &[u8], nb: usize, dec: &mut rows::Q6kDec) {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F_u8 as i8);
    let mask_30 = _mm256_set1_epi8(0x30_u8 as i8);
    let mask_03 = _mm256_set1_epi8(0x03_u8 as i8);
    dec.d.resize(nb, 0.0);
    dec.scales.resize(nb * 16, 0);
    dec.q6.resize(nb * Q6K_QK, 0);
    let (d_arr, scales_arr, q6_flat) = (&mut dec.d, &mut dec.scales, &mut dec.q6);

    // SAFETY: `ql`, `qh` and `flat` are range-checked pieces of 128, 64 and `Q6K_QK` bytes; each
    // load and store is inside one of them, the stores by the assertion `Q6K_QK >= 256` above. The
    // CPU features the calls need are among this fn's.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q6K_BYTES..b * Q6K_BYTES + Q6K_BYTES];
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            let scales = &blk[192..Q6K_D];
            d_arr[b] = rdf16(&blk[Q6K_D..Q6K_D + 2]);
            for i in 0..16 {
                scales_arr[b * 16 + i] = scales[i] as i8;
            }
            let flat = &mut q6_flat[b * Q6K_QK..b * Q6K_QK + Q6K_QK];

            for half in 0..2usize {
                let qlo = half * 64;
                let qho = half * 32;

                let qh_ymm = load256(qh, qho);
                let ql_lo = load256(ql, qlo);
                let ql_hi = load256(ql, qlo + 32);

                let qh_sr2 = _mm256_and_si256(_mm256_srli_epi16(qh_ymm, 2), mask_03);

                let q6_c0 = _mm256_or_si256(
                    _mm256_and_si256(ql_lo, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(qh_ymm, mask_03), 4),
                );
                let q6_c2 = _mm256_or_si256(
                    _mm256_and_si256(ql_hi, mask_0f),
                    _mm256_slli_epi16(qh_sr2, 4),
                );
                let q6_c4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql_lo, 4), mask_0f),
                    _mm256_and_si256(qh_ymm, mask_30),
                );
                let q6_c6 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql_hi, 4), mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16(qh_ymm, 2), mask_30),
                );

                // Store columns contiguously: flat[half*128 + ci*32..+32]
                _mm256_storeu_si256(flat[half * 128..].as_mut_ptr() as *mut __m256i, q6_c0);
                _mm256_storeu_si256(flat[half * 128 + 32..].as_mut_ptr() as *mut __m256i, q6_c2);
                _mm256_storeu_si256(flat[half * 128 + 64..].as_mut_ptr() as *mut __m256i, q6_c4);
                _mm256_storeu_si256(flat[half * 128 + 96..].as_mut_ptr() as *mut __m256i, q6_c6);
            }
        }
    }
}

/// The AVX2 per-token dots of [`vec_dot_q6k_batch`] over a row [`q6k_decode_avx2`] (or
/// [`q6k_decode_vnni`]) decoded.
///
/// # Safety
/// AVX2 must be available, and `dec` must be a whole decoded row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q6k_dec_avx2(dec: &rows::Q6kDec, q8s: &[Q8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = dec.nb();
    let ones_u8 = _mm256_set1_epi8(1i8);
    let ones_i16 = _mm256_set1_epi16(1i16);
    let (d_arr, scales_arr, q6_flat) = (&dec.d, &dec.scales, &dec.q6);

    // Per-token: dot each column (32 elements) with q8, compute bsum simultaneously.
    // Identical column/scale accumulation order as single-token AVX2 Q6K → bit-identical.
    // SAFETY: Each load is inside a range-checked piece of the decoded codes or of the activation;
    // the widths rest on the assertion on `Q6K_QK` above. The CPU features the calls need are among
    // this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let d = d_arr[b];
                let flat = &q6_flat[b * Q6K_QK..b * Q6K_QK + Q6K_QK];
                let q8b = &q8.qs[b * Q6K_QK..b * Q6K_QK + Q6K_QK];

                let mut s = 0i32; // integer epilogue — see `vec_dot_q6k_scalar`
                for half in 0..2usize {
                    let sco = half * 8;
                    let base = half * 128;

                    for ci in 0..4usize {
                        let q6_ymm = load256(flat, half * 128 + ci * 32);
                        let q8_ymm = load256(q8b, base + ci * 32);

                        let prod = _mm256_maddubs_epi16(q6_ymm, q8_ymm);
                        let sum32 = _mm256_madd_epi16(prod, ones_i16);
                        let bsum_i16 = _mm256_maddubs_epi16(ones_u8, q8_ymm);
                        let bsum_i32 = _mm256_madd_epi16(bsum_i16, ones_i16);

                        let sum_lo = _mm256_castsi256_si128(sum32);
                        let sum_hi = _mm256_extracti128_si256::<1>(sum32);
                        let bs_lo = _mm256_castsi256_si128(bsum_i32);
                        let bs_hi = _mm256_extracti128_si256::<1>(bsum_i32);

                        let iprod_0 = hadd_i32_xmm(sum_lo);
                        let iprod_1 = hadd_i32_xmm(sum_hi);
                        let bs_0 = hadd_i32_xmm(bs_lo);
                        let bs_1 = hadd_i32_xmm(bs_hi);

                        let sub_0 = sco + ci * 2;
                        let sub_1 = sco + ci * 2 + 1;
                        s += scales_arr[b * 16 + sub_0] as i32 * (iprod_0 - 32 * bs_0);
                        s += scales_arr[b * 16 + sub_1] as i32 * (iprod_1 - 32 * bs_1);
                    }
                }
                sumf += d * q8.d[b] * s as f32;
            }
            out[r] = sumf;
        }
    }
}

/// The 256-bit AVX-VNNI per-token dots of [`vec_dot_q6k_batch`] over a row [`q6k_decode_avx2`]
/// (or [`q6k_decode_vnni`]) decoded.
///
/// # Safety
/// AVX2 and AVX-VNNI must be available, and `dec` must be a whole decoded row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q6k_dec_avxvnni(dec: &rows::Q6kDec, q8s: &[Q8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = dec.nb();
    assert_q8_batch_bounds("vec_dot_q6k_dec_avxvnni", q8s, nb, true, out);
    let zero = _mm256_setzero_si256();
    let (d_arr, scales_arr, q6_flat) = (&dec.d, &dec.scales, &dec.q6);

    // SAFETY: Each load is inside a range-checked piece of the decoded codes or of the activation;
    // `assert_q8_batch_bounds` checks `bsums16`; the widths rest on the assertion on `Q6K_QK`
    // above. The CPU features the calls need are among this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let d = d_arr[b];
                let flat = &q6_flat[b * Q6K_QK..b * Q6K_QK + Q6K_QK];
                let q8b = &q8.qs[b * Q6K_QK..b * Q6K_QK + Q6K_QK];

                let mut s = 0i32;
                for half in 0..2usize {
                    let sco = half * 8;
                    let base = half * 128;

                    for ci in 0..4usize {
                        let q6_ymm = load256(flat, half * 128 + ci * 32);
                        let q8_ymm = load256(q8b, base + ci * 32);
                        let sum32 = _mm256_dpbusd_avx_epi32(zero, q6_ymm, q8_ymm);
                        let iprod_0 = hadd_i32_xmm(_mm256_castsi256_si128(sum32));
                        let iprod_1 = hadd_i32_xmm(_mm256_extracti128_si256::<1>(sum32));

                        let sub_0 = sco + ci * 2;
                        let sub_1 = sco + ci * 2 + 1;
                        s += scales_arr[b * 16 + sub_0] as i32
                            * (iprod_0 - 32 * q8.bsums16[b * 16 + sub_0]);
                        s += scales_arr[b * 16 + sub_1] as i32
                            * (iprod_1 - 32 * q8.bsums16[b * 16 + sub_1]);
                    }
                }
                sumf += d * q8.d[b] * s as f32;
            }
            out[r] = sumf;
        }
    }
}

/// [`q6k_decode_avx2`] with both halves of a block expanded at once in zmm registers: the same
/// bytes.
///
/// # Safety
/// AVX-512BW must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
pub(super) unsafe fn q6k_decode_vnni(row: &[u8], nb: usize, dec: &mut rows::Q6kDec) {
    use std::arch::x86_64::*;
    let mask_0f_z = _mm512_set1_epi8(0x0F_u8 as i8);
    let mask_30_z = _mm512_set1_epi8(0x30_u8 as i8);
    let mask_03_z = _mm512_set1_epi8(0x03_u8 as i8);
    dec.d.resize(nb, 0.0);
    dec.scales.resize(nb * 16, 0);
    dec.q6.resize(nb * Q6K_QK, 0);
    let (d_arr, scales_arr, q6_flat) = (&mut dec.d, &mut dec.scales, &mut dec.q6);

    // SAFETY: `ql`, `qh` and `flat` are range-checked pieces of 128, 64 and `Q6K_QK` bytes; each
    // load and store is inside one of them, the stores by the assertion `Q6K_QK >= 256` above. The
    // CPU features the calls need are among this fn's.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q6K_BYTES..b * Q6K_BYTES + Q6K_BYTES];
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            let scales = &blk[192..Q6K_D];
            d_arr[b] = rdf16(&blk[Q6K_D..Q6K_D + 2]);
            for i in 0..16 {
                scales_arr[b * 16 + i] = scales[i] as i8;
            }
            let flat = &mut q6_flat[b * Q6K_QK..b * Q6K_QK + Q6K_QK];

            // qh is 64 contiguous bytes for both halves → single zmm load.
            let qh_z = load512(qh, 0);

            let ql_lo_h0 = load256(ql, 0);
            let ql_lo_h1 = load256(ql, 64);
            let ql_lo_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ql_lo_h0), ql_lo_h1);
            let ql_hi_h0 = load256(ql, 32);
            let ql_hi_h1 = load256(ql, 96);
            let ql_hi_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ql_hi_h0), ql_hi_h1);

            let qh_sr2_z = _mm512_and_si512(_mm512_srli_epi16(qh_z, 2), mask_03_z);

            let q6_c0_z = _mm512_or_si512(
                _mm512_and_si512(ql_lo_z, mask_0f_z),
                _mm512_slli_epi16(_mm512_and_si512(qh_z, mask_03_z), 4),
            );
            let q6_c2_z = _mm512_or_si512(
                _mm512_and_si512(ql_hi_z, mask_0f_z),
                _mm512_slli_epi16(qh_sr2_z, 4),
            );
            let q6_c4_z = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16(ql_lo_z, 4), mask_0f_z),
                _mm512_and_si512(qh_z, mask_30_z),
            );
            let q6_c6_z = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16(ql_hi_z, 4), mask_0f_z),
                _mm512_and_si512(_mm512_srli_epi16(qh_z, 2), mask_30_z),
            );

            // Each zmm has h0 in lower 256 and h1 in upper 256.
            // Store as [h0(ci), h1(ci)] per column → deinterleave into two 32-byte stores.
            for (ci, q6_z) in [q6_c0_z, q6_c2_z, q6_c4_z, q6_c6_z].iter().enumerate() {
                let h0 = _mm512_castsi512_si256(*q6_z);
                let h1 = _mm512_extracti64x4_epi64::<1>(*q6_z);
                _mm256_storeu_si256(flat[ci * 32..].as_mut_ptr() as *mut __m256i, h0);
                _mm256_storeu_si256(flat[128 + ci * 32..].as_mut_ptr() as *mut __m256i, h1);
            }
        }
    }
}

/// The AVX-512 VNNI per-token dots of [`vec_dot_q6k_batch`] over a row [`q6k_decode_vnni`] (or
/// [`q6k_decode_avx2`]) decoded.
///
/// # Safety
/// AVX-512BW and AVX-512 VNNI must be available, and `dec` must be a whole decoded row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q6k_dec_vnni(dec: &rows::Q6kDec, q8s: &[Q8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = dec.nb();
    assert_q8_batch_bounds("vec_dot_q6k_dec_vnni", q8s, nb, true, out);
    let (d_arr, scales_arr, q6_flat) = (&dec.d, &dec.scales, &dec.q6);

    // Per-token: `flat` is plain linear element order (see `q6k_decode_vnni`: sub-block s = elems
    // 16s..16s+16), so each super-block is 4 straight 64-byte chunks. Each chunk's `dpbusd` yields
    // 16 i32 lanes = 4 sub-blocks × 4 lanes; collapse in-register (2 permute+add steps per chunk,
    // 3 cross-chunk permutes) into ONE zmm holding the 16 per-sub-block dots in order, with no
    // extract and horizontal add per sub-block. The `-32` offset correction reads `q8.bsums16`
    // (computed once at quantize time) instead of re-deriving the activation sums per weight row.
    // Rows go in PAIRS sharing the weight loads.
    let idx_pair = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    let idx_half = _mm512_set_epi32(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
    let idx_q14 = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 28, 24, 20, 16, 12, 8, 4, 0);
    let idx_cat = _mm512_set_epi32(23, 22, 21, 20, 19, 18, 17, 16, 7, 6, 5, 4, 3, 2, 1, 0);

    // SAFETY: `dec.nb()` checked the decoded row and `assert_q8_batch_bounds` every activation
    // for its super-blocks, `bsums16` included; each load is inside one of those, its width
    // resting on the assertion on `Q6K_QK` above. The CPU features the calls need are among
    // this fn's.
    unsafe {
        // One row's integer dots for super-block `b` against the four preloaded weight chunks:
        // sumi16[s] = Σ_{i∈sub-block s} q6[i]·q8[i] (q6 still biased +32, corrected in the
        // epilogue).
        macro_rules! q6k_sumi16 {
            ($q8:expr, $b:expr, $w0:expr, $w1:expr, $w2:expr, $w3:expr) => {{
                let qs = &$q8.qs[$b * Q6K_QK..$b * Q6K_QK + Q6K_QK];
                let a0 = load512(qs, 0);
                let a1 = load512(qs, 64);
                let a2 = load512(qs, 128);
                let a3 = load512(qs, 192);
                // dpbusd: one op per 64-byte chunk instead of the maddubs+madd pair —
                // integer-exact both ways (u8≤63 × i8 groups can't saturate the i16 pairs).
                let z = _mm512_setzero_si512();
                let s0 = _mm512_dpbusd_epi32(z, $w0, a0);
                let s1 = _mm512_dpbusd_epi32(z, $w1, a1);
                let s2 = _mm512_dpbusd_epi32(z, $w2, a2);
                let s3 = _mm512_dpbusd_epi32(z, $w3, a3);
                let c0 = _mm512_add_epi32(s0, _mm512_permutexvar_epi32(idx_pair, s0));
                let c0 = _mm512_add_epi32(c0, _mm512_permutexvar_epi32(idx_half, c0));
                let c1 = _mm512_add_epi32(s1, _mm512_permutexvar_epi32(idx_pair, s1));
                let c1 = _mm512_add_epi32(c1, _mm512_permutexvar_epi32(idx_half, c1));
                let c2 = _mm512_add_epi32(s2, _mm512_permutexvar_epi32(idx_pair, s2));
                let c2 = _mm512_add_epi32(c2, _mm512_permutexvar_epi32(idx_half, c2));
                let c3 = _mm512_add_epi32(s3, _mm512_permutexvar_epi32(idx_pair, s3));
                let c3 = _mm512_add_epi32(c3, _mm512_permutexvar_epi32(idx_half, c3));
                let lo = _mm512_permutex2var_epi32(c0, idx_q14, c1); // subs 0..7 in lanes 0..7
                let hi = _mm512_permutex2var_epi32(c2, idx_q14, c3); // subs 8..15 in lanes 0..7
                _mm512_permutex2var_epi32(lo, idx_cat, hi)
            }};
        }
        // INTEGER epilogue in SIMD (see `vec_dot_q6k_scalar`): `Σ_s sc_s·(dp_s − 32·bsum_s)` fully
        // in 16 i32 lanes (mullo + one reduce), then one f32 multiply: no order-pinned f32 chain
        // over the sub-blocks on the critical path.
        macro_rules! q6k_epilogue {
            ($q8:expr, $b:expr, $sumi_z:expr, $scales_z:expr, $sumf:expr) => {{
                let bs = load512(&$q8.bsums16, $b * 16);
                let corr = _mm512_sub_epi32($sumi_z, _mm512_slli_epi32::<5>(bs));
                let isum = _mm512_reduce_add_epi32(_mm512_mullo_epi32(corr, $scales_z));
                $sumf += d_arr[$b] * $q8.d[$b] * isum as f32;
            }};
        }

        for rp in 0..m / 2 {
            let (ra, rb) = (2 * rp, 2 * rp + 1);
            let (q8a, q8b) = (&q8s[ra], &q8s[rb]);
            let (mut sumf_a, mut sumf_b) = (0f32, 0f32);
            for b in 0..nb {
                let flat = &q6_flat[b * Q6K_QK..b * Q6K_QK + Q6K_QK];
                let w0 = load512(flat, 0);
                let w1 = load512(flat, 64);
                let w2 = load512(flat, 128);
                let w3 = load512(flat, 192);
                let sc_z = _mm512_cvtepi8_epi32(load128(scales_arr, b * 16));
                let sumi_a = q6k_sumi16!(q8a, b, w0, w1, w2, w3);
                let sumi_b = q6k_sumi16!(q8b, b, w0, w1, w2, w3);
                q6k_epilogue!(q8a, b, sumi_a, sc_z, sumf_a);
                q6k_epilogue!(q8b, b, sumi_b, sc_z, sumf_b);
            }
            out[ra] = sumf_a;
            out[rb] = sumf_b;
        }
        if m % 2 == 1 {
            let r = m - 1;
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let flat = &q6_flat[b * Q6K_QK..b * Q6K_QK + Q6K_QK];
                let w0 = load512(flat, 0);
                let w1 = load512(flat, 64);
                let w2 = load512(flat, 128);
                let w3 = load512(flat, 192);
                let sc_z = _mm512_cvtepi8_epi32(load128(scales_arr, b * 16));
                let sumi = q6k_sumi16!(q8, b, w0, w1, w2, w3);
                q6k_epilogue!(q8, b, sumi, sc_z, sumf);
            }
            out[r] = sumf;
        }
    }
}

#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q6k_batch<const CAPPED: bool>(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % Q6K_QK,
        0,
        "vec_dot_q6k_batch: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    if let Some(k) = rows::Q6kRows::<CAPPED>::new(in_f) {
        return k.batch(row, q8s, out);
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q6k_batch(row, q8s, in_f, out) };
    }
    vec_dot_q6k_batch_scalar(row, q8s, in_f, out);
}
