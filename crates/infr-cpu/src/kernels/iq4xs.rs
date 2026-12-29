//! IQ4_XS dot kernels: one-row and batch variants at every SIMD tier.

use super::*;

// What the kernels below load at once fits the pieces they cut it from, as far as the block
// layout decides their lengths (the load helpers only `debug_assert!` it).
const _: () = assert!(IQ4XS_BYTES - 8 >= 128);
const _: () = assert!(IQ4XS_QK >= 256);

/// `Σ weight·x` for one IQ4_XS row (136 bytes / 256 elems) against the Q8 activation. Weight value
/// is `d·(ls−32)·KVALUES_IQ4NL[code]` over 8 sub-blocks of 32 (6-bit `ls` scale per sub-block, a
/// signed 16-entry codebook). Dispatches to the best SIMD path available at runtime
/// (vnni → avx512bw → avx2 → scalar). Same signed-weight × int8-activation regime as Q6_K, but the
/// weight is a codebook lookup (Q8_0's `abs/sign` maddubs trick) rather than the `q6−32` linear
/// offset, and the per-sub-block `(ls−32)` scale folds into the SAME i32 integer epilogue Q6_K
/// uses.
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq4xs<const CAPPED: bool>(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % IQ4XS_QK,
        0,
        "vec_dot_iq4xs: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW and AVX-512 VNNI. The kernel loads only from
            // range-checked sub-slices and the codebook. The load widths rest on the `const`
            // assertions at the top of this file, the codebook's on the one on `KVALUES_IQ4NL` in
            // `fp4.rs`.
            return unsafe { vec_dot_iq4xs_vnni(row, q8, in_f) };
        }
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW; lengths as on the arm above.
            return unsafe { vec_dot_iq4xs_avx512bw(row, q8, in_f) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the arm above.
            return unsafe { vec_dot_iq4xs_avxvnni(row, q8, in_f) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the arm above.
            return unsafe { vec_dot_iq4xs_avx2(row, q8, in_f) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_iq4xs(row, q8, in_f) };
    }
    vec_dot_iq4xs_scalar(row, q8, in_f)
}

/// Decode the 6-bit `ls` scale for sub-block `ib` of an IQ4_XS block and return `ls − 32`.
/// `lo` = low 4 bits from `scales_l[ib/2]`, `hi` = high 2 bits from `scales_h`.
#[inline]
pub(super) fn iq4xs_ls_minus_32(scales_h: u16, scales_l: &[u8], ib: usize) -> i32 {
    let lo = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32;
    let hi = ((scales_h >> (2 * ib)) & 3) as i32;
    (lo | (hi << 4)) - 32
}

/// Scalar fallback for `vec_dot_iq4xs`; also used on non-x86 targets. Accumulates a signed integer
/// dot per 32-element sub-block, weights the dots by the integer `(ls−32)` scale in an i32 epilogue
/// (order-free, exact — see `vec_dot_q6k_scalar`), then ONE f32 multiply per super-block.
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_iq4xs_scalar(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let nb = in_f / IQ4XS_QK;
    let mut sumf = 0f32;
    for b in 0..nb {
        let blk = &row[b * IQ4XS_BYTES..b * IQ4XS_BYTES + IQ4XS_BYTES];
        let d = rdf16(&blk[IQ4XS_D..IQ4XS_D + 2]);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..IQ4XS_BYTES];
        let q8b = &q8.qs[b * IQ4XS_QK..b * IQ4XS_QK + IQ4XS_QK];
        let mut isum = 0i32;
        for ib in 0..8usize {
            let qsb = &qs[ib * 16..ib * 16 + 16];
            let a = &q8b[ib * 32..ib * 32 + 32];
            let mut dot = 0i32;
            for j in 0..16usize {
                // low nibble → element j (0..15); high nibble → element j+16 (16..31).
                let w_lo = KVALUES_IQ4NL[(qsb[j] & 0xF) as usize] as i32;
                let w_hi = KVALUES_IQ4NL[(qsb[j] >> 4) as usize] as i32;
                dot += w_lo * a[j] as i32;
                dot += w_hi * a[j + 16] as i32;
            }
            isum += iq4xs_ls_minus_32(scales_h, scales_l, ib) * dot;
        }
        sumf += d * q8.d[b] * isum as f32;
    }
    sumf
}

/// AVX2 kernel for `vec_dot_iq4xs`: one 32-element sub-block per iteration. The 16 code bytes are
/// nibble-unpacked into a 32-byte codes ymm (low nibbles → elems 0–15 in the low lane, high nibbles
/// → elems 16–31 in the high lane); a `pshufb` against the broadcast codebook table yields the 32
/// signed i8 weights. The signed×int8 dot reuses Q8_0's `abs(w)`/`sign(w)·a` maddubs trick, then the
/// same i32 `(ls−32)`-weighted epilogue as the scalar path → bit-identical (integer dot, order-free).
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: every load is inside a range-checked
/// sub-slice (of the weight row, the activation's codes or a buffer built here) or a fixed array,
/// and the other fields are indexed with checks. The load widths rest on the `const` assertions at
/// the top of this file, the codebook's on the one on `KVALUES_IQ4NL` in `fp4.rs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_iq4xs_avx2(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / IQ4XS_QK;
    let mut sumf = 0f32;
    let mask_0f = _mm256_set1_epi8(0x0F_u8 as i8);
    let ones_i16 = _mm256_set1_epi16(1i16);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        // Codebook table broadcast into both 128-bit lanes for lane-local pshufb.
        let table = _mm256_broadcastsi128_si256(load128(&KVALUES_IQ4NL, 0));
        for b in 0..nb {
            let blk = &row[b * IQ4XS_BYTES..b * IQ4XS_BYTES + IQ4XS_BYTES];
            let d = rdf16(&blk[IQ4XS_D..IQ4XS_D + 2]);
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..IQ4XS_BYTES];
            let q8b = &q8.qs[b * IQ4XS_QK..b * IQ4XS_QK + IQ4XS_QK];
            let mut isum = 0i32;
            for ib in 0..8usize {
                // 16 code bytes → xmm; nibbles → 32 codes ([lo16 | hi16]).
                let codes16 = load128(qs, ib * 16);
                let lo =
                    _mm256_castsi128_si256(_mm_and_si128(codes16, _mm256_castsi256_si128(mask_0f)));
                let hi = _mm256_castsi128_si256(_mm_and_si128(
                    _mm_srli_epi16(codes16, 4),
                    _mm256_castsi256_si128(mask_0f),
                ));
                // codes ymm: low lane = lo nibbles (elems 0–15), high lane = hi nibbles (elems
                // 16–31).
                let codes = _mm256_inserti128_si256::<1>(lo, _mm256_castsi256_si128(hi));
                let w = _mm256_shuffle_epi8(table, codes); // 32 signed i8 codebook weights
                let a = load256(q8b, ib * 32);
                // Q8_0 sign trick: |w| unsigned × sign(w)·a signed → maddubs. Pair sum ≤ 2·127·127
                // < 2^15.
                let w_abs = _mm256_abs_epi8(w);
                let a_signed = _mm256_sign_epi8(a, w);
                let prod = _mm256_maddubs_epi16(w_abs, a_signed);
                let sum32 = _mm256_madd_epi16(prod, ones_i16);
                let dot = hadd_i32_ymm(sum32);
                isum += iq4xs_ls_minus_32(scales_h, scales_l, ib) * dot;
            }
            sumf += d * q8.d[b] * isum as f32;
        }
    }
    sumf
}

/// 256-bit AVX-VNNI kernel for `vec_dot_iq4xs`: uses `dpbusd(abs(a), sign(w, a))` so `a` may hit
/// `i8::MIN` (`abs(a) = 128u8` is exact and `sign(w, a) = -w` never wraps because every
/// `KVALUES_IQ4NL` entry satisfies `|w| <= 127`).
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row or the activation's codes) or the fixed codebook,
/// and the other fields are indexed with checks. The load widths rest on the `const` assertions at
/// the top of this file, the codebook's on the one on `KVALUES_IQ4NL` in `fp4.rs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_iq4xs_avxvnni(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / IQ4XS_QK;
    let mut sumf = 0f32;
    let mask_0f = _mm256_set1_epi8(0x0F_u8 as i8);
    let zero = _mm256_setzero_si256();
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        let table = _mm256_broadcastsi128_si256(load128(&KVALUES_IQ4NL, 0));
        for b in 0..nb {
            let blk = &row[b * IQ4XS_BYTES..b * IQ4XS_BYTES + IQ4XS_BYTES];
            let d = rdf16(&blk[IQ4XS_D..IQ4XS_D + 2]);
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..IQ4XS_BYTES];
            let q8b = &q8.qs[b * IQ4XS_QK..b * IQ4XS_QK + IQ4XS_QK];
            let mut isum = 0i32;
            for ib in 0..8usize {
                let codes16 = load128(qs, ib * 16);
                let lo =
                    _mm256_castsi128_si256(_mm_and_si128(codes16, _mm256_castsi256_si128(mask_0f)));
                let hi = _mm256_castsi128_si256(_mm_and_si128(
                    _mm_srli_epi16(codes16, 4),
                    _mm256_castsi256_si128(mask_0f),
                ));
                let codes = _mm256_inserti128_si256::<1>(lo, _mm256_castsi256_si128(hi));
                let w = _mm256_shuffle_epi8(table, codes);
                let a = load256(q8b, ib * 32);
                let a_abs = _mm256_abs_epi8(a);
                let w_signed = _mm256_sign_epi8(w, a);
                let sum32 = _mm256_dpbusd_avx_epi32(zero, a_abs, w_signed);
                let dot = hadd_i32_ymm(sum32);
                isum += iq4xs_ls_minus_32(scales_h, scales_l, ib) * dot;
            }
            sumf += d * q8.d[b] * isum as f32;
        }
    }
    sumf
}

/// AVX-512BW kernel for `vec_dot_iq4xs`: TWO sub-blocks (64 elems) per zmm. Both sub-blocks' 16 code
/// bytes are nibble-unpacked and lane-shuffled into a 64-byte codes zmm laid out
/// `[lo(ib) | hi(ib) | lo(ib+1) | hi(ib+1)]` to match the contiguous 64-byte activation load; a
/// single `pshufb512` produces 64 signed weights. The signed×int8 dot uses the Q8_0 abs/sign trick
/// at ymm granularity (no `_mm512_sign_epi8`), then splits the 16 i32 lanes back into the two
/// per-sub-block dots for the SAME i32 `(ls−32)` epilogue → bit-identical to scalar.
///
/// # Safety
/// The CPU must have AVX-512BW. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row, the activation's codes or a buffer built here) or a
/// fixed array, and the other fields are indexed with checks. The load widths rest on the `const`
/// assertions at the top of this file, the codebook's on the one on `KVALUES_IQ4NL` in `fp4.rs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_iq4xs_avx512bw(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / IQ4XS_QK;
    let mut sumf = 0f32;
    let mask_0f = _mm256_set1_epi8(0x0F_u8 as i8);
    let ones_i16_z = _mm512_set1_epi16(1i16);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        let table_z = _mm512_broadcast_i32x4(load128(&KVALUES_IQ4NL, 0));
        for b in 0..nb {
            let blk = &row[b * IQ4XS_BYTES..b * IQ4XS_BYTES + IQ4XS_BYTES];
            let d = rdf16(&blk[IQ4XS_D..IQ4XS_D + 2]);
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..IQ4XS_BYTES];
            let q8b = &q8.qs[b * IQ4XS_QK..b * IQ4XS_QK + IQ4XS_QK];
            let mut isum = 0i32;
            for k in 0..4usize {
                let ib = 2 * k;
                // 32 code bytes covering sub-blocks ib (low lane) and ib+1 (high lane).
                let codes32 = load256(qs, ib * 16);
                // lanes: [lo(ib), lo(ib+1)]
                let lo = _mm256_and_si256(codes32, mask_0f);
                // [hi(ib), hi(ib+1)]
                let hi = _mm256_and_si256(_mm256_srli_epi16(codes32, 4), mask_0f);
                // Reorder 128-bit lanes into [lo(ib), hi(ib)] and [lo(ib+1), hi(ib+1)].
                let low256 = _mm256_permute2x128_si256::<0x20>(lo, hi);
                let up256 = _mm256_permute2x128_si256::<0x31>(lo, hi);
                let codes_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low256), up256);
                // 64 signed weights
                let w_z = _mm512_shuffle_epi8(table_z, codes_z);
                // 64 contiguous activation bytes = [a(ib) | a(ib+1)], lanes align with w_z.
                let a_z = load512(q8b, ib * 32);
                // Sign trick at ymm level (no _mm512_sign_epi8), then repack into zmm.
                let w0 = _mm512_castsi512_si256(w_z);
                let w1 = _mm512_extracti64x4_epi64::<1>(w_z);
                let a0 = _mm512_castsi512_si256(a_z);
                let a1 = _mm512_extracti64x4_epi64::<1>(a_z);
                let wabs_z = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_abs_epi8(w0)),
                    _mm256_abs_epi8(w1),
                );
                let as_z = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_sign_epi8(a0, w0)),
                    _mm256_sign_epi8(a1, w1),
                );
                let prod = _mm512_maddubs_epi16(wabs_z, as_z);
                let sum32 = _mm512_madd_epi16(prod, ones_i16_z);
                // Lower ymm = sub-block ib's 8 i32; upper ymm = sub-block ib+1's.
                let dot_ib = hadd_i32_ymm(_mm512_castsi512_si256(sum32));
                let dot_ib1 = hadd_i32_ymm(_mm512_extracti64x4_epi64::<1>(sum32));
                isum += iq4xs_ls_minus_32(scales_h, scales_l, ib) * dot_ib;
                isum += iq4xs_ls_minus_32(scales_h, scales_l, ib + 1) * dot_ib1;
            }
            sumf += d * q8.d[b] * isum as f32;
        }
    }
    sumf
}

/// AVX-512 VNNI kernel for `vec_dot_iq4xs`: TWO sub-blocks (64 elems) per zmm. Uses the same
/// nibble unpack, `pshufb512`, and ymm-level `abs`/`sign` repack as [`vec_dot_iq4xs_avx512bw`],
/// replacing the `maddubs_epi16` + `madd_epi16` pair with `_mm512_dpbusd_epi32`, then applies the
/// same i32 `(ls−32)` epilogue → bit-identical to scalar.
///
/// # Safety
/// The CPU must have AVX-512BW and AVX-512 VNNI. No length is the caller's duty: every load is
/// inside a range-checked sub-slice (of the weight row, the activation's codes or a buffer built
/// here) or a fixed array, and the other fields are indexed with checks. The load widths rest on
/// the `const` assertions at the top of this file, the codebook's on the one on `KVALUES_IQ4NL` in
/// `fp4.rs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_iq4xs_vnni(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / IQ4XS_QK;
    let mut sumf = 0f32;
    let mask_0f = _mm256_set1_epi8(0x0F_u8 as i8);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        let table_z = _mm512_broadcast_i32x4(load128(&KVALUES_IQ4NL, 0));
        for b in 0..nb {
            let blk = &row[b * IQ4XS_BYTES..b * IQ4XS_BYTES + IQ4XS_BYTES];
            let d = rdf16(&blk[IQ4XS_D..IQ4XS_D + 2]);
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..IQ4XS_BYTES];
            let q8b = &q8.qs[b * IQ4XS_QK..b * IQ4XS_QK + IQ4XS_QK];
            let mut isum = 0i32;
            for k in 0..4usize {
                let ib = 2 * k;
                // 32 code bytes covering sub-blocks ib (low lane) and ib+1 (high lane).
                let codes32 = load256(qs, ib * 16);
                // lanes: [lo(ib), lo(ib+1)]
                let lo = _mm256_and_si256(codes32, mask_0f);
                // [hi(ib), hi(ib+1)]
                let hi = _mm256_and_si256(_mm256_srli_epi16(codes32, 4), mask_0f);
                // Reorder 128-bit lanes into [lo(ib), hi(ib)] and [lo(ib+1), hi(ib+1)].
                let low256 = _mm256_permute2x128_si256::<0x20>(lo, hi);
                let up256 = _mm256_permute2x128_si256::<0x31>(lo, hi);
                let codes_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low256), up256);
                // 64 signed weights
                let w_z = _mm512_shuffle_epi8(table_z, codes_z);
                // 64 contiguous activation bytes = [a(ib) | a(ib+1)], lanes align with w_z.
                let a_z = load512(q8b, ib * 32);
                // Sign trick at ymm level (no _mm512_sign_epi8), then repack into zmm.
                let w0 = _mm512_castsi512_si256(w_z);
                let w1 = _mm512_extracti64x4_epi64::<1>(w_z);
                let a0 = _mm512_castsi512_si256(a_z);
                let a1 = _mm512_extracti64x4_epi64::<1>(a_z);
                let wabs_z = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_abs_epi8(w0)),
                    _mm256_abs_epi8(w1),
                );
                let as_z = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_sign_epi8(a0, w0)),
                    _mm256_sign_epi8(a1, w1),
                );
                let sum32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wabs_z, as_z);
                // Lower ymm = sub-block ib's 8 i32; upper ymm = sub-block ib+1's.
                let dot_ib = hadd_i32_ymm(_mm512_castsi512_si256(sum32));
                let dot_ib1 = hadd_i32_ymm(_mm512_extracti64x4_epi64::<1>(sum32));
                isum += iq4xs_ls_minus_32(scales_h, scales_l, ib) * dot_ib;
                isum += iq4xs_ls_minus_32(scales_h, scales_l, ib + 1) * dot_ib1;
            }
            sumf += d * q8.d[b] * isum as f32;
        }
    }
    sumf
}

/// Batched `Σ weight·x` for one IQ4_XS row against `m` Q8 activations (`out[r]`). Dispatches
/// vnni → avx2 → scalar. Mirrors `vec_dot_q6k_batch`: the weight row's codebook lookup (nibble
/// unpack + `pshufb`) is done ONCE into a flat signed-i8 buffer, then reused across all `m` token
/// activations — amortising the decode the single-token path would repeat per token.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq4xs_batch<const CAPPED: bool>(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % IQ4XS_QK,
        0,
        "vec_dot_iq4xs_batch: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW and AVX-512 VNNI. The kernel cuts the row and
            // the activations' codes with checked slicing and loads from the buffer it decodes
            // into (`IQ4XS_QK` a block). The load widths rest on the `const` assertions at the top
            // of this file, the codebook's on the one on `KVALUES_IQ4NL` in `fp4.rs`.
            return unsafe { vec_dot_iq4xs_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the arm above.
            return unsafe { vec_dot_iq4xs_batch_avxvnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the arm above.
            return unsafe { vec_dot_iq4xs_batch_avx2(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_iq4xs_batch(row, q8s, in_f, out) };
    }
    vec_dot_iq4xs_batch_scalar(row, q8s, in_f, out);
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_iq4xs_batch_scalar(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let m = q8s.len();
    let nb = in_f / IQ4XS_QK;
    // Pre-expand codebook weights (signed i8), (ls−32) scales, and d ONCE per super-block.
    let mut d_arr = vec![0f32; nb];
    let mut ls_arr = vec![0i32; nb * 8];
    let mut w_flat = vec![0i8; nb * IQ4XS_QK];
    for b in 0..nb {
        let blk = &row[b * IQ4XS_BYTES..b * IQ4XS_BYTES + IQ4XS_BYTES];
        d_arr[b] = rdf16(&blk[IQ4XS_D..IQ4XS_D + 2]);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..IQ4XS_BYTES];
        for ib in 0..8usize {
            ls_arr[b * 8 + ib] = iq4xs_ls_minus_32(scales_h, scales_l, ib);
            let qsb = &qs[ib * 16..ib * 16 + 16];
            let dst = &mut w_flat[b * IQ4XS_QK + ib * 32..b * IQ4XS_QK + ib * 32 + 32];
            for j in 0..16usize {
                dst[j] = KVALUES_IQ4NL[(qsb[j] & 0xF) as usize];
                dst[j + 16] = KVALUES_IQ4NL[(qsb[j] >> 4) as usize];
            }
        }
    }
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let q8b = &q8.qs[b * IQ4XS_QK..b * IQ4XS_QK + IQ4XS_QK];
            let mut isum = 0i32;
            for ib in 0..8usize {
                let w = &w_flat[b * IQ4XS_QK + ib * 32..b * IQ4XS_QK + ib * 32 + 32];
                let a = &q8b[ib * 32..ib * 32 + 32];
                let mut dot = 0i32;
                for i in 0..32usize {
                    dot += w[i] as i32 * a[i] as i32;
                }
                isum += ls_arr[b * 8 + ib] * dot;
            }
            sumf += d_arr[b] * q8.d[b] * isum as f32;
        }
        out[r] = sumf;
    }
}

/// Expand one IQ4_XS weight row's scales and codebook values into flat buffers ONCE per row:
/// `d_arr` (`nb` f32 super-block scales), `ls_arr` (`nb * 8` `(ls−32)` sub-block scales), and
/// `w_flat` (`nb * IQ4XS_QK` signed i8 codebook weights, `lo` nibbles at `0..16` and `hi` nibbles
/// at `16..32` of each 32-element sub-block). Shared by the AVX2 and VNNI batch kernels.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: each block of `row` is cut with checked
/// slicing and the outputs are allocated here for `nb` blocks; the widths of the loads and stores
/// inside them rest on the `const` assertions at the top of this file, the codebook's on the one on
/// `KVALUES_IQ4NL` in `fp4.rs`.
#[cfg(target_arch = "x86_64")] // only the x86 SIMD batch kernels call this — dead code on aarch64
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn iq4xs_decode_row_avx2(row: &[u8], nb: usize) -> (Vec<f32>, Vec<i32>, Vec<i8>) {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F_u8 as i8);
    let mut d_arr = vec![0f32; nb];
    let mut ls_arr = vec![0i32; nb * 8];
    let mut w_flat = vec![0i8; nb * IQ4XS_QK];
    // SAFETY: Every load and store is in bounds for the reasons this fn's # Safety gives. The CPU
    // features the calls need are among this fn's.
    unsafe {
        let table = _mm256_broadcastsi128_si256(load128(&KVALUES_IQ4NL, 0));
        for b in 0..nb {
            let blk = &row[b * IQ4XS_BYTES..b * IQ4XS_BYTES + IQ4XS_BYTES];
            d_arr[b] = rdf16(&blk[IQ4XS_D..IQ4XS_D + 2]);
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..IQ4XS_BYTES];
            for ib in 0..8usize {
                ls_arr[b * 8 + ib] = iq4xs_ls_minus_32(scales_h, scales_l, ib);
                let codes16 = load128(qs, ib * 16);
                let lo =
                    _mm256_castsi128_si256(_mm_and_si128(codes16, _mm256_castsi256_si128(mask_0f)));
                let hi = _mm256_castsi128_si256(_mm_and_si128(
                    _mm_srli_epi16(codes16, 4),
                    _mm256_castsi256_si128(mask_0f),
                ));
                let codes = _mm256_inserti128_si256::<1>(lo, _mm256_castsi256_si128(hi));
                let w = _mm256_shuffle_epi8(table, codes);
                _mm256_storeu_si256(
                    w_flat[b * IQ4XS_QK + ib * 32..].as_mut_ptr() as *mut __m256i,
                    w,
                );
            }
        }
    }
    (d_arr, ls_arr, w_flat)
}

/// AVX2 batch kernel for IQ4_XS: expand the weight row's codebook values once via
/// [`iq4xs_decode_row_avx2`], store signed i8 to `w_flat`, then per token run the Q8_0 abs/sign
/// maddubs dot. Integer dot is order-free, and the epilogue formula matches the scalar path →
/// bit-identical.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: the row's blocks and the activation's
/// codes are cut with checked slicing, and the decoded codes are allocated here at `IQ4XS_QK` a
/// block and loaded inside their block. The load widths rest on the `const` assertions at the top
/// of this file, the codebook's on the one on `KVALUES_IQ4NL` in `fp4.rs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_iq4xs_batch_avx2(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / IQ4XS_QK;
    let ones_i16 = _mm256_set1_epi16(1i16);
    // SAFETY: `iq4xs_decode_row_avx2` checks each block slice of `row` and allocates `w_flat` at
    // `nb * IQ4XS_QK`. Every subsequent load is inside block `b` of `w_flat` or of the activation's
    // codes; the widths rest on the assertions on `IQ4XS_QK` above. The CPU features the calls
    // need are among this fn's.
    unsafe {
        let (d_arr, ls_arr, w_flat) = iq4xs_decode_row_avx2(row, nb);
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let q8b = &q8.qs[b * IQ4XS_QK..b * IQ4XS_QK + IQ4XS_QK];
                let mut isum = 0i32;
                for ib in 0..8usize {
                    let w = load256(&w_flat, b * IQ4XS_QK + ib * 32);
                    let a = load256(q8b, ib * 32);
                    let w_abs = _mm256_abs_epi8(w);
                    let a_signed = _mm256_sign_epi8(a, w);
                    let prod = _mm256_maddubs_epi16(w_abs, a_signed);
                    let sum32 = _mm256_madd_epi16(prod, ones_i16);
                    let dot = hadd_i32_ymm(sum32);
                    isum += ls_arr[b * 8 + ib] * dot;
                }
                sumf += d_arr[b] * q8.d[b] * isum as f32;
            }
            out[r] = sumf;
        }
    }
}

/// 256-bit AVX-VNNI batch kernel for IQ4_XS: expands the weight row once via
/// [`iq4xs_decode_row_avx2`], then per token uses `dpbusd(abs(a), sign(w, a))` (exact even for
/// `a == i8::MIN` since every `KVALUES_IQ4NL` entry has `|w| <= 127`).
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: the row's blocks and the
/// activation's codes are cut with checked slicing, and the decoded codes are allocated here at
/// `IQ4XS_QK` a block and loaded inside their block. The load widths rest on the `const`
/// assertions at the top of this file, the codebook's on the one on `KVALUES_IQ4NL` in `fp4.rs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_iq4xs_batch_avxvnni(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / IQ4XS_QK;
    let zero = _mm256_setzero_si256();
    // SAFETY: `iq4xs_decode_row_avx2` checks each block slice of `row` and allocates `w_flat` at
    // `nb * IQ4XS_QK`. Every subsequent load is inside block `b` of `w_flat` or of the activation's
    // codes; the widths rest on the assertions on `IQ4XS_QK` above. The CPU features the calls
    // need are among this fn's.
    unsafe {
        let (d_arr, ls_arr, w_flat) = iq4xs_decode_row_avx2(row, nb);
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let q8b = &q8.qs[b * IQ4XS_QK..b * IQ4XS_QK + IQ4XS_QK];
                let mut isum = 0i32;
                for ib in 0..8usize {
                    let w = load256(&w_flat, b * IQ4XS_QK + ib * 32);
                    let a = load256(q8b, ib * 32);
                    let a_abs = _mm256_abs_epi8(a);
                    let w_signed = _mm256_sign_epi8(w, a);
                    let sum32 = _mm256_dpbusd_avx_epi32(zero, a_abs, w_signed);
                    let dot = hadd_i32_ymm(sum32);
                    isum += ls_arr[b * 8 + ib] * dot;
                }
                sumf += d_arr[b] * q8.d[b] * isum as f32;
            }
            out[r] = sumf;
        }
    }
}

/// AVX-512 VNNI batch kernel for IQ4_XS: expand the weight row once via [`iq4xs_decode_row_avx2`],
/// then per token process two 32-element sub-blocks (64 elems) per zmm with the Q8_0 abs/sign trick
/// at ymm granularity and `_mm512_dpbusd_epi32`. Integer dot is order-free, and the per-block f32
/// accumulation runs in ascending block order matching the scalar path → bit-identical.
///
/// # Safety
/// The CPU must have AVX-512BW and AVX-512 VNNI. No length is the caller's duty: the row's blocks
/// and the activation's codes are cut with checked slicing, and the decoded codes are allocated
/// here at `IQ4XS_QK` a block and loaded inside their block. The load widths rest on the `const`
/// assertions at the top of this file, the codebook's on the one on `KVALUES_IQ4NL` in `fp4.rs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_iq4xs_batch_vnni(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / IQ4XS_QK;
    // SAFETY: `iq4xs_decode_row_avx2` checks each block slice of `row` and allocates `w_flat` at
    // `nb * IQ4XS_QK`. Every subsequent 64-byte load is inside block `b` of `w_flat` or of the
    // activation's codes (`ib * 32 + 64 <= 256` for `k in 0..4`); the widths rest on the assertions
    // on `IQ4XS_QK` above. The CPU features the calls need are among this fn's.
    unsafe {
        let (d_arr, ls_arr, w_flat) = iq4xs_decode_row_avx2(row, nb);
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let q8b = &q8.qs[b * IQ4XS_QK..b * IQ4XS_QK + IQ4XS_QK];
                let mut isum = 0i32;
                for k in 0..4usize {
                    let ib = 2 * k;
                    let w_z = load512(&w_flat, b * IQ4XS_QK + ib * 32);
                    let a_z = load512(q8b, ib * 32);
                    // Sign trick at ymm level (no _mm512_sign_epi8), then repack into zmm.
                    let w0 = _mm512_castsi512_si256(w_z);
                    let w1 = _mm512_extracti64x4_epi64::<1>(w_z);
                    let a0 = _mm512_castsi512_si256(a_z);
                    let a1 = _mm512_extracti64x4_epi64::<1>(a_z);
                    let wabs_z = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_abs_epi8(w0)),
                        _mm256_abs_epi8(w1),
                    );
                    let as_z = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_sign_epi8(a0, w0)),
                        _mm256_sign_epi8(a1, w1),
                    );
                    let sum32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wabs_z, as_z);
                    // Lower ymm = sub-block ib's 8 i32; upper ymm = sub-block ib+1's.
                    let dot_ib = hadd_i32_ymm(_mm512_castsi512_si256(sum32));
                    let dot_ib1 = hadd_i32_ymm(_mm512_extracti64x4_epi64::<1>(sum32));
                    isum += ls_arr[b * 8 + ib] * dot_ib;
                    isum += ls_arr[b * 8 + ib + 1] * dot_ib1;
                }
                sumf += d_arr[b] * q8.d[b] * isum as f32;
            }
            out[r] = sumf;
        }
    }
}
