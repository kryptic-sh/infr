//! IQ4_NL, MXFP4 and NVFP4 batch kernels.

use super::*;

// What the kernels below load at once fits the pieces they cut it from, as far as the block
// layout decides their lengths (the load helpers only `debug_assert!` it).
const _: () = assert!(IQ4NL_BYTES - 2 >= 16);
const _: () = assert!(IQ4NL_QK >= 32);
const _: () = assert!(MXFP4_BYTES > 16);
const _: () = assert!(MXFP4_QK >= 32);
const _: () = assert!(NVFP4_BYTES - 4 >= 32);
const _: () = assert!(NVFP4_QK >= 64);
const _: () = assert!(KVALUES_IQ4NL.len() >= 16);
const _: () = assert!(KVALUES_MXFP4.len() >= 16);

/// Batched IQ4_NL dot at native 32-block granularity. IQ4_NL is the FLAT cousin of IQ4_XS: the same
/// signed 16-entry `KVALUES_IQ4NL` codebook, but ONE f16 scale `d` per 32-weight block and NO
/// super-block / per-sub-block `(ls−32)` scales (pure codebook, no affine offset). So it wires
/// IQ4_XS's codebook signed-dot into [`vec_dot_q4_0_32_batch`]'s 32-block shape (block stride 18:
/// `[f16 d][u8 qs[16]]`, `Q8x32` activation). Per block `Σy·x = d·as·Σ(KV[code_i]·qa_i)`, where the
/// codebook weight is signed i8 and the activation is int8 → Q8_0's `abs(w)`/`sign(w)·a` maddubs
/// trick. No `bsum` term (no offset). Dispatches vnni → avx2 → scalar.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq4nl_32_batch<const CAPPED: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % IQ4NL_QK,
        0,
        "vec_dot_iq4nl_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses the VNNI tier (AVX-512BW, AVX-512 VNNI and AVX-512VL). The
            // kernel runs `assert_q8x32_batch_bounds` before its first load, so the row, every
            // activation and `out` are long enough; the load widths rest on the assertions on
            // `IQ4NL_BYTES`, `IQ4NL_QK` and the codebook at the top of this file.
            return unsafe { vec_dot_iq4nl_32_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the first arm.
            return unsafe { vec_dot_iq4nl_32_batch_avxvnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the first arm.
            return unsafe { vec_dot_iq4nl_32_batch_avx2(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_iq4nl_32_batch(row, q8s, in_f, out) };
    }
    vec_dot_iq4nl_32_batch_scalar(row, q8s, in_f, out);
}

/// Expand one weight row's IQ4_NL codebook values into a flat `[nb*32]` SIGNED-i8 buffer ONCE per
/// row (mirrors `q4_0_expand_codes`, but the nibble is a `pshufb` lookup into `KVALUES_IQ4NL`
/// rather than the raw 0..15 code — the same expansion IQ4_XS's batch kernel does). Block stride 18,
/// `qs` at byte 2; `flat[b*32 + j]` = weight j of block b (j 0..15 = lo nibbles, 16..31 = hi).
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: each block of `row` is cut with checked
/// slicing and the output is allocated here for `nb` blocks; the widths of the loads and stores
/// inside them rest on the assertions on `IQ4NL_BYTES`, `IQ4NL_QK` and the codebook at the top of
/// this file.
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn iq4nl_expand_codes(row: &[u8], nb: usize, bpr: usize) -> (Vec<i8>, Vec<f32>) {
    use std::arch::x86_64::*;
    let mut flat = vec![0i8; nb * IQ4NL_QK];
    let mut d_arr = vec![0f32; nb];
    let mask_0f = _mm256_set1_epi8(0x0F_u8 as i8);
    // SAFETY: Every load and store is in bounds for the reasons this fn's # Safety gives. The CPU
    // features the calls need are among this fn's.
    unsafe {
        let table = _mm256_broadcastsi128_si256(load128(&KVALUES_IQ4NL, 0));
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            d_arr[b] = rdf16(&blk[IQ4NL_D..IQ4NL_D + 2]);
            let qs = &blk[2..IQ4NL_BYTES];
            // 16 code bytes → xmm; nibbles → 32 codes ([lo16 | hi16]); pshufb → 32 signed weights.
            let codes16 = load128(qs, 0);
            let lo =
                _mm256_castsi128_si256(_mm_and_si128(codes16, _mm256_castsi256_si128(mask_0f)));
            let hi = _mm256_castsi128_si256(_mm_and_si128(
                _mm_srli_epi16(codes16, 4),
                _mm256_castsi256_si128(mask_0f),
            ));
            let codes = _mm256_inserti128_si256::<1>(lo, _mm256_castsi256_si128(hi));
            let w = _mm256_shuffle_epi8(table, codes);
            _mm256_storeu_si256(flat[b * IQ4NL_QK..].as_mut_ptr() as *mut __m256i, w);
        }
    }
    (flat, d_arr)
}

/// AVX2 kernel for `vec_dot_iq4nl_32_batch`: signed codebook weights pre-expanded once (see
/// [`iq4nl_expand_codes`]), then per (row, block) the Q8_0 abs/sign maddubs dot (|w| unsigned ×
/// sign(w)·a signed → maddubs; pair sums ≤ 2·127·127 < 2^15). Integer dot is order-free and the
/// per-block f32 accumulation `d·as·iprod` and order match the scalar oracle → bit-identical.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: `assert_q8x32_batch_bounds` runs before
/// the first load and bounds the row, every activation and `out`; the decoded codes are allocated
/// for this call's blocks. The load widths rest on the assertions on `IQ4NL_BYTES`, `IQ4NL_QK` and
/// the codebook at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_iq4nl_32_batch_avx2(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / IQ4NL_QK;
    let bpr = IQ4NL_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_iq4nl_32_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(IQ4NL_QK),
        false,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and the CPU
    // features it lists include those the decode needs.
    unsafe {
        let (w_flat, d_arr) = iq4nl_expand_codes(row, nb, bpr);
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                let w = load256(&w_flat, b * IQ4NL_QK);
                let a = load256(&q8.qs, b * IQ4NL_QK);
                let w_abs = _mm256_abs_epi8(w);
                let a_signed = _mm256_sign_epi8(a, w);
                let prod = _mm256_maddubs_epi16(w_abs, a_signed);
                let sum32 = _mm256_madd_epi16(prod, ones);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * iprod as f32;
            }
            out[r] = sumf;
        }
    }
}

/// 256-bit AVX-VNNI kernel for `vec_dot_iq4nl_32_batch`: uses `dpbusd(abs(a), sign(w, a))` so `a`
/// may hit `i8::MIN` (`abs(a) = 128u8` is exact and `sign(w, a) = -w` never wraps because every
/// `KVALUES_IQ4NL` entry satisfies `|w| <= 127`).
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: `assert_q8x32_batch_bounds`
/// runs before the first load and bounds the row, every activation and `out`; the decoded codes
/// are allocated for this call's blocks. The load widths rest on the assertions on `IQ4NL_BYTES`,
/// `IQ4NL_QK` and the codebook at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_iq4nl_32_batch_avxvnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / IQ4NL_QK;
    let bpr = IQ4NL_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_iq4nl_32_batch_avxvnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(IQ4NL_QK),
        false,
        out,
    );
    let zero = _mm256_setzero_si256();
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and the CPU
    // features it lists include those the decode needs.
    unsafe {
        let (w_flat, d_arr) = iq4nl_expand_codes(row, nb, bpr);
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                let w = load256(&w_flat, b * IQ4NL_QK);
                let a = load256(&q8.qs, b * IQ4NL_QK);
                let a_abs = _mm256_abs_epi8(a);
                let w_signed = _mm256_sign_epi8(w, a);
                let sum32 = _mm256_dpbusd_avx_epi32(zero, a_abs, w_signed);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * iprod as f32;
            }
            out[r] = sumf;
        }
    }
}

/// AVX512-VNNI kernel for `vec_dot_iq4nl_32_batch`: two blocks per zmm, `dpbusd` in place of the
/// maddubs+madd pair. `dpbusd` is unsigned×signed, so the Q8_0 abs/sign transform is applied per
/// (block, token) — `|w|` unsigned, `sign(w)·a` signed — at ymm granularity (no `_mm512_sign_epi8`),
/// then repacked to zmm (as IQ4_XS's avx512 path does). The two per-block f32 adds stay SEPARATE and
/// in scalar order → bit-identical to the scalar oracle. Mirrors [`vec_dot_q4_0_32_batch_vnni`].
///
/// # Safety
/// The CPU must have AVX-512BW, AVX-512 VNNI and AVX-512VL. No length is the caller's duty:
/// `assert_q8x32_batch_bounds` runs before the first load and bounds the row, every activation and
/// `out`; the decoded codes are allocated for this call's blocks. The load widths rest on the
/// assertions on `IQ4NL_BYTES`, `IQ4NL_QK` and the codebook at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_iq4nl_32_batch_vnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / IQ4NL_QK;
    let bpr = IQ4NL_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_iq4nl_32_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(IQ4NL_QK),
        false,
        out,
    );
    let pairs = nb / 2;
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and the CPU
    // features it lists include those the decode needs.
    unsafe {
        let (w_flat, d_arr) = iq4nl_expand_codes(row, nb, bpr);
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for k in 0..pairs {
                let (b0, b1) = (2 * k, 2 * k + 1);
                let w_z = load512(&w_flat, b0 * IQ4NL_QK);
                let a_z = load512(&q8.qs, b0 * IQ4NL_QK);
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
                let sum32_z = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wabs_z, as_z);
                let lo_ymm = _mm512_castsi512_si256(sum32_z);
                let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
                let iprod0 = hadd_i32_ymm(lo_ymm);
                let iprod1 = hadd_i32_ymm(hi_ymm);
                sumf += d_arr[b0] * q8.d[b0] * iprod0 as f32;
                sumf += d_arr[b1] * q8.d[b1] * iprod1 as f32;
            }
            if nb % 2 == 1 {
                let b = nb - 1;
                let w = load256(&w_flat, b * IQ4NL_QK);
                let a = load256(&q8.qs, b * IQ4NL_QK);
                let w_abs = _mm256_abs_epi8(w);
                let a_signed = _mm256_sign_epi8(a, w);
                let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w_abs, a_signed);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * iprod as f32;
            }
            out[r] = sumf;
        }
    }
}

/// Scalar oracle for `vec_dot_iq4nl_32_batch` (also the non-x86 path). Signed codebook weight
/// `KV[code]` × int8 activation, summed to an exact i32 `iprod` per 32-block, then ONE f32 multiply
/// `d·as·iprod` per block (no offset/min term).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_iq4nl_32_batch_scalar(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / IQ4NL_QK;
    let bpr = IQ4NL_BYTES; // f16 d (2B) + 16 × packed-nibble qs
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + IQ4NL_D..b * bpr + IQ4NL_D + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let qs = &blk[2..IQ4NL_BYTES];
            let q8b = &q8.qs[b * IQ4NL_QK..b * IQ4NL_QK + IQ4NL_QK];
            let mut iprod = 0i32;
            for j in 0..16 {
                // low nibble → element j (0..15); high nibble → element j+16 (16..31).
                let w_lo = KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as i32;
                let w_hi = KVALUES_IQ4NL[(qs[j] >> 4) as usize] as i32;
                iprod += w_lo * q8b[j] as i32 + w_hi * q8b[j + 16] as i32;
            }
            sumf += d_arr[b] * q8.d[b] * iprod as f32;
        }
        out[r] = sumf;
    }
}

/// Batched MXFP4 dot at native 32-block granularity. MXFP4 is structurally identical to IQ4_NL (the
/// FLAT 32-weight-block codebook shape) with exactly two changes: (a) the block is 17 bytes —
/// `[u8 e]` (1-byte E8M0 exponent scale) + `[u8 qs[16]]` — instead of IQ4_NL's 18-byte `[f16 d]` +
/// `qs`, so the per-block scale is `d = 2^(e−128)` decoded by [`e8m0_to_fp32_half`] rather than an
/// f16 read; and (b) the codebook is [`KVALUES_MXFP4`] (E2M1 integer values), not `KVALUES_IQ4NL`.
/// Everything else — the signed-i8 codebook × int8 activation reduction (`Q8x32`), the per-block
/// `d·as·Σ(KV[code_i]·qa_i)` form, and the accumulation order — matches IQ4_NL. Dispatches vnni →
/// avx2 → scalar.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_mxfp4_32_batch<const CAPPED: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % MXFP4_QK,
        0,
        "vec_dot_mxfp4_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses the VNNI tier (AVX-512BW, AVX-512 VNNI and AVX-512VL). The
            // kernel runs `assert_q8x32_batch_bounds` before its first load, so the row, every
            // activation and `out` are long enough; the load widths rest on the assertions on
            // `MXFP4_BYTES`, `MXFP4_QK` and the codebook at the top of this file.
            return unsafe { vec_dot_mxfp4_32_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the first arm.
            return unsafe { vec_dot_mxfp4_32_batch_avxvnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the first arm.
            return unsafe { vec_dot_mxfp4_32_batch_avx2(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_mxfp4_32_batch(row, q8s, in_f, out) };
    }
    vec_dot_mxfp4_32_batch_scalar(row, q8s, in_f, out);
}

/// Expand one MXFP4 weight row's codebook values into a flat `[nb*32]` SIGNED-i8 buffer ONCE per row
/// (mirror of [`iq4nl_expand_codes`]; the two differences are the 17-byte block stride with the
/// E8M0 scale byte at offset 0, and the [`KVALUES_MXFP4`] pshufb table). `qs` at byte 1;
/// `flat[b*32 + j]` = weight j of block b (j 0..15 = lo nibbles, 16..31 = hi).
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: each block of `row` is cut with checked
/// slicing and the output is allocated here for `nb` blocks; the widths of the loads and stores
/// inside them rest on the assertions on `MXFP4_BYTES`, `MXFP4_QK` and the codebook at the top of
/// this file.
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn mxfp4_expand_codes(row: &[u8], nb: usize, bpr: usize) -> (Vec<i8>, Vec<f32>) {
    use std::arch::x86_64::*;
    let mut flat = vec![0i8; nb * MXFP4_QK];
    let mut d_arr = vec![0f32; nb];
    let mask_0f = _mm256_set1_epi8(0x0F_u8 as i8);
    // SAFETY: Every load and store is in bounds for the reasons this fn's # Safety gives. The CPU
    // features the calls need are among this fn's.
    unsafe {
        let table = _mm256_broadcastsi128_si256(load128(&KVALUES_MXFP4, 0));
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            d_arr[b] = e8m0_to_fp32_half(blk[MXFP4_D]);
            let qs = &blk[1..MXFP4_BYTES];
            // 16 code bytes → xmm; nibbles → 32 codes ([lo16 | hi16]); pshufb → 32 signed weights.
            let codes16 = load128(qs, 0);
            let lo =
                _mm256_castsi128_si256(_mm_and_si128(codes16, _mm256_castsi256_si128(mask_0f)));
            let hi = _mm256_castsi128_si256(_mm_and_si128(
                _mm_srli_epi16(codes16, 4),
                _mm256_castsi256_si128(mask_0f),
            ));
            let codes = _mm256_inserti128_si256::<1>(lo, _mm256_castsi256_si128(hi));
            let w = _mm256_shuffle_epi8(table, codes);
            _mm256_storeu_si256(flat[b * MXFP4_QK..].as_mut_ptr() as *mut __m256i, w);
        }
    }
    (flat, d_arr)
}

/// AVX2 kernel for `vec_dot_mxfp4_32_batch` (clone of [`vec_dot_iq4nl_32_batch_avx2`]; block stride
/// 17, [`mxfp4_expand_codes`] for the codebook + E8M0 scale). Same Q8_0 abs/sign maddubs dot and
/// per-block `d·as·iprod` accumulation → bit-identical to the scalar oracle.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: `assert_q8x32_batch_bounds` runs before
/// the first load and bounds the row, every activation and `out`; the decoded codes are allocated
/// for this call's blocks. The load widths rest on the assertions on `MXFP4_BYTES`, `MXFP4_QK` and
/// the codebook at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_mxfp4_32_batch_avx2(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / MXFP4_QK;
    let bpr = MXFP4_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_mxfp4_32_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(MXFP4_QK),
        false,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and the CPU
    // features it lists include those the decode needs.
    unsafe {
        let (w_flat, d_arr) = mxfp4_expand_codes(row, nb, bpr);
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                let w = load256(&w_flat, b * MXFP4_QK);
                let a = load256(&q8.qs, b * MXFP4_QK);
                let w_abs = _mm256_abs_epi8(w);
                let a_signed = _mm256_sign_epi8(a, w);
                let prod = _mm256_maddubs_epi16(w_abs, a_signed);
                let sum32 = _mm256_madd_epi16(prod, ones);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * iprod as f32;
            }
            out[r] = sumf;
        }
    }
}

/// 256-bit AVX-VNNI kernel for `vec_dot_mxfp4_32_batch`: uses `dpbusd(abs(a), sign(w, a))` so `a`
/// may hit `i8::MIN` (`abs(a) = 128u8` is exact and `sign(w, a) = -w` never wraps because every
/// `KVALUES_MXFP4` entry satisfies `|w| <= 12`).
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: `assert_q8x32_batch_bounds`
/// runs before the first load and bounds the row, every activation and `out`; the decoded codes
/// are allocated for this call's blocks. The load widths rest on the assertions on `MXFP4_BYTES`,
/// `MXFP4_QK` and the codebook at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_mxfp4_32_batch_avxvnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / MXFP4_QK;
    let bpr = MXFP4_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_mxfp4_32_batch_avxvnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(MXFP4_QK),
        false,
        out,
    );
    let zero = _mm256_setzero_si256();
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and the CPU
    // features it lists include those the decode needs.
    unsafe {
        let (w_flat, d_arr) = mxfp4_expand_codes(row, nb, bpr);
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                let w = load256(&w_flat, b * MXFP4_QK);
                let a = load256(&q8.qs, b * MXFP4_QK);
                let a_abs = _mm256_abs_epi8(a);
                let w_signed = _mm256_sign_epi8(w, a);
                let sum32 = _mm256_dpbusd_avx_epi32(zero, a_abs, w_signed);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * iprod as f32;
            }
            out[r] = sumf;
        }
    }
}

/// AVX512-VNNI kernel for `vec_dot_mxfp4_32_batch` (clone of [`vec_dot_iq4nl_32_batch_vnni`]; block
/// stride 17, [`mxfp4_expand_codes`] for the codebook + E8M0 scale). Two blocks per zmm via
/// `dpbusd`; the two per-block f32 adds stay SEPARATE and in scalar order → bit-identical.
///
/// # Safety
/// The CPU must have AVX-512BW, AVX-512 VNNI and AVX-512VL. No length is the caller's duty:
/// `assert_q8x32_batch_bounds` runs before the first load and bounds the row, every activation and
/// `out`; the decoded codes are allocated for this call's blocks. The load widths rest on the
/// assertions on `MXFP4_BYTES`, `MXFP4_QK` and the codebook at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_mxfp4_32_batch_vnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / MXFP4_QK;
    let bpr = MXFP4_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_mxfp4_32_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(MXFP4_QK),
        false,
        out,
    );
    let pairs = nb / 2;
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and the CPU
    // features it lists include those the decode needs.
    unsafe {
        let (w_flat, d_arr) = mxfp4_expand_codes(row, nb, bpr);
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for k in 0..pairs {
                let (b0, b1) = (2 * k, 2 * k + 1);
                let w_z = load512(&w_flat, b0 * MXFP4_QK);
                let a_z = load512(&q8.qs, b0 * MXFP4_QK);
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
                let sum32_z = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wabs_z, as_z);
                let lo_ymm = _mm512_castsi512_si256(sum32_z);
                let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
                let iprod0 = hadd_i32_ymm(lo_ymm);
                let iprod1 = hadd_i32_ymm(hi_ymm);
                sumf += d_arr[b0] * q8.d[b0] * iprod0 as f32;
                sumf += d_arr[b1] * q8.d[b1] * iprod1 as f32;
            }
            if nb % 2 == 1 {
                let b = nb - 1;
                let w = load256(&w_flat, b * MXFP4_QK);
                let a = load256(&q8.qs, b * MXFP4_QK);
                let w_abs = _mm256_abs_epi8(w);
                let a_signed = _mm256_sign_epi8(a, w);
                let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w_abs, a_signed);
                let iprod = hadd_i32_ymm(sum32);
                sumf += d_arr[b] * q8.d[b] * iprod as f32;
            }
            out[r] = sumf;
        }
    }
}

/// Scalar oracle for `vec_dot_mxfp4_32_batch` (also the non-x86 path). Clone of
/// [`vec_dot_iq4nl_32_batch_scalar`] with the 17-byte block (E8M0 scale byte at offset 0, `qs` at
/// offset 1) and the [`KVALUES_MXFP4`] codebook. Signed codebook weight × int8 activation → exact
/// i32 `iprod` per 32-block, then ONE f32 multiply `d·as·iprod` per block (no offset/min term).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_mxfp4_32_batch_scalar(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / MXFP4_QK;
    let bpr = MXFP4_BYTES; // E8M0 e (1B) + 16 × packed-nibble qs
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = e8m0_to_fp32_half(row[b * bpr + MXFP4_D]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let qs = &blk[1..MXFP4_BYTES];
            let q8b = &q8.qs[b * MXFP4_QK..b * MXFP4_QK + MXFP4_QK];
            let mut iprod = 0i32;
            for j in 0..16 {
                // low nibble → element j (0..15); high nibble → element j+16 (16..31).
                let w_lo = KVALUES_MXFP4[(qs[j] & 0x0F) as usize] as i32;
                let w_hi = KVALUES_MXFP4[(qs[j] >> 4) as usize] as i32;
                iprod += w_lo * q8b[j] as i32 + w_hi * q8b[j + 16] as i32;
            }
            sumf += d_arr[b] * q8.d[b] * iprod as f32;
        }
        out[r] = sumf;
    }
}

/// Batched NVFP4 dot at native 64-block granularity. NVFP4 shares the [`KVALUES_MXFP4`] E2M1
/// codebook with MXFP4 but replaces MXFP4's single per-32-block E8M0 scale with FOUR per-16-element
/// sub-block UE4M3 scales (the same per-sub-block-scale structure IQ4_XS has). Block = 36 bytes,
/// 64 weights: `[u8 scales[4]]` (one UE4M3 per 16-elem sub-block, decoded by [`ue4m3_to_fp32`]) +
/// `[u8 qs[32]]`. For sub-block `s` the 8 code bytes are `qs[s*8..s*8+8]`; low nibble → element
/// `s*16 + j` (j 0..7), high nibble → element `s*16 + j + 8`.
///
/// The `Q8x32` activation is 32-element, so a 64-weight block `b` maps to TWO consecutive activation
/// sub-blocks `t = 2b` and `t = 2b+1`, and EACH `Q8x32` block spans TWO NVFP4 sub-blocks (16+16)
/// with DIFFERENT weight scales but the SAME activation scale `q8.d[t]`. Per NVFP4 sub-block `s`
/// (16 elems), with `t = 2b + s/2`: `Σ (KV[code]·d_s)·a = d_s · q8.d[t] · Σ(KV[code]·qa)` — a
/// 16-element signed int dot, one f32 multiply, summed over the 4 sub-blocks (no offset/min term).
/// `in_f` must be a multiple of 64. Dispatches vnni → avx2 → scalar.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_nvfp4_batch<const CAPPED: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    // NVFP4 is a 64-weight block (two 32-elem activation sub-blocks): `nb = in_f / 64`.
    debug_assert_eq!(
        in_f % NVFP4_QK,
        0,
        "vec_dot_nvfp4_batch: in_f must be a multiple of 64"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses the VNNI tier (AVX-512BW, AVX-512 VNNI and AVX-512VL). The
            // kernel runs `assert_q8x32_batch_bounds` before its first load, so the row, every
            // activation and `out` are long enough; the load widths rest on the assertions on
            // `NVFP4_BYTES`, `NVFP4_QK` and the codebook at the top of this file.
            return unsafe { vec_dot_nvfp4_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the first arm.
            return unsafe { vec_dot_nvfp4_batch_avxvnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the first arm.
            return unsafe { vec_dot_nvfp4_batch_avx2(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_nvfp4_batch(row, q8s, in_f, out) };
    }
    vec_dot_nvfp4_batch_scalar(row, q8s, in_f, out);
}

/// Expand one NVFP4 weight row's codebook values into a flat `[nb*64]` SIGNED-i8 buffer ONCE per row
/// (per NVFP4 sub-block `s`: 8 code bytes → 16 signed weights, lo nibbles → the sub-block's first 8
/// elements, hi nibbles → its last 8, via [`KVALUES_MXFP4`] pshufb) and decode the four per-sub-block
/// UE4M3 scales into `d_arr[b*4 + s]`. `flat[b*64 + s*16 + k]` = element `k` of sub-block `s` of
/// block `b`, so it aligns 1:1 with `Q8x32::qs` (element `b*64 + s*16 + k` lives at `q8.qs` index
/// `(2b + s/2)*32 + (s%2)*16 + k` = `b*64 + s*16 + k`).
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: each block of `row` is cut with checked
/// slicing and the output is allocated here for `nb` blocks; the widths of the loads and stores
/// inside them rest on the assertions on `NVFP4_BYTES`, `NVFP4_QK` and the codebook at the top of
/// this file.
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn nvfp4_expand_codes(row: &[u8], nb: usize, bpr: usize) -> (Vec<i8>, Vec<f32>) {
    use std::arch::x86_64::*;
    let mut flat = vec![0i8; nb * NVFP4_QK];
    let mut d_arr = vec![0f32; nb * 4];
    let mask_0f = _mm_set1_epi8(0x0F_u8 as i8);
    // SAFETY: Every load and store is in bounds for the reasons this fn's # Safety gives. The CPU
    // features the calls need are among this fn's.
    unsafe {
        let table = load128(&KVALUES_MXFP4, 0);
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            for s in 0..4usize {
                d_arr[b * 4 + s] = ue4m3_to_fp32(blk[NVFP4_D + s]);
            }
            let qs = &blk[4..NVFP4_BYTES];
            for s in 0..4usize {
                // 8 code bytes → xmm low 8 bytes; nibbles → 16 codes ([lo8 | hi8]); pshufb → 16 weights.
                let c8 = _mm_loadl_epi64(qs[s * 8..].as_ptr() as *const __m128i);
                let lo = _mm_and_si128(c8, mask_0f);
                let hi = _mm_and_si128(_mm_srli_epi16(c8, 4), mask_0f);
                let codes = _mm_or_si128(lo, _mm_slli_si128(hi, 8));
                let w = _mm_shuffle_epi8(table, codes);
                _mm_storeu_si128(
                    flat[b * NVFP4_QK + s * 16..].as_mut_ptr() as *mut __m128i,
                    w,
                );
            }
        }
    }
    (flat, d_arr)
}

/// AVX2 kernel for `vec_dot_nvfp4_batch`: codes pre-expanded once (see [`nvfp4_expand_codes`]), then
/// one 32-element `maddubs` per (row, `Q8x32` sub-block `t`). The two NVFP4 sub-blocks packed in that
/// 32-block share the activation scale but carry different weight scales, so the `madd` output's low
/// 4 i32 lanes (elements 0..15) and high 4 (16..31) are reduced SEPARATELY into the two per-sub-block
/// `iprod`s. Bit-identical to the scalar oracle (integer dot exact; per-sub-block f32 adds in scalar
/// order 0,1,2,3).
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: `assert_q8x32_batch_bounds` runs before
/// the first load and bounds the row, every activation and `out`; the decoded codes are allocated
/// for this call's blocks. The load widths rest on the assertions on `NVFP4_BYTES`, `NVFP4_QK` and
/// the codebook at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_nvfp4_batch_avx2(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / NVFP4_QK;
    let bpr = NVFP4_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_nvfp4_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(NVFP4_QK),
        false,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and the CPU
    // features it lists include those the decode needs.
    unsafe {
        let (w_flat, d_arr) = nvfp4_expand_codes(row, nb, bpr);
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                for u in 0..2usize {
                    let t = 2 * b + u; // Q8x32 activation sub-block
                    let s0 = 2 * u; // NVFP4 sub-blocks s0 (elems 0..15) and s0+1 (16..31) of this 32-block
                    let w = load256(&w_flat, b * NVFP4_QK + s0 * 16);
                    let a = load256(&q8.qs, t * 32);
                    let w_abs = _mm256_abs_epi8(w);
                    let a_signed = _mm256_sign_epi8(a, w);
                    let prod = _mm256_maddubs_epi16(w_abs, a_signed);
                    let sum32 = _mm256_madd_epi16(prod, ones);
                    let iprod0 = hadd_i32_xmm(_mm256_castsi256_si128(sum32));
                    let iprod1 = hadd_i32_xmm(_mm256_extracti128_si256::<1>(sum32));
                    sumf += d_arr[b * 4 + s0] * q8.d[t] * iprod0 as f32;
                    sumf += d_arr[b * 4 + s0 + 1] * q8.d[t] * iprod1 as f32;
                }
            }
            out[r] = sumf;
        }
    }
}

/// 256-bit AVX-VNNI kernel for `vec_dot_nvfp4_batch`: processes two 16-element NVFP4 sub-blocks
/// per 256-bit `dpbusd(abs(a), sign(w, a))`, reducing the low and high 128-bit halves separately
/// into `iprod0`/`iprod1`. Exact even when `a` hits `i8::MIN` because `|w| <= 12`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: `assert_q8x32_batch_bounds`
/// runs before the first load and bounds the row, every activation and `out`; the decoded codes
/// are allocated for this call's blocks. The load widths rest on the assertions on `NVFP4_BYTES`,
/// `NVFP4_QK` and the codebook at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_nvfp4_batch_avxvnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / NVFP4_QK;
    let bpr = NVFP4_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_nvfp4_batch_avxvnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(NVFP4_QK),
        false,
        out,
    );
    let zero = _mm256_setzero_si256();
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and the CPU
    // features it lists include those the decode needs.
    unsafe {
        let (w_flat, d_arr) = nvfp4_expand_codes(row, nb, bpr);
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                for u in 0..2usize {
                    let t = 2 * b + u;
                    let s0 = 2 * u;
                    let w = load256(&w_flat, b * NVFP4_QK + s0 * 16);
                    let a = load256(&q8.qs, t * 32);
                    let a_abs = _mm256_abs_epi8(a);
                    let w_signed = _mm256_sign_epi8(w, a);
                    let sum32 = _mm256_dpbusd_avx_epi32(zero, a_abs, w_signed);
                    let iprod0 = hadd_i32_xmm(_mm256_castsi256_si128(sum32));
                    let iprod1 = hadd_i32_xmm(_mm256_extracti128_si256::<1>(sum32));
                    sumf += d_arr[b * 4 + s0] * q8.d[t] * iprod0 as f32;
                    sumf += d_arr[b * 4 + s0 + 1] * q8.d[t] * iprod1 as f32;
                }
            }
            out[r] = sumf;
        }
    }
}

/// AVX512-VNNI kernel for `vec_dot_nvfp4_batch`: one 128-bit `dpbusd` per 16-element NVFP4 sub-block
/// (the scale granularity), reducing its 4 i32 lanes to `iprod_s`. Adapts MXFP4's VNNI dot to the
/// per-sub-block scale layout. Bit-identical to the scalar oracle (integer dot exact; per-sub-block
/// f32 adds in scalar order 0,1,2,3).
///
/// # Safety
/// The CPU must have AVX-512BW, AVX-512 VNNI and AVX-512VL. No length is the caller's duty:
/// `assert_q8x32_batch_bounds` runs before the first load and bounds the row, every activation and
/// `out`; the decoded codes are allocated for this call's blocks. The load widths rest on the
/// assertions on `NVFP4_BYTES`, `NVFP4_QK` and the codebook at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_nvfp4_batch_vnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / NVFP4_QK;
    let bpr = NVFP4_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_nvfp4_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(NVFP4_QK),
        false,
        out,
    );
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and the CPU
    // features it lists include those the decode needs.
    unsafe {
        let (w_flat, d_arr) = nvfp4_expand_codes(row, nb, bpr);
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            for b in 0..nb {
                for s in 0..4usize {
                    let t = 2 * b + s / 2;
                    let w = load128(&w_flat, b * NVFP4_QK + s * 16);
                    let a = load128(&q8.qs, t * 32 + (s % 2) * 16);
                    let w_abs = _mm_abs_epi8(w);
                    let a_signed = _mm_sign_epi8(a, w);
                    let sum32 = _mm_dpbusd_epi32(_mm_setzero_si128(), w_abs, a_signed);
                    let iprod = hadd_i32_xmm(sum32);
                    sumf += d_arr[b * 4 + s] * q8.d[t] * iprod as f32;
                }
            }
            out[r] = sumf;
        }
    }
}

/// Scalar oracle for `vec_dot_nvfp4_batch` (also the non-x86 path). Per 64-weight block: four 16-
/// element sub-blocks, each `d_s · q8.d[t] · iprod_s` with `t = 2b + s/2`, `iprod_s = Σ KV[code]·qa`
/// (signed codebook weight × int8 activation). No offset/min term.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_nvfp4_batch_scalar(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / NVFP4_QK;
    let bpr = NVFP4_BYTES; // 4 × UE4M3 sub-block scale + 32 × packed-nibble qs
    let mut d_arr = vec![0f32; nb * 4];
    for b in 0..nb {
        for s in 0..4usize {
            d_arr[b * 4 + s] = ue4m3_to_fp32(row[b * bpr + NVFP4_D + s]);
        }
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let qs = &row[b * bpr + 4..b * bpr + NVFP4_BYTES];
            for s in 0..4usize {
                let t = 2 * b + s / 2; // Q8x32 activation sub-block
                let qa = &q8.qs[t * 32 + (s % 2) * 16..t * 32 + (s % 2) * 16 + 16];
                let code = &qs[s * 8..s * 8 + 8];
                let mut iprod = 0i32;
                for j in 0..8usize {
                    // low nibble → element j (0..7); high nibble → element j+8 (8..15).
                    let w_lo = KVALUES_MXFP4[(code[j] & 0x0F) as usize] as i32;
                    let w_hi = KVALUES_MXFP4[(code[j] >> 4) as usize] as i32;
                    iprod += w_lo * qa[j] as i32 + w_hi * qa[j + 8] as i32;
                }
                sumf += d_arr[b * 4 + s] * q8.d[t] * iprod as f32;
            }
        }
        out[r] = sumf;
    }
}
