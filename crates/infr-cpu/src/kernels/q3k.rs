//! Q3_K dot kernels: one-row and batch variants at every SIMD tier.

use super::*;

// What the kernels below load at once fits the pieces they cut it from, as far as the block
// layout decides their lengths (the load helpers only `debug_assert!` it).
const _: () = assert!(Q3K_QK >= 256);

/// Decode Q3_K's 16 packed 6-bit sub-block scales into signed `(sc6 − 32)` values, indexed by the
/// natural sub-block counter `is` (matching `dequant_block(DType::Q3K)`'s `sc6(is)`). The 12 scale
/// bytes encode 16 × 6-bit fields via llama.cpp's aux bit-shuffle — this is NOT a plain field read;
/// the shuffle is ported EXACTLY from `dequant_block`'s Q3_K case (`ggml-quants.c`).
#[inline]
pub(super) fn q3k_scales(scales_raw: &[u8]) -> [i16; 16] {
    let mut aux = [0u32; 4];
    aux[0] = u32::from_le_bytes(
        scales_raw[0..4]
            .try_into()
            .expect("the slice has the array's length"),
    );
    aux[1] = u32::from_le_bytes(
        scales_raw[4..8]
            .try_into()
            .expect("the slice has the array's length"),
    );
    aux[2] = u32::from_le_bytes(
        scales_raw[8..12]
            .try_into()
            .expect("the slice has the array's length"),
    );
    let kmask1: u32 = 0x0303_0303;
    let kmask2: u32 = 0x0f0f_0f0f;
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    let mut sc = [0i16; 16];
    for (i, s) in sc.iter_mut().enumerate() {
        *s = (((aux[i / 4] >> ((i % 4) * 8)) & 0xFF) as u8 as i8) as i16 - 32;
    }
    sc
}

/// `Σ weight·x` for one Q3_K row (110 bytes / 256 elems) against the Q8 activation. Structurally a
/// Q6_K sibling: weight value is `d·(sc6−32)·(q3−4)` over 16 sub-blocks of 16 — a per-16 SIGNED
/// scale `(sc6−32)` times a signed offset code `(q3−4)` — so it uses Q6_K's signed-scale × int8
/// reduction with the offset 32→4. The 3-bit code is 2 low bits from `qs` (traversed exactly like
/// Q2_K) plus 1 high bit from `hmask`. The `−4·bsum` correction reuses `q8.bsums16` (per-16 sums).
/// Dispatches avx512bw → avx2 → scalar.
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q3k<const CAPPED: bool>(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % Q3K_QK,
        0,
        "vec_dot_q3k: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW. Lengths are not this caller's duty: the kernel
            // loads only from range-checked sub-slices. The activation's widths rest on the `const`
            // assertions at the top of this file; the weight side's on literal bounds in the kernel
            // (`blk[0..32]`, `blk[32..96]`).
            return unsafe { vec_dot_q3k_avx512bw(row, q8, in_f) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the arm above.
            return unsafe { vec_dot_q3k_avxvnni(row, q8, in_f) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the arm above.
            return unsafe { vec_dot_q3k_avx2(row, q8, in_f) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q3k(row, q8, in_f) };
    }
    vec_dot_q3k_scalar(row, q8, in_f)
}

/// Scalar fallback for `vec_dot_q3k`; also used on non-x86 targets. Traverses the 16 per-16-element
/// sub-blocks in the EXACT order `dequant_block(DType::Q3K)` does (`n`×`shift`×`half`), assembling
/// each code `q3 = low2 | (high<<2)` from `qs`'s 2-bit field plus `hmask`'s bit-plane `m`. NOTE `m`
/// advances once per `_j` (8 planes total across the block, 4 per `n`) — NOT once per `n`. The
/// integer epilogue folds the signed `(sc6−32)` scale into `sc·(iprod − 4·bsum16)`, one f32 multiply
/// per super-block (order-free i32 sum — see `vec_dot_q6k_scalar`).
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q3k_scalar(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let nb = in_f / Q3K_QK;
    let mut sumf = 0f32;
    for b in 0..nb {
        let blk = &row[b * Q3K_BYTES..b * Q3K_BYTES + Q3K_BYTES];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sc = q3k_scales(&blk[96..Q3K_D]);
        let d = rdf16(&blk[Q3K_D..Q3K_D + 2]);
        let q8b = &q8.qs[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
        let mut isum = 0i32;
        let mut is = 0usize;
        let mut qoff = 0usize;
        let mut m = 1u8;
        for _n in 0..2 {
            let mut shift = 0u32;
            for _j in 0..4 {
                for half in 0..2 {
                    let qbyte = &qs[qoff + half * 16..qoff + half * 16 + 16];
                    let hbyte = &hmask[half * 16..half * 16 + 16];
                    let q8s = &q8b[is * 16..is * 16 + 16];
                    let mut iprod = 0i32;
                    for l in 0..16 {
                        let low2 = ((qbyte[l] >> shift) & 3) as i32;
                        let high = if hbyte[l] & m != 0 { 4 } else { 0 };
                        iprod += (low2 | high) * q8s[l] as i32;
                    }
                    isum += sc[is] as i32 * (iprod - 4 * q8.bsums16[b * 16 + is]);
                    is += 1;
                }
                shift += 2;
                m <<= 1;
            }
            qoff += 32;
        }
        sumf += d * q8.d[b] * isum as f32;
    }
    sumf
}

/// AVX2 kernel for `vec_dot_q3k`: one 32-byte `qs` chunk (per `n` half) serves all 4 shifts, same
/// running 16-bit-shift + mask trick as Q2_K. The extra Q3_K high bit comes from `hmask[0..32]`
/// (loaded once per super-block, byte layout aligns with the 32-byte `cur`): for shift-index `k`
/// the plane bit is `m = 1 << (n*4 + k)`, and `(hmask & m) != 0 → 4` is folded into the code via a
/// `cmpeq`/`andnot`. `maddubs(q3_u8, q8_i8) → madd(1)` then split the ymm into two 16-elem
/// sub-block dots. Signed `(sc6−32)` scale × `(iprod − 4·bsum16)` in the order-free i32 epilogue.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: every load is inside a range-checked
/// sub-slice (of the weight row, the activation's codes or a buffer built here) or a fixed array,
/// and the other fields are indexed with checks. The activation's widths rest on the `const`
/// assertions at the top of this file; the weight side's on literal bounds in the kernel
/// (`blk[0..32]`, `blk[32..96]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q3k_avx2(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / Q3K_QK;
    let mut sumf = 0f32;
    let mask_03 = _mm256_set1_epi8(0x03_u8 as i8);
    let four = _mm256_set1_epi8(4i8);
    let zero = _mm256_setzero_si256();
    let ones_i16 = _mm256_set1_epi16(1i16);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q3K_BYTES..b * Q3K_BYTES + Q3K_BYTES];
            let hmask = &blk[0..32];
            let qs = &blk[32..96];
            let sc = q3k_scales(&blk[96..Q3K_D]);
            let d = rdf16(&blk[Q3K_D..Q3K_D + 2]);
            let q8b = &q8.qs[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
            let hmask_ymm = load256(hmask, 0);
            let mut isum = 0i32;
            for n in 0..2usize {
                // 32 code bytes shared by the 4 shifts (sub-blocks 8n..8n+8).
                let mut cur = load256(qs, n * 32);
                for k in 0..4usize {
                    let m = 1u8 << (n * 4 + k);
                    // low 2 bits of the current shift; high bit selected from hmask plane m → value
                    // 4.
                    let low2 = _mm256_and_si256(cur, mask_03);
                    let hbit = _mm256_and_si256(hmask_ymm, _mm256_set1_epi8(m as i8));
                    let iszero = _mm256_cmpeq_epi8(hbit, zero);
                    let high4 = _mm256_andnot_si256(iszero, four);
                    let q3 = _mm256_or_si256(low2, high4); // codes 0..7
                    let q8v = load256(q8b, n * 128 + k * 32);
                    // maddubs: u8(0–7) × i8 → 16×i16 pair-sums (|pair| ≤ 2·7·127 = 1778, no
                    // overflow).
                    let prod = _mm256_maddubs_epi16(q3, q8v);
                    let sum32 = _mm256_madd_epi16(prod, ones_i16);
                    let iprod_lo = hadd_i32_xmm(_mm256_castsi256_si128(sum32));
                    let iprod_hi = hadd_i32_xmm(_mm256_extracti128_si256::<1>(sum32));
                    let is0 = 8 * n + 2 * k;
                    isum += sc[is0] as i32 * (iprod_lo - 4 * q8.bsums16[b * 16 + is0]);
                    isum += sc[is0 + 1] as i32 * (iprod_hi - 4 * q8.bsums16[b * 16 + is0 + 1]);
                    cur = _mm256_srli_epi16(cur, 2);
                }
            }
            sumf += d * q8.d[b] * isum as f32;
        }
    }
    sumf
}

/// 256-bit AVX-VNNI kernel for `vec_dot_q3k`: same 3-bit code unpack as [`vec_dot_q3k_avx2`],
/// replacing `maddubs`+`madd` with `_mm256_dpbusd_avx_epi32`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row or the activation's codes), and the other fields are
/// indexed with checks. The activation's widths rest on the `const` assertions at the top of this
/// file; the weight side's on literal bounds in the kernel (`blk[0..32]`, `blk[32..96]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q3k_avxvnni(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / Q3K_QK;
    let mut sumf = 0f32;
    let mask_03 = _mm256_set1_epi8(0x03_u8 as i8);
    let four = _mm256_set1_epi8(4i8);
    let zero = _mm256_setzero_si256();
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q3K_BYTES..b * Q3K_BYTES + Q3K_BYTES];
            let hmask = &blk[0..32];
            let qs = &blk[32..96];
            let sc = q3k_scales(&blk[96..Q3K_D]);
            let d = rdf16(&blk[Q3K_D..Q3K_D + 2]);
            let q8b = &q8.qs[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
            let hmask_ymm = load256(hmask, 0);
            let mut isum = 0i32;
            for n in 0..2usize {
                let mut cur = load256(qs, n * 32);
                for k in 0..4usize {
                    let m = 1u8 << (n * 4 + k);
                    let low2 = _mm256_and_si256(cur, mask_03);
                    let hbit = _mm256_and_si256(hmask_ymm, _mm256_set1_epi8(m as i8));
                    let iszero = _mm256_cmpeq_epi8(hbit, zero);
                    let high4 = _mm256_andnot_si256(iszero, four);
                    let q3 = _mm256_or_si256(low2, high4);
                    let q8v = load256(q8b, n * 128 + k * 32);
                    let sum32 = _mm256_dpbusd_avx_epi32(zero, q3, q8v);
                    let iprod_lo = hadd_i32_xmm(_mm256_castsi256_si128(sum32));
                    let iprod_hi = hadd_i32_xmm(_mm256_extracti128_si256::<1>(sum32));
                    let is0 = 8 * n + 2 * k;
                    isum += sc[is0] as i32 * (iprod_lo - 4 * q8.bsums16[b * 16 + is0]);
                    isum += sc[is0 + 1] as i32 * (iprod_hi - 4 * q8.bsums16[b * 16 + is0 + 1]);
                    cur = _mm256_srli_epi16(cur, 2);
                }
            }
            sumf += d * q8.d[b] * isum as f32;
        }
    }
    sumf
}

/// AVX-512BW kernel for `vec_dot_q3k`: both `n` halves' 32-byte `qs` chunks are contiguous (64 B),
/// so one zmm holds them. `hmask[0..32]` is broadcast into both 256-lanes; for shift-index `k` the
/// plane byte differs per half (`1<<k` for `n=0` lower lane, `1<<(4+k)` for `n=1` upper lane), built
/// as a zmm and tested with `_mm512_test_epi8_mask` → `maskz_mov` to fold the high bit (value 4).
/// The matching q8 bytes for the two halves are non-contiguous → 2 ymm loads + insert. One
/// `maddubs512 → madd512` covers 64 elements; the result splits into four 16-elem sub-block dots.
///
/// # Safety
/// The CPU must have AVX-512BW. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row, the activation's codes or a buffer built here) or a
/// fixed array, and the other fields are indexed with checks. The activation's widths rest on the
/// `const` assertions at the top of this file; the weight side's on literal bounds in the kernel
/// (`blk[0..32]`, `blk[32..96]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q3k_avx512bw(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / Q3K_QK;
    let mut sumf = 0f32;
    let mask_03 = _mm512_set1_epi8(0x03_u8 as i8);
    let four = _mm512_set1_epi8(4i8);
    let ones512 = _mm512_set1_epi16(1i16);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q3K_BYTES..b * Q3K_BYTES + Q3K_BYTES];
            let hmask = &blk[0..32];
            let qs = &blk[32..96];
            let sc = q3k_scales(&blk[96..Q3K_D]);
            let d = rdf16(&blk[Q3K_D..Q3K_D + 2]);
            let q8b = &q8.qs[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
            // qs[0..64] = both n halves contiguous → one zmm. hmask[0..32] broadcast to both lanes.
            let mut cur = load512(qs, 0);
            let hmask_ymm = load256(hmask, 0);
            let hmask_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(hmask_ymm), hmask_ymm);
            let mut isum = 0i32;
            for k in 0..4usize {
                // Plane byte per lane: n=0 → 1<<k (lower 256), n=1 → 1<<(4+k) (upper 256).
                let m_lo = _mm256_set1_epi8((1u8 << k) as i8);
                let m_hi = _mm256_set1_epi8((1u8 << (4 + k)) as i8);
                let m_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(m_lo), m_hi);
                let low2 = _mm512_and_si512(cur, mask_03);
                let hset = _mm512_test_epi8_mask(hmask_z, m_z); // bytes with the plane bit set
                let high4 = _mm512_maskz_mov_epi8(hset, four); // → 4 where set, else 0
                let q3 = _mm512_or_si512(low2, high4);
                // q8 for n=0 (lower 256) and n=1 (upper 256), 32 bytes each, non-contiguous.
                let q8_lo = load256(q8b, k * 32);
                let q8_hi = load256(q8b, 128 + k * 32);
                let q8_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q8_lo), q8_hi);
                let prod = _mm512_maddubs_epi16(q3, q8_z);
                let sum32 = _mm512_madd_epi16(prod, ones512);
                // Lower ymm = n=0 (sub-blocks 2k, 2k+1); upper ymm = n=1 (sub-blocks 8+2k, 8+2k+1).
                let lo_ymm = _mm512_castsi512_si256(sum32);
                let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32);
                let ip_n0_0 = hadd_i32_xmm(_mm256_castsi256_si128(lo_ymm));
                let ip_n0_1 = hadd_i32_xmm(_mm256_extracti128_si256::<1>(lo_ymm));
                let ip_n1_0 = hadd_i32_xmm(_mm256_castsi256_si128(hi_ymm));
                let ip_n1_1 = hadd_i32_xmm(_mm256_extracti128_si256::<1>(hi_ymm));
                let is0 = 2 * k; // n=0
                let is1 = 8 + 2 * k; // n=1
                isum += sc[is0] as i32 * (ip_n0_0 - 4 * q8.bsums16[b * 16 + is0]);
                isum += sc[is0 + 1] as i32 * (ip_n0_1 - 4 * q8.bsums16[b * 16 + is0 + 1]);
                isum += sc[is1] as i32 * (ip_n1_0 - 4 * q8.bsums16[b * 16 + is1]);
                isum += sc[is1 + 1] as i32 * (ip_n1_1 - 4 * q8.bsums16[b * 16 + is1 + 1]);
                cur = _mm512_srli_epi16(cur, 2);
            }
            sumf += d * q8.d[b] * isum as f32;
        }
    }
    sumf
}

/// Decode a Q3_K weight row ONCE for the batch kernels: 3-bit codes (`low2` from `qs` + `high` bit
/// from `hmask`) into natural element order (`q3_flat[b*256 + is*16 + l]`, mirroring `q8b`), plus
/// the per-16 signed `(sc6−32)` scale and the super-block `d`. Traversal (and the `m` bit-plane
/// advance — once per `_j`, 8 planes total) matches `dequant_block(DType::Q3K)` exactly.
#[cfg(target_arch = "x86_64")]
fn q3k_decode_row(row: &[u8], nb: usize) -> (Vec<f32>, Vec<i32>, Vec<u8>) {
    let mut d_arr = vec![0f32; nb];
    let mut sc_arr = vec![0i32; nb * 16];
    let mut q3_flat = vec![0u8; nb * Q3K_QK];
    for b in 0..nb {
        let blk = &row[b * Q3K_BYTES..b * Q3K_BYTES + Q3K_BYTES];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sc = q3k_scales(&blk[96..Q3K_D]);
        d_arr[b] = rdf16(&blk[Q3K_D..Q3K_D + 2]);
        for is in 0..16 {
            sc_arr[b * 16 + is] = sc[is] as i32;
        }
        let mut is = 0usize;
        let mut qoff = 0usize;
        let mut m = 1u8;
        for _n in 0..2 {
            let mut shift = 0u32;
            for _j in 0..4 {
                for half in 0..2 {
                    let qbyte = &qs[qoff + half * 16..qoff + half * 16 + 16];
                    let hbyte = &hmask[half * 16..half * 16 + 16];
                    let dst = &mut q3_flat[b * Q3K_QK + is * 16..b * Q3K_QK + is * 16 + 16];
                    for l in 0..16 {
                        let low2 = (qbyte[l] >> shift) & 3;
                        let high = if hbyte[l] & m != 0 { 4u8 } else { 0 };
                        dst[l] = low2 | high;
                    }
                    is += 1;
                }
                shift += 2;
                m <<= 1;
            }
            qoff += 32;
        }
    }
    (d_arr, sc_arr, q3_flat)
}

/// Scalar Q3_K batch: decode the weight row's 3-bit codes into natural element order ONCE (into
/// `q3_flat[b*256 + is*16 + l]`, matching `q8b`) plus the per-16 signed scale array, then run the
/// integer dot against every one of the `m` Q8 activations. Bit-identical to `vec_dot_q3k_scalar`
/// (same `is=0..16` accumulation order, same `−4·bsum` correction via `q8.bsums16`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q3k_batch_scalar(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let m = q8s.len();
    let nb = in_f / Q3K_QK;
    let mut d_arr = vec![0f32; nb];
    let mut sc_arr = vec![0i32; nb * 16];
    let mut q3_flat = vec![0u8; nb * Q3K_QK];
    for b in 0..nb {
        let blk = &row[b * Q3K_BYTES..b * Q3K_BYTES + Q3K_BYTES];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sc = q3k_scales(&blk[96..Q3K_D]);
        d_arr[b] = rdf16(&blk[Q3K_D..Q3K_D + 2]);
        for is in 0..16 {
            sc_arr[b * 16 + is] = sc[is] as i32;
        }
        let mut is = 0usize;
        let mut qoff = 0usize;
        let mut mp = 1u8;
        for _n in 0..2 {
            let mut shift = 0u32;
            for _j in 0..4 {
                for half in 0..2 {
                    let qbyte = &qs[qoff + half * 16..qoff + half * 16 + 16];
                    let hbyte = &hmask[half * 16..half * 16 + 16];
                    let dst = &mut q3_flat[b * Q3K_QK + is * 16..b * Q3K_QK + is * 16 + 16];
                    for l in 0..16 {
                        let low2 = (qbyte[l] >> shift) & 3;
                        let high = if hbyte[l] & mp != 0 { 4u8 } else { 0 };
                        dst[l] = low2 | high;
                    }
                    is += 1;
                }
                shift += 2;
                mp <<= 1;
            }
            qoff += 32;
        }
    }
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let mut isum = 0i32;
            let flat = &q3_flat[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
            let q8b = &q8.qs[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
            for is in 0..16usize {
                let f = &flat[is * 16..is * 16 + 16];
                let a = &q8b[is * 16..is * 16 + 16];
                let mut iprod = 0i32;
                for l in 0..16 {
                    iprod += f[l] as i32 * a[l] as i32;
                }
                isum += sc_arr[b * 16 + is] * (iprod - 4 * q8.bsums16[b * 16 + is]);
            }
            sumf += d_arr[b] * q8.d[b] * isum as f32;
        }
        out[r] = sumf;
    }
}

/// AVX2 Q3_K batch: same decode-once flat buffer as the scalar path; per token, each 32-byte flat
/// chunk `c` holds two 16-elem sub-blocks (`2c` lo, `2c+1` hi) aligned with `q8b[c*32..]`. One
/// `maddubs → madd` → split ymm gives both sub-block dots. Integer dot is order-free and the
/// signed-scale × `(iprod − 4·bsum16)` epilogue matches scalar → bit-identical.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: every load is inside a range-checked
/// sub-slice (of the weight row, the activation's codes or a buffer built here) or a fixed array,
/// and the other fields are indexed with checks. The load widths rest on the `const` assertions at
/// the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q3k_batch_avx2(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / Q3K_QK;
    let ones = _mm256_set1_epi16(1i16);
    let (d_arr, sc_arr, q3_flat) = q3k_decode_row(row, nb);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let mut isum = 0i32;
                let flat = &q3_flat[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
                let q8b = &q8.qs[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
                for c in 0..8usize {
                    let f = load256(flat, c * 32);
                    let a = load256(q8b, c * 32);
                    let prod = _mm256_maddubs_epi16(f, a);
                    let sum32 = _mm256_madd_epi16(prod, ones);
                    let iprod_lo = hadd_i32_xmm(_mm256_castsi256_si128(sum32));
                    let iprod_hi = hadd_i32_xmm(_mm256_extracti128_si256::<1>(sum32));
                    let is0 = 2 * c;
                    isum += sc_arr[b * 16 + is0] * (iprod_lo - 4 * q8.bsums16[b * 16 + is0]);
                    isum +=
                        sc_arr[b * 16 + is0 + 1] * (iprod_hi - 4 * q8.bsums16[b * 16 + is0 + 1]);
                }
                sumf += d_arr[b] * q8.d[b] * isum as f32;
            }
            out[r] = sumf;
        }
    }
}

/// 256-bit AVX-VNNI Q3_K batch: same decode-once flat buffer as [`vec_dot_q3k_batch_avx2`],
/// replacing `maddubs`+`madd` with `_mm256_dpbusd_avx_epi32`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row, the activation's codes or a buffer built here), and
/// the other fields are indexed with checks. The load widths rest on the `const` assertions at the
/// top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q3k_batch_avxvnni(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / Q3K_QK;
    let zero = _mm256_setzero_si256();
    let (d_arr, sc_arr, q3_flat) = q3k_decode_row(row, nb);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let mut isum = 0i32;
                let flat = &q3_flat[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
                let q8b = &q8.qs[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
                for c in 0..8usize {
                    let f = load256(flat, c * 32);
                    let a = load256(q8b, c * 32);
                    let sum32 = _mm256_dpbusd_avx_epi32(zero, f, a);
                    let iprod_lo = hadd_i32_xmm(_mm256_castsi256_si128(sum32));
                    let iprod_hi = hadd_i32_xmm(_mm256_extracti128_si256::<1>(sum32));
                    let is0 = 2 * c;
                    isum += sc_arr[b * 16 + is0] * (iprod_lo - 4 * q8.bsums16[b * 16 + is0]);
                    isum +=
                        sc_arr[b * 16 + is0 + 1] * (iprod_hi - 4 * q8.bsums16[b * 16 + is0 + 1]);
                }
                sumf += d_arr[b] * q8.d[b] * isum as f32;
            }
            out[r] = sumf;
        }
    }
}

/// AVX-512BW Q3_K batch: process sub-block quads via zmm (64 contiguous flat + q8 bytes = pair of
/// 32-byte chunks `2cp`,`2cp+1` → sub-blocks `4cp..4cp+4`). `maddubs512 → madd512`, split to four
/// 16-elem dots. Bit-identical to the scalar path.
///
/// # Safety
/// The CPU must have AVX-512BW. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row, the activation's codes or a buffer built here) or a
/// fixed array, and the other fields are indexed with checks. The load widths rest on the `const`
/// assertions at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q3k_batch_avx512bw(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / Q3K_QK;
    let ones512 = _mm512_set1_epi16(1i16);
    let (d_arr, sc_arr, q3_flat) = q3k_decode_row(row, nb);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let mut isum = 0i32;
                let flat = &q3_flat[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
                let q8b = &q8.qs[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
                for cp in 0..4usize {
                    let f = load512(flat, cp * 64);
                    let a = load512(q8b, cp * 64);
                    let prod = _mm512_maddubs_epi16(f, a);
                    let sum32 = _mm512_madd_epi16(prod, ones512);
                    let lo_ymm = _mm512_castsi512_si256(sum32);
                    let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32);
                    let ip0 = hadd_i32_xmm(_mm256_castsi256_si128(lo_ymm));
                    let ip1 = hadd_i32_xmm(_mm256_extracti128_si256::<1>(lo_ymm));
                    let ip2 = hadd_i32_xmm(_mm256_castsi256_si128(hi_ymm));
                    let ip3 = hadd_i32_xmm(_mm256_extracti128_si256::<1>(hi_ymm));
                    let base = b * 16 + 4 * cp;
                    isum += sc_arr[base] * (ip0 - 4 * q8.bsums16[base]);
                    isum += sc_arr[base + 1] * (ip1 - 4 * q8.bsums16[base + 1]);
                    isum += sc_arr[base + 2] * (ip2 - 4 * q8.bsums16[base + 2]);
                    isum += sc_arr[base + 3] * (ip3 - 4 * q8.bsums16[base + 3]);
                }
                sumf += d_arr[b] * q8.d[b] * isum as f32;
            }
            out[r] = sumf;
        }
    }
}

/// AVX512-VNNI variant of [`vec_dot_q3k_batch_avx512bw`]: `_mm512_dpbusd_epi32` fuses the
/// maddubs+madd pair into ONE u8×s8→i32 dot-accumulate. Bit-identical — codes (0–7) × |q8| ≤127
/// never saturate the i16 pairs either, so the i32 lanes hold the same per-4-byte-group sums.
///
/// # Safety
/// The CPU must have AVX-512BW and AVX-512 VNNI. No length is the caller's duty: every load is
/// inside a range-checked sub-slice (of the weight row, the activation's codes or a buffer built
/// here) or a fixed array, and the other fields are indexed with checks. The load widths rest on
/// the `const` assertions at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q3k_batch_vnni(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / Q3K_QK;
    let (d_arr, sc_arr, q3_flat) = q3k_decode_row(row, nb);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let mut isum = 0i32;
                let flat = &q3_flat[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
                let q8b = &q8.qs[b * Q3K_QK..b * Q3K_QK + Q3K_QK];
                for cp in 0..4usize {
                    let f = load512(flat, cp * 64);
                    let a = load512(q8b, cp * 64);
                    let sum32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), f, a);
                    let lo_ymm = _mm512_castsi512_si256(sum32);
                    let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32);
                    let ip0 = hadd_i32_xmm(_mm256_castsi256_si128(lo_ymm));
                    let ip1 = hadd_i32_xmm(_mm256_extracti128_si256::<1>(lo_ymm));
                    let ip2 = hadd_i32_xmm(_mm256_castsi256_si128(hi_ymm));
                    let ip3 = hadd_i32_xmm(_mm256_extracti128_si256::<1>(hi_ymm));
                    let base = b * 16 + 4 * cp;
                    isum += sc_arr[base] * (ip0 - 4 * q8.bsums16[base]);
                    isum += sc_arr[base + 1] * (ip1 - 4 * q8.bsums16[base + 1]);
                    isum += sc_arr[base + 2] * (ip2 - 4 * q8.bsums16[base + 2]);
                    isum += sc_arr[base + 3] * (ip3 - 4 * q8.bsums16[base + 3]);
                }
                sumf += d_arr[b] * q8.d[b] * isum as f32;
            }
            out[r] = sumf;
        }
    }
}

/// Batch Q3_K dot: `out[r] = vec_dot_q3k(row, &q8s[r], in_f)` for all r, bit-identical to the
/// single-token kernel. The weight row is decoded ONCE; per-token work is the integer dot only.
/// Dispatches VNNI → avx512bw → avx2 → scalar.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q3k_batch<const CAPPED: bool>(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % Q3K_QK,
        0,
        "vec_dot_q3k_batch: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW and VNNI. The kernel loads only from
            // range-checked sub-slices of the row, the activations' codes and its own decoded
            // buffers, and indexes `out` with checks. The load widths rest on the `const`
            // assertions at the top of this file.
            return unsafe { vec_dot_q3k_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW; lengths as on the VNNI arm.
            return unsafe { vec_dot_q3k_batch_avx512bw(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the arms above.
            return unsafe { vec_dot_q3k_batch_avxvnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the arms above.
            return unsafe { vec_dot_q3k_batch_avx2(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q3k_batch(row, q8s, in_f, out) };
    }
    vec_dot_q3k_batch_scalar(row, q8s, in_f, out);
}
