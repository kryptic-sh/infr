//! Per-format vec-dot kernels (scalar/AVX2/AVX-512 + dispatchers): Q4_K, Q6_K, Q8_0, Q5_K
//! single-row and batch families, the Q8_0_32/Q5_0_32 native-block family, and the plain
//! f32/f16/bf16 dots + gated-FFN activation.
//!
//! Every tier of a family computes the scalar kernel's value bit for bit (the rule is in
//! `crate::simd`, and `kernels/tier_tests.rs` enforces it at every tier the host has). On aarch64
//! the `dotprod` tier's NEON kernels (`kernels/neon.rs`) cover Q4_K, Q6_K and Q8_0, one-row and
//! batch; every other family runs its scalar kernel there.
#[cfg(target_arch = "x86_64")]
use crate::quant::{hadd_i32_xmm, hadd_i32_ymm};
use crate::quant::{Q8x32, Q8};
use infr_core::graph::Activation;
use infr_core::math;
use infr_gguf::dequant::{
    e8m0_to_fp32_half, k4, rdf16, ue4m3_to_fp32, KVALUES_IQ4NL, KVALUES_MXFP4,
};
#[cfg(target_arch = "x86_64")]
use rows::RowDots;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm256_loadu_si256, _mm512_loadu_si512, _mm_loadu_si128,
};

/// Load the 32 bytes starting at ELEMENT offset `off` of `s` into a ymm register.
///
/// WHY THIS EXISTS. Every wide load in this file used to be written inline as
/// `_mm256_loadu_si256(s[off..].as_ptr() as *const __m256i)`, and the runtime dispatchers above
/// them carry the comment "pointer bounds checked by slice indexing". Only half of that is true.
/// The feature half is real — the `crate::simd` tier check gates the call. The bounds half is FALSE:
/// `s[off..]` is a `RangeFrom` index, so it panics only when the START of the load is out of
/// bounds. It says nothing whatsoever about the 32 bytes the intrinsic then reads past that point.
/// The slice type is erased into a raw pointer one token later, and from there the load width is
/// invisible to the compiler.
///
/// The loads are all in bounds today, but only because the block geometry happens to work out
/// exactly, with ZERO slack. Q6_K is the sharpest example: its `qh` sub-slice is exactly 64 bytes,
/// and the `half == 1` load reads `qh[32..]` — precisely the last 32 bytes, not one to spare. Any
/// future change to a block layout (a header field added, a sub-block count changed, a format
/// packed differently) turns that into a read of the NEXT block's bytes, which produces silently
/// wrong dot products with no crash and no test failure outside the parity suite; or, on the last
/// block of a tensor backed by an mmap, a read past the mapping and a SIGSEGV. Nothing in the old
/// expression could catch either case.
///
/// Routing every load through this helper makes the geometry a CHECKED invariant instead of an
/// unwritten one: the `debug_assert!` fires in debug and test builds — which is where the whole
/// per-format kernel parity suite runs — the moment a load would read past the end of the slice it
/// was handed, and it compiles to nothing in release. The `s[off..]` indexing is deliberately kept
/// verbatim rather than replaced with `add(off)`, so the release-mode start-of-load bounds check,
/// and therefore the emitted code, is byte-for-byte what it was before this helper existed.
///
/// `off` counts ELEMENTS of `T`, exactly matching the index that was already written at the call
/// site, so no call site had to change its arithmetic. The width check is done in bytes because
/// the bases in this file are not all `&[u8]`: activations are `&[i8]` and Q6_K's per-16 sub-block
/// sums are `&[i32]`, where 32 bytes is 32 elements and 8 elements respectively.
///
/// `#[inline]` rather than `#[inline(always)]`: rustc rejects `#[inline(always)]` on a
/// `#[target_feature]` function outright (rust-lang/rust#145574), and `#[target_feature]` is the
/// part that actually matters here — without it the avx-gated intrinsic cannot be inlined into
/// this wrapper and every load would degrade into a real call. With it, the callee feature set is
/// a subset of every caller's (`avx` ⊆ `avx2` ⊆ `avx512bw`), so LLVM inlines it to the bare
/// `vmovups` at each site.
///
/// # Safety
/// `avx` must be available. Every caller is inside an `avx2`/`avx512*` `#[target_feature]`
/// function, all of which imply it.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx")]
unsafe fn load256<T>(s: &[T], off: usize) -> __m256i {
    debug_assert!(
        off * size_of::<T>() + 32 <= size_of_val(s),
        "load256 reads out of bounds: offset {off} elems ({} bytes) + 32 bytes > slice of {} elems \
         ({} bytes) — block geometry changed and the load width no longer fits",
        off * size_of::<T>(),
        s.len(),
        size_of_val(s)
    );
    _mm256_loadu_si256(s[off..].as_ptr() as *const __m256i)
}

/// Load the 64 bytes starting at ELEMENT offset `off` of `s` into a zmm register.
///
/// The 512-bit twin of [`load256`] — see that function for the full rationale. The failure mode is
/// the same and strictly worse here: a `RangeFrom` slice index bounds only the first byte, while
/// this intrinsic reads SIXTY-FOUR, so a layout change that leaves a block one 32-byte chunk short
/// silently pulls in the following block (wrong output, no crash) or walks off the end of the
/// tensor mapping (SIGSEGV). The `debug_assert!` turns that from an invisible geometry assumption
/// into a test-suite failure at the exact load that broke.
///
/// # Safety
/// `avx512f` must be available. Every caller is inside an `avx512bw` `#[target_feature]` function,
/// which implies it.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load512<T>(s: &[T], off: usize) -> __m512i {
    debug_assert!(
        off * size_of::<T>() + 64 <= size_of_val(s),
        "load512 reads out of bounds: offset {off} elems ({} bytes) + 64 bytes > slice of {} elems \
         ({} bytes) — block geometry changed and the load width no longer fits",
        off * size_of::<T>(),
        s.len(),
        size_of_val(s)
    );
    _mm512_loadu_si512(s[off..].as_ptr() as *const __m512i)
}

/// Load the 16 bytes starting at ELEMENT offset `off` of `s` into an xmm register.
///
/// The 128-bit twin of [`load256`] — see that function for the full rationale. The failure mode is
/// identical: a `RangeFrom` slice index bounds only the first byte while the intrinsic reads
/// SIXTEEN, so the load is correct by block geometry alone and a layout change breaks it silently.
///
/// Several call sites read a fixed-size codebook (`KVALUES_IQ4NL` / `KVALUES_MXFP4`, both
/// `[i8; 16]`) where the bound is trivially exact; they go through the helper anyway so the
/// invariant is uniform across every wide load in this file and a future codebook resize cannot
/// quietly widen the read.
///
/// # Safety
/// `sse2` must be available. It is part of the x86_64 baseline, and every caller is additionally
/// inside an `avx2`/`avx512*` `#[target_feature]` function, all of which imply it.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn load128<T>(s: &[T], off: usize) -> __m128i {
    debug_assert!(
        off * size_of::<T>() + 16 <= size_of_val(s),
        "load128 reads out of bounds: offset {off} elems ({} bytes) + 16 bytes > slice of {} elems \
         ({} bytes) — block geometry changed and the load width no longer fits",
        off * size_of::<T>(),
        s.len(),
        size_of_val(s)
    );
    _mm_loadu_si128(s[off..].as_ptr() as *const __m128i)
}

/// Panics unless `row` holds `need_row` bytes, `out` holds `q8s.len()` slots, and every `Q8x32`
/// activation in `q8s` covers `need_qs` quantized elements (and `need_qs / 32` scales, plus
/// `bsum` when `need_bsum`). Hoisted once before `unsafe` SIMD loops so unchecked wide loads
/// (`load128`/`load256`/`load512`) are always in bounds in release builds.
#[cfg(target_arch = "x86_64")]
#[inline]
fn assert_q8x32_batch_bounds(
    op: &str,
    row: &[u8],
    need_row: usize,
    q8s: &[Q8x32],
    need_qs: usize,
    need_bsum: bool,
    out: &[f32],
) {
    assert!(
        row.len() >= need_row,
        "{op}: weight row has {} bytes, need {need_row}",
        row.len()
    );
    assert!(
        out.len() >= q8s.len(),
        "{op}: out has {} slots, need {}",
        out.len(),
        q8s.len()
    );
    let need_blocks = need_qs / 32;
    for (r, q8) in q8s.iter().enumerate() {
        assert!(
            q8.qs.len() >= need_qs
                && q8.d.len() >= need_blocks
                && (!need_bsum || q8.bsum.len() >= need_blocks),
            "{op}: activation row {r} too short for {need_qs} inputs"
        );
    }
}

/// [`assert_q8x32_batch_bounds`] for 256-super-block [`Q8`] activations used by decoded-row batch
/// kernels.
#[cfg(target_arch = "x86_64")]
#[inline]
fn assert_q8_batch_bounds(op: &str, q8s: &[Q8], nb: usize, need_bsums16: bool, out: &[f32]) {
    assert!(
        out.len() >= q8s.len(),
        "{op}: out has {} slots, need {}",
        out.len(),
        q8s.len()
    );
    for (r, q8) in q8s.iter().enumerate() {
        assert!(
            q8.qs.len() >= nb.saturating_mul(256)
                && q8.d.len() >= nb
                && (!need_bsums16 || q8.bsums16.len() >= nb.saturating_mul(16)),
            "{op}: activation row {r} too short for {nb} super-blocks"
        );
    }
}

/// The one-row kernel of every weight dtype whose activations production quantizes to [`Q8`]:
/// `Σ weight·x` over the dense codes alone. [`vec_dot_hi`] is the sparse part's share.
pub(crate) fn vec_dot_q8_any<const CAP: bool>(
    dt: infr_core::tensor::DType,
    row: &[u8],
    q8: &Q8,
    in_f: usize,
) -> f32 {
    use infr_core::tensor::DType;
    match dt {
        DType::Q4K => vec_dot_q4k::<CAP>(row, q8, in_f),
        DType::Q6K => vec_dot_q6k::<CAP>(row, q8, in_f),
        DType::Q8_0 => vec_dot_q8_0::<CAP>(row, q8, in_f),
        DType::Q5K => vec_dot_q5k::<CAP>(row, q8, in_f),
        DType::Q2K => vec_dot_q2k::<CAP>(row, q8, in_f),
        DType::Q3K => vec_dot_q3k::<CAP>(row, q8, in_f),
        DType::Iq4Xs => vec_dot_iq4xs::<CAP>(row, q8, in_f),
        DType::Iq2S => vec_dot_iq2s(row, q8, in_f),
        DType::Iq2Xs => vec_dot_iq2xs(row, q8, in_f),
        DType::Iq2Xxs => vec_dot_iq2xxs(row, q8, in_f),
        DType::Iq1S => vec_dot_iq1s(row, q8, in_f),
        DType::Iq1M => vec_dot_iq1m(row, q8, in_f),
        DType::Iq3S => vec_dot_iq3s(row, q8, in_f),
        DType::Iq3Xxs => vec_dot_iq3xxs(row, q8, in_f),
        DType::Tq2_0 => vec_dot_tq2_0(row, q8, in_f),
        DType::Tq1_0 => vec_dot_tq1_0(row, q8, in_f),
        other => unreachable!("{other:?} does not take Q8 activations"),
    }
}

/// Batched IQ4_NL dot at native 32-block granularity. IQ4_NL is the FLAT cousin of IQ4_XS: the same
/// signed 16-entry `KVALUES_IQ4NL` codebook, but ONE f16 scale `d` per 32-weight block and NO
/// super-block / per-sub-block `(ls−32)` scales (pure codebook, no affine offset). So it wires
/// IQ4_XS's codebook signed-dot into [`vec_dot_q4_0_32_batch`]'s 32-block shape (block stride 18:
/// `[f16 d][u8 qs[16]]`, `Q8x32` activation). Per block `Σy·x = d·as·Σ(KV[code_i]·qa_i)`, where the
/// codebook weight is signed i8 and the activation is int8 → Q8_0's `abs(w)`/`sign(w)·a` maddubs
/// trick. No `bsum` term (no offset). Dispatches vnni → avx2 → scalar.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn vec_dot_iq4nl_32_batch<const CAP: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % 32,
        0,
        "vec_dot_iq4nl_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAP>() {
            // SAFETY: features detected at runtime; pointer bounds checked by slice indexing.
            return unsafe { vec_dot_iq4nl_32_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAP>() {
            return unsafe { vec_dot_iq4nl_32_batch_avx2(row, q8s, in_f, out) };
        }
    }
    vec_dot_iq4nl_32_batch_scalar(row, q8s, in_f, out);
}

/// Expand one weight row's IQ4_NL codebook values into a flat `[nb*32]` SIGNED-i8 buffer ONCE per
/// row (mirrors [`q4_0_expand_codes`], but the nibble is a `pshufb` lookup into `KVALUES_IQ4NL`
/// rather than the raw 0..15 code — the same expansion IQ4_XS's batch kernel does). Block stride 18,
/// `qs` at byte 2; `flat[b*32 + j]` = weight j of block b (j 0..15 = lo nibbles, 16..31 = hi).
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn iq4nl_expand_codes(row: &[u8], nb: usize, bpr: usize) -> (Vec<i8>, Vec<f32>) {
    use std::arch::x86_64::*;
    let mut flat = vec![0i8; nb * 32];
    let mut d_arr = vec![0f32; nb];
    let mask_0f = _mm256_set1_epi8(0x0F_u8 as i8);
    let table = _mm256_broadcastsi128_si256(load128(&KVALUES_IQ4NL, 0));
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        d_arr[b] = rdf16(&blk[0..2]);
        let qs = &blk[2..18];
        // 16 code bytes → xmm; nibbles → 32 codes ([lo16 | hi16]); pshufb → 32 signed weights.
        let codes16 = load128(qs, 0);
        let lo = _mm256_castsi128_si256(_mm_and_si128(codes16, _mm256_castsi256_si128(mask_0f)));
        let hi = _mm256_castsi128_si256(_mm_and_si128(
            _mm_srli_epi16(codes16, 4),
            _mm256_castsi256_si128(mask_0f),
        ));
        let codes = _mm256_inserti128_si256::<1>(lo, _mm256_castsi256_si128(hi));
        let w = _mm256_shuffle_epi8(table, codes);
        _mm256_storeu_si256(flat[b * 32..].as_mut_ptr() as *mut __m256i, w);
    }
    (flat, d_arr)
}

/// AVX2 kernel for `vec_dot_iq4nl_32_batch`: signed codebook weights pre-expanded once (see
/// [`iq4nl_expand_codes`]), then per (row, block) the Q8_0 abs/sign maddubs dot (|w| unsigned ×
/// sign(w)·a signed → maddubs; pair sums ≤ 2·127·127 < 2^15). Integer dot is order-free and the
/// per-block f32 accumulation `d·as·iprod` and order match the scalar oracle → bit-identical.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn vec_dot_iq4nl_32_batch_avx2(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = in_f / 32;
    let bpr = 18usize;
    assert_q8x32_batch_bounds(
        "vec_dot_iq4nl_32_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(32),
        false,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let (w_flat, d_arr) = iq4nl_expand_codes(row, nb, bpr);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let w = load256(&w_flat, b * 32);
            let a = load256(&q8.qs, b * 32);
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

/// AVX512-VNNI kernel for `vec_dot_iq4nl_32_batch`: two blocks per zmm, `dpbusd` in place of the
/// maddubs+madd pair. `dpbusd` is unsigned×signed, so the Q8_0 abs/sign transform is applied per
/// (block, token) — `|w|` unsigned, `sign(w)·a` signed — at ymm granularity (no `_mm512_sign_epi8`),
/// then repacked to zmm (as IQ4_XS's avx512 path does). The two per-block f32 adds stay SEPARATE and
/// in scalar order → bit-identical to the scalar oracle. Mirrors [`vec_dot_q4_0_32_batch_vnni`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn vec_dot_iq4nl_32_batch_vnni(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = in_f / 32;
    let bpr = 18usize;
    assert_q8x32_batch_bounds(
        "vec_dot_iq4nl_32_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(32),
        false,
        out,
    );
    let pairs = nb / 2;
    let (w_flat, d_arr) = iq4nl_expand_codes(row, nb, bpr);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for k in 0..pairs {
            let (b0, b1) = (2 * k, 2 * k + 1);
            let w_z = load512(&w_flat, b0 * 32);
            let a_z = load512(&q8.qs, b0 * 32);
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
            let w = load256(&w_flat, b * 32);
            let a = load256(&q8.qs, b * 32);
            let w_abs = _mm256_abs_epi8(w);
            let a_signed = _mm256_sign_epi8(a, w);
            let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w_abs, a_signed);
            let iprod = hadd_i32_ymm(sum32);
            sumf += d_arr[b] * q8.d[b] * iprod as f32;
        }
        out[r] = sumf;
    }
}

/// Scalar oracle for `vec_dot_iq4nl_32_batch` (also the non-x86 path). Signed codebook weight
/// `KV[code]` × int8 activation, summed to an exact i32 `iprod` per 32-block, then ONE f32 multiply
/// `d·as·iprod` per block (no offset/min term).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn vec_dot_iq4nl_32_batch_scalar(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / 32;
    let bpr = 18usize; // f16 d (2B) + 16 × packed-nibble qs
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr..b * bpr + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let qs = &blk[2..18];
            let q8b = &q8.qs[b * 32..b * 32 + 32];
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
pub(crate) fn vec_dot_mxfp4_32_batch<const CAP: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % 32,
        0,
        "vec_dot_mxfp4_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAP>() {
            // SAFETY: features detected at runtime; pointer bounds checked by slice indexing.
            return unsafe { vec_dot_mxfp4_32_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAP>() {
            return unsafe { vec_dot_mxfp4_32_batch_avx2(row, q8s, in_f, out) };
        }
    }
    vec_dot_mxfp4_32_batch_scalar(row, q8s, in_f, out);
}

/// Expand one MXFP4 weight row's codebook values into a flat `[nb*32]` SIGNED-i8 buffer ONCE per row
/// (mirror of [`iq4nl_expand_codes`]; the two differences are the 17-byte block stride with the
/// E8M0 scale byte at offset 0, and the [`KVALUES_MXFP4`] pshufb table). `qs` at byte 1;
/// `flat[b*32 + j]` = weight j of block b (j 0..15 = lo nibbles, 16..31 = hi).
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn mxfp4_expand_codes(row: &[u8], nb: usize, bpr: usize) -> (Vec<i8>, Vec<f32>) {
    use std::arch::x86_64::*;
    let mut flat = vec![0i8; nb * 32];
    let mut d_arr = vec![0f32; nb];
    let mask_0f = _mm256_set1_epi8(0x0F_u8 as i8);
    let table = _mm256_broadcastsi128_si256(load128(&KVALUES_MXFP4, 0));
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        d_arr[b] = e8m0_to_fp32_half(blk[0]);
        let qs = &blk[1..17];
        // 16 code bytes → xmm; nibbles → 32 codes ([lo16 | hi16]); pshufb → 32 signed weights.
        let codes16 = load128(qs, 0);
        let lo = _mm256_castsi128_si256(_mm_and_si128(codes16, _mm256_castsi256_si128(mask_0f)));
        let hi = _mm256_castsi128_si256(_mm_and_si128(
            _mm_srli_epi16(codes16, 4),
            _mm256_castsi256_si128(mask_0f),
        ));
        let codes = _mm256_inserti128_si256::<1>(lo, _mm256_castsi256_si128(hi));
        let w = _mm256_shuffle_epi8(table, codes);
        _mm256_storeu_si256(flat[b * 32..].as_mut_ptr() as *mut __m256i, w);
    }
    (flat, d_arr)
}

/// AVX2 kernel for `vec_dot_mxfp4_32_batch` (clone of [`vec_dot_iq4nl_32_batch_avx2`]; block stride
/// 17, [`mxfp4_expand_codes`] for the codebook + E8M0 scale). Same Q8_0 abs/sign maddubs dot and
/// per-block `d·as·iprod` accumulation → bit-identical to the scalar oracle.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn vec_dot_mxfp4_32_batch_avx2(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = in_f / 32;
    let bpr = 17usize;
    assert_q8x32_batch_bounds(
        "vec_dot_mxfp4_32_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(32),
        false,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let (w_flat, d_arr) = mxfp4_expand_codes(row, nb, bpr);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let w = load256(&w_flat, b * 32);
            let a = load256(&q8.qs, b * 32);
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

/// AVX512-VNNI kernel for `vec_dot_mxfp4_32_batch` (clone of [`vec_dot_iq4nl_32_batch_vnni`]; block
/// stride 17, [`mxfp4_expand_codes`] for the codebook + E8M0 scale). Two blocks per zmm via
/// `dpbusd`; the two per-block f32 adds stay SEPARATE and in scalar order → bit-identical.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn vec_dot_mxfp4_32_batch_vnni(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = in_f / 32;
    let bpr = 17usize;
    assert_q8x32_batch_bounds(
        "vec_dot_mxfp4_32_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(32),
        false,
        out,
    );
    let pairs = nb / 2;
    let (w_flat, d_arr) = mxfp4_expand_codes(row, nb, bpr);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for k in 0..pairs {
            let (b0, b1) = (2 * k, 2 * k + 1);
            let w_z = load512(&w_flat, b0 * 32);
            let a_z = load512(&q8.qs, b0 * 32);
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
            let w = load256(&w_flat, b * 32);
            let a = load256(&q8.qs, b * 32);
            let w_abs = _mm256_abs_epi8(w);
            let a_signed = _mm256_sign_epi8(a, w);
            let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w_abs, a_signed);
            let iprod = hadd_i32_ymm(sum32);
            sumf += d_arr[b] * q8.d[b] * iprod as f32;
        }
        out[r] = sumf;
    }
}

/// Scalar oracle for `vec_dot_mxfp4_32_batch` (also the non-x86 path). Clone of
/// [`vec_dot_iq4nl_32_batch_scalar`] with the 17-byte block (E8M0 scale byte at offset 0, `qs` at
/// offset 1) and the [`KVALUES_MXFP4`] codebook. Signed codebook weight × int8 activation → exact
/// i32 `iprod` per 32-block, then ONE f32 multiply `d·as·iprod` per block (no offset/min term).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn vec_dot_mxfp4_32_batch_scalar(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / 32;
    let bpr = 17usize; // E8M0 e (1B) + 16 × packed-nibble qs
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = e8m0_to_fp32_half(row[b * bpr]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let qs = &blk[1..17];
            let q8b = &q8.qs[b * 32..b * 32 + 32];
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
pub(crate) fn vec_dot_nvfp4_batch<const CAP: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    // NVFP4 is a 64-weight block (two 32-elem activation sub-blocks): `nb = in_f / 64`.
    debug_assert_eq!(
        in_f % 64,
        0,
        "vec_dot_nvfp4_batch: in_f must be a multiple of 64"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAP>() {
            // SAFETY: features detected at runtime; pointer bounds checked by slice indexing.
            return unsafe { vec_dot_nvfp4_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAP>() {
            return unsafe { vec_dot_nvfp4_batch_avx2(row, q8s, in_f, out) };
        }
    }
    vec_dot_nvfp4_batch_scalar(row, q8s, in_f, out);
}

/// Expand one NVFP4 weight row's codebook values into a flat `[nb*64]` SIGNED-i8 buffer ONCE per row
/// (per NVFP4 sub-block `s`: 8 code bytes → 16 signed weights, lo nibbles → the sub-block's first 8
/// elements, hi nibbles → its last 8, via [`KVALUES_MXFP4`] pshufb) and decode the four per-sub-block
/// UE4M3 scales into `d_arr[b*4 + s]`. `flat[b*64 + s*16 + k]` = element `k` of sub-block `s` of
/// block `b`, so it aligns 1:1 with `Q8x32::qs` (element `b*64 + s*16 + k` lives at `q8.qs` index
/// `(2b + s/2)*32 + (s%2)*16 + k` = `b*64 + s*16 + k`).
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn nvfp4_expand_codes(row: &[u8], nb: usize, bpr: usize) -> (Vec<i8>, Vec<f32>) {
    use std::arch::x86_64::*;
    let mut flat = vec![0i8; nb * 64];
    let mut d_arr = vec![0f32; nb * 4];
    let mask_0f = _mm_set1_epi8(0x0F_u8 as i8);
    let table = load128(&KVALUES_MXFP4, 0);
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        for s in 0..4usize {
            d_arr[b * 4 + s] = ue4m3_to_fp32(blk[s]);
        }
        let qs = &blk[4..36];
        for s in 0..4usize {
            // 8 code bytes → xmm low 8 bytes; nibbles → 16 codes ([lo8 | hi8]); pshufb → 16 weights.
            let c8 = _mm_loadl_epi64(qs[s * 8..].as_ptr() as *const __m128i);
            let lo = _mm_and_si128(c8, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(c8, 4), mask_0f);
            let codes = _mm_or_si128(lo, _mm_slli_si128(hi, 8));
            let w = _mm_shuffle_epi8(table, codes);
            _mm_storeu_si128(flat[b * 64 + s * 16..].as_mut_ptr() as *mut __m128i, w);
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
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn vec_dot_nvfp4_batch_avx2(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = in_f / 64;
    let bpr = 36usize;
    assert_q8x32_batch_bounds(
        "vec_dot_nvfp4_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(64),
        false,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let (w_flat, d_arr) = nvfp4_expand_codes(row, nb, bpr);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            for u in 0..2usize {
                let t = 2 * b + u; // Q8x32 activation sub-block
                let s0 = 2 * u; // NVFP4 sub-blocks s0 (elems 0..15) and s0+1 (16..31) of this 32-block
                let w = load256(&w_flat, b * 64 + s0 * 16);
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

/// AVX512-VNNI kernel for `vec_dot_nvfp4_batch`: one 128-bit `dpbusd` per 16-element NVFP4 sub-block
/// (the scale granularity), reducing its 4 i32 lanes to `iprod_s`. Adapts MXFP4's VNNI dot to the
/// per-sub-block scale layout. Bit-identical to the scalar oracle (integer dot exact; per-sub-block
/// f32 adds in scalar order 0,1,2,3).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn vec_dot_nvfp4_batch_vnni(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = in_f / 64;
    let bpr = 36usize;
    assert_q8x32_batch_bounds(
        "vec_dot_nvfp4_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(64),
        false,
        out,
    );
    let (w_flat, d_arr) = nvfp4_expand_codes(row, nb, bpr);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            for s in 0..4usize {
                let t = 2 * b + s / 2;
                let w = load128(&w_flat, b * 64 + s * 16);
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

/// Scalar oracle for `vec_dot_nvfp4_batch` (also the non-x86 path). Per 64-weight block: four 16-
/// element sub-blocks, each `d_s · q8.d[t] · iprod_s` with `t = 2b + s/2`, `iprod_s = Σ KV[code]·qa`
/// (signed codebook weight × int8 activation). No offset/min term.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn vec_dot_nvfp4_batch_scalar(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / 64;
    let bpr = 36usize; // 4 × UE4M3 sub-block scale + 32 × packed-nibble qs
    let mut d_arr = vec![0f32; nb * 4];
    for b in 0..nb {
        for s in 0..4usize {
            d_arr[b * 4 + s] = ue4m3_to_fp32(row[b * bpr + s]);
        }
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let qs = &row[b * bpr + 4..b * bpr + 36];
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

/// The gated-FFN activation, applied in place to every gate value of `xs`: SiLU, GELU's tanh
/// form (`gelu_pytorch_tanh`: `0.5 g (1 + tanh(√(2/π)·(g + 0.044715 g³)))`) or sigmoid, through
/// `infr_core::math`'s slice functions.
pub(crate) fn act_slice(act: Activation, xs: &mut [f32]) {
    match act {
        Activation::Silu => math::silu_slice(xs),
        Activation::Gelu => math::gelu_tanh_slice(xs),
        Activation::Sigmoid => math::sigmoid_slice(xs),
    }
}

/// One gated-FFN output row, `out[i] = act(gate(i)) * up(i)`, with DeepSeek V4's optional
/// per-layer SwiGLU clamp: `Some(limit)` gives `act(min(gate, limit)) * clamp(up, -limit, limit)`
/// — `up` clamped symmetrically, the gate one-sided and BEFORE the activation (see
/// `Op::GatedAct::swiglu_clamp`). The (clamped) gates go into `out`, [`act_slice`] runs over the
/// whole row, and each result is multiplied by its (clamped) up: per element the same binary32
/// operations as the scalar expression, so the same bits.
#[inline]
pub(crate) fn gated_act_row(
    act: Activation,
    clamp: Option<f32>,
    out: &mut [f32],
    gate: impl Fn(usize) -> f32,
    up: impl Fn(usize) -> f32,
) {
    match clamp {
        None => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = gate(i);
            }
            act_slice(act, out);
            for (i, o) in out.iter_mut().enumerate() {
                *o *= up(i);
            }
        }
        Some(l) => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = gate(i).min(l);
            }
            act_slice(act, out);
            for (i, o) in out.iter_mut().enumerate() {
                *o *= up(i).clamp(-l, l);
            }
        }
    }
}

mod dots;
pub(crate) use dots::*;
mod q2k;
pub(crate) use q2k::*;
mod q3k;
pub(crate) use q3k::*;
mod q4k;
pub(crate) use q4k::*;
mod q5k;
pub(crate) use q5k::*;
mod q6k;
pub(crate) use q6k::*;
mod q8_0;
pub(crate) use q8_0::*;
mod iq4xs;
pub(crate) use iq4xs::*;
mod iquant;
pub(crate) use iquant::*;
mod ternary;
pub(crate) use ternary::*;
mod block32;
pub(crate) use block32::*;
mod hi;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
pub(crate) mod rows;
#[cfg(test)]
pub(crate) use hi::vec_dot_hi_reference;
pub(crate) use hi::{vec_dot_hi, HiBatch};

#[cfg(all(test, target_arch = "x86_64"))]
mod batch_tier_tests;

#[cfg(test)]
mod tier_tests;

#[cfg(test)]
mod bench;

#[cfg(test)]
#[path = "kernels/kernel_tests.rs"]
mod kernel_tests;
