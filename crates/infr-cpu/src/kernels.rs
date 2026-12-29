//! Per-format vec-dot kernels (scalar, SIMD tiers and dispatchers), a module per format family:
//! the K-quants (Q2_K to Q6_K), Q8_0 and IQ4_XS over the 256-element activation; the
//! native-32-block batch kernels of Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 (`block32`); IQ1 to IQ3
//! (`iquant`); the ternary and 1/2-bit formats (`ternary`); IQ4_NL, MXFP4 and NVFP4 (`fp4`); the
//! sparse part (`hi`); and the plain f32/f16/bf16 dots (`dots`). This file holds what they share,
//! and the gated-FFN activation.
//!
//! Every tier of a family computes the scalar kernel's value bit for bit (the rule is in
//! `crate::simd`, and `kernels/tier_tests.rs` enforces it at every tier the host has); the one
//! exception is `dots`' 16-wide AVX-512F f16/bf16 dots outside reference mode. On aarch64 the
//! `dotprod` tier's NEON kernels (`kernels/neon.rs` and `kernels/neon/`) cover every quantized
//! format (one-row, batch, and multi-row tiles), and baseline NEON accelerates `dots`' f32, f16,
//! and bf16 dot products bit-identically.
use crate::quant::{Q8, Q8x32};
#[cfg(target_arch = "x86_64")]
use crate::quant::{hadd_i32_xmm, hadd_i32_ymm};
use infr_core::decode_spec::{ScaleRole, block_layout, block_spec};
use infr_core::graph::{Activation, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT};
use infr_core::math;
use infr_core::tensor::DType;
use infr_gguf::dequant::{
    KVALUES_IQ4NL, KVALUES_MXFP4, e8m0_to_fp32_half, k4, rdf16, ue4m3_to_fp32,
};
#[cfg(target_arch = "x86_64")]
use rows::RowDots;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_loadu_si128, _mm256_loadu_si256, _mm512_loadu_si512,
};

// ── Weight block geometry, from the decode spec ─────────────────────────────────────────────
//
// Per format these kernels slice: the elements of one block (`_QK`), its bytes (`_BYTES`), and
// where the block's `d` (`_D`) and its `dmin` or `m` (`_MIN`) start.

/// Where the scale of `role` starts in a `dtype` block. In a `const`, a format without that
/// scale fails to compile.
const fn scale_offset(dtype: DType, role: ScaleRole) -> usize {
    let scales = block_spec(dtype).scales;
    let mut i = 0;
    while i < scales.len() {
        if matches!(
            (scales[i].role, role),
            (ScaleRole::D, ScaleRole::D) | (ScaleRole::Min, ScaleRole::Min)
        ) {
            return scales[i].offset;
        }
        i += 1;
    }
    panic!("the format has no scale of this role")
}

const Q4_0_QK: usize = block_layout(DType::Q4_0).0;
const Q4_0_BYTES: usize = block_layout(DType::Q4_0).1;
const Q4_0_D: usize = scale_offset(DType::Q4_0, ScaleRole::D);

const Q4_1_QK: usize = block_layout(DType::Q4_1).0;
const Q4_1_BYTES: usize = block_layout(DType::Q4_1).1;
const Q4_1_D: usize = scale_offset(DType::Q4_1, ScaleRole::D);
const Q4_1_MIN: usize = scale_offset(DType::Q4_1, ScaleRole::Min);

const Q5_0_QK: usize = block_layout(DType::Q5_0).0;
const Q5_0_BYTES: usize = block_layout(DType::Q5_0).1;
const Q5_0_D: usize = scale_offset(DType::Q5_0, ScaleRole::D);

const Q5_1_QK: usize = block_layout(DType::Q5_1).0;
const Q5_1_BYTES: usize = block_layout(DType::Q5_1).1;
const Q5_1_D: usize = scale_offset(DType::Q5_1, ScaleRole::D);
const Q5_1_MIN: usize = scale_offset(DType::Q5_1, ScaleRole::Min);

pub const Q8_0_QK: usize = block_layout(DType::Q8_0).0;
pub const Q8_0_BYTES: usize = block_layout(DType::Q8_0).1;
pub const Q8_0_D: usize = scale_offset(DType::Q8_0, ScaleRole::D);

const Q2K_QK: usize = block_layout(DType::Q2K).0;
const Q2K_BYTES: usize = block_layout(DType::Q2K).1;
const Q2K_D: usize = scale_offset(DType::Q2K, ScaleRole::D);
const Q2K_MIN: usize = scale_offset(DType::Q2K, ScaleRole::Min);

const Q3K_QK: usize = block_layout(DType::Q3K).0;
const Q3K_BYTES: usize = block_layout(DType::Q3K).1;
const Q3K_D: usize = scale_offset(DType::Q3K, ScaleRole::D);

const Q4K_QK: usize = block_layout(DType::Q4K).0;
pub const Q4K_BYTES: usize = block_layout(DType::Q4K).1;
pub const Q4K_D: usize = scale_offset(DType::Q4K, ScaleRole::D);
pub const Q4K_MIN: usize = scale_offset(DType::Q4K, ScaleRole::Min);

const Q5K_QK: usize = block_layout(DType::Q5K).0;
pub const Q5K_BYTES: usize = block_layout(DType::Q5K).1;
pub const Q5K_D: usize = scale_offset(DType::Q5K, ScaleRole::D);
pub const Q5K_MIN: usize = scale_offset(DType::Q5K, ScaleRole::Min);

const Q6K_QK: usize = block_layout(DType::Q6K).0;
pub const Q6K_BYTES: usize = block_layout(DType::Q6K).1;
pub const Q6K_D: usize = scale_offset(DType::Q6K, ScaleRole::D);

const IQ1S_QK: usize = block_layout(DType::Iq1S).0;
const IQ1S_BYTES: usize = block_layout(DType::Iq1S).1;
const IQ1S_D: usize = scale_offset(DType::Iq1S, ScaleRole::D);

const IQ1M_QK: usize = block_layout(DType::Iq1M).0;
const IQ1M_BYTES: usize = block_layout(DType::Iq1M).1;
const IQ1M_D: usize = scale_offset(DType::Iq1M, ScaleRole::D);

const IQ2XXS_QK: usize = block_layout(DType::Iq2Xxs).0;
const IQ2XXS_BYTES: usize = block_layout(DType::Iq2Xxs).1;
const IQ2XXS_D: usize = scale_offset(DType::Iq2Xxs, ScaleRole::D);

const IQ2XS_QK: usize = block_layout(DType::Iq2Xs).0;
const IQ2XS_BYTES: usize = block_layout(DType::Iq2Xs).1;
const IQ2XS_D: usize = scale_offset(DType::Iq2Xs, ScaleRole::D);

const IQ2S_QK: usize = block_layout(DType::Iq2S).0;
const IQ2S_BYTES: usize = block_layout(DType::Iq2S).1;
const IQ2S_D: usize = scale_offset(DType::Iq2S, ScaleRole::D);

const IQ3XXS_QK: usize = block_layout(DType::Iq3Xxs).0;
const IQ3XXS_BYTES: usize = block_layout(DType::Iq3Xxs).1;
const IQ3XXS_D: usize = scale_offset(DType::Iq3Xxs, ScaleRole::D);

const IQ3S_QK: usize = block_layout(DType::Iq3S).0;
const IQ3S_BYTES: usize = block_layout(DType::Iq3S).1;
const IQ3S_D: usize = scale_offset(DType::Iq3S, ScaleRole::D);

const IQ4NL_QK: usize = block_layout(DType::Iq4Nl).0;
const IQ4NL_BYTES: usize = block_layout(DType::Iq4Nl).1;
const IQ4NL_D: usize = scale_offset(DType::Iq4Nl, ScaleRole::D);

const IQ4XS_QK: usize = block_layout(DType::Iq4Xs).0;
const IQ4XS_BYTES: usize = block_layout(DType::Iq4Xs).1;
const IQ4XS_D: usize = scale_offset(DType::Iq4Xs, ScaleRole::D);

const TQ1_0_QK: usize = block_layout(DType::Tq1_0).0;
const TQ1_0_BYTES: usize = block_layout(DType::Tq1_0).1;
const TQ1_0_D: usize = scale_offset(DType::Tq1_0, ScaleRole::D);

const TQ2_0_QK: usize = block_layout(DType::Tq2_0).0;
const TQ2_0_BYTES: usize = block_layout(DType::Tq2_0).1;
const TQ2_0_D: usize = scale_offset(DType::Tq2_0, ScaleRole::D);

const PTQ1_0_QK: usize = block_layout(DType::Ptq1_0).0;
const PTQ1_0_BYTES: usize = block_layout(DType::Ptq1_0).1;

// `exec::linear` picks the Q2_0 and Q1_0 codecs' instantiations by these.
pub const Q2_0_QK: usize = block_layout(DType::Q2_0).0;
const Q2_0_BYTES: usize = block_layout(DType::Q2_0).1;

pub const PQ2_0_QK: usize = block_layout(DType::Pq2_0).0;
const PQ2_0_BYTES: usize = block_layout(DType::Pq2_0).1;

pub const Q1_0_QK: usize = block_layout(DType::Q1_0).0;
const Q1_0_BYTES: usize = block_layout(DType::Q1_0).1;

pub const PQ1_0_QK: usize = block_layout(DType::Pq1_0).0;
const PQ1_0_BYTES: usize = block_layout(DType::Pq1_0).1;

const MXFP4_QK: usize = block_layout(DType::Mxfp4).0;
const MXFP4_BYTES: usize = block_layout(DType::Mxfp4).1;
const MXFP4_D: usize = scale_offset(DType::Mxfp4, ScaleRole::D);

const NVFP4_QK: usize = block_layout(DType::Nvfp4).0;
const NVFP4_BYTES: usize = block_layout(DType::Nvfp4).1;
const NVFP4_D: usize = scale_offset(DType::Nvfp4, ScaleRole::D);

/// Load the 32 bytes starting at ELEMENT offset `off` of `s` into a ymm register.
///
/// WHY THIS EXISTS. An inline `_mm256_loadu_si256(s[off..].as_ptr() as *const __m256i)` looks
/// bounds checked and is not: `s[off..]` is a `RangeFrom` index, so it panics only when the START
/// of the load is out of bounds. It says nothing whatsoever about the 32 bytes the intrinsic then
/// reads past that point. The slice type is erased into a raw pointer one token later, and from
/// there the load width is invisible to the compiler.
///
/// The loads are in bounds only because the block geometry works out exactly, with ZERO slack.
/// Q6_K is the sharpest example: its `qh` sub-slice is exactly 64 bytes, and the `half == 1` load
/// reads `qh[32..]` — precisely the last 32 bytes, not one to spare. A change to a block layout
/// (a header field added, a sub-block count changed, a format packed differently) turns that into
/// a read of the NEXT block's bytes, which produces silently wrong dot products with no crash and
/// no test failure outside the parity suite; or, on the last block of a tensor backed by an mmap,
/// a read past the mapping and a SIGSEGV. The bare expression catches neither case.
///
/// Routing every load through this helper makes the geometry a CHECKED invariant instead of an
/// unwritten one: the `debug_assert!` fires in debug and test builds — which is where the whole
/// per-format kernel parity suite runs — the moment a load would read past the end of the slice it
/// was handed, and it compiles to nothing in release. There the widths rest on compile-time
/// assertions over the layout constants beside each kernel, and on the kernels' checks of the
/// arrays whose length is known only at run time. The load indexes `s[off..]` rather than
/// using `add(off)`, so a release build keeps the start-of-load bounds check.
///
/// `off` counts ELEMENTS of `T`, the index a call site slices with. The width check is done in
/// bytes because the bases in these kernels are not all `&[u8]`: activations are `&[i8]` and
/// Q6_K's per-16 sub-block sums are `&[i32]`, where 32 bytes is 32 elements and 8 elements
/// respectively.
///
/// `#[inline]` rather than `#[inline(always)]`: rustc rejects `#[inline(always)]` on a
/// `#[target_feature]` function outright (rust-lang/rust#145574), and `#[target_feature]` is the
/// part that actually matters here — without it the avx-gated intrinsic cannot be inlined into
/// this wrapper and every load would degrade into a real call. With it, the callee feature set is
/// a subset of every caller's (`avx` ⊆ `avx2` ⊆ `avx512bw`), so LLVM inlines it to the bare
/// `vmovups` at each site.
///
/// # Safety
/// The 32 bytes from element `off` on must lie inside `s`: only a `debug_assert!` checks it, and a
/// release build checks only that `off` is not past the end. `avx` must be available. Every
/// caller is inside an `avx2`/`avx512*` `#[target_feature]` function, all of which imply it.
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
    // SAFETY: the caller keeps the 32 bytes from `off` inside `s` (# Safety); the slicing
    // checks only that `off` is not past the end.
    unsafe { _mm256_loadu_si256(s[off..].as_ptr() as *const __m256i) }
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
/// The 64 bytes from element `off` on must lie inside `s`: only a `debug_assert!` checks it, and a
/// release build checks only that `off` is not past the end. `avx512f` must be available.
/// Every caller is inside an `avx512bw` `#[target_feature]` function, which implies it.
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
    // SAFETY: the caller keeps the 64 bytes from `off` inside `s` (# Safety); the slicing
    // checks only that `off` is not past the end.
    unsafe { _mm512_loadu_si512(s[off..].as_ptr() as *const __m512i) }
}

/// Load the 16 bytes starting at ELEMENT offset `off` of `s` into an xmm register.
///
/// The 128-bit twin of [`load256`] — see that function for the full rationale. The failure mode is
/// identical: a `RangeFrom` slice index bounds only the first byte while the intrinsic reads
/// SIXTEEN, so the load is correct by block geometry alone and a layout change breaks it silently.
///
/// Several call sites read a fixed-size codebook (`KVALUES_IQ4NL` / `KVALUES_MXFP4`, both
/// `[i8; 16]`) where the bound is trivially exact; they go through the helper anyway so the
/// invariant is uniform across every wide load in these kernels and a future codebook resize
/// cannot quietly widen the read.
///
/// # Safety
/// The 16 bytes from element `off` on must lie inside `s`: only a `debug_assert!` checks it, and a
/// release build checks only that `off` is not past the end. `sse2` must be available. It is
/// part of the x86_64 baseline, and every caller is additionally inside an `avx2`/`avx512*`
/// `#[target_feature]` function, all of which imply it.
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
    // SAFETY: the caller keeps the 16 bytes from `off` inside `s` (# Safety); the slicing
    // checks only that `off` is not past the end.
    unsafe { _mm_loadu_si128(s[off..].as_ptr() as *const __m128i) }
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
pub fn vec_dot_q8_any<const CAPPED: bool>(
    dt: infr_core::tensor::DType,
    row: &[u8],
    q8: &Q8,
    in_f: usize,
) -> f32 {
    use infr_core::tensor::DType;
    match dt {
        DType::Q4K => vec_dot_q4k::<CAPPED>(row, q8, in_f),
        DType::Q6K => vec_dot_q6k::<CAPPED>(row, q8, in_f),
        DType::Q8_0 => vec_dot_q8_0::<CAPPED>(row, q8, in_f),
        DType::Q5K => vec_dot_q5k::<CAPPED>(row, q8, in_f),
        DType::Q2K => vec_dot_q2k::<CAPPED>(row, q8, in_f),
        DType::Q3K => vec_dot_q3k::<CAPPED>(row, q8, in_f),
        DType::Iq4Xs => vec_dot_iq4xs::<CAPPED>(row, q8, in_f),
        DType::Iq2S => vec_dot_iq2s::<CAPPED>(row, q8, in_f),
        DType::Iq2Xs => vec_dot_iq2xs::<CAPPED>(row, q8, in_f),
        DType::Iq2Xxs => vec_dot_iq2xxs::<CAPPED>(row, q8, in_f),
        DType::Iq1S => vec_dot_iq1s::<CAPPED>(row, q8, in_f),
        DType::Iq1M => vec_dot_iq1m::<CAPPED>(row, q8, in_f),
        DType::Iq3S => vec_dot_iq3s::<CAPPED>(row, q8, in_f),
        DType::Iq3Xxs => vec_dot_iq3xxs::<CAPPED>(row, q8, in_f),
        DType::Tq2_0 => vec_dot_tq2_0::<CAPPED>(row, q8, in_f),
        DType::Tq1_0 => vec_dot_tq1_0::<CAPPED>(row, q8, in_f),
        other => unreachable!("{other:?} does not take Q8 activations"),
    }
}

/// The gated-FFN activation, applied in place to every gate value of `xs`: SiLU, GELU's tanh
/// form (`gelu_pytorch_tanh`: `0.5 g (1 + tanh(√(2/π)·(g + 0.044715 g³)))`) or sigmoid, through
/// `infr_core::math`'s slice functions, the squared ReLU `max(g, 0)²`, whose IEEE operations
/// give the same bits on every platform without one, or the gate half of
/// [`Activation::SwigluOai`], `x / (1 + e^(-α x))` with `x = min(g, L)`.
pub fn act_slice(act: Activation, xs: &mut [f32]) {
    match act {
        Activation::Silu => math::silu_slice(xs),
        Activation::Gelu => math::gelu_tanh_slice(xs),
        Activation::GeluErf => math::gelu_erf_slice(xs),
        Activation::Sigmoid => math::sigmoid_slice(xs),
        Activation::ReluSquared => {
            for x in xs {
                let r = x.max(0.0);
                *x = r * r;
            }
        }
        Activation::SwigluOai => swiglu_oai_gate_slice(xs),
        Activation::Situ { beta, .. } => situ_gate_slice(xs, beta),
    }
}

/// [`Activation::Situ`]'s gate half, in place: `beta * tanh(g / beta) * sigmoid(g)`.
fn situ_gate_slice(xs: &mut [f32], beta: f32) {
    let inv_beta = 1.0 / beta;
    let mut scaled = [0f32; 64];
    let mut sig = [0f32; 64];
    for chunk in xs.chunks_mut(scaled.len()) {
        let len = chunk.len();
        let sc = &mut scaled[..len];
        let sg = &mut sig[..len];
        for ((x, s), g) in chunk.iter().zip(sc.iter_mut()).zip(sg.iter_mut()) {
            *s = *x * inv_beta;
            *g = *x;
        }
        math::tanh_slice(sc);
        math::sigmoid_slice(sg);
        for ((x, &s), &g) in chunk.iter_mut().zip(sc.iter()).zip(sg.iter()) {
            *x = (s * beta) * g;
        }
    }
}

/// [`Activation::Situ`]'s up half, in place when `linear_beta > 0.0`:
/// `linear_beta * tanh(u / linear_beta)`.
fn situ_up_slice(xs: &mut [f32], linear_beta: f32) {
    if linear_beta <= 0.0 {
        return;
    }
    let inv_beta = 1.0 / linear_beta;
    for x in xs.iter_mut() {
        *x *= inv_beta;
    }
    math::tanh_slice(xs);
    for x in xs.iter_mut() {
        *x *= linear_beta;
    }
}

/// [`Activation::SwigluOai`]'s gate half, in place. A NaN stays one: the clamp is a comparison.
fn swiglu_oai_gate_slice(xs: &mut [f32]) {
    let mut e = [0f32; 64];
    for chunk in xs.chunks_mut(e.len()) {
        let e = &mut e[..chunk.len()];
        for (x, e) in chunk.iter_mut().zip(e.iter_mut()) {
            if *x > SWIGLU_OAI_LIMIT {
                *x = SWIGLU_OAI_LIMIT;
            }
            *e = -SWIGLU_OAI_ALPHA * *x;
        }
        math::exp_slice(e);
        for (x, &e) in chunk.iter_mut().zip(e.iter()) {
            *x /= 1.0 + e;
        }
    }
}

/// One gated-FFN output row, `out[i] = act(gate(i)) * up(i)`, with DeepSeek V4's optional
/// per-layer SwiGLU clamp: `Some(limit)` gives `act(min(gate, limit)) * clamp(up, -limit, limit)`
/// — `up` clamped symmetrically, the gate one-sided and BEFORE the activation (see
/// `Op::GatedAct::swiglu_clamp`). [`Activation::SwigluOai`] multiplies by `clamp(up, -L, L) + 1`
/// and takes no `clamp`. The (clamped) gates go into `out`, [`act_slice`] runs over the
/// whole row, and each result is multiplied by its (clamped) up: per element the same binary32
/// operations as the scalar expression, so the same bits.
#[inline]
pub fn gated_act_row(
    act: Activation,
    clamp: Option<infr_core::graph::SwigluClamp>,
    out: &mut [f32],
    gate: impl Fn(usize) -> f32,
    up: impl Fn(usize) -> f32,
) {
    use infr_core::graph::SwigluClamp;
    match clamp {
        None if act == Activation::SwigluOai => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = gate(i);
            }
            act_slice(act, out);
            for (i, o) in out.iter_mut().enumerate() {
                *o *= up(i).clamp(-SWIGLU_OAI_LIMIT, SWIGLU_OAI_LIMIT) + 1.0;
            }
        }
        None if matches!(act, Activation::Situ { .. }) => {
            let Activation::Situ { beta, linear_beta } = act else {
                unreachable!()
            };
            for (i, o) in out.iter_mut().enumerate() {
                *o = gate(i);
            }
            situ_gate_slice(out, beta);
            if linear_beta > 0.0 {
                let mut ubuf = [0f32; 64];
                for (base, chunk) in out.chunks_mut(ubuf.len()).enumerate() {
                    let off = base * ubuf.len();
                    let us = &mut ubuf[..chunk.len()];
                    for (j, u) in us.iter_mut().enumerate() {
                        *u = up(off + j);
                    }
                    situ_up_slice(us, linear_beta);
                    for (o, &u) in chunk.iter_mut().zip(us.iter()) {
                        *o *= u;
                    }
                }
            } else {
                for (i, o) in out.iter_mut().enumerate() {
                    *o *= up(i);
                }
            }
        }
        None => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = gate(i);
            }
            act_slice(act, out);
            for (i, o) in out.iter_mut().enumerate() {
                *o *= up(i);
            }
        }
        Some(SwigluClamp::PreAct(l)) => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = gate(i).min(l);
            }
            act_slice(act, out);
            for (i, o) in out.iter_mut().enumerate() {
                *o *= up(i).clamp(-l, l);
            }
        }
        Some(SwigluClamp::PostAct(l)) => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = gate(i);
            }
            act_slice(act, out);
            for (i, o) in out.iter_mut().enumerate() {
                *o = o.min(l) * up(i).clamp(-l, l);
            }
        }
    }
}

// The Q2_K to Q6_K, Q8_0 and IQ4_XS one-row dispatchers, their scalar and AVX2 tiers, and
// `vec_dot_q6k_batch` carry `#[inline]` because their callers are in other modules: without it
// they are not inlined across codegen units.
mod block32;
mod dots;
mod fp4;
mod hi;
mod hi32;
mod iq4xs;
mod iquant;
#[cfg(target_arch = "aarch64")]
mod neon;
mod q2k;
mod q3k;
mod q4k;
mod q5k;
mod q6k;
mod q8_0;
#[cfg(target_arch = "x86_64")]
pub mod rows;
mod ternary;
pub use block32::*;
pub use dots::*;
pub use fp4::*;
#[cfg(test)]
pub use hi::vec_dot_hi_reference;
pub use hi::{HiBatch, vec_dot_hi};
#[cfg(test)]
pub use hi32::vec_dot_hi_32_reference;
pub use hi32::{HiBatch32, vec_dot_hi_32};
pub use iq4xs::*;
pub use iquant::*;
pub use q2k::*;
pub use q3k::*;
pub use q4k::*;
pub use q5k::*;
pub use q6k::*;
pub use q8_0::*;
pub use ternary::*;

#[cfg(all(test, target_arch = "x86_64"))]
mod batch_tier_tests;

#[cfg(test)]
mod tier_tests;

#[cfg(test)]
mod bench;

#[cfg(test)]
mod kernel_tests;
