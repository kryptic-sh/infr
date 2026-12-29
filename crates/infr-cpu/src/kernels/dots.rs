//! The plain f32, f16 and bf16 dots, `axpy` and narrowing, with their FMA compilations.

// ─── f32 dots ──────────────────────────────────────────────────────────────────────────────────
//
// Every f32 dot below is defined by its `*_scalar` function: 8 lanes, lane `i % 8` accumulating
// element `i` by `mul_add` in increasing `i`, the lanes folded by `iter().sum()`, an `n % 8` tail
// finished serially by `mul_add`. Each [`Dots`] method runs exactly that expression. On a build
// whose target has FMA (`target-cpu=native` here, aarch64 everywhere) `mul_add` is the fused
// instruction and the method is the scalar function. On one without it (the baseline x86-64
// builds CI and the release ship) `mul_add` compiles to a call to the C runtime's `fmaf`: exact,
// but a call per element. There a `Dots` resolved where the CPU has it (`crate::simd::fma`) runs
// the FMA tier: the same source compiled inside a `#[target_feature]` function, where
// each `mul_add` is the instruction and the 8 lanes vectorize to one `vfmadd` per chunk. Same
// operations in the same order, and both fused, so the same bits (`tier_tests` holds every dot to
// that, with inputs where a fused and an unfused multiply-add differ). Eight lanes fill one ymm
// register; an AVX-512 form would need 16 accumulators, a different association, so there is
// none.
//
// [`fma_twin!`] writes each body out twice, as the scalar function (with the inlining attribute
// the dot always had) and as its FMA compilation. Not one `#[inline(always)]` body behind both:
// rustc then inlines the small scalar wrapper and the body with it into every call site, and on a
// native build that doubled the time of a prefill's `Attention`, whose closure took `dot_n`'s
// body in place of a call.

/// `$scalar` with the attributes given, and on a build without FMA `$fma`: the same signature
/// and body, an `unsafe fn` compiled with AVX2, FMA and F16C (callers must have checked
/// [`crate::simd::fma`]).
macro_rules! fma_twin {
    (
        $(#[$attr:meta])*
        fn $scalar:ident / $fma:ident $(<$(const $g:ident: usize),*>)?
            ($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block
    ) => {
        $(#[$attr])*
        pub fn $scalar $(<$(const $g: usize),*>)? ($($arg: $ty),*) $(-> $ret)? $body

        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        /// # Safety
        /// The CPU must have AVX2, FMA and F16C ([`crate::simd::fma`]). The body is `$scalar`'s,
        /// which is safe code, so no length is the caller's duty.
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $fma $(<$(const $g: usize),*>)? ($($arg: $ty),*) $(-> $ret)? $body
    };
}
pub(crate) use fma_twin;

/// Which compilation of the f32 dots a graph runs: resolved ONCE ([`Dots::resolve`], at the top
/// of the interpreter or of a kernel task) and handed to every call in the op loops, so a
/// per-key or per-row call is a branch on a register, not a feature test. On a build whose target
/// has FMA every f32 method is the scalar function: no FMA dispatch is compiled. The fields are
/// private and only [`Dots::resolve_with`] sets them, after checking the CPU, so a `Dots` that
/// selects a SIMD compilation proves the CPU can run it.
#[derive(Clone, Copy, Debug)]
pub struct Dots {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    fma: bool,
    /// 16-wide AVX-512F F16/BF16 dots (disabled in `reference` mode because 16-lane reduction
    /// differs from the 8-lane scalar reference order).
    #[cfg(target_arch = "x86_64")]
    avx512f: bool,
}

impl Dots {
    /// The compilation this thread may run, under the `kernels.cpu.max_tier` ceiling when `CAPPED`.
    #[inline(always)]
    pub(crate) fn resolve<const CAPPED: bool>() -> Self {
        Self::resolve_with::<CAPPED>(false)
    }

    /// The compilation this thread may run, with `reference` disabling non-bit-identical AVX-512
    /// F16/BF16 reductions so `CpuBackend::reference()` stays bit-exact with scalar.
    #[inline(always)]
    pub(crate) fn resolve_with<const CAPPED: bool>(reference: bool) -> Self {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = reference;
        Self {
            #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
            fma: crate::simd::fma::<CAPPED>(),
            #[cfg(target_arch = "x86_64")]
            avx512f: !reference && crate::simd::avx512::<CAPPED>(),
        }
    }

    /// Whether this selects the FMA compilation (a build with FMA has none to select).
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    #[inline(always)]
    pub(crate) fn fma(self) -> bool {
        self.fma
    }

    /// Dot product with 8 independent accumulators so the reduction isn't latency-bound.
    /// `mul_add` fuses each lane's multiply+add into one FMA (numerics policy: llama.cpp's f32
    /// dots are FMA too): attention's QK score and the F32-weight GEMM fallbacks.
    #[inline(always)]
    pub(crate) fn dot(self, a: &[f32], b: &[f32]) -> f32 {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: `resolve` set `fma` only after `simd::fma` found AVX2, FMA and F16C.
            return unsafe { dot_fma(a, b) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is part of every aarch64 target.
            unsafe { super::neon::dots::dot_f32(a, b) }
        }
        #[cfg(not(target_arch = "aarch64"))]
        dot_scalar(a, b)
    }

    /// `[dot(a, bs[0]), dot(a, bs[1]), …]`, each bit-identical to [`Dots::dot`]; computing `N`
    /// together gives the core `N` independent FMA chains to overlap.
    #[inline(always)]
    pub(crate) fn dot_n<const N: usize>(self, a: &[f32], bs: [&[f32]; N]) -> [f32; N] {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: as in `dot`.
            return unsafe { dot_n_fma(a, bs) };
        }
        dot_n_scalar(a, bs)
    }

    /// `[[dot(as[m], bs[n]) for n] for m]`, each bit-identical to [`Dots::dot`], sharing each
    /// `bs` chunk across the `M` rows of `as`.
    #[inline(always)]
    pub(crate) fn dot_mn<const M: usize, const N: usize>(
        self,
        a_s: [&[f32]; M],
        bs: [&[f32]; N],
    ) -> [[f32; N]; M] {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: as in `dot`.
            return unsafe { dot_mn_fma(a_s, bs) };
        }
        dot_mn_scalar(a_s, bs)
    }

    /// `Σ f16_weight·x` (weight is 2 bytes/elem). Uses 16-wide AVX-512F when enabled and not in
    /// reference mode; otherwise uses [`Dots::dot`]'s 8-lane order.
    #[inline(always)]
    pub(crate) fn dot_f16(self, w: &[u8], x: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.avx512f {
            // SAFETY: `resolve_with` set `avx512f` only after `simd::avx512` succeeded.
            return unsafe { dot_f16_avx512f(w, x) };
        }
        self.dot_f16_exact(w, x)
    }

    /// `Σ f16_weight·x` strictly in [`Dots::dot`]'s 8-lane order, bit-identical to `dot` on the
    /// widened row (used by in-place F16 KV attention to match `dot_n_f16` and widened F32).
    #[inline(always)]
    pub(crate) fn dot_f16_exact(self, w: &[u8], x: &[f32]) -> f32 {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: as in `dot`.
            return unsafe { dot_f16_fma(w, x) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON (`fcvtl`/`fcvtl2` + `vfmaq_f32`) is part of every aarch64 target.
            unsafe { super::neon::dots::dot_f16(w, x) }
        }
        #[cfg(not(target_arch = "aarch64"))]
        dot_f16_scalar(w, x)
    }

    /// [`Dots::dot_n`] over rows of f16 bytes (2 bytes per element, little-endian): the rows are
    /// widened on the fly, which is exact, so each value is bit-identical to `dot` on the widened
    /// row.
    #[inline(always)]
    pub(crate) fn dot_n_f16<const N: usize>(self, a: &[f32], bs: [&[u8]; N]) -> [f32; N] {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: as in `dot`.
            return unsafe { dot_n_f16_fma(a, bs) };
        }
        dot_n_f16_scalar(a, bs)
    }

    /// [`Dots::dot_mn`] over rows of f16 bytes (2 bytes per element, little-endian): each `bs`
    /// chunk is widened once and shared across all `M` rows of `a_s`. Widening is exact, so each
    /// value is bit-identical to `dot` on the widened row.
    #[inline(always)]
    pub(crate) fn dot_mn_f16<const M: usize, const N: usize>(
        self,
        a_s: [&[f32]; M],
        bs: [&[u8]; N],
    ) -> [[f32; N]; M] {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: as in `dot`.
            return unsafe { dot_mn_f16_fma(a_s, bs) };
        }
        dot_mn_f16_scalar(a_s, bs)
    }

    /// [`Dots::axpy`] with `v` a row of f16 bytes, widened on the fly (exact), so the result is
    /// bit-identical to `axpy` on the widened row.
    #[inline(always)]
    pub(crate) fn axpy_f16(self, o: &mut [f32], v: &[u8], s: f32) {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: as in `dot`.
            return unsafe { axpy_f16_fma(o, v, s) };
        }
        axpy_f16_scalar(o, v, s)
    }

    /// [`Dots::axpy_m`] with `v` a row of f16 bytes, widened once per chunk and shared across all
    /// `M` accumulators. Widening is exact, so each accumulator is bit-identical to `axpy` on the
    /// widened row.
    #[inline(always)]
    pub(crate) fn axpy_m_f16<const M: usize>(self, os: [&mut [f32]; M], v: &[u8], ss: [f32; M]) {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: as in `dot`.
            return unsafe { axpy_m_f16_fma(os, v, ss) };
        }
        axpy_m_f16_scalar(os, v, ss)
    }

    /// `Σ bf16_weight·x` (bf16 = top 16 bits of f32). Uses 16-wide AVX-512F when enabled and not
    /// in reference mode; in reference mode or below AVX-512, uses [`Dots::dot`]'s 8-lane order
    /// bit-identically.
    #[inline(always)]
    pub(crate) fn dot_bf16(self, w: &[u8], x: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.avx512f {
            // SAFETY: `resolve_with` set `avx512f` only after `simd::avx512` succeeded.
            return unsafe { dot_bf16_avx512f(w, x) };
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: as in `dot`.
            return unsafe { dot_bf16_fma(w, x) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON (`shll`/`shll2` + `vfmaq_f32`) is part of every aarch64 target.
            unsafe { super::neon::dots::dot_bf16(w, x) }
        }
        #[cfg(not(target_arch = "aarch64"))]
        dot_bf16_scalar(w, x)
    }

    /// `o[i] = v[i].mul_add(s, o[i])` for every `i`: a weighted row added into an accumulator,
    /// as attention's value sum and the hyper-connections write it. Each element is one fused
    /// multiply-add of its own, so any vector width gives the same bits.
    #[inline(always)]
    pub(crate) fn axpy(self, o: &mut [f32], v: &[f32], s: f32) {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: as in `dot`.
            return unsafe { axpy_fma(o, v, s) };
        }
        axpy_scalar(o, v, s)
    }

    /// `os[m][i] = v[i].mul_add(ss[m], os[m][i])` for every `m` and `i`, sharing each load of `v`
    /// across all `M` accumulators. Bit-identical to calling [`Dots::axpy`] on each accumulator.
    #[inline(always)]
    pub(crate) fn axpy_m<const M: usize>(self, os: [&mut [f32]; M], v: &[f32], ss: [f32; M]) {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: as in `dot`.
            return unsafe { axpy_m_fma(os, v, ss) };
        }
        axpy_m_scalar(os, v, ss)
    }

    /// `o[i] = v[i].mul_add(e[i], o[i])` for every `i` (all three of one length): an element-wise
    /// weighted sum, as `Op::CompressPool` accumulates its window. Independent lanes, like `axpy`.
    #[inline(always)]
    pub(crate) fn mul_add_into(self, o: &mut [f32], v: &[f32], e: &[f32]) {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: as in `dot`.
            return unsafe { mul_add_into_fma(o, v, e) };
        }
        mul_add_into_scalar(o, v, e)
    }

    /// `dst[i]` = the f16 bits of `src[i]`, as `half::f16::from_f32` gives them (the f16 KV cache
    /// write): eight at a time with F16C, on either kind of build.
    #[inline(always)]
    pub(crate) fn f16_from_f32(self, dst: &mut [u16], src: &[f32]) {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if self.fma {
            // SAFETY: as in `dot`.
            return unsafe { f16_from_f32_fma(dst, src) };
        }
        f16_from_f32_scalar(dst, src)
    }
}

/// `Σ f16_weight·x` (weight is 2 bytes/elem) with [`Dots::dot`]'s lane order, each chunk's eight
/// weights widened by `$widen` (exact, so every widening gives the same values).
macro_rules! dot_f16_body {
    ($w:ident, $x:ident, $widen:ident) => {{
        let n = $x.len();
        let chunks = n / 8;
        assert!(
            $w.len() >= 2 * n,
            "dot_f16: {} weight bytes for {n} elements",
            $w.len()
        );
        let mut acc = [0f32; 8];
        let (wc, _) = $w[..chunks * 16].as_chunks::<16>();
        let (xc, _) = $x[..chunks * 8].as_chunks::<8>();
        for (wb, xv) in wc.iter().zip(xc) {
            let wv = $widen(wb);
            for j in 0..8 {
                acc[j] = wv[j].mul_add(xv[j], acc[j]);
            }
        }
        let mut s: f32 = acc.iter().sum();
        for i in chunks * 8..n {
            s = half::f16::from_le_bytes([$w[i * 2], $w[i * 2 + 1]])
                .to_f32()
                .mul_add($x[i], s);
        }
        s
    }};
}

/// Eight little-endian f16 values widened to f32. With F16C in the build's target features one
/// `vcvtph2ps` does all eight; otherwise `half` converts them one at a time (testing for F16C
/// at run time each time, on a build without it). The widening is exact either way.
#[inline(always)]
fn widen8_f16(b: &[u8; 16]) -> [f32; 8] {
    #[cfg(all(target_arch = "x86_64", target_feature = "f16c"))]
    {
        use std::arch::x86_64::*;
        let mut out = [0f32; 8];
        // SAFETY: F16C is a target feature of this build, and `b` holds the 16 bytes read.
        unsafe {
            _mm256_storeu_ps(
                out.as_mut_ptr(),
                _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr().cast())),
            )
        };
        out
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON (`fcvtl`/`fcvtl2`) is part of every aarch64 target.
        unsafe { super::neon::dots::widen8_f16_array(b) }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "f16c"),
        target_arch = "aarch64"
    )))]
    std::array::from_fn(|j| half::f16::from_le_bytes([b[2 * j], b[2 * j + 1]]).to_f32())
}

/// [`widen8_f16`]'s F16C form, for the FMA compilation of a build without F16C.
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn widen8_f16c(b: &[u8; 16]) -> [f32; 8] {
    use std::arch::x86_64::*;
    let mut out = [0f32; 8];
    // SAFETY: `b` is the 16 bytes read and `out` the eight floats written.
    unsafe {
        _mm256_storeu_ps(
            out.as_mut_ptr(),
            _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr().cast())),
        );
    }
    out
}

/// [`Dots::dot_f16`]'s definition. A build with F16C (`target-cpu=native` here) widens each chunk
/// with one conversion; `half`'s per-element `to_f32` is not merged into one by the compiler, and
/// made the native dot three times slower than the baseline build's FMA tier.
#[cfg_attr(
    all(target_arch = "aarch64", not(test)),
    allow(dead_code, reason = "used on non-aarch64 targets and in aarch64 tests")
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn dot_f16_scalar(w: &[u8], x: &[f32]) -> f32 {
    dot_f16_body!(w, x, widen8_f16)
}

/// [`dot_f16_scalar`] compiled with FMA and F16C.
///
/// # Safety
/// The CPU must have AVX2, FMA and F16C ([`crate::simd::fma`]). No length is the caller's duty: the
/// body is the safe scalar form's, over checked chunks.
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_fma(w: &[u8], x: &[f32]) -> f32 {
    dot_f16_body!(w, x, widen8_f16c)
}

/// `[dot(a, widen(bs[0])), …]` over rows of f16 bytes, [`dot_n_scalar`]'s order: each row's chunk
/// is widened by `$widen` (exact), so every row gives [`Dots::dot`]'s bits on its widened values.
macro_rules! dot_n_f16_body {
    ($a:ident, $bs:ident, $n:ident, $widen:ident) => {{
        let len = $a.len();
        for b in &$bs {
            assert!(
                b.len() >= 2 * len,
                "dot_n_f16: {} bytes for {len} elements",
                b.len()
            );
        }
        let chunks = len / 8;
        let mut acc = [[0f32; 8]; $n];
        let (ac, _) = $a[..chunks * 8].as_chunks::<8>();
        for (c, av) in ac.iter().enumerate() {
            for (k, b) in $bs.iter().enumerate() {
                let bv = $widen(
                    b[c * 16..c * 16 + 16]
                        .first_chunk::<16>()
                        .expect("the slice has the array's length"),
                );
                for j in 0..8 {
                    acc[k][j] = av[j].mul_add(bv[j], acc[k][j]);
                }
            }
        }
        std::array::from_fn(|k| {
            let mut s: f32 = acc[k].iter().sum();
            for i in chunks * 8..len {
                s = $a[i].mul_add(
                    half::f16::from_le_bytes([$bs[k][i * 2], $bs[k][i * 2 + 1]]).to_f32(),
                    s,
                );
            }
            s
        })
    }};
}

/// [`Dots::dot_n_f16`]'s definition, widening as [`dot_f16_scalar`] does.
// per-call leaf, too small to probe (see docs/perf/playbook.md)
#[cfg_attr(feature = "profile", infr_prof::skip)]
#[inline]
pub fn dot_n_f16_scalar<const N: usize>(a: &[f32], bs: [&[u8]; N]) -> [f32; N] {
    dot_n_f16_body!(a, bs, N, widen8_f16)
}

/// [`dot_n_f16_scalar`] compiled with FMA and F16C.
///
/// # Safety
/// The CPU must have AVX2, FMA and F16C ([`crate::simd::fma`]). No length is the caller's duty: the
/// body is the safe scalar form's, over checked chunks.
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_n_f16_fma<const N: usize>(a: &[f32], bs: [&[u8]; N]) -> [f32; N] {
    dot_n_f16_body!(a, bs, N, widen8_f16c)
}

/// `[[dot(a_s[m], widen(bs[k])) for k] for m]` over rows of f16 bytes, widening each chunk of
/// `bs[k]` once and sharing it across all `M` rows of `a_s`.
macro_rules! dot_mn_f16_body {
    ($a_s:ident, $bs:ident, $m:ident, $n:ident, $widen:ident) => {{
        let len = $a_s.first().map_or(0, |a| a.len());
        for a in &$a_s {
            assert_eq!(a.len(), len, "dot_mn_f16: every a must have one length");
        }
        for b in &$bs {
            assert!(
                b.len() >= 2 * len,
                "dot_mn_f16: {} bytes for {len} elements",
                b.len()
            );
        }
        let chunks = len / 8;
        let mut acc = [[[0f32; 8]; $n]; $m];
        let a8: [&[[f32; 8]]; $m] = $a_s.map(|a| a[..chunks * 8].as_chunks::<8>().0);
        for c in 0..chunks {
            let bv: [[f32; 8]; $n] = std::array::from_fn(|k| {
                $widen(
                    $bs[k][c * 16..c * 16 + 16]
                        .first_chunk::<16>()
                        .expect("the slice has the array's length"),
                )
            });
            for m in 0..$m {
                let av = a8[m][c];
                for k in 0..$n {
                    for j in 0..8 {
                        acc[m][k][j] = av[j].mul_add(bv[k][j], acc[m][k][j]);
                    }
                }
            }
        }
        std::array::from_fn(|m| {
            std::array::from_fn(|k| {
                let mut s: f32 = acc[m][k].iter().sum();
                for i in chunks * 8..len {
                    s = $a_s[m][i].mul_add(
                        half::f16::from_le_bytes([$bs[k][i * 2], $bs[k][i * 2 + 1]]).to_f32(),
                        s,
                    );
                }
                s
            })
        })
    }};
}

/// [`Dots::dot_mn_f16`]'s definition, widening as [`dot_f16_scalar`] does.
// per-call leaf, too small to probe (see docs/perf/playbook.md)
#[cfg_attr(feature = "profile", infr_prof::skip)]
#[inline]
pub fn dot_mn_f16_scalar<const M: usize, const N: usize>(
    a_s: [&[f32]; M],
    bs: [&[u8]; N],
) -> [[f32; N]; M] {
    dot_mn_f16_body!(a_s, bs, M, N, widen8_f16)
}

/// [`dot_mn_f16_scalar`] compiled with FMA and F16C.
///
/// # Safety
/// The CPU must have AVX2, FMA and F16C ([`crate::simd::fma`]). No length is the caller's duty: the
/// body is the safe scalar form's, over checked chunks.
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_mn_f16_fma<const M: usize, const N: usize>(
    a_s: [&[f32]; M],
    bs: [&[u8]; N],
) -> [[f32; N]; M] {
    dot_mn_f16_body!(a_s, bs, M, N, widen8_f16c)
}

/// `o[i] = widen(v[i]).mul_add(s, o[i])` over a row of f16 bytes, [`axpy_scalar`]'s arithmetic
/// with the chunk widened by `$widen` (exact).
macro_rules! axpy_f16_body {
    ($o:ident, $v:ident, $s:ident, $widen:ident) => {{
        assert!(
            $v.len() >= 2 * $o.len(),
            "axpy_f16: {} bytes for {} elements",
            $v.len(),
            $o.len()
        );
        let (oc, ot) = $o.as_chunks_mut::<8>();
        let (vc, _) = $v[..oc.len() * 16].as_chunks::<16>();
        let vt = &$v[oc.len() * 16..];
        for (ob, vb) in oc.iter_mut().zip(vc) {
            let vv = $widen(vb);
            for j in 0..8 {
                ob[j] = vv[j].mul_add($s, ob[j]);
            }
        }
        for (i, o) in ot.iter_mut().enumerate() {
            let v = half::f16::from_le_bytes([vt[i * 2], vt[i * 2 + 1]]).to_f32();
            *o = v.mul_add($s, *o);
        }
    }};
}

/// [`Dots::axpy_f16`]'s definition.
#[inline]
pub fn axpy_f16_scalar(o: &mut [f32], v: &[u8], s: f32) {
    axpy_f16_body!(o, v, s, widen8_f16)
}

/// [`axpy_f16_scalar`] compiled with FMA and F16C.
///
/// # Safety
/// The CPU must have AVX2, FMA and F16C ([`crate::simd::fma`]). No length is the caller's duty: the
/// body is the safe scalar form's, over checked chunks.
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn axpy_f16_fma(o: &mut [f32], v: &[u8], s: f32) {
    axpy_f16_body!(o, v, s, widen8_f16c)
}

/// `os[m][i] = widen(v[i]).mul_add(ss[m], os[m][i])` over a row of f16 bytes, widening each
/// 8-element chunk once and sharing it across all `M` accumulators.
macro_rules! axpy_m_f16_body {
    ($os:ident, $v:ident, $ss:ident, $widen:ident) => {{
        let len = $os.first().map_or(0, |o| o.len());
        for o in &$os {
            assert_eq!(o.len(), len, "axpy_m_f16: every o must have one length");
        }
        assert!(
            $v.len() >= 2 * len,
            "axpy_m_f16: {} bytes for {len} elements",
            $v.len()
        );
        let n_chunks = len / 8;
        let (vc, _) = $v[..n_chunks * 16].as_chunks::<16>();
        let vt = &$v[n_chunks * 16..];
        for (c, vb) in vc.iter().enumerate() {
            let vv = $widen(vb);
            let base = c * 8;
            for (o, &s) in $os.iter_mut().zip(&$ss) {
                let ob: &mut [f32; 8] = (&mut o[base..base + 8])
                    .try_into()
                    .expect("the slice has the array's length");
                for j in 0..8 {
                    ob[j] = vv[j].mul_add(s, ob[j]);
                }
            }
        }
        let tail_base = n_chunks * 8;
        for i in 0..len - tail_base {
            let vv = half::f16::from_le_bytes([vt[i * 2], vt[i * 2 + 1]]).to_f32();
            for (o, &s) in $os.iter_mut().zip(&$ss) {
                o[tail_base + i] = vv.mul_add(s, o[tail_base + i]);
            }
        }
    }};
}

/// [`Dots::axpy_m_f16`]'s definition.
// per-call leaf, too small to probe (see docs/perf/playbook.md)
#[cfg_attr(feature = "profile", infr_prof::skip)]
#[inline]
pub fn axpy_m_f16_scalar<const M: usize>(mut os: [&mut [f32]; M], v: &[u8], ss: [f32; M]) {
    axpy_m_f16_body!(os, v, ss, widen8_f16)
}

/// [`axpy_m_f16_scalar`] compiled with FMA and F16C.
///
/// # Safety
/// The CPU must have AVX2, FMA and F16C ([`crate::simd::fma`]). No length is the caller's duty: the
/// body is the safe scalar form's, over checked chunks.
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn axpy_m_f16_fma<const M: usize>(
    mut os: [&mut [f32]; M],
    v: &[u8],
    ss: [f32; M],
) {
    axpy_m_f16_body!(os, v, ss, widen8_f16c)
}

/// `dst[i] = f16(src[i])` (the bits, round to nearest even, as `half::f16::from_f32`), eight at a
/// time where the build has F16C. Exhaustively equal to `half`'s software conversion on every
/// finite and infinite input; for a NaN see `f16_store_tests`.
#[inline]
pub fn f16_from_f32_scalar(dst: &mut [u16], src: &[f32]) {
    assert_eq!(dst.len(), src.len(), "f16_from_f32: lengths differ");
    #[cfg(all(target_arch = "x86_64", target_feature = "f16c"))]
    {
        let (dc, dt) = dst.as_chunks_mut::<8>();
        let (sc, st) = src.as_chunks::<8>();
        for (d, s) in dc.iter_mut().zip(sc) {
            *d = narrow8_f16(s);
        }
        for (d, &s) in dt.iter_mut().zip(st) {
            *d = half::f16::from_f32(s).to_bits();
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "f16c")))]
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = half::f16::from_f32(s).to_bits();
    }
}

/// Eight f32 values narrowed to f16 bits by one `vcvtps2ph` (round to nearest even).
#[cfg(all(target_arch = "x86_64", target_feature = "f16c"))]
#[inline(always)]
fn narrow8_f16(s: &[f32; 8]) -> [u16; 8] {
    use std::arch::x86_64::*;
    let mut out = [0u16; 8];
    // SAFETY: F16C is a target feature of this build; `s` and `out` are 8 lanes each.
    unsafe {
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(s.as_ptr()));
        _mm_storeu_si128(out.as_mut_ptr().cast(), h);
    }
    out
}

/// [`f16_from_f32_scalar`] for a build without F16C, on a CPU with it.
///
/// # Safety
/// The CPU must have AVX2, FMA and F16C ([`crate::simd::fma`]). No length is the caller's duty: the
/// lengths are asserted equal and every load and store is one eight-element chunk.
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn f16_from_f32_fma(dst: &mut [u16], src: &[f32]) {
    use std::arch::x86_64::*;
    assert_eq!(dst.len(), src.len(), "f16_from_f32: lengths differ");
    let (dc, dt) = dst.as_chunks_mut::<8>();
    let (sc, st) = src.as_chunks::<8>();
    for (d, s) in dc.iter_mut().zip(sc) {
        // SAFETY: `s` and `d` are eight-element chunks: the 32 bytes read and the 16 written.
        unsafe {
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(s.as_ptr()));
            _mm_storeu_si128(d.as_mut_ptr().cast(), h);
        }
    }
    for (d, &s) in dt.iter_mut().zip(st) {
        *d = half::f16::from_f32(s).to_bits();
    }
}

fma_twin! {
    /// [`Dots::dot_bf16`]'s definition.
    #[cfg_attr(
        all(target_arch = "aarch64", not(test)),
        allow(dead_code, reason = "used on non-aarch64 targets and in aarch64 tests")
    )]
    #[cfg_attr(feature = "profile", infr_prof::instrument)]
    fn dot_bf16_scalar / dot_bf16_fma (w: &[u8], x: &[f32]) -> f32 {
        let mut acc = [0f32; 8];
        let n = x.len();
        let chunks = n / 8;
        let (wc, _) = w[..chunks * 16].as_chunks::<16>();
        let (xc, _) = x[..chunks * 8].as_chunks::<8>();
        for (wb, xv) in wc.iter().zip(xc) {
            for j in 0..8 {
                let wv = f32::from_bits((u16::from_le_bytes([wb[2 * j], wb[2 * j + 1]]) as u32) << 16);
                acc[j] = wv.mul_add(xv[j], acc[j]);
            }
        }
        let mut s: f32 = acc.iter().sum();
        for i in chunks * 8..n {
            let wv = f32::from_bits((u16::from_le_bytes([w[i * 2], w[i * 2 + 1]]) as u32) << 16);
            s = wv.mul_add(x[i], s);
        }
        s
    }
}

fma_twin! {
    /// [`Dots::dot`]'s definition.
    #[inline]
    #[cfg_attr(feature = "profile", infr_prof::instrument)]
    fn dot_scalar / dot_fma (a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len(), "dot: a and b must have equal length");
        let n = a.len().min(b.len());
        let chunks = n / 8;
        let mut acc = [0f32; 8];
        for c in 0..chunks {
            let base = c * 8;
            for (j, ac) in acc.iter_mut().enumerate() {
                *ac = a[base + j].mul_add(b[base + j], *ac);
            }
        }
        let mut s: f32 = acc.iter().sum();
        for i in chunks * 8..n {
            s = a[i].mul_add(b[i], s);
        }
        s
    }
}

fma_twin! {
    /// [`Dots::dot_n`]'s definition.
    // per-call leaf, too small to probe (see docs/perf/playbook.md)
    #[cfg_attr(feature = "profile", infr_prof::skip)]
    #[inline]
    fn dot_n_scalar / dot_n_fma <const N: usize> (a: &[f32], bs: [&[f32]; N]) -> [f32; N] {
        let n = a.len();
        for b in &bs {
            assert_eq!(b.len(), n, "dot_n: every b must have a's length");
        }
        let chunks = n / 8;
        let mut acc = [[0f32; 8]; N];
        for c in 0..chunks {
            let base = c * 8;
            let av = &a[base..base + 8];
            for (k, b) in bs.iter().enumerate() {
                let bv = &b[base..base + 8];
                for (j, ac) in acc[k].iter_mut().enumerate() {
                    *ac = av[j].mul_add(bv[j], *ac);
                }
            }
        }
        std::array::from_fn(|k| {
            let mut s: f32 = acc[k].iter().sum();
            for i in chunks * 8..n {
                s = a[i].mul_add(bs[k][i], s);
            }
            s
        })
    }
}

fma_twin! {
    /// [`Dots::dot_mn`]'s definition.
    // per-call leaf, too small to probe (see docs/perf/playbook.md)
    #[cfg_attr(feature = "profile", infr_prof::skip)]
    #[inline]
    fn dot_mn_scalar / dot_mn_fma <const M: usize, const N: usize> (
        a_s: [&[f32]; M],
        bs: [&[f32]; N],
    ) -> [[f32; N]; M] {
        let n = bs.first().map_or(0, |b| b.len());
        for v in a_s.iter().chain(&bs) {
            assert_eq!(v.len(), n, "dot_mn: every vector must have one length");
        }
        let chunks = n / 8;
        let mut acc = [[[0f32; 8]; N]; M];
        let a8: [&[[f32; 8]]; M] = a_s.map(|a| a[..chunks * 8].as_chunks::<8>().0);
        let b8: [&[[f32; 8]]; N] = bs.map(|b| b[..chunks * 8].as_chunks::<8>().0);
        for c in 0..chunks {
            let bv: [[f32; 8]; N] = std::array::from_fn(|k| b8[k][c]);
            for m in 0..M {
                let av = a8[m][c];
                for k in 0..N {
                    for j in 0..8 {
                        acc[m][k][j] = av[j].mul_add(bv[k][j], acc[m][k][j]);
                    }
                }
            }
        }
        std::array::from_fn(|m| {
            std::array::from_fn(|k| {
                let mut s: f32 = acc[m][k].iter().sum();
                for i in chunks * 8..n {
                    s = a_s[m][i].mul_add(bs[k][i], s);
                }
                s
            })
        })
    }
}

fma_twin! {
    /// [`Dots::axpy`]'s definition, as a plain loop.
    #[inline]
    fn axpy_scalar / axpy_fma (o: &mut [f32], v: &[f32], s: f32) {
        debug_assert_eq!(o.len(), v.len(), "axpy: o and v must have one length");
        for (o, &v) in o.iter_mut().zip(v) {
            *o = v.mul_add(s, *o);
        }
    }
}

fma_twin! {
    /// [`Dots::axpy_m`]'s definition: one load of each 8-element chunk of `v` shared across `M`
    /// accumulators.
    // per-call leaf, too small to probe (see docs/perf/playbook.md)
    #[cfg_attr(feature = "profile", infr_prof::skip)]
    #[inline]
    fn axpy_m_scalar / axpy_m_fma <const M: usize> (
        os: [&mut [f32]; M],
        v: &[f32],
        ss: [f32; M],
    ) {
        let len = v.len();
        for o in &os {
            assert_eq!(o.len(), len, "axpy_m: every o must have v's length");
        }
        let mut os = os;
        let (vc, vt) = v.as_chunks::<8>();
        let n_chunks = vc.len();
        for (c, vv) in vc.iter().enumerate() {
            let base = c * 8;
            for (o, &s) in os.iter_mut().zip(&ss) {
                let ob: &mut [f32; 8] = (&mut o[base..base + 8])
                    .try_into()
                    .expect("the slice has the array's length");
                for j in 0..8 {
                    ob[j] = vv[j].mul_add(s, ob[j]);
                }
            }
        }
        let tail_base = n_chunks * 8;
        for (i, &vv) in vt.iter().enumerate() {
            for (o, &s) in os.iter_mut().zip(&ss) {
                o[tail_base + i] = vv.mul_add(s, o[tail_base + i]);
            }
        }
    }
}

fma_twin! {
    /// [`Dots::mul_add_into`]'s definition.
    #[inline]
    fn mul_add_into_scalar / mul_add_into_fma (o: &mut [f32], v: &[f32], e: &[f32]) {
        assert!(o.len() == v.len() && o.len() == e.len(), "mul_add_into: lengths differ");
        for ((o, &v), &e) in o.iter_mut().zip(v).zip(e) {
            *o = v.mul_add(e, *o);
        }
    }
}

/// 16-wide AVX-512F F16 dot product (`vcvtph2ps` + `vfmadd231ps`), 4× unrolled across 64 elements
/// per iteration with a 16-wide remainder loop and scalar FMA tail.
///
/// # Safety
/// The CPU must have AVX-512F ([`crate::simd::avx512`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot_f16_avx512f(w: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = x.len();
    assert!(
        w.len() >= 2 * n,
        "dot_f16: {} weight bytes for {n} elements",
        w.len()
    );

    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    let mut i = 0usize;
    let wp = w.as_ptr();
    let xp = x.as_ptr();

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` and `w.len() >= 2 * n`, so all 128 weight bytes and 64 f32
        // activations are within bounds.
        unsafe {
            let w0 = _mm512_cvtph_ps(_mm256_loadu_si256(wp.add(i * 2).cast()));
            let w1 = _mm512_cvtph_ps(_mm256_loadu_si256(wp.add((i + 16) * 2).cast()));
            let w2 = _mm512_cvtph_ps(_mm256_loadu_si256(wp.add((i + 32) * 2).cast()));
            let w3 = _mm512_cvtph_ps(_mm256_loadu_si256(wp.add((i + 48) * 2).cast()));
            let x0 = _mm512_loadu_ps(xp.add(i));
            let x1 = _mm512_loadu_ps(xp.add(i + 16));
            let x2 = _mm512_loadu_ps(xp.add(i + 32));
            let x3 = _mm512_loadu_ps(xp.add(i + 48));
            acc0 = _mm512_fmadd_ps(w0, x0, acc0);
            acc1 = _mm512_fmadd_ps(w1, x1, acc1);
            acc2 = _mm512_fmadd_ps(w2, x2, acc2);
            acc3 = _mm512_fmadd_ps(w3, x3, acc3);
        }
        i += 64;
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and `w.len() >= 2 * n`.
        unsafe {
            let wv = _mm512_cvtph_ps(_mm256_loadu_si256(wp.add(i * 2).cast()));
            let xv = _mm512_loadu_ps(xp.add(i));
            acc0 = _mm512_fmadd_ps(wv, xv, acc0);
        }
        i += 16;
    }

    let sum01 = _mm512_add_ps(acc0, acc1);
    let sum23 = _mm512_add_ps(acc2, acc3);
    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(sum01, sum23));

    for idx in i..n {
        sum = half::f16::from_le_bytes([w[idx * 2], w[idx * 2 + 1]])
            .to_f32()
            .mul_add(x[idx], sum);
    }
    sum
}

/// 16-wide AVX-512F BF16 dot product (`vpmovzxwd` + `vpslld 16` + `vfmadd231ps`), 4× unrolled
/// across 64 elements per iteration with a 16-wide remainder loop and scalar FMA tail.
///
/// # Safety
/// The CPU must have AVX-512F ([`crate::simd::avx512`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot_bf16_avx512f(w: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = x.len();
    assert!(
        w.len() >= 2 * n,
        "dot_bf16: {} weight bytes for {n} elements",
        w.len()
    );

    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    let mut i = 0usize;
    let wp = w.as_ptr();
    let xp = x.as_ptr();

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` and `w.len() >= 2 * n`.
        unsafe {
            let w0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(wp.add(i * 2).cast()),
            )));
            let w1 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(wp.add((i + 16) * 2).cast()),
            )));
            let w2 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(wp.add((i + 32) * 2).cast()),
            )));
            let w3 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(wp.add((i + 48) * 2).cast()),
            )));
            let x0 = _mm512_loadu_ps(xp.add(i));
            let x1 = _mm512_loadu_ps(xp.add(i + 16));
            let x2 = _mm512_loadu_ps(xp.add(i + 32));
            let x3 = _mm512_loadu_ps(xp.add(i + 48));
            acc0 = _mm512_fmadd_ps(w0, x0, acc0);
            acc1 = _mm512_fmadd_ps(w1, x1, acc1);
            acc2 = _mm512_fmadd_ps(w2, x2, acc2);
            acc3 = _mm512_fmadd_ps(w3, x3, acc3);
        }
        i += 64;
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and `w.len() >= 2 * n`.
        unsafe {
            let wv = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(wp.add(i * 2).cast()),
            )));
            let xv = _mm512_loadu_ps(xp.add(i));
            acc0 = _mm512_fmadd_ps(wv, xv, acc0);
        }
        i += 16;
    }

    let sum01 = _mm512_add_ps(acc0, acc1);
    let sum23 = _mm512_add_ps(acc2, acc3);
    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(sum01, sum23));

    for idx in i..n {
        let wv = f32::from_bits((u16::from_le_bytes([w[idx * 2], w[idx * 2 + 1]]) as u32) << 16);
        sum = wv.mul_add(x[idx], sum);
    }
    sum
}
