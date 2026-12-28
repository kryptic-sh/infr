//! Interleaved 8-row weight packs (Q4_K, Q6_K) for the VNNI GEMM path, and the GEMM kernels
//! that consume them — the (layer, expert) repack-cache payload.
#[cfg(target_arch = "x86_64")]
use crate::kernels::{Q4K_BYTES, Q4K_D, Q4K_MIN, Q5K_BYTES, Q5K_D, Q5K_MIN, Q6K_BYTES, Q6K_D};
#[cfg(target_arch = "x86_64")]
use crate::pool::SendPtr;
#[cfg(target_arch = "x86_64")]
use crate::quant::Q8;
pub use infr_core::config::PackedTile;
use infr_core::tensor::DType;
#[cfg(target_arch = "x86_64")]
use infr_gguf::dequant::{k4, rdf16};
use std::collections::HashMap;
#[cfg(target_arch = "x86_64")]
use std::marker::PhantomData;
use std::sync::Arc;

/// Identity of one cached pack: `(buffer uid, byte offset within that buffer, byte length)`.
///
/// The uid — not the slice's ADDRESS — is what makes this key sound. A pack cache outlives the
/// weights it was built from (the same `CpuBackend` survives a serve model reload), and both an
/// allocator and an mmap hand the same address out again afterwards, so an address key returns a
/// pack built from a different weight of equal length: plausible numbers, no error. See
/// `CpuBuffer::uid`.
pub type PackKey = (u64, usize, usize);

/// `(entries keyed by [`PackKey`], total cached bytes)` — see `repack_cache`'s doc.
pub type RepackCacheState = (HashMap<PackKey, Arc<Q4kPack>>, usize);

/// Insert `pack` under `key` if still absent, then return the *resident* `Arc` — the caller holds
/// the cache lock. This closes the check-then-insert race in `q4k_pack_for`: the lock drops
/// between the fast-path miss and the (expensive) build, so a second thread may have inserted
/// the same key meanwhile. Re-checking under the lock means only the first insertion counts the
/// bytes (against `budget`) and only one entry lands — the loser returns the winner's pack and drops
/// its own build. Byte accounting happens ONLY on a genuine insert.
#[cfg_attr(
    not(target_arch = "x86_64"),
    allow(
        dead_code,
        reason = "only x86-64 code uses it in the library; the tests use it everywhere"
    )
)]
pub fn cache_insert_if_absent<P>(
    state: &mut (HashMap<PackKey, Arc<P>>, usize),
    key: PackKey,
    pack: Arc<P>,
    bytes: usize,
    budget: usize,
) -> Arc<P> {
    if let Some(p) = state.0.get(&key) {
        return p.clone();
    }
    if state.1 + bytes <= budget {
        state.1 += bytes;
        state.0.insert(key, pack.clone());
    }
    pack
}

// Only the x86 ilv kernels read these — plain data everywhere else (aarch64 CI builds with
// -D warnings, so the not-x86 dead-code must be explicitly allowed rather than cfg'd away:
// the types appear in cross-target signatures like `expert_gemm_range`).
/// The interleaved-x8 Q4_K layout (AVX512-VNNI) is the ggml `block_q4_Kx8` idea applied per call:
/// the 8 weight rows' expanded nibbles are INTERLEAVED per (super-block, sub-block, 8-byte group)
/// so one contiguous zmm load carries the SAME 8 activation positions of ALL 8 rows (qword lane i
/// = row i), and the activation qword is broadcast once. Per sub-block that's 4 dpbusd + ONE
/// hadd + ONE mullo for all 8 rows — vs the flat batch8's 8 dpbusd + 16 mullo + per-row hadds —
/// and every weight byte the inner loop touches is sequential.
///
/// `_mm256_hadd_epi32(lo, hi)` yields per-row sums in the fixed permutation [0,1,4,5,2,3,6,7]
/// (its 128-bit-lane semantics); scales are pre-permuted to match and lanes un-permute only at
/// the per-super-block extraction. Bit-identical to the scalar single-row kernel: the integer
/// sums are exact regardless of association, and the per-(row, super-block) f32 expression and
/// its accumulation order are unchanged.
///
/// One 8-output-row group of a Q4_K weight bank in that form: `ilv` is the byte-interleaved
/// nibble expansion, the metadata arrays are PERM-lane-ordered per (super-block, sub-block) so
/// the GEMM can `loadu` them straight into vectors. Cacheable: building this is the per-call
/// repack cost the (layer, expert) cache eliminates (ggml pays it once at load via its
/// `block_q4_Kx8` buffers; we pay it once per cached expert).
#[cfg_attr(
    not(target_arch = "x86_64"),
    expect(dead_code, reason = "only the x86-64 packed GEMM packs weights")
)]
#[derive(Default)]
pub struct Q4kPackGroup {
    ilv: Vec<u8>, // [nb * 2048]
    // Pair-duplicated sub-block scales in dpbusd lane order (lanes 2i, 2i+1 = row i): the GEMM
    // scales each sub-block's 16-lane accumulator with ONE 512-bit mullo and adds vertically,
    // deferring the pair-merge to once per SUPER-block (the hadd then lands in PERM order).
    // [nb * 8 subs * 16 lanes].
    sc16: Vec<i32>,
    msc: Vec<i32>,  // [nb * 8 subs * 8 lanes], PERM order
    d: Vec<f32>,    // [nb * 8 lanes], PERM order
    dmin: Vec<f32>, // [nb * 8 lanes], PERM order
}

/// A whole Q4_K weight bank (e.g. one MoE expert's fused gate_up) packed as full 8-row groups —
/// `out_f % 8` tail rows are NOT packed (callers run them through the per-row kernel).
#[cfg_attr(
    not(target_arch = "x86_64"),
    expect(dead_code, reason = "only the x86-64 packed GEMM packs weights")
)]
pub struct Q4kPack {
    pub(crate) groups: Vec<Q4kPackGroup>,
    pub(crate) nb: usize,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Q4kPack {
    #[cfg_attr(
        not(target_arch = "x86_64"),
        expect(dead_code, reason = "only the x86-64 packed GEMM packs weights")
    )]
    pub(crate) fn bytes(&self) -> usize {
        self.groups
            .iter()
            .map(|g| {
                g.ilv.len() + (g.sc16.len() + g.msc.len()) * 4 + (g.d.len() + g.dmin.len()) * 4
            })
            .sum()
    }
}

/// Build the pack for `wbytes` (a `[out_f, in_f]` Q4_K bank). AVX2 is enough for the expansion.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: rows and blocks are cut with checked
/// slicing.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub unsafe fn q4k_pack(wbytes: &[u8], in_f: usize, out_f: usize) -> Q4kPack {
    let nb = in_f / 256;
    let bpr = wbytes.len() / out_f;
    let groups = (0..out_f / 8)
        .map(|g| {
            let mut pg = Q4kPackGroup::default();
            let rows = std::array::from_fn(|i| &wbytes[(g * 8 + i) * bpr..(g * 8 + i + 1) * bpr]);
            // SAFETY: `q4k_pack_group_into` needs AVX2, which this fn has, and no more.
            unsafe { q4k_pack_group_into(&mut pg, DType::Q4K, rows, nb) };
            pg
        })
        .collect();
    Q4kPack { groups, nb }
}

// The 4 × 32 code bytes `q4k_pack_group_into` loads are inside both formats' blocks.
#[cfg(target_arch = "x86_64")]
const _: () = assert!(Q4K_BYTES - 16 >= 128);
#[cfg(target_arch = "x86_64")]
const _: () = assert!(Q5K_BYTES - 48 >= 128);

/// Fill `pg` with the pack of eight Q4_K or Q5_K (`dt`) weight rows of `nb` super-blocks each,
/// reusing its allocations: the prefill paths pack each 8-row group per call into a per-thread
/// scratch group instead of caching the whole weight. Q5_K shares Q4_K's scale/min layout and
/// f32 expression and differs only in its codes (0..31, the fifth bit from `qh`), which
/// `dpbusd` takes as they are — so both run the same GEMM.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: every block is cut from its row with
/// checked slicing, and the loads are inside the code bytes, whose length rests on the assertions
/// on `Q4K_BYTES` and `Q5K_BYTES` above; `qh` on the literal `blk[16..48]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub unsafe fn q4k_pack_group_into(pg: &mut Q4kPackGroup, dt: DType, rows: [&[u8]; 8], nb: usize) {
    use std::arch::x86_64::*;
    const PERM: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    let mut tmp = [[0u8; 256]; 8];
    let mut sc_rows = [[0u32; 8]; 8];
    let mut m_rows = [[0u32; 8]; 8];
    let mut d_rows = [0f32; 8];
    let mut dmin_rows = [0f32; 8];
    // Every element below is overwritten, so a resize (not a zero fill) is enough.
    pg.ilv.resize(nb * 2048, 0);
    pg.sc16.resize(nb * 128, 0);
    pg.msc.resize(nb * 64, 0);
    pg.d.resize(nb * 8, 0.0);
    pg.dmin.resize(nb * 8, 0.0);
    // Both formats' scales are read at Q4_K's offsets.
    const { assert!(Q5K_D == Q4K_D && Q5K_MIN == Q4K_MIN) };
    let bsz = match dt {
        DType::Q4K => Q4K_BYTES,
        DType::Q5K => Q5K_BYTES,
        _ => panic!("q4k_pack_group_into: {dt:?} is not Q4_K or Q5_K"),
    };
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives. Each store is
    // inside the 256-byte array `tmp[i]`, at `k * 64` or `k * 64 + 32` with `k < 4`.
    unsafe {
        for b in 0..nb {
            for i in 0..8 {
                let blk = &rows[i][b * bsz..b * bsz + bsz];
                d_rows[i] = rdf16(&blk[Q4K_D..Q4K_D + 2]);
                dmin_rows[i] = rdf16(&blk[Q4K_MIN..Q4K_MIN + 2]);
                let scales = &blk[4..16];
                for s in 0..8usize {
                    let (sc, mv) = k4(s, scales);
                    sc_rows[i][s] = sc;
                    m_rows[i][s] = mv;
                }
                // Codes in element order: chunk k's 32 low nibbles, then its 32 high nibbles.
                let qs = if bsz == Q4K_BYTES {
                    &blk[16..Q4K_BYTES]
                } else {
                    &blk[48..Q5K_BYTES]
                };
                for k in 0..4usize {
                    let nibs = _mm256_loadu_si256(qs[k * 32..].as_ptr() as *const __m256i);
                    let lo = _mm256_and_si256(nibs, mask_lo);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(nibs, 4), mask_lo);
                    _mm256_storeu_si256(tmp[i][k * 64..].as_mut_ptr() as *mut __m256i, lo);
                    _mm256_storeu_si256(tmp[i][k * 64 + 32..].as_mut_ptr() as *mut __m256i, hi);
                }
                if bsz == Q5K_BYTES {
                    // Q5_K's fifth bit: bit 2k of qh[l] for chunk k's low half, bit 2k+1 for its
                    // high half (`dequantize_row_q5_K`'s u1/u2 masks).
                    // Per byte: (qh & bit) == bit gives 0xFF or 0, masked down to the 0x10 it adds.
                    let qh = _mm256_loadu_si256(blk[16..48].as_ptr() as *const __m256i);
                    let b16 = _mm256_set1_epi8(0x10);
                    for k in 0..4usize {
                        for (half, bit) in [(0usize, 1u8 << (2 * k)), (32, 2u8 << (2 * k))] {
                            let m = _mm256_set1_epi8(bit as i8);
                            let hi = _mm256_and_si256(
                                _mm256_cmpeq_epi8(_mm256_and_si256(qh, m), m),
                                b16,
                            );
                            let dst = tmp[i][k * 64 + half..].as_mut_ptr() as *mut __m256i;
                            _mm256_storeu_si256(dst, _mm256_or_si256(_mm256_loadu_si256(dst), hi));
                        }
                    }
                }
            }
            for (j, &row) in PERM.iter().enumerate() {
                pg.d[b * 8 + j] = d_rows[row];
                pg.dmin[b * 8 + j] = dmin_rows[row];
            }
            for st in 0..8usize {
                for (j, &row) in PERM.iter().enumerate() {
                    pg.msc[b * 64 + st * 8 + j] = m_rows[row][st] as i32;
                }
                for i in 0..8usize {
                    pg.sc16[b * 128 + st * 16 + 2 * i] = sc_rows[i][st] as i32;
                    pg.sc16[b * 128 + st * 16 + 2 * i + 1] = sc_rows[i][st] as i32;
                }
                for gg in 0..4usize {
                    let dst = &mut pg.ilv
                        [b * 2048 + st * 256 + gg * 64..b * 2048 + st * 256 + gg * 64 + 64];
                    for i in 0..8 {
                        dst[i * 8..i * 8 + 8]
                            .copy_from_slice(&tmp[i][st * 32 + gg * 8..st * 32 + gg * 8 + 8]);
                    }
                }
            }
        }
    }
}

/// Where a GEMM over 8-row groups stores its results: output row `o`, token `r` lands at
/// `o * o_stride + r * r_stride` of a buffer of `len` floats. The o-major form is a group's own
/// `[8, m]` column block; the row-major form writes straight into a Linear's `[m, out_f]` output,
/// which saves the transpose pass a column block needs afterwards.
///
/// It holds the buffer's `&'a mut` borrow, so the buffer outlives it and nothing else touches
/// the buffer meanwhile. It is `Copy` so a pool job's tasks can each hold one; what keeps
/// those copies from racing is the contract on [`Self::store8`].
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct GemmOut<'a> {
    ptr: SendPtr<f32>,
    len: usize,
    o_stride: usize,
    r_stride: usize,
    _buf: PhantomData<&'a mut [f32]>,
}

#[cfg(target_arch = "x86_64")]
impl<'a> GemmOut<'a> {
    /// `buf[o * m + r]` — one group's `[8, m]` block (or a whole o-major output).
    pub(crate) fn o_major(buf: &'a mut [f32], m: usize) -> Self {
        GemmOut {
            ptr: SendPtr::new(buf.as_mut_ptr()),
            len: buf.len(),
            o_stride: m,
            r_stride: 1,
            _buf: PhantomData,
        }
    }

    /// `buf[r * out_f + o]` — a row-major `[m, out_f]` output.
    pub(crate) fn row_major(buf: &'a mut [f32], out_f: usize) -> Self {
        GemmOut {
            ptr: SendPtr::new(buf.as_mut_ptr()),
            len: buf.len(),
            o_stride: 1,
            r_stride: out_f,
            _buf: PhantomData,
        }
    }

    /// The same output seen from token `r0` on: its token `r` is this one's `r0 + r`, so a GEMM
    /// over a block of tokens that starts at `r0` stores where a GEMM over all of them would.
    pub(crate) fn tokens_from(self, r0: usize) -> Self {
        let skip = r0 * self.r_stride;
        assert!(skip <= self.len, "GemmOut: token {r0} is past the end");
        GemmOut {
            // SAFETY: `skip <= len`, so the offset pointer stays inside (or one past) the buffer.
            ptr: SendPtr::new(unsafe { self.ptr.get().add(skip) }),
            len: self.len - skip,
            ..self
        }
    }

    /// Store one token's eight results, given in PERM lane order, at rows `o0..o0 + 8`.
    ///
    /// # Safety
    /// No other copy of this `GemmOut` may write the same `(o, r)` elements concurrently
    /// (callers split work by 8-row group). The bounds are checked here.
    #[inline]
    unsafe fn store8(&self, o0: usize, r: usize, lanes: [f32; 8]) {
        const PERM: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];
        let last = (o0 + 7) * self.o_stride + r * self.r_stride;
        assert!(
            last < self.len,
            "GemmOut: rows {o0}..+8 of token {r} are out of bounds"
        );
        // SAFETY: `last < len` is asserted above and no index exceeds `last`; no other copy
        // writes these elements (# Safety).
        unsafe {
            for (j, &row) in PERM.iter().enumerate() {
                *self
                    .ptr
                    .get()
                    .add((o0 + row) * self.o_stride + r * self.r_stride) = lanes[j];
            }
        }
    }

    /// Add `vals[j]` to the result at row `o0 + j` of token `r`, for every `j` (in natural row
    /// order, unlike [`Self::store8`]'s lanes): the sparse activation parts' share
    /// (`crate::kernels::HiBatch`), added after the group's results are stored.
    ///
    /// # Safety
    /// As [`Self::store8`]: no other copy of this `GemmOut` may touch the same `(o, r)` elements
    /// concurrently. The bounds are checked here.
    #[inline]
    pub(crate) unsafe fn add8(&self, o0: usize, r: usize, vals: &[f32; 8]) {
        let last = (o0 + 7) * self.o_stride + r * self.r_stride;
        assert!(
            last < self.len,
            "GemmOut: rows {o0}..+8 of token {r} are out of bounds"
        );
        // SAFETY: `last < len` is asserted above and no index exceeds `last`; no other copy
        // touches these elements (# Safety).
        unsafe {
            for (j, &v) in vals.iter().enumerate() {
                *self
                    .ptr
                    .get()
                    .add((o0 + j) * self.o_stride + r * self.r_stride) += v;
            }
        }
    }

    /// Fold a fused residual `res` into `(o, r)` using the exact operand order `dst_is_a`
    /// selects (`val + res` when `true`, `res + val` when `false`).
    ///
    /// # Safety
    /// As [`Self::store8`]: no other copy of this `GemmOut` may touch `(o, r)` concurrently.
    /// Bounds are checked here.
    #[inline]
    pub(crate) unsafe fn add_ordered_at(&self, o: usize, r: usize, res: f32, dst_is_a: bool) {
        let idx = o * self.o_stride + r * self.r_stride;
        assert!(idx < self.len, "GemmOut: ({o}, {r}) is out of bounds");
        // SAFETY: `idx < self.len` is asserted above; no other copy touches this element.
        unsafe {
            let p = self.ptr.get().add(idx);
            *p = crate::exec::add_ordered(*p, res, dst_is_a);
        }
    }
}

/// The bytes one packed 8-row group of `nb` super-blocks holds ([`Q4kPackGroup`] for Q4_K and
/// Q5_K, [`Q6kPackGroup`] for Q6_K): what a GEMM task keeps in cache per group while its token
/// blocks pass over it.
pub fn packed_group_bytes(dt: DType, nb: usize) -> usize {
    match dt {
        // ilv, sc16 and msc, then d and dmin.
        DType::Q4K | DType::Q5K => nb * (2048 + 4 * (128 + 64) + 4 * (8 + 8)),
        // ilv and sc16, then d.
        DType::Q6K => nb * (2048 + 4 * 256 + 4 * 8),
        _ => panic!("packed_group_bytes: {dt:?} has no packed GEMM"),
    }
}

/// Fewest tokens for which the packed GEMM beats the per-row batch kernels, per dtype: below it,
/// packing an 8-row group costs more than it saves. Q6_K wins only from a few tokens on; Q4_K and
/// Q5_K (its fifth bit expanded in AVX2) win at every count.
// The packed GEMM, whose routes read it, is x86-64 only.
#[cfg_attr(
    not(target_arch = "x86_64"),
    allow(
        dead_code,
        reason = "only x86-64 code uses it in the library; the tests use it everywhere"
    )
)]
pub const Q6K_PACKED_MIN_TOKENS: usize = 3;

/// [`Q6K_PACKED_MIN_TOKENS`] by dtype: the packed GEMM's break-even token count (1 = always).
#[cfg_attr(
    not(target_arch = "x86_64"),
    allow(
        dead_code,
        reason = "only x86-64 code uses it in the library; the tests use it everywhere"
    )
)]
pub fn packed_min_tokens(dt: DType) -> usize {
    match dt {
        DType::Q6K => Q6K_PACKED_MIN_TOKENS,
        _ => 1,
    }
}

/// The widest token tile the packed GEMM runs: each 64-byte weight load of a pass over a packed
/// group feeds up to this many independent dpbusd chains, and `with_width!` has an arm for every
/// width from one to it. Every [`PackedTile`] must fit (checked below, at compile time). Defined
/// on every arch because the route tests size their token counts past it, so every tile width
/// also runs a remainder.
pub const MAX_TILE_TOKENS: usize = 8;

// A `PackedTile` wider than `MAX_TILE_TOKENS` fails the build here, rather than reaching
// `with_width!`'s unreachable arm at run time.
const _: () = {
    let mut i = 0;
    while i < PackedTile::ALL.len() {
        assert!(PackedTile::ALL[i].tokens() <= MAX_TILE_TOKENS);
        i += 1;
    }
};

/// The packed GEMM's token tile when `kernels.cpu.packed_tile` is unset (`docs/perf/cpu.md`,
/// "Packed GEMM token tiles"). A wider tile reads a packed group fewer times per token.
pub const DEFAULT_PACKED_TILE: PackedTile = PackedTile::T8;

/// Expands `$f::<W>(args)` for the const width `W` equal to the runtime `$w`, 1 to
/// [`MAX_TILE_TOKENS`]: one arm per width, so raising that bound means adding arms here.
#[cfg(target_arch = "x86_64")]
macro_rules! with_width {
    ($w:expr, $f:ident($($a:expr),* $(,)?)) => {
        match $w {
            1 => $f::<1>($($a),*),
            2 => $f::<2>($($a),*),
            3 => $f::<3>($($a),*),
            4 => $f::<4>($($a),*),
            5 => $f::<5>($($a),*),
            6 => $f::<6>($($a),*),
            7 => $f::<7>($($a),*),
            8 => $f::<8>($($a),*),
            w => unreachable!("no {w}-token tile"),
        }
    };
}

/// [`q4k_gemm_group_out`]'s core for `T` tokens at once, returning each token's eight sums in
/// PERM lane order. Per token the integer sums and the f32 sequence are exactly the
/// single-token form's (integer arithmetic is exact in any order), so results are bit-identical
/// to it.
///
/// # Safety
/// The CPU must have AVX-512BW and AVX-512 VNNI. No length is the caller's duty: the `assert!`s at
/// the top bound the pack and every activation for `nb` super-blocks, and the offsets taken inside
/// them are the pack's literal layout.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[inline]
unsafe fn q4k_gemm_tile<const T: usize>(
    pg: &Q4kPackGroup,
    nb: usize,
    q8s: [&Q8; T],
) -> [[f32; 8]; T] {
    use std::arch::x86_64::*;
    // Raw-pointer inner loops: slice-range indexing here costs bounds checks in the hottest loop.
    // The offsets are validated once instead — pack layout by construction of
    // `q4k_pack_group_into`, activation layout by `quantize_q8`.
    assert!(pg.ilv.len() >= nb * 2048 && pg.sc16.len() >= nb * 128 && pg.msc.len() >= nb * 64);
    assert!(pg.d.len() >= nb * 8 && pg.dmin.len() >= nb * 8);
    for q8 in &q8s {
        assert!(q8.qs.len() >= nb * 256 && q8.bsums.len() >= nb * 8 && q8.d.len() >= nb);
    }
    let ilv_p = pg.ilv.as_ptr();
    let sc16_p = pg.sc16.as_ptr();
    let msc_p = pg.msc.as_ptr();
    let d_p = pg.d.as_ptr();
    let dmin_p = pg.dmin.as_ptr();
    let qs_p: [*const i8; T] = std::array::from_fn(|t| q8s[t].qs.as_ptr());
    let mut sumf = [_mm256_setzero_ps(); T];
    // SAFETY: The asserts at the top bound the pack and every activation for `nb` super-blocks,
    // and the offsets taken here are the pack's layout (# Safety).
    unsafe {
        for b in 0..nb {
            // Vertical accumulation: each sub-block's 16-lane sums are scaled with ONE 512-bit
            // mullo (pair-duplicated scales, see `sc16`) and added vertically; the pair-merge hadd
            // runs ONCE per super-block. Integer-exact (Σ_s sc·(a+b) = Σ_s (sc·a + sc·b)).
            let mut sd = [_mm512_setzero_si512(); T];
            let mut sm = [_mm256_setzero_si256(); T];
            for st in 0..8usize {
                let mut acc = [_mm512_setzero_si512(); T];
                for gg in 0..4usize {
                    let w = _mm512_loadu_si512(
                        ilv_p.add(b * 2048 + st * 256 + gg * 64) as *const __m512i
                    );
                    for t in 0..T {
                        let a = _mm512_set1_epi64(
                            (qs_p[t].add(b * 256 + st * 32 + gg * 8) as *const i64)
                                .read_unaligned(),
                        );
                        acc[t] = _mm512_dpbusd_epi32(acc[t], w, a);
                    }
                }
                let sc16 = _mm512_loadu_si512(sc16_p.add(b * 128 + st * 16) as *const __m512i);
                let m_v = _mm256_loadu_si256(msc_p.add(b * 64 + st * 8) as *const __m256i);
                for t in 0..T {
                    sd[t] = _mm512_add_epi32(sd[t], _mm512_mullo_epi32(acc[t], sc16));
                    let isum = _mm256_set1_epi32(*q8s[t].bsums.as_ptr().add(b * 8 + st));
                    sm[t] = _mm256_add_epi32(sm[t], _mm256_mullo_epi32(m_v, isum));
                }
            }
            let d_v = _mm256_loadu_ps(d_p.add(b * 8));
            let dmin_v = _mm256_loadu_ps(dmin_p.add(b * 8));
            for t in 0..T {
                let sd_lo = _mm512_castsi512_si256(sd[t]);
                let sd_hi = _mm512_extracti64x4_epi64::<1>(sd[t]);
                let sd_ymm = _mm256_hadd_epi32(sd_lo, sd_hi); // pair-merge -> PERM order
                // q8.d[b] * (d*sd - dmin*sm), 8 rows at once. No FMA: each mul/sub/add rounds
                // separately, matching the scalar expression (cvtepi32→f32 is exact here).
                let sd_f = _mm256_cvtepi32_ps(sd_ymm);
                let sm_f = _mm256_cvtepi32_ps(sm[t]);
                let x = _mm256_sub_ps(_mm256_mul_ps(d_v, sd_f), _mm256_mul_ps(dmin_v, sm_f));
                sumf[t] = _mm256_add_ps(
                    sumf[t],
                    _mm256_mul_ps(_mm256_set1_ps(*q8s[t].d.as_ptr().add(b)), x),
                );
            }
        }
    }
    let mut out = [[0f32; 8]; T];
    // SAFETY: `out[t]` is the eight floats the store writes.
    unsafe {
        for t in 0..T {
            _mm256_storeu_ps(out[t].as_mut_ptr(), sumf[t]);
        }
    }
    out
}

/// [`q4k_gemm_tile`] over the tokens of `q8s` from `r0` in whole `T`-token tiles, stored at their
/// own tokens of `out`; returns the first token no whole tile reached.
///
/// # Safety
/// As [`q4k_gemm_group_out`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[inline]
unsafe fn q4k_gemm_tiles<const T: usize>(
    pg: &Q4kPackGroup,
    nb: usize,
    q8s: &[Q8],
    out: GemmOut<'_>,
    o0: usize,
    r0: usize,
) -> usize {
    let mut r = r0;
    // SAFETY: The tile has this fn's CPU features. `store8` checks its bounds itself; what it asks
    // is that no other copy writes the same elements at the same time, which this fn's contract
    // holds (# Safety).
    unsafe {
        while r + T <= q8s.len() {
            let sums = q4k_gemm_tile::<T>(pg, nb, std::array::from_fn(|t| &q8s[r + t]));
            for (t, s) in sums.into_iter().enumerate() {
                out.store8(o0, r + t, s);
            }
            r += T;
        }
    }
    r
}

/// The GEMM over a packed [`Q4kPackGroup`]: its eight output rows for every token of `q8s`,
/// stored at rows `o0..o0 + 8` of `out`, `tile` tokens a pass over the group and the remainder in
/// one narrower pass. Bit-identical to the scalar oracles `vec_dot_q4k` and `vec_dot_q5k`
/// (whichever dtype the group was packed from), at every tile width.
///
/// # Safety
/// The CPU must have AVX-512BW and AVX-512 VNNI, and `out` must satisfy [`GemmOut::store8`]'s
/// contract for rows `o0..o0 + 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub unsafe fn q4k_gemm_group_out(
    pg: &Q4kPackGroup,
    nb: usize,
    q8s: &[Q8],
    out: GemmOut<'_>,
    o0: usize,
    tile: PackedTile,
) {
    // SAFETY: `q4k_gemm_tiles` has this fn's features and contract (# Safety).
    unsafe {
        let r = with_width!(tile.tokens(), q4k_gemm_tiles(pg, nb, q8s, out, o0, 0));
        if r < q8s.len() {
            with_width!(q8s.len() - r, q4k_gemm_tiles(pg, nb, q8s, out, o0, r));
        }
    }
}

thread_local! {
    /// Each pool thread's scratch group for [`q4k_pack_and_gemm_group`]: packing per call into a
    /// reused group keeps the per-call repack free of allocations, which would contend on the
    /// process heap from every thread.
    #[cfg(target_arch = "x86_64")]
    static Q4K_GROUP_SCRATCH: std::cell::RefCell<Q4kPackGroup> = std::cell::RefCell::default();
}

/// Pack eight Q4_K or Q5_K (`dt`) weight rows into this thread's scratch group and run
/// [`q4k_gemm_group_out`] over them: the uncached form of the packed GEMM, for weights not worth
/// a resident pack (dense Linear weights, split MoE gate/up banks).
///
/// # Safety
/// As [`q4k_gemm_group_out`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub unsafe fn q4k_pack_and_gemm_group(
    dt: DType,
    rows: [&[u8]; 8],
    nb: usize,
    q8s: &[Q8],
    out: GemmOut<'_>,
    o0: usize,
    tile: PackedTile,
) {
    // SAFETY: The pack's AVX2 is among this fn's features, and the contract on `out` is passed on
    // as it stands (# Safety).
    unsafe {
        Q4K_GROUP_SCRATCH.with_borrow_mut(|pg| {
            q4k_pack_group_into(pg, dt, rows, nb);
            q4k_gemm_group_out(pg, nb, q8s, out, o0, tile);
        });
    }
}

/// [`Q4kPackGroup`]'s Q6_K sibling: 16 sub-blocks of 16 (2 qwords each) instead of 8×32, int8
/// scales instead of the 6-bit sc/min pairs, and no min term — the `-32` offset rides the
/// activation `bsums16` at GEMM time (split as `-16·bsum` per pair lane, integer-exact).
#[cfg_attr(
    not(target_arch = "x86_64"),
    expect(dead_code, reason = "only the x86-64 packed GEMM packs weights")
)]
#[derive(Default)]
pub struct Q6kPackGroup {
    ilv: Vec<u8>, // [nb * 2048]: [st 0..16][qw 0..2][row-interleaved 64 B], codes BIASED (q+32)
    sc16: Vec<i32>, // [nb * 256]: pair-duplicated int8 scales (lanes 2i, 2i+1 = row i)
    d: Vec<f32>,  // [nb * 8], PERM order
}

/// Fill `pg` with the interleaved pack of eight Q6_K weight rows of `nb` super-blocks each,
/// reusing its allocations — see [`q6k_pack_and_gemm_group`]. AVX2 does the code expansion.
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub unsafe fn q6k_pack_group_into(pg: &mut Q6kPackGroup, rows: [&[u8]; 8], nb: usize) {
    use std::arch::x86_64::*;
    const PERM: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];
    // Every element below is overwritten, so a resize (not a zero fill) is enough.
    pg.ilv.resize(nb * 2048, 0);
    pg.sc16.resize(nb * 256, 0);
    pg.d.resize(nb * 8, 0.0);
    let mut tmp = [[0u8; 256]; 8];
    let mut sc_rows = [[0i32; 16]; 8];
    let mut d_rows = [0f32; 8];
    // SAFETY: `ql` and `qh` are range-checked pieces of 128 and 64 bytes holding each load, and
    // the four stores fill the half of the 256-byte array `tmp[i]` at `base`.
    unsafe {
        for b in 0..nb {
            for i in 0..8 {
                let blk = &rows[i][b * Q6K_BYTES..b * Q6K_BYTES + Q6K_BYTES];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let scales = &blk[192..Q6K_D];
                d_rows[i] = rdf16(&blk[Q6K_D..Q6K_D + 2]);
                for (st, sv) in sc_rows[i].iter_mut().enumerate() {
                    *sv = scales[st] as i8 as i32;
                }
                // Linear element order, codes biased (q+32, 0..63) — the same mapping the batch
                // kernels' flat expansion uses. The 16-bit shifts are safe bytewise: every shifted
                // value is masked to bits that came from (or stay inside) its own byte.
                let (m4, m3) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(0x03));
                for half in 0..2usize {
                    let (qlo, qho, base) = (half * 64, half * 32, half * 128);
                    let a = _mm256_loadu_si256(ql[qlo..].as_ptr() as *const __m256i);
                    let b = _mm256_loadu_si256(ql[qlo + 32..].as_ptr() as *const __m256i);
                    let h = _mm256_loadu_si256(qh[qho..].as_ptr() as *const __m256i);
                    let hi2 = |sh: i32| {
                        let v = match sh {
                            0 => h,
                            2 => _mm256_srli_epi16::<2>(h),
                            4 => _mm256_srli_epi16::<4>(h),
                            _ => _mm256_srli_epi16::<6>(h),
                        };
                        _mm256_slli_epi16::<4>(_mm256_and_si256(v, m3))
                    };
                    let lo4 = |v: __m256i| _mm256_and_si256(v, m4);
                    let hi4 = |v: __m256i| _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4);
                    let f = tmp[i][base..].as_mut_ptr() as *mut __m256i;
                    _mm256_storeu_si256(f, _mm256_or_si256(lo4(a), hi2(0)));
                    _mm256_storeu_si256(f.add(1), _mm256_or_si256(lo4(b), hi2(2)));
                    _mm256_storeu_si256(f.add(2), _mm256_or_si256(hi4(a), hi2(4)));
                    _mm256_storeu_si256(f.add(3), _mm256_or_si256(hi4(b), hi2(6)));
                }
            }
            for (j, &row) in PERM.iter().enumerate() {
                pg.d[b * 8 + j] = d_rows[row];
            }
            for st in 0..16usize {
                for i in 0..8usize {
                    pg.sc16[b * 256 + st * 16 + 2 * i] = sc_rows[i][st];
                    pg.sc16[b * 256 + st * 16 + 2 * i + 1] = sc_rows[i][st];
                }
                for qw in 0..2usize {
                    let dst = &mut pg.ilv
                        [b * 2048 + st * 128 + qw * 64..b * 2048 + st * 128 + qw * 64 + 64];
                    for i in 0..8 {
                        dst[i * 8..i * 8 + 8]
                            .copy_from_slice(&tmp[i][st * 16 + qw * 8..st * 16 + qw * 8 + 8]);
                    }
                }
            }
        }
    }
}

thread_local! {
    /// Each pool thread's scratch group for [`q6k_pack_and_gemm_group`].
    #[cfg(target_arch = "x86_64")]
    static Q6K_GROUP_SCRATCH: std::cell::RefCell<Q6kPackGroup> = std::cell::RefCell::default();
}

/// Pack eight Q6_K weight rows into this thread's scratch group and run [`q6k_gemm_group_out`]
/// over them — the Q6_K twin of [`q4k_pack_and_gemm_group`].
///
/// # Safety
/// As [`q6k_gemm_group_out`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub unsafe fn q6k_pack_and_gemm_group(
    rows: [&[u8]; 8],
    nb: usize,
    q8s: &[Q8],
    out: GemmOut<'_>,
    o0: usize,
    tile: PackedTile,
) {
    // SAFETY: The pack's AVX2 is among this fn's features, and the contract on `out` is passed on
    // as it stands (# Safety).
    unsafe {
        Q6K_GROUP_SCRATCH.with_borrow_mut(|pg| {
            q6k_pack_group_into(pg, rows, nb);
            q6k_gemm_group_out(pg, nb, q8s, out, o0, tile);
        });
    }
}

thread_local! {
    /// Each pool thread's scratch groups for [`pack_and_gemm_groups`], one per group a task holds.
    #[cfg(target_arch = "x86_64")]
    static Q4K_GROUPS_SCRATCH: std::cell::RefCell<Vec<Q4kPackGroup>> =
        std::cell::RefCell::default();
    /// [`Q4K_GROUPS_SCRATCH`]'s Q6_K twin.
    #[cfg(target_arch = "x86_64")]
    static Q6K_GROUPS_SCRATCH: std::cell::RefCell<Vec<Q6kPackGroup>> =
        std::cell::RefCell::default();
}

/// The packed GEMM over the 8-row groups `groups` of a Q4_K, Q5_K or Q6_K (`dt`) weight, cache
/// blocked: pack every group into this thread's scratch once, then for each token block of
/// `blocks` run every group's GEMM over that block, `tile` tokens a pass, so the block's
/// activations are read from cache once per group rather than streamed from further out.
/// `rows(g)` gives group `g`'s eight weight rows; `blocks` are ranges of `q8s`, stored at their
/// own tokens of `out`.
///
/// Every value is still one [`q4k_gemm_group_out`] / [`q6k_gemm_group_out`] call's, whose
/// per-token result does not depend on which tokens share its call, so the blocking changes
/// only the order values are produced in, not their bits.
///
/// # Safety
/// As [`q4k_gemm_group_out`], for rows `8 * groups.start..8 * groups.end` of `out`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
#[expect(
    clippy::too_many_arguments,
    reason = "the format, the weight rows, the groups and their super-blocks, the activations and their token blocks, the output and the token tile"
)]
pub unsafe fn pack_and_gemm_groups<'w>(
    dt: DType,
    rows: &dyn Fn(usize) -> [&'w [u8]; 8],
    groups: std::ops::Range<usize>,
    nb: usize,
    q8s: &[Q8],
    blocks: impl Iterator<Item = std::ops::Range<usize>>,
    out: GemmOut<'_>,
    tile: PackedTile,
) {
    /// Size `scratch` to the task's groups, pack each, then run the block-outer GEMM loop.
    fn blocked<P: Default>(
        scratch: &mut Vec<P>,
        groups: std::ops::Range<usize>,
        pack: impl Fn(&mut P, usize),
        gemm: impl Fn(&P, &[Q8], GemmOut<'_>, usize),
        q8s: &[Q8],
        blocks: impl Iterator<Item = std::ops::Range<usize>>,
        out: GemmOut<'_>,
    ) {
        scratch.resize_with(scratch.len().max(groups.len()), P::default);
        for (pg, g) in scratch.iter_mut().zip(groups.clone()) {
            pack(pg, g);
        }
        for t in blocks {
            for (pg, g) in scratch.iter().zip(groups.clone()) {
                gemm(pg, &q8s[t.clone()], out.tokens_from(t.start), 8 * g);
            }
        }
    }
    match dt {
        DType::Q4K | DType::Q5K => Q4K_GROUPS_SCRATCH.with_borrow_mut(|sc| {
            blocked(
                sc,
                groups,
                // SAFETY: `pack_and_gemm_groups`'s contract includes AVX-512BW, so AVX2.
                |pg, g| unsafe { q4k_pack_group_into(pg, dt, rows(g), nb) },
                // SAFETY: that contract: AVX-512BW and VNNI, and `out` writable at this task's
                // rows, `o0..o0 + 8` among them.
                |pg, q, o, o0| unsafe { q4k_gemm_group_out(pg, nb, q, o, o0, tile) },
                q8s,
                blocks,
                out,
            )
        }),
        DType::Q6K => Q6K_GROUPS_SCRATCH.with_borrow_mut(|sc| {
            blocked(
                sc,
                groups,
                // SAFETY: as the Q4_K pack above.
                |pg, g| unsafe { q6k_pack_group_into(pg, rows(g), nb) },
                // SAFETY: as the Q4_K GEMM above.
                |pg, q, o, o0| unsafe { q6k_gemm_group_out(pg, nb, q, o, o0, tile) },
                q8s,
                blocks,
                out,
            )
        }),
        _ => panic!("pack_and_gemm_groups: {dt:?} has no packed GEMM"),
    }
}

/// [`q6k_gemm_group_out`]'s core for `T` tokens at once, returning each token's eight sums in
/// PERM lane order. Same integer core as `vec_dot_q6k_dec_vnni` (dpbusd on biased codes,
/// `-32·bsum16` split as `-16·bsum16` per pair lane — exact) and the same per-super-block f32
/// sequence (`(d · q8.d) · isum`) per token, so results are bit-identical to the batch/single
/// kernels.
///
/// # Safety
/// The CPU must have AVX-512BW and AVX-512 VNNI. No length is the caller's duty: the `assert!`s at
/// the top bound the pack and every activation for `nb` super-blocks, and the offsets taken inside
/// them are the pack's literal layout.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[inline]
unsafe fn q6k_gemm_tile<const T: usize>(
    pg: &Q6kPackGroup,
    nb: usize,
    q8s: [&Q8; T],
) -> [[f32; 8]; T] {
    use std::arch::x86_64::*;
    assert!(pg.ilv.len() >= nb * 2048 && pg.sc16.len() >= nb * 256 && pg.d.len() >= nb * 8);
    for q8 in &q8s {
        assert!(q8.qs.len() >= nb * 256 && q8.bsums16.len() >= nb * 16 && q8.d.len() >= nb);
    }
    let ilv_p = pg.ilv.as_ptr();
    let sc16_p = pg.sc16.as_ptr();
    let d_p = pg.d.as_ptr();
    let qs_p: [*const i8; T] = std::array::from_fn(|t| q8s[t].qs.as_ptr());
    let mut sumf = [_mm256_setzero_ps(); T];
    // SAFETY: The asserts at the top bound the pack and every activation for `nb` super-blocks,
    // and the offsets taken here are the pack's layout (# Safety).
    unsafe {
        for b in 0..nb {
            let mut sd = [_mm512_setzero_si512(); T];
            for st in 0..16usize {
                let mut acc = [_mm512_setzero_si512(); T];
                for qw in 0..2usize {
                    let w = _mm512_loadu_si512(
                        ilv_p.add(b * 2048 + st * 128 + qw * 64) as *const __m512i
                    );
                    for t in 0..T {
                        let a = _mm512_set1_epi64(
                            (qs_p[t].add(b * 256 + st * 16 + qw * 8) as *const i64)
                                .read_unaligned(),
                        );
                        acc[t] = _mm512_dpbusd_epi32(acc[t], w, a);
                    }
                }
                let sc16 = _mm512_loadu_si512(sc16_p.add(b * 256 + st * 16) as *const __m512i);
                for t in 0..T {
                    // -32·bsum16 per sub-block, split as -16·bsum16 per pair lane (exact:
                    // (a1-16bs)+(a2-16bs) = dp-32bs).
                    let corr = _mm512_set1_epi32(16 * *q8s[t].bsums16.as_ptr().add(b * 16 + st));
                    sd[t] = _mm512_add_epi32(
                        sd[t],
                        _mm512_mullo_epi32(_mm512_sub_epi32(acc[t], corr), sc16),
                    );
                }
            }
            let d_v = _mm256_loadu_ps(d_p.add(b * 8));
            for t in 0..T {
                let sd_lo = _mm512_castsi512_si256(sd[t]);
                let sd_hi = _mm512_extracti64x4_epi64::<1>(sd[t]);
                let sd_ymm = _mm256_hadd_epi32(sd_lo, sd_hi); // pair-merge -> PERM order
                let s_f = _mm256_cvtepi32_ps(sd_ymm);
                let x = _mm256_mul_ps(d_v, _mm256_set1_ps(*q8s[t].d.as_ptr().add(b)));
                sumf[t] = _mm256_add_ps(sumf[t], _mm256_mul_ps(x, s_f));
            }
        }
    }
    let mut out = [[0f32; 8]; T];
    // SAFETY: `out[t]` is the eight floats the store writes.
    unsafe {
        for t in 0..T {
            _mm256_storeu_ps(out[t].as_mut_ptr(), sumf[t]);
        }
    }
    out
}

/// [`q6k_gemm_tile`] over the tokens of `q8s` from `r0` in whole `T`-token tiles, as
/// [`q4k_gemm_tiles`].
///
/// # Safety
/// As [`q6k_gemm_group_out`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[inline]
unsafe fn q6k_gemm_tiles<const T: usize>(
    pg: &Q6kPackGroup,
    nb: usize,
    q8s: &[Q8],
    out: GemmOut<'_>,
    o0: usize,
    r0: usize,
) -> usize {
    let mut r = r0;
    // SAFETY: The tile has this fn's CPU features. `store8` checks its bounds itself; what it asks
    // is that no other copy writes the same elements at the same time, which this fn's contract
    // holds (# Safety).
    unsafe {
        while r + T <= q8s.len() {
            let sums = q6k_gemm_tile::<T>(pg, nb, std::array::from_fn(|t| &q8s[r + t]));
            for (t, s) in sums.into_iter().enumerate() {
                out.store8(o0, r + t, s);
            }
            r += T;
        }
    }
    r
}

/// The GEMM over a prebuilt [`Q6kPackGroup`]: its eight output rows for every token of `q8s`,
/// stored at rows `o0..o0 + 8` of `out`, tiled as [`q4k_gemm_group_out`]. Bit-identical to the
/// batch/single Q6_K kernels, at every tile width.
///
/// # Safety
/// The CPU must have AVX-512BW and AVX-512 VNNI, and `out` must satisfy [`GemmOut::store8`]'s
/// contract for rows `o0..o0 + 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub unsafe fn q6k_gemm_group_out(
    pg: &Q6kPackGroup,
    nb: usize,
    q8s: &[Q8],
    out: GemmOut<'_>,
    o0: usize,
    tile: PackedTile,
) {
    // SAFETY: `q6k_gemm_tiles` has this fn's features and contract (# Safety).
    unsafe {
        let r = with_width!(tile.tokens(), q6k_gemm_tiles(pg, nb, q8s, out, o0, 0));
        if r < q8s.len() {
            with_width!(q8s.len() - r, q6k_gemm_tiles(pg, nb, q8s, out, o0, r));
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod bench;

#[cfg(test)]
mod tests {
    use super::*;

    /// [`packed_group_bytes`] is what a packed group really holds, for each packed dtype.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_group_bytes_matches_a_real_pack() {
        if !is_x86_feature_detected!("avx2") {
            infr_testkit::note_skip(&"packed_group_bytes_matches_a_real_pack: no AVX2");
            return;
        }
        let nb = 3;
        for (dt, blk) in [(DType::Q4K, 144usize), (DType::Q5K, 176)] {
            let w = vec![0u8; 8 * nb * blk];
            let rows = std::array::from_fn(|i| &w[i * nb * blk..(i + 1) * nb * blk]);
            let mut pg = Q4kPackGroup::default();
            // SAFETY: AVX2 checked above.
            unsafe { q4k_pack_group_into(&mut pg, dt, rows, nb) };
            let held =
                pg.ilv.len() + 4 * (pg.sc16.len() + pg.msc.len() + pg.d.len() + pg.dmin.len());
            assert_eq!(packed_group_bytes(dt, nb), held, "{dt:?}");
        }
        let w = vec![0u8; 8 * nb * 210];
        let rows = std::array::from_fn(|i| &w[i * nb * 210..(i + 1) * nb * 210]);
        let mut pg = Q6kPackGroup::default();
        // SAFETY: AVX2 checked above.
        unsafe { q6k_pack_group_into(&mut pg, rows, nb) };
        let held = pg.ilv.len() + 4 * (pg.sc16.len() + pg.d.len());
        assert_eq!(packed_group_bytes(DType::Q6K, nb), held);
    }

    // `cache_insert_if_absent` closes the check-then-insert race — the re-check under the lock must
    // (a) insert + count bytes exactly once for a fresh key, (b) NOT re-count or overwrite when the
    // key is already resident (the race loser gets the winner's Arc), and (c) respect the budget.
    #[test]
    fn cache_insert_if_absent_is_idempotent_and_budgeted() {
        let mut state: (HashMap<PackKey, Arc<u32>>, usize) = (HashMap::new(), 0);
        let budget = 100usize;

        // First insert of a fresh key: lands, counts its bytes.
        let win = cache_insert_if_absent(&mut state, (1, 2, 3), Arc::new(42), 10, budget);
        assert_eq!(*win, 42);
        assert_eq!(state.1, 10, "bytes counted once");
        assert_eq!(state.0.len(), 1);

        // Simulated race: a second builder reaches the lock with the SAME key but its own Arc. It
        // must get the RESIDENT Arc back (Arc::ptr_eq the winner) and must NOT double-count bytes.
        let resident = state.0.get(&(1, 2, 3)).unwrap().clone();
        let loser = cache_insert_if_absent(&mut state, (1, 2, 3), Arc::new(999), 10, budget);
        assert!(
            Arc::ptr_eq(&loser, &resident),
            "loser gets the resident pack"
        );
        assert_eq!(state.1, 10, "no double byte accounting on a re-check hit");
        assert_eq!(state.0.len(), 1);

        // A pack that would blow the budget is built-and-returned but NOT inserted/counted.
        let big = cache_insert_if_absent(&mut state, (4, 5, 6), Arc::new(7), 1_000, budget);
        assert_eq!(*big, 7, "over-budget pack still usable, just transient");
        assert_eq!(state.1, 10, "over-budget insert must not count bytes");
        assert_eq!(state.0.len(), 1, "over-budget key not inserted");
    }
}
