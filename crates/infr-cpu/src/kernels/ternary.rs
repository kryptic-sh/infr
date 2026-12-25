//! Ternary and 1/2-bit dot kernels: TQ1_0, TQ2_0, PTQ1_0, Q1_0 and Q2_0.

use super::*;

/// Expand a whole TQ2_0 weight row (66 bytes / 256 elems per super-block) to signed `i8` ternary
/// weights ONCE, alongside the per-256 `d` scale — mirrors `dequant_block(DType::Tq2_0)`
/// (dequant/ternary.rs) EXACTLY. TQ2_0 (BitNet/TriLM ternary) is the SIMPLEST k-quant-sized format:
/// ONE f16 scale `d` per 256-block, no sub-block scales, no grid, no signs; each 2-bit code `q ∈
/// 0..3` dequants to `y = (q − 1)·d`. Folding the `−1` into the stored i8 weight (`(q − 1) ∈
/// {−1,0,1,2}`) means the dot needs NO offset/bsum correction term — a plain signed int dot × `d` ×
/// `q8.d[b]`. Element order mirrors the dequant's `outoff` progression EXACTLY: two 32-byte chunks
/// (chunk 0 → `qs[0..32]`, chunk 1 → `qs[32..64]`), then `l in 0..4`, then `m in 0..32`, output
/// element index `chunk*128 + l*32 + m`. Block = 66 bytes: `[u8 qs[64]]`, `[f16 d]`. `in_f` must be
/// a multiple of 256; `ds[b]` is the block's `d` (one per super-block, unlike the per-32 grid
/// scales).
fn tq2_0_expand_row(row: &[u8], in_f: usize) -> (Vec<i8>, Vec<f32>) {
    let nb = in_f / TQ2_0_QK;
    let mut weights = vec![0i8; nb * TQ2_0_QK];
    let mut ds = vec![0f32; nb];
    for b in 0..nb {
        let blk = &row[b * TQ2_0_BYTES..b * TQ2_0_BYTES + TQ2_0_BYTES];
        let qs = &blk[0..TQ2_0_D];
        ds[b] = rdf16(&blk[TQ2_0_D..TQ2_0_D + 2]);
        let base = b * TQ2_0_QK;
        let mut outoff = 0usize;
        // Two 32-byte chunks (chunk 0 → qs[0..32], chunk 1 → qs[32..64]).
        for chunk in 0..2usize {
            let j = chunk * 32;
            for l in 0..4usize {
                for m in 0..32usize {
                    let q = ((qs[j + m] >> (l * 2)) & 3) as i8; // ∈ 0..3
                    weights[base + outoff] = q - 1; // (q − 1) ∈ {−1,0,1,2}
                    outoff += 1;
                }
            }
        }
    }
    (weights, ds)
}

/// `Σ weight·x` for one TQ2_0 row against the Q8 activation. Expands the ternary weight row to signed
/// i8 once (`tq2_0_expand_row`, `−1` already folded in), then per 256-block runs ONE integer dot and
/// scales by `d · q8.d[b]` — a single term per super-block, no min/bsum correction (the weights are
/// already zero-centred). `in_f` must be a multiple of 256.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_tq2_0(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % TQ2_0_QK,
        0,
        "vec_dot_tq2_0: in_f must be a multiple of 256"
    );
    let nb = in_f / TQ2_0_QK;
    let (weights, ds) = tq2_0_expand_row(row, in_f);
    let mut sumf = 0f32;
    for b in 0..nb {
        let w = &weights[b * TQ2_0_QK..b * TQ2_0_QK + TQ2_0_QK];
        let a = &q8.qs[b * TQ2_0_QK..b * TQ2_0_QK + TQ2_0_QK];
        let mut iprod = 0i32;
        for i in 0..TQ2_0_QK {
            iprod += w[i] as i32 * a[i] as i32;
        }
        sumf += ds[b] * q8.d[b] * iprod as f32;
    }
    sumf
}

/// Batched `Σ weight·x` for one TQ2_0 row against `m` Q8 activations (`out[r]`). Expands the ternary
/// weight row to signed i8 ONCE (`tq2_0_expand_row`), then reuses it across all `m` token activations
/// — the amortisation the single-token path can't do. Bit-identical accumulation to `vec_dot_tq2_0`
/// (same 256-block int dot, same `d·q8.d[b]` f32 epilogue), so batch and single agree to the bit.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_tq2_0_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % TQ2_0_QK,
        0,
        "vec_dot_tq2_0_batch: in_f must be a multiple of 256"
    );
    let m = q8s.len();
    let nb = in_f / TQ2_0_QK;
    let (weights, ds) = tq2_0_expand_row(row, in_f);
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let w = &weights[b * TQ2_0_QK..b * TQ2_0_QK + TQ2_0_QK];
            let a = &q8.qs[b * TQ2_0_QK..b * TQ2_0_QK + TQ2_0_QK];
            let mut iprod = 0i32;
            for i in 0..TQ2_0_QK {
                iprod += w[i] as i32 * a[i] as i32;
            }
            sumf += ds[b] * q8.d[b] * iprod as f32;
        }
        out[r] = sumf;
    }
}

/// TQ1_0's digit multipliers: digit `n` of a byte `b` is `((b·TQ1_POW3[n]) as u16 · 3) >> 8`.
pub(super) const TQ1_POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];

/// The `qs` and `qh` byte counts of one `QK`-element block of the TQ1_0 codec.
const fn tq1_0_split(qk: usize) -> (usize, usize) {
    ((qk - 4 * qk / 64) / 5, qk / 64)
}

/// Bytes of one `QK`-element block of the TQ1_0 codec: its `qs` and `qh` bytes and an f16 `d`.
const fn tq1_0_block_bytes(qk: usize) -> usize {
    let (n_qs, n_qh) = tq1_0_split(qk);
    n_qs + n_qh + 2
}

/// Expand a whole weight row of the TQ1_0 codec on `QK`-element blocks to signed `i8` ternary
/// weights ONCE, alongside each block's `d` — mirrors `dequant_block` of `DType::Tq1_0`
/// (`QK = 256`, 54-byte blocks) and of Prism ML's `DType::Ptq1_0` (`QK = 128`, 28-byte blocks)
/// EXACTLY. The codec is the base-3-PACKED sibling of TQ2_0: ONE f16 scale `d` per block (at its
/// tail), no sub-block scales, no grid, no signs; each ternary digit `digit ∈ 0..2` dequants to
/// `y = (digit − 1)·d`. Folding the `−1` into the stored i8 weight (`(digit − 1) ∈ {−1,0,1}`)
/// means the dot needs NO offset/bsum correction term — a plain signed int dot × `d` × the
/// activation's scale. Digit `n` of byte `b` is `((b·TQ1_POW3[n] mod 256)·3) >> 8`. Element order
/// is the dequant's: the `(QK − QK/16) / 5` `qs` bytes in runs of 32, then 16, then 8 bytes, as
/// many of each as fit (TQ1_0: 32 + 16; PTQ1_0: 16 + 8), a run of `c` bytes giving `5·c` elements
/// with digit `n` of its byte `m` at `n·c + m`; then the `QK / 64` `qh` bytes, digit `n` of byte
/// `h` at `n·(QK / 64) + h`. `in_f` must be a multiple of `QK`; `ds[b]` is block `b`'s `d`.
fn tq1_0_expand_row<const QK: usize>(row: &[u8], in_f: usize) -> (Vec<i8>, Vec<f32>) {
    let (n_qs, n_qh) = tq1_0_split(QK);
    let bpb = tq1_0_block_bytes(QK);
    const {
        let spec = match QK {
            TQ1_0_QK => TQ1_0_BYTES,
            PTQ1_0_QK => PTQ1_0_BYTES,
            _ => panic!("the TQ1_0 codec ships on TQ1_0 and PTQ1_0 blocks only"),
        };
        assert!(tq1_0_block_bytes(QK) == spec);
    };
    let nb = in_f / QK;
    let mut weights = vec![0i8; nb * QK];
    let mut ds = vec![0f32; nb];
    let digit = |b: u8, n: usize| ((((b.wrapping_mul(TQ1_POW3[n])) as u16) * 3) >> 8) as i8;
    for b in 0..nb {
        let blk = &row[b * bpb..b * bpb + bpb];
        let (qs, qh) = (&blk[..n_qs], &blk[n_qs..n_qs + n_qh]);
        ds[b] = rdf16(&blk[n_qs + n_qh..]);
        let w = &mut weights[b * QK..b * QK + QK];
        let (mut y, mut j) = (0usize, 0usize);
        for c in [32usize, 16, 8] {
            while j + c <= n_qs {
                for n in 0..5 {
                    for m in 0..c {
                        w[y + n * c + m] = digit(qs[j + m], n) - 1; // ∈ {−1,0,1}
                    }
                }
                y += 5 * c;
                j += c;
            }
        }
        for n in 0..4 {
            for (h, &q) in qh.iter().enumerate() {
                w[y + n * n_qh + h] = digit(q, n) - 1;
            }
        }
    }
    (weights, ds)
}

/// `Σ weight·x` for one TQ1_0 row against the Q8 activation. Expands the ternary weight row to signed
/// i8 once (`tq1_0_expand_row`, `−1` already folded in), then per 256-block runs ONE integer dot and
/// scales by `d · q8.d[b]` — a single term per super-block, no min/bsum correction (the weights are
/// already zero-centred). `in_f` must be a multiple of 256.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_tq1_0(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % TQ1_0_QK,
        0,
        "vec_dot_tq1_0: in_f must be a multiple of 256"
    );
    let nb = in_f / TQ1_0_QK;
    let (weights, ds) = tq1_0_expand_row::<TQ1_0_QK>(row, in_f);
    let mut sumf = 0f32;
    for b in 0..nb {
        let w = &weights[b * TQ1_0_QK..b * TQ1_0_QK + TQ1_0_QK];
        let a = &q8.qs[b * TQ1_0_QK..b * TQ1_0_QK + TQ1_0_QK];
        let mut iprod = 0i32;
        for i in 0..TQ1_0_QK {
            iprod += w[i] as i32 * a[i] as i32;
        }
        sumf += ds[b] * q8.d[b] * iprod as f32;
    }
    sumf
}

/// Batched `Σ weight·x` for one TQ1_0 row against `m` Q8 activations (`out[r]`). Expands the ternary
/// weight row to signed i8 ONCE (`tq1_0_expand_row`), then reuses it across all `m` token activations
/// — the amortisation the single-token path can't do. Bit-identical accumulation to `vec_dot_tq1_0`
/// (same 256-block int dot, same `d·q8.d[b]` f32 epilogue), so batch and single agree to the bit.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_tq1_0_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % TQ1_0_QK,
        0,
        "vec_dot_tq1_0_batch: in_f must be a multiple of 256"
    );
    let m = q8s.len();
    let nb = in_f / TQ1_0_QK;
    let (weights, ds) = tq1_0_expand_row::<TQ1_0_QK>(row, in_f);
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let w = &weights[b * TQ1_0_QK..b * TQ1_0_QK + TQ1_0_QK];
            let a = &q8.qs[b * TQ1_0_QK..b * TQ1_0_QK + TQ1_0_QK];
            let mut iprod = 0i32;
            for i in 0..TQ1_0_QK {
                iprod += w[i] as i32 * a[i] as i32;
            }
            sumf += ds[b] * q8.d[b] * iprod as f32;
        }
        out[r] = sumf;
    }
}

/// Batched `Σ weight·x` for one weight row already expanded to signed `i8` weights on
/// `QK`-element blocks (`ds[b]` block `b`'s scale) against `m` [`Q8x32`] activations (`out[r]`).
/// Per block it sums the `QK / 32` sub-blocks as `q8.d[s] · iprod_s` and scales the sum by the
/// block's `d`, the order of the fork's `ggml_vec_dot_q1_0_q8_0` / `ggml_vec_dot_ptq1_0_q8_0`.
/// Scalar only: the one-row and batch dispatch both run it, so no tier can disagree with another.
fn vec_dot_i8_blocks_q8x32<const QK: usize>(
    weights: &[i8],
    ds: &[f32],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let (nb, subs) = (in_f / QK, QK / 32);
    for (q8, o) in q8s.iter().zip(out.iter_mut()) {
        let mut sumf = 0f32;
        #[expect(
            clippy::needless_range_loop,
            reason = "`b` also numbers the block's sub-blocks in the activation"
        )]
        for b in 0..nb {
            let mut sumi = 0f32;
            for sub in 0..subs {
                let s = subs * b + sub;
                let w = &weights[s * 32..s * 32 + 32];
                let a = &q8.qs[s * 32..s * 32 + 32];
                let iprod: i32 = w.iter().zip(a).map(|(&w, &a)| w as i32 * a as i32).sum();
                sumi += q8.d[s] * iprod as f32;
            }
            sumf += ds[b] * sumi;
        }
        *o = sumf;
    }
}

/// Batched `Σ weight·x` for one Prism ML `PTQ1_0` row (the TQ1_0 codec on 128-element blocks)
/// against `m` [`Q8x32`] activations, as the fork's `ggml_vec_dot_ptq1_0_q8_0` pairs it with Q8_0:
/// the row expanded ONCE (`tq1_0_expand_row::<128>`, `−1` folded in), then
/// [`vec_dot_i8_blocks_q8x32`]. `in_f` must be a multiple of 128.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_ptq1_0_batch(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % PTQ1_0_QK,
        0,
        "vec_dot_ptq1_0_batch: in_f must be a multiple of 128"
    );
    let (weights, ds) = tq1_0_expand_row::<PTQ1_0_QK>(row, in_f);
    vec_dot_i8_blocks_q8x32::<PTQ1_0_QK>(&weights, &ds, q8s, in_f, out);
}

/// Bytes of one `QK`-weight block of the Q1_0 codec: an f16 `d` and `QK / 8` bytes of signs.
const fn q1_0_block_bytes(qk: usize) -> usize {
    2 + qk / 8
}

/// Expand a whole weight row of the Q1_0 codec on `QK`-element blocks (`[f16 d][u8 qs[QK / 8]]`:
/// `Q1_0` at `QK = 128`, Prism ML's `PQ1_0` at 64) to signed `i8` weights ONCE, `+1` where the
/// element's sign bit (`qs[j / 8] >> (j % 8)`, LSB first) is set and `−1` where it is clear, with
/// each block's `d` — mirrors `dequant_block` of either format EXACTLY. `in_f` must be a multiple
/// of `QK`.
fn q1_0_expand_row<const QK: usize>(row: &[u8], in_f: usize) -> (Vec<i8>, Vec<f32>) {
    let bpb = q1_0_block_bytes(QK);
    const {
        let spec = match QK {
            Q1_0_QK => Q1_0_BYTES,
            PQ1_0_QK => PQ1_0_BYTES,
            _ => panic!("the Q1_0 codec ships on Q1_0 and PQ1_0 blocks only"),
        };
        assert!(q1_0_block_bytes(QK) == spec);
    };
    let nb = in_f / QK;
    let mut weights = vec![0i8; nb * QK];
    let mut ds = vec![0f32; nb];
    let blocks = row[..nb * bpb].chunks_exact(bpb);
    for ((blk, w), d) in blocks.zip(weights.as_chunks_mut::<QK>().0).zip(&mut ds) {
        *d = rdf16(blk);
        for (j, wj) in w.iter_mut().enumerate() {
            *wj = if (blk[2 + j / 8] >> (j % 8)) & 1 != 0 {
                1
            } else {
                -1
            };
        }
    }
    (weights, ds)
}

/// Batched `Σ weight·x` for one row of the Q1_0 codec on `QK`-element blocks (`Q1_0` at 128,
/// Prism ML's `PQ1_0` at 64) against `m` [`Q8x32`] activations, as the fork's
/// `ggml_vec_dot_q1_0_q8_0` pairs it with Q8_0: the row expanded ONCE (`q1_0_expand_row`), then
/// [`vec_dot_i8_blocks_q8x32`]. `in_f` must be a multiple of `QK`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q1_0_batch<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    const {
        assert!(
            QK == PQ1_0_QK || QK == Q1_0_QK,
            "the Q1_0 codec ships at 64 and 128 only"
        )
    };
    debug_assert_eq!(
        in_f % QK,
        0,
        "vec_dot_q1_0_batch: in_f must be a multiple of the block size"
    );
    let (weights, ds) = q1_0_expand_row::<QK>(row, in_f);
    vec_dot_i8_blocks_q8x32::<QK>(&weights, &ds, q8s, in_f, out);
}

/// Batched dot for the Q2_0 codec ("Bonsai ternary", a simple LINEAR-offset quant like Q4_0, 2-bit
/// codes with offset −1: `y = d·(q−1)`, `q ∈ 0..3`) on `QK`-weight blocks: `Q2_0` is `QK = 64`,
/// Prism ML's `PQ2_0` is `QK = 128`, and every tier below is the same code at either size. The
/// `Q8x32` activation is 32-element, so each block `b` maps to `QK / 32` consecutive activation
/// sub-blocks `s = b·QK/32 + sub`, each carrying its own `d`/`bsum`. Per block
/// `Σ_{i} d·(q_i−1)·a_i = Σ_s q8.d[s]·d·(iprod_s − bsum[s])`, where `iprod_s` is the
/// unsigned·signed dot of the 2-bit codes with that sub-block's int8 activation. `in_f` must be a
/// multiple of `QK`: `Op::Linear` takes this kernel through `blk32_batch` only when it is. Block
/// stride is `2 + QK / 4` bytes (`[f16 d][u8 qs[QK / 4]]`); code `j` is
/// `(qs[j/4] >> ((j%4)*2)) & 3`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q2_0_batch<const CAPPED: bool, const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    const {
        assert!(
            QK == Q2_0_QK && q2_0_block_bytes(QK) == Q2_0_BYTES
                || QK == PQ2_0_QK && q2_0_block_bytes(QK) == PQ2_0_BYTES,
            "the Q2_0 codec ships at 64 and 128 only"
        )
    };
    debug_assert_eq!(
        in_f % QK,
        0,
        "vec_dot_q2_0_batch: in_f must be a multiple of the block size"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses the VNNI tier (AVX-512BW, AVX-512 VNNI and AVX-512VL). The
            // kernel runs `assert_q8x32_batch_bounds` before its first load, so the row, every
            // activation and `out` are long enough; the loads step through `QK / 32` sub-blocks of
            // 32 bytes in each block, so by that division none passes its block (no layout
            // assertion is involved).
            return unsafe { vec_dot_q2_0_batch_vnni::<QK>(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the first arm.
            return unsafe { vec_dot_q2_0_batch_avx2::<QK>(row, q8s, in_f, out) };
        }
    }
    vec_dot_q2_0_batch_scalar::<QK>(row, q8s, in_f, out);
}

/// Bytes of one `QK`-weight block of the Q2_0 codec: an f16 `d` and `QK / 4` bytes of codes.
pub(super) const fn q2_0_block_bytes(qk: usize) -> usize {
    2 + qk / 4
}

/// Unpack 16 packed `Q2_0`/`PQ2_0` bytes (64 2-bit unsigned codes, 4 per byte LSB-first) into two
/// AVX2 registers whose 128-bit lanes hold the four 16-weight quarters in interleaved order:
/// `lo = [b0..b3, b8..b11]` and `hi = [b4..b7, b12..b15]`.
///
/// The caller finishes the cross-lane fixup for its register width:
/// [`q2_0_unpack_64_avx2`] permutes into two contiguous 32-byte sub-blocks;
/// [`q2_0_unpack_64_zmm`] joins and shuffles into one contiguous 64-byte `zmm`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn q2_0_unpack_64_halves_avx2(raw16: __m128i) -> (__m256i, __m256i) {
    use std::arch::x86_64::*;
    let hi64 = _mm_unpackhi_epi64(raw16, raw16);
    let v = _mm256_set_m128i(hi64, raw16);
    let mask = _mm256_set1_epi8(0x03);
    let c0 = _mm256_and_si256(v, mask);
    let c1 = _mm256_and_si256(_mm256_srli_epi16::<2>(v), mask);
    let c2 = _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask);
    let c3 = _mm256_and_si256(_mm256_srli_epi16::<6>(v), mask);
    let p01 = _mm256_unpacklo_epi8(c0, c1);
    let p23 = _mm256_unpacklo_epi8(c2, c3);
    (
        _mm256_unpacklo_epi16(p01, p23),
        _mm256_unpackhi_epi16(p01, p23),
    )
}

/// Unpack 16 packed `Q2_0`/`PQ2_0` bytes into two contiguous 32-byte sub-blocks (`0..32`, `32..64`)
/// of unsigned 2-bit codes (`0..=3`) in registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn q2_0_unpack_64_avx2(raw16: __m128i) -> (__m256i, __m256i) {
    use std::arch::x86_64::*;
    let (lo, hi) = q2_0_unpack_64_halves_avx2(raw16);
    (
        _mm256_permute2x128_si256::<0x20>(lo, hi),
        _mm256_permute2x128_si256::<0x31>(lo, hi),
    )
}

/// Unpack 16 packed `Q2_0`/`PQ2_0` bytes into one contiguous 64-byte `zmm` (`0..64`) of unsigned
/// 2-bit codes (`0..=3`) in registers using AVX-512F only (no VBMI).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[inline]
fn q2_0_unpack_64_zmm(raw16: __m128i) -> __m512i {
    use std::arch::x86_64::*;
    let (lo, hi) = q2_0_unpack_64_halves_avx2(raw16);
    let z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
    _mm512_shuffle_i64x2::<0xD8>(z, z)
}

/// AVX2 kernel for `vec_dot_q2_0_batch`: unpacks each 16-byte / 64-weight group in registers
/// ([`q2_0_unpack_64_avx2`]) with zero heap allocation, then runs `maddubs(code_u8, q8_s8)` per
/// 32-element sub-block — codes ≤3 × |q8| ≤127 cannot saturate the i16 pair sums. For `m > 1`,
/// each unpacked 64-weight pair is reused across all activations in the batch; for `m == 1`, the
/// accumulator stays in a register. Bit-identical to the scalar oracle (integer dot exact; the
/// per-sub-block f32 adds stay separate and in scalar order).
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: `assert_q8x32_batch_bounds` runs before
/// the first load and bounds `row`, every activation in `q8s`, and `out`. Within each block of
/// `2 + QK / 4` bytes (`QK ∈ {64, 128}`), `pair < QK / 64` keeps `load128(blk, 2 + pair * 16)`
/// inside `blk`, and `s1 < nb * (QK / 32)` keeps both `load256(&q8.qs, s * 32)` inside `q8.qs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q2_0_batch_avx2<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const {
        assert!(QK == Q2_0_QK || QK == PQ2_0_QK);
    };
    let nb = in_f / QK;
    let subs = QK / 32;
    let bpr = q2_0_block_bytes(QK);
    assert_q8x32_batch_bounds(
        "vec_dot_q2_0_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(QK),
        true,
        out,
    );
    if q8s.is_empty() {
        return;
    }
    let ones = _mm256_set1_epi16(1i16);
    if let [q8] = q8s {
        let mut sumf = 0f32;
        // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and this fn
        // has the CPU features of the functions it calls.
        unsafe {
            for b in 0..nb {
                let blk = &row[b * bpr..b * bpr + bpr];
                let d = rdf16(&blk[0..2]);
                for pair in 0..subs / 2 {
                    let (code0, code1) = q2_0_unpack_64_avx2(load128(blk, 2 + pair * 16));
                    let s0 = subs * b + 2 * pair;
                    let s1 = s0 + 1;
                    let q8v0 = load256(&q8.qs, s0 * 32);
                    let iprod0 =
                        hadd_i32_ymm(_mm256_madd_epi16(_mm256_maddubs_epi16(code0, q8v0), ones));
                    sumf += d * q8.d[s0] * (iprod0 as f32 - q8.bsum[s0] as f32);
                    let q8v1 = load256(&q8.qs, s1 * 32);
                    let iprod1 =
                        hadd_i32_ymm(_mm256_madd_epi16(_mm256_maddubs_epi16(code1, q8v1), ones));
                    sumf += d * q8.d[s1] * (iprod1 as f32 - q8.bsum[s1] as f32);
                }
            }
        }
        out[0] = sumf;
        return;
    }
    out[..q8s.len()].fill(0.0);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and this fn has
    // the CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let d = rdf16(&blk[0..2]);
            for pair in 0..subs / 2 {
                let (code0, code1) = q2_0_unpack_64_avx2(load128(blk, 2 + pair * 16));
                let s0 = subs * b + 2 * pair;
                let s1 = s0 + 1;
                for (q8, o) in q8s.iter().zip(out.iter_mut()) {
                    let q8v0 = load256(&q8.qs, s0 * 32);
                    let iprod0 =
                        hadd_i32_ymm(_mm256_madd_epi16(_mm256_maddubs_epi16(code0, q8v0), ones));
                    *o += d * q8.d[s0] * (iprod0 as f32 - q8.bsum[s0] as f32);
                    let q8v1 = load256(&q8.qs, s1 * 32);
                    let iprod1 =
                        hadd_i32_ymm(_mm256_madd_epi16(_mm256_maddubs_epi16(code1, q8v1), ones));
                    *o += d * q8.d[s1] * (iprod1 as f32 - q8.bsum[s1] as f32);
                }
            }
        }
    }
}

/// AVX512-VNNI kernel for `vec_dot_q2_0_batch`: unpacks each 16-byte / 64-weight group in
/// registers into one `zmm` ([`q2_0_unpack_64_zmm`], two 32-element sub-blocks fill the 64 bytes
/// exactly) with zero heap allocation, then runs `dpbusd` in place of the maddubs+madd pair — the
/// low 8 i32 lanes are the first sub-block, the high 8 the second. See the AVX2 variant's
/// bit-identity note; the per-sub-block f32 adds stay separate and in scalar order.
///
/// # Safety
/// The CPU must have AVX-512BW, AVX-512 VNNI and AVX-512VL. No length is the caller's duty:
/// `assert_q8x32_batch_bounds` runs before the first load and bounds `row`, every activation in
/// `q8s`, and `out`. Within each block of `2 + QK / 4` bytes (`QK ∈ {64, 128}`), `pair < QK / 64`
/// keeps `load128(blk, 2 + pair * 16)` inside `blk`, and `s0 + 2 <= nb * (QK / 32)` keeps
/// `load512(&q8.qs, s0 * 32)` inside `q8.qs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q2_0_batch_vnni<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const {
        assert!(QK == Q2_0_QK || QK == PQ2_0_QK);
    };
    let nb = in_f / QK;
    let subs = QK / 32;
    let bpr = q2_0_block_bytes(QK);
    assert_q8x32_batch_bounds(
        "vec_dot_q2_0_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(QK),
        true,
        out,
    );
    if q8s.is_empty() {
        return;
    }
    let zero = _mm512_setzero_si512();
    if let [q8] = q8s {
        let mut sumf = 0f32;
        // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and this fn
        // has the CPU features of the functions it calls.
        unsafe {
            for b in 0..nb {
                let blk = &row[b * bpr..b * bpr + bpr];
                let d = rdf16(&blk[0..2]);
                for pair in 0..subs / 2 {
                    let s0 = subs * b + 2 * pair;
                    let s1 = s0 + 1;
                    let code_z = q2_0_unpack_64_zmm(load128(blk, 2 + pair * 16));
                    let qx_z = load512(&q8.qs, s0 * 32);
                    let sum32_z = _mm512_dpbusd_epi32(zero, code_z, qx_z);
                    let iprod0 = hadd_i32_ymm(_mm512_castsi512_si256(sum32_z));
                    let iprod1 = hadd_i32_ymm(_mm512_extracti64x4_epi64::<1>(sum32_z));
                    sumf += d * q8.d[s0] * (iprod0 as f32 - q8.bsum[s0] as f32);
                    sumf += d * q8.d[s1] * (iprod1 as f32 - q8.bsum[s1] as f32);
                }
            }
        }
        out[0] = sumf;
        return;
    }
    out[..q8s.len()].fill(0.0);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and this fn has
    // the CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let d = rdf16(&blk[0..2]);
            for pair in 0..subs / 2 {
                let s0 = subs * b + 2 * pair;
                let s1 = s0 + 1;
                let code_z = q2_0_unpack_64_zmm(load128(blk, 2 + pair * 16));
                for (q8, o) in q8s.iter().zip(out.iter_mut()) {
                    let qx_z = load512(&q8.qs, s0 * 32);
                    let sum32_z = _mm512_dpbusd_epi32(zero, code_z, qx_z);
                    let iprod0 = hadd_i32_ymm(_mm512_castsi512_si256(sum32_z));
                    let iprod1 = hadd_i32_ymm(_mm512_extracti64x4_epi64::<1>(sum32_z));
                    *o += d * q8.d[s0] * (iprod0 as f32 - q8.bsum[s0] as f32);
                    *o += d * q8.d[s1] * (iprod1 as f32 - q8.bsum[s1] as f32);
                }
            }
        }
    }
}

/// Scalar oracle for `vec_dot_q2_0_batch` (also the non-x86 path). Per `QK`-weight block: `QK / 32`
/// 32-element sub-blocks, each `d · q8.d[s] · (iprod_s − bsum[s])` with `iprod_s = Σ code·qa`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q2_0_batch_scalar<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / QK;
    let subs = QK / 32;
    let bpr = q2_0_block_bytes(QK);
    out[..q8s.len()].fill(0.0);
    if q8s.is_empty() {
        return;
    }
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        let d = rdf16(&blk[0..2]);
        let qs = &blk[2..bpr];
        for (q8, o) in q8s.iter().zip(out.iter_mut()) {
            for sub in 0..subs {
                let s = subs * b + sub;
                let q8b = &q8.qs[s * 32..s * 32 + 32];
                let mut iprod = 0i32;
                for (p, &qa) in q8b.iter().enumerate() {
                    let j = sub * 32 + p;
                    let code = ((qs[j / 4] >> ((j % 4) * 2)) & 3) as i32;
                    iprod += code * qa as i32;
                }
                *o += d * q8.d[s] * (iprod as f32 - q8.bsum[s] as f32);
            }
        }
    }
}
