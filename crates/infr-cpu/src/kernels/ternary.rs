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

/// Expand one weight row's Q2_0-codec codes (2-bit, 0..3, the UNSIGNED pre-`−1` values) into a
/// flat `[nb*QK]` u8 buffer ONCE per row (mirrors `q4_0_expand_codes` with a `QK`-weight block).
/// Layout `flat[b*QK + j]` = code j of block b, so it aligns 1:1 with `Q8x32::qs` (block b's
/// sub-blocks occupy flat elements `b*QK + 32·sub ..`). `code j = (qs[j/4] >> ((j%4)*2))&3`.
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn q2_0_expand_codes<const QK: usize>(row: &[u8], nb: usize) -> (Vec<u8>, Vec<f32>) {
    let bpr = q2_0_block_bytes(QK);
    let mut flat = vec![0u8; nb * QK];
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        d_arr[b] = rdf16(&blk[0..2]);
        let qs = &blk[2..bpr];
        let f = &mut flat[b * QK..b * QK + QK];
        for (j, fj) in f.iter_mut().enumerate() {
            *fj = (qs[j / 4] >> ((j % 4) * 2)) & 3;
        }
    }
    (flat, d_arr)
}

/// AVX2 kernel for `vec_dot_q2_0_batch`: codes pre-expanded once (see [`q2_0_expand_codes`]), then
/// one `maddubs(code_u8, q8_s8)` block dot per (row, 32-sub-block) — codes ≤3 × |q8| ≤127 can't
/// saturate the i16 pair sums. Bit-identical to the scalar oracle (integer dot exact; the
/// per-sub-block f32 adds stay SEPARATE and in scalar order). Mirrors
/// [`vec_dot_q4_0_32_batch_avx2`] with offset 1 and `QK / 32` sub-blocks per block.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: `assert_q8x32_batch_bounds` runs before
/// the first load and bounds the row, every activation and `out`; the decoded codes are allocated
/// for this call's blocks. The loads step through `QK / 32` sub-blocks of 32 bytes in each block,
/// so by that division none passes its block (no layout assertion is involved).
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
    let nb = in_f / QK;
    let subs = QK / 32;
    assert_q8x32_batch_bounds(
        "vec_dot_q2_0_batch_avx2",
        row,
        nb.saturating_mul(q2_0_block_bytes(QK)),
        q8s,
        nb.saturating_mul(QK),
        true,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let (flat, d_arr) = q2_0_expand_codes::<QK>(row, nb);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            #[expect(
                clippy::needless_range_loop,
                reason = "`b` also numbers the block's sub-blocks in the activation"
            )]
            for b in 0..nb {
                let d = d_arr[b];
                for sub in 0..subs {
                    let s = subs * b + sub;
                    let code = load256(&flat, s * 32);
                    let q8v = load256(&q8.qs, s * 32);
                    let prod = _mm256_maddubs_epi16(code, q8v);
                    let sum32 = _mm256_madd_epi16(prod, ones);
                    let iprod = hadd_i32_ymm(sum32);
                    sumf += d * q8.d[s] * (iprod as f32 - q8.bsum[s] as f32);
                }
            }
            out[r] = sumf;
        }
    }
}

/// AVX512-VNNI kernel for `vec_dot_q2_0_batch`: one zmm per 64 weights (two 32-sub-blocks fill the
/// 64 bytes exactly), `dpbusd` in place of the maddubs+madd pair — the low 8 i32 lanes are the
/// first sub-block, the high 8 the second. See the AVX2 variant's bit-identity note; the
/// per-sub-block f32 adds stay SEPARATE and in scalar order. Mirrors
/// [`vec_dot_q4_0_32_batch_vnni`].
///
/// # Safety
/// The CPU must have AVX-512BW, AVX-512 VNNI and AVX-512VL. No length is the caller's duty:
/// `assert_q8x32_batch_bounds` runs before the first load and bounds the row, every activation and
/// `out`; the decoded codes are allocated for this call's blocks. The loads step through `QK / 32`
/// sub-blocks of 32 bytes in each block, so by that division none passes its block (no layout
/// assertion is involved).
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
    let nb = in_f / QK;
    let subs = QK / 32;
    assert_q8x32_batch_bounds(
        "vec_dot_q2_0_batch_vnni",
        row,
        nb.saturating_mul(q2_0_block_bytes(QK)),
        q8s,
        nb.saturating_mul(QK),
        true,
        out,
    );
    let (flat, d_arr) = q2_0_expand_codes::<QK>(row, nb);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for (r, q8) in q8s.iter().enumerate() {
            let mut sumf = 0f32;
            #[expect(
                clippy::needless_range_loop,
                reason = "`b` also numbers the block's sub-blocks in the activation"
            )]
            for b in 0..nb {
                let d = d_arr[b];
                for pair in 0..subs / 2 {
                    let s0 = subs * b + 2 * pair;
                    let s1 = s0 + 1;
                    let code_z = load512(&flat, s0 * 32);
                    let qx_z = load512(&q8.qs, s0 * 32);
                    let sum32_z = _mm512_dpbusd_epi32(_mm512_setzero_si512(), code_z, qx_z);
                    let lo_ymm = _mm512_castsi512_si256(sum32_z);
                    let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
                    let iprod0 = hadd_i32_ymm(lo_ymm);
                    let iprod1 = hadd_i32_ymm(hi_ymm);
                    sumf += d * q8.d[s0] * (iprod0 as f32 - q8.bsum[s0] as f32);
                    sumf += d * q8.d[s1] * (iprod1 as f32 - q8.bsum[s1] as f32);
                }
            }
            out[r] = sumf;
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
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr..b * bpr + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let qs = &blk[2..bpr];
            let d = d_arr[b];
            for sub in 0..subs {
                let s = subs * b + sub;
                let q8b = &q8.qs[s * 32..s * 32 + 32];
                let mut iprod = 0i32;
                for (p, &qa) in q8b.iter().enumerate() {
                    let j = sub * 32 + p;
                    let code = ((qs[j / 4] >> ((j % 4) * 2)) & 3) as i32;
                    iprod += code * qa as i32;
                }
                sumf += d * q8.d[s] * (iprod as f32 - q8.bsum[s] as f32);
            }
        }
        out[r] = sumf;
    }
}
