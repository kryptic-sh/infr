//! Ternary and 1/2-bit formats without a grid: TQ, PTQ, Q2_0, PQ2_0, Q1_0, PQ1_0 and I2S.
use super::rdf16;
use infr_core::decode_spec::block_layout;
use infr_core::DType;

/// The `Q2_0` codec on `qk`-element blocks (`[half d][u8 qs[qk / 4]]`): `Q2_0` (Bonsai's ternary
/// format) is `qk = 64` (18 B), Prism ML's `PQ2_0` is `qk = 128` (34 B). 2 bits per element,
/// packed sequentially: `q = (qs[j / 4] >> ((j % 4) * 2)) & 3` in `0..=3`, and `y = (q - 1) * d`,
/// so `{-d, 0, +d, +2d}`.
///
/// Ref: llama.cpp dequantize_row_q2_0 (ggml-quants.c) and the Prism fork's
/// dequantize_row_pq2_0 (ggml-quants.c).
pub(super) fn dequant_q2_0_codec(bytes: &[u8], qk: usize) -> Vec<f32> {
    let bpb = 2 + qk / 4;
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qk];
    for (blk, o) in bytes.chunks_exact(bpb).zip(out.chunks_exact_mut(qk)) {
        let d = rdf16(blk);
        let qs = &blk[2..];
        for (j, y) in o.iter_mut().enumerate() {
            let q = ((qs[j / 4] >> ((j % 4) * 2)) & 3) as i32;
            *y = (q - 1) as f32 * d;
        }
    }
    out
}

/// The `Q1_0` codec on `qk`-element blocks (`[half d][u8 qs[qk / 8]]`): `Q1_0` is `qk = 128`
/// (18 B; upstream llama.cpp), Prism ML's `PQ1_0` is `qk = 64` (10 B). One sign bit per element,
/// LSB first: `y = d` when `(qs[j / 8] >> (j % 8)) & 1` is set, else `-d`.
///
/// Ref: llama.cpp dequantize_row_q1_0, the Prism fork's dequantize_row_pq1_0.
pub(super) fn dequant_q1_0_codec(bytes: &[u8], qk: usize) -> Vec<f32> {
    let bpb = 2 + qk / 8;
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qk];
    for (blk, o) in bytes.chunks_exact(bpb).zip(out.chunks_exact_mut(qk)) {
        let d = rdf16(blk);
        let qs = &blk[2..];
        for (j, y) in o.iter_mut().enumerate() {
            *y = if (qs[j / 8] >> (j % 8)) & 1 != 0 {
                d
            } else {
                -d
            };
        }
    }
    out
}

/// The `TQ1_0` codec on `qk`-element blocks (`[u8 qs[(qk - qk/16) / 5]][u8 qh[qk / 64]][half d]`):
/// `TQ1_0` is `qk = 256` (54 B), Prism ML's `PTQ1_0` is `qk = 128` (28 B). Each `qs` byte holds
/// five base-3 digits and each `qh` byte four, digit `n` of byte `b` being
/// `((b·3ⁿ mod 256)·3) >> 8` in `0..=2`, and `y = (digit - 1) * d`. `qs` is read in runs of 32,
/// then 16, then 8 bytes, as many of each as fit (TQ1_0: 32 + 16; PTQ1_0: 16 + 8); a run of `c`
/// bytes gives `5·c` elements, digit `n` of its byte `m` landing at `n·c + m`. The `qh` bytes come
/// last, digit `n` of byte `h` at `n·(qk / 64) + h`.
///
/// Ref: llama.cpp dequantize_row_tq1_0, the Prism fork's dequantize_row_ptq1_0
/// (ggml-quants.c).
pub(super) fn dequant_tq1_0_codec(bytes: &[u8], qk: usize) -> Vec<f32> {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let digit = |b: u8, n: usize| (((b.wrapping_mul(POW3[n]) as u16) * 3) >> 8) as i16;
    let (n_qs, n_qh) = ((qk - 4 * qk / 64) / 5, qk / 64);
    let bpb = n_qs + n_qh + 2;
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qk];
    for (blk, o) in bytes.chunks_exact(bpb).zip(out.chunks_exact_mut(qk)) {
        let (qs, qh) = (&blk[..n_qs], &blk[n_qs..n_qs + n_qh]);
        let d = rdf16(&blk[n_qs + n_qh..]);
        let mut y = 0usize;
        let mut j = 0usize;
        for c in [32usize, 16, 8] {
            while j + c <= n_qs {
                for n in 0..5 {
                    for m in 0..c {
                        o[y + n * c + m] = (digit(qs[j + m], n) - 1) as f32 * d;
                    }
                }
                y += 5 * c;
                j += c;
            }
        }
        for n in 0..4 {
            for (h, &b) in qh.iter().enumerate() {
                o[y + n * n_qh + h] = (digit(b, n) - 1) as f32 * d;
            }
        }
    }
    out
}

/// Elements per interleaved i2_s code group. [`dequant_codebook`](super::dequant_codebook)'s I2S
/// decoder addresses whole groups only, so the loader rejects an i2_s tensor whose element count is
/// not a multiple.
pub const I2S_GROUP_ELEMS: usize = 128;

/// TQ2_0: block = `[u8 qs[64]][half d]`, 66 bytes, QK_K=256
///
/// ```text
/// 2 bits per element; 4 elements packed per byte; two 32-byte passes.
///   For each 32-byte chunk j, for l in 0..4, for m in 0..32:
///     q = (qs[j+m] >> (l*2)) & 3  ∈ {0,1,2,3}
///     y = (q - 1) * d
/// ```
/// Ref: llama.cpp dequantize_row_tq2_0 (ggml-quants.c)
pub(super) fn dequant_tq2_0(bytes: &[u8]) -> Vec<f32> {
    let (qpb, bpb) = const { block_layout(DType::Tq2_0) };
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qpb];
    for b in 0..nblk {
        let blk = &bytes[b * bpb..(b + 1) * bpb];
        let qs = &blk[0..64];
        let d = rdf16(&blk[64..66]);
        let base = b * qpb;
        let mut outoff = 0usize;
        // Two 32-byte chunks (j=0, j=32)
        for chunk in 0..2usize {
            let j = chunk * 32;
            for l in 0..4usize {
                for m in 0..32usize {
                    let q = ((qs[j + m] >> (l * 2)) & 3) as i32;
                    out[base + outoff] = (q - 1) as f32 * d;
                    outoff += 1;
                }
            }
        }
    }
    out
}

/// I2S (BitNet i2_s): ternary {-1,0,+1}, 2 bits/elem + ONE per-tensor f32 scale
///
/// Layout (microsoft/BitNet, quantize_i2_s / ggml_vec_dot_i2_i8_s, x86 build): `numel/4`
/// packed bytes, then a trailing f32 `scale`. Codes are packed INTERLEAVED in groups of
/// `G = I2S_GROUP_ELEMS`: element `e = i*G + j` (natural row-major order) → byte
/// `i*G/4 + j%(G/4)`, in the 2-bit field at shift `6 - 2*(j/(G/4))`. Code `q ∈ {0,1,2}` maps
/// to `q-1 ∈ {-1,0,+1}` and `y = (q-1) * scale`. Every nonzero element of a tensor has the
/// same magnitude, so one `scale` serves all of it. Rows never split a group: `Gguf::open`
/// rejects a numel that is not a multiple of G.
pub(super) fn dequant_i2s(bytes: &[u8]) -> Vec<f32> {
    // The slice is `numel/4` packed bytes + a 4-byte f32 scale at the tail (see
    // `tensor_nbytes`), or empty for an empty tensor, which has no scale. A short or
    // partial-group slice cannot address a whole interleaved group (see `dequant_block`
    // for the checked error path); return empty rather than indexing out of bounds.
    let lane = I2S_GROUP_ELEMS / 4;
    let Some(packed) = bytes.len().checked_sub(4) else {
        return Vec::new();
    };
    if packed == 0 || !packed.is_multiple_of(lane) {
        return Vec::new();
    }
    let numel = packed * 4;
    let scale = f32::from_le_bytes([
        bytes[packed],
        bytes[packed + 1],
        bytes[packed + 2],
        bytes[packed + 3],
    ]);
    let mut out = vec![0.0f32; numel];
    #[expect(
        clippy::needless_range_loop,
        reason = "the element index picks both the output slot and, by group and lane, its 2-bit code"
    )]
    for e in 0..numel {
        let i = e / I2S_GROUP_ELEMS;
        let j = e % I2S_GROUP_ELEMS;
        let byte = bytes[i * lane + (j % lane)];
        let shift = 6 - 2 * (j / lane);
        let code = (byte >> shift) & 3;
        out[e] = (code as f32 - 1.0) * scale;
    }
    out
}

#[cfg(test)]
#[path = "ternary_tests.rs"]
mod dequant_tests;
