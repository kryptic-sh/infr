//! The sparse part of a split 32-element activation ([`Q8x32::hi`]) dotted with a weight row.
//!
//! Mirrors [`super::hi`] for the 32-element activation path (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
//! `IQ4_NL`, `MXFP4`, `NVFP4`, `Q2_0`, `PQ2_0`, `Q1_0`, `PQ1_0`, `PTQ1_0`, and non-256-multiple
//! `Q8_0`). Each [`HiPart`] is a one-32-block activation that is zero except at one or two
//! indices. Its dot is defined as the batch kernel's value on a single weight block holding that
//! part ([`vec_dot_hi_32_reference`]), evaluated here directly from the weight elements at the
//! part's codes so it gives the exact scalar bits at every SIMD tier.

use super::{
    IQ4NL_BYTES, IQ4NL_D, MXFP4_BYTES, MXFP4_D, NVFP4_BYTES, NVFP4_D, PQ1_0_BYTES, PQ1_0_QK,
    PQ2_0_BYTES, PQ2_0_QK, PTQ1_0_BYTES, PTQ1_0_QK, Q1_0_BYTES, Q1_0_QK, Q2_0_BYTES, Q2_0_QK,
    Q4_0_BYTES, Q4_0_D, Q4_1_BYTES, Q4_1_D, Q4_1_MIN, Q5_0_BYTES, Q5_0_D, Q5_1_BYTES, Q5_1_D,
    Q5_1_MIN, Q8_0_BYTES, Q8_0_D, TQ1_POW3,
};
use crate::quant::{HiPart, Q8x32};
use infr_core::tensor::DType;
use infr_gguf::dequant::{KVALUES_IQ4NL, KVALUES_MXFP4, e8m0_to_fp32_half, rdf16, ue4m3_to_fp32};

/// The sparse part of `q8` ([`Q8x32::hi`]) dotted with a weight row of `dt` over `in_f` inputs:
/// each part's one-block dot against the weight's matching block, summed from zero in the parts'
/// order. Every route that dots a `Q8x32` adds this to the dense result
/// (`dense + vec_dot_hi_32(..)`) for a row whose `hi` is not empty; a row with no sparse part adds
/// nothing.
pub fn vec_dot_hi_32(dt: DType, row: &[u8], q8: &Q8x32, _in_f: usize) -> f32 {
    q8.hi.iter().fold(0f32, |s, p| s + part_dot_32(dt, row, p))
}

/// [`vec_dot_hi_32`] by its definition: each part expanded to a one-weight-block `Q8x32` and
/// dotted by the format's `blk32` batch kernel at the tier `CAPPED` selects — or the scalar oracle
/// directly for the five cross-block vector-accumulated Bonsai formats (`Q2_0`, `PQ2_0`, `Q1_0`,
/// `PQ1_0`, `PTQ1_0`) — summed in `q8.hi` order. Tests hold [`vec_dot_hi_32`] to this bit for bit
/// across all formats and SIMD tiers.
#[cfg(test)]
pub fn vec_dot_hi_32_reference<const CAPPED: bool>(
    dt: DType,
    row: &[u8],
    q8: &Q8x32,
    _in_f: usize,
) -> f32 {
    let (qk, bpb) = infr_core::decode_spec::block_layout(dt);
    let subs = qk / 32;
    q8.hi.iter().fold(0f32, |s, p| {
        let wb = p.b / subs;
        let blk = &row[wb * bpb..wb * bpb + bpb];
        let act = [p.to_q8x32_in_block(qk)];
        let mut out = [0f32; 1];
        match dt {
            DType::Q8_0 => super::vec_dot_q8_0_32_batch::<CAPPED>(blk, &act, qk, &mut out),
            DType::Q4_0 => super::vec_dot_q4_0_32_batch::<CAPPED>(blk, &act, qk, &mut out),
            DType::Q4_1 => super::vec_dot_q4_1_32_batch::<CAPPED>(blk, &act, qk, &mut out),
            DType::Q5_0 => super::vec_dot_q5_0_32_batch::<CAPPED>(blk, &act, qk, &mut out),
            DType::Q5_1 => super::vec_dot_q5_1_32_batch::<CAPPED>(blk, &act, qk, &mut out),
            DType::Iq4Nl => super::vec_dot_iq4nl_32_batch::<CAPPED>(blk, &act, qk, &mut out),
            DType::Mxfp4 => super::vec_dot_mxfp4_32_batch::<CAPPED>(blk, &act, qk, &mut out),
            DType::Nvfp4 => super::vec_dot_nvfp4_batch::<CAPPED>(blk, &act, qk, &mut out),
            DType::Q2_0 => super::vec_dot_q2_0_batch_scalar::<Q2_0_QK>(blk, &act, qk, &mut out),
            DType::Pq2_0 => super::vec_dot_q2_0_batch_scalar::<PQ2_0_QK>(blk, &act, qk, &mut out),
            DType::Q1_0 => super::vec_dot_q1_0_batch_scalar::<Q1_0_QK>(blk, &act, qk, &mut out),
            DType::Pq1_0 => super::vec_dot_q1_0_batch_scalar::<PQ1_0_QK>(blk, &act, qk, &mut out),
            DType::Ptq1_0 => super::vec_dot_ptq1_0_batch_scalar(blk, &act, qk, &mut out),
            other => unreachable!("{other:?} does not take Q8x32 activations"),
        }
        s + out[0]
    })
}

/// The sparse parts of a batch of `Q8x32` activation rows, ready to add into an o-major output
/// (`Op::Linear` prefill, MoE router and expert banks). Returns `None` when no row has a sparse
/// part so ordinary batches pay nothing.
pub struct HiBatch32<'a> {
    dt: DType,
    in_f: usize,
    q8s: &'a [Q8x32],
    /// The activation rows with a sparse part, in row order.
    hot: Vec<usize>,
}

impl<'a> HiBatch32<'a> {
    /// The sparse parts of `q8s` against weights of `dt` over `in_f` inputs, or `None` when no
    /// row has one.
    pub(crate) fn new(dt: DType, in_f: usize, q8s: &'a [Q8x32]) -> Option<Self> {
        let hot: Vec<usize> = (0..q8s.len()).filter(|&r| !q8s[r].hi.is_empty()).collect();
        if hot.is_empty() {
            return None;
        }
        Some(Self { dt, in_f, q8s, hot })
    }

    /// Add every hot row's sparse dot into the o-major block `out` (`out[(o - o0) * m + r]`) of
    /// the `rows` weight rows from `o0`: each value becomes `dense + vec_dot_hi_32(..)`.
    pub(crate) fn add_o_major(
        &self,
        wbytes: &[u8],
        bpr: usize,
        o0: usize,
        rows: usize,
        out: &mut [f32],
        m: usize,
    ) {
        for l in 0..rows {
            let row = &wbytes[(o0 + l) * bpr..(o0 + l + 1) * bpr];
            for &r in &self.hot {
                out[l * m + r] += vec_dot_hi_32(self.dt, row, &self.q8s[r], self.in_f);
            }
        }
    }
}

/// Nibble code at index `i` (`0..32`) of a 16-byte packed-nibble block (`qs[j] & 0xF` for `j < 16`,
/// `qs[j - 16] >> 4` for `j >= 16`).
#[inline]
fn nib32(qs: &[u8], i: usize) -> u8 {
    if i < 16 {
        qs[i] & 0x0F
    } else {
        qs[i - 16] >> 4
    }
}

/// 5-bit code at index `i` (`0..32`) of a Q5_0 / Q5_1 block (`qh` high bits + 16-byte `qs`).
#[inline]
fn q5_code(qh: u32, qs: &[u8], i: usize) -> i32 {
    if i < 16 {
        let xh = ((qh >> i) << 4) & 0x10;
        ((qs[i] as u32 & 0x0F) | xh) as i32
    } else {
        let j = i - 16;
        let xh = (qh >> (j + 12)) & 0x10;
        ((qs[j] as u32 >> 4) | xh) as i32
    }
}

/// One 32-element sparse part's dot with its matching weight block in `row`: the scalar batch
/// kernel's exact expression for that block.
fn part_dot_32(dt: DType, row: &[u8], p: &HiPart) -> f32 {
    let (dh, c) = (p.d, p.codes());
    match dt {
        DType::Q8_0 => {
            let blk = &row[p.b * Q8_0_BYTES..p.b * Q8_0_BYTES + Q8_0_BYTES];
            let d = rdf16(&blk[Q8_0_D..Q8_0_D + 2]);
            let mut iprod = 0i32;
            for &(i, q) in c {
                iprod += blk[2 + i as usize] as i8 as i32 * q as i32;
            }
            0f32 + d * dh * iprod as f32
        }
        DType::Q4_0 => {
            let blk = &row[p.b * Q4_0_BYTES..p.b * Q4_0_BYTES + Q4_0_BYTES];
            let d = rdf16(&blk[Q4_0_D..Q4_0_D + 2]);
            let qs = &blk[2..Q4_0_BYTES];
            let (mut iprod, mut bsum) = (0i32, 0i32);
            for &(i, q) in c {
                iprod += nib32(qs, i as usize) as i32 * q as i32;
                bsum += q as i32;
            }
            0f32 + d * dh * (iprod as f32 - 8.0 * bsum as f32)
        }
        DType::Q4_1 => {
            let blk = &row[p.b * Q4_1_BYTES..p.b * Q4_1_BYTES + Q4_1_BYTES];
            let d = rdf16(&blk[Q4_1_D..Q4_1_D + 2]);
            let m = rdf16(&blk[Q4_1_MIN..Q4_1_MIN + 2]);
            let qs = &blk[4..Q4_1_BYTES];
            let (mut iprod, mut bsum) = (0i32, 0i32);
            for &(i, q) in c {
                iprod += nib32(qs, i as usize) as i32 * q as i32;
                bsum += q as i32;
            }
            0f32 + dh * (d * iprod as f32 + m * bsum as f32)
        }
        DType::Q5_0 => {
            let blk = &row[p.b * Q5_0_BYTES..p.b * Q5_0_BYTES + Q5_0_BYTES];
            let d = rdf16(&blk[Q5_0_D..Q5_0_D + 2]);
            let qh = u32::from_le_bytes(blk[2..6].try_into().expect("4-byte qh"));
            let qs = &blk[6..Q5_0_BYTES];
            let (mut iprod, mut bsum) = (0i32, 0i32);
            for &(i, q) in c {
                iprod += q5_code(qh, qs, i as usize) * q as i32;
                bsum += q as i32;
            }
            0f32 + d * dh * (iprod as f32 - 16.0 * bsum as f32)
        }
        DType::Q5_1 => {
            let blk = &row[p.b * Q5_1_BYTES..p.b * Q5_1_BYTES + Q5_1_BYTES];
            let d = rdf16(&blk[Q5_1_D..Q5_1_D + 2]);
            let m = rdf16(&blk[Q5_1_MIN..Q5_1_MIN + 2]);
            let qh = u32::from_le_bytes(blk[4..8].try_into().expect("4-byte qh"));
            let qs = &blk[8..Q5_1_BYTES];
            let (mut iprod, mut bsum) = (0i32, 0i32);
            for &(i, q) in c {
                iprod += q5_code(qh, qs, i as usize) * q as i32;
                bsum += q as i32;
            }
            0f32 + dh * (d * iprod as f32 + m * bsum as f32)
        }
        DType::Iq4Nl => {
            let blk = &row[p.b * IQ4NL_BYTES..p.b * IQ4NL_BYTES + IQ4NL_BYTES];
            let d = rdf16(&blk[IQ4NL_D..IQ4NL_D + 2]);
            let qs = &blk[2..IQ4NL_BYTES];
            let mut iprod = 0i32;
            for &(i, q) in c {
                let w = KVALUES_IQ4NL[nib32(qs, i as usize) as usize] as i32;
                iprod += w * q as i32;
            }
            0f32 + d * dh * iprod as f32
        }
        DType::Mxfp4 => {
            let blk = &row[p.b * MXFP4_BYTES..p.b * MXFP4_BYTES + MXFP4_BYTES];
            let d = e8m0_to_fp32_half(blk[MXFP4_D]);
            let qs = &blk[1..MXFP4_BYTES];
            let mut iprod = 0i32;
            for &(i, q) in c {
                let w = KVALUES_MXFP4[nib32(qs, i as usize) as usize] as i32;
                iprod += w * q as i32;
            }
            0f32 + d * dh * iprod as f32
        }
        DType::Nvfp4 => {
            let (wb, u) = (p.b / 2, p.b % 2);
            let blk = &row[wb * NVFP4_BYTES..wb * NVFP4_BYTES + NVFP4_BYTES];
            let qs = &blk[4..NVFP4_BYTES];
            let mut sumf = 0f32;
            for half in 0..2usize {
                let s = 2 * u + half;
                let ds = ue4m3_to_fp32(blk[NVFP4_D + s]);
                let code = &qs[s * 8..s * 8 + 8];
                let mut iprod = 0i32;
                for &(i, q) in c {
                    let i = i as usize;
                    if i / 16 == half {
                        let k = i % 16;
                        let nib = if k < 8 {
                            code[k] & 0x0F
                        } else {
                            code[k - 8] >> 4
                        };
                        iprod += KVALUES_MXFP4[nib as usize] as i32 * q as i32;
                    }
                }
                sumf += ds * dh * iprod as f32;
            }
            sumf
        }
        DType::Q2_0 => q2_0_part::<Q2_0_QK, Q2_0_BYTES>(row, p),
        DType::Pq2_0 => q2_0_part::<PQ2_0_QK, PQ2_0_BYTES>(row, p),
        DType::Q1_0 => q1_0_part::<Q1_0_QK, Q1_0_BYTES>(row, p),
        DType::Pq1_0 => q1_0_part::<PQ1_0_QK, PQ1_0_BYTES>(row, p),
        DType::Ptq1_0 => {
            let subs = PTQ1_0_QK / 32;
            let (wb, sub) = (p.b / subs, p.b % subs);
            let blk = &row[wb * PTQ1_0_BYTES..wb * PTQ1_0_BYTES + PTQ1_0_BYTES];
            let d = rdf16(&blk[26..28]);
            let mut iprod = 0i32;
            for &(i, q) in c {
                let idx = sub * 32 + i as usize;
                let (byte, n) = match idx {
                    0..80 => (blk[idx % 16], idx / 16),
                    80..120 => (blk[16 + (idx - 80) % 8], (idx - 80) / 8),
                    _ => (blk[24 + (idx - 120) % 2], (idx - 120) / 2),
                };
                let digit = ((byte.wrapping_mul(TQ1_POW3[n]) as u16 * 3) >> 8) as i32;
                iprod += (digit - 1) * q as i32;
            }
            0f32 + d * (0f32 + dh * iprod as f32)
        }
        other => unreachable!("{other:?} does not take Q8x32 activations"),
    }
}

/// Sparse part dot for `Q2_0` (`QK = 64`) and `PQ2_0` (`QK = 128`).
fn q2_0_part<const QK: usize, const BYTES: usize>(row: &[u8], p: &HiPart) -> f32 {
    let subs = QK / 32;
    let (wb, sub) = (p.b / subs, p.b % subs);
    let blk = &row[wb * BYTES..wb * BYTES + BYTES];
    let d = rdf16(&blk[0..2]);
    let qs = &blk[2..BYTES];
    let (mut iprod, mut bsum) = (0i32, 0i32);
    for &(i, q) in p.codes() {
        let j = sub * 32 + i as usize;
        let code = ((qs[j / 4] >> ((j % 4) * 2)) & 3) as i32;
        iprod += code * q as i32;
        bsum += q as i32;
    }
    if d.is_finite() {
        return 0f32 + d * p.d * (iprod as f32 - bsum as f32);
    }
    // Non-finite weight scale: run the sub-block loop in order so the NaN payload/sign matches
    // `vec_dot_q2_0_batch_scalar` bit for bit.
    let mut sumf = 0f32;
    for s in 0..subs {
        let (ds, diff) = if s == sub {
            (p.d, iprod as f32 - bsum as f32)
        } else {
            (0f32, 0f32)
        };
        sumf += d * ds * diff;
    }
    sumf
}

/// Sparse part dot for `Q1_0` (`QK = 128`) and `PQ1_0` (`QK = 64`).
fn q1_0_part<const QK: usize, const BYTES: usize>(row: &[u8], p: &HiPart) -> f32 {
    let subs = QK / 32;
    let (wb, sub) = (p.b / subs, p.b % subs);
    let blk = &row[wb * BYTES..wb * BYTES + BYTES];
    let d = rdf16(&blk[0..2]);
    let mut iprod = 0i32;
    for &(i, q) in p.codes() {
        let j = sub * 32 + i as usize;
        let w = if (blk[2 + j / 8] >> (j % 8)) & 1 != 0 {
            1
        } else {
            -1
        };
        iprod += w * q as i32;
    }
    0f32 + d * (0f32 + p.d * iprod as f32)
}
