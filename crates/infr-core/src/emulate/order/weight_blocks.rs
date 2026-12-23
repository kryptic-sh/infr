//! A weight's 32-element blocks as an int8 kernel reads them.

use crate::emulate::BLOCK;
use crate::tensor::DType;
use half::f16;

/// One 32-element block of a weight as an int8 kernel reads it: the signed codes of its integer
/// dot, the scale of each 16-element half (the same twice for a format with one scale per block),
/// and the minimum it takes off against the activation block's sum (zero for a symmetric format).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WBlock {
    pub q: [i8; BLOCK],
    pub s: [f32; 2],
    pub m: f32,
}

/// The f16 at byte `at` of `b`, widened.
pub fn f16_at(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

/// Q4_K's 6-bit scale and minimum of sub-block `j` from its 12 packed bytes (llama.cpp's
/// `get_scale_min_k4`).
fn q4k_scale_min(sc: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        (
            (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4),
            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
        )
    }
}

/// `bytes`, whole blocks of `dtype`, as the 32-element blocks an int8 kernel reads: from the GGUF
/// layouts (llama.cpp's `dequantize_row_*`, the Prism ML fork's for `PQ2_0`), element by element,
/// not from the shaders' word-wide unpacking. `the_weight_decomposition_is_the_host_dequant` holds
/// it to the host dequant.
pub fn decode(dtype: DType, bytes: &[u8]) -> Vec<WBlock> {
    let (epb, bpb) = crate::decode_spec::block_layout(dtype);
    assert!(
        bytes.len().is_multiple_of(bpb),
        "{} bytes are not whole {dtype:?} blocks",
        bytes.len()
    );
    let mut out = Vec::with_capacity(bytes.len() / bpb * epb / BLOCK);
    for blk in bytes.chunks(bpb) {
        match dtype {
            DType::Q8_0 => {
                let d = f16_at(blk, 0);
                let q = std::array::from_fn(|j| blk[2 + j] as i8);
                out.push(WBlock {
                    q,
                    s: [d; 2],
                    m: 0.0,
                });
            }
            DType::Q4_0 => {
                let d = f16_at(blk, 0);
                let q = std::array::from_fn(|j| {
                    let byte = blk[2 + j % 16];
                    let nibble = if j < 16 { byte & 0xF } else { byte >> 4 };
                    nibble as i8 - 8
                });
                out.push(WBlock {
                    q,
                    s: [d; 2],
                    m: 0.0,
                });
            }
            DType::Q5_0 => {
                let d = f16_at(blk, 0);
                let high = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let q = std::array::from_fn(|j| {
                    let byte = blk[6 + j % 16];
                    let nibble = if j < 16 { byte & 0xF } else { byte >> 4 };
                    (nibble | ((((high >> j) & 1) as u8) << 4)) as i8 - 16
                });
                out.push(WBlock {
                    q,
                    s: [d; 2],
                    m: 0.0,
                });
            }
            DType::Q4K => {
                let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
                let (sc, qs) = (&blk[4..16], &blk[16..144]);
                for j in 0..8 {
                    let (scale, min) = q4k_scale_min(sc, j);
                    let shift = 4 * (j % 2);
                    let q = std::array::from_fn(|e| ((qs[32 * (j / 2) + e] >> shift) & 0xF) as i8);
                    out.push(WBlock {
                        q,
                        s: [d * f32::from(scale); 2],
                        m: dmin * f32::from(min),
                    });
                }
            }
            DType::Q6K => {
                let d = f16_at(blk, 208);
                for b in 0..8 {
                    let (h, part) = (b / 4, b % 4);
                    let ql = &blk[64 * h..64 * h + 64];
                    let qh = &blk[128 + 32 * h..128 + 32 * h + 32];
                    let sc = &blk[192 + 8 * h..192 + 8 * h + 8];
                    let q = std::array::from_fn(|l| {
                        let (low, shift) = match part {
                            0 => (ql[l] & 0xF, 0),
                            1 => (ql[l + 32] & 0xF, 2),
                            2 => (ql[l] >> 4, 4),
                            _ => (ql[l + 32] >> 4, 6),
                        };
                        (low | (((qh[l] >> shift) & 3) << 4)) as i8 - 32
                    });
                    let scale = |i: usize| d * f32::from(sc[i] as i8);
                    out.push(WBlock {
                        q,
                        s: [scale(2 * part), scale(2 * part + 1)],
                        m: 0.0,
                    });
                }
            }
            DType::Q2_0 | DType::Pq2_0 => {
                // One f16 scale, then 2 bits an element in element order, `q - 1` times the scale.
                let d = f16_at(blk, 0);
                for codes in blk[2..].chunks(BLOCK / 4) {
                    let q =
                        std::array::from_fn(|j| ((codes[j / 4] >> (2 * (j % 4))) & 3) as i8 - 1);
                    out.push(WBlock {
                        q,
                        s: [d; 2],
                        m: 0.0,
                    });
                }
            }
            other => panic!("no int8 case over {other:?} weights"),
        }
    }
    out
}
