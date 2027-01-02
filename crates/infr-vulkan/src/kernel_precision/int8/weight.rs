//! The weights of the int8 cases: what a block of each format carries, and its uploaded bytes.

use super::*;

/// Whether a 32-element block of `dtype` carries a scale per 16-element half.
pub fn halves(dtype: DType) -> bool {
    dtype == DType::Q6K
}

/// Whether a block of `dtype` carries a minimum.
pub fn has_min(dtype: DType) -> bool {
    matches!(dtype, DType::Q4K | DType::Q5K | DType::Q4_1 | DType::Q5_1)
}

/// The decades the weights' block scales span.
const W_SCALE_DECADES: f32 = 2.0;

/// The byte offsets of the f16 scales (and the minimum's) in a block of `dtype`.
fn scale_offsets(dtype: DType) -> &'static [usize] {
    match dtype {
        DType::Q8_0
        | DType::Q4_0
        | DType::Q5_0
        | DType::Q2_0
        | DType::Pq2_0
        | DType::Iq4Nl
        | DType::Iq4Xs => &[0],
        DType::Q4K | DType::Q5K | DType::Q4_1 | DType::Q5_1 => &[0, 2],
        DType::Q2K => &[80, 82],
        DType::Q3K => &[108],
        DType::Q6K => &[208],
        other => panic!("no int8 case over {other:?} weights"),
    }
}

/// A valid weight of `elems` elements of `dtype`: [`infr_testkit::synth_weight`]'s, its f16 scales
/// spread over [`W_SCALE_DECADES`] block by block.
pub fn weight_bytes(dtype: DType, elems: usize, seed: u32) -> Vec<u8> {
    let mut w = infr_testkit::synth_weight(dtype, elems, seed);
    let (_, bpb) = infr_gguf::block_layout(dtype);
    let mut rng = Lcg::new(u64::from(seed) ^ 0x5ca1e);
    for blk in w.chunks_mut(bpb) {
        for &at in scale_offsets(dtype) {
            let v = f16_at(blk, at) * rng.value(true, W_SCALE_DECADES);
            blk[at..at + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
        }
    }
    w
}

/// The bytes the kernels may read past a weight's last block: their wide loads take whole
/// 16-byte words from the word the block starts in, so a block ending inside a word reads the
/// rest of it and the next.
const WEIGHT_TAIL: usize = 16;

/// The weight tensor's bytes as uploaded: `prefix` (the weights ahead of the case's, `w_off`
/// elements) then `rows`, zero-padded to whole words plus [`WEIGHT_TAIL`].
pub fn tensor_bytes(prefix: &[u8], rows: &[u8]) -> Vec<u8> {
    let mut v = [prefix, rows].concat();
    v.resize(v.len().next_multiple_of(4) + WEIGHT_TAIL, 0);
    v
}

/// [`decode`], with the formats it leaves out that have a two-code case: Q5_K, whose block is
/// Q4_K's with a plane of fifth bits between the header and the nibbles, and Q4_1 and Q5_1, whose
/// minimum is added, so [`WBlock::m`] holds it negated.
pub(super) fn decode_weight(dtype: DType, bytes: &[u8]) -> Vec<WBlock> {
    let (_, bpb) = infr_gguf::block_layout(dtype);
    let nibble = |qs: &[u8], e: usize| ((qs[e % 16] >> (4 * (e / 16))) & 0xF) as i8;
    let one_scale = |blk: &[u8], q: [i8; BLOCK]| WBlock {
        q,
        s: [f16_at(blk, 0); 2],
        m: -f16_at(blk, 2),
    };
    match dtype {
        DType::Q5K => bytes
            .chunks(bpb)
            .flat_map(|blk| {
                let (high, nibbles) = blk[16..].split_at(BLOCK);
                let mut sub = decode(DType::Q4K, &[&blk[..16], nibbles].concat());
                for (j, wb) in sub.iter_mut().enumerate() {
                    for (q, h) in wb.q.iter_mut().zip(high) {
                        *q |= (((h >> j) & 1) << 4) as i8;
                    }
                }
                sub
            })
            .collect(),
        DType::Q4_1 => bytes
            .chunks(bpb)
            .map(|blk| one_scale(blk, std::array::from_fn(|e| nibble(&blk[4..], e))))
            .collect(),
        DType::Q5_1 => bytes
            .chunks(bpb)
            .map(|blk| {
                let high = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let q = std::array::from_fn(|e| {
                    nibble(&blk[8..], e) | ((((high >> e) & 1) << 4) as i8)
                });
                one_scale(blk, q)
            })
            .collect(),
        _ => decode(dtype, bytes),
    }
}
