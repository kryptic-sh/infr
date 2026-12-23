//! The IQ codebook quants (IQ1 to IQ4): their offset, codebook and grid expansions.
use super::rdf16;
use infr_core::decode_spec::block_layout;
use infr_core::DType;

/// IQ1_S / IQ1_M delta offset applied to each grid element.
///
/// Ref: llama.cpp ggml-common.h: `#define IQ1S_DELTA 0.125f`
pub const IQ1S_DELTA: f32 = 0.125;

/// IQ4_NL / IQ4_XS 16-entry signed-integer codebook.
///
/// Ref: llama.cpp ggml-common.h `kvalues_iq4nl`
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Shared IQ sign+scale expansion: for `n` elements, decode signed byte `j` from the
/// packed `grid`, negate it per `KMASK_IQ2XS[sign_off + j]`, scale by `db`, and write
/// into `out[..n]`. IQ2_XXS / IQ2_XS / IQ2_S take a whole group per sign byte (n=8,
/// sign_off=0); IQ3_XXS / IQ3_S share one sign byte between two n=4 halves (sign_off 0
/// and 4). Multiplying by the ±1 sign is exact, so only `db * gv` rounds.
#[inline]
fn apply_signs(out: &mut [f32], grid: u64, signs: u8, sign_off: usize, n: usize, db: f32) {
    use infr_core::iquant_grids::KMASK_IQ2XS;
    for j in 0..n {
        let gv = ((grid >> (8 * j)) & 0xFF) as i8 as f32;
        let sign = if signs & KMASK_IQ2XS[sign_off + j] != 0 {
            -1.0
        } else {
            1.0
        };
        out[j] = db * gv * sign;
    }
}

/// The IQ1 offset added to every grid value of a group of 8, negated when its sign bit is set.
#[inline]
fn iq1_delta(negative: bool) -> f32 {
    if negative {
        -IQ1S_DELTA
    } else {
        IQ1S_DELTA
    }
}

/// IQ1 grid expansion: decode the 8 signed bytes of `grid`, offset each by `delta`, scale by
/// `dl`, and write into `out[..8]`.
#[inline]
fn apply_delta(out: &mut [f32], grid: u64, delta: f32, dl: f32) {
    #[expect(
        clippy::needless_range_loop,
        reason = "the lane picks both the output slot and its byte of `grid`"
    )]
    for j in 0..8 {
        let gv = ((grid >> (8 * j)) & 0xFF) as i8 as f32;
        out[j] = dl * (gv + delta);
    }
}

/// IQ4_NL: y = `d * kvalues_iq4nl[q4]`, QK4_NL=32
///
/// ```text
/// Block: [half d][uint8 qs[16]], 18 bytes
/// y[j]    = d * kv[qs[j] & 0xF]  for j in 0..16 → elements  0..15
/// y[j+16] = d * kv[qs[j] >>  4]  for j in 0..16 → elements 16..31
/// ```
/// Ref: llama.cpp dequantize_row_iq4_nl (ggml-quants.c)
pub(super) fn dequant_iq4_nl(bytes: &[u8]) -> Vec<f32> {
    let (qpb, bpb) = const { block_layout(DType::Iq4Nl) };
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qpb];
    for b in 0..nblk {
        let blk = &bytes[b * bpb..(b + 1) * bpb];
        let d = rdf16(blk);
        let qs = &blk[2..18];
        let base = b * qpb;
        for j in 0..16 {
            out[base + j] = d * KVALUES_IQ4NL[(qs[j] & 0xF) as usize] as f32;
            out[base + j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
    }
    out
}

/// IQ4_XS: y = `d*(ls-32) * kvalues_iq4nl[q4]`, QK_K=256
///
/// ```text
/// Block: [half d][uint16 scales_h][uint8 scales_l[4]][uint8 qs[128]], 136 bytes
/// 8 sub-blocks of 32 elements each; ls = 6-bit scale per sub-block
/// y[j+0]  = dl * kv[qs[j] & 0xF] for j in 0..16 → elements  0..15 of sub-block
/// y[j+16] = dl * kv[qs[j] >>  4] for j in 0..16 → elements 16..31 of sub-block
/// ```
/// Ref: llama.cpp dequantize_row_iq4_xs (ggml-quants.c)
pub(super) fn dequant_iq4_xs(bytes: &[u8]) -> Vec<f32> {
    let (qpb, bpb) = const { block_layout(DType::Iq4Xs) };
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qpb];
    for b in 0..nblk {
        let blk = &bytes[b * bpb..(b + 1) * bpb];
        let d = rdf16(blk);
        let scales_h = u16::from_le_bytes(blk[2..4].try_into().unwrap());
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let base = b * qpb;
        let mut qoff = 0usize;
        let mut outoff = 0usize;
        for ib in 0..8usize {
            // 6-bit ls: lower 4 bits from scales_l, upper 2 bits from scales_h
            let lo = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as u32;
            let hi = ((scales_h >> (2 * ib)) & 3) as u32;
            let ls = lo | (hi << 4);
            let dl = d * (ls as i32 - 32) as f32;
            for j in 0..16 {
                out[base + outoff + j] = dl * KVALUES_IQ4NL[(qs[qoff + j] & 0xF) as usize] as f32;
                out[base + outoff + j + 16] =
                    dl * KVALUES_IQ4NL[(qs[qoff + j] >> 4) as usize] as f32;
            }
            qoff += 16;
            outoff += 32;
        }
    }
    out
}

/// IQ2_XXS: block = `[half d][uint16 qs[32]]`, 66 bytes, QK_K=256
///
/// ```text
/// Each super-block has 8 sub-blocks of 32 elements.  For each sub-block:
///   aux32[0] = 4 grid indices (one byte each, into iq2xxs_grid[256])
///   aux32[1] = sign pack: bits[6:0]*4 = four 7-bit sign indices + bits[31:28] = scale
///   db = d * (0.5 + (aux32[1] >> 28)) * 0.25
///   grid[j] = ((iq2xxs_grid[idx] >> (8*j)) & 0xFF) as i8  (for j in 0..8)
///   y[j] = db * grid[j] * (if ksigns[sign_idx] & (1<<j) { -1 } else { 1 })
/// ```
/// Ref: llama.cpp dequantize_row_iq2_xxs (ggml-quants.c)
pub(super) fn dequant_iq2_xxs(bytes: &[u8]) -> Vec<f32> {
    use infr_core::iquant_grids::{IQ2XXS_GRID, KSIGNS_IQ2XS};
    let (qpb, bpb) = const { block_layout(DType::Iq2Xxs) };
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qpb];
    for b in 0..nblk {
        let blk = &bytes[b * bpb..(b + 1) * bpb];
        let d = rdf16(blk);
        // qs as raw bytes (64 bytes = 32 uint16s)
        let qs = &blk[2..66];
        let base = b * qpb;
        let mut outoff = 0usize;
        for ib32 in 0..8usize {
            // read 8 bytes at offset 8*ib32 within qs
            let off = ib32 * 8;
            let aux0 = u32::from_le_bytes(qs[off..off + 4].try_into().unwrap());
            let aux1 = u32::from_le_bytes(qs[off + 4..off + 8].try_into().unwrap());
            let scale_mag = aux1 >> 28;
            let db = d * (0.5 + scale_mag as f32) * 0.25;
            let aux0_bytes = aux0.to_le_bytes();
            #[expect(
                clippy::needless_range_loop,
                reason = "the lane picks both its grid index byte and its 7-bit field of `aux1`"
            )]
            for l in 0..4usize {
                let grid_idx = aux0_bytes[l] as usize;
                let sign_idx = ((aux1 >> (7 * l)) & 127) as usize;
                let grid_u64 = IQ2XXS_GRID[grid_idx];
                let signs = KSIGNS_IQ2XS[sign_idx];
                apply_signs(&mut out[base + outoff..], grid_u64, signs, 0, 8, db);
                outoff += 8;
            }
        }
    }
    out
}

/// IQ2_XS: block = `[half d][uint16 qs[32]][uint8 scales[8]]`, 74 bytes
///
/// ```text
/// 8 sub-blocks of 32 elements each (4 groups of 8 per sub-block).
///   db[0] = d * (0.5 + (scales[ib32] & 0xf)) * 0.25
///   db[1] = d * (0.5 + (scales[ib32] >> 4)) * 0.25
///   For l in 0..4: grid = iq2xs_grid[qs16[l] & 511]  (9-bit index)
///                  signs = ksigns[qs16[l] >> 9]        (7-bit sign)
///                  dl = db[l/2]
/// ```
/// Ref: llama.cpp dequantize_row_iq2_xs (ggml-quants.c)
pub(super) fn dequant_iq2_xs(bytes: &[u8]) -> Vec<f32> {
    use infr_core::iquant_grids::{IQ2XS_GRID, KSIGNS_IQ2XS};
    let (qpb, bpb) = const { block_layout(DType::Iq2Xs) };
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qpb];
    for b in 0..nblk {
        let blk = &bytes[b * bpb..(b + 1) * bpb];
        let d = rdf16(blk);
        // qs as uint16 array (64 bytes = 32 entries)
        let qs_raw = &blk[2..66];
        let scales = &blk[66..74];
        let base = b * qpb;
        let mut outoff = 0usize;
        #[expect(
            clippy::needless_range_loop,
            reason = "the sub-block index picks both its scale byte and its words of `qs_raw`"
        )]
        for ib32 in 0..8usize {
            let sc = scales[ib32];
            let db0 = d * (0.5 + (sc & 0xf) as f32) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
            for l in 0..4usize {
                let qoff = (ib32 * 4 + l) * 2;
                let qs16 = u16::from_le_bytes(qs_raw[qoff..qoff + 2].try_into().unwrap());
                let grid_idx = (qs16 & 511) as usize;
                let sign_idx = (qs16 >> 9) as usize;
                let grid_u64 = IQ2XS_GRID[grid_idx];
                let signs = KSIGNS_IQ2XS[sign_idx];
                let dl = if l < 2 { db0 } else { db1 };
                apply_signs(&mut out[base + outoff..], grid_u64, signs, 0, 8, dl);
                outoff += 8;
            }
        }
    }
    out
}

/// IQ2_S: block = `[half d][u8 qs[64]][u8 qh[8]][u8 scales[8]]`, 82 bytes
///
/// ```text
/// First 32 bytes of qs = 8-bit grid indices (low bits);
/// next 32 bytes = per-group sign bytes. qh = 2-bit high bits per entry.
///   grid_idx = qs[l] | ((qh[ib32] << (8-2*l)) & 0x300)  (10-bit → iq2s_grid[1024])
/// ```
/// Ref: llama.cpp dequantize_row_iq2_s (ggml-quants.c)
pub(super) fn dequant_iq2_s(bytes: &[u8]) -> Vec<f32> {
    use infr_core::iquant_grids::IQ2S_GRID;
    let (qpb, bpb) = const { block_layout(DType::Iq2S) };
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qpb];
    for b in 0..nblk {
        let blk = &bytes[b * bpb..(b + 1) * bpb];
        let d = rdf16(blk);
        let qs_all = &blk[2..66]; // 64 bytes
        let qh = &blk[66..74]; // 8 bytes
        let scales = &blk[74..82]; // 8 bytes
        let base = b * qpb;
        let mut outoff = 0usize;
        for ib32 in 0..8usize {
            let sc = scales[ib32];
            let db0 = d * (0.5 + (sc & 0xf) as f32) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
            let qh_byte = qh[ib32];
            for l in 0..4usize {
                let qs_idx = ib32 * 4 + l;
                let sgn_idx = ib32 * 4 + l + 32; // signs start at qs_all[32]
                let qs_byte = qs_all[qs_idx];
                let sign_byte = qs_all[sgn_idx];
                // high 2 bits: shift = 8 - 2*l; mask 0x300
                let hi = ((qh_byte as u32).wrapping_shl((8 - 2 * l) as u32)) & 0x300;
                let grid_idx = (qs_byte as usize) | (hi as usize);
                let grid_u64 = IQ2S_GRID[grid_idx];
                let dl = if l < 2 { db0 } else { db1 };
                apply_signs(&mut out[base + outoff..], grid_u64, sign_byte, 0, 8, dl);
                outoff += 8;
            }
        }
    }
    out
}

/// IQ3_XXS: block = `[half d][u8 qs[96]]`, 98 bytes, QK_K=256
///
/// ```text
/// qs[0..64] = 8-bit indices (two per group of 8: grid1, grid2)
/// qs[64..96] = scales_and_signs: 4 bytes per sub-block (aux32)
///   db = d * (0.5 + (aux32 >> 28)) * 0.5
///   For l in 0..4: signs = ksigns[(aux32 >> 7*l) & 127]
///     grid1 = iq3xxs_grid[qs[2*l+0]];  grid2 = iq3xxs_grid[qs[2*l+1]]
///     y[j+0] = db * grid1[j] * sign;  y[j+4] = db * grid2[j] * sign
/// ```
/// Ref: llama.cpp dequantize_row_iq3_xxs (ggml-quants.c)
pub(super) fn dequant_iq3_xxs(bytes: &[u8]) -> Vec<f32> {
    use infr_core::iquant_grids::{IQ3XXS_GRID, KSIGNS_IQ2XS};
    let (qpb, bpb) = const { block_layout(DType::Iq3Xxs) };
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qpb];
    for b in 0..nblk {
        let blk = &bytes[b * bpb..(b + 1) * bpb];
        let d = rdf16(blk);
        let qs = &blk[2..66]; // first 64 bytes = grid indices
        let sas = &blk[66..98]; // scales_and_signs (32 bytes = 8 × u32)
        let base = b * qpb;
        let mut outoff = 0usize;
        let mut qs_off = 0usize;
        for ib32 in 0..8usize {
            let aux32 = u32::from_le_bytes(sas[4 * ib32..4 * ib32 + 4].try_into().unwrap());
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            for l in 0..4usize {
                let sign_idx = ((aux32 >> (7 * l)) & 127) as usize;
                let signs = KSIGNS_IQ2XS[sign_idx];
                let g1 = IQ3XXS_GRID[qs[qs_off + 2 * l] as usize];
                let g2 = IQ3XXS_GRID[qs[qs_off + 2 * l + 1] as usize];
                apply_signs(&mut out[base + outoff..], g1 as u64, signs, 0, 4, db);
                apply_signs(&mut out[base + outoff + 4..], g2 as u64, signs, 4, 4, db);
                outoff += 8;
            }
            qs_off += 8;
        }
    }
    out
}

/// IQ3_S: block = `[half d][u8 qs[64]][u8 qh[8]][u8 signs[32]][u8 scales[4]]`, 110 bytes
///
/// ```text
/// Outer loop steps ib32 in 0,2,4,6 (pairs → two groups of 32 each = 64 elements/iter).
///   db1 = d * (1 + 2*(scales[ib32/2] & 0xf))
///   db2 = d * (1 + 2*(scales[ib32/2] >> 4))
///   For first group (l in 0..4, using qh[0], db1):
///     grid1 = iq3s_grid[qs[2*l+0] | ((qh[0] << (8-2*l)) & 256)]
///     grid2 = iq3s_grid[qs[2*l+1] | ((qh[0] << (7-2*l)) & 256)]
///   For second group (l in 0..4, using qh[1], db2): similarly
/// ```
/// Ref: llama.cpp dequantize_row_iq3_s (ggml-quants.c)
pub(super) fn dequant_iq3_s(bytes: &[u8]) -> Vec<f32> {
    use infr_core::iquant_grids::IQ3S_GRID;
    let (qpb, bpb) = const { block_layout(DType::Iq3S) };
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qpb];
    for b in 0..nblk {
        let blk = &bytes[b * bpb..(b + 1) * bpb];
        let d = rdf16(blk);
        let qs_arr = &blk[2..66]; // 64 bytes
        let qh_arr = &blk[66..74]; // 8 bytes
        let signs_arr = &blk[74..106]; // 32 bytes
        let scales = &blk[106..110]; // 4 bytes
        let base = b * qpb;
        let mut outoff = 0usize;
        let mut qs_off = 0usize;
        let mut signs_off = 0usize;
        let mut qh_off = 0usize;
        // outer loop: ib32 steps 0,2,4,6 → 4 pairs
        for &scale in scales {
            let db1 = d * (1.0 + 2.0 * (scale & 0xf) as f32);
            let db2 = d * (1.0 + 2.0 * (scale >> 4) as f32);
            // two groups of 32 elements: qh[qh_off] with db1, then qh[qh_off + 1] with db2
            for (half, db) in [db1, db2].into_iter().enumerate() {
                let qh = qh_arr[qh_off + half];
                for l in 0..4usize {
                    let g1_idx = qs_arr[qs_off + 2 * l] as usize
                        | (((qh as u32).wrapping_shl((8 - 2 * l) as u32)) & 256) as usize;
                    let g2_idx = qs_arr[qs_off + 2 * l + 1] as usize
                        | (((qh as u32).wrapping_shl((7 - 2 * l) as u32)) & 256) as usize;
                    let g1 = IQ3S_GRID[g1_idx];
                    let g2 = IQ3S_GRID[g2_idx];
                    let sb = signs_arr[signs_off + l];
                    apply_signs(&mut out[base + outoff..], g1 as u64, sb, 0, 4, db);
                    apply_signs(&mut out[base + outoff + 4..], g2 as u64, sb, 4, 4, db);
                    outoff += 8;
                }
                qs_off += 8;
                signs_off += 4;
            }
            qh_off += 2;
        }
    }
    out
}

/// IQ1_S: block = `[half d][u8 qs[32]][u16 qh[8]]`, 50 bytes, QK_K=256
///
/// ```text
/// 8 sub-blocks of 32 elements (4 groups of 8 each).
///   dl = d * (2*((qh[ib] >> 12) & 7) + 1)
///   delta = if qh[ib] & 0x8000 { -IQ1S_DELTA } else { IQ1S_DELTA }
///   For l in 0..4: grid_idx = qs[l] | (((qh[ib] >> 3*l) & 7) << 8)
///     y[j] = dl * (grid[j] as f32 + delta)
/// ```
/// Ref: llama.cpp dequantize_row_iq1_s (ggml-quants.c)
pub(super) fn dequant_iq1_s(bytes: &[u8]) -> Vec<f32> {
    use infr_core::iquant_grids::IQ1S_GRID;
    let (qpb, bpb) = const { block_layout(DType::Iq1S) };
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qpb];
    for b in 0..nblk {
        let blk = &bytes[b * bpb..(b + 1) * bpb];
        let d = rdf16(blk);
        let qs = &blk[2..34]; // 32 bytes
        let qh_raw = &blk[34..50]; // 16 bytes = 8 × u16
        let base = b * qpb;
        let mut outoff = 0usize;
        let mut qs_off = 0usize;
        for ib in 0..8usize {
            let qh = u16::from_le_bytes(qh_raw[2 * ib..2 * ib + 2].try_into().unwrap());
            let dl = d * (2.0 * ((qh >> 12) & 7) as f32 + 1.0);
            let delta = iq1_delta(qh & 0x8000 != 0);
            for l in 0..4usize {
                let grid_idx = qs[qs_off + l] as usize | (((qh >> (3 * l)) & 7) as usize) << 8;
                let grid_u64 = IQ1S_GRID[grid_idx];
                apply_delta(&mut out[base + outoff..], grid_u64, delta, dl);
                outoff += 8;
            }
            qs_off += 4;
        }
    }
    out
}

/// IQ1_M: block = `[u8 qs[32]][u8 qh[16]][u8 scales[8]]`, 56 bytes, QK_K=256
///
/// ```text
/// No separate `d` field — d is a f16 packed into the high 4 bits of each u16 of scales.
///   sc[i] = scales reinterpreted as u16[4]; d extracted via:
///   scale.u16 = (sc[0]>>12) | ((sc[1]>>8)&0xf0) | ((sc[2]>>4)&0xf00) | (sc[3]&0xf000)
///   dl1 = d * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1)
///   dl2 = d * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1)
///   idx[0..4] from qs[0..3] and qh[0..1]:
///     idx[0] = qs[0] | ((qh[0] << 8) & 0x700);  delta[0] = qh[0]&0x08 ? neg : pos
///     idx[1] = qs[1] | ((qh[0] << 4) & 0x700);  delta[1] = qh[0]&0x80 ? neg : pos
///     idx[2] = qs[2] | ((qh[1] << 8) & 0x700);  delta[2] = qh[1]&0x08 ? neg : pos
///     idx[3] = qs[3] | ((qh[1] << 4) & 0x700);  delta[3] = qh[1]&0x80 ? neg : pos
///   l=0,1: y[j] = dl1*(grid[j]+delta[l]); l=2,3: y[j] = dl2*(grid[j]+delta[l])
/// ```
/// Ref: llama.cpp dequantize_row_iq1_m (ggml-quants.c)
pub(super) fn dequant_iq1_m(bytes: &[u8]) -> Vec<f32> {
    use infr_core::iquant_grids::IQ1S_GRID;
    let (qpb, bpb) = const { block_layout(DType::Iq1M) };
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qpb];
    for b in 0..nblk {
        let blk = &bytes[b * bpb..(b + 1) * bpb];
        let qs_arr = &blk[0..32]; // 32 bytes
        let qh_arr = &blk[32..48]; // 16 bytes
        let scales_raw = &blk[48..56]; // 8 bytes = 4 × u16

        // Extract d from high-nibble packing of the 4 scale u16s
        let sc0 = u16::from_le_bytes(scales_raw[0..2].try_into().unwrap());
        let sc1 = u16::from_le_bytes(scales_raw[2..4].try_into().unwrap());
        let sc2 = u16::from_le_bytes(scales_raw[4..6].try_into().unwrap());
        let sc3 = u16::from_le_bytes(scales_raw[6..8].try_into().unwrap());
        let sc = [sc0, sc1, sc2, sc3];
        let d_bits: u16 =
            (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
        let d = half::f16::from_bits(d_bits).to_f32();
        let base = b * qpb;
        let mut outoff = 0usize;
        let mut qs_off = 0usize;
        let mut qh_off = 0usize;
        for ib in 0..8usize {
            let dl1 = d * (2.0 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) as f32 + 1.0);
            let dl2 = d * (2.0 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as f32 + 1.0);
            let qh0 = qh_arr[qh_off];
            let qh1 = qh_arr[qh_off + 1];
            let idx = [
                qs_arr[qs_off] as usize | (((qh0 as usize) << 8) & 0x700),
                qs_arr[qs_off + 1] as usize | (((qh0 as usize) << 4) & 0x700),
                qs_arr[qs_off + 2] as usize | (((qh1 as usize) << 8) & 0x700),
                qs_arr[qs_off + 3] as usize | (((qh1 as usize) << 4) & 0x700),
            ];
            let delta = [
                iq1_delta(qh0 & 0x08 != 0),
                iq1_delta(qh0 & 0x80 != 0),
                iq1_delta(qh1 & 0x08 != 0),
                iq1_delta(qh1 & 0x80 != 0),
            ];
            // l=0,1: use dl1; l=2,3: use dl2
            for l in 0..4usize {
                let grid_u64 = IQ1S_GRID[idx[l]];
                let dl = if l < 2 { dl1 } else { dl2 };
                apply_delta(&mut out[base + outoff..], grid_u64, delta[l], dl);
                outoff += 8;
            }
            qs_off += 4;
            qh_off += 2;
        }
    }
    out
}

#[cfg(test)]
#[path = "iquant_tests.rs"]
mod dequant_tests;
