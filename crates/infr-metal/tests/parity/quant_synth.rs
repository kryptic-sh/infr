//! Synthetic quantized weight blocks and the quantizers that make them.

use super::*;

// Quantize a whole row-major weight to GGUF Q8_0 (32-elem blocks: f16 scale + 32×i8).
pub(super) fn quantize_q8_0(w: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for blk in w.chunks(32) {
        let amax = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for &v in blk {
            let q = if d > 0.0 {
                (v / d).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            out.push(q as u8);
        }
    }
    out
}

// Well-formed Q5_0 blocks (22 B / 32 elems: [f16 d][4 B qh][16 B nibbles]) — like the k-quant
// synths, any nibble/bit payload decodes to finite values; only d must be a sane f16.
pub(super) fn synth_q5_0(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 32, 0, "Q5_0 blocks are 32 elems");
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 32) {
        let mut blk = vec![0u8; 22];
        blk[0..2].copy_from_slice(&half::f16::from_f32(0.04).to_le_bytes());
        blk[2..22].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 20));
        out.extend_from_slice(&blk);
    }
    out
}

// Well-formed Q4_1 blocks (20 B / 32 elems: [f16 d][f16 m][16 B nibbles]) — the AFFINE sibling of
// Q4_0 (value = d*q + m). Any nibble payload decodes to finite values; only d and m must be sane
// f16. The parity test compares Metal's Linear against a reference dequant of these SAME bytes.
pub(super) fn synth_q4_1(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 32, 0, "Q4_1 blocks are 32 elems");
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 32) {
        let mut blk = vec![0u8; 20];
        blk[0..2].copy_from_slice(&half::f16::from_f32(0.04).to_le_bytes()); // d
        blk[2..4].copy_from_slice(&half::f16::from_f32(-0.3).to_le_bytes()); // m
        blk[4..20].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 16)); // nibbles
        out.extend_from_slice(&blk);
    }
    out
}

// Well-formed Q5_1 blocks (24 B / 32 elems: [f16 d][f16 m][4 B qh][16 B nibbles]) — the AFFINE
// sibling of Q5_0 (value = d*q + m, 5-bit code). Any qh/nibble payload decodes to finite values.
pub(super) fn synth_q5_1(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 32, 0, "Q5_1 blocks are 32 elems");
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 32) {
        let mut blk = vec![0u8; 24];
        blk[0..2].copy_from_slice(&half::f16::from_f32(0.04).to_le_bytes()); // d
        blk[2..4].copy_from_slice(&half::f16::from_f32(-0.3).to_le_bytes()); // m
        blk[4..24].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 20)); // qh + nibbles
        out.extend_from_slice(&blk);
    }
    out
}

// Well-formed MXFP4 blocks (17 B / 32 elems: [u8 E8M0 exponent][16 B nibbles]). The E8M0 byte is
// a shared exponent `d = 2^(e-128)`; keeping e ∈ {124..132} bounds d to 2^-4..2^4 so the decoded
// codebook×scale products stay well inside f32 (no overflow) while still exercising the E8M0 decode
// across the band. Any nibble payload decodes to finite values (KVALUES_MXFP4 codebook). Parity
// compares Metal's Linear against dequant of these SAME bytes.
pub(super) fn synth_mxfp4(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 32, 0, "MXFP4 blocks are 32 elems");
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 32) {
        let mut blk = vec![0u8; 17];
        blk[0] = 124 + (blk_i % 9) as u8; // E8M0 exponent, moderate band 124..=132
        blk[1..17].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 16)); // nibbles
        out.extend_from_slice(&blk);
    }
    out
}

// Well-formed NVFP4 blocks (36 B / 64 elems: [u8 scales[4]][32 B nibbles]). The four bytes are
// UE4M3 per-16-element sub-block scales; 0x3A/0x3C/0x3E/0x40 decode to 0.625/0.75/0.875/1.0 (all
// moderate, none the 0x00/0x7F zero-flush cases), exercising four DISTINCT sub-block scales per
// block. Any nibble payload decodes to finite values (shared KVALUES_MXFP4 codebook).
pub(super) fn synth_nvfp4(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 64, 0, "NVFP4 blocks are 64 elems");
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 64) {
        let mut blk = vec![0u8; 36];
        blk[0..4].copy_from_slice(&[0x3A, 0x3C, 0x3E, 0x40]); // 4 × UE4M3 sub-block scales
        blk[4..36].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 32)); // nibbles
        out.extend_from_slice(&blk);
    }
    out
}

// Well-formed blocks of the Q2_0 codec on `qk`-element blocks (`[f16 d][qk/4 B qs]`): Q2_0 is
// `qk = 64` (18 B, Bonsai ternary), PQ2_0 `qk = 128` (34 B, Prism ML). 2 bits/elem packed
// sequentially, value = d*(q - 1). Any qs payload decodes to finite values; only d must be a sane
// f16. Parity compares Metal's Linear against a reference dequant of these SAME bytes.
pub(super) fn synth_q2_0_codec(qk: usize, n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % qk, 0, "the blocks are {qk} elems");
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / qk) {
        out.extend_from_slice(&half::f16::from_f32(0.05).to_le_bytes()); // d
        out.extend_from_slice(&lcg_bytes(seed ^ blk_i as u32, qk / 4)); // 2-bit codes
    }
    out
}

// Well-formed TQ2_0 blocks (66 B / 256 elems: [64 B qs][f16 d]) — ternary, 2 bits/elem, value =
// d*(q - 1). Any qs payload decodes to finite values; only d must be a sane f16.
pub(super) fn synth_tq2_0(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 256, 0, "TQ2_0 blocks are 256 elems");
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 256) {
        let mut blk = vec![0u8; 66];
        blk[0..64].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 64)); // 2-bit codes
        blk[64..66].copy_from_slice(&half::f16::from_f32(0.05).to_le_bytes()); // d
        out.extend_from_slice(&blk);
    }
    out
}

// Well-formed blocks of the TQ1_0 codec on `qk`-element blocks (`[3·qk/16 B qs][qk/64 B qh][f16
// d]`): TQ1_0 is `qk = 256` (54 B), PTQ1_0 `qk = 128` (28 B, Prism ML). Ternary base-3, 5 digits
// per qs byte, value = d*(digit - 1). Any qs/qh payload decodes to finite digits in {0,1,2}; only d
// must be a sane f16. Parity exercises the fiddly base-3 element→byte mapping against dequant.
pub(super) fn synth_tq1_0_codec(qk: usize, n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % qk, 0, "the blocks are {qk} elems");
    let codes = 3 * qk / 16 + qk / 64;
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / qk) {
        out.extend_from_slice(&lcg_bytes(seed ^ blk_i as u32, codes)); // qs + qh
        out.extend_from_slice(&half::f16::from_f32(0.05).to_le_bytes()); // d
    }
    out
}

// Well-formed blocks of the Q1_0 codec on `qk`-element blocks (`[f16 d][qk/8 B qs]`): Q1_0 is
// `qk = 128` (18 B), PQ1_0 `qk = 64` (10 B, Prism ML). One sign bit per element, value = ±d. Any
// payload is a legal set of signs; only d must be a sane f16.
pub(super) fn synth_q1_0_codec(qk: usize, n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % qk, 0, "the blocks are {qk} elems");
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / qk) {
        out.extend_from_slice(&half::f16::from_f32(0.05).to_le_bytes()); // d
        out.extend_from_slice(&lcg_bytes(seed ^ blk_i as u32, qk / 8)); // sign bits
    }
    out
}

// Synthesize a well-formed GGUF Q4_K weight: 144-byte / 256-elem blocks laid out as
// [f16 d][f16 dmin][12B scales][128B qs]. We only need *valid* bytes with finite f16 scales — not a
// faithful quantization of any target — because the parity test compares Metal's dequant against a
// reference dequant of these SAME bytes. Scale/nibble fields take an arbitrary reproducible pattern.
pub(super) fn synth_q4k(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 256, 0, "Q4_K blocks are 256 elems");
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 256) {
        let mut blk = vec![0u8; 144];
        blk[0..2].copy_from_slice(&half::f16::from_f32(0.05).to_le_bytes()); // d
        blk[2..4].copy_from_slice(&half::f16::from_f32(0.10).to_le_bytes()); // dmin
        blk[4..144].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 140)); // scales + qs
        out.extend_from_slice(&blk);
    }
    out
}

// Synthesize a well-formed GGUF Q6_K weight: 210-byte / 256-elem blocks laid out as
// [128B ql][64B qh][16×i8 scales][f16 d]. Same rationale as `synth_q4k`.
pub(super) fn synth_q6k(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 256, 0, "Q6_K blocks are 256 elems");
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 256) {
        let mut blk = vec![0u8; 210];
        blk[0..208].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 208)); // ql + qh + scales
        blk[208..210].copy_from_slice(&half::f16::from_f32(0.03).to_le_bytes()); // d
        out.extend_from_slice(&blk);
    }
    out
}

// Native Q4_0: quantizer + GEMV/HGEMM/coop-GEMM/add-fusion (TinyLlama-class checkpoints ship
// this format; it rode the factored path at ~6.1 bpw vs the native 4.5).
pub(super) fn quantize_q4_0(w: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for blk in w.chunks(32) {
        let amax = blk
            .iter()
            .fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
        let d = amax / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for j in 0..16 {
            let q = |v: f32| ((v * id + 8.5) as u8).min(15);
            out.push(q(blk[j]) | (q(blk[j + 16]) << 4));
        }
    }
    out
}

// Q5_K (176-byte / 256-elem blocks) rides the FACTORED path — first exercised by bartowski
// IQ4_XS mixes, which ship attn_v as Q5_K.
pub(super) fn synth_q5k(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 256, 0);
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 256) {
        let mut blk = vec![0u8; 176];
        blk[0..2].copy_from_slice(&half::f16::from_f32(0.05).to_le_bytes());
        blk[2..4].copy_from_slice(&half::f16::from_f32(0.10).to_le_bytes());
        blk[4..176].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 172));
        out.extend_from_slice(&blk);
    }
    out
}

// IQ4_XS is codebook (host-dequant to a cached f32 device weight on Metal); the fused-QKV
// runner slices it with w_off, so both the plain and offset routes need coverage. Valid blocks:
// 136 B / 256 elems = [f16 d][u16 scales_h][u32 scales_l... layout per gguf]; LCG payload works
// because the parity compares against dequant of the SAME bytes.
pub(super) fn synth_iq4xs(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 256, 0);
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 256) {
        let mut blk = vec![0u8; 136];
        blk[0..2].copy_from_slice(&half::f16::from_f32(0.06).to_le_bytes());
        blk[2..136].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 134));
        out.extend_from_slice(&blk);
    }
    out
}

pub(super) fn synth_iq4nl(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 32, 0);
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 32) {
        let mut blk = vec![0u8; 18];
        blk[0..2].copy_from_slice(&half::f16::from_f32(0.004).to_le_bytes());
        blk[2..18].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 16));
        out.extend_from_slice(&blk);
    }
    out
}

// IQ2_XXS (2.06 bpw codebook): block = [f16 d][64 B qs], 66 B / 256 elems. Random qs bytes are
// valid — grid indices are any byte (grid has 256 entries), sign indices are 7-bit (<128). The
// native GEMV/RT/cmm/hmm decode must match `dequant_block`'s IQ2XXS_GRID lookup bit-for-bit.
pub(super) fn synth_iq2xxs(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 256, 0);
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 256) {
        let mut blk = vec![0u8; 66];
        // IQ2_XXS carries an extra per-sub-block scale up to (0.5 + 15) * 0.25 = 3.875, so a small
        // d keeps synthetic weight magnitudes realistic (≈ IQ4_XS's), testing the decode rather
        // than f32 accumulation/cancellation limits at pathologically large values.
        blk[0..2].copy_from_slice(&half::f16::from_f32(0.015).to_le_bytes());
        blk[2..66].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 64));
        out.extend_from_slice(&blk);
    }
    out
}

// IQ3_XXS (3.06 bpw codebook): block = [f16 d][64 B grid indices][32 B scales_and_signs], 98 B /
// 256 elems. Random bytes are valid (indices are any byte, sign indices 7-bit). Small d keeps
// magnitudes realistic — IQ3_XXS's scale reaches (0.5 + 15) * 0.5 = 7.75.
pub(super) fn synth_iq3xxs(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 256, 0);
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 256) {
        let mut blk = vec![0u8; 98];
        blk[0..2].copy_from_slice(&half::f16::from_f32(0.008).to_le_bytes());
        blk[2..98].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 96));
        out.extend_from_slice(&blk);
    }
    out
}

// IQ2_XS (74 B), IQ2_S (82 B), IQ3_S (110 B) — random bytes are valid quant blocks (grid indices
// stay in range, sign indices are 7-bit / per-entry bytes). Small d keeps synthetic magnitudes
// realistic (IQ3_S's scale reaches d*(1 + 2*15) = 31*d, so it needs the smallest d).
pub(super) fn synth_iq_block(n_elem: usize, seed: u32, bpb: usize, d: f32) -> Vec<u8> {
    assert_eq!(n_elem % 256, 0);
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 256) {
        let mut blk = vec![0u8; bpb];
        blk[0..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
        blk[2..bpb].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, bpb - 2));
        out.extend_from_slice(&blk);
    }
    out
}

// IQ1_S (1.56 bpw): block = [f16 d][32 B qs][16 B qh = 8 u16], 50 B / 256 elems. Every qs byte plus
// the 3 qh high-bits form an 11-bit index into IQ1S_GRID[2048], so ALL random bytes are in-range
// grid indices; per-sub-block dl (qh bits 12..14) and delta sign (qh bit 15) vary across the random
// qh. Weight is dl*(grid + delta) with an ADDITIVE delta=±0.125 — the native DEC16_IQ1S must match
// that, not a sign codebook. dl reaches d*(2*7+1)=15*d and grid values are ±1, so a small d keeps
// synthetic magnitudes realistic.
pub(super) fn synth_iq1s(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 256, 0);
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 256) {
        let mut blk = vec![0u8; 50];
        blk[0..2].copy_from_slice(&half::f16::from_f32(0.03).to_le_bytes());
        blk[2..50].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 48));
        out.extend_from_slice(&blk);
    }
    out
}

// IQ1_M (1.75 bpw): block = [32 B qs][16 B qh][8 B scales], 56 B / 256 elems. There is NO separate d
// — it is a f16 assembled from the TOP nibbles of the four u16 scales, so random scale bytes would
// yield a garbage/NaN d. Set d deliberately: its four nibbles go into the four scale-u16 top nibbles
// (bits 12..15), and the low 12 bits (the four 3-bit dl fields) plus all qs/qh (grid index + delta
// sign) are randomized. Every grid index is 11-bit ⇒ in range. dequant_block reads exactly those
// top nibbles back into d.
pub(super) fn synth_iq1m(n_elem: usize, seed: u32) -> Vec<u8> {
    assert_eq!(n_elem % 256, 0);
    let d_bits = half::f16::from_f32(0.03).to_bits();
    let mut out = Vec::new();
    for blk_i in 0..(n_elem / 256) {
        let mut blk = vec![0u8; 56];
        // qs[0..32] + qh[32..48] — random, all valid.
        blk[0..48].copy_from_slice(&lcg_bytes(seed ^ blk_i as u32, 48));
        // scales[48..56]: top nibble of each u16 carries a nibble of d, low 12 bits are the varied
        // 3-bit dl fields.
        let low = lcg_bytes(seed.wrapping_add(0x9e37).wrapping_add(blk_i as u32), 8);
        for i in 0..4usize {
            let nib = (d_bits >> (4 * i)) & 0xf;
            let lo12 = ((low[2 * i] as u16) | ((low[2 * i + 1] as u16) << 8)) & 0x0fff;
            let scw = (nib << 12) | lo12;
            blk[48 + 2 * i..48 + 2 * i + 2].copy_from_slice(&scw.to_le_bytes());
        }
        out.extend_from_slice(&blk);
    }
    out
}
