use super::*;
use crate::dequant::dequant_block;

// ── factored fn hardening: non-affine dtype must error, not panic ──────────
// `dequant_factored` is `pub`, used by infr-metal, and may be handed the dtype of an untrusted
// model, so a non-affine one (F16 / codebook quant) must return Err rather than panic.
#[test]
fn dequant_factored_non_affine_errors() {
    for d in [
        infr_core::DType::F16,
        infr_core::DType::Iq4Nl,
        infr_core::DType::Iq2Xxs,
        infr_core::DType::Tq1_0,
    ] {
        assert!(
            dequant_factored(d, &[0u8; 256]).is_err(),
            "dequant_factored({d:?}) must be Err, not panic/unreachable"
        );
    }
}

// ── bit-identity characterization for the single-pass affine expansion ──────
// Expands the factored form the plain way (dequant_factored → materialize sc/mn →
// `sc*code + mn` per element) and asserts that `dequant_block`'s single fused pass matches it
// bit-for-bit (compare `to_bits()`, so any rounding/ordering drift fails).
fn old_affine_expand(d: infr_core::DType, bytes: &[u8]) -> Vec<f32> {
    let f = dequant_factored(d, bytes).unwrap();
    let n = f.codes.len();
    let (mut sc, mut mn) = (vec![0f32; n], vec![0f32; n]);
    for g in 0..n {
        let (b, db) = (g / 16, g / f.dblk);
        sc[g] = f.dd[2 * db].to_f32() * f.scm[2 * b] as f32;
        mn[g] = f.dd[2 * db + 1].to_f32() * f.scm[2 * b + 1] as f32;
    }
    (0..n).map(|g| sc[g] * f.codes[g] as f32 + mn[g]).collect()
}

fn assert_bit_identical(d: infr_core::DType, bytes: &[u8]) {
    let expected = old_affine_expand(d, bytes);
    let got = dequant_block(d, bytes).unwrap();
    assert_eq!(got.len(), expected.len(), "{d:?} length mismatch");
    for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{d:?} element {i} not bit-identical: got {a} ({:#010x}) vs expected {b} ({:#010x})",
            a.to_bits(),
            b.to_bits()
        );
    }
}

#[test]
fn affine_single_pass_bit_identical_q4k() {
    // Two full Q4_K blocks (144 bytes each) of patterned bytes; f16 scale slots
    // overwritten with finite values so codes span the full range.
    let mut bytes = vec![0u8; 144 * 2];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = ((i * 37 + 11) & 0xFF) as u8;
    }
    for blk in 0..2 {
        let base = blk * 144;
        bytes[base..base + 2].copy_from_slice(&half::f16::from_f32(0.375).to_le_bytes());
        bytes[base + 2..base + 4].copy_from_slice(&half::f16::from_f32(-0.125).to_le_bytes());
    }
    assert_bit_identical(infr_core::DType::Q4K, &bytes);
}

#[test]
fn affine_single_pass_bit_identical_q6k() {
    // Two full Q6_K blocks (210 bytes each) of patterned bytes; f16 super-scale slot
    // (bytes 208..210) set to a finite value.
    let mut bytes = vec![0u8; 210 * 2];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = ((i * 53 + 7) & 0xFF) as u8;
    }
    for blk in 0..2 {
        let base = blk * 210;
        bytes[base + 208..base + 210].copy_from_slice(&half::f16::from_f32(0.05).to_le_bytes());
    }
    assert_bit_identical(infr_core::DType::Q6K, &bytes);
}

// Cover every affine format's single-pass path against the plain expansion.
#[test]
fn affine_single_pass_bit_identical_all_formats() {
    use infr_core::DType::*;
    for (d, bpb) in [
        (Q4_0, 18usize),
        (Q4_1, 20),
        (Q5_0, 22),
        (Q5_1, 24),
        (Q8_0, 34),
        (Q2K, 84),
        (Q3K, 110),
        (Q4K, 144),
        (Q5K, 176),
        (Q6K, 210),
    ] {
        let mut bytes = vec![0u8; bpb * 2];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = ((i * 29 + 3) & 0xFF) as u8;
        }
        assert_bit_identical(d, &bytes);
    }
}

// ── Q2_K ────────────────────────────────────────────────────────────────────
// Block: [uint8 scales[16]][uint8 qs[64]][half d][half dmin]
// y = d*(sc&0xF)*q2 - dmin*(sc>>4), q2 ∈ 0..3
// Reference: llama.cpp dequantize_row_q2_K (ggml-quants.c)
#[test]
fn q2k_single_block() {
    // d=1.0, dmin=2.0
    // scales[0]=0x23 → lo=3, hi=2 → first sub-block: dl=3.0, ml=4.0
    // scales[1]=0x23 → second 16-elem sub-block (qs[16..32]): same dl/ml
    // qs[0..16]=0x55 → q2 (shift=0) = 0x55 & 3 = 1
    // Expected y[0] = 3.0*1 - 4.0 = -1.0
    let mut block = vec![0u8; 84];
    // scales[0..16]
    block[0] = 0x23; // lo=3, hi=2
    block[1] = 0x23; // same for second sub-block
    // qs[16..80]
    for b in &mut block[16..80] {
        *b = 0x55; // any bits; q2 at shift=0 for first 16 = 1
    }
    // d[80..82] = 1.0
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    block[80..82].copy_from_slice(&d_bytes);
    // dmin[82..84] = 2.0
    let dmin_bytes = half::f16::from_f32(2.0).to_bits().to_le_bytes();
    block[82..84].copy_from_slice(&dmin_bytes);

    let y = dequant_block(infr_core::DType::Q2K, &block).unwrap();
    assert_eq!(y.len(), 256);
    // First sub-block, first element: q2=1, y=3.0*1-4.0=-1.0
    assert!(
        (y[0] - (-1.0)).abs() < 1e-4,
        "q2k y[0] expected -1.0, got {}",
        y[0]
    );
    // All elements in first sub-block same q2=1 → same y
    for (i, v) in y[..16].iter().enumerate() {
        assert!(
            (v - (-1.0)).abs() < 1e-4,
            "q2k y[{i}] expected -1.0, got {v}"
        );
    }
    // Second sub-block (16..32): same scales, qs=0x55, q2=(0x55>>2)&3=(0x15)&3=1
    // Wait: shift=0 for j=0 applies to BOTH first and second 16-elem groups of the
    // same j-iteration. Let me re-check the llama logic.
    // In the llama code, for j=0 (shift=0):
    //   sc=scales[0], dl=d*(sc&0xF)=3, ml=dmin*(sc>>4)=4
    //   for l in 0..16: q2 = (q[l] >> 0) & 3 = qs[l] & 3 = 0x55 & 3 = 1
    //   sc=scales[1], dl=d*(sc&0xF)=3, ml=dmin*(sc>>4)=4
    //   for l in 0..16: q2 = (q[l+16] >> 0) & 3 = qs[l+16] & 3 = 1
    // So elements 16..32 also have dl=3, ml=4, q2=1 → y=-1.0
    assert!(
        (y[16] - (-1.0)).abs() < 1e-4,
        "q2k y[16] expected -1.0, got {}",
        y[16]
    );
}

// ── Q3_K ────────────────────────────────────────────────────────────────────
// Block: [uint8 hmask[32]][uint8 qs[64]][uint8 scales[12]][half d]
// y = d*(sc6-32)*(q3u - 4), q3u = (low2 | high_bit<<2) ∈ 0..7
// Reference: llama.cpp dequantize_row_q3_K (ggml-quants.c)
#[test]
fn q3k_single_block() {
    // d=1.0
    // Choose scales to decode as sc6=36 for all sub-blocks → sc6-32=4 → dl=4.0
    // Encode sc6=36 for first sub-block in scales_raw:
    //   After decode, aux bytes give sc6 values. Simpler: set all scales[0..12]=0
    //   so that after bit manipulation aux has all-zero lower nibbles → sc6=0 for all.
    //   Then dl=0 → y=0 everywhere. That's a trivial test.
    //
    // Better: set scales bytes to give sc6=32 for first two sub-blocks (dl=0, y=0)
    // and verify that y[0..32]=0. Then set hmask and qs to anything.
    //
    // Even simpler: set scales_raw all-zero. After bit manipulation:
    //   aux[0]=0, aux[1]=0, aux[2]=0, aux[3]=0
    //   sc6(0)= aux[0] byte0 = 0 → sc6-32 = -32 → dl=-32
    //   hmask[0..16]=0 (high bit=0), qs[0..16]=0x00 (low2=0 at shift=0)
    //   q3u = 0 | (0<<2) = 0. y = -32*0 + (-4)*(-32) = 128... wait
    //   y = dl*q3u + (-4*dl) = -32*0 + (-4*(-32)) = 128
    //
    // Let me verify this explicitly:
    //   q3u=0, dl=-32, min=-4*dl=128. y = -32*0 + 128 = 128. ✓
    //
    // Alternatively: set scales_raw to encode sc6=32 for sub-block 0.
    //   When tmp=aux[2]=0, aux[0]=scales_bytes[0..4] as u32.
    //   For sc6=32 after decode:
    //     sc6(0) = (aux[0] & 0xFF) = 32 → need aux[0] byte 0 = 32 = 0x20
    //     After bit manip (tmp=0): aux[0] = (orig_aux0 & 0x0F0F0F0F) | ...
    //     So (orig_aux0 & 0xF) = 32? 32 > 15, so the lower 4 bits can't encode 32.
    //
    // The scale decoding is complex. Let me just use all-zero scales (sc6=0, dl=-32*1=-32)
    // with hmask[0..16]=0 and qs[0..16]=0x00:
    // y = -32*0 + (-4*(-32)) = 128.0
    let mut block = vec![0u8; 110];
    // hmask[0..32] = all 0 (high bit not set for any elem)
    // qs[32..96] = all 0 (low2=0 at any shift)
    // scales[96..108] = all 0 (encodes sc6=0 after bit manipulation → dl=-32)
    // d[108..110] = 1.0
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    block[108..110].copy_from_slice(&d_bytes);

    let y = dequant_block(infr_core::DType::Q3K, &block).unwrap();
    assert_eq!(y.len(), 256);
    // sc6=0 → dl = 1.0*(0-32) = -32.0
    // q3u = 0 (hmask=0, qs=0), min = -4*(-32) = 128
    // y[0] = -32*0 + 128 = 128.0
    assert!(
        (y[0] - 128.0).abs() < 1e-3,
        "q3k y[0] expected 128.0, got {}",
        y[0]
    );
    // All elements should be 128.0 (same scale, q3u=0 everywhere)
    for (i, v) in y.iter().enumerate() {
        assert!(
            (v - 128.0).abs() < 1e-3,
            "q3k y[{i}] expected 128.0, got {v}"
        );
    }
}

// ── Q4_0 ────────────────────────────────────────────────────────────────────
// Block: [half d][uint8 qs[16]]; y = d * (q4 - 8), q4 ∈ 0..15
// Reference: llama.cpp dequantize_row_q4_0 (ggml-quants.c)
#[test]
fn q4_0_single_block() {
    // d = 2.0 (f16 = 0x4000), qs[0] = 0x89 (lo=9, hi=8), rest = 0x88 (lo=8, hi=8)
    let d_bytes = half::f16::from_f32(2.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 18];
    block[0..2].copy_from_slice(&d_bytes);
    block[2] = 0x89; // qs[0]: lo=9, hi=8
    for b in &mut block[3..18] {
        *b = 0x88; // lo=8, hi=8 → y = d*(8-8) = 0
    }
    let y = dequant_block(infr_core::DType::Q4_0, &block).unwrap();
    assert_eq!(y.len(), 32);
    // y[0] = 2.0*(9-8) = 2.0
    assert!(
        (y[0] - 2.0).abs() < 1e-5,
        "q4_0 y[0] expected 2.0, got {}",
        y[0]
    );
    // y[16] = 2.0*(8-8) = 0.0
    assert!(y[16].abs() < 1e-5, "q4_0 y[16] expected 0.0, got {}", y[16]);
    // y[1] = 2.0*(8-8) = 0.0
    assert!(y[1].abs() < 1e-5, "q4_0 y[1] expected 0.0, got {}", y[1]);
}

// ── Q4_1 ────────────────────────────────────────────────────────────────────
// Block: [half d][half m][uint8 qs[16]]; y = d*q4 + m, q4 ∈ 0..15
// Reference: llama.cpp dequantize_row_q4_1 (ggml-quants.c)
#[test]
fn q4_1_single_block() {
    // d=1.0, m=0.5, qs[0]=0x30 (lo=0, hi=3), rest=0x00
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let m_bytes = half::f16::from_f32(0.5).to_bits().to_le_bytes();
    let mut block = vec![0u8; 20];
    block[0..2].copy_from_slice(&d_bytes);
    block[2..4].copy_from_slice(&m_bytes);
    block[4] = 0x30; // lo=0, hi=3
    let y = dequant_block(infr_core::DType::Q4_1, &block).unwrap();
    assert_eq!(y.len(), 32);
    // y[0] = 1.0*0 + 0.5 = 0.5
    assert!(
        (y[0] - 0.5).abs() < 1e-4,
        "q4_1 y[0] expected 0.5, got {}",
        y[0]
    );
    // y[16] = 1.0*3 + 0.5 = 3.5
    assert!(
        (y[16] - 3.5).abs() < 1e-4,
        "q4_1 y[16] expected 3.5, got {}",
        y[16]
    );
}

// ── Q5_0 ────────────────────────────────────────────────────────────────────
// Block: [half d][uint8 qh[4]][uint8 qs[16]]; y = d*(q5 - 16), q5 ∈ 0..31
// Reference: llama.cpp dequantize_row_q5_0 (ggml-quants.c)
#[test]
fn q5_0_single_block() {
    // d=1.0, qh=[0x01,0,0,0] (bit 0 → element 0 gets high bit → q5=15|16=31)
    // qs[0]=0x0F (lo=15, hi=0), rest=0
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 22];
    block[0..2].copy_from_slice(&d_bytes);
    block[2] = 0x01; // qh[0]: bit 0 set
    block[6] = 0x0F; // qs[0]: lo=15, hi=0
    let y = dequant_block(infr_core::DType::Q5_0, &block).unwrap();
    assert_eq!(y.len(), 32);
    // j=0: xh0 = ((1>>0)<<4)&0x10 = 16. q5 = 15|16=31. y[0] = 1.0*(31-16) = 15.0
    assert!(
        (y[0] - 15.0).abs() < 1e-5,
        "q5_0 y[0] expected 15.0, got {}",
        y[0]
    );
    // j=0: xh1 = (1>>12)&0x10 = 0. q5 = 0. y[16] = 1.0*(0-16) = -16.0
    assert!(
        (y[16] - (-16.0)).abs() < 1e-5,
        "q5_0 y[16] expected -16.0, got {}",
        y[16]
    );
}

// ── Q5_1 ────────────────────────────────────────────────────────────────────
// Block: [half d][half m][uint8 qh[4]][uint8 qs[16]]; y = d*q5 + m, q5 ∈ 0..31
// Reference: llama.cpp dequantize_row_q5_1 (ggml-quants.c)
#[test]
fn q5_1_single_block() {
    // d=2.0, m=-1.0, qh=[0,0,0,0], qs[0]=0x1F (lo=15, hi=1)
    let d_bytes = half::f16::from_f32(2.0).to_bits().to_le_bytes();
    let m_bytes = half::f16::from_f32(-1.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 24];
    block[0..2].copy_from_slice(&d_bytes);
    block[2..4].copy_from_slice(&m_bytes);
    // qh[4] all zero → no high bits
    block[8] = 0x1F; // qs[0]: lo=15, hi=1
    let y = dequant_block(infr_core::DType::Q5_1, &block).unwrap();
    assert_eq!(y.len(), 32);
    // y[0] = 2.0*15 + (-1.0) = 29.0
    assert!(
        (y[0] - 29.0).abs() < 1e-4,
        "q5_1 y[0] expected 29.0, got {}",
        y[0]
    );
    // y[16] = 2.0*1 + (-1.0) = 1.0
    assert!(
        (y[16] - 1.0).abs() < 1e-4,
        "q5_1 y[16] expected 1.0, got {}",
        y[16]
    );
}

// ── Known answers for Q8_0, and for K-quants with DISTINCT scales ────────────────────────────
//
// Each `ref_*` below is a line-by-line transcription of `ggml-quants.c`'s
// `dequantize_row_*` for ONE block, written against the block layout rather than against
// the decoders under test, so it is an independent decoder. The blocks are filled with varied
// bytes, so every sub-block gets its own scale and min: the `q2k`/`q3k` tests above use one
// repeated (or all-zero) scale byte and cannot tell a scale-unpacking slip from the right
// answer. A hand-computed element per format anchors the transcription itself.

/// Deterministic varied bytes (a 32-bit LCG's high byte), so a failure reproduces exactly.
fn varied(n: usize, seed: u32) -> Vec<u8> {
    let mut lcg = rngr::Lcg32::new(seed);
    (0..n).map(|_| (lcg.next_u32() >> 24) as u8).collect()
}

fn put_f16(block: &mut [u8], at: usize, v: f32) {
    block[at..at + 2].copy_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
}

fn assert_decodes_to(dt: infr_core::DType, block: &[u8], want: &[f32]) {
    let got = dequant_block(dt, block).unwrap();
    assert_eq!(got.len(), want.len(), "{dt:?} element count");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-6 * w.abs().max(1.0),
            "{dt:?} y[{i}]: got {g}, want {w}"
        );
    }
}

/// `get_scale_min_k4` (ggml-quants.c): the 6-bit scale and min of sub-block `j` from the
/// 12-byte packed table shared by Q4_K and Q5_K.
fn ref_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

// `dequantize_row_q8_0`: block {half d; int8 qs[32]}; y[j] = d * qs[j].
#[test]
fn q8_0_known_answer() {
    let mut block = varied(34, 1);
    put_f16(&mut block, 0, 0.5);
    let want: Vec<f32> = block[2..34]
        .iter()
        .map(|&q| 0.5 * (q as i8) as f32)
        .collect();
    assert_decodes_to(infr_core::DType::Q8_0, &block, &want);
    // Hand-computed anchor: code -128 at d = 0.5 is -64.
    block[2] = 0x80;
    assert_eq!(
        dequant_block(infr_core::DType::Q8_0, &block).unwrap()[0],
        -64.0
    );
}

// `dequantize_row_q4_K`: block {half d; half dmin; u8 scales[12]; u8 qs[128]}.
fn ref_q4_k(b: &[u8]) -> Vec<f32> {
    let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
    let min = half::f16::from_le_bytes([b[2], b[3]]).to_f32();
    let (scales, mut q) = (&b[4..16], &b[16..144]);
    let mut y = Vec::with_capacity(256);
    let mut is = 0;
    for _ in (0..256).step_by(64) {
        let (sc, m) = ref_scale_min_k4(is, scales);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        let (sc, m) = ref_scale_min_k4(is + 1, scales);
        let (d2, m2) = (d * sc as f32, min * m as f32);
        y.extend(q[..32].iter().map(|&x| d1 * (x & 0xF) as f32 - m1));
        y.extend(q[..32].iter().map(|&x| d2 * (x >> 4) as f32 - m2));
        q = &q[32..];
        is += 2;
    }
    y
}

#[test]
fn q4_k_known_answer() {
    let mut block = varied(144, 2);
    put_f16(&mut block, 0, 0.5);
    put_f16(&mut block, 2, 0.25);
    assert_decodes_to(infr_core::DType::Q4K, &block, &ref_q4_k(&block));
    // Hand-computed anchor, sub-block 4 (the packed half of the table, `scales` = block[4..]):
    // scale = (scales[8] & 0xF) | (scales[0] >> 6) << 4 = 0xA | 2 << 4 = 42, and
    // min = (scales[8] >> 4) | (scales[4] >> 6) << 4 = 1 | 1 << 4 = 17. Its first element is
    // the low nibble of qs[64], here 5: y[128] = 0.5 * 42 * 5 - 0.25 * 17.
    block[4..16].fill(0);
    block[4] = 0b1000_0000; // scales[0]
    block[8] = 0b0100_0000; // scales[4]
    block[12] = 0x1A; // scales[8]
    block[16 + 64] = 0x05; // qs[64]
    let y = dequant_block(infr_core::DType::Q4K, &block).unwrap();
    assert_eq!(y[128], 0.5 * 42.0 * 5.0 - 0.25 * 17.0);
}

// `dequantize_row_q5_K`: block {half d; half dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]}.
fn ref_q5_k(b: &[u8]) -> Vec<f32> {
    let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
    let min = half::f16::from_le_bytes([b[2], b[3]]).to_f32();
    let (scales, qh, mut ql) = (&b[4..16], &b[16..48], &b[48..176]);
    let mut y = Vec::with_capacity(256);
    let (mut is, mut u1, mut u2) = (0, 1u8, 2u8);
    for _ in (0..256).step_by(64) {
        let (sc, m) = ref_scale_min_k4(is, scales);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        let (sc, m) = ref_scale_min_k4(is + 1, scales);
        let (d2, m2) = (d * sc as f32, min * m as f32);
        for l in 0..32 {
            let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
            y.push(d1 * ((ql[l] & 0xF) + hi) as f32 - m1);
        }
        for l in 0..32 {
            let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
            y.push(d2 * ((ql[l] >> 4) + hi) as f32 - m2);
        }
        ql = &ql[32..];
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
    y
}

#[test]
fn q5_k_known_answer() {
    let mut block = varied(176, 3);
    put_f16(&mut block, 0, 0.5);
    put_f16(&mut block, 2, 0.25);
    assert_decodes_to(infr_core::DType::Q5K, &block, &ref_q5_k(&block));
    // Hand-computed anchor: sub-block 0 scale 3, min 2; element 0 has low nibble 7 and its
    // qh bit 0 set, so code 7 + 16 = 23: y[0] = 0.5 * 3 * 23 - 0.25 * 2.
    block[4] = 3;
    block[8] = 2;
    block[16] = 0b01;
    block[48] = 0x07;
    let y = dequant_block(infr_core::DType::Q5K, &block).unwrap();
    assert_eq!(y[0], 0.5 * 3.0 * 23.0 - 0.25 * 2.0);
}

// `dequantize_row_q6_K`: block {u8 ql[128]; u8 qh[64]; i8 scales[16]; half d}.
fn ref_q6_k(b: &[u8]) -> Vec<f32> {
    let d = half::f16::from_le_bytes([b[208], b[209]]).to_f32();
    let mut y = vec![0.0f32; 256];
    for half_block in 0..2 {
        let ql = &b[half_block * 64..];
        let qh = &b[128 + half_block * 32..];
        let sc = &b[192 + half_block * 8..];
        let y = &mut y[half_block * 128..];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
            y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
            y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
    y
}

#[test]
fn q6_k_known_answer() {
    let mut block = varied(210, 4);
    put_f16(&mut block, 208, 0.5);
    assert_decodes_to(infr_core::DType::Q6K, &block, &ref_q6_k(&block));
    // Hand-computed anchor: element 0 has low nibble 1 and high bits 2, so code 33 - 32 = 1;
    // with a NEGATIVE scale -3, y[0] = 0.5 * -3 * 1.
    block[0] = 0x01;
    block[128] = 0b10;
    block[192] = (-3i8) as u8;
    let y = dequant_block(infr_core::DType::Q6K, &block).unwrap();
    assert_eq!(y[0], 0.5 * -3.0 * 1.0);
}

// `dequantize_row_q3_K`: block {u8 hmask[32]; u8 qs[64]; u8 scales[12]; half d}.
fn ref_q3_k(b: &[u8]) -> Vec<f32> {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let d_all = half::f16::from_le_bytes([b[108], b[109]]).to_f32();
    let hm = &b[0..32];
    let mut q = &b[32..96];
    let word = |i: usize| u32::from_le_bytes(b[96 + 4 * i..100 + 4 * i].try_into().unwrap());
    let mut aux = [word(0), word(1), word(2), 0u32];
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let scales: Vec<i8> = aux
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .map(|x| x as i8)
        .collect();
    let mut y = Vec::with_capacity(256);
    let (mut is, mut m) = (0, 1u8);
    for _ in (0..256).step_by(128) {
        let mut shift = 0;
        for _ in 0..4 {
            for half in [0, 16] {
                let dl = d_all * (scales[is] as f32 - 32.0);
                is += 1;
                for l in half..half + 16 {
                    let low = ((q[l] >> shift) & 3) as i8;
                    let sub = if hm[l] & m != 0 { 0 } else { 4 };
                    y.push(dl * (low - sub) as f32);
                }
            }
            shift += 2;
            m <<= 1;
        }
        q = &q[32..];
    }
    y
}

#[test]
fn q3_k_known_answer_with_distinct_scales() {
    let mut block = varied(110, 5);
    put_f16(&mut block, 108, 0.5);
    assert_decodes_to(infr_core::DType::Q3K, &block, &ref_q3_k(&block));
    // Hand-computed anchor, from `dequantize_row_q3_K` with every other byte zero. Sub-block
    // 0's 6-bit scale is the low nibble of scales[0] (block[96]) with bits 4..5 from the low
    // two bits of scales[8] (block[104]): 0x05 | 0b10 << 4 = 37, so dl = 0.5 * (37 - 32).
    // Element 0 takes bits 0..1 of qs[0] (block[32] = 0b11 → 3) and, because hmask[0] bit 0
    // (block[0]) is clear, subtracts 4: y[0] = 0.5 * 5 * (3 - 4) = -2.5.
    block[..108].fill(0);
    block[96] = 0x05;
    block[104] = 0b10;
    block[32] = 0b11;
    let y = dequant_block(infr_core::DType::Q3K, &block).unwrap();
    assert_eq!(y[0], -2.5);
}

// `dequantize_row_q2_K`: block {u8 scales[16]; u8 qs[64]; half d; half dmin}.
fn ref_q2_k(b: &[u8]) -> Vec<f32> {
    let d = half::f16::from_le_bytes([b[80], b[81]]).to_f32();
    let min = half::f16::from_le_bytes([b[82], b[83]]).to_f32();
    let (scales, mut q) = (&b[0..16], &b[16..80]);
    let mut y = Vec::with_capacity(256);
    let mut is = 0;
    for _ in (0..256).step_by(128) {
        let mut shift = 0;
        for _ in 0..4 {
            for half in [0, 16] {
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = min * (sc >> 4) as f32;
                for &x in &q[half..half + 16] {
                    y.push(dl * ((x >> shift) & 3) as f32 - ml);
                }
            }
            shift += 2;
        }
        q = &q[32..];
    }
    y
}

#[test]
fn q2_k_known_answer_with_distinct_scales() {
    let mut block = varied(84, 6);
    put_f16(&mut block, 80, 0.5);
    put_f16(&mut block, 82, 0.25);
    assert_decodes_to(infr_core::DType::Q2K, &block, &ref_q2_k(&block));
    // Hand-computed anchor in the second 128-element half, j=2 (shift=4), second 16-elem
    // sub-block (is=13, element index 128 + 2*32 + 16 = 208): scales[13] = 0x35 (sc=5, m=3),
    // qs[32 + 16] = 0b10_0000 ((q >> 4) & 3 = 2): y[208] = 0.5 * 5 * 2 - 0.25 * 3.
    block[..80].fill(0);
    block[13] = 0x35;
    block[16 + 32 + 16] = 0b10_0000;
    let y = dequant_block(infr_core::DType::Q2K, &block).unwrap();
    assert_eq!(y[208], 0.5 * 5.0 * 2.0 - 0.25 * 3.0);
}
