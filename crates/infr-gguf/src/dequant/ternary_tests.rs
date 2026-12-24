use crate::dequant::{dequant_block, dequant_codebook};

// ── TQ1_0 ───────────────────────────────────────────────────────────────────
// Block: [u8 qs[48]][u8 qh[4]][half d], 54 bytes, QK_K=256
// All-zero qs/qh: q=0 → xi=0 → y=(0-1)*d = -d for all 256 elements
// Ref: llama.cpp dequantize_row_tq1_0 (ggml-quants.c)
#[test]
fn tq1_0_single_block() {
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 54];
    block[52..54].copy_from_slice(&d_bytes);
    let y = dequant_codebook(infr_core::DType::Tq1_0, &block);
    assert_eq!(y.len(), 256);
    for (i, v) in y.iter().enumerate() {
        assert!(
            (v - (-1.0)).abs() < 1e-4,
            "tq1_0 y[{i}] expected -1.0, got {v}"
        );
    }
}

// ── TQ2_0 ───────────────────────────────────────────────────────────────────
// Block: [u8 qs[64]][half d], 66 bytes, QK_K=256
// All-zero qs: q=(0>>l*2)&3=0 → y=(0-1)*d = -d for all 256 elements
// Ref: llama.cpp dequantize_row_tq2_0 (ggml-quants.c)
#[test]
fn tq2_0_single_block() {
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 66];
    block[64..66].copy_from_slice(&d_bytes);
    let y = dequant_codebook(infr_core::DType::Tq2_0, &block);
    assert_eq!(y.len(), 256);
    for (i, v) in y.iter().enumerate() {
        assert!(
            (v - (-1.0)).abs() < 1e-4,
            "tq2_0 y[{i}] expected -1.0, got {v}"
        );
    }
}

// ── Q2_0 (Bonsai ternary) ───────────────────────────────────────────────────
// Block: [half d][u8 qs[16]], 18 bytes, QK2_0=64
// qs[0]=0b11100100 encodes q = 0,1,2,3 for elements 0..3 → y = -d, 0, +d, +2d.
// Remaining qs zero: q=0 → y=-d for elements 4..63.
// Ref: llama.cpp dequantize_row_q2_0 (ggml-quants.c)
#[test]
fn q2_0_single_block() {
    let d_bytes = half::f16::from_f32(0.5).to_bits().to_le_bytes();
    let mut block = vec![0u8; 18];
    block[0..2].copy_from_slice(&d_bytes);
    block[2] = 0b1110_0100; // elems 0..3 → codes 0,1,2,3
    let y = dequant_codebook(infr_core::DType::Q2_0, &block);
    assert_eq!(y.len(), 64);
    let want = [-0.5f32, 0.0, 0.5, 1.0];
    for (i, w) in want.iter().enumerate() {
        assert!(
            (y[i] - w).abs() < 1e-4,
            "q2_0 y[{i}] expected {w}, got {}",
            y[i]
        );
    }
    for (i, v) in y.iter().enumerate().skip(4) {
        assert!(
            (v - (-0.5)).abs() < 1e-4,
            "q2_0 y[{i}] expected -0.5, got {v}"
        );
    }
}

// ── PQ2_0 (Prism ML, Q2_0's codec on 128-element blocks) ────────────────────
// Block: [half d][u8 qs[32]], 34 bytes. The synthetic block holds all four codes; the real
// blocks (only codes 0..2, being ternary) are held to the fork's own decode, bit for bit.

#[test]
fn pq2_0_single_block_decodes_every_code() {
    let mut block = vec![0u8; 34];
    block[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
    block[2] = 0b1110_0100; // elems 0..3 → codes 0,1,2,3
    block[33] = 0b1110_0100; // elems 124..127 → codes 0,1,2,3
    let y = dequant_block(infr_core::DType::Pq2_0, &block).unwrap();
    assert_eq!(y.len(), 128);
    let want = [-0.5f32, 0.0, 0.5, 1.0];
    assert_eq!(&y[0..4], &want);
    assert_eq!(&y[124..128], &want);
    assert!(y[4..124].iter().all(|&v| v == -0.5), "{y:?}");
}

/// Checks every block of a fixture (see each fixture's header for how it was made): its stored
/// bytes decode to exactly the values the Prism fork's dequant gives for them.
fn fixture_blocks_match_the_prism_fork(dt: infr_core::DType, fixture: &str) {
    let (elems, bpb) = infr_core::decode_spec::block_layout(dt);
    let mut lines = fixture.lines().filter(|l| !l.starts_with('#'));
    let mut n = 0;
    while let Some(head) = lines.next() {
        assert!(head.starts_with("block "), "{head}");
        let hex = lines.next().unwrap().strip_prefix("bytes ").unwrap();
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let want: Vec<u32> = lines
            .next()
            .unwrap()
            .strip_prefix("f32 ")
            .unwrap()
            .split(' ')
            .map(|w| u32::from_str_radix(w, 16).unwrap())
            .collect();
        assert_eq!((bytes.len(), want.len()), (bpb, elems), "{head}");
        let got: Vec<u32> = dequant_block(dt, &bytes)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(got, want, "{dt:?} {head}");
        n += 1;
    }
    assert_eq!(n, 10, "{dt:?}: the fixture's block count");
}

/// Blocks read from Ternary-Bonsai-2-2B-PQ2_0.gguf decode to exactly what the Prism fork's
/// `dequantize_row_pq2_0` gives for them.
#[test]
fn pq2_0_real_blocks_match_the_prism_fork() {
    fixture_blocks_match_the_prism_fork(
        infr_core::DType::Pq2_0,
        include_str!("../../tests/fixtures/pq2_0_bonsai2_2b_blocks.txt"),
    );
}

/// Blocks read from Bonsai-1.7B-Q1_0.gguf decode to exactly what the Prism fork's
/// `dequantize_row_q1_0` gives for them.
#[test]
fn q1_0_real_blocks_match_the_prism_fork() {
    fixture_blocks_match_the_prism_fork(
        infr_core::DType::Q1_0,
        include_str!("../../tests/fixtures/q1_0_bonsai_1_7b_blocks.txt"),
    );
}

/// Synthetic PQ1_0 blocks (no real PQ1_0 file was at hand) decode to exactly what the Prism
/// fork's `dequantize_row_pq1_0` gives for them.
#[test]
fn pq1_0_synthetic_blocks_match_the_prism_fork() {
    fixture_blocks_match_the_prism_fork(
        infr_core::DType::Pq1_0,
        include_str!("../../tests/fixtures/pq1_0_synthetic_blocks.txt"),
    );
}

/// Blocks read from Ternary-Bonsai-2-2B-PTQ1_0.gguf decode to exactly what the Prism fork's
/// `dequantize_row_ptq1_0` gives for them.
#[test]
fn ptq1_0_real_blocks_match_the_prism_fork() {
    fixture_blocks_match_the_prism_fork(
        infr_core::DType::Ptq1_0,
        include_str!("../../tests/fixtures/ptq1_0_bonsai2_2b_blocks.txt"),
    );
}

// ── I2S (BitNet i2_s) ────────────────────────────────────────────────────────
// Layout: `numel/4` packed bytes (2 bits/elem, interleaved in 128-elem groups) + a trailing
// f32 scale. Element `e = i*128+j` → byte `i*32 + j%32`, field shift `6 - 2*(j/32)`; code
// q∈{0,1,2} → (q-1)*scale. One 128-elem group here (32 packed bytes + 4-byte scale = 36 bytes).
// byte[0]'s four 2-bit fields (hi→lo) govern elements 0, 32, 64, 96; bytes[1..32]=0x55 sets
// every other element's field to code 1 (→ 0). Ref: microsoft/BitNet quantize_i2_s / dot.
#[test]
fn i2s_single_group() {
    let mut block = vec![0u8; 36];
    // byte[0] = 0b00_01_10_00: elem0=code0(-1), elem32=code1(0), elem64=code2(+1), elem96=code0(-1)
    block[0] = 0b00_01_10_00;
    for b in &mut block[1..32] {
        *b = 0x55; // 0b01_01_01_01 → all fields code 1 → 0
    }
    let scale = 2.0_f32;
    block[32..36].copy_from_slice(&scale.to_le_bytes());
    let y = dequant_codebook(infr_core::DType::I2S, &block);
    assert_eq!(y.len(), 128);
    assert!(
        (y[0] - (-2.0)).abs() < 1e-6,
        "i2s elem0 expected -2.0, got {}",
        y[0]
    );
    assert!(
        (y[32] - 0.0).abs() < 1e-6,
        "i2s elem32 expected 0.0, got {}",
        y[32]
    );
    assert!(
        (y[64] - 2.0).abs() < 1e-6,
        "i2s elem64 expected 2.0, got {}",
        y[64]
    );
    assert!(
        (y[96] - (-2.0)).abs() < 1e-6,
        "i2s elem96 expected -2.0, got {}",
        y[96]
    );
    // every other element decodes to code 1 → 0
    for (e, v) in y.iter().enumerate() {
        if e == 0 || e == 32 || e == 64 || e == 96 {
            continue;
        }
        assert!(v.abs() < 1e-6, "i2s elem{e} expected 0.0, got {v}");
    }
    // Round-trip via the public dequant_block entry (mirrors what the seam calls at load).
    let y2 = dequant_block(infr_core::DType::I2S, &block).unwrap();
    assert_eq!(y2.len(), 128);
    assert!(y2.iter().all(|v| v.is_finite()));
    assert_eq!(y, y2);
}

#[test]
fn i2s_short_or_unaligned_slices_error_without_panicking() {
    assert!(
        dequant_block(infr_core::DType::I2S, &[])
            .unwrap()
            .is_empty()
    );
    assert!(dequant_codebook(infr_core::DType::I2S, &[]).is_empty());

    for bad in [
        &[0u8; 2][..],
        &[0u8; 3][..],
        &[0u8; 4][..],
        &[0u8; 5][..],
        &[0u8; 14][..],
        &[0u8; 35][..],
        &[0u8; 4 + 33][..],
    ] {
        let err = dequant_block(infr_core::DType::I2S, bad)
            .expect_err("malformed I2S slice must error")
            .to_string();
        assert!(err.contains("malformed"), "len={}: {err}", bad.len());
        assert!(
            dequant_codebook(infr_core::DType::I2S, bad).is_empty(),
            "len={}",
            bad.len()
        );
    }
}
