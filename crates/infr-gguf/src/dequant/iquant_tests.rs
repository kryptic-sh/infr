use super::*;
use crate::dequant::dequant_codebook;

// ── IQ4_NL ──────────────────────────────────────────────────────────────────
// Block: [half d][uint8 qs[16]], 32 elements, 18 bytes
// y[j] = d * KVALUES_IQ4NL[qs[j] & 0xF]; y[j+16] = d * KVALUES_IQ4NL[qs[j] >> 4]
// Reference: llama.cpp dequantize_row_iq4_nl (ggml-quants.c l.2653)
#[test]
fn iq4nl_single_block() {
    // d=1.0, qs[0]=0x80 (lo=0, hi=8)
    // KVALUES_IQ4NL[0] = -127, KVALUES_IQ4NL[8] = 1
    // y[0] = 1.0 * (-127) = -127.0
    // y[16] = 1.0 * 1 = 1.0
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 18];
    block[0..2].copy_from_slice(&d_bytes);
    block[2] = 0x80; // lo=0→-127, hi=8→1
    let y = dequant_codebook(infr_core::DType::Iq4Nl, &block);
    assert_eq!(y.len(), 32);
    assert!(
        (y[0] - (-127.0)).abs() < 1e-3,
        "iq4nl y[0] expected -127.0, got {}",
        y[0]
    );
    assert!(
        (y[16] - 1.0).abs() < 1e-3,
        "iq4nl y[16] expected 1.0, got {}",
        y[16]
    );
}

// ── IQ4_XS ──────────────────────────────────────────────────────────────────
// Block: [half d][uint16 scales_h][uint8 scales_l[4]][uint8 qs[128]], 256 elements, 136 bytes
// y = d*(ls-32) * KVALUES_IQ4NL[q4], ls is 6-bit per 32-elem sub-block
// Reference: llama.cpp dequantize_row_iq4_xs (ggml-quants.c l.2671)
#[test]
fn iq4xs_single_block() {
    // d=1.0, scales: all sub-blocks have ls=32 → dl=d*(32-32)=0 → y=0
    // Verify: all 256 outputs are 0.0
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 136];
    block[0..2].copy_from_slice(&d_bytes);
    // scales_h=0, scales_l=[0x00,0x00,0x00,0x00]: all lo=0, all hi=0 → ls=0 → dl=-32
    // Wait: ls=lo|(hi<<4). With scales_h=0 and scales_l=0, ls=0. dl=1.0*(0-32)=-32.
    // qs all 0: qs[j]&0xF=0 → KVALUES_IQ4NL[0]=-127; qs[j]>>4=0 → -127
    // y = -32 * (-127) = 4064.0 (all elements)
    let y = dequant_codebook(infr_core::DType::Iq4Xs, &block);
    assert_eq!(y.len(), 256);
    let expected = -32.0_f32 * KVALUES_IQ4NL[0] as f32; // 4064.0
    for i in 0..256 {
        assert!(
            (y[i] - expected).abs() < 0.5,
            "iq4xs y[{i}] expected {expected}, got {}",
            y[i]
        );
    }
}

// ── IQ1_S ───────────────────────────────────────────────────────────────────
// Block: [half d][u8 qs[32]][u16 qh[8]], 50 bytes, QK_K=256
// All-zero block: d=1.0, qh=0 → dl=1.0*(2*0+1)=1.0, delta=+0.125, grid_idx=0
//   IQ1S_GRID[0] = 0xffffffffffffffff → gv=-1 for all j
//   y[j] = 1.0 * (-1.0 + 0.125) = -0.875 for all 256 elements
// Ref: llama.cpp dequantize_row_iq1_s (ggml-quants.c l.2578)
#[test]
fn iq1s_single_block() {
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 50];
    block[0..2].copy_from_slice(&d_bytes);
    // qs=0, qh=0 → grid_idx=0, dl=1.0, delta=+0.125
    let y = dequant_codebook(infr_core::DType::Iq1S, &block);
    assert_eq!(y.len(), 256);
    // IQ1S_GRID[0] = 0xffffffffffffffff → all bytes 0xFF = -1i8
    let expected = 1.0_f32 * (-1.0_f32 + IQ1S_DELTA);
    for i in 0..256 {
        assert!(
            (y[i] - expected).abs() < 1e-4,
            "iq1s y[{i}] expected {expected}, got {}",
            y[i]
        );
    }
}

// ── IQ1_M ───────────────────────────────────────────────────────────────────
// Block: [u8 qs[32]][u8 qh[16]][u8 scales[8]], 56 bytes, QK_K=256
// All-zero: scales=0 → d_bits=0 → d=0.0 → all y=0.0
// Ref: llama.cpp dequantize_row_iq1_m (ggml-quants.c l.2603)
#[test]
fn iq1m_single_block() {
    let block = vec![0u8; 56];
    let y = dequant_codebook(infr_core::DType::Iq1M, &block);
    assert_eq!(y.len(), 256);
    for i in 0..256 {
        assert!(y[i].abs() < 1e-4, "iq1m y[{i}] expected 0.0, got {}", y[i]);
    }
}

// ── IQ2_XXS ─────────────────────────────────────────────────────────────────
// Block: [half d][uint16 qs[32]], 66 bytes, QK_K=256
// Sub-block 0: aux0=0 → 4 grid indices all 0; aux1=0 → scale_mag=0, sign_idx=0
//   IQ2XXS_GRID[0] = 0x0808080808080808 → 8 bytes all 0x08
//   KSIGNS_IQ2XS[0] = 0 → no negations
//   db = 1.0*(0.5+0)*0.25 = 0.125
//   y = 0.125 * 8 = 1.0 for each of 8 elements × 4 groups = 32 elements
// Ref: llama.cpp dequantize_row_iq2_xxs (ggml-quants.c l.2416)
#[test]
fn iq2xxs_single_block() {
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 66];
    block[0..2].copy_from_slice(&d_bytes);
    // all qs = 0: aux0=0 (grid_idx=0), aux1=0 (scale_mag=0, sign_idx=0)
    let y = dequant_codebook(infr_core::DType::Iq2Xxs, &block);
    assert_eq!(y.len(), 256);
    // first sub-block, first element
    let expected = 0.125 * 8.0_f32;
    for i in 0..32 {
        assert!(
            (y[i] - expected).abs() < 1e-4,
            "iq2xxs y[{i}] expected {expected}, got {}",
            y[i]
        );
    }
    // remaining sub-blocks: same pattern (all zeros)
    for i in 32..256 {
        assert!(
            (y[i] - expected).abs() < 1e-4,
            "iq2xxs y[{i}] expected {expected}, got {}",
            y[i]
        );
    }
}

// ── IQ2_XS ──────────────────────────────────────────────────────────────────
// Block: [half d][uint16 qs[32]][uint8 scales[8]], 74 bytes, QK_K=256
// All zeros: scales[0]=0 → db0=db1=0.125; qs16=0 → grid_idx=0, sign_idx=0
//   IQ2XS_GRID[0] = 0x0808080808080808 → gv=8; KSIGNS[0]=0 → +1
//   y = 0.125 * 8 = 1.0 for first 32 elements
// Ref: llama.cpp dequantize_row_iq2_xs (ggml-quants.c l.2444)
#[test]
fn iq2xs_single_block() {
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 74];
    block[0..2].copy_from_slice(&d_bytes);
    let y = dequant_codebook(infr_core::DType::Iq2Xs, &block);
    assert_eq!(y.len(), 256);
    let expected = 0.125 * 8.0_f32;
    for i in 0..256 {
        assert!(
            (y[i] - expected).abs() < 1e-4,
            "iq2xs y[{i}] expected {expected}, got {}",
            y[i]
        );
    }
}

// ── IQ2_S ───────────────────────────────────────────────────────────────────
// Block: [half d][u8 qs[64]][u8 qh[8]][u8 scales[8]], 82 bytes, QK_K=256
// All zeros: scales=0 → db0=db1=0.125; qs_all[0]=0, qh[0]=0 → grid_idx=0
//   IQ2S_GRID[0] = 0x0808080808080808 → gv=8; signs[32]=0 → +1
//   y = 0.125 * 8 = 1.0 for all 256 elements
// Ref: llama.cpp dequantize_row_iq2_s (ggml-quants.c l.2471)
#[test]
fn iq2s_single_block() {
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 82];
    block[0..2].copy_from_slice(&d_bytes);
    let y = dequant_codebook(infr_core::DType::Iq2S, &block);
    assert_eq!(y.len(), 256);
    let expected = 0.125 * 8.0_f32;
    for i in 0..256 {
        assert!(
            (y[i] - expected).abs() < 1e-4,
            "iq2s y[{i}] expected {expected}, got {}",
            y[i]
        );
    }
}

// ── IQ3_XXS ─────────────────────────────────────────────────────────────────
// Block: [half d][u8 qs[96]], 98 bytes, QK_K=256
// qs[0..64]=0 → grid_idx=0 for all; qs[64..96]=0 → aux32=0 → scale_mag=0, sign_idx=0
//   IQ3XXS_GRID[0] = 0x04040404 → gv for j=0..3: 4; KSIGNS[0]=0 → +1
//   db = 1.0*(0.5+0)*0.5 = 0.25
//   y = 0.25 * 4 = 1.0 for first 32 elements
// Ref: llama.cpp dequantize_row_iq3_xxs (ggml-quants.c l.2503)
#[test]
fn iq3xxs_single_block() {
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 98];
    block[0..2].copy_from_slice(&d_bytes);
    let y = dequant_codebook(infr_core::DType::Iq3Xxs, &block);
    assert_eq!(y.len(), 256);
    let expected = 0.25 * 4.0_f32;
    for i in 0..256 {
        assert!(
            (y[i] - expected).abs() < 1e-4,
            "iq3xxs y[{i}] expected {expected}, got {}",
            y[i]
        );
    }
}

// ── IQ3_S ───────────────────────────────────────────────────────────────────
// Block: [half d][u8 qs[64]][u8 qh[8]][u8 signs[32]][u8 scales[4]], 110 bytes
// All zeros: scales=0 → db1=db2=1.0*(1+2*0)=1.0; qs=0, qh=0 → grid_idx=0
//   IQ3S_GRID[0] = 0x01010101 → gv for j=0..3: 1; signs[0]=0 → +1
//   y = 1.0 * 1 = 1.0 for all 256 elements
// Ref: llama.cpp dequantize_row_iq3_s (ggml-quants.c l.2535)
#[test]
fn iq3s_single_block() {
    let d_bytes = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut block = vec![0u8; 110];
    block[0..2].copy_from_slice(&d_bytes);
    let y = dequant_codebook(infr_core::DType::Iq3S, &block);
    assert_eq!(y.len(), 256);
    let expected = 1.0_f32;
    for i in 0..256 {
        assert!(
            (y[i] - expected).abs() < 1e-4,
            "iq3s y[{i}] expected {expected}, got {}",
            y[i]
        );
    }
}
