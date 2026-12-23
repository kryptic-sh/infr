#![allow(clippy::needless_range_loop)]
use crate::dequant::dequant_codebook;

// ── MXFP4 ───────────────────────────────────────────────────────────────────
// Block: [u8 e][u8 qs[16]], 17 bytes, QK_MXFP4=32
// e=128 → d=e8m0_to_fp32_half(128)=2^(128-128)=1.0; qs[0]=0x21 → lo=1, hi=2
//   y[0] = KVALUES_MXFP4[1]*1.0 = 1.0; y[16] = KVALUES_MXFP4[2]*1.0 = 2.0
// Ref: llama.cpp dequantize_row_mxfp4 (ggml-quants.c l.511)
#[test]
fn mxfp4_single_block() {
    let mut block = vec![0u8; 17];
    block[0] = 128; // e=128 → d=1.0
    block[1] = 0x21; // lo nibble=1→1, hi nibble=2→2
    let y = dequant_codebook(infr_core::DType::Mxfp4, &block);
    assert_eq!(y.len(), 32);
    assert!(
        (y[0] - 1.0).abs() < 1e-5,
        "mxfp4 y[0] expected 1.0, got {}",
        y[0]
    );
    assert!(
        (y[16] - 2.0).abs() < 1e-5,
        "mxfp4 y[16] expected 2.0, got {}",
        y[16]
    );
    // rest of qs=0 → x0=x1=0 → y=0.0
    for i in 1..16 {
        assert!(y[i].abs() < 1e-5, "mxfp4 y[{i}] expected 0.0, got {}", y[i]);
    }
}

// ── NVFP4 ───────────────────────────────────────────────────────────────────
// Block: [u8 d[4]][u8 qs[32]], 36 bytes, QK_NVFP4=64
// All-zero scales: d=ue4m3_to_fp32(0)=0.0 → all y=0.0
// Ref: llama.cpp dequantize_row_nvfp4 (ggml-quants.c l.531)
#[test]
fn nvfp4_single_block() {
    let block = vec![0u8; 36];
    let y = dequant_codebook(infr_core::DType::Nvfp4, &block);
    assert_eq!(y.len(), 64);
    for i in 0..64 {
        assert!(y[i].abs() < 1e-5, "nvfp4 y[{i}] expected 0.0, got {}", y[i]);
    }
}
