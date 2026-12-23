//! MXFP4 and NVFP4: their 4-bit codebook, block scales and decoders.
use infr_core::decode_spec::block_layout;
use infr_core::DType;

/// MXFP4 / NVFP4 signed 4-bit codebook (E2M1 format × 2).
///
/// Ref: llama.cpp ggml-common.h l.1116: `kvalues_mxfp4`
pub const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Decode an E8M0 exponent byte to float32, halved (= 2^(x-128)).
/// Matches llama.cpp `ggml_e8m0_to_fp32_half` (ggml-impl.h l.477).
#[inline(always)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn e8m0_to_fp32_half(x: u8) -> f32 {
    if x < 2 {
        f32::from_bits(0x0020_0000u32 << x)
    } else {
        f32::from_bits(((x as u32) - 1) << 23)
    }
}

/// Decode a UE4M3 byte (unsigned, 4 exp bits bias=7, 3 mantissa bits) to float32, halved.
/// Matches llama.cpp `ggml_ue4m3_to_fp32` (ggml-impl.h l.502).
#[inline(always)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn ue4m3_to_fp32(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as i32;
    let man = (x & 0x7) as f32;
    let raw = if exp == 0 {
        man * f32::powi(2.0, -9)
    } else {
        (1.0 + man / 8.0) * f32::powi(2.0, exp - 7)
    };
    raw * 0.5
}

/// MXFP4: block = [u8 e][u8 qs[16]], 17 bytes, QK_MXFP4=32
///
/// ```text
/// E8M0 shared exponent + nibble-packed E2M1 4-bit values.
///   d = e8m0_to_fp32_half(e) = 2^(e-128)
///   x0 = kvalues_mxfp4[qs[j] & 0xF]; x1 = kvalues_mxfp4[qs[j] >> 4]
///   y[j+0] = x0*d; y[j+16] = x1*d
/// ```
/// Ref: llama.cpp dequantize_row_mxfp4 (ggml-quants.c)
pub(super) fn dequant_mxfp4(bytes: &[u8]) -> Vec<f32> {
    let (qpb, bpb) = const { block_layout(DType::Mxfp4) };
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qpb];
    for b in 0..nblk {
        let blk = &bytes[b * bpb..(b + 1) * bpb];
        let d = e8m0_to_fp32_half(blk[0]);
        let qs = &blk[1..17];
        let base = b * qpb;
        for j in 0..16usize {
            let x0 = KVALUES_MXFP4[(qs[j] & 0xF) as usize] as f32;
            let x1 = KVALUES_MXFP4[(qs[j] >> 4) as usize] as f32;
            out[base + j] = x0 * d;
            out[base + j + 16] = x1 * d;
        }
    }
    out
}

/// NVFP4: block = [u8 d[4]][u8 qs[32]], 36 bytes, QK_NVFP4=64
///
/// ```text
/// 4 sub-blocks of 16 elements each; UE4M3 scale per sub-block.
///   For s in 0..4: d = ue4m3_to_fp32(scales[s])
///     For j in 0..8: v0 = kvalues_mxfp4[qs[s*8+j] & 0xF]; v1 = kvalues_mxfp4[qs[s*8+j] >> 4]
///     yb[j] = v0*d; yb[j+8] = v1*d
/// ```
/// Ref: llama.cpp dequantize_row_nvfp4 (ggml-quants.c)
pub(super) fn dequant_nvfp4(bytes: &[u8]) -> Vec<f32> {
    let (qpb, bpb) = const { block_layout(DType::Nvfp4) };
    let nblk = bytes.len() / bpb;
    let mut out = vec![0.0f32; nblk * qpb];
    for b in 0..nblk {
        let blk = &bytes[b * bpb..(b + 1) * bpb];
        let scales = &blk[0..4];
        let qs = &blk[4..36];
        let base = b * qpb;
        for s in 0..4usize {
            let d = ue4m3_to_fp32(scales[s]);
            let ybase = base + s * 16;
            for j in 0..8usize {
                let v0 = KVALUES_MXFP4[(qs[s * 8 + j] & 0xF) as usize] as f32;
                let v1 = KVALUES_MXFP4[(qs[s * 8 + j] >> 4) as usize] as f32;
                out[ybase + j] = v0 * d;
                out[ybase + j + 8] = v1 * d;
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "fp4_tests.rs"]
mod dequant_tests;
