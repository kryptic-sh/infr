//! Deterministic synthetic payloads: activations and valid quantized weights.

use infr_core::decode_spec::block_spec;
#[cfg(doc)]
use infr_core::decode_spec::WEIGHT_QUANTS;
use infr_core::tensor::DType;

/// Deterministic LCG byte stream — an arbitrary but reproducible payload for the code / nibble /
/// grid-index fields of a quant block, all of which decode to FINITE values for ANY bit pattern.
/// (Only a block's scale slots must be sane; [`synth_weight`] writes those from the spec.)
pub fn lcg_bytes(seed: u32, n: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; n];
    rngr::Lcg32::new(seed).fill_bytes(&mut bytes);
    bytes
}

/// Deterministic small-magnitude f32 stream — activations that stay well inside f16 range so a
/// backend that rounds activations to f16 is not being tested on overflow.
pub fn gen_f32(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
        .collect()
}

/// The per-format `(d, min)` magnitudes [`synth_weight`] writes into a block's scale slots.
///
/// These are NOT arbitrary: a synthetic weight has to land in a realistic magnitude band or the
/// parity comparison degenerates. Formats whose codes are wide (Q8_0's ±127, IQ3_S's grid) take a
/// small `d`; the low-bit-width ternary/codebook formats take a larger one. Values match the
/// magnitudes the pre-existing Metal and CPU parity suites had converged on independently, so
/// moving those suites onto the harness does not change what they measure.
pub fn synth_scales(dtype: DType) -> (f32, f32) {
    match dtype {
        DType::Q8_0 => (0.01, 0.0),
        DType::Q4_0 | DType::Q5_0 => (0.04, 0.0),
        DType::Q4_1 | DType::Q5_1 => (0.04, -0.30),
        DType::Q2K | DType::Q4K | DType::Q5K => (0.05, 0.10),
        DType::Q3K | DType::Q6K => (0.03, 0.0),
        DType::Iq4Nl => (0.004, 0.0),
        DType::Iq4Xs => (0.06, 0.0),
        DType::Iq2Xxs | DType::Iq2Xs | DType::Iq2S => (0.015, 0.0),
        DType::Iq3Xxs => (0.008, 0.0),
        DType::Iq3S => (0.002, 0.0),
        DType::Iq1S | DType::Iq1M => (0.03, 0.0),
        DType::Tq1_0
        | DType::Tq2_0
        | DType::Ptq1_0
        | DType::I2S
        | DType::Q2_0
        | DType::Pq2_0
        | DType::Q1_0
        | DType::Pq1_0 => (0.05, 0.0),
        // MXFP4's E8M0 is a pure power of two; NVFP4's UE4M3 sub-scales spread around `d`.
        DType::Mxfp4 => (0.25, 0.0),
        DType::Nvfp4 => (0.5, 0.0),
        DType::Turbo2 | DType::Turbo3 | DType::Turbo4 => (0.05, 0.0),
        _ => (1.0, 0.0),
    }
}

/// Synthesize a **valid** quantized weight of `n_elem` elements in `dtype`:
///
/// - For every per-block quant format in [`WEIGHT_QUANTS`], built entirely from
///   [`infr_core::decode_spec`]: LCG payload bytes (finite-decoding for any pattern) with every
///   declared scale slot overwritten by [`BlockSpec::write_scales`](infr_core::decode_spec::BlockSpec::write_scales)
///   at this format's [`synth_scales`] magnitudes.
/// - For [`DType::I2S`] (BitNet ternary with one per-tensor `f32` scale after the packed codes),
///   `n_elem / 4` bytes of valid ternary 2-bit codes (`{0, 1, 2}` → `{-1, 0, +1}`) followed by the
///   4-byte little-endian `f32` scale from [`synth_scales`] (or empty when `n_elem == 0`).
///
/// This is the payoff of having a spec: ONE builder covers every weight quant, including the
/// three with non-f16 scale encodings (MXFP4's E8M0, NVFP4's four UE4M3 sub-scales, IQ1_M's `d`
/// split across the top nibbles of its four scale words) that previously needed bespoke per-format
/// builders duplicated in two backends' test suites.
///
/// Panics if `n_elem` is not a whole number of blocks (or, for `I2S`, a multiple of
/// [`infr_gguf::dequant::I2S_GROUP_ELEMS`]).
pub fn synth_weight(dtype: DType, n_elem: usize, seed: u32) -> Vec<u8> {
    if dtype == DType::I2S {
        let group = infr_gguf::dequant::I2S_GROUP_ELEMS;
        assert_eq!(
            n_elem % group,
            0,
            "I2S: {n_elem} elements is not a multiple of {group}"
        );
        if n_elem == 0 {
            return Vec::new();
        }
        let mut out = lcg_bytes(seed, n_elem / 4);
        for byte in &mut out {
            let mut packed = 0u8;
            for shift in [0, 2, 4, 6] {
                let code = (*byte >> shift) & 3;
                let ternary = if code == 3 { 1 } else { code };
                packed |= ternary << shift;
            }
            *byte = packed;
        }
        let (d, _) = synth_scales(DType::I2S);
        out.extend_from_slice(&d.to_le_bytes());
        return out;
    }
    let s = block_spec(dtype);
    assert_eq!(
        n_elem % s.block_elems,
        0,
        "{dtype:?}: {n_elem} elements is not a whole number of {}-element blocks",
        s.block_elems
    );
    let nblk = n_elem / s.block_elems;
    let (d, min) = synth_scales(dtype);
    let mut out = Vec::with_capacity(nblk * s.block_bytes);
    for b in 0..nblk {
        let mut blk = lcg_bytes(seed ^ b as u32, s.block_bytes);
        s.write_scales(&mut blk, d, min);
        out.extend_from_slice(&blk);
    }
    out
}

/// f16 little-endian bytes for an f32 slice (an F16 weight/table upload).
pub fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect()
}

/// Raw little-endian bytes for an f32 slice.
pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}
