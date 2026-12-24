//! Pure dequantization kernels — DType + bytes → f32. No GGUF parsing, no weight loading.
//! They live in `infr-gguf`, below `infr-llama`, so that `infr-cpu` can use them without
//! depending on `infr-llama`, which depends on it.
use crate::{Error, Result};
use infr_core::decode_spec::block_layout;

mod affine;
mod fp4;
mod iquant;
mod ternary;

pub use affine::{
    Factored, dequant_factored, expand_factored, factor_block, has_factored_form, k4,
};
pub use fp4::{KVALUES_MXFP4, e8m0_to_fp32_half, ue4m3_to_fp32};
pub use iquant::{IQ1S_DELTA, KVALUES_IQ4NL};
pub use ternary::I2S_GROUP_ELEMS;

/// Dequantize a tensor's raw `bytes` of `dtype` into host f32. Handles plain floats
/// (F32/F16/BF16), affine quants (via [`dequant_factored`]) and codebook quants. The single
/// host-side dequant entry point.
///
/// `bytes` must be whole elements or blocks of `dtype` (for I2S: empty, or whole code groups and
/// the trailing scale).
///
/// # Errors
/// [`Error::Malformed`] for any other length, [`Error::Unsupported`] for a dtype with no host
/// decoder.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn dequant_block(dtype: infr_core::DType, bytes: &[u8]) -> Result<Vec<f32>> {
    use infr_core::DType::*;
    // The affine formats are checked by `dequant_factored` and i2_s by its arm below.
    match dtype {
        F32 => check_whole(dtype, bytes.len(), 4, "elements")?,
        F16 | Bf16 => check_whole(dtype, bytes.len(), 2, "elements")?,
        d if d != I2S && is_codebook_quant(d) => {
            check_whole(d, bytes.len(), block_layout(d).1, "blocks")?
        }
        _ => {}
    }
    Ok(match dtype {
        // Decoded per element rather than cast: a tensor slice of the mapping is only as aligned
        // as the file's offsets, and a cast panics on anything not 4-aligned.
        F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect(),
        Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from_bits((u16::from_le_bytes(c) as u32) << 16))
            .collect(),
        // Affine quants: decode once into the compact factored form, then expand in a
        // single fused pass, writing straight into the output: the f16 super scales are
        // widened once per `dblk` and the `(sc, m)` multipliers once per 16-element block,
        // and no numel-sized scale or min buffer is allocated. [`expand_factored`] owns the
        // arithmetic, so another consumer of the factored form gets the same bits.
        d if is_quant(d) => {
            let f = dequant_factored(d, bytes)?;
            let mut out = vec![0f32; f.codes.len()];
            let spb = f.dblk / 16 * 2; // dblk is a multiple of 16
            for (b, o) in out.chunks_exact_mut(f.dblk).enumerate() {
                expand_factored(
                    f.dd[2 * b].to_f32(),
                    f.dd[2 * b + 1].to_f32(),
                    &f.codes[b * f.dblk..(b + 1) * f.dblk],
                    &f.scm[b * spb..(b + 1) * spb],
                    o,
                );
            }
            out
        }
        I2S => {
            if bytes.is_empty() {
                Vec::new()
            } else {
                let lane = I2S_GROUP_ELEMS / 4;
                if bytes.len() <= 4 || !(bytes.len() - 4).is_multiple_of(lane) {
                    return Err(malformed(format_args!(
                        "I2S slice of {} bytes is malformed (expected 0 or 4 + a positive \
                         multiple of {lane} bytes)",
                        bytes.len()
                    )));
                }
                dequant_codebook(I2S, bytes)
            }
        }
        d if is_codebook_quant(d) => dequant_codebook(d, bytes),
        infr_core::DType::Exl3 => {
            return Err(unsupported(format_args!(
                "EXL3 trellis tiles have no per-row dequant (`infr_gguf::exl3` decodes a whole \
                 matrix)"
            )));
        }
        other => {
            return Err(unsupported(format_args!(
                "dtype {other:?} (host dequant wants F16/F32/BF16/quant)"
            )));
        }
    })
}

/// Refuse a slice of `len` bytes that ends inside one of `dtype`'s `unit`-byte elements or blocks:
/// the decoders read whole ones only, and would drop the rest.
// per-call leaf, too small to probe (see docs/perf/playbook.md)
#[cfg_attr(feature = "profile", infr_prof::skip)]
#[inline]
fn check_whole(dtype: infr_core::DType, len: usize, unit: usize, units: &str) -> Result<()> {
    if !len.is_multiple_of(unit) {
        return Err(malformed(format_args!(
            "{dtype:?} slice of {len} bytes is not whole {unit}-byte {units}"
        )));
    }
    Ok(())
}

// The errors of the dequant paths are built out of line: built in place, the construction changes
// how the compiler lays out the block loops.
#[cfg_attr(feature = "profile", infr_prof::skip)]
#[cold]
#[inline(never)]
fn malformed(what: std::fmt::Arguments<'_>) -> Error {
    Error::malformed(what.to_string())
}

#[cfg_attr(feature = "profile", infr_prof::skip)]
#[cold]
#[inline(never)]
fn unsupported(what: std::fmt::Arguments<'_>) -> Error {
    Error::unsupported(what.to_string())
}

/// f32 → f16, saturating to ±65504 (f16 max) instead of overflowing to ±inf. Preserves NaN. Used
/// when down-converting bf16/f32 weights for the f16 fused path so a large-magnitude weight clips
/// to the largest finite f16 rather than corrupting the matmul with inf/NaN.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn f32_to_f16_sat(x: f32) -> half::f16 {
    const F16_MAX: f32 = 65504.0;
    if x.is_nan() {
        half::f16::NAN
    } else {
        half::f16::from_f32(x.clamp(-F16_MAX, F16_MAX))
    }
}

/// The first `N` bytes of `b`, which the caller has cut to that length: a fixed-width field.
// per-call leaf, too small to probe (see docs/perf/playbook.md)
#[cfg_attr(feature = "profile", infr_prof::skip)]
#[inline(always)]
fn field<const N: usize>(b: &[u8]) -> [u8; N] {
    *b.first_chunk().expect("cut to the field's width")
}

// per-call leaf, too small to probe (see docs/perf/playbook.md)
#[cfg_attr(feature = "profile", infr_prof::skip)]
#[inline]
pub fn rdf16(b: &[u8]) -> f32 {
    half::f16::from_le_bytes([b[0], b[1]]).to_f32()
}

// ─── codebook (non-affine) dequant ───────────────────────────────────────────

/// True for codebook quants (IQ*/TQ*/fp4) that go host-dequant → f16, NOT the GPU affine path.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn is_codebook_quant(d: infr_core::DType) -> bool {
    use infr_core::DType::*;
    matches!(
        d,
        Iq1S | Iq1M
            | Iq2Xxs
            | Iq2Xs
            | Iq2S
            | Iq3Xxs
            | Iq3S
            | Iq4Nl
            | Iq4Xs
            | Tq1_0
            | Tq2_0
            | Ptq1_0
            | Q2_0
            | Pq2_0
            | Q1_0
            | Pq1_0
            | Mxfp4
            | Nvfp4
            | I2S
    )
}

/// Dequantize a codebook (non-affine) quant to f32. Ported from llama.cpp `ggml-quants.c`.
/// Returns a `Vec<f32>` of length `numel` in natural tensor order. `bytes` are whole blocks or
/// groups: [`dequant_block`] checks it.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn dequant_codebook(dtype: infr_core::DType, bytes: &[u8]) -> Vec<f32> {
    use infr_core::DType::*;
    match dtype {
        Iq4Nl => iquant::dequant_iq4_nl(bytes),
        Iq4Xs => iquant::dequant_iq4_xs(bytes),
        Iq2Xxs => iquant::dequant_iq2_xxs(bytes),
        Iq2Xs => iquant::dequant_iq2_xs(bytes),
        Iq2S => iquant::dequant_iq2_s(bytes),
        Iq3Xxs => iquant::dequant_iq3_xxs(bytes),
        Iq3S => iquant::dequant_iq3_s(bytes),
        Iq1S => iquant::dequant_iq1_s(bytes),
        Iq1M => iquant::dequant_iq1_m(bytes),
        Tq1_0 | Ptq1_0 => ternary::dequant_tq1_0_codec(bytes, block_layout(dtype).0),
        Tq2_0 => ternary::dequant_tq2_0(bytes),
        Q2_0 | Pq2_0 => ternary::dequant_q2_0_codec(bytes, block_layout(dtype).0),
        Q1_0 | Pq1_0 => ternary::dequant_q1_0_codec(bytes, block_layout(dtype).0),
        Mxfp4 => fp4::dequant_mxfp4(bytes),
        Nvfp4 => fp4::dequant_nvfp4(bytes),
        I2S => ternary::dequant_i2s(bytes),
        other => unreachable!("`dequant_block` sends only codebook quants here, not {other:?}"),
    }
}

/// True for types that go through the GPU in-kernel affine dequant path (`Wt::Q`).
/// All affine quants: legacy round quants + k-quants (Q2K–Q6K).
/// Codebook quants (IQ*/TQ*/fp4) are NOT included — they go host-dequant → f16.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn is_quant(d: infr_core::DType) -> bool {
    has_factored_form(d)
}

#[cfg(test)]
#[path = "dequant/dequant_tests.rs"]
mod dequant_tests;
