//! The embedding-row gather and dequant kernels.

use super::*;

/// The cache name alone of [`embed_gather_spv`]'s pick, for the test of the name gates.
#[cfg(test)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn embed_gather_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    // Delegate to the SPIR-V source of truth so the gate and the loaded shader can never drift
    // (a name-table-only dtype was a mid-inference `expect()` panic).
    embed_gather_spv(dtype).map(|(name, _)| name)
}

/// SPIR-V (kernel-cache name + words) for the embedding-row gather+dequant (`Op::EmbedGather`): the
/// token-embedding table read from a `bufferDeviceAddress` arena, same convention as
/// [`native_streamed_build_spv`]; the sole weight build. `None` = the format has no build
/// (grid-table IQ formats), and the runner then keeps the host embed path. Production dispatches it
/// via [`crate::recorder::Recorder::embed_gather`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn embed_gather_spv(dtype: infr_core::DType) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            Some(($name, s))
        }};
    }
    match dtype {
        Q8_0 => v!("embed_gather_q8_0"),
        Bf16 => v!("embed_gather_bf16"),
        F16 => v!("embed_gather_f16"),
        Q4_0 => v!("embed_gather_q4_0"),
        Q4_1 => v!("embed_gather_q4_1"),
        Q5_0 => v!("embed_gather_q5_0"),
        Q5_1 => v!("embed_gather_q5_1"),
        Q2K => v!("embed_gather_q2k"),
        Q3K => v!("embed_gather_q3k"),
        Q4K => v!("embed_gather_q4k"),
        Q5K => v!("embed_gather_q5k"),
        Q6K => v!("embed_gather_q6k"),
        Iq4Nl => v!("embed_gather_iq4nl"),
        Iq4Xs => v!("embed_gather_iq4xs"),
        Mxfp4 => v!("embed_gather_mxfp4"),
        Nvfp4 => v!("embed_gather_nvfp4"),
        Tq1_0 => v!("embed_gather_tq1_0"),
        Tq2_0 => v!("embed_gather_tq2_0"),
        Iq1S => v!("embed_gather_iq1s"),
        Iq1M => v!("embed_gather_iq1m"),
        Iq2Xxs => v!("embed_gather_iq2xxs"),
        Iq2Xs => v!("embed_gather_iq2xs"),
        Iq2S => v!("embed_gather_iq2s"),
        Iq3Xxs => v!("embed_gather_iq3xxs"),
        Iq3S => v!("embed_gather_iq3s"),
        Q2_0 => v!("embed_gather_q2_0"),
        Pq2_0 => v!("embed_gather_pq2_0"),
        Ptq1_0 => v!("embed_gather_ptq1_0"),
        Q1_0 => v!("embed_gather_q1_0"),
        Pq1_0 => v!("embed_gather_pq1_0"),
        _ => None,
    }
}

/// SPIR-V (kernel-cache name + words) for the dequantize-and-transpose of a resident embedding
/// table into DiffusionGemma's f16 `[ne, vocab]` `sc_embT` weight (`Backend::build_sc_embt`): the
/// same per-format roster as [`embed_gather_spv`], read from a `bufferDeviceAddress` arena and
/// written transposed. `None` = the format has no build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn embed_transpose_spv(dtype: infr_core::DType) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            Some(($name, s))
        }};
    }
    match dtype {
        F32 => v!("embed_transpose_f32"),
        Q8_0 => v!("embed_transpose_q8_0"),
        Bf16 => v!("embed_transpose_bf16"),
        F16 => v!("embed_transpose_f16"),
        Q4_0 => v!("embed_transpose_q4_0"),
        Q4_1 => v!("embed_transpose_q4_1"),
        Q5_0 => v!("embed_transpose_q5_0"),
        Q5_1 => v!("embed_transpose_q5_1"),
        Q2K => v!("embed_transpose_q2k"),
        Q3K => v!("embed_transpose_q3k"),
        Q4K => v!("embed_transpose_q4k"),
        Q5K => v!("embed_transpose_q5k"),
        Q6K => v!("embed_transpose_q6k"),
        Iq4Nl => v!("embed_transpose_iq4nl"),
        Iq4Xs => v!("embed_transpose_iq4xs"),
        Mxfp4 => v!("embed_transpose_mxfp4"),
        Nvfp4 => v!("embed_transpose_nvfp4"),
        Tq1_0 => v!("embed_transpose_tq1_0"),
        Tq2_0 => v!("embed_transpose_tq2_0"),
        Iq1S => v!("embed_transpose_iq1s"),
        Iq1M => v!("embed_transpose_iq1m"),
        Iq2Xxs => v!("embed_transpose_iq2xxs"),
        Iq2Xs => v!("embed_transpose_iq2xs"),
        Iq2S => v!("embed_transpose_iq2s"),
        Iq3Xxs => v!("embed_transpose_iq3xxs"),
        Iq3S => v!("embed_transpose_iq3s"),
        Q2_0 => v!("embed_transpose_q2_0"),
        Pq2_0 => v!("embed_transpose_pq2_0"),
        Q1_0 => v!("embed_transpose_q1_0"),
        Pq1_0 => v!("embed_transpose_pq1_0"),
        Ptq1_0 => v!("embed_transpose_ptq1_0"),
        _ => None,
    }
}

/// SPIR-V words for the F32 row-gather build (`embed_gather.comp -DFMT_F32`), which copies raw
/// f32 elements for any positive row width `ne` (not restricted to multiples of 32, e.g.
/// `kokoro`'s `position_embd.weight`). Kept separate from [`embed_gather_spv`] so
/// [`embed_gather_spv`] stays equal to `infr_core::tensor::EMBED_GATHER_DTYPES`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn embed_gather_f32_spv() -> &'static [u32] {
    static S: OnceLock<Vec<u32>> = OnceLock::new();
    S.get_or_init(|| {
        spv_words(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/embed_gather_f32.spv"
        )))
    })
    .as_slice()
}
