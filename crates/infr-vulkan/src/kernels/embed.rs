//! The embedding-row gather and dequant kernels.

use super::*;

/// Kernel-cache NAME + availability for the embedding-row gather+dequant (`Op::EmbedGather`); the
/// SPIR-V lives in [`embed_gather_spv`]. `None` = format has no
/// build (grid-table IQ formats) — the runner then keeps the host embed path.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn embed_gather_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    // Delegate to the SPIR-V source of truth so the gate and the loaded shader can never drift
    // (a name-table-only dtype was a mid-inference `expect()` panic; see AUDIT #1).
    embed_gather_spv(dtype).map(|(name, _)| name)
}

/// SPIR-V (kernel-cache name + words) for [`embed_gather_kernel_name`]'s pick — the token-embedding
/// table read from a `bufferDeviceAddress` arena, same convention as [`native_streamed_build_spv`];
/// the sole weight build. Production dispatches it via
/// [`crate::recorder::Recorder::embed_gather`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn embed_gather_spv(dtype: infr_core::DType) -> Option<(&'static str, &'static [u32])> {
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
        Q2_0 => v!("embed_gather_q2_0"),
        Pq2_0 => v!("embed_gather_pq2_0"),
        Ptq1_0 => v!("embed_gather_ptq1_0"),
        Q1_0 => v!("embed_gather_q1_0"),
        Pq1_0 => v!("embed_gather_pq1_0"),
        _ => None,
    }
}
