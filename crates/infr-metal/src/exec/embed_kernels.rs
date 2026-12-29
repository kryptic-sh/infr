//! Which kernel gathers the rows of a token embedding table, by its format.

use infr_core::tensor::DType;

pub fn metal_embed_gather_kern(dt: DType) -> Option<&'static str> {
    match dt {
        DType::F32 => Some("embed_gather_f32"),
        DType::F16 => Some("embed_gather_f16"),
        DType::Bf16 => Some("embed_gather_bf16"),
        DType::Q8_0 => Some("embed_gather_q8_0"),
        DType::Q4_0 => Some("embed_gather_q4_0"),
        DType::Q5_0 => Some("embed_gather_q5_0"),
        DType::Q4_1 => Some("embed_gather_q4_1"),
        DType::Q5_1 => Some("embed_gather_q5_1"),
        DType::Mxfp4 => Some("embed_gather_mxfp4"),
        DType::Nvfp4 => Some("embed_gather_nvfp4"),
        DType::Q2_0 => Some("embed_gather_q2_0"),
        DType::Pq2_0 => Some("embed_gather_pq2_0"),
        DType::Tq2_0 => Some("embed_gather_tq2_0"),
        DType::Tq1_0 => Some("embed_gather_tq1_0"),
        DType::Ptq1_0 => Some("embed_gather_ptq1_0"),
        DType::Q1_0 => Some("embed_gather_q1_0"),
        DType::Pq1_0 => Some("embed_gather_pq1_0"),
        DType::Q2K => Some("embed_gather_q2k"),
        DType::Q3K => Some("embed_gather_q3k"),
        DType::Q4K => Some("embed_gather_q4k"),
        DType::Q5K => Some("embed_gather_q5k"),
        DType::Q6K => Some("embed_gather_q6k"),
        DType::Iq4Nl => Some("embed_gather_iq4nl"),
        DType::Iq4Xs => Some("embed_gather_iq4xs"),
        DType::Iq1S => Some("embed_gather_iq1s"),
        DType::Iq1M => Some("embed_gather_iq1m"),
        DType::Iq2Xxs => Some("embed_gather_iq2xxs"),
        DType::Iq2Xs => Some("embed_gather_iq2xs"),
        DType::Iq2S => Some("embed_gather_iq2s"),
        DType::Iq3Xxs => Some("embed_gather_iq3xxs"),
        DType::Iq3S => Some("embed_gather_iq3s"),
        _ => None,
    }
}
