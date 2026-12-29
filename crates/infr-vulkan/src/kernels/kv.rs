//! The KV-cache quantize, dequantize and store kernels.

use super::*;

/// (kernel name, SPIR-V) for the TurboQuant KV quantize of `dt` (`src_f16` = f16 K, else f32 V).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn quant_turbo_kernel(dt: infr_core::DType, src_f16: bool) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match (dt, src_f16) {
        (Turbo2, false) => ("quant_turbo_t2", quant_turbo_t2_spv()),
        (Turbo2, true) => ("quant_turbo_t2_f16", quant_turbo_t2_f16_spv()),
        (Turbo3, false) => ("quant_turbo_t3", quant_turbo_t3_spv()),
        (Turbo3, true) => ("quant_turbo_t3_f16", quant_turbo_t3_f16_spv()),
        (Turbo4, false) => ("quant_turbo_t4", quant_turbo_t4_spv()),
        (Turbo4, true) => ("quant_turbo_t4_f16", quant_turbo_t4_f16_spv()),
        _ => unreachable!("quant_turbo_kernel for non-turbo dtype {dt:?}"),
    }
}

/// (kernel name, SPIR-V) for the TurboQuant KV dequant→f16 of `dt`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn dequant_turbo_kernel(dt: infr_core::DType) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match dt {
        Turbo2 => ("dequant_turbo_t2", dequant_turbo_t2_spv()),
        Turbo3 => ("dequant_turbo_t3", dequant_turbo_t3_spv()),
        Turbo4 => ("dequant_turbo_t4", dequant_turbo_t4_spv()),
        _ => unreachable!("dequant_turbo_kernel for non-turbo dtype {dt:?}"),
    }
}

/// (kernel name, SPIR-V) for the dense KV cast-store into `dst_dt` (F32/Bf16), `src_f16` = f16 K.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn store_kv_dense_kernel(
    dst_dt: infr_core::DType,
    src_f16: bool,
) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match (dst_dt, src_f16) {
        (F32, false) => ("store_kv_f32", store_kv_f32_spv()),
        (F32, true) => ("store_kv_f32_from_f16", store_kv_f32_from_f16_spv()),
        (Bf16, false) => ("store_kv_bf16", store_kv_bf16_spv()),
        (Bf16, true) => ("store_kv_bf16_from_f16", store_kv_bf16_from_f16_spv()),
        _ => unreachable!("store_kv_dense_kernel for non-dense KV dtype {dst_dt:?}"),
    }
}

/// (kernel name, SPIR-V) for the record-once decode (`-DUSE_PARAMS`) dense KV cast-store into
/// `dst_dt` (F32/Bf16), `src_f16` = f16 K.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn store_kv_dense_dyn_kernel(
    dst_dt: infr_core::DType,
    src_f16: bool,
) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match (dst_dt, src_f16) {
        (F32, false) => ("store_kv_f32_dyn", store_kv_f32_dyn_spv()),
        (F32, true) => ("store_kv_f32_from_f16_dyn", store_kv_f32_from_f16_dyn_spv()),
        (Bf16, false) => ("store_kv_bf16_dyn", store_kv_bf16_dyn_spv()),
        (Bf16, true) => (
            "store_kv_bf16_from_f16_dyn",
            store_kv_bf16_from_f16_dyn_spv(),
        ),
        _ => unreachable!("store_kv_dense_dyn_kernel for non-dense KV dtype {dst_dt:?}"),
    }
}

/// (kernel name, SPIR-V) for the KV quantize kernel of `dt` (`src_f16` = f16 K source, else f32 V).
/// Distinct names per variant so the recorder's name-keyed pipeline cache never collides.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn quant_kv_kernel(dt: infr_core::DType, src_f16: bool) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match (dt, src_f16) {
        (Q4_0, false) => ("quant_kv_q4_0", quant_kv_q4_0_spv()),
        (Q4_0, true) => ("quant_kv_q4_0_f16", quant_kv_q4_0_f16_spv()),
        (Q4_1, false) => ("quant_kv_q4_1", quant_kv_q4_1_spv()),
        (Q4_1, true) => ("quant_kv_q4_1_f16", quant_kv_q4_1_f16_spv()),
        (Q5_0, false) => ("quant_kv_q5_0", quant_kv_q5_0_spv()),
        (Q5_0, true) => ("quant_kv_q5_0_f16", quant_kv_q5_0_f16_spv()),
        (Q5_1, false) => ("quant_kv_q5_1", quant_kv_q5_1_spv()),
        (Q5_1, true) => ("quant_kv_q5_1_f16", quant_kv_q5_1_f16_spv()),
        (Iq4Nl, false) => ("quant_kv_iq4_nl", quant_kv_iq4_nl_spv()),
        (Iq4Nl, true) => ("quant_kv_iq4_nl_f16", quant_kv_iq4_nl_f16_spv()),
        _ => unreachable!("quant_kv_kernel for non-KV-quant dtype {dt:?}"),
    }
}

/// (kernel name, SPIR-V) for the record-once decode (`-DUSE_PARAMS`) KV quantize kernel of `dt`
/// (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, or `IQ4_NL`; `src_f16` = f16 K source, else f32 V).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn quant_kv_dyn_kernel(dt: infr_core::DType, src_f16: bool) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match (dt, src_f16) {
        (Q4_0, false) => ("quant_kv_q4_0_dyn", quant_kv_q4_0_dyn_spv()),
        (Q4_0, true) => ("quant_kv_q4_0_f16_dyn", quant_kv_q4_0_f16_dyn_spv()),
        (Q4_1, false) => ("quant_kv_q4_1_dyn", quant_kv_q4_1_dyn_spv()),
        (Q4_1, true) => ("quant_kv_q4_1_f16_dyn", quant_kv_q4_1_f16_dyn_spv()),
        (Q5_0, false) => ("quant_kv_q5_0_dyn", quant_kv_q5_0_dyn_spv()),
        (Q5_0, true) => ("quant_kv_q5_0_f16_dyn", quant_kv_q5_0_f16_dyn_spv()),
        (Q5_1, false) => ("quant_kv_q5_1_dyn", quant_kv_q5_1_dyn_spv()),
        (Q5_1, true) => ("quant_kv_q5_1_f16_dyn", quant_kv_q5_1_f16_dyn_spv()),
        (Iq4Nl, false) => ("quant_kv_iq4_nl_dyn", quant_kv_iq4_nl_dyn_spv()),
        (Iq4Nl, true) => ("quant_kv_iq4_nl_f16_dyn", quant_kv_iq4_nl_f16_dyn_spv()),
        _ => unreachable!("quant_kv_dyn_kernel for non-replay KV-quant dtype {dt:?}"),
    }
}

/// (kernel name, SPIR-V) for the KV dequant→f16 prefix expander of `dt`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn dequant_kv_kernel(dt: infr_core::DType) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match dt {
        Q4_0 => ("dequant_kv_q4_0", dequant_kv_q4_0_spv()),
        Q4_1 => ("dequant_kv_q4_1", dequant_kv_q4_1_spv()),
        Q5_0 => ("dequant_kv_q5_0", dequant_kv_q5_0_spv()),
        Q5_1 => ("dequant_kv_q5_1", dequant_kv_q5_1_spv()),
        Iq4Nl => ("dequant_kv_iq4_nl", dequant_kv_iq4_nl_spv()),
        Bf16 => ("dequant_kv_bf16", dequant_kv_bf16_spv()),
        _ => unreachable!("dequant_kv_kernel for non-prepass KV dtype {dt:?}"),
    }
}
