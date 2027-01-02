//! The mixture-of-experts parameters.

use super::types::{Axis, Kind, Param, Ty, Value, uint};

pub(super) const PARAMS: &[Param] = &[
    Param {
        family: "moe",
        name: "small_m",
        kind: Kind::Host,
        ty: uint(0, 64),
        axis: Axis::None,
        doc: "largest batch that takes the small-batch MoE path (per-row GEMVs); larger batches \
              take the batched expert GEMM. Capped at 64: past that one dispatch can outlast \
              the GPU hang watchdog",
        rule: "8",
        default: |_, _| Value::Uint(8),
        get: |t, _| Value::Uint(t.moe_small_m as u64),
        set: |t, _, v| t.moe_small_m = v.usize(),
    },
    Param {
        family: "moe",
        name: "int8_experts",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "the routed experts' batched and paged int8 expert GEMMs \
              (matmul_mmq_experts and matmul_mmq_experts_paged) past moe.small_m, and the \
              resident small-batch int8 id-GEMV (native_mmv_id_multi) for rows > 1 on covered \
              formats (decode rows == 1 and the paged small-batch arm stay f32); off, every MoE \
              prefill keeps the small-batch expert path at any row count unless the batched fp32 \
              K-quant expert GEMM (gemm.kq_fma) covers the model, and the seam holds the model's \
              prefill chunk at MOE_SMALL_M_CHUNK_MAX_ROWS where no batched expert GEMM serves its \
              chunks (read through Backend::moe_experts_int8 and Backend::moe_experts_kq_fma)",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.moe_int8_experts),
        set: |t, _, v| t.moe_int8_experts = v.flag(),
    },
    Param {
        family: "moe",
        name: "coopmat_experts",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in int8 cooperative-matrix EXPERT_GRID batched MoE expert GEMM \
              (native_gemm_i8cm_*_xp / _xp32, and native_gemm_i8cm_cm2_*_xp / _xp32 when \
              coopmat2 is active) for Q4_K and Q6_K when the device enumerates int8 coopmat and \
              passes the accumulator-layout probe; off by default (on for discrete AMD RDNA3 \
              under Mesa RADV via radv-rdna3-moe-coopmat-experts)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.moe_coopmat_experts),
        set: |t, _, v| t.moe_coopmat_experts = v.flag(),
    },
    Param {
        family: "moe",
        name: "coopmat_mxfp4",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in int8 cooperative-matrix EXPERT_GRID batched MoE expert GEMM \
              (native_gemm_i8cm_mxfp4_xp / _xp32) for MXFP4 when the device enumerates int8 \
              coopmat and passes the accumulator-layout probe; off by default (regresses \
              gpt-oss-20b MXFP4 on RX 7900 XTX RADV against the scalar dp4a MMQ tile)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.moe_coopmat_mxfp4),
        set: |t, _, v| t.moe_coopmat_mxfp4 = v.flag(),
    },
    Param {
        family: "moe",
        name: "coopmat_q5_0_q8_0",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in int8 cooperative-matrix EXPERT_GRID batched MoE expert GEMM \
              (native_gemm_i8cm_q5_0_xp / _xp32 and native_gemm_i8cm_q8_0_xp / _xp32) for Q5_0 \
              and Q8_0 when the device enumerates int8 coopmat and passes the accumulator-layout \
              probe; measured on the down stage (gate/up shares the tier, unmeasured); off by \
              default (on for discrete AMD RDNA3 under Mesa RADV via \
              radv-rdna3-moe-coopmat-legacy)",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.moe_coopmat_q5_0_q8_0),
        set: |t, _, v| t.moe_coopmat_q5_0_q8_0 = v.flag(),
    },
    Param {
        family: "moe",
        name: "coopvec",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in VK_NV_cooperative_vector MoE expert GEMV over an F16 expert bank, decode and \
              the small-batch path (native_idm_f16_coopvec; requires caps.f16 && \
              caps.coopvec_f16_f32, in_f % 32 == 0 && out_f % 16 == 0, and a 64-byte aligned \
              arena base and per-expert stride; activations are rounded to f16); unvalidated on \
              hardware",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.moe_coopvec),
        set: |t, _, v| t.moe_coopvec = v.flag(),
    },
    Param {
        family: "moe",
        name: "paged_decode_handoff",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "opt-in GPU-resident paged-MoE decode handoff: a small-m paged layer whose unrouted \
              experts are not all resident records a GPU hit-check over the routed ids against \
              the frozen LUT tape window and gates its id-GEMVs through indirect dispatch, \
              skipping the synchronous router-id readback when every routed expert hits; any \
              miss rolls the forward's state back and reruns the synchronous path",
        rule: "false",
        default: |_, _| Value::Bool(false),
        get: |t, _| Value::Bool(t.moe_paged_decode_handoff),
        set: |t, _, v| t.moe_paged_decode_handoff = v.flag(),
    },
    Param {
        family: "moe_mmq",
        name: "bm32_max_avg_rows",
        kind: Kind::Host,
        ty: uint(0, 256),
        axis: Axis::None,
        doc: "max average rows per active expert (rows * n_used / n_expert) selecting the BM=32 \
              batched MoE expert tile over BM=64 (0 disables BM=32)",
        rule: "24",
        default: |_, _| Value::Uint(24),
        get: |t, _| Value::Uint(t.moe_mmq_bm32_max_avg_rows as u64),
        set: |t, _, v| t.moe_mmq_bm32_max_avg_rows = v.usize(),
    },
    Param {
        family: "moe_mmq",
        name: "bm16_max_avg_rows",
        kind: Kind::Host,
        ty: uint(0, 256),
        axis: Axis::None,
        doc: "max average rows per active expert (rows * n_used / n_expert) selecting the 16-row \
              tile (_xp16) over the BM=32/64 tiles on the batched MoE expert GEMMs that carry one \
              (the int8 coopmat Q4_K/Q6_K expert_grid GEMM; 0 disables the 16-row tile)",
        rule: "0",
        default: |_, _| Value::Uint(0),
        get: |t, _| Value::Uint(t.moe_mmq_bm16_max_avg_rows as u64),
        set: |t, _, v| t.moe_mmq_bm16_max_avg_rows = v.usize(),
    },
    Param {
        family: "moe_mmq",
        name: "wide_bn_max_k",
        kind: Kind::Host,
        ty: uint(0, 65536),
        axis: Axis::None,
        doc: "max input width k for the BM=64 batched MoE expert tile to take the wide BN=128 \
              kernel (_xp128) on Q4_K/Q6_K (0 disables BM=64 wide-N)",
        rule: "1024",
        default: |_, _| Value::Uint(1024),
        get: |t, _| Value::Uint(t.moe_mmq_wide_bn_max_k as u64),
        set: |t, _, v| t.moe_mmq_wide_bn_max_k = v.usize(),
    },
    Param {
        family: "moe_mmq",
        name: "wide_bn_small_tile",
        kind: Kind::Variant,
        ty: Ty::Bool,
        axis: Axis::None,
        doc: "whether the BM=32 batched MoE expert tile is eligible for the wide BN=128 kernel \
              (_xp32w) on Q4_K/Q6_K",
        rule: "true",
        default: |_, _| Value::Bool(true),
        get: |t, _| Value::Bool(t.moe_mmq_wide_bn_small_tile),
        set: |t, _, v| t.moe_mmq_wide_bn_small_tile = v.flag(),
    },
];
