//! The [`KNOWN_DEFECTS`](super::KNOWN_DEFECTS) table: one entry per defect observed by plan 23 S7 shadow runs.

use super::{DefectMatch, DeviceScope, KnownDefect};

/// RDNA4 RADV (RX 9060 XT) with the shipped configuration: f16 coopmat and the packed int8 dot.
const RDNA4_RADV: DeviceScope = DeviceScope::Targeted {
    coopmat: Some(true),
    i8_dot: Some(true),
    float_coopmat: None,
    quant_coopmat: None,
    coopmat_fresh_acc: None,
    arch: Some("AmdRdna4"),
    driver: Some("MESA_RADV"),
};

/// RDNA3 RADV with the shipped configuration: f16 coopmat and the packed int8 dot. The scope is
/// every RDNA3 part under Mesa RADV (the RX 7900 XTX, the 780M-class iGPUs, the W7900), each held
/// to these entries' ceilings and stale checks; the numbers are the RX 7900 XTX's. It is not the
/// Raphael iGPU (`AmdRdna2`, no coopmat) or the AMD Windows driver. Nor is it RDNA4 RADV, but only
/// on a current Mesa: `caps.rs`'s `device_architecture` tells RDNA4 from RDNA3 by the
/// `VK_EXT_shader_float8` extension string, so on a Mesa too old to advertise it an RDNA4 card is
/// bucketed `AmdRdna3` and these entries apply to it.
const RDNA3_RADV: DeviceScope = DeviceScope::Targeted {
    coopmat: Some(true),
    i8_dot: Some(true),
    float_coopmat: None,
    quant_coopmat: None,
    coopmat_fresh_acc: None,
    arch: Some("AmdRdna3"),
    driver: Some("MESA_RADV"),
};

/// RDNA4 RADV under the `gpu-float*` configurations, which turn `kernels.vulkan.i8_dot` off, so the
/// run's environment reports it false.
const RDNA4_RADV_FLOAT: DeviceScope = DeviceScope::Targeted {
    coopmat: Some(true),
    i8_dot: Some(false),
    float_coopmat: None,
    quant_coopmat: None,
    coopmat_fresh_acc: None,
    arch: Some("AmdRdna4"),
    driver: Some("MESA_RADV"),
};

/// [`RDNA4_RADV_FLOAT`] with the `radv-rdna4-coopmat-fresh-acc` tuning row overridden off
/// (`gemm.coopmat_fresh_acc=false`): the fresh-accumulator twins are what take a defect of the
/// plain WMMA accumulate inside its bound, so its entry applies, and is staleness-checked, only
/// where the plain accumulate runs. The defect is in the K-quant coopmat GEMMs, which a run with
/// `gemm.quant_coopmat` off does not take, so the entry needs it on as well.
const RDNA4_RADV_FLOAT_NO_FRESH_ACC: DeviceScope = DeviceScope::Targeted {
    coopmat: Some(true),
    i8_dot: Some(false),
    float_coopmat: None,
    quant_coopmat: Some(true),
    coopmat_fresh_acc: Some(false),
    arch: Some("AmdRdna4"),
    driver: Some("MESA_RADV"),
};

/// The AMD Windows proprietary driver's `RunEnv` on the RX 9060 XT (RDNA4), by configuration
/// class: the shipped quantized configs (live f16 coopmat, `i8_dot` on), the float configs (the
/// config turns `i8_dot` off) and the float configs with the coopmat tier off as well. The row
/// `amd-proprietary-rdna4-float-coopmat-off` turns `gemm.float_coopmat` off here by default:
/// [`float_coopmat_on`] marks the entries whose cell ran the float coopmat GEMMs, so they apply
/// only to a run that forces the setting on.
const RDNA4_QUANT: DeviceScope = amd_windows("AmdRdna4", true, true);
const RDNA4_FLOAT: DeviceScope = amd_windows("AmdRdna4", true, false);
const RDNA4_NOCOOPMAT: DeviceScope = amd_windows("AmdRdna4", false, false);
/// The same driver on the Ryzen 5 7600 iGPU (RDNA2), which it gives no cooperative matrices.
/// Its nocoopmat configs run as the float ones do, so they share `RDNA2_FLOAT`.
const RDNA2_QUANT: DeviceScope = amd_windows("AmdRdna2", false, true);
const RDNA2_FLOAT: DeviceScope = amd_windows("AmdRdna2", false, false);
const RDNA2_NOCOOPMAT: DeviceScope = RDNA2_FLOAT;

const fn amd_windows(arch: &'static str, coopmat: bool, i8_dot: bool) -> DeviceScope {
    DeviceScope::Targeted {
        coopmat: Some(coopmat),
        i8_dot: Some(i8_dot),
        float_coopmat: None,
        quant_coopmat: None,
        coopmat_fresh_acc: None,
        arch: Some(arch),
        driver: Some("AMD_PROPRIETARY"),
    }
}

/// `scope` restricted to runs whose resolved `gemm.float_coopmat` is on, for a cell that ran the
/// F16/BF16 cooperative-matrix GEMMs (`gemm_proj`, `native_gemm_warp_f16_sk`): where a row turns
/// the setting off, those Linears take the fma GEMM and the entry stops applying instead of
/// going stale.
const fn float_coopmat_on(scope: DeviceScope) -> DeviceScope {
    match scope {
        DeviceScope::Targeted {
            coopmat,
            i8_dot,
            quant_coopmat,
            coopmat_fresh_acc,
            arch,
            driver,
            ..
        } => DeviceScope::Targeted {
            coopmat,
            i8_dot,
            float_coopmat: Some(true),
            quant_coopmat,
            coopmat_fresh_acc,
            arch,
            driver,
        },
        other => other,
    }
}

/// Current known defects observed by plan 23 S7 shadow runs on `Vulkan0` (AMD Radeon RX 7900 XTX,
/// RADV NAVI31), `Vulkan1` (AMD Ryzen 9 9950X3D iGPU, RADV RAPHAEL_MENDOCINO), the office
/// machine's Intel Xe1 iGPU (Mesa ANV) and NVIDIA MX550 (proprietary driver), and `Vulkan0` on the
/// linux-9060xt machine (AMD Radeon RX 9060 XT, RADV GFX1200), and the AMD Windows proprietary
/// driver's RX 9060 XT (RDNA4) and Ryzen 5 7600 iGPU (RDNA2).
///
/// Every entry is checked for staleness on applicable runs: when a path stops mixing or stops
/// failing, the staleness check fails until the entry is removed.
pub const KNOWN_DEFECTS: &[KnownDefect] = &[
    // ── P1: gemma-3-1b plain 32-block Int8 prefill top-1 disagreement on Raphael iGPU ───────────
    KnownDefect {
        id: "gemma3-1b-gpu-int8-prefill-top1-rdna2",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("AmdRdna2"),
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::Numeric {
            phase: "prefill",
            metric: "top1",
            max_measured: 1.80,
        },
        note: "gemma-3-1b prompt 2 plain 32-block Int8 prefill top-1 miss at pos 156 \
               (widest 1.682 nats over 1.50-nat margin) on RADV Raphael iGPU",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-int8-prefill-top1-rdna2",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("AmdRdna2"),
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::Numeric {
            phase: "prefill",
            metric: "top1",
            max_measured: 1.80,
        },
        note: "gemma-3-1b prompt 2 plain 32-block Int8 ub32 prefill top-1 miss at pos 156 \
               (widest 1.682 nats over 1.50-nat margin) on RADV Raphael iGPU",
    },
    // ── P2: Qwen3-0.6B KV8 decode kl_max slight miss on RDNA3 WMMA coopmat ────────────────────
    KnownDefect {
        id: "qwen3-0.6b-kv-q8-float-decode-kl-rdna3",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-kv-q8-float",
        scope: DeviceScope::Targeted {
            coopmat: Some(true),
            i8_dot: None,
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("AmdRdna3"),
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_max",
            max_measured: 7.0e-3,
        },
        note: "Qwen3-0.6B prompt 0 KV8 decode kl_max 6.0174e-3 vs 5.6855e-3 bound (+5.8%) \
               from unmodelled RDNA3 WMMA f16 prefill accumulate noise flipping q8_0 KV codes",
    },
    // ── P2: EXL3 native Hadamard graph mismatch vs CPU DenseF32 emulation ─────────────────────
    KnownDefect {
        id: "exl3-qwen3-gpu-graph-mismatch",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "exl3-qwen3-0.6b-3.0bpw",
        config: "gpu",
        scope: DeviceScope::Any,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "the CPU built another graph than the GPU ran",
        },
        note: "Vulkan Exl3Weights::Native emits Op::Hadamard + packed trellis ops while \
               CpuBackend::reference_emulating builds Exl3Weights::DenseF32",
    },
    KnownDefect {
        id: "exl3-qwen3-gpu-ub32-graph-mismatch",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "exl3-qwen3-0.6b-3.0bpw",
        config: "gpu-ub32",
        scope: DeviceScope::Any,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "the CPU built another graph than the GPU ran",
        },
        note: "Vulkan Exl3Weights::Native emits Op::Hadamard + packed trellis ops while \
               CpuBackend::reference_emulating builds Exl3Weights::DenseF32",
    },
    // ── The tail conflict, one entry per coopmat device class but RDNA4 RADV, where it is ────
    // stale. Each machine prunes its own class on its next exl3 gate run; see B-HANDOFF.
    KnownDefect {
        id: "exl3-qwen3-gpu-ub32-tail-conflict-rdna3-radv",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "exl3-qwen3-0.6b-3.0bpw",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(true),
            i8_dot: None,
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("AmdRdna3"),
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "prompt 1 (32+2 chunk) hits 1 conflicted op on coopmat devices when the short \
               tail chunk takes a different Linear kernel than the 32-row chunk. Covers RDNA3 \
               under Mesa RADV; confirmed there. Prune this entry and its row in the \
               exl3 tail-conflict scope test in known_defects/tests.rs when this class's \
               exl3 gate run reports it stale",
    },
    KnownDefect {
        id: "exl3-qwen3-gpu-ub32-tail-conflict-rdna3-amd-windows",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "exl3-qwen3-0.6b-3.0bpw",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(true),
            i8_dot: None,
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("AmdRdna3"),
            driver: Some("AMD_PROPRIETARY"),
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "prompt 1 (32+2 chunk) hits 1 conflicted op on coopmat devices when the short \
               tail chunk takes a different Linear kernel than the 32-row chunk. Covers RDNA3 \
               under the AMD Windows driver; unconfirmed there. Prune this entry and its row in \
               the exl3 tail-conflict scope test in known_defects/tests.rs when this class's \
               exl3 gate run reports it stale",
    },
    KnownDefect {
        id: "exl3-qwen3-gpu-ub32-tail-conflict-rdna4-amd-windows",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "exl3-qwen3-0.6b-3.0bpw",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "prompt 1 (32+2 chunk) hits 1 conflicted op on coopmat devices when the short \
               tail chunk takes a different Linear kernel than the 32-row chunk. Covers RDNA4 \
               under the AMD Windows driver; confirmed there. Prune this entry and its row in \
               the exl3 tail-conflict scope test in known_defects/tests.rs when this class's \
               exl3 gate run reports it stale",
    },
    KnownDefect {
        id: "exl3-qwen3-gpu-ub32-tail-conflict-nvidia",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "exl3-qwen3-0.6b-3.0bpw",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(true),
            i8_dot: None,
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "prompt 1 (32+2 chunk) hits 1 conflicted op on coopmat devices when the short \
               tail chunk takes a different Linear kernel than the 32-row chunk. Covers NVIDIA \
               Turing and newer under the proprietary driver; unconfirmed there. Prune this \
               entry and its row in the exl3 tail-conflict scope test in \
               known_defects/tests.rs when this class's exl3 gate run reports it stale",
    },
    KnownDefect {
        id: "exl3-qwen3-gpu-ub32-tail-conflict-amdvlk",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "exl3-qwen3-0.6b-3.0bpw",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(true),
            i8_dot: None,
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("AMD_OPEN_SOURCE"),
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "prompt 1 (32+2 chunk) hits 1 conflicted op on coopmat devices when the short \
               tail chunk takes a different Linear kernel than the 32-row chunk. Covers AMD \
               under AMDVLK; unconfirmed there. Prune this entry and its row in the \
               exl3 tail-conflict scope test in known_defects/tests.rs when this class's \
               exl3 gate run reports it stale",
    },
    KnownDefect {
        id: "exl3-qwen3-gpu-ub32-tail-conflict-nvk",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "exl3-qwen3-0.6b-3.0bpw",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(true),
            i8_dot: None,
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("MESA_NVK"),
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "prompt 1 (32+2 chunk) hits 1 conflicted op on coopmat devices when the short \
               tail chunk takes a different Linear kernel than the 32-row chunk. Covers NVIDIA \
               under Mesa NVK; unconfirmed there. Prune this entry and its row in the exl3 \
               tail-conflict scope test in known_defects/tests.rs when this class's exl3 gate \
               run reports it stale",
    },
    KnownDefect {
        id: "exl3-qwen3-gpu-float-static-graph-mismatch",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "exl3-qwen3-0.6b-3.0bpw",
        config: "gpu-float-static",
        scope: DeviceScope::Any,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "the CPU built another graph than the GPU ran",
        },
        note: "Vulkan Exl3Weights::Native emits Op::Hadamard + packed trellis ops while \
               CpuBackend::reference_emulating builds Exl3Weights::DenseF32",
    },
    // ── P3: Bonsai-1.7B Q1_0 mixed F32 + F16-operand prefill on coopmat devices ───────────────
    KnownDefect {
        id: "bonsai-1.7b-q1_0-gpu-prefill-mixed",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Bonsai-1.7B-Q1_0.gguf",
        config: "gpu",
        scope: DeviceScope::CoopmatOnly,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "Q1_0 prefill mixes native_gemm_q1_0 (F16-operand) with native_q1_0 (F32) on \
               coopmat devices",
    },
    KnownDefect {
        id: "bonsai-1.7b-q1_0-gpu-ub32-prefill-mixed",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Bonsai-1.7B-Q1_0.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::CoopmatOnly,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "Q1_0 ub32 prefill mixes native_gemm_q1_0 (F16-operand) with native_q1_0* (F32) \
               on coopmat devices",
    },
    KnownDefect {
        id: "bonsai-1.7b-q1_0-gpu-float-static-prefill-mixed",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Bonsai-1.7B-Q1_0.gguf",
        config: "gpu-float-static",
        scope: DeviceScope::CoopmatOnly,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "Q1_0 static prefill mixes native_gemm_q1_0 (F16-operand) with native_q1_0 (F32) \
               on coopmat devices",
    },
    // ── P3: shipped Int8 mixed phases on RADV (B-PRECISION-MIXED) ─────────────────────────────
    KnownDefect {
        id: "gemma3-1b-gpu-decode-mixed",
        backlog: "B-PRECISION-MIXED",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: None,
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "gemma-3-1b shipped decode under RADV default tuning mixes F32 GEMVs (Q8_0 / small \
               projections) with Int8/b32 native_mmv_mrow_*",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-decode-mixed",
        backlog: "B-PRECISION-MIXED",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: None,
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "gemma-3-1b shipped ub32 decode under RADV default tuning mixes F32 GEMVs with \
               Int8/b32 native_mmv_mrow_*",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-prefill-mixed-coopmat",
        backlog: "B-PRECISION-MIXED",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: Some(true),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F16-operand", "Int8/b32"],
        },
        note: "gemma-3-1b prompt 0 prefill on RADV coopmat devices mixes F16-operand \
               native_gemm_warp_* with Int8/b32 native_mmv_mrow_q5_0_m16",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-prefill-mixed-coopmat",
        backlog: "B-PRECISION-MIXED",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(true),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F16-operand", "Int8/b32"],
        },
        note: "gemma-3-1b prompt 0 ub32 prefill on RADV coopmat devices mixes F16-operand \
               native_gemm_warp_* with Int8/b32 native_mmv_mrow_q5_0_m16",
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-decode-mixed-radv",
        backlog: "B-PRECISION-MIXED",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: None,
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "Qwen3-0.6B shipped decode under RADV default tuning mixes F32 GEMVs (projections \
               under 2 Mi elements) with Int8/b32 native_mmv_mrow_*",
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-ub32-decode-mixed-radv",
        backlog: "B-PRECISION-MIXED",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: None,
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "Qwen3-0.6B shipped ub32 decode under RADV default tuning mixes F32 GEMVs with \
               Int8/b32 native_mmv_mrow_*",
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-prefill-mixed-coopmat",
        backlog: "B-PRECISION-MIXED",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: Some(true),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F16-operand", "Int8/b32"],
        },
        note: "Qwen3-1.7B prompt 0 prefill on RADV coopmat devices mixes F16-operand \
               native_gemm_warp_* with Int8/b32 native_mmv_mrow_*_m16",
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-ub32-prefill-mixed-coopmat",
        backlog: "B-PRECISION-MIXED",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(true),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F16-operand", "Int8/b32"],
        },
        note: "Qwen3-1.7B prompt 0 ub32 prefill on RADV coopmat devices mixes F16-operand \
               native_gemm_warp_* with Int8/b32 native_mmv_mrow_*_m16",
    },
    // ── P4: ub32 prompt-1 tail-chunk conflicted ops (B-EMULATION-S3B-GAPS) ────────────────────
    KnownDefect {
        id: "qwen3-0.6b-gpu-ub32-tail-conflict-radv",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: None,
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Qwen3-0.6B gpu-ub32 prompt 1 (32+2 chunks) hits conflicted ops on RADV \
               (169 ops on coopmat XTX, 56 ops on Raphael iGPU)",
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-float-ub32-tail-conflict",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: DeviceScope::CoopmatOnly,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Qwen3-0.6B gpu-float-ub32 prompt 1 (32+2 chunks) hits 169 conflicted ops on \
               coopmat devices (32-row coopmat GEMM vs 2-row F32 GEMV)",
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-ub32-tail-conflict",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(true),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: Some("MESA_RADV"),
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Qwen3-1.7B gpu-ub32 prompt 1 (32+2 chunks) hits 169 conflicted ops on RADV coopmat \
               devices",
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-float-ub32-tail-conflict",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: DeviceScope::CoopmatOnly,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Qwen3-1.7B gpu-float-ub32 prompt 1 (32+2 chunks) hits 169 conflicted ops on \
               coopmat devices",
    },
    KnownDefect {
        id: "synthetic-f16-gpu-ub32-tail-conflict",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "synthetic-f16",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(true),
            i8_dot: None,
            float_coopmat: Some(true),
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: None,
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "synthetic-f16 gpu-ub32 prompt 1 (32+2 chunks) hits 13 conflicted ops on coopmat \
               devices whose float GEMMs run on coopmat; RDNA4 under RADV and under AMD Windows \
               run them on the fma GEMM by default (`radv-rdna4-float-coopmat-off`, \
               `amd-proprietary-rdna4-float-coopmat-off`) and do not conflict, so the entry \
               applies there only to a run with gemm.float_coopmat=true forced; \
               on the RX 9060 XT under AMD Windows (2026-12-14), \
               gpu_seam_tolerance_synthetic_f16 passed 9 of 9 cells with the row, and with \
               gemm.float_coopmat=true forced it still matches this entry (prompt 1)",
    },
    // ── B-PLAN23-S7-FINDINGS P3: gemma3-1b Int8 decode mixes F32 + Int8 on Intel Xe1 (ANV) and
    //    NVIDIA MX550 with a signature unlike RADV's (office-infr, 2026-12-12). The Targeted
    //    scope is the driver's Xe1 bucket, so every Xe1 ANV part is held to these ceilings; the
    //    numbers are the RPL-U iGPU's. The MX550 half is the `NvidiaPreTuring` bucket, which is
    //    every NVIDIA part without the cooperative-matrix extension, not just this card.
    KnownDefect {
        id: "gemma3-1b-gpu-int8-decode-mixed-xe1",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("IntelXe1"),
            driver: Some("INTEL_OPEN_SOURCE_MESA"),
        },
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "gemma-3-1b gpu decode on Intel Xe1 ANV mixes F32 native_gemv_kq_warp_q4k/q6k with \
               Int8/b32 native_mmv_mrow_q5_0_o4_m4/q8_0_o4_m4 on all 3 prompts",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-int8-decode-kl-max-xe1",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("IntelXe1"),
            driver: Some("INTEL_OPEN_SOURCE_MESA"),
        },
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_max",
            max_measured: 6.8e-2,
        },
        note: "gemma-3-1b gpu prompt 1 decode kl_max 6.3592e-2 over the 1.7367e-2 shadow bound on \
               Intel Xe1 ANV",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-int8-decode-kl-mean-xe1",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("IntelXe1"),
            driver: Some("INTEL_OPEN_SOURCE_MESA"),
        },
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_mean",
            max_measured: 1.02e-2,
        },
        note:
            "gemma-3-1b gpu prompt 1 decode kl_mean 9.6546e-3 over the 3.7666e-3 shadow bound on \
               Intel Xe1 ANV",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-int8-decode-mixed-xe1",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("IntelXe1"),
            driver: Some("INTEL_OPEN_SOURCE_MESA"),
        },
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "gemma-3-1b gpu-ub32 decode on Intel Xe1 ANV mixes F32 native_gemv_kq_warp_q4k/q6k \
               with Int8/b32 native_mmv_mrow_q5_0_o4_m4/q8_0_o4_m4 on all 3 prompts",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-int8-decode-kl-max-xe1",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("IntelXe1"),
            driver: Some("INTEL_OPEN_SOURCE_MESA"),
        },
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_max",
            max_measured: 6.8e-2,
        },
        note:
            "gemma-3-1b gpu-ub32 prompt 1 decode kl_max 6.3592e-2 over the 1.7367e-2 shadow bound \
               on Intel Xe1 ANV",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-int8-decode-kl-mean-xe1",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("IntelXe1"),
            driver: Some("INTEL_OPEN_SOURCE_MESA"),
        },
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_mean",
            max_measured: 1.02e-2,
        },
        note: "gemma-3-1b gpu-ub32 prompt 1 decode kl_mean 9.6546e-3 over the 3.7666e-3 shadow \
               bound on Intel Xe1 ANV",
    },
    // ── B-PLAN23-S7-FINDINGS P3: the same mixing on the NVIDIA MX550, whose first/prefill cells
    //    also miss (office-infr, 2026-12-12) ───────────────────────────────────────────────────
    KnownDefect {
        id: "gemma3-1b-gpu-int8-decode-mixed-mx550",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "gemma-3-1b gpu decode on NVIDIA MX550 mixes F32 native_gemv_kq_warp_q4k/q6k with \
               Int8/b32 native_mmv_mrow_q5_0_o4_m4/q8_0_o4_m4 on all 3 prompts",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-int8-decode-kl-max-mx550",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_max",
            max_measured: 1.6e-2,
        },
        note: "gemma-3-1b gpu prompt 0 decode kl_max 1.5125e-2 over the 1.0e-2 shadow bound on \
               NVIDIA MX550",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-int8-first-kl-max-mx550",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_max",
            max_measured: 9.3e-1,
        },
        note: "gemma-3-1b gpu prompt 2 first kl_max 8.7616e-1 at pos 0 over the 7.1135e-1 shadow \
               bound on NVIDIA MX550",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-int8-first-kl-mean-mx550",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 6.6e-1,
        },
        note: "gemma-3-1b gpu prompt 2 first kl_mean 6.2322e-1 over the 4.8146e-1 shadow bound on \
               NVIDIA MX550",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-int8-first-top1-mx550",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "top1",
            max_measured: 1.7,
        },
        note: "gemma-3-1b gpu prompt 2 first top-1 miss at pos 0, widest 1.586 nats over the \
               1.50-nat near-tie margin, on NVIDIA MX550",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-int8-prefill-top1-mx550",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::Numeric {
            phase: "prefill",
            metric: "top1",
            max_measured: 1.8,
        },
        note: "gemma-3-1b gpu prompt 2 prefill top-1 miss at pos 156, widest 1.682 nats over the \
               1.50-nat near-tie margin, on NVIDIA MX550",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-int8-decode-mixed-mx550",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "gemma-3-1b gpu-ub32 decode on NVIDIA MX550 mixes F32 native_gemv_kq_warp_q4k/q6k \
               with Int8/b32 native_mmv_mrow_q5_0_o4_m4/q8_0_o4_m4 on all 3 prompts",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-int8-decode-kl-max-mx550",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_max",
            max_measured: 1.6e-2,
        },
        note: "gemma-3-1b gpu-ub32 prompt 0 decode kl_max 1.5125e-2 over the 1.0e-2 shadow bound \
               on NVIDIA MX550",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-int8-first-kl-max-mx550",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_max",
            max_measured: 9.3e-1,
        },
        note: "gemma-3-1b gpu-ub32 prompt 2 first kl_max 8.7616e-1 at pos 0 over the 7.1135e-1 \
               shadow bound on NVIDIA MX550",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-int8-first-kl-mean-mx550",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 6.6e-1,
        },
        note: "gemma-3-1b gpu-ub32 prompt 2 first kl_mean 6.2322e-1 over the 4.8146e-1 shadow \
               bound on NVIDIA MX550",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-int8-first-top1-mx550",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "top1",
            max_measured: 1.7,
        },
        note: "gemma-3-1b gpu-ub32 prompt 2 first top-1 miss at pos 0, widest 1.586 nats over the \
               1.50-nat near-tie margin, on NVIDIA MX550",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-int8-prefill-top1-mx550",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: DeviceScope::Targeted {
            coopmat: Some(false),
            i8_dot: Some(true),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY"),
        },
        matcher: DefectMatch::Numeric {
            phase: "prefill",
            metric: "top1",
            max_measured: 1.8,
        },
        note: "gemma-3-1b gpu-ub32 prompt 2 prefill top-1 miss at pos 156, widest 1.682 nats over \
               the 1.50-nat near-tie margin, on NVIDIA MX550",
    },
    // ── B-PLAN23-S7-FINDINGS: the RX 9060 XT (RDNA4 RADV, Mesa 26.3.1) cells, linux-9060xt run of
    //    2026-12-12. ERNIE, LFM3 and Qwen3.5 have never run on another device, so their entries are
    //    scoped here and widen only once other devices' runs show the same cells.
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-decode-mixed-rdna4",
        backlog: "B-PRECISION-MIXED",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_RADV,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu decode on RDNA4 RADV mixes F32 native_q4k_rm2_reg* (the \
               radv-rdna4-q4k-decode-float tuning row sets mmv_mw.decode_int8@q4_k=false) with \
               Int8/b32 Q6_K GEMVs (native_mmv_mrow_q6k_m4_res/o4_m4). Some Q6_K decode \
               (native_q6k) is F32. Other devices unverified: this model has never been run on \
               another device.",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-ub32-decode-mixed-rdna4",
        backlog: "B-PRECISION-MIXED",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu-ub32 decode on RDNA4 RADV mixes F32 native_q4k_rm2_reg* \
               (the radv-rdna4-q4k-decode-float tuning row sets mmv_mw.decode_int8@q4_k=false) \
               with Int8/b32 Q6_K GEMVs (native_mmv_mrow_q6k_m4_res/o4_m4). Some Q6_K decode \
               (native_q6k) is F32. Other devices unverified: this model has never been run on \
               another device.",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-ub32-tail-conflict-rdna4",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu-ub32 prompt 1 (32+4 chunks) hits 109 conflicted ops on \
               RDNA4 RADV when the short tail chunk takes a different Linear kernel than the \
               32-row chunk. Other devices unverified: this model has never been run on another \
               device.",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-decode-kl-max-rdna3",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA3_RADV,
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_max",
            max_measured: 2.80e-2,
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu prompt 0 decode kl_max 2.6301e-2 at pos 36 over the \
               1.6860e-2 shadow bound on RDNA3 RADV (RX 7900 XTX): GPU against f32 is 1.0125e-2, \
               emulated against f32 6.7440e-3. Int8 decode is chaotic under summation order: the \
               emulated reference's spread across the six SumOrders reaches 4.8e-2 (Blocked32 \
               against Forward), against at most 6.6e-6 for Float. No kernel bug (the int8_mmv \
               case passes at 0.0892 of its bound). Prune this entry once the Int8 order floor \
               (B-INT8-ORDER-FLOOR) lands and an XTX run reports it stale; if that work \
               concludes \"no floor\" the entry stays, as the record of int8 decode chaos on \
               RDNA3 RADV, until a kernel or emulation change removes the overrun",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-ub32-decode-kl-max-rdna3",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA3_RADV,
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_max",
            max_measured: 2.80e-2,
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu-ub32 prompt 0 decode kl_max 2.6301e-2 at pos 36 over the \
               1.6860e-2 shadow bound on RDNA3 RADV (RX 7900 XTX): GPU against f32 is 1.0125e-2, \
               emulated against f32 6.7440e-3. Int8 decode is chaotic under summation order: the \
               emulated reference's spread across the six SumOrders reaches 4.8e-2 (Blocked32 \
               against Forward), against at most 6.6e-6 for Float. No kernel bug (the int8_mmv \
               case passes at 0.0892 of its bound). Prune this entry once the Int8 order floor \
               (B-INT8-ORDER-FLOOR) lands and an XTX run reports it stale; if that work \
               concludes \"no floor\" the entry stays, as the record of int8 decode chaos on \
               RDNA3 RADV, until a kernel or emulation change removes the overrun",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-decode-mixed-rdna3",
        backlog: "B-PRECISION-MIXED",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA3_RADV,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu decode on RDNA3 RADV (RX 7900 XTX) mixes F32 \
               native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* (prompts \
               0, 1, 2). Prune once B-PRECISION-MIXED settles the mixed-phase policy and an XTX \
               run reports it stale",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-ub32-decode-mixed-rdna3",
        backlog: "B-PRECISION-MIXED",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA3_RADV,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu-ub32 decode on RDNA3 RADV (RX 7900 XTX) mixes F32 \
               native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* (prompts \
               0, 2). Prune once B-PRECISION-MIXED settles the mixed-phase policy and an XTX \
               run reports it stale",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-ub32-tail-conflict-rdna3",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA3_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu-ub32 prompt 1 (32+4 chunks) hits 109 conflicted ops on \
               RDNA3 RADV (RX 7900 XTX), the same count as RDNA4 RADV, when the short tail chunk \
               takes a different Linear kernel than the 32-row chunk",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-prefill-mixed-3way-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_RADV,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand", "Int8/b32"],
        },
        note: "LFM3-1.7B Q4_K_M gpu prompt 0 prefill on RDNA4 RADV mixes F32 native_q4k with \
               F16-operand native_gemm_warp_q4k/q6k_* coopmat GEMMs and Int8/b32 \
               native_mmv_mrow_q4k_m16 and native_mmv_mrow_q6k_m16. Other devices unverified: \
               this model has never been run on another device.",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-prefill-mixed-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_RADV,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B Q4_K_M gpu prefill (prompts 1 and 2) on RDNA4 RADV mixes F32 native_q4k \
               with F16-operand native_gemm_warp_q4k/q6k_* coopmat GEMMs. Other devices \
               unverified: this model has never been run on another device.",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-decode-mixed-rdna4",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_RADV,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "LFM3-1.7B Q4_K_M gpu decode on RDNA4 RADV mixes F32 native_q4k_rm2_reg* (the \
               radv-rdna4-q4k-decode-float tuning row sets mmv_mw.decode_int8@q4_k=false) with \
               Int8/b32 Q6_K GEMVs (native_mmv_mrow_q6k_m4). Some Q6_K decode (native_q6k) is \
               F32. Other devices unverified: this model has never been run on another device.",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-ub32-prefill-mixed-3way-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand", "Int8/b32"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-ub32 prompt 0 prefill on RDNA4 RADV mixes F32 native_q4k with \
               F16-operand native_gemm_warp_q4k/q6k_* coopmat GEMMs and Int8/b32 \
               native_mmv_mrow_q4k_m16 and native_mmv_mrow_q6k_m16. Other devices unverified: \
               this model has never been run on another device.",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-ub32-prefill-mixed-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-ub32 prefill (prompt 2 only; prompt 1 is refused) on RDNA4 \
               RADV mixes F32 native_q4k with F16-operand native_gemm_warp_q4k/q6k_* coopmat \
               GEMMs. Other devices unverified: this model has never been run on another device.",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-ub32-decode-mixed-rdna4",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-ub32 decode on RDNA4 RADV mixes F32 native_q4k_rm2_reg* (the \
               radv-rdna4-q4k-decode-float tuning row sets mmv_mw.decode_int8@q4_k=false) with \
               Int8/b32 Q6_K GEMVs (native_mmv_mrow_q6k_m4). Some Q6_K decode (native_q6k) is \
               F32. Other devices unverified: this model has never been run on another device.",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-ub32-tail-conflict-rdna4",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "LFM3-1.7B Q4_K_M gpu-ub32 prompt 1 (32+3 chunks) hits 119 conflicted ops on RDNA4 \
               RADV. Other devices unverified: this model has never been run on another device.",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-first-kl-mean-rdna4-nofa",
        backlog: "B-LFM3-F16-COOPMAT-PREFILL-FIRST",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float",
        scope: RDNA4_RADV_FLOAT_NO_FRESH_ACC,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.0e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float prompt 0 first kl_mean 2.8232e-5 over the 2.0000e-5 \
               shadow bound (emulated offset 4.5143e-6) on RDNA4 RADV, measured on fa312854's \
               default arm: F16-operand coopmat prefill sits farther from the reference than the \
               emulation predicts, cause not investigated. Applies only with the \
               radv-rdna4-coopmat-fresh-acc tuning row overridden off \
               (gemm.coopmat_fresh_acc=false) and gemm.quant_coopmat on; under the row the cell \
               measures 3.1913e-6 and passes. Other devices unverified: this model has never \
               been run on another device.",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-prefill-mixed-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-float prefill on RDNA4 RADV mixes F32 native_q4k with \
               F16-operand native_gemm_warp_q4k/q6k_* coopmat GEMMs on all 3 prompts. Other \
               devices unverified: this model has never been run on another device.",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-ub32-first-kl-mean-rdna4-nofa",
        backlog: "B-LFM3-F16-COOPMAT-PREFILL-FIRST",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_RADV_FLOAT_NO_FRESH_ACC,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.0e-5,
        },
        note:
            "LFM3-1.7B Q4_K_M gpu-float-ub32 prompt 0 first kl_mean 2.8232e-5 over the 2.0000e-5 \
               shadow bound (emulated offset 4.5143e-6) on RDNA4 RADV, measured on fa312854's \
               default arm: F16-operand coopmat prefill sits farther from the reference than the \
               emulation predicts, cause not investigated. Applies only with the \
               radv-rdna4-coopmat-fresh-acc tuning row overridden off \
               (gemm.coopmat_fresh_acc=false) and gemm.quant_coopmat on; under the row the cell \
               measures 3.1913e-6 and passes. Other devices unverified: this model has never \
               been run on another device.",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-ub32-prefill-mixed-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-float-ub32 prefill on RDNA4 RADV mixes F32 native_q4k with \
               F16-operand native_gemm_warp_q4k/q6k_* coopmat GEMMs on all 3 prompts. Other \
               devices unverified: this model has never been run on another device.",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-static-first-kl-mean-rdna4-nofa",
        backlog: "B-LFM3-F16-COOPMAT-PREFILL-FIRST",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-static",
        scope: RDNA4_RADV_FLOAT_NO_FRESH_ACC,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.0e-5,
        },
        note:
            "LFM3-1.7B Q4_K_M gpu-float-static prompt 0 first kl_mean 2.8232e-5 over the 2.0000e-5 \
               shadow bound (emulated offset 4.5143e-6) on RDNA4 RADV, measured on fa312854's \
               default arm: F16-operand coopmat prefill sits farther from the reference than the \
               emulation predicts, cause not investigated. Applies only with the \
               radv-rdna4-coopmat-fresh-acc tuning row overridden off \
               (gemm.coopmat_fresh_acc=false) and gemm.quant_coopmat on; under the row the cell \
               measures 3.1913e-6 and passes. Other devices unverified: this model has never \
               been run on another device.",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-static-prefill-mixed-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-static",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-float-static prefill on RDNA4 RADV mixes F32 native_q4k with \
               F16-operand native_gemm_warp_q4k/q6k_* coopmat GEMMs on all 3 prompts. Other \
               devices unverified: this model has never been run on another device.",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu is refused on RDNA4 RADV: the emulated GPU run filed no \
               Linear at Prefill op 2, the CPU built another graph than the GPU ran \
               (graph-shape parity gap like EXL3's). windows-9060xt's AMD Windows sweeps (the \
               RX 9060 XT and the Ryzen 7600 iGPU) hit the same refusal, so it is likely \
               device-independent, pending the orchestrator's cross-check on Linux RADV (XTX, \
               Raphael iGPU).",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-ub32-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu-ub32 is refused on RDNA4 RADV: the emulated GPU run filed no \
               Linear at Prefill op 2, the CPU built another graph than the GPU ran \
               (graph-shape parity gap like EXL3's). windows-9060xt's AMD Windows sweeps (the \
               RX 9060 XT and the Ryzen 7600 iGPU) hit the same refusal, so it is likely \
               device-independent, pending the orchestrator's cross-check on Linux RADV (XTX, \
               Raphael iGPU).",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-float-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu-float is refused on RDNA4 RADV: the emulated GPU run filed no \
               Linear at Prefill op 2, the CPU built another graph than the GPU ran \
               (graph-shape parity gap like EXL3's). windows-9060xt's AMD Windows sweeps (the \
               RX 9060 XT and the Ryzen 7600 iGPU) hit the same refusal, so it is likely \
               device-independent, pending the orchestrator's cross-check on Linux RADV (XTX, \
               Raphael iGPU).",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-float-ub32-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu-float-ub32 is refused on RDNA4 RADV: the emulated GPU run \
               filed no Linear at Prefill op 2, the CPU built another graph than the GPU ran \
               (graph-shape parity gap like EXL3's). windows-9060xt's AMD Windows sweeps (the \
               RX 9060 XT and the Ryzen 7600 iGPU) hit the same refusal, so it is likely \
               device-independent, pending the orchestrator's cross-check on Linux RADV (XTX, \
               Raphael iGPU).",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-float-static-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float-static",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu-float-static is refused on RDNA4 RADV: the emulated GPU run \
               filed no Linear at Prefill op 2, the CPU built another graph than the GPU ran \
               (graph-shape parity gap like EXL3's). windows-9060xt's AMD Windows sweeps (the \
               RX 9060 XT and the Ryzen 7600 iGPU) hit the same refusal, so it is likely \
               device-independent, pending the orchestrator's cross-check on Linux RADV (XTX, \
               Raphael iGPU).",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-ub32-tail-conflict-rdna4",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Qwen3.5-0.8B gpu-ub32 prompt 1 hits 127 conflicted ops on RDNA4 RADV when the \
               short tail chunk takes a different Linear kernel than the 32-row chunk. Other \
               devices unverified: this model has never been run on another device.",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-float-ub32-tail-conflict-rdna4",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Qwen3.5-0.8B gpu-float-ub32 prompt 1 hits 127 conflicted ops on RDNA4 RADV when \
               the short tail chunk takes a different Linear kernel than the 32-row chunk. Other \
               devices unverified: this model has never been run on another device.",
    },
    // ── Bonsai-2 2B: the graph-shape parity gap (B-MX550-BONSAI2-UB32-DECODE) and the ub32 ────
    // tail conflict, per model and configuration on RDNA4 RADV (B-PLAN23-S7-FINDINGS).
    KnownDefect {
        id: "bonsai2-2b-q2_0-gpu-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-Q2_0.gguf",
        config: "gpu",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B Q2_0 gpu is refused on RDNA4 RADV (all 3 prompts): the \
               emulated GPU run filed no Linear at Prefill op 4, the CPU built another graph \
               than the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true (except the TP \
               wrapper) and emits Op::GatedRmsNorm; the CPU sets it false and emits Op::QkNorm + \
               Op::GatedAct, so the mismatch is device-independent. B-MX550-BONSAI2-UB32-DECODE \
               records the same op-4 refusal for the Q2_0 gate on the MX550.",
    },
    KnownDefect {
        id: "bonsai2-2b-q2_0-gpu-ub32-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-Q2_0.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B Q2_0 gpu-ub32 is refused on RDNA4 RADV (prompts 0 and 2): the \
               emulated GPU run filed no Linear at Prefill op 4, the CPU built another graph than \
               the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true (except the TP wrapper) \
               and emits Op::GatedRmsNorm; the CPU sets it false and emits Op::QkNorm + \
               Op::GatedAct, so the mismatch is device-independent. B-MX550-BONSAI2-UB32-DECODE \
               records the same op-4 refusal for the Q2_0 gate on the MX550.",
    },
    KnownDefect {
        id: "bonsai2-2b-q2_0-gpu-ub32-tail-conflict-rdna4",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Ternary-Bonsai-2-2B-Q2_0.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Ternary-Bonsai-2 2B Q2_0 gpu-ub32 prompt 1 hits 127 conflicted ops on RDNA4 RADV, \
               in the tail-conflict class (B-EMULATION-S3B-GAPS); the cause was not investigated \
               for this model. Other devices unverified: the office-infr sweep's ub32 conflicted \
               tails are not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-q2_0-gpu-float-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-Q2_0.gguf",
        config: "gpu-float",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B Q2_0 gpu-float is refused on RDNA4 RADV (all 3 prompts): the \
               emulated GPU run filed no Linear at Prefill op 4, the CPU built another graph than \
               the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true (except the TP wrapper) \
               and emits Op::GatedRmsNorm; the CPU sets it false and emits Op::QkNorm + \
               Op::GatedAct, so the mismatch is device-independent. B-MX550-BONSAI2-UB32-DECODE \
               records the same op-4 refusal for the Q2_0 gate on the MX550.",
    },
    KnownDefect {
        id: "bonsai2-2b-q2_0-gpu-float-ub32-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-Q2_0.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B Q2_0 gpu-float-ub32 is refused on RDNA4 RADV (prompts 0 and \
               2): the emulated GPU run filed no Linear at Prefill op 4, the CPU built another \
               graph than the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true (except the \
               TP wrapper) and emits Op::GatedRmsNorm; the CPU sets it false and emits \
               Op::QkNorm + Op::GatedAct, so the mismatch is device-independent. \
               B-MX550-BONSAI2-UB32-DECODE records the same op-4 refusal for the Q2_0 gate on \
               the MX550.",
    },
    KnownDefect {
        id: "bonsai2-2b-q2_0-gpu-float-ub32-tail-conflict-rdna4",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Ternary-Bonsai-2-2B-Q2_0.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Ternary-Bonsai-2 2B Q2_0 gpu-float-ub32 prompt 1 hits 127 conflicted ops on RDNA4 \
               RADV, in the tail-conflict class (B-EMULATION-S3B-GAPS); the cause was not \
               investigated for this model. Other devices unverified: the office-infr sweep's ub32 \
               conflicted tails are not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-q2_0-gpu-float-static-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-Q2_0.gguf",
        config: "gpu-float-static",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B Q2_0 gpu-float-static is refused on RDNA4 RADV (all 3 \
               prompts): the emulated GPU run filed no Linear at Prefill op 4, the CPU built \
               another graph than the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true \
               (except the TP wrapper) and emits Op::GatedRmsNorm; the CPU sets it false and \
               emits Op::QkNorm + Op::GatedAct, so the mismatch is device-independent. \
               B-MX550-BONSAI2-UB32-DECODE records the same op-4 refusal for the Q2_0 gate on \
               the MX550.",
    },
    KnownDefect {
        id: "bonsai2-2b-q2_0-gpu-kv-q8-float-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-Q2_0.gguf",
        config: "gpu-kv-q8-float",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B Q2_0 gpu-kv-q8-float is refused on RDNA4 RADV (all 3 prompts): \
               the emulated GPU run filed no Linear at Prefill op 4, the CPU built another graph \
               than the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true (except the TP \
               wrapper) and emits Op::GatedRmsNorm; the CPU sets it false and emits Op::QkNorm + \
               Op::GatedAct, so the mismatch is device-independent. B-MX550-BONSAI2-UB32-DECODE \
               records the same op-4 refusal for the Q2_0 gate on the MX550.",
    },
    KnownDefect {
        id: "bonsai2-2b-pq2_0-gpu-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        config: "gpu",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B PQ2_0 gpu is refused on RDNA4 RADV (all 3 prompts): the \
               emulated GPU run filed no Linear at Prefill op 4, the CPU built another graph than \
               the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true (except the TP wrapper) \
               and emits Op::GatedRmsNorm; the CPU sets it false and emits Op::QkNorm + \
               Op::GatedAct, so the mismatch is device-independent. The office-infr sweep \
               (B-PLAN23-S7-FINDINGS) counts the same GraphShape/gated_rmsnorm mismatch on Xe1 and \
               the MX550, not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-pq2_0-gpu-ub32-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B PQ2_0 gpu-ub32 is refused on RDNA4 RADV (prompts 0 and 2): the \
               emulated GPU run filed no Linear at Prefill op 4, the CPU built another graph than \
               the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true (except the TP wrapper) \
               and emits Op::GatedRmsNorm; the CPU sets it false and emits Op::QkNorm + \
               Op::GatedAct, so the mismatch is device-independent. The office-infr sweep \
               (B-PLAN23-S7-FINDINGS) counts the same GraphShape/gated_rmsnorm mismatch on Xe1 and \
               the MX550, not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-pq2_0-gpu-ub32-tail-conflict-rdna4",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Ternary-Bonsai-2 2B PQ2_0 gpu-ub32 prompt 1 hits 127 conflicted ops on RDNA4 RADV, \
               in the tail-conflict class (B-EMULATION-S3B-GAPS); the cause was not investigated \
               for this model. Other devices unverified: the office-infr sweep's ub32 conflicted \
               tails are not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-pq2_0-gpu-float-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        config: "gpu-float",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B PQ2_0 gpu-float is refused on RDNA4 RADV (all 3 prompts): the \
               emulated GPU run filed no Linear at Prefill op 4, the CPU built another graph than \
               the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true (except the TP wrapper) \
               and emits Op::GatedRmsNorm; the CPU sets it false and emits Op::QkNorm + \
               Op::GatedAct, so the mismatch is device-independent. The office-infr sweep \
               (B-PLAN23-S7-FINDINGS) counts the same GraphShape/gated_rmsnorm mismatch on Xe1 and \
               the MX550, not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-pq2_0-gpu-float-ub32-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B PQ2_0 gpu-float-ub32 is refused on RDNA4 RADV (prompts 0 and \
               2): the emulated GPU run filed no Linear at Prefill op 4, the CPU built another \
               graph than the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true (except the TP \
               wrapper) and emits Op::GatedRmsNorm; the CPU sets it false and emits Op::QkNorm + \
               Op::GatedAct, so the mismatch is device-independent. The office-infr sweep \
               (B-PLAN23-S7-FINDINGS) counts the same GraphShape/gated_rmsnorm mismatch on Xe1 and \
               the MX550, not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-pq2_0-gpu-float-ub32-tail-conflict-rdna4",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Ternary-Bonsai-2 2B PQ2_0 gpu-float-ub32 prompt 1 hits 127 conflicted ops on RDNA4 \
               RADV, in the tail-conflict class (B-EMULATION-S3B-GAPS); the cause was not \
               investigated for this model. Other devices unverified: the office-infr sweep's ub32 \
               conflicted tails are not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-pq2_0-gpu-float-static-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        config: "gpu-float-static",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B PQ2_0 gpu-float-static is refused on RDNA4 RADV (all 3 \
               prompts): the emulated GPU run filed no Linear at Prefill op 4, the CPU built \
               another graph than the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true \
               (except the TP wrapper) and emits Op::GatedRmsNorm; the CPU sets it false and emits \
               Op::QkNorm + Op::GatedAct, so the mismatch is device-independent. The office-infr \
               sweep (B-PLAN23-S7-FINDINGS) counts the same GraphShape/gated_rmsnorm mismatch on \
               Xe1 and the MX550, not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-pq2_0-gpu-kv-q8-float-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-PQ2_0.gguf",
        config: "gpu-kv-q8-float",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B PQ2_0 gpu-kv-q8-float is refused on RDNA4 RADV (all 3 \
               prompts): the emulated GPU run filed no Linear at Prefill op 4, the CPU built \
               another graph than the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true \
               (except the TP wrapper) and emits Op::GatedRmsNorm; the CPU sets it false and \
               emits Op::QkNorm + Op::GatedAct, so the mismatch is device-independent. The \
               office-infr sweep (B-PLAN23-S7-FINDINGS) counts the same GraphShape/gated_rmsnorm \
               mismatch on Xe1 and the MX550, not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-ptq1_0-gpu-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-PTQ1_0.gguf",
        config: "gpu",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B PTQ1_0 gpu is refused on RDNA4 RADV (all 3 prompts): the \
               emulated GPU run filed no Linear at Prefill op 4, the CPU built another graph than \
               the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true (except the TP wrapper) \
               and emits Op::GatedRmsNorm; the CPU sets it false and emits Op::QkNorm + \
               Op::GatedAct, so the mismatch is device-independent. The office-infr sweep \
               (B-PLAN23-S7-FINDINGS) counts the same GraphShape/gated_rmsnorm mismatch on Xe1 and \
               the MX550, not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-ptq1_0-gpu-ub32-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-PTQ1_0.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B PTQ1_0 gpu-ub32 is refused on RDNA4 RADV (prompts 0 and 2): \
               the emulated GPU run filed no Linear at Prefill op 4, the CPU built another graph \
               than the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true (except the TP \
               wrapper) and emits Op::GatedRmsNorm; the CPU sets it false and emits Op::QkNorm + \
               Op::GatedAct, so the mismatch is device-independent. The office-infr sweep \
               (B-PLAN23-S7-FINDINGS) counts the same GraphShape/gated_rmsnorm mismatch on Xe1 \
               and the MX550, not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-ptq1_0-gpu-ub32-tail-conflict-rdna4",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Ternary-Bonsai-2-2B-PTQ1_0.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Ternary-Bonsai-2 2B PTQ1_0 gpu-ub32 prompt 1 hits 127 conflicted ops on RDNA4 \
               RADV, in the tail-conflict class (B-EMULATION-S3B-GAPS); the cause was not \
               investigated for this model. Other devices unverified: the office-infr sweep's \
               ub32 conflicted tails are not broken down by model.",
    },
    KnownDefect {
        id: "bonsai2-2b-ptq1_0-gpu-float-static-graph-mismatch-rdna4",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Ternary-Bonsai-2-2B-PTQ1_0.gguf",
        config: "gpu-float-static",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op 4 ",
        },
        note: "Ternary-Bonsai-2 2B PTQ1_0 gpu-float-static is refused on RDNA4 RADV (all 3 \
               prompts): the emulated GPU run filed no Linear at Prefill op 4, the CPU built \
               another graph than the GPU ran. Vulkan sets Capabilities::gated_rmsnorm true \
               (except the TP wrapper) and emits Op::GatedRmsNorm; the CPU sets it false and emits \
               Op::QkNorm + Op::GatedAct, so the mismatch is device-independent. The office-infr \
               sweep (B-PLAN23-S7-FINDINGS) counts the same GraphShape/gated_rmsnorm mismatch on \
               Xe1 and the MX550, not broken down by model.",
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-decode-mixed-rdna4",
        backlog: "B-PRECISION-MIXED",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_RADV,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "Qwen3-1.7B gpu decode on RDNA4 RADV mixes F32 native_q4k_rm2_reg* (the \
               radv-rdna4-q4k-decode-float tuning row sets mmv_mw.decode_int8@q4_k=false) with \
               Int8/b32 Q6_K GEMVs (native_mmv_mrow_q6k_m4(_res)).",
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-ub32-decode-mixed-rdna4",
        backlog: "B-PRECISION-MIXED",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_RADV,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "Qwen3-1.7B gpu-ub32 decode on RDNA4 RADV mixes F32 native_q4k_rm2_reg* (the \
               radv-rdna4-q4k-decode-float tuning row sets mmv_mw.decode_int8@q4_k=false) with \
               Int8/b32 Q6_K GEMVs (native_mmv_mrow_q6k_m4(_res)).",
    },
    // ── B-PLAN23-S7-FINDINGS: the AMD Windows proprietary driver (`AMD_PROPRIETARY`) on the
    //    RX 9060 XT (RDNA4), from the shadow sweep of windows-9060xt-infr, 2026-12-12. The scope
    //    follows the run's capabilities per configuration: the float configs turn
    //    `kernels.vulkan.i8_dot` off, and the nocoopmat ones the coopmat tier as well. The
    //    `qwen35-0.8b` graph-mismatch refusals and `ub32` conflicts are matched too, following
    //    the RX 9060 XT RADV entries above. The scope is the driver's `AmdRdna4` bucket, so every
    //    RDNA4 part under this driver is held to these ceilings, not just the 9060 XT; the
    //    numbers are the 9060 XT's.
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-decode-kl-max-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_max",
            max_measured: 3.35e-2,
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu prompt 0 decode kl_max 3.1501e-2 at pos 36 over the \
               1.6860e-2 shadow bound, on AMD Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-decode-mixed-f32-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu decode on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* (prompts 0, \
               1, 2)",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-ub32-decode-kl-max-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_max",
            max_measured: 3.35e-2,
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu-ub32 prompt 0 decode kl_max 3.1501e-2 at pos 36 over \
               the 1.6860e-2 shadow bound, on AMD Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-ub32-decode-mixed-f32-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu-ub32 decode on AMD Windows RDNA4 (RX 9060 XT) mixes \
               F32 native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* \
               (prompts 0, 2)",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-ub32-tail-conflict-rdna4-win",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu-ub32 prompt 1 (32+2 chunks) hits 109 conflicted ops \
               on AMD Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-prefill-mixed-f16-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F16-operand", "Int8/b32"],
        },
        note: "gemma-3-1b gpu prefill on AMD Windows RDNA4 (RX 9060 XT) mixes F16-operand \
               native_gemm_warp_* with Int8/b32 native_mmv_mrow_*_m16 (prompt 0)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-decode-mixed-f32-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "gemma-3-1b gpu decode on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               native_q4k_rm2_reg/native_q5_0/native_q8_0 GEMVs with Int8/b32 \
               native_mmv_mrow_* (prompts 0, 1, 2)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-prefill-mixed-f16-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F16-operand", "Int8/b32"],
        },
        note: "gemma-3-1b gpu-ub32 prefill on AMD Windows RDNA4 (RX 9060 XT) mixes F16-operand \
               native_gemm_warp_* with Int8/b32 native_mmv_mrow_*_m16 (prompt 0)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-decode-mixed-f32-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "gemma-3-1b gpu-ub32 decode on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               native_q4k_rm2_reg/native_q5_0/native_q8_0 GEMVs with Int8/b32 \
               native_mmv_mrow_* (prompts 0, 1, 2)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-float-ub32-decode-kl-max-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_max",
            max_measured: 2.58e-4,
        },
        note: "gemma-3-1b gpu-float-ub32 prompt 2 decode kl_max 2.4197e-4 at pos 179 over the \
               2.1558e-4 shadow bound, on AMD Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-float-nocoopmat-ub32-prefill-kl-max-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-float-nocoopmat-ub32",
        scope: RDNA4_NOCOOPMAT,
        matcher: DefectMatch::Numeric {
            phase: "prefill",
            metric: "kl_max",
            max_measured: 1.44e-4,
        },
        note: "gemma-3-1b gpu-float-nocoopmat-ub32 prompt 2 prefill kl_max 1.3496e-4 at pos \
               115 over the 6.3913e-5 shadow bound, on AMD Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-prefill-mixed-f32-f16-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand", "Int8/b32"],
        },
        note: "LFM3-1.7B Q4_K_M gpu prefill on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               native_q4k with F16-operand native_gemm_warp_* and Int8/b32 \
               native_mmv_mrow_*_m16 (prompt 0)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-decode-mixed-f32-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "LFM3-1.7B Q4_K_M gpu decode on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* (prompts 0, \
               1, 2)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-prefill-mixed-f32-f16-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B Q4_K_M gpu prefill on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               native_q4k with F16-operand native_gemm_warp_* (prompts 1, 2)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-ub32-prefill-mixed-f32-f16-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand", "Int8/b32"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-ub32 prefill on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               native_q4k with F16-operand native_gemm_warp_* and Int8/b32 \
               native_mmv_mrow_*_m16 (prompt 0)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-ub32-decode-mixed-f32-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-ub32 decode on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* (prompts 0, \
               2)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-ub32-tail-conflict-rdna4-win",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "LFM3-1.7B Q4_K_M gpu-ub32 prompt 1 (32+2 chunks) hits 119 conflicted ops on AMD \
               Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-ub32-prefill-mixed-f32-f16-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-ub32 prefill on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               native_q4k with F16-operand native_gemm_warp_* (prompt 2)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-first-kl-mean-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.56e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float prompt 0 first kl_mean 3.3415e-5 over the 2.0000e-5 \
               shadow bound, on AMD Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-prefill-mixed-f32-f16-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-float prefill on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               native_q4k with F16-operand native_gemm_warp_* (prompts 0, 1, 2)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-ub32-first-kl-mean-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.56e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float-ub32 prompt 0 first kl_mean 3.3415e-5 over the \
               2.0000e-5 shadow bound, on AMD Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-ub32-prefill-mixed-f32-f16-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-float-ub32 prefill on AMD Windows RDNA4 (RX 9060 XT) mixes \
               F32 native_q4k with F16-operand native_gemm_warp_* (prompts 0, 1, 2)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-static-first-kl-mean-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-static",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.56e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float-static prompt 0 first kl_mean 3.3415e-5 over the \
               2.0000e-5 shadow bound, on AMD Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-static-prefill-mixed-f32-f16-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-static",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-float-static prefill on AMD Windows RDNA4 (RX 9060 XT) \
               mixes F32 native_q4k with F16-operand native_gemm_warp_* (prompts 0, 1, 2)",
    },
    KnownDefect {
        id: "lfm3-f16-gpu-first-kl-mean-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-F16.gguf",
        config: "gpu",
        scope: float_coopmat_on(RDNA4_QUANT),
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 2.85e-5,
        },
        note: "LFM3-1.7B F16 gpu prompt 0 first kl_mean 2.6760e-5 over the 2.3032e-5 shadow \
               bound, on AMD Windows RDNA4 (RX 9060 XT) with gemm.float_coopmat=true forced; the \
               default row turns it off",
    },
    KnownDefect {
        id: "lfm3-f16-gpu-prefill-mixed-f32-f16-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-F16.gguf",
        config: "gpu",
        scope: float_coopmat_on(RDNA4_QUANT),
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B F16 gpu prefill on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               linear_f16 with F16-operand gemm_proj and native_gemm_warp_f16_sk (prompts 0, \
               1, 2), with gemm.float_coopmat=true forced; the default row turns it off",
    },
    KnownDefect {
        id: "lfm3-f16-gpu-ub32-first-kl-mean-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-F16.gguf",
        config: "gpu-ub32",
        scope: float_coopmat_on(RDNA4_QUANT),
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 2.85e-5,
        },
        note: "LFM3-1.7B F16 gpu-ub32 prompt 0 first kl_mean 2.6760e-5 over the 2.3032e-5 \
               shadow bound, on AMD Windows RDNA4 (RX 9060 XT) with gemm.float_coopmat=true \
               forced; the default row turns it off",
    },
    KnownDefect {
        id: "lfm3-f16-gpu-ub32-prefill-mixed-f32-f16-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-F16.gguf",
        config: "gpu-ub32",
        scope: float_coopmat_on(RDNA4_QUANT),
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B F16 gpu-ub32 prefill on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               linear_f16 with F16-operand gemm_proj and native_gemm_warp_f16_sk (prompts 0, \
               1, 2), with gemm.float_coopmat=true forced; the default row turns it off",
    },
    KnownDefect {
        id: "lfm3-f16-gpu-float-static-first-kl-mean-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "LFM3-1.7B-F16.gguf",
        config: "gpu-float-static",
        scope: float_coopmat_on(RDNA4_FLOAT),
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 2.85e-5,
        },
        note: "LFM3-1.7B F16 gpu-float-static prompt 0 first kl_mean 2.6760e-5 over the \
               2.3032e-5 shadow bound, on AMD Windows RDNA4 (RX 9060 XT) with \
               gemm.float_coopmat=true forced; the default row turns it off",
    },
    KnownDefect {
        id: "lfm3-f16-gpu-float-static-prefill-mixed-f32-f16-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-F16.gguf",
        config: "gpu-float-static",
        scope: float_coopmat_on(RDNA4_FLOAT),
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "LFM3-1.7B F16 gpu-float-static prefill on AMD Windows RDNA4 (RX 9060 XT) mixes \
               F32 linear_f16 with F16-operand gemm_proj and native_gemm_warp_f16_sk (prompts \
               0, 1, 2), with gemm.float_coopmat=true forced; the default row turns it off",
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-decode-mixed-f32-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "Qwen3-0.6B gpu decode on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* (prompts 0, \
               1, 2)",
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-ub32-decode-mixed-f32-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "Qwen3-0.6B gpu-ub32 decode on AMD Windows RDNA4 (RX 9060 XT) mixes F32 \
               native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* (prompts 0, \
               2)",
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-ub32-tail-conflict-rdna4-win",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Qwen3-0.6B gpu-ub32 prompt 1 (32+2 chunks) hits 169 conflicted ops on AMD \
               Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-prefill-mixed-f16-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F16-operand", "Int8/b32"],
        },
        note: "Qwen3-1.7B gpu prefill on AMD Windows RDNA4 (RX 9060 XT) mixes F16-operand \
               native_gemm_warp_* with Int8/b32 native_mmv_mrow_*_m16 (prompt 0)",
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-ub32-prefill-mixed-f16-i8-rdna4-win",
        backlog: "B-PRECISION-MIXED",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F16-operand", "Int8/b32"],
        },
        note: "Qwen3-1.7B gpu-ub32 prefill on AMD Windows RDNA4 (RX 9060 XT) mixes F16-operand \
               native_gemm_warp_* with Int8/b32 native_mmv_mrow_*_m16 (prompt 0)",
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-ub32-tail-conflict-rdna4-win",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Qwen3-1.7B gpu-ub32 prompt 1 (32+2 chunks) hits 169 conflicted ops on AMD \
               Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-graph-mismatch-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu is refused on AMD Windows RDNA4 (RX 9060 XT): the emulated GPU \
               run filed no Linear at Prefill op 2, the CPU built another graph than the GPU \
               ran (graph-shape parity gap like EXL3's and the RADV entries')",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-ub32-graph-mismatch-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu-ub32 is refused on AMD Windows RDNA4 (RX 9060 XT): the emulated \
               GPU run filed no Linear at Prefill op 2, the CPU built another graph than the \
               GPU ran (graph-shape parity gap like EXL3's and the RADV entries')",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-float-graph-mismatch-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu-float is refused on AMD Windows RDNA4 (RX 9060 XT): the \
               emulated GPU run filed no Linear at Prefill op 2, the CPU built another graph \
               than the GPU ran (graph-shape parity gap like EXL3's and the RADV entries')",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-float-ub32-graph-mismatch-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu-float-ub32 is refused on AMD Windows RDNA4 (RX 9060 XT): the \
               emulated GPU run filed no Linear at Prefill op 2, the CPU built another graph \
               than the GPU ran (graph-shape parity gap like EXL3's and the RADV entries')",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-float-static-graph-mismatch-rdna4-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float-static",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu-float-static is refused on AMD Windows RDNA4 (RX 9060 XT): the \
               emulated GPU run filed no Linear at Prefill op 2, the CPU built another graph \
               than the GPU ran (graph-shape parity gap like EXL3's and the RADV entries')",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-ub32-tail-conflict-rdna4-win",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA4_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Qwen3.5-0.8B gpu-ub32 prompt 1 (32+2 chunks) hits 127 conflicted ops on AMD \
               Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-float-ub32-tail-conflict-rdna4-win",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Qwen3.5-0.8B gpu-float-ub32 prompt 1 (32+2 chunks) hits 127 conflicted ops on \
               AMD Windows RDNA4 (RX 9060 XT)",
    },
    // ── B-PLAN23-S7-FINDINGS: the same driver on the Ryzen 5 7600 iGPU (RDNA2), which the
    //    driver gives no cooperative matrices (`coopmat_trust`). The scope is the `AmdRdna2`
    //    bucket, so every RDNA2 part under this driver (other Raphael iGPUs, discrete RX 6000
    //    cards) is held to these entries, the numbers being the Ryzen 5 7600's. Three entries sit
    //    within about 2% of their shadow bound and could go stale on another part:
    //    `qwen3-1.7b-gpu-ub32-decode-kl-max-rdna2-win` (1.01x) and
    //    `gemma3-1b-gpu-first-kl-max-rdna2-win` with its `gpu-ub32` twin (1.02x) ──────────────
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-decode-mixed-f32-i8-rdna2-win",
        backlog: "B-PRECISION-MIXED",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu decode on AMD Windows RDNA2 (Ryzen 5 7600 iGPU) mixes \
               F32 native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* \
               (prompts 0, 1, 2)",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-ub32-decode-mixed-f32-i8-rdna2-win",
        backlog: "B-PRECISION-MIXED",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu-ub32 decode on AMD Windows RDNA2 (Ryzen 5 7600 iGPU) \
               mixes F32 native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* \
               (prompts 0, 2)",
    },
    KnownDefect {
        id: "ernie-0.3b-q4-gpu-ub32-tail-conflict-rdna2-win",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "ERNIE-4.5-0.3B Q4_K_M gpu-ub32 prompt 1 (32+2 chunks) hits 1 conflicted op on \
               AMD Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-first-kl-max-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_max",
            max_measured: 1.32e-2,
        },
        note: "gemma-3-1b gpu prompt 0 first kl_max 1.2392e-2 at pos 1 over the 1.2146e-2 \
               shadow bound, on AMD Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-decode-mixed-f32-i8-rdna2-win",
        backlog: "B-PRECISION-MIXED",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "gemma-3-1b gpu decode on AMD Windows RDNA2 (Ryzen 5 7600 iGPU) mixes F32 \
               native_q4k_rm2_reg/native_q5_0/native_q8_0 GEMVs with Int8/b32 \
               native_mmv_mrow_* (prompts 0, 1, 2)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-prefill-top1-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::Numeric {
            phase: "prefill",
            metric: "top1",
            max_measured: 1.8,
        },
        note: "gemma-3-1b gpu prompt 2 prefill top-1 miss at pos 156, widest 1.682 nats over \
               the 1.50-nat near-tie margin, on AMD Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-first-kl-max-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_max",
            max_measured: 1.32e-2,
        },
        note: "gemma-3-1b gpu-ub32 prompt 0 first kl_max 1.2392e-2 at pos 1 over the 1.2146e-2 \
               shadow bound, on AMD Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-decode-mixed-f32-i8-rdna2-win",
        backlog: "B-PRECISION-MIXED",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "gemma-3-1b gpu-ub32 decode on AMD Windows RDNA2 (Ryzen 5 7600 iGPU) mixes F32 \
               native_q4k_rm2_reg/native_q5_0/native_q8_0 GEMVs with Int8/b32 \
               native_mmv_mrow_* (prompts 0, 1, 2)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-ub32-prefill-top1-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::Numeric {
            phase: "prefill",
            metric: "top1",
            max_measured: 1.8,
        },
        note: "gemma-3-1b gpu-ub32 prompt 2 prefill top-1 miss at pos 156, widest 1.682 nats \
               over the 1.50-nat near-tie margin, on AMD Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-float-prefill-kl-max-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-float",
        scope: RDNA2_FLOAT,
        matcher: DefectMatch::Numeric {
            phase: "prefill",
            metric: "kl_max",
            max_measured: 1.25e-4,
        },
        note: "gemma-3-1b gpu-float prompt 2 prefill kl_max 1.1768e-4 at pos 115 over the \
               6.3913e-5 shadow bound, on AMD Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-float-static-prefill-kl-max-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-float-static",
        scope: RDNA2_FLOAT,
        matcher: DefectMatch::Numeric {
            phase: "prefill",
            metric: "kl_max",
            max_measured: 1.25e-4,
        },
        note: "gemma-3-1b gpu-float-static prompt 2 prefill kl_max 1.1768e-4 at pos 115 over \
               the 6.3913e-5 shadow bound, on AMD Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-float-nocoopmat-prefill-kl-max-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-float-nocoopmat",
        scope: RDNA2_NOCOOPMAT,
        matcher: DefectMatch::Numeric {
            phase: "prefill",
            metric: "kl_max",
            max_measured: 1.25e-4,
        },
        note: "gemma-3-1b gpu-float-nocoopmat prompt 2 prefill kl_max 1.1768e-4 at pos 115 \
               over the 6.3913e-5 shadow bound, on AMD Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
    KnownDefect {
        id: "gemma3-1b-gpu-float-nocoopmat-static-prefill-kl-max-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-float-nocoopmat-static",
        scope: RDNA2_NOCOOPMAT,
        matcher: DefectMatch::Numeric {
            phase: "prefill",
            metric: "kl_max",
            max_measured: 1.25e-4,
        },
        note: "gemma-3-1b gpu-float-nocoopmat-static prompt 2 prefill kl_max 1.1768e-4 at pos \
               115 over the 6.3913e-5 shadow bound, on AMD Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-decode-mixed-f32-i8-rdna2-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "LFM3-1.7B Q4_K_M gpu decode on AMD Windows RDNA2 (Ryzen 5 7600 iGPU) mixes F32 \
               native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* (prompts 0, \
               1, 2)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-prefill-mixed-f32-i8-rdna2-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "LFM3-1.7B Q4_K_M gpu prefill on AMD Windows RDNA2 (Ryzen 5 7600 iGPU) mixes F32 \
               native_q4k with Int8/b32 native_gemm_mmq_*_streamed (and native_gemm_dp4a_* on \
               some prompts) (prompts 1, 2)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-ub32-decode-mixed-f32-i8-rdna2-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-ub32 decode on AMD Windows RDNA2 (Ryzen 5 7600 iGPU) mixes \
               F32 native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* \
               (prompts 0, 2)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-ub32-tail-conflict-rdna2-win",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "LFM3-1.7B Q4_K_M gpu-ub32 prompt 1 (32+2 chunks) hits 12 conflicted ops on AMD \
               Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-ub32-prefill-mixed-f32-i8-rdna2-win",
        backlog: "B-PRECISION-MIXED",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "LFM3-1.7B Q4_K_M gpu-ub32 prefill on AMD Windows RDNA2 (Ryzen 5 7600 iGPU) \
               mixes F32 native_q4k with Int8/b32 native_gemm_mmq_*_streamed (and \
               native_gemm_dp4a_* on some prompts) (prompt 2)",
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-decode-mixed-f32-i8-rdna2-win",
        backlog: "B-PRECISION-MIXED",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "Qwen3-0.6B gpu decode on AMD Windows RDNA2 (Ryzen 5 7600 iGPU) mixes F32 \
               native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* (prompts 0, \
               1, 2)",
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-ub32-decode-mixed-f32-i8-rdna2-win",
        backlog: "B-PRECISION-MIXED",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "Qwen3-0.6B gpu-ub32 decode on AMD Windows RDNA2 (Ryzen 5 7600 iGPU) mixes F32 \
               native_q4k_rm2_reg/native_q6k GEMVs with Int8/b32 native_mmv_mrow_* (prompts 0, \
               2)",
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-ub32-tail-conflict-rdna2-win",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Qwen3-0.6B gpu-ub32 prompt 1 (32+2 chunks) hits 56 conflicted ops on AMD \
               Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-ub32-decode-kl-max-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::Numeric {
            phase: "decode",
            metric: "kl_max",
            max_measured: 1.78e-2,
        },
        note: "Qwen3-1.7B gpu-ub32 prompt 2 decode kl_max 1.6712e-2 at pos 203 over the \
               1.6536e-2 shadow bound, on AMD Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-graph-mismatch-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu is refused on AMD Windows RDNA2 (Ryzen 5 7600 iGPU): the \
               emulated GPU run filed no Linear at Prefill op 2, the CPU built another graph \
               than the GPU ran (graph-shape parity gap like EXL3's and the RADV entries')",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-ub32-graph-mismatch-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu-ub32 is refused on AMD Windows RDNA2 (Ryzen 5 7600 iGPU): the \
               emulated GPU run filed no Linear at Prefill op 2, the CPU built another graph \
               than the GPU ran (graph-shape parity gap like EXL3's and the RADV entries')",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-float-graph-mismatch-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float",
        scope: RDNA2_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu-float is refused on AMD Windows RDNA2 (Ryzen 5 7600 iGPU): the \
               emulated GPU run filed no Linear at Prefill op 2, the CPU built another graph \
               than the GPU ran (graph-shape parity gap like EXL3's and the RADV entries')",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-float-ub32-graph-mismatch-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA2_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu-float-ub32 is refused on AMD Windows RDNA2 (Ryzen 5 7600 iGPU): \
               the emulated GPU run filed no Linear at Prefill op 2, the CPU built another \
               graph than the GPU ran (graph-shape parity gap like EXL3's and the RADV \
               entries')",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-float-static-graph-mismatch-rdna2-win",
        backlog: "B-PLAN23-S7-FINDINGS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float-static",
        scope: RDNA2_FLOAT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "filed no Linear at Prefill op",
        },
        note: "Qwen3.5-0.8B gpu-float-static is refused on AMD Windows RDNA2 (Ryzen 5 7600 \
               iGPU): the emulated GPU run filed no Linear at Prefill op 2, the CPU built \
               another graph than the GPU ran (graph-shape parity gap like EXL3's and the RADV \
               entries')",
    },
    KnownDefect {
        id: "qwen35-0.8b-gpu-ub32-tail-conflict-rdna2-win",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-ub32",
        scope: RDNA2_QUANT,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "Qwen3.5-0.8B gpu-ub32 prompt 1 (32+2 chunks) hits 12 conflicted ops on AMD \
               Windows RDNA2 (Ryzen 5 7600 iGPU)",
    },
];
