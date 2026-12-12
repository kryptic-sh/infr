//! Plan 23 S8: auditable known-defects list keyed by exact model (`TABLE`), exact configuration
//! (`GPU_CONFIGS`), device/capability scope, and narrow failure signature, with staleness checks
//! that fail any entry whose run no longer mixes or no longer fails.
//!
//! No blanket wildcards exist here:
//! - [`DefectMatch::MixedPhase`] matches ONLY when a phase is mixed AND its sorted canonical
//!   `PhaseMath::linear` math names match `linear_math` **exactly**.
//! - [`DefectMatch::Numeric`] matches ONLY when the named phase and metric failed the shadow gate
//!   AND the measured value stays finite and `<= max_measured` (worse regressions fail loudly).
//! - [`DefectMatch::NotEmulated`] matches ONLY when `ShadowVerdict::NotEmulated(reason)` contains
//!   the exact `reason_contains` substring (never broken `inconsistent` / `untagged` reports).
//!
//! Every entry names an open `### B-...` heading in `docs/backlog.md`, held by CI validation
//! ([`validate_table`]).

use super::gate::GPU_CONFIGS;
use super::shadow::{ShadowFailure, ShadowVerdict};
use super::table::TABLE;
use crate::seam::ForcedLogits;
use infr_core::precision::{Int8Act, Math, MathClass};
use std::collections::BTreeSet;

/// Execution environment facts captured from a Vulkan forced run (or constructed in tests) to
/// scope [`KnownDefect`] entries and staleness checks accurately across hardware classes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunEnv {
    /// Whether the backend exposed live 16×16×16 f16 cooperative-matrix kernels
    /// (`Capabilities::f16_coopmat`: `false` on non-coopmat GPUs, forced wave64, and
    /// `INFR_NO_COOPMAT`).
    pub has_f16_coopmat: bool,
    /// Whether the backend's resolved `gemm.float_coopmat` tuning value was on: F16 and BF16
    /// prefill GEMMs run on the cooperative matrices where the device has them. Read from the
    /// backend's tuning, so a device row that turns it off (`radv-rdna4-float-coopmat-off`) shows
    /// here; it is not implied by `has_f16_coopmat`.
    pub float_coopmat: bool,
    /// Whether the backend ran with packed int8 dot products (`Capabilities::i8_dot`).
    pub has_i8_dot: bool,
    /// Optional GPU architecture bucket (`DeviceFacts::arch`, e.g. `"AmdRdna3"`, `"AmdRdna2"`).
    pub arch: Option<&'static str>,
    /// Optional Vulkan driver id (`DeviceFacts::driver`, e.g. `"MESA_RADV"`, `"AMD_PROPRIETARY"`).
    pub driver: Option<String>,
}

impl RunEnv {
    /// Convenience constructor for a generic f16-coopmat + `i8_dot` device (for tests).
    pub fn coopmat() -> Self {
        Self {
            has_f16_coopmat: true,
            float_coopmat: true,
            has_i8_dot: true,
            arch: None,
            driver: None,
        }
    }

    /// Convenience constructor for a generic non-coopmat + `i8_dot` device (for tests).
    pub fn no_coopmat() -> Self {
        Self {
            has_f16_coopmat: false,
            float_coopmat: true,
            has_i8_dot: true,
            arch: None,
            driver: None,
        }
    }

    /// Extract environment facts from a completed [`ForcedLogits`] run.
    pub fn from_forced(g: &ForcedLogits) -> Self {
        Self {
            has_f16_coopmat: g.f16_coopmat,
            float_coopmat: g.float_coopmat,
            has_i8_dot: g.i8_dot,
            arch: g.device_arch,
            driver: g.device_driver.clone(),
        }
    }
}

/// Device/capability scope for a [`KnownDefect`].
///
/// Entries scoped to a specific capability class or architecture/driver are only expected — and
/// checked for staleness — on runs whose [`RunEnv`] matches that scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceScope {
    /// Applies on every Vulkan device reporting precision.
    Any,
    /// Applies only on devices with live 16×16×16 f16 cooperative matrices (e.g. RX 7900 XTX).
    CoopmatOnly,
    /// Applies only on devices without f16 cooperative matrices (e.g. Raphael iGPU / Xe1 / MX550).
    NoCoopmatOnly,
    /// Narrow scope on specific capability, architecture, and/or driver facts so defects tied to
    /// one hardware unit or driver's default tuning are strictly staleness-checked on the devices
    /// that exhibit them without false-failing unrelated devices.
    Targeted {
        coopmat: Option<bool>,
        i8_dot: Option<bool>,
        /// The resolved `gemm.float_coopmat` setting ([`RunEnv::float_coopmat`]), for a defect
        /// that lives in the float coopmat GEMMs and so vanishes where a tuning row turns them off.
        float_coopmat: Option<bool>,
        arch: Option<&'static str>,
        driver: Option<&'static str>,
    },
}

impl DeviceScope {
    /// Whether this scope applies to a run executed in `env`.
    pub fn matches(&self, env: &RunEnv) -> bool {
        match *self {
            DeviceScope::Any => true,
            DeviceScope::CoopmatOnly => env.has_f16_coopmat,
            DeviceScope::NoCoopmatOnly => !env.has_f16_coopmat,
            DeviceScope::Targeted {
                coopmat,
                i8_dot,
                float_coopmat,
                arch,
                driver,
            } => {
                coopmat.is_none_or(|want| env.has_f16_coopmat == want)
                    && i8_dot.is_none_or(|want| env.has_i8_dot == want)
                    && float_coopmat.is_none_or(|want| env.float_coopmat == want)
                    && arch.is_none_or(|want| env.arch == Some(want))
                    && driver.is_none_or(|want| env.driver.as_deref() == Some(want))
            }
        }
    }
}

/// Narrow failure predicate for a [`KnownDefect`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DefectMatch {
    /// Matches ONLY when `phase` (`"prefill"` or `"decode"`) is mixed AND its sorted canonical
    /// `PhaseMath::linear` math names equal `linear_math` **exactly** (e.g.
    /// `&["F32", "Int8/b32"]`, `&["F16-operand", "Int8/b32"]`, `&["F32", "F16-operand"]`).
    MixedPhase {
        phase: &'static str,
        linear_math: &'static [&'static str],
    },
    /// Matches ONLY when `phase` (`"first"`, `"prefill"`, `"decode"`, or `"routing"`) fails shadow
    /// on `metric` (`"kl_max"`, `"kl_mean"`, `"top1"`, or `"route_flips"`) AND the measured value
    /// is finite and `<= max_measured`. For `"top1"`, `widest_miss` (in nats) is bounded by
    /// `max_measured`. Any worse regression (`> max_measured` or non-finite) fails loudly.
    Numeric {
        phase: &'static str,
        metric: &'static str,
        max_measured: f64,
    },
    /// Matches a [`ShadowVerdict::NotEmulated`] refusal ONLY when its reason contains
    /// `reason_contains`.
    NotEmulated { reason_contains: &'static str },
}

/// One auditable known-defect entry in [`KNOWN_DEFECTS`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnownDefect {
    /// Unique short kebab-case identifier for logs and reports.
    pub id: &'static str,
    /// Exact open `### B-...` heading ID in `docs/backlog.md`.
    pub backlog: &'static str,
    /// Exact model name in [`TABLE`].
    pub model: &'static str,
    /// Exact configuration name in [`GPU_CONFIGS`].
    pub config: &'static str,
    /// Device/capability class where this defect occurs and is staleness-checked.
    pub scope: DeviceScope,
    /// Narrow predicate identifying the exact failure signature.
    pub matcher: DefectMatch,
    /// Short explanation of root cause and why the entry exists.
    pub note: &'static str,
}

/// RDNA4 RADV (RX 9060 XT) with the shipped configuration: f16 coopmat and the packed int8 dot.
const RDNA4_RADV: DeviceScope = DeviceScope::Targeted {
    coopmat: Some(true),
    i8_dot: Some(true),
    float_coopmat: None,
    arch: Some("AmdRdna4"),
    driver: Some("MESA_RADV"),
};

/// RDNA4 RADV under the `gpu-float*` configurations, which turn `kernels.vulkan.i8_dot` off, so the
/// run's environment reports it false.
const RDNA4_RADV_FLOAT: DeviceScope = DeviceScope::Targeted {
    coopmat: Some(true),
    i8_dot: Some(false),
    float_coopmat: None,
    arch: Some("AmdRdna4"),
    driver: Some("MESA_RADV"),
};

/// Current known defects observed by plan 23 S7 shadow runs on `Vulkan0` (AMD Radeon RX 7900 XTX,
/// RADV NAVI31), `Vulkan1` (AMD Ryzen 9 9950X3D iGPU, RADV RAPHAEL_MENDOCINO), the office
/// machine's Intel Xe1 iGPU (Mesa ANV) and NVIDIA MX550 (proprietary driver), and `Vulkan0` on the
/// linux-9060xt machine (AMD Radeon RX 9060 XT, RADV GFX1200).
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
    KnownDefect {
        id: "exl3-qwen3-gpu-ub32-tail-conflict",
        backlog: "B-EMULATION-S3B-GAPS",
        model: "exl3-qwen3-0.6b-3.0bpw",
        config: "gpu-ub32",
        scope: DeviceScope::CoopmatOnly,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "prompt 1 (32+2 chunk) hits 1 conflicted op on coopmat devices when the short \
               tail chunk takes a different Linear kernel than the 32-row chunk",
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
            arch: None,
            driver: None,
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "synthetic-f16 gpu-ub32 prompt 1 (32+2 chunks) hits 13 conflicted ops on coopmat \
               devices whose float GEMMs run on coopmat; RDNA4 RADV runs them on the fma GEMM \
               (`radv-rdna4-float-coopmat-off`) and does not conflict",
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
        id: "lfm3-q4-gpu-float-first-kl-mean-rdna4",
        backlog: "B-LFM3-F16-COOPMAT-PREFILL-FIRST",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.0e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float prompt 0 first kl_mean 2.8232e-5 over the 2.0000e-5 \
               shadow bound (emulated offset 4.5143e-6) on RDNA4 RADV: F16-operand coopmat \
               prefill sits farther from the reference than the emulation predicts, cause not \
               investigated. Other devices unverified: this model has never been run on another \
               device.",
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
        id: "lfm3-q4-gpu-float-ub32-first-kl-mean-rdna4",
        backlog: "B-LFM3-F16-COOPMAT-PREFILL-FIRST",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.0e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float-ub32 prompt 0 first kl_mean 2.8232e-5 over the \
               2.0000e-5 shadow bound (emulated offset 4.5143e-6) on RDNA4 RADV: F16-operand \
               coopmat prefill sits farther from the reference than the emulation predicts, cause \
               not investigated. Other devices unverified: this model has never been run on \
               another device.",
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
        id: "lfm3-q4-gpu-float-static-first-kl-mean-rdna4",
        backlog: "B-LFM3-F16-COOPMAT-PREFILL-FIRST",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-static",
        scope: RDNA4_RADV_FLOAT,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.0e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float-static prompt 0 first kl_mean 2.8232e-5 over the \
               2.0000e-5 shadow bound (emulated offset 4.5143e-6) on RDNA4 RADV: F16-operand \
               coopmat prefill sits farther from the reference than the emulation predicts, cause \
               not investigated. Other devices unverified: this model has never been run on \
               another device.",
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
];

/// A shadow failure or `NotEmulated` refusal accounted for by an entry in [`KNOWN_DEFECTS`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchedDefect {
    pub id: &'static str,
    pub backlog: &'static str,
    pub prompt: usize,
    pub detail: String,
}

impl MatchedDefect {
    /// Format in plan 23's canonical `"known, B-..."` form.
    pub fn summary(&self) -> String {
        format!(
            "known, {} ({}) [prompt {}]: {}",
            self.backlog, self.id, self.prompt, self.detail
        )
    }
}

/// An applicable [`KnownDefect`] for `(model, config, env)` that matched zero times during a run:
/// the path no longer mixes or no longer fails, so the entry is stale and must be removed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaleDefect {
    pub id: &'static str,
    pub backlog: &'static str,
    pub model: &'static str,
    pub config: &'static str,
}

impl StaleDefect {
    pub fn summary(&self) -> String {
        format!(
            "stale known defect {} ({}) on {} `{}`: run no longer mixes or no longer fails; \
             remove this entry from KNOWN_DEFECTS",
            self.id, self.backlog, self.model, self.config
        )
    }
}

/// Result of classifying one configuration run's shadow verdicts against a known-defects table.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KnownDefectReport {
    /// Failures and `NotEmulated` refusals accounted for by applicable [`KnownDefect`] entries.
    pub matched_known: Vec<MatchedDefect>,
    /// Unexpected prompt-level bound/mixed/routing failures not matched by any [`KnownDefect`].
    pub unexpected_bound_failures: Vec<String>,
    /// Unexpected `NotEmulated` refusals not matched by any [`KnownDefect`].
    pub unexpected_not_emulated: Vec<String>,
    /// All unexpected failures (`unexpected_bound_failures` + `unexpected_not_emulated` +
    /// run-level vacuity failures).
    pub unexpected_failures: Vec<String>,
    /// Applicable [`KnownDefect`] entries that matched zero times during this run.
    pub stale_defects: Vec<StaleDefect>,
}

/// Classify every shadow failure and `NotEmulated` prompt of one `(model, config)` run against
/// [`KNOWN_DEFECTS`] and report any applicable entries that went stale.
pub fn evaluate_default_run(
    model: &str,
    config: &str,
    env: &RunEnv,
    prompts: &[(usize, ShadowVerdict)],
    vacuity_failures: &[String],
) -> KnownDefectReport {
    evaluate_run(KNOWN_DEFECTS, model, config, env, prompts, vacuity_failures)
}

/// Classify every shadow failure and `NotEmulated` prompt of one `(model, config)` run against
/// `table` and check staleness of every entry applicable to `(model, config, env)`.
pub fn evaluate_run(
    table: &[KnownDefect],
    model: &str,
    config: &str,
    env: &RunEnv,
    prompts: &[(usize, ShadowVerdict)],
    vacuity_failures: &[String],
) -> KnownDefectReport {
    let applicable: Vec<&KnownDefect> = table
        .iter()
        .filter(|d| d.model == model && d.config == config && d.scope.matches(env))
        .collect();
    let mut hit_counts = vec![0usize; applicable.len()];
    let mut report = KnownDefectReport::default();

    for (pi, verdict) in prompts {
        match verdict {
            ShadowVerdict::Pass { .. } => {}
            ShadowVerdict::NotEmulated(reason) => {
                let mut matched_any = false;
                for (idx, d) in applicable.iter().enumerate() {
                    if let DefectMatch::NotEmulated { reason_contains } = d.matcher {
                        if reason.contains(reason_contains) {
                            hit_counts[idx] += 1;
                            matched_any = true;
                            report.matched_known.push(MatchedDefect {
                                id: d.id,
                                backlog: d.backlog,
                                prompt: *pi,
                                detail: format!("not emulated: {reason}"),
                            });
                        }
                    }
                }
                if !matched_any {
                    let msg = format!("{config} prompt {pi} shadow: not emulated ({reason})");
                    report.unexpected_not_emulated.push(msg.clone());
                    report.unexpected_failures.push(msg);
                }
            }
            ShadowVerdict::Fail {
                structured_failures,
                ..
            } => {
                for sf in structured_failures {
                    let mut matched_any = false;
                    match sf {
                        ShadowFailure::InvalidOffset { message, .. } => {
                            // Never excused by a known defect.
                            let msg = format!("{config} prompt {pi} shadow: {message}");
                            report.unexpected_bound_failures.push(msg.clone());
                            report.unexpected_failures.push(msg);
                            continue;
                        }
                        ShadowFailure::Numeric {
                            phase,
                            metric,
                            measured,
                            message,
                        } => {
                            for (idx, d) in applicable.iter().enumerate() {
                                if let DefectMatch::Numeric {
                                    phase: want_phase,
                                    metric: want_metric,
                                    max_measured,
                                } = d.matcher
                                {
                                    if want_phase == *phase
                                        && want_metric == *metric
                                        && measured.is_finite()
                                        && *measured <= max_measured
                                    {
                                        hit_counts[idx] += 1;
                                        matched_any = true;
                                        report.matched_known.push(MatchedDefect {
                                            id: d.id,
                                            backlog: d.backlog,
                                            prompt: *pi,
                                            detail: message.clone(),
                                        });
                                    }
                                }
                            }
                        }
                        ShadowFailure::MixedPhase {
                            phase,
                            linear_math,
                            message,
                        } => {
                            let actual: Vec<String> =
                                linear_math.iter().map(ToString::to_string).collect();
                            for (idx, d) in applicable.iter().enumerate() {
                                if let DefectMatch::MixedPhase {
                                    phase: want_phase,
                                    linear_math: want_math,
                                } = d.matcher
                                {
                                    if want_phase == *phase
                                        && actual.len() == want_math.len()
                                        && actual.iter().zip(want_math).all(|(a, b)| a == b)
                                    {
                                        hit_counts[idx] += 1;
                                        matched_any = true;
                                        report.matched_known.push(MatchedDefect {
                                            id: d.id,
                                            backlog: d.backlog,
                                            prompt: *pi,
                                            detail: message.clone(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                    if !matched_any {
                        let msg = format!("{config} prompt {pi} shadow: {}", sf.message());
                        report.unexpected_bound_failures.push(msg.clone());
                        report.unexpected_failures.push(msg);
                    }
                }
            }
        }
    }

    for vf in vacuity_failures {
        report.unexpected_failures.push(vf.clone());
    }

    for (d, count) in applicable.into_iter().zip(hit_counts) {
        if count == 0 {
            report.stale_defects.push(StaleDefect {
                id: d.id,
                backlog: d.backlog,
                model: d.model,
                config: d.config,
            });
        }
    }

    report
}

/// Canonical `Math` values in `PhaseMath::linear` coarseness order (`Ord`).
const CANONICAL_MATH: [Math; 8] = [
    Math::F32,
    Math::F16Operand,
    Math::Bf16Operand,
    Math::Int8(Int8Act::Block32),
    Math::Int8(Int8Act::Block32Outlier),
    Math::Int8(Int8Act::Block32TwoCode),
    Math::Int8(Int8Act::Row),
    Math::Fp8,
];

fn parse_canonical_math(name: &str) -> Option<(usize, Math)> {
    CANONICAL_MATH
        .iter()
        .enumerate()
        .find(|(_, m)| m.to_string() == name)
        .map(|(i, &m)| (i, m))
}

/// Extract every open `### B-...` heading ID from `docs/backlog.md`.
///
/// A heading is considered open when its line starts with `### B-...` (terminated by whitespace or
/// end of line) and does not carry a strike-through (`~~`) or a closed/retired marker
/// (`(closed`, `, closed`, `closed `, `retired`, `(done)`).
pub fn open_backlog_ids(backlog_md: &str) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for line in backlog_md.lines() {
        let Some(rest) = line.strip_prefix("### ") else {
            continue;
        };
        let id = rest.split_whitespace().next().unwrap_or("");
        if !id.starts_with("B-") {
            continue;
        }
        let lower = rest.trim_end().to_ascii_lowercase();
        let closed = lower.contains("~~")
            || lower.contains("(closed")
            || lower.contains(", closed")
            || lower.contains("closed ")
            || lower.ends_with("closed")
            || lower.contains("retired")
            || lower.contains("(done)");
        if !closed {
            ids.insert(id.to_string());
        }
    }
    ids
}

/// Validate a known-defects table against `TABLE`, `GPU_CONFIGS`, `runs_for`, canonical math
/// names, and open `### B-...` headings in `backlog_md`. Returns a list of violations (empty when
/// valid).
pub fn validate_table(table: &[KnownDefect], backlog_md: &str) -> Vec<String> {
    let open_ids = open_backlog_ids(backlog_md);
    let mut seen_ids = BTreeSet::new();
    let mut errors = Vec::new();

    for (i, d) in table.iter().enumerate() {
        if d.id.is_empty()
            || !d.id.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_' || b == b'.'
            })
        {
            errors.push(format!(
                "entry {i}: id {:?} must be non-empty lowercase ASCII (a-z, 0-9, -, _, .)",
                d.id
            ));
        } else if !seen_ids.insert(d.id) {
            errors.push(format!("entry {i}: duplicate id {:?}", d.id));
        }

        if d.note.trim().is_empty() {
            errors.push(format!("{}: note must not be empty", d.id));
        }

        if !d.backlog.starts_with("B-") || !open_ids.contains(d.backlog) {
            errors.push(format!(
                "{}: backlog ID {:?} does not match an open `### B-...` heading in docs/backlog.md",
                d.id, d.backlog
            ));
        }

        if !TABLE.iter().any(|e| e.model == d.model) {
            errors.push(format!(
                "{}: model {:?} does not exist in TABLE",
                d.id, d.model
            ));
        }

        if !GPU_CONFIGS.iter().any(|c| c.name == d.config) {
            errors.push(format!(
                "{}: config {:?} does not exist in GPU_CONFIGS",
                d.id, d.config
            ));
        } else if let Some(runs) = super::gate::runs_for(d.model) {
            if !runs.iter().any(|(name, _)| *name == d.config) {
                errors.push(format!(
                    "{}: config {:?} is not in runs_for({:?})",
                    d.id, d.config, d.model
                ));
            }
        }

        match d.matcher {
            DefectMatch::MixedPhase { phase, linear_math } => {
                if !matches!(phase, "prefill" | "decode") {
                    errors.push(format!(
                        "{}: MixedPhase phase {:?} must be \"prefill\" or \"decode\"",
                        d.id, phase
                    ));
                }
                if linear_math.len() < 2 {
                    errors.push(format!(
                        "{}: MixedPhase linear_math must have >= 2 entries, got {:?}",
                        d.id, linear_math
                    ));
                }
                let mut prev_rank: Option<usize> = None;
                let mut classes: BTreeSet<MathClass> = BTreeSet::new();
                for &name in linear_math {
                    match parse_canonical_math(name) {
                        Some((rank, m)) => {
                            if let Some(prev) = prev_rank {
                                if rank <= prev {
                                    errors.push(format!(
                                        "{}: MixedPhase linear_math {:?} is not strictly sorted \
                                         in canonical Math coarseness order",
                                        d.id, linear_math
                                    ));
                                }
                            }
                            prev_rank = Some(rank);
                            classes.insert(m.class());
                        }
                        None => errors.push(format!(
                            "{}: MixedPhase linear_math contains unknown Math name {:?}",
                            d.id, name
                        )),
                    }
                }
                if classes.len() < 2 {
                    errors.push(format!(
                        "{}: MixedPhase linear_math {:?} must span >= 2 distinct MathClasses",
                        d.id, linear_math
                    ));
                }
            }
            DefectMatch::Numeric {
                phase,
                metric,
                max_measured,
            } => {
                let valid = match phase {
                    "first" | "prefill" | "decode" => {
                        matches!(metric, "kl_max" | "kl_mean" | "top1")
                    }
                    "routing" => metric == "route_flips",
                    _ => false,
                };
                if !valid {
                    errors.push(format!(
                        "{}: Numeric invalid (phase={phase:?}, metric={metric:?})",
                        d.id
                    ));
                }
                if !max_measured.is_finite() || max_measured <= 0.0 {
                    errors.push(format!(
                        "{}: Numeric max_measured {max_measured:?} must be finite and > 0.0",
                        d.id
                    ));
                }
            }
            DefectMatch::NotEmulated { reason_contains } => {
                if reason_contains.trim().is_empty() {
                    errors.push(format!(
                        "{}: NotEmulated reason_contains must not be empty",
                        d.id
                    ));
                }
                let lower = reason_contains.to_ascii_lowercase();
                if lower.contains("inconsistent")
                    || lower.contains("untagged")
                    || lower.contains("disagree with what wrote their inputs")
                {
                    errors.push(format!(
                        "{}: NotEmulated reason_contains {:?} must never excuse broken \
                         (inconsistent/untagged) precision reports",
                        d.id, reason_contains
                    ));
                }
            }
        }

        for prev in &table[..i] {
            if prev.model == d.model
                && prev.config == d.config
                && prev.scope == d.scope
                && prev.matcher == d.matcher
            {
                errors.push(format!(
                    "{}: duplicates matcher/scope of earlier entry {}",
                    d.id, prev.id
                ));
            }
        }
    }

    errors
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tolerance::gate::{gpu_config, Scored};
    use crate::tolerance::metrics::{RowScore, RunScore};
    use crate::tolerance::shadow::{evaluate_prompt, ShadowRunOutcome};
    use crate::EngineConfig;
    use infr_core::precision::{
        Acc, Act, DispatchTag, Int8Act, Int8Block, Int8Quant, Int8Variant, Math, MinSum, OpRole,
        Part, Phase, Precision, PrecisionReport, QRound, ScaleType, Weight,
    };

    const Q8_PLAIN: Int8Quant = Int8Quant {
        block: Int8Block::B32,
        variant: Int8Variant::Plain,
        scale: ScaleType::F16,
        rounding: QRound::TiesEven,
    };

    fn linear_tag(phase: Phase, index: u32, act: Act, kernel: &'static str) -> DispatchTag {
        DispatchTag {
            phase,
            role: OpRole::Linear,
            op: "Linear",
            graph: 1,
            index,
            part: Part::Whole,
            prec: Some(Precision::Linear {
                act,
                weight: match act {
                    Act::Int8 { .. } => Weight::Int8Codes {
                        min: MinSum::Stored,
                    },
                    Act::F16 => Weight::F16 { exact: false },
                    _ => Weight::Widened,
                },
                acc: match act {
                    Act::Int8 { .. } => Acc::I32,
                    _ => Acc::F32,
                },
            }),
            rounds: None,
            kv: None,
            kernel,
            router_row: false,
        }
    }

    fn make_run_score(n: usize, kl: f64, near_tie: f64, miss_margin: Option<f64>) -> RunScore {
        let mut rs = RunScore::new(near_tie);
        for i in 0..n {
            let (agree, margin) = match (i == 0, miss_margin) {
                (true, Some(m)) => (false, m),
                _ => (true, near_tie + 1.0),
            };
            rs.add(
                i,
                &RowScore {
                    kl,
                    topk_cos: 1.0,
                    logit_dev: 0.0,
                    top1_agrees: agree,
                    margin,
                    ref_top1_rank: if agree { 0 } else { 1 },
                },
            );
        }
        rs
    }

    fn make_scored(
        near_first: f64,
        near_prefill: f64,
        near_decode: f64,
        kl_first: f64,
        kl_prefill: f64,
        kl_decode: f64,
        prefill_miss: Option<f64>,
    ) -> Scored {
        Scored {
            first: make_run_score(2, kl_first, near_first, None),
            prefill: make_run_score(20, kl_prefill, near_prefill, prefill_miss),
            decode: make_run_score(20, kl_decode, near_decode, None),
        }
    }

    fn repo_backlog_md() -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/backlog.md");
        std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
    }

    #[test]
    fn known_defects_table_is_valid_and_references_open_backlog_entries() {
        assert!(
            !KNOWN_DEFECTS.is_empty(),
            "KNOWN_DEFECTS should contain the tracked S7 findings"
        );
        let backlog_md = repo_backlog_md();
        let errs = validate_table(KNOWN_DEFECTS, &backlog_md);
        assert!(
            errs.is_empty(),
            "KNOWN_DEFECTS validation failed:\n  {}",
            errs.join("\n  ")
        );
    }

    #[test]
    fn planted_closed_backlog_id_fails_table_validation() {
        let valid_entry = KnownDefect {
            id: "planted-backlog-check",
            backlog: "B-PLANTED-TEST",
            model: "Qwen3-0.6B-Q4_K_M.gguf",
            config: "gpu",
            scope: DeviceScope::Any,
            matcher: DefectMatch::MixedPhase {
                phase: "decode",
                linear_math: &["F32", "Int8/b32"],
            },
            note: "test entry",
        };
        let open_doc = "## Open\n\n### B-PLANTED-TEST — open item (2026-12-11)\n";
        assert_eq!(
            validate_table(&[valid_entry], open_doc),
            Vec::<String>::new()
        );

        // Deleted heading fails.
        let missing_doc = "## Open\n\n### B-OTHER — open item\n";
        let errs = validate_table(&[valid_entry], missing_doc);
        assert!(
            errs.iter().any(|e| e.contains("B-PLANTED-TEST")),
            "expected missing backlog error, got {errs:?}"
        );

        // Closed heading (both mid-line and trailing "closed") fails.
        let closed_doc = "## Open\n\n### B-PLANTED-TEST — fixed (2026-12-11, closed 2026-12-12)\n";
        let errs = validate_table(&[valid_entry], closed_doc);
        assert!(
            errs.iter().any(|e| e.contains("B-PLANTED-TEST")),
            "expected closed backlog error, got {errs:?}"
        );
        let trailing_closed_doc = "## Open\n\n### B-PLANTED-TEST — fixed, closed\n";
        let errs = validate_table(&[valid_entry], trailing_closed_doc);
        assert!(
            errs.iter().any(|e| e.contains("B-PLANTED-TEST")),
            "expected trailing-closed backlog error, got {errs:?}"
        );

        // Struck-through heading fails.
        let struck_doc = "## Open\n\n### ~~B-PLANTED-TEST~~ — done\n";
        let errs = validate_table(&[valid_entry], struck_doc);
        assert!(
            errs.iter().any(|e| e.contains("B-PLANTED-TEST")),
            "expected struck-through backlog error, got {errs:?}"
        );

        // Bad model, bad config, unsorted/same-class math, non-positive numeric, and broken
        // NotEmulated excuses are all rejected.
        let bad_entries = [
            KnownDefect {
                id: "bad-model",
                model: "no-such-model.gguf",
                ..valid_entry
            },
            KnownDefect {
                id: "bad-config",
                config: "gpu-nonexistent",
                ..valid_entry
            },
            KnownDefect {
                id: "unsorted-math",
                matcher: DefectMatch::MixedPhase {
                    phase: "decode",
                    linear_math: &["Int8/b32", "F32"],
                },
                ..valid_entry
            },
            KnownDefect {
                id: "same-class-math",
                matcher: DefectMatch::MixedPhase {
                    phase: "decode",
                    linear_math: &["Int8/b32", "Int8/b32-outlier"],
                },
                ..valid_entry
            },
            KnownDefect {
                id: "bad-numeric",
                matcher: DefectMatch::Numeric {
                    phase: "decode",
                    metric: "kl_max",
                    max_measured: 0.0,
                },
                ..valid_entry
            },
            KnownDefect {
                id: "bad-not-emulated",
                matcher: DefectMatch::NotEmulated {
                    reason_contains: "inconsistent dispatch",
                },
                ..valid_entry
            },
            KnownDefect {
                id: "bad-not-emulated-inconsistent-display",
                matcher: DefectMatch::NotEmulated {
                    reason_contains: "disagree with what wrote their inputs",
                },
                ..valid_entry
            },
        ];
        for bad in bad_entries {
            let errs = validate_table(&[bad], open_doc);
            assert!(
                !errs.is_empty(),
                "expected validation failure for {}",
                bad.id
            );
        }
    }

    #[test]
    fn known_defect_matches_exact_mixing_signature_and_rejects_different_mix() {
        let table = [KnownDefect {
            id: "test-decode-mix",
            backlog: "B-PRECISION-MIXED",
            model: "Qwen3-0.6B-Q4_K_M.gguf",
            config: "gpu",
            scope: DeviceScope::Any,
            matcher: DefectMatch::MixedPhase {
                phase: "decode",
                linear_math: &["F32", "Int8/b32"],
            },
            note: "exact F32 + Int8/b32 decode mix",
        }];

        let int8_act = Act::Int8 {
            quant: Q8_PLAIN,
            fused: false,
        };
        let exact_mix_report = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, int8_act, "native_gemm_mmq_q4k"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k_rm2_reg"),
                linear_tag(Phase::Decode, 1, int8_act, "native_mmv_mrow_q4k"),
            ],
            &[],
            &[],
        );
        let scores = make_scored(1.50, 1.50, 1.50, 1e-4, 1e-4, 1e-4, None);
        let verdict = evaluate_prompt(&exact_mix_report, &scores, &scores, None, None);
        assert!(verdict.is_fail());

        let rep = evaluate_run(
            &table,
            "Qwen3-0.6B-Q4_K_M.gguf",
            "gpu",
            &RunEnv::coopmat(),
            &[(0, verdict)],
            &[],
        );
        assert_eq!(rep.matched_known.len(), 1);
        assert!(rep.matched_known[0]
            .summary()
            .contains("known, B-PRECISION-MIXED"));
        assert!(
            rep.unexpected_failures.is_empty(),
            "{:?}",
            rep.unexpected_failures
        );
        assert!(rep.stale_defects.is_empty(), "{:?}", rep.stale_defects);

        // A DIFFERENT mix (adding F16-operand into decode) must NOT match and must trigger both an
        // unexpected failure AND staleness on the original entry.
        let different_mix_report = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, int8_act, "native_gemm_mmq_q4k"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k_rm2_reg"),
                linear_tag(Phase::Decode, 1, Act::F16, "native_gemm_warp_q4k"),
                linear_tag(Phase::Decode, 2, int8_act, "native_mmv_mrow_q4k"),
            ],
            &[],
            &[],
        );
        let verdict_diff = evaluate_prompt(&different_mix_report, &scores, &scores, None, None);
        let rep_diff = evaluate_run(
            &table,
            "Qwen3-0.6B-Q4_K_M.gguf",
            "gpu",
            &RunEnv::coopmat(),
            &[(0, verdict_diff)],
            &[],
        );
        assert!(rep_diff.matched_known.is_empty());
        assert_eq!(rep_diff.unexpected_failures.len(), 1);
        assert_eq!(rep_diff.stale_defects.len(), 1);
    }

    /// With per-row limits the failing row with the largest ratio is not always the one with the
    /// largest KL: a defect's `max_measured` must hold the largest failing KL, so the larger
    /// failure cannot hide behind a row that merely failed by more of its own limit.
    #[test]
    fn known_numeric_defect_is_held_to_the_largest_failing_row_under_per_row_floors() {
        use crate::tolerance::order_floor::OrderFloor;
        use infr_cpu::emulation::SumOrder;
        let table = [KnownDefect {
            id: "test-decode-kl",
            backlog: "B-PLAN23-S7-FINDINGS",
            model: "Qwen3-0.6B-Q4_K_M.gguf",
            config: "gpu-kv-q8-float",
            scope: DeviceScope::CoopmatOnly,
            matcher: DefectMatch::Numeric {
                phase: "decode",
                metric: "kl_max",
                max_measured: 7.0e-3,
            },
            note: "bounded kl_max",
        }];
        let f32_report = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            ],
            &[],
            &[],
        );
        let rows = |kls: &[(usize, f64)]| {
            let mut rs = RunScore::new(0.25);
            for i in 0..20 {
                let kl = kls.iter().find(|&&(p, _)| p == i).map_or(0.0, |&(_, k)| k);
                rs.add(
                    i,
                    &RowScore {
                        kl,
                        topk_cos: 1.0,
                        logit_dev: 0.0,
                        top1_agrees: true,
                        margin: 1.0,
                        ref_top1_rank: 0,
                    },
                );
            }
            rs
        };
        let scored = |kls: &[(usize, f64)]| Scored {
            first: make_run_score(2, 0.0, 0.25, None),
            prefill: make_run_score(20, 0.0, 0.25, None),
            decode: rows(kls),
        };
        let off = scored(&[]);
        // Row 0 has no floor and fails at 6.0e-3 (the larger ratio); row 1's floor is 8.0e-3 and
        // it fails at `row_1`, the larger KL.
        let order_floor = OrderFloor::from_pairs([(
            (SumOrder::Forward, SumOrder::Reversed),
            &scored(&[(1, 8.0e-3)]),
        )]);
        let report = |row_1: f64| {
            let gpu = scored(&[(0, 6.0e-3), (1, row_1)]);
            let v = evaluate_prompt(&f32_report, &gpu, &off, None, Some(&order_floor));
            evaluate_run(
                &table,
                "Qwen3-0.6B-Q4_K_M.gguf",
                "gpu-kv-q8-float",
                &RunEnv::coopmat(),
                &[(0, v)],
                &[],
            )
        };
        // 9.0e-3 is over the defect's 7.0e-3 ceiling and over row 1's floor: not excused.
        let worse = report(9.0e-3);
        assert!(worse.matched_known.is_empty(), "{:?}", worse.matched_known);
        assert!(
            worse
                .unexpected_failures
                .iter()
                .any(|f| f.contains("kl_max")),
            "{:?}",
            worse.unexpected_failures
        );
        // Row 1 at 6.5e-3 passes on its floor, so only row 0 fails, at 6.0e-3: within the ceiling.
        let within = report(6.5e-3);
        assert_eq!(
            within.matched_known.len(),
            1,
            "{:?}",
            within.unexpected_failures
        );
    }

    #[test]
    fn known_numeric_defect_matches_within_ceiling_and_fails_worse_regression() {
        let table = [
            KnownDefect {
                id: "test-decode-kl",
                backlog: "B-PLAN23-S7-FINDINGS",
                model: "Qwen3-0.6B-Q4_K_M.gguf",
                config: "gpu-kv-q8-float",
                scope: DeviceScope::CoopmatOnly,
                matcher: DefectMatch::Numeric {
                    phase: "decode",
                    metric: "kl_max",
                    max_measured: 7.0e-3,
                },
                note: "bounded kl_max",
            },
            KnownDefect {
                id: "test-prefill-top1",
                backlog: "B-PLAN23-S7-FINDINGS",
                model: "gemma-3-1b-it-Q4_K_M.gguf",
                config: "gpu",
                scope: DeviceScope::NoCoopmatOnly,
                matcher: DefectMatch::Numeric {
                    phase: "prefill",
                    metric: "top1",
                    max_measured: 1.80,
                },
                note: "bounded top1 widest_miss",
            },
        ];

        // 1. kl_max within ceiling (6.0e-3 <= 7.0e-3, over F32 bound 5.0e-5) -> matched.
        let f32_report = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            ],
            &[],
            &[],
        );
        let off = make_scored(0.25, 0.25, 0.25, 0.0, 0.0, 0.0, None);
        // Set decode kl_max = 6.0e-3, keep kl_mean tiny by putting kl only at row 0? Instead set
        // offset kl_mean high enough that only kl_max fails!
        let mut gpu_in = make_scored(0.25, 0.25, 0.25, 1e-6, 1e-6, 0.0, None);
        gpu_in.decode = RunScore::new(0.25);
        gpu_in.decode.add(
            0,
            &RowScore {
                kl: 6.0e-3,
                topk_cos: 1.0,
                logit_dev: 0.0,
                top1_agrees: true,
                margin: 1.0,
                ref_top1_rank: 0,
            },
        );
        for i in 1..20 {
            gpu_in.decode.add(
                i,
                &RowScore {
                    kl: 0.0,
                    topk_cos: 1.0,
                    logit_dev: 0.0,
                    top1_agrees: true,
                    margin: 1.0,
                    ref_top1_rank: 0,
                },
            );
        }
        // Offset kl_mean = 2e-4 -> kl_mean bound = 5e-4 > measured 3e-4, while kl_max bound =
        // 5e-4 < measured 6.0e-3!
        let mut off_kv = off.clone();
        off_kv.decode = make_run_score(20, 2.0e-4, 0.25, None);
        let v_in = evaluate_prompt(&f32_report, &gpu_in, &off_kv, None, None);
        let rep_in = evaluate_run(
            &table,
            "Qwen3-0.6B-Q4_K_M.gguf",
            "gpu-kv-q8-float",
            &RunEnv::coopmat(),
            &[(0, v_in)],
            &[],
        );
        assert_eq!(rep_in.matched_known.len(), 1);
        assert!(
            rep_in.unexpected_failures.is_empty(),
            "{:?}",
            rep_in.unexpected_failures
        );
        assert!(rep_in.stale_defects.is_empty());

        // Worse kl_max regression (9.0e-3 > 7.0e-3) MUST fail loudly!
        let mut gpu_worse = gpu_in.clone();
        gpu_worse.decode = RunScore::new(0.25);
        gpu_worse.decode.add(
            0,
            &RowScore {
                kl: 9.0e-3,
                topk_cos: 1.0,
                logit_dev: 0.0,
                top1_agrees: true,
                margin: 1.0,
                ref_top1_rank: 0,
            },
        );
        for i in 1..20 {
            gpu_worse.decode.add(
                i,
                &RowScore {
                    kl: 0.0,
                    topk_cos: 1.0,
                    logit_dev: 0.0,
                    top1_agrees: true,
                    margin: 1.0,
                    ref_top1_rank: 0,
                },
            );
        }
        let v_worse = evaluate_prompt(&f32_report, &gpu_worse, &off_kv, None, None);
        let rep_worse = evaluate_run(
            &table,
            "Qwen3-0.6B-Q4_K_M.gguf",
            "gpu-kv-q8-float",
            &RunEnv::coopmat(),
            &[(0, v_worse)],
            &[],
        );
        assert!(rep_worse.matched_known.is_empty());
        assert!(
            rep_worse
                .unexpected_failures
                .iter()
                .any(|f| f.contains("kl_max")),
            "{:?}",
            rep_worse.unexpected_failures
        );

        // 2. top1 widest_miss within ceiling (1.682 <= 1.80) -> matched; worse (2.10 > 1.80) ->
        //    unexpected failure.
        let int8_act = Act::Int8 {
            quant: Q8_PLAIN,
            fused: false,
        };
        let int8_report = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, int8_act, "native_gemm_mmq_q4k"),
                linear_tag(Phase::Decode, 0, int8_act, "native_mmv_mrow_q4k"),
            ],
            &[],
            &[],
        );
        let off_i8 = make_scored(1.50, 1.50, 1.50, 1e-3, 1e-3, 1e-3, None);
        let gpu_t1_ok = make_scored(1.50, 1.50, 1.50, 1e-3, 1e-3, 1e-3, Some(1.682));
        let v_t1_ok = evaluate_prompt(&int8_report, &gpu_t1_ok, &off_i8, None, None);
        let rep_t1_ok = evaluate_run(
            &table,
            "gemma-3-1b-it-Q4_K_M.gguf",
            "gpu",
            &RunEnv::no_coopmat(),
            &[(2, v_t1_ok)],
            &[],
        );
        assert_eq!(rep_t1_ok.matched_known.len(), 1);
        assert!(rep_t1_ok.unexpected_failures.is_empty());
        assert!(rep_t1_ok.stale_defects.is_empty());

        let gpu_t1_worse = make_scored(1.50, 1.50, 1.50, 1e-3, 1e-3, 1e-3, Some(2.10));
        let v_t1_worse = evaluate_prompt(&int8_report, &gpu_t1_worse, &off_i8, None, None);
        let rep_t1_worse = evaluate_run(
            &table,
            "gemma-3-1b-it-Q4_K_M.gguf",
            "gpu",
            &RunEnv::no_coopmat(),
            &[(2, v_t1_worse)],
            &[],
        );
        assert!(rep_t1_worse.matched_known.is_empty());
        assert!(
            rep_t1_worse
                .unexpected_failures
                .iter()
                .any(|f| f.contains("top-1")),
            "{:?}",
            rep_t1_worse.unexpected_failures
        );

        // 3. Non-finite measured values (`NaN` and `INFINITY`) must NEVER match a Numeric ceiling.
        for bad_val in [f64::NAN, f64::INFINITY] {
            let bad_verdict = ShadowVerdict::Fail {
                phases: Vec::new(),
                routing: None,
                reasons: vec![format!("decode [KV8]: kl_max {bad_val} over bound")],
                structured_failures: vec![ShadowFailure::Numeric {
                    phase: "decode",
                    metric: "kl_max",
                    measured: bad_val,
                    message: format!("decode [KV8]: kl_max {bad_val} over bound"),
                }],
            };
            let rep_bad = evaluate_run(
                &table,
                "Qwen3-0.6B-Q4_K_M.gguf",
                "gpu-kv-q8-float",
                &RunEnv::coopmat(),
                &[(0, bad_verdict)],
                &[],
            );
            assert!(
                rep_bad.matched_known.is_empty(),
                "non-finite {bad_val} must never match a numeric known defect"
            );
            assert_eq!(rep_bad.unexpected_failures.len(), 1);
            assert_eq!(rep_bad.stale_defects.len(), 1);
        }
    }

    #[test]
    fn known_not_emulated_defect_matches_reason_and_rejects_other_refusals() {
        let table = [KnownDefect {
            id: "test-conflict",
            backlog: "B-EMULATION-S3B-GAPS",
            model: "synthetic-f16",
            config: "gpu-ub32",
            scope: DeviceScope::CoopmatOnly,
            matcher: DefectMatch::NotEmulated {
                reason_contains: "conflicted op",
            },
            note: "ub32 conflict",
        }];

        let ok = evaluate_run(
            &table,
            "synthetic-f16",
            "gpu-ub32",
            &RunEnv::coopmat(),
            &[(
                1,
                ShadowVerdict::NotEmulated("the report is refused: 13 conflicted ops".into()),
            )],
            &[],
        );
        assert_eq!(ok.matched_known.len(), 1);
        assert!(ok.matched_known[0]
            .summary()
            .contains("known, B-EMULATION-S3B-GAPS"));
        assert!(ok.unexpected_failures.is_empty());
        assert!(ok.stale_defects.is_empty());

        // Different refusal reason must NOT match!
        let other = evaluate_run(
            &table,
            "synthetic-f16",
            "gpu-ub32",
            &RunEnv::coopmat(),
            &[(
                1,
                ShadowVerdict::NotEmulated("the report is refused: 1 untagged dispatch".into()),
            )],
            &[],
        );
        assert!(other.matched_known.is_empty());
        assert_eq!(other.unexpected_not_emulated.len(), 1);
        assert_eq!(other.unexpected_failures.len(), 1);
        assert_eq!(other.stale_defects.len(), 1);
    }

    #[test]
    fn fixed_run_triggers_stale_known_defect_failure() {
        let table = [KnownDefect {
            id: "test-fixed-mix",
            backlog: "B-PRECISION-MIXED",
            model: "Bonsai-1.7B-Q1_0.gguf",
            config: "gpu",
            scope: DeviceScope::CoopmatOnly,
            matcher: DefectMatch::MixedPhase {
                phase: "prefill",
                linear_math: &["F32", "F16-operand"],
            },
            note: "previously mixed",
        }];

        let clean_report = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F16, "native_gemm_q1_0"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q1_0"),
            ],
            &[],
            &[],
        );
        let scores = make_scored(0.25, 0.25, 0.25, 1e-6, 1e-6, 1e-6, None);
        let pass = evaluate_prompt(&clean_report, &scores, &scores, None, None);
        assert!(pass.is_pass());

        let rep = evaluate_run(
            &table,
            "Bonsai-1.7B-Q1_0.gguf",
            "gpu",
            &RunEnv::coopmat(),
            &[(0, pass)],
            &[],
        );
        assert!(rep.matched_known.is_empty());
        assert!(rep.unexpected_failures.is_empty());
        assert_eq!(rep.stale_defects.len(), 1);
        assert_eq!(rep.stale_defects[0].id, "test-fixed-mix");
        assert!(rep.stale_defects[0].summary().contains("B-PRECISION-MIXED"));
    }

    #[test]
    fn device_scoped_defect_is_not_stale_on_other_device_class() {
        let table = [
            KnownDefect {
                id: "coopmat-only-defect",
                backlog: "B-PLAN23-S7-FINDINGS",
                model: "Bonsai-1.7B-Q1_0.gguf",
                config: "gpu",
                scope: DeviceScope::CoopmatOnly,
                matcher: DefectMatch::MixedPhase {
                    phase: "prefill",
                    linear_math: &["F32", "F16-operand"],
                },
                note: "coopmat only",
            },
            KnownDefect {
                id: "nocoopmat-only-defect",
                backlog: "B-PLAN23-S7-FINDINGS",
                model: "Bonsai-1.7B-Q1_0.gguf",
                config: "gpu",
                scope: DeviceScope::NoCoopmatOnly,
                matcher: DefectMatch::Numeric {
                    phase: "prefill",
                    metric: "kl_max",
                    max_measured: 1e-2,
                },
                note: "no-coopmat only",
            },
        ];

        let clean_report = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F32, "native_q1_0"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q1_0"),
            ],
            &[],
            &[],
        );
        let scores = make_scored(0.25, 0.25, 0.25, 1e-6, 1e-6, 1e-6, None);
        let pass = evaluate_prompt(&clean_report, &scores, &scores, None, None);

        // On NoCoopmat: CoopmatOnly is NOT stale, only NoCoopmatOnly is stale.
        let rep_nc = evaluate_run(
            &table,
            "Bonsai-1.7B-Q1_0.gguf",
            "gpu",
            &RunEnv::no_coopmat(),
            &[(0, pass.clone())],
            &[],
        );
        assert_eq!(rep_nc.stale_defects.len(), 1);
        assert_eq!(rep_nc.stale_defects[0].id, "nocoopmat-only-defect");

        // On Coopmat: NoCoopmatOnly is NOT stale, only CoopmatOnly is stale.
        let rep_cm = evaluate_run(
            &table,
            "Bonsai-1.7B-Q1_0.gguf",
            "gpu",
            &RunEnv::coopmat(),
            &[(0, pass)],
            &[],
        );
        assert_eq!(rep_cm.stale_defects.len(), 1);
        assert_eq!(rep_cm.stale_defects[0].id, "coopmat-only-defect");

        // Targeted RDNA3 / RADV entries are NOT stale on Intel Xe1, NVIDIA MX550, AMD Windows, or
        // RDNA4.
        let xe1 = RunEnv {
            has_f16_coopmat: false,
            float_coopmat: true,
            has_i8_dot: true,
            arch: Some("IntelXe1"),
            driver: Some("INTEL_OPEN_SOURCE_MESA".into()),
        };
        let win_rdna3 = RunEnv {
            has_f16_coopmat: true,
            float_coopmat: true,
            has_i8_dot: true,
            arch: Some("AmdRdna3"),
            driver: Some("AMD_PROPRIETARY".into()),
        };
        let rdna4 = RunEnv {
            has_f16_coopmat: true,
            float_coopmat: false,
            has_i8_dot: true,
            arch: Some("AmdRdna4"),
            driver: Some("MESA_RADV".into()),
        };
        let pass_clean = evaluate_prompt(&clean_report, &scores, &scores, None, None);
        let rep_xe1 = evaluate_default_run(
            "gemma-3-1b-it-Q4_K_M.gguf",
            "gpu",
            &xe1,
            &[(0, pass_clean.clone())],
            &[],
        );
        // The Xe1 run passes, so exactly the entries scoped to it are applicable and stale; a
        // RADV-scoped entry leaking in, or a `gpu`-config Xe1 entry going missing, both change
        // this list.
        let mut stale_xe1: Vec<&str> = rep_xe1.stale_defects.iter().map(|s| s.id).collect();
        stale_xe1.sort_unstable();
        assert_eq!(
            stale_xe1,
            [
                "gemma3-1b-gpu-int8-decode-kl-max-xe1",
                "gemma3-1b-gpu-int8-decode-kl-mean-xe1",
                "gemma3-1b-gpu-int8-decode-mixed-xe1",
            ],
            "staleness on Intel Xe1 ANV must cover exactly its own entries, never the \
             RADV-scoped ones: {:?}",
            rep_xe1.stale_defects
        );
        let rep_win_rdna3 = evaluate_default_run(
            "Qwen3-1.7B-Q4_K_M.gguf",
            "gpu",
            &win_rdna3,
            &[(0, pass_clean.clone())],
            &[],
        );
        assert!(
            rep_win_rdna3.stale_defects.is_empty(),
            "RADV-scoped Qwen3-1.7B Int8 entries must not be stale on AMD_PROPRIETARY RDNA3: {:?}",
            rep_win_rdna3.stale_defects
        );
        let rep_rdna4 = evaluate_default_run(
            "Qwen3-0.6B-Q4_K_M.gguf",
            "gpu-kv-q8-float",
            &rdna4,
            &[(0, pass_clean)],
            &[],
        );
        assert!(
            rep_rdna4.stale_defects.is_empty(),
            "RDNA3 WMMA KV8 defect must not be stale on RDNA4: {:?}",
            rep_rdna4.stale_defects
        );

        // Metal (`precision: None` -> `check_known_defects = false`) skips Vulkan defect staleness.
        let metal = ShadowRunOutcome::finalize_for(
            "exl3-qwen3-0.6b-3.0bpw",
            "gpu",
            None,
            vec![(
                0,
                ShadowVerdict::NotEmulated("the run reported no precision".into()),
            )],
            true,
            false,
        );
        assert!(
            metal.known_defects.stale_defects.is_empty(),
            "Metal precision: None must skip Vulkan defect staleness: {:?}",
            metal.known_defects.stale_defects
        );
        assert!(
            metal.known_defects.unexpected_failures.is_empty(),
            "{:?}",
            metal.known_defects.unexpected_failures
        );
    }

    /// The cells the office machine's two GPUs actually reported (B-PLAN23-S7-FINDINGS,
    /// office-infr, 2026-12-12), replayed through the real table. Every cell must match its
    /// entry: a ceiling below the measurement, a mistyped scope string or a missing entry fails
    /// here, where the table-with-shadow gate mode would only log an `UNEXPECTED:` line.
    #[test]
    fn the_office_machine_cells_are_all_accounted_for() {
        let model = "gemma-3-1b-it-Q4_K_M.gguf";
        let xe1 = RunEnv {
            has_f16_coopmat: false,
            float_coopmat: true,
            has_i8_dot: true,
            arch: Some("IntelXe1"),
            driver: Some("INTEL_OPEN_SOURCE_MESA".into()),
        };
        let mx550 = RunEnv {
            has_f16_coopmat: false,
            float_coopmat: true,
            has_i8_dot: true,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY".into()),
        };

        fn mixed_decode() -> ShadowFailure {
            mixed_failure("decode", F32_INT8)
        }
        fn accounted(
            model: &str,
            config: &str,
            env: &RunEnv,
            prompts: &[(usize, Vec<ShadowFailure>)],
        ) {
            let verdicts: Vec<(usize, ShadowVerdict)> = prompts
                .iter()
                .map(|(pi, structured_failures)| {
                    (
                        *pi,
                        ShadowVerdict::Fail {
                            phases: Vec::new(),
                            routing: None,
                            reasons: Vec::new(),
                            structured_failures: structured_failures.clone(),
                        },
                    )
                })
                .collect();
            let report = evaluate_default_run(model, config, env, &verdicts, &[]);
            assert!(
                report.unexpected_failures.is_empty(),
                "{config} on {env:?}: an observed cell matched no entry: {:?}",
                report.unexpected_failures
            );
            assert!(
                report.stale_defects.is_empty(),
                "{config} on {env:?}: an applicable entry never matched: {:?}",
                report.stale_defects
            );
        }

        for config in ["gpu", "gpu-ub32"] {
            accounted(
                model,
                config,
                &xe1,
                &[
                    (0, vec![mixed_decode()]),
                    (
                        1,
                        vec![
                            numeric("decode", "kl_max", 6.3592e-2),
                            numeric("decode", "kl_mean", 9.6546e-3),
                            mixed_decode(),
                        ],
                    ),
                    (2, vec![mixed_decode()]),
                ],
            );
            accounted(
                model,
                config,
                &mx550,
                &[
                    (
                        0,
                        vec![numeric("decode", "kl_max", 1.5125e-2), mixed_decode()],
                    ),
                    (1, vec![mixed_decode()]),
                    (
                        2,
                        vec![
                            numeric("first", "kl_max", 8.7616e-1),
                            numeric("first", "kl_mean", 6.2322e-1),
                            numeric("first", "top1", 1.586),
                            numeric("prefill", "top1", 1.682),
                            mixed_decode(),
                        ],
                    ),
                ],
            );
        }
    }

    /// The office-infr entries are keyed to their own hardware. Widening one scope — to `Any`,
    /// or by dropping `coopmat`/`arch`/`driver` — would excuse the same mixing on a device whose
    /// cells the replay test does not replay, where the live gate only logs an unexpected line.
    /// Every new entry must apply to its own device and to none of the foreign ones.
    #[test]
    fn the_office_machine_entries_stay_scoped_to_their_devices() {
        let xe1 = RunEnv {
            has_f16_coopmat: false,
            float_coopmat: true,
            has_i8_dot: true,
            arch: Some("IntelXe1"),
            driver: Some("INTEL_OPEN_SOURCE_MESA".into()),
        };
        let mx550 = RunEnv {
            has_f16_coopmat: false,
            float_coopmat: true,
            has_i8_dot: true,
            arch: Some("NvidiaPreTuring"),
            driver: Some("NVIDIA_PROPRIETARY".into()),
        };
        // The same vendors' other parts, and the RADV/Windows devices whose own cells other
        // entries cover.
        let foreign = [
            (
                "RDNA3 XTX RADV",
                RunEnv {
                    has_f16_coopmat: true,
                    float_coopmat: true,
                    has_i8_dot: true,
                    arch: Some("AmdRdna3"),
                    driver: Some("MESA_RADV".into()),
                },
            ),
            (
                "RDNA2 Raphael RADV",
                RunEnv {
                    has_f16_coopmat: false,
                    float_coopmat: true,
                    has_i8_dot: true,
                    arch: Some("AmdRdna2"),
                    driver: Some("MESA_RADV".into()),
                },
            ),
            (
                "RDNA3 AMD Windows",
                RunEnv {
                    has_f16_coopmat: true,
                    float_coopmat: true,
                    has_i8_dot: true,
                    arch: Some("AmdRdna3"),
                    driver: Some("AMD_PROPRIETARY".into()),
                },
            ),
            (
                "RDNA4 RADV",
                RunEnv {
                    has_f16_coopmat: true,
                    float_coopmat: false,
                    has_i8_dot: true,
                    arch: Some("AmdRdna4"),
                    driver: Some("MESA_RADV".into()),
                },
            ),
            (
                "Xe2 ANV",
                RunEnv {
                    has_f16_coopmat: false,
                    float_coopmat: true,
                    has_i8_dot: true,
                    arch: Some("IntelXe2"),
                    driver: Some("INTEL_OPEN_SOURCE_MESA".into()),
                },
            ),
            (
                "Xe1 Windows proprietary",
                RunEnv {
                    has_f16_coopmat: false,
                    float_coopmat: true,
                    has_i8_dot: true,
                    arch: Some("IntelXe1"),
                    driver: Some("INTEL_PROPRIETARY_WINDOWS".into()),
                },
            ),
            (
                "Ampere proprietary",
                RunEnv {
                    has_f16_coopmat: true,
                    float_coopmat: true,
                    has_i8_dot: true,
                    arch: Some("NvidiaAmpere"),
                    driver: Some("NVIDIA_PROPRIETARY".into()),
                },
            ),
        ];
        let mut checked = 0;
        for defect in KNOWN_DEFECTS {
            let DeviceScope::Targeted {
                coopmat,
                i8_dot,
                arch,
                driver,
                ..
            } = defect.scope
            else {
                continue;
            };
            let Some(arch) = arch else { continue };
            if !matches!(arch, "IntelXe1" | "NvidiaPreTuring") {
                continue;
            }
            checked += 1;
            // The arch+driver pair is what keys these entries to a device: a dropped field
            // silently widens the entry to a whole vendor, which no live run here would show.
            assert_eq!(
                coopmat,
                Some(false),
                "{} must keep its coopmat class",
                defect.id
            );
            assert!(i8_dot.is_some(), "{} must keep its i8_dot class", defect.id);
            assert!(driver.is_some(), "{} must keep its driver", defect.id);
            let own = if arch == "IntelXe1" { &xe1 } else { &mx550 };
            assert!(
                defect.scope.matches(own),
                "{} must apply to its own device",
                defect.id
            );
            for (label, env) in &foreign {
                assert!(
                    !defect.scope.matches(env),
                    "{} must not apply on {label}: {:?}",
                    defect.id,
                    defect.scope
                );
            }
        }
        assert_eq!(checked, 18, "every office-infr entry must be checked");
    }

    fn numeric(phase: &'static str, metric: &'static str, measured: f64) -> ShadowFailure {
        ShadowFailure::Numeric {
            phase,
            metric,
            measured,
            message: format!("{phase} {metric} {measured:e}"),
        }
    }

    fn mixed_failure(phase: &'static str, linear_math: &[Math]) -> ShadowFailure {
        ShadowFailure::MixedPhase {
            phase,
            linear_math: linear_math.to_vec(),
            message: format!("{phase} mixes {linear_math:?}"),
        }
    }

    const F32_INT8: &[Math] = &[Math::F32, Math::Int8(Int8Act::Block32)];
    const F32_F16: &[Math] = &[Math::F32, Math::F16Operand];
    const F16_INT8: &[Math] = &[Math::F16Operand, Math::Int8(Int8Act::Block32)];
    const F32_F16_INT8: &[Math] = &[Math::F32, Math::F16Operand, Math::Int8(Int8Act::Block32)];

    /// The environment a live run of gate configuration `config` reports on a device with
    /// `device`'s capabilities: the configuration's own edit applied to a default engine
    /// configuration, read back through the switches the backend folds into the three flags,
    /// never guessed from the name. `has_f16_coopmat` needs `kernels.vulkan.f16`,
    /// `kernels.vulkan.coopmat` and not `kernels.vulkan.force_wave64` (the backend's
    /// `f16_coopmat_usable`); `has_i8_dot` needs `kernels.vulkan.i8_dot`. `float_coopmat` is the
    /// device's resolved tuning value unless the configuration pins `gemm.float_coopmat`, read
    /// with the resolver's own boolean parser. The `gemm.cm8` tuning pin, which picks the coopmat
    /// tile shape, is not mirrored: no gate configuration sets it. A device that is natively
    /// wave64 is already in `device`'s flags.
    fn run_env_for(config: &str, device: &RunEnv) -> RunEnv {
        let mut engine = EngineConfig::default();
        (gpu_config(config).expect("a GPU_CONFIGS name").edit)(&mut engine);
        let vulkan = &engine.kernels.vulkan;
        RunEnv {
            has_f16_coopmat: device.has_f16_coopmat
                && vulkan.f16
                && vulkan.coopmat
                && !vulkan.force_wave64,
            // A configuration that pins `gemm.float_coopmat` wins over the device's tuning row,
            // as in the backend; otherwise the device's resolved value (false on RDNA4 RADV).
            float_coopmat: vulkan
                .tune
                .value_for("gemm.float_coopmat")
                .map_or(device.float_coopmat, |v| {
                    infr_vulkan::tuning::parse_bool(v).expect("a boolean pin")
                }),
            has_i8_dot: device.has_i8_dot && vulkan.i8_dot,
            ..device.clone()
        }
    }

    /// The refusal every `qwen35-0.8b` run printed on the RX 9060 XT.
    const NO_LINEAR: &str =
        "the table refuses the run: cpu backend: the emulated GPU run filed no \
         Linear at Prefill op 2 of graph fe8b76e00a54f0fa: the CPU built another graph than the \
         GPU ran";

    /// What one prompt of a replayed RX 9060 XT run reported: the failures of its shadow verdict,
    /// or a refusal that is the verdict's whole content.
    enum Cell {
        Fail(Vec<ShadowFailure>),
        NotEmulated(&'static str),
    }

    /// Every non-PASS cell the RX 9060 XT (RDNA4, RADV, Mesa 26.3.1) reported in the S7 shadow
    /// sweep of 2026-12-12 (`B-PLAN23-S7-FINDINGS`, "linux-9060xt"), replayed through the real
    /// table, the cells existing entries cover included. Each `(model, config)` is one run:
    /// every cell must match an entry and every entry applicable to it must match a cell. Every
    /// other entry that applies to the card must also have been hit, except those of a model
    /// the run skipped, or the replay is missing a run.
    /// The `lfm3-f16` and `synthetic-f16` cells are not replayed: on RDNA4 RADV the
    /// `radv-rdna4-float-coopmat-off` tuning row runs F16 prefill on the fma GEMM, which is F32
    /// linear math and passes.
    #[test]
    fn the_rx_9060_xt_cells_are_all_accounted_for() {
        let rdna4 = RunEnv {
            has_f16_coopmat: true,
            float_coopmat: false,
            has_i8_dot: true,
            arch: Some("AmdRdna4"),
            driver: Some("MESA_RADV".into()),
        };
        let bonsai = "Bonsai-1.7B-Q1_0.gguf";
        let ernie = "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf";
        let gemma3 = "gemma-3-1b-it-Q4_K_M.gguf";
        let lfm3_q4 = "LFM3-1.7B-Q4_K_M.gguf";
        let qwen3_06 = "Qwen3-0.6B-Q4_K_M.gguf";
        let qwen3_17 = "Qwen3-1.7B-Q4_K_M.gguf";
        let qwen35 = "Qwen3.5-0.8B-Q4_K_M.gguf";
        let dec = || Cell::Fail(vec![mixed_failure("decode", F32_INT8)]);
        let pre = |math| Cell::Fail(vec![mixed_failure("prefill", math)]);
        let pre_dec = |math| {
            Cell::Fail(vec![
                mixed_failure("prefill", math),
                mixed_failure("decode", F32_INT8),
            ])
        };

        type Run = (&'static str, &'static str, Vec<(usize, Cell)>);
        let mut runs: Vec<Run> = vec![
            (ernie, "gpu", vec![(0, dec()), (1, dec()), (2, dec())]),
            (
                ernie,
                "gpu-ub32",
                vec![
                    (0, dec()),
                    (1, Cell::NotEmulated("109 conflicted ops")),
                    (2, dec()),
                ],
            ),
            (
                lfm3_q4,
                "gpu",
                vec![
                    (0, pre_dec(F32_F16_INT8)),
                    (1, pre_dec(F32_F16)),
                    (2, pre_dec(F32_F16)),
                ],
            ),
            (
                lfm3_q4,
                "gpu-ub32",
                vec![
                    (0, pre_dec(F32_F16_INT8)),
                    (1, Cell::NotEmulated("119 conflicted ops")),
                    (2, pre_dec(F32_F16)),
                ],
            ),
            (
                qwen3_17,
                "gpu",
                vec![(0, pre_dec(F16_INT8)), (1, dec()), (2, dec())],
            ),
            (
                qwen3_17,
                "gpu-ub32",
                vec![
                    (0, pre_dec(F16_INT8)),
                    (1, Cell::NotEmulated("169 conflicted ops")),
                    (2, dec()),
                ],
            ),
            (
                qwen3_17,
                "gpu-float-ub32",
                vec![(1, Cell::NotEmulated("169 conflicted ops"))],
            ),
            (qwen3_06, "gpu", vec![(0, dec()), (1, dec()), (2, dec())]),
            (
                qwen3_06,
                "gpu-ub32",
                vec![
                    (0, dec()),
                    (1, Cell::NotEmulated("169 conflicted ops")),
                    (2, dec()),
                ],
            ),
            (
                qwen3_06,
                "gpu-float-ub32",
                vec![(1, Cell::NotEmulated("169 conflicted ops"))],
            ),
            (
                gemma3,
                "gpu",
                vec![(0, pre_dec(F16_INT8)), (1, dec()), (2, dec())],
            ),
            (
                gemma3,
                "gpu-ub32",
                vec![(0, pre_dec(F16_INT8)), (1, dec()), (2, dec())],
            ),
        ];
        for config in ["gpu", "gpu-ub32", "gpu-float-static"] {
            runs.push((
                bonsai,
                config,
                vec![(0, pre(F32_F16)), (1, pre(F32_F16)), (2, pre(F32_F16))],
            ));
        }
        for config in ["gpu-float", "gpu-float-ub32", "gpu-float-static"] {
            runs.push((
                lfm3_q4,
                config,
                vec![
                    (
                        0,
                        Cell::Fail(vec![
                            numeric("first", "kl_mean", 2.8232e-5),
                            mixed_failure("prefill", F32_F16),
                        ]),
                    ),
                    (1, pre(F32_F16)),
                    (2, pre(F32_F16)),
                ],
            ));
        }
        for config in [
            "gpu",
            "gpu-ub32",
            "gpu-float",
            "gpu-float-ub32",
            "gpu-float-static",
        ] {
            let p1 = if config.ends_with("ub32") {
                Cell::NotEmulated("127 conflicted ops")
            } else {
                Cell::NotEmulated(NO_LINEAR)
            };
            runs.push((
                qwen35,
                config,
                vec![
                    (0, Cell::NotEmulated(NO_LINEAR)),
                    (1, p1),
                    (2, Cell::NotEmulated(NO_LINEAR)),
                ],
            ));
        }

        let mut hit_ids = BTreeSet::new();
        for (model, config, prompts) in runs {
            let env = &run_env_for(config, &rdna4);
            let verdicts: Vec<(usize, ShadowVerdict)> = prompts
                .into_iter()
                .map(|(pi, cell)| {
                    let verdict = match cell {
                        Cell::NotEmulated(reason) => ShadowVerdict::NotEmulated(reason.into()),
                        Cell::Fail(structured_failures) => ShadowVerdict::Fail {
                            phases: Vec::new(),
                            routing: None,
                            reasons: Vec::new(),
                            structured_failures,
                        },
                    };
                    (pi, verdict)
                })
                .collect();
            let report = evaluate_default_run(model, config, env, &verdicts, &[]);
            assert!(
                report.unexpected_failures.is_empty(),
                "{model} {config}: a cell matched no entry: {:?}",
                report.unexpected_failures
            );
            assert!(
                report.stale_defects.is_empty(),
                "{model} {config}: an applicable entry never matched: {:?}",
                report.stale_defects
            );
            hit_ids.extend(report.matched_known.iter().map(|m| m.id));
        }
        // Every entry that applies to the card must have been reached: a replay that skips a run
        // passes the two checks above vacuously. The EXL3 model is not cached on this machine.
        for defect in KNOWN_DEFECTS {
            if defect.scope.matches(&run_env_for(defect.config, &rdna4))
                && defect.model != "exl3-qwen3-0.6b-3.0bpw"
            {
                assert!(
                    hit_ids.contains(defect.id),
                    "{} applies to the RX 9060 XT but no replayed cell matched it",
                    defect.id
                );
            }
        }
    }

    /// `synthetic-f16-gpu-ub32-tail-conflict` lives in the float coopmat GEMMs: it applies where
    /// those run on coopmat, and not on RDNA4 RADV, whose tuning row turns `gemm.float_coopmat`
    /// off so the F16 GEMM is the fma one.
    #[test]
    fn the_synthetic_f16_tail_conflict_follows_the_float_coopmat_setting() {
        let defect = KNOWN_DEFECTS
            .iter()
            .find(|d| d.id == "synthetic-f16-gpu-ub32-tail-conflict")
            .expect("the entry exists");
        let env = |coopmat, float_coopmat, arch, driver: &str| RunEnv {
            has_f16_coopmat: coopmat,
            float_coopmat,
            has_i8_dot: true,
            arch: Some(arch),
            driver: Some(driver.into()),
        };
        for (label, env) in [
            ("RDNA3 XTX RADV", env(true, true, "AmdRdna3", "MESA_RADV")),
            (
                "RDNA4 AMD Windows",
                env(true, true, "AmdRdna4", "AMD_PROPRIETARY"),
            ),
        ] {
            assert!(defect.scope.matches(&env), "must apply on {label}");
        }
        for (label, env) in [
            (
                "RDNA4 RADV, float coopmat off",
                env(true, false, "AmdRdna4", "MESA_RADV"),
            ),
            (
                "no coopmat",
                env(false, true, "IntelXe1", "INTEL_OPEN_SOURCE_MESA"),
            ),
        ] {
            assert!(!defect.scope.matches(&env), "must not apply on {label}");
        }
    }

    /// The RX 9060 XT entries are keyed to RDNA4 RADV. Dropping `arch`, `driver` or `coopmat`
    /// from one scope would excuse the same cells on a device whose runs this table does not
    /// replay, where the live gate only logs an unexpected line.
    #[test]
    fn the_rx_9060_xt_entries_stay_scoped_to_rdna4_radv() {
        let env = |coopmat, i8_dot, float_coopmat, arch, driver: &str| RunEnv {
            has_f16_coopmat: coopmat,
            float_coopmat,
            has_i8_dot: i8_dot,
            arch: Some(arch),
            driver: Some(driver.into()),
        };
        let own = env(true, true, false, "AmdRdna4", "MESA_RADV");
        let foreign = [
            (
                "RDNA3 XTX RADV",
                env(true, true, true, "AmdRdna3", "MESA_RADV"),
            ),
            (
                "RDNA2 Raphael RADV",
                env(false, true, true, "AmdRdna2", "MESA_RADV"),
            ),
            (
                "RDNA3 AMD Windows",
                env(true, true, true, "AmdRdna3", "AMD_PROPRIETARY"),
            ),
            (
                "RDNA4 AMD Windows",
                env(true, true, true, "AmdRdna4", "AMD_PROPRIETARY"),
            ),
            (
                "RDNA4 RADV without coopmat",
                env(false, true, false, "AmdRdna4", "MESA_RADV"),
            ),
            (
                "Xe1 ANV",
                env(false, true, true, "IntelXe1", "INTEL_OPEN_SOURCE_MESA"),
            ),
            (
                "MX550",
                env(false, true, true, "NvidiaPreTuring", "NVIDIA_PROPRIETARY"),
            ),
        ];
        let mut checked = 0;
        for defect in KNOWN_DEFECTS {
            let DeviceScope::Targeted {
                coopmat,
                i8_dot,
                arch: Some("AmdRdna4"),
                driver,
                ..
            } = defect.scope
            else {
                continue;
            };
            checked += 1;
            assert_eq!(
                coopmat,
                Some(true),
                "{} must keep its coopmat class",
                defect.id
            );
            assert!(i8_dot.is_some(), "{} must keep its i8_dot class", defect.id);
            assert_eq!(
                driver,
                Some("MESA_RADV"),
                "{} must keep its driver",
                defect.id
            );
            assert!(
                defect.scope.matches(&run_env_for(defect.config, &own)),
                "{} must apply to its own device",
                defect.id
            );
            for (label, env) in &foreign {
                assert!(
                    !defect.scope.matches(env),
                    "{} must not apply on {label}: {:?}",
                    defect.id,
                    defect.scope
                );
            }
        }
        assert_eq!(checked, 25, "every RX 9060 XT entry must be checked");
    }
}
