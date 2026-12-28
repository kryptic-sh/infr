//! The [`KNOWN_DEFECTS`](super::KNOWN_DEFECTS) table: one entry per defect observed by shadow runs.

use super::{DefectMatch, DeviceScope, KnownDefect};

/// The NVIDIA MX550's PCI device id, which its rows of the Vulkan tuning table match.
pub(in crate::tolerance) const MX550_ID: u32 = 0x1f9f;

/// RDNA4 RADV (RX 9060 XT) under the `gpu-float*` configurations, which turn
/// `kernels.vulkan.i8_dot` off, so the run's environment reports it false, with the
/// `radv-rdna4-coopmat-fresh-acc` tuning row overridden off (`gemm.coopmat_fresh_acc=false`):
/// the fresh-accumulator twins are what take a defect of the plain WMMA accumulate inside its
/// bound, so its entry applies, and is staleness-checked, only where the plain accumulate runs.
/// The defect is in the K-quant coopmat GEMMs, which a run with `gemm.quant_coopmat` off does not
/// take, so the entry needs it on as well.
const RDNA4_RADV_FLOAT_NO_FRESH_ACC: DeviceScope = DeviceScope::Targeted {
    coopmat: Some(true),
    i8_dot: Some(false),
    float_coopmat: None,
    quant_coopmat: Some(true),
    coopmat_fresh_acc: Some(false),
    arch: Some("AmdRdna4"),
    driver: Some("MESA_RADV"),
    integrated: None,
    device_id: None,
};

/// Every device with live f16 coopmat under `driver`, whatever its arch: one coopmat device class
/// of an entry kept per class, so each class's machine prunes its own.
const fn coopmat_driver(driver: &'static str) -> DeviceScope {
    DeviceScope::Targeted {
        coopmat: Some(true),
        i8_dot: None,
        float_coopmat: None,
        quant_coopmat: None,
        coopmat_fresh_acc: None,
        arch: None,
        driver: Some(driver),
        integrated: None,
        device_id: None,
    }
}

/// The note of a Qwen3 `gpu-float-ub32` tail-conflict entry: the defect, then "Covers " and the
/// caller's free text, which names the device class and says whether a run there confirmed it.
/// Nothing checks that text.
macro_rules! qwen3_float_tail_note {
    ("0.6B", $class:literal) => {
        concat!(
            "Qwen3-0.6B gpu-float-ub32 prompt 1 (32+1 chunks) hits 169 conflicted ops on coopmat \
             devices (32-row coopmat GEMM vs 1-row F32 GEMV). Covers ",
            $class,
        )
    };
    ("1.7B", $class:literal) => {
        concat!(
            "Qwen3-1.7B gpu-float-ub32 prompt 1 (32+1 chunks) hits 169 conflicted ops on coopmat \
             devices. Covers ",
            $class,
        )
    };
}

/// The AMD Windows proprietary driver's `RunEnv` on the RX 9060 XT (RDNA4), by configuration
/// class: the shipped quantized configs (live f16 coopmat, `i8_dot` on), the float configs (the
/// config turns `i8_dot` off) and the float configs with the coopmat tier off as well. The row
/// `amd-proprietary-rdna4-float-coopmat-off` turns `gemm.float_coopmat` off here by default:
/// [`float_coopmat_on`] marks the entries whose cell ran the float coopmat GEMMs, so they apply
/// only to a run that forces the setting on.
const RDNA4_QUANT: DeviceScope = amd_windows("AmdRdna4", true, true);
const RDNA4_FLOAT: DeviceScope = amd_windows("AmdRdna4", true, false);
const RDNA4_NOCOOPMAT: DeviceScope = amd_windows("AmdRdna4", false, false);

const fn amd_windows(arch: &'static str, coopmat: bool, i8_dot: bool) -> DeviceScope {
    DeviceScope::Targeted {
        coopmat: Some(coopmat),
        i8_dot: Some(i8_dot),
        float_coopmat: None,
        quant_coopmat: None,
        coopmat_fresh_acc: None,
        arch: Some(arch),
        driver: Some("AMD_PROPRIETARY"),
        integrated: None,
        device_id: None,
    }
}

/// `scope` restricted to runs whose resolved `gemm.float_coopmat` is on, for a cell that ran the
/// F16/BF16 cooperative-matrix GEMMs (`native_gemm_f16`, `native_gemm_warp_f16_sk`): where a row
/// turns the setting off, those Linears take the fma GEMM and the entry stops applying instead of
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
            integrated,
            device_id,
            ..
        } => DeviceScope::Targeted {
            coopmat,
            i8_dot,
            float_coopmat: Some(true),
            quant_coopmat,
            coopmat_fresh_acc,
            arch,
            driver,
            integrated,
            device_id,
        },
        other => other,
    }
}

/// Current known defects observed by shadow runs on `Vulkan0` (AMD Radeon RX 7900 XTX,
/// RADV NAVI31), `Vulkan1` (AMD Ryzen 9 9950X3D iGPU, RADV RAPHAEL_MENDOCINO), the office
/// machine's Intel Xe1 iGPU (Mesa ANV) and NVIDIA MX550 (proprietary driver), and `Vulkan0` on the
/// linux-9060xt machine (AMD Radeon RX 9060 XT, RADV GFX1200), and the AMD Windows proprietary
/// driver's RX 9060 XT (RDNA4) and Ryzen 5 7600 iGPU (RDNA2).
///
/// Every entry is checked for staleness on applicable runs: when a path stops failing, the
/// staleness check fails until the entry is removed.
pub const KNOWN_DEFECTS: &[KnownDefect] = &[
    // ── P1: gemma-3-1b plain 32-block Int8 prefill top-1 disagreement on Raphael iGPU ───────────
    KnownDefect {
        id: "gemma3-1b-gpu-int8-prefill-top1-rdna2",
        backlog: "shadow-gate-findings",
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
            integrated: None,
            device_id: None,
        },
        matcher: DefectMatch::Numeric {
            phase: "prefill",
            metric: "top1",
            max_measured: 1.80,
        },
        note: "gemma-3-1b prompt 2 plain 32-block Int8 prefill top-1 miss at pos 156 \
               (widest 1.682 nats over 1.50-nat margin) on RADV Raphael iGPU",
    },
    // ── The tail conflict, one entry per coopmat device class but RDNA3 RADV, RDNA4 RADV ────
    // and RDNA4 under AMD's Windows driver, which have none. Each machine prunes its own class
    // on its next exl3 gate run; see docs/backlog/emulation-attention-gaps.md.
    KnownDefect {
        id: "exl3-qwen3-gpu-ub32-tail-conflict-rdna3-amd-windows",
        backlog: "emulation-attention-gaps",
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
            integrated: None,
            device_id: None,
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "prompt 1 hits 1 conflicted op on coopmat devices when the short \
               tail chunk takes a different Linear kernel than the 32-row chunk. Covers RDNA3 \
               under the AMD Windows driver; unconfirmed there. Prune this entry and its row in \
               the exl3 tail-conflict scope test in known_defects/tests.rs when this class's \
               exl3 gate run reports it stale",
    },
    KnownDefect {
        id: "exl3-qwen3-gpu-ub32-tail-conflict-nvidia",
        backlog: "emulation-attention-gaps",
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
            integrated: None,
            device_id: None,
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "prompt 1 hits 1 conflicted op on coopmat devices when the short \
               tail chunk takes a different Linear kernel than the 32-row chunk. Covers NVIDIA \
               Turing and newer under the proprietary driver; unconfirmed there. Prune this \
               entry and its row in the exl3 tail-conflict scope test in \
               known_defects/tests.rs when this class's exl3 gate run reports it stale",
    },
    KnownDefect {
        id: "exl3-qwen3-gpu-ub32-tail-conflict-amdvlk",
        backlog: "emulation-attention-gaps",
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
            integrated: None,
            device_id: None,
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "prompt 1 hits 1 conflicted op on coopmat devices when the short \
               tail chunk takes a different Linear kernel than the 32-row chunk. Covers AMD \
               under AMDVLK; unconfirmed there. Prune this entry and its row in the \
               exl3 tail-conflict scope test in known_defects/tests.rs when this class's \
               exl3 gate run reports it stale",
    },
    KnownDefect {
        id: "exl3-qwen3-gpu-ub32-tail-conflict-nvk",
        backlog: "emulation-attention-gaps",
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
            integrated: None,
            device_id: None,
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "prompt 1 hits 1 conflicted op on coopmat devices when the short \
               tail chunk takes a different Linear kernel than the 32-row chunk. Covers NVIDIA \
               under Mesa NVK; unconfirmed there. Prune this entry and its row in the exl3 \
               tail-conflict scope test in known_defects/tests.rs when this class's exl3 gate \
               run reports it stale",
    },
    // ── P4: ub32 prompt-1 tail-chunk conflicted ops (emulation-attention-gaps) ──────────────
    // One entry per device class; each machine prunes its own class when its gate run reports
    // the entry stale. The steps are in the doc comment of
    // `the_qwen3_tail_conflict_entries_cover_their_classes`.
    KnownDefect {
        id: "qwen3-0.6b-gpu-float-ub32-tail-conflict-amdvlk",
        backlog: "emulation-attention-gaps",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: coopmat_driver("AMD_OPEN_SOURCE"),
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: qwen3_float_tail_note!("0.6B", "AMD under AMDVLK; unconfirmed there."),
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-float-ub32-tail-conflict-nvidia",
        backlog: "emulation-attention-gaps",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: coopmat_driver("NVIDIA_PROPRIETARY"),
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: qwen3_float_tail_note!("0.6B", "the NVIDIA proprietary driver; unconfirmed there."),
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-float-ub32-tail-conflict-nvk",
        backlog: "emulation-attention-gaps",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: coopmat_driver("MESA_NVK"),
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: qwen3_float_tail_note!("0.6B", "NVIDIA under Mesa NVK; unconfirmed there."),
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-float-ub32-tail-conflict-anv",
        backlog: "emulation-attention-gaps",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: coopmat_driver("INTEL_OPEN_SOURCE_MESA"),
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: qwen3_float_tail_note!("0.6B", "Intel under Mesa ANV; unconfirmed there."),
    },
    KnownDefect {
        id: "qwen3-0.6b-gpu-float-ub32-tail-conflict-intel-windows",
        backlog: "emulation-attention-gaps",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: coopmat_driver("INTEL_PROPRIETARY_WINDOWS"),
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: qwen3_float_tail_note!("0.6B", "the Intel Windows driver; unconfirmed there."),
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-float-ub32-tail-conflict-amdvlk",
        backlog: "emulation-attention-gaps",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: coopmat_driver("AMD_OPEN_SOURCE"),
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: qwen3_float_tail_note!("1.7B", "AMD under AMDVLK; unconfirmed there."),
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-float-ub32-tail-conflict-nvidia",
        backlog: "emulation-attention-gaps",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: coopmat_driver("NVIDIA_PROPRIETARY"),
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: qwen3_float_tail_note!("1.7B", "the NVIDIA proprietary driver; unconfirmed there."),
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-float-ub32-tail-conflict-nvk",
        backlog: "emulation-attention-gaps",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: coopmat_driver("MESA_NVK"),
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: qwen3_float_tail_note!("1.7B", "NVIDIA under Mesa NVK; unconfirmed there."),
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-float-ub32-tail-conflict-anv",
        backlog: "emulation-attention-gaps",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: coopmat_driver("INTEL_OPEN_SOURCE_MESA"),
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: qwen3_float_tail_note!("1.7B", "Intel under Mesa ANV; unconfirmed there."),
    },
    KnownDefect {
        id: "qwen3-1.7b-gpu-float-ub32-tail-conflict-intel-windows",
        backlog: "emulation-attention-gaps",
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: coopmat_driver("INTEL_PROPRIETARY_WINDOWS"),
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: qwen3_float_tail_note!("1.7B", "the Intel Windows driver; unconfirmed there."),
    },
    KnownDefect {
        id: "synthetic-f16-gpu-ub32-tail-conflict",
        backlog: "emulation-attention-gaps",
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
            integrated: None,
            device_id: None,
        },
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "synthetic-f16 gpu-ub32 prompt 1 (32+1 chunks) hits 13 conflicted ops on coopmat \
               devices whose float GEMMs run on coopmat; RDNA3 under RADV \
               (`radv-rdna3-float-coopmat-off`) and RDNA4 under RADV and under AMD Windows \
               (`radv-rdna4-float-coopmat-off`, `amd-proprietary-rdna4-float-coopmat-off`) run \
               them on the fma GEMM by default and do not conflict, so the entry \
               applies there only to a run with gemm.float_coopmat=true forced; \
               on the RX 9060 XT under AMD Windows (2026-12-14), \
               gpu_seam_tolerance_synthetic_f16 passed 9 of 9 cells with the row, and with \
               gemm.float_coopmat=true forced it still matches this entry (prompt 1)",
    },
    // ── shadow-gate-findings P3: gemma3-1b Int8 first and prefill misses on the NVIDIA MX550
    //    (office-infr, 2026-12-12; docs/testing/gpu-tolerance.md, "Shadow sweeps by device"),
    //    scoped by its device id ──────────────────────────────────────────────────────────────
    KnownDefect {
        id: "gemma3-1b-gpu-int8-first-kl-mean-mx550",
        backlog: "shadow-gate-findings",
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
            integrated: None,
            device_id: Some(MX550_ID),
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
        backlog: "shadow-gate-findings",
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
            integrated: None,
            device_id: Some(MX550_ID),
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
        backlog: "shadow-gate-findings",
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
            integrated: None,
            device_id: Some(MX550_ID),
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
        id: "gemma3-1b-gpu-ub32-int8-first-kl-mean-mx550",
        backlog: "shadow-gate-findings",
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
            integrated: None,
            device_id: Some(MX550_ID),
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
        backlog: "shadow-gate-findings",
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
            integrated: None,
            device_id: Some(MX550_ID),
        },
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "top1",
            max_measured: 1.7,
        },
        note: "gemma-3-1b gpu-ub32 prompt 2 first top-1 miss at pos 0, widest 1.586 nats over the \
               1.50-nat near-tie margin, on NVIDIA MX550",
    },
    // ── shadow-gate-findings: the RX 9060 XT (RDNA4 RADV, Mesa 26.3.1) cells, linux-9060xt run of
    //    2026-12-12 (docs/testing/gpu-tolerance.md, "Shadow sweeps by device"). ERNIE, LFM3 and
    //    Qwen3.5 entries are scoped here. Those models also ran on the RX 7900 XTX and the
    //    Raphael iGPU on 2026-12-13 (same doc, "linux-xtx"); the scope has not been widened.
    KnownDefect {
        id: "lfm3-q4-gpu-float-first-kl-mean-rdna4-nofa",
        backlog: "rdna4-coopmat-accumulate",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float",
        scope: RDNA4_RADV_FLOAT_NO_FRESH_ACC,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.0e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float prompt 0 first kl_mean 2.8232e-5 over the shadow bound \
               (1.1286e-5 from the emulated offset 4.5143e-6; 2.0000e-5 when measured, before a \
               mixed phase was held to its strictest type) on RDNA4 RADV, measured on fa312854's \
               default arm: F16-operand coopmat prefill sits farther from the reference than the \
               emulation predicts, cause not investigated. Applies only with the \
               radv-rdna4-coopmat-fresh-acc tuning row overridden off \
               (gemm.coopmat_fresh_acc=false) and gemm.quant_coopmat on; under the row the cell \
               measures 3.1913e-6 and passes. Scoped to RDNA4 RADV; this model's RX 7900 XTX and \
               Raphael runs: docs/testing/gpu-tolerance.md, \"linux-xtx\".",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-ub32-first-kl-mean-rdna4-nofa",
        backlog: "rdna4-coopmat-accumulate",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_RADV_FLOAT_NO_FRESH_ACC,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.0e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float-ub32 prompt 0 first kl_mean 2.8232e-5 over the shadow \
               bound (1.1286e-5 from the emulated offset 4.5143e-6; 2.0000e-5 when measured, \
               before a mixed phase was held to its strictest type) on RDNA4 RADV, measured on \
               fa312854's default arm: F16-operand coopmat prefill sits farther from the reference \
               than the emulation predicts, cause not investigated. Applies only with the \
               radv-rdna4-coopmat-fresh-acc tuning row overridden off \
               (gemm.coopmat_fresh_acc=false) and gemm.quant_coopmat on; under the row the cell \
               measures 3.1913e-6 and passes. Scoped to RDNA4 RADV; this model's RX 7900 XTX and \
               Raphael runs: docs/testing/gpu-tolerance.md, \"linux-xtx\".",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-static-first-kl-mean-rdna4-nofa",
        backlog: "rdna4-coopmat-accumulate",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-static",
        scope: RDNA4_RADV_FLOAT_NO_FRESH_ACC,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.0e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float-static prompt 0 first kl_mean 2.8232e-5 over the shadow \
               bound (1.1286e-5 from the emulated offset 4.5143e-6; 2.0000e-5 when measured, \
               before a mixed phase was held to its strictest type) on RDNA4 RADV, measured on \
               fa312854's default arm: F16-operand coopmat prefill sits farther from the reference \
               than the emulation predicts, cause not investigated. Applies only with the \
               radv-rdna4-coopmat-fresh-acc tuning row overridden off \
               (gemm.coopmat_fresh_acc=false) and gemm.quant_coopmat on; under the row the cell \
               measures 3.1913e-6 and passes. Scoped to RDNA4 RADV; this model's RX 7900 XTX and \
               Raphael runs: docs/testing/gpu-tolerance.md, \"linux-xtx\".",
    },
    // ── shadow-gate-findings: the AMD Windows proprietary driver (`AMD_PROPRIETARY`) on the
    //    RX 9060 XT (RDNA4), from the shadow sweep of windows-9060xt-infr, 2026-12-12
    //    (docs/testing/gpu-tolerance.md, "Shadow sweeps by device"). The scope follows the run's
    //    capabilities per configuration: the float configs turn `kernels.vulkan.i8_dot` off, and
    //    the nocoopmat ones the coopmat tier as well. The `qwen35-0.8b` `ub32` conflicts are
    //    matched too, following the RX 9060 XT RADV entries above. The scope is the driver's
    //    `AmdRdna4` bucket, so every RDNA4 part under this driver is held to these ceilings, not
    //    just the 9060 XT; the numbers are the 9060 XT's.
    KnownDefect {
        id: "gemma3-1b-gpu-float-nocoopmat-ub32-prefill-kl-max-rdna4-win",
        backlog: "shadow-gate-findings",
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
        id: "lfm3-q4-gpu-float-first-kl-mean-rdna4-win",
        backlog: "shadow-gate-findings",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.56e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float prompt 0 first kl_mean 3.3415e-5 over the shadow bound \
               (2.0000e-5 when measured, before a mixed phase was held to its strictest type), on \
               AMD Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-ub32-first-kl-mean-rdna4-win",
        backlog: "shadow-gate-findings",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.56e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float-ub32 prompt 0 first kl_mean 3.3415e-5 over the shadow \
               bound (2.0000e-5 when measured, before a mixed phase was held to its strictest \
               type), on AMD Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "lfm3-q4-gpu-float-static-first-kl-mean-rdna4-win",
        backlog: "shadow-gate-findings",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-static",
        scope: RDNA4_FLOAT,
        matcher: DefectMatch::Numeric {
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.56e-5,
        },
        note: "LFM3-1.7B Q4_K_M gpu-float-static prompt 0 first kl_mean 3.3415e-5 over the shadow \
               bound (2.0000e-5 when measured, before a mixed phase was held to its strictest \
               type), on AMD Windows RDNA4 (RX 9060 XT)",
    },
    KnownDefect {
        id: "lfm3-f16-gpu-first-kl-mean-rdna4-win",
        backlog: "shadow-gate-findings",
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
        id: "lfm3-f16-gpu-ub32-first-kl-mean-rdna4-win",
        backlog: "shadow-gate-findings",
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
        id: "lfm3-f16-gpu-float-static-first-kl-mean-rdna4-win",
        backlog: "shadow-gate-findings",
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
    // ── shadow-gate-findings: the same driver on the Ryzen 5 7600 iGPU (RDNA2), which the
    //    driver gives no cooperative matrices (`coopmat_trust`; the run is in
    //    docs/testing/gpu-tolerance.md, "Shadow sweeps by device"). The scope is the `AmdRdna2`
    //    bucket, so every RDNA2 part under this driver (other Raphael iGPUs, discrete RX 6000
    //    cards) is held to these entries, the runs being the Ryzen 5 7600's ─────────────────────
];
