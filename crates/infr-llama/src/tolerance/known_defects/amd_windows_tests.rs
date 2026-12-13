//! The AMD Windows proprietary driver's entries (B-PLAN23-S7-FINDINGS, windows-9060xt-infr,
//! 2026-12-12): the cells its two GPUs reported, replayed through the real table, and the
//! scoping of every entry to its own device.

use super::tests::{
    accounted_verdicts, mixed_failure, numeric, run_env_for, F16_INT8, F32_F16, F32_F16_INT8,
    F32_INT8, NO_LINEAR,
};
use super::*;
use crate::tolerance::shadow::ShadowVerdict;
use infr_core::precision::Math;

/// One thing a prompt's shadow verdict reported.
enum Atom {
    Mixed(&'static str, &'static [Math]),
    Numeric(&'static str, &'static str, f64),
    /// A `NotEmulated` refusal for this many conflicted ops.
    Conflicted(u32),
    /// The `NotEmulated` refusal of a model whose emulated graph differs from the GPU's.
    GraphMismatch,
    /// The same refusal for `exl3-qwen3-0.6b-3.0bpw`, whose text differs from `NO_LINEAR` in the
    /// graph hash only.
    Exl3GraphMismatch,
}

/// The refusal `exl3-qwen3-0.6b-3.0bpw` printed on every `gpu-ub32` prompt on the RX 9060 XT under
/// RADV (linux-9060xt-infr's `shadow4-default.log`, not in the repo). The cell replays it as the
/// AMD Windows device's refusal, assuming the graph hash is the same under that driver; the
/// matcher only reads the "another graph" text.
const EXL3_NO_LINEAR: &str = "the table refuses the run: cpu backend: the emulated GPU run filed \
     no Linear at Prefill op 2 of graph 0b78df01b4bd5d0e: the CPU built another graph than the \
     GPU ran";

struct Cell {
    model: &'static str,
    config: &'static str,
    prompts: &'static [(usize, &'static [Atom])],
}

fn verdict(atoms: &[Atom]) -> ShadowVerdict {
    match atoms {
        [Atom::Conflicted(n)] => ShadowVerdict::NotEmulated(format!(
            "the report is refused: {n} conflicted ops in one run (multiple precisions or a \
             router precision violation)"
        )),
        [Atom::GraphMismatch] => ShadowVerdict::NotEmulated(NO_LINEAR.into()),
        [Atom::Exl3GraphMismatch] => ShadowVerdict::NotEmulated(EXL3_NO_LINEAR.into()),
        _ => ShadowVerdict::Fail {
            phases: Vec::new(),
            routing: None,
            reasons: Vec::new(),
            structured_failures: atoms
                .iter()
                .map(|atom| match *atom {
                    Atom::Mixed(phase, linear_math) => mixed_failure(phase, linear_math),
                    Atom::Numeric(phase, metric, measured) => numeric(phase, metric, measured),
                    Atom::Conflicted(_) | Atom::GraphMismatch | Atom::Exl3GraphMismatch => {
                        panic!("a refusal is the whole prompt")
                    }
                })
                .collect(),
        },
    }
}

/// The architectures this file's entries cover. An entry for another AMD Windows part (RDNA3,
/// say) is outside the replayed cells and the hard-coded count below.
const AMD_WINDOWS_ARCHS: [&str; 2] = ["AmdRdna4", "AmdRdna2"];

/// The arch of `defect` when it is an AMD Windows entry for one of [`AMD_WINDOWS_ARCHS`].
fn amd_windows_arch(defect: &KnownDefect) -> Option<&'static str> {
    match defect.scope {
        DeviceScope::Targeted {
            arch: Some(arch),
            driver: Some("AMD_PROPRIETARY"),
            ..
        } => AMD_WINDOWS_ARCHS.into_iter().find(|a| *a == arch),
        _ => None,
    }
}

/// The device's capabilities under the shipped configuration, for [`run_env_for`] to narrow per
/// gate configuration. No tuning row sets `gemm.float_coopmat` under this driver, so the resolved
/// setting is its default (on) on both, whether or not the device has the coopmat tier.
fn amd_windows_device(arch: &'static str, has_f16_coopmat: bool) -> RunEnv {
    RunEnv {
        has_f16_coopmat,
        float_coopmat: true,
        quant_coopmat: true,
        coopmat_fresh_acc: false,
        has_i8_dot: true,
        arch: Some(arch),
        driver: Some("AMD_PROPRIETARY".into()),
    }
}

/// `Vulkan0`, RX 9060 XT. The `gemma3-1b` `gpu-float-nocoopmat` and `-static` prompt 2 prefill
/// cells are not replayed: the S9 per-row order floor clears them.
const RDNA4_CELLS: &[Cell] = &[
    Cell {
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu",
        prompts: &[
            (
                0,
                &[
                    Atom::Numeric("decode", "kl_max", 3.1501e-2),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
            (1, &[Atom::Mixed("decode", F32_INT8)]),
            (2, &[Atom::Mixed("decode", F32_INT8)]),
        ],
    },
    Cell {
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu-ub32",
        prompts: &[
            (
                0,
                &[
                    Atom::Numeric("decode", "kl_max", 3.1501e-2),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
            (1, &[Atom::Conflicted(109)]),
            (2, &[Atom::Mixed("decode", F32_INT8)]),
        ],
    },
    Cell {
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        prompts: &[
            (
                0,
                &[
                    Atom::Mixed("prefill", F16_INT8),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
            (1, &[Atom::Mixed("decode", F32_INT8)]),
            (2, &[Atom::Mixed("decode", F32_INT8)]),
        ],
    },
    Cell {
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        prompts: &[
            (
                0,
                &[
                    Atom::Mixed("prefill", F16_INT8),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
            (1, &[Atom::Mixed("decode", F32_INT8)]),
            (2, &[Atom::Mixed("decode", F32_INT8)]),
        ],
    },
    Cell {
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        prompts: &[(2, &[Atom::Numeric("decode", "kl_max", 2.4197e-4)])],
    },
    Cell {
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-float-nocoopmat-ub32",
        prompts: &[(2, &[Atom::Numeric("prefill", "kl_max", 1.3496e-4)])],
    },
    Cell {
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        prompts: &[
            (
                0,
                &[
                    Atom::Mixed("prefill", F32_F16_INT8),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
            (
                1,
                &[
                    Atom::Mixed("prefill", F32_F16),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
            (
                2,
                &[
                    Atom::Mixed("prefill", F32_F16),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
        ],
    },
    Cell {
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        prompts: &[
            (
                0,
                &[
                    Atom::Mixed("prefill", F32_F16_INT8),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
            (1, &[Atom::Conflicted(119)]),
            (
                2,
                &[
                    Atom::Mixed("prefill", F32_F16),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
        ],
    },
    Cell {
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float",
        prompts: &[
            (
                0,
                &[
                    Atom::Numeric("first", "kl_mean", 3.3415e-5),
                    Atom::Mixed("prefill", F32_F16),
                ],
            ),
            (1, &[Atom::Mixed("prefill", F32_F16)]),
            (2, &[Atom::Mixed("prefill", F32_F16)]),
        ],
    },
    Cell {
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        prompts: &[
            (
                0,
                &[
                    Atom::Numeric("first", "kl_mean", 3.3415e-5),
                    Atom::Mixed("prefill", F32_F16),
                ],
            ),
            (1, &[Atom::Mixed("prefill", F32_F16)]),
            (2, &[Atom::Mixed("prefill", F32_F16)]),
        ],
    },
    Cell {
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float-static",
        prompts: &[
            (
                0,
                &[
                    Atom::Numeric("first", "kl_mean", 3.3415e-5),
                    Atom::Mixed("prefill", F32_F16),
                ],
            ),
            (1, &[Atom::Mixed("prefill", F32_F16)]),
            (2, &[Atom::Mixed("prefill", F32_F16)]),
        ],
    },
    Cell {
        model: "LFM3-1.7B-F16.gguf",
        config: "gpu",
        prompts: &[
            (
                0,
                &[
                    Atom::Numeric("first", "kl_mean", 2.6760e-5),
                    Atom::Mixed("prefill", F32_F16),
                ],
            ),
            (1, &[Atom::Mixed("prefill", F32_F16)]),
            (2, &[Atom::Mixed("prefill", F32_F16)]),
        ],
    },
    Cell {
        model: "LFM3-1.7B-F16.gguf",
        config: "gpu-ub32",
        prompts: &[
            (
                0,
                &[
                    Atom::Numeric("first", "kl_mean", 2.6760e-5),
                    Atom::Mixed("prefill", F32_F16),
                ],
            ),
            (1, &[Atom::Mixed("prefill", F32_F16)]),
            (2, &[Atom::Mixed("prefill", F32_F16)]),
        ],
    },
    Cell {
        model: "LFM3-1.7B-F16.gguf",
        config: "gpu-float-static",
        prompts: &[
            (
                0,
                &[
                    Atom::Numeric("first", "kl_mean", 2.6760e-5),
                    Atom::Mixed("prefill", F32_F16),
                ],
            ),
            (1, &[Atom::Mixed("prefill", F32_F16)]),
            (2, &[Atom::Mixed("prefill", F32_F16)]),
        ],
    },
    Cell {
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu",
        prompts: &[
            (0, &[Atom::Mixed("decode", F32_INT8)]),
            (1, &[Atom::Mixed("decode", F32_INT8)]),
            (2, &[Atom::Mixed("decode", F32_INT8)]),
        ],
    },
    Cell {
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-ub32",
        prompts: &[
            (0, &[Atom::Mixed("decode", F32_INT8)]),
            (1, &[Atom::Conflicted(169)]),
            (2, &[Atom::Mixed("decode", F32_INT8)]),
        ],
    },
    Cell {
        model: "exl3-qwen3-0.6b-3.0bpw",
        config: "gpu-ub32",
        prompts: &[
            (0, &[Atom::Exl3GraphMismatch]),
            (1, &[Atom::Conflicted(1)]),
            (2, &[Atom::Exl3GraphMismatch]),
        ],
    },
    Cell {
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu",
        prompts: &[
            (0, &[Atom::GraphMismatch]),
            (1, &[Atom::GraphMismatch]),
            (2, &[Atom::GraphMismatch]),
        ],
    },
    Cell {
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-ub32",
        prompts: &[
            (0, &[Atom::GraphMismatch]),
            (1, &[Atom::Conflicted(127)]),
            (2, &[Atom::GraphMismatch]),
        ],
    },
    Cell {
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float",
        prompts: &[
            (0, &[Atom::GraphMismatch]),
            (1, &[Atom::GraphMismatch]),
            (2, &[Atom::GraphMismatch]),
        ],
    },
    Cell {
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        prompts: &[
            (0, &[Atom::GraphMismatch]),
            (1, &[Atom::Conflicted(127)]),
            (2, &[Atom::GraphMismatch]),
        ],
    },
    Cell {
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float-static",
        prompts: &[
            (0, &[Atom::GraphMismatch]),
            (1, &[Atom::GraphMismatch]),
            (2, &[Atom::GraphMismatch]),
        ],
    },
    Cell {
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        prompts: &[(0, &[Atom::Mixed("prefill", F16_INT8)])],
    },
    Cell {
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        prompts: &[
            (0, &[Atom::Mixed("prefill", F16_INT8)]),
            (1, &[Atom::Conflicted(169)]),
        ],
    },
];

/// `Vulkan1`, Ryzen 5 7600 iGPU.
const RDNA2_CELLS: &[Cell] = &[
    Cell {
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu",
        prompts: &[
            (0, &[Atom::Mixed("decode", F32_INT8)]),
            (1, &[Atom::Mixed("decode", F32_INT8)]),
            (2, &[Atom::Mixed("decode", F32_INT8)]),
        ],
    },
    Cell {
        model: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
        config: "gpu-ub32",
        prompts: &[
            (0, &[Atom::Mixed("decode", F32_INT8)]),
            (1, &[Atom::Conflicted(1)]),
            (2, &[Atom::Mixed("decode", F32_INT8)]),
        ],
    },
    Cell {
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu",
        prompts: &[
            (
                0,
                &[
                    Atom::Numeric("first", "kl_max", 1.2392e-2),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
            (1, &[Atom::Mixed("decode", F32_INT8)]),
            (
                2,
                &[
                    Atom::Numeric("prefill", "top1", 1.682),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
        ],
    },
    Cell {
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-ub32",
        prompts: &[
            (
                0,
                &[
                    Atom::Numeric("first", "kl_max", 1.2392e-2),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
            (1, &[Atom::Mixed("decode", F32_INT8)]),
            (
                2,
                &[
                    Atom::Numeric("prefill", "top1", 1.682),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
        ],
    },
    Cell {
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-float",
        prompts: &[(2, &[Atom::Numeric("prefill", "kl_max", 1.1768e-4)])],
    },
    Cell {
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-float-static",
        prompts: &[(2, &[Atom::Numeric("prefill", "kl_max", 1.1768e-4)])],
    },
    Cell {
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-float-nocoopmat",
        prompts: &[(2, &[Atom::Numeric("prefill", "kl_max", 1.1768e-4)])],
    },
    Cell {
        model: "gemma-3-1b-it-Q4_K_M.gguf",
        config: "gpu-float-nocoopmat-static",
        prompts: &[(2, &[Atom::Numeric("prefill", "kl_max", 1.1768e-4)])],
    },
    Cell {
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu",
        prompts: &[
            (0, &[Atom::Mixed("decode", F32_INT8)]),
            (
                1,
                &[
                    Atom::Mixed("prefill", F32_INT8),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
            (
                2,
                &[
                    Atom::Mixed("prefill", F32_INT8),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
        ],
    },
    Cell {
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        prompts: &[
            (0, &[Atom::Mixed("decode", F32_INT8)]),
            (1, &[Atom::Conflicted(12)]),
            (
                2,
                &[
                    Atom::Mixed("prefill", F32_INT8),
                    Atom::Mixed("decode", F32_INT8),
                ],
            ),
        ],
    },
    Cell {
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu",
        prompts: &[
            (0, &[Atom::Mixed("decode", F32_INT8)]),
            (1, &[Atom::Mixed("decode", F32_INT8)]),
            (2, &[Atom::Mixed("decode", F32_INT8)]),
        ],
    },
    Cell {
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-ub32",
        prompts: &[
            (0, &[Atom::Mixed("decode", F32_INT8)]),
            (1, &[Atom::Conflicted(56)]),
            (2, &[Atom::Mixed("decode", F32_INT8)]),
        ],
    },
    Cell {
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu",
        prompts: &[
            (0, &[Atom::GraphMismatch]),
            (1, &[Atom::GraphMismatch]),
            (2, &[Atom::GraphMismatch]),
        ],
    },
    Cell {
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-ub32",
        prompts: &[
            (0, &[Atom::GraphMismatch]),
            (1, &[Atom::Conflicted(12)]),
            (2, &[Atom::GraphMismatch]),
        ],
    },
    Cell {
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float",
        prompts: &[
            (0, &[Atom::GraphMismatch]),
            (1, &[Atom::GraphMismatch]),
            (2, &[Atom::GraphMismatch]),
        ],
    },
    Cell {
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float-ub32",
        prompts: &[
            (0, &[Atom::GraphMismatch]),
            (1, &[Atom::GraphMismatch]),
            (2, &[Atom::GraphMismatch]),
        ],
    },
    Cell {
        model: "Qwen3.5-0.8B-Q4_K_M.gguf",
        config: "gpu-float-static",
        prompts: &[
            (0, &[Atom::GraphMismatch]),
            (1, &[Atom::GraphMismatch]),
            (2, &[Atom::GraphMismatch]),
        ],
    },
    Cell {
        model: "Qwen3-1.7B-Q4_K_M.gguf",
        config: "gpu-ub32",
        prompts: &[(2, &[Atom::Numeric("decode", "kl_max", 1.6712e-2)])],
    },
];

/// The cells the two GPUs reported that no earlier entry covered, replayed through the real
/// table: a ceiling below the measurement, a mistyped scope string or a missing entry fails
/// here, where the table-with-shadow gate mode would only log an `UNEXPECTED:` line. Left out
/// are the cells the older entries already matched on these devices (Bonsai's prefill mixing,
/// the float `ub32` tail conflicts of `qwen3-0.6b` and `qwen3-1.7b`, and `synthetic-f16`'s
/// `gpu-ub32` tail conflict). The matched entries must be exactly the AMD Windows ones plus the
/// all-device `exl3-qwen3-gpu-ub32-graph-mismatch`, which the exl3 cell's other prompts reach.
#[test]
fn the_amd_windows_cells_are_all_accounted_for() {
    let mut matched_ids = BTreeSet::new();
    for (arch, has_coopmat_tier, cells) in [
        ("AmdRdna4", true, RDNA4_CELLS),
        ("AmdRdna2", false, RDNA2_CELLS),
    ] {
        for cell in cells {
            let env = run_env_for(cell.config, &amd_windows_device(arch, has_coopmat_tier));
            let verdicts: Vec<(usize, ShadowVerdict)> = cell
                .prompts
                .iter()
                .map(|(prompt, atoms)| (*prompt, verdict(atoms)))
                .collect();
            let report = accounted_verdicts(cell.model, cell.config, &env, &verdicts);
            matched_ids.extend(report.matched_known.iter().map(|m| m.id));
        }
    }
    let amd_windows_ids: BTreeSet<&str> = KNOWN_DEFECTS
        .iter()
        .filter(|d| amd_windows_arch(d).is_some())
        .map(|d| d.id)
        .collect();
    // The `exl3-qwen3-0.6b-3.0bpw` cell's other prompts are its graph mismatch, an entry for every
    // device: the one match besides the AMD Windows entries.
    let mut expected = amd_windows_ids;
    expected.insert("exl3-qwen3-gpu-ub32-graph-mismatch");
    assert_eq!(
        matched_ids, expected,
        "the replay must exercise every AMD Windows entry, and nothing else may match"
    );
}

/// The AMD Windows entries are keyed to their own hardware: the arch, the driver and both
/// capability classes pin them. Widening one scope — to `Any`, or by dropping a field — would
/// excuse the same defect on a device whose cells nobody replayed, where the live gate only logs
/// an unexpected line. Each entry must apply to its own device and to none of the foreign ones.
#[test]
fn the_amd_windows_entries_stay_scoped_to_their_devices() {
    let env = |arch, has_f16_coopmat, has_i8_dot, driver: &str| RunEnv {
        has_f16_coopmat,
        float_coopmat: true,
        quant_coopmat: true,
        coopmat_fresh_acc: false,
        has_i8_dot,
        arch: Some(arch),
        driver: Some(driver.into()),
    };
    let foreign = [
        ("RDNA3 XTX RADV", env("AmdRdna3", true, true, "MESA_RADV")),
        (
            "RDNA2 Raphael RADV",
            env("AmdRdna2", false, true, "MESA_RADV"),
        ),
        ("RDNA4 RADV", env("AmdRdna4", true, true, "MESA_RADV")),
        (
            "RDNA3 AMD Windows",
            env("AmdRdna3", true, true, "AMD_PROPRIETARY"),
        ),
        (
            "RDNA4 AMDVLK",
            env("AmdRdna4", true, true, "AMD_OPEN_SOURCE"),
        ),
        (
            "Xe1 ANV",
            env("IntelXe1", false, true, "INTEL_OPEN_SOURCE_MESA"),
        ),
        (
            "MX550",
            env("NvidiaPreTuring", false, true, "NVIDIA_PROPRIETARY"),
        ),
        ("generic coopmat", RunEnv::coopmat()),
        ("generic no coopmat", RunEnv::no_coopmat()),
    ];
    let mut checked = 0;
    for defect in KNOWN_DEFECTS {
        let (
            Some(arch),
            DeviceScope::Targeted {
                coopmat, i8_dot, ..
            },
        ) = (amd_windows_arch(defect), defect.scope)
        else {
            continue;
        };
        checked += 1;
        assert!(
            coopmat.is_some() && i8_dot.is_some(),
            "{} must keep its coopmat and i8_dot classes",
            defect.id
        );
        let own = run_env_for(defect.config, &amd_windows_device(arch, arch == "AmdRdna4"));
        assert!(
            defect.scope.matches(&own),
            "{} must apply to its own device: {:?}",
            defect.id,
            defect.scope
        );
        // The other AMD Windows device, and this one under the other `i8_dot` class.
        let other_arch = if arch == "AmdRdna4" {
            "AmdRdna2"
        } else {
            "AmdRdna4"
        };
        let other = run_env_for(
            defect.config,
            &amd_windows_device(other_arch, other_arch == "AmdRdna4"),
        );
        assert!(
            !defect.scope.matches(&other),
            "{} must not apply to the other AMD Windows device",
            defect.id
        );
        let mut flipped = own.clone();
        flipped.has_i8_dot = !flipped.has_i8_dot;
        assert!(
            !defect.scope.matches(&flipped),
            "{} must not apply under the other i8_dot class",
            defect.id
        );
        // Only the LFM3-F16 cells ran the float coopmat GEMMs (`gemm_proj`,
        // `native_gemm_warp_f16_sk`); every other cell ran K-quant, int8 or fma kernels that the
        // setting does not touch. Those entries stop applying when it is off; the rest do not care.
        let mut fma_float = own.clone();
        fma_float.float_coopmat = false;
        let ran_float_coopmat = defect.model == "LFM3-1.7B-F16.gguf" && arch == "AmdRdna4";
        assert_eq!(
            defect.scope.matches(&fma_float),
            !ran_float_coopmat,
            "{}: float_coopmat scope must follow the kernels its cell ran",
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
    assert_eq!(checked, 72, "every AMD Windows entry must be checked");
}
