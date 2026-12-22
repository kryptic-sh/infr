//! The teacher-forced comparison as the tests drive it: the cases they score (cached models by
//! key, synthetic models, planted copies), the measurement, and the gate with its watchdog and
//! skips. The evaluation itself is the library's (`infr_llama::tolerance::gate` and `greedy`),
//! the one `infr tune check` runs too; the functions of the same names here call it, print what
//! it logs, and panic where it returns an error.

use infr_cpu::emulation::SumOrder;
use infr_llama::seam::{ForcedLogits, ForcedOn, PrefillHead, Routing};
use infr_llama::tolerance::gate;
pub use infr_llama::tolerance::gate::{
    argmax, try_score, vulkan_float, vulkan_float_nocoopmat, GpuConfig, Reference, Scored,
    GPU_CONFIGS, N_DECODE, SMALL_UBATCH,
};
use infr_llama::tolerance::known_defects::RunEnv;
use infr_llama::tolerance::oracle::{Mode, Pick, Query, RefCache, Seconds};
use infr_llama::tolerance::{switch_over, PathClass, RunScore};

/// The residency rule that keeps a model off an integrated device without the host memory for it,
/// and the device-memory rule that keeps it off a discrete one without the room for it.
#[path = "hostroom.rs"]
pub(crate) mod hostroom;
/// The record of the cases a test left unscored.
#[path = "not_scored.rs"]
mod not_scored;
/// The resident run's floor the gate's device-memory rule prices; shared with `cpu_backend.rs`,
/// which uses more of it.
#[allow(dead_code)]
#[path = "placement_room.rs"]
mod placement_room;
/// The routed-expert (MoE) half: the synthetic model, the routing comparison, its self-check.
#[path = "routed.rs"]
mod routed;
use infr_llama::{EngineConfig, SeamModel};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
pub use not_scored::{NotScored, Skip};
pub use routed::{route_line, self_check_on_a_synthetic_moe, synthetic_moe, SYNTHETIC_MOE};

/// The greedy check's test-side entry points, for the planted-bug demonstrations (the gate runs
/// the check inside [`gate::check`]).
#[cfg(feature = "mutations")]
pub mod greedy {
    use infr_llama::tolerance::greedy as check;
    use infr_llama::tolerance::PathClass;

    /// The library's greedy check ([`check::greedy`]) on a test case: its report lines printed,
    /// its failures returned, a run that could not be made a panic.
    pub fn greedy(
        key: &str,
        table: &str,
        reference: &super::Reference,
        test: &super::Case,
        runs: &[(&str, PathClass)],
    ) -> Vec<String> {
        let found = check::greedy(key, table, reference, test, runs, &mut |e| println!("{e}"))
            .unwrap_or_else(|e| panic!("{e:#}"));
        for n in &found.not_exercised {
            eprintln!("{n}");
        }
        found.failures
    }
}
#[cfg(feature = "mutations")]
pub use greedy::greedy;

/// A model the tests can find in the HF cache: `(key, repo, file)`.
pub const MODELS: &[(&str, &str, &str)] = &[
    (
        "qwen3-0.6b",
        "unsloth--Qwen3-0.6B-GGUF",
        "Qwen3-0.6B-Q4_K_M.gguf",
    ),
    (
        "qwen3-1.7b",
        "unsloth--Qwen3-1.7B-GGUF",
        "Qwen3-1.7B-Q4_K_M.gguf",
    ),
    (
        "qwen3-1.7b-q6k",
        "unsloth--Qwen3-1.7B-GGUF",
        "Qwen3-1.7B-Q6_K.gguf",
    ),
    (
        "gemma3-1b",
        "unsloth--gemma-3-1b-it-GGUF",
        "gemma-3-1b-it-Q4_K_M.gguf",
    ),
    (
        "qwen35-0.8b",
        "unsloth--Qwen3.5-0.8B-GGUF",
        "Qwen3.5-0.8B-Q4_K_M.gguf",
    ),
    (
        "bonsai2-2b",
        "prism-ml--Ternary-Bonsai-2-2B-gguf",
        "Ternary-Bonsai-2-2B-Q2_0.gguf",
    ),
    (
        "bonsai2-2b-pq2_0",
        "prism-ml--Ternary-Bonsai-2-2B-gguf",
        "Ternary-Bonsai-2-2B-PQ2_0.gguf",
    ),
    (
        "bonsai2-2b-ptq1_0",
        "prism-ml--Ternary-Bonsai-2-2B-gguf",
        "Ternary-Bonsai-2-2B-PTQ1_0.gguf",
    ),
    (
        "bonsai-1.7b-q1_0",
        "prism-ml--Bonsai-1.7B-gguf",
        "Bonsai-1.7B-Q1_0.gguf",
    ),
    (
        "lfm3-q4",
        "LiquidAI--LFM3-1.7B-GGUF",
        "LFM3-1.7B-Q4_K_M.gguf",
    ),
    ("lfm3-f16", "LiquidAI--LFM3-1.7B-GGUF", "LFM3-1.7B-F16.gguf"),
    (
        "ernie-0.3b-q4",
        "unsloth--ERNIE-4.5-0.3B-PT-GGUF",
        "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
    ),
    (
        "ernie-0.3b-f16",
        "unsloth--ERNIE-4.5-0.3B-PT-GGUF",
        "ERNIE-4.5-0.3B-PT-F16.gguf",
    ),
    (
        "smollm3-3b",
        "unsloth--SmolLM3-3B-GGUF",
        "SmolLM3-3B-Q4_K_M.gguf",
    ),
    (
        "llama32-1b",
        "unsloth--Llama-3.2-1B-Instruct-GGUF",
        "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    ),
    (
        "qwen25-0.5b",
        "Qwen--Qwen2.5-0.5B-Instruct-GGUF",
        "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    ),
    (
        "ernie-21b-moe",
        "unsloth--ERNIE-4.5-21B-A3B-PT-GGUF",
        "ERNIE-4.5-21B-A3B-PT-Q4_K_M.gguf",
    ),
    (
        "qwen3-30b-moe",
        "unsloth--Qwen3-30B-A3B-GGUF",
        "Qwen3-30B-A3B-Q4_K_M.gguf",
    ),
];

/// A model that is a Hugging Face directory rather than a GGUF in the HF cache, found through an
/// environment variable that names its directory.
pub struct DirModel {
    /// The key a test opens it by.
    pub key: &'static str,
    /// The name the tolerance table knows it by: stable across machines, which the directory's
    /// own name is not.
    pub table: &'static str,
    /// The weights file the table's rows were measured on, and its SHA-256: a directory holding
    /// other weights is another model, and is refused rather than scored against these rows.
    pub weights_file: &'static str,
    pub weights_sha256: &'static str,
}

/// The directory models: `turboderp/Qwen3-0.6B-exl3`, branch `3.0bpw`, the model of plan 31 S7a.
/// Its directory is the one `INFR_EXL3_DUMP_MODEL` names, as for the EXL3 oracle tests.
pub const DIR_MODELS: &[DirModel] = &[DirModel {
    key: "exl3-qwen3-0.6b-3.0bpw",
    table: "exl3-qwen3-0.6b-3.0bpw",
    weights_file: "model.safetensors",
    weights_sha256: "9c0159c61063a9a2fa632f7e028eb0f1ce6fa75606859fe5d7f6bb773a56a730",
}];

/// The [`DIR_MODELS`] entry for `key`.
fn dir_model(key: &str) -> Option<&'static DirModel> {
    DIR_MODELS.iter().find(|m| m.key == key)
}

/// The directory of `m` that `INFR_EXL3_DUMP_MODEL` names, with its weights file held to
/// [`DirModel`]'s hash; `None` when the variable is unset or names no directory.
///
/// # Panics
///
/// When the directory's weights are not the ones the rows were measured on.
fn dir_of(m: &DirModel) -> Option<std::path::PathBuf> {
    use sha2::{Digest, Sha256};
    let dir = std::path::PathBuf::from(std::env::var_os("INFR_EXL3_DUMP_MODEL")?);
    if !dir.is_dir() {
        return None;
    }
    let file = dir.join(m.weights_file);
    let mut hasher = Sha256::new();
    let mut f = std::fs::File::open(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    std::io::copy(&mut f, &mut hasher).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    let got: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        got,
        m.weights_sha256,
        "{} is not the {} the tolerance rows of {} were measured on",
        file.display(),
        m.weights_file,
        m.key
    );
    Some(dir)
}

/// A [`gate::Case`] the tests opened, with what only they need of it.
pub struct Case {
    case: gate::Case,
    /// The model file's size, for the host-memory check on unified-memory devices.
    pub bytes: u64,
    /// The synthetic model's file, kept for as long as the model maps it.
    _file: Option<TempGguf>,
}

impl std::ops::Deref for Case {
    type Target = gate::Case;
    fn deref(&self) -> &gate::Case {
        &self.case
    }
}

impl std::ops::DerefMut for Case {
    fn deref_mut(&mut self) -> &mut gate::Case {
        &mut self.case
    }
}

/// The [`Case`] for a [`MODELS`] key — [`gate::PROMPTS`] tokenized — or for `synthetic-f32` /
/// `synthetic-f16` ([`synthetic_llama`] with f32 or f16 projections) or [`SYNTHETIC_MOE`]
/// ([`synthetic_moe`]), each prompted with ids at the same three lengths; `None` when a cached
/// model is not downloaded.
pub fn open_case(key: &str) -> Option<Case> {
    open_case_scaled(key, None)
}

/// [`open_case`], for a synthetic model with one tensor's values multiplied by a factor
/// (`(tensor name, factor)`): the planted bug of the red-path tests, made in the model file rather
/// than in any backend, so the backend under test runs its production code on wrong weights.
pub fn open_case_scaled(key: &str, scaled: Option<(&str, f32)>) -> Option<Case> {
    let weights = match key {
        "synthetic-f32" => Some(Fill::Rand(0.0)),
        "synthetic-f16" => Some(Fill::ExactF16(Vec::new())),
        _ => None,
    };
    if let Some(w) = weights {
        let mut m = synthetic_llama(w);
        let mut tag = format!("tolerance-{key}");
        if let Some((name, factor)) = scaled {
            let t = m
                .tensors
                .iter_mut()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("no tensor {name}"));
            let v: Vec<f32> = t.values().iter().map(|x| x * factor).collect();
            t.fill = match t.fill {
                Fill::ExactF16(_) => Fill::ExactF16(v),
                _ => Fill::Exact(v),
            };
            tag = format!("{tag}-{name}-x{factor}");
        }
        return Some(open_file(TempGguf::write(&tag, &m), true, true));
    }
    assert!(scaled.is_none(), "only a synthetic llama can be scaled");
    if let Some(m) = dir_model(key) {
        let dir = dir_of(m)?;
        let model = load(&dir);
        // What a resident run holds is what the loader makes of the packed weights, not the file's
        // bytes, so that is what the room checks are given: the native trellis footprint, the
        // smallest a Vulkan device takes (a run on the dense fallback holds more).
        let bytes =
            infr_llama::weight_footprint_for(model.gguf(), infr_core::Exl3Weights::Native).total();
        return Some(Case {
            case: gate::Case::of_model(model).expect("the model's prompts"),
            bytes,
            _file: None,
        });
    }
    if key == SYNTHETIC_MOE {
        let file = TempGguf::write(&format!("tolerance-{key}"), &synthetic_moe());
        return Some(open_file(file, true, false));
    }
    let path = find_model(key)?;
    let bytes = std::fs::metadata(&path).map_or(0, |md| md.len());
    let model = load(&path);
    Some(Case {
        case: gate::Case::of_model(model).expect("the model's prompts"),
        bytes,
        _file: None,
    })
}

/// The prompts of a synthetic model, one per role of [`gate::PROMPTS`] (short, medium, long
/// enough to span several [`SMALL_UBATCH`] chunks), as ids of its vocabulary.
pub fn synthetic_prompts() -> Vec<Vec<u32>> {
    [12usize, 34, 180]
        .iter()
        .enumerate()
        .map(|(salt, &n)| {
            (0..n)
                .map(|i| ((i * 7 + 3 + salt * 11) % 64) as u32)
                .collect()
        })
        .collect()
}

/// The [`Case`] of a model written to `file`, which it keeps for as long as the model maps it:
/// prompted with the [`synthetic_prompts`] when `synthetic` (its vocabulary spells nothing), else
/// with [`gate::PROMPTS`]. `batched_prefill` is [`Case::batched_prefill`].
pub fn open_file(file: TempGguf, synthetic: bool, batched_prefill: bool) -> Case {
    let bytes = std::fs::metadata(file.path()).map_or(0, |md| md.len());
    let model = load(file.path());
    let case = if synthetic {
        gate::Case {
            prompts: synthetic_prompts(),
            chat_prompt: None,
            model,
            batched_prefill,
            chains: false,
            tail: None,
            deep_emulate: false,
        }
    } else {
        gate::Case {
            batched_prefill,
            ..gate::Case::of_model(model).expect("the model's prompts")
        }
    };
    Case {
        case,
        bytes,
        _file: Some(file),
    }
}

/// The name the tolerance table knows a [`MODELS`] key (or a synthetic model) by: the GGUF file
/// name, which is what a command scoring a user's model has in hand.
pub fn table_name(key: &str) -> &'static str {
    match key {
        "synthetic-f32" => "synthetic-f32",
        "synthetic-f16" => "synthetic-f16",
        SYNTHETIC_MOE => SYNTHETIC_MOE,
        _ if dir_model(key).is_some() => dir_model(key).map_or("", |m| m.table),
        _ => {
            MODELS
                .iter()
                .find(|m| m.0 == key)
                .unwrap_or_else(|| panic!("no model {key:?} in the catalogue"))
                .2
        }
    }
}

/// The cached GGUF for a [`MODELS`] key, or `None` when it is not downloaded.
pub fn find_model(key: &str) -> Option<std::path::PathBuf> {
    let &(_, repo, file) = MODELS
        .iter()
        .find(|m| m.0 == key)
        .unwrap_or_else(|| panic!("no model {key:?} in the catalogue"));
    infr_hub::Store::discover().ok()?.snapshot_file(repo, file)
}

/// The `rope.*` settings of the test environment (`INFR_ROPE_SCALING`, `INFR_ROPE_SCALE`,
/// `INFR_ROPE_YARN_ORIG_CTX`), read through the config's environment layer as the CLI reads it.
/// The shipped default (`rope.scaling = file`) when none is set.
pub fn env_rope() -> infr_core::config::RopeCfg {
    let layer = infr_core::config::ConfigLayer::env().expect("test environment config");
    EngineConfig::load_from_layers(&[layer]).rope
}

/// The shipped defaults plus the test environment's GPU knobs: `INFR_DEV`, read through the
/// config's environment layer as the CLI reads it, and [`infr_testkit::honour_env`]'s (the forced
/// wave64 path, the tuning settings and the capability masks), and the environment's `rope.*`
/// settings ([`env_rope`]): the model under test runs the rope the reference runs, which
/// `infr_testkit::env_device_config` does not carry (it is model math, not GPU configuration).
pub fn env_cfg() -> EngineConfig {
    EngineConfig {
        rope: env_rope(),
        ..infr_testkit::env_device_config()
    }
}

pub fn load(path: &std::path::Path) -> SeamModel {
    SeamModel::load_with(path, None, std::sync::Arc::new(env_cfg())).expect("model load")
}

/// The CPU reference's greedy run on `prompt` ([`gate::forced_reference`]).
pub fn forced_reference(model: &SeamModel, prompt: &[u32], n: usize) -> ForcedLogits {
    gate::forced_reference(model, prompt, n).unwrap_or_else(|e| panic!("{e:#}"))
}

/// `reference`'s tokens, and on a routed-expert model its expert selections, forced through
/// `on`, its engine configuration adjusted by `edit` ([`gate::forced`]).
pub fn forced(
    model: &SeamModel,
    on: ForcedOn,
    edit: impl FnOnce(&mut EngineConfig),
    reference: &ForcedLogits,
) -> ForcedLogits {
    forced_with(model, on, edit, PrefillHead::All, reference)
}

/// [`forced`] scoring the prefill rows `head` names.
pub fn forced_with(
    model: &SeamModel,
    on: ForcedOn,
    edit: impl FnOnce(&mut EngineConfig),
    head: PrefillHead,
    reference: &ForcedLogits,
) -> ForcedLogits {
    forced_along(model, on, edit, head, reference, reference.routing.as_ref())
}

/// [`forced_with`] along `reference`'s tokens and the expert selections `route` holds (`None`:
/// every router's own) ([`gate::forced_along`]).
pub fn forced_along(
    model: &SeamModel,
    on: ForcedOn,
    edit: impl FnOnce(&mut EngineConfig),
    head: PrefillHead,
    reference: &ForcedLogits,
    route: Option<&Routing>,
) -> ForcedLogits {
    gate::forced_along(model, on, edit, head, reference, route).unwrap_or_else(|e| panic!("{e:#}"))
}

/// [`try_score`], panicking on a row that cannot be scored.
pub fn score(
    reference: &ForcedLogits,
    test: &ForcedLogits,
    near_steady: f64,
    near_first: f64,
) -> Scored {
    try_score(reference, test, near_steady, near_first).unwrap_or_else(|e| panic!("{e}"))
}

/// One line for the measurement log with every scored position's KL, in position order, as
/// `position:KL`; a position whose top-1 differs from the reference's carries `!` and the
/// reference's margin between the two tokens in nats. For asking whether one row stands out, and
/// whether it moves with the prompt's end (`INFR_TOL_SPLIT`).
pub fn rows_line(tag: &str, reference: &ForcedLogits, test: &ForcedLogits) -> String {
    let v = reference.vocab;
    let mut line = format!("ROWS {tag} prefill_rows={}", test.prefill_rows);
    for (r, &pos) in test.positions.iter().enumerate() {
        let k = reference
            .positions
            .iter()
            .position(|&q| q == pos)
            .unwrap_or_else(|| panic!("the reference has no row at position {pos}"));
        let (want, got) = (
            &reference.logits[k * v..(k + 1) * v],
            &test.logits[r * v..(r + 1) * v],
        );
        match infr_llama::tolerance::score_row(want, got) {
            Ok(s) => line.push_str(&format!(" {pos}:{:.3e}", s.kl)),
            Err(e) => line.push_str(&format!(" {pos}:unscored({e})")),
        }
        let (a, b) = (argmax(want) as usize, argmax(got) as usize);
        if a != b {
            line.push_str(&format!("!{:.3}", want[a] - want[b]));
        }
    }
    line
}

/// One machine-readable line per phase, for the measurement log.
pub fn line(tag: &str, s: &Scored) -> String {
    let one = |phase: &str, r: &RunScore| {
        format!(
            "TOL {tag} phase={phase} n={} kl_max={:.4e} kl_mean={:.4e} cos_min={:.6} \
             cos_mean={:.6} dev_max={:.4e} dev_mean={:.4e} rank_max={} top1={}/{} near={} \
             widest_miss={:.3} worst_kl_pos={}",
            r.positions,
            r.kl.worst.value,
            r.kl.mean(),
            r.topk_cos.worst.value,
            r.topk_cos.mean(),
            r.logit_dev.worst.value,
            r.logit_dev.mean(),
            r.ref_top1_rank.worst.value,
            r.top1_scored - r.top1_misses.len(),
            r.top1_scored,
            r.near_ties,
            r.widest_miss,
            r.kl.worst.pos,
        )
    };
    s.phases()
        .iter()
        .filter(|(_, r)| r.positions > 0)
        .map(|(p, r)| one(p, r))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Configurations for diagnosis, run by [`measure`] only when `INFR_TOL_ONLY` names them and
/// scored by no gate. Each turns int8 on ([`int8_on`]: the `kernels.vulkan.i8_dot` mask set in
/// code and the four route switches pinned), though the route masks (`kernels.vulkan.mrow`,
/// `.mmv`) and a device's fp32 decode GEMV (`gemv.kq_fma`) still decide which int8
/// kernels run.
pub const DIAGNOSIS_CONFIGS: &[GpuConfig] = &[
    // The shipped configuration without the dp4a K-quant prefill GEMM (`gemm.dp4a_kq`): its
    // weights then take the `mmq` GEMM, still on int8 activations.
    GpuConfig {
        name: "gpu-no-dp4a-kq",
        edit: |c| {
            int8_on(c);
            tune_off(c, "gemm.dp4a_kq");
        },
        reference_kv: None,
    },
    // Where the int8 error a routed-expert model's routers see comes from
    // (`docs/testing/gpu-tolerance.md`, "MoE routing, int8 against float"). The router's own GEMV is
    // float in every configuration (no router dispatch of the Vulkan adapter reaches an int8
    // tier, whatever the router's dtype), so these split the int8 kernels upstream of it, at `SMALL_UBATCH` so every prefill chunk fits the small-batch MoE path. With
    // `moe.small_m` at the chunk height the routed experts take the per-row float GEMVs at every
    // row (decode already does) and every dense `Linear` keeps its int8 kernels, the decode rows'
    // too (`mmv_mw.moe_float` off).
    GpuConfig {
        name: "gpu-ub32-moe-float",
        edit: |c| {
            int8_on(c);
            c.device.ubatch = Some(SMALL_UBATCH);
            tune(c, "moe.small_m", &SMALL_UBATCH.to_string());
            tune_off(c, "mmv_mw.moe_float");
        },
        reference_kv: None,
    },
    // The other half: the dense `Linear`s (attention, shared expert, dense FFN) off the int8
    // kernels their own switches name, the routed experts' batched prefill GEMM on int8 (it needs
    // the device's dot and `moe.int8_experts`, which [`int8_on`] pins on) with the plain quantizer
    // (`quant_q8.experts_hi` off). A device without cooperative matrices keeps its dense prefill
    // GEMM on int8 here too: `nc_gemm_choice` picks the int8 `mmq` tile on `i8_dot` and
    // `gemm.mmq`, which also gates the coopmat tier's Q4_K arm;
    // only `mmq_fallback` off takes that GEMM away (the last entry).
    GpuConfig {
        name: "gpu-ub32-dense-float",
        edit: dense_float_ub32,
        reference_kv: None,
    },
    // Both halves: on a device without cooperative matrices, the dense prefill GEMM is the one
    // int8 kernel left; on one with them, nothing int8 runs.
    GpuConfig {
        name: "gpu-ub32-both-float",
        edit: both_float_ub32,
        reference_kv: None,
    },
    // Both halves with the non-coopmat tiled GEMM off (`mmq_fallback`), so a device without
    // cooperative matrices runs its dense prefill on the float GEMVs: `i8_dot` on, no int8 kernel
    // dispatched on the routed path.
    GpuConfig {
        name: "gpu-ub32-both-float-nofallback",
        edit: |c| {
            both_float_ub32(c);
            c.kernels.vulkan.mmq_fallback = false;
        },
        reference_kv: None,
    },
    // The routed experts' batched GEMMs back on the plain int8 quantizer (the tuning parameter
    // `quant_q8.experts_hi` off, `docs/testing/gpu-tolerance.md`), everything else as shipped: at the
    // shipped chunk height and at `SMALL_UBATCH`, beside `gpu` and `gpu-ub32`.
    GpuConfig {
        name: "gpu-no-experts-hi",
        edit: no_experts_hi,
        reference_kv: None,
    },
    GpuConfig {
        name: "gpu-ub32-no-experts-hi",
        edit: |c| {
            no_experts_hi(c);
            c.device.ubatch = Some(SMALL_UBATCH);
        },
        reference_kv: None,
    },
    // The dense decode GEMVs on float activations, everything else as shipped: the tuning
    // parameter `mmv_mw.decode_int8` pinned off empties the int8 decode set, so
    // a decode row's dense `Linear`s take the dequantizing GEMVs; a prefill chunk keeps its int8
    // multi-row GEMVs and GEMMs, and the routed experts their int8 batched GEMM. A model with
    // routed experts already runs this way as shipped (`mmv_mw.moe_float`).
    GpuConfig {
        name: "gpu-dense-decode-float",
        edit: |c| {
            int8_on(c);
            tune_off(c, "mmv_mw.decode_int8");
        },
        reference_kv: None,
    },
    // A routed-expert model's one-row `Linear`s back on the int8 decode GEMVs (the tuning
    // parameter `mmv_mw.moe_float` off), everything else as shipped; a dense model runs exactly
    // what `gpu` runs (`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`).
    GpuConfig {
        name: "gpu-moe-decode-int8",
        edit: |c| {
            int8_on(c);
            tune_off(c, "mmv_mw.moe_float");
        },
        reference_kv: None,
    },
    // Both MoE switches off: the routed-expert configuration shipped before they went on.
    GpuConfig {
        name: "gpu-moe-switches-off",
        edit: |c| {
            no_experts_hi(c);
            tune_off(c, "mmv_mw.moe_float");
        },
        reference_kv: None,
    },
];

/// `gpu-no-experts-hi`'s edit: the tuning parameter `quant_q8.experts_hi` off, the packed int8
/// dot on.
fn no_experts_hi(c: &mut EngineConfig) {
    int8_on(c);
    tune_off(c, "quant_q8.experts_hi");
}

/// The packed int8 dot on: the config mask (`kernels.vulkan.i8_dot`) set in code over any lower
/// layer, and the int8 routes' own tuning parameters (`gemm.mmq`, `mmv_mrow.enabled`,
/// `moe.int8_experts`, `mmv_decode.enabled`) pinned on, which the mask alone cannot override. The
/// per-format decode set (`mmv_mw.decode_int8@dtype`) is left to the configuration: a
/// `dense_float` edit pins it off on purpose.
pub fn int8_on(c: &mut EngineConfig) {
    c.kernels.vulkan.i8_dot = true;
    for key in [
        "gemm.mmq",
        "mmv_mrow.enabled",
        "moe.int8_experts",
        "mmv_decode.enabled",
    ] {
        tune(c, key, "true");
    }
}

/// The boolean tuning parameter `key` off.
fn tune_off(c: &mut EngineConfig, key: &str) {
    tune(c, key, "false");
}

/// The tuning parameter `key` pinned to `value` in code, above every config layer, so neither a
/// table row nor another layer of the test environment overrides it.
fn tune(c: &mut EngineConfig, key: &str, value: &str) {
    c.kernels.vulkan.tune.pin(key, value);
}

/// `gpu-ub32-both-float`'s edit: [`dense_float_ub32`] with every row on the small-batch MoE path.
fn both_float_ub32(c: &mut EngineConfig) {
    dense_float_ub32(c);
    tune(c, "moe.small_m", &SMALL_UBATCH.to_string());
}

/// `gpu-ub32-dense-float`'s edit: [`vulkan_float`] with `i8_dot` left on, at [`SMALL_UBATCH`], the
/// routed experts' batched GEMM on the plain quantizer.
fn dense_float_ub32(c: &mut EngineConfig) {
    vulkan_float(c);
    c.kernels.vulkan.i8_dot = true;
    c.device.ubatch = Some(SMALL_UBATCH);
    no_experts_hi(c);
}

/// The prompt indices of `case` that `prompts` (`INFR_TOL_PROMPTS`) selects, in order.
pub fn selected_prompts(n_prompts: usize, prompts: Option<&[usize]>) -> Vec<usize> {
    (0..n_prompts)
        .filter(|pi| prompts.is_none_or(|p| p.contains(pi)))
        .collect()
}

/// The reference [`gate::Case`] for [`measure`]: [`reference_case`] restricted to the prompt
/// indices in `selected`, so the reference model loads under [`reference_engine_config`] (with the
/// environment's rope and no GPU settings) and keys the cache identically to [`gate`] and
/// [`gate_deep`].
pub fn measure_reference_case(case: &Case, selected: &[usize]) -> gate::Case {
    let mut ref_case = reference_case(case);
    ref_case.prompts = selected
        .iter()
        .map(|&pi| case.prompts[pi].clone())
        .collect();
    ref_case
}

/// Build [`Reference`] for `ref_case`, serving and storing through `cache` when given (with the
/// same canary check as [`gate`] and [`gate_deep`]).
pub fn reference_with_cache<'a>(
    ref_case: &'a gate::Case,
    cache: Option<&'a RefCache>,
) -> Reference<'a> {
    match cache {
        Some(c) => Reference::cached(ref_case, c),
        None => Reference::new(ref_case),
    }
    .unwrap_or_else(|e| panic!("{e:#}"))
}

/// Resolve the per-configuration KV reference for [`measure`] through `reference`'s oracle (and
/// therefore its cache), returning `(kv_reference, computed_secs, read_secs)`.
pub fn measure_kv_reference(
    reference: &Reference<'_>,
    r: &ForcedLogits,
    kv: Option<(&str, &str)>,
) -> (Option<ForcedLogits>, f64, f64) {
    let Some((k, v)) = kv else {
        return (None, 0.0, 0.0);
    };
    let before = reference.oracle().seconds();
    let kv_ref = reference
        .along_kv(r, (k, v))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let after = reference.oracle().seconds();
    (
        Some(kv_ref),
        (after.computed - before.computed).max(0.0),
        (after.read - before.read).max(0.0),
    )
}

/// The three reference-timing summary lines matching [`gate::check_cached`].
pub fn format_ref_time_lines(key: &str, spent: Seconds) -> [String; 3] {
    [
        format!(
            "time {key}: the CPU reference's weights hashed {:.1}s",
            spent.hashed
        ),
        format!(
            "time {key}: the CPU reference computed {:.1}s",
            spent.computed
        ),
        format!(
            "time {key}: the CPU reference read from the cache {:.1}s",
            spent.read
        ),
    ]
}

/// The three-way measurement on one model: CPU production against the CPU reference, then each
/// [`GPU_CONFIGS`] entry against the CPU reference (run with the configuration's KV format) and
/// against CPU production. Both the main CPU reference (shallow or deep) and each configuration's
/// `reference_kv` CPU reference are served from and stored in [`ref_cache`] (`INFR_TOL_REFCACHE`),
/// keyed and canaried as [`gate`] and [`gate_deep`] do. `INFR_TOL_NO_REPLAY` runs the Vulkan
/// decode on the per-token static path (what the scratch mutations need). `INFR_TOL_SPLIT` (a
/// token count) moves the end of the prompt: the reference's greedy sequence is kept, its first
/// that-many tokens are fed as the prompt and the rest forced, so the same positions are scored
/// with the prefill-to-decode boundary elsewhere; the forced run refuses a prompt shorter than its
/// batched prefill needs (the check at the top of `seam::forced_run`). `INFR_TOL_ROWS` adds a
/// [`rows_line`] per comparison and the kernels the run built. On a routed-expert model every run
/// is forced along the reference's expert selections and a [`route_line`] per comparison gives its
/// own; `INFR_TOL_OWN_ROUTING` leaves the CPU production and Vulkan runs on their own routers'
/// selections instead (what a user gets), the comparison a router near tie throws off
/// (`docs/testing/gpu-tolerance.md`), for telling a routing difference from an arithmetic one. The
/// `{name}-cpuprod` lines then compare two runs that each followed their own routers, not one
/// routing. `INFR_TOL_DEPTH` (a positive token count, [`parse_tol_depth`]) scores the deep case at
/// that depth instead ([`open_deep_case`]): its tail and decode rows, against the reference alone
/// (no CPU production run), once the host has the memory for it ([`deep_host_verdict`]).
pub fn measure(key: &str) {
    let count = |k: &str, v: Option<String>| v.map(|v| v.parse::<usize>().expect(k));
    let depth = parse_tol_depth(env_tol_depth_raw().as_deref()).unwrap_or_else(|e| panic!("{e}"));
    let opened = match depth {
        Some(d) => open_deep_case(key, d),
        None => open_case(key),
    };
    let Some(case) = opened else {
        eprintln!("skip: {key} not in the HF cache");
        return;
    };
    if depth.is_some() {
        let dev = test_device().map(|(integrated, _, _)| integrated);
        let host = deep_host_verdict(
            &case,
            dev.unwrap_or(true),
            false,
            infr_core::hostmem::available_bytes(),
            infr_plat::mem::total(),
        );
        if let Err(why) = host {
            eprintln!("skip: {key} {why}");
            return;
        }
    }
    let only: Option<Vec<String>> = std::env::var("INFR_TOL_ONLY")
        .ok()
        .map(|v| v.split(',').map(str::to_string).collect());
    let no_replay = std::env::var_os("INFR_TOL_NO_REPLAY").is_some();
    // Diagnosis knobs: the submit-splitter cap, the prefill chunk height, which prefill rows get
    // the harness's head, and which prompts run.
    let submit = count("INFR_TOL_SUBMIT", std::env::var("INFR_TOL_SUBMIT").ok());
    let ubatch = count("INFR_TOL_UBATCH", std::env::var("INFR_TOL_UBATCH").ok());
    let head = match std::env::var("INFR_TOL_HEAD").as_deref() {
        Ok("last") => PrefillHead::LastOfChunk,
        Ok("off") => PrefillHead::Off,
        _ => PrefillHead::All,
    };
    let prompts: Option<Vec<usize>> = std::env::var("INFR_TOL_PROMPTS").ok().map(|v| {
        v.split(',')
            .map(|i| i.parse().expect("prompt index"))
            .collect()
    });
    let split = count("INFR_TOL_SPLIT", std::env::var("INFR_TOL_SPLIT").ok());
    let rows = std::env::var_os("INFR_TOL_ROWS").is_some();
    let own_routing = std::env::var_os("INFR_TOL_OWN_ROUTING").is_some();
    let selected = selected_prompts(case.prompts.len(), prompts.as_deref());
    if selected.is_empty() {
        return;
    }
    let ref_case = measure_reference_case(&case, &selected);
    let reference = reference_with_cache(&ref_case, ref_cache());
    let model = &case.model;
    for (si, &pi) in selected.iter().enumerate() {
        let ids = &case.prompts[pi];
        // A deep prompt scores its tail, whatever INFR_TOL_HEAD says: every row of it would be
        // gigabytes of logits.
        let head = if depth.is_some() {
            case.head(ids)
        } else {
            head
        };
        let mut r = reference.runs[si].clone();
        if let Some(p) = split {
            // The same sequence with the prompt ending at `p`: on the CPU reference the rows are
            // the greedy run's (`forced_run_reproduces_the_cpu_reference_on_every_path`); only
            // which of them the batched prefill produced changes.
            let seq = r.seq;
            assert!(p < seq.len(), "INFR_TOL_SPLIT is past the sequence's end");
            let q = Query {
                prompt: &seq[..p],
                steps: seq.len() - p,
                head: PrefillHead::All,
                pick: Pick::Along(&seq[p..]),
                route: None,
                kv: None,
            };
            r = reference
                .oracle()
                .run(&q)
                .expect("cpu reference run at the moved prompt end");
        }
        let t0 = std::time::Instant::now();
        // At depth the CPU production run costs minutes and sets no row, so it is left out.
        let prod = depth.is_none().then(|| {
            forced_along(
                model,
                ForcedOn::Cpu,
                |_| {},
                PrefillHead::All,
                &r,
                r.routing.as_ref().filter(|_| !own_routing),
            )
        });
        let t_prod = t0.elapsed();
        let tag = |what: &str| format!("model={key} prompt={pi} len={} {what}", ids.len());
        if let Some(prod) = &prod {
            println!(
                "{}",
                line(&tag("pair=cpuprod-ref"), &score(&r, prod, 0.0, 0.0))
            );
            if let Some(l) = route_line(&tag("pair=cpuprod-ref"), &r, prod) {
                println!("{l}");
            }
        }
        let named = |name: &str| only.as_ref().is_some_and(|o| o.iter().any(|n| n == name));
        let diagnosis = DIAGNOSIS_CONFIGS.iter().filter(|c| named(c.name));
        let gated = GPU_CONFIGS
            .iter()
            .filter(|c| only.is_none() || named(c.name));
        let mut prompt_kv_computed = 0.0;
        let mut prompt_kv_read = 0.0;
        for &GpuConfig {
            name,
            edit,
            reference_kv: kv,
        } in gated.chain(diagnosis)
        {
            let (kv_ref, kv_computed, kv_read) = measure_kv_reference(&reference, &r, kv);
            prompt_kv_computed += kv_computed;
            prompt_kv_read += kv_read;
            let target_ref = kv_ref.as_ref().unwrap_or(&r);
            let t0 = std::time::Instant::now();
            let g = forced_along(
                model,
                ForcedOn::Vulkan,
                |c| {
                    edit(c);
                    c.kernels.vulkan.no_replay |= no_replay;
                    if submit.is_some() {
                        c.device.submit_dispatches = submit;
                    }
                    if ubatch.is_some() {
                        c.device.ubatch = ubatch;
                    }
                },
                head,
                &r,
                r.routing.as_ref().filter(|_| !own_routing),
            );
            let t_gpu = t0.elapsed();
            println!(
                "{}",
                line(
                    &tag(&format!("pair={name}-ref")),
                    &score(target_ref, &g, 0.0, 0.0)
                )
            );
            if let Some(prod) = &prod {
                println!(
                    "{}",
                    line(
                        &tag(&format!("pair={name}-cpuprod")),
                        &score(prod, &g, 0.0, 0.0)
                    )
                );
            }
            if let Some(l) = route_line(&tag(&format!("pair={name}-ref")), &r, &g) {
                println!("{l}");
            }
            if rows {
                println!(
                    "{}",
                    rows_line(&tag(&format!("pair={name}-ref")), target_ref, &g)
                );
                println!("KERNELS {} {:?}", tag(&format!("pair={name}")), g.kernels);
            }
            if kv.is_some() {
                eprintln!(
                    "time {key} prompt {pi} {name}: {:.1}s (kv reference: computed {:.1}s, read {:.1}s)",
                    t_gpu.as_secs_f64(),
                    kv_computed,
                    kv_read,
                );
            } else {
                eprintln!("time {key} prompt {pi} {name}: {:.1}s", t_gpu.as_secs_f64());
            }
        }
        eprintln!(
            "time {key} prompt {pi}: kv reference computed {:.1}s, read {:.1}s, cpu production {:.1}s",
            prompt_kv_computed,
            prompt_kv_read,
            t_prod.as_secs_f64()
        );
    }
    for line in format_ref_time_lines(key, reference.oracle().seconds()) {
        eprintln!("{line}");
    }
}

/// The longest one [`gate`] call may run. A forced run that stops making progress (the integrated
/// GPU's long Float runs did; `docs/testing/gpu-tolerance.md`, "Running it") fails the test with a
/// message saying so, rather than holding the gate until someone notices (CPU reference compute
/// does not count: [`watchdog`]). About 4.5 times the slowest test measured (LFM3, both files, on
/// the integrated GPU), so a slower device has room. The bound is per call: a test that calls
/// `gate` twice can run twice as long, and with the test process ended the tests after it in the
/// same process do not run (each nextest test is its own process; plain `cargo test` is one).
pub const GATE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20 * 60);

/// Fails the whole test process with a message if it is still alive when the deadline passes;
/// dropping it disarms it. Each nextest test is its own process, so this ends only the test it
/// guards.
pub struct Watchdog(Option<std::sync::mpsc::Sender<()>>);

impl Drop for Watchdog {
    fn drop(&mut self) {
        // Closing the channel wakes the watcher, which then exits quietly.
        self.0.take();
    }
}

/// Arm a [`Watchdog`] for `what` with the deadline `limit`, plus every second this process spends
/// computing CPU reference runs after it is armed, credited as each run finishes
/// ([`reference_compute_time`](infr_llama::tolerance::oracle::reference_compute_time); a single
/// run longer than the time left is not excused until it ends): a cold gate computes an emulated
/// reference per summation order and prompt, which is CPU work that cannot be the GPU hang this
/// guards against, while a hung GPU run computes nothing and so earns no extra time. Under plain
/// `cargo test` the tests of one process share the credit.
pub fn watchdog(what: &str, limit: std::time::Duration) -> Watchdog {
    use infr_llama::tolerance::oracle::reference_compute_time;
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let what = what.to_string();
    let armed = std::time::Instant::now();
    let baseline = reference_compute_time();
    std::thread::spawn(move || loop {
        let credit = reference_compute_time().saturating_sub(baseline);
        let remaining = (limit + credit).saturating_sub(armed.elapsed());
        if remaining.is_zero() {
            // Straight to the process's stderr: this thread inherits libtest's output capture,
            // which `eprintln!` would write into and `exit` would then discard.
            use std::io::Write;
            let msg = format!(
                "FAIL: {what} still running after {} s ({} s of CPU reference compute excused): \
                 a hang, not a tolerance result; stopping the test process \
                 (docs/testing/gpu-tolerance.md, Running it)\n",
                armed.elapsed().as_secs(),
                credit.as_secs()
            );
            // A failed write leaves the exit status as the only report; nothing else can carry it.
            let _ = std::io::stderr().write_all(msg.as_bytes());
            std::process::exit(1);
        }
        // Wake when the deadline would pass without more credit, or at once on disarm; a second's
        // cap picks up credit earned meanwhile.
        match rx.recv_timeout(remaining.min(std::time::Duration::from_secs(1))) {
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            _ => return,
        }
    });
    Watchdog(Some(tx))
}

/// The config edit of the [`GPU_CONFIGS`] entry named `name`.
pub fn gpu_config_edit(name: &str) -> fn(&mut EngineConfig) {
    gate::gpu_config(name)
        .unwrap_or_else(|e| panic!("{e:#}"))
        .edit
}

/// The device the tests load on, if a Vulkan backend opens: `(integrated, name, backend)`, the
/// backend being the one opened here, which nothing has allocated on yet.
fn test_device() -> Option<(bool, String, infr_vulkan::VulkanBackend)> {
    let vk = infr_testkit::gpu_or_skip(infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(
        env_cfg(),
    )))?;
    let dev = infr_vulkan::VulkanBackend::enumerate_devices(&env_cfg())
        .ok()?
        .into_iter()
        .find(|d| d.is_default_pick)?;
    Some((
        dev.integrated,
        format!("Vulkan{} ({})", dev.index, dev.name),
        vk,
    ))
}

/// The name of the device the tests load on, if a Vulkan backend opens.
pub fn device_name() -> Option<String> {
    test_device().map(|(_, name, _)| name)
}

/// [`open_case`], or `None` with a printed `skip:` line when the model is not downloaded (a
/// failure instead under `INFR_TEST_REQUIRE_MODELS`).
pub fn open_or_skip(key: &str) -> Option<Case> {
    let case = open_case(key);
    if case.is_none() {
        not_downloaded(key);
    }
    case
}

/// A missing model: a failure under `INFR_TEST_REQUIRE_MODELS`, else a printed `skip:` line.
fn not_downloaded(key: &str) {
    assert!(
        std::env::var_os("INFR_TEST_REQUIRE_MODELS").is_none(),
        "{key} is not in the HF cache (or the directory its variable names), and \
         INFR_TEST_REQUIRE_MODELS requires it"
    );
    eprintln!("skip: {key} {NOT_DOWNLOADED}");
}

/// Why a missing model's case cannot run.
const NOT_DOWNLOADED: &str = "not in the HF cache (or the directory its variable names)";

impl NotScored {
    /// [`open_or_skip`], recording a model that is not downloaded.
    pub fn open(&mut self, key: &str) -> Option<Case> {
        let case = open_or_skip(key);
        if case.is_none() {
            self.record(key, None, NOT_DOWNLOADED);
        }
        case
    }

    /// The device of a placement, or `None` with the case `subject` logged and recorded as skipped.
    pub fn placed(&mut self, subject: &str, placed: Result<String, Skip>) -> Option<String> {
        placed.map_err(|skip| self.skip(subject, skip)).ok()
    }

    /// Every case of a check that needs all of `keys`, as `load` gives them; `None` when any
    /// cannot run, with each recorded: `load` records the ones it refuses, and the rest are
    /// recorded here, since the check never scores them either.
    pub fn all_cases<T>(
        &mut self,
        keys: &[&str],
        mut load: impl FnMut(&mut Self, &str) -> Option<T>,
    ) -> Option<Vec<T>> {
        let (mut loaded, mut missing) = (Vec::new(), Vec::new());
        for &key in keys {
            match load(self, key) {
                Some(case) => loaded.push((key, case)),
                None => missing.push(key),
            }
        }
        if missing.is_empty() {
            return Some(loaded.into_iter().map(|(_, case)| case).collect());
        }
        let why = format!("the check also needs {}", missing.join(" and "));
        for (key, _) in &loaded {
            eprintln!("skip: {key} {why}");
            self.record(key, None, &why);
        }
        None
    }

    /// Log and record each run of the case `subject` that the environment's rope left out of
    /// `plan` ([`gate::runs_under_rope`]). Nothing with the file's own rope. [`measure`] gates
    /// nothing and keeps every run.
    pub fn dropped_runs(&mut self, subject: &str, plan: &gate::RopeRuns) {
        let why = concat!(
            "under YaRN: its gain amplifies a quantized path's error past the rows, which are ",
            "calibrated without it (docs/testing/gpu-tolerance.md, \"Under YaRN\")"
        );
        for run in &plan.skipped {
            let run = format!("{subject} run {run}");
            eprintln!("skip: {run} {why}");
            self.record(&run, None, why);
        }
    }

    /// [`resident_device_for`], recording a case it skips.
    pub fn resident_device(&mut self, key: &str, bytes: u64) -> Option<String> {
        self.placed(key, placement(bytes, bytes))
    }
}

/// The device the `key` model's `bytes` of model files will run on, named, for a run that is
/// resident, one backend at a time, as the gate's runs are; `None`, with a printed `skip:` line,
/// without a Vulkan device, on an integrated device without the host memory for them, or on a
/// discrete device without the room for a resident run of it (`placement_room::resident_floor`).
pub fn resident_device_for(key: &str, bytes: u64) -> Option<String> {
    checked_device(key, bytes, bytes)
}

/// [`resident_device_for`] for a test that holds a second CPU copy of the model beside the run, as
/// the planted-defect tests do (the clean model and the planted one are open together, but only
/// one of them runs on the device): the host room is priced for both copies, the device room for
/// the one that runs.
#[cfg(feature = "mutations")]
pub fn resident_device_beside_copy_for(key: &str, bytes: u64) -> Option<String> {
    checked_device(key, 2 * bytes, bytes)
}

/// The device a resident run of `device_bytes` of model files will run on, named, with
/// `host_bytes` held in host memory beside it; `None`, with a printed `skip:` line, where
/// [`placement`] refuses it.
fn checked_device(key: &str, host_bytes: u64, device_bytes: u64) -> Option<String> {
    placement(host_bytes, device_bytes)
        .map_err(|skip| skip.log(key))
        .ok()
}

/// The device [`checked_device`] names, or why the run cannot be made: without a Vulkan device,
/// without the host room for `host_bytes` (`hostroom::host_room`), or on a discrete device below
/// the resident floor for `device_bytes` (`hostroom::resident_device_verdict`, read on the backend
/// [`test_device`] opens).
fn placement(host_bytes: u64, device_bytes: u64) -> Result<String, Skip> {
    let Some((integrated, device, vk)) = test_device() else {
        return Err(Skip::no_device());
    };
    let verdict = hostroom::host_room(integrated, host_bytes).and_then(|()| {
        if integrated {
            Ok(())
        } else {
            hostroom::resident_device_verdict(&vk, device_bytes)
        }
    });
    drop(vk);
    placed_on(device, verdict)
}

/// `device`, or the skip a room `verdict` against it makes.
pub fn placed_on(device: String, verdict: Result<(), String>) -> Result<String, Skip> {
    match verdict {
        Ok(()) => Ok(device),
        Err(why) => Err(Skip {
            device: Some(device),
            why,
        }),
    }
}

/// The end of a gate: what `verdict` failed on. A fault of the harness or of the run
/// ([`gate::Verdict::harness_failures`]: a row that could not be scored, a non-finite logit, a
/// reference with no batched prefill, a greedy recording or chain failure) and any comparison
/// with a bound ([`gate::Verdict::bound_failures`]) both fail the test. An `Err` from
/// [`gate::check_cached`] panics before this. A run with both lists names both in its one panic.
///
/// Stale known-defect entries fail on every device. Unexpected shadow failures are in those two
/// lists, so fail here, only where the shadow gate binds ([`gate::GateMode`]), and on a switched
/// device it binds in place of the tolerance rows.
pub fn settle(subject: &str, verdict: &gate::Verdict) {
    let harness = verdict.harness_failures();
    let bounds = verdict.bound_failures();
    let stale: Vec<String> = verdict
        .stale_known_defects()
        .into_iter()
        .filter(|s| !harness.contains(s))
        .collect();
    if !harness.is_empty() || !bounds.is_empty() || !stale.is_empty() {
        let mut why = Vec::new();
        if !harness.is_empty() {
            why.push(format!(
                "failed in the harness, not on a bound:\n  {}",
                harness.join("\n  ")
            ));
        }
        if !bounds.is_empty() {
            why.push(format!(
                "outside the GPU tolerance of the CPU reference:\n  {}",
                bounds.join("\n  ")
            ));
        }
        if !stale.is_empty() {
            why.push(format!(
                "has stale known-defect entry(ies) (remove from KNOWN_DEFECTS):\n  {}",
                stale.join("\n  ")
            ));
        }
        panic!("{subject} {}", why.join("\nand "));
    }
}

/// The gate ([`gate::check`], with the runs the table's rows give the `key` model,
/// [`gate::runs_for`]): each run within the model's rows of the CPU reference on every prompt,
/// then the greedy check. Skips, with a printed line and a record in `unscored`, without the model
/// (failing instead under `INFR_TEST_REQUIRE_MODELS`), without a Vulkan device, on an integrated
/// device without the host memory for the model, and on a discrete one without the room for a
/// resident run of it ([`resident_device_for`]). Fails a run that outlives [`GATE_TIMEOUT`].
/// Prints every measured value, so a new device's numbers can be read off the log.
///
/// Under an opt-in YaRN in the environment ([`env_rope`]) only the float runs are made and gated
/// against the emulated CPU reference via plan 23 S7's data-type bounds ([`gate::GateMode::Emulated`],
/// [`gate::runs_under_rope`], `docs/testing/gpu-tolerance.md`, "Under YaRN").
pub fn gate(key: &str, unscored: &mut NotScored) {
    gate_with(
        key,
        unscored,
        |case| placement(case.bytes, case.bytes),
        |unscored, case, device| score_case(key, unscored, case, device),
    );
}

/// [`gate`] with its two device steps passed in: `place` names the device the case runs on or why
/// it cannot, and `score` gates it there.
pub fn gate_with(
    key: &str,
    unscored: &mut NotScored,
    place: impl FnOnce(&Case) -> Result<String, Skip>,
    score: impl FnOnce(&mut NotScored, &Case, &str),
) {
    let _guard = watchdog(&format!("the {key} tolerance case"), GATE_TIMEOUT);
    let Some(case) = unscored.open(key) else {
        return;
    };
    let Some(device) = unscored.placed(key, place(&case)) else {
        return;
    };
    score(unscored, &case, &device);
}

/// [`gate`]'s comparisons of an opened `case` on `device`.
fn score_case(key: &str, unscored: &mut NotScored, case: &Case, device: &str) {
    let reference = reference_case(case);
    let cache = ref_cache();
    let t_case = std::time::Instant::now();
    let table = table_name(key);
    let runs = gate::runs_for(table).unwrap_or_else(|| panic!("no tolerance row for {table}"));
    let plan = gate::runs_under_rope(&runs, &env_rope());
    unscored.dropped_runs(key, &plan);
    let verdict = gate::check_cached(key, table, &reference, case, &plan.runs, cache, &mut |e| {
        println!("{e}")
    })
    .unwrap_or_else(|e| panic!("{e:#}"));
    for n in verdict.not_exercised() {
        eprintln!("{n}");
    }
    eprintln!(
        "time {key}: {:.1}s on {device}",
        t_case.elapsed().as_secs_f64()
    );
    settle(key, &verdict);
}

/// The text of the deep case's prompt: a frozen concatenation of files of this repository, its
/// first line naming them and the commit they were taken at. Real text, not a repetition: a
/// prompt that repeats itself turns attention into copying, whose confident rows hide errors.
pub const DEEP_TEXT: &str = include_str!("../fixtures/deep_context.txt");

/// The deep case's prompt for `model`: the first [`gate::deep_prompt_len`]`(depth)` tokens of
/// [`DEEP_TEXT`].
///
/// # Panics
///
/// When the text is shorter than that in `model`'s tokens, naming both lengths.
pub fn deep_prompt(model: &SeamModel, depth: usize) -> Vec<u32> {
    let mut ids = model.encode(DEEP_TEXT).expect("encode the deep text");
    let want = gate::deep_prompt_len(depth);
    assert!(
        ids.len() >= want,
        "the deep text is {} tokens of this model, short of the {want} a depth of {depth} needs",
        ids.len()
    );
    ids.truncate(want);
    ids
}

/// The deep case of a [`MODELS`] key ([`open_case`] with its prompts replaced by
/// [`deep_prompt`] at `depth`, scored on its tail of [`gate::DEEP_TAIL`] rows), or `None` when
/// the model is not downloaded.
pub fn open_deep_case(key: &str, depth: usize) -> Option<Case> {
    let mut case = open_case(key)?;
    make_deep(&mut case, depth);
    Some(case)
}

/// Turn `case` into its deep case at `depth`: [`deep_prompt`] its one prompt, scored on its tail
/// of [`gate::DEEP_TAIL`] rows, with no chat prompt.
pub fn make_deep(case: &mut Case, depth: usize) {
    case.prompts = vec![deep_prompt(&case.model, depth)];
    case.chat_prompt = None;
    case.tail = Some(gate::DEEP_TAIL);
}

/// An upper bound on the KV cache `case`'s longest prompt and its decode steps take, in bytes:
/// every layer at full attention with f32 rows of the wider head, so that no format, sliding
/// window or recurrent layer makes the bound short.
pub fn kv_upper_bytes(case: &Case) -> u64 {
    let c = case.model.config();
    let ctx = case.prompts.iter().map(Vec::len).max().unwrap_or(0) + N_DECODE;
    let row = c.n_layer * 2 * c.n_kv.max(c.n_kv_swa) * c.head_dim.max(c.head_dim_swa) * 4;
    (ctx * row) as u64
}

/// Whether the host has the memory for a deep case of `case` on a device that is `integrated`
/// or not, with `available` and `total` the host's memory: the CPU reference holds the model
/// ([`hostroom::UNIFIED_RESIDENT_FACTOR`] per file byte) and its KV cache at depth
/// ([`kv_upper_bytes`]) and so does a run on an integrated device, whose memory is the host's;
/// both hold their logit rows; a case that `emulates` also holds the logit rows of an emulated
/// reference run per [`SumOrder`], all at once, until they are scored against each other; and
/// [`hostroom::unified_host_margin`] stays free for the other sessions on the machine. Unlike the
/// short prompts' rule this holds on a discrete device too,
/// for the reference's sake. `Err` says why not.
pub fn deep_host_verdict(
    case: &Case,
    integrated: bool,
    emulates: bool,
    available: Option<u64>,
    total: Option<u64>,
) -> Result<(), String> {
    let one = deep_reference_bytes(case);
    let rows = (gate::DEEP_TAIL + N_DECODE) * case.model.config().vocab * 4;
    // The reference's rows and the run's, then one set per emulated order.
    let sets = 2 + if emulates { SumOrder::ALL.len() } else { 0 };
    let need = one * (1 + u64::from(integrated))
        + (sets * rows) as u64
        + hostroom::unified_host_margin(total);
    let gb = |b: u64| b as f64 / 1e9;
    match available {
        None => Err("no figure for free host memory, so nothing shows the deep case fits".into()),
        Some(a) if a < need => {
            Err(format!(
            "the deep case needs {:.1} GB of host memory (the reference{}: model and KV at depth, \
             the logit rows{}, the margin); {:.1} GB available",
            gb(need),
            if integrated { " and the device run" } else { "" },
            if emulates {
                " with the emulated runs'"
            } else {
                ""
            },
            gb(a)
        ))
        }
        Some(_) => Ok(()),
    }
}

/// The device a deep case runs on, named, or why it cannot: without a Vulkan device, without the
/// host memory for `refs` CPU references of `case` at depth beside the run ([`deep_host_verdict`]
/// per reference), or without the device room for a resident run ([`placement`]). Checked before
/// anything runs.
pub fn deep_placement(case: &Case, refs: u64) -> Result<String, Skip> {
    let Some((integrated, device, vk)) = test_device() else {
        return Err(Skip::no_device());
    };
    // A switched card emulates its deep cases whatever the case asks.
    let report = vk.tuning_report();
    let env = RunEnv {
        has_f16_coopmat: infr_core::backend::Backend::capabilities(&vk).f16_coopmat(),
        arch: Some(report.device.arch),
        driver: report.device.driver.clone(),
        device_id: Some(report.device.device_id),
        integrated: Some(report.device.integrated),
        ..RunEnv::no_coopmat()
    };
    let emulates = case.deep_emulate || switch_over::is_switched(&env);
    drop(vk);
    let host = deep_host_verdict(
        case,
        integrated,
        emulates,
        infr_core::hostmem::available_bytes()
            .map(|a| a.saturating_sub((refs - 1) * deep_reference_bytes(case))),
        infr_plat::mem::total(),
    );
    placed_on(device, host)?;
    placement(case.bytes, case.bytes)
}

/// What one CPU reference of `case` at depth holds in host memory, as [`deep_host_verdict`]
/// prices it: the model ([`hostroom::UNIFIED_RESIDENT_FACTOR`] per file byte) and its KV cache
/// ([`kv_upper_bytes`]).
pub fn deep_reference_bytes(case: &Case) -> u64 {
    case.bytes * hostroom::UNIFIED_RESIDENT_FACTOR + kv_upper_bytes(case)
}

/// Parse `INFR_TOL_DEPTH` (`setting`): `None` when unset, `Some(tokens)` for a positive token
/// count, and an error naming the variable and value otherwise. Shared by [`measure`] and
/// [`gate_deep`] (through [`gate_deep_depth`]).
pub fn parse_tol_depth(setting: Option<&str>) -> Result<Option<usize>, String> {
    let Some(raw) = setting else {
        return Ok(None);
    };
    let n = raw
        .parse::<usize>()
        .map_err(|e| format!("INFR_TOL_DEPTH={raw:?}: {e}"))?;
    if n == 0 {
        return Err(format!(
            "INFR_TOL_DEPTH={raw:?}: expected a positive token count"
        ));
    }
    Ok(Some(n))
}

/// The depth [`gate_deep`] runs at for `INFR_TOL_DEPTH`'s value (`setting`): [`gate::DEEP_DEPTH`]
/// when unset, else the parsed token count ([`parse_tol_depth`]).
pub fn gate_deep_depth(setting: Option<&str>) -> Result<usize, String> {
    Ok(parse_tol_depth(setting)?.unwrap_or(gate::DEEP_DEPTH))
}

/// Read `INFR_TOL_DEPTH` from the process environment: `None` when unset, `Some(value)` when set,
/// panicking on a non-UTF-8 value.
fn env_tol_depth_raw() -> Option<String> {
    match std::env::var("INFR_TOL_DEPTH") {
        Ok(v) => Some(v),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(v)) => {
            panic!("INFR_TOL_DEPTH={v:?}: not valid UTF-8")
        }
    }
}

/// Parse `INFR_TOL_DEEP_EMULATE` (`setting`): `false` when unset, `"0"`, or `"false"`; `true`
/// for `"1"` or `"true"`; and an error naming the variable and value otherwise.
pub fn parse_tol_deep_emulate(setting: Option<&str>) -> Result<bool, String> {
    match setting {
        None | Some("0") | Some("false") => Ok(false),
        Some("1") | Some("true") => Ok(true),
        Some(other) => Err(format!(
            "INFR_TOL_DEEP_EMULATE={other:?}: expected 0, 1, false or true"
        )),
    }
}

/// Read `INFR_TOL_DEEP_EMULATE` from the process environment: `None` when unset, `Some(value)`
/// when set, panicking on a non-UTF-8 value.
fn env_tol_deep_emulate_raw() -> Option<String> {
    match std::env::var("INFR_TOL_DEEP_EMULATE") {
        Ok(v) => Some(v),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(v)) => {
            panic!("INFR_TOL_DEEP_EMULATE={v:?}: not valid UTF-8")
        }
    }
}

/// The longest one [`gate_deep`] call may run: a prefill thousands of tokens deep per run, on
/// the integrated GPU most of all, where a run is minutes long.
pub const DEEP_GATE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(90 * 60);

/// The deep-context gate (`docs/testing/gpu-tolerance.md`, "At depth"): the `key` model's prompt
/// [`gate::DEEP_DEPTH`] tokens deep by default (or `INFR_TOL_DEPTH` when set, via
/// [`gate_deep_depth`]), each run of [`gate::deep_runs_for`] held to the model's
/// [`DEEP_TABLE`](infr_llama::tolerance::DEEP_TABLE) rows (which remain measured at
/// [`gate::DEEP_DEPTH`]) on the prompt's tail and the decode after it. Emulated shadow runs are
/// skipped by default and opted in with `INFR_TOL_DEEP_EMULATE=1` ([`parse_tol_deep_emulate`]);
/// a switched card ([`switch_over::SWITCHED_DEVICES`]) makes them whatever it says, and is held
/// to them instead of the rows.
/// Skips as [`gate`] does; when the host lacks the memory for the reference and run at depth
/// ([`deep_host_verdict`]), checked before anything runs; and when the device grants a run less
/// KV context than the depth asks for (`gate::capacity_verdict`, each run's session sized on the
/// device), checked before the reference is computed. Under an opt-in YaRN it runs and reports
/// as [`gate`] does, and sizes only the runs it makes.
pub fn gate_deep(key: &str, unscored: &mut NotScored) {
    let depth = gate_deep_depth(env_tol_depth_raw().as_deref()).unwrap_or_else(|e| panic!("{e}"));
    let deep_emulate = parse_tol_deep_emulate(env_tol_deep_emulate_raw().as_deref())
        .unwrap_or_else(|e| panic!("{e}"));
    let _guard = watchdog(&format!("the {key} deep tolerance case"), DEEP_GATE_TIMEOUT);
    let Some(mut case) = unscored.open(key) else {
        return;
    };
    make_deep(&mut case, depth);
    case.deep_emulate = deep_emulate;
    if depth != gate::DEEP_DEPTH {
        eprintln!(
            "note: {key} deep gate running at INFR_TOL_DEPTH={depth} \
             (DEEP_TABLE rows were measured at {})",
            gate::DEEP_DEPTH
        );
    }
    if deep_emulate {
        eprintln!(
            "note: {key} deep gate running with INFR_TOL_DEEP_EMULATE=1 \
             (emulated shadow and order floor enabled)"
        );
    }
    gate_deep_case(
        key,
        depth,
        unscored,
        &case,
        |case| deep_placement(case, 1),
        |case| deep_session(key, case),
        |unscored, subject, case, device, session| {
            unscored.dropped_runs(subject, &session.0);
            score_deep(key, subject, depth, case, device, session);
        },
    );
}

/// [`gate_deep`] on its opened `case`, with its device steps passed in: `place` names the device
/// or why the case cannot run, `session` gives what the runs need or why the device cannot hold
/// the depth, and `score` gates the case. Either refusal is logged and recorded in `unscored`.
pub fn gate_deep_case<S>(
    key: &str,
    depth: usize,
    unscored: &mut NotScored,
    case: &Case,
    place: impl FnOnce(&Case) -> Result<String, Skip>,
    session: impl FnOnce(&Case) -> Result<S, String>,
    score: impl FnOnce(&mut NotScored, &str, &Case, &str, S),
) {
    let subject = format!("{key} at depth {depth}");
    let Some(device) = unscored.placed(&subject, place(case)) else {
        return;
    };
    match session(case) {
        Ok(session) => score(unscored, &subject, case, &device, session),
        Err(why) => {
            let skip = Skip {
                device: Some(device),
                why,
            };
            unscored.skip(&subject, skip);
        }
    }
}

/// The deep runs of `case` and its CPU reference, or why the device grants one of the runs less
/// KV context than the depth asks for.
fn deep_session(key: &str, case: &Case) -> Result<(gate::RopeRuns<'static>, gate::Case), String> {
    let table = table_name(key);
    let runs = gate::deep_runs_for(table).unwrap_or_else(|| panic!("no deep row for {table}"));
    // Only the runs the rope keeps are sized and run, so a run that is never made cannot skip the
    // case for want of room.
    let plan = gate::runs_under_rope(&runs, &env_rope());
    let reference = reference_case(case);
    // Each run's context on this device, with the reference's model loaded as it will be during
    // the runs, but before the reference is computed: a card whose placement cannot hold the
    // depth would otherwise compute the reference and then overflow in the run.
    let longest = case.prompts.iter().map(Vec::len).max().unwrap_or(0);
    let need = infr_llama::seam::forced_want_ctx(longest, N_DECODE);
    let first = case.prompts[0][0];
    for (run, _) in &plan.runs {
        let edit = gate::gpu_config(run)
            .unwrap_or_else(|e| panic!("{e:#}"))
            .edit;
        let granted = case
            .model
            .forced_ctx_vulkan(edit, first, need)
            .unwrap_or_else(|e| panic!("{key} {run}: reading its KV context: {e:#}"));
        gate::capacity_verdict(run, granted, need)?;
    }
    Ok((plan, reference))
}

/// [`gate_deep`]'s comparisons of `case` on `device`, `subject` naming it in a failure.
fn score_deep(
    key: &str,
    subject: &str,
    depth: usize,
    case: &Case,
    device: &str,
    (plan, reference): (gate::RopeRuns<'static>, gate::Case),
) {
    let t_case = std::time::Instant::now();
    let verdict = gate::check_cached(
        key,
        table_name(key),
        &reference,
        case,
        &plan.runs,
        ref_cache(),
        &mut |e| println!("{e}"),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for n in verdict.not_exercised() {
        eprintln!("{n}");
    }
    eprintln!(
        "time {key} deep (d{depth}): {:.1}s on {device}",
        t_case.elapsed().as_secs_f64()
    );
    settle(subject, &verdict);
}

/// The engine configuration the gate's CPU reference loads under: the shipped defaults, plus
/// `rope` and nothing else. Nothing of the test environment's GPU configuration reaches it, so
/// one reference serves every device and mode, and its cache key does not split by them. The rope
/// is the exception because it is model math, not GPU configuration: a run with `INFR_ROPE_*`
/// scores its GPU output against a reference with the same rope, and the cache key (every config
/// path) keeps a scaled reference from serving an unscaled run or the reverse.
pub fn reference_engine_config(rope: infr_core::config::RopeCfg) -> EngineConfig {
    EngineConfig {
        rope,
        ..EngineConfig::default()
    }
}

/// The case the gate's CPU reference runs on: `case`'s model file loaded again under
/// [`reference_engine_config`] with the environment's rope ([`env_rope`]), with `case`'s prompts.
/// `infr tune check` loads its reference under the shipped defaults.
///
/// The wiring of `env_rope()` here is covered only by the GPU runs: the unit tests call
/// [`reference_engine_config`] directly. A GPU tolerance run with `INFR_ROPE_*` set scores YaRN
/// GPU output against this reference, so dropping `env_rope()` fails that run.
pub fn reference_case(case: &Case) -> gate::Case {
    // A directory model is reloaded from its directory; a GGUF from its first shard's file.
    let path = case.model.gguf().hf_dir().map_or_else(
        || case.model.gguf().shard_handles()[0].path.to_path_buf(),
        std::path::Path::to_path_buf,
    );
    let model = SeamModel::load_with(
        &path,
        None,
        std::sync::Arc::new(reference_engine_config(env_rope())),
    )
    .expect("reference model load");
    gate::Case {
        model,
        prompts: case.prompts.clone(),
        chat_prompt: case.chat_prompt.clone(),
        batched_prefill: case.batched_prefill,
        chains: case.chains,
        tail: case.tail,
        deep_emulate: case.deep_emulate,
    }
}

/// What the gate does with the reference cache, decided from `CI` and `INFR_TOL_REFCACHE` alone
/// ([`cache_choice`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheChoice {
    /// Run without it, for the reason given.
    Off(&'static str),
    /// Remove everything it owns, then run without it.
    Clear,
    /// Open it in `mode`; `asked` when `INFR_TOL_REFCACHE` named the mode rather than defaulting.
    Open { mode: Mode, asked: bool },
}

/// [`CacheChoice`] for `CI` being set (`ci`) and `INFR_TOL_REFCACHE`'s value (`setting`): off
/// whenever `CI` is set, `on` when unset, else the named mode; an error naming the value for one
/// it does not know.
pub fn cache_choice(ci: bool, setting: Option<&str>) -> Result<CacheChoice, String> {
    if ci {
        return Ok(CacheChoice::Off("CI is set"));
    }
    let open = |mode| CacheChoice::Open { mode, asked: true };
    Ok(match setting {
        None => CacheChoice::Open {
            mode: Mode::On,
            asked: false,
        },
        Some("on") => open(Mode::On),
        Some("verify") => open(Mode::Verify),
        Some("refresh") => open(Mode::Refresh),
        Some("off") => CacheChoice::Off("INFR_TOL_REFCACHE=off"),
        Some("clear") => CacheChoice::Clear,
        Some(other) => {
            return Err(format!(
                "INFR_TOL_REFCACHE={other:?}: expected off, on, verify, refresh or clear"
            ))
        }
    })
}

/// Whether a cache that did not open fails the run (`true`) or lets it run without the cache: it
/// fails only for a build with no code fingerprint when the mode was asked for by name. Anything
/// else (a read-only or full cache directory, a lock that cannot be made, no fingerprint under
/// the default) is the machine's, not the gate's, and runs without the cache.
pub fn refuse_without_cache(asked: bool, has_fingerprint: bool) -> bool {
    asked && !has_fingerprint
}

/// The reference cache the gate reads, as [`cache_choice`] decides from the environment. Opened
/// once per process, which is when its cleanup runs; its lines go to stderr. A cache that cannot
/// be opened is reported in one line and the gate runs without it, unless
/// [`refuse_without_cache`] says otherwise. See `docs/testing/gpu-tolerance.md`, "The reference cache".
pub fn ref_cache() -> Option<&'static RefCache> {
    static CACHE: std::sync::OnceLock<Option<RefCache>> = std::sync::OnceLock::new();
    CACHE
        .get_or_init(|| {
            let setting = std::env::var("INFR_TOL_REFCACHE").ok();
            let choice = cache_choice(std::env::var_os("CI").is_some(), setting.as_deref())
                .unwrap_or_else(|e| panic!("{e}"));
            let root = RefCache::default_root();
            let (mode, asked) = match choice {
                CacheChoice::Off(why) => {
                    eprintln!("refcache: off, {why}");
                    return None;
                }
                CacheChoice::Clear => {
                    if let Some(root) = &root {
                        let removed = RefCache::clear(root);
                        eprintln!("refcache: cleared {removed} files under {}", root.display());
                    }
                    eprintln!("refcache: off after the clear");
                    return None;
                }
                CacheChoice::Open { mode, asked } => (mode, asked),
            };
            let has_fingerprint = infr_llama::tolerance::oracle::fingerprint().is_some();
            let Some(root) = root else {
                eprintln!("refcache: OFF, no home directory to keep it under");
                return None;
            };
            match RefCache::open(&root, mode, |l| eprintln!("{l}")) {
                Ok(cache) => {
                    eprintln!("refcache: {mode:?} at {}", root.display());
                    Some(cache)
                }
                Err(e) if refuse_without_cache(asked, has_fingerprint) => {
                    panic!("{e:#} (INFR_TOL_REFCACHE=off runs the gate without the cache)")
                }
                Err(e) => {
                    eprintln!(
                        "refcache: OFF, the cache at {} could not be opened, so every reference \
                         is computed: {e:#}",
                        root.display()
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Score each run of `test` (driven on `on`) against the CPU reference's run of `reference` along
/// the reference's own greedy tokens, against the table's entry for `key`; return every limit
/// that was crossed, described. The two cases differ only in the red-path tests, where `test`
/// carries a planted bug.
pub fn evaluate(
    key: &str,
    reference: &Case,
    test: &Case,
    on: ForcedOn,
    runs: &[(&str, PathClass)],
) -> Vec<String> {
    let reference = self::reference(reference);
    evaluate_with(
        key,
        table_name(key),
        &reference,
        test,
        on,
        runs,
        |_, _, _, _| {},
    )
}

/// `case` with its CPU reference's greedy run on each prompt ([`Reference::new`]).
pub fn reference(case: &Case) -> Reference<'_> {
    Reference::new(case).unwrap_or_else(|e| panic!("{e:#}"))
}

/// [`Reference::check_prefill`], what it could not exercise printed, for the planted-bug
/// demonstrations.
#[cfg(feature = "mutations")]
pub fn check_prefill(reference: &Reference, label: &str, failures: &mut Vec<String>) {
    let mut not_exercised = Vec::new();
    reference.check_prefill(label, failures, &mut not_exercised);
    for n in not_exercised {
        eprintln!("{n}");
    }
}

/// The library's evaluation ([`gate::evaluate_with`]) on test cases: its report lines printed,
/// the limits that were crossed returned, a run that could not be made a panic.
pub fn evaluate_with(
    key: &str,
    table: &str,
    reference: &Reference,
    test: &Case,
    on: ForcedOn,
    runs: &[(&str, PathClass)],
    seen: impl FnMut(usize, &str, &ForcedLogits, Option<&Scored>),
) -> Vec<String> {
    evaluation_of(key, table, reference, test, on, runs, seen).failures
}

/// [`evaluate_with`] with everything the evaluation came to, each run's outcome included.
pub fn evaluation_of(
    key: &str,
    table: &str,
    reference: &Reference,
    test: &Case,
    on: ForcedOn,
    runs: &[(&str, PathClass)],
    seen: impl FnMut(usize, &str, &ForcedLogits, Option<&Scored>),
) -> gate::Evaluation {
    let cmp = gate::Comparison {
        key,
        table,
        reference,
        test,
        on,
        emulated: false,
        gate_mode: gate::GateMode::TableWithShadow,
    };
    gate::evaluate_with(&cmp, runs, seen, &mut |e| println!("{e}"))
        .unwrap_or_else(|e| panic!("{e:#}"))
}

// ─── the driver's own check ──────────────────────────────────────────────────────

/// A small llama with every projection in `dt` (an f32 embedding and norms), on a 64-token
/// vocabulary written as single printable characters.
pub fn synthetic_llama(weights: Fill) -> SyntheticModel {
    const NE: usize = 256;
    const NFF: usize = 512;
    const N_HEAD: usize = 4;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    const VOCAB: usize = 64;
    let k = |key: &str| format!("llama.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("llama".to_string()),
        ),
        u("block_count", 2),
        u("context_length", 512),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("rope.dimension_count", HD),
        (k("rope.freq_base"), Meta::F32(1.0e4)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        (
            "tokenizer.ggml.model".to_string(),
            Meta::Str("gpt2".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr(
                (0..VOCAB)
                    .map(|i| char::from(b'!' + i as u8).to_string())
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(0)),
        (
            "tokenizer.ggml.add_bos_token".to_string(),
            Meta::Bool(false),
        ),
    ];
    let w = |name: String, shape: Vec<usize>, amp: f32| match &weights {
        Fill::Quant(dt) => TensorSpec::new(name, shape, Fill::Quant(*dt)),
        Fill::ExactF16(_) => {
            let t = TensorSpec::new(name, shape, Fill::Rand(amp));
            let v = t.values();
            TensorSpec::new(t.name, t.shape, Fill::ExactF16(v))
        }
        _ => TensorSpec::new(name, shape, Fill::Rand(amp)),
    };
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(1.0)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        w("output.weight".into(), vec![NE, VOCAB], 0.5),
    ];
    for l in 0..2 {
        let n = |s: &str| format!("blk.{l}.{s}.weight");
        tensors.push(TensorSpec::new(n("attn_norm"), vec![NE], Fill::Gain));
        tensors.push(TensorSpec::new(n("ffn_norm"), vec![NE], Fill::Gain));
        tensors.push(w(n("attn_q"), vec![NE, N_HEAD * HD], 0.3));
        tensors.push(w(n("attn_k"), vec![NE, N_KV * HD], 0.3));
        tensors.push(w(n("attn_v"), vec![NE, N_KV * HD], 0.3));
        tensors.push(w(n("attn_output"), vec![N_HEAD * HD, NE], 0.2));
        tensors.push(w(n("ffn_gate"), vec![NE, NFF], 0.2));
        tensors.push(w(n("ffn_up"), vec![NE, NFF], 0.2));
        tensors.push(w(n("ffn_down"), vec![NFF, NE], 0.1));
    }
    SyntheticModel { meta, tensors }
}

/// Panic unless `got` and `want` are the same logits bit for bit, naming the first row (of
/// `vocab`) that differs.
fn assert_same_bits(got: &[f32], want: &[f32], vocab: usize, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths differ");
    if let Some(i) = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits()) {
        panic!(
            "{what}: row {} differs first, at vocab index {} ({} against {})",
            i / vocab,
            i % vocab,
            got[i],
            want[i]
        );
    }
}

/// The driver feeds the tokens it says it fed, at the positions it says it scored: on the CPU
/// reference backend, whose output does not depend on how rows are batched, a forced run must
/// give the greedy run's logits bit for bit at another prefill chunk height, and with more of the
/// sequence taken as prompt (rows that came from decode steps then come from the prefill).
pub fn self_check_on_a_synthetic_llama() {
    let tmp = TempGguf::write(
        "forced-run-q8",
        &synthetic_llama(Fill::Quant(infr_core::DType::Q8_0)),
    );
    let model = SeamModel::load_with(
        tmp.path(),
        None,
        std::sync::Arc::new(EngineConfig::default()),
    )
    .expect("synthetic model load");
    let prompt: Vec<u32> = (0..24).map(|i| (i * 7 + 3) % 64).collect();
    let n = 10;
    let r = forced_reference(&model, &prompt, n);
    assert_eq!(r.prefill_rows, prompt.len() - 1);
    assert_eq!(r.positions, (0..prompt.len() - 1 + n).collect::<Vec<_>>());
    assert_eq!(r.seq.len(), prompt.len() + n);
    assert_eq!(r.logits.len(), r.positions.len() * r.vocab);

    // Another chunk height: the prefill now runs in five chunks.
    let small = forced(
        &model,
        ForcedOn::CpuReference,
        |c| c.device.ubatch = Some(5),
        &r,
    );
    assert_same_bits(&small.logits, &r.logits, r.vocab, "chunked prefill");

    // Four decoded tokens taken as prompt: positions 23..=26 now come from the prefill.
    let longer = model
        .forced_logits(
            ForcedOn::CpuReference,
            |_| {},
            &r.seq[..prompt.len() + 4],
            n - 4,
            PrefillHead::All,
            None,
            |s, _| r.seq[prompt.len() + 4 + s],
        )
        .expect("longer prompt");
    assert_eq!(longer.positions, r.positions);
    assert_eq!(longer.prefill_rows, prompt.len() + 3);
    assert_same_bits(
        &longer.logits,
        &r.logits,
        r.vocab,
        "prefill rows against decode rows at the same positions",
    );

    // The production CPU, forced along the same tokens, quantizes its activations to int8: the
    // metrics must see a distance, or the run never reached the backend it names.
    let prod = forced(&model, ForcedOn::Cpu, |_| {}, &r);
    let s = score(&r, &prod, 0.0, 0.0);
    assert!(
        s.phases().iter().any(|(_, p)| p.kl.worst.value > 0.0),
        "production CPU matched the reference bit for bit"
    );
}

/// A tail head (`PrefillHead::From`) scores exactly the rows it names: on the CPU reference, whose
/// rows do not depend on how they are batched, its prefill rows are the positions from its start
/// to the frontier, and each is the every-row run's row at that position bit for bit, whether the
/// start falls on a chunk boundary, inside a chunk or in the first chunk; the decode rows follow.
/// A forced run with a tail head is held to a reference with the same tail, and refused against
/// an every-row one.
pub fn self_check_tail_head() {
    let tmp = TempGguf::write(
        "forced-run-tail",
        &synthetic_llama(Fill::Quant(infr_core::DType::Q8_0)),
    );
    let model = SeamModel::load_with(
        tmp.path(),
        None,
        std::sync::Arc::new(EngineConfig::default()),
    )
    .expect("synthetic model load");
    let prompt: Vec<u32> = (0..24).map(|i| (i * 5 + 1) % 64).collect();
    let n = 6;
    let all = forced_reference(&model, &prompt, n);
    let v = all.vocab;
    // (chunk height, tail start): on a boundary, inside a chunk, inside the first chunk, the
    // frontier row alone, and the whole prompt in one chunk.
    for (ub, from) in [(5, 10), (5, 12), (5, 3), (5, 22), (64, 9)] {
        let tail = model
            .forced_logits(
                ForcedOn::CpuReference,
                |c| c.device.ubatch = Some(ub),
                &prompt,
                n,
                PrefillHead::From(from),
                None,
                |s, _| all.seq[prompt.len() + s],
            )
            .unwrap_or_else(|e| panic!("ubatch {ub}, from {from}: {e:#}"));
        let want: Vec<usize> = (from..prompt.len() - 1 + n).collect();
        assert_eq!(tail.positions, want, "ubatch {ub}, from {from}");
        assert_eq!(tail.prefill_rows, prompt.len() - 1 - from);
        assert_same_bits(
            &tail.logits,
            &all.logits[from * v..],
            v,
            &format!("the tail from {from} at chunks of {ub}"),
        );
    }
    // A forced run with a tail head is held to a reference with the same tail, which it
    // reproduces; against an every-row reference its positions are not the reference's, and
    // the forced run says so rather than scoring a subset.
    let from = PrefillHead::From(12);
    let tail = model
        .forced_logits(
            ForcedOn::CpuReference,
            |_| {},
            &prompt,
            n,
            from,
            None,
            |_, row| argmax(row),
        )
        .expect("tail reference");
    assert_eq!(tail.seq, all.seq);
    let small = |c: &mut EngineConfig| c.device.ubatch = Some(5);
    let along = forced_with(&model, ForcedOn::CpuReference, small, from, &tail);
    assert_same_bits(
        &along.logits,
        &tail.logits,
        v,
        "forced along the tail reference",
    );
    let e = gate::forced_along(&model, ForcedOn::CpuReference, small, from, &all, None)
        .expect_err("a tail run passed against an every-row reference");
    assert!(format!("{e:#}").contains("other positions"), "{e:#}");
}
