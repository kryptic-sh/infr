//! The named Vulkan configurations a gate run is made in ([`GPU_CONFIGS`]), and which settings
//! of the configuration under test each one's edit writes over ([`overridden`]).

use super::SMALL_UBATCH;
use crate::EngineConfig;
use anyhow::{Result, anyhow};
use infr_core::config::tune::split_key;

/// Turn every int8-activation Vulkan kernel off: the int8 coopmat and dp4a K-quant prefill GEMMs,
/// the dp4a `mmq` GEMMs (the coopmat tier's and the non-coopmat tier's, which wave64 and devices
/// without coopmat take), the int8 multi-row and decode GEMVs: `i8_dot` gates every packed-int8
/// dot kernel, the dp4a K-quant GEMM with them (it runs only inside the non-coopmat tier's int8
/// arm); the rest name the tiers it does not. `mmv_mw.decode_int8` is pinned off unqualified, so
/// every format leaves the int8 decode set, whatever a table row sets for one.
pub fn vulkan_float(c: &mut EngineConfig) {
    let v = &mut c.kernels.vulkan;
    v.tune.pin("gemm_i8cm_kq.enabled", "false");
    v.tune.pin("mmv_mw.decode_int8", "false");
    v.mrow = false;
    v.i8_dot = false;
}

/// [`vulkan_float`] with the whole cooperative-matrix tier off as well (`kernels.vulkan.coopmat`,
/// what `INFR_COOPMAT=0` sets): the prefill GEMMs then take f32 operands, on every device.
pub fn vulkan_float_nocoopmat(c: &mut EngineConfig) {
    vulkan_float(c);
    c.kernels.vulkan.coopmat = false;
}

/// A KV-format pair as a config edit — the `INFR_KV_TYPE_K`/`_V` pair, typed.
pub fn kv_types(c: &mut EngineConfig, k: &str, v: &str) {
    c.kv.type_k = infr_core::budget::parse_kv_dtype(k);
    c.kv.type_k_specified = true;
    c.kv.type_v = infr_core::budget::parse_kv_dtype(v);
    c.kv.type_v_specified = true;
}

/// A named Vulkan configuration of the gate.
#[derive(Clone, Copy)]
pub struct GpuConfig {
    pub name: &'static str,
    /// The edit it makes to the engine configuration the model under test was loaded with.
    pub edit: fn(&mut EngineConfig),
    /// The KV format (K, V) of the CPU reference it is scored against; `None`: the reference's
    /// own default.
    pub reference_kv: Option<(&'static str, &'static str)>,
}

pub(super) const fn config(name: &'static str, edit: fn(&mut EngineConfig)) -> GpuConfig {
    GpuConfig {
        name,
        edit,
        reference_kv: None,
    }
}

const fn kv_config(
    name: &'static str,
    edit: fn(&mut EngineConfig),
    kv: (&'static str, &'static str),
) -> GpuConfig {
    GpuConfig {
        name,
        edit,
        reference_kv: Some(kv),
    }
}

/// Every configuration a gate run can name. Each is an edit on top of the engine configuration
/// the model was loaded with, so a tuning override in that configuration is in effect in every
/// one of them; a setting the edit itself writes is not ([`overridden`] says which).
pub const GPU_CONFIGS: &[GpuConfig] = &[
    config("gpu", |_| {}),
    config("gpu-ub32", |c| c.device.ubatch = Some(SMALL_UBATCH)),
    config("gpu-float", vulkan_float),
    config("gpu-float-ub32", |c| {
        vulkan_float(c);
        c.device.ubatch = Some(SMALL_UBATCH);
    }),
    config("gpu-float-static", |c| {
        vulkan_float(c);
        c.kernels.vulkan.replay = false;
    }),
    config("gpu-float-nocoopmat", vulkan_float_nocoopmat),
    config("gpu-float-nocoopmat-ub32", |c| {
        vulkan_float_nocoopmat(c);
        c.device.ubatch = Some(SMALL_UBATCH);
    }),
    config("gpu-float-nocoopmat-static", |c| {
        vulkan_float_nocoopmat(c);
        c.kernels.vulkan.replay = false;
    }),
    kv_config(
        "gpu-kv-q8",
        |c| kv_types(c, "q8_0", "q8_0"),
        ("q8_0", "q8_0"),
    ),
    kv_config(
        "gpu-kv-q4v",
        |c| kv_types(c, "f16", "q4_0"),
        ("f16", "q4_0"),
    ),
    kv_config(
        "gpu-kv-turbo3v",
        |c| kv_types(c, "f16", "turbo3"),
        ("f16", "turbo3"),
    ),
    kv_config(
        "gpu-kv-q8-float",
        |c| {
            kv_types(c, "q8_0", "q8_0");
            vulkan_float(c);
        },
        ("q8_0", "q8_0"),
    ),
];

/// The [`GPU_CONFIGS`] entry named `name`, or the error a run naming no configuration gets.
pub fn gpu_config(name: &str) -> Result<&'static GpuConfig> {
    GPU_CONFIGS
        .iter()
        .find(|c| c.name == name)
        .ok_or_else(|| anyhow!("no gate configuration is named {name:?}"))
}

/// A setting of the configuration under test that a gate configuration's edit wrote over.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Overridden {
    /// The setting's config path, as `--set` spells it.
    pub path: String,
    /// What the configuration under test had it at.
    pub set: String,
    /// What the run ran with.
    pub ran: String,
}

/// The settings of `user` that `config`'s edit wrote over: every config path whose value in
/// `user` is not the shipped default and is not what the run ran with. Read by walking every
/// path of the configuration before and after the edit, so it follows the edits as they change.
/// A setting given at its default value is not listed: nothing distinguishes it from one not
/// given. The tuning map is compared per key (`kernels.vulkan.tune.<key>`), so an edit that pins
/// one parameter overrides only a user setting of that parameter, not every other one.
pub fn overridden(config: &GpuConfig, user: &EngineConfig) -> Vec<Overridden> {
    let default = EngineConfig::default();
    let mut ran = user.clone();
    (config.edit)(&mut ran);
    let mut out: Vec<Overridden> = EngineConfig::all_paths()
        .into_iter()
        .filter(|path| path != TUNE_PATH)
        .filter_map(|path| {
            let set = user.path_value(&path)?;
            let after = ran.path_value(&path)?;
            (Some(&set) != default.path_value(&path).as_ref() && after != set).then_some(
                Overridden {
                    path,
                    set,
                    ran: after,
                },
            )
        })
        .collect();
    let (set_tune, ran_tune) = (&user.kernels.vulkan.tune, &ran.kernels.vulkan.tune);
    for slot in tune_slots(set_tune, ran_tune) {
        let Some(set) = set_tune.value_for(&slot).map(str::to_string) else {
            continue;
        };
        // The edit only adds entries, so the run always holds a value where the user did; were
        // it ever not to, the user's setting was still overridden.
        let after = ran_tune
            .value_for(&slot)
            .map_or_else(|| "(not set)".to_string(), str::to_string);
        if after != set {
            out.push(Overridden {
                path: format!("{TUNE_PATH}.{slot}"),
                set,
                ran: after,
            });
        }
    }
    out
}

/// The config path of the tuning map, which [`overridden`] compares slot by slot.
const TUNE_PATH: &str = "kernels.vulkan.tune";

/// The tuning slots [`overridden`] compares: every key the user set, and every qualified key the
/// edit set on a parameter the user set, which overrides the user's setting for that qualifier.
/// In first-set order.
fn tune_slots(user: &infr_core::config::TuneMap, ran: &infr_core::config::TuneMap) -> Vec<String> {
    let named: Vec<&str> = user.entries.iter().map(|e| split_key(&e.key).0).collect();
    let mut slots: Vec<String> = Vec::new();
    let qualified_by_edit = ran
        .entries
        .iter()
        .filter(|e| split_key(&e.key).1.is_some() && named.contains(&split_key(&e.key).0));
    for e in user.entries.iter().chain(qualified_by_edit) {
        if !slots.contains(&e.key) {
            slots.push(e.key.clone());
        }
    }
    slots
}
