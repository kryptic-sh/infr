//! Keeping a loaded model's backend and [`BoundWeights`] alive across runs in one process.
//!
//! Each [`Residency`] holds at most one resident per device (keyed by model instance ID, backend
//! target, and the construction-time subset of [`EngineConfig`]). Taking a lease on a matching
//! key reuses the backend and its bound weights without re-uploading — swapping per-run dispatch
//! knobs on Vulkan via [`infr_vulkan::VulkanBackend::set_run_cfg`] for the duration of the
//! lease; a miss evicts any previous resident on that device before constructing the new backend.
//!
//! Per-run isolation: KV/recurrent state is allocated fresh per run and dropped when the run
//! ends, placement pins are created fresh per run inside `enter_model_scope`, and on Vulkan
//! `reset_run_state` clears per-run counters, kernel usage tracking, precision logs, and the KV
//! spill reserve.

use crate::seam::BoundWeights;
#[cfg(vulkan_backend)]
use crate::seam::GreedyTail;
use crate::seam::{ForcedLogits, ForcedOn, Routing};
use crate::{EngineConfig, SeamModel};
use anyhow::{Result, anyhow, bail, ensure};
#[cfg(vulkan_backend)]
use infr_core::backend::Backend;
use infr_cpu::CpuBackend;
use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;
use std::sync::{Arc, Mutex, PoisonError};

#[cfg(test)]
#[path = "residency_tests.rs"]
mod tests;

/// Whether runs reuse a kept backend and its bound weights across calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResidencyMode {
    /// Fresh backend and weight upload for every run.
    Off,
    /// Keep at most one resident per device and reuse it on matching runs.
    #[default]
    On,
    /// Run on the resident AND on a fresh backend, failing if any logit bit or reported kernel
    /// list differs.
    Verify,
}

impl ResidencyMode {
    /// Canonical lowercase name of this mode (`"off"`, `"on"`, or `"verify"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Verify => "verify",
        }
    }
}

impl fmt::Display for ResidencyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ResidencyMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "off" => Ok(Self::Off),
            "on" => Ok(Self::On),
            "verify" => Ok(Self::Verify),
            other => Err(format!(
                "invalid residency mode {other:?}: expected off, on or verify"
            )),
        }
    }
}

/// Lifecycle counters for a [`Residency`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidencyStats {
    /// New residents constructed (cache misses).
    pub loads: u64,
    /// Runs served by an existing resident (cache hits).
    pub reuses: u64,
    /// Residents evicted to make room for another model/configuration or via [`Residency::clear`].
    pub evictions: u64,
}

/// Per-device slot key: at most one resident is kept per `DeviceKey`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum DeviceKey {
    CpuReference,
    Cpu,
    #[cfg(vulkan_backend)]
    Vulkan(Option<String>),
    #[cfg(metal_backend)]
    Metal,
}

impl DeviceKey {
    fn of(on: ForcedOn, ec: &EngineConfig) -> Result<Self> {
        match on {
            ForcedOn::CpuReference => Ok(Self::CpuReference),
            ForcedOn::Cpu => Ok(Self::Cpu),
            #[cfg(vulkan_backend)]
            ForcedOn::Vulkan => Ok(Self::Vulkan(ec.device.dev.clone())),
            #[cfg(not(vulkan_backend))]
            ForcedOn::Vulkan => {
                let _ = ec;
                Err(anyhow!("the Vulkan backend is not available in this build"))
            }
            #[cfg(metal_backend)]
            ForcedOn::Metal => Ok(Self::Metal),
            #[cfg(not(metal_backend))]
            ForcedOn::Metal => {
                let _ = ec;
                Err(anyhow!("the Metal backend is not available in this build"))
            }
        }
    }
}

/// Identity of a resident: model instance, backend target, the construction-time subset of the
/// configuration, and whether a pager-capable binder is requested when `paging.cache` is set.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ResidentKey {
    model_id: u64,
    on: ForcedOn,
    config_key: String,
    paged_binder: bool,
}

impl ResidentKey {
    fn of(model: &SeamModel, on: ForcedOn, ec: &EngineConfig, paged_binder: bool) -> Self {
        Self {
            model_id: model.instance_id(),
            on,
            config_key: config_key(&construction_config(ec, on)),
            // When `paging.cache` is unset, resident-fitting forced and greedy runs share the same
            // upload binder; when `paging.cache` is set, forced runs stay resident while greedy
            // runs install a pager session, so they must not share a resident.
            paged_binder: paged_binder && ec.paging.cache.is_some(),
        }
    }
}

/// Normalize `ec` to its construction-time / weight-bind-time subset for `on` by resetting only
/// the audited per-run / dispatch-time fields to `EngineConfig::default()`.
///
/// Any new field added to `EngineConfig` stays in the key by default (a safe cache miss) until
/// explicitly audited and cleared here.
fn construction_config(ec: &EngineConfig, on: ForcedOn) -> EngineConfig {
    let mut key = ec.clone();
    let def = EngineConfig::default();

    // Seam-only per-run batch and context shape: read per run by `forced_run` / `runner` /
    // placement pins, never by backend construction or resident weight binding.
    key.device.ctx = def.device.ctx;
    key.device.ubatch = def.device.ubatch;
    key.device.ubatch_specified = def.device.ubatch_specified;
    key.device.ubatch_parallel = def.device.ubatch_parallel;

    // KV cache format and host-overflow knobs: KV is allocated fresh per run; on Vulkan
    // `attn_score_tile` and `kv_spill` read `self.cfg` dynamically through `set_run_cfg`.
    key.kv = def.kv;

    // Per-run sampling, speculation/chaining, server, hub, and chat-template knobs.
    key.sampling = def.sampling;
    key.spec = def.spec;
    key.serve = def.serve;
    key.hub = def.hub;
    key.chat = def.chat;

    // Graph-shape gate read per run by the runner (`forced.rs`, `runner.rs`), never at weight
    // bind time (unlike `kernels.qkv_fuse`, which changes the uploaded weight layout and stays
    // in the key).
    key.kernels.gated_rmsnorm = def.kernels.gated_rmsnorm;

    match on {
        ForcedOn::Vulkan => {
            // Audited Vulkan dispatch-time switches: every read site in `infr-vulkan` goes
            // through `be_.cfg()` at lowering/dispatch/alloc time (updated per lease via
            // `VulkanBackend::set_run_cfg`), and none of them affect init, capability masks,
            // tuning, weight layout, or cached pipeline names.
            key.kernels.vulkan.replay = def.kernels.vulkan.replay;
            key.kernels.vulkan.mmv = def.kernels.vulkan.mmv;
            key.kernels.vulkan.mrow = def.kernels.vulkan.mrow;
            key.kernels.vulkan.f8_prepack = def.kernels.vulkan.f8_prepack;
            key.kernels.vulkan.i8_row_scale = def.kernels.vulkan.i8_row_scale;
            key.kernels.vulkan.moe_sm_pool = def.kernels.vulkan.moe_sm_pool;
            key.kernels.vulkan.gpu_pos = def.kernels.vulkan.gpu_pos;
            key.kernels.vulkan.fuse_add = def.kernels.vulkan.fuse_add;
            key.kernels.vulkan.delta_strided = def.kernels.vulkan.delta_strided;
            key.kernels.vulkan.vram_guard = def.kernels.vulkan.vram_guard;
            // Other backends' kernel configs never affect a Vulkan backend.
            key.kernels.cpu = def.kernels.cpu;
            key.kernels.metal = def.kernels.metal;
        }
        ForcedOn::CpuReference | ForcedOn::Cpu => {
            // Other backends' kernel configs never affect a CPU backend.
            key.kernels.vulkan = def.kernels.vulkan;
            key.kernels.metal = def.kernels.metal;
        }
        ForcedOn::Metal => {
            // Metal reads `kernels.vulkan.replay` (`infr-metal/src/exec/replay.rs`) and does not
            // yet swap per-run config on a reused backend; strip only unrelated CPU knobs.
            key.kernels.cpu = def.kernels.cpu;
        }
    }

    key
}

/// Canonical string covering every field of a normalized construction-time `EngineConfig`.
fn config_key(ec: &EngineConfig) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for path in EngineConfig::all_paths() {
        match ec.path_value(&path) {
            Some(v) => {
                let _ = writeln!(out, "{path}={v:?}");
            }
            None => {
                let _ = writeln!(out, "{path}!");
            }
        }
    }
    let _ = writeln!(out, "debug={ec:?}");
    out
}

pub(crate) enum ResidentBackend {
    Cpu(Box<CpuBackend>),
    #[cfg(vulkan_backend)]
    Vulkan(Box<infr_vulkan::VulkanBackend>),
    #[cfg(metal_backend)]
    Metal(Box<infr_metal::MetalBackend>),
}

struct Resident {
    key: ResidentKey,
    backend: ResidentBackend,
    bound: Option<BoundWeights>,
}

impl Resident {
    fn reusable_for(&self, key: &ResidentKey, allow_paged: bool) -> bool {
        if self.key != *key {
            return false;
        }
        #[cfg(vulkan_backend)]
        if let ResidentBackend::Vulkan(vk) = &self.backend {
            if vk.is_poisoned() {
                return false;
            }
            if !allow_paged && (vk.moe_paged() || vk.dense_paged()) {
                return false;
            }
        }
        #[cfg(not(vulkan_backend))]
        let _ = allow_paged;
        true
    }
}

#[derive(Default)]
struct ResidencyState {
    slots: HashMap<DeviceKey, Resident>,
    stats: ResidencyStats,
}

/// Keeps at most one resident backend and its [`BoundWeights`] per device across runs in one
/// process. Owned and dropped by the caller (never a process-wide static, so tests release VRAM
/// as soon as they finish).
pub struct Residency {
    mode: ResidencyMode,
    inner: Mutex<ResidencyState>,
}

impl Residency {
    /// Create an empty residency table running in `mode`.
    pub fn new(mode: ResidencyMode) -> Self {
        Self {
            mode,
            inner: Mutex::new(ResidencyState::default()),
        }
    }

    /// The mode this residency table was created with.
    pub const fn mode(&self) -> ResidencyMode {
        self.mode
    }

    /// Snapshot of load, reuse, and eviction counters.
    pub fn stats(&self) -> ResidencyStats {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .stats
    }

    /// Drop every currently kept resident, counting each as an eviction.
    pub fn clear(&self) {
        let evicted: Vec<Resident> = {
            let mut state = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            let n = state.slots.len() as u64;
            state.stats.evictions += n;
            state.slots.drain().map(|(_, r)| r).collect()
        };
        drop(evicted);
    }

    /// Acquire a resident lease for `(model, on, ec)`. On a hit, removes the resident from its
    /// device slot for the duration of the lease; on a miss, evicts any existing resident on that
    /// device before constructing a new backend.
    pub(crate) fn lease(
        &self,
        model: &SeamModel,
        on: ForcedOn,
        ec: &Arc<EngineConfig>,
        paged_binder: bool,
    ) -> Result<Lease<'_>> {
        let dev_key = DeviceKey::of(on, ec)?;
        let key = ResidentKey::of(model, on, ec, paged_binder);

        let existing = {
            let mut state = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            match state.slots.remove(&dev_key) {
                Some(res) if res.reusable_for(&key, paged_binder) => {
                    state.stats.reuses += 1;
                    Some(res)
                }
                Some(evicted) => {
                    state.stats.evictions += 1;
                    // Drop the evicted backend outside the lock so VRAM is freed before we build
                    // the replacement.
                    drop(state);
                    drop(evicted);
                    None
                }
                None => None,
            }
        };

        #[cfg(vulkan_backend)]
        let mut prev_vulkan_cfg = None;
        let resident = match existing {
            Some(res) => {
                #[cfg(vulkan_backend)]
                let mut res = res;
                #[cfg(vulkan_backend)]
                if let ResidentBackend::Vulkan(vk) = &mut res.backend {
                    prev_vulkan_cfg = Some(vk.set_run_cfg(ec.clone()));
                }
                res
            }
            None => {
                let backend = build_backend(model, on, ec)?;
                let mut state = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                state.stats.loads += 1;
                Resident {
                    key,
                    backend,
                    bound: None,
                }
            }
        };

        Ok(Lease {
            residency: self,
            dev_key,
            resident: Some(resident),
            #[cfg(vulkan_backend)]
            prev_vulkan_cfg,
        })
    }
}

fn build_backend(
    model: &SeamModel,
    on: ForcedOn,
    ec: &Arc<EngineConfig>,
) -> Result<ResidentBackend> {
    match on {
        ForcedOn::CpuReference => Ok(ResidentBackend::Cpu(Box::new(CpuBackend::reference_with(
            ec.clone(),
        )))),
        ForcedOn::Cpu => Ok(ResidentBackend::Cpu(Box::new(CpuBackend::new_with(
            ec.clone(),
        )))),
        #[cfg(vulkan_backend)]
        ForcedOn::Vulkan => {
            crate::seam::refuse_unimplemented_arch_on(model.config(), "vulkan")?;
            let vk = infr_vulkan::VulkanBackend::new_with(ec.clone())
                .map_err(|e| anyhow!("vulkan init: {e}"))?;
            crate::seam::settle_vram(&vk);
            Ok(ResidentBackend::Vulkan(Box::new(vk)))
        }
        #[cfg(not(vulkan_backend))]
        ForcedOn::Vulkan => {
            let _ = model;
            Err(anyhow!("the Vulkan backend is not available in this build"))
        }
        #[cfg(metal_backend)]
        ForcedOn::Metal => {
            crate::seam::refuse_unimplemented_arch_on(model.config(), "metal")?;
            let mtl = infr_metal::MetalBackend::new_with(ec.clone())
                .map_err(|e| anyhow!("metal init: {e}"))?;
            Ok(ResidentBackend::Metal(Box::new(mtl)))
        }
        #[cfg(not(metal_backend))]
        ForcedOn::Metal => {
            let _ = model;
            Err(anyhow!("the Metal backend is not available in this build"))
        }
    }
}

/// Active borrow of a resident backend and its [`BoundWeights`]. Returns the resident to its
/// device slot on drop (if weights were successfully bound and the backend is not poisoned).
pub(crate) struct Lease<'a> {
    residency: &'a Residency,
    dev_key: DeviceKey,
    resident: Option<Resident>,
    #[cfg(vulkan_backend)]
    prev_vulkan_cfg: Option<Arc<EngineConfig>>,
}

impl Lease<'_> {
    pub(crate) fn parts_mut(&mut self) -> (&mut ResidentBackend, &mut Option<BoundWeights>) {
        let r = self
            .resident
            .as_mut()
            .expect("resident is present until Lease::drop");
        (&mut r.backend, &mut r.bound)
    }

    #[cfg(test)]
    pub(crate) fn weights_addr(&self) -> Option<usize> {
        self.resident
            .as_ref()
            .and_then(|r| r.bound.as_ref())
            .map(|b| b.weights_ptr() as usize)
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        #[cfg(vulkan_backend)]
        let prev_vulkan_cfg = self.prev_vulkan_cfg.take();
        #[cfg(vulkan_backend)]
        let Some(mut res) = self.resident.take() else {
            return;
        };
        #[cfg(not(vulkan_backend))]
        let Some(res) = self.resident.take() else {
            return;
        };
        if res.bound.is_none() {
            // Never keep a resident whose cold init failed before binding weights.
            return;
        }
        #[cfg(vulkan_backend)]
        if let ResidentBackend::Vulkan(vk) = &mut res.backend {
            if vk.is_poisoned() {
                return;
            }
            if let Some(prev) = prev_vulkan_cfg {
                vk.set_run_cfg(prev);
            }
            vk.reset_run_state();
        }
        let displaced = {
            let mut state = self
                .residency
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let prev = state.slots.insert(self.dev_key.clone(), res);
            if prev.is_some() {
                state.stats.evictions += 1;
            }
            prev
        };
        drop(displaced);
    }
}

/// Verify that a teacher-forced run on a resident backend matches a fresh backend bit for bit
/// (`f32::to_bits`) and reports the exact same kernel list.
pub(crate) fn verify_forced(resident: &ForcedLogits, fresh: &ForcedLogits) -> Result<()> {
    ensure!(
        resident.vocab == fresh.vocab,
        "residency verify: vocab differs (resident {} vs fresh {})",
        resident.vocab,
        fresh.vocab
    );
    ensure!(
        resident.prefill_rows == fresh.prefill_rows,
        "residency verify: prefill_rows differs (resident {} vs fresh {})",
        resident.prefill_rows,
        fresh.prefill_rows
    );
    ensure!(
        resident.denoise_rows == fresh.denoise_rows,
        "residency verify: denoise_rows differs (resident {} vs fresh {})",
        resident.denoise_rows,
        fresh.denoise_rows
    );
    ensure!(
        resident.positions == fresh.positions,
        "residency verify: positions differ (resident {:?} vs fresh {:?})",
        resident.positions,
        fresh.positions
    );
    ensure!(
        resident.seq == fresh.seq,
        "residency verify: sequence differs (resident len {} vs fresh len {})",
        resident.seq.len(),
        fresh.seq.len()
    );
    ensure!(
        resident.chunk_starts == fresh.chunk_starts,
        "residency verify: chunk_starts differ (resident {:?} vs fresh {:?})",
        resident.chunk_starts,
        fresh.chunk_starts
    );
    ensure!(
        resident.shape == fresh.shape,
        "residency verify: graph shape differs (resident {:?} vs fresh {:?})",
        resident.shape,
        fresh.shape
    );
    verify_f32_bits(
        &resident.logits,
        &fresh.logits,
        resident.vocab,
        "residency verify: logits",
    )?;
    verify_routing(resident.routing.as_ref(), fresh.routing.as_ref())?;
    if resident.kernels != fresh.kernels {
        let only_resident: Vec<_> = resident
            .kernels
            .iter()
            .filter(|k| !fresh.kernels.contains(k))
            .copied()
            .collect();
        let only_fresh: Vec<_> = fresh
            .kernels
            .iter()
            .filter(|k| !resident.kernels.contains(k))
            .copied()
            .collect();
        bail!(
            "residency verify: kernel list differs (only in resident: {only_resident:?}; only in \
             fresh: {only_fresh:?})"
        );
    }
    Ok(())
}

/// Verify that a greedy-tail run on a resident Vulkan backend matches a fresh backend bit for bit.
#[cfg(vulkan_backend)]
pub(crate) fn verify_greedy_tail(resident: &GreedyTail, fresh: &GreedyTail) -> Result<()> {
    ensure!(
        resident.ids == fresh.ids,
        "residency verify (greedy): sampled ids differ (resident {:?} vs fresh {:?})",
        resident.ids,
        fresh.ids
    );
    ensure!(
        resident.natural_stop == fresh.natural_stop,
        "residency verify (greedy): natural_stop differs (resident {} vs fresh {})",
        resident.natural_stop,
        fresh.natural_stop
    );
    ensure!(
        resident.resumed_at_boundary == fresh.resumed_at_boundary,
        "residency verify (greedy): resumed_at_boundary differs (resident {} vs fresh {})",
        resident.resumed_at_boundary,
        fresh.resumed_at_boundary
    );
    verify_f32_bits(
        &resident.row,
        &fresh.row,
        resident.row.len().max(1),
        "residency verify (greedy): tail row",
    )?;
    Ok(())
}

fn verify_f32_bits(resident: &[f32], fresh: &[f32], stride: usize, label: &str) -> Result<()> {
    ensure!(
        resident.len() == fresh.len(),
        "{label}: length differs (resident {} vs fresh {})",
        resident.len(),
        fresh.len()
    );
    if let Some(i) = (0..resident.len()).find(|&i| resident[i].to_bits() != fresh[i].to_bits()) {
        let row = i.checked_div(stride).unwrap_or(0);
        let col = i.checked_rem(stride).unwrap_or(i);
        bail!(
            "{label}: first bit mismatch at row {row}, col {col} (resident {} [0x{:08x}] vs \
             fresh {} [0x{:08x}])",
            resident[i],
            resident[i].to_bits(),
            fresh[i],
            fresh[i].to_bits(),
        );
    }
    Ok(())
}

fn verify_routing(resident: Option<&Routing>, fresh: Option<&Routing>) -> Result<()> {
    match (resident, fresh) {
        (None, None) => Ok(()),
        (Some(a), Some(b)) => {
            ensure!(
                a.layers == b.layers
                    && a.n_used == b.n_used
                    && a.n_expert == b.n_expert
                    && a.ids == b.ids,
                "residency verify: MoE routing selections differ"
            );
            verify_f32_bits(
                &a.scores,
                &b.scores,
                a.n_used.max(1),
                "residency verify: MoE routing scores",
            )
        }
        _ => bail!(
            "residency verify: MoE routing presence differs (resident {} vs fresh {})",
            resident.is_some(),
            fresh.is_some()
        ),
    }
}
