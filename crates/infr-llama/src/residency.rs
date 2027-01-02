//! Keeping loaded models' backends and `BoundWeights` alive across runs in one process.
//!
//! Each [`Residency`] maintains a per-device ledger of resident backends (keyed by model instance
//! ID, backend target, and the construction-time subset of [`EngineConfig`]), bounded by a
//! [`ResidencyBudget`] (byte budget and/or resident-count cap per device). Taking a lease on a
//! matching key reuses the backend and its bound weights without re-uploading — swapping per-run
//! dispatch knobs on Vulkan via [`infr_vulkan::VulkanBackend::set_run_cfg`] for the duration of
//! the lease.
//!
//! While a `Lease` is held on a resident, that resident is pinned against eviction. On a cache
//! miss that would exceed the device's budget, unleased residents on that device are evicted in
//! least-recently-used order and dropped outside the [`Residency`] mutex before the replacement
//! backend is constructed; if leased residents leave insufficient room, the load is refused with
//! an error instead of evicting a leased resident.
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
    /// Keep residents within the configured [`ResidencyBudget`] (defaulting to at most one per
    /// device) and reuse them on matching runs.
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

/// Per-device residency limits enforced by a [`Residency`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidencyBudget {
    /// Maximum total charged bytes permitted on a single device (`None` = unbounded).
    pub max_bytes_per_device: Option<u64>,
    /// Maximum number of resident entries permitted on a single device (`None` = unbounded).
    pub max_residents_per_device: Option<usize>,
}

impl Default for ResidencyBudget {
    /// Single-resident-per-device cap so existing [`Residency::new`] callers never double-allocate
    /// VRAM across sequential model runs.
    fn default() -> Self {
        Self {
            max_bytes_per_device: None,
            max_residents_per_device: Some(1),
        }
    }
}

/// Snapshot of a single device's residency accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceLedger {
    /// Total charged bytes across all residents on this device (both leased and unleased).
    pub charged_bytes: u64,
    /// Total number of residents on this device (both leased and unleased).
    pub resident_count: usize,
    /// Number of residents currently held by an active lease (ineligible for eviction).
    pub leased_count: usize,
}

/// Identifies a device ledger inside a [`Residency`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DeviceKey {
    /// The CPU backend in reference mode.
    CpuReference,
    /// The production CPU backend.
    Cpu,
    /// A Vulkan device, identified by `device.dev` (`None` is the default device).
    Vulkan(Option<String>),
    /// The Metal GPU device.
    Metal,
}

impl fmt::Display for DeviceKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CpuReference => f.write_str("cpu-reference"),
            Self::Cpu => f.write_str("cpu"),
            Self::Vulkan(None) => f.write_str("vulkan(default)"),
            Self::Vulkan(Some(dev)) => write!(f, "vulkan({dev})"),
            Self::Metal => f.write_str("metal"),
        }
    }
}

impl DeviceKey {
    /// Resolve the device ledger key for `(on, ec)`.
    ///
    /// # Errors
    ///
    /// Returns an error if `on` names a backend (`Vulkan` or `Metal`) that is not compiled into
    /// this build.
    pub fn for_target(on: ForcedOn, ec: &EngineConfig) -> Result<Self> {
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
            key.kernels.vulkan.fuse_softcap = def.kernels.vulkan.fuse_softcap;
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

struct StoredResident {
    id: u64,
    resident: Resident,
    charge_bytes: u64,
    last_used: u64,
}

struct ActiveLease {
    charge_bytes: u64,
}

#[derive(Default)]
struct DeviceState {
    unleased: Vec<StoredResident>,
    leased: HashMap<u64, ActiveLease>,
}

impl DeviceState {
    fn leased_bytes(&self) -> u64 {
        self.leased
            .values()
            .fold(0u64, |acc, l| acc.saturating_add(l.charge_bytes))
    }

    fn unleased_bytes(&self) -> u64 {
        self.unleased
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.charge_bytes))
    }

    fn charged_bytes(&self) -> u64 {
        self.leased_bytes().saturating_add(self.unleased_bytes())
    }

    fn resident_count(&self) -> usize {
        self.unleased.len().saturating_add(self.leased.len())
    }

    fn is_empty(&self) -> bool {
        self.unleased.is_empty() && self.leased.is_empty()
    }

    fn snapshot(&self) -> DeviceLedger {
        DeviceLedger {
            charged_bytes: self.charged_bytes(),
            resident_count: self.resident_count(),
            leased_count: self.leased.len(),
        }
    }

    fn fits_additional(&self, budget: ResidencyBudget, additional_bytes: u64) -> bool {
        let count_ok = budget
            .max_residents_per_device
            .is_none_or(|cap| self.resident_count().saturating_add(1) <= cap);
        let bytes_ok = budget
            .max_bytes_per_device
            .is_none_or(|cap| self.charged_bytes().saturating_add(additional_bytes) <= cap);
        count_ok && bytes_ok
    }

    fn ensure_can_fit_after_evicting(
        &self,
        dev_key: &DeviceKey,
        budget: ResidencyBudget,
        additional_bytes: u64,
    ) -> Result<()> {
        if let Some(cap) = budget.max_residents_per_device {
            if cap == 0 {
                bail!("residency refused on {dev_key}: per-device resident cap is 0");
            }
            if self.leased.len().saturating_add(1) > cap {
                bail!(
                    "residency refused on {dev_key}: all {cap} resident slot(s) are currently \
                     held by active leases ({} leased)",
                    self.leased.len()
                );
            }
        }
        if let Some(max_bytes) = budget.max_bytes_per_device {
            if additional_bytes > max_bytes {
                bail!(
                    "residency refused on {dev_key}: model requires {additional_bytes} bytes, \
                     exceeding per-device budget of {max_bytes} bytes"
                );
            }
            let leased_bytes = self.leased_bytes();
            if leased_bytes.saturating_add(additional_bytes) > max_bytes {
                bail!(
                    "residency refused on {dev_key}: active leases hold {leased_bytes} of \
                     {max_bytes} bytes ({} leased), leaving {} bytes free for a \
                     {additional_bytes}-byte model",
                    self.leased.len(),
                    max_bytes.saturating_sub(leased_bytes),
                );
            }
        }
        Ok(())
    }

    fn pop_lru_unleased(&mut self) -> Option<StoredResident> {
        let idx = self
            .unleased
            .iter()
            .enumerate()
            .min_by_key(|(_, r)| (r.last_used, r.id))
            .map(|(i, _)| i)?;
        Some(self.unleased.swap_remove(idx))
    }
}

#[derive(Default)]
struct ResidencyState {
    devices: HashMap<DeviceKey, DeviceState>,
    stats: ResidencyStats,
    next_id: u64,
    clock: u64,
}

impl ResidencyState {
    fn alloc_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }
}

/// Manages resident backends and their `BoundWeights` across runs in one process, enforcing
/// per-device budgets and lease protection. Owned and dropped by the caller (never a process-wide
/// static, so tests release VRAM as soon as they finish).
pub struct Residency {
    mode: ResidencyMode,
    budget: ResidencyBudget,
    inner: Mutex<ResidencyState>,
}

impl Residency {
    /// Create an empty residency table running in `mode` with the default single-resident-per-device
    /// cap ([`ResidencyBudget::default`]).
    pub fn new(mode: ResidencyMode) -> Self {
        Self::with_budget(mode, ResidencyBudget::default())
    }

    /// Create an empty residency table running in `mode` with an explicit [`ResidencyBudget`].
    pub fn with_budget(mode: ResidencyMode, budget: ResidencyBudget) -> Self {
        Self {
            mode,
            budget,
            inner: Mutex::new(ResidencyState::default()),
        }
    }

    /// Create an empty residency table enforcing a per-device byte budget (`max_bytes_per_device`)
    /// with no fixed resident-count cap, allowing multiple models to co-reside while their
    /// combined charge fits.
    pub fn with_device_budget(mode: ResidencyMode, max_bytes_per_device: u64) -> Self {
        Self::with_budget(
            mode,
            ResidencyBudget {
                max_bytes_per_device: Some(max_bytes_per_device),
                max_residents_per_device: None,
            },
        )
    }

    /// Create an empty residency table capping the number of residents per device
    /// (`max_residents_per_device`) with no byte budget.
    pub fn with_max_residents_per_device(
        mode: ResidencyMode,
        max_residents_per_device: usize,
    ) -> Self {
        Self::with_budget(
            mode,
            ResidencyBudget {
                max_bytes_per_device: None,
                max_residents_per_device: Some(max_residents_per_device),
            },
        )
    }

    /// The mode this residency table was created with.
    pub const fn mode(&self) -> ResidencyMode {
        self.mode
    }

    /// The per-device residency budget enforced by this table.
    pub const fn budget(&self) -> ResidencyBudget {
        self.budget
    }

    /// Snapshot of load, reuse, and eviction counters.
    pub fn stats(&self) -> ResidencyStats {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .stats
    }

    /// Snapshot of the accounting ledger for `device`.
    pub fn device_ledger(&self, device: &DeviceKey) -> DeviceLedger {
        let state = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        state
            .devices
            .get(device)
            .map_or_else(DeviceLedger::default, DeviceState::snapshot)
    }

    /// Evict every unleased resident on `device`, dropping them outside the residency mutex and
    /// counting each as an eviction. Actively leased residents on `device` are never touched.
    /// Returns the number of evicted residents.
    pub fn evict_unleased(&self, device: &DeviceKey) -> usize {
        let evicted: Vec<StoredResident> = {
            let mut state = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            let Some(dev) = state.devices.get_mut(device) else {
                return 0;
            };
            let drained = std::mem::take(&mut dev.unleased);
            if dev.is_empty() {
                state.devices.remove(device);
            }
            state.stats.evictions += drained.len() as u64;
            drained
        };
        let count = evicted.len();
        drop(evicted);
        count
    }

    /// Drop every currently unleased resident across all devices, counting each as an eviction.
    /// Actively leased residents are never touched.
    pub fn clear(&self) {
        let evicted: Vec<StoredResident> = {
            let mut state = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            let mut drained = Vec::new();
            state.devices.retain(|_, dev| {
                drained.append(&mut dev.unleased);
                !dev.is_empty()
            });
            state.stats.evictions += drained.len() as u64;
            drained
        };
        drop(evicted);
    }

    /// Acquire a resident lease for `(model, on, ec)`.
    ///
    /// On a cache hit, checks out the matching unleased resident and marks it leased in the
    /// device's ledger so it cannot be evicted while the [`Lease`] is live. On a cache miss,
    /// evicts unleased residents on that device in LRU order (dropping them outside the mutex)
    /// until the device's [`ResidencyBudget`] can accommodate the new resident, or returns an
    /// error if active leases prevent freeing enough room.
    pub(crate) fn lease(
        &self,
        model: &SeamModel,
        on: ForcedOn,
        ec: &Arc<EngineConfig>,
        paged_binder: bool,
    ) -> Result<Lease<'_>> {
        let dev_key = DeviceKey::for_target(on, ec)?;
        let key = ResidentKey::of(model, on, ec, paged_binder);
        let estimated_charge = crate::weight_footprint(model.gguf()).total();

        enum Plan {
            Hit {
                entry_id: u64,
                charge_bytes: u64,
                resident: Resident,
            },
            Miss {
                entry_id: u64,
                evicted: Vec<StoredResident>,
            },
        }

        let plan = {
            let mut state = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            let mut evicted = Vec::new();

            // 1. Look for a matching unleased resident on this device.
            let hit = if let Some(dev) = state.devices.get_mut(&dev_key) {
                if let Some(pos) = dev.unleased.iter().position(|r| r.resident.key == key) {
                    let stored = dev.unleased.swap_remove(pos);
                    if stored.resident.reusable_for(&key, paged_binder) {
                        dev.leased.insert(
                            stored.id,
                            ActiveLease {
                                charge_bytes: stored.charge_bytes,
                            },
                        );
                        Some(stored)
                    } else {
                        // Poisoned or incompatible paged state: discard and treat as miss.
                        evicted.push(stored);
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(stored) = hit {
                state.stats.reuses += 1;
                Plan::Hit {
                    entry_id: stored.id,
                    charge_bytes: stored.charge_bytes,
                    resident: stored.resident,
                }
            } else {
                // Account for any discarded non-reusable entry immediately before admission check.
                if !evicted.is_empty() {
                    state.stats.evictions += evicted.len() as u64;
                }

                // 2. Verify that evicting unleased residents can free enough room BEFORE evicting
                //    anything, so a refused load never destroys other cached models.
                let dev = state.devices.entry(dev_key.clone()).or_default();
                if let Err(err) =
                    dev.ensure_can_fit_after_evicting(&dev_key, self.budget, estimated_charge)
                {
                    if dev.is_empty() {
                        state.devices.remove(&dev_key);
                    }
                    drop(state);
                    drop(evicted);
                    return Err(err);
                }

                // 3. Evict unleased residents in LRU order until the budget admits the new entry.
                let mut lru_evicted = 0u64;
                while !dev.fits_additional(self.budget, estimated_charge) {
                    let victim = dev.pop_lru_unleased().expect(
                        "ensure_can_fit_after_evicting guarantees enough unleased room exists",
                    );
                    evicted.push(victim);
                    lru_evicted += 1;
                }

                let entry_id = state.alloc_id();
                state.stats.evictions += lru_evicted;
                let dev = state.devices.entry(dev_key.clone()).or_default();
                dev.leased.insert(
                    entry_id,
                    ActiveLease {
                        charge_bytes: estimated_charge,
                    },
                );

                Plan::Miss { entry_id, evicted }
            }
        };

        #[cfg(vulkan_backend)]
        let mut prev_vulkan_cfg = None;
        #[cfg(vulkan_backend)]
        let mut vulkan_room_before = None;

        match plan {
            Plan::Hit {
                entry_id,
                charge_bytes,
                resident,
            } => {
                #[cfg(vulkan_backend)]
                let mut resident = resident;
                #[cfg(vulkan_backend)]
                if let ResidentBackend::Vulkan(vk) = &mut resident.backend {
                    prev_vulkan_cfg = Some(vk.set_run_cfg(ec.clone()));
                }
                Ok(Lease {
                    residency: self,
                    dev_key,
                    entry_id,
                    charge_bytes,
                    resident: Some(resident),
                    #[cfg(vulkan_backend)]
                    prev_vulkan_cfg,
                    #[cfg(vulkan_backend)]
                    vulkan_room_before,
                })
            }
            Plan::Miss { entry_id, evicted } => {
                // Drop evicted backends outside the lock so VRAM is freed before constructing the
                // replacement backend.
                drop(evicted);

                // Roll back the active lease reservation if backend construction fails or panics.
                let mut reservation = LeaseReservation {
                    residency: self,
                    dev_key: dev_key.clone(),
                    entry_id,
                    committed: false,
                };

                let backend = build_backend(model, on, ec)?;
                let actual_charge = measure_backend_charge(model, &backend);
                #[cfg(vulkan_backend)]
                if let ResidentBackend::Vulkan(vk) = &backend {
                    vulkan_room_before = Some(vk.alloc_room());
                }

                {
                    let mut state = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                    state.stats.loads += 1;
                    if let Some(dev) = state.devices.get_mut(&dev_key)
                        && let Some(active) = dev.leased.get_mut(&entry_id)
                    {
                        active.charge_bytes = actual_charge;
                    }
                }
                reservation.committed = true;

                Ok(Lease {
                    residency: self,
                    dev_key,
                    entry_id,
                    charge_bytes: actual_charge,
                    resident: Some(Resident {
                        key,
                        backend,
                        bound: None,
                    }),
                    #[cfg(vulkan_backend)]
                    prev_vulkan_cfg,
                    #[cfg(vulkan_backend)]
                    vulkan_room_before,
                })
            }
        }
    }
}

/// Releases an active lease reservation if `build_backend` fails or unwinds before [`Lease`] is
/// constructed.
struct LeaseReservation<'a> {
    residency: &'a Residency,
    dev_key: DeviceKey,
    entry_id: u64,
    committed: bool,
}

impl Drop for LeaseReservation<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let mut state = self
                .residency
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(dev) = state.devices.get_mut(&self.dev_key) {
                dev.leased.remove(&self.entry_id);
                if dev.is_empty() {
                    state.devices.remove(&self.dev_key);
                }
            }
        }
    }
}

fn measure_backend_charge(model: &SeamModel, backend: &ResidentBackend) -> u64 {
    match backend {
        ResidentBackend::Cpu(be) => {
            crate::weights::weight_footprint_for_backend(model.gguf(), be.as_ref()).total()
        }
        #[cfg(vulkan_backend)]
        ResidentBackend::Vulkan(vk) => {
            crate::weights::weight_footprint_for_backend(model.gguf(), vk.as_ref()).total()
        }
        #[cfg(metal_backend)]
        ResidentBackend::Metal(be) => {
            crate::weights::weight_footprint_for_backend(model.gguf(), be.as_ref()).total()
        }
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

/// Active borrow of a resident backend and its [`BoundWeights`]. While held, the resident is
/// pinned in its device's ledger and cannot be evicted; on drop it returns to the unleased pool
/// with an updated LRU timestamp (provided weights were bound and the backend is not poisoned).
pub(crate) struct Lease<'a> {
    residency: &'a Residency,
    dev_key: DeviceKey,
    entry_id: u64,
    charge_bytes: u64,
    resident: Option<Resident>,
    #[cfg(vulkan_backend)]
    prev_vulkan_cfg: Option<Arc<EngineConfig>>,
    #[cfg(vulkan_backend)]
    vulkan_room_before: Option<u64>,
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
        let vulkan_room_before = self.vulkan_room_before.take();
        #[cfg(vulkan_backend)]
        let Some(mut res) = self.resident.take() else {
            return;
        };
        #[cfg(not(vulkan_backend))]
        let Some(res) = self.resident.take() else {
            return;
        };

        #[cfg(vulkan_backend)]
        let (keep, charge_bytes) = {
            let mut keep = res.bound.is_some();
            let mut charge_bytes = self.charge_bytes;
            if let ResidentBackend::Vulkan(vk) = &mut res.backend {
                if vk.is_poisoned() {
                    keep = false;
                } else {
                    if let Some(prev) = prev_vulkan_cfg {
                        vk.set_run_cfg(prev);
                    }
                    vk.reset_run_state();
                    if keep && let Some(room_before) = vulkan_room_before {
                        let delta = room_before.saturating_sub(vk.alloc_room());
                        if delta > 0 {
                            charge_bytes = delta;
                        }
                    }
                }
            }
            (keep, charge_bytes)
        };
        #[cfg(not(vulkan_backend))]
        let (keep, charge_bytes) = (res.bound.is_some(), self.charge_bytes);

        let displaced = {
            let mut state = self
                .residency
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if keep {
                let last_used = state.tick();
                let dev = state.devices.entry(self.dev_key.clone()).or_default();
                dev.leased.remove(&self.entry_id);
                // If an identical key somehow returned concurrently, displace the older copy.
                let prev = dev
                    .unleased
                    .iter()
                    .position(|r| r.resident.key == res.key)
                    .map(|idx| dev.unleased.swap_remove(idx));
                dev.unleased.push(StoredResident {
                    id: self.entry_id,
                    resident: res,
                    charge_bytes,
                    last_used,
                });
                if prev.is_some() {
                    state.stats.evictions += 1;
                }
                prev
            } else {
                if let Some(dev) = state.devices.get_mut(&self.dev_key) {
                    dev.leased.remove(&self.entry_id);
                    if dev.is_empty() {
                        state.devices.remove(&self.dev_key);
                    }
                }
                None
            }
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
