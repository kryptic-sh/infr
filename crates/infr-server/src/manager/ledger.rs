//! Per-device residency ledger, share-based eviction, and placement fingerprinting.

use std::{
    collections::{BTreeMap, HashSet},
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak},
};

use serde::Serialize;

use super::{ManagedModel, ManagerPolicy, ModelState};

/// Recorded placement parameters from a model's first successful load.
///
/// Reloads must reproduce the same placement (context length, prefill chunk, and KV format) so
/// that output remains bit-identical across park/reload cycles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementFingerprint {
    /// Context length per slot.
    pub max_ctx: usize,
    /// Pinned prefill micro-batch chunk height, if applicable.
    pub prefill_chunk: Option<usize>,
    /// Resolved KV cache format label, if applicable.
    pub kv_format: Option<String>,
}

impl PlacementFingerprint {
    /// Describe every field that drifted between `self` (the recorded placement) and `actual`
    /// (the newly loaded placement), or `None` when they match.
    pub(super) fn drift_reason(&self, actual: &Self) -> Option<String> {
        let mut diffs = Vec::new();
        if self.max_ctx != actual.max_ctx {
            diffs.push(format!(
                "context length changed from {} to {}",
                self.max_ctx, actual.max_ctx
            ));
        }
        if self.prefill_chunk != actual.prefill_chunk {
            diffs.push(format!(
                "prefill chunk changed from {:?} to {:?}",
                self.prefill_chunk, actual.prefill_chunk
            ));
        }
        if self.kv_format != actual.kv_format {
            diffs.push(format!(
                "KV format changed from {:?} to {:?}",
                self.kv_format, actual.kv_format
            ));
        }
        if diffs.is_empty() {
            None
        } else {
            Some(diffs.join("; "))
        }
    }
}

/// Point-in-time per-device residency and health ledger exposed on `/status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceStatusSnapshot {
    /// `true` once a poisoned backend or timed-out park leaked memory on this device; new loads
    /// on this device are refused for the rest of the process.
    pub suspect: bool,
    /// Configured device memory budget in bytes, if any.
    pub budget_bytes: Option<u64>,
    /// Total bytes accounted on this device (resident models' charges plus leaked bytes).
    pub charged_bytes: u64,
    /// Permanently leaked bytes from poisoned residents or timed-out parks.
    pub leaked_bytes: u64,
}

/// Internal per-device ledger entry stored under [`ManagerContext`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct DeviceLedgerEntry {
    pub(super) budget_bytes: Option<u64>,
    pub(super) suspect: bool,
    pub(super) leaked_bytes: u64,
}

/// Manager-wide shared coordination state held by [`super::ModelManager`] and every
/// [`ManagedModel`] belonging to it.
///
/// Uses a [`Weak`] reference to the manager's model table so there is no `Arc` cycle.
pub(super) struct ManagerContext {
    /// Process-wide load serialization gate (one load at a time).
    pub(super) load_gate: tokio::sync::Mutex<()>,
    policy: Mutex<ManagerPolicy>,
    ledger: Mutex<BTreeMap<String, DeviceLedgerEntry>>,
    models: OnceLock<Weak<Vec<ManagedModel>>>,
}

impl ManagerContext {
    pub(super) fn new() -> Self {
        Self {
            load_gate: tokio::sync::Mutex::new(()),
            policy: Mutex::new(ManagerPolicy::default()),
            ledger: Mutex::new(BTreeMap::new()),
            models: OnceLock::new(),
        }
    }

    fn lock_policy(&self) -> MutexGuard<'_, ManagerPolicy> {
        self.policy.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_ledger(&self) -> MutexGuard<'_, BTreeMap<String, DeviceLedgerEntry>> {
        self.ledger.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn policy(&self) -> ManagerPolicy {
        *self.lock_policy()
    }

    pub(super) fn set_policy(&self, policy: ManagerPolicy) {
        *self.lock_policy() = policy;
    }

    pub(super) fn set_models(&self, models: &Arc<Vec<ManagedModel>>) {
        let _ = self.models.set(Arc::downgrade(models));
    }

    pub(super) fn models(&self) -> Option<Arc<Vec<ManagedModel>>> {
        self.models.get().and_then(Weak::upgrade)
    }

    pub(super) fn ensure_device(&self, device_key: &str) {
        let mut ledger = self.lock_ledger();
        ledger.entry(device_key.to_string()).or_default();
    }

    pub(super) fn set_device_budget(&self, device_key: String, budget_bytes: Option<u64>) {
        let mut ledger = self.lock_ledger();
        ledger.entry(device_key).or_default().budget_bytes = budget_bytes;
    }

    pub(super) fn device_entry(&self, device_key: &str) -> DeviceLedgerEntry {
        self.lock_ledger()
            .get(device_key)
            .cloned()
            .unwrap_or_default()
    }

    pub(super) fn mark_device_suspect(&self, device_key: &str, leaked_bytes: u64) {
        let mut ledger = self.lock_ledger();
        let entry = ledger.entry(device_key.to_string()).or_default();
        entry.suspect = true;
        entry.leaked_bytes = entry.leaked_bytes.saturating_add(leaked_bytes);
    }

    pub(super) fn ledger_snapshot(&self) -> BTreeMap<String, DeviceLedgerEntry> {
        self.lock_ledger().clone()
    }
}

fn suspect_error(device_key: &str) -> String {
    format!("device {device_key} is marked suspect after an earlier failure; refusing new loads")
}

/// Check device health, exclusive-residency constraints, `max_resident`, and `budget_bytes` before
/// invoking `ModelLoader::load` for `model`.
///
/// Must be called while holding `model.ctx.load_gate` and without holding any model state mutex.
/// Evicts unpinned, unleased, zero-waiter resident siblings on the same device in LRU order,
/// waiting for each eviction's engine teardown (`ParkingGuard`) to complete before returning `Ok`.
pub(super) async fn prepare_device_for_load(model: &ManagedModel) -> Result<(), String> {
    let device_key = model.device_key();
    let siblings = model.ctx.models();

    // Wait for any in-flight sibling teardown (`parking == true`) and detect any poisoned
    // resident on this device before evaluating health or budgets.
    if let Some(models) = &siblings {
        for other in models.iter() {
            if other.device_key() == device_key && !other.same_entry(model) {
                other.wait_while_parking().await;
                other.sync_poisoned();
            }
        }
    }

    if model.ctx.device_entry(device_key).suspect {
        return Err(suspect_error(device_key));
    }

    // Phase 1: exclusive-device rule.
    // A model with `share_bytes == None` claims the whole device exclusively; likewise, any
    // already-resident model on `device_key` with `share_bytes == None` cannot co-reside with
    // another model.
    if let Some(models) = &siblings {
        let mut conflicting: Vec<(Option<std::time::Instant>, ManagedModel)> = models
            .iter()
            .filter(|other| other.device_key() == device_key && !other.same_entry(model))
            .filter_map(|other| {
                let (is_resident, last_used) = other.resident_eviction_info();
                if !is_resident {
                    return None;
                }
                if model.share_bytes().is_none() || other.share_bytes().is_none() {
                    Some((last_used, other.clone()))
                } else {
                    None
                }
            })
            .collect();

        // LRU order (`None` oldest, then earliest `last_used`).
        conflicting.sort_by_key(|(last_used, _)| *last_used);

        for (_, other) in conflicting {
            if let Some(reason) = blocking_reason(&other) {
                return Err(format!(
                    "cannot load `{}` on device `{device_key}`: conflicting resident model `{}` \
                     {reason} and cannot be evicted",
                    model.id(),
                    other.id(),
                ));
            }
            let parked = other.try_park_evict().await;
            if !parked {
                other.wait_while_parking().await;
            }
            if model.ctx.device_entry(device_key).suspect {
                return Err(suspect_error(device_key));
            }
            if !parked && matches!(other.lifecycle_state().state, ModelState::Resident) {
                let reason = blocking_reason(&other).unwrap_or("is busy");
                return Err(format!(
                    "cannot load `{}` on device `{device_key}`: conflicting resident model `{}` \
                     {reason} and cannot be evicted",
                    model.id(),
                    other.id(),
                ));
            }
        }
    }

    // Phase 2: `max_resident` and `budget_bytes` enforcement with LRU eviction.
    let policy = model.ctx.policy();
    let need_bytes = model.share_bytes().unwrap_or(0);
    let mut skipped: HashSet<usize> = HashSet::new();

    loop {
        let entry = model.ctx.device_entry(device_key);
        if entry.suspect {
            return Err(suspect_error(device_key));
        }

        let mut residents: Vec<(usize, Option<std::time::Instant>, u64, ManagedModel)> = Vec::new();
        if let Some(models) = &siblings {
            for (idx, other) in models.iter().enumerate() {
                if other.device_key() != device_key || other.same_entry(model) {
                    continue;
                }
                if let Some((last_used, charged)) = other.resident_ledger_info() {
                    residents.push((idx, last_used, charged, other.clone()));
                }
            }
        }

        let resident_count = residents.len();
        let resident_bytes: u64 = residents
            .iter()
            .fold(0u64, |acc, (_, _, charged, _)| acc.saturating_add(*charged));
        let used_bytes = entry.leaked_bytes.saturating_add(resident_bytes);

        let exceeds_count = policy
            .max_resident
            .is_some_and(|cap| resident_count + 1 > cap);
        let exceeds_budget = entry
            .budget_bytes
            .is_some_and(|budget| used_bytes.saturating_add(need_bytes) > budget);

        if !exceeds_count && !exceeds_budget {
            return Ok(());
        }

        // Choose the least-recently-used evictable resident on this device.
        let mut candidates: Vec<(usize, Option<std::time::Instant>, ManagedModel)> = residents
            .iter()
            .filter(|(idx, _, _, other)| !skipped.contains(idx) && blocking_reason(other).is_none())
            .map(|(idx, last_used, _, other)| (*idx, *last_used, other.clone()))
            .collect();
        candidates.sort_by_key(|(_, last_used, _)| *last_used);

        let Some((victim_idx, _, victim)) = candidates.into_iter().next() else {
            let blockers: Vec<String> = residents
                .iter()
                .map(|(_, _, _, other)| {
                    let why = blocking_reason(other).unwrap_or("could not be evicted");
                    format!("`{}` ({why})", other.id())
                })
                .collect();
            let blocker_suffix = if blockers.is_empty() {
                String::new()
            } else {
                format!("; blocking resident(s): {}", blockers.join(", "))
            };
            if exceeds_budget {
                let budget = entry.budget_bytes.unwrap_or(0);
                return Err(format!(
                    "insufficient device budget on `{device_key}` to load `{}` (need {need_bytes} \
                     bytes, used {used_bytes} of {budget} bytes){blocker_suffix}",
                    model.id(),
                ));
            }
            let cap = policy.max_resident.unwrap_or(0);
            return Err(format!(
                "device `{device_key}` reached max_resident ({cap}) and cannot load \
                 `{}`{blocker_suffix}",
                model.id(),
            ));
        };

        let parked = victim.try_park_evict().await;
        if !parked {
            victim.wait_while_parking().await;
            if matches!(victim.lifecycle_state().state, ModelState::Resident) {
                skipped.insert(victim_idx);
            }
        }
    }
}

fn blocking_reason(model: &ManagedModel) -> Option<&'static str> {
    if model.is_pinned() {
        Some("is pinned")
    } else if model.busy() > 0 {
        Some("is leased")
    } else if model.waiting_model() > 0 {
        Some("has waiting requests")
    } else {
        None
    }
}

#[cfg(test)]
#[path = "ledger_tests.rs"]
mod tests;
