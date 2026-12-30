//! Model residency manager: separates each hosted model's always-present request-side metadata
//! and admission semaphores from its resident generator behind a short-lived lock, and owns the
//! managed model table and replica-group routing.

use std::{
    cmp::Reverse,
    collections::HashSet,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

use tokio::sync::Semaphore;

use crate::{ChatGenerator, ServeStats};

/// Lifecycle state of a managed model entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelState {
    /// Declared in configuration; not yet opened.
    Declared,
    /// Always-present metadata and admission handles are ready, with no resident engine loaded.
    Parked,
    /// An engine is being loaded onto its device.
    Loading,
    /// An engine is resident and ready to serve requests.
    Resident,
    /// Loading failed or the resident backend was poisoned.
    Failed(String),
}

/// Point-in-time snapshot of a managed model's lifecycle state and residency metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStateSnapshot {
    /// Current lifecycle state.
    pub state: ModelState,
    /// Whether the model is pinned against demotion or parking.
    pub pinned: bool,
    /// Whether a resident engine is currently attached.
    pub has_engine: bool,
}

/// The resident half of a managed model: the live generator handle while loaded.
#[derive(Clone)]
pub struct ResidentEngine {
    engine: Arc<dyn ChatGenerator>,
}

impl ResidentEngine {
    /// Wrap a live generator as a resident engine.
    pub fn new(engine: Arc<dyn ChatGenerator>) -> Self {
        Self { engine }
    }

    /// Borrow the underlying generator handle.
    pub fn generator(&self) -> &Arc<dyn ChatGenerator> {
        &self.engine
    }

    /// Clone the underlying generator handle.
    pub fn clone_generator(&self) -> Arc<dyn ChatGenerator> {
        self.engine.clone()
    }
}

/// Mutable residency state guarded by a short-lived `std::sync::Mutex`.
///
/// The lock is acquired only to inspect state or clone the `Arc<dyn ChatGenerator>` handle —
/// never held across `.await`, blocking preparation, or GPU work.
struct ManagedState {
    lifecycle: ModelState,
    resident: Option<ResidentEngine>,
}

/// One managed model replica: its always-present wire id, pin policy, admission semaphores,
/// and per-model counters, paired with its resident engine behind a short-lived lock.
///
/// `slots` is per-model admission control — one permit per KV slot (`--parallel N`). A request
/// takes a permit for the whole of its generation and returns it at the end, so at most N generate
/// concurrently on that model and the (N+1)'th queues (tokio's semaphore is FIFO) rather than
/// being rejected. Per-model admission is the point of the multi-model server: a model on the
/// discrete GPU and a model on the iGPU each admit their own N independently — one busy model
/// never starves another that lives on a different device.
#[derive(Clone)]
pub struct ManagedModel {
    pub(crate) id: Arc<str>,
    pinned: bool,
    pub(crate) slots: Arc<Semaphore>,
    /// Admission to [`ChatGenerator::prepare`], with as many permits as `slots`. Preparation —
    /// template render, tokenization, grammar compile — runs on a blocking thread before a request
    /// queues for a slot, so without a bound a burst of requests would be that many threads
    /// competing with generation. The model can generate no more than `slot_capacity` requests at
    /// once, so preparing more than that at once only prepares work that must wait anyway.
    pub(crate) prepares: Arc<Semaphore>,
    /// How many permits `slots` was created with (`--parallel N`, floored at 1). `Semaphore`
    /// reports how many are available but not how many exist, and occupancy is the difference — so
    /// the capacity has to be remembered here or the periodic line cannot say `2/4`.
    pub(crate) slot_capacity: usize,
    /// Per-model request and throughput counters.
    pub(crate) stats: Arc<ServeStats>,
    /// The request fields this model has been said to ignore.
    ignored_fields: Arc<Mutex<HashSet<&'static str>>>,
    /// Lifecycle state and optional resident engine. Never held across `.await` or GPU waits.
    state: Arc<Mutex<ManagedState>>,
}

impl ManagedModel {
    /// Construct a managed model pinned in `Resident` state with a live generator.
    pub fn resident(id: &str, engine: Arc<dyn ChatGenerator>, n_parallel: usize) -> Self {
        Self::new(id, Some(engine), n_parallel)
    }

    /// Construct a managed model pinned in `Parked` state with no resident generator (headless
    /// test and `/v1/models` state).
    pub fn parked(id: &str, n_parallel: usize) -> Self {
        Self::new(id, None, n_parallel)
    }

    pub(crate) fn new(id: &str, engine: Option<Arc<dyn ChatGenerator>>, n_parallel: usize) -> Self {
        let slot_capacity = n_parallel.max(1);
        let state = match engine {
            Some(engine) => ManagedState {
                lifecycle: ModelState::Resident,
                resident: Some(ResidentEngine::new(engine)),
            },
            None => ManagedState {
                lifecycle: ModelState::Parked,
                resident: None,
            },
        };
        Self {
            id: Arc::from(id),
            pinned: true,
            slots: Arc::new(Semaphore::new(slot_capacity)),
            prepares: Arc::new(Semaphore::new(slot_capacity)),
            slot_capacity,
            stats: Arc::default(),
            ignored_fields: Arc::default(),
            state: Arc::new(Mutex::new(state)),
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, ManagedState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wire model identifier.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Whether this model is pinned against demotion or parking.
    pub fn is_pinned(&self) -> bool {
        self.pinned
    }

    /// Total concurrent generation slot capacity (`--parallel N`, floored at 1).
    pub fn slot_capacity(&self) -> usize {
        self.slot_capacity
    }

    /// Per-model slot admission semaphore.
    pub fn slots(&self) -> &Arc<Semaphore> {
        &self.slots
    }

    /// Per-model preparation admission semaphore.
    pub fn prepares(&self) -> &Arc<Semaphore> {
        &self.prepares
    }

    /// Clone the resident generator handle if one is loaded.
    ///
    /// Acquires and immediately releases the internal state lock so callers never hold the mutex
    /// across `.await` or GPU work.
    pub fn resident_engine(&self) -> Option<Arc<dyn ChatGenerator>> {
        self.lock_state()
            .resident
            .as_ref()
            .map(ResidentEngine::clone_generator)
    }

    /// Inspect a point-in-time snapshot of this model's lifecycle state.
    pub fn lifecycle_state(&self) -> ModelStateSnapshot {
        let guard = self.lock_state();
        ModelStateSnapshot {
            state: guard.lifecycle.clone(),
            pinned: self.pinned,
            has_engine: guard.resident.is_some(),
        }
    }

    /// Log that a request's value of `field` was left out, the first time for this model: a
    /// client that sends it sends it with every request.
    pub(crate) fn warn_ignored(&self, field: &'static str) {
        // The set stays whole whatever panicked while it was locked.
        // Not held while the line is written.
        let first = self
            .ignored_fields
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(field);
        if first {
            tracing::warn!(
                model = &*self.id,
                field,
                "left out a request's value that the model cannot follow; not logged again for \
                 this model and field",
            );
        }
    }

    /// Slot permits held right now: what the semaphore is NOT handing out, which is exactly the
    /// set of this model's generations in flight.
    pub fn busy(&self) -> usize {
        self.slot_capacity - self.slots.available_permits().min(self.slot_capacity)
    }

    /// Requests currently waiting to prepare or acquire a slot on this model.
    pub fn queued(&self) -> u64 {
        self.stats.queued.load(Ordering::Relaxed)
    }

    /// Whether a request is being prepared or generated on this model. A queued one waits for one
    /// that is.
    pub fn working(&self) -> bool {
        self.busy() > 0 || self.prepares.available_permits() < self.slot_capacity
    }

    /// Whether this entry's resident backend is poisoned (see [`ChatGenerator::poisoned`]).
    pub fn is_poisoned(&self) -> bool {
        self.resident_engine().is_some_and(|e| e.poisoned())
    }
}

/// All replicas serving one wire `model_id`, in registration order, plus a round-robin cursor
/// for tie-breaking when multiple replicas carry the same load.
pub struct ReplicaGroup {
    pub(crate) id: Arc<str>,
    /// Indices into [`ModelManager::models`]. Invariant: non-empty.
    pub(crate) replicas: Vec<usize>,
    /// Round-robin cursor incremented on every routed request to this group when it has more than
    /// one replica, so equally loaded (including idle) replicas alternate cleanly across requests.
    pub(crate) next: AtomicUsize,
}

impl ReplicaGroup {
    /// Wire model id shared by all replicas in this group.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Indices of this group's replicas in [`ModelManager::models`].
    pub fn replicas(&self) -> &[usize] {
        &self.replicas
    }
}

/// Group `models` by wire `id`, preserving first-seen order.
fn build_groups(models: &[ManagedModel]) -> Arc<Vec<ReplicaGroup>> {
    let mut groups: Vec<ReplicaGroup> = Vec::new();
    for (idx, entry) in models.iter().enumerate() {
        if let Some(group) = groups.iter_mut().find(|g| g.id == entry.id) {
            group.replicas.push(idx);
        } else {
            groups.push(ReplicaGroup {
                id: entry.id.clone(),
                replicas: vec![idx],
                next: AtomicUsize::new(0),
            });
        }
    }
    Arc::new(groups)
}

/// Higher is better (healthier / less loaded):
/// 1. Healthy (`!is_poisoned()`) always beats a poisoned replica, even when the healthy replica is
///    busy (a poisoned replica fails immediately without holding permits and would otherwise look
///    idle).
/// 2. Most available slot permits (`slots.available_permits().min(slot_capacity)`).
/// 3. Fewest busy slots (`busy()`), preferring an idle replica over a busy one with the same
///    available permits when capacities differ.
/// 4. Shortest waiting queue (`queued()`), breaking ties when all replicas are saturated.
fn replica_score(entry: &ManagedModel) -> (bool, usize, Reverse<usize>, Reverse<u64>) {
    let healthy = !entry.is_poisoned();
    let avail = entry.slots.available_permits().min(entry.slot_capacity);
    let busy = entry.busy();
    let queued = entry.queued();
    (healthy, avail, Reverse(busy), Reverse(queued))
}

/// Owns the non-empty, ordered table of [`ManagedModel`] replicas, grouped by wire model id for
/// exact-match routing, default-model fallback, and least-loaded replica selection.
#[derive(Clone)]
pub struct ModelManager {
    models: Arc<Vec<ManagedModel>>,
    groups: Arc<Vec<ReplicaGroup>>,
}

impl ModelManager {
    /// Build a manager over a non-empty list of managed models.
    ///
    /// # Panics
    ///
    /// If `models` is empty.
    pub fn new(models: Vec<ManagedModel>) -> Self {
        assert!(!models.is_empty(), "ModelManager needs at least one model");
        let groups = build_groups(&models);
        Self {
            models: Arc::new(models),
            groups,
        }
    }

    /// Build a single-model manager with one resident, pinned generator.
    pub fn single(id: &str, engine: Arc<dyn ChatGenerator>, n_parallel: usize) -> Self {
        Self::new(vec![ManagedModel::resident(id, engine, n_parallel)])
    }

    /// Build a multi-model manager from `(model_id, generator, n_parallel)` tuples.
    ///
    /// # Panics
    ///
    /// If `entries` is empty.
    pub fn multi(entries: Vec<(String, Arc<dyn ChatGenerator>, usize)>) -> Self {
        assert!(
            !entries.is_empty(),
            "ModelManager::multi needs at least one model"
        );
        let models = entries
            .into_iter()
            .map(|(id, generator, n)| ManagedModel::resident(&id, generator, n))
            .collect();
        Self::new(models)
    }

    /// Build a headless single-model manager with no resident generator (parked state).
    pub fn headless(id: &str) -> Self {
        Self::new(vec![ManagedModel::parked(id, 1)])
    }

    /// Every hosted replica in registration order.
    pub fn models(&self) -> &[ManagedModel] {
        &self.models
    }

    /// Shared handle to the hosted replica table (used by graceful drain).
    pub(crate) fn models_arc(&self) -> Arc<Vec<ManagedModel>> {
        self.models.clone()
    }

    /// Distinct wire model groups in registration order; `groups()[0]` is the default route.
    pub fn groups(&self) -> &[ReplicaGroup] {
        &self.groups
    }

    /// Look up a replica group by exact wire model id.
    pub fn group(&self, id: &str) -> Option<&ReplicaGroup> {
        self.groups.iter().find(|g| &*g.id == id)
    }

    /// Whether any hosted replica sits on a poisoned backend.
    pub fn any_poisoned(&self) -> bool {
        self.models.iter().any(ManagedModel::is_poisoned)
    }

    /// KV slot occupancy across every hosted replica: `(busy, total)` permits.
    pub fn slot_occupancy(&self) -> (u64, u64) {
        self.models.iter().fold((0, 0), |(busy, total), m| {
            (busy + m.busy() as u64, total + m.slot_capacity as u64)
        })
    }

    /// Route a request's `model` field to a managed replica: exact id match, else the default
    /// (first) group. Within a multi-replica group, picks the healthiest, least-loaded replica
    /// (non-poisoned first, then highest available slot permits, then lowest busy slots, then
    /// shortest queue) with atomic round-robin tie-breaking.
    pub fn route(&self, requested: &str) -> ManagedModel {
        let group = self.group(requested).unwrap_or(&self.groups[0]);
        if group.replicas.len() == 1 {
            return self.models[group.replicas[0]].clone();
        }
        let n = group.replicas.len();
        let start = group.next.fetch_add(1, Ordering::Relaxed) % n;
        let mut best_idx = group.replicas[start];
        let mut best_score = replica_score(&self.models[best_idx]);
        for offset in 1..n {
            let idx = group.replicas[(start + offset) % n];
            let score = replica_score(&self.models[idx]);
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        self.models[best_idx].clone()
    }
}

#[cfg(test)]
#[path = "manager_tests.rs"]
mod tests;
