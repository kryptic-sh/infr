//! Model residency manager: separates each hosted model's always-present request-side metadata
//! and admission semaphores from its resident generator behind a short-lived lock, and owns the
//! managed model table, lazy loading, idle parking, and replica-group routing.

use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashSet},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use tokio::sync::{Semaphore, watch};

use crate::{ChatGenerator, ServeStats};

mod ledger;
mod lifecycle;

use ledger::ManagerContext;
pub use ledger::{DeviceStatusSnapshot, PlacementFingerprint};
pub use lifecycle::{WaitModelError, idle_sweeper};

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

impl ModelState {
    /// Wire status label for `/status`.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Declared => "declared",
            Self::Parked => "parked",
            Self::Loading => "loading",
            Self::Resident => "resident",
            Self::Failed(_) => "failed",
        }
    }
}

/// Why a resident model was parked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParkReason {
    /// Parked after exceeding its configured idle timeout.
    Idle,
    /// Parked to free device memory for another model.
    Evict,
}

impl ParkReason {
    /// Prometheus label value for `infr_model_parks_total{reason=...}`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Evict => "evict",
        }
    }
}

/// Residency policy for a managed model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelPolicy {
    /// Never demote or park this model.
    pub pin: bool,
    /// Park this model after being unused for this duration (ignored when `pin` is `true`).
    pub idle_timeout: Option<Duration>,
    /// Configured device memory share in bytes, if any.
    pub share_bytes: Option<u64>,
    /// Minimum delay before a subsequent request retries after a load failure.
    pub retry_backoff: Duration,
    /// Optional timeout bounding engine teardown when parking (`None` = wait indefinitely).
    /// When exceeded, the model's charged bytes remain leaked in the device ledger and the
    /// device is marked `suspect`.
    pub park_timeout: Option<Duration>,
}

/// Result of loading a managed model onto its device.
pub struct LoadedModel {
    /// The live generator handle.
    pub engine: Arc<dyn ChatGenerator>,
    /// Context length reported or clamped at load time, if known.
    pub max_ctx: Option<usize>,
    /// Bytes charged to the device ledger for this resident model.
    pub charged_bytes: u64,
    /// Placement fingerprint captured at load time, used to refuse reloads whose placement drifts.
    pub placement: Option<PlacementFingerprint>,
}

impl LoadedModel {
    /// Wrap a loaded generator, reading `max_ctx` from [`ChatGenerator::context_length`].
    pub fn new(engine: Arc<dyn ChatGenerator>) -> Self {
        let max_ctx = engine.context_length();
        Self {
            engine,
            max_ctx,
            charged_bytes: 0,
            placement: None,
        }
    }

    /// Override the loaded context length.
    #[must_use]
    pub const fn with_max_ctx(mut self, max_ctx: Option<usize>) -> Self {
        self.max_ctx = max_ctx;
        self
    }

    /// Record the bytes charged for this resident model.
    #[must_use]
    pub const fn with_charged_bytes(mut self, charged_bytes: u64) -> Self {
        self.charged_bytes = charged_bytes;
        self
    }

    /// Attach the placement fingerprint captured during this load.
    #[must_use]
    pub fn with_placement(mut self, placement: Option<PlacementFingerprint>) -> Self {
        self.placement = placement;
        self
    }
}

/// Synchronous (blocking) factory that loads a model's resident [`ChatGenerator`].
///
/// Invoked on Tokio's blocking pool (`spawn_blocking`) under the manager's process-wide load gate
/// so at most one load runs at a time and the manager's state mutex is never held across blocking
/// or GPU work.
pub trait ModelLoader: Send + Sync + 'static {
    /// Load the model and return its resident engine and metadata.
    ///
    /// # Errors
    ///
    /// Returns any I/O, device, or allocation error that prevented loading.
    fn load(&self) -> anyhow::Result<LoadedModel>;
}

impl<F> ModelLoader for F
where
    F: Fn() -> anyhow::Result<LoadedModel> + Send + Sync + 'static,
{
    fn load(&self) -> anyhow::Result<LoadedModel> {
        self()
    }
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

/// Point-in-time residency and lifecycle metrics for one managed model.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelResidencySnapshot {
    /// Current lifecycle state.
    pub state: ModelState,
    /// Whether the model is pinned against demotion or parking.
    pub pinned: bool,
    /// Whether a resident engine is currently attached.
    pub has_engine: bool,
    /// Configured device memory share in bytes, if any.
    pub share_bytes: Option<u64>,
    /// Bytes currently charged for the resident engine (`0` when not resident).
    pub charged_bytes: u64,
    /// Seconds since this model was last loaded or used, if ever.
    pub last_used_secs_ago: Option<f64>,
    /// Total completed loads.
    pub loads: u64,
    /// Total parks caused by idle timeout.
    pub parks_idle: u64,
    /// Total parks caused by eviction.
    pub parks_evict: u64,
    /// Cumulative seconds spent loading.
    pub load_seconds_total: f64,
    /// Duration of the most recent successful load, in seconds.
    pub last_load_seconds: Option<f64>,
    /// Most recent load error, cleared on the next successful load.
    pub last_error: Option<String>,
    /// Requests currently waiting for this model to load.
    pub waiting_model: usize,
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
    parking: bool,
    poisoned: bool,
    max_ctx: Option<usize>,
    charged_bytes: u64,
    recorded_placement: Option<PlacementFingerprint>,
    last_used: Option<Instant>,
    loads_total: u64,
    parks_idle: u64,
    parks_evict: u64,
    load_seconds_total: f64,
    last_load_seconds: Option<f64>,
    last_error: Option<String>,
    last_failed_at: Option<Instant>,
}

impl ManagedState {
    fn new(
        lifecycle: ModelState,
        resident: Option<ResidentEngine>,
        max_ctx: Option<usize>,
        charged_bytes: u64,
        last_used: Option<Instant>,
    ) -> Self {
        Self {
            lifecycle,
            resident,
            parking: false,
            poisoned: false,
            max_ctx,
            charged_bytes,
            recorded_placement: None,
            last_used,
            loads_total: 0,
            parks_idle: 0,
            parks_evict: 0,
            load_seconds_total: 0.0,
            last_load_seconds: None,
            last_error: None,
            last_failed_at: None,
        }
    }
}

/// One managed model replica: its always-present wire id, pin policy, admission semaphores,
/// optional lazy loader, and per-model counters, paired with its resident engine behind a
/// short-lived lock.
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
    device_key: Arc<str>,
    pinned: bool,
    idle_timeout: Option<Duration>,
    share_bytes: Option<u64>,
    retry_backoff: Duration,
    park_timeout: Option<Duration>,
    loader: Option<Arc<dyn ModelLoader>>,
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
    /// Epoch broadcast incremented whenever a load or park finishes so waiters never lose wakeups.
    state_epoch: Arc<watch::Sender<u64>>,
    /// Requests currently waiting for this model to finish loading.
    waiting_model: Arc<AtomicUsize>,
    /// Manager-wide load serialization gate, policy, and per-device residency ledger.
    ctx: Arc<ManagerContext>,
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

    /// Construct a lazy managed model starting in `Declared` state with a [`ModelLoader`].
    pub fn declared(
        id: &str,
        n_parallel: usize,
        policy: ModelPolicy,
        loader: Arc<dyn ModelLoader>,
    ) -> Self {
        let state = ManagedState::new(ModelState::Declared, None, None, 0, None);
        Self::from_parts(id, n_parallel, policy, Some(loader), state)
    }

    /// Construct a managed model that starts `Resident` with an explicit [`ModelPolicy`] and
    /// [`ModelLoader`] so it can be parked and reloaded later.
    pub fn resident_with_loader(
        id: &str,
        loaded: LoadedModel,
        n_parallel: usize,
        policy: ModelPolicy,
        loader: Arc<dyn ModelLoader>,
    ) -> Self {
        let max_ctx = loaded.max_ctx.or_else(|| loaded.engine.context_length());
        let charged = if loaded.charged_bytes > 0 {
            loaded.charged_bytes
        } else {
            policy.share_bytes.unwrap_or(0)
        };
        let mut state = ManagedState::new(
            ModelState::Resident,
            Some(ResidentEngine::new(loaded.engine)),
            max_ctx,
            charged,
            Some(Instant::now()),
        );
        state.recorded_placement = loaded.placement;
        Self::from_parts(id, n_parallel, policy, Some(loader), state)
    }

    /// Assign a device key for per-device ledger accounting and eviction (defaults to `"default"`).
    #[must_use]
    pub fn with_device_key(mut self, device_key: impl Into<String>) -> Self {
        self.device_key = Arc::from(device_key.into());
        self
    }

    pub(crate) fn new(id: &str, engine: Option<Arc<dyn ChatGenerator>>, n_parallel: usize) -> Self {
        let policy = ModelPolicy {
            pin: true,
            idle_timeout: None,
            share_bytes: None,
            retry_backoff: Duration::ZERO,
            park_timeout: None,
        };
        let state = match engine {
            Some(engine) => {
                let max_ctx = engine.context_length();
                ManagedState::new(
                    ModelState::Resident,
                    Some(ResidentEngine::new(engine)),
                    max_ctx,
                    0,
                    None,
                )
            }
            None => ManagedState::new(ModelState::Parked, None, None, 0, None),
        };
        Self::from_parts(id, n_parallel, policy, None, state)
    }

    fn from_parts(
        id: &str,
        n_parallel: usize,
        policy: ModelPolicy,
        loader: Option<Arc<dyn ModelLoader>>,
        state: ManagedState,
    ) -> Self {
        let slot_capacity = n_parallel.clamp(1, u32::MAX as usize);
        let (state_epoch, _) = watch::channel(0u64);
        Self {
            id: Arc::from(id),
            device_key: Arc::from("default"),
            pinned: policy.pin,
            idle_timeout: policy.idle_timeout,
            share_bytes: policy.share_bytes,
            retry_backoff: policy.retry_backoff,
            park_timeout: policy.park_timeout,
            loader,
            slots: Arc::new(Semaphore::new(slot_capacity)),
            prepares: Arc::new(Semaphore::new(slot_capacity)),
            slot_capacity,
            stats: Arc::default(),
            ignored_fields: Arc::default(),
            state: Arc::new(Mutex::new(state)),
            state_epoch: Arc::new(state_epoch),
            waiting_model: Arc::new(AtomicUsize::new(0)),
            ctx: Arc::new(ManagerContext::new()),
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, ManagedState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wire model identifier.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Device key used for per-device ledger accounting and eviction.
    pub fn device_key(&self) -> &str {
        &self.device_key
    }

    pub(super) fn same_entry(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }

    pub(super) fn resident_eviction_info(&self) -> (bool, Option<Instant>) {
        let guard = self.lock_state();
        let is_resident = matches!(guard.lifecycle, ModelState::Resident) && !guard.parking;
        (is_resident, guard.last_used)
    }

    pub(super) fn resident_ledger_info(&self) -> Option<(Option<Instant>, u64)> {
        let guard = self.lock_state();
        if !matches!(guard.lifecycle, ModelState::Resident) || guard.parking {
            return None;
        }
        let charged = if guard.charged_bytes > 0 {
            guard.charged_bytes
        } else {
            self.share_bytes.unwrap_or(0)
        };
        Some((guard.last_used, charged))
    }

    /// Whether this model is pinned against demotion or parking.
    pub fn is_pinned(&self) -> bool {
        self.pinned
    }

    /// Configured idle timeout, if any.
    pub fn idle_timeout(&self) -> Option<Duration> {
        self.idle_timeout
    }

    /// Configured device memory share in bytes, if any.
    pub fn share_bytes(&self) -> Option<u64> {
        self.share_bytes
    }

    /// Whether this model has a lazy loader attached.
    pub fn has_loader(&self) -> bool {
        self.loader.is_some()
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

    /// Requests currently waiting for this model to finish loading.
    pub fn waiting_model(&self) -> usize {
        self.waiting_model.load(Ordering::Relaxed)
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

    /// Context length of the currently resident engine, or `None` when not loaded.
    pub fn resident_context_length(&self) -> Option<usize> {
        let guard = self.lock_state();
        if !matches!(guard.lifecycle, ModelState::Resident) {
            return None;
        }
        guard.max_ctx.or_else(|| {
            guard
                .resident
                .as_ref()
                .and_then(|r| r.generator().context_length())
        })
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

    /// Whether a request is being prepared or generated on this model, or the model is actively
    /// loading or tearing down. A queued request waits for one that is.
    pub fn working(&self) -> bool {
        if self.busy() > 0 || self.prepares.available_permits() < self.slot_capacity {
            return true;
        }
        let guard = self.lock_state();
        guard.parking || matches!(guard.lifecycle, ModelState::Loading)
    }

    /// Whether this entry's resident backend is poisoned (see [`ChatGenerator::poisoned`]).
    ///
    /// Detecting a poisoned resident transitions the model to [`ModelState::Failed`], retains its
    /// charged bytes as permanently leaked in the device ledger, and marks its device `suspect`.
    pub fn is_poisoned(&self) -> bool {
        self.sync_poisoned()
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

/// Higher is better (healthier / more ready / less loaded):
/// 1. Healthy (`!is_poisoned()`) always beats a poisoned replica, even when the healthy replica is
///    busy (a poisoned replica fails immediately without holding permits and would otherwise look
///    idle).
/// 2. Already resident (`resident_engine().is_some()`) beats a non-resident replica so requests
///    reuse loaded replicas before waking parked ones.
/// 3. Most available slot permits (`slots.available_permits().min(slot_capacity)`).
/// 4. Fewest busy slots (`busy()`), preferring an idle replica over a busy one with the same
///    available permits when capacities differ.
/// 5. Shortest waiting queue (`queued()`), breaking ties when all replicas are saturated.
fn replica_score(entry: &ManagedModel) -> (bool, bool, usize, Reverse<usize>, Reverse<u64>) {
    let healthy = !entry.is_poisoned();
    let resident = entry.resident_engine().is_some();
    let avail = entry.slots.available_permits().min(entry.slot_capacity);
    let busy = entry.busy();
    let queued = entry.queued();
    (healthy, resident, avail, Reverse(busy), Reverse(queued))
}

/// Server-wide residency policy for [`ModelManager`], read from `[serve]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ManagerPolicy {
    /// Maximum simultaneously resident models per device (`None` = byte budget decides).
    pub max_resident: Option<usize>,
    /// Minimum residency duration before a loaded model may be parked.
    pub min_resident: Duration,
    /// Batching hold duration before switching to another waiting model.
    pub switch_hold: Duration,
    /// Default timeout bounding engine teardown during a park (`None` = wait indefinitely).
    pub park_timeout: Option<Duration>,
}

impl ManagerPolicy {
    /// Build a server-wide residency policy from the resolved [`infr_core::config::Config`].
    pub fn from_config(cfg: &infr_core::config::Config) -> Self {
        Self {
            max_resident: cfg.serve.max_resident,
            min_resident: Duration::from_secs(cfg.serve.min_resident_secs),
            switch_hold: Duration::from_secs(cfg.serve.switch_hold_secs),
            park_timeout: None,
        }
    }
}

/// Owns the non-empty, ordered table of [`ManagedModel`] replicas, grouped by wire model id for
/// exact-match routing, default-model fallback, serialized lazy loading, idle parking, and
/// least-loaded replica selection.
#[derive(Clone)]
pub struct ModelManager {
    models: Arc<Vec<ManagedModel>>,
    groups: Arc<Vec<ReplicaGroup>>,
    policy: ManagerPolicy,
    ctx: Arc<ManagerContext>,
}

impl ModelManager {
    /// Build a manager over a non-empty list of managed models, attaching a single shared load
    /// gate and per-device ledger across all entries so loads are serialized one at a time.
    ///
    /// # Panics
    ///
    /// If `models` is empty.
    pub fn new(mut models: Vec<ManagedModel>) -> Self {
        assert!(!models.is_empty(), "ModelManager needs at least one model");
        let ctx = Arc::new(ManagerContext::new());
        for model in &mut models {
            model.ctx = ctx.clone();
            ctx.ensure_device(model.device_key());
        }
        let groups = build_groups(&models);
        let models = Arc::new(models);
        ctx.set_models(&models);
        Self {
            models,
            groups,
            policy: ManagerPolicy::default(),
            ctx,
        }
    }

    /// Attach a server-wide [`ManagerPolicy`] to this manager.
    #[must_use]
    pub fn with_policy(mut self, policy: ManagerPolicy) -> Self {
        self.policy = policy;
        self.ctx.set_policy(policy);
        self
    }

    /// Configure the byte budget for `device_key` in the per-device residency ledger.
    #[must_use]
    pub fn with_device_budget(
        self,
        device_key: impl Into<String>,
        budget_bytes: Option<u64>,
    ) -> Self {
        self.ctx.set_device_budget(device_key.into(), budget_bytes);
        self
    }

    /// Mark every replica of `id` as poisoned with `reason`: transitions the model to
    /// [`ModelState::Failed`], retains its charged bytes as permanently leaked in its device
    /// ledger, and marks that device `suspect`.
    ///
    /// Returns `true` if `id` matched a hosted model group.
    pub fn mark_poisoned(&self, id: &str, reason: impl Into<String>) -> bool {
        let Some(group) = self.group(id) else {
            return false;
        };
        let reason = reason.into();
        for &idx in &group.replicas {
            self.models[idx].mark_poisoned(reason.clone());
        }
        true
    }

    /// Point-in-time snapshot of every device ledger, exposed on `/status`.
    pub fn device_status(&self) -> BTreeMap<String, DeviceStatusSnapshot> {
        for model in self.models.iter() {
            model.sync_poisoned();
        }
        let ledger = self.ctx.ledger_snapshot();
        let mut out: BTreeMap<String, DeviceStatusSnapshot> = ledger
            .into_iter()
            .map(|(dev, entry)| {
                (
                    dev,
                    DeviceStatusSnapshot {
                        suspect: entry.suspect,
                        budget_bytes: entry.budget_bytes,
                        charged_bytes: entry.leaked_bytes,
                        leaked_bytes: entry.leaked_bytes,
                    },
                )
            })
            .collect();
        for model in self.models.iter() {
            let entry = out
                .entry(model.device_key().to_string())
                .or_insert(DeviceStatusSnapshot {
                    suspect: false,
                    budget_bytes: None,
                    charged_bytes: 0,
                    leaked_bytes: 0,
                });
            if let Some((_, charged)) = model.resident_ledger_info() {
                entry.charged_bytes = entry.charged_bytes.saturating_add(charged);
            }
        }
        out
    }

    /// Server-wide residency policy (`serve.max_resident`, `serve.min_resident_secs`,
    /// `serve.switch_hold_secs`).
    pub const fn policy(&self) -> ManagerPolicy {
        self.policy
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

    /// Whether any unpinned model has an idle timeout configured.
    pub(crate) fn has_idle_park_policy(&self) -> bool {
        self.models
            .iter()
            .any(|m| !m.is_pinned() && m.idle_timeout().is_some())
    }

    /// KV slot occupancy across every hosted replica: `(busy, total)` permits.
    pub fn slot_occupancy(&self) -> (u64, u64) {
        self.models.iter().fold((0, 0), |(busy, total), m| {
            (busy + m.busy() as u64, total + m.slot_capacity as u64)
        })
    }

    /// Route a request's `model` field to a managed replica: exact id match, else the default
    /// (first) group. Within a multi-replica group, picks the healthiest, least-loaded replica
    /// (non-poisoned first, then resident, then highest available slot permits, then lowest busy
    /// slots, then shortest queue) with atomic round-robin tie-breaking.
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
