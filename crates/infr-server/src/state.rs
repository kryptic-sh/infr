//! The hosted models and the state every handler shares.

use std::{
    cmp::Reverse,
    collections::HashSet,
    net::SocketAddr,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use infr_core::config::Config;
use tokio::sync::Semaphore;

use crate::{ChatGenerator, ServeStats, host::LogThrottle, oai::unix_ts};

/// One hosted model: its wire id, its generator, and its OWN admission semaphore.
///
/// `engine` is an `Option<Arc<dyn ChatGenerator>>` so an entry can exist without a live model (the
/// headless test/`/v1/models` state). It is an `Arc`, NOT an `Arc<Mutex<_>>`: generation runs
/// concurrently and the generator synchronises itself (see [`ChatGenerator`]'s `&self` contract).
///
/// `slots` is PER-MODEL admission control — one permit per KV slot (`--parallel N`). A request
/// takes a permit for the whole of its generation and returns it at the end, so at most N generate
/// concurrently on THAT model and the N+1'th QUEUES (tokio's semaphore is FIFO) rather than being
/// rejected. Per-model (not global) is the point of the multi-model server: a model on the discrete
/// GPU and a model on the iGPU each admit their own N independently — one busy model never starves
/// another that lives on a different device.
#[derive(Clone)]
pub struct ModelEntry {
    pub(crate) id: Arc<str>,
    pub(crate) engine: Option<Arc<dyn ChatGenerator>>,
    pub(crate) slots: Arc<Semaphore>,
    /// How many permits `slots` was created with (`--parallel N`, floored at 1). `Semaphore`
    /// reports how many are AVAILABLE but not how many exist, and occupancy is the difference — so
    /// the capacity has to be remembered here or the periodic line cannot say `2/4`.
    pub(crate) capacity: usize,
    /// Admission to [`ChatGenerator::prepare`], with as many permits as `slots`. Preparation —
    /// template render, tokenization, grammar compile — runs on a blocking thread before a request
    /// queues for a slot, so without a bound a burst of requests would be that many threads
    /// competing with generation. The model can generate no more than `capacity` requests at
    /// once, so preparing more than that at once only prepares work that must wait anyway.
    pub(crate) prepares: Arc<Semaphore>,
    /// Per-model request and throughput counters.
    pub(crate) stats: Arc<ServeStats>,
    /// The request fields this model has been said to ignore.
    ignored_fields: Arc<Mutex<HashSet<&'static str>>>,
}

impl ModelEntry {
    pub(crate) fn new(id: &str, engine: Option<Arc<dyn ChatGenerator>>, n_parallel: usize) -> Self {
        let capacity = n_parallel.max(1);
        Self {
            id: Arc::from(id),
            engine,
            slots: Arc::new(Semaphore::new(capacity)),
            capacity,
            prepares: Arc::new(Semaphore::new(capacity)),
            stats: Arc::default(),
            ignored_fields: Arc::default(),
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
    pub(crate) fn busy(&self) -> usize {
        self.capacity - self.slots.available_permits().min(self.capacity)
    }

    /// Whether a request is being prepared or generated on this model. A queued one waits for one
    /// that is.
    pub(crate) fn working(&self) -> bool {
        self.busy() > 0 || self.prepares.available_permits() < self.capacity
    }

    /// Whether this entry's backend is poisoned (see [`ChatGenerator::poisoned`]).
    pub(crate) fn is_poisoned(&self) -> bool {
        self.engine.as_ref().is_some_and(|e| e.poisoned())
    }
}

/// All replicas serving one wire `model_id`, in registration order, plus a round-robin cursor
/// for tie-breaking when multiple replicas carry the same load.
pub struct ReplicaGroup {
    pub(crate) id: Arc<str>,
    /// Indices into [`AppState::models`]. Invariant: non-empty.
    pub(crate) replicas: Vec<usize>,
    /// Round-robin cursor incremented on every routed request to this group when it has more than
    /// one replica, so equally loaded (including idle) replicas alternate cleanly across requests.
    pub(crate) next: AtomicUsize,
}

/// Group `models` by wire `id`, preserving first-seen order.
fn build_groups(models: &[ModelEntry]) -> Arc<Vec<ReplicaGroup>> {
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
/// 2. Most available slot permits (`slots.available_permits().min(capacity)`).
/// 3. Fewest busy slots (`busy()`), preferring an idle replica over a busy one with the same
///    available permits when capacities differ.
/// 4. Shortest waiting queue (`stats.queued`), breaking ties when all replicas are saturated.
fn replica_score(entry: &ModelEntry) -> (bool, usize, Reverse<usize>, Reverse<u64>) {
    let healthy = !entry.is_poisoned();
    let avail = entry.slots.available_permits().min(entry.capacity);
    let busy = entry.busy();
    let queued = entry.stats.queued.load(Ordering::Relaxed);
    (healthy, avail, Reverse(busy), Reverse(queued))
}

/// Shared server state — a non-empty, ordered set of hosted `ModelEntry`s grouped by wire id. A
/// request is routed to the least-loaded replica whose `id` matches its `model` field; an
/// unknown/empty `model` falls to the DEFAULT group (the first). The single-model server is just
/// the one-entry case.
#[derive(Clone)]
pub struct AppState {
    /// Invariant: non-empty. Every hosted replica (used by drain, health, status, and tests).
    pub(crate) models: Arc<Vec<ModelEntry>>,
    /// Invariant: non-empty. Distinct wire model IDs in registration order, each pointing to its
    /// non-empty list of replica indices in `models`. `groups[0]` is the default route.
    pub(crate) groups: Arc<Vec<ReplicaGroup>>,
    /// The resolved process configuration. The handler reads `serve.api_keys` and
    /// `serve.max_reply_tokens` off it instead of the environment; it is an EXPLICIT constructor
    /// parameter on every entry point that can host a real model, so an embedder cannot silently
    /// end up with auth disabled by forgetting to pass one.
    pub(crate) cfg: Arc<Config>,
    /// Server-wide request/throughput counters. Shared with the periodic reporter task
    /// [`stats_reporter`](crate::stats::stats_reporter) that `serve_state` spawns; a state built
    /// for tests simply has no reporter draining it.
    pub(crate) stats: Arc<ServeStats>,
    /// When this state was built, for `/status`'s uptime.
    pub(crate) started: Instant,
    /// The same moment as Unix seconds: every model card's `created`. A model is loaded once,
    /// before this state exists, so the value holds for the life of the process.
    pub(crate) created: i64,
    /// The address the listener is bound to, which the `Host` check (`host::host_gate`) reads.
    /// `None` for a router served some other way, which is then checked only when
    /// `serve.allowed_hosts` is set.
    pub(crate) bind: Option<SocketAddr>,
    /// The rate limit of `host::host_gate`'s refusal warning.
    pub(crate) host_refusals: Arc<LogThrottle>,
}

impl AppState {
    /// Wrap a single loaded generator for production use with `n_parallel` concurrent slots — the
    /// single-model server (the overwhelming common case). Equivalent to a one-entry
    /// [`multi`](Self::multi).
    pub fn new(
        generator: Arc<dyn ChatGenerator>,
        model_id: impl Into<String>,
        n_parallel: usize,
        cfg: Arc<Config>,
    ) -> Self {
        let models = vec![ModelEntry::new(
            &model_id.into(),
            Some(generator),
            n_parallel,
        )];
        let groups = build_groups(&models);
        Self {
            models: Arc::new(models),
            groups,
            cfg,
            stats: Arc::default(),
            started: Instant::now(),
            created: unix_ts(),
            bind: None,
            host_refusals: Arc::default(),
        }
    }

    /// Host SEVERAL models (or multiple replicas of the same model) at once, each with its OWN
    /// generator and per-replica slot count. Entries sharing a `model_id` form a load-balanced
    /// replica group routed to the least-loaded replica (breaking ties round-robin); the FIRST
    /// group is the default route (used for a request with an unknown or empty `model`). This is
    /// the multi-device host: pass a generator pinned to each physical GPU and the server routes
    /// by model name — see `infr multi`.
    ///
    /// # Panics
    ///
    /// If `entries` is empty: the state invariant is a non-empty model set.
    pub fn multi(entries: Vec<(String, Arc<dyn ChatGenerator>, usize)>, cfg: Arc<Config>) -> Self {
        assert!(
            !entries.is_empty(),
            "AppState::multi needs at least one model"
        );
        let models: Vec<ModelEntry> = entries
            .into_iter()
            .map(|(id, generator, n)| ModelEntry::new(&id, Some(generator), n))
            .collect();
        let groups = build_groups(&models);
        Self {
            models: Arc::new(models),
            groups,
            cfg,
            stats: Arc::default(),
            started: Instant::now(),
            created: unix_ts(),
            bind: None,
            host_refusals: Arc::default(),
        }
    }

    /// No-engine state — for /health, /v1/models, and serialisation tests. Takes the config too,
    /// so an auth/cap test drives `serve.*` through a `Config` value rather than the environment.
    pub fn headless(model_id: impl Into<String>, cfg: Arc<Config>) -> Self {
        let models = vec![ModelEntry::new(&model_id.into(), None, 1)];
        let groups = build_groups(&models);
        Self {
            models: Arc::new(models),
            groups,
            cfg,
            stats: Arc::default(),
            started: Instant::now(),
            created: unix_ts(),
            bind: None,
            host_refusals: Arc::default(),
        }
    }

    /// Does any hosted model sit on a poisoned backend (see [`ChatGenerator::poisoned`])?
    pub(crate) fn any_poisoned(&self) -> bool {
        self.models.iter().any(ModelEntry::is_poisoned)
    }

    /// KV slot occupancy across every hosted model: `(busy, total)` permits.
    pub(crate) fn slot_occupancy(&self) -> (u64, u64) {
        self.models.iter().fold((0, 0), |(busy, total), m| {
            (busy + m.busy() as u64, total + m.capacity as u64)
        })
    }

    /// Route a generation request's `model` field to a hosted entry: an exact id match, else
    /// the default (first) group, where OpenAI answers `model_not_found`. Only
    /// `GET /v1/models/{id}` does that here. When a model has multiple replicas, picks the
    /// healthiest, least-loaded replica (non-poisoned first, then highest available slot permits,
    /// then lowest busy slots, then shortest queue) with atomic round-robin tie-breaking. Returns
    /// a clone of the entry's `Arc` handles (cheap) so the caller owns them across the
    /// `spawn_blocking`.
    pub(crate) fn route(&self, requested: &str) -> ModelEntry {
        let group = self
            .groups
            .iter()
            .find(|g| &*g.id == requested)
            .unwrap_or(&self.groups[0]);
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
