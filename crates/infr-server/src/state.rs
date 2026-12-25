//! The hosted models and the state every handler shares.

use std::{sync::Arc, time::Instant};

use infr_core::config::Config;

use crate::{
    ChatGenerator, ServeStats,
    host::{Bind, LogThrottle},
    manager::{ManagedModel, ModelManager},
    oai::unix_ts,
};

/// Shared handle to one managed model replica.
pub type ModelEntry = ManagedModel;

/// Shared server state — a [`ModelManager`] holding a non-empty, ordered set of hosted models
/// grouped by wire id, paired with server-wide configuration, counters, and listener metadata.
///
/// A request is routed to the least-loaded replica whose `id` matches its `model` field; an
/// unknown/empty `model` falls to the default group (the first). The single-model server is just
/// the one-entry case.
#[derive(Clone)]
pub struct AppState {
    /// Manages the hosted model table, residency state, and replica-group routing.
    pub(crate) manager: ModelManager,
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
    /// Where the listener is bound, which the `Host` check (`host::host_gate`) reads. `None` for a
    /// router served some other way, which is then checked only when `serve.allowed_hosts` is set.
    pub(crate) bind: Option<Bind>,
    /// The rate limit of `host::host_gate`'s refusal warning.
    pub(crate) host_refusals: Arc<LogThrottle>,
    /// The idle-exit lease, when `serve.idle_exit_secs` asks for one: `idle::track` counts every
    /// request by it, and each admitted request takes a lease of its own to move into its
    /// generation task ([`ReqCtx`](crate::runner::ReqCtx)). `None` when idle exit is off.
    pub(crate) activity: Option<Arc<crate::idle::Activity>>,
}

impl AppState {
    /// Build server state over a pre-constructed [`ModelManager`].
    pub fn from_manager(manager: ModelManager, cfg: Arc<Config>) -> Self {
        let manager = if manager.policy() == crate::ManagerPolicy::default() {
            manager.with_policy(crate::ManagerPolicy::from_config(&cfg))
        } else {
            manager
        };
        let activity =
            (cfg.serve.idle_exit_secs > 0).then(|| Arc::new(crate::idle::Activity::default()));
        Self {
            manager,
            cfg,
            stats: Arc::default(),
            started: Instant::now(),
            created: unix_ts(),
            bind: None,
            host_refusals: Arc::default(),
            activity,
        }
    }

    /// Wrap a single loaded generator for production use with `n_parallel` concurrent slots — the
    /// single-model server (the overwhelming common case). Equivalent to a one-entry
    /// [`multi`](Self::multi).
    pub fn new(
        generator: Arc<dyn ChatGenerator>,
        model_id: impl Into<String>,
        n_parallel: usize,
        cfg: Arc<Config>,
    ) -> Self {
        Self::from_manager(
            ModelManager::single(&model_id.into(), generator, n_parallel),
            cfg,
        )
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
        Self::from_manager(ModelManager::multi(entries), cfg)
    }

    /// No-engine state — for /health, /v1/models, and serialisation tests. Takes the config too,
    /// so an auth/cap test drives `serve.*` through a `Config` value rather than the environment.
    pub fn headless(model_id: impl Into<String>, cfg: Arc<Config>) -> Self {
        Self::from_manager(ModelManager::headless(&model_id.into()), cfg)
    }

    /// Access the underlying [`ModelManager`].
    pub fn manager(&self) -> &ModelManager {
        &self.manager
    }

    /// Does any hosted model sit on a poisoned backend (see [`ChatGenerator::poisoned`])?
    pub(crate) fn any_poisoned(&self) -> bool {
        self.manager.any_poisoned()
    }

    /// KV slot occupancy across every hosted model: `(busy, total)` permits.
    pub(crate) fn slot_occupancy(&self) -> (u64, u64) {
        self.manager.slot_occupancy()
    }

    /// Route a generation request's `model` field to a hosted entry: an exact id match, else
    /// the default (first) group, where OpenAI answers `model_not_found`. Only
    /// `GET /v1/models/{id}` does that here. When a model has multiple replicas, picks the
    /// healthiest, least-loaded replica (non-poisoned first, then highest available slot permits,
    /// then lowest busy slots, then shortest queue) with atomic round-robin tie-breaking. Returns
    /// a cheap `Arc` clone so the caller owns the entry across `spawn_blocking`.
    pub(crate) fn route(&self, requested: &str) -> ModelEntry {
        self.manager.route(requested)
    }
}
