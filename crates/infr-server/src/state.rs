//! The hosted models and the state every handler shares.

use std::{
    collections::HashSet,
    net::SocketAddr,
    sync::{Arc, Mutex, PoisonError},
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
}

/// Shared server state — a non-empty, ordered set of hosted `ModelEntry`s. A request is routed to
/// the entry whose `id` matches its `model` field; an unknown/empty `model` falls to the DEFAULT
/// (the first entry). The single-model server is just the one-entry case.
#[derive(Clone)]
pub struct AppState {
    /// Invariant: non-empty. `models[0]` is the default route.
    pub(crate) models: Arc<Vec<ModelEntry>>,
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
        Self {
            models: Arc::new(vec![ModelEntry::new(
                &model_id.into(),
                Some(generator),
                n_parallel,
            )]),
            cfg,
            stats: Arc::default(),
            started: Instant::now(),
            created: unix_ts(),
            bind: None,
            host_refusals: Arc::default(),
        }
    }

    /// Host SEVERAL models at once, each with its OWN generator and per-model slot count. Each
    /// `(model_id, generator, n_parallel)` becomes a routable entry; the FIRST is the default route
    /// (used for a request with an unknown or empty `model`). This is the multi-device host: pass a
    /// generator pinned to each physical GPU and the server routes by model name — see
    /// `infr multi`.
    ///
    /// # Panics
    ///
    /// If `entries` is empty: the state invariant is a non-empty model set.
    pub fn multi(entries: Vec<(String, Arc<dyn ChatGenerator>, usize)>, cfg: Arc<Config>) -> Self {
        assert!(
            !entries.is_empty(),
            "AppState::multi needs at least one model"
        );
        let models = entries
            .into_iter()
            .map(|(id, generator, n)| ModelEntry::new(&id, Some(generator), n))
            .collect();
        Self {
            models: Arc::new(models),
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
        Self {
            models: Arc::new(vec![ModelEntry::new(&model_id.into(), None, 1)]),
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
        self.models
            .iter()
            .any(|m| m.engine.as_ref().is_some_and(|e| e.poisoned()))
    }

    /// KV slot occupancy across every hosted model: `(busy, total)` permits.
    pub(crate) fn slot_occupancy(&self) -> (u64, u64) {
        self.models.iter().fold((0, 0), |(busy, total), m| {
            (busy + m.busy() as u64, total + m.capacity as u64)
        })
    }

    /// Route a generation request's `model` field to a hosted entry: an exact id match, else
    /// the default (first) entry, where OpenAI answers `model_not_found`. Only
    /// `GET /v1/models/{id}` does that here. Returns a clone of the entry's `Arc` handles
    /// (cheap) so the caller owns them across the `spawn_blocking`.
    pub(crate) fn route(&self, requested: &str) -> ModelEntry {
        self.models
            .iter()
            .find(|m| &*m.id == requested)
            .unwrap_or(&self.models[0])
            .clone()
    }
}
