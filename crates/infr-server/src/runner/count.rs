//! The one count of an admitted request: answered, failed, or cancelled by its client leaving.

use super::*;

/// Counts its request once, by whichever claims it first: a finished reply or a failure. A
/// request dropped unclaimed, or claimed as such, was left by its client and counts as
/// cancelled, so no way of leaving needs to be listed anywhere.
///
/// Every holder of the request's [`ReqCtx`] shares one, and the last to drop it decides.
pub struct RequestCount {
    /// The server's counters, which a generation also adds its live tokens to.
    pub(crate) stats: Arc<ServeStats>,
    /// The routed model's counters, when attached for per-model tracking.
    pub(crate) model_stats: Option<Arc<ServeStats>>,
    /// The request's log id.
    pub(super) req: u64,
    /// For the cancellation line, which can be the only one the request leaves.
    route: &'static str,
    model: Arc<str>,
    counted: AtomicBool,
}

impl RequestCount {
    #[cfg(test)]
    pub fn new(
        req: u64,
        route: &'static str,
        model: Arc<str>,
        stats: Arc<ServeStats>,
    ) -> Arc<Self> {
        Self::new_inner(req, route, model, stats, None)
    }

    pub fn with_model(
        req: u64,
        route: &'static str,
        model: Arc<str>,
        stats: Arc<ServeStats>,
        model_stats: Arc<ServeStats>,
    ) -> Arc<Self> {
        Self::new_inner(req, route, model, stats, Some(model_stats))
    }

    fn new_inner(
        req: u64,
        route: &'static str,
        model: Arc<str>,
        stats: Arc<ServeStats>,
        model_stats: Option<Arc<ServeStats>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            stats,
            model_stats,
            req,
            route,
            model,
            counted: AtomicBool::new(false),
        })
    }

    /// Whether the count was still open, which it no longer is.
    fn claim(&self) -> bool {
        !self.counted.swap(true, Ordering::Relaxed)
    }

    /// Count the reply `rec`, unless the request is counted already.
    pub fn completed(&self, rec: &ReqRecord) -> bool {
        let open = self.claim();
        if open {
            self.stats.fold_completion(rec);
            if let Some(m) = &self.model_stats {
                m.fold_model_completion(rec);
            }
        }
        open
    }

    /// Count a request answered without generating, unless the request is counted already: it
    /// has no tokens or times to add.
    pub fn answered(&self) {
        if self.claim() {
            self.stats.fold_answered();
            if let Some(m) = &self.model_stats {
                m.fold_answered();
            }
        }
    }

    /// Count a failure, unless the request is counted already.
    pub fn failed(&self) -> bool {
        let open = self.claim();
        if open {
            self.stats.fold_failure();
            if let Some(m) = &self.model_stats {
                m.fold_failure();
            }
        }
        open
    }

    /// Count the request as left by its client, and log it, unless it is counted already.
    pub fn cancelled(&self) {
        self.cancelled_with(None);
    }

    /// [`Self::cancelled`] for a generation that ended in `error` once its client had left. The
    /// line holds what [`Logged`] keeps of it, as it may be the only trace of a fault of the
    /// server's, and nothing of the engine's answer to the cancellation itself.
    pub fn cancelled_with(&self, error: Option<&anyhow::Error>) {
        if self.claim() {
            let logged = error
                .filter(|e| !e.is::<RequestCancelled>())
                .map_or_else(Logged::default, Logged::of);
            self.stats.fold_cancelled();
            if let Some(m) = &self.model_stats {
                m.fold_cancelled();
            }
            tracing::info!(
                req = self.req,
                route = self.route,
                model = &*self.model,
                param = logged.param,
                error = logged.error.as_deref(),
                "request cancelled: the client left"
            );
        }
    }
}

impl Drop for RequestCount {
    fn drop(&mut self) {
        self.cancelled();
    }
}
