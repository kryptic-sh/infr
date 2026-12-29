//! Request observability: per-request tallies, the arrival and completion log lines and the
//! periodic throughput report.

use super::*;

// ---------------------------------------------------------------------------
// Observability
// ---------------------------------------------------------------------------

/// Per-request id: a process-monotonic counter, NOT a timestamp.
///
/// It is deliberately not derived from the wall clock. Two requests admitted in the same
/// millisecond (routine under `--parallel N`) would collide on a `now()`-based id, and the whole
/// value of the id is that the arrival line and the completion line for ONE request can be joined
/// in a log that has N of them interleaved. It is also NOT the wire `id` ([`make_id`]): that one is
/// a client-facing `chatcmpl-…` string, and pinning a log key to a wire format is how the log
/// breaks when the wire format moves.
static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn next_req_id() -> u64 {
    REQ_SEQ.fetch_add(1, Ordering::Relaxed)
}

/// The server-wide counters behind the periodic throughput line, and the gauges behind
/// `active`/`queued`.
///
/// **Everything here is an atomic and nothing here is a lock.** The only counter touched from
/// inside a generation is [`Self::bump_gen`], one relaxed `fetch_add` per emitted delta — the
/// decode loop must not acquire anything, because it is holding the GPU baton for every other
/// sequence behind it (the same reason the SSE channel is unbounded).
///
/// The `interval_*` counters are DRAINED (swapped to zero) by each report, which is what makes
/// the reported numbers cover the interval rather than the process lifetime. The periodic line
/// never reads a cumulative total: a total nobody drains is the thing that silently turns a rate
/// into an average-since-boot. The lifetime counters in [`Self::lifetime`] exist for `/metrics`
/// only, where the scraper takes the rate itself.
#[derive(Debug, Default)]
pub struct ServeStats {
    /// Prompt tokens PREFILLED in this interval. Folded once per request, at completion — the real
    /// count from [`ChatOutcome`], which is not knowable before the generator has tokenized.
    interval_prompt_tokens: AtomicU64,
    /// Tokens GENERATED in this interval, live. Incremented per delta while a generation runs (so a
    /// long request shows up in the intervals it spans, not only in the one it ends in) and
    /// RECONCILED at completion against `ChatOutcome::completion_tokens`, which is authoritative:
    /// a delta is a text piece and is only approximately a token (a think-tag boundary can split
    /// or merge one). The correction is signed, hence `i64`.
    interval_gen_tokens: AtomicI64,
    /// Requests that ENDED in this interval (success, failure or cancellation).
    interval_completed: AtomicU64,
    /// Requests that FAILED in this interval — a subset of `interval_completed`.
    interval_failed: AtomicU64,
    /// Requests whose client left in this interval — a subset of `interval_completed`.
    interval_cancelled: AtomicU64,
    /// Gauge: requests generating right now (holding a slot permit).
    pub(super) active: AtomicU64,
    /// Gauge: requests waiting to be prepared or for a slot permit.
    pub(super) queued: AtomicU64,
    /// Which interval is currently open. Incremented by every [`Self::drain`].
    ///
    /// A completion's correction is only meaningful against the deltas it corrects, and those
    /// deltas may already have been drained and REPORTED. Stamping each request's live count with
    /// the window it landed in is what lets [`Self::fold_completion`] tell "still correctable" from
    /// "already published".
    window: AtomicU64,
    /// Never-drained counters behind `/metrics`.
    pub(super) lifetime: metrics::Lifetime,
}

impl ServeStats {
    /// One decoded piece. The ONE call on the hot path — a single relaxed add.
    fn bump_gen(&self, n: i64) {
        self.interval_gen_tokens.fetch_add(n, Ordering::Relaxed);
    }

    /// The interval currently accepting tokens.
    fn window(&self) -> u64 {
        self.window.load(Ordering::Relaxed)
    }

    /// Fold one finished request's exact tallies in, once.
    ///
    /// **The correction is clamped to what this request still has in the OPEN window.** Deltas are
    /// only an estimate of tokens (a think-tag boundary can split or merge one), so completion
    /// reconciles against `ChatOutcome`'s authoritative count. But a retraction cannot reach a
    /// window that has already been drained and logged, and subtracting it from the current one
    /// takes the tokens out of whatever OTHER request is generating now — a correction from
    /// request A would shrink what request B reports.
    ///
    /// So a negative correction is applied only against `rec.deltas_in_window`, and only while
    /// `rec.window` is still open. Anything older stays as it was reported: an interval line is a
    /// statement about a window that has closed, and the honest move is to leave it alone rather
    /// than to bill the difference to somebody else. A POSITIVE correction is always applied — it
    /// is new information about tokens nobody has counted yet, the same shape as `prompt_tokens`
    /// arriving at completion.
    fn fold_completion_in_window(&self, rec: &ReqRecord, window: u64, deltas_in_window: u64) {
        self.interval_prompt_tokens
            .fetch_add(u64::from(rec.prompt_tokens), Ordering::Relaxed);
        let correction = i64::from(rec.gen_tokens) - rec.deltas as i64;
        if correction > 0 {
            self.bump_gen(correction);
        } else if correction < 0 && window == self.window() {
            // Retract at most what this request itself put into the window that is still open.
            let retractable = deltas_in_window.min(i64::MAX as u64) as i64;
            self.bump_gen(-correction.abs().min(retractable));
        }
        self.interval_completed.fetch_add(1, Ordering::Relaxed);
        self.lifetime.fold_completion(rec);
    }

    pub(super) fn fold_completion(&self, rec: &ReqRecord) {
        self.fold_completion_in_window(rec, rec.window, rec.deltas_in_window);
    }

    pub(super) fn fold_model_completion(&self, rec: &ReqRecord) {
        self.fold_completion_in_window(rec, rec.model_window, rec.model_deltas_in_window);
    }

    /// Fold one request that was answered without generating.
    pub(super) fn fold_answered(&self) {
        self.interval_completed.fetch_add(1, Ordering::Relaxed);
        self.lifetime.fold_answered();
    }

    /// Fold one request that ended in an error. Its partial deltas are already counted; there is no
    /// [`ChatOutcome`] to reconcile against, so nothing is corrected.
    pub(super) fn fold_failure(&self) {
        self.interval_completed.fetch_add(1, Ordering::Relaxed);
        self.interval_failed.fetch_add(1, Ordering::Relaxed);
        self.lifetime.fold_failure();
    }

    /// Fold one request whose client left before its reply was finished. As for a failure, its
    /// tokens are those its deltas already added.
    pub(super) fn fold_cancelled(&self) {
        self.interval_completed.fetch_add(1, Ordering::Relaxed);
        self.interval_cancelled.fetch_add(1, Ordering::Relaxed);
        self.lifetime.fold_cancelled();
    }

    /// Take the interval counters (resetting them to zero) and sample the gauges. `elapsed` is the
    /// REAL time since the last drain, not the nominal period — a tick that ran late must not
    /// inflate the rate it reports.
    pub(super) fn drain(&self, elapsed: Duration) -> StatsWindow {
        // Close the current window BEFORE taking the counters: from here on, a completion whose
        // deltas landed in the old window can no longer retract them (see `fold_completion`).
        self.window.fetch_add(1, Ordering::Relaxed);
        StatsWindow {
            elapsed,
            prompt_tokens: self.interval_prompt_tokens.swap(0, Ordering::Relaxed),
            gen_tokens: self.interval_gen_tokens.swap(0, Ordering::Relaxed).max(0) as u64,
            completed: self.interval_completed.swap(0, Ordering::Relaxed),
            failed: self.interval_failed.swap(0, Ordering::Relaxed),
            cancelled: self.interval_cancelled.swap(0, Ordering::Relaxed),
            active: self.active.load(Ordering::Relaxed),
            queued: self.queued.load(Ordering::Relaxed),
            busy_slots: 0,
            total_slots: 0,
        }
    }
}

/// One interval's drained counters — the whole input to one periodic log line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StatsWindow {
    elapsed: Duration,
    pub(super) prompt_tokens: u64,
    gen_tokens: u64,
    pub(super) completed: u64,
    pub(super) failed: u64,
    pub(super) cancelled: u64,
    active: u64,
    queued: u64,
    /// Slot permits held across every hosted model — KV slot occupancy.
    busy_slots: u64,
    /// Slot permits in existence across every hosted model (the sum of `--parallel N`).
    total_slots: u64,
}

impl StatsWindow {
    /// Was there anything to report? An interval in which the server did nothing at all emits NO
    /// line — the periodic report is activity-only, deliberately not a heartbeat, so an idle server
    /// leaves a clean log. A request that is mid-generation counts as activity (`active > 0`) even
    /// when it has produced no token yet, so a long single request still reports every interval it
    /// spans.
    fn has_activity(&self) -> bool {
        self.prompt_tokens > 0
            || self.gen_tokens > 0
            || self.completed > 0
            || self.active > 0
            || self.queued > 0
    }

    /// Prompt tokens ingested per WALL second of the interval.
    ///
    /// This is the server's aggregate ingest throughput, NOT one model's prefill speed: the
    /// denominator is the interval, including the time the server spent decoding or idle. The
    /// per-request completion line carries the other number (that request's `prompt_tokens / TTFT`),
    /// and the two are supposed to differ — one answers "how much is this box doing", the other
    /// "how fast is this model".
    fn prefill_tps(&self) -> f64 {
        per_second(self.prompt_tokens, self.elapsed)
    }

    /// Tokens generated per WALL second of the interval — aggregate across every in-flight request.
    /// Same scope note as [`Self::prefill_tps`].
    fn decode_tps(&self) -> f64 {
        per_second(self.gen_tokens, self.elapsed)
    }
}

/// `n` per second over `d`. A zero (or absurdly small) window yields 0.0 rather than an infinity —
/// a log line reading `inf` is worse than one reading 0.
fn per_second(n: u64, d: Duration) -> f64 {
    let secs = d.as_secs_f64();
    if secs > 0.0 { n as f64 / secs } else { 0.0 }
}

/// RAII gauge for [`ServeStats::queued`]: a request waiting for a preparation or a slot permit.
/// Dropped the moment the permit is acquired (or the acquire ends on shutdown, deadline expiry, or
/// disconnect).
///
/// A guard rather than a matching `fetch_sub` because there are several ways out of the wait — got
/// the permit, the semaphore closed, the request deadline expired, or the task was dropped — and a
/// gauge that leaks on any of them reads as a permanently-queued request forever after.
pub struct QueuedGuard {
    stats: Arc<ServeStats>,
    model_stats: Option<Arc<ServeStats>>,
}

impl QueuedGuard {
    #[cfg(test)]
    pub(super) fn new(stats: Arc<ServeStats>) -> Self {
        stats.queued.fetch_add(1, Ordering::Relaxed);
        Self {
            stats,
            model_stats: None,
        }
    }

    pub(super) fn for_count(count: &RequestCount) -> Self {
        count.stats.queued.fetch_add(1, Ordering::Relaxed);
        if let Some(m) = &count.model_stats {
            m.queued.fetch_add(1, Ordering::Relaxed);
        }
        Self {
            stats: count.stats.clone(),
            model_stats: count.model_stats.clone(),
        }
    }
}

impl Drop for QueuedGuard {
    fn drop(&mut self) {
        self.stats.queued.fetch_sub(1, Ordering::Relaxed);
        if let Some(m) = &self.model_stats {
            m.queued.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// RAII gauge for [`ServeStats::active`]: a request holding a slot permit and generating. Moved
/// INTO the blocking task alongside the permit, so it is released on exactly the same events the
/// permit is — including an unwinding panic inside the decode closure.
pub struct ActiveGuard {
    stats: Arc<ServeStats>,
    model_stats: Option<Arc<ServeStats>>,
}

impl ActiveGuard {
    #[cfg(test)]
    pub(super) fn new(stats: Arc<ServeStats>) -> Self {
        stats.active.fetch_add(1, Ordering::Relaxed);
        Self {
            stats,
            model_stats: None,
        }
    }

    pub(super) fn for_count(count: &RequestCount) -> Self {
        count.stats.active.fetch_add(1, Ordering::Relaxed);
        if let Some(m) = &count.model_stats {
            m.active.fetch_add(1, Ordering::Relaxed);
        }
        Self {
            stats: count.stats.clone(),
            model_stats: count.model_stats.clone(),
        }
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.stats.active.fetch_sub(1, Ordering::Relaxed);
        if let Some(m) = &self.model_stats {
            m.active.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// The per-request tally kept INSIDE the generation, as plain locals in the blocking task. It is
/// folded into [`ServeStats`] once, at completion — the request's own timing needs no sharing, and
/// making it shared would put a second atomic (or worse) on the decode path for nothing.
#[derive(Debug)]
pub struct ReqTally {
    started: Instant,
    /// When the FIRST delta arrived, which ends the prefill where the generator does not say
    /// when its first token came. `None` means no delta did.
    first_delta: Option<Instant>,
    /// Text deltas seen (content + reasoning). Reconciled against the real token count at the end.
    deltas: u64,
    /// The [`ServeStats`] window `deltas_in_window` is counted against.
    window: u64,
    /// Deltas this request has contributed to `window` — i.e. how much of the still-open interval
    /// is this request's, and therefore the most a completion correction may retract from it.
    deltas_in_window: u64,
    /// Same window tracking against the routed model's [`ServeStats`].
    model_window: u64,
    model_deltas_in_window: u64,
}

impl ReqTally {
    pub(super) fn new() -> Self {
        Self {
            started: Instant::now(),
            first_delta: None,
            deltas: 0,
            window: 0,
            deltas_in_window: 0,
            model_window: 0,
            model_deltas_in_window: 0,
        }
    }

    /// Note the first delta, of any kind, so that a reply of tool calls only has one too.
    pub(super) fn mark_first_delta(&mut self) {
        if self.first_delta.is_none() {
            self.first_delta = Some(Instant::now());
        }
    }

    fn bump_window(stats: &ServeStats, window: &mut u64, deltas_in_window: &mut u64) {
        let w = stats.window();
        if w != *window {
            *window = w;
            *deltas_in_window = 0;
        }
        *deltas_in_window += 1;
        stats.bump_gen(1);
    }

    /// Called from the generator's `on_delta` callback for a TEXT delta. A few increments, one
    /// relaxed atomic load and one relaxed atomic add — no lock, no allocation, nothing that can
    /// block the decode loop.
    ///
    /// The load is what keeps `deltas_in_window` honest across a drain: a reporter tick between two
    /// deltas moves the window, and this request's share of the new one restarts at zero. The load
    /// and the add are not atomic together, so a drain landing exactly between them can misplace a
    /// single token; that is one token on an interval line, and closing it would mean a lock on the
    /// decode path, which is the one thing this whole structure exists to avoid.
    pub(super) fn on_text_delta(&mut self, stats: &ServeStats) {
        self.mark_first_delta();
        Self::bump_window(stats, &mut self.window, &mut self.deltas_in_window);
        self.deltas += 1;
    }

    /// Like [`Self::on_text_delta`], updating both the server-wide and per-model counters.
    pub(super) fn on_text_delta_for(&mut self, count: &RequestCount) {
        self.on_text_delta(&count.stats);
        if let Some(model_stats) = &count.model_stats {
            Self::bump_window(
                model_stats,
                &mut self.model_window,
                &mut self.model_deltas_in_window,
            );
        }
    }

    /// Close the tally out against the generator's authoritative counts.
    pub(super) fn finish(&self, outcome: ChatOutcome, finish: Finish) -> ReqRecord {
        let total = self.started.elapsed();
        // TTFT is the prefill boundary: the first generated token, or, from a generator that does
        // not say when that was, the first delta. With neither (an empty completion) the whole
        // request counts as prefill and decode time is zero.
        let first = outcome.first_token.map(FirstToken::at).or(self.first_delta);
        let prefill = first.map_or(total, |t| t.saturating_duration_since(self.started));
        ReqRecord {
            // The tokens this request actually PREFILLED: what its prefill time was spent on, and
            // what the throughput counters have always summed. A cached prefix cost nothing.
            prompt_tokens: outcome.prompt_tokens.saturating_sub(outcome.cached_tokens),
            cached_prompt_tokens: outcome.cached_tokens,
            gen_tokens: outcome.completion_tokens,
            deltas: self.deltas,
            window: self.window,
            deltas_in_window: self.deltas_in_window,
            model_window: self.model_window,
            model_deltas_in_window: self.model_deltas_in_window,
            prefill,
            decode: total.saturating_sub(prefill),
            total,
            timed: match outcome.first_token {
                Some(FirstToken::Alone(_)) => true,
                Some(FirstToken::InBlock(_)) => false,
                None => self.deltas > 0,
            },
            finish,
        }
    }
}

/// One finished request, as the completion log line and [`ServeStats::fold_completion`] see it.
#[derive(Debug, Clone, Copy)]
pub struct ReqRecord {
    pub(super) prompt_tokens: u32,
    pub(super) cached_prompt_tokens: u32,
    pub(super) gen_tokens: u32,
    deltas: u64,
    /// The stats window this request's last deltas landed in — see [`ServeStats::fold_completion`].
    window: u64,
    /// How many of `deltas` were counted into `window`.
    deltas_in_window: u64,
    model_window: u64,
    model_deltas_in_window: u64,
    /// Time to the first token, or, where the generator does not say when that was, the first
    /// delta: the prefill.
    pub(super) prefill: Duration,
    /// From the end of `prefill` to the end: the decode.
    pub(super) decode: Duration,
    pub(super) total: Duration,
    /// Whether `decode` is the decode's time. It is not for tokens that came a block at a time,
    /// nor from a generator that does not say when its first one came and sends no text.
    timed: bool,
    finish: Finish,
}

impl ReqRecord {
    /// THIS request's prefill speed: prompt tokens over its `prefill` time. A per-request
    /// number, unlike [`StatsWindow::prefill_tps`].
    fn prefill_tps(&self) -> f64 {
        per_second(u64::from(self.prompt_tokens), self.prefill)
    }

    /// THIS request's decode speed: generated tokens over the time after the first one. 0 where
    /// that time is not known.
    fn decode_tps(&self) -> f64 {
        if !self.timed {
            return 0.0;
        }
        per_second(u64::from(self.gen_tokens), self.decode)
    }
}

/// Emit one request's completion line at INFO. The counterpart to the arrival line
/// ([`log_request_start`]), joined to it by `req`.
pub fn log_request_done(req_id: u64, model: &str, stream: bool, rec: &ReqRecord) {
    tracing::info!(
        req = req_id,
        model,
        stream,
        prompt_tokens = rec.prompt_tokens,
        gen_tokens = rec.gen_tokens,
        prefill_tps = format_args!("{:.1}", rec.prefill_tps()),
        decode_tps = format_args!("{:.1}", rec.decode_tps()),
        total_ms = format_args!("{:.0}", rec.total.as_secs_f64() * 1000.0),
        finish = rec.finish.as_str(),
        "request done"
    );
}

/// One request's arrival, as its start line reports it.
pub struct RequestStart<'a> {
    /// The route that generates, which the log line names.
    pub(super) route: &'a str,
    pub(super) model: &'a str,
    pub(super) messages: usize,
    pub(super) prompt_chars: usize,
    pub(super) prompt_tokens: Option<u32>,
    pub(super) max_tokens: Option<u32>,
    pub(super) stream: bool,
}

/// Emit one request's arrival line at INFO.
///
/// `prompt_tokens` is the rendered prompt's real count from [`ChatGenerator::prepare`], and
/// absent for a generator that cannot count before generating — `prompt_chars`, the size of the
/// messages, is the proxy that is always there. The completion line carries the count
/// [`ChatOutcome`] reports either way.
///
/// **No prompt text, ever.** Counts only. Putting user prompt text into an operator's logs is a
/// privacy decision that has been made in the negative — do not add a preview here, not even
/// truncated, not even behind a flag.
pub fn log_request_start(req_id: u64, start: RequestStart<'_>) {
    let RequestStart {
        route,
        model,
        messages,
        prompt_chars,
        prompt_tokens,
        max_tokens,
        stream,
    } = start;
    tracing::info!(
        req = req_id,
        route,
        model,
        messages,
        prompt_chars,
        // Left off the line, rather than printed as a placeholder, when the generator cannot count.
        prompt_tokens,
        max_tokens = ?max_tokens,
        stream,
        "request start"
    );
}

/// The configured period for the periodic throughput line, or `None` when it is switched OFF.
///
/// `serve.stats_interval_secs` (`INFR_SERVE_STATS_SECS`), where `0` means "no periodic line" —
/// the same "0 disables" grammar as [`request_timeout`], and for the same reason: an operator
/// piping this server's logs somewhere expensive needs a way to say no from the environment, over
/// a config file that said yes.
pub fn stats_interval(cfg: &Config) -> Option<Duration> {
    let secs = cfg.serve.stats_interval_secs;
    (secs > 0).then(|| Duration::from_secs(secs))
}

/// The periodic throughput reporter: drain the interval counters every `period` and, IF anything
/// happened, log one line.
///
/// **Shutdown.** It polls the same process-wide latch [`shutdown_latched`] does, at the same
/// granularity, so a Ctrl-C ends it at the next poll rather than up to a full period later — and it
/// is a plain tokio task, which cannot hold the process open by itself: when `serve_state` returns
/// the runtime drops and the task goes with it. It emits one FINAL drain on the way out so the
/// tokens generated in the last partial interval are not silently dropped.
pub async fn stats_reporter(state: AppState, period: Duration) {
    const POLL: Duration = Duration::from_millis(50);
    let mut last = Instant::now();
    loop {
        tokio::time::sleep(POLL).await;
        let shutting_down = infr_core::shutdown::shutdown_requested();
        if !shutting_down && last.elapsed() < period {
            continue;
        }
        let mut window = state.stats.drain(last.elapsed());
        (window.busy_slots, window.total_slots) = state.slot_occupancy();
        last = Instant::now();
        if window.has_activity() {
            tracing::info!(
                interval_s = format_args!("{:.1}", window.elapsed.as_secs_f64()),
                prefill_tps = format_args!("{:.1}", window.prefill_tps()),
                decode_tps = format_args!("{:.1}", window.decode_tps()),
                gen_tokens = window.gen_tokens,
                prompt_tokens = window.prompt_tokens,
                completed = window.completed,
                failed = window.failed,
                cancelled = window.cancelled,
                active = window.active,
                queued = window.queued,
                kv_slots = format_args!("{}/{}", window.busy_slots, window.total_slots),
                "serve stats"
            );
        }
        if shutting_down {
            return;
        }
    }
}

#[cfg(test)]
#[path = "stats_tests.rs"]
mod tests;
