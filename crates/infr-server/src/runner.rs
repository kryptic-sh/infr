//! Admission and the generation runners both routes share: preparation, slot queueing,
//! deadlines, hang-ups and the streamed reply's end.

use super::*;

/// Deadline coordination state for one generation: starts at `DEADLINE_RUNNING`, then transitions
/// once to either `DEADLINE_FINISHED` (when the job completes first) or `DEADLINE_HIT` (when the
/// deadline fires first). Whichever `compare_exchange` wins decides the finish reason, so a reply
/// that already completed before a racing timer cannot be relabelled `Finish::Length`.
const DEADLINE_RUNNING: u8 = 0;
const DEADLINE_FINISHED: u8 = 1;
const DEADLINE_HIT: u8 = 2;

/// An armed wall-clock deadline for one request: when it expires and the configured duration (kept
/// for log lines). Armed at request admission so preparation, slot queueing and generation share
/// one budget.
#[derive(Clone, Copy)]
pub struct RequestDeadline {
    at: tokio::time::Instant,
    total: Duration,
}

impl RequestDeadline {
    pub(super) fn arm(total: Duration) -> Option<Self> {
        tokio::time::Instant::now()
            .checked_add(total)
            .map(|at| Self { at, total })
    }

    fn expired(self) -> bool {
        tokio::time::Instant::now() >= self.at
    }
}

/// Everything about one in-flight request that is not its messages: identity (the log's `req` and
/// the wire's `chatcmpl-…`), the reply framing, the deadline policy, and the shared counters.
///
/// It exists so that [`streaming`](crate::chat::streaming) and
/// [`non_streaming`](crate::chat::non_streaming) take these by name: as positional arguments, one
/// `String` in the wrong slot is a bug the compiler cannot see.
#[derive(Clone)]
pub struct ReqCtx {
    /// Log-only, monotonic. See [`next_req_id`].
    pub(super) id: u64,
    /// The client-facing completion id (`chatcmpl-…`).
    pub(super) cid: String,
    /// The model that ACTUALLY answered, echoed on the wire.
    pub(super) model_id: String,
    pub(super) created: i64,
    pub(super) deadline: Option<RequestDeadline>,
    /// How long a stream may go quiet before a keep-alive comment; `None` sends none.
    pub(super) keep_alive: Option<Duration>,
    pub(super) stream: bool,
    /// `stream_options.include_usage`: end the stream with a `usage` chunk.
    pub(super) include_usage: bool,
    pub(super) stats: Arc<ServeStats>,
    /// Idle-exit lease for this request's generation. `None` when `serve.idle_exit_secs` is 0.
    /// Moved into the blocking task: a client hang-up drops the handler, and the task's clone is
    /// what keeps that work from counting as idle.
    pub(super) activity: Option<crate::idle::Guard>,
}

/// Run `f` — a request's preparation: template render, tokenization, prompt count — on a blocking
/// thread, admitted by the model's preparation bound ([`ModelEntry::prepares`]). Every route that
/// readies a request before it queues goes through here, so they share one bound. A failure is
/// already the response, counted and logged.
pub async fn prepare_bounded<T: Send + 'static>(
    entry: &ModelEntry,
    ctx: &ReqCtx,
    f: impl FnOnce() -> T + Send + 'static,
) -> Result<T, Box<Response>> {
    // Hold the idle lease across the blocking preparation (tokenization, template render) so a
    // slow client prompt does not read as idle while that work runs.
    let activity = ctx.activity.clone();
    // A client that hangs up while waiting here drops this future, and its place in the queue
    // with it; the permit is held for exactly the preparation.
    let acquired = match ctx.deadline {
        None => entry.prepares.clone().acquire_owned().await,
        Some(dl) => {
            if dl.expired() {
                return Err(queue_timeout(ctx, dl, "waiting to prepare"));
            }
            match tokio::time::timeout_at(dl.at, entry.prepares.clone().acquire_owned()).await {
                Ok(acquired) => acquired,
                Err(_elapsed) => return Err(queue_timeout(ctx, dl, "waiting to prepare")),
            }
        }
    };
    let Ok(permit) = acquired else {
        ctx.stats.fold_failure();
        return Err(Box::new(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server shutting down".into(),
        )));
    };
    tokio::task::spawn_blocking(move || {
        let _activity = activity;
        let _permit = permit;
        f()
    })
    .await
    .map_err(|e| {
        ctx.stats.fold_failure();
        tracing::warn!(req = ctx.id, error = %e, "request preparation failed");
        Box::new(json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
    })
}

/// A generation slot held on one model: its permit and the `active` gauge, released together.
///
/// MOVED into the blocking task and dropped when it ends: a slot is held for exactly the
/// generation, the next queued request is admitted the moment it frees, and the gauge — released
/// on the same events, an unwinding panic included — can never disagree with it.
struct Slot {
    _permit: tokio::sync::OwnedSemaphorePermit,
    _active: ActiveGuard,
}

/// Record and answer a request whose wall-clock deadline expired while queued before generation.
fn queue_timeout(ctx: &ReqCtx, dl: RequestDeadline, stage: &str) -> Box<Response> {
    ctx.stats.fold_failure();
    tracing::warn!(
        req = ctx.id,
        timeout_s = dl.total.as_secs(),
        "request deadline hit while {stage}"
    );
    Box::new(json_error(
        StatusCode::GATEWAY_TIMEOUT,
        format!("request deadline exceeded while {stage}"),
    ))
}

/// Wait for a free slot ON THIS MODEL. With `--parallel N`, the (N+1)'th concurrent request to
/// this model queues HERE — in the async runtime, holding no thread — and is admitted FIFO as soon
/// as one of that model's generations finishes. A different model's slots are independent. The
/// guard is what the periodic line's `queued` counts; it drops however the wait ends.
async fn acquire_slot(entry: &ModelEntry, ctx: &ReqCtx) -> Result<Slot, Box<Response>> {
    let stats = &ctx.stats;
    let queued = QueuedGuard::new(stats.clone());
    let acquired = match ctx.deadline {
        None => entry.slots.clone().acquire_owned().await,
        Some(dl) => {
            if dl.expired() {
                return Err(queue_timeout(ctx, dl, "waiting for a slot"));
            }
            match tokio::time::timeout_at(dl.at, entry.slots.clone().acquire_owned()).await {
                Ok(acquired) => acquired,
                Err(_elapsed) => return Err(queue_timeout(ctx, dl, "waiting for a slot")),
            }
        }
    };
    let Ok(permit) = acquired else {
        stats.fold_failure();
        tracing::warn!(req = ctx.id, "rejected — server shutting down");
        return Err(Box::new(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server shutting down".into(),
        )));
    };
    drop(queued);
    Ok(Slot {
        _permit: permit,
        _active: ActiveGuard::new(stats.clone()),
    })
}

/// The non-streaming generation both routes share: wait for a slot, run `job` on a blocking thread
/// holding it with the routed engine and the request's abort latch, and wait for it under the
/// deadline. Returns what `job` produced and whether the deadline cut it short. A failure is
/// already the response, counted and logged; `input` is the request field an over-long prompt's
/// error names.
pub async fn run_unary<T: Send + 'static>(
    entry: &ModelEntry,
    ctx: &ReqCtx,
    input: &'static str,
    job: impl FnOnce(&dyn ChatGenerator, &Arc<AtomicBool>) -> anyhow::Result<T> + Send + 'static,
) -> Result<(T, bool), Box<Response>> {
    let req_id = ctx.id;
    let slot = acquire_slot(entry, ctx).await?;
    let engine_arc = entry.engine.clone();

    // Per-request abort latch. It lives OUT here, not inside the closure, so the deadline below can
    // reach it: the generator polls it in its decode loop, and that poll is the only way to stop a
    // `spawn_blocking` task early.
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_blk = cancel.clone();
    // A client that hangs up is noticed by hyper, which DROPS the handler future — and with it
    // this guard, which latches the abort so the generation stops and frees its slot instead of
    // running to `max_tokens` for nobody. On a normal return it latches a generation that has
    // already ended, which nothing reads.
    let _hangup = CancelOnDrop(cancel.clone());

    let deadline_state = Arc::new(AtomicU8::new(DEADLINE_RUNNING));
    let deadline_state_blk = deadline_state.clone();
    let activity = ctx.activity.clone();

    let mut handle = tokio::task::spawn_blocking(move || -> anyhow::Result<T> {
        let _activity = activity;
        let _slot = slot;
        let Some(engine) = engine_arc else {
            anyhow::bail!("no engine loaded");
        };
        let out = job(&*engine, &cancel_blk);
        // Claim completion before returning so a deadline that fires while the join handle wakes
        // up cannot relabel a finished reply as `Finish::Length`.
        let _ = deadline_state_blk.compare_exchange(
            DEADLINE_RUNNING,
            DEADLINE_FINISHED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        out
    });

    // The deadline, and the ONE thing about it that is easy to get wrong.
    //
    // `tokio::time::timeout(d, handle).await` returning `Err` and being propagated to the client is
    // NOT a fix: the blocking task is not cancellable, so it would keep decoding, keep holding its
    // `OwnedSemaphorePermit`, and the `--parallel` slot — the entire reason for having a deadline —
    // would stay occupied while we reported failure. So the timeout is used only to WAKE US: on
    // expiry we latch the abort flag the generator polls and then go back to awaiting the SAME
    // join. The task ends at its next token boundary, the permit drops, and we still have every
    // delta it produced before then, which is what the client gets.
    //
    // No watchdog TASK on this path (unlike [`run_streamed`]): the handler is already awaiting the
    // join, so the timer can live inside its own future. Nothing to spawn means nothing to tear
    // down — the `Timeout` future is dropped by the `.await` that resolves it, whichever way it
    // went, and a request that finishes long before its deadline leaves nothing behind.
    let joined = match ctx.deadline {
        None => handle.await,
        Some(dl) => match tokio::time::timeout_at(dl.at, &mut handle).await {
            Ok(joined) => joined,
            Err(_elapsed) => {
                if deadline_state
                    .compare_exchange(
                        DEADLINE_RUNNING,
                        DEADLINE_HIT,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    cancel.store(true, Ordering::Relaxed);
                    tracing::warn!(
                        req = req_id,
                        timeout_s = dl.total.as_secs(),
                        "request deadline hit — returning the partial completion"
                    );
                }
                handle.await
            }
        },
    };
    let deadline_hit = deadline_state.load(Ordering::Acquire) == DEADLINE_HIT;
    match joined.map_err(anyhow::Error::from).and_then(|r| r) {
        Ok(out) => Ok((out, deadline_hit)),
        Err(e) => {
            ctx.stats.fold_failure();
            tracing::warn!(req = req_id, error = %format_args!("{e:#}"), "request failed");
            Err(Box::new(error_response(&e, input)))
        }
    }
}

/// One streamed generation's end of the SSE channel, handed by [`run_streamed`] to the route's job
/// on its blocking thread.
pub struct StreamJob {
    tx: tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    /// The request's abort latch, which the generator polls.
    pub(super) cancel: Arc<AtomicBool>,
    /// Three-state deadline latch (`DEADLINE_RUNNING` / `DEADLINE_FINISHED` / `DEADLINE_HIT`).
    /// Separate from `cancel` because `cancel` is ALSO latched by a client disconnect, and the
    /// finish chunk must not report a timeout as a hangup or vice versa.
    deadline_state: Arc<AtomicU8>,
    /// Closes the stream exactly once, however the job ends — see [`DoneGuard`].
    pub(super) done: DoneGuard,
    /// The routed model's generator; `None` on a headless state.
    pub(super) engine: Option<Arc<dyn ChatGenerator>>,
}

impl StreamJob {
    /// Send one frame. A failed send means the receiver (the client's stream) is gone: latch the
    /// abort so the decode loop stops at its next poll and returns the slot.
    pub(super) fn send(&self, ev: Event) {
        if self.tx.send(Ok(ev)).is_err() {
            self.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// The finish reason to report for a generation that ended with `finish`. Claims
    /// `DEADLINE_FINISHED` if the watchdog has not already fired, so a late watchdog cannot
    /// relabel a finished reply as `Finish::Length`. When the watchdog already transitioned the
    /// state to `DEADLINE_HIT`, the generator saw only an abort and reported `Stop`, so we relabel
    /// it "length" — the budget ran out, the model did not finish.
    pub(super) fn finish(&self, finish: Finish) -> Finish {
        match self.deadline_state.compare_exchange(
            DEADLINE_RUNNING,
            DEADLINE_FINISHED,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Err(DEADLINE_HIT) => Finish::Length,
            Ok(_) | Err(_) => finish,
        }
    }

    /// Report a failed generation as the stream's terminal frame. A mid-stream failure is NOT a
    /// clean `stop` — the error frame lets the client tell this apart from success (matching the
    /// non-streaming 500). `[DONE]` still follows, via `DoneGuard`. A request's own fault carries
    /// the same typed error the non-streaming path answers with a 400, so a client can tell it from
    /// a crash; `input` is the field an over-long prompt's error names.
    pub(super) fn fail(&mut self, e: &anyhow::Error, input: &'static str) {
        let body = request_error_body(e, input)
            .unwrap_or_else(|| error_body(&e.to_string(), "server_error"));
        self.done.fail_with(body, &format!("{e:#}"));
    }
}

/// The streaming generation both routes share: wait for a slot, then hand `job` a [`StreamJob`]
/// on a blocking thread holding it, and answer with the SSE stream the job writes into.
pub async fn run_streamed(
    entry: &ModelEntry,
    ctx: &ReqCtx,
    job: impl FnOnce(StreamJob) + Send + 'static,
) -> Response {
    // UNBOUNDED on purpose. The generator's `on_delta` callback is invoked from inside the decode
    // loop — which, under `--parallel N`, is holding the GPU baton. A bounded channel would make a
    // slow (or stalled) SSE client apply backpressure straight into that callback, so ONE
    // non-draining client would block the GPU step it is inside of and stall every OTHER sequence
    // behind it: head-of-line blocking. Decoupling the socket from the decode loop keeps the shared
    // loop unblocked.
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();

    // Same per-model admission gate as the non-streaming path. Taken BEFORE the SSE response is
    // returned, so a queued client simply waits for its first byte rather than being handed an
    // open-but-silent stream.
    let slot = match acquire_slot(entry, ctx).await {
        Ok(slot) => slot,
        Err(resp) => return *resp,
    };

    // Per-request abort latch: set when the client disconnects and polled by the generator's decode
    // loop so it stops promptly and frees the GPU slot instead of running to `max_tokens` into a
    // dead socket. A failed send ([`StreamJob::send`]) notices the hang-up only at the next delta;
    // [`cancel_on_hangup`] notices it as it happens — during a long prefill, or while the stop
    // matcher holds output back, no delta is being sent at all.
    let cancel = Arc::new(AtomicBool::new(false));
    let hangup_done = cancel_on_hangup(&tx, cancel.clone());

    // Wall-clock deadline. Unlike the non-streaming path, nothing here awaits the generation's join
    // — the SSE response is returned as soon as the stream exists — so the timer needs its own
    // task, and that task needs an off switch. [`arm_deadline_at`] hands back a sender whose DROP
    // is that switch; it is moved into the blocking closure below, so the watchdog dies with the
    // generation (normally or by panic) instead of accumulating one sleeper per request.
    let deadline_state = Arc::new(AtomicU8::new(DEADLINE_RUNNING));
    let done_tx = ctx
        .deadline
        .map(|dl| arm_deadline_at(dl.at, dl.total, cancel.clone(), deadline_state.clone()));

    let engine = entry.engine.clone();
    let (req_id, stats) = (ctx.id, ctx.stats.clone());
    let activity = ctx.activity.clone();
    tokio::task::spawn_blocking(move || {
        // Held for exactly this generation; freed for the next queued request on return. The
        // `active` gauge is released by the same return (or unwind). The idle lease is the same
        // shape: it outlives a client hang-up, which drops the handler but not this task.
        let _activity = activity;
        let _slot = slot;
        // Disarms the deadline watchdog when this task ends — see [`arm_deadline_at`]. `None` when
        // no deadline was configured, in which case there is no watchdog to disarm.
        let _done_tx = done_tx;
        // Likewise ends the hang-up watcher, whose sender clone would otherwise hold the stream
        // open.
        let _hangup_done = hangup_done;
        // The job owns the `DoneGuard`, which closes the stream exactly once however the job ends.
        // It emits `[DONE]` always, and — unless `settled()` says a terminal frame already went
        // out — reports the generation as a failure. Both matter on an unwinding panic, which
        // skips the job's own error handling.
        let done = DoneGuard {
            tx: tx.clone(),
            req_id,
            stats,
            settled: false,
        };
        job(StreamJob {
            tx,
            cancel,
            deadline_state,
            done,
            engine,
        });
    });

    // Bridge the mpsc receiver to an async Stream for axum's Sse.
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });

    let sse = Sse::new(stream);
    match ctx.keep_alive {
        Some(d) => sse.keep_alive(KeepAlive::new().interval(d)).into_response(),
        None => sse.into_response(),
    }
}

// ---------------------------------------------------------------------------
// The stream's end, deadlines and hang-ups
// ---------------------------------------------------------------------------

/// Closes the SSE stream exactly once when it drops, from the normal end of the generation OR from
/// an unwinding panic inside the decode closure.
///
/// Its jobs:
///
/// 1. `[DONE]` is ALWAYS the final frame. A strict SSE client blocks until it sees the sentinel, so
///    a swallowed panic must never leave it unsent.
/// 2. A generation that never reached its terminal frame is reported AS A FAILURE — error frame,
///    `fold_failure`, and a `warn!` carrying the `req` id.
///
/// The streaming path discards its `spawn_blocking` join handle, so a panic in
/// `ChatGenerator::chat` unwinds past the `match res` and the `Err` arm never runs. Without the
/// guard owning the failure path, the wire would show the role chunk and then `[DONE]` with no
/// error frame and no terminal `finish_reason`, indistinguishable from a short success, and the
/// throughput line would count neither a failure nor a completion.
///
/// [`Self::settled`] is what separates the two cases. Every path that produces its own terminal
/// frame calls it; anything that unwinds or returns early does not, and the guard speaks for it.
/// A flag rather than `std::thread::panicking()` because an early `return` is not a panic and still
/// leaves the stream unterminated.
pub struct DoneGuard {
    tx: tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    /// The request id, so the failure this guard reports joins its `request start` line.
    req_id: u64,
    stats: Arc<ServeStats>,
    /// Set by [`Self::settled`] once a terminal frame is out and the tallies are folded.
    settled: bool,
}

impl DoneGuard {
    /// The generation reached a terminal frame and folded its own tallies — the guard should send
    /// nothing but `[DONE]`.
    pub(super) fn settled(&mut self) {
        self.settled = true;
    }

    /// Report this request as failed, exactly once: terminal error frame, `fold_failure`, `warn!`.
    ///
    /// The ONE place a streaming failure is recorded, so the wire frame, the statistic and the log
    /// line cannot drift apart or be emitted twice. Called explicitly by the paths that know why
    /// they failed, and by [`Drop`] for the paths that never got the chance.
    pub(super) fn fail(&mut self, msg: &str) {
        self.fail_with(error_body(msg, "server_error"), msg);
    }

    /// [`Self::fail`] with the frame's body given apart from `msg`, which is what the log line
    /// says.
    fn fail_with(&mut self, body: serde_json::Value, msg: &str) {
        if self.settled {
            return;
        }
        self.settled = true;
        // A failed send just means the client is already gone; the accounting still has to be
        // right, so the fold and the log are NOT conditional on it.
        let _ = self.tx.send(Ok(sse_error_event(&body)));
        self.stats.fold_failure();
        tracing::warn!(req = self.req_id, error = msg, "request failed");
    }
}

impl Drop for DoneGuard {
    fn drop(&mut self) {
        self.fail("internal error: generation ended without a terminal frame");
        let _ = self.tx.send(Ok(Event::default().data("[DONE]")));
    }
}

/// Arm a wall-clock deadline over a generation that OUTLIVES the handler — i.e. the streaming path,
/// where the SSE response is returned immediately and the `spawn_blocking` task keeps producing
/// into a channel with nobody awaiting its join.
///
/// **It sets the generator's abort latch; it does not cancel anything.** `spawn_blocking` tasks are
/// NOT cancellable: `tokio::time::timeout` around a `JoinHandle` only stops the caller waiting —
/// the blocking thread runs on, still holding its `OwnedSemaphorePermit`, so the slot the deadline
/// exists to reclaim is exactly the thing that is not reclaimed. Latching `cancel` instead drives
/// the mechanism the decode loop already polls (see [`ChatGenerator::chat`]): the generator stops at
/// its next token boundary, returns normally, and the permit drops on the way out.
///
/// `state` is a SECOND latch rather than a re-read of `cancel`, because `cancel` is also latched by
/// a client disconnect — the finish reason must say "the budget ran out", not "the socket died". It
/// transitions from `DEADLINE_RUNNING` to `DEADLINE_HIT` via `compare_exchange` BEFORE `cancel` is
/// stored, so a decode loop that observes the abort and returns instantly still finds the label
/// set, while a job that already claimed `DEADLINE_FINISHED` cannot be relabelled by a late timer.
///
/// **Teardown.** The returned [`oneshot::Sender`](tokio::sync::oneshot::Sender) is the "generation
/// finished" signal: move it into the blocking task and let it DROP there. A dropped sender
/// resolves the receiver (with `Err`), the `select!` takes that arm, and the watchdog task ends —
/// so a server that has served a million requests holds zero sleeping tasks. Drop is the right
/// trigger rather than an explicit `send`: it also fires while UNWINDING from a panic inside the
/// decode closure, which an explicit send at the end of the happy path would skip, leaking one task
/// per panicking request. (`JoinHandle::abort` would work too, but the handler would then have to
/// own and remember to abort a handle across two exit paths; a value whose destructor IS the signal
/// cannot be forgotten.)
fn arm_deadline_at(
    at: tokio::time::Instant,
    total: Duration,
    cancel: Arc<AtomicBool>,
    state: Arc<AtomicU8>,
) -> tokio::sync::oneshot::Sender<()> {
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        tokio::select! {
            _ = tokio::time::sleep_until(at) => {
                if state
                    .compare_exchange(
                        DEADLINE_RUNNING,
                        DEADLINE_HIT,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    cancel.store(true, Ordering::Relaxed);
                    tracing::warn!(timeout_s = total.as_secs(), "request deadline hit — aborting generation");
                }
            }
            _ = done_rx => {}
        }
    });
    done_tx
}

#[cfg(test)]
fn arm_deadline(
    d: Duration,
    cancel: Arc<AtomicBool>,
    state: Arc<AtomicU8>,
) -> tokio::sync::oneshot::Sender<()> {
    arm_deadline_at(tokio::time::Instant::now() + d, d, cancel, state)
}

/// Latch `cancel` the moment the streaming client hangs up, i.e. when the SSE receiver `tx` feeds
/// is dropped — not at the next delta, which may be a whole prefill away.
///
/// Same teardown shape as [`arm_deadline_at`]: the returned sender is the "generation finished"
/// signal, moved into the blocking task and dropped there (also on unwind). The watcher holds a
/// clone of `tx`, and the SSE stream only ends once every sender is gone, so it MUST end with the
/// generation or a finished stream would never close.
fn cancel_on_hangup(
    tx: &tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    cancel: Arc<AtomicBool>,
) -> tokio::sync::oneshot::Sender<()> {
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    let tx = tx.clone();
    tokio::spawn(async move {
        tokio::select! {
            _ = tx.closed() => cancel.store(true, Ordering::Relaxed),
            _ = done_rx => {}
        }
    });
    done_tx
}

/// Latches its flag when dropped — the non-streaming handler's hang-up signal (see
/// [`non_streaming`](crate::chat::non_streaming)).
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
#[path = "runner_tests.rs"]
mod tests;
