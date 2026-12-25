//! The streamed generation: the job's end of the SSE channel, its wait for a slot, its hang-up
//! watch and its close.

use super::admission::{Slot, acquire_slot_and_engine};
use super::deadline::{DEADLINE_FINISHED, DEADLINE_HIT, DEADLINE_RUNNING, arm_deadline_at};
use super::*;

/// What a terminal failure looks like on the stream.
#[derive(Clone)]
pub enum Failed {
    Fn(fn(&Failure) -> Event),
    Dyn(Arc<dyn Fn(&Failure) -> Event + Send + Sync>),
}

impl Failed {
    fn build(&self, failure: &Failure) -> Event {
        match self {
            Self::Fn(f) => f(failure),
            Self::Dyn(f) => f(failure),
        }
    }
}

/// What fills a quiet stretch of a stream.
#[derive(Clone, Copy)]
pub enum Ping {
    /// An SSE comment line (`KeepAlive::default()`).
    Comment,
    /// A fixed SSE event (`KeepAlive::event(...)`).
    Static(fn() -> Event),
    /// Keep-alives are emitted by the route itself.
    Caller,
}

/// How a route words what the runner sends into its stream on its own.
#[derive(Clone)]
pub struct Wire {
    /// The terminal frame of a failed generation.
    pub(crate) failed: Failed,
    /// The frame after the last one, however the stream ended; `None` where the terminal frame
    /// is the last.
    pub(crate) end: Option<fn() -> Event>,
    /// What fills a quiet stretch.
    pub(crate) ping: Ping,
}

impl Wire {
    /// OpenAI's: an error frame, and `[DONE]` after every stream.
    pub const OPENAI: Self = Self {
        failed: Failed::Fn(openai_event),
        end: Some(|| Event::default().data("[DONE]")),
        ping: Ping::Comment,
    };

    /// A stream whose terminal failure is a static function and whose keep-alive is `ping`, with
    /// no `[DONE]`.
    pub const fn with_ping(failed: fn(&Failure) -> Event, ping: fn() -> Event) -> Self {
        Self {
            failed: Failed::Fn(failed),
            end: None,
            ping: Ping::Static(ping),
        }
    }

    /// A stream whose terminal failure and keep-alives are built per request, with no `[DONE]`.
    pub fn caller_keepalive(failed: Arc<dyn Fn(&Failure) -> Event + Send + Sync>) -> Self {
        Self {
            failed: Failed::Dyn(failed),
            end: None,
            ping: Ping::Caller,
        }
    }
}

/// One streamed generation's end of the SSE channel, handed by [`run_streamed`] or
/// [`run_streamed_early`] to the route's job on its blocking thread.
pub struct StreamJob {
    pub(super) tx: tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    /// The request's abort latch, which the generator polls.
    pub cancel: Arc<AtomicBool>,
    /// Three-state deadline latch (`DEADLINE_RUNNING` / `DEADLINE_FINISHED` / `DEADLINE_HIT`).
    /// Separate from `cancel` because `cancel` is ALSO latched by a client disconnect, and the
    /// finish chunk must not report a timeout as a hangup or vice versa.
    pub(super) deadline_state: Arc<AtomicU8>,
    /// Closes the stream exactly once, however the job ends — see [`DoneGuard`].
    pub done: DoneGuard,
    /// The routed model's generator; `None` on a headless state.
    pub engine: Option<Arc<dyn ChatGenerator>>,
}

impl StreamJob {
    /// Send one frame. A failed send means the receiver (the client's stream) is gone: latch the
    /// abort so the decode loop stops at its next poll and returns the slot.
    pub fn send(&self, ev: Event) {
        if self.tx.send(Ok(ev)).is_err() {
            self.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// The finish reason to report for a generation that ended with `finish`. Claims
    /// `DEADLINE_FINISHED` if the watchdog has not already fired, so a late watchdog cannot
    /// relabel a finished reply as `Finish::Length`. When the watchdog already transitioned the
    /// state to `DEADLINE_HIT`, the generator saw only an abort and reported `Stop`, so
    /// [`Finish::after_deadline`] relabels it "length" — the budget ran out, the model did not
    /// finish.
    pub fn finish(&self, finish: Finish) -> Finish {
        match self.deadline_state.compare_exchange(
            DEADLINE_RUNNING,
            DEADLINE_FINISHED,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Err(DEADLINE_HIT) => finish.after_deadline(),
            Ok(_) | Err(_) => finish,
        }
    }

    /// Count the reply that ended with `finish`, before its last frames go out: a client that
    /// has left by now never got its reply, and one that leaves after them did.
    pub fn settle(&self, ctx: &ReqCtx, tally: &ReqTally, outcome: ChatOutcome, finish: Finish) {
        if self.tx.is_closed() {
            ctx.count.cancelled();
        } else {
            ctx.settle(tally, outcome, finish);
        }
    }

    /// Report a failed generation as the stream's terminal frame. A mid-stream failure is NOT a
    /// clean `stop` — the error frame lets the client tell this apart from success (matching the
    /// non-streaming 500). The wire's end frame still follows, via `DoneGuard`. A request's own
    /// fault carries the same typed error the non-streaming path answers with a 400, so a client
    /// can tell it from a crash; `input` is the field an over-long prompt's error names.
    pub fn fail(&mut self, e: &anyhow::Error, input: &'static str) {
        let failure = Failure::from_error(e, input, self.done.count.req);
        self.done.fail_with(&failure, e);
    }
}

/// The streaming generation both routes share: wait for a slot, then hand `job` a [`StreamJob`]
/// on a blocking thread holding it, and answer with the SSE stream the job writes into, worded as
/// `wire` says.
pub async fn run_streamed(
    entry: &ModelEntry,
    ctx: &ReqCtx,
    wire: Wire,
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
    let (slot, engine) = match acquire_slot_and_engine(entry, ctx).await {
        Ok(pair) => pair,
        Err(failure) => return openai_response(&failure),
    };

    let response = sse_response(rx, ctx, &wire);
    let done = DoneGuard {
        tx,
        count: ctx.count.clone(),
        wire,
        settled: false,
    };
    start_job(ctx, slot, engine, done, job);
    response
}

/// [`run_streamed`] for a route that answers before it has a slot, so that a client that gives
/// up on a silent request does not while this one is queued. The stream opens with `first`, and
/// the wait happens behind it, so a failure there is an error frame and not an HTTP status.
pub fn run_streamed_early(
    entry: ModelEntry,
    ctx: &ReqCtx,
    wire: Wire,
    first: Event,
    job: impl FnOnce(StreamJob) + Send + 'static,
) -> Response {
    // Unbounded for the reason [`run_streamed`] gives.
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    // The receiver is here, so this cannot fail.
    let _ = tx.send(Ok(first));
    run_streamed_early_channel(entry, ctx, wire, tx, rx, job)
}

/// [`run_streamed_early`] on a channel the caller already opened and seeded with initial events.
pub fn run_streamed_early_channel(
    entry: ModelEntry,
    ctx: &ReqCtx,
    wire: Wire,
    tx: tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    rx: tokio::sync::mpsc::UnboundedReceiver<Result<Event, Infallible>>,
    job: impl FnOnce(StreamJob) + Send + 'static,
) -> Response {
    let response = sse_response(rx, ctx, &wire);
    let mut done = DoneGuard {
        tx,
        count: ctx.count.clone(),
        wire,
        settled: false,
    };
    let ctx = ctx.clone();
    tokio::spawn(async move {
        let client = done.tx.clone();
        // A client that leaves drops the pending wait/acquire, and its place in the queue with it.
        let acquired = tokio::select! {
            biased;
            () = client.closed() => None,
            res = acquire_slot_and_engine(&entry, &ctx) => Some(res),
        };
        match acquired {
            None => done.count.cancelled(),
            Some(Err(failure)) => done.refuse(&failure),
            Some(Ok((slot, engine))) => start_job(&ctx, slot, engine, done, job),
        }
    });
    response
}

/// Run `job` on a blocking thread holding `slot`, writing into the stream `done` closes, under
/// the request's deadline and its client's hang-up.
fn start_job(
    ctx: &ReqCtx,
    slot: Slot,
    engine: Option<Arc<dyn ChatGenerator>>,
    done: DoneGuard,
    job: impl FnOnce(StreamJob) + Send + 'static,
) {
    let tx = done.tx.clone();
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
    let req_id = ctx.id;
    let activity = ctx.activity.clone();
    let done_tx = ctx.deadline.map(|dl| {
        arm_deadline_at(
            req_id,
            dl.at,
            dl.total,
            cancel.clone(),
            deadline_state.clone(),
        )
    });

    let job = tokio::task::spawn_blocking(move || {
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
        // It emits the wire's end frame always, and — unless `settled()` says a terminal frame
        // already went out — reports the generation as a failure. Both matter on an unwinding
        // panic, which skips the job's own error handling.
        job(StreamJob {
            tx,
            cancel,
            deadline_state,
            done,
            engine,
        });
    });
    // The guard above answers for a panic but cannot name it: log its text under the request's id.
    tokio::spawn(async move {
        if let Err(e) = job.await {
            tracing::error!(req = req_id, error = %e, "generation task failed");
        }
    });
}

/// The SSE reply reading what is sent into `rx`'s channel.
fn sse_response(
    rx: tokio::sync::mpsc::UnboundedReceiver<Result<Event, Infallible>>,
    ctx: &ReqCtx,
    wire: &Wire,
) -> Response {
    // Bridge the mpsc receiver to an async Stream for axum's Sse.
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });

    let sse = Sse::new(stream);
    match (ctx.keep_alive, wire.ping) {
        (Some(d), Ping::Comment) => sse.keep_alive(KeepAlive::new().interval(d)).into_response(),
        (Some(d), Ping::Static(ping)) => sse
            .keep_alive(KeepAlive::new().interval(d).event(ping()))
            .into_response(),
        (None, _) | (Some(_), Ping::Caller) => sse.into_response(),
    }
}

/// Closes the SSE stream exactly once when it drops, from the normal end of the generation OR from
/// an unwinding panic inside the decode closure.
///
/// Its jobs:
///
/// 1. The wire's end frame, where it has one (`[DONE]`), is ALWAYS the final frame. A strict SSE
///    client blocks until it sees the sentinel, so a swallowed panic must never leave it unsent.
/// 2. A generation that never reached its terminal frame is reported AS A FAILURE — error frame,
///    failure count, and a log line carrying the `req` id — unless its client has left, which
///    makes it a cancellation.
///
/// Nothing waits for the streaming path's `spawn_blocking` task before the stream ends, so a panic
/// in `ChatGenerator::chat` unwinds past the `match res` and the `Err` arm never runs. Without the
/// guard owning the failure path, the wire would show the opening chunk and then `[DONE]` with no
/// error frame and no terminal `finish_reason`, indistinguishable from a short success, and the
/// throughput line would count neither a failure nor a completion.
///
/// [`Self::settled`] is what separates the two cases. Every path that produces its own terminal
/// frame calls it; anything that unwinds or returns early does not, and the guard speaks for it.
/// A flag rather than `std::thread::panicking()` because an early `return` is not a panic and still
/// leaves the stream unterminated.
pub struct DoneGuard {
    pub(super) tx: tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    /// The request's count, and the id that joins a failure to its `request start` line.
    pub(super) count: Arc<RequestCount>,
    /// How the failure and the end are worded.
    pub(super) wire: Wire,
    /// Set by [`Self::settled`] once a terminal frame is out and the tallies are folded.
    pub(super) settled: bool,
}

impl DoneGuard {
    /// The generation reached a terminal frame and folded its own tallies — the guard should send
    /// nothing but the wire's end frame.
    pub fn settled(&mut self) {
        self.settled = true;
    }

    /// End the stream of a request refused a slot, which is counted and logged already.
    fn refuse(&mut self, failure: &Failure) {
        self.settled = true;
        let _ = self.tx.send(Ok(self.wire.failed.build(failure)));
    }

    /// Report this request as failed, exactly once: terminal error frame, failure count, log
    /// line. A generation that fails once its client has left is cancelled instead.
    ///
    /// The ONE place a streaming failure is recorded, so the wire frame, the statistic and the log
    /// line cannot drift apart or be emitted twice. Called explicitly by the paths that know why
    /// they failed, and by [`Drop`] for the paths that never got the chance.
    pub fn fail(&mut self, msg: &str) {
        self.fail_with(
            &Failure::internal(self.count.req),
            &anyhow::Error::msg(msg.to_owned()),
        );
    }

    /// [`Self::fail`] with the frame's failure given apart from `error`, which is what the log
    /// line says.
    fn fail_with(&mut self, failure: &Failure, error: &anyhow::Error) {
        if self.settled {
            return;
        }
        self.settled = true;
        if self.tx.is_closed() {
            self.count.cancelled_with(Some(error));
            return;
        }
        // A failed send means the client left just now; the failure was found while it was
        // there, so the count and the log are NOT conditional on it.
        let _ = self.tx.send(Ok(self.wire.failed.build(failure)));
        if self.count.failed() {
            failure.report(self.count.req, error);
        }
    }
}

impl Drop for DoneGuard {
    fn drop(&mut self) {
        self.fail("internal error: generation ended without a terminal frame");
        if let Some(end) = self.wire.end {
            let _ = self.tx.send(Ok(end()));
        }
    }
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
