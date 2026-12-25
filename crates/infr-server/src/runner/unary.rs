//! The non-streamed generation: one job awaited under the deadline.

use super::admission::acquire_slot_and_engine;
use super::deadline::{DEADLINE_FINISHED, DEADLINE_HIT, DEADLINE_RUNNING};
use super::*;

/// The non-streaming generation both routes share: wait for a slot, run `job` on a blocking
/// thread holding it with the routed engine and the request's abort latch, and wait for it under
/// the deadline. Returns what `job` produced and whether the deadline cut it short. A failure is
/// already counted and logged; `input` is the request field an over-long prompt's error names.
pub async fn run_unary<T: Send + 'static>(
    entry: &ModelEntry,
    ctx: &ReqCtx,
    input: &'static str,
    job: impl FnOnce(&dyn ChatGenerator, &Arc<AtomicBool>) -> anyhow::Result<T> + Send + 'static,
) -> Result<(T, bool), Failure> {
    let req_id = ctx.id;
    let (slot, engine_arc) = acquire_slot_and_engine(entry, ctx).await?;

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
        // The abort latched by no deadline is a hang-up's: nobody is left to read this result,
        // so a failure is recorded here.
        if let Err(e) = &out
            && !e.is::<RequestCancelled>()
            && cancel_blk.load(Ordering::Relaxed)
            && deadline_state_blk.load(Ordering::Acquire) != DEADLINE_HIT
        {
            let logged = Logged::of(e);
            tracing::info!(
                req = req_id,
                param = logged.param,
                error = logged.error.map(tracing::field::display),
                "request failed after its client left"
            );
        }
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
            ctx.count.failed();
            let failure = if deadline_hit && e.is::<RequestCancelled>() {
                tracing::warn!(req = req_id, "request deadline hit during execution");
                FailureKind::Timeout("generating").into()
            } else {
                let f = Failure::from_error(&e, input, req_id);
                f.report(req_id, &e);
                f
            };
            Err(failure)
        }
    }
}

/// Latches its flag when dropped — the non-streaming handler's hang-up signal (see
/// [`non_streaming`](crate::chat::non_streaming)).
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}
