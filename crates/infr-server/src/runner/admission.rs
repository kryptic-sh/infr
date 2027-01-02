//! What a request waits for before it generates: a preparation turn and a slot.

use super::*;

/// Run `f` — a request's preparation: template render, tokenization, prompt count — on a blocking
/// thread, admitted by the model's preparation bound ([`ModelEntry::prepares`]). Every route that
/// readies a request before it queues goes through here, so they share one bound. A failure is
/// already counted and logged.
pub async fn prepare_bounded<T: Send + 'static>(
    entry: &ModelEntry,
    ctx: &ReqCtx,
    f: impl FnOnce() -> T + Send + 'static,
) -> Result<T, Failure> {
    // The blocking task takes its own clone of the idle lease: a client that hangs up drops this
    // future and `ctx`, but not the task, and preparation still running is not idle.
    let activity = ctx.activity.clone();
    // A client that hangs up while waiting here drops this future, and its place in the queue
    // with it; the permit is held for exactly the preparation. The guard is the wait's part of
    // the `queued` gauge and drops with it.
    let queued = QueuedGuard::for_count(&ctx.count);
    let acquired = match ctx.effective_queue_deadline() {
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
        return Err(queue_closed(ctx));
    };
    drop(queued);
    tokio::task::spawn_blocking(move || {
        let _activity = activity;
        let _permit = permit;
        f()
    })
    .await
    .map_err(|e| {
        ctx.count.failed();
        tracing::error!(req = ctx.id, error = %e, "request preparation failed");
        Failure::internal(ctx.id)
    })
}

/// A generation slot held on one model: its permit and the `active` gauge, released together.
///
/// MOVED into the blocking task and dropped when it ends: a slot is held for exactly the
/// generation, the next queued request is admitted the moment it frees, and the gauge — released
/// on the same events, an unwinding panic included — can never disagree with it.
pub(super) struct Slot {
    entry: ModelEntry,
    _permit: tokio::sync::OwnedSemaphorePermit,
    _active: ActiveGuard,
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Refresh `last_used` before `_permit` is released so idle timeouts run from the end of
        // generation rather than the start.
        self.entry.touch_last_used();
    }
}

/// Record and answer a request whose wall-clock deadline expired while queued before generation.
fn queue_timeout(ctx: &ReqCtx, dl: RequestDeadline, stage: &'static str) -> Failure {
    ctx.count.failed();
    tracing::warn!(
        req = ctx.id,
        timeout_s = dl.total.as_secs(),
        "request deadline hit while {stage}"
    );
    FailureKind::Timeout(stage).into()
}

/// Record and answer a request whose queue was closed under it.
fn queue_closed(ctx: &ReqCtx) -> Failure {
    ctx.count.failed();
    tracing::warn!(req = ctx.id, "rejected — server shutting down");
    FailureKind::ShuttingDown.into()
}

/// Wait for `entry` to become `Resident` if it has a lazy loader and is not yet loaded.
///
/// Counted in both `queued` (via [`QueuedGuard`]) and per-model `waiting_model` (via
/// `WaitingModelGuard` inside [`ManagedModel::wait_for_resident`]), and bounded by
/// `ctx.effective_queue_deadline()`.
async fn wait_for_model(entry: &ModelEntry, ctx: &ReqCtx) -> Result<(), Failure> {
    let queued = QueuedGuard::for_count(&ctx.count);
    let qdl = ctx.effective_queue_deadline();
    let res = entry
        .wait_for_resident_holding(qdl.map(|dl| dl.at), ctx.activity.as_ref())
        .await;
    drop(queued);
    match res {
        Ok(_) | Err(crate::manager::WaitModelError::NoLoader) => Ok(()),
        Err(crate::manager::WaitModelError::ShuttingDown) => Err(queue_closed(ctx)),
        Err(crate::manager::WaitModelError::Timeout) => {
            let dl = qdl.expect("timeout requires a deadline");
            Err(queue_timeout(ctx, dl, "waiting for the model to load"))
        }
        Err(crate::manager::WaitModelError::LoadFailed(err)) => {
            ctx.count.failed();
            tracing::warn!(req = ctx.id, model = entry.id(), error = %err, "model load failed");
            Err(FailureKind::ModelLoadFailed(err).into())
        }
    }
}

/// Wait for a free slot ON THIS MODEL. With `--parallel N`, the (N+1)'th concurrent request to
/// this model queues HERE — in the async runtime, holding no thread — and is admitted FIFO as soon
/// as one of that model's generations finishes. A different model's slots are independent. The
/// guard is this wait's part of the `queued` gauge; it drops however the wait ends.
async fn acquire_slot(entry: &ModelEntry, ctx: &ReqCtx) -> Result<Slot, Failure> {
    let queued = QueuedGuard::for_count(&ctx.count);
    let acquired = match ctx.effective_queue_deadline() {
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
        return Err(queue_closed(ctx));
    };
    drop(queued);
    Ok(Slot {
        entry: entry.clone(),
        _permit: permit,
        _active: ActiveGuard::for_count(&ctx.count),
    })
}

/// Ensure `entry` is resident (running the wait-for-model stage when needed), acquire a generation
/// slot permit, and return the held [`Slot`] together with the resident engine handle.
///
/// Re-checks residency after acquiring the slot permit: if a concurrent park completed right
/// before this request received its permit, drops the permit and loops back to wait-for-model so
/// a generation never starts on a parked model and a concurrent park cannot deadlock.
pub(super) async fn acquire_slot_and_engine(
    entry: &ModelEntry,
    ctx: &ReqCtx,
) -> Result<(Slot, Option<Arc<dyn ChatGenerator>>), Failure> {
    loop {
        if entry.has_loader() && entry.resident_engine().is_none() {
            wait_for_model(entry, ctx).await?;
        }
        let slot = acquire_slot(entry, ctx).await?;
        if let Some(engine) = entry.resident_engine() {
            entry.touch_last_used();
            return Ok((slot, Some(engine)));
        }
        if !entry.has_loader() {
            return Ok((slot, None));
        }
        drop(slot);
    }
}
