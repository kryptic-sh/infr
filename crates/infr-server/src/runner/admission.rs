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
    // A client that hangs up while waiting here drops this future, and its place in the queue
    // with it; the permit is held for exactly the preparation. The guard is the wait's part of
    // the `queued` gauge and drops with it.
    let queued = QueuedGuard::new(ctx.count.stats.clone());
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
        return Err(queue_closed(ctx));
    };
    drop(queued);
    tokio::task::spawn_blocking(move || {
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
    _permit: tokio::sync::OwnedSemaphorePermit,
    _active: ActiveGuard,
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

/// Wait for a free slot ON THIS MODEL. With `--parallel N`, the (N+1)'th concurrent request to
/// this model queues HERE — in the async runtime, holding no thread — and is admitted FIFO as soon
/// as one of that model's generations finishes. A different model's slots are independent. The
/// guard is this wait's part of the `queued` gauge; it drops however the wait ends.
pub(super) async fn acquire_slot(entry: &ModelEntry, ctx: &ReqCtx) -> Result<Slot, Failure> {
    let stats = &ctx.count.stats;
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
        return Err(queue_closed(ctx));
    };
    drop(queued);
    Ok(Slot {
        _permit: permit,
        _active: ActiveGuard::new(stats.clone()),
    })
}
