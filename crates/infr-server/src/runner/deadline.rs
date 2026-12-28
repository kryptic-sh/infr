//! A request's wall-clock deadline, and the watchdog that enforces it on a stream.

use super::*;

/// Deadline coordination state for one generation: starts at `DEADLINE_RUNNING`, then transitions
/// once to either `DEADLINE_FINISHED` (when the job completes first) or `DEADLINE_HIT` (when the
/// deadline fires first). Whichever `compare_exchange` wins decides the finish reason, so a reply
/// that already completed before a racing timer cannot be relabelled `Finish::Length`.
pub(super) const DEADLINE_RUNNING: u8 = 0;
pub(super) const DEADLINE_FINISHED: u8 = 1;
pub(super) const DEADLINE_HIT: u8 = 2;

/// An armed wall-clock deadline for one request: when it expires and the configured duration (kept
/// for log lines). Armed at request admission so preparation, slot queueing and generation share
/// one budget.
#[derive(Clone, Copy)]
pub struct RequestDeadline {
    pub(super) at: tokio::time::Instant,
    pub(super) total: Duration,
}

impl RequestDeadline {
    pub fn arm(total: Duration) -> Option<Self> {
        tokio::time::Instant::now()
            .checked_add(total)
            .map(|at| Self { at, total })
    }

    pub(super) fn expired(self) -> bool {
        tokio::time::Instant::now() >= self.at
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
pub(super) fn arm_deadline_at(
    req: u64,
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
                    tracing::warn!(
                        req,
                        timeout_s = total.as_secs(),
                        "request deadline hit — aborting generation"
                    );
                }
            }
            _ = done_rx => {}
        }
    });
    done_tx
}

#[cfg(test)]
pub(super) fn arm_deadline(
    d: Duration,
    cancel: Arc<AtomicBool>,
    state: Arc<AtomicU8>,
) -> tokio::sync::oneshot::Sender<()> {
    // The tests that arm one by itself have no request to name.
    arm_deadline_at(0, tokio::time::Instant::now() + d, d, cancel, state)
}
