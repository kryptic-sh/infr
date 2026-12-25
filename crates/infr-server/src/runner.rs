//! `ReqCtx`, what one in-flight request carries. The child modules own admission, the deadline,
//! and the unary and streamed runs.

use super::*;

mod admission;
mod count;
mod deadline;
mod stream;
mod unary;

pub use admission::prepare_bounded;
pub use count::RequestCount;
pub use deadline::RequestDeadline;
#[cfg(test)]
use deadline::{DEADLINE_FINISHED, DEADLINE_HIT, DEADLINE_RUNNING, arm_deadline};
#[cfg(test)]
use stream::DoneGuard;
pub use stream::{StreamJob, Wire, run_streamed, run_streamed_early, run_streamed_early_channel};
pub use unary::run_unary;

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
    /// Optional tighter deadline for waiting on model load or a generation slot
    /// (`serve.queue_timeout_secs`). `None` falls back to `deadline`.
    pub(super) queue_deadline: Option<RequestDeadline>,
    /// How long a stream may go quiet before a keep-alive, a comment or the route's ping;
    /// `None` sends none.
    pub(super) keep_alive: Option<Duration>,
    pub(super) stream: bool,
    /// `stream_options.include_usage`: end the stream with a `usage` chunk.
    pub(super) include_usage: bool,
    /// The request's one count, and through it the server's counters.
    pub(super) count: Arc<RequestCount>,
    /// Idle-exit lease for this request's generation. `None` when `serve.idle_exit_secs` is 0.
    /// Moved into the blocking task: a client hang-up drops the handler, and the task's clone is
    /// what keeps that work from counting as idle.
    pub(super) activity: Option<crate::idle::Guard>,
}

impl ReqCtx {
    /// Effective deadline while waiting to prepare, load a model, or acquire a slot: the earlier
    /// of `queue_deadline` (`serve.queue_timeout_secs`) and `deadline` (`serve.request_timeout_secs`).
    pub(super) fn effective_queue_deadline(&self) -> Option<RequestDeadline> {
        match (self.deadline, self.queue_deadline) {
            (Some(a), Some(b)) => Some(if b.at < a.at { b } else { a }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Count a generation that ended with a reply, and log its completion line: the one place
    /// either happens. A stream goes through [`stream::StreamJob::settle`], which first asks whether
    /// its client is still there.
    pub(super) fn settle(&self, tally: &ReqTally, outcome: ChatOutcome, finish: Finish) {
        let rec = tally.finish(outcome, finish);
        if self.count.completed(&rec) {
            log_request_done(self.id, &self.model_id, self.stream, &rec);
        }
    }
}

#[cfg(test)]
#[path = "runner_tests.rs"]
mod tests;
