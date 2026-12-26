//! `ReqCtx`, what one in-flight request carries. The child modules own admission, the deadline,
//! and the unary and streamed runs.

use super::*;

mod admission;
mod deadline;
mod stream;
mod unary;

pub use admission::prepare_bounded;
pub use deadline::RequestDeadline;
#[cfg(test)]
use deadline::{DEADLINE_FINISHED, DEADLINE_HIT, DEADLINE_RUNNING, arm_deadline};
pub use stream::run_streamed;
#[cfg(test)]
use stream::{DoneGuard, StreamJob};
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
    /// How long a stream may go quiet before a keep-alive comment; `None` sends none.
    pub(super) keep_alive: Option<Duration>,
    pub(super) stream: bool,
    /// `stream_options.include_usage`: end the stream with a `usage` chunk.
    pub(super) include_usage: bool,
    pub(super) stats: Arc<ServeStats>,
}

impl ReqCtx {
    /// Count a generation that ended with a reply, and log its completion line: the one place
    /// either happens.
    pub(super) fn settle(&self, tally: &ReqTally, outcome: ChatOutcome, finish: Finish) {
        let rec = tally.finish(outcome, finish);
        self.stats.fold_completion(&rec);
        log_request_done(self.id, &self.model_id, self.stream, &rec);
    }
}

#[cfg(test)]
#[path = "runner_tests.rs"]
mod tests;
