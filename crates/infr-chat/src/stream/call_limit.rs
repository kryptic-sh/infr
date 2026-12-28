//! How many tool calls one reply may make, and what goes with a call past that.

use std::ops::ControlFlow;

use crate::ToolSchemas;
use crate::tools::{CallBlocks, Found, HERMES_OPEN, TC_OPEN, read_body, reading_start};

/// The calls of one reply: all of them, or the first alone.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CallLimit {
    /// The reply may make one call.
    pub(super) single: bool,
    /// The reply has made a call.
    called: bool,
    /// A call past the one it may make was started and not finished: the reply is that call's
    /// text from there on.
    cut: bool,
    /// A block holds the rest of a stretch of the reply that was read: nothing after it is read
    /// for calls.
    held: bool,
}

impl CallLimit {
    /// A reply that has made no call, and may make one when `single`.
    pub(super) fn new(single: bool) -> Self {
        Self {
            single,
            ..Self::default()
        }
    }

    /// Whether the reply has made a call.
    pub(super) fn made(self) -> bool {
        self.called
    }

    /// Whether the next complete call goes out; it counts from here on.
    pub(super) fn admit(&mut self) -> bool {
        let admitted = !(self.single && self.called);
        self.called = true;
        admitted
    }

    /// Whether a call that starts now is one too many, so that what there is of an unfinished one
    /// is dropped rather than shown.
    pub(super) fn is_spent(self) -> bool {
        self.single && self.called
    }

    /// See [`CallLimit::note_held`].
    pub(super) fn is_held(self) -> bool {
        self.held
    }

    /// Record whether a block holds the rest of a stretch of the reply that was read.
    pub(super) fn note_held(&mut self, held: bool) {
        self.held |= held;
    }

    /// Whether nothing more of the reply is to be sent.
    pub(super) fn is_cut(self) -> bool {
        self.cut
    }

    /// How much of `text`, a stretch of the reply, goes on to be read: all of it, or up to where
    /// it starts a call past the one the reply may make and does not finish it. `tools` is what
    /// a block is read against to tell a call from text. `ends_reply` says the reply ends with
    /// the stretch, so that the start of an opener at its end is such a call too.
    pub(super) fn sendable(&mut self, text: &str, tools: &ToolSchemas, ends_reply: bool) -> usize {
        // Where a block holds the rest nothing more is read as a call, so nothing is one too
        // many.
        if !self.single || self.held {
            return text.len();
        }
        let mut called = self.called;
        let (mut from, unclosed) = reading_start(text);
        // An object left open after a call still ends the reply where it starts another.
        if unclosed && called {
            from = 0;
        }
        let mut cut_at = None;
        let (from, _) = CallBlocks::new(text).read(
            from,
            |is_pipe, body| read_body(is_pipe, body, tools),
            |at, found| {
                match found {
                    Found::Call(..) => called = true,
                    Found::Open if called => {
                        cut_at = Some(at);
                        return ControlFlow::Break(());
                    }
                    // Before the first call, an opener with no closer is text that quotes one.
                    Found::Open | Found::Closed => {}
                }
                ControlFlow::Continue(())
            },
        );
        if let Some(at) = cut_at {
            self.cut = true;
            return at;
        }
        if called && ends_reply {
            let end = from + partial_opener(&text[from..]);
            self.cut |= end < text.len();
            end
        } else {
            text.len()
        }
    }
}

/// Where the beginning of a call's opener stands at the very end of `text`, `text.len()` when
/// none does. `<` alone is ordinary text.
pub(super) fn partial_opener(text: &str) -> usize {
    text.rfind('<')
        .filter(|&at| {
            let tail = &text[at..];
            tail.len() > 1 && (HERMES_OPEN.starts_with(tail) || TC_OPEN.starts_with(tail))
        })
        .unwrap_or(text.len())
}

/// `text`, a whole reply that may make one call, without a later call it does not finish.
pub fn one_call_prefix<'a>(text: &'a str, tools: &ToolSchemas) -> &'a str {
    &text[..CallLimit::new(true).sendable(text, tools, true)]
}

#[cfg(test)]
#[path = "call_limit_tests.rs"]
mod tests;
