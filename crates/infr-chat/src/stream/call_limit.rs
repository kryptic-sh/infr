//! How many tool calls one reply may make, and what goes with a call past that.

use super::{Leading, leading_object};
use crate::ToolSchemas;
use crate::tools::{CallBlocks, HERMES_OPEN, TC_OPEN, parse_any_tool_calls_traced};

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

    /// Whether nothing more of the reply is to be sent.
    pub(super) fn is_cut(self) -> bool {
        self.cut
    }

    /// How much of `text`, a stretch of the reply, goes on to be read: all of it, or up to where
    /// it starts a call past the one the reply may make and does not finish it. `tools` is what
    /// a block is read against to tell a call from text. `ends_reply` says the reply ends with
    /// the stretch, so that the start of an opener at its end is such a call too.
    pub(super) fn sendable(&mut self, text: &str, tools: &ToolSchemas, ends_reply: bool) -> usize {
        if !self.single {
            return text.len();
        }
        let mut called = self.called;
        // An object the text opens with and closes is read whole: an opener in one of its strings
        // starts nothing.
        let mut from = match leading_object(text) {
            Leading::Closed(end) => end,
            Leading::No | Leading::Unclosed(_) => 0,
        };
        let mut blocks = CallBlocks::new(text);
        while let Some(block) = blocks.next(from) {
            match block.end {
                Some(end) => {
                    let (_, calls) = parse_any_tool_calls_traced::<()>(&text[block.at..end], tools);
                    called |= !calls.is_empty();
                    from = end;
                }
                None if called => {
                    self.cut = true;
                    return block.at;
                }
                // Before the first call, an opener with no closer is text that quotes one.
                None => from = block.body,
            }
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
