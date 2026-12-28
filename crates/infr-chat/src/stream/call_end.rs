//! Telling, while a reply streams, that the one call it may make is written whole.
//!
//! A `<tool_call>` or `<|tool_call>` block counts once it has closed and the read that settles
//! the reply at its end ([`settle_held`]) makes a call of it. A marked reply's reader sends a
//! call as it closes, so it has only to be asked. A bare-JSON call is one only if no text follows
//! it, which no stream can tell. Where thinking is on, a `<think>` after it settles it at once,
//! and it then counts as a call made.

use super::{BareHead, ChatStream, Cursor, Delta, Marked, Ranges, Rules, Sink, settle_held};
use crate::tools::{HERMES_CLOSE, HERMES_OPEN, PipeEnd, TC_CLOSE, TC_OPEN, parse_any_tool_calls};

/// The search for the closer of the block being written.
enum Closer {
    Hermes(Cursor),
    Pipe(PipeEnd),
}

/// The blocks of the content region as they close. It reads only what has arrived since it last
/// did, and has cursors of its own, as [`super::think_gate::ThinkGate`] does.
#[derive(Default)]
pub(super) struct CallEnd {
    /// The start of the region the rest describes.
    region: usize,
    /// No opener is looked for before this.
    past: usize,
    /// The region's first opener, from where the reply's end would settle it.
    first: Option<usize>,
    /// The opener of the block that has not closed, and the search for its closer.
    open: Option<(usize, Closer)>,
    hermes: Cursor,
    pipe: Cursor,
    /// The call is complete.
    complete: bool,
}

impl CallEnd {
    /// The next block of the region starting at `region` that has closed, as its opener's start
    /// and the end of its closer. `None` while there is none.
    fn closed_block(&mut self, raw: &str, region: usize) -> Option<(usize, usize)> {
        if self.region != region {
            *self = Self {
                region,
                past: region,
                ..Self::default()
            };
        }
        if self.open.is_none() {
            let hermes = self.hermes.find_from(raw, HERMES_OPEN, self.past);
            let pipe = self.pipe.find_from(raw, TC_OPEN, self.past);
            let at = [hermes, pipe].into_iter().flatten().min()?;
            let closer = if pipe == Some(at) {
                Closer::Pipe(PipeEnd::new(at + TC_OPEN.len()))
            } else {
                Closer::Hermes(Cursor::default())
            };
            self.first.get_or_insert(at);
            self.open = Some((at, closer));
        }
        let (at, closer) = self.open.as_mut()?;
        let at = *at;
        let end = match closer {
            Closer::Hermes(cursor) => {
                cursor.find_from(raw, HERMES_CLOSE, at + HERMES_OPEN.len())? + HERMES_CLOSE.len()
            }
            Closer::Pipe(scan) => scan.advance(raw, false)? + TC_CLOSE.len(),
        };
        self.past = end;
        self.open = None;
        Some((at, end))
    }
}

impl ChatStream {
    /// Whether a reply that may make one call ([`ChatStream::single_call`]) has written it whole,
    /// so that the generation can stop. Never `true` for a reply that may make several.
    #[must_use]
    pub fn call_complete(&mut self) -> bool {
        if !self.calls.single {
            return false;
        }
        let calls = match &self.marked {
            Some(Marked::Mistral(mistral)) => mistral.calls,
            Some(Marked::Harmony(harmony)) => harmony.calls,
            None => self.calls,
        };
        if calls.made() || self.call_end.complete {
            return true;
        }
        if self.marked.is_some() {
            return false;
        }
        let (Some(tools), Some(cs)) = (&self.tools, self.content_at) else {
            return false;
        };
        // Openers inside the object the region starts with are its text.
        let mut region = cs;
        if self.bare.cs == Some(cs) {
            if matches!(self.bare.head, BareHead::Open(_)) {
                return false;
            }
            region = self.bare.end.unwrap_or(cs);
        }
        while let Some((at, end)) = self.call_end.closed_block(&self.raw, region) {
            // The block alone first, so that only one that holds a call costs a second read.
            if parse_any_tool_calls(&self.raw[at..end], tools).1.is_empty() {
                continue;
            }
            // Then as the reply's end would read it, reasoning that holds the block included.
            let first = self.call_end.first.unwrap_or(at);
            let mut limit = self.calls;
            let mut fired = false;
            let mut on_delta = |delta: Delta| fired |= matches!(delta, Delta::ToolCall { .. });
            settle_held(
                &self.raw[first..end],
                Rules {
                    tools,
                    thinking: self.thinking,
                },
                &mut self.shown_gap.clone(),
                true,
                &mut Sink {
                    on_delta: &mut on_delta,
                    logprobs: &mut Vec::new(),
                    reasoned: &mut Ranges::default(),
                },
                first,
                &mut limit,
            );
            if fired {
                self.call_end.complete = true;
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
#[path = "call_end_tests.rs"]
mod tests;
