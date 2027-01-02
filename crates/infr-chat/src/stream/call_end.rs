//! Telling, while a reply streams, that the one call it may make is written whole.
//!
//! A `<tool_call>` or `<|tool_call>` block that holds a call once it has closed has the reply
//! settled once, as its end would settle it ([`settle_held`]). The call is complete where that
//! makes one and no `<tool_call>` settled still waits for its closer; else the generation runs to
//! its own end. A marked reply's reader sends a call as it closes, so it has only to be asked. A
//! bare-JSON call is one only if no text follows it, which no stream can tell. Where thinking is
//! on, a `<think>` after it settles it at once, and it then counts as a call made.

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
    /// The one settle did not complete the call: no other is tried.
    held: bool,
    /// Bytes settled so far.
    #[cfg(test)]
    settled: usize,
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
            Some(Marked::Cohere(cohere)) => cohere.calls,
            None => self.calls,
        };
        if calls.made() || self.call_end.complete {
            return true;
        }
        if self.marked.is_some() || self.call_end.held {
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
            if self.bare.end.is_some() {
                let Some(end) = self.bare.past_objects(&self.raw) else {
                    return false;
                };
                region = end;
            }
        }
        while let Some((at, end)) = self.call_end.closed_block(&self.raw, region) {
            // The block alone first, so that only one that holds a call costs a second read.
            if parse_any_tool_calls(&self.raw[at..end], tools).1.is_empty() {
                continue;
            }
            // Then as the reply's end would read it, reasoning that holds the block included.
            let first = self.call_end.first.unwrap_or(at);
            #[cfg(test)]
            {
                self.call_end.settled += end - first;
            }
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
            // A `<tool_call>` with no closer yet may still take in the call that fired.
            let stretch = &self.raw[first..end];
            let closed = stretch
                .rfind(HERMES_OPEN)
                .is_none_or(|open| stretch[open..].contains(HERMES_CLOSE));
            self.call_end.complete = fired && closed;
            self.call_end.held = !self.call_end.complete;
            return self.call_end.complete;
        }
        false
    }
}

#[cfg(test)]
#[path = "call_end_tests.rs"]
mod tests;
