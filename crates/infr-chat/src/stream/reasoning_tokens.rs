//! How many generated tokens a reply's reasoning holds: which of its bytes went out as
//! reasoning, held against where each token's bytes lie.

use std::ops::Range;

use super::ChatStream;
use super::think_gate::THINK_OPEN;

/// Stretches of a reply's bytes, touching ones joined, so a reasoning block that streams a token
/// at a time stays one. Pushed in the reply's order, so they ascend and never overlap.
#[derive(Debug, Default)]
pub(super) struct Ranges(Vec<Range<usize>>);

impl Ranges {
    pub(super) fn push(&mut self, start: usize, end: usize) {
        debug_assert!(self.0.last().is_none_or(|last| last.end <= start) || start >= end);
        match self.0.last_mut() {
            _ if start >= end => {}
            Some(last) if last.end == start => last.end = end,
            _ => self.0.push(start..end),
        }
    }

    /// Where the last stretch ends.
    fn end(&self) -> Option<usize> {
        self.0.last().map(|r| r.end)
    }

    fn overlaps(&self, bytes: &Range<usize>) -> bool {
        let first = self.0.partition_point(|r| r.end <= bytes.start);
        self.0.get(first).is_some_and(|r| r.start < bytes.end)
    }
}

impl ChatStream {
    /// How many tokens of a finished reply were inside its reasoning, the opening and closing
    /// markers left out. `token_ends` holds, for each generated token in order, where the text it
    /// completed ends in the text pushed to this stream; `skip` is how much was pushed ahead of
    /// that text, which no token wrote (a `<think>` the prompt opened).
    ///
    /// A token counts when any of its bytes went out as reasoning. One that completed no text (a
    /// special token the text leaves out, the first part of a character) goes with the byte that
    /// follows it, or, at the end of the reply, the one before. A reply that ended inside its
    /// reasoning counts every token after its last byte too: those of a stop sequence cut off it.
    pub fn reasoning_tokens(&self, skip: usize, token_ends: &[usize]) -> usize {
        let total = token_ends.last().map_or(0, |&end| end + skip);
        let marked = self.marked.as_ref();
        let pushed = marked.map_or(self.raw.len(), super::Marked::at);
        let ends_reasoning = match marked {
            Some(m) => m.ends_reasoning(),
            // The reasoning's last byte is the reply's, or the reply ends on what opens it.
            None => {
                self.reasoned.end() == Some(pushed)
                    || self.think_gate.opened_at().map(|at| at + THINK_OPEN.len()) == Some(pushed)
                    || super::channel_thought_head(&self.raw) == Some(pushed)
            }
        };
        let mut start = skip;
        token_ends
            .iter()
            .filter(|&&end| {
                let end = end + skip;
                let from = std::mem::replace(&mut start, end);
                if ends_reasoning && from >= pushed {
                    return true;
                }
                let bytes = match from {
                    from if from < end => from..end,
                    from if from < total => from..from + 1,
                    from => from.saturating_sub(1)..from,
                };
                self.reasoned.overlaps(&bytes)
                    || marked.is_some_and(|m| m.reasoned().overlaps(&bytes))
            })
            .count()
    }
}
