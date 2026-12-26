//! The byte spans of buffers the precision log knows, and what was last rounded into them.
//!
//! A buffer's bytes are bound at more than one offset: a chunk of a batch starts inside its
//! tensor, and the activation arena gives the bytes of a dead tensor to later ones at other
//! offsets. So what a dispatch writes is told apart by the bytes it binds, not by where the
//! binding starts.

use ash::vk;
use ash::vk::Handle;
use infr_core::precision::Rounds;
use std::collections::BTreeMap;

/// `len` bytes of the buffer `handle`, from `start`. A `len` of [`vk::WHOLE_SIZE`] runs to the
/// buffer's end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub handle: u64,
    pub start: u64,
    pub len: u64,
}

impl Span {
    /// Every byte of the buffer `handle`.
    pub const fn whole(handle: u64) -> Self {
        Self {
            handle,
            start: 0,
            len: vk::WHOLE_SIZE,
        }
    }

    /// Saturates, so that [`vk::WHOLE_SIZE`] ends past every byte from any start.
    fn end(self) -> u64 {
        self.start.saturating_add(self.len)
    }
}

impl From<&vk::DescriptorBufferInfo> for Span {
    fn from(b: &vk::DescriptorBufferInfo) -> Self {
        Self {
            handle: b.buffer.as_raw(),
            start: b.offset,
            len: b.range,
        }
    }
}

/// The rounding of each span that has one. The spans never overlap, and each starts or ends where
/// a bound or forgotten span did, so their number is bounded by those offsets, however many
/// dispatches write them.
#[derive(Default)]
pub struct Written {
    /// `(handle, start)` to the span's end and rounding.
    spans: BTreeMap<(u64, u64), (u64, Rounds)>,
}

impl Written {
    /// The entry that starts before `span` and runs into it.
    fn reaching_into(&self, span: Span) -> Option<((u64, u64), (u64, Rounds))> {
        self.spans
            .range(..(span.handle, span.start))
            .next_back()
            .filter(|&(&(handle, _), &(end, _))| handle == span.handle && end > span.start)
            .map(|(&k, &v)| (k, v))
    }

    /// Forget the bytes of `span`. An entry keeps what it holds outside them: a chunk of an output
    /// is bound to the end of its tensor, so dropping the chunk before it whole would lose the rows
    /// that only that one wrote.
    pub fn forget(&mut self, span: Span) {
        let (handle, start, end) = (span.handle, span.start, span.end());
        if start == end {
            return;
        }
        if let Some((key, (old_end, rounds))) = self.reaching_into(span) {
            self.spans.insert(key, (start, rounds));
            if old_end > end {
                self.spans.insert((handle, end), (old_end, rounds));
            }
        }
        while let Some((&key, &(old_end, rounds))) =
            self.spans.range((handle, start)..(handle, end)).next()
        {
            self.spans.remove(&key);
            if old_end > end {
                self.spans.insert((handle, end), (old_end, rounds));
            }
        }
    }

    /// A write of `span` that rounded it as `rounds`, or did not round it.
    pub fn write(&mut self, span: Span, rounds: Option<Rounds>) {
        self.forget(span);
        if let Some(r) = rounds
            && span.len != 0
        {
            self.spans
                .insert((span.handle, span.start), (span.end(), r));
        }
    }

    /// The rounding of every entry that shares a byte with `span`.
    pub fn overlapping(&self, span: Span) -> impl Iterator<Item = Rounds> {
        let inside = (span.len != 0).then(|| {
            self.spans
                .range((span.handle, span.start)..(span.handle, span.end()))
        });
        let before = (span.len != 0)
            .then(|| self.reaching_into(span))
            .flatten()
            .map(|(_, (_, r))| r);
        before
            .into_iter()
            .chain(inside.into_iter().flatten().map(|(_, &(_, r))| r))
    }
}
