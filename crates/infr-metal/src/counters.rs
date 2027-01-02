//! Counter-sample bookkeeping for `prof.metal_device_time=counters`: which sample buffer and slot
//! each sampled encoder's timestamp pair lands in, and which kernel each pair is charged to.
//!
//! In counters mode every dispatch gets its own sampled encoder, named for the kernel it runs, so
//! a device-time row is the kernel that did the work and its call count is its dispatch count.

/// Timestamps one counter sample buffer holds. Metal caps a counter sample buffer at 32 KiB, which
/// is 4096 eight-byte timestamps; a batch with more sampled encoders spills into further buffers
/// ([`CounterLog::next_slot`]) rather than going unsampled.
pub const CSB_SAMPLE_CAPACITY: usize = 4096;

/// Where one encoder's start/end timestamp pair goes: sample buffer `buffer`, indices `start` and
/// `start + 1`.
#[derive(Clone, Copy, Debug)]
pub struct SampleSlot {
    pub buffer: usize,
    pub start: usize,
}

/// The timestamp pairs reserved in the open batch, each charged to the kernel its encoder ran.
#[derive(Default)]
pub struct CounterLog {
    /// Next free sample, counted across all buffers (`buffer * CSB_SAMPLE_CAPACITY + index`).
    next: usize,
    /// (kernel, first sample of its pair), in encode order.
    samples: Vec<(&'static str, usize)>,
    /// Dispatches encoded without a sample because no sample buffer could be allocated.
    unsampled: u64,
}

impl CounterLog {
    /// The slot the next encoder's pair takes. Pairs start on even samples and a buffer holds an
    /// even count, so a pair never straddles two buffers.
    pub fn next_slot(&self) -> SampleSlot {
        SampleSlot {
            buffer: self.next / CSB_SAMPLE_CAPACITY,
            start: self.next % CSB_SAMPLE_CAPACITY,
        }
    }

    /// Take [`next_slot`](Self::next_slot) for one encoder that runs `kernel`.
    pub fn reserve(&mut self, kernel: &'static str) -> SampleSlot {
        let slot = self.next_slot();
        self.samples.push((kernel, self.next));
        self.next += 2;
        slot
    }

    /// Count a dispatch that ran without a sample (its sample buffer could not be allocated).
    pub fn note_unsampled(&mut self) {
        self.unsampled += 1;
    }

    /// Dispatches this batch encoded without a sample.
    pub fn unsampled(&self) -> u64 {
        self.unsampled
    }

    /// Does the batch hold any work to resolve or report?
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty() && self.unsampled == 0
    }

    /// Samples used in buffer `buffer`.
    pub fn used_in(&self, buffer: usize) -> usize {
        self.next
            .saturating_sub(buffer * CSB_SAMPLE_CAPACITY)
            .min(CSB_SAMPLE_CAPACITY)
    }

    /// Buffers the batch's samples span.
    pub fn buffers_used(&self) -> usize {
        self.next.div_ceil(CSB_SAMPLE_CAPACITY)
    }

    /// Each sampled encoder's kernel and its GPU ticks, from `ts`: the resolved timestamps of every
    /// buffer laid end to end, each buffer padded to [`CSB_SAMPLE_CAPACITY`]. A pair that reads
    /// `u64::MAX` (the padding), is missing from `ts`, or runs backwards is skipped.
    pub fn ticks<'a>(&'a self, ts: &'a [u64]) -> impl Iterator<Item = (&'static str, u64)> + 'a {
        self.samples.iter().filter_map(move |&(kernel, i)| {
            let (&a, &b) = (ts.get(i)?, ts.get(i + 1)?);
            (b > a && a != u64::MAX && b != u64::MAX).then(|| (kernel, b - a))
        })
    }

    /// Forget the batch; buffers are reused from sample 0.
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}
