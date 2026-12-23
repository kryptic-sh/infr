//! A KV cache buffer's size on a device: its row padding, and the bytes one allocation commits.

#[cfg(doc)]
use super::Backend;

/// How a backend pads the row capacity of its KV caches ([`Backend::kv_row_align`]): up to a
/// multiple, for caches of a context at least `from_ctx` rows long. A backend whose attention
/// reads KV in whole blocks past the newest key pads the caches that its block-reading kernels
/// serve, and leaves the others at the rows the session asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvRowAlign {
    multiple: usize,
    from_ctx: usize,
}

impl KvRowAlign {
    /// No padding at all.
    pub const NONE: KvRowAlign = KvRowAlign::always(1);

    /// Every cache padded up to `multiple` rows, whatever its context.
    pub const fn always(multiple: usize) -> KvRowAlign {
        KvRowAlign::from_ctx(multiple, 0)
    }

    /// Caches of a `from_ctx`-row context or longer padded up to `multiple` rows; shorter ones
    /// are left as they are.
    pub const fn from_ctx(multiple: usize, from_ctx: usize) -> KvRowAlign {
        KvRowAlign { multiple, from_ctx }
    }

    /// The capacity of a layer's cache that holds `rows` rows in a session of `want_ctx` tokens.
    pub fn capacity(self, want_ctx: usize, rows: usize) -> usize {
        if want_ctx >= self.from_ctx {
            rows.next_multiple_of(self.multiple)
        } else {
            rows
        }
    }
}

impl From<usize> for KvRowAlign {
    /// [`KvRowAlign::always`].
    fn from(multiple: usize) -> KvRowAlign {
        KvRowAlign::always(multiple)
    }
}

/// What a backend's device commits for one `BufferUsage::KvCache` buffer, as a function of the
/// bytes it was asked for ([`committed`](Self::committed)): the size rounded up to the step of its
/// size class, plus a fixed cost per allocation. Two classes, because a driver may map small and
/// large allocations with pages of different sizes. Built by a backend from what it measured
/// ([`Backend::kv_alloc_cost`]); the parts are private so a caller cannot combine them any other
/// way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAllocCost {
    small_step: u64,
    large_step: u64,
    large_from: u64,
    overhead: u64,
}

impl KvAllocCost {
    /// Commits exactly what is asked: no rounding, no overhead.
    pub const IDENTITY: KvAllocCost = KvAllocCost {
        small_step: 1,
        large_step: 1,
        large_from: u64::MAX,
        overhead: 0,
    };

    /// A buffer below `large_from` bytes rounded up to a multiple of `small_step`, one of at
    /// least `large_from` to a multiple of `large_step`, and `overhead` bytes added to either.
    /// Panics on a zero step, which no allocator has.
    pub fn new(small_step: u64, large_step: u64, large_from: u64, overhead: u64) -> KvAllocCost {
        assert!(
            small_step > 0 && large_step > 0,
            "a KV allocation step of zero bytes: {small_step}, {large_step}"
        );
        KvAllocCost {
            small_step,
            large_step,
            large_from,
            overhead,
        }
    }

    /// The size from which a buffer is in the large class.
    pub fn large_from(&self) -> u64 {
        self.large_from
    }

    /// Bytes the device commits for a KV buffer of `bytes` bytes. Zero bytes is no buffer and
    /// commits nothing: the KV allocation lists pair a buffer with a 0 where a slot has only one.
    pub fn committed(&self, bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        let step = if bytes >= self.large_from {
            self.large_step
        } else {
            self.small_step
        };
        bytes.next_multiple_of(step) + self.overhead
    }
}
