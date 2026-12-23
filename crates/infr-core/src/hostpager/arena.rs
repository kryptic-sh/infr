//! The arena's storage: the slot bytes, reached only through raw pointers.

use crate::error::{Error, Result};

/// Owned, never-resized slot storage, addressed through a raw pointer so that per-slot references
/// never alias (the soundness rules are in [`hostpager`](crate::hostpager)'s module doc).
/// Zero-initialized, matching the calloc contract every backend allocation in this workspace
/// follows.
pub(super) struct Arena {
    ptr: *mut u8,
    pub(super) total: usize,
    slot_bytes: usize,
}

// SAFETY: `Arena` is a plain byte region. It carries no interior references and no thread-affine
// state; every access goes through the `unsafe` accessors below, whose contracts (upheld by
// `HostPager`'s locking) are what make concurrent use sound — not any property of the pointer
// itself. Sharing it across threads is therefore as safe as the accessors' callers make it.
unsafe impl Send for Arena {}

// SAFETY: as for `Send` above: a shared `Arena` exposes its size, which never changes, and its
// `unsafe` accessors.
unsafe impl Sync for Arena {}

impl Arena {
    pub(super) fn new(n_slots: usize, slot_bytes: usize) -> Result<Self> {
        let total = n_slots.checked_mul(slot_bytes).ok_or_else(|| {
            Error::backend(format!(
                "host pager: {n_slots}-slot x {slot_bytes}-byte arena overflows usize"
            ))
        })?;
        if total > isize::MAX as usize || std::alloc::Layout::from_size_align(total, 1).is_err() {
            return Err(Error::backend(format!(
                "host pager: {n_slots}-slot x {slot_bytes}-byte arena ({total} bytes) exceeds \
                 maximum allocation size"
            )));
        }
        let buf = vec![0u8; total].into_boxed_slice();
        // Leak the box and keep only the pointer: holding both a `Box` and a raw pointer would
        // mean every access aliases the box's own reference, which is exactly the aliasing this
        // arena has to avoid. `Drop` reconstitutes it.
        let ptr = Box::into_raw(buf) as *mut u8;
        Ok(Self {
            ptr,
            total,
            slot_bytes,
        })
    }

    fn offset(&self, slot: u32) -> usize {
        slot as usize * self.slot_bytes
    }

    /// Address of `slot`'s first byte. The exclusivity argument belongs at the site that forms a
    /// `&mut` from it, which is the one place that can make it (see
    /// [`HostPager::pin`](super::HostPager::pin)'s fill).
    ///
    /// # Safety
    /// `slot` must be one of the arena's slots and `len <= slot_bytes`.
    pub(super) unsafe fn slot_ptr(&self, slot: u32, len: usize) -> *mut u8 {
        debug_assert!(len <= self.slot_bytes);
        debug_assert!(self.offset(slot) + len <= self.total);
        // SAFETY: the caller names a slot of this arena, so the offset is within its allocation.
        unsafe { self.ptr.add(self.offset(slot)) }
    }

    /// # Safety
    /// `slot` must be one of the arena's slots and `len <= slot_bytes`, and no writer may be active
    /// on the slot while the returned slice lives: its block is `Ready`, and either the caller
    /// holds a pin on it or it holds the residency lock.
    pub(super) unsafe fn slot_ref(&self, slot: u32, len: usize) -> &[u8] {
        debug_assert!(len <= self.slot_bytes);
        debug_assert!(self.offset(slot) + len <= self.total);
        // SAFETY: in bounds and free of writers, both by this function's contract.
        std::slice::from_raw_parts(self.ptr.add(self.offset(slot)), len)
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `Box::into_raw` of a `[u8]` of exactly `total` bytes, and no
        // `Pin` can outlive the `HostPager` that owns this arena (their lifetimes are tied).
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                self.ptr, self.total,
            )));
        }
    }
}
