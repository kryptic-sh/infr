//! The host buffer: its storage kinds, its read views and the lock checks on them.

use super::*;

/// Hands out a process-unique [`CpuBuffer::uid`]. Monotonic and never reused, which is the whole
/// point: an address IS reused (a freed buffer's allocation, or a fresh mmap landing where the
/// previous model's was), so a cache keyed on one can hand back another weight's data.
pub fn next_buffer_uid() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// A host buffer. Weights are **mapped** — a zero-copy [`TensorBytes`] view straight into the GGUF
/// mmap (read-only, no `memcpy`, no owned RAM). Everything the model writes (KV / conv / recurrent
/// state, per-step IO) is **owned** — a plain byte vec behind a `Mutex` (so `&dyn Buffer` stays
/// `Send + Sync` and writes are safe). `&dyn Buffer` reads go through `CpuBuffer::read`.
pub struct CpuBuffer {
    /// This buffer's identity for the backend's derived-data caches (`weight_cache`, the repack
    /// caches). It is a `uid` and not an address because those caches outlive a model: a reused
    /// `CpuBackend` (serve model reload) frees every buffer and maps a new file, and a stale entry
    /// keyed by an address the allocator or the kernel handed out again would be returned for a
    /// DIFFERENT weight — plausible numbers, no error. A uid is never handed out twice.
    pub(crate) uid: u64,
    pub(crate) store: CpuStore,
}

pub enum CpuStore {
    /// Locked through [`lock_bytes`], never `lock().unwrap()`.
    Owned(Mutex<Vec<u8>>),
    Mapped(TensorBytes),
    /// Read from the model file into the host arena on demand (`paging.dram`). The bytes are only
    /// valid while pinned, which is why every op pins what it reads before running — see
    /// [`CpuBackend::pin_op_weights`].
    Paged {
        store: Arc<paged::PagedWeights>,
        id: paged::PagedId,
        nbytes: usize,
    },
    /// An expert bank paged per expert: only `Op::MoeFfn` reads it, and only the experts its
    /// routing picked, which it pins itself once routing has run — see [`CpuBackend::moe_banks`].
    PagedExperts {
        store: Arc<paged::PagedWeights>,
        bank: paged::PagedExperts,
        nbytes: usize,
    },
    /// Test-only read buffer starting at an intentionally unaligned byte offset.
    #[cfg(test)]
    Unaligned {
        bytes: Vec<u8>,
        start: usize,
        len: usize,
    },
}

/// A uniform read view over any storage (a `MutexGuard` for owned, the slice for mapped, a pin for
/// paged); all deref to `[u8]`.
pub enum CpuRead<'a> {
    Owned(std::sync::MutexGuard<'a, Vec<u8>>),
    Mapped(&'a TensorBytes),
    /// Holds the block resident for as long as the view lives.
    Pinned(infr_core::hostpager::Pin<'a>),
    #[cfg(test)]
    Unaligned(&'a [u8]),
}

/// One expert bank as `Op::MoeFfn` reads it: expert `e`'s bytes through [`Bank::expert`].
pub enum Bank<'a> {
    /// Held as one view — mapped, owned, or paged whole — of `n_expert` slices `stride` bytes
    /// apart.
    Whole { bytes: CpuRead<'a>, stride: usize },
    /// Paged per expert: the op's routed experts, each pinned, and `None` for every other.
    Experts(Vec<Option<infr_core::hostpager::Pin<'a>>>),
}

impl Bank<'_> {
    pub(crate) fn expert(&self, e: usize) -> &[u8] {
        match self {
            Bank::Whole { bytes, stride } => &bytes[e * stride..(e + 1) * stride],
            Bank::Experts(pins) => pins[e].as_deref().unwrap_or_else(|| {
                panic!("cpu Op::MoeFfn read expert {e}, which its routing did not pin")
            }),
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl std::ops::Deref for CpuRead<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            CpuRead::Owned(g) => g,
            CpuRead::Mapped(t) => t,
            CpuRead::Pinned(p) => p,
            #[cfg(test)]
            CpuRead::Unaligned(s) => s,
        }
    }
}

/// An owned buffer's bytes, poisoned or not.
///
/// A panic in an op poisons every owned buffer the op held (its outputs, a whole expert bank, a KV
/// cache), and `unwrap` would then fail every later graph that binds one. No in-tree caller reuses
/// a backend after a panic (each drops it and its buffers), but a library caller that catches the
/// panic and keeps the backend would be stuck with it, so the poison is cleared here.
///
/// Only the locks are usable again: after a panic the buffers' CONTENTS are unspecified (a KV row
/// an earlier `WriteKv` of the failed graph wrote is not marked as such). A caller that catches the
/// panic must discard or rewind its session state, as every in-tree caller does by dropping it.
fn lock_bytes(m: &Mutex<Vec<u8>>) -> std::sync::MutexGuard<'_, Vec<u8>> {
    m.lock().unwrap_or_else(|poisoned| {
        m.clear_poison();
        poisoned.into_inner()
    })
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl CpuBuffer {
    /// A writable buffer over `bytes` (KV, recurrent state, per-step IO).
    pub(crate) fn owned_buf(bytes: Vec<u8>) -> Self {
        Self {
            uid: next_buffer_uid(),
            store: CpuStore::Owned(Mutex::new(bytes)),
        }
    }
    /// A read-only zero-copy view of a GGUF mmap region (weights).
    pub(crate) fn mapped_buf(bytes: TensorBytes) -> Self {
        Self {
            uid: next_buffer_uid(),
            store: CpuStore::Mapped(bytes),
        }
    }
    /// A read-only buffer whose slice starts at an odd byte address (neither 2- nor 4-aligned),
    /// so tests can exercise unaligned buffer reads deterministically.
    #[cfg(test)]
    pub(crate) fn unaligned_buf(src: &[u8]) -> Self {
        let mut bytes = vec![0u8; src.len() + 4];
        let start = (1..=2)
            .find(|&o| !(bytes.as_ptr() as usize + o).is_multiple_of(2))
            .expect("one of 1..=2 is odd");
        bytes[start..start + src.len()].copy_from_slice(src);
        Self {
            uid: next_buffer_uid(),
            store: CpuStore::Unaligned {
                bytes,
                start,
                len: src.len(),
            },
        }
    }
    /// Read view of the bytes (zero-copy for mapped weights; mutex guard for owned buffers; a pin
    /// for paged ones).
    ///
    /// # Panics
    /// If a PAGED weight is not resident. This path cannot read from disk — it has no way to
    /// report an I/O failure — so residency is established first, by the op's pin pre-step
    /// ([`CpuBackend::pin_op_weights`]), which runs before any op body and does return errors. A
    /// panic here means an op read a weight its `Op::io()` did not list.
    pub(crate) fn read(&self) -> CpuRead<'_> {
        match &self.store {
            CpuStore::Owned(m) => CpuRead::Owned(lock_bytes(m)),
            CpuStore::Mapped(t) => CpuRead::Mapped(t),
            CpuStore::Paged { store, id, .. } => CpuRead::Pinned(store.try_pin(*id).expect(
                "cpu backend: a paged weight was read without being pinned first — the op's \
                 Op::io() reads must name every weight its body reads",
            )),
            CpuStore::PagedExperts { .. } => panic!(
                "cpu backend: an expert bank paged per expert was read whole — only \
                 Op::MoeFfn reads one, through its routed experts' pins"
            ),
            #[cfg(test)]
            CpuStore::Unaligned { bytes, start, len } => {
                CpuRead::Unaligned(&bytes[*start..*start + *len])
            }
        }
    }
    /// [`Self::read`], or `None` for paged bytes that are not held whole.
    pub(crate) fn try_read(&self) -> Option<CpuRead<'_>> {
        match &self.store {
            CpuStore::Paged { store, id, .. } => store.try_pin(*id).map(CpuRead::Pinned),
            CpuStore::PagedExperts { .. } => None,
            CpuStore::Owned(_) | CpuStore::Mapped(_) => Some(self.read()),
            #[cfg(test)]
            CpuStore::Unaligned { .. } => Some(self.read()),
        }
    }
    /// Whether [`Self::owned`] has storage to hand out.
    pub(crate) fn is_owned(&self) -> bool {
        matches!(self.store, CpuStore::Owned(_))
    }
    /// Mutable owned storage; panics for mapped (read-only) weights.
    pub(crate) fn owned(&self) -> std::sync::MutexGuard<'_, Vec<u8>> {
        match &self.store {
            CpuStore::Owned(m) => lock_bytes(m),
            CpuStore::Mapped(_) | CpuStore::Paged { .. } | CpuStore::PagedExperts { .. } => {
                panic!("cpu backend: write to a read-only weight buffer")
            }
            #[cfg(test)]
            CpuStore::Unaligned { .. } => panic!("cpu backend: write to a read-only test buffer"),
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Buffer for CpuBuffer {
    fn len_bytes(&self) -> usize {
        match &self.store {
            CpuStore::Owned(m) => lock_bytes(m).len(),
            CpuStore::Mapped(t) => t.len(),
            CpuStore::Paged { nbytes, .. } | CpuStore::PagedExperts { nbytes, .. } => *nbytes,
            #[cfg(test)]
            CpuStore::Unaligned { len, .. } => *len,
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub fn cpu_buf(b: &dyn Buffer) -> &CpuBuffer {
    try_cpu_buf(b).expect("cpu backend: buffer is not a CpuBuffer (mixed backends?)")
}

/// [`cpu_buf`] for a buffer a caller handed in: `None` for another backend's.
pub fn try_cpu_buf(b: &dyn Buffer) -> Option<&CpuBuffer> {
    b.as_any().downcast_ref::<CpuBuffer>()
}

/// Check whether a graph binds one OWNED buffer to `held` and to any of `others`, for an op that
/// keeps `held` locked while it locks those. The second lock would deadlock on the first, with no
/// message: an owned buffer is a `std` mutex, which is not reentrant. Mapped and paged buffers
/// take no lock, so they are not compared.
pub fn check_relock(
    op: &str,
    held: (&str, &dyn Buffer),
    others: &[(&str, Option<&dyn Buffer>)],
) -> std::result::Result<(), String> {
    let owned_uid = |b: &dyn Buffer| {
        let b = cpu_buf(b);
        matches!(b.store, CpuStore::Owned(_)).then_some(b.uid)
    };
    let Some(uid) = owned_uid(held.1) else {
        return Ok(());
    };
    for (name, other) in others {
        if other.is_some_and(|o| owned_uid(o) == Some(uid)) {
            return Err(format!(
                "cpu {op}: {} and {name} are bound to the same owned buffer, which the op would \
                 lock twice at once (a deadlock); bind each to its own buffer",
                held.0
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "buffer_tests.rs"]
mod tests;
