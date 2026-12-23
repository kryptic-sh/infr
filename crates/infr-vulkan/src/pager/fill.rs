//! Filling free expert slots ahead of use: the reader thread and its queue.

use super::*;

/// The background fill reader's staging buffer, in bytes: as many experts read and not yet
/// copied into the arena as fit in it, and never fewer than one. It bounds the memory filling
/// uses and how far the reader runs ahead of the forwards that admit what it read.
pub const FILL_AHEAD_BYTES: usize = 64 << 20;

/// How many experts of `slot_bytes` the fill staging buffer holds: as many as fit in
/// [`FILL_AHEAD_BYTES`], and never fewer than one, so that an expert larger than that is still
/// filled rather than never requested.
pub(super) fn fill_slot_count(slot_bytes: usize) -> usize {
    (FILL_AHEAD_BYTES / slot_bytes.max(1)).max(1)
}

/// Where the background reader takes one fill's bytes from (see [`ExpertBytes`]).
pub(super) enum FillFrom {
    /// The layer's whole bank in memory or mapped; the expert starts at `offset`.
    Bank {
        bank: Arc<dyn AsRef<[u8]> + Send + Sync>,
        offset: usize,
    },
    /// The pool's tier below, read through [`HostPager::read`].
    Host(Arc<HostPager>),
}

/// One expert the reader is asked for: block `id` (of the layer whose experts start at block
/// `layer`) in pool `pool`, `len` bytes.
pub(super) struct FillJob {
    pub(super) pool: usize,
    pub(super) layer: u32,
    pub(super) id: BlockId,
    pub(super) len: usize,
    pub(super) from: FillFrom,
}

/// One expert the reader has read into staging slot `slot`, or failed to.
pub(super) struct FillReady {
    pub(super) pool: usize,
    pub(super) layer: u32,
    pub(super) id: BlockId,
    pub(super) slot: usize,
    pub(super) read: Result<()>,
}

/// The queue between [`MoePagerSession`] and its reader thread.
#[derive(Default)]
pub(super) struct FillQueue {
    pub(super) jobs: std::collections::VecDeque<FillJob>,
    pub(super) ready: Vec<FillReady>,
    /// Staging slots that hold nothing anyone needs: neither a read in progress, nor a ready
    /// expert, nor bytes a recorded copy has yet to read.
    pub(super) free: Vec<usize>,
    stop: bool,
    /// The reader last went to sleep with jobs queued and no free slot — waiting for a release.
    /// Lets a unit test see that it waits for a held slot instead of guessing with a sleep.
    #[cfg(test)]
    pub(super) starved: bool,
}

pub(super) struct FillShared {
    queue: Mutex<FillQueue>,
    /// Signalled when a job is queued, a slot is freed, or the reader is told to stop.
    wake: std::sync::Condvar,
}

/// The mapped memory [`FillReader`] reads experts into.
pub(super) enum FillMemory {
    /// A host-visible buffer the arena copies read from ([`FillReader::buffer`]).
    Gpu(Box<dyn Buffer>),
    /// Plain host memory, for the reader's unit tests, which have no device.
    #[cfg(test)]
    Host(Vec<std::cell::UnsafeCell<u8>>),
}

impl FillMemory {
    /// The first byte, and the whole extent in bytes.
    pub(super) fn extent(&self) -> Result<(*mut u8, usize)> {
        match self {
            Self::Gpu(b) => {
                let p = as_vk_buf(b.as_ref())?
                    .mapped_ptr()
                    .ok_or_else(|| be("moe pager: fill staging buffer is not mapped"))?;
                Ok((p, b.len_bytes()))
            }
            #[cfg(test)]
            Self::Host(v) => Ok((std::cell::UnsafeCell::raw_get(v.as_ptr()), v.len())),
        }
    }
}

/// The fill staging memory's first byte, handed to the reader thread.
struct SlotBase(*mut u8);

// SAFETY: only the reader thread dereferences it, and only for a slot it holds exclusively (see
// `FillReader::run`); the memory it points into is owned by the `FillReader`, which joins that
// thread before freeing it.
unsafe impl Send for SlotBase {}

/// The background thread that reads fills' bytes straight into a mapped staging buffer, so that a
/// forward neither reads nor copies them: it records one buffer-to-arena copy per expert. The
/// reader holds the sources it reads from (bank `Arc`s, the tier below), never the session or the
/// device; it owns the staging memory, and its `Drop` stops and joins the thread before that
/// memory is freed.
///
/// Every call from the session side answers `None` (or `false`) once the thread has ended or
/// poisoned the queue's lock: the caller then turns fills off, and nothing waits on a dead reader.
pub(super) struct FillReader {
    pub(super) shared: Arc<FillShared>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Freed after the thread is joined: `Drop` below runs before the fields drop.
    pub(super) memory: FillMemory,
    pub(super) slot_bytes: usize,
    pub(super) n_slots: usize,
}

impl FillReader {
    /// Start a reader over `memory`, which must hold `n_slots` slots of `slot_bytes`.
    pub(super) fn spawn(memory: FillMemory, slot_bytes: usize, n_slots: usize) -> Result<Self> {
        let (base, len) = memory.extent()?;
        if n_slots == 0 || slot_bytes.checked_mul(n_slots).is_none_or(|n| n > len) {
            return Err(be(format!(
                "moe pager: a {len}-byte fill staging buffer cannot hold {n_slots} x {slot_bytes} B"
            )));
        }
        let shared = Arc::new(FillShared {
            queue: Mutex::new(FillQueue {
                free: (0..n_slots).collect(),
                ..FillQueue::default()
            }),
            wake: std::sync::Condvar::new(),
        });
        let worker = Arc::clone(&shared);
        let base = SlotBase(base);
        let thread = std::thread::Builder::new()
            .name("infr-moe-fill".into())
            .spawn(move || Self::run(&worker, base, slot_bytes))
            .map_err(|e| be(format!("moe pager: fill reader thread not started: {e}")))?;
        Ok(Self {
            shared,
            thread: Some(thread),
            memory,
            slot_bytes,
            n_slots,
        })
    }

    fn run(shared: &FillShared, base: SlotBase, slot_bytes: usize) {
        loop {
            let (job, slot) = {
                let Ok(mut q) = shared.queue.lock() else {
                    return;
                };
                loop {
                    if q.stop {
                        return;
                    }
                    if !q.jobs.is_empty() && !q.free.is_empty() {
                        let job = q.jobs.pop_front().expect("checked non-empty");
                        break (job, q.free.pop().expect("checked non-empty"));
                    }
                    #[cfg(test)]
                    {
                        q.starved = !q.jobs.is_empty();
                    }
                    q = match shared.wake.wait(q) {
                        Ok(q) => q,
                        Err(_) => return,
                    };
                    #[cfg(test)]
                    {
                        q.starved = false;
                    }
                }
            };
            let read = if job.len > slot_bytes {
                Err(be(format!(
                    "moe pager: a {}-byte expert does not fit a {slot_bytes}-byte fill slot",
                    job.len
                )))
            } else {
                // SAFETY: `slot` came off the free list under the lock, so this thread is its only
                // holder: the session returns a slot to the list only once no recorded copy will
                // read it again, and this thread hands it on (in `ready`) only after this write
                // ends. The slot lies inside the memory `spawn` checked, which outlives this
                // thread: the owning `FillReader` joins it before freeing the memory.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(base.0.add(slot * slot_bytes), job.len)
                };
                match &job.from {
                    FillFrom::Bank { bank, offset } => expert_bytes(bank)
                        .get(*offset..*offset + job.len)
                        .map(|src| dst.copy_from_slice(src))
                        .ok_or_else(|| be("moe pager: fill past the end of its layer's bank")),
                    FillFrom::Host(host) => host.read(job.id, dst).map(|_| ()),
                }
            };
            let Ok(mut q) = shared.queue.lock() else {
                return;
            };
            q.ready.push(FillReady {
                pool: job.pool,
                layer: job.layer,
                id: job.id,
                slot,
                read,
            });
        }
    }

    /// The queue, unless the reader has ended (a panic) or poisoned it.
    pub(super) fn queue(&self) -> Option<std::sync::MutexGuard<'_, FillQueue>> {
        if self.thread.as_ref().is_none_or(|t| t.is_finished()) {
            return None;
        }
        self.shared.queue.lock().ok()
    }

    /// The staging buffer the arena copies read from; `None` in the unit tests' host memory.
    pub(super) fn buffer(&self) -> Option<&dyn Buffer> {
        match &self.memory {
            FillMemory::Gpu(b) => Some(b.as_ref()),
            #[cfg(test)]
            FillMemory::Host(_) => None,
        }
    }

    /// Queue `jobs` for reading.
    pub(super) fn post(&self, jobs: Vec<FillJob>) -> bool {
        let Some(mut q) = self.queue() else {
            return false;
        };
        q.jobs.extend(jobs);
        drop(q);
        self.shared.wake.notify_all();
        true
    }

    /// Take back every queued job the reader has not started.
    pub(super) fn cancel_queued(&self) -> Option<Vec<FillJob>> {
        Some(self.queue()?.jobs.drain(..).collect())
    }

    /// Take every read the reader has finished.
    pub(super) fn take_ready(&self) -> Option<Vec<FillReady>> {
        Some(std::mem::take(&mut self.queue()?.ready))
    }

    /// Return staging slots whose bytes nothing will read again. Each must be held — taken by
    /// the reader and not released since — which debug builds check.
    pub(super) fn release(&self, slots: impl IntoIterator<Item = usize>) -> bool {
        let Some(mut q) = self.queue() else {
            return false;
        };
        for slot in slots {
            debug_assert!(
                slot < self.n_slots && !q.free.contains(&slot),
                "fill staging slot {slot} released while not held"
            );
            q.free.push(slot);
        }
        drop(q);
        self.shared.wake.notify_all();
        true
    }
}

impl Drop for FillReader {
    fn drop(&mut self) {
        // Poison-tolerant: the reader may have died holding the lock, and stopping must not panic.
        self.shared
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stop = true;
        self.shared.wake.notify_all();
        if let Some(t) = self.thread.take() {
            // A reader that panicked was reported when the session found it gone
            // (`MoePagerSession::fill_reader_died`); joining is all that is left to do with it.
            let _panicked = t.join().is_err();
        }
    }
}

/// A background fill reader [`MoePagerSession::end_forward`] stopped using. Dropping it stops the
/// reader thread, waiting for a read in progress, and then frees its staging memory — so drop it
/// once the session's lock is released.
#[must_use = "dropping it waits for the reader; drop it outside the session's lock"]
pub struct StoppedFillReader(
    #[expect(dead_code, reason = "held only for its drop, which joins the reader")]
    pub(super)  Option<FillReader>,
);

/// [`MoePagerSession`]'s background filling — see [`MoePagerSession::request_fills`].
#[derive(Default)]
pub(super) struct Fills {
    /// Started by the first request; stopped by a forward that asked for nothing
    /// ([`MoePagerSession::end_forward`]).
    pub(super) reader: Option<FillReader>,
    /// Filling is off for the rest of the session — the reader died, or could not be started —
    /// which was reported once.
    pub(super) off: bool,
    /// `(pool, block)` of every job posted to the reader and not yet taken back.
    pub(super) in_flight: std::collections::HashSet<(usize, BlockId)>,
    /// Per layer, keyed by its first block id (`ExpertSource::layer_base`).
    pub(super) layers: HashMap<u32, LayerFill>,
    /// Staging slots whose arena copy went into recording `.0` (a `Recorder::serial`), held until
    /// that recording is known to have completed ([`MoePagerSession::fills_copied`]) or never to
    /// run ([`MoePagerSession::forget_unsubmitted`]).
    pub(super) staged: Vec<(u64, usize)>,
    /// Whether a layer asked for fills since the last [`MoePagerSession::end_forward`].
    pub(super) asked: bool,
}

/// One layer's fill state.
#[derive(Default)]
pub(super) struct LayerFill {
    /// [`MoePagerSession::demand_misses`] at this layer's previous request — the demand gate.
    pub(super) quiet: Option<u64>,
    /// The next local expert id a request looks at: every one before it was resident or asked
    /// for when a request passed it, unless a cancel moved the cursor back.
    pub(super) cursor: u32,
    /// This layer's jobs in [`Fills::in_flight`].
    pub(super) in_flight: usize,
}
