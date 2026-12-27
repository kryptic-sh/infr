//! Command buffers on lease, and the queue they are submitted to.
//!
//! A [`PoolBuffer`] is one command pool with one primary command buffer and the fence its submits
//! signal, held by one user at a time, which is what Vulkan's external synchronisation of a pool
//! asks for: everything that changes the pool or records into its buffer goes through
//! `&mut PoolBuffer` or through the handle [`PoolBuffer::begin`] returns, and the type is not
//! `Sync`. A [`CmdLease`] is one with the backend it came from, which it keeps alive; dropping it
//! hands the pool back to [`CmdPools`]. After warm-up taking one creates no Vulkan object and
//! allocates nothing.
//!
//! A submitted buffer is PENDING until this module has seen a wait that covers the submit succeed:
//! [`PoolBuffer::wait`], [`CmdLease::submit_and_wait`] or [`wait_idle`]. A pending buffer refuses
//! [`PoolBuffer::begin`]. One given back while pending is waited for first, for at most the
//! backend's bound. On a backend a failed wait has poisoned, nothing is handed out or back.
//!
//! The handle [`PoolBuffer::begin`] returns is a `Copy` value, so no type ties it to its buffer.
//! It is good until the buffer is begun again or given back. A user may keep it only beside the
//! lease it came from, in the same struct or the same function, and replaces or drops the two
//! together.
//!
//! [`Queue`]'s lock covers one `vkQueueSubmit` call, never a wait, and a wait on a buffer's own
//! fence takes no lock at all. A queue-idle wait takes the lock of the backend's wait fence
//! (`VulkanShared::submit_wait`), then [`Queue`]'s.
//!
//! Dropping a pending [`CmdLease`] waits, so why that cannot deadlock. The wait takes the two
//! locks above at most, on a failure the lock of the list of recent segments, and the pool list's
//! afterwards. None of them is held around code that drops a lease: the wait fence's lock lives
//! inside `submit_wait`, [`Queue`]'s inside one submit or in a [`QueueHold`], the other two around
//! list updates. A thread that has a [`QueueHold`] is refused every wait of a lease, so one it
//! drops while pending is leaked and reported. Whatever else the dropping thread holds (a
//! replay's lock, a pager's) no wait takes, so no cycle closes. The wait is
//! bounded, so such a lock is held that long at most. It does not panic: a drop during an unwind
//! returns too.

use ash::vk;
use infr_core::error::{Result, backend as be};
use std::cell::{Cell, RefCell};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use crate::VulkanShared;

/// How many pools [`CmdPools`] keeps for reuse beyond the segments of the largest recording made
/// ([`CmdPools::keep_for_recording`]); one given back past that is destroyed. Above what a forward
/// holds at once: its pipelined segments and the ones it cut itself.
pub const MAX_IDLE_POOLS: usize = 64;

/// A lock whose holder cannot leave its data half changed, so a panic elsewhere is no reason to
/// refuse it.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

thread_local! {
    /// The queues this thread has a [`QueueHold`] on.
    static HELD_QUEUES: RefCell<Vec<*const Queue>> = const { RefCell::new(Vec::new()) };
}

#[cfg(test)]
thread_local! {
    /// How many more queue submits on this thread go through before one fails as out of device
    /// memory, without reaching the queue (`None`: none is planted).
    pub(crate) static TEST_SUBMITS_LEFT: Cell<Option<usize>> = const { Cell::new(None) };
}

/// The timeline semaphores one submit waits on and signals, each with its value. A wait holds the
/// batch's transfers back.
#[derive(Clone, Copy, Default)]
pub struct Semaphores<'a> {
    pub(crate) wait: &'a [(vk::Semaphore, u64)],
    pub(crate) signal: &'a [(vk::Semaphore, u64)],
}

/// The device's queue.
pub struct Queue(Mutex<vk::Queue>);

impl Queue {
    pub(crate) fn new(queue: vk::Queue) -> Self {
        Self(Mutex::new(queue))
    }

    fn held_here(&self) -> bool {
        // A thread tearing down has lost the list, and holds nothing any more.
        HELD_QUEUES
            .try_with(|held| held.borrow().contains(&std::ptr::from_ref(self)))
            .unwrap_or(false)
    }

    /// The error for a thread that would wait on a lock it has itself.
    fn refuse_if_held(&self) -> Result<()> {
        if self.held_here() {
            return Err(be(
                "this thread holds the queue: it can neither submit nor wait",
            ));
        }
        Ok(())
    }

    fn lock(&self) -> MutexGuard<'_, vk::Queue> {
        debug_assert!(!self.held_here(), "this thread already holds the queue");
        lock(&self.0)
    }

    /// Signal `fence` once everything submitted before has completed: a submit of no batches.
    ///
    /// # Safety
    ///
    /// `fence` is an unsignalled fence of `device` that no pending submit signals.
    pub(crate) unsafe fn submit_fence(
        &self,
        device: &ash::Device,
        fence: vk::Fence,
    ) -> std::result::Result<(), vk::Result> {
        let queue = self.lock();
        // SAFETY: the lock is the queue's external synchronisation; no batch names anything, and
        // the fence is the caller's.
        unsafe { device.queue_submit(*queue, &[], fence) }
    }

    /// Keep every submit out, for a call that needs the queue to itself (`vkDeviceWaitIdle`).
    pub(crate) fn hold(&self) -> QueueHold<'_> {
        let guard = self.lock();
        let _ = HELD_QUEUES.try_with(|held| held.borrow_mut().push(std::ptr::from_ref(self)));
        QueueHold { queue: self, guard }
    }
}

/// [`Queue`] held against every submit. A lease's submit and wait by its holder are refused with
/// an error, and a pending [`CmdLease`] it drops is leaked. Nothing else refuses the holder, which
/// calls no wait of the backend's. A leak keeps the command buffer only: the backend stays
/// healthy, so what that buffer uses is freed by its owners as ever, and a holder has drained the
/// queue before it drops any of it.
pub struct QueueHold<'a> {
    queue: &'a Queue,
    #[expect(dead_code, reason = "held only to keep the queue locked")]
    guard: MutexGuard<'a, vk::Queue>,
}

impl Drop for QueueHold<'_> {
    fn drop(&mut self) {
        let queue = std::ptr::from_ref(self.queue);
        let _ = HELD_QUEUES.try_with(|held| held.borrow_mut().retain(|&q| q != queue));
    }
}

/// One pool, its command buffer and its fence.
#[derive(Clone, Copy)]
struct Slot {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

#[derive(Default)]
struct Lists {
    /// Every pool that exists, for [`CmdPools::destroy`].
    all: Vec<Slot>,
    /// Slots to hand out, at most `keep`.
    idle: Vec<Slot>,
    /// The most pools that have existed at once.
    peak: usize,
    /// Pools created so far, the destroyed ones included.
    #[cfg(test)]
    created: usize,
    /// The most slots [`CmdPools::put`] keeps idle.
    keep: usize,
    /// Pools never to be handed out again, their wait having failed.
    leaked: usize,
}

/// Every command pool of one device.
pub struct CmdPools {
    device: ash::Device,
    queue_family_index: u32,
    lists: Mutex<Lists>,
}

impl CmdPools {
    pub(crate) fn new(device: ash::Device, queue_family_index: u32) -> Self {
        Self {
            device,
            queue_family_index,
            lists: Mutex::new(Lists {
                idle: Vec::with_capacity(MAX_IDLE_POOLS),
                keep: MAX_IDLE_POOLS,
                ..Lists::default()
            }),
        }
    }

    fn take(&self) -> Result<Slot> {
        if let Some(slot) = lock(&self.lists).idle.pop() {
            return Ok(slot);
        }
        let slot = self.create()?;
        let lists = &mut *lock(&self.lists);
        lists.all.push(slot);
        #[cfg(test)]
        {
            lists.created += 1;
        }
        if lists.all.len() > lists.peak {
            lists.peak = lists.all.len();
            tracing::debug!("command pools: {} at once, a new peak", lists.peak);
        }
        Ok(slot)
    }

    fn create(&self) -> Result<Slot> {
        // SAFETY: `device` is live: it is destroyed after these pools, by the owner of both. The
        // create info is a temporary.
        let pool = unsafe {
            self.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family_index),
                None,
            )
        }
        .map_err(|e| be(format!("create_command_pool: {e}")))?;
        let parts = || -> Result<(vk::CommandBuffer, vk::Fence)> {
            // SAFETY: `pool` was just made and no other thread has its handle.
            let cmd = unsafe {
                self.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }
            .map_err(|e| be(format!("allocate_command_buffers: {e}")))?[0];
            // SAFETY: the create info is a temporary.
            let fence = unsafe {
                self.device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            }
            .map_err(|e| be(format!("create fence: {e}")))?;
            Ok((cmd, fence))
        };
        match parts() {
            Ok((cmd, fence)) => Ok(Slot { pool, cmd, fence }),
            Err(e) => {
                // SAFETY: nothing of this pool was submitted and no other thread has its handle.
                unsafe { self.device.destroy_command_pool(pool, None) };
                Err(e)
            }
        }
    }

    /// Make room to keep the `segments` of a recording for the next one, beside the rest.
    pub(crate) fn keep_for_recording(&self, segments: usize) {
        let lists = &mut *lock(&self.lists);
        lists.keep = lists.keep.max(segments + MAX_IDLE_POOLS);
        lists.idle.reserve(lists.keep - lists.idle.len());
    }

    /// Keep `slot`, which nothing holds and nothing is pending on, for the next [`Self::take`].
    fn put(&self, slot: Slot) {
        let lists = &mut *lock(&self.lists);
        if lists.idle.len() < lists.keep {
            lists.idle.push(slot);
            return;
        }
        lists.all.retain(|s| s.pool != slot.pool);
        // SAFETY: the caller gave the slot up, and no submit of it is pending.
        unsafe { self.destroy_slot(slot) };
    }

    /// # Safety
    ///
    /// Nothing holds `slot` and no submit of it is pending.
    unsafe fn destroy_slot(&self, slot: Slot) {
        // SAFETY: the caller's.
        unsafe {
            self.device.destroy_fence(slot.fence, None);
            self.device.destroy_command_pool(slot.pool, None);
        }
    }

    /// Destroy every pool that exists.
    ///
    /// # Safety
    ///
    /// The queue has been waited idle, and no buffer of these pools is used again. Every
    /// [`PoolBuffer`] has been given back; a [`CmdLease`] keeps its backend alive, so none is left
    /// when the backend drops.
    pub(crate) unsafe fn destroy(&self) {
        let lists = std::mem::take(&mut *lock(&self.lists));
        // The owner calls this on a healthy backend only, so a pool that is neither idle nor
        // leaked on purpose was never given back. Not during an unwind, which it would abort.
        debug_assert!(
            std::thread::panicking() || lists.idle.len() + lists.leaked == lists.all.len(),
            "a command buffer was not released"
        );
        for slot in lists.all {
            // SAFETY: the caller's.
            unsafe { self.destroy_slot(slot) };
        }
    }
}

/// A pool and its command buffer, without the backend: [`CmdLease`] adds that, and hands the pool
/// back when it is dropped. Dropping a `PoolBuffer` on its own does not give the pool back, which
/// [`CmdPools::destroy`] reports in a debug build. Every method takes the backend it was acquired
/// from.
pub struct PoolBuffer {
    slot: Slot,
    /// The device it was acquired from, which every method's backend has to be.
    device: vk::Device,
    /// Between [`Self::begin`] and [`Self::end`].
    recording: bool,
    /// Ended and not begun again: what a submit needs.
    executable: bool,
    /// Begun with `SIMULTANEOUS_USE`.
    resubmittable: bool,
    /// Submitted since it was begun.
    spent: Cell<bool>,
    /// A submit signals `slot.fence` and no wait has seen it.
    fenced: Cell<bool>,
    /// A submit since then signals no fence of this buffer's: only an idle queue covers it.
    unfenced: Cell<bool>,
}

impl PoolBuffer {
    /// A buffer nothing else holds: an idle one, or a new one when there is none.
    #[must_use = "dropping it keeps the pool out until `CmdPools::destroy`"]
    pub(crate) fn acquire(shared: &VulkanShared) -> Result<Self> {
        shared.live()?;
        Ok(Self {
            slot: shared.cmd_pools.take()?,
            device: shared.device.handle(),
            recording: false,
            executable: false,
            resubmittable: false,
            spent: Cell::new(false),
            fenced: Cell::new(false),
            unfenced: Cell::new(false),
        })
    }

    fn pending(&self) -> bool {
        self.fenced.get() || self.unfenced.get()
    }

    fn covered(&self) {
        self.fenced.set(false);
        self.unfenced.set(false);
    }

    fn check_backend(&self, shared: &VulkanShared) {
        debug_assert!(
            shared.device.handle() == self.device,
            "a command buffer used with another backend"
        );
    }

    /// Reset the pool, keeping its memory, and open the buffer for recording. See the module doc
    /// for who may keep the handle. Refused while pending.
    pub(crate) fn begin(
        &mut self,
        shared: &VulkanShared,
        flags: vk::CommandBufferUsageFlags,
    ) -> Result<vk::CommandBuffer> {
        self.check_backend(shared);
        if self.pending() {
            return Err(be("a pending command buffer cannot be begun again"));
        }
        self.recording = false;
        self.executable = false;
        let device = &shared.device;
        // SAFETY: `&mut self` is the only way to this pool, and no submit of it is pending.
        unsafe { device.reset_command_pool(self.slot.pool, vk::CommandPoolResetFlags::empty()) }
            .map_err(|e| be(format!("reset_command_pool: {e}")))?;
        // SAFETY: the reset left the buffer in the initial state, and `&mut self` is the only way
        // to its pool.
        unsafe {
            device.begin_command_buffer(
                self.slot.cmd,
                &vk::CommandBufferBeginInfo::default().flags(flags),
            )
        }
        .map_err(|e| be(format!("begin_command_buffer: {e}")))?;
        self.recording = true;
        self.resubmittable = flags.contains(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
        self.spent.set(false);
        Ok(self.slot.cmd)
    }

    /// End the recording [`Self::begin`] opened, with the barrier that makes its writes visible to
    /// the host (`crate::end_for_host`).
    pub(crate) fn end(&mut self, shared: &VulkanShared) -> Result<()> {
        self.check_backend(shared);
        if !std::mem::replace(&mut self.recording, false) {
            return Err(be("no recording to end"));
        }
        // SAFETY: `recording` says the buffer is in the recording state, its pool is of this
        // device's queue family, and `&mut self` is the only way to it.
        unsafe { crate::end_for_host(&shared.device, self.slot.cmd) }
            .map_err(|e| be(format!("end cmd: {e}")))?;
        self.executable = true;
        Ok(())
    }

    /// Whether the buffer may be submitted `copies` times in one batch now: ended, and, for more
    /// than one copy or any submit after the first since it was begun, `SIMULTANEOUS_USE`.
    fn may_submit(&self, copies: usize) -> bool {
        self.executable && (self.resubmittable || (copies == 1 && !self.spent.get()))
    }

    /// One submit of the buffer `copies` times in one batch through the queue, marking it pending:
    /// signalling its own fence when `fenced`. `what` names the work in an error. Returns when it
    /// was handed to the queue, the wait for the queue's lock over.
    ///
    /// # Safety
    ///
    /// As [`Self::submit`].
    unsafe fn submit_copies(
        &self,
        shared: &VulkanShared,
        copies: usize,
        sync: Semaphores<'_>,
        fenced: bool,
        what: &dyn Fn() -> String,
    ) -> Result<Instant> {
        self.check_backend(shared);
        shared.live()?;
        shared.submit_queue.refuse_if_held()?;
        // Its fence cannot be reset while an earlier submit will signal it.
        if !self.may_submit(copies) || (fenced && self.fenced.get()) {
            return Err(be(format!(
                "{}: not a command buffer that can be submitted now",
                what()
            )));
        }
        let fence = if fenced {
            // SAFETY: no pending submit signals the fence (checked above).
            if let Err(e) = unsafe { shared.device.reset_fences(&[self.slot.fence]) } {
                return Err(if e == vk::Result::ERROR_DEVICE_LOST {
                    shared.device_lost(&format!("resetting the fence for {}", what()))
                } else {
                    be(format!("reset the fence for {}: {e}", what()))
                });
            }
            self.slot.fence
        } else {
            vk::Fence::null()
        };
        // No allocation for the one copy a decode step submits.
        let many;
        let cmds: &[vk::CommandBuffer] = if copies == 1 {
            std::slice::from_ref(&self.slot.cmd)
        } else {
            many = vec![self.slot.cmd; copies];
            &many
        };
        // Empty lists allocate nothing.
        let waits: Vec<vk::Semaphore> = sync.wait.iter().map(|w| w.0).collect();
        let wait_values: Vec<u64> = sync.wait.iter().map(|w| w.1).collect();
        let stages = vec![vk::PipelineStageFlags::TRANSFER; waits.len()];
        let signals: Vec<vk::Semaphore> = sync.signal.iter().map(|s| s.0).collect();
        let signal_values: Vec<u64> = sync.signal.iter().map(|s| s.1).collect();
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&signal_values);
        let mut submit = vk::SubmitInfo::default()
            .command_buffers(cmds)
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&stages)
            .signal_semaphores(&signals);
        // A device without timeline semaphores has no such structure to accept.
        if !waits.is_empty() || !signals.is_empty() {
            submit = submit.push_next(&mut timeline);
        }
        let (result, submitted) = {
            let queue = shared.submit_queue.lock();
            let submitted = Instant::now();
            #[cfg(test)]
            let planted = TEST_SUBMITS_LEFT.with(|left| {
                let fail = left.get() == Some(0);
                left.set(left.get().and_then(|n| n.checked_sub(1)));
                fail
            });
            #[cfg(not(test))]
            let planted = false;
            let result = if planted {
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            } else {
                // SAFETY: the lock is the queue's external synchronisation; `cmds` is this buffer,
                // ended and allowed to be submitted (`may_submit`); the fence is null or this
                // buffer's own, just reset; what was recorded and the semaphores are the caller's.
                unsafe { shared.device.queue_submit(*queue, &[submit], fence) }
            };
            (result, submitted)
        };
        // A lost device may hold what it reports as failed.
        if matches!(result, Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST)) {
            self.spent.set(true);
            if fenced {
                // The fence's signal covers everything submitted before it.
                self.fenced.set(true);
                self.unfenced.set(false);
            } else {
                self.unfenced.set(true);
            }
        }
        result
            .map(|()| submitted)
            .map_err(|e| shared.submit_failed(e, &what()))
    }

    /// Submit the ended buffer with `sync`, signalling its own fence. It is pending from here.
    ///
    /// # Safety
    ///
    /// Everything recorded into the buffer (buffers, pipelines, descriptor and query pools) stays
    /// alive until a wait has covered this submit, or for ever on a poisoned backend. The
    /// semaphores of `sync` live as long, and the signal of each value waited for has already been
    /// submitted: a drop of this buffer waits for the submit, and would wait for a signal its own
    /// thread had yet to send.
    pub(crate) unsafe fn submit(
        &self,
        shared: &VulkanShared,
        sync: Semaphores<'_>,
        what: &dyn Fn() -> String,
    ) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.submit_copies(shared, 1, sync, true, what) }.map(|_| ())
    }

    /// Wait for the last submit: on its fence, or for the queue to go idle when it had none.
    pub(crate) fn wait(&self, shared: &VulkanShared, what: &dyn Fn() -> String) -> Result<()> {
        self.check_backend(shared);
        if !self.pending() {
            return Ok(());
        }
        shared.submit_queue.refuse_if_held()?;
        if self.unfenced.get() {
            shared.wait_queue_idle(what)?;
        } else {
            shared.wait_fences(&[self.slot.fence], what)?;
        }
        self.covered();
        Ok(())
    }

    /// Hand the pool back, waiting first if it is pending. It is leaked instead on a poisoned
    /// backend, and when the wait fails or is refused. Does not panic.
    fn give_back(&self, shared: &VulkanShared) {
        let waited = self.wait(shared, &|| "a command buffer being given back".to_string());
        if waited.is_err() || shared.poisoned() {
            if let Err(e) = waited {
                tracing::error!("[infr] a pending command buffer is leaked: {e}");
            }
            lock(&shared.cmd_pools.lists).leaked += 1;
            return;
        }
        shared.cmd_pools.put(self.slot);
    }
}

/// A [`PoolBuffer`] with the backend it came from, which it keeps alive. Dropping it hands the
/// pool back, after a bounded wait when it is pending.
pub struct CmdLease {
    buf: PoolBuffer,
    shared: Arc<VulkanShared>,
}

impl CmdLease {
    #[must_use = "the lease is the only way to its command buffer"]
    pub(crate) fn acquire(shared: &Arc<VulkanShared>) -> Result<Self> {
        Ok(Self {
            buf: PoolBuffer::acquire(shared)?,
            shared: Arc::clone(shared),
        })
    }

    /// [`PoolBuffer::begin`].
    pub(crate) fn begin(
        &mut self,
        flags: vk::CommandBufferUsageFlags,
    ) -> Result<vk::CommandBuffer> {
        self.buf.begin(&self.shared, flags)
    }

    /// [`PoolBuffer::end`].
    pub(crate) fn end(&mut self) -> Result<()> {
        self.buf.end(&self.shared)
    }

    /// [`PoolBuffer::submit`].
    ///
    /// # Safety
    ///
    /// As [`PoolBuffer::submit`].
    pub(crate) unsafe fn submit(
        &self,
        sync: Semaphores<'_>,
        what: &dyn Fn() -> String,
    ) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.buf.submit(&self.shared, sync, what) }
    }

    /// [`Self::submit`] signalling no fence, for a segment a later submit's wait or [`wait_idle`]
    /// covers. Returns when it was handed to the queue.
    ///
    /// # Safety
    ///
    /// As [`PoolBuffer::submit`].
    pub(crate) unsafe fn submit_unfenced(&self, what: &dyn Fn() -> String) -> Result<Instant> {
        // SAFETY: the caller's.
        unsafe {
            self.buf
                .submit_copies(&self.shared, 1, Semaphores::default(), false, what)
        }
    }

    /// Submit the ended buffer `copies` times in one batch, signalling its own fence, and wait for
    /// it. Returns when it was handed to the queue.
    ///
    /// # Safety
    ///
    /// As [`PoolBuffer::submit`].
    pub(crate) unsafe fn submit_and_wait(
        &self,
        copies: usize,
        what: &dyn Fn() -> String,
    ) -> Result<Instant> {
        // SAFETY: the caller's.
        let submitted = unsafe {
            self.buf
                .submit_copies(&self.shared, copies, Semaphores::default(), true, what)?
        };
        self.buf.wait(&self.shared, what)?;
        Ok(submitted)
    }

    /// [`PoolBuffer::wait`].
    pub(crate) fn wait(&self, what: &dyn Fn() -> String) -> Result<()> {
        self.buf.wait(&self.shared, what)
    }
}

impl Drop for CmdLease {
    fn drop(&mut self) {
        self.buf.give_back(&self.shared);
    }
}

/// Wait for the queue to go idle; on success none of `leases`, which are of `shared`, is pending.
pub fn wait_idle(
    shared: &VulkanShared,
    leases: &[&CmdLease],
    what: &dyn Fn() -> String,
) -> Result<()> {
    if leases
        .iter()
        .any(|l| !std::ptr::eq(Arc::as_ptr(&l.shared), shared))
    {
        return Err(be("a command buffer of another backend"));
    }
    shared.submit_queue.refuse_if_held()?;
    shared.wait_queue_idle(what)?;
    for lease in leases {
        lease.buf.covered();
    }
    Ok(())
}

#[cfg(test)]
impl CmdPools {
    /// Pools that exist.
    pub(crate) fn live(&self) -> usize {
        lock(&self.lists).all.len()
    }

    /// Pools ever created.
    pub(crate) fn created(&self) -> usize {
        lock(&self.lists).created
    }

    /// Slots waiting to be handed out.
    pub(crate) fn idle(&self) -> usize {
        lock(&self.lists).idle.len()
    }
}

#[cfg(test)]
#[path = "lease_tests.rs"]
mod tests;
