//! A submitted segment not yet waited for, and the accounting of its GPU time once it completes.

use super::*;

/// A submitted-but-unwaited segment from [`Recorder::finish_nowait`]: holds its command buffer's
/// lease plus the transient objects (descriptor pools) that must outlive GPU execution.
/// [`Self::wait`] blocks on the submit's fence and releases everything; `Drop` does the same
/// (best-effort) so an error path can never free a command buffer the GPU still owns.
pub struct PendingSegment {
    /// The GPU time of a segment `finish_nowait` already drained (a profiling recorder degrades
    /// to the blocking finish), which `wait_timed` then reports; `None` otherwise.
    pub(super) drained_gpu_ns: Option<u64>,
    pub(super) shared: std::sync::Arc<crate::VulkanShared>,
    /// `None` = already drained (the profiling degrade path in `finish_nowait`, or after `wait`).
    pub(super) lease: Option<CmdLease>,
    pub(super) pools: Vec<vk::DescriptorPool>,
    /// The recorder's `seg_query_pool`, read and returned to [`VulkanShared::stamp_query_pools`]
    /// once the fence signals.
    pub(super) seg_query_pool: crate::shared::StampQueryPool,
    /// The recorder's timed dispatches, read into the work estimate once the fence signals.
    pub(super) watch: WatchStamps,
    /// The estimated work recorded into this command buffer, set against its GPU time once the
    /// fence signals.
    pub(super) work: crate::work::SegmentWork,
    /// Command buffers the same recorder submitted before this one ([`Recorder::rollover`]) and
    /// has not waited for, oldest first: waited before this one, which holds the descriptor pools
    /// they use.
    pub(super) earlier: Vec<Self>,
    /// Dispatches in every command buffer the same recorder submitted before this one, waited
    /// for or not.
    pub(super) earlier_dispatches: usize,
    /// Dispatches this segment carried — the submit splitter sums them across a forward to feed
    /// `VulkanBackend::observe_forward` — and its first and last kernel, for a failed wait.
    pub(super) desc: SubmitDesc,
    /// Its id among the segments a later failure reports (`VulkanShared::note_segment_submitted`).
    pub(super) recent: u64,
}

impl PendingSegment {
    /// Dispatches recorded into this segment's command buffer, and into those the same recorder
    /// submitted before it.
    pub fn dispatches(&self) -> usize {
        self.desc.dispatches + self.earlier_dispatches
    }
}

impl PendingSegment {
    /// Block until the segment's GPU work completes, then release its transient objects.
    pub fn wait(mut self) -> Result<()> {
        self.drain().map(|_| ())
    }

    /// [`Self::wait`], returning this segment's own GPU time in nanoseconds (not that of the
    /// earlier segments its recorder rolled over), as [`Recorder::finish_timed`] does: `None`
    /// for an untimed segment.
    pub fn wait_timed(mut self) -> Result<Option<u64>> {
        self.drain()
    }

    fn drain(&mut self) -> Result<Option<u64>> {
        for seg in std::mem::take(&mut self.earlier) {
            seg.wait()?;
        }
        let Some(lease) = self.lease.take() else {
            return Ok(self.drained_gpu_ns.take()); // already drained
        };
        let desc = self.desc;
        lease.wait(&|| format!("a forward segment of {desc}"))?;
        // Only reached once the segment completed: a failed wait (above, or a backend already
        // poisoned) returns first and leaks the command buffer and pools the GPU may still be
        // using (see `gpu_wait`).
        let gpu_ns = account_segment(&self.shared, self.seg_query_pool.pool, desc, self.recent)?;
        account_work(&self.shared, &mut self.watch, &self.work, gpu_ns);
        let device = &self.shared.device;
        // SAFETY: all earlier segments and this segment's lease finished waiting above (a failed
        // wait returned early and leaked these handles). `seg_query_pool` and `pools` were created
        // on `device` and are cleared/drained here so `Drop` cannot release or destroy them a
        // second time.
        unsafe {
            let sqp = std::mem::replace(
                &mut self.seg_query_pool,
                crate::shared::StampQueryPool::NULL,
            );
            self.shared.release_stamp_query_pool(sqp);
            for p in self.pools.drain(..) {
                device.destroy_descriptor_pool(p, None);
            }
        }
        Ok(gpu_ns)
    }

    /// Park unwaited pools on `VulkanShared` when `drain` left them behind on a live device (e.g.
    /// after a refused wait under a `QueueHold`), so device teardown destroys them after draining
    /// the queue.
    fn park_leaked(&mut self) {
        let qp = std::mem::replace(
            &mut self.seg_query_pool,
            crate::shared::StampQueryPool::NULL,
        )
        .pool;
        let watch_qp = self.watch.take_pool().unwrap_or(vk::QueryPool::null());
        let desc_pools = std::mem::take(&mut self.pools);
        if qp == vk::QueryPool::null() && watch_qp == vk::QueryPool::null() && desc_pools.is_empty()
        {
            return;
        }
        self.shared
            .park_leaked_transients([qp, watch_qp], desc_pools);
    }
}

/// Add one segment's GPU interval to the backend's running sum (or count it untimed) — the input
/// `crate::ForwardClock` judges a forward by — once its fence has signalled. `qp` is that
/// segment's two-stamp pool, null when it was recorded untimed; it is only read here, never
/// destroyed. Returns the interval in ns, `None` for an untimed segment.
///
/// Known issue: docs/known-issues.md, "A watchdog reset signals the fence and drops the work".
///
/// The stamps double as a completion check. A signalled fence does not prove the work ran: after a
/// hang-watchdog reset (Windows TDR, an engine timeout) AMD's Windows driver signalled the fence of
/// a forward on the integrated GPU after about 6 s, and a `WAIT` read of its stamps then never
/// returned, spinning a core (`docs/internals/dispatch.md` section 0b). So the stamps are read
/// WITHOUT waiting, and a closing stamp (the segment's last command) missing after the fence
/// signalled poisons the backend: whatever that segment should have written cannot be trusted. A
/// lost device met by the read poisons it too. Nothing else has this check: an untimed segment (a
/// queue without timestamps), a decode replay (`RecordedCmd`: persistent recorders carry no
/// stamps), a one-shot or staging copy. Dropped work there is reported only by the next submit
/// (docs/backlog/bounded-gpu-waits-unverified.md).
pub(super) fn account_segment(
    shared: &crate::VulkanShared,
    qp: vk::QueryPool,
    desc: SubmitDesc,
    recent: u64,
) -> Result<Option<u64>> {
    use std::sync::atomic::Ordering;
    let Some(period) = shared
        .segment_ts_period
        .filter(|_| qp != vk::QueryPool::null())
    else {
        shared.untimed_segments.fetch_add(1, Ordering::Relaxed);
        return Ok(None);
    };
    // (value, availability) per stamp.
    let mut ticks = [[0u64; 2]; 2];
    // SAFETY: `qp` is null-checked above and owned by the segment being accounted, which destroys
    // it only after this returns; `ticks` asks for the two queries the pool was created with.
    let read = unsafe {
        shared.device.get_query_pool_results(
            qp,
            0,
            &mut ticks,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
        )
    };
    match read {
        Ok(()) | Err(vk::Result::NOT_READY) if ticks[0][1] != 0 && ticks[1][1] != 0 => {
            let ticks =
                crate::work::ticks_between(ticks[0][0], ticks[1][0], shared.segment_ts_bits);
            let ns = (ticks as f64 * period as f64) as u64;
            shared.segment_gpu_ns.fetch_add(ns, Ordering::Relaxed);
            shared.note_segment_ran(recent, ns);
            Ok(Some(ns))
        }
        Ok(()) | Err(vk::Result::NOT_READY) => {
            Err(shared.work_dropped(&format!("a forward segment of {desc}")))
        }
        Err(vk::Result::ERROR_DEVICE_LOST) => Err(shared.device_lost(&format!(
            "reading the closing timestamp of a forward segment of {desc}"
        ))),
        // Any other failure only costs this segment its timing, as before.
        Err(_) => {
            shared.untimed_segments.fetch_add(1, Ordering::Relaxed);
            Ok(None)
        }
    }
}

impl Drop for PendingSegment {
    fn drop(&mut self) {
        let _ = self.drain();
        if !self.shared.poisoned() {
            self.park_leaked();
        }
    }
}
