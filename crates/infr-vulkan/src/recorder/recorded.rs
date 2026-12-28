//! A recording kept for replay: its segments, how a replay submits them and how long a chain of
//! them may be.

use super::*;
use std::time::Duration;

/// One resubmittable command buffer of a [`RecordedCmd`] (from [`Recorder::end_segment`]). Owns
/// its command buffer's lease + descriptor pools (whose sets bind the persistent decode buffers); a
/// `RecordedCmd` releases them all on drop after the GPU drains.
pub struct RecordedSegment {
    pub(super) lease: CmdLease,
    pub(super) pools: Vec<vk::DescriptorPool>,
    /// Dispatches recorded into this one segment, and its first and last kernel.
    pub(super) desc: SubmitDesc,
}

/// A pre-recorded, resubmittable decode step (from [`Recorder::finish_record`], or accumulated from
/// `Recorder::end_segment` on a splitting device). Replaying it skips per-token re-recording in
/// the GPU-resident decode loop.
///
/// The step is one or more `RecordedSegment`s. A discrete GPU (no submit cap) records the whole
/// decode into ONE segment and replays it in a single submit — the tuned fast path, unchanged. A
/// device that must split its forward against the per-submit GPU hang watchdog records the decode
/// across several watchdog-sized segments (the adapter's `record_decode_replay`), and
/// [`Self::replay`] submits each SEPARATELY so no single submit is ever the whole (over 2 s,
/// potentially) decode. The same `_dyn`/params/ring decode semantics are preserved either way —
/// splitting only distributes the identical dispatch stream across command buffers, with a seeded
/// global barrier at each segment head carrying cross-segment ordering.
pub struct RecordedCmd {
    shared: std::sync::Arc<crate::VulkanShared>,
    /// One (discrete) or several (watchdog-split) resubmittable segments, in execution order.
    segments: Vec<RecordedSegment>,
    /// Dispatches in ONE replay of the WHOLE recording (summed across segments). `replay_n(n)` puts
    /// `n` copies of a single-segment recording into one submit, so this is what bounds a chain
    /// against the GPU hang watchdog — see `Self::max_chain`.
    dispatches: usize,
}

impl RecordedCmd {
    pub(crate) fn from_shared_segments(
        shared: std::sync::Arc<crate::VulkanShared>,
        segments: Vec<RecordedSegment>,
    ) -> Self {
        let dispatches = segments.iter().map(|s| s.desc.dispatches).sum();
        shared.cmd_pools.keep_for_recording(segments.len());
        Self {
            shared,
            segments,
            dispatches,
        }
    }

    /// `n` replays of this recording as a failed wait names them.
    fn replay_desc(&self, n: usize) -> String {
        let desc = SubmitDesc {
            dispatches: self.dispatches * n,
            first: self.segments.first().and_then(|s| s.desc.first),
            last: self.segments.last().and_then(|s| s.desc.last),
        };
        format!(
            "{n} decode replay(s) of {} segment(s), {desc}",
            self.segments.len()
        )
    }

    /// Assemble a (possibly multi-segment) recording — the watchdog-split decode path.
    pub(crate) fn from_segments(
        be_: &crate::VulkanBackend,
        segments: Vec<RecordedSegment>,
    ) -> Self {
        Self::from_shared_segments(std::sync::Arc::clone(&be_.shared), segments)
    }

    /// Number of command-buffer segments in this recording.
    #[cfg(test)]
    pub(crate) fn segment_count(&self) -> usize {
        self.segments.len()
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl RecordedCmd {
    /// The longest chain `replay_n` may be given on this device: `n` copies of the recording go
    /// into ONE submit, and the GPU hang watchdog is armed per submit, so an unbounded chain is
    /// the same device-lost trap the forward-pass splitter exists to close (on the surveyed 2-CU
    /// iGPU a decode step is ~213 ms, so the old ceiling of 64 would have been ~13.6 s in a single
    /// command buffer). Bounded by the SAME measured dispatch cap the splitter uses; `usize::MAX`
    /// (no bound by a cap) on a device that never splits, which is every healthy discrete GPU:
    /// there `execute_chain` cuts the chain to the pace of its KV cache instead
    /// (`crate::pacing::chain_steps`). A multi-segment
    /// recording only exists on a splitting device whose decode already EXCEEDS the cap, so this
    /// returns 1 there — `replay_n` never packs copies of a split decode.
    pub fn max_chain(&self) -> usize {
        let cap = self.shared.decode_submit_cap();
        if cap == 0 || self.dispatches == 0 {
            return usize::MAX;
        }
        // Always at least one: a single decode step is indivisible, and it is short enough on
        // every device we have measured.
        (cap / self.dispatches).max(1)
    }

    /// Dispatches in one replay of the whole recording.
    pub(crate) fn dispatches(&self) -> usize {
        self.dispatches
    }

    /// Resubmit the recording `n` times back to back and wait once — the chained decode's n
    /// iterations. On the single-segment (discrete) fast path this is ONE queue submission of `n`
    /// copies (legal via SIMULTANEOUS_USE); the recording's leading global barrier orders
    /// consecutive iterations. Callers must clamp `n` to [`Self::max_chain`] — see
    /// `adapter::execute_chain`. A multi-segment (watchdog-split) recording only ever reaches here
    /// with `n == 1` (its `max_chain` is 1), and each iteration is a full `Self::replay`.
    ///
    /// Returns the host time from the submit to the end of its wait, all `n` copies together: a
    /// recording is resubmitted as it is, so it holds no timestamps of its own.
    pub fn replay_n(&self, n: usize) -> Result<Duration> {
        let [seg] = &self.segments[..] else {
            // Watchdog-split recording: replay the whole (already per-segment-split) decode n times.
            return (0..n).map(|_| self.replay()).sum();
        };
        // The wait fence rides on the replay's own submit: no extra submit per token.
        // SAFETY: the pipelines and descriptor pools are the backend's and this recording's; the
        // buffers bound are the caller's, and every replay is waited for before it returns, a
        // failed one included.
        unsafe { seg.lease.submit_and_wait(n, &|| self.replay_desc(n)) }.map(|t| t.elapsed())
    }

    /// Resubmit the recording and wait for completion. Each segment is a SEPARATE `vkQueueSubmit`,
    /// so the GPU hang watchdog — armed per submit — sees a split decode as several short jobs
    /// running back-to-back on the queue rather than one long one. The segments still execute in
    /// submission order and each continuation segment's leading `seed_barrier` carries the
    /// cross-segment RAW/WAR memory dependency (a pipeline barrier's first scope spans everything
    /// submitted earlier on the same queue). A discrete GPU has exactly ONE segment, so this is a
    /// single submit + wait — byte-identical to the record-once fast path.
    ///
    /// A submit that fails part-way still waits for the segments submitted before it, so the
    /// recording has stopped running when this returns either way: a caller holding a lock until
    /// the replay is over (the dense streaming replay, the adapter's `current_replay`) holds it
    /// that long on the error path too. On a lost device the wait returns at once with its own
    /// error, and every wait is bounded (`gpu_wait`), so the lock is never held forever.
    ///
    /// Returns the host time from the first segment's submit to the end of the wait.
    pub fn replay(&self) -> Result<Duration> {
        self.shared.live()?;
        let (last, head) = self
            .segments
            .split_last()
            .expect("a recording has at least one segment");
        let mut first = None;
        for seg in head {
            // SAFETY: as in `replay_n`; this function waits for the queue if a later submit fails.
            let submitted = unsafe { seg.lease.submit_unfenced(&|| self.replay_desc(1)) };
            match submitted {
                Ok(at) => first = first.or(Some(at)),
                Err(e) => return Err(self.stopped(e)),
            }
        }
        // The wait fence rides on the last segment's own submit: no extra submit per token. That
        // segment opens with a global barrier over the ones before it (`seed_barrier`), so its
        // completion is the whole recording's. The leases of the ones before it stay pending, so
        // one dropped with the recording waits for the queue to go idle first.
        // SAFETY: as in `replay_n`.
        let last = unsafe { last.lease.submit_and_wait(1, &|| self.replay_desc(1)) };
        last.map(|at| first.unwrap_or(at).elapsed()).map_err(|e| {
            // A poisoned backend leaks what is still running; a healthy one waits for it.
            if head.is_empty() || self.shared.poisoned() {
                e
            } else {
                self.stopped(e)
            }
        })
    }

    /// Wait for the segments submitted before one that failed with `err`, and return the error.
    fn stopped(&self, err: infr_core::error::Error) -> infr_core::error::Error {
        match self.wait_idle(&|| {
            format!(
                "the segments submitted before a failed {}",
                self.replay_desc(1)
            )
        }) {
            Ok(()) => err,
            Err(w) => be(format!(
                "{err} (and the wait for the segments submitted before it: {w})"
            )),
        }
    }

    /// Submit the first segment and leave it running, as a replay cut short would.
    #[cfg(test)]
    pub(super) fn submit_without_waiting(&self) {
        // SAFETY: as in `replay_n`.
        let _submitted = unsafe {
            self.segments[0]
                .lease
                .submit_unfenced(&|| self.replay_desc(1))
        }
        .expect("submit");
    }

    /// Wait for the queue to go idle, which covers every segment's submit.
    fn wait_idle(&self, what: &dyn Fn() -> String) -> Result<()> {
        let leases: Vec<&CmdLease> = self.segments.iter().map(|s| &s.lease).collect();
        wait_idle(&self.shared, &leases, what)
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Drop for RecordedCmd {
    fn drop(&mut self) {
        // A replay that never completed may still be executing these command buffers: on a
        // poisoned backend they are leaked, not freed (see `gpu_wait`). When a wait was refused
        // on a live device (e.g. a QueueHold), park the pools for device teardown after queue
        // drain.
        let idle = self.wait_idle(&|| format!("{} before freeing it", self.replay_desc(1)));
        if idle.is_err() {
            if !self.shared.poisoned() {
                let pools = self.segments.iter_mut().flat_map(|seg| seg.pools.drain(..));
                self.shared.park_leaked_transients([], pools);
            }
            return;
        }
        let device = &self.shared.device;
        for seg in &self.segments {
            for p in &seg.pools {
                // SAFETY: the pool is this recording's, and the queue has been waited idle.
                unsafe { device.destroy_descriptor_pool(*p, None) };
            }
        }
    }
}
