//! A recording kept for replay: its segments, how a replay submits them and how long a chain of
//! them may be.

use super::*;

/// One resubmittable command buffer of a [`RecordedCmd`] (from [`Recorder::end_segment`]). Owns
/// its command buffer + descriptor pools (whose sets bind the persistent decode buffers); a
/// `RecordedCmd` frees them all on drop after the GPU drains.
pub(crate) struct RecordedSegment {
    pub(super) cmd: vk::CommandBuffer,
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
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl RecordedCmd {
    /// The longest chain `replay_n` may be given on this device: `n` copies of the recording go
    /// into ONE submit, and the GPU hang watchdog is armed per submit, so an unbounded chain is
    /// the same device-lost trap the forward-pass splitter exists to close (on the surveyed 2-CU
    /// iGPU a decode step is ~213 ms, so the old ceiling of 64 would have been ~13.6 s in a single
    /// command buffer). Bounded by the SAME measured dispatch cap the splitter uses; `usize::MAX`
    /// (no bound) on a device that never splits, which is every discrete GPU. A multi-segment
    /// recording only exists on a splitting device whose decode already EXCEEDS the cap, so this
    /// returns 1 there — `replay_n` never packs copies of a split decode.
    pub fn max_chain(&self) -> usize {
        let cap = self
            .shared
            .submit_dispatch_cap
            .load(std::sync::atomic::Ordering::Relaxed);
        let prefill_only = self
            .shared
            .split_prefill_only
            .load(std::sync::atomic::Ordering::Relaxed);
        if cap == 0 || prefill_only || self.dispatches == 0 {
            return usize::MAX;
        }
        // Always at least one: a single decode step is indivisible, and it is short enough on
        // every device we have measured.
        (cap / self.dispatches).max(1)
    }

    /// Resubmit the recording `n` times back to back and wait once — the chained decode's n
    /// iterations. On the single-segment (discrete) fast path this is ONE queue submission of `n`
    /// copies (legal via SIMULTANEOUS_USE); the recording's leading global barrier orders
    /// consecutive iterations. Callers must clamp `n` to [`Self::max_chain`] — see
    /// `adapter::execute_chain`. A multi-segment (watchdog-split) recording only ever reaches here
    /// with `n == 1` (its `max_chain` is 1), and each iteration is a full `Self::replay`.
    pub fn replay_n(&self, n: usize) -> Result<()> {
        let [seg] = &self.segments[..] else {
            // Watchdog-split recording: replay the whole (already per-segment-split) decode n times.
            for _ in 0..n {
                self.replay()?;
            }
            return Ok(());
        };
        let cmds = vec![seg.cmd; n];
        // The wait fence rides on the replay's own submit: no extra submit per token.
        self.shared
            .submit_wait(&[vk::SubmitInfo::default().command_buffers(&cmds)], &|| {
                self.replay_desc(n)
            })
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
    pub fn replay(&self) -> Result<()> {
        self.shared.live()?;
        let device = &self.shared.device;
        let (last, head) = self
            .segments
            .split_last()
            .expect("a recording has at least one segment");
        for seg in head {
            let submitted = unsafe {
                device.queue_submit(
                    self.shared.queue,
                    &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&seg.cmd))],
                    vk::Fence::null(),
                )
            };
            if let Err(e) = submitted {
                let err = self.shared.submit_failed(e, &self.replay_desc(1));
                return Err(
                    match self.shared.wait_queue_idle(&|| {
                        format!(
                            "the segments submitted before a failed {}",
                            self.replay_desc(1)
                        )
                    }) {
                        Ok(()) => err,
                        Err(w) => be(format!(
                            "{err} (and the wait for the segments submitted before it: {w})"
                        )),
                    },
                );
            }
        }
        // The wait fence rides on the last segment's own submit: no extra submit per token. That
        // segment opens with a global barrier over the ones before it (`seed_barrier`), so its
        // completion is the whole recording's.
        self.shared.submit_wait(
            &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&last.cmd))],
            &|| self.replay_desc(1),
        )
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Drop for RecordedCmd {
    fn drop(&mut self) {
        // A replay that never completed may still be executing these command buffers: on a
        // failed wait they are leaked, not freed (see `gpu_wait`).
        let idle = self
            .shared
            .wait_queue_idle(&|| format!("{} before freeing it", self.replay_desc(1)));
        if idle.is_err() {
            return;
        }
        let device = &self.shared.device;
        unsafe {
            let cmd_pool = *self
                .shared
                .cmd_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for seg in &self.segments {
                device.free_command_buffers(cmd_pool, &[seg.cmd]);
                for p in &seg.pools {
                    device.destroy_descriptor_pool(*p, None);
                }
            }
        }
    }
}
