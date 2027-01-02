//! The `Recorder`'s submission: closing a recording, handing it to the queue (waited, timed,
//! no-wait or recorded for replay), the barriers that order it against earlier work, and the
//! timestamps.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Emit an UNCONDITIONAL memory barrier from compute and transfer work to compute and
    /// transfer work. The chained decode replays one recording back-to-back in a single
    /// submission — commands from consecutive replays may otherwise overlap (the hazard tracker
    /// only orders commands WITHIN a recording), so a global barrier at the top of the recording
    /// fences iteration i's tail writes (sampled id, params) from iteration i+1's head reads.
    pub fn global_barrier(&self) {
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        // SAFETY: `self.cmd` is this recorder's open command buffer on `self.be.shared.device`,
        // and `mb` is a local barrier struct valid for this call.
        unsafe {
            self.be.shared.device.cmd_pipeline_barrier(
                self.cmd.get(),
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }
        *self.barriers.borrow_mut() += 1;
    }

    /// Full COMPUTE↔TRANSFER memory+execution barrier for the dense-streaming BDA arena. The
    /// streamed GEMV reads the arena by 64-bit pointer (native_weight_addr.glsl), so the buffer-based
    /// hazard tracker (`sync`) never sees the read — the ordering MUST be recorded explicitly around
    /// the ring→arena staging copies, the way the paged MoE flow orders its own pointer-read arena.
    /// Bracketing each miss's copy with this barrier gives both directions in one primitive:
    ///   • RAW — the ring→arena copy (`TRANSFER_WRITE`) is visible to the reading dispatch
    ///     (`SHADER_READ`) `TRANSFER`→`COMPUTE_SHADER`;
    ///   • WAR — a prior dispatch's arena read (`SHADER_READ`) completes before a later copy
    ///     overwrites that slot (`TRANSFER_WRITE`) `COMPUTE_SHADER`→`TRANSFER`.
    /// It is a full compute/transfer barrier, so it also stops independent dispatches on either
    /// side from overlapping. The dense pager records it only around a copy and never for a block
    /// that is already resident (`pager::DensePagerSession::stage` argues why a hit needs none).
    /// The paged MoE path (the adapter's `execute_paged_moe`) still records one before and one
    /// after each paged `MoeFfn`'s staging whether or not that staging copied anything, and
    /// `MoePagerSession::stage_ready_fills` brackets the fills it admits.
    pub fn arena_stream_barrier(&self) {
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        // SAFETY: `self.cmd` is this recorder's open command buffer on `self.be.shared.device`,
        // and `mb` is a local barrier struct valid for this call.
        unsafe {
            self.be.shared.device.cmd_pipeline_barrier(
                self.cmd.get(),
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }
        *self.barriers.borrow_mut() += 1;
        self.be.note_arena_barrier();
    }

    /// Acquire each external-memory buffer in `buffers` from `VK_QUEUE_FAMILY_EXTERNAL` into this
    /// backend's queue family before a transfer read (`TOP_OF_PIPE -> TRANSFER`, `TRANSFER_READ`).
    /// Used by the P2P all-reduce gather+reduce path so ownership acquire, gather copies, and the
    /// ascending peer-order Add reduction all record into one command buffer.
    pub(crate) fn acquire_external_buffers(&self, buffers: &[&dyn Buffer]) -> Result<()> {
        if buffers.is_empty() {
            return Ok(());
        }
        let qf = self.be.shared.queue_family_index;
        let barriers: Vec<vk::BufferMemoryBarrier> = buffers
            .iter()
            .map(|b| {
                Ok(vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .dst_queue_family_index(qf)
                    .buffer(crate::as_own_vk_buf(&self.be.shared, *b)?.buffer)
                    .offset(0)
                    .size(vk::WHOLE_SIZE))
            })
            .collect::<Result<Vec<_>>>()?;
        // SAFETY: `self.cmd` is this recorder's open command buffer on `self.be.shared.device`,
        // every buffer was verified to belong to this backend via `as_own_vk_buf`, and `barriers`
        // is a local slice valid for this call.
        unsafe {
            self.be.shared.device.cmd_pipeline_barrier(
                self.cmd.get(),
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &barriers,
                &[],
            );
        }
        *self.barriers.borrow_mut() += 1;
        Ok(())
    }

    /// Release each external-memory buffer in `buffers` from this backend's queue family to
    /// `VK_QUEUE_FAMILY_EXTERNAL` after writes at `src_stage` / `src_access` (`src_stage ->
    /// BOTTOM_OF_PIPE`). Used by half-precision P2P all-reduce publish so the cast dispatch and
    /// external ownership release record into one command buffer.
    pub(crate) fn release_external_buffers(
        &self,
        buffers: &[&dyn Buffer],
        src_stage: vk::PipelineStageFlags,
        src_access: vk::AccessFlags,
    ) -> Result<()> {
        if buffers.is_empty() {
            return Ok(());
        }
        let qf = self.be.shared.queue_family_index;
        let barriers: Vec<vk::BufferMemoryBarrier> = buffers
            .iter()
            .map(|b| {
                Ok(vk::BufferMemoryBarrier::default()
                    .src_access_mask(src_access)
                    .dst_access_mask(vk::AccessFlags::empty())
                    .src_queue_family_index(qf)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .buffer(crate::as_own_vk_buf(&self.be.shared, *b)?.buffer)
                    .offset(0)
                    .size(vk::WHOLE_SIZE))
            })
            .collect::<Result<Vec<_>>>()?;
        // SAFETY: `self.cmd` is this recorder's open command buffer on `self.be.shared.device`,
        // every buffer was verified to belong to this backend via `as_own_vk_buf`, and `barriers`
        // is a local slice valid for this call.
        unsafe {
            self.be.shared.device.cmd_pipeline_barrier(
                self.cmd.get(),
                src_stage,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &barriers,
                &[],
            );
        }
        *self.barriers.borrow_mut() += 1;
        Ok(())
    }

    fn lease(&self) -> std::cell::Ref<'_, CmdLease> {
        std::cell::Ref::map(self.lease.borrow(), |l| {
            l.as_ref().expect("recorder still owns its command lease")
        })
    }

    fn lease_mut(&self) -> std::cell::RefMut<'_, CmdLease> {
        std::cell::RefMut::map(self.lease.borrow_mut(), |l| {
            l.as_mut().expect("recorder still owns its command lease")
        })
    }

    pub(super) fn take_lease(&self) -> CmdLease {
        self.lease
            .borrow_mut()
            .take()
            .expect("recorder still owns its command lease")
    }

    pub(super) fn replace_lease(&self, lease: CmdLease) -> CmdLease {
        self.lease
            .borrow_mut()
            .replace(lease)
            .expect("recorder still owns its command lease")
    }

    /// Free the recorder's transient Vulkan objects — the query pools (if any) and every
    /// descriptor-pool tranche; the command buffer goes back with its lease. Shared by `finish`,
    /// `discard`, error exits, and [`Drop`]: `released` ensures it runs at most once per
    /// recorder, and `Drop` skips it when the backend is poisoned so pools potentially still used
    /// by in-flight GPU work are never destroyed (see `gpu_wait`).
    fn free_transient(&self) {
        if self.released.get() {
            return;
        }
        let device = &self.be.shared.device;
        // A command buffer this recorder already submitted may still read its descriptor pools
        // and write its profiling timestamps (`query_pool`, shared by every buffer of the
        // recorder): wait for those before anything is destroyed. A failed wait poisoned the
        // backend, and then nothing is freed, as after any failed wait (see `gpu_wait`).
        if self.drain_flushed().is_err() {
            self.released.set(true);
            return;
        }
        self.released.set(true);
        #[cfg(test)]
        crate::TEST_TRANSIENTS_FREED.with(|n| n.set(n.get() + 1));
        // SAFETY: `drain_flushed` waited for every rolled-over segment above (a failed wait
        // returned early), and this recorder's own command buffer was either never submitted or
        // already waited for. Every handle destroyed below was created on `device`, and each
        // field is cleared as it is destroyed so double-destroy is impossible.
        unsafe {
            // query_pool is null unless prof_ops created one; the null check is equivalent to `prof_ops`.
            let qp = self.query_pool.replace(vk::QueryPool::null());
            if qp != vk::QueryPool::null() {
                device.destroy_query_pool(qp, None);
            }
            let sqp = self
                .seg_query_pool
                .replace(crate::shared::StampQueryPool::NULL);
            self.be.shared.release_stamp_query_pool(sqp);
            self.watch.borrow_mut().release(&self.be.shared);
            for p in self.pools.borrow_mut().drain(..) {
                device.destroy_descriptor_pool(p, None);
            }
        }
    }

    /// End recording, submit once, wait, and release transient objects.
    pub fn finish(self) -> Result<()> {
        self.finish_timed().map(|_| ())
    }

    /// [`Self::finish`], returning the segment's GPU time in nanoseconds: the interval between
    /// its opening and closing timestamps, as `account_segment` measures it for the submit
    /// splitter. `None` when the segment was untimed (the queue family writes no timestamps) or
    /// the stamps could not be read.
    ///
    /// Only the last segment is timed: command buffers the recorder already submitted at a
    /// `rollover` are not included.
    pub fn finish_timed(self) -> Result<Option<u64>> {
        self.settle()?;
        let device = &self.be.shared.device;
        let t_record = self.t0.elapsed();
        if self.stages {
            tracing::info!("[prof] barriers emitted = {}", self.barriers.borrow());
        }
        // Final timestamp so the last op has an interval to close.
        if self.prof_ops {
            let idx = self.ts_labels.borrow().len() as u32;
            // SAFETY: `self.cmd` is still open on `device`; `self.query_pool` was created with
            // `MAX_TS` reset queries, and `stamp` caps `ts_labels.len()` at `MAX_TS - 1` so `idx`
            // is in bounds.
            unsafe {
                device.cmd_write_timestamp(
                    self.cmd.get(),
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.query_pool.get(),
                    idx,
                );
            }
        }
        self.stamp_segment_end();
        self.lease_mut().end()?;
        let desc = self.submit_desc();
        // The wait fence rides on this submit, so waiting adds no submit. A submit that failed
        // with an ordinary error queued nothing and `Drop` frees its objects; any failure that
        // poisons the backend (a failed wait, a lost device) leaves them to the GPU that may
        // still be running them: leaked, never freed (see `gpu_wait`).
        let submitted = std::time::Instant::now();
        // SAFETY: what was recorded is the recorder's own objects and buffers its caller keeps
        // until this returns; on a failed wait they are leaked with the poisoned backend.
        let waited = unsafe {
            self.lease().submit_and_wait(1, &|| {
                format!("a forward submitted as one command buffer of {desc}")
            })
        };
        waited?;
        // Remembered only now: a failed submit or wait names this segment itself.
        let recent = self.be.shared.note_segment_submitted_at(desc, submitted);
        // A missing closing stamp poisons the backend (see `account_segment`); what the reset
        // discarded is leaked like any other failed wait.
        let gpu_ns = account_segment(
            &self.be.shared,
            self.seg_query_pool.get().pool,
            desc,
            recent,
        )?;
        account_work(
            &self.be.shared,
            &mut self.watch.borrow_mut(),
            &self.seg_work.borrow(),
            gpu_ns,
        );
        if self.stages {
            tracing::info!(
                "[prof] record={:.1}ms submit+gpu={:.1}ms",
                t_record.as_secs_f64() * 1e3,
                (self.t0.elapsed() - t_record).as_secs_f64() * 1e3,
            );
        }
        // Report BEFORE freeing (report_timestamps reads the query pool); `free_transient` then
        // destroys it. Order matches the old success path.
        if self.prof_ops {
            self.report_timestamps();
        }
        self.free_transient();
        Ok(gpu_ns)
    }

    /// Abandon a partially recorded command buffer WITHOUT submitting it, releasing exactly what
    /// [`Self::finish`] releases (command buffer, descriptor pools, query pool) — the shutdown path
    /// (the abort on the `infr_core::shutdown` latch in the adapter's `execute_static`).
    ///
    /// The point is that the work recorded so far is WASTE: the forward it belongs to is being
    /// abandoned, so nothing will ever read what those dispatches would write. Submitting it anyway
    /// (the obvious `finish()`) would add a whole segment of GPU time to how long Ctrl-C takes —
    /// and would hand the driver more work at the exact moment we are trying to stop giving it any.
    ///
    /// Only the NOT-yet-submitted buffer is abandoned. Anything already on the queue is still
    /// drained by the caller — a submitted command buffer cannot be cancelled, only waited on.
    pub fn discard(self) -> Result<()> {
        // The command buffer is left as it is: its pool is reset when it is next begun. A
        // poisoned backend leaks everything: a buffer this recorder submitted before the loss may
        // still name its pools (see `gpu_wait`).
        if !self.be.shared.poisoned() {
            self.free_transient();
        }
        Ok(())
    }

    /// [`Self::finish`]'s pipelined twin: end recording and submit WITHOUT waiting, returning a
    /// `PendingSegment` whose `PendingSegment::wait` blocks on a fence and releases the
    /// command buffer / descriptor pools. The paged-MoE executor uses this to keep staging the
    /// next segment's expert uploads on the CPU while the GPU chews the one just submitted
    /// (the ring rotation in the adapter's `execute_paged_moe`). Profiling recorders (INFR_PROF /
    /// INFR_PROF_OPS) degrade to the blocking [`Self::finish`] — their reports need completed
    /// timestamps — and hand back an already-drained segment, so callers need no special case.
    ///
    /// The NEXT recorder on this queue must open with [`Self::seed_barrier`]: hazard tracking is
    /// per-recorder, so cross-submission RAW/WAR ordering (scratch reuse, arena-slot rewrites vs
    /// a prior segment's reads) is otherwise invisible to it.
    pub fn finish_nowait(self) -> Result<PendingSegment> {
        self.check_failed()?;
        let desc = self.submit_desc();
        let earlier_dispatches = self.flushed_dispatches.get();
        if self.stages || self.prof_ops {
            let shared = std::sync::Arc::clone(&self.be.shared);
            let drained_gpu_ns = self.finish_timed()?;
            return Ok(PendingSegment {
                drained_gpu_ns,
                shared,
                lease: None,
                pools: Vec::new(),
                seg_query_pool: crate::shared::StampQueryPool::NULL,
                watch: WatchStamps::default(),
                work: crate::work::SegmentWork::default(),
                earlier: Vec::new(),
                earlier_dispatches,
                desc,
                recent: 0,
            });
        }
        self.stamp_segment_end();
        // On SUCCESS the lease + pools are handed to the returned `PendingSegment` (released in
        // its `wait`); on every ERROR exit `Drop` releases what was not yet handed off (unless
        // the backend was poisoned).
        self.lease_mut().end()?;
        // SAFETY: what was recorded goes with the `PendingSegment`, which waits before it destroys
        // anything; the buffers bound are kept by the caller until then.
        let submit = unsafe {
            self.lease().submit(Semaphores::default(), &|| {
                format!("a forward segment of {desc}")
            })
        };
        submit?;
        self.released.set(true);
        Ok(PendingSegment {
            drained_gpu_ns: None,
            shared: std::sync::Arc::clone(&self.be.shared),
            pools: std::mem::take(&mut *self.pools.borrow_mut()),
            seg_query_pool: self
                .seg_query_pool
                .replace(crate::shared::StampQueryPool::NULL),
            watch: std::mem::take(&mut *self.watch.borrow_mut()),
            work: std::mem::take(&mut *self.seg_work.borrow_mut()),
            earlier: std::mem::take(&mut *self.flushed.borrow_mut())
                .into_iter()
                .collect(),
            earlier_dispatches,
            desc,
            recent: self.be.shared.note_segment_submitted(desc),
            lease: Some(self.take_lease()),
        })
    }

    /// Write the segment's closing GPU timestamp (index 1 of `seg_query_pool`), the last command
    /// before the command buffer ends. No-op on an untimed recorder.
    pub(super) fn stamp_segment_end(&self) {
        let sqp = self.seg_query_pool.get();
        if !sqp.is_null() {
            // SAFETY: `self.cmd` is this recorder's open command buffer on `self.be.shared.device`,
            // and non-null `seg_query_pool` was acquired by `open_segment_stamps` with at least 2
            // reset queries (index 1 is in bounds).
            unsafe {
                self.be.shared.device.cmd_write_timestamp(
                    self.cmd.get(),
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    sqp.pool,
                    1,
                );
            }
        }
    }

    /// Unconditional global compute+transfer barrier — the mandatory FIRST command of a recorder
    /// that continues a [`Self::finish_nowait`]-submitted stream. Hazard tracking starts empty per
    /// recorder, so the ordering between this segment's dispatches/copies and the in-flight
    /// previous segment's (pooled scratch reuse, pager arena-slot rewrites after reads) must be
    /// seeded explicitly; `vkCmdPipelineBarrier`'s scope spans submission order on the queue, so
    /// this one barrier orders the whole segment after everything already submitted.
    ///
    /// It does not cover the indirect-command read of GPU-written dispatch args, and need not:
    /// such args are written and first read within one op (`attn_live_prologue` and the pass that
    /// follows it; a paged MoE layer's hit-check and its id-GEMVs), so the barrier that covers
    /// that read is recorded beside the write. Its second scope takes in everything later in
    /// submission order, a later segment's reads of the same args included.
    pub fn seed_barrier(&self) {
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        // SAFETY: `self.cmd` is this recorder's open command buffer on `self.be.shared.device`,
        // and `mb` is a local barrier struct valid for this call.
        unsafe {
            self.be.shared.device.cmd_pipeline_barrier(
                self.cmd.get(),
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }
        *self.barriers.borrow_mut() += 1;
    }

    /// End recording WITHOUT submitting, returning ONE resubmittable [`RecordedSegment`] — the
    /// building block of a [`RecordedCmd`]. Only meaningful for a `new_persistent` recorder; the
    /// descriptor sets bind the (persistent) decode buffers, so replays stay valid as long as those
    /// buffers live.
    ///
    /// A decode recording that must be watchdog-split records several segments back to back
    /// (the adapter's `record_decode_replay`): each continuation recorder opens with
    /// [`Self::seed_barrier`] and its own segment is a SEPARATE submit at replay time, so no single
    /// submit can trip the per-submit GPU hang watchdog. A discrete GPU records the whole decode
    /// into one segment.
    pub(crate) fn end_segment(self) -> Result<RecordedSegment> {
        self.settle()?;
        if self.stages {
            tracing::info!("[prof] barriers emitted = {}", self.barriers.borrow());
        }
        self.lease_mut().end()?;
        self.released.set(true);
        Ok(RecordedSegment {
            pools: std::mem::take(&mut *self.pools.borrow_mut()),
            desc: self.submit_desc(),
            lease: self.take_lease(),
        })
    }

    /// End recording WITHOUT submitting, returning a single-segment [`RecordedCmd`] the caller can
    /// replay across tokens (skipping per-token re-recording). The one-segment shape is the tuned
    /// fast path taken by every discrete GPU; a device that watchdog-splits its decode builds a
    /// multi-segment [`RecordedCmd`] from `Self::end_segment` instead.
    pub fn finish_record(self) -> Result<RecordedCmd> {
        let shared = std::sync::Arc::clone(&self.be.shared);
        let seg = self.end_segment()?;
        Ok(RecordedCmd::from_shared_segments(shared, vec![seg]))
    }

    /// Read back per-dispatch timestamps and fold the GPU time aggregated by label (the kernel
    /// name, unless overridden via [`label_next`](Self::label_next) or the shape itemizers) into
    /// the process-wide `[prof:vulkan]` collector and the exit aggregate
    /// (`infr_prof_rt::gpu_add`).
    ///
    /// Neither is printed here. Expert parallelism splits one decode step into a submit per
    /// all-reduce boundary (`crate::ep`), so a table per segment was 56,121 lines of stderr on a
    /// 2× Arc A770 world (#245); the rows fold into ONE table that prints once, at process exit,
    /// with the aggregate (`infr_core::prof::write_tables`).
    ///
    /// The readback above stays: this recorder's query pool is destroyed by
    /// [`Self::free_transient`] when the segment ends, so the timestamps have to be read before
    /// that, and reading them blocks on the segment's fence. That cost is per segment and remains.
    fn report_timestamps(&self) {
        let labels = self.ts_labels.borrow();
        let n = labels.len();
        if n == 0 {
            return;
        }
        if self.ts_dropped.get() > 0 {
            warn_once(
                &TS_DROPPED_WARNED,
                format_args!(
                    "[prof_ops] WARNING: {} dispatches past the {}-timestamp query pool went \
                     unstamped",
                    self.ts_dropped.get(),
                    Self::MAX_TS,
                ),
            );
        }
        // Read without waiting, with availability: after a hang-watchdog reset the fence signals
        // although stamps were never written, and a `WAIT` read of those never returns (see
        // `account_segment`).
        let mut stamps = vec![[0u64; 2]; n + 1];
        // SAFETY: `query_pool` is this recorder's, destroyed only by `free_transient`, which its
        // callers run after this; `stamps` asks for the `n + 1` queries `stamp` and `finish_timed`
        // wrote, within `MAX_TS`.
        let read = unsafe {
            self.be.shared.device.get_query_pool_results(
                self.query_pool.get(),
                0,
                &mut stamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        let missing = stamps.iter().filter(|s| s[1] == 0).count();
        if !matches!(read, Ok(()) | Err(vk::Result::NOT_READY)) || missing > 0 {
            warn_once(
                &MISSING_STAMPS_WARNED,
                format_args!(
                    "[prof_ops] WARNING: no per-op report for this submit: {missing} of {} \
                     timestamps were never written ({read:?})",
                    n + 1,
                ),
            );
            return;
        }
        let ticks: Vec<u64> = stamps.iter().map(|s| s[0]).collect();
        // SAFETY: `physical_device` is the one the backend's device was created from, on the
        // process's instance, which outlives every backend.
        let period = unsafe {
            self.be
                .shared
                .instance
                .get_physical_device_properties(self.be.shared.physical_device)
        }
        .limits
        .timestamp_period; // ns per tick
        // Folded into the shared reporter's per-backend collector (`infr_core::prof::fold_segment`),
        // which is where the `gpu_add` fold into the process-wide exit report happens too — the
        // same seam metal and the cpu backend report through, so the three tables are
        // column-for-column comparable.
        infr_core::prof::fold_segment(
            "vulkan",
            infr_core::prof::Unit::Device,
            (0..n).map(|i| {
                let us = (ticks[i + 1].wrapping_sub(ticks[i]) as f64) * period as f64 / 1000.0;
                (labels[i], us, 1u64)
            }),
        );
    }
}

/// Set once the "dispatches past the query pool went unstamped" warning has been logged.
static TS_DROPPED_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set once the "no per-op report for this submit" warning has been logged.
static MISSING_STAMPS_WARNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Log `msg` at WARN the first time only. Both conditions the callers report hold for every
/// segment of a run, and under expert parallelism a decode step is many segments: a per-segment
/// warning is a flood on its own (#245), while one line per run still says what went wrong.
fn warn_once(fired: &std::sync::atomic::AtomicBool, msg: std::fmt::Arguments<'_>) {
    if !fired.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!("{msg}");
    }
}

impl Drop for Recorder<'_> {
    fn drop(&mut self) {
        // A poisoned backend leaks everything: a buffer this recorder submitted before the loss
        // (e.g. a rolled-over segment in `flushed`) may still name its pools (see `gpu_wait`).
        if !self.released.get() && !self.be.shared.poisoned() {
            self.free_transient();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A per-segment condition warns once per run: under expert parallelism one decode step is
    /// many submits, and a warning per segment is a flood of its own (#245).
    #[test]
    fn warn_once_logs_a_repeated_condition_a_single_time() {
        static FIRED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let ((), warns) = infr_testkit::log_capture::capture_warns(|| {
            for _ in 0..3 {
                warn_once(
                    &FIRED,
                    format_args!("[prof_ops] a condition that holds per segment"),
                );
            }
        });
        assert_eq!(
            warns,
            vec!["[prof_ops] a condition that holds per segment".to_string()]
        );
    }
}
