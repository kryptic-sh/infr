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

    /// Free the recorder's transient Vulkan objects — the query pools (if any) and every
    /// descriptor-pool tranche; the command buffer goes back with its lease. `Recorder` has no
    /// `Drop` (by design — the arena pools would otherwise be reported live at
    /// `vkDestroyDevice`), so `finish`/`finish_nowait` must call this on BOTH their success AND
    /// their `?`-error exits (as `discard` and a failed `end_segment` do); a bare early return
    /// would leak these — and it leaks precisely on device-lost, exactly when those live pools
    /// then trip `vkDestroyDevice`. Call once per recorder.
    fn free_transient(&self) {
        let device = &self.be.shared.device;
        // A command buffer this recorder already submitted may still read its descriptor pools
        // and write its profiling timestamps (`query_pool`, shared by every buffer of the
        // recorder): wait for those before anything is destroyed. A failed wait poisoned the
        // backend, and then nothing is freed, as after any failed wait (see `gpu_wait`).
        if self.drain_flushed().is_err() {
            return;
        }
        #[cfg(test)]
        crate::TEST_TRANSIENTS_FREED.with(|n| n.set(n.get() + 1));
        // SAFETY: `drain_flushed` waited for every rolled-over segment above (a failed wait
        // returned early), and this recorder's own command buffer was either never submitted or
        // already waited for. Every pool destroyed below was created on `device` and `free_transient`
        // runs at most once per consumed `Recorder`.
        unsafe {
            // query_pool is null unless prof_ops created one; the null check is equivalent to `prof_ops`.
            if self.query_pool != vk::QueryPool::null() {
                device.destroy_query_pool(self.query_pool, None);
            }
            if self.seg_query_pool.get() != vk::QueryPool::null() {
                device.destroy_query_pool(self.seg_query_pool.get(), None);
            }
            self.watch.borrow_mut().destroy(device);
            for p in self.pools.borrow().iter() {
                device.destroy_descriptor_pool(*p, None);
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
        if let Err(e) = self.settle() {
            if !self.be.shared.poisoned() {
                self.free_transient();
            }
            return Err(e);
        }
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
                    self.query_pool,
                    idx,
                );
            }
        }
        self.stamp_segment_end();
        // Each fallible step frees the transient objects before propagating — see `free_transient`.
        let ended = self.lease.borrow_mut().end();
        if let Err(e) = ended {
            self.free_transient();
            return Err(e);
        }
        let desc = self.submit_desc();
        // The wait fence rides on this submit, so waiting adds no submit. A submit that failed
        // with an ordinary error queued nothing and its objects are freed; any failure that
        // poisons the backend (a failed wait, a lost device) leaves them to the GPU that may
        // still be running them: leaked, never freed (see `gpu_wait`).
        let submitted = std::time::Instant::now();
        // SAFETY: what was recorded is the recorder's own objects and buffers its caller keeps
        // until this returns; on a failed wait they are leaked with the poisoned backend.
        let waited = unsafe {
            self.lease.borrow().submit_and_wait(1, &|| {
                format!("a forward submitted as one command buffer of {desc}")
            })
        };
        if let Err(e) = waited {
            if !self.be.shared.poisoned() {
                self.free_transient();
            }
            return Err(e);
        }
        // Remembered only now: a failed submit or wait names this segment itself.
        let recent = self.be.shared.note_segment_submitted_at(desc, submitted);
        // A missing closing stamp poisons the backend (see `account_segment`); what the reset
        // discarded is leaked like any other failed wait.
        let gpu_ns = account_segment(&self.be.shared, self.seg_query_pool.get(), desc, recent)?;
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
    /// Dropping the recorder instead is not an option: it has no `Drop`, so its descriptor pools
    /// would outlive it and `vkDestroyDevice` would (rightly) be reported as destroying a device
    /// with live pools.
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
        if let Err(e) = self.check_failed() {
            if !self.be.shared.poisoned() {
                self.free_transient();
            }
            return Err(e);
        }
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
                seg_query_pool: vk::QueryPool::null(),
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
        // its `wait`); on every ERROR exit we own them still and must free them here (`Recorder`
        // has no `Drop`) — see `free_transient`.
        let ended = self.lease.borrow_mut().end();
        if let Err(e) = ended {
            self.free_transient();
            return Err(e);
        }
        // SAFETY: what was recorded goes with the `PendingSegment`, which waits before it destroys
        // anything; the buffers bound are kept by the caller until then.
        let submit = unsafe {
            self.lease.borrow().submit(Semaphores::default(), &|| {
                format!("a forward segment of {desc}")
            })
        };
        if let Err(err) = submit {
            // A lost device poisoned the backend, which then leaks the transient objects.
            if !self.be.shared.poisoned() {
                self.free_transient();
            }
            return Err(err);
        }
        Ok(PendingSegment {
            drained_gpu_ns: None,
            shared: std::sync::Arc::clone(&self.be.shared),
            pools: self.pools.borrow().clone(),
            seg_query_pool: self.seg_query_pool.get(),
            watch: std::mem::take(&mut *self.watch.borrow_mut()),
            work: std::mem::take(&mut *self.seg_work.borrow_mut()),
            earlier: std::mem::take(&mut *self.flushed.borrow_mut())
                .into_iter()
                .collect(),
            earlier_dispatches,
            desc,
            recent: self.be.shared.note_segment_submitted(desc),
            lease: Some(self.lease.into_inner()),
        })
    }

    /// Write the segment's closing GPU timestamp (index 1 of `seg_query_pool`), the last command
    /// before the command buffer ends. No-op on an untimed recorder.
    pub(super) fn stamp_segment_end(&self) {
        if self.seg_query_pool.get() != vk::QueryPool::null() {
            // SAFETY: `self.cmd` is this recorder's open command buffer on `self.be.shared.device`,
            // and non-null `seg_query_pool` was created by `open_segment_stamps` with 2 reset
            // queries (index 1 is in bounds).
            unsafe {
                self.be.shared.device.cmd_write_timestamp(
                    self.cmd.get(),
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.seg_query_pool.get(),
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
        if let Err(e) = self.settle() {
            if !self.be.shared.poisoned() {
                self.free_transient();
            }
            return Err(e);
        }
        if self.stages {
            tracing::info!("[prof] barriers emitted = {}", self.barriers.borrow());
        }
        let ended = self.lease.borrow_mut().end();
        if let Err(e) = ended {
            self.free_transient();
            return Err(e);
        }
        Ok(RecordedSegment {
            pools: self.pools.borrow().clone(),
            desc: self.submit_desc(),
            lease: self.lease.into_inner(),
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

    /// Read back per-dispatch timestamps and print GPU time aggregated by label (the kernel
    /// name, unless overridden via [`label_next`](Self::label_next) or the shape itemizers).
    /// Each label's total also feeds the process-wide aggregate (`infr_prof_rt::gpu_add`),
    /// printed once at exit — and merged with the host-side function table when the binary was
    /// ALSO built with `--features profile`.
    fn report_timestamps(&self) {
        let labels = self.ts_labels.borrow();
        let n = labels.len();
        if n == 0 {
            return;
        }
        if self.ts_dropped.get() > 0 {
            tracing::warn!(
                "[prof_ops] WARNING: {} dispatches past the {}-timestamp query pool went unstamped",
                self.ts_dropped.get(),
                Self::MAX_TS,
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
                self.query_pool,
                0,
                &mut stamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        let missing = stamps.iter().filter(|s| s[1] == 0).count();
        if !matches!(read, Ok(()) | Err(vk::Result::NOT_READY)) || missing > 0 {
            tracing::warn!(
                "[prof_ops] WARNING: no per-op report for this submit: {missing} of {} timestamps \
                 were never written ({read:?})",
                n + 1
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
        // Accounted, aggregated and printed by the shared reporter (`infr_core::prof::OpProf`),
        // which is where the `gpu_add` fold into the process-wide exit table now happens too — the
        // same code path metal and the cpu backend report through, so the three tables are
        // column-for-column comparable.
        let mut p = infr_core::prof::OpProf::new("vulkan", infr_core::prof::Unit::Device);
        for i in 0..n {
            let us = (ticks[i + 1].wrapping_sub(ticks[i]) as f64) * period as f64 / 1000.0;
            p.add(labels[i], us);
        }
        p.flush();
    }
}
