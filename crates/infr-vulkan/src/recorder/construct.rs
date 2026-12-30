//! Opening a `Recorder`: the command buffer it records into, the profiling query pools, and the
//! backend's two entry points.

use super::*;

/// Source of [`Recorder::serial`].
static NEXT_SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    pub(crate) fn new(backend: &'a VulkanBackend) -> Result<Self> {
        Self::new_inner(backend, false)
    }

    /// A recorder whose command buffer is resubmittable (no ONE_TIME_SUBMIT). `finish_record` returns
    /// a [`RecordedCmd`] the caller can replay instead of re-recording. Profiling is disabled on this
    /// path (the recorder is gone after recording, so per-replay timestamps can't be reported).
    pub(crate) fn new_persistent(backend: &'a VulkanBackend) -> Result<Self> {
        Self::new_inner(backend, true)
    }

    fn new_inner(backend: &'a VulkanBackend, persistent: bool) -> Result<Self> {
        // A poisoned backend records nothing (see `gpu_wait`).
        backend.shared.live()?;
        // Nothing recorded here may run before a weight upload still being copied in.
        backend.shared.settle_staging_ring()?;
        let device = &backend.shared.device;
        let begin_flags = if persistent {
            // SIMULTANEOUS_USE: the chained decode submits the SAME recorded command buffer n
            // times in one vkQueueSubmit (see RecordedCmd::replay_n) — the buffer must be legal
            // in the pending state more than once.
            vk::CommandBufferUsageFlags::SIMULTANEOUS_USE
        } else {
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
        };
        // Declared before the guard, so what was recorded goes before the buffer is handed back.
        let mut lease = CmdLease::acquire(&backend.shared)?;
        let cmd = lease.begin(begin_flags)?;
        // Clean up any Vulkan handles already created if a later fallible step returns `Err`
        // (avoids VUID-vkDestroyDevice-device-05137 on partial-init failure).
        struct InitGuard<'b> {
            shared: &'b crate::VulkanShared,
            pools: Vec<vk::DescriptorPool>,
            query_pool: vk::QueryPool,
            armed: bool,
        }
        impl Drop for InitGuard<'_> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                let device = &self.shared.device;
                // SAFETY: `InitGuard` only runs on a partial-init error before `Recorder` is
                // constructed, so `query_pool` and every pool in `self.pools` were created on
                // `device` in this call and have never been submitted to the GPU.
                unsafe {
                    if self.query_pool != vk::QueryPool::null() {
                        device.destroy_query_pool(self.query_pool, None);
                    }
                    for p in self.pools.drain(..) {
                        device.destroy_descriptor_pool(p, None);
                    }
                }
            }
        }
        let mut init_guard = InitGuard {
            shared: &backend.shared,
            pools: Vec::new(),
            query_pool: vk::QueryPool::null(),
            armed: true,
        };
        // Big pool: one descriptor set per recorded op. Push descriptors record every binding into
        // the command buffer and never allocate a set, so that path creates no pool at all.
        if backend.shared.push_descriptor.is_none() {
            init_guard.pools.push(Self::new_desc_pool(device)?);
        }

        // Per-DISPATCH stamps (auto-labels): a batched prefill chunk can record tens of
        // thousands of dispatches; 64k × 8 B = 512 KiB of query pool, profiling runs only.
        // Overflow is counted (`ts_dropped`) and reported, never UB.
        const MAX_TS: u32 = Recorder::<'_>::MAX_TS;
        // No per-op profiling on the persistent (replayed) path — the recorder is dropped after
        // recording, so it can't report timestamps for replays.
        // `profiling_suppressed` is the non-env suppression path (see `infr_prof_rt`): benches /
        // warmups toggle it around untimed work instead of mutating the `INFR_PROF_OPS` env var.
        let profcfg = &backend.cfg().prof;
        let dbgcfg = &backend.cfg().debug;
        let (bda_chunk_elem_cap, bda_chunk_byte_cap) =
            bda_chunk_caps(&backend.cfg().kernels.vulkan);
        let prof_ops = infr_core::prof::enabled(profcfg) && !persistent;
        let op_shapes = prof_ops && profcfg.op_shapes;
        let query_pool = if prof_ops {
            // SAFETY: the device is `backend`'s, which the recorder borrows for its lifetime; the
            // create info is a temporary.
            let qp = unsafe {
                device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(MAX_TS),
                    None,
                )
            }
            .map_err(|e| be(format!("create query pool: {e}")))?;
            init_guard.query_pool = qp;
            // SAFETY: `cmd` was begun above and is this constructor's alone; the pool is new, of
            // `MAX_TS` queries.
            unsafe { Self::reset_queries(backend, cmd, qp, MAX_TS) };
            qp
        } else {
            vk::QueryPool::null()
        };
        // BOTTOM_OF_PIPE on both stamps: a timestamp is written once every PREVIOUSLY SUBMITTED
        // command has finished that stage, so stamp 0 lands when this segment can actually start
        // (after the segment queued ahead of it), not while that one is still running — the
        // per-segment intervals then tile the queue instead of overlapping.
        let seg_query_pool = if persistent {
            vk::QueryPool::null()
        } else {
            // SAFETY: `cmd` was begun above and is this constructor's alone.
            unsafe { Self::open_segment_stamps(backend, cmd) }
        };
        let pools = std::mem::take(&mut init_guard.pools);
        init_guard.armed = false;

        Ok(Self {
            be: backend,
            lease: RefCell::new(Some(lease)),
            cmd: std::cell::Cell::new(cmd),
            pools: std::cell::RefCell::new(pools),
            pending: RefCell::default(),
            dirty_transfer: std::cell::Cell::new(false),
            barriers: RefCell::new(0),
            indirect_args: std::cell::Cell::new(None),
            args_unfenced: std::cell::Cell::new(false),
            #[cfg(test)]
            indirect_barriers: std::cell::Cell::new(0),
            #[cfg(test)]
            last_hazard: std::cell::Cell::new(None),
            barrier: dbgcfg.barrier,
            full_barrier: dbgcfg.full_barrier,
            stages: profcfg.stages,
            prof_ops,
            op_shapes,
            query_pool: std::cell::Cell::new(query_pool),
            released: std::cell::Cell::new(false),
            seg_query_pool: std::cell::Cell::new(seg_query_pool),
            ts_labels: RefCell::new(Vec::new()),
            ts_dropped: std::cell::Cell::new(0),
            gqa: RefCell::new(Vec::new()),
            next_label: std::cell::Cell::new(None),
            persistent,
            t0: std::time::Instant::now(),
            suppress: std::cell::Cell::new(false),
            dispatches: std::cell::Cell::new(0),
            first_op: std::cell::Cell::new(None),
            last_op: std::cell::Cell::new(None),
            prev_last_op: std::cell::Cell::new(None),
            bda_chunk_elem_cap,
            bda_chunk_byte_cap,
            serial: NEXT_SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            work_next: std::cell::Cell::new(None),
            work_ns: std::cell::Cell::new(0),
            watch: RefCell::new(WatchStamps::default()),
            seg_work: RefCell::new(crate::work::SegmentWork::default()),
            failed: RefCell::new(None),
            flushed: RefCell::default(),
            flushed_dispatches: std::cell::Cell::new(0),
            math_on: backend.precision_log().on(),
        })
    }

    /// A segment's two-stamp pool with its opening stamp written into `cmd`, or null when the queue
    /// writes no timestamps or the pool cannot be created (untimed is a supported state: the
    /// forward falls back to wall time, so a failed create degrades instead of failing).
    ///
    /// # Safety
    /// `cmd` is a command buffer of `backend`'s device in the recording state, which no other
    /// thread records into meanwhile.
    pub(super) unsafe fn open_segment_stamps(
        backend: &VulkanBackend,
        cmd: vk::CommandBuffer,
    ) -> vk::QueryPool {
        if backend.shared.segment_ts_period.is_none() {
            return vk::QueryPool::null();
        }
        let device = &backend.shared.device;
        // SAFETY: the device is `backend`'s, which the recorder borrows for its lifetime; the
        // create info is a temporary.
        match unsafe {
            device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
        } {
            Ok(qp) => {
                // SAFETY: the caller's `cmd`; the pool was just made, of two queries.
                unsafe {
                    Self::reset_queries(backend, cmd, qp, 2);
                    device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 0);
                }
                qp
            }
            Err(_) => vk::QueryPool::null(),
        }
    }

    /// Reset a new query pool's first `n` queries: from the host when `hostQueryReset` is enabled,
    /// so a timestamp the GPU never writes (its command buffer discarded by a watchdog reset)
    /// reads as reliably unavailable — a query never reset is in an undefined state, and the
    /// in-command-buffer reset would be discarded with the rest. In the command buffer otherwise.
    ///
    /// # Safety
    /// - `cmd` is as [`Self::open_segment_stamps`] takes it.
    /// - `qp` is a pool of the same device with at least `n` queries, which no pending submission
    ///   names.
    pub(super) unsafe fn reset_queries(
        backend: &VulkanBackend,
        cmd: vk::CommandBuffer,
        qp: vk::QueryPool,
        n: u32,
    ) {
        let device = &backend.shared.device;
        // SAFETY: the caller's.
        unsafe {
            if backend.shared.host_query_reset {
                device.reset_query_pool(qp, 0, n);
            } else {
                device.cmd_reset_query_pool(cmd, qp, 0, n);
            }
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Start recording a single-submit forward.
    pub fn recorder(&self) -> Result<Recorder<'_>> {
        Recorder::new(self)
    }

    /// Start recording a resubmittable forward — `finish_record` returns a [`RecordedCmd`] to replay.
    pub fn recorder_persistent(&self) -> Result<Recorder<'_>> {
        Recorder::new_persistent(self)
    }
}
