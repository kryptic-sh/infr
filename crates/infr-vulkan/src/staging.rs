//! The staging ring and the copies that go through it, with its price in the budget.

use super::*;

mod one_shot;
mod pricing;

pub use pricing::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanShared {
    /// Wait for every in-flight staging copy and tear the ring down. Called when the weight-load
    /// scope ends, so all weights are fully resident before any forward is recorded — this is the
    /// synchronization point that replaced the old per-tensor `queue_wait_idle`.
    pub(crate) fn drain_staging_ring(&self) {
        let Some(mut ring) = self
            .staging_ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        else {
            return;
        };
        // A poisoned device may still have work in flight; leak the ring rather than freeing its
        // Vulkan objects or sleeping in `wait_for_reclaim`.
        if self.poisoned() {
            std::mem::forget(ring);
            return;
        }
        let pending: Vec<vk::Fence> = (0..RING_SLOTS)
            .filter(|&i| ring.busy[i])
            .map(|i| ring.fences[i])
            .collect();
        // A failed wait poisons the backend, which the next call reports; the copies may still
        // be running, so the ring is leaked rather than freed under them.
        let drained = pending.is_empty()
            || self
                .wait_fences(&pending, &|| {
                    format!("{} weight-upload staging copies", pending.len())
                })
                .is_ok();
        if self.poisoned() || !drained {
            std::mem::forget(ring);
            return;
        }
        // Bytes of the staging ring that sit on heaps `vram_info` counts (every heap on unified
        // memory, device-local heaps on a discrete card). Sample the uncapped driver availability
        // BEFORE freeing `ring.bufs` so we can wait for drivers whose kernel BO reclaim runs
        // asynchronously after `vkFreeMemory` (e.g. `i915` on Intel UMA).
        let uma = self.caps.unified_memory;
        let counted_ring_bytes: u64 = if self.has_mem_budget {
            ring.bufs
                .iter()
                .filter(|b| {
                    uma || match &b.backing {
                        Backing::Pooled(a, _) => self
                            .pool
                            .memory_flags(a)
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                        Backing::Vram { spilled, .. } => !spilled,
                        Backing::BdaSub(_) | Backing::External { .. } => false,
                    }
                })
                .map(|b| b.mem_size)
                .sum()
        } else {
            0
        };
        let before = (counted_ring_bytes > 0).then(|| uncapped_vram_avail(self));
        // SAFETY: every pending copy was waited and the backend is not poisoned, so no command
        // buffer or fence of the ring is in use; all are this device's. The command pool's external
        // synchronisation is the caller's (`VulkanShared::cmd_pool`).
        unsafe {
            let pool = *self
                .cmd_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.device.free_command_buffers(pool, &ring.cmds);
            for f in ring.fences.drain(..) {
                self.device.destroy_fence(f, None);
            }
        }
        // Drop `ring` explicitly before waiting so `ring.bufs` run `vkFreeMemory`.
        drop(ring);
        if let Some(before) = before {
            wait_for_reclaim(
                before,
                counted_ring_bytes,
                || uncapped_vram_avail(self),
                std::thread::sleep,
            );
        }
    }

    /// Wait for every staging-ring copy still in flight, keeping the ring for the rest of the load.
    /// Every recorder calls this before it records ([`recorder::Recorder`]'s constructor), so no
    /// compute recorded inside a weight-load scope can be submitted while a copy into a weight it
    /// may read is outstanding: each copy's trailing barrier orders it before later work on the
    /// queue, and this wait makes it complete, not just queued ahead, before the recording starts.
    /// A lock and a check when no load is running.
    pub(crate) fn settle_staging_ring(&self) -> Result<()> {
        let mut guard = self
            .staging_ring
            .lock()
            .expect("staging_ring lock poisoned");
        let Some(ring) = guard.as_mut() else {
            return Ok(());
        };
        let pending: Vec<vk::Fence> = (0..RING_SLOTS)
            .filter(|&i| ring.busy[i])
            .map(|i| ring.fences[i])
            .collect();
        if pending.is_empty() {
            return Ok(());
        }
        self.wait_fences(&pending, &|| {
            format!(
                "{} weight-upload staging copies before a recording",
                pending.len()
            )
        })?;
        ring.busy.fill(false);
        Ok(())
    }

    /// Whether a staging-ring copy is still unwaited ([`Self::settle_staging_ring`]).
    #[cfg(test)]
    pub(crate) fn staging_ring_busy(&self) -> bool {
        self.staging_ring
            .lock()
            .expect("staging_ring lock poisoned")
            .as_ref()
            .is_some_and(|r| r.busy.iter().any(|&b| b))
    }
}

/// The bytes of the weight-upload staging ring alive on the Vulkan device that owns `buf` (`0`
/// when none is), or `None` for a buffer of another backend or a multi-device wrapper's buffer.
/// For `infr-llama`'s tests that the session's context fit reads the room after the ring is
/// freed; hidden because it is a test hook, not an API.
#[doc(hidden)]
pub fn staging_ring_bytes(buf: &dyn Buffer) -> Option<u64> {
    let vk_buf = buf.as_any().downcast_ref::<VkBuffer>()?;
    let ring = vk_buf
        .shared
        .staging_ring
        .lock()
        .expect("staging_ring lock poisoned");
    Some(
        ring.as_ref()
            .map_or(0, |r| r.bufs.iter().map(|b| b.mem_size).sum()),
    )
}

/// Refuse a host-accessed allocation in memory with `flags` that [`host_mappable`] rejects.
/// `what` names the allocation and, where it is known, its memory type.
pub fn check_host_mappable(what: &str, flags: vk::MemoryPropertyFlags) -> Result<()> {
    if host_mappable(flags) {
        return Ok(());
    }
    Err(be(format!(
        "{what}: memory with flags {flags:?} is not host-visible and host-coherent, and this \
         backend reads and writes its mappings without flushing or invalidating them"
    )))
}

/// End `cmd` with a dependency that makes every compute-shader and transfer write submitted
/// before it available to the host. The Vulkan specification requires one (destination stage
/// `HOST`, access `HOST_READ`) before the host reads memory the device wrote, even once the fence
/// has signalled; the AMD drivers measured here have not needed it. Every command buffer whose
/// writes the host reads ends through here: a `one_shot`, and every recorder segment. A barrier's
/// first scope is everything earlier in submission order on the queue, so a host read after the
/// wait for such a buffer covers the work queued before it too. The raw ends left are where the
/// host reads nothing back: the staging ring's host-to-device copies, the tensor-parallel peer
/// copies (`tp_sem.rs`), and [`Recorder::discard`](recorder::Recorder::discard), whose buffer is
/// never submitted.
///
/// # Safety
///
/// `cmd` must be in the recording state, from a pool of `device`'s queue family.
pub unsafe fn end_for_host(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
) -> ash::prelude::VkResult<()> {
    let mb = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::HOST_READ);
    // SAFETY: the caller's contract (`# Safety` above): `cmd` is recording and of this device. `mb`
    // outlives the call.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[mb],
            &[],
            &[],
        );
        device.end_command_buffer(cmd)
    }
}

/// From this many bytes a weight upload's copy into a mapping is worth the fork/join.
pub const UPLOAD_PAR_MIN: usize = 4 << 20;
/// One task's share of a weight upload's parallel copy.
pub const UPLOAD_PAR_CHUNK: usize = 2 << 20;

/// Copy `src` into a persistently-mapped destination: inline below `par_min` bytes, and in tasks
/// of `chunk` bytes on the rayon pool from there.
///
/// For a ReBAR weight the destination is write-combined VRAM across PCIe, where a single core
/// cannot saturate the link (measured ~8.8 GB/s single-threaded on a 7900 XTX / PCIe 4.0 x16).
/// Splitting the copy across cores lets several write-combine streams be in flight at once. Small
/// buffers copy inline — below the threshold the rayon fork/join costs more than it saves.
///
/// # Safety
///
/// `dst` is valid for writes of `src.len()` bytes that do not overlap `src`, and nothing else
/// reads or writes them until this returns.
pub unsafe fn copy_to_mapped(src: &[u8], dst: *mut u8, par_min: usize, chunk: usize) {
    if src.len() < par_min {
        // SAFETY: this function's contract.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        return;
    }
    // `usize` is carried across the thread boundary because `*mut u8` is not `Send`.
    let base = dst as usize;
    src.par_chunks(chunk).enumerate().for_each(|(i, c)| {
        let off = i * chunk;
        // SAFETY: this function's contract; each chunk writes its own range of `dst`.
        unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (base + off) as *mut u8, c.len()) };
    });
}

/// A ring of REUSED, fixed-size staging buffers — the weight-upload path on every device.
///
/// The old path allocated a fresh DEDICATED staging buffer as large as each tensor, memcpy'd into
/// it, submitted a copy, then `vkQueueWaitIdle`'d and freed it — per tensor. That serialized the
/// host memcpy against the DMA and paid an allocate/submit/stall/free cycle 443 times.
///
/// Here the ring is allocated ONCE per load. Big tensors are chunked across slots, and each slot
/// carries its own command buffer + fence, so while slot N's DMA is in flight the host is already
/// memcpy'ing into slot N+1 — the copy engine and the CPU overlap instead of taking turns. A slot
/// is only waited on when it is reused (its fence), never after every tensor. That overlap is the
/// whole point: it hides the PCIe crossing behind a full-speed system-RAM memcpy.
pub struct StagingRing {
    /// Fixed-size host-visible staging slots (`RING_SLOTS` × `RING_SLOT_BYTES`).
    pub(crate) bufs: Vec<VkBuffer>,
    pub(crate) cmds: Vec<vk::CommandBuffer>,
    pub(crate) fences: Vec<vk::Fence>,
    /// Whether slot `i` has work in flight that its fence must be waited on before reuse.
    pub(crate) busy: Vec<bool>,
    pub(crate) next: usize,
}

/// Staging-ring geometry: enough slots to keep the copy engine fed while the host fills the next.
pub const RING_SLOTS: usize = 4;

pub const RING_SLOT_BYTES: usize = 32 * 1024 * 1024;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Copy `src` into device-local `dst_buf` through the REUSED staging ring (see [`StagingRing`])
    /// — the weight-load path on a device without ReBAR.
    ///
    /// The tensor is chunked across fixed-size slots. For each chunk we wait only on the fence of
    /// the slot we are about to REUSE (not on the queue as a whole), memcpy into it, and submit its
    /// copy. With `RING_SLOTS` slots in flight the host's memcpy for chunk N+1 overlaps the DMA of
    /// chunk N, instead of the old `queue_wait_idle`-after-every-tensor lockstep.
    ///
    /// Uploads are not awaited here. Each copy ends with a barrier to later compute and copies on
    /// the queue; a recorder waits for the copies still in flight before it records
    /// ([`VulkanShared::settle_staging_ring`]), and [`WeightProgress::drop`] drains the ring.
    ///
    /// `dst_base` is added to every chunk's destination offset — `0` for an ordinary weight buffer
    /// (the tensor owns `dst_buf` outright, so its region starts at byte 0), or a resident-BDA
    /// sub-tensor's `sub_offset` when `dst_buf` is actually a whole arena BLOCK shared with other
    /// tensors (see [`Backing::BdaSub`]) — without it every such tensor would land at the block's
    /// byte 0 and overwrite whatever the previous tensor wrote there.
    pub(crate) fn upload_staged_ring(
        &self,
        dst_buf: vk::Buffer,
        dst_base: u64,
        src: &[u8],
    ) -> Result<()> {
        let device = &self.shared.device;
        let mut guard = self
            .shared
            .staging_ring
            .lock()
            .expect("staging_ring lock poisoned");
        if guard.is_none() {
            *guard = Some(self.make_staging_ring()?);
        }
        let ring = guard.as_mut().expect("just built");

        let mut off = 0usize;
        while off < src.len() {
            let n = (src.len() - off).min(RING_SLOT_BYTES);
            let i = ring.next;
            ring.next = (ring.next + 1) % RING_SLOTS;

            // Reuse of a slot is the ONLY place we block: wait for its previous copy to land.
            if ring.busy[i] {
                self.shared.wait_fences(&[ring.fences[i]], &|| {
                    "a weight-upload staging copy".to_string()
                })?;
                ring.busy[i] = false;
            }
            // SAFETY: the fence is this ring's and not in flight: a busy slot was just waited.
            unsafe { device.reset_fences(&[ring.fences[i]]) }
                .map_err(|e| be(format!("staging ring reset_fences: {e}")))?;

            let ptr = ring.bufs[i]
                .mapped_ptr()
                .ok_or_else(|| be("staging ring slot is not mapped"))?;
            // SAFETY: the slot's buffer maps `RING_SLOT_BYTES` at `ptr`, which `n` does not
            // exceed; its copy is not in flight (waited above), and the ring's lock keeps other
            // threads out of it.
            unsafe { copy_to_mapped(&src[off..off + n], ptr, UPLOAD_PAR_MIN, UPLOAD_PAR_CHUNK) };

            let cmd = ring.cmds[i];
            // SAFETY: the slot's command buffer is not in flight (waited above); it, the slot's
            // buffer and fence are the ring's. `dst_buf` with `dst_base + src.len()` inside it is
            // what the caller passes (`upload` checks the extent). The ring's lock is held, but the
            // queue's and the pool's external synchronisation is the caller's
            // (`VulkanShared::cmd_pool`). Each copy is waited before a recording reads it
            // (`settle_staging_ring`).
            unsafe {
                device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| be(format!("staging ring reset_command_buffer: {e}")))?;
                device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| be(format!("staging ring begin_command_buffer: {e}")))?;
                device.cmd_copy_buffer(
                    cmd,
                    ring.bufs[i].buffer,
                    dst_buf,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: dst_base + off as u64,
                        size: n as u64,
                    }],
                );
                // Make the copy visible to every later compute read and copy on the queue: a
                // recorder opens with no barrier of its own, and its first dispatch may read
                // this weight.
                let mb = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_READ
                            | vk::AccessFlags::TRANSFER_WRITE,
                    );
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
                device
                    .end_command_buffer(cmd)
                    .map_err(|e| be(format!("staging ring end_command_buffer: {e}")))?;

                let cmds = [cmd];
                let submit = vk::SubmitInfo::default().command_buffers(&cmds);
                self.shared.live()?;
                device
                    .queue_submit(self.shared.queue, &[submit], ring.fences[i])
                    .map_err(|e| self.shared.submit_failed(e, "a staging-ring copy"))?;
            }
            ring.busy[i] = true;
            off += n;
        }
        Ok(())
    }

    /// Allocate the staging ring's slots, command buffers and fences — ONCE per load.
    fn make_staging_ring(&self) -> Result<StagingRing> {
        match self.weight_ring_placement() {
            RingPlacement::Bar => self.staging_ring_with(|| {
                self.make_buf(RING_SLOT_BYTES, Location::CpuToGpu, "upload_staging")
            }),
            RingPlacement::System => {
                let ty = self.system_ring_memory_type().ok_or_else(|| {
                    be(
                        "memory.staging_ring = system: this device has no host-visible, \
                        host-coherent memory type outside device-local memory for a storage \
                        buffer; set memory.staging_ring to bar or auto"
                            .to_string(),
                    )
                })?;
                let counted = self.shared.caps.unified_memory;
                self.staging_ring_with(|| self.alloc_host_mapped(RING_SLOT_BYTES, ty, counted))
            }
        }
    }

    /// [`Self::make_staging_ring`] with each slot's buffer made by `slot`, so the placement probe
    /// (`uma_probe.rs`) can put the slots in a memory type of its choosing.
    pub(crate) fn staging_ring_with(
        &self,
        mut slot: impl FnMut() -> Result<VkBuffer>,
    ) -> Result<StagingRing> {
        let device = &self.shared.device;
        let pool = *self.shared.cmd_pool.lock().expect("cmd_pool lock poisoned");
        // SAFETY: `pool` is this device's command pool; its external synchronisation is the
        // caller's (`VulkanShared::cmd_pool`).
        let cmds = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(RING_SLOTS as u32),
            )
        }
        .map_err(|e| be(format!("staging ring allocate_command_buffers: {e}")))?;

        struct RingCleanup<'a> {
            shared: &'a VulkanShared,
            cmds: Vec<vk::CommandBuffer>,
            fences: Vec<vk::Fence>,
        }
        impl Drop for RingCleanup<'_> {
            fn drop(&mut self) {
                let device = &self.shared.device;
                // SAFETY: the fences and command buffers were created here and never submitted.
                unsafe {
                    for f in self.fences.drain(..) {
                        device.destroy_fence(f, None);
                    }
                    if !self.cmds.is_empty() {
                        let pool = *self
                            .shared
                            .cmd_pool
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        device.free_command_buffers(pool, &self.cmds);
                    }
                }
            }
        }
        let mut guard = RingCleanup {
            shared: &self.shared,
            cmds,
            fences: Vec::with_capacity(RING_SLOTS),
        };
        let mut bufs = Vec::with_capacity(RING_SLOTS);
        for _ in 0..RING_SLOTS {
            bufs.push(slot()?);
            guard.fences.push(
                // SAFETY: `device` is live and the create info is a default.
                unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                    .map_err(|e| be(format!("staging ring create_fence: {e}")))?,
            );
        }
        let cmds = std::mem::take(&mut guard.cmds);
        let fences = std::mem::take(&mut guard.fences);
        Ok(StagingRing {
            bufs,
            cmds,
            fences,
            busy: vec![false; RING_SLOTS],
            next: 0,
        })
    }
}
