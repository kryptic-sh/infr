//! One-shot command submission and the device-side copy built on it.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Record a single command into a one-shot command buffer, submit it to the compute queue,
    /// and block until it and everything submitted before it have completed (its leading global
    /// barrier, then a bounded wait on its own fence).
    ///
    /// The closure receives the command buffer handle to record into. Not serialised against
    /// other users of the pool — see `VulkanShared::cmd_pool`.
    pub(crate) fn one_shot(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        self.shared.live()?;
        let device = &self.shared.device;
        let pool = *self.shared.cmd_pool.lock().expect("cmd_pool lock poisoned");

        // SAFETY: `pool` is this device's command pool; its external synchronisation is the
        // caller's (`VulkanShared::cmd_pool`).
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| be(format!("allocate_command_buffers: {e}")))?[0];

        struct CmdGuard<'a> {
            shared: &'a VulkanShared,
            cmd: vk::CommandBuffer,
            armed: bool,
        }
        impl Drop for CmdGuard<'_> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                let pool = *self
                    .shared
                    .cmd_pool
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                // SAFETY: the guard is armed only while `cmd` cannot be executing: it was not
                // submitted, or its wait returned.
                unsafe { self.shared.device.free_command_buffers(pool, &[self.cmd]) };
            }
        }
        let mut guard = CmdGuard {
            shared: &self.shared,
            cmd,
            armed: true,
        };

        // SAFETY: `cmd` was just allocated and is not recording.
        unsafe {
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }
        .map_err(|e| be(format!("begin_command_buffer: {e}")))?;

        // A global barrier first, over everything submitted before: the wait below is on THIS
        // submit's fence, not the queue's idle, so this is what still makes its completion imply
        // all earlier compute and transfer work's (the ordering `vkQueueWaitIdle` used to give).
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        // SAFETY: `cmd` is recording and `mb` outlives the call.
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                stages,
                stages,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }

        f(cmd);

        // `download` reads its staging copy on the host once this returns.
        // SAFETY: `cmd` is recording and was allocated from this device's pool.
        unsafe { end_for_host(device, cmd) }.map_err(|e| be(format!("end_command_buffer: {e}")))?;

        let cmds = [cmd];
        // The wait fence rides on this submit. A submit that failed with an ordinary error queued
        // nothing and the buffer is freed; a failure that poisons the backend leaves it to the GPU
        // that may still be executing it: leaked, not freed.
        let waited = self
            .shared
            .submit_wait(&[vk::SubmitInfo::default().command_buffers(&cmds)], &|| {
                "a one-shot command buffer (copy, fill or probe)".to_string()
            });
        if waited.is_err() && self.shared.poisoned() {
            guard.armed = false;
            return waited;
        }
        drop(guard);
        waited
    }

    /// Device-side copy of byte ranges `(src_off, dst_off, bytes)` from `src` into `dst`, in one
    /// `vkCmdCopyBuffer` — no host bounce. Every range is bounds-checked against both buffers;
    /// empty ranges are dropped (Vulkan rejects a zero-size region).
    pub(crate) fn copy_ranges(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        ranges: &[(usize, usize, usize)],
    ) -> Result<()> {
        let s = as_own_vk_buf(&self.shared, src)?;
        let d = as_own_vk_buf(&self.shared, dst)?;
        // BOTH sides, unlike `upload`/`download` which each have only one device buffer to police.
        // An oversize range here is a `vkCmdCopyBuffer` region that runs off the end of the source
        // and/or the destination — a VUID violation the driver is free to turn into a GPU fault or
        // a silent clobber of whatever sub-tensor happens to sit next in the arena block.
        for &(src_off, dst_off, bytes) in ranges {
            check_extent(
                "copy_buffer",
                "out of",
                src_off.saturating_add(bytes),
                s.size,
            )?;
            check_extent("copy_buffer", "into", dst_off.saturating_add(bytes), d.size)?;
        }
        // Like `upload`: the copied bytes replace what a dispatch last rounded into them.
        for &(_, dst_off, bytes) in ranges {
            self.shared
                .precision
                .forget(d.precision_span(dst_off, bytes as u64));
        }
        // `sub_offset` — 0 for every ordinary buffer (all of today's callers pass KV/state
        // Activations buffers, whose handle IS the tensor), but a resident-BDA sub-tensor shares
        // its block's `vk::Buffer` and lives at its offset within it (see `Backing::BdaSub`), so
        // fold each side's `sub_offset` in the same way `upload`/`download`/`fill_buf` do.
        let regions: Vec<vk::BufferCopy> = ranges
            .iter()
            .filter(|&&(_, _, bytes)| bytes > 0)
            .map(|&(src_off, dst_off, bytes)| vk::BufferCopy {
                src_offset: (s.sub_offset + src_off) as u64,
                dst_offset: (d.sub_offset + dst_off) as u64,
                size: bytes as u64,
            })
            .collect();
        if regions.is_empty() {
            return Ok(());
        }
        let (sb, db) = (s.buffer, d.buffer);
        // one_shot's leading barrier and its wait order this copy against prior and later work.
        // SAFETY: `cmd` is recording; every region was checked to lie inside both buffers above,
        // both are this device's (`as_own_vk_buf`), and `one_shot` waits while both are borrowed.
        self.one_shot(move |cmd| unsafe {
            self.shared.device.cmd_copy_buffer(cmd, sb, db, &regions);
        })
    }
}
