//! The op tap's copy ([`crate::op_tap`]): a buffer copy the recorder does not count, tag or track.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Recorder<'_> {
    /// Copy `bytes` from the start of `src` to the start of `dst`, between two full barriers, so
    /// that the copy reads what was recorded before it and nothing recorded after it overwrites
    /// what it reads. Unlike [`Recorder::copy`] it leaves the hazard state, the dispatch count,
    /// the profiler and the precision log as they were. A copy that does not fit its buffers
    /// records nothing and fails the recording.
    pub(crate) fn tap_copy(&self, src: &dyn Buffer, dst: &dyn Buffer, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let (from, to) = (Self::vk_of(src).extent(), Self::vk_of(dst).extent());
        if let Err(e) = crate::buffer::check_copy_ranges(from, 0, to, 0, bytes) {
            self.fail(e);
            return;
        }
        let device = &self.be.shared.device;
        let region = vk::BufferCopy {
            src_offset: Self::vk_of(src).sub_offset as u64,
            dst_offset: Self::vk_of(dst).sub_offset as u64,
            size: bytes as u64,
        };
        self.tap_barrier();
        // SAFETY: `self.cmd` is this recorder's open command buffer on `device`; `bytes > 0` and
        // `check_copy_ranges` verified `[0, bytes)` fits both buffers. The caller holds `src` and
        // `dst` alive until the GPU finishes with this recording (or its last replay).
        unsafe {
            device.cmd_copy_buffer(
                self.cmd.get(),
                Self::vk_handle(src),
                Self::vk_handle(dst),
                &[region],
            );
        }
        self.tap_barrier();
    }

    fn tap_barrier(&self) {
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        let writes = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(writes)
            .dst_access_mask(
                writes
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::HOST_READ,
            );
        // SAFETY: `self.cmd` is this recorder's open command buffer on `self.be.shared.device`,
        // and `mb` is a local barrier struct valid for this call.
        unsafe {
            self.be.shared.device.cmd_pipeline_barrier(
                self.cmd.get(),
                stages,
                stages | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }
    }
}
