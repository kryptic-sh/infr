//! The guard that frees a partially built device.

use super::*;

// RAII cleanup for the partially-built device. `ash::Device` has NO `Drop` (only
// `VulkanShared::Drop` frees it), so every `Err`/`?` return below `create_device` would
// otherwise leak the `VkDevice`, command pool, and `VkPipelineCache` (and leave the
// `.seeded.*` wipe tripwire armed) for the whole process life. That is a RECOVERABLE path
// (the seam catches the `Err` and falls back to CPU), so the leak is permanent per launch:
// the subgroup-32 rejection, the `INFR_SUBMIT_DISPATCHES` env guard, `!has_bda`, a failed
// `create_command_pool`, allocator build, or `GpuWait::new` all return here. The instance
// is the process's and is never destroyed here. Holds independent handle CLONES (ash
// handles are trivially copyable and their `Drop` is a no-op), so the success path — which
// transfers `pcache` out and DISARMS this just before the originals move into
// `VulkanShared` — never double-frees.
pub(super) struct DeviceCleanup {
    pub(super) device: Option<ash::Device>,
    pub(super) pool: vk::CommandPool,
    pub(super) pipeline_cache: vk::PipelineCache,
    pub(super) pcache: Option<crate::pcache::PcachePersist>,
    pub(super) armed: bool,
}
impl Drop for DeviceCleanup {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Some(pc) = &self.pcache {
            pc.disarm();
        }
        if let Some(device) = &self.device {
            unsafe {
                if self.pipeline_cache != vk::PipelineCache::null() {
                    device.destroy_pipeline_cache(self.pipeline_cache, None);
                }
                if self.pool != vk::CommandPool::null() {
                    device.destroy_command_pool(self.pool, None);
                }
                device.destroy_device(None);
            }
        }
    }
}
