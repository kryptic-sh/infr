//! The pipeline cache of a new device, seeded from disk.

use super::*;

/// The device's pipeline cache, or a null handle where none could be created. It and its on-disk
/// half are registered with `cleanup`.
pub(super) fn create_pipeline_cache(
    device: &ash::Device,
    props: &vk::PhysicalDeviceProperties,
    disk: bool,
    cleanup: &mut DeviceCleanup,
) -> vk::PipelineCache {
    // ── on-disk pipeline cache (see `pcache.rs`) ───────────────────────────
    cleanup.pcache = crate::pcache::PcachePersist::new(props, disk);
    let initial = cleanup
        .pcache
        .as_ref()
        .and_then(|p| p.load())
        .unwrap_or_default();
    let mut pc_info = vk::PipelineCacheCreateInfo::default();
    if !initial.is_empty() {
        pc_info = pc_info.initial_data(&initial);
    }
    // A corrupt-but-well-enveloped blob can still fail creation: retry empty, never fatal.
    // SAFETY: `device` is live and `pc_info`, with the `initial` bytes it points at, outlives the
    // call. Vulkan asks that the bytes come from `vkGetPipelineCacheData` of this driver:
    // `PcachePersist::load` returns only a blob whose checksum and driver key match, which does not
    // prove who wrote the file.
    // The fallback: `device` is live and its create info is a local.
    let pipeline_cache = unsafe { device.create_pipeline_cache(&pc_info, None) }
        .or_else(|_| unsafe {
            device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
        })
        .unwrap_or(vk::PipelineCache::null());
    cleanup.pipeline_cache = pipeline_cache;
    pipeline_cache
}
