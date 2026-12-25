//! [`DeviceMemory`] for the Vulkan backend.

use std::sync::atomic::Ordering;

use infr_core::backend::{DeviceMemory, PagedMoeLayer};
use infr_core::error::Result;

use crate::VulkanBackend;

impl VulkanBackend {
    /// Whether this backend resolved `memory.placement = system` (integrated GPU placing weights,
    /// KV cache, and activations directly in host-visible system memory).
    pub fn system_placement(&self) -> bool {
        self.shared.memory_plan.placement_mode() == crate::PlacementMode::System
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl DeviceMemory for VulkanBackend {
    /// The dyn spelling of the inherent [`alloc_room`](Self::alloc_room). What makes it worth
    /// reaching for through the trait: read AFTER the weights are resident and their upload
    /// staging is freed, it prices the arena's block tails and the driver's own memory as FACT,
    /// where every pre-load estimate of the same bytes is a model (measured on gemma-4-31B
    /// UD-Q5_K_XL: the weight footprint alone is 2.2% under what the arena commits, and 187 MiB of
    /// driver-side memory exists that no footprint has a term for).
    fn alloc_room(&self) -> u64 {
        self.alloc_room()
    }

    /// [`VramInfo::held`](crate::VramInfo::held) as it reads now (`VulkanShared::reclaimable`):
    /// what this backend's KV placement and refused allocations give back before they give up on
    /// device memory.
    fn reclaimable(&self) -> u64 {
        self.shared.reclaimable()
    }

    /// `VulkanShared::release_recycled`: the held activation buffers and the pool's empty blocks,
    /// given back, and the driver's budget settled on the result.
    fn release_reclaimable(&self) {
        self.shared.release_recycled();
    }

    /// `VK_EXT_memory_budget` present: the free figure the guard reads is live, so the delta the
    /// safe-point MoE promotion policy measures is meaningful.
    fn live_budget(&self) -> bool {
        self.shared.has_mem_budget
    }

    /// The reserve this backend's snapshot carries (`memory.post_kv_reserve_mib`), so the seam's
    /// post-load fit and every budget that follows the KV cache hold back the device's own value.
    fn post_kv_reserve(&self) -> u64 {
        self.vram().post_kv_reserve
    }

    fn activation_peak(&self) -> u64 {
        self.shared.act_peak.load(Ordering::Relaxed)
    }

    fn kv_spill_armed(&self) -> bool {
        self.spill_armed()
    }

    fn system_placement(&self) -> bool {
        Self::system_placement(self)
    }

    fn set_kv_spill_reserve(&self, bytes: u64) {
        self.shared.kv_spill_reserve.store(bytes, Ordering::Relaxed);
    }

    fn moe_paged_layers(&self) -> Vec<PagedMoeLayer> {
        self.paged_moe_layers()
    }

    /// [`VulkanBackend::promote_moe_layer`], after which the layer leaves the live paged set the
    /// policy reads — including when the pager no longer holds it, so a stale entry
    /// cannot be asked for on every safe point.
    fn promote_paged_moe_layer(&self, layer: usize, buf_ids: &[usize]) -> Result<()> {
        Self::promote_moe_layer(self, buf_ids)?;
        let mut table = self
            .moe_paged_layers
            .lock()
            .expect("moe_paged_layers lock poisoned");
        if let Some(entry) = table.get_mut(layer)
            && entry.0 == buf_ids
        {
            *entry = (Vec::new(), 0);
        }
        Ok(())
    }
}
