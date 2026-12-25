//! [`DeviceMemory`] for the Vulkan backend.

use std::sync::atomic::Ordering;

use infr_core::backend::{DeviceMemory, PagedMoeLayer};
use infr_core::error::Result;

use crate::VulkanBackend;

impl crate::VulkanShared {
    /// An estimate of the device memory this backend holds that nothing uses, which
    /// [`release_reclaimable`](Self::release_reclaimable) gives back: on a device that reports a
    /// live memory budget, the bytes of the pool's empty device-local blocks
    /// ([`crate::pool::Pool::empty_bytes`]). The allocation guard counts them as in use. Without
    /// a live budget the guard charges each allocation its own size from `device_used`, which an
    /// empty block is not in, so those blocks are already room there and are not counted.
    ///
    /// Not a bound on what a release returns to the device: the trim destroys a whole block, so
    /// it can return more than an estimate taken while the block still held a sub-allocation.
    ///
    /// Takes the pool's lock, so it is never read under it.
    pub(crate) fn reclaimable(&self) -> u64 {
        if self.has_mem_budget {
            self.pool.empty_bytes()
        } else {
            0
        }
    }

    /// Destroy the pool's empty blocks ([`crate::pool::Pool::release`]), returning their bytes:
    /// non-zero whenever there was anything to give back. A poisoned backend leaks them instead,
    /// as it does any buffer (`gpu_wait`).
    ///
    /// With a live memory budget it then waits, for at most `RELEASE_SETTLE`, until the headroom
    /// (the guard's `heapBudget - heapUsage` over the heaps it counts) has risen by at least the
    /// bytes of the blocks (shared,
    /// personal and dedicated) the release destroyed in the memory types of the heaps the guard
    /// counts. Every caller decides on a budget reading taken next, and a driver can go on
    /// counting a freed block against its budget for a while after `vkFreeMemory`, even once its
    /// `heapUsage` has dropped. The headroom is summed over the heaps the guard counts, which on
    /// unified memory is every heap: the guard judges the retried allocation on that sum, and a
    /// heap can lose budget as another loses usage, so a device-local reading alone would end the
    /// wait while the guard still sees nothing. The destroyed bytes are taken over the same heaps,
    /// host types included on unified memory, so the target is the whole rise the guard's sum
    /// should show. The unified-memory spill's own first decision (`device_local_room`) reads the
    /// device-local heaps alone, which the wait does not single out: the sum can reach its target
    /// while the device-local part still lags. The headroom is signed and unclamped because the
    /// guard's own free figure is clamped per heap and at `max_vram` and would then never show
    /// the release. A larger rise ends the wait at once. Without a live budget the guard reads
    /// `device_used`, which the frees have already moved; under Mesa ANV's budget ceiling
    /// (`BudgetCeiling::AnvTracked`) the driver's free figure does not follow this process's own
    /// allocations, so there is nothing to wait for either. A caller that reads no budget next
    /// takes [`release_reclaimable_unsettled`](Self::release_reclaimable_unsettled).
    pub(crate) fn release_reclaimable(&self) -> u64 {
        let anv = matches!(
            self.budget_ceiling.get(),
            Some(Some(crate::BudgetCeiling::AnvTracked(_)))
        );
        let settle = self.has_mem_budget && !anv && !self.poisoned();
        let uma = self.caps.unified_memory;
        let watch = settle.then(|| {
            let counted = crate::CountedHeaps::read(self).counted_types();
            (counted, crate::heap_readings_from(self))
        });
        let (freed, gone) =
            self.release_counting(|ty| watch.as_ref().is_some_and(|(counted, _)| counted[ty]));
        if let Some((_, before)) = watch
            && gone > 0
        {
            crate::vram::wait_for_rise(
                uma,
                &before,
                gone,
                || crate::heap_readings_from(self),
                crate::vram::RELEASE_SETTLE,
                crate::vram::RELEASE_POLL,
            );
        }
        freed
    }

    /// [`release_reclaimable`](Self::release_reclaimable) without the wait for the driver's budget
    /// reading: for a caller that decides on something the release has already moved, such as the
    /// count of live `VkDeviceMemory` objects.
    pub(crate) fn release_reclaimable_unsettled(&self) -> u64 {
        self.release_counting(|_| false).0
    }

    /// [`release_reclaimable_unsettled`](Self::release_reclaimable_unsettled), with the bytes by
    /// which the blocks of the memory types `counted` accepts shrank: both figures from one hold of
    /// the pool's lock ([`crate::pool::Pool::release`]), so no other thread's allocation or free
    /// moves the second.
    fn release_counting(&self, counted: impl Fn(usize) -> bool) -> (u64, u64) {
        if self.poisoned() {
            return (0, 0);
        }
        let released = self.pool.release(counted);
        (released.trimmed, released.destroyed)
    }
}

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

    /// `VulkanShared::release_reclaimable`: the pool's empty blocks, given back, and the driver's
    /// budget settled on the result.
    fn release_reclaimable(&self) {
        self.shared.release_reclaimable();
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
