//! The device-memory side of the backend seam: what a backend with a room of its own answers.

use crate::error::Result;

/// One expert layer a backend still serves from its paged-MoE cache, as the safe-point promotion
/// policy reads it (`seam::MoePromotion`): the layer's index, the placeholder buffer
/// identities its role banks were registered under, and the bytes a resident promotion of it takes.
#[derive(Clone, Debug)]
pub struct PagedMoeLayer {
    pub layer: usize,
    pub buf_ids: Vec<usize>,
    pub bytes: u64,
}

/// The device memory a backend manages, reached through
/// [`Backend::memory`](super::Backend::memory): the room it can still allocate, what it can give
/// back, what it holds back after the KV cache, its KV spill and its paged MoE layers. The methods
/// have no defaults, so a backend with a room answers all of them; only the Vulkan backend has one
/// today.
pub trait DeviceMemory {
    /// Bytes a new device-local allocation may still take RIGHT NOW, as this backend's own
    /// allocation guard sees it — the live answer to "what is left?", including everything a
    /// pre-load estimate cannot know: allocator block tails, the driver's own
    /// pipeline/descriptor/command-buffer memory, and other processes on the same device (the
    /// weight-upload staging ring is already freed before the post-load room is read).
    ///
    /// A backend with no such budget to report has no [`Backend::memory`](super::Backend::memory),
    /// and every caller then keeps whatever estimate it already had. This is a MEASUREMENT and
    /// outranks any estimate of the same bytes: the runner re-sizes the KV cache against it once
    /// the weights are resident (`generate_dense_backend`'s cold init), which is the one moment the
    /// device can be asked instead of predicted.
    fn alloc_room(&self) -> u64;
    /// An estimate of the device memory this backend holds that nothing uses, which it gives back
    /// before it refuses an allocation or sends a KV buffer to system RAM for want of room (on
    /// Vulkan: the activation buffers held for reuse and the allocator's empty blocks,
    /// `VulkanShared::reclaimable`). It is not in [`alloc_room`](Self::alloc_room), which stays
    /// what the allocation guard sees before that release.
    ///
    /// Add it to that room where the room prices where a `kv.overflow` placement puts a KV cache
    /// (`kv_spill_split`), since the placement counts it, and in the runner's KV refusal after the
    /// load (`refuse_unallocatable_kv`), which must not be stricter than the guard's
    /// release-and-retry; every other refusal reads the bare room. A difference of two room
    /// readings takes it on both readings or on neither. The seam states the rule once, with
    /// every caller, in `refuse_unallocatable_kv`'s doc. `0` for a backend that holds nothing
    /// back.
    fn reclaimable(&self) -> u64;
    /// Give back now what [`reclaimable`](Self::reclaimable) estimates, and wait for the device's
    /// own reading to show it. The estimate is not what a release returns: a driver can count a
    /// freed block in more than one heap, so a split priced from `room + reclaimable` and a
    /// `kv.overflow` placement that releases part-way disagree by the difference. The runner calls
    /// this before it reads the room it prices a spill from, so the placement has nothing left to
    /// release and the price is the room the placement sees.
    fn release_reclaimable(&self);
    /// Whether [`alloc_room`](Self::alloc_room) is a LIVE figure — free memory as the driver
    /// reports it right now, with other processes' holdings and this process's own allocations
    /// already netted out — rather than a best-effort total. The safe-point MoE promotion policy
    /// only runs on a live budget: a figure that does not move with allocations cannot measure the
    /// room a later free returned. The Vulkan backend answers with whether its driver
    /// reports `VK_EXT_memory_budget`.
    fn live_budget(&self) -> bool;
    /// The device memory a live session commits AFTER its KV cache — compute pipelines,
    /// descriptor pools, command buffers — that the post-load context fit and every placement
    /// budget after the cache must hold free. The Vulkan backend answers with the value its
    /// snapshot carries (`VramInfo::post_kv_reserve`, `memory.post_kv_reserve_mib`).
    fn post_kv_reserve(&self) -> u64;
    /// High-water mark of concurrently-live
    /// [`BufferUsage::Activations`](super::BufferUsage::Activations) bytes since this backend was
    /// created. The oracle for the seam's activation reserve: the reserve is a PREDICTION of this
    /// number, so a session that ends with a peak above what it reserved has a reserve that is
    /// wrong, and says so (`generate_dense_backend`'s post-generation check) instead of waiting to
    /// fail an allocation on some other model.
    fn activation_peak(&self) -> u64;
    /// Whether this backend spills KV buffers to system RAM under `kv.overflow` at all, which the
    /// context ladder reads so it spills only a cache the backend will place that way. The Vulkan
    /// backend's rule is `infr_vulkan::kv_spill_armed`.
    fn kv_spill_armed(&self) -> bool;
    /// Whether this backend places weights, KV cache, and activations directly in host-visible
    /// system memory (`memory.placement = system` on an integrated GPU), so paging, dense layer
    /// streaming, and a host weight tier have nothing to move.
    fn system_placement(&self) -> bool {
        false
    }
    /// The device memory a VRAM-first KV spill (the Vulkan `INFR_KV_OVERFLOW` path) must leave
    /// free: from now on a `BufferUsage::KvCache` buffer is placed in device memory only when the
    /// room left after it is at least `bytes`, and in system RAM otherwise. One value per backend,
    /// whatever number of sessions or slots allocate on it: the last call wins, and the backend
    /// never resets it. The runner sets it around each cold init of a spill-armed session — to the
    /// reserve for a cache the ladder spilled, to `0` while it allocates one the ladder served
    /// whole (fitted with the reserve already left over), and back to the reserve after, for what
    /// is allocated later (forks, recurrent-state snapshots). One figure serves every slot of a
    /// session because slots take turns on the device step by step and a step's activations are
    /// released with it.
    fn set_kv_spill_reserve(&self, bytes: u64);
    /// The expert layers this backend still serves from its paged-MoE cache, in layer order, with
    /// the placeholder identities and resident bytes a promotion takes. Empty for a
    /// model that pages nothing, and for a paged model once every lazy layer has been promoted.
    ///
    /// The safe-point promotion policy reads this rather than re-deriving the set: a promoted layer
    /// leaves the backend's table, so "the next un-promoted layer" is the first entry, and a run
    /// that never pages pays one empty `Vec`.
    fn moe_paged_layers(&self) -> Vec<PagedMoeLayer>;
    /// Promote one paged MoE expert layer — `layer`'s role banks, identified by the placeholder
    /// `buf_ids` from [`moe_paged_layers`](Self::moe_paged_layers) — into resident VRAM and stop
    /// paging it.
    ///
    /// A SAFE-POINT operation: call it between forwards, never during one. Failure leaves the layer
    /// paged and is expected (a refused allocation is how a run learns the room is not there);
    /// success and every no-op answer alike must leave the model running.
    fn promote_paged_moe_layer(&self, layer: usize, buf_ids: &[usize]) -> Result<()>;
}
