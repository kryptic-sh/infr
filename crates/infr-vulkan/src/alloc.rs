//! Buffer allocation: the backend's buffers, pooled and KV.

use super::*;

mod bda_arena;
mod guard;
mod import;
mod mapped;

pub use bda_arena::*;
pub use guard::*;
#[cfg(all(test, windows))]
pub use import::max_buffer_size;
#[cfg(test)]
pub use import::{AMD_BITS, ImportHandle, import_alignment};

/// The generic default of the two `memory.*` VRAM reserves (`memory.guard_headroom_mib` and
/// `memory.post_kv_reserve_mib`), in bytes: what [`VramInfo::default`] carries and what each of
/// those parameters resolves to where no row or override sizes it. A device's table row can set
/// either lower (or higher) from what it measured there.
pub const GENERIC_RESERVE: u64 = 256 * 1024 * 1024;

/// The generic default of `memory.weight_overhead_bp`, in parts per ten thousand (2%): what
/// [`VramInfo::default`] carries and what the parameter resolves to where no row or override sizes
/// it.
pub const GENERIC_WEIGHT_OVERHEAD_BP: u32 = 200;

/// Smallest buffer [`VulkanBackend::make_buf_ex`] gives its own dedicated `VkDeviceMemory`; a
/// smaller one is sub-allocated from one of the pool's shared blocks. KV cache buffers are
/// dedicated whatever their size (see `make_alloc`), as are the `memory.act_arena` buffer and any
/// other pooled allocation at this size or above ([`pool::dedicates`]).
pub const DEDICATED_MIN: u64 = 32 * 1024 * 1024;

/// Byte span a device-local `vkCmdFillBuffer` must cover to fully zero-init (calloc contract) a
/// buffer whose LOGICAL size is `logical_size`. `vkCmdFillBuffer` requires a 4-byte-multiple size,
/// so round UP — the old `size / 4 * 4` truncation left the trailing 1-3 bytes of a
/// non-multiple-of-4 buffer holding recycled VRAM, violating `Backend::alloc`'s zero-init
/// guarantee. The backing buffer is CREATED at this same rounded size (see `make_buf_ex` /
/// `alloc_kv_host`), so the rounded fill stays in-bounds (`dstOffset + size <= buffer size`).
/// Identity for any 4-aligned size — every current tensor is 4-aligned, so the fill is byte-for-
/// byte what it was before this rounding existed.
pub fn fill_span(logical_size: usize) -> u64 {
    (logical_size as u64).next_multiple_of(4)
}

/// The `VkBufferCreateInfo::size` of a buffer of `logical_size` bytes: its [`fill_span`], and a
/// word for an empty one, since Vulkan refuses a zero-sized buffer
/// (`VUID-VkBufferCreateInfo-size-00912`).
pub fn create_size(logical_size: usize) -> u64 {
    fill_span(logical_size).max(4)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    // ── internal helpers ──────────────────────────────────────────────────────

    /// Live `VkDeviceMemory` objects this backend holds, exactly: every block the pool's heap holds
    /// (shared, personal and dedicated; heapr owns them, so its count is the one) plus those the
    /// backend allocated itself (`raw_memory_allocations`, which includes a P2P export or import
    /// and a host-pointer import). Takes the pool's lock to sum the adapter's per-type counters,
    /// so it is for a test, `prof.vram` and the KV allocation-count check
    /// (`admit_memory_allocation`, once per KV buffer), not for every allocation.
    pub fn device_memory_allocations(&self) -> u64 {
        self.shared.memory_objects()
    }

    /// The block tunables this backend's pool was built with, for a test that builds a pool of
    /// its own on the same device.
    #[cfg(test)]
    pub(crate) fn block_sizing(&self) -> pool::BlockSizing {
        pool::BlockSizing::from_tuning(&self.shared.tuning, self.shared.has_mem_budget)
    }

    /// `maxMemoryAllocationCount`, read at construction: how many `VkDeviceMemory` objects this
    /// device allows at once.
    pub fn max_device_memory_allocations(&self) -> u64 {
        self.shared.max_memory_allocations
    }

    /// First memory type compatible with `type_bits` (from a buffer's requirements) and `props`.
    #[cfg(test)]
    pub(crate) fn find_memory_type(
        &self,
        type_bits: u32,
        props: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let mp = self.shared.memory_plan.props();
        (0..reported_types(mp).len() as u32).find(|&i| {
            (type_bits & (1 << i)) != 0
                && mp.memory_types[i as usize].property_flags.contains(props)
        })
    }

    pub(crate) fn make_buf(
        &self,
        size: usize,
        location: Location,
        label: &str,
    ) -> Result<VkBuffer> {
        self.make_buf_ex(size, location, label, false, false)
    }

    /// Provision the `W_hat` scratch of the native EXL3 path to at least `bytes`: the one buffer
    /// every trellis linear past `EXL3_MROW_MAX` rows dequantizes into for the f16 GEMM, which
    /// reads it by device address. `compile` calls this for every graph that has such a linear,
    /// so a failure to allocate surfaces there, before any recording, and `execute` never
    /// allocates or grows it ([`Self::exl3_scratch`] only looks it up). A graph that needs more
    /// than the buffer holds replaces it after the device has finished with the old one. That is
    /// safe because no recording can name the old buffer: a static execute records and submits
    /// inside one call, and the record-once replay tapes are single-row decode graphs, which
    /// dequantize nothing.
    ///
    /// Exclusive use: the scratch is one buffer per backend, so two executes running at once would
    /// dequantize into it over each other. They cannot: a backend is not driven from two threads at
    /// once (its shared command pool rests on the same rule, see `cmd_pool`), and under `infr serve
    /// --parallel N` the per-step baton (`StepGate`) is what takes the turns; a step records,
    /// submits and waits for its whole forward inside its turn. Every `execute` is therefore the
    /// scratch's only user while it runs. A graph that needs more than the buffer holds (a span or
    /// partial-layer graph has a smaller maximum than a full one compiled after it) grows it in
    /// `compile`, and that is safe for the same reason: `compile` and `execute` take turns under
    /// the baton (the prefill chunk loop in `seam/runner/prefill.rs` compiles each chunk's graph
    /// after taking its turn), so no other sequence is recording against the old buffer while it is
    /// replaced.
    ///
    /// The buffer lives as long as the backend, which is as long as the model it serves (each
    /// loaded model owns its backend, like its weight arenas), so unloading the model frees it.
    pub fn provision_exl3_scratch(&self, bytes: usize) -> Result<()> {
        let mut slot = self
            .exl3_scratch
            .lock()
            .expect("exl3_scratch lock poisoned");
        if slot.as_ref().is_some_and(|b| b.len_bytes() >= bytes) {
            return Ok(());
        }
        if slot.is_some() {
            Backend::sync(self)?;
            *slot = None;
        }
        *slot = Some(self.alloc_arena_bda(bytes)?.0.into());
        Ok(())
    }

    /// The scratch [`Self::provision_exl3_scratch`] made, at least `bytes` long. An execute that
    /// finds none big enough is a graph that skipped `compile`, and fails loudly rather than
    /// allocating mid-recording.
    pub fn exl3_scratch(&self, bytes: usize) -> Result<std::sync::Arc<dyn Buffer>> {
        self.exl3_scratch
            .lock()
            .expect("exl3_scratch lock poisoned")
            .as_ref()
            .filter(|b| b.len_bytes() >= bytes)
            .cloned()
            .ok_or_else(|| {
                be(format!(
                    "vulkan: the EXL3 W_hat scratch ({bytes} bytes needed) was not provisioned; \
                     `compile` provisions it for every graph with a trellis linear past \
                     EXL3_MROW_MAX rows"
                ))
            })
    }

    /// Allocate the paged-MoE expert arena as a `bufferDeviceAddress` buffer and return it with its
    /// 64-bit `VkDeviceAddress`. Unlike a plain SSBO arena (capped at `maxStorageBufferRange`), the
    /// paged expert kernels read this through a `GL_EXT_buffer_reference` pointer, so it may be as
    /// large as VRAM allows. Always a dedicated GpuOnly allocation, budget-guarded like any weight;
    /// the `SHADER_DEVICE_ADDRESS` usage + the allocator's DEVICE_ADDRESS memory flag are what let
    /// `get_buffer_device_address` succeed.
    pub fn alloc_arena_bda(&self, bytes: usize) -> Result<(Box<dyn Buffer>, u64)> {
        // A poisoned backend allocates nothing (see `gpu_wait`).
        self.shared.live()?;
        let buf = self.make_buf_class(
            bytes,
            BufferClass::PagerArena,
            Location::GpuOnly,
            "moe-arena",
            pool::PoolUse::Dedicated,
            true,
        )?;
        // `make_buf_class(device_address=true)` already queried + stored this handle's address in
        // `own_addr` — reuse it rather than issuing a second identical `get_buffer_device_address`.
        let addr = buf
            .own_addr
            .expect("moe-arena built with device_address=true carries an own_addr");
        Ok((Box::new(buf) as Box<dyn Buffer>, addr))
    }

    /// Allocate the paged MoE session's staging ring: a persistently mapped host-visible staging
    /// buffer that also carries a `VkDeviceAddress`, so a whole-layer `touch_all` prefill can
    /// write a layer into one ring half and have the expert kernels read it directly by 64-bit
    /// pointer (no per-expert LUT hop). Uses the staging-ring placement: on a ReBAR device the
    /// memory is device-local host-visible VRAM; elsewhere it is host RAM and the ring is used
    /// only for the per-expert copies.
    pub(crate) fn alloc_staging_bda(&self, bytes: usize) -> Result<Box<dyn Buffer>> {
        self.shared.live()?;
        let buf = self.make_buf_class(
            bytes,
            BufferClass::StagingRing,
            Location::CpuToGpu,
            "pager-ring",
            pool::PoolUse::Other,
            true,
        )?;
        #[cfg(debug_assertions)]
        self.fill_buf(&buf, 0xFF)?;
        #[cfg(not(debug_assertions))]
        if self.cfg.debug.poison_uninit {
            self.fill_buf(&buf, 0xFF)?;
        }
        Ok(Box::new(buf))
    }

    /// [`make_buf`](Self::make_buf) with an explicit dedicated-allocation override. Post-load
    /// memory hygiene: `force_dedicated` bypasses the pool's shared (sub-allocating)
    /// memory blocks entirely, so a TRANSIENT buffer frees its `VkDeviceMemory` fully on drop.
    /// Without it, sub-block transients grow shared blocks the pool then RETAINS: its policy
    /// (`pool::BlockPolicy`, at its default gpu-allocator 0.28's rule) destroys an emptied shared
    /// block only while another shared block exists in the same memory type, and only a refused
    /// allocation trims the last one (`VulkanShared::release_reclaimable`) — so the last
    /// host-visible block (up to `pool::MAX_HOST_BLOCK`, and a device-local one of up to
    /// `pool::MAX_DEVICE_BLOCK`) would sit empty in the ReBAR heap until one did. Used by the
    /// weight-upload staging path (`staging.rs`) and by every KV cache buffer (`make_alloc`); never
    /// on a per-token path (a dedicated allocation costs a `vkAllocateMemory`, fine once per tensor at
    /// load or per KV buffer at a slot's allocation, wrong per token).
    ///
    /// An allocation that is refused, by the guard or by the driver, destroys the pool's empty
    /// blocks and is tried once more: they are device memory in use that nothing is using.
    pub(crate) fn make_buf_ex(
        &self,
        size: usize,
        location: Location,
        label: &str,
        force_dedicated: bool,
        device_address: bool,
    ) -> Result<VkBuffer> {
        let pool_use = if force_dedicated {
            pool::PoolUse::Dedicated
        } else {
            pool::PoolUse::Other
        };
        self.make_buf_class(
            size,
            BufferClass::from_location(location),
            location,
            label,
            pool_use,
            device_address,
        )
    }

    /// [`make_buf_ex`](Self::make_buf_ex) for an explicit [`BufferClass`] and [`pool::PoolUse`].
    pub(crate) fn make_buf_class(
        &self,
        size: usize,
        class: BufferClass,
        location: Location,
        label: &str,
        pool_use: pool::PoolUse,
        device_address: bool,
    ) -> Result<VkBuffer> {
        pool::try_after_release(
            || self.make_buf_ex_once(size, class, location, label, pool_use, device_address),
            || {
                if location == Location::GpuOnly {
                    self.shared.release_reclaimable()
                } else {
                    0
                }
            },
        )
    }

    /// One attempt at [`make_buf_class`](Self::make_buf_class). A request bigger than the heap its
    /// memory type is in fails as [`pool::Failed`] that a retry cannot cure.
    fn make_buf_ex_once(
        &self,
        size: usize,
        class: BufferClass,
        location: Location,
        label: &str,
        pool_use: pool::PoolUse,
        device_address: bool,
    ) -> std::result::Result<VkBuffer, pool::Failed> {
        // `device_address` (the paged-MoE / resident-BDA arena blocks): add SHADER_DEVICE_ADDRESS
        // so the buffer can be handed to a shader as a 64-bit pointer. Its backing memory needs the
        // matching DEVICE_ADDRESS alloc flag — the pool sets it on every block (`Pool::new`), on the
        // pooled path below and on the UMA-overflow spill's (`alloc_vram_mapped`) alike.
        let usage = if device_address {
            vk::BufferUsageFlags::from_raw(
                BUFFER_USAGE.as_raw() | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
            )
        } else {
            BUFFER_USAGE
        };
        // Created at the 4-byte-rounded size (`create_size`) so the device-local zero-init can
        // cover the whole logical extent — see `fill_span`. Identity for any 4-aligned `size` (all
        // current tensors), so `requirements.size`/the address are unchanged on every live path.
        let buf_ci = vk::BufferCreateInfo::default()
            .size(create_size(size))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        // SAFETY: `buf_ci` is a local with a non-zero size (`create_size`).
        let buffer = unsafe { self.shared.device.create_buffer(&buf_ci, None) }
            .map_err(|e| be(format!("create_buffer: {e}")))?;

        // SAFETY: `buffer` was just created on this device.
        let requirements = unsafe { self.shared.device.get_buffer_memory_requirements(buffer) };

        // Large buffers (KV cache, big weights, an activation arena of 32 MiB or more, any
        // allocation at `DEDICATED_MIN` or above) get a DEDICATED exact-size VkDeviceMemory;
        // otherwise they sub-allocate into the pool's shared blocks (up to
        // `pool::MAX_DEVICE_BLOCK`) and waste the remainder (e.g. 3×67MB KV buffers per block
        // leave ~55MB unused — ~0.7GB across a long-context KV cache). Small/transient buffers
        // stay sub-allocated (cheap, pooled).
        let dedicated = pool::dedicates(pool_use, requirements.size).then(|| {
            // SAFETY: `buffer` was created above on this device, is not bound to memory and is
            // destroyed only on the failure paths below, after the pool is done with it, and
            // `requirements.size` is what `vkGetBufferMemoryRequirements` reported for it.
            unsafe { DedicatedBuffer::new(buffer, requirements.size) }
        });

        if self.shared.memory_plan.placement_mode() != PlacementMode::System
            && let Some((ty, dl_avail)) = self.uma_spill_target(location, &requirements)
        {
            return self.spill_buffer(
                buffer,
                size,
                &requirements,
                (ty, dl_avail),
                label,
                device_address,
            );
        }

        let Some(mut types) = self
            .shared
            .memory_plan
            .resolve_for(class, requirements.memory_type_bits)
        else {
            // SAFETY: `buffer` was made above, is bound to nothing and is held by nothing else.
            unsafe { self.shared.device.destroy_buffer(buffer, None) };
            return Err(be(format!(
                "memory plan: no compatible memory type for {label} ({class:?}, type_bits={:#x})",
                requirements.memory_type_bits
            ))
            .into());
        };

        // Per-allocation capacity & live-budget gate for primary heap placement (system placement
        // on integrated GPUs and direct weight uploads): never call `vkAllocateMemory` past a
        // heap's size (`VUID-vkAllocateMemory-pAllocateInfo-01713`), and fall back cleanly to the
        // secondary type (device-local when the system heap fills, or unmapped device-local for
        // staged weight upload) when the primary heap cannot hold this block.
        let check_primary_fit = (self.shared.memory_plan.placement_mode() == PlacementMode::System
            && matches!(
                class,
                BufferClass::Weights
                    | BufferClass::KvCache
                    | BufferClass::Activations
                    | BufferClass::PagerArena
                    | BufferClass::Staging
                    | BufferClass::StagingRing
            ))
            || (class == BufferClass::Weights
                && self
                    .shared
                    .memory_plan
                    .placement(BufferClass::Weights)
                    .upload
                    == UploadMode::Direct);
        if check_primary_fit
            && let (primary_ty, Some(fallback_ty)) = types
            && !self.primary_heap_fits(primary_ty, &requirements)
        {
            types = (fallback_ty, None);
        }

        // Budget guard: fail fast, with a clear error, BEFORE committing device-local memory the
        // budget can't cover (host-visible staging/readback/host-weights are exempt — the guard
        // protects VRAM only). `pool.allocate_pinned` runs it under its lock, charged what the
        // buffer commits: nothing inside a block already open, the whole block when it opens one.
        let admit = |commit| match location {
            Location::GpuOnly => self.check_vram_commit(commit),
            _ => Ok(()),
        };
        let allocation = self
            .shared
            .pool
            .allocate_pinned(
                requirements,
                types,
                location,
                dedicated,
                self.shared.has_mem_budget,
                admit,
            )
            .inspect_err(|_| {
                // Clean up the buffer we created if the guard or the allocation refuses it.
                // SAFETY: `buffer` was made above, is bound to nothing and is held by nothing else.
                unsafe { self.shared.device.destroy_buffer(buffer, None) };
            })?;

        // A host-visible location is one the host reads or writes through the mapping.
        // The pool asks for a coherent type there; this holds the rule whatever it picks.
        if location != Location::GpuOnly
            && let Err(e) = check_host_mappable(label, self.shared.pool.memory_flags(&allocation))
        {
            // SAFETY: `buffer` was made above, is bound to nothing and is held by nothing else.
            unsafe { self.shared.device.destroy_buffer(buffer, None) };
            self.shared.pool.free(allocation);
            return Err(e.into());
        }

        // SAFETY: `allocation` was made for this unbound buffer's requirements, at an aligned
        // offset of its block.
        let bound = unsafe {
            self.shared.device.bind_buffer_memory(
                buffer,
                self.shared.pool.memory(&allocation),
                allocation.offset(),
            )
        };
        if let Err(e) = bound {
            // Nothing owns the buffer or its memory yet, so release both here, as the allocation
            // failure above does for the buffer.
            // SAFETY: `buffer` was made above, is bound to nothing and is held by nothing else.
            unsafe { self.shared.device.destroy_buffer(buffer, None) };
            self.shared.pool.free(allocation);
            return Err(be(format!("bind_buffer_memory: {e}")).into());
        }

        // Charge per-heap accounting and the budget guard's fallback tally (balanced in
        // `VkBuffer::drop` / `VulkanShared::free_pooled`).
        self.shared
            .memory_plan
            .charge(allocation.memory_type(), allocation.size());
        if location == Location::GpuOnly {
            self.shared
                .device_used
                .fetch_add(allocation.size(), Ordering::Relaxed);
        }

        // `device_address` callers added `SHADER_DEVICE_ADDRESS` to the buffer's usage above; the
        // pool carries the device-address flag on every block (see `Pool::new`), so every block it
        // hands back — pooled sub-allocation, personal or dedicated alike — carries the matching
        // memory-allocate flag and the query below is valid without any extra plumbing.
        // SAFETY: `buffer` was made with the device-address usage and is bound to memory carrying
        // the matching flag (`Pool::new`); the feature is enabled.
        let own_addr = device_address.then(|| unsafe {
            self.shared
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        });

        // Read once here: direct `Weights` blocks may use a host-visible type (with explicit
        // flush/invalidate when non-coherent); staged `Weights` stay unmapped so uploads go
        // through the staging ring; every other class requires `host_mappable` (HV|HC).
        let alloc_flags = self.shared.pool.memory_flags(&allocation);
        let is_direct_weight = class == BufferClass::Weights
            && self
                .shared
                .memory_plan
                .placement(BufferClass::Weights)
                .upload
                == UploadMode::Direct;
        let allow_mapped = if class == BufferClass::Weights {
            is_direct_weight && alloc_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        } else {
            host_mappable(alloc_flags)
        };
        let mapped = allow_mapped
            .then(|| self.shared.pool.mapped_ptr(&allocation))
            .flatten();
        let non_coherent = (mapped.is_some()
            && !alloc_flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT))
        .then(|| NonCoherentRange {
            memory: self.shared.pool.memory(&allocation),
            alloc_offset: allocation.offset(),
            block_size: self.shared.pool.block_size(&allocation),
        });

        Ok(VkBuffer {
            shared: Arc::clone(&self.shared),
            buffer,
            backing: Backing::Pooled(ManuallyDrop::new(allocation), mapped),
            size,
            mem_size: requirements.size,
            location,
            sub_offset: 0,
            own_addr,
            act_bytes: 0,
            non_coherent,
            pace: crate::pacing::PaceCell::default(),
        })
    }

    /// Whether an allocation of `requirements` fits the Vulkan heap backing `primary_ty`, checking
    /// `memory_type_bits`, static heap capacity (`heap_used + size <= heap.size`), and live
    /// `VK_EXT_memory_budget` free space (trying `release_reclaimable()` once if short).
    fn primary_heap_fits(&self, primary_ty: u32, requirements: &vk::MemoryRequirements) -> bool {
        if requirements.memory_type_bits & (1 << primary_ty) == 0 {
            return false;
        }
        let Some(heap_idx) = self.shared.memory_plan.heap_of_type(primary_ty) else {
            return false;
        };
        let Some(heap) = self.shared.memory_plan.heaps().get(heap_idx as usize) else {
            return false;
        };
        let check = || {
            let used = self.shared.memory_plan.heap_used(heap_idx as usize);
            let live_free = self.shared.has_mem_budget.then(|| {
                let (_, reading) = memory_reading(&self.shared);
                reading
                    .get(heap_idx as usize)
                    .map_or(0, |&(budget, usage)| {
                        heap_free(
                            budget,
                            usage,
                            heap.size,
                            heap_ceiling(&self.shared, heap_idx as usize),
                        )
                    })
            });
            memory_plan::direct_heap_fits(heap.size, used, live_free, requirements.size)
        };
        if check() {
            return true;
        }
        self.shared.release_reclaimable() > 0 && check()
    }

    /// UMA spill: the overflow memory type to put a buffer with `requirements` in because the
    /// device-local heap is full, with the room that heap has left; `None` to stay on the pool.
    ///
    /// UNIFIED-MEMORY PARTS ONLY (`BufferClass::UmaSpill` resolves to `None` on every discrete GPU,
    /// so a dGPU never even evaluates this — it falls straight through to the pool exactly as
    /// before). Once the synthetic device-local heap is full, the pool would keep resolving
    /// GpuOnly to it and RADV would keep saying yes, right up until the kernel can't validate
    /// the buffer list and the SUBMIT dies. Place the overflow on the non-device-local heap
    /// instead: the same DDR on an APU, though not read as fast under every driver (see
    /// [`MemoryPlan::resolve_for`]). Decided before the guard, which charges a spilled buffer the
    /// memory of its own it takes.
    fn uma_spill_target(
        &self,
        location: Location,
        requirements: &vk::MemoryRequirements,
    ) -> Option<(u32, u64)> {
        if location != Location::GpuOnly {
            return None;
        }
        let ty = self
            .shared
            .memory_plan
            .unified_memory()
            .then(|| {
                self.shared
                    .memory_plan
                    .resolve_for(BufferClass::UmaSpill, requirements.memory_type_bits)
                    .map(|(ty, _)| ty)
            })
            .flatten()?;
        // Leave the device-local heap a little slack rather than filling it to the last
        // byte: the driver makes its own internal allocations there (descriptor pools,
        // pipeline/shader memory, the command buffers themselves), and a heap with zero
        // room is how the "not enough memory for command submission" failure starts.
        const UMA_SPILL_MARGIN: u64 = 256 * 1024 * 1024;
        let need = requirements.size.saturating_add(UMA_SPILL_MARGIN);
        let mut dl_avail = device_local_room(&self.shared);
        // Empty pool blocks may be room this buffer can use rather than spill
        // (`VulkanShared::reclaimable`), but a block is returned to the
        // device only once all of it is free, so they are given back first and the
        // decision is made on what the device then reports.
        if dl_avail < need
            && dl_avail.saturating_add(self.shared.reclaimable()) >= need
            && self.shared.release_reclaimable() > 0
        {
            dl_avail = device_local_room(&self.shared);
        }
        let fits_device_local = dl_avail >= need;
        (!fits_device_local).then_some((ty, dl_avail))
    }

    /// Put `buffer` on the overflow heap [`Self::uma_spill_target`] chose, destroying it if that
    /// is refused.
    ///
    /// The budget guard charges a spilled buffer its size here, and fails fast, with a clear
    /// error, BEFORE committing memory on the overflow heap that the budget can't cover.
    fn spill_buffer(
        &self,
        buffer: vk::Buffer,
        size: usize,
        requirements: &vk::MemoryRequirements,
        (ty, dl_avail): (u32, u64),
        label: &str,
        device_address: bool,
    ) -> std::result::Result<VkBuffer, pool::Failed> {
        if let Err(e) = self.check_vram_commit(pool::Commit::Own(requirements.size)) {
            // SAFETY: `buffer` was made above, is bound to nothing and is held by nothing else.
            unsafe { self.shared.device.destroy_buffer(buffer, None) };
            return Err(e.into());
        }
        // Both heaps are out if this fails, so report it rather than retrying on the
        // device-local heap we just established has no room (that path would recurse
        // straight back to here, and RADV would accept the allocation anyway and hand
        // the failure to the next submit as a device-lost — the exact thing this
        // spill exists to prevent).
        match self.alloc_vram_mapped(
            buffer,
            size,
            requirements,
            ty,
            MappedUse::Spill,
            device_address,
            // budget_check=false: the guard above already charged this GpuOnly buffer
            // its size — don't repeat it (and its memory-property driver round-trip)
            // here.
            false,
        ) {
            Ok(b) => Ok(b),
            Err(e) => {
                // `alloc_vram_mapped` leaves the buffer to us on failure.
                // SAFETY: `buffer` was made above, is bound to nothing and is held by nothing
                // else.
                unsafe { self.shared.device.destroy_buffer(buffer, None) };
                Err(be(format!(
                    "unified memory exhausted: {} for {label} did not fit the \
                     device-local heap ({} free) and the overflow heap rejected it \
                     too ({e})",
                    fmt_bytes(requirements.size),
                    fmt_bytes(dl_avail),
                ))
                .into())
            }
        }
    }

    /// Fill a buffer with the repeated byte `byte` (0x00 = zero-init, 0xFF = poison). Host-visible
    /// buffers are memset through the mapped pointer (no submit); device-local buffers use
    /// `vkCmdFillBuffer` via a one-shot submit. Every OTHER `VkBuffer` owns a distinct `vk::Buffer`
    /// handle addressing its region from offset 0 (plain `WeightArena` buffers included), so filling
    /// `[0, size)` of the handle is correct; a resident-BDA sub-tensor (`Backing::BdaSub`) instead
    /// shares its block's ONE big handle, so the fill must start at `buf.sub_offset` or it would
    /// clobber whatever tensor happens to sit at the block's byte 0.
    pub(crate) fn fill_buf(&self, buf: &VkBuffer, byte: u8) -> Result<()> {
        // Like `upload`: the fill replaces what a dispatch last rounded into the buffer.
        self.shared.precision.forget(buf.precision_key());
        if let Some(ptr) = buf.mapped_ptr() {
            // SAFETY: `ptr` maps the buffer's `size` bytes for as long as `buf` lives. That no
            // other thread writes them meanwhile is the caller's.
            unsafe { std::ptr::write_bytes(ptr, byte, buf.size) };
            buf.flush_if_non_coherent(0, buf.size)?;
        } else {
            let word = u32::from_ne_bytes([byte; 4]);
            let size = fill_span(buf.size); // round UP to a 4-byte multiple: cover the whole extent
            if size > 0 {
                let vkbuf = buf.buffer;
                let off = buf.sub_offset as u64;
                let shared = Arc::clone(&self.shared);
                // SAFETY: `cmd` is recording (`one_shot`, which waits while `buf` is borrowed), and
                // `[off, off + size)` lies in the buffer object, which is created, or
                // sub-allocated, in whole words.
                self.one_shot(move |cmd| unsafe {
                    shared.device.cmd_fill_buffer(cmd, vkbuf, off, size, word);
                })?;
            }
        }
        Ok(())
    }

    /// Allocate `sizes.len()` buffers and zero-init them with (at most) ONE submit — the batched
    /// twin of [`Backend::alloc`], same calloc contract. `alloc`'s per-buffer `fill_buf` costs a
    /// one-shot submit + `queue_wait_idle` per device-local buffer; a graph execute's scratch set
    /// (~70 Internal tensors) paid ~2.5ms of pure submit overhead per call on a 7900 XTX. Here
    /// host-visible buffers are memset through their mapped pointer and every device-local fill is
    /// recorded into a single one-shot command buffer.
    pub(crate) fn alloc_zeroed_batch(
        &self,
        sizes: &[usize],
        usage: BufferUsage,
    ) -> Result<Vec<Box<dyn Buffer>>> {
        // A poisoned backend allocates nothing (see `gpu_wait`).
        self.shared.live()?;
        let bufs: Vec<VkBuffer> = sizes
            .iter()
            .map(|&b| self.make_alloc(b, usage))
            .collect::<Result<_>>()?;
        let mut dev: Vec<(vk::Buffer, u64, u64)> = Vec::new();
        for buf in &bufs {
            if let Some(ptr) = buf.mapped_ptr() {
                // SAFETY: `ptr` maps the buffer's `size` bytes, and `buf` was allocated here and is
                // shared with nobody yet.
                unsafe { std::ptr::write_bytes(ptr, 0u8, buf.size) };
                buf.flush_if_non_coherent(0, buf.size)?;
            } else {
                let size = fill_span(buf.size); // round UP to a 4-byte multiple: cover the whole extent
                if size > 0 {
                    dev.push((buf.buffer, buf.sub_offset as u64, size));
                }
            }
        }
        if !dev.is_empty() {
            let shared = Arc::clone(&self.shared);
            // SAFETY: `cmd` is recording (`one_shot`, which waits), and each range lies in a buffer
            // of `bufs`, created or sub-allocated in whole words, which outlive the call.
            self.one_shot(move |cmd| unsafe {
                for (b, off, size) in dev {
                    shared.device.cmd_fill_buffer(cmd, b, off, size, 0);
                }
            })?;
        }
        Ok(bufs
            .into_iter()
            .map(|b| Box::new(b) as Box<dyn Buffer>)
            .collect())
    }

    /// The shared body of `alloc`/`alloc_uninit`: pick the memory location + tick the weight-load
    /// progress bar. Zero/poison filling is applied by the callers.
    pub(crate) fn make_alloc(&self, bytes: usize, usage: BufferUsage) -> Result<VkBuffer> {
        // Weights are addressed exclusively by 64-bit device address: every `BufferUsage::Weights`
        // alloc sub-allocates from the BDA arena (`bda_weight_alloc`), the ONE weight path. Every
        // other `BufferUsage` takes the pool path in `make_buf` below.
        if matches!(usage, BufferUsage::Activations | BufferUsage::KvCache) {
            check_bindable_size(bytes)?;
        }
        if usage == BufferUsage::Weights {
            let buf = self.bda_weight_alloc(bytes)?;
            if let Some(pb) = self
                .shared
                .weight_pb
                .lock()
                .expect("weight_pb lock poisoned")
                .as_ref()
            {
                pb.inc(bytes as u64);
            }
            return Ok(buf);
        }
        // KV cache (issue #74): these buffers carry `own_addr`. Most kernels that store, read or
        // dequantize KV go by it, binding the buffer only for barrier tracking; the TurboQuant
        // pair, the f16-to-f16 copy, the coopmat flash prefill unless `attn_flash.kv_bda` is set
        // and builds with no `_bda` twin (`attn_kv_sinks`) go by the binding. Unlike `Weights`,
        // this is deliberately NOT an arena sub-allocation: each `kbufs[l]`/`vbufs[l]` (and its
        // fork/checkpoint/MTP-draft twins) stays its OWN buffer object via the ordinary
        // `make_buf_ex` path — the per-layer/per-side structure is unchanged, it just gains
        // `SHADER_DEVICE_ADDRESS` usage + an `own_addr`. Smallest blast radius: only KV buffers get
        // an address, not every `Activations` scratch/partial/logits allocation in the engine.
        //
        // Every KV buffer also gets its own DEDICATED `VkDeviceMemory`, whatever its size. A pooled
        // one could open a whole pool block that neither the context fit nor the VRAM
        // guard prices; dedicated, the device commits what `Backend::kv_alloc_cost` prices, as far
        // as it was measured. KV buffers are allocated at a slot's cold init, at a fork and at its
        // first recurrent-state snapshot, never per token, so the `vkAllocateMemory` each costs
        // stays off the decode path. Each one counts against `maxMemoryAllocationCount`, checked
        // here first. Best-effort near the limit: the check and the allocation are not atomic
        // (another thread may allocate between them), and only KV allocations are admitted this
        // way — any other class past the limit still fails inside the driver.
        if usage == BufferUsage::KvCache {
            let admit = || {
                admit_memory_allocation(
                    self.device_memory_allocations(),
                    self.shared.max_memory_allocations,
                )
            };
            // Empty pool blocks are allocations too: give them back, trim them, and count again.
            match admit() {
                Err(_) if self.shared.release_reclaimable_unsettled() > 0 => admit()?,
                admitted => admitted?,
            }
            // Overflow (issue: KV-in-system-RAM), VRAM-FIRST: keep this KV buffer resident in
            // device-local VRAM while it leaves the session's spill reserve free (what the run
            // allocates after its cache: activations, the driver's pipelines); else place it in
            // host RAM, read by attention over PCIe via its device address (the read seam is 100%
            // BDA — see `alloc_kv_host`). This bounds PCIe cost to the overflow tail instead of
            // paying it on the whole cache; whole-host is just the case where nothing fits. On by
            // default (`kv.overflow = true`); when disabled, KV stays in device-local VRAM without
            // spilling.
            if self.spill_armed() {
                // The placement reads the guard's own budget (`kv_stays_in_vram`), so a `true` here
                // with any reserve means the VRAM alloc's own guard will pass. Guard against the
                // rounding slop between the requested `bytes` and the allocation's aligned size at
                // the exact budget edge by treating a VRAM alloc failure as "spill it" rather than
                // propagating — the whole point of overflow mode is to degrade to host, never to
                // hard-error.
                //
                // `INFR_KV_OVERFLOW_VRAM_MIB` (diagnostic) additionally caps CUMULATIVE KV-in-VRAM
                // bytes: it forces a partial (or, at 0, whole-host) spill on a model that would
                // otherwise fit entirely, so the mix path is exercisable on small models and the
                // whole-host case is reproducible apples-to-apples for benchmarking. It gates ONLY
                // this KV placement — never the real guard
                // (`kv_stays_in_vram`/`check_vram_budget`), which keeps protecting weights +
                // activations against true VRAM.
                if self.kv_stays_in_vram(bytes as u64)
                    && let Ok(buf) = self.make_buf_class(
                        bytes,
                        self.shared.memory_plan.kv_class(false),
                        Location::GpuOnly,
                        "kv-cache",
                        pool::PoolUse::Dedicated,
                        true,
                    )
                {
                    self.shared.kv_spill.record_vram(bytes as u64);
                    return Ok(buf);
                }
                let buf = self.alloc_kv_host(bytes)?;
                self.shared.kv_spill.record_host(bytes as u64);
                return Ok(buf);
            }
            return self.make_buf_class(
                bytes,
                self.shared.memory_plan.kv_class(false),
                Location::GpuOnly,
                "kv-cache",
                pool::PoolUse::Dedicated,
                true,
            );
        }
        let (class, location, label) = match usage {
            BufferUsage::Weights => unreachable!("Weights routed to bda_weight_alloc above"),
            BufferUsage::KvCache => unreachable!("KvCache routed to make_buf_class above"),
            BufferUsage::Activations => {
                (BufferClass::Activations, Location::GpuOnly, "activations")
            }
            BufferUsage::Staging => (BufferClass::Staging, Location::CpuToGpu, "staging"),
            BufferUsage::Readback => (BufferClass::Readback, Location::GpuToCpu, "readback"),
            // GpuToCpu = HOST_VISIBLE|HOST_CACHED system RAM — the point of the class is NOT
            // living in VRAM.
            BufferUsage::HostWeights => {
                (BufferClass::HostWeights, Location::GpuToCpu, "host-weights")
            }
        };
        // Every other pooled usage takes the pool path.
        let mut buf =
            self.make_buf_class(bytes, class, location, label, pool::PoolUse::Other, false)?;
        // Advance the weight-load progress bar for host-weights too (the single funnel every
        // weight upload passes through, so no loader can forget to account for a tensor).
        if matches!(usage, BufferUsage::HostWeights)
            && let Some(pb) = self
                .shared
                .weight_pb
                .lock()
                .expect("weight_pb lock poisoned")
                .as_ref()
        {
            pb.inc(bytes as u64);
        }
        // Charge the live-activation tally and raise the high-water mark (see
        // `VulkanShared::act_live`). The logical `bytes`, not the allocation's aligned size: this
        // measures what the seam's reserve is trying to predict, which is asked for in logical
        // bytes. Released by `VkBuffer::drop` through the `act_bytes` set here.
        if usage == BufferUsage::Activations {
            buf.act_bytes = bytes as u64;
            let live = self
                .shared
                .act_live
                .fetch_add(bytes as u64, Ordering::Relaxed)
                + bytes as u64;
            self.shared.act_peak.fetch_max(live, Ordering::Relaxed);
        }
        Ok(buf)
    }
}
