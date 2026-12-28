//! Persistently mapped allocations, each with a dedicated block of a chosen memory type.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Bind `buffer` to a fresh, persistently mapped dedicated block of exactly memory type `ty`,
    /// made in the pool's heap ([`pool::Pool::allocate_in_type`]), so it is one of the heap's
    /// blocks in the live `VkDeviceMemory` count. Its callers are the unified-memory overflow
    /// spill, the host KV buffers (`alloc_kv_host`) and the system-placed upload staging ring
    /// (`alloc_host_mapped`), each named by `usage`. See [`Backing::Vram`].
    ///
    /// The caller owns `buffer`, unbound, and must destroy it if this returns `Err`;
    /// `requirements` are `buffer`'s own (`vkGetBufferMemoryRequirements`), which the dedicated
    /// block is made at. Counted in the heap's blocks whatever `usage` is, and charged to
    /// `device_used` like any other allocation for [`MappedUse::Device`] only (the others live off
    /// the device-local heap and are deliberately not counted against it); `budget_check` asks the
    /// guard to admit the size first, as it does for any counted allocation.
    ///
    /// `device_address` says the buffer was created with `SHADER_DEVICE_ADDRESS` usage (a
    /// paged-MoE `alloc_arena_bda` / resident-BDA `bda_weight_alloc` block that spilled onto the UMA
    /// overflow heap, a host KV buffer, a staging slot), so its address is read into `own_addr`.
    /// The block carries the `DEVICE_ADDRESS` allocate flag either way, as every block of the pool
    /// does (`Pool::new`), so binding such a buffer never violates
    /// VUID-VkMemoryAllocateInfo-flags-03331.
    #[expect(
        clippy::too_many_arguments,
        reason = "each is one independent fact of the allocation, settled by the caller"
    )]
    pub(crate) fn alloc_vram_mapped(
        &self,
        buffer: vk::Buffer,
        size: usize,
        requirements: &vk::MemoryRequirements,
        ty: u32,
        usage: MappedUse,
        device_address: bool,
        budget_check: bool,
    ) -> Result<VkBuffer> {
        let spilled = usage != MappedUse::Device;
        // The KV-overflow path (`alloc_kv_host`) places bytes in SYSTEM RAM across PCIe, not VRAM,
        // so it opts out of the device-local budget guard entirely (`budget_check == false`). The
        // UMA spill keeps it: on a unified part every heap IS the same DDR pool and the guard
        // budgets against all of them.
        if budget_check {
            self.check_vram_budget(requirements.size)?;
        }
        // The host writes and reads this memory through `ptr` with no flush or invalidate.
        check_host_mappable(
            &format!("a mapped allocation in memory type {ty}"),
            self.shared.memory_plan.type_flags(ty),
        )?;

        // SAFETY: the caller hands over `buffer` unbound, with its own requirements (this
        // function's contract), and destroys it only after this returns, so after the heap is done
        // with it; the heap refuses a block whose size differs from `requirements.size`.
        let dedicated = unsafe { DedicatedBuffer::new(buffer, requirements.size) };
        let kind = match usage {
            MappedUse::Device => pool::MemKind::Mapped,
            MappedUse::Spill => pool::MemKind::MappedSpill,
            MappedUse::HostStaging => pool::MemKind::MappedStaging,
        };
        let alloc = self
            .shared
            .pool
            .allocate_in_type(*requirements, ty, dedicated, kind)?;
        // The heap maps every block of a host-visible type, and `ty` is one (checked above).
        let Some(ptr) = self.shared.pool.mapped_ptr(&alloc) else {
            self.shared.pool.free(alloc);
            return Err(be(format!(
                "the dedicated block in memory type {ty} was not mapped"
            )));
        };
        // SAFETY: `alloc` is a dedicated block of the requirements' size made for this unbound
        // buffer.
        let bound = unsafe {
            self.shared.device.bind_buffer_memory(
                buffer,
                self.shared.pool.memory(&alloc),
                alloc.offset(),
            )
        };
        if let Err(e) = bound {
            self.shared.pool.free(alloc);
            return Err(be(format!("bind_buffer_memory (mapped, type {ty}): {e}")));
        }

        // Charge per-heap accounting for every mapped allocation, and `device_used` UNLESS this is a
        // UMA/host spill, which lives off the device-local heap so `device_local_room` must not
        // see it — instead charge `spilled_used` so unified-memory budget fallback without
        // `VK_EXT_memory_budget` still accounts for it (both balanced in `VkBuffer::drop`).
        self.shared
            .memory_plan
            .charge(alloc.memory_type(), alloc.size());
        if spilled {
            self.shared
                .spilled_used
                .fetch_add(requirements.size, Ordering::Relaxed);
        } else {
            self.shared
                .device_used
                .fetch_add(requirements.size, Ordering::Relaxed);
        }

        // Mirror `make_buf_ex`'s own-address computation: `device_address` here means the caller
        // already added `SHADER_DEVICE_ADDRESS` to the buffer's usage, and the block carries the
        // matching `DEVICE_ADDRESS` memory-allocate flag, so the query is valid.
        // SAFETY: `buffer` was made with the device-address usage (the caller's `device_address`)
        // and is bound to memory carrying the matching flag; the feature is enabled.
        let own_addr = device_address.then(|| unsafe {
            self.shared
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        });

        Ok(VkBuffer {
            shared: Arc::clone(&self.shared),
            buffer,
            backing: Backing::Vram {
                alloc: ManuallyDrop::new(alloc),
                ptr,
                spilled,
            },
            // Logical size = what the caller asked for; `requirements.size` only rounds it up for
            // alignment, and `fill_buf`/`upload` must not touch past the logical extent.
            size,
            mem_size: requirements.size,
            location: Location::GpuOnly,
            sub_offset: 0,
            own_addr,
            act_bytes: 0,
            non_coherent: None,
            pace: crate::pacing::PaceCell::default(),
        })
    }

    /// Allocate one KV-cache buffer in SYSTEM RAM (host-visible, non-device-local heap) WITH a
    /// device address — the opt-in `INFR_KV_OVERFLOW` path. The KV read seam is 100%
    /// `bufferDeviceAddress` (issue #74: `attn_partial`/`attn_kv`/dequant read K/V only
    /// through `k_addr`/`v_addr` pointers), so a KV buffer whose bytes live off-device is read by
    /// attention over PCIe with NO shader change; only the store→read barrier's inert bound
    /// descriptors still bind the same buffer, which is valid on any heap. Same bytes, different
    /// heap ⇒ bit-identical logits to a VRAM KV cache, at PCIe bandwidth.
    ///
    /// This is SYSTEM RAM, not VRAM, so it does NOT go through the device-local budget guard
    /// (`budget_check == false`) and is NOT charged to `device_used` (`spilled == true`) — leaving
    /// the VRAM guard to protect only the weights + activations that live on-device. Resolves its
    /// memory type via [`MemoryPlan::resolve_for`] for [`BufferClass::KvCacheHost`] (discrete GPUs
    /// only, `None` on UMA); the caller has already checked `kv.overflow`, so a missing type here
    /// is a hard error rather than a silent VRAM fallback.
    pub(crate) fn alloc_kv_host(&self, size: usize) -> Result<VkBuffer> {
        // KV buffers are addressed by device address (issue #74), so this buffer needs the
        // SHADER_DEVICE_ADDRESS usage exactly like the VRAM KV path (`make_buf_ex(.., true)`).
        let usage = vk::BufferUsageFlags::from_raw(
            BUFFER_USAGE.as_raw() | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
        );
        // 4-byte-rounded create size (`create_size`) — matches `make_buf_ex`; identity for any
        // 4-aligned `size` (all current KV buffers), keeps device-local zero-init in-bounds.
        let buf_ci = vk::BufferCreateInfo::default()
            .size(create_size(size))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `buf_ci` is a local with a non-zero size (`create_size`).
        let buffer = unsafe { self.shared.device.create_buffer(&buf_ci, None) }
            .map_err(|e| be(format!("create_buffer(kv-host): {e}")))?;
        // SAFETY: `buffer` was just created on this device.
        let requirements = unsafe { self.shared.device.get_buffer_memory_requirements(buffer) };
        let kv_host_class = self.shared.memory_plan.kv_class(true);
        let Some((ty, _)) = self
            .shared
            .memory_plan
            .resolve_for(kv_host_class, requirements.memory_type_bits)
        else {
            // SAFETY: `buffer` is bound to nothing and held by nothing else.
            unsafe { self.shared.device.destroy_buffer(buffer, None) };
            return Err(be(
                "INFR_KV_OVERFLOW set but this device exposes no host-visible non-device-local \
                 memory type compatible with a KV storage buffer — unset it to run in VRAM"
                    .to_string(),
            ));
        };
        // MappedUse::Spill (NOT charged to device_used), device_address=true,
        // budget_check=false (this is system RAM). On Err, `alloc_vram_mapped` leaves the buffer
        // to us.
        self.alloc_vram_mapped(
            buffer,
            size,
            &requirements,
            ty,
            MappedUse::Spill,
            true,
            false,
        )
        // SAFETY: `alloc_vram_mapped` failed, so `buffer` is bound to nothing that lives and held
        // by nothing else.
        .inspect_err(|_| unsafe { self.shared.device.destroy_buffer(buffer, None) })
    }

    /// A dedicated, persistently mapped, device-addressed buffer of `bytes` in memory type `ty`,
    /// through [`Self::alloc_vram_mapped`]. It is uncounted by the VRAM guard unless `counted`
    /// (a unified-memory device, where every heap is the guard's): then it is charged to
    /// `device_used` and admitted by the guard like any other allocation. The location is
    /// `CpuToGpu`, host memory the CPU fills. The system-placed staging ring and the placement
    /// probe (`uma_probe.rs`) share it.
    pub(crate) fn alloc_host_mapped(
        &self,
        bytes: usize,
        ty: u32,
        counted: bool,
    ) -> Result<VkBuffer> {
        let ci = vk::BufferCreateInfo::default()
            .size(bytes as u64)
            .usage(BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `ci` is a local; `bytes` is a staging slot's or a probe's size, never zero.
        let buffer = unsafe { self.shared.device.create_buffer(&ci, None) }
            .map_err(|e| be(format!("create_buffer: {e}")))?;
        // SAFETY: `buffer` was just created on this device.
        let req = unsafe { self.shared.device.get_buffer_memory_requirements(buffer) };
        let made = if req.memory_type_bits & (1 << ty) == 0 {
            Err(be(format!("type {ty} does not accept a storage buffer")))
        } else {
            let usage = if counted {
                MappedUse::Device
            } else {
                MappedUse::HostStaging
            };
            self.alloc_vram_mapped(buffer, bytes, &req, ty, usage, true, counted)
        };
        // SAFETY: nothing was made of `buffer`, so it is bound to nothing that lives and held by
        // nothing else.
        made.inspect_err(|_| unsafe { self.shared.device.destroy_buffer(buffer, None) })
            .map(|mut buf| {
                buf.location = Location::CpuToGpu;
                buf
            })
    }
}
