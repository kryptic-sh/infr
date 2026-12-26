//! How the `Recorder` binds a dispatch's buffers: descriptor pools, sets and push descriptors, and
//! the descriptor each `Buffer` is bound as.

use super::*;

/// A storage-buffer descriptor offset that is a multiple of this is valid on any device: it is the
/// Vulkan spec's largest `minStorageBufferOffsetAlignment`.
pub const STORAGE_OFFSET_ALIGN: usize = 256;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Sets per descriptor-pool tranche.
    const DESC_POOL_MAX_SETS: u32 = 4096;

    /// Upper bound on STORAGE_BUFFER bindings any single recorded dispatch uses (the widest kernel
    /// binds ≤ ~9; 12 leaves headroom). The tranche is sized so its sets and its descriptors
    /// exhaust TOGETHER: a set-count-limited pool with fewer descriptors (the old
    /// `descriptor_count: 16384` against `max_sets: 4096` = 4 descriptors/set) ran dry on
    /// descriptors at ~2048 heavily-bound sets — half its set capacity — doubling how often
    /// `alloc_set` has to grow the chain.
    const DESC_POOL_MAX_BINDINGS_PER_SET: u32 = 12;

    /// Create one descriptor pool tranche (the chain grows by these on exhaustion).
    pub(super) fn new_desc_pool(device: &ash::Device) -> Result<vk::DescriptorPool> {
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: Self::DESC_POOL_MAX_SETS * Self::DESC_POOL_MAX_BINDINGS_PER_SET,
        }];
        // SAFETY: `device` is the backend's live device; `pool_sizes` and the create info are
        // locals that outlive the call.
        unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(Self::DESC_POOL_MAX_SETS)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| be(format!("create recorder pool: {e}")))
    }

    /// Allocate a descriptor set from the active pool, growing the chain when it runs dry.
    fn alloc_set(&self, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet> {
        #[cfg(test)]
        if let Some(left) = crate::TEST_DESC_SETS_LEFT.with(std::cell::Cell::get) {
            if left == 0 {
                return Err(be("planted descriptor set allocation failure"));
            }
            crate::TEST_DESC_SETS_LEFT.with(|n| n.set(Some(left - 1)));
        }
        let failed = |e: vk::Result| be(format!("alloc descriptor set: {e}"));
        let device = &self.be.shared.device;
        // SAFETY: `pool` is one of this recorder's, and `Recorder` is `!Sync`, so no other thread
        // allocates from it; `layout` belongs to a cached kernel, which only `VulkanShared::drop`
        // destroys.
        let try_alloc = |pool: vk::DescriptorPool| unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(std::slice::from_ref(&layout)),
            )
        };
        let cur = *self.pools.borrow().last().expect("≥1 descriptor pool");
        match try_alloc(cur) {
            Ok(sets) => Ok(sets[0]),
            Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {
                let fresh = Self::new_desc_pool(device)?;
                self.pools.borrow_mut().push(fresh);
                try_alloc(fresh).map(|sets| sets[0]).map_err(failed)
            }
            Err(e) => Err(failed(e)),
        }
    }

    /// Bind `k`'s pipeline and all of `buffers` to descriptor set 0. `VK_KHR_push_descriptor`
    /// (when the device has it) records the bindings straight into the command buffer with one
    /// `cmd_push_descriptor_set` call — no host-side descriptor-pool allocation or
    /// `vkUpdateDescriptorSets` syscall, which the pooled path below pays on EVERY dispatch. That
    /// per-dispatch churn measured as a real chunk of the host-side (non-GPU-timestamped) gap at
    /// small-m shapes (many-op graphs where GPU busy time is small — class 4 in
    /// docs/perf/playbook.md's bottleneck taxonomy). Falls back to the pooled alloc_set +
    /// update_descriptor_sets + cmd_bind_descriptor_sets sequence when the extension is
    /// unavailable; `k.ds_layout` was built to match (see `compute_kernel.rs`).
    /// Fails only when a descriptor set cannot be allocated (the pooled path): the caller then
    /// records no dispatch and fails the recording.
    pub(super) fn bind_descriptors(
        &self,
        k: ComputeKernel,
        buffers: &[vk::DescriptorBufferInfo],
    ) -> Result<()> {
        let device = &self.be.shared.device;
        // SAFETY: `self.cmd` is this recorder's open command buffer on `device` (not shared across
        // threads), and `k.pipeline` was built on `device` and stays cached until device teardown
        // after queue idle.
        unsafe {
            device.cmd_bind_pipeline(self.cmd.get(), vk::PipelineBindPoint::COMPUTE, k.pipeline)
        };
        let n = buffers.len();
        debug_assert!(
            n <= MAX_DISPATCH_BINDINGS,
            "dispatch binds {n} buffers; raise MAX_DISPATCH_BINDINGS (currently {MAX_DISPATCH_BINDINGS})"
        );
        // Stack-built descriptor writes (binding counts are statically ≤ ~9) — no per-dispatch
        // `Vec` heap churn on this host-bound recording path (a batched MoE prefill chunk records
        // tens of thousands of dispatches).
        let mut ds_writes: [vk::WriteDescriptorSet; MAX_DISPATCH_BINDINGS] =
            std::array::from_fn(|_| vk::WriteDescriptorSet::default());
        if let Some(pd) = &self.be.shared.push_descriptor {
            for i in 0..n {
                ds_writes[i] = vk::WriteDescriptorSet::default()
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buffers[i..i + 1]);
            }
            // SAFETY: `self.cmd` is this recorder's open command buffer on `device`;
            // `k.pipeline_layout` was built on `device` with a push-descriptor set-0 layout
            // matching `ds_writes[..n]`, which points into `buffers` for this call. The caller
            // holds every buffer named in `buffers` alive until the GPU finishes with this
            // recording (or its last replay).
            unsafe {
                pd.cmd_push_descriptor_set(
                    self.cmd.get(),
                    vk::PipelineBindPoint::COMPUTE,
                    k.pipeline_layout,
                    0,
                    &ds_writes[..n],
                );
            }
        } else {
            let set = self.alloc_set(k.ds_layout)?;
            for i in 0..n {
                ds_writes[i] = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buffers[i..i + 1]);
            }
            // SAFETY: `set` was just allocated from a pool owned by this recorder for `k.ds_layout`
            // and is in no submission; `ds_writes[..n]` points into `buffers` for the update.
            // `self.cmd` is this recorder's open command buffer, `k.pipeline_layout` matches `set`,
            // and this recorder keeps the pool alive until its submission (or last replay)
            // completes. The caller holds the bound buffers alive until then.
            unsafe {
                device.update_descriptor_sets(&ds_writes[..n], &[]);
                device.cmd_bind_descriptor_sets(
                    self.cmd.get(),
                    vk::PipelineBindPoint::COMPUTE,
                    k.pipeline_layout,
                    0,
                    &[set],
                    &[],
                );
            }
        }
        Ok(())
    }

    /// `&dyn Buffer` → `&VkBuffer` for the recorder's binding/handle helpers, PANICKING on a
    /// foreign buffer.
    ///
    /// The crate-level [`as_vk_buf`] is fallible (a checked `Any` downcast) precisely so a
    /// mis-routed buffer — `infr multi` runs several backends in one process — is a clean error
    /// instead of a reinterpreted pointer handed to the driver. The recorder cannot take that
    /// `Result` all the way out: `vkb` alone appears at ~360 sites, nearly all of them inside
    /// `&[vk::DescriptorBufferInfo]` array literals in dispatch bodies, and there is no error
    /// channel in that expression position. So the fallibility stops HERE, in one place, and turns
    /// into a panic that carries `as_vk_buf`'s full message.
    ///
    /// That is still the whole point of the change: the failure moves from silent memory
    /// corruption (a foreign struct's leading bytes read as a `vk::Buffer` handle + offsets, then
    /// dispatched — undiagnosable, arbitrarily far from the routing bug) to an immediate, named
    /// abort at the exact buffer that was mis-routed. Cost on the success path is one `TypeId`
    /// compare; the message is only formatted in the failure branch.
    pub(super) fn vk_of(b: &dyn Buffer) -> &VkBuffer {
        match as_vk_buf(b) {
            Ok(v) => v,
            Err(e) => panic!("recorder: {e}"),
        }
    }

    /// Device storage-buffer range ceiling (with the per-test-thread override in tests).
    fn vkb_range_cap() -> u64 {
        let range_cap = crate::max_storage_buffer_range() as u64;
        // This device's limit sits far above every tensor a test can allocate, so the unit tests
        // lower it on their own thread to see the assert fire.
        #[cfg(test)]
        let range_cap = tests::VKB_RANGE_MAX_BYTES
            .with(std::cell::Cell::get)
            .unwrap_or(range_cap);
        range_cap
    }

    /// `&dyn Buffer` → `vk::DescriptorBufferInfo` — the SOLE choke point every dispatch call site in
    /// the recorder goes through before a buffer lands in a descriptor binding. An ordinary buffer
    /// binds `(offset=0, range=WHOLE_SIZE)` as always. A resident-BDA sub-tensor (`Backing::BdaSub`)
    /// or a planned activation-arena sub-view (`Backing::ActSub`) is a logical byte range of a
    /// shared arena buffer — a `WHOLE_SIZE` bind would describe the whole arena, not the tensor, so
    /// instead this binds the tensor's own `(sub_offset, range)`.
    pub(super) fn vkb(b: &dyn Buffer) -> vk::DescriptorBufferInfo {
        let vb = Self::vk_of(b);
        match &vb.backing {
            Backing::BdaSub(block) => {
                let block_len = block.buf.size as u64;
                let range = (vb.size as u64)
                    .next_multiple_of(256)
                    .min(block_len - vb.sub_offset as u64);
                let range_cap = Self::vkb_range_cap();
                assert!(
                    range <= range_cap,
                    "resident-BDA sub-tensor range ({range} bytes) exceeds this device's \
                     maxStorageBufferRange ({range_cap}) — this tensor must be read through its \
                     64-bit device_addr() via a -DSTREAMED twin, never bound as a descriptor"
                );
                vk::DescriptorBufferInfo {
                    buffer: vb.buffer,
                    offset: vb.sub_offset as u64,
                    range,
                }
            }
            Backing::ActSub(arena) => {
                let arena_len = arena.size as u64;
                let range = (vb.size as u64)
                    .next_multiple_of(4)
                    .min(arena_len - vb.sub_offset as u64);
                let range_cap = Self::vkb_range_cap();
                assert!(
                    range <= range_cap,
                    "activation-arena sub-tensor range ({range} bytes) exceeds this device's \
                     maxStorageBufferRange ({range_cap})"
                );
                vk::DescriptorBufferInfo {
                    buffer: vb.buffer,
                    offset: vb.sub_offset as u64,
                    range,
                }
            }
            _ => vk::DescriptorBufferInfo {
                buffer: vb.buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        }
    }

    /// The `bytes` bytes of `b` from `offset`, as [`Self::vkb`] would name them, without its range
    /// checks: how a transfer names what it writes to the precision log. Only the region written:
    /// an arena sub-buffer's handle holds its neighbours too.
    pub(super) fn bound_at(
        b: &dyn Buffer,
        offset: usize,
        bytes: usize,
    ) -> vk::DescriptorBufferInfo {
        let vb = Self::vk_of(b);
        vk::DescriptorBufferInfo {
            buffer: vb.buffer,
            offset: (vb.sub_offset + offset) as u64,
            range: bytes as u64,
        }
    }

    /// [`Self::vkb`] with a leading f32-element offset, for binding one OUTPUT-row sub-range of an
    /// ordinary activation buffer (`x` / residual / `y`) during chunked dense dispatch (see
    /// [`Self::dispatch_gemv_chunked`]). The byte offset stays 256-byte aligned by construction —
    /// chunk starts are [`BDA_CHUNK_ROW_ALIGN`](bda_chunk::BDA_CHUNK_ROW_ALIGN)-aligned
    /// and, at m>1, `in_f`/`out_f` are asserted multiples of that alignment — so it meets any
    /// device's `minStorageBufferOffsetAlignment`
    /// (Vulkan spec max 256). `elem_off == 0` reproduces [`Self::vkb`] exactly for an ordinary
    /// buffer, keeping the no-chunk fast path byte-identical. Never called on a resident-BDA weight
    /// sub-tensor (those are read by 64-bit address, not bound).
    pub(super) fn vkb_off(b: &dyn Buffer, elem_off: usize) -> vk::DescriptorBufferInfo {
        let vb = Self::vk_of(b);
        debug_assert!(
            !matches!(vb.backing, Backing::BdaSub(_)),
            "vkb_off is for activation buffers, not resident-BDA weight sub-tensors"
        );
        let byte_off = (elem_off as u64) * 4;
        if let Backing::ActSub(arena) = &vb.backing {
            let base = vb.sub_offset as u64;
            let slot_span = (vb.size as u64)
                .next_multiple_of(4)
                .min(arena.size as u64 - base);
            assert!(
                byte_off < slot_span,
                "vkb_off byte offset {byte_off} exceeds activation-arena slot span {slot_span}"
            );
            let range = slot_span - byte_off;
            let range_cap = Self::vkb_range_cap();
            assert!(
                range <= range_cap,
                "activation-arena sub-tensor range ({range} bytes) exceeds this device's \
                 maxStorageBufferRange ({range_cap})"
            );
            return vk::DescriptorBufferInfo {
                buffer: vb.buffer,
                offset: base + byte_off,
                range,
            };
        }
        vk::DescriptorBufferInfo {
            buffer: vb.buffer,
            offset: byte_off,
            range: vk::WHOLE_SIZE,
        }
    }

    /// [`Self::vkb`] starting `byte_off` bytes into an activation buffer, for binding one
    /// row-range of a batch. A non-zero offset must be a multiple of [`STORAGE_OFFSET_ALIGN`].
    pub(super) fn vkb_bytes(b: &dyn Buffer, byte_off: usize) -> vk::DescriptorBufferInfo {
        if byte_off == 0 {
            return Self::vkb(b);
        }
        assert!(
            byte_off.is_multiple_of(STORAGE_OFFSET_ALIGN),
            "row-range binding offset {byte_off} is not device-aligned"
        );
        Self::vkb_off(b, byte_off / 4)
    }

    /// `&dyn Buffer` → raw `vk::Buffer` handle, for the few call sites that consume the handle with
    /// EXPLICIT byte offsets rather than a descriptor binding: [`Self::copy`] (`vkCmdCopyBuffer`)
    /// and [`Self::zero`] (`vkCmdFillBuffer`). Unlike `vkb`, no sub-range is encoded in the return
    /// value — each of those call sites is responsible for adding the buffer's `sub_offset` into
    /// its own offset arithmetic (a resident-BDA sub-tensor's logical byte 0 lives at `sub_offset`
    /// within the shared arena block).
    pub(super) fn vk_handle(b: &dyn Buffer) -> vk::Buffer {
        Self::vk_of(b).buffer
    }
}
