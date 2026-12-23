//! Buffer allocation: the guard on the memory budget and the resident-BDA weight arena.

use super::*;

// ── weight arena ────────────────────────────────────────────────────────────────

/// On-demand block size floor for a resident-BDA arena block (see [`BdaWeightArena`]) — big enough
/// to amortize a dedicated `vkAllocateMemory` across a run of small tensors, small enough not to
/// waste much on the tail.
const ARENA_OVERFLOW_BLOCK: u64 = 64 * 1024 * 1024;

/// The generic default of the two `memory.*` VRAM reserves (`memory.guard_headroom_mib` and
/// `memory.post_kv_reserve_mib`), in bytes: what [`VramInfo::default`] carries and what each of
/// those parameters resolves to where no row or override sizes it. A device's table row can set
/// either lower (or higher) from what it measured there.
pub(crate) const GENERIC_RESERVE: u64 = 256 * 1024 * 1024;

/// The generic default of `memory.weight_overhead_bp`, in parts per ten thousand (2%): what
/// [`VramInfo::default`] carries and what the parameter resolves to where no row or override sizes
/// it.
pub const GENERIC_WEIGHT_OVERHEAD_BP: u32 = 200;

/// Smallest buffer [`VulkanBackend::make_buf_ex`] gives its own dedicated `VkDeviceMemory`; a
/// smaller one is sub-allocated from one of the pool's shared blocks. KV cache buffers are
/// dedicated whatever their size (see `make_alloc`), and activation buffers from
/// `memory.act_pool_max_mib`, whose default this is ([`pool::dedicates`]).
pub(crate) const DEDICATED_MIN: u64 = 32 * 1024 * 1024;

/// `Ok` when one more `VkDeviceMemory` fits under the device's `limit`
/// (`maxMemoryAllocationCount`), else the error a KV allocation is refused with: every KV cache
/// buffer is its own allocation, so the count grows with layers times slots. `live` is the exact
/// count the heap holds (`VulkanBackend::device_memory_allocations`); the numbers and the message
/// are the only part of the check infr keeps.
pub(crate) fn admit_memory_allocation(live: u64, limit: u64) -> Result<()> {
    if live < limit {
        return Ok(());
    }
    Err(be(format!(
        "KV cache allocation refused: it would be device memory allocation {} of the {limit} this \
         device allows at once (maxMemoryAllocationCount), and every KV cache buffer takes its \
         own. Lower --parallel or INFR_KV_SLOTS (each slot allocates its own KV buffers), or run \
         a model with fewer layers.",
        live + 1,
    )))
}

/// Smallest device-local commitment the VRAM budget guard checks: an allocation of its own (every
/// KV buffer is one) below it is let through unasked, as is a pooled buffer that lands in a shared
/// block already open, which commits nothing; a pooled buffer that opens a block is checked for
/// the whole block. Public so a caller proving that an allocation set MUST be refused (the seam's
/// KV refuse rung) can count exactly the allocations the guard will see.
pub const VRAM_GUARD_MIN_ALLOC: u64 = 1 << 20;

/// Byte span a device-local `vkCmdFillBuffer` must cover to fully zero-init (calloc contract) a
/// buffer whose LOGICAL size is `logical_size`. `vkCmdFillBuffer` requires a 4-byte-multiple size,
/// so round UP — the old `size / 4 * 4` truncation left the trailing 1-3 bytes of a
/// non-multiple-of-4 buffer holding recycled VRAM, violating `Backend::alloc`'s zero-init
/// guarantee. The backing buffer is CREATED at this same rounded size (see `make_buf_ex` /
/// `alloc_kv_host`), so the rounded fill stays in-bounds (`dstOffset + size <= buffer size`).
/// Identity for any 4-aligned size — every current tensor is 4-aligned, so the fill is byte-for-
/// byte what it was before this rounding existed.
pub(crate) fn fill_span(logical_size: usize) -> u64 {
    (logical_size as u64).next_multiple_of(4)
}

// ── resident-BDA weight arena ──────────────────────────────────────────────────
//
// Allocation-side plumbing for resident weights: they live in big BDA arena blocks addressed by
// 64-bit device address — the same `bufferDeviceAddress` scheme the paged-MoE/dense-streaming
// kernels already read weights through (see `pager/`, `alloc_arena_bda`), applied to the RESIDENT
// path. This is the ONLY weight path: every `BufferUsage::Weights` alloc routes through here (see
// `make_alloc`).

/// Byte alignment for resident-BDA weight sub-tensors within a block. Sub-tensors share one buffer
/// object rather than getting their own `VkMemoryRequirements`, so this is a fixed constant rather
/// than a probed one — 256 comfortably covers every access width a weight-reading shader uses (the
/// widest today is a 16-byte vec4 load) with headroom to spare for future wider kernels.
pub(crate) const BDA_WEIGHT_ALIGN: u64 = 256;

/// Minimum size for a resident-BDA arena block (see [`VulkanBackend::bda_weight_alloc`]). Blocks
/// are opened ON DEMAND — one per call that outgrows the current block's remainder — so without a
/// floor a run of small tensors would each pay for a separate dedicated `vkAllocateMemory`. Reuses
/// [`ARENA_OVERFLOW_BLOCK`]'s size: the same "big enough to amortize, small enough not to waste"
/// reasoning applies unchanged.
pub(crate) const BDA_BLOCK_MIN: u64 = ARENA_OVERFLOW_BLOCK;

/// Upper bound on ONE resident-BDA addressing unit's byte size (see [`BdaWeightArena`]'s addressing
/// invariant). The 64-bit promotion protects the arena/expert BASE, but a tensor's (or a per-expert
/// slice's) intra-unit byte offsets ride u32 push-constants / u32 in-kernel indices — a unit >= 4
/// GiB truncates into a coherent-but-wrong pointer. This is also `maxStorageBufferRange` on RADV,
/// the cap on the sub-range a `vkb` descriptor can bind. Enforced today by model reality; a single
/// >4 GiB tensor would need a wider addressing scheme, not just a bigger allocation.
const BDA_ADDRESSING_UNIT_MAX: u64 = 1 << 32;

/// Keepalive + addressing info for one [`BdaWeightArena`] block: a single dedicated
/// `bufferDeviceAddress` buffer (exactly what [`VulkanBackend::alloc_arena_bda`] builds) that
/// resident weight tensors bump-allocate BYTE RANGES within, never separate buffer objects (see
/// [`Backing::BdaSub`]). Held behind an `Arc` so a sub-tensor's `VkBuffer` can keep the block (and
/// therefore its memory and buffer handle) alive without owning it: the block is destroyed by
/// `buf`'s own `Drop` exactly once, when the last `Arc` clone — the arena's own plus every live
/// sub-tensor's — goes away. Never stored directly on `VulkanShared` (see
/// `VulkanBackend::bda_weight_arena`'s doc for why: `buf` holds an `Arc<VulkanShared>` clone, so
/// that would form a reference cycle and leak the whole device, exactly the bug
/// `backend_drop_frees_device_after_moe_pager` guards against for `moe_pager`/`dense_pager`).
pub(crate) struct BdaBlockHandle {
    /// The whole block's buffer: a `force_dedicated`, `device_address` allocation
    /// (`Backing::Pooled`), built by `make_buf_ex` exactly like `alloc_arena_bda`'s paged-MoE arena.
    pub(crate) buf: VkBuffer,
    /// `vkGetBufferDeviceAddress(buf.buffer)` — this block's byte-0 device address. A sub-tensor's
    /// `Buffer::device_addr` is `base_addr + sub_offset`.
    pub(crate) base_addr: u64,
}

/// One [`BdaWeightArena`] block: the shared keepalive handle plus its live bump cursor. Split apart
/// from `BdaBlockHandle` so the cursor can be mutated (behind `VulkanBackend::bda_weight_arena`'s
/// `Mutex`) while sub-tensors hold their own `Arc` clone of the handle without needing `&mut`
/// through it.
pub(crate) struct BdaArenaBlock {
    handle: Arc<BdaBlockHandle>,
    /// This block's total capacity in bytes (`<= max_mem_alloc_size`).
    pub(crate) size: u64,
    /// Next free byte offset (pre-alignment). Monotonic — sub-tensors are never freed individually.
    pub(crate) cursor: u64,
}

/// The resident-weight sub-allocator (the ONLY weight path — see `make_alloc`). Blocks are created
/// ON DEMAND as `bda_weight_alloc` calls outgrow the current block; this is pure allocation/upload
/// plumbing and doesn't thread a loader's total through this path, so an up-front-sized version can
/// be layered on the same block/bump primitives later. Each block is capped at `max_mem_alloc_size`
/// (a whole multi-GiB model can't be one `vkAllocateMemory`); a tensor never straddles a block
/// boundary — one that doesn't fit the current block's remainder opens a fresh one.
///
/// Sub-tensors CAN be bound as descriptors (unlike the paged-MoE/dense-streaming `alloc_arena_bda`
/// blocks, which are only ever read by device address): `recorder::Recorder::vkb` binds each
/// sub-tensor's own `(sub_offset, range)` rather than the whole block's `(0, WHOLE_SIZE)`, which is
/// what makes it safe for the small unforked weight consumers (norm gammas, biases, rope tables)
/// that have no `-DSTREAMED` twin to read this arena the same way they'd read any ordinary buffer.
///
/// Addressing invariant (audited): the 64-bit promotion protects the arena/expert BASE; intra-tensor
/// offsets remain u32 — each addressing unit (one dense tensor / one per-expert slice) must stay
/// < 4 Gi elements and < 4 GiB bytes; enforced today by model reality, revisit for >4 GiB single
/// tensors.
#[derive(Default)]
pub(crate) struct BdaWeightArena {
    pub(crate) blocks: Vec<BdaArenaBlock>,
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

    /// Device-memory budget guard: hard-error BEFORE a device-local allocation of `want` bytes
    /// that would exceed the budget. Over-committing does not fail cleanly on GPUs — the driver
    /// accepts the allocation and then evicts, which on a discrete card means reading weights back
    /// across PCIe (measured: a 41 GiB device-local run on a 24 GiB 7900 XTX quietly placed 18 GiB
    /// in GTT) and can end in a device-lost (TDR) mid-inference. The only safe failure point is
    /// here, at allocation time (mirrors the Metal backend's working-set guard).
    ///
    /// The budget comes from [`vram_info`], which counts device-local heaps on a discrete card and
    /// EVERY heap on a unified-memory part (where they are one pool of DDR — see its doc). Uses the
    /// LIVE per-heap budget when VK_EXT_memory_budget is present (it accounts for other processes
    /// and everything we already hold); otherwise falls back to this backend's tracked bytes
    /// against the total heap. The snapshot's `guard_headroom` (`memory.guard_headroom_mib`)
    /// absorbs allocation slop (alignment, pool block rounding) and driver-internal
    /// allocations. `INFR_NO_VRAM_GUARD=1` disables the check
    /// (restoring the old fail-late behavior).
    ///
    /// Sub-MiB allocations skip the check (no per-tiny-alloc driver query; they cannot
    /// individually blow the budget and stay covered by the next large allocation's check).
    ///
    /// This is the guard for an allocation of its own of `want` bytes; `make_buf_ex` asks
    /// [`check_vram_commit`](Self::check_vram_commit) with what a pooled buffer commits.
    ///
    /// A refusal gives the held activation buffers (`recycle.rs`) back to the allocator, destroys
    /// the pool's empty blocks, and asks once more, as they are memory the guard counts as in use
    /// that nothing is using.
    pub(crate) fn check_vram_budget(&self, want: u64) -> Result<()> {
        match self.check_vram_commit(pool::Commit::Own(want)) {
            Err(_) if self.release_recycled() > 0 => {
                self.check_vram_commit(pool::Commit::Own(want))
            }
            checked => checked,
        }
    }

    /// [`check_vram_budget`](Self::check_vram_budget) for what an allocation commits (see
    /// [`pool::Commit`]). The live budget counts every pool block whole from the moment
    /// it is opened (held at the budget at open where the driver's own figure does not:
    /// [`VulkanShared::budget_ceiling`]), so a pooled buffer that lands in an open block's free
    /// space is charged nothing, and is let through unasked, while one that opens a block is
    /// charged the whole block, whatever its own size. Exact as far as the heap's plan of its shared blocks
    /// (`pool`) is exact; `make_buf_ex` runs it under the pool's lock, so no other allocation can
    /// take the free range it counted on. The live budget it reads can still move between the
    /// check and the allocation: with other processes, and with this process's own allocations
    /// that do not go through the pool and so do not wait for its lock — P2P exports and imports
    /// (`p2p.rs`) — made on another thread. (The unified-memory spill, `INFR_KV_OVERFLOW`'s host
    /// KV and the system-placed staging ring, `alloc_vram_mapped`, are made under the pool's lock;
    /// the spill's own check, of its size, and the ring's on unified memory run before it takes
    /// the lock.)
    pub(crate) fn check_vram_commit(&self, commit: pool::Commit) -> Result<()> {
        if self.cfg.kernels.vulkan.no_vram_guard {
            return Ok(());
        }
        // The decision is `pool::admits`, over the same snapshot arithmetic as `kv_stays_in_vram`
        // (`budget_snapshot`, `pool::fits_budget`), so the hard guard here and the VRAM-first KV
        // spill can never disagree. The driver is asked only for a commitment the guard checks.
        let mut seen = None;
        let admitted = pool::admits(commit, || {
            let snapshot = self.budget_snapshot();
            seen = Some(snapshot);
            (snapshot.1, snapshot.2)
        });
        if admitted {
            return Ok(());
        }
        let (v, used, budget) = seen.expect("a refused commitment was checked against a reading");
        let want = commit.bytes();
        let heaps = if v.uma {
            "unified memory (all heaps — this GPU shares system RAM)"
        } else {
            "device-local"
        };
        let requested = match commit {
            pool::Commit::NewBlock { block, request } => format!(
                "{} requested (the new shared block a {} buffer opens)",
                fmt_bytes(block),
                fmt_bytes(request),
            ),
            _ => format!("{} requested", fmt_bytes(want)),
        };
        Err(be(format!(
            "{} budget exceeded: {requested} + {} already in use ({}) > {} budget ({} {heaps}{} \
                 minus {} headroom). Refusing to over-commit: exceeding it doesn't fail \
                 cleanly — the driver evicts (weights get read back over the bus) or the device is \
                 lost (TDR) mid-inference. Use a smaller context (INFR_CTX), a smaller/more- \
                 quantized model, close other GPU processes, or run on the CPU backend \
                 (INFR_DEV=cpu). INFR_NO_VRAM_GUARD=1 overrides at your own risk.",
            if v.uma { "Unified-memory" } else { "VRAM" },
            fmt_bytes(used),
            if v.live {
                "live driver budget"
            } else {
                "tracked by this process; no VK_EXT_memory_budget"
            },
            fmt_bytes(budget),
            fmt_bytes(v.total),
            v.limit_note(),
            fmt_bytes(v.guard_headroom),
        )))
    }

    /// The device memory snapshot the guard decides against, with the bytes it counts as used
    /// (the live figure, or this backend's own tally without a live budget) and the budget that
    /// `used` is charged against ([`budget_snapshot_of`](Self::budget_snapshot_of)).
    ///
    /// Runs under the pool's lock (the admit closure), so it reads the device as it is, held
    /// activation buffers counted as in use, and never gives them back, which takes that lock.
    pub(crate) fn budget_snapshot(&self) -> (VramInfo, u64, u64) {
        Self::budget_snapshot_of(
            vram_info(&self.shared, true),
            self.shared.device_used.load(Ordering::Relaxed),
        )
    }

    /// [`budget_snapshot`](Self::budget_snapshot)'s arithmetic over a snapshot and this backend's
    /// own byte tally, pure so it is testable without a device.
    ///
    /// The budget is the snapshot's [`alloc_room`](VramInfo::alloc_room) spelled as a whole figure
    /// for [`pool::fits_budget`]: a live `used` is measured from the same free figure the headroom
    /// is taken off, so it is added back on; without a live budget `used` is this backend's own
    /// tally, which `fits_budget` subtracts from the ceiling itself. Either way the headroom is
    /// subtracted exactly once, from the value the snapshot carries.
    pub(crate) fn budget_snapshot_of(v: VramInfo, tracked_used: u64) -> (VramInfo, u64, u64) {
        let used = if v.live {
            v.total.saturating_sub(v.available)
        } else {
            tracked_used
        };
        let budget = if v.live {
            used.saturating_add(v.alloc_room())
        } else {
            v.alloc_room()
        };
        (v, used, budget)
    }

    /// First device-local memory type compatible with `type_bits` (from a buffer's requirements).
    pub(crate) fn find_memory_type(
        &self,
        type_bits: u32,
        props: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let mp = unsafe {
            self.shared
                .instance
                .get_physical_device_memory_properties(self.shared.physical_device)
        };
        (0..mp.memory_type_count).find(|&i| {
            (type_bits & (1 << i)) != 0
                && mp.memory_types[i as usize].property_flags.contains(props)
        })
    }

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
        let mp = unsafe {
            self.shared
                .instance
                .get_physical_device_memory_properties(self.shared.physical_device)
        };
        check_host_mappable(
            &format!("a mapped allocation in memory type {ty}"),
            mp.memory_types[ty as usize].property_flags,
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

        // Charge the device-local budget tally — UNLESS this is a UMA/host spill, which lives off
        // the device-local heap and must not count against it (balanced in `VkBuffer::drop`).
        if !spilled {
            self.shared
                .device_used
                .fetch_add(requirements.size, Ordering::Relaxed);
        }

        // Mirror `make_buf_ex`'s own-address computation: `device_address` here means the caller
        // already added `SHADER_DEVICE_ADDRESS` to the buffer's usage, and the block carries the
        // matching `DEVICE_ADDRESS` memory-allocate flag, so the query is valid.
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
    /// the VRAM guard to protect only the weights + activations that live on-device. Requires
    /// `host_overflow_type` (present on RDNA3 = the GTT host-visible type); the caller has already
    /// checked the flag, so a missing type here is a hard error rather than a silent VRAM fallback.
    pub(crate) fn alloc_kv_host(&self, size: usize) -> Result<VkBuffer> {
        let ty =
            self.shared.host_overflow_type.ok_or_else(|| {
                be("INFR_KV_OVERFLOW set but this device exposes no host-visible non-device-local \
                memory type to place the KV cache in — unset it to run in VRAM".to_string())
            })?;
        // KV buffers are addressed by device address (issue #74), so this buffer needs the
        // SHADER_DEVICE_ADDRESS usage exactly like the VRAM KV path (`make_buf_ex(.., true)`).
        let usage = vk::BufferUsageFlags::from_raw(
            BUFFER_USAGE.as_raw() | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
        );
        // 4-byte-rounded create size (`fill_span`) — matches `make_buf_ex`; identity for any
        // 4-aligned `size` (all current KV buffers), keeps device-local zero-init in-bounds.
        let buf_ci = vk::BufferCreateInfo::default()
            .size(fill_span(size))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.shared.device.create_buffer(&buf_ci, None) }
            .map_err(|e| be(format!("create_buffer(kv-host): {e}")))?;
        let requirements = unsafe { self.shared.device.get_buffer_memory_requirements(buffer) };
        if requirements.memory_type_bits & (1 << ty) == 0 {
            unsafe { self.shared.device.destroy_buffer(buffer, None) };
            return Err(be(
                "INFR_KV_OVERFLOW: the host-visible overflow memory type is not compatible with a \
                 KV storage buffer on this device"
                    .to_string(),
            ));
        }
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
        .inspect_err(|_| unsafe { self.shared.device.destroy_buffer(buffer, None) })
    }

    /// Provision the `W_hat` scratch of the native EXL3 path to at least `bytes`: the one buffer
    /// every multi-row trellis linear dequantizes into for the f16 GEMM, which reads it by device
    /// address. `compile` calls this for every graph that has such a linear, so a failure to
    /// allocate surfaces there, before any recording, and `execute` never allocates or grows it
    /// ([`Self::exl3_scratch`] only looks it up). A graph that needs more than the buffer holds
    /// replaces it after the device has finished with the old one. That is safe because no
    /// recording can name the old buffer: a static execute records and submits inside one call, and
    /// the record-once replay tapes are single-row decode graphs, which dequantize nothing.
    ///
    /// Exclusive use: the scratch is one buffer per backend, so two executes running at once would
    /// dequantize into it over each other. They cannot: the backend's command pool is externally
    /// synchronised (see `cmd_pool`), so one backend is never driven from two threads at once, and
    /// under `infr serve --parallel N` the per-step baton (`StepGate`) is what takes the turns; a
    /// step records, submits and waits for its whole forward inside its turn. Every `execute` is
    /// therefore the scratch's only user while it runs. A graph that needs more than the buffer
    /// holds (a span or partial-layer graph has a smaller maximum than a full one compiled after
    /// it) grows it in `compile`, and that is safe for the same reason: `compile` and `execute`
    /// take turns under the baton (the prefill chunk loop in `seam/runner/prefill.rs` compiles each
    /// chunk's graph after taking its turn), so no other sequence is recording against the old
    /// buffer while it is replaced.
    ///
    /// The buffer lives as long as the backend, which is as long as the model it serves (each
    /// loaded model owns its backend, like its weight arenas), so unloading the model frees it.
    pub fn provision_exl3_scratch(&self, bytes: usize) -> Result<()> {
        let mut slot = self.exl3_scratch.lock().unwrap();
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
            .unwrap()
            .as_ref()
            .filter(|b| b.len_bytes() >= bytes)
            .cloned()
            .ok_or_else(|| {
                be(format!(
                    "vulkan: the EXL3 W_hat scratch ({bytes} bytes needed) was not provisioned; \
                     `compile` provisions it for every graph with a multi-row trellis linear"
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
        let buf = self.make_buf_ex(bytes, Location::GpuOnly, "moe-arena", true, true)?;
        // `make_buf_ex(device_address=true)` already queried + stored this handle's address in
        // `own_addr` — reuse it rather than issuing a second identical `get_buffer_device_address`.
        let addr = buf
            .own_addr
            .expect("moe-arena built with device_address=true carries an own_addr");
        Ok((Box::new(buf) as Box<dyn Buffer>, addr))
    }

    /// Sub-allocate `size` bytes for a resident weight tensor from the BDA arena (see
    /// [`BdaWeightArena`]). Bump-allocates within the current block at [`BDA_WEIGHT_ALIGN`]; when the
    /// request doesn't fit the current block's remainder, opens a fresh dedicated block (never
    /// splitting a tensor across two blocks). Returns a `VkBuffer` that shares the
    /// block's single `vk::Buffer` handle (`Backing::BdaSub`) with `sub_offset` set to this tensor's
    /// offset within it — see that variant's doc for why the handle must never be bound as a
    /// descriptor at its full range.
    pub(crate) fn bda_weight_alloc(&self, size: usize) -> Result<VkBuffer> {
        // Load-time guard for the BYTE half of the addressing invariant (see
        // [`BDA_ADDRESSING_UNIT_MAX`] / [`BdaWeightArena`]): a single arena tensor at or above 4 GiB
        // would wrap the u32 intra-unit byte offsets the STREAMED kernels apply, silently reading
        // the wrong weights. Reject it LOUDLY here rather than let it corrupt output in-kernel. This
        // is distinct from the `max_mem_alloc_size` block error below (a device-allocation limit) —
        // this is an addressing limit that a bigger device or heap does NOT lift. The ELEMENT half
        // of the invariant (< 4 Gi elements, the binding cap for sub-byte quants) needs shape+dtype
        // and is enforced where those are known: per expert by `expert_stride_bytes`, for a dense
        // weight by the GEMV's output-row chunking (`bda_gemv_needs_chunk`) and the GEMMs' refusal
        // (`bda_weight_breaches`).
        if size as u64 >= BDA_ADDRESSING_UNIT_MAX {
            return Err(be(format!(
                "resident-BDA weight tensor ({size} bytes) exceeds the u32 addressing unit \
                 ({BDA_ADDRESSING_UNIT_MAX} bytes / 4 GiB) — intra-tensor offsets are u32; a single \
                 tensor this large needs a wider addressing scheme, not a bigger allocation"
            )));
        }
        let want = (size as u64).max(1).next_multiple_of(BDA_WEIGHT_ALIGN);
        let mut guard = self.bda_weight_arena.lock().unwrap();
        let arena = guard.get_or_insert_with(BdaWeightArena::default);

        // First-fit over ALL open blocks, not just the last: a big tensor opens an exact-size
        // (fully consumed) block, so last-block-only would strand every earlier block's tail and
        // open a fresh `BDA_BLOCK_MIN` block for EACH tiny tensor that follows a big one — ~64 MiB
        // stranded per norm gamma, GiBs across a model's layers (caught live: Qwen3-30B-A3B
        // tripped the VRAM guard flag-on while fitting comfortably flag-off).
        for b in arena.blocks.iter_mut() {
            let off = b.cursor.div_ceil(BDA_WEIGHT_ALIGN) * BDA_WEIGHT_ALIGN;
            if off + want <= b.size {
                b.cursor = off + want;
                return Ok(VkBuffer {
                    shared: Arc::clone(&self.shared),
                    buffer: b.handle.buf.buffer,
                    backing: Backing::BdaSub(Arc::clone(&b.handle)),
                    size,
                    mem_size: 0,
                    location: Location::GpuOnly,
                    sub_offset: off as usize,
                    // `device_addr()` derives a `BdaSub`'s address from the block's `base_addr` +
                    // `sub_offset` — no own address needed here.
                    own_addr: None,
                    act_bytes: 0,
                });
            }
        }

        // The current block (if any) has no room: open a fresh dedicated block sized to the
        // request, floored at `BDA_BLOCK_MIN` and capped at `max_mem_alloc_size` — a whole
        // multi-GiB model can't be one `vkAllocateMemory`, same reasoning as `WeightArena`'s block
        // cap. A single tensor bigger than the cap can't be placed at all; report it rather than
        // silently truncating.
        let block_bytes = want.max(BDA_BLOCK_MIN).min(self.shared.max_mem_alloc_size);
        if want > block_bytes {
            return Err(be(format!(
                "resident-BDA weight tensor ({want} bytes) exceeds max_mem_alloc_size ({} bytes) \
                 — cannot fit in a single arena block",
                self.shared.max_mem_alloc_size
            )));
        }
        let block_buf = self.make_buf_ex(
            block_bytes as usize,
            Location::GpuOnly,
            "resident-bda",
            true,
            true,
        )?;
        let buffer = block_buf.buffer;
        // `make_buf_ex(device_address=true)` already stored the block's address in `own_addr`;
        // reuse it instead of a second identical `get_buffer_device_address`.
        let base_addr = block_buf
            .own_addr
            .expect("resident-bda block built with device_address=true carries an own_addr");
        let handle = Arc::new(BdaBlockHandle {
            buf: block_buf,
            base_addr,
        });
        arena.blocks.push(BdaArenaBlock {
            handle: Arc::clone(&handle),
            size: block_bytes,
            cursor: want,
        });
        Ok(VkBuffer {
            shared: Arc::clone(&self.shared),
            buffer,
            backing: Backing::BdaSub(handle),
            size,
            mem_size: 0,
            location: Location::GpuOnly,
            sub_offset: 0,
            own_addr: None,
            act_bytes: 0,
        })
    }

    /// Test-support hook: sub-allocate a resident-BDA weight tensor via `Self::bda_weight_alloc`
    /// directly — the same "construct the arena alloc directly" approach
    /// `resident_bda_weight_arena_roundtrip` (this module's own `#[cfg(test)]`) uses, exposed as
    /// `pub` so an external `tests/*.rs` integration binary (which only links the crate's public
    /// API, never its private items) can build a buffer whose `device_addr()` reports `Some` and
    /// drive dispatch routing on it. Boxed as `Box<dyn Buffer>` since `VkBuffer` itself is
    /// private.
    pub fn bda_weight_alloc_for_test(&self, size: usize) -> Result<Box<dyn Buffer>> {
        self.bda_weight_alloc(size)
            .map(|b| Box::new(b) as Box<dyn Buffer>)
    }

    /// [`make_buf`](Self::make_buf) with an explicit dedicated-allocation override. Post-load
    /// memory hygiene: `force_dedicated` bypasses the pool's shared (sub-allocating)
    /// memory blocks entirely, so a TRANSIENT buffer frees its `VkDeviceMemory` fully on drop.
    /// Without it, sub-block transients grow shared blocks the pool then RETAINS: its policy
    /// (`pool::BlockPolicy`, at its default gpu-allocator 0.28's rule) destroys an emptied shared
    /// block only while another shared block exists in the same memory type, and only a refused
    /// allocation trims the last one (`VulkanShared::release_recycled`) — so the last
    /// host-visible block (up to `pool::MAX_HOST_BLOCK`, and a device-local one of up to
    /// `pool::MAX_DEVICE_BLOCK`) would sit empty in the ReBAR heap until one did. Used by the
    /// weight-upload staging path (`staging.rs`) and by every KV cache buffer (`make_alloc`); never
    /// on a per-token path (a dedicated allocation costs a `vkAllocateMemory`, fine once per tensor at
    /// load or per KV buffer at a slot's allocation, wrong per token).
    ///
    /// An allocation that is refused, by the guard or by the driver, gives the held activation
    /// buffers (`recycle.rs`) back to the allocator, destroys the pool's empty blocks, and is
    /// tried once more: they are device memory in use that nothing is using.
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
        self.make_buf_for(size, location, label, pool_use, device_address)
    }

    /// [`make_buf_ex`](Self::make_buf_ex) for a buffer used as `pool_use`, which decides the size
    /// from which it gets a dedicated block ([`pool::dedicates`]): `make_alloc` passes
    /// [`pool::PoolUse::Activations`] for an activation buffer.
    fn make_buf_for(
        &self,
        size: usize,
        location: Location,
        label: &str,
        pool_use: pool::PoolUse,
        device_address: bool,
    ) -> Result<VkBuffer> {
        pool::try_after_release(
            || self.make_buf_ex_once(size, location, label, pool_use, device_address),
            || {
                if location == Location::GpuOnly {
                    self.release_recycled()
                } else {
                    0
                }
            },
        )
    }

    /// One attempt at [`make_buf_ex`](Self::make_buf_ex). A request bigger than the heap its
    /// memory type is in fails as [`pool::Failed`] that a retry cannot cure.
    fn make_buf_ex_once(
        &self,
        size: usize,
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
        // Created at the 4-byte-rounded size (`fill_span`) so the device-local zero-init can cover
        // the whole logical extent — see `fill_span`. Identity for any 4-aligned `size` (all current
        // tensors), so `requirements.size`/the address are unchanged on every live path.
        let buf_ci = vk::BufferCreateInfo::default()
            .size(fill_span(size))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe { self.shared.device.create_buffer(&buf_ci, None) }
            .map_err(|e| be(format!("create_buffer: {e}")))?;

        let requirements = unsafe { self.shared.device.get_buffer_memory_requirements(buffer) };

        // Large buffers (KV cache, big weights) get a DEDICATED exact-size VkDeviceMemory;
        // otherwise they sub-allocate into the pool's shared blocks (up to
        // `pool::MAX_DEVICE_BLOCK`) and waste the remainder (e.g. 3×67MB KV buffers per block
        // leave ~55MB unused — ~0.7GB across a long-context KV cache). Small/transient buffers
        // stay sub-allocated (cheap, pooled), and so do activations below
        // `memory.act_pool_max_mib`.
        let dedicated =
            pool::dedicates(pool_use, requirements.size, &self.shared.tuning).then(|| {
                // SAFETY: `buffer` was created above on this device, is not bound to memory and is
                // destroyed only on the failure paths below, after the pool is done with it, and
                // `requirements.size` is what `vkGetBufferMemoryRequirements` reported for it.
                unsafe { DedicatedBuffer::new(buffer, requirements.size) }
            });

        // ── UMA spill: device-local heap full, put this on the other heap ─────────────────────
        // UNIFIED-MEMORY PARTS ONLY (`uma_overflow_type` is `None` on every discrete GPU, so a dGPU
        // never even evaluates this — it falls straight through to the pool exactly as
        // before). Once the synthetic device-local heap is full, the pool would keep resolving
        // GpuOnly to it and RADV would keep saying yes, right up until the kernel can't validate
        // the buffer list and the SUBMIT dies. Place the overflow on the non-device-local heap
        // instead: the same DDR on an APU, though not read as fast under every driver (see
        // `probe_uma_overflow_type`). Decided before the guard, which charges a spilled buffer the
        // memory of its own it takes.
        let spill = match (location, self.shared.uma_overflow_type) {
            (Location::GpuOnly, Some(ty)) => {
                // Leave the device-local heap a little slack rather than filling it to the last
                // byte: the driver makes its own internal allocations there (descriptor pools,
                // pipeline/shader memory, the command buffers themselves), and a heap with zero
                // room is how the "not enough memory for command submission" failure starts.
                const UMA_SPILL_MARGIN: u64 = 256 * 1024 * 1024;
                let need = requirements.size.saturating_add(UMA_SPILL_MARGIN);
                let mut dl_avail = device_local_room(&self.shared);
                // Held activation buffers and empty pool blocks may be room this buffer can use
                // rather than spill (`VulkanShared::reclaimable`), but a block is returned to the
                // device only once all of it is free, so they are given back first and the
                // decision is made on what the device then reports.
                if dl_avail < need
                    && dl_avail.saturating_add(self.shared.reclaimable()) >= need
                    && self.release_recycled() > 0
                {
                    dl_avail = device_local_room(&self.shared);
                }
                let fits_device_local = dl_avail >= need;
                (!fits_device_local && requirements.memory_type_bits & (1 << ty) != 0)
                    .then_some((ty, dl_avail))
            }
            _ => None,
        };

        // Budget guard: fail fast, with a clear error, BEFORE committing device-local memory the
        // budget can't cover (host-visible staging/readback/host-weights are exempt — the guard
        // protects VRAM only). A spilled buffer is charged its size here; a pooled one is
        // checked by `pool.allocate` under its lock, charged what it commits: nothing inside a
        // block already open, the whole block when it opens one.
        if let Some((ty, dl_avail)) = spill {
            if let Err(e) = self.check_vram_commit(pool::Commit::Own(requirements.size)) {
                unsafe { self.shared.device.destroy_buffer(buffer, None) };
                return Err(e.into());
            }
            // Both heaps are out if this fails, so report it rather than retrying on the
            // device-local heap we just established has no room (that path would recurse
            // straight back to here, and RADV would accept the allocation anyway and hand
            // the failure to the next submit as a device-lost — the exact thing this
            // spill exists to prevent).
            return match self.alloc_vram_mapped(
                buffer,
                size,
                &requirements,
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
            };
        }

        let admit = |commit| match location {
            Location::GpuOnly => self.check_vram_commit(commit),
            _ => Ok(()),
        };
        let allocation = self
            .shared
            .pool
            .allocate(
                requirements,
                location,
                dedicated,
                self.shared.has_mem_budget,
                admit,
            )
            .inspect_err(|_| {
                // Clean up the buffer we created if the guard or the allocation refuses it.
                unsafe { self.shared.device.destroy_buffer(buffer, None) };
            })?;

        // A host-visible location is one the host reads or writes through the mapping.
        // The pool asks for a coherent type there; this holds the rule whatever it picks.
        if location != Location::GpuOnly {
            if let Err(e) = check_host_mappable(label, self.shared.pool.memory_flags(&allocation)) {
                unsafe { self.shared.device.destroy_buffer(buffer, None) };
                self.shared.pool.free(allocation);
                return Err(e.into());
            }
        }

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
            unsafe { self.shared.device.destroy_buffer(buffer, None) };
            self.shared.pool.free(allocation);
            return Err(be(format!("bind_buffer_memory: {e}")).into());
        }

        // Charge the budget guard's fallback accounting (balanced by `VkBuffer::drop`).
        if location == Location::GpuOnly {
            self.shared
                .device_used
                .fetch_add(allocation.size(), Ordering::Relaxed);
        }

        // `device_address` callers added `SHADER_DEVICE_ADDRESS` to the buffer's usage above; the
        // pool carries the device-address flag on every block (see `Pool::new`), so every block it
        // hands back — pooled sub-allocation, personal or dedicated alike — carries the matching
        // memory-allocate flag and the query below is valid without any extra plumbing.
        let own_addr = device_address.then(|| unsafe {
            self.shared
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        });

        // Read once here: a mapping on a type [`host_mappable`] rejects is not handed out.
        let mapped = host_mappable(self.shared.pool.memory_flags(&allocation))
            .then(|| self.shared.pool.mapped_ptr(&allocation))
            .flatten();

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
        })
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
            unsafe { std::ptr::write_bytes(ptr, byte, buf.size) };
        } else {
            let word = u32::from_ne_bytes([byte; 4]);
            let size = fill_span(buf.size); // round UP to a 4-byte multiple: cover the whole extent
            if size > 0 {
                let vkbuf = buf.buffer;
                let off = buf.sub_offset as u64;
                let shared = Arc::clone(&self.shared);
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
                unsafe { std::ptr::write_bytes(ptr, 0u8, buf.size) };
            } else {
                let size = fill_span(buf.size); // round UP to a 4-byte multiple: cover the whole extent
                if size > 0 {
                    dev.push((buf.buffer, buf.sub_offset as u64, size));
                }
            }
        }
        if !dev.is_empty() {
            let shared = Arc::clone(&self.shared);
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
            if let Some(pb) = self.shared.weight_pb.lock().unwrap().as_ref() {
                pb.inc(bytes as u64);
            }
            return Ok(buf);
        }
        // KV cache: slice 0 of the u64/BDA migration (issue #74) — allocation-only enablement, NO
        // kernel reads this address yet (every attention/store/dequant dispatch still binds these
        // buffers exactly as before `vkb`). Unlike `Weights`, this is deliberately NOT an arena
        // sub-allocation: each `kbufs[l]`/`vbufs[l]` (and its fork/checkpoint/MTP-draft twins)
        // stays its OWN buffer object via the ordinary `make_buf_ex` path — the per-layer/per-side
        // structure is unchanged, it just gains `SHADER_DEVICE_ADDRESS` usage + an `own_addr`.
        // Smallest blast radius: only KV buffers get an address, not every `Activations`
        // scratch/partial/logits allocation in the engine.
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
            // The held activation buffers and the empty blocks the pool keeps are allocations
            // too: give them back, trim the empty blocks, and count again.
            match admit() {
                Err(_) if self.shared.release_recycled_unsettled() > 0 => admit()?,
                admitted => admitted?,
            }
            // Overflow (issue: KV-in-system-RAM), VRAM-FIRST: keep this KV buffer resident
            // in device-local VRAM while it leaves the session's spill reserve free (what the run
            // allocates after its cache: activations, the driver's pipelines); else place it in
            // host RAM, read by attention over PCIe via its device address (the read seam is 100%
            // BDA — see `alloc_kv_host`). This bounds PCIe cost to the overflow tail instead of
            // paying it on the whole cache; whole-host (slice-1 behavior) is now just the case
            // where nothing fits. On by default (`kv.overflow = true`); when disabled, KV stays in
            // device-local VRAM without spilling.
            if self.spill_armed() {
                // The placement reads the guard's own budget (`kv_stays_in_vram`), so a `true` here
                // with any reserve means the VRAM alloc's own guard will pass. Guard against the
                // rounding slop between the requested `bytes` and the allocation's aligned size at
                // the exact budget edge by treating a VRAM alloc failure as "spill it" rather than
                // propagating — the whole point of overflow mode is to degrade to host, never to
                // hard-error.
                //
                // `INFR_KV_OVERFLOW_VRAM_MB` (diagnostic) additionally caps CUMULATIVE KV-in-VRAM
                // bytes: it forces a partial (or, at 0, whole-host) spill on a model that would
                // otherwise fit entirely, so the mix path is exercisable on small models and the
                // whole-host case is reproducible apples-to-apples for benchmarking. It gates ONLY
                // this KV placement — never the real guard
                // (`kv_stays_in_vram`/`check_vram_budget`), which keeps protecting weights +
                // activations against true VRAM.
                if self.kv_stays_in_vram(bytes as u64) {
                    if let Ok(buf) =
                        self.make_buf_ex(bytes, Location::GpuOnly, "kv-cache", true, true)
                    {
                        self.shared.kv_spill.record_vram(bytes as u64);
                        return Ok(buf);
                    }
                }
                let buf = self.alloc_kv_host(bytes)?;
                self.shared.kv_spill.record_host(bytes as u64);
                return Ok(buf);
            }
            return self.make_buf_ex(bytes, Location::GpuOnly, "kv-cache", true, true);
        }
        let (location, label) = match usage {
            BufferUsage::Weights => unreachable!("Weights routed to bda_weight_alloc above"),
            BufferUsage::KvCache => unreachable!("KvCache routed to make_buf_ex above"),
            BufferUsage::Activations => (Location::GpuOnly, "activations"),
            BufferUsage::Staging => (Location::CpuToGpu, "staging"),
            BufferUsage::Readback => (Location::GpuToCpu, "readback"),
            // GpuToCpu = HOST_VISIBLE|HOST_CACHED system RAM — the point of the class is NOT
            // living in VRAM.
            BufferUsage::HostWeights => (Location::GpuToCpu, "host-weights"),
        };
        // A forward's transient buffers come back from the cache of the last one's, when it has
        // one of this size (`recycle.rs`).
        let recycled = if usage == BufferUsage::Activations {
            self.recycled_activations(bytes)
        } else {
            None
        };
        let mut buf = match recycled {
            Some(buf) => buf,
            None if usage == BufferUsage::Activations => {
                self.make_buf_for(bytes, location, label, pool::PoolUse::Activations, false)?
            }
            None => self.make_buf(bytes, location, label)?,
        };
        // Advance the weight-load progress bar for host-weights too (the single funnel every
        // weight upload passes through, so no loader can forget to account for a tensor).
        if matches!(usage, BufferUsage::HostWeights) {
            if let Some(pb) = self.shared.weight_pb.lock().unwrap().as_ref() {
                pb.inc(bytes as u64);
            }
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
        let buffer = unsafe { self.shared.device.create_buffer(&ci, None) }
            .map_err(|e| be(format!("create_buffer: {e}")))?;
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
        made.inspect_err(|_| unsafe { self.shared.device.destroy_buffer(buffer, None) })
            .map(|mut buf| {
                buf.location = Location::CpuToGpu;
                buf
            })
    }
}
