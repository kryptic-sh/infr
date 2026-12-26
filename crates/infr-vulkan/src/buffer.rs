//! `VkBuffer`, the backend's buffer and what backs it.

use super::*;

/// Downcast `&dyn Buffer` → `&VkBuffer`, CHECKED.
///
/// A `&dyn Buffer` can be any of several impls (`TpBuffer`, `EpBuffer`, `PipelineBuffer`, another
/// backend's buffer), and `infr multi` and the MTP draft path host several backends in one process,
/// so a mis-routed buffer is an ordinary backend error naming the operation. It does not check
/// which `VulkanBackend` made the buffer: a transfer uses [`as_own_vk_buf`].
///
/// Hot path: this runs per dispatch, so the success path must stay a `TypeId` compare and nothing
/// else — the message is built in the failure branch only (`ok_or_else`), never formatted eagerly.
/// `&dyn Buffer` exposes no type name, so the error reports what it CAN see (the logical extent and
/// whether the buffer carries a device address) plus the impls it plausibly was.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn as_vk_buf(b: &dyn Buffer) -> Result<&VkBuffer> {
    b.as_any().downcast_ref::<VkBuffer>().ok_or_else(|| {
        be(format!(
            "vulkan: buffer was not allocated by this VulkanBackend ({} bytes, device_addr={}) — \
             it is some other `Buffer` impl (a TpBuffer/EpBuffer/PipelineBuffer wrapper, or another \
             backend's buffer entirely). Unwrap it to the underlying VkBuffer before handing it to \
             a Vulkan op.",
            b.len_bytes(),
            if b.device_addr().is_some() {
                "yes"
            } else {
                "no"
            },
        ))
    })
}

/// [`as_vk_buf`] for a transfer recorded on `shared`'s device: another backend's `VkBuffer` is
/// refused, since its handles mean nothing on this one.
pub fn as_own_vk_buf<'a>(shared: &Arc<VulkanShared>, b: &'a dyn Buffer) -> Result<&'a VkBuffer> {
    let buf = as_vk_buf(b)?;
    if !Arc::ptr_eq(&buf.shared, shared) {
        return Err(be(
            "vulkan: the buffer belongs to another backend's device; a transfer takes only its \
             own backend's buffers",
        ));
    }
    Ok(buf)
}

/// Bounds-check ONE side of a device transfer: `bytes` must fit inside a buffer's LOGICAL extent
/// ([`VkBuffer::size`] — what the caller asked for, and what [`Buffer::len_bytes`] reports).
///
/// `size`, NOT the underlying `vk::Buffer`'s extent, is the right bound. A resident-BDA sub-tensor
/// (`Backing::BdaSub`) shares one big arena `vk::Buffer` with its neighbours and lives at
/// `sub_offset` inside it, so the whole-object extent would happily "validate" a transfer that runs
/// straight over the next sub-tensor. Every transfer path already folds `sub_offset` into its copy
/// region and then moves exactly `bytes`, so `bytes <= size` is precisely the condition that keeps
/// the touched range `[sub_offset, sub_offset + bytes)` inside this tensor's own slice of the block.
///
/// `op`/`role` only shape the message (`upload`'s wording, which predates this helper, is the
/// template): "upload: 64 bytes into a 32-byte buffer".
pub fn check_extent(op: &str, role: &str, bytes: usize, size: usize) -> Result<()> {
    if bytes > size {
        return Err(be(format!(
            "{op}: {bytes} bytes {role} a {size}-byte buffer"
        )));
    }
    Ok(())
}

/// One side of a device copy: the handle and where in it the buffer's `size` bytes start.
#[derive(Clone, Copy)]
pub struct Extent {
    pub(crate) handle: vk::Buffer,
    pub(crate) sub_offset: usize,
    pub(crate) size: usize,
}

impl Extent {
    /// Whether two logical byte ranges share any byte on the device: the same `vk::Buffer`
    /// handle and intersecting `[sub_offset, sub_offset + size)` ranges.
    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        self.size != 0
            && other.size != 0
            && self.handle == other.handle
            && self.sub_offset < other.sub_offset.saturating_add(other.size)
            && other.sub_offset < self.sub_offset.saturating_add(self.size)
    }
}

/// Whether `bytes` may be copied from `src_offset` in `src` to `dst_offset` in `dst`: each range
/// inside its buffer (see [`check_extent`]), and the two apart, which `vkCmdCopyBuffer` requires.
pub fn check_copy_ranges(
    src: Extent,
    src_offset: usize,
    dst: Extent,
    dst_offset: usize,
    bytes: usize,
) -> Result<()> {
    check_extent("copy", "out of", src_offset.saturating_add(bytes), src.size)?;
    check_extent("copy", "into", dst_offset.saturating_add(bytes), dst.size)?;
    let (from, to) = (src.sub_offset + src_offset, dst.sub_offset + dst_offset);
    if src.handle == dst.handle && from.abs_diff(to) < bytes {
        return Err(be(format!(
            "copy: {bytes} bytes onto an overlapping range of the same buffer"
        )));
    }
    Ok(())
}

// ── descriptor range ceiling (process-global) ─────────────────────────────────

/// The SMALLEST `maxStorageBufferRange` any device opened in this process reported — the real
/// ceiling on one descriptor binding's reach, which used to be assumed at 4 GiB and checked only in
/// debug builds.
///
/// Process-global because its consumer is `Recorder::vkb`, the single choke point every descriptor
/// binding goes through, which is reached from expressions that hold no backend handle. Taking the
/// MINIMUM keeps it conservative if a process ever opens two devices with different limits (a
/// multi-GPU run) — a bind that fits the smallest device's limit fits every device's.
pub static MAX_STORAGE_BUFFER_RANGE: AtomicU32 = AtomicU32::new(u32::MAX);

/// See [`MAX_STORAGE_BUFFER_RANGE`]. `u32::MAX` before any device has been opened, i.e. the check
/// it feeds is inert until a real limit has been reported.
pub fn max_storage_buffer_range() -> u32 {
    MAX_STORAGE_BUFFER_RANGE.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// Per-test-thread stand-in for [`max_storage_buffer_range`] at buffer creation, so a test can
    /// reach [`check_bindable_size`] with buffers this machine can allocate without lowering the
    /// process-wide limit under the tests running beside it.
    pub(crate) static TEST_BIND_MAX_BYTES: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Activation and KV-cache buffers are bound `WHOLE_SIZE` (a KV cache as the store→read barrier's
/// inert descriptor), and a whole binding's effective range is the buffer's size, which must fit
/// `maxStorageBufferRange`. Refusing it here, where a `Result` exists, keeps the recorder's
/// infallible bind helpers sound; arena sub-tensors check their own range in `Recorder::vkb`.
/// Staging and readback buffers are not held to it: the large ones (the pager ring) are only ever
/// copy sources.
pub fn check_bindable_size(bytes: usize) -> Result<()> {
    let limit = max_storage_buffer_range() as u64;
    #[cfg(test)]
    let limit = TEST_BIND_MAX_BYTES.with(|l| l.get()).unwrap_or(limit);
    let span = fill_span(bytes);
    if span > limit {
        return Err(be(format!(
            "a {span}-byte buffer exceeds this device's maxStorageBufferRange ({limit} bytes), the \
             most one descriptor binding may span"
        )));
    }
    Ok(())
}

// ── VkBuffer ──────────────────────────────────────────────────────────────────

/// What a dedicated mapped allocation ([`VulkanBackend::alloc_vram_mapped`]) is for, which decides
/// whether it counts against the device-local tally and what the `prof.vram` breakdown calls it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappedUse {
    /// Counted like any other device allocation: charged to `device_used`, and admitted by the
    /// guard where the caller asks for it.
    Device,
    /// The unified-memory overflow spill or a `kv.overflow` host KV buffer: off the device-local
    /// heap, not charged.
    Spill,
    /// An upload staging slot the backend placed in system memory itself, not charged.
    HostStaging,
}

/// How a `VkBuffer`'s device memory is owned.
pub enum Backing {
    /// A pool allocation (a shared range, a personal block or a dedicated one), freed back to the
    /// pool on drop (transient buffers, host-visible staging/readback), and where it is in host
    /// memory when its type is [`host_mappable`]. The pointer is read once, at allocation, from the
    /// pool's mapping of the allocation's whole block. A block is unmapped only when it is
    /// destroyed, which happens only after its last allocation is freed, and this buffer owns its
    /// allocation until `drop` frees it, so the pointer
    /// is valid exactly as long as the buffer, and nothing needs the pool's lock to read it.
    Pooled(ManuallyDrop<Allocation>, Option<*mut u8>),
    /// A dedicated block of the pool's heap in a memory type the backend chose itself
    /// ([`VulkanBackend::alloc_vram_mapped`], [`MappedUse`]), persistently mapped: the
    /// unified-memory overflow spill (`spilled: true`, see `probe_uma_overflow_type`), a host KV
    /// buffer, or an upload staging slot in system memory. `upload` memcpys straight through
    /// `ptr`, the heap's mapping of the block, which is unmapped only when the block is destroyed:
    /// when `drop` frees the allocation back to the pool, so the pointer is valid exactly as long
    /// as the buffer.
    Vram {
        alloc: ManuallyDrop<Allocation>,
        ptr: *mut u8,
        /// True when this is a UNIFIED-MEMORY SPILL (see `probe_uma_overflow_type`): the memory came
        /// from the non-device-local overflow heap, so it is NOT charged to `device_used` (the
        /// budget guard's device-local tally) — leaving the spill decision to ask "is the
        /// DEVICE-LOCAL heap full?" without the answer being polluted by the bytes it already
        /// spilled elsewhere. A `false` (device-local mapped) buffer is charged to `device_used`
        /// like any other GpuOnly allocation.
        spilled: bool,
    },
    /// A logical BYTE RANGE of a [`BdaWeightArena`] block's single big `vk::Buffer` (resident weight
    /// sub-tensors — see [`VulkanBackend::bda_weight_alloc`]). Unlike every other
    /// variant, `VkBuffer::buffer` here is NOT this handle's own object: it is the block's buffer,
    /// shared byte-for-byte with every other sub-tensor carved from the same block, and with the
    /// block's own keepalive copy. The `Arc` is what keeps the block (and therefore its memory and
    /// buffer handle) alive for as long as any sub-tensor referencing it is alive; dropping this
    /// variant frees NOTHING — no `destroy_buffer`, no memory free — that happens exactly once, when
    /// the last `Arc<BdaBlockHandle>` clone (the arena's own, or the last live sub-tensor's) drops
    /// and `BdaBlockHandle::buf`'s ordinary `VkBuffer::drop` runs.
    ///
    /// Descriptor binds of a sub-tensor (`recorder::Recorder::vkb`) are legal as long as they carry
    /// this tensor's own `(sub_offset, range)`, never `(0, WHOLE_SIZE)` — the latter describes the
    /// whole shared block, not the tensor. A big matmul weight is instead read through its 64-bit
    /// `device_addr()` by a `-DSTREAMED` shader twin, required once the range would exceed
    /// `maxStorageBufferRange`/4 GiB and preferred for the big matmul families regardless.
    BdaSub(Arc<BdaBlockHandle>),
    /// A logical BYTE RANGE of a single planned activation arena `VkBuffer` (`memory.act_arena`).
    /// Like [`Self::BdaSub`], `VkBuffer::buffer` is the arena's handle shared with every
    /// other sub-view in the pass, and the `Arc` keeps the arena alive until the last sub-view
    /// drops; dropping this variant frees nothing and does not destroy `buffer`. Descriptor binds
    /// (`Recorder::vkb`, `vkb_off`, `vkb_bytes`) always bind this view's `(sub_offset, range)`
    /// clamped to its slot, never `WHOLE_SIZE`.
    ActSub(Arc<VkBuffer>),
    /// A DEDICATED `VkDeviceMemory` allocated with an EXTERNAL handle type (dma-buf / opaque-fd) —
    /// the cross-device P2P path (see `p2p.rs`). Two flavours share this variant. On the EXPORT
    /// side (device A) the memory is allocated with `VkExportMemoryAllocateInfo` and its fd handed
    /// out by `vkGetMemoryFdKHR`; this buffer keeps the underlying pages alive for device B. On the
    /// IMPORT side (device B) the memory is allocated with `VkImportMemoryFdInfoKHR`, ALIASING
    /// device A's physical bytes — reads/writes here go straight to A's memory over PCIe, no host
    /// copy.
    ///
    /// Never host-mapped (`mapped_ptr` = `None`, so `upload`/`download` use the staging path).
    /// Freed with a plain `vkFreeMemory` on drop (no unmap). Deliberately OUTSIDE the VRAM budget
    /// accounting: this is a gated probe/transport capability, not wired into any model path, and
    /// the import side aliases memory already owned by the exporting backend.
    ///
    /// It is still a live `VkDeviceMemory`, so it counts in `raw_memory_allocations` from the moment
    /// it is made to its drop.
    External { memory: vk::DeviceMemory },
    /// Host memory imported via `VK_EXT_external_memory_host` (`alloc/import.rs`).
    ///
    /// `host` keeps the underlying host mapping alive for as long as the device memory aliases it.
    /// On a clean drop, `self.buffer` is destroyed first, `memory` is freed second,
    /// `raw_memory_allocations` and `memory_plan` are released, and `host` is dropped last. On a
    /// poisoned backend, `Drop` returns early so `ManuallyDrop` leaks `host` rather than unmapping
    /// pages under in-flight GPU work.
    ///
    /// Never exposes a writable host pointer (`mapped_ptr` returns `None`). Counted in
    /// `raw_memory_allocations` and `memory_plan`, and excluded from `device_used` because
    /// imported file pages alias the OS page cache rather than committing a new device-local
    /// allocation.
    Imported {
        memory: vk::DeviceMemory,
        mem_type: u32,
        host: ManuallyDrop<Arc<dyn AsRef<[u8]> + Send + Sync>>,
    },
}

/// Backing memory slice for a mapped allocation whose memory type lacks `HOST_COHERENT`,
/// used to issue atom-aligned `vkFlushMappedMemoryRanges` / `vkInvalidateMappedMemoryRanges`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonCoherentRange {
    /// Underlying `VkDeviceMemory` handle of the block.
    pub(crate) memory: vk::DeviceMemory,
    /// Byte offset of this allocation within `memory`.
    pub(crate) alloc_offset: u64,
    /// Total byte size of the `VkDeviceMemory` block (clamping ceiling for
    /// `vkFlushMappedMemoryRanges` / `vkInvalidateMappedMemoryRanges`).
    pub(crate) block_size: u64,
}

/// Compute an atom-aligned `(offset, size)` for `vkFlushMappedMemoryRanges` or
/// `vkInvalidateMappedMemoryRanges` covering `[alloc_offset + rel_offset, alloc_offset +
/// rel_offset + len)`, clamped to `[0, block_size]`. Returns `None` when `len == 0` or
/// `alloc_offset + rel_offset >= block_size`.
pub fn aligned_non_coherent_range(
    alloc_offset: u64,
    block_size: u64,
    rel_offset: u64,
    len: u64,
    atom: u64,
) -> Option<(u64, u64)> {
    if len == 0 || block_size == 0 {
        return None;
    }
    let atom = atom.max(1);
    let abs_start = alloc_offset.saturating_add(rel_offset);
    if abs_start >= block_size {
        return None;
    }
    let abs_end = abs_start.saturating_add(len).min(block_size);
    let aligned_start = (abs_start / atom) * atom;
    let aligned_end = abs_end.div_ceil(atom).saturating_mul(atom).min(block_size);
    let size = aligned_end.saturating_sub(aligned_start);
    (size > 0).then_some((aligned_start, size))
}

pub struct VkBuffer {
    pub(crate) shared: Arc<VulkanShared>,
    pub(crate) buffer: vk::Buffer,
    pub(crate) backing: Backing,
    /// Logical buffer size (what the caller asked for and what `upload`/`fill_buf` touch).
    pub(crate) size: usize,
    /// Device-memory bytes actually committed for this buffer (`requirements.size`, i.e. `size`
    /// rounded up for alignment). Charged to / released from the VRAM budget guard's accounting
    /// by [`Backing::Vram`], whose dedicated block is exactly this size.
    pub(crate) mem_size: u64,
    pub(crate) location: Location,
    /// Byte offset of this tensor's logical range within `buffer` — `0` for every buffer except a
    /// resident-BDA weight sub-tensor (`Backing::BdaSub`, see [`BdaWeightArena`]), where several
    /// `VkBuffer` handles share ONE big `vk::Buffer` (the arena block) and this field is what tells
    /// them apart. Every upload/download/fill site that touches `buffer` at a byte offset must add
    /// this in, and [`Buffer::device_addr`] is `block_base_addr + sub_offset`.
    pub(crate) sub_offset: usize,
    /// `vkGetBufferDeviceAddress(buffer)` for a buffer that owns ITS OWN `SHADER_DEVICE_ADDRESS`
    /// buffer object (unlike `Backing::BdaSub`, which shares an arena block's handle and derives
    /// its address from the block's `base_addr + sub_offset` instead). Populated by `make_buf_ex`/
    /// `alloc_vram_mapped` whenever they were asked for a device address — today that's the
    /// resident-BDA/paged-MoE arena blocks themselves (`Backing::Pooled`/`Backing::Vram`) and
    /// `BufferUsage::KvCache` allocations (see [`Buffer::device_addr`]). `None` for every buffer
    /// that never requested one.
    pub(crate) own_addr: Option<u64>,
    /// This buffer's charge against [`VulkanShared::act_live`] — its logical size when it was
    /// allocated as [`BufferUsage::Activations`], and `0` for every other usage (weights, KV,
    /// staging, readback), which the activation high-water mark deliberately does not count.
    /// Set by `make_alloc`, released by this buffer's `Drop`.
    pub(crate) act_bytes: u64,
    /// Present only for a direct-mapped `Weights` allocation whose memory type lacks
    /// `HOST_COHERENT`, so CPU writes flush and CPU reads invalidate atom-aligned ranges.
    pub(crate) non_coherent: Option<NonCoherentRange>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VkBuffer {
    /// Carve an activation-arena sub-view at `[offset, offset + size)` inside `arena`.
    ///
    /// # Panics
    ///
    /// Panics if `offset` is not aligned to [`crate::recorder::STORAGE_OFFSET_ALIGN`] or if
    /// `offset + size` exceeds `arena.size`.
    pub(crate) fn act_sub(arena: Arc<Self>, offset: usize, size: usize) -> Self {
        assert!(
            offset.is_multiple_of(crate::recorder::STORAGE_OFFSET_ALIGN),
            "activation-arena sub-view offset {offset} is not aligned to {}",
            crate::recorder::STORAGE_OFFSET_ALIGN
        );
        assert!(
            offset
                .checked_add(size)
                .is_some_and(|end| end <= arena.size),
            "activation-arena sub-view [{offset}, {offset}+{size}) exceeds arena size {}",
            arena.size
        );
        let shared = Arc::clone(&arena.shared);
        let buffer = arena.buffer;
        let location = arena.location;
        Self {
            shared,
            buffer,
            backing: Backing::ActSub(arena),
            size,
            mem_size: 0,
            location,
            sub_offset: offset,
            own_addr: None,
            act_bytes: 0,
            non_coherent: None,
        }
    }

    /// Whether this buffer's logical byte range shares any byte with `other`'s on the device:
    /// the same `vk::Buffer` handle and intersecting `[sub_offset, sub_offset + size)` ranges.
    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        self.extent().overlaps(&other.extent())
    }

    /// This buffer as one side of a device copy.
    pub(crate) fn extent(&self) -> Extent {
        Extent {
            handle: self.buffer,
            sub_offset: self.sub_offset,
            size: self.size,
        }
    }

    /// The `bytes` bytes of this buffer from `offset`, as the precision log names them.
    pub(crate) fn precision_span(&self, offset: usize, bytes: u64) -> precision_spans::Span {
        precision_spans::Span {
            handle: vk::Handle::as_raw(self.buffer),
            start: (self.sub_offset + offset) as u64,
            len: bytes,
        }
    }

    /// Persistently-mapped host pointer for host-visible buffers — pooled host-visible allocations
    /// AND [`Backing::Vram`] weights (device-local VRAM the host can write through, via ReBAR).
    /// `None` for plain device-local or arena buffers, which are filled via a staging copy.
    /// Every "can I just memcpy into this?" decision (`upload`, `fill_buf`) keys off this.
    ///
    /// The pool maps every host-visible block, including a device-local one a `GpuOnly`
    /// buffer lands in; a mapping on a type [`host_mappable`] rejects is not handed out, so such a
    /// buffer takes the staging path. The other backings are refused at allocation on such a type.
    pub(crate) fn mapped_ptr(&self) -> Option<*mut u8> {
        match &self.backing {
            // Recorded at allocation (see `Backing::Pooled`), so no pool lock on the host paths.
            Backing::Pooled(_, mapped) => *mapped,
            Backing::Vram { ptr, .. } => Some(*ptr),
            // Defensive, not currently reachable: `bda_weight_alloc`'s blocks are plain `GpuOnly`
            // dedicated allocations (never host-mapped), so `buf.mapped_ptr()` is `None` today. If a
            // future block ever WERE host-visible, offsetting by `sub_offset` here is what keeps
            // every "can I just memcpy?" call site (`upload`/`fill_buf`) correct without change.
            // SAFETY: `sub_offset` lies inside the block's buffer, which the block's mapping covers
            // whole.
            Backing::BdaSub(block) => block
                .buf
                .mapped_ptr()
                .map(|p| unsafe { p.add(self.sub_offset) }),
            // SAFETY: `act_sub` verified `sub_offset + size <= arena.size`, so `sub_offset` lies
            // within the arena's mapping when host-mapped.
            Backing::ActSub(arena) => arena
                .mapped_ptr()
                .map(|p| unsafe { p.add(self.sub_offset) }),
            // External P2P memory and imported host mappings are never exposed as writable host
            // pointers.
            Backing::External { .. } | Backing::Imported { .. } => None,
        }
    }

    /// Underlying non-coherent range and this buffer's byte offset within it, or `None` when
    /// the backing memory is `HOST_COHERENT` (or unmapped).
    fn non_coherent_range(&self) -> Option<(NonCoherentRange, u64)> {
        if let Some(nc) = self.non_coherent {
            return Some((nc, self.sub_offset as u64));
        }
        match &self.backing {
            Backing::BdaSub(block) => block
                .buf
                .non_coherent
                .map(|nc| (nc, self.sub_offset as u64)),
            Backing::ActSub(arena) => arena.non_coherent.map(|nc| (nc, self.sub_offset as u64)),
            _ => None,
        }
    }

    /// Flush `[rel_offset, rel_offset + len)` to device visibility when this buffer's mapping is
    /// non-coherent. No-op when `HOST_COHERENT` or unmapped.
    pub(crate) fn flush_if_non_coherent(&self, rel_offset: usize, len: usize) -> Result<()> {
        let Some((nc, base_sub)) = self.non_coherent_range() else {
            return Ok(());
        };
        let Some((offset, size)) = aligned_non_coherent_range(
            nc.alloc_offset,
            nc.block_size,
            base_sub.saturating_add(rel_offset as u64),
            len as u64,
            self.shared.non_coherent_atom_size,
        ) else {
            return Ok(());
        };
        let range = vk::MappedMemoryRange::default()
            .memory(nc.memory)
            .offset(offset)
            .size(size);
        // SAFETY: `nc.memory` is this buffer's live, persistently mapped `VkDeviceMemory` block,
        // and `(offset, size)` is atom-aligned and clamped to `nc.block_size`.
        unsafe { self.shared.device.flush_mapped_memory_ranges(&[range]) }
            .map_err(|e| be(format!("flush_mapped_memory_ranges: {e}")))
    }

    /// Invalidate `[rel_offset, rel_offset + len)` before host reads when this buffer's mapping
    /// is non-coherent. No-op when `HOST_COHERENT` or unmapped.
    pub(crate) fn invalidate_if_non_coherent(&self, rel_offset: usize, len: usize) -> Result<()> {
        let Some((nc, base_sub)) = self.non_coherent_range() else {
            return Ok(());
        };
        let Some((offset, size)) = aligned_non_coherent_range(
            nc.alloc_offset,
            nc.block_size,
            base_sub.saturating_add(rel_offset as u64),
            len as u64,
            self.shared.non_coherent_atom_size,
        ) else {
            return Ok(());
        };
        let range = vk::MappedMemoryRange::default()
            .memory(nc.memory)
            .offset(offset)
            .size(size);
        // SAFETY: `nc.memory` is this buffer's live, persistently mapped `VkDeviceMemory` block,
        // and `(offset, size)` is atom-aligned and clamped to `nc.block_size`.
        unsafe { self.shared.device.invalidate_mapped_memory_ranges(&[range]) }
            .map_err(|e| be(format!("invalidate_mapped_memory_ranges: {e}")))
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Drop for VkBuffer {
    fn drop(&mut self) {
        match &self.backing {
            // The arena lives on, and a later tensor may already have written these bytes. What
            // was rounded here is forgotten where the slot dies (`adapter/arena_deaths.rs`).
            Backing::ActSub(_) => {}
            // The block lives on too, and holds its other tensors.
            Backing::BdaSub(_) => self
                .shared
                .precision
                .forget(self.precision_span(0, self.size as u64)),
            // A later buffer may reuse the handle: it must not inherit this one's roundings.
            _ => self
                .shared
                .precision
                .forget(precision_spans::Span::whole(vk::Handle::as_raw(
                    self.buffer,
                ))),
        }
        // Release this buffer's share of the live-activation tally (see `VulkanShared::act_live`).
        // `act_peak` is a high-water mark and deliberately never comes back down.
        if self.act_bytes > 0 {
            self.shared
                .act_live
                .fetch_sub(self.act_bytes, Ordering::Relaxed);
        }
        // Work that never completed may still be reading or writing this memory: leak it rather
        // than free it under the GPU (see `gpu_wait`).
        if self.shared.poisoned() {
            return;
        }
        // SAFETY: the backend is not poisoned, and each handle here is this buffer's own (a
        // `BdaSub`'s is skipped), taken once. That the GPU is done with them rests on every submit
        // being waited before the buffers it names are dropped: forwards and one-shots wait in the
        // call, while the staging ring's and the semaphore submits rely on their callers. No type
        // enforces it.
        unsafe {
            match &mut self.backing {
                Backing::Pooled(alloc, _) => {
                    let alloc = ManuallyDrop::take(alloc);
                    self.shared.free_pooled(alloc, self.location);
                }
                // A dedicated block from `alloc_vram_mapped` (`MappedUse`): the UMA overflow
                // spill, a host KV buffer and a system-memory upload staging slot are all
                // `spilled: true`, off the device-local heap and never counted there. Only
                // `MappedUse::Device` (`spilled: false`: a counted mapped buffer, such as the
                // staging ring on unified memory) is charged to `device_used` at allocation, so
                // balance that same charge here. The heap unmaps and frees the block.
                Backing::Vram { alloc, spilled, .. } => {
                    let alloc = ManuallyDrop::take(alloc);
                    self.shared
                        .memory_plan
                        .release(alloc.memory_type(), alloc.size());
                    if !*spilled {
                        self.shared
                            .device_used
                            .fetch_sub(self.mem_size, Ordering::Relaxed);
                    }
                    self.shared.pool.free(alloc);
                }
                // Shares the block's `vk::Buffer` handle byte-for-byte with every other sub-tensor
                // and the block's own keepalive copy — this handle owns NEITHER the buffer object
                // NOR its memory, only an `Arc` clone. Dropping the `Arc` (below, implicitly, when
                // `self.backing` itself drops) is the whole of this handle's cleanup; the actual
                // `destroy_buffer`/memory-free happens once, inside `BdaBlockHandle::buf`'s own
                // `VkBuffer::drop`, when the last clone goes away.
                Backing::BdaSub(_) | Backing::ActSub(_) => {}
                // A dedicated external-memory allocation (P2P export or import). Never host-mapped,
                // so no unmap — just free the memory. On the export side this releases device A's
                // pages once no importer still references the underlying dma-buf/fd (each side owns
                // an independent `VkDeviceMemory` over the same pages, freed independently).
                Backing::External { memory } => {
                    self.shared.device.free_memory(*memory, None);
                    self.shared
                        .raw_memory_allocations
                        .fetch_sub(1, Ordering::Relaxed);
                }
                // Host-pointer import (`VK_EXT_external_memory_host`): destroy the buffer FIRST,
                // free the device memory SECOND, release allocation/heap accounting, and drop the
                // host mapping handle LAST so the pages stay mapped until the device alias is gone.
                Backing::Imported {
                    memory,
                    mem_type,
                    host,
                } => {
                    self.shared.device.destroy_buffer(self.buffer, None);
                    self.shared.device.free_memory(*memory, None);
                    self.shared
                        .raw_memory_allocations
                        .fetch_sub(1, Ordering::Relaxed);
                    self.shared.memory_plan.release(*mem_type, self.mem_size);
                    ManuallyDrop::drop(host);
                }
            }
            // Every OTHER variant owns `self.buffer` outright and must destroy it here. A `BdaSub`
            // or `ActSub` handle's `buffer` is an alias of its arena's — destroying it here would
            // destroy the arena out from under every other sub-view still referencing it — and
            // `Imported` already destroyed its buffer above before freeing the imported memory and
            // dropping the host mapping.
            if !matches!(
                self.backing,
                Backing::BdaSub(_) | Backing::ActSub(_) | Backing::Imported { .. }
            ) {
                self.shared.device.destroy_buffer(self.buffer, None);
            }
        }
    }
}

// SAFETY: the raw pointers in `Backing` point into the mapping of memory this buffer owns or keeps
// alive, and are valid on any thread, as are its Vulkan handles. Writes through them are not
// synchronised between threads: that two do not write one buffer at once is the caller's, as for
// the GPU's use of it.
unsafe impl Send for VkBuffer {}

// SAFETY: as for `Send`, above.
unsafe impl Sync for VkBuffer {}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Buffer for VkBuffer {
    fn len_bytes(&self) -> usize {
        self.size
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn device_addr(&self) -> Option<u64> {
        if let Some(addr) = self.own_addr {
            return Some(addr);
        }
        match &self.backing {
            Backing::BdaSub(block) => Some(block.base_addr + self.sub_offset as u64),
            _ => None,
        }
    }
}

/// Buffer usage flags for every device buffer (must match across the arena probe and all
/// allocations so their memory-type bits / alignment agree).
pub const BUFFER_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw()
        // Any buffer may serve as vkCmdDispatchIndirect args (the split-K replay prologue writes
        // the partial pass's workgroup count GPU-side).
        | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw(),
);

/// Whether the host may read and write memory of a type with `flags` through a persistent mapping.
/// Nothing in this backend calls `vkFlushMappedMemoryRanges` or `vkInvalidateMappedMemoryRanges`,
/// so the type must be host-coherent as well as host-visible. Every mapped access
/// ([`VkBuffer::mapped_ptr`] and its callers) relies on this: a host-accessed allocation on any
/// other type is refused ([`check_host_mappable`]), and a device-local one is filled and read
/// through a staging copy instead of its mapping.
pub fn host_mappable(flags: vk::MemoryPropertyFlags) -> bool {
    flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
}

/// Whether two bound buffers may share device bytes: the same object passed twice, two
/// `VkBuffer` logical ranges that overlap, or a wrapper whose extent cannot be range-checked
/// (treated conservatively as aliasing). Used to keep a sharded in-place launch off the aliased
/// inputs it would race with.
pub fn buffers_overlap(a: &dyn Buffer, b: &dyn Buffer) -> bool {
    if crate::pager::buffer_identity(a) == crate::pager::buffer_identity(b) {
        return true;
    }
    match (
        a.as_any().downcast_ref::<VkBuffer>(),
        b.as_any().downcast_ref::<VkBuffer>(),
    ) {
        (Some(va), Some(vb)) => va.overlaps(vb),
        _ => true,
    }
}

/// Whether `buf` is a Vulkan buffer the host reads through a mapping of device-local memory:
/// `Some(true)` there, `Some(false)` for any other buffer this backend allocated, `None` for one
/// it did not. Read from the memory type the buffer was actually placed in, so it holds whatever
/// the allocator chose. A kernel writes device-local memory at device speed; a host-visible type
/// that is not device-local is system memory on the far side of the bus, where a kernel's
/// scattered writes cost far more than one bulk copy. A `Readback` buffer reads `Some(true)` on
/// the Intel Xe1 iGPU, and `Some(false)` on the Raphael iGPU under RADV; a discrete card's goes to
/// host-cached system memory, resizable BAR or not, because the allocator prefers a host-cached
/// type for it.
pub fn mapped_device_local(buf: &dyn Buffer) -> Option<bool> {
    let vk_buf = buf.as_any().downcast_ref::<VkBuffer>()?;
    if let Backing::ActSub(arena) = &vk_buf.backing {
        return mapped_device_local(arena.as_ref());
    }
    let device_local = match &vk_buf.backing {
        Backing::Pooled(a, _) => vk_buf
            .shared
            .pool
            .memory_flags(a)
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
        Backing::Vram { spilled, .. } => !spilled,
        Backing::BdaSub(_)
        | Backing::ActSub(_)
        | Backing::External { .. }
        | Backing::Imported { .. } => false,
    };
    Some(device_local && vk_buf.mapped_ptr().is_some())
}

/// Whether the `logits.decode_row` tuning of `vk` has the LM head write a session's decode logits
/// row straight to its host buffer (`direct`), whatever memory that buffer landed in.
pub fn decode_logits_direct(vk: &VulkanBackend) -> bool {
    vk.tuning().logits_decode_row == tuning::LogitsDecodeRow::Direct
}

/// [`decode_logits_direct`] for the device that owns `buf`; `None` for a buffer this backend did
/// not allocate.
pub fn decode_logits_direct_for(buf: &dyn Buffer) -> Option<bool> {
    let vk_buf = buf.as_any().downcast_ref::<VkBuffer>()?;
    Some(vk_buf.shared.tuning.logits_decode_row == tuning::LogitsDecodeRow::Direct)
}

#[cfg(test)]
mod transfer_tests {
    use super::*;
    use ash::vk::Handle;

    fn extent(handle: u64, sub_offset: usize, size: usize) -> Extent {
        Extent {
            handle: vk::Buffer::from_raw(handle),
            sub_offset,
            size,
        }
    }

    #[test]
    fn a_copy_past_either_buffer_or_onto_itself_is_refused() {
        let (a, b) = (extent(1, 0, 64), extent(2, 0, 32));
        let ok = |s, so, d, dof, n| check_copy_ranges(s, so, d, dof, n).is_ok();
        assert!(ok(a, 32, b, 0, 32));
        assert!(!ok(a, 36, b, 0, 32), "past the source");
        assert!(!ok(a, 0, b, 4, 32), "past the destination");
        assert!(!ok(a, usize::MAX, b, 0, 4), "an offset that wraps");
        assert!(ok(a, 0, a, 32, 32), "apart in one buffer");
        assert!(!ok(a, 0, a, 28, 32), "overlapping");
        // Two tensors of one shared block do not overlap.
        assert!(ok(extent(3, 0, 16), 0, extent(3, 256, 16), 0, 16));
    }

    struct DummyBuffer([u8; 1]);

    impl Buffer for DummyBuffer {
        fn len_bytes(&self) -> usize {
            self.0.len()
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn extent_overlap_is_same_handle_and_intersecting_ranges() {
        // `VkBuffer::overlaps` delegates to `Extent::overlaps` through `extent()`, so this covers
        // the same-object, overlapping-range and disjoint-range cases.
        assert!(extent(1, 0, 64).overlaps(&extent(1, 0, 64)), "same object");
        assert!(
            extent(1, 0, 64).overlaps(&extent(1, 32, 64)),
            "overlapping sub-ranges"
        );
        assert!(
            !extent(1, 0, 32).overlaps(&extent(1, 32, 32)),
            "touching ranges are disjoint"
        );
        assert!(
            !extent(1, 0, 32).overlaps(&extent(1, 48, 32)),
            "disjoint sub-ranges"
        );
        assert!(
            !extent(1, 0, 32).overlaps(&extent(2, 0, 32)),
            "different handles"
        );
        assert!(
            !extent(1, 0, 0).overlaps(&extent(1, 0, 32)),
            "an empty range overlaps nothing"
        );
        assert!(
            !extent(1, 32, 0).overlaps(&extent(1, 0, 64)),
            "an interior empty range overlaps nothing"
        );
        assert!(
            !extent(1, 0, 64).overlaps(&extent(1, 32, 0)),
            "an interior empty range on the other side overlaps nothing"
        );
    }

    #[test]
    fn buffers_overlap_treats_same_object_and_non_vk_buffers_as_aliasing() {
        let (a, b) = (DummyBuffer([0]), DummyBuffer([0]));
        assert!(buffers_overlap(&a, &a), "the same buffer object aliases");
        assert!(
            buffers_overlap(&a, &b),
            "non-VkBuffer wrappers cannot be range-checked and are treated as aliasing"
        );
    }
}
