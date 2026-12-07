//! Where can a GPU read its weights from, and what does each place cost to fill?
//!
//! One set of bytes is placed in every memory placement a weight could live in. Each arm is named
//! `placement/upload`, after the two settings of plan 25 (`docs/plan/25-memory-paths.md`): the
//! placement (`device_local`, or `system` memory the kernels read in place) and, for a
//! device-local placement, how the bytes get there.
//!
//! - `device_local/staged_today`: a `BufferUsage::Weights` buffer filled the way a model load
//!   fills it today, block by block through the staging ring (`upload_staged_ring`), whose slots
//!   gpu-allocator puts where `MemoryLocation::CpuToGpu` resolves.
//! - `device_local/staged`: the same, with the ring's slots in host-visible system memory that is
//!   not device-local (write-combined where the device offers it).
//! - `device_local/direct`: a device-local, host-visible type the CPU writes straight into. With
//!   Resizable BAR this is the whole of VRAM; without it (and on an integrated GPU) it is a small
//!   window, so the arm is capped by its heap (and left out below [`MIN_ARM`]). Nothing here
//!   allocates past a heap's size, which Vulkan does not allow.
//! - `system/uncached`, `system/cached`: host-visible system memory, not device-local, without
//!   and with `HOST_CACHED`, written by the CPU and read by the GPU in place.
//! - `system/import_anon_t<type>`, `system/import_file`: host memory imported with
//!   `VK_EXT_external_memory_host`, an anonymous allocation (one arm per importable type) and a
//!   file mapping (the zero-copy path a GGUF mapping would take): read-only where the driver
//!   imports it and a trial read on a throwaway backend completes, since a driver can accept the
//!   import and lose the device at the next submit (ANV does), else copy-on-write.
//!
//! Each arm reports its memory type, flags and heap, the CPU's fill time, the GPU's read
//! bandwidth through a checksum kernel (`bw_check.comp`), and the decode GEMV's time on real
//! shapes, rotated through the whole buffer so the reads come from memory, not a cache. Every
//! read is checked: each checksum against the host's, and each arm's GEMV output against the
//! `device_local/staged_today` arm's on the same bytes, bit for bit. A last check repeats the
//! one-shot `Backend::upload` round trip of B-IGPU-STAGED-UPLOAD-CORRUPT.
//!
//! The rounds interleave the arms, so drift lands on all of them. An arm's fill figure is the
//! median of all its fills: its creation and each timed round's refill; an import arm is filled
//! once, at its creation. `INFR_UMA_PROBE_MIB` sets the size (512 MiB on an integrated GPU when
//! unset; on a discrete one 1024, or a quarter of the device-local memory free when that is less),
//! `INFR_UMA_PROBE_ROUNDS` the timed rounds (5), `INFR_UMA_PROBE_DIR` the directory the file arm's
//! file is written to (a new directory under `~/.cache` when unset). Run on the device `INFR_DEV`
//! names:
//!
//!   INFR_DEV=Vulkan1 cargo test -p infr-vulkan --release --lib uma_probe -- --ignored --nocapture
// Wrapped in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its output as test output.
#[cfg(test)]
mod tests {
    use crate::{
        as_vk_buf, be as err, copy_to_mapped, Backing, VkBuffer, VulkanBackend, VulkanShared,
        BUFFER_USAGE, RING_SLOTS, RING_SLOT_BYTES,
    };
    use ash::vk;
    use gpu_allocator::MemoryLocation;
    use infr_core::backend::{Backend, Buffer, BufferUsage};
    use infr_core::error::Result;
    use infr_core::DType;
    use rayon::prelude::*;
    use std::alloc::Layout;
    use std::mem::ManuallyDrop;
    use std::ptr::NonNull;
    use std::sync::Arc;
    use std::time::Instant;

    const MIB: usize = 1 << 20;
    /// The smallest arm: at least the largest GEMV slice of [`SHAPES`], so every arm has a slice
    /// to rotate through, and past the end of the last one-shot round trip's window
    /// ([`ROUND_TRIPS`] windows of [`ROUND_TRIP`] bytes, a MiB apart), so every window of the
    /// source exists. The test asserts both before any GPU work.
    const MIN_ARM: usize = 64 * MIB;
    /// The one-shot `Backend::upload` round trip's buffer size (B-IGPU-STAGED-UPLOAD-CORRUPT's
    /// reproduction).
    const ROUND_TRIP: usize = 40 * MIB;
    /// How many round trips run, each on a window of the source a MiB further in.
    const ROUND_TRIPS: usize = 20;
    /// The AMD-only property bits: allocating such a type needs the `deviceCoherentMemory`
    /// feature, which the backend does not enable, so no arm may land on one.
    const AMD_BITS: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD.as_raw()
            | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD.as_raw(),
    );
    /// One Qwen3-8B Q4_K_M layer's tensors in load order, in bytes: the attention norm, q, k, v
    /// (Q6_K), o, the FFN norm, gate, up and down (Q6_K). The fill arms upload the buffer in
    /// blocks of these sizes, as a model load would.
    const LAYER_BLOCKS: [usize; 9] = [
        16_384, 9_437_184, 2_359_296, 3_440_640, 9_437_184, 16_384, 28_311_552, 28_311_552,
        41_287_680,
    ];
    /// The decode GEMV shapes: (label, in_f, out_f, dtype), Qwen3-8B's attention projection and
    /// its FFN up and down.
    const SHAPES: [(&str, usize, usize, DType); 3] = [
        ("4096x4096 q4k", 4096, 4096, DType::Q4K),
        ("up 4096->12288 q4k", 4096, 12288, DType::Q4K),
        ("down 12288->4096 q6k", 12288, 4096, DType::Q6K),
    ];
    /// Workgroup counts the checksum read tries on the first arm; the fastest is used for every
    /// arm.
    const SCAN_GROUPS: [usize; 4] = [64, 256, 1024, 4096];

    /// `value`, the variable `key` as read, as a number above 0; `None` when it is unset. The
    /// caller reads it with the name spelled out, so the config layer's env-read guard sees it.
    fn positive_count(
        key: &str,
        value: std::result::Result<String, std::env::VarError>,
    ) -> Option<usize> {
        value.ok().map(|s| {
            s.parse::<usize>()
                .ok()
                .filter(|&v| v > 0)
                .unwrap_or_else(|| panic!("{key}: expected a number above 0 (got {s:?})"))
        })
    }

    // ── memory types ──────────────────────────────────────────────────────────────────────────

    fn describe(mp: &vk::PhysicalDeviceMemoryProperties, ty: u32) -> String {
        let t = mp.memory_types[ty as usize];
        let h = mp.memory_heaps[t.heap_index as usize];
        format!(
            "type {ty} {:?} heap {} ({:.2} GiB {:?})",
            t.property_flags,
            t.heap_index,
            h.size as f64 / (1u64 << 30) as f64,
            h.flags
        )
    }

    /// The first type in `bits` holding every flag of `want`, none of `avoid` and no AMD-only bit,
    /// on a heap that is device-local exactly when `heap_dl` says so (either, when `None`).
    fn find_type(
        mp: &vk::PhysicalDeviceMemoryProperties,
        bits: u32,
        want: vk::MemoryPropertyFlags,
        avoid: vk::MemoryPropertyFlags,
        heap_dl: Option<bool>,
    ) -> Option<u32> {
        (0..mp.memory_type_count).find(|&i| {
            let t = mp.memory_types[i as usize];
            let dl = mp.memory_heaps[t.heap_index as usize]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
            bits & (1 << i) != 0
                && t.property_flags.contains(want)
                && !t.property_flags.intersects(avoid | AMD_BITS)
                && heap_dl.is_none_or(|want_dl| dl == want_dl)
        })
    }

    /// The type gpu-allocator 0.28 picks for `loc` (`Allocator::allocate`): the first type in
    /// `bits` with its preferred flags, else the first with its required ones.
    fn allocator_pick(
        mp: &vk::PhysicalDeviceMemoryProperties,
        bits: u32,
        loc: MemoryLocation,
    ) -> Option<u32> {
        use vk::MemoryPropertyFlags as F;
        let (preferred, required) = match loc {
            MemoryLocation::GpuOnly => (F::DEVICE_LOCAL, F::DEVICE_LOCAL),
            MemoryLocation::CpuToGpu => (
                F::HOST_VISIBLE | F::HOST_COHERENT | F::DEVICE_LOCAL,
                F::HOST_VISIBLE | F::HOST_COHERENT,
            ),
            _ => unreachable!("only the weight and staging locations are asked"),
        };
        let first = |flags: F| {
            (0..mp.memory_type_count).find(|&i| {
                bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(flags)
            })
        };
        first(preferred).or_else(|| first(required))
    }

    /// The memory-type bits a device-addressed storage buffer accepts on this device.
    fn buffer_type_bits(sh: &VulkanShared) -> u32 {
        let ci = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        unsafe {
            let b = sh.device.create_buffer(&ci, None).expect("probe buffer");
            let bits = sh.device.get_buffer_memory_requirements(b).memory_type_bits;
            sh.device.destroy_buffer(b, None);
            bits
        }
    }

    /// A dedicated, persistently mapped, device-addressed buffer in memory type `ty`, through the
    /// backend's own mapped path (`alloc_vram_mapped`, as the UMA spill uses it).
    fn mapped(be: &VulkanBackend, bytes: usize, ty: u32) -> Result<VkBuffer> {
        let sh = &be.shared;
        let ci = vk::BufferCreateInfo::default()
            .size(bytes as u64)
            .usage(BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { sh.device.create_buffer(&ci, None) }
            .map_err(|e| err(format!("create_buffer: {e}")))?;
        let req = unsafe { sh.device.get_buffer_memory_requirements(buffer) };
        let made = if req.memory_type_bits & (1 << ty) == 0 {
            Err(err(format!("type {ty} does not accept a storage buffer")))
        } else {
            be.alloc_vram_mapped(buffer, bytes, &req, ty, true, true, false)
        };
        made.inspect_err(|_| unsafe { sh.device.destroy_buffer(buffer, None) })
    }

    // ── host import ───────────────────────────────────────────────────────────────────────────

    /// Host bytes a device buffer may alias.
    ///
    /// # Safety
    ///
    /// `as_ptr()..as_ptr() + len()` must stay mapped, readable and at the same address for as
    /// long as the value lives, wherever the value itself is moved.
    unsafe trait HostBytes {
        fn as_ptr(&self) -> *const u8;
        fn len(&self) -> usize;
    }

    /// A zeroed heap allocation at a chosen alignment (the import's
    /// `minImportedHostPointerAlignment`).
    struct AlignedBytes {
        ptr: NonNull<u8>,
        layout: Layout,
    }

    impl AlignedBytes {
        fn zeroed(len: usize, align: usize) -> Self {
            let layout = Layout::from_size_align(len, align).expect("import layout");
            assert!(len > 0, "an empty import");
            // A non-zero size, checked above.
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
            let ptr = NonNull::new(ptr).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
            Self { ptr, layout }
        }

        fn as_mut_slice(&mut self) -> &mut [u8] {
            // Owned, initialized (zeroed) and `layout.size()` long; `&mut self` makes it unique.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
        }
    }

    impl Drop for AlignedBytes {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }

    // The allocation is owned until drop and never moves.
    unsafe impl HostBytes for AlignedBytes {
        fn as_ptr(&self) -> *const u8 {
            self.ptr.as_ptr()
        }
        fn len(&self) -> usize {
            self.layout.size()
        }
    }

    // A mapping stays at its address until the `Mmap` drops; moving the handle does not move it.
    unsafe impl HostBytes for memmap2::Mmap {
        fn as_ptr(&self) -> *const u8 {
            <[u8]>::as_ptr(self)
        }
        fn len(&self) -> usize {
            <[u8]>::len(self)
        }
    }

    unsafe impl HostBytes for memmap2::MmapMut {
        fn as_ptr(&self) -> *const u8 {
            <[u8]>::as_ptr(self)
        }
        fn len(&self) -> usize {
            <[u8]>::len(self)
        }
    }

    /// Host memory imported as a device buffer. It owns the host bytes, so they cannot be freed
    /// while the device memory aliases them, and it borrows the backend, so it cannot outlive the
    /// device. No access to the host bytes is offered once they are imported, so nothing on the
    /// host writes them while the device reads.
    struct HostImport<'b, H: HostBytes> {
        be: &'b VulkanBackend,
        buf: ManuallyDrop<VkBuffer>,
        host: ManuallyDrop<H>,
        ty: u32,
    }

    impl<H: HostBytes> Drop for HostImport<'_, H> {
        fn drop(&mut self) {
            // A submit's fence covers every earlier submission on the queue, so once an empty
            // one-shot completes nothing recorded before it still reads these pages. If that
            // cannot be shown (a failed wait, a poisoned device) both are leaked: freeing the
            // host bytes under a read in flight would hand the device memory it no longer owns.
            if self.be.one_shot(|_| {}).is_ok() && !self.be.shared.poisoned() {
                // The buffer (the device's alias) goes first, then the bytes it aliased.
                unsafe {
                    ManuallyDrop::drop(&mut self.buf);
                    ManuallyDrop::drop(&mut self.host);
                }
            }
        }
    }

    /// `minImportedHostPointerAlignment`, or `None` when the device did not enable the
    /// extension (a test build enables it wherever the device offers it).
    fn import_alignment(sh: &VulkanShared) -> Option<usize> {
        if !sh.external_memory_host {
            return None;
        }
        let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
        unsafe {
            sh.instance
                .get_physical_device_properties2(sh.physical_device, &mut p2)
        };
        Some(host.min_imported_host_pointer_alignment as usize)
    }

    /// The memory types `host` may be imported into as a device-addressed storage buffer with
    /// `handle`.
    fn import_types<H: HostBytes>(
        be: &VulkanBackend,
        host: &H,
        handle: vk::ExternalMemoryHandleTypeFlags,
    ) -> Result<u32> {
        let sh = &be.shared;
        let ext = ash::ext::external_memory_host::Device::new(sh.instance, &sh.device);
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        unsafe {
            (ext.fp().get_memory_host_pointer_properties_ext)(
                sh.device.handle(),
                handle,
                host.as_ptr().cast(),
                &mut hp,
            )
        }
        .result()
        .map_err(|e| {
            err(format!(
                "vkGetMemoryHostPointerPropertiesEXT({handle:?}): {e}"
            ))
        })?;
        Ok(hp.memory_type_bits & buffer_type_bits(sh))
    }

    /// Import `host` into memory type `ty` with `handle`. On failure the bytes come back with
    /// the reason, so the caller can try another handle type.
    fn import<H: HostBytes>(
        be: &VulkanBackend,
        host: H,
        handle: vk::ExternalMemoryHandleTypeFlags,
        ty: u32,
    ) -> std::result::Result<HostImport<'_, H>, (H, String)> {
        let sh = &be.shared;
        let Some(align) = import_alignment(sh) else {
            return Err((host, "VK_EXT_external_memory_host is not enabled".into()));
        };
        let (ptr, len) = (host.as_ptr(), host.len());
        if len == 0 || !(ptr as usize).is_multiple_of(align) || !len.is_multiple_of(align) {
            return Err((
                host,
                format!("{ptr:?} + {len} is not aligned to the import's {align} bytes"),
            ));
        }
        let mut ext_ci = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
        let ci = vk::BufferCreateInfo::default()
            .size(len as u64)
            .usage(BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_ci);
        let buffer = match unsafe { sh.device.create_buffer(&ci, None) } {
            Ok(b) => b,
            Err(e) => return Err((host, format!("create_buffer: {e}"))),
        };
        let req = unsafe { sh.device.get_buffer_memory_requirements(buffer) };
        let fail = |host: H, why: String| {
            unsafe { sh.device.destroy_buffer(buffer, None) };
            (host, why)
        };
        if req.memory_type_bits & (1 << ty) == 0 || req.size > len as u64 {
            return Err(fail(
                host,
                format!("type {ty} or {} bytes refused", req.size),
            ));
        }
        // The pointer is only read by the device: every kernel the probe runs binds or addresses
        // it read-only.
        let mut imp = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle)
            .host_pointer(ptr.cast_mut().cast());
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(len as u64)
            .memory_type_index(ty)
            .push_next(&mut imp)
            .push_next(&mut flags);
        let memory = match unsafe { sh.device.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(e) => {
                return Err(fail(
                    host,
                    format!("allocate_memory(import, type {ty}): {e}"),
                ))
            }
        };
        if let Err(e) = unsafe { sh.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe { sh.device.free_memory(memory, None) };
            return Err(fail(host, format!("bind_buffer_memory: {e}")));
        }
        let addr = unsafe {
            sh.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        // `Backing::External` frees the memory without unmapping it (it was never mapped) and
        // destroys the buffer: exactly the import's teardown.
        let buf = VkBuffer {
            shared: Arc::clone(&be.shared),
            buffer,
            backing: Backing::External { memory },
            size: len,
            mem_size: len as u64,
            location: MemoryLocation::GpuOnly,
            sub_offset: 0,
            own_addr: Some(addr),
            act_bytes: 0,
        };
        Ok(HostImport {
            be,
            buf: ManuallyDrop::new(buf),
            host: ManuallyDrop::new(host),
            ty,
        })
    }

    /// Whether a device read of all `len` bytes of `file`, mapped read-only and imported into
    /// type `ty` with `handle`, completes. A driver can accept the import and still lose the
    /// device at the next submit, whether or not that submit reads it, and a lost device ends
    /// the probe, so the trial runs on a throwaway backend of its own: `Err` says which step of
    /// the trial failed. An import the trial backend refuses passes, since the probe's own
    /// attempt is refused the same way and records why.
    fn read_only_import_reads(
        file: &std::fs::File,
        len: usize,
        handle: vk::ExternalMemoryHandleTypeFlags,
        ty: u32,
    ) -> std::result::Result<(), String> {
        // A lost device leaves the disk pipeline cache marked as seeded by a run that died, and
        // the next run then discards the whole cache, so the trial never opens it.
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.vulkan.pipeline_cache_disk = false;
        let trial = VulkanBackend::new_with(Arc::new(cfg))
            .map_err(|e| format!("the trial backend: {e}"))?;
        let map = unsafe { memmap2::MmapOptions::new().len(len).map(file) }
            .map_err(|e| format!("map: {e}"))?;
        let Ok(imp) = import(&trial, map, handle, ty) else {
            return Ok(());
        };
        // Every error past the import comes from the throwaway backend, not the probe's own.
        let failed = |step: &str, e: infr_core::error::Error| {
            format!("imported on a throwaway backend, then its {step} failed: {e}")
        };
        // The whole mapping is read, so a driver that pins pages only as they are touched
        // still meets every one of them here.
        let groups = 64;
        let out = trial
            .alloc(groups * 256 * 16, BufferUsage::Activations)
            .map_err(|e| failed("output allocation", e))?;
        let rec = trial.recorder().map_err(|e| failed("recorder", e))?;
        rec.bw_check_at(&*imp.buf, out.as_ref(), len / 16, groups);
        rec.finish().map_err(|e| failed("read", e))
    }

    // ── the bytes ─────────────────────────────────────────────────────────────────────────────

    /// `bytes` of pseudo-random words, with every Q4_K block's two f16 scales and every Q6_K
    /// block's f16 scale set to small finite values, so any block-aligned slice is a valid weight
    /// of either format. Where the two formats' scale bytes overlap the value is still a small
    /// finite f16.
    fn content(bytes: usize) -> Vec<u32> {
        let mut words = vec![0u32; bytes / 4];
        words.par_iter_mut().enumerate().for_each(|(i, w)| {
            let mut z = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *w = (z ^ (z >> 31)) as u32;
        });
        let b: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
        for blk in b.chunks_exact_mut(infr_gguf::block_layout(DType::Q4K).1) {
            blk[0..4].copy_from_slice(&[0x00, 0x1C, 0x00, 0x1C]);
        }
        for blk in b.chunks_exact_mut(infr_gguf::block_layout(DType::Q6K).1) {
            blk[208..210].copy_from_slice(&[0x00, 0x1C]);
        }
        words
    }

    /// What `bw_check.comp` leaves per thread over the first `n_vec4` words of `words` at
    /// `groups` workgroups of 256.
    fn checksum(words: &[u32], n_vec4: usize, groups: usize) -> Vec<[u32; 4]> {
        let threads = groups * 256;
        let mut out = vec![[0u32; 4]; threads];
        for (i, v) in words[..n_vec4 * 4].as_chunks::<4>().0.iter().enumerate() {
            for (o, w) in out[i % threads].iter_mut().zip(v) {
                *o ^= w.wrapping_add(i as u32);
            }
        }
        out
    }

    /// The upload blocks for `bytes`: [`LAYER_BLOCKS`] repeated, the last one cut to fit.
    fn blocks(bytes: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut off = 0;
        for &n in LAYER_BLOCKS.iter().cycle() {
            if off == bytes {
                break;
            }
            let n = n.min(bytes - off);
            out.push((off, n));
            off += n;
        }
        out
    }

    // ── arms ──────────────────────────────────────────────────────────────────────────────────

    enum Store<'b> {
        /// A `Weights` buffer and, when the ring is not the backend's own, the memory type its
        /// slots are placed in.
        Staged(Box<dyn Buffer>, Option<u32>),
        Mapped(VkBuffer),
        ImportAnon(HostImport<'b, AlignedBytes>),
        ImportFileRo(HostImport<'b, memmap2::Mmap>),
        ImportFileCow(HostImport<'b, memmap2::MmapMut>),
    }

    impl Store<'_> {
        fn buf(&self) -> &dyn Buffer {
            match self {
                Store::Staged(b, _) => b.as_ref(),
                Store::Mapped(b) => b,
                Store::ImportAnon(i) => &*i.buf,
                Store::ImportFileRo(i) => &*i.buf,
                Store::ImportFileCow(i) => &*i.buf,
            }
        }
    }

    struct Arm<'b> {
        name: String,
        mem: String,
        store: Store<'b>,
        bytes: usize,
        /// Seconds per fill of `bytes` (the first is the arm's creation).
        fill: Vec<f64>,
        /// What a fill broke down into, when it has parts worth naming.
        fill_note: String,
        scan_gbs: Vec<f64>,
        scan_bad: usize,
        gemv_us: Vec<Vec<f64>>,
        gemv_ok: Vec<String>,
    }

    impl<'b> Arm<'b> {
        fn new(name: impl Into<String>, mem: String, store: Store<'b>, bytes: usize) -> Self {
            Arm {
                name: name.into(),
                mem,
                store,
                bytes,
                fill: Vec::new(),
                fill_note: String::new(),
                scan_gbs: Vec::new(),
                scan_bad: 0,
                gemv_us: Vec::new(),
                gemv_ok: Vec::new(),
            }
        }

        /// Write `src` into the arm again, timed. `None` for an import, whose bytes are written
        /// once, before the import.
        fn refill(&self, be: &VulkanBackend, src: &[u8]) -> Option<f64> {
            let t = Instant::now();
            match &self.store {
                Store::Staged(b, ring) => staged_fill(be, b.as_ref(), *ring, src),
                Store::Mapped(b) => {
                    let ptr = b.mapped_ptr().expect("a mapped arm");
                    for (off, n) in blocks(src.len()) {
                        copy_to_mapped(&src[off..off + n], unsafe { ptr.add(off) });
                    }
                }
                _ => return None,
            }
            Some(t.elapsed().as_secs_f64())
        }
    }

    /// Fill `dst` from `src` the way a model load does: inside a weight-load scope, block by
    /// block through the staging ring, drained when the scope ends. With `ring_ty` the ring's
    /// slots are placed in that memory type instead of where the backend puts them.
    fn staged_fill(be: &VulkanBackend, dst: &dyn Buffer, ring_ty: Option<u32>, src: &[u8]) {
        let scope = be.weight_progress_scope(Some(src.len() as u64));
        if let Some(ty) = ring_ty {
            let ring = be
                .staging_ring_with(|| mapped(be, RING_SLOT_BYTES, ty))
                .expect("system-memory staging ring");
            let mut slot = be.shared.staging_ring.lock().unwrap();
            assert!(
                slot.is_none(),
                "a staging ring outlived its weight-load scope"
            );
            *slot = Some(ring);
        }
        let vk_dst = as_vk_buf(dst).unwrap();
        for (off, n) in blocks(src.len()) {
            be.upload_staged_ring(
                vk_dst.buffer,
                (vk_dst.sub_offset + off) as u64,
                &src[off..off + n],
            )
            .expect("staged upload");
        }
        drop(scope);
    }

    /// The flags of the memory a `Weights` buffer landed in.
    fn weights_flags(b: &dyn Buffer) -> Option<vk::MemoryPropertyFlags> {
        match &as_vk_buf(b).ok()?.backing {
            Backing::BdaSub(block) => match &block.buf.backing {
                Backing::Pooled(a) => Some(a.memory_properties()),
                _ => None,
            },
            _ => None,
        }
    }

    /// The median, and the spread (max - min) over the median.
    fn stats(v: &[f64]) -> (f64, f64) {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        let med = s[s.len() / 2];
        (med, (s[s.len() - 1] - s[0]) / med)
    }

    /// Removes the file arm's file and its directory, by name, when dropped.
    struct ScratchFile {
        dir: std::path::PathBuf,
        file: std::path::PathBuf,
        made_dir: bool,
    }

    impl Drop for ScratchFile {
        fn drop(&mut self) {
            if let Err(e) = std::fs::remove_file(&self.file) {
                eprintln!("note: could not remove {}: {e}", self.file.display());
            }
            if self.made_dir {
                if let Err(e) = std::fs::remove_dir(&self.dir) {
                    eprintln!("note: could not remove {}: {e}", self.dir.display());
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan GPU (memory placement probe)"]
    fn uma_placement_probe() {
        let largest_slice = SHAPES
            .iter()
            .map(|&(_, in_f, out_f, dt)| in_f * out_f / 256 * infr_gguf::block_layout(dt).1)
            .max()
            .unwrap();
        assert!(
            MIN_ARM >= largest_slice && MIN_ARM >= (ROUND_TRIPS - 1) * MIB + ROUND_TRIP,
            "MIN_ARM ({MIN_ARM}) must cover the largest GEMV slice ({largest_slice}) and the last              round trip's window"
        );
        let cfg = infr_testkit::env_device_config();
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
        else {
            return;
        };
        let caps = be.capabilities();
        let sh = Arc::clone(&be.shared);
        let mp = unsafe {
            sh.instance
                .get_physical_device_memory_properties(sh.physical_device)
        };
        println!(
            "device: {} ({}), driver {:?}",
            caps.name,
            if caps.integrated {
                "integrated"
            } else {
                "discrete"
            },
            sh.driver_id
        );
        for (h, heap) in mp.memory_heaps[..mp.memory_heap_count as usize]
            .iter()
            .enumerate()
        {
            println!(
                "  heap {h}: {:.2} GiB {:?}",
                heap.size as f64 / (1u64 << 30) as f64,
                heap.flags
            );
        }
        for t in 0..mp.memory_type_count {
            println!("  {}", describe(&mp, t));
        }

        let bits = buffer_type_bits(&sh);
        use vk::MemoryPropertyFlags as F;
        let dl_mapped = find_type(
            &mp,
            bits,
            F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
            F::empty(),
            Some(true),
        );
        let host_uncached = find_type(
            &mp,
            bits,
            F::HOST_VISIBLE | F::HOST_COHERENT,
            F::DEVICE_LOCAL | F::HOST_CACHED,
            Some(false),
        );
        let host_cached = find_type(
            &mp,
            bits,
            F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
            F::DEVICE_LOCAL,
            Some(false),
        );
        let weights_ty = allocator_pick(&mp, bits, MemoryLocation::GpuOnly);
        let ring_ty = allocator_pick(&mp, bits, MemoryLocation::CpuToGpu);
        // Resizable BAR: the device-local, host-visible type sits on a heap as large as the
        // largest device-local heap, so the CPU can write all of VRAM; without it that type's
        // heap is a window of about 256 MiB.
        let dl_heap_max = (0..mp.memory_heap_count as usize)
            .map(|h| mp.memory_heaps[h])
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        let window = dl_mapped
            .map(|t| mp.memory_heaps[mp.memory_types[t as usize].heap_index as usize].size);
        println!(
            "device-local host-visible: {} -> {}",
            dl_mapped.map_or("none".into(), |t| describe(&mp, t)),
            match window {
                Some(w) if w >= dl_heap_max => "the whole device-local heap (Resizable BAR)",
                Some(_) => "a window smaller than the device-local heap (no Resizable BAR)",
                None => "no CPU-writable device memory",
            }
        );
        println!(
            "gpu-allocator picks: GpuOnly (weights) -> {}; CpuToGpu (staging ring) -> {}",
            weights_ty.map_or("none".into(), |t| describe(&mp, t)),
            ring_ty.map_or("none".into(), |t| describe(&mp, t)),
        );
        let align = import_alignment(&sh);
        println!("VK_EXT_external_memory_host: {align:?} (minImportedHostPointerAlignment)");

        // Two arms hold `bytes` of the device-local heap at once beside the staging ring, three
        // where Resizable BAR puts the direct arm there too, so a discrete card's default is
        // capped at a quarter of the free device-local memory; a small card would otherwise
        // refuse the second arm.
        let room_mib = (be.vram().available / 4) as usize / MIB;
        let bytes = positive_count("INFR_UMA_PROBE_MIB", std::env::var("INFR_UMA_PROBE_MIB"))
            .unwrap_or(if caps.integrated {
                512
            } else {
                1024.min(room_mib)
            })
            * MIB;
        assert!(
            bytes >= MIN_ARM,
            "an arm needs at least {} MiB (got {}: INFR_UMA_PROBE_MIB, or a quarter of the \
             free device-local memory when it is unset)",
            MIN_ARM / MIB,
            bytes / MIB
        );
        let rounds = positive_count(
            "INFR_UMA_PROBE_ROUNDS",
            std::env::var("INFR_UMA_PROBE_ROUNDS"),
        )
        .unwrap_or(5);
        let words = content(bytes);
        let src: &[u8] = bytemuck::cast_slice(&words);
        println!(
            "{} MiB per arm, {rounds} timed rounds after one warm-up round",
            bytes / MIB
        );

        // Declared before the arms, so on a panic the file arm's mapping is released before its
        // file is removed.
        let mut scratch = None;
        let mut arms: Vec<Arm> = Vec::new();
        let mut skipped: Vec<String> = Vec::new();

        // staged: today's load path.
        let w = be.alloc_uninit(bytes, BufferUsage::Weights).unwrap();
        let mem = format!(
            "weights {} (allocation {:?}); ring {}",
            weights_ty.map_or("?".into(), |t| describe(&mp, t)),
            weights_flags(w.as_ref()),
            ring_ty.map_or("?".into(), |t| describe(&mp, t)),
        );
        arms.push(Arm::new(
            "device_local/staged_today",
            mem,
            Store::Staged(w, None),
            bytes,
        ));
        // staged_sysram: the same, with the ring in system memory.
        match host_uncached.or(host_cached) {
            Some(ty) => {
                let w = be.alloc_uninit(bytes, BufferUsage::Weights).unwrap();
                let mem = format!("weights as staged; ring {}", describe(&mp, ty));
                arms.push(Arm::new(
                    "device_local/staged",
                    mem,
                    Store::Staged(w, Some(ty)),
                    bytes,
                ));
            }
            None => skipped.push("device_local/staged: no host-visible system-memory type".into()),
        }
        // mapped_dl: capped by its heap, leaving the driver a quarter of it, and room for the
        // staging ring the staged arm opens beside it when the ring lands on the same heap.
        match dl_mapped {
            Some(ty) => {
                let heap_ix = mp.memory_types[ty as usize].heap_index;
                let heap = mp.memory_heaps[heap_ix as usize].size as usize;
                let ring = ring_ty
                    .filter(|&r| mp.memory_types[r as usize].heap_index == heap_ix)
                    .map_or(0, |_| RING_SLOTS * RING_SLOT_BYTES);
                let n = bytes.min((heap / 4 * 3).saturating_sub(ring) / MIB * MIB);
                let made = if n < MIN_ARM {
                    Err(err(format!(
                        "{} MiB fit its heap beside the ring, under the {} MiB an arm needs",
                        n / MIB,
                        MIN_ARM / MIB
                    )))
                } else {
                    mapped(&be, n, ty)
                };
                match made {
                    Ok(b) => {
                        let mut mem = describe(&mp, ty);
                        if n < bytes {
                            mem += &format!(", capped at {} MiB by its heap", n / MIB);
                        }
                        arms.push(Arm::new("device_local/direct", mem, Store::Mapped(b), n));
                    }
                    Err(e) => skipped.push(format!("device_local/direct: {e}")),
                }
            }
            None => skipped.push("device_local/direct: no device-local host-visible type".into()),
        }
        for (name, ty) in [
            ("system/uncached", host_uncached),
            ("system/cached", host_cached),
        ] {
            match ty.map(|t| (t, mapped(&be, bytes, t))) {
                Some((t, Ok(b))) => {
                    arms.push(Arm::new(name, describe(&mp, t), Store::Mapped(b), bytes))
                }
                Some((_, Err(e))) => skipped.push(format!("{name}: {e}")),
                None => skipped.push(format!("{name}: no such memory type")),
            }
        }
        // Fill every non-import arm once: its creation's fill.
        for arm in arms.iter_mut() {
            let t = arm.refill(&be, &src[..arm.bytes]).unwrap();
            arm.fill.push(t);
        }

        // import_anon: one arm per memory type the host pointer may be imported into.
        let host_alloc = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let foreign = vk::ExternalMemoryHandleTypeFlags::HOST_MAPPED_FOREIGN_MEMORY_EXT;
        if let Some(align) = align {
            let probe = AlignedBytes::zeroed(align, align);
            match import_types(&be, &probe, host_alloc) {
                Ok(types) => {
                    println!("import_anon: importable types {types:#b}");
                    for ty in (0..mp.memory_type_count).filter(|t| types & (1 << t) != 0) {
                        if mp.memory_types[ty as usize]
                            .property_flags
                            .intersects(AMD_BITS)
                        {
                            skipped.push(format!("import_anon type {ty}: AMD-only type"));
                            continue;
                        }
                        let t = Instant::now();
                        let mut host = AlignedBytes::zeroed(bytes, align);
                        host.as_mut_slice().copy_from_slice(src);
                        let fill = t.elapsed().as_secs_f64();
                        let t = Instant::now();
                        match import(&be, host, host_alloc, ty) {
                            Ok(i) => {
                                let imp = t.elapsed().as_secs_f64();
                                let mut arm = Arm::new(
                                    format!("system/import_anon_t{ty}"),
                                    describe(&mp, i.ty),
                                    Store::ImportAnon(i),
                                    bytes,
                                );
                                arm.fill.push(fill + imp);
                                arm.fill_note = format!(
                                    "alloc+memcpy {:.0} ms, import {:.1} ms",
                                    fill * 1e3,
                                    imp * 1e3
                                );
                                arms.push(arm);
                            }
                            Err((_, e)) => skipped.push(format!("import_anon type {ty}: {e}")),
                        }
                    }
                }
                Err(e) => skipped.push(format!("import_anon: {e}")),
            }
        } else {
            skipped.push("import_*: VK_EXT_external_memory_host not offered".into());
        }

        // import_file: the bytes in a file, mapped, imported without a copy.
        if let Some(align) = align {
            let (dir, made_dir) = match std::env::var_os("INFR_UMA_PROBE_DIR") {
                Some(d) => (std::path::PathBuf::from(d), false),
                None => {
                    let home = std::env::var_os("USERPROFILE")
                        .or_else(|| std::env::var_os("HOME"))
                        .expect("a home directory");
                    let d = std::path::Path::new(&home)
                        .join(".cache")
                        .join(format!("infr-uma-probe-{}", std::process::id()));
                    std::fs::create_dir_all(&d).expect("scratch directory");
                    (d, true)
                }
            };
            let file = dir.join("weights.bin");
            std::fs::write(&file, src).expect("write the file arm's bytes");
            let guard = ScratchFile {
                dir,
                file: file.clone(),
                made_dir,
            };
            let len = bytes / align * align;
            let f = std::fs::File::open(&file).expect("open the file arm's bytes");
            let ro = unsafe { memmap2::MmapOptions::new().len(len).map(&f) }.expect("map");
            let mut why = Vec::new();
            let mut done = false;
            for (hname, handle) in [("host_allocation", host_alloc), ("foreign", foreign)] {
                let types = match import_types(&be, &ro, handle) {
                    Ok(t) => t,
                    Err(e) => {
                        why.push(format!("read-only map, {hname}: {e}"));
                        continue;
                    }
                };
                let Some(ty) = (0..mp.memory_type_count).find(|&t| {
                    types & (1 << t) != 0
                        && !mp.memory_types[t as usize]
                            .property_flags
                            .intersects(AMD_BITS)
                }) else {
                    why.push(format!(
                        "read-only map, {hname}: no importable type in {types:#b}"
                    ));
                    continue;
                };
                if let Err(e) = read_only_import_reads(&f, len, handle, ty) {
                    why.push(format!("read-only map, {hname}: {e}"));
                    continue;
                }
                let t = Instant::now();
                let fresh = unsafe { memmap2::MmapOptions::new().len(len).map(&f) }.expect("map");
                match import(&be, fresh, handle, ty) {
                    Ok(i) => {
                        let imp = t.elapsed().as_secs_f64();
                        let mut arm = Arm::new(
                            "system/import_file",
                            format!("{} (read-only map, {hname})", describe(&mp, ty)),
                            Store::ImportFileRo(i),
                            len,
                        );
                        arm.fill.push(imp);
                        arm.fill_note = format!("map+import {:.1} ms, no copy", imp * 1e3);
                        arms.push(arm);
                        done = true;
                        break;
                    }
                    Err((_, e)) => why.push(format!("read-only map, {hname}: {e}")),
                }
            }
            if !done {
                // A copy-on-write private mapping: writable pages the driver may pin, still
                // backed by the file until written.
                let t = Instant::now();
                let cow =
                    unsafe { memmap2::MmapOptions::new().len(len).map_copy(&f) }.expect("map_copy");
                let types = import_types(&be, &cow, host_alloc);
                let ty = types.as_ref().ok().and_then(|&types| {
                    (0..mp.memory_type_count).find(|&t| {
                        types & (1 << t) != 0
                            && !mp.memory_types[t as usize]
                                .property_flags
                                .intersects(AMD_BITS)
                    })
                });
                match (types, ty) {
                    (Ok(_), Some(ty)) => match import(&be, cow, host_alloc, ty) {
                        Ok(i) => {
                            let imp = t.elapsed().as_secs_f64();
                            let mut arm = Arm::new(
                                "system/import_file",
                                format!("{} (copy-on-write map)", describe(&mp, ty)),
                                Store::ImportFileCow(i),
                                len,
                            );
                            arm.fill.push(imp);
                            arm.fill_note = format!("map+import {:.1} ms, no copy", imp * 1e3);
                            arms.push(arm);
                            done = true;
                        }
                        Err((_, e)) => why.push(format!("copy-on-write map: {e}")),
                    },
                    (Ok(types), None) => why.push(format!(
                        "copy-on-write map: no importable type in {types:#b}"
                    )),
                    (Err(e), _) => why.push(format!("copy-on-write map: {e}")),
                }
            }
            if !done {
                skipped.push(format!("import_file: {}", why.join("; ")));
            } else if !why.is_empty() {
                println!("import_file: earlier attempts failed: {}", why.join("; "));
            }
            scratch = Some(guard);
        }

        for s in &skipped {
            println!("skipped {s}");
        }
        for a in &arms {
            println!("arm {:<16} {} MiB  {}", a.name, a.bytes / MIB, a.mem);
        }

        // The checksum read's workgroup count: the fastest on the first arm.
        let out = be
            .alloc(
                SCAN_GROUPS[SCAN_GROUPS.len() - 1] * 256 * 16,
                BufferUsage::Activations,
            )
            .unwrap();
        // Every submit reads at least `bytes`: a smaller arm is read several times over, so the
        // submit's fixed cost weighs the same on every arm.
        let scan = |arm: &Arm, groups: usize| -> (f64, Vec<[u32; 4]>) {
            let n_vec4 = arm.bytes / 16;
            let passes = bytes.div_ceil(arm.bytes);
            let t = Instant::now();
            let rec = be.recorder().unwrap();
            for _ in 0..passes {
                rec.bw_check_at(arm.store.buf(), out.as_ref(), n_vec4, groups);
            }
            rec.finish().unwrap();
            let secs = t.elapsed().as_secs_f64();
            let mut got = vec![[0u32; 4]; groups * 256];
            be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            ((passes * arm.bytes) as f64 / secs / 1e9, got)
        };
        let mut best = (0.0, SCAN_GROUPS[0]);
        for g in SCAN_GROUPS {
            scan(&arms[0], g);
            let (gbs, _) = scan(&arms[0], g);
            println!("  first arm: checksum read at {g} workgroups: {gbs:.1} GB/s");
            if gbs > best.0 {
                best = (gbs, g);
            }
        }
        let groups = best.1;
        // The float read (`bw_scan.comp`) on the same arm, to show the checksum is not what
        // limits the read.
        {
            let rec = be.recorder().unwrap();
            rec.bw_scan_at(arms[0].store.buf(), out.as_ref(), bytes / 16, groups);
            rec.finish().unwrap();
            let t = Instant::now();
            let rec = be.recorder().unwrap();
            rec.bw_scan_at(arms[0].store.buf(), out.as_ref(), bytes / 16, groups);
            rec.finish().unwrap();
            println!(
                "  first arm: float read (bw_scan) at {groups} workgroups: {:.1} GB/s",
                bytes as f64 / t.elapsed().as_secs_f64() / 1e9
            );
        }
        let mut expected: std::collections::HashMap<usize, Vec<[u32; 4]>> = Default::default();
        for a in &arms {
            expected
                .entry(a.bytes)
                .or_insert_with(|| checksum(&words, a.bytes / 16, groups));
        }

        // The decode GEMV, rotated through every slice of the arm.
        let xs: Vec<f32> = (0..12288)
            .map(|i| ((i % 61) as f32 - 30.0) * 0.01)
            .collect();
        let x = be.alloc(xs.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
        let y = be.alloc(12288 * 4, BufferUsage::Activations).unwrap();
        // The int8 path's quantized activation and its per-32-block scales.
        let q8 = [12288, 12288 / 32 * 2, 12288 / 32 * 2]
            .map(|n| be.alloc(n, BufferUsage::Activations).unwrap());
        // Every GEMV a decode takes on these shapes: the f32 dequant GEMV
        // (`linear_native_routed_at`, the routing a resident weight takes) and, on a device with
        // the int8 dot, `quant_q8` + `linear_mmv_mrow_at` at rows=1, which a model's decode takes
        // there.
        let kerns: Vec<(usize, bool)> = (0..SHAPES.len())
            .map(|s| (s, false))
            .chain((0..SHAPES.len()).filter(|_| caps.i8_dot).map(|s| (s, true)))
            .collect();
        let label = |k: usize| {
            let (s, int8) = kerns[k];
            format!("{} {}", SHAPES[s].0, if int8 { "int8" } else { "f32" })
        };
        let wbytes = |k: usize| {
            let (_, in_f, out_f, dt) = SHAPES[kerns[k].0];
            in_f * out_f / 256 * infr_gguf::block_layout(dt).1
        };
        // The activation's quantization, once per submit on the int8 path.
        let prologue = |rec: &crate::Recorder<'_>, k: usize| {
            let (s, int8) = kerns[k];
            if int8 {
                let [qa, dact, sact] = q8.each_ref().map(|q| q.as_ref());
                rec.quant_q8(x.as_ref(), qa, dact, sact, 1, SHAPES[s].1);
            }
        };
        let record = |rec: &crate::Recorder<'_>, k: usize, addr: u64| {
            let (s, int8) = kerns[k];
            let (_, in_f, out_f, dt) = SHAPES[s];
            if int8 {
                let [qa, dact, sact] = q8.each_ref().map(|q| q.as_ref());
                rec.linear_mmv_mrow_at(
                    dt,
                    addr,
                    0,
                    qa,
                    dact,
                    sact,
                    None,
                    y.as_ref(),
                    1,
                    in_f,
                    out_f,
                );
            } else {
                rec.linear_native_routed_at(dt, addr, 0, x.as_ref(), y.as_ref(), 1, in_f, out_f);
            }
        };
        let gemv_once = |arm: &Arm, k: usize, slice: usize| -> Vec<f32> {
            let out_f = SHAPES[kerns[k].0].2;
            let addr = arm.store.buf().device_addr().unwrap() + (slice * wbytes(k)) as u64;
            be.upload(y.as_ref(), bytemuck::cast_slice(&vec![f32::NAN; out_f]))
                .unwrap();
            let rec = be.recorder().unwrap();
            prologue(&rec, k);
            record(&rec, k, addr);
            rec.finish().unwrap();
            let mut o = vec![0f32; out_f];
            be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut o))
                .unwrap();
            o
        };
        let gemv_time = |arm: &Arm, k: usize| -> f64 {
            let base = arm.store.buf().device_addr().unwrap();
            let slices = arm.bytes / wbytes(k);
            // As many GEMVs per submit on every arm, cycling through a smaller arm's slices.
            let reps = (bytes / wbytes(k)).max(slices);
            let t = Instant::now();
            let rec = be.recorder().unwrap();
            prologue(&rec, k);
            for r in 0..reps {
                record(&rec, k, base + ((r % slices) * wbytes(k)) as u64);
            }
            rec.finish().unwrap();
            t.elapsed().as_secs_f64() * 1e6 / reps as f64
        };

        // GEMV integrity, once per arm: the first and last slice against the first arm's.
        for k in 0..kerns.len() {
            let before = be.built_kernel_names();
            gemv_once(&arms[0], k, 0);
            let built: Vec<_> = be
                .built_kernel_names()
                .into_iter()
                .filter(|n| !before.contains(n))
                .collect();
            if built.is_empty() {
                println!("  {}: kernels an earlier shape built", label(k));
            } else {
                println!("  {}: kernels {built:?}", label(k));
            }
        }
        for ai in 0..arms.len() {
            arms[ai].gemv_us = vec![Vec::new(); kerns.len()];
            arms[ai].gemv_ok = vec![String::new(); kerns.len()];
            for k in 0..kerns.len() {
                let last = arms[ai].bytes / wbytes(k) - 1;
                let mut verdict = if ai == 0 {
                    "the reference (its reads are checked by the checksum)".to_string()
                } else {
                    "bit-identical".to_string()
                };
                for slice in [0, last] {
                    let want = gemv_once(&arms[0], k, slice);
                    let got = gemv_once(&arms[ai], k, slice);
                    let nonfinite = got.iter().filter(|v| !v.is_finite()).count();
                    let diff = want
                        .iter()
                        .zip(&got)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    if nonfinite > 0 || diff > 0 {
                        verdict = format!(
                            "MISMATCH slice {slice}: {diff} outputs differ, {nonfinite} not finite"
                        );
                        break;
                    }
                }
                arms[ai].gemv_ok[k] = verdict;
            }
        }

        // Interleaved rounds; round 0 warms up and is not recorded.
        for round in 0..=rounds {
            let n = arms.len();
            for k in 0..n {
                let ai = (k + round) % n;
                if round > 0 {
                    if let Some(t) = arms[ai].refill(&be, &src[..arms[ai].bytes]) {
                        arms[ai].fill.push(t);
                    }
                }
                let (gbs, got) = scan(&arms[ai], groups);
                let bad = got != expected[&arms[ai].bytes];
                if bad {
                    let first = got
                        .iter()
                        .zip(&expected[&arms[ai].bytes])
                        .position(|(a, b)| a != b);
                    println!(
                        "  round {round} {}: checksum MISMATCH (first differing thread {first:?})",
                        arms[ai].name
                    );
                }
                let us: Vec<f64> = (0..kerns.len()).map(|k| gemv_time(&arms[ai], k)).collect();
                if round > 0 {
                    let arm = &mut arms[ai];
                    arm.scan_gbs.push(gbs);
                    arm.scan_bad += usize::from(bad);
                    for (k, u) in us.into_iter().enumerate() {
                        arm.gemv_us[k].push(u);
                    }
                }
            }
        }

        // B-IGPU-STAGED-UPLOAD-CORRUPT's reproduction: one buffer, uploaded through the one-shot
        // `Backend::upload` path (its own dedicated `CpuToGpu` staging, outside a weight-load
        // scope) and downloaded again, with different bytes each time. Reported, not asserted:
        // it is a known defect of today's path, which none of the arms above replaces yet.
        let rt = be.alloc(ROUND_TRIP, BufferUsage::Activations).unwrap();
        let mut back = vec![0u8; ROUND_TRIP];
        let rt_bad = (0..ROUND_TRIPS)
            .filter(|&i| {
                let s = &src[i * MIB..i * MIB + ROUND_TRIP];
                be.upload(rt.as_ref(), s).unwrap();
                be.download(rt.as_ref(), &mut back).unwrap();
                back != s
            })
            .count();
        println!(
            "one-shot upload round trip ({} MiB): {rt_bad} of {ROUND_TRIPS} came back wrong",
            ROUND_TRIP / MIB
        );

        println!("\nresults (median over {rounds} rounds, spread = (max - min) / median):");
        for a in &arms {
            let fills: Vec<f64> = a.fill.iter().map(|t| a.bytes as f64 / t / 1e9).collect();
            let (fill, fill_sp) = stats(&fills);
            let (scan_med, scan_sp) = stats(&a.scan_gbs);
            println!(
                "{:<16} fill {:6.2} GB/s ({} fills, spread {:.0}%){}  read {:6.1} GB/s (spread {:.0}%), checksum {}",
                a.name,
                fill,
                fills.len(),
                fill_sp * 100.0,
                if a.fill_note.is_empty() {
                    String::new()
                } else {
                    format!(" [{}]", a.fill_note)
                },
                scan_med,
                scan_sp * 100.0,
                if a.scan_bad == 0 {
                    format!("ok {}/{}", a.scan_gbs.len(), a.scan_gbs.len())
                } else {
                    format!("BAD {}/{}", a.scan_bad, a.scan_gbs.len())
                },
            );
            for k in 0..kerns.len() {
                let (us, sp) = stats(&a.gemv_us[k]);
                println!(
                    "    {:<27} {:8.1} us {:6.1} GB/s (spread {:.0}%, {} slices) {}",
                    label(k),
                    us,
                    wbytes(k) as f64 / us / 1e3,
                    sp * 100.0,
                    a.bytes / wbytes(k),
                    a.gemv_ok[k]
                );
            }
        }
        let corrupt: Vec<String> = arms
            .iter()
            .filter(|a| a.scan_bad > 0 || a.gemv_ok.iter().any(|v| v.starts_with("MISMATCH")))
            .map(|a| a.name.clone())
            .collect();
        drop(arms);
        drop(scratch);
        assert!(
            corrupt.is_empty(),
            "the device read bytes other than those written in: {corrupt:?}"
        );
    }
}
