//! Host memory imported as a device buffer through `VK_EXT_external_memory_host`.

use super::{AMD_BITS, buffer_type_bits};
use crate::uma_probe::max_buffer_size;
use crate::{BUFFER_USAGE, Backing, VkBuffer, VulkanBackend, VulkanShared, be as err};
use ash::vk;
use heapr_vulkan::Location;
use infr_core::backend::{Backend, BufferUsage};
use std::alloc::Layout;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Host bytes a device buffer may alias.
///
/// # Safety
///
/// `as_ptr()..as_ptr() + len()` must stay mapped, readable and at the same address for as
/// long as the value lives, wherever the value itself is moved.
pub(super) unsafe trait HostBytes {
    fn as_ptr(&self) -> *const u8;
    fn len(&self) -> usize;
}

/// A zeroed heap allocation at a chosen alignment (the import's
/// `minImportedHostPointerAlignment`).
pub(super) struct AlignedBytes {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl AlignedBytes {
    pub(super) fn zeroed(len: usize, align: usize) -> Self {
        let layout = Layout::from_size_align(len, align).expect("import layout");
        assert!(len > 0, "an empty import");
        // SAFETY: a non-zero size, checked above.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(ptr).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        Self { ptr, layout }
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: owned, initialized (zeroed) and `layout.size()` long; `&mut self` makes it
        // unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }
}

impl Drop for AlignedBytes {
    fn drop(&mut self) {
        // SAFETY: `zeroed` allocated `ptr` with this `layout`, and only this drop frees it.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

// SAFETY: the allocation is owned until drop and never moves.
unsafe impl HostBytes for AlignedBytes {
    fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }
    fn len(&self) -> usize {
        self.layout.size()
    }
}

// SAFETY: a mapping stays at its address until the `Mmap` drops; moving the handle does not
// move it. That the file under it stays readable is what whoever mapped it vouched for.
unsafe impl HostBytes for memmap2::Mmap {
    fn as_ptr(&self) -> *const u8 {
        <[u8]>::as_ptr(self)
    }
    fn len(&self) -> usize {
        <[u8]>::len(self)
    }
}

// SAFETY: as for `Mmap`, above.
unsafe impl HostBytes for memmap2::MmapMut {
    fn as_ptr(&self) -> *const u8 {
        <[u8]>::as_ptr(self)
    }
    fn len(&self) -> usize {
        <[u8]>::len(self)
    }
}

// SAFETY: the borrow keeps the value from being dropped or changed while it is held, so its
// bytes stay where its own `HostBytes` says.
unsafe impl<T: HostBytes> HostBytes for &T {
    fn as_ptr(&self) -> *const u8 {
        T::as_ptr(self)
    }
    fn len(&self) -> usize {
        T::len(self)
    }
}

/// Host memory imported as a device buffer. It owns the host bytes, so they cannot be freed
/// while the device memory aliases them, and it borrows the backend, so it cannot outlive the
/// device. No access to the host bytes is offered once they are imported, so nothing on the
/// host writes them while the device reads.
pub(super) struct HostImport<'b, H: HostBytes> {
    be: &'b VulkanBackend,
    pub(super) buf: ManuallyDrop<VkBuffer>,
    host: ManuallyDrop<H>,
    pub(super) ty: u32,
}

impl<H: HostBytes> Drop for HostImport<'_, H> {
    fn drop(&mut self) {
        // A submit's fence covers every earlier submission on the queue, so once an empty
        // one-shot completes nothing recorded before it still reads these pages. If that
        // cannot be shown (a failed wait, a poisoned device) both are leaked: freeing the
        // host bytes under a read in flight would hand the device memory it no longer owns.
        if self.be.one_shot(|_| {}).is_ok() && !self.be.shared.poisoned() {
            // The buffer (the device's alias) goes first, then the bytes it aliased.
            // SAFETY: each field is dropped once, here in `drop`, and not touched again.
            unsafe {
                ManuallyDrop::drop(&mut self.buf);
                ManuallyDrop::drop(&mut self.host);
            }
        }
    }
}

/// The usage of every buffer host memory is imported as.
fn import_usage() -> vk::BufferUsageFlags {
    BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
}

/// `minImportedHostPointerAlignment`, or `None` when the device did not enable the
/// extension (a test build enables it wherever the device offers it).
pub(super) fn import_alignment(sh: &VulkanShared) -> Option<usize> {
    if !sh.external_memory_host {
        return None;
    }
    let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
    // SAFETY: the physical device was enumerated from this live instance, and `p2` with the
    // struct chained to it outlives the call.
    unsafe {
        sh.instance
            .get_physical_device_properties2(sh.physical_device, &mut p2)
    };
    Some(host.min_imported_host_pointer_alignment as usize)
}

/// A host pointer handle type that one backend's device imports memory with for a buffer of
/// [`import_usage`], with the limits an import is held to. Only [`ImportHandle::query`] makes
/// one, so holding it means that device enabled `VK_EXT_external_memory_host`; all of it is
/// read there, so that an import asks the driver for none of it.
///
/// UNENFORCED INVARIANT: with `HOST_MAPPED_FOREIGN_MEMORY_EXT`, Vulkan wants the pointer to
/// be host-mapped foreign memory, and the probe passes an ordinary file mapping. Nothing
/// establishes that condition; the attempt is made to record what the driver does with it.
#[derive(Clone, Copy)]
pub(super) struct ImportHandle<'b> {
    be: &'b VulkanBackend,
    flags: vk::ExternalMemoryHandleTypeFlags,
    align: usize,
    max_buffer: u64,
    /// The memory types a device-addressed storage buffer accepts.
    buffer_types: u32,
    mp: vk::PhysicalDeviceMemoryProperties,
}

impl<'b> ImportHandle<'b> {
    /// `flags` on `be`'s device; the reason when that device does not import it for such a
    /// buffer without requiring a dedicated allocation.
    pub(super) fn query(
        be: &'b VulkanBackend,
        flags: vk::ExternalMemoryHandleTypeFlags,
    ) -> std::result::Result<Self, &'static str> {
        let sh = &be.shared;
        let Some(align) = import_alignment(sh) else {
            return Err("VK_EXT_external_memory_host is not enabled");
        };
        if flags != vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT
            && flags != vk::ExternalMemoryHandleTypeFlags::HOST_MAPPED_FOREIGN_MEMORY_EXT
        {
            return Err("not a host pointer's handle type");
        }
        let info = vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(import_usage())
            .handle_type(flags);
        let mut props = vk::ExternalBufferProperties::default();
        // SAFETY: the physical device was enumerated from this live instance, the extension
        // that defines the host handle types is enabled (checked above), and `info` and
        // `props` outlive the call.
        unsafe {
            sh.instance.get_physical_device_external_buffer_properties(
                sh.physical_device,
                &info,
                &mut props,
            )
        };
        let memory = props.external_memory_properties;
        let features = memory.external_memory_features;
        if !features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE) {
            return Err("not importable for a storage buffer");
        }
        if features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY) {
            return Err("importable for a storage buffer only with a dedicated allocation");
        }
        if !memory.compatible_handle_types.contains(flags) {
            return Err("not listed as compatible with itself for a storage buffer");
        }
        // SAFETY: the physical device was enumerated from this live instance.
        let mp = unsafe {
            sh.instance
                .get_physical_device_memory_properties(sh.physical_device)
        };
        Ok(Self {
            be,
            flags,
            align,
            max_buffer: max_buffer_size(sh),
            buffer_types: buffer_type_bits(sh),
            mp,
        })
    }

    pub(super) fn flags(self) -> vk::ExternalMemoryHandleTypeFlags {
        self.flags
    }

    pub(super) fn align(self) -> usize {
        self.align
    }

    /// Ask the driver which memory types it takes the pointer of `host` in: one driver call.
    /// On failure the bytes come back with the reason.
    pub(super) fn ask<H: HostBytes>(
        self,
        host: H,
    ) -> std::result::Result<Asked<'b, H>, (H, String)> {
        let sh = &self.be.shared;
        let ptr = host.as_ptr();
        if !(ptr as usize).is_multiple_of(self.align) {
            let why = format!(
                "{ptr:?} is not aligned to the import's {} bytes",
                self.align
            );
            return Err((host, why));
        }
        let ext = ash::ext::external_memory_host::Device::new(sh.instance, &sh.device);
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: the device is live and enabled the extension, and `flags` is a host
        // pointer's handle type (`ImportHandle::query`), `ptr` is a multiple of the alignment
        // (checked above) and mapped (`HostBytes`), and `hp` outlives the call. For the
        // foreign handle type, see the condition `ImportHandle` names as not established.
        let asked = unsafe {
            (ext.fp().get_memory_host_pointer_properties_ext)(
                sh.device.handle(),
                self.flags,
                ptr.cast(),
                &mut hp,
            )
        }
        .result();
        if let Err(e) = asked {
            let why = format!("vkGetMemoryHostPointerPropertiesEXT({:?}): {e}", self.flags);
            // As the backend's error, whose prefix the probe's printed lines for this refusal
            // carry, so they compare with earlier runs'.
            return Err((host, err(why).to_string()));
        }
        Ok(Asked {
            handle: self,
            host,
            types: hp.memory_type_bits & self.buffer_types,
        })
    }
}

/// Host bytes the driver was asked about: the only way to import them, on the backend and with
/// the handle type that asked, into a type of the driver's answer.
pub(super) struct Asked<'b, H: HostBytes> {
    handle: ImportHandle<'b>,
    host: H,
    types: u32,
}

impl<'b, H: HostBytes> Asked<'b, H> {
    /// The memory types the bytes may be imported into as a device-addressed storage buffer,
    /// the AMD-only ones included, which [`Asked::import`] refuses.
    pub(super) fn types(&self) -> u32 {
        self.types
    }

    /// Import the bytes into memory type `ty`. On failure they come back with the reason, so
    /// the caller can try another handle type.
    pub(super) fn import(self, ty: u32) -> std::result::Result<HostImport<'b, H>, (H, String)>
    where
        // The import must own its bytes: dropping or forgetting it can leak the device memory,
        // and borrowed bytes would then be freed while that memory still aliases them.
        H: 'static,
    {
        let Self {
            handle,
            host,
            types,
        } = self;
        let ImportHandle {
            be,
            flags: handle_type,
            align,
            max_buffer,
            mp,
            ..
        } = handle;
        let sh = &be.shared;
        if ty >= mp.memory_type_count || types & (1 << ty) == 0 {
            return Err((
                host,
                format!("type {ty} is not one the driver takes this pointer in ({types:#b})"),
            ));
        }
        let memory_type = mp.memory_types[ty as usize];
        // Such a type needs the `deviceCoherentMemory` feature, which is not enabled.
        if memory_type.property_flags.intersects(AMD_BITS) {
            return Err((host, format!("type {ty} is AMD-only")));
        }
        let (ptr, len) = (host.as_ptr(), host.len());
        if len == 0 || !len.is_multiple_of(align) {
            return Err((
                host,
                format!("{len} bytes are not a multiple of the import's {align}"),
            ));
        }
        if len as u64 > max_buffer {
            return Err((
                host,
                format!("{len} bytes are over the device's maxBufferSize {max_buffer}"),
            ));
        }
        // Vulkan allows no allocation larger than the heap of its type.
        let heap = mp.memory_heaps[memory_type.heap_index as usize].size;
        if len as u64 > heap {
            return Err((
                host,
                format!("{len} bytes are over type {ty}'s heap of {heap}"),
            ));
        }
        let mut ext_ci = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let ci = vk::BufferCreateInfo::default()
            .size(len as u64)
            .usage(import_usage())
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_ci);
        // SAFETY: the device is live and `ci` with its chain outlives the call. The size is
        // above 0 and within `maxBufferSize` (both checked above), and the driver reported the
        // handle type importable for this usage (`ImportHandle`).
        let buffer = match unsafe { sh.device.create_buffer(&ci, None) } {
            Ok(b) => b,
            Err(e) => return Err((host, format!("create_buffer: {e}"))),
        };
        // SAFETY: `buffer` was just created on this device.
        let req = unsafe { sh.device.get_buffer_memory_requirements(buffer) };
        let fail = |host: H, why: String| {
            // SAFETY: no submission has used `buffer`, and every caller returns after this, so
            // it is destroyed once.
            unsafe { sh.device.destroy_buffer(buffer, None) };
            (host, why)
        };
        if req.memory_type_bits & (1 << ty) == 0 || req.size > len as u64 {
            return Err(fail(
                host,
                format!("type {ty} or {} bytes refused", req.size),
            ));
        }
        // The pointer is only read by the device: every kernel the probe runs binds or
        // addresses it read-only.
        let mut imp = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle_type)
            .host_pointer(ptr.cast_mut().cast());
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(len as u64)
            .memory_type_index(ty)
            .push_next(&mut imp)
            .push_next(&mut flags);
        // SAFETY: the device is live and `ai` with its chain outlives the call. The pointer and
        // `len` are multiples of the import's alignment (checked by `ask` and above), `len`
        // fits the type's heap (checked above), the bytes stay mapped while the memory lives
        // (`HostBytes`, and `HostImport` owns both), and `ty` is one of the driver's answer for
        // this pointer on this device that is not AMD-only (checked above). For the foreign
        // handle type, see the condition `ImportHandle` names as not established.
        let memory = match unsafe { sh.device.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(e) => {
                return Err(fail(
                    host,
                    format!("allocate_memory(import, type {ty}): {e}"),
                ));
            }
        };
        // SAFETY: `buffer` has no memory yet, and `memory` is of a type its requirements accept
        // (`ty`, checked above) and at least as large as they ask (`len`, checked above).
        if let Err(e) = unsafe { sh.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: nothing uses `memory`, which is freed once, here.
            unsafe { sh.device.free_memory(memory, None) };
            return Err(fail(host, format!("bind_buffer_memory: {e}")));
        }
        // SAFETY: `buffer` is bound, was created with `SHADER_DEVICE_ADDRESS` in memory
        // allocated with `DEVICE_ADDRESS`, and the backend requires `bufferDeviceAddress`.
        let addr = unsafe {
            sh.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        // Counted as the memory the backend owns outside the pool (balanced in
        // `VkBuffer::drop`).
        be.shared
            .raw_memory_allocations
            .fetch_add(1, Ordering::Relaxed);
        // `Backing::External` frees the memory without unmapping it (it was never mapped) and
        // destroys the buffer: exactly the import's teardown.
        let buf = VkBuffer {
            shared: Arc::clone(&be.shared),
            buffer,
            backing: Backing::External { memory },
            size: len,
            mem_size: len as u64,
            location: Location::GpuOnly,
            sub_offset: 0,
            own_addr: Some(addr),
            act_bytes: 0,
            non_coherent: None,
        };
        Ok(HostImport {
            be,
            buf: ManuallyDrop::new(buf),
            host: ManuallyDrop::new(host),
            ty,
        })
    }
}

/// Whether a device read of all `len` bytes of `file`, mapped read-only and imported into
/// type `ty` with `handle`'s handle type, completes. A driver can accept the import and still
/// lose the device at the next submit, whether or not that submit reads it, and a lost device
/// ends the probe, so the trial runs on a throwaway backend of its own: `Err` says which step
/// of the trial failed. An import the trial backend refuses passes, since the probe's own
/// attempt is refused the same way and records why.
pub(super) fn read_only_import_reads(
    file: &std::fs::File,
    len: usize,
    handle: ImportHandle<'_>,
    ty: u32,
) -> std::result::Result<(), String> {
    // A lost device leaves the disk pipeline cache marked as seeded by a run that died, and
    // the next run then discards the whole cache, so the trial never opens it.
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let trial =
        VulkanBackend::new_with(Arc::new(cfg)).map_err(|e| format!("the trial backend: {e}"))?;
    // SAFETY: `file` is the probe's own, which nothing writes while it is mapped, within the
    // limit named on `ScratchFile`.
    let map = unsafe { memmap2::MmapOptions::new().len(len).map(file) }
        .map_err(|e| format!("map: {e}"))?;
    // The trial backend's own answers: an import goes to the backend that was asked.
    let Ok(handle) = ImportHandle::query(&trial, handle.flags()) else {
        return Ok(());
    };
    let Ok(asked) = handle.ask(map) else {
        return Ok(());
    };
    let Ok(imp) = asked.import(ty) else {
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
