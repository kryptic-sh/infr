//! Host memory imported as a device buffer through `VK_EXT_external_memory_host`.

use super::buffer_type_bits;
use crate::{be as err, Backing, VkBuffer, VulkanBackend, VulkanShared, BUFFER_USAGE};
use ash::vk;
use heapr_vulkan::Location;
use infr_core::backend::{Backend, BufferUsage};
use infr_core::error::Result;
use std::alloc::Layout;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::atomic::Ordering;
use std::sync::Arc;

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

/// The memory types `host` may be imported into as a device-addressed storage buffer with
/// `handle`.
pub(super) fn import_types<H: HostBytes>(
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
pub(super) fn import<H: HostBytes>(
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
    // SAFETY: `buffer` was just created on this device.
    let req = unsafe { sh.device.get_buffer_memory_requirements(buffer) };
    let fail = |host: H, why: String| {
        // SAFETY: no submission has used `buffer`, and every caller returns after this, so it
        // is destroyed once.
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
    // SAFETY: `buffer` has no memory yet, and `memory` is of a type its requirements accept
    // (`ty`, checked above) and at least as large as they ask (`len`, checked above).
    if let Err(e) = unsafe { sh.device.bind_buffer_memory(buffer, memory, 0) } {
        // SAFETY: nothing uses `memory`, which is freed once, here.
        unsafe { sh.device.free_memory(memory, None) };
        return Err(fail(host, format!("bind_buffer_memory: {e}")));
    }
    // SAFETY: `buffer` is bound, was created with `SHADER_DEVICE_ADDRESS` in memory allocated
    // with `DEVICE_ADDRESS`, and the backend requires `bufferDeviceAddress`.
    let addr = unsafe {
        sh.device
            .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
    };
    // Counted as the memory the backend owns outside the pool (balanced in `VkBuffer::drop`).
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
pub(super) fn read_only_import_reads(
    file: &std::fs::File,
    len: usize,
    handle: vk::ExternalMemoryHandleTypeFlags,
    ty: u32,
) -> std::result::Result<(), String> {
    // A lost device leaves the disk pipeline cache marked as seeded by a run that died, and
    // the next run then discards the whole cache, so the trial never opens it.
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let trial =
        VulkanBackend::new_with(Arc::new(cfg)).map_err(|e| format!("the trial backend: {e}"))?;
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
