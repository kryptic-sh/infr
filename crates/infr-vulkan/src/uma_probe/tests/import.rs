//! Host memory imported as a device buffer through `VK_EXT_external_memory_host`.

use crate::alloc::{ImportHandle, import_alignment};
use crate::{Backing, VkBuffer, VulkanBackend};
use heapr_vulkan::Location;
use infr_core::backend::{Backend, BufferUsage};
use std::alloc::Layout;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::Ordering;

pub(super) use crate::alloc::{
    ImportHandle as ProbeImportHandle, import_alignment as probe_import_alignment,
};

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

/// Ask `handle` which memory types its device accepts `host`'s pointer in.
pub(super) fn ask<'b, H: HostBytes>(
    handle: ImportHandle<'b>,
    host: H,
) -> std::result::Result<Asked<'b, H>, (H, String)> {
    // SAFETY: `host` stays live and mapped for the duration of the query (`HostBytes`).
    match unsafe { handle.query_host_pointer_types(host.as_ptr()) } {
        Ok(types) => Ok(Asked {
            handle,
            host,
            types,
        }),
        Err(why) => Err((host, why)),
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
        let mp = handle.mp();
        if ty >= mp.memory_type_count || types & (1 << ty) == 0 {
            return Err((
                host,
                format!("type {ty} is not one the driver takes this pointer in ({types:#b})"),
            ));
        }
        let (ptr, len) = (host.as_ptr(), host.len());
        // SAFETY: `host` is owned by the returned `HostImport` (which drops `buf` before `host`,
        // or leaks both on poison), `ptr` was checked by `ask`, and `ty` is in `types`.
        let (buffer, memory, addr) = match unsafe { handle.import_raw(ptr, len, ty) } {
            Ok(imported) => imported,
            Err(why) => return Err((host, why)),
        };
        let be = handle.backend();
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
            non_coherent: None,
            pace: crate::pacing::PaceCell::default(),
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
    let _ = import_alignment(&handle.backend().shared);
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
    let Ok(asked) = ask(handle, map) else {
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
