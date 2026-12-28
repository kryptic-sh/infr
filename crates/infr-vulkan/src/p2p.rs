//! Host-LESS cross-device buffer sharing over Vulkan external memory (the multi-GPU P2P slice).
//!
//! The host-bounce baseline (`tests/interconnect_probe.rs`) moves a tensor between two
//! physical GPUs as `device A → host RAM → device B`: two DDR round-trips over PCIe. This module
//! removes the bounce. It allocates a buffer's backing `VkDeviceMemory` on device **A** with an
//! EXTERNAL handle type (dma-buf, or opaque-fd), exports that memory as a POSIX fd
//! (`vkGetMemoryFdKHR`), and IMPORTS the fd on device **B** (`VkImportMemoryFdInfoKHR`), binding a
//! device-B `VkBuffer` to it. The device-B buffer then ALIASES device A's physical bytes — device B
//! reads/writes A's memory directly over PCIe, no host copy.
//!
//! This is a gated, ADDITIVE capability: a device without `VK_KHR_external_memory_fd` (and, for the
//! dma-buf handle type, `VK_EXT_external_memory_dma_buf`) simply reports [`VulkanBackend::p2p_supported`]
//! `false` and offers no P2P path. A pair of devices on different Vulkan drivers offers none either:
//! [`VulkanBackend::p2p_import`] refuses an export from another driver. Nothing on the default
//! single-device path changes.
//!
//! ## Synchronization (correctness first)
//! Device A writes the shared buffer, device B reads it — an ordering the caller establishes with
//! HOST-SIDE sync: `A.upload(...); A.sync();` (the backend's `upload`/`copy_buffer` submit through
//! `one_shot`, whose `queue_wait_idle` is a full fence) completes and flushes A's writes before B's
//! submit is recorded. This is the simplest CORRECT scheme. A zero-host-stall optimization replaces
//! it with `VK_KHR_external_semaphore_fd` (export a semaphore signalled by A, wait on it on B, no
//! host round-trip) — see [`crate::tp_sem`].
//!
//! ## Queue-family ownership (EXCLUSIVE external buffers)
//! The export/import buffers are created `SharingMode::EXCLUSIVE` (each backend has a single queue
//! family, so `CONCURRENT` — which needs ≥2 distinct family indices — is not available). A buffer
//! whose backing memory is written by device A's queue family and read by device B's therefore needs
//! an explicit queue-family ownership transfer through `VK_QUEUE_FAMILY_EXTERNAL`: the transport
//! (`tp_sem` / the host-fence and pipeline copies) RELEASES the exported buffer to
//! `QUEUE_FAMILY_EXTERNAL` after A's write and ACQUIRES the imported buffer from it before B's read,
//! satisfying the spec's cross-family requirement (the host fence alone does not).
//!
//! ## fd ownership
//! [`P2pExport`] owns the exported fd and closes it on drop. Each [`import`](VulkanBackend::p2p_import)
//! DUPLICATES the fd (`dup(2)`) so the import consumes the DUP (Vulkan takes ownership of an fd it
//! imports on success) while the export keeps its original — a `P2pExport` can be imported more than
//! once (a dma-buf may have many importers) and there is never a double-close.

#[cfg(target_os = "windows")]
type RawFd = std::os::raw::c_int;
#[cfg(not(target_os = "windows"))]
use std::os::fd::RawFd;

use ash::vk;

use crate::{BUFFER_USAGE, Backing, VkBuffer, VulkanBackend, be, create_size};
use heapr_vulkan::{Location, host_sysmem_type};
use infr_core::backend::Buffer;
use infr_core::error::Result;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// External-memory handle type for a P2P export/import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P2pHandleType {
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT` — the Linux dma-buf handle. The portable
    /// choice for CROSS-GPU sharing: a dma-buf can be imported by a different physical device
    /// (needs `VK_EXT_external_memory_dma_buf` on both sides, and both devices on the same
    /// driver: an import across drivers is refused).
    DmaBuf,
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` — the driver's opaque fd. Meant for
    /// cross-process / cross-API sharing on the SAME device; a driver may reject importing it on a
    /// different physical device. Probed here so the report can say whether it works cross-GPU.
    OpaqueFd,
}

/// Memory placement for a P2P external-memory export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P2pPlacement {
    /// Device-local memory (VRAM on a discrete card), for direct VRAM-to-VRAM PCIe P2P.
    DeviceLocal,
    /// Shared host-visible, host-coherent system memory (non-`DEVICE_LOCAL` when available), used as
    /// a zero-CPU-copy `dma-buf` fallback when direct VRAM `dma-buf` import is rejected by the
    /// driver or PCIe topology.
    HostSysmem,
}

/// Outcome of negotiating a cross-device P2P export/import pair (`src -> dst`) with automatic
/// fallback from direct VRAM (`DeviceLocal`) to shared system-memory (`HostSysmem`) `dma-buf`.
///
/// `imported` is declared BEFORE `export` in each variant so dropping the outcome without
/// destructuring always drops the imported alias before the underlying exported memory and fd.
pub enum P2pPairOutcome {
    /// Direct VRAM P2P succeeded (`P2pPlacement::DeviceLocal`).
    DirectVram {
        imported: Box<dyn Buffer>,
        export: P2pExport,
    },
    /// Direct VRAM P2P was rejected (`vram_error`), but shared system-memory `dma-buf`
    /// (`P2pPlacement::HostSysmem`) succeeded without CPU copies.
    SharedSysmemDmaBuf {
        imported: Box<dyn Buffer>,
        export: P2pExport,
        vram_error: String,
    },
}

impl P2pHandleType {
    fn vk(self) -> vk::ExternalMemoryHandleTypeFlags {
        match self {
            Self::DmaBuf => vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
            Self::OpaqueFd => vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
        }
    }
}

/// A buffer whose backing memory has been exported from device A as an fd, for import on device B.
///
/// Holds the device-A `VkBuffer` (so the underlying pages stay alive, and device A can
/// upload/download into it through the exporting backend) plus the exported fd and the metadata the
/// importer needs. Dropping it destroys the device-A buffer and closes the fd.
pub struct P2pExport {
    /// Device-A buffer bound to the exportable memory. Exposed via [`buffer`](Self::buffer) so the
    /// exporting backend can `upload`/`download`/`copy_buffer` into it like any other buffer.
    buf: VkBuffer,
    /// The exported fd (dma-buf / opaque-fd). Owned here; `dup`ed per import; closed on drop.
    fd: RawFd,
    /// Size of the underlying `VkDeviceMemory` allocation (`memory_requirements.size` on A). The
    /// import binds an allocation of exactly this many bytes.
    mem_size: u64,
    /// Logical byte length the caller asked for (`<= mem_size`).
    size: usize,
    /// The memory-type INDEX the exporter (device A) placed the backing allocation on. Threaded to
    /// the importer so a same-driver import (`OPAQUE_FD`, and `DmaBuf` when the exporter's type is
    /// importable) binds the EXPORTER's type rather than blindly picking the lowest allowed bit —
    /// the lowest bit can be a host-visible/uncached type the exporter never used, spuriously
    /// rejecting a valid cross-device import.
    mem_type: u32,
    handle_type: P2pHandleType,
    placement: P2pPlacement,
    /// The exporting device's driver (`None` when it reports none): an import is refused unless
    /// the importing device reports the same one ([`import_same_driver`]).
    driver_id: Option<vk::DriverId>,
}

impl P2pExport {
    /// The device-A buffer aliasing the exported memory — upload/download/copy into it through the
    /// backend that produced this export (device A) exactly like any other buffer.
    pub fn buffer(&self) -> &dyn Buffer {
        &self.buf
    }

    /// Logical byte length of the shared buffer.
    pub fn len_bytes(&self) -> usize {
        self.size
    }

    /// The handle type this memory was exported as.
    pub fn handle_type(&self) -> P2pHandleType {
        self.handle_type
    }

    /// The memory placement (`DeviceLocal` VRAM vs `HostSysmem` shared system memory) chosen for
    /// this export.
    pub fn placement(&self) -> P2pPlacement {
        self.placement
    }
}

impl Drop for P2pExport {
    fn drop(&mut self) {
        // `buf` (the device-A `VkBuffer`, `Backing::External`) drops with the struct and frees the
        // memory + destroys the buffer. Close our copy of the exported fd — imports used DUPs, so
        // this never double-closes an fd Vulkan already owns.
        if self.fd >= 0 {
            // SAFETY: `fd` is this export's own descriptor, closed once, here.
            unsafe { libc::close(self.fd) };
        }
    }
}

impl VulkanBackend {
    /// Can this backend's device participate in the host-less P2P transport for `handle_type`?
    ///
    /// Needs `VK_KHR_external_memory_fd` (the fd export/import ops) always, plus
    /// `VK_EXT_external_memory_dma_buf` for the dma-buf handle type. `false` ⇒ this device offers no
    /// P2P path (the caller falls back to the host-bounce transport).
    pub fn p2p_supported(&self, handle_type: P2pHandleType) -> bool {
        self.shared.external_memory_fd.is_some()
            && match handle_type {
                P2pHandleType::DmaBuf => self.shared.has_dma_buf,
                P2pHandleType::OpaqueFd => true,
            }
    }

    /// Can this device export/import timeline/binary semaphores via
    /// `VK_KHR_external_semaphore_fd`?
    ///
    /// Returns `true` whenever the device enabled `VK_KHR_external_semaphore_fd`. Note that
    /// [`crate::tp_allreduce::AllReduce`] now orders P2P publish before gather with bounded sliced
    /// host waits on per-rank publish fences (`AllReduceMode::P2pHostFence`) rather than pending
    /// cross-device semaphore waits, so a lost rank cannot hang healthy peers or teardown.
    pub fn external_semaphore_supported(&self) -> bool {
        self.shared.external_semaphore_fd.is_some()
    }

    /// Allocate a `size`-byte device-local buffer on THIS backend (device A) whose backing memory is
    /// EXPORTABLE as `handle_type`, and export it as an fd. The returned [`P2pExport`] owns the
    /// device-A buffer (upload into it via [`P2pExport::buffer`]) and the fd; import it on another
    /// backend with [`p2p_import`](Self::p2p_import).
    ///
    /// Delegates to [`p2p_export_with_placement`](Self::p2p_export_with_placement) with
    /// [`P2pPlacement::DeviceLocal`].
    pub fn p2p_export(&self, size: usize, handle_type: P2pHandleType) -> Result<P2pExport> {
        self.p2p_export_with_placement(size, handle_type, P2pPlacement::DeviceLocal)
    }

    /// Allocate a `size`-byte buffer on THIS backend (device A) with the requested [`P2pPlacement`]
    /// whose backing memory is EXPORTABLE as `handle_type`, and export it as an fd.
    ///
    /// - [`P2pPlacement::DeviceLocal`]: placed on a `DEVICE_LOCAL` type when allowed (VRAM on a
    ///   discrete card), otherwise the first allowed type.
    /// - [`P2pPlacement::HostSysmem`]: placed via [`heapr_vulkan::host_sysmem_type`] — prefers a
    ///   `HOST_VISIBLE | HOST_COHERENT` type that is NOT `DEVICE_LOCAL` (system/TT memory
    ///   shareable across discrete GPUs over `dma-buf` without PCIe P2P BAR access), falling back
    ///   to any `HOST_VISIBLE | HOST_COHERENT` type on unified-memory devices, and skipping
    ///   feature-gated types (`PROTECTED`, `DEVICE_COHERENT_AMD`, `TILE_MEMORY_QCOM`).
    ///
    /// It is NOT counted against the VRAM budget guard — this is a probe/transport capability,
    /// explicit and self-bounded, not a model allocation.
    pub fn p2p_export_with_placement(
        &self,
        size: usize,
        handle_type: P2pHandleType,
        placement: P2pPlacement,
    ) -> Result<P2pExport> {
        if !self.p2p_supported(handle_type) {
            return Err(be(format!(
                "p2p_export: this device does not support the {handle_type:?} external-memory \
                 handle type (needs VK_KHR_external_memory_fd{})",
                match handle_type {
                    P2pHandleType::DmaBuf => " + VK_EXT_external_memory_dma_buf",
                    P2pHandleType::OpaqueFd => "",
                }
            )));
        }
        let ext_fd = self
            .shared
            .external_memory_fd
            .as_ref()
            .expect("p2p_supported found the fd extension's loader");
        let device = &self.shared.device;
        let ht = handle_type.vk();

        // ── exportable buffer ────────────────────────────────────────────────────────────────
        let mut ext_ci = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
        let buf_ci = vk::BufferCreateInfo::default()
            .size(create_size(size))
            .usage(BUFFER_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_ci);
        // SAFETY: `buf_ci` and `ext_ci` are locals, and the extension for `ht` is enabled
        // (`p2p_supported`). Whether the device can export this usage as `ht` is not queried.
        let buffer = unsafe { device.create_buffer(&buf_ci, None) }
            .map_err(|e| be(format!("p2p_export create_buffer: {e}")))?;

        // From here on, any early return must destroy `buffer`.
        // SAFETY: `buffer` was made above and nothing uses it.
        let cleanup_buf = |device: &ash::Device| unsafe { device.destroy_buffer(buffer, None) };

        // SAFETY: `buffer` was just created on this device.
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        let props = self.shared.memory_plan.props();
        let ty =
            select_export_memory_type(props, req.memory_type_bits, placement).ok_or_else(|| {
                cleanup_buf(device);
                match placement {
                    P2pPlacement::DeviceLocal => {
                        be("p2p_export: no memory type satisfies the exportable buffer")
                    }
                    P2pPlacement::HostSysmem => be(
                        "p2p_export(HostSysmem): no HOST_VISIBLE|HOST_COHERENT memory type \
                         satisfies the exportable buffer",
                    ),
                }
            })?;

        // ── dedicated, exportable allocation ─────────────────────────────────────────────────
        let mut export_info = vk::ExportMemoryAllocateInfo::default().handle_types(ht);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty)
            .push_next(&mut export_info)
            .push_next(&mut dedicated);
        // SAFETY: `alloc_ci` and what it chains are locals; the size is the buffer's requirement,
        // the type is one it accepts, and the allocation is dedicated to the unbound buffer.
        let memory = match unsafe { device.allocate_memory(&alloc_ci, None) } {
            Ok(m) => m,
            Err(e) => {
                cleanup_buf(device);
                return Err(be(format!(
                    "p2p_export allocate_memory({} bytes, {handle_type:?}, {placement:?}): {e}",
                    req.size
                )));
            }
        };
        // SAFETY: both were made above, and nothing uses either.
        let cleanup_mem = |device: &ash::Device| unsafe {
            device.free_memory(memory, None);
            device.destroy_buffer(buffer, None);
        };

        // SAFETY: `memory` was allocated for this unbound buffer at its requirement size.
        if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            cleanup_mem(device);
            return Err(be(format!("p2p_export bind_buffer_memory: {e}")));
        }

        // ── export the fd ────────────────────────────────────────────────────────────────────
        let get_fd = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(ht);
        // SAFETY: `memory` was allocated exportable as `ht`, and the loader is this device's.
        let fd = match unsafe { ext_fd.get_memory_fd(&get_fd) } {
            Ok(fd) => fd,
            Err(e) => {
                cleanup_mem(device);
                return Err(be(format!(
                    "p2p_export vkGetMemoryFdKHR({handle_type:?}): {e}"
                )));
            }
        };

        // Count the `VkDeviceMemory` this owns outside the pool (balanced in `VkBuffer::drop`).
        self.shared
            .raw_memory_allocations
            .fetch_add(1, Ordering::Relaxed);

        Ok(P2pExport {
            buf: VkBuffer {
                shared: Arc::clone(&self.shared),
                buffer,
                backing: Backing::External { memory },
                size,
                mem_size: req.size,
                location: Location::GpuOnly,
                sub_offset: 0,
                own_addr: None,
                act_bytes: 0,
                non_coherent: None,
                pace: crate::pacing::PaceCell::default(),
            },
            fd,
            mem_size: req.size,
            size,
            mem_type: ty,
            handle_type,
            placement,
            driver_id: self.shared.driver_id,
        })
    }

    /// Import `export`'s memory on THIS backend (device B), returning a device-B buffer that ALIASES
    /// device A's physical bytes. Reads/writes on the returned buffer touch A's memory directly over
    /// PCIe — no host copy. The caller MUST ensure device A's writes are complete before device B
    /// reads (host-side sync: `A.sync()` before B's submit — see the module docs).
    ///
    /// The `export` must outlive the returned buffer (it owns the underlying pages). An export from
    /// a device on another Vulkan driver, or from one that reports no driver, is refused.
    pub fn p2p_import(&self, export: &P2pExport) -> Result<Box<dyn Buffer>> {
        if !self.p2p_supported(export.handle_type) {
            return Err(be(format!(
                "p2p_import: this device does not support the {:?} external-memory handle type",
                export.handle_type
            )));
        }
        import_same_driver(export.driver_id, self.shared.driver_id)?;
        let ext_fd = self
            .shared
            .external_memory_fd
            .as_ref()
            .expect("p2p_supported found the fd extension's loader");
        let device = &self.shared.device;
        let ht = export.handle_type.vk();

        // DUP the export's fd: a successful import CONSUMES the fd it is given, so hand Vulkan a copy
        // and let `P2pExport` keep (and eventually close) the original. `< 0` ⇒ `dup` failed.
        // SAFETY: `dup` only reads the descriptor table; a bad descriptor makes it return -1.
        let dup_fd: RawFd = unsafe { libc::dup(export.fd) };
        if dup_fd < 0 {
            return Err(be(format!(
                "p2p_import dup(fd={}): {}",
                export.fd,
                std::io::Error::last_os_error()
            )));
        }
        // Any early return before a SUCCESSFUL allocate_memory must close `dup_fd` (Vulkan has not
        // taken ownership yet).
        // SAFETY: `dup_fd` is this function's until an import takes it, and this is only called
        // before that.
        let close_dup = || unsafe {
            libc::close(dup_fd);
        };

        // ── device-B buffer with the same external handle type ───────────────────────────────
        let mut ext_ci = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
        let buf_ci = vk::BufferCreateInfo::default()
            .size(create_size(export.size))
            .usage(BUFFER_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_ci);
        // SAFETY: `buf_ci` and `ext_ci` are locals, and the extension for `ht` is enabled
        // (`p2p_supported`).
        let buffer = match unsafe { device.create_buffer(&buf_ci, None) } {
            Ok(b) => b,
            Err(e) => {
                close_dup();
                return Err(be(format!("p2p_import create_buffer: {e}")));
            }
        };
        // SAFETY: `buffer` was just created on this device.
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        if let Err(e) = import_fits(req.size, export.mem_size) {
            // SAFETY: `buffer` was made above and nothing uses it.
            unsafe { device.destroy_buffer(buffer, None) };
            close_dup();
            return Err(e);
        }

        // Which memory types can this fd be imported into on device B?
        //   * dma-buf (and other "host-derived" handles): the DRIVER decides — query it with
        //     `vkGetMemoryFdPropertiesKHR` and intersect with the buffer's own requirement bits.
        //   * opaque-fd: the spec FORBIDS calling `vkGetMemoryFdPropertiesKHR` for OPAQUE_FD
        //     (VUID-vkGetMemoryFdPropertiesKHR-handleType-00674) — the memory type is fixed by the
        //     exporting device, so we take the buffer's requirement bits directly and let the
        //     `vkAllocateMemory` import be the arbiter (it returns ERROR_INVALID_EXTERNAL_HANDLE if
        //     the opaque fd is not importable on this device — the clean cross-device rejection).
        let allowed = match export.handle_type {
            P2pHandleType::DmaBuf => {
                let mut fd_props = vk::MemoryFdPropertiesKHR::default();
                if let Err(e) =
                    // SAFETY: `dup_fd` is a dma-buf descriptor, a handle type this query accepts,
                    // and `fd_props` is a local out-struct.
                    unsafe { ext_fd.get_memory_fd_properties(ht, dup_fd, &mut fd_props) }
                {
                    // SAFETY: `buffer` was made above and nothing uses it.
                    unsafe { device.destroy_buffer(buffer, None) };
                    close_dup();
                    return Err(be(format!(
                        "p2p_import vkGetMemoryFdPropertiesKHR(DmaBuf): {e} — the importing device \
                         rejected the fd (dma-buf not importable cross-device here)"
                    )));
                }
                fd_props.memory_type_bits & req.memory_type_bits
            }
            P2pHandleType::OpaqueFd => req.memory_type_bits,
        };
        if allowed == 0 {
            // SAFETY: `buffer` was made above and nothing uses it.
            unsafe { device.destroy_buffer(buffer, None) };
            close_dup();
            return Err(be(format!(
                "p2p_import: no memory type on this device accepts the imported {:?} fd \
                 (buffer requires={:#x}) — cross-device import of this handle type is not usable on \
                 this device pair",
                export.handle_type, req.memory_type_bits
            )));
        }
        // Order candidate memory types from `allowed`: for `DeviceLocal` try the exporter's type
        // first when allowed, then remaining bits; for `HostSysmem` prefer non-`DEVICE_LOCAL`
        // `HOST_VISIBLE` types (starting with the exporter's type when it matches) before falling
        // back to remaining allowed bits.
        let mem_types = crate::probes::reported_types(self.shared.memory_plan.props());
        let candidates = import_memory_type_candidates(
            allowed,
            export.mem_type,
            export.handle_type,
            export.placement,
            mem_types,
        );

        // ── import + bind ────────────────────────────────────────────────────────────────────
        let mut imported_mem: Option<vk::DeviceMemory> = None;
        let mut last_err: Option<(u32, vk::Result)> = None;
        for &ty in &candidates {
            let mut import_info = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(ht)
                .fd(dup_fd);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            let alloc_ci = vk::MemoryAllocateInfo::default()
                .allocation_size(export.mem_size)
                .memory_type_index(ty)
                .push_next(&mut import_info)
                .push_next(&mut dedicated);
            // SAFETY: `alloc_ci` and what it chains are locals. The descriptor is a duplicate of an
            // export on the same driver (`import_same_driver`), the size the exporter's. Per the
            // Vulkan spec for `VK_KHR_external_memory_fd`, ownership of `dup_fd` transfers to
            // Vulkan ONLY on `VK_SUCCESS`; on error the application retains ownership and may
            // retry another memory type or close it. For an opaque descriptor the spec also asks
            // for the same physical device, which nothing here checks.
            match unsafe { device.allocate_memory(&alloc_ci, None) } {
                Ok(m) => {
                    imported_mem = Some(m);
                    break;
                }
                Err(e) => {
                    last_err = Some((ty, e));
                }
            }
        }
        let Some(memory) = imported_mem else {
            // SAFETY: `buffer` was made above and nothing uses it.
            unsafe { device.destroy_buffer(buffer, None) };
            close_dup();
            let (last_ty, e) = last_err.expect("allowed != 0 implies at least one candidate");
            return Err(be(format!(
                "p2p_import allocate_memory (import {:?} fd): {e} — the driver refused to \
                 import the fd into any allowed memory type (tried {candidates:?}, \
                 allowed={allowed:#x}, last type {last_ty})",
                export.handle_type
            )));
        };
        // From here Vulkan OWNS `dup_fd` (consumed by the successful import); do NOT close it.

        // SAFETY: `memory` was imported for this unbound buffer, and covers its requirement
        // (`import_fits`).
        if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: both were made above, and nothing uses either.
            unsafe {
                device.free_memory(memory, None);
                device.destroy_buffer(buffer, None);
            }
            return Err(be(format!("p2p_import bind_buffer_memory: {e}")));
        }

        // Counted like the export's memory (balanced in `VkBuffer::drop`).
        self.shared
            .raw_memory_allocations
            .fetch_add(1, Ordering::Relaxed);

        Ok(Box::new(VkBuffer {
            shared: Arc::clone(&self.shared),
            buffer,
            backing: Backing::External { memory },
            size: export.size,
            mem_size: export.mem_size,
            location: Location::GpuOnly,
            sub_offset: 0,
            own_addr: None,
            act_bytes: 0,
            non_coherent: None,
            pace: crate::pacing::PaceCell::default(),
        }))
    }
}

/// Whether memory exported by a device on the `exporter` driver may be imported by a device on the
/// `importer` driver (`None` for a device that reports none): only when both report the same one.
/// Sharing a dma-buf between two kernel drivers needs each to support the other's side of the
/// attach, and Vulkan reports nothing about it: the import succeeds and the failure comes at use.
/// Between the NVIDIA proprietary driver and ANV, a copy from the imported buffer loses the
/// importing device in one direction and reads wrong bytes in the other. Refusing every pair across
/// drivers returns the error each transport already answers with its host-bounce fallback.
/// Known issue: docs/known-issues.md,
/// "Sharing a dma-buf between ANV and the NVIDIA driver fails".
fn import_same_driver(
    exporter: Option<vk::DriverId>,
    importer: Option<vk::DriverId>,
) -> Result<()> {
    if exporter.is_none() || exporter != importer {
        let name = |d: Option<vk::DriverId>| {
            d.map_or_else(
                || "no reported driver".to_string(),
                crate::tuning::driver_name,
            )
        };
        return Err(be(format!(
            "p2p_import: exporting device on {}, importing device on {}; sharing memory is \
             refused unless both report the same driver, since an import across drivers \
             succeeds but using it can lose the device or read wrong bytes",
            name(exporter),
            name(importer)
        )));
    }
    Ok(())
}

/// Whether an import of an exported allocation of `exported` bytes can back a buffer whose
/// importing-device requirement is `required` bytes. The import binds the exporter's whole
/// allocation at offset 0, which meets any alignment the importer asks for, but the importer sizes
/// the buffer by its own rules, and a requirement past the allocation is an invalid bind
/// (`vkBindBufferMemory`'s `size <= allocationSize - memoryOffset`). Refusing it here returns the
/// error every transport already answers with its host-bounce fallback.
fn import_fits(required: u64, exported: u64) -> Result<()> {
    if required > exported {
        return Err(be(format!(
            "p2p_import: this device needs {required} bytes of memory for the buffer, but the \
             exported allocation is {exported} bytes — the pair cannot share it"
        )));
    }
    Ok(())
}

/// Negotiate a cross-device P2P export/import pair (`src -> dst`):
///
/// 1. Try [`P2pPlacement::DeviceLocal`] export on `src` + `p2p_import` on `dst` (direct VRAM P2P).
/// 2. If `handle_type == P2pHandleType::DmaBuf` and direct VRAM fails, try
///    [`P2pPlacement::HostSysmem`] export on `src` + `p2p_import` on `dst` (shared system-memory
///    `dma-buf` without CPU copies).
/// 3. If both fail, return an error describing the failure(s) so the caller can fall back to
///    CPU host-bounce.
pub fn p2p_export_and_import_pair(
    src: &VulkanBackend,
    dst: &VulkanBackend,
    size: usize,
    handle_type: P2pHandleType,
) -> Result<P2pPairOutcome> {
    if !src.p2p_supported(handle_type) {
        return Err(be(format!(
            "p2p: source device does not support {handle_type:?} external memory"
        )));
    }
    if !dst.p2p_supported(handle_type) {
        return Err(be(format!(
            "p2p: destination device does not support {handle_type:?} external memory"
        )));
    }

    let vram_err = match src.p2p_export_with_placement(size, handle_type, P2pPlacement::DeviceLocal)
    {
        Ok(export) => match dst.p2p_import(&export) {
            Ok(imported) => {
                return Ok(P2pPairOutcome::DirectVram { export, imported });
            }
            Err(e) => {
                drop(export);
                e
            }
        },
        Err(e) => e,
    };

    if handle_type != P2pHandleType::DmaBuf {
        return Err(vram_err);
    }

    match src.p2p_export_with_placement(size, P2pHandleType::DmaBuf, P2pPlacement::HostSysmem) {
        Ok(export) => match dst.p2p_import(&export) {
            Ok(imported) => Ok(P2pPairOutcome::SharedSysmemDmaBuf {
                export,
                imported,
                vram_error: vram_err.to_string(),
            }),
            Err(sysmem_err) => {
                drop(export);
                Err(be(format!(
                    "{vram_err}; shared sysmem dma-buf fallback also failed: {sysmem_err}"
                )))
            }
        },
        Err(sysmem_err) => Err(be(format!(
            "{vram_err}; shared sysmem dma-buf fallback also failed: {sysmem_err}"
        ))),
    }
}

/// Pick a memory type index for an exportable buffer with `type_bits` and `placement`.
///
/// - [`P2pPlacement::DeviceLocal`]: prefers a `DEVICE_LOCAL` type (VRAM on a discrete card),
///   falling back to the first allowed type.
/// - [`P2pPlacement::HostSysmem`]: delegates to [`heapr_vulkan::host_sysmem_type`], preferring a
///   non-`DEVICE_LOCAL` `HOST_VISIBLE | HOST_COHERENT` type (system/TT memory shareable across
///   discrete GPUs over `dma-buf` without PCIe P2P BAR access), falling back to any
///   `HOST_VISIBLE | HOST_COHERENT` type on unified-memory devices, and skipping feature-gated
///   types (`PROTECTED`, `DEVICE_COHERENT_AMD`, `TILE_MEMORY_QCOM`).
fn select_export_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    placement: P2pPlacement,
) -> Option<u32> {
    match placement {
        P2pPlacement::DeviceLocal => {
            let mem_types = crate::probes::reported_types(props);
            let n = mem_types.len().min(32) as u32;
            (0..n)
                .find(|&i| {
                    (type_bits & (1u32 << i)) != 0
                        && mem_types[i as usize]
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .or_else(|| (0..n).find(|&i| (type_bits & (1u32 << i)) != 0))
        }
        P2pPlacement::HostSysmem => host_sysmem_type(props, type_bits),
    }
}

/// Whether `ty` is a non-`DEVICE_LOCAL`, `HOST_VISIBLE` system-memory type on the importing device.
fn is_host_sysmem_type(mem_types: &[vk::MemoryType], ty: u32) -> bool {
    mem_types.get(ty as usize).is_some_and(|mt| {
        mt.property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            && !mt
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    })
}

/// Ordered candidate memory-type indices to try in `vkAllocateMemory` for an external-memory fd
/// import.
///
/// - For [`P2pHandleType::OpaqueFd`]: keeps only `exporter_mem_type` if allowed, else the lowest
///   allowed bit.
/// - For [`P2pHandleType::DmaBuf`] + [`P2pPlacement::DeviceLocal`]: starts with `exporter_mem_type`
///   when allowed, then appends every remaining set bit in `allowed` in ascending order.
/// - For [`P2pHandleType::DmaBuf`] + [`P2pPlacement::HostSysmem`]: prefers non-`DEVICE_LOCAL`
///   `HOST_VISIBLE` types first (putting `exporter_mem_type` first when it matches), then
///   `exporter_mem_type` if allowed, then every remaining set bit in `allowed` in ascending order.
fn import_memory_type_candidates(
    allowed: u32,
    exporter_mem_type: u32,
    handle_type: P2pHandleType,
    placement: P2pPlacement,
    mem_types: &[vk::MemoryType],
) -> Vec<u32> {
    if allowed == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let push_unique = |out: &mut Vec<u32>, ty: u32| {
        if !out.contains(&ty) {
            out.push(ty);
        }
    };
    let preferred = (exporter_mem_type < 32 && (allowed & (1u32 << exporter_mem_type)) != 0)
        .then_some(exporter_mem_type);

    match handle_type {
        P2pHandleType::OpaqueFd => {
            if let Some(ty) = preferred {
                out.push(ty);
            } else {
                out.push(allowed.trailing_zeros());
            }
        }
        P2pHandleType::DmaBuf => {
            if placement == P2pPlacement::HostSysmem {
                if let Some(ty) = preferred
                    && is_host_sysmem_type(mem_types, ty)
                {
                    push_unique(&mut out, ty);
                }
                for ty in 0..32u32 {
                    if (allowed & (1u32 << ty)) != 0 && is_host_sysmem_type(mem_types, ty) {
                        push_unique(&mut out, ty);
                    }
                }
            }
            if let Some(ty) = preferred {
                push_unique(&mut out, ty);
            }
            for ty in 0..32u32 {
                if (allowed & (1u32 << ty)) != 0 {
                    push_unique(&mut out, ty);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{
        P2pHandleType, P2pPlacement, import_fits, import_memory_type_candidates,
        import_same_driver, select_export_memory_type,
    };
    use ash::vk::{self, DriverId, MemoryPropertyFlags as MemFlags};

    fn mem_type(flags: MemFlags) -> vk::MemoryType {
        vk::MemoryType {
            property_flags: flags,
            heap_index: 0,
        }
    }

    fn discrete_gpu_types() -> Vec<vk::MemoryType> {
        vec![
            // 0: VRAM only
            mem_type(MemFlags::DEVICE_LOCAL),
            // 1: ReBAR VRAM (still DEVICE_LOCAL)
            mem_type(MemFlags::DEVICE_LOCAL | MemFlags::HOST_VISIBLE | MemFlags::HOST_COHERENT),
            // 2: System memory (non-DEVICE_LOCAL, HOST_VISIBLE | HOST_COHERENT)
            mem_type(MemFlags::HOST_VISIBLE | MemFlags::HOST_COHERENT),
            // 3: Cached system memory
            mem_type(MemFlags::HOST_VISIBLE | MemFlags::HOST_COHERENT | MemFlags::HOST_CACHED),
        ]
    }

    fn unified_gpu_types() -> Vec<vk::MemoryType> {
        vec![
            mem_type(MemFlags::DEVICE_LOCAL),
            mem_type(MemFlags::DEVICE_LOCAL | MemFlags::HOST_VISIBLE | MemFlags::HOST_COHERENT),
            mem_type(
                MemFlags::DEVICE_LOCAL
                    | MemFlags::HOST_VISIBLE
                    | MemFlags::HOST_COHERENT
                    | MemFlags::HOST_CACHED,
            ),
        ]
    }

    fn props_from_types(types: &[vk::MemoryType]) -> vk::PhysicalDeviceMemoryProperties {
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: types.len() as u32,
            memory_heap_count: 1,
            ..Default::default()
        };
        for (i, ty) in types.iter().enumerate() {
            props.memory_types[i] = *ty;
            props.memory_heap_count = props.memory_heap_count.max(ty.heap_index + 1);
        }
        props
    }

    #[test]
    fn export_memory_type_selection_handles_discrete_and_unified_gpus() {
        let discrete = props_from_types(&discrete_gpu_types());
        // DeviceLocal picks type 0 (VRAM) on a discrete GPU.
        assert_eq!(
            select_export_memory_type(&discrete, 0b1111, P2pPlacement::DeviceLocal),
            Some(0)
        );
        // DeviceLocal falls back to first allowed type if no DEVICE_LOCAL bit is allowed.
        assert_eq!(
            select_export_memory_type(&discrete, 0b1100, P2pPlacement::DeviceLocal),
            Some(2)
        );
        // HostSysmem skips DEVICE_LOCAL types (including ReBAR type 1) and picks type 2.
        assert_eq!(
            select_export_memory_type(&discrete, 0b1111, P2pPlacement::HostSysmem),
            Some(2)
        );
        // HostSysmem respects type_bits mask.
        assert_eq!(
            select_export_memory_type(&discrete, 0b1011, P2pPlacement::HostSysmem),
            Some(3)
        );
        // When only DEVICE_LOCAL types are allowed, HostSysmem falls back to the ReBAR
        // HOST_VISIBLE | HOST_COHERENT type (1) and returns None if none is host-coherent.
        assert_eq!(
            select_export_memory_type(&discrete, 0b0011, P2pPlacement::HostSysmem),
            Some(1)
        );
        assert_eq!(
            select_export_memory_type(&discrete, 0b0001, P2pPlacement::HostSysmem),
            None
        );

        // Unified GPU: every type is DEVICE_LOCAL -> HostSysmem falls back to the first
        // HOST_VISIBLE | HOST_COHERENT type (1), while DeviceLocal picks type 0.
        let unified = props_from_types(&unified_gpu_types());
        assert_eq!(
            select_export_memory_type(&unified, 0b111, P2pPlacement::DeviceLocal),
            Some(0)
        );
        assert_eq!(
            select_export_memory_type(&unified, 0b111, P2pPlacement::HostSysmem),
            Some(1)
        );
        assert_eq!(
            select_export_memory_type(&unified, 0b001, P2pPlacement::HostSysmem),
            None
        );
    }

    #[test]
    fn host_sysmem_export_skips_feature_gated_memory_types() {
        let hv_hc = MemFlags::HOST_VISIBLE | MemFlags::HOST_COHERENT;
        for flag in [MemFlags::PROTECTED, MemFlags::DEVICE_COHERENT_AMD] {
            let props = props_from_types(&[
                mem_type(hv_hc | flag),
                mem_type(MemFlags::DEVICE_LOCAL | hv_hc),
                mem_type(hv_hc),
            ]);
            assert_eq!(
                select_export_memory_type(&props, 0b111, P2pPlacement::HostSysmem),
                Some(2),
                "{flag:?}"
            );
            assert_eq!(
                select_export_memory_type(&props, 0b001, P2pPlacement::HostSysmem),
                None,
                "{flag:?}"
            );

            let uma_props = props_from_types(&[
                mem_type(MemFlags::DEVICE_LOCAL | hv_hc | flag),
                mem_type(MemFlags::DEVICE_LOCAL | hv_hc),
            ]);
            assert_eq!(
                select_export_memory_type(&uma_props, 0b11, P2pPlacement::HostSysmem),
                Some(1),
                "{flag:?}"
            );
            assert_eq!(
                select_export_memory_type(&uma_props, 0b01, P2pPlacement::HostSysmem),
                None,
                "{flag:?}"
            );
        }

        // `VK_MEMORY_HEAP_TILE_MEMORY_BIT_QCOM` (bit 3) is also skipped via heapr_vulkan.
        let mut tile_props = props_from_types(&[
            vk::MemoryType {
                property_flags: hv_hc,
                heap_index: 0,
            },
            vk::MemoryType {
                property_flags: MemFlags::DEVICE_LOCAL | hv_hc,
                heap_index: 1,
            },
            vk::MemoryType {
                property_flags: hv_hc,
                heap_index: 1,
            },
        ]);
        tile_props.memory_heaps[0].flags = vk::MemoryHeapFlags::from_raw(1 << 3);
        assert_eq!(
            select_export_memory_type(&tile_props, 0b111, P2pPlacement::HostSysmem),
            Some(2)
        );
        assert_eq!(
            select_export_memory_type(&tile_props, 0b001, P2pPlacement::HostSysmem),
            None
        );
        assert_eq!(
            select_export_memory_type(&tile_props, 0b011, P2pPlacement::HostSysmem),
            Some(1)
        );
    }

    #[test]
    fn dmabuf_import_tries_exporter_type_then_remaining_allowed_bits() {
        let discrete = discrete_gpu_types();
        assert_eq!(
            import_memory_type_candidates(
                0,
                0,
                P2pHandleType::DmaBuf,
                P2pPlacement::DeviceLocal,
                &discrete,
            ),
            Vec::<u32>::new()
        );
        // ANV/xe case (DeviceLocal): exporter used type 0, importer reports types 0, 1, 2 allowed.
        assert_eq!(
            import_memory_type_candidates(
                0b111,
                0,
                P2pHandleType::DmaBuf,
                P2pPlacement::DeviceLocal,
                &discrete,
            ),
            vec![0, 1, 2]
        );
        // Exporter type 0 not in allowed set: try the allowed types in ascending order.
        assert_eq!(
            import_memory_type_candidates(
                0b110,
                0,
                P2pHandleType::DmaBuf,
                P2pPlacement::DeviceLocal,
                &discrete,
            ),
            vec![1, 2]
        );
        // Non-zero exporter type in allowed set goes first, then the rest.
        assert_eq!(
            import_memory_type_candidates(
                0b1011,
                3,
                P2pHandleType::DmaBuf,
                P2pPlacement::DeviceLocal,
                &discrete,
            ),
            vec![3, 0, 1]
        );
        // OpaqueFd keeps only the single preferred/fallback type.
        assert_eq!(
            import_memory_type_candidates(
                0b111,
                1,
                P2pHandleType::OpaqueFd,
                P2pPlacement::DeviceLocal,
                &discrete,
            ),
            vec![1]
        );
        assert_eq!(
            import_memory_type_candidates(
                0b110,
                0,
                P2pHandleType::OpaqueFd,
                P2pPlacement::DeviceLocal,
                &discrete,
            ),
            vec![1]
        );
    }

    #[test]
    fn dmabuf_host_sysmem_import_prefers_non_device_local_host_visible_types() {
        let discrete = discrete_gpu_types();
        // Identical cards: exporter used type 2 (HostSysmem), importer allows all 4 types.
        // Prefers exporter's sysmem type 2, then other sysmem type 3, then remaining [0, 1].
        assert_eq!(
            import_memory_type_candidates(
                0b1111,
                2,
                P2pHandleType::DmaBuf,
                P2pPlacement::HostSysmem,
                &discrete,
            ),
            vec![2, 3, 0, 1]
        );
        // Exporter used cached sysmem type 3: prefers 3 first, then 2, then remaining [0, 1].
        assert_eq!(
            import_memory_type_candidates(
                0b1111,
                3,
                P2pHandleType::DmaBuf,
                P2pPlacement::HostSysmem,
                &discrete,
            ),
            vec![3, 2, 0, 1]
        );
        // Asymmetric type numbering: exporter used type 1 (which is DEVICE_LOCAL on importer),
        // importer's sysmem types are 2 and 3 -> tries 2, 3 first, then exporter type 1, then 0.
        assert_eq!(
            import_memory_type_candidates(
                0b1111,
                1,
                P2pHandleType::DmaBuf,
                P2pPlacement::HostSysmem,
                &discrete,
            ),
            vec![2, 3, 1, 0]
        );
    }

    #[test]
    fn an_import_across_drivers_is_refused() {
        let (radv, nvidia, anv) = (
            Some(DriverId::MESA_RADV),
            Some(DriverId::NVIDIA_PROPRIETARY),
            Some(DriverId::INTEL_OPEN_SOURCE_MESA),
        );
        import_same_driver(radv, radv).expect("one driver shares");
        let err = import_same_driver(nvidia, anv)
            .expect_err("NVIDIA to ANV is refused")
            .to_string();
        assert!(
            err.contains("NVIDIA_PROPRIETARY") && err.contains("INTEL_OPEN_SOURCE_MESA"),
            "{err}"
        );
        import_same_driver(anv, nvidia).expect_err("ANV to NVIDIA is refused");
        import_same_driver(None, None).expect_err("an unreported driver is not known to match");
        import_same_driver(radv, None).expect_err("nor is one side unreported");
    }

    #[test]
    fn an_import_smaller_than_the_importers_requirement_is_refused() {
        import_fits(4096, 4096).expect("an exact fit binds");
        import_fits(256, 4096).expect("a larger allocation binds");
        let err = import_fits(8192, 4096)
            .expect_err("too small to bind")
            .to_string();
        assert!(err.contains("8192") && err.contains("4096"), "{err}");
    }

    /// A P2P export, and an import of it on the same device, are each a live `VkDeviceMemory` that
    /// `device_memory_allocations` counts until its buffer drops. Skipped where the device has no
    /// fd export (it is Linux-only), and where the driver refuses a same-device import.
    #[test]
    #[ignore = "requires a Vulkan GPU with VK_KHR_external_memory_fd"]
    fn a_p2p_export_and_import_are_counted_until_they_drop() {
        let Some(be) = infr_testkit::gpu_or_skip(crate::VulkanBackend::new()) else {
            return;
        };
        let handle = super::P2pHandleType::OpaqueFd;
        if !be.p2p_supported(handle) {
            infr_testkit::note_skip(&"no VK_KHR_external_memory_fd on this device");
            return;
        }
        let before = be.device_memory_allocations();
        let export = be.p2p_export(1 << 20, handle).expect("export");
        assert_eq!(be.device_memory_allocations(), before + 1, "the export");
        match be.p2p_import(&export) {
            Ok(import) => {
                assert_eq!(be.device_memory_allocations(), before + 2, "and the import");
                drop(import);
                assert_eq!(be.device_memory_allocations(), before + 1, "its drop");
            }
            Err(e) => eprintln!("note: the same-device import was refused: {e}"),
        }
        drop(export);
        assert_eq!(be.device_memory_allocations(), before, "the export's drop");
    }
}
