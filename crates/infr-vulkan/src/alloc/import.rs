//! Host-pointer import through `VK_EXT_external_memory_host`.
//!
//! Shared between the production zero-copy weight import path (`Backend::import_weight` under
//! `memory.placement=system`) and the unified-memory probe (`uma_probe`).

use super::*;

/// AMD-only memory property bits: allocating such a type requires `deviceCoherentMemory`, which
/// this backend does not enable, so neither production host imports nor the memory probes may
/// select one.
pub const AMD_BITS: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD.as_raw()
        | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD.as_raw(),
);

/// The largest buffer `sh`'s device creates (`maxBufferSize`), or `u64::MAX` where the device
/// reports no such limit (below Vulkan 1.3 and without `VK_KHR_maintenance4`).
pub fn max_buffer_size(sh: &VulkanShared) -> u64 {
    // SAFETY: the physical device was enumerated from this live instance.
    let api = unsafe {
        sh.instance
            .get_physical_device_properties(sh.physical_device)
    }
    .api_version;
    // SAFETY: as above.
    let exts = unsafe {
        sh.instance
            .enumerate_device_extension_properties(sh.physical_device)
    }
    .unwrap_or_default();
    let has_ext = exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::maintenance4::NAME));
    if !crate::caps::feature_exposed(api, vk::API_VERSION_1_3, has_ext) {
        return u64::MAX;
    }
    let mut limits = vk::PhysicalDeviceMaintenance4Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut limits);
    // SAFETY: the physical device was enumerated from this live instance and exposes the
    // chained struct (checked above), and `p2` with it outlives the call.
    unsafe {
        sh.instance
            .get_physical_device_properties2(sh.physical_device, &mut p2)
    };
    limits.max_buffer_size
}

/// The usage flags of every buffer backed by imported host memory.
fn import_usage() -> vk::BufferUsageFlags {
    BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
}

/// `minImportedHostPointerAlignment`, or `None` when the device did not enable
/// `VK_EXT_external_memory_host`.
pub fn import_alignment(sh: &VulkanShared) -> Option<usize> {
    if !sh.external_memory_host {
        return None;
    }
    let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
    // SAFETY: the physical device was enumerated from this live instance, the extension is
    // enabled (checked above), and `p2` with the chained struct outlives the call.
    unsafe {
        sh.instance
            .get_physical_device_properties2(sh.physical_device, &mut p2)
    };
    let align = host.min_imported_host_pointer_alignment as usize;
    (align > 0).then_some(align)
}

/// The memory-type bits a device-addressed storage buffer accepts on this device.
fn buffer_type_bits(sh: &VulkanShared) -> Result<u32> {
    let ci = vk::BufferCreateInfo::default()
        .size(4096)
        .usage(import_usage())
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: the device is live and `ci` outlives the call. The buffer is never bound or used,
    // and is destroyed once, here.
    unsafe {
        let buffer = sh
            .device
            .create_buffer(&ci, None)
            .map_err(|e| be(format!("import probe create_buffer: {e}")))?;
        let bits = sh
            .device
            .get_buffer_memory_requirements(buffer)
            .memory_type_bits;
        sh.device.destroy_buffer(buffer, None);
        Ok(bits)
    }
}

/// Pure alignment, non-empty, BDA addressing-unit, and `maxBufferSize` guard for a host-pointer
/// import.
fn validate_import_range(ptr_addr: usize, len: usize, align: usize, max_buffer: u64) -> bool {
    len > 0
        && align > 0
        && (len as u64) < BDA_ADDRESSING_UNIT_MAX
        && ptr_addr.is_multiple_of(align)
        && len.is_multiple_of(align)
        && len as u64 <= max_buffer
}

/// Pick the best memory type for a host-pointer import from `type_bits`:
/// filters out [`AMD_BITS`], prefers uncached `HOST_VISIBLE | HOST_COHERENT` (without
/// `HOST_CACHED`), then `HOST_VISIBLE | HOST_COHERENT` (with `HOST_CACHED`), then any remaining
/// non-AMD type in `type_bits`.
fn select_import_memory_type(
    mp: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    use vk::MemoryPropertyFlags as F;
    let types = reported_types(mp);
    let eligible =
        |i: usize| type_bits & (1u32 << i) != 0 && !types[i].property_flags.intersects(AMD_BITS);
    let hv_hc = F::HOST_VISIBLE | F::HOST_COHERENT;
    (0..types.len())
        .find(|&i| {
            eligible(i)
                && types[i].property_flags.contains(hv_hc)
                && !types[i].property_flags.contains(F::HOST_CACHED)
        })
        .or_else(|| {
            (0..types.len()).find(|&i| eligible(i) && types[i].property_flags.contains(hv_hc))
        })
        .or_else(|| (0..types.len()).find(|&i| eligible(i)))
        .map(|i| i as u32)
}

/// A host-pointer handle type that one backend's device imports memory with for a buffer of
/// [`import_usage`], with the limits an import is held to. Only [`ImportHandle::query`] makes
/// one, so holding it means that device enabled `VK_EXT_external_memory_host`.
#[derive(Clone, Copy)]
pub struct ImportHandle<'b> {
    be: &'b VulkanBackend,
    flags: vk::ExternalMemoryHandleTypeFlags,
    align: usize,
    max_buffer: u64,
    buffer_types: u32,
    mp: vk::PhysicalDeviceMemoryProperties,
}

impl<'b> ImportHandle<'b> {
    /// Query whether `be`'s device imports `flags` for a storage buffer without requiring a
    /// dedicated allocation.
    pub(crate) fn query(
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
        // SAFETY: the physical device was enumerated from this live instance, the extension that
        // defines the host handle types is enabled (checked above), and `info` and `props`
        // outlive the call.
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
        let Ok(buffer_types) = buffer_type_bits(sh) else {
            return Err("failed to query storage buffer memory requirements");
        };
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
            buffer_types,
            mp,
        })
    }

    #[cfg(test)]
    pub(crate) fn backend(self) -> &'b VulkanBackend {
        self.be
    }

    #[cfg(test)]
    pub(crate) fn flags(self) -> vk::ExternalMemoryHandleTypeFlags {
        self.flags
    }

    pub(crate) fn align(self) -> usize {
        self.align
    }

    pub(crate) fn max_buffer(self) -> u64 {
        self.max_buffer
    }

    pub(crate) fn mp(self) -> vk::PhysicalDeviceMemoryProperties {
        self.mp
    }

    /// Ask the driver which storage-buffer-compatible memory types it accepts `ptr` in.
    ///
    /// # Safety
    ///
    /// `ptr` must point to a live, mapped host allocation when aligned to [`Self::align`].
    pub(crate) unsafe fn query_host_pointer_types(
        self,
        ptr: *const u8,
    ) -> std::result::Result<u32, String> {
        let sh = &self.be.shared;
        if !(ptr as usize).is_multiple_of(self.align) {
            return Err(format!(
                "{ptr:?} is not aligned to the import's {} bytes",
                self.align
            ));
        }
        let ext = ash::ext::external_memory_host::Device::new(sh.instance, &sh.device);
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: the device is live and enabled the extension, `self.flags` is a host pointer's
        // handle type (`ImportHandle::query`), `ptr` is aligned to `self.align` (checked above)
        // and mapped (caller's safety contract), and `hp` outlives the call.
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
            return Err(be(why).to_string());
        }
        Ok(hp.memory_type_bits & self.buffer_types)
    }

    /// Create a device-addressed storage buffer, import `[ptr, ptr + len)` into `ty`, bind it,
    /// and return `(buffer, memory, device_addr)`. Cleans up every local handle on error.
    ///
    /// # Safety
    ///
    /// `[ptr, ptr + len)` must stay mapped and readable at the same address for the lifetime of
    /// the returned `vk::DeviceMemory`, `ptr` must be aligned to [`Self::align`], and `ty` must
    /// have been returned by [`Self::query_host_pointer_types`] for `ptr` on this device.
    pub(crate) unsafe fn import_raw(
        self,
        ptr: *const u8,
        len: usize,
        ty: u32,
    ) -> std::result::Result<(vk::Buffer, vk::DeviceMemory, u64), String> {
        let sh = &self.be.shared;
        let types = reported_types(&self.mp);
        if ty as usize >= types.len() {
            return Err(format!("type {ty} is out of range"));
        }
        let memory_type = types[ty as usize];
        // Such a type needs the `deviceCoherentMemory` feature, which is not enabled.
        if memory_type.property_flags.intersects(AMD_BITS) {
            return Err(format!("type {ty} is AMD-only"));
        }
        if len == 0 || !len.is_multiple_of(self.align) {
            return Err(format!(
                "{len} bytes are not a multiple of the import's {}",
                self.align
            ));
        }
        if len as u64 > self.max_buffer {
            return Err(format!(
                "{len} bytes are over the device's maxBufferSize {}",
                self.max_buffer
            ));
        }
        let heaps = reported_heaps(&self.mp);
        let Some(heap) = heaps.get(memory_type.heap_index as usize) else {
            return Err(format!("type {ty} has invalid heap index"));
        };
        if len as u64 > heap.size {
            return Err(format!(
                "{len} bytes are over type {ty}'s heap of {}",
                heap.size
            ));
        }
        let mut ext_ci = vk::ExternalMemoryBufferCreateInfo::default().handle_types(self.flags);
        let ci = vk::BufferCreateInfo::default()
            .size(len as u64)
            .usage(import_usage())
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_ci);
        // SAFETY: the device is live, `ci` with its chain outlives the call, `len` is non-zero
        // and within `maxBufferSize`, and `self.flags` is importable for this usage.
        let buffer = match unsafe { sh.device.create_buffer(&ci, None) } {
            Ok(b) => b,
            Err(e) => return Err(format!("create_buffer: {e}")),
        };
        // SAFETY: `buffer` was just created on this device.
        let req = unsafe { sh.device.get_buffer_memory_requirements(buffer) };
        let destroy = || {
            // SAFETY: no submission has used `buffer`, and every error branch returns after this.
            unsafe { sh.device.destroy_buffer(buffer, None) };
        };
        if req.memory_type_bits & (1 << ty) == 0 || req.size > len as u64 {
            destroy();
            return Err(format!("type {ty} or {} bytes refused", req.size));
        }
        let mut imp = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(self.flags)
            .host_pointer(ptr.cast_mut().cast());
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(len as u64)
            .memory_type_index(ty)
            .push_next(&mut imp)
            .push_next(&mut flags);
        // SAFETY: the device is live, `ai` with its chain outlives the call, `ptr` and `len` are
        // aligned to `self.align`, `len` fits `ty`'s heap, `ty` is non-AMD and accepted for `ptr`
        // (caller's safety contract), and the caller keeps `[ptr, ptr + len)` mapped while the
        // returned `vk::DeviceMemory` lives.
        let memory = match unsafe { sh.device.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(e) => {
                destroy();
                return Err(format!("allocate_memory(import, type {ty}): {e}"));
            }
        };
        // SAFETY: `buffer` has no memory yet, and `memory` matches its type and size requirements.
        if let Err(e) = unsafe { sh.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: nothing uses `memory`; freed once here.
            unsafe { sh.device.free_memory(memory, None) };
            destroy();
            return Err(format!("bind_buffer_memory: {e}"));
        }
        // SAFETY: `buffer` is bound, created with `SHADER_DEVICE_ADDRESS` in memory allocated
        // with `DEVICE_ADDRESS`, and this backend requires `bufferDeviceAddress`.
        let addr = unsafe {
            sh.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        Ok((buffer, memory, addr))
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Attempt to import a read-only host weight mapping directly via
    /// `VK_EXT_external_memory_host` under `memory.placement=system`. Returns `Ok(None)` on any
    /// guard or Vulkan refusal so the caller falls back cleanly to allocate + upload.
    pub(crate) fn import_weight_impl(
        &self,
        bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    ) -> Result<Option<Box<dyn Buffer>>> {
        self.shared.live()?;
        if !self.system_placement() || !self.shared.external_memory_host {
            return Ok(None);
        }
        if self.shared.read_only_import_ok.get() == Some(&false) {
            return Ok(None);
        }
        let Ok(handle) =
            ImportHandle::query(self, vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
        else {
            return Ok(None);
        };
        let slice = (*bytes).as_ref();
        let (ptr, len) = (slice.as_ptr(), slice.len());
        if !validate_import_range(ptr as usize, len, handle.align(), handle.max_buffer()) {
            return Ok(None);
        }
        if admit_memory_allocation(
            self.device_memory_allocations(),
            self.shared.max_memory_allocations,
        )
        .is_err()
        {
            return Ok(None);
        }
        // SAFETY: `bytes` is alive and pinned by the `Arc`, and `ptr` is aligned to
        // `handle.align()` (checked by `validate_import_range`).
        let Ok(type_bits) = (unsafe { handle.query_host_pointer_types(ptr) }) else {
            return Ok(None);
        };
        let mp = handle.mp();
        let Some(ty) = select_import_memory_type(&mp, type_bits) else {
            return Ok(None);
        };
        let heap_idx = mp.memory_types[ty as usize].heap_index as usize;
        let Some(heap) = reported_heaps(&mp).get(heap_idx) else {
            return Ok(None);
        };
        if len as u64 > heap.size {
            return Ok(None);
        }
        let req = vk::MemoryRequirements {
            size: len as u64,
            alignment: handle.align() as u64,
            memory_type_bits: type_bits,
        };
        if !self.primary_heap_fits(ty, &req) {
            return Ok(None);
        }
        // One-time read-only safety check on a throwaway backend: only reached when
        // `vkGetMemoryHostPointerPropertiesEXT` accepts the mapping (never reached on RADV for
        // read-only file mappings, which fail the query above with zero throwaway cost).
        let safe = *self
            .shared
            .read_only_import_ok
            .get_or_init(|| self.probe_read_only_import(&bytes));
        if !safe {
            return Ok(None);
        }
        // SAFETY: `ptr` and `len` are aligned to `handle.align()`, `ty` came from
        // `query_host_pointer_types(ptr)` on this device, and `Backing::Imported` owns `bytes`
        // until after `vkDestroyBuffer` and `vkFreeMemory` complete (or leaks `bytes` if
        // poisoned).
        let Ok((buffer, memory, addr)) = (unsafe { handle.import_raw(ptr, len, ty) }) else {
            return Ok(None);
        };
        self.shared
            .raw_memory_allocations
            .fetch_add(1, Ordering::Relaxed);
        self.shared.memory_plan.charge(ty, len as u64);
        if let Some(pb) = self
            .shared
            .weight_pb
            .lock()
            .expect("weight_pb lock poisoned")
            .as_ref()
        {
            pb.inc(len as u64);
        }
        let buf = VkBuffer {
            shared: Arc::clone(&self.shared),
            buffer,
            backing: Backing::Imported {
                memory,
                mem_type: ty,
                host: ManuallyDrop::new(bytes),
            },
            size: len,
            mem_size: len as u64,
            location: Location::GpuOnly,
            sub_offset: 0,
            own_addr: Some(addr),
            act_bytes: 0,
            non_coherent: None,
            pace: crate::pacing::PaceCell::default(),
        };
        Ok(Some(Box::new(buf)))
    }

    /// Verify on a throwaway backend (with disk pipeline caching disabled) that importing a
    /// prefix of `bytes` and reading it on the GPU completes without losing the device or
    /// corrupting bytes. Guards against drivers such as Mesa ANV that accept `vkAllocateMemory`
    /// on a read-only file mapping and lose the device on the next submit.
    /// Known issue: docs/known-issues.md,
    /// "ANV loses the device after importing a read-only file mapping".
    fn probe_read_only_import(&self, bytes: &Arc<dyn AsRef<[u8]> + Send + Sync>) -> bool {
        let mut cfg = (*self.cfg).clone();
        cfg.kernels.vulkan.pipeline_cache_disk = false;
        let Ok(trial) = Self::new_with(Arc::new(cfg)) else {
            return false;
        };
        if trial.shared.physical_device != self.shared.physical_device {
            return false;
        }
        let Ok(handle) = ImportHandle::query(
            &trial,
            vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
        ) else {
            return false;
        };
        let slice = (**bytes).as_ref();
        let probe_len = slice.len().min(handle.align());
        if !validate_import_range(
            slice.as_ptr() as usize,
            probe_len,
            handle.align(),
            handle.max_buffer(),
        ) {
            return false;
        }
        // SAFETY: `bytes` is alive for the duration of this call and `slice.as_ptr()` is aligned.
        let Ok(type_bits) = (unsafe { handle.query_host_pointer_types(slice.as_ptr()) }) else {
            return false;
        };
        let Some(ty) = select_import_memory_type(&handle.mp(), type_bits) else {
            return false;
        };
        // SAFETY: `slice.as_ptr()` and `probe_len` are aligned, `ty` is from
        // `query_host_pointer_types` on `trial`, and `imported` keeps a clone of `bytes` alive
        // until after `trial` destroys the buffer and frees `memory` (or leaks on poison).
        let Ok((buffer, memory, addr)) =
            (unsafe { handle.import_raw(slice.as_ptr(), probe_len, ty) })
        else {
            return false;
        };
        trial
            .shared
            .raw_memory_allocations
            .fetch_add(1, Ordering::Relaxed);
        trial.shared.memory_plan.charge(ty, probe_len as u64);
        let imported = VkBuffer {
            shared: Arc::clone(&trial.shared),
            buffer,
            backing: Backing::Imported {
                memory,
                mem_type: ty,
                host: ManuallyDrop::new(Arc::clone(bytes)),
            },
            size: probe_len,
            mem_size: probe_len as u64,
            location: Location::GpuOnly,
            sub_offset: 0,
            own_addr: Some(addr),
            act_bytes: 0,
            non_coherent: None,
            pace: crate::pacing::PaceCell::default(),
        };
        let Ok(readback) = trial.alloc(probe_len, BufferUsage::Readback) else {
            return false;
        };
        if trial
            .copy_buffer(&imported, readback.as_ref(), probe_len)
            .is_err()
        {
            return false;
        }
        let mut got = vec![0u8; probe_len];
        if trial.download(readback.as_ref(), &mut got).is_err() {
            return false;
        }
        got == slice[..probe_len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_range_guards_reject_zero_misaligned_and_oversize() {
        let align = 4096usize;
        let max_buf = 1u64 << 30;
        assert!(validate_import_range(0x10000, 4096, align, max_buf));
        assert!(validate_import_range(0x10000, 1 << 20, align, max_buf));
        assert!(
            !validate_import_range(0x10000, 0, align, max_buf),
            "zero len"
        );
        assert!(
            !validate_import_range(0x10000, 4096, 0, max_buf),
            "zero align"
        );
        assert!(
            !validate_import_range(0x10001, 4096, align, max_buf),
            "misaligned ptr"
        );
        assert!(
            !validate_import_range(0x10000, 4097, align, max_buf),
            "misaligned len"
        );
        assert!(
            !validate_import_range(0x10000, (max_buf as usize) + 4096, align, max_buf),
            "past maxBufferSize"
        );
        assert!(
            !validate_import_range(0x10000, BDA_ADDRESSING_UNIT_MAX as usize, align, u64::MAX),
            "at BDA addressing unit cap"
        );
    }

    #[test]
    fn import_memory_type_filters_amd_bits_and_prefers_uncached() {
        use vk::MemoryPropertyFlags as F;
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 5,
            memory_heap_count: 2,
            ..Default::default()
        };
        mp.memory_types[0] = vk::MemoryType {
            property_flags: F::HOST_VISIBLE | F::HOST_COHERENT | AMD_BITS,
            heap_index: 1,
        };
        mp.memory_types[1] = vk::MemoryType {
            property_flags: F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
            heap_index: 1,
        };
        mp.memory_types[2] = vk::MemoryType {
            property_flags: F::HOST_VISIBLE | F::HOST_COHERENT,
            heap_index: 1,
        };
        mp.memory_types[3] = vk::MemoryType {
            property_flags: F::DEVICE_LOCAL,
            heap_index: 0,
        };
        mp.memory_types[4] = vk::MemoryType {
            property_flags: F::HOST_VISIBLE | F::DEVICE_UNCACHED_AMD,
            heap_index: 1,
        };

        // AMD-only types 0 and 4 are skipped; uncached HV|HC (type 2) beats cached HV|HC (type 1).
        assert_eq!(select_import_memory_type(&mp, 0b1_1111), Some(2));
        // Without type 2, falls back to cached HV|HC (type 1), still skipping AMD type 0.
        assert_eq!(select_import_memory_type(&mp, 0b1_1011), Some(1));
        // Only AMD types available -> None.
        assert_eq!(select_import_memory_type(&mp, 0b1_0001), None);
        // Empty mask -> None.
        assert_eq!(select_import_memory_type(&mp, 0), None);
    }

    #[test]
    fn vk_buffer_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<VkBuffer>();
    }
}
