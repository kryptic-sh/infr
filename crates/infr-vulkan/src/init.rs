//! Building a backend on one device.

use super::*;

/// Device features the kernels rely on with no fallback: `shaderInt8` for the int8 arithmetic in
/// the quantized kernels, and `computeFullSubgroups` for the `REQUIRE_FULL_SUBGROUPS` flag every
/// subgroup-pinned pipeline is created with (`ops::try_make_compute_kernel`). A device without one
/// is refused here, naming the feature, rather than failing `create_device` or pipeline creation.
pub(crate) fn check_required_features(
    shader_int8: bool,
    compute_full_subgroups: bool,
) -> Result<()> {
    for (have, name) in [
        (shader_int8, "shaderInt8"),
        (compute_full_subgroups, "computeFullSubgroups"),
    ] {
        if !have {
            return Err(be(format!(
                "infr's Vulkan backend requires the {name} device feature, which this device does \
                 not report — falling back to another backend"
            )));
        }
    }
    Ok(())
}

/// Why a device is refused for lacking the device-address path: below Vulkan 1.1 the pool cannot
/// chain `VkMemoryAllocateFlagsInfo` (core in 1.1) into its allocations, whatever the feature
/// says; from 1.1 up it is the `bufferDeviceAddress` feature that is missing.
pub(crate) fn device_address_refusal(name: &str, api_version: u32) -> String {
    let (major, minor, patch) = (
        vk::api_version_major(api_version),
        vk::api_version_minor(api_version),
        vk::api_version_patch(api_version),
    );
    if api_version < vk::API_VERSION_1_1 {
        format!(
            "this GPU/driver reports Vulkan {major}.{minor}.{patch}, and infr's device-address \
             path (the paged-MoE arena and the pool's memory blocks) requires Vulkan 1.1 or \
             later — {name}; update the driver or use a newer device."
        )
    } else {
        format!(
            "this GPU/driver does not support bufferDeviceAddress (the 64-bit shader address \
             space), which infr's paged-MoE arena requires — {name} / Vulkan \
             {major}.{minor}.{patch}. bufferDeviceAddress is core in Vulkan 1.2; update the \
             driver or use a device that exposes it."
        )
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// **The real constructor.** Build a backend on the default device, reading every
    /// construction-time knob — device pick, capability masking, subgroup preference, the submit
    /// splitter, the VRAM guard, the pipeline-cache and pager diagnostics — from `cfg` instead of
    /// the process environment. The `Arc` is held for the backend's whole life and borrowed
    /// (never cloned) at each read site.
    ///
    /// Device pick: `cfg.device.dev` (`INFR_DEV`) if it names a `VulkanN`, else the first discrete
    /// GPU, else device 0, all counted in the process's first device listing and found again by
    /// UUID: a GPU that has left the enumeration since is an error, never another device. See
    /// [`new_on_with`](Self::new_on_with) to pin a SPECIFIC index.
    pub fn new_with(cfg: Arc<Config>) -> Result<Self> {
        Self::new_selected(None, cfg)
    }

    /// [`new_with`](Self::new_with) pinned to physical-device `index`. See
    /// [`new_on`](Self::new_on) for the index semantics.
    pub fn new_on_with(index: usize, cfg: Arc<Config>) -> Result<Self> {
        Self::new_selected(Some(index), cfg)
    }

    /// Default-device constructor for callers that have no [`Config`] to hand in — this crate's own
    /// `#[cfg(test)]` GPU tests and external library users. Resolves `Default` < environment once
    /// ([`Config::load_from_env`], so `INFR_SUBMIT_DISPATCHES` / the device lists / `INFR_TUNE` /
    /// a malformed number reject a bad value LOUDLY here) and forwards to
    /// [`new_with`](Self::new_with). Every caller inside `infr-llama` and `infr-cli` passes its own
    /// `Arc<Config>` instead.
    pub fn new() -> Result<Self> {
        Self::new_with(Self::cfg_from_env()?)
    }

    /// Construct a backend pinned to physical-device `index` (enumeration order, matching
    /// [`enumerate_devices`](Self::enumerate_devices) and `INFR_DEV=VulkanN`), IGNORING the
    /// `device.dev` spec and the discrete-default rule. Like `INFR_DEV=VulkanN`, the index names the
    /// device that held it in this process's first listing: a later call binds that device by
    /// UUID or fails, never a device that has since taken its position. This is the multi-device
    /// foundation: two backends built with different indices can be held live simultaneously (each
    /// owns its own logical device + allocator, on the process's one shared instance), enabling
    /// later tensor/expert-parallel slices. An out-of-range `index` is a hard error, never a silent
    /// fallback.
    ///
    /// The environment-sourced twin of [`new_on_with`](Self::new_on_with); see [`new`](Self::new).
    pub fn new_on(index: usize) -> Result<Self> {
        Self::new_on_with(index, Self::cfg_from_env()?)
    }

    /// `Default` < environment, for the [`new`](Self::new)/[`new_on`](Self::new_on)/
    /// [`enumerate_devices_from_env`](Self::enumerate_devices_from_env) entry points that are handed
    /// no `Config`.
    ///
    /// No file layer — these knobs were env-only, and a second diagnostics banner would print.
    pub(crate) fn cfg_from_env() -> Result<Arc<Config>> {
        Config::load_from_env()
            .map(Arc::new)
            .map_err(|e| be(e.to_string()))
    }

    fn new_selected(explicit_index: Option<usize>, cfg: Arc<Config>) -> Result<Self> {
        // Apple: the Vulkan backend is DELIBERATELY unsupported (the only Vulkan on Apple is
        // MoltenVK, which lacks features this backend depends on — e.g. `bufferDeviceAddress` for
        // the paged MoE arena — and is slower than talking to Metal directly). infr ships a NATIVE
        // Metal backend for Apple GPUs. The `?` on a runtime `Result` here does NOT trip
        // `unreachable_code`, so the Vulkan body below still compiles clean on macOS (it is simply
        // never reached). See `reject_on_apple`.
        Self::reject_on_apple()?;

        // Every knob below is resolved ONCE, here, from the caller's config — the construction-time
        // tier. Borrowed, never cloned (R6); `cfg` itself moves onto the backend at the bottom of
        // this function.
        let vkcfg = &cfg.kernels.vulkan;
        check_vram_limit(vkcfg.vram_limit)?;
        let gpu_wait_timeout_ms =
            gpu_wait::checked_timeout_ms(cfg.device.gpu_wait_timeout_ms).map_err(be)?;

        // ── instance: the process's, shared (see `SharedVk`) ───────────────────
        let SharedVk { entry, instance } = shared_vk()?;

        // RAII cleanup for the partially-built device. `ash::Device` has NO `Drop` (only
        // `VulkanShared::Drop` frees it), so every `Err`/`?` return below `create_device` would
        // otherwise leak the `VkDevice`, command pool, and `VkPipelineCache` (and leave the
        // `.seeded.*` wipe tripwire armed) for the whole process life. That is a RECOVERABLE path
        // (the seam catches the `Err` and falls back to CPU), so the leak is permanent per launch:
        // the subgroup-32 rejection, the `INFR_SUBMIT_DISPATCHES` env guard, `!has_bda`, a failed
        // `create_command_pool`, allocator build, or `GpuWait::new` all return here. The instance
        // is the process's and is never destroyed here. Holds independent handle CLONES (ash
        // handles are trivially copyable and their `Drop` is a no-op), so the success path — which
        // transfers `pcache` out and DISARMS this just before the originals move into
        // `VulkanShared` — never double-frees.
        struct DeviceCleanup {
            device: Option<ash::Device>,
            pool: vk::CommandPool,
            pipeline_cache: vk::PipelineCache,
            pcache: Option<crate::pcache::PcachePersist>,
            armed: bool,
        }
        impl Drop for DeviceCleanup {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                if let Some(pc) = &self.pcache {
                    pc.disarm();
                }
                if let Some(device) = &self.device {
                    unsafe {
                        if self.pipeline_cache != vk::PipelineCache::null() {
                            device.destroy_pipeline_cache(self.pipeline_cache, None);
                        }
                        if self.pool != vk::CommandPool::null() {
                            device.destroy_command_pool(self.pool, None);
                        }
                        device.destroy_device(None);
                    }
                }
            }
        }
        let mut cleanup = DeviceCleanup {
            device: None,
            pool: vk::CommandPool::null(),
            pipeline_cache: vk::PipelineCache::null(),
            pcache: None,
            armed: true,
        };

        // ── physical device: `INFR_DEV` if set, else prefer discrete ──────────
        // `INFR_DEV=VulkanN` (set by the CLI's `--dev`) names the Nth GPU of the process's device
        // snapshot: its first listing, one entry per physical GPU and none for a CPU device (see
        // `physical_devices`), meant to match llama.cpp's `--dev VulkanN` naming so the two tools
        // address the same GPU on a multi-GPU box. Unset => the snapshot's first DISCRETE_GPU,
        // else its device 0. Either way the device is found again by UUID in today's listing.
        //
        // An out-of-range / unparseable INFR_DEV is a hard error, NOT a fallback: silently running
        // on a different GPU than the one asked for produces numbers that look plausible and are
        // wrong, which is far worse than refusing to start. So is a snapshot GPU that is gone,
        // even when nothing at all is listed now (see `pick_device`).
        let (pdevices, ids) = Self::physical_devices(instance)?;

        // Make enumeration VISIBLE (the campaign asked for it): one line per physical device at
        // init — index (the `VulkanN` / `INFR_DEV` / `new_on` handle), name, class, device-local
        // heap. Silent-picking one GPU on a multi-GPU box is exactly what hid device selection.
        let snapshot = device_snapshot_cell();
        for (i, pos) in snapshot_positions(device_snapshot(snapshot, &ids), &ids) {
            let (pd, name) = (pdevices[pos], &ids[pos].name);
            let p = unsafe { instance.get_physical_device_properties(pd) };
            let mp = unsafe { instance.get_physical_device_memory_properties(pd) };
            let dev_local: u64 = (0..mp.memory_heap_count as usize)
                .filter(|&h| {
                    mp.memory_heaps[h]
                        .flags
                        .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                })
                .map(|h| mp.memory_heaps[h].size)
                .sum();
            tracing::info!(
                "[infr] vulkan device Vulkan{i}: {name} ({}, {})",
                device_type_str(p.device_type),
                fmt_bytes(dev_local),
            );
        }

        // Explicit index (`new_on`) wins outright and bypasses the env/discrete rule — the
        // multi-device path.
        let (picked, pos) =
            Self::pick_device(snapshot, &ids, explicit_index, cfg.device.dev.as_deref())?;
        let physical_device = pdevices[pos];

        // Fetched once: the selection log, the queue-family choice and the timestamp period all
        // read the same properties.
        let dev_props = unsafe { instance.get_physical_device_properties(physical_device) };

        // Selection log: which of the enumerated devices this backend actually bound.
        tracing::info!(
            "[infr] vulkan: selected Vulkan{picked}={} ({})",
            ids[pos].name,
            device_type_str(dev_props.device_type),
        );

        // ── probe device extensions ────────────────────────────────────────────
        let avail_exts = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .map_err(|e| be(format!("enumerate device extensions: {e}")))?;

        let has_ext = |name: &CStr| -> bool {
            avail_exts
                .iter()
                .any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) == name })
        };

        let chain = crate::caps::ChainSupport::from_device(dev_props.api_version, &has_ext);
        let has_coop_matrix_ext = chain.coopmat;
        let has_16bit_storage_ext = has_ext(c"VK_KHR_16bit_storage");
        let has_8bit_storage_ext = has_ext(c"VK_KHR_8bit_storage");
        let has_sgsize_ext = has_ext(c"VK_EXT_subgroup_size_control");
        let has_f16_int8_ext = has_ext(c"VK_KHR_shader_float16_int8");
        let has_memmodel_ext = has_ext(c"VK_KHR_vulkan_memory_model");
        let has_bda_ext = has_ext(c"VK_KHR_buffer_device_address");
        let has_timeline_ext = has_ext(c"VK_KHR_timeline_semaphore");
        let has_host_reset_ext = has_ext(c"VK_EXT_host_query_reset");
        // Packed i8 (int8) dot (dp4a) — the decode i8 `mmv` accumulate. Promoted to core in Vulkan
        // 1.3, so the extension string is needed only below it (`caps::integer_dot_exposed`); gated
        // on hardware acceleration (`integerDotProduct4x8BitPackedSignedAccelerated`) below so
        // emulated paths stay on float.
        let has_i8_dot_ext = has_ext(c"VK_KHR_shader_integer_dot_product");
        // f8 (== fp8, E4M3/E5M2) storage/convert support. ash 0.38 has no constant for the ext, so
        // match the raw name. Absent on RDNA3 → caps.f8 false.
        let has_f8_ext = has_ext(c"VK_EXT_shader_float8");
        // OCP microscaling types (FP4 E2M1, Blackwell / CDNA4+). ash 0.38 predates this ext.
        let has_ocp_ext = has_ext(c"VK_EXT_shader_ocp_microscaling_types");
        // bf16 (bfloat16) storage/convert/dot. ash 0.38 has no constant for the ext → match the
        // raw name. Absent on RDNA3 → caps.bf16 / caps.bf16_dot false; present on RDNA4/Navi44.
        let has_bf16_ext = has_ext(c"VK_KHR_shader_bfloat16");
        // Hardware cooperative-vector GEMV (`VK_NV_cooperative_vector`, Ada/Blackwell).
        let has_coopvec_ext = has_ext(c"VK_NV_cooperative_vector");
        // Hardware subgroup rotate (`VK_KHR_shader_subgroup_rotate`, promoted to Vulkan 1.4 core).
        // Because this backend creates a Vulkan 1.3 instance, the extension string is still
        // required when enabling the feature struct on the logical device.
        let has_subgroup_rotate_ext = has_ext(c"VK_KHR_shader_subgroup_rotate");
        // …and their FEATURE bits, which ash 0.38 also has no struct for (see `vkext`). Skipped
        // individually (leaving their fields false) unless the matching extension is advertised:
        // chaining a struct a driver does not know is UB.
        let post_ash = unsafe {
            crate::vkext::query_post_ash_features(
                instance,
                physical_device,
                has_bf16_ext,
                has_f8_ext,
                has_ocp_ext,
                has_coopvec_ext,
                has_subgroup_rotate_ext,
            )
        };
        let has_subgroup_ext = has_ext(c"VK_KHR_shader_subgroup_extended_types");
        let has_mem_budget = has_ext(c"VK_EXT_memory_budget");
        // External-memory (host-LESS cross-device P2P): export a buffer's memory as an fd on one
        // device and import it on another so device B reads/writes device A's physical bytes over
        // PCIe with no host bounce (see `p2p.rs`). `VK_KHR_external_memory` is core in Vulkan 1.1
        // (this backend targets 1.3), so the `VkExternalMemoryBufferCreateInfo` /
        // `VkExportMemoryAllocateInfo` / `VkImportMemoryFdInfoKHR` structs need no extension enable —
        // only the fd op extension (`vkGetMemoryFdKHR`/`vkGetMemoryFdPropertiesKHR`) and, for the
        // dma-buf handle type (the cross-GPU-portable one on Linux), `VK_EXT_external_memory_dma_buf`.
        // Both are GATED: a device lacking them simply reports no P2P support (`caps` below), the
        // default single-device path is untouched, and no P2P handle type is offered.
        let has_ext_mem_fd = has_ext(c"VK_KHR_external_memory_fd");
        let has_ext_mem_dma_buf = has_ext(c"VK_EXT_external_memory_dma_buf");
        // Host-pointer import, for the unified-memory placement probe (`uma_probe.rs`) alone: no
        // production path imports host memory, so only a test build enables it.
        let has_ext_mem_host = cfg!(test) && has_ext(c"VK_EXT_external_memory_host");
        // External SEMAPHORE fd — the tensor-parallel all-reduce orders a peer's cross-device read
        // after this device's GPU-side signal with NO host round-trip: export a timeline semaphore as
        // an fd here, import it on the peer, signal a value on this device's submit and wait it on the
        // peer's (see `tp_sem.rs`). `VK_KHR_external_semaphore` is core in Vulkan 1.1, so only the fd
        // op extension needs enabling; the timeline-semaphore feature (core 1.2) is probed + enabled
        // below. GATED: a device lacking either reports no support and the all-reduce falls back to
        // the host fence. `VK_EXT_external_semaphore_fd` uses OPAQUE_FD (same-driver cross-device,
        // which the dGPU+iGPU pair here both being RADV satisfies).
        let has_ext_sem_fd = has_ext(c"VK_KHR_external_semaphore_fd");
        // Lets every dispatch bind its buffers with one `cmd_push_descriptor_set` recorded
        // straight into the command buffer instead of `alloc_set` (pool allocate) +
        // `update_descriptor_sets` (a separate driver call) + `cmd_bind_descriptor_sets` per op —
        // measured as a real per-forward host-side cost at small-m shapes (many-op graphs where
        // GPU busy time is small, so the fixed per-dispatch descriptor churn is a bigger fraction
        // of wall time). Near-universally supported (desktop RADV/NVIDIA/Intel); the pooled path
        // stays as a fallback for drivers that lack it (e.g. some portability/MoltenVK builds).
        // `kernels.vulkan.push_desc = false` (`INFR_NO_PUSH_DESC=1`) forces the pooled-classic
        // fallback even when the extension exists — lets a RADV dev box exercise the code path a
        // driver WITHOUT push descriptors takes (field report: teardown validation findings on
        // Intel Arc/ANV that RADV runs never reproduce because the classic pools are never created
        // here). Test/diagnosis knob only.
        let has_push_descriptor = has_ext(c"VK_KHR_push_descriptor") && vkcfg.push_desc;

        // ── probe features (via VK 1.1 get_physical_device_features2) ─────────
        // Memory model and subgroup-size-control are probed rather than assumed: a portability
        // device (MoltenVK) may lack either, and enabling an unsupported feature fails
        // create_device outright.
        let mut f16_feat = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut storage16_feat = vk::PhysicalDevice16BitStorageFeatures::default();
        let mut storage8_feat = vk::PhysicalDevice8BitStorageFeatures::default();
        let mut memmodel_feat = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        let mut sgsize_feat = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut coopmat_feat = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut intdot_feat = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
        // Buffer-device-address: lets a shader read a buffer via a 64-bit `VkDeviceAddress`
        // (`GL_EXT_buffer_reference`), bypassing one SSBO binding's `maxStorageBufferRange` (~4 GiB
        // on RADV). infr's paged-MoE expert arena REQUIRES it — a per-role pool now spans as much
        // VRAM as the budget allows, addressed by a raw pointer. Core in Vulkan 1.2, so it is
        // hard-required below (not an opt-in ladder like coopmat).
        let mut bda_feat = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        // Timeline semaphore (core 1.2) — required by the tensor-parallel external-semaphore
        // all-reduce (a shared timeline signalled on one device, waited on another). Probed so we
        // never try to enable it where absent (which would fail create_device).
        let mut timeline_feat = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        // Host query reset (core 1.2, or `VK_EXT_host_query_reset`): a forward segment's
        // timestamps are reset from the host when the pool is created, so a command buffer a
        // watchdog reset discarded leaves them reliably unavailable (`recorder::account_segment`).
        // Without it they are reset in the command buffer, as before.
        let mut host_reset_feat = vk::PhysicalDeviceHostQueryResetFeatures::default();
        // Chaining a struct the driver does not expose (neither promoted to its core API version
        // nor listed in its extension list) is undefined behaviour; gate every struct via `chain`.
        let mut feat2 = vk::PhysicalDeviceFeatures2::default();
        if chain.host_query_reset {
            feat2 = feat2.push_next(&mut host_reset_feat);
        }
        if chain.shader_f16_int8 {
            feat2 = feat2.push_next(&mut f16_feat);
        }
        if chain.storage_16bit {
            feat2 = feat2.push_next(&mut storage16_feat);
        }
        if chain.storage_8bit {
            feat2 = feat2.push_next(&mut storage8_feat);
        }
        if chain.memory_model {
            feat2 = feat2.push_next(&mut memmodel_feat);
        }
        if chain.subgroup_size_control {
            feat2 = feat2.push_next(&mut sgsize_feat);
        }
        if chain.coopmat {
            feat2 = feat2.push_next(&mut coopmat_feat);
        }
        if chain.bda {
            feat2 = feat2.push_next(&mut bda_feat);
        }
        if chain.timeline_semaphore {
            feat2 = feat2.push_next(&mut timeline_feat);
        }
        if chain.integer_dot {
            feat2 = feat2.push_next(&mut intdot_feat);
        }
        unsafe { instance.get_physical_device_features2(physical_device, &mut feat2) };
        // Core Vulkan 1.0 feature (no extension struct — `get_physical_device_features2` always
        // populates the chain's base `.features`). Several KV-cache dequant/attention shaders
        // (dequant_turbo_f16.comp, dequant_q8_f16.comp, attn_*.comp) declare SPIR-V's `Int16`
        // capability (16-bit integer arithmetic, e.g. GL_EXT_shader_explicit_arithmetic_types_int16
        // int16_t/uint16_t locals — distinct from `storageBuffer16BitAccess`, which only covers
        // 16-bit SSBO/UBO *storage*, not arithmetic): VUID-VkShaderModuleCreateInfo-pCode-08740
        // requires `shaderInt16` enabled on the DEVICE for that capability, same class of bug as the
        // `shaderIntegerDotProduct` one fixed below — detected via caps but never chained into
        // `device_ci`, so vkCreateShaderModule for those kernels violated the VUID under validation.
        let has_int16 = feat2.features.shader_int16 != 0;
        // Same 08740 class as `shaderInt16` above, for 64-bit integer arithmetic: the BDA arena
        // helper `native_weight_addr.glsl` (paged-MoE `-DPAGED` builds AND dense-streaming
        // `-DSTREAMED` builds) composes a 64-bit slot address from lo/hi u32 halves
        // (`uint64_t(hi) << 32 | uint64_t(lo)`, `GL_EXT_shader_explicit_arithmetic_types_int64`),
        // which emits SPIR-V's `Int64` capability — so `shaderInt64` MUST be enabled on the device
        // or vkCreateShaderModule for those kernels violates the VUID under validation. Core 1.0
        // feature; RADV/desktop support it universally, probed here for portability devices.
        let has_int64 = feat2.features.shader_int64 != 0;
        // Read AFTER the `feat2.features` access above: `feat2` holds a mutable borrow of every
        // pushed feature struct (incl. `bda_feat`) until its last use, so the pushed structs can
        // only be read once `feat2` itself is done being touched.
        // Vulkan 1.1 or later too: the pool chains `VkMemoryAllocateFlagsInfo` and
        // `VkMemoryDedicatedAllocateInfo` into every `vkAllocateMemory`, core in 1.1 (`Pool::new`).
        let has_bda = chain.bda
            && bda_feat.buffer_device_address != 0
            && dev_props.api_version >= vk::API_VERSION_1_1;
        // The external-semaphore all-reduce needs BOTH the fd extension and the timeline feature
        // (read here, after `feat2`'s last use, for the same borrow reason as `has_bda`).
        let has_ext_sem =
            has_ext_sem_fd && chain.timeline_semaphore && timeline_feat.timeline_semaphore != 0;
        let host_query_reset = chain.host_query_reset && host_reset_feat.host_query_reset != 0;
        let has_16bit_storage =
            chain.storage_16bit && storage16_feat.storage_buffer16_bit_access != 0;
        let has_8bit_storage = chain.storage_8bit && storage8_feat.storage_buffer8_bit_access != 0;
        // Hard requirement, not a fallback: the paged-MoE arena is addressed by a 64-bit device
        // pointer, so a device that cannot hand out one has no 64-bit address space for infr to
        // use. bufferDeviceAddress is core in Vulkan 1.2 and this backend targets 1.3, so on any
        // real target this never fires — it is the clean guard for a driver/portability layer that
        // somehow omits it, failing at init with a clear message instead of miscompiling a shader.
        if !has_bda {
            let p = unsafe { instance.get_physical_device_properties(physical_device) };
            let name = unsafe { CStr::from_ptr(p.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(be(device_address_refusal(&name, p.api_version)));
        }
        let has_f16 = chain.shader_f16_int8 && f16_feat.shader_float16 != 0;
        let has_memmodel = chain.memory_model && memmodel_feat.vulkan_memory_model != 0;
        let has_memmodel_dev =
            chain.memory_model && memmodel_feat.vulkan_memory_model_device_scope != 0;
        let has_sgsize = chain.subgroup_size_control && sgsize_feat.subgroup_size_control != 0;
        let has_full_sg = chain.subgroup_size_control && sgsize_feat.compute_full_subgroups != 0;
        // ── subgroup width ── decided before the coopmat tiers below, which wave64 turns off.
        let (sg_mode, sg_ops) = {
            let mut sg_props = vk::PhysicalDeviceSubgroupProperties::default();
            let mut sgsize_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default();
            if chain.subgroup_props {
                p2 = p2.push_next(&mut sg_props);
            }
            if chain.subgroup_size_control {
                p2 = p2.push_next(&mut sgsize_props);
            }
            unsafe { instance.get_physical_device_properties2(physical_device, &mut p2) };
            let probe = crate::caps::SubgroupProbe {
                size_control: has_sgsize,
                min: if has_sgsize {
                    sgsize_props.min_subgroup_size
                } else {
                    0
                },
                max: if has_sgsize {
                    sgsize_props.max_subgroup_size
                } else {
                    0
                },
                operations: sg_props.supported_operations,
                stages: sg_props.supported_stages,
                required_size_stages: sgsize_props.required_subgroup_size_stages,
            };
            let mode = crate::caps::subgroup_mode(&probe, vkcfg.force_wave64)
                .map_err(|e| be(format!("{e} — falling back to another backend")))?;
            (mode, probe.operations)
        };
        let wave64 = matches!(sg_mode, crate::caps::SubgroupMode::Wave64 { .. });
        // i8 (int8) shader storage/math — the same `shaderFloat16Int8` feature struct carries it.
        let has_int8 = chain.shader_f16_int8 && f16_feat.shader_int8 != 0;
        // Extension presence alone doesn't guarantee the FEATURE bit (a driver may advertise
        // VK_KHR_cooperative_matrix with cooperativeMatrix=false — enabling it then fails
        // create_device, the same failure class #32 fixed for memmodel/sgsize). This is the
        // PREREQUISITE (unit exists + usable); which COMPONENT TYPES it accepts is a separate
        // enumeration below — the ext bit does NOT imply f16 support (the spec only promises a unit
        // exists, not that it does f16), so we don't assume it.
        let has_coop_ext_feat = has_coop_matrix_ext && coopmat_feat.cooperative_matrix != 0;

        // Enumerate the device's cooperative-matrix configs ONCE — the AUTHORITATIVE source for
        // which component types AND tile dimensions the matrix unit accepts. Each config lists
        // m/n/k size + a/b/c/result types; the ext's presence alone tells us nothing about them.
        // Empty when the ext/feature is absent. Extract a Copy tuple — the returned structs borrow
        // the loader `cm`, so we can't let them outlive this block.
        type CoopmatConfig = (
            u32,
            u32,
            u32,
            vk::ComponentTypeKHR,
            vk::ComponentTypeKHR,
            vk::ComponentTypeKHR,
            vk::ComponentTypeKHR,
            vk::ScopeKHR,
        );
        let coopmat_configs: Vec<CoopmatConfig> = if has_coop_ext_feat {
            let cm = ash::khr::cooperative_matrix::Instance::new(entry, instance);
            unsafe { cm.get_physical_device_cooperative_matrix_properties(physical_device) }
                .map(|v| {
                    v.iter()
                        .filter(|p| p.scope == vk::ScopeKHR::SUBGROUP)
                        .map(|p| {
                            (
                                p.m_size,
                                p.n_size,
                                p.k_size,
                                p.a_type,
                                p.b_type,
                                p.c_type,
                                p.result_type,
                                p.scope,
                            )
                        })
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        // Diagnostic: dump every enumerated (M,N,K,aType,bType,cType,resultType) — the definitive
        // list of what the matrix unit accepts, for bringing up new HW (RDNA4 fp8, bf16, Intel's
        // 8/8/16 tiles) and sanity-checking the per-type/per-dim detection below.
        // `debug.coopmat` (`INFR_DEBUG_COOPMAT=1`).
        if cfg.debug.coopmat {
            let raws: Vec<(u32, u32, u32, i32, i32, i32, i32)> = coopmat_configs
                .iter()
                .map(|&(m, n, k, a, b, c, r, _)| {
                    (m, n, k, a.as_raw(), b.as_raw(), c.as_raw(), r.as_raw())
                })
                .collect();
            tracing::info!(
                "[infr] coopmat configs (M,N,K,aType_raw,bType_raw,cType_raw,resultType_raw): \
                 {raws:?}"
            );
        }
        // f16 coopmat: configs with f16 A AND B operands (accumulator/result f16 or f32), reduced
        // to ONE chosen (M,N,K) tile by `select_coopmat_shape`'s preference order: 16x16x16 first
        // (the shape every production coopmat shader is built for — every `coopmat<...,16,16,...>`
        // declaration across gemm_coopmat*/gemm_warp/native_gemm*/attn_*/deltanet_prep), then
        // 8x8x16 (Intel Arc/ANV XMX — ONLY under the `gemm.cm8` tuning parameter, and only the
        // `native_gemm_warp` `_cm8` builds exist at that shape; the pick itself waits for the
        // tuning set, below). Component types alone are NOT sufficient — an Intel A770 (Mesa
        // ANV) advertises f16×f16→f32 only at M=8,N=8,K=16; creating our 16x16x16 pipeline on
        // such a device silently fails vkCreateComputePipelines (the segfault bug — the result
        // wasn't checked, see `create_compute_pipeline` below). Requiring the shape match here
        // makes an unsupported device fall back to the non-coopmat ladder instead of crashing.
        // Derived from the enumeration, not assumed from the ext bit. `has_coop_matrix` (any
        // usable f16 shape) keeps its downstream role (ext-enable, feature chain).
        // ── driver trust: the ONE place a vendor/driver id reaches a decision ────────────────────
        // Every other gate here is capability-first (probe, don't ask who made it), and that is why
        // new hardware needs no code. This exception exists because capability-first assumes the
        // device tells the truth, and llama.cpp has documented two drivers that do not — see
        // `caps::coopmat_trust` for both rules and their upstream citation. The verdict is applied
        // as a FILTER over the enumerated shape list below, so a shape this driver may not be
        // believed about never reaches the tile preference order.
        let device_probe = probe_device_facts(instance, physical_device, &dev_props, &has_ext);
        let device_arch = crate::caps::device_architecture(&device_probe);
        // A driver that never reported an id must not be PRINTED as one either (ash's `DriverId`
        // default is `AMD_PROPRIETARY`).
        let driver_label = if device_probe.driver_id_reported {
            format!("{:?}", device_probe.driver_id)
        } else {
            "driver-unreported".to_string()
        };
        let coopmat_trust = crate::caps::coopmat_trust(&device_probe, device_arch);
        match coopmat_trust {
            crate::caps::CoopmatTrust::Enumerated => {}
            crate::caps::CoopmatTrust::Tile8Only(why) if has_coop_matrix_ext => {
                tracing::warn!(
                    "[infr] cooperative matrix: 16x16x16 REFUSED on this device ({device_arch:?}, \
                     {driver_label}) — {why}"
                );
            }
            crate::caps::CoopmatTrust::Refused(why) if has_coop_matrix_ext => {
                tracing::warn!(
                    "[infr] cooperative matrix REFUSED on this device ({device_arch:?}, \
                     {driver_label}) — {why}"
                );
            }
            // The device enumerates no coopmat at all: nothing to refuse, so stay silent.
            _ => {}
        }
        let trusted = |&&(m, n, k, ..): &&CoopmatConfig| {
            crate::caps::coopmat_shape_trusted(coopmat_trust, (m, n, k))
        };

        // ── VK_NV_cooperative_matrix2 ───────────────────────────────────────────────────────────
        // Gates opt-in coopmat2 kernels (such as `gemm_f8cm.coopmat2`'s `coopMatPerElementNV`
        // epilogue). Runs the full `caps::check_coopmat2_support` gate and reports it on the
        // startup banner — the extension string alone says almost nothing. Warn only when the
        // extension IS advertised and the gate still says no; silent on devices that lack it.
        let coopmat2_probe = probe_coopmat2(entry, instance, physical_device, &has_ext);
        let coopmat2 = crate::caps::check_coopmat2_support(&coopmat2_probe);
        if let (true, Err(why)) = (coopmat2_probe.has_ext, &coopmat2) {
            tracing::warn!(
                "[infr] VK_NV_cooperative_matrix2 advertised but NOT usable on this device \
                 ({device_arch:?}, {driver_label}) — {why}"
            );
        }

        // ── capabilities ───────────────────────────────────────────────────────
        // Query base limits + the subgroup-size range together via properties2 (the coopmat GEMM
        // pins requiredSubgroupSize=32, so the fallback ladder needs to know whether 32 is in range).
        let mut sgsize_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        // Maintenance3 (core in Vulkan 1.1) carries `maxMemoryAllocationSize` — the weight arena
        // splits its up-front reservation into blocks no larger than this.
        let mut maint3_props = vk::PhysicalDeviceMaintenance3Properties::default();
        // Float controls (core in Vulkan 1.2) say whether a shader may declare its f16 rounding.
        let mut float_controls = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default();
        if chain.subgroup_size_control {
            props2 = props2.push_next(&mut sgsize_props);
        }
        if chain.maintenance3 {
            props2 = props2.push_next(&mut maint3_props);
        }
        if chain.float_controls {
            props2 = props2.push_next(&mut float_controls);
        }
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
        let props = props2.properties;
        let rte_f16_supported = float_controls.shader_rounding_mode_rte_float16 == vk::TRUE;
        // 0 = not reported → fall back to the Vulkan-guaranteed floor (2^30 = 1 GiB).
        let max_mem_alloc_size = if maint3_props.max_memory_allocation_size == 0 {
            1 << 30
        } else {
            maint3_props.max_memory_allocation_size
        };
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        // (0,0) when subgroup-size-control is unsupported: can't pin any size — the adapter treats
        // that as "no 32-pin available" and uses the driver's default subgroup for the fallback.
        // Under `kernels.vulkan.force_wave64` the range reads [64, 64], so every tier decision
        // downstream sees what a wave64-only device would report.
        let (subgroup_min, subgroup_max) = match sg_mode {
            crate::caps::SubgroupMode::Wave64 { forced: true } => (64, 64),
            _ if has_sgsize => (
                sgsize_props.min_subgroup_size,
                sgsize_props.max_subgroup_size,
            ),
            _ => (0, 0),
        };
        // The subgroup width itself was settled above (`sg_mode`), before the coopmat tiers.
        check_required_features(has_int8, has_full_sg)?;
        match sg_mode {
            crate::caps::SubgroupMode::Native => {}
            crate::caps::SubgroupMode::Wave64 { forced: false } => tracing::info!(
                "[infr] wave64-only device: running the wave32 kernels on 32-lane virtual \
                 subgroups; cooperative-matrix tiers off"
            ),
            crate::caps::SubgroupMode::Wave64 { forced: true } => tracing::warn!(
                "[infr] kernels.vulkan.force_wave64: running the wave64 emulation on a device that \
                 can pin 32 (testing only); cooperative-matrix tiers off"
            ),
        }

        // ── integrated GPU + compute-unit count ───────────────────────────────────────────────
        // An iGPU/APU is NOT just "a slow discrete card": it is forced onto the non-coopmat kernel
        // tier (RDNA2/Raphael enumerates no cooperative matrix at all) AND carries ~1/50th the
        // compute, so a prefill chunk sized for a 96-CU card becomes a single multi-SECOND command
        // buffer — past the ~10 s `gfx`-ring watchdog it is a GPU reset, not merely slow. Detect the
        // device class here and let the seam bound its per-submit work (`Capabilities::integrated`).
        let integrated = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        // Shader-core count (0 = unknown), from whichever of the four per-vendor sources this
        // device actually reports — see `caps::shader_core_count`, which owns that order. The
        // property structs it reads were already chained by `probe_device_facts` above; nothing here
        // queries the device again.
        let compute_units = crate::caps::shader_core_count(&device_probe);

        // f16 coopmat: the trusted configs with f16 A AND B operands (accumulator/result f16 or
        // f32), reduced to ONE tile by `caps::select_f16_coopmat_shape` (see the shape notes
        // above). The capability masks (`kernels.vulkan.f16` / `coopmat`) and wave64 drop the
        // tier here: f16 is a coopmat prerequisite, so `!f16` ⇒ NO coopmat too — preserve that
        // AND, it is not a bug. A cooperative matrix spans the whole subgroup, so `wave64.glsl`'s
        // 32-lane halves cannot hold the fragment layout every coopmat kernel here is written for.
        // The tile is picked twice: without the 8x8x16 opt-in for the tuning facts (only a
        // 16x16x16 tile sets `matrix_units`, so the opt-in cannot move them), then with the
        // resolved `gemm.cm8` below, which is the tile the device is created with.
        let f16c = vk::ComponentTypeKHR::FLOAT16;
        let trusted_f16: Vec<(u32, u32, u32)> = coopmat_configs
            .iter()
            .filter(trusted)
            .filter(|&&(_, _, _, a, b, _, _, _)| a == f16c && b == f16c)
            .map(|&(m, n, k, ..)| (m, n, k))
            .collect();
        let has_f16 = has_f16 && vkcfg.f16;
        let f16_coopmat_usable = has_f16 && vkcfg.coopmat && !wave64;
        let pins_16 = has_sgsize
            && sgsize_props.min_subgroup_size <= 16
            && 16 <= sgsize_props.max_subgroup_size;
        let f16_shape = |gemm_cm8: bool| {
            crate::caps::select_f16_coopmat_shape(
                trusted_f16.iter().copied(),
                gemm_cm8,
                f16_coopmat_usable,
                pins_16,
            )
        };

        // ── tuning: every per-device kernel parameter, resolved once ──────────────────────────
        // The table's generic defaults, its matching rows, then the user's tuning file, config,
        // environment and command line (`tuning::resolve`). A value the user wrote that fails
        // validation refuses the device here, naming where it came from.
        let facts = tuning::DeviceFacts {
            name: device_name.clone(),
            vendor_id: device_probe.vendor_id,
            device_id: device_probe.device_id,
            driver: device_probe
                .driver_id_reported
                .then(|| tuning::driver_name(device_probe.driver_id)),
            driver_version: props.driver_version,
            arch: tuning::arch_name(device_arch),
            integrated,
            compute_units,
            subgroup_min,
            subgroup_max,
            wave64: matches!(sg_mode, crate::caps::SubgroupMode::Wave64 { .. }),
            max_shared_memory: props.limits.max_compute_shared_memory_size,
            matrix_units: f16_shape(false) == Some(infr_core::COOPMAT_TILE_16),
            dot_accelerated: device_probe.dot4x8_signed_accelerated,
        };
        let tuning::resolve::Resolved {
            tuning: mut tuned,
            report: mut tuning_report,
        } = tuning::resolve::resolve(&facts, &cfg).map_err(be)?;
        let coopmat_f16 = f16_shape(tuned.gemm_cm8);
        // `gemm.cm8` is a tester's A/B switch, so say whether it engaged: on a 16x16x16 device,
        // or one with no usable 8x8x16 f16 tile, it changes nothing and the kernel set is the
        // default one.
        match crate::caps::settle_gemm_cm8(&mut tuned.gemm_cm8, coopmat_f16) {
            Ok(false) => {}
            Ok(true) => tracing::info!(
                "[infr] gemm.cm8: 8x8x16 f16 coopmat selected — native_gemm_warp _cm8 prefill \
                 tier live (other coopmat families stay on their non-coopmat fallbacks)"
            ),
            Err(why) => {
                tracing::warn!("[infr] gemm.cm8 has no effect: {why} — kernel set unchanged");
                tuning_report.note("gemm.cm8", why);
            }
        }
        // f8 coopmat: configs with fp8 E4M3 A AND B operands, 16x16x16 ONLY (`native_gemm_f8cm_q8_0`
        // declares `floate4m3_t` operands, so E5M2-only configs are rejected by
        // `select_coopmat_f8_shape`). Also requires the float8 extension + feature bit. NEVER Some
        // on RDNA3 (enumerates no fp8 config).
        let coopmat_f8 = crate::caps::select_coopmat_f8_shape(
            coopmat_configs
                .iter()
                .filter(trusted)
                .map(|&(m, n, k, a, b, _, _, _)| (m, n, k, a.as_raw(), b.as_raw())),
        )
        // The shader declares `floate4m3_t` coopmat operands, so the tier needs the extension AND
        // `shaderFloat8CooperativeMatrix` — not merely an enumerated fp8 config.
        .filter(|_| has_f8_ext && post_ash.f8_coopmat);
        // f4 coopmat: subgroup-scoped configs with FP4 E2M1 A AND B operands, FLOAT32 C/result +
        // `VK_EXT_shader_ocp_microscaling_types` (`shaderFloat4`). False on all pre-Blackwell /
        // pre-CDNA4 hardware.
        let coopmat_f4 =
            crate::caps::select_coopmat_f4_shape(coopmat_configs.iter().filter(trusted).map(
                |&(m, n, k, a, b, c, r, scope)| (m, n, k, a.as_raw(), b.as_raw(), c, r, scope),
            ))
            .filter(|_| has_ocp_ext && post_ash.f4);
        // bf16 coopmat: BFLOAT16 A AND B operands, 16x16x16 only. Confirmed on RDNA4/Navi44
        // (bf16×bf16→bf16 and →f32); RDNA3 enumerates none. Same discipline as f8/f16 above.
        let coopmat_bf16 = crate::caps::select_coopmat_shape(
            coopmat_configs
                .iter()
                .filter(trusted)
                .filter(|&&(_, _, _, a, b, _, _, _)| {
                    a.as_raw() == crate::caps::CT_BF16 && b.as_raw() == crate::caps::CT_BF16
                })
                .map(|&(m, n, k, ..)| (m, n, k)),
            false,
        )
        // `native_gemm_warp.comp`'s -DBF16CM build declares `bfloat16_t` coopmat operands
        // (GL_EXT_bfloat16), so the tier needs the extension AND `shaderBFloat16CooperativeMatrix`
        // enabled on the device, not just a bf16 config in the enumeration.
        .filter(|_| has_bf16_ext && post_ash.bf16_coopmat);
        // i8 coopmat: configs with SINT8 A AND B operands and a SINT32 result, 16x16x16 only (the
        // shape every int8 coopmat shader here uses) — same discipline as `coopmat_f16`'s shape
        // selection above. DETECTION ONLY (see the `coopmat_i8` doc comment on `Capabilities`): the
        // standalone `coopmat_int8_test` harness confirmed this exact config (SINT8xSINT8->SINT32,
        // subgroup-pinned 32, A RowMajor/B ColumnMajor) dispatches correctly on this driver, but
        // int8 coopmat hung an OLDER Mesa (commit ad82a77) despite enumerating fine there too — so
        // detection alone does NOT make this capability a safe default; the adapter requires
        // `gemm.i8_coopmat_q8` in addition to `caps.i8_coopmat()`, AND that the accumulator-layout
        // known-answer probe recognised this driver's layout (`verify_i8_coopmat_layout`), before
        // ever dispatching the kernel.
        let i8c = vk::ComponentTypeKHR::SINT8;
        let i32c = vk::ComponentTypeKHR::SINT32;
        let coopmat_i8 = crate::caps::select_coopmat_shape(
            coopmat_configs
                .iter()
                .filter(trusted)
                .filter(|&&(_, _, _, a, b, _, r, _)| a == i8c && b == i8c && r == i32c)
                .map(|&(m, n, k, ..)| (m, n, k)),
            false,
        );

        // ── force-disable capabilities for fallback-path testing on capable HW ──
        // These knobs drop a DETECTED capability so the next kernel tier down is exercised on a
        // device that actually has the feature — otherwise the portability fallbacks are only
        // reachable on hardware we may not own. `Capabilities` stays a PROBE result (no config
        // fields on it, nothing downstream re-reads a knob), and the config MASKS the probe at
        // construction: the f16 and coopmat masks in the f16 tile pick above, the rest below.
        // Applied before the ext list / feature chain so a forced-off feature is genuinely NOT
        // enabled on the device (a faithful simulation, not just a caps flag flip). Dropping the
        // f16 tile drops every coopmat sub-tier below with it.
        // `has_coop_matrix` = ANY usable f16 coopmat shape — drives the ext enable + feature
        // chain below. On a 16x16x16 device this is exactly the old boolean; on an 8x8x16-only
        // device it is false unless `gemm.cm8` selected the 8x8x16 shape above (default OFF:
        // the ext is then NOT enabled, byte-identical to the pre-shape-table behavior there).
        let has_coop_matrix = coopmat_f16.is_some();
        // f8 coopmat is a coopmat sub-tier, so dropping coopmat drops it too.
        let coopmat_f8 = coopmat_f8.filter(|_| has_coop_matrix);
        // f4 coopmat: same coopmat sub-tier dependency.
        let coopmat_f4 = coopmat_f4.filter(|_| has_coop_matrix);
        let has_f4_coopmat = coopmat_f4.is_some();
        // bf16 coopmat: same coopmat sub-tier dependency (rides the coopmat device-feature enable).
        let coopmat_bf16 = coopmat_bf16.filter(|_| has_coop_matrix);
        // i8 coopmat rides the SAME device feature enable (coopmat_ci is only chained into
        // device_ci below when `has_coop_matrix`) — without it the extension isn't enabled on the
        // logical device even if int8 configs were enumerated, so this is a real dependency, not
        // just symmetry with coopmat_f8 above. `!coopmat`/`!f16` drop it too.
        let coopmat_i8 = coopmat_i8.filter(|_| has_coop_matrix);
        // Scalar/dot post-ash capabilities (independent of coopmat, so masking coopmat off still
        // keeps scalar/dot bf16 and f8 enabled when supported by the device).
        let has_bf16 = has_bf16_ext && post_ash.bf16_type;
        let has_bf16_dot = has_bf16_ext && post_ash.bf16_dot;
        let has_f8 = has_f8_ext && post_ash.f8;
        let has_coopmat2 = coopmat2.is_ok() && has_coop_matrix;
        let has_coopvec = has_coopvec_ext && post_ash.coopvec;
        // What the coopvec GEMVs need beyond the feature bit: the F16-input / F16-matrix /
        // F32-result combination in the device's property list, and the memory model their SPIR-V
        // declares.
        let has_coopvec_f16_f32 = has_coopvec
            && has_memmodel
            && crate::caps::coopvec_f16_f32_supported(probe_coopvec_combos(
                entry,
                instance,
                physical_device,
                has_coopvec_ext,
            ));
        let has_subgroup_rotate = has_subgroup_rotate_ext && post_ash.subgroup_rotate;
        let enable_bf16_ext = has_bf16 || has_bf16_dot || coopmat_bf16.is_some();
        let enable_f8_ext = has_f8 || coopmat_f8.is_some();
        // Packed i8 dot (dp4a): requires exposure (core 1.3 or the extension), feature bit, AND
        // hardware acceleration (`integerDotProduct4x8BitPackedSignedAccelerated`) — software-
        // emulated paths are slower than native float and are treated as unavailable.
        let i8_dot_detected = crate::caps::i8_dot_available(
            dev_props.api_version,
            has_i8_dot_ext,
            intdot_feat.shader_integer_dot_product != 0,
            device_probe.dot4x8_signed_accelerated,
        );
        let has_i8_dot = i8_dot_detected && vkcfg.i8_dot;
        // Extend the `debug.coopmat` dump with the CHOSEN shape per component type (the raw
        // enumeration is printed above, before selection).
        if cfg.debug.coopmat {
            tracing::info!(
                "[infr] coopmat chosen shapes (M,N,K): f16={coopmat_f16:?} bf16={coopmat_bf16:?} \
                 f8={coopmat_f8:?} f4={coopmat_f4:?} i8={coopmat_i8:?}"
            );
        }

        // ── build extension name list (only available ones) ────────────────────
        let mut ext_ptrs: Vec<*const std::ffi::c_char> = Vec::new();
        if has_coop_matrix {
            ext_ptrs.push(c"VK_KHR_cooperative_matrix".as_ptr());
        }
        if has_16bit_storage && has_16bit_storage_ext {
            ext_ptrs.push(c"VK_KHR_16bit_storage".as_ptr());
        }
        if has_8bit_storage && has_8bit_storage_ext {
            ext_ptrs.push(c"VK_KHR_8bit_storage".as_ptr());
        }
        if (has_f16 || has_int8) && dev_props.api_version < vk::API_VERSION_1_2 && has_f16_int8_ext
        {
            ext_ptrs.push(c"VK_KHR_shader_float16_int8".as_ptr());
        }
        if (has_memmodel || has_memmodel_dev)
            && dev_props.api_version < vk::API_VERSION_1_2
            && has_memmodel_ext
        {
            ext_ptrs.push(c"VK_KHR_vulkan_memory_model".as_ptr());
        }
        if dev_props.api_version < vk::API_VERSION_1_2 && has_bda_ext {
            ext_ptrs.push(c"VK_KHR_buffer_device_address".as_ptr());
        }
        if has_ext_sem && dev_props.api_version < vk::API_VERSION_1_2 && has_timeline_ext {
            ext_ptrs.push(c"VK_KHR_timeline_semaphore".as_ptr());
        }
        if host_query_reset && dev_props.api_version < vk::API_VERSION_1_2 && has_host_reset_ext {
            ext_ptrs.push(c"VK_EXT_host_query_reset".as_ptr());
        }
        if (has_sgsize || has_full_sg)
            && dev_props.api_version < vk::API_VERSION_1_3
            && has_sgsize_ext
        {
            ext_ptrs.push(c"VK_EXT_subgroup_size_control".as_ptr());
        }
        if has_subgroup_ext {
            ext_ptrs.push(c"VK_KHR_shader_subgroup_extended_types".as_ptr());
        }
        if has_mem_budget {
            ext_ptrs.push(c"VK_EXT_memory_budget".as_ptr());
        }
        if has_push_descriptor {
            ext_ptrs.push(c"VK_KHR_push_descriptor".as_ptr());
        }
        // The int8 dp4a decode GEMVs (native_mmv.comp, native_mmv_mrow.comp, native_mmv_id_q4_k.comp,
        // mul_mat_vec_q.comp's dotPacked builtins) compile to SPIR-V with the DotProduct /
        // DotProductInput4x8BitPacked capabilities, which VUID-VkShaderModuleCreateInfo-pCode-08740
        // requires `shaderIntegerDotProduct` to be enabled on the DEVICE when `has_i8_dot` is true.
        // On 1.3 the feature is core, so the extension is enabled only where the driver lists it.
        if has_i8_dot && has_i8_dot_ext {
            ext_ptrs.push(c"VK_KHR_shader_integer_dot_product".as_ptr());
        }
        // bf16/fp8: enabled whenever ANY scalar, dot, or coopmat feature bit for the extension is
        // supported (decoupled from coopmat_* so scalar/dot kernels can key off `caps.bf16` /
        // `caps.bf16_dot` / `caps.f8` without VUID violations). The matching feature structs are
        // chained into `device_ci` below with only the active bits set.
        if enable_bf16_ext {
            ext_ptrs.push(c"VK_KHR_shader_bfloat16".as_ptr());
        }
        if enable_f8_ext {
            ext_ptrs.push(c"VK_EXT_shader_float8".as_ptr());
        }
        if has_f4_coopmat {
            ext_ptrs.push(c"VK_EXT_shader_ocp_microscaling_types".as_ptr());
        }
        if has_coopmat2 {
            ext_ptrs.push(c"VK_NV_cooperative_matrix2".as_ptr());
        }
        if has_coopvec {
            ext_ptrs.push(c"VK_NV_cooperative_vector".as_ptr());
        }
        if has_subgroup_rotate {
            ext_ptrs.push(c"VK_KHR_shader_subgroup_rotate".as_ptr());
        }
        // External-memory fd ops + dma-buf handle type for the cross-device P2P transport (gated —
        // see the probe above). `VK_KHR_external_memory` itself is core in 1.1 and needs no enable.
        if has_ext_mem_fd {
            ext_ptrs.push(c"VK_KHR_external_memory_fd".as_ptr());
        }
        if has_ext_mem_dma_buf {
            ext_ptrs.push(c"VK_EXT_external_memory_dma_buf".as_ptr());
        }
        if has_ext_mem_host {
            ext_ptrs.push(c"VK_EXT_external_memory_host".as_ptr());
        }
        // External-semaphore fd ops for the tensor-parallel all-reduce's GPU-side cross-device sync
        // (gated). `VK_KHR_external_semaphore` is core in 1.1 (no enable); the timeline-semaphore
        // feature is enabled via `timeline_sem_ci` chained into `device_ci` below.
        if has_ext_sem {
            ext_ptrs.push(c"VK_KHR_external_semaphore_fd".as_ptr());
        }
        // A portability (layered) device REQUIRES VK_KHR_portability_subset to be enabled when
        // it advertises it (Vulkan valid-usage rule); MoltenVK does.
        if has_ext(c"VK_KHR_portability_subset") {
            ext_ptrs.push(c"VK_KHR_portability_subset".as_ptr());
        }
        // Diagnostics only: lets a lost device say what faulted (`gpu_wait::fault_report`).
        // Enabled wherever offered; nothing reads it until the device is lost.
        let has_device_fault =
            gpu_wait::device_fault_supported(instance, physical_device, &has_ext);
        if has_device_fault {
            ext_ptrs.push(ash::ext::device_fault::NAME.as_ptr());
        }

        // `attn_flash_sg` passes each row's correction by shuffle and votes on the rescale skip,
        // operations the device gate does not require: without them the build falls back to the
        // warp kernel rather than failing to create.
        if let Err(why) = crate::caps::settle_flash_sg_rows(&mut tuned.flash_sg_rows, sg_ops) {
            tuning_report.note("attn_flash.sg_rows", why);
        }
        // The opt-in coopmat2 builds need the coopmat2 gate and their operand tier; without them
        // the dispatch gates keep the parameter from acting, and the report says why.
        if let Err(why) =
            crate::caps::settle_flash_coopmat2(&mut tuned.flash_coopmat2, has_coopmat2, coopmat_f16)
        {
            tuning_report.note("attn_flash.coopmat2", why);
        }
        if let Err(why) = crate::caps::settle_gemm_f8cm_coopmat2(
            &mut tuned.gemm_f8cm_coopmat2,
            has_coopmat2,
            coopmat_f8,
        ) {
            tuning_report.note("gemm_f8cm.coopmat2", why);
        }

        // ── compute queue family ───────────────────────────────────────────────
        // `queue.family` (see `tuning::families`) decides between a COMPUTE-only family and the
        // universal one; `pick_queue_family` holds the rule, including the refusal of a family
        // that writes no timestamps.
        let qf_props =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let (queue_family_index, queue_outcome) =
            Self::pick_queue_family(&qf_props, tuned.queue_family)
                .ok_or_else(|| be("no compute queue family found"))?;
        let chosen_family = &qf_props[queue_family_index as usize];
        // One line for the log and for `infr tune show`: the family, and why it was picked.
        let queue_note = format!(
            "queue family {queue_family_index} ({}, timestampValidBits {}): {}",
            if chosen_family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                "universal: graphics and compute"
            } else {
                "compute-only"
            },
            chosen_family.timestamp_valid_bits,
            queue_outcome.reason()
        );
        let queue_setting = tuned.queue_family.name();
        if queue_outcome.warns(tuned.queue_family) {
            tracing::warn!("[infr] vulkan: queue.family = {queue_setting}, picked {queue_note}");
        } else {
            tracing::info!("[infr] vulkan: queue.family = {queue_setting}, picked {queue_note}");
        }
        tuning_report.note("queue.family", &format!("picked {queue_note}"));
        // `memory.wddm_budget_pct` caps only a Windows discrete device (`ceiling_kind`); say so
        // where nothing reads it, so `infr tune show` does not print a value that does nothing.
        if !cfg!(windows) {
            tuning_report.note("memory.wddm_budget_pct", "unread: this is not Windows");
        } else if integrated {
            tuning_report.note(
                "memory.wddm_budget_pct",
                "unread: the device has unified memory",
            );
        }
        // `memory.retain_mib` keeps empty blocks the guard sees only through a live budget: without
        // one it charges allocations from `device_used`, which a kept block is not in, so the pool
        // keeps none beyond a type's last (`pool::BlockSizing::from_tuning`).
        if !has_mem_budget {
            if tuned.retain_mib > 0 {
                tracing::warn!(
                    "[infr] vulkan: memory.retain_mib = {} is ignored: the device reports no \
                     VK_EXT_memory_budget, so the guard could not see the blocks it keeps",
                    tuned.retain_mib
                );
            }
            tuning_report.note("memory.retain_mib", "forced to 0: no VK_EXT_memory_budget");
        }
        // Per-segment GPU timing for the submit splitter (`ForwardClock`): usable only when the
        // chosen queue family writes timestamps at all.
        let segment_ts_bits = chosen_family.timestamp_valid_bits;
        let segment_ts_period = (segment_ts_bits > 0)
            .then_some(dev_props.limits.timestamp_period)
            .filter(|p| *p > 0.0);

        // ── logical device ─────────────────────────────────────────────────────
        let priorities = [1.0f32];
        let queue_ci = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities);

        // Feature chain — needed for cooperative-matrix kernels:
        //   shaderFloat16 (f16 math), 16-bit storage (f16 SSBOs), Vulkan memory model
        //   (required by coopmat), cooperativeMatrix itself.
        let mut shader_f16_ci = vk::PhysicalDeviceShaderFloat16Int8Features::default()
            .shader_float16(has_f16)
            .shader_int8(has_int8);
        let mut storage16_ci = vk::PhysicalDevice16BitStorageFeatures::default()
            .storage_buffer16_bit_access(has_16bit_storage);
        let mut storage8_ci = vk::PhysicalDevice8BitStorageFeatures::default()
            .storage_buffer8_bit_access(has_8bit_storage);
        let mut memmodel_ci = vk::PhysicalDeviceVulkanMemoryModelFeatures::default()
            .vulkan_memory_model(has_memmodel)
            .vulkan_memory_model_device_scope(has_memmodel_dev);
        // Chained below only when `has_coop_matrix` (ext AND probed feature) — see the probe.
        let mut coopmat_ci =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        // Lets us pin the subgroup size to 32 (RDNA3 coopmat is wave32) for the tiled GEMM.
        let mut sgsize_ci = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
            .subgroup_size_control(has_sgsize)
            .compute_full_subgroups(has_full_sg);
        // Chained below only when `has_i8_dot` — see the ext_ptrs comment above.
        let mut intdot_ci = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
            .shader_integer_dot_product(true);
        // Buffer-device-address — hard-required above, so always enabled (the paged-MoE arena is
        // addressed by a `VkDeviceAddress`). Core in 1.2, promoted from VK_KHR_buffer_device_address,
        // so it needs no device extension on a 1.3 device — only the feature enable.
        let mut bda_ci =
            vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
        // Timeline semaphore — enabled only when the external-semaphore all-reduce path is available
        // (chained below when `has_ext_sem`).
        let mut timeline_sem_ci =
            vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);

        // Core 1.0 features (shaderInt16 — see the probe comment above): passed via
        // `enabled_features`, NOT a pNext-chained `PhysicalDeviceFeatures2` (the two are mutually
        // exclusive per the spec; this device_ci never chains `PhysicalDeviceFeatures2` itself, only
        // extension-specific feature structs, so `enabled_features` is the correct, conflict-free
        // slot for it).
        let core_features = vk::PhysicalDeviceFeatures::default()
            .shader_int16(has_int16)
            .shader_int64(has_int64);
        let mut device_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_ci))
            .enabled_extension_names(&ext_ptrs)
            .enabled_features(&core_features);
        if has_f16 || has_int8 {
            device_ci = device_ci.push_next(&mut shader_f16_ci);
        }
        if has_16bit_storage {
            device_ci = device_ci.push_next(&mut storage16_ci);
        }
        if has_8bit_storage {
            device_ci = device_ci.push_next(&mut storage8_ci);
        }
        if has_memmodel || has_memmodel_dev {
            device_ci = device_ci.push_next(&mut memmodel_ci);
        }
        if has_sgsize || has_full_sg {
            device_ci = device_ci.push_next(&mut sgsize_ci);
        }
        device_ci = device_ci.push_next(&mut bda_ci);
        if has_i8_dot {
            device_ci = device_ci.push_next(&mut intdot_ci);
        }
        if has_coop_matrix {
            device_ci = device_ci.push_next(&mut coopmat_ci);
        }
        if has_ext_sem {
            device_ci = device_ci.push_next(&mut timeline_sem_ci);
        }
        let mut host_reset_ci =
            vk::PhysicalDeviceHostQueryResetFeatures::default().host_query_reset(true);
        if host_query_reset {
            device_ci = device_ci.push_next(&mut host_reset_ci);
        }
        let mut fault_ci = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
        if has_device_fault {
            device_ci = device_ci.push_next(&mut fault_ci);
        }
        // Post-ash feature structs (see `vkext`): chained by hand, asking for only the bits that
        // survived capability selection and masking (so masking coopmat off never requests
        // `shader*CooperativeMatrix` without `VK_KHR_cooperative_matrix`). All structs must
        // outlive `create_device`, which the block below guarantees.
        let post_ash_enable = crate::vkext::PostAshFeatures {
            bf16_type: has_bf16,
            bf16_dot: has_bf16_dot,
            bf16_coopmat: coopmat_bf16.is_some(),
            f8: has_f8,
            f8_coopmat: coopmat_f8.is_some(),
            f4: has_f4_coopmat,
            coopvec: has_coopvec,
            subgroup_rotate: has_subgroup_rotate,
        };
        let mut bf16_ci = crate::vkext::ShaderBfloat16Features::enable(&post_ash_enable);
        let mut f8_ci = crate::vkext::ShaderFloat8Features::enable(&post_ash_enable);
        let mut ocp_ci = crate::vkext::ShaderOcpMicroscalingFeatures::enable(&post_ash_enable);
        let mut coopmat2_ci = crate::vkext::Coopmat2FeaturesNv::enable_all();
        let mut coopvec_ci = crate::vkext::CooperativeVectorFeaturesNv::enable(&post_ash_enable);
        let mut sgrot_ci = crate::vkext::ShaderSubgroupRotateFeatures::enable(&post_ash_enable);
        if enable_bf16_ext {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut bf16_ci) };
        }
        if enable_f8_ext {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut f8_ci) };
        }
        if has_f4_coopmat {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut ocp_ci) };
        }
        if has_coopmat2 {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut coopmat2_ci) };
        }
        if has_coopvec {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut coopvec_ci) };
        }
        if has_subgroup_rotate {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut sgrot_ci) };
        }

        let device = unsafe { instance.create_device(physical_device, &device_ci, None) }
            .map_err(|e| be(format!("create_device: {e}")))?;
        // Register the device so any Err below (subgroup-32/env guards, allocator build) destroys
        // it instead of leaking it — see `DeviceCleanup` above.
        cleanup.device = Some(device.clone());

        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        // ── command pool ───────────────────────────────────────────────────────
        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family_index)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|e| be(format!("create_command_pool: {e}")))?;
        // Register the pool too, so a later Err frees it alongside the device.
        cleanup.pool = cmd_pool;

        // ── sg_pref: pinned subgroup size for the decode GEMV/reduction family ────────────────
        // `device.sg_pref`: its generic default is the capability rule in `tuning::families`; a
        // value other than 16 or 32 was refused by the resolver above, which names the setting. A
        // 16 the device cannot pin (e.g. `INFR_TUNE=device.sg_pref=16` on RADV wave32:
        // subgroup_min == 32) already came back as 32, with a warning,
        // so the report and its hash carry the width in use (`tuning::families::in_use`). 32 is
        // always pinnable here (hard-required above).
        let sg_pref = tuned.sg_pref;

        let caps = Capabilities {
            name: device_name,
            f16: has_f16,
            coopmat_f16,
            // Extension AND feature bit, like every other capability here (see `vkext`).
            f8: has_f8,
            coopmat_f8,
            f4_coopmat: has_f4_coopmat,
            i8: has_int8,
            i8_dot: has_i8_dot,
            coopmat_i8,
            bf16: has_bf16,
            bf16_dot: has_bf16_dot,
            coopmat_bf16,
            coopmat2: has_coopmat2,
            coopvec: has_coopvec,
            coopvec_f16_f32: has_coopvec_f16_f32,
            subgroup_min,
            subgroup_max,
            sg_pref,
            subgroup_rotate: has_subgroup_rotate,
            integrated,
            compute_units,
            default_ubatch: Some(tuned.submit_ubatch_rows),
            max_shared_memory_bytes: props.limits.max_compute_shared_memory_size,
            // An INTEGRATED_GPU has no VRAM to be separate FROM: its "device-local" heap is system
            // DDR reached through the GART (proven on RADV RAPHAEL_MENDOCINO — see `vram_info`,
            // which is the only consumer that matters today). A DISCRETE_GPU is never UMA, and
            // that is the class this must not perturb, so key off the device type exactly like
            // `integrated` above (llama.cpp's Vulkan backend sets its `uma` flag the same way).
            // Note this is a strictly WEAKER claim than `integrated`, which additionally means
            // "submits must stay under a TDR watchdog" — the two happen to coincide on Vulkan.
            unified_memory: integrated,
            // The seam adapter records the decode graph once and replays it (params-driven `_dyn`
            // kernels); the runner compiles the eligible qwen3 decode graph once.
            decode_replay: true,
            combined_gu: true,
            embed_gather: true,
            gpu_sample: true,
            argmax_rows: true,
            argmax_prob: true,
            // Fused per-head RMSNorm + SiLU gate multiply (qwen35 DeltaNet z-gate) — the
            // `rmsnorm_gate` kernel (rmsnorm.comp's -DGATE build). Collapses QkNorm→GatedAct's
            // read-after-write barrier into one dispatch. INFR_NO_GATED_RMSNORM forces the split
            // form for A/B.
            gated_rmsnorm: true,
            // Every KV write/read kernel maps position -> row modulo the cache's row capacity
            // (identity on full-context caches), so SWA layers may get window-sized ring caches.
            kv_swa_ring: true,
            // `execute_static`/the replay tape dispatch straight against the bound buffers (only
            // `Internal` handles get backend scratch — see `alloc_scratch`), so an op writing a
            // bound `Input` writes the caller's memory and the next execute sees it.
            graph_input_inplace: true,
            // An EXL3 weight stays packed and runs on the trellis kernels (plan 31 S7d-3), or,
            // with `exl3.native` off, is dequantized on the host at load and uploaded as dense
            // F16 (plan 31 S7d-1).
            exl3: if tuned.exl3_native {
                infr_core::Exl3Weights::Native
            } else {
                infr_core::Exl3Weights::DenseF16Unpadded
            },
        };

        // Publish this device's descriptor-range ceiling before anything can record a binding
        // against it (see `MAX_STORAGE_BUFFER_RANGE`).
        MAX_STORAGE_BUFFER_RANGE
            .fetch_min(props.limits.max_storage_buffer_range, Ordering::Relaxed);

        // One-line device banner (stderr) — the first thing to check on a portability bug report:
        // which GPU was picked and which kernel tiers are live. `y`/`n` per capability + the
        // subgroup range + shared-mem budget. Printed on every `VulkanBackend::new()` (no
        // process-wide dedup): a single run constructing several backends on the same device (an
        // `infr bench` MTP rep loop; a CPU/Vulkan parity check) now genuinely means one construction
        // per printed line, not a duplicate — `DenseSeamChat`'s MTP chat path shares ONE backend
        // across `warmup()` + every turn (see `chat/vulkan.rs`'s `mtp_vk`), so an ordinary
        // `INFR_MTP=1` run prints exactly one banner again without needing this dedup.
        let yn = |b: bool| if b { "y" } else { "n" };
        // `y(off)`: the device has the packed int8 dot and the backend does not use it
        // (`kernels.vulkan.i8_dot`, the config mask that leaves the dot off in the probe).
        let i8_dot_banner = match (i8_dot_detected, caps.i8_dot) {
            (true, false) => "y(off)",
            (_, used) => yn(used),
        };
        tracing::info!(
            "[infr] GPU: {} | {:?}/{} | f16:{} f16cm:{} bf16:{} bf16dot:{} bf16cm:{} f8:{} \
             f8cm:{} f4cm:{} i8:{} i8dot:{} i8cm:{} cm2:{} cvec:{} cvecf16:{} sgrot:{} \
             subgroup:{}-{} sgp:{} cores:{} shared:{}KB tune:{}",
            caps.name,
            device_arch,
            driver_label,
            yn(caps.f16),
            yn(caps.f16_coopmat()),
            yn(caps.bf16),
            yn(caps.bf16_dot),
            yn(caps.bf16_coopmat()),
            yn(caps.f8),
            yn(caps.f8_coopmat()),
            yn(caps.f4_coopmat()),
            yn(caps.i8),
            i8_dot_banner,
            yn(caps.i8_coopmat()),
            yn(caps.coopmat2),
            yn(caps.coopvec),
            yn(caps.coopvec_f16_f32),
            yn(caps.subgroup_rotate),
            caps.subgroup_min,
            caps.subgroup_max,
            caps.sg_pref,
            // Shader cores (AMD CUs / NVIDIA SMs / Intel Xe-cores), "?" when this device reports
            // none — see `caps::shader_core_count`.
            if caps.compute_units > 0 {
                caps.compute_units.to_string()
            } else {
                "?".to_string()
            },
            caps.max_shared_memory_bytes / 1024,
            tuning_report.hash(),
        );
        // The fp8 tier is opt-in and unvalidated (see `native_gemm_f8cm_q8_0.comp`): say so where
        // the tuning parameter is read, so its output is never mistaken for a supported path's.
        if tuned.gemm_f8cm_enabled {
            tracing::warn!(
                "[infr] gemm_f8cm.enabled: EXPERIMENTAL, not validated on hardware — the fp8 Q8_0 \
                 prefill GEMM casts weights to E4M3 without a scale, losing most of their \
                 precision ({} on this device)",
                if caps.f8_coopmat() {
                    "ENGAGED"
                } else {
                    "inert: no fp8 cooperative matrix"
                }
            );
        }
        // Submit splitter (see `VulkanShared::submit_dispatch_cap`): the initial, pre-measurement
        // cap. `device.submit_dispatches` (`INFR_SUBMIT_DISPATCHES`) overrides it (`0` = never
        // split) — the kill switch if this ever misjudges a device. A non-numeric value is still
        // rejected loudly, now by the env layer, with the SAME text
        // (`ConfigError::Env` renders as `INFR_SUBMIT_DISPATCHES: expected a dispatch count …`).
        // A configured 0 is the kill switch: never split, and never let a measurement arm it.
        let submit_split_disabled = cfg.device.submit_dispatches == Some(0);
        // The unset value is the tuning parameter `submit.initial_dispatches` (its default is
        // `infr_core::initial_submit_dispatch_cap` over the device facts, so `infr tune show`
        // says what the first forward runs with and why).
        let slow_device = facts.slow_class();
        // The work bound (`crate::work`).
        let work = crate::work::WorkModel::new(
            tuned.submit_budget_ms,
            tuned.submit_prior_gflops,
            facts.dot_accelerated,
            facts.reset_prone(),
        );
        let submit_dispatch_cap = cfg
            .device
            .submit_dispatches
            .unwrap_or(tuned.submit_initial_dispatches);
        // The slow-class seed (the parameter's derived default) protects prefill only (see
        // `decode_submit_cap`); a cap set anywhere else — `device.submit_dispatches`, or
        // `submit.initial_dispatches` from a tuning row, a tuning file or the user — applies to
        // every forward, as on an integrated device.
        let initial_cap_is_derived = tuning_report
            .params
            .iter()
            .any(|p| p.key == "submit.initial_dispatches" && p.source == "default");
        let split_prefill_only = prefill_only_seed(
            cfg.device.submit_dispatches,
            initial_cap_is_derived,
            caps.integrated,
            slow_device,
            submit_dispatch_cap,
        );
        // Integrated GPUs run a DIFFERENT shape of forward (smaller prefill chunk, and the whole
        // pass split across several submits so no single command buffer can trip the GPU's hang
        // watchdog), so say so out loud: it is the first thing to check when an iGPU run hangs or
        // prefills slowly. Silent on every discrete device (nothing changed there).
        if caps.integrated {
            tracing::info!(
                "[infr] GPU: INTEGRATED (cu:{}) — prefill chunk {} rows, forward split every {} \
                 dispatches to stay under the GPU hang watchdog; INFR_UBATCH / \
                 INFR_SUBMIT_DISPATCHES override",
                if caps.compute_units > 0 {
                    caps.compute_units.to_string()
                } else {
                    "?".to_string()
                },
                tuned.submit_ubatch_rows,
                submit_dispatch_cap,
            );
        }
        // On a unified-memory part the budget guard counts EVERY heap, not just the device-local
        // one (see `vram_info`) — a materially different capacity, and the second thing to check
        // when an iGPU either loads a model you didn't expect to fit or starts swapping. Print the
        // number it will actually budget against. Silent on every discrete device.
        if caps.unified_memory {
            let mp = unsafe { instance.get_physical_device_memory_properties(physical_device) };
            let (mut all, mut dev_local) = (0u64, 0u64);
            for heap in &mp.memory_heaps[..mp.memory_heap_count as usize] {
                all += heap.size;
                if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    dev_local += heap.size;
                }
            }
            tracing::info!(
                "[infr] GPU: UNIFIED MEMORY — budgeting against all {} heaps ({}), not the \
                 device-local slice alone ({}); this GPU's memory IS system RAM{}",
                mp.memory_heap_count,
                fmt_bytes(all),
                fmt_bytes(dev_local),
                match vram_cap(cfg.kernels.vulkan.vram_limit, all) {
                    Some(cap) => format!("; INFR_VRAM_LIMIT caps that at {}", fmt_bytes(cap)),
                    None => String::new(),
                },
            );
        }

        // The held-buffer cache's budget, in bytes (`recycle.rs`).
        let act_recycle_bytes = vkcfg.act_recycle_mb.saturating_mul(1 << 20);

        // ── on-disk pipeline cache (see `pcache.rs`) ───────────────────────────
        cleanup.pcache = crate::pcache::PcachePersist::new(&props, vkcfg.pipeline_cache_disk);
        let initial = cleanup
            .pcache
            .as_ref()
            .and_then(|p| p.load())
            .unwrap_or_default();
        let mut pc_info = vk::PipelineCacheCreateInfo::default();
        if !initial.is_empty() {
            pc_info = pc_info.initial_data(&initial);
        }
        // A corrupt-but-well-enveloped blob can still fail creation: retry empty, never fatal.
        let pipeline_cache = unsafe { device.create_pipeline_cache(&pc_info, None) }
            .or_else(|_| unsafe {
                device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
            })
            .unwrap_or(vk::PipelineCache::null());
        cleanup.pipeline_cache = pipeline_cache;

        // Built before `device` moves into `VulkanShared` below.
        let push_descriptor =
            has_push_descriptor.then(|| ash::khr::push_descriptor::Device::new(instance, &device));

        // External-memory fd loader (`vkGetMemoryFdKHR`/`vkGetMemoryFdPropertiesKHR`) — present only
        // when the device extension was enabled above. `Some` here is the sole gate the P2P path
        // checks (`p2p.rs`); `None` = this backend offers no host-less cross-device transport.
        let external_memory_fd =
            has_ext_mem_fd.then(|| ash::khr::external_memory_fd::Device::new(instance, &device));
        // External-semaphore fd loader (`vkGetSemaphoreFdKHR`/`vkImportSemaphoreFdKHR`) — the gate for
        // the tensor-parallel GPU-side all-reduce sync. `Some` only when the fd ext AND the timeline
        // feature are both present (both enabled above); else the all-reduce uses the host fence.
        let external_semaphore_fd =
            has_ext_sem.then(|| ash::khr::external_semaphore_fd::Device::new(instance, &device));

        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        // Probed for UMA parts ONLY — on a discrete card the non-device-local heap is host RAM
        // across PCIe and must never receive a GpuOnly buffer (see `probe_uma_overflow_type`).
        let uma_overflow_type = caps
            .unified_memory
            .then(|| probe_uma_overflow_type(&mem_props))
            .flatten();
        // Same probe, but WITHOUT the UMA gate — on a discrete card this resolves to the GTT
        // host-visible type (system RAM over PCIe). Only the opt-in KV-overflow path uses it.
        let host_overflow_type = probe_uma_overflow_type(&mem_props);

        let gpu_wait = gpu_wait::GpuWait::new(
            &device,
            gpu_wait_timeout_ms,
            has_device_fault.then(|| ash::ext::device_fault::Device::new(instance, &device)),
        )?;

        // Success: the device/pool/pipeline_cache/pcache now move into `VulkanShared` (which owns
        // their destruction and tripwire disarm). Disarm so `cleanup`'s Drop is a no-op and never
        // double-frees them.
        let pcache = cleanup.pcache.take();
        cleanup.armed = false;

        let vram_limit = cfg.kernels.vulkan.vram_limit;
        let vram_breakdown = cfg.prof.vram;
        // SAFETY (`Pool::new`'s contract, where each part is upheld):
        // - `device` outlives the pool, and the GPU is done with every block before it is freed or
        //   the pool is dropped: `VulkanShared` owns both, and its `Drop` drains the queue
        //   (`wait_queue_idle`), returns without touching either when that fails (a hung device
        //   leaks the pool and the device), and otherwise drops the pool (`ManuallyDrop::drop`)
        //   before `destroy_device`. A buffer's memory is freed in `VkBuffer::drop` next to its
        //   `vkDestroyBuffer`, which Vulkan already requires the GPU to be done with, and a
        //   poisoned backend (`gpu_wait`) leaks it instead of freeing it.
        // - the device is Vulkan 1.1 or later, and its
        //   `bufferDeviceAddress` feature is enabled: `has_bda` is hard-required above, and it
        //   includes the 1.1 floor.
        // - `mem_props` are `physical_device`'s.
        // - nothing else frees or unmaps a pooled block: the pool is the only holder of its
        //   `VkDeviceMemory` handles, which are used to bind buffers and nothing else, and the
        //   backend's own allocations (`p2p.rs`, the UMA probe's host import) are never pooled
        //   ones.
        let pool = unsafe {
            pool::Pool::new(
                device.clone(),
                mem_props,
                max_mem_alloc_size,
                pool::BlockSizing::from_tuning(&tuned, has_mem_budget),
                vram_breakdown,
            )
        };
        let llc_store = llc::store_dir(&cfg);
        let backend = Self {
            moe_pager: Mutex::new(None),
            dense_pager: Mutex::new(None),
            bda_weight_arena: Mutex::new(None),
            exl3_scratch: Mutex::new(None),
            weight_aliases: std::sync::RwLock::new(crate::pager::WeightAliases::default()),
            moe_paged_layers: Mutex::new(Vec::new()),
            unused_binding: OnceLock::new(),
            rope_freq_tables: Mutex::new(HashMap::new()),
            cfg,
            shared: Arc::new(VulkanShared {
                instance,
                physical_device,
                device,
                queue,
                queue_family_index,
                cmd_pool: Mutex::new(cmd_pool),
                pool: ManuallyDrop::new(pool),
                caps,
                has_mem_budget,
                budget_ceiling: OnceLock::new(),
                vram_limit,
                max_mem_alloc_size,
                kv_alloc_cost: OnceLock::new(),
                max_memory_allocations: u64::from(props.limits.max_memory_allocation_count),
                raw_memory_allocations: AtomicU64::new(0),
                kernel_limits: crate::caps::KernelLimits::of(
                    &props.limits,
                    sgsize_props.max_compute_workgroup_subgroups,
                ),
                rte_f16: AtomicBool::new(false),
                wave64,
                slow_device,
                i8cm_layout: OnceLock::new(),
                push_descriptor,
                external_memory_fd,
                has_dma_buf: has_ext_mem_dma_buf,
                #[cfg(test)]
                external_memory_host: has_ext_mem_host,
                driver_id: device_probe
                    .driver_id_reported
                    .then_some(device_probe.driver_id),
                external_semaphore_fd,
                kernels: Mutex::new(HashMap::new()),
                base_pipelines: Mutex::new(HashMap::new()),
                work,
                pipeline_cache,
                pcache,
                weight_pb: Mutex::new(None),
                device_used: AtomicU64::new(0),
                act_live: AtomicU64::new(0),
                act_peak: AtomicU64::new(0),
                act_recycler: Mutex::new(recycle::Recycler::new(act_recycle_bytes)),
                act_held: AtomicU64::new(0),
                vram_checkpoints: VramCheckpoints::default(),
                decode_recordings: AtomicU64::new(0),
                precision: precision::PrecisionLog::default(),
                dense_epoch_move_in: AtomicU64::new(0),
                i8cm_kq_counts: [const { AtomicU64::new(0) }; 3],
                linear_tier_counts: [const { AtomicU64::new(0) }; 3],
                static_executes: AtomicU64::new(0),
                arena_barriers: AtomicU64::new(0),
                submit_dispatch_cap: AtomicUsize::new(submit_dispatch_cap),
                split_prefill_only: AtomicBool::new(split_prefill_only),
                submit_split_disabled,
                segment_ts_period,
                segment_ts_bits,
                host_query_reset,
                tuning: tuned,
                tuning_report,
                llc_store,
                llc: OnceLock::new(),
                segment_gpu_ns: AtomicU64::new(0),
                untimed_segments: AtomicU64::new(0),
                segment_cuts: [const { AtomicU64::new(0) }; SegmentCut::COUNT],
                work_splits: AtomicU64::new(0),
                work_split_ranges: AtomicU64::new(0),
                last_forward_dispatches: AtomicU64::new(0),
                work_estimated_ns: AtomicU64::new(0),
                uma_overflow_type,
                host_overflow_type,
                kv_spill: SpillTally::default(),
                kv_spill_reserve: AtomicU64::new(0),
                staging_ring: Mutex::new(None),
                ring_placement: OnceLock::new(),
                gpu_wait,
            }),
        };

        // Before the backend allocates anything (the probes below are its first allocations), so
        // the line shows what the driver holds for the device, queue and pipeline cache alone.
        if backend.cfg.prof.vram {
            vram_checkpoint(&backend.shared, "backend open", false);
        }
        // Before anything reads the memory budget: see `probe_kv_alloc_cost`.
        backend.shared.kv_alloc_cost();
        // After it, so the ceilings are read with none of its probes held, and before anything
        // else reads the budget.
        let ceiling = match ceiling_kind(
            cfg!(windows),
            &device_probe,
            backend.shared.caps.unified_memory,
            backend.shared.has_mem_budget,
            backend.shared.tuning.wddm_budget_pct,
        ) {
            CeilingKind::AnvProbe => {
                probe_budget_ceiling(&backend.shared).map(BudgetCeiling::AnvTracked)
            }
            CeilingKind::Wddm(pct) => {
                wddm_discrete_budget_ceiling(&backend.shared, pct).map(BudgetCeiling::WddmPhysical)
            }
            CeilingKind::None => None,
        };
        backend.shared.budget_ceiling.get_or_init(|| ceiling);

        // `kernels.vulkan.vram_limit`: say what every budget on this device will be measured
        // against, beside the device's own figure, so a limited run's numbers are not read as the
        // device's — and say so too when the limit is set but changes nothing.
        if let Some(limit) = vram_limit {
            let v = vram_info(&backend.shared, true);
            match v.limited_from {
                Some(real) => tracing::warn!(
                    "[infr] GPU: VRAM LIMIT — budgeting against {} of this device's {} \
                     (INFR_VRAM_LIMIT / kernels.vulkan.vram_limit); the context fit, placement \
                     and the allocation guard all see the limit",
                    fmt_bytes(v.total),
                    fmt_bytes(real),
                ),
                None => tracing::info!(
                    "[infr] GPU: VRAM LIMIT {} is at or above this device's {}: no effect",
                    fmt_bytes(limit.resolve(v.total)),
                    fmt_bytes(v.total),
                ),
            }
        }
        if let Some(msg) = kv_overflow_no_budget_warning(
            kv_overflow_enabled(&backend.cfg),
            backend.cfg.kv.overflow_specified,
            backend.shared.caps.unified_memory,
            backend.shared.has_mem_budget,
        ) {
            tracing::warn!("{msg}");
        }

        // Before any other kernel is built: every f16 kernel compiled from here on is patched or not
        // according to what this finds.
        backend.arm_f16_rounding(rte_f16_supported);
        // The int8 coopmat tier's accumulator-layout check — a real dispatch, so it can only run
        // once the backend exists. No-op unless that tier is actually asked for.
        backend.verify_i8_coopmat_layout();
        // The wave64 path's one assumption about the driver, measured before any kernel relies on
        // it: a failure refuses the device (or the forced path) instead of computing wrong.
        if backend.shared.wave64 {
            let layout = backend
                .run_wave64_probe()
                .and_then(|out| crate::caps::check_wave64_layout(&out).map_err(be));
            if let Err(e) = layout {
                return Err(be(format!(
                    "the wave64 path is unsafe on this driver ({e}) — falling back to another \
                     backend"
                )));
            }
        }

        Ok(backend)
    }
}
