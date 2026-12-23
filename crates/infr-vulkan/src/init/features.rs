//! The feature-query phase of device init.

use super::*;

/// Which of the extensions init may enable are there to use, one flag per extension the device
/// lists; `has_push_descriptor` also needs `kernels.vulkan.push_desc`, and `has_ext_mem_host` a
/// test build.
#[derive(Clone, Copy)]
pub(super) struct ExtPresence {
    pub(super) has_16bit_storage_ext: bool,
    pub(super) has_8bit_storage_ext: bool,
    pub(super) has_sgsize_ext: bool,
    pub(super) has_f16_int8_ext: bool,
    pub(super) has_memmodel_ext: bool,
    pub(super) has_bda_ext: bool,
    pub(super) has_timeline_ext: bool,
    pub(super) has_host_reset_ext: bool,
    pub(super) has_i8_dot_ext: bool,
    pub(super) has_subgroup_ext: bool,
    pub(super) has_mem_budget: bool,
    pub(super) has_ext_mem_fd: bool,
    pub(super) has_ext_mem_dma_buf: bool,
    pub(super) has_ext_mem_host: bool,
    pub(super) has_push_descriptor: bool,
    pub(super) has_f8_ext: bool,
    pub(super) has_ocp_ext: bool,
    pub(super) has_bf16_ext: bool,
    pub(super) has_coopvec_ext: bool,
    pub(super) has_subgroup_rotate_ext: bool,
    pub(super) has_coop_matrix_ext: bool,
}

/// The device's features as the queries report them. No config mask is applied yet, save that
/// `sg_mode` and `wave64` already follow `kernels.vulkan.force_wave64`.
#[derive(Clone, Copy)]
pub(super) struct Features {
    pub(super) has_int16: bool,
    pub(super) has_int64: bool,
    pub(super) has_ext_sem: bool,
    pub(super) host_query_reset: bool,
    pub(super) has_16bit_storage: bool,
    pub(super) has_8bit_storage: bool,
    pub(super) has_memmodel: bool,
    pub(super) has_memmodel_dev: bool,
    pub(super) has_sgsize: bool,
    pub(super) has_full_sg: bool,
    pub(super) has_int8: bool,
    pub(super) chain: crate::caps::ChainSupport,
    pub(super) post_ash: crate::vkext::PostAshFeatures,
    pub(super) has_f16: bool,
    pub(super) has_intdot_feature: bool,
    pub(super) has_coop_ext_feat: bool,
    pub(super) sg_mode: crate::caps::SubgroupMode,
    pub(super) sg_ops: vk::SubgroupFeatureFlags,
    pub(super) wave64: bool,
}

/// The extension flags and feature bits of `physical_device`, and the subgroup mode they give. A
/// device without the device-address path is refused here.
pub(super) fn probe_features(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    dev_props: &vk::PhysicalDeviceProperties,
    has_ext: &dyn Fn(&CStr) -> bool,
    cfg: &Config,
) -> Result<(ExtPresence, Features)> {
    let vkcfg = &cfg.kernels.vulkan;
    let chain = crate::caps::ChainSupport::from_device(dev_props.api_version, has_ext);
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
    // on hardware acceleration (`integerDotProduct4x8BitPackedSignedAccelerated`) in the capability
    // phase, so emulated paths stay on float.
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
    // Both are GATED: a device lacking them simply reports no P2P support (`caps`, in `init.rs`),
    // the default single-device path is untouched, and no P2P handle type is offered.
    let has_ext_mem_fd = has_ext(c"VK_KHR_external_memory_fd");
    let has_ext_mem_dma_buf = has_ext(c"VK_EXT_external_memory_dma_buf");
    // Host-pointer import, for the unified-memory placement probe (`uma_probe.rs`) alone: no
    // production path imports host memory, so only a test build enables it.
    let has_ext_mem_host = cfg!(test) && has_ext(c"VK_EXT_external_memory_host");
    // External SEMAPHORE fd — the tensor-parallel all-reduce orders a peer's cross-device read
    // after this device's GPU-side signal with NO host round-trip: export a timeline semaphore as
    // an fd here, import it on the peer, signal a value on this device's submit and wait it on the
    // peer's (see `tp_sem.rs`). `VK_KHR_external_semaphore` is core in Vulkan 1.1, so only the fd
    // op extension needs enabling; the timeline-semaphore feature (core 1.2) is probed here and
    // enabled on the device. GATED: a device lacking either reports no support and the all-reduce
    // falls back to the host fence. `VK_EXT_external_semaphore_fd` uses OPAQUE_FD (same-driver
    // cross-device, which the dGPU+iGPU pair here both being RADV satisfies).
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
    // watchdog reset discarded leaves them reliably unavailable
    // (`recorder::pending::account_segment`).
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
    // `shaderIntegerDotProduct` one fixed where the device is created — detected via caps but never
    // chained into `device_ci`, so vkCreateShaderModule for those kernels violated the VUID under
    // validation.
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
    let has_16bit_storage = chain.storage_16bit && storage16_feat.storage_buffer16_bit_access != 0;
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
    // ── subgroup width ── set before the coopmat tiers are picked; wave64 turns them off.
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
    // enumeration in the capability phase — the ext bit does NOT imply f16 support (the spec only
    // promises a unit exists, not that it does f16), so we don't assume it.
    let has_coop_ext_feat = has_coop_matrix_ext && coopmat_feat.cooperative_matrix != 0;
    let has_intdot_feature = intdot_feat.shader_integer_dot_product != 0;

    let present = ExtPresence {
        has_16bit_storage_ext,
        has_8bit_storage_ext,
        has_sgsize_ext,
        has_f16_int8_ext,
        has_memmodel_ext,
        has_bda_ext,
        has_timeline_ext,
        has_host_reset_ext,
        has_i8_dot_ext,
        has_subgroup_ext,
        has_mem_budget,
        has_ext_mem_fd,
        has_ext_mem_dma_buf,
        has_ext_mem_host,
        has_push_descriptor,
        has_f8_ext,
        has_ocp_ext,
        has_bf16_ext,
        has_coopvec_ext,
        has_subgroup_rotate_ext,
        has_coop_matrix_ext,
    };
    let features = Features {
        has_int16,
        has_int64,
        has_ext_sem,
        host_query_reset,
        has_16bit_storage,
        has_8bit_storage,
        has_memmodel,
        has_memmodel_dev,
        has_sgsize,
        has_full_sg,
        has_int8,
        chain,
        post_ash,
        has_f16,
        has_intdot_feature,
        has_coop_ext_feat,
        sg_mode,
        sg_ops,
        wave64,
    };
    Ok((present, features))
}
