//! The feature-query phase of device init.

use super::*;

/// The device's features as the queries report them. No config mask is applied yet, save that
/// `sg_mode` and `wave64` already follow `kernels.vulkan.force_wave64`.
#[derive(Clone, Copy)]
pub(super) struct Features {
    pub(super) has_int16: bool,
    pub(super) has_int64: bool,
    /// `shaderFloat64`: the f64 arithmetic DiffusionGemma's canvas step sums its entropy bound in
    /// (`dg_canvas_step.comp`, [`Backend::device_canvas_step`](infr_core::backend::Backend::device_canvas_step)).
    pub(super) has_float64: bool,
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
    pub(super) has_sync2: bool,
    pub(super) has_coop_ext_feat: bool,
    pub(super) sg_mode: crate::caps::SubgroupMode,
    pub(super) sg_probe: crate::caps::SubgroupProbe,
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
    let (present, post_ash, has_ext_sem_fd) =
        probe_extensions(instance, physical_device, has_ext, chain, vkcfg.push_desc);
    let ExtPresence {
        has_coop_matrix_ext,
        ..
    } = present;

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
    // Synchronization2 (required of a Vulkan 1.3 device, probed all the same): its access flags
    // tell a storage read from a uniform or sampled one (`recorder/hazard.rs`).
    let mut sync2_feat = vk::PhysicalDeviceSynchronization2Features::default();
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
    // Without it they are reset in the command buffer.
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
    if chain.synchronization2 {
        feat2 = feat2.push_next(&mut sync2_feat);
    }
    // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
    // destroyed. Every struct chained is one this device exposes (the guards above), and each is a
    // local that outlives the call. The device's version is checked below, not before this call.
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
    // 64-bit float arithmetic: the canvas step's entropy bound, whose f64 accumulation reproduces
    // the host's exactly. Only `dg_canvas_step.comp` declares the capability; a device without it
    // keeps that step on the host (`Backend::device_canvas_step`).
    let has_float64 = feat2.features.shader_float64 != 0;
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
        // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
        // destroyed.
        let p = unsafe { instance.get_physical_device_properties(physical_device) };
        let name = device_name(&p);
        return Err(be(device_address_refusal(&name, p.api_version)));
    }
    let has_f16 = chain.shader_f16_int8 && f16_feat.shader_float16 != 0;
    let has_memmodel = chain.memory_model && memmodel_feat.vulkan_memory_model != 0;
    let has_memmodel_dev =
        chain.memory_model && memmodel_feat.vulkan_memory_model_device_scope != 0;
    let has_sgsize = chain.subgroup_size_control && sgsize_feat.subgroup_size_control != 0;
    let has_full_sg = chain.subgroup_size_control && sgsize_feat.compute_full_subgroups != 0;
    // ── subgroup width ── set before the coopmat tiers are picked; wave64 turns them off.
    let (sg_mode, sg_probe) = {
        let mut sg_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut sgsize_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default();
        if chain.subgroup_props {
            p2 = p2.push_next(&mut sg_props);
        }
        if chain.subgroup_size_control {
            p2 = p2.push_next(&mut sgsize_props);
        }
        // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
        // destroyed. Every struct chained is one this device exposes (the guards above), and each
        // is a local that outlives the call.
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
        let mode = crate::caps::subgroup_mode(&probe, vkcfg.force_wave64, vkcfg.subgroup_width)
            .map_err(|e| be(format!("{e} — falling back to another backend")))?;
        (mode, probe)
    };
    let wave64 = sg_mode.is_wave64();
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
    let has_sync2 = chain.synchronization2 && sync2_feat.synchronization2 != 0;

    let features = Features {
        has_int16,
        has_int64,
        has_float64,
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
        has_sync2,
        has_coop_ext_feat,
        sg_mode,
        sg_probe,
        wave64,
    };
    Ok((present, features))
}
