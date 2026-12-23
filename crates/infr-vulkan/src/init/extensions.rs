//! The extension phases of device init: what the device lists, the names enabled, and the tuning
//! parameters settled after that.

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

/// Which of the extensions init may enable the device lists, the feature bits ash has no struct
/// for, and whether it lists the external-semaphore fd ops.
pub(super) fn probe_extensions(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    has_ext: &dyn Fn(&CStr) -> bool,
    chain: crate::caps::ChainSupport,
    push_desc: bool,
) -> (ExtPresence, crate::vkext::PostAshFeatures, bool) {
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
    // op extension needs enabling; the timeline-semaphore feature (core 1.2) is probed by
    // `probe_features` and enabled on the device. GATED:
    // a device lacking either reports no support and the all-reduce falls back to the host fence.
    // `VK_EXT_external_semaphore_fd` uses OPAQUE_FD (same-driver cross-device, which the dGPU+iGPU
    // pair here both being RADV satisfies).
    let has_ext_sem_fd = has_ext(c"VK_KHR_external_semaphore_fd");
    // Lets every dispatch bind its buffers with one `cmd_push_descriptor_set` recorded
    // straight into the command buffer instead of `alloc_set` (pool allocate) +
    // `update_descriptor_sets` (a separate driver call) + `cmd_bind_descriptor_sets` per op —
    // measured as a real per-forward host-side cost at small-m shapes (many-op graphs where
    // GPU busy time is small, so the fixed per-dispatch descriptor churn is a bigger fraction
    // of wall time). Near-universally supported (desktop RADV/NVIDIA/Intel); the pooled path
    // stays as a fallback for drivers that lack it (e.g. some portability/MoltenVK builds).
    // `kernels.vulkan.push_desc = false` (`INFR_PUSH_DESC=0`) forces the pooled-classic
    // fallback even when the extension exists — lets a RADV dev box exercise the code path a
    // driver WITHOUT push descriptors takes (field report: teardown validation findings on
    // Intel Arc/ANV that RADV runs never reproduce because the classic pools are never created
    // here). Test/diagnosis knob only.
    let has_push_descriptor = has_ext(c"VK_KHR_push_descriptor") && push_desc;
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
    (present, post_ash, has_ext_sem_fd)
}

/// The extension names to enable, only available ones, and whether `VK_EXT_device_fault` is one.
pub(super) fn device_extensions(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    dev_props: &vk::PhysicalDeviceProperties,
    has_ext: &dyn Fn(&CStr) -> bool,
    present: &ExtPresence,
    features: &Features,
    tiers: &Tiers,
) -> (Vec<*const std::ffi::c_char>, bool) {
    let ExtPresence {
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
        ..
    } = *present;
    let Features {
        has_ext_sem,
        host_query_reset,
        has_16bit_storage,
        has_8bit_storage,
        has_memmodel,
        has_memmodel_dev,
        has_sgsize,
        has_full_sg,
        has_int8,
        ..
    } = *features;
    let Tiers {
        has_f16,
        has_coop_matrix,
        has_f4_coopmat,
        has_coopmat2,
        has_coopvec,
        has_subgroup_rotate,
        enable_bf16_ext,
        enable_f8_ext,
        has_i8_dot,
        ..
    } = *tiers;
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
    if (has_f16 || has_int8) && dev_props.api_version < vk::API_VERSION_1_2 && has_f16_int8_ext {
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
    if (has_sgsize || has_full_sg) && dev_props.api_version < vk::API_VERSION_1_3 && has_sgsize_ext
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
    // chained into `device_ci` by `create_logical_device` with only the active bits set.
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
    // External-memory fd ops + dma-buf handle type for the cross-device P2P transport (gated — see
    // the probe in `features.rs`). `VK_KHR_external_memory` itself is core in 1.1 and needs no
    // enable.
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
    // feature is enabled via `timeline_sem_ci` chained into `device_ci` by `create_logical_device`.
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
    let has_device_fault = gpu_wait::device_fault_supported(instance, physical_device, has_ext);
    if has_device_fault {
        ext_ptrs.push(ash::ext::device_fault::NAME.as_ptr());
    }

    (ext_ptrs, has_device_fault)
}

/// Turn off the tuning parameters whose kernels this device cannot build, noting why.
pub(super) fn settle_tier_params(
    tuned: &mut tuning::Tuning,
    tuning_report: &mut tuning::TuningReport,
    sg_ops: vk::SubgroupFeatureFlags,
    has_coopmat2: bool,
    coopmat_f16: Option<(u32, u32, u32)>,
    coopmat_f8: Option<(u32, u32, u32)>,
) {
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
}

/// Note the memory parameters this device leaves unread or forces.
pub(super) fn note_memory_params(
    tuned: &tuning::Tuning,
    tuning_report: &mut tuning::TuningReport,
    integrated: bool,
    has_mem_budget: bool,
) {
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
}
