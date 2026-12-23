//! The extension-list phase of device init, and the tuning parameters settled after it.

use super::*;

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
