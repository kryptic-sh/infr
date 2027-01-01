//! The logical-device phase of device init: the feature chain the device is created with.

use super::*;

/// The logical device on `queue_family_index`, with `ext_ptrs` enabled and the feature chain for
/// what the query and capability phases chose.
pub(super) fn create_logical_device(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
    ext_ptrs: &[*const std::ffi::c_char],
    has_device_fault: bool,
    features: &Features,
    tiers: &Tiers,
) -> Result<ash::Device> {
    let Features {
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
        has_sync2,
        ..
    } = *features;
    let Tiers {
        has_f16,
        coopmat_f8,
        coopmat_bf16,
        has_coop_matrix,
        has_f4_coopmat,
        has_bf16,
        has_bf16_dot,
        has_f8,
        has_coopmat2,
        has_coopvec,
        has_subgroup_rotate,
        enable_bf16_ext,
        enable_f8_ext,
        has_i8_dot,
    } = *tiers;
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
    // Chained below only when `has_i8_dot` — see the ext_ptrs comment in `device_extensions`.
    let mut intdot_ci = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
        .shader_integer_dot_product(true);
    // Buffer-device-address — hard-required by `probe_features`, so always enabled (the paged-MoE
    // arena is addressed by a `VkDeviceAddress`). Core in 1.2, promoted from
    // VK_KHR_buffer_device_address, so it needs no device extension on a 1.3 device — only the
    // feature enable.
    let mut bda_ci =
        vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
    // Timeline semaphore — enabled only when the external-semaphore all-reduce path is available
    // (chained below when `has_ext_sem`).
    let mut timeline_sem_ci =
        vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);

    // Core 1.0 features (shaderInt16 — see the probe comment in `probe_features`): passed via
    // `enabled_features`, NOT a pNext-chained `PhysicalDeviceFeatures2` (the two are mutually
    // exclusive per the spec; this device_ci never chains `PhysicalDeviceFeatures2` itself, only
    // extension-specific feature structs, so `enabled_features` is the correct, conflict-free
    // slot for it).
    let core_features = vk::PhysicalDeviceFeatures::default()
        .shader_int16(has_int16)
        .shader_int64(has_int64)
        .shader_float64(has_float64);
    let mut device_ci = vk::DeviceCreateInfo::default()
        .queue_create_infos(std::slice::from_ref(&queue_ci))
        .enabled_extension_names(ext_ptrs)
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
    let mut sync2_ci = vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
    if has_sync2 {
        device_ci = device_ci.push_next(&mut sync2_ci);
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
        // SAFETY: `bf16_ci` is a local that outlives `create_device` below, and `enable_bf16_ext`
        // also put its extension in `ext_ptrs` (`device_extensions`).
        unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut bf16_ci) };
    }
    if enable_f8_ext {
        // SAFETY: `f8_ci` is a local that outlives `create_device` below, and `enable_f8_ext` also
        // put its extension in `ext_ptrs` (`device_extensions`).
        unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut f8_ci) };
    }
    if has_f4_coopmat {
        // SAFETY: `ocp_ci` is a local that outlives `create_device` below, and `has_f4_coopmat`
        // also put its extension in `ext_ptrs` (`device_extensions`).
        unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut ocp_ci) };
    }
    if has_coopmat2 {
        // SAFETY: `coopmat2_ci` is a local that outlives `create_device` below, and `has_coopmat2`
        // also put its extension in `ext_ptrs` (`device_extensions`).
        unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut coopmat2_ci) };
    }
    if has_coopvec {
        // SAFETY: `coopvec_ci` is a local that outlives `create_device` below, and `has_coopvec`
        // also put its extension in `ext_ptrs` (`device_extensions`).
        unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut coopvec_ci) };
    }
    if has_subgroup_rotate {
        // SAFETY: `sgrot_ci` is a local that outlives `create_device` below, and
        // `has_subgroup_rotate` also put its extension in `ext_ptrs` (`device_extensions`).
        unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut sgrot_ci) };
    }

    // SAFETY: `device_ci` and all it points at are locals alive here; the extensions named are ones
    // the device lists and the features asked for are ones it reported.
    unsafe { instance.create_device(physical_device, &device_ci, None) }
        .map_err(|e| be(format!("create_device: {e}")))
}

/// The device's resettable command pool on `queue_family_index`, registered with `cleanup`.
pub(super) fn create_command_pool(
    device: &ash::Device,
    queue_family_index: u32,
    cleanup: &mut DeviceCleanup,
) -> Result<vk::CommandPool> {
    // SAFETY: `device` was created with queue family `queue_family_index`, and the create info is a
    // local.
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
    Ok(cmd_pool)
}
