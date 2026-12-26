//! The property query of the capability phase.

use super::*;

/// What the capability phase reads from the device's property chain, as plain values.
pub(super) struct PropertyFacts {
    pub(super) props: vk::PhysicalDeviceProperties,
    pub(super) rte_f16_supported: bool,
    pub(super) max_mem_alloc_size: u64,
    pub(super) device_name: String,
    pub(super) subgroup_min: u32,
    pub(super) subgroup_max: u32,
    /// The device can pin a subgroup of 8.
    pub(super) pins_8: bool,
    /// The device can pin a subgroup of 16.
    pub(super) pins_16: bool,
    pub(super) max_compute_workgroup_subgroups: u32,
}

/// Query the device's properties, with the structs `chain` says it exposes.
pub(super) fn query_properties(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    chain: crate::caps::ChainSupport,
    sg_mode: crate::caps::SubgroupMode,
    subgroup_width: Option<u32>,
    has_sgsize: bool,
) -> PropertyFacts {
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
    // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
    // destroyed. Every struct chained is one this device exposes (the guards above), and each is a
    // local that outlives the call.
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
    let props = props2.properties;
    let rte_f16_supported = float_controls.shader_rounding_mode_rte_float16 == vk::TRUE;
    // 0 = not reported → fall back to the Vulkan-guaranteed floor (2^30 = 1 GiB).
    let max_mem_alloc_size = if maint3_props.max_memory_allocation_size == 0 {
        1 << 30
    } else {
        maint3_props.max_memory_allocation_size
    };
    let device_name = device_name(&props);
    // (0,0) when subgroup-size-control is unsupported: can't pin any size — the adapter treats
    // that as "no 32-pin available" and uses the driver's default subgroup for the fallback.
    // Under `kernels.vulkan.force_wave64` the range reads [64, 64], so every tier decision
    // downstream sees what a wave64-only device would report.
    let (subgroup_min, subgroup_max) = match sg_mode {
        crate::caps::SubgroupMode::Native {
            width: 64,
            forced: true,
        } => (64, 64),
        crate::caps::SubgroupMode::Narrow {
            width,
            forced: true,
        } => (width, width),
        crate::caps::SubgroupMode::Native { width: 32, .. } if subgroup_width == Some(32) => {
            (32, 32)
        }
        _ if has_sgsize => (
            sgsize_props.min_subgroup_size,
            sgsize_props.max_subgroup_size,
        ),
        _ => (0, 0),
    };
    let pins_8 = has_sgsize && subgroup_min <= 8 && 8 <= subgroup_max;
    let pins_16 = has_sgsize && subgroup_min <= 16 && 16 <= subgroup_max;
    let max_compute_workgroup_subgroups = sgsize_props.max_compute_workgroup_subgroups;
    PropertyFacts {
        props,
        rte_f16_supported,
        max_mem_alloc_size,
        device_name,
        subgroup_min,
        subgroup_max,
        pins_8,
        pins_16,
        max_compute_workgroup_subgroups,
    }
}
