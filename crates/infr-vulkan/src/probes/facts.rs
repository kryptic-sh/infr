//! What a physical device reports: its facts and its cooperative matrix and vector shapes.

use super::*;

// ── VK_NV_cooperative_matrix2 property structs (ash 0.38 has no bindings for this extension) ───
// Feature struct (`Coopmat2FeaturesNv`) lives in `vkext.rs` alongside the other post-ash feature
// structs. Field order, types and `sType` values transcribed from `vulkan_core.h`. `#[repr(C)]`
// and field ORDER are the driver ABI — do not reorder. Nothing here is ever chained unless the
// device advertises the extension (see `probe_coopmat2`).

const ST_COOPMAT2_FLEXIBLE_DIMENSIONS_NV: i32 = 1_000_593_001;

const ST_COOPMAT2_PROPERTIES_NV: i32 = 1_000_593_002;

#[repr(C)]
#[derive(Clone, Copy)]
struct Coopmat2PropertiesNv {
    pub(crate) s_type: vk::StructureType,
    pub(crate) p_next: *mut std::ffi::c_void,
    workgroup_scope_max_workgroup_size: u32,
    pub(crate) flexible_dimensions_max_dimension: u32,
    workgroup_scope_reserved_shared_memory: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CoopmatFlexibleDimensionsNv {
    pub(crate) s_type: vk::StructureType,
    pub(crate) p_next: *mut std::ffi::c_void,
    pub(crate) m_granularity: u32,
    pub(crate) n_granularity: u32,
    pub(crate) k_granularity: u32,
    pub(crate) a_type: vk::ComponentTypeKHR,
    pub(crate) b_type: vk::ComponentTypeKHR,
    pub(crate) c_type: vk::ComponentTypeKHR,
    pub(crate) result_type: vk::ComponentTypeKHR,
    pub(crate) saturating_accumulation: vk::Bool32,
    pub(crate) scope: vk::ScopeKHR,
    pub(crate) workgroup_invocations: u32,
}

type PfnGetCoopmatFlexibleDimensionsNv = unsafe extern "system" fn(
    vk::PhysicalDevice,
    *mut u32,
    *mut CoopmatFlexibleDimensionsNv,
) -> vk::Result;

/// Probe `VK_NV_cooperative_matrix2` into the facts [`crate::caps::check_coopmat2_support`] decides
/// over. Pure query, no policy: every early return leaves the corresponding fact at its "not
/// established" value (`has_ext` false, `flexible_dimensions_reported` false), which is what makes
/// the gate refuse.
///
/// NOT VALIDATED against a device that PASSES the gate. The only device on this machine advertising
/// the extension was lavapipe (the software rasterizer), which the gate refused; the discrete
/// RX 7900 XTX on RADV does not advertise it at all, so this function returns at the first line
/// there. What has been run here is the extension-absent path and lavapipe's extension-present
/// path — never a successful one. lavapipe is no longer listed (CPU devices take no `VulkanN`
/// index), so the extension-present path is not exercised any more.
pub fn probe_coopmat2(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    has_ext: &dyn Fn(&CStr) -> bool,
) -> crate::caps::Coopmat2Probe {
    let mut probe = crate::caps::Coopmat2Probe {
        // Device init refuses a device without bufferDeviceAddress before this probe runs.
        buffer_device_address: true,
        ..Default::default()
    };
    if !has_ext(c"VK_NV_cooperative_matrix2") {
        return probe;
    }
    probe.has_ext = true;

    // Feature bits. ash cannot `push_next` a struct it has no `Extends` impl for, so splice it in
    // as the chain head by raw pointer — `p_next` is a public field in ash 0.38.
    let mut feats = crate::vkext::Coopmat2FeaturesNv::default();
    let mut feat2 = vk::PhysicalDeviceFeatures2::default();
    feats.p_next = feat2.p_next;
    feat2.p_next = std::ptr::addr_of_mut!(feats).cast();
    // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
    // destroyed. The device lists the extension (checked above), and `feats`, chained at the head
    // with its own `sType`, outlives the call.
    unsafe { instance.get_physical_device_features2(physical_device, &mut feat2) };
    probe.workgroup_scope = feats.workgroup_scope != 0;
    probe.flexible_dimensions = feats.flexible_dimensions != 0;
    probe.reductions = feats.reductions != 0;
    probe.conversions = feats.conversions != 0;
    probe.per_element_operations = feats.per_element_operations != 0;
    probe.tensor_addressing = feats.tensor_addressing != 0;
    probe.block_loads = feats.block_loads != 0;

    let mut cm2_props = Coopmat2PropertiesNv {
        s_type: vk::StructureType::from_raw(ST_COOPMAT2_PROPERTIES_NV),
        p_next: std::ptr::null_mut(),
        workgroup_scope_max_workgroup_size: 0,
        flexible_dimensions_max_dimension: 0,
        workgroup_scope_reserved_shared_memory: 0,
    };
    let mut props2 = vk::PhysicalDeviceProperties2::default();
    cm2_props.p_next = props2.p_next;
    props2.p_next = std::ptr::addr_of_mut!(cm2_props).cast();
    // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
    // destroyed. The device lists the extension, and `cm2_props`, chained at the head with its own
    // `sType`, outlives the call.
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
    probe.flexible_dimensions_max_dimension = cm2_props.flexible_dimensions_max_dimension;

    // The flexible-dimension shape list, through a `vkGetInstanceProcAddr` lookup because ash has
    // no wrapper. A missing entry point or a failed call leaves `flexible_dimensions_reported`
    // false, i.e. UNKNOWN, and the gate refuses rather than reading an empty list as agreement.
    // SAFETY: `instance` is live and the name is NUL-terminated.
    let Some(raw) = (unsafe {
        entry.get_instance_proc_addr(
            instance.handle(),
            c"vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV".as_ptr(),
        )
    }) else {
        return probe;
    };
    // SAFETY: the loader returned a non-null pointer for this command's name, and
    // `PfnGetCoopmatFlexibleDimensionsNv` is the command's C signature.
    let get_dims: PfnGetCoopmatFlexibleDimensionsNv = unsafe { std::mem::transmute(raw) };
    let mut count = 0u32;
    // SAFETY: `physical_device` lists the extension, `count` is a valid out-pointer, and a null
    // list asks for the count alone.
    if unsafe { get_dims(physical_device, &mut count, std::ptr::null_mut()) } != vk::Result::SUCCESS
    {
        return probe;
    }
    let mut list = vec![
        CoopmatFlexibleDimensionsNv {
            s_type: vk::StructureType::from_raw(ST_COOPMAT2_FLEXIBLE_DIMENSIONS_NV),
            p_next: std::ptr::null_mut(),
            m_granularity: 0,
            n_granularity: 0,
            k_granularity: 0,
            a_type: vk::ComponentTypeKHR::FLOAT16,
            b_type: vk::ComponentTypeKHR::FLOAT16,
            c_type: vk::ComponentTypeKHR::FLOAT16,
            result_type: vk::ComponentTypeKHR::FLOAT16,
            saturating_accumulation: vk::FALSE,
            scope: vk::ScopeKHR::WORKGROUP,
            workgroup_invocations: 0,
        };
        count as usize
    ];
    if count > 0
        // SAFETY: `list` holds `count` entries, each with its `sType` set, and the command writes at
        // most `count` of them.
        && unsafe { get_dims(physical_device, &mut count, list.as_mut_ptr()) }
            != vk::Result::SUCCESS
    {
        return probe;
    }
    list.truncate(count as usize);
    probe.flexible_dimensions_reported = true;
    probe.flexible_dimensions_list = list
        .iter()
        .map(|d| crate::caps::FlexibleDimension {
            m_granularity: d.m_granularity,
            n_granularity: d.n_granularity,
            k_granularity: d.k_granularity,
            a_type: d.a_type,
            b_type: d.b_type,
            c_type: d.c_type,
            result_type: d.result_type,
            saturating_accumulation: d.saturating_accumulation != 0,
            scope: d.scope,
            workgroup_invocations: d.workgroup_invocations,
        })
        .collect();
    probe
}

// ── VK_NV_cooperative_vector property list (ash 0.38 has no bindings for this extension) ────────
// Field order, types and `sType` transcribed from `vulkan_core.h` (`VkCooperativeVectorPropertiesNV`,
// `PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV`). `#[repr(C)]` and field ORDER are the
// driver ABI — do not reorder.

const ST_COOPERATIVE_VECTOR_PROPERTIES_NV: i32 = 1_000_491_002;

#[repr(C)]
#[derive(Clone, Copy)]
struct CooperativeVectorPropertiesNv {
    pub(crate) s_type: vk::StructureType,
    pub(crate) p_next: *mut std::ffi::c_void,
    input_type: vk::ComponentTypeKHR,
    input_interpretation: vk::ComponentTypeKHR,
    matrix_interpretation: vk::ComponentTypeKHR,
    bias_interpretation: vk::ComponentTypeKHR,
    pub(crate) result_type: vk::ComponentTypeKHR,
    transpose: vk::Bool32,
}

type PfnGetCooperativeVectorPropertiesNv = unsafe extern "system" fn(
    vk::PhysicalDevice,
    *mut u32,
    *mut CooperativeVectorPropertiesNv,
) -> vk::Result;

/// The device's `VK_NV_cooperative_vector` type combinations, through a `vkGetInstanceProcAddr`
/// lookup because ash has no wrapper. Empty (so the coopvec kernels stay off) when the extension
/// is absent, the entry point is missing or a call fails: an unknown list is never agreement.
///
/// NOT VALIDATED on a device that advertises the extension: none on this machine does, so only
/// the extension-absent return has run here.
pub fn probe_coopvec_combos(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    has_coopvec_ext: bool,
) -> Vec<crate::caps::CoopvecCombo> {
    if !has_coopvec_ext {
        return Vec::new();
    }
    // SAFETY: `instance` is live and the name is NUL-terminated.
    let Some(raw) = (unsafe {
        entry.get_instance_proc_addr(
            instance.handle(),
            c"vkGetPhysicalDeviceCooperativeVectorPropertiesNV".as_ptr(),
        )
    }) else {
        return Vec::new();
    };
    // SAFETY: the loader returned a non-null pointer for this command's name, and
    // `PfnGetCooperativeVectorPropertiesNv` is the command's C signature.
    let get_props: PfnGetCooperativeVectorPropertiesNv = unsafe { std::mem::transmute(raw) };
    let mut count = 0u32;
    // SAFETY: the device lists the extension (`has_coopvec_ext`), `count` is a valid out-pointer,
    // and a null list asks for the count alone.
    if unsafe { get_props(physical_device, &mut count, std::ptr::null_mut()) }
        != vk::Result::SUCCESS
    {
        return Vec::new();
    }
    let blank = CooperativeVectorPropertiesNv {
        s_type: vk::StructureType::from_raw(ST_COOPERATIVE_VECTOR_PROPERTIES_NV),
        p_next: std::ptr::null_mut(),
        input_type: vk::ComponentTypeKHR::FLOAT16,
        input_interpretation: vk::ComponentTypeKHR::FLOAT16,
        matrix_interpretation: vk::ComponentTypeKHR::FLOAT16,
        bias_interpretation: vk::ComponentTypeKHR::FLOAT16,
        result_type: vk::ComponentTypeKHR::FLOAT16,
        transpose: vk::FALSE,
    };
    let mut list = vec![blank; count as usize];
    if count > 0
        // SAFETY: `list` holds `count` entries, each with its `sType` set, and the command writes at
        // most `count` of them.
        && unsafe { get_props(physical_device, &mut count, list.as_mut_ptr()) }
            != vk::Result::SUCCESS
    {
        return Vec::new();
    }
    list.truncate(count as usize);
    list.iter()
        .map(|p| {
            (
                p.input_type,
                p.input_interpretation,
                p.matrix_interpretation,
                p.bias_interpretation,
                p.result_type,
            )
        })
        .collect()
}

/// The tuning facts of a device that is listed but not opened (`infr devices`), for
/// [`llc::listed`]. The facts a table row can match on are read from the physical device as an
/// open reads them, but for the subgroup range: an open takes it from the subgroup-size-control
/// properties only when the device enables that feature, and the listing takes it whenever the
/// properties can be chained. `matrix_units` (the cooperative-matrix tier, which an open settles
/// from the device's enumerated shapes, its trust rules and the config's masks) is left `false`,
/// and `wave64` (the subgroup path) is `true` only where the config forces it. None of these
/// changes what a listing resolves: no row that sets `device.llc_bytes` matches on the subgroup
/// range (`llc::tests::rows_giving_the_figure_match_only_on_listed_facts` holds that), no row can
/// match on the other two, and the figure's default reads no fact.
pub fn listing_facts(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    props: &vk::PhysicalDeviceProperties,
    cfg: &Config,
    has_ext: &dyn Fn(&CStr) -> bool,
) -> tuning::DeviceFacts {
    let probe = probe_device_facts(instance, physical_device, props, has_ext);
    let (subgroup_min, subgroup_max) = if cfg.kernels.vulkan.force_wave64 {
        (64, 64)
    } else {
        (probe.subgroup_min, probe.subgroup_max)
    };
    tuning::DeviceFacts {
        name: device_name(props),
        vendor_id: probe.vendor_id,
        device_id: probe.device_id,
        driver: probe
            .driver_id_reported
            .then(|| tuning::driver_name(probe.driver_id)),
        driver_version: props.driver_version,
        arch: tuning::arch_name(crate::caps::device_architecture(&probe)),
        integrated: probe.integrated,
        compute_units: crate::caps::shader_core_count(&probe),
        subgroup_min,
        subgroup_max,
        wave64: cfg.kernels.vulkan.force_wave64,
        max_shared_memory: props.limits.max_compute_shared_memory_size,
        matrix_units: false,
        dot_accelerated: probe.dot4x8_signed_accelerated,
    }
}

/// Read the device facts [`crate::caps`]'s decisions are stated over — the PROBE half of the
/// capability split. No policy here: every field is a straight copy of a Vulkan query result.
///
/// Each chained property struct is guarded by the thing that makes chaining it legal — the core
/// version that promoted it, or the extension that defines it. Chaining a struct the driver does
/// not know is undefined behaviour (same rule as the `VK_AMD_shader_core_properties` guard in
/// `new`), and a driver that ignores a struct leaves it at ash's `Default`, which for
/// `DriverId` is `AMD_PROPRIETARY` and NOT a safe "unknown" — hence `driver_id_reported`.
pub fn probe_device_facts(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    base: &vk::PhysicalDeviceProperties,
    has_ext: &dyn Fn(&CStr) -> bool,
) -> crate::caps::DeviceProbe {
    // `properties2`, which every chained struct needs, is core 1.1: a listed device below that is
    // asked nothing more.
    let has_props2 = base.api_version >= vk::API_VERSION_1_1;
    // Core 1.2 (promoted from VK_KHR_driver_properties).
    let want_driver = has_props2
        && crate::caps::feature_exposed(
            base.api_version,
            vk::API_VERSION_1_2,
            has_ext(c"VK_KHR_driver_properties"),
        );
    // Core 1.3 (promoted from VK_EXT_subgroup_size_control / VK_KHR_shader_integer_dot_product).
    let want_sgctl = has_props2
        && crate::caps::feature_exposed(
            base.api_version,
            vk::API_VERSION_1_3,
            has_ext(c"VK_EXT_subgroup_size_control"),
        );
    let want_intdot = has_props2
        && crate::caps::integer_dot_exposed(
            base.api_version,
            has_ext(c"VK_KHR_shader_integer_dot_product"),
        );
    let want_amd_core = has_props2 && has_ext(c"VK_AMD_shader_core_properties");
    let want_nv_sm = has_props2 && has_ext(c"VK_NV_shader_sm_builtins");

    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut sgctl = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut intdot = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
    let want_amd_core2 = has_props2 && has_ext(c"VK_AMD_shader_core_properties2");

    let mut amd_core = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
    let mut amd_core2 = vk::PhysicalDeviceShaderCoreProperties2AMD::default();
    let mut nv_sm = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default();
    if want_driver {
        props2 = props2.push_next(&mut driver);
    }
    if want_sgctl {
        props2 = props2.push_next(&mut sgctl);
    }
    if want_intdot {
        props2 = props2.push_next(&mut intdot);
    }
    if want_amd_core {
        props2 = props2.push_next(&mut amd_core);
    }
    if want_amd_core2 {
        props2 = props2.push_next(&mut amd_core2);
    }
    if want_nv_sm {
        props2 = props2.push_next(&mut nv_sm);
    }
    if has_props2 {
        // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
        // destroyed, and is a 1.1 device. Every struct chained is one it exposes (the guards
        // above), and each is a local that outlives the call.
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
    }

    crate::caps::DeviceProbe {
        vendor_id: base.vendor_id,
        driver_id: driver.driver_id,
        driver_id_reported: want_driver,
        integrated: base.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
        subgroup_min: if want_sgctl {
            sgctl.min_subgroup_size
        } else {
            0
        },
        subgroup_max: if want_sgctl {
            sgctl.max_subgroup_size
        } else {
            0
        },
        device_id: base.device_id,
        wavefronts_per_simd: amd_core.wavefronts_per_simd,
        has_amd_shader_core: want_amd_core,
        shader_engine_count: amd_core.shader_engine_count,
        shader_arrays_per_engine_count: amd_core.shader_arrays_per_engine_count,
        compute_units_per_shader_array: amd_core.compute_units_per_shader_array,
        has_amd_shader_core2: want_amd_core2,
        active_compute_unit_count: amd_core2.active_compute_unit_count,
        has_integer_dot: want_intdot,
        dot4x8_signed_accelerated: intdot.integer_dot_product4x8_bit_packed_signed_accelerated != 0,
        dot4x8_mixed_accelerated: intdot
            .integer_dot_product4x8_bit_packed_mixed_signedness_accelerated
            != 0,
        has_shader_float8: has_ext(c"VK_EXT_shader_float8"),
        has_coopmat_ext: has_ext(c"VK_KHR_cooperative_matrix"),
        has_nv_sm_builtins: want_nv_sm,
        warps_per_sm: nv_sm.shader_warps_per_sm,
        sm_count: nv_sm.shader_sm_count,
    }
}
