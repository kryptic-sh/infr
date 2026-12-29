//! Report the device limits that the flash-attention shaders implicitly assume (shared memory,
//! subgroup size) plus the fp16→fp32 16x16x16 coopmat config, to explain the NVIDIA device-lost.
#[cfg(target_os = "macos")]
fn main() {}

#[cfg(not(target_os = "macos"))]
fn main() -> Result<(), String> {
    imp::run()
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use ash::vk;

    pub fn run() -> Result<(), String> {
        // SAFETY: the system's Vulkan loader is what every program here loads.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("ash::Entry::load: {e}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let inst_exts = [ash::khr::get_physical_device_properties2::NAME.as_ptr()];
        // SAFETY: the create info borrows locals that outlive the call.
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&app)
                    .enabled_extension_names(&inst_exts),
                None,
            )
        }
        .map_err(|e| format!("create_instance: {e}"))?;
        let cm = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
        // SAFETY: `instance` is live.
        for pd in unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices: {e}"))?
        {
            // SAFETY: the physical device is one of `instance`.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let name = props
                .device_name_as_c_str()
                .unwrap_or_default()
                .to_string_lossy();

            let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
            // SAFETY: the chain links locals that outlive the call.
            unsafe { instance.get_physical_device_properties2(pd, &mut p2) };

            let shared = props.limits.max_compute_shared_memory_size;
            println!("== {name} ==");
            println!(
                "  maxComputeSharedMemorySize = {shared} bytes ({} KB)",
                shared / 1024
            );
            println!("  subgroupSize               = {}", sub.subgroup_size);
            let need = 64 * infr_vulkan::FLASH_SHARED_PER_ROW;
            println!(
                "  flash-warp shared need     = {need} bytes ({:.2} KB)  -> {}",
                f64::from(need) / 1024.0,
                if need > shared {
                    "OVER LIMIT (device-lost)"
                } else {
                    "ok"
                }
            );

            // SAFETY: the physical device is one of `instance`.
            let v = unsafe { cm.get_physical_device_cooperative_matrix_properties(pd) }
                .map_err(|e| format!("cooperative matrix properties: {e}"))?;
            let has_1616 = v.iter().any(|p| {
                p.m_size == 16
                    && p.n_size == 16
                    && p.k_size == 16
                    && p.a_type == vk::ComponentTypeKHR::FLOAT16
                    && p.b_type == vk::ComponentTypeKHR::FLOAT16
                    && p.result_type == vk::ComponentTypeKHR::FLOAT32
                    && p.scope == vk::ScopeKHR::SUBGROUP
            });
            println!(
                "  fp16x16x16->fp32 coopmat    = {}",
                if has_1616 { "supported" } else { "MISSING" }
            );
        }
        // SAFETY: nothing made from `instance` is used after this.
        unsafe { instance.destroy_instance(None) };
        Ok(())
    }
}
