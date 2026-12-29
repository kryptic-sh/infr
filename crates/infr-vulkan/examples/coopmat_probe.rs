//! Enumerate the device's cooperative-matrix configurations to see whether RADV exposes an
//! int8×int8→int32 config (needed to decide: integer WMMA vs scalar dp4a for the mmq prefill GEMM).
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
            // SAFETY: the physical device is one of `instance`.
            let v = unsafe { cm.get_physical_device_cooperative_matrix_properties(pd) }
                .map_err(|e| format!("cooperative matrix properties: {e}"))?;
            println!("== {name} : {} coopmat configs ==", v.len());
            let ty = |t: vk::ComponentTypeKHR| format!("{t:?}");
            for p in &v {
                println!(
                    "  {}x{}x{}  A={} B={} C={} R={} sat={} scope={:?}",
                    p.m_size,
                    p.n_size,
                    p.k_size,
                    ty(p.a_type),
                    ty(p.b_type),
                    ty(p.c_type),
                    ty(p.result_type),
                    p.saturating_accumulation,
                    p.scope,
                );
            }
        }
        // SAFETY: nothing made from `instance` is used after this.
        unsafe { instance.destroy_instance(None) };
        Ok(())
    }
}
