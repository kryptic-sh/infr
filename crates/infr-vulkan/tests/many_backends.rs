#![cfg(not(target_os = "macos"))]
//! Many backends in one process keep their device. A driver can stop listing its GPU after a
//! fixed number of `VkInstance` lifetimes in one process, so every backend and listing must share
//! one process-wide instance. This builds more backends than such a limit, one after another, on
//! the device `INFR_DEV` names (the default device when unset), and checks each one opens on the
//! same device and the device is still listed after it. Each creation time is printed.
//!
//! Run: INFR_DEV=Vulkan0 cargo test -p infr-vulkan --test many_backends -- --ignored --nocapture

use std::sync::Arc;
use std::time::Instant;

use infr_core::Backend;
use infr_vulkan::VulkanBackend;

/// More than a driver's instance-lifetime limit, so a backend that made its own instance would
/// lose the device partway through.
const BACKENDS: usize = 30;

fn fmt_uuid(uuid: Option<[u8; 16]>) -> String {
    match uuid {
        Some(bytes) => bytes.iter().map(|b| format!("{b:02x}")).collect(),
        None => "<none>".to_string(),
    }
}

#[test]
#[ignore = "GPU: builds many Vulkan backends in one process"]
fn many_backends_keep_their_device() {
    let cfg = Arc::new(infr_testkit::env_config());
    let mut first_device = None;
    for i in 0..BACKENDS {
        let t0 = Instant::now();
        let opened = VulkanBackend::new_with(Arc::clone(&cfg));
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let be = if i == 0 {
            match infr_testkit::gpu_or_skip_noted(opened) {
                Some(be) => be,
                None => return,
            }
        } else {
            opened.unwrap_or_else(|e| panic!("backend {i} of {BACKENDS} did not open: {e}"))
        };
        let name = be.capabilities().name.clone();
        let uuid = be.device_uuid();
        println!(
            "backend {i}: {name} (uuid {}) created in {ms:.1} ms",
            fmt_uuid(uuid)
        );
        let (first_uuid, first_name) = first_device.get_or_insert_with(|| (uuid, name.clone()));
        assert_eq!(
            uuid,
            *first_uuid,
            "backend {i} ({name}) opened on another device UUID (expected {}, got {})",
            fmt_uuid(*first_uuid),
            fmt_uuid(uuid)
        );
        assert_eq!(&name, first_name, "backend {i} opened on another device");
        drop(be);

        let listed = VulkanBackend::enumerate_devices(&cfg)
            .unwrap_or_else(|e| panic!("listing after backend {i}: {e}"));
        let pick = listed.iter().find(|d| d.is_default_pick);
        assert!(
            pick.is_some_and(|d| d.device_uuid == *first_uuid && &d.name == first_name),
            "after backend {i}, {first_name} (uuid {}) is no longer listed as the pick: {:?}",
            fmt_uuid(*first_uuid),
            listed
                .iter()
                .map(|d| (&d.name, fmt_uuid(d.device_uuid)))
                .collect::<Vec<_>>()
        );
    }
}
