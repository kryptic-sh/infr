#![cfg(not(target_os = "macos"))]

use super::*;

fn sample_tuning_report() -> infr_vulkan::tuning::TuningReport {
    infr_vulkan::tuning::TuningReport {
        device: infr_vulkan::tuning::DeviceFacts {
            name: "Test GPU".to_string(),
            vendor_id: 0x1002,
            device_id: 0x744c,
            driver: Some("MESA_RADV".to_string()),
            driver_version: 0x010203,
            arch: "AmdRdna3",
            integrated: false,
            compute_units: 96,
            subgroup_min: 32,
            subgroup_max: 64,
            wave64: false,
            max_shared_memory: 65536,
            matrix_units: true,
            dot_accelerated: true,
        },
        rows: vec![],
        params: vec![],
        rows_off: false,
    }
}

/// `infr tune show` inserts a `memory:` line immediately after `device:` (aligned with the
/// 9-column header) for unlimited, capped, and non-binding limits, as well as `!live` and
/// `uma` snapshots.
#[test]
fn tune_show_formats_memory_line_for_all_limit_states() {
    const GIB: u64 = 1 << 30;
    let report = sample_tuning_report();

    let unlimited = infr_vulkan::VramInfo {
        total: 24 * GIB,
        available: 20 * GIB,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let text = format_tune_show(&report, &unlimited);
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines[0].starts_with("device:  "), "{lines:?}");
    assert_eq!(lines[1], "memory:  20.00 GiB available / 24.00 GiB total");
    assert!(lines[2].starts_with("match:   "), "{lines:?}");

    let capped = infr_vulkan::VramInfo {
        total: 6 * GIB,
        available: 2 * GIB,
        live: true,
        uma: false,
        limited_from: Some(24 * GIB),
        configured_limit: Some(6 * GIB),
        ..Default::default()
    };
    let text = format_tune_show(&report, &capped);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[1],
        "memory:  2.00 GiB available / 6.00 GiB total (limit 6.00 GiB, capping 24.00 GiB device)"
    );

    let non_binding = infr_vulkan::VramInfo {
        total: 24 * GIB,
        available: 20 * GIB,
        live: true,
        uma: false,
        limited_from: None,
        configured_limit: Some(32 * GIB),
        ..Default::default()
    };
    let text = format_tune_show(&report, &non_binding);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[1],
        "memory:  20.00 GiB available / 24.00 GiB total (limit 32.00 GiB >= 24.00 GiB device, no effect)"
    );

    let static_uma_capped = infr_vulkan::VramInfo {
        total: 8 * GIB,
        available: 8 * GIB,
        live: false,
        uma: true,
        limited_from: Some(32 * GIB),
        configured_limit: Some(8 * GIB),
        ..Default::default()
    };
    let text = format_tune_show(&report, &static_uma_capped);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[1],
        "memory:  8.00 GiB available / 8.00 GiB total (static, unified; limit 8.00 GiB, capping 32.00 GiB device)"
    );

    let static_only = infr_vulkan::VramInfo {
        total: 16 * GIB,
        available: 16 * GIB,
        live: false,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let text = format_tune_show(&report, &static_only);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[1],
        "memory:  16.00 GiB available / 16.00 GiB total (static)"
    );
}

/// `infr tune show --json` carries a `"memory"` object with the exact same fields as
/// `GET /status`'s `DeviceMemory`.
#[test]
fn tune_json_reports_memory_for_all_limit_states() {
    const GIB: u64 = 1 << 30;
    let report = sample_tuning_report();

    let unlimited = infr_vulkan::VramInfo {
        total: 24 * GIB,
        available: 20 * GIB,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let j = tune_json(&report, &unlimited);
    assert_eq!(
        j["memory"],
        serde_json::json!({
            "total_bytes": 24 * GIB,
            "available_bytes": 20 * GIB,
            "device_total_bytes": 24 * GIB,
            "limit_bytes": serde_json::Value::Null,
            "live": true,
            "unified": false,
        })
    );

    let capped = infr_vulkan::VramInfo {
        total: 6 * GIB,
        available: 2 * GIB,
        live: true,
        uma: false,
        limited_from: Some(24 * GIB),
        configured_limit: Some(6 * GIB),
        ..Default::default()
    };
    let j = tune_json(&report, &capped);
    assert_eq!(
        j["memory"],
        serde_json::json!({
            "total_bytes": 6 * GIB,
            "available_bytes": 2 * GIB,
            "device_total_bytes": 24 * GIB,
            "limit_bytes": 6 * GIB,
            "live": true,
            "unified": false,
        })
    );

    let non_binding = infr_vulkan::VramInfo {
        total: 16 * GIB,
        available: 16 * GIB,
        live: false,
        uma: true,
        limited_from: None,
        configured_limit: Some(32 * GIB),
        ..Default::default()
    };
    let j = tune_json(&report, &non_binding);
    assert_eq!(
        j["memory"],
        serde_json::json!({
            "total_bytes": 16 * GIB,
            "available_bytes": 16 * GIB,
            "device_total_bytes": 16 * GIB,
            "limit_bytes": 32 * GIB,
            "live": false,
            "unified": true,
        })
    );
}

/// `ensure_vulkan_backend` (and `tune_backend`) accepts the default or an explicit Vulkan
/// device and refuses `cpu`, `metal`, and invalid `device.dev` values.
#[test]
fn ensure_vulkan_backend_refuses_non_vulkan_and_invalid_devices() {
    let mut cfg = Config::default();
    assert!(ensure_vulkan_backend(&cfg).is_ok());

    cfg.device.dev = Some("Vulkan0".into());
    assert!(ensure_vulkan_backend(&cfg).is_ok());

    for bad in ["cpu", "CPU", "metal", "Metal"] {
        cfg.device.dev = Some(bad.into());
        let err = ensure_vulkan_backend(&cfg).unwrap_err();
        assert!(
            err.to_string().contains("Vulkan"),
            "expected Vulkan error for `{bad}`, got: {err}"
        );
        assert!(
            tune_backend(&Arc::new(cfg.clone())).is_err(),
            "tune_backend must refuse `{bad}` before opening Vulkan"
        );
    }

    cfg.device.dev = Some("opencl0".into());
    assert!(ensure_vulkan_backend(&cfg).is_err());
    assert!(tune_backend(&Arc::new(cfg)).is_err());
}
