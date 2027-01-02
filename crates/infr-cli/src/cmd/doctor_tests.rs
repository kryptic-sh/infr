use super::*;

fn sample_report(
    p2p_matrix: Vec<P2pPairReport>,
    linux_pcie: Option<LinuxPcieHints>,
) -> DoctorReport {
    DoctorReport {
        build: BuildInfo {
            version: "0.12.0".to_string(),
            git_sha: "deadbeef".to_string(),
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            compiled_backends: vec!["cpu".to_string(), "vulkan".to_string()],
        },
        host: HostInfo {
            os_kernel: Some("Linux 6.18.0".to_string()),
            cpu_model: Some("Test CPU".to_string()),
            cpu_simd_tier: "avx2".to_string(),
            cpu_simd_features: vec!["scalar".to_string(), "avx2".to_string()],
            logical_cores: 16,
            physical_cores: Some(8),
            ram_total_bytes: Some(64 * (1 << 30)),
            ram_available_bytes: Some(48 * (1 << 30)),
        },
        gpus: GpuSection {
            status: "ok".to_string(),
            vulkan: vec![VulkanGpuInfo {
                index: 0,
                name: "Intel Arc A770".to_string(),
                device_type: "discrete".to_string(),
                integrated: false,
                is_default: true,
                vendor: Some("intel".to_string()),
                driver: Some("INTEL_OPEN_SOURCE_MESA".to_string()),
                driver_version: Some(0x0680_2004),
                arch: Some("IntelXe1".to_string()),
                vram_total_bytes: 16 * (1 << 30),
                vram_available_bytes: Some(15 * (1 << 30)),
                vram_live_budget: true,
                subgroup_min: Some(8),
                subgroup_max: Some(32),
                subgroup_pref: Some(16),
                caps: VulkanGpuCaps {
                    f16: Some(true),
                    i8_dot: Some(true),
                    coopmat: Some(true),
                    bda: Some(true),
                    external_memory_fd: true,
                    dma_buf: true,
                    external_semaphore_fd: Some(true),
                },
                open_error: None,
            }],
            metal: Vec::new(),
        },
        p2p_matrix,
        linux_pcie,
    }
}

#[test]
fn doctor_report_formats_text_and_valid_json() {
    let report = sample_report(
        vec![
            P2pPairReport {
                src_index: 0,
                src_name: "Intel Arc A770".to_string(),
                dst_index: 1,
                dst_name: "Intel Arc A770".to_string(),
                dmabuf_supported: true,
                external_semaphore_supported: true,
                status: P2pStatus::DirectP2p,
            },
            P2pPairReport {
                src_index: 1,
                src_name: "Intel Arc A770".to_string(),
                dst_index: 0,
                dst_name: "Intel Arc A770".to_string(),
                dmabuf_supported: true,
                external_semaphore_supported: false,
                status: P2pStatus::HostBounce {
                    reason: "ERROR_INVALID_EXTERNAL_HANDLE".to_string(),
                },
            },
        ],
        Some(LinuxPcieHints {
            kernel_release: Some("6.18.0".to_string()),
            iommu_cmdline: IommuCmdline {
                iommu_pt: true,
                intel_iommu: Some("on".to_string()),
                amd_iommu: None,
                flags: vec!["intel_iommu=on".to_string(), "iommu=pt".to_string()],
            },
            iommu_group_count: 2,
            drm_cards: vec![DrmCardHint {
                card: "card0".to_string(),
                driver: Some("xe".to_string()),
                iommu_group: Some("14".to_string()),
                max_bar_bytes: Some(16 * (1 << 30)),
                rebar_likely: true,
            }],
        }),
    );

    let text = report.format_text();
    assert!(text.contains("Build & Host"), "{text}");
    assert!(text.contains("0.12.0 (deadbeef)"), "{text}");
    assert!(
        text.contains("Vulkan0: Intel Arc A770 [discrete]"),
        "{text}"
    );
    assert!(
        text.contains("Vulkan0 -> Vulkan1: direct P2P (dma_buf=yes, ext_sem=yes)"),
        "{text}"
    );
    assert!(
        text.contains(
            "Vulkan1 -> Vulkan0: host-bounce (ERROR_INVALID_EXTERNAL_HANDLE) (dma_buf=yes, ext_sem=no)"
        ),
        "{text}"
    );
    assert!(
        text.contains("Multi-GPU Mode Guidance (without direct P2P)"),
        "{text}"
    );
    assert!(
        text.contains("infr multi model@Vulkan0 model@Vulkan1"),
        "{text}"
    );
    assert!(text.contains("Linux PCIe / IOMMU / ReBAR"), "{text}");
    assert!(text.contains("Linux P2P Troubleshooting"), "{text}");
    assert!(text.contains("pci_p2pdma_distance >= 0"), "{text}");

    let json_str = serde_json::to_string_pretty(&report).expect("serializes");
    let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
    assert_eq!(parsed["build"]["version"], "0.12.0");
    assert_eq!(parsed["host"]["cpu_simd_tier"], "avx2");
    assert_eq!(parsed["gpus"]["vulkan"][0]["vendor"], "intel");
    assert_eq!(parsed["p2p_matrix"][0]["status"]["mode"], "direct_p2p");
    assert_eq!(parsed["p2p_matrix"][1]["status"]["mode"], "host_bounce");
    assert_eq!(
        parsed["p2p_matrix"][1]["status"]["reason"],
        "ERROR_INVALID_EXTERNAL_HANDLE"
    );
    assert_eq!(parsed["linux_pcie"]["drm_cards"][0]["rebar_likely"], true);
}

#[test]
fn p2p_status_formats_every_variant() {
    assert_eq!(format_p2p_status(&P2pStatus::DirectP2p), "direct P2P");
    assert_eq!(
        format_p2p_status(&P2pStatus::SharedSysmemDmaBuf {
            vram_error: "ERROR_INVALID_EXTERNAL_HANDLE".to_string(),
        }),
        "shared sysmem dma-buf (no CPU copy; direct VRAM rejected: ERROR_INVALID_EXTERNAL_HANDLE)"
    );
    assert_eq!(
        format_p2p_status(&P2pStatus::HostBounce {
            reason: "driver rejected fd".to_string()
        }),
        "host-bounce (driver rejected fd)"
    );
    assert_eq!(
        format_p2p_status(&P2pStatus::Unsupported {
            reason: "source device lacks dma-buf external memory".to_string()
        }),
        "unsupported (source device lacks dma-buf external memory)"
    );
}

#[test]
fn shared_sysmem_dmabuf_formats_text_json_and_keeps_guidance() {
    let report = sample_report(
        vec![P2pPairReport {
            src_index: 0,
            src_name: "Intel Arc A770".to_string(),
            dst_index: 1,
            dst_name: "Intel Arc A770".to_string(),
            dmabuf_supported: true,
            external_semaphore_supported: true,
            status: P2pStatus::SharedSysmemDmaBuf {
                vram_error: "ERROR_INVALID_EXTERNAL_HANDLE".to_string(),
            },
        }],
        Some(LinuxPcieHints {
            kernel_release: Some("6.18.0".to_string()),
            iommu_cmdline: IommuCmdline::default(),
            iommu_group_count: 2,
            drm_cards: Vec::new(),
        }),
    );

    let text = report.format_text();
    assert!(
        text.contains(
            "Vulkan0 -> Vulkan1: shared sysmem dma-buf (no CPU copy; direct VRAM rejected: ERROR_INVALID_EXTERNAL_HANDLE) (dma_buf=yes, ext_sem=yes)"
        ),
        "{text}"
    );
    assert!(
        text.contains("Multi-GPU Mode Guidance (without direct P2P)"),
        "{text}"
    );
    assert!(
        text.contains("Shared sysmem dma-buf avoids CPU copies"),
        "{text}"
    );
    assert!(text.contains("Linux P2P Troubleshooting"), "{text}");

    let json_str = serde_json::to_string_pretty(&report).expect("serializes");
    let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
    assert_eq!(
        parsed["p2p_matrix"][0]["status"]["mode"],
        "shared_sysmem_dma_buf"
    );
    assert_eq!(
        parsed["p2p_matrix"][0]["status"]["vram_error"],
        "ERROR_INVALID_EXTERNAL_HANDLE"
    );
}

#[test]
fn linux_troubleshooting_omitted_when_all_p2p_pairs_succeed() {
    let report = sample_report(
        vec![P2pPairReport {
            src_index: 0,
            src_name: "GPU0".to_string(),
            dst_index: 1,
            dst_name: "GPU1".to_string(),
            dmabuf_supported: true,
            external_semaphore_supported: true,
            status: P2pStatus::DirectP2p,
        }],
        Some(LinuxPcieHints {
            kernel_release: Some("6.18.0".to_string()),
            iommu_cmdline: IommuCmdline::default(),
            iommu_group_count: 1,
            drm_cards: Vec::new(),
        }),
    );
    let text = report.format_text();
    assert!(
        !text.contains("Multi-GPU Mode Guidance (without direct P2P)"),
        "{text}"
    );
    assert!(!text.contains("Linux P2P Troubleshooting"), "{text}");
}

#[test]
fn parses_iommu_cmdline_flags() {
    let parsed = parse_iommu_cmdline(
        "BOOT_IMAGE=/vmlinuz root=UUID=1234 intel_iommu=on iommu=pt amd_iommu=off quiet",
    );
    assert!(parsed.iommu_pt);
    assert_eq!(parsed.intel_iommu.as_deref(), Some("on"));
    assert_eq!(parsed.amd_iommu.as_deref(), Some("off"));
    assert_eq!(
        parsed.flags,
        vec!["intel_iommu=on", "iommu=pt", "amd_iommu=off"]
    );

    let empty = parse_iommu_cmdline("ro quiet splash");
    assert!(!empty.iommu_pt);
    assert_eq!(empty.intel_iommu, None);
    assert_eq!(empty.amd_iommu, None);
    assert!(empty.flags.is_empty());
}

#[test]
fn parses_largest_memory_bar_for_rebar_detection() {
    // Line 0: 16 MiB MEM BAR; Line 1: 16 GiB MEM BAR (ReBAR); Line 2: I/O port (ignored);
    // Line 3: empty/zero BAR (ignored).
    let resource = "\
0x0000000080000000 0x0000000080ffffff 0x0000000000040200
0x0000006000000000 0x00000063ffffffff 0x000000000014220c
0x0000000000003000 0x00000000000030ff 0x0000000000040101
0x0000000000000000 0x0000000000000000 0x0000000000000000
";
    let max_bar = parse_max_bar_bytes(resource).expect("finds memory BAR");
    assert_eq!(max_bar, 16 * (1u64 << 30));
    assert!(max_bar >= REBAR_THRESHOLD_BYTES);

    // 256 MiB BAR only -> below 1 GiB ReBAR threshold.
    let small = "0x00000000a0000000 0x00000000afffffff 0x0000000000040200\n";
    let small_bar = parse_max_bar_bytes(small).expect("finds 256 MiB BAR");
    assert_eq!(small_bar, 256 * (1u64 << 20));
    assert!(small_bar < REBAR_THRESHOLD_BYTES);

    // No valid memory BARs -> None.
    assert_eq!(
        parse_max_bar_bytes("0x0000000000000000 0x0000000000000000 0x0000000000000000\n"),
        None
    );
}

#[test]
fn filters_primary_drm_card_names() {
    assert!(is_drm_card_name("card0"));
    assert!(is_drm_card_name("card12"));
    assert!(!is_drm_card_name("card"));
    assert!(!is_drm_card_name("card0-DP-1"));
    assert!(!is_drm_card_name("renderD128"));

    let mut cards = vec!["card10", "card2", "card0", "card1"];
    cards.sort_by_key(|c| drm_card_index(c).unwrap_or(u32::MAX));
    assert_eq!(cards, vec!["card0", "card1", "card2", "card10"]);
}

#[test]
fn driver_line_renders_when_driver_name_is_missing() {
    let mut report = sample_report(Vec::new(), None);
    report.gpus.vulkan[0].driver = None;
    let text = report.format_text();
    assert!(text.contains("driver:    intel / unknown"), "{text}");
}
