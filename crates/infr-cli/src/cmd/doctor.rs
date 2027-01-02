//! `infr doctor` — host, backend, GPU, and multi-GPU PCIe P2P diagnostics.

use std::fmt::Write as _;

use anyhow::Context as _;
use infr_core::config::Config;
use serde::Serialize;

/// Size in bytes of the live `dma-buf` P2P export/import probe buffer (64 KiB).
#[cfg(vulkan_backend)]
const P2P_PROBE_BYTES: usize = 64 * 1024;

/// Minimum PCI BAR size treated as a Resizable BAR (ReBAR) indicator (1 GiB).
#[cfg(any(target_os = "linux", test))]
const REBAR_THRESHOLD_BYTES: u64 = 1 << 30;

/// Linux kernel `IORESOURCE_MEM` bit in `/sys/class/drm/card*/device/resource` flags.
#[cfg(any(target_os = "linux", test))]
const IORESOURCE_MEM: u64 = 0x0000_0200;

/// Top-level diagnostic report emitted by `infr doctor` (text or `--json`).
#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub build: BuildInfo,
    pub host: HostInfo,
    pub gpus: GpuSection,
    pub p2p_matrix: Vec<P2pPairReport>,
    pub linux_pcie: Option<LinuxPcieHints>,
}

/// Build metadata and compiled backend set.
#[derive(Debug, Clone, Serialize)]
pub struct BuildInfo {
    pub version: String,
    pub git_sha: String,
    pub os: String,
    pub arch: String,
    pub compiled_backends: Vec<String>,
}

/// Host OS, CPU, and RAM details.
#[derive(Debug, Clone, Serialize)]
pub struct HostInfo {
    pub os_kernel: Option<String>,
    pub cpu_model: Option<String>,
    pub cpu_simd_tier: String,
    pub cpu_simd_features: Vec<String>,
    pub logical_cores: usize,
    pub physical_cores: Option<usize>,
    pub ram_total_bytes: Option<u64>,
    pub ram_available_bytes: Option<u64>,
}

/// GPU discovery summary and per-backend device lists.
#[derive(Debug, Clone, Serialize)]
pub struct GpuSection {
    pub status: String,
    pub vulkan: Vec<VulkanGpuInfo>,
    pub metal: Vec<MetalGpuInfo>,
}

/// Diagnostic details for one enumerated Vulkan GPU.
#[derive(Debug, Clone, Serialize)]
pub struct VulkanGpuInfo {
    pub index: usize,
    pub name: String,
    pub device_type: String,
    pub integrated: bool,
    pub is_default: bool,
    pub vendor: Option<String>,
    pub driver: Option<String>,
    pub driver_version: Option<u32>,
    pub arch: Option<String>,
    pub vram_total_bytes: u64,
    pub vram_available_bytes: Option<u64>,
    pub vram_live_budget: bool,
    pub subgroup_min: Option<u32>,
    pub subgroup_max: Option<u32>,
    pub subgroup_pref: Option<u32>,
    pub caps: VulkanGpuCaps,
    pub open_error: Option<String>,
}

/// Key Vulkan feature flags surfaced by `infr doctor`.
#[derive(Debug, Clone, Serialize)]
pub struct VulkanGpuCaps {
    pub f16: Option<bool>,
    pub i8_dot: Option<bool>,
    pub coopmat: Option<bool>,
    pub bda: Option<bool>,
    pub external_memory_fd: bool,
    pub dma_buf: bool,
    pub external_semaphore_fd: Option<bool>,
}

/// Diagnostic details for a Metal GPU (macOS).
#[derive(Debug, Clone, Serialize)]
pub struct MetalGpuInfo {
    pub name: String,
    pub unified: bool,
    pub budget_bytes: u64,
    pub allocated_bytes: u64,
}

/// Result of probing one ordered `(src, dst)` Vulkan GPU pair for PCIe P2P.
#[derive(Debug, Clone, Serialize)]
pub struct P2pPairReport {
    pub src_index: usize,
    pub src_name: String,
    pub dst_index: usize,
    pub dst_name: String,
    pub dmabuf_supported: bool,
    pub external_semaphore_supported: bool,
    pub status: P2pStatus,
}

/// Outcome of the live `dma-buf` P2P export/import check between two GPUs.
#[allow(
    dead_code,
    reason = "constructed only on vulkan_backend builds and in tests"
)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum P2pStatus {
    /// Direct VRAM export on `src` and import on `dst` succeeded over `dma-buf`.
    DirectP2p,
    /// Direct VRAM `dma-buf` import was rejected, but shared system-memory (`HOST_VISIBLE`,
    /// non-`DEVICE_LOCAL`) `dma-buf` succeeded with no CPU copy.
    SharedSysmemDmaBuf { vram_error: String },
    /// Both direct VRAM and shared sysmem `dma-buf` were rejected; runtime falls back to
    /// host-bounce transport.
    HostBounce { reason: String },
    /// Required Vulkan external-memory extensions are missing on one or both GPUs.
    Unsupported { reason: String },
}

/// Read-only Linux PCIe / IOMMU / ReBAR inspection hints.
#[derive(Debug, Clone, Serialize)]
pub struct LinuxPcieHints {
    pub kernel_release: Option<String>,
    pub iommu_cmdline: IommuCmdline,
    pub iommu_group_count: usize,
    pub drm_cards: Vec<DrmCardHint>,
}

/// IOMMU-related tokens parsed from `/proc/cmdline`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct IommuCmdline {
    pub iommu_pt: bool,
    pub intel_iommu: Option<String>,
    pub amd_iommu: Option<String>,
    pub flags: Vec<String>,
}

/// Read-only sysfs summary for one `/sys/class/drm/cardN` entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DrmCardHint {
    pub card: String,
    pub driver: Option<String>,
    pub iommu_group: Option<String>,
    pub max_bar_bytes: Option<u64>,
    pub rebar_likely: bool,
}

/// Run `infr doctor [--json]`.
pub fn cmd_doctor(json: bool, cfg: &Config) -> anyhow::Result<()> {
    let report = collect_doctor_report(cfg);
    if json {
        let out =
            serde_json::to_string_pretty(&report).context("serializing doctor report as JSON")?;
        // print-ok: program OUTPUT — `infr doctor --json` machine-readable report.
        println!("{out}");
    } else {
        // print-ok: program OUTPUT — `infr doctor` human-readable diagnostic report.
        print!("{}", report.format_text());
    }
    Ok(())
}

/// Gather all host, GPU, P2P, and platform diagnostics into a structured [`DoctorReport`].
fn collect_doctor_report(cfg: &Config) -> DoctorReport {
    let build = collect_build_info();
    let host = collect_host_info();
    let (gpus, p2p_matrix) = collect_gpus_and_p2p(cfg);
    #[cfg(target_os = "linux")]
    let linux_pcie = Some(probe_linux_pcie());
    #[cfg(not(target_os = "linux"))]
    let linux_pcie = None;

    DoctorReport {
        build,
        host,
        gpus,
        p2p_matrix,
        linux_pcie,
    }
}

fn collect_build_info() -> BuildInfo {
    let compiled_backends = [
        Some("cpu"),
        cfg!(vulkan_backend).then_some("vulkan"),
        cfg!(metal_backend).then_some("metal"),
    ]
    .into_iter()
    .flatten()
    .map(str::to_string)
    .collect();

    BuildInfo {
        version: env!("CARGO_PKG_VERSION").to_string(),
        git_sha: env!("INFR_BUILD_SHA").to_string(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        compiled_backends,
    }
}

fn collect_host_info() -> HostInfo {
    use infr_core::simd::SimdTier;

    let cpu_simd_tier = SimdTier::best().name().to_string();
    let cpu_simd_features = SimdTier::ALL
        .into_iter()
        .filter(|t| t.supported())
        .map(|t| t.name().to_string())
        .collect();

    HostInfo {
        os_kernel: infr_plat::host::os_kernel(),
        cpu_model: infr_plat::host::cpu_model(),
        cpu_simd_tier,
        cpu_simd_features,
        logical_cores: infr_plat::cpu::allowed_logical(),
        physical_cores: infr_plat::cpu::physical_cores(),
        ram_total_bytes: infr_plat::mem::total(),
        ram_available_bytes: infr_plat::mem::available().map(|a| a.bytes),
    }
}

#[cfg(vulkan_backend)]
fn collect_gpus_and_p2p(cfg: &Config) -> (GpuSection, Vec<P2pPairReport>) {
    use infr_core::backend::Backend as _;
    use infr_vulkan::{P2pHandleType, VulkanBackend};
    use std::sync::Arc;

    let enumerated = match VulkanBackend::enumerate_devices(cfg) {
        Ok(devs) => devs,
        Err(err) => {
            return (
                GpuSection {
                    status: format!("vulkan enumeration failed: {err}"),
                    vulkan: Vec::new(),
                    metal: Vec::new(),
                },
                Vec::new(),
            );
        }
    };

    if enumerated.is_empty() {
        return (
            GpuSection {
                status: "no Vulkan GPU found (CPU devices such as llvmpipe are not listed)"
                    .to_string(),
                vulkan: Vec::new(),
                metal: Vec::new(),
            },
            Vec::new(),
        );
    }

    let cfg_arc = Arc::new(cfg.clone());
    let mut vulkan_infos = Vec::with_capacity(enumerated.len());
    let mut opened: Vec<(usize, String, VulkanBackend)> = Vec::new();

    for d in enumerated {
        match VulkanBackend::new_on_with(d.index, Arc::clone(&cfg_arc)) {
            Ok(be) => {
                let caps = be.capabilities();
                let vram = be.vram();
                let facts = &be.tuning_report().device;
                vulkan_infos.push(VulkanGpuInfo {
                    index: d.index,
                    name: d.name.clone(),
                    device_type: d.device_type.to_string(),
                    integrated: d.integrated,
                    is_default: d.is_default_pick,
                    vendor: Some(facts.vendor().to_string()),
                    driver: facts.driver.clone(),
                    driver_version: Some(facts.driver_version),
                    arch: Some(facts.arch.to_string()),
                    vram_total_bytes: vram.device_total(),
                    vram_available_bytes: Some(vram.available),
                    vram_live_budget: vram.live,
                    subgroup_min: Some(caps.subgroup_min),
                    subgroup_max: Some(caps.subgroup_max),
                    subgroup_pref: Some(caps.sg_pref),
                    caps: VulkanGpuCaps {
                        f16: Some(caps.f16),
                        i8_dot: Some(caps.i8_dot),
                        coopmat: Some(caps.f16_coopmat() || caps.f16_coopmat_8x8()),
                        // `VulkanBackend::new_on_with` hard-requires `bufferDeviceAddress`.
                        bda: Some(true),
                        external_memory_fd: d.external_memory_fd,
                        dma_buf: d.external_memory_dma_buf,
                        external_semaphore_fd: Some(be.external_semaphore_supported()),
                    },
                    open_error: None,
                });
                opened.push((d.index, d.name, be));
            }
            Err(err) => {
                vulkan_infos.push(VulkanGpuInfo {
                    index: d.index,
                    name: d.name,
                    device_type: d.device_type.to_string(),
                    integrated: d.integrated,
                    is_default: d.is_default_pick,
                    vendor: None,
                    driver: None,
                    driver_version: None,
                    arch: None,
                    vram_total_bytes: d.vram_bytes,
                    vram_available_bytes: None,
                    vram_live_budget: false,
                    subgroup_min: None,
                    subgroup_max: None,
                    subgroup_pref: None,
                    caps: VulkanGpuCaps {
                        f16: None,
                        i8_dot: None,
                        coopmat: None,
                        bda: None,
                        external_memory_fd: d.external_memory_fd,
                        dma_buf: d.external_memory_dma_buf,
                        external_semaphore_fd: None,
                    },
                    open_error: Some(err.to_string()),
                });
            }
        }
    }

    let mut p2p_matrix = Vec::new();
    if opened.len() >= 2 {
        for (src_idx, src_name, src_be) in &opened {
            for (dst_idx, dst_name, dst_be) in &opened {
                if src_idx == dst_idx {
                    continue;
                }
                let src_dmabuf = src_be.p2p_supported(P2pHandleType::DmaBuf);
                let dst_dmabuf = dst_be.p2p_supported(P2pHandleType::DmaBuf);
                let dmabuf_supported = src_dmabuf && dst_dmabuf;
                let external_semaphore_supported =
                    src_be.external_semaphore_supported() && dst_be.external_semaphore_supported();

                let status = if !dmabuf_supported {
                    let missing = match (src_dmabuf, dst_dmabuf) {
                        (false, false) => "neither device supports dma-buf external memory",
                        (false, true) => "source device lacks dma-buf external memory",
                        (true, false) => "destination device lacks dma-buf external memory",
                        (true, true) => unreachable!(),
                    };
                    P2pStatus::Unsupported {
                        reason: missing.to_string(),
                    }
                } else {
                    match infr_vulkan::p2p_export_and_import_pair(
                        src_be,
                        dst_be,
                        P2P_PROBE_BYTES,
                        P2pHandleType::DmaBuf,
                    ) {
                        Ok(infr_vulkan::P2pPairOutcome::DirectVram { export, imported }) => {
                            drop(imported);
                            drop(export);
                            P2pStatus::DirectP2p
                        }
                        Ok(infr_vulkan::P2pPairOutcome::SharedSysmemDmaBuf {
                            export,
                            imported,
                            vram_error,
                        }) => {
                            drop(imported);
                            drop(export);
                            P2pStatus::SharedSysmemDmaBuf { vram_error }
                        }
                        Err(err) => P2pStatus::HostBounce {
                            reason: err.to_string(),
                        },
                    }
                };

                p2p_matrix.push(P2pPairReport {
                    src_index: *src_idx,
                    src_name: src_name.clone(),
                    dst_index: *dst_idx,
                    dst_name: dst_name.clone(),
                    dmabuf_supported,
                    external_semaphore_supported,
                    status,
                });
            }
        }
    }
    drop(opened);

    (
        GpuSection {
            status: "ok".to_string(),
            vulkan: vulkan_infos,
            metal: Vec::new(),
        },
        p2p_matrix,
    )
}

#[cfg(all(not(vulkan_backend), metal_backend))]
fn collect_gpus_and_p2p(cfg: &Config) -> (GpuSection, Vec<P2pPairReport>) {
    let _ = cfg;
    let metal = match infr_llama::metal_working_set() {
        Some(ws) => vec![MetalGpuInfo {
            name: "Apple Metal (default)".to_string(),
            unified: ws.unified,
            budget_bytes: ws.budget_bytes,
            allocated_bytes: ws.allocated_bytes,
        }],
        None => Vec::new(),
    };
    let status = if metal.is_empty() {
        "no Metal GPU found".to_string()
    } else {
        "ok".to_string()
    };
    (
        GpuSection {
            status,
            vulkan: Vec::new(),
            metal,
        },
        Vec::new(),
    )
}

#[cfg(not(any(vulkan_backend, metal_backend)))]
fn collect_gpus_and_p2p(cfg: &Config) -> (GpuSection, Vec<P2pPairReport>) {
    let _ = cfg;
    (
        GpuSection {
            status: "compiled without vulkan/metal (CPU-only build)".to_string(),
            vulkan: Vec::new(),
            metal: Vec::new(),
        },
        Vec::new(),
    )
}

#[cfg(target_os = "linux")]
fn probe_linux_pcie() -> LinuxPcieHints {
    use std::collections::BTreeSet;
    use std::path::Path;

    let kernel_release = std::fs::read_to_string("/proc/sys/kernel/osrelease")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let iommu_cmdline = std::fs::read_to_string("/proc/cmdline")
        .ok()
        .map_or_default(|s| parse_iommu_cmdline(&s));

    let mut cards: Vec<String> = std::fs::read_dir("/sys/class/drm")
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            is_drm_card_name(&name).then_some(name)
        })
        .collect();
    cards.sort_by_key(|c| drm_card_index(c).unwrap_or(u32::MAX));

    let mut drm_cards = Vec::with_capacity(cards.len());
    let mut groups = BTreeSet::new();
    for card in cards {
        let dev_dir = Path::new("/sys/class/drm").join(&card).join("device");
        let driver = std::fs::read_link(dev_dir.join("driver"))
            .ok()
            .and_then(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string));
        let iommu_group = std::fs::read_link(dev_dir.join("iommu_group"))
            .ok()
            .and_then(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string));
        if let Some(ref g) = iommu_group {
            groups.insert(g.clone());
        }
        let max_bar_bytes = std::fs::read_to_string(dev_dir.join("resource"))
            .ok()
            .and_then(|text| parse_max_bar_bytes(&text));
        let rebar_likely = max_bar_bytes.is_some_and(|b| b >= REBAR_THRESHOLD_BYTES);

        drm_cards.push(DrmCardHint {
            card,
            driver,
            iommu_group,
            max_bar_bytes,
            rebar_likely,
        });
    }

    LinuxPcieHints {
        kernel_release,
        iommu_cmdline,
        iommu_group_count: groups.len(),
        drm_cards,
    }
}

/// Extract the numeric index of a primary `/sys/class/drm` card name (`card0`, `card1`, …),
/// returning `None` for connectors (`card0-DP-1`), render nodes (`renderD128`), or malformed names.
#[cfg(any(target_os = "linux", test))]
fn drm_card_index(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("card")?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<u32>().ok()
}

/// Whether a `/sys/class/drm` entry name is a primary card (`card0`, `card1`, …) rather than a
/// connector (`card0-DP-1`) or render node (`renderD128`).
#[cfg(any(target_os = "linux", test))]
fn is_drm_card_name(name: &str) -> bool {
    drm_card_index(name).is_some()
}

/// Parse IOMMU-related kernel parameters from `/proc/cmdline` text.
#[cfg(any(target_os = "linux", test))]
pub fn parse_iommu_cmdline(cmdline: &str) -> IommuCmdline {
    let mut out = IommuCmdline::default();
    for tok in cmdline.split_whitespace() {
        if tok == "iommu=pt" {
            out.iommu_pt = true;
            out.flags.push(tok.to_string());
        } else if let Some(v) = tok.strip_prefix("intel_iommu=") {
            out.intel_iommu = Some(v.to_string());
            out.flags.push(tok.to_string());
        } else if let Some(v) = tok.strip_prefix("amd_iommu=") {
            out.amd_iommu = Some(v.to_string());
            out.flags.push(tok.to_string());
        } else if tok.starts_with("iommu=") {
            out.flags.push(tok.to_string());
        }
    }
    out
}

/// Parse the largest PCI memory BAR size (in bytes) from `/sys/class/drm/card*/device/resource`.
/// Each line has the form `0xSTART 0xEND 0xFLAGS`; only memory resources (`IORESOURCE_MEM`) with
/// non-zero start and `end >= start` are considered.
#[cfg(any(target_os = "linux", test))]
pub fn parse_max_bar_bytes(resource: &str) -> Option<u64> {
    let mut max_bytes: Option<u64> = None;
    for line in resource.lines() {
        let mut parts = line.split_whitespace();
        let (Some(s_raw), Some(e_raw), Some(f_raw)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let (Some(start), Some(end), Some(flags)) = (
            parse_hex_u64(s_raw),
            parse_hex_u64(e_raw),
            parse_hex_u64(f_raw),
        ) else {
            continue;
        };
        if start == 0 || end < start || (flags & IORESOURCE_MEM) == 0 {
            continue;
        }
        let size = (end - start).saturating_add(1);
        max_bytes = Some(max_bytes.map_or(size, |prev| prev.max(size)));
    }
    max_bytes
}

#[cfg(any(target_os = "linux", test))]
fn parse_hex_u64(raw: &str) -> Option<u64> {
    let hex = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X"))?;
    u64::from_str_radix(hex, 16).ok()
}

impl DoctorReport {
    /// Render this report as human-readable diagnostic text for `infr doctor`.
    pub fn format_text(&self) -> String {
        let mut out = String::new();

        // ── Build & Host ─────────────────────────────────────────────────────────────────────
        let _ = writeln!(out, "Build & Host");
        let _ = writeln!(
            out,
            "  infr:      {} ({})",
            self.build.version, self.build.git_sha
        );
        let _ = writeln!(out, "  platform:  {}/{}", self.build.os, self.build.arch);
        if let Some(ref k) = self.host.os_kernel {
            let _ = writeln!(out, "  kernel:    {k}");
        }
        let _ = writeln!(
            out,
            "  backends:  {}",
            self.build.compiled_backends.join(", ")
        );
        if let Some(ref cpu) = self.host.cpu_model {
            let _ = writeln!(out, "  cpu:       {cpu}");
        }
        let _ = writeln!(
            out,
            "  cpu simd:  {} (supported: {})",
            self.host.cpu_simd_tier,
            self.host.cpu_simd_features.join(", ")
        );
        match self.host.physical_cores {
            Some(phys) => {
                let _ = writeln!(
                    out,
                    "  cores:     {} logical, {} physical",
                    self.host.logical_cores, phys
                );
            }
            None => {
                let _ = writeln!(out, "  cores:     {} logical", self.host.logical_cores);
            }
        }
        let ram_line = match (self.host.ram_total_bytes, self.host.ram_available_bytes) {
            (Some(tot), Some(avail)) => {
                format!("{} total, {} available", fmt_gib(tot), fmt_gib(avail))
            }
            (Some(tot), None) => format!("{} total", fmt_gib(tot)),
            (None, Some(avail)) => format!("{} available", fmt_gib(avail)),
            (None, None) => "unavailable".to_string(),
        };
        let _ = writeln!(out, "  ram:       {ram_line}");

        // ── GPUs ─────────────────────────────────────────────────────────────────────────────
        let _ = writeln!(out, "\nGPUs");
        if self.gpus.vulkan.is_empty() && self.gpus.metal.is_empty() {
            let _ = writeln!(out, "  {}", self.gpus.status);
        } else {
            for gpu in &self.gpus.vulkan {
                let def = if gpu.is_default { "  <- default" } else { "" };
                let _ = writeln!(
                    out,
                    "  Vulkan{}: {} [{}]{}",
                    gpu.index, gpu.name, gpu.device_type, def
                );
                if gpu.vendor.is_some() || gpu.driver.is_some() {
                    let vendor = gpu.vendor.as_deref().unwrap_or("unknown");
                    let driver = gpu.driver.as_deref().unwrap_or("unknown");
                    let ver = gpu.driver_version.map_or_default(|v| format!(" (0x{v:x})"));
                    let arch = gpu
                        .arch
                        .as_deref()
                        .map_or_default(|a| format!(", arch {a}"));
                    let _ = writeln!(out, "    driver:    {vendor} / {driver}{ver}{arch}");
                }
                let vram_str = match gpu.vram_available_bytes {
                    Some(avail) => {
                        let tag = if gpu.vram_live_budget {
                            "live budget"
                        } else {
                            "estimated"
                        };
                        format!(
                            "{} total, {} free ({tag})",
                            fmt_gib(gpu.vram_total_bytes),
                            fmt_gib(avail)
                        )
                    }
                    None => format!("{} total", fmt_gib(gpu.vram_total_bytes)),
                };
                let _ = writeln!(out, "    vram:      {vram_str}");
                if let (Some(min), Some(max)) = (gpu.subgroup_min, gpu.subgroup_max) {
                    let pref = gpu
                        .subgroup_pref
                        .filter(|&p| p > 0)
                        .map_or_default(|p| format!(" (pref {p})"));
                    let _ = writeln!(out, "    subgroup:  {min}..={max}{pref}");
                }
                let _ = writeln!(
                    out,
                    "    caps:      f16={} i8_dot={} coopmat={} bda={} ext_mem_fd={} dma_buf={} ext_sem_fd={}",
                    fmt_opt_bool(gpu.caps.f16),
                    fmt_opt_bool(gpu.caps.i8_dot),
                    fmt_opt_bool(gpu.caps.coopmat),
                    fmt_opt_bool(gpu.caps.bda),
                    fmt_bool(gpu.caps.external_memory_fd),
                    fmt_bool(gpu.caps.dma_buf),
                    fmt_opt_bool(gpu.caps.external_semaphore_fd),
                );
                if let Some(ref err) = gpu.open_error {
                    let _ = writeln!(out, "    open err:  {err}");
                }
            }
            for gpu in &self.gpus.metal {
                let mem = if gpu.unified { "unified" } else { "discrete" };
                let _ = writeln!(out, "  Metal: {} [{}]", gpu.name, mem);
                let _ = writeln!(
                    out,
                    "    memory:    {} recommended max working set, {} allocated",
                    fmt_gib(gpu.budget_bytes),
                    fmt_gib(gpu.allocated_bytes)
                );
            }
        }

        // ── Multi-GPU P2P Matrix ─────────────────────────────────────────────────────────────
        let any_p2p_fallback = self
            .p2p_matrix
            .iter()
            .any(|p| !matches!(p.status, P2pStatus::DirectP2p));
        let any_shared_sysmem = self
            .p2p_matrix
            .iter()
            .any(|p| matches!(p.status, P2pStatus::SharedSysmemDmaBuf { .. }));
        if !self.p2p_matrix.is_empty() {
            let _ = writeln!(out, "\nMulti-GPU P2P Matrix (64 KiB dma-buf probe)");
            for pair in &self.p2p_matrix {
                let _ = writeln!(
                    out,
                    "  Vulkan{} -> Vulkan{}: {} (dma_buf={}, ext_sem={})",
                    pair.src_index,
                    pair.dst_index,
                    format_p2p_status(&pair.status),
                    fmt_bool(pair.dmabuf_supported),
                    fmt_bool(pair.external_semaphore_supported),
                );
            }
            if any_p2p_fallback {
                let _ = writeln!(out, "\nMulti-GPU Mode Guidance (without direct P2P)");
                if any_shared_sysmem {
                    let _ = writeln!(
                        out,
                        "  - Shared sysmem dma-buf avoids CPU copies compared to host-bounce, but transfers still cross system RAM over PCIe."
                    );
                }
                let _ = writeln!(
                    out,
                    "  - Models that fit on one GPU: use `infr multi model@Vulkan0 model@Vulkan1` (load-balanced independent replicas — zero inter-GPU traffic, ~2x aggregate throughput for concurrent requests)."
                );
                let _ = writeln!(
                    out,
                    "  - Models larger than one GPU: prefer `pipeline` (one handoff per stage boundary) or `expert_parallel` (for MoE) over `tensor_parallel` (which does 2 all-reduces per layer)."
                );
            }
        }

        // ── Linux PCIe / IOMMU / ReBAR Hints ─────────────────────────────────────────────────
        if let Some(ref pcie) = self.linux_pcie {
            let _ = writeln!(out, "\nLinux PCIe / IOMMU / ReBAR");
            if let Some(ref rel) = pcie.kernel_release {
                let _ = writeln!(out, "  kernel:       {rel}");
            }
            let cmdline_str = if pcie.iommu_cmdline.flags.is_empty() {
                "none".to_string()
            } else {
                pcie.iommu_cmdline.flags.join(" ")
            };
            let _ = writeln!(
                out,
                "  iommu flags:  {cmdline_str} (iommu=pt: {})",
                fmt_bool(pcie.iommu_cmdline.iommu_pt)
            );
            let _ = writeln!(out, "  iommu groups: {}", pcie.iommu_group_count);
            if pcie.drm_cards.is_empty() {
                let _ = writeln!(out, "  drm cards:    none detected");
            } else {
                for card in &pcie.drm_cards {
                    let drv = card.driver.as_deref().unwrap_or("unknown");
                    let grp = card.iommu_group.as_deref().unwrap_or("none");
                    let bar = card
                        .max_bar_bytes
                        .map_or_else(|| "unknown".to_string(), fmt_gib);
                    let rebar = if card.rebar_likely { "yes" } else { "no" };
                    let _ = writeln!(
                        out,
                        "  {}: driver={drv}, iommu_group={grp}, max_bar={bar}, rebar={rebar}",
                        card.card
                    );
                }
            }

            if any_p2p_fallback {
                let _ = writeln!(out, "\nLinux P2P Troubleshooting");
                let _ = writeln!(
                    out,
                    "  - Enable Resizable BAR (ReBAR / Above 4G Decoding) in BIOS so GPU VRAM BARs are >= 1 GiB."
                );
                let _ = writeln!(
                    out,
                    "  - Check PCIe topology: GPUs should share a PCIe switch or report pci_p2pdma_distance >= 0."
                );
                let _ = writeln!(
                    out,
                    "  - Check IOMMU/ACS: try `iommu=pt` on the kernel command line and verify ACS does not force root-complex routing."
                );
            }
        }

        out
    }
}

/// Render a [`P2pStatus`] for human-readable output.
pub fn format_p2p_status(status: &P2pStatus) -> String {
    match status {
        P2pStatus::DirectP2p => "direct P2P".to_string(),
        P2pStatus::SharedSysmemDmaBuf { vram_error } => {
            format!("shared sysmem dma-buf (no CPU copy; direct VRAM rejected: {vram_error})")
        }
        P2pStatus::HostBounce { reason } => format!("host-bounce ({reason})"),
        P2pStatus::Unsupported { reason } => format!("unsupported ({reason})"),
    }
}

fn fmt_gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

fn fmt_bool(v: bool) -> &'static str {
    if v { "yes" } else { "no" }
}

fn fmt_opt_bool(v: Option<bool>) -> &'static str {
    match v {
        Some(true) => "yes",
        Some(false) => "no",
        None => "?",
    }
}

#[cfg(test)]
#[path = "doctor_tests.rs"]
mod tests;
