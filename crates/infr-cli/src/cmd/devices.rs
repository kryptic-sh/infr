//! `infr devices`.

use crate::*;

/// `infr devices` — enumerate the Vulkan physical devices (index/name/type/VRAM), mark the default
/// pick, and report external-memory extensions so that a multi-GPU setup can see its P2P surface,
/// and each device's last-level cache figure as far as it is known without opening the device.
pub fn cmd_devices(cfg: &Config) -> anyhow::Result<()> {
    #[cfg(target_os = "macos")]
    {
        let _ = cfg;
        Err(vulkan_unavailable())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let devs = infr_vulkan::VulkanBackend::enumerate_devices(cfg)
            .context("listing the Vulkan devices")?;
        if devs.is_empty() {
            // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
            println!("no Vulkan GPU found (CPU devices such as llvmpipe are not listed)");
            return Ok(());
        }
        // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
        println!(
            "{} Vulkan device(s) (select with `--dev VulkanN` / `INFR_DEV=VulkanN`):\n",
            devs.len()
        );
        for d in &devs {
            let mark = if d.is_default_pick {
                "  <- default"
            } else {
                ""
            };
            // Bytes → GiB with one decimal (matches the backend's fmt_bytes feel; local to avoid a dep).
            let vram = format!("{:.1} GiB", d.vram_bytes as f64 / (1u64 << 30) as f64);
            // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
            println!(
                "  Vulkan{}: {} [{}, {} device-local]{}",
                d.index, d.name, d.device_type, vram, mark
            );
            if let Some((cap, real)) = d.max_vram {
                let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
                // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
                println!(
                    "           vram limit: a run budgets against {:.1} GiB, not this device's \
                     {:.1} GiB (INFR_MAX_VRAM / kernels.vulkan.max_vram)",
                    gib(cap),
                    gib(real)
                );
            }
            let mut ext = Vec::new();
            if d.external_memory {
                ext.push("external_memory");
            }
            if d.external_memory_fd {
                ext.push("external_memory_fd");
            }
            if d.external_memory_dma_buf {
                ext.push("external_memory_dma_buf");
            }
            // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
            println!(
                "           external-memory: {}",
                if ext.is_empty() {
                    "none".to_string()
                } else {
                    ext.join(", ")
                }
            );
            // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
            println!("           last-level cache: {}", llc_line(&d.llc));
        }
        Ok(())
    }
}

/// `infr devices`' last-level cache line: the figure and where it came from.
#[cfg(not(target_os = "macos"))]
fn llc_line(f: &infr_vulkan::LlcFigure) -> String {
    match f.bytes {
        None => f.source.clone(),
        Some(0) => format!("not known ({})", f.source),
        Some(b) => format!(
            "{:.1} MiB, {b} bytes ({})",
            b as f64 / (1u64 << 20) as f64,
            f.source
        ),
    }
}
