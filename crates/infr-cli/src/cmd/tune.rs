//! `infr tune`: the tuning rows and parameters of a device.

use crate::*;

/// `infr tune`: `show` and `list` print the tuning parameter set of one Vulkan device, resolved
/// exactly as a run on it would resolve it (the same config, environment and command line), by
/// creating the backend; `check` is [`tune_check::run`]; `audit` runs the offline built-in
/// tuning-table audit (`infr_vulkan::tuning::audit_builtin_table`).
pub fn cmd_tune(action: &TuneCmd, cfg: &Arc<Config>) -> anyhow::Result<()> {
    #[cfg(target_os = "macos")]
    {
        let _ = (action, cfg);
        Err(vulkan_unavailable())
    }
    #[cfg(not(target_os = "macos"))]
    match action {
        TuneCmd::Show { json, .. } => {
            let be = tune_backend(cfg)?;
            // Settles `device.llc_bytes`, measuring it if nothing gives it yet: this is where a
            // user looks for the figure.
            let report = &be.tuning_report_measured();
            let vram = be.vram();
            if *json {
                // print-ok: program OUTPUT — the `infr tune show --json` document.
                println!(
                    "{}",
                    serde_json::to_string_pretty(&tune_json(report, &vram))?
                );
            } else {
                // print-ok: program OUTPUT — the `infr tune show` listing users pipe and paste.
                print!("{}", format_tune_show(report, &vram));
            }
            Ok(())
        }
        TuneCmd::List { family, .. } => {
            let be = tune_backend(cfg)?;
            let report = be.tuning_report();
            if let Some(f) = family.as_deref() {
                let known = report
                    .params
                    .iter()
                    .any(|p| p.key.split('.').next() == Some(f));
                if !known {
                    let mut families: Vec<&str> = report
                        .params
                        .iter()
                        .filter_map(|p| p.key.split('.').next())
                        .collect();
                    families.dedup();
                    anyhow::bail!("no tuning family `{f}` (families: {})", families.join(", "));
                }
            }
            // print-ok: program OUTPUT — the `infr tune list` listing.
            print!("{}", report.list(family.as_deref()));
            Ok(())
        }
        TuneCmd::Check {
            model,
            against: crate::cli::Against::CpuReference,
            json,
            ..
        } => tune_check::run(model, *json, cfg),
        TuneCmd::Audit => {
            let audit = infr_vulkan::tuning::audit_builtin_table();
            // print-ok: program OUTPUT — the `infr tune audit` report.
            print!("{}", audit.format());
            Ok(())
        }
    }
}

/// Require `cfg` to select a Vulkan device (the default off macOS, or an explicit `VulkanN`),
/// refusing `cpu`, `metal`, an unavailable Vulkan backend on macOS, or an invalid `device.dev`
/// (`--dev` / `INFR_DEV` / `[device] dev`) before opening a Vulkan backend.
#[cfg(not(target_os = "macos"))]
pub fn ensure_vulkan_backend(cfg: &Config) -> anyhow::Result<()> {
    match selected_backend(cfg)? {
        Backend::Vulkan(_) => Ok(()),
        Backend::Cpu => anyhow::bail!(
            "`infr tune` tunes Vulkan devices, and the selected device is `cpu` \
             (`--dev` / INFR_DEV / `[device] dev`)"
        ),
        Backend::Metal => anyhow::bail!(
            "`infr tune` tunes Vulkan devices, and the selected device is `metal` \
             (`--dev` / INFR_DEV / `[device] dev`)"
        ),
    }
}

/// The Vulkan backend `infr tune` reads a device's tuning from: the one a run under `cfg` would
/// create.
#[cfg(not(target_os = "macos"))]
pub fn tune_backend(cfg: &Arc<Config>) -> anyhow::Result<infr_vulkan::VulkanBackend> {
    ensure_vulkan_backend(cfg)?;
    infr_vulkan::VulkanBackend::new_with(Arc::clone(cfg)).context("opening the Vulkan device")
}

/// Human-readable byte size for `infr tune show`'s memory line (matches `infr-vulkan`'s
/// `fmt_bytes`).
#[cfg(not(target_os = "macos"))]
fn fmt_mem_bytes(b: u64) -> String {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    match b {
        b if b >= GIB => format!("{:.2} GiB", b as f64 / GIB as f64),
        b if b >= MIB => format!("{:.1} MiB", b as f64 / MIB as f64),
        b if b >= KIB => format!("{:.1} KiB", b as f64 / KIB as f64),
        b => format!("{b} B"),
    }
}

/// The `memory:` header line of `infr tune show`, aligned to the 9-column header (`device:  `,
/// `memory:  `, `match:   `, `hash:    `, `rows:`).
#[cfg(not(target_os = "macos"))]
fn format_tune_memory(vram: &infr_vulkan::VramInfo) -> String {
    let mut tags: Vec<&'static str> = Vec::new();
    if !vram.live {
        tags.push("static");
    }
    if vram.uma {
        tags.push("unified");
    }
    let limit_clause = vram.configured_limit.map(|lim| {
        let real = vram.device_total();
        if vram.limited_from.is_some() {
            format!(
                "limit {}, capping {} device",
                fmt_mem_bytes(lim),
                fmt_mem_bytes(real)
            )
        } else {
            format!(
                "limit {} >= {} device, no effect",
                fmt_mem_bytes(lim),
                fmt_mem_bytes(real)
            )
        }
    });
    let detail = match (tags.is_empty(), limit_clause) {
        (true, None) => String::new(),
        (false, None) => format!(" ({})", tags.join(", ")),
        (true, Some(lim)) => format!(" ({lim})"),
        (false, Some(lim)) => format!(" ({}; {lim})", tags.join(", ")),
    };
    format!(
        "memory:  {} available / {} total{detail}",
        fmt_mem_bytes(vram.available),
        fmt_mem_bytes(vram.total)
    )
}

/// `infr tune show`'s text output: inserts the live `memory:` line right after `device:` so the
/// offline `TuningReport::show()` fixture snapshots stay untouched.
#[cfg(not(target_os = "macos"))]
fn format_tune_show(
    report: &infr_vulkan::tuning::TuningReport,
    vram: &infr_vulkan::VramInfo,
) -> String {
    let shown = report.show();
    let mem_line = format_tune_memory(vram);
    match shown.split_once('\n') {
        Some((first, rest)) => format!("{first}\n{mem_line}\n{rest}"),
        None => format!("{shown}\n{mem_line}\n"),
    }
}

/// `infr tune show --json`'s document.
#[cfg(not(target_os = "macos"))]
fn tune_json(
    r: &infr_vulkan::tuning::TuningReport,
    vram: &infr_vulkan::VramInfo,
) -> serde_json::Value {
    let d = &r.device;
    serde_json::json!({
        "device": {
            "name": d.name,
            "vendor": d.vendor(),
            "vendor_id": format!("{:#06x}", d.vendor_id),
            "device_id": format!("{:#06x}", d.device_id),
            "driver": d.driver,
            "driver_version": format!("{:#x}", d.driver_version),
            "arch": d.arch,
            "integrated": d.integrated,
            "compute_units": d.compute_units,
            "subgroup_min": d.subgroup_min,
            "subgroup_max": d.subgroup_max,
            "wave64": d.wave64,
            "max_shared_memory": d.max_shared_memory,
            "matrix_units": d.matrix_units,
            "dot_accelerated": d.dot_accelerated,
        },
        "memory": {
            "total_bytes": vram.total,
            "available_bytes": vram.available,
            "device_total_bytes": vram.device_total(),
            "limit_bytes": vram.configured_limit,
            "live": vram.live,
            "unified": vram.uma,
        },
        "match": r.match_key(),
        "hash": r.hash(),
        "rows_off": r.rows_off,
        "rows": r.rows.iter().map(|row| serde_json::json!({
            "id": row.id,
            "level": row.level,
            "verified": row.verified,
            "params": row.params,
        })).collect::<Vec<_>>(),
        "params": r.params.iter().map(|p| serde_json::json!({
            "key": p.key,
            "value": p.value,
            "source": p.source,
            "kind": p.kind,
            "range": p.range,
            "axis": p.axis,
        })).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
#[path = "tune_tests.rs"]
mod tests;
