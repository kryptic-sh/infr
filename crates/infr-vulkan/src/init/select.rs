//! The physical device and the queue family init binds.

use super::*;

/// The physical device this backend binds and its properties, after logging the list it is
/// picked from.
pub(super) fn select_physical_device(
    instance: &ash::Instance,
    explicit_index: Option<usize>,
    cfg: &Config,
) -> Result<(
    vk::PhysicalDevice,
    vk::PhysicalDeviceProperties,
    usize,
    Option<[u8; vk::UUID_SIZE]>,
)> {
    // ── physical device: `INFR_DEV` if set, else prefer discrete ──────────
    // `INFR_DEV=VulkanN` (set by the CLI's `--dev`) names the Nth GPU of the process's device
    // snapshot: its first listing, one entry per physical GPU and none for a CPU device (see
    // `physical_devices`), meant to match llama.cpp's `--dev VulkanN` naming so the two tools
    // address the same GPU on a multi-GPU box. Unset => the snapshot's first DISCRETE_GPU,
    // else its device 0. Either way the device is found again by UUID in today's listing.
    //
    // An out-of-range / unparseable INFR_DEV is a hard error, NOT a fallback: silently running
    // on a different GPU than the one asked for produces numbers that look plausible and are
    // wrong, which is far worse than refusing to start. So is a snapshot GPU that is gone,
    // even when nothing at all is listed now (see `pick_device`).
    let (pdevices, ids) = VulkanBackend::physical_devices(instance)?;

    // Make enumeration VISIBLE (the campaign asked for it): one line per physical device at
    // init — index (the `VulkanN` / `INFR_DEV` / `new_on` handle), name, class, device-local
    // heap. Silent-picking one GPU on a multi-GPU box is exactly what hid device selection.
    let snapshot = device_snapshot_cell();
    for (i, pos) in snapshot_positions(device_snapshot(snapshot, &ids), &ids) {
        let (pd, name) = (pdevices[pos], &ids[pos].name);
        // SAFETY: `pd` is one of `instance`'s, from `physical_devices` above.
        let p = unsafe { instance.get_physical_device_properties(pd) };
        // SAFETY: `pd` is one of `instance`'s, from `physical_devices` above.
        let mp = unsafe { instance.get_physical_device_memory_properties(pd) };
        let dev_local: u64 = (0..reported_heaps(&mp).len())
            .filter(|&h| {
                mp.memory_heaps[h]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .map(|h| mp.memory_heaps[h].size)
            .sum();
        tracing::info!(
            "[infr] vulkan device Vulkan{i}: {name} ({}, {})",
            device_type_str(p.device_type),
            fmt_bytes(dev_local),
        );
    }

    // Explicit index (`new_on`) wins outright and bypasses the env/discrete rule — the
    // multi-device path.
    let (picked, pos) =
        VulkanBackend::pick_device(snapshot, &ids, explicit_index, cfg.device.dev.as_deref())?;
    let physical_device = pdevices[pos];

    // Fetched once: the selection log, the queue-family choice and the timestamp period all
    // read the same properties.
    // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
    // destroyed.
    let dev_props = unsafe { instance.get_physical_device_properties(physical_device) };

    // Selection log: which of the enumerated devices this backend actually bound.
    tracing::info!(
        "[infr] vulkan: selected Vulkan{picked}={} ({})",
        ids[pos].name,
        device_type_str(dev_props.device_type),
    );

    Ok((physical_device, dev_props, picked, ids[pos].uuid))
}

/// The compute queue family `queue.family` picks and its properties, noted in the tuning report.
pub(super) fn choose_queue_family(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    tuned: &tuning::Tuning,
    tuning_report: &mut tuning::TuningReport,
) -> Result<(u32, vk::QueueFamilyProperties)> {
    // ── compute queue family ───────────────────────────────────────────────
    // `queue.family` (see `tuning::families`) decides between a COMPUTE-only family and the
    // universal one; `pick_queue_family` holds the rule, including the refusal of a family
    // that writes no timestamps.
    // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
    // destroyed.
    let qf_props = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    let (queue_family_index, queue_outcome) =
        VulkanBackend::pick_queue_family(&qf_props, tuned.queue_family)
            .ok_or_else(|| be("no compute queue family found"))?;
    let chosen_family = &qf_props[queue_family_index as usize];
    // One line for the log and for `infr tune show`: the family, and why it was picked.
    let queue_note = format!(
        "queue family {queue_family_index} ({}, timestampValidBits {}): {}",
        if chosen_family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
            "universal: graphics and compute"
        } else {
            "compute-only"
        },
        chosen_family.timestamp_valid_bits,
        queue_outcome.reason()
    );
    let queue_setting = tuned.queue_family.name();
    if queue_outcome.warns(tuned.queue_family) {
        tracing::warn!("[infr] vulkan: queue.family = {queue_setting}, picked {queue_note}");
    } else {
        tracing::info!("[infr] vulkan: queue.family = {queue_setting}, picked {queue_note}");
    }
    tuning_report.note("queue.family", &format!("picked {queue_note}"));
    Ok((queue_family_index, *chosen_family))
}
