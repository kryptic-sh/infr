//! Whether a model test may load its model on the device it picked without starving the host: the
//! residency rule the tolerance gate (`forced::checked_device`, behind `resident_device_for` and
//! `resident_device_beside_copy_for`) and `cpu_backend`'s resident-room tests check before
//! loading, and the device-memory rule (`device_verdict`, on the room a run's own backend has,
//! `opened_room`) that `cpu_backend`'s paged and resident tests, the tolerance gate on a discrete
//! device and `mapped_release` check on top of it (`resident_device_verdict` for a resident run).
//!
//! Shared by `cpu_backend/`, `mapped_release.rs` and `support/forced.rs` (so `gpu_tolerance.rs`)
//! through `#[path]`.

/// Host bytes a resident load takes on a unified-memory device per byte of GGUF: the device copy,
/// which is system RAM there, plus the mapped file pages the upload read through, which stay in the
/// process's working set while the model is up. Measured on Windows on 2026-11-15 with the
/// integrated GPU, each test run alone: Qwen3-30B-A3B Q4_K_M's 18.56 GB file took available memory
/// from 38058 MiB to 3596 MiB (1.95 bytes per file byte), and ERNIE-4.5-21B-A3B Q4_K_M's 13.33 GB
/// file from 35444 MiB to 11135 MiB (1.91), rounded up here.
pub const UNIFIED_RESIDENT_FACTOR: u64 = 2;

/// The cap on the host memory a model resident on a unified-memory device must still leave free.
/// The gate runs on a box other sessions share, and a gate run on the integrated GPU that took the
/// host down to its last few GB was killed for low memory and took other sessions' runs with it, so
/// the margin is the headroom those sessions are owed, not what this run needs to finish. Also the
/// margin taken when the host's total memory is unknown, where the conservative answer is the cap.
pub const UNIFIED_HOST_MARGIN: u64 = 12 << 30;

/// The share of the host's total memory the margin is held to when that is below
/// [`UNIFIED_HOST_MARGIN`]. Reciprocal — `total / UNIFIED_HOST_FRACTION`.
///
/// The margin is headroom owed to the rest of a shared machine, and what the rest of a machine runs
/// scales with the machine: on a 16 GB host, the resident load plus a fixed [`UNIFIED_HOST_MARGIN`]
/// is more than the host has free once its desktop is running, so every model test on its
/// integrated GPU would skip, however small the model.
pub const UNIFIED_HOST_FRACTION: u64 = 4;

/// The host memory a unified-memory load must leave free on a host with `total` bytes of physical
/// memory (`None` where the platform cannot say): the smaller of [`UNIFIED_HOST_MARGIN`] and
/// `total / UNIFIED_HOST_FRACTION`.
pub fn unified_host_margin(total: Option<u64>) -> u64 {
    total.map_or(UNIFIED_HOST_MARGIN, |t| {
        (t / UNIFIED_HOST_FRACTION).min(UNIFIED_HOST_MARGIN)
    })
}

/// [`load_verdict`] for a model whose file holds `model_bytes`, its load priced at
/// [`UNIFIED_RESIDENT_FACTOR`] per file byte.
pub fn resident_verdict(
    unified: bool,
    available: Option<u64>,
    total: Option<u64>,
    model_bytes: u64,
) -> Result<(), String> {
    load_verdict(
        unified,
        available,
        total,
        model_bytes.saturating_mul(UNIFIED_RESIDENT_FACTOR),
    )
}

/// Whether a test may run a load that takes `load_bytes` of host memory on a unified-memory device
/// (the device copy of the weights and the mapped file), given whether the device's memory is the
/// host's (`unified`), the host memory `available` now and the host's `total` memory. `Err`
/// carries why not, naming the memory needed, the margin in it and what is available.
///
/// A discrete device always runs: its VRAM is its own pool and the host only maps the file. A
/// unified device runs when the load leaves [`unified_host_margin`] free, and skips when it would
/// not — or when the platform cannot say how much is free, since that is no evidence it fits.
pub fn load_verdict(
    unified: bool,
    available: Option<u64>,
    total: Option<u64>,
    load_bytes: u64,
) -> Result<(), String> {
    if !unified {
        return Ok(());
    }
    let gb = |b: u64| b as f64 / 1e9;
    let margin = unified_host_margin(total);
    let need = load_bytes.saturating_add(margin);
    match available {
        None => Err(format!(
            "on a unified-memory device: no figure for free host memory (no probe on this \
             platform, or it failed), so nothing shows a {:.1} GB load fits",
            gb(load_bytes)
        )),
        Some(avail) if avail < need => Err(format!(
            "on a unified-memory device needs {:.1} GB of host memory (a {:.1} GB load + a \
             {:.1} GB margin); {:.1} GB available",
            gb(need),
            gb(load_bytes),
            gb(margin),
            gb(avail)
        )),
        Some(_) => Ok(()),
    }
}

/// The host memory available now and the host's total, each `None` where the platform cannot say.
fn host_memory() -> (Option<u64>, Option<u64>) {
    (
        infr_core::hostmem::available_bytes(),
        infr_plat::mem::total(),
    )
}

/// [`resident_verdict`] on this host's memory, probed now.
#[allow(
    dead_code,
    reason = "cpu_backend prices its own loads via host_load_room"
)]
pub fn host_room(unified: bool, model_bytes: u64) -> Result<(), String> {
    let (available, total) = host_memory();
    resident_verdict(unified, available, total, model_bytes)
}

/// [`load_verdict`] on this host's memory, probed now.
#[allow(
    dead_code,
    reason = "only cpu_backend prices a load from the weights' footprint"
)]
pub fn host_load_room(unified: bool, load_bytes: u64) -> Result<(), String> {
    let (available, total) = host_memory();
    load_verdict(unified, available, total, load_bytes)
}

/// Whether a run that takes up to `need` bytes of device memory fits the `room` the device's
/// allocation guard would still admit (its free memory less the guard's headroom). `Err` carries
/// why not, naming both. Unlike [`resident_verdict`] this holds on a discrete device too: an
/// explicit `paging.cache` is allocated at the size asked, not sized down to what is free, so a
/// device short of it refuses the run rather than paging further, and a run that must stay
/// resident would page instead of failing.
#[allow(
    dead_code,
    reason = "gpu_tolerance and mapped_release only call device_verdict on non-macOS builds"
)]
pub fn device_verdict(need: u64, room: u64) -> Result<(), String> {
    if need <= room {
        return Ok(());
    }
    let gb = |b: u64| b as f64 / 1e9;
    Err(format!(
        "needs up to {:.2} GB of device memory; the device can still allocate {:.2} GB",
        gb(need),
        gb(room)
    ))
}

/// What a run on a device has, read on a backend opened for the reading ([`opened_room`]).
#[cfg(not(target_os = "macos"))]
pub struct OpenedRoom {
    /// What the allocation guard would still admit.
    pub room: u64,
    /// The upload staging a resident weight load takes from that room
    /// (`WeightLoadCost::staging`).
    pub staging: u64,
    /// The device's name.
    #[allow(
        dead_code,
        reason = "the tolerance gate names the device from its listing instead"
    )]
    pub device: String,
}

/// What the allocation guard would still admit to a run on `vk`'s device, with the upload staging
/// a weight load there takes and the device's name, read on `vk`, which must have been opened for
/// the reading and not have allocated anything yet; it is dropped by the caller.
///
/// A run opens a backend of its own, and opening one takes device memory before any weight loads.
/// A figure read on a backend that was already open, or by the driver alone, leaves that out and
/// overstates the run's room by as much, which on a small card is the difference between a run
/// that fits and one the guard refuses; read on a backend opened beside whatever else is open now,
/// as the run's will be, the cost is in the figure.
#[cfg(not(target_os = "macos"))]
pub fn opened_room(vk: &infr_vulkan::VulkanBackend) -> OpenedRoom {
    OpenedRoom {
        room: vk.alloc_room(),
        staging: vk.weight_load_cost().staging,
        device: infr_core::backend::Backend::capabilities(vk).name,
    }
}

/// [`device_verdict`] for a resident run of a model of `model_bytes` on `vk`'s device, priced at
/// its floor (`placement_room::resident_floor`, which every file including this one includes
/// beside it) against the room [`opened_room`] reads on `vk`.
#[cfg(not(target_os = "macos"))]
pub fn resident_device_verdict(
    vk: &infr_vulkan::VulkanBackend,
    model_bytes: u64,
) -> Result<(), String> {
    let r = opened_room(vk);
    device_verdict(
        super::placement_room::resident_floor(model_bytes, r.staging),
        r.room,
    )
}
