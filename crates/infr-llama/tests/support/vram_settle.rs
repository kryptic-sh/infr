//! The device memory in use, read once the driver's figure has settled: what a GPU test waits on
//! before it builds a limit on that figure, or before it opens a run that needs the memory an
//! earlier run freed.
//!
//! Shared by `cpu_backend/` and `mapped_release.rs` (through `#[path]`) and by `infr-llama`'s
//! in-crate `seam::model::max_vram_tests` (through `#[path]` from `src/`). The settle itself,
//! which knows no backend, is `infr_testkit::settle`.

use infr_testkit::settle::settled;

/// The device memory in use on `vk`'s device, by this process and every other, as `vk` reads it
/// once the figure has settled.
///
/// Memory this process freed keeps counting in the driver's reported usage for a while after the
/// free. A limit built on such a reading leaves far more room than the test meant, a figure taken
/// on one backend and used on the next misses what the first one freed, and a run opened at once
/// starts beside memory that is no longer anyone's. Settled is as [`settled`] takes it, and one
/// that does not settle fails the test, since nothing built on it would mean what the test says.
///
/// Read off the driver's own figure (`driver_vram`), which is where every backend opened after
/// the reading starts from. A backend's `vram` is held at the budget it had when it opened on a
/// driver whose figure does not drop with allocations (Mesa ANV on the integrated GPU, whose
/// budget follows the host's available memory): read through it, memory freed after the reader
/// opened would never be seen to land, and memory the host takes and gives back during a run
/// would not be seen to move.
pub fn settled_use(vk: &infr_vulkan::VulkanBackend) -> u64 {
    settled("the device's memory in use", || {
        let v = vk.driver_vram();
        v.total - v.available
    })
}

/// `f` on a backend `open` opens beside `reader`, or `None` when it does not open: what was freed
/// before is waited for ([`settled_use`]) before it opens, and what it frees once dropped is
/// waited for before this returns, so a run opened next is not placed beside memory that is no
/// longer anyone's. For a reading a run's own backend would make, without leaving a second
/// backend open during the run.
#[allow(
    dead_code,
    reason = "the in-crate limit tests read through their reader alone"
)]
pub fn on_fresh_backend<T>(
    reader: &infr_vulkan::VulkanBackend,
    open: impl FnOnce() -> Option<infr_vulkan::VulkanBackend>,
    f: impl FnOnce(&infr_vulkan::VulkanBackend) -> T,
) -> Option<T> {
    settled_use(reader);
    let vk = open()?;
    let out = f(&vk);
    drop(vk);
    settled_use(reader);
    Some(out)
}
