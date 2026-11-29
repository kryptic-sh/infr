//! The device memory in use, read once the driver's figure has settled: what a GPU test waits on
//! before it builds a limit on that figure, or before it opens a run that needs the memory an
//! earlier run freed.
//!
//! Shared by `cpu_backend.rs` and `mapped_release.rs` (through `#[path]`) and by `infr-llama`'s
//! in-crate `seam::model::vram_limit_tests` (through `#[path]` from `src/`).

/// How far apart [`settled_use`]'s readings are taken.
pub const IN_USE_PERIOD: std::time::Duration = std::time::Duration::from_millis(100);

/// Consecutive readings within [`IN_USE_SLACK`] of each other that [`settled_use`] takes as
/// settled.
pub const IN_USE_STEADY: usize = 5;

/// How far two readings may differ and still count as the same figure: what the desktop sharing
/// the device moves by between readings.
pub const IN_USE_SLACK: u64 = 16 << 20;

/// The longest [`settled_use`] waits for the figure to settle before it fails.
pub const IN_USE_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// The device memory in use on `vk`'s device, by this process and every other, as `vk` reads it
/// once the figure has settled.
///
/// Memory this process freed keeps counting in the driver's reported usage for a while after the
/// free. A limit built on such a reading leaves far more room than the test meant, a figure taken
/// on one backend and used on the next misses what the first one freed, and a run opened at once
/// starts beside memory that is no longer anyone's. Settled is [`IN_USE_STEADY`] consecutive
/// readings, [`IN_USE_PERIOD`] apart, within [`IN_USE_SLACK`] of each other; one that does not
/// settle within [`IN_USE_WAIT`] fails the test, since nothing built on it would mean what the
/// test says.
///
/// Settled means stable, not released: a driver that holds the figure flat for longer than the
/// readings span and only then drops it passes here early, with the freed memory still counted.
///
/// Read off the driver's own figure (`driver_vram`), which is where every backend opened after
/// the reading starts from. A backend's `vram` is held at the budget it had when it opened on a
/// driver whose figure does not drop with allocations (Mesa ANV on the integrated GPU, whose
/// budget follows the host's available memory): read through it, memory freed after the reader
/// opened would never be seen to land, and memory the host takes and gives back during a run
/// would not be seen to move.
pub fn settled_use(vk: &infr_vulkan::VulkanBackend) -> u64 {
    let used = || {
        let v = vk.driver_vram();
        v.total - v.available
    };
    let start = std::time::Instant::now();
    let first = used();
    let mut window = vec![first];
    loop {
        let (lo, hi) = window
            .iter()
            .fold((u64::MAX, 0), |(lo, hi), &u| (lo.min(u), hi.max(u)));
        if window.len() >= IN_USE_STEADY && hi - lo <= IN_USE_SLACK {
            let settled = *window.last().expect("a reading");
            eprintln!(
                "in use: {settled} bytes, settled after {} ms from a first reading of {first}",
                start.elapsed().as_millis()
            );
            return settled;
        }
        assert!(
            start.elapsed() < IN_USE_WAIT,
            "the device's memory in use did not settle within {IN_USE_WAIT:?}: first {first}, \
             last readings {window:?}"
        );
        std::thread::sleep(IN_USE_PERIOD);
        window.push(used());
        if window.len() > IN_USE_STEADY {
            window.remove(0);
        }
    }
}

/// `f` on a backend `open` opens beside `reader`, or `None` when it does not open: what was freed
/// before is waited for ([`settled_use`]) before it opens, and what it frees once dropped is
/// waited for before this returns, so a run opened next is not placed beside memory that is no
/// longer anyone's. For a reading a run's own backend would make, without leaving a second
/// backend open during the run.
// The in-crate limit tests read through their reader alone.
#[allow(dead_code)]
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
