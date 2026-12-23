//! The budget probe against a fake driver.

use super::*;

/// How a fake driver's `heapBudget` answers ([`FakeHeap`]).
#[derive(Clone, Copy, PartialEq)]
enum BudgetShape {
    /// What the other processes leave of the heap: an allocation of this process's lowers
    /// the free figure the moment it is made, as RADV and the discrete drivers do.
    Honest,
    /// Mesa ANV on a unified-memory iGPU, as measured on the RPL-U: the budget is the usage
    /// plus nine tenths of the host's available memory, which an allocation lowers only once
    /// its pages are written.
    Anv,
}

/// One heap of a fake driver answering `VK_EXT_memory_budget`.
struct FakeHeap {
    shape: BudgetShape,
    size: u64,
    /// What everything outside this process holds.
    others: std::cell::Cell<u64>,
    /// What this process has allocated.
    usage: std::cell::Cell<u64>,
    /// What of `usage` has had its pages written.
    written: std::cell::Cell<u64>,
    /// Whether an allocation succeeds.
    allocates: bool,
}

impl FakeHeap {
    fn new(shape: BudgetShape, size: u64, others: u64) -> Self {
        FakeHeap {
            shape,
            size,
            others: others.into(),
            usage: 0.into(),
            written: 0.into(),
            allocates: true,
        }
    }

    fn reading(&self) -> Vec<(u64, u64)> {
        let usage = self.usage.get();
        let budget = match self.shape {
            BudgetShape::Honest => self.size - self.others.get(),
            BudgetShape::Anv => {
                usage + (self.size - self.others.get() - self.written.get()) / 10 * 9
            }
        };
        vec![(budget, usage)]
    }

    fn alloc(&self, bytes: u64) {
        self.usage.set(self.usage.get() + bytes);
    }

    fn free(&self, bytes: u64) {
        self.usage.set(self.usage.get() - bytes);
        self.written.set(self.written.get().min(self.usage.get()));
    }

    /// [`budget_ceiling`] probed on this heap.
    fn ceiling(&self) -> Option<Vec<u64>> {
        budget_ceiling(
            0,
            || self.reading(),
            || {
                self.allocates.then(|| self.alloc(BUDGET_PROBE_BYTES))?;
                Some(BUDGET_PROBE_BYTES)
            },
            |bytes| self.free(bytes),
        )
    }

    /// The heap's free figure as `vram_info` reads it under `ceiling`.
    fn room(&self, ceiling: &Option<Vec<u64>>) -> u64 {
        let (budget, usage) = self.reading()[0];
        heap_free(budget, usage, self.size, ceiling.as_ref().map(|c| c[0]))
    }

    /// The free figure as it was read before any ceiling existed: budget less usage, at most
    /// the heap.
    fn unheld_room(&self) -> u64 {
        let (budget, usage) = self.reading()[0];
        budget.saturating_sub(usage).min(self.size)
    }
}

/// A driver whose free figure drops with this process's allocations gets no ceiling, so every
/// reading is what it was before the ceiling existed: after allocations, after their pages
/// are written, after other processes take memory and after they free it (where the room
/// grows again).
#[test]
fn an_honest_budget_reading_is_used_as_it_is() {
    const GIB: u64 = 1 << 30;
    let heap = FakeHeap::new(BudgetShape::Honest, 24 * GIB, 2 * GIB);
    let ceiling = heap.ceiling();
    assert_eq!(ceiling, None, "an honest reading gets no ceiling");
    let same = |when: &str| {
        assert_eq!(heap.room(&ceiling), heap.unheld_room(), "{when}");
    };
    same("at open");
    assert_eq!(heap.room(&ceiling), 22 * GIB);
    heap.alloc(5 * GIB);
    same("after an allocation");
    assert_eq!(heap.room(&ceiling), 17 * GIB);
    heap.written.set(5 * GIB);
    same("once it is written");
    heap.others.set(6 * GIB);
    same("after another process took memory");
    heap.others.set(GIB);
    same("after other processes freed memory");
    assert_eq!(heap.room(&ceiling), 18 * GIB, "the room grows back");
    heap.free(5 * GIB);
    same("after the free");
}

/// A driver shaped like ANV gets the budget read at open as its ceiling, and the free figure
/// drops by what the process allocates from the moment it allocates — where the reading alone
/// does not move until the pages are written. Once they are and the host takes more, the live
/// figure, now the lower, is what counts; a free gives the room back as soon as the usage
/// drops; and memory the host frees later never raises the room above the budget at open.
#[test]
fn a_budget_that_grows_with_the_usage_is_held_at_open() {
    const GIB: u64 = 1 << 30;
    let heap = FakeHeap::new(BudgetShape::Anv, 16 * GIB, 6 * GIB);
    let ceiling = heap.ceiling();
    assert_eq!(
        ceiling,
        Some(vec![9 * GIB]),
        "nine tenths of the 10 GiB available"
    );
    let open = heap.room(&ceiling);
    assert_eq!(open, 9 * GIB);
    heap.alloc(2 * GIB);
    assert_eq!(
        heap.unheld_room(),
        open,
        "the reading alone does not see an unwritten allocation"
    );
    assert_eq!(heap.room(&ceiling), open - 2 * GIB, "held, it does");
    heap.alloc(8 * GIB);
    assert_eq!(heap.room(&ceiling), 0, "no room past the budget at open");
    assert_eq!(
        heap.unheld_room(),
        open,
        "where the reading alone has it all"
    );
    heap.free(8 * GIB);
    heap.written.set(2 * GIB);
    heap.others.set(9 * GIB);
    let live = heap.unheld_room();
    assert!(
        live < open - 2 * GIB,
        "the written pages and the host's own use lower the live figure"
    );
    assert_eq!(heap.room(&ceiling), live, "the lower of the two counts");
    heap.others.set(6 * GIB);
    heap.free(2 * GIB);
    assert_eq!(heap.room(&ceiling), open, "a free gives the room back");
    heap.others.set(2 * GIB);
    assert_eq!(
        heap.room(&ceiling),
        open,
        "memory the host frees later does not raise the room past the budget at open"
    );
    assert!(heap.unheld_room() > open);
}

/// A device that refuses the probe's allocation cannot say whether its reading counts
/// allocations. ANV does not back unwritten pages, so a refusal points at an honest driver on
/// a full device: the reading is used as it is, with no ceiling.
#[test]
fn a_refused_probe_sets_no_ceiling() {
    const GIB: u64 = 1 << 30;
    for shape in [BudgetShape::Honest, BudgetShape::Anv] {
        let mut heap = FakeHeap::new(shape, 24 * GIB, 2 * GIB);
        heap.allocates = false;
        assert_eq!(heap.ceiling(), None);
        assert_eq!(heap.usage.get(), 0, "nothing left allocated");
    }
}

/// With less free than the probe can show a drop against ([`BUDGET_PROBE_MIN_FREE`]), the free
/// figure stops at zero, so an honest driver would show a drop under the threshold: the probe
/// does not measure, allocates nothing, and sets no ceiling.
#[test]
fn too_little_free_to_probe_sets_no_ceiling() {
    const MIB: u64 = 1 << 20;
    let heap = FakeHeap::new(BudgetShape::Honest, 8192 * MIB, 8192 * MIB - 20 * MIB);
    assert!(heap.room(&None) < BUDGET_PROBE_THRESHOLD);
    assert_eq!(heap.ceiling(), None);
    assert_eq!(heap.usage.get(), 0, "nothing left allocated");
}

/// [`budget_ceiling`] on an ANV-shaped heap whose free figure is `free` and never moves with
/// an allocation, with how many allocations the probe made.
fn anv_ceiling_at(free: u64) -> (Option<Vec<u64>>, u64) {
    let usage = std::cell::Cell::new(0u64);
    let allocations = std::cell::Cell::new(0u64);
    let ceiling = budget_ceiling(
        0,
        || vec![(usage.get() + free, usage.get())],
        || {
            allocations.set(allocations.get() + 1);
            usage.set(usage.get() + BUDGET_PROBE_BYTES);
            Some(())
        },
        |()| usage.set(usage.get() - BUDGET_PROBE_BYTES),
    );
    (ceiling, allocations.get())
}

/// The skip's boundary, on a driver whose free figure never drops (so only the skip can say
/// `None`): one byte under [`BUDGET_PROBE_MIN_FREE`] the probe allocates nothing and sets no
/// ceiling; at exactly it the probe runs and sets the ceiling.
#[test]
fn the_probe_skip_starts_below_its_minimum_free() {
    assert_eq!(anv_ceiling_at(BUDGET_PROBE_MIN_FREE - 1), (None, 0));
    assert_eq!(
        anv_ceiling_at(BUDGET_PROBE_MIN_FREE),
        (
            Some(vec![BUDGET_PROBE_MIN_FREE]),
            BUDGET_PROBE_ROUNDS as u64
        )
    );
}

/// Only the heap the probe allocates into is measured. A discrete card with its device-local
/// heap nearly full beside a free host heap: the sum of the two has room for the probe, but
/// the probe's heap does not, so an honest driver's drop would stop at the little left there.
/// No measurement, no ceiling.
#[test]
fn a_full_probe_heap_beside_a_free_one_sets_no_ceiling() {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let vram_usage = std::cell::Cell::new(0u64);
    // Honest: the device-local heap's budget is fixed at 10 MiB above what the process held.
    let read = || vec![(10 * MIB, vram_usage.get()), (16 * GIB, 0)];
    let ceiling = budget_ceiling(
        0,
        read,
        || {
            vram_usage.set(vram_usage.get() + BUDGET_PROBE_BYTES);
            Some(())
        },
        |()| vram_usage.set(vram_usage.get() - BUDGET_PROBE_BYTES),
    );
    assert_eq!(ceiling, None);
    assert_eq!(vram_usage.get(), 0);
}

/// The probe leaves nothing allocated, and a drop of exactly [`BUDGET_PROBE_THRESHOLD`] still
/// counts as tracking.
#[test]
fn the_budget_probe_frees_what_it_takes() {
    const GIB: u64 = 1 << 30;
    let heap = FakeHeap::new(BudgetShape::Anv, 16 * GIB, 6 * GIB);
    heap.ceiling();
    assert_eq!(heap.usage.get(), 0);
    let half = std::cell::Cell::new(0u64);
    let ceiling = budget_ceiling(
        0,
        || vec![(10 * GIB, half.get())],
        || {
            half.set(BUDGET_PROBE_THRESHOLD);
            Some(())
        },
        |()| half.set(0),
    );
    assert_eq!(ceiling, None);
}

/// The budget probe runs on Mesa ANV with unified memory only: not on another driver, not
/// without unified memory, and not where the driver id was never reported.
#[test]
fn the_budget_probe_runs_on_anv_with_unified_memory_only() {
    let probe = |driver_id, driver_id_reported| crate::caps::DeviceProbe {
        driver_id,
        driver_id_reported,
        ..Default::default()
    };
    let anv = probe(vk::DriverId::INTEL_OPEN_SOURCE_MESA, true);
    assert!(budget_probe_applies(&anv, true));
    assert!(!budget_probe_applies(&anv, false));
    assert!(!budget_probe_applies(
        &probe(vk::DriverId::INTEL_OPEN_SOURCE_MESA, false),
        true
    ));
    for other in [
        vk::DriverId::AMD_PROPRIETARY,
        vk::DriverId::MESA_RADV,
        vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
        vk::DriverId::NVIDIA_PROPRIETARY,
    ] {
        assert!(!budget_probe_applies(&probe(other, true), true));
    }
}

/// Which ceiling a device gets follows `memory.wddm_budget_pct`: the WDDM cap on a Windows
/// discrete device with a memory budget (every driver), none at 100, none off Windows, on
/// unified memory or without a budget; the ANV probe still comes first. At 90 a 24 GiB heap
/// is capped at 90% and a host heap is left alone.
#[test]
fn the_wddm_ceiling_follows_memory_wddm_budget_pct() {
    let probe = |driver_id| crate::caps::DeviceProbe {
        driver_id,
        driver_id_reported: true,
        ..Default::default()
    };
    let amd = probe(vk::DriverId::AMD_PROPRIETARY);
    let anv = probe(vk::DriverId::INTEL_OPEN_SOURCE_MESA);
    for driver in [
        vk::DriverId::AMD_PROPRIETARY,
        vk::DriverId::NVIDIA_PROPRIETARY,
        vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
    ] {
        assert_eq!(
            ceiling_kind(true, &probe(driver), false, true, 85),
            CeilingKind::Wddm(85),
            "{driver:?}"
        );
    }
    assert_eq!(
        ceiling_kind(true, &amd, false, true, 90),
        CeilingKind::Wddm(90)
    );
    assert_eq!(
        ceiling_kind(true, &amd, false, true, 100),
        CeilingKind::None
    );
    assert_eq!(
        ceiling_kind(false, &amd, false, true, 85),
        CeilingKind::None
    );
    assert_eq!(ceiling_kind(true, &amd, true, true, 85), CeilingKind::None);
    assert_eq!(
        ceiling_kind(true, &amd, false, false, 85),
        CeilingKind::None
    );
    assert_eq!(
        ceiling_kind(false, &anv, true, true, 85),
        CeilingKind::AnvProbe
    );
    assert_eq!(
        ceiling_kind(true, &anv, true, true, 100),
        CeilingKind::AnvProbe
    );

    let vram_24g: u64 = 24 << 30;
    let host_64g: u64 = 64 << 30;
    assert_eq!(
        wddm_discrete_heap_ceilings(&[(host_64g, false), (vram_24g, true)], 90),
        vec![u64::MAX, (vram_24g as u128 * 90 / 100) as u64]
    );
    // A size that `size * pct` does not divide by 100 truncates: 1_000_000_007 * 90 / 100 is
    // 900_000_006.3.
    assert_eq!(
        wddm_discrete_heap_ceilings(&[(1_000_000_007, true)], 90),
        vec![900_000_006]
    );
}
