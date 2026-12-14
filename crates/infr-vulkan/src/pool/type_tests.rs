//! The memory type every `Location`, `memoryTypeBits` mask and `memory.staging_ring` value gets,
//! pinned against the table below.
//!
//! The table is what gpu-allocator 0.28's choice gave, taken before the pool moved to heapr
//! (`PoolLedger::type_for`, the mirror of `Allocator::allocate`'s `find_memorytype_index` that the
//! device tests held against gpu-allocator's own placements, and `system_ring_type`), on synthetic
//! memory properties. A request is the first type its mask allows that has the flags its location
//! prefers, else the first with the flags it requires; `-1` is no type. Each row is indexed by the
//! mask, `0` to every combination of the layout's types.

use ash::vk;
use heapr_vulkan::{memory_type_for, Location};

use crate::tuning::StagingRing;
use crate::{resolve_ring_placement, system_ring_type, RingPlacement};

const DL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
const HV: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_VISIBLE;
const HC: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_COHERENT;
const CA: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_CACHED;

/// A layout: its types' flags and whether the heap each is in is device-local (every type has a
/// heap of its own).
type Layout = Vec<(vk::MemoryPropertyFlags, bool)>;

fn layouts() -> Vec<(&'static str, Layout)> {
    vec![
        (
            "rebar",
            vec![
                (DL, true),
                (HV | HC, false),
                (DL | HV | HC, true),
                (HV | HC | CA, false),
            ],
        ),
        (
            "mx550",
            vec![
                (DL, true),
                (HV | HC, false),
                (HV | HC | CA, false),
                (DL | HV | HC, true),
            ],
        ),
        (
            "uma",
            vec![
                (DL, true),
                (DL | HV | HC, true),
                (DL | HV | HC | CA, true),
                (HV | HC, false),
                (HV | HC | CA, false),
            ],
        ),
        (
            "no-bar-uncached",
            vec![(DL, true), (HV | HC, false), (HV, false)],
        ),
        ("device-only", vec![(DL, true)]),
        (
            "non-coherent-host",
            vec![(DL, true), (HV, false), (HV | CA, false)],
        ),
    ]
}

fn props(types: &Layout) -> vk::PhysicalDeviceMemoryProperties {
    let mut p = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: types.len() as u32,
        memory_heap_count: types.len() as u32,
        ..Default::default()
    };
    for (i, &(flags, device_local)) in types.iter().enumerate() {
        p.memory_types[i].property_flags = flags;
        p.memory_types[i].heap_index = i as u32;
        p.memory_heaps[i].size = 1 << 30;
        if device_local {
            p.memory_heaps[i].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        }
    }
    p
}

/// Per layout: the rows for `GpuOnly`, `CpuToGpu`, `GpuToCpu` and `memory.staging_ring = system`.
type Today = (&'static str, [&'static [i8]; 4]);

const TODAY: &[Today] = &[
    (
        "rebar",
        [
            &[-1, 0, -1, 0, 2, 0, 2, 0, -1, 0, -1, 0, 2, 0, 2, 0],
            &[-1, -1, 1, 1, 2, 2, 2, 2, 3, 3, 1, 1, 2, 2, 2, 2],
            &[-1, -1, 1, 1, 2, 2, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3],
            &[-1, -1, 1, 1, -1, -1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1],
        ],
    ),
    (
        "mx550",
        [
            &[-1, 0, -1, 0, -1, 0, -1, 0, 3, 0, 3, 0, 3, 0, 3, 0],
            &[-1, -1, 1, 1, 2, 2, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3],
            &[-1, -1, 1, 1, 2, 2, 2, 2, 3, 3, 1, 1, 2, 2, 2, 2],
            &[-1, -1, 1, 1, 2, 2, 1, 1, -1, -1, 1, 1, 2, 2, 1, 1],
        ],
    ),
    (
        "uma",
        [
            &[
                -1, 0, 1, 0, 2, 0, 1, 0, -1, 0, 1, 0, 2, 0, 1, 0, -1, 0, 1, 0, 2, 0, 1, 0, -1, 0,
                1, 0, 2, 0, 1, 0,
            ],
            &[
                -1, -1, 1, 1, 2, 2, 1, 1, 3, 3, 1, 1, 2, 2, 1, 1, 4, 4, 1, 1, 2, 2, 1, 1, 3, 3, 1,
                1, 2, 2, 1, 1,
            ],
            &[
                -1, -1, 1, 1, 2, 2, 2, 2, 3, 3, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 2, 2, 2, 2, 4, 4, 4,
                4, 2, 2, 2, 2,
            ],
            &[
                -1, -1, -1, -1, -1, -1, -1, -1, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 3,
                3, 3, 3, 3, 3, 3, 3,
            ],
        ],
    ),
    (
        "no-bar-uncached",
        [
            &[-1, 0, -1, 0, -1, 0, -1, 0],
            &[-1, -1, 1, 1, -1, -1, 1, 1],
            &[-1, -1, 1, 1, -1, -1, 1, 1],
            &[-1, -1, 1, 1, -1, -1, 1, 1],
        ],
    ),
    ("device-only", [&[-1, 0], &[-1, -1], &[-1, -1], &[-1, -1]]),
    (
        "non-coherent-host",
        [
            &[-1, 0, -1, 0, -1, 0, -1, 0],
            &[-1, -1, -1, -1, -1, -1, -1, -1],
            &[-1, -1, -1, -1, -1, -1, -1, -1],
            &[-1, -1, -1, -1, -1, -1, -1, -1],
        ],
    ),
];

fn as_row(f: impl Fn(u32) -> Option<u32>, masks: u32) -> Vec<i8> {
    (0..masks).map(|m| f(m).map_or(-1, |t| t as i8)).collect()
}

/// Every location's choice, over every mask, is the one gpu-allocator made.
#[test]
fn a_location_gets_the_memory_type_gpu_allocator_gave_it() {
    let mut compared = 0;
    for (name, types) in layouts() {
        let p = props(&types);
        let masks = 1u32 << types.len();
        let (_, rows) = TODAY.iter().find(|(n, _)| *n == name).expect("a table row");
        for (i, loc) in [Location::GpuOnly, Location::CpuToGpu, Location::GpuToCpu]
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                as_row(|m| memory_type_for(&p, loc, m), masks),
                rows[i],
                "{name}: {loc:?}"
            );
            compared += masks;
        }
    }
    assert!(compared > 0, "the table was compared with nothing");
}

/// `memory.staging_ring`: `bar` is the `CpuToGpu` choice, `system` is `system_ring_type`'s rule,
/// and `auto` (the default) is `bar`, unless the driver lowers the staging heap's budget and the
/// device has a system type.
#[test]
fn the_staging_ring_gets_the_memory_type_its_setting_gave_it() {
    let mut compared = 0;
    for (name, types) in layouts() {
        let p = props(&types);
        let masks = 1u32 << types.len();
        let (_, rows) = TODAY.iter().find(|(n, _)| *n == name).expect("a table row");
        let ring_type = |setting, lowers_budget, m| {
            let has_system = system_ring_type(&p, masks - 1).is_some();
            match resolve_ring_placement(
                setting,
                setting == StagingRing::Auto && lowers_budget,
                setting == StagingRing::Auto && has_system,
            ) {
                RingPlacement::Bar => memory_type_for(&p, Location::CpuToGpu, m),
                RingPlacement::System => system_ring_type(&p, m),
            }
        };
        let row = |setting, lowers| as_row(|m| ring_type(setting, lowers, m), masks);
        assert_eq!(row(StagingRing::Bar, false), rows[1], "{name}: bar");
        assert_eq!(
            row(StagingRing::Bar, true),
            rows[1],
            "{name}: bar, lowering"
        );
        assert_eq!(row(StagingRing::System, false), rows[3], "{name}: system");
        assert_eq!(row(StagingRing::Auto, false), rows[1], "{name}: auto");
        let has_system = system_ring_type(&p, masks - 1).is_some();
        let lowered = if has_system { rows[3] } else { rows[1] };
        assert_eq!(
            row(StagingRing::Auto, true),
            lowered,
            "{name}: auto, lowering"
        );
        compared += masks;
    }
    assert!(compared > 0, "the table was compared with nothing");
}
