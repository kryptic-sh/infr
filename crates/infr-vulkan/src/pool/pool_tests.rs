use heapr::{Heap, HeapBackend, Request};
use heapr_vulkan::VkErr;

use super::*;

const MIB: u64 = 1 << 20;

/// A device whose every Vulkan call panics: a test that builds a [`Pool`] on it proves that
/// what it does asks the driver for nothing.
fn stub_device() -> ash::Device {
    // SAFETY: every function pointer the loader asks for is null, so `ash` fills each with
    // a function that panics on a call, and a null device handle is never dereferenced by
    // anything but those.
    unsafe { ash::Device::load_with(|_| std::ptr::null(), vk::Device::null()) }
}

const DL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
const HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
);
const REBAR: vk::MemoryPropertyFlags =
    vk::MemoryPropertyFlags::from_raw(DL.as_raw() | HOST.as_raw());
const ALL: u32 = 0b111;

/// A discrete card's types as RADV lists them: plain VRAM (type 0, heap 0), host memory
/// (type 1, heap 1), and the host-visible window of VRAM (type 2, heap 2), with the heaps'
/// sizes in MiB.
fn discrete(vram: u64, host: u64, window: u64) -> vk::PhysicalDeviceMemoryProperties {
    let mut p = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: 3,
        memory_heap_count: 3,
        ..Default::default()
    };
    for (i, (flags, mib)) in [(DL, vram), (HOST, host), (REBAR, window)]
        .into_iter()
        .enumerate()
    {
        p.memory_types[i].property_flags = flags;
        p.memory_types[i].heap_index = i as u32;
        p.memory_heaps[i].size = mib * MIB;
    }
    p.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    p.memory_heaps[2].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    p
}

fn req(size: u64, bits: u32) -> vk::MemoryRequirements {
    vk::MemoryRequirements {
        size,
        alignment: 256,
        memory_type_bits: bits,
    }
}

/// A pool on [`stub_device`]. Only a request the pool refuses before it makes a block is
/// allocated from it.
fn stub_pool(props: vk::PhysicalDeviceMemoryProperties, max_allocation_size: u64) -> Pool {
    // SAFETY: the contract's device is the stub, which has no memory: no block is made, so
    // nothing is freed, unmapped or in use by a GPU, and no call reaches it (one would panic).
    // The props are the layout the test describes, which is the one it asks about.
    unsafe {
        Pool::new(
            stub_device(),
            props,
            max_allocation_size,
            BlockSizing::default(),
            false,
        )
    }
}

/// What a pool asks its guard for a request, and what the pool then does, on a stub device:
/// the commitment the guard saw, per attempt. A guard that refuses (`accept` false) stops the
/// request before a block is made; one that accepts lets the pool go on to the checks that come
/// before the driver, so only a request they refuse may be asked with it.
fn guard_sees(
    pool: &Pool,
    location: Location,
    r: vk::MemoryRequirements,
    live: bool,
    accept: bool,
) -> (Vec<Commit>, std::result::Result<Allocation, Failed>) {
    let seen = Cell::new(Vec::new());
    let out = pool.allocate(r, location, None, live, |commit| {
        let mut all = seen.take();
        all.push(commit);
        seen.set(all);
        if accept {
            Ok(())
        } else {
            Err(be("refused by the test"))
        }
    });
    (seen.take(), out)
}

/// The guard is charged what the heap plans: nothing inside an open block, the whole block a
/// request opens, whatever the request's size, the request's own size for a block of its own,
/// and its size whatever the plan on a device without a live budget.
#[test]
fn the_guard_is_charged_what_the_heap_plans_to_commit() {
    let new = |block_size, request| heapr::Commit::NewBlock {
        block_size,
        request,
    };
    assert_eq!(
        charged(&heapr::Commit::InOpenBlock, MIB, true),
        Commit::InOpenBlock
    );
    assert_eq!(
        charged(&new(MAX_DEVICE_BLOCK, MIB), MIB, true),
        Commit::NewBlock {
            block: MAX_DEVICE_BLOCK,
            request: MIB
        }
    );
    assert_eq!(
        charged(&heapr::Commit::Personal(5 * MIB), 5 * MIB, true),
        Commit::Own(5 * MIB)
    );
    assert_eq!(
        charged(&heapr::Commit::Own(MIB), MIB, true),
        Commit::Own(MIB)
    );
    assert_eq!(
        charged(&heapr::Commit::Own(DEDICATED_MIN), DEDICATED_MIN, true),
        Commit::Own(DEDICATED_MIN),
        "a dedicated request of DEDICATED_MIN is charged its size"
    );
    assert_eq!(
        charged(&new(MAX_DEVICE_BLOCK, DEDICATED_MIN), DEDICATED_MIN, true),
        Commit::NewBlock {
            block: MAX_DEVICE_BLOCK,
            request: DEDICATED_MIN
        },
        "a pooled request of DEDICATED_MIN (an activation memory.act_pool_max_mib pools) is \
         charged the block it opens"
    );
    // One byte under it is not dedicated (`make_buf_ex` keeps it in the pool): when it opens a
    // block of that class, the guard is charged the block, not the request.
    assert_eq!(
        charged(
            &new(DEDICATED_MIN, DEDICATED_MIN - 1),
            DEDICATED_MIN - 1,
            true
        ),
        Commit::NewBlock {
            block: DEDICATED_MIN,
            request: DEDICATED_MIN - 1
        },
        "a request one under DEDICATED_MIN is charged the block it opens"
    );
    assert_eq!(
        charged(&heapr::Commit::InOpenBlock, MIB, false),
        Commit::Own(MIB),
        "without a live budget every request is charged its size"
    );
}

/// Which buffers get a dedicated block: an activation from `memory.act_pool_max_mib`, by
/// default `DEDICATED_MIN`, so a 48 MiB activation is dedicated at the default and pooled with
/// the setting at 64; a buffer that asks for one (KV cache, weight and arena blocks) at any
/// size; and every other buffer from `DEDICATED_MIN`, whatever the setting.
#[test]
fn an_activation_is_dedicated_from_act_pool_max_mib_and_nothing_else_is() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    let request = 48 * MIB;
    let default = fixture_tuning("unknown");
    assert_eq!(u64::from(default.act_pool_max_mib) << 20, DEDICATED_MIN);
    assert!(dedicates(PoolUse::Activations, request, &default));
    assert!(dedicates(PoolUse::Activations, DEDICATED_MIN, &default));
    assert!(!dedicates(
        PoolUse::Activations,
        DEDICATED_MIN - 1,
        &default
    ));
    let raised = fixture_tuning_env("unknown", &[("INFR_TUNE", "memory.act_pool_max_mib=64")]);
    assert_eq!(raised.act_pool_max_mib, 64, "the setting resolved");
    assert!(
        !dedicates(PoolUse::Activations, request, &raised),
        "a 48 MiB activation is pooled below 64 MiB"
    );
    assert!(!dedicates(PoolUse::Activations, 64 * MIB - 1, &raised));
    assert!(dedicates(PoolUse::Activations, 64 * MIB, &raised));
    let lowered = fixture_tuning_env("unknown", &[("INFR_TUNE", "memory.act_pool_max_mib=16")]);
    assert_eq!(lowered.act_pool_max_mib, 16, "the lowered setting resolved");
    assert!(
        dedicates(PoolUse::Activations, 16 * MIB, &lowered),
        "a 16 MiB activation dedicates when act_pool_max_mib = 16"
    );
    assert!(!dedicates(PoolUse::Activations, 16 * MIB - 1, &lowered));
    assert!(
        !dedicates(PoolUse::Other, 16 * MIB, &lowered),
        "a 16 MiB non-activation stays pooled when act_pool_max_mib = 16"
    );
    let props = discrete(8192, 8192, 256);
    let lowered_policy =
        BlockPolicy::new(&props, u64::MAX, BlockSizing::from_tuning(&lowered, true));
    let vk_policy = block_policy(&props, u64::MAX);
    for ty in 0..4 {
        for open in 0..5 {
            for req_size in [DEDICATED_MIN, 48 * MIB, 300 * MIB] {
                assert_eq!(
                    lowered_policy.block_size(ty, open, req_size),
                    vk_policy.block_size(ty, open, req_size),
                    "act_pool_max_mib < 32 leaves BlockPolicy matching VkPolicy for >= DEDICATED_MIN: ty={ty} open={open} req={req_size}"
                );
            }
        }
    }
    for tuning in [&default, &raised, &lowered] {
        assert!(
            dedicates(PoolUse::Dedicated, request, tuning),
            "a KV, weight or arena buffer stays dedicated"
        );
        assert!(dedicates(PoolUse::Dedicated, 1, tuning));
        assert!(
            dedicates(PoolUse::Other, request, tuning),
            "a staging or readback buffer is dedicated from DEDICATED_MIN"
        );
        assert!(!dedicates(PoolUse::Other, DEDICATED_MIN - 1, tuning));
    }
}

/// A 48 MiB activation that `memory.act_pool_max_mib` = 64 pools, and one of exactly
/// `DEDICATED_MIN`, opens a shared block of at least its size, not a personal one, at the
/// default schedule (whose first block is 4 MiB) and under a maximum below the request; the
/// guard is charged that block, as for any shared request; and once freed the block stays
/// open, so the next one lands in it and commits nothing. A request below `DEDICATED_MIN`
/// bigger than the next block is still personal.
#[test]
fn a_pooled_large_activation_opens_a_shared_block_and_is_charged_it() {
    use crate::tuning::tests::fixture_tuning_env;
    let props = discrete(8192, 8192, 256);
    for (tune, request) in [
        "memory.act_pool_max_mib=64",
        "memory.act_pool_max_mib=64,memory.block_max_mib=16",
    ]
    .into_iter()
    .flat_map(|tune| [(tune, DEDICATED_MIN), (tune, 48 * MIB)])
    {
        let tuning = fixture_tuning_env("unknown", &[("INFR_TUNE", tune)]);
        let tune = format!("{tune}, {} MiB", request / MIB);
        assert!(!dedicates(PoolUse::Activations, request, &tuning), "{tune}");
        let mut h = Heap::new(
            MockBackend,
            BlockPolicy::new(&props, u64::MAX, BlockSizing::from_tuning(&tuning, true)),
        );
        let shared = Request::<MockBackend>::shared(0, request, 256);
        let plan = h.plan(&shared).unwrap();
        let heapr::Commit::NewBlock { block_size, .. } = plan else {
            panic!("{tune}: a pooled activation is not a new shared block: {plan:?}");
        };
        assert!(block_size >= request, "{tune}: {block_size}");
        assert_eq!(
            charged(&plan, request, true),
            Commit::NewBlock {
                block: block_size,
                request
            },
            "{tune}: charged the block it opens"
        );
        let first = h.alloc(&shared, |_| Ok::<(), ()>(())).unwrap();
        assert_eq!(first.kind(), AllocationKind::Shared, "{tune}");
        h.free(first);
        assert_eq!(
            h.type_stats(0).shared_blocks,
            1,
            "{tune}: the block stays open"
        );
        let plan = h.plan(&shared).unwrap();
        assert_eq!(plan, heapr::Commit::InOpenBlock, "{tune}");
        assert_eq!(charged(&plan, request, true), Commit::InOpenBlock, "{tune}");
    }
    let h = Heap::new(
        MockBackend,
        BlockPolicy::new(&props, u64::MAX, BlockSizing::default()),
    );
    assert_eq!(
        h.plan(&Request::<MockBackend>::shared(0, DEDICATED_MIN - 1, 256)),
        Ok(heapr::Commit::Personal(DEDICATED_MIN - 1)),
        "below DEDICATED_MIN a request bigger than the next block is personal, as before"
    );
    assert_eq!(
        h.plan(&Request::<MockBackend>::shared(0, DEDICATED_MIN, 256)),
        Ok(heapr::Commit::Personal(DEDICATED_MIN)),
        "at the default act_pool_max_bytes == DEDICATED_MIN, a >= DEDICATED_MIN request \
         bigger than the next block is personal, matching VkPolicy"
    );
    assert_eq!(
        h.plan(&Request::<MockBackend>::shared(0, 64 * MIB + 256, 256)),
        Ok(heapr::Commit::Personal(64 * MIB + 256)),
        "at the default, a 64 MiB + 256 B pooled request gets a personal block, not a kept \
         shared block"
    );
}

/// The guard's own thresholds: nothing inside an open block is checked, nor a commitment below
/// `VRAM_GUARD_MIN_ALLOC`, but a block a small request opens is, whatever the request's size,
/// unless the block is the request's own size (a small one is then let through too).
#[test]
fn the_guard_checks_a_block_a_small_request_opens() {
    assert_eq!(Commit::InOpenBlock.checked(), None);
    assert_eq!(Commit::Own(VRAM_GUARD_MIN_ALLOC - 1).checked(), None);
    assert_eq!(
        Commit::Own(VRAM_GUARD_MIN_ALLOC).checked(),
        Some(VRAM_GUARD_MIN_ALLOC)
    );
    let opens = Commit::NewBlock {
        block: MIN_DEVICE_BLOCK,
        request: VRAM_GUARD_MIN_ALLOC - 1,
    };
    assert_eq!(opens.checked(), Some(MIN_DEVICE_BLOCK));
    let fitted = Commit::NewBlock {
        block: VRAM_GUARD_MIN_ALLOC - 1,
        request: VRAM_GUARD_MIN_ALLOC - 1,
    };
    assert_eq!(
        fitted.checked(),
        None,
        "a right-sized block below the minimum"
    );
}

/// The guard's decision (`admits`, which `VulkanBackend::check_vram_commit` makes) sees what
/// is committed: inside an open block a request is admitted with less room left than its size
/// (even with none) and without reading the budget; a request that opens a block is admitted
/// only when the whole block fits, so with room between the request and the block it is
/// refused. The device tests `a_pooled_buffer_in_an_open_block_is_admitted_below_its_size` and
/// `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` drive the same decision
/// through `make_buf_ex`, the second with the pool's re-plan on a refusal
/// ([`allocate_fitted`]) on top of it.
#[test]
fn a_commit_is_admitted_by_what_it_opens() {
    let budget = 8 * MAX_DEVICE_BLOCK;
    let request = 2 * MIB;
    let admitted = |c: Commit, room: u64| admits(c, || (budget - room, budget));
    let unread = || -> (u64, u64) { panic!("an unchecked commitment read the budget") };
    assert!(admits(Commit::InOpenBlock, unread));
    assert!(admits(Commit::Own(VRAM_GUARD_MIN_ALLOC - 1), unread));
    assert!(admitted(Commit::InOpenBlock, request - 1));
    assert!(admitted(Commit::InOpenBlock, 0));
    let new = Commit::NewBlock {
        block: MAX_DEVICE_BLOCK,
        request,
    };
    assert!(admitted(new, MAX_DEVICE_BLOCK));
    assert!(!admitted(new, MAX_DEVICE_BLOCK - 1));
    assert!(
        !admitted(new, request),
        "room for the request but not its block"
    );
    assert!(admitted(Commit::Own(DEDICATED_MIN), DEDICATED_MIN));
    assert!(!admitted(Commit::Own(DEDICATED_MIN), DEDICATED_MIN - 1));
    assert!(!fits_budget(u64::MAX, 1, budget), "saturates, never wraps");
}

/// The first block a type opens is the schedule's minimum and the guard is told the whole
/// block, and after refusing it a block the request's size ([`allocate_fitted`]): a fresh pool
/// on a stub device refuses at the guard, so no block is made.
#[test]
fn a_request_that_opens_a_block_asks_the_guard_for_the_block() {
    let pool = stub_pool(discrete(8192, 8192, 256), u64::MAX);
    let (seen, out) = guard_sees(&pool, Location::GpuOnly, req(MIB, ALL), true, false);
    assert_eq!(
        seen,
        [
            Commit::NewBlock {
                block: MIN_DEVICE_BLOCK,
                request: MIB
            },
            Commit::NewBlock {
                block: MIB,
                request: MIB
            }
        ],
        "the block the schedule opens, refused, then a block the request's size"
    );
    let failed = out.expect_err("the test's guard refuses");
    assert!(failed.retry, "a refusal is worth a retry after a release");
    assert!(failed.error.to_string().contains("refused by the test"));
    // A request larger than the block it would open gets one of its own, charged its size.
    let (seen, _) = guard_sees(
        &pool,
        Location::GpuOnly,
        req(MIN_DEVICE_BLOCK + 1, ALL),
        true,
        false,
    );
    assert_eq!(seen, [Commit::Own(MIN_DEVICE_BLOCK + 1)]);
    // A host-visible type's block is the host schedule's.
    let (seen, _) = guard_sees(&pool, Location::GpuToCpu, req(MIB, ALL), true, false);
    assert_eq!(
        seen,
        [
            Commit::NewBlock {
                block: MIN_HOST_BLOCK,
                request: MIB
            },
            Commit::NewBlock {
                block: MIB,
                request: MIB
            }
        ]
    );
}

/// A refusal by the guard leaves no block, however the request is placed: a stub device makes
/// none (its every driver call panics), so a refusal that went on to make one would panic, and
/// the count the KV check reads, the heap's stats and its types are as they were.
#[test]
fn a_refused_request_leaves_the_heap_as_it_was() {
    let pool = stub_pool(discrete(8192, 8192, 256), u64::MAX);
    let books = || {
        pool.inspect(|heap| {
            (
                heap.stats(),
                heap.types()
                    .map(|ty| heap.type_stats(ty))
                    .collect::<Vec<_>>(),
            )
        })
    };
    let before = (books(), pool.blocks());
    assert_eq!(before.1, 0, "a fresh pool holds no block");
    // A request that opens a block is asked about it and then about a block its own size; one
    // that gets a block of its own is asked once.
    for (location, size, asked) in [
        (Location::GpuOnly, MIB, 2),
        (Location::GpuOnly, MIN_DEVICE_BLOCK + 1, 1),
        (Location::CpuToGpu, MIB, 2),
        (Location::GpuToCpu, MIB, 2),
    ] {
        let (seen, out) = guard_sees(&pool, location, req(size, ALL), true, false);
        assert_eq!(seen.len(), asked, "{location:?} {size} B: {seen:?}");
        assert!(out.is_err(), "{location:?} {size} B: refused");
        assert_eq!(
            (books(), pool.blocks()),
            before,
            "{location:?} {size} B: a refusal changed the heap"
        );
    }
}

/// The shared-block cap: a block is never above `maxMemoryAllocationSize`, so a request above
/// it is a block of its own, while a dedicated block is its buffer's size, uncapped.
#[test]
fn a_shared_block_is_capped_at_the_allocation_limit_and_a_dedicated_one_is_not() {
    let cap = 6 * MIB;
    let props = discrete(8192, 8192, 256);
    let heap = || {
        Heap::new(
            MockBackend,
            BlockPolicy::new(&props, cap, BlockSizing::default()),
        )
    };
    // Open blocks double 4, 8, ... MiB: the second block of a type would be 8 MiB, which the
    // cap holds to 6 MiB.
    let mut h = heap();
    let first = h
        .alloc(&Request::<MockBackend>::shared(0, 4 * MIB, 256), |_| {
            Ok::<(), ()>(())
        })
        .unwrap();
    assert_eq!(
        h.plan(&Request::<MockBackend>::shared(0, 6 * MIB, 256)),
        Ok(heapr::Commit::NewBlock {
            block_size: cap,
            request: 6 * MIB
        }),
        "a second block is capped"
    );
    assert_eq!(
        h.plan(&Request::<MockBackend>::shared(0, 6 * MIB + 1, 256)),
        Ok(heapr::Commit::Personal(6 * MIB + 1)),
        "a request above the cap is a block of its own, its own size"
    );
    assert_eq!(
        h.plan(&Request::<MockBackend>::dedicated(0, 100 * MIB, ())),
        Ok(heapr::Commit::Own(100 * MIB)),
        "a dedicated block is not capped"
    );
    h.free(first);
}

/// The schedule: 4 MiB doubling to 256 MiB for a device-local type and to 64 MiB for a
/// host-visible one, as gpu-allocator was configured, whatever heap a type is in.
#[test]
fn the_block_schedule_is_infrs_gpu_allocator_schedule() {
    use heapr::Policy;
    let policy = BlockPolicy::new(
        &discrete(8192, 8192, 8192),
        u64::MAX,
        BlockSizing::default(),
    );
    let mib = |ty| -> Vec<u64> { (0..10).map(|n| policy.block_size(ty, n, 1) / MIB).collect() };
    assert_eq!(mib(0), [4, 8, 16, 32, 64, 128, 256, 256, 256, 256]);
    assert_eq!(mib(1), [4, 8, 16, 32, 64, 64, 64, 64, 64, 64]);
    assert_eq!(
        mib(2),
        mib(1),
        "a host-visible device-local type is a host type"
    );
}

/// A type keeps its last emptied block and no other: after everything is freed, every type
/// that was used still holds exactly one empty block.
#[test]
fn a_used_type_keeps_one_empty_block_and_no_more() {
    let props = discrete(8192, 8192, 256);
    let mut h = Heap::new(
        MockBackend,
        BlockPolicy::new(&props, u64::MAX, BlockSizing::default()),
    );
    let mut live = Vec::new();
    for ty in 0..3 {
        for _ in 0..12 {
            live.push(
                h.alloc(&Request::<MockBackend>::shared(ty, 3 * MIB, 256), |_| {
                    Ok::<(), ()>(())
                })
                .unwrap(),
            );
        }
    }
    assert!(h.type_stats(0).shared_blocks > 1, "the type grew");
    for a in live {
        h.free(a);
    }
    for ty in 0..3 {
        let s = h.type_stats(ty);
        assert_eq!((s.shared_blocks, s.empty_blocks), (1, 1), "type {ty}");
    }
    assert_eq!(h.stats().blocks, 3, "one per used type");
}

/// The pool's own policy at the resolved defaults is `heapr_vulkan`'s, on every device the
/// tuning fixtures describe: the same block size for every memory type, open count and
/// request (including `>= DEDICATED_MIN`, since `act_pool_max_bytes == DEDICATED_MIN` leaves
/// the pooled-large-activation range empty), and the same keep-or-destroy answer for every
/// emptied block, on a layout with room, one with a heap small enough to cap the blocks, and
/// under an allocation limit. A retention budget set on a device without a live memory budget
/// is the default too.
#[test]
fn the_default_block_policy_answers_as_vkpolicy() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env, fixtures};
    let layouts = [
        (discrete(8192, 8192, 256), u64::MAX),
        (discrete(3, 1024, 48), u64::MAX),
        (discrete(8192, 8192, 8192), 6 * MIB),
    ];
    let mut sizings: Vec<(String, BlockSizing)> = fixtures()
        .into_iter()
        .map(|(id, _)| {
            let sizing = BlockSizing::from_tuning(&fixture_tuning(&id), true);
            (id, sizing)
        })
        .collect();
    let unbudgeted = fixture_tuning_env("unknown", &[("INFR_TUNE", "memory.retain_mib=512")]);
    assert_eq!(unbudgeted.retain_mib, 512, "the setting resolved");
    sizings.push((
        "unknown, retain_mib=512, no live budget".into(),
        BlockSizing::from_tuning(&unbudgeted, false),
    ));
    assert!(sizings.len() > 2, "the fixtures were read");
    let mut asked = 0;
    for (id, sizing) in &sizings {
        for (props, max) in &layouts {
            let ours = BlockPolicy::new(props, *max, *sizing);
            let theirs = block_policy(props, *max);
            for ty in 0..4 {
                for open in 0..10 {
                    for request in [
                        1,
                        MIB,
                        5 * MIB,
                        DEDICATED_MIN - 1,
                        DEDICATED_MIN,
                        64 * MIB + 256,
                        300 * MIB,
                    ] {
                        assert_eq!(
                            ours.block_size(ty, open, request),
                            theirs.block_size(ty, open, request),
                            "{id}: block_size({ty}, {open}, {request})"
                        );
                        asked += 1;
                    }
                }
                for block in [4 * MIB, 256 * MIB] {
                    for open in [0, 1, 2, 5] {
                        for empty in [0, block, 64 * MIB, 2 * block, u64::MAX] {
                            assert_eq!(
                                ours.retain_empty(ty, block, open, empty),
                                theirs.retain_empty(ty, block, open, empty),
                                "{id}: retain_empty({ty}, {block}, {open}, {empty})"
                            );
                            asked += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(asked > 0);
}

/// The three tunables reach the policy: set away from their defaults through `INFR_TUNE`,
/// they move the schedule of a type that is not host-visible and set the retention budget,
/// while the host-visible types (host memory and the ReBAR window) keep their 4 to 64 MiB
/// schedule and only their last block.
#[test]
fn the_tuned_block_sizes_and_retention_reach_the_policy() {
    use crate::tuning::tests::fixture_tuning_env;
    let tuning = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "memory.block_min_mib=8,memory.block_max_mib=64,memory.retain_mib=96",
        )],
    );
    let sizing = BlockSizing::from_tuning(&tuning, true);
    assert_eq!(
        sizing,
        BlockSizing {
            device_min: 8 * MIB,
            device_max: 64 * MIB,
            retain_bytes: 96 * MIB,
            act_pool_max_bytes: DEDICATED_MIN,
        }
    );
    let policy = BlockPolicy::new(&discrete(8192, 8192, 8192), u64::MAX, sizing);
    let mib = |ty| -> Vec<u64> { (0..8).map(|n| policy.block_size(ty, n, 1) / MIB).collect() };
    assert_eq!(
        mib(0),
        [8, 16, 32, 64, 64, 64, 64, 64],
        "the tuned schedule"
    );
    for ty in [1, 2] {
        assert_eq!(
            mib(ty),
            [4, 8, 16, 32, 64, 64, 64, 64],
            "host-visible type {ty}"
        );
    }
    assert!(
        policy.retain_empty(0, 8 * MIB, 3, 96 * MIB),
        "within the budget"
    );
    assert!(!policy.retain_empty(0, 8 * MIB, 3, 96 * MIB + 1), "past it");
    for ty in [1, 2] {
        assert!(
            !policy.retain_empty(ty, 8 * MIB, 3, 8 * MIB),
            "type {ty} keeps none"
        );
        assert!(policy.retain_empty(ty, 8 * MIB, 1, 8 * MIB), "but its last");
    }
}

/// With a retention budget, a device-local type that is not host-visible keeps its emptied
/// blocks while their bytes fit the budget; host memory and the device-local host-visible
/// window (ReBAR) still keep only their last; and heapr's `trim` destroys every empty block
/// and leaves none for `empty_bytes_of` to count. At the default (no budget) the same frees
/// leave one block per type, which is what makes the test fail against keep-last-only.
#[test]
fn a_retention_budget_keeps_emptied_blocks_and_trim_destroys_them() {
    let props = discrete(8192, 8192, 256);
    let device_local = |ty: u32| {
        props.memory_types[ty as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    };
    let run = |retain_bytes: u64| {
        let sizing = BlockSizing {
            retain_bytes,
            ..BlockSizing::default()
        };
        let mut h = Heap::new(MockBackend, BlockPolicy::new(&props, u64::MAX, sizing));
        let mut live = Vec::new();
        for ty in [0, 1, 2] {
            for _ in 0..12 {
                live.push(
                    h.alloc(&Request::<MockBackend>::shared(ty, 3 * MIB, 256), |_| {
                        Ok::<(), ()>(())
                    })
                    .unwrap(),
                );
            }
        }
        // Blocks of 4, 8, 16 and 32 MiB in each type, 60 MiB of them.
        for ty in [0, 1, 2] {
            assert_eq!(h.type_stats(ty).shared_bytes, 60 * MIB, "type {ty}");
        }
        for a in live {
            h.free(a);
        }
        h
    };

    // Freed in the order they were made, the 4, 8 and 16 MiB blocks empty first and fit the
    // budget together (28 MiB); the 32 MiB block, emptied last, would take the type's empty
    // bytes to 60 MiB and is destroyed, though it is the last to empty.
    let budget = 32 * MIB;
    let mut h = run(budget);
    let kept = h.type_stats(0);
    assert_eq!(
        (kept.shared_blocks, kept.empty_blocks, kept.shared_bytes),
        (3, 3, 28 * MIB),
        "the device-local type kept what fits the budget"
    );
    for (ty, what) in [(1, "host memory"), (2, "the ReBAR window")] {
        let s = h.type_stats(ty);
        assert_eq!(
            (s.shared_blocks, s.empty_blocks, s.shared_bytes),
            (1, 1, 32 * MIB),
            "{what} keeps its last block only"
        );
    }
    assert_eq!(
        empty_bytes_of(&h, device_local),
        (28 + 32) * MIB,
        "the device-local types' empty blocks: type 0's kept ones and the window's last"
    );
    let all_empty: u64 = h.types().map(|ty| h.empty_bytes(ty)).sum();
    assert_eq!(h.trim(), all_empty, "trim frees every empty block");
    assert_eq!(h.stats().blocks, 0, "nothing is left after a trim");
    assert_eq!(empty_bytes_of(&h, device_local), 0);

    let h = run(0);
    for ty in [0, 1, 2] {
        let s = h.type_stats(ty);
        assert_eq!((s.shared_blocks, s.empty_blocks), (1, 1), "type {ty}");
    }
    assert_eq!(
        empty_bytes_of(&h, device_local),
        2 * 32 * MIB,
        "without a budget each device-local type keeps its last block, the 32 MiB one"
    );
}

/// The pool counts a block for every plan that makes one, shared, personal and dedicated, and
/// none for a range of an open block or a request that fails; an allocation that is tried
/// twice (a `CpuToGpu` fallback) counts the plan of the attempt that landed, once.
#[test]
fn the_opens_count_takes_every_block_made_and_a_fallback_once() {
    let props = discrete(8192, 8192, 256);
    let mut h = Heap::new(
        MockBackend,
        BlockPolicy::new(&props, u64::MAX, BlockSizing::default()),
    );
    let mut alloc = |req: Request<MockBackend>| {
        opening(|saw| {
            h.alloc(&req, |plan| {
                saw(plan);
                Ok::<(), ()>(())
            })
        })
    };
    let (first, opened) = alloc(Request::shared(0, MIB, 256));
    assert!(opened, "a new shared block");
    let (_, opened) = alloc(Request::shared(0, MIB, 256));
    assert!(!opened, "a range of the open block");
    // Past the 8 MiB block a type with one block open would open next.
    let (personal, opened) = alloc(Request::shared(0, 9 * MIB, 256));
    assert_eq!(personal.unwrap().kind(), AllocationKind::Personal);
    assert!(opened, "a personal block");
    let (dedicated, opened) = alloc(Request::dedicated(0, MIB, ()));
    assert_eq!(dedicated.unwrap().kind(), AllocationKind::Dedicated);
    assert!(opened, "a dedicated block");
    assert!(first.is_ok());

    // Two attempts, as `heapr_vulkan::allocate` makes for a `CpuToGpu` request whose first
    // type fails after its plan: only the one that landed is counted.
    let new_block = heapr::Commit::NewBlock {
        block_size: 4 * MIB,
        request: MIB,
    };
    let (out, opened) = opening(|saw| {
        saw(&new_block);
        saw(&heapr::Commit::InOpenBlock);
        Ok::<_, ()>(())
    });
    assert!(out.is_ok() && !opened, "the landed attempt opened nothing");
    let (_, opened) = opening(|saw| {
        saw(&heapr::Commit::InOpenBlock);
        saw(&heapr::Commit::Personal(MIB));
        Ok::<_, ()>(())
    });
    assert!(opened, "the landed attempt made a block, counted once");
    let (_, opened) = opening(|saw| {
        saw(&new_block);
        Err::<(), _>(())
    });
    assert!(!opened, "a failed allocation made nothing");
}

/// A block of its own is destroyed when its allocation is freed, and kept by no type.
#[test]
fn a_personal_or_dedicated_block_goes_when_its_allocation_does() {
    let props = discrete(8192, 8192, 256);
    let mut h = Heap::new(
        MockBackend,
        BlockPolicy::new(&props, u64::MAX, BlockSizing::default()),
    );
    let ok = |_: &heapr::Commit| Ok::<(), ()>(());
    let personal = h
        .alloc(&Request::<MockBackend>::shared(0, 5 * MIB, 256), ok)
        .unwrap();
    let dedicated = h
        .alloc(&Request::<MockBackend>::dedicated(0, MIB, ()), ok)
        .unwrap();
    assert_eq!(h.stats().blocks, 2);
    h.free(personal);
    h.free(dedicated);
    assert_eq!(h.stats().blocks, 0);
}

/// The heap, the commitments the guard saw and the outcome of [`fitted`].
type Fitted<B> = (
    Heap<B, BlockPolicy>,
    Vec<Commit>,
    std::result::Result<Allocation, HeapErr<<B as HeapBackend>::Err, Error>>,
);

/// What `allocate_fitted` does for one request on a heap of `backend`, behind a guard
/// that admits a block of at most `room` bytes: the commitments the guard saw, in order, and
/// the outcome. The schedule opens `schedule` for the type's first block.
fn fitted<B: HeapBackend<DedicatedTo = ()>>(
    backend: B,
    schedule: u64,
    room: u64,
    request: u64,
    live: bool,
) -> Fitted<B> {
    let sizing = BlockSizing {
        device_min: schedule,
        device_max: schedule,
        ..BlockSizing::default()
    };
    fitted_with(backend, sizing, room, request, live)
}

/// [`fitted`] at the block `sizing`.
fn fitted_with<B: HeapBackend<DedicatedTo = ()>>(
    backend: B,
    sizing: BlockSizing,
    room: u64,
    request: u64,
    live: bool,
) -> Fitted<B> {
    let mut heap = Heap::new(
        backend,
        BlockPolicy::new(&discrete(8192, 8192, 256), u64::MAX, sizing),
    );
    let mut asked = Vec::new();
    let out = allocate_fitted(
        &mut heap,
        request,
        live,
        &mut |_| {},
        |commit| {
            asked.push(commit);
            if commit.bytes() <= room {
                Ok(())
            } else {
                Err(be("refused by the test"))
            }
        },
        |heap, admit| heap.alloc(&Request::<B>::shared(0, request, 256), admit),
    );
    (heap, asked, out)
}

fn fit_flag<B: HeapBackend>(heap: &Heap<B, BlockPolicy>) -> bool {
    heap.policy().fit_request.load(Ordering::Relaxed)
}

/// Near the budget a block is sized to the request: the schedule opens 128 MiB, the guard
/// refuses it and admits 24 MiB, and the request lands in a 24 MiB shared block, asked about
/// the 128 MiB block first and then about the 24 MiB one.
#[test]
fn near_the_budget_a_block_is_sized_to_the_request() {
    let (heap, asked, out) = fitted(MockBackend, 128 * MIB, 64 * MIB, 24 * MIB, true);
    let alloc = out.expect("the right-sized block fits the room");
    assert_eq!(
        asked,
        [
            Commit::NewBlock {
                block: 128 * MIB,
                request: 24 * MIB
            },
            Commit::NewBlock {
                block: 24 * MIB,
                request: 24 * MIB
            },
        ]
    );
    assert_eq!(alloc.kind(), AllocationKind::Shared, "not a personal block");
    let stats = heap.type_stats(0);
    assert_eq!(
        (
            stats.shared_blocks,
            stats.shared_bytes,
            stats.personal_blocks
        ),
        (1, 24 * MIB, 0)
    );
    assert!(!fit_flag(&heap), "the flag is cleared after a success");
    // The block counts as open, and the flag no longer answers the request.
    assert_eq!(heap.open_blocks(0), 1);
    assert_eq!(
        heap.plan(&Request::<MockBackend>::shared(0, 30 * MIB, 256)),
        Ok(heapr::Commit::NewBlock {
            block_size: 128 * MIB,
            request: 30 * MIB
        })
    );
    // With room for the schedule's block there is no second attempt.
    let (_, asked, out) = fitted(MockBackend, 128 * MIB, 128 * MIB, 24 * MIB, true);
    assert!(out.is_ok());
    assert_eq!(asked.len(), 1, "{asked:?}");
}

/// A request that does not fit at all is refused after exactly one re-plan, whose refusal is
/// the one returned, and nothing is opened.
#[test]
fn a_request_that_does_not_fit_is_replanned_exactly_once() {
    let (heap, asked, out) = fitted(MockBackend, 128 * MIB, 16 * MIB, 24 * MIB, true);
    assert!(matches!(out, Err(HeapErr::Refused(_))), "{out:?}");
    assert_eq!(
        asked,
        [
            Commit::NewBlock {
                block: 128 * MIB,
                request: 24 * MIB
            },
            Commit::NewBlock {
                block: 24 * MIB,
                request: 24 * MIB
            },
        ],
        "the schedule's block, then the request's, and no more"
    );
    assert_eq!(heap.stats().blocks, 0, "nothing was opened");
    assert!(!fit_flag(&heap), "the flag is cleared after a refusal");
}

/// A refusal a smaller block cannot cure is returned at once: a block already the request's
/// size, a block of its own (personal or without a live budget, where the guard is charged the
/// request's size whatever the plan), and a request that is not refused at all.
#[test]
fn a_refusal_a_smaller_block_cannot_cure_is_not_replanned() {
    // The block the schedule opens is the request: nothing smaller to ask for.
    let (_, asked, out) = fitted(MockBackend, 24 * MIB, 16 * MIB, 24 * MIB, true);
    assert!(out.is_err());
    assert_eq!(asked.len(), 1, "{asked:?}");
    // Bigger than the schedule's block: a personal block, charged its size.
    let (_, asked, out) = fitted(MockBackend, 16 * MIB, 16 * MIB, 24 * MIB, true);
    assert!(out.is_err());
    assert_eq!(asked, [Commit::Own(24 * MIB)]);
    // Without a live budget every request is charged its size, whatever block it opens.
    let (_, asked, out) = fitted(MockBackend, 128 * MIB, 16 * MIB, 24 * MIB, false);
    assert!(out.is_err());
    assert_eq!(asked, [Commit::Own(24 * MIB)]);
}

/// A backend that cannot make a block.
struct NoMemory;

impl HeapBackend for NoMemory {
    type Block = u64;
    type Err = &'static str;
    type DedicatedTo = ();

    fn create_block(
        &mut self,
        _: u32,
        _: u64,
        _: heapr::BlockKind<'_, ()>,
    ) -> std::result::Result<u64, Self::Err> {
        Err("no memory")
    }

    fn destroy_block(&mut self, _: u64) {}

    fn mapped_ptr(&self, _: &u64) -> Option<*mut u8> {
        None
    }
}

/// The flag answers the request only inside the re-plan: it is clear after the re-plan fails
/// in the backend, as after one that is refused or lands.
#[test]
fn the_fit_flag_is_cleared_after_a_backend_error() {
    let (heap, asked, out) = fitted(NoMemory, 128 * MIB, 64 * MIB, 24 * MIB, true);
    assert!(
        matches!(out, Err(HeapErr::Backend("no memory"))),
        "the re-plan reached the backend: {out:?}"
    );
    assert_eq!(asked.len(), 2, "{asked:?}");
    assert!(!fit_flag(&heap), "the flag is cleared after an error");
    let policy = heap.policy();
    assert_eq!(policy.block_size(0, 0, 24 * MIB), 128 * MIB);
}

/// The flag is set while the re-plan runs and cleared when that panics, so the poisoned lock
/// the pool recovers from does not leave the policy answering every request with its own size.
#[test]
fn the_fit_flag_is_cleared_when_the_replan_panics() {
    let props = discrete(8192, 8192, 256);
    let sizing = BlockSizing {
        device_min: 128 * MIB,
        device_max: 128 * MIB,
        ..BlockSizing::default()
    };
    let mut heap = Heap::new(MockBackend, BlockPolicy::new(&props, u64::MAX, sizing));
    let flag = Arc::clone(&heap.policy().fit_request);
    let asked = Cell::new(0);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        allocate_fitted(
            &mut heap,
            24 * MIB,
            true,
            &mut |_| {},
            |_| {
                asked.set(asked.get() + 1);
                if asked.get() == 1 {
                    return Err(be("refused by the test"));
                }
                assert!(flag.load(Ordering::Relaxed), "set while the re-plan runs");
                panic!("inside the re-plan");
            },
            |heap, admit| heap.alloc(&Request::<MockBackend>::shared(0, 24 * MIB, 256), admit),
        )
    }));
    assert!(panicked.is_err());
    assert_eq!(asked.get(), 2, "the panic was the re-plan's");
    assert!(!fit_flag(&heap), "the flag is cleared after a panic");
}

/// A right-sized block is an open block like any other, so the schedule goes on from it: with
/// a minimum below the maximum, the block the type opens next is the schedule's second, not
/// its first again.
#[test]
fn a_right_sized_block_advances_the_schedule() {
    let sizing = BlockSizing {
        device_min: 128 * MIB,
        device_max: 256 * MIB,
        ..BlockSizing::default()
    };
    let (heap, asked, out) = fitted_with(MockBackend, sizing, 64 * MIB, 24 * MIB, true);
    assert!(out.is_ok());
    assert_eq!(asked.len(), 2, "{asked:?}");
    let next = Request::<MockBackend>::shared(0, 30 * MIB, 256);
    assert_eq!(
        heap.plan(&next),
        Ok(heapr::Commit::NewBlock {
            block_size: 256 * MIB,
            request: 30 * MIB
        }),
        "the block after a right-sized one is the schedule's second"
    );
}

/// `HeapTooSmall` is final: nothing a retry does differs from the first attempt, so
/// `try_after_release` does not give memory back for it, and every other failure is retried
/// once memory has been released.
#[test]
fn a_request_the_heap_cannot_hold_is_not_retried_after_a_release() {
    let attempts = Cell::new(0);
    let released = Cell::new(0);
    let run = |fail: fn() -> Failed| {
        attempts.set(0);
        released.set(0);
        try_after_release(
            || {
                attempts.set(attempts.get() + 1);
                Err::<(), _>(fail())
            },
            || {
                released.set(released.get() + 1);
                1
            },
        )
        .unwrap_err();
        (attempts.get(), released.get())
    };
    assert_eq!(
        run(|| HeapErr::Backend(VkErr::HeapTooSmall).into()),
        (1, 0),
        "too small for its heap: one attempt, nothing released"
    );
    assert_eq!(
        run(|| HeapErr::Backend(VkErr::OutOfMemory).into()),
        (2, 1),
        "out of memory: released and tried once more"
    );
    assert_eq!(
        run(|| HeapErr::Refused(be("budget")).into()),
        (2, 1),
        "the guard's refusal: released and tried once more"
    );
    assert_eq!(run(|| be("create_buffer failed").into()), (2, 1));
    // Nothing to release, nothing to retry.
    let attempts = Cell::new(0);
    let out = try_after_release(
        || {
            attempts.set(attempts.get() + 1);
            Err::<(), _>(Failed::from(be("x")))
        },
        || 0,
    );
    assert!(out.is_err());
    assert_eq!(attempts.get(), 1);
    // A success is returned as it is, with nothing released.
    let out = try_after_release(|| Ok::<_, Failed>(7), || panic!("released after success"));
    assert_eq!(out.unwrap(), 7);
}

/// Departure from gpu-allocator, a request no heap holds: a `CpuToGpu` request bigger than
/// the BAR window falls back to host memory (the MX550's staging ring), and one bigger than
/// the host heap too is refused as too small, with no call to the driver (the stub device
/// panics on any) and no retry.
#[test]
fn an_oversized_cpu_to_gpu_fallback_is_refused_without_a_driver_call() {
    // A 256 MiB window, 1 GiB of host memory.
    let pool = stub_pool(discrete(8192, 1024, 256), u64::MAX);
    // Only the fallback is attempted: the first type's heap is too small, which needs no
    // attempt to know. It asks the guard (at default `act_pool_max_bytes == DEDICATED_MIN`,
    // an oversized shared request plans a personal block, charged its size) and is refused by
    // the backend before the driver is called.
    for live in [false, true] {
        let (seen, out) = guard_sees(&pool, Location::CpuToGpu, req(2048 * MIB, ALL), live, true);
        assert_eq!(seen, [Commit::Own(2048 * MIB)], "live budget: {live}");
        let failed = out.expect_err("2 GiB fits neither heap");
        assert!(!failed.retry);
        assert!(
            failed
                .error
                .to_string()
                .contains("bigger than the memory heap"),
            "{}",
            failed.error
        );
    }
}

/// Departure from gpu-allocator, a block over its heap: the block a type opens is capped at the
/// heap holding it, so a request that fits a 3 MiB heap is sub-allocated from a 3 MiB block,
/// not a 4 MiB one the driver would refuse. The guard is told that block, on a stub device.
#[test]
fn a_block_is_capped_at_its_heap() {
    let pool = stub_pool(discrete(3, 8192, 256), u64::MAX);
    let (seen, _) = guard_sees(&pool, Location::GpuOnly, req(2 * MIB, 0b001), true, false);
    // The guard refuses it, and is then asked about a block the request's size, which it
    // refuses too.
    assert_eq!(
        seen,
        [
            Commit::NewBlock {
                block: 3 * MIB,
                request: 2 * MIB
            },
            Commit::NewBlock {
                block: 2 * MIB,
                request: 2 * MIB
            }
        ]
    );
    // And a request bigger than the heap is refused as too small, without asking the guard.
    let (seen, out) = guard_sees(&pool, Location::GpuOnly, req(4 * MIB, 0b001), true, true);
    assert!(seen.is_empty());
    assert!(!out.expect_err("bigger than the heap").retry);
}

/// A type no buffer accepts is refused before the guard is asked.
#[test]
fn a_buffer_no_memory_type_takes_is_refused_before_the_guard() {
    let pool = stub_pool(discrete(8192, 8192, 256), u64::MAX);
    let (seen, out) = guard_sees(&pool, Location::GpuOnly, req(MIB, 0b010), true, true);
    assert!(seen.is_empty());
    assert!(
        out.expect_err("host memory is not device-local")
            .error
            .to_string()
            .contains("no compatible memory type")
    );
}

/// A backend with no device: a block is its size, and nothing is mapped.
struct MockBackend;

impl HeapBackend for MockBackend {
    type Block = u64;
    type Err = std::convert::Infallible;
    type DedicatedTo = ();

    fn create_block(
        &mut self,
        _: u32,
        size: u64,
        _: heapr::BlockKind<'_, ()>,
    ) -> std::result::Result<u64, Self::Err> {
        Ok(size)
    }

    fn destroy_block(&mut self, _: u64) {}

    fn mapped_ptr(&self, _: &u64) -> Option<*mut u8> {
        None
    }
}

/// A release says what it destroyed of the counted types: the blocks its frees destroyed and the
/// ones the trim took, and nothing of an uncounted type's.
#[test]
fn a_release_says_what_it_destroyed_of_the_counted_types() {
    let props = discrete(8192, 8192, 256);
    let mut h = Heap::new(
        MockBackend,
        BlockPolicy::new(&props, u64::MAX, BlockSizing::default()),
    );
    let mut alloc =
        |request: Request<MockBackend>| h.alloc(&request, |_| Ok::<(), ()>(())).unwrap();
    let shared = |ty| Request::<MockBackend>::shared(ty, 3 * MIB, 256);
    let (vram, host) = (alloc(shared(0)), alloc(shared(1)));
    // A dedicated block goes at its free, before the trim.
    let own = 16 * MIB;
    let dedicated = alloc(Request::<MockBackend>::dedicated(0, own, ()));
    let block = h.type_stats(0).shared_bytes;
    let trimmed: u64 = h.types().map(|ty| h.type_stats(ty).shared_bytes).sum();
    assert!(trimmed > block, "both types opened a block");

    let released = release_from(&mut h, [vram, host, dedicated], |ty| ty == 0);
    assert_eq!(
        released,
        Released {
            trimmed,
            destroyed: block + own
        }
    );
    assert!(released.destroyed > released.trimmed);
    assert_eq!(h.stats().blocks, 0);
}
