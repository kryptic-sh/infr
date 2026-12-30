//! KV cache pricing, placement and allocation.

use super::*;

/// Vulkan pads its KV caches to the largest attention tile only for a context that reaches
/// the deep flash floor, whatever that floor is tuned to: a context one short of it keeps the
/// rows the session asked for (a prefill chunk ending within a tile of the context's end stays
/// on the split-K partial, and a short sliding-window ring stays shorter than the context),
/// and one at the floor gets a whole number of attention tiles, enough for the flash tier's
/// padded read of the rows it holds.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kv_rows_pad_to_the_attention_tile_only_at_the_deep_flash_floor() {
    let be = VulkanBackend::new().expect("vulkan init");
    let align = be.kv_row_align();
    let floor = be.tuning().flash_min_kv_deep;
    assert!(floor > 0, "a zero floor pads every context");
    // Below the floor the rows are the session's own, whatever the tuned floor is.
    let shallow = floor - 1;
    assert_eq!(align.capacity(shallow, shallow), shallow);
    // A floor no cache can reach (the parameter's maximum) leaves no deep context to check,
    // and its rows would overflow the arithmetic below.
    let tile = crate::recorder::NONFA_KV_TILE;
    let Some(rows) = floor
        .checked_add(24)
        .filter(|r| *r <= usize::MAX - 2 * tile)
    else {
        return;
    };
    let padded = align.capacity(floor, rows);
    assert_eq!(padded, rows.next_multiple_of(tile));
    assert!(padded >= rows.next_multiple_of(crate::recorder::FLASH_KV_TILE));
}

/// All 8 `(overflow, unified_memory, live_budget)` combinations for [`kv_spill_armed`] and
/// [`kv_overflow_no_budget_warning`]: spill arms only when overflow is on for a discrete device
/// with a live budget, and the no-budget load warning fires only when overflow is on for a
/// discrete device without a live budget.
#[test]
fn kv_overflow_spill_and_no_budget_warning_cover_all_combinations() {
    let cases = [
        // (overflow, unified, live, expect_armed, expect_warn)
        (false, false, false, false, false),
        (false, false, true, false, false),
        (false, true, false, false, false),
        (false, true, true, false, false),
        (true, false, false, false, true),
        (true, false, true, true, false),
        (true, true, false, false, false),
        (true, true, true, false, false),
    ];
    for (overflow, unified, live, expect_armed, expect_warn) in cases {
        assert_eq!(
            kv_spill_armed(overflow, unified, live),
            expect_armed,
            "kv_spill_armed({overflow}, {unified}, {live})"
        );
        let warn = kv_overflow_no_budget_warning(overflow, true, unified, live);
        assert_eq!(
            warn.is_some(),
            expect_warn,
            "kv_overflow_no_budget_warning({overflow}, true, {unified}, {live})"
        );
        // The default is on, so a key the user never set warns nobody.
        assert!(
            kv_overflow_no_budget_warning(overflow, false, unified, live).is_none(),
            "an unset kv.overflow must not warn ({overflow}, {unified}, {live})"
        );
        if let Some(msg) = warn {
            assert!(msg.contains("kv.overflow"), "{msg}");
            assert!(msg.contains("VK_EXT_memory_budget"), "{msg}");
            assert!(!msg.contains('\n'), "warning must be a single line: {msg}");
        }
    }
}

/// The rounding an estimate needs to cover a measured commitment, on the figures RADV gave on
/// the integrated GPU here (each dedicated allocation rounded up to a 4 KiB page) and on a
/// driver that would round a large allocation to a 2 MiB page.
#[test]
fn rounding_covers_what_was_committed() {
    const PAGE: u64 = 4096;
    const LARGE_PAGE: u64 = 2 << 20;
    // Already covered by the alignment: no page rounding measured.
    assert_eq!(rounding_that_covers(PAGE, 16, PAGE), 16);
    // A 4-byte buffer committing a page needs the page.
    assert_eq!(rounding_that_covers(4, 16, PAGE), PAGE);
    // One word past 2 MiB committing a page more: a page.
    assert_eq!(
        rounding_that_covers(LARGE_PAGE + 4, 16, LARGE_PAGE + PAGE),
        PAGE
    );
    // The same buffer committing two large pages: a large page.
    assert_eq!(
        rounding_that_covers(LARGE_PAGE + 4, 16, 2 * LARGE_PAGE),
        LARGE_PAGE
    );
    // A floor that is not a power of two is raised to one.
    assert_eq!(rounding_that_covers(4, 12, 4), 16);
}

/// An attempt's rounds are taken at their largest when they agree, and not at all when they
/// disagree or any lies past what one allocation can commit: rounds that all saw the same
/// gigabytes of another backend's memory land agree, and must still be refused.
#[test]
fn a_probe_attempt_takes_agreeing_plausible_rounds_at_their_largest() {
    let size = KV_PROBE_EXACT;
    assert_eq!(
        probe_attempt_commit(&[size, size + 4096, size], size),
        Some(size + 4096)
    );
    assert_eq!(
        probe_attempt_commit(&[size, size + KV_COST_PROBE_SPREAD + 1, size], size),
        None,
        "rounds further apart than the spread"
    );
    let past = size + KV_COST_PROBE_MAX_OVER + 1;
    assert_eq!(
        probe_attempt_commit(&[past, past, past], size),
        None,
        "agreeing rounds past what an allocation can commit"
    );
    assert_eq!(
        probe_attempt_commit(&[size, size + KV_COST_PROBE_SPREAD], size),
        Some(size + KV_COST_PROBE_SPREAD),
        "rounds exactly the spread apart"
    );
    let edge = size + KV_COST_PROBE_MAX_OVER;
    assert_eq!(probe_attempt_commit(&[edge, edge, edge], size), Some(edge));
    assert_eq!(probe_attempt_commit(&[], size), None, "no rounds");
}

/// The most a KV buffer of `size` bytes may be priced past what it commits by `cost`: a small
/// one (below `cost`'s split) one [`KV_PROBE_EXACT`], a large one one [`KV_LARGE_FROM`] (the
/// most a large-page step rounds it up by) and a [`KV_PRICE_SLACK_PART`]th of its size, for
/// steps coarser than a large page. A price past that is a probe that measured something
/// other than the buffer.
fn kv_price_slack(size: u64, cost: &KvAllocCost) -> u64 {
    if size < cost.large_from() {
        KV_PROBE_EXACT
    } else {
        KV_LARGE_FROM + size / KV_PRICE_SLACK_PART
    }
}

/// The share of its size [`kv_price_slack`] lets a large buffer be priced past what it
/// commits beyond one large page.
const KV_PRICE_SLACK_PART: u64 = 16;

/// The cost the probes support, on hand-made drivers, each a commitment for every size and
/// each probe at memory-requirements alignment 16. Every size of a sweep through both
/// classes and across both splits, not only the probes, is priced at no less than its driver
/// commits, and at no more than the GPU test's slack past it; and:
/// - the figures RADV gave on the integrated GPU (every allocation rounded up to 4 KiB) price
///   both classes at 4 KiB with no overhead;
/// - a driver mapping large allocations with 2 MiB pages charges that step to the large class
///   only, so a placeholder still costs a page, not 2 MiB;
/// - a driver whose pages grow past `KV_PROBE_MID` splits the classes just past it, so a
///   placeholder still costs the smaller page, and that growth is not read as a cost per
///   allocation; one whose pages grow below it prices its small class at the page there;
/// - a fixed cost per allocation is added to every buffer, an exact page multiple included,
///   also where it is larger than a page;
/// - nothing measured takes the guesses.
#[test]
fn kv_alloc_cost_prices_every_probe_by_its_class() {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    let pages = |small: u64, large: u64, from: u64, overhead: u64| {
        move |size: u64| size.next_multiple_of(if size < from { small } else { large }) + overhead
    };
    // A hand-made driver: its name, what it commits for every size, and the cost pinned for it.
    type Driver = (&'static str, Box<dyn Fn(u64) -> u64>, Option<KvAllocCost>);
    let cases: [Driver; 9] = [
        (
            "4 KiB pages",
            Box::new(pages(4 * KIB, 4 * KIB, 0, 0)),
            Some(KvAllocCost::new(4 * KIB, 4 * KIB, 2 * MIB, 0)),
        ),
        (
            "2 MiB pages from 2 MiB",
            Box::new(pages(4 * KIB, 2 * MIB, 2 * MIB, 0)),
            Some(KvAllocCost::new(4 * KIB, 2 * MIB, 2 * MIB, 0)),
        ),
        (
            "64 KiB pages past 64 KiB",
            Box::new(pages(4 * KIB, 64 * KIB, 64 * KIB + 1, 0)),
            Some(KvAllocCost::new(4 * KIB, 64 * KIB, KV_PROBE_MID + 1, 0)),
        ),
        (
            "64 KiB pages from 32 KiB",
            Box::new(pages(4 * KIB, 64 * KIB, 32 * KIB, 0)),
            Some(KvAllocCost::new(64 * KIB, 64 * KIB, 2 * MIB, 0)),
        ),
        (
            "32 KiB pages from 16 KiB",
            Box::new(pages(4 * KIB, 32 * KIB, 16 * KIB, 0)),
            None,
        ),
        (
            "4 KiB pages below 64 KiB, 256 KiB from it (the AMD Windows driver)",
            Box::new(pages(4 * KIB, 256 * KIB, 64 * KIB, 0)),
            Some(KvAllocCost::new(16, 256 * KIB, KV_PROBE_MID + 1, 4092)),
        ),
        (
            "64 KiB pages, 2 MiB from 2 MiB (the NVIDIA MX550)",
            Box::new(pages(64 * KIB, 2 * MIB, 2 * MIB, 0)),
            Some(KvAllocCost::new(64 * KIB, 2 * MIB, 2 * MIB, 0)),
        ),
        (
            "512 B per allocation",
            Box::new(pages(4 * KIB, 4 * KIB, 0, 512)),
            Some(KvAllocCost::new(4 * KIB, 4 * KIB, 2 * MIB, 512)),
        ),
        (
            "8 KiB per allocation, past the page",
            Box::new(pages(4 * KIB, 4 * KIB, 0, 8 * KIB)),
            Some(KvAllocCost::new(4 * KIB, 4 * KIB, 2 * MIB, 8 * KIB)),
        ),
    ];
    let sweep = [
        4,
        16,
        100,
        4096,
        4100,
        20_000,
        30_000,
        33_000,
        40_000,
        KV_PROBE_EXACT / 2,
        KV_PROBE_MID,
        KV_PROBE_EXACT - 4,
        KV_PROBE_EXACT,
        KV_PROBE_EXACT + 4,
        73_728,
        100_000,
        MIB,
        MIB + 4,
        2 * MIB - 4,
        2 * MIB,
        2 * MIB + 4,
        3 * MIB,
        5 * MIB + 12,
        48 * MIB + 8,
    ];
    let probes = |commit: &dyn Fn(u64) -> u64| -> Vec<KvProbe> {
        KV_COST_PROBES
            .iter()
            .map(|&size| KvProbe {
                size,
                alignment: 16,
                committed: Some(commit(size)),
            })
            .collect()
    };
    for (name, commit, want) in &cases {
        let (cost, measured) = kv_alloc_cost_from(&probes(commit.as_ref()));
        assert!(measured, "{name}");
        if let Some(want) = want {
            assert_eq!(cost, *want, "{name}");
        }
        for size in sweep {
            let (priced, c) = (cost.committed(size), commit(size));
            let slack = kv_price_slack(size, &cost);
            assert!(
                priced >= c,
                "{name}: {size} B priced {priced} under the {c} committed, by {cost:?}"
            );
            assert!(
                priced <= c + slack,
                "{name}: {size} B priced {priced}, more than {slack} B past the {c} committed, \
                 by {cost:?}"
            );
        }
    }
    assert_eq!(
        KvAllocCost::new(4 * KIB, 4 * KIB, 2 * MIB, 512).committed(64 * KIB),
        64 * KIB + 512
    );
    let unmeasured: Vec<KvProbe> = KV_COST_PROBES
        .iter()
        .map(|&size| KvProbe {
            size,
            alignment: 16,
            committed: None,
        })
        .collect();
    assert_eq!(
        kv_alloc_cost_from(&unmeasured),
        (
            KvAllocCost::new(
                KV_SMALL_STEP_UNMEASURED,
                KV_LARGE_STEP_UNMEASURED,
                KV_LARGE_FROM,
                0
            ),
            false
        )
    );
}

/// A KV allocation is refused by name, with the count and the limit, at the device's
/// `maxMemoryAllocationCount` (4096 is the minimum Vulkan guarantees), and admitted below it.
#[test]
fn kv_allocation_past_the_allocation_count_is_refused() {
    const MAX_ALLOCATIONS: u64 = 4096;
    assert!(admit_memory_allocation(MAX_ALLOCATIONS - 1, MAX_ALLOCATIONS).is_ok());
    for live in [MAX_ALLOCATIONS, MAX_ALLOCATIONS + 1] {
        let msg = admit_memory_allocation(live, MAX_ALLOCATIONS)
            .expect_err("an allocation past the limit must be refused")
            .to_string();
        assert!(
            msg.contains(&format!("allocation {} of the {MAX_ALLOCATIONS}", live + 1))
                && msg.contains("maxMemoryAllocationCount"),
            "{msg}"
        );
    }
}

/// Every KV buffer has its own allocation, and what the device commits for it is never above
/// what `Backend::kv_alloc_cost` prices it at — at sizes the probes do not use, in both
/// classes: a short word, an exact page multiple, an exact multiple the size of a small
/// recurrent state, a size off any page boundary, an exact 3 MiB, one off a boundary above
/// 2 MiB, and one past the largest probe. Measured off the process heap usage
/// (`VK_EXT_memory_budget`), so skipped, saying so, on a device where the cost could not be
/// measured; where it was, a buffer must move the usage. Before KV buffers were dedicated, the
/// first small one opened a shared block of the pool's, far past its price, and several
/// shared one allocation.
///
/// Nor is a buffer priced further past what it commits than [`kv_price_slack`] allows: a price
/// past that is a probe that measured something other than the buffer, and it refuses
/// contexts that fit.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kv_buffers_commit_no_more_than_their_price() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (cost, measured) = be.shared.kv_alloc_cost();
    if !measured {
        infr_testkit::note_skip(&format_args!(
            "this device reports no usable heap usage, so the KV commitment is \
             unmeasured (priced by the guess {cost:?})"
        ));
        return;
    }
    const N: u64 = 8;
    const ROUNDS: usize = 5;
    let usage = || process_heap_usage(&be.shared).expect("measured, so the usage is read");
    // Memory the driver sets up on a first allocation is not this test's subject.
    drop(
        be.make_alloc(16, BufferUsage::KvCache)
            .expect("KvCache alloc"),
    );
    for size in [
        16usize,
        4096,
        73_728,
        100_000,
        3 << 20,
        (5 << 20) + 12,
        (48 << 20) + 8,
    ] {
        // The heap usage is the whole process's: under nextest (the gate's runner) that is
        // this test alone, but a test thread allocating or freeing beside it under
        // `cargo test` lands in the figure, so the median of a few rounds is taken.
        let mut rounds = Vec::with_capacity(ROUNDS);
        let mut allocs = 0;
        for _ in 0..ROUNDS {
            let (before, allocs_before) = (usage(), be.device_memory_allocations());
            let bufs: Vec<VkBuffer> = (0..N)
                .map(|_| {
                    be.make_alloc(size, BufferUsage::KvCache)
                        .expect("KvCache alloc")
                })
                .collect();
            rounds.push(usage().saturating_sub(before));
            allocs = be.device_memory_allocations() - allocs_before;
            drop(bufs);
        }
        rounds.sort_unstable();
        let committed = rounds[ROUNDS / 2];
        let priced = N * cost.committed(size as u64);
        eprintln!(
            "{N} KV buffers of {size} B: {allocs} allocations, committed {committed} B \
             ({} B per buffer past its size), priced {priced} B by {cost:?}",
            (committed / N).saturating_sub(size as u64)
        );
        assert_eq!(
            allocs, N,
            "{size} B: every KV buffer must be its own allocation"
        );
        assert!(
            committed >= N * size as u64,
            "{size} B: {N} KV buffers moved the heap usage by only {committed} B"
        );
        assert!(
            committed <= priced,
            "{size} B: {N} KV buffers committed {committed} B, past the {priced} B priced"
        );
        let slack = N * kv_price_slack(size as u64, &cost);
        assert!(
            priced <= committed + slack,
            "{size} B: {N} KV buffers committed {committed} B and are priced {priced} B by \
             {cost:?}, more than {slack} B past it"
        );
    }
}

/// The KV-cache u64/BDA migration's allocator seam (issue #74): a
/// `BufferUsage::KvCache` allocation (the exact usage class `infr-llama`'s `kbufs[l]`/
/// `vbufs[l]`, their `fork()`/MTP-checkpoint/MTP-draft twins all route through) must report
/// `Some(device_addr)`. `kbufs` itself is `pub(super)` inside `infr_llama::seam` (invisible to any
/// integration test), so this exercises the mechanism those call sites share rather than a live
/// model session. Which kernels go by the address is
/// said in `make_alloc`'s `KvCache` arm.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kv_cache_buffer_reports_device_addr() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    // Two independent buffers, mirroring a K/V pair for one layer. UNLIKE the resident-weight
    // BDA arena, KV buffers are deliberately NOT consolidated into one shared block (see
    // `make_alloc`'s `KvCache` arm) — each is its own object with its own dedicated
    // allocation, so their addresses must be distinct, non-null VkDeviceAddress values.
    let kbuf = be.alloc(4096, BufferUsage::KvCache).expect("KvCache alloc");
    let vbuf = be.alloc(4096, BufferUsage::KvCache).expect("KvCache alloc");
    let kaddr = kbuf
        .device_addr()
        .expect("kbuf must report Some(device_addr)");
    let vaddr = vbuf
        .device_addr()
        .expect("vbuf must report Some(device_addr)");
    assert_ne!(
        kaddr, 0,
        "device_addr must be a real (non-null) VkDeviceAddress"
    );
    assert_ne!(
        vaddr, 0,
        "device_addr must be a real (non-null) VkDeviceAddress"
    );
    assert_ne!(
        kaddr, vaddr,
        "K and V buffers must be independent objects, not shared/aliased"
    );

    // The buffer is still an ordinary bound-descriptor-usable SSBO — upload/download work
    // exactly as before (zero behavioral change to the actual KV read/write path; this slice
    // only adds the address, no kernel forks on it yet).
    let data: Vec<u8> = (0..4096u32).map(|i| i as u8).collect();
    be.upload(kbuf.as_ref(), &data).expect("upload");
    let mut back = vec![0u8; 4096];
    be.download(kbuf.as_ref(), &mut back).expect("download");
    assert_eq!(
        back, data,
        "KvCache buffer upload/download round-trip mismatch"
    );

    // A plain Activations alloc must still report no address — smallest blast radius: only
    // KvCache buffers gain one, not every scratch/partial/logits allocation in the engine.
    let act = be
        .alloc(64, BufferUsage::Activations)
        .expect("Activations alloc");
    assert!(
        act.device_addr().is_none(),
        "an ordinary Activations buffer must not report a device_addr"
    );
}

/// The activation reserve drops the score tile only where no attention route can use its room.
#[test]
fn attention_scratch_grows_with_depth_unless_nc_fa_reads_an_f16_cache() {
    let none = Capabilities::default();
    let tile = Capabilities {
        coopmat_f16: Some(infr_core::backend::COOPMAT_TILE_16),
        ..Default::default()
    };
    let small_tile = Capabilities {
        coopmat_f16: Some(infr_core::backend::COOPMAT_TILE_8),
        ..Default::default()
    };
    let cfg = Config::default();
    let tuning = crate::tuning::tests::fixture_tuning("unknown");
    assert!(tuning.attn_nc_fa_enabled);
    assert!(crate::attn_scratch_grows_with_depth(&tile, &cfg, &tuning));
    assert!(!crate::attn_scratch_grows_with_depth(&none, &cfg, &tuning));
    assert!(!crate::attn_scratch_grows_with_depth(
        &small_tile,
        &cfg,
        &tuning
    ));

    let mut nc_fa_off = tuning.clone();
    nc_fa_off.attn_nc_fa_enabled = false;
    assert!(crate::attn_scratch_grows_with_depth(
        &none, &cfg, &nc_fa_off
    ));

    let mut q8_keys = Config::default();
    q8_keys.kv.type_k = Some(infr_core::DType::Q8_0);
    assert!(crate::attn_scratch_grows_with_depth(
        &none, &q8_keys, &tuning
    ));
    let mut f16_keys = Config::default();
    f16_keys.kv.type_k = Some(infr_core::DType::F16);
    assert!(!crate::attn_scratch_grows_with_depth(
        &none, &f16_keys, &tuning
    ));
}

#[test]
fn attn_flash_hd256_active_requires_coopmat_tuning_and_shared_memory() {
    let min_shared = crate::flash_hd256_tile_shared_bytes();
    let ok_caps = Capabilities {
        coopmat_f16: Some(infr_core::backend::COOPMAT_TILE_16),
        max_shared_memory_bytes: min_shared,
        ..Default::default()
    };
    let mut tuning = crate::tuning::tests::fixture_tuning("unknown");
    assert!(tuning.flash_hd256);
    assert!(crate::attn_flash_hd256_active(&ok_caps, &tuning));

    let no_coopmat = Capabilities {
        coopmat_f16: None,
        ..ok_caps.clone()
    };
    assert!(!crate::attn_flash_hd256_active(&no_coopmat, &tuning));

    let small_shared = Capabilities {
        max_shared_memory_bytes: min_shared - 1,
        ..ok_caps.clone()
    };
    assert!(!crate::attn_flash_hd256_active(&small_shared, &tuning));

    tuning.flash_hd256 = false;
    assert!(!crate::attn_flash_hd256_active(&ok_caps, &tuning));
}
