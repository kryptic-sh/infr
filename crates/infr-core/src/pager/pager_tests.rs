use super::*;

/// The ring clamp's boundaries, pinning `(budget / 8).clamp(256 MiB, 2048 MiB)` — the seam
/// subtracts this from the pager budget before splitting arena shares, so a moved edge silently
/// re-sizes every MoE arena — plus the override's fall-through rule.
///
/// Driven through [`ring_bytes`] itself, over resolved [`SizeSpec`] values, so the sweep needs no
/// process environment. The spellings (`1g`, `512m`, a bare byte count, and the unparseable
/// `banana` / `1GiB`) are `crate::parse_size`'s grammar and are pinned by `parse_size_grammar` and
/// by `config`'s `mib_and_size_string_spellings` — everything unparseable arrives here as `None`.
#[test]
fn ring_bytes_clamp_boundaries_and_override_grammar() {
    const MIB: u64 = 1024 * 1024;
    // Below the floor's crossover (8 x 256 MiB = 2 GiB of budget) the floor wins — including
    // the `0` budget the pager passes when it has no budget figure at all.
    assert_eq!(ring_bytes(0, None), 256 * MIB as usize);
    assert_eq!(ring_bytes(2048 * MIB, None), 256 * MIB as usize);
    // Exactly at the crossover, and just past it, the eighth wins.
    assert_eq!(ring_bytes(2048 * MIB + 8, None), (256 * MIB + 1) as usize);
    // At the ceiling's crossover (8 x 2 GiB) and beyond, the ceiling wins.
    assert_eq!(ring_bytes(16 * 1024 * MIB, None), (2048 * MIB) as usize);
    assert_eq!(ring_bytes(64 * 1024 * MIB, None), (2048 * MIB) as usize);

    // An explicit override wins outright; a ZERO one (or an absent/unparseable one, which the
    // config layer turns into `None`) falls through to the policy — a `0` ring would mean
    // "never stage a slot".
    let bytes = crate::SizeSpec::Bytes;
    for (spec, want) in [
        (Some(bytes(1024 * MIB)), Some(1024 * MIB as usize)),
        (Some(bytes(512 * MIB)), Some(512 * MIB as usize)),
        (Some(bytes(3_221_225_472)), Some(3 * 1024 * MIB as usize)),
        (Some(bytes(0)), None),
        (None, None),
    ] {
        let got = ring_bytes(64 * 1024 * MIB, spec);
        match want {
            Some(w) => assert_eq!(got, w, "spec={spec:?}"),
            // Falls through to the policy, which caps at 2 GiB on this budget.
            None => assert_eq!(got, (2048 * MIB) as usize, "spec={spec:?}"),
        }
    }
    // A PERCENT override resolves against a zero base (the ring has no base to scale), so it
    // is zero and falls through too — the same arm the `0` case above takes.
    assert_eq!(
        ring_bytes(64 * 1024 * MIB, Some(crate::SizeSpec::Percent(0.5))),
        (2048 * MIB) as usize
    );
}

/// The override as the read sites take it: a `paging.ring` field off the backend's `Config`,
/// already through the shared size grammar. `None` (unset) falls through to the budget fraction; a
/// value the grammar rejects never reaches the field, it is an error from the env layer.
#[test]
fn ring_bytes_takes_the_override_from_the_config() {
    use crate::config::Config;
    const MIB: u64 = 1024 * 1024;
    assert_eq!(Config::default().paging.ring, None);
    assert_eq!(
        ring_bytes(64 * 1024 * MIB, Config::default().paging.ring),
        (2048 * MIB) as usize
    );
    for (raw, want) in [
        ("1g", 1024 * MIB as usize),
        ("512m", 512 * MIB as usize),
        ("0", (2048 * MIB) as usize), // a 0-byte ring is not a ring
    ] {
        let layer =
            crate::config::env::parse(&|k| (k == "INFR_PAGER_RING").then(|| raw.to_string()))
                .expect("env layer");
        let cfg = Config::load_from_layers(&[layer]);
        assert_eq!(
            ring_bytes(64 * 1024 * MIB, cfg.paging.ring),
            want,
            "INFR_PAGER_RING={raw:?}"
        );
    }
    let err =
        crate::config::env::parse(&|k| (k == "INFR_PAGER_RING").then(|| "banana".to_string()))
            .expect_err("a ring size the grammar rejects is an error");
    assert!(err.to_string().contains("INFR_PAGER_RING"), "{err}");
}

#[test]
fn fresh_pager_is_all_misses_until_full() {
    let mut p = Pager::new(3);
    assert_eq!(
        p.touch(10),
        Resolution::Miss {
            slot: 0,
            evicted: None
        }
    );
    assert_eq!(
        p.touch(11),
        Resolution::Miss {
            slot: 1,
            evicted: None
        }
    );
    assert_eq!(
        p.touch(12),
        Resolution::Miss {
            slot: 2,
            evicted: None
        }
    );
    assert_eq!(p.resident_count(), 3);
    assert_eq!(p.stats().misses, 3);
    assert_eq!(p.stats().hits, 0);
}

#[test]
fn repeat_touch_is_a_hit_at_the_same_slot() {
    let mut p = Pager::new(2);
    let Resolution::Miss { slot, .. } = p.touch(5) else {
        panic!("expected miss")
    };
    assert_eq!(p.touch(5), Resolution::Hit { slot });
    assert_eq!(p.touch(5), Resolution::Hit { slot });
    assert_eq!(p.stats().hits, 2);
    assert_eq!(p.stats().misses, 1);
}

#[test]
fn eviction_picks_least_recently_used() {
    let mut p = Pager::new(2);
    p.touch(1); // slot 0
    p.touch(2); // slot 1, full now
    p.touch(1); // hit, 1 is now MRU; 2 is LRU
                // 3 must evict 2 (LRU), not 1 (just touched).
    let Resolution::Miss { slot, evicted } = p.touch(3) else {
        panic!("expected miss")
    };
    assert_eq!(evicted, Some(2));
    assert_eq!(p.slot_of(1), Some(0)); // 1 kept its original slot
    assert_eq!(p.slot_of(3), Some(slot));
    assert_eq!(p.slot_of(2), None);
    assert_eq!(p.stats().evictions, 1);
}

#[test]
fn slot_reuse_after_eviction_is_exact() {
    // The freed slot from an eviction is the ONLY slot available for the next miss (n_slots
    // fixed) — assert the pager actually reuses it rather than growing.
    let mut p = Pager::new(1);
    let Resolution::Miss { slot: s0, .. } = p.touch(1) else {
        panic!()
    };
    let Resolution::Miss {
        slot: s1,
        evicted: e1,
    } = p.touch(2)
    else {
        panic!()
    };
    assert_eq!(s0, s1); // only one slot exists, must be reused
    assert_eq!(e1, Some(1));
    assert_eq!(p.resident_count(), 1);
}

#[test]
fn within_batch_touch_order_protects_earlier_ids_from_later_ones() {
    // Simulates a decode step's top-k = 3 experts touched in a fixed order against a 3-slot
    // cache with 1 already resident from a PRIOR step — the prior step's expert should be the
    // only eviction victim; none of the 3 in-flight ids may evict each other.
    let mut p = Pager::new(3);
    p.touch(100); // prior step's expert, now LRU-oldest
    for id in [7u32, 8, 9] {
        p.touch(id);
    }
    // Cache is now full (100 evicted by whichever of 7/8/9 needed a slot first); crucially,
    // ALL of 7, 8, 9 must be resident simultaneously — that's the within-batch invariant.
    assert!(p.slot_of(7).is_some());
    assert!(p.slot_of(8).is_some());
    assert!(p.slot_of(9).is_some());
    assert_eq!(p.slot_of(100), None);
}

#[test]
fn lut_coherence_across_a_simulated_token_sequence() {
    // Drives a small cache through a token sequence with a repeating expert-access pattern
    // (like a real MoE decode loop) and checks the (block_id -> slot) mapping stays exactly
    // what a host-mirrored LUT array would need at every step.
    let mut p = Pager::new(4);
    let mut lut = vec![NOT_RESIDENT; 16]; // host mirror of the device LUT buffer
    let apply = |p: &mut Pager, lut: &mut [u32], id: BlockId| match p.touch(id) {
        Resolution::Hit { slot } => assert_eq!(lut[id as usize], slot, "hit must match LUT"),
        Resolution::Miss { slot, evicted } => {
            if let Some(e) = evicted {
                lut[e as usize] = NOT_RESIDENT;
            }
            lut[id as usize] = slot;
        }
    };
    // A token sequence revisiting a hot set {0,1} plus a cold long tail.
    let seq = [0u32, 1, 2, 0, 1, 3, 4, 0, 1, 5, 0, 1, 6, 7, 0, 1];
    for &id in &seq {
        apply(&mut p, &mut lut, id);
    }
    // The hot set must still be resident (never evicted across the whole run) and every
    // resident block's LUT entry must exactly match the pager's own view.
    for id in [0u32, 1] {
        let slot = p.slot_of(id).expect("hot id stays resident");
        assert_eq!(lut[id as usize], slot);
    }
    for id in 0..16u32 {
        match p.slot_of(id) {
            Some(slot) => assert_eq!(lut[id as usize], slot),
            None => assert_eq!(lut[id as usize], NOT_RESIDENT),
        }
    }
    assert!(p.stats().hits > 0);
    assert!(p.stats().evictions > 0);
}

#[test]
fn cold_touch_sweep_converges_to_a_stable_prefix() {
    // A cyclic sweep of 6 blocks through 3 slots: plain LRU would miss EVERY touch from the
    // second pass on (the pathological case touch_cold exists for); cold insertion must
    // instead keep a stable resident prefix and only churn the cold end.
    let mut p = Pager::new(3);
    for _pass in 0..4 {
        for id in 0..6u32 {
            p.begin_batch(); // one "layer" per id in this reduced shape
            p.touch_cold(id);
        }
    }
    // Steady state: passes 2..4 must hit the stable prefix — strictly more than plain LRU's
    // zero. (Exact count: 2 hits/pass here — n_slots-1 stable + 1 churn slot.)
    assert!(
        p.stats().hits >= 6,
        "cold sweep should retain a stable prefix (hits={})",
        p.stats().hits
    );
    // And the prefix blocks are still resident for the next pass.
    assert!(p.slot_of(0).is_some());
    assert!(p.slot_of(1).is_some());
}

#[test]
fn cold_touch_batch_cannot_evict_its_own_siblings() {
    // Within-batch safety under COLD insertion: LRU position no longer protects batch
    // siblings (they sit at the cold end), so the epoch guard must. A 3-slot cache fully
    // occupied by an old batch, then one batch cold-touching 3 fresh blocks: all 3 must be
    // simultaneously resident at the end — no sibling may evict another.
    let mut p = Pager::new(3);
    p.begin_batch();
    for id in [100u32, 101, 102] {
        p.touch_cold(id);
    }
    p.begin_batch();
    for id in [7u32, 8, 9] {
        p.touch_cold(id);
    }
    for id in [7u32, 8, 9] {
        assert!(p.slot_of(id).is_some(), "batch sibling {id} was evicted");
    }
}

#[test]
#[should_panic(expected = "within-batch eviction safety")]
fn batch_larger_than_cache_fails_loudly() {
    // The sizing-floor violation must panic (silent sibling eviction = the
    // coherent-but-wrong output class), not degrade.
    let mut p = Pager::new(2);
    p.begin_batch();
    for id in 0..3u32 {
        p.touch_cold(id);
    }
}

#[test]
#[should_panic(expected = "n_slots must be at least 1")]
fn zero_slot_pager_is_rejected_at_construction() {
    // An unguarded 0-slot pager would build fine and then die on the FIRST touch, inside
    // `take_slot`, with a message that says nothing about the actual mistake (a paging budget that
    // couldn't buy a single slot). The guard must fire in the constructor, at the mistake.
    let _ = Pager::new(0);
}

#[test]
fn one_slot_pager_is_the_smallest_legal_one() {
    // The guard's boundary: 1 slot is a legitimate (if maximally thrashy) configuration and
    // must keep working — `slot_reuse_after_eviction_is_exact` relies on it.
    let mut p = Pager::new(1);
    assert_eq!(p.n_slots(), 1);
    assert_eq!(
        p.touch(1),
        Resolution::Miss {
            slot: 0,
            evicted: None
        }
    );
}

#[test]
fn classic_touches_keep_their_hot_set_against_cold_sweeps() {
    // Decode's recency set (classic touch → MRU end) must survive a prefill-style cold
    // sweep, which churns the COLD end only.
    let mut p = Pager::new(4);
    p.begin_batch();
    p.touch(1); // decode-hot
    p.touch(2); // decode-hot
    for id in 10..16u32 {
        p.begin_batch();
        p.touch_cold(id); // sweep bigger than the remaining capacity
    }
    assert!(
        p.slot_of(1).is_some(),
        "hot block 1 evicted by a cold sweep"
    );
    assert!(
        p.slot_of(2).is_some(),
        "hot block 2 evicted by a cold sweep"
    );
}

#[test]
fn schedule_cyclic_sweep_keeps_a_stable_prefix() {
    // Dense layer streaming's access shape: N blocks visited 0..N in order, repeated every
    // forward pass, through C < N slots. `schedule` keeps a stable prefix of C-1 blocks, so
    // every pass after the first hits exactly C-1 times — plain LRU would hit ZERO times
    // (every block evicted right before its reuse). Belady does slightly better still by
    // rotating what it keeps; `sim`'s tests measure that gap.
    let (n_blocks, n_slots, passes) = (10u32, 4usize, 5u64);
    let mut p = Pager::new(n_slots);
    for _ in 0..passes {
        for id in 0..n_blocks {
            p.begin_batch(); // one layer's weights = one batch
            p.schedule(id);
        }
    }
    // Pass 1 is all misses; every later pass hits the stable prefix of n_slots-1 blocks.
    let want_hits = (passes - 1) * (n_slots as u64 - 1);
    assert_eq!(
        p.stats().hits,
        want_hits,
        "schedule policy fell short of the stable prefix's hit count on a cyclic sweep"
    );
}

#[test]
fn schedule_stable_prefix_keeps_its_slots_across_passes() {
    // The stable prefix must not only stay resident but keep the SAME slot assignment pass
    // over pass — the property that makes the streamed dispatch's per-pass offsets cheap to
    // reason about (only the churn slot's occupant changes).
    let mut p = Pager::new(3);
    let record = |p: &Pager| (0..3u32).map(|id| p.slot_of(id)).collect::<Vec<_>>();
    for id in 0..8u32 {
        p.begin_batch();
        p.schedule(id);
    }
    let first = record(&p);
    for _ in 0..3 {
        for id in 0..8u32 {
            p.begin_batch();
            p.schedule(id);
        }
        assert_eq!(
            record(&p),
            first,
            "stable-prefix slots moved between passes"
        );
    }
    // And the prefix really is resident (blocks 0..n_slots-1 minus the churn slot).
    assert!(p.slot_of(0).is_some());
    assert!(p.slot_of(1).is_some());
}

#[test]
fn schedule_batch_siblings_are_eviction_safe() {
    // A layer whose weights span several blocks in ONE pool touches them as one batch; the
    // epoch guard must keep earlier siblings resident while later ones evict (same invariant
    // as touch_cold, restated for the schedule entry point).
    let mut p = Pager::new(3);
    p.begin_batch();
    for id in [100u32, 101, 102] {
        p.schedule(id);
    }
    p.begin_batch();
    for id in [7u32, 8, 9] {
        p.schedule(id);
    }
    for id in [7u32, 8, 9] {
        assert!(p.slot_of(id).is_some(), "batch sibling {id} was evicted");
    }
}

/// A slot handed to a new block after an eviction takes the new block's batch epoch, not the
/// victim's: here the victim was touched in an earlier batch, so a cold-end insert that kept
/// that epoch would be unprotected in its own batch and the next miss would evict it.
#[test]
fn a_reused_slot_does_not_keep_the_victims_epoch() {
    let mut p = Pager::new(2);
    p.begin_batch();
    p.touch(1); // slot 0
    p.touch(2); // slot 1, full
    p.begin_batch();
    assert_eq!(
        p.touch_cold(3),
        Resolution::Miss {
            slot: 0,
            evicted: Some(1)
        }
    );
    assert_eq!(
        p.touch_cold(4),
        Resolution::Miss {
            slot: 1,
            evicted: Some(2)
        },
        "block 3 lost the protection of the batch that admitted it"
    );
}

/// The pin's whole purpose: a pinned block is not a victim even when it is the COLDEST thing
/// in the cache. Without the guard, LRU order alone would hand slot 0 straight back.
#[test]
fn a_pinned_block_is_never_the_victim() {
    let mut p = Pager::new(2);
    let Some(Resolution::Miss { slot: s1, .. }) = p.resolve_and_pin(1, Insert::Mru) else {
        panic!("expected miss")
    };
    p.touch(2); // unpinned, and now the MRU end — but 1 is pinned, so 2 is the only victim
    let Some(Resolution::Miss { evicted, .. }) = p.resolve_and_pin(3, Insert::Mru) else {
        panic!("expected miss")
    };
    assert_eq!(evicted, Some(2), "the unpinned block must be the victim");
    assert_eq!(p.slot_of(1), Some(s1), "pinned block moved or was evicted");
}

/// Exhaustion is a `None`, not a panic and not a silent eviction — and it must leave the cache
/// exactly as it was, so a caller that releases a pin and retries gets a working pager.
#[test]
fn every_slot_pinned_yields_none_and_changes_nothing() {
    let mut p = Pager::new(2);
    p.resolve_and_pin(1, Insert::Mru).expect("slot 1");
    p.resolve_and_pin(2, Insert::Mru).expect("slot 2");
    let before = p.stats();
    assert!(
        p.resolve_and_pin(3, Insert::Mru).is_none(),
        "a fully pinned cache cannot admit a third block"
    );
    assert_eq!(p.resident_count(), 2);
    assert!(p.slot_of(1).is_some() && p.slot_of(2).is_some());
    assert_eq!(
        p.slot_of(3),
        None,
        "the rejected block must not be resident"
    );
    let after = p.stats();
    assert_eq!(
        (after.hits, after.misses, after.evictions),
        (before.hits, before.misses, before.evictions),
        "a refused resolve must not move any counter"
    );

    // Releasing one pin makes exactly one slot available again.
    p.unpin(1);
    let Some(Resolution::Miss { evicted, .. }) = p.resolve_and_pin(3, Insert::Mru) else {
        panic!("expected the freed slot")
    };
    assert_eq!(evicted, Some(1));
}

/// A pin outlives the batch epoch — the reason it exists at all. The epoch guard expires the
/// moment the next batch opens; the pin does not.
#[test]
fn a_pin_outlives_its_batch() {
    let mut p = Pager::new(2);
    p.begin_batch();
    p.resolve_and_pin(1, Insert::Cold).expect("resident");
    p.begin_batch(); // block 1's epoch protection is now stale; only its pin remains
    p.touch_cold(2);
    p.begin_batch(); // ...and now block 2's is stale too, so it is the only legal victim
    let Some(Resolution::Miss { evicted, .. }) = p.resolve_and_pin(3, Insert::Cold) else {
        panic!("expected miss")
    };
    assert_eq!(evicted, Some(2), "the pin must still protect block 1");
    assert!(p.slot_of(1).is_some());
}

/// Nesting: two pins on one block need two releases. A single `unpin` must NOT make it
/// evictable while the second reader still holds it.
#[test]
fn pins_are_counted_not_boolean() {
    let mut p = Pager::new(1);
    p.resolve_and_pin(1, Insert::Mru).expect("resident");
    p.resolve_and_pin(1, Insert::Mru).expect("hit, second pin");
    assert_eq!(p.pinned_blocks(), 1);
    p.unpin(1);
    assert!(
        p.resolve_and_pin(2, Insert::Mru).is_none(),
        "one release of two must leave the block pinned"
    );
    p.unpin(1);
    assert!(p.resolve_and_pin(2, Insert::Mru).is_some());
}

/// `pin_if_resident` is a probe: a miss must not read, insert, evict or count a miss.
#[test]
fn pin_if_resident_never_admits_a_block() {
    let mut p = Pager::new(2);
    assert_eq!(p.pin_if_resident(9), None);
    assert_eq!(p.resident_count(), 0);
    assert_eq!(p.stats().misses, 0, "a probe miss is not a residency miss");

    let Some(Resolution::Miss { slot, .. }) = p.resolve_and_pin(9, Insert::Mru) else {
        panic!("expected miss")
    };
    assert_eq!(p.pin_if_resident(9), Some(slot));
    // Two pins now (resolve + probe): both must be released before 9 can be evicted.
    p.unpin(9);
    p.unpin(9);
    assert_eq!(p.pinned_blocks(), 0);
}

#[test]
#[should_panic(expected = "holds no pin")]
fn unpinning_an_unpinned_block_panics() {
    // An unbalanced release would let a slot be evicted under a live reader — wrong bytes with
    // no error, which is worse than the panic.
    let mut p = Pager::new(1);
    p.touch(1);
    p.unpin(1);
}

/// The infallible entry points do not look at pins, so a pinned victim is a caller mixing the
/// two paths on one pager: a panic, not an eviction under a live reader.
#[test]
#[should_panic(expected = "which holds a pin")]
fn an_infallible_miss_never_evicts_a_pinned_block() {
    let mut p = Pager::new(1);
    p.resolve_and_pin(1, Insert::Mru).expect("a free slot");
    p.touch(2);
}

#[test]
#[should_panic(expected = "evict of pinned block 1")]
fn evicting_a_pinned_block_panics() {
    let mut p = Pager::new(1);
    p.resolve_and_pin(1, Insert::Mru).expect("a free slot");
    p.evict(1);
}

/// rustc-hash 1.x's step on one word is a multiply by its seed (from a zero state), and the
/// finish rotates as rustc-hash 2.x's does.
#[test]
fn the_slot_map_hash_is_fxhash_with_a_finishing_rotate() {
    use std::hash::Hasher as _;
    let hash = |n: u32| {
        let mut h = FxHasher::default();
        h.write_u32(n);
        h.finish()
    };
    assert_eq!(hash(0), 0);
    // Worked out apart from this code: (1 * 0x517cc1b727220a95).rotate_left(26).
    assert_eq!(hash(1), 0xdc9c_882a_5545_f306);
}

/// Ids that differ only in high bits (`layer << 16 | expert`) must not share the low bits a
/// hash table picks its bucket from.
#[test]
fn ids_differing_in_high_bits_spread_over_buckets() {
    use std::hash::Hasher as _;
    let low_bits: std::collections::HashSet<u64> = (0..64u32)
        .map(|layer| {
            let mut h = FxHasher::default();
            h.write_u32(layer << 16);
            h.finish() & 63
        })
        .collect();
    assert!(
        low_bits.len() >= 32,
        "64 ids differing above bit 16 fell into {} of 64 buckets",
        low_bits.len()
    );
}

#[test]
fn hit_rate_reports_sane_values() {
    let mut p = Pager::new(2);
    assert_eq!(p.stats().hit_rate(), 1.0); // vacuous
    p.touch(1);
    p.touch(1);
    assert!((p.stats().hit_rate() - 0.5).abs() < 1e-9);
}

/// A pin count that wrapped to zero would let a pinned block be evicted.
#[test]
#[should_panic(expected = "pin count of block 1 overflowed")]
fn a_full_pin_count_panics_rather_than_wraps() {
    let mut p = Pager::new(1);
    p.resolve_and_pin(1, Insert::Mru).expect("a free slot");
    p.slots[0].pins = u32::MAX;
    p.repin(1);
}
