//! Residency and streamed budgets, pools and weight upload pricing.

use super::*;

/// **Drift guard.** Every VRAM budget in `seam/stream_fit.rs` and `seam/moe_fit.rs` — the
/// residency predicate, the streaming budget, the MoE expert budget — must be taken against the
/// ALLOCATOR's ceiling
/// (`VramInfo::alloc_room` = free minus the guard headroom the snapshot carries), never the raw
/// free figure. A sweep comparing against `vram.available` could declare a model resident, or hand
/// a pager an arena, past anything `check_vram_budget` will ever allocate — which surfaces as a
/// failed activation alloc mid-prefill.
///
/// Each assertion below is placed ONE BYTE either side of the ceiling, so restoring any
/// `vram.available` comparison flips it: the raw figure accepts every "must not" case here.
#[test]
fn budgets_agree_with_the_allocator_ceiling() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let vram = xtx(XTX_FREE);
    assert_eq!(vram.alloc_room(), xtx_room());
    assert_eq!(
        vram.available - vram.alloc_room(),
        vram.guard_headroom,
        "the ceiling is the free figure minus the guard headroom"
    );

    let cfg = gemma3_12b();
    let ec = EngineConfig::default();
    let (ctx, ub) = (32768usize, 256usize);
    let f16 = (DType::F16, DType::F16);
    // Weights that make a resident session land EXACTLY on the ceiling (KV + reserve priced
    // from the shared primitives, weights = whatever is left of the ceiling).
    let kv_and_act =
        super::dense_resident_need(&cfg, 0, ctx, true, ub, super::KvAlign::NONE, f16.0, f16.1);
    let exact = xtx_room() - kv_and_act;
    let fits = |w: u64| {
        super::dense_placement_fits(
            &cfg,
            &ec,
            w,
            &vram,
            ctx,
            ub,
            super::KvAlign::NONE,
            f16.0,
            f16.1,
        )
    };
    assert!(
        fits(exact),
        "a session that exactly fills the ceiling is resident"
    );
    assert!(
        !fits(exact + 1),
        "one byte PAST the guard's ceiling must not be placed resident"
    );
    assert!(
        exact + 1 + kv_and_act <= vram.available,
        "…and that byte is one the raw free figure would have accepted, which is the bug"
    );

    // Streaming budget: exhausted at the ceiling, and it never offers the guard's headroom.
    // A streamed session also prefills layer-major, whose whole-prompt residual stream is
    // allocated AFTER the arenas out of the same VRAM — so the budget holds that back, beside
    // the upload staging and the post-load re-clamp's reserve.
    let lm = super::layer_major_act_bytes(&cfg, ctx, ub);
    assert!(
        lm > 0,
        "the layer-major term must be a real subtraction here"
    );
    let staging = 16 << 20;
    let reserve = super::POST_KV_DEVICE_RESERVE;
    let budget = |w: u64| {
        super::dense_stream_budget_at(
            &cfg,
            &ec,
            w,
            staging,
            &vram,
            ctx,
            ub,
            super::KvAlign::NONE,
            f16.0,
            f16.1,
        )
    };
    assert_eq!(
        budget(exact),
        0,
        "nothing left to stream into at the ceiling"
    );
    assert_eq!(
        budget(exact - (1 << 30)),
        super::net_of_preload_weight_overhead(
            (1 << 30) - lm - staging - reserve,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
        ),
        "and it is exactly the room below the ceiling less the residual stream, the upload \
         staging and the re-clamp's reserve, net of the pre-load weight/driver overhead, not \
         the free figure"
    );
    // Forcing chunk-major back on gives those bytes to the arena, which is the knob's point.
    let chunk_major = EngineConfig {
        paging: infr_core::config::PagingCfg {
            layer_major: Some(false),
            ..ec.paging.clone()
        },
        ..ec.clone()
    };
    assert_eq!(
        super::dense_stream_budget_at(
            &cfg,
            &chunk_major,
            exact - (1 << 30),
            staging,
            &vram,
            ctx,
            ub,
            super::KvAlign::NONE,
            f16.0,
            f16.1
        ),
        super::net_of_preload_weight_overhead(
            (1 << 30) - staging - reserve,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
        ),
        "paging.layer_major = false takes the residual-stream reserve back off the budget"
    );

    // MoE expert placement: same ceiling, minus the resident weights, the staging ring, the
    // post-load re-clamp's reserve and the activation reserve it is handed, net of the
    // pre-load weight/driver overhead.
    let act = 1 << 30;
    let held = super::POST_KV_DEVICE_RESERVE;
    assert_eq!(
        super::moe_expert_budget(&vram, 0, 0, 0, act),
        Some(super::net_of_preload_weight_overhead(
            xtx_room() - held - act,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
        ))
    );
    assert_eq!(
        super::moe_expert_budget(&vram, 0, 1 << 20, 0, act),
        Some(super::net_of_preload_weight_overhead(
            xtx_room() - held - (1 << 20) - act,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
        )),
        "the upload staging is held back beside the weights"
    );
    assert_eq!(
        super::moe_expert_budget(&vram, xtx_room() - held, 0, 0, act),
        Some(0)
    );
    assert_eq!(
        super::moe_expert_budget(&vram, xtx_room() - held + 1, 0, 0, act),
        None,
        "a resident half past the ceiling (staging and reserve included) is a hard error, \
         not a 256 MiB overdraft"
    );
    assert!(
        xtx_room() < vram.available,
        "…again a case the raw free figure would have waved through"
    );
}

/// A forced layer-major prefill holds the whole prompt's residual stream beside the reserve, so
/// the context fit prices it: the same budget admits a shorter context with it forced than
/// with the order left to placement, and exactly the context whose cache, reserve and stream
/// fit.
#[test]
fn a_forced_layer_major_prefill_admits_a_shorter_context() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let free = EngineConfig::default();
    let mut forced = EngineConfig::default();
    forced.paging.layer_major = Some(true);
    let (budget, ub) = (8u64 << 30, 512usize);
    let (k, v) = (DType::F16, DType::F16);
    let align = super::KvAlign::NONE;
    let fit = |ec: &EngineConfig| {
        super::kv_fit_ctx_in_budget(&cfg, ec, budget, &[ub], false, align, k, v).expect("attention")
    };
    let (unforced, layer_major) = (fit(&free), fit(&forced));
    assert!(layer_major < unforced, "{layer_major} !< {unforced}");
    let ring = super::placement_ring(&cfg, &forced, k, v);
    let need = |ctx| {
        super::kv_bytes_estimate_fmt(&cfg, ctx, ring, ub, align, k, v)
            + super::dense_act_reserve_at(&cfg, ctx, ub)
            + super::layer_major_act_bytes(&cfg, ctx, ub)
    };
    assert!(need(layer_major) <= budget && need(layer_major + 1) > budget);
}

/// The streamed fit's rung is the chunk its grant prices. With a room that holds a window at
/// the shortest rung but not at the session's chunk, the fit must report that rung
/// ([`super::dense_stream_fit_rung`], pinned by `streamed_preload_fit`) — pricing the chunk
/// without the pin leaves the arenas below their floor.
#[test]
fn the_streamed_fit_pins_the_chunk_its_grant_prices() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 4,
        n_head: 32,
        n_kv: 4,
        head_dim: 128,
        n_embd: 2048,
        n_ff: 1024,
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    let vram = infr_vulkan::VramInfo {
        total: 5 << 30,
        available: 5 << 30,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let ub = super::ubatch_rows(&ec);
    let short = *super::ubatch_candidates(&ec).last().expect("a ladder");
    assert!(short < ub, "the ladder must be able to disagree");
    // One streamable pool: its floor is two of its slots and its ring is the pager's 256 MiB.
    let pools = vec![(DType::F16, 4 << 20, 8)];
    let floor = super::dense_stream_floor(&pools);
    let max_slot = super::dense_stream_max_slot(&pools);
    let ring = super::pager_ring_over(floor, ec.paging.ring, max_slot);
    let staging = 128 << 20;
    let driver = super::POST_KV_DEVICE_RESERVE;
    // A window's terms at a rung: KV cache + activation reserve + layer-major residual stream.
    let ctx = 4096usize;
    let terms_at = |ubatch: usize| {
        super::kv_bytes_estimate_fmt(
            &cfg,
            ctx,
            super::placement_ring(&cfg, &ec, DType::F16, DType::F16),
            ubatch,
            align,
            DType::F16,
            DType::F16,
        ) + super::dense_act_reserve_at(&cfg, ctx, ubatch)
            + super::stream_layer_major_bytes(&cfg, &ec, ctx, ubatch)
    };
    let (req_short, req_chunk) = (terms_at(short), terms_at(ub));
    assert!(
        req_chunk - req_short > floor + ring,
        "the rungs must disagree by more than the {floor}-byte floor + {ring}-byte ring \
         ({req_chunk} vs {req_short})"
    );
    // The room the fit leaves is exactly what the shortest rung needs, no more.
    let held = vram.alloc_room() - req_short;
    let stream_cost =
        super::with_preload_weight_overhead(floor + ring, infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP);
    assert!(
        held > stream_cost + staging + driver,
        "the test's resident half must be a real footprint"
    );
    let resident = held - stream_cost - staging - driver;
    let fit = super::dense_stream_fit_ctx(&cfg, &ec, held, &vram, align, DType::F16, DType::F16)
        .expect("an attention model");
    assert_eq!(
        fit, ctx,
        "the window fits at the shortest rung, and only there"
    );
    let rung =
        super::dense_stream_fit_rung(&cfg, &ec, held, fit, &vram, align, DType::F16, DType::F16)
            .expect("the fit holds at a rung");
    assert_eq!(rung, short, "the fit's own rung");
    // Pricing that rung leaves exactly the floor and the ring the fit held back.
    let grant = super::dense_stream_budget_at(
        &cfg,
        &ec,
        resident,
        staging,
        &vram,
        fit,
        rung,
        align,
        DType::F16,
        DType::F16,
    );
    assert_eq!(grant, floor + ring, "the grant at the fit's rung");
    let ring_grant = super::pager_ring_bytes(grant, ec.paging.ring, max_slot);
    assert_eq!(grant - ring_grant, floor, "the arenas keep their floor");
    // Pricing the session's chunk instead — what placement would price without the pin —
    // overdraws the grant whole: the fit's floors less the chunk's extra activation, which
    // saturates to nothing.
    let chunk_grant = super::dense_stream_budget_at(
        &cfg,
        &ec,
        resident,
        staging,
        &vram,
        fit,
        ub,
        align,
        DType::F16,
        DType::F16,
    );
    assert_eq!(
        chunk_grant, 0,
        "pricing the {ub}-row chunk grants {chunk_grant}, not nothing against the \
         {floor}-byte floor + {ring}-byte ring"
    );
}

/// [`super::pin_streamed_fit_rung`] pins the rung of the window the session SERVES, not of the
/// raw fit: when the fit holds more than `want`, [`super::post_load_ctx`] serves `want`, whose
/// room admits a TALLER rung. Pinning the raw fit's shorter rung (often the 128-row floor)
/// would pin away the streaming sweep's own choice and cost prefill throughput. The pin is the
/// assertion's own state, so deleting it or passing the raw `fit` fails this test.
#[test]
fn the_streamed_fit_pins_the_served_windows_rung() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 4,
        n_head: 32,
        n_kv: 4,
        head_dim: 128,
        n_embd: 2048,
        n_ff: 1024,
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    let vram = infr_vulkan::VramInfo {
        total: 5 << 30,
        available: 5 << 30,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let ub = super::ubatch_rows(&ec);
    assert_eq!(ub, 1024, "the default chunk");
    let terms_at = |ctx: usize, ubatch: usize| {
        super::kv_bytes_estimate_fmt(
            &cfg,
            ctx,
            super::placement_ring(&cfg, &ec, DType::F16, DType::F16),
            ubatch,
            align,
            DType::F16,
            DType::F16,
        ) + super::dense_act_reserve_at(&cfg, ctx, ubatch)
            + super::stream_layer_major_bytes(&cfg, &ec, ctx, ubatch)
    };
    // A room that holds `want` at 512 rows and not at the session's chunk, and a fit above
    // `want` that only holds at a shorter rung still.
    let (want, fit) = (2048usize, 4096usize);
    assert!(fit > want, "the shape must make the fit exceed the window");
    let held = vram.alloc_room() - terms_at(want, 512);
    let want_rung =
        super::dense_stream_fit_rung(&cfg, &ec, held, want, &vram, align, DType::F16, DType::F16)
            .expect("the served window holds at a rung");
    assert_eq!(want_rung, 512, "the rung the served window admits");
    let fit_rung =
        super::dense_stream_fit_rung(&cfg, &ec, held, fit, &vram, align, DType::F16, DType::F16)
            .expect("the fit holds at a shorter rung");
    assert!(
        fit_rung < want_rung,
        "the shape must make the rungs disagree ({fit_rung} vs {want_rung})"
    );
    assert_ne!(
        want_rung, ub,
        "the pinned rung must differ from the default, or a deleted pin would pass"
    );
    assert_eq!(
        super::pin_streamed_fit_rung(
            &cfg,
            &ec,
            held,
            fit,
            want,
            &vram,
            align,
            DType::F16,
            DType::F16,
        ),
        Some(want_rung),
        "the served window's rung, not the raw fit's {fit_rung}"
    );
    assert_eq!(
        super::ubatch_rows(&ec),
        want_rung,
        "the served window's rung is the one pinned"
    );
}

/// Placement's streaming budget and the streamed default-context fit hold back the same bytes,
/// so a window the fit admits is one the post-load re-clamp keeps: at the fitted context the
/// grant, less the ring the pager allocates, still holds the pools' slot floor. Before the
/// alignment the budget priced the resident half at its raw footprint, omitted the upload
/// staging and the re-clamp's reserve, and took only `ring_bytes` of the ring — so it spent
/// bytes the fit had kept, and a pool slot wider than half the configured ring made the pager
/// allocate more ring than the budget had subtracted.
#[test]
fn the_streaming_budget_leaves_the_fitted_context_its_room() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = Config {
        n_layer: 4,
        n_head: 8,
        n_kv: 4,
        head_dim: 128,
        n_embd: 512,
        n_ff: 1024,
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let align = super::KvAlign::NONE;
    let vram = infr_vulkan::VramInfo {
        total: 8 << 30,
        available: 8 << 30,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    // The resident half and the stream arenas, as `dense_stream_resident_held` and
    // `dense_stream_load_held` price them; stated rather than estimated, so the room the fit
    // leaves is what a load committing exactly these bytes leaves.
    let resident = 1 << 30;
    let staging = 128 << 20;
    // One narrow and one wide pool. The wide slot exceeds half of what `ring_bytes` prices at
    // the arena floor, so the ring the pager allocates is two slots, not the configured
    // fraction.
    let pools = vec![(DType::Q4K, 32 << 20, 8), (DType::F16, 400 << 20, 2)];
    let floor = super::dense_stream_floor(&pools);
    let max_slot = super::dense_stream_max_slot(&pools);
    let ring = super::pager_ring_over(floor, ec.paging.ring, max_slot);
    assert_eq!(ring, 2 * max_slot, "the wide slot sets the ring");
    let configured = infr_core::pager::ring_bytes(floor, ec.paging.ring) as u64;
    assert!(
        ring > configured,
        "the widening is not exercised: {ring} vs a configured {configured}"
    );
    let held = resident
        + super::with_preload_weight_overhead(
            floor + ring,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        )
        + staging
        + super::POST_KV_DEVICE_RESERVE;
    let fit = super::dense_stream_fit_ctx(&cfg, &ec, held, &vram, align, DType::F16, DType::F16)
        .expect("an attention model");
    assert!(fit >= super::MIN_SESSION_CTX, "a fit of {fit} tokens");
    // The rung the fit priced, as `streamed_preload_fit` pins it.
    let rung =
        super::dense_stream_fit_rung(&cfg, &ec, held, fit, &vram, align, DType::F16, DType::F16)
            .expect("the fit holds at a rung");
    // The grant placement computes at the window the clamp opened.
    let grant = super::dense_stream_budget_at(
        &cfg,
        &ec,
        resident,
        staging,
        &vram,
        fit,
        rung,
        align,
        DType::F16,
        DType::F16,
    );
    // The pager spends it: its upload ring first, then the arenas down to their floor. A
    // grant below the ring plus the floor leaves the pager at that floor, as the MoE pager
    // does, and the re-clamp walks the ladder again.
    let ring_grant = super::pager_ring_bytes(grant, ec.paging.ring, max_slot);
    assert_eq!(
        ring_grant,
        2 * max_slot,
        "the pager allocates two wide slots at this grant, not the configured fraction"
    );
    assert!(
        grant.saturating_sub(ring_grant) >= floor,
        "the fit admitted {fit} tokens, but its {grant}-byte grant less a {ring_grant}-byte \
         ring leaves less than the {floor}-byte floor"
    );
    // A budget priced with the configured ring, unwidened, differs at this grant.
    let unwidened = infr_core::pager::ring_bytes(grant, ec.paging.ring) as u64;
    assert!(
        unwidened < ring_grant,
        "a stale budget would not differ here: {unwidened} vs {ring_grant}"
    );
    let streamed_total = grant.max(floor + ring_grant);
    // What the re-clamp measures with those resident, less its own reserve.
    let budget =
        vram.alloc_room() - resident - staging - streamed_total - super::POST_KV_DEVICE_RESERVE;
    let served = super::kv_fit_ctx_in_budget(
        &cfg,
        &ec,
        budget,
        &super::ubatch_candidates(&ec),
        false,
        align,
        DType::F16,
        DType::F16,
    )
    .expect("an attention model");
    assert!(
        served >= fit,
        "the fit admitted {fit} tokens, the re-clamp keeps {served}: the streaming budget \
         spent the room the fit reserved for the cache"
    );
}

/// `with_preload_weight_overhead` and `net_of_preload_weight_overhead` are exact inverses at
/// the byte: every allocation `x` round-trips through `net(with(x)) == x`, one byte less never
/// admits `x`, and `with(net(b)) <= b` never exceeds the raw budget.
#[test]
fn preload_weight_overhead_and_net_budget_are_exact_inverses() {
    let mut samples: Vec<u64> = (0..=64).collect();
    samples.extend([
        1 << 20,
        (1 << 20) + 1,
        (1 << 20) + 13,
        128 << 20,
        1 << 30,
        16_350 * (1 << 20),
        17_340 * (1 << 20),
    ]);
    // The generic 2%, a sub-percent share, the share nothing is added at, and the whole.
    for bp in [infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP, 8, 80, 0, 10_000] {
        for &x in &samples {
            let gross = super::with_preload_weight_overhead(x, bp);
            assert_eq!(
                super::net_of_preload_weight_overhead(gross, bp),
                x,
                "round-trip failed for x={x} bp={bp} (gross={gross})"
            );
            if x > 0 {
                assert!(
                    super::net_of_preload_weight_overhead(gross - 1, bp) < x,
                    "one byte short of gross={gross} still admitted x={x} at bp={bp}"
                );
            }
            assert!(
                super::with_preload_weight_overhead(
                    super::net_of_preload_weight_overhead(x, bp),
                    bp
                ) <= x,
                "net budget {x} overdrew itself when overhead was added back at bp={bp}"
            );
        }
    }
    // 2% of a byte count is `ceil(bytes / 50)`, as before the share was a setting.
    for x in [0u64, 1, 25, 26, 51, 1 << 30] {
        assert_eq!(
            super::preload_weight_overhead(x, infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP),
            x.div_ceil(50)
        );
    }
    // A share below one percent is exact: 8 parts per ten thousand of 396,061,696 bytes.
    assert_eq!(super::preload_weight_overhead(396_061_696, 8), 316_850);
    assert_eq!(super::preload_weight_overhead(396_061_696, 0), 0);
}

/// A dense pool's slot floor is two slots where it has the blocks for them (so the next block's
/// upload overlaps the previous block's dispatch) and one otherwise; the floor total is that per
/// pool, in bytes, and never more than the pools' own bytes. The exact value separates it from
/// a one-slot-per-pool floor (which would serialize the pool) and from a whole-pool arena.
#[test]
fn dense_pool_floor_is_two_slots_per_pool() {
    const MIB: usize = 1 << 20;
    // A seven-block pool, a single-block one (`2.min(1)` is why the one-slot case exists), and
    // a two-block one whose stride makes its two slots the largest term.
    let pools = vec![
        (DType::Q4K, 3 * MIB, 7),
        (DType::F16, 5 * MIB, 1),
        (DType::Q8_0, 9 * MIB, 2),
    ];
    assert_eq!(
        super::dense_stream_floor(&pools),
        (2 * 3 * MIB + 5 * MIB + 2 * 9 * MIB) as u64
    );
    let total: u64 = pools.iter().map(|&(_, s, nb)| (s * nb) as u64).sum();
    assert!(
        super::dense_stream_floor(&pools) <= total,
        "the floor is a lower bound on the pool bytes"
    );
    assert_eq!(
        super::dense_stream_floor(&[]),
        0,
        "a model with no streamable group has no arena to floor"
    );
    // One slot per pool, and every block resident, are both different from the value above.
    assert_ne!(
        super::dense_stream_floor(&pools),
        (3 * MIB + 5 * MIB + 9 * MIB) as u64
    );
    assert_ne!(
        super::dense_stream_floor(&pools),
        (7 * 3 * MIB + 5 * MIB + 2 * 9 * MIB) as u64
    );
}

/// `dense_stream_max_slot` is the LARGEST pool stride — the value `DensePagerSession::new`
/// floors each of its ring's two halves at — not the first, the last, or a sum; 0 with no pools.
#[test]
fn dense_max_slot_is_the_largest_pool_stride() {
    const MIB: usize = 1 << 20;
    let pools = vec![
        (DType::F16, 3 * MIB, 4),
        (DType::Q8_0, 7 * MIB, 2),
        (DType::Q4K, 5 * MIB, 7),
    ];
    assert_eq!(super::dense_stream_max_slot(&pools), (7 * MIB) as u64);
    assert_eq!(super::dense_stream_max_slot(&[]), 0);
    // The first and the last pool's strides are both different from the max.
    assert_ne!(super::dense_stream_max_slot(&pools), (3 * MIB) as u64);
    assert_ne!(super::dense_stream_max_slot(&pools), (5 * MIB) as u64);
    // A pool wider than every other one alone sets it.
    assert_eq!(
        super::dense_stream_max_slot(&[(DType::F32, 4, 1), (DType::F16, 64, 1)]),
        64
    );
}

/// Pools key on `(dtype, stride)`: equal strides of one dtype share a pool in first-seen order
/// and take block ids in layer order, while another stride opens its own pool.
#[test]
fn dense_pools_share_a_pool_per_dtype_and_stride() {
    let group = |dtype: DType, raw: usize| super::DenseStreamGroup {
        comps: vec!["blk.0.ffn_down.weight".to_string()],
        dtype,
        raw,
    };
    let groups = vec![
        group(DType::F16, 4096),
        group(DType::F16, 8192),
        group(DType::F16, 4096),
    ];
    let stride = infr_vulkan::linear::dense_stream_slot_stride;
    let pools = super::dense_stream_pools(&groups);
    assert_eq!(
        pools,
        vec![
            (DType::F16, stride(DType::F16, 4096), 2),
            (DType::F16, stride(DType::F16, 8192), 1),
        ],
        "equal strides share a pool, first-seen order keeps the ids stable"
    );
    assert_eq!(
        super::dense_stream_plan(&groups, &pools),
        vec![(0, 0), (1, 0), (0, 1)],
        "block ids run in layer order within each pool"
    );
}

/// `dense_stream_pool_slots` reserves every pool's floor before splitting excess, so
/// heterogeneous pools never overshoot `budget` when `budget >= dense_stream_floor(pools)`.
#[test]
fn dense_stream_pool_slots_reserves_floors_before_sharing_excess() {
    const MIB: usize = 1 << 20;
    // Small-stride/many-block pool beside a large-stride/few-block pool: a naive proportional
    // split followed by clamping up to the floor gives the small pool >10 slots and overshoots
    // a tight budget.
    let pools = vec![(DType::Q4K, MIB, 20), (DType::Q6K, 10 * MIB, 2)];
    let floor = super::dense_stream_floor(&pools);
    assert_eq!(floor, (22 * MIB) as u64);

    for budget in [floor, floor + 3 * MIB as u64, (40 * MIB) as u64] {
        let slots = super::dense_stream_pool_slots(&pools, budget);
        let alloc: u64 = pools
            .iter()
            .zip(&slots)
            .map(|(&(_, stride, nb), &n)| {
                assert!(n >= super::dense_stream_floor_slots(nb) && n <= nb);
                (stride * n) as u64
            })
            .sum();
        assert!(
            alloc <= budget,
            "budget {budget}: floor-first split allocated {alloc} > {budget} ({slots:?})"
        );
    }
}

/// **Drift guard, the rung half.** The shared `ubatch_candidates` ladder exists so
/// the context-fit math and the placement sweep settle on the SAME prefill chunk. They only do
/// while both budget against the same ceiling: a sweep on `vram.available` beside fit math on
/// `alloc_room()` would validate a context at one rung and place it at a taller one. Re-derives the
/// expected rung from the primitives — weights + KV + reserve against `xtx_room()` — rather than
/// from the function under test.
#[test]
fn fit_math_and_placement_pick_the_same_rung() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let ec = EngineConfig::default();
    let vram = xtx(XTX_FREE);
    let (k, v) = (DType::F16, DType::F16);
    let cands = super::ubatch_candidates(&ec);
    let need = |ctx: usize, ub: usize| {
        GEMMA3_12B_WEIGHTS
            + super::kv_bytes_estimate_fmt(&cfg, ctx, true, ub, super::KvAlign::NONE, k, v)
            + super::dense_act_reserve_at(&cfg, ctx, ub)
    };
    let expect_rung = |ctx: usize| {
        cands
            .iter()
            .copied()
            .find(|&ub| need(ctx, ub) <= xtx_room())
    };

    // A shape where the ladder is genuinely WALKED — otherwise "they agree" would be satisfied
    // by both picking the default rung and the guard would prove nothing. Derived, not
    // hardcoded: the heaviest weights that still fit at the 512-row rung, which by construction
    // cannot fit at 1024. (gemma-3-12b @131072 itself needs no shorter rung: the measured reserve
    // is small enough that the default chunk holds it, so the agreement is checked here and the
    // trained-window outcome in `kv_fit_walks_the_placement_chunk_ladder_gemma3_12b`.)
    let want = cfg.n_ctx_train;
    let heavy = xtx_room()
        - super::kv_bytes_estimate_fmt(&cfg, want, true, 512, super::KvAlign::NONE, k, v)
        - super::dense_act_reserve_at(&cfg, want, 512);
    let need_heavy = |ub: usize| {
        heavy
            + super::kv_bytes_estimate_fmt(&cfg, want, true, ub, super::KvAlign::NONE, k, v)
            + super::dense_act_reserve_at(&cfg, want, ub)
    };
    assert!(need_heavy(1024) > xtx_room(), "the default chunk must miss");
    assert!(
        need_heavy(512) <= xtx_room(),
        "…and the 512-row rung must save it"
    );
    assert_eq!(
        super::dense_resident_rung(&cfg, &ec, heavy, &vram, want, super::KvAlign::NONE, k, v),
        Some(512),
        "placement must settle on the rung the fit math priced"
    );

    // And at the exact boundary the fit math hands out: placement takes it resident, and one
    // token past it neither of them accepts.
    let fit = super::kv_fit_ctx_for(
        &cfg,
        &ec,
        GEMMA3_12B_WEIGHTS,
        &vram,
        super::KvAlign::NONE,
        k,
        v,
    )
    .expect("has KV");
    assert_eq!(
        super::dense_resident_rung(
            &cfg,
            &ec,
            GEMMA3_12B_WEIGHTS,
            &vram,
            fit,
            super::KvAlign::NONE,
            k,
            v
        ),
        expect_rung(fit),
    );
    assert!(
        super::dense_resident_rung(
            &cfg,
            &ec,
            GEMMA3_12B_WEIGHTS,
            &vram,
            fit,
            super::KvAlign::NONE,
            k,
            v
        )
        .is_some(),
        "the advertised context must be one placement can hold resident"
    );
    assert_eq!(
        super::dense_resident_rung(
            &cfg,
            &ec,
            GEMMA3_12B_WEIGHTS,
            &vram,
            fit + 1,
            super::KvAlign::NONE,
            k,
            v
        ),
        None,
        "one token past the advertised context must miss at EVERY rung — a placement that \
         still says yes here is budgeting against a wider ceiling than the fit math"
    );
}

/// The arena floor's rounding goes the safe way: never above what the arena's first-fit
/// placement commits for the same units in any order (a fit priced with it never counts memory
/// the arena will not commit for them), never below the units' own rounded bytes, and equal to
/// the placement where the shared blocks pack whole — with the arena's blocks at their usual
/// floor and on a device whose `maxMemoryAllocationSize` caps them below it.
///
/// `first_fit` is a hand copy of `VulkanBackend::bda_weight_alloc`'s placement, cap included,
/// so a change there is not seen here; the GPU test `arena_commits_its_floor_for_a_model`
/// compares the floor with the real arena's blocks.
/// The pre-load fit prices a native EXL3 model as the runner uploads it: each linear unfused,
/// as its trellis and its two sign vectors, one scratch of the largest `W_hat` beside them, the
/// head dense. The dense modes keep the fused gate/up unit and price the dense weight.
#[test]
fn upload_units_price_native_exl3_as_it_is_uploaded() {
    let t = |name: &str, dtype, shape: &[usize], nbytes| infr_core::TensorInfo {
        name: name.into(),
        shape: shape.to_vec(),
        dtype,
        offset: 0,
        nbytes,
    };
    let tensors = vec![
        t(
            "blk.0.ffn_gate.weight",
            infr_core::DType::Exl3,
            &[256, 512],
            3 * 16384,
        ),
        t(
            "blk.0.ffn_up.weight",
            infr_core::DType::Exl3,
            &[256, 512],
            3 * 16384,
        ),
        t(
            "output.weight",
            infr_core::DType::Exl3,
            &[256, 1000],
            3 * 32000,
        ),
    ];
    let mut native = super::upload_units_of_tensors(
        &tensors,
        false,
        false,
        false,
        infr_core::Exl3Weights::Native,
        |_| true,
    );
    native.sort_unstable();
    let (trellis, sign_in, sign_out) = (3 * 16384, 256 * 4, 512 * 4);
    let mut want = vec![
        trellis,
        sign_in,
        sign_out,
        trellis,
        sign_in,
        sign_out,       // gate, up
        256 * 1000 * 2, // the head, dense F16
        256 * 512 * 2,  // one scratch
    ];
    want.sort_unstable();
    assert_eq!(native, want);
    // Dense, with gate and up fused into one unit and the trellises priced as dense weights.
    let mut dense = super::upload_units_of_tensors(
        &tensors,
        false,
        true,
        false,
        infr_core::Exl3Weights::DenseF16,
        |_| true,
    );
    dense.sort_unstable();
    assert_eq!(dense, vec![256 * 1000 * 2, 2 * 256 * 512 * 2]);
    // Only the kept tensors count, the scratch included.
    let only_head = super::upload_units_of_tensors(
        &tensors,
        false,
        false,
        false,
        infr_core::Exl3Weights::Native,
        |n| n == "output.weight",
    );
    assert_eq!(only_head, vec![256 * 1000 * 2]);
}

#[test]
fn weight_arena_floor_is_a_lower_bound_on_first_fit() {
    let mib = 1u64 << 20;
    // The arena's block floor (`BDA_BLOCK_MIN`), and the device caps tried: none that binds,
    // and one below the floor.
    let block_floor = 64 * mib;
    for max_alloc in [4096 * mib, 48 * mib] {
        let cost = infr_vulkan::WeightLoadCost {
            align: 256,
            block_min: block_floor.min(max_alloc),
            staging: 0,
        };
        let round = |u: u64| u.max(1).next_multiple_of(cost.align);
        // First-fit over every open block; when none has room, a new block of
        // `max(unit, block floor)` bytes capped at `max_alloc` (a unit past the cap is an
        // error there, and none is generated here).
        let first_fit = |units: &[u64]| -> u64 {
            let mut blocks: Vec<(u64, u64)> = Vec::new(); // (size, cursor)
            for &u in units {
                let want = round(u);
                let size = want.max(block_floor).min(max_alloc);
                assert!(want <= size, "a unit past the device's cap");
                match blocks
                    .iter_mut()
                    .find(|(size, cursor)| *cursor + want <= *size)
                {
                    Some((_, cursor)) => *cursor += want,
                    None => blocks.push((size, want)),
                }
            }
            blocks.iter().map(|&(size, _)| size).sum()
        };
        let packed = [16 * mib, 16 * mib, 100 * mib, 16 * mib, 16 * mib];
        if max_alloc >= 100 * mib {
            // Packs whole: four 16 MiB units share one block, a 100 MiB unit has its own.
            assert_eq!(super::weight_arena_floor(&packed, cost), first_fit(&packed));
            assert_eq!(super::weight_arena_floor(&packed, cost), 164 * mib);
            // A unit of exactly one block is whole, one alignment step less is shared, and a
            // unit is rounded up before it is classed.
            assert_eq!(super::weight_arena_floor(&[64 * mib], cost), 64 * mib);
            assert_eq!(
                super::weight_arena_floor(&[64 * mib - 256, 1], cost),
                64 * mib
            );
            assert_eq!(
                super::weight_arena_floor(&[64 * mib - 1, 1], cost),
                128 * mib
            );
            assert_eq!(super::weight_arena_floor(&[3], cost), 64 * mib);
        } else {
            // Capped: three 16 MiB units fill one 48 MiB block, the fourth opens another.
            let capped = [16 * mib; 4];
            assert_eq!(super::weight_arena_floor(&capped, cost), first_fit(&capped));
            assert_eq!(super::weight_arena_floor(&capped, cost), 96 * mib);
            assert_eq!(super::weight_arena_floor(&[3], cost), 48 * mib);
        }
        let big = (max_alloc - block_floor.min(max_alloc)).min(200 * mib) + 1;
        for seed in 0..64u64 {
            let units: Vec<u64> = (0..40)
                .map(|i| {
                    let r = infr_testkit::gguf::splitmix64(seed * 1000 + i);
                    match r % 4 {
                        0 => cost.block_min + r % big,
                        _ => 1 + r % (cost.block_min * 5 / 8),
                    }
                })
                .collect();
            let floor = super::weight_arena_floor(&units, cost);
            assert!(
                floor <= first_fit(&units),
                "cap {max_alloc}, seed {seed}: floor {floor} above first-fit {}",
                first_fit(&units)
            );
            let rounded: u64 = units.iter().map(|&u| round(u)).sum();
            assert!(
                floor >= rounded,
                "cap {max_alloc}, seed {seed}: floor {floor} below the units' {rounded}"
            );
        }
    }
}

// ── a hybrid whose weights stream, and the KV cache it asks for ──────────────────────────
//
// Qwen3.8-27B Q4_K_M's shape: recurrent layers beside an attention layer in every fourth,
// whose resident weights leave the arena's blocks part empty.

fn hybrid_config() -> Config {
    Config {
        n_layer: 64,
        n_head: 24,
        n_kv: 4,
        head_dim: 256,
        n_embd: 5120,
        n_ff: 17408,
        vocab: 248_320,
        n_ctx_train: 262_144,
        qwen35: true,
        full_attn_interval: 4,
        ssm_d_conv: 4,
        ssm_d_inner: 6144,
        ssm_d_state: 128,
        ssm_n_group: 16,
        ssm_dt_rank: 48,
        ..Default::default()
    }
}

/// The bytes of a Q8_0 and of a Q4_K matrix of `a` by `b` elements.
fn q8(a: u64, b: u64) -> u64 {
    a * b / 32 * 34
}

fn q4k(a: u64, b: u64) -> u64 {
    a * b / 256 * 144
}

/// The upload units of the weights that stay resident, in upload order: per layer the norms and
/// a recurrent layer's mixer, then the model-wide weights.
fn hybrid_resident_units() -> Vec<u64> {
    let norm = 5120 * 4;
    let mut units = Vec::new();
    for l in 0..64 {
        units.push(norm);
        if l % 4 != 3 {
            units.extend([
                q8(5120, 12288),
                q8(5120, 4096),
                4 * 10240 * 4,
                q8(5120, 48),
                q8(5120, 48),
                192,
                192,
                512,
                q8(6144, 5120),
            ]);
        } else {
            units.extend([1024, 1024]);
        }
        units.push(norm);
    }
    units.extend([norm, q8(5120, 248_320), q4k(5120, 248_320)]);
    units
}

/// The per-layer groups that stream, in layer order.
fn hybrid_groups() -> Vec<super::DenseStreamGroup> {
    let mut groups = Vec::new();
    for l in 0..64 {
        let mut group = |name: &str, dtype, raw: u64| {
            groups.push(super::DenseStreamGroup {
                comps: vec![format!("blk.{l}.{name}")],
                dtype,
                raw: raw as usize,
            });
        };
        if l % 4 == 3 {
            group("attn_q.weight", DType::Q8_0, q8(5120, 12288));
            group("attn_k.weight", DType::Q8_0, q8(5120, 1024));
            group("attn_v.weight", DType::Q8_0, q8(5120, 1024));
            group("attn_output.weight", DType::Q8_0, q8(6144, 5120));
        }
        group("ffn_gate.weight", DType::Q4K, q4k(5120, 2 * 17408));
        group("ffn_down.weight", DType::Q4K, q4k(17408, 5120));
    }
    groups
}

const HYBRID_COST: infr_vulkan::WeightLoadCost = infr_vulkan::WeightLoadCost {
    align: 256,
    block_min: 64 << 20,
    staging: 0,
};

/// A 16 GB card's snapshot with nothing of this process on it.
fn hybrid_vram() -> infr_vulkan::VramInfo {
    infr_vulkan::VramInfo {
        total: 17_095_000_000,
        available: 16_717_000_000,
        live: true,
        ..Default::default()
    }
}

/// What the streamed default-context fit holds back for the load, as `dense_stream_load_held`
/// prices it.
fn hybrid_held(vram: &infr_vulkan::VramInfo) -> u64 {
    let pools = super::dense_stream_pools(&hybrid_groups());
    let floor = super::dense_stream_floor(&pools);
    let max_slot = super::dense_stream_max_slot(&pools);
    let ring = super::pager_ring_vram_over(floor, None, max_slot, u64::MAX, false);
    super::weight_arena_price(
        &hybrid_resident_units(),
        HYBRID_COST,
        vram.weight_overhead_bp,
    ) + super::with_preload_weight_overhead(floor + ring, vram.weight_overhead_bp)
        + vram.post_kv_reserve
}

/// The resident weights, the arenas and the ring a session of `want` tokens takes, as the load
/// commits them: the weights by the arena's placement rule, the pools at the slots placement's
/// budget grants.
fn hybrid_load(ec: &EngineConfig, want: usize, resident_price: u64) -> (u64, u64, bool) {
    let cfg = hybrid_config();
    let vram = hybrid_vram();
    let groups = hybrid_groups();
    let pools = super::dense_stream_pools(&groups);
    let params = super::DenseStreamParams {
        vram,
        kv_k: DType::F16,
        kv_v: DType::F16,
        total: 19_400_000_000,
        stream_floor: super::dense_stream_floor(&pools),
        max_slot: super::dense_stream_max_slot(&pools),
        staging_vram_cap: u64::MAX,
        staging_ring_doubled: false,
        resident_weights: resident_price,
        staging: 0,
        spill_armed: true,
    };
    let (budget, spills) = super::decide_dense_stream_budget(
        &cfg,
        ec,
        want,
        super::KvAlign::NONE,
        &params,
        &groups,
        false,
    );
    let budget = budget.expect("the weights do not fit, so they stream");
    let ring = super::pager_ring_bytes(budget, None, params.max_slot);
    let slots = super::dense_stream_pool_slots(&pools, budget.saturating_sub(ring));
    let arenas: u64 = pools
        .iter()
        .zip(&slots)
        .map(|(&(_, stride, _), &n)| (stride * n) as u64)
        .sum();
    let weights = HYBRID_COST.arena_bytes(hybrid_resident_units());
    (weights + arenas + ring, arenas, spills)
}

/// The KV cache of the context asked for is charged before the block cache takes the rest, for
/// a window the user set and for one a library caller sized for its own session: at a small, a
/// middle and the default context, the re-clamp keeps the whole window in device memory, and
/// the weights, the arenas, the ring and everything the run needs after them fit the device.
#[test]
fn a_streamed_hybrid_gives_up_blocks_before_its_kv_cache() {
    let cfg = hybrid_config();
    let vram = hybrid_vram();
    let price = super::weight_arena_price(
        &hybrid_resident_units(),
        HYBRID_COST,
        vram.weight_overhead_bp,
    );
    let default = {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        super::dense_stream_fit_ctx(
            &cfg,
            &EngineConfig::default(),
            hybrid_held(&vram),
            &vram,
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        )
        .expect("an attention model")
    };
    assert!(default > 8192, "a default of {default} tokens");
    let mut arenas_at = Vec::new();
    for want in [2304, 4096, 8192, default] {
        for explicit in [true, false] {
            let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
            let mut ec = EngineConfig::default();
            ec.device.ctx = explicit.then_some(infr_core::SizeSpec::Bytes(want as u64));
            let (load, arenas, spills) = hybrid_load(&ec, want, price);
            assert!(!spills, "{want}: the streaming budget spilled the cache");
            let room = vram.alloc_room() - load;
            let live = super::reclamp_ctx_with_host(
                &RoomOnly::streaming(room).armed(true),
                &cfg,
                &ec,
                want,
                DType::F16,
                DType::F16,
                Some(1 << 40),
            )
            .expect("reclamp");
            assert_eq!(
                (live.ctx, live.spilled),
                (want, false),
                "explicit {explicit}: {want} tokens in {room} bytes after the load"
            );
            let ub = super::ubatch_rows(&ec);
            let run = super::kv_bytes_estimate_fmt(
                &cfg,
                want,
                false,
                ub,
                super::KvAlign::NONE,
                DType::F16,
                DType::F16,
            ) + super::kv_spill_reserve(&cfg, &ec, want, ub, true, vram.post_kv_reserve);
            assert!(run <= room, "{want}: the run needs {run} of {room} bytes");
            arenas_at.push(arenas);
        }
    }
    assert!(
        arenas_at.windows(2).all(|w| w[1] <= w[0]) && arenas_at[0] > arenas_at[arenas_at.len() - 1],
        "the block cache gives way to a longer context: {arenas_at:?}"
    );
}

/// Where giving blocks up is not enough, a window the user set still spills, and a session
/// the device cannot serve at all is still refused.
#[test]
fn a_window_past_the_arena_floor_still_spills_or_is_refused() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = hybrid_config();
    let vram = hybrid_vram();
    let want = 100_000;
    let mut ec = EngineConfig::default();
    ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));
    let price = super::weight_arena_price(
        &hybrid_resident_units(),
        HYBRID_COST,
        vram.weight_overhead_bp,
    );
    let (load, _, spills) = hybrid_load(&ec, want, price);
    assert!(spills, "the streaming budget is the spilled cache's");
    let live = super::reclamp_ctx_with_host(
        &RoomOnly::streaming(vram.alloc_room() - load).armed(true),
        &cfg,
        &ec,
        want,
        DType::F16,
        DType::F16,
        Some(1 << 40),
    )
    .expect("reclamp");
    assert_eq!((live.ctx, live.spilled), (want, true));
    let refused = super::reclamp_ctx_with_host(
        &RoomOnly::streaming(super::POST_KV_DEVICE_RESERVE + (1 << 20)).armed(false),
        &cfg,
        &EngineConfig::default(),
        2304,
        DType::F16,
        DType::F16,
        Some(1 << 40),
    )
    .expect_err("nothing usable fits");
    assert!(
        format!("{refused}").contains("does not fit the device's free memory"),
        "{refused}"
    );
}

/// The re-clamp charges a session whose weights stream the layer-major residual its prefill
/// holds: room for the cache and the activations alone does not serve the window there, and
/// does where the weights are resident.
#[test]
fn the_reclamp_charges_a_streamed_session_its_layer_major_residual() {
    let cfg = hybrid_config();
    let want = 8192;
    for explicit in [true, false] {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut ec = EngineConfig::default();
        ec.device.ctx = explicit.then_some(infr_core::SizeSpec::Bytes(want as u64));
        ec.device.ubatch = Some(128);
        let without = super::kv_bytes_estimate_fmt(
            &cfg,
            want,
            false,
            128,
            super::KvAlign::NONE,
            DType::F16,
            DType::F16,
        ) + super::dense_act_reserve_at(&cfg, want, 128)
            + super::POST_KV_DEVICE_RESERVE;
        let reclamp = |be: RoomOnly| {
            super::reclamp_ctx_with_host(
                &be.armed(false),
                &cfg,
                &ec,
                want,
                DType::F16,
                DType::F16,
                Some(1 << 40),
            )
            .expect("reclamp")
        };
        assert_eq!(reclamp(RoomOnly::vulkan(without)).ctx, want);
        let streamed = reclamp(RoomOnly::streaming(without)).ctx;
        if explicit {
            assert_eq!(streamed, want, "a window the user set is never cut");
        } else {
            assert!(
                streamed < want,
                "{streamed} tokens served without the residual's room"
            );
        }
    }
}

/// The load is priced at what the arena's placement commits where that is more than the floor
/// and its share, and at the floor and share where it is not.
#[test]
fn a_weight_load_is_priced_at_no_less_than_the_arena_commits() {
    let bp = infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP;
    let gapped = hybrid_resident_units();
    let shared =
        super::with_preload_weight_overhead(super::weight_arena_floor(&gapped, HYBRID_COST), bp);
    let committed = HYBRID_COST.arena_bytes(gapped.iter().copied());
    assert!(committed > shared, "{committed} against {shared}");
    assert_eq!(
        super::weight_arena_price(&gapped, HYBRID_COST, bp),
        committed
    );
    let tidy = [256u64 << 20, 128 << 20];
    assert_eq!(
        super::weight_arena_price(&tidy, HYBRID_COST, bp),
        super::with_preload_weight_overhead(384 << 20, bp)
    );
}

/// A fused unit stands where its first component does, so the units keep the file's order, on
/// which the arena's price depends.
#[test]
fn a_fused_upload_unit_keeps_its_place_in_the_order() {
    let t = |name: &str, nbytes| infr_core::TensorInfo {
        name: name.into(),
        shape: vec![nbytes],
        dtype: infr_core::DType::F16,
        offset: 0,
        nbytes,
    };
    let tensors = [
        t("blk.0.ffn_gate.weight", 1000),
        t("blk.0.ffn_up.weight", 1000),
        t("blk.0.ssm_out.weight", 300),
        t("blk.1.ffn_gate.weight", 500),
        t("blk.1.ffn_up.weight", 500),
        t("output.weight", 72),
    ];
    let units = super::upload_units_of_tensors(
        &tensors,
        false,
        true,
        false,
        infr_core::Exl3Weights::Refused,
        |_| true,
    );
    assert_eq!(units, [2000, 300, 1000, 72]);
}
