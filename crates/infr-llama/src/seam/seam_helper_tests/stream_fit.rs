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
        super::moe_expert_budget(&vram, xtx_room() - held - act, 0, 0, act),
        Some(0)
    );
    assert_eq!(
        super::moe_expert_budget(&vram, xtx_room() - held - act + 1, 0, 0, act),
        None,
        "a resident half + activation reserve past the ceiling (staging and reserve included) is \
         a hard error, not a 256 MiB overdraft"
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
        super::kv_fit_ctx_in_budget(&cfg, ec, budget, &[ub], align, k, v).expect("attention")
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

/// The bytes of priced units, without the names they carry.
fn unit_bytes(units: Vec<(&str, u64)>) -> Vec<u64> {
    units.into_iter().map(|(_, bytes)| bytes).collect()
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
    let mut native = unit_bytes(super::upload_units_of_tensors(
        &tensors,
        &Config::default(),
        false,
        false,
        false,
        infr_core::Exl3Weights::Native,
        |_, _, _, _| false,
        |_| true,
    ));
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
    let mut dense = unit_bytes(super::upload_units_of_tensors(
        &tensors,
        &Config::default(),
        false,
        true,
        false,
        infr_core::Exl3Weights::DenseF16,
        |_, _, _, _| false,
        |_| true,
    ));
    dense.sort_unstable();
    assert_eq!(dense, vec![256 * 1000 * 2, 2 * 256 * 512 * 2]);
    // Only the kept tensors count, the scratch included.
    let only_head = unit_bytes(super::upload_units_of_tensors(
        &tensors,
        &Config::default(),
        false,
        false,
        false,
        infr_core::Exl3Weights::Native,
        |_, _, _, _| false,
        |n| n == "output.weight",
    ));
    assert_eq!(only_head, vec![256 * 1000 * 2]);
}

/// `upload_units_of_tensors` prices quantized MLA `attn_k_b`/`attn_v_b` at their widened `f32`
/// byte size when the backend refuses native `Q8_0` (`single`), and at their u32-padded `Q8_0`
/// byte size when the backend accepts native `Q8_0` (`three_step`/`flash`).
#[test]
fn upload_units_price_mla_weights_for_widened_and_native_q8_routes() {
    let t = |name: &str, dtype, shape: &[usize], nbytes| infr_core::TensorInfo {
        name: name.into(),
        shape: shape.to_vec(),
        dtype,
        offset: 0,
        nbytes,
    };
    let kb_numel = 64 * 32 * 4;
    let vb_numel = 32 * 64 * 4;
    let kb_q8 = kb_numel / 32 * 34;
    let vb_q8 = vb_numel / 32 * 34;
    let tensors = vec![
        t(
            "blk.0.attn_k_b.weight",
            infr_core::DType::Q8_0,
            &[64, 32, 4],
            kb_q8,
        ),
        t(
            "blk.0.attn_v_b.weight",
            infr_core::DType::Q8_0,
            &[32, 64, 4],
            vb_q8,
        ),
    ];
    let mut widened = unit_bytes(super::upload_units_of_tensors(
        &tensors,
        &Config::default(),
        false,
        false,
        false,
        infr_core::Exl3Weights::Refused,
        |_, _, _, _| false,
        |_| true,
    ));
    widened.sort_unstable();
    assert_eq!(widened, vec![(kb_numel * 4) as u64, (vb_numel * 4) as u64]);

    let mut native = unit_bytes(super::upload_units_of_tensors(
        &tensors,
        &Config::default(),
        false,
        false,
        false,
        infr_core::Exl3Weights::Refused,
        |nh, kv_lora, qk_nope, v_hd| nh == 4 && kv_lora == 32 && qk_nope == 64 && v_hd == 64,
        |_| true,
    ));
    native.sort_unstable();
    assert_eq!(
        native,
        vec![((kb_q8 + 3) & !3) as u64, ((vb_q8 + 3) & !3) as u64]
    );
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

/// Gemma 3n / E2B's `per_layer_token_embd.weight` counts in `weight_upload_units_for` when
/// on-device PLE gather (`gpu_ple_active`) is active, and is excluded when on-device gather is
/// off (`ec.spec.gpu_embed = false` or `embed_gather = false`).
#[test]
fn host_gathered_ple_tables_follow_on_device_gather() {
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
    let tmp = TempGguf::write(
        "e2b-upload-units",
        &SyntheticModel {
            meta: vec![],
            tensors: vec![
                TensorSpec::new("token_embd.weight", vec![256, 64], Fill::Quant(DType::Q4K)),
                TensorSpec::new("output.weight", vec![256, 64], Fill::Quant(DType::Q4K)),
                TensorSpec::new(
                    "per_layer_token_embd.weight",
                    vec![512, 64],
                    Fill::Quant(DType::Q4K),
                ),
            ],
        },
    );
    let g = Gguf::open(tmp.path()).expect("open E2B fixture");
    let ple_bytes = g
        .tensors()
        .iter()
        .find(|t| t.name == "per_layer_token_embd.weight")
        .expect("ple tensor")
        .nbytes as u64;
    let cfg = Config {
        n_layer: 2,
        n_embd: 256,
        n_embd_per_layer: 256,
        vocab: 64,
        ..Default::default()
    };
    let ec_on = EngineConfig::default();
    let mut ec_off = EngineConfig::default();
    ec_off.spec.gpu_embed = false;

    let units_on = super::weight_upload_units_for(
        &g,
        &cfg,
        &ec_on,
        true,
        infr_core::Exl3Weights::Refused,
        true,
        |_, _, _, _| false,
        |_| true,
    );
    assert!(
        units_on.contains(&ple_bytes),
        "gpu_ple on must count per_layer_token_embd.weight ({ple_bytes}): {units_on:?}"
    );

    let units_env_off = super::weight_upload_units_for(
        &g,
        &cfg,
        &ec_off,
        true,
        infr_core::Exl3Weights::Refused,
        true,
        |_, _, _, _| false,
        |_| true,
    );
    assert!(
        !units_env_off.contains(&ple_bytes),
        "INFR_GPU_EMBED=0 must exclude per_layer_token_embd.weight: {units_env_off:?}"
    );

    let units_no_cap = super::weight_upload_units_for(
        &g,
        &cfg,
        &ec_on,
        true,
        infr_core::Exl3Weights::Refused,
        false,
        |_, _, _, _| false,
        |_| true,
    );
    assert!(
        !units_no_cap.contains(&ple_bytes),
        "embed_gather=false must exclude per_layer_token_embd.weight: {units_no_cap:?}"
    );
    assert_eq!(
        units_no_cap, units_env_off,
        "embed_gather=false and INFR_GPU_EMBED=0 yield the same upload units"
    );
}

/// Untied `token_embd.weight` counts in `weight_upload_units_for` when `gpu_embed_active` is
/// `true` and is excluded when `gpu_embed_active` is `false` (`ec.spec.gpu_embed = false`,
/// `embed_gather = false`, or unsupported `F32` dtype), while tied `token_embd.weight` (no
/// `output.weight`) is always uploaded as the LM head and therefore always counted.
#[test]
fn host_gathered_untied_token_embd_follows_on_device_gather() {
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
    let untied = TempGguf::write(
        "untied-embd-units",
        &SyntheticModel {
            meta: vec![],
            tensors: vec![
                TensorSpec::new("token_embd.weight", vec![256, 64], Fill::Quant(DType::Q4K)),
                TensorSpec::new("output.weight", vec![256, 64], Fill::Quant(DType::Q4K)),
            ],
        },
    );
    let tied = TempGguf::write(
        "tied-embd-units",
        &SyntheticModel {
            meta: vec![],
            tensors: vec![TensorSpec::new(
                "token_embd.weight",
                vec![256, 64],
                Fill::Quant(DType::Q4K),
            )],
        },
    );
    let g_untied = Gguf::open(untied.path()).expect("open untied fixture");
    let g_tied = Gguf::open(tied.path()).expect("open tied fixture");
    let embd_bytes = g_untied
        .tensors()
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .expect("token_embd.weight")
        .nbytes as u64;
    let cfg = Config {
        n_layer: 1,
        n_embd: 256,
        vocab: 64,
        ..Default::default()
    };
    let ec_on = EngineConfig::default();
    let mut ec_off = EngineConfig::default();
    ec_off.spec.gpu_embed = false;

    let untied_on = super::weight_upload_units_for(
        &g_untied,
        &cfg,
        &ec_on,
        true,
        infr_core::Exl3Weights::Refused,
        true,
        |_, _, _, _| false,
        |_| true,
    );
    assert_eq!(
        untied_on.len(),
        2,
        "untied gpu_embed=true uploads both: {untied_on:?}"
    );

    let untied_env_off = super::weight_upload_units_for(
        &g_untied,
        &cfg,
        &ec_off,
        true,
        infr_core::Exl3Weights::Refused,
        true,
        |_, _, _, _| false,
        |_| true,
    );
    assert_eq!(
        untied_env_off,
        vec![embd_bytes],
        "untied INFR_GPU_EMBED=0 must exclude token_embd.weight: {untied_env_off:?}"
    );

    let untied_no_cap = super::weight_upload_units_for(
        &g_untied,
        &cfg,
        &ec_on,
        true,
        infr_core::Exl3Weights::Refused,
        false,
        |_, _, _, _| false,
        |_| true,
    );
    assert_eq!(
        untied_no_cap,
        vec![embd_bytes],
        "untied embed_gather=false must exclude token_embd.weight: {untied_no_cap:?}"
    );

    let tied_off = super::weight_upload_units_for(
        &g_tied,
        &cfg,
        &ec_off,
        true,
        infr_core::Exl3Weights::Refused,
        true,
        |_, _, _, _| false,
        |_| true,
    );
    assert_eq!(
        tied_off,
        vec![embd_bytes],
        "tied token_embd.weight is the LM head and must still be counted: {tied_off:?}"
    );
}

/// Gemma-4-E2B-shaped model (`1.504 GiB` `per_layer_token_embd.weight` + `0.211 GiB` tied
/// `token_embd.weight` + 35 layers of Q4K projections) on a 1.9 GiB card (MX550) vs an 8 GiB
/// card:
/// - On 1.9 GiB, keeping `per_layer_token_embd.weight` on device leaves 0.00 GiB allocatable
///   and fails both default-context fitting and explicit-context streaming placement.
/// - With automatic host-PLE fallback, both default-context fitting and explicit-context
///   streaming placement succeed with `gpu_ple = false` (no `INFR_GPU_EMBED=0` needed).
/// - On an 8 GiB card with ample room, `gpu_ple` stays `true` (zero behavior/speed change).
#[test]
fn gemma4_e2b_falls_back_to_host_ple_on_small_card_and_stays_on_device_with_room() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));

    let n_layer = 35usize;
    let n_embd = 1536usize;
    let n_embd_per_layer = 256usize;
    let vocab = 262_144usize;
    let n_ff = 16384usize;
    let cfg = Config {
        n_layer,
        n_head: 8,
        n_kv: 1,
        n_kv_swa: 1,
        head_dim: 512,
        head_dim_swa: 256,
        swa_window: 512,
        n_embd,
        n_embd_per_layer,
        n_ff,
        vocab,
        n_ctx_train: 131_072,
        n_layer_kv_from_start: 15,
        gemma4: true,
        ..Default::default()
    };

    let tinfo =
        |name: &str, dtype: DType, shape: Vec<usize>, nbytes: usize| infr_core::TensorInfo {
            name: name.to_string(),
            shape,
            dtype,
            offset: 0,
            nbytes,
        };
    let mut tensors = vec![
        // 0.211 GiB tied token_embd.weight ([1536, 262144] Q4K = 226,492,416 bytes)
        tinfo(
            "token_embd.weight",
            DType::Q4K,
            vec![n_embd, vocab],
            226_492_416,
        ),
        // 1.504 GiB per_layer_token_embd.weight ([8960, 262144] Q5_0 = 1,614,807,040 bytes)
        tinfo(
            "per_layer_token_embd.weight",
            DType::Q5_0,
            vec![n_layer * n_embd_per_layer, vocab],
            1_614_807_040,
        ),
        tinfo("output_norm.weight", DType::F32, vec![n_embd], n_embd * 4),
    ];
    for l in 0..n_layer {
        let hd = if l % 5 == 4 { 512 } else { 256 };
        let q_bytes = n_embd * 8 * hd / 256 * 144;
        let k_bytes = n_embd * hd / 256 * 144;
        let out_bytes = 8 * hd * n_embd / 256 * 144;
        let ff_bytes = n_embd * n_ff / 256 * 144;
        tensors.push(tinfo(
            &format!("blk.{l}.attn_q.weight"),
            DType::Q4K,
            vec![n_embd, 8 * hd],
            q_bytes,
        ));
        if cfg.has_own_kv(l) {
            tensors.push(tinfo(
                &format!("blk.{l}.attn_k.weight"),
                DType::Q4K,
                vec![n_embd, hd],
                k_bytes,
            ));
        }
        tensors.push(tinfo(
            &format!("blk.{l}.attn_output.weight"),
            DType::Q4K,
            vec![8 * hd, n_embd],
            out_bytes,
        ));
        tensors.push(tinfo(
            &format!("blk.{l}.ffn_gate.weight"),
            DType::Q4K,
            vec![n_embd, n_ff],
            ff_bytes,
        ));
        tensors.push(tinfo(
            &format!("blk.{l}.ffn_up.weight"),
            DType::Q4K,
            vec![n_embd, n_ff],
            ff_bytes,
        ));
        tensors.push(tinfo(
            &format!("blk.{l}.ffn_down.weight"),
            DType::Q4K,
            vec![n_ff, n_embd],
            ff_bytes,
        ));
        tensors.push(tinfo(
            &format!("blk.{l}.inp_gate.weight"),
            DType::Q4K,
            vec![n_embd, n_embd_per_layer],
            n_embd * n_embd_per_layer / 256 * 144,
        ));
        tensors.push(tinfo(
            &format!("blk.{l}.proj.weight"),
            DType::Q4K,
            vec![n_embd_per_layer, n_embd],
            n_embd_per_layer * n_embd / 256 * 144,
        ));
        tensors.push(tinfo(
            &format!("blk.{l}.post_norm.weight"),
            DType::F32,
            vec![n_embd],
            n_embd * 4,
        ));
    }

    let ec = EngineConfig::default();
    let cost = infr_vulkan::WeightLoadCost {
        align: 256,
        block_min: 64 * MIB,
        staging: 128 * MIB,
    };
    let make_dev = |avail: u64, total: u64, spill_armed: bool| super::DenseFitDevice {
        vram: infr_vulkan::VramInfo {
            total,
            available: avail,
            live: true,
            uma: false,
            guard_headroom: 64 * MIB,
            post_kv_reserve: 256 * MIB,
            weight_overhead_bp: 31,
            ..Default::default()
        },
        cost,
        align: super::KvAlign::NONE,
        combined_gu: true,
        exl3: infr_core::Exl3Weights::Refused,
        embed_gather: true,
        staging_vram_cap: 256 * MIB,
        staging_ring_doubled: true,
        spill_armed,
        system_placement: false,
        host_available_bytes: Some(16 * GIB),
    };

    // 1.9 GiB MX550 card: without fallback (`gpu_ple = true`), both spill-armed and spill-off
    // refuse because per_layer_token_embd (1.504 GiB) + token_embd (0.211 GiB) + norms + streaming
    // floor exceed the 1.9 GiB budget ("0.00 GiB allocatable").
    let mx550_avail = (19u64 * GIB) / 10;
    let dev_mx550_spill = make_dev(mx550_avail, 2 * GIB, true);
    let err_with_ple = super::fit_dense_default_ctx(
        &tensors,
        false,
        &cfg,
        &ec,
        &dev_mx550_spill,
        cfg.n_ctx_train,
        true,
    )
    .expect_err("MX550 cannot fit E2B with 1.504 GiB PLE table on device");
    match err_with_ple {
        super::DenseDefaultFail::SpillRefused(e) => {
            assert!(
                e.to_string().contains("0.00 GiB allocatable"),
                "expected 0.00 GiB allocatable error, got: {e}"
            );
        }
        other => panic!("expected SpillRefused, got {other:?}"),
    }

    let dev_mx550_no_spill = make_dev(mx550_avail, 2 * GIB, false);
    assert!(
        matches!(
            super::fit_dense_default_ctx(
                &tensors,
                false,
                &cfg,
                &ec,
                &dev_mx550_no_spill,
                cfg.n_ctx_train,
                true,
            ),
            Err(super::DenseDefaultFail::NoUsableCache { .. })
        ),
        "MX550 without spill must also refuse with gpu_ple = true"
    );

    // With auto-fallback (`fit_dense_default_with_ple`), both succeed with `gpu_ple = false` and
    // `streamed = true`!
    for dev in [dev_mx550_spill, dev_mx550_no_spill] {
        let out =
            super::fit_dense_default_with_ple(&tensors, false, &cfg, &ec, &dev, cfg.n_ctx_train)
                .expect("MX550 must succeed by falling back to host PLE");
        assert!(
            !out.gpu_ple,
            "MX550 must fall back to host-gathering per_layer_token_embd.weight"
        );
        assert!(out.streamed, "MX550 streams the dense layers");
        assert!(
            out.raw_fit >= super::MIN_SESSION_CTX,
            "MX550 host-PLE fit ({}) must be usable (>= {})",
            out.raw_fit,
            super::MIN_SESSION_CTX
        );
    }

    // Explicit-context placement (`should_fallback_host_ple_for_placement`) also falls back on
    // MX550 and yields a streaming budget above `dense_stream_floor`.
    let groups = super::dense_stream_groups_of(&tensors, &cfg, &ec, true);
    let pools = super::dense_stream_pools(&groups);
    let floor = super::dense_stream_floor(&pools);
    let max_slot = super::dense_stream_max_slot(&pools);
    assert!(
        super::should_fallback_host_ple_for_placement(
            &tensors,
            false,
            &cfg,
            &ec,
            &dev_mx550_spill,
            &groups,
            4096,
        ),
        "explicit-context placement on MX550 must fall back to host PLE"
    );
    let (res_no_ple, stg_no_ple) = super::dense_stream_resident_held_for(
        &tensors,
        false,
        &cfg,
        &ec,
        true,
        infr_core::Exl3Weights::Refused,
        true,
        false,
        |_, _, _, _| false,
        cost,
        dev_mx550_spill.vram.weight_overhead_bp,
        dev_mx550_spill.vram.post_kv_reserve,
        &groups,
    );
    let budget_no_ple = super::dense_stream_budget_at(
        &cfg,
        &ec,
        res_no_ple,
        stg_no_ple,
        &dev_mx550_spill.vram,
        4096,
        128,
        super::KvAlign::NONE,
        DType::F16,
        DType::F16,
    );
    let ring_no_ple = super::pager_ring_vram_bytes(
        budget_no_ple,
        ec.paging.ring,
        max_slot,
        dev_mx550_spill.staging_vram_cap,
        dev_mx550_spill.staging_ring_doubled,
    );
    assert!(
        budget_no_ple.saturating_sub(ring_no_ple) >= floor,
        "host-PLE fallback must leave streaming budget >= floor ({budget_no_ple} - {ring_no_ple} vs {floor})"
    );

    // 8 GiB card with ample room: keeps `gpu_ple = true` in both default-ctx fit and explicit
    // placement.
    let dev_8g = make_dev(8 * GIB, 8 * GIB, true);
    let out_8g =
        super::fit_dense_default_with_ple(&tensors, false, &cfg, &ec, &dev_8g, cfg.n_ctx_train)
            .expect("8 GiB card must fit E2B");
    assert!(
        out_8g.gpu_ple,
        "8 GiB card must keep per_layer_token_embd.weight on device"
    );
    assert!(
        !super::should_fallback_host_ple_for_placement(
            &tensors, false, &cfg, &ec, &dev_8g, &groups, 4096,
        ),
        "8 GiB card explicit-context placement must keep gpu_ple = true"
    );
}

fn synthetic_tensor_info(
    name: &str,
    dtype: DType,
    shape: &[usize],
    nbytes: usize,
) -> infr_core::TensorInfo {
    infr_core::TensorInfo {
        name: name.to_string(),
        shape: shape.to_vec(),
        dtype,
        offset: 0,
        nbytes,
    }
}

fn group_names(groups: &[super::DenseStreamGroup]) -> Vec<Vec<&str>> {
    groups
        .iter()
        .map(|g| g.comps.iter().map(String::as_str).collect())
        .collect()
}

/// `dense_stream_groups_of` enumerates LFM3's `shortconv.in_proj`, `shortconv.out_proj`, and
/// attention `attn_gate` alongside attention and FFN projections while keeping `shortconv.conv`
/// and norms resident.
#[test]
fn dense_stream_groups_covers_lfm3_shortconv_and_attn_gate() {
    let cfg = Config {
        lfm3: true,
        n_layer: 2,
        n_embd: 64,
        n_ff: 96,
        n_head: 4,
        n_kv: 2,
        head_dim: 16,
        shortconv_layers: vec![true, false],
        shortconv_l_cache: 4,
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let tensors = vec![
        synthetic_tensor_info("blk.0.attn_norm.weight", DType::F32, &[64], 256),
        synthetic_tensor_info(
            "blk.0.shortconv.in_proj.weight",
            DType::F16,
            &[64, 192],
            24576,
        ),
        synthetic_tensor_info("blk.0.shortconv.conv.weight", DType::F16, &[4, 64], 512),
        synthetic_tensor_info(
            "blk.0.shortconv.out_proj.weight",
            DType::F16,
            &[64, 64],
            8192,
        ),
        synthetic_tensor_info("blk.0.ffn_gate.weight", DType::F16, &[64, 96], 12288),
        synthetic_tensor_info("blk.0.ffn_up.weight", DType::F16, &[64, 96], 12288),
        synthetic_tensor_info("blk.0.ffn_down.weight", DType::F16, &[96, 64], 12288),
        synthetic_tensor_info("blk.1.attn_q.weight", DType::F16, &[64, 64], 8192),
        synthetic_tensor_info("blk.1.attn_k.weight", DType::F16, &[64, 32], 4096),
        synthetic_tensor_info("blk.1.attn_v.weight", DType::F16, &[64, 32], 4096),
        synthetic_tensor_info("blk.1.attn_output.weight", DType::F16, &[64, 64], 8192),
        synthetic_tensor_info("blk.1.attn_gate.weight", DType::F16, &[64, 4], 512),
        synthetic_tensor_info("blk.1.ffn_gate.weight", DType::F16, &[64, 96], 12288),
        synthetic_tensor_info("blk.1.ffn_up.weight", DType::F16, &[64, 96], 12288),
        synthetic_tensor_info("blk.1.ffn_down.weight", DType::F16, &[96, 64], 12288),
    ];
    let groups = super::dense_stream_groups_of(&tensors, &cfg, &ec, true);
    assert_eq!(
        group_names(&groups),
        vec![
            vec!["blk.0.shortconv.in_proj.weight"],
            vec!["blk.0.shortconv.out_proj.weight"],
            vec!["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            vec!["blk.0.ffn_down.weight"],
            vec!["blk.1.attn_q.weight"],
            vec!["blk.1.attn_k.weight"],
            vec!["blk.1.attn_v.weight"],
            vec!["blk.1.attn_output.weight"],
            vec!["blk.1.attn_gate.weight"],
            vec!["blk.1.ffn_gate.weight", "blk.1.ffn_up.weight"],
            vec!["blk.1.ffn_down.weight"],
        ]
    );
}

/// `dense_stream_groups_of` enumerates Qwen3.5 DeltaNet's `attn_qkv`, `attn_gate`, `ssm_beta`,
/// `ssm_alpha`, and `ssm_out` while skipping `ssm_conv1d`/`ssm_a`/`ssm_dt.bias`/`ssm_norm` and
/// skipping `qwen3next`'s load-time-split `ssm_in` and `ssm_ba`.
#[test]
fn dense_stream_groups_covers_qwen35_deltanet_and_skips_rewritten_qwen3next() {
    let q35_cfg = Config {
        qwen35: true,
        n_layer: 2,
        full_attn_interval: 2,
        n_embd: 64,
        n_ff: 96,
        n_head: 4,
        n_kv: 2,
        head_dim: 16,
        ssm_d_conv: 4,
        ssm_d_state: 8,
        ssm_d_inner: 32,
        ssm_n_group: 2,
        ssm_dt_rank: 4,
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let tensors = vec![
        synthetic_tensor_info("blk.0.attn_qkv.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("blk.0.attn_gate.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.0.ssm_conv1d.weight", DType::F32, &[4, 64], 1024),
        synthetic_tensor_info("blk.0.ssm_alpha.weight", DType::Q8_0, &[64, 4], 272),
        synthetic_tensor_info("blk.0.ssm_beta.weight", DType::Q8_0, &[64, 4], 272),
        synthetic_tensor_info("blk.0.ssm_a", DType::F32, &[4], 16),
        synthetic_tensor_info("blk.0.ssm_dt.bias", DType::F32, &[4], 16),
        synthetic_tensor_info("blk.0.ssm_norm.weight", DType::F32, &[8], 32),
        synthetic_tensor_info("blk.0.ssm_out.weight", DType::Q8_0, &[32, 64], 2176),
        synthetic_tensor_info("blk.0.ffn_gate.weight", DType::Q8_0, &[64, 96], 6528),
        synthetic_tensor_info("blk.0.ffn_up.weight", DType::Q8_0, &[64, 96], 6528),
        synthetic_tensor_info("blk.0.ffn_down.weight", DType::Q8_0, &[96, 64], 6528),
        synthetic_tensor_info("blk.1.attn_q.weight", DType::Q8_0, &[64, 128], 8704),
        synthetic_tensor_info("blk.1.attn_k.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.1.attn_v.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.1.attn_output.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("blk.1.ffn_gate.weight", DType::Q8_0, &[64, 96], 6528),
        synthetic_tensor_info("blk.1.ffn_up.weight", DType::Q8_0, &[64, 96], 6528),
        synthetic_tensor_info("blk.1.ffn_down.weight", DType::Q8_0, &[96, 64], 6528),
    ];
    let groups = super::dense_stream_groups_of(&tensors, &q35_cfg, &ec, true);
    assert_eq!(
        group_names(&groups),
        vec![
            vec!["blk.0.attn_qkv.weight"],
            vec!["blk.0.attn_gate.weight"],
            vec!["blk.0.ssm_beta.weight"],
            vec!["blk.0.ssm_alpha.weight"],
            vec!["blk.0.ssm_out.weight"],
            vec!["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            vec!["blk.0.ffn_down.weight"],
            vec!["blk.1.attn_q.weight"],
            vec!["blk.1.attn_k.weight"],
            vec!["blk.1.attn_v.weight"],
            vec!["blk.1.attn_output.weight"],
            vec!["blk.1.ffn_gate.weight", "blk.1.ffn_up.weight"],
            vec!["blk.1.ffn_down.weight"],
        ]
    );

    // `qwen3next` with legacy `ssm_in` + `ssm_ba` splits both at load, so both stay resident.
    let q3next_cfg = Config {
        qwen3next: true,
        n_layer: 1,
        full_attn_interval: 2,
        n_embd: 64,
        n_ff: 96,
        ssm_d_conv: 4,
        ssm_d_state: 8,
        ssm_d_inner: 32,
        ssm_n_group: 2,
        ssm_dt_rank: 4,
        ..Default::default()
    };
    let legacy_tensors = vec![
        synthetic_tensor_info("blk.0.ssm_in.weight", DType::Q8_0, &[64, 96], 6528),
        synthetic_tensor_info("blk.0.ssm_ba.weight", DType::Q8_0, &[64, 8], 544),
        synthetic_tensor_info("blk.0.ssm_out.weight", DType::Q8_0, &[32, 64], 2176),
    ];
    let q3next_groups = super::dense_stream_groups_of(&legacy_tensors, &q3next_cfg, &ec, false);
    assert_eq!(
        group_names(&q3next_groups),
        vec![vec!["blk.0.ssm_out.weight"]]
    );
}

/// `dense_stream_groups_of` enumerates Gemma 4's per-layer `inp_gate` and `proj` projections
/// while leaving `post_norm` and the model-wide `per_layer_*` tensors resident.
#[test]
fn dense_stream_groups_covers_gemma4_per_layer_projections() {
    let cfg = Config {
        gemma4: true,
        n_layer: 2,
        n_layer_kv_from_start: 1,
        n_embd: 64,
        n_embd_per_layer: 32,
        n_ff: 96,
        n_head: 4,
        n_kv: 2,
        head_dim: 16,
        vocab: 64,
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let tensors = vec![
        synthetic_tensor_info("per_layer_token_embd.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("per_layer_model_proj.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("per_layer_proj_norm.weight", DType::F32, &[32], 128),
        synthetic_tensor_info("blk.0.attn_q.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("blk.0.attn_k.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.0.attn_output.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("blk.0.ffn_gate.weight", DType::Q8_0, &[64, 96], 6528),
        synthetic_tensor_info("blk.0.ffn_up.weight", DType::Q8_0, &[64, 96], 6528),
        synthetic_tensor_info("blk.0.ffn_down.weight", DType::Q8_0, &[96, 64], 6528),
        synthetic_tensor_info("blk.0.inp_gate.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.0.proj.weight", DType::Q8_0, &[32, 64], 2176),
        synthetic_tensor_info("blk.0.post_norm.weight", DType::F32, &[64], 256),
        synthetic_tensor_info("blk.1.attn_q.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("blk.1.attn_output.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("blk.1.ffn_gate.weight", DType::Q8_0, &[64, 96], 6528),
        synthetic_tensor_info("blk.1.ffn_up.weight", DType::Q8_0, &[64, 96], 6528),
        synthetic_tensor_info("blk.1.ffn_down.weight", DType::Q8_0, &[96, 64], 6528),
        synthetic_tensor_info("blk.1.inp_gate.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.1.proj.weight", DType::Q8_0, &[32, 64], 2176),
        synthetic_tensor_info("blk.1.post_norm.weight", DType::F32, &[64], 256),
    ];
    let groups = super::dense_stream_groups_of(&tensors, &cfg, &ec, true);
    assert_eq!(
        group_names(&groups),
        vec![
            vec!["blk.0.attn_q.weight"],
            vec!["blk.0.attn_k.weight"],
            vec!["blk.0.attn_output.weight"],
            vec!["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            vec!["blk.0.ffn_down.weight"],
            vec!["blk.0.inp_gate.weight"],
            vec!["blk.0.proj.weight"],
            vec!["blk.1.attn_q.weight"],
            vec!["blk.1.attn_output.weight"],
            vec!["blk.1.ffn_gate.weight", "blk.1.ffn_up.weight"],
            vec!["blk.1.ffn_down.weight"],
            vec!["blk.1.inp_gate.weight"],
            vec!["blk.1.proj.weight"],
        ]
    );
}

/// `dense_stream_groups_of` enumerates MLA's `Op::Linear` projections (`attn_q_a`, `attn_q_b` /
/// lite `attn_q`, `attn_kv_a_mqa`, `attn_output`, `attn_gate`, indexer projections) while leaving
/// absorbed `attn_k_b`/`attn_v_b` (`Op::Mla`), `indexer_compressor_ape`, and `bailingmoe3` VL
/// M-RoPE rewritten weights resident.
#[test]
fn dense_stream_groups_covers_mla_and_skips_absorbed_kv_b_and_mrope_rewrites() {
    let mla_cfg = Config {
        deepseek2: true,
        deepseek32: true,
        hy_v4_flash: true,
        n_layer: 1,
        n_embd: 64,
        n_ff: 96,
        n_head: 2,
        n_kv: 1,
        q_lora_rank: 32,
        kv_lora_rank: 32,
        qk_rope_dim: 16,
        head_k_mla: 48,
        v_head_dim: 48,
        indexer_n_head: 2,
        indexer_head_size: 32,
        indexer_top_k: 4,
        indexer_kpool: 4,
        indexer_types: vec![true],
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let tensors = vec![
        synthetic_tensor_info("blk.0.attn_q_a.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.0.attn_q_a_norm.weight", DType::F32, &[32], 128),
        synthetic_tensor_info("blk.0.attn_q_b.weight", DType::Q8_0, &[32, 128], 4352),
        synthetic_tensor_info("blk.0.attn_kv_a_mqa.weight", DType::Q8_0, &[64, 48], 3264),
        synthetic_tensor_info("blk.0.attn_kv_a_norm.weight", DType::F32, &[32], 128),
        synthetic_tensor_info("blk.0.attn_k_b.weight", DType::Q8_0, &[48, 32, 2], 3264),
        synthetic_tensor_info("blk.0.attn_v_b.weight", DType::Q8_0, &[32, 48, 2], 3264),
        synthetic_tensor_info("blk.0.attn_output.weight", DType::Q8_0, &[96, 64], 6528),
        synthetic_tensor_info("blk.0.attn_gate.weight", DType::Q8_0, &[64, 96], 6528),
        synthetic_tensor_info(
            "blk.0.indexer_compressor_value.weight",
            DType::Q8_0,
            &[32, 32],
            1088,
        ),
        synthetic_tensor_info(
            "blk.0.indexer_compressor_gate.weight",
            DType::Q8_0,
            &[32, 32],
            1088,
        ),
        synthetic_tensor_info(
            "blk.0.indexer_compressor_ape.weight",
            DType::Q8_0,
            &[32, 4],
            136,
        ),
        synthetic_tensor_info("blk.0.indexer.attn_k.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info(
            "blk.0.indexer.attn_q_b.weight",
            DType::Q8_0,
            &[32, 64],
            2176,
        ),
        synthetic_tensor_info("blk.0.indexer.proj.weight", DType::Q8_0, &[64, 2], 136),
        synthetic_tensor_info("blk.0.ffn_gate.weight", DType::Q8_0, &[64, 96], 6528),
        synthetic_tensor_info("blk.0.ffn_up.weight", DType::Q8_0, &[64, 96], 6528),
        synthetic_tensor_info("blk.0.ffn_down.weight", DType::Q8_0, &[96, 64], 6528),
    ];
    let groups = super::dense_stream_groups_of(&tensors, &mla_cfg, &ec, true);
    assert_eq!(
        group_names(&groups),
        vec![
            vec!["blk.0.attn_q_a.weight"],
            vec!["blk.0.attn_q_b.weight"],
            vec!["blk.0.attn_kv_a_mqa.weight"],
            vec!["blk.0.attn_output.weight"],
            vec!["blk.0.attn_gate.weight"],
            vec!["blk.0.indexer_compressor_value.weight"],
            vec!["blk.0.indexer_compressor_gate.weight"],
            vec!["blk.0.indexer.attn_k.weight"],
            vec!["blk.0.indexer.attn_q_b.weight"],
            vec!["blk.0.indexer.proj.weight"],
            vec!["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            vec!["blk.0.ffn_down.weight"],
        ]
    );

    // `bailingmoe3` VL M-RoPE permutes `attn_q_b` (or lite `attn_q`) and `attn_kv_a_mqa` at load,
    // so those stay resident while `attn_q_a`, `attn_output`, and `attn_gate` still stream.
    let bm3_cfg = Config {
        bailingmoe3: true,
        n_layer: 1,
        n_layer_dense_lead: 1,
        rope_sections: [8, 8, 8, 0],
        ..Default::default()
    };
    let bm3_groups = super::dense_stream_groups_of(&tensors, &bm3_cfg, &ec, true);
    assert_eq!(
        group_names(&bm3_groups),
        vec![
            vec!["blk.0.attn_q_a.weight"],
            vec!["blk.0.attn_output.weight"],
            vec!["blk.0.attn_gate.weight"],
            vec!["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            vec!["blk.0.ffn_down.weight"],
        ]
    );
}

/// Standard llama-shaped models keep their fused/split QKV and gate_up grouping, and NEOX
/// permutation keeps `attn_q`/`attn_k` resident while streaming `attn_v`.
#[test]
fn dense_stream_groups_preserves_llama_and_neox_permute_rules() {
    let cfg = Config {
        n_layer: 1,
        n_embd: 64,
        n_ff: 128,
        n_head: 4,
        n_kv: 2,
        head_dim: 16,
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let tensors = vec![
        synthetic_tensor_info("blk.0.attn_q.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("blk.0.attn_k.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.0.attn_v.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.0.attn_output.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("blk.0.ffn_gate.weight", DType::Q8_0, &[64, 128], 8704),
        synthetic_tensor_info("blk.0.ffn_up.weight", DType::Q8_0, &[64, 128], 8704),
        synthetic_tensor_info("blk.0.ffn_down.weight", DType::Q8_0, &[128, 64], 8704),
    ];
    assert_eq!(
        group_names(&super::dense_stream_groups_of(&tensors, &cfg, &ec, true)),
        vec![
            vec![
                "blk.0.attn_q.weight",
                "blk.0.attn_k.weight",
                "blk.0.attn_v.weight",
            ],
            vec!["blk.0.attn_output.weight"],
            vec!["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            vec!["blk.0.ffn_down.weight"],
        ]
    );
    assert_eq!(
        group_names(&super::dense_stream_groups_of(&tensors, &cfg, &ec, false)),
        vec![
            vec!["blk.0.attn_q.weight"],
            vec!["blk.0.attn_k.weight"],
            vec!["blk.0.attn_v.weight"],
            vec!["blk.0.attn_output.weight"],
            vec!["blk.0.ffn_gate.weight"],
            vec!["blk.0.ffn_up.weight"],
            vec!["blk.0.ffn_down.weight"],
        ]
    );
    let neox_cfg = Config {
        permute_qk_neox: true,
        ..cfg
    };
    let mut no_fuse_qkv = ec.clone();
    no_fuse_qkv.kernels.qkv_fuse = false;
    assert_eq!(
        group_names(&super::dense_stream_groups_of(
            &tensors,
            &neox_cfg,
            &no_fuse_qkv,
            true
        )),
        vec![
            vec!["blk.0.attn_v.weight"],
            vec!["blk.0.attn_output.weight"],
            vec!["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            vec!["blk.0.ffn_down.weight"],
        ]
    );
}

/// On `step35`, attention layers missing `attn_q_norm.weight` or `attn_k_norm.weight` rewrite
/// `attn_q`/`attn_k` at load (`qk_perm_spec`), so un-normed `q`/`k` stay resident under split QKV
/// and the entire fused QKV stays resident when `fuse_qkv` is `true` (while normed layers still
/// stream).
#[test]
fn dense_stream_groups_skips_rewritten_step35_unnormed_qkv() {
    let cfg = Config {
        step35: true,
        n_layer: 2,
        n_embd: 64,
        n_ff: 128,
        n_head: 4,
        n_kv: 2,
        head_dim: 16,
        ..Default::default()
    };
    let ec = EngineConfig::default();
    let mut no_fuse_qkv = ec.clone();
    no_fuse_qkv.kernels.qkv_fuse = false;
    // Layer 0 lacks both q/k norms (both rewritten); layer 1 carries both q/k norms (raw mmap).
    let tensors = vec![
        synthetic_tensor_info("blk.0.attn_q.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("blk.0.attn_k.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.0.attn_v.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.0.attn_output.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("blk.0.ffn_gate.weight", DType::Q8_0, &[64, 128], 8704),
        synthetic_tensor_info("blk.0.ffn_up.weight", DType::Q8_0, &[64, 128], 8704),
        synthetic_tensor_info("blk.0.ffn_down.weight", DType::Q8_0, &[128, 64], 8704),
        synthetic_tensor_info("blk.1.attn_q.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("blk.1.attn_k.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.1.attn_v.weight", DType::Q8_0, &[64, 32], 2176),
        synthetic_tensor_info("blk.1.attn_q_norm.weight", DType::F32, &[16], 64),
        synthetic_tensor_info("blk.1.attn_k_norm.weight", DType::F32, &[16], 64),
        synthetic_tensor_info("blk.1.attn_output.weight", DType::Q8_0, &[64, 64], 4352),
        synthetic_tensor_info("blk.1.ffn_gate.weight", DType::Q8_0, &[64, 128], 8704),
        synthetic_tensor_info("blk.1.ffn_up.weight", DType::Q8_0, &[64, 128], 8704),
        synthetic_tensor_info("blk.1.ffn_down.weight", DType::Q8_0, &[128, 64], 8704),
    ];

    assert!(runner::fuse_qkv_decision_of(true, &tensors, &cfg, &ec));
    assert_eq!(
        group_names(&super::dense_stream_groups_of(&tensors, &cfg, &ec, true)),
        vec![
            vec!["blk.0.attn_output.weight"],
            vec!["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            vec!["blk.0.ffn_down.weight"],
            vec![
                "blk.1.attn_q.weight",
                "blk.1.attn_k.weight",
                "blk.1.attn_v.weight",
            ],
            vec!["blk.1.attn_output.weight"],
            vec!["blk.1.ffn_gate.weight", "blk.1.ffn_up.weight"],
            vec!["blk.1.ffn_down.weight"],
        ]
    );
    assert_eq!(
        group_names(&super::dense_stream_groups_of(
            &tensors,
            &cfg,
            &no_fuse_qkv,
            true
        )),
        vec![
            vec!["blk.0.attn_v.weight"],
            vec!["blk.0.attn_output.weight"],
            vec!["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            vec!["blk.0.ffn_down.weight"],
            vec!["blk.1.attn_q.weight"],
            vec!["blk.1.attn_k.weight"],
            vec!["blk.1.attn_v.weight"],
            vec!["blk.1.attn_output.weight"],
            vec!["blk.1.ffn_gate.weight", "blk.1.ffn_up.weight"],
            vec!["blk.1.ffn_down.weight"],
        ]
    );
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

/// The hybrid's tensors as a file lists them, which is not the order the load takes them in: the
/// head and the embedding first, then each kind of weight for every layer together.
fn hybrid_file_tensors() -> Vec<infr_core::TensorInfo> {
    let t = |name: String, bytes: u64| infr_core::TensorInfo {
        name,
        shape: vec![bytes as usize],
        dtype: DType::F16,
        offset: 0,
        nbytes: bytes as usize,
    };
    let norm = 5120 * 4;
    let mut tensors = vec![
        t("output.weight".into(), q8(5120, 248_320)),
        t("output_norm.weight".into(), norm),
        t("token_embd.weight".into(), q4k(5120, 248_320)),
    ];
    let mut layers = Vec::new();
    for l in 0..64 {
        let mut layer = vec![
            ("attn_norm.weight", norm),
            ("post_attention_norm.weight", norm),
        ];
        if l % 4 != 3 {
            layer.extend([
                ("attn_gate.weight", q8(5120, 4096)),
                ("attn_qkv.weight", q8(5120, 12288)),
                ("ssm_a", 192),
                ("ssm_alpha.weight", q8(5120, 48)),
                ("ssm_beta.weight", q8(5120, 48)),
                ("ssm_conv1d.weight", 4 * 10240 * 4),
                ("ssm_dt.bias", 192),
                ("ssm_norm.weight", 512),
                ("ssm_out.weight", q8(6144, 5120)),
            ]);
        } else {
            layer.extend([("attn_k_norm.weight", 1024), ("attn_q_norm.weight", 1024)]);
        }
        layers.extend(layer.into_iter().map(|(role, bytes)| (role, l, bytes)));
    }
    layers.sort_unstable();
    tensors.extend(
        layers
            .into_iter()
            .map(|(role, l, bytes)| t(format!("blk.{l}.{role}"), bytes)),
    );
    // The streamed groups, which the resident price leaves out.
    for group in hybrid_groups() {
        tensors.push(t(group.comps[0].clone(), group.raw as u64));
    }
    tensors
}

/// The resident weights' price, as placement and the streamed fit take it.
fn hybrid_resident_price(vram: &infr_vulkan::VramInfo) -> u64 {
    super::dense_stream_resident_held_for(
        &hybrid_file_tensors(),
        false,
        &hybrid_config(),
        &EngineConfig::default(),
        false,
        infr_core::Exl3Weights::Refused,
        true,
        false,
        |_, _, _, _| false,
        HYBRID_COST,
        vram.weight_overhead_bp,
        vram.post_kv_reserve,
        &hybrid_groups(),
    )
    .0
}

/// What the streamed default-context fit holds back for the load, as `dense_stream_load_held`
/// prices it.
fn hybrid_held(vram: &infr_vulkan::VramInfo) -> u64 {
    let pools = super::dense_stream_pools(&hybrid_groups());
    let floor = super::dense_stream_floor(&pools);
    let max_slot = super::dense_stream_max_slot(&pools);
    let ring = super::pager_ring_vram_over(floor, None, max_slot, u64::MAX, false);
    hybrid_resident_price(vram)
        + super::with_preload_weight_overhead(floor + ring, vram.weight_overhead_bp)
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
    let price = hybrid_resident_price(&vram);
    // The file lists the weights in another order than the load takes them in.
    assert_eq!(
        price,
        super::weight_arena_price(
            &hybrid_resident_units(),
            HYBRID_COST,
            vram.weight_overhead_bp
        ),
        "the resident price is the upload order's"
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
    let price = hybrid_resident_price(&vram);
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

/// The units come in the load's upload order, whatever the file's: a fused unit where the load
/// uploads the fused tensor, and a weight with no known place after its layer's others.
#[test]
fn upload_units_come_in_upload_order_not_file_order() {
    let t = |name: &str, nbytes| infr_core::TensorInfo {
        name: name.into(),
        shape: vec![nbytes],
        dtype: infr_core::DType::F16,
        offset: 0,
        nbytes,
    };
    let tensors = [
        t("output.weight", 72),
        t("blk.1.ffn_gate.weight", 500),
        t("blk.1.ffn_up.weight", 500),
        t("blk.0.unheard_of.weight", 40),
        t("blk.0.ffn_gate.weight", 1000),
        t("blk.0.attn_output.weight", 300),
        t("blk.0.ffn_up.weight", 1000),
    ];
    let cfg = Config {
        n_layer: 2,
        ..Default::default()
    };
    let units = unit_bytes(super::upload_units_of_tensors(
        &tensors,
        &cfg,
        false,
        true,
        false,
        infr_core::Exl3Weights::Refused,
        |_, _, _, _| false,
        |_| true,
    ));
    assert_eq!(units, [300, 2000, 40, 1000, 72]);
}

/// A file's layer number is not checked against the model's before the units are priced: one far
/// past it goes after every weight the load uploads, and nothing is computed from it.
#[test]
fn a_layer_number_far_past_the_models_is_priced_last() {
    let far = format!("blk.{}.ffn_down.weight", usize::MAX);
    let cfg = hybrid_config();
    let tensors = [far.as_str(), "output.weight", "blk.0.ffn_down.weight"].map(|name| {
        infr_core::TensorInfo {
            name: name.into(),
            shape: vec![1],
            dtype: DType::F16,
            offset: 0,
            nbytes: 4,
        }
    });
    let units = super::upload_units_of_tensors(
        &tensors,
        &cfg,
        false,
        false,
        false,
        infr_core::Exl3Weights::Refused,
        |_, _, _, _| false,
        |_| true,
    );
    let names: Vec<_> = units.iter().map(|&(name, _)| name).collect();
    assert_eq!(
        names,
        ["blk.0.ffn_down.weight", "output.weight", far.as_str()]
    );
}

/// A native trellis's signs go up after every weight, in the order of their weights: those of a
/// model-wide weight after the last layer's.
#[test]
fn exl3_signs_follow_the_order_of_their_weights() {
    let tensors = [
        ("altup_proj.weight", 8),
        ("blk.1.ffn_down.weight", 16),
        ("blk.0.ffn_down.weight", 32),
    ]
    .map(|(name, rows)| infr_core::TensorInfo {
        name: name.into(),
        shape: vec![256, rows],
        dtype: infr_core::DType::Exl3,
        offset: 0,
        nbytes: 4,
    });
    let cfg = Config {
        n_layer: 2,
        ..Default::default()
    };
    let units = super::upload_units_of_tensors(
        &tensors,
        &cfg,
        false,
        false,
        false,
        infr_core::Exl3Weights::Native,
        |_, _, _, _| false,
        |_| true,
    );
    let names: Vec<_> = units.iter().map(|&(name, _)| name).collect();
    let (first, second, head) = (
        "blk.0.ffn_down.weight",
        "blk.1.ffn_down.weight",
        "altup_proj.weight",
    );
    assert_eq!(
        names,
        [
            first,
            second,
            head,
            first,
            first,
            second,
            second,
            head,
            head,
            "exl3 scratch"
        ]
    );
}
