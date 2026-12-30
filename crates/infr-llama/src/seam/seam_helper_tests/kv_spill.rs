//! The spilled KV cache: split, refusals, re-clamp and the post-load rung.

use super::*;

/// The split the pre-load spill check runs prices the footprint the refusal retake took, and
/// the reserve the way the re-clamp prices it: a load whose layers stream holds the
/// layer-major residual stream back, so the same device room seats less of the cache in VRAM.
/// A window whose streamed footprint leaves it wholly in VRAM is admitted; the resident
/// footprint, the wrong one for such a load, spills the whole cache to the host and is refused, and
/// so is a streamed footprint that leaves too little.
///
/// This drives `spill_split_held` and `refuse_unhostable_kv` directly, so it guards the split's
/// `held`/`streamed` arithmetic and NOT the wiring in `SeamModel::preload_spill_split`, which
/// needs a `SeamModel` and a backend to reach.
#[test]
fn a_spills_split_prices_the_retake_footprint() {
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
    let mut ec = EngineConfig::default();
    ec.kv.overflow = true;
    let align = super::KvAlign::NONE;
    let ctx = 4096usize;
    let ub = super::spill_ubatch(&ec);
    let cache = super::kv_bytes_estimate_fmt(
        &cfg,
        ctx,
        super::placement_ring(&cfg, &ec, DType::F16, DType::F16),
        ub,
        align,
        DType::F16,
        DType::F16,
    );
    assert_eq!(cache, 32 << 20, "4 layers x 2 sides x 4096 rows x 512 x 2B");
    let reserve_streamed =
        super::kv_spill_reserve(&cfg, &ec, ctx, ub, true, super::POST_KV_DEVICE_RESERVE);
    let reserve_resident =
        super::kv_spill_reserve(&cfg, &ec, ctx, ub, false, super::POST_KV_DEVICE_RESERVE);
    assert_eq!(
        reserve_streamed - reserve_resident,
        super::stream_layer_major_bytes(&cfg, &ec, ctx, ub),
        "the streamed reserve holds the layer-major prefill back, as the re-clamp does"
    );
    let room = 512 << 20;
    let host_free = Some(64 << 20);
    let split = |weights: u64, streamed: bool| {
        super::spill_split_held(
            &cfg,
            &ec,
            ctx,
            1,
            align,
            DType::F16,
            DType::F16,
            room,
            weights,
            0,
            streamed,
            super::POST_KV_DEVICE_RESERVE,
        )
    };
    let admit = |s: super::KvSplit| {
        super::refuse_unhostable_kv(ctx, s, host_free, 0, DType::F16, DType::F16)
    };
    // The streamed footprint leaves room for the whole cache in VRAM: admitted.
    let streamed = split(128 << 20, true);
    assert_eq!(
        streamed.vram, cache,
        "the streamed footprint seats the whole cache"
    );
    assert_eq!(streamed.host, 0, "nothing spills to the host");
    admit(streamed).expect("the streamed footprint's spill fits the host");
    // The resident footprint for the same load: the room is gone and the whole cache spills — more
    // than the 64 MiB host can spare.
    let resident = split(room - (16 << 20), false);
    assert_eq!(resident.vram, 0, "the resident footprint leaves no room");
    assert_eq!(resident.host, cache, "the whole cache spills");
    admit(resident).expect_err("a host with no spare bytes cannot seat the spill");
    // A streamed footprint too heavy for its own reserve: 12 MiB of the cache stay in VRAM
    // (the placement keeps one buffer's room free past the reserve, so three of the eight fit
    // where four filled the room exactly) and the other 20 MiB spill, which the host still
    // cannot spare.
    let tight = split(room - reserve_streamed - (16 << 20), true);
    assert_eq!(tight.vram, 12 << 20, "three of the eight cache buffers fit");
    assert_eq!(tight.host, cache - (12 << 20), "the rest spills");
    admit(tight).expect_err("the tighter streamed footprint still cannot spill");
    // The same split is admitted once the host has room for it: the spill, not the footprint,
    // is what the check refuses on.
    super::refuse_unhostable_kv(ctx, tight, Some(2 << 30), 0, DType::F16, DType::F16)
        .expect("2 GiB of host seats a 20 MiB spill");
}

/// A host with memory to spare for any cache these tests spill, handed to the re-clamp in
/// place of the machine's own reading: what is under test is the device-side rule, and a
/// runner short of memory would otherwise be refused by [`super::refuse_unhostable_kv`].
const ROOMY_HOST: Option<u64> = Some(1 << 40);

/// The post-load re-clamp only ever SHRINKS, and only a context the session chose. Each arm is
/// a decision someone could quietly invert: a backend that cannot report a budget must leave
/// the window alone (CPU/Metal), a roomy device must not touch it, a tight one must cut it to
/// something that fits its OWN measured budget, and a user-pinned `--ctx` is documented as
/// verbatim — the alloc-time guard is its backstop, not this.
#[test]
fn reclamp_only_shrinks_and_never_a_pinned_ctx() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let ec = EngineConfig::default();
    let (k, v) = (DType::F16, DType::F16);
    let want = 32768;
    let call = |be: &dyn infr_core::backend::Backend, ec: &EngineConfig| {
        let live = super::reclamp_ctx_to_live_room(be, &cfg, ec, want, k, v).expect("reclamp");
        assert_eq!(
            (live.k_fmt, live.v_fmt),
            (k, v),
            "a backend with a room is refused alike"
        );
        assert!(!live.spilled, "nothing spills without kv.overflow");
        live.ctx
    };

    // No budget to report: the caller's window survives untouched.
    assert_eq!(call(&RoomOnly::new(None), &ec), want);

    // Roomy: the fit is past `want`, so the window is kept rather than raised.
    let roomy = super::kv_bytes_estimate_fmt(&cfg, want, true, 1024, super::KvAlign::NONE, k, v)
        + super::dense_act_reserve_at(&cfg, want, 1024)
        + super::POST_KV_DEVICE_RESERVE
        + (1 << 30);
    assert_eq!(call(&RoomOnly::new(Some(roomy)), &ec), want);

    // Tight: cut, and cut to a window that really fits the budget it was given.
    let tight = roomy / 3;
    let got = call(&RoomOnly::new(Some(tight)), &ec);
    assert!(got < want, "a tight device must shrink the window: {got}");
    let ub = super::ubatch_rows(&ec);
    let need = super::kv_bytes_estimate_fmt(&cfg, got, true, ub, super::KvAlign::NONE, k, v)
        + super::dense_act_reserve_at(&cfg, got, ub);
    assert!(
        need <= tight - super::POST_KV_DEVICE_RESERVE,
        "the clamped window must fit the measured budget: {need} > {tight}"
    );

    // Pinned by the user: honored verbatim, however tight the device is.
    let pinned = EngineConfig {
        device: infr_core::config::DeviceCfg {
            ctx: Some(infr_core::SizeSpec::Bytes(want as u64)),
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(call(&RoomOnly::new(Some(tight)), &pinned), want);

    // Not one token fits: refused with the measured room, not handed on as a context of 0
    // for the request to overflow later ("exceeds the session KV capacity 0").
    let err = super::reclamp_ctx_to_live_room(
        &RoomOnly::new(Some(super::POST_KV_DEVICE_RESERVE)),
        &cfg,
        &ec,
        want,
        k,
        v,
    )
    .expect_err("a room holding only the driver reserve must refuse");
    let msg = err.to_string();
    assert!(
        msg.contains("does not fit") && msg.contains("0.25 GiB allocatable"),
        "{msg}"
    );
}

/// The post-KV reserve the backend's snapshot carries is the one the post-load fit holds back
/// (`memory.post_kv_reserve_mib`, `DeviceMemory::post_kv_reserve`), not the generic default and not
/// nothing: the window is served against `room - reserve` exactly. The bytes the run then
/// allocates leave no more than that reserve free, so the allocator guard — which refuses once
/// the driver's own later memory takes the free figure that far down — is spending it, and one
/// byte past it is the overcommit the reserve exists to prevent. A reserve that undercuts the
/// driver's real later use is a window this leaves nothing for.
#[test]
fn the_fit_holds_back_the_devices_post_kv_reserve() {
    let cfg = gemma3_12b();
    let ec = EngineConfig::default();
    let (k, v) = (DType::F16, DType::F16);
    let want = cfg.n_ctx_train;
    let align = super::KvAlign::NONE;
    let room = 1 << 30;
    // Neither zero nor the generic default: serving with either instead of the device's own
    // reserve moves the window (a larger reserve cuts it, zero raises it).
    let reserve = 96 << 20;
    assert_ne!(reserve, super::POST_KV_DEVICE_RESERVE);
    let serve = |reserve: u64| {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let be = RoomOnly::vulkan(room).reserved(reserve);
        let live =
            super::reclamp_ctx_with_host(&be, &cfg, &ec, want, k, v, ROOMY_HOST).expect("reclamp");
        (live.ctx, super::ubatch_rows(&ec))
    };
    let (with, ub) = serve(reserve);
    let (without, _) = serve(0);
    assert!(
        with >= super::MIN_SESSION_CTX,
        "a room this size must serve a usable window, got {with}"
    );
    assert!(
        with < without,
        "the reserve must hold context back: {with} with {reserve} bytes, {without} without"
    );
    // The exact fit against the budget the reserve leaves.
    let fit_at = |budget: u64| {
        super::kv_fit_ctx_in_budget(
            &cfg,
            &ec,
            budget,
            &super::ubatch_candidates(&ec),
            align,
            k,
            v,
        )
        .expect("an attention model")
    };
    assert_eq!(with, fit_at(room - reserve));
    assert_eq!(without, fit_at(room));
    // What the served session's own allocations take leaves no more than the reserve free.
    let need = super::kv_bytes_estimate_fmt(&cfg, with, true, ub, align, k, v)
        + super::dense_act_reserve_at(&cfg, with, ub)
        + super::forced_layer_major_bytes(&cfg, &ec, with, ub);
    assert!(
        need <= room - reserve,
        "the fit priced past the reserve: {need} > {}",
        room - reserve
    );
    assert!(
        need.saturating_add(reserve) <= room,
        "a driver growing by exactly the reserve must still fit: {need} + {reserve} > {room}"
    );
    assert!(
        need.saturating_add(reserve).saturating_add(1) > room,
        "the reserve is exactly what the fit leaves, so one byte more is an overcommit: \
         {need} + {reserve} + 1 <= {room}"
    );
}

/// The ladder with no spill for an explicit window: the oracle for what `post_load_ctx` answers
/// wherever the spill is not armed.
fn post_load_ctx_without_spill(
    want: usize,
    explicit: bool,
    overflow: bool,
    fit: usize,
) -> super::CtxRung {
    use super::CtxRung::{Refuse, Serve, Spill};
    if fit >= want || explicit {
        return Serve(want);
    }
    let floor = want.min(super::MIN_SESSION_CTX);
    if fit >= floor {
        return Serve(fit);
    }
    if overflow {
        return Spill(floor);
    }
    Refuse
}

/// The re-clamp's rule is [`post_load_ctx_without_spill`]'s wherever the spill is not armed, over
/// every window and fit at and around each boundary (zero, the minimum, the window), both window
/// kinds; with the spill armed only an explicit window that does not fit changes, from "served as
/// asked" to "spilled as asked", the same window either way.
#[test]
fn post_load_ctx_changes_only_the_armed_explicit_spill() {
    use super::CtxRung::{Serve, Spill};
    let min = super::MIN_SESSION_CTX;
    let wants = [1, min / 2, min - 1, min, min + 1, 4 * min, 40 * min];
    let mut points: Vec<usize> = vec![0, 1, 2];
    for &w in &wants {
        points.extend([w.saturating_sub(1), w, w + 1]);
    }
    points.sort_unstable();
    points.dedup();
    let mut checked = 0usize;
    for &want in &wants {
        for &fit in &points {
            for explicit in [false, true] {
                for overflow in [false, true] {
                    let now = super::post_load_ctx(want, explicit, overflow, fit);
                    let was = post_load_ctx_without_spill(want, explicit, overflow, fit);
                    let case =
                        format!("want {want}, fit {fit}, explicit {explicit}, overflow {overflow}");
                    if overflow && explicit && fit < want {
                        assert_eq!((was, now), (Serve(want), Spill(want)), "{case}");
                    } else {
                        assert_eq!(now, was, "{case}");
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 400, "only {checked} cases checked");
}

/// A spilled session runs at the shortest chunk the ladder allows when `INFR_UBATCH` is not
/// pinned, and its reserve is priced there: where nothing fits at any height, a room holding
/// the reserve at that chunk opens spilled and pins the chunk, and a byte less is refused.
/// With the chunk pinned, the pinned height is the one priced.
#[test]
fn a_spilled_session_takes_the_shortest_chunk() {
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let want = 8192;
    for pinned in [None, Some(512)] {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut ec = EngineConfig::default();
        ec.kv.overflow = true;
        ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));
        ec.device.ubatch = pinned;
        ec.device.ubatch_specified = pinned.is_some();
        let chunk = pinned.unwrap_or_else(|| {
            super::ubatch_candidates(&ec)
                .into_iter()
                .min()
                .expect("a ladder")
        });
        assert!(
            pinned.is_some() || chunk < super::ubatch_rows(&ec),
            "a ladder to walk"
        );
        let reserve =
            super::kv_spill_reserve(&cfg, &ec, want, chunk, false, super::POST_KV_DEVICE_RESERVE);
        let reclamp = |room: u64| {
            let be = RoomOnly::vulkan(room).armed(true);
            super::reclamp_ctx_with_host(&be, &cfg, &ec, want, k, v, ROOMY_HOST)
        };
        reclamp(reserve - 1).expect_err("a byte under the reserve at its chunk is refused");
        let live = reclamp(reserve).expect("the reserve at the spilled chunk opens");
        assert!(live.spilled, "pinned {pinned:?}: {live:?}");
        assert_eq!(super::ubatch_rows(&ec), chunk, "pinned {pinned:?}");
    }
}

/// After the load, a spilled session whose measured room is under the spill reserve it holds
/// is refused, naming the sizes, before a KV buffer is allocated; at the reserve it opens
/// spilled. Driven through the re-clamp with a backend that reports a chosen room
/// (`RoomOnly`), the test seam for "the weights landed just short": a real device cannot be
/// steered to a room within a byte of the reserve. Both kinds of window: an explicit one,
/// kept spilled, and an auto-sized one, spilled at the minimum.
#[test]
fn a_spilled_session_short_of_its_reserve_is_refused_after_the_load() {
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let ub = 512;
    let want = 8192;
    for explicit in [true, false] {
        let mut ec = EngineConfig::default();
        ec.kv.overflow = true;
        ec.device.ubatch = Some(ub);
        ec.device.ubatch_specified = true;
        if explicit {
            ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));
        }
        let ctx = if explicit {
            want
        } else {
            super::MIN_SESSION_CTX
        };
        let reserve =
            super::kv_spill_reserve(&cfg, &ec, ctx, ub, false, super::POST_KV_DEVICE_RESERVE);
        let reclamp = |room: u64| {
            let be = RoomOnly::vulkan(room).armed(true);
            super::reclamp_ctx_with_host(&be, &cfg, &ec, want, k, v, ROOMY_HOST)
        };
        let live = reclamp(reserve).expect("a room at the reserve opens spilled");
        assert_eq!(
            live,
            super::LiveCtx {
                ctx,
                k_fmt: k,
                v_fmt: v,
                spilled: true
            },
            "explicit {explicit}"
        );
        let err = reclamp(reserve - 1).expect_err("one byte under the reserve is refused");
        let msg = err.to_string();
        assert!(
            msg.contains(&format!("context {ctx} cannot be served")) && msg.contains("GiB"),
            "explicit {explicit}: the refusal names the window and the sizes: {msg}"
        );
    }
}

/// The least host room (bytes) for which `admits` says yes, found by bisection: `admits` must
/// be monotone in it, and say yes at 4 TiB.
fn least_host_room(admits: impl Fn(u64) -> bool) -> u64 {
    let (mut short, mut enough) = (0u64, 1u64 << 42);
    assert!(admits(enough), "some host room admits the session");
    while enough - short > 1 {
        let mid = short + (enough - short) / 2;
        if admits(mid) {
            enough = mid;
        } else {
            short = mid;
        }
    }
    enough
}

/// The re-clamp prices the spilled cache from the room after the backend gave back what it
/// holds, not from the estimate of it: a release that returns more than `reclaimable` said
/// leaves the host a smaller part to take. Driven with a backend whose release returns 12 MiB
/// against a 4 MiB estimate, at a room where those 8 MiB move a whole buffer between device
/// memory and system RAM: the host room that is just enough for the spilled part priced from
/// what the release returns admits the session, and is short for the one priced from the
/// estimate.
#[test]
fn the_reclamp_prices_its_spill_from_the_room_after_the_release() {
    const MIB: u64 = 1 << 20;
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let (ub, want) = (512, 8192);
    let mut ec = EngineConfig::default();
    ec.kv.overflow = true;
    ec.device.ubatch = Some(ub);
    ec.device.ubatch_specified = true;
    ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));
    let reserve =
        super::kv_spill_reserve(&cfg, &ec, want, ub, false, super::POST_KV_DEVICE_RESERVE);
    let admits = |be: &RoomOnly, host_free: u64| {
        super::reclamp_ctx_with_host(be, &cfg, &ec, want, k, v, Some(host_free)).is_ok()
    };
    let host_needed = |be: &RoomOnly| least_host_room(|host_free| admits(be, host_free));
    let (estimate, returned) = (4 * MIB, 12 * MIB);
    let mut moved = false;
    for step in 0..512 {
        let room = reserve + step * MIB;
        let from_estimate = host_needed(&RoomOnly::vulkan(room + estimate).armed(true));
        let from_release = host_needed(&RoomOnly::vulkan(room + returned).armed(true));
        if from_release >= from_estimate {
            continue;
        }
        moved = true;
        let holding = |room: u64| {
            RoomOnly::vulkan(room)
                .armed(true)
                .holding(estimate, returned)
        };
        assert!(
            admits(&holding(room), from_release),
            "room {room}: the host room that fits the spill priced after the release admits it"
        );
        assert!(
            !admits(&holding(room), from_release - 1),
            "room {room}: a byte less is short, so the price is the release's and not looser"
        );
        break;
    }
    assert!(
        moved,
        "a room where the release moves a buffer to the device"
    );
}

/// The forks' host check prices the forks' spill from the room after the backend gave back
/// what it holds, as the re-clamp does: with a release that returns 12 MiB against a 4 MiB
/// estimate, at a room where those 8 MiB move a whole buffer, the least host room that admits
/// the forks is the one priced after the release, and a byte less is refused.
#[test]
fn the_forks_check_prices_their_spill_from_the_room_after_the_release() {
    const MIB: u64 = 1 << 20;
    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let (ub, ctx) = (512, 8192);
    let mut ec = EngineConfig::default();
    ec.kv.overflow = true;
    let source = super::ForkSource {
        ctx,
        ubatch: ub,
        ring: true,
        k_fmt: k,
        v_fmt: v,
    };
    let reserve = super::kv_spill_reserve(&cfg, &ec, ctx, ub, false, super::POST_KV_DEVICE_RESERVE);
    let admits = |be: &RoomOnly, host_free: u64| {
        super::refuse_unhostable_forks_with_host(be, &cfg, &ec, source, 1, || Some(host_free))
            .is_ok()
    };
    let host_needed = |be: &RoomOnly| least_host_room(|host_free| admits(be, host_free));
    let (estimate, returned) = (4 * MIB, 12 * MIB);
    let base = reserve + super::logits_row_bytes(&cfg);
    let mut moved = false;
    for step in 0..1024 {
        let room = base + step * MIB;
        let from_estimate = host_needed(&RoomOnly::vulkan(room + estimate).armed(true));
        let from_release = host_needed(&RoomOnly::vulkan(room + returned).armed(true));
        if from_release >= from_estimate {
            continue;
        }
        moved = true;
        let holding = RoomOnly::vulkan(room)
            .armed(true)
            .holding(estimate, returned);
        assert!(
            admits(&holding, from_release),
            "room {room}: the host room that fits the forks priced after the release admits it"
        );
        let holding = RoomOnly::vulkan(room)
            .armed(true)
            .holding(estimate, returned);
        assert!(
            !admits(&holding, from_release - 1),
            "room {room}: a byte less is short, so the price is the release's and not looser"
        );
        break;
    }
    assert!(
        moved,
        "a room where the release moves a buffer to the device"
    );
}

/// Arming the spill changes no window the re-clamp serves: for an auto-sized session, every
/// room where the re-clamp without `kv.overflow` serves a window (in the session's formats or
/// in q8_0) gives the same window and formats with it, on a resident and on a streamed session,
/// over every `paging.layer_major` setting, with and without `kv.overflow_reserve_mib`; where
/// it refuses, the armed one spills the minimum or refuses. Rooms from below the minimum's
/// need to past the window's.
#[test]
fn arming_the_spill_serves_the_windows_it_served() {
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let ub = 512;
    let want = 16384;
    let mut checked = 0usize;
    for streamed in [false, true] {
        for layer_major in [None, Some(true), Some(false)] {
            for margin in [None, Some(64)] {
                let config = |overflow: bool| {
                    let mut ec = EngineConfig::default();
                    ec.kv.overflow = overflow;
                    ec.kv.overflow_reserve_mib = margin;
                    ec.device.ubatch = Some(ub);
                    ec.device.ubatch_specified = true;
                    ec.paging.layer_major = layer_major;
                    ec
                };
                let (off, on) = (config(false), config(true));
                let ring = super::placement_ring(&cfg, &off, k, v);
                let need = |ctx: usize| {
                    super::kv_bytes_estimate_fmt(&cfg, ctx, ring, ub, super::KvAlign::NONE, k, v)
                        + super::dense_act_reserve_at(&cfg, ctx, ub)
                        + super::POST_KV_DEVICE_RESERVE
                };
                let (lo, hi) = (need(super::MIN_SESSION_CTX / 2), need(want) + (1 << 30));
                for i in 0..=48u64 {
                    let room = lo + (hi - lo) * i / 48;
                    let be = |armed: bool| {
                        let be = if streamed {
                            RoomOnly::streaming(room)
                        } else {
                            RoomOnly::vulkan(room)
                        };
                        be.armed(armed)
                    };
                    let case = format!(
                        "streamed {streamed}, layer_major {layer_major:?}, margin {margin:?}, \
                         room {room}"
                    );
                    // Each in its own placement scope, so the pins one makes are its own.
                    let reclamp = |armed: bool, ec: &EngineConfig| {
                        let _scope = PlacementScope::enter(Default::default());
                        super::reclamp_ctx_with_host(&be(armed), &cfg, ec, want, k, v, ROOMY_HOST)
                    };
                    let (was, now) = (reclamp(false, &off), reclamp(true, &on));
                    match was {
                        Ok(was) => assert_eq!(now.ok(), Some(was), "{case}"),
                        Err(_) => assert!(
                            now.as_ref()
                                .map_or(true, |l| l.spilled && l.ctx == super::MIN_SESSION_CTX),
                            "{case}: refused without the flag, {now:?} with it"
                        ),
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 500, "only {checked} rooms checked");
}

/// The spill is armed exactly when the flag is on, the device is not unified memory and its
/// driver reports a live budget: one of the eight cases.
#[test]
fn kv_spill_is_armed_only_with_a_live_budget_off_unified_memory() {
    for overflow in [false, true] {
        for unified in [false, true] {
            for live in [false, true] {
                assert_eq!(
                    infr_vulkan::kv_spill_armed(overflow, unified, live),
                    (overflow, unified, live) == (true, false, true),
                    "overflow {overflow}, unified {unified}, live budget {live}"
                );
            }
        }
    }
}

/// The KV refuse rung reads the armed-spill flag it is handed, not `kv.overflow`: over buffers
/// past, at and under the room, with and without the guard, on either kind of device, it refuses
/// what a rung reading `kv.overflow` alone would, except that a unified-memory device (where
/// nothing spills) with the flag on refuses exactly what it refuses without the flag.
#[test]
fn kv_refuse_rung_reads_the_armed_spill() {
    let (k, v) = (DType::F16, DType::F16);
    let mib = 1usize << 20;
    let sizes = vec![(64 * mib, 64 * mib); 4];
    let need = 512 * (mib as u64);
    // Whether a rung that takes `kv.overflow` itself as the spill refuses.
    let before = |room: Option<u64>, ec: &EngineConfig| {
        room.is_some_and(|r| !ec.kv.overflow && ec.kernels.vulkan.vram_guard && need > r)
    };
    for room in [None, Some(0), Some(need - 1), Some(need), Some(need + 1)] {
        for overflow in [false, true] {
            for no_guard in [false, true] {
                for unified in [false, true] {
                    let mut ec = EngineConfig::default();
                    ec.kv.overflow = overflow;
                    ec.kernels.vulkan.vram_guard = !no_guard;
                    let spill = infr_vulkan::kv_spill_armed(overflow, unified, true);
                    let refused = super::refuse_unallocatable_kv(
                        &ec,
                        spill,
                        &sizes,
                        room,
                        32768,
                        k,
                        v,
                        "here",
                        || None,
                    )
                    .is_err();
                    let case = format!(
                        "room {room:?}, overflow {overflow}, no guard {no_guard}, \
                         unified {unified}"
                    );
                    if overflow && unified {
                        let mut off = ec.clone();
                        off.kv.overflow = false;
                        assert_eq!(refused, before(room, &off), "{case}");
                    } else {
                        assert_eq!(refused, before(room, &ec), "{case}");
                    }
                }
            }
        }
    }
}

/// The backend's placement rule, buffer by buffer: a buffer stays in device memory exactly when
/// it, the reserve and one more buffer of its own size fit what is left (the placement's
/// granularity, [`infr_vulkan::kv_stays_in_vram`]), so at the boundary it stays and one byte
/// past it does not; one that does not fit goes to system RAM and a smaller one after it can
/// still stay; a reserve past the room keeps nothing. Exhaustive over small rooms, reserves and
/// buffer lists, against the rule written out longhand.
#[test]
fn kv_vram_bytes_keeps_the_reserve_free() {
    let none = infr_core::budget::SpillTally::default();
    let stays = |used, budget, reserve, c| {
        infr_vulkan::kv_stays_in_vram(used, budget, reserve, c, &none, None, c)
    };
    let vram = |list: &[u64], room, reserve| {
        infr_vulkan::kv_vram_bytes(list.iter().map(|&b| (b, b)), room, reserve, None)
    };
    assert!(stays(10, 100, 30, 30));
    assert!(!stays(10, 100, 30, 31));
    assert!(!stays(0, 100, u64::MAX, 1));
    assert!(!stays(u64::MAX, 100, 0, 1));
    assert_eq!(vram(&[60, 50, 10], 100, 30), 10);
    assert_eq!(vram(&[10, 20], 5, 10), 0);
    let sizes = [0u64, 1, 2, 3, 5];
    let mut lists: Vec<Vec<u64>> = vec![vec![]];
    for _ in 0..4 {
        let longer: Vec<Vec<u64>> = lists
            .iter()
            .filter(|l| l.len() == lists.last().map_or(0, |l| l.len()))
            .flat_map(|l| {
                sizes.iter().map(move |&b| {
                    let mut l = l.clone();
                    l.push(b);
                    l
                })
            })
            .collect();
        lists.extend(longer);
    }
    let mut checked = 0usize;
    for list in &lists {
        for room in 0..=12u64 {
            for reserve in 0..=6u64 {
                let mut left = room;
                let mut kept = 0;
                let mut last = 0;
                for &b in list {
                    if 2 * b + reserve <= left {
                        left -= b;
                        kept += b;
                        last = b;
                    }
                }
                let got = vram(list, room, reserve);
                assert_eq!(got, kept, "{list:?}, room {room}, reserve {reserve}");
                // Each buffer kept leaves the reserve and its own size free; a later, smaller
                // one kept after it leaves its own size instead.
                assert!(
                    got == 0 || room - got >= reserve + last,
                    "{list:?}, room {room}, reserve {reserve}: {got} kept"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 50_000, "only {checked} cases checked");
}

/// A spilled cache's split: device memory and system RAM add up to the cache as the device
/// commits it, a room with the reserve, the whole cache and one more buffer spare spills
/// nothing, a room at or below the reserve keeps nothing in device memory, every room in
/// between keeps the reserve and one buffer free, and n slots split as n caches one after
/// another.
#[test]
fn kv_spill_split_divides_the_cache_it_prices() {
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let align = super::KvAlign {
        rows: KvRowAlign::always(1),
        commit: infr_core::backend::KvAllocCost::new(4096, 2 << 20, 1 << 20, 4096),
    };
    let ctx = 8192;
    let ub = 512;
    let total = |slots: u64| slots * super::kv_bytes_estimate_fmt(&cfg, ctx, true, ub, align, k, v);
    // The largest buffer's commitment: the room a placement keeps past the reserve for its
    // own granularity (`kv_stays_in_vram`).
    let largest = super::kv_slot_allocs(&cfg, ctx, true, ub, KvRowAlign::always(1), k, v)
        .map(|(a, b)| {
            align
                .commit
                .committed(a as u64)
                .max(align.commit.committed(b as u64))
        })
        .max()
        .unwrap_or(0);
    assert!(largest > 0);
    let reserve = 300 << 20;
    let split = |slots: usize, room: u64| {
        super::kv_spill_split(&cfg, ctx, true, ub, align, k, v, slots, room, reserve, None)
    };
    for slots in [1usize, 2, 3] {
        let whole = total(slots as u64);
        let all = split(slots, whole + reserve + largest);
        assert_eq!(
            all,
            super::KvSplit {
                vram: whole,
                host: 0
            },
            "{slots} slots"
        );
        assert!(
            split(slots, whole + reserve).host > 0,
            "{slots} slots: without the one buffer of placement granularity the last buffer \
             must spill"
        );
        assert!(split(slots, whole + reserve - 1).host > 0, "{slots} slots");
        for room in [0, 1, reserve - 1, reserve] {
            assert_eq!(
                split(slots, room),
                super::KvSplit {
                    vram: 0,
                    host: whole
                },
                "{slots} slots, room {room}"
            );
        }
        for i in 0..=64u64 {
            let room = reserve + whole * i / 64;
            let s = split(slots, room);
            assert_eq!(s.vram + s.host, whole, "{slots} slots, room {room}");
            assert!(
                room - s.vram >= reserve,
                "{slots} slots, room {room}: {s:?}"
            );
        }
    }
    // Two slots in twice the room of one keep at least what one keeps, and at most twice it.
    let one = split(1, reserve + total(1) / 2);
    let two = split(2, reserve + total(1));
    assert!(
        two.vram >= one.vram && two.vram <= 2 * one.vram + total(1),
        "{one:?} {two:?}"
    );
}

/// The diagnostic cap (`kv.overflow_vram_mib`) is part of the split as it is of the allocation:
/// on a device with room for the whole cache, the split keeps in device memory exactly the
/// buffers whose requested bytes, added in allocation order, stay within the cap (one that
/// would pass it goes to system RAM and a smaller one after it can still fit), priced at what
/// they commit; a cap of zero keeps nothing, none keeps everything. Every cap from zero past
/// the whole cache in steps, against the rule written out longhand.
#[test]
fn kv_spill_split_keeps_to_the_cap() {
    let cfg = gemma3_12b();
    let (k, v) = (DType::F16, DType::F16);
    let align = super::KvAlign {
        rows: KvRowAlign::always(1),
        commit: infr_core::backend::KvAllocCost::new(4096, 2 << 20, 1 << 20, 4096),
    };
    let (ctx, ub, reserve) = (8192, 512, 300u64 << 20);
    let buffers: Vec<u64> = super::kv_slot_allocs(&cfg, ctx, true, ub, KvRowAlign::always(1), k, v)
        .flat_map(|(a, b)| [a as u64, b as u64])
        .collect();
    let raw: u64 = buffers.iter().sum();
    let whole: u64 = buffers.iter().map(|&b| align.commit.committed(b)).sum();
    // One buffer of room past the reserve: the placement's granularity (`kv_stays_in_vram`).
    let largest = buffers
        .iter()
        .map(|&b| align.commit.committed(b))
        .max()
        .unwrap_or(0);
    let room = whole + reserve + largest;
    let split =
        |cap| super::kv_spill_split(&cfg, ctx, true, ub, align, k, v, 1, room, reserve, cap);
    assert_eq!(split(None).vram, whole);
    assert_eq!(split(Some(0)).vram, 0);
    for i in 0..=40u64 {
        let cap = raw * i / 32;
        let (mut placed, mut kept) = (0u64, 0u64);
        for &b in &buffers {
            if placed + b <= cap {
                placed += b;
                kept += align.commit.committed(b);
            }
        }
        let got = split(Some(cap));
        assert_eq!(got.vram, kept, "cap {cap}");
        assert_eq!(got.vram + got.host, whole, "cap {cap}");
    }
}

/// The spill reserve's terms at known values, on gemma-3-12b at 8192 tokens and a 512-row
/// chunk: the layer-major stream is 16 chunks of 512 rows of 3840 f32s (125 829 120 bytes)
/// where placement prices one — streamed unless `paging.layer_major` is off, resident only when
/// it is forced on — the generic driver's reserve, the margin `kv.overflow_reserve_mib` in
/// bytes, and the total their sum with the activation reserve: dropping any term from the
/// total, or pricing one where placement does not, fails.
#[test]
fn kv_spill_reserve_is_its_terms() {
    const LAYER_MAJOR: u64 = 125_829_120;
    let driver = super::POST_KV_DEVICE_RESERVE;
    let cfg = gemma3_12b();
    let (ctx, ub) = (8192, 512);
    let act = super::dense_act_reserve_at(&cfg, ctx, ub);
    assert!(act > 0);
    for (layer_major, margin, streamed, want_lm, want_margin) in [
        (None, None, false, 0, 0),
        (None, None, true, LAYER_MAJOR, 0),
        (Some(true), Some(64), false, LAYER_MAJOR, 67_108_864),
        (Some(true), Some(64), true, LAYER_MAJOR, 67_108_864),
        (Some(false), Some(0), false, 0, 0),
        (Some(false), Some(1), true, 0, 1_048_576),
    ] {
        let mut ec = EngineConfig::default();
        ec.paging.layer_major = layer_major;
        ec.kv.overflow_reserve_mib = margin;
        let case = format!("layer_major {layer_major:?}, margin {margin:?}, streamed {streamed}");
        let terms = super::kv_spill_reserve_terms(&cfg, &ec, ctx, ub, streamed, driver);
        assert_eq!(
            (terms.layer_major, terms.driver, terms.margin),
            (want_lm, driver, want_margin),
            "{case}"
        );
        assert_eq!(
            super::kv_spill_reserve(&cfg, &ec, ctx, ub, streamed, driver),
            act + want_lm + driver + want_margin,
            "{case}"
        );
    }
}

/// A spilled cache's system-RAM part is refused exactly when it exceeds what the host can spare
/// a run once `committed` (the weights' host tier) is off, by the headroom rule the repo's host
/// arenas follow (`infr_core::hostmem::spare_bytes`), and never by an arena's
/// worth-building floor: a small spilled part fits a small spare. Never when the host cannot
/// say. Expected values are written out for hosts with 4 and 64 GiB free, where the headroom is
/// half of what is free; then every boundary of the rule, from free memory at and around the
/// headroom's minimum, with and without a host tier; the refusal names the sizes.
#[test]
fn unhostable_kv_is_refused_past_what_a_run_may_take() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    let (k, v) = (DType::F16, DType::F16);
    let split = |host: u64| super::KvSplit {
        vram: 7 * MIB,
        host,
    };
    let refused = |host: u64, free: u64, committed: u64| {
        super::refuse_unhostable_kv(4096, split(host), Some(free), committed, k, v).is_err()
    };
    // 4 GiB free leaves 2 GiB; with a 1800 MiB tier, 248 MiB: an 86 MB spill fits it.
    assert!(!refused(86_000_000, 4 * GIB, 1800 * MIB));
    assert!(!refused(248 * MIB, 4 * GIB, 1800 * MIB));
    assert!(refused(248 * MIB + 1, 4 * GIB, 1800 * MIB));
    // 64 GiB free leaves 32 GiB.
    assert!(!refused(32 * GIB, 64 * GIB, 0));
    assert!(refused(32 * GIB + 1, 64 * GIB, 0));
    let mut checked = 0usize;
    for free in [
        0,
        1,
        GIB,
        2 * GIB - 1,
        2 * GIB,
        2 * GIB + 1,
        3 * GIB,
        64 * GIB,
    ] {
        for committed in [0, MIB, GIB, 3 * GIB] {
            let spare = infr_core::hostmem::spare_bytes(free, committed);
            for host in [0, 1, spare.saturating_sub(1), spare, spare + 1, 4 * GIB] {
                assert!(
                    super::refuse_unhostable_kv(4096, split(host), None, committed, k, v).is_ok()
                );
                let got =
                    super::refuse_unhostable_kv(4096, split(host), Some(free), committed, k, v);
                assert_eq!(
                    got.is_err(),
                    host > spare,
                    "host part {host}, free {free}, committed {committed}, spare {spare}"
                );
                if let Err(e) = got {
                    let msg = e.to_string();
                    assert!(
                        msg.contains("context 4096") && msg.contains("GiB"),
                        "the refusal names the window and the sizes: {msg}"
                    );
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 150, "only {checked} cases checked");
}

/// The post-load check credits the spill placement priced against its own reading
/// ([`super::refuse_unpriced_kv`]): placement read 8 GiB and sized an automatic tier of 1 GiB
/// beside a 3 GiB spill, leaving exactly the spill. A later reading 64 MiB lower refuses that
/// spill when it is checked whole, and loads it when the priced part is credited, as it does a
/// smaller one; growth past the priced part is checked on the later reading, with the tier and
/// the priced part held: none fits beside that lower reading, and on a reading of 10 GiB, which
/// leaves 1 GiB, a spill 1 GiB past the priced one loads and a byte more is refused, naming the
/// part beyond the priced one.
#[test]
fn the_post_load_check_credits_the_spill_placement_priced() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    let (k, v) = (DType::F16, DType::F16);
    let (tier, priced) = (GIB, 3 * GIB);
    let lower = Some(8 * GIB - 64 * MIB);
    let split = |host| super::KvSplit { vram: 0, host };
    let check =
        |host, free, credit| super::refuse_unpriced_kv(4096, split(host), free, tier, credit, k, v);
    assert!(
        super::refuse_unhostable_kv(4096, split(priced), lower, tier, k, v).is_err(),
        "the later reading alone must refuse, or this tests nothing"
    );
    assert!(check(priced, lower, priced).is_ok());
    assert!(check(priced - GIB, lower, priced).is_ok());
    assert!(check(priced + 1, lower, priced).is_err());
    assert!(check(priced, lower, 0).is_err());
    let higher = Some(10 * GIB);
    assert!(check(priced + GIB, higher, priced).is_ok());
    let msg = check(priced + GIB + 1, higher, priced)
        .expect_err("a spill past what the later reading leaves")
        .to_string();
    assert!(
        msg.contains("4.00 GiB of its")
            && msg.contains("3.00 GiB of it was priced")
            && msg.contains("1.00 GiB beyond that"),
        "{msg}"
    );
    // No probe refuses nothing.
    assert!(check(priced + GIB, None, 0).is_ok());
}

/// The post-load rule, case by case: a window is never cut below the minimum —
/// `MIN_SESSION_CTX`, or the window itself when it asked for less — and below it the spill
/// keeps the minimum, else the refusal; a q8_0 cache is never a rung (a window the session's
/// own formats cannot hold is spilled or refused, not quantized). An explicit window is kept
/// as asked whatever fits: served without the spill armed, spilled with it when it does not
/// fit.
#[test]
fn post_load_ctx_never_serves_below_the_minimum() {
    use super::CtxRung::{Refuse, Serve, Spill};
    let min = super::MIN_SESSION_CTX;
    let post = super::post_load_ctx;
    // Fits, or set explicitly: as asked.
    assert_eq!(post(8192, false, false, 8192), Serve(8192));
    assert_eq!(post(8192, true, false, 0), Serve(8192));
    // Cut, down to the minimum and no further.
    assert_eq!(post(8192, false, false, 5000), Serve(5000));
    assert_eq!(post(8192, false, false, min), Serve(min));
    assert_eq!(post(8192, false, false, min - 1), Refuse);
    assert_eq!(post(8192, false, false, 64), Refuse);
    // A window below the minimum is its own minimum.
    assert_eq!(post(500, false, false, 500), Serve(500));
    assert_eq!(post(500, false, false, 499), Refuse);
    // The spill keeps the minimum, before the refusal.
    assert_eq!(post(8192, false, true, 64), Spill(min));
    assert_eq!(post(500, false, true, 64), Spill(500));
    // A fit above the minimum is still clamped, never spilled: the clamp comes first.
    assert_eq!(post(8192, false, true, 5000), Serve(5000));
    // An explicit window that does not fit is spilled as asked; one that fits is served.
    assert_eq!(post(8192, true, true, 64), Spill(8192));
    assert_eq!(post(8192, true, true, 8192), Serve(8192));
}

/// The pre-load ladder's order: the clamp, then the spill, then the refusal, for a window the
/// session chose and one the user set, with `kv.overflow` off and on, in every room shape: the
/// window fits, fits only cut, fits only below the minimum, and fits nowhere. A q8_0 cache is no
/// rung: where f16 does not fit the answer is a clamp, a spill or a refusal, never a lower
/// precision.
#[test]
fn post_load_ctx_clamps_before_it_spills() {
    use super::CtxRung::{Refuse, Serve, Spill};
    let min = super::MIN_SESSION_CTX;
    let want = 8 * min;
    let pre = |explicit, overflow, fit| super::post_load_ctx(want, explicit, overflow, fit);
    // (room, f16 fit, [auto off, auto overflow, explicit off, explicit overflow]).
    let rooms = [
        ("fits", want, [Serve(want); 4]),
        (
            "fits only cut",
            5 * min,
            [Serve(5 * min), Serve(5 * min), Serve(want), Spill(want)],
        ),
        (
            "below the minimum",
            min / 2,
            [Refuse, Spill(min), Serve(want), Spill(want)],
        ),
        (
            "nothing fits",
            0,
            [Refuse, Spill(min), Serve(want), Spill(want)],
        ),
    ];
    for (room, fit, expect) in rooms {
        let got = [
            pre(false, false, fit),
            pre(false, true, fit),
            pre(true, false, fit),
            pre(true, true, fit),
        ];
        assert_eq!(
            got, expect,
            "{room}: [auto, auto + overflow, explicit, explicit + overflow]"
        );
    }
}

/// The order the default context takes its footprints in: the resident rung stands when it is
/// a window served or a spill that passes the room and host checks, even where a streamed
/// footprint would serve a window; only a refusal, or a resident spill that fails a check,
/// retakes the fit with the weights paged or streamed, and there a window served is taken as
/// it is and a spill is taken when it passes at the lighter footprint's own room.
#[test]
fn a_resident_spill_that_passes_beats_a_streamed_serve() {
    use super::CtxRung::{Refuse, Serve, Spill};
    let min = super::MIN_SESSION_CTX;
    let want = 8 * min;
    let resident_spill = super::post_load_ctx(want, false, true, 0);
    let resident_refuse = super::post_load_ctx(want, false, false, 0);
    assert_eq!((resident_spill, resident_refuse), (Spill(min), Refuse));
    let streamed_serve = super::post_load_ctx(want, false, true, 5 * min);
    assert_eq!(streamed_serve, Serve(5 * min));
    // A window the resident weights serve, or a resident spill that passes: no retake, so the
    // streamed serve is never reached.
    assert!(!super::retake_needed(Serve(want), false));
    assert!(!super::retake_needed(Serve(3 * min), false));
    assert!(!super::retake_needed(resident_spill, false));
    // A resident spill that fails the room or host check, or a refusal: retaken, and the
    // streamed serve is taken.
    assert!(super::retake_needed(resident_spill, true));
    assert!(super::retake_needed(resident_refuse, false));
    assert!(super::adopt_retake(streamed_serve, false));
    // Both spill: the retake's spill is taken only when it passes at its own footprint.
    assert!(super::adopt_retake(resident_spill, false));
    assert!(!super::adopt_retake(resident_spill, true));
    // A retake that refuses is never taken. The retake is fitted with the resident rung's own
    // spill flag, so a resident refusal (spill off) is never retaken into a spill: that pair
    // cannot occur and is not asserted.
    assert!(!super::adopt_retake(Refuse, false));
}

/// The re-clamp never lowers the KV precision: on a room where an f16 cache leaves less than
/// the minimum and a q8_0 one would not, a Vulkan session whose user set no format is refused
/// (it is not switched to q8_0 and nothing is pinned), with the way out named: a smaller
/// window, an explicit q8_0 cache, the CPU backend and the spill switch. A user who set q8_0
/// gets the window that holds.
#[test]
fn reclamp_never_switches_to_q8_on_its_own() {
    let cfg = gemma3_12b();
    let (f16, q8) = ((DType::F16, DType::F16), (DType::Q8_0, DType::Q8_0));
    let min = super::MIN_SESSION_CTX;
    let ec = EngineConfig::default();
    let cands = super::ubatch_candidates(&ec);
    let need = |(k, v): (DType, DType), ctx: usize| {
        cands
            .iter()
            .map(|&ub| {
                super::kv_bytes_estimate_fmt(&cfg, ctx, true, ub, super::KvAlign::NONE, k, v)
                    + super::dense_act_reserve_with_kv(&cfg, ctx, ub, true, k, v)
            })
            .min()
            .expect("the ladder is not empty")
    };
    // Exactly the minimum in q8_0, which f16 cannot hold.
    let room = super::POST_KV_DEVICE_RESERVE + need(q8, min);
    assert!(
        need(f16, min) > need(q8, min),
        "f16 must miss where q8_0 holds"
    );
    let want = 32768;

    let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
    let msg =
        super::reclamp_ctx_to_live_room(&RoomOnly::vulkan(room), &cfg, &ec, want, f16.0, f16.1)
            .expect_err("f16 leaves less than the minimum and nothing lowers it")
            .to_string();
    for way_out in [
        "--ctx N / INFR_CTX=N",
        "INFR_KV_TYPE_K=q8_0",
        "INFR_DEV=cpu",
        "INFR_KV_OVERFLOW",
    ] {
        assert!(msg.contains(way_out), "{way_out} missing from: {msg}");
    }
    let msg =
        super::reclamp_ctx_to_live_room(&RoomOnly::new(Some(room)), &cfg, &ec, want, f16.0, f16.1)
            .expect_err("a backend with a room is refused alike")
            .to_string();
    assert!(msg.contains("INFR_KV_TYPE_K=q8_0"), "{msg}");

    // The user's own q8_0 cache is priced as such and holds the minimum.
    let mut user_q8 = EngineConfig::default();
    user_q8.kv.type_k = Some(DType::Q8_0);
    user_q8.kv.type_k_specified = true;
    user_q8.kv.type_v = Some(DType::Q8_0);
    user_q8.kv.type_v_specified = true;
    let live =
        super::reclamp_ctx_to_live_room(&RoomOnly::vulkan(room), &cfg, &user_q8, want, q8.0, q8.1)
            .expect("the user's q8_0 cache holds the minimum");
    assert_eq!((live.k_fmt, live.v_fmt), q8);
    assert!((min..want).contains(&live.ctx), "{}", live.ctx);
}

/// Qwen3-8B Q4_K_M geometry (the 8 GiB discrete-card case): 36 layers, head_dim 128,
/// 8 KV heads, 32 query heads, n_embd 4096, n_ff 12288, vocab 151936.
fn qwen3_8b() -> Config {
    Config {
        n_layer: 36,
        n_head: 32,
        n_kv: 8,
        head_dim: 128,
        n_embd: 4096,
        n_ff: 12288,
        vocab: 151_936,
        n_ctx_train: 40_960,
        ..Default::default()
    }
}

/// Synthetic 8 GiB discrete-card snapshot (default 256 MiB guard headroom and 256 MiB post-KV
/// reserve).
fn card_8g(available: u64) -> infr_vulkan::VramInfo {
    infr_vulkan::VramInfo {
        total: 8128 << 20,
        available,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    }
}

/// Device room (bytes) a post-load `reclamp_ctx_to_live_room` call needs to serve `ctx` whole at
/// chunk `ubatch`, with `POST_KV_DEVICE_RESERVE` held back.
fn post_load_room_for(
    cfg: &Config,
    ec: &EngineConfig,
    ctx: usize,
    ubatch: usize,
    k: DType,
    v: DType,
) -> u64 {
    let ring = super::placement_ring(cfg, ec, k, v);
    super::kv_bytes_estimate_fmt(cfg, ctx, ring, ubatch, super::KvAlign::NONE, k, v)
        + super::dense_act_reserve_with_kv(cfg, ctx, ubatch, ring, k, v)
        + super::POST_KV_DEVICE_RESERVE
}

use infr_testkit::log_capture::capture_warns;

/// Reusable inputs for `decide_dense_residency` tests so each case states only what varies.
struct ResidencyCase {
    cfg: Config,
    ec: EngineConfig,
    total_weights: u64,
    held_weights: u64,
    want: usize,
    align: super::KvAlign,
    kv_k: DType,
    kv_v: DType,
    spill_armed: bool,
}

impl ResidencyCase {
    /// Qwen3-8B Q4_K_M at 16 912 tokens (`f16/f16`, explicit ctx, `kv.overflow` armed): the
    /// default 8 GiB discrete-card case shared across the post-load chunk-pick tests.
    fn qwen3_8b_8g() -> Self {
        let want = 16_912usize;
        let mut ec = EngineConfig::default();
        ec.kv.overflow = true;
        ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));
        Self {
            cfg: qwen3_8b(),
            ec,
            total_weights: 4_795 << 20,
            held_weights: 4_981 << 20,
            want,
            align: super::KvAlign::NONE,
            kv_k: DType::F16,
            kv_v: DType::F16,
            spill_armed: true,
        }
    }

    fn decide(&self, vram: &infr_vulkan::VramInfo) -> (bool, bool) {
        super::decide_dense_residency(
            &self.cfg,
            &self.ec,
            vram,
            self.total_weights,
            self.want,
            self.align,
            self.kv_k,
            self.kv_v,
            self.spill_armed,
            || (self.held_weights, 0),
        )
    }
}

/// Pre-load dense placement leaves the prefill chunk unpinned when weights stay resident, so when
/// the driver reports more free room after weights upload (e.g. Mesa ANV on i915 without
/// `CAP_PERFMON`, whose initial `heapBudget` is capped at 90% and rises once weights upload),
/// post-load `reclamp_ctx_to_live_room` keeps the full 1024-row chunk and the whole KV cache in
/// VRAM. Covers both pre-load resident branches: the spill rung and the shorter-rung residency
/// sweep.
///
/// Goes red if `decide_dense_residency` pins `spill_ubatch` on its spill rung or pins `cand` on
/// its resident-rung sweep.
#[test]
fn room_growing_after_load_keeps_tall_chunk_and_resident_cache() {
    let case = ResidencyCase::qwen3_8b_8g();
    let (k, v) = (case.kv_k, case.kv_v);
    let post_room_1024 =
        post_load_room_for(&case.cfg, &case.ec, case.want, 1024, k, v) + (64 << 20);

    // Branch 1: pre-load enters the spill rung (no chunk fits the 90%-capped pre-load room), then
    // post-load room grows enough for the 1024-row chunk and full cache on card.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let preload_vram = card_8g(7_315 << 20);
        assert_eq!(
            super::dense_resident_rung(
                &case.cfg,
                &case.ec,
                case.total_weights,
                &preload_vram,
                case.want,
                case.align,
                k,
                v,
            ),
            None,
            "pre-load room must miss every resident rung so the spill rung decides residency"
        );
        let ((resident, spill_armed), preload_warns) = capture_warns(|| case.decide(&preload_vram));
        assert!(resident, "weights fit with spill reserve and stay resident");
        assert!(spill_armed);
        assert!(
            preload_warns.is_empty(),
            "pre-load resident placement must not emit a spill WARN: {preload_warns:?}"
        );
        assert_eq!(
            super::ubatch_rows(&case.ec),
            1024,
            "spill rung must not pin 128 pre-load"
        );

        let be = RoomOnly::vulkan(post_room_1024).armed(true);
        let (live, post_warns) = capture_warns(|| {
            super::reclamp_ctx_with_host(&be, &case.cfg, &case.ec, case.want, k, v, ROOMY_HOST)
                .expect("reclamp")
        });
        assert_eq!(
            live,
            super::LiveCtx {
                ctx: case.want,
                k_fmt: k,
                v_fmt: v,
                spilled: false,
            }
        );
        assert!(
            post_warns.is_empty(),
            "roomy post-load fit must emit no WARN: {post_warns:?}"
        );
        assert_eq!(
            super::ubatch_rows(&case.ec),
            1024,
            "post-load fit keeps the 1024-row chunk when measured room fits"
        );
    }

    // Branch 2: pre-load fits at 512 rows (not 1024) on the resident-rung sweep, then post-load
    // room grows enough for 1024 rows.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let ring = super::placement_ring(&case.cfg, &case.ec, k, v);
        let need_512 = super::dense_resident_need(
            &case.cfg,
            case.total_weights,
            case.want,
            ring,
            512,
            case.align,
            k,
            v,
        );
        let need_1024 = super::dense_resident_need(
            &case.cfg,
            case.total_weights,
            case.want,
            ring,
            1024,
            case.align,
            k,
            v,
        );
        assert!(need_512 < need_1024, "512-row reserve must be below 1024");
        let preload_vram = card_8g(need_512 + (1 << 20) + card_8g(0).guard_headroom);
        assert_eq!(
            super::dense_resident_rung(
                &case.cfg,
                &case.ec,
                case.total_weights,
                &preload_vram,
                case.want,
                case.align,
                k,
                v,
            ),
            Some(512),
            "pre-load room must land on the 512-row resident rung"
        );
        let (resident, _) = case.decide(&preload_vram);
        assert!(resident);
        assert_eq!(
            super::ubatch_rows(&case.ec),
            1024,
            "resident-rung sweep must not pin 512 pre-load"
        );

        let be = RoomOnly::vulkan(post_room_1024).armed(true);
        let live =
            super::reclamp_ctx_with_host(&be, &case.cfg, &case.ec, case.want, k, v, ROOMY_HOST)
                .expect("reclamp");
        assert!(!live.spilled);
        assert_eq!(super::ubatch_rows(&case.ec), 1024);
    }
}

/// When the driver reports the full budget upfront so post-load room does not grow past the
/// pre-load estimate, deferring the chunk pick produces the exact same outcome as pre-load
/// pinning: `live.spilled == true`, `ubatch == 128`, and the exact fixed VRAM/host KV split.
/// Also checks the tight-spill boundary where every rung ties at a sub-128 fit (so the ladder
/// walk picks 1024 by tie-break) and `CtxRung::Spill` must still lower `ubatch` to
/// `spill_ubatch(ec)`.
///
/// Goes red if `reclamp_ctx_with_host` fails to lower `ubatch` to `spill_ubatch` on a real spill
/// (including swapping `spill_ubatch(ec)` for the walked chunk in the `Spill` arm), or if the
/// spilled VRAM/host split drifts.
#[test]
fn unchanged_room_after_load_keeps_the_same_spill_chunk_and_split() {
    let case = ResidencyCase::qwen3_8b_8g();
    let (k, v) = (case.kv_k, case.kv_v);
    let preload_vram = card_8g(7_315 << 20);
    let kv_buf_bytes: u64 = case.want as u64 * case.cfg.n_kv as u64 * case.cfg.head_dim as u64 * 2;
    let total_kv_bytes: u64 = kv_buf_bytes * (2 * case.cfg.n_layer as u64);

    // Sub-case 1: unchanged post-load room leaves partial VRAM for KV -> spills at 128 rows with
    // the exact fixed VRAM/host split.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let (resident, spill_armed) = case.decide(&preload_vram);
        assert!(resident && spill_armed);

        let post_room = preload_vram.alloc_room() - case.held_weights;
        assert!(
            post_room < post_load_room_for(&case.cfg, &case.ec, case.want, 128, k, v),
            "post-load room must still require a spill at 128 rows"
        );

        let be = RoomOnly::vulkan(post_room).armed(true);
        let (live, warns) = capture_warns(|| {
            super::reclamp_ctx_with_host(&be, &case.cfg, &case.ec, case.want, k, v, ROOMY_HOST)
                .expect("reclamp")
        });
        assert_eq!(
            live,
            super::LiveCtx {
                ctx: case.want,
                k_fmt: k,
                v_fmt: v,
                spilled: true,
            }
        );
        assert_eq!(
            super::ubatch_rows(&case.ec),
            128,
            "a genuine spill must still lower to the 128-row spill chunk"
        );

        let ring = super::placement_ring(&case.cfg, &case.ec, k, v);
        let reserve = super::kv_spill_reserve(
            &case.cfg,
            &case.ec,
            case.want,
            128,
            false,
            super::POST_KV_DEVICE_RESERVE,
        );
        let got_split = super::kv_spill_split(
            &case.cfg,
            case.want,
            ring,
            super::ubatch_rows(&case.ec),
            case.align,
            k,
            v,
            1,
            post_room,
            reserve,
            None,
        );
        // Fixed expected split: 50 of the 72 KV buffers (33.03 MiB each) stay in VRAM, 22 spill.
        let expected_vram = 50 * kv_buf_bytes;
        let expected_split = super::KvSplit {
            vram: expected_vram,
            host: total_kv_bytes - expected_vram,
        };
        assert_eq!(got_split, expected_split);
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let expected_split_msg = format!(
            "with {:.2} GiB of its KV cache in VRAM and {:.2} GiB in system RAM",
            gib(expected_split.vram),
            gib(expected_split.host),
        );
        assert!(
            warns.iter().any(|w| {
                w.contains("ctx overflow (measured)")
                    && w.contains("128-row chunk")
                    && w.contains(&expected_split_msg)
            }),
            "a genuine spill must warn at WARN with the fixed measured split and chunk: {warns:?}"
        );
    }

    // Sub-case 2: tight spill right at the 128-row spill reserve. Every rung fits the same
    // sub-128 token count (since `ub.min(ctx)` is identical for every `ub >= 128`), so `walk`
    // breaks the tie in favor of 1024 rows; `CtxRung::Spill` must override that with
    // `spill_ubatch(ec)` (128) or the reserve check fails at 1024 rows.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let (resident, spill_armed) = case.decide(&preload_vram);
        assert!(resident && spill_armed);

        let reserve_128 = super::kv_spill_reserve(
            &case.cfg,
            &case.ec,
            case.want,
            128,
            false,
            super::POST_KV_DEVICE_RESERVE,
        );
        let tight_budget = reserve_128.saturating_sub(super::POST_KV_DEVICE_RESERVE);
        let fit_1024 = super::kv_fit_ctx_in_budget(
            &case.cfg,
            &case.ec,
            tight_budget,
            &[1024],
            case.align,
            k,
            v,
        );
        let fit_128 = super::kv_fit_ctx_in_budget(
            &case.cfg,
            &case.ec,
            tight_budget,
            &[128],
            case.align,
            k,
            v,
        );
        assert_eq!(
            fit_1024, fit_128,
            "at the 128-row spill reserve, 1024 and 128 rows must tie so walk picks 1024"
        );
        assert!(
            fit_128.is_some_and(|fit| fit < case.want),
            "tight room must still spill: {fit_128:?}"
        );

        let be = RoomOnly::vulkan(reserve_128).armed(true);
        let (live, warns) = capture_warns(|| {
            super::reclamp_ctx_with_host(&be, &case.cfg, &case.ec, case.want, k, v, ROOMY_HOST)
                .expect("tight spill must succeed at the 128-row spill chunk")
        });
        assert_eq!(
            live,
            super::LiveCtx {
                ctx: case.want,
                k_fmt: k,
                v_fmt: v,
                spilled: true,
            }
        );
        assert_eq!(
            super::ubatch_rows(&case.ec),
            128,
            "CtxRung::Spill must override the tied walk pick (1024) with spill_ubatch (128)"
        );
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let all_host_msg = format!(
            "with 0.00 GiB of its KV cache in VRAM and {:.2} GiB in system RAM",
            gib(total_kv_bytes),
        );
        assert!(
            warns
                .iter()
                .any(|w| w.contains("128-row chunk") && w.contains(&all_host_msg)),
            "expected all-host 128-row spill WARN: {warns:?}"
        );
    }
}

/// When post-load room fits the full cache at an intermediate chunk (512 or 256 rows) but not at
/// the next taller rung, `reclamp_ctx_to_live_room` selects that tallest fitting rung and keeps
/// the whole cache resident.
///
/// Goes red if `reclamp_ctx_with_host` walks the chunk ladder shortest-first or skips intermediate
/// rungs.
#[test]
fn intermediate_room_after_load_takes_the_tallest_fitting_chunk() {
    let case = ResidencyCase::qwen3_8b_8g();
    let (k, v) = (case.kv_k, case.kv_v);

    let need_1024 = post_load_room_for(&case.cfg, &case.ec, case.want, 1024, k, v);
    let need_512 = post_load_room_for(&case.cfg, &case.ec, case.want, 512, k, v);
    let need_256 = post_load_room_for(&case.cfg, &case.ec, case.want, 256, k, v);
    let need_128 = post_load_room_for(&case.cfg, &case.ec, case.want, 128, k, v);
    assert!(
        need_128 < need_256 && need_256 < need_512 && need_512 < need_1024,
        "rungs must be strictly ordered: {need_128} < {need_256} < {need_512} < {need_1024}"
    );

    for (want_rung, room, taller_need) in [
        (512usize, need_512 + (1 << 20), need_1024),
        (256usize, need_256 + (1 << 20), need_512),
    ] {
        assert!(room < taller_need, "room must not fit the taller rung");
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let (resident, _) = case.decide(&card_8g(7_315 << 20));
        assert!(resident);

        let be = RoomOnly::vulkan(room).armed(true);
        let live =
            super::reclamp_ctx_with_host(&be, &case.cfg, &case.ec, case.want, k, v, ROOMY_HOST)
                .expect("reclamp");
        assert_eq!(
            live,
            super::LiveCtx {
                ctx: case.want,
                k_fmt: k,
                v_fmt: v,
                spilled: false,
            },
            "rung {want_rung}"
        );
        assert_eq!(
            super::ubatch_rows(&case.ec),
            want_rung,
            "post-load fit must take the tallest fitting rung {want_rung}"
        );
    }
}

/// An explicit user `INFR_UBATCH` is authoritative across both pre-load placement and post-load
/// re-clamp: never raised when room grows, and never lowered on a spill.
///
/// Goes red if `user_pinned_ubatch` is ignored by `ubatch_candidates` or `spill_ubatch`, or if
/// `reclamp_ctx_with_host` overrides a user-set `device.ubatch`.
#[test]
fn user_pinned_ubatch_survives_preload_and_reclamp_unchanged() {
    let preload_vram = card_8g(7_315 << 20);

    // Case 1: user pinned 256, post-load room fits 1024 -> stays 256 (never raised).
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut case = ResidencyCase::qwen3_8b_8g();
        let (k, v) = (case.kv_k, case.kv_v);
        case.ec.device.ubatch = Some(256);
        case.ec.device.ubatch_specified = true;

        let (resident, _) = case.decide(&preload_vram);
        assert!(resident);
        let roomy = post_load_room_for(&case.cfg, &case.ec, case.want, 1024, k, v) + (64 << 20);
        let be = RoomOnly::vulkan(roomy).armed(true);
        let live =
            super::reclamp_ctx_with_host(&be, &case.cfg, &case.ec, case.want, k, v, ROOMY_HOST)
                .expect("reclamp");
        assert!(!live.spilled);
        assert_eq!(super::ubatch_rows(&case.ec), 256);
    }

    // Case 2: user pinned 512, post-load room truly spills -> stays 512 (never lowered to 128).
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut case = ResidencyCase::qwen3_8b_8g();
        let (k, v) = (case.kv_k, case.kv_v);
        case.ec.device.ubatch = Some(512);
        case.ec.device.ubatch_specified = true;

        let (resident, _) = case.decide(&preload_vram);
        assert!(resident);
        let reserve_512 = super::kv_spill_reserve(
            &case.cfg,
            &case.ec,
            case.want,
            512,
            false,
            super::POST_KV_DEVICE_RESERVE,
        );
        let reserve_128 = super::kv_spill_reserve(
            &case.cfg,
            &case.ec,
            case.want,
            128,
            false,
            super::POST_KV_DEVICE_RESERVE,
        );
        assert!(
            reserve_512 > reserve_128,
            "512-row spill reserve must exceed 128-row spill reserve"
        );
        // One byte below the 512-row reserve (well above 128's) must be refused: proves the spill
        // path priced the user's pinned 512-row chunk rather than silently dropping to 128.
        super::reclamp_ctx_with_host(
            &RoomOnly::vulkan(reserve_512 - 1).armed(true),
            &case.cfg,
            &case.ec,
            case.want,
            k,
            v,
            ROOMY_HOST,
        )
        .expect_err("a room below the pinned 512-row spill reserve must be refused");
        let tight = preload_vram.alloc_room() - case.held_weights;
        let be = RoomOnly::vulkan(tight).armed(true);
        let live =
            super::reclamp_ctx_with_host(&be, &case.cfg, &case.ec, case.want, k, v, ROOMY_HOST)
                .expect("reclamp");
        assert!(live.spilled);
        assert_eq!(super::ubatch_rows(&case.ec), 512);
    }

    // Case 3: `INFR_UBATCH=0` (`ubatch_specified = true`, `ubatch = None`) disables both the
    // placement sweeps and the spill chunk lowering, keeping the 1024-row default on a spill.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut case = ResidencyCase::qwen3_8b_8g();
        let (k, v) = (case.kv_k, case.kv_v);
        case.ec.device.ubatch = None;
        case.ec.device.ubatch_specified = true;

        let (resident, _) = case.decide(&preload_vram);
        assert!(resident);
        let tight = preload_vram.alloc_room() - case.held_weights;
        let be = RoomOnly::vulkan(tight).armed(true);
        let live =
            super::reclamp_ctx_with_host(&be, &case.cfg, &case.ec, case.want, k, v, ROOMY_HOST)
                .expect("reclamp");
        assert!(live.spilled);
        assert_eq!(
            super::ubatch_rows(&case.ec),
            1024,
            "user-specified INFR_UBATCH=0 must disable spill chunk lowering"
        );
    }
}

/// Streaming, `INFR_CACHE`, explicit KV dtype overrides, and `kv.overflow` off all keep their
/// existing behavior.
///
/// Goes red if `decide_dense_residency` ignores `device_spill_armed`, drops `cache_override` from
/// `spill_armed`, ignores `kv_k`/`kv_v`, or if `decide_dense_stream_budget` stops sweeping the
/// streaming chunk.
#[test]
fn streaming_cache_override_kv_dtypes_and_overflow_off_behave_as_before() {
    let base = ResidencyCase::qwen3_8b_8g();
    let groups: Vec<super::DenseStreamGroup> = (0..36)
        .map(|l| super::DenseStreamGroup {
            dtype: DType::Q4K,
            raw: 4_096 * 12_288 / 256 * 144,
            comps: vec![format!("blk.{l}.ffn_down.weight")],
        })
        .collect();

    // (e1) Streaming: weights + spill reserve do not fit -> `resident == false`, streaming sweep
    // returns `Some(budget)` and lowers `ubatch` to 128, which post-load re-clamp preserves.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let tight_vram = card_8g(4_500 << 20);
        let (resident, spill_armed) = base.decide(&tight_vram);
        assert!(!resident, "weights exceeding VRAM must stream");
        assert!(spill_armed);
        let params = super::DenseStreamParams {
            vram: tight_vram,
            kv_k: DType::F16,
            kv_v: DType::F16,
            total: base.total_weights,
            stream_floor: 256 << 20,
            max_slot: 64 << 20,
            staging_vram_cap: u64::MAX,
            staging_ring_doubled: false,
            resident_weights: 512 << 20,
            staging: 0,
            spill_armed,
        };
        let (budget, _stream_spills) = super::decide_dense_stream_budget(
            &base.cfg, &base.ec, base.want, base.align, &params, &groups, resident,
        );
        assert!(budget.is_some(), "streaming must compute a pager budget");
        assert_eq!(
            super::ubatch_rows(&base.ec),
            128,
            "streaming sweep must lower chunk to 128 when arena cannot cover all blocks"
        );
        let post_room =
            post_load_room_for(&base.cfg, &base.ec, base.want, 1024, DType::F16, DType::F16);
        let live = super::reclamp_ctx_with_host(
            &RoomOnly::streaming(post_room).armed(true),
            &base.cfg,
            &base.ec,
            base.want,
            DType::F16,
            DType::F16,
            ROOMY_HOST,
        )
        .expect("reclamp");
        assert!(!live.spilled);
        assert_eq!(
            super::ubatch_rows(&base.ec),
            128,
            "reclamp must never raise a streamed session's pinned chunk"
        );
    }

    // (e2) `INFR_CACHE` override: forces streaming with caller's budget, disarms spill, leaves
    // `ubatch` unpinned.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let spec = infr_core::SizeSpec::Bytes(2 << 30);
        let mut case = ResidencyCase::qwen3_8b_8g();
        case.ec.paging.cache = Some(spec);
        let preload_vram = card_8g(7_315 << 20);
        let (resident, spill_armed) = case.decide(&preload_vram);
        assert!(!resident);
        assert!(!spill_armed, "INFR_CACHE must disarm spill");
        let params = super::DenseStreamParams {
            vram: preload_vram,
            kv_k: DType::F16,
            kv_v: DType::F16,
            total: case.total_weights,
            stream_floor: 256 << 20,
            max_slot: 64 << 20,
            staging_vram_cap: u64::MAX,
            staging_ring_doubled: false,
            resident_weights: 512 << 20,
            staging: 0,
            spill_armed,
        };
        let (budget, stream_spills) = super::decide_dense_stream_budget(
            &case.cfg, &case.ec, case.want, case.align, &params, &groups, resident,
        );
        assert_eq!(
            budget,
            Some(super::paging_cache_budget(spec, &preload_vram))
        );
        assert!(!stream_spills);
        assert_eq!(super::ubatch_rows(&case.ec), 1024);
    }

    // (e3) Explicit `q8_0/q8_0` KV override: halves KV bytes so the same 90%-capped pre-load room
    // stays resident at 1024 rows without spilling.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut ec = kv_ec(Some(DType::Q8_0), Some(DType::Q8_0));
        ec.kv.overflow = true;
        ec.device.ctx = Some(infr_core::SizeSpec::Bytes(base.want as u64));
        let mut case = ResidencyCase {
            ec,
            kv_k: DType::Q8_0,
            kv_v: DType::Q8_0,
            ..ResidencyCase::qwen3_8b_8g()
        };
        let preload_vram = card_8g(7_315 << 20);
        let (resident, _) = case.decide(&preload_vram);
        assert!(resident, "q8_0 KV fits beside weights on the 8 GiB card");
        let post_room = post_load_room_for(
            &case.cfg,
            &case.ec,
            case.want,
            1024,
            DType::Q8_0,
            DType::Q8_0,
        ) + (1 << 20);
        assert!(
            post_room
                < post_load_room_for(&case.cfg, &case.ec, case.want, 128, DType::F16, DType::F16),
            "post_room must still spill f16/f16"
        );
        let live = super::reclamp_ctx_with_host(
            &RoomOnly::vulkan(post_room).armed(true),
            &case.cfg,
            &case.ec,
            case.want,
            DType::Q8_0,
            DType::Q8_0,
            ROOMY_HOST,
        )
        .expect("reclamp");
        assert_eq!(
            live,
            super::LiveCtx {
                ctx: case.want,
                k_fmt: DType::Q8_0,
                v_fmt: DType::Q8_0,
                spilled: false,
            }
        );
        assert_eq!(super::ubatch_rows(&case.ec), 1024);

        // (e3b) Tighter pre-load room where q8_0 misses 1024 rows (`dense_resident_fits` false)
        // and reaches the shorter-chunk rung (`dense_resident_rung`), while f16 misses every rung:
        // exercises `decide_dense_residency`'s `kv_k`/`kv_v` arguments directly.
        let need_q8_1024 = case.total_weights
            + super::kv_bytes_estimate_fmt(
                &case.cfg,
                case.want,
                false,
                1024,
                case.align,
                DType::Q8_0,
                DType::Q8_0,
            )
            + super::dense_act_reserve_with_kv(
                &case.cfg,
                case.want,
                1024,
                false,
                DType::Q8_0,
                DType::Q8_0,
            );
        let need_q8_512 = case.total_weights
            + super::kv_bytes_estimate_fmt(
                &case.cfg,
                case.want,
                false,
                512,
                case.align,
                DType::Q8_0,
                DType::Q8_0,
            )
            + super::dense_act_reserve_with_kv(
                &case.cfg,
                case.want,
                512,
                false,
                DType::Q8_0,
                DType::Q8_0,
            );
        let tight_q8_vram = card_8g(need_q8_512 + (1 << 20) + card_8g(0).guard_headroom);
        assert!(
            tight_q8_vram.alloc_room() < need_q8_1024,
            "tight_q8_vram must miss 1024 rows so decide_dense_residency takes the rung sweep"
        );
        assert_eq!(
            super::dense_resident_rung(
                &case.cfg,
                &case.ec,
                case.total_weights,
                &tight_q8_vram,
                case.want,
                case.align,
                DType::Q8_0,
                DType::Q8_0,
            ),
            Some(512),
            "q8_0 must land on the 512-row rung"
        );
        assert_eq!(
            super::dense_resident_rung(
                &case.cfg,
                &case.ec,
                case.total_weights,
                &tight_q8_vram,
                case.want,
                case.align,
                DType::F16,
                DType::F16,
            ),
            None,
            "f16 must miss every rung at tight_q8_vram"
        );
        case.spill_armed = false;
        let (q8_res, q8_spill) = case.decide(&tight_q8_vram);
        assert!(
            q8_res && !q8_spill,
            "q8_0 must stay resident via the 512-row rung"
        );
        case.kv_k = DType::F16;
        case.kv_v = DType::F16;
        let (f16_res, f16_spill) = case.decide(&tight_q8_vram);
        assert!(
            !f16_res && !f16_spill,
            "passing f16/f16 must miss the rung sweep and stream"
        );
    }

    // (e4) `kv.overflow` off: pre-load does not enter the spill rung (falls through to streaming),
    // and post-load re-clamp on an auto context clamps/refuses without ever spilling.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut ec = EngineConfig::default();
        ec.kv.overflow = false;
        let case = ResidencyCase {
            ec,
            spill_armed: false,
            ..ResidencyCase::qwen3_8b_8g()
        };
        let preload_vram = card_8g(7_315 << 20);
        let (resident, spill_armed) = case.decide(&preload_vram);
        assert!(
            !resident && !spill_armed,
            "with kv.overflow off, an overflowing dense session must stream rather than spill"
        );
        let post_room = preload_vram.alloc_room() - case.held_weights;
        let live = super::reclamp_ctx_with_host(
            &RoomOnly::vulkan(post_room).armed(false),
            &case.cfg,
            &case.ec,
            case.want,
            DType::F16,
            DType::F16,
            ROOMY_HOST,
        )
        .expect("auto ctx clamps rather than spilling");
        assert!(!live.spilled);
        assert!(
            live.ctx < case.want,
            "must clamp below {}, got {}",
            case.want,
            live.ctx
        );
    }
}

/// A pure recurrent-state arch (`kv_row_elems == (0, 0)` on every layer, so `kv_fit_ctx_in_budget`
/// returns `None`) must still pick the tallest prefill chunk whose fixed recurrent state plus
/// activation reserve (and any forced layer-major residual) fits the measured post-load budget.
///
/// Goes red if `reclamp_ctx_with_host` returns early on `walk == None` without choosing a chunk,
/// drops `kv_bytes_estimate_fmt` (the recurrent state term) from `need_at`, or drops
/// `forced_layer_major_bytes` from `need_at`.
#[test]
fn pure_recurrent_model_picks_the_tallest_fitting_chunk_after_load() {
    let cfg = Config {
        n_layer: 72,
        n_embd: 4096,
        n_ff: 12288,
        vocab: 151_936,
        n_ctx_train: 32_768,
        qwen35: true,
        full_attn_interval: 0, // every layer is gated-DeltaNet recurrent (no per-token KV)
        ssm_d_conv: 4,
        ssm_d_inner: 4096,
        ssm_d_state: 128,
        ssm_n_group: 16,
        ssm_dt_rank: 32,
        ..Default::default()
    };
    let align = super::KvAlign::NONE;
    let (k, v) = (DType::F16, DType::F16);
    let want = cfg.n_ctx_train;
    let ec = EngineConfig::default();

    assert!(
        (0..cfg.n_layer).all(|l| cfg.is_recurrent_layer(l)),
        "every layer must be a real recurrent layer"
    );
    assert!(
        super::kv_fit_ctx_in_budget(
            &cfg,
            &ec,
            1 << 34,
            &super::ubatch_candidates(&ec),
            align,
            k,
            v,
        )
        .is_none(),
        "config must have no per-token KV cache"
    );

    let state_bytes = super::kv_bytes_estimate_fmt(&cfg, want, false, 256, align, k, v);
    let act_512 = super::dense_act_reserve_at(&cfg, want, 512);
    let act_256 = super::dense_act_reserve_at(&cfg, want, 256);
    assert!(
        state_bytes > act_512 - act_256,
        "recurrent state ({state_bytes}) must exceed act_512 - act_256 ({}) so dropping the \
         state term from need_at turns Case 1 red",
        act_512 - act_256
    );

    let need_1024 = post_load_room_for(&cfg, &ec, want, 1024, k, v);
    let need_512 = post_load_room_for(&cfg, &ec, want, 512, k, v);
    let need_256 = post_load_room_for(&cfg, &ec, want, 256, k, v);
    assert!(
        need_256 < need_512 && need_512 < need_1024,
        "activation reserve must decrease with chunk height: {need_256} < {need_512} < {need_1024}"
    );

    let total_weights: u64 = 4_000 << 20;
    let preload_need_256 = total_weights + state_bytes + act_256;
    let preload_vram = card_8g(preload_need_256 + (1 << 20) + card_8g(0).guard_headroom);
    assert_eq!(
        super::dense_resident_rung(&cfg, &ec, total_weights, &preload_vram, want, align, k, v),
        Some(256),
        "pre-load estimate must fit at 256 rows and not 512 or 1024"
    );

    let case = ResidencyCase {
        cfg: cfg.clone(),
        ec: ec.clone(),
        total_weights,
        held_weights: total_weights,
        want,
        align,
        kv_k: k,
        kv_v: v,
        spill_armed: true,
    };

    // Case 1: post-load room fits 256 rows, not 512 or 1024 -> must lower to 256.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let (resident, _) = case.decide(&preload_vram);
        assert!(resident);

        let room_256 = need_256 + (1 << 20);
        assert!(room_256 < need_512, "room must not fit 512 rows");
        let be = RoomOnly::vulkan(room_256).armed(true);
        let (live, warns) = capture_warns(|| {
            super::reclamp_ctx_with_host(&be, &cfg, &ec, want, k, v, ROOMY_HOST).expect("reclamp")
        });
        assert_eq!(
            live,
            super::LiveCtx {
                ctx: want,
                k_fmt: k,
                v_fmt: v,
                spilled: false,
            }
        );
        assert_eq!(
            super::ubatch_rows(&ec),
            256,
            "pure recurrent model must lower chunk to 256 when 1024 and 512 do not fit"
        );
        assert!(
            warns
                .iter()
                .any(|w| w.contains("256-row prefill chunk") && w.contains("lowered from 1024")),
            "expected resident lowered-chunk WARN: {warns:?}"
        );
    }

    // Case 2: post-load room grows enough for 1024 rows -> keeps 1024 with no WARN.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let (resident, _) = case.decide(&preload_vram);
        assert!(resident);

        let be = RoomOnly::vulkan(need_1024 + (1 << 20)).armed(true);
        let (live, warns) = capture_warns(|| {
            super::reclamp_ctx_with_host(&be, &cfg, &ec, want, k, v, ROOMY_HOST).expect("reclamp")
        });
        assert!(!live.spilled);
        assert_eq!(super::ubatch_rows(&ec), 1024);
        assert!(warns.is_empty(), "roomy fit must emit no WARN: {warns:?}");
    }

    // Case 3: post-load room fits no rung -> takes shortest chunk (128) and does not claim it fits.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let need_128 = post_load_room_for(&cfg, &ec, want, 128, k, v);
        let be = RoomOnly::vulkan(need_128.saturating_sub(1)).armed(true);
        let (live, warns) = capture_warns(|| {
            super::reclamp_ctx_with_host(&be, &cfg, &ec, want, k, v, ROOMY_HOST).expect("reclamp")
        });
        assert!(!live.spilled);
        assert_eq!(super::ubatch_rows(&ec), 128);
        assert_eq!(warns.len(), 1, "expected shortest-chunk WARN: {warns:?}");
        assert!(
            warns[0].contains("shortest chunk") && !warns[0].contains("to fit"),
            "fallback warning must not claim the shortest chunk fits: {}",
            warns[0]
        );
    }

    // Case 4: layer-major prefill forced on (`paging.layer_major = Some(true)`). Room fits 512
    // without the layer-major residual, and only 256 with it -> dropping
    // `forced_layer_major_bytes` from `need_at` picks 512 and turns this red.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut ec_lm = EngineConfig::default();
        ec_lm.paging.layer_major = Some(true);
        let lm_256 = super::forced_layer_major_bytes(&cfg, &ec_lm, want, 256);
        let lm_512 = super::forced_layer_major_bytes(&cfg, &ec_lm, want, 512);
        assert!(
            lm_256 > 0 && lm_512 > 0,
            "forced layer-major must be nonzero"
        );
        let need_lm_256 = need_256 + lm_256;
        let need_lm_512 = need_512 + lm_512;
        let room = need_lm_256 + (1 << 20);
        assert!(
            room >= need_512,
            "room ({room}) must fit 512 rows without forced_layer_major_bytes ({need_512})"
        );
        assert!(
            room < need_lm_512,
            "room ({room}) must not fit 512 rows once forced_layer_major_bytes is counted \
             ({need_lm_512})"
        );
        let be = RoomOnly::vulkan(room).armed(true);
        let live = super::reclamp_ctx_with_host(&be, &cfg, &ec_lm, want, k, v, ROOMY_HOST)
            .expect("reclamp");
        assert!(!live.spilled);
        assert_eq!(
            super::ubatch_rows(&ec_lm),
            256,
            "forced layer-major residual must be included in pure-recurrent need_at"
        );
    }
}

/// The measured lowered-chunk warning fires ONLY for resident dense sessions whose chunk was
/// lowered below its prior value; streamed and MoE sessions stay silent (as before) even when
/// `reclamp_ctx_with_host` lowers their chunk further.
///
/// Goes red if `lowered_chunk_warning` stops gating on `!streamed && cfg.moe.is_none()`.
#[test]
fn lowered_chunk_warning_fires_only_for_resident_dense_sessions() {
    let dense = qwen3_8b();
    let moe = Config {
        moe: Some(test_moe(16, 2, 2048)),
        ..dense.clone()
    };
    let (k, v) = (DType::F16, DType::F16);
    let want = 16_912usize;
    let mut ec = EngineConfig::default();
    ec.kv.overflow = true;
    ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));

    let room_512 = post_load_room_for(&dense, &ec, want, 512, k, v) + (1 << 20);
    let room_256 = post_load_room_for(&dense, &ec, want, 256, k, v) + (1 << 20);

    // 1. Resident dense lowered 1024 -> 512: emits the measured resident warning.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let be = RoomOnly::vulkan(room_512).armed(true);
        let (live, warns) = capture_warns(|| {
            super::reclamp_ctx_with_host(&be, &dense, &ec, want, k, v, ROOMY_HOST).expect("reclamp")
        });
        assert!(!live.spilled);
        assert_eq!(super::ubatch_rows(&ec), 512);
        assert_eq!(
            warns.len(),
            1,
            "expected exactly one WARN for resident dense lowering: {warns:?}"
        );
        let msg = &warns[0];
        assert!(
            msg.contains("dense placement (measured): resident with a 512-row prefill chunk")
                && msg.contains("lowered from 1024 rows")
                && msg.contains("INFR_UBATCH"),
            "unexpected warning message: {msg}"
        );
    }

    // 2. Streamed dense lowered from an earlier 512-row pin -> 256: silent (no resident warning).
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        super::pin_ubatch(512);
        let streamed_room_256 = room_256 + super::stream_layer_major_bytes(&dense, &ec, want, 256);
        assert!(
            streamed_room_256
                < post_load_room_for(&dense, &ec, want, 512, k, v)
                    + super::stream_layer_major_bytes(&dense, &ec, want, 512)
        );
        let be = RoomOnly::streaming(streamed_room_256).armed(true);
        let (live, warns) = capture_warns(|| {
            super::reclamp_ctx_with_host(&be, &dense, &ec, want, k, v, ROOMY_HOST).expect("reclamp")
        });
        assert!(!live.spilled);
        assert_eq!(super::ubatch_rows(&ec), 256);
        assert!(
            warns.is_empty(),
            "streamed session lowered by reclamp must not emit the dense resident WARN: {warns:?}"
        );
    }

    // 3. MoE session lowered 1024 -> 256: silent (no dense resident warning).
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let moe_room_256 = post_load_room_for(&moe, &ec, want, 256, k, v) + (1 << 20);
        assert!(moe_room_256 < post_load_room_for(&moe, &ec, want, 512, k, v));
        let be = RoomOnly::vulkan(moe_room_256).armed(true);
        let (live, warns) = capture_warns(|| {
            super::reclamp_ctx_with_host(&be, &moe, &ec, want, k, v, ROOMY_HOST).expect("reclamp")
        });
        assert!(!live.spilled);
        assert_eq!(super::ubatch_rows(&ec), 256);
        assert!(
            warns.is_empty(),
            "MoE session lowered by reclamp must not emit the dense resident WARN: {warns:?}"
        );
    }
}

/// When `device_spill_armed` is false (so the spill rung cannot mask the chunk rung) and the
/// pre-load room fails at the full chunk (1024) but fits at a shorter chunk (512),
/// `decide_dense_residency` must keep the weights resident and leave the chunk unpinned so the
/// post-load measured check can still pick the tallest fitting rung.
///
/// Goes red if the chunk rung in `decide_dense_residency` sets `resident = false` (or fails to
/// set `resident = true`), or if it pins the shorter chunk pre-load.
#[test]
fn chunk_rung_keeps_weights_resident_and_unpinned_without_spill() {
    let cfg = qwen3_8b();
    let align = super::KvAlign::NONE;
    let (k, v) = (DType::F16, DType::F16);
    let want = 16_912usize;
    let mut ec = EngineConfig::default();
    ec.kv.overflow = false;
    ec.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));

    let total_weights: u64 = 5_000 << 20;
    let need_1024 = total_weights
        + super::kv_bytes_estimate_fmt(&cfg, want, false, 1024, align, k, v)
        + super::dense_act_reserve_at(&cfg, want, 1024);
    let need_512 = total_weights
        + super::kv_bytes_estimate_fmt(&cfg, want, false, 512, align, k, v)
        + super::dense_act_reserve_at(&cfg, want, 512);
    assert!(need_512 < need_1024);

    // Pre-load alloc_room fits 512 rows (+ 1 MiB margin) and rejects 1024 rows.
    let guard = card_8g(0).guard_headroom;
    let preload_vram = card_8g(need_512 + (1 << 20) + guard);
    assert!(
        preload_vram.alloc_room() < need_1024,
        "pre-load room must fail at the full 1024-row chunk"
    );
    assert_eq!(
        super::dense_resident_rung(&cfg, &ec, total_weights, &preload_vram, want, align, k, v),
        Some(512),
        "pre-load room must land on the 512-row chunk rung"
    );

    let pins = std::sync::Arc::new(PlacementPins::default());
    let _scope = PlacementScope::enter(std::sync::Arc::clone(&pins));
    let case = ResidencyCase {
        cfg,
        ec: ec.clone(),
        total_weights,
        held_weights: total_weights,
        want,
        align,
        kv_k: k,
        kv_v: v,
        spill_armed: false,
    };
    let (resident, spill_armed) = case.decide(&preload_vram);
    assert!(
        resident,
        "chunk rung must keep weights resident when device_spill_armed is false"
    );
    assert!(!spill_armed);
    assert_eq!(
        pins.ubatch.load(std::sync::atomic::Ordering::Relaxed),
        0,
        "chunk rung must leave ubatch unpinned until the post-load measured check"
    );
    assert_eq!(super::ubatch_rows(&ec), 1024);
}

/// Without `VK_EXT_memory_budget` (`vram.live == false`), post-load `alloc_room` still reports
/// the whole heap without subtracting the uploaded weights. `decide_dense_residency` must keep
/// the pre-load chunk pin and warning in that case so `reclamp_ctx_with_host` does not leave the
/// session at 1024 rows against the unreduced heap, and must keep `spill_armed` false even if the
/// caller passes `device_spill_armed = true`.
///
/// Goes red if `decide_dense_residency` skips `pin_ubatch(cand)` when `!vram.live`, or drops
/// `vram.live` from `spill_armed`.
#[test]
fn non_live_budget_pins_preload_chunk_when_post_load_room_keeps_whole_heap() {
    let case = ResidencyCase {
        ec: EngineConfig::default(),
        total_weights: 5_000 << 20,
        held_weights: 5_000 << 20,
        want: 8_192,
        // Pass true so `assert!(!spill_armed)` covers `&& vram.live` in `decide_dense_residency`.
        spill_armed: true,
        ..ResidencyCase::qwen3_8b_8g()
    };
    let (k, v) = (case.kv_k, case.kv_v);

    let ring = super::placement_ring(&case.cfg, &case.ec, k, v);
    let need_256 = super::dense_resident_need(
        &case.cfg,
        case.total_weights,
        case.want,
        ring,
        256,
        case.align,
        k,
        v,
    );
    let need_128 = super::dense_resident_need(
        &case.cfg,
        case.total_weights,
        case.want,
        ring,
        128,
        case.align,
        k,
        v,
    );
    assert!(need_128 < need_256);

    // Pre-load heap fits 128 rows (+ 1 MiB margin) and rejects 256, 512 and 1024.
    let guard = card_8g(0).guard_headroom;
    let whole_heap = need_128 + (1 << 20) + guard;
    let preload_vram = infr_vulkan::VramInfo {
        total: whole_heap,
        available: whole_heap,
        live: false,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    assert!(
        preload_vram.alloc_room() < need_256,
        "pre-load room must reject 256 rows so the chunk rung lands on 128"
    );
    assert_eq!(
        super::dense_resident_rung(
            &case.cfg,
            &case.ec,
            case.total_weights,
            &preload_vram,
            case.want,
            case.align,
            k,
            v,
        ),
        Some(128),
        "pre-load room must land on the 128-row chunk rung"
    );

    let pins = std::sync::Arc::new(PlacementPins::default());
    let _scope = PlacementScope::enter(std::sync::Arc::clone(&pins));
    let ((resident, spill_armed), preload_warns) = capture_warns(|| case.decide(&preload_vram));
    assert!(resident, "128-row chunk rung must keep weights resident");
    assert!(!spill_armed);
    assert_eq!(
        pins.ubatch.load(std::sync::atomic::Ordering::Relaxed),
        128,
        "non-live budget must pin the pre-load 128-row chunk"
    );
    assert_eq!(super::ubatch_rows(&case.ec), 128);
    assert!(
        preload_warns
            .iter()
            .any(|w| w.contains("dense placement: resident with a 128-row prefill chunk")),
        "non-live budget must emit the pre-load lowered-chunk WARN: {preload_warns:?}"
    );

    // Post-load room on a driver without VK_EXT_memory_budget still reports the whole heap
    // (weights are NOT subtracted), which would easily admit 1024 rows if pre-load left ubatch
    // unpinned.
    let post_whole_heap = preload_vram.alloc_room();
    assert!(
        post_whole_heap > post_load_room_for(&case.cfg, &case.ec, case.want, 1024, k, v),
        "unreduced post-load room must look big enough for 1024 rows"
    );
    let be = RoomOnly::vulkan(post_whole_heap).armed(false);
    let (live, post_warns) = capture_warns(|| {
        super::reclamp_ctx_with_host(&be, &case.cfg, &case.ec, case.want, k, v, ROOMY_HOST)
            .expect("reclamp")
    });
    assert_eq!(
        live,
        super::LiveCtx {
            ctx: case.want,
            k_fmt: k,
            v_fmt: v,
            spilled: false,
        }
    );
    assert_eq!(
        super::ubatch_rows(&case.ec),
        128,
        "reclamp must preserve the pre-load 128-row pin when post-load room does not subtract \
         the weights"
    );
    assert!(
        post_warns.is_empty(),
        "reclamp must not emit a duplicate lowered-chunk WARN: {post_warns:?}"
    );
}

/// A streamed session (`be.dense_paged()`) prefills layer-major by default (`paging.layer_major =
/// None`), so the post-load re-clamp must charge its layer-major residual stream (`stream_layer_major_bytes`)
/// even though `forced_layer_major_bytes` is 0, and must NOT double-charge it when
/// `paging.layer_major = Some(true)` (`forced_layer_major_bytes > 0`). Covers context clamping,
/// chunk lowering, explicit `layer_major = Some(false)`, and pure recurrent-state architectures.
///
/// Goes red if `reclamp_ctx_with_host` passes `streamed = false` to `kv_fit_ctx_in_budget`,
/// omits `session_layer_major_bytes` from pure-recurrent `need_at`, or adds `forced_layer_major_bytes`
/// on top of `stream_layer_major_bytes`.
#[test]
fn streamed_reclamp_charges_layer_major_stream_without_double_charging() {
    let cfg = qwen3_8b();
    let align = super::KvAlign::NONE;
    let (k, v) = (DType::F16, DType::F16);
    let want = 4096usize;
    let ub = 512usize;

    let mut ec_default = EngineConfig::default();
    ec_default.device.ubatch = Some(ub);
    ec_default.device.ubatch_specified = true;
    ec_default.kv.overflow = false;
    assert_eq!(ec_default.paging.layer_major, None);

    let lm = super::layer_major_act_bytes(&cfg, want, ub);
    assert!(lm > 0, "layer-major residual must be nonzero");
    assert_eq!(
        super::forced_layer_major_bytes(&cfg, &ec_default, want, ub),
        0,
        "forced_layer_major_bytes must be 0 when paging.layer_major is unset"
    );
    assert_eq!(
        super::stream_layer_major_bytes(&cfg, &ec_default, want, ub),
        lm
    );

    let base_room = post_load_room_for(&cfg, &ec_default, want, ub, k, v);
    let room_without_lm = base_room + (1 << 20);
    assert!(
        room_without_lm < base_room + lm,
        "room_without_lm ({room_without_lm}) must fit without lm ({base_room}) and reject with lm ({})",
        base_room + lm
    );

    // 1. Resident (`dense_paged = false`) at `room_without_lm` serves `want` whole.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let live = super::reclamp_ctx_with_host(
            &RoomOnly::vulkan(room_without_lm),
            &cfg,
            &ec_default,
            want,
            k,
            v,
            ROOMY_HOST,
        )
        .expect("resident reclamp");
        assert_eq!(
            live,
            super::LiveCtx {
                ctx: want,
                k_fmt: k,
                v_fmt: v,
                spilled: false,
            }
        );
    }

    // 2. Streamed (`dense_paged = true`) with `forced_layer_major_bytes == 0` at `room_without_lm`
    //    must charge `stream_layer_major_bytes` and clamp `ctx` below `want`.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let live = super::reclamp_ctx_with_host(
            &RoomOnly::streaming(room_without_lm),
            &cfg,
            &ec_default,
            want,
            k,
            v,
            ROOMY_HOST,
        )
        .expect("streamed reclamp");
        let expected_fit = super::kv_fit_ctx_in_budget_for(
            &cfg,
            &ec_default,
            room_without_lm - super::POST_KV_DEVICE_RESERVE,
            &[ub],
            align,
            k,
            v,
            true,
        )
        .expect("attention model");
        assert!(
            live.ctx < want,
            "streamed reclamp must charge layer-major stream and clamp below {want}, got {}",
            live.ctx
        );
        assert_eq!(live.ctx, expected_fit);
        assert!(!live.spilled);
    }

    // 3. Streamed with `paging.layer_major = Some(true)` (`forced_layer_major_bytes > 0`) at a room
    //    holding exactly ONE `lm` must serve `want` whole (never double-charged to `2 * lm`).
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut ec_forced = ec_default.clone();
        ec_forced.paging.layer_major = Some(true);
        assert_eq!(
            super::forced_layer_major_bytes(&cfg, &ec_forced, want, ub),
            lm
        );
        let room_one_lm = base_room + lm;
        assert!(room_one_lm < base_room + 2 * lm);
        let live = super::reclamp_ctx_with_host(
            &RoomOnly::streaming(room_one_lm),
            &cfg,
            &ec_forced,
            want,
            k,
            v,
            ROOMY_HOST,
        )
        .expect("forced streamed reclamp");
        assert_eq!(
            live.ctx, want,
            "streamed reclamp with forced_layer_major_bytes > 0 must not double-charge"
        );
        assert!(!live.spilled);
    }

    // 4. Streamed with `paging.layer_major = Some(false)` skips layer-major and serves `want` whole.
    {
        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut ec_off = ec_default.clone();
        ec_off.paging.layer_major = Some(false);
        assert_eq!(super::stream_layer_major_bytes(&cfg, &ec_off, want, ub), 0);
        let live = super::reclamp_ctx_with_host(
            &RoomOnly::streaming(room_without_lm),
            &cfg,
            &ec_off,
            want,
            k,
            v,
            ROOMY_HOST,
        )
        .expect("streamed chunk-major reclamp");
        assert_eq!(live.ctx, want);
        assert!(!live.spilled);
    }

    // 5. Chunk lowering on a streamed session with an unpinned chunk: room fits 512 without `lm`,
    //    rejects 512 with `lm`, and fits 256 with `lm` -> lowers to 256 under `layer_major = None`,
    //    and keeps 512 when `room` has one `lm` and `layer_major = Some(true)`.
    {
        let mut ec_ladder = EngineConfig::default();
        ec_ladder.device.ctx = Some(infr_core::SizeSpec::Bytes(want as u64));
        ec_ladder.kv.overflow = false;
        let lm_256 = super::layer_major_act_bytes(&cfg, want, 256);
        let lm_512 = super::layer_major_act_bytes(&cfg, want, 512);
        let need_256_lm = post_load_room_for(&cfg, &ec_ladder, want, 256, k, v) + lm_256;
        let need_512_no_lm = post_load_room_for(&cfg, &ec_ladder, want, 512, k, v);
        let need_512_lm = need_512_no_lm + lm_512;
        assert!(
            need_256_lm <= need_512_no_lm && need_512_no_lm + (1 << 20) < need_512_lm,
            "need_256_lm={need_256_lm}, need_512_no_lm={need_512_no_lm}, need_512_lm={need_512_lm}"
        );

        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let live = super::reclamp_ctx_with_host(
            &RoomOnly::streaming(need_512_no_lm + (1 << 20)),
            &cfg,
            &ec_ladder,
            want,
            k,
            v,
            ROOMY_HOST,
        )
        .expect("streamed chunk lowering");
        assert_eq!(live.ctx, want);
        assert_eq!(
            super::ubatch_rows(&ec_ladder),
            256,
            "streamed reclamp must lower 512 -> 256 when layer-major stream pushes 512 over budget"
        );

        let _scope2 = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut ec_ladder_forced = ec_ladder.clone();
        ec_ladder_forced.paging.layer_major = Some(true);
        let live_forced = super::reclamp_ctx_with_host(
            &RoomOnly::streaming(need_512_lm),
            &cfg,
            &ec_ladder_forced,
            want,
            k,
            v,
            ROOMY_HOST,
        )
        .expect("forced streamed chunk keeping");
        assert_eq!(live_forced.ctx, want);
        assert_eq!(
            super::ubatch_rows(&ec_ladder_forced),
            512,
            "streamed reclamp with layer_major = Some(true) must not double-charge down to 256"
        );
    }

    // 6. Pure recurrent-state arch with `dense_paged = true` and `layer_major = None` charges
    //    `stream_layer_major_bytes` in `need_at`, and does not double-charge when `Some(true)`.
    {
        let recurrent = Config {
            n_layer: 72,
            n_embd: 4096,
            n_ff: 12288,
            vocab: 151_936,
            n_ctx_train: 32_768,
            qwen35: true,
            full_attn_interval: 0,
            ssm_d_conv: 4,
            ssm_d_inner: 4096,
            ssm_d_state: 128,
            ssm_n_group: 16,
            ssm_dt_rank: 32,
            ..Default::default()
        };
        let r_want = 4096usize;
        let ec_rec = EngineConfig::default();
        let lm_256 = super::layer_major_act_bytes(&recurrent, r_want, 256);
        let lm_512 = super::layer_major_act_bytes(&recurrent, r_want, 512);
        let need_256_lm = post_load_room_for(&recurrent, &ec_rec, r_want, 256, k, v) + lm_256;
        let need_512_no_lm = post_load_room_for(&recurrent, &ec_rec, r_want, 512, k, v);
        let need_512_lm = need_512_no_lm + lm_512;
        assert!(need_256_lm <= need_512_no_lm && need_512_no_lm + (1 << 20) < need_512_lm);

        let _scope = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let live = super::reclamp_ctx_with_host(
            &RoomOnly::streaming(need_512_no_lm + (1 << 20)).armed(true),
            &recurrent,
            &ec_rec,
            r_want,
            k,
            v,
            ROOMY_HOST,
        )
        .expect("streamed recurrent reclamp");
        assert!(!live.spilled);
        assert_eq!(
            super::ubatch_rows(&ec_rec),
            256,
            "streamed pure-recurrent reclamp must charge layer-major residual and pick 256"
        );

        let _scope2 = PlacementScope::enter(std::sync::Arc::new(PlacementPins::default()));
        let mut ec_rec_forced = ec_rec.clone();
        ec_rec_forced.paging.layer_major = Some(true);
        let live_forced = super::reclamp_ctx_with_host(
            &RoomOnly::streaming(need_512_lm).armed(true),
            &recurrent,
            &ec_rec_forced,
            r_want,
            k,
            v,
            ROOMY_HOST,
        )
        .expect("forced streamed recurrent reclamp");
        assert!(!live_forced.spilled);
        assert_eq!(
            super::ubatch_rows(&ec_rec_forced),
            512,
            "forced streamed pure-recurrent reclamp must not double-charge down to 256"
        );
    }
}
