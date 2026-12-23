//! The spilled KV cache: split, refusals, re-clamp and the post-load rung.

use super::*;

/// The split the pre-load spill check runs prices the footprint the refusal retake took, and
/// the reserve the way the re-clamp prices it: a load whose layers stream holds the
/// layer-major residual stream back, so the same device room seats less of the cache in VRAM.
/// A window whose streamed footprint leaves it wholly in VRAM is admitted; the resident
/// footprint (what the check used to price for every model) spills the whole cache to the host
/// and is refused, and so is a streamed footprint that leaves too little.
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
    // The resident footprint, which the check used to price regardless: the room is gone and
    // the whole cache spills — more than the 64 MiB host can spare.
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

/// `post_load_ctx` as it stood before B62's spill reached the explicit window (HEAD 21c005f6),
/// transcribed without the q8_0 rung the automatic-q8 removal took out, for the equivalence
/// check below.
fn post_load_ctx_before_b62(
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

/// The re-clamp's rule is the one it was wherever the spill is not armed, over every window
/// and fit at and around each boundary (zero, the minimum, the window), both window
/// kinds; with the spill armed only an explicit window that does not fit changes, from
/// "served as asked" to "spilled as asked", the same window either way.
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
                    let was = post_load_ctx_before_b62(want, explicit, overflow, fit);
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
/// over every `paging.layer_major` setting, with and without `kv.overflow_reserve_mb`; where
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
                    ec.kv.overflow_reserve_mb = margin;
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

/// The KV refuse rung reads the spill flag it is handed where it read `kv.overflow` before:
/// with the flag off nothing changes, over buffers past, at and under the room, with and
/// without the guard, on either kind of device; with it on, only a unified-memory device (where
/// nothing spills) now refuses, and exactly what the rung refuses without the flag.
#[test]
fn kv_refuse_rung_reads_the_armed_spill() {
    let (k, v) = (DType::F16, DType::F16);
    let mib = 1usize << 20;
    let sizes = vec![(64 * mib, 64 * mib); 4];
    let need = 512 * (mib as u64);
    // `refuse_unallocatable_kv` as it stood at HEAD 21c005f6: whether it refused.
    let before = |room: Option<u64>, ec: &EngineConfig| {
        room.is_some_and(|r| !ec.kv.overflow && !ec.kernels.vulkan.no_vram_guard && need > r)
    };
    for room in [None, Some(0), Some(need - 1), Some(need), Some(need + 1)] {
        for overflow in [false, true] {
            for no_guard in [false, true] {
                for unified in [false, true] {
                    let mut ec = EngineConfig::default();
                    ec.kv.overflow = overflow;
                    ec.kernels.vulkan.no_vram_guard = no_guard;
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

/// The diagnostic cap (`kv.overflow_vram_mb`) is part of the split as it is of the allocation:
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
/// it is forced on — the generic driver's reserve, the margin `kv.overflow_reserve_mb` in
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
        ec.kv.overflow_reserve_mb = margin;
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

/// The pre-load ladder's order (B62): the clamp, then the spill, then the refusal, for a window
/// the session chose and one the user set, with `kv.overflow` off and on, in every room shape:
/// the window fits, fits only cut, fits only below the minimum, and fits nowhere. A q8_0 cache
/// is no rung: where f16 does not fit the answer is a clamp, a spill or a refusal, never a
/// lower precision.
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
                    + super::dense_act_reserve_at(&cfg, ctx, ub)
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
