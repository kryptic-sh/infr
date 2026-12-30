//! The context fit before the load against the room and the commits after it.

use super::super::{DenseVulkanSession, SeamModel, open_backend};
use super::harness::{
    Heaps, MIB, heap_deltas, in_use, limited_cfg, load, qwen3_06b, qwen35_08b, reader,
    retry_if_moved, slot,
};
use crate::seam::{KvAlign, MIN_SESSION_CTX, dense_act_reserve_with_kv, kv_bytes_estimate_fmt};
use infr_core::DType;
use infr_core::backend::Backend;

/// How far the context a session opens with may exceed the one it runs with, priced as the KV
/// cache and activation reserve the difference would have cost: what the device may lose to
/// another process, or to memory the pre-load fit cannot price, between the session opening and
/// the KV allocation. A whole arena block of weights the fit failed to price would be past it.
const AGREEMENT_SLACK: u64 = 16 * MIB;

/// How one auto-sized session on a limited device ended.
enum AutoEnd {
    /// The session refused to open. Opening loads no weights, so none were.
    RefusedBeforeLoad(String),
    /// The session opened with `opened` tokens and its first generation failed once the
    /// weights had taken `weights_took` bytes of the device's room.
    RefusedAfterLoad {
        opened: usize,
        weights_took: u64,
        err: String,
    },
    /// The session ran: it opened with `opened` tokens and its slot holds `ctx`, `excess` being
    /// what the cache and activation reserve of the tokens it lost would have cost. `staging`
    /// is the ring's price as the backend reports it (`VulkanBackend::weight_load_cost`), and
    /// `check` is what the fit priced against what the load committed.
    Ran {
        opened: usize,
        ctx: usize,
        k_fmt: DType,
        v_fmt: DType,
        excess: u64,
        staging: u64,
        check: LoadCheck,
    },
}

/// What the fit before a weight load priced, against what the load committed, for one session.
struct LoadCheck {
    /// What the fit held for the load: `held.weights + held.staging`.
    priced: u64,
    /// The arena floor of the resident load and the allowance the fit added to it
    /// (`held.weights - floor`, read from the fit's own figure, so it is the backend's
    /// `memory.weight_overhead_bp` and not the default). `None` for a streamed fit, which
    /// prices its weights another way and is not checked.
    floor_allowance: Option<(u64, u64)>,
    /// What the load committed: the device-local heaps' usage (every heap on a unified-memory
    /// part, as the guard counts them) between the open and where the cold init read
    /// `heaps_after_load`, the ring already freed and no release in the span. `None` when the
    /// runner recorded no readings.
    committed: Option<u64>,
    /// The readings of the row ([`load_readings`]).
    readings: String,
}

impl LoadCheck {
    /// The row's failures: `committed` must not pass `priced` (the fit never under-prices),
    /// and `priced` may not pass `committed` by more than the ring's price and the allowance
    /// the fit used. Nothing is checked for a streamed fit; a resident one with no reading
    /// fails, so the check cannot pass by measuring nothing.
    ///
    /// The second bound is narrow, and it is not a check on `memory.weight_overhead_bp`:
    /// `priced - committed` is the allowance plus `floor - committed` plus the staging held,
    /// so it fires only where the load commits less than the floor (an arena that opened
    /// fewer blocks than priced, or a unit the fit counts and the run never uploads) or where
    /// `held.staging` exceeds the ring's price. An allowance set too large widens its own
    /// bound and passes; the probe (`weight_commit_over_floor_by_model`) is what sizes it.
    fn failures(&self, what: &str, staging: u64) -> Vec<String> {
        let (Some((floor, allowance)), committed) = (self.floor_allowance, self.committed) else {
            return Vec::new();
        };
        let Some(committed) = committed else {
            return vec![format!(
                "{what}: the cold init recorded no heap readings, so the load's commitment \
                 is unmeasured"
            )];
        };
        let mut fails = Vec::new();
        if committed > self.priced {
            fails.push(format!(
                "{what}: the load committed {committed} bytes, past the {} the fit priced \
                 (floor {floor} + allowance {allowance} + staging held {}): an under-priced \
                 load",
                self.priced,
                self.priced - floor - allowance
            ));
        }
        if self.priced.saturating_sub(committed) > staging + allowance {
            fails.push(format!(
                "{what}: the fit priced {} bytes the load did not commit ({committed}), past \
                 the staging ring's {staging} and the {allowance}-byte allowance it used",
                self.priced - committed
            ));
        }
        fails
    }
}

/// Open the default session of the model at `path` with the device limited to `room_mib` above
/// the bytes in use as [`in_use`] reads them just before, and generate a few tokens, reporting
/// where it stopped.
fn auto_run(path: &std::path::Path, room_mib: u64) -> AutoEnd {
    let used = in_use().expect("a backend opened for the sweep");
    let model = load(path, used + room_mib * MIB, None);
    let mut sess = match model.vulkan_session_default() {
        Ok(sess) => sess,
        Err(e) => return AutoEnd::RefusedBeforeLoad(e.to_string()),
    };
    let opened = sess.max_ctx;
    let before = sess.be.alloc_room();
    let driver_free_before = sess.be.driver_vram().available;
    let heaps_before = sess.be.heap_readings();
    let held_before = sess.be.vram().held;
    let held = if sess.ext.0.is_dense_stream_fit() {
        let (weights, staging) =
            crate::seam::dense_stream_load_held(&sess.be, &model.gguf, &model.cfg, &model.ecfg)
                .expect("a streamed fit has streamable groups");
        super::super::PreloadHeld {
            weights,
            staging,
            reserve: crate::seam::POST_KV_DEVICE_RESERVE,
        }
    } else {
        model.preload_held(&sess.be)
    };
    if let Err(e) =
        model.generate_vulkan_session(&mut sess, "The capital of France is", 4, None, |_| {})
    {
        return AutoEnd::RefusedAfterLoad {
            opened,
            weights_took: (before + held_before)
                .saturating_sub(sess.be.alloc_room() + sess.be.vram().held),
            err: e.to_string(),
        };
    }
    let (_, kv) = slot(&sess);
    let _scope = crate::seam::PlacementScope::enter(sess.pins().clone());
    let align = KvAlign::of(&sess.be);
    let cost = |ctx: usize| {
        kv_bytes_estimate_fmt(
            &model.cfg, ctx, kv.kv_ring, kv.ubatch, align, kv.k_fmt, kv.v_fmt,
        ) + dense_act_reserve_with_kv(&model.cfg, ctx, kv.ubatch, kv.kv_ring, kv.k_fmt, kv.v_fmt)
    };
    let room_after = kv.room_after_load.expect("a Vulkan room");
    let check = load_check(
        &model,
        &sess,
        &held,
        LoadReadings {
            used,
            driver_free_before,
            before,
            room_after,
            reclaimable_after: kv.reclaimable_after_load.unwrap_or(0),
            heaps_before,
            held_before,
            heaps_mid: kv.heaps_after_load.clone(),
        },
    );
    AutoEnd::Ran {
        opened,
        ctx: kv.max_ctx,
        k_fmt: kv.k_fmt,
        v_fmt: kv.v_fmt,
        excess: cost(opened).saturating_sub(cost(kv.max_ctx)),
        // From the backend, not from what the fit priced, so a fit that over-prices the ring
        // cannot widen its own bound.
        staging: sess.be.weight_load_cost().staging,
        check,
    }
}

/// The readings one load is judged on.
struct LoadReadings {
    /// `in_use()` before the session opened.
    used: u64,
    /// `driver_vram().available` once it had opened.
    driver_free_before: u64,
    /// `alloc_room()` once it had opened, before any weight loaded.
    before: u64,
    /// `DeviceMemory::alloc_room` where the load ended (`SeamKv::room_after_load`), before
    /// the cold init's release, as `before` is read before any.
    room_after: u64,
    /// `DeviceMemory::reclaimable` beside `room_after`, before the release.
    reclaimable_after: u64,
    heaps_before: Heaps,
    held_before: u64,
    /// The heaps where the cold init read `room_after` (`SeamKv::heaps_after_load`), `None`
    /// where it recorded none.
    heaps_mid: Option<Heaps>,
}

/// The arena floor of the resident load of `model` on `be`, and the allowance the fit adds to
/// it at `be`'s `memory.weight_overhead_bp`.
fn resident_floor(model: &SeamModel, be: &infr_vulkan::VulkanBackend) -> u64 {
    let caps = be.capabilities();
    let units = crate::seam::weight_upload_units_for(
        &model.gguf,
        &model.cfg,
        &model.ecfg,
        caps.combined_gu,
        caps.exl3,
        caps.embed_gather,
        |nh, kv_lora, qk_nope, v_hd| be.mla_native_q8_weights(nh, kv_lora, qk_nope, v_hd),
        |_| true,
    );
    crate::seam::weight_arena_floor(&units, be.weight_load_cost())
}

/// One session's [`LoadCheck`]: the fit's figures beside the load's measured commitment, with
/// the readings behind them as one line of the row (diagnostic output).
///
/// `unused` in the row is `(held.weights + held.staging) - took`, where
/// `took = (before + held_before) - (room_after_load + reclaimable_after_load)` is the
/// difference of two readings of the guard's room plus what the backend holds that nothing
/// uses, so a release between them is not counted as the load's. It moves with the
/// driver's `heapBudget` as well as with the load, which is why the assertions read the usage
/// delta instead.
fn load_check(
    model: &SeamModel,
    sess: &DenseVulkanSession,
    held: &super::super::PreloadHeld,
    r: LoadReadings,
) -> LoadCheck {
    let priced = held.weights + held.staging;
    let floor = (!sess.ext.0.is_dense_stream_fit()).then(|| resident_floor(model, &sess.be));
    let floor_allowance = floor.map(|floor| (floor, held.weights - floor));
    let uma = sess.be.capabilities().unified_memory;
    let deltas = r
        .heaps_mid
        .as_ref()
        .map(|mid| heap_deltas(uma, &r.heaps_before, mid));
    let took = (r.before + r.held_before).saturating_sub(r.room_after + r.reclaimable_after);
    let split = floor_allowance.map_or_else(
        || "floor n/a (streamed fit) allowance n/a".to_string(),
        |(floor, allowance)| format!("floor {floor} allowance {allowance}"),
    );
    // Per heap, `heapBudget` and `heapUsage` at three points: after the open, where the cold
    // init read `room_after_load` (`-` where it recorded none), and after the generation
    // (the cache, the activations and the first forward are in the device-local heap's
    // figures by then).
    let end = sess.be.heap_readings();
    let cell = |h: Option<&(u64, bool, u64, u64)>| {
        h.map_or_else(|| "-".to_string(), |h| format!("{}/{}", h.2, h.3))
    };
    let heaps: Vec<String> = r
        .heaps_before
        .iter()
        .enumerate()
        .map(|(i, b)| {
            format!(
                "heap{i}({}{} MiB) budget/usage open {}/{} weights {} end {}",
                if b.1 { "local " } else { "" },
                b.0 >> 20,
                b.2,
                b.3,
                cell(r.heaps_mid.as_ref().and_then(|m| m.get(i))),
                cell(end.get(i))
            )
        })
        .collect();
    let readings = format!(
        "priced {priced} (weights {} = {split}, staging {}); committed {} budget drift {}; \
         unused {}; {}; held (activations and empty blocks) {} -> {}; in_use {} \
         driver_free_after_open {} before {} room_after_load {} took {took}",
        held.weights,
        held.staging,
        deltas.map_or_else(|| "n/a".to_string(), |d| d.0.to_string()),
        deltas.map_or_else(|| "n/a".to_string(), |d| format!("{:+}", d.1)),
        priced as i64 - took as i64,
        heaps.join(", "),
        r.held_before,
        sess.be.vram().held,
        r.used,
        r.driver_free_before,
        r.before,
        r.room_after,
    );
    LoadCheck {
        priced,
        floor_allowance,
        committed: deltas.map(|d| d.0),
        readings,
    }
}

/// The two load bounds fail where they should and pass where they should, on figures measured
/// on the MX550 for Qwen3-0.6B (`docs/kernel-tuning.md`, `memory.weight_overhead_bp`). A bound
/// that never fires would pass every load.
#[test]
fn the_load_bounds_fail_where_they_should() {
    let check = |floor_allowance, committed, priced| LoadCheck {
        priced,
        floor_allowance,
        committed,
        readings: String::new(),
    };
    const FLOOR: u64 = 396_061_696;
    const ALLOWANCE: u64 = 7_921_234;
    const COMMITTED: u64 = 396_361_728;
    // The fit as it is, with the ring in system memory (price 0): both bounds hold.
    let ok = check(Some((FLOOR, ALLOWANCE)), Some(COMMITTED), FLOOR + ALLOWANCE);
    assert!(ok.failures("ok", 0).is_empty());
    // The allowance at 0 prices exactly the floor, and the load commits 300,032 past it: an
    // under-priced load, which the first bound catches.
    let bare = check(Some((FLOOR, 0)), Some(COMMITTED), FLOOR);
    let fails = bare.failures("bare", 0);
    assert_eq!(fails.len(), 1, "{fails:?}");
    assert!(fails[0].contains("under-priced"), "{fails:?}");
    // A fit that prices a whole ring the load never took, with no ring to excuse it, is past
    // the second bound; the ring's own price excuses exactly that much.
    let ring = 128 << 20;
    let held_ring = check(
        Some((FLOOR, ALLOWANCE)),
        Some(COMMITTED),
        FLOOR + ALLOWANCE + ring,
    );
    assert_eq!(held_ring.failures("ring", 0).len(), 1);
    assert!(held_ring.failures("ring", ring).is_empty());
    // One byte past what the ring and the allowance excuse still fails.
    let past = check(
        Some((FLOOR, ALLOWANCE)),
        Some(COMMITTED),
        COMMITTED + ALLOWANCE + 1,
    );
    assert_eq!(past.failures("past", 0).len(), 1);
    // A resident run with no reading fails; a streamed one is not held to the bounds.
    assert_eq!(
        check(Some((FLOOR, ALLOWANCE)), None, FLOOR)
            .failures("none", 0)
            .len(),
        1
    );
    assert!(
        check(None, Some(COMMITTED), 0)
            .failures("streamed", 0)
            .is_empty()
    );
}

/// `heap_deltas` counts the device-local heaps only (every heap on a unified-memory part): the
/// card's heap and the BAR window, not system memory.
#[test]
fn heap_deltas_count_the_heaps_the_guard_counts() {
    // The MX550's heaps: the card's, system memory, and the 246 MiB BAR window, which is
    // device-local too and so counted.
    let open: Heaps = vec![
        (2048 * MIB, true, 1_800 * MIB, 8_781_824),
        (7000 * MIB, false, 6_000 * MIB, 1 << 20),
        (246 * MIB, true, 200 * MIB, 12_582_912),
    ];
    let mut mid = open.clone();
    mid[0].3 += 396_361_728;
    mid[0].2 += 983_040;
    mid[1].3 += 5 << 20;
    mid[2].3 += 4 << 20;
    assert_eq!(
        heap_deltas(false, &open, &mid),
        (396_361_728 + (4 << 20), 983_040)
    );
    // On unified memory every heap is the guard's.
    assert_eq!(
        heap_deltas(true, &open, &mid),
        (396_361_728 + (5 << 20) + (4 << 20), 983_040)
    );
    // A heap that is not device-local leaves the delta alone.
    let mut host_only = open.clone();
    host_only[1].3 += 64 << 20;
    assert_eq!(heap_deltas(false, &open, &host_only), (0, 0));
    // A heap whose usage fell does not make the commitment negative.
    let mut less = open.clone();
    less[0].3 -= 4096;
    assert_eq!(heap_deltas(false, &open, &less).0, 0);
}

/// The cold init's context fit reads the room after the weight load has freed its upload
/// staging ring: the ring holds memory after the last weight upload and none once the
/// re-clamp reads the room, so the fit does not hold back memory that is about to be freed.
/// On the MX550 that held-back ring was part of why Qwen3-1.7B was refused at every context.
/// Skips, saying so, on a device whose load writes its weights without the ring.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn the_context_fit_reads_the_room_with_the_upload_staging_freed() {
    let Some(path) = qwen3_06b() else {
        return;
    };
    if reader().is_none() {
        return;
    }
    let model = load(&path, u64::MAX, Some(MIN_SESSION_CTX));
    let mut sess = model.vulkan_session_default().expect("the session opens");
    model
        .generate_vulkan_session(&mut sess, "The capital of France is", 1, None, |_| {})
        .expect("the generation runs");
    let (_, kv) = slot(&sess);
    let (at_load_end, at_fit) = kv
        .staging_ring
        .expect("a single-device Vulkan session records its staging ring");
    if at_load_end == 0 {
        infr_testkit::note_skip(&format_args!(
            "{} wrote the weights without the staging ring",
            sess.be.capabilities().name
        ));
        return;
    }
    assert_eq!(
        at_fit, 0,
        "the fit read the room with the {at_load_end}-byte upload staging ring still allocated"
    );
}

/// The context the default session opens with is the one it runs with, to within
/// [`AGREEMENT_SLACK`], across rooms from where nothing fits to where the clamp barely binds,
/// on both cached models — the rooms where the fit before the load, when it priced neither the
/// weights' memory past their footprint nor the driver's reserve, promised a context the
/// measurement after it refused or cut (measured with this test on 2026-11-24: Qwen3-0.6B
/// refused after a full load at 1000 MiB, run with 524 tokens at 1100 and 980 at 1150;
/// Qwen3.5-0.8B refused after a full load at 1100 and 1200 MiB; every run cut by about 395 MB
/// and 413 MB of context). A room that cannot hold a usable context is refused before the
/// weights load, and no run keeps less than [`MIN_SESSION_CTX`].
///
/// What the fit prices is held to what the load commits, which is the device-local heaps'
/// usage between the open and where the cold init reads the room, its staging ring freed
/// (`heap_deltas`), not the difference of the two room readings: `alloc_room` also moves with
/// the driver's `heapBudget`, which rises during a load on the MX550 and made a load look
/// smaller than the arena's floor (the figures are in docs/kernel-tuning.md, "Finding, settled
/// 2026-12-13 (the one remaining failure of the 32 MiB set)").
/// Two bounds, on every resident run ([`LoadCheck::failures`]): the load commits no more than
/// the fit priced (a fit never under-prices), and the fit priced no more than the load
/// committed beyond the staging ring's price as the backend reports it (`weight_load_cost`'s
/// `staging`: the ring's bytes, twice them where the guard charges the ring's heap twice, or 0
/// in system memory) and the allowance the fit itself added (`memory.weight_overhead_bp`).
/// The budget drift is printed beside them as the driver's observed behaviour. A streamed fit
/// is not held to either bound. A run with every row streamed or refused fails, so the bounds
/// cannot pass by never running.
///
/// A room that fails while the device's memory in use moved across its run (another process
/// on the GPU: observed once on the RX 7900 XTX, 77 MB taken during one run and kept) is run
/// once more ([`retry_if_moved`]), and fails the test only if it fails again.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn auto_ctx_before_the_load_is_the_ctx_after_it() {
    if reader().is_none() {
        return;
    }
    let mut failed = Vec::new();
    // Rows that ran, and those among them held to the load bounds.
    let (ran_rows, checked_rows) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
    for (name, path, rooms) in [
        (
            "Qwen3-0.6B",
            qwen3_06b(),
            &[
                1000, 1100, 1150, 1200, 1300, 1400, 1536, 1600, 1800, 2000, 2300, 2600,
            ][..],
        ),
        (
            "Qwen3.5-0.8B",
            qwen35_08b(),
            &[
                1100, 1200, 1280, 1300, 1350, 1400, 1500, 1700, 2000, 2400, 2800, 3200,
            ][..],
        ),
    ] {
        let Some(path) = path else {
            continue;
        };
        // One room's run judged: the row it prints and what it failed.
        let judge = |room: u64, end: AutoEnd| -> (String, Vec<String>) {
            let mut fails = Vec::new();
            let row = match end {
                AutoEnd::RefusedBeforeLoad(e) => {
                    format!(
                        "refused before the load: {}",
                        e.lines().next().unwrap_or("")
                    )
                }
                AutoEnd::RefusedAfterLoad {
                    opened,
                    weights_took,
                    err,
                } => {
                    fails.push(format!(
                        "{name} at {room} MiB: opened with {opened} tokens, refused after the \
                         weights took {weights_took} bytes: {err}"
                    ));
                    format!("opened {opened}, refused after the load: {err}")
                }
                AutoEnd::Ran {
                    opened,
                    ctx,
                    k_fmt,
                    v_fmt,
                    excess,
                    staging,
                    check,
                } => {
                    ran_rows.set(ran_rows.get() + 1);
                    if ctx < MIN_SESSION_CTX {
                        fails.push(format!("{name} at {room} MiB: ran with {ctx} tokens"));
                    }
                    if excess > AGREEMENT_SLACK {
                        fails.push(format!(
                            "{name} at {room} MiB: opened with {opened} tokens, ran with \
                             {ctx}: {excess} bytes promised and not held"
                        ));
                    }
                    if check.floor_allowance.is_some() {
                        checked_rows.set(checked_rows.get() + 1);
                    }
                    fails.extend(check.failures(&format!("{name} at {room} MiB"), staging));
                    format!(
                        "opened {opened}, ran {ctx} ({k_fmt:?}/{v_fmt:?}), excess {excess}, \
                         a {staging}-byte ring [{}]",
                        check.readings
                    )
                }
            };
            (row, fails)
        };
        for &room in rooms {
            let ran = retry_if_moved(format!("{name} at {room} MiB"), || {
                let (row, fails) = judge(room, auto_run(&path, room));
                eprintln!("{name} at {room} MiB: {row}");
                if fails.is_empty() { Ok(()) } else { Err(fails) }
            });
            failed.extend(ran.err().unwrap_or_default());
        }
    }
    if ran_rows.get() > 0 && checked_rows.get() == 0 {
        failed.push(format!(
            "{} rows ran and none was a resident load, so the load bounds were never checked",
            ran_rows.get()
        ));
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// What a resident weight load commits beyond the arena's floor, per cached model: the load of
/// each model that fits the device is run under no limit, and the device-local heaps' usage
/// between the open and where the cold init reads the room (`heap_deltas`) is printed less
/// [`resident_floor`], in bytes and in parts per ten thousand of the floor (the unit of
/// `memory.weight_overhead_bp`), beside the heaps' `heapBudget` drift. It asserts nothing but
/// that something was measured: it exists to size a device's `memory.weight_overhead_bp` row
/// from the models that device runs. A model that is not cached, does not fit, or loads
/// streamed or paged is skipped with a line saying so.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn weight_commit_over_floor_by_model() {
    if infr_testkit::measurement_only() {
        return;
    }
    let Some(reader) = reader() else {
        return;
    };
    let mut measured = 0;
    for (name, repo, file) in [
        (
            "Qwen3-0.6B",
            "unsloth/Qwen3-0.6B-GGUF",
            "Qwen3-0.6B-Q4_K_M.gguf",
        ),
        (
            "Qwen3-1.7B",
            "unsloth/Qwen3-1.7B-GGUF",
            "Qwen3-1.7B-Q4_K_M.gguf",
        ),
        (
            "Qwen3.5-0.8B",
            "unsloth/Qwen3.5-0.8B-GGUF",
            "Qwen3.5-0.8B-Q4_K_M.gguf",
        ),
        (
            "Ternary-Bonsai-1.7B",
            "prism-ml/Ternary-Bonsai-1.7B-gguf",
            "Ternary-Bonsai-1.7B-Q2_0_g64.gguf",
        ),
        (
            "Ternary-Bonsai-4B",
            "prism-ml/Ternary-Bonsai-4B-gguf",
            "Ternary-Bonsai-4B-Q2_0_g64.gguf",
        ),
        (
            "Ternary-Bonsai-8B",
            "prism-ml/Ternary-Bonsai-8B-gguf",
            "Ternary-Bonsai-8B-Q2_0_g64.gguf",
        ),
        (
            "Ternary-Bonsai-2-2B",
            "prism-ml/Ternary-Bonsai-2-2B-gguf",
            "Ternary-Bonsai-2-2B-Q2_0.gguf",
        ),
        (
            "Qwen3-30B-A3B",
            "unsloth/Qwen3-30B-A3B-GGUF",
            "Qwen3-30B-A3B-Q4_K_M.gguf",
        ),
    ] {
        let Some(path) = crate::test_hub_gguf_optional(repo, file) else {
            continue;
        };
        let file_bytes = std::fs::metadata(&path).map_or(u64::MAX, |m| m.len());
        // What the last session freed has landed before the free figure is read.
        in_use();
        let free = reader.driver_vram().available;
        if file_bytes.saturating_add(256 * MIB) > free {
            infr_testkit::note_skip(&format_args!(
                "{name} ({file_bytes} bytes) does not fit the {free} bytes the device has free"
            ));
            continue;
        }
        let model = load(&path, u64::MAX, Some(MIN_SESSION_CTX));
        let mut sess = match model.vulkan_session_default() {
            Ok(sess) => sess,
            Err(e) => {
                infr_testkit::note_skip(&format_args!("{name}: the session did not open: {e}"));
                continue;
            }
        };
        if sess.ext.0.is_dense_stream_fit() {
            infr_testkit::note_skip(&format_args!("{name} loads streamed, not resident"));
            continue;
        }
        let heaps_before = sess.be.heap_readings();
        if let Err(e) =
            model.generate_vulkan_session(&mut sess, "The capital of France is", 1, None, |_| {})
        {
            infr_testkit::note_skip(&format_args!("{name}: the load failed: {e}"));
            continue;
        }
        // A paged fit uploads only the weights it keeps resident, so `resident_floor` (every
        // expert counted) is not its floor.
        if sess.be.moe_paged() || sess.be.dense_paged() {
            infr_testkit::note_skip(&format_args!("{name} loads paged, not resident"));
            continue;
        }
        let (_, kv) = slot(&sess);
        let Some(mid) = kv.heaps_after_load.as_ref() else {
            infr_testkit::note_skip(&format_args!(
                "{name}: the cold init recorded no heap readings"
            ));
            continue;
        };
        let floor = resident_floor(&model, &sess.be);
        let (committed, budget_drift) =
            heap_deltas(sess.be.capabilities().unified_memory, &heaps_before, mid);
        let over = committed as i64 - floor as i64;
        eprintln!(
            "{name} on {}: floor {floor} committed {committed} over {over:+} bytes = \
             {:+.2} per ten thousand of the floor; budget drift {budget_drift:+}; \
             memory.weight_overhead_bp in force {}",
            sess.be.capabilities().name,
            over as f64 * 10_000.0 / floor as f64,
            sess.be.weight_overhead_bp()
        );
        measured += 1;
    }
    assert!(
        measured > 0,
        "no cached model fit and loaded resident, so nothing was measured"
    );
}

/// What the resident weight arena really opens for a model's upload units, against the floor
/// the fit before the load prices it at (`crate::seam::weight_arena_floor`): every unit is
/// allocated as a weight on a fresh backend, in file order with the concatenated units last,
/// and the blocks are counted. A unit of at least a block gets a block of its own size and the
/// rest share blocks of `block_min`, so the count prices the commitment; it is never below
/// the floor, and above it by no more than first-fit can strand — less than the largest shared
/// unit in every shared block. The block sizes come from the placement rule, not a read of the
/// device, so this checks how many blocks the arena opens, not what the driver commits for
/// each.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn arena_commits_its_floor_for_a_model() {
    use infr_core::backend::BufferUsage;
    for (name, path) in [("Qwen3-0.6B", qwen3_06b()), ("Qwen3.5-0.8B", qwen35_08b())] {
        let Some(path) = path else {
            continue;
        };
        let Some(vk) =
            infr_testkit::gpu_or_skip_noted(open_backend(None, limited_cfg(u64::MAX, None)))
        else {
            return;
        };
        let model = load(&path, u64::MAX, None);
        let units = crate::seam::weight_upload_units(
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            vk.capabilities().combined_gu,
            vk.capabilities().exl3,
        );
        let cost = vk.weight_load_cost();
        let floor = crate::seam::weight_arena_floor(&units, cost);
        let round = |u: u64| u.max(1).next_multiple_of(cost.align);
        let (whole, shared): (Vec<u64>, Vec<u64>) = units
            .iter()
            .map(|&u| round(u))
            .partition(|&u| u >= cost.block_min);
        let before = vk.device_memory_allocations();
        let held: Vec<_> = units
            .iter()
            .map(|&u| {
                vk.alloc(u as usize, BufferUsage::Weights)
                    .expect("a weight allocation")
            })
            .collect();
        let opened = vk.device_memory_allocations() - before;
        drop(held);
        let shared_blocks = opened - whole.len() as u64;
        let committed = whole.iter().sum::<u64>() + shared_blocks * cost.block_min;
        let largest_shared = shared.iter().copied().max().unwrap_or(0);
        let tail_bound = shared_blocks * largest_shared;
        eprintln!(
            "{name}: {} units ({} whole), {opened} blocks; floor {floor}, arena {committed} \
             ({:+}), bound {tail_bound}; {cost:?}",
            units.len(),
            whole.len(),
            committed as i64 - floor as i64,
        );
        assert!(
            committed >= floor,
            "{name}: the arena committed {committed}, below the floor {floor}"
        );
        assert!(
            committed - floor <= tail_bound,
            "{name}: the arena committed {committed}, {} past the floor {floor}, more than \
             first-fit can strand ({tail_bound})",
            committed - floor
        );
    }
}
