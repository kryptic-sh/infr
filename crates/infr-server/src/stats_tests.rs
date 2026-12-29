use super::*;
use crate::chat::non_streaming;
use crate::tests::{EchoGen, FailGen, deadline_entry, test_count, test_ctx, user_msg};

// --- request / throughput logging ---------------------------------------

/// A finished request, spelled out so a test can fold one in without running a generator.
///
/// Defaults to "all of its deltas are in window 0, which is still open" — the ordinary case
/// where no drain intervened. [`rec_in_window`] is for the case that does.
fn rec(prompt: u32, gen_tokens: u32, deltas: u64) -> ReqRecord {
    rec_in_window(prompt, gen_tokens, deltas, 0, deltas)
}

/// A finished request whose deltas landed in a specific stats window.
fn rec_in_window(
    prompt: u32,
    gen_tokens: u32,
    deltas: u64,
    window: u64,
    deltas_in_window: u64,
) -> ReqRecord {
    ReqRecord {
        prompt_tokens: prompt,
        cached_prompt_tokens: 0,
        gen_tokens,
        deltas,
        window,
        deltas_in_window,
        model_window: 0,
        model_deltas_in_window: 0,
        prefill: Duration::from_millis(100),
        decode: Duration::from_millis(400),
        total: Duration::from_millis(500),
        timed: deltas > 0,
        finish: Finish::Stop,
    }
}

/// Calls that all arrive as generation ends leave no decode time, not an enormous speed.
#[test]
fn a_reply_with_no_text_delta_reports_no_decode_speed() {
    assert_eq!(rec(10, 5, 0).decode_tps(), 0.0);
    assert!(rec(10, 5, 5).decode_tps() > 0.0);
}

/// **The whole point of the periodic line.** Its numbers must describe the INTERVAL, so a drain
/// has to leave the counters at zero — a cumulative counter would turn every rate into an
/// average-since-boot, which looks plausible and is useless.
///
/// Asserted by three consecutive intervals of the SAME wall length with DIFFERENT work in them:
/// busy, half as busy, idle. Per-interval, the rates must go 10 → 5 → 0. Cumulative, they would
/// go 10 → 15 → 15 (or 10 → 7.5 → 5 as an average), i.e. they could never fall — which is the
/// exact failure this pins.
#[test]
fn stats_windows_cover_the_interval_and_never_accumulate() {
    let stats = ServeStats::default();
    let window = Duration::from_secs(2);

    for _ in 0..20 {
        stats.bump_gen(1);
    }
    stats.fold_completion(&rec(100, 20, 20));
    let busy = stats.drain(window);
    assert_eq!(
        (busy.prompt_tokens, busy.gen_tokens, busy.completed),
        (100, 20, 1)
    );
    assert!((busy.decode_tps() - 10.0).abs() < 1e-9, "{busy:?}");
    assert!((busy.prefill_tps() - 50.0).abs() < 1e-9, "{busy:?}");

    for _ in 0..10 {
        stats.bump_gen(1);
    }
    stats.fold_completion(&rec(20, 10, 10));
    let quieter = stats.drain(window);
    assert_eq!((quieter.prompt_tokens, quieter.gen_tokens), (20, 10));
    assert!(
        (quieter.decode_tps() - 5.0).abs() < 1e-9,
        "the second interval must report only ITS OWN 10 tokens: {quieter:?}"
    );
    assert!(
        quieter.decode_tps() < busy.decode_tps() && quieter.prefill_tps() < busy.prefill_tps(),
        "half the work in the same wall time must report a LOWER rate: {busy:?} then {quieter:?}"
    );

    let idle = stats.drain(window);
    assert_eq!(
        (idle.gen_tokens, idle.prompt_tokens, idle.completed),
        (0, 0, 0)
    );
    assert_eq!(idle.decode_tps(), 0.0);
    assert!(
        !idle.has_activity(),
        "an interval with nothing in it must emit no line: {idle:?}"
    );
}

/// The live per-delta count is an ESTIMATE (a delta is a text piece, not necessarily a token);
/// `ChatOutcome` is authoritative. Whichever way they disagree, the interval total must end up
/// on the authoritative number.
#[test]
fn the_live_delta_count_is_reconciled_against_the_real_token_count() {
    // Generator emitted 3 pieces but really decoded 5 tokens.
    let under = ServeStats::default();
    for _ in 0..3 {
        under.bump_gen(1);
    }
    under.fold_completion(&rec(1, 5, 3));
    assert_eq!(under.drain(Duration::from_secs(1)).gen_tokens, 5);

    // …and the other way: 6 pieces for 4 tokens.
    let over = ServeStats::default();
    for _ in 0..6 {
        over.bump_gen(1);
    }
    over.fold_completion(&rec(1, 4, 6));
    assert_eq!(over.drain(Duration::from_secs(1)).gen_tokens, 4);
}

/// A correction must never be paid for out of a DIFFERENT request's interval.
///
/// The reconciliation above only works because nothing drains between the deltas and the
/// completion. When a reporter tick lands in that gap the deltas have already been published,
/// and the retraction would come out of whatever was generating next.
#[test]
fn a_correction_never_retracts_another_requests_tokens() {
    let s = ServeStats::default();

    // Request A emits two deltas, and the reporter ticks before A finishes.
    let mut a = ReqTally::new();
    a.on_text_delta(&s);
    a.on_text_delta(&s);
    let w1 = s.drain(Duration::from_secs(1));
    assert_eq!(w1.gen_tokens, 2, "the open window had A's two deltas");

    // Request B is now generating and puts three real tokens into the new window.
    let mut b = ReqTally::new();
    for _ in 0..3 {
        b.on_text_delta(&s);
    }

    // A completes: it really produced ONE token, so its live estimate was 1 too high. That
    // overcount is in a window that has already been reported and cannot be taken back.
    s.fold_completion(&a.finish(
        ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        },
        Finish::Stop,
    ));

    let w2 = s.drain(Duration::from_secs(1));
    assert_eq!(
        w2.gen_tokens, 3,
        "B's three tokens must survive A's correction — the −1 belongs to a closed window"
    );
}

/// The other half of that rule: while the window is still open, a correction DOES apply — clamped
/// to this request's own contribution, so it can never dig into tokens it did not put there.
#[test]
fn a_correction_applies_within_the_open_window_and_is_clamped_to_its_own_deltas() {
    let s = ServeStats::default();
    let mut a = ReqTally::new();
    for _ in 0..4 {
        a.on_text_delta(&s);
    }
    // No drain: A's deltas are still in the open window, so its −2 lands.
    s.fold_completion(&a.finish(
        ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 2,
            cached_tokens: 0,
            ..Default::default()
        },
        Finish::Stop,
    ));
    assert_eq!(s.drain(Duration::from_secs(1)).gen_tokens, 2);

    // A request claiming FEWER tokens than it has deltas in this window can still only retract
    // what it contributed: 1 delta here, so a −3 becomes −1 and the other request keeps its 5.
    let s = ServeStats::default();
    let mut c = ReqTally::new();
    c.on_text_delta(&s);
    for _ in 0..5 {
        s.bump_gen(1); // another request's tokens, same window
    }
    let mut r = c.finish(
        ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
            ..Default::default()
        },
        Finish::Stop,
    );
    r.deltas = 4; // pretend 4 deltas were seen, only 1 of them in this window
    s.fold_completion(&r);
    assert_eq!(
        s.drain(Duration::from_secs(1)).gen_tokens,
        5,
        "the retraction is capped at this request's own contribution to the window"
    );
}

/// Activity-only, and what counts as activity. A request that is mid-generation has produced no
/// completed tokens yet, but the server is plainly busy — so `active`/`queued` alone must be
/// enough to emit a line, or a single long generation would log nothing until it ended. An
/// interval with none of it emits nothing: there is no idle heartbeat, by decision.
#[test]
fn in_flight_requests_are_activity_and_an_empty_interval_is_not() {
    let stats = Arc::new(ServeStats::default());
    let w = Duration::from_secs(1);
    assert!(!stats.drain(w).has_activity(), "idle must be silent");

    let generating = ActiveGuard::new(stats.clone());
    assert!(
        stats.drain(w).has_activity(),
        "a generation in flight is activity even before it yields a token"
    );
    drop(generating);
    assert!(!stats.drain(w).has_activity());

    let waiting = QueuedGuard::new(stats.clone());
    assert!(
        stats.drain(w).has_activity(),
        "a request queued for a slot is activity"
    );
    drop(waiting);
    assert!(!stats.drain(w).has_activity());
}

/// The gauges are RAII, so the interesting case is the abnormal exit: a guard dropped while
/// unwinding must still put the gauge back, or one panicking request leaves the server looking
/// permanently busy.
#[test]
fn the_active_gauge_is_released_by_an_unwinding_panic() {
    let stats = Arc::new(ServeStats::default());
    let inner = stats.clone();
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _active = ActiveGuard::new(inner);
        panic!("decode closure blew up");
    }));
    assert!(caught.is_err(), "the panic must have happened");
    assert_eq!(stats.active.load(Ordering::Relaxed), 0);
}

/// `serve.stats_interval_secs`: 5 s by default, `0` switches the periodic line OFF.
#[test]
fn stats_interval_defaults_to_five_seconds_and_zero_disables_it() {
    let mut cfg = Config::default();
    assert_eq!(stats_interval(&cfg), Some(Duration::from_secs(5)));
    cfg.serve.stats_interval_secs = 0;
    assert_eq!(stats_interval(&cfg), None, "0 => no periodic line at all");
    cfg.serve.stats_interval_secs = 30;
    assert_eq!(stats_interval(&cfg), Some(Duration::from_secs(30)));
}

/// Request ids are a monotonic counter, NOT a clock reading: two requests admitted in the same
/// millisecond must still be tellable apart in the log.
#[test]
fn request_ids_are_monotonic_and_distinct() {
    // STRICTLY increasing rather than dense: the counter is process-wide and the rest of the
    // suite is minting ids from other threads at the same time, so the gaps are the mechanism
    // working, not a failure. What must hold is that no id is ever reissued or reused.
    let ids: Vec<u64> = (0..1000).map(|_| next_req_id()).collect();
    assert!(
        ids.windows(2).all(|w| w[1] > w[0]),
        "ids must increase monotonically"
    );
    let unique: std::collections::HashSet<u64> = ids.iter().copied().collect();
    assert_eq!(unique.len(), ids.len(), "ids must never repeat");
}

/// End to end through the real non-streaming path: the request's tallies reach the shared
/// counters exactly once, with the generator's OWN token counts — `EchoGen` sends one delta but
/// reports two completion tokens, so this also proves the reconciliation runs on the live path
/// and not only in its unit test.
#[tokio::test]
async fn a_served_request_folds_its_counts_into_the_window() {
    let stats: Arc<ServeStats> = Arc::default();
    let ctx = ReqCtx {
        count: test_count(0, stats.clone()),
        ..test_ctx(None, false)
    };
    let resp = non_streaming(
        deadline_entry(Arc::new(EchoGen("alpha"))),
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        ctx,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let w = stats.drain(Duration::from_secs(1));
    assert_eq!(
        (w.prompt_tokens, w.gen_tokens, w.completed, w.failed),
        (3, 2, 1, 0),
        "EchoGen reports prompt_tokens=3, completion_tokens=2 for one request: {w:?}"
    );
    assert_eq!(
        (w.active, w.queued),
        (0, 0),
        "both gauges must be back at zero once the request is answered"
    );
}

/// A failed generation is still a completed request, and it is counted as a FAILURE — a server
/// erroring on everything must not look idle.
#[tokio::test]
async fn a_failed_request_is_counted_as_a_failure() {
    let stats: Arc<ServeStats> = Arc::default();
    let ctx = ReqCtx {
        count: test_count(0, stats.clone()),
        ..test_ctx(None, false)
    };
    let resp = non_streaming(
        deadline_entry(Arc::new(FailGen)),
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        ctx,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let w = stats.drain(Duration::from_secs(1));
    assert_eq!((w.completed, w.failed), (1, 1), "{w:?}");
    assert!(
        w.has_activity(),
        "an interval of failures is not an idle one"
    );
}

/// The arrival log line emits `prompt_tokens` when the generator reported a count and omits the
/// field altogether when it did not.
#[test]
fn arrival_log_emits_prompt_tokens_only_when_known() {
    let ((), recorded) = infr_testkit::log_capture::capture(|| {
        log_request_start(
            1,
            RequestStart {
                route: "/v1/chat/completions",
                model: "m",
                messages: 1,
                prompt_chars: 12,
                prompt_tokens: Some(42),
                max_tokens: Some(64),
                stream: false,
            },
        );
        log_request_start(
            2,
            RequestStart {
                route: "/v1/chat/completions",
                model: "m",
                messages: 1,
                prompt_chars: 12,
                prompt_tokens: None,
                max_tokens: None,
                stream: true,
            },
        );
    });

    assert_eq!(recorded.len(), 2, "{recorded:?}");
    assert_eq!(recorded[0].field("prompt_tokens"), Some("42"));
    assert_eq!(recorded[1].field("prompt_tokens"), None);
}

/// A generator that says when the first token came leaves a decode time, text or none.
#[test]
fn a_signalled_first_token_times_a_reply_without_text() {
    let tally = ReqTally::new();
    std::thread::sleep(Duration::from_millis(20));
    let first_token = Instant::now();
    std::thread::sleep(Duration::from_millis(20));
    let outcome = ChatOutcome {
        completion_tokens: 5,
        first_token: Some(FirstToken::Alone(first_token)),
        ..Default::default()
    };
    let rec = tally.finish(outcome, Finish::ToolCalls);
    assert!(
        rec.prefill >= Duration::from_millis(20),
        "{:?}",
        rec.prefill
    );
    assert!(rec.prefill < rec.total, "{:?}", rec.prefill);
    assert!(rec.decode_tps() > 0.0);
}

/// Tokens that came as one block end the prefill and time no decode, text or not.
#[test]
fn a_block_of_tokens_reports_no_decode_speed() {
    let mut tally = ReqTally::new();
    std::thread::sleep(Duration::from_millis(20));
    let first_token = Instant::now();
    tally.on_text_delta(&ServeStats::default());
    let outcome = ChatOutcome {
        completion_tokens: 256,
        first_token: Some(FirstToken::InBlock(first_token)),
        ..Default::default()
    };
    let rec = tally.finish(outcome, Finish::Stop);
    assert!(
        rec.prefill >= Duration::from_millis(20),
        "{:?}",
        rec.prefill
    );
    assert_eq!(rec.decode_tps(), 0.0);
}

/// Per-model `ServeStats` attached via `RequestCount::with_model` track completions, failures,
/// cancellations, live deltas and gauges independently even when the server-wide window drains
/// at a different cadence.
#[test]
fn model_stats_track_live_deltas_and_gauges_across_independent_drains() {
    let global = Arc::new(ServeStats::default());
    let model = Arc::new(ServeStats::default());
    let count = RequestCount::with_model(
        1,
        "/v1/chat/completions",
        "alpha".into(),
        global.clone(),
        model.clone(),
    );

    let mut tally = ReqTally::new();
    tally.on_text_delta_for(&count);
    tally.on_text_delta_for(&count);
    // Drain only the global stats so global's window advances while model's stays at 0.
    let w_global_mid = global.drain(Duration::from_secs(1));
    assert_eq!(w_global_mid.gen_tokens, 2);

    tally.on_text_delta_for(&count);
    let rec = tally.finish(
        ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 15,
            cached_tokens: 5,
            completion_tokens: 2,
            ..Default::default()
        },
        Finish::Stop,
    );
    assert!(count.completed(&rec));

    // Global saw 1 delta in the new window (window 1), so −1 retraction applies there;
    // model saw all 3 deltas in window 0, so −1 retraction reconciles model's window to 2.
    let w_global_end = global.drain(Duration::from_secs(1));
    assert_eq!(
        (w_global_end.prompt_tokens, w_global_end.gen_tokens),
        (10, 0)
    );
    let w_model = model.drain(Duration::from_secs(1));
    assert_eq!(
        (w_model.prompt_tokens, w_model.gen_tokens, w_model.completed),
        (10, 2, 1)
    );

    let q = QueuedGuard::for_count(&count);
    assert_eq!(global.queued.load(Ordering::Relaxed), 1);
    assert_eq!(model.queued.load(Ordering::Relaxed), 1);
    drop(q);
    let a = ActiveGuard::for_count(&count);
    assert_eq!(global.active.load(Ordering::Relaxed), 1);
    assert_eq!(model.active.load(Ordering::Relaxed), 1);
    drop(a);
    assert_eq!(global.active.load(Ordering::Relaxed), 0);
    assert_eq!(model.active.load(Ordering::Relaxed), 0);
}
