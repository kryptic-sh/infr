use super::*;
use crate::chat::{non_streaming, streaming};
use crate::tests::{
    EchoGen, FormatProbe, HeldAt, HeldGen, TEST_VOCAB, body_json, capture_log, cpu_status,
    deadline_entry, logged, post_chat, router_for, sse_frames, test_count, test_ctx, user_msg,
    wait_for,
};
use axum::{body::Body, http::Request};
use futures_util::FutureExt as _;
use http_body_util::BodyExt;
use tower::ServiceExt;

/// A generator that never stops on its own: it emits one delta and then polls `cancel` until
/// something latches it — exactly the shape of a real decode loop, and the only way to test
/// that the deadline reaches the abort mechanism rather than just abandoning the join. Returns
/// `Finish::Stop`, because that is what a real generator reports when it is aborted: it cannot
/// tell WHY the flag was set, which is why the handler has to relabel.
struct LoopGen;
impl ChatGenerator for LoopGen {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        on_delta(Delta::Content("partial".into()));
        while !cancel.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 3,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

/// Dropping the handler (a client hang-up) must not drop the idle lease while the generation is
/// still running. The task holds the clone; the lease ends when the generation does.
#[tokio::test]
async fn generation_after_hangup_keeps_the_idle_lease() {
    let activity = Arc::new(crate::idle::Activity::default());
    let ctx = ReqCtx {
        activity: Some(activity.enter().unwrap()),
        ..test_ctx(None, false)
    };
    let held = HeldGen::new(HeldAt::Generation);
    let entry = deadline_entry(held.clone());
    {
        let fut = run_unary(&entry, &ctx, "messages", |engine, cancel| {
            engine.chat(&[], None, None, &GenParams::default(), cancel, &mut |_| {})
        });
        tokio::select! {
            _ = fut => panic!("the held generation returned"),
            () = held.entered() => {}
        }
    }
    drop(ctx);
    assert_eq!(activity.busy(), 1, "the generation still holds the lease");
    held.release();
    wait_for("the lease to end with the generation", || {
        activity.busy() == 0
    })
    .await;
}

/// The same for a stream whose job keeps nothing of the request's context: the runner's own clone
/// of the lease is what holds it.
#[tokio::test]
async fn streamed_generation_after_hangup_keeps_the_idle_lease() {
    let activity = Arc::new(crate::idle::Activity::default());
    let ctx = ReqCtx {
        activity: Some(activity.enter().unwrap()),
        ..test_ctx(None, true)
    };
    let held = HeldGen::new(HeldAt::Generation);
    let entry = deadline_entry(held.clone());
    let response = run_streamed(&entry, &ctx, Wire::OPENAI, |mut job| {
        let engine = job.engine.clone().unwrap();
        let _ = engine.chat(
            &[],
            None,
            None,
            &GenParams::default(),
            &job.cancel,
            &mut |_| {},
        );
        job.done.settled();
    })
    .await;
    held.entered().await;
    drop(response);
    drop(ctx);
    assert_eq!(activity.busy(), 1, "the generation still holds the lease");
    held.release();
    wait_for("the lease to end with the generation", || {
        activity.busy() == 0
    })
    .await;
}

/// The non-streaming deadline: it fires, the client still gets what was generated, and the
/// finish reason is `length` — NOT a 500, and not the `stop` the generator itself reported.
#[tokio::test]
async fn non_streaming_deadline_returns_partial_content_as_length() {
    let started = std::time::Instant::now();
    let resp = non_streaming(
        deadline_entry(Arc::new(LoopGen)),
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        test_ctx(Some(Duration::from_millis(150)), false),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK, "a deadline is not a failure");
    let v = body_json(resp).await;
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(
        v["choices"][0]["message"]["content"], "partial",
        "the partial completion must survive the deadline"
    );
    // The handler kept awaiting the join after latching the abort, so by the time it answered
    // the blocking task had really ended — and with it, its slot permit.
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the deadline did not stop the generator"
    );
}

/// The permit is genuinely back: the entry admits `--parallel 1` at a time, so a SECOND request
/// on the same entry can only be served if the first one's blocking task actually ended. If the
/// deadline had merely timed out the join and left the task running, this would hang.
#[tokio::test]
async fn deadline_frees_the_slot_for_the_next_request() {
    let entry = deadline_entry(Arc::new(LoopGen));
    for _ in 0..2 {
        let resp = non_streaming(
            entry.clone(),
            None,
            user_msg(),
            None,
            None,
            GenParams::default(),
            test_ctx(Some(Duration::from_millis(100)), false),
        )
        .await;
        assert_eq!(
            body_json(resp).await["choices"][0]["finish_reason"],
            "length"
        );
    }
    assert_eq!(
        entry.slots.available_permits(),
        1,
        "the slot must be back after a deadline hit"
    );
}

/// A request that finishes well inside its deadline is untouched: real content, the
/// generator's OWN finish reason, and no relabelling.
#[tokio::test]
async fn generation_inside_the_deadline_is_untouched() {
    let resp = non_streaming(
        deadline_entry(Arc::new(EchoGen("alpha"))),
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        test_ctx(Some(Duration::from_secs(30)), false),
    )
    .await;
    let v = body_json(resp).await;
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(v["choices"][0]["message"]["content"], "from:alpha");
}

/// The streaming deadline: the deltas already sent are kept, the finish chunk says `length`,
/// and `[DONE]` still closes the stream.
#[tokio::test]
async fn streaming_deadline_finishes_with_length() {
    let resp = streaming(
        deadline_entry(Arc::new(LoopGen)),
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        test_ctx(Some(Duration::from_millis(150)), true),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(text.contains("partial"), "partial content lost: {text}");
    assert!(
        text.contains("\"finish_reason\":\"length\""),
        "a deadline hit must finish as `length`: {text}"
    );
    assert!(
        !text.contains("\"finish_reason\":\"stop\""),
        "the generator's `stop` must not reach the wire: {text}"
    );
    assert!(text.contains("[DONE]"), "sentinel missing: {text}");
}

/// The watchdog must not outlive its request. Dropping the "generation finished" sender — which
/// is what the blocking task does when it returns, or unwinds — has to end the timer task, or a
/// long-lived server accumulates one sleeping task per request. Asserted by waiting PAST the
/// deadline and finding the flags still clear.
#[tokio::test]
async fn dropping_the_done_signal_disarms_the_watchdog() {
    /// How long the watchdog under test waits before it fires.
    const WATCHDOG_DEADLINE: Duration = Duration::from_millis(50);
    /// How long the test sleeps after arming a watchdog before reading its flags; a multiple of
    /// the deadline so a watchdog left armed has time to fire.
    const WATCHDOG_WAIT: Duration = WATCHDOG_DEADLINE.saturating_mul(4);
    /// The most the test gives an armed watchdog to latch its flags, however loaded the host.
    const WATCHDOG_LATCH_TIMEOUT: Duration = Duration::from_secs(5);

    let cancel = Arc::new(AtomicBool::new(false));
    let state = Arc::new(AtomicU8::new(DEADLINE_RUNNING));
    let done_tx = arm_deadline(WATCHDOG_DEADLINE, cancel.clone(), state.clone());
    drop(done_tx); // the generation finished first
    tokio::time::sleep(WATCHDOG_WAIT).await;
    // Let a watchdog that was wrongly left armed run, as in the second half.
    tokio::task::yield_now().await;
    assert!(
        !cancel.load(Ordering::Relaxed) && state.load(Ordering::Acquire) == DEADLINE_RUNNING,
        "a disarmed watchdog must never fire (cancel={}, state={})",
        cancel.load(Ordering::Relaxed),
        state.load(Ordering::Acquire)
    );

    // …and one that is NOT disarmed does fire, on both latches (so the finish reason can tell a
    // deadline apart from a client disconnect, which latches only `cancel`). The latches are
    // polled rather than read once: the runtime can fire the test's timer and the watchdog's in
    // the same park and poll the test body first, before the watchdog has stored anything.
    let cancel = Arc::new(AtomicBool::new(false));
    let state = Arc::new(AtomicU8::new(DEADLINE_RUNNING));
    let _done_tx = arm_deadline(WATCHDOG_DEADLINE, cancel.clone(), state.clone());
    tokio::time::sleep(WATCHDOG_WAIT).await;
    let give_up = tokio::time::Instant::now() + WATCHDOG_LATCH_TIMEOUT;
    while !(cancel.load(Ordering::Relaxed) && state.load(Ordering::Acquire) == DEADLINE_HIT)
        && tokio::time::Instant::now() < give_up
    {
        tokio::task::yield_now().await;
    }
    assert!(
        cancel.load(Ordering::Relaxed) && state.load(Ordering::Acquire) == DEADLINE_HIT,
        "an armed watchdog must latch both flags (cancel={}, state={})",
        cancel.load(Ordering::Relaxed),
        state.load(Ordering::Acquire)
    );
}

/// A request queued behind an occupied slot times out once `request_timeout_secs` expires
/// instead of waiting indefinitely, returning `504 Gateway Timeout`, folding a failure, and
/// leaving the `queued`/`active` gauges at zero — on both unary and streaming paths.
#[tokio::test]
async fn queued_request_times_out_while_waiting_for_a_slot() {
    let entry = deadline_entry(Arc::new(EchoGen("alpha")));
    let _held = entry.slots.clone().acquire_owned().await.unwrap();

    for stream in [false, true] {
        let stats: Arc<ServeStats> = Arc::default();
        let ctx = ReqCtx {
            count: test_count(0, stats.clone()),
            ..test_ctx(Some(Duration::from_millis(50)), stream)
        };
        let fut = async {
            if stream {
                streaming(
                    entry.clone(),
                    None,
                    user_msg(),
                    None,
                    None,
                    GenParams::default(),
                    ctx,
                )
                .await
            } else {
                non_streaming(
                    entry.clone(),
                    None,
                    user_msg(),
                    None,
                    None,
                    GenParams::default(),
                    ctx,
                )
                .await
            }
        };
        let resp = tokio::time::timeout(Duration::from_secs(2), fut)
            .await
            .expect("queued request must time out instead of waiting forever");
        assert_eq!(
            resp.status(),
            StatusCode::GATEWAY_TIMEOUT,
            "stream={stream}"
        );
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "server_error", "stream={stream}");
        assert_eq!(stats.queued.load(Ordering::Relaxed), 0);
        assert_eq!(stats.active.load(Ordering::Relaxed), 0);
        let win = stats.drain(Duration::from_secs(1));
        assert_eq!((win.completed, win.failed), (1, 1), "stream={stream}");
    }
}

/// `ReqCtx::effective_queue_deadline` selects whichever of `deadline` and `queue_deadline` expires
/// first, falling back to whichever single one is set.
#[test]
fn effective_queue_deadline_picks_the_earlier_of_request_and_queue_deadlines() {
    let base = test_ctx(None, false);
    assert!(base.effective_queue_deadline().is_none());

    let short = RequestDeadline::arm(Duration::from_secs(5)).unwrap();
    let long = RequestDeadline::arm(Duration::from_secs(60)).unwrap();

    let only_req = ReqCtx {
        deadline: Some(long),
        queue_deadline: None,
        ..base.clone()
    };
    assert_eq!(only_req.effective_queue_deadline().unwrap().at, long.at);

    let only_queue = ReqCtx {
        deadline: None,
        queue_deadline: Some(short),
        ..base.clone()
    };
    assert_eq!(only_queue.effective_queue_deadline().unwrap().at, short.at);

    let tighter_queue = ReqCtx {
        deadline: Some(long),
        queue_deadline: Some(short),
        ..base.clone()
    };
    assert_eq!(
        tighter_queue.effective_queue_deadline().unwrap().at,
        short.at
    );

    let tighter_req = ReqCtx {
        deadline: Some(short),
        queue_deadline: Some(long),
        ..base
    };
    assert_eq!(tighter_req.effective_queue_deadline().unwrap().at, short.at);
}

/// A tighter `queue_deadline` (`serve.queue_timeout_secs`) times out a request stuck waiting for
/// a slot (`504`), but does not truncate generation once the slot is acquired.
#[tokio::test]
async fn queue_deadline_times_out_slot_wait_without_cutting_short_generation() {
    struct SlowFinishGen(Duration);
    impl ChatGenerator for SlowFinishGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }
        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }
        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&ToolChoice>,
            _params: &GenParams,
            cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            std::thread::sleep(self.0);
            assert!(
                !cancel.load(Ordering::Relaxed),
                "queue_deadline must not cancel generation after the slot is acquired"
            );
            on_delta(Delta::Content("finished".into()));
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 3,
                completion_tokens: 1,
                cached_tokens: 0,
                ..Default::default()
            })
        }
    }

    // 1. Slot held: tighter queue_deadline (50ms) times out the slot wait with 504 even though
    //    the overall request deadline is None.
    let entry = deadline_entry(Arc::new(SlowFinishGen(Duration::from_millis(150))));
    let held = entry.slots.clone().acquire_owned().await.unwrap();
    let ctx_queued = ReqCtx {
        deadline: None,
        queue_deadline: RequestDeadline::arm(Duration::from_millis(50)),
        ..test_ctx(None, false)
    };
    let resp = tokio::time::timeout(
        Duration::from_secs(2),
        non_streaming(
            entry.clone(),
            None,
            user_msg(),
            None,
            None,
            GenParams::default(),
            ctx_queued,
        ),
    )
    .await
    .expect("queue_deadline must bound the slot wait");
    assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);

    // 2. Slot free: generation runs for 150ms (> 50ms queue_deadline) and finishes cleanly with
    //    `stop` because `deadline` is None.
    drop(held);
    let ctx_running = ReqCtx {
        deadline: None,
        queue_deadline: RequestDeadline::arm(Duration::from_millis(50)),
        ..test_ctx(None, false)
    };
    let resp = non_streaming(
        entry,
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        ctx_running,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(v["choices"][0]["message"]["content"], "finished");
}

/// Waiting to prepare shares the same per-request deadline: a request stuck behind an occupied
/// preparation permit returns `504 Gateway Timeout` and folds a failure.
#[tokio::test]
async fn queued_request_times_out_while_waiting_to_prepare() {
    let entry = deadline_entry(Arc::new(EchoGen("alpha")));
    let _held = entry.prepares.clone().acquire_owned().await.unwrap();
    let stats: Arc<ServeStats> = Arc::default();
    let ctx = ReqCtx {
        count: test_count(0, stats.clone()),
        ..test_ctx(Some(Duration::from_millis(50)), false)
    };
    let res = tokio::time::timeout(
        Duration::from_secs(2),
        prepare_bounded(&entry, &ctx, || 42usize),
    )
    .await
    .expect("prepare wait must respect the deadline");
    let resp = openai_response(&res.unwrap_err());
    assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(stats.queued.load(Ordering::Relaxed), 0);
    let win = stats.drain(Duration::from_secs(1));
    assert_eq!((win.completed, win.failed), (1, 1));
}

/// The `queued` gauge counts a request for as long as it waits to be prepared: not once it is
/// being prepared.
#[tokio::test]
async fn a_request_waiting_to_be_prepared_is_counted_as_queued() {
    let entry = deadline_entry(Arc::new(EchoGen("alpha")));
    let held = entry.prepares.clone().acquire_owned().await.unwrap();
    let stats: Arc<ServeStats> = Arc::default();
    let ctx = ReqCtx {
        count: test_count(0, stats.clone()),
        ..test_ctx(None, false)
    };
    let seen = stats.clone();
    let mut waiting = Box::pin(prepare_bounded(&entry, &ctx, move || {
        seen.queued.load(Ordering::Relaxed)
    }));
    // One poll takes it as far as the wait.
    assert!(waiting.as_mut().now_or_never().is_none());
    assert_eq!(stats.queued.load(Ordering::Relaxed), 1);
    drop(held);
    assert_eq!(waiting.await.unwrap(), 0, "still counted while preparing");
    assert_eq!(stats.queued.load(Ordering::Relaxed), 0);
}

/// A client that leaves a request waiting to be prepared takes it out of the `queued` gauge.
#[tokio::test]
async fn an_abandoned_wait_for_preparation_leaves_the_queued_gauge() {
    let entry = deadline_entry(Arc::new(EchoGen("alpha")));
    let _held = entry.prepares.clone().acquire_owned().await.unwrap();
    let stats: Arc<ServeStats> = Arc::default();
    let ctx = ReqCtx {
        count: test_count(0, stats.clone()),
        ..test_ctx(None, false)
    };
    let mut waiting = Box::pin(prepare_bounded(&entry, &ctx, || ()));
    assert!(waiting.as_mut().now_or_never().is_none());
    assert_eq!(stats.queued.load(Ordering::Relaxed), 1);
    drop(waiting);
    assert_eq!(stats.queued.load(Ordering::Relaxed), 0);
}

/// The lines logged for request `req` that hold `message`.
fn lines_of_request(req: u64, message: &str) -> Vec<String> {
    let req = format!(" req={req} ");
    let mut lines = logged();
    lines.retain(|l| l.contains(&req) && l.contains(message));
    lines
}

/// A preparation queue closed under a request refuses it and says so, as a slot queue does.
#[tokio::test]
async fn a_closed_preparation_queue_is_warned_about_under_the_requests_id() {
    capture_log();
    let entry = deadline_entry(Arc::new(EchoGen("alpha")));
    entry.prepares.close();
    let stats: Arc<ServeStats> = Arc::default();
    let ctx = ReqCtx {
        count: test_count(0, stats.clone()),
        ..test_ctx(None, false)
    };
    let failure = prepare_bounded(&entry, &ctx, || ()).await.unwrap_err();
    assert_eq!(
        openai_response(&failure).status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    let lines = lines_of_request(ctx.id, "server shutting down");
    let [line] = &lines[..] else {
        panic!("one line: {lines:?}");
    };
    assert!(line.contains("level=WARN "), "{line}");
    assert_eq!(stats.queued.load(Ordering::Relaxed), 0);
}

/// The warning of a streamed request's deadline can be joined to the request's other lines.
#[tokio::test]
async fn a_streamed_requests_deadline_warning_names_the_request() {
    capture_log();
    let ctx = test_ctx(Some(Duration::from_millis(150)), true);
    let req = ctx.id;
    let resp = streaming(
        deadline_entry(Arc::new(LoopGen)),
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        ctx,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    // The watchdog logs in the poll that stops the generator, so the line is there once the
    // stream has ended.
    resp.into_body().collect().await.unwrap();
    let lines = lines_of_request(req, "aborting generation");
    assert_eq!(lines.len(), 1, "{lines:?}");
}

/// Time spent queued for a slot counts against the generation deadline: holding the slot for
/// 350 ms of a 700 ms deadline leaves only ~350 ms for generation, never a fresh 700 ms.
#[tokio::test]
async fn queue_wait_counts_against_the_generation_deadline() {
    struct TimedLoopGen(Arc<std::sync::Mutex<Option<Duration>>>);
    impl ChatGenerator for TimedLoopGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }
        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }
        fn chat(
            &self,
            _: &[ChatMessage],
            _: Option<&serde_json::Value>,
            _: Option<&ToolChoice>,
            _: &GenParams,
            cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            let start = Instant::now();
            on_delta(Delta::Content("partial".into()));
            while !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(2));
            }
            *self.0.lock().unwrap() = Some(start.elapsed());
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 3,
                completion_tokens: 1,
                cached_tokens: 0,
                ..Default::default()
            })
        }
    }

    for stream in [false, true] {
        let gen_dur = Arc::new(std::sync::Mutex::new(None));
        let entry = deadline_entry(Arc::new(TimedLoopGen(gen_dur.clone())));
        let held = entry.slots.clone().acquire_owned().await.unwrap();
        let releaser = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(350)).await;
            drop(held);
        });
        let ctx = test_ctx(Some(Duration::from_millis(700)), stream);
        let resp = if stream {
            streaming(
                entry,
                None,
                user_msg(),
                None,
                None,
                GenParams::default(),
                ctx,
            )
            .await
        } else {
            non_streaming(
                entry,
                None,
                user_msg(),
                None,
                None,
                GenParams::default(),
                ctx,
            )
            .await
        };
        releaser.await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "stream={stream}");
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(
            text.contains("\"finish_reason\":\"length\""),
            "stream={stream}: {text}"
        );
        let ran_for = gen_dur.lock().unwrap().expect("generation ran");
        assert!(
            ran_for < Duration::from_millis(550),
            "stream={stream}: generation ran for {ran_for:?}, expected queue wait to be deducted from 700 ms budget"
        );
    }
}

/// A generator whose `chat` PANICS mid-stream, which is not the same as returning `Err`: the unwind
/// skips every arm of the `match res` below it, so only `DoneGuard`'s `Drop` is left to report the
/// failure and send `[DONE]`.
struct PanicGen;
impl ChatGenerator for PanicGen {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        on_delta(Delta::Content("partial".into()));
        panic!("boom: generator panicked mid-stream")
    }
}

/// A panicking generator must terminate the stream like a FAILURE, not like a success.
///
/// The bug this pins is one of omission, so assert on what was missing: an error frame, and a
/// `failed` count. Both were absent while `[DONE]` was present, which is precisely what made a
/// panic indistinguishable from a short completion on the wire.
#[tokio::test]
async fn streaming_panic_is_reported_as_a_failure() {
    let g: Arc<dyn ChatGenerator> = Arc::new(PanicGen);
    let state = AppState::new(g, "m", 1, Arc::new(Config::default()));
    let stats = state.stats.clone();
    let router = build_router(state);
    // The panic is expected and its message lands in this test's captured output. No
    // `set_hook` to hide it: the hook is process-global and would also swallow the backtrace
    // of any test panicking on another thread meanwhile.
    let resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();

    assert!(
        text.contains("\"error\""),
        "a panicking generator must still put a terminal error frame on the wire: {text}"
    );
    assert!(text.contains("[DONE]"), "sentinel missing: {text}");
    assert!(
        !text.contains("\"finish_reason\":\"stop\""),
        "a panic must never look like a clean stop: {text}"
    );

    let w = stats.drain(Duration::from_secs(1));
    assert_eq!(w.failed, 1, "the panic must be counted as a failure");
    assert_eq!(
        w.completed, 1,
        "a failure is still a completed request for the interval line"
    );
    // The slot is released by the blocking task's unwind, which can land after the last
    // stream frame reaches this task; poll the gauge instead of racing it. A panic still has
    // to release it, so a gauge that never reaches zero fails the test.
    let wait = Duration::from_secs(2);
    let deadline = tokio::time::Instant::now() + wait;
    let mut active = stats.active.load(Ordering::Relaxed);
    while active != 0 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the slot gauge must be released by the unwind (active = {active} after {wait:?})"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
        active = stats.active.load(Ordering::Relaxed);
    }
}

/// The abort-on-disconnect decision, unit-tested without a socket: when the SSE `send` returns
/// Err (receiver dropped), the callback must latch the per-request cancel flag. Full
/// disconnect→GPU-slot-release is integration-only (needs a live generator + real client drop).
#[test]
fn send_failure_latches_the_cancel_flag() {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let cancel = AtomicBool::new(false);
    drop(rx); // simulate the client disconnecting: the receiver is gone.
    if tx.send(Ok(Event::default().data("x"))).is_err() {
        cancel.store(true, Ordering::Relaxed);
    }
    assert!(
        cancel.load(Ordering::Relaxed),
        "a failed send must latch the abort flag so the decode loop stops"
    );
}

/// Sits in a "prefill" that emits nothing, polling `cancel` the way a real prefill loop does,
/// and records whether the latch reached it. Bounded, so a broken hang-up path fails the test
/// instead of hanging it.
struct HangGen {
    entered: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
}
impl ChatGenerator for HangGen {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        cancel: &Arc<AtomicBool>,
        _on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        self.entered.store(true, Ordering::Relaxed);
        let started = Instant::now();
        while started.elapsed() < Duration::from_secs(15) {
            if cancel.load(Ordering::Relaxed) {
                self.cancelled.store(true, Ordering::Relaxed);
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 0,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

/// Wait (bounded) for `flag` to be set.
async fn eventually(flag: &AtomicBool, within: Duration) -> bool {
    let started = Instant::now();
    while !flag.load(Ordering::Relaxed) {
        if started.elapsed() > within {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    true
}

/// Serve a [`HangGen`] on a real socket, send one chat request, hang up once the generation
/// is running, and report whether the hang-up reached the generator's `cancel` latch.
async fn hang_up_reaches_the_generator(stream: bool) -> bool {
    use tokio::io::AsyncWriteExt;
    let entered = Arc::new(AtomicBool::new(false));
    let cancelled = Arc::new(AtomicBool::new(false));
    let g: Arc<dyn ChatGenerator> = Arc::new(HangGen {
        entered: entered.clone(),
        cancelled: cancelled.clone(),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = router_for(g);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
    let body = format!(
        r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
    );
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    sock.write_all(head.as_bytes()).await.unwrap();
    sock.write_all(body.as_bytes()).await.unwrap();
    assert!(
        eventually(&entered, Duration::from_secs(10)).await,
        "the generation never started"
    );
    drop(sock);
    let reached = eventually(&cancelled, Duration::from_secs(10)).await;
    server.abort();
    reached
}

/// A non-streaming client that hangs up mid-generation cancels it, so its slot is not held to
/// `max_tokens` for nobody.
#[tokio::test]
async fn a_non_streaming_hang_up_cancels_the_generation() {
    assert!(hang_up_reaches_the_generator(false).await);
}

/// A streaming client that hangs up while nothing is being sent — a long prefill — cancels the
/// generation at once, not at the next delta.
#[tokio::test]
async fn a_streaming_hang_up_during_prefill_cancels_the_generation() {
    assert!(hang_up_reaches_the_generator(true).await);
}

/// A generator that prepares every request — its prompt `tokens` long against a context of
/// `limit` — and counts what the server calls: `prepares`, `prepared` (`chat_prepared` handed
/// back its own state) and `chats` (plain `chat`).
#[derive(Default)]
struct CountGen {
    tokens: u32,
    limit: Option<u32>,
    prepares: AtomicU64,
    prepared: AtomicU64,
    chats: AtomicU64,
}

/// The state [`CountGen`] prepares, which `chat_prepared` must get back.
struct CountState(u32);
impl ChatGenerator for CountGen {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn prepare(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
    ) -> anyhow::Result<Option<PreparedRequest>> {
        self.prepares.fetch_add(1, Ordering::Relaxed);
        Ok(Some(PreparedRequest::new(
            self.tokens,
            self.limit,
            CountState(self.tokens),
        )))
    }

    fn chat_prepared(
        &self,
        prepared: PreparedRequest,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        let CountState(tokens) = prepared.into_state().expect("our own prepared state");
        self.prepared.fetch_add(1, Ordering::Relaxed);
        on_delta(Delta::Content("ok".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: tokens,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        })
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        self.chats.fetch_add(1, Ordering::Relaxed);
        on_delta(Delta::Content("ok".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: self.tokens,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

/// An over-long prompt is refused from its count — `400 context_length_exceeded` in OpenAI's
/// wording, on a stream too (no `200` and error frame), and before it takes a slot: here the only
/// slot is held throughout, and the refusal still arrives at once. A prompt that fits, or a
/// generator that knows no limit, generates as usual.
#[tokio::test]
async fn an_over_long_prompt_is_refused_before_it_takes_a_slot() {
    let long = Arc::new(CountGen {
        tokens: 100,
        limit: Some(99),
        ..Default::default()
    });
    let state = AppState::new(long.clone(), "m", 1, Arc::new(Config::default()));
    let held = state.manager.models()[0]
        .slots
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    let router = build_router(state);
    for stream in [false, true] {
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
        );
        let resp = tokio::time::timeout(Duration::from_secs(2), post_chat(router.clone(), &body))
            .await
            .expect("an over-long prompt waited for a slot");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "stream={stream}");
        let v = body_json(resp).await;
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        assert_eq!(v["error"]["param"], "messages");
        assert_eq!(
            v["error"]["message"],
            "This model's maximum context length is 99 tokens. However, your messages \
             resulted in 100 tokens. Please reduce the length of the messages."
        );
    }
    drop(held);
    assert_eq!(long.prepared.load(Ordering::Relaxed), 0);
    assert_eq!(long.chats.load(Ordering::Relaxed), 0);

    for (tokens, limit) in [(99, Some(99)), (100_000, None)] {
        let g = Arc::new(CountGen {
            tokens,
            limit,
            ..Default::default()
        });
        let resp = post_chat(
            router_for(g.clone()),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK, "{tokens} / {limit:?}");
        assert_eq!(body_json(resp).await["usage"]["prompt_tokens"], tokens);
    }
}

/// Sleeps before its one delta: a long prefill, as the client sees it.
struct SlowFirstToken(Duration);
impl ChatGenerator for SlowFirstToken {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        std::thread::sleep(self.0);
        on_delta(Delta::Content("late".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

/// The raw SSE body of a streamed reply with `sse_keepalive_secs = secs`, over a first token
/// that takes longer than one interval.
async fn slow_stream_body(secs: u64) -> String {
    let mut cfg = Config::default();
    cfg.serve.sse_keepalive_secs = secs;
    let g: Arc<dyn ChatGenerator> = Arc::new(SlowFirstToken(Duration::from_millis(1600)));
    let resp = post_chat(
        build_router(AppState::new(g, "m", 1, Arc::new(cfg))),
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
    )
    .await;
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// A stream that goes quiet past the keep-alive interval carries an SSE comment line, which parsers
/// ignore and idle-timeout proxies count as traffic; `0` sends none. The reply itself is the same
/// either way.
#[tokio::test]
async fn a_quiet_stream_carries_keep_alive_comments_unless_disabled() {
    let comment = |body: &str| body.lines().any(|l| l.starts_with(':'));
    let on = slow_stream_body(1).await;
    assert!(comment(&on), "no keep-alive comment: {on:?}");
    let off = slow_stream_body(0).await;
    assert!(!comment(&off), "keep-alive sent while disabled: {off:?}");
    for body in [&on, &off] {
        assert!(body.contains("\"late\""), "{body:?}");
        assert!(body.contains("[DONE]"), "{body:?}");
    }
    assert_eq!(
        sse_keep_alive(&Config::default()),
        Some(Duration::from_secs(15))
    );
}

/// A keep-alive interval too large for axum's timer (`Instant::now() + interval` overflows)
/// is held to [`MAX_SSE_KEEPALIVE`] rather than panicking the stream.
#[tokio::test]
async fn a_huge_keep_alive_interval_is_bounded_not_a_panic() {
    let mut cfg = Config::default();
    cfg.serve.sse_keepalive_secs = u64::MAX;
    assert_eq!(sse_keep_alive(&cfg), Some(MAX_SSE_KEEPALIVE));
    let g: Arc<dyn ChatGenerator> = Arc::new(EchoGen("a"));
    let frames = sse_frames(
        post_chat(
            build_router(AppState::new(g, "m", 1, Arc::new(cfg))),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
        )
        .await,
    )
    .await;
    assert_eq!(
        frames.last().map(String::as_str),
        Some("[DONE]"),
        "{frames:?}"
    );
}

/// A request is prepared ONCE — the server hands the prepared state back
/// through `chat_prepared` and never calls `chat`, streamed or not. A generator that
/// prepares nothing keeps being served by `chat`.
#[tokio::test]
async fn a_request_is_prepared_once_and_generated_from_its_preparation() {
    for stream in [false, true] {
        let g = Arc::new(CountGen {
            tokens: 7,
            ..Default::default()
        });
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
        );
        let resp = post_chat(router_for(g.clone()), &body).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.into_body().collect().await.unwrap();
        let counts = |c: &AtomicU64| c.load(Ordering::Relaxed);
        assert_eq!(
            (counts(&g.prepares), counts(&g.prepared), counts(&g.chats)),
            (1, 1, 0),
            "stream={stream}"
        );
    }
    let probe = Arc::new(FormatProbe::default());
    let resp = post_chat(
        router_for(probe.clone()),
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        probe.0.lock().unwrap().len(),
        1,
        "a non-preparing generator still chats"
    );
}

/// Counts the preparations running at once and the most there ever were; each takes a while,
/// so simultaneous requests overlap if nothing bounds them.
#[derive(Default)]
struct SlowPrepare {
    running: AtomicU64,
    most: AtomicU64,
    prepares: AtomicU64,
}
impl SlowPrepare {
    fn slow_prepare(&self) {
        self.prepares.fetch_add(1, Ordering::Relaxed);
        let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.most.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(150));
        self.running.fetch_sub(1, Ordering::SeqCst);
    }
}
impl ChatGenerator for SlowPrepare {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn prepare(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
    ) -> anyhow::Result<Option<PreparedRequest>> {
        self.slow_prepare();
        Ok(None)
    }

    fn prepare_completion(&self, prompt: &str) -> anyhow::Result<Option<PreparedRequest>> {
        self.slow_prepare();
        Ok(Some(PreparedRequest::new(prompt.len() as u32, None, ())))
    }

    fn complete(
        &self,
        _prompt: &str,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_text: &mut dyn FnMut(&str),
    ) -> anyhow::Result<ChatOutcome> {
        on_text("ok");
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        })
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        on_delta(Delta::Content("ok".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

/// Preparation is admitted per model, as many at once as the model has slots: a burst of
/// requests never runs more preparations than that, though it does run that many.
#[tokio::test]
async fn concurrent_preparations_are_bounded_by_the_slots() {
    let g = Arc::new(SlowPrepare::default());
    let router = build_router(AppState::new(
        g.clone(),
        "m",
        2,
        Arc::new(Config::default()),
    ));
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    let all = (0..5).map(|_| post_chat(router.clone(), body));
    for resp in futures_util::future::join_all(all).await {
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(g.prepares.load(Ordering::Relaxed), 5);
    assert_eq!(g.most.load(Ordering::SeqCst), 2, "the bound, and no less");
}

/// A raw completion's prompt count runs under the same per-model bound as a chat request's
/// preparation, sharing its permits: a mixed burst never prepares more at once than the model
/// has slots.
#[tokio::test]
async fn completion_preparations_share_the_chat_bound() {
    let g = Arc::new(SlowPrepare::default());
    let router = build_router(AppState::new(
        g.clone(),
        "m",
        2,
        Arc::new(Config::default()),
    ));
    let chat = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    let raw = r#"{"model":"m","prompt":"hi"}"#;
    let all = (0..6).map(|i| {
        let router = router.clone();
        async move {
            let (uri, body) = if i % 2 == 0 {
                ("/v1/chat/completions", chat)
            } else {
                ("/v1/completions", raw)
            };
            router
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap()
        }
    });
    for resp in futures_util::future::join_all(all).await {
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(g.prepares.load(Ordering::Relaxed), 6);
    assert_eq!(g.most.load(Ordering::SeqCst), 2, "the bound, and no less");
}

/// A request waiting to be prepared that the client abandons gives its place back: it is never
/// prepared, and the permits are all there afterwards.
#[tokio::test]
async fn an_abandoned_wait_for_preparation_is_cancelled() {
    let g = Arc::new(SlowPrepare::default());
    let state = AppState::new(g.clone(), "m", 1, Arc::new(Config::default()));
    let prepares = state.manager.models()[0].prepares.clone();
    let held = prepares.clone().acquire_owned().await.unwrap();
    let waited = tokio::time::timeout(
        Duration::from_millis(200),
        post_chat(
            build_router(state),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
        ),
    )
    .await;
    assert!(waited.is_err(), "the request must still be waiting");
    drop(held);
    assert_eq!(prepares.available_permits(), 1);
    assert_eq!(g.prepares.load(Ordering::Relaxed), 0);
}

/// Fails with a context over a cause, in preparation when `at_prepare`, else in generation.
struct CausedGen {
    cause: &'static str,
    at_prepare: bool,
}

impl CausedGen {
    fn error(&self) -> anyhow::Error {
        anyhow::anyhow!(self.cause).context("outer")
    }
}

impl ChatGenerator for CausedGen {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }
    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }
    fn prepare(
        &self,
        _: &[ChatMessage],
        _: Option<&serde_json::Value>,
        _: Option<&ToolChoice>,
        _: &GenParams,
    ) -> anyhow::Result<Option<PreparedRequest>> {
        if self.at_prepare {
            return Err(self.error());
        }
        Ok(None)
    }
    fn prepare_completion(&self, _: &str) -> anyhow::Result<Option<PreparedRequest>> {
        if self.at_prepare {
            return Err(self.error());
        }
        Ok(None)
    }
    fn chat(
        &self,
        _: &[ChatMessage],
        _: Option<&serde_json::Value>,
        _: Option<&ToolChoice>,
        _: &GenParams,
        _: &Arc<AtomicBool>,
        _: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        Err(self.error())
    }
}

/// A server error's causes reach the log, on every path that reports one, under the request id the
/// reply names; the reply carries none of them.
#[tokio::test]
async fn a_failure_is_logged_with_its_causes_and_answered_without_them() {
    capture_log();
    let chat = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]"#;
    let cases = [
        (
            "cause-unary",
            false,
            "/v1/chat/completions",
            format!("{chat}}}"),
        ),
        (
            "cause-stream",
            false,
            "/v1/chat/completions",
            format!(r#"{chat},"stream":true}}"#),
        ),
        (
            "cause-refused-chat",
            true,
            "/v1/chat/completions",
            format!("{chat}}}"),
        ),
        (
            "cause-refused-text",
            true,
            "/v1/completions",
            r#"{"model":"m","prompt":"hi"}"#.to_owned(),
        ),
    ];
    for (cause, at_prepare, route, body) in cases {
        let resp = router_for(Arc::new(CausedGen { cause, at_prepare }))
            .oneshot(
                Request::post(route)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let reply = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(
            !reply.contains("outer") && !reply.contains(cause),
            "{route} {cause}: {reply}"
        );
        let (_, after) = reply.split_once("under request id ").expect("an id");
        let id: String = after.chars().take_while(char::is_ascii_digit).collect();
        let logged = logged();
        assert!(
            logged
                .iter()
                .any(|l| l.contains(&format!(" req={id} "))
                    && l.contains(&format!("outer: {cause}"))),
            "{route} {cause}: {logged:#?}"
        );
    }
}

/// Fails mid-generation with a non-`ParamError` error (like a mask-time grammar failure) once,
/// then answers normally on subsequent requests.
struct MaskErrorOnceGen {
    fail_next: AtomicBool,
}

impl MaskErrorOnceGen {
    fn new() -> Self {
        Self {
            fail_next: AtomicBool::new(true),
        }
    }
}

impl ChatGenerator for MaskErrorOnceGen {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        if self.fail_next.swap(false, Ordering::SeqCst) {
            on_delta(Delta::Content(r#"{"partial":"#.into()));
            anyhow::bail!("grammar mask failed: stuck");
        }
        on_delta(Delta::Content(r#"{"ok":true}"#.into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 3,
            completion_tokens: 2,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

/// A mask-time grammar error mid-generation yields HTTP 500 on non-streaming and a
/// `server_error` SSE frame after 200 on streaming, and releases its slot so the next request
/// on the same router still succeeds with 200.
#[tokio::test]
async fn a_mask_time_grammar_error_fails_without_poisoning_the_session() {
    let unary_body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}"#;
    let stream_body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"},"stream":true}"#;

    // Non-streaming: 500 with `server_error`, then 200 on the next request.
    let router = router_for(Arc::new(MaskErrorOnceGen::new()));
    let resp = post_chat(router.clone(), unary_body).await;
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let err = body_json(resp).await;
    assert_eq!(err["error"]["type"], "server_error");
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("under request id ") && !m.contains("grammar mask")),
        "{err}"
    );
    let next = post_chat(router, unary_body).await;
    assert_eq!(next.status(), StatusCode::OK);
    let ok = body_json(next).await;
    assert_eq!(ok["choices"][0]["message"]["content"], r#"{"ok":true}"#);
    assert_eq!(ok["choices"][0]["finish_reason"], "stop");

    // Streaming: 200 headers followed by a `server_error` frame and `[DONE]`, then 200 on the
    // next request.
    let router = router_for(Arc::new(MaskErrorOnceGen::new()));
    let resp = post_chat(router.clone(), stream_body).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let frames = sse_frames(resp).await;
    assert_eq!(
        frames.last().map(String::as_str),
        Some("[DONE]"),
        "{frames:?}"
    );
    let err_frame = frames
        .iter()
        .filter_map(|f| serde_json::from_str::<serde_json::Value>(f).ok())
        .find(|v| v.get("error").is_some())
        .unwrap_or_else(|| panic!("missing error frame: {frames:?}"));
    assert_eq!(err_frame["error"]["type"], "server_error");
    assert!(
        err_frame["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("under request id ") && !m.contains("grammar mask")),
        "{err_frame}"
    );
    assert!(
        !frames
            .iter()
            .any(|f| f.contains(r#""finish_reason":"stop""#)),
        "a mid-stream error must not emit a clean stop: {frames:?}"
    );

    let next = post_chat(router, unary_body).await;
    assert_eq!(next.status(), StatusCode::OK);
    let ok = body_json(next).await;
    assert_eq!(ok["choices"][0]["message"]["content"], r#"{"ok":true}"#);
}

/// A unary job that finishes before the deadline fires claims `DEADLINE_FINISHED` and is never
/// relabelled `Finish::Length` even if the deadline elapses before the handler polls the join
/// handle again.
#[tokio::test]
async fn finished_unary_job_is_not_relabelled_after_deadline() {
    let entry = deadline_entry(Arc::new(EchoGen("alpha")));
    let ctx = test_ctx(Some(Duration::from_millis(50)), false);
    let mut fut = std::pin::pin!(run_unary(&entry, &ctx, "messages", |_, _| Ok("done")));

    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    let (out, deadline_hit) = match fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(res) => res.expect("unary job succeeded"),
        std::task::Poll::Pending => {
            let give_up = std::time::Instant::now() + Duration::from_secs(5);
            while entry.slots.available_permits() == 0 && std::time::Instant::now() < give_up {
                std::thread::yield_now();
            }
            assert_eq!(entry.slots.available_permits(), 1);
            tokio::time::sleep(Duration::from_millis(100)).await;
            fut.await.expect("unary job succeeded")
        }
    };
    assert_eq!(out, "done");
    assert!(
        !deadline_hit,
        "a finished unary job must not be relabelled after the deadline"
    );
}

/// `StreamJob::finish` claims `DEADLINE_FINISHED` via `compare_exchange`, so a watchdog that wakes
/// up after the generation returned cannot flip the state to `DEADLINE_HIT` or latch `cancel`.
#[tokio::test]
async fn stream_job_finish_claims_completion_before_late_watchdog() {
    const WATCHDOG_DEADLINE: Duration = Duration::from_millis(50);
    const WATCHDOG_WAIT: Duration = WATCHDOG_DEADLINE.saturating_mul(4);

    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let deadline_state = Arc::new(AtomicU8::new(DEADLINE_RUNNING));
    let _done_tx = arm_deadline(WATCHDOG_DEADLINE, cancel.clone(), deadline_state.clone());

    let mut job = StreamJob {
        tx: tx.clone(),
        cancel: cancel.clone(),
        deadline_state: deadline_state.clone(),
        done: DoneGuard {
            tx,
            count: test_count(1, Arc::default()),
            wire: Wire::OPENAI,
            settled: false,
        },
        engine: None,
    };

    assert_eq!(job.finish(Finish::Stop), Finish::Stop);
    assert_eq!(deadline_state.load(Ordering::Acquire), DEADLINE_FINISHED);

    tokio::time::sleep(WATCHDOG_WAIT).await;
    tokio::task::yield_now().await;
    assert_eq!(deadline_state.load(Ordering::Acquire), DEADLINE_FINISHED);
    assert!(!cancel.load(Ordering::Relaxed));
    assert_eq!(job.finish(Finish::Stop), Finish::Stop);

    job.done.settled();
}
