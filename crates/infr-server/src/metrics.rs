//! `GET /metrics`: the server's counters in the Prometheus text exposition format (version 0.0.4,
//! <https://prometheus.io/docs/instrumenting/exposition_formats/>), the format vLLM, TGI and
//! llama-server's `--metrics` all expose. Names carry an `infr_` prefix and follow Prometheus'
//! naming guide: counters end in `_total`, durations are seconds.
//!
//! Counters are lifetime values that only ever grow, so a scraper's `rate()` turns them into
//! throughput over whatever window it likes. That is the job the periodic `serve stats` line does
//! in the log, from its own drained interval counters, which this module never touches.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::{
    extract::State,
    http::{HeaderMap, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
};

use crate::{AppState, GeneratorStatus, ReqRecord, auth_gate, openai_response};

/// The media type of the text exposition format.
const CONTENT_TYPE_TEXT: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Upper bounds for the latency histograms: `(upper_bound_nanos, prometheus_le_label)`.
///
/// Comparing in integer nanoseconds avoids floating-point rounding at exact boundary values
/// (e.g. `Duration::from_millis(100)` lands cleanly in `le="0.1"`).
const LATENCY_BUCKETS: [(u64, &str); 12] = [
    (10_000_000, "0.01"),
    (25_000_000, "0.025"),
    (50_000_000, "0.05"),
    (100_000_000, "0.1"),
    (250_000_000, "0.25"),
    (500_000_000, "0.5"),
    (1_000_000_000, "1"),
    (2_500_000_000, "2.5"),
    (5_000_000_000, "5"),
    (10_000_000_000, "10"),
    (30_000_000_000, "30"),
    (60_000_000_000, "60"),
];

fn duration_nanos(d: std::time::Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// Lock-free Prometheus histogram over [`LATENCY_BUCKETS`].
///
/// Each observation updates a single non-cumulative bucket and `sum_nanos` with relaxed atomics
/// (no lock, no CAS loop). Cumulative totals are summed at render time so a concurrent scrape
/// never observes a non-monotonic bucket or a `+Inf` / `_count` mismatch.
#[derive(Debug, Default)]
struct AtomicHistogram {
    buckets: [AtomicU64; LATENCY_BUCKETS.len()],
    overflow: AtomicU64,
    sum_nanos: AtomicU64,
}

impl AtomicHistogram {
    fn observe(&self, d: std::time::Duration) {
        let nanos = duration_nanos(d);
        self.sum_nanos.fetch_add(nanos, Ordering::Relaxed);
        if let Some((_, bucket)) = LATENCY_BUCKETS
            .iter()
            .zip(&self.buckets)
            .find(|&(&(bound, _), _)| nanos <= bound)
        {
            bucket.fetch_add(1, Ordering::Relaxed);
        } else {
            self.overflow.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn render(&self, out: &mut String, name: &str, help: &str) {
        family(out, name, "histogram", help);
        let bucket_name = format!("{name}_bucket");
        let mut cumulative = 0u64;
        for (&(_, le), bucket) in LATENCY_BUCKETS.iter().zip(&self.buckets) {
            cumulative += bucket.load(Ordering::Relaxed);
            sample(out, &bucket_name, &[("le", le)], cumulative);
        }
        cumulative += self.overflow.load(Ordering::Relaxed);
        sample(out, &bucket_name, &[("le", "+Inf")], cumulative);
        let sum_name = format!("{name}_sum");
        sample(
            out,
            &sum_name,
            &[],
            self.sum_nanos.load(Ordering::Relaxed) as f64 / 1e9,
        );
        let count_name = format!("{name}_count");
        sample(out, &count_name, &[], cumulative);
    }
}

/// The never-drained half of [`crate::ServeStats`]. Fed from the same fold points the periodic
/// line is, so the log and `/metrics` cannot disagree about what counted as a request.
///
/// Token counts arrive only at completion, from the generator's authoritative
/// [`crate::ChatOutcome`], so they never need the signed correction the live interval count does: a
/// counter that steps backwards reads to Prometheus as a process restart. The price is that a
/// failed request's partial tokens are not counted here, and a long generation lands in one step
/// when it ends.
#[derive(Debug, Default)]
pub struct Lifetime {
    ok: AtomicU64,
    failed: AtomicU64,
    cancelled: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_prompt_tokens: AtomicU64,
    gen_tokens: AtomicU64,
    prefill_nanos: AtomicU64,
    decode_nanos: AtomicU64,
    ttft: AtomicHistogram,
    request_duration: AtomicHistogram,
}

impl Lifetime {
    pub(crate) fn fold_completion(&self, rec: &ReqRecord) {
        self.ok.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens
            .fetch_add(u64::from(rec.prompt_tokens), Ordering::Relaxed);
        self.cached_prompt_tokens
            .fetch_add(u64::from(rec.cached_prompt_tokens), Ordering::Relaxed);
        self.gen_tokens
            .fetch_add(u64::from(rec.gen_tokens), Ordering::Relaxed);
        self.prefill_nanos
            .fetch_add(duration_nanos(rec.prefill), Ordering::Relaxed);
        self.decode_nanos
            .fetch_add(duration_nanos(rec.decode), Ordering::Relaxed);
        self.ttft.observe(rec.prefill);
        self.request_duration.observe(rec.total);
    }

    pub(crate) fn fold_answered(&self) {
        self.ok.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn fold_failure(&self) {
        self.failed.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn fold_cancelled(&self) {
        self.cancelled.fetch_add(1, Ordering::Relaxed);
    }
}

/// Gated by the same bearer check as `/v1/models`, for the same reason: it names every hosted
/// model. Prometheus sends the token through a scrape config's `authorization` block.
pub async fn metrics_handler(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(denied) = auth_gate(&state.cfg, &headers) {
        return openai_response(&denied);
    }
    ([(CONTENT_TYPE, CONTENT_TYPE_TEXT)], render(&state)).into_response()
}

/// The whole exposition body.
fn render(state: &AppState) -> String {
    let stats = &state.stats;
    let life = &stats.lifetime;
    let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let secs = |a: &AtomicU64| load(a) as f64 / 1e9;
    let mut out = String::new();

    family(
        &mut out,
        "infr_build_info",
        "gauge",
        "Always 1; the labels carry the build.",
    );
    sample(
        &mut out,
        "infr_build_info",
        &[("version", env!("CARGO_PKG_VERSION"))],
        1,
    );

    family(
        &mut out,
        "infr_requests_total",
        "counter",
        "Generation requests finished across /v1/chat/completions and /v1/completions, by result. \
         A request cut short during generation by the deadline is ok: it returns its partial \
         completion (one that times out while queued is error). One whose client left before its \
         reply was finished is cancelled.",
    );
    sample(
        &mut out,
        "infr_requests_total",
        &[("result", "ok")],
        load(&life.ok),
    );
    sample(
        &mut out,
        "infr_requests_total",
        &[("result", "error")],
        load(&life.failed),
    );
    sample(
        &mut out,
        "infr_requests_total",
        &[("result", "cancelled")],
        load(&life.cancelled),
    );

    let counters = [
        (
            "infr_prompt_tokens_total",
            "Prompt tokens finished requests prefilled (prompt_tokens minus cached_tokens on every \
             backend, excluding any prefix reused from a KV cache).",
            load(&life.prompt_tokens) as f64,
        ),
        (
            "infr_prompt_tokens_cached_total",
            "Prompt tokens finished requests reused from a KV cache without prefilling.",
            load(&life.cached_prompt_tokens) as f64,
        ),
        (
            "infr_generation_tokens_total",
            "Tokens generated by finished requests. A failed or cancelled request's partial \
             tokens are not counted.",
            load(&life.gen_tokens) as f64,
        ),
        (
            "infr_prefill_seconds_total",
            "Time finished requests spent before their first token.",
            secs(&life.prefill_nanos),
        ),
        (
            "infr_decode_seconds_total",
            "Time finished requests spent after their first token.",
            secs(&life.decode_nanos),
        ),
    ];
    for (name, help, value) in counters {
        family(&mut out, name, "counter", help);
        sample(&mut out, name, &[], value);
    }

    life.ttft.render(
        &mut out,
        "infr_time_to_first_token_seconds",
        "Time from the start of generation, once a slot is held, to the first generated token \
         for finished requests.",
    );
    life.request_duration.render(
        &mut out,
        "infr_request_duration_seconds",
        "Time from the start of generation to the end of finished requests.",
    );

    family(
        &mut out,
        "infr_requests_running",
        "gauge",
        "Requests holding a slot and generating.",
    );
    sample(&mut out, "infr_requests_running", &[], load(&stats.active));
    family(
        &mut out,
        "infr_requests_waiting",
        "gauge",
        "Requests waiting to be prepared or for a free slot.",
    );
    sample(&mut out, "infr_requests_waiting", &[], load(&stats.queued));

    family(
        &mut out,
        "infr_slots",
        "gauge",
        "Concurrent generation slots per model (--parallel).",
    );
    for m in state.models.iter() {
        sample(&mut out, "infr_slots", &[("model", &m.id)], m.capacity);
    }
    family(
        &mut out,
        "infr_slots_busy",
        "gauge",
        "Slots generating right now, per model.",
    );
    for m in state.models.iter() {
        sample(&mut out, "infr_slots_busy", &[("model", &m.id)], m.busy());
    }

    // What each generator can see of its device. A model whose backend reports nothing gets no
    // sample, which Prometheus reads as "no data" rather than as a zero.
    let reported: Vec<_> = state
        .models
        .iter()
        .filter_map(|m| Some((&*m.id, m.engine.as_ref()?.status())))
        .collect();
    type Reading = fn(&GeneratorStatus) -> Option<u64>;
    let gauges: [(&str, &str, Reading); 3] = [
        (
            "infr_context_tokens",
            "Context window each slot holds, per model.",
            |s| s.ctx_per_slot.map(|c| c as u64),
        ),
        (
            "infr_device_memory_total_bytes",
            "Memory of the device serving each model; on an integrated GPU, the shared pool; on \
             Metal, the recommended working set.",
            |s| Some(s.memory?.total_bytes),
        ),
        (
            "infr_device_memory_available_bytes",
            "Device memory this process could still allocate: by the driver's budget, the host's \
             free memory, or on Metal the working-set budget less this process's allocations.",
            |s| Some(s.memory?.available_bytes),
        ),
    ];
    for (name, help, read) in gauges {
        family(&mut out, name, "gauge", help);
        for (id, s) in &reported {
            if let Some(v) = read(s) {
                sample(&mut out, name, &[("model", id)], v);
            }
        }
    }
    out
}

/// A metric family's `# HELP` and `# TYPE` lines.
fn family(out: &mut String, name: &str, kind: &str, help: &str) {
    // HELP text escapes only backslash and line feed.
    let help = help.replace('\\', r"\\").replace('\n', r"\n");
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
}

/// One sample line: `name{label="value",...} value`.
fn sample(out: &mut String, name: &str, labels: &[(&str, &str)], value: impl std::fmt::Display) {
    out.push_str(name);
    if !labels.is_empty() {
        out.push('{');
        for (i, (k, v)) in labels.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{k}=\"{}\"", escape_label(v));
        }
        out.push('}');
    }
    let _ = writeln!(out, " {value}");
}

/// A label value escapes backslash, double quote and line feed; nothing else.
fn escape_label(v: &str) -> String {
    let mut s = String::with_capacity(v.len());
    for c in v.chars() {
        match c {
            '\\' => s.push_str(r"\\"),
            '"' => s.push_str(r#"\""#),
            '\n' => s.push_str(r"\n"),
            c => s.push(c),
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChatGenerator, Config, Finish, ReqTally, build_router};
    use axum::{body::Body, http::Request, http::StatusCode};
    use http_body_util::BodyExt;
    use std::sync::Arc;
    use tower::ServiceExt;

    /// The value of the one sample line that starts with `series` (name plus labels, exactly).
    fn value_of(body: &str, series: &str) -> f64 {
        let hits: Vec<&str> = body
            .lines()
            .filter_map(|l| l.strip_prefix(series)?.strip_prefix(' '))
            .collect();
        assert_eq!(
            hits.len(),
            1,
            "want exactly one `{series}` sample in:\n{body}"
        );
        hits[0].parse().unwrap()
    }

    #[test]
    fn label_values_escape_exactly_what_the_format_reserves() {
        assert_eq!(escape_label(r#"a\b"c"#), r#"a\\b\"c"#);
        assert_eq!(escape_label("x\ny"), r"x\ny");
        assert_eq!(escape_label("org/repo:Q4_K_M"), "org/repo:Q4_K_M");
    }

    /// Completions and failures land in the counters with their real values, and the gauges read
    /// the live slot and queue state.
    #[tokio::test]
    async fn counters_and_gauges_report_what_the_server_did() {
        let a: Arc<dyn ChatGenerator> = Arc::new(crate::tests::EchoGen("alpha"));
        let b: Arc<dyn ChatGenerator> = Arc::new(crate::tests::EchoGen("beta"));
        let state = AppState::multi(
            vec![("alpha".into(), a, 3), ("be\"ta".into(), b, 1)],
            Arc::new(Config::default()),
        );
        let rec = ReqTally::new().finish(
            crate::ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 100,
                completion_tokens: 20,
                cached_tokens: 0,
                ..Default::default()
            },
            Finish::Stop,
        );
        state.stats.fold_completion(&rec);
        state.stats.fold_completion(&rec);
        state.stats.fold_failure();
        let _held = state.models[0].slots.clone().acquire_owned().await.unwrap();
        let _active = crate::ActiveGuard::new(state.stats.clone());

        let body = render(&state);
        assert_eq!(value_of(&body, r#"infr_requests_total{result="ok"}"#), 2.0);
        assert_eq!(
            value_of(&body, r#"infr_requests_total{result="error"}"#),
            1.0
        );
        assert_eq!(value_of(&body, "infr_prompt_tokens_total"), 200.0);
        assert_eq!(value_of(&body, "infr_generation_tokens_total"), 40.0);
        assert_eq!(value_of(&body, "infr_requests_running"), 1.0);
        assert_eq!(value_of(&body, "infr_requests_waiting"), 0.0);
        assert_eq!(value_of(&body, r#"infr_slots{model="alpha"}"#), 3.0);
        assert_eq!(value_of(&body, r#"infr_slots_busy{model="alpha"}"#), 1.0);
        assert_eq!(value_of(&body, r#"infr_slots{model="be\"ta"}"#), 1.0);
        assert_eq!(value_of(&body, r#"infr_slots_busy{model="be\"ta"}"#), 0.0);
        assert!(value_of(&body, "infr_decode_seconds_total") >= 0.0);
        assert_eq!(
            value_of(&body, r#"infr_context_tokens{model="alpha"}"#),
            4096.0
        );
        assert_eq!(
            value_of(&body, r#"infr_device_memory_total_bytes{model="alpha"}"#),
            (8u64 << 30) as f64
        );
        assert_eq!(
            value_of(
                &body,
                r#"infr_device_memory_available_bytes{model="alpha"}"#
            ),
            (6u64 << 30) as f64
        );
        // Every family is declared once, before its samples.
        for name in ["infr_requests_total", "infr_slots", "infr_slots_busy"] {
            let decl = format!("# TYPE {name} ");
            assert_eq!(body.matches(&decl).count(), 1, "{name}:\n{body}");
            let first_sample = body.find(&format!("\n{name}")).unwrap();
            assert!(body.find(&decl).unwrap() < first_sample, "{name}:\n{body}");
        }
    }

    /// The interval drain behind the log line must not reset what a scraper sees.
    #[test]
    fn draining_the_log_interval_leaves_the_counters_alone() {
        let state = AppState::headless("m", Arc::new(Config::default()));
        state.stats.fold_failure();
        state.stats.drain(std::time::Duration::from_secs(1));
        let body = render(&state);
        assert_eq!(
            value_of(&body, r#"infr_requests_total{result="error"}"#),
            1.0
        );
    }

    /// A model with nothing to report about its device gets no sample at all, not a zero.
    #[test]
    fn an_unreported_device_has_no_samples() {
        let body = render(&AppState::headless("m", Arc::new(Config::default())));
        assert!(body.contains("# TYPE infr_device_memory_total_bytes gauge"));
        for name in ["infr_context_tokens", "infr_device_memory_total_bytes"] {
            assert!(!body.contains(&format!("\n{name}{{")), "{name}:\n{body}");
        }
    }

    #[tokio::test]
    async fn the_route_serves_the_text_format_behind_the_api_key() {
        let mut cfg = Config::default();
        cfg.serve.api_keys = Some(vec!["s3cret".into()]);
        let state = AppState::headless("hidden-model", Arc::new(cfg));
        let get = |auth: Option<&str>| {
            let mut b = Request::builder().uri("/metrics");
            if let Some(a) = auth {
                b = b.header("authorization", a);
            }
            b.body(Body::empty()).unwrap()
        };

        let resp = build_router(state.clone())
            .oneshot(get(None))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(!String::from_utf8_lossy(&bytes).contains("hidden-model"));

        let resp = build_router(state)
            .oneshot(get(Some("Bearer s3cret")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[CONTENT_TYPE], CONTENT_TYPE_TEXT);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        assert_eq!(value_of(&body, r#"infr_slots{model="hidden-model"}"#), 1.0);
    }

    #[test]
    fn metric_help_lines_match_current_routes_and_token_accounting() {
        let body = render(&AppState::headless("m", Arc::new(Config::default())));
        let help_of = |name: &str| {
            body.lines()
                .find_map(|l| l.strip_prefix(&format!("# HELP {name} ")))
                .unwrap_or_else(|| panic!("missing HELP for {name}:\n{body}"))
        };
        let req_help = help_of("infr_requests_total");
        assert!(req_help.contains("/v1/chat/completions"), "{req_help}");
        assert!(req_help.contains("/v1/completions"), "{req_help}");
        assert!(
            req_help.contains("times out while queued is error"),
            "{req_help}"
        );
        let prompt_help = help_of("infr_prompt_tokens_total");
        assert!(prompt_help.contains("cached_tokens"), "{prompt_help}");
        assert!(prompt_help.contains("every backend"), "{prompt_help}");
    }

    #[test]
    fn cached_prompt_tokens_are_counted_separately_from_prefilled_tokens() {
        let state = AppState::headless("m", Arc::new(Config::default()));
        let first = ReqTally::new().finish(
            crate::ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 100,
                completion_tokens: 10,
                cached_tokens: 40,
                ..Default::default()
            },
            Finish::Stop,
        );
        let second = ReqTally::new().finish(
            crate::ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 80,
                completion_tokens: 5,
                cached_tokens: 80,
                ..Default::default()
            },
            Finish::Stop,
        );
        state.stats.fold_completion(&first);
        state.stats.fold_completion(&second);

        let body = render(&state);
        assert_eq!(value_of(&body, "infr_prompt_tokens_total"), 60.0);
        assert_eq!(value_of(&body, "infr_prompt_tokens_cached_total"), 120.0);
        let decl = "# TYPE infr_prompt_tokens_cached_total counter";
        assert_eq!(body.matches(decl).count(), 1, "{body}");
        assert!(
            body.find(decl).unwrap() < body.find("\ninfr_prompt_tokens_cached_total ").unwrap(),
            "{body}"
        );
    }

    #[test]
    fn latency_histograms_emit_cumulative_buckets_sum_and_count() {
        let state = AppState::headless("m", Arc::new(Config::default()));
        let record = |prefill_ms: u64, total_ms: u64| {
            let mut rec = ReqTally::new().finish(
                crate::ChatOutcome {
                    finish: Finish::Stop,
                    prompt_tokens: 10,
                    completion_tokens: 5,
                    cached_tokens: 0,
                    ..Default::default()
                },
                Finish::Stop,
            );
            rec.prefill = std::time::Duration::from_millis(prefill_ms);
            rec.decode = std::time::Duration::from_millis(total_ms - prefill_ms);
            rec.total = std::time::Duration::from_millis(total_ms);
            rec
        };
        // Exact boundary (0.01s / 0.1s), mid-range (0.25s / 2.5s), and overflow (> 60s).
        state.stats.fold_completion(&record(10, 100));
        state.stats.fold_completion(&record(250, 2_500));
        state.stats.fold_completion(&record(75_000, 90_000));

        let body = render(&state);
        let check =
            |name: &str, expected_finite: [f64; LATENCY_BUCKETS.len()], expected_sum: f64| {
                let decl = format!("# TYPE {name} histogram");
                assert_eq!(body.matches(&decl).count(), 1, "{name}:\n{body}");
                let first_bucket = body.find(&format!("\n{name}_bucket{{")).unwrap();
                assert!(body.find(&decl).unwrap() < first_bucket, "{name}:\n{body}");

                let mut counts = Vec::with_capacity(LATENCY_BUCKETS.len() + 1);
                for ((_, le), expected) in LATENCY_BUCKETS.iter().zip(expected_finite) {
                    let v = value_of(&body, &format!(r#"{name}_bucket{{le="{le}"}}"#));
                    assert_eq!(v, expected, "{name} le={le}:\n{body}");
                    counts.push(v);
                }
                let inf = value_of(&body, &format!(r#"{name}_bucket{{le="+Inf"}}"#));
                counts.push(inf);
                assert!(
                    counts.windows(2).all(|w| w[0] <= w[1]),
                    "{name} buckets must be monotonically non-decreasing: {counts:?}"
                );
                let count = value_of(&body, &format!("{name}_count"));
                assert_eq!(inf, count, "{name} +Inf must equal _count");
                assert_eq!(count, 3.0, "{name} _count");
                let sum = value_of(&body, &format!("{name}_sum"));
                assert!(
                    (sum - expected_sum).abs() < 1e-9,
                    "{name} _sum: got {sum}, want {expected_sum}"
                );
            };

        check(
            "infr_time_to_first_token_seconds",
            [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            75.26,
        );
        check(
            "infr_request_duration_seconds",
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            92.6,
        );
    }
}
