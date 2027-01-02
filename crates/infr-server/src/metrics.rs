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

use crate::{AppState, ReqRecord, auth_gate, openai_response};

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
        self.render_series(out, name, &[]);
    }

    fn render_series(&self, out: &mut String, name: &str, extra_labels: &[(&str, &str)]) {
        Self::render_combined_series(&[self], out, name, extra_labels);
    }

    fn render_combined_series(
        histograms: &[&Self],
        out: &mut String,
        name: &str,
        extra_labels: &[(&str, &str)],
    ) {
        let bucket_name = format!("{name}_bucket");
        let mut cumulative = 0u64;
        let mut labels = Vec::with_capacity(extra_labels.len() + 1);
        labels.extend_from_slice(extra_labels);
        for (idx, &(_, le)) in LATENCY_BUCKETS.iter().enumerate() {
            cumulative += histograms
                .iter()
                .map(|h| h.buckets[idx].load(Ordering::Relaxed))
                .sum::<u64>();
            labels.push(("le", le));
            sample(out, &bucket_name, &labels, cumulative);
            labels.pop();
        }
        cumulative += histograms
            .iter()
            .map(|h| h.overflow.load(Ordering::Relaxed))
            .sum::<u64>();
        labels.push(("le", "+Inf"));
        sample(out, &bucket_name, &labels, cumulative);
        let sum_nanos: u64 = histograms
            .iter()
            .map(|h| h.sum_nanos.load(Ordering::Relaxed))
            .sum();
        let sum_name = format!("{name}_sum");
        sample(out, &sum_name, extra_labels, sum_nanos as f64 / 1e9);
        let count_name = format!("{name}_count");
        sample(out, &count_name, extra_labels, cumulative);
    }
}

/// Point-in-time copy of [`Lifetime`] counters for `/metrics` and `/status`.
#[derive(Debug, Default, Clone, Copy)]
pub struct LifetimeSnapshot {
    pub ok: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub prompt_tokens: u64,
    pub cached_prompt_tokens: u64,
    pub gen_tokens: u64,
    pub prefill_nanos: u64,
    pub decode_nanos: u64,
}

impl LifetimeSnapshot {
    fn add(&mut self, other: Self) {
        self.ok += other.ok;
        self.failed += other.failed;
        self.cancelled += other.cancelled;
        self.prompt_tokens += other.prompt_tokens;
        self.cached_prompt_tokens += other.cached_prompt_tokens;
        self.gen_tokens += other.gen_tokens;
        self.prefill_nanos += other.prefill_nanos;
        self.decode_nanos += other.decode_nanos;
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

    pub(crate) fn snapshot(&self) -> LifetimeSnapshot {
        LifetimeSnapshot {
            ok: self.ok.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            cancelled: self.cancelled.load(Ordering::Relaxed),
            prompt_tokens: self.prompt_tokens.load(Ordering::Relaxed),
            cached_prompt_tokens: self.cached_prompt_tokens.load(Ordering::Relaxed),
            gen_tokens: self.gen_tokens.load(Ordering::Relaxed),
            prefill_nanos: self.prefill_nanos.load(Ordering::Relaxed),
            decode_nanos: self.decode_nanos.load(Ordering::Relaxed),
        }
    }
}

type CounterReader = fn(&LifetimeSnapshot) -> f64;
type HistogramPicker = fn(&Lifetime) -> &AtomicHistogram;

const REQUESTS_HELP: &str = "Generation requests finished across /v1/chat/completions and \
     /v1/completions, by result. A request cut short during generation by the deadline is ok: it \
     returns its partial completion (one that times out while queued is error). One whose client \
     left before its reply was finished is cancelled.";

const LIFETIME_COUNTERS: [(&str, &str, &str, CounterReader); 5] = [
    (
        "infr_prompt_tokens_total",
        "infr_model_prompt_tokens_total",
        "Prompt tokens finished requests prefilled (prompt_tokens minus cached_tokens on every \
         backend, excluding any prefix reused from a KV cache).",
        |s| s.prompt_tokens as f64,
    ),
    (
        "infr_prompt_tokens_cached_total",
        "infr_model_prompt_tokens_cached_total",
        "Prompt tokens finished requests reused from a KV cache without prefilling.",
        |s| s.cached_prompt_tokens as f64,
    ),
    (
        "infr_generation_tokens_total",
        "infr_model_generation_tokens_total",
        "Tokens generated by finished requests. A failed or cancelled request's partial \
         tokens are not counted.",
        |s| s.gen_tokens as f64,
    ),
    (
        "infr_prefill_seconds_total",
        "infr_model_prefill_seconds_total",
        "Time finished requests spent before their first token.",
        |s| s.prefill_nanos as f64 / 1e9,
    ),
    (
        "infr_decode_seconds_total",
        "infr_model_decode_seconds_total",
        "Time finished requests spent after their first token.",
        |s| s.decode_nanos as f64 / 1e9,
    ),
];

const LIFETIME_HISTOGRAMS: [(&str, &str, &str, HistogramPicker); 2] = [
    (
        "infr_time_to_first_token_seconds",
        "infr_model_time_to_first_token_seconds",
        "Time from the start of generation, once a slot is held, to the first generated token \
         for finished requests.",
        |l| &l.ttft,
    ),
    (
        "infr_request_duration_seconds",
        "infr_model_request_duration_seconds",
        "Time from the start of generation to the end of finished requests.",
        |l| &l.request_duration,
    ),
];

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
    let snap = life.snapshot();
    let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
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

    family(&mut out, "infr_requests_total", "counter", REQUESTS_HELP);
    sample(
        &mut out,
        "infr_requests_total",
        &[("result", "ok")],
        snap.ok,
    );
    sample(
        &mut out,
        "infr_requests_total",
        &[("result", "error")],
        snap.failed,
    );
    sample(
        &mut out,
        "infr_requests_total",
        &[("result", "cancelled")],
        snap.cancelled,
    );

    for (name, _, help, read) in LIFETIME_COUNTERS {
        family(&mut out, name, "counter", help);
        sample(&mut out, name, &[], read(&snap));
    }

    for (name, _, help, pick) in LIFETIME_HISTOGRAMS {
        pick(life).render(&mut out, name, help);
    }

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

    let models = state.manager.models();
    let groups = state.manager.groups();
    if groups.len() > 1 {
        render_per_model_stats(&mut out, state);
    }

    family(
        &mut out,
        "infr_slots",
        "gauge",
        "Concurrent generation slots per model (--parallel).",
    );
    for g in groups {
        let capacity: usize = g.replicas.iter().map(|&i| models[i].slot_capacity()).sum();
        sample(&mut out, "infr_slots", &[("model", &g.id)], capacity);
    }
    family(
        &mut out,
        "infr_slots_busy",
        "gauge",
        "Slots generating right now, per model.",
    );
    for g in groups {
        let busy: usize = g.replicas.iter().map(|&i| models[i].busy()).sum();
        sample(&mut out, "infr_slots_busy", &[("model", &g.id)], busy);
    }

    render_residency_metrics(&mut out, models, groups);

    // What each generator can see of its device, aggregated per model id so replicas never emit
    // duplicate Prometheus series. A model whose backend reports nothing gets no sample, which
    // Prometheus reads as "no data" rather than as a zero.
    struct GroupStatus {
        ctx_per_slot: Option<u64>,
        memory_total_bytes: Option<u64>,
        memory_available_bytes: Option<u64>,
    }
    let reported: Vec<(&str, GroupStatus)> = groups
        .iter()
        .map(|g| {
            let mut ctx_per_slot: Option<u64> = None;
            let mut memory_total_bytes: Option<u64> = None;
            let mut memory_available_bytes: Option<u64> = None;
            for &idx in &g.replicas {
                let Some(engine) = models[idx].resident_engine() else {
                    continue;
                };
                let s = engine.status();
                if let Some(c) = s.ctx_per_slot {
                    let c = c as u64;
                    ctx_per_slot = Some(ctx_per_slot.map_or(c, |prev| prev.min(c)));
                }
                if let Some(mem) = s.memory {
                    *memory_total_bytes.get_or_insert(0) += mem.total_bytes;
                    *memory_available_bytes.get_or_insert(0) += mem.available_bytes;
                }
            }
            (
                &*g.id,
                GroupStatus {
                    ctx_per_slot,
                    memory_total_bytes,
                    memory_available_bytes,
                },
            )
        })
        .collect();
    type Reading = fn(&GroupStatus) -> Option<u64>;
    let gauges: [(&str, &str, Reading); 3] = [
        (
            "infr_context_tokens",
            "Context window each slot holds, per model.",
            |s| s.ctx_per_slot,
        ),
        (
            "infr_device_memory_total_bytes",
            "Memory of the device serving each model; on an integrated GPU, the shared pool; on \
             Metal, the recommended working set.",
            |s| s.memory_total_bytes,
        ),
        (
            "infr_device_memory_available_bytes",
            "Device memory this process could still allocate: by the driver's budget, the host's \
             free memory, or on Metal the working-set budget less this process's allocations.",
            |s| s.memory_available_bytes,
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

/// Per-model request, token and latency metrics for `infr multi`. Emitted under `infr_model_*`
/// families so PromQL aggregations over either `infr_*` or `infr_model_*` never double-count.
fn render_per_model_stats(out: &mut String, state: &AppState) {
    let models = state.manager.models();
    let groups = state.manager.groups();
    let snapshots: Vec<_> = groups
        .iter()
        .map(|g| {
            let mut sum = LifetimeSnapshot::default();
            for &idx in &g.replicas {
                sum.add(models[idx].stats.lifetime.snapshot());
            }
            (&*g.id, sum)
        })
        .collect();

    family(
        out,
        "infr_model_requests_total",
        "counter",
        &format!("{REQUESTS_HELP} Broken down by model."),
    );
    for (id, snap) in &snapshots {
        for (result, value) in [
            ("ok", snap.ok),
            ("error", snap.failed),
            ("cancelled", snap.cancelled),
        ] {
            sample(
                out,
                "infr_model_requests_total",
                &[("model", id), ("result", result)],
                value,
            );
        }
    }

    for (_, name, help, read) in LIFETIME_COUNTERS {
        family(out, name, "counter", help);
        for (id, snap) in &snapshots {
            sample(out, name, &[("model", id)], read(snap));
        }
    }

    for (_, name, help, pick) in LIFETIME_HISTOGRAMS {
        family(out, name, "histogram", help);
        for g in groups {
            let histograms: Vec<&AtomicHistogram> = g
                .replicas
                .iter()
                .map(|&idx| pick(&models[idx].stats.lifetime))
                .collect();
            AtomicHistogram::render_combined_series(&histograms, out, name, &[("model", &g.id)]);
        }
    }

    family(
        out,
        "infr_model_requests_running",
        "gauge",
        "Requests holding a slot and generating, per model.",
    );
    for g in groups {
        let running: u64 = g
            .replicas
            .iter()
            .map(|&idx| models[idx].stats.active.load(Ordering::Relaxed))
            .sum();
        sample(
            out,
            "infr_model_requests_running",
            &[("model", &g.id)],
            running,
        );
    }

    family(
        out,
        "infr_model_requests_waiting",
        "gauge",
        "Requests waiting to be prepared or for a free slot, per model.",
    );
    for g in groups {
        let waiting: u64 = g
            .replicas
            .iter()
            .map(|&idx| models[idx].stats.queued.load(Ordering::Relaxed))
            .sum();
        sample(
            out,
            "infr_model_requests_waiting",
            &[("model", &g.id)],
            waiting,
        );
    }
}

/// Per-model residency, load, park, share, and wait-for-model metrics.
fn render_residency_metrics(
    out: &mut String,
    models: &[crate::ManagedModel],
    groups: &[crate::ReplicaGroup],
) {
    let snapshots: Vec<(&str, Vec<crate::ModelResidencySnapshot>)> = groups
        .iter()
        .map(|g| {
            let snaps = g
                .replicas
                .iter()
                .map(|&idx| models[idx].residency_snapshot())
                .collect();
            (&*g.id, snaps)
        })
        .collect();

    family(
        out,
        "infr_model_resident",
        "gauge",
        "Resident replicas currently loaded for each model (1 when resident, 0 when not loaded).",
    );
    for (id, snaps) in &snapshots {
        let resident: usize = snaps
            .iter()
            .filter(|s| matches!(s.state, crate::ModelState::Resident))
            .count();
        sample(out, "infr_model_resident", &[("model", id)], resident);
    }

    family(
        out,
        "infr_model_loads_total",
        "counter",
        "Total completed model loads, per model.",
    );
    for (id, snaps) in &snapshots {
        let loads: u64 = snaps.iter().map(|s| s.loads).sum();
        sample(out, "infr_model_loads_total", &[("model", id)], loads);
    }

    family(
        out,
        "infr_model_parks_total",
        "counter",
        "Total model parks, per model and reason.",
    );
    for (id, snaps) in &snapshots {
        let idle: u64 = snaps.iter().map(|s| s.parks_idle).sum();
        let evict: u64 = snaps.iter().map(|s| s.parks_evict).sum();
        sample(
            out,
            "infr_model_parks_total",
            &[("model", id), ("reason", crate::ParkReason::Idle.as_str())],
            idle,
        );
        sample(
            out,
            "infr_model_parks_total",
            &[("model", id), ("reason", crate::ParkReason::Evict.as_str())],
            evict,
        );
    }

    family(
        out,
        "infr_model_load_seconds_total",
        "counter",
        "Cumulative seconds spent loading the model onto its device.",
    );
    for (id, snaps) in &snapshots {
        let secs: f64 = snaps.iter().map(|s| s.load_seconds_total).sum();
        sample(out, "infr_model_load_seconds_total", &[("model", id)], secs);
    }

    family(
        out,
        "infr_model_share_bytes",
        "gauge",
        "Configured device memory share for each model, in bytes.",
    );
    for (id, snaps) in &snapshots {
        let mut share: Option<u64> = None;
        for s in snaps {
            if let Some(bytes) = s.share_bytes {
                *share.get_or_insert(0) += bytes;
            }
        }
        if let Some(bytes) = share {
            sample(out, "infr_model_share_bytes", &[("model", id)], bytes);
        }
    }

    family(
        out,
        "infr_requests_waiting_model",
        "gauge",
        "Requests currently waiting for the model to load, per model.",
    );
    for (id, snaps) in &snapshots {
        let waiting: usize = snaps.iter().map(|s| s.waiting_model).sum();
        sample(
            out,
            "infr_requests_waiting_model",
            &[("model", id)],
            waiting,
        );
    }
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
        let _held = state.manager.models()[0]
            .slots
            .clone()
            .acquire_owned()
            .await
            .unwrap();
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

    /// Strict parser and structural validator for the Prometheus 0.0.4 text exposition format.
    fn assert_valid_prometheus_text(body: &str) {
        use std::collections::{BTreeMap, HashMap, HashSet};

        assert!(
            body.ends_with('\n'),
            "Prometheus text exposition must end with a trailing newline"
        );

        fn valid_metric_name(name: &str) -> bool {
            let mut chars = name.chars();
            let Some(first) = chars.next() else {
                return false;
            };
            (first.is_ascii_alphabetic() || first == '_' || first == ':')
                && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
        }

        fn valid_label_name(name: &str) -> bool {
            let mut chars = name.chars();
            let Some(first) = chars.next() else {
                return false;
            };
            !name.starts_with("__")
                && (first.is_ascii_alphabetic() || first == '_')
                && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        }

        fn parse_labels(mut s: &str) -> BTreeMap<String, String> {
            let mut map = BTreeMap::new();
            while !s.is_empty() {
                let eq = s
                    .find('=')
                    .unwrap_or_else(|| panic!("expected '=' in {s:?}"));
                let key = &s[..eq];
                assert!(valid_label_name(key), "invalid label name {key:?}");
                s = &s[eq + 1..];
                assert!(
                    s.starts_with('"'),
                    "label value must start with '\"' in {s:?}"
                );
                s = &s[1..];
                let mut val = String::new();
                let mut chars = s.char_indices();
                let mut closed = None;
                while let Some((idx, c)) = chars.next() {
                    match c {
                        '"' => {
                            closed = Some(idx);
                            break;
                        }
                        '\\' => {
                            let (_, esc) = chars.next().expect("dangling backslash in label");
                            match esc {
                                '\\' => val.push('\\'),
                                '"' => val.push('"'),
                                'n' => val.push('\n'),
                                other => panic!("unexpected escape \\{other} in label value"),
                            }
                        }
                        '\n' => panic!("unescaped newline in label value"),
                        other => val.push(other),
                    }
                }
                let end = closed.expect("unterminated label value quote");
                assert!(
                    map.insert(key.to_owned(), val).is_none(),
                    "duplicate label {key:?}"
                );
                s = &s[end + 1..];
                if let Some(rest) = s.strip_prefix(',') {
                    s = rest;
                } else {
                    assert!(s.is_empty(), "expected ',' or end of labels before {s:?}");
                }
            }
            map
        }

        fn parse_sample(line: &str) -> (&str, BTreeMap<String, String>, f64) {
            let (metric_and_labels, val_str) = line
                .rsplit_once(' ')
                .unwrap_or_else(|| panic!("sample missing value separator: {line:?}"));
            let value: f64 = val_str
                .parse()
                .unwrap_or_else(|e| panic!("invalid sample float {val_str:?} in {line:?}: {e}"));
            assert!(!value.is_nan(), "unexpected NaN in sample line {line:?}");
            if let Some((name, rest)) = metric_and_labels.split_once('{') {
                let inner = rest
                    .strip_suffix('}')
                    .unwrap_or_else(|| panic!("missing '}}' in {line:?}"));
                assert!(valid_metric_name(name), "invalid metric name {name:?}");
                (name, parse_labels(inner), value)
            } else {
                assert!(
                    valid_metric_name(metric_and_labels),
                    "invalid metric name {metric_and_labels:?}"
                );
                (metric_and_labels, BTreeMap::new(), value)
            }
        }

        type HistKey = (String, BTreeMap<String, String>);
        let mut helps = HashSet::new();
        let mut types: HashMap<String, String> = HashMap::new();
        let mut current_family: Option<String> = None;
        let mut seen_families: HashSet<String> = HashSet::new();
        let mut seen_samples: HashSet<(String, BTreeMap<String, String>)> = HashSet::new();
        let mut hist_buckets: HashMap<HistKey, Vec<(String, f64)>> = HashMap::new();
        let mut hist_counts: HashMap<HistKey, f64> = HashMap::new();
        let mut hist_sums: HashMap<HistKey, f64> = HashMap::new();

        for line in body.lines() {
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("# HELP ") {
                let (name, _help) = rest
                    .split_once(' ')
                    .unwrap_or_else(|| panic!("malformed HELP line: {line:?}"));
                assert!(valid_metric_name(name), "invalid HELP metric name {name:?}");
                assert!(helps.insert(name.to_owned()), "duplicate HELP for {name:?}");
                if current_family.as_deref() != Some(name) {
                    assert!(
                        seen_families.insert(name.to_owned()),
                        "interleaved family {name:?}"
                    );
                    current_family = Some(name.to_owned());
                }
            } else if let Some(rest) = line.strip_prefix("# TYPE ") {
                let (name, kind) = rest
                    .split_once(' ')
                    .unwrap_or_else(|| panic!("malformed TYPE line: {line:?}"));
                assert!(valid_metric_name(name), "invalid TYPE metric name {name:?}");
                assert!(
                    matches!(
                        kind,
                        "counter" | "gauge" | "histogram" | "summary" | "untyped"
                    ),
                    "invalid TYPE {kind:?} for {name:?}"
                );
                assert!(
                    types.insert(name.to_owned(), kind.to_owned()).is_none(),
                    "duplicate TYPE for {name:?}"
                );
                assert_eq!(
                    current_family.as_deref(),
                    Some(name),
                    "TYPE without preceding HELP for {name:?}"
                );
            } else {
                assert!(!line.starts_with('#'), "unexpected comment line: {line:?}");
                let (metric, labels, value) = parse_sample(line);
                assert!(
                    seen_samples.insert((metric.to_owned(), labels.clone())),
                    "duplicate sample for {metric}{labels:?}"
                );
                let fam = current_family
                    .as_deref()
                    .unwrap_or_else(|| panic!("sample before any HELP/TYPE: {line:?}"));
                let kind = types
                    .get(fam)
                    .unwrap_or_else(|| panic!("sample before TYPE for {fam:?}"));
                assert!(helps.contains(fam), "sample before HELP for {fam:?}");
                if kind == "histogram" {
                    if let Some(stem) = metric.strip_suffix("_bucket") {
                        assert_eq!(stem, fam, "histogram bucket mismatch: {line:?}");
                        let mut key_labels = labels.clone();
                        let le = key_labels
                            .remove("le")
                            .unwrap_or_else(|| panic!("histogram bucket missing le: {line:?}"));
                        hist_buckets
                            .entry((fam.to_owned(), key_labels))
                            .or_default()
                            .push((le, value));
                    } else if let Some(stem) = metric.strip_suffix("_count") {
                        assert_eq!(stem, fam, "histogram count mismatch: {line:?}");
                        assert!(
                            hist_counts
                                .insert((fam.to_owned(), labels), value)
                                .is_none()
                        );
                    } else if let Some(stem) = metric.strip_suffix("_sum") {
                        assert_eq!(stem, fam, "histogram sum mismatch: {line:?}");
                        assert!(hist_sums.insert((fam.to_owned(), labels), value).is_none());
                    } else {
                        panic!("unexpected sample metric {metric:?} for histogram {fam:?}");
                    }
                } else {
                    assert_eq!(
                        metric, fam,
                        "sample metric {metric:?} outside family {fam:?}"
                    );
                }
            }
        }

        for ((fam, labels), buckets) in &hist_buckets {
            assert_eq!(
                buckets.last().map(|(le, _)| le.as_str()),
                Some("+Inf"),
                "histogram {fam} {labels:?} must end with le=\"+Inf\""
            );
            let finite: Vec<f64> = buckets[..buckets.len() - 1]
                .iter()
                .map(|(le, _)| le.parse::<f64>().unwrap())
                .collect();
            assert!(
                finite.windows(2).all(|w| w[0] < w[1]),
                "histogram {fam} {labels:?} buckets not ascending: {finite:?}"
            );
            let vals: Vec<f64> = buckets.iter().map(|(_, v)| *v).collect();
            assert!(
                vals.windows(2).all(|w| w[0] <= w[1]),
                "histogram {fam} {labels:?} counts not monotonic: {vals:?}"
            );
            let inf = vals.last().copied().unwrap();
            let count = hist_counts
                .get(&(fam.clone(), labels.clone()))
                .copied()
                .expect("missing _count");
            assert_eq!(inf, count, "{fam} {labels:?} +Inf != _count");
            assert!(
                hist_sums.contains_key(&(fam.clone(), labels.clone())),
                "missing _sum for {fam} {labels:?}"
            );
        }
    }

    #[test]
    fn single_model_metrics_remain_backward_compatible_and_valid() {
        let a: Arc<dyn ChatGenerator> = Arc::new(crate::tests::EchoGen("alpha"));
        let state = AppState::new(a, "alpha", 2, Arc::new(Config::default()));
        let count = crate::RequestCount::with_model(
            1,
            "/v1/chat/completions",
            "alpha".into(),
            state.stats.clone(),
            state.manager.models()[0].stats.clone(),
        );
        let rec = ReqTally::new().finish(
            crate::ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 50,
                cached_tokens: 10,
                completion_tokens: 8,
                ..Default::default()
            },
            Finish::Stop,
        );
        assert!(count.completed(&rec));

        let body = render(&state);
        assert_valid_prometheus_text(&body);
        assert_eq!(value_of(&body, r#"infr_requests_total{result="ok"}"#), 1.0);
        assert_eq!(value_of(&body, "infr_prompt_tokens_total"), 40.0);
        assert_eq!(value_of(&body, "infr_prompt_tokens_cached_total"), 10.0);
        assert_eq!(value_of(&body, "infr_generation_tokens_total"), 8.0);
        for multi_only in [
            "infr_model_requests_total",
            "infr_model_prompt_tokens_total",
            "infr_model_generation_tokens_total",
            "infr_model_requests_running",
            "infr_model_requests_waiting",
        ] {
            assert!(
                !body.contains(multi_only),
                "single-model /metrics must not emit {multi_only}:\n{body}"
            );
        }
        assert_eq!(
            value_of(&body, r#"infr_model_resident{model="alpha"}"#),
            1.0
        );
        assert_eq!(
            value_of(&body, r#"infr_model_loads_total{model="alpha"}"#),
            0.0
        );
        assert_eq!(
            value_of(&body, r#"infr_requests_waiting_model{model="alpha"}"#),
            0.0
        );
    }

    #[tokio::test]
    async fn multi_model_metrics_track_per_model_counters_and_escape_labels() {
        let m1 = r#"org/repo"v1\test"#;
        let m2 = "mod\nel\"2";
        let m3 = "alpha";
        let state = AppState::multi(
            vec![
                (m1.into(), Arc::new(crate::tests::EchoGen("one")), 2),
                (m2.into(), Arc::new(crate::tests::EchoGen("two")), 3),
                (m3.into(), Arc::new(crate::tests::EchoGen("three")), 1),
            ],
            Arc::new(Config::default()),
        );

        let c1 = crate::RequestCount::with_model(
            1,
            "/v1/chat/completions",
            m1.into(),
            state.stats.clone(),
            state.manager.models()[0].stats.clone(),
        );
        let mut r1 = ReqTally::new().finish(
            crate::ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 100,
                cached_tokens: 25,
                completion_tokens: 12,
                ..Default::default()
            },
            Finish::Stop,
        );
        r1.prefill = std::time::Duration::from_millis(50);
        r1.decode = std::time::Duration::from_millis(200);
        r1.total = std::time::Duration::from_millis(250);
        assert!(c1.completed(&r1));

        let c1_cancel = crate::RequestCount::with_model(
            2,
            "/v1/chat/completions",
            m1.into(),
            state.stats.clone(),
            state.manager.models()[0].stats.clone(),
        );
        c1_cancel.cancelled();

        let c2 = crate::RequestCount::with_model(
            3,
            "/v1/completions",
            m2.into(),
            state.stats.clone(),
            state.manager.models()[1].stats.clone(),
        );
        let mut r2 = ReqTally::new().finish(
            crate::ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 40,
                cached_tokens: 5,
                completion_tokens: 20,
                ..Default::default()
            },
            Finish::Stop,
        );
        r2.prefill = std::time::Duration::from_millis(10);
        r2.decode = std::time::Duration::from_millis(90);
        r2.total = std::time::Duration::from_millis(100);
        assert!(c2.completed(&r2));

        let c2_err = crate::RequestCount::with_model(
            4,
            "/v1/completions",
            m2.into(),
            state.stats.clone(),
            state.manager.models()[1].stats.clone(),
        );
        assert!(c2_err.failed());

        // An unrouted body-parse refusal counts only in server-wide totals.
        state.stats.fold_failure();

        let _active_m1 = crate::ActiveGuard::for_count(&c1);
        let _queued_m2 = crate::QueuedGuard::for_count(&c2);

        let body = render(&state);
        assert_valid_prometheus_text(&body);

        // Aggregate totals preserve the sum across all models + unrouted failure.
        assert_eq!(value_of(&body, r#"infr_requests_total{result="ok"}"#), 2.0);
        assert_eq!(
            value_of(&body, r#"infr_requests_total{result="error"}"#),
            2.0
        );
        assert_eq!(
            value_of(&body, r#"infr_requests_total{result="cancelled"}"#),
            1.0
        );
        assert_eq!(value_of(&body, "infr_prompt_tokens_total"), 110.0);
        assert_eq!(value_of(&body, "infr_prompt_tokens_cached_total"), 30.0);
        assert_eq!(value_of(&body, "infr_generation_tokens_total"), 32.0);
        assert_eq!(value_of(&body, "infr_requests_running"), 1.0);
        assert_eq!(value_of(&body, "infr_requests_waiting"), 1.0);

        let e1 = escape_label(m1);
        let e2 = escape_label(m2);
        let e3 = escape_label(m3);

        // Model 1 (with backslash & quotes escaped)
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_requests_total{{model="{e1}",result="ok"}}"#)
            ),
            1.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_requests_total{{model="{e1}",result="error"}}"#)
            ),
            0.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_requests_total{{model="{e1}",result="cancelled"}}"#)
            ),
            1.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_prompt_tokens_total{{model="{e1}"}}"#)
            ),
            75.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_prompt_tokens_cached_total{{model="{e1}"}}"#)
            ),
            25.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_generation_tokens_total{{model="{e1}"}}"#)
            ),
            12.0
        );
        assert!(
            (value_of(
                &body,
                &format!(r#"infr_model_prefill_seconds_total{{model="{e1}"}}"#)
            ) - 0.05)
                .abs()
                < 1e-9
        );
        assert!(
            (value_of(
                &body,
                &format!(r#"infr_model_decode_seconds_total{{model="{e1}"}}"#)
            ) - 0.2)
                .abs()
                < 1e-9
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_time_to_first_token_seconds_count{{model="{e1}"}}"#)
            ),
            1.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_request_duration_seconds_count{{model="{e1}"}}"#)
            ),
            1.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_requests_running{{model="{e1}"}}"#)
            ),
            1.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_requests_waiting{{model="{e1}"}}"#)
            ),
            0.0
        );

        // Model 2 (with newline & quote escaped)
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_requests_total{{model="{e2}",result="ok"}}"#)
            ),
            1.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_requests_total{{model="{e2}",result="error"}}"#)
            ),
            1.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_prompt_tokens_total{{model="{e2}"}}"#)
            ),
            35.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_generation_tokens_total{{model="{e2}"}}"#)
            ),
            20.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_requests_running{{model="{e2}"}}"#)
            ),
            0.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_requests_waiting{{model="{e2}"}}"#)
            ),
            1.0
        );

        // Model 3 (untouched) stays zero.
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_requests_total{{model="{e3}",result="ok"}}"#)
            ),
            0.0
        );
        assert_eq!(
            value_of(
                &body,
                &format!(r#"infr_model_prompt_tokens_total{{model="{e3}"}}"#)
            ),
            0.0
        );
    }

    /// Multiple replicas sharing a wire model id aggregate into one Prometheus series per metric
    /// (never emitting duplicate label sets).
    #[tokio::test]
    async fn replicas_aggregate_slots_and_stats_without_duplicate_series() {
        let r0: Arc<dyn ChatGenerator> = Arc::new(crate::tests::EchoGen("r0"));
        let r1: Arc<dyn ChatGenerator> = Arc::new(crate::tests::EchoGen("r1"));
        let other: Arc<dyn ChatGenerator> = Arc::new(crate::tests::EchoGen("other"));
        let state = AppState::multi(
            vec![
                ("qwen3".into(), r0, 2),
                ("qwen3".into(), r1, 3),
                ("gemma".into(), other, 1),
            ],
            Arc::new(Config::default()),
        );
        let _h0 = state.manager.models()[0]
            .slots
            .clone()
            .acquire_owned()
            .await
            .unwrap();
        let _h1 = state.manager.models()[1]
            .slots
            .clone()
            .acquire_owned()
            .await
            .unwrap();
        let _h2 = state.manager.models()[1]
            .slots
            .clone()
            .acquire_owned()
            .await
            .unwrap();

        let make_rec = |prefill_ms: u64, total_ms: u64| {
            let mut rec = ReqTally::new().finish(
                crate::ChatOutcome {
                    finish: Finish::Stop,
                    prompt_tokens: 10,
                    cached_tokens: 0,
                    completion_tokens: 5,
                    ..Default::default()
                },
                Finish::Stop,
            );
            rec.prefill = std::time::Duration::from_millis(prefill_ms);
            rec.total = std::time::Duration::from_millis(total_ms);
            rec
        };
        // Replica 0: 20 ms prefill (<= 0.025s), 80 ms total (<= 0.1s).
        state.manager.models()[0]
            .stats
            .fold_completion(&make_rec(20, 80));
        // Replica 1: 150 ms prefill (<= 0.25s), 400 ms total (<= 0.5s) + 1 answered.
        state.manager.models()[1]
            .stats
            .fold_completion(&make_rec(150, 400));
        state.manager.models()[1].stats.fold_answered();

        let body = render(&state);

        assert_eq!(value_of(&body, r#"infr_slots{model="qwen3"}"#), 5.0);
        assert_eq!(value_of(&body, r#"infr_slots_busy{model="qwen3"}"#), 3.0);
        assert_eq!(
            value_of(
                &body,
                r#"infr_model_requests_total{model="qwen3",result="ok"}"#
            ),
            3.0
        );
        assert_eq!(
            value_of(
                &body,
                r#"infr_model_time_to_first_token_seconds_count{model="qwen3"}"#
            ),
            2.0
        );
        assert!(
            (value_of(
                &body,
                r#"infr_model_time_to_first_token_seconds_sum{model="qwen3"}"#
            ) - 0.17)
                .abs()
                < 1e-9
        );
        assert_eq!(
            value_of(
                &body,
                r#"infr_model_time_to_first_token_seconds_bucket{model="qwen3",le="0.025"}"#
            ),
            1.0
        );
        assert_eq!(
            value_of(
                &body,
                r#"infr_model_time_to_first_token_seconds_bucket{model="qwen3",le="0.25"}"#
            ),
            2.0
        );
        assert_eq!(
            value_of(
                &body,
                r#"infr_model_request_duration_seconds_count{model="qwen3"}"#
            ),
            2.0
        );
        assert!(
            (value_of(
                &body,
                r#"infr_model_request_duration_seconds_sum{model="qwen3"}"#
            ) - 0.48)
                .abs()
                < 1e-9
        );
        assert_eq!(
            value_of(
                &body,
                r#"infr_model_request_duration_seconds_bucket{model="qwen3",le="0.1"}"#
            ),
            1.0
        );
        assert_eq!(
            value_of(
                &body,
                r#"infr_model_request_duration_seconds_bucket{model="qwen3",le="0.5"}"#
            ),
            2.0
        );
        assert_eq!(value_of(&body, r#"infr_slots{model="gemma"}"#), 1.0);
    }
}
