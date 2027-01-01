//! The result line of `infr bench`: its text and `--json` shapes.

use super::*;

/// [`print_bench_avg`] plus the optional MTP segment: `mtp` is `None` for every run without
/// `--mtp` (the default, head-bearing model or not), in which case this is BYTE-IDENTICAL to the
/// pre-MTP output (falls straight through to `print_bench_avg`) — a plain `infr bench` prints
/// nothing about MTP, matching `llama-bench`.
#[cfg(any(vulkan_backend, metal_backend))]
#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per part of the result line"
)]
pub(super) fn print_bench_avg_mtp(
    samples: &[f64],
    label: &str,
    depth: usize,
    // Backend tag passed through to the no-MTP fallback (" [metal]" / " [cpu]" / "") — PR #42
    // routed cmd_bench_metal here and the hardcoded "" silently dropped its " [metal]" tag.
    suffix: &str,
    reps: usize,
    json: bool,
    workload: &str,
    mtp: Option<&MtpBenchStats>,
    placement: Option<&infr_llama::BenchPlacement>,
    device: &infr_llama::BenchDevice,
) {
    let Some(m) = mtp else {
        print_bench_avg(
            samples, label, depth, suffix, reps, json, workload, placement, device,
        );
        return;
    };
    let avg = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    let ratio = m.ts / avg.max(1e-9);
    if json {
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!(
            "{}",
            bench_json_line(samples, workload, Some(m), placement, device)
        );
        return;
    }
    let d = if depth > 0 {
        format!(" @ d{depth}")
    } else {
        String::new()
    };
    // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
    println!(
        "{label}{d}: {avg:.1} t/s | mtp{}: {:.1} t/s ({ratio:.2}x, alpha={:.2}, draft {:.0}% verify {:.0}% catchup {:.0}%, workload {SENTENCE_WORKLOAD})  ({reps} reps{}){}{}",
        m.n_gen,
        m.ts,
        m.alpha,
        m.draft_pct,
        m.verify_pct,
        m.catchup_pct,
        spread_note(samples, avg),
        placement_note(placement),
        workload_note(workload),
    );
}

/// Serialize a [`infr_llama::BenchDevice`] into `infr bench --json`'s `"device"` object.
pub(super) fn bench_device_json(d: &infr_llama::BenchDevice) -> serde_json::Value {
    let mut obj = serde_json::json!({
        "index": d.index,
        "name": d.name,
        "vendor": d.vendor,
        "backend": d.backend,
        "driver_name": d.driver_name,
        "driver_version": d.driver_version,
    });
    if let Some(m) = &d.multi {
        obj["multi"] = serde_json::json!({
            "mode": m.mode.as_str(),
            "devices": m.devices,
            "p2p": m.p2p,
        });
    }
    obj
}

/// `infr bench --json`'s one output line, as a string — the SINGLE place the machine-readable
/// shape is built, so both the plain and the MTP printer emit the same contract and it can be
/// parsed in a test.
///
/// **The contract this holds:** a one-element array whose object starts with `avg_ts`, matching
/// `llama-bench -o json` closely enough that `ModelBench::infr_json` (and any user script) reads
/// it with `[0]["avg_ts"]`. Everything else is ADDITIVE — `reps_ts`, `workload`, `device`, and the
/// placement fields — so adding a field can never break a reader. It must also be the ONLY thing on
/// stdout: `main` pins the tracing subscriber to stderr for exactly this reason.
pub(super) fn bench_json_line(
    samples: &[f64],
    workload: &str,
    mtp: Option<&MtpBenchStats>,
    placement: Option<&infr_llama::BenchPlacement>,
    device: &infr_llama::BenchDevice,
) -> String {
    let avg = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    let reps_ts: Vec<String> = samples.iter().map(|s| format!("{s:.2}")).collect();
    let mtp_fields = match mtp {
        Some(m) => format!(
            ", \"mtp_ts\": {:.2}, \"mtp_ratio\": {:.4}, \"alpha\": {:.4}, \"draft_pct\": {:.1}, \"verify_pct\": {:.1}, \"catchup_pct\": {:.1}, \"mtp_workload\": \"{SENTENCE_WORKLOAD}\"",
            m.ts,
            m.ts / avg.max(1e-9),
            m.alpha,
            m.draft_pct,
            m.verify_pct,
            m.catchup_pct
        ),
        None => String::new(),
    };
    let place = match placement {
        Some(p) => {
            // A dense model has no expert placement to report, so the keys are ABSENT there
            // rather than zeroed — `experts_paged: 0` would read as "measured, all resident".
            let experts = match p.expert_layers {
                0 => String::new(),
                n => format!(
                    ", \"experts_paged\": {}, \"expert_layers\": {n}",
                    p.experts_paged
                ),
            };
            let kv_k = infr_core::decode_spec::block_spec(p.kv_k).name;
            let kv_v = infr_core::decode_spec::block_spec(p.kv_v).name;
            let pause = match p.rep_pause.as_secs_f64() * 1e3 {
                ms if ms > 0.0 => format!(", \"rep_pause_ms\": {ms:.1}"),
                _ => String::new(),
            };
            format!(
                ", \"ubatch\": {}, \"ubatch_pinned\": {}, \"kv_k\": {}, \"kv_v\": {}, \"submit_cap\": {}{experts}{pause}",
                p.ubatch,
                p.ubatch_pinned,
                serde_json::Value::from(kv_k),
                serde_json::Value::from(kv_v),
                p.submit_cap
            )
        }
        None => String::new(),
    };
    let device = bench_device_json(device);
    format!(
        "[{{\"avg_ts\": {avg:.2}{mtp_fields}, \"reps_ts\": [{}], \"workload\": {}, \"device\": {device}{place}}}]",
        reps_ts.join(", "),
        serde_json::Value::from(workload),
    )
}

/// The ` [workload llama-bench]` fragment every `infr bench` result line ends with: a figure
/// measured on one workload does not compare with one measured on another
/// (`infr_llama::BenchWorkload`).
pub(super) fn workload_note(workload: &str) -> String {
    format!(" [workload {workload}]")
}

/// How the reps SPREAD, as `min-max` t/s plus the peak-to-peak percentage of the mean — the half
/// of a benchmark result an average deletes.
///
/// See docs/perf/benchmarking.md, "Run-to-run spread and the bench warmup": on this hardware a
/// prefill average is reproducible to a few percent and a single leg can be 9% off, so an average
/// alone cannot tell a real 3% win from noise. The spread can, and it costs nothing to print — the
/// samples are already in hand. Empty/one-sample input gives an empty string (nothing to say).
pub(super) fn spread_note(samples: &[f64], avg: f64) -> String {
    if samples.len() < 2 {
        return String::new();
    }
    let lo = samples.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    format!(
        ", {lo:.1}-{hi:.1}, spread {:.1}%",
        (hi - lo) / avg.max(1e-9) * 100.0
    )
}

/// The `[ubatch N, kv <fmt>, submit unlimited]` (or `kv <k>/<v>` when K and V differ) fragment
/// `infr bench` appends so a throughput number can be attributed later — see
/// [`infr_llama::BenchPlacement`] for why these and not others — plus, for an MoE model,
/// `experts paged N/M`: a run that pages its experts is several times slower and used to be
/// indistinguishable from a resident one (`docs/internals/disk-streaming.md` §3.8).
/// Empty for the CPU/Metal arms, which have no Vulkan placement to report.
pub(super) fn placement_note(p: Option<&infr_llama::BenchPlacement>) -> String {
    let Some(p) = p else {
        return String::new();
    };
    let experts = match p.expert_layers {
        0 => String::new(),
        n => format!(", experts paged {}/{n}", p.experts_paged),
    };
    let kv_k = infr_core::decode_spec::block_spec(p.kv_k).name;
    let kv_v = infr_core::decode_spec::block_spec(p.kv_v).name;
    let kv = if kv_k == kv_v {
        kv_k.to_string()
    } else {
        format!("{kv_k}/{kv_v}")
    };
    let pause = match p.rep_pause.as_secs_f64() * 1e3 {
        ms if ms > 0.0 => format!(", rep pause {ms:.1} ms"),
        _ => String::new(),
    };
    format!(
        " [ubatch {}{}, kv {kv}, submit {}{experts}{pause}]",
        p.ubatch,
        if p.ubatch_pinned { " pinned" } else { "" },
        if p.submit_cap == 0 {
            "unlimited".to_string()
        } else {
            format!("split/{}", p.submit_cap)
        },
    )
}

/// Shared bench-result reporter: average the per-rep t/s samples and print either the JSON shape
/// (`[{"avg_ts": ..}]`, llama-bench-comparable) or `label[ @ dN][tag]: X t/s (N reps)`, both
/// naming the workload. One implementation for the dense-CPU / qwen35 bench tails (they
/// previously each had a copy).
///
/// Both shapes carry the per-rep spread and — on Vulkan — the [`infr_llama::BenchPlacement`] the
/// run settled on. The JSON keeps `avg_ts` as its first key and only ADDS fields, so
/// `llama-bench -o json` consumers (including this CLI's own `ModelBench::infr_json`) are
/// unaffected.
#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per part of the result line"
)]
pub(super) fn print_bench_avg(
    samples: &[f64],
    label: &str,
    depth: usize,
    tag: &str,
    reps: usize,
    json: bool,
    workload: &str,
    placement: Option<&infr_llama::BenchPlacement>,
    device: &infr_llama::BenchDevice,
) {
    let avg = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    if json {
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!(
            "{}",
            bench_json_line(samples, workload, None, placement, device)
        );
    } else {
        let d = if depth > 0 {
            format!(" @ d{depth}")
        } else {
            String::new()
        };
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!(
            "{label}{d}{tag}: {avg:.1} t/s  ({reps} reps{}){}{}",
            spread_note(samples, avg),
            placement_note(placement),
            workload_note(workload),
        );
    }
}
