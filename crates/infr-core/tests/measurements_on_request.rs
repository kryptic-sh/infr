//! **A test that only measures runs only when asked.** `infr-testkit`'s `measurement_only` and
//! `measure_requested` keep the timings out of a run without `INFR_MEASURE=1`, and a gate put on
//! a test that judges something would take its check out of that run without a word. So every
//! caller is listed here: [`WHOLE`] for a test that is a measurement and nothing else, [`TIMED`]
//! for one that also checks and gates its timings alone. A call anywhere else, a second call in a
//! listed function or a listed function without its call fails.
//!
//! The other way round, an ignored test of `infr-vulkan` or `infr-llama` whose name reads like a
//! measurement ([`reads_like_a_measurement`]) is on one of the lists, [`KEPT`] among them, which
//! says why a run without `INFR_MEASURE` still runs it.
//!
//! `infr-metal` is not held to the naming rule. Its bandwidth probes are test targets of their
//! own, which CI leaves out and `metal.yml` runs when its `probes` input names them.
//!
//! What it cannot see, being a source scan: a gate passed as a function value or imported under
//! an alias, a test that reads `INFR_MEASURE` itself, a test ignored through
//! `#[cfg_attr(.., ignore)]`, a measurement whose name [`reads_like_a_measurement`] does not
//! match, and whether a check of a [`TIMED`] test sits below its gate. Review has to catch those.

use std::ops::Range;
use std::path::{Path, PathBuf};

#[path = "scan_support/blank_code.rs"]
mod blank_code;

/// A function of a file under `crates/`.
type Listed = (&'static str, &'static str);

/// The tests that return at once without `INFR_MEASURE`.
const WHOLE: &[Listed] = &[
    (
        "infr-llama/src/seam/model/max_vram_tests/load_checks.rs",
        "weight_commit_over_floor_by_model",
    ),
    (
        "infr-llama/src/seam/runner/runner_tests/arena_estimate.rs",
        "activation_arena_estimate_report",
    ),
    (
        "infr-llama/tests/cpu_backend/mtp.rs",
        "mtp_head_trunk_acceptance_rate",
    ),
    (
        "infr-llama/tests/dsv4_cpu_bench.rs",
        "dsv4_cpu_fixture_bench",
    ),
    (
        "infr-vulkan/src/adapter/adapter_tests/float_cm8.rs",
        "float_cm8_vs_fma_wide_bench",
    ),
    (
        "infr-vulkan/src/kernels/kernels_tests.rs",
        "coopmat_gemm_bench",
    ),
    (
        "infr-vulkan/src/kernel_precision.rs",
        "measure_reduction_orders",
    ),
    (
        "infr-vulkan/src/recorder/recorder_tests/attention_nc_fa.rs",
        "attention_prefill_nc_fa_bench",
    ),
    (
        "infr-vulkan/src/recorder/recorder_tests/attention_nc_fa.rs",
        "attention_prefill_nc_fa_bidir_bench",
    ),
    ("infr-vulkan/tests/attn_dsplit_probe.rs", "dsplit_bench"),
    ("infr-vulkan/tests/attn_ktile_probe.rs", "ktile_bench"),
    ("infr-vulkan/tests/bandwidth_probe.rs", "bandwidth_probe"),
    ("infr-vulkan/tests/bw_scan.rs", "bw_scan"),
    (
        "infr-vulkan/tests/dispatch_budget_probe.rs",
        "probe_heavy_dispatch_duration",
    ),
    ("infr-vulkan/tests/float_gemv_bw.rs", "bf16_gemv_qwen3_bw"),
    ("infr-vulkan/tests/gemm_bench.rs", "q4k_gemm_variants_bench"),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "qwen35_gemm_inventory_bench",
    ),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "qwen3_gemm_inventory_bench",
    ),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "qwen3_8b_gemm_shapes_bench",
    ),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "wide_square_occupancy_sweep",
    ),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "wide_n128_crossover_sweep",
    ),
    ("infr-vulkan/tests/gemm_bench.rs", "chained_op_bubble_bench"),
    ("infr-vulkan/tests/gemm_bench.rs", "qwen35_dn_attn_bench"),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "moe_expert_grid_bound_bench",
    ),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "moe_expert_row_tile_bench",
    ),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "moe_expert_row_tile_bench_down",
    ),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "moe_expert_down_i8cm_bench",
    ),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "dense_small_m_row_tile_bench",
    ),
    ("infr-vulkan/tests/gemm_bench.rs", "bm16_crossover_bench"),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "dense_m256_projection_bench",
    ),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "moe_expert_row_tile_bench_real_skew",
    ),
    ("infr-vulkan/tests/kq_fma_gemv.rs", "kq_fma_gemv_bw"),
    ("infr-vulkan/tests/kq_fma_gemv.rs", "kq_fma_mrow_bw"),
    ("infr-vulkan/tests/logits_tail.rs", "logits_tail_time"),
    ("infr-vulkan/tests/mmv_q4k_meta.rs", "packed_metadata_bw"),
    ("infr-vulkan/tests/small_m_bench.rs", "small_m_linear_bench"),
];

/// The tests that check in every run and take their timings only under `INFR_MEASURE`.
const TIMED: &[Listed] = &[
    ("infr-vulkan/src/wddm_probe.rs", "wddm_budget_probe"),
    ("infr-vulkan/tests/decode_gemv_bw.rs", "decode_gemv_bw"),
    ("infr-vulkan/tests/float_gemv_bw.rs", "float_gemv_bw"),
    (
        "infr-vulkan/tests/gemm_bench.rs",
        "decode_attn_variants_bench",
    ),
    (
        "infr-vulkan/tests/interconnect_probe.rs",
        "interconnect_probe",
    ),
    ("infr-vulkan/tests/norm_width_bench.rs", "norm_width_bench"),
];

/// Tests a reader might take for measurements that run without `INFR_MEASURE`: the file, the
/// function and why.
const KEPT: &[(&str, &str, &str)] = &[
    (
        "infr-llama/src/seam/model/max_vram_tests/load_checks.rs",
        "arena_commits_its_floor_for_a_model",
        "checks the arena's commit against its floor",
    ),
    (
        "infr-llama/src/seam/model/vulkan_tests.rs",
        "a_bench_prefill_that_ends_off_the_tile_grid_takes_the_flash_kernel",
        "a route check",
    ),
    (
        "infr-llama/tests/cpu_backend/mtp.rs",
        "mtp_spec_acceptance_stats",
        "the only passing test of the speculative loop",
    ),
    (
        "infr-llama/tests/cpu_emulation.rs",
        "counts_of_activation_codes_that_differ_between_production_and_the_emulation",
        "its preconditions are checked nowhere else",
    ),
    (
        "infr-llama/tests/dsv4_cpu_bench.rs",
        "dsv4_cpu_op_bench",
        "asserts that the top-k mask it times keeps `top_k` blocks",
    ),
    (
        "infr-llama/tests/dsv4_cpu_bench.rs",
        "dsv4_cpu_moe_prefill_bench",
        "runs only with `INFR_DSV4_MOE_BENCH` set",
    ),
    (
        "infr-llama/tests/gpu_tolerance.rs",
        "measure_gpu_tolerance",
        "where the tolerance gate's numbers come from, run by name",
    ),
    (
        "infr-llama/tests/gpu_tolerance.rs",
        "measure_precision",
        "gated by its own environment variables",
    ),
    (
        "infr-llama/tests/support/metal.rs",
        "measure_metal_tolerance",
        "the Metal gate's numbers, run by name",
    ),
    (
        "infr-llama/tests/synthetic_deepseek2/mistral3_vulkan.rs",
        "gpu_synthetic_mistral3_straddling_chunk_matches_one_row_at_a_time",
        "a parity check",
    ),
    (
        "infr-llama/tests/synthetic_deepseek2/mistral_large3.rs",
        "gpu_synthetic_mistral_large3_straddling_chunk_matches_one_row_at_a_time",
        "a parity check",
    ),
    (
        "infr-vulkan/src/adapter/adapter_tests/refusals.rs",
        "a_bench_run_stops_at_the_first_kernel_that_does_not_build",
        "a refusal check",
    ),
    (
        "infr-vulkan/src/kernel_precision/elementwise/rope.rs",
        "measure_rope_native_sincos",
        "judges its cases",
    ),
    (
        "infr-vulkan/src/kernel_precision/exl3.rs",
        "measure_exl3_prefill_coopmat",
        "judges its cases",
    ),
    (
        "infr-vulkan/src/kernel_precision/moe_mmq.rs",
        "measure_experts_hi",
        "judges its cases",
    ),
    (
        "infr-vulkan/src/kernel_precision/moe_mmq.rs",
        "measure_moe_float",
        "judges its cases",
    ),
    (
        "infr-vulkan/src/lib_tests/init.rs",
        "config_masks_the_capability_probe",
        "a capability check",
    ),
    (
        "infr-vulkan/src/lib_tests/pacing.rs",
        "forward_clock_measures_gpu_time",
        "checks the forward clock",
    ),
    (
        "infr-vulkan/src/lib_tests/pacing.rs",
        "finish_timed_returns_the_segments_gpu_time",
        "checks the returned time",
    ),
    (
        "infr-vulkan/src/llc.rs",
        "llc_sweep",
        "checks the cache detection it sweeps",
    ),
    (
        "infr-vulkan/src/pool/gpu_tests.rs",
        "pooled_allocate_and_free_cycle_time",
        "checks the pool's behaviour over the cycles it times",
    ),
    (
        "infr-vulkan/src/uma_probe.rs",
        "uma_placement_probe",
        "checks the placements it times",
    ),
    (
        "infr-vulkan/tests/interconnect_probe.rs",
        "p2p_external_memory_probe",
        "checks the bytes that cross",
    ),
    (
        "infr-vulkan/tests/kv_addr_parity.rs",
        "kv_isa_probe",
        "compiles and runs the kernels whose machine code it dumps",
    ),
    (
        "infr-vulkan/tests/kv_addr_parity.rs",
        "attn_partial_isa_probe",
        "compiles and runs the kernels whose machine code it dumps",
    ),
    (
        "infr-vulkan/tests/warp_gemm_parity.rs",
        "warp_ag_isa_probe",
        "compiles and runs the kernels whose machine code it dumps",
    ),
];

/// The two functions of `infr-testkit` that gate a measurement.
const GATE_WHOLE: &str = "measurement_only";
const GATE_TIMED: &str = "measure_requested";

/// Where the two are defined, and one calls the other.
const DEFINED_IN: &str = "infr-testkit/src/measure.rs";

/// The crates whose ignored tests are held to the naming rule.
const GPU_CRATES: &[&str] = &["infr-llama/", "infr-vulkan/"];

fn reads_like_a_measurement(name: &str) -> bool {
    const ENDS: &[&str] = &[
        "_bench", "_bw", "_sweep", "_probe", "_report", "_rate", "_stats", "_time",
    ];
    name.starts_with("measure_")
        || name.starts_with("probe_")
        || name.contains("_bench_")
        || ENDS.iter().any(|end| name.ends_with(end))
}

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The byte offsets where `word` stands in `code` as a whole identifier.
fn words<'a>(code: &'a str, word: &'a str) -> impl Iterator<Item = usize> + 'a {
    code.match_indices(word).filter_map(move |(at, _)| {
        let before = code[..at].chars().next_back();
        let after = code[at + word.len()..].chars().next();
        (!before.is_some_and(is_ident) && !after.is_some_and(is_ident)).then_some(at)
    })
}

/// The name of the first `fn` at or after `from`, and where the name ends.
fn next_fn(code: &str, from: usize) -> Option<(&str, usize)> {
    let at = from + words(&code[from..], "fn").next()?;
    let rest = code[at + 2..].trim_start();
    let start = code.len() - rest.len();
    let len = rest.find(|c| !is_ident(c)).unwrap_or(rest.len());
    Some((&rest[..len], start + len))
}

/// The body of the function whose name ends at `from`: from its opening brace to the closing one.
/// `None` for a signature without a body, or a `fn` type.
fn body(code: &str, from: usize) -> Option<Range<usize>> {
    let mut nested = 0usize;
    let mut braces = 0usize;
    let mut open = None;
    for (at, c) in code[from..].char_indices() {
        let at = from + at;
        match (open, c) {
            (None, '(' | '[') => nested += 1,
            (None, ')' | ']') => nested = nested.checked_sub(1)?,
            (None, ';') if nested == 0 => return None,
            (None, '{') if nested == 0 => {
                open = Some(at);
                braces = 1;
            }
            (Some(_), '{') => braces += 1,
            (Some(start), '}') => {
                braces -= 1;
                if braces == 0 {
                    return Some(start..at + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// The function each call of `gate` in `code` sits in: the innermost one, `"?"` outside all.
fn callers<'a>(code: &'a str, gate: &str) -> Vec<&'a str> {
    let mut functions = Vec::new();
    for at in words(code, "fn") {
        if let Some((name, end)) = next_fn(code, at)
            && let Some(body) = body(code, end)
        {
            functions.push((name, body));
        }
    }
    words(code, gate)
        .filter(|&at| code[at + gate.len()..].trim_start().starts_with('('))
        .filter(|&at| !code[..at].trim_end().ends_with("fn"))
        .map(|at| {
            functions
                .iter()
                .filter(|(_, body)| body.contains(&at))
                .min_by_key(|(_, body)| body.len())
                .map_or("?", |(name, _)| name)
        })
        .collect()
}

/// The names of the `#[ignore]`d functions of `code`.
fn ignored(code: &str) -> Vec<&str> {
    code.match_indices("#[ignore")
        .filter_map(|(at, _)| next_fn(code, at).map(|(name, _)| name))
        .collect()
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    for entry in entries {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            if path.file_name().is_none_or(|n| n != "target") {
                rust_files(&path, out);
            }
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn every_gated_measurement_is_listed_and_every_listed_one_is_gated() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/");
    let mut files = Vec::new();
    rust_files(crates, &mut files);

    let (mut whole, mut timed, mut unlisted) = (Vec::new(), Vec::new(), Vec::new());
    let mut kept_found = Vec::new();
    let mut ignored_seen = 0usize;
    for path in &files {
        let rel = path
            .strip_prefix(crates)
            .expect("a file under crates/")
            .to_string_lossy()
            .replace('\\', "/");
        if rel == DEFINED_IN {
            continue;
        }
        let text = std::fs::read_to_string(path).expect("read a source file");
        let code = blank_code::blank_comments_and_literals(&text);
        for (gate, found) in [(GATE_WHOLE, &mut whole), (GATE_TIMED, &mut timed)] {
            found.extend(
                callers(&code, gate)
                    .into_iter()
                    .map(|name| (rel.clone(), name.to_string())),
            );
        }
        for name in ignored(&code) {
            ignored_seen += 1;
            if let Some(&(file, function, _)) =
                KEPT.iter().find(|(f, n, _)| *f == rel && *n == name)
            {
                kept_found.push((file, function));
                continue;
            }
            let listed = |list: &[Listed]| list.iter().any(|(f, n)| *f == rel && *n == name);
            if GPU_CRATES.iter().any(|c| rel.starts_with(c))
                && reads_like_a_measurement(name)
                && !listed(WHOLE)
                && !listed(TIMED)
            {
                unlisted.push(format!("{rel}: {name}"));
            }
        }
    }
    assert!(
        ignored_seen > 0,
        "no ignored test among {} files under {}",
        files.len(),
        crates.display()
    );

    for (gate, list_name, list, mut found) in [
        (GATE_WHOLE, "WHOLE", WHOLE, whole),
        (GATE_TIMED, "TIMED", TIMED, timed),
    ] {
        let mut want: Vec<(String, String)> = list
            .iter()
            .map(|&(f, n)| (f.to_string(), n.to_string()))
            .collect();
        want.sort();
        found.sort();
        let extra: Vec<_> = found
            .iter()
            .filter(|c| !want.contains(c))
            .map(|(f, n)| format!("{f}: {n}"))
            .collect();
        let missing: Vec<_> = want
            .iter()
            .filter(|c| !found.contains(c))
            .map(|(f, n)| format!("{f}: {n}"))
            .collect();
        assert!(
            found == want,
            "the calls of `{gate}` differ from {list_name}. A gate takes what follows it out of \
             a normal run, so a test that judges something keeps its checks above it.\n\
             not listed: {extra:#?}\nlisted, not called: {missing:#?}\n\
             calls found: {}, listed: {}",
            found.len(),
            want.len()
        );
    }

    let stale: Vec<_> = KEPT
        .iter()
        .filter(|(f, n, _)| !kept_found.contains(&(*f, *n)))
        .map(|(f, n, why)| format!("{f}: {n} ({why})"))
        .collect();
    assert!(
        stale.is_empty(),
        "KEPT names no ignored test there: {stale:#?}"
    );
    assert!(
        unlisted.is_empty(),
        "these ignored tests read like measurements and are on no list: gate one with \
         `{GATE_WHOLE}` or `{GATE_TIMED}`, or say in KEPT why it always runs:\n  {}",
        unlisted.join("\n  ")
    );
}

#[test]
fn the_scanner_finds_the_calls_and_the_ignored_tests() {
    let src = r##"
use infr_testkit::{measure_requested, measurement_only};

/// Calls `measurement_only()` in a comment only.
#[test]
#[ignore = "requires a Vulkan GPU { ("]
fn gated_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let s = "measure_requested()";
}

#[test]
#[ignore]
fn outer_probe(x: [u8; 4]) {
    fn inner() -> bool {
        measure_requested ()
    }
    inner();
    let f: fn(u8) -> u8 = |a| a;
    measure_requested();
}

fn measure_requested_elsewhere() {}
"##;
    let code = blank_code::blank_comments_and_literals(src);
    assert_eq!(callers(&code, GATE_WHOLE), ["gated_bench"]);
    assert_eq!(callers(&code, GATE_TIMED), ["inner", "outer_probe"]);
    assert_eq!(ignored(&code), ["gated_bench", "outer_probe"]);
    assert!(reads_like_a_measurement("moe_tile_bench_down"));
    assert!(!reads_like_a_measurement("kq_fma_gemv_parity"));
}
