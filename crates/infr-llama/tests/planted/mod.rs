//! The mutation demonstrations (`docs/testing/gpu-tolerance.md`, "Mutations"; `--features mutations`):
//! each bug planted in one loaded copy of a model, that copy driven on the backend under test and
//! scored by the gate against the clean copy's CPU reference.
//!
//! Graph bugs are planted with `SeamModel::plant`; weight bugs are written into a copy of the
//! model file ([`patch`]). A clean control runs first, twice: it must pass the gate, and its two
//! runs must agree bit for bit, so a planted run that differs from it differs because of the bug.
//! Every planted run must differ from the clean one in the decode part of every prompt (its
//! logit rows, and on a routed-expert model the experts its own routers selected there: the bug
//! reached decode); where the gate must catch the bug, the run must fail it, naming a metric;
//! where the doc records that it misses, the measured distance is printed and nothing more is
//! asserted, so a tighter table later cannot break the test.
//!
//! The greedy check's demonstrations are in [`greedy`]: bugs in how a decode recording is
//! driven, which no teacher-forced run can show and that check must, and what its token rule sees
//! of the bugs here.

/// The greedy check's demonstrations.
mod greedy;
mod patch;
/// The shadow gate's demonstrations, with the order floor on and off.
mod shadow;

use super::catch::{catches, Catch, Judged};
use super::forced::{self, Case, Reference, Scored};
use infr_llama::mutation::Planted;
use infr_llama::seam::{ForcedLogits, ForcedOn};
use infr_llama::tolerance::{gate, tolerance, PathClass};
use infr_testkit::gguf::{Fill, TempGguf};
use patch::Patch;
use PathClass::{Float, FloatNoCoopmat, Int8};

/// The planted bugs.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Bug {
    RopeQueryAhead,
    MaskDropsLastKey,
    RmsEpsScaled,
    FfnDownScaled,
    FfnDownBlockScaled,
    GateUpSwapped,
    AttnResidualDropped,
    RopePairing,
    NibbleMap,
    RouterIgnoresBias,
    ReplayFeedsStaleToken,
    ReplayRewritesLastRow,
    FullAttentionWindow,
}

/// The window [`Bug::FullAttentionWindow`] narrows full attention to: a quarter of the deep case's
/// depth, so its tail attends past it, and far longer than any of the gate's own prompts, which it
/// leaves computing what they did.
const DEEP_WINDOW: usize = gate::DEEP_DEPTH / 4;

/// What [`Bug::RmsEpsScaled`] multiplies the RMSNorm epsilon by.
const EPS_FACTOR: f32 = 10.0;
/// What [`Bug::FfnDownScaled`] and [`Bug::FfnDownBlockScaled`] scale their weights by.
const BLOCK_SCALE: f32 = 1.01;

impl Bug {
    /// The bug's name in the doc's table.
    fn label(self) -> &'static str {
        match self {
            Bug::RopeQueryAhead => "(a) rope query at position + 1",
            Bug::MaskDropsLastKey => "(b) mask drops the last visible key",
            Bug::RmsEpsScaled => "(c) RMSNorm epsilon x10",
            Bug::FfnDownScaled => "(d) one layer's FFN output x1.01, through its last weight",
            Bug::FfnDownBlockScaled => "(d1) one block of one ffn_down x1.01",
            Bug::GateUpSwapped => "(e) gate and up swapped",
            Bug::AttnResidualDropped => "(f) one layer's attention residual dropped",
            Bug::RopePairing => "(g) rope pairs the wrong elements",
            Bug::NibbleMap => "(h) Q4_K nibbles swapped in one ffn_down",
            Bug::RouterIgnoresBias => "(i) MoE router ignores its bias",
            Bug::ReplayFeedsStaleToken => "(j) a replayed decode step fed the token before its own",
            Bug::ReplayRewritesLastRow => {
                "(k) a replayed decode leaves the last V row it wrote negated"
            }
            Bug::FullAttentionWindow => "(l) full attention narrowed to a window",
        }
    }

    /// The graph bug this plants, if it is one.
    fn planted(self, t: &Target) -> Option<Planted> {
        match self {
            Bug::RopeQueryAhead => Some(Planted::RopeQueryAhead),
            Bug::MaskDropsLastKey => Some(Planted::MaskDropsLastKey),
            Bug::RmsEpsScaled => Some(Planted::RmsEpsScaled(EPS_FACTOR)),
            Bug::AttnResidualDropped => Some(Planted::AttnResidualDropped {
                layer: t.resid_layer,
            }),
            Bug::ReplayFeedsStaleToken => Some(Planted::ReplayFeedsStaleToken),
            Bug::ReplayRewritesLastRow => Some(Planted::ReplayRewritesLastRow),
            Bug::FullAttentionWindow => Some(Planted::FullAttentionWindow(DEEP_WINDOW)),
            _ => None,
        }
    }

    /// Whether the bug changes the graph's identity (`precision::graph_id`, its op list), so
    /// that the clean model's emulated run cannot build the bugged graph and the emulated gate
    /// must refuse it ([`Catch::judge`]).
    fn changes_graph(self) -> bool {
        matches!(self, Bug::AttnResidualDropped)
    }

    /// Whether the gate may miss this bug on `t` in `class`, on every device: the misses
    /// `docs/testing/gpu-tolerance.md` records. Such a run is measured and printed, never required to
    /// pass or to fail. A row that only catches gross bugs (every Int8 row, and the rows a
    /// target lists in [`Target::smoke`]) may miss the fine ones; a fine row only the single
    /// mis-scaled block.
    fn may_miss(self, t: &Target, class: PathClass) -> bool {
        if class == Int8 || t.smoke.contains(&class) {
            matches!(
                self,
                Bug::RmsEpsScaled | Bug::FfnDownScaled | Bug::FfnDownBlockScaled
            )
        } else {
            self == Bug::FfnDownBlockScaled || t.fine_misses.contains(&self)
        }
    }
}

/// A model to plant bugs in and where they go.
struct Target {
    /// A `forced::MODELS` key, or `synthetic-f32` / [`forced::SYNTHETIC_MOE`].
    key: &'static str,
    /// The tolerance table's row the model is scored against.
    table: &'static str,
    /// The layer whose `ffn_down` is scaled or misread.
    ffn_layer: usize,
    /// The weight of that layer [`Bug::FfnDownScaled`] scales, by its name in the block: the last
    /// one the FFN sublayer's output passes through before the residual add, so that the scale
    /// reaches the residual stream. `ffn_down`, unless a norm follows it.
    ffn_last: &'static str,
    /// The layer whose attention residual is dropped.
    resid_layer: usize,
    /// The model's rope pairs `(p, p + head_dim/2)` (NEOX), not `(2p, 2p + 1)`.
    neox: bool,
    /// The model's vocabulary spells nothing; it is prompted with ids.
    synthetic: bool,
    /// `forced::Case::batched_prefill`: `false` for the one model here with no batched prefill.
    batched_prefill: bool,
    /// The classes, besides Int8, whose row for this model the table labels a smoke check.
    smoke: &'static [PathClass],
    /// The two FFN projections [`Bug::GateUpSwapped`] swaps in every layer, by their names in
    /// the block.
    gate_up: (&'static str, &'static str),
    /// The bugs this model's fine rows are on record as missing, besides the single mis-scaled
    /// block every row misses.
    fine_misses: &'static [Bug],
}

const QWEN3: Target = Target {
    key: "qwen3-0.6b",
    table: "Qwen3-0.6B-Q4_K_M.gguf",
    ffn_layer: 10,
    ffn_last: "ffn_down",
    resid_layer: 14,
    neox: true,
    synthetic: false,
    batched_prefill: true,
    smoke: &[],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
};

/// Llama-3.2-1B-Instruct: NORM (interleaved) rope and no per-head q/k norm, and a Q4_K_M file
/// whose `ffn_down` tensors mix `Q4_K` and `Q6_K`; the layer named here holds a `Q4_K` one, which
/// [`Bug::NibbleMap`] needs.
const LLAMA32: Target = Target {
    key: "llama32-1b",
    table: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    ffn_layer: 6,
    ffn_last: "ffn_down",
    resid_layer: 8,
    neox: false,
    synthetic: false,
    batched_prefill: true,
    smoke: &[],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
};

/// gemma-3-1b: the fused per-head norm and rope of Qwen3 (so the same pairing), and a Q4_K_M file
/// whose `ffn_down` tensors alternate between `Q4_K` and `Q6_K`; the layer named here holds a
/// `Q4_K` one, which [`Bug::NibbleMap`] needs. Its sandwich norms renormalize each sublayer's
/// output before the residual add, so a scale of the whole `ffn_down` never reaches the residual
/// stream (planted there it moved the run's worst KL only 1.3 times off the clean run's,
/// `docs/testing/gpu-tolerance.md`, "Mutations"); the post-FFN norm's gain is the weight whose scale
/// does. Its Float row is a smoke check of the
/// cooperative-matrix f16 prefill path (`TABLE`), FloatNoCoopmat the fine one.
const GEMMA3: Target = Target {
    key: "gemma3-1b",
    table: "gemma-3-1b-it-Q4_K_M.gguf",
    ffn_layer: 10,
    ffn_last: "post_ffw_norm",
    resid_layer: 13,
    neox: true,
    synthetic: false,
    batched_prefill: true,
    smoke: &[Float],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
};

const ERNIE_F16: Target = Target {
    key: "ernie-0.3b-f16",
    table: "ERNIE-4.5-0.3B-PT-F16.gguf",
    ffn_layer: 6,
    ffn_last: "ffn_down",
    resid_layer: 9,
    neox: false,
    synthetic: false,
    batched_prefill: true,
    smoke: &[],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
};

/// ERNIE-4.5-0.3B Q4_K_M, laid out as the F16 file is.
const ERNIE_Q4: Target = Target {
    key: "ernie-0.3b-q4",
    table: "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
    ffn_layer: 6,
    ffn_last: "ffn_down",
    resid_layer: 9,
    neox: false,
    synthetic: false,
    batched_prefill: true,
    smoke: &[],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
};

const SYNTHETIC: Target = Target {
    key: "synthetic-f32",
    table: "synthetic-f32",
    ffn_layer: 1,
    ffn_last: "ffn_down",
    resid_layer: 1,
    neox: false,
    synthetic: true,
    batched_prefill: true,
    smoke: &[],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
};

/// The synthetic routed-expert model, held to its own row: forced along the reference's expert
/// selections, with its own selections held to the row's routing near tie. Its weight bugs go
/// into the routed expert banks. A 1% scale of one layer's whole down bank is on record as
/// missed: the shared expert beside it is not scaled, and the run stays inside the row
/// (`docs/testing/gpu-tolerance.md`, "Mutations").
const MOE: Target = Target {
    key: forced::SYNTHETIC_MOE,
    table: forced::SYNTHETIC_MOE,
    ffn_layer: 1,
    ffn_last: "ffn_down_exps",
    resid_layer: 1,
    neox: false,
    synthetic: true,
    batched_prefill: false,
    smoke: &[],
    gate_up: ("ffn_gate_exps", "ffn_up_exps"),
    fine_misses: &[Bug::FfnDownScaled],
};

/// The synthetic models' files, written for the test that opens them.
fn synthetic_file(key: &str) -> TempGguf {
    match key {
        "synthetic-f32" => {
            TempGguf::write("planted-src", &forced::synthetic_llama(Fill::Rand(0.0)))
        }
        forced::SYNTHETIC_MOE => TempGguf::write("planted-src-moe", &forced::synthetic_moe()),
        _ => panic!("{key} is not synthetic"),
    }
}

/// The clean model of `t`, or `None` (printed) when it is not downloaded.
fn open_clean(t: &Target) -> Option<Case> {
    if t.synthetic {
        Some(forced::open_file(
            synthetic_file(t.key),
            true,
            t.batched_prefill,
        ))
    } else {
        forced::open_or_skip(t.key)
    }
}

/// A copy of `t`'s model with `bug` in it: written into a copy of the file, or planted in the
/// loaded model's graph.
fn open_planted(t: &Target, bug: Bug) -> Case {
    let synth = t.synthetic.then(|| synthetic_file(t.key));
    let src = match &synth {
        Some(f) => f.path().to_path_buf(),
        None => forced::find_model(t.key).expect("the clean model opened"),
    };
    let mut p = Patch::open(&src);
    let n_layer = p.arch_u64("block_count") as usize;
    let down = format!("blk.{}.ffn_down.weight", t.ffn_layer);
    match bug {
        Bug::FfnDownScaled => p.scale(
            &format!("blk.{}.{}.weight", t.ffn_layer, t.ffn_last),
            None,
            BLOCK_SCALE,
        ),
        Bug::FfnDownBlockScaled => {
            // One block in the middle of the tensor.
            let mid = p.blocks(&down) / 2;
            p.scale(&down, Some(mid), BLOCK_SCALE);
        }
        Bug::GateUpSwapped => {
            for l in 0..n_layer {
                p.swap(
                    &format!("blk.{l}.{}.weight", t.gate_up.0),
                    &format!("blk.{l}.{}.weight", t.gate_up.1),
                );
            }
        }
        Bug::RopePairing => {
            for (proj, norm, heads) in [
                ("attn_q", "attn_q_norm", p.arch_u64("attention.head_count")),
                (
                    "attn_k",
                    "attn_k_norm",
                    p.arch_u64("attention.head_count_kv"),
                ),
            ] {
                for l in 0..n_layer {
                    let w = format!("blk.{l}.{proj}.weight");
                    let n = format!("blk.{l}.{norm}.weight");
                    let head_dim = p.rows(&w) / heads as usize;
                    let norm = p.has(&n).then_some(n.as_str());
                    p.misorder_rope_pairs(&w, norm, head_dim, t.neox);
                }
            }
        }
        Bug::NibbleMap => p.swap_nibbles(&down),
        Bug::RouterIgnoresBias => {
            for l in 0..n_layer {
                p.zero(&format!("blk.{l}.exp_probs_b.bias"));
            }
        }
        Bug::RopeQueryAhead
        | Bug::MaskDropsLastKey
        | Bug::RmsEpsScaled
        | Bug::AttnResidualDropped
        | Bug::ReplayFeedsStaleToken
        | Bug::ReplayRewritesLastRow
        | Bug::FullAttentionWindow => {}
    }
    let mut case = open_patched(t, &format!("{bug:?}"), p, synth);
    if let Some(planted) = bug.planted(t) {
        case.model.plant(planted);
    }
    case
}

/// The model `p` patched, written to a file named for `tag` and opened as a case; `synth` is the
/// synthetic model's source file, kept until the copy is written.
fn open_patched(t: &Target, tag: &str, p: Patch, synth: Option<TempGguf>) -> Case {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let file = TempGguf::write_copy(dir, &format!("planted-{}-{tag}", t.key), &p.bytes);
    drop(p);
    drop(synth);
    forced::open_file(file, t.synthetic, t.batched_prefill)
}

/// One run of one prompt: the digests of what it computed before its first decode row and from
/// it on ([`digests`]).
type Digests = std::collections::BTreeMap<(usize, String), (u64, u64)>;

/// What one evaluation measured: the gate's failures, each run's worst steady-phase KL and mean KL
/// over its bounds (infinite when a row could not be scored), and the rows' digests.
struct Outcome {
    failures: Vec<String>,
    /// Each run's [`gate::RunOutcome::row_binds`], by the run's name.
    row_binds: std::collections::BTreeMap<String, bool>,
    ratios: std::collections::BTreeMap<String, (f64, f64)>,
    digests: Digests,
}

/// The digests of a run's prefill part and of its decode part: the logit rows' bit patterns, and
/// on a routed-expert model the experts its own routers selected at those positions. The run is
/// forced along the reference's selections, so a bug that only changes which experts a router
/// picks changes no logit; it shows in the selections.
fn digests(g: &ForcedLogits) -> (u64, u64) {
    let split = g.prefill_rows * g.vocab;
    let mut parts = [
        bytemuck::cast_slice::<f32, u8>(&g.logits[..split]).to_vec(),
        bytemuck::cast_slice::<f32, u8>(&g.logits[split..]).to_vec(),
    ];
    if let Some(r) = &g.routing {
        // The first decode row's position: the selections before it belong to the prompt.
        let per_pos = r.layers.len() * r.n_used;
        let (prompt, decode) = r.ids.split_at(g.positions[g.prefill_rows] * per_pos);
        parts[0].extend_from_slice(bytemuck::cast_slice(prompt));
        parts[1].extend_from_slice(bytemuck::cast_slice(decode));
    }
    let [prefill, decode] = parts.map(|p| infr_testkit::gguf::fnv1a64(&p));
    (prefill, decode)
}

/// Score `test`'s `runs` on `on` against `reference` with the gate, for the table row `table`.
fn run_case(
    label: &str,
    table: &str,
    reference: &Reference,
    test: &Case,
    on: ForcedOn,
    runs: &[(&str, PathClass)],
) -> Outcome {
    let _guard = forced::watchdog(label, forced::GATE_TIMEOUT);
    let mut ratios = std::collections::BTreeMap::new();
    let mut digests = Digests::new();
    let mut seen = |pi: usize, name: &str, g: &ForcedLogits, s: Option<&Scored>| {
        digests.insert((pi, name.to_string()), self::digests(g));
        let class = runs.iter().find(|r| r.0 == name).expect("a named run").1;
        let bound = tolerance(table, class).steady;
        let r: &mut (f64, f64) = ratios.entry(name.to_string()).or_default();
        match s {
            Some(s) => {
                for p in [&s.prefill, &s.decode]
                    .into_iter()
                    .filter(|p| p.positions > 0)
                {
                    r.0 = r.0.max(p.kl.worst.value / bound.kl_max);
                    r.1 = r.1.max(p.kl.mean() / bound.kl_mean);
                }
            }
            None => *r = (f64::INFINITY, f64::INFINITY),
        }
    };
    let evaluation = forced::evaluation_of(label, table, reference, test, on, runs, &mut seen);
    let row_binds = evaluation
        .runs
        .iter()
        .map(|r| (r.name.clone(), r.row_binds))
        .collect();
    let mut failures = evaluation.failures;
    forced::check_prefill(reference, label, &mut failures);
    Outcome {
        failures,
        row_binds,
        ratios,
        digests,
    }
}

/// Plant each of `bugs` in `t`'s model in turn, drive it on `on` with `runs`, and check what the
/// gate does (see the module doc). Prints one `PLANTED` line per bug and run, the doc's table.
fn demonstrate(t: &Target, on: ForcedOn, runs: &[(&str, PathClass)], bugs: &[Bug]) {
    let Some(clean) = open_clean(t) else {
        return;
    };
    let device = match on {
        ForcedOn::Vulkan => match forced::resident_device_beside_copy_for(t.key, clean.bytes) {
            Some(d) => d,
            None => return,
        },
        _ => format!("{on:?}"),
    };
    let t0 = std::time::Instant::now();
    // Served through the reference cache like the gate's own: on a switched card every control and
    // planted run is emulated, and each then reads what one of them computed.
    let reference_case = forced::reference_case(&clean);
    let reference = forced::reference_with_cache(&reference_case, forced::ref_cache());
    let control = run_case("clean control", t.table, &reference, &clean, on, runs);
    let again = run_case(
        "clean control, again",
        t.table,
        &reference,
        &clean,
        on,
        runs,
    );
    assert!(
        control.failures.is_empty(),
        "the clean {} fails the gate on {device}, so no planted bug can be measured against it:\n  {}",
        t.key,
        control.failures.join("\n  ")
    );
    assert_eq!(
        control.digests, again.digests,
        "two clean runs of {} on {device} differ, so a planted run differing from them proves \
         nothing",
        t.key
    );
    for (run, r) in &control.ratios {
        println!(
            "PLANTED model={} device={device} bug=clean run={run} kl_ratio={:.3} mean_ratio={:.3}",
            t.key, r.0, r.1
        );
    }
    let mut wrong = Vec::new();
    for &bug in bugs {
        let test = open_planted(t, bug);
        let o = run_case(bug.label(), t.table, &reference, &test, on, runs);
        drop(test);
        for &(run, class) in runs {
            // The prompts whose decode rows the bug left bit-identical to the clean run's.
            let unchanged: Vec<usize> = (0..clean.prompts.len())
                .filter(|&pi| {
                    let k = (pi, run.to_string());
                    o.digests[&k].1 == control.digests[&k].1
                })
                .collect();
            let catch = catches(&o.failures, run);
            let judged = catch.judge(
                bug.changes_graph(),
                o.row_binds[run],
                bug.may_miss(t, class),
            );
            let Catch { caught, refused } = catch;
            let (kl, mean) = o.ratios[run];
            println!(
                "PLANTED model={} device={device} bug={:?} run={run} class={class:?} verdict={} \
                 kl_ratio={kl:.3} mean_ratio={mean:.3} first={}",
                t.key,
                bug,
                judged.verdict(),
                caught.first().or(refused.first()).copied().unwrap_or("-")
            );
            if !unchanged.is_empty() {
                wrong.push(format!(
                    "{} on {run}: decode rows identical to the clean run's on prompts \
                     {unchanged:?}: the bug did not reach decode",
                    bug.label()
                ));
            }
            if judged == Judged::Refused {
                wrong.push(format!(
                    "{} on {run} ({class:?}): the emulation refused the bugged run, so nothing \
                     compared it there:\n  {}",
                    bug.label(),
                    refused.join("\n  ")
                ));
            } else if !judged.passes() {
                wrong.push(format!(
                    "{} on {run} ({class:?}) passed the gate: KL {kl:.3}x and mean KL {mean:.3}x \
                     its bound",
                    bug.label()
                ));
            }
        }
    }
    eprintln!(
        "time planted {}: {:.1}s on {device}",
        t.key,
        t0.elapsed().as_secs_f64()
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The bugs the synthetic routed-expert model takes: one in what its routers select, and a fine
/// and a gross one in what its routed experts compute.
const MOE_BUGS: &[Bug] = &[
    Bug::RouterIgnoresBias,
    Bug::FfnDownScaled,
    Bug::GateUpSwapped,
];

/// The bugs every dense model takes.
const DENSE_BUGS: &[Bug] = &[
    Bug::RopeQueryAhead,
    Bug::MaskDropsLastKey,
    Bug::RmsEpsScaled,
    Bug::FfnDownScaled,
    Bug::FfnDownBlockScaled,
    Bug::GateUpSwapped,
    Bug::AttnResidualDropped,
    Bug::RopePairing,
];

/// The hooks are wired, on the CPU reference (no GPU or model needed): every planted bug changes
/// the synthetic model's output, and the gate catches every one [`Bug::may_miss`] does not allow
/// it to miss, against the clean model's own reference, which passes at a distance of 0.
#[test]
fn planted_bugs_fail_the_gate_on_the_cpu() {
    let runs = &[("gpu", Float)];
    demonstrate(&SYNTHETIC, ForcedOn::CpuReference, runs, DENSE_BUGS);
    demonstrate(&MOE, ForcedOn::CpuReference, runs, MOE_BUGS);
}

/// A Q4_K_M dense model with an Int8 and a fine Float row, on the GPU: the shipped int8 kernels
/// and the int8-free ones, every dense bug and the nibble map.
fn demonstrate_quant_on_the_gpu(t: &Target) {
    let mut bugs = DENSE_BUGS.to_vec();
    bugs.push(Bug::NibbleMap);
    demonstrate(
        t,
        ForcedOn::Vulkan,
        &[("gpu", Int8), ("gpu-float", Float)],
        &bugs,
    );
}

/// Qwen3-0.6B Q4_K_M, the shipped int8 kernels and the int8-free ones.
#[test]
#[ignore = "needs Qwen3-0.6B Q4_K_M and a Vulkan GPU"]
fn gpu_planted_qwen3() {
    demonstrate_quant_on_the_gpu(&QWEN3);
}

/// Llama-3.2-1B-Instruct Q4_K_M, the same: the llama architecture's NORM rope.
#[test]
#[ignore = "needs Llama-3.2-1B-Instruct Q4_K_M and a Vulkan GPU"]
fn gpu_planted_llama32() {
    demonstrate_quant_on_the_gpu(&LLAMA32);
}

/// The planted bugs' own size on gemma-3-1b: each planted copy on the CPU reference against the
/// clean copy's CPU reference, where the clean distance is exactly 0, held to the model's fine
/// row. No GPU's noise is in these distances, so they are the bug side of that row's gap.
#[test]
#[ignore = "needs gemma-3-1b-it Q4_K_M"]
fn planted_gemma3_bugs_fail_the_fine_row_on_the_cpu() {
    let mut bugs = DENSE_BUGS.to_vec();
    bugs.push(Bug::NibbleMap);
    demonstrate(
        &GEMMA3,
        ForcedOn::CpuReference,
        &[("gpu", FloatNoCoopmat)],
        &bugs,
    );
}

/// gemma-3-1b Q4_K_M in each class its rows are scored in: the shipped int8 kernels, the
/// int8-free ones, and the int8-free ones with the cooperative-matrix tier off.
#[test]
#[ignore = "needs gemma-3-1b-it Q4_K_M and a Vulkan GPU"]
fn gpu_planted_gemma3() {
    let mut bugs = DENSE_BUGS.to_vec();
    bugs.push(Bug::NibbleMap);
    demonstrate(
        &GEMMA3,
        ForcedOn::Vulkan,
        &[
            ("gpu", Int8),
            ("gpu-float", Float),
            ("gpu-float-nocoopmat", FloatNoCoopmat),
        ],
        &bugs,
    );
}

/// ERNIE-4.5-0.3B F16, a float-weight model (no nibbles to misread).
#[test]
#[ignore = "needs ERNIE-4.5-0.3B F16 and a Vulkan GPU"]
fn gpu_planted_ernie_f16() {
    demonstrate(&ERNIE_F16, ForcedOn::Vulkan, &[("gpu", Float)], DENSE_BUGS);
}

/// The routed-expert bugs on the synthetic ERNIE-4.5 MoE, against its own row: the router bias
/// B174 found ignored, which the routing comparison must catch (the run is forced along the
/// reference's selections, so the bug moves no logit), and two bugs in the routed expert banks,
/// which only the rows can.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_planted_router_bias() {
    demonstrate(&MOE, ForcedOn::Vulkan, &[("gpu", Float)], MOE_BUGS);
}

/// What the deep case is for (`docs/testing/gpu-tolerance.md`, "At depth"): Qwen3-0.6B with its full
/// attention narrowed to [`DEEP_WINDOW`] keys ([`Bug::FullAttentionWindow`]) passes the gate on
/// its short prompts, which fit inside the window, and fails its deep rows, whose tail attends
/// past it. The clean model passes both first, so the failure is the bug's.
#[test]
#[ignore = "deep: needs Qwen3-0.6B Q4_K_M and a Vulkan GPU"]
fn gpu_deep_tolerance_planted_window_qwen3() {
    let t = &QWEN3;
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the deep planted window", forced::DEEP_GATE_TIMEOUT);
    let Some(mut clean) = unscored.open(t.key) else {
        return;
    };
    let mut test = open_planted(t, Bug::FullAttentionWindow);
    let runs = &[("gpu-float", Float)];
    let on = ForcedOn::Vulkan;
    let label = Bug::FullAttentionWindow.label();
    // Both references go through the reference cache, as `demonstrate`'s does.
    let short = {
        let reference_case = forced::reference_case(&clean);
        let reference = forced::reference_with_cache(&reference_case, forced::ref_cache());
        forced::evaluate_with(label, t.table, &reference, &test, on, runs, |_, _, _, _| {})
    };
    for case in [&mut clean, &mut test] {
        forced::make_deep(case, gate::DEEP_DEPTH);
    }
    let subject = format!("{} at depth {}", t.key, gate::DEEP_DEPTH);
    let Some(device) = unscored.placed(&subject, forced::deep_placement(&clean, 2)) else {
        unscored.record(
            t.key,
            None,
            "the short prompts are judged only beside the deep case",
        );
        return;
    };
    let reference_case = forced::reference_case(&clean);
    let reference = forced::reference_with_cache(&reference_case, forced::ref_cache());
    let control = forced::evaluate_with(
        "clean control",
        t.table,
        &reference,
        &clean,
        on,
        runs,
        |_, _, _, _| {},
    );
    let deep = forced::evaluate_with(label, t.table, &reference, &test, on, runs, |_, _, _, _| {});
    println!(
        "PLANTED model={} device={device} bug=FullAttentionWindow short={short:?}",
        t.key
    );
    println!(
        "PLANTED model={} device={device} bug=FullAttentionWindow deep={deep:?}",
        t.key
    );
    assert!(
        short.is_empty(),
        "the window of {DEEP_WINDOW} keys failed the short prompts, which fit inside it: {short:?}"
    );
    assert!(
        control.is_empty(),
        "the clean model fails its deep rows on {device}, so nothing is measured: {control:?}"
    );
    let refused = catches(&deep, "gpu-float").refused;
    assert!(
        refused.is_empty(),
        "the emulation refused the bugged deep run on {device}, so nothing compared it: \
         {refused:?}"
    );
    // A switched card's KL failures are the shadow gate's, named `kl_max` / `kl_mean`.
    assert!(
        deep.iter().any(|f| f.contains("KL") || f.contains("kl_m")),
        "the window of {DEEP_WINDOW} keys passed the deep rows on {device}: {deep:?}"
    );
}
