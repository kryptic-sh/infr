//! The mutation demonstrations (`docs/testing/gpu-tolerance/mutations.md`, "Mutations"; `--features mutations`):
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
//! asserted, so a tighter table later cannot break the test. An exact miss
//! (`Target::exact_misses`) is the exception: a run that catches it fails.
//!
//! The greedy check's demonstrations are in [`greedy`]: bugs in how a decode recording is
//! driven, which no teacher-forced run can show and that check must, and what its token rule sees
//! of the bugs here.

/// The greedy check's demonstrations.
mod greedy;
mod patch;
/// The shadow gate's demonstrations, with the order floor on and off.
mod shadow;

use super::forced::{self, Case, Reference, Scored};
use PathClass::{Float, FloatNoCoopmat, Int8};
use infr_llama::mutation::Planted;
use infr_llama::seam::{ForcedLogits, ForcedOn};
use infr_llama::tolerance::{PathClass, gate, tolerance};
use infr_testkit::gguf::{Fill, TempGguf};
use patch::Patch;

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
    AbsorbTransposed,
    ProjectTransposed,
    AbsorbHeadsSwapped,
    ProjectHeadsSwapped,
    ValueColumnsShifted,
    OneHeadAbsorbWrong,
    KeyColumnsShifted,
    OneHeadProjectWrong,
    OneHeadAbsorbScaled,
}

/// The window [`Bug::FullAttentionWindow`] narrows full attention to: a quarter of the deep case's
/// depth, so its tail attends past it, and far longer than any of the gate's own prompts, which it
/// leaves computing what they did.
const DEEP_WINDOW: usize = gate::DEEP_DEPTH / 4;

/// What [`Bug::RmsEpsScaled`] multiplies the RMSNorm epsilon by.
const EPS_FACTOR: f32 = 10.0;
/// What [`Bug::FfnDownScaled`], [`Bug::FfnDownBlockScaled`] and [`Bug::OneHeadAbsorbScaled`]
/// scale their weights by.
const BLOCK_SCALE: f32 = 1.01;

impl Bug {
    /// The bug's name in the doc's table.
    fn label(self) -> &'static str {
        match self {
            Self::RopeQueryAhead => "(a) rope query at position + 1",
            Self::MaskDropsLastKey => "(b) mask drops the last visible key",
            Self::RmsEpsScaled => "(c) RMSNorm epsilon x10",
            Self::FfnDownScaled => "(d) one layer's FFN output x1.01, through its last weight",
            Self::FfnDownBlockScaled => "(d1) one block of one ffn_down x1.01",
            Self::GateUpSwapped => "(e) gate and up swapped",
            Self::AttnResidualDropped => "(f) one layer's attention residual dropped",
            Self::RopePairing => "(g) rope pairs the wrong elements",
            Self::NibbleMap => "(h) Q4_K nibbles swapped in one ffn_down",
            Self::RouterIgnoresBias => "(i) MoE router ignores its bias",
            Self::ReplayFeedsStaleToken => {
                "(j) a replayed decode step fed the token before its own"
            }
            Self::ReplayRewritesLastRow => {
                "(k) a replayed decode leaves the last V row it wrote negated"
            }
            Self::FullAttentionWindow => "(l) full attention narrowed to a window",
            Self::AbsorbTransposed => "(m) one layer's absorb matrix read transposed",
            Self::ProjectTransposed => "(n) one layer's project matrix read transposed",
            Self::AbsorbHeadsSwapped => "(o) two heads' absorb matrices swapped",
            Self::ProjectHeadsSwapped => "(p) two heads' project matrices swapped",
            Self::ValueColumnsShifted => "(q) the values read from shifted key columns",
            Self::OneHeadAbsorbWrong => "(r) one head's absorb matrix wrong in one layer",
            Self::KeyColumnsShifted => "(s) the latent keys read one column off",
            Self::OneHeadProjectWrong => "(t) one head's project matrix wrong in one layer",
            Self::OneHeadAbsorbScaled => "(u) one head's absorb matrix x1.01 in one layer",
        }
    }

    /// The graph bug this plants, if it is one.
    fn planted(self, t: &Target) -> Option<Planted> {
        match self {
            Self::RopeQueryAhead => Some(Planted::RopeQueryAhead),
            Self::MaskDropsLastKey => Some(Planted::MaskDropsLastKey),
            Self::RmsEpsScaled => Some(Planted::RmsEpsScaled(EPS_FACTOR)),
            Self::AttnResidualDropped => Some(Planted::AttnResidualDropped {
                layer: t.resid_layer,
            }),
            Self::ReplayFeedsStaleToken => Some(Planted::ReplayFeedsStaleToken),
            Self::ReplayRewritesLastRow => Some(Planted::ReplayRewritesLastRow),
            Self::FullAttentionWindow => Some(Planted::FullAttentionWindow(DEEP_WINDOW)),
            _ => None,
        }
    }

    /// Whether the gate may miss this bug on `t` in `class`, on every device: the misses
    /// `docs/testing/gpu-tolerance.md` records, but for the exact ones
    /// ([`Target::exact_misses`], which [`Bug::fault`] reads first). Such a run is measured and
    /// printed, never required to pass or to fail. A row that only catches gross bugs (every
    /// Int8 row, and the rows a target lists in [`Target::smoke`]) may miss the fine ones; a
    /// fine row only the single mis-scaled block and what [`Target::fine_misses`] lists.
    fn may_miss(self, t: &Target, class: PathClass) -> bool {
        if class == Int8 || t.smoke.contains(&class) {
            matches!(
                self,
                Self::RmsEpsScaled | Self::FfnDownScaled | Self::FfnDownBlockScaled
            )
        } else {
            self == Self::FfnDownBlockScaled || t.fine_misses.contains(&self)
        }
    }

    /// What a run of this bug on `t` in `class` that the gate `caught`, or not, breaks of the
    /// record, if anything.
    fn fault(self, t: &Target, class: PathClass, caught: bool) -> Option<&'static str> {
        if t.exact_misses.contains(&(self, class)) {
            caught.then_some(
                "failed the gate, though its miss is on record: remove the stale entry from \
                 the target's exact_misses and from docs/testing/gpu-tolerance.md",
            )
        } else {
            (!caught && !self.may_miss(t, class)).then_some("passed the gate")
        }
    }
}

/// A model to plant bugs in and where they go.
struct Target {
    /// A `forced::MODELS` key, `synthetic-f32`, [`forced::SYNTHETIC_MOE`] or
    /// [`forced::SYNTHETIC_MLA`].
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
    /// The one prompt plant runs score, by its place among the case's, or `None` for all of
    /// them. For a model the others make too slow: the cost of the CPU's `Op::Mla` grows with
    /// rows times keys. Only for a model whose bugs all show at any length, so that one prompt is
    /// enough, and one with rows enough for the top-1 check. The model's gate test keeps every
    /// prompt.
    prompt: Option<usize>,
    /// The classes, besides Int8, whose row for this model the table labels a smoke check.
    smoke: &'static [PathClass],
    /// The two FFN projections [`Bug::GateUpSwapped`] swaps in every layer, by their names in
    /// the block.
    gate_up: (&'static str, &'static str),
    /// The bugs this model's fine rows are on record as missing on some device, besides the
    /// single mis-scaled block every row misses: a run may catch one or not.
    fine_misses: &'static [Bug],
    /// Each bug one of this model's rows is on record as missing, with that row's class: a run
    /// of that class that catches it fails, its entry being stale. It says nothing of the
    /// model's other rows.
    exact_misses: &'static [(Bug, PathClass)],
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
    prompt: None,
    smoke: &[],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
    exact_misses: &[],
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
    prompt: None,
    smoke: &[],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
    exact_misses: &[],
};

/// gemma-3-1b: the fused per-head norm and rope of Qwen3 (so the same pairing), and a Q4_K_M file
/// whose `ffn_down` tensors alternate between `Q4_K` and `Q6_K`; the layer named here holds a
/// `Q4_K` one, which [`Bug::NibbleMap`] needs. Its sandwich norms renormalize each sublayer's
/// output before the residual add, so a scale of the whole `ffn_down` never reaches the residual
/// stream (planted there it moved the run's worst KL only 1.3 times off the clean run's,
/// `docs/testing/gpu-tolerance/mutations.md`, "Mutations"); the post-FFN norm's gain is the weight whose scale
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
    prompt: None,
    smoke: &[Float],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
    exact_misses: &[],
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
    prompt: None,
    smoke: &[],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
    exact_misses: &[],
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
    prompt: None,
    smoke: &[],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
    exact_misses: &[],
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
    prompt: None,
    smoke: &[],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
    exact_misses: &[],
};

/// The synthetic routed-expert model, held to its own row: forced along the reference's expert
/// selections, with its own selections held to the row's routing near tie. Its weight bugs go
/// into the routed expert banks. A 1% scale of one layer's whole down bank is on record as
/// missed: the shared expert beside it is not scaled, and the run stays inside the row
/// (`docs/testing/gpu-tolerance/mutations.md`, "Mutations").
const MOE: Target = Target {
    key: forced::SYNTHETIC_MOE,
    table: forced::SYNTHETIC_MOE,
    ffn_layer: 1,
    ffn_last: "ffn_down_exps",
    resid_layer: 1,
    neox: false,
    synthetic: true,
    batched_prefill: false,
    prompt: None,
    smoke: &[],
    gate_up: ("ffn_gate_exps", "ffn_up_exps"),
    fine_misses: &[Bug::FfnDownScaled],
    exact_misses: &[],
};

/// The synthetic latent-attention model, held to its own row. Its matrix bugs go into
/// `ffn_layer`'s absorb (`attn_k_b`) and project (`attn_v_b`) banks.
const MLA: Target = Target {
    key: forced::SYNTHETIC_MLA,
    table: forced::SYNTHETIC_MLA,
    ffn_layer: 1,
    ffn_last: "ffn_down",
    resid_layer: 1,
    neox: false,
    synthetic: true,
    batched_prefill: true,
    // The medium one: the short one has too few rows for the top-1 check.
    prompt: Some(1),
    smoke: &[],
    gate_up: ("ffn_gate", "ffn_up"),
    fine_misses: &[],
    exact_misses: &[],
};

/// GLM-4.7-Flash, held to its own Float row, on the prompt of its own: of the case's prompts that
/// cost little, the one with the most positions for the top-1 check. The bugs go into a
/// routed-expert layer halfway up.
const GLM: Target = Target {
    key: "glm47-flash-q2k",
    table: "GLM-4.7-Flash-Q2_K.gguf",
    ffn_layer: 23,
    ffn_last: "ffn_down_exps",
    resid_layer: 23,
    neox: false,
    synthetic: false,
    batched_prefill: true,
    prompt: Some(gate::PROMPTS.len()),
    smoke: &[],
    gate_up: ("ffn_gate_exps", "ffn_up_exps"),
    fine_misses: &[],
    // One head's absorb matrix a little off in one layer of this many moves the logits far
    // less than a card with the cooperative matrix legitimately does on this prompt, so no
    // bound of the Float row that the card passes can catch it. The row without coopmat is
    // tighter and has no entry. `synthetic-mla`, small enough to show the bug, holds it
    // (`latent_attention_planted_bugs_fail_the_gate_on_the_cpu`).
    exact_misses: &[(Bug::OneHeadAbsorbScaled, Float)],
};

/// The synthetic models' files, written for the test that opens them.
fn synthetic_file(key: &str) -> TempGguf {
    match key {
        "synthetic-f32" => {
            TempGguf::write("planted-src", &forced::synthetic_llama(Fill::Rand(0.0)))
        }
        forced::SYNTHETIC_MOE => TempGguf::write("planted-src-moe", &forced::synthetic_moe()),
        forced::SYNTHETIC_MLA => TempGguf::write("planted-src-mla", &forced::synthetic_mla()),
        _ => panic!("{key} is not synthetic"),
    }
}

/// `case` with the prompts `t`'s plant runs score.
fn with_prompts_of(t: &Target, mut case: Case) -> Case {
    if let Some(pi) = t.prompt {
        case.prompts = vec![case.prompts.swap_remove(pi)];
        // Its indices name places among all the prompts.
        case.emulated_prompts = gate::EmulatedPrompts::All;
    }
    case
}

/// The clean model of `t`, or `None` (printed) when it is not downloaded.
fn open_clean(t: &Target) -> Option<Case> {
    let case = if t.synthetic {
        Some(forced::open_file(
            synthetic_file(t.key),
            true,
            t.batched_prefill,
        ))
    } else {
        forced::open_or_skip(t.key)
    };
    case.map(|c| with_prompts_of(t, c))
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
    let absorb = format!("blk.{}.attn_k_b.weight", t.ffn_layer);
    let project = format!("blk.{}.attn_v_b.weight", t.ffn_layer);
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
        Bug::AbsorbTransposed => p.transpose_heads(&absorb),
        Bug::ProjectTransposed => p.transpose_heads(&project),
        Bug::AbsorbHeadsSwapped => p.swap_first_heads(&absorb),
        Bug::ProjectHeadsSwapped => p.swap_first_heads(&project),
        // The values are the key row's first columns, so reading them shifted is a shift of the
        // input columns of the matrix that reads them.
        Bug::ValueColumnsShifted => p.rotate_input_blocks(&project),
        Bug::OneHeadAbsorbWrong => p.copy_head(&absorb, 0, 1),
        Bug::OneHeadProjectWrong => p.copy_head(&project, 0, 1),
        Bug::OneHeadAbsorbScaled => p.scale_head(&absorb, 1, BLOCK_SCALE),
        // A score against key column `c + 1` is one against column `c` with the absorbed query
        // shifted the same way.
        Bug::KeyColumnsShifted => p.rotate_output_rows(&absorb),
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
    let mut case = forced::open_file(file, t.synthetic, t.batched_prefill);
    if !t.synthetic {
        forced::hold_to_gate(t.key, &mut case);
    }
    with_prompts_of(t, case)
}

/// One run of one prompt: the digests of what it computed before its first decode row and from
/// it on ([`digests`]).
type Digests = std::collections::BTreeMap<(usize, String), (u64, u64)>;

/// What one evaluation measured: the gate's failures, each run's worst steady-phase KL and mean KL
/// over its bounds (infinite when a row could not be scored), and the rows' digests.
struct Outcome {
    failures: Vec<String>,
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
                    r.0 = infr_testkit::nan_max64(r.0, p.kl.worst.value / bound.kl_max);
                    r.1 = infr_testkit::nan_max64(r.1, p.kl.mean() / bound.kl_mean);
                }
            }
            None => *r = (f64::INFINITY, f64::INFINITY),
        }
    };
    let mut failures = forced::evaluate_with(label, table, reference, test, on, runs, &mut seen);
    forced::check_prefill(reference, label, &mut failures);
    Outcome {
        failures,
        ratios,
        digests,
    }
}

/// The failures of `run` that a scored row raised (a metric over its bound, or a row that could
/// not be scored): the ones naming a prompt, not the vacuous-top-1 count over the whole run.
fn metric_failures<'a>(o: &'a Outcome, run: &str) -> Vec<&'a str> {
    let prefix = format!("{run} prompt ");
    o.failures
        .iter()
        .filter(|f| f.starts_with(&prefix))
        .map(String::as_str)
        .collect()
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
        ForcedOn::CpuReference | ForcedOn::Cpu | ForcedOn::Metal => format!("{on:?}"),
    };
    let t0 = std::time::Instant::now();
    let reference = forced::reference(&clean);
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
            let caught = metric_failures(&o, run);
            let (kl, mean) = o.ratios[run];
            println!(
                "PLANTED model={} device={device} bug={:?} run={run} class={class:?} verdict={} \
                 kl_ratio={kl:.3} mean_ratio={mean:.3} first={}",
                t.key,
                bug,
                if caught.is_empty() {
                    "missed"
                } else {
                    "caught"
                },
                caught.first().copied().unwrap_or("-")
            );
            if !unchanged.is_empty() {
                wrong.push(format!(
                    "{} on {run}: decode rows identical to the clean run's on prompts \
                     {unchanged:?}: the bug did not reach decode",
                    bug.label()
                ));
            }
            if let Some(fault) = bug.fault(t, class, !caught.is_empty()) {
                wrong.push(format!(
                    "{} on {run} ({class:?}) {fault}: KL {kl:.3}x and mean KL {mean:.3}x its \
                     bound",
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

/// What the synthetic latent-attention model takes: each of its two matrices read wrongly, and
/// the attention core's mistakes.
const MLA_BUGS: &[Bug] = &[
    Bug::AbsorbTransposed,
    Bug::ProjectTransposed,
    Bug::AbsorbHeadsSwapped,
    Bug::ProjectHeadsSwapped,
    Bug::MaskDropsLastKey,
    Bug::ValueColumnsShifted,
    Bug::OneHeadAbsorbWrong,
    Bug::KeyColumnsShifted,
    Bug::OneHeadProjectWrong,
    Bug::OneHeadAbsorbScaled,
];

/// The latent attention's bugs on the synthetic model, on the CPU reference, against its own
/// row, on the medium prompt.
#[test]
fn latent_attention_planted_bugs_fail_the_gate_on_the_cpu() {
    demonstrate(&MLA, ForcedOn::CpuReference, &[("gpu", Float)], MLA_BUGS);
}

/// An exact miss is held both ways and in its own class alone, and a bug with no record has to
/// be caught.
#[test]
fn an_exact_miss_fails_once_the_gate_catches_it() {
    let listed = Bug::OneHeadAbsorbScaled;
    assert_eq!(listed.fault(&GLM, Float, false), None);
    let stale = listed.fault(&GLM, Float, true).expect("a stale entry");
    assert!(stale.contains("remove the stale entry"), "{stale}");
    assert_eq!(
        Bug::OneHeadAbsorbWrong.fault(&GLM, Float, false),
        Some("passed the gate")
    );
    assert_eq!(
        listed.fault(&GLM, FloatNoCoopmat, false),
        Some("passed the gate")
    );
    assert_eq!(listed.fault(&GLM, FloatNoCoopmat, true), None);
}

/// The same bugs in one of GLM-4.7-Flash's layers, held to its Float row on the CPU reference.
/// Each bug costs a copy of the model file and a CPU forward.
#[test]
#[ignore = "needs GLM-4.7-Flash Q2_K and disk room for a copy of it"]
fn latent_attention_planted_bugs_fail_glm47_flashs_float_row_on_the_cpu() {
    demonstrate(&GLM, ForcedOn::CpuReference, &[("gpu", Float)], MLA_BUGS);
}

/// The hooks are wired, on the CPU reference (no GPU or model needed): every planted bug changes
/// the synthetic model's output, and the gate catches every one [`Bug::may_miss`] does not allow
/// it to miss, against the clean model's own reference, which passes at a distance of 0.
#[test]
fn planted_bugs_fail_the_gate_on_the_cpu() {
    let runs = &[("gpu", Float)];
    demonstrate(&SYNTHETIC, ForcedOn::CpuReference, runs, DENSE_BUGS);
    demonstrate(&MOE, ForcedOn::CpuReference, runs, MOE_BUGS);
}

/// Shifting `AttnMask::Canvas` (`Planted::CanvasMaskShifted`) touches only the canvas denoise
/// path: prefill and frontier decode stay bit-for-bit identical to the clean model, while the
/// canvas denoise phase diverges and fails the computed-bounds (`GateMode::Emulated`) gate.
#[test]
fn planted_canvas_mask_shift_fails_diffusion_gemma_gate_on_the_cpu() {
    use infr_core::precision::{
        Acc, Act, DispatchTag, OpRole, Part, Phase, Precision, PrecisionReport, Round, Weight,
    };
    use infr_cpu::emulation::{ActEmu, Emulation, LinearEmu};
    use infr_llama::tolerance::gate::{Comparison, GateMode};

    let mut clean = forced::open_case(forced::SYNTHETIC_DIFFUSION_GEMMA).expect("clean dg");
    clean.prompts = vec![clean.prompts.swap_remove(1)];
    let mut planted = forced::open_case(forced::SYNTHETIC_DIFFUSION_GEMMA).expect("planted dg");
    planted.prompts = vec![planted.prompts.swap_remove(1)];
    planted.model.plant(Planted::CanvasMaskShifted);

    let reference = forced::reference(&clean);
    let tag = |phase: Phase| DispatchTag {
        phase,
        role: OpRole::Linear,
        op: "Linear",
        graph: 1,
        index: 0,
        part: Part::Whole,
        prec: Some(Precision::Linear {
            act: Act::F32,
            weight: Weight::Widened,
            acc: Acc::F32,
        }),
        rounds: None,
        kv: None,
        kernel: "native_gemm_fma",
        router_row: false,
        order: None,
    };
    let report = PrecisionReport::from_tags(
        &[tag(Phase::Prefill), tag(Phase::Decode), tag(Phase::Denoise)],
        &[],
        &[],
    );
    let emu = || {
        Ok(Emulation::uniform(
            LinearEmu {
                act: ActEmu::None,
                weight: Round::None,
                min: infr_core::precision::MinSum::None,
            },
            Round::None,
        ))
    };
    let runs = [("gpu-float", Float)];

    let eval_clean = gate::evaluate_with_emulation(
        &Comparison {
            key: forced::SYNTHETIC_DIFFUSION_GEMMA,
            table: forced::SYNTHETIC_DIFFUSION_GEMMA,
            reference: &reference,
            test: &clean,
            on: ForcedOn::CpuReference,
            emulated: true,
            gate_mode: GateMode::Emulated,
        },
        &runs,
        |_, _, _, _| {},
        |_, _, g| g.precision = Some(report.clone()),
        |_| emu(),
        &mut |_| {},
    )
    .expect("clean dg evaluation");
    assert!(
        eval_clean.failures.is_empty(),
        "clean control failed: {:?}",
        eval_clean.failures
    );

    let mut planted_logits: Option<ForcedLogits> = None;
    let eval_planted = gate::evaluate_with_emulation(
        &Comparison {
            key: forced::SYNTHETIC_DIFFUSION_GEMMA,
            table: forced::SYNTHETIC_DIFFUSION_GEMMA,
            reference: &reference,
            test: &planted,
            on: ForcedOn::CpuReference,
            emulated: true,
            gate_mode: GateMode::Emulated,
        },
        &runs,
        |_, _, g, _| planted_logits = Some(g.clone()),
        |_, _, g| g.precision = Some(report.clone()),
        |_| emu(),
        &mut |_| {},
    )
    .expect("planted dg evaluation");

    let got = planted_logits.expect("captured planted run");
    let r = &reference.runs[0];
    let non_denoise_len = (r.positions.len() - r.denoise_rows) * r.vocab;
    assert_eq!(
        got.logits[..non_denoise_len]
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        r.logits[..non_denoise_len]
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        "CanvasMaskShifted must not alter prefill or frontier decode"
    );
    assert_ne!(
        got.denoise_logits().expect("denoise logits"),
        r.denoise_logits().expect("ref denoise logits"),
        "CanvasMaskShifted did not change canvas denoise logits"
    );
    assert!(
        eval_planted
            .bound_failures
            .iter()
            .any(|f| f.contains("denoise") && f.contains("kl_max")),
        "CanvasMaskShifted must fail the denoise bound: {:?}",
        eval_planted.bound_failures
    );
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
    if forced::step::left_to_the_run_step() {
        return;
    }
    demonstrate_quant_on_the_gpu(&QWEN3);
}

/// Llama-3.2-1B-Instruct Q4_K_M, the same: the llama architecture's NORM rope.
#[test]
#[ignore = "needs Llama-3.2-1B-Instruct Q4_K_M and a Vulkan GPU"]
fn gpu_planted_llama32() {
    if forced::step::left_to_the_run_step() {
        return;
    }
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
    if forced::step::left_to_the_run_step() {
        return;
    }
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
    if forced::step::left_to_the_run_step() {
        return;
    }
    demonstrate(&ERNIE_F16, ForcedOn::Vulkan, &[("gpu", Float)], DENSE_BUGS);
}

/// The routed-expert bugs on the synthetic ERNIE-4.5 MoE, against its own row: an ignored router
/// bias, which the loose comparison with the CPU missed and the routing comparison must catch (the
/// run is forced along the reference's selections, so the bug moves no logit), and two bugs in the
/// routed expert banks, which only the rows can.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_planted_router_bias() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    demonstrate(&MOE, ForcedOn::Vulkan, &[("gpu", Float)], MOE_BUGS);
}

/// What the deep case is for (`docs/testing/gpu-tolerance/yarn-and-depth.md`, "At depth"): Qwen3-0.6B with its full
/// attention narrowed to [`DEEP_WINDOW`] keys ([`Bug::FullAttentionWindow`]) passes the gate on
/// its short prompts, which fit inside the window, and fails its deep rows, whose tail attends
/// past it. The clean model passes both first, so the failure is the bug's.
#[test]
#[ignore = "deep: needs Qwen3-0.6B Q4_K_M and a Vulkan GPU"]
fn gpu_deep_tolerance_planted_window_qwen3() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    let t = &QWEN3;
    let _guard = forced::watchdog("the deep planted window", forced::DEEP_GATE_TIMEOUT);
    let Some(mut clean) = open_clean(t) else {
        return;
    };
    let mut test = open_planted(t, Bug::FullAttentionWindow);
    let runs = &[("gpu-float", Float)];
    let on = ForcedOn::Vulkan;
    let label = Bug::FullAttentionWindow.label();
    let reference = forced::reference(&clean);
    let short = forced::evaluate_with(label, t.table, &reference, &test, on, runs, |_, _, _, _| {});
    drop(reference);
    for case in [&mut clean, &mut test] {
        forced::make_deep(case, gate::DEEP_DEPTH);
    }
    let Some(device) = forced::deep_device_for(t.key, &clean, 2) else {
        return;
    };
    let reference = forced::reference(&clean);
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
    assert!(
        deep.iter().any(|f| f.contains("KL")),
        "the window of {DEEP_WINDOW} keys passed the deep rows on {device}: {deep:?}"
    );
}
