//! The greedy check: the production greedy decode on Vulkan, which no teacher-forced run
//! exercises, held to the per-token path those runs score, and its tokens to the CPU reference.
//!
//! A teacher-forced run builds, records and executes a fresh decode plan for every step, so it
//! never replays one recording at advancing positions and never chains several steps into one
//! submit (`docs/testing/gpu-tolerance.md`). Here the same prompt is generated greedily on one device and
//! configuration by the production call (chained where its backend allows), by the same call with
//! the chain off (one replay of a single recording per token), and by the teacher-forced driver
//! left to its own argmax. They must stop at the same step, choose the same tokens and leave the
//! same KV behind, bit for bit: one more per-token step after each generation, which attends over
//! every row it wrote, must give the same logits. That comparison is between runs of one device
//! and needs no tolerance. The tokens are then held to the CPU reference fed the same tokens, by
//! the table's top-1 rule ([`TokenScore`]).
//!
//! Like [`super::gate`], this is the one check the tests and `infr tune check` both run, and it
//! prints nothing itself: measured values go to the caller's [`Log`], and what it could not
//! compare on the device or model comes back in [`GreedyOutcome::not_exercised`].

use super::gate::{argmax, entry, gpu_config, Case, Event, GpuConfig, Log, Reference};
use super::oracle::{Pick, Query};
use super::{Check, PathClass, TokenScore, MIN_TOP1_SCORED};
use crate::seam::{ForcedLogits, ForcedOn, GreedyTail, PrefillHead};
use anyhow::{Context, Result};
use infr_core::precision::PrecisionReport;

/// The configurations of a gate's runs the greedy check drives as well: one per set of decode
/// kernels a recording can hold (the shipped ones, the int8-free ones, and the q8 KV cache's).
/// The others differ from these in the prefill chunk height or the cooperative-matrix prefill
/// tier, which the teacher-forced runs score, or take the static decode, which records nothing.
pub const GREEDY_CONFIGS: &[&str] = &["gpu", "gpu-float", "gpu-kv-q8-float"];

/// Tokens each generation is asked for. One more than a whole number of chained submits at the
/// shipped `spec.decode_chain`, so that where the backend allows that chain the call ends with a
/// single replayed step after its last chain: the hand-off from a chain to one replay inside a
/// call, which a multiple of the chain length never reaches ([`greedy`] fails a length that
/// leaves no such step). It is not the forced runs' `N_DECODE`, which the table's rows were
/// measured at and which this leaves alone.
pub const GREEDY_STEPS: usize = 33;

/// The user message of the chat prompt every real model also generates from, rendered through
/// its own chat template ([`chat_prompt`]).
const CHAT_MESSAGE: &str = "The capital of France is";

/// `CHAT_MESSAGE` rendered through `model`'s chat template and tokenized: a prompt whose
/// special tokens (the template's role and turn markers) go through the device's embedding
/// gather, which the plain-text prompts of the forced runs never feed.
pub fn chat_prompt(model: &crate::SeamModel) -> Result<Vec<u32>> {
    let rendered = model.render_chat(CHAT_MESSAGE).context("render chat")?;
    model.encode(&rendered).context("encode")
}

/// The most steps the runner puts in one chained submit, whatever `spec.decode_chain` asks.
const CHAIN_MAX_STEPS: usize = 64;

/// How many of a generation's first `kept` tokens come from chained submits when it is asked for
/// `asked` at a chain of `chain` steps: the runner chains every submit of two steps or more and
/// takes a lone last step on its own.
fn chained_of(asked: usize, chain: usize, kept: usize) -> usize {
    let mut left = asked;
    while left > 0 {
        let n = chain.min(CHAIN_MAX_STEPS).min(left);
        if n < 2 {
            break;
        }
        left -= n;
    }
    kept.min(asked - left)
}

/// A chain bound as a report shows it: `usize::MAX` is a backend that bounds nothing.
fn chain_bound(n: usize) -> String {
    if n == usize::MAX {
        "an unbounded chain".to_string()
    } else {
        format!("a chain of {n}")
    }
}

/// What a production generation's chained count says of its path.
#[derive(Debug, PartialEq)]
enum ChainVerdict {
    /// The generation chained exactly as its length, the chain and its backend's bound imply.
    Ok,
    /// The generation's backend allowed no chain, so none was compared; described.
    NotExercised(String),
    /// What does not hold, described.
    Fail(Vec<String>),
}

/// Judge `t`, a production generation asked for `asked` tokens at `spec.decode_chain = chain`
/// whose first `kept` the per-token path also generates, by how many it took from chained
/// submits, for a model that chains when `model_chains` ([`Case::chains`]). Whether the run could
/// chain is [`GreedyTail::chain_allowed`], the bound the run's own backend set, not a fresh
/// backend's: a backend tightens it as it measures its forwards.
fn chain_verdict(
    t: &GreedyTail,
    model_chains: bool,
    asked: usize,
    chain: usize,
    kept: usize,
) -> ChainVerdict {
    let (chained, sampled) = (t.chained, t.ids.len());
    if !model_chains {
        return if chained == 0 {
            ChainVerdict::Ok
        } else {
            ChainVerdict::Fail(vec![format!(
                "the production generation took {chained} of its {sampled} tokens from \
                 chained submits, where the case's model is marked as one that does not chain"
            )])
        };
    }
    let Some(allowed) = t.chain_allowed else {
        return ChainVerdict::Fail(vec![format!(
            "the production generation never reached a chained submit at spec.decode_chain = \
             {chain}, though the case's model chains"
        )]);
    };
    if allowed < 2 {
        let before = if chained == 0 {
            String::new()
        } else {
            format!(
                "; {chained} of its {sampled} tokens came from chained submits before the bound \
                 tightened"
            )
        };
        return ChainVerdict::NotExercised(format!(
            "the run's backend allowed {} (the submit splitter's cap is {} after measuring), \
             so its production greedy decode is one replay per token and no chained run is \
             compared{before}",
            chain_bound(allowed),
            t.submit_cap
        ));
    }
    let mut failures = Vec::new();
    let step = chain.min(allowed);
    let implied = chained_of(asked, step, kept);
    if chained != implied {
        failures.push(format!(
            "the production generation took {chained} of its {sampled} tokens from chained \
             submits, where a chain of {step} over {asked} steps implies {implied} of {kept} \
             (spec.decode_chain = {chain}; the run's backend allowed {})",
            chain_bound(allowed)
        ));
    }
    if kept == asked && (implied == 0 || implied == kept) {
        failures.push(format!(
            "a chain of {step} over {asked} steps leaves {implied} chained and {} single steps, so \
             the hand-off from a chain to one replay is not exercised",
            kept - implied
        ));
    }
    if failures.is_empty() {
        ChainVerdict::Ok
    } else {
        ChainVerdict::Fail(failures)
    }
}

/// What does not hold of a generation run with the chain off, which took `chained` tokens from
/// chained submits and whose runner reported the bound `allowed` where it clamped a chain: it
/// must never have reached one.
fn chain_off_failures(chained: usize, allowed: Option<usize>) -> Vec<String> {
    let mut failures = Vec::new();
    if chained != 0 {
        failures.push(format!(
            "with the chain off, {chained} tokens still came from chained submits"
        ));
    }
    if let Some(a) = allowed {
        failures.push(format!(
            "with the chain off, the runner still reached a chained submit (its backend allowed \
             {})",
            chain_bound(a)
        ));
    }
    failures
}

/// Judge the `ignore_eos` retry of a generation that resumed from the prefill boundary: the
/// chained arm (`run_chain.is_none()`) is held to [`chain_verdict`] (respecting `!model_chains`
/// and `chain_allowed < 2`), and the chain-off arm (`run_chain.is_some()`) must reach no chain.
fn boundary_resume_chain_verdict(
    full: &GreedyTail,
    run_chain: Option<usize>,
    model_chains: bool,
    asked: usize,
    chain: usize,
) -> ChainVerdict {
    if run_chain.is_none() {
        chain_verdict(full, model_chains, asked, chain, asked)
    } else {
        let fs = chain_off_failures(full.chained, full.chain_allowed);
        if fs.is_empty() {
            ChainVerdict::Ok
        } else {
            ChainVerdict::Fail(fs)
        }
    }
}

/// Where two logit rows first differ in their bits, and at how many indices.
fn bit_diff(a: &[f32], b: &[f32]) -> Option<(usize, usize)> {
    assert_eq!(a.len(), b.len(), "rows of different vocabularies");
    let differs = |i: &usize| a[*i].to_bits() != b[*i].to_bits();
    let first = (0..a.len()).find(differs)?;
    Some((first, (0..a.len()).filter(differs).count()))
}

/// What the greedy check measured of one configuration: the production tokens held to the
/// reference by the top-1 rule, over every prompt. `tokens` is `None` for a routed-expert model,
/// whose tokens are not held to the reference's.
#[derive(Clone, Debug)]
pub struct GreedyRun {
    pub name: String,
    pub class: PathClass,
    pub tokens: Option<TokenScore>,
    /// What the production generations (chained and one replay per token) computed in, over
    /// every prompt: `docs/testing/gpu-tolerance.md`, "The precision report".
    pub precision: PrecisionReport,
}

impl GreedyRun {
    /// The limits the configuration's greedy tokens were held to, each with what was measured:
    /// no counted token may differ from the reference's, and at least [`MIN_TOP1_SCORED`] steps
    /// must be counted. Empty for a routed-expert model. The bit-for-bit comparisons with the
    /// per-token path have no line: one that fails is in [`GreedyOutcome::failures`].
    pub fn checks(&self) -> Vec<Check> {
        let Some(t) = &self.tokens else {
            return Vec::new();
        };
        vec![
            Check::at_most("token_misses", t.misses.len() as f64, 0.0),
            Check::at_least("token_scored", t.scored as f64, MIN_TOP1_SCORED as f64),
        ]
    }
}

/// What [`greedy`] found: per configuration it drove what the token rule measured, and
/// everything that failed, described. The check passes when `failures` is empty.
#[derive(Clone, Debug, Default)]
pub struct GreedyOutcome {
    pub runs: Vec<GreedyRun>,
    /// Everything that failed, the token rule's [`GreedyOutcome::bound_failures`] included.
    pub failures: Vec<String>,
    /// The part of `failures` that is a chosen token the reference's own rows put out of the
    /// near-tie margin. The rest is the check's consistency and its vacuity guards.
    pub bound_failures: Vec<String>,
    /// What the check could not compare on this device or model, described (a run whose backend
    /// allowed no chain, a routed-expert model's tokens): a pass says nothing about these.
    pub not_exercised: Vec<String>,
}

/// Run the greedy check on every prompt of `test`, its chat prompt included, in each of `runs`
/// that [`GREEDY_CONFIGS`] names, and return what failed, described. `reference` is the clean
/// model's (the two cases differ only where `test` carries a planted bug) and `table` its
/// tolerance row's name. No run among [`GREEDY_CONFIGS`] is itself a failure.
///
/// Per prompt and configuration:
/// - The teacher-forced driver, left to its own argmax for one step more than [`GREEDY_STEPS`],
///   says where a generation must stop: at its first end token, or at the length asked for. Each
///   generation must have sampled exactly that many tokens and report a natural stop exactly when
///   the driver's last of them is an end token, so one cut short, and one that ran past its end
///   token, both fail.
/// - Each generation ran the path it stands for: one decode recording; with the chain off no
///   chained token and no chain reached; for a model [`Case::chains`] marks as chaining, where the
///   production generation's own backend allowed a chain of two or more
///   ([`GreedyTail::chain_allowed`]), exactly the tokens the length and the chain imply
///   (`chained_of`), and a full-length generation must hold chained tokens and at least one that
///   is not. Where that backend allowed less, no chain is compared, and the check says so in
///   [`GreedyOutcome::not_exercised`].
/// - Each generation's tokens are the driver's, and its tail row is the driver's row at that
///   position bit for bit. Where the step after it resumed a recurrent model from the prefill
///   boundary ([`GreedyTail::resumed_at_boundary`]), its row reads no state the generation left,
///   so the same generation runs again with end tokens ignored; that run must make one decode
///   recording, satisfy the same chain rule where it stands for the chained path (respecting
///   `!Case::chains` and a backend that allows no chain), and sample the driver's tokens for the
///   whole length, and its tail row is held to the driver's row at the end.
///
/// Over a configuration, the production tokens are then held to the CPU reference fed the same
/// tokens, at the row's steady near-tie margin, with at least [`MIN_TOP1_SCORED`] steps above it.
/// A routed-expert model's tokens are not: left to its own routers a run legitimately parts from
/// the reference at a router near tie (`docs/testing/gpu-tolerance.md`), which the token rule cannot tell
/// from a wrong token.
///
/// The device and the chain length are those of the engine configuration `test`'s model was
/// loaded with. An error is a run that could not be made, a run naming no configuration, or a
/// class the table has no row of for the model; never a failed check.
///
/// # Panics
///
/// If a run hands back fewer tokens or logit rows than it was asked for, or rows of another
/// vocabulary size than the model's: what `SeamModel::forced_logits` and
/// `SeamModel::greedy_tail_vulkan` guarantee of their results.
pub fn greedy(
    key: &str,
    table: &str,
    reference: &Reference,
    test: &Case,
    runs: &[(&str, PathClass)],
    log: Log,
) -> Result<GreedyOutcome> {
    let mut checker = Checker {
        key,
        table,
        reference,
        test,
        chain: test.model.engine_config().spec.decode_chain,
        log,
        failures: Vec::new(),
        bound_failures: Vec::new(),
        not_exercised: Vec::new(),
        along: Vec::new(),
    };
    let prompts = prompts_of(test);
    let mut outcomes = Vec::new();
    let mut ran = 0;
    for &(name, class) in runs.iter().filter(|r| GREEDY_CONFIGS.contains(&r.0)) {
        ran += 1;
        outcomes.push(checker.check_config(name, class, &prompts)?);
    }
    let Checker {
        mut failures,
        bound_failures,
        not_exercised,
        ..
    } = checker;
    if ran == 0 {
        failures.push(format!(
            "greedy: none of the case's runs is one of {GREEDY_CONFIGS:?}, so the chained and \
             the replayed decode were not compared"
        ));
    }
    Ok(GreedyOutcome {
        runs: outcomes,
        failures,
        bound_failures,
        not_exercised,
    })
}

/// The prompts the check generates from, each with its label: the numbered prompts of `test`,
/// then its chat prompt where it has one.
fn prompts_of(test: &Case) -> Vec<(String, &Vec<u32>)> {
    test.prompts
        .iter()
        .enumerate()
        .map(|(pi, ids)| (format!("prompt {pi}"), ids))
        .chain(
            test.chat_prompt
                .iter()
                .map(|ids| ("chat prompt".into(), ids)),
        )
        .collect()
}

/// What a reference run along a token sequence is kept under: the prompt, the reference's KV
/// format and the tokens.
type Along = (usize, Option<(&'static str, &'static str)>, Vec<u32>);

/// What the steps of one greedy check read and write.
struct Checker<'a> {
    key: &'a str,
    table: &'a str,
    reference: &'a Reference<'a>,
    test: &'a Case,
    /// `spec.decode_chain` of the engine configuration the model under test was loaded with.
    chain: usize,
    log: Log<'a>,
    failures: Vec<String>,
    bound_failures: Vec<String>,
    not_exercised: Vec<String>,
    /// The reference's rows along a token sequence, kept for the configurations that chose the
    /// same one.
    along: Vec<(Along, ForcedLogits)>,
}

/// One configuration the check drives, and what it accumulates over the prompts.
struct ConfigRun<'a> {
    name: &'a str,
    gpu: &'static GpuConfig,
    /// The row's steady near-tie margin.
    near: f64,
    tokens: TokenScore,
    precision: PrecisionReport,
    /// Whether any prompt so far was routed to experts.
    routed: bool,
}

/// One prompt of one configuration.
struct PromptRun<'a> {
    pi: usize,
    label: &'a str,
    ids: &'a [u32],
    /// What the failures and errors of this prompt and configuration are headed with.
    at: String,
}

/// The runs of one prompt: the two production generations and the teacher-forced driver.
struct Generations {
    replayed: GreedyTail,
    chained: GreedyTail,
    stepped: ForcedLogits,
}

/// What the teacher-forced driver says of a prompt's generations.
struct TokenPath<'a> {
    /// The vocabulary size of the driver's rows.
    v: usize,
    decode_rows: &'a [f32],
    /// The driver's tokens over the whole length a generation is asked for.
    own_full: &'a [u32],
    /// The tokens a generation must sample.
    own: &'a [u32],
    /// The step of the first end token, where there is one.
    end: Option<usize>,
}

impl Checker<'_> {
    /// Drive one configuration over every prompt and return what is reported of it.
    fn check_config(
        &mut self,
        name: &str,
        class: PathClass,
        prompts: &[(String, &Vec<u32>)],
    ) -> Result<GreedyRun> {
        let gpu = gpu_config(name)?;
        let near = entry(self.reference.case.rows(), self.table, class)?
            .steady
            .near_tie;
        let mut config = ConfigRun {
            name,
            gpu,
            near,
            tokens: TokenScore::new(near),
            precision: PrecisionReport::default(),
            routed: false,
        };
        for (pi, (label, ids)) in prompts.iter().enumerate() {
            let prompt = PromptRun {
                pi,
                label,
                ids,
                at: format!("{name} {label} greedy"),
            };
            self.check_prompt(&mut config, &prompt)?;
        }
        let ConfigRun {
            tokens,
            precision,
            routed,
            ..
        } = config;
        let key = self.key;
        if routed {
            self.not_exercised.push(format!(
                "{key} {name}: a routed-expert model; its greedy tokens are not held to the \
                 reference's"
            ));
            return Ok(GreedyRun {
                name: name.to_string(),
                class,
                tokens: None,
                precision,
            });
        }
        (self.log)(Event::Values(&format!(
            "{key} {name} ({class:?}), greedy:\n{}\nprecision:\n{precision}",
            tokens.report()
        )));
        if tokens.scored < MIN_TOP1_SCORED {
            self.failures.push(format!(
                "{name} greedy: only {} of {} steps clear the {near}-nat near-tie margin (at \
                 least {MIN_TOP1_SCORED} needed, or the token check is vacuous)",
                tokens.scored,
                tokens.scored + tokens.near_ties
            ));
        }
        Ok(GreedyRun {
            name: name.to_string(),
            class,
            tokens: Some(tokens),
            precision,
        })
    }

    /// Generate from one prompt, hold the generations to the per-token path, and, unless the
    /// configuration is routed, their tokens to the reference.
    fn check_prompt(&mut self, config: &mut ConfigRun, prompt: &PromptRun) -> Result<()> {
        let runs = self.generate(config, prompt)?;
        config.routed |= runs.stepped.routing.is_some();
        let path = self.token_path(&runs.stepped, prompt.ids.len());

        self.check_chains(config.name, prompt, &runs, path.own.len());
        for (what, run_chain, t) in [
            ("chained", None, &runs.chained),
            ("replayed", Some(1), &runs.replayed),
        ] {
            self.hold_generation(config, prompt, &path, what, run_chain, t)?;
        }
        self.log_generations(config.name, prompt, &runs, path.end);

        if config.routed {
            return Ok(());
        }
        // The production path's tokens against the reference forced along them.
        self.hold_to_reference(config, prompt, &path, &runs.chained.ids)
    }

    /// One production greedy generation from the prompt, at the chain `chain` where one is
    /// given and ignoring end tokens where `ignore_eos`; `what` names it in an error.
    fn tail(
        &self,
        config: &ConfigRun,
        prompt: &PromptRun,
        what: &str,
        chain: Option<usize>,
        ignore_eos: bool,
    ) -> Result<GreedyTail> {
        let &GpuConfig { edit, .. } = config.gpu;
        let at = &prompt.at;
        self.test
            .model
            .greedy_tail_vulkan(
                |c| {
                    edit(c);
                    if let Some(n) = chain {
                        c.spec.decode_chain = n;
                    }
                    c.sampling.ignore_eos |= ignore_eos;
                },
                prompt.ids,
                GREEDY_STEPS,
            )
            .with_context(|| format!("{at}, {what}"))
    }

    /// Make a prompt's runs, merging the two generations' precision into the configuration's
    /// before the driver runs.
    fn generate(&self, config: &mut ConfigRun, prompt: &PromptRun) -> Result<Generations> {
        let replayed = self.tail(config, prompt, "one replay per token", Some(1), false)?;
        let chained = self.tail(config, prompt, "chained", None, false)?;
        config.precision.merge(&replayed.precision);
        config.precision.merge(&chained.precision);
        // One step more than the generations sample, so the driver has a row at the position
        // of each generation's tail row.
        let &GpuConfig { edit, .. } = config.gpu;
        let at = &prompt.at;
        let stepped = self
            .test
            .model
            .forced_logits(
                ForcedOn::Vulkan,
                edit,
                prompt.ids,
                GREEDY_STEPS + 1,
                PrefillHead::Off,
                None,
                |_, row| argmax(row),
            )
            .with_context(|| format!("{at}, teacher-forced driver"))?;
        Ok(Generations {
            replayed,
            chained,
            stepped,
        })
    }

    /// Where the per-token path says a generation from a prompt of `plen` tokens stops.
    fn token_path<'s>(&self, stepped: &'s ForcedLogits, plen: usize) -> TokenPath<'s> {
        let cfg = self.test.model.config();
        let is_end = |id: u32| cfg.eos_ids.contains(&id) || id == cfg.eos;
        let v = stepped.vocab;
        let decode_rows = &stepped.logits[stepped.prefill_rows * v..];
        let own_full = &stepped.seq[plen..plen + GREEDY_STEPS];
        let end = own_full.iter().position(|&id| is_end(id));
        let want = end.map_or(GREEDY_STEPS, |s| s + 1);
        let own = &own_full[..want];
        TokenPath {
            v,
            decode_rows,
            own_full,
            own,
            end,
        }
    }

    /// Judge both generations by how many of their tokens came from chained submits.
    fn check_chains(&mut self, name: &str, prompt: &PromptRun, runs: &Generations, want: usize) {
        let Generations {
            replayed, chained, ..
        } = runs;
        let at = &prompt.at;
        for f in chain_off_failures(replayed.chained, replayed.chain_allowed) {
            self.failures.push(format!("{at}: {f}"));
        }
        match chain_verdict(chained, self.test.chains, GREEDY_STEPS, self.chain, want) {
            ChainVerdict::Ok => {}
            ChainVerdict::NotExercised(why) => self.note_not_exercised(name, &why),
            ChainVerdict::Fail(fs) => self
                .failures
                .extend(fs.into_iter().map(|f| format!("{at}: {f}"))),
        }
    }

    /// Record that a configuration allowed no chain, once for each configuration and reason.
    fn note_not_exercised(&mut self, name: &str, why: &str) {
        let key = self.key;
        let line = format!("{key} {name}: {why}");
        if !self.not_exercised.contains(&line) {
            self.not_exercised.push(line);
        }
    }

    /// Hold one generation, `t`, to the per-token path: its recordings, tokens, length and stop,
    /// then its tail row's bits. A wrong token, length or stop ends the comparison.
    fn hold_generation(
        &mut self,
        config: &mut ConfigRun,
        prompt: &PromptRun,
        path: &TokenPath,
        what: &str,
        run_chain: Option<usize>,
        t: &GreedyTail,
    ) -> Result<()> {
        let at = &prompt.at;
        let &TokenPath {
            v,
            decode_rows,
            own,
            end,
            ..
        } = path;
        let want = own.len();
        if t.recordings != 1 {
            self.failures.push(format!(
                "{at}: the {what} generation made {} decode recordings, not one replayed \
                 for every step",
                t.recordings
            ));
        }
        // A token that differs is reported as that, also where it moved the stop.
        let shared = t.ids.len().min(want);
        if let Some(s) = (0..shared).find(|&s| t.ids[s] != own[s]) {
            self.failures.push(format!(
                "{at}: the {what} generation chose token {} at step {s} where the \
                 per-token path chose {} (the two agree on the {s} steps before it)",
                t.ids[s], own[s]
            ));
            return Ok(());
        }
        if (t.ids.len(), t.natural_stop) != (want, end.is_some()) {
            self.failures.push(format!(
                "{at}: the {what} generation sampled {} tokens{}, where the per-token \
                 path {} after {want}",
                t.ids.len(),
                if t.natural_stop {
                    " and stopped on an end token"
                } else {
                    " and did not stop itself"
                },
                if end.is_some() {
                    "reaches its end token"
                } else {
                    "is still generating"
                },
            ));
            return Ok(());
        }
        // The step after a resume at the prefill boundary reads nothing this generation
        // left, so the same generation runs again with end tokens ignored: its whole
        // length, the driver's tokens, and a session the step after it reads.
        let full;
        let (t, at_step) = if t.resumed_at_boundary {
            let Some(rerun) = self.rerun_ignoring_end(config, prompt, path, what, run_chain)?
            else {
                return Ok(());
            };
            full = rerun;
            (&full, GREEDY_STEPS)
        } else {
            (t, want)
        };
        let driver = &decode_rows[at_step * v..(at_step + 1) * v];
        if let Some((first, n)) = bit_diff(&t.row, driver) {
            self.failures.push(format!(
                "{at}: after the {what} generation the next step's logits differ from \
                 the per-token path's at {n} of {v} tokens (first at token {first}): it \
                 left other KV behind"
            ));
        }
        Ok(())
    }

    /// Run a generation that resumed from the prefill boundary again with end tokens ignored,
    /// and judge it. Returns the run where its tail row is still to be compared, `None` where
    /// it has already failed.
    fn rerun_ignoring_end(
        &mut self,
        config: &mut ConfigRun,
        prompt: &PromptRun,
        path: &TokenPath,
        what: &str,
        run_chain: Option<usize>,
    ) -> Result<Option<GreedyTail>> {
        let at = &prompt.at;
        let &TokenPath { own_full, .. } = path;
        let full = self.tail(
            config,
            prompt,
            &format!("{what}, end tokens ignored"),
            run_chain,
            true,
        )?;
        config.precision.merge(&full.precision);
        let mut run_failures = Vec::new();
        if full.recordings != 1 {
            run_failures.push(format!(
                "{at}: the {what} generation with end tokens ignored made {} decode \
                 recordings, not one replayed for every step",
                full.recordings
            ));
        }
        match boundary_resume_chain_verdict(
            &full,
            run_chain,
            self.test.chains,
            GREEDY_STEPS,
            self.chain,
        ) {
            ChainVerdict::Ok => {}
            ChainVerdict::NotExercised(why) => self.note_not_exercised(config.name, &why),
            ChainVerdict::Fail(fs) => {
                run_failures.extend(
                    fs.into_iter()
                        .map(|f| format!("{at} ({what}, end tokens ignored): {f}")),
                );
            }
        }
        if !run_failures.is_empty() {
            self.failures.extend(run_failures);
            return Ok(None);
        }
        if full.ids != own_full || full.resumed_at_boundary {
            self.failures.push(format!(
                "{at}: the {what} generation with end tokens ignored sampled {:?} \
                 where the per-token path chose {own_full:?}{}",
                full.ids,
                if full.resumed_at_boundary {
                    ", and the step after it still resumed from the prefill boundary"
                } else {
                    ""
                },
            ));
            return Ok(None);
        }
        Ok(Some(full))
    }

    /// Log what one prompt's two generations did.
    fn log_generations(
        &mut self,
        name: &str,
        prompt: &PromptRun,
        runs: &Generations,
        end: Option<usize>,
    ) {
        let Generations {
            replayed, chained, ..
        } = runs;
        let key = self.key;
        let label = prompt.label;
        let plen = prompt.ids.len();
        let bound = chained
            .chain_allowed
            .map_or("the runner never reached a chain".to_string(), |a| {
                format!("the backend allowed {}", chain_bound(a))
            });
        (self.log)(Event::Values(&format!(
            "GREEDY {key} {name} {label} ({plen} tokens): chained {} of {} tokens ({bound}); \
             {} decode recording(s) for the per-token generation's {} tokens{}",
            chained.chained,
            chained.ids.len(),
            replayed.recordings,
            replayed.ids.len(),
            if end.is_some() {
                ", which end on an end token"
            } else {
                ""
            },
        )));
    }

    /// Hold the tokens the production path chose to the reference forced along them.
    fn hold_to_reference(
        &mut self,
        config: &mut ConfigRun,
        prompt: &PromptRun,
        path: &TokenPath,
        chosen: &[u32],
    ) -> Result<()> {
        let &GpuConfig {
            reference_kv: kv, ..
        } = config.gpu;
        let at = &prompt.at;
        let plen = prompt.ids.len();
        let &TokenPath { v, .. } = path;
        let m = chosen.len().min(GREEDY_STEPS);
        let seq = (prompt.pi, kv, chosen[..m].to_vec());
        let k = match self.along.iter().position(|(have, _)| *have == seq) {
            Some(k) => k,
            None => {
                let run = self
                    .reference
                    .oracle()
                    .run(&Query {
                        prompt: prompt.ids,
                        steps: m,
                        head: PrefillHead::Off,
                        pick: Pick::Along(&chosen[..m]),
                        route: None,
                        kv,
                    })
                    .with_context(|| format!("{at}, the reference along its tokens"))?;
                self.along.push((seq, run));
                self.along.len() - 1
            }
        };
        let run = &self.along[k].1;
        let rows = &run.logits[run.prefill_rows * v..];
        let mut one = TokenScore::new(config.near);
        for (s, &id) in chosen[..m].iter().enumerate() {
            if let Err(e) = one.add(plen - 1 + s, &rows[s * v..(s + 1) * v], id) {
                self.failures
                    .push(format!("{at}: position {}: {e}", plen - 1 + s));
            }
        }
        for viol in one.violations() {
            let f = format!("{at}: {viol}");
            self.bound_failures.push(f.clone());
            self.failures.push(f);
        }
        config.tokens.merge(&one);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        boundary_resume_chain_verdict, chain_off_failures, chain_verdict, ChainVerdict, GreedyTail,
        GREEDY_STEPS,
    };

    /// The shipped chain the verdicts below are judged at.
    const CHAIN: usize = 8;

    /// A generation of `n` tokens, `chained` of them from chained submits, whose backend reported
    /// the bound `allowed` at the clamp and the submit splitter cap `cap`.
    fn tail(n: usize, chained: usize, allowed: Option<usize>, cap: usize) -> GreedyTail {
        GreedyTail {
            ids: vec![0; n],
            chained,
            chain_allowed: allowed,
            submit_cap: cap,
            recordings: 1,
            natural_stop: false,
            row: Vec::new(),
            resumed_at_boundary: false,
            precision: Default::default(),
        }
    }

    /// `chain_verdict` for a model that chains, over a full-length generation of
    /// [`GREEDY_STEPS`] tokens at [`CHAIN`].
    fn full(allowed: Option<usize>, cap: usize, chained: usize) -> ChainVerdict {
        let t = tail(GREEDY_STEPS, chained, allowed, cap);
        chain_verdict(&t, true, GREEDY_STEPS, CHAIN, GREEDY_STEPS)
    }

    fn failures(v: ChainVerdict) -> Vec<String> {
        match v {
            ChainVerdict::Fail(fs) => fs,
            other => panic!("expected a failure, got {other:?}"),
        }
    }

    fn not_exercised(v: ChainVerdict) -> String {
        match v {
            ChainVerdict::NotExercised(why) => why,
            other => panic!("expected not exercised, got {other:?}"),
        }
    }

    #[test]
    fn an_unbounded_backend_must_chain_what_the_length_implies() {
        assert_eq!(full(Some(usize::MAX), 0, 32), ChainVerdict::Ok);
        let fs = failures(full(Some(usize::MAX), 0, 0));
        assert_eq!(fs.len(), 1, "{fs:?}");
        assert!(
            fs[0].contains("took 0 of its 33 tokens") && fs[0].contains("implies 32 of 33"),
            "{fs:?}"
        );
    }

    #[test]
    fn a_bounded_chain_of_two_or_more_is_still_held_to_its_count() {
        // A chain of 4 over 33 steps chains 32 and leaves the last step on its own.
        assert_eq!(full(Some(4), 0, 32), ChainVerdict::Ok);
        let fs = failures(full(Some(2), 0, 0));
        assert!(fs[0].contains("implies 32 of 33"), "{fs:?}");
    }

    #[test]
    fn a_backend_that_allows_no_chain_is_named_not_passed() {
        let why = not_exercised(full(Some(1), 20, 0));
        assert!(
            why.contains("allowed a chain of 1") && why.contains("cap is 20"),
            "{why}"
        );
        // Chained submits from before the bound tightened are reported, not judged.
        let why = not_exercised(full(Some(1), 20, 8));
        assert!(
            why.contains("8 of its 33 tokens came from chained"),
            "{why}"
        );
    }

    #[test]
    fn a_chaining_model_that_never_reached_the_chain_fails() {
        let fs = failures(full(None, 0, 0));
        assert!(fs[0].contains("never reached a chained submit"), "{fs:?}");
    }

    #[test]
    fn a_model_marked_as_not_chaining_must_chain_nothing() {
        let v = |chained| {
            let t = tail(GREEDY_STEPS, chained, None, 0);
            chain_verdict(&t, false, GREEDY_STEPS, CHAIN, GREEDY_STEPS)
        };
        assert_eq!(v(0), ChainVerdict::Ok);
        assert!(failures(v(3))[0].contains("does not chain"));
    }

    #[test]
    fn a_length_that_leaves_no_hand_off_fails() {
        let t = tail(32, 32, Some(usize::MAX), 0);
        let fs = failures(chain_verdict(&t, true, 32, CHAIN, 32));
        assert_eq!(fs.len(), 1, "{fs:?}");
        assert!(fs[0].contains("hand-off"), "{fs:?}");
    }

    #[test]
    fn a_generation_that_stops_itself_is_held_to_the_tokens_it_kept() {
        let t = tail(9, 9, Some(usize::MAX), 0);
        assert_eq!(
            chain_verdict(&t, true, GREEDY_STEPS, CHAIN, 9),
            ChainVerdict::Ok
        );
    }

    #[test]
    fn the_chain_off_must_reach_no_chain() {
        assert!(chain_off_failures(0, None).is_empty());
        assert!(chain_off_failures(2, None)[0].contains("2 tokens still came"));
        assert!(chain_off_failures(0, Some(1))[0].contains("still reached a chained submit"));
    }

    #[test]
    fn boundary_resume_verdict_respects_non_chaining_models_and_low_chain_bound() {
        // A model marked `!test.chains` produces 0 chained tokens on its ignore-EOS retry and must
        // pass rather than failing unconditionally on `full.chained == 0`.
        let non_chain = tail(GREEDY_STEPS, 0, None, 0);
        assert_eq!(
            boundary_resume_chain_verdict(&non_chain, None, false, GREEDY_STEPS, CHAIN),
            ChainVerdict::Ok
        );
        // A non-chaining model that somehow chained still fails.
        let unexpected_chain = tail(GREEDY_STEPS, 4, None, 0);
        assert!(failures(boundary_resume_chain_verdict(
            &unexpected_chain,
            None,
            false,
            GREEDY_STEPS,
            CHAIN
        ))[0]
            .contains("does not chain"));

        // A chaining model on a backend with `chain_allowed < 2` is NotExercised, not a failure.
        let low_bound = tail(GREEDY_STEPS, 0, Some(1), 20);
        let why = not_exercised(boundary_resume_chain_verdict(
            &low_bound,
            None,
            true,
            GREEDY_STEPS,
            CHAIN,
        ));
        assert!(why.contains("allowed a chain of 1"), "{why}");

        // A chaining model with `chain_allowed >= 2` still fails at 0 chained and passes at 32.
        let zero_when_allowed = tail(GREEDY_STEPS, 0, Some(usize::MAX), 0);
        assert!(failures(boundary_resume_chain_verdict(
            &zero_when_allowed,
            None,
            true,
            GREEDY_STEPS,
            CHAIN
        ))[0]
            .contains("implies 32 of 33"));
        let full_chained = tail(GREEDY_STEPS, 32, Some(usize::MAX), 0);
        assert_eq!(
            boundary_resume_chain_verdict(&full_chained, None, true, GREEDY_STEPS, CHAIN),
            ChainVerdict::Ok
        );

        // The chain-off retry (`run_chain = Some(1)`) passes with 0 chained and fails if chained.
        let replayed_ok = tail(GREEDY_STEPS, 0, None, 0);
        assert_eq!(
            boundary_resume_chain_verdict(&replayed_ok, Some(1), true, GREEDY_STEPS, CHAIN),
            ChainVerdict::Ok
        );
        let replayed_bad = tail(GREEDY_STEPS, 2, Some(2), 0);
        assert!(failures(boundary_resume_chain_verdict(
            &replayed_bad,
            Some(1),
            true,
            GREEDY_STEPS,
            CHAIN
        ))[0]
            .contains("2 tokens still came"));
    }
}
