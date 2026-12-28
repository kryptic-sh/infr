//! The greedy check: the production greedy decode on Vulkan, which no teacher-forced run
//! exercises, held to the per-token path those runs score, and its tokens to the CPU reference.
//!
//! A teacher-forced run builds, records and executes a fresh decode plan for every step, so it
//! never replays one recording at advancing positions and never chains several steps into one
//! submit (`docs/testing/gpu-tolerance.md`). Here the same prompt is generated greedily on one
//! device and configuration by the production call (chained where its backend allows), by the same
//! call with the chain off (one replay of a single recording per token), and by the teacher-forced
//! driver left to its own argmax. They must stop at the same step, choose the same tokens and leave
//! the same KV behind, bit for bit: one more per-token step after each generation, which attends
//! over every row it wrote, must give the same logits. That comparison is between runs of one
//! device and needs no tolerance. The tokens are then held to the CPU reference fed the same
//! tokens, by the table's top-1 rule ([`TokenScore`]).
//!
//! Like [`super::gate`], this is the one check the tests and `infr tune check` both run, and it
//! prints nothing itself: measured values go to the caller's [`Log`], and what it could not
//! compare on the device or model comes back in [`GreedyOutcome::not_exercised`].

use super::gate::{
    Case, Device, DriverCall, Event, GpuConfig, Live, Log, Reference, TailCall, entry, gpu_config,
};
use super::oracle::{Pick, Query};
use super::{Check, MIN_TOP1_SCORED, PathClass, TokenScore};
use crate::seam::{ForcedLogits, ForcedOn, GreedyTail, PrefillHead};
use anyhow::{Context, Result};
use infr_core::precision::PrecisionReport;

mod chain;
mod replay;
#[cfg(test)]
#[path = "greedy/greedy_tests.rs"]
mod tests;

use chain::{
    ChainVerdict, boundary_resume_chain_verdict, chain_bound, chain_off_failures, chain_verdict,
};
use replay::{ReplayVerdict, replay_verdict};

/// The configurations of a gate's runs the greedy check drives as well: one per set of decode
/// kernels a recording can hold (the shipped ones, the int8-free ones, and the q8 KV cache's).
/// The others differ from these in the prefill chunk height or the cooperative-matrix prefill
/// tier, which the teacher-forced runs score, or take the static decode, which records nothing.
pub const GREEDY_CONFIGS: &[&str] = &["gpu", "gpu-float", "gpu-kv-q8-float"];

/// Tokens each generation is asked for. One more than a whole number of chained submits at the
/// shipped `spec.decode_chain`, so that where the backend allows that chain the call ends with a
/// single replayed step after its last chain: the hand-off from a chain to one replay inside a
/// call, which a multiple of the chain length never reaches ([`greedy`] fails a length that
/// leaves no such step, and a chain the backend declined, whose step alone would move the end of
/// the call onto a chain). It is not the forced runs' `N_DECODE`, which the table's rows were
/// measured at and which this leaves alone.
pub const GREEDY_STEPS: usize = 33;

/// The user message of the chat prompt every real model also generates from, rendered through
/// its own chat template ([`chat_prompt`]).
const CHAT_MESSAGE: &str = "The capital of France is";

/// Fixed timestamp (2026-11-19 12:00:00 UTC; the same instant as `PROMPT_TIME` in
/// `cpu_act_quant` and `fixed_chat_time` in `cpu_backend`), so date-stamping templates (such as
/// Llama-3.2-1B's `Today Date:` line) tokenize identically on every day.
const CHAT_PROMPT_TIME: std::time::Duration = std::time::Duration::from_secs(1_795_089_600);

/// `CHAT_MESSAGE` rendered through `model`'s chat template at `CHAT_PROMPT_TIME` and tokenized:
/// a prompt whose special tokens (the template's role and turn markers) go through the device's
/// embedding gather, which the plain-text prompts of the forced runs never feed.
pub fn chat_prompt(model: &crate::SeamModel) -> Result<Vec<u32>> {
    let now = std::time::UNIX_EPOCH + CHAT_PROMPT_TIME;
    let rendered = model
        .render_chat_at(CHAT_MESSAGE, Some(now))
        .context("render chat")?;
    model.encode(&rendered).context("encode")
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
    /// every prompt: `docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision report".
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
/// - Each generation ran the path it stands for: one decode recording (none, for a model whose
///   replay the backend is expected to refuse, [`Case::decode_refusal`], with the backend naming
///   that reason, and then no chain either); with the chain off no chained token and no chain
///   reached; for a model [`Case::chains`] marks as chaining, where the production generation's
///   own backend allowed a chain of two or more ([`GreedyTail::chain_allowed`]), exactly the
///   tokens the length and the chain imply (`chained_of`), with no chain declined, and a
///   full-length generation must hold chained tokens and at least one that is not. Where that
///   backend allowed less, no chain is compared, and the check says so in
///   [`GreedyOutcome::not_exercised`].
/// - Each generation's tokens are the driver's, and its tail row is the driver's row at that
///   position bit for bit. Where the step after it resumed a recurrent model from the prefill
///   boundary ([`GreedyTail::resumed_at_boundary`]), its row reads no state the generation left,
///   so the same generation runs again with end tokens ignored; that run must record as above,
///   satisfy the same chain rule where it stands for the chained path (respecting
///   `!Case::chains` and a backend that allows no chain), and sample the driver's tokens for the
///   whole length, and its tail row is held to the driver's row at the end.
///
/// Over a configuration, the production tokens are then held to the CPU reference fed the same
/// tokens, at the row's steady near-tie margin, with at least [`MIN_TOP1_SCORED`] steps above it.
/// A routed-expert model's tokens are not: left to its own routers a run legitimately parts from
/// the reference at a router near tie (`docs/testing/gpu-tolerance.md`), which the token rule
/// cannot tell from a wrong token.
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
    let live = Live {
        model: &test.model,
        on: ForcedOn::Vulkan,
        residency: None,
    };
    greedy_on(&live, key, table, reference, test, runs, log)
}

/// [`greedy`] with the generations and the driver's runs taken from `device`.
pub(super) fn greedy_on(
    device: &dyn Device,
    key: &str,
    table: &str,
    reference: &Reference,
    test: &Case,
    runs: &[(&str, PathClass)],
    log: Log,
) -> Result<GreedyOutcome> {
    let mut checker = Checker {
        device,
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
    device: &'a dyn Device,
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

/// The chain the replayed generation asks for, one replay per token.
const REPLAYED_CHAIN: Option<usize> = Some(1);

/// One production greedy generation, as the check asks for it: at the chain `chain` where one is
/// given and ignoring end tokens where `ignore_eos`.
fn tail_of(
    device: &dyn Device,
    config: &'static GpuConfig,
    prompt: &[u32],
    chain: Option<usize>,
    ignore_eos: bool,
) -> Result<GreedyTail> {
    device.tail(&TailCall {
        config,
        prompt,
        steps: GREEDY_STEPS,
        chain,
        ignore_eos,
    })
}

/// The runs every check makes of a prompt in a configuration; `at` names them in an error.
fn generations(
    device: &dyn Device,
    config: &'static GpuConfig,
    prompt: &[u32],
    at: &str,
) -> Result<Generations> {
    let replayed = tail_of(device, config, prompt, REPLAYED_CHAIN, false)
        .with_context(|| format!("{at}, one replay per token"))?;
    let chained =
        tail_of(device, config, prompt, None, false).with_context(|| format!("{at}, chained"))?;
    // One step more than the generations sample, so the driver has a row at the position of
    // each generation's tail row.
    let stepped = device
        .driver(&DriverCall {
            config,
            prompt,
            steps: GREEDY_STEPS + 1,
        })
        .with_context(|| format!("{at}, teacher-forced driver"))?;
    Ok(Generations {
        replayed,
        chained,
        stepped,
    })
}

/// Ask `device` everything [`greedy_on`] may ask it for `test` in `runs`, and judge nothing.
/// A check runs a generation that resumed from the prefill boundary again, unless it has failed
/// it already: that is asked of every such generation here, so what a check asks is among it.
pub(super) fn ask_greedy(
    device: &dyn Device,
    test: &Case,
    runs: &[(&str, PathClass)],
) -> Result<()> {
    for &(name, _) in runs.iter().filter(|r| GREEDY_CONFIGS.contains(&r.0)) {
        let config = gpu_config(name)?;
        for (label, ids) in prompts_of(test) {
            let at = format!("{name} {label} greedy");
            let made = generations(device, config, ids, &at)?;
            for (chain, t) in [(REPLAYED_CHAIN, &made.replayed), (None, &made.chained)] {
                if t.resumed_at_boundary {
                    tail_of(device, config, ids, chain, true)
                        .with_context(|| format!("{at}, end tokens ignored"))?;
                }
            }
        }
    }
    Ok(())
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
            ("replayed", REPLAYED_CHAIN, &runs.replayed),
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

    /// One production greedy generation from the prompt ([`tail_of`]); `what` names it in an
    /// error.
    fn tail(
        &self,
        config: &ConfigRun,
        prompt: &PromptRun,
        what: &str,
        chain: Option<usize>,
        ignore_eos: bool,
    ) -> Result<GreedyTail> {
        let at = &prompt.at;
        tail_of(self.device, config.gpu, prompt.ids, chain, ignore_eos)
            .with_context(|| format!("{at}, {what}"))
    }

    /// Make a prompt's runs, merging the two generations' precision into the configuration's.
    fn generate(&self, config: &mut ConfigRun, prompt: &PromptRun) -> Result<Generations> {
        let made = generations(self.device, config.gpu, prompt.ids, &prompt.at)?;
        config.precision.merge(&made.replayed.precision);
        config.precision.merge(&made.chained.precision);
        Ok(made)
    }

    /// Where the per-token path says a generation from a prompt of `plen` tokens stops.
    fn token_path<'s>(&self, stepped: &'s ForcedLogits, plen: usize) -> TokenPath<'s> {
        let cfg = self.test.model.config();
        let is_end = |id: u32| cfg.is_eos(id);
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
        match chain_verdict(chained, self.chains(), GREEDY_STEPS, self.chain, want) {
            ChainVerdict::Ok => {}
            ChainVerdict::NotExercised(why) => self.note_not_exercised(name, &why),
            ChainVerdict::Fail(fs) => self
                .failures
                .extend(fs.into_iter().map(|f| format!("{at}: {f}"))),
        }
    }

    /// Whether the model's decode chains: not one the backend is expected to refuse to replay.
    fn chains(&self) -> bool {
        self.test.chains && self.test.decode_refusal.is_none()
    }

    /// Hold the recordings `t` made to what the case says of its model; `made_by` names the
    /// generation in a failure.
    fn check_recordings(&mut self, name: &str, made_by: &str, t: &GreedyTail) -> bool {
        match replay_verdict(t, self.test.decode_refusal) {
            ReplayVerdict::Ok => true,
            ReplayVerdict::NotExercised(why) => {
                self.note_not_exercised(name, &why);
                true
            }
            ReplayVerdict::Fail(why) => {
                self.failures.push(format!("{made_by} {why}"));
                false
            }
        }
    }

    /// Record that a configuration allowed no chain or no replay, once for each configuration and
    /// reason.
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
        self.check_recordings(config.name, &format!("{at}: the {what} generation"), t);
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
        let full = self.tail(
            config,
            prompt,
            &format!("{what}, end tokens ignored"),
            run_chain,
            true,
        )?;
        Ok(self.judge_rerun(config, prompt, path, what, run_chain, full))
    }

    /// Judge `full`, a generation run again with end tokens ignored, and return it where its
    /// tail row is still to be compared.
    fn judge_rerun(
        &mut self,
        config: &mut ConfigRun,
        prompt: &PromptRun,
        path: &TokenPath,
        what: &str,
        run_chain: Option<usize>,
        full: GreedyTail,
    ) -> Option<GreedyTail> {
        let at = &prompt.at;
        let &TokenPath { own_full, .. } = path;
        config.precision.merge(&full.precision);
        let replayed_as_expected = self.check_recordings(
            config.name,
            &format!("{at}: the {what} generation with end tokens ignored"),
            &full,
        );
        let mut run_failures = Vec::new();
        match boundary_resume_chain_verdict(
            &full,
            run_chain,
            self.chains(),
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
        if !run_failures.is_empty() || !replayed_as_expected {
            self.failures.extend(run_failures);
            return None;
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
            return None;
        }
        Some(full)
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
        let bound = chained.chain_allowed.map_or_else(
            || "the runner never reached a chain".to_string(),
            |a| format!("the backend allowed {}", chain_bound(a)),
        );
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
                        denoise: &[],
                        denoise_sc: None,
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
