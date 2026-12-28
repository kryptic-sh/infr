//! The device seam (`infr_llama::tolerance::gate::Device`) without a GPU: a stand-in that
//! answers from the CPU reference takes the Vulkan device's place in the whole gate, so what it
//! is asked for is recorded and what it answers is what gets judged.

use super::forced;
use anyhow::Result;
use infr_llama::seam::{ForcedLogits, ForcedOn, GreedyTail, PrefillHead};
use infr_llama::tolerance::PathClass::Float;
use infr_llama::tolerance::gate::{
    self, CtxCall, Device, DriverCall, ForcedCall, TailCall, Verdict, argmax,
};
use infr_llama::tolerance::greedy::GREEDY_STEPS;
use std::cell::RefCell;

/// How the stand-in departs from the reference.
#[derive(Clone, Copy, PartialEq)]
pub enum Fault {
    None,
    /// Every forced run's last decode row puts another token on top.
    Forced,
    /// Every generation's first token is another one.
    Tail,
    /// The chained generation of `gpu` answers as resumed from the prefill boundary, with a row
    /// that reads none of its state; run again with end tokens ignored, it answers soundly.
    Resumed,
    /// [`Fault::Resumed`], and the run with end tokens ignored puts another token first.
    ResumedWrongRerun,
}

pub struct StandIn<'a> {
    case: &'a forced::Case,
    fault: Fault,
    /// What it was asked, in order.
    asked: RefCell<Vec<String>>,
}

impl<'a> StandIn<'a> {
    pub fn new(case: &'a forced::Case, fault: Fault) -> Self {
        Self {
            case,
            fault,
            asked: RefCell::new(Vec::new()),
        }
    }

    fn stepped(&self, prompt: &[u32], steps: usize) -> Result<ForcedLogits> {
        self.case.model.forced_logits(
            ForcedOn::CpuReference,
            |_| {},
            prompt,
            steps,
            PrefillHead::Off,
            None,
            |_, row| argmax(row),
        )
    }

    fn note(&self, what: String) {
        self.asked.borrow_mut().push(what);
    }
}

impl Device for StandIn<'_> {
    fn granted_ctx(&self, call: &CtxCall) -> Result<usize> {
        self.note(format!("ctx {} {}", call.config.name, call.want));
        Ok(call.want)
    }

    fn forced(&self, call: &ForcedCall) -> Result<ForcedLogits> {
        self.note(forced_line(call.config.name, call.head));
        let mut run = gate::forced_with(
            &self.case.model,
            ForcedOn::CpuReference,
            |_| {},
            call.head,
            call.along,
        )?;
        if self.fault == Fault::Forced {
            let v = run.vocab;
            let row = run.logits.len() - v;
            let other = row + (argmax(&run.logits[row..]) as usize + 1) % v;
            run.logits[other] += 100.0;
        }
        Ok(run)
    }

    fn driver(&self, call: &DriverCall) -> Result<ForcedLogits> {
        self.note(driver_line(call.config.name, call.steps));
        self.stepped(call.prompt, call.steps)
    }

    fn tail(&self, call: &TailCall) -> Result<GreedyTail> {
        self.note(tail_line(
            call.config.name,
            call.steps,
            call.chain,
            call.ignore_eos,
        ));
        let run = self.stepped(call.prompt, call.steps + 1)?;
        let own = &run.seq[call.prompt.len()..call.prompt.len() + call.steps];
        let end = own
            .iter()
            .position(|&id| !call.ignore_eos && self.case.model.config().is_eos(id));
        let mut ids = own[..end.map_or(call.steps, |s| s + 1)].to_vec();
        let at = (run.prefill_rows + ids.len()) * run.vocab;
        let mut row = run.logits[at..at + run.vocab].to_vec();
        let resumed = matches!(self.fault, Fault::Resumed | Fault::ResumedWrongRerun)
            && call.config.name == RUNS[0]
            && call.chain.is_none()
            && !call.ignore_eos;
        if resumed {
            row.fill(0.0);
        }
        if self.fault == Fault::Tail || (self.fault == Fault::ResumedWrongRerun && call.ignore_eos)
        {
            ids[0] = (ids[0] + 1) % run.vocab as u32;
        }
        Ok(GreedyTail {
            ids,
            chained: 0,
            chain_declined: 0,
            chain_allowed: None,
            submit_cap: 0,
            recordings: 1,
            decode_refusal: None,
            paged_layers: 0,
            natural_stop: end.is_some(),
            row,
            resumed_at_boundary: resumed,
            precision: Default::default(),
        })
    }
}

fn forced_line(config: &str, head: PrefillHead) -> String {
    format!("forced {config} head {head:?}")
}

fn driver_line(config: &str, steps: usize) -> String {
    format!("driver {config} steps {steps}")
}

fn tail_line(config: &str, steps: usize, chain: Option<usize>, ignore_eos: bool) -> String {
    format!("tail {config} steps {steps} chain {chain:?} ignore_eos {ignore_eos}")
}

/// Two configurations the greedy check drives, so that their order shows.
const RUNS: [&str; 2] = ["gpu", "gpu-float"];

/// Everything the gate asks a device for on a case of `prompts` prompts and no chat prompt, in
/// order: the forced runs configuration by configuration, each across every prompt, then the
/// greedy check configuration by configuration, with each prompt's replayed generation, chained
/// one and driver.
fn expected(prompts: usize) -> Vec<String> {
    let mut all = Vec::new();
    for config in RUNS {
        for _ in 0..prompts {
            all.push(forced_line(config, PrefillHead::All));
        }
    }
    for config in RUNS {
        for _ in 0..prompts {
            all.push(tail_line(config, GREEDY_STEPS, Some(1), false));
            all.push(tail_line(config, GREEDY_STEPS, None, false));
            all.push(driver_line(config, GREEDY_STEPS + 1));
        }
    }
    all
}

/// The gate on the synthetic model with a stand-in faulted as `fault`, and what it was asked.
fn gate_on(case: &forced::Case, fault: Fault) -> (Verdict, Vec<String>) {
    let device = StandIn::new(case, fault);
    let verdict = gate::check_on(
        &device,
        "synthetic-f32",
        "synthetic-f32",
        case,
        case,
        &RUNS.map(|c| (c, Float)),
        None,
        &mut |_| {},
    )
    .expect("the gate ran");
    (verdict, device.asked.into_inner())
}

/// The gate takes every run under test from the device it is given, in one order, and a fault in
/// either kind of answer is what fails.
#[test]
fn the_gate_judges_what_its_device_answers() {
    let case = forced::open_case("synthetic-f32").expect("synthetic model");
    assert!(case.chat_prompt.is_none());

    let (clean, asked) = gate_on(&case, Fault::None);
    assert_eq!(clean.failures(), Vec::<String>::new());
    assert_eq!(asked, expected(case.prompts.len()));

    let (bad_rows, _) = gate_on(&case, Fault::Forced);
    assert!(
        bad_rows
            .forced
            .failures
            .iter()
            .any(|f| f.contains("decode")),
        "{:?}",
        bad_rows.failures()
    );
    assert!(bad_rows.greedy.failures.is_empty());

    let (bad_tokens, _) = gate_on(&case, Fault::Tail);
    assert!(
        bad_tokens
            .greedy
            .failures
            .iter()
            .any(|f| f.contains("chose token")),
        "{:?}",
        bad_tokens.failures()
    );
    assert!(bad_tokens.forced.failures.is_empty());
}

/// A check runs a generation that resumed from the prefill boundary again with end tokens
/// ignored, so a saved run has to hold that answer: the device half asks for it.
#[test]
fn a_resumed_generation_is_asked_for_again() {
    let case = forced::open_case("synthetic-f32").expect("synthetic model");
    let device = StandIn::new(&case, Fault::Resumed);
    let reference = gate::Reference::new(&case).expect("reference");
    let runs = RUNS.map(|c| (c, Float));
    gate::ask_on(&device, "synthetic-f32", &reference, &case, &runs).expect("asked");
    let again: Vec<String> = device
        .asked
        .into_inner()
        .into_iter()
        .filter(|what| what.ends_with("ignore_eos true"))
        .collect();
    let want = tail_line(RUNS[0], GREEDY_STEPS, None, true);
    assert_eq!(again, vec![want; case.prompts.len()]);
}
