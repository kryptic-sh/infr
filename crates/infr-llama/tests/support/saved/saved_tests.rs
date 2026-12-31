//! Saved runs (`super::saved`) without a GPU: what is recorded from a stand-in device scores as
//! the device did, comes back bit for bit, and is refused where it is not the scorer's.

use super::device::{Fault, StandIn};
use super::forced;
use super::oracle::Root;
use super::saved::*;
use anyhow::Result;
use infr_core::emulate::order::{Form, Int8Order, Lanes, ReduceOrder, Term};
use infr_core::precision::{
    Acc, Act, DispatchSite, DispatchTag, GraphForwards, Inconsistent, KvRead, OpRole, Part, Phase,
    Precision, PrecisionReport, Round, Rounds, UnplacedSite, Untagged, Weight,
};
use infr_llama::SeamModel;
use infr_llama::seam::{ForcedLogits, GraphShape, GreedyTail, PrefillHead, Routing};
use infr_llama::tolerance::PathClass::{self, Float, Int8};
use infr_llama::tolerance::gate::{
    self, CtxCall, Device, DriverCall, EmulatedPrompts, Event, ForcedCall, TailCall, Verdict,
};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::SystemTime;

const RUNS: [&str; 2] = ["gpu", "gpu-float"];

fn card() -> Card {
    Card {
        name: "Vulkan1 (a card)".to_string(),
        dev: "Vulkan1".to_string(),
        driver: Some("MESA_RADV".to_string()),
        driver_version: 7,
        device_id: 0x744c,
    }
}

fn identity() -> Identity {
    Identity {
        binary: "binary".to_string(),
        model: "model".to_string(),
        engine: "engine".to_string(),
        selections: BTreeMap::new(),
        tail: None,
        deep_emulate: false,
        chains: true,
        batched_prefill: true,
        prompts: vec![vec![1, 2]],
        chat_prompt: None,
        decode_refusal: None,
        emulated_prompts: "All".to_string(),
        denoise: "[]".to_string(),
        emulated_only: false,
        runs: vec![("gpu".to_string(), "Float".to_string())],
    }
}

fn ready(store: &Store) -> Saved {
    match store.load(&identity(), None).expect("load the saved run") {
        Loaded::Ready(saved) => saved,
        Loaded::Skipped { why, .. } => panic!("saved as skipped: {why}"),
    }
}

/// Why `store` does not load for `identity` and `asked`.
fn refusal(store: &Store, identity: &Identity, asked: Option<&str>) -> String {
    match store.load(identity, asked) {
        Ok(_) => panic!("loaded"),
        Err(e) => format!("{e:#}"),
    }
}

fn failure<T>(r: Result<T>) -> String {
    match r {
        Ok(_) => panic!("answered"),
        Err(e) => format!("{e:#}"),
    }
}

/// The gate over `device`: its verdict and every value it logged.
fn judge(case: &forced::Case, device: &dyn Device) -> (Verdict, Vec<String>) {
    let mut values = Vec::new();
    let verdict = gate::check_on(
        device,
        "synthetic-f32",
        "synthetic-f32",
        case,
        case,
        &RUNS.map(|c| (c, Float)),
        None,
        &mut |event| {
            if let Event::Values(lines) = event {
                values.push(lines.to_string());
            }
        },
    )
    .expect("the gate ran");
    (verdict, values)
}

/// A run saved and scored later comes to the verdict and the values of the run scored as it was
/// made, a passing one and each planted fault alike.
#[test]
fn a_saved_run_gives_the_verdict_the_device_gave() {
    let case = forced::open_case("synthetic-f32").expect("synthetic model");
    for (tag, fault, failing) in [
        ("saved-clean", Fault::None, None),
        ("saved-forced", Fault::Forced, Some("decode")),
        ("saved-tail", Fault::Tail, Some("chose token")),
        ("saved-resumed", Fault::Resumed, None),
        (
            "saved-resumed-wrong",
            Fault::ResumedWrongRerun,
            Some("with end tokens ignored sampled"),
        ),
    ] {
        let device = StandIn::new(&case, fault);
        let (one_step, one_step_values) = judge(&case, &device);

        let root = Root::new(tag);
        let store = Store::new(&root.0, "run", "seam-synthetic").unwrap();
        let recorder = store.record(store.discard().unwrap(), &device).unwrap();
        // What the `run` step asks, not what a check asks as it judges.
        let reference = gate::Reference::new(&case).unwrap();
        gate::ask_on(
            &recorder,
            "synthetic-f32",
            &reference,
            &case,
            &RUNS.map(|c| (c, Float)),
        )
        .unwrap();
        recorder.finish(identity(), card(), "commit").unwrap();
        let (scored, values) = judge(&case, &ready(&store));

        let failures = scored.failures();
        match failing {
            None => assert_eq!(failures, Vec::<String>::new()),
            Some(what) => assert!(failures.iter().any(|f| f.contains(what)), "{failures:?}"),
        }
        assert_eq!(format!("{scored:?}"), format!("{one_step:?}"));
        assert_eq!(values, one_step_values);
    }
}

/// A device that always gives the same answers.
struct Fixed {
    run: ForcedLogits,
    tail: GreedyTail,
    ctx: usize,
}

impl Device for Fixed {
    fn granted_ctx(&self, _: &CtxCall) -> Result<usize> {
        Ok(self.ctx)
    }

    fn forced(&self, _: &ForcedCall) -> Result<ForcedLogits> {
        Ok(self.run.clone())
    }

    fn driver(&self, _: &DriverCall) -> Result<ForcedLogits> {
        Ok(self.run.clone())
    }

    fn tail(&self, _: &TailCall) -> Result<GreedyTail> {
        Ok(self.tail.clone())
    }
}

/// A report with something in every one of its maps and lists.
fn report() -> PrecisionReport {
    let linear = |act| Precision::Linear {
        act,
        weight: Weight::F32,
        acc: Acc::F32,
    };
    let attention = Precision::Attention {
        q: Round::F16,
        k: KvRead::Stored,
        v: KvRead::F16Inline,
        s: Round::None,
        p: Round::Bf16,
        acc: Acc::F32,
        q_scaled: true,
        kv_tile: Some(64),
        kv_tile_aligned: true,
    };
    let tag = |index, role, prec| DispatchTag {
        phase: Phase::Prefill,
        role,
        op: "Linear",
        graph: 11,
        index,
        part: Part::Whole,
        prec: Some(prec),
        order: Some(ReduceOrder::Int8Lanes {
            order: Int8Order {
                lanes: Lanes::Strided(16),
                term: Term::FmaScaledThenMin,
            },
            form: Form::Written,
        }),
        rounds: Some(Rounds::F16),
        kv: Some(infr_core::DType::F16),
        kernel: "a_kernel",
        router_row: role == OpRole::Router,
    };
    let tags = [
        // One op, filed differently by its two forwards.
        (0, tag(0, OpRole::Linear, linear(Act::F32))),
        (1, tag(0, OpRole::Linear, linear(Act::F16))),
        (0, tag(1, OpRole::Router, linear(Act::F32))),
        (0, tag(2, OpRole::Attention, attention)),
        // A router in f16 breaks its contract: a conflict.
        (0, tag(3, OpRole::Router, linear(Act::F16))),
        // A canvas step's, filed under its own phase.
        (
            0,
            DispatchTag {
                phase: Phase::Denoise,
                ..tag(4, OpRole::Linear, linear(Act::F32))
            },
        ),
    ];
    let untagged = Untagged {
        phase: Phase::Prefill,
        role: OpRole::Attention,
        op: "Attention",
        kernel: Some("unmarked"),
    };
    let inconsistent = Inconsistent {
        phase: Phase::Prefill,
        op: "Linear",
        graph: 11,
        index: 0,
        kernel: "a_kernel",
        declared: linear(Act::F16),
        read: Some(Rounds::ActFp8),
        weight: None,
    };
    let forwards = GraphForwards {
        run: 2,
        replayed: vec![1],
    };
    let mut report = PrecisionReport::from_forward_tags(
        tags.iter().map(|(f, t)| (*f, t)),
        [(Phase::Prefill, 11, forwards)],
        [&untagged],
        [&inconsistent],
    );
    let site = DispatchSite {
        graph: 11,
        index: 0,
        op: "Linear",
        kernel: "a_kernel",
    };
    report.add_dispatches(Phase::Prefill, true, site, 3);
    report.add_dispatches(Phase::Decode, false, site, 4);
    report.add_dispatches(Phase::Denoise, true, site, 6);
    report.add_unplaced(
        UnplacedSite {
            phase: None,
            op: Some("an op"),
            kernel: "loose",
        },
        5,
    );
    let p = &report.prefill;
    assert!(!p.linear.is_empty() && !p.f32_weight.is_empty() && !p.router.is_empty());
    assert!(!p.attention.is_empty() && !p.kv.is_empty() && !p.kernels.is_empty());
    assert!(!p.untagged.is_empty() && !p.inconsistent.is_empty() && !p.conflicts.is_empty());
    assert!(!p.ops.is_empty() && !p.forwards.is_empty() && !p.graph_forwards.is_empty());
    assert!(!p.dispatched.is_empty() && !report.decode.unclassified.is_empty());
    assert!(!report.denoise.is_empty());
    assert!(!report.unplaced.is_empty());
    report
}

fn odd_floats() -> [f32; 4] {
    [f32::from_bits(0x7fc0_1234), -0.0, f32::NEG_INFINITY, 1.5]
}

fn fixed() -> Fixed {
    let precision = report();
    Fixed {
        run: ForcedLogits {
            positions: vec![0, 1],
            logits: odd_floats().to_vec(),
            vocab: 2,
            prefill_rows: 1,
            denoise_rows: 0,
            seq: vec![3, 4],
            kernels: vec!["a_kernel", "another"],
            i8_dot: true,
            f16_coopmat: true,
            float_coopmat: true,
            quant_coopmat: true,
            coopmat_fresh_acc: true,
            device_arch: Some("AmdRdna3"),
            device_driver: Some("MESA_RADV".to_string()),
            device_integrated: Some(false),
            device_id: Some(0x744c),
            routing: Some(Routing {
                layers: vec![1],
                n_used: 1,
                n_expert: 2,
                ids: vec![0, 1],
                scores: odd_floats().to_vec(),
            }),
            chunk_starts: vec![0],
            precision: Some(precision.clone()),
            shape: GraphShape {
                combined_gu: true,
                gated_rmsnorm: true,
                canvas_in_graph: true,
                sparse_sc: true,
                sc_softmax_linear: true,
                embed_transpose: true,
                ubatch: Some(32),
            },
        },
        tail: GreedyTail {
            ids: vec![5, 6],
            chained: 1,
            chain_declined: 6,
            chain_allowed: Some(8),
            submit_cap: 2,
            recordings: 3,
            decode_refusal: Some("Mla"),
            paged_layers: 4,
            natural_stop: true,
            row: odd_floats().to_vec(),
            resumed_at_boundary: true,
            precision,
        },
        ctx: 100,
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Every answer comes back with the floats' bits and every other field as the device gave it.
#[test]
fn every_field_of_an_answer_comes_back_bit_for_bit() {
    let device = fixed();
    let config = gate::gpu_config("gpu").unwrap();
    let ctx = CtxCall {
        config,
        first: 3,
        want: 100,
    };
    let forced = ForcedCall {
        config,
        head: PrefillHead::All,
        along: &device.run,
        denoise: &[],
    };
    let driver = DriverCall {
        config,
        prompt: &[3],
        steps: 1,
    };
    let tail = TailCall {
        config,
        prompt: &[3],
        steps: 2,
        chain: Some(1),
        ignore_eos: true,
    };

    let root = Root::new("saved-bits");
    let store = Store::new(&root.0, "run", "case").unwrap();
    let recorder = store.record(store.discard().unwrap(), &device).unwrap();
    recorder.granted_ctx(&ctx).unwrap();
    recorder.forced(&forced).unwrap();
    recorder.driver(&driver).unwrap();
    recorder.tail(&tail).unwrap();
    recorder.finish(identity(), card(), "commit").unwrap();
    let saved = ready(&store);
    assert_eq!(saved.card, card());

    assert_eq!(saved.granted_ctx(&ctx).unwrap(), 100);
    for run in [
        saved.forced(&forced).unwrap(),
        saved.driver(&driver).unwrap(),
    ] {
        assert_eq!(bits(&run.logits), bits(&device.run.logits));
        assert_eq!(
            bits(&run.routing.as_ref().unwrap().scores),
            bits(&device.run.routing.as_ref().unwrap().scores)
        );
        assert_eq!(run.precision, device.run.precision);
        assert_eq!(format!("{run:?}"), format!("{:?}", device.run));
    }
    let got = saved.tail(&tail).unwrap();
    assert_eq!(bits(&got.row), bits(&device.tail.row));
    assert_eq!(got.precision, device.tail.precision);
    assert_eq!(format!("{got:?}"), format!("{:?}", device.tail));
}

/// Save one KV context answer of `granted` to a call that wants `want`.
fn saved_ctx(store: &Store, granted: usize, call: &CtxCall) {
    let device = Fixed {
        ctx: granted,
        ..fixed()
    };
    let recorder = store.record(store.discard().unwrap(), &device).unwrap();
    recorder.granted_ctx(call).unwrap();
    recorder.finish(identity(), card(), "commit").unwrap();
}

fn ctx_of_100() -> CtxCall {
    CtxCall {
        config: gate::gpu_config("gpu").unwrap(),
        first: 3,
        want: 100,
    }
}

#[test]
fn a_saved_run_of_another_scorer_is_refused_by_name() {
    let root = Root::new("saved-identity");
    let store = Store::new(&root.0, "run", "case").unwrap();
    let e = refusal(&store, &identity(), None);
    assert!(e.contains("no saved run"), "{e}");
    saved_ctx(&store, 100, &ctx_of_100());

    type Change = fn(&mut Identity);
    let changes: [(&str, Change); 13] = [
        ("test binary", |i| i.binary.push('x')),
        ("model", |i| i.model.push('x')),
        ("engine configuration", |i| i.engine.push('x')),
        ("INFR_TOL_* selections", |i| {
            i.selections.insert("INFR_TOL_ONLY".into(), "1".into());
        }),
        ("tail", |i| i.tail = Some(1)),
        ("deep emulation", |i| i.deep_emulate = true),
        ("chained decode", |i| i.chains = false),
        ("batched prefill", |i| i.batched_prefill = false),
        ("prompts", |i| i.prompts[0].push(9)),
        ("prompts", |i| i.chat_prompt = Some(vec![9])),
        ("decode refusal", |i| i.decode_refusal = Some("Mla".into())),
        ("emulated prompts", |i| i.emulated_prompts.push('x')),
        ("configurations", |i| i.runs[0].1.push('x')),
    ];
    for (name, change) in changes {
        let mut other = identity();
        change(&mut other);
        let e = refusal(&store, &other, None);
        assert!(e.ends_with(&format!("made with another {name}")), "{e}");
    }
}

/// `INFR_DEV` is read as the device selection reads it, and only another index refuses the run.
#[test]
fn only_another_device_index_is_refused() {
    let root = Root::new("saved-dev");
    let store = Store::new(&root.0, "run", "case").unwrap();
    saved_ctx(&store, 100, &ctx_of_100());
    for same in ["Vulkan1", "vulkan1", "1", "  Vulkan1 ", "", "   ", "cpu"] {
        assert!(store.load(&identity(), Some(same)).is_ok(), "{same:?}");
    }
    for other in ["Vulkan0", "0", " vulkan2 "] {
        let e = refusal(&store, &identity(), Some(other));
        assert!(e.contains("the run was made on Vulkan1"), "{other:?}: {e}");
    }
    let e = refusal(&store, &identity(), Some("gpu1"));
    assert!(e.contains("expected `VulkanN`"), "{e}");
}

#[test]
fn a_damaged_or_unfinished_run_is_refused() {
    let root = Root::new("saved-damage");
    let store = Store::new(&root.0, "run", "case").unwrap();
    let call = ctx_of_100();
    let record = store.dir().join("record-00000.tolrun");
    let manifest = store.dir().join("manifest.tolrun");
    let flip = |path: &Path| {
        let mut data = std::fs::read(path).unwrap();
        *data.last_mut().unwrap() ^= 1;
        std::fs::write(path, data).unwrap();
    };

    saved_ctx(&store, 100, &call);
    let saved = ready(&store);
    let e = failure(saved.granted_ctx(&CtxCall { want: 99, ..call }));
    assert!(e.contains("saved no answer"), "{e}");
    assert_eq!(saved.granted_ctx(&call).unwrap(), 100);
    let e = failure(saved.granted_ctx(&call));
    assert!(e.contains("saved no answer"), "asked twice: {e}");
    // It holds the case.
    drop(saved);

    flip(&record);
    let e = failure(ready(&store).granted_ctx(&call));
    assert!(e.contains("is not the file the run saved"), "{e}");
    std::fs::remove_file(&record).unwrap();
    let e = refusal(&store, &identity(), None);
    assert!(e.contains("record-00000.tolrun is missing"), "{e}");

    saved_ctx(&store, 100, &call);
    flip(&manifest);
    let e = refusal(&store, &identity(), None);
    assert!(e.contains("is damaged"), "{e}");

    let device = fixed();
    let recorder = store.record(store.discard().unwrap(), &device).unwrap();
    recorder.granted_ctx(&call).unwrap();
    drop(recorder);
    assert!(record.is_file());
    let e = refusal(&store, &identity(), None);
    assert!(e.contains("no saved run"), "{e}");
}

#[test]
fn a_recorded_skip_wins_and_a_saved_answer_cannot_make_one() {
    let root = Root::new("saved-skip");
    let store = Store::new(&root.0, "run", "case").unwrap();
    let call = ctx_of_100();
    saved_ctx(&store, 99, &call);
    let e = failure(ready(&store).granted_ctx(&call));
    assert!(
        e.contains("saved this case as run") && e.contains("holds 99"),
        "{e}"
    );

    store
        .skip(
            store.discard().unwrap(),
            identity(),
            card(),
            "commit",
            "no room",
        )
        .unwrap();
    match store.load(&identity(), None).unwrap() {
        Loaded::Skipped {
            card: on,
            why,
            held,
        } => {
            assert_eq!((on, why.as_str()), (card(), "no room"));
            // Held until the report of the skip is done with it, and then removed like a run.
            assert!(store.try_lock().unwrap().is_none());
            held.remove().unwrap();
            assert!(!store.dir().exists());
        }
        Loaded::Ready(_) => panic!("a skipped case loaded as run"),
    }
}

/// What a new run of a case throws away unjudged is named, with its card.
#[test]
fn removing_an_unscored_case_names_its_card() {
    let root = Root::new("saved-replaces");
    let store = Store::new(&root.0, "run", "case").unwrap();
    let removes = |store: &Store| store.removes(&store.lock().unwrap());
    assert_eq!(removes(&store), None);
    saved_ctx(&store, 100, &ctx_of_100());
    let line = removes(&store).expect("an unscored case");
    assert!(line.starts_with("note: removing the saved case"), "{line}");
    assert!(
        line.contains("run/case") && line.contains(&card().name),
        "{line}"
    );
    store.lock().unwrap().keep_failed().unwrap();
    assert_eq!(removes(&store), None);
}

#[test]
fn a_name_cannot_leave_the_saved_runs() {
    let long = "a".repeat(NAME_MAX_BYTES + 1);
    for bad in [
        "", ".", "..", ".hidden", "a.", "a/b", "a\\b", "/abs", "A", "a b", "con", "nul.x", "prn",
        "aux", "com1", "lpt9", &long,
    ] {
        assert!(check_name(bad).is_err(), "{bad:?}");
        assert!(Store::new(Path::new("x"), bad, "case").is_err());
        assert!(Store::new(Path::new("x"), "run", bad).is_err());
    }
    for good in [
        "a",
        "run-1",
        "v0.11_b",
        "console",
        "com",
        "com10",
        &long[1..],
    ] {
        check_name(good).unwrap();
    }
    for (key, ..) in forced::MODELS {
        check_name(&format!("measure-{key}")).unwrap();
    }
}

#[test]
fn a_save_past_the_cap_is_refused_and_leaves_no_run() {
    let root = Root::new("saved-cap");
    // Room for one answer of a KV context, and not for two.
    let store = Store::new(&root.0, "run", "case").unwrap().capped(100);
    let device = fixed();
    let recorder = store.record(store.discard().unwrap(), &device).unwrap();
    let call = ctx_of_100();
    recorder.granted_ctx(&call).unwrap();
    assert!(store.dir().join("record-00000.tolrun").is_file());
    let e = failure(recorder.granted_ctx(&CtxCall { want: 99, ..call }));
    assert!(e.contains("past 100 bytes"), "{e}");
    assert!(!store.dir().exists(), "the refused save left files");
    let e = failure(recorder.finish(identity(), card(), "commit"));
    assert!(e.contains("is not whole"), "{e}");
    let e = refusal(&store, &identity(), None);
    assert!(e.contains("no saved run"), "{e}");
}

/// A device that gives its KV context and fails at every run.
struct FailsRuns;

impl Device for FailsRuns {
    fn granted_ctx(&self, _: &CtxCall) -> Result<usize> {
        Ok(100)
    }

    fn forced(&self, _: &ForcedCall) -> Result<ForcedLogits> {
        anyhow::bail!("the device failed")
    }

    fn driver(&self, _: &DriverCall) -> Result<ForcedLogits> {
        anyhow::bail!("the device failed")
    }

    fn tail(&self, _: &TailCall) -> Result<GreedyTail> {
        anyhow::bail!("the device failed")
    }
}

#[test]
fn a_failed_answer_leaves_no_run_to_finish() {
    let root = Root::new("saved-failed-answer");
    let store = Store::new(&root.0, "run", "case").unwrap();
    let recorder = store.record(store.discard().unwrap(), &FailsRuns).unwrap();
    let call = ctx_of_100();
    recorder.granted_ctx(&call).unwrap();
    let e = failure(recorder.driver(&DriverCall {
        config: call.config,
        prompt: &[3],
        steps: 1,
    }));
    assert!(e.contains("the device failed"), "{e}");
    let e = failure(recorder.finish(identity(), card(), "commit"));
    assert!(e.contains("is not whole"), "{e}");
    let e = refusal(&store, &identity(), None);
    assert!(e.contains("no saved run"), "{e}");
}

/// A name that is held takes no second run, its first run stays whole, and a sweep leaves it
/// alone; once free, it can be run again.
#[test]
fn a_case_is_held_by_one_at_a_time() {
    let root = Root::new("saved-held");
    let first = Store::new(&root.0, "run", "case").unwrap();
    let second = Store::new(&root.0, "run", "case").unwrap();
    let call = ctx_of_100();
    let device = fixed();

    let refused = |what: &str| {
        let taken = "run/case is being recorded or scored by another process";
        assert!(what.contains(taken), "{what}");
    };
    let recorder = first.record(first.discard().unwrap(), &device).unwrap();
    assert!(second.try_lock().unwrap().is_none());
    recorder.granted_ctx(&call).unwrap();
    refused(&failure(second.discard()));
    sweep(&root.0, SystemTime::now() + FAILED_KEEP * 2).unwrap();
    assert!(second.dir().exists(), "a held case was swept");
    recorder.finish(identity(), card(), "commit").unwrap();

    let saved = ready(&second);
    assert!(first.try_lock().unwrap().is_none());
    refused(&failure(first.discard()));
    assert_eq!(saved.granted_ctx(&call).unwrap(), 100);
    saved.held.remove().unwrap();
    drop(saved);
    assert!(first.try_lock().unwrap().is_some());

    saved_ctx(&first, 100, &call);
    saved_ctx(&second, 99, &call);
    let e = failure(ready(&first).granted_ctx(&call));
    assert!(
        e.contains("holds 99"),
        "the second run did not replace the first: {e}"
    );
}

/// Cases of one run are saved and removed beside each other and a sweep: a removal can take the
/// run's directory from under the next save, and a listing can meet a file that is going.
#[test]
fn cases_of_one_run_are_saved_and_removed_beside_each_other() {
    let root = Root::new("saved-beside");
    let root = root.0.as_path();
    let done = AtomicBool::new(false);
    std::thread::scope(|threads| {
        let savers = ["one", "two"].map(|case| {
            threads.spawn(move || {
                let store = Store::new(root, "run", case).unwrap();
                let call = ctx_of_100();
                for _ in 0..50 {
                    saved_ctx(&store, 100, &call);
                    assert_eq!(ready(&store).granted_ctx(&call).unwrap(), 100);
                    store.lock().unwrap().remove().unwrap();
                }
            })
        });
        threads.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                // Late enough that everything it may take is old.
                sweep(root, SystemTime::now() + FAILED_KEEP * 2).unwrap();
            }
        });
        // The sweeper is told to stop before a saver's panic is raised, or the scope would wait
        // for it for good.
        let saved = savers.map(|saver| saver.join());
        done.store(true, Ordering::Relaxed);
        for result in saved {
            result.expect("a saver");
        }
    });
}

/// A removal race is answered with a "not there" kind on Unix, but Windows says "access denied"
/// and macOS "invalid argument" from a `mkdir` whose parent is going: each is retried, and
/// anything else is reported at once.
#[test]
fn the_kinds_a_removal_race_answers_with_are_retried() {
    for (kind, retried) in [
        (ErrorKind::NotFound, true),
        (ErrorKind::PermissionDenied, cfg!(windows)),
        (ErrorKind::InvalidInput, cfg!(target_os = "macos")),
        (ErrorKind::AlreadyExists, false),
    ] {
        assert_eq!(
            being_removed(&std::io::Error::from(kind)),
            retried,
            "{kind:?}"
        );
    }
}

/// Windows answers a removal race with `ERROR_SHARING_VIOLATION` while another process still has
/// the file or directory open, a raw code that std reports as `Uncategorized`: it is the raw code
/// that marks the race there, and elsewhere that code is no race at all.
#[test]
fn a_raw_sharing_violation_is_a_removal_race_on_windows() {
    assert_eq!(
        being_removed(&std::io::Error::from_raw_os_error(32)),
        cfg!(windows),
        "raw error 32"
    );
}

/// A store whose run or case directory is a link out of it, to a directory that holds a file
/// under a name the store would remove: nothing there is touched.
#[cfg(unix)]
fn a_link_is_refused(tag: &str, link: &str) {
    let root = Root::new(tag);
    let outside = Root::new(&format!("{tag}-outside"));
    let store = Store::new(&root.0, "run", "case").unwrap();
    let there = match link {
        "run" => outside.0.join("case"),
        _ => outside.0.clone(),
    };
    std::fs::create_dir_all(&there).unwrap();
    let kept = there.join("record-00000.tolrun");
    std::fs::write(&kept, "x").unwrap();
    let at = root.0.join(link);
    std::fs::create_dir_all(at.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&outside.0, &at).unwrap();

    let e = failure(store.discard());
    assert!(e.contains("is not a directory"), "{e}");
    let e = failure(store.lock().unwrap().remove());
    assert!(e.contains("is not a directory"), "{e}");
    sweep(&root.0, SystemTime::now() + FAILED_KEEP * 2).unwrap();
    assert!(kept.is_file(), "a file outside the store was removed");
    assert_eq!(std::fs::read_dir(&there).unwrap().count(), 1);
}

#[cfg(unix)]
#[test]
fn a_linked_run_directory_is_refused() {
    a_link_is_refused("saved-linked-run", "run");
}

#[cfg(unix)]
#[test]
fn a_linked_case_directory_is_refused() {
    a_link_is_refused("saved-linked-case", "run/case");
}

#[test]
fn removal_takes_only_the_files_it_wrote() {
    let root = Root::new("saved-remove");
    let store = Store::new(&root.0, "run", "case").unwrap();
    let call = ctx_of_100();
    saved_ctx(&store, 100, &call);
    let temp = store.dir().join("record-00007.tmp.12.3");
    let foreign = [
        store.dir().join("notes.txt"),
        store.dir().join("record-x.tolrun"),
        store.dir().join("record-00000.tmp.old"),
    ];
    for f in foreign.iter().chain([&temp]) {
        std::fs::write(f, "x").unwrap();
    }

    store.lock().unwrap().remove().unwrap();
    assert!(!temp.exists());
    let mut left: Vec<_> = std::fs::read_dir(store.dir())
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    left.sort();
    let mut expected = foreign.to_vec();
    expected.sort();
    assert_eq!(left, expected);

    for f in &foreign {
        std::fs::remove_file(f).unwrap();
    }
    saved_ctx(&store, 100, &call);
    store.lock().unwrap().remove().unwrap();
    assert!(!store.dir().exists() && !root.0.join("run").exists());
    assert!(root.0.exists());
}

#[test]
fn a_sweep_removes_only_old_failed_or_unfinished_cases() {
    let root = Root::new("saved-sweep");
    let at = |case: &str| Store::new(&root.0, "run", case).unwrap();
    let call = ctx_of_100();
    let [failed, unscored, unfinished] = ["failed", "unscored", "unfinished"].map(at);
    saved_ctx(&failed, 100, &call);
    failed.lock().unwrap().keep_failed().unwrap();
    saved_ctx(&unscored, 100, &call);
    let device = fixed();
    let recorder = unfinished
        .record(unfinished.discard().unwrap(), &device)
        .unwrap();
    recorder.granted_ctx(&call).unwrap();
    drop(recorder);

    let empty = at("empty");
    std::fs::create_dir_all(empty.dir()).unwrap();

    let now = SystemTime::now();
    sweep(&root.0, now + FAILED_KEEP / 2).unwrap();
    for store in [&failed, &unscored, &unfinished, &empty] {
        assert!(store.dir().exists(), "{}", store.dir().display());
    }
    sweep(&root.0, now + FAILED_KEEP * 2).unwrap();
    assert!(!failed.dir().exists() && !unfinished.dir().exists());
    assert!(!empty.dir().exists());
    assert!(unscored.dir().exists());
}

#[test]
fn an_identity_names_the_model_and_its_settings_but_not_the_device() {
    let case = forced::open_case("synthetic-f32").expect("synthetic model");
    let runs = RUNS.map(|c| (c, Float));
    let of = |binary: &str| Identity::of(binary, &case, &runs, BTreeMap::new()).unwrap();
    let binary = binary_hash().unwrap();
    assert_eq!(binary.len(), 64);
    let identity = of(&binary);
    assert_eq!(identity, of(&binary));
    assert!(identity.model.starts_with("shard 0 "));
    assert!(!identity.chains && identity.batched_prefill && identity.tail.is_none());
    assert_eq!(
        identity.runs[1],
        ("gpu-float".to_string(), "Float".to_string())
    );

    let loaded = case.model.engine_config();
    let mut named = (**loaded).clone();
    named.device.dev = Some("Vulkan7".to_string());
    assert_eq!(engine_line(&named), engine_line(loaded));
    let mut changed = (**loaded).clone();
    changed.spec.decode_chain += 1;
    assert_ne!(engine_line(&changed), engine_line(loaded));
}

/// Every setting a saved run is held to reaches its identity: two inputs that differ in one of
/// them alone differ in that one by name.
#[test]
fn each_setting_of_a_case_shows_in_its_identity_by_name() {
    const KEY: &str = "synthetic-f32";
    let mut case = forced::open_case(KEY).expect("synthetic model");
    let runs = [("gpu", Float)];
    let of = |case: &gate::Case, binary: &str, runs: &[(&str, PathClass)], selections| {
        Identity::of(binary, case, runs, selections).expect("identity")
    };
    let base = of(&case, "binary", &runs, BTreeMap::new());
    let differs = |other: &Identity, name: &str| assert_eq!(base.differing(other), [name]);

    differs(&of(&case, "another", &runs, BTreeMap::new()), "test binary");
    let selections = BTreeMap::from([("INFR_TOL_ONLY".to_string(), "gpu".to_string())]);
    differs(
        &of(&case, "binary", &runs, selections),
        "INFR_TOL_* selections",
    );
    for other in [("gpu-float", Float), ("gpu", Int8)] {
        differs(
            &of(&case, "binary", &[other], BTreeMap::new()),
            "configurations",
        );
    }

    // A setting added to a case does not compile here until it has its line below.
    let gate::Case {
        model: _,
        prompts: _,
        batched_prefill: _,
        chains: _,
        decode_refusal: _,
        chat_prompt: _,
        tail: _,
        deep_emulate: _,
        emulated_prompts: _,
        denoise: _,
        emulated_only: _,
    } = &*case;
    type Change = fn(&mut gate::Case);
    let changes: [(&str, Change); 10] = [
        ("prompts", |c| c.prompts[0][0] ^= 1),
        ("batched prefill", |c| {
            c.batched_prefill = !c.batched_prefill
        }),
        ("chained decode", |c| c.chains = !c.chains),
        ("decode refusal", |c| c.decode_refusal = Some("Mla")),
        ("prompts", |c| c.chat_prompt = Some(vec![1])),
        ("tail", |c| c.tail = Some(1)),
        ("deep emulation", |c| c.deep_emulate = !c.deep_emulate),
        ("emulated prompts", |c| {
            c.emulated_prompts = EmulatedPrompts::Only {
                indices: &[0],
                why: "a test",
            }
        }),
        ("denoise", |c| {
            c.denoise.push(infr_llama::seam::DenoiseStep {
                canvas_tokens: vec![0],
                temp_inv: 1.0,
            })
        }),
        ("emulated only", |c| c.emulated_only = !c.emulated_only),
    ];
    for (name, change) in changes {
        let mut other = forced::open_case(KEY).expect("synthetic model");
        change(&mut other);
        differs(&of(&other, "binary", &runs, BTreeMap::new()), name);
    }

    let mut scaled = forced::open_case_scaled(KEY, Some(("blk.1.ffn_down.weight", 1.02)))
        .expect("synthetic model");
    std::mem::swap(&mut case.model, &mut scaled.model);
    differs(&of(&case, "binary", &runs, BTreeMap::new()), "model");
    std::mem::swap(&mut case.model, &mut scaled.model);

    let mut config = (**case.model.engine_config()).clone();
    config.spec.decode_chain += 1;
    let path = case.model.gguf().shard_handles()[0].path.to_path_buf();
    case.model = SeamModel::load_with(&path, None, Arc::new(config)).expect("load again");
    differs(
        &of(&case, "binary", &runs, BTreeMap::new()),
        "engine configuration",
    );
}

#[test]
fn a_saved_file_of_another_length_is_refused_before_it_is_read() {
    let root = Root::new("saved-length");
    let store = Store::new(&root.0, "run", "case").unwrap();
    let record = store.dir().join("record-00000.tolrun");
    for longer in [true, false] {
        saved_ctx(&store, 100, &ctx_of_100());
        let mut data = std::fs::read(&record).unwrap();
        let saved = data.len();
        if longer {
            data.push(0);
        } else {
            data.pop();
        }
        std::fs::write(&record, &data).unwrap();
        let e = refusal(&store, &identity(), None);
        let want = format!("holds {} bytes where the run saved {saved}", data.len());
        assert!(e.ends_with(&want), "{e}");
    }
}

#[test]
fn a_manifest_past_its_cap_is_refused_before_it_is_read() {
    let root = Root::new("saved-manifest-cap");
    let store = Store::new(&root.0, "run", "case").unwrap();
    saved_ctx(&store, 100, &ctx_of_100());
    std::fs::File::options()
        .write(true)
        .open(store.dir().join("manifest.tolrun"))
        .unwrap()
        .set_len(MANIFEST_MAX_BYTES + 1)
        .unwrap();
    let e = refusal(&store, &identity(), None);
    let want = format!("past the {MANIFEST_MAX_BYTES} a manifest may");
    assert!(e.contains(&want), "{e}");
    let line = store.removes(&store.lock().unwrap());
    let line = line.expect("an unscored case");
    assert!(line.contains("damaged manifest does not say"), "{line}");
}

#[test]
fn a_manifest_past_its_cap_is_not_written() {
    let root = Root::new("saved-manifest-write-cap");
    let store = Store::new(&root.0, "run", "case")
        .unwrap()
        .manifest_capped(100);
    let e = failure(store.skip(
        store.discard().unwrap(),
        identity(),
        card(),
        "commit",
        "no room",
    ));
    assert!(e.contains("past the 100 a manifest may"), "{e}");
    assert!(!store.dir().join("manifest.tolrun").exists(), "written");
}

/// A device whose KV context grows with every question.
struct Rising(Cell<usize>);

impl Device for Rising {
    fn granted_ctx(&self, _: &CtxCall) -> Result<usize> {
        self.0.set(self.0.get() + 1);
        Ok(self.0.get())
    }

    fn forced(&self, _: &ForcedCall) -> Result<ForcedLogits> {
        anyhow::bail!("no runs")
    }

    fn driver(&self, _: &DriverCall) -> Result<ForcedLogits> {
        anyhow::bail!("no runs")
    }

    fn tail(&self, _: &TailCall) -> Result<GreedyTail> {
        anyhow::bail!("no runs")
    }
}

/// A call made twice is answered as the device answered it: in that order.
#[test]
fn answers_to_one_call_come_back_in_the_order_given() {
    let root = Root::new("saved-order");
    let store = Store::new(&root.0, "run", "case").unwrap();
    let call = ctx_of_100();
    let device = Rising(Cell::new(100));
    let recorder = store.record(store.discard().unwrap(), &device).unwrap();
    for _ in 0..2 {
        recorder.granted_ctx(&call).unwrap();
    }
    recorder.finish(identity(), card(), "commit").unwrap();
    let saved = ready(&store);
    let answers = [0, 1].map(|_| saved.granted_ctx(&call).unwrap());
    assert_eq!(answers, [101, 102]);
}

/// A record that is there and cannot be looked at is reported as that, and not as missing.
#[cfg(unix)]
#[test]
fn a_record_that_cannot_be_looked_at_is_not_called_missing() {
    let root = Root::new("saved-unlookable");
    let store = Store::new(&root.0, "run", "case").unwrap();
    saved_ctx(&store, 100, &ctx_of_100());
    let record = store.dir().join("record-00000.tolrun");
    std::fs::remove_file(&record).unwrap();
    // A link to itself: looking through it fails, and not for want of a file.
    std::os::unix::fs::symlink(&record, &record).unwrap();
    let e = refusal(&store, &identity(), None);
    let want = format!("look at {}", record.display());
    assert!(e.contains(&want) && !e.contains("is missing"), "{e}");
}

/// A manifest that is there and cannot be looked at is reported as that, and not as no run.
#[cfg(unix)]
#[test]
fn a_manifest_that_cannot_be_looked_at_is_not_called_absent() {
    let root = Root::new("saved-unlookable-manifest");
    let store = Store::new(&root.0, "run", "case").unwrap();
    saved_ctx(&store, 100, &ctx_of_100());
    let manifest = store.dir().join("manifest.tolrun");
    std::fs::remove_file(&manifest).unwrap();
    std::os::unix::fs::symlink(&manifest, &manifest).unwrap();
    let e = refusal(&store, &identity(), None);
    let want = format!("look at {}", manifest.display());
    assert!(e.contains(&want) && !e.contains("no saved run"), "{e}");
}
