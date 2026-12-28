//! The gate in three steps, so that a graphics card is held only while it is used
//! (`docs/testing/gpu-tolerance.md`, "In three steps"): `prepare` computes the CPU references
//! that no device run decides, `run` saves what the device answers, and `score` judges what was
//! saved, on no device. With `INFR_TOL_STEP` unset the gate runs in one step, through the same
//! functions.

use super::device::{Fault, StandIn};
use super::forced::step::{Split, Step, left_in, parse_split, refuse_a_device, split};
use super::forced::{self, CacheChoice, Case, Measurement, NotScored};
use super::oracle::Root;
use super::saved::{self, Card, Held, Identity, Loaded, Saved, Store};
use infr_llama::seam::ForcedOn;
use infr_llama::tolerance::PathClass::{self, Float};
use infr_llama::tolerance::gate::{self, Device as _};
use infr_llama::tolerance::oracle::{Mode, RefCache};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime};

/// The directory under the user cache directory the saved runs live in.
const ROOT_NAME: &str = "tolerance-runs";

/// [`forced::gate`], in the step the environment asks for.
pub fn gate(key: &str) {
    let mut unscored = NotScored::default();
    match split() {
        None => forced::gate(key, &mut unscored),
        Some(split) => Subject::seam(key).take(&split, &mut unscored),
    }
}

/// [`forced::gate_deep`], in the step the environment asks for.
pub fn gate_deep(key: &str) {
    let mut unscored = NotScored::default();
    match split() {
        None => forced::gate_deep(key, &mut unscored),
        Some(split) => Subject::deep(key).take(&split, &mut unscored),
    }
}

/// [`forced::measure`], in the step the environment asks for.
pub fn measure(key: &str) {
    match split() {
        None => forced::measure(key),
        Some(split) => {
            // Only `run` opens a device; the others price the host's memory without one.
            let integrated = || split.step == Step::Run && forced::integrated_device();
            measure_step(&split, key, &root(), || Measurement::open(key, integrated));
        }
    }
}

fn root() -> PathBuf {
    infr_plat::paths::cache_dir()
        .expect("no home directory to keep the saved runs under")
        .join(ROOT_NAME)
}

fn store(root: &Path, split: &Split, case: &str) -> Store {
    Store::new(root, &split.run, case).unwrap_or_else(|e| panic!("{e:#}"))
}

/// Every `INFR_TOL_*` variable that changes what a case runs or how it is judged, which a saved
/// run and its scorer have to agree on. Those left out say which step this is, where references
/// are cached and which cases a measurement takes.
fn selections() -> BTreeMap<String, String> {
    selections_of(std::env::vars_os())
}

/// [`selections`] out of the variables `vars`.
fn selections_of(vars: impl Iterator<Item = (OsString, OsString)>) -> BTreeMap<String, String> {
    vars.filter_map(|(name, value)| {
        // In two cuts: the config guard reads the two prefixes written together as a variable's
        // name.
        let name = name.into_string().ok()?;
        let rest = name.strip_prefix("INFR_")?.strip_prefix("TOL_")?;
        (!["STEP", "RUN", "REFCACHE", "MODELS"].contains(&rest))
            .then(|| (name.clone(), value.to_string_lossy().into_owned()))
    })
    .collect()
}

/// The commit a run was made at, for a reader: the test binary's hash is what is compared.
fn commit() -> String {
    let mut git = Command::new("git");
    git.args(["-C", env!("CARGO_MANIFEST_DIR"), "rev-parse", "HEAD"])
        .stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        /// `CREATE_NO_WINDOW` from Win32 process-creation flags.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        git.creation_flags(CREATE_NO_WINDOW);
    }
    git.output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map_or_else(|| "unknown".to_string(), |s| s.trim().to_string())
}

/// The closing line of a step that passes and fails nothing: the test itself ends as any other
/// that did not panic.
fn not_judged(split: &Split, shown: &str, what: &str) {
    eprintln!(
        "NOT JUDGED: {shown} {what} ({:?} step of the saved run {}); only the `score` step \
         passes or fails it",
        split.step, split.run
    );
}

fn card(checked: &forced::Checked) -> Card {
    Card {
        name: checked.device.clone(),
        dev: checked.dev.clone(),
        driver: checked.facts.driver.clone(),
        driver_version: checked.facts.driver_version,
        device_id: checked.facts.device_id,
        switched: checked.switched,
    }
}

/// How scoring names the card a run was made on.
fn on(card: &Card) -> String {
    format!(
        "{}, driver {} {:#x}",
        card.name,
        card.driver.as_deref().unwrap_or("unknown"),
        card.driver_version
    )
}

/// The reference cache as `run` reads it: stored entries only, so that no reference is computed
/// while the card is held.
fn stored_cache() -> RefCache {
    let choice = forced::env_cache_choice();
    assert!(
        matches!(choice, CacheChoice::Open { .. }),
        "the `run` step reads the CPU references `prepare` stored, and the reference cache is \
         {choice:?}"
    );
    let root = RefCache::default_root().expect("no home directory for the reference cache");
    RefCache::open(&root, Mode::Stored, |l| eprintln!("{l}")).unwrap_or_else(|e| panic!("{e:#}"))
}

/// The device `run` makes its runs on. Without one the step has made none, and fails.
fn device_to_run_on(checked: Option<forced::Checked>) -> forced::Checked {
    checked.expect("the `run` step makes the device's runs, and there is no Vulkan device")
}

/// Save what `device` answers to `ask` as the case of `store`, the references of `reference` read
/// as `prepare` stored them in `cache`. A reason `ask` returns is the case's skip.
fn save(
    store: &Store,
    held: Held,
    (reference, cache): (&gate::Case, &RefCache),
    device: &dyn gate::Device,
    identity: Identity,
    card: Card,
    ask: impl FnOnce(&gate::Reference<'_>, &dyn gate::Device) -> Option<String>,
) -> Option<String> {
    // Ahead of the recording, so that a missing reference saves nothing.
    let reference = gate::Reference::cached(reference, cache)
        .unwrap_or_else(|e| panic!("{e:#} (the `prepare` step stores the references)"));
    let recorder = store
        .record(held, device)
        .unwrap_or_else(|e| panic!("{e:#}"));
    let skipped = ask(&reference, &recorder);
    let commit = commit();
    match &skipped {
        Some(why) => recorder.skip(identity, card, &commit, why),
        None => recorder.finish(identity, card, &commit),
    }
    .unwrap_or_else(|e| panic!("{e:#}"));
    skipped
}

/// Say what the run still holds after a case was scored: a filter that leaves cases out, or a
/// failed one, shows here.
fn note_left(store: &Store, run: &str) {
    let left = store.cases().unwrap_or_else(|e| panic!("{e:#}"));
    if !left.is_empty() {
        eprintln!(
            "note: the saved run {run} still holds {}: not judged unless marked failed",
            left.join(", ")
        );
    }
}

/// `score` found nothing to open for a case (a `skip:` line says why): as nothing could have run
/// it either, that stands, unless the run does hold it.
fn nothing_to_score(store: &Store) {
    assert!(
        !store.dir().exists(),
        "the run holds {}, and this `score` step cannot open it",
        store.dir().display()
    );
}

/// A gate case, shallow or deep.
struct Subject<'a> {
    key: &'a str,
    /// What reads a deep case's settings: a malformed one panics, so it is read only where the
    /// step can end.
    deep: Option<fn() -> forced::DeepSettings>,
    /// Where its saved runs live.
    root: PathBuf,
}

impl<'a> Subject<'a> {
    fn seam(key: &'a str) -> Self {
        Self {
            key,
            deep: None,
            root: root(),
        }
    }

    fn deep(key: &'a str) -> Self {
        Self {
            key,
            deep: Some(forced::deep_settings),
            root: root(),
        }
    }

    /// The saved case's name.
    fn case_name(&self) -> String {
        let kind = if self.deep.is_some() { "deep" } else { "seam" };
        format!("{kind}-{}", self.key)
    }

    fn settings(&self) -> Option<forced::DeepSettings> {
        self.deep.map(|read| read())
    }

    /// How the lines name it.
    fn shown(&self) -> String {
        match self.settings() {
            Some(d) => format!("{} at depth {}", self.key, d.depth),
            None => self.key.to_string(),
        }
    }

    fn open(&self, unscored: &mut NotScored) -> Option<Case> {
        let mut case = unscored.open(self.key)?;
        if let Some(d) = self.settings() {
            forced::apply_deep(self.key, &mut case, &d);
        }
        Some(case)
    }

    fn plan(&self) -> (&'static str, gate::RopeRuns<'static>) {
        let table = forced::table_name(self.key);
        let runs = if self.deep.is_some() {
            gate::deep_runs_for(table)
        } else {
            gate::runs_for(table)
        };
        let runs = runs.unwrap_or_else(|| panic!("no tolerance row for {table}"));
        (table, gate::runs_under_rope(&runs, &forced::env_rope()))
    }

    /// Why the host has no room for this case's references at depth, on no device; `emulates`
    /// where the emulated reference's runs are held beside them.
    fn host_refusal(&self, case: &Case, emulates: bool) -> Option<String> {
        self.deep.as_ref()?;
        forced::deep_host_verdict(
            case,
            false,
            emulates,
            infr_core::hostmem::available_bytes(),
            infr_plat::mem::total(),
        )
        .err()
    }

    fn take(&self, split: &Split, unscored: &mut NotScored) {
        match split.step {
            Step::Prepare => self.prepare(
                split,
                &self.plan().1,
                forced::ref_cache().expect(
                    "`prepare` stores the CPU references, and there is no reference cache here \
                     (CI set, INFR_TOL_REFCACHE=off or clear, or it did not open)",
                ),
                unscored,
            ),
            Step::Run => self.run(split, unscored, |unscored| self.open(unscored)),
            Step::Score => self.score(
                split,
                self.plan(),
                forced::ref_cache(),
                unscored,
                |unscored| self.open(unscored),
            ),
        }
    }

    fn prepare(
        &self,
        split: &Split,
        plan: &gate::RopeRuns<'_>,
        cache: &RefCache,
        unscored: &mut NotScored,
    ) {
        let shown = self.shown();
        let Some(case) = self.open(unscored) else {
            return not_judged(split, &shown, "skipped");
        };
        if let Some(why) = self.host_refusal(&case, false) {
            eprintln!("skip: {} {why}", self.key);
            unscored.record(&shown, None, &why);
            return not_judged(split, &shown, "skipped");
        }
        let reference = forced::reference_case(&case);
        let reference = forced::reference_with_cache(&reference, Some(cache));
        for (name, _) in &plan.runs {
            let config = gate::gpu_config(name).unwrap_or_else(|e| panic!("{e:#}"));
            if let Some(kv) = config.reference_kv {
                for r in &reference.runs {
                    reference
                        .along_kv(r, kv)
                        .unwrap_or_else(|e| panic!("{e:#}"));
                }
            }
        }
        not_judged(split, &shown, "prepared");
    }

    /// Save the device's runs of the case `open` gives.
    fn run(
        &self,
        split: &Split,
        unscored: &mut NotScored,
        open: impl FnOnce(&mut NotScored) -> Option<Case>,
    ) {
        // First, so that no end of this step, a skip or a panic, leaves an older case of the
        // name for `score` to take as its result; and held to the step's end, so that no other
        // run of the name saves one meanwhile.
        let store = store(&self.root, split, &self.case_name());
        let held = store.discard().unwrap_or_else(|e| panic!("{e:#}"));
        let shown = self.shown();
        let limit = if self.deep.is_some() {
            forced::DEEP_GATE_TIMEOUT
        } else {
            forced::GATE_TIMEOUT
        };
        let _guard = forced::watchdog(&format!("the {shown} tolerance case's `run` step"), limit);
        // Ahead of the model's load and the runs: a build may replace the file meanwhile.
        let binary = saved::binary_hash().unwrap_or_else(|e| panic!("{e:#}"));
        saved::sweep(&self.root, SystemTime::now()).unwrap_or_else(|e| panic!("{e:#}"));
        let Some(case) = open(unscored) else {
            return not_judged(split, &shown, "skipped");
        };
        let key = self.key;
        let (_, plan) = self.plan();
        let identity = Identity::of(&binary, &case, &plan.runs, selections())
            .unwrap_or_else(|e| panic!("{e:#}"));
        let checked = if self.deep.is_some() {
            forced::deep_room(&case, 1)
        } else {
            forced::check_room(case.bytes, case.bytes)
        };
        let checked = device_to_run_on(checked);
        if let Err(why) = &checked.room {
            eprintln!("skip: {key} {why}, on {}", checked.device);
            unscored.record(&shown, Some(&checked.device), why);
            store
                .skip(held, identity, card(&checked), &commit(), why)
                .unwrap_or_else(|e| panic!("{e:#}"));
            return not_judged(split, &shown, "skipped");
        }
        unscored.dropped_runs(&shown, &plan);
        let t0 = Instant::now();
        let live = gate::Live {
            model: &case.model,
            on: ForcedOn::Vulkan,
        };
        let skipped = save(
            &store,
            held,
            (&forced::reference_case(&case), &stored_cache()),
            &live,
            identity,
            card(&checked),
            |reference, device| {
                if self.deep.is_some()
                    && let Some(why) = forced::short_context(
                        device,
                        key,
                        &forced::context_calls(&case, &plan.runs),
                    )
                {
                    return Some(why);
                }
                gate::ask_on(device, key, reference, &case, &plan.runs)
                    .unwrap_or_else(|e| panic!("{e:#}"));
                None
            },
        );
        if let Some(why) = skipped {
            eprintln!("skip: {key} {why}, on {}", checked.device);
            unscored.record(&shown, Some(&checked.device), &why);
            return not_judged(split, &shown, "skipped");
        }
        eprintln!(
            "time {shown}: the `run` step {:.1}s on {}",
            t0.elapsed().as_secs_f64(),
            checked.device
        );
        not_judged(split, &shown, "saved");
    }

    /// Judge what `run` saved of the runs of `plan`, the references through `cache`.
    fn score(
        &self,
        split: &Split,
        (table, plan): (&str, gate::RopeRuns<'_>),
        cache: Option<&RefCache>,
        unscored: &mut NotScored,
        open: impl FnOnce(&mut NotScored) -> Option<Case>,
    ) {
        let binary = saved::binary_hash().unwrap_or_else(|e| panic!("{e:#}"));
        let store = store(&self.root, split, &self.case_name());
        let Some(case) = open(unscored) else {
            return nothing_to_score(&store);
        };
        let identity = Identity::of(&binary, &case, &plan.runs, selections())
            .unwrap_or_else(|e| panic!("{e:#}"));
        let asked = forced::env_cfg().device.dev;
        let failed = match store
            .load(&identity, asked.as_deref())
            .unwrap_or_else(|e| panic!("{e:#}"))
        {
            // The run's decision, reported and not made again.
            Loaded::Skipped { card, why, held } => {
                eprintln!("skip: {} {why}, on {}", self.key, on(&card));
                unscored.record(&self.shown(), Some(&card.name), &why);
                held.remove().unwrap_or_else(|e| panic!("{e:#}"));
                None
            }
            Loaded::Ready(saved) => self.judge(&case, table, &plan, cache, saved, unscored),
        };
        note_left(&store, &split.run);
        if let Some(why) = failed {
            panic!("{why}");
        }
    }

    fn judge(
        &self,
        case: &Case,
        table: &str,
        plan: &gate::RopeRuns,
        cache: Option<&RefCache>,
        saved: Saved,
        unscored: &mut NotScored,
    ) -> Option<String> {
        let key = self.key;
        let shown = self.shown();
        if let Some(why) = self.host_refusal(case, case.deep_emulate || saved.card.switched) {
            panic!("{key} {why}: the saved run stays, not judged");
        }
        if self.deep.is_some() {
            for call in forced::context_calls(case, &plan.runs) {
                saved
                    .granted_ctx(&call)
                    .unwrap_or_else(|e| panic!("{key}: {e:#}"));
            }
        }
        unscored.dropped_runs(&shown, plan);
        let t0 = Instant::now();
        let reference = forced::reference_case(case);
        let verdict = gate::check_on(
            &saved,
            key,
            table,
            &reference,
            case,
            &plan.runs,
            cache,
            &mut |e| println!("{e}"),
        );
        let failed = match verdict {
            Err(e) => Some(format!("{e:#}")),
            Ok(verdict) => {
                let time = format!(
                    "time {shown}: scored in {:.1}s, run on {}",
                    t0.elapsed().as_secs_f64(),
                    on(&saved.card)
                );
                forced::report_check(&verdict, &time);
                forced::failure(&shown, &verdict)
            }
        };
        match &failed {
            Some(why) => saved
                .held
                .keep_failed()
                .unwrap_or_else(|e| panic!("{e:#}, after: {why}")),
            None => saved.held.remove().unwrap_or_else(|e| panic!("{e:#}")),
        }
        failed
    }
}

/// [`forced::measure`] in one step of a saved run. It gates nothing, so a case that is read
/// whole is removed by `score`.
fn measure_step(split: &Split, key: &str, root: &Path, open: impl FnOnce() -> Option<Measurement>) {
    let shown = format!("the {key} measurement");
    let store = store(root, split, &format!("measure-{key}"));
    // As a gate case's `run` does.
    let held =
        (split.step == Step::Run).then(|| store.discard().unwrap_or_else(|e| panic!("{e:#}")));
    let binary = saved::binary_hash().unwrap_or_else(|e| panic!("{e:#}"));
    let Some(measurement) = open() else {
        return match split.step {
            Step::Score => nothing_to_score(&store),
            Step::Prepare | Step::Run => not_judged(split, &shown, "skipped"),
        };
    };
    let identity = || {
        Identity::of(&binary, &measurement.case, &[], selections())
            .unwrap_or_else(|e| panic!("{e:#}"))
    };
    match split.step {
        Step::Prepare => {
            let cache = forced::ref_cache().expect(
                "`prepare` stores the CPU references, and there is no reference cache here",
            );
            let reference = forced::reference_with_cache(&measurement.ref_case, Some(cache));
            measurement.prepare(&reference);
            not_judged(split, &shown, "prepared");
        }
        Step::Run => {
            saved::sweep(root, SystemTime::now()).unwrap_or_else(|e| panic!("{e:#}"));
            let identity = identity();
            let case = &measurement.case;
            let checked = device_to_run_on(forced::check_room(case.bytes, case.bytes));
            save(
                &store,
                held.expect("the `run` step holds its case"),
                (&measurement.ref_case, &stored_cache()),
                &measurement.live(),
                identity,
                card(&checked),
                |reference, device| {
                    measurement.ask(reference, device);
                    None
                },
            );
            not_judged(split, &shown, "saved");
        }
        Step::Score => {
            let asked = forced::env_cfg().device.dev;
            let Loaded::Ready(saved) = store
                .load(&identity(), asked.as_deref())
                .unwrap_or_else(|e| panic!("{e:#}"))
            else {
                panic!("a measurement is saved as skipped, which its `run` step does not do");
            };
            eprintln!("{shown}: run on {}", on(&saved.card));
            let reference =
                forced::reference_with_cache(&measurement.ref_case, forced::ref_cache());
            measurement.score(&reference, &saved, false);
            saved.held.remove().unwrap_or_else(|e| panic!("{e:#}"));
            note_left(&store, &split.run);
        }
    }
}

#[test]
fn a_step_needs_a_known_name_and_a_run() {
    assert_eq!(parse_split(None, None), Ok(None));
    let e = parse_split(None, Some("a")).expect_err("a run with no step");
    assert!(e.contains("TOL_STEP"), "{e}");
    for (name, step) in [
        ("prepare", Step::Prepare),
        ("run", Step::Run),
        ("score", Step::Score),
    ] {
        let split = Split {
            step,
            run: "a".to_string(),
        };
        assert_eq!(
            parse_split(Some(name), Some("a")),
            Ok(Some(split)),
            "{name}"
        );
        let e = parse_split(Some(name), None).expect_err("a step with no run");
        assert!(e.contains("INFR_TOL_RUN"), "{e}");
    }
    for (step, run) in [("", "a"), ("Run", "a"), ("all", "a"), ("run", "../a")] {
        let e = parse_split(Some(step), Some(run)).expect_err("refused");
        assert!(e.contains("TOL_"), "{step} {run}: {e}");
    }
}

/// The variables a saved run is held to are the `INFR_TOL_*` ones that shape a case.
#[test]
fn only_what_shapes_a_case_is_a_selection() {
    let selected = selections_of(
        [
            "INFR_TOL_STEP",
            "INFR_TOL_RUN",
            "INFR_TOL_REFCACHE",
            "INFR_TOL_MODELS",
            "INFR_TOL_DEPTH",
            "INFR_TOL_ONLY",
            "INFR_DEV",
            "HOME",
        ]
        .into_iter()
        .map(|name| (name.into(), "x".into())),
    );
    assert_eq!(
        selected.keys().collect::<Vec<_>>(),
        ["INFR_TOL_DEPTH", "INFR_TOL_ONLY"]
    );
}

const KEY: &str = "synthetic-f32";

/// The runs the stand-in's answers pass: it takes no configuration's KV format.
const RUNS: [(&str, PathClass); 2] = [("gpu", Float), ("gpu-float", Float)];

fn subject(root: &Root) -> Subject<'static> {
    Subject {
        key: KEY,
        deep: None,
        root: root.0.clone(),
    }
}

fn named(step: Step) -> Split {
    Split {
        step,
        run: "test".to_string(),
    }
}

/// A card no `INFR_DEV` in the environment contradicts.
fn stand_in_card() -> Card {
    Card {
        name: "a stand-in".to_string(),
        dev: forced::env_cfg()
            .device
            .dev
            .unwrap_or_else(|| "Vulkan0".to_string()),
        driver: None,
        driver_version: 0,
        device_id: 0,
        switched: false,
    }
}

fn identity_of(case: &gate::Case, runs: &[(&str, PathClass)]) -> Identity {
    let binary = saved::binary_hash().unwrap();
    Identity::of(&binary, case, runs, selections()).unwrap()
}

/// A reference cache of the test's own, opened in `mode`.
fn cache_at(root: &Root, mode: Mode) -> RefCache {
    RefCache::open(&root.0, mode, |_| {}).unwrap()
}

fn score(subject: &Subject, runs: &[(&str, PathClass)]) {
    score_naming(subject, runs, &mut NotScored::default());
}

fn score_naming(subject: &Subject, runs: &[(&str, PathClass)], unscored: &mut NotScored) {
    let plan = gate::RopeRuns {
        runs: runs.to_vec(),
        skipped: Vec::new(),
    };
    subject.score(
        &named(Step::Score),
        (KEY, plan),
        None,
        unscored,
        |unscored| subject.open(unscored),
    );
}

/// `score` judges what a run saved, on no device: a run within its rows passes and is removed,
/// and one outside them fails and stays, marked.
#[test]
fn score_removes_a_sound_run_and_keeps_a_faulty_one() {
    let root = Root::new("steps-score");
    let subject = subject(&root);
    let case = subject
        .open(&mut NotScored::default())
        .expect("synthetic model");
    let store = store(&subject.root, &named(Step::Score), &subject.case_name());
    let record = |fault| {
        let device = StandIn::new(&case, fault);
        let recorder = store.record(store.discard().unwrap(), &device).unwrap();
        let reference = gate::Reference::new(&case).unwrap();
        gate::ask_on(&recorder, KEY, &reference, &case, &RUNS).unwrap();
        let identity = identity_of(&case, &RUNS);
        recorder
            .finish(identity, stand_in_card(), "commit")
            .unwrap();
    };

    record(Fault::None);
    score(&subject, &RUNS);
    assert_eq!(store.cases().unwrap(), Vec::<String>::new());

    record(Fault::Forced);
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| score(&subject, &RUNS)))
        .expect_err("a faulty run scored");
    let why = failed.downcast_ref::<String>().expect("a message");
    assert!(why.contains("decode"), "{why}");
    assert_eq!(store.cases().unwrap(), ["seam-synthetic-f32 (failed)"]);
}

/// A case the run step skipped is saved as that, and `score` reports it and is done with it: it
/// asks no device and decides no skip of its own.
#[test]
fn score_takes_the_run_steps_skip() {
    let root = Root::new("steps-skip");
    let cache = Root::new("steps-skip-cache");
    let subject = subject(&root);
    let case = subject
        .open(&mut NotScored::default())
        .expect("synthetic model");
    let store = store(&subject.root, &named(Step::Run), &subject.case_name());
    let device = StandIn::new(&case, Fault::None);
    let skipped = save(
        &store,
        store.discard().unwrap(),
        (&forced::reference_case(&case), &cache_at(&cache, Mode::On)),
        &device,
        identity_of(&case, &RUNS),
        stand_in_card(),
        |_, _| Some("no room".to_string()),
    );
    assert_eq!(skipped.as_deref(), Some("no room"));
    assert_eq!(store.cases().unwrap(), ["seam-synthetic-f32"]);
    let lines = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let sink = std::rc::Rc::clone(&lines);
    let mut unscored = NotScored::to(move |line| sink.borrow_mut().push(line.to_string()));
    score_naming(&subject, &RUNS, &mut unscored);
    drop(unscored);
    assert_eq!(
        *lines.borrow(),
        ["NOT SCORED: synthetic-f32 on a stand-in: no room"]
    );
    assert_eq!(store.cases().unwrap(), Vec::<String>::new());
}

/// What `prepare` stores is all that `run` reads, which computes nothing, and all that `score`
/// reads before it emulates.
#[test]
fn prepare_stores_every_reference_no_device_run_decides() {
    let root = Root::new("steps-prepare");
    let cache = Root::new("steps-prepare-cache");
    let subject = subject(&root);
    // The synthetic model's rows name no run in a KV format, so one is added.
    let plan = gate::RopeRuns {
        runs: vec![("gpu", Float), ("gpu-kv-q8", Float)],
        skipped: Vec::new(),
    };
    subject.prepare(
        &named(Step::Prepare),
        &plan,
        &cache_at(&cache, Mode::On),
        &mut NotScored::default(),
    );

    let case = subject
        .open(&mut NotScored::default())
        .expect("synthetic model");
    let stored = cache_at(&cache, Mode::Stored);
    let store = store(&subject.root, &named(Step::Run), &subject.case_name());
    let device = StandIn::new(&case, Fault::None);
    let ref_case = forced::reference_case(&case);
    save(
        &store,
        store.discard().unwrap(),
        (&ref_case, &stored),
        &device,
        identity_of(&case, &plan.runs),
        stand_in_card(),
        |reference, device| {
            gate::ask_on(device, KEY, reference, &case, &plan.runs).unwrap();
            None
        },
    );
    let reference = gate::Reference::cached(&ref_case, &stored).unwrap();
    let kv = gate::gpu_config("gpu-kv-q8").unwrap().reference_kv;
    let kv = kv.expect("a KV format");
    for r in &reference.runs {
        reference.along_kv(r, kv).unwrap();
    }
}

/// The `run` step of a measurement saves every run its `score` step asks for.
#[test]
fn a_measurement_saves_all_it_scores() {
    let root = Root::new("steps-measure");
    let measurement = Measurement::open(KEY, || false).expect("synthetic model");
    let store = store(&root.0, &named(Step::Run), "measure-synthetic-f32");
    let device = StandIn::new(&measurement.case, Fault::None);
    let reference = forced::reference_with_cache(&measurement.ref_case, None);
    let recorder = store.record(store.discard().unwrap(), &device).unwrap();
    measurement.ask(&reference, &recorder);
    let identity = identity_of(&measurement.case, &[]);
    recorder
        .finish(identity.clone(), stand_in_card(), "commit")
        .unwrap();
    let Loaded::Ready(saved) = store.load(&identity, None).unwrap() else {
        panic!("saved as skipped");
    };
    measurement.score(&reference, &saved, false);
}

/// A case the run holds that `score` cannot open was never judged.
#[test]
fn a_held_case_that_cannot_be_opened_fails_the_score() {
    let root = Root::new("steps-unopened");
    let subject = subject(&root);
    let store = store(&subject.root, &named(Step::Score), &subject.case_name());
    nothing_to_score(&store);
    let case = subject
        .open(&mut NotScored::default())
        .expect("synthetic model");
    let identity = identity_of(&case, &RUNS);
    store
        .skip(
            store.discard().unwrap(),
            identity,
            stand_in_card(),
            "commit",
            "no room",
        )
        .unwrap();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| nothing_to_score(&store)))
        .expect_err("a held case passed unopened");
}

/// A shallow case older than the step under test, unscored.
fn hold(store: &Store, case: &gate::Case) {
    let identity = identity_of(case, &RUNS);
    store
        .skip(
            store.discard().unwrap(),
            identity,
            stand_in_card(),
            "commit",
            "an older one",
        )
        .unwrap();
}

/// However a `run` step ends without saving a case, none of its name is left to be scored, and
/// no case of another name or run is touched.
#[test]
fn a_run_step_leaves_no_older_case_of_its_name() {
    let root = Root::new("steps-run-discards");
    let split = named(Step::Run);
    let other_run = Split {
        step: Step::Run,
        run: "another".to_string(),
    };
    let case = subject(&root)
        .open(&mut NotScored::default())
        .expect("synthetic model");
    let shallow = subject(&root);
    let deep = Subject {
        deep: Some(|| forced::DeepSettings {
            depth: 1,
            emulate: false,
        }),
        ..subject(&root)
    };
    let unreadable = Subject {
        deep: Some(|| panic!("a malformed setting")),
        ..subject(&root)
    };
    let measured = format!("measure-{KEY}");
    let skip = |_: &mut NotScored| None;
    let required = |_: &mut NotScored| panic!("no model, and it is required");
    // Each end of a step, the case it is of, and whether it fails the step.
    let ends: [(&str, &str, bool, &dyn Fn()); 7] = [
        ("gate skip", &shallow.case_name(), false, &|| {
            shallow.run(&split, &mut NotScored::default(), skip)
        }),
        ("gate failure", &shallow.case_name(), true, &|| {
            shallow.run(&split, &mut NotScored::default(), required)
        }),
        ("deep skip", &deep.case_name(), false, &|| {
            deep.run(&split, &mut NotScored::default(), skip)
        }),
        ("deep failure", &deep.case_name(), true, &|| {
            deep.run(&split, &mut NotScored::default(), required)
        }),
        ("deep settings", &unreadable.case_name(), true, &|| {
            unreadable.run(&split, &mut NotScored::default(), skip)
        }),
        ("measurement skip", &measured, false, &|| {
            measure_step(&split, KEY, &root.0, || None)
        }),
        ("measurement failure", &measured, true, &|| {
            measure_step(&split, KEY, &root.0, || panic!("required"))
        }),
    ];
    for (end, name, fails, step) in ends {
        let own = store(&root.0, &split, name);
        let beside = store(&root.0, &split, "seam-other");
        let elsewhere = store(&root.0, &other_run, name);
        for held in [&own, &beside, &elsewhere] {
            hold(held, &case);
        }
        // A failed scoring's case goes too: it could be scored again.
        own.lock().unwrap().keep_failed().unwrap();
        let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(step));
        assert_eq!(ended.is_err(), fails, "{end}");
        assert!(!own.dir().exists(), "{end}: the older case is still there");
        assert!(beside.dir().exists(), "{end}: another case was removed");
        assert!(elsewhere.dir().exists(), "{end}: another run's was removed");
    }
}

/// After a `run` step that skipped, `score` skips too while the model is missing, and fails once
/// it is there: nothing was saved for it to judge.
#[test]
fn score_finds_nothing_after_a_run_step_that_skipped() {
    let root = Root::new("steps-after-skip");
    let subject = subject(&root);
    let split = named(Step::Run);
    let case = subject
        .open(&mut NotScored::default())
        .expect("synthetic model");
    let measured = format!("measure-{KEY}");
    for name in [subject.case_name(), measured] {
        hold(&store(&root.0, &split, &name), &case);
    }
    subject.run(&split, &mut NotScored::default(), |_| None);
    measure_step(&split, KEY, &root.0, || None);

    let plan = gate::RopeRuns {
        runs: RUNS.to_vec(),
        skipped: Vec::new(),
    };
    let mut unscored = NotScored::default();
    subject.score(
        &named(Step::Score),
        (KEY, plan),
        None,
        &mut unscored,
        |_| None,
    );
    measure_step(&named(Step::Score), KEY, &root.0, || None);

    let gate = || score(&subject, &RUNS);
    let measurement = || {
        measure_step(&named(Step::Score), KEY, &root.0, || {
            Measurement::open(KEY, || false)
        })
    };
    let scores: [&dyn Fn(); 2] = [&gate, &measurement];
    for scoring in scores {
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(scoring))
            .expect_err("something was there to score");
        let why = failed.downcast_ref::<String>().expect("a message");
        assert!(why.contains("no saved run"), "{why}");
    }
}

/// A `run` step holds its case from the removal to its end: a second one of the name is refused,
/// so none can save a case for `score` to take as the result of a first that then skips.
#[test]
fn a_second_run_of_a_name_is_refused_while_the_first_lasts() {
    let root = Root::new("steps-run-second");
    let subject = subject(&root);
    let split = named(Step::Run);
    let case = subject
        .open(&mut NotScored::default())
        .expect("synthetic model");
    // What a second run of the name gets while the first looks for its model.
    let second = |name: &str| {
        let store = store(&root.0, &split, name);
        match store.discard() {
            Ok(held) => {
                let identity = identity_of(&case, &RUNS);
                store
                    .skip(held, identity, stand_in_card(), "commit", "a second run's")
                    .unwrap();
                "saved".to_string()
            }
            Err(e) => format!("{e:#}"),
        }
    };
    let refused = "is being recorded or scored by another process";

    let name = subject.case_name();
    let mut met = String::new();
    subject.run(&split, &mut NotScored::default(), |_| {
        met = second(&name);
        None
    });
    assert!(met.contains(refused), "{met}");
    assert!(!store(&root.0, &split, &name).dir().exists(), "{name}");

    let name = format!("measure-{KEY}");
    let mut met = String::new();
    measure_step(&split, KEY, &root.0, || {
        met = second(&name);
        None
    });
    assert!(met.contains(refused), "{met}");
    assert!(!store(&root.0, &split, &name).dir().exists(), "{name}");
}

#[test]
#[should_panic(expected = "there is no Vulkan device")]
fn a_run_step_without_a_device_fails() {
    device_to_run_on(None);
}

#[test]
fn a_measurement_of_nothing_is_refused() {
    assert_eq!(forced::measured_prompts(3, Some(&[1])), Ok(vec![1]));
    let e = forced::measured_prompts(3, Some(&[7])).expect_err("no prompt");
    assert!(e.contains("TOL_PROMPTS"), "{e}");
    let only = |name: &str| [name.to_string()];
    assert_eq!(
        forced::measured_configs(Some(&only("gpu"))).map(|c| c.len()),
        Ok(1)
    );
    let e = forced::measured_configs(Some(&only("no-such"))).err();
    assert!(e.is_some_and(|e| e.contains("TOL_ONLY")));
}

#[test]
fn only_the_steps_without_a_device_leave_a_check_to_run() {
    for step in [None, Some(Step::Run)] {
        assert!(!left_in(step), "{step:?}");
        refuse_a_device(step);
    }
    for step in [Some(Step::Prepare), Some(Step::Score)] {
        assert!(left_in(step), "{step:?}");
        std::panic::catch_unwind(|| refuse_a_device(step)).expect_err("a device was allowed");
    }
}

/// The device itself refuses, so that a test without a guard of its own cannot run under
/// `score`.
#[test]
fn the_test_device_is_refused_under_score() {
    const SELF: &str = "steps::the_test_device_is_refused_under_score";
    const CHILD: &str = "device-refusal-child";
    if std::env::var("INFR_TOL_RUN").as_deref() == Ok(CHILD) {
        forced::resident_device_for(KEY, 0);
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let mut cmd = Command::new(exe);
    cmd.args([SELF, "--exact", "--nocapture"])
        .env("INFR_TOL_STEP", "score")
        .env("INFR_TOL_RUN", CHILD)
        .stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        /// `CREATE_NO_WINDOW` from Win32 process-creation flags.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd.output().expect("spawn child test");
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(text.contains("running 1 test"), "{text}");
    assert!(!out.status.success(), "{text}");
    assert!(text.contains("opens no device"), "{text}");
}
