//! The reference cache (`infr_llama::tolerance::oracle`) on synthetic models, in temp directories,
//! with an injected code fingerprint: each input of the key turns a lookup into a miss, the same
//! file at another path is a hit, a cached reference is the computed one bit for bit, and verify
//! and the canary each catch an entry tampered with behind the checksum.

use super::forced::{self, Case};
use infr_core::emulate::order::{Form, Int8Order, Lanes, ReduceOrder, Term};
use infr_core::precision::{
    Acc, Act, DispatchTag, Int8Block, Int8Quant, Int8Variant, MinSum, OpRole, Part, Phase,
    Precision, PrecisionReport, QRound, Round, ScaleType, Weight,
};
use infr_cpu::emulation::{ActEmu, Emulation, LinearEmu, SumOrder};
use infr_llama::seam::{ForcedLogits, ForcedOn, GraphShape, PrefillHead};
use infr_llama::tolerance::gate::{self, EmulatedOutcome, N_DECODE, Reference};
use infr_llama::tolerance::offsets::OffsetPhase;
use infr_llama::tolerance::oracle::{Emulated, Limits, Mode, Oracle, Query, RefCache};
use infr_llama::tolerance::shadow::ShadowVerdict;
use infr_llama::{EngineConfig, SeamModel};
use infr_testkit::gguf::TempGguf;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const FP: &str = "test-fingerprint";

/// A private cache root for one test, removed when dropped.
pub struct Root(pub PathBuf);

impl Root {
    pub fn new(tag: &str) -> Self {
        let d = std::env::temp_dir().join(format!("infr-refcache-it-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        Self(d)
    }
}

impl Drop for Root {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A cache at `root` and the lines it logs.
fn open(root: &Root, fp: &str, mode: Mode) -> (RefCache, Arc<Mutex<Vec<String>>>) {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    let cache = RefCache::open_with(&root.0, fp, mode, Limits::DEFAULT, move |l| {
        sink.lock().unwrap().push(l.to_string())
    })
    .expect("open the cache");
    (cache, lines)
}

/// What the last lookup was: `hit`, `stored` (a miss, computed and written) or `verified`.
fn last(lines: &Mutex<Vec<String>>) -> String {
    let lines = lines.lock().unwrap();
    // A hit's canary logs a line of its own after it.
    let l = lines
        .iter()
        .rev()
        .find(|l| !l.starts_with("refcache canary"))
        .expect("a logged lookup");
    l.split_whitespace().nth(1).expect("an outcome").to_string()
}

fn bits(r: &ForcedLogits) -> Vec<u32> {
    r.logits.iter().map(|x| x.to_bits()).collect()
}

fn path_of(model: &SeamModel) -> PathBuf {
    model.gguf().shard_handles()[0].path.to_path_buf()
}

fn load(path: &Path, cfg: EngineConfig) -> SeamModel {
    SeamModel::load_with(path, None, Arc::new(cfg)).expect("model load")
}

fn synthetic() -> Case {
    forced::open_case("synthetic-f32").expect("synthetic model")
}

/// Every input of the key misses when it alone changes: one byte of the weights, one prompt
/// token, the step count, the KV format pair, the code fingerprint, one config path. A lookup
/// repeated with nothing changed hits, so each miss is the change's.
#[test]
fn reference_cache_misses_on_each_input_of_the_key() {
    let root = Root::new("inputs");
    let case = synthetic();
    let model = &case.model;
    let (cache, lines) = open(&root, FP, Mode::On);
    let oracle = Oracle::new(model, Some(&cache)).unwrap();
    let prompt = case.prompts[0].clone();
    let lookup = |o: &Oracle, q: &Query| {
        o.run(q).expect("a reference run");
        last(&lines)
    };
    let base = Query::greedy(&prompt, N_DECODE);
    assert_eq!(lookup(&oracle, &base), "stored");
    assert_eq!(lookup(&oracle, &base), "hit");

    let mut other = prompt.clone();
    other[3] = (other[3] + 1) % 64;
    assert_eq!(
        lookup(&oracle, &Query::greedy(&other, N_DECODE)),
        "stored",
        "a prompt token"
    );
    assert_eq!(
        lookup(&oracle, &Query::greedy(&prompt, N_DECODE - 1)),
        "stored",
        "the steps"
    );

    let r = forced::forced_reference(model, &prompt, N_DECODE);
    let kv = |pair| Query::along(&r, PrefillHead::All, None, Some(pair));
    assert_eq!(lookup(&oracle, &kv(("q8_0", "q8_0"))), "stored");
    assert_eq!(lookup(&oracle, &kv(("q8_0", "q8_0"))), "hit");
    assert_eq!(
        lookup(&oracle, &kv(("f16", "q4_0"))),
        "stored",
        "the KV pair"
    );
    assert_eq!(
        lookup(&oracle, &kv(("q8_0", "q4_0"))),
        "stored",
        "half the KV pair"
    );

    // One byte of one weight: the middle of a projection's data, its lowest bit.
    let (off, len) = model
        .gguf()
        .tensor_file_range("blk.1.ffn_down.weight")
        .expect("the tensor");
    let mut bytes = std::fs::read(path_of(model)).unwrap();
    bytes[(off + len as u64 / 2) as usize] ^= 1;
    let edited = TempGguf::write_copy(&std::env::temp_dir(), "refcache-byte", &bytes);
    let flipped = load(edited.path(), forced::env_cfg());
    let o = Oracle::new(&flipped, Some(&cache)).unwrap();
    assert_eq!(lookup(&o, &base), "stored", "one weight byte");

    // One config path, here one that leaves the CPU reference's bits alone: a key that missed
    // it would serve the stored run, and only the key can tell.
    let mut cfg = forced::env_cfg();
    cfg.device.ubatch = Some(5);
    let rechunked = load(&path_of(model), cfg);
    let o = Oracle::new(&rechunked, Some(&cache)).unwrap();
    assert_eq!(lookup(&o, &base), "stored", "one config path");

    let (other_build, other_lines) = open(&root, "another-fingerprint", Mode::On);
    let o = Oracle::new(model, Some(&other_build)).unwrap();
    o.run(&base).unwrap();
    assert_eq!(last(&other_lines), "stored", "the code fingerprint");
}

/// On a routed-expert model, forced along a routing: one expert id changed is a miss.
#[test]
fn reference_cache_misses_on_one_routing_id() {
    let root = Root::new("routing");
    let file = TempGguf::write("refcache-moe", &forced::synthetic_moe());
    let case = forced::open_file(file, true, false);
    let (cache, lines) = open(&root, FP, Mode::On);
    let oracle = Oracle::new(&case.model, Some(&cache)).unwrap();
    let r = forced::forced_reference(&case.model, &case.prompts[1], N_DECODE);
    let routing = r.routing.clone().expect("a routed model's routing");
    let along = |route| Query::along(&r, PrefillHead::All, Some(route), None);
    oracle.run(&along(&routing)).unwrap();
    assert_eq!(last(&lines), "stored");
    oracle.run(&along(&routing)).unwrap();
    assert_eq!(last(&lines), "hit");
    let mut moved = routing.clone();
    let at = moved.ids.len() / 2;
    moved.ids[at] = (moved.ids[at] + 1) % moved.n_expert as u32;
    oracle.run(&along(&moved)).unwrap();
    assert_eq!(last(&lines), "stored", "one routing id");
}

/// The same file at another path is the same weights: a hit.
#[test]
fn reference_cache_hits_on_the_same_file_at_another_path() {
    let root = Root::new("moved");
    let case = synthetic();
    let (cache, lines) = open(&root, FP, Mode::On);
    let q = Query::greedy(&case.prompts[1], N_DECODE);
    Oracle::new(&case.model, Some(&cache))
        .unwrap()
        .run(&q)
        .unwrap();
    assert_eq!(last(&lines), "stored");
    let bytes = std::fs::read(path_of(&case.model)).unwrap();
    let copy = TempGguf::write_copy(&std::env::temp_dir(), "refcache-moved", &bytes);
    assert_ne!(copy.path(), path_of(&case.model));
    let moved = load(copy.path(), forced::env_cfg());
    Oracle::new(&moved, Some(&cache)).unwrap().run(&q).unwrap();
    assert_eq!(last(&lines), "hit");
}

/// A reference served from the cache is the computed one, bit for bit, cold and warm, on every
/// prompt and on a KV-format run along it.
#[test]
fn cached_reference_equals_the_computed_one() {
    let root = Root::new("equal");
    let case = synthetic();
    let computed = Reference::new(&case).unwrap();
    let (cache, lines) = open(&root, FP, Mode::On);
    for pass in ["cold", "warm"] {
        let cached = Reference::cached(&case, &cache).unwrap();
        for (a, b) in computed.runs.iter().zip(&cached.runs) {
            assert!(bits(a) == bits(b), "{pass}: the logits differ");
            assert_eq!((&a.seq, &a.positions), (&b.seq, &b.positions), "{pass}");
            assert_eq!(a.prefill_rows, b.prefill_rows, "{pass}");
        }
        let kv = ("q8_0", "q8_0");
        let want = computed.along_kv(&computed.runs[2], kv).unwrap();
        let got = cached.along_kv(&cached.runs[2], kv).unwrap();
        assert!(bits(&want) == bits(&got), "{pass}: the KV run differs");
    }
    let lines = lines.lock().unwrap();
    assert!(
        lines.iter().any(|l| l.starts_with("refcache hit")),
        "{lines:?}"
    );
    assert!(
        lines.iter().any(|l| l.starts_with("refcache canary")),
        "{lines:?}"
    );
}

/// Rewrite the one entry under `cache` with the last logit's top byte flipped, sealed again so
/// the checksum holds: a stale or wrong answer the envelope cannot see. Returns its file name.
fn tamper_the_only_entry(cache: &RefCache) -> String {
    let entries = cache.entries();
    assert_eq!(entries.len(), 1, "{entries:?}");
    tamper(&entries[0])
}

/// [`tamper_the_only_entry`] for the entry at `path`.
fn tamper(path: &Path) -> String {
    let data = std::fs::read(path).unwrap();
    let (magic, key, payload) =
        infr_core::kernel_cache::sealed_parts(&data).expect("a sealed entry");
    let mut payload = payload.to_vec();
    let at = last_logit_top_byte(&payload);
    payload[at] ^= 0x40;
    let sealed = infr_core::kernel_cache::seal(magic, key, &payload).unwrap();
    std::fs::write(path, sealed).unwrap();
    path.file_name().unwrap().to_string_lossy().into_owned()
}

/// Where the last logit's top byte lies in an entry's payload, walked from the front past the
/// vocabulary size, prefill row count and denoise row count, the chunk starts, positions and
/// sequence, each behind its length.
fn last_logit_top_byte(payload: &[u8]) -> usize {
    let len = |at: usize| u64::from_le_bytes(payload[at..at + 8].try_into().unwrap()) as usize;
    let mut at = 24;
    for width in [8, 8, 4] {
        at += 8 + len(at) * width;
    }
    let logits = len(at);
    assert!(logits > 0, "no logit to change");
    at + 8 + logits * 4 - 1
}

/// Store only the shortest prompt's greedy run, then tamper with it.
fn stored_and_tampered(case: &Case, cache: &RefCache) -> String {
    let shortest = case.prompts.iter().min_by_key(|p| p.len()).unwrap();
    Oracle::new(&case.model, Some(cache))
        .unwrap()
        .run(&Query::greedy(shortest, N_DECODE))
        .unwrap();
    tamper_the_only_entry(cache)
}

/// Verify recomputes and fails on a stored entry that differs, naming it.
#[test]
fn verify_catches_a_tampered_entry() {
    let root = Root::new("verify");
    let case = synthetic();
    let (cache, _) = open(&root, FP, Mode::On);
    let name = stored_and_tampered(&case, &cache);
    let (verify, _) = open(&root, FP, Mode::Verify);
    let e = match Reference::cached(&case, &verify) {
        Ok(_) => panic!("verify served a tampered entry"),
        Err(e) => format!("{e:#}"),
    };
    assert!(e.contains("verify") && e.contains(&name), "{e}");
}

/// The canary recomputes the shortest prompt's served run and fails on a difference, naming the
/// entry.
#[test]
fn the_canary_catches_a_tampered_entry() {
    let root = Root::new("canary");
    let case = synthetic();
    let (cache, _) = open(&root, FP, Mode::On);
    let name = stored_and_tampered(&case, &cache);
    let e = match Reference::cached(&case, &cache) {
        Ok(_) => panic!("the canary let a tampered entry through"),
        Err(e) => format!("{e:#}"),
    };
    assert!(e.contains("canary") && e.contains(&name), "{e}");
}

/// A stored-only cache computes nothing: a lookup with no entry is an error naming it, and
/// writes none; a stored entry is served as it is, with no canary, a tampered one among them.
#[test]
fn a_stored_only_cache_computes_and_canaries_nothing() {
    let root = Root::new("stored-only");
    let case = synthetic();
    let (stored, lines) = open(&root, FP, Mode::Stored);
    // An entry is named by its key, so the same lookup stored elsewhere says what it is called.
    let elsewhere = Root::new("stored-only-name");
    let (named, _) = open(&elsewhere, FP, Mode::On);
    Oracle::new(&case.model, Some(&named))
        .unwrap()
        .run(&Query::greedy(&case.prompts[0], N_DECODE))
        .unwrap();
    let missing = named.entries()[0].file_name().unwrap().to_owned();
    let e = match Reference::cached(&case, &stored) {
        Ok(_) => panic!("a missing entry was computed"),
        Err(e) => format!("{e:#}"),
    };
    assert!(
        e.contains("no usable stored entry") && e.contains(&*missing.to_string_lossy()),
        "{e}"
    );
    assert!(stored.entries().is_empty(), "{:?}", stored.entries());

    let (on, _) = open(&root, FP, Mode::On);
    let name = stored_and_tampered(&case, &on);
    let shortest = case.prompts.iter().min_by_key(|p| p.len()).unwrap();
    let oracle = Oracle::new(&case.model, Some(&stored)).unwrap();
    let served = oracle
        .run(&Query::greedy(shortest, N_DECODE))
        .expect("the stored entry");
    assert_eq!(last(&lines), "hit", "{name}");
    assert_eq!(oracle.seconds().computed, 0.0);
    let computed = forced::forced_reference(&case.model, shortest, N_DECODE);
    assert!(bits(&served) != bits(&computed), "the entry was recomputed");
    let lines = lines.lock().unwrap();
    assert!(
        !lines.iter().any(|l| l.starts_with("refcache canary")),
        "{lines:?}"
    );
}

/// A deep case whose short canary prefix is not in the cache canaries the deep entry it was
/// served instead: with only the deep entry stored, and tampered with, the cached reference
/// fails, naming it.
#[test]
fn a_deep_case_canaries_its_deep_entry_without_a_stored_prefix() {
    let root = Root::new("deep-canary");
    let mut case = synthetic();
    case.prompts = vec![case.prompts[2].clone()];
    case.tail = Some(16);
    let (cache, _) = open(&root, FP, Mode::On);
    let ids = &case.prompts[0];
    Oracle::new(&case.model, Some(&cache))
        .unwrap()
        .run(&Query {
            head: case.head(ids),
            ..Query::greedy(ids, N_DECODE)
        })
        .unwrap();
    let name = tamper_the_only_entry(&cache);
    let e = match Reference::cached(&case, &cache) {
        Ok(_) => panic!("a tampered deep entry was served without a canary"),
        Err(e) => format!("{e:#}"),
    };
    assert!(e.contains("canary") && e.contains(&name), "{e}");
}

/// `CI` turns the cache off whatever is asked; unset, it is `on` by default and not asked for;
/// each named mode is asked for; an unknown value is an error naming it.
#[test]
fn the_cache_mode_is_read_from_ci_and_the_variable() {
    use forced::{CacheChoice, cache_choice};
    for setting in [
        None,
        Some("on"),
        Some("verify"),
        Some("clear"),
        Some("bogus"),
    ] {
        assert_eq!(
            cache_choice(true, setting),
            Ok(CacheChoice::Off("CI is set")),
            "{setting:?}"
        );
    }
    let open = |mode, asked| Ok(CacheChoice::Open { mode, asked });
    assert_eq!(cache_choice(false, None), open(Mode::On, false));
    assert_eq!(cache_choice(false, Some("on")), open(Mode::On, true));
    assert_eq!(
        cache_choice(false, Some("verify")),
        open(Mode::Verify, true)
    );
    assert_eq!(
        cache_choice(false, Some("refresh")),
        open(Mode::Refresh, true)
    );
    assert_eq!(
        cache_choice(false, Some("off")),
        Ok(CacheChoice::Off("INFR_TOL_REFCACHE=off"))
    );
    assert_eq!(cache_choice(false, Some("clear")), Ok(CacheChoice::Clear));
    let e = cache_choice(false, Some("bogus")).unwrap_err();
    assert!(e.contains("bogus"), "{e}");
}

/// `INFR_TOL_RESIDENT` defaults to `verify` under `CI` and `on` locally; an explicit setting
/// overrides either default, and an unknown value is an error naming the variable and value.
#[test]
fn the_residency_mode_is_read_from_ci_and_the_variable() {
    use forced::resident_mode;
    use infr_llama::residency::ResidencyMode;
    assert_eq!(resident_mode(false, None), Ok(ResidencyMode::On));
    assert_eq!(resident_mode(true, None), Ok(ResidencyMode::Verify));
    assert_eq!(resident_mode(false, Some("off")), Ok(ResidencyMode::Off));
    assert_eq!(resident_mode(true, Some("off")), Ok(ResidencyMode::Off));
    assert_eq!(resident_mode(false, Some("on")), Ok(ResidencyMode::On));
    assert_eq!(resident_mode(true, Some("on")), Ok(ResidencyMode::On));
    assert_eq!(
        resident_mode(false, Some("verify")),
        Ok(ResidencyMode::Verify)
    );
    let e = resident_mode(false, Some("bogus")).unwrap_err();
    assert!(
        e.contains("INFR_TOL_RESIDENT") && e.contains("bogus"),
        "{e}"
    );
}

/// A cache that did not open fails the run only for a build without a fingerprint whose mode was
/// asked for by name; every other failure runs the gate without the cache.
#[test]
fn only_an_asked_for_cache_without_a_fingerprint_refuses_to_run() {
    use forced::refuse_without_cache;
    assert!(refuse_without_cache(true, false));
    assert!(!refuse_without_cache(false, false));
    assert!(!refuse_without_cache(true, true));
    assert!(!refuse_without_cache(false, true));
}

/// A uniform table rounding every Linear's activations to `act`.
fn rounding_table(act: Round) -> Emulation {
    Emulation::uniform(
        LinearEmu {
            act: ActEmu::Round(act),
            weight: Round::None,
            min: MinSum::None,
        },
        Round::None,
    )
}

fn emulated_by(table: Emulation, shape: GraphShape) -> Emulated {
    Emulated {
        emulation: Arc::new(table),
        shape,
    }
}

/// An emulated reference's entries are its own: another table, another graph shape and the plain
/// reference each miss, the same table hits, and what a hit serves is the computed run bit for
/// bit. A table that differs nowhere the run reads still keys apart from the one it differs from.
#[test]
fn reference_cache_keys_an_emulated_run_by_its_table_and_shape() {
    let root = Root::new("emulated");
    let case = synthetic();
    let (cache, lines) = open(&root, FP, Mode::On);
    let oracle = Oracle::new(&case.model, Some(&cache)).unwrap();
    let r = forced::forced_reference(&case.model, &case.prompts[1], N_DECODE);
    let q = Query::along(&r, PrefillHead::All, None, None);
    let shape = GraphShape::default();
    let f16 = emulated_by(rounding_table(Round::F16), shape);
    let lookup = |e: Option<&Emulated>| {
        let run = match e {
            Some(e) => oracle.run_emulated(&q, e),
            None => oracle.run(&q),
        }
        .expect("a reference run");
        (last(&lines), run)
    };
    let (what, stored) = lookup(Some(&f16));
    assert_eq!(what, "stored");
    let (what, hit) = lookup(Some(&f16));
    assert_eq!(what, "hit");
    assert!(bits(&stored) == bits(&hit), "a hit is not the computed run");
    assert!(
        bits(&stored) != bits(&r),
        "the f16 table left the reference's own logits alone, so the keys below say nothing"
    );
    assert_eq!(
        lookup(Some(&emulated_by(rounding_table(Round::Bf16), shape))).0,
        "stored",
        "another table"
    );
    let rechunked = GraphShape {
        ubatch: Some(5),
        ..shape
    };
    assert_eq!(
        lookup(Some(&emulated_by(rounding_table(Round::F16), rechunked))).0,
        "stored",
        "another graph shape"
    );
    assert_eq!(
        lookup(Some(&emulated_by(rounding_table(Round::F16), shape))).0,
        "hit",
        "an equal table built again"
    );
    let (what, plain) = lookup(None);
    assert_eq!(what, "stored", "the plain reference");
    assert!(bits(&plain) == bits(&r));
}

/// The distance of a run from its emulated reference: a table that rounds nothing leaves the
/// reference's own distance, one that rounds moves it, and a run with no report, a refused one
/// or a deep case is `NotEmulated` with its reason while the evaluation's verdict does not move.
#[test]
fn the_gate_scores_the_emulated_reference_beside_the_f32_one() {
    let case = synthetic();
    let reference = Reference::new(&case).unwrap();
    let r = &reference.runs[1];
    let g = gate::forced(&case.model, ForcedOn::Cpu, |_| {}, r).expect("a forced cpu run");
    let near = (0.05, 0.05);
    let plain = gate::try_score(r, &g, near.0, near.1).unwrap();
    let scored = |table: Emulation| match reference
        .emulated_scored(
            r,
            r,
            &g,
            table,
            None,
            (near.1, near.0, near.0, near.0),
            0.25,
        )
        .expect("an emulated run")
    {
        EmulatedOutcome::Scored { scored, .. } => scored,
        EmulatedOutcome::NotEmulated(why) => panic!("not emulated: {why}"),
    };
    let none = scored(Emulation::uniform(LinearEmu::F32, Round::None));
    assert_eq!(none.decode, plain.decode, "an f32 table is the reference");
    let moved = scored(rounding_table(Round::F16));
    assert_ne!(
        moved.decode.logit_dev.worst.value, none.decode.logit_dev.worst.value,
        "rounding the activations moved nothing"
    );

    let not_emulated = |g: &ForcedLogits| match reference
        .emulated_outcome(r, r, g, None)
        .expect("an outcome")
    {
        EmulatedOutcome::NotEmulated(why) => why,
        EmulatedOutcome::Scored { .. } => panic!("emulated"),
    };
    assert!(g.precision.is_none());
    assert!(not_emulated(&g).contains("no precision"));
    let linear = |prec: Precision| DispatchTag {
        phase: Phase::Decode,
        role: OpRole::Linear,
        op: "Linear",
        graph: 1,
        index: 0,
        part: Part::Whole,
        prec: Some(prec),
        rounds: None,
        kv: None,
        kernel: "k",
        router_row: false,
        order: None,
    };
    let lin = |act| Precision::Linear {
        act,
        weight: Weight::Widened,
        acc: Acc::F32,
    };
    let conflicted = ForcedLogits {
        precision: Some(PrecisionReport::from_tags(
            &[linear(lin(Act::F32)), linear(lin(Act::F16))],
            &[],
            &[],
        )),
        ..g.clone()
    };
    assert!(not_emulated(&conflicted).contains("refused"));

    // The evaluation's verdict is the same with the report on, and every run says why it has
    // no emulated distance.
    let runs = gate::runs_for("synthetic-f32").expect("the synthetic model's row");
    let evaluate = |emulated| {
        let cmp = gate::Comparison {
            key: "synthetic-f32",
            table: "synthetic-f32",
            reference: &reference,
            test: &case,
            on: ForcedOn::CpuReference,
            emulated,
            gate_mode: gate::GateMode::TableWithShadow,
        };
        let mut logged = String::new();
        let e = gate::evaluate_with(&cmp, &runs, |_, _, _, _| {}, &mut |ev| {
            logged.push_str(&ev.to_string())
        })
        .expect("the evaluation ran");
        (e, logged)
    };
    let (off, off_log) = evaluate(false);
    let (on, on_log) = evaluate(true);
    assert_eq!(on.failures, off.failures);
    assert!(off.runs.iter().all(|o| o.emulated.is_empty()));
    assert!(!off_log.contains("emulated reference"));
    for o in &on.runs {
        assert_eq!(o.emulated.len(), case.prompts.len(), "{}", o.name);
        assert!(o.emulated.iter().all(
            |(_, e)| matches!(e, EmulatedOutcome::NotEmulated(w) if w.contains("no precision"))
        ));
    }
    assert!(on_log.contains("no emulated reference"), "{on_log}");
}

/// A stand-in for a GPU run that carries a report: the run `g` with an empty one, which no CPU
/// run can have and which `table` below stands a uniform table in for.
fn with_a_report(g: &ForcedLogits) -> ForcedLogits {
    ForcedLogits {
        precision: Some(PrecisionReport::default()),
        ..g.clone()
    }
}

/// A run that carries a report goes through the emulated reference and its log: the outcome is
/// `Scored` and recorded, the log has the f32 and emulated distances side by side, and the f32
/// reference's own score of the run is what it was without any of it.
#[test]
fn a_run_with_a_report_is_logged_with_both_distances() {
    let case = synthetic();
    let reference = Reference::new(&case).unwrap();
    let r = &reference.runs[1];
    let cpu = gate::forced(&case.model, ForcedOn::Cpu, |_| {}, r).expect("a forced cpu run");
    let g = with_a_report(&cpu);
    let near = (0.05, 0.05);
    let f32_scored = gate::try_score(r, &g, near.0, near.1).unwrap();
    let before = f32_scored.clone();
    let mut logged = String::new();
    let (outcome, shadow_verdict) = reference
        .emulate_and_log(
            "synthetic prompt 1",
            r,
            r,
            &g,
            None,
            &f32_scored,
            |_| Ok(rounding_table(Round::F16)),
            &mut |e| logged.push_str(&e.to_string()),
        )
        .expect("an outcome");
    let EmulatedOutcome::Scored {
        scored: emulated, ..
    } = outcome
    else {
        panic!("not emulated")
    };
    assert_ne!(
        emulated.decode.logit_dev.worst.value, f32_scored.decode.logit_dev.worst.value,
        "the table moved nothing"
    );
    assert!(
        !shadow_verdict.is_not_emulated(),
        "a scored run must produce a shadow verdict: {shadow_verdict:?}"
    );
    for want in ["decode", "KL", "logit dev", "f32", "emulated", "shadow:"] {
        assert!(logged.contains(want), "{want}: {logged}");
    }
    assert_eq!(f32_scored.decode, before.decode);

    // A table the run's graphs do not fit is the emulation's refusal, not a failure of the run.
    let refused = reference
        .emulated_outcome(r, r, &g, None)
        .expect("a refusal is an outcome");
    assert!(
        matches!(&refused, EmulatedOutcome::NotEmulated(why) if why.contains("filed no")),
        "{refused:?}"
    );
}

/// A deep case (`tail.is_some()`) skips its emulated reference by default (`deep_emulate == false`)
/// and runs the full emulated and order-floor path when opted in (`deep_emulate == true`).
#[test]
fn a_deep_case_skips_emulation_by_default_and_scores_when_opted_in() {
    let mut case = synthetic();
    case.prompts = vec![case.prompts[2].clone()];
    case.tail = Some(16);
    assert!(!case.deep_emulate, "deep_emulate must default to false");

    let reference = Reference::new(&case).unwrap();
    let r = &reference.runs[0];
    let head = case.head(&case.prompts[0]);
    let cpu = gate::forced_with(&case.model, ForcedOn::Cpu, |_| {}, head, r)
        .expect("a forced cpu run on the deep tail");
    let g = with_a_report(&cpu);
    let f32_scored = gate::try_score(r, &g, 0.05, 0.05).unwrap();

    // Default (deep_emulate == false): short-circuits to NotEmulated without building a table.
    let skipped = reference
        .emulated_outcome_with(r, r, &g, None, |_| {
            panic!("table callback must not run when deep_emulate is false")
        })
        .expect("skipped deep emulation is an outcome");
    assert!(
        matches!(&skipped, EmulatedOutcome::NotEmulated(why) if why.contains("deep case's emulated run is not made")),
        "{skipped:?}"
    );
    let mut skipped_log = String::new();
    let (skip_out, skip_verdict) = reference
        .emulate_and_log(
            "deep default",
            r,
            r,
            &g,
            None,
            &f32_scored,
            |_| panic!("table callback must not run when deep_emulate is false"),
            &mut |e| skipped_log.push_str(&e.to_string()),
        )
        .expect("skipped deep emulate_and_log");
    assert!(matches!(skip_out, EmulatedOutcome::NotEmulated(_)));
    assert!(skip_verdict.is_not_emulated());
    assert!(
        skipped_log.contains("shadow: NOT_EMULATED"),
        "{skipped_log}"
    );

    // Opted in (deep_emulate == true): invokes the table builder and scores prefill tail + decode
    // with the per-row order floor.
    case.deep_emulate = true;
    let reference = Reference::new(&case).unwrap();
    let r = &reference.runs[0];
    let mut called = false;
    let outcome = reference
        .emulated_outcome_with(r, r, &g, None, |_| {
            called = true;
            Ok(rounding_table(Round::F16))
        })
        .expect("opted-in deep emulation");
    assert!(
        called,
        "table callback was not invoked with deep_emulate=true"
    );
    let EmulatedOutcome::Scored {
        scored,
        offset,
        floor,
        ..
    } = outcome
    else {
        panic!("expected Scored on opted-in deep case, got {outcome:?}");
    };
    assert_eq!(scored.first.positions, 0);
    assert_eq!(scored.prefill.positions, 16);
    assert_eq!(scored.decode.positions, N_DECODE);
    assert_eq!(offset.first.positions, 0);
    assert_eq!(offset.prefill.positions, 16);
    assert_eq!(offset.decode.positions, N_DECODE);
    assert!(floor.phase(OffsetPhase::First).is_empty());
    assert_eq!(floor.phase(OffsetPhase::Prefill).len(), 16);
    assert_eq!(floor.phase(OffsetPhase::Decode).len(), N_DECODE);
    for &(pos, _) in &scored.prefill.kl_rows {
        assert!(
            floor.phase(OffsetPhase::Prefill).contains_key(&pos),
            "missing prefill floor at tail position {pos}"
        );
    }
    for &(pos, _) in &scored.decode.kl_rows {
        assert!(
            floor.phase(OffsetPhase::Decode).contains_key(&pos),
            "missing decode floor at position {pos}"
        );
    }

    let mut logged = String::new();
    let (_, verdict) = reference
        .emulate_and_log(
            "deep opted-in",
            r,
            r,
            &g,
            None,
            &f32_scored,
            |_| Ok(rounding_table(Round::F16)),
            &mut |e| logged.push_str(&e.to_string()),
        )
        .expect("opted-in deep emulate_and_log");
    let (ShadowVerdict::Pass { phases, .. } | ShadowVerdict::Fail { phases, .. }) = &verdict else {
        panic!("expected Pass or Fail shadow verdict on opted-in deep case, got {verdict:?}");
    };
    let phase_names: Vec<OffsetPhase> = phases.iter().map(|p| p.phase).collect();
    assert_eq!(phase_names, vec![OffsetPhase::Prefill, OffsetPhase::Decode]);
    for p in phases {
        assert!(p.floor.active, "{:?}: floor must be active", p.phase);
        assert!(
            p.floor.rows > 0,
            "{:?}: floor must count scored rows",
            p.phase
        );
    }
    assert!(logged.contains("floor_rows: lifted="), "{logged}");
}

/// `Reference::emulated_scored`'s wiring, on a small synthetic model: it runs the table in every
/// order of [`SumOrder::ALL`] (each its own cache entry), scores the GPU run against the
/// `Forward` one only, gives every scored row a floor, and the floor is what the shadow verdict
/// reads.
#[test]
fn the_emulated_reference_runs_every_order_and_its_floor_reaches_the_verdict() {
    let root = Root::new("emulated-floor");
    let case = synthetic();
    let (cache, lines) = open(&root, FP, Mode::On);
    let reference = Reference::cached(&case, &cache).unwrap();
    let r = &reference.runs[1];
    let cpu = gate::forced(&case.model, ForcedOn::Cpu, |_| {}, r).expect("a forced cpu run");
    let g = with_a_report(&cpu);
    let near = (0.05, 0.05, 0.05, 0.05);
    let table = || rounding_table(Round::F16);
    let EmulatedOutcome::Scored { scored, floor, .. } = reference
        .emulated_scored(r, r, &g, table(), None, near, 0.25)
        .expect("an emulated run")
    else {
        panic!("not emulated");
    };

    // Every order was computed under its own key: a lookup of each now hits.
    let steps = r.positions.len() - r.prefill_rows;
    let head = case.head(&r.seq[..r.seq.len() - steps]);
    let q = Query::along(r, head, r.routing.as_ref(), None);
    let oracle = reference.oracle();
    let run_of = |order: SumOrder| {
        let e = emulated_by(table().with_sum_order(order), g.shape);
        let run = oracle.run_emulated(&q, &e).expect("a cached order");
        assert_eq!(last(&lines), "hit", "{order:?} was not computed");
        run
    };
    let runs: Vec<ForcedLogits> = SumOrder::ALL.iter().map(|&o| run_of(o)).collect();
    assert!(
        runs.iter().skip(1).any(|run| bits(run) != bits(&runs[0])),
        "no order moved the logits, so the floor below says nothing"
    );

    // The GPU run is scored against the Forward run alone, not another order.
    let forward = gate::try_score_phases(&runs[0], &g, near.0, near.1, near.2, near.3).unwrap();
    assert_eq!(scored.first, forward.first);
    assert_eq!(scored.prefill, forward.prefill);
    assert_eq!(scored.decode, forward.decode);
    let reversed = gate::try_score_phases(&runs[1], &g, near.0, near.1, near.2, near.3).unwrap();
    assert_ne!(
        scored.decode.kl_rows, reversed.decode.kl_rows,
        "the reversed order scores the same, so the check above cannot tell them apart"
    );

    // Every scored row has a floor, and it is the largest KL over all pairs of the runs, scored
    // here from the runs themselves, and the pair it names is a pair with that KL.
    let mut pairs = Vec::new();
    for (i, a) in runs.iter().enumerate() {
        for (j, b) in runs.iter().enumerate().skip(i + 1) {
            let s = gate::try_score_phases(a, b, near.0, near.1, near.2, near.3).unwrap();
            pairs.push(((SumOrder::ALL[i], SumOrder::ALL[j]), s));
        }
    }
    assert_eq!(
        pairs.len(),
        SumOrder::ALL.len() * (SumOrder::ALL.len() - 1) / 2
    );
    let kl_at = |run: &infr_llama::tolerance::RunScore, pos: usize| {
        run.kl_rows
            .iter()
            .find(|&&(p, _)| p == pos)
            .map(|&(_, kl)| kl)
    };
    let mut rows = 0;
    let mut widest = 0.0f64;
    for (phase, run) in [
        (OffsetPhase::First, &scored.first),
        (OffsetPhase::Prefill, &scored.prefill),
        (OffsetPhase::Decode, &scored.decode),
    ] {
        let of = |s: &gate::Scored| match phase {
            OffsetPhase::First => s.first.clone(),
            OffsetPhase::Prefill => s.prefill.clone(),
            OffsetPhase::Decode => s.decode.clone(),
            OffsetPhase::Denoise => s.denoise.clone(),
        };
        for &(pos, _) in &run.kl_rows {
            let row = floor
                .phase(phase)
                .get(&pos)
                .unwrap_or_else(|| panic!("{phase:?}: no floor at position {pos}"));
            let largest = pairs
                .iter()
                .filter_map(|(_, s)| kl_at(&of(s), pos))
                .fold(0.0f64, f64::max);
            assert_eq!(row.kl, largest, "{phase:?} position {pos}");
            let named = pairs
                .iter()
                .find(|(p, _)| *p == row.pair)
                .unwrap_or_else(|| panic!("{phase:?} position {pos}: unknown pair {:?}", row.pair));
            assert_eq!(
                kl_at(&of(&named.1), pos),
                Some(largest),
                "{phase:?} position {pos}: {:?} did not set the floor",
                row.pair
            );
            widest = widest.max(row.kl);
            rows += 1;
        }
    }
    assert!(
        rows > 0 && widest > 0.0,
        "{rows} rows, widest floor {widest}"
    );

    // The floor is what the verdict reads: its worst-row floor is the outcome's, and the log
    // carries the counts.
    let mut logged = String::new();
    let (outcome, verdict) = reference
        .emulate_and_log(
            "floor wiring",
            r,
            r,
            &g,
            None,
            &forward,
            |_| Ok(table()),
            &mut |e| logged.push_str(&e.to_string()),
        )
        .expect("an emulated run");
    let EmulatedOutcome::Scored { floor, .. } = outcome else {
        panic!("not emulated")
    };
    let (ShadowVerdict::Pass { phases, .. } | ShadowVerdict::Fail { phases, .. }) = &verdict else {
        panic!("{verdict:?}");
    };
    let mut worst_floors = 0;
    for p in phases {
        let at = floor
            .phase(p.phase)
            .get(&p.kl_max_pos)
            .map_or(0.0, |f| f.kl);
        assert_eq!(p.floor.at_worst, at, "{:?}", p.phase);
        assert!(p.floor.rows > 0, "{:?}", p.phase);
        worst_floors += usize::from(at > 0.0);
    }
    assert!(worst_floors > 0, "no phase's worst row has a floor");
    assert!(logged.contains("floor_rows: lifted="), "{logged}");
}

/// What the emulated entry of a cache is not allowed to hide: under verify, an entry that no
/// longer matches what the emulated reference computes fails the run instead of reading as a run
/// that was not emulated.
#[test]
fn a_verify_mismatch_on_an_emulated_entry_fails_the_run() {
    let root = Root::new("emulated-verify");
    let case = synthetic();
    let (cache, _) = open(&root, FP, Mode::On);
    let near = (0.05, 0.05, 0.05, 0.05);
    let table = || rounding_table(Round::F16);
    let reference = Reference::cached(&case, &cache).unwrap();
    let r = &reference.runs[1];
    let g = gate::forced(&case.model, ForcedOn::Cpu, |_| {}, r).expect("a forced cpu run");
    let greedy: Vec<_> = cache.entries();
    reference
        .emulated_scored(r, r, &g, table(), None, near, 0.25)
        .expect("the entry is stored");
    let stored: Vec<_> = cache
        .entries()
        .into_iter()
        .filter(|p| !greedy.contains(p))
        .collect();
    // One entry per summation order.
    assert_eq!(stored.len(), SumOrder::ALL.len(), "{stored:?}");
    for entry in &stored {
        tamper(entry);
    }
    // On, the first served emulated entry is recomputed and compared: the canary fails too.
    let canary = reference.emulated_scored(r, r, &g, table(), None, near, 0.25);
    assert!(
        format!("{:#}", canary.expect_err("a tampered entry was served")).contains("canary"),
        "the canary"
    );
    let (verify, _) = open(&root, FP, Mode::Verify);
    let reference = Reference::cached(&case, &verify).unwrap();
    let e = reference
        .emulated_scored(
            &reference.runs[1],
            &reference.runs[1],
            &g,
            table(),
            None,
            near,
            0.25,
        )
        .expect_err("verify let a tampered emulated entry through");
    assert!(format!("{e:#}").contains("verify"), "{e:#}");
}

/// A run none of whose phases takes the order floor (a quantized KV cache, Int8 on one included)
/// computes the `Forward` reference alone and gets an empty floor, where a float-class or an Int8
/// run on a float KV cache computes every order.
#[test]
fn quantized_kv_runs_compute_no_extra_orders_and_float_or_int8_runs_every_order() {
    let case = synthetic();
    let near = (0.05, 0.05, 0.05, 0.05);
    let table = || rounding_table(Round::F16);
    let int8_tag = |phase| DispatchTag {
        phase,
        role: OpRole::Linear,
        op: "Linear",
        graph: 1,
        index: 0,
        part: Part::Whole,
        prec: Some(Precision::Linear {
            act: Act::Int8 {
                quant: Int8Quant {
                    block: Int8Block::B32,
                    variant: Int8Variant::Plain,
                    scale: ScaleType::F16,
                    rounding: QRound::TiesEven,
                },
                fused: false,
            },
            weight: Weight::Int8Codes {
                min: MinSum::Stored,
            },
            acc: Acc::I32,
        }),
        rounds: None,
        kv: None,
        kernel: "k",
        router_row: false,
        order: None,
    };
    let int8_report = PrecisionReport::from_tags(
        &[int8_tag(Phase::Prefill), int8_tag(Phase::Decode)],
        &[],
        &[],
    );
    // A float Linear in each phase and a q8_0 KV cache write in the prefill.
    let kv8_report = PrecisionReport::from_tags(
        &[
            DispatchTag {
                prec: Some(Precision::Linear {
                    act: Act::F32,
                    weight: Weight::Widened,
                    acc: Acc::F32,
                }),
                ..int8_tag(Phase::Prefill)
            },
            DispatchTag {
                role: OpRole::KvWrite,
                op: "WriteKv",
                index: 99,
                prec: None,
                kv: Some(infr_core::DType::Q8_0),
                kernel: "write_kv",
                ..int8_tag(Phase::Prefill)
            },
            DispatchTag {
                prec: Some(Precision::Linear {
                    act: Act::F32,
                    weight: Weight::Widened,
                    acc: Acc::F32,
                }),
                ..int8_tag(Phase::Decode)
            },
        ],
        &[],
        &[],
    );
    // The same Int8 Linears with a q8_0 KV cache write in the prefill.
    let int8_kv8_report = PrecisionReport::from_tags(
        &[
            int8_tag(Phase::Prefill),
            DispatchTag {
                role: OpRole::KvWrite,
                op: "WriteKv",
                index: 99,
                prec: None,
                kv: Some(infr_core::DType::Q8_0),
                kernel: "write_kv",
                ..int8_tag(Phase::Prefill)
            },
            int8_tag(Phase::Decode),
        ],
        &[],
        &[],
    );
    // (a report, how many emulated entries it stores, whether its floor has rows)
    for (name, report, entries, has_floor) in [
        (
            "float",
            PrecisionReport::default(),
            SumOrder::ALL.len(),
            true,
        ),
        ("int8", int8_report, SumOrder::ALL.len(), true),
        ("kv8", kv8_report, 1, false),
        ("int8 on a kv8 cache", int8_kv8_report, 1, false),
    ] {
        let root = Root::new(&format!("emulated-class-{name}"));
        let (cache, lines) = open(&root, FP, Mode::On);
        let reference = Reference::cached(&case, &cache).unwrap();
        let r = &reference.runs[1];
        let cpu = gate::forced(&case.model, ForcedOn::Cpu, |_| {}, r).expect("a forced cpu run");
        let g = ForcedLogits {
            precision: Some(report),
            ..cpu
        };
        let EmulatedOutcome::Scored { floor, .. } = reference
            .emulated_scored(r, r, &g, table(), None, near, 0.25)
            .expect("an emulated run")
        else {
            panic!("not emulated");
        };
        let stored = lines
            .lock()
            .unwrap()
            .iter()
            .filter(|l| l.starts_with("refcache stored") && l.contains("emulated, "))
            .count();
        assert_eq!(stored, entries, "{name}");
        let rows = floor.phase(OffsetPhase::Prefill).len() + floor.phase(OffsetPhase::Decode).len();
        assert_eq!(rows > 0, has_floor, "{name}: {rows} floor rows");
    }
}

/// Verify checks every order's entry, not only the `Forward` one: with one other order's entry
/// tampered with behind its checksum, a verify run fails, and the same run before the tampering
/// passes.
#[test]
fn verify_fails_on_a_tampered_entry_of_a_non_forward_order() {
    let root = Root::new("emulated-verify-order");
    let case = synthetic();
    let (cache, lines) = open(&root, FP, Mode::On);
    let near = (0.05, 0.05, 0.05, 0.05);
    let table = || rounding_table(Round::F16);
    let reference = Reference::cached(&case, &cache).unwrap();
    let r = &reference.runs[1];
    let g = gate::forced(&case.model, ForcedOn::Cpu, |_| {}, r).expect("a forced cpu run");
    reference
        .emulated_scored(r, r, &g, table(), None, near, 0.25)
        .expect("every order is stored");
    // The emulated entries were stored in `SumOrder::ALL` order, after the greedy ones.
    let stored: Vec<String> = lines
        .lock()
        .unwrap()
        .iter()
        .filter(|l| l.starts_with("refcache stored") && l.contains("emulated, "))
        .map(|l| {
            l.split_whitespace()
                .nth(2)
                .expect("an entry name")
                .to_string()
        })
        .collect();
    assert_eq!(stored.len(), SumOrder::ALL.len(), "{stored:?}");
    let pairwise = SumOrder::ALL
        .iter()
        .position(|&o| o == SumOrder::Pairwise)
        .expect("Pairwise is an order");
    let entry = cache
        .entries()
        .into_iter()
        .find(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy() == stored[pairwise])
        })
        .expect("the Pairwise entry is on disk");

    let verify = |expect_ok: bool| {
        let (cache, _) = open(&root, FP, Mode::Verify);
        let reference = Reference::cached(&case, &cache).unwrap();
        let r = &reference.runs[1];
        let out = reference.emulated_scored(r, r, &g, table(), None, near, 0.25);
        if expect_ok {
            out.expect("an untouched cache verifies");
        } else {
            let e = out.expect_err("verify let a tampered Pairwise entry through");
            assert!(format!("{e:#}").contains("verify"), "{e:#}");
        }
    };
    verify(true);
    tamper(&entry);
    verify(false);
}

/// A uniform int8 table, and the same table computing every Linear in RADV RDNA2's order for
/// Q4_K weights.
fn int8_tables() -> (Emulation, Emulation) {
    let plain = Emulation::uniform(
        LinearEmu {
            act: ActEmu::Int8(Int8Quant {
                block: Int8Block::B32,
                variant: Int8Variant::Plain,
                scale: ScaleType::F16,
                rounding: QRound::TiesEven,
            }),
            weight: Round::None,
            min: MinSum::Stored,
        },
        Round::None,
    );
    let declared = plain.clone().with_uniform_order(ReduceOrder::Int8Lanes {
        order: Int8Order {
            lanes: Lanes::Strided(64),
            term: Term::ScaledThenMinusMin,
        },
        form: Form::MinAfterBothFused,
    });
    (plain, declared)
}

/// A synthetic llama over Q4_K weights whose logits stay finite and small (every norm's gain
/// scaled down), for [`int8_tables`].
fn int8_case(name: &str) -> Case {
    use infr_testkit::gguf::Fill;
    let mut model = forced::synthetic_llama(Fill::Quant(infr_core::DType::Q4K));
    for t in model
        .tensors
        .iter_mut()
        .filter(|t| t.name.ends_with("norm.weight"))
    {
        t.fill = Fill::Exact(t.values().iter().map(|v| v * 1.0e-2).collect());
    }
    forced::open_file(TempGguf::write(name, &model), true, true)
}

/// The run a declared table computes is the first emulated reference an oracle serves, so it is
/// the one the canary recomputes: the entry that decides the verdict. With that entry alone
/// tampered with behind its checksum, the canary fails.
#[test]
fn the_canary_recomputes_the_computed_reference() {
    let root = Root::new("emulated-declared-canary");
    let case = int8_case("tolerance-emu-canary");
    let (cache, _) = open(&root, FP, Mode::On);
    let near = (0.05, 0.05, 0.05, 0.05);
    let (plain_table, declared_table) = int8_tables();
    let reference = Reference::cached(&case, &cache).unwrap();
    let r = &reference.runs[1];
    let cpu = gate::forced(&case.model, ForcedOn::Cpu, |_| {}, r).expect("a forced cpu run");
    let g = with_a_report(&cpu);
    let scored = |reference: &Reference<'_>, table: &Emulation| {
        let r = &reference.runs[1];
        reference.emulated_scored(r, r, &g, table.clone(), None, near, 0.25)
    };
    // The floor's entries are the ones an undeclared table stores, so the declared table adds
    // the computed one alone.
    scored(&reference, &plain_table).expect("the floor's entries");
    let before = cache.entries();
    scored(&reference, &declared_table).expect("the computed entry");
    let added: Vec<_> = cache
        .entries()
        .into_iter()
        .filter(|e| !before.contains(e))
        .collect();
    let [computed] = &added[..] else {
        panic!("not one computed entry: {added:?}");
    };
    let name = tamper(computed);
    let (cache, _) = open(&root, FP, Mode::On);
    let reference = Reference::cached(&case, &cache).unwrap();
    let e =
        scored(&reference, &declared_table).expect_err("the canary let a tampered entry through");
    let e = format!("{e:#}");
    assert!(e.contains("canary") && e.contains(&name), "{e}");
}

/// A table that computes in a declared order is scored against that run, while its floor is the
/// six f32 orders', bit for bit what the table without the order gives. A table without one
/// makes the six runs and no seventh. Where no floor is taken, only the scored reference runs, and
/// beside it the f32 `Forward` where the scored one computes in an order.
#[test]
fn a_declared_order_moves_the_scored_reference_and_not_the_floor() {
    let case = int8_case("tolerance-emu-declared");
    let near = (0.05, 0.05, 0.05, 0.05);
    let (plain_table, declared_table) = int8_tables();
    // The emulated lookups, computed or served, and the outcome.
    let scored_with = |table: &Emulation, floored: bool, tag: &str| {
        let root = Root::new(&format!("emulated-declared-{tag}"));
        let (cache, lines) = open(&root, FP, Mode::On);
        let reference = Reference::cached(&case, &cache).unwrap();
        let r = &reference.runs[1];
        let cpu = gate::forced(&case.model, ForcedOn::Cpu, |_| {}, r).expect("a forced cpu run");
        let g = if floored {
            with_a_report(&cpu)
        } else {
            let kv = DispatchTag {
                phase: Phase::Prefill,
                role: OpRole::KvWrite,
                op: "WriteKv",
                graph: 1,
                index: 99,
                part: Part::Whole,
                prec: None,
                rounds: None,
                kv: Some(infr_core::DType::Q8_0),
                kernel: "write_kv",
                router_row: false,
                order: None,
            };
            ForcedLogits {
                precision: Some(PrecisionReport::from_tags(&[kv], &[], &[])),
                ..cpu
            }
        };
        let outcome = reference
            .emulated_scored(r, r, &g, table.clone(), None, near, 0.25)
            .expect("an emulated run");
        let lookups = lines
            .lock()
            .unwrap()
            .iter()
            .filter(|l| !l.starts_with("refcache canary") && l.contains("emulated, "))
            .count();
        let EmulatedOutcome::Scored {
            scored,
            offset,
            f32_offset,
            floor,
            ..
        } = outcome
        else {
            panic!("not emulated");
        };
        // The declared table's own run, scored here.
        let shape = g.shape;
        let steps = r.positions.len() - r.prefill_rows;
        let head = case.head(&r.seq[..r.seq.len() - steps]);
        let q = Query::along(r, head, r.routing.as_ref(), None);
        let own = reference
            .oracle()
            .run_emulated(&q, &emulated_by(table.clone(), shape))
            .expect("the table's run");
        let against_gpu = gate::try_score_phases(&own, &g, near.0, near.1, near.2, near.3).unwrap();
        let against_f32 = gate::try_score_phases(r, &own, near.0, near.1, near.2, near.3).unwrap();
        assert_eq!(scored.prefill, against_gpu.prefill, "{tag}");
        assert_eq!(scored.decode, against_gpu.decode, "{tag}");
        assert_eq!(offset.prefill, against_f32.prefill, "{tag}");
        assert_eq!(offset.decode, against_f32.decode, "{tag}");
        (lookups, scored, offset, f32_offset, floor)
    };
    let (plain_runs, plain, plain_offset, none, plain_floor) =
        scored_with(&plain_table, true, "plain");
    let (declared_runs, declared, _, f32_offset, declared_floor) =
        scored_with(&declared_table, true, "declared");
    // A declared run also has the offset an undeclared one has, to the f32 `Forward`.
    assert!(none.is_none(), "one reference, one offset");
    let f32_offset = f32_offset.expect("the f32 Forward's offset");
    assert_eq!(f32_offset.prefill, plain_offset.prefill);
    assert_eq!(f32_offset.decode, plain_offset.decode);
    assert_eq!(plain_runs, SumOrder::ALL.len(), "no seventh run");
    assert_eq!(declared_runs, SumOrder::ALL.len() + 1);
    assert_eq!(declared_floor, plain_floor);
    assert!(
        declared_floor
            .phase(OffsetPhase::Decode)
            .values()
            .any(|f| f.kl > 0.0 && f.kl.is_finite()),
        "a floor of zeros or infinities would match any other"
    );
    assert_ne!(
        declared.decode.kl_rows, plain.decode.kl_rows,
        "both references score the run alike, so the checks above tell them apart nowhere"
    );
    let (runs, _, _, f32_offset, floor) = scored_with(&declared_table, false, "unfloored");
    assert_eq!(
        runs, 2,
        "no floor: the scored reference and the f32 Forward"
    );
    assert_eq!(f32_offset.map(|o| o.decode), Some(plain_offset.decode));
    let (runs, ..) = scored_with(&plain_table, false, "unfloored-plain");
    assert_eq!(runs, 1, "no floor and no order: the scored reference alone");
    assert!(floor.phase(OffsetPhase::Decode).is_empty());
}

/// [`forced::synthetic_llama`] as a qwen3 (the arch that takes run-time YaRN): the keys under
/// `qwen3.`, and the per-head q/k norms every qwen3 layer carries.
pub fn synthetic_qwen3() -> infr_testkit::gguf::SyntheticModel {
    use infr_testkit::gguf::{Fill, Meta, TensorSpec};
    let mut m = forced::synthetic_llama(Fill::Rand(0.0));
    for (k, v) in &mut m.meta {
        if let Some(rest) = k.strip_prefix("llama.") {
            *k = format!("qwen3.{rest}");
        } else if k == "general.architecture" {
            *v = Meta::Str("qwen3".to_string());
        }
    }
    // The synthetic llama's head width, `NE / N_HEAD`.
    for l in 0..2 {
        for n in ["attn_q_norm", "attn_k_norm"] {
            m.tensors.push(TensorSpec::new(
                format!("blk.{l}.{n}.weight"),
                vec![64],
                Fill::Gain,
            ));
        }
    }
    m
}

/// The rope is part of the reference's key: a reference computed under run-time YaRN is never
/// served to an unscaled run, nor the reverse, and an entry stays valid for the rope that made
/// it.
#[test]
fn reference_cache_keys_on_the_rope_opt_in() {
    let root = Root::new("rope");
    let file = TempGguf::write("refcache-rope", &synthetic_qwen3());
    let (cache, lines) = open(&root, FP, Mode::On);
    let yarn = infr_core::config::RopeCfg {
        scaling: infr_core::config::RopeScaling::Yarn,
        scale: Some(4.0),
        yarn_orig_ctx: Some(128),
    };
    let model_with = |rope| load(file.path(), forced::reference_engine_config(rope));
    let plain = model_with(infr_core::config::RopeCfg::default());
    let scaled = model_with(yarn);
    let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % 64).collect();
    let q = Query::greedy(&prompt, 4);
    let lookup = |model: &SeamModel| {
        Oracle::new(model, Some(&cache)).unwrap().run(&q).unwrap();
        last(&lines)
    };
    assert_eq!(lookup(&plain), "stored");
    assert_eq!(lookup(&plain), "hit");
    assert_eq!(lookup(&scaled), "stored", "the YaRN run must not hit");
    assert_eq!(lookup(&scaled), "hit");
    assert_eq!(lookup(&plain), "hit", "the default rope's entry is intact");
}

/// The reference loads under the shipped defaults plus the rope and nothing else: with the
/// default rope it is exactly `EngineConfig::default()`, and a rope request changes only
/// `rope`.
#[test]
fn the_reference_config_is_the_defaults_plus_the_rope() {
    let default = EngineConfig::default();
    let same = forced::reference_engine_config(infr_core::config::RopeCfg::default());
    assert_eq!(format!("{same:?}"), format!("{default:?}"));
    let yarn = infr_core::config::RopeCfg {
        scaling: infr_core::config::RopeScaling::Yarn,
        scale: Some(4.0),
        yarn_orig_ctx: None,
    };
    let scaled = forced::reference_engine_config(yarn.clone());
    assert_eq!(scaled.rope, yarn);
    let back = EngineConfig {
        rope: infr_core::config::RopeCfg::default(),
        ..scaled
    };
    assert_eq!(format!("{back:?}"), format!("{default:?}"));
}

/// `forced::measure`'s reference path keys both main prompts and `reference_kv` runs identically
/// to `forced::gate`, hits on a warm cache (both for all prompts and for a prompt subset), and
/// accounts for KV reference compute and cache-read timing in both the per-config deltas and the
/// oracle summary lines.
#[test]
fn measure_reference_cache_shares_keys_with_gate_and_accounts_for_kv_time() {
    let root = Root::new("measure-shallow");
    let case = synthetic();
    let (cache, lines) = open(&root, FP, Mode::On);

    // 1. Populate the cache through `gate`'s own path (main prompts + one KV pair).
    let gate_case = forced::reference_case(&case);
    let gate_ref = Reference::cached(&gate_case, &cache).expect("gate reference");
    let kv_q8 = ("q8_0", "q8_0");
    let gate_kv = gate_ref
        .along_kv(&gate_ref.runs[2], kv_q8)
        .expect("gate kv reference");
    let after_gate = lines.lock().unwrap().len();

    // 2. Run `measure`'s path on the same cache: every main prompt and the stored KV pair must hit
    //    with zero new `stored` entries, and match `gate`'s logits bit for bit.
    let selected = forced::selected_prompts(case.prompts.len(), None);
    assert_eq!(selected, vec![0, 1, 2]);
    let measure_case = forced::measure_reference_case(&case, &selected);
    let measure_ref = forced::reference_with_cache(&measure_case, Some(&cache));
    for (a, b) in gate_ref.runs.iter().zip(&measure_ref.runs) {
        assert!(bits(a) == bits(b), "measure main ref differs from gate");
    }
    let (kv_hit, kv_hit_computed, kv_hit_read) =
        forced::measure_kv_reference(&measure_ref, &measure_ref.runs[2], Some(kv_q8));
    let kv_hit = kv_hit.expect("kv reference returned");
    assert!(
        bits(&gate_kv) == bits(&kv_hit),
        "measure kv ref differs from gate"
    );
    assert_eq!(
        kv_hit_computed, 0.0,
        "a cached KV reference hit must not report compute time"
    );
    assert!(
        kv_hit_read >= 0.0,
        "a cached KV reference hit must record read time"
    );
    {
        let log = lines.lock().unwrap();
        let warm_slice = &log[after_gate..];
        assert!(
            !warm_slice.iter().any(|l| l.starts_with("refcache stored")),
            "measure missed entries stored by gate: {warm_slice:?}"
        );
        assert!(
            warm_slice.iter().any(|l| l.starts_with("refcache hit")),
            "expected cache hits: {warm_slice:?}"
        );
        assert!(
            warm_slice.iter().any(|l| l.starts_with("refcache canary")),
            "expected canary on warm measure: {warm_slice:?}"
        );
    }

    // 3. A cold KV pair through `measure_kv_reference` computes, stores, and credits compute time;
    //    a second lookup of that same KV pair hits and adds zero compute time.
    let kv_q4v = ("f16", "q4_0");
    let before_cold = measure_ref.oracle().seconds();
    let (kv_cold, cold_computed, cold_read) =
        forced::measure_kv_reference(&measure_ref, &measure_ref.runs[2], Some(kv_q4v));
    let kv_cold = kv_cold.expect("cold kv reference");
    let after_cold = measure_ref.oracle().seconds();
    assert!(
        cold_computed > 0.0,
        "cold KV reference must report positive compute time"
    );
    assert_eq!(
        cold_read, 0.0,
        "cold KV reference must not report read time"
    );
    assert!(
        after_cold.computed > before_cold.computed,
        "oracle total compute time must include KV reference compute"
    );

    let (kv_warm, warm_computed, _) =
        forced::measure_kv_reference(&measure_ref, &measure_ref.runs[2], Some(kv_q4v));
    let kv_warm = kv_warm.expect("warm kv reference");
    assert!(bits(&kv_cold) == bits(&kv_warm));
    assert_eq!(warm_computed, 0.0);

    // 4. `None` KV pair returns `(None, 0.0, 0.0)`.
    let (none_ref, none_comp, none_read) =
        forced::measure_kv_reference(&measure_ref, &measure_ref.runs[2], None);
    assert!(none_ref.is_none());
    assert_eq!((none_comp, none_read), (0.0, 0.0));

    // 5. Summary lines match `gate::check_cached`'s format.
    let summary = forced::format_ref_time_lines("synthetic-f32", measure_ref.oracle().seconds());
    assert!(
        summary[0].starts_with("time synthetic-f32: the CPU reference's weights hashed "),
        "{summary:?}"
    );
    assert!(
        summary[1].starts_with("time synthetic-f32: the CPU reference computed "),
        "{summary:?}"
    );
    assert!(
        summary[2].starts_with("time synthetic-f32: the CPU reference read from the cache "),
        "{summary:?}"
    );

    // 6. A prompt subset (`INFR_TOL_PROMPTS=2`) hits prompt 2's entry stored by `gate`.
    let before_sub = lines.lock().unwrap().len();
    let sub = forced::selected_prompts(case.prompts.len(), Some(&[2]));
    assert_eq!(sub, vec![2]);
    let sub_case = forced::measure_reference_case(&case, &sub);
    let sub_ref = forced::reference_with_cache(&sub_case, Some(&cache));
    assert_eq!(sub_ref.runs.len(), 1);
    assert!(bits(&sub_ref.runs[0]) == bits(&gate_ref.runs[2]));
    let log = lines.lock().unwrap();
    let sub_slice = &log[before_sub..];
    assert!(
        !sub_slice.iter().any(|l| l.starts_with("refcache stored")),
        "prompt subset missed entry stored by gate: {sub_slice:?}"
    );
}

/// At depth (`tail.is_some()`), `forced::measure`'s reference path stores and serves both the
/// deep main reference and deep `reference_kv` runs under the exact same keys and prefix canary
/// that `forced::gate_deep` uses.
#[test]
fn measure_deep_reference_cache_shares_keys_and_canary_with_gate_deep() {
    let root = Root::new("measure-deep");
    let mut case = synthetic();
    case.prompts = vec![case.prompts[2].clone()];
    case.tail = Some(16);
    let (cache, lines) = open(&root, FP, Mode::On);
    let kv_q8 = ("q8_0", "q8_0");

    // 1. Cold `measure` at depth populates the 64-token prefix, the deep main reference, and the
    //    deep KV reference.
    let selected = forced::selected_prompts(case.prompts.len(), None);
    let measure_case = forced::measure_reference_case(&case, &selected);
    let measure_ref = forced::reference_with_cache(&measure_case, Some(&cache));
    let (measure_kv, cold_computed, _) =
        forced::measure_kv_reference(&measure_ref, &measure_ref.runs[0], Some(kv_q8));
    let measure_kv = measure_kv.expect("deep kv reference");
    assert!(cold_computed > 0.0);
    let after_cold = lines.lock().unwrap().len();

    // 2. `gate_deep`'s path hits every entry stored by `measure` and canaries only the short
    //    prefix.
    let deep_case = forced::reference_case(&case);
    let deep_ref = Reference::cached(&deep_case, &cache).expect("gate_deep reference");
    let deep_kv = deep_ref
        .along_kv(&deep_ref.runs[0], kv_q8)
        .expect("gate_deep kv reference");
    assert!(bits(&measure_ref.runs[0]) == bits(&deep_ref.runs[0]));
    assert!(bits(&measure_kv) == bits(&deep_kv));
    let after_gate = lines.lock().unwrap().len();
    {
        let log = lines.lock().unwrap();
        let gate_slice = &log[after_cold..after_gate];
        assert!(
            !gate_slice.iter().any(|l| l.starts_with("refcache stored")),
            "gate_deep missed entries stored by measure: {gate_slice:?}"
        );
        let canaries: Vec<_> = gate_slice
            .iter()
            .filter(|l| l.starts_with("refcache canary"))
            .collect();
        assert_eq!(
            canaries.len(),
            1,
            "expected exactly one canary (the short prefix): {gate_slice:?}"
        );
        assert!(
            canaries[0].contains("64 prompt tokens"),
            "deep canary should be the 64-token prefix: {canaries:?}"
        );
    }

    // 3. A second `measure` pass at depth hits everything with zero recomputation of the deep
    //    main or deep KV entries.
    let warm_case = forced::measure_reference_case(&case, &selected);
    let warm_ref = forced::reference_with_cache(&warm_case, Some(&cache));
    let (warm_kv, warm_kv_computed, _) =
        forced::measure_kv_reference(&warm_ref, &warm_ref.runs[0], Some(kv_q8));
    assert!(bits(&measure_kv) == bits(&warm_kv.expect("warm deep kv")));
    assert_eq!(warm_kv_computed, 0.0);
    let log = lines.lock().unwrap();
    let warm_slice = &log[after_gate..];
    assert!(
        !warm_slice.iter().any(|l| l.starts_with("refcache stored")),
        "second deep measure missed cache: {warm_slice:?}"
    );
    let canaries: Vec<_> = warm_slice
        .iter()
        .filter(|l| l.starts_with("refcache canary"))
        .collect();
    assert_eq!(canaries.len(), 1, "{warm_slice:?}");
    assert!(canaries[0].contains("64 prompt tokens"), "{canaries:?}");
}
