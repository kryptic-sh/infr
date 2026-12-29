//! Whether the int8 activation quantizer amplifies the small differences between a GPU run and
//! its emulated reference (`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "Int8 amplification of small
//! differences"). One half perturbs the emulated reference by noise of the size the op tap
//! measured, with its int8 Linears and with float ones; the other compares the emulated prefill,
//! on its own inputs, with the GPU's captures of the same ops.
//!
//! Run: `INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --test gpu_int8_amplification
//! --run-ignored all --test-threads 1 --no-capture`

#![cfg(not(target_os = "macos"))]

#[allow(
    dead_code,
    unused_imports,
    reason = "shared test helper module; this binary uses a subset"
)]
#[path = "support/forced.rs"]
mod forced;

#[allow(
    dead_code,
    reason = "shared test helper module; this binary uses a subset"
)]
#[path = "support/op_tap.rs"]
mod op_tap;

#[path = "support/amplification.rs"]
mod amplification;

use amplification::{Applied, Capture, FAMILIES, Perturb};
use infr_core::DType;
use infr_core::TensorDesc;
use infr_core::emulate;
use infr_core::graph::{Graph, Op};
use infr_core::precision::{Act, Phase, Precision, graph_id};
use infr_cpu::emulation::Emulation;
use infr_cpu::op_probe::{self, Probe, Site};
use infr_llama::seam::{ForcedLogits, ForcedOn, PrefillHead};
use infr_llama::tolerance::gate::{self, try_score};
use infr_llama::tolerance::oracle::{Emulated, Query};
use infr_llama::tolerance::scored_emulation;
use infr_vulkan::op_tap::Tapped;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::rc::Rc;
use std::sync::Arc;

/// The factor the noise's share of moved elements may be off the tap's by, as a fraction of it,
/// and its relative RMS, as a ratio.
const SHARE_WITHIN: f64 = 0.01;
const RMS_WITHIN: f64 = 1.5;

/// One cell's GPU run, tapped, and the gate's greedy reference it was forced along.
struct Cell {
    case: forced::Case,
    reference: ForcedLogits,
    gpu: ForcedLogits,
    tapped: Tapped,
}

fn cell(key: &str) -> Option<Cell> {
    let case = forced::open_or_skip(key)?;
    let prompt = &case.prompts[0];
    let reference = gate::forced_reference(&case.model, prompt, forced::N_DECODE).expect("cpu run");
    infr_vulkan::op_tap::start(|_, _| true);
    let gpu = gate::forced_along(
        &case.model,
        ForcedOn::Vulkan,
        forced::gpu_config_edit("gpu"),
        PrefillHead::All,
        &reference,
        None,
    )
    .expect("gpu run");
    let tapped = infr_vulkan::op_tap::take();
    assert_eq!(tapped.untapped, [], "ops the tap left out");
    println!(
        "device: {:?} {:?}, {} tapped units, {} prompt tokens, {} decode steps",
        gpu.device_arch,
        gpu.device_driver,
        tapped.units.len(),
        prompt.len(),
        forced::N_DECODE
    );
    Some(Cell {
        case,
        reference,
        gpu,
        tapped,
    })
}

/// The probe on this thread until dropped, a panicking run included.
struct Probing;

impl Probing {
    fn start(probe: op_probe::Shared) -> Self {
        op_probe::start(probe);
        Self
    }
}

impl Drop for Probing {
    fn drop(&mut self) {
        op_probe::stop();
    }
}

impl Cell {
    /// The emulated reference of the GPU run on `emulation`, as the gate's scored run makes it,
    /// with `probe` watching where given.
    fn emulated(&self, emulation: &Emulation, probe: Option<op_probe::Shared>) -> ForcedLogits {
        let q = Query::along(&self.reference, PrefillHead::All, None, None);
        let _probing = probe.map(Probing::start);
        let run = q.compute_with(
            &self.case.model,
            Some(&Emulated {
                emulation: Arc::new(emulation.clone()),
                shape: self.gpu.shape,
            }),
        );
        run.expect("emulated run")
    }

    fn emulation(&self, float: bool) -> Emulation {
        let report = self.gpu.precision.as_ref().expect("a GPU run's report");
        let report = match float {
            true => amplification::with_float_linears(report),
            false => report.clone(),
        };
        let e = scored_emulation(Emulation::from_report(&report).expect("emulation"));
        assert_eq!(e.computes_declared_orders(), !float, "arm float={float}");
        e
    }
}

/// The KL figures of `test` against `reference`: `[kl_max, kl_mean]` for first, prefill and
/// decode.
fn kl(reference: &ForcedLogits, test: &ForcedLogits) -> [[f64; 2]; 3] {
    let s = try_score(reference, test, 0.0, 0.0).expect("scoring");
    [&s.first, &s.prefill, &s.decode].map(|r| [r.kl.worst.value, r.kl.mean()])
}

fn bits(run: &ForcedLogits) -> Vec<u32> {
    run.logits.iter().map(|v| v.to_bits()).collect()
}

fn line(k: [[f64; 2]; 3]) -> String {
    let [f, p, d] = k;
    format!(
        "first {:.3e} {:.3e} | prefill {:.3e} {:.3e} | decode {:.3e} {:.3e}",
        f[0], f[1], p[0], p[1], d[0], d[1]
    )
}

/// The median, minimum and maximum over `runs` of each figure.
fn summary(runs: &[[[f64; 2]; 3]]) -> [[[f64; 2]; 3]; 3] {
    let at = |pick: &dyn Fn(&[f64]) -> f64| {
        std::array::from_fn(|p| {
            std::array::from_fn(|m| {
                let mut v: Vec<f64> = runs.iter().map(|r| r[p][m]).collect();
                v.sort_by(f64::total_cmp);
                pick(&v)
            })
        })
    };
    [
        at(&|v| (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0),
        at(&|v| v[0]),
        at(&|v| v[v.len() - 1]),
    ]
}

/// One set of perturbed runs: which families, on which row of the prefill where not all, with
/// the differences multiplied by what, and how many seeds in the int8 arm and the float one.
struct Set {
    name: String,
    families: BTreeSet<&'static str>,
    row: Option<usize>,
    scale: f64,
    seeds: [u64; 2],
}

/// The sets: each family alone and all together over every row; all together on one row; what is
/// left as ops are modelled exactly, one family after another; and the norms at other sizes.
fn sets() -> Vec<Set> {
    let all: BTreeSet<&str> = FAMILIES.iter().map(|f| f.name).collect();
    let set = |name: &str, families: BTreeSet<&'static str>, seeds| Set {
        name: name.into(),
        families,
        row: None,
        scale: 1.0,
        seeds,
    };
    let mut sets: Vec<Set> = all
        .iter()
        .map(|&f| {
            let int8 = if f == "Norm" { 16 } else { 8 };
            set(f, BTreeSet::from([f]), [int8, 8])
        })
        .collect();
    sets.push(set("All", all.clone(), [32, 8]));
    for row in 0..2 {
        sets.push(Set {
            row: Some(row),
            ..set(&format!("All row {row}"), all.clone(), [8, 8])
        });
    }
    let mut left = all.clone();
    for (name, modelled) in [
        ("Without Norm", "Norm"),
        ("Without Norm Attention", "Attention"),
        ("Without Norm Attention RoPE", "RoPE"),
    ] {
        assert!(left.remove(modelled), "{modelled} is a family");
        sets.push(set(name, left.clone(), [16, 0]));
    }
    for (name, scale) in [("Norm x0.1", 0.1), ("Norm x10", 10.0)] {
        sets.push(Set {
            scale,
            ..set(name, BTreeSet::from(["Norm"]), [16, 0])
        });
    }
    sets
}

/// Panic unless the noise of `applied` has the tap's share of moved elements, at a scale of one,
/// and its RMS times `scale`.
fn assert_of_the_measured_size(what: &str, a: &Applied, scale: f64) {
    let (share, measured) = a.shares();
    let (rms, of) = a.rms();
    assert_eq!(a.measured > 0, a.changed > 0, "{what}: moved elements");
    if a.measured == 0 {
        return;
    }
    if scale == 1.0 {
        assert!(
            (share / measured - 1.0).abs() <= SHARE_WITHIN,
            "{what}: {share:.3e} of the elements moved, {measured:.3e} measured"
        );
    }
    let ratio = rms / (of * scale);
    assert!(
        (1.0 / RMS_WITHIN..=RMS_WITHIN).contains(&ratio),
        "{what}: rel rms {rms:.3e}, {of:.3e} measured, at scale {scale}"
    );
}

/// The perturbed runs of both arms over [`sets`], against the same arm unperturbed.
fn measured_noise_is_applied_and_its_kl_measured(key: &str) {
    let Some(cell) = cell(key) else {
        return;
    };
    let vocab = cell.gpu.vocab;
    let report = cell.gpu.precision.as_ref().expect("a GPU run's report");
    let run = op_tap::Run::new(report);
    let rows = op_tap::compare(&cell.tapped, &run, cell.gpu.shape);
    let (sizes, outside) = amplification::measure(&rows, &cell.tapped, vocab);
    let sizes = Rc::new(sizes);
    println!("units outside every family that are not bit-equal: {outside:?}");

    let arms: Vec<(&str, Emulation, ForcedLogits)> = [("int8", false), ("float", true)]
        .into_iter()
        .map(|(name, float)| {
            let e = cell.emulation(float);
            let base = cell.emulated(&e, None);
            (name, e, base)
        })
        .collect();
    assert_ne!(
        bits(&arms[0].2),
        bits(&arms[1].2),
        "the float arm computes what the int8 arm does"
    );
    println!("(every figure pair below: kl_max kl_mean)");
    println!(
        "GPU against the unperturbed int8 arm:  {}",
        line(kl(&arms[0].2, &cell.gpu))
    );
    println!(
        "GPU against the unperturbed float arm: {}",
        line(kl(&arms[1].2, &cell.gpu))
    );
    println!(
        "float arm against the int8 arm:        {}",
        line(kl(&arms[0].2, &arms[1].2))
    );
    for (arm, _, base) in &arms {
        println!(
            "GPU against the {arm} arm at rows 0 and 1: {}",
            rows_kl(base, &cell.gpu)
        );
    }

    let probed = |e: &Emulation, seed, families: &BTreeSet<&'static str>, row, scale| {
        let p = Rc::new(RefCell::new(Perturb {
            seed,
            families: families.clone(),
            sizes: sizes.clone(),
            vocab,
            row,
            scale,
            applied: BTreeMap::new(),
        }));
        let out = cell.emulated(e, Some(p.clone()));
        let applied = std::mem::take(&mut p.borrow_mut().applied);
        (out, applied)
    };

    let sets = sets();
    // The controls, on each arm with every family chosen.
    let all = &sets
        .iter()
        .find(|s| s.name == "All")
        .expect("the set of all")
        .families;
    for (name, e, base) in &arms {
        let (out, applied) = probed(e, 0, all, None, 0.0);
        assert!(!applied.is_empty(), "the zero-noise probe saw no op");
        assert_eq!(
            bits(&out),
            bits(base),
            "{name}: zero noise changed the logits"
        );
        let z = kl(base, &out);
        println!("control {name}: zero noise {}", line(z));
        assert_eq!(z, [[0.0; 2]; 3], "{name}: zero noise");
        let (one, _) = probed(e, 0, all, None, 1.0);
        let (two, _) = probed(e, 0, all, None, 1.0);
        assert_eq!(bits(&one), bits(&two), "{name}: the same seed, other bits");
        println!("control {name}: the same seed twice gives the same bits");
    }
    // Every measured op is one the noise reached: the elements it walks in a run of all the
    // families are the tap's.
    let (_, reached) = probed(&arms[0].1, 0, all, None, 1.0);
    let measured: usize = sizes.values().flatten().map(|r| r.total).sum();
    assert_eq!(
        reached.values().map(|a| a.total).sum::<usize>(),
        measured,
        "the elements the noise walked, against the tap's"
    );

    for set in &sets {
        let name = &set.name;
        for ((arm, e, base), &seeds) in arms.iter().zip(&set.seeds) {
            let mut runs = Vec::new();
            for seed in 0..seeds {
                let (out, applied) = probed(e, seed, &set.families, set.row, set.scale);
                assert!(!applied.is_empty(), "{arm} {name}: the noise saw no op");
                for (&(phase, family), a) in &applied {
                    let what = format!("{arm} {name} seed {seed} {phase:?} {family}");
                    assert_of_the_measured_size(&what, a, set.scale);
                    if seed == 0 {
                        let ((share, of_share), (rms, of_rms)) = (a.shares(), a.rms());
                        println!(
                            "applied {name} {arm} {phase:?} {family}: moved {share:.3e} (tap \
                             {of_share:.3e}) of {}, rel rms {rms:.3e} (tap {of_rms:.3e})",
                            a.total
                        );
                    }
                }
                let k = kl(base, &out);
                println!(
                    "seed {seed} {name} {arm}: {} | {}",
                    line(k),
                    rows_kl(base, &out)
                );
                runs.push(k);
            }
            if runs.is_empty() {
                continue;
            }
            let [median, min, max] = summary(&runs);
            println!("SUMMARY {name} {arm} median: {}", line(median));
            println!("SUMMARY {name} {arm} min:    {}", line(min));
            println!("SUMMARY {name} {arm} max:    {}", line(max));
        }
    }
}

/// The KL of `test` from `reference` at positions 0 and 1.
fn rows_kl(reference: &ForcedLogits, test: &ForcedLogits) -> String {
    let s = try_score(reference, test, 0.0, 0.0).expect("scoring");
    let at = |pos| {
        s.phases()
            .iter()
            .flat_map(|(_, r)| r.kl_rows.iter())
            .find(|&&(p, _)| p == pos)
            .expect("a scored position")
            .1
    };
    format!("pos0 {:.3e} pos1 {:.3e}", at(0), at(1))
}

/// The codes and scales the int8 quantizer `q` gives the rows of `a` and of `b`, rows of
/// `in_f`: `(codes that differ, codes, scales that differ, scales)`.
fn quantized_differences(
    q: infr_core::precision::Int8Quant,
    in_f: usize,
    a: &[f32],
    b: &[f32],
) -> (usize, usize, usize, usize) {
    let (mut codes, mut n_codes, mut scales, mut n_scales) = (0, 0, 0, 0);
    for (x, y) in a.chunks(in_f).zip(b.chunks(in_f)) {
        let (x, y) = (
            emulate::quantize(q, x).expect("quantizer"),
            emulate::quantize(q, y).expect("quantizer"),
        );
        codes += x.codes.iter().zip(&y.codes).filter(|(a, b)| a != b).count();
        n_codes += x.codes.len();
        scales += x
            .dact
            .iter()
            .zip(&y.dact)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        n_scales += x.dact.len();
    }
    (codes, n_codes, scales, n_scales)
}

/// `bytes` of `dtype`, a dense tensor, as f32 values.
fn floats(dtype: DType, bytes: &[u8]) -> Vec<f32> {
    op_tap::values(dtype, bytes)
        .0
        .iter()
        .map(|&v| v as f32)
        .collect()
}

/// `values`, as the bytes a tensor of `dtype` stores.
fn bytes_of(dtype: DType, values: &[f32]) -> Vec<u8> {
    let le: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    op_tap::stored(dtype, &le)
}

fn figures(d: op_tap::Diff) -> String {
    let row = |i: usize| d.first[i].map_or_else(|| "-".to_string(), |(r, _)| format!("{r:.2e}"));
    format!(
        "rel rms {:.3e}, worst row {:.3e}, row0 {}, row1 {}",
        d.rel_rms,
        d.row,
        row(0),
        row(1)
    )
}

/// The emulated prefill on its own inputs against the GPU's, unit by unit in graph order.
fn the_emulated_prefill_is_compared_with_the_gpus(key: &str) {
    let Some(cell) = cell(key) else {
        return;
    };
    let report = cell.gpu.precision.as_ref().expect("a GPU run's report");
    let run = op_tap::Run::new(report);
    let capture = Rc::new(RefCell::new(Capture::default()));
    let emulated = cell.emulated(&cell.emulation(false), Some(capture.clone()));
    println!(
        "GPU against the emulated run: {}",
        line(kl(&emulated, &cell.gpu))
    );
    let capture = capture.borrow();
    let mut compared = BTreeSet::new();
    let mut units: Vec<_> = cell
        .tapped
        .units
        .iter()
        .filter(|u| u.phase == Phase::Prefill)
        .collect();
    units.sort_by_key(|u| (u.forward, u.ops[0]));
    for unit in units {
        let graph = &unit.graph;
        let id = graph_id(graph);
        let mut text = format!(
            "fw{} L{} op{} {}",
            unit.forward,
            op_tap::layer(graph, unit.ops[0]),
            unit.ops[0],
            unit.ops
                .iter()
                .map(|&i| graph.ops[i].kind().to_string())
                .collect::<Vec<_>>()
                .join("+")
        );
        for &i in &unit.ops {
            let Op::Linear { x, in_f, .. } = graph.ops[i] else {
                continue;
            };
            let entry = run.entry(Phase::Prefill, id, i as u32, unit.forward);
            let quant = entry.and_then(|e| {
                e.math.iter().find_map(|&(_, p, _)| match p {
                    Precision::Linear {
                        act: Act::Int8 { quant, .. },
                        ..
                    } => Some(quant),
                    _ => None,
                })
            });
            let Some(quant) = quant else {
                continue;
            };
            let (_, gpu) = unit
                .inputs
                .iter()
                .find(|(t, _)| *t == x)
                .expect("a Linear's activations are captured");
            let dtype = graph.desc(x).dtype;
            let ours = &capture.linear_x[&(id, unit.forward, i)];
            let gpu_x = floats(dtype, gpu);
            assert_eq!(gpu_x.len(), ours.len(), "op {i}: the two inputs' sizes");
            let ours_stored = bytes_of(dtype, ours);
            let d = op_tap::diff(
                dtype,
                in_f as usize,
                gpu,
                &ours_stored,
                &vec![true; gpu_x.len()],
            );
            let (c, nc, s, ns) =
                quantized_differences(quant, in_f as usize, &gpu_x, &floats(dtype, &ours_stored));
            let _ = write!(
                text,
                " | in: codes {c}/{nc} differ, scales {s}/{ns}; {}",
                figures(d)
            );
            compared.insert(((Phase::Prefill, id, i as u32), unit.forward));
        }
        let last = *unit.ops.last().expect("a unit has an op");
        for (tensor, gpu) in &unit.outputs {
            if graph.in_place_inputs().contains(tensor) {
                continue;
            }
            let dtype = graph.desc(*tensor).dtype;
            let ours = capture.of_unit(graph, unit.forward, &unit.ops, *tensor);
            let width = op_tap::row_width(graph, last + 1, *tensor);
            let stored = bytes_of(dtype, ours);
            let d = op_tap::diff(dtype, width, gpu, &stored, &vec![true; ours.len()]);
            let _ = write!(text, " | out: {}", figures(d));
        }
        println!("{text}");
    }
    let (declared, undeclared) = run.int8_sites();
    assert!(
        undeclared.iter().all(|&(s, f)| run.is_open_gemm(s, f)),
        "int8 Linears with no declared order: {undeclared:?}"
    );
    let prefill: BTreeSet<_> = declared
        .into_iter()
        .chain(undeclared)
        .filter(|(site, _)| site.0 == Phase::Prefill)
        .collect();
    assert!(!prefill.is_empty(), "no int8 Linear in the prefill");
    assert_eq!(compared, prefill, "the int8 Linears compared");
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached gemma-3-1b"]
fn noise_of_the_tapped_size_is_applied_and_its_kl_measured_along_a_gemma3_run() {
    measured_noise_is_applied_and_its_kl_measured("gemma3-1b");
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached ERNIE 0.3B Q4"]
fn noise_of_the_tapped_size_is_applied_and_its_kl_measured_along_an_ernie_run() {
    measured_noise_is_applied_and_its_kl_measured("ernie-0.3b-q4");
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached gemma-3-1b"]
fn every_int8_linears_own_emulated_input_is_compared_with_the_gpus_along_a_gemma3_prefill() {
    the_emulated_prefill_is_compared_with_the_gpus("gemma3-1b");
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached ERNIE 0.3B Q4"]
fn every_int8_linears_own_emulated_input_is_compared_with_the_gpus_along_an_ernie_prefill() {
    the_emulated_prefill_is_compared_with_the_gpus("ernie-0.3b-q4");
}

/// The tap reads a graph whose internal tensors the GPU run split per definition and a unit of
/// which may keep each op's outputs; the emulated run's graph is neither.
#[test]
fn a_units_outputs_are_found_in_the_run_of_the_unsplit_graph() {
    let mut g = Graph::new();
    let act = |g: &mut Graph| g.internal(TensorDesc::new(vec![1, 4], DType::F32));
    let (hidden, sub, hn) = (act(&mut g), act(&mut g), act(&mut g));
    let weight = g.weight(TensorDesc::new(vec![4], DType::F32));
    let norm = |x| Op::RmsNorm {
        x,
        weight,
        dst: hn,
        rows: 1,
        dim: 4,
        eps: 1e-5,
    };
    g.push(norm(hidden));
    g.push(Op::Add {
        a: hidden,
        b: sub,
        dst: hidden,
        n: 4,
    });
    g.push(norm(hidden));
    g.push(norm(hidden));
    g.push(Op::ActQuant {
        x: hn,
        dst: hn,
        rows: 1,
        dim: 4,
    });
    let dst_id = g.internal(TensorDesc::new(vec![1], DType::I32));
    let dst_prob = act(&mut g);
    g.push(Op::ArgmaxProb {
        x: hn,
        dst_id,
        dst_prob,
        n: 4,
    });

    // A value of its own for each output of each op.
    let value = |op: usize, output: usize| (10 * op + output) as f32;
    let mut capture = Capture::default();
    for op in 0..g.ops.len() {
        let mut values = vec![Vec::new(); g.tensors.len()];
        for (output, t) in g.ops[op].io().1.into_iter().enumerate() {
            values[t.0 as usize] = vec![value(op, output); 4];
        }
        let site = Site {
            phase: Phase::Prefill,
            graph: graph_id(&g),
            forward: 0,
            op,
        };
        capture.after(site, &g, &mut values);
    }

    let split = g.ssa_split_internals();
    let writes = |op: usize, output: usize| split.ops[op].io().1[output];
    let found = |ops: &[usize], tensor| capture.of_unit(&split, 0, ops, tensor)[0];
    assert_ne!(
        writes(2, 0),
        hn,
        "the second norm writes a tensor of its own"
    );
    // The residual is the first op's, not the unit's last.
    assert_eq!(found(&[1, 2], writes(1, 0)), value(1, 0));
    assert_eq!(found(&[1, 2], writes(2, 0)), value(2, 0));
    // An in-place pair writes one tensor twice: the later op's value is what it leaves.
    assert_eq!(writes(3, 0), writes(4, 0), "the quantizer writes in place");
    assert_eq!(found(&[3, 4], writes(4, 0)), value(4, 0));
    // Each output of an op that has two.
    assert_eq!(found(&[5], writes(5, 0)), value(5, 0));
    assert_eq!(found(&[5], writes(5, 1)), value(5, 1));
}
