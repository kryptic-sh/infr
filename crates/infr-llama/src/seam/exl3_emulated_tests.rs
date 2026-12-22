//! The emulated CPU reference of a native EXL3 run: the CPU builds the graphs the native runner
//! builds, with `W_hat` held dense between the rotations.

use super::{
    EmulationRefused, ForcedLogits, GraphShape, PrefillHead, TokenEmbd, cpu_upload_bind, exl3,
    forced_run_cpu,
};
use crate::exl3_dir::exl3_dirs;
use crate::seam::forced::forced_run;
use crate::{Config, EngineConfig};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
use infr_core::precision::{
    Acc, Act, DispatchTag, KvRead, OpRole, Part, Phase, Precision, PrecisionReport, Round, Weight,
    classify, graph_id,
};
use infr_core::{DType, Exl3Weights, Graph, GraphPlan, Op, TensorDesc, TensorId};
use infr_cpu::CpuBackend;
use infr_cpu::emulation::{AttnEmu, Emulation, LinearEmu};
use infr_gguf::Gguf;
use infr_gguf::exl3::HADAMARD_BLOCK;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// The model width, and the head's vocabulary.
const NE: usize = 128;
/// The feed-forward width: wider than `NE`, so that gate, up and down are not square and a
/// transpose that strides by the wrong width moves their values.
const NFF: usize = 256;
/// The non-head projections of the checkout's one layer.
const PROJECTIONS: [&str; 7] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];
const PROMPT: [u32; 5] = [0, 1, 2, 3, 4];
const STEPS: [u32; 2] = [2, 3];

/// The checkout's directories, removed on drop.
struct Dirs([PathBuf; 2]);

impl Drop for Dirs {
    fn drop(&mut self) {
        for d in &self.0 {
            // A leftover temp directory fails nothing.
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

/// The synthetic EXL3 checkout, its sign vectors large enough that the layer's outputs are not
/// lost beside the embedding. Bind the directories first, so that they are removed last.
fn checkout(tag: &str) -> (Dirs, Gguf, Config) {
    let (dir, twin) = exl3_dirs(tag, "F32", [NFF, NFF, NE, NE], 8.0);
    let g = Gguf::open(&dir).expect("open the EXL3 checkout");
    let cfg = Config::from_gguf(&g).expect("config");
    (Dirs([dir, twin]), g, cfg)
}

/// An f32 KV cache: an f16 one rounds K and V, where two runs that differ in their last f32 bit
/// can differ by an f16 step.
fn engine(tap: Option<PathBuf>) -> Arc<EngineConfig> {
    let mut ec = EngineConfig::default();
    ec.kv.type_k = Some(DType::F32);
    ec.kv.type_v = Some(DType::F32);
    ec.debug.cpu_op_hash = tap;
    Arc::new(ec)
}

fn f32_table() -> Arc<Emulation> {
    Arc::new(Emulation::uniform(LinearEmu::F32, Round::None).with_attention(AttnEmu::F32))
}

/// A forced run on the CPU: the plain reference, or the emulated one of `emulated`.
fn cpu_run(
    g: &Gguf,
    cfg: &Config,
    ec: &Arc<EngineConfig>,
    emulated: Option<(Arc<Emulation>, GraphShape)>,
) -> anyhow::Result<ForcedLogits> {
    let embd = std::sync::OnceLock::new();
    forced_run_cpu(
        true,
        emulated,
        g,
        cfg,
        ec,
        TokenEmbd::new(&embd, g, cfg),
        None,
        &PROMPT,
        STEPS.len(),
        PrefillHead::All,
        None,
        |s, _| STEPS[s],
    )
}

/// A backend that reports what the native Vulkan one does of EXL3 and keeps the graphs the runner
/// executes on it, computing nothing: the CPU has no trellis kernel.
struct NativeSpy {
    inner: CpuBackend,
    decode: AtomicBool,
    graphs: Mutex<Vec<(Phase, Graph)>>,
    /// The bytes bound to each executed triple's weight, `suh` and `svh`.
    triples: Mutex<Vec<[Vec<u8>; 3]>>,
}

impl Backend for NativeSpy {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn memory(&self) -> Option<&dyn infr_core::DeviceMemory> {
        None
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            exl3: Exl3Weights::Native,
            combined_gu: true,
            ..self.inner.capabilities()
        }
    }
    fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
        self.inner.alloc(bytes, usage)
    }
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
        self.inner.upload(dst, src)
    }
    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
        self.inner.download(src, dst)
    }
    fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
        Ok(GraphPlan::boxed(graph))
    }
    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
        let plan = plan
            .as_any()
            .downcast_ref::<GraphPlan>()
            .expect("the plan `compile` boxed");
        let phase = if self.decode.load(Ordering::Relaxed) {
            Phase::Decode
        } else {
            Phase::Prefill
        };
        for [fwd, linear, inv] in plan.graph.ops.array_windows::<3>() {
            let (
                Op::Hadamard { signs: suh, .. },
                Op::Linear { weight, .. },
                Op::Hadamard { signs: svh, .. },
            ) = (fwd, linear, inv)
            else {
                continue;
            };
            let bytes = |t: &TensorId| {
                let buf = bindings.get(*t).expect("a bound weight");
                let mut out = vec![0; buf.len_bytes()];
                self.inner.download(buf, &mut out).expect("download");
                out
            };
            self.triples
                .lock()
                .expect("triples")
                .push([bytes(weight), bytes(suh), bytes(svh)]);
        }
        self.graphs
            .lock()
            .expect("graphs")
            .push((phase, plan.graph.clone()));
        Ok(())
    }
    fn sync(&self) -> infr_core::Result<()> {
        Ok(())
    }
    fn op_phase(&self, phase: Phase) {
        self.decode.store(phase == Phase::Decode, Ordering::Relaxed);
    }
}

/// The report of a run of `graphs` that computed everything in f32.
fn f32_report(graphs: &[(Phase, Graph)]) -> PrecisionReport {
    let linear = Precision::Linear {
        act: Act::F32,
        weight: Weight::Widened,
        acc: Acc::F32,
    };
    let attention = Precision::Attention {
        q: Round::None,
        k: KvRead::Stored,
        v: KvRead::Stored,
        s: Round::None,
        p: Round::None,
        acc: Acc::F32,
        q_scaled: false,
        kv_tile: None,
    };
    let mut tags = Vec::new();
    for (phase, g) in graphs {
        for (index, op) in g.ops.iter().enumerate() {
            let Some((role, name, _)) = classify(g, op) else {
                continue;
            };
            let prec = match role {
                OpRole::Linear | OpRole::Router => Some(linear),
                OpRole::Attention => Some(attention),
                OpRole::KvWrite => None,
            };
            tags.push(DispatchTag {
                phase: *phase,
                role,
                op: name,
                graph: graph_id(g),
                index: index as u32,
                part: Part::Whole,
                prec,
                order: None,
                rounds: None,
                kv: None,
                kernel: "spy",
                router_row: false,
            });
        }
    }
    PrecisionReport::from_tags(&tags, &[], &[])
}

/// How many `Linear`s on a weight of `dt` sit between a forward and an inverse `Hadamard`.
fn rotated_linears(g: &Graph, dt: DType) -> usize {
    g.ops
        .array_windows::<3>()
        .filter(|w| {
            matches!(
                w,
                [
                    Op::Hadamard { inverse: false, .. },
                    Op::Linear { weight, .. },
                    Op::Hadamard { inverse: true, .. },
                ] if g.desc(*weight).dtype == dt
            )
        })
        .count()
}

/// The `Hadamard` ops an emulated run at `shape` under `table` executes, read off the per-op
/// hash tap, and the run.
fn hadamards(
    tag: &str,
    g: &Gguf,
    cfg: &Config,
    table: Arc<Emulation>,
    shape: GraphShape,
) -> (usize, anyhow::Result<ForcedLogits>) {
    let tap = infr_testkit::unique_path(
        &std::env::temp_dir(),
        &format!("infr-exl3-tap-{tag}"),
        ".txt",
    );
    let run = cpu_run(g, cfg, &engine(Some(tap.clone())), Some((table, shape)));
    let text = std::fs::read_to_string(&tap).unwrap_or_default();
    let _ = std::fs::remove_file(&tap);
    // `b<backend> g<graph> op<op> W t<tensor> n=<elements> <hash> <label>`: the op writes one
    // tensor.
    let n = text
        .lines()
        .filter(|l| l.split(' ').nth(3) == Some("W"))
        .filter(|l| l.split(' ').nth(7) == Some("Hadamard"))
        .count();
    (n, run)
}

/// The report of a native run files its ops by graph and index, so the emulated reference takes
/// it only if it builds those graphs: each projection between its rotations, gate and up apart
/// although the GPU fuses them elsewhere. Without the shape it builds the dense graph, which the
/// report does not describe.
#[test]
fn an_emulated_native_exl3_run_builds_the_graphs_the_native_runner_builds() {
    let (_dirs, g, cfg) = checkout("emu-graphs");
    let spy = NativeSpy {
        inner: CpuBackend::reference_with(engine(None)),
        decode: AtomicBool::new(false),
        graphs: Mutex::default(),
        triples: Mutex::default(),
    };
    let native = {
        let bind = cpu_upload_bind(&spy.inner);
        let embd = std::sync::OnceLock::new();
        forced_run(
            &spy,
            &bind,
            &g,
            &cfg,
            &engine(None),
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &PROMPT,
            STEPS.len(),
            PrefillHead::All,
            None,
            false,
            |s, _| STEPS[s],
        )
        .expect("the native runner")
    };
    assert!(native.shape.native_exl3 && native.shape.combined_gu);
    let graphs = spy.graphs.into_inner().expect("graphs");
    let forwards: Vec<&Graph> = graphs
        .iter()
        .map(|(_, g)| g)
        .filter(|g| g.ops.iter().any(|op| matches!(op, Op::Linear { .. })))
        .collect();
    assert!(
        forwards.len() > STEPS.len(),
        "a prefill and each decode step"
    );
    for f in &forwards {
        assert_eq!(rotated_linears(f, DType::Exl3), PROJECTIONS.len());
    }

    // Each trellis is bound with its own two sign vectors, told apart by name: q and k, or gate
    // and up, taking each other's would build the same graphs.
    let triples = spy.triples.into_inner().expect("triples");
    assert_eq!(triples.len(), PROJECTIONS.len() * forwards.len());
    for [weight, suh, svh] in &triples {
        let name = PROJECTIONS
            .iter()
            .map(|stem| format!("blk.0.{stem}.weight"))
            .find(|n| *g.tensor_bytes_arc(n).expect("trellis") == weight[..])
            .expect("the weight is a projection's trellis");
        let (want_suh, want_svh) = exl3::rotation_signs(&name, &g).expect("signs");
        assert!(
            *suh == infr_testkit::f32_bytes(&want_suh)
                && *svh == infr_testkit::f32_bytes(&want_svh),
            "{name} is rotated by another weight's signs"
        );
    }

    let table = Arc::new(Emulation::from_report(&f32_report(&graphs)).expect("the report"));
    let (n, run) = hadamards("native", &g, &cfg, table.clone(), native.shape);
    let run = run.expect("the native graphs' report");
    assert_eq!(n, 2 * PROJECTIONS.len() * forwards.len());
    assert_eq!(run.shape, native.shape);
    assert_eq!(run.positions, native.positions);

    let dense = GraphShape {
        native_exl3: false,
        ..native.shape
    };
    let Err(why) = hadamards("refused", &g, &cfg, table, dense).1 else {
        panic!("the dense graph is not the reported one");
    };
    assert!(
        why.downcast_ref::<EmulationRefused>()
            .is_some_and(|r| r.0.contains("another graph")),
        "{why:#}"
    );
    let (n, run) = hadamards("dense", &g, &cfg, f32_table(), dense);
    run.expect("the dense graph under a table that refuses nothing");
    assert_eq!(n, 0, "the dense graph rotates nothing");
}

/// With nothing rounded by the table, the native-shape run differs from the f32 reference by the
/// f16 head alone (`W_hat` is the format's own f16, and the rotations are f32), so each logit is
/// within the head's rounding: half an f16 step (`2^-11`) of each head weight, against an
/// RMSNorm output, whose L2 norm is at most its largest gain times `sqrt(n_embd)`. Doubled for
/// the f32 rounding before the head, which is orders smaller. A layer weight paired with another's
/// signs, or read in the wrong order, moves the logits by their own size.
#[test]
fn an_emulated_native_exl3_run_agrees_with_the_f32_reference_within_the_f16_head() {
    let (_dirs, g, cfg) = checkout("emu-logits");
    let reference = cpu_run(&g, &cfg, &engine(None), None).expect("reference");
    let shape = GraphShape {
        combined_gu: true,
        native_exl3: true,
        ..reference.shape
    };
    let run = cpu_run(&g, &cfg, &engine(None), Some((f32_table(), shape))).expect("emulated");
    assert_eq!(run.positions, reference.positions);

    let head = f32s(
        &exl3::dense(&cfg, "output.weight", &g, Exl3Weights::DenseF32)
            .expect("head")
            .0,
    );
    let widest_row = head
        .as_chunks::<NE>()
        .0
        .iter()
        .map(|row| {
            row.iter()
                .map(|&w| f64::from(w).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .fold(0.0, f64::max);
    let gain = crate::load_tensor_dequant(&g, "output_norm.weight")
        .expect("output norm")
        .0
        .iter()
        .fold(0.0, |m: f64, &w| m.max(f64::from(w).abs()));
    let bound = 2.0 * 2f64.powi(-11) * gain * (NE as f64).sqrt() * widest_row;
    let largest = reference
        .logits
        .iter()
        .fold(0.0, |m: f64, &x| m.max(f64::from(x).abs()));
    assert!(10.0 * bound < largest, "a vacuous bound: {bound:.3e}");
    let worst = run
        .logits
        .iter()
        .zip(&reference.logits)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .fold(0.0, infr_testkit::nan_max64);
    assert!(
        worst <= bound,
        "{worst:.3e} off the reference, bound {bound:.3e}"
    );
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

/// `x · W` through the rotations around `weight`, `svh`'s normalization multiplied by
/// `svh_scale`, on the CPU.
fn rotated_product(
    g: &Gguf,
    name: &str,
    weight: Vec<u8>,
    svh_scale: f32,
    x: &[f32],
    m: usize,
) -> Vec<f32> {
    let w_info = &g.exl3_weights()[name];
    let (in_f, out_f) = (w_info.in_features, w_info.out_features);
    let (suh, mut svh) = exl3::rotation_signs(name, g).expect("signs");
    svh.iter_mut().for_each(|s| *s *= svh_scale);
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let mut graph = Graph::new();
    let xi = graph.input(f32d(m * in_f));
    let w = graph.weight(TensorDesc::new(vec![in_f * out_f], DType::F16));
    let (si, vi) = (graph.weight(f32d(in_f)), graph.weight(f32d(out_f)));
    let rot = exl3::Rotations {
        signs: std::collections::HashMap::from([(w, (si, vi))]),
        x_rot: graph.internal(f32d(m * in_f)),
        y_rot: graph.internal(f32d(m * out_f)),
    };
    let y = graph.output(f32d(m * out_f));
    rot.linear(&mut graph, xi, w, y, m, in_f, out_f);
    infr_testkit::run_graph(
        &CpuBackend::new(),
        &graph,
        &[
            (xi, infr_testkit::f32_bytes(x)),
            (w, weight),
            (si, infr_testkit::f32_bytes(&suh)),
            (vi, infr_testkit::f32_bytes(&svh)),
        ],
        y,
        m * out_f,
    )
}

/// What the loader gives the rotated `Linear` is `W_hat`: between the rotations it is each
/// projection's dense f32 weight to f32 rounding, and neither its transpose nor a lost
/// `1 / HADAMARD_BLOCK` is.
///
/// `1e-4` of the output RMS is the tolerance of `seam::exl3`'s rotated-linear tests, not a bound
/// derived for these roundings. The worst case over them (each f32 operation of the butterflies,
/// scales and dot, against the sums of absolute values, which the butterflies' cancellation does
/// not shrink) is far looser than what a run computes; the planted faults are past both.
#[test]
fn the_dense_rotated_weight_between_the_rotations_is_the_dense_weight() {
    let (_dirs, g, cfg) = checkout("emu-what");
    let m = 3;
    for stem in PROJECTIONS {
        let name = format!("blk.0.{stem}.weight");
        let w = &g.exl3_weights()[&name];
        let (in_f, out_f) = (w.in_features, w.out_features);
        let x: Vec<f32> = (0..m * in_f)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02)
            .collect();
        let dense = f32s(
            &exl3::dense(&cfg, &name, &g, Exl3Weights::DenseF32)
                .expect("dense")
                .0,
        );
        let want = infr_testkit::ref_linear(&x, &dense, m, in_f, out_f);
        let rms =
            (want.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
        let off = |got: Vec<f32>| {
            got.iter()
                .zip(&want)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
                .fold(0.0, infr_testkit::nan_max64)
                / rms
        };
        let (what, dt) = exl3::rotated_dense(&cfg, &name, &g).expect("W_hat");
        assert_eq!(dt, DType::F16);
        let right = off(rotated_product(&g, &name, what.clone(), 1.0, &x, m));
        assert!(right < 1e-4, "{name}: {right:.2e} of the output RMS");

        // Untransposed: `[in][out]`, as the format stores it.
        let stored: Vec<u8> = infr_gguf::exl3::dequant_exl3_rotated(
            &g.tensor_bytes_arc(&name).expect("trellis"),
            in_f,
            out_f,
            usize::from(w.bits),
        )
        .expect("dequant")
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        let transposed = off(rotated_product(&g, &name, stored, 1.0, &x, m));
        assert!(transposed > 1e-1, "{name}: transposed {transposed:.2e}");
        let unscaled = off(rotated_product(
            &g,
            &name,
            what,
            HADAMARD_BLOCK as f32,
            &x,
            m,
        ));
        assert!(unscaled > 1e-1, "{name}: unnormalized {unscaled:.2e}");
    }
}

/// Only the emulated reference of a run that built the native graph takes the rotated weight.
#[test]
fn the_cpu_takes_the_rotated_weight_only_to_emulate_a_native_run() {
    let cfg = Arc::new(infr_core::config::Config::default());
    let emulating = |native| {
        CpuBackend::reference_emulating(cfg.clone(), f32_table(), false, false, native)
            .capabilities()
            .exl3
    };
    assert_eq!(emulating(true), Exl3Weights::RotatedF16);
    assert_eq!(emulating(false), Exl3Weights::DenseF16);
    let exl3 = |be: CpuBackend| be.capabilities().exl3;
    assert_eq!(
        exl3(CpuBackend::reference_with(cfg.clone())),
        Exl3Weights::DenseF32
    );
    assert_eq!(exl3(CpuBackend::new_with(cfg)), Exl3Weights::DenseF16);
}
