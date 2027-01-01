//! A canvas step on the CPU's emulated reference: the graph the GPU ran, held to the host path,
//! to a report of that run and to the card itself.
#[cfg(vulkan_backend)]
use super::denoise::VulkanSlot;
use super::denoise::{
    CANVAS, MAX_CTX, NE, NFF, VOCAB, canvas_step, canvas_step_with, diffusion_gguf, tapped_step,
    worst_relative,
};
#[cfg(vulkan_backend)]
use super::denoise_feed::{Feed, assert_every_op_tapped, declares_int8_order};
use super::harness::open_synthetic;
use super::{Config, EngineConfig, ForwardJob, Gguf, SeamKv, generate_dense_backend};
use crate::seam::{GraphShape, Routing, ScLogits, TokenEmbd};
use infr_core::DType;
use infr_core::backend::{
    Backend, Bindings, Buffer, BufferUsage, Capabilities, DeviceMemory, Plan,
};
use infr_core::graph::{Graph, Op};
#[cfg(vulkan_backend)]
use infr_core::precision::Math;
use infr_core::precision::{
    Acc, Act, DispatchTag, GraphForwards, KvRead, OpRole, Part, Phase, Precision, PrecisionReport,
    Round, Weight, classify, graph_id,
};
use infr_cpu::CpuBackend;
use infr_cpu::emulation::Emulation;
#[cfg(vulkan_backend)]
use infr_cpu::op_probe;
use infr_testkit::gguf::{Fill, SyntheticModel};
#[cfg(vulkan_backend)]
use std::cell::RefCell;
use std::collections::BTreeMap;
#[cfg(vulkan_backend)]
use std::collections::BTreeSet;
#[cfg(vulkan_backend)]
use std::rc::Rc;
use std::sync::{Arc, Mutex};

const PROMPT: [u32; 5] = [3, 1, 4, 1, 5];

/// Each canvas step's self-conditioning temperature divisor: another at every step, as under a
/// sampler's schedule. Four steps: the fourth is the first to read a slot of the ping pair that
/// has been written over, the first slot; the second is written over in that step.
const TEMPS_INV: [f32; 4] = [1.5, 1.25, 0.8, 2.0];

/// [`diffusion_gguf`] with quantized expert banks, which the runner takes through the batched
/// prefill rather than token by token, so that a run has a prefill phase.
fn batched_prefill_gguf() -> SyntheticModel {
    let mut model = diffusion_gguf();
    for tensor in &mut model.tensors {
        if tensor.name.ends_with("_exps.weight") {
            tensor.fill = Fill::Quant(DType::Q8_0);
        }
    }
    model
}

/// [`batched_prefill_gguf`] with every Linear of a canvas step quantized, so that a card sums
/// them in integers: the self-conditioning MLP, the gated FFN and the attention projections.
#[cfg(vulkan_backend)]
fn quantized_canvas_gguf() -> SyntheticModel {
    // By their whole names: the MLP's norm weight stays f32, as in a model file.
    let canvas = [
        "self_cond_gate.",
        "self_cond_up.",
        "self_cond_down.",
        "ffn_gate.",
        "ffn_up.",
        "ffn_down.",
        "attn_q.",
        "attn_k.",
        "attn_v.",
        "attn_output.",
    ];
    let mut model = batched_prefill_gguf();
    for tensor in &mut model.tensors {
        if canvas.iter().any(|c| tensor.name.contains(c)) {
            tensor.fill = Fill::Quant(DType::Q4_0);
        }
    }
    model
}

/// The most that two f32 evaluations of `graph` may differ by, relative to the largest logit.
/// A sum of `n` terms is off by at most `n·2⁻²⁴` of its terms' magnitudes, and the longest sum
/// here has `NFF` terms; every op of the graph is allowed one such error, `ops·NFF·2⁻²⁴`, as if
/// each arrived at the logits unamplified: an estimate from the graph's size, not a proof.
fn rounding_bound(graph: &Graph) -> f32 {
    (graph.ops.len() * NFF.max(NE)) as f32 * f32::EPSILON / 2.0
}

/// A CPU backend under a name, noting every graph it executes and the phase it ran in.
struct Recording {
    cpu: CpuBackend,
    name: &'static str,
    phase: Mutex<Phase>,
    executed: Mutex<Vec<(Phase, Graph)>>,
    /// Armed by [`Recording::fail_next_execute`]: the next `execute` is refused before running
    /// the plan, as a backend failure mid-step does.
    fail_execute: std::sync::atomic::AtomicBool,
}

struct Recorded {
    graph: Graph,
    inner: Box<dyn Plan>,
}

impl Plan for Recorded {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Recording {
    fn new(cpu: CpuBackend, name: &'static str) -> Self {
        Self {
            cpu,
            name,
            phase: Mutex::new(Phase::Prefill),
            executed: Mutex::new(Vec::new()),
            fail_execute: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Refuse the next `execute` (once), before the plan runs — a step that fails mid-call.
    fn fail_next_execute(&self) {
        self.fail_execute
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// The graphs executed in `phase`, in order.
    fn graphs(&self, phase: Phase) -> Vec<Graph> {
        let executed = self.executed.lock().unwrap();
        executed
            .iter()
            .filter(|(p, _)| *p == phase)
            .map(|(_, g)| g.clone())
            .collect()
    }

    /// A report of the run so far, as a backend computing everything in f32 would file it.
    fn report(&self) -> PrecisionReport {
        let mut forwards: BTreeMap<(Phase, u64), u32> = BTreeMap::new();
        let mut tags = Vec::new();
        for (phase, graph) in self.executed.lock().unwrap().iter() {
            let id = graph_id(graph);
            let run = forwards.entry((*phase, id)).or_insert(0);
            for (index, op) in graph.ops.iter().enumerate() {
                let Some((role, name, _)) = classify(graph, op) else {
                    continue;
                };
                let linear = Precision::Linear {
                    act: Act::F32,
                    weight: Weight::F32,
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
                    kv_tile_aligned: false,
                };
                let parts: &[(Part, Option<Precision>)] = match (role, name) {
                    (_, "MoeFfn") => &[
                        (Part::Router, Some(linear)),
                        (Part::ExpertsGateUp, Some(linear)),
                        (Part::ExpertsDown, Some(linear)),
                    ],
                    (OpRole::Linear | OpRole::Router, _) => &[(Part::Whole, Some(linear))],
                    (OpRole::Attention, _) => &[(Part::Whole, Some(attention))],
                    (OpRole::KvWrite, _) => &[(Part::Whole, None)],
                };
                for &(part, prec) in parts {
                    let tag = DispatchTag {
                        phase: *phase,
                        role,
                        op: name,
                        graph: id,
                        index: index as u32,
                        part,
                        prec,
                        order: None,
                        rounds: None,
                        kv: None,
                        kernel: "test",
                        router_row: false,
                    };
                    tags.push((*run, tag));
                }
            }
            *run += 1;
        }
        PrecisionReport::from_forward_tags(
            tags.iter().map(|(f, t)| (*f, t)),
            forwards.into_iter().map(|((phase, graph), run)| {
                let f = GraphForwards {
                    run,
                    replayed: Vec::new(),
                };
                (phase, graph, f)
            }),
            [],
            [],
        )
    }
}

impl Backend for Recording {
    fn name(&self) -> &str {
        self.name
    }
    fn capabilities(&self) -> Capabilities {
        self.cpu.capabilities()
    }
    fn asks_canvas_in_graph(&self) -> bool {
        self.cpu.asks_canvas_in_graph()
    }
    fn eb_sample_stats(&self) -> bool {
        self.cpu.eb_sample_stats()
    }
    fn sc_softmax_linear(&self, rows: usize, vocab: usize, ne: usize) -> bool {
        self.cpu.sc_softmax_linear(rows, vocab, ne)
    }
    fn embed_transpose(&self, dtype: DType, ne: usize, vocab: usize) -> bool {
        self.cpu.embed_transpose(dtype, ne, vocab)
    }
    fn build_sc_embt(
        &self,
        table: &dyn Buffer,
        dtype: DType,
        dst: &dyn Buffer,
        ne: usize,
        vocab: usize,
    ) -> infr_core::Result<()> {
        self.cpu.build_sc_embt(table, dtype, dst, ne, vocab)
    }
    fn memory(&self) -> Option<&dyn DeviceMemory> {
        None
    }
    fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
        self.cpu.alloc(bytes, usage)
    }
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
        self.cpu.upload(dst, src)
    }
    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
        self.cpu.download(src, dst)
    }
    fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
        Ok(Box::new(Recorded {
            graph: graph.clone(),
            inner: self.cpu.compile(graph)?,
        }))
    }
    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
        if self
            .fail_execute
            .swap(false, std::sync::atomic::Ordering::SeqCst)
        {
            return Err(infr_core::Error::Backend("refused".into()));
        }
        let plan = plan
            .as_any()
            .downcast_ref::<Recorded>()
            .expect("a plan this backend compiled");
        let phase = *self.phase.lock().unwrap();
        self.executed
            .lock()
            .unwrap()
            .push((phase, plan.graph.clone()));
        self.cpu.execute(plan.inner.as_ref(), bindings)
    }
    fn op_phase(&self, phase: Phase) {
        *self.phase.lock().unwrap() = phase;
        self.cpu.op_phase(phase);
    }
    fn sync(&self) -> infr_core::Result<()> {
        self.cpu.sync()
    }
}

/// One slot on a [`Recording`] backend, and the logits of its last canvas step.
struct Session<'m> {
    be: Recording,
    ec: Arc<EngineConfig>,
    g: &'m Gguf,
    cfg: &'m Config,
    embd: std::sync::OnceLock<Vec<f32>>,
    state: Option<SeamKv>,
    previous: Option<Vec<f32>>,
    steps: usize,
}

impl<'m> Session<'m> {
    /// The slot, its prompt prefilled and its first token decoded.
    fn new(
        be: Recording,
        ec: Arc<EngineConfig>,
        g: &'m Gguf,
        cfg: &'m Config,
    ) -> anyhow::Result<Self> {
        let mut s = Self {
            be,
            ec,
            g,
            cfg,
            embd: std::sync::OnceLock::new(),
            state: None,
            previous: None,
            steps: 0,
        };
        s.forward(&PROMPT, 1, ForwardJob::default())?;
        Ok(s)
    }

    fn forward(&mut self, prompt: &[u32], max_new: usize, job: ForwardJob) -> anyhow::Result<()> {
        generate_dense_backend(
            &self.be,
            &crate::seam::cpu_upload_bind(&self.be.cpu),
            self.g,
            self.cfg,
            &self.ec,
            TokenEmbd::new(&self.embd, self.g, self.cfg),
            None,
            prompt,
            max_new,
            |_| {},
            &mut self.state,
            MAX_CTX,
            job,
        )
        .map(|_| ())
    }

    /// The next step of the block: the first without self-conditioning, each later one on the
    /// one before, scaled by that step's entry of [`TEMPS_INV`] as a sampler's schedule scales
    /// it. With `route` its experts are that selection.
    fn step(&mut self, route: Option<&Routing>) -> anyhow::Result<Vec<f32>> {
        let temp_inv = TEMPS_INV[self.steps];
        self.steps += 1;
        let previous = self.previous.take();
        let cfg = self.cfg;
        let logits = match route {
            None => canvas_step(previous.as_deref(), temp_inv, None, |job| {
                self.forward(&[], 0, job)
            })?,
            Some(route) => {
                tapped_step(cfg, Some(route), |tap| {
                    canvas_step(previous.as_deref(), temp_inv, Some(tap), |job| {
                        self.forward(&[], 0, job)
                    })
                })?
                .0
            }
        };
        self.previous = Some(logits.clone());
        Ok(logits)
    }
}

fn has_softmax(graph: &Graph) -> bool {
    graph.ops.iter().any(|op| matches!(op, Op::Softmax { .. }))
}

/// The in-graph canvas step answers as the host's does, at a first step and at
/// self-conditioned ones, on the CPU's f32 reference.
///
/// Both sides are conditioned on the in-graph side's logits: the in-graph one reads the ones it
/// kept, and the host is handed them, so that a step's difference does not carry the last one's.
///
/// The two evaluate one real expression in f32 and differ in the order of their sums and in
/// which products are rounded together, which [`rounding_bound`] allows for.
#[test]
fn the_in_graph_canvas_step_matches_the_host_one() {
    let (g, cfg) = open_synthetic("denoise-emulated-graph", &diffusion_gguf());
    let ec = Arc::new(EngineConfig::default());
    let session = |in_graph| {
        let cpu = CpuBackend::reference_with(ec.clone()).with_canvas_in_graph(in_graph);
        Session::new(Recording::new(cpu, "cpu"), ec.clone(), &g, &cfg).expect("prefill")
    };
    let (mut host, mut graph) = (session(false), session(true));
    for step in 0..TEMPS_INV.len() {
        let want = host.step(None).expect("host step");
        // The in-graph step reads the logits it kept itself; hand it others, which it must not
        // read.
        if step > 0 {
            graph.previous = Some(vec![0.0; CANVAS * VOCAB]);
        }
        let got = graph.step(None).expect("in-graph step");
        host.previous = Some(got.clone());
        let ran = graph.be.graphs(Phase::Denoise);
        let ran = ran.last().expect("a canvas graph");
        assert_eq!(has_softmax(ran), step > 0, "step {step}");
        let bound = rounding_bound(ran);
        let apart = worst_relative(&want, &got);
        println!("step {step}: apart {apart:e}, bound {bound:e}");
        assert!(apart <= bound, "step {step}: {apart:e} over {bound:e}");
    }
    assert!(!host.be.graphs(Phase::Denoise).iter().any(has_softmax));
}

/// What a run of the prefill, the first token and `steps` canvas steps on `be` filed.
fn recorded(be: Recording, g: &Gguf, cfg: &Config, steps: usize) -> PrecisionReport {
    let ec = Arc::new(EngineConfig::default());
    let mut s = Session::new(be, ec, g, cfg).expect("prefill");
    for _ in 0..steps {
        s.step(None).expect("recorded step");
    }
    s.be.report()
}

/// An emulated reference of `report` at `shape`, run through `steps` canvas steps; the last
/// one's logits are its `previous`.
fn emulate<'m>(
    report: &PrecisionReport,
    shape: GraphShape,
    g: &'m Gguf,
    cfg: &'m Config,
    steps: usize,
) -> anyhow::Result<Session<'m>> {
    let table = Arc::new(Emulation::from_report(report).expect("an emulable report"));
    let (ec, cpu) = shape.emulated_reference(&Arc::new(EngineConfig::default()), table);
    let mut s = Session::new(Recording::new(cpu, "cpu"), ec, g, cfg)?;
    for _ in 0..steps {
        s.step(None)?;
    }
    Ok(s)
}

/// A report of a run that built the canvas into its graph drives the emulated reference through
/// the prefill, the first token and every canvas step, and refuses a run of another number of
/// steps or a report of other graphs.
#[test]
fn an_emulated_canvas_run_takes_its_own_report_and_no_other() {
    const STEPS: usize = 3;
    let (g, cfg) = open_synthetic("denoise-emulated-report", &batched_prefill_gguf());
    let vulkan_named = || Recording::new(CpuBackend::new(), "vulkan");
    let shape = GraphShape::of(&vulkan_named(), &g, &cfg, &EngineConfig::default());
    assert!(shape.canvas_in_graph);
    let report = recorded(vulkan_named(), &g, &cfg, STEPS);
    for phase in [Phase::Prefill, Phase::Decode, Phase::Denoise] {
        assert!(!report.phase(phase).ops.is_empty(), "{phase:?}");
    }

    let run = emulate(&report, shape, &g, &cfg, STEPS).expect("the run it was made from");
    run.be.cpu.emulated_forwards_check().expect("complete");
    // A table of f32 throughout is the f32 reference, on the graphs that it emulates.
    let ec = Arc::new(EngineConfig::default());
    let cpu = CpuBackend::reference_with(ec.clone()).with_canvas_in_graph(true);
    let mut plain = Session::new(Recording::new(cpu, "cpu"), ec, &g, &cfg).expect("prefill");
    for _ in 0..STEPS {
        plain.step(None).expect("f32 step");
    }
    let bits = |s: &Session| {
        let logits = s.previous.as_ref().expect("a canvas step ran");
        logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    };
    assert_eq!(bits(&run), bits(&plain), "the last step's logits");

    let short = emulate(&report, shape, &g, &cfg, STEPS - 1).expect("fewer steps run");
    let err = short.be.cpu.emulated_forwards_check().unwrap_err();
    assert!(
        err.contains("did not execute") && err.contains("Denoise"),
        "{err}"
    );

    let err = emulate(&report, shape, &g, &cfg, STEPS + 1)
        .err()
        .expect("a step the report's run never ran");
    let err = format!("{err:#}");
    assert!(err.contains("which the GPU run ran"), "{err}");

    let host = recorded(Recording::new(CpuBackend::new(), "cpu"), &g, &cfg, STEPS);
    let err = emulate(&host, shape, &g, &cfg, STEPS)
        .err()
        .expect("a report of the host path's graphs");
    let err = format!("{err:#}");
    assert!(
        err.contains("another graph") && err.contains("Denoise"),
        "{err}"
    );
}

/// The emulated reference of the card's own run, each op of it reading what the card's op read,
/// writes what the card wrote, its cache rows and ids among them: ids bit for bit, so too the
/// int8 Linears of a card that declares their order, and everything else within `n·2⁻²³` of the
/// output's largest value, `n` being the op's longest sum and at least `BUILTIN_ULPS`. The run
/// ahead of the canvas steps is held so too, its keys and values being what their attention
/// reads.
///
/// End to end the two are not held to each other: a difference of one ulp can flip a coarser
/// rounding, f16 or int8, which each later step then grows (`docs/models/diffusion-gemma.md`).
/// Those distances are printed.
///
/// The claim is of the card it ran on, and of its integer sums. Not covered: F16-operand and
/// float sum orders in a canvas step, which the cards this was run on use none of, and what
/// fused kernels write between their ops. Nor the emulation's own f16 rounding of Q, K and V:
/// the comparison allows half an f16 step and then feeds the card's rounded value, so an
/// emulation that never rounds them passes too. Nor all of a declared order: no Linear here is
/// wider than three int8 blocks, so each lane of a kernel holds one at most. The form of the
/// term then changes no bit on this model, nor does a lane count of four or more; fewer lanes,
/// and the tree that sums them, are checked on the three-block Linears.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn an_emulated_canvas_step_writes_what_the_card_wrote_op_by_op() {
    let (g, cfg) = open_synthetic("denoise-emulated-vulkan", &quantized_canvas_gguf());
    let Some(mut probe_vk) = VulkanSlot::new(&g, &cfg) else {
        return;
    };
    let ec = Arc::new(probe_vk.vk.cfg().clone());
    let shape = GraphShape::of(&probe_vk.vk, &g, &cfg, &ec);
    assert!(shape.canvas_in_graph);
    let f32_cpu = CpuBackend::reference_with(ec.clone()).with_canvas_in_graph(true);
    let mut plain =
        Session::new(Recording::new(f32_cpu, "cpu"), ec.clone(), &g, &cfg).expect("prefill");

    // Every side runs the experts the f32 reference picked, step by step.
    let mut routes = Vec::new();
    let mut f32s = Vec::new();
    for &temp_inv in &TEMPS_INV {
        let before = plain.previous.take();
        let (logits, route) = tapped_step(&cfg, None, |tap| {
            canvas_step(before.as_deref(), temp_inv, Some(tap), |job| {
                plain.forward(&[], 0, job)
            })
        })
        .expect("f32 step");
        plain.previous = Some(logits.clone());
        f32s.push(logits);
        routes.push(route);
    }
    let card_steps = |vk: &mut VulkanSlot| -> Vec<Vec<f32>> {
        let mut previous: Option<Vec<f32>> = None;
        TEMPS_INV
            .iter()
            .zip(&routes)
            .map(|(&temp_inv, route)| {
                let (logits, _) = tapped_step(&cfg, Some(route), |tap| {
                    canvas_step(previous.as_deref(), temp_inv, Some(tap), |job| {
                        vk.forward(&[], 0, job)
                    })
                })
                .expect("Vulkan step");
                previous = Some(logits.clone());
                logits
            })
            .collect()
    };
    let untapped = card_steps(&mut probe_vk);
    infr_vulkan::op_tap::start(|_, _| true);
    let mut vk = VulkanSlot::new(&g, &cfg).expect("the device opened before");
    let card = card_steps(&mut vk);
    let tapped = infr_vulkan::op_tap::take();
    let bits =
        |steps: &[Vec<f32>]| -> Vec<u32> { steps.iter().flatten().map(|x| x.to_bits()).collect() };
    assert_eq!(
        bits(&card),
        bits(&untapped),
        "the tap changed the card's logits"
    );
    assert!(tapped.untapped.is_empty(), "{:?}", tapped.untapped);

    let report = vk.vk.precision();
    assert!(report.denoise.untagged.is_empty(), "{report}");
    // What is measured here is the card's integer sums; a card that runs these Linears in f32
    // declares none.
    if !report
        .denoise
        .linear
        .iter()
        .any(|m| matches!(m, Math::Int8(_)))
    {
        infr_testkit::note_skip(&format!("no int8 Linear in a canvas step:\n{report}"));
        return;
    }
    let table = Arc::new(Emulation::from_report(&report).expect("an emulable report"));
    let emulate = || {
        let (ec, cpu) = shape.emulated_reference(&ec, table.clone());
        Session::new(Recording::new(cpu, "cpu"), ec, &g, &cfg).expect("emulated prefill")
    };

    let forwards = Phase::ALL.map(|phase| match phase {
        Phase::Denoise => TEMPS_INV.len(),
        _ => 1,
    });
    assert_every_op_tapped(&tapped, &report, forwards);
    let feed = Rc::new(RefCell::new(Feed::new(&tapped, &report)));
    op_probe::start(feed.clone());
    let mut fed = emulate();
    for route in &routes {
        fed.step(Some(route)).expect("fed step");
    }
    op_probe::stop();
    fed.be
        .cpu
        .emulated_forwards_check()
        .expect("every forward of the card's");

    // The ops filed of a canvas step are those of the graphs that ran here that are matrix,
    // attention or KV work: neither side files a softmax, a norm or an activation function.
    let ran: BTreeSet<(u64, u32)> = fed
        .be
        .graphs(Phase::Denoise)
        .iter()
        .flat_map(|graph| {
            let id = graph_id(graph);
            graph
                .ops
                .iter()
                .enumerate()
                .filter(|&(_, op)| classify(graph, op).is_some())
                .map(move |(i, _)| (id, i as u32))
        })
        .collect();
    let filed: BTreeSet<(u64, u32)> = report.denoise.ops.keys().copied().collect();
    assert_eq!(ran, filed);

    // Every output the card wrote was compared, its cache writes among them.
    let feed = feed.borrow();
    assert_eq!(feed.left(), [], "captured and not compared");
    let compared = feed.gaps.len();
    println!(
        "{report}\n{compared} outputs compared, written short {:?}",
        feed.short
    );
    // A card that declares its int8 order is held to it; one that declares none, to the
    // rounding of its sums.
    let canvas = || feed.gaps.iter().filter(|g| g.written.0 == Phase::Denoise);
    let exact = canvas().filter(|g| g.int8 && g.exact).count();
    let bounded = canvas().filter(|g| g.int8 && !g.exact).count();
    println!("int8 outputs of canvas steps: {exact} bit for bit, {bounded} within the bound");
    if declares_int8_order(&report) {
        assert!(exact > 0, "no int8 output held to its order:\n{report}");
    } else {
        assert!(bounded > 0, "no int8 output compared:\n{report}");
    }
    let mut worst: BTreeMap<(&str, bool), (f32, f32)> = BTreeMap::new();
    for gap in &feed.gaps {
        let w = worst.entry((gap.op, gap.exact)).or_insert((0.0, gap.bound));
        if gap.apart >= w.0 {
            *w = (gap.apart, gap.bound);
        }
    }
    for ((op, exact), (apart, bound)) in &worst {
        println!("{op} exact={exact}: worst {apart:e}, bound {bound:e}");
    }

    let mut unfed = emulate();
    for (step, route) in routes.iter().enumerate() {
        let got = unfed.step(Some(route)).expect("emulated step");
        println!(
            "step {step} end to end: emulated {:e}, f32 {:e}",
            worst_relative(&card[step], &got),
            worst_relative(&card[step], &f32s[step])
        );
    }

    let over: Vec<String> = feed
        .gaps
        .iter()
        .filter(|g| g.apart.is_nan() || g.apart > g.bound)
        .map(|g| format!("{:?} {}: {:e} over {:e}", g.written, g.op, g.apart, g.bound))
        .collect();
    assert!(
        over.is_empty(),
        "{} of {} outputs:\n{}",
        over.len(),
        compared,
        over.join("\n")
    );
}

/// On the in-graph ping path (CPU with `canvas_in_graph`), a step supplied with the previous
/// step's kept logits via [`ScLogits::Supplied`] produces the exact same bits as a step reading
/// those kept logits directly from `sc_ping` via [`ScLogits::Kept`]. Also verifies that supplying
/// different logits changes the output (proving the supplied slice is actually uploaded and read).
#[test]
fn a_supplied_step_matches_the_kept_ping_logits_bit_for_bit() {
    let (g, cfg) = open_synthetic("denoise-supplied-ping-cpu", &batched_prefill_gguf());
    let ec = Arc::new(EngineConfig::default());
    let open = || {
        let cpu = CpuBackend::reference_with(ec.clone()).with_canvas_in_graph(true);
        Session::new(Recording::new(cpu, "cpu"), ec.clone(), &g, &cfg).expect("prefill")
    };
    let mut kept_session = open();
    let mut kept_steps = Vec::new();
    for _ in 0..TEMPS_INV.len() {
        kept_steps.push(kept_session.step(None).expect("kept step"));
    }

    let mut supplied_session = open();
    for (step, &temp_inv) in TEMPS_INV.iter().enumerate() {
        let sc = if step == 0 {
            ScLogits::Off
        } else {
            ScLogits::Supplied(&kept_steps[step - 1])
        };
        let got = canvas_step_with(sc, temp_inv, None, |job| {
            supplied_session.forward(&[], 0, job)
        })
        .expect("supplied step");
        let got_bits: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
        let want_bits: Vec<u32> = kept_steps[step].iter().map(|x| x.to_bits()).collect();
        assert_eq!(got_bits, want_bits, "step {step} differed from kept ping");
    }

    // Control: supplying zeroed logits on step 1 must NOT match step 1's kept logits.
    let mut alt_session = open();
    let _ = canvas_step_with(ScLogits::Off, TEMPS_INV[0], None, |job| {
        alt_session.forward(&[], 0, job)
    })
    .expect("alt step 0");
    let zeros = vec![0.0f32; CANVAS * VOCAB];
    let alt = canvas_step_with(ScLogits::Supplied(&zeros), TEMPS_INV[1], None, |job| {
        alt_session.forward(&[], 0, job)
    })
    .expect("alt step 1");
    assert_ne!(
        alt.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        kept_steps[1]
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        "supplied zeros unexpectedly matched kept logits"
    );
}

/// On a live Vulkan GPU, a canvas step supplied with the card's own kept logits via
/// [`ScLogits::Supplied`] equals, bit for bit, a step reading those kept logits directly out of
/// `sc_ping` via [`ScLogits::Kept`].
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_supplied_step_matches_the_cards_kept_logits_bit_for_bit() {
    let (g, cfg) = open_synthetic("denoise-supplied-ping-vulkan", &quantized_canvas_gguf());
    let Some(mut kept_vk) = VulkanSlot::new(&g, &cfg) else {
        return;
    };
    let mut kept_steps: Vec<Vec<f32>> = Vec::new();
    for (step, &temp_inv) in TEMPS_INV.iter().enumerate() {
        let sc = if step == 0 {
            ScLogits::Off
        } else {
            ScLogits::Kept(&[])
        };
        let logits = canvas_step_with(sc, temp_inv, None, |job| kept_vk.forward(&[], 0, job))
            .expect("kept Vulkan step");
        kept_steps.push(logits);
    }

    let mut supplied_vk = VulkanSlot::new(&g, &cfg).expect("second Vulkan slot");
    for (step, &temp_inv) in TEMPS_INV.iter().enumerate() {
        let sc = if step == 0 {
            ScLogits::Off
        } else {
            ScLogits::Supplied(&kept_steps[step - 1])
        };
        let got = canvas_step_with(sc, temp_inv, None, |job| supplied_vk.forward(&[], 0, job))
            .expect("supplied Vulkan step");
        let got_bits: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
        let want_bits: Vec<u32> = kept_steps[step].iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            got_bits, want_bits,
            "Vulkan step {step} supplied with kept logits differed from kept ping"
        );
    }
}

/// One self-conditioning canvas step with the device reducer on (`u: Some`), returning the
/// step's logits as `sc_ping` holds them (the write slot, then flipped) — the path the
/// production denoise loop takes, where the fused `Op::SoftmaxLinear` is built.
fn reduced_canvas_step(
    s: &mut Session<'_>,
    sc: ScLogits<'_>,
    temp_inv: f32,
    sample_temp_inv: f32,
    u: &[f32],
) -> anyhow::Result<Vec<f32>> {
    let canvas: Vec<u32> = (0..CANVAS as u32).map(|i| i * 3 % VOCAB as u32).collect();
    let mut logits = Vec::new();
    let mut reduced = None;
    s.forward(
        &[],
        0,
        ForwardJob {
            denoise_req: Some(crate::seam::DenoiseReq {
                canvas_tokens: &canvas,
                sc_logits: sc,
                temp_inv,
                out_logits: &mut logits,
                u: Some(u),
                sample_temp_inv,
                reduced: &mut reduced,
                device: None,
            }),
            ..Default::default()
        },
    )?;
    assert!(reduced.is_some(), "the reducer ran");
    let kv = s.state.as_ref().expect("a prefilled slot");
    let buf: &dyn Buffer =
        kv.sc_ping.as_ref().expect("the ping pair")[1 - kv.sc_ping_write].as_ref();
    let mut raw = vec![0u8; CANVAS * VOCAB * 4];
    s.be.download(buf, &mut raw)?;
    Ok(bytemuck::cast_slice(&raw).to_vec())
}

/// One self-conditioning canvas step WITHOUT the device reducer (`u: None`): the step writes its
/// logits into the ping slot and no sampler statistics, which is the state a fused
/// self-conditioning step must refuse to read.
fn unreduced_canvas_step(
    s: &mut Session<'_>,
    sc: ScLogits<'_>,
    temp_inv: f32,
) -> anyhow::Result<Vec<f32>> {
    let canvas: Vec<u32> = (0..CANVAS as u32).map(|i| i * 3 % VOCAB as u32).collect();
    let mut logits = Vec::new();
    let mut reduced = None;
    s.forward(
        &[],
        0,
        ForwardJob {
            denoise_req: Some(crate::seam::DenoiseReq {
                canvas_tokens: &canvas,
                sc_logits: sc,
                temp_inv,
                out_logits: &mut logits,
                u: None,
                sample_temp_inv: 1.0,
                reduced: &mut reduced,
                device: None,
            }),
            ..Default::default()
        },
    )?;
    assert!(reduced.is_none(), "u: None takes the full-logits path");
    Ok(logits)
}

fn op_softmax_linear_n(g: &Graph) -> usize {
    g.ops
        .iter()
        .filter(|op| matches!(op, Op::SoftmaxLinear { .. }))
        .count()
}

/// The fused self-conditioning softmax (`Op::SoftmaxLinear`, `Backend::sc_softmax_linear`): a
/// canvas step whose previous step ran the reducer builds one `Op::SoftmaxLinear` in place of
/// `Op::Softmax` + `Op::Linear`, and answers as the split pair does — the row `max` and `Z` its
/// previous step's `Op::EbSample` wrote at the sampler temperature this step conditions on, and
/// the same f16 soft-embedding projection.
#[test]
fn the_fused_self_conditioning_softmax_answers_as_the_split_pair() {
    let (g, cfg) = open_synthetic("denoise-emulated-fused-sc", &diffusion_gguf());
    let ec = Arc::new(EngineConfig::default());
    let open = |fused: bool| {
        let cpu = CpuBackend::reference_with(ec.clone())
            .with_canvas_in_graph(true)
            .with_sc_softmax_linear(fused);
        Session::new(Recording::new(cpu, "cpu"), ec.clone(), &g, &cfg).expect("prefill")
    };
    let (mut split, mut fused) = (open(false), open(true));
    let u = vec![0.5f32; CANVAS];
    // Temperatures a sampler schedule would scale by: a step conditions on the previous step's
    // sampler temperature (`denoise_block` passes step k-1's `temp_inv` as step k's divisor).
    // One self-conditioned step is compared from the same step-0 logits: a second would compound
    // the first's rounding through the diffusion loop, as `docs/models/diffusion-gemma.md` notes.
    let (t0, t1) = (1.5f32, 1.25f32);
    let a0 = reduced_canvas_step(&mut split, ScLogits::Off, t0, t0, &u).expect("split step 0");
    let b0 = reduced_canvas_step(&mut fused, ScLogits::Off, t0, t0, &u).expect("fused step 0");
    assert_eq!(
        a0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        b0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "the self-conditioning-off step builds no fused op and matches bit for bit"
    );
    assert_eq!(
        op_softmax_linear_n(fused.be.graphs(Phase::Denoise).last().unwrap()),
        0
    );
    let a = reduced_canvas_step(&mut split, ScLogits::Kept(&[]), t0, t1, &u).expect("split step");
    let b = reduced_canvas_step(&mut fused, ScLogits::Kept(&[]), t0, t1, &u).expect("fused step");
    let ran = fused.be.graphs(Phase::Denoise);
    let last = ran.last().expect("a canvas graph");
    assert_eq!(op_softmax_linear_n(last), 1, "the self-conditioned plan");
    assert!(
        !has_softmax(last),
        "the fused plan keeps no separate softmax"
    );
    let bound = rounding_bound(last);
    let apart = worst_relative(&a, &b);
    println!("fused {apart:e}, bound {bound:e}");
    assert!(apart <= bound, "fused {apart:e} over {bound:e}");
}

/// The fused plan reads the PREVIOUS step's sampler statistics: a step whose self-conditioning
/// temperature differs from the last reduced step's sampler temperature, or one handed supplied
/// logits (which carry no statistics), is refused rather than normalised by another step's rows.
#[test]
fn the_fused_self_conditioning_softmax_refuses_mismatched_statistics() {
    let (g, cfg) = open_synthetic("denoise-emulated-fused-sc-refuse", &diffusion_gguf());
    let ec = Arc::new(EngineConfig::default());
    let open = || {
        let cpu = CpuBackend::reference_with(ec.clone())
            .with_canvas_in_graph(true)
            .with_sc_softmax_linear(true);
        Session::new(Recording::new(cpu, "cpu"), ec.clone(), &g, &cfg).expect("prefill")
    };
    let u = vec![0.5f32; CANVAS];
    // A failed step clears the kept-logits validity, so each refusal gets a fresh block.
    let mut s = open();
    reduced_canvas_step(&mut s, ScLogits::Off, 1.5, 1.5, &u).expect("step 0");
    let err = reduced_canvas_step(&mut s, ScLogits::Kept(&[]), 2.0, 1.25, &u)
        .expect_err("a self-conditioning temperature the statistics were not reduced at");
    let err = format!("{err:#}");
    assert!(
        err.contains("statistics") && err.contains("temperature"),
        "{err}"
    );
    let mut s = open();
    reduced_canvas_step(&mut s, ScLogits::Off, 1.5, 1.5, &u).expect("step 0");
    let seed = vec![0.25f32; CANVAS * VOCAB];
    let err = reduced_canvas_step(&mut s, ScLogits::Supplied(&seed), 1.5, 1.25, &u)
        .expect_err("supplied logits carry no sampler statistics");
    let err = format!("{err:#}");
    assert!(err.contains("supplied logits"), "{err}");
    // The step the statistics do fit runs.
    let mut s = open();
    reduced_canvas_step(&mut s, ScLogits::Off, 1.5, 1.5, &u).expect("step 0");
    reduced_canvas_step(&mut s, ScLogits::Kept(&[]), 1.5, 1.25, &u).expect("matching step");
    // A step that runs WITHOUT the reducer overwrites the ping slot's logits and writes no
    // statistics: the next reduced step must refuse the earlier step's rows rather than
    // normalising the newer logits with them — even at the same temperature.
    let mut s = open();
    reduced_canvas_step(&mut s, ScLogits::Off, 1.5, 1.5, &u).expect("step 0");
    unreduced_canvas_step(&mut s, ScLogits::Kept(&[]), 1.5).expect("unreduced step 1");
    let err = reduced_canvas_step(&mut s, ScLogits::Kept(&[]), 1.5, 1.25, &u)
        .expect_err("statistics of a step the ping slot no longer holds");
    let err = format!("{err:#}");
    assert!(
        err.contains("statistics") && err.contains("did not reduce"),
        "{err}"
    );
    // Seed logits (a full-length `Kept` slice on a slot with no valid previous step, as after a
    // reset or a failed step) carry no statistics either: the fused step refuses them.
    let mut s = open();
    let seed = vec![0.25f32; CANVAS * VOCAB];
    let err = reduced_canvas_step(&mut s, ScLogits::Kept(&seed), 1.5, 1.5, &u)
        .expect_err("a seeded self-conditioning step has no sampler statistics");
    let err = format!("{err:#}");
    assert!(
        err.contains("statistics") && err.contains("seeded"),
        "{err}"
    );
    // Step 0 leaves statistics at its sampler temperature T; a later step that FAILS clears the
    // ping validity but not the statistics; the next call seeds the ping pair with full-length
    // logits at T — the seed must drop the earlier step's statistics, or the guard would pass and
    // the fused op would normalise the seeded logits with step 0's rows.
    let mut s = open();
    reduced_canvas_step(&mut s, ScLogits::Off, 1.5, 1.5, &u).expect("step 0");
    s.be.fail_next_execute();
    reduced_canvas_step(&mut s, ScLogits::Kept(&[]), 1.5, 1.25, &u).expect_err("the refused step");
    let err = reduced_canvas_step(&mut s, ScLogits::Kept(&seed), 1.5, 1.25, &u)
        .expect_err("seeded logits after a failed step keep no earlier statistics");
    let err = format!("{err:#}");
    assert!(
        err.contains("statistics") && err.contains("seeded"),
        "{err}"
    );
}
