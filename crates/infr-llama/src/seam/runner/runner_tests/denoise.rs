//! The canvas denoise: its lazily allocated self-conditioning buffers when making them fails,
//! the phase it files under, and the routing tap over it.
use super::harness::{bits, open_synthetic};
use super::{Config, EngineConfig, ForwardJob, Gguf, SeamKv, generate_dense_backend};
use crate::seam::routing::{RouteTap, assemble_routing, router_selected_layers};
use crate::seam::{DenoiseReq, Routing, ScLogits, TokenEmbd};
use infr_core::backend::{
    Backend, Bindings, Buffer, BufferUsage, Capabilities, DeviceMemory, Plan,
};
use infr_core::graph::Graph;
use infr_core::precision::Phase;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};
use std::sync::Mutex;

pub(super) const NE: usize = 64;
pub(super) const NFF: usize = 96;
/// Not `NE`, so the seed upload (a row of logits per canvas token) has a size of its own.
pub(super) const VOCAB: usize = 40;
pub(super) const CANVAS: usize = 8;
/// The bytes of a canvas's logits, which the seed upload writes.
const SEED_BYTES: usize = CANVAS * VOCAB * 4;
pub(super) const MAX_CTX: usize = 64;

/// A two-layer diffusion-gemma with a shared-expert MoE.
pub(super) fn diffusion_gguf() -> SyntheticModel {
    let k = |key: &str| format!("diffusion-gemma.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("diffusion-gemma".into()),
        ),
        u("block_count", 2),
        u("context_length", MAX_CTX),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", 4),
        u("attention.head_count_kv", 2),
        u("attention.key_length", 32),
        u("attention.value_length", 32),
        u("attention.key_length_swa", 16),
        u("attention.value_length_swa", 16),
        u("rope.dimension_count", 32),
        u("rope.dimension_count_swa", 16),
        (k("rope.freq_base"), Meta::F32(1.0e6)),
        (k("rope.freq_base_swa"), Meta::F32(1.0e4)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-6)),
        u("attention.sliding_window", 4),
        (
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(vec![true, true]),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(2)),
        (
            "diffusion.canvas_length".to_string(),
            Meta::U32(CANVAS as u32),
        ),
        u("expert_count", 4),
        u("expert_used_count", 2),
        u("expert_feed_forward_length", 32),
    ];
    let t = |n: String, s: Vec<usize>, f: Fill| TensorSpec::new(n, s, f);
    let embd = TensorSpec::new("v", vec![NE, VOCAB], Fill::Rand(0.5)).values();
    let rope: Vec<f32> = (0..16).map(|p| if p < 8 { 1.0 } else { 1.0e30 }).collect();
    let mut tensors = vec![
        t(
            "token_embd.weight".into(),
            vec![NE, VOCAB],
            Fill::ExactF16(embd),
        ),
        t("output_norm.weight".into(), vec![NE], Fill::Gain),
        t("rope_freqs.weight".into(), vec![16], Fill::Exact(rope)),
        t("self_cond_pre_norm.weight".into(), vec![NE], Fill::Gain),
        t(
            "self_cond_gate.weight".into(),
            vec![NE, NFF],
            Fill::Rand(0.2),
        ),
        t("self_cond_up.weight".into(), vec![NE, NFF], Fill::Rand(0.2)),
        t(
            "self_cond_down.weight".into(),
            vec![NFF, NE],
            Fill::Rand(0.2),
        ),
    ];
    for l in 0..2 {
        let w = |name: &str| format!("blk.{l}.{name}.weight");
        for n in [
            "attn_norm",
            "ffn_norm",
            "post_attention_norm",
            "post_ffw_norm",
            "post_ffw_norm_1",
            "pre_ffw_norm_2",
            "post_ffw_norm_2",
        ] {
            tensors.push(t(w(n), vec![NE], Fill::Gain));
        }
        tensors.extend([
            t(w("attn_q"), vec![NE, 4 * 16], Fill::Rand(0.3)),
            t(w("attn_k"), vec![NE, 2 * 16], Fill::Rand(0.3)),
            t(w("attn_v"), vec![NE, 2 * 16], Fill::Rand(0.3)),
            t(w("attn_q_norm"), vec![16], Fill::Gain),
            t(w("attn_k_norm"), vec![16], Fill::Gain),
            t(w("attn_output"), vec![4 * 16, NE], Fill::Rand(0.2)),
            t(w("ffn_gate"), vec![NE, NFF], Fill::Rand(0.2)),
            t(w("ffn_up"), vec![NE, NFF], Fill::Rand(0.2)),
            t(w("ffn_down"), vec![NFF, NE], Fill::Rand(0.2)),
            t(w("layer_output_scale"), vec![1], Fill::Exact(vec![0.5])),
            t(w("ffn_gate_inp"), vec![NE, 4], Fill::Rand(0.3)),
            t(w("ffn_gate_up_exps"), vec![NE, 64, 4], Fill::Rand(0.3)),
            t(w("ffn_down_exps"), vec![32, NE, 4], Fill::Rand(0.3)),
            t(format!("blk.{l}.ffn_down_exps.scale"), vec![4], Fill::Gain),
            t(format!("blk.{l}.ffn_gate_inp.scale"), vec![NE], Fill::Gain),
        ]);
    }
    SyntheticModel { meta, tensors }
}

/// The one call a [`FailingCpu`] is to refuse.
#[derive(Clone, Copy, PartialEq)]
enum Refuse {
    /// The four-byte `temp_inv` buffer's allocation.
    TempInvAlloc,
    /// The upload that seeds the ping pair.
    SeedUpload,
    /// The graph execution itself (mid-step failure after `prepare_sc_ping`).
    Execute,
}

/// The CPU backend under a chosen backend name, so the denoise runs its in-graph SC ping path
/// and reads logits back in the graph, refusing one call once.
struct FailingCpu {
    cpu: infr_cpu::CpuBackend,
    /// The name the denoise sees (`"vulkan"` or `"metal"`).
    name: &'static str,
    /// `Some(false)` to simulate a stats-less backend; `None` forwards the wrapped CPU's value.
    eb_stats: Option<bool>,
    refuse: Mutex<Option<Refuse>>,
    graphs: Mutex<Vec<Graph>>,
    /// The phase last set, and the one each execute ran in.
    phase: Mutex<Option<Phase>>,
    executed: Mutex<Vec<Option<Phase>>>,
}

impl FailingCpu {
    /// Whether to refuse this call: `true` once per armed [`Refuse`].
    fn refuses(&self, call: Refuse) -> bool {
        self.refuse
            .lock()
            .unwrap()
            .take_if(|armed| *armed == call)
            .is_some()
    }
}

impl Backend for FailingCpu {
    fn name(&self) -> &str {
        self.name
    }
    fn eb_sample_stats(&self) -> bool {
        self.eb_stats.unwrap_or_else(|| self.cpu.eb_sample_stats())
    }
    fn embed_transpose(&self, dtype: infr_core::DType, ne: usize, vocab: usize) -> bool {
        self.cpu.embed_transpose(dtype, ne, vocab)
    }
    fn build_sc_embt(
        &self,
        table: &dyn Buffer,
        dtype: infr_core::DType,
        dst: &dyn Buffer,
        ne: usize,
        vocab: usize,
    ) -> infr_core::Result<()> {
        self.cpu.build_sc_embt(table, dtype, dst, ne, vocab)
    }
    fn capabilities(&self) -> Capabilities {
        self.cpu.capabilities()
    }
    fn memory(&self) -> Option<&dyn DeviceMemory> {
        None
    }
    fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
        if bytes == 4 && usage == BufferUsage::Staging && self.refuses(Refuse::TempInvAlloc) {
            return Err(infr_core::Error::Backend("refused".into()));
        }
        self.cpu.alloc(bytes, usage)
    }
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
        if src.len() == SEED_BYTES && self.refuses(Refuse::SeedUpload) {
            return Err(infr_core::Error::Backend("refused".into()));
        }
        self.cpu.upload(dst, src)
    }
    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
        self.cpu.download(src, dst)
    }
    fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
        self.graphs.lock().unwrap().push(graph.clone());
        self.cpu.compile(graph)
    }
    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
        if self.refuses(Refuse::Execute) {
            return Err(infr_core::Error::Backend("refused".into()));
        }
        self.executed
            .lock()
            .unwrap()
            .push(*self.phase.lock().unwrap());
        self.cpu.execute(plan, bindings)
    }
    fn op_phase(&self, phase: Phase) {
        *self.phase.lock().unwrap() = Some(phase);
    }
    fn sync(&self) -> infr_core::Result<()> {
        self.cpu.sync()
    }
}

/// One slot with a prefilled prompt, ready to denoise.
struct Slot<'m> {
    be: FailingCpu,
    g: &'m Gguf,
    cfg: &'m Config,
    /// The engine config the slot's forwards run with (default: the shipped one).
    ec: EngineConfig,
    embd: std::sync::OnceLock<Vec<f32>>,
    state: Option<SeamKv>,
}

impl<'m> Slot<'m> {
    fn new(g: &'m Gguf, cfg: &'m Config) -> Self {
        Self::new_named(g, cfg, "vulkan", None)
    }

    fn new_named(g: &'m Gguf, cfg: &'m Config, name: &'static str, eb_stats: Option<bool>) -> Self {
        let mut slot = Self {
            be: FailingCpu {
                cpu: infr_cpu::CpuBackend::new(),
                name,
                eb_stats,
                refuse: Mutex::new(None),
                graphs: Mutex::new(Vec::new()),
                phase: Mutex::new(None),
                executed: Mutex::new(Vec::new()),
            },
            g,
            cfg,
            ec: EngineConfig::default(),
            embd: std::sync::OnceLock::new(),
            state: None,
        };
        slot.forward(&[3, 1, 4, 1, 5], 1, ForwardJob::default())
            .expect("prompt prefill");
        slot
    }

    /// The same slot, its forwards run with `ec` (its later steps, not the prefill).
    fn with_ec(mut self, ec: EngineConfig) -> Self {
        self.ec = ec;
        self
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

    /// A self-conditioned step, the first on this slot, so the ping pair is made and seeded.
    fn self_conditioned_step(&mut self) -> anyhow::Result<Vec<f32>> {
        self.step(true, None)
    }

    /// A step without self-conditioning, which answers alike however many steps the slot ran.
    fn plain_step(&mut self) -> anyhow::Result<Vec<f32>> {
        self.step(false, None)
    }

    /// One canvas step, self-conditioned where `sc`, with a routing tap.
    fn step(&mut self, sc: bool, route: Option<&mut RouteTap<'_>>) -> anyhow::Result<Vec<f32>> {
        let previous = sc.then(previous_logits);
        canvas_step(previous.as_deref(), TEMP_INV, route, |job| {
            self.forward(&[], 0, job)
        })
    }

    /// A tapped step forced along `forced`, and the routers' own selection over its canvas.
    fn routed_step(&mut self, forced: Option<&Routing>) -> anyhow::Result<(Vec<f32>, Routing)> {
        let cfg = self.cfg;
        tapped_step(cfg, forced, |route| self.step(false, Some(route)))
    }
}

/// The self-conditioning temperature divisor of a step whose test does not vary it.
const TEMP_INV: f32 = 1.5;

/// Some logits of a step before this slot's first, which it can condition on.
fn previous_logits() -> Vec<f32> {
    (0..CANVAS * VOCAB)
        .map(|i| (i * 7 % 23) as f32 * 0.5)
        .collect()
}

/// One canvas step through `forward`, and the canvas logits, with self-conditioning `sc_logits`.
pub(super) fn canvas_step_with(
    sc_logits: ScLogits<'_>,
    temp_inv: f32,
    route: Option<&mut RouteTap<'_>>,
    forward: impl FnOnce(ForwardJob<'_, '_>) -> anyhow::Result<()>,
) -> anyhow::Result<Vec<f32>> {
    let canvas: Vec<u32> = (0..CANVAS as u32).map(|i| i * 3 % VOCAB as u32).collect();
    let mut logits = Vec::new();
    let mut reduced = None;
    forward(ForwardJob {
        denoise_req: Some(DenoiseReq {
            canvas_tokens: &canvas,
            sc_logits,
            temp_inv,
            out_logits: &mut logits,
            u: None,
            sample_temp_inv: 1.0,
            reduced: &mut reduced,
            device: None,
        }),
        route,
        ..Default::default()
    })?;
    Ok(logits)
}

/// One canvas step through `forward`, and the canvas logits. It is self-conditioned on
/// `previous` where given; a backend that keeps the previous step's logits itself reads those,
/// and `previous` only on its slot's first step.
pub(super) fn canvas_step(
    previous: Option<&[f32]>,
    temp_inv: f32,
    route: Option<&mut RouteTap<'_>>,
    forward: impl FnOnce(ForwardJob<'_, '_>) -> anyhow::Result<()>,
) -> anyhow::Result<Vec<f32>> {
    let sc = match previous {
        None => ScLogits::Off,
        Some(s) => ScLogits::Kept(s),
    };
    canvas_step_with(sc, temp_inv, route, forward)
}

/// `step` with a tap forced along `forced`: its logits and the routers' own selection.
pub(super) fn tapped_step(
    cfg: &Config,
    forced: Option<&Routing>,
    step: impl FnOnce(&mut RouteTap<'_>) -> anyhow::Result<Vec<f32>>,
) -> anyhow::Result<(Vec<f32>, Routing)> {
    let mut tap = RouteTap {
        forced,
        scores: false,
        taken: Vec::new(),
    };
    let logits = step(&mut tap)?;
    let mc = cfg.moe.as_ref().expect("a routed model");
    let own = assemble_routing(router_selected_layers(cfg), mc, &tap.taken, CANVAS, false)?;
    Ok((logits, own))
}

/// A step whose `call` is refused fails, and the next one answers as on a slot that never saw
/// the failure.
fn the_next_step_is_unharmed_by_a_refused(call: Refuse, tag: &str) {
    let (g, cfg) = open_synthetic(tag, &diffusion_gguf());
    let expected = Slot::new(&g, &cfg)
        .self_conditioned_step()
        .expect("unhindered step");

    let mut slot = Slot::new(&g, &cfg);
    *slot.be.refuse.lock().unwrap() = Some(call);
    let err = slot.self_conditioned_step().expect_err("the refused step");
    assert!(err.to_string().contains("refused"), "{err:#}");
    let kv = slot.state.as_ref().expect("the prefilled slot");
    assert!(kv.sc_ping.is_none(), "the slot kept a ping pair");
    assert!(
        !kv.sc_ping_valid,
        "the slot marked an unallocated ping pair valid"
    );
    assert!(
        kv.sc_temp_inv_buf.is_none(),
        "the slot kept a `temp_inv` buffer"
    );
    let got = slot.self_conditioned_step().expect("the step after");
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got), bits(&expected));
}

#[test]
fn a_failed_temp_inv_allocation_leaves_the_denoise_slot_as_it_was() {
    the_next_step_is_unharmed_by_a_refused(Refuse::TempInvAlloc, "denoise-temp-inv");
}

#[test]
fn a_failed_seed_upload_leaves_the_denoise_slot_as_it_was() {
    the_next_step_is_unharmed_by_a_refused(Refuse::SeedUpload, "denoise-seed");
}

/// A failed step leaves `sc_ping_valid` clear so a subsequent `ScLogits::Kept(&[])` cannot
/// silently read zeroed or stale ping logits, while full-length kept logits re-seed and
/// `ScLogits::Supplied` works cleanly and restores validity on success.
#[test]
fn a_failed_step_clears_ping_validity_and_refuses_empty_kept_logits() {
    let (g, cfg) = open_synthetic("denoise-stale-ping-after-fail", &diffusion_gguf());
    let seed = previous_logits();
    let expected_seeded = Slot::new(&g, &cfg)
        .self_conditioned_step()
        .expect("reference seeded step");

    // 1. First step (`Off`) allocates `sc_ping` and fails in `execute`: `sc_ping_valid` must
    // remain `false`, so `Kept(&[])` errors instead of reading zeros, and `Kept(&seed)` re-seeds.
    let mut slot = Slot::new(&g, &cfg);
    *slot.be.refuse.lock().unwrap() = Some(Refuse::Execute);
    canvas_step_with(ScLogits::Off, TEMP_INV, None, |job| {
        slot.forward(&[], 0, job)
    })
    .expect_err("the refused step 0");
    {
        let kv = slot.state.as_ref().expect("slot initialized");
        assert!(kv.sc_ping.is_some(), "ping pair was allocated");
        assert!(!kv.sc_ping_valid, "failed step 0 must not mark ping valid");
    }
    let err = canvas_step_with(ScLogits::Kept(&[]), TEMP_INV, None, |job| {
        slot.forward(&[], 0, job)
    })
    .expect_err("Kept(&[]) after failed step 0 must be rejected");
    assert!(err.to_string().contains("seed logits"), "{err:#}");

    let reseeded = canvas_step_with(ScLogits::Kept(&seed), TEMP_INV, None, |job| {
        slot.forward(&[], 0, job)
    })
    .expect("full-length Kept(&seed) after failed step 0 must re-seed");
    assert_eq!(bits(&reseeded), bits(&expected_seeded));
    assert!(
        slot.state.as_ref().expect("slot").sc_ping_valid,
        "successful step must mark ping valid"
    );

    // 2. After a valid step, a failed `Kept(&[])` step clears `sc_ping_valid` before execution,
    // so the next `Kept(&[])` errors instead of reading the older step's stale logits.
    *slot.be.refuse.lock().unwrap() = Some(Refuse::Execute);
    canvas_step_with(ScLogits::Kept(&[]), TEMP_INV, None, |job| {
        slot.forward(&[], 0, job)
    })
    .expect_err("the refused step 1");
    assert!(
        !slot.state.as_ref().expect("slot").sc_ping_valid,
        "failed step 1 must clear sc_ping_valid"
    );
    let err = canvas_step_with(ScLogits::Kept(&[]), TEMP_INV, None, |job| {
        slot.forward(&[], 0, job)
    })
    .expect_err("Kept(&[]) after failed step 1 must be rejected");
    assert!(err.to_string().contains("seed logits"), "{err:#}");

    // 3. `ScLogits::Supplied` works cleanly when `sc_ping_valid` is clear, and on success sets
    // `sc_ping_valid` so the following `Kept(&[])` matches an unhindered `Supplied` -> `Kept`.
    let mut ref_slot = Slot::new(&g, &cfg);
    let ref_supplied = canvas_step_with(ScLogits::Supplied(&seed), TEMP_INV, None, |job| {
        ref_slot.forward(&[], 0, job)
    })
    .expect("reference supplied step");
    let ref_kept = canvas_step_with(ScLogits::Kept(&[]), TEMP_INV, None, |job| {
        ref_slot.forward(&[], 0, job)
    })
    .expect("reference kept step after supplied");

    let got_supplied = canvas_step_with(ScLogits::Supplied(&seed), TEMP_INV, None, |job| {
        slot.forward(&[], 0, job)
    })
    .expect("Supplied after failed step must work");
    assert_eq!(bits(&got_supplied), bits(&ref_supplied));
    assert!(slot.state.as_ref().expect("slot").sc_ping_valid);
    let got_kept = canvas_step_with(ScLogits::Kept(&[]), TEMP_INV, None, |job| {
        slot.forward(&[], 0, job)
    })
    .expect("Kept(&[]) after successful Supplied");
    assert_eq!(bits(&got_kept), bits(&ref_kept));

    // 4. Starting a non-SC step (`Off`) that fails also clears `sc_ping_valid`.
    *slot.be.refuse.lock().unwrap() = Some(Refuse::Execute);
    canvas_step_with(ScLogits::Off, TEMP_INV, None, |job| {
        slot.forward(&[], 0, job)
    })
    .expect_err("the refused Off step");
    assert!(
        !slot.state.as_ref().expect("slot").sc_ping_valid,
        "failed Off step must clear sc_ping_valid"
    );
    canvas_step_with(ScLogits::Kept(&[]), TEMP_INV, None, |job| {
        slot.forward(&[], 0, job)
    })
    .expect_err("Kept(&[]) after failed Off step must be rejected");

    // 5. Resetting the slot clears `sc_ping_valid`.
    let _ = canvas_step_with(ScLogits::Off, TEMP_INV, None, |job| {
        slot.forward(&[], 0, job)
    })
    .expect("valid Off step before reset");
    assert!(slot.state.as_ref().expect("slot").sc_ping_valid);
    slot.state.as_mut().expect("slot").reset();
    assert!(!slot.state.as_ref().expect("slot").sc_ping_valid);
    slot.forward(&[3, 1, 4, 1, 5], 1, ForwardJob::default())
        .expect("re-prefill after reset");
    canvas_step_with(ScLogits::Kept(&[]), TEMP_INV, None, |job| {
        slot.forward(&[], 0, job)
    })
    .expect_err("Kept(&[]) after slot reset must be rejected");
}

/// DiffusionGemma's router input is one pre-scaled `RmsNorm` (no `Scale` + `MulVec`), and its
/// per-layer output scale is folded into the gemma `post_ffw` `RmsNormAdd`.
#[test]
fn diffusion_router_norm_and_layer_scale_are_folded() {
    use infr_core::graph::Op;
    let (g, cfg) = open_synthetic("diffusion-router-prescale", &diffusion_gguf());
    let mut slot = Slot::new(&g, &cfg);
    slot.self_conditioned_step().expect("denoise step");
    let graphs = slot.be.graphs.lock().unwrap();
    assert!(!graphs.is_empty());
    let mut saw_scaled_rmsnorm_add = false;
    for graph in graphs.iter() {
        for op in &graph.ops {
            assert!(
                !matches!(op, Op::MulVec { .. }),
                "diffusion router must not emit Op::MulVec after pre-scaling"
            );
            if let Op::RmsNormAdd { scale, .. } = op
                && (*scale - 0.5).abs() < 1e-6
            {
                saw_scaled_rmsnorm_add = true;
            }
            if let Op::Scale { s, .. } = op {
                assert!(
                    (*s - 0.5).abs() > 1e-6,
                    "standalone end-of-layer Op::Scale(0.5) must fold into RmsNormAdd"
                );
            }
        }
    }
    assert!(
        saw_scaled_rmsnorm_add,
        "gemma4 layer_output_scale must fold into an Op::RmsNormAdd"
    );
}

/// `r` with every selection moved to the next expert, so no position runs what its router picked.
pub(super) fn shifted(r: &Routing) -> Routing {
    let mut out = r.clone();
    for id in &mut out.ids {
        *id = (*id + 1) % r.n_expert as u32;
    }
    out
}

#[test]
fn a_canvas_step_runs_in_its_own_phase_and_leaves_the_backend_decoding() {
    let (g, cfg) = open_synthetic("denoise-phase", &diffusion_gguf());
    let mut slot = Slot::new(&g, &cfg);
    let prefilled = slot.be.executed.lock().unwrap().len();
    slot.self_conditioned_step().expect("denoise step");
    let executed = slot.be.executed.lock().unwrap()[prefilled..].to_vec();
    assert_eq!(executed, [Some(Phase::Denoise)]);
    assert_eq!(*slot.be.phase.lock().unwrap(), Some(Phase::Decode));
}

#[test]
fn a_failed_canvas_step_leaves_the_backend_decoding() {
    let (g, cfg) = open_synthetic("denoise-phase-error", &diffusion_gguf());
    let mut slot = Slot::new(&g, &cfg);
    *slot.be.refuse.lock().unwrap() = Some(Refuse::SeedUpload);
    slot.self_conditioned_step().expect_err("the refused step");
    assert_eq!(*slot.be.phase.lock().unwrap(), Some(Phase::Decode));
}

/// The routers' selection is read back per canvas row, and another run runs on the one it is
/// given: its own reproduces its logits bit for bit, a shifted one does not, and the plan of an
/// untapped step is not reused for a tapped one, nor the other way round.
#[test]
fn a_canvas_step_records_and_takes_a_routing() {
    let (g, cfg) = open_synthetic("denoise-route", &diffusion_gguf());
    let plain = Slot::new(&g, &cfg).plain_step().expect("untapped step");

    let mut slot = Slot::new(&g, &cfg);
    let first = slot.plain_step().expect("untapped step");
    let (read_back, own) = slot.routed_step(None).expect("recording step");
    assert_eq!(own.positions(), CANVAS);
    assert_eq!(own.layers, [0, 1]);
    assert_eq!(bits(&first), bits(&plain));
    assert_eq!(
        bits(&read_back),
        bits(&plain),
        "reading the selection back changes nothing"
    );

    let (same, _) = slot.routed_step(Some(&own)).expect("forced on its own");
    assert_eq!(bits(&same), bits(&plain));
    let other = shifted(&own);
    let (moved, still_own) = slot.routed_step(Some(&other)).expect("forced elsewhere");
    assert_ne!(
        bits(&moved),
        bits(&plain),
        "the forced selection did not run"
    );
    // The first layer's router reads the same rows under either selection.
    assert_eq!(still_own.ids_at(0, 0), own.ids_at(0, 0));
    let after = slot.plain_step().expect("untapped step after");
    assert_eq!(bits(&after), bits(&plain));
}

#[test]
fn a_routing_that_is_not_the_canvas_is_refused() {
    let (g, cfg) = open_synthetic("denoise-route-shape", &diffusion_gguf());
    let mut slot = Slot::new(&g, &cfg);
    let (_, own) = slot.routed_step(None).expect("recording step");
    let k = own.layers.len() * own.n_used;
    let mut short = own.clone();
    short.ids.truncate((CANVAS - 1) * k);
    let mut long = own.clone();
    long.ids.extend_from_within(..k);
    let mut one_layer = own.clone();
    one_layer.layers.pop();
    let mut wider = own.clone();
    wider.n_expert += 1;
    for (bad, says) in [
        (&short, "a canvas of 8 rows takes"),
        (&long, "a canvas of 8 rows takes"),
        (&one_layer, "the forced routing is for layers"),
        (&wider, "the forced routing is for layers"),
    ] {
        let executed = slot.be.executed.lock().unwrap().len();
        let err = slot
            .routed_step(Some(bad))
            .expect_err("refused")
            .to_string();
        assert!(err.contains(says), "{err}");
        assert_eq!(slot.be.executed.lock().unwrap().len(), executed, "it ran");
    }
}

/// One canvas step with host draws, reduced on the backend by the folded `Op::EbSample`.
fn reduced_canvas_step(
    slot: &mut Slot<'_>,
    u: &[f32],
    sample_temp_inv: f32,
) -> anyhow::Result<crate::seam::EbReduced> {
    let canvas: Vec<u32> = (0..CANVAS as u32).map(|i| i * 3 % VOCAB as u32).collect();
    let mut logits = Vec::new();
    let mut reduced = None;
    slot.forward(
        &[],
        0,
        ForwardJob {
            denoise_req: Some(DenoiseReq {
                canvas_tokens: &canvas,
                sc_logits: ScLogits::Off,
                temp_inv: TEMP_INV,
                out_logits: &mut logits,
                u: Some(u),
                sample_temp_inv,
                reduced: &mut reduced,
                device: None,
            }),
            ..Default::default()
        },
    )?;
    assert!(logits.is_empty(), "the reduced step downloaded logits");
    Ok(reduced.expect("the step reduced on the device"))
}

/// With host draws the denoise graph folds `Op::EbSample` into the forward itself: the step is
/// ONE execute (no separate reducer submit), its argmax/entropy/sampled equal the host reduction
/// of the same step's logits, and the session keeps the row max/Z outputs the shader wrote.
#[test]
fn the_denoise_step_reduces_in_its_own_submit() {
    let u: Vec<f32> = (0..CANVAS as u32)
        .map(|i| (i as f32 + 0.5) / CANVAS as f32)
        .collect();
    let sample_temp_inv = 1.3f32;

    let (g, cfg) = open_synthetic("denoise-folded-eb-full", &diffusion_gguf());
    let mut full = Slot::new(&g, &cfg);
    let logits = full.plain_step().expect("full-logits step");
    let want = infr_cpu::eb_sample_rows(&logits, VOCAB, &u, sample_temp_inv);

    let (g2, cfg2) = open_synthetic("denoise-folded-eb-reduced", &diffusion_gguf());
    let mut slot = Slot::new(&g2, &cfg2);
    let executed = slot.be.executed.lock().unwrap().len();
    let got = reduced_canvas_step(&mut slot, &u, sample_temp_inv).expect("reduced step");
    assert_eq!(
        slot.be.executed.lock().unwrap().len(),
        executed + 1,
        "the step must be one submit"
    );
    {
        let graphs = slot.be.graphs.lock().unwrap();
        let denoise = graphs
            .iter()
            .rev()
            .find(|g| {
                g.ops
                    .iter()
                    .any(|op| matches!(op, infr_core::graph::Op::EbSample { .. }))
            })
            .expect("the denoise graph folds Op::EbSample");
        let n = denoise
            .ops
            .iter()
            .filter(|op| matches!(op, infr_core::graph::Op::EbSample { .. }))
            .count();
        assert_eq!(n, 1, "exactly one folded EbSample");
    }
    for r in 0..CANVAS {
        assert_eq!(
            (got.argmax[r], got.entropy[r], got.sampled[r]),
            want[r],
            "row {r}: the folded reducer differs from the host reduction"
        );
    }

    // The shader's max/Z outputs for the fused-softmax op are present and right.
    let kv = slot.state.as_ref().expect("kv");
    let bufs = kv.eb_bufs.as_ref().expect("reducer buffers");
    let max_buf = bufs.max.as_ref().expect("Vulkan-style graph writes max");
    let z_buf = bufs.z.as_ref().expect("Vulkan-style graph writes Z");
    let mut max_words = vec![0u32; CANVAS];
    slot.be
        .download(max_buf.as_ref(), bytemuck::cast_slice_mut(&mut max_words))
        .expect("download max");
    let mut z_words = vec![0u32; CANVAS];
    slot.be
        .download(z_buf.as_ref(), bytemuck::cast_slice_mut(&mut z_words))
        .expect("download Z");
    for r in 0..CANVAS {
        let row = &logits[r * VOCAB..(r + 1) * VOCAB];
        let mut m = f32::NEG_INFINITY;
        for &raw in row {
            let z = raw * sample_temp_inv;
            if z > m {
                m = z;
            }
        }
        let z_sum: f32 = row
            .iter()
            .map(|&raw| infr_core::math::exp(raw * sample_temp_inv - m))
            .sum();
        let got_max = f32::from_bits(max_words[r]);
        let got_z = f32::from_bits(z_words[r]);
        assert_eq!(got_max, m, "row {r}: max z");
        let rel = (got_z - z_sum).abs() / z_sum.abs().max(1e-6);
        assert!(rel < 1e-4, "row {r}: Z {got_z}, want {z_sum} (rel {rel})");
    }
}

/// A backend that reports no `dst_max`/`dst_z` support still folds the sampler op into the
/// denoise graph and returns the same reduced triple, declaring neither stats output.
#[test]
fn a_backend_without_sampler_stats_gets_no_stats_outputs() {
    let u: Vec<f32> = (0..CANVAS as u32)
        .map(|i| (i as f32 + 0.5) / CANVAS as f32)
        .collect();
    let sample_temp_inv = 1.3f32;

    let (g, cfg) = open_synthetic("denoise-folded-eb-metal-full", &diffusion_gguf());
    let mut full = Slot::new(&g, &cfg);
    let logits = full.plain_step().expect("full-logits step");
    let want = infr_cpu::eb_sample_rows(&logits, VOCAB, &u, sample_temp_inv);

    let (g2, cfg2) = open_synthetic("denoise-folded-eb-metal-run", &diffusion_gguf());
    let mut slot = Slot::new_named(&g2, &cfg2, "metal", Some(false));
    let got = reduced_canvas_step(&mut slot, &u, sample_temp_inv).expect("reduced step");
    for r in 0..CANVAS {
        assert_eq!(
            (got.argmax[r], got.entropy[r], got.sampled[r]),
            want[r],
            "row {r}: the folded reducer differs from the host reduction"
        );
    }
    let kv = slot.state.as_ref().expect("kv");
    let bufs = kv.eb_bufs.as_ref().expect("reducer buffers");
    assert!(
        bufs.max.is_none() && bufs.z.is_none(),
        "a no-stats backend must not allocate the max/Z buffers"
    );
    let graphs = slot.be.graphs.lock().unwrap();
    let stats = graphs
        .iter()
        .rev()
        .flat_map(|g| g.ops.iter())
        .find_map(|op| match op {
            infr_core::graph::Op::EbSample { dst_max, dst_z, .. } => Some((*dst_max, *dst_z)),
            _ => None,
        })
        .expect("the denoise graph folds Op::EbSample");
    assert_eq!(
        stats,
        (None, None),
        "the folded sampler declares no stats outputs"
    );
}

/// Metal's shape since its `dg_eb_sample` writes the row `max`/`Z` statistics: a backend whose
/// `Op::EbSample` answers `eb_sample_stats()` true but that does not fuse the self-conditioning
/// softmax into its `sc_embT` GEMM (`Backend::sc_softmax_linear` stays `false`). The denoise plan
/// declares the statistics outputs and keeps the split `Op::Softmax` + `Op::Linear` — never
/// `Op::SoftmaxLinear`, which Metal refuses at compile time — so the statistics are written for
/// the plan that declares them and nothing on Metal consumes them yet.
#[test]
fn a_stats_backend_without_the_fused_softmax_keeps_the_split_plan() {
    let (g, cfg) = open_synthetic("denoise-stats-split-sc", &diffusion_gguf());
    // The wrapped CPU's `eb_sample_stats()` (true) under Metal's name; `sc_softmax_linear` is the
    // trait default `false`, which is what `MetalBackend` answers.
    let mut slot = Slot::new_named(&g, &cfg, "metal", None);
    let canvas: Vec<u32> = (0..CANVAS as u32).map(|i| i * 3 % VOCAB as u32).collect();
    let previous = previous_logits();
    let u: Vec<f32> = (0..CANVAS as u32)
        .map(|i| (i as f32 + 0.5) / CANVAS as f32)
        .collect();
    let mut logits = Vec::new();
    let mut reduced = None;
    slot.forward(
        &[],
        0,
        ForwardJob {
            denoise_req: Some(DenoiseReq {
                canvas_tokens: &canvas,
                sc_logits: ScLogits::Kept(&previous),
                temp_inv: TEMP_INV,
                out_logits: &mut logits,
                u: Some(&u),
                sample_temp_inv: 1.3,
                reduced: &mut reduced,
                device: None,
            }),
            ..Default::default()
        },
    )
    .expect("self-conditioned reduced step");
    assert!(
        !slot
            .be
            .graphs
            .lock()
            .unwrap()
            .iter()
            .flat_map(|g| g.ops.iter())
            .any(|op| matches!(op, infr_core::graph::Op::SoftmaxLinear { .. })),
        "Metal refuses Op::SoftmaxLinear, so no plan may hold one"
    );
    let graphs = slot.be.graphs.lock().unwrap();
    assert!(
        graphs.iter().any(|g| g.ops.iter().any(
            |op| matches!(op, infr_core::graph::Op::Softmax { dim, .. } if *dim == VOCAB as u32)
        )),
        "the self-conditioning softmax stays its own Op::Softmax"
    );
    let stats = graphs
        .iter()
        .rev()
        .flat_map(|g| g.ops.iter())
        .find_map(|op| match op {
            infr_core::graph::Op::EbSample { dst_max, dst_z, .. } => Some((*dst_max, *dst_z)),
            _ => None,
        })
        .expect("the denoise graph folds Op::EbSample");
    assert!(
        stats.0.is_some() && stats.1.is_some(),
        "a stats backend's folded sampler declares the max/Z outputs, got {stats:?}"
    );
    let bufs = slot
        .state
        .as_ref()
        .expect("kv")
        .eb_bufs
        .as_ref()
        .expect("reducer buffers");
    assert!(
        bufs.max.is_some() && bufs.z.is_some(),
        "the statistics buffers are allocated to receive the outputs"
    );
}

/// The experimental sparse self-conditioning knob (`kernels.exp_sparse_sc`): off by default no
/// denoise plan holds `Op::ExpSparseSoft` and the SC plan keeps the dense full-vocab
/// `Op::Softmax`; on, the SC plan holds `Op::ExpSparseSoft` and drops that softmax, and the
/// step runs with the row-major gather table and the dropped-mass output.
#[test]
fn the_sparse_self_conditioning_knob_selects_the_exp_plan_only_when_on() {
    let is_exp = |g: &Graph| {
        g.ops
            .iter()
            .any(|op| matches!(op, infr_core::graph::Op::ExpSparseSoft { .. }))
    };
    let is_sc_softmax = |g: &Graph| {
        g.ops.iter().any(
            |op| matches!(op, infr_core::graph::Op::Softmax { dim, .. } if *dim == VOCAB as u32),
        )
    };

    let (g, cfg) = open_synthetic("exp-sparse-sc-off", &diffusion_gguf());
    let mut dense = Slot::new(&g, &cfg);
    let dense_logits = dense.self_conditioned_step().expect("dense step");
    {
        let graphs = dense.be.graphs.lock().unwrap();
        assert!(
            !graphs.iter().any(is_exp),
            "the knob is off by default: no Op::ExpSparseSoft"
        );
        assert!(
            graphs.iter().any(is_sc_softmax),
            "the dense SC plan keeps the full-vocab softmax"
        );
    }
    assert!(
        dense_logits.iter().all(|v| v.is_finite()),
        "dense logits finite"
    );

    let mut ec = EngineConfig::default();
    ec.kernels.exp_sparse_sc = true;
    let (g, cfg) = open_synthetic("exp-sparse-sc-on", &diffusion_gguf());
    let mut sparse = Slot::new(&g, &cfg).with_ec(ec);
    let sparse_logits = sparse.self_conditioned_step().expect("sparse step");
    {
        let graphs = sparse.be.graphs.lock().unwrap();
        assert!(
            graphs.iter().any(is_exp),
            "the sparse knob builds Op::ExpSparseSoft"
        );
        assert!(
            !graphs.iter().any(is_sc_softmax),
            "the sparse SC plan drops the full-vocab softmax"
        );
    }
    assert!(
        sparse_logits.iter().all(|v| v.is_finite()),
        "sparse logits finite"
    );
    assert_eq!(sparse_logits.len(), dense_logits.len());
}

/// One Vulkan slot with a prefilled prompt: [`Slot`]'s twin on the device.
#[cfg(vulkan_backend)]
pub(super) struct VulkanSlot<'m> {
    pub(super) vk: infr_vulkan::VulkanBackend,
    g: &'m Gguf,
    cfg: &'m Config,
    embd: std::sync::OnceLock<Vec<f32>>,
    state: Option<SeamKv>,
}

#[cfg(vulkan_backend)]
impl<'m> VulkanSlot<'m> {
    /// `None`, with the skip noted, where no Vulkan device opens.
    pub(super) fn new(g: &'m Gguf, cfg: &'m Config) -> Option<Self> {
        Self::new_configured(g, cfg, |_| {})
    }

    /// [`Self::new`] with the device config edited by `edit` before the backend opens.
    pub(super) fn new_configured(
        g: &'m Gguf,
        cfg: &'m Config,
        edit: impl FnOnce(&mut infr_core::config::Config),
    ) -> Option<Self> {
        let mut ec = infr_testkit::env_device_config();
        edit(&mut ec);
        let ec = std::sync::Arc::new(ec);
        let vk = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(ec))?;
        vk.record_precision();
        let mut slot = Self {
            vk,
            g,
            cfg,
            embd: std::sync::OnceLock::new(),
            state: None,
        };
        slot.forward(&[3, 1, 4, 1, 5], 1, ForwardJob::default())
            .expect("prompt prefill");
        Some(slot)
    }

    pub(super) fn forward(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        job: ForwardJob,
    ) -> anyhow::Result<()> {
        let _scope = crate::seam::enter_model_scope(&self.vk, self.cfg, self.g);
        generate_dense_backend(
            &self.vk,
            &crate::seam::vulkan_upload_bind(&self.vk, self.g, self.cfg),
            self.g,
            self.cfg,
            self.vk.cfg(),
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

    fn routed_step(&mut self, forced: Option<&Routing>) -> anyhow::Result<(Vec<f32>, Routing)> {
        let cfg = self.cfg;
        tapped_step(cfg, forced, |route| {
            canvas_step(None, TEMP_INV, Some(route), |job| self.forward(&[], 0, job))
        })
    }
}

/// [`diffusion_gguf`] with a quantized `token_embd` table (`Q8_0`: `NE = 64` is two 32-element
/// blocks a row) — the dtype class, and the same `dqblk` decode path, the real 26B model's Q6_K
/// table takes through `embed_gather` and `embed_transpose`.
#[cfg(vulkan_backend)]
fn quantized_token_embd_gguf() -> SyntheticModel {
    let mut model = diffusion_gguf();
    for t in &mut model.tensors {
        if t.name == "token_embd.weight" {
            t.fill = Fill::Quant(infr_core::DType::Q8_0);
        }
    }
    model
}

/// The DiffusionGemma session start on the card builds `sc_embT` from the resident `token_embd`
/// table (`Backend::build_sc_embt`) and gathers the canvas rows in the denoise graph
/// (`Op::EmbedGather`), so the host f32 table is never materialized — and what the kernel writes
/// is the host build's transpose bit for bit, for an f16 table and for a quantized (Q8_0) one
/// (the rounding at f16 midpoints and the Q6_K-specific decode are pinned by
/// `embed_transpose_writes_the_transposed_f16_table` in `infr-vulkan`; a Q6_K synthetic table
/// here would need `NE >= 256`, which the canvas fixture does not carry).
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn the_device_session_start_builds_sc_embt_bit_for_bit() {
    for (tag, model, dtype) in [
        (
            "sc-embt-device-vulkan",
            diffusion_gguf(),
            infr_core::DType::F16,
        ),
        (
            "sc-embt-device-q8-0-vulkan",
            quantized_token_embd_gguf(),
            infr_core::DType::Q8_0,
        ),
    ] {
        let (g, cfg) = open_synthetic(tag, &model);
        let Some(mut vk) = VulkanSlot::new(&g, &cfg) else {
            return;
        };
        assert!(
            vk.vk.embed_transpose(dtype, NE, VOCAB),
            "the card takes the device session start on the {dtype:?} synthetic table"
        );
        // Step 0 (SC off) and the first self-conditioned step build the SC plan and `sc_embT`.
        canvas_step(None, TEMP_INV, None, |job| vk.forward(&[], 0, job)).expect("step 0");
        let seed = previous_logits();
        canvas_step(Some(&seed), TEMP_INV, None, |job| vk.forward(&[], 0, job))
            .expect("self-conditioned step");
        assert!(
            vk.embd.get().is_none(),
            "{tag}: the device session start materialized the host f32 token_embd table"
        );
        let device = std::sync::Arc::clone(
            vk.state
                .as_ref()
                .expect("session state")
                .sc_embt
                .as_ref()
                .expect("sc_embT built"),
        );
        // The host build (reading the host f32 table, which it materializes) is the reference.
        let host = crate::seam::sc::build_sc_embt(
            &vk.vk,
            None,
            TokenEmbd::new(&vk.embd, &g, &cfg),
            NE,
            VOCAB,
        )
        .expect("host build");
        let read = |buf: &dyn Buffer| -> Vec<u8> {
            let mut bytes = vec![0u8; NE * VOCAB * 2];
            vk.vk.download(buf, &mut bytes).expect("download sc_embT");
            bytes
        };
        let (got, want) = (read(device.as_ref()), read(host.as_ref()));
        let f16_at = |bytes: &[u8], i: usize| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        let same = |a: u16, b: u16| a == b || (a & 0x7FFF == 0 && b & 0x7FFF == 0);
        for i in 0..NE * VOCAB {
            let (a, b) = (f16_at(&got, i), f16_at(&want, i));
            assert!(
                same(a, b),
                "{tag}: entry {i} of the device build ({a:#06x}) differs from the host's ({b:#06x})"
            );
        }
        // The table is a transpose, not a copy: the table's row 0 column 1 lands at (1, 0).
        let host_table = vk.embd.get().expect("the host build filled the table");
        for (e, v) in [(0usize, 1usize), (1, 0), (NE - 1, VOCAB - 1)] {
            let (got, table) = (
                f16_at(&got, e * VOCAB + v),
                half::f16::from_f32(host_table[v * NE + e]).to_bits(),
            );
            assert!(
                same(got, table),
                "{tag}: dst[{e}, {v}] is not the transposed f16 table entry \
                 ({got:#06x} against {table:#06x})"
            );
        }
    }
}

/// The largest difference of two logit rows' entries, over the reference's largest entry.
pub(super) fn worst_relative(reference: &[f32], got: &[f32]) -> f32 {
    assert_eq!(reference.len(), got.len());
    let scale = reference.iter().fold(0f32, |m, x| m.max(x.abs()));
    reference
        .iter()
        .zip(got)
        .fold(0f32, |m, (a, b)| infr_testkit::nan_max(m, (a - b).abs()))
        / scale
}

#[test]
fn a_nan_logit_is_no_share_of_the_largest_entry() {
    let want = [1.0f32, -2.0, 3.0];
    assert_eq!(worst_relative(&want, &want), 0.0);
    for got in infr_testkit::nan_plants(&want) {
        assert!(worst_relative(&want, &got).is_nan(), "{got:?}");
    }
}

/// A selection recorded on one backend forces the other: under the CPU's, under Vulkan's and
/// under a shifted one, the two sides on the same selection are far closer than two selections
/// are. This says nothing of the card's accuracy, which is the tolerance gate's.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_canvas_routing_crosses_from_the_cpu_to_vulkan_and_back() {
    /// The two sides differ by rounding alone (an f16 Q holds 11 bits of each value), while
    /// another selection runs other experts' weights, which moves a logit by about its own size.
    const SAME_SELECTION_FACTOR: f32 = 100.0;
    let (g, cfg) = open_synthetic("denoise-route-vulkan", &diffusion_gguf());
    let Some(mut vk) = VulkanSlot::new(&g, &cfg) else {
        return;
    };
    let mut cpu = Slot::new(&g, &cfg);
    let (cpu_free, cpu_own) = cpu.routed_step(None).expect("CPU recording step");
    let (vk_on_cpu, vk_own) = vk.routed_step(Some(&cpu_own)).expect("Vulkan on the CPU's");
    let (cpu_on_vk, _) = cpu.routed_step(Some(&vk_own)).expect("CPU on Vulkan's");
    let (vk_on_vk, _) = vk.routed_step(Some(&vk_own)).expect("Vulkan on its own");
    let other = shifted(&cpu_own);
    let (cpu_moved, _) = cpu.routed_step(Some(&other)).expect("CPU on a shifted one");
    let (vk_moved, _) = vk
        .routed_step(Some(&other))
        .expect("Vulkan on a shifted one");
    // `cpu_free` is the CPU on its own selection, bit for bit.
    let apart = [
        worst_relative(&cpu_free, &vk_on_cpu),
        worst_relative(&cpu_on_vk, &vk_on_vk),
        worst_relative(&cpu_moved, &vk_moved),
    ];
    let moved = worst_relative(&cpu_free, &cpu_moved);
    println!("apart {apart:?}, a shifted selection moves {moved}");
    assert!(
        apart.iter().all(|&a| a * SAME_SELECTION_FACTOR < moved),
        "{apart:?} against {moved}"
    );

    let report = vk.vk.precision();
    assert!(!report.denoise.is_empty(), "{report}");
    assert!(
        report
            .denoise
            .ops
            .keys()
            .all(|k| !report.decode.ops.contains_key(k))
    );
}

/// `final_logit_softcapping` of the softcapped synthetic DiffusionGemma fixtures.
const SOFTCAP: f32 = 30.0;

/// [`diffusion_gguf`] with a final-logit softcap (`final_logit_softcapping = 30`), whose LM head
/// ends in `Op::Linear(logits) → Op::Softcap(x = logits, dst = logits)`.
fn softcap_diffusion_gguf() -> SyntheticModel {
    let mut model = diffusion_gguf();
    model.meta.push((
        "diffusion-gemma.final_logit_softcapping".to_string(),
        Meta::F32(SOFTCAP),
    ));
    model
}

/// [`softcap_diffusion_gguf`] shaped to reach the LM head's `-DSOFTCAP` warp epilogue on the
/// card: a 32-row canvas (past the BM=16/32 row-tile bands), a 128-column vocabulary (the n128
/// A_GLOBAL tile) and a Q8_0 tied embedding weight, with the experts and canvas projections
/// quantized so the batched routes read them.
#[cfg(vulkan_backend)]
fn softcap_wide_gguf() -> SyntheticModel {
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
    let mut model = softcap_diffusion_gguf();
    for (key, value) in &mut model.meta {
        if key == "diffusion.canvas_length" {
            *value = Meta::U32(32);
        }
    }
    for tensor in &mut model.tensors {
        if tensor.name == "token_embd.weight" {
            tensor.shape = vec![NE, 128];
            tensor.fill = Fill::Quant(infr_core::DType::Q8_0);
        } else if tensor.name.ends_with("_exps.weight") {
            tensor.fill = Fill::Quant(infr_core::DType::Q8_0);
        } else if canvas.iter().any(|c| tensor.name.contains(c)) {
            tensor.fill = Fill::Quant(infr_core::DType::Q4_0);
        }
    }
    model
}

/// A DiffusionGemma whose `final_logit_softcapping` is set emits the in-place LM-head pair
/// `Op::Linear(logits) → Op::Softcap(x = logits, dst = logits)` over the whole logits, and its
/// canvas logits are held to the cap.
#[test]
fn a_softcapped_lm_head_emits_the_in_place_softcap_pair() {
    use infr_core::graph::Op;
    let (g, cfg) = open_synthetic("denoise-softcap-pair", &softcap_diffusion_gguf());
    assert_eq!(cfg.final_softcap, SOFTCAP);
    let mut slot = Slot::new(&g, &cfg);
    let logits = slot.plain_step().expect("softcapped step");
    assert!(
        logits
            .iter()
            .all(|v| v.is_finite() && v.abs() <= SOFTCAP + 1e-4),
        "a softcapped logit left +-{SOFTCAP}: {logits:?}"
    );
    let graphs = slot.be.graphs.lock().unwrap();
    let denoise = graphs
        .iter()
        .rev()
        .find(|g| g.ops.iter().any(|op| matches!(op, Op::Softcap { .. })))
        .expect("the denoise graph carries the LM-head softcap");
    let i = denoise
        .ops
        .iter()
        .position(|op| matches!(op, Op::Softcap { cap, .. } if (*cap - SOFTCAP).abs() < 1e-6))
        .expect("the softcap runs at the configured cap");
    assert!(i > 0, "the softcap follows no op");
    match (&denoise.ops[i - 1], &denoise.ops[i]) {
        (
            Op::Linear { dst, m, out_f, .. },
            Op::Softcap {
                x, dst: sc_dst, n, ..
            },
        ) => {
            assert_eq!(dst, x, "the softcap does not read the LM head's output");
            assert_eq!(dst, sc_dst, "the softcap is not in place on the logits");
            assert_eq!(*n, *m * *out_f, "the softcap covers another element count");
        }
        other => panic!("the op before the softcap is not its Linear: {other:?}"),
    }
}

/// On the card the softcapped canvas step folds `Linear → Softcap` into the LM head's warp-tile
/// epilogue: the step dispatches `native_gemm_warp_q8_0_n128_ag_softcap` and no standalone
/// `softcap`, and its logits equal the same step with `INFR_FUSE_SOFTCAP` off (the split pair) —
/// the epilogue computes the same `cap · tanh(y / cap)` on the GEMM's f32 output.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_softcapped_lm_head_denoise_step_folds_to_the_epilogue_on_the_card() {
    let (g, cfg) = open_synthetic("denoise-softcap-fold-vulkan", &softcap_wide_gguf());
    assert_eq!(cfg.final_softcap, SOFTCAP);
    // A 32-row canvas (the fixture's `diffusion.canvas_length`), past the small-m row-tile bands,
    // so the LM head takes the BM=64 n128 warp tile.
    let canvas: Vec<u32> = (0..32u32).map(|i| i * 3 % 128).collect();
    let step = |slot: &mut VulkanSlot<'_>| -> Vec<f32> {
        let mut logits = Vec::new();
        let mut reduced = None;
        slot.forward(
            &[],
            0,
            ForwardJob {
                denoise_req: Some(DenoiseReq {
                    canvas_tokens: &canvas,
                    sc_logits: ScLogits::Off,
                    temp_inv: TEMP_INV,
                    out_logits: &mut logits,
                    u: None,
                    sample_temp_inv: 1.0,
                    reduced: &mut reduced,
                    device: None,
                }),
                ..Default::default()
            },
        )
        .expect("softcapped canvas step");
        logits
    };
    let Some(mut on) =
        VulkanSlot::new_configured(&g, &cfg, |ec| ec.kernels.vulkan.fuse_softcap = true)
    else {
        return;
    };
    on.vk.reset_run_state();
    let fused = step(&mut on);
    let fused_names = on.vk.used_kernel_names();
    assert!(
        fused_names.contains(&"native_gemm_warp_q8_0_n128_ag_softcap"),
        "the softcapped LM head did not take the epilogue build: {fused_names:?}"
    );
    assert!(
        !fused_names.contains(&"softcap"),
        "the fold left a standalone softcap dispatch: {fused_names:?}"
    );

    let Some(mut off) =
        VulkanSlot::new_configured(&g, &cfg, |ec| ec.kernels.vulkan.fuse_softcap = false)
    else {
        return;
    };
    off.vk.reset_run_state();
    let split = step(&mut off);
    let split_names = off.vk.used_kernel_names();
    assert!(
        split_names.contains(&"native_gemm_warp_q8_0_n128_ag") && split_names.contains(&"softcap"),
        "the split pair did not dispatch: {split_names:?}"
    );
    assert_eq!(fused.len(), 32 * 128);
    assert!(
        fused
            .iter()
            .all(|v| v.is_finite() && v.abs() <= SOFTCAP + 1e-4),
        "a softcapped logit left +-{SOFTCAP}"
    );
    let rel = worst_relative(&split, &fused);
    assert!(
        rel < 1e-6,
        "the folded epilogue differs from the split pair (relative {rel:e}): {fused:?} against {split:?}"
    );
}
