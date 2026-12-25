//! The canvas denoise's lazily allocated self-conditioning buffers when making them fails.
use super::harness::open_synthetic;
use super::{Config, EngineConfig, ForwardJob, Gguf, SeamKv, generate_dense_backend};
use crate::seam::{DenoiseReq, TokenEmbd};
use infr_core::backend::{
    Backend, Bindings, Buffer, BufferUsage, Capabilities, DeviceMemory, Plan,
};
use infr_core::graph::Graph;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};
use std::sync::Mutex;

const NE: usize = 64;
const NFF: usize = 96;
/// Not `NE`, so the seed upload (a row of logits per canvas token) has a size of its own.
const VOCAB: usize = 40;
const CANVAS: usize = 8;
/// The bytes of a canvas's logits, which the seed upload writes.
const SEED_BYTES: usize = CANVAS * VOCAB * 4;
const MAX_CTX: usize = 64;

/// A two-layer diffusion-gemma with a shared-expert MoE.
fn diffusion_gguf() -> SyntheticModel {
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
}

/// The CPU backend under Vulkan's name, so the denoise keeps its logits in the ping pair and
/// reads them back in the graph, refusing one call once.
struct FailingCpu {
    cpu: infr_cpu::CpuBackend,
    refuse: Mutex<Option<Refuse>>,
    graphs: Mutex<Vec<Graph>>,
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
        "vulkan"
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
        self.cpu.execute(plan, bindings)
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
    embd: std::sync::OnceLock<Vec<f32>>,
    state: Option<SeamKv>,
}

impl<'m> Slot<'m> {
    fn new(g: &'m Gguf, cfg: &'m Config) -> Self {
        let mut slot = Self {
            be: FailingCpu {
                cpu: infr_cpu::CpuBackend::new(),
                refuse: Mutex::new(None),
                graphs: Mutex::new(Vec::new()),
            },
            g,
            cfg,
            embd: std::sync::OnceLock::new(),
            state: None,
        };
        slot.forward(&[3, 1, 4, 1, 5], 1, ForwardJob::default())
            .expect("prompt prefill");
        slot
    }

    fn forward(&mut self, prompt: &[u32], max_new: usize, job: ForwardJob) -> anyhow::Result<()> {
        generate_dense_backend(
            &self.be,
            &crate::seam::cpu_upload_bind(&self.be.cpu),
            self.g,
            self.cfg,
            &EngineConfig::default(),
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
        let canvas: Vec<u32> = (0..CANVAS as u32).map(|i| i * 3 % VOCAB as u32).collect();
        let previous: Vec<f32> = (0..CANVAS * VOCAB)
            .map(|i| (i * 7 % 23) as f32 * 0.5)
            .collect();
        let mut logits = Vec::new();
        let mut reduced = None;
        self.forward(
            &[],
            0,
            ForwardJob {
                denoise_req: Some(DenoiseReq {
                    canvas_tokens: &canvas,
                    sc_logits: Some(&previous),
                    temp_inv: 1.5,
                    out_logits: &mut logits,
                    u: None,
                    sample_temp_inv: 1.0,
                    reduced: &mut reduced,
                }),
                ..Default::default()
            },
        )?;
        Ok(logits)
    }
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
