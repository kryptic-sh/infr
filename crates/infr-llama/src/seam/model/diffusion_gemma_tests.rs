use super::*;
use infr_core::backend::Backend;

/// The CPU binding drops the entropy-bound sampler's inputs: forwarding `u` would add an upload
/// and the reducer's readback buffers to every denoise step for nothing.
#[test]
fn the_cpu_binding_drops_the_sampler_inputs() {
    let u = [0.25f32, 0.5];
    let (sample_temp_inv, forwarded) = CpuBinding.reducer(0.7, Some(&u));
    assert_eq!(sample_temp_inv, 0.0);
    assert!(forwarded.is_none());
}

/// The Vulkan binding forwards them, so the test above cannot pass by every binding dropping.
#[cfg(vulkan_backend)]
#[test]
fn the_vulkan_binding_forwards_the_sampler_inputs() {
    let binding = VulkanBinding {
        pins: std::sync::Arc::new(crate::seam::PlacementPins::default()),
    };
    let u = [0.25f32, 0.5];
    let (sample_temp_inv, forwarded) =
        Binding::<infr_vulkan::VulkanBackend>::reducer(&binding, 0.7, Some(&u));
    assert_eq!(sample_temp_inv, 0.7);
    assert_eq!(forwarded, Some(&u[..]));
}

/// The Metal binding forwards the entropy-bound sampler's inputs so `Op::EbSample` reduces canvas
/// logits on the GPU instead of downloading `[canvas, vocab]` to the host.
#[cfg(metal_backend)]
#[test]
fn the_metal_binding_forwards_the_sampler_inputs() {
    let u = [0.25f32, 0.5];
    let (sample_temp_inv, forwarded) =
        Binding::<infr_metal::MetalBackend>::reducer(&MetalBinding, 0.7, Some(&u));
    assert_eq!(sample_temp_inv, 0.7);
    assert_eq!(forwarded, Some(&u[..]));
}

/// A minimal synthetic DiffusionGemma GGUF file on disk for [`DiffusionGemmaSession`] reuse tests.
fn synthetic_diffusion_gemma(tag: &str) -> infr_testkit::gguf::TempGguf {
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
    const NE: usize = 64;
    const NFF: usize = 96;
    const VOCAB: usize = 40;
    const CANVAS: usize = 8;
    const MAX_CTX: usize = 64;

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
        ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr((0..VOCAB).map(|i| format!("t{i}")).collect()),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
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
    TempGguf::write(tag, &SyntheticModel { meta, tensors })
}

/// [`DiffusionGemmaSession::reset`] clears KV positions and `sc_ping_valid` while preserving the
/// static `sc_embt` soft-embedding weight and producing identical outputs across repeated runs.
#[test]
fn session_reset_clears_kv_while_preserving_sc_embt_and_repeats_identically() {
    use crate::EngineConfig;
    use crate::diffusion::{EbConfig, diffusion_generate};
    use std::sync::Arc;

    let tmp = synthetic_diffusion_gemma("dg-session-reset");
    let ecfg = Arc::new(EngineConfig::default());
    let model = SeamModel::load_with(tmp.path(), None, ecfg.clone()).expect("load synthetic DG");
    let cfg = model.config();
    let canvas_len = cfg.canvas_length;
    let vocab = cfg.vocab;
    let eb = EbConfig::from_config(cfg);
    let max_ctx = 64;
    let prompt = [3u32, 1, 4, 1, 5];

    // Use a canvas-in-graph CPU backend so `denoise` builds and retains `sc_embt` and `sc_ping`.
    let be = CpuBackend::new_with(ecfg).with_canvas_in_graph(true);
    let mut sess = DiffusionGemmaSession::new_cpu(be, max_ctx);
    let run1 = diffusion_generate(
        &mut sess,
        &model,
        &prompt,
        canvas_len,
        vocab,
        &[],
        &eb,
        canvas_len,
        42,
        max_ctx,
        None,
        None,
        None,
    )
    .expect("first diffusion_generate");

    let embt_before = {
        let kv = sess.state.as_ref().expect("kv initialized");
        assert!(kv.cached_len() > 0, "first run populated KV cache");
        assert!(kv.written_end > 0, "first run advanced written_end");
        assert!(kv.sc_ping_valid, "first run left sc_ping_valid set");
        Arc::clone(kv.sc_embt.as_ref().expect("sc_embt built on first run"))
    };

    sess.reset();
    {
        let kv = sess.state.as_ref().expect("kv retained across reset");
        assert_eq!(kv.cached_len(), 0, "reset must clear cached tokens");
        assert_eq!(kv.written_end, 0, "reset must clear written_end");
        assert!(!kv.sc_ping_valid, "reset must clear sc_ping_valid");
        let embt_after = kv
            .sc_embt
            .as_ref()
            .expect("reset must preserve sc_embt allocation");
        assert!(
            Arc::ptr_eq(&embt_before, embt_after),
            "reset must keep the exact same sc_embt buffer without rebuilding"
        );
    }

    let run2 = diffusion_generate(
        &mut sess,
        &model,
        &prompt,
        canvas_len,
        vocab,
        &[],
        &eb,
        canvas_len,
        42,
        max_ctx,
        None,
        None,
        None,
    )
    .expect("second diffusion_generate after reset");

    assert_eq!(run2.tokens, run1.tokens, "tokens must match after reset");
    assert_eq!(run2.steps, run1.steps, "steps must match after reset");
    assert_eq!(run2.blocks, run1.blocks, "blocks must match after reset");
    let embt_after_run2 = sess
        .state
        .as_ref()
        .and_then(|kv| kv.sc_embt.as_ref())
        .expect("sc_embt still present after second run");
    assert!(
        Arc::ptr_eq(&embt_before, embt_after_run2),
        "second run must reuse the preserved sc_embt buffer"
    );

    // Also exercise the public `diffusion_gemma_cpu_session` constructor across a prefix-prefill
    // + reset cycle.
    let mut cpu_sess = model.diffusion_gemma_cpu_session(max_ctx);
    let cpu_run1 = diffusion_generate(
        &mut cpu_sess,
        &model,
        &prompt,
        canvas_len,
        vocab,
        &[],
        &eb,
        canvas_len,
        42,
        max_ctx,
        None,
        None,
        None,
    )
    .expect("cpu run1");
    assert!(cpu_sess.cached_len() > 0);
    cpu_sess.reset();
    assert_eq!(cpu_sess.cached_len(), 0);
    cpu_sess
        .prefill(&model, &prompt[..2])
        .expect("depth prefill after reset");
    let cpu_run2 = diffusion_generate(
        &mut cpu_sess,
        &model,
        &prompt,
        canvas_len,
        vocab,
        &[],
        &eb,
        canvas_len,
        42,
        max_ctx,
        None,
        None,
        None,
    )
    .expect("cpu run2");
    assert_eq!(cpu_run2.tokens, cpu_run1.tokens);
    assert_eq!(cpu_run2.steps, cpu_run1.steps);
}

/// `prepare` builds every one-time denoise allocation before any timed step — the SC
/// soft-embedding weight, the ping pair and both SC plan shapes — so the first timed run compiles
/// nothing and produces the same tokens as a session that never prepared.
#[test]
fn prepare_builds_the_one_time_denoise_state_and_the_timed_run_rebuilds_nothing() {
    use crate::EngineConfig;
    use crate::diffusion::{EbConfig, diffusion_generate};
    use std::sync::Arc;

    let tmp = synthetic_diffusion_gemma("dg-prepare-ping");
    let ecfg = Arc::new(EngineConfig::default());
    let model = SeamModel::load_with(tmp.path(), None, ecfg.clone()).expect("load synthetic DG");
    let cfg = model.config();
    let (canvas_len, vocab, max_ctx) = (cfg.canvas_length, cfg.vocab, 64);
    let eb = EbConfig::from_config(cfg);
    let prompt = [3u32, 1, 4, 1, 5];
    let canvas = vec![0u32; canvas_len];

    // `with_canvas_in_graph` gives the CPU session the in-graph SC path (the Vulkan/Metal
    // shape), where `sc_embt` and two distinct SC plan shapes exist.
    let be = CpuBackend::new_with(ecfg.clone()).with_canvas_in_graph(true);
    let mut sess = DiffusionGemmaSession::new_cpu(be, max_ctx);
    sess.prefill(&model, &prompt).expect("prefill");
    {
        let kv = sess.state.as_ref().expect("kv initialized");
        assert!(kv.sc_embt.is_none(), "prefill must not build the SC weight");
        assert!(
            kv.denoise_cache.is_none(),
            "prefill must not compile a denoise plan"
        );
        assert_eq!(kv.denoise_plan_builds, 0);
    }

    sess.prepare(&model, &canvas).expect("prepare");
    {
        let kv = sess.state.as_ref().expect("kv initialized");
        assert!(
            kv.sc_embt.is_some(),
            "prepare builds the SC soft-embedding weight"
        );
        assert!(kv.sc_ping.is_some(), "prepare allocates the ping pair");
        let plans = &kv.denoise_cache.as_ref().expect("plan cache built").plans;
        assert!(
            plans[0].is_some() && plans[1].is_some(),
            "prepare compiles both the no-SC and SC plan shapes"
        );
        assert_eq!(kv.denoise_plan_builds, 2);
        assert_eq!(kv.cached_len(), 0, "prepare resets the session's KV slots");
        assert!(!kv.sc_ping_valid, "prepare clears sc_ping_valid");
    }

    let built_before = sess.state.as_ref().expect("kv").denoise_plan_builds;
    let run = diffusion_generate(
        &mut sess,
        &model,
        &prompt,
        canvas_len,
        vocab,
        &[],
        &eb,
        canvas_len,
        42,
        max_ctx,
        None,
        None,
        None,
    )
    .expect("timed run");
    assert_eq!(
        sess.state.as_ref().expect("kv").denoise_plan_builds,
        built_before,
        "the timed run must not compile a denoise plan"
    );

    // Same output from a session that never prepared.
    let be2 = CpuBackend::new_with(ecfg).with_canvas_in_graph(true);
    let mut plain = DiffusionGemmaSession::new_cpu(be2, max_ctx);
    let want = diffusion_generate(
        &mut plain,
        &model,
        &prompt,
        canvas_len,
        vocab,
        &[],
        &eb,
        canvas_len,
        42,
        max_ctx,
        None,
        None,
        None,
    )
    .expect("unprepared run");
    assert_eq!(
        run.tokens, want.tokens,
        "prepare must not change the output"
    );
    assert_eq!(run.steps, want.steps, "prepare must not change the steps");
}

/// The host self-conditioning path (a plain CPU session) builds the dequantized self-cond MLP
/// weights in `prepare` and caches its one denoise plan, so a timed run rebuilds nothing and
/// matches the unprepared output. `prepare` before any prefill is an error.
#[test]
fn prepare_builds_the_host_self_conditioning_weights_and_plan() {
    use crate::EngineConfig;
    use crate::diffusion::{EbConfig, diffusion_generate};
    use std::sync::Arc;

    let tmp = synthetic_diffusion_gemma("dg-prepare-host");
    let ecfg = Arc::new(EngineConfig::default());
    let model = SeamModel::load_with(tmp.path(), None, ecfg.clone()).expect("load synthetic DG");
    let cfg = model.config();
    let (canvas_len, vocab, max_ctx) = (cfg.canvas_length, cfg.vocab, 64);
    let eb = EbConfig::from_config(cfg);
    let prompt = [3u32, 1, 4, 1, 5];
    let canvas = vec![0u32; canvas_len];

    let mut unprefilled = model.diffusion_gemma_cpu_session(max_ctx);
    unprefilled
        .prepare(&model, &canvas)
        .expect_err("prepare before prefill");

    let mut sess = model.diffusion_gemma_cpu_session(max_ctx);
    sess.prefill(&model, &prompt).expect("prefill");
    {
        let kv = sess.state.as_ref().expect("kv initialized");
        assert!(kv.self_cond_w.is_none(), "prefill builds no SC weights");
        assert!(kv.sc_embt.is_none(), "host path builds no device weight");
    }

    sess.prepare(&model, &canvas).expect("prepare");
    {
        let kv = sess.state.as_ref().expect("kv initialized");
        assert!(
            kv.self_cond_w.is_some(),
            "prepare dequantizes the host self-cond weights"
        );
        assert!(
            kv.sc_embt.is_none(),
            "host path still builds no device weight"
        );
        let plans = &kv.denoise_cache.as_ref().expect("plan cache built").plans;
        assert!(
            plans[0].is_some() && plans[1].is_none(),
            "the host graph never varies with SC, so only the no-SC plan exists"
        );
        assert_eq!(kv.denoise_plan_builds, 1);
        assert_eq!(kv.cached_len(), 0, "prepare resets the session's KV slots");
    }

    let built_before = sess.state.as_ref().expect("kv").denoise_plan_builds;
    let run = diffusion_generate(
        &mut sess,
        &model,
        &prompt,
        canvas_len,
        vocab,
        &[],
        &eb,
        canvas_len,
        42,
        max_ctx,
        None,
        None,
        None,
    )
    .expect("timed run");
    assert_eq!(
        sess.state.as_ref().expect("kv").denoise_plan_builds,
        built_before,
        "the timed run must not compile a denoise plan"
    );

    let mut plain = model.diffusion_gemma_cpu_session(max_ctx);
    let want = diffusion_generate(
        &mut plain,
        &model,
        &prompt,
        canvas_len,
        vocab,
        &[],
        &eb,
        canvas_len,
        42,
        max_ctx,
        None,
        None,
        None,
    )
    .expect("unprepared run");
    assert_eq!(
        run.tokens, want.tokens,
        "prepare must not change the output"
    );
    assert_eq!(run.steps, want.steps, "prepare must not change the steps");
}

/// A CPU binding that forwards the entropy-bound sampler's inputs like Vulkan/Metal do, so a
/// CPU session takes the device-reducer (`Op::EbSample`) path on the in-graph emulation.
struct ReducingCpuBinding;

impl Binding<CpuBackend> for ReducingCpuBinding {
    fn enter(&self) -> Option<PlacementScope> {
        None
    }

    fn bind<'a>(
        &self,
        be: &'a CpuBackend,
        _model: &'a SeamModel,
        _first_load: bool,
        _max_ctx: usize,
    ) -> Result<Box<BindWeight<'a>>> {
        Ok(crate::seam::cpu_upload_bind(be))
    }

    fn after_prefill(&self, _be: &CpuBackend) {}

    fn reducer<'u>(&self, sample_temp_inv: f32, u: Option<&'u [f32]>) -> (f32, Option<&'u [f32]>) {
        (sample_temp_inv, u)
    }
}

/// On a backend that reduces on device, `prepare` builds the denoise plans with the
/// entropy-bound sampler folded in (`SeamKv::eb_bufs` allocated with the plans), and the timed
/// run compiles no denoise plan afterwards.
#[test]
fn prepare_builds_the_reducer_plan_on_a_reducing_backend() {
    use crate::EngineConfig;
    use crate::diffusion::{EbConfig, diffusion_generate};
    use std::sync::Arc;

    let tmp = synthetic_diffusion_gemma("dg-prepare-reduce");
    let ecfg = Arc::new(EngineConfig::default());
    let model = SeamModel::load_with(tmp.path(), None, ecfg.clone()).expect("load synthetic DG");
    let cfg = model.config();
    let (canvas_len, vocab, max_ctx) = (cfg.canvas_length, cfg.vocab, 64);
    let eb = EbConfig::from_config(cfg);
    let prompt = [3u32, 1, 4, 1, 5];
    let canvas = vec![0u32; canvas_len];

    let be = CpuBackend::new_with(ecfg).with_canvas_in_graph(true);
    let mut sess = DiffusionGemmaSession::new(be, Box::new(ReducingCpuBinding), max_ctx);
    sess.prefill(&model, &prompt).expect("prefill");
    {
        let kv = sess.state.as_ref().expect("kv initialized");
        assert!(kv.eb_bufs.is_none(), "prefill builds no reducer buffers");
        assert!(kv.sc_embt.is_none(), "prefill builds no SC weight");
    }

    sess.prepare(&model, &canvas).expect("prepare");
    {
        let kv = sess.state.as_ref().expect("kv initialized");
        assert!(kv.sc_embt.is_some());
        assert!(kv.sc_ping.is_some());
        assert!(
            kv.eb_bufs.is_some(),
            "prepare allocates the reducer buffers"
        );
        assert_eq!(kv.denoise_plan_builds, 2);
        assert_eq!(kv.cached_len(), 0, "prepare resets the session's KV slots");
    }

    let built_before = sess.state.as_ref().expect("kv").denoise_plan_builds;
    let run = diffusion_generate(
        &mut sess,
        &model,
        &prompt,
        canvas_len,
        vocab,
        &[],
        &eb,
        canvas_len,
        42,
        max_ctx,
        None,
        None,
        None,
    )
    .expect("timed run");
    assert_eq!(
        sess.state.as_ref().expect("kv").denoise_plan_builds,
        built_before,
        "the timed run must not compile a denoise plan"
    );
    assert!(
        !run.tokens.is_empty(),
        "the reducing path produces the block's tokens"
    );
}

/// The experimental sparse self-conditioning knob (`kernels.exp_sparse_sc`): on the emulated
/// in-graph CPU session it builds the row-major gather table (`sc_sparse_emb`) instead of the
/// transposed `sc_embt`, compiles both plan shapes and runs a block; the plain host CPU path
/// runs `diffusion_self_cond`'s sparse branch and produces the block too.
#[test]
fn the_sparse_self_conditioning_knob_builds_the_row_major_table_and_runs() {
    use crate::EngineConfig;
    use crate::diffusion::{EbConfig, diffusion_generate};
    use std::sync::Arc;

    let tmp = synthetic_diffusion_gemma("dg-exp-sparse-sc");
    let mut ec = EngineConfig::default();
    ec.kernels.exp_sparse_sc = true;
    let ecfg = Arc::new(ec);
    let model = SeamModel::load_with(tmp.path(), None, ecfg.clone()).expect("load synthetic DG");
    let cfg = model.config();
    let (canvas_len, vocab, max_ctx) = (cfg.canvas_length, cfg.vocab, 64);
    let eb = EbConfig::from_config(cfg);
    let prompt = [3u32, 1, 4, 1, 5];
    let canvas = vec![0u32; canvas_len];

    // In-graph SC on the CPU reference (the Vulkan/Metal graph shape).
    let be = CpuBackend::new_with(ecfg.clone()).with_canvas_in_graph(true);
    let mut sess = DiffusionGemmaSession::new_cpu(be, max_ctx);
    sess.prefill(&model, &prompt).expect("prefill");
    sess.prepare(&model, &canvas).expect("prepare");
    {
        let kv = sess.state.as_ref().expect("kv initialized");
        assert!(
            kv.sc_sparse_emb.is_some(),
            "the sparse knob builds the row-major gather table"
        );
        assert!(kv.sc_embt.is_none(), "and not the dense transposed weight");
        let plans = &kv.denoise_cache.as_ref().expect("plan cache built").plans;
        assert!(
            plans[0].is_some() && plans[1].is_some(),
            "both plan shapes compile"
        );
    }
    let run = diffusion_generate(
        &mut sess,
        &model,
        &prompt,
        canvas_len,
        vocab,
        &[],
        &eb,
        canvas_len,
        42,
        max_ctx,
        None,
        None,
        None,
    )
    .expect("sparse in-graph run");
    assert!(run.steps > 0, "the sparse in-graph run took steps");
    assert!(
        !run.tokens.is_empty(),
        "the sparse in-graph run produced the block's tokens"
    );

    // Plain host CPU path (`ScMode::Host`): `diffusion_self_cond`'s sparse branch.
    let be = CpuBackend::new_with(ecfg);
    let mut host = DiffusionGemmaSession::new_cpu(be, max_ctx);
    let host_run = diffusion_generate(
        &mut host,
        &model,
        &prompt,
        canvas_len,
        vocab,
        &[],
        &eb,
        canvas_len,
        42,
        max_ctx,
        None,
        None,
        None,
    )
    .expect("sparse host run");
    assert!(host_run.steps > 0, "the sparse host run took steps");
    assert!(
        !host_run.tokens.is_empty(),
        "the sparse host run produced the block's tokens"
    );
}

/// One arm of the step-loop comparison: a whole run at a fixed seed, with every step's view the
/// loop reported to its renderer hook.
struct LoopRun {
    tokens: Vec<u32>,
    steps: usize,
    blocks: usize,
    /// `(block, step, argmax canvas, accepted mask)` per step.
    views: Vec<(usize, usize, Vec<u32>, Vec<bool>)>,
}

/// Run `diffusion_generate` over the synthetic model with `eb`, recording every step's view.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run; a struct would only rename them"
)]
fn run_step_loop(
    session: &mut impl crate::diffusion::DiffusionSession,
    model: &SeamModel,
    prompt: &[u32],
    eb: &crate::diffusion::EbConfig,
    n_predict: usize,
    seed: u64,
    max_ctx: usize,
    should_stop: Option<&dyn Fn() -> bool>,
) -> LoopRun {
    let cfg = model.config();
    let mut views = Vec::new();
    let mut on_step = |v: crate::diffusion::StepView<'_>| {
        views.push((v.block, v.step, v.canvas.to_vec(), v.accepted.to_vec()));
    };
    let res = crate::diffusion::diffusion_generate(
        session,
        model,
        prompt,
        cfg.canvas_length,
        cfg.vocab,
        &[],
        eb,
        n_predict,
        seed,
        max_ctx,
        Some(&mut on_step),
        None,
        should_stop,
    )
    .expect("diffusion_generate");
    LoopRun {
        tokens: res.tokens,
        steps: res.steps,
        blocks: res.blocks,
        views,
    }
}

/// An abort latch that trips on its `at`th poll (1-based). Each arm gets its own, so the poll
/// count itself is part of the comparison: the device loop must poll the latch exactly where the
/// host loop does, neither skipping a step's poll nor adding one the host never makes.
struct AbortAfterNthPoll {
    polls: std::cell::Cell<usize>,
    at: usize,
}

impl AbortAfterNthPoll {
    fn new(at: usize) -> Self {
        Self {
            polls: std::cell::Cell::new(0),
            at,
        }
    }

    fn poll(&self) -> bool {
        let n = self.polls.get() + 1;
        self.polls.set(n);
        n >= self.at
    }
}

/// One schedule and abort latch of the loop comparison.
struct LoopCase {
    what: &'static str,
    eb: crate::diffusion::EbConfig,
    seed: u64,
    /// Poll (1-based) of the abort latch at which the block aborts, or `None` for no abort.
    abort_at: Option<usize>,
    n_predict: usize,
    /// Steps the first block takes and blocks the run commits, each checked on the host arm so the
    /// case exercises what its name says.
    first_block_steps: usize,
    blocks: usize,
}

/// Steps the synthetic model's mid-block-stop schedule takes at seed 6: the argmax canvas holds
/// at steps 4 and 5, so `held` reaches the threshold of two at step 5 with the schedule's step 6
/// still enqueued speculatively and self-conditioning on.
const MID_BLOCK_STOP_SEED: u64 = 6;
const MID_BLOCK_STOP_STEPS: usize = 6;

/// The schedules the loop comparison runs on both arms: a full schedule, a stop at step 0, a stop
/// mid-block (the argmax canvas held for two steps, with self-conditioning on and the speculative
/// step discarded mid-schedule), an abort after step 0, and a stop at step 0 with the latch
/// tripping at the next step's boundary (the host checks the stop before it polls, so the block
/// is a natural stop and is committed — the device loop's poll must not turn it into an abort).
fn loop_cases(canvas_len: usize) -> Vec<LoopCase> {
    use crate::diffusion::EbConfig;
    let never_stops = EbConfig {
        max_steps: 4,
        t_max: 1.0,
        t_min: 0.1,
        entropy_bound: 10.0,
        confidence_threshold: 1.0,
        stability_threshold: 1000,
    };
    let stops_at_step_0 = |max_steps: usize| EbConfig {
        max_steps,
        t_max: 1.0,
        t_min: 0.1,
        entropy_bound: 10.0,
        confidence_threshold: 1.0e9,
        stability_threshold: 0,
    };
    vec![
        LoopCase {
            what: "a full schedule",
            eb: never_stops,
            seed: 42,
            abort_at: None,
            n_predict: 2 * canvas_len,
            first_block_steps: 4,
            blocks: 2,
        },
        LoopCase {
            what: "a stop at step 0",
            eb: stops_at_step_0(6),
            seed: 42,
            abort_at: None,
            n_predict: 2 * canvas_len,
            first_block_steps: 1,
            blocks: 2,
        },
        LoopCase {
            what: "a mid-block stop",
            eb: EbConfig {
                max_steps: 8,
                t_max: 1.0,
                t_min: 0.1,
                entropy_bound: 10.0,
                confidence_threshold: 1.0e9,
                stability_threshold: 2,
            },
            seed: MID_BLOCK_STOP_SEED,
            abort_at: None,
            n_predict: 2 * canvas_len,
            first_block_steps: MID_BLOCK_STOP_STEPS,
            blocks: 2,
        },
        LoopCase {
            what: "an abort after step 0",
            eb: never_stops,
            seed: 42,
            abort_at: Some(3), // the block-start poll, the one before step 0, then before step 1
            n_predict: 2 * canvas_len,
            first_block_steps: 1,
            blocks: 0,
        },
        LoopCase {
            what: "a stop at step 0 with the latch tripping at the next step",
            eb: stops_at_step_0(2),
            seed: 42,
            abort_at: Some(3), // the host never makes this poll: its stop ends the block first
            n_predict: canvas_len,
            first_block_steps: 1,
            blocks: 1,
        },
    ]
}

/// The device step loop (`Backend::canvas_step`) answers as the host loop does, step for step:
/// both arms run the same model, seed and abort latch, and every step's argmax canvas and
/// accepted mask, the committed tokens, the step count and the block count match. The cases cover
/// a full schedule, a stop at step 0, a stop mid-block, an abort between steps, and a stop and
/// abort at the same boundary (the latch is a poll-counting closure, so the number and order of
/// the polls themselves are compared). `diffusion_generate` reseeds the generator per block, so
/// the speculative step's restored draws are not observable here: that is
/// `the_device_step_loop_returns_the_generator_state_of_the_executed_steps`, and
/// `rng.restore(done.rng_state)` in `denoise_block` keeps a threaded generator exact. With the
/// knob off (the default) the same session keeps the host loop.
#[test]
fn the_device_step_loop_matches_the_host_loop_step_for_step() {
    use crate::EngineConfig;
    use std::sync::Arc;

    let tmp = synthetic_diffusion_gemma("dg-device-step-loop");
    let mut ec = EngineConfig::default();
    ec.kernels.exp_device_step_loop = true;
    let ecfg = Arc::new(ec);
    let model = SeamModel::load_with(tmp.path(), None, ecfg.clone()).expect("load synthetic DG");
    let cfg = model.config();
    let (canvas_len, max_ctx) = (cfg.canvas_length, 64usize);
    let prompt = [3u32, 1, 4, 1, 5];
    for case in loop_cases(canvas_len) {
        let eb = case.eb;
        let n_predict = case.n_predict;
        // The emulated Vulkan shape (in-graph SC, the device session start, a binding that
        // reduces on device) with the CPU's canvas step as the kernel: the device loop's gate
        // holds, and its kernel is the reference the host loop runs.
        let arm = |host_loop: bool, model: &SeamModel, ecfg: Arc<EngineConfig>| {
            let be = CpuBackend::new_with(ecfg)
                .with_canvas_in_graph(true)
                .with_embed_transpose(true);
            let sess = DiffusionGemmaSession::new(be, Box::new(ReducingCpuBinding), max_ctx);
            let mut sess = if host_loop {
                sess.with_host_step_loop()
            } else {
                sess
            };
            let latch = AbortAfterNthPoll::new(case.abort_at.unwrap_or(usize::MAX));
            let aborted = || latch.poll();
            let aborted: &dyn Fn() -> bool = &aborted;
            let should_stop = case.abort_at.map(|_| aborted);
            let run = run_step_loop(
                &mut sess,
                model,
                &prompt,
                &eb,
                n_predict,
                case.seed,
                max_ctx,
                should_stop,
            );
            (run, sess)
        };
        let (device, device_sess) = arm(false, &model, ecfg.clone());
        let (host, host_sess) = arm(true, &model, ecfg.clone());
        let what = case.what;
        assert_eq!(
            device.views, host.views,
            "{what}: the per-step views differ"
        );
        assert_eq!(
            device.tokens, host.tokens,
            "{what}: the committed tokens differ"
        );
        assert_eq!(device.steps, host.steps, "{what}: the step counts differ");
        assert_eq!(
            device.blocks, host.blocks,
            "{what}: the block counts differ"
        );

        // The host arm exercises the case it names.
        let first_block_steps = host.views.iter().filter(|(b, ..)| *b == 0).count();
        assert_eq!(
            (first_block_steps, host.blocks),
            (case.first_block_steps, case.blocks),
            "{what}: the host arm did not take the steps the case names"
        );
        assert!(
            !device.views.is_empty(),
            "{what}: the device arm reported no step"
        );

        // The device arm ran the kernel (the host arm never touches the state slot, which is
        // allocated zeroed) and its last step's state is the one the stop decision came from.
        let words = |sess: &DiffusionGemmaSession<CpuBackend>| -> Vec<f32> {
            let kv = sess.state.as_ref().expect("kv");
            let ebuf = kv.eb_bufs.as_ref().expect("reducer buffers");
            let mut out = Vec::new();
            for slot in [0usize, 1] {
                let mut w = [0f32; infr_core::eb_step::STATE_WORDS];
                sess.be
                    .download(ebuf.state[slot].as_ref(), bytemuck::cast_slice_mut(&mut w))
                    .expect("download state");
                out.extend_from_slice(&w);
            }
            out
        };
        let (dev_words, host_words) = (words(&device_sess), words(&host_sess));
        assert!(
            host_words.iter().all(|&w| w == 0.0),
            "{what}: the host loop must not write the device step's state slots"
        );
        assert!(
            dev_words.iter().any(|&w| w != 0.0),
            "{what}: the device loop must have run its kernel"
        );

        // With the knob off (the default) the same session never reaches the kernel: the state
        // slots stay zeroed and the run is the host loop's.
        let plain_ecfg = Arc::new(EngineConfig::default());
        let plain_model =
            SeamModel::load_with(tmp.path(), None, plain_ecfg.clone()).expect("load synthetic DG");
        let (run, off_sess) = arm(false, &plain_model, plain_ecfg);
        assert_eq!(run.views, host.views, "{what}: knob off, the views differ");
        assert_eq!(
            run.tokens, host.tokens,
            "{what}: knob off, the tokens differ"
        );
        assert!(
            words(&off_sess).iter().all(|&w| w == 0.0),
            "{what}: knob off must leave the device step's state slots untouched"
        );
    }
}

/// The device loop returns the generator state of the block's executed steps only: a block that
/// stops at step 0 draws step 1 speculatively and discards it, so the state it hands back is the
/// one after the initial canvas and step 0's draws — the host loop's state after one step, with
/// the speculative step's draws put back.
#[test]
fn the_device_step_loop_returns_the_generator_state_of_the_executed_steps() {
    use crate::EngineConfig;
    use crate::diffusion::{DeviceBlock, EbConfig, Rng, draw_step};
    use std::sync::Arc;

    let tmp = synthetic_diffusion_gemma("dg-device-step-loop-rng");
    let mut ec = EngineConfig::default();
    ec.kernels.exp_device_step_loop = true;
    let ecfg = Arc::new(ec);
    let model = SeamModel::load_with(tmp.path(), None, ecfg.clone()).expect("load synthetic DG");
    let cfg = model.config();
    let (canvas_len, vocab, max_ctx) = (cfg.canvas_length, cfg.vocab, 64usize);
    let prompt = [3u32, 1, 4, 1, 5];
    let eb = EbConfig {
        max_steps: 6,
        t_max: 1.0,
        t_min: 0.1,
        entropy_bound: 10.0,
        confidence_threshold: 1.0e9, // every mean entropy is under it
        stability_threshold: 0,      // so step 0 stops the block, with step 1 already enqueued
    };
    let be = CpuBackend::new_with(ecfg)
        .with_canvas_in_graph(true)
        .with_embed_transpose(true);
    let mut sess = DiffusionGemmaSession::new(be, Box::new(ReducingCpuBinding), max_ctx);
    sess.prefill(&model, &prompt).expect("prefill");

    // What the host loop consumes for one stopping step: the initial canvas, then the step's u and
    // renoise draws.
    let mut host = Rng::new(42);
    let _: Vec<u32> = (0..canvas_len).map(|_| host.next_token(vocab)).collect();
    let mut u = vec![0f32; canvas_len];
    let mut renoise = vec![0u32; canvas_len];
    draw_step(&mut host, vocab, &mut u, &mut renoise);
    let host_state = host.state();

    let done = sess
        .denoise_block_on_device(
            &model,
            DeviceBlock {
                canvas_len,
                vocab,
                eb: &eb,
                rng_state: Rng::new(42).state(),
                block: 0,
                committed_before: 0,
                on_step: None,
                aborted: &|| false,
            },
        )
        .expect("the device loop ran")
        .expect("the device loop's gate holds");
    assert_eq!(done.steps, 1, "the block stops at step 0");
    assert_eq!(
        done.rng_state, host_state,
        "the speculative step's draws must not be in the returned state"
    );
}

/// The card's canvas step kernel is the reference's: the same cases as the CPU test above, on
/// Vulkan, with the GPU loop on one session and the host loop on another over the same model —
/// the full schedule, both stops, the abort after step 0 and the stop/abort boundary.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn the_vulkan_device_step_loop_matches_the_host_loop_step_for_step() {
    let tmp = synthetic_diffusion_gemma("dg-vulkan-device-step-loop");
    let mut ec = crate::EngineConfig::default();
    ec.kernels.exp_device_step_loop = true;
    let model =
        SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(ec)).expect("load synthetic DG");
    let cfg = model.config();
    let (canvas_len, max_ctx) = (cfg.canvas_length, 64usize);
    let prompt = [3u32, 1, 4, 1, 5];
    let Ok(probe) = model.diffusion_gemma_vulkan_session(max_ctx) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    assert!(
        probe.be.device_canvas_step(canvas_len),
        "the card runs the canvas step"
    );
    drop(probe);
    for case in loop_cases(canvas_len) {
        let eb = case.eb;
        let what = case.what;
        let arm = |host_loop: bool| {
            let mut sess = model
                .diffusion_gemma_vulkan_session(max_ctx)
                .expect("vulkan session");
            if host_loop {
                sess = sess.with_host_step_loop();
            }
            let latch = AbortAfterNthPoll::new(case.abort_at.unwrap_or(usize::MAX));
            let aborted = || latch.poll();
            let aborted: &dyn Fn() -> bool = &aborted;
            let should_stop = case.abort_at.map(|_| aborted);
            run_step_loop(
                &mut sess,
                &model,
                &prompt,
                &eb,
                case.n_predict,
                case.seed,
                max_ctx,
                should_stop,
            )
        };
        let dev_run = arm(false);
        let host_run = arm(true);
        assert_eq!(
            dev_run.views, host_run.views,
            "{what}: the per-step views differ"
        );
        assert_eq!(
            dev_run.tokens, host_run.tokens,
            "{what}: the committed tokens differ"
        );
        assert_eq!(
            dev_run.steps, host_run.steps,
            "{what}: the step counts differ"
        );
        assert_eq!(
            dev_run.blocks, host_run.blocks,
            "{what}: the block counts differ"
        );
        let first_block_steps = host_run.views.iter().filter(|(b, ..)| *b == 0).count();
        assert_eq!(
            (first_block_steps, host_run.blocks),
            (case.first_block_steps, case.blocks),
            "{what}: the host arm did not take the steps the case names"
        );
    }
}
