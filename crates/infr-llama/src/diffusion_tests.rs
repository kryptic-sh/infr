use super::{Rng, accept_by_entropy_bound, budget_take, entropy_order, trim_canvas};

/// Adjacent seeds must give different streams (`seed | 1` mapped `2k` and `2k + 1` onto one
/// state), and seed 0 must not seed the xorshift fixed point.
#[test]
fn adjacent_seeds_give_distinct_streams() {
    let first = |seed| Rng::new(seed).next_u64();
    assert_ne!(first(2), first(3));
    assert_ne!(first(42), first(43));
    assert_ne!(first(0), first(1));
    let mut zero = Rng::new(0);
    assert_ne!(
        zero.next_u64(),
        zero.next_u64(),
        "seed 0 must not stick at a fixed point"
    );
}

#[test]
fn entropy_order_is_ascending_and_nan_safe() {
    // A NaN row must NOT panic: total_cmp gives a total order and sorts NaN to the end.
    let entropy = [0.5f32, f32::NAN, 0.1, 0.3];
    let order = entropy_order(&entropy);
    // The three finite values come out ascending; the NaN is last.
    assert_eq!(order.len(), 4);
    assert_eq!(&order[..3], &[2usize, 3, 0]);
    assert!(entropy[order[3]].is_nan());
}

#[test]
fn accept_bound_break_matches_unbroken_loop() {
    // Reference (un-broken) acceptance to compare the early-out against.
    fn reference(entropy: &[f32], order: &[usize], bound: f32) -> Vec<bool> {
        let mut accepted = vec![false; entropy.len()];
        let mut cum = 0f64;
        for &pos in order {
            cum += entropy[pos] as f64;
            if cum - entropy[pos] as f64 <= bound as f64 {
                accepted[pos] = true;
            }
        }
        accepted
    }
    // Non-negative entropies (Shannon entropy is >= 0): exclusive prefix is monotonic, so the
    // break drops nothing.
    let entropy = [0.4f32, 0.4, 0.4, 0.4, 0.4];
    let order = entropy_order(&entropy);
    for &bound in &[0.0f32, 0.3, 0.8, 1.0, 1.6, 5.0] {
        assert_eq!(
            accept_by_entropy_bound(&entropy, &order, bound),
            reference(&entropy, &order, bound),
            "bound {bound}"
        );
    }
    // Distinct values + a fp-noise negative (sorts to the front) — still identical.
    let entropy = [0.1f32, -1e-6, 0.9, 0.2, 0.05];
    let order = entropy_order(&entropy);
    for &bound in &[0.0f32, 0.1, 0.35, 1.0] {
        assert_eq!(
            accept_by_entropy_bound(&entropy, &order, bound),
            reference(&entropy, &order, bound),
            "bound {bound}"
        );
    }
}

#[test]
fn accept_bound_with_nan_does_not_panic() {
    let entropy = [0.2f32, f32::NAN, 0.1];
    let order = entropy_order(&entropy);
    // NaN sorted last → its exclusive-prefix check is false → not accepted, no panic.
    let accepted = accept_by_entropy_bound(&entropy, &order, 10.0);
    assert!(!accepted[1]);
}

/// `n_predict` bounds the tokens RETURNED, so a one-token request cannot come back with a whole
/// canvas. The loop's use of it is tested with a mock session, in
/// `diffusion_generate_classifies_natural_stop_and_ctx_full_accurately`.
#[test]
fn budget_take_caps_a_block_at_the_remaining_budget() {
    // The reported case: a 128-token canvas against `max_tokens: 1`.
    assert_eq!(budget_take(128, 0, 1), 1);
    // Zero budget yields nothing rather than one forced block's worth.
    assert_eq!(budget_take(128, 0, 0), 0);
    // Already at or over budget: nothing more, and no underflow on the subtraction.
    assert_eq!(budget_take(128, 64, 64), 0);
    assert_eq!(budget_take(128, 100, 64), 0);
    // Under budget: the block is taken whole, budget or trim — whichever binds first.
    assert_eq!(budget_take(128, 0, 512), 128);
    assert_eq!(budget_take(128, 400, 512), 112);
    assert_eq!(budget_take(30, 0, 512), 30, "an EOG trim still wins");
}

/// A file that cannot be read or breaks its format is reported, not answered "not diffusion";
/// one infr does not read, or one of another architecture, is a plain "no".
#[test]
fn the_architecture_peek_reports_a_file_it_cannot_read() {
    use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
    let other = SyntheticModel {
        meta: vec![(
            "general.architecture".to_string(),
            Meta::Str("llama".to_string()),
        )],
        tensors: Vec::new(),
    };
    let file = TempGguf::write("dg-peek", &other);
    let peek = || super::is_diffusion_gemma(file.path());
    assert!(!peek().expect("another architecture"));

    let mut bytes = std::fs::read(file.path()).expect("the written file");
    // The version follows the magic.
    bytes[4..8].copy_from_slice(&99u32.to_le_bytes());
    std::fs::write(file.path(), &bytes).expect("rewrite the version");
    assert!(!peek().expect("a version infr does not read"));

    std::fs::write(file.path(), b"not a model").expect("rewrite as garbage");
    let err = peek().expect_err("a broken file");
    assert!(matches!(err, infr_gguf::Error::Malformed { .. }), "{err}");

    let missing = file.path().with_extension("absent");
    let err = super::is_diffusion_gemma(&missing).expect_err("a missing file");
    assert!(matches!(err, infr_gguf::Error::Io { .. }), "{err}");
}

#[test]
fn trim_canvas_cuts_at_eog() {
    let canvas = [1u32, 2, 3, 99, 4, 5];
    assert_eq!(trim_canvas(&canvas, |t| t == 99), 3);
}

#[test]
fn trim_canvas_no_cut_keeps_whole_block() {
    let canvas = [1u32, 2, 3, 4, 5];
    assert_eq!(trim_canvas(&canvas, |t| t == 99), 5);
}

#[test]
fn trim_canvas_cuts_at_stride1_repetition() {
    // Token 7 repeats 6+ times in a row from index 2 — the onset of the loop, not its end.
    let mut canvas = vec![1u32, 2];
    canvas.extend(std::iter::repeat_n(7u32, 8));
    assert_eq!(trim_canvas(&canvas, |t| t == 99), 2);
}

#[test]
fn trim_canvas_cuts_at_stride2_repetition() {
    // a b a b a b a b a b a b... (period-2 loop) starting at index 0.
    let canvas: Vec<u32> = (0..16).map(|i| if i % 2 == 0 { 1 } else { 2 }).collect();
    assert_eq!(trim_canvas(&canvas, |t| t == 99), 0);
}

#[test]
fn trim_canvas_short_canvas_no_panic() {
    // cut.saturating_sub(1) must not underflow when cut is 0 or 1.
    assert_eq!(trim_canvas(&[], |t| t == 99), 0);
    assert_eq!(trim_canvas(&[5], |t| t == 5), 0);
}

/// Tiny synthetic `SeamModel` for driving `diffusion_generate` with a mock `DiffusionSession`
/// without needing a real DiffusionGemma GGUF on disk.
pub fn dummy_seam_model(tag: &str) -> crate::SeamModel {
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
    const NE: usize = 32;
    const NFF: usize = 64;
    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    const VOCAB: usize = 16;
    let k = |key: &str| format!("llama.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let model = SyntheticModel {
        meta: vec![
            (
                "general.architecture".to_string(),
                Meta::Str("llama".to_string()),
            ),
            u("block_count", 1),
            u("context_length", 128),
            u("embedding_length", NE),
            u("feed_forward_length", NFF),
            u("attention.head_count", N_HEAD),
            u("attention.head_count_kv", N_KV),
            u("rope.dimension_count", HD),
            (k("rope.freq_base"), Meta::F32(1.0e4)),
            (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
            (
                "tokenizer.ggml.model".to_string(),
                Meta::Str("gpt2".to_string()),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                Meta::StrArr(
                    (0..VOCAB)
                        .map(|i| char::from(b'!' + i as u8).to_string())
                        .collect(),
                ),
            ),
            (
                "tokenizer.ggml.merges".to_string(),
                Meta::StrArr(Vec::new()),
            ),
            ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(0)),
            (
                "tokenizer.ggml.add_bos_token".to_string(),
                Meta::Bool(false),
            ),
        ],
        tensors: vec![
            TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(1.0)),
            TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
            TensorSpec::new("blk.0.attn_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("blk.0.ffn_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new(
                "blk.0.attn_q.weight",
                vec![NE, N_HEAD * HD],
                Fill::Rand(0.3),
            ),
            TensorSpec::new("blk.0.attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new(
                "blk.0.attn_output.weight",
                vec![N_HEAD * HD, NE],
                Fill::Rand(0.3),
            ),
            TensorSpec::new("blk.0.ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.ffn_up.weight", vec![NE, NFF], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.ffn_down.weight", vec![NFF, NE], Fill::Rand(0.3)),
        ],
    };
    let tmp = TempGguf::write(tag, &model);
    crate::SeamModel::load_with(
        tmp.path(),
        None,
        std::sync::Arc::new(crate::EngineConfig::default()),
    )
    .expect("load dummy seam model")
}

struct MockDiffusionSession {
    /// Predetermined block argmax canvases returned in order (one per prefill/block).
    canvases: Vec<Vec<u32>>,
    prefill_calls: usize,
    denoise_calls: usize,
    /// Optional hook invoked on each `denoise` call (e.g. to trip a mid-block abort latch).
    on_denoise: Option<Box<dyn FnMut(usize)>>,
}

impl MockDiffusionSession {
    fn new(canvases: Vec<Vec<u32>>) -> Self {
        Self {
            canvases,
            prefill_calls: 0,
            denoise_calls: 0,
            on_denoise: None,
        }
    }
}

impl super::DiffusionSession for MockDiffusionSession {
    fn prefill(&mut self, _model: &crate::SeamModel, _tokens: &[u32]) -> anyhow::Result<()> {
        self.prefill_calls += 1;
        Ok(())
    }

    fn denoise(
        &mut self,
        _model: &crate::SeamModel,
        canvas_tokens: &[u32],
        _sc_logits: Option<&[f32]>,
        _prev_temp_inv: f32,
        _temp_inv: f32,
        _u: &[f32],
    ) -> anyhow::Result<super::DenoiseOutcome> {
        self.denoise_calls += 1;
        if let Some(cb) = self.on_denoise.as_mut() {
            cb(self.denoise_calls);
        }
        let block_idx = self.prefill_calls.saturating_sub(1);
        let canvas = self
            .canvases
            .get(block_idx)
            .cloned()
            .unwrap_or_else(|| vec![1; canvas_tokens.len()]);
        let c = canvas.len();
        Ok(super::DenoiseOutcome::Reduced(crate::seam::EbReduced {
            argmax: canvas.clone(),
            entropy: vec![0.0; c],
            sampled: canvas,
        }))
    }
}

/// A session whose every denoise step answers with one `DenoiseOutcome`.
struct OneAnswer(Option<super::DenoiseOutcome>);

impl super::DiffusionSession for OneAnswer {
    fn prefill(&mut self, _model: &crate::SeamModel, _tokens: &[u32]) -> anyhow::Result<()> {
        Ok(())
    }

    fn denoise(
        &mut self,
        _model: &crate::SeamModel,
        _canvas_tokens: &[u32],
        _sc_logits: Option<&[f32]>,
        _prev_temp_inv: f32,
        _temp_inv: f32,
        _u: &[f32],
    ) -> anyhow::Result<super::DenoiseOutcome> {
        Ok(self.0.take().expect("one step"))
    }
}

fn fast_eb(max_steps: usize, stability_threshold: usize) -> super::EbConfig {
    super::EbConfig {
        max_steps,
        t_max: 1.0,
        t_min: 0.1,
        entropy_bound: 10.0,
        confidence_threshold: 1.0,
        stability_threshold,
    }
}

#[test]
fn diffusion_generate_zero_n_predict_returns_immediately_without_denoising() {
    let model = dummy_seam_model("dg-zero-npredict");
    let mut sess = MockDiffusionSession::new(vec![vec![1, 2, 3, 4]]);
    let eb = fast_eb(4, 1);
    let res = super::diffusion_generate(
        &mut sess,
        &model,
        &[1, 2],
        4,
        16,
        &[0],
        &eb,
        0,
        42,
        64,
        None,
        None,
        None,
    )
    .expect("n_predict == 0 succeeds");
    assert!(res.tokens.is_empty());
    assert_eq!(res.blocks, 0);
    assert_eq!(res.steps, 0);
    assert_eq!(sess.prefill_calls, 0);
    assert_eq!(sess.denoise_calls, 0);
    assert!(!res.stats.natural_stop);
    assert!(!res.stats.ctx_full);
}

/// A step's answer that does not cover the canvas is an error, not an out-of-bounds index.
#[test]
fn a_denoise_answer_of_the_wrong_size_is_refused() {
    use crate::seam::{DenoiseOutcome, EbReduced};
    let model = dummy_seam_model("dg-short-answer");
    let short = |argmax: usize, entropy: usize, sampled: usize| {
        DenoiseOutcome::Reduced(EbReduced {
            argmax: vec![1; argmax],
            entropy: vec![0.0; entropy],
            sampled: vec![1; sampled],
        })
    };
    for (answer, what) in [
        (DenoiseOutcome::Logits(vec![0.0; 3 * 16]), "48 logits"),
        (short(3, 4, 4), "3 argmax ids"),
        (short(4, 3, 4), "3 entropies"),
        (short(4, 4, 3), "3 sampled ids"),
    ] {
        let err = super::diffusion_generate(
            &mut OneAnswer(Some(answer)),
            &model,
            &[1, 2],
            4,
            16,
            &[0],
            &fast_eb(1, 1),
            4,
            42,
            64,
            None,
            None,
            None,
        )
        .err()
        .expect(what);
        assert!(err.to_string().contains(what), "{err:#}");
    }
}

#[test]
fn diffusion_generate_honors_cancellation_between_blocks_and_mid_block_steps() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    let model = dummy_seam_model("dg-cancel");

    // 1. Cancelled before block 0: no prefill, no denoise, natural_stop == false.
    let mut sess = MockDiffusionSession::new(vec![vec![1, 2, 3, 4]]);
    let eb = fast_eb(4, 1);
    let res = super::diffusion_generate(
        &mut sess,
        &model,
        &[1, 2],
        4,
        16,
        &[0],
        &eb,
        8,
        42,
        64,
        None,
        None,
        Some(&|| true),
    )
    .expect("pre-cancelled generation succeeds cleanly");
    assert!(res.tokens.is_empty());
    assert_eq!(sess.prefill_calls, 0);
    assert_eq!(sess.denoise_calls, 0);
    assert!(!res.stats.natural_stop);

    // 2. Cancelled mid-block after step 1 of block 1 (block 0 committed cleanly):
    //    block 0's tokens stay committed, block 1 stops immediately without emitting its
    //    partial canvas, and `natural_stop` is false.
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_hook = Arc::clone(&cancel);
    let mut sess = MockDiffusionSession::new(vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]]);
    // Block 0 converges in 2 steps (stability_threshold=1: step 0 sets prev, step 1 holds).
    // Trip cancel on denoise call 3 (step 0 of block 1) so block 1 aborts before step 1!
    sess.on_denoise = Some(Box::new(move |n| {
        if n == 3 {
            cancel_hook.store(true, Ordering::SeqCst);
        }
    }));
    let eb = fast_eb(8, 1);
    let mut emitted = Vec::new();
    let mut on_block = |toks: &[u32]| emitted.extend_from_slice(toks);
    let res = super::diffusion_generate(
        &mut sess,
        &model,
        &[1, 2],
        4,
        16,
        &[0],
        &eb,
        8,
        42,
        64,
        None,
        Some(&mut on_block),
        Some(&|| cancel.load(Ordering::SeqCst)),
    )
    .expect("mid-block cancel returns cleanly");
    assert_eq!(res.tokens, vec![1, 2, 3, 4]);
    assert_eq!(emitted, vec![1, 2, 3, 4]);
    assert_eq!(res.blocks, 1, "aborted block 1 must not count as completed");
    assert_eq!(
        sess.denoise_calls, 3,
        "block 1 must stop immediately on the step after cancel, not run all max_steps"
    );
    assert!(!res.stats.natural_stop);
}

/// The request's own poll is what sees the server's stop, so that the request is marked as cut by
/// it and `serve` answers `length`.
#[test]
fn a_block_reply_stopped_by_the_shutdown_marks_its_request() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_block_reply_stopped_by_the_shutdown_marks_its_request",
        || {
            let model = dummy_seam_model("dg-shutdown");
            let mut sess = MockDiffusionSession::new(vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]]);
            let req = crate::sampling::RequestCtx::new(Default::default());
            let mut on_block = |_: &[u32]| {
                infr_core::shutdown::request_shutdown(15);
            };
            let res = super::diffusion_generate(
                &mut sess,
                &model,
                &[1, 2],
                4,
                16,
                &[0],
                &fast_eb(8, 1),
                8,
                42,
                64,
                None,
                Some(&mut on_block),
                Some(&|| crate::sampling::abort_requested(Some(&req))),
            )
            .expect("a stopped generation returns what it had");
            assert_eq!(res.tokens, vec![1, 2, 3, 4], "the stop ended no block");
            assert!(req.cut_by_shutdown());
        },
    );
}

/// A [`MockDiffusionSession`] whose forward fails in block `block` (counted from one), its
/// prefill or its denoise, once the server is stopped.
struct FailsIn {
    mock: MockDiffusionSession,
    block: usize,
    prefill: bool,
    error: fn() -> infr_core::Error,
}

impl FailsIn {
    fn fail(&self, prefill: bool) -> anyhow::Result<()> {
        if self.mock.prefill_calls == self.block && prefill == self.prefill {
            infr_core::shutdown::request_shutdown(15);
            return Err((self.error)().into());
        }
        Ok(())
    }
}

impl super::DiffusionSession for FailsIn {
    fn prefill(&mut self, model: &crate::SeamModel, tokens: &[u32]) -> anyhow::Result<()> {
        self.mock.prefill(model, tokens)?;
        self.fail(true)
    }

    fn denoise(
        &mut self,
        model: &crate::SeamModel,
        canvas_tokens: &[u32],
        sc_logits: Option<&[f32]>,
        prev_temp_inv: f32,
        temp_inv: f32,
        u: &[f32],
    ) -> anyhow::Result<super::DenoiseOutcome> {
        self.fail(false)?;
        self.mock
            .denoise(model, canvas_tokens, sc_logits, prev_temp_inv, temp_inv, u)
    }
}

/// Two blocks of four tokens over a [`FailsIn`]: the reply, and whether the request was marked
/// as cut by the stop.
fn failed_in(
    block: usize,
    prefill: bool,
    error: fn() -> infr_core::Error,
) -> (anyhow::Result<Vec<u32>>, bool) {
    let model = dummy_seam_model("dg-mid-forward");
    let mut sess = FailsIn {
        mock: MockDiffusionSession::new(vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]]),
        block,
        prefill,
        error,
    };
    let req = crate::sampling::RequestCtx::new(Default::default());
    let reply = super::diffusion_generate(
        &mut sess,
        &model,
        &[1, 2],
        4,
        16,
        &[0],
        &fast_eb(8, 1),
        8,
        42,
        64,
        None,
        None,
        Some(&|| crate::sampling::abort_requested(Some(&req))),
    )
    .map(|res| res.tokens);
    (reply, req.cut_by_shutdown())
}

#[test]
fn a_stop_inside_a_later_blocks_prefill_keeps_the_blocks_before() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_stop_inside_a_later_blocks_prefill_keeps_the_blocks_before",
        || {
            let (reply, cut) = failed_in(2, true, || infr_core::Error::Aborted);
            assert_eq!(reply.expect("the first block is kept"), vec![1, 2, 3, 4]);
            assert!(cut);
        },
    );
}

#[test]
fn a_stop_inside_a_later_blocks_denoise_keeps_the_blocks_before() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_stop_inside_a_later_blocks_denoise_keeps_the_blocks_before",
        || {
            let (reply, cut) = failed_in(2, false, || infr_core::Error::Aborted);
            assert_eq!(reply.expect("the first block is kept"), vec![1, 2, 3, 4]);
            assert!(cut);
        },
    );
}

#[test]
fn a_stop_inside_the_first_block_is_an_abort() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_stop_inside_the_first_block_is_an_abort",
        || {
            let err = failed_in(1, false, || infr_core::Error::Aborted)
                .0
                .expect_err("no block was finished");
            assert!(infr_core::shutdown::is_shutdown_abort(&*err), "{err:#}");
        },
    );
}

#[test]
fn a_block_forward_that_fails_while_the_server_stops_is_still_a_failure() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_block_forward_that_fails_while_the_server_stops_is_still_a_failure",
        || {
            let err = failed_in(2, false, || {
                infr_core::Error::Backend("the device was lost".into())
            })
            .0
            .expect_err("the device was lost");
            assert!(!infr_core::shutdown::is_shutdown_abort(&*err), "{err:#}");
        },
    );
}

#[test]
fn diffusion_generate_classifies_natural_stop_and_ctx_full_accurately() {
    let model = dummy_seam_model("dg-natural-stop");
    let eb = fast_eb(4, 1);

    // 1. EOS before budget -> natural_stop == true, ctx_full == false.
    let mut sess = MockDiffusionSession::new(vec![vec![1, 2, 0, 4]]);
    let res = super::diffusion_generate(
        &mut sess,
        &model,
        &[1],
        4,
        16,
        &[0],
        &eb,
        8,
        42,
        64,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(res.tokens, vec![1, 2]);
    assert!(res.stats.natural_stop);
    assert!(!res.stats.ctx_full);

    // 2. EOS right after the exact n_predict boundary (cut == n_predict < canvas_len) ->
    // natural_stop == true: the budget and the end token land on the same canvas, and the
    // answer still ended of itself.
    let mut sess = MockDiffusionSession::new(vec![vec![1, 2, 0, 4]]);
    let res = super::diffusion_generate(
        &mut sess,
        &model,
        &[1],
        4,
        16,
        &[0],
        &eb,
        2,
        42,
        64,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(res.tokens, vec![1, 2]);
    assert!(res.stats.natural_stop);

    // 3. Budget cuts mid-block BEFORE EOS (take < cut) -> natural_stop == false.
    let mut streamed = Vec::new();
    let mut on_block = |toks: &[u32]| streamed.extend_from_slice(toks);
    let mut sess = MockDiffusionSession::new(vec![vec![1, 2, 0, 4]]);
    let res = super::diffusion_generate(
        &mut sess,
        &model,
        &[1],
        4,
        16,
        &[0],
        &eb,
        1,
        42,
        64,
        None,
        Some(&mut on_block),
        None,
    )
    .unwrap();
    assert_eq!(res.tokens, vec![1]);
    assert_eq!(
        streamed,
        vec![1],
        "the streamed block is cut at the budget too"
    );
    assert!(!res.stats.natural_stop);

    // 4. Full canvas hits n_predict without EOS -> natural_stop == false.
    let mut sess = MockDiffusionSession::new(vec![vec![1, 2, 3, 4]]);
    let res = super::diffusion_generate(
        &mut sess,
        &model,
        &[1],
        4,
        16,
        &[0],
        &eb,
        4,
        42,
        64,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(res.tokens, vec![1, 2, 3, 4]);
    assert!(!res.stats.natural_stop);
    assert!(!res.stats.ctx_full);

    // 5. Out of KV room on block 1 -> natural_stop == false, ctx_full == true.
    //    prompt len 2 + canvas 4 = 6 fits max_ctx 8 on block 0; block 1 needs 6 + 4 = 10 > 8.
    let mut sess = MockDiffusionSession::new(vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]]);
    let res = super::diffusion_generate(
        &mut sess,
        &model,
        &[1, 2],
        4,
        16,
        &[0],
        &eb,
        8,
        42,
        8,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(res.tokens, vec![1, 2, 3, 4]);
    assert!(!res.stats.natural_stop);
    assert!(res.stats.ctx_full);
}
