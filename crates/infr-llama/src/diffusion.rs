//! The entropy-bound block-diffusion decode loop (backend-agnostic — drives a
//! [`crate::seam::model::DiffusionGemmaSession`] on any backend through the small
//! [`DiffusionSession`] trait). Ports `diffusion_generate_entropy_bound` + `run_turn`'s block loop
//! from the oracle reference (llama.cpp PR #24423's `examples/diffusion/diffusion.cpp` and
//! `diffusion-cli.cpp`) — see `docs/models/diffusion-gemma.md`'s "Decode loop" section. Line refs
//! in comments below point at `diffusion.cpp`'s `diffusion_generate_entropy_bound` (the sampler)
//! and `diffusion-cli.cpp`'s `run_turn` (the block/commit/trim loop), both read 2026-07-05.
//!
//! Not bit-for-bit RNG-identical to the reference's `std::mt19937` (a house xorshift64 stands in —
//! see `Rng`): the design doc's validation ladder explicitly does NOT require token-identical
//! output (a 128-expert top-8 MoE model's CPU/Vulkan routing already diverges legitimately), only
//! the SAME schedule/acceptance/stop semantics under a fixed seed.

pub mod masked;

#[cfg(metal_backend)]
pub use masked::MetalMaskedDiffusionSession;
#[cfg(vulkan_backend)]
pub use masked::VulkanMaskedDiffusionSession;
pub use masked::{
    CpuMaskedDiffusionSession, DiffusionAlgorithm, DiffusionSchedule, MaskedDiffusionParams,
    MaskedDiffusionSession, masked_diffusion_generate,
};

use crate::seam::DenoiseOutcome;
use crate::seam::model::{DiffusionGemmaSession, SeamModel};
use crate::{Config, GenStats};
use anyhow::Result;
use infr_core::eb_step::{self, StepInput, StepParams, StepState};
use infr_cpu::eb_sample_rows;

/// The DiffusionGemma session's shape (`seam/model/diffusion_gemma.rs`): causal prefill of the
/// committed prefix, then a canvas denoise forward. One decode loop below drives it; the trait
/// exists so the loop's tests can drive a mock, and [`DiffusionGemmaSession`] is its one
/// implementation.
///
/// `sample_temp_inv`/`u` make a GPU session (Vulkan or Metal) reduce THIS step on the GPU with
/// `Op::EbSample` (see [`DenoiseOutcome`]) — `sample_temp_inv` is the CURRENT step's sampler
/// temperature divisor (`denoise_block`'s local `temp_inv`, NOT the 4th arg, which is the PREVIOUS
/// step's self-conditioning divisor) and `u` is `canvas_tokens.len()` host-drawn uniform `[0,1)`
/// floats (the seeded CDF-inversion draw — see `Rng::next_f32_01`). CPU ignores both and always
/// returns `DenoiseOutcome::Logits`.
pub trait DiffusionSession {
    fn prefill(&mut self, model: &SeamModel, tokens: &[u32]) -> Result<()>;
    fn denoise(
        &mut self,
        model: &SeamModel,
        canvas_tokens: &[u32],
        sc_logits: Option<&[f32]>,
        temp_inv: f32,
        sample_temp_inv: f32,
        u: &[f32],
    ) -> Result<DenoiseOutcome>;

    /// Run one block's entropy-bound denoise loop with the acceptance, the canvas update and the
    /// stop test on the device ([`DeviceBlock`]), or `Ok(None)` where this session does not run
    /// the loop on its device — the caller then drives the host loop of `denoise_block`.
    ///
    /// The default answers `Ok(None)`: a session whose backend cannot run the step kernel (Metal
    /// has no f64 for the f64 entropy bound), one whose sampler reduces on the host (the CPU), and
    /// every mock.
    fn denoise_block_device(
        &mut self,
        _model: &SeamModel,
        _block: DeviceBlock<'_>,
    ) -> Result<Option<DeviceBlockResult>> {
        Ok(None)
    }
}

/// What one block's device-resident step loop reads (`DiffusionSession::denoise_block_device`):
/// the same inputs `denoise_block`'s host loop has.
pub struct DeviceBlock<'a> {
    /// Canvas rows.
    pub canvas_len: usize,
    /// Vocabulary size (the renoise draws' range).
    pub vocab: usize,
    /// The entropy-bound sampler's tunables.
    pub eb: &'a EbConfig,
    /// The block's generator state at the loop's start: the loop draws the initial canvas and
    /// every step's `u` and `renoise` from it, in the host loop's order, so the two loops consume
    /// one stream.
    pub rng_state: u64,
    /// 0-based index of the block in the turn.
    pub block: usize,
    /// Response tokens committed before this block (see [`StepView::committed_before`]).
    pub committed_before: usize,
    /// Per-step view for a live renderer, as in `denoise_block`.
    pub on_step: Option<&'a mut dyn FnMut(StepView)>,
    /// The stop latch, polled between steps, as in `denoise_block`.
    pub aborted: &'a dyn Fn() -> bool,
}

/// One block's answer from the device step loop.
pub struct DeviceBlockResult {
    /// The block's argmax canvas: the last step's argmax (the canvas the block commits).
    pub canvas: Vec<u32>,
    /// Steps run.
    pub steps: usize,
    /// Whether [`aborted`](DeviceBlock::aborted) stopped the block mid-denoise.
    pub aborted: bool,
    /// The generator state after the block's executed steps: the draws of a speculative step a
    /// stop discarded are NOT in it, so the caller continues the stream the host loop would.
    pub rng_state: u64,
}

/// CPU ignores `sample_temp_inv` and `u` (the session passes the reducer nothing there) and always
/// returns `DenoiseOutcome::Logits`; Vulkan and Metal forward both.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<B: infr_core::backend::Backend> DiffusionSession for DiffusionGemmaSession<B> {
    fn prefill(&mut self, model: &SeamModel, tokens: &[u32]) -> Result<()> {
        Self::prefill(self, model, tokens)
    }
    fn denoise(
        &mut self,
        model: &SeamModel,
        canvas_tokens: &[u32],
        sc_logits: Option<&[f32]>,
        temp_inv: f32,
        sample_temp_inv: f32,
        u: &[f32],
    ) -> Result<DenoiseOutcome> {
        Self::denoise(
            self,
            model,
            canvas_tokens,
            sc_logits,
            temp_inv,
            sample_temp_inv,
            Some(u),
        )
    }
    fn denoise_block_device(
        &mut self,
        model: &SeamModel,
        block: DeviceBlock<'_>,
    ) -> Result<Option<DeviceBlockResult>> {
        self.denoise_block_on_device(model, block)
    }
}

/// The entropy-bound sampler's tunables (`diffusion.eb_*` GGUF metadata — see `Config`'s fields
/// and `diffusion-cli.cpp`'s `meta_f`/`meta_i` fallbacks).
#[derive(Clone, Copy, Debug)]
pub struct EbConfig {
    pub max_steps: usize,
    pub t_min: f32,
    pub t_max: f32,
    pub entropy_bound: f32,
    pub stability_threshold: usize,
    pub confidence_threshold: f32,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl EbConfig {
    pub fn from_config(cfg: &Config) -> Self {
        Self {
            max_steps: cfg.eb_max_steps,
            t_min: cfg.eb_t_min,
            t_max: cfg.eb_t_max,
            entropy_bound: cfg.eb_entropy_bound,
            stability_threshold: cfg.eb_stability_threshold,
            confidence_threshold: cfg.eb_confidence_threshold,
        }
    }
}

/// A whole-turn diffusion generation: the committed response tokens (prompt excluded, already
/// trimmed) plus the counts the CLI/tests report (steps/blocks — `diffusion-cli.cpp`'s
/// `cb_data.steps_seen`/`blocks_seen`).
pub struct DiffusionGenResult {
    pub tokens: Vec<u32>,
    pub stats: GenStats,
    pub steps: usize,
    pub blocks: usize,
}

/// One denoise step's observable state, handed to the optional `on_step` hook in
/// [`diffusion_generate`] — everything a live TTY renderer (`INFR_DIFFUSION_VISUAL`, `infr-cli`'s
/// `cmd_run`) needs to redraw the canvas without reaching into the sampler's internals. Purely
/// additive: the hook is `Option`, and `None` (every existing caller) skips construction of this
/// struct entirely — no behavior or timing change on the hot path.
pub struct StepView<'a> {
    /// 0-based index of the block currently denoising (`diffusion_generate`'s `b`).
    pub block: usize,
    /// 0-based step index WITHIN this block (how many denoise steps have run so far, this one
    /// included).
    pub step: usize,
    /// This block's step budget (`eb.max_steps`) — lets a renderer show "step N/max".
    pub max_steps: usize,
    /// This block's current argmax canvas (`diffusion.cpp:658`'s `argmax_canvas`) — the same
    /// observable output the reference visualizer draws every step, regardless of acceptance.
    pub canvas: &'a [u32],
    /// Per-canvas-position: `true` once this step accepted (committed) the position's low-entropy
    /// sample; `false` means the position is still being renoised each step — this sampler has no
    /// literal mask token (see the module doc), so "accepted" stands in for "decided" and
    /// "not yet accepted" for "still masked/undecided".
    pub accepted: &'a [bool],
    /// Response tokens already committed BEFORE this block started (`response.len()` at the top
    /// of the block loop) — the prompt-relative position of this block's canvas, so a renderer can
    /// place it after prior committed text without re-deriving it from `prefix`/`prompt_tokens`.
    pub committed_before: usize,
}

/// Deterministic xorshift64 PRNG (seeded per block — see [`diffusion_generate`]'s doc). Stands in
/// for the reference's `std::mt19937`: same *role* (canvas init, per-step multinomial draw,
/// renoise), not bit-identical output — see this module's doc comment. `infr bench`'s synthetic
/// prompt ([`crate::seam::model::bench_prompt_ids`]) draws its token ids from it too.
pub(crate) struct Rng(rngr::XorShift64);

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        // rngr's zero-seed policy, not `seed | 1`: that collapsed every even seed onto the odd one
        // above it, so `--seed 2` and `--seed 3` produced the same output.
        Self(rngr::XorShift64::new(seed))
    }
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }
    /// Uniform draw in `[0, 1)` (`diffusion.cpp:468`'s `uni01`).
    pub(crate) fn next_f32_01(&mut self) -> f32 {
        self.0.next_f32()
    }
    /// Uniform token id in `[0, vocab)` (`diffusion.cpp:469`'s `vocab_dist`).
    pub(crate) fn next_token(&mut self, vocab: usize) -> u32 {
        (self.next_u64() % vocab as u64) as u32
    }
    /// The generator's state, which [`restore`](Self::restore) takes back to resume the stream:
    /// the device step loop's snapshot before a speculative step's draws, restored when that step
    /// is discarded on a stop.
    pub(crate) fn state(&self) -> u64 {
        self.0.state()
    }
    /// Continue the stream from a [`state`](Self::state) snapshot.
    pub(crate) fn restore(&mut self, state: u64) {
        self.0 = rngr::XorShift64::new(state);
    }
}

/// One step's sampler temperature divisor: `t` walks from `t_max` down to `t_min` over the
/// block's `steps` (`diffusion.cpp:532`), and the sampler divides by it. The host loop of
/// [`denoise_block`] and the device loop (`DiffusionSession::denoise_block_device`) both take the
/// schedule from here.
pub(crate) fn step_temp_inv(eb: &EbConfig, cur_step: usize, steps: usize) -> f32 {
    let t = eb.t_min + (eb.t_max - eb.t_min) * (cur_step as f32 / steps as f32);
    1.0 / t
}

/// One step's randomness, drawn single-threaded BEFORE the reduction (host or device), so the
/// result does not depend on thread scheduling (`diffusion.cpp:576-580`) — and ahead of the
/// `denoise` call itself: a session uploads `u` alongside this step's forward dispatch to run the
/// reducer there (docs/models/diffusion-gemma.md). Per position `u[pos]`, then `renoise[pos]`, in
/// position order.
pub(crate) fn draw_step(rng: &mut Rng, vocab: usize, u: &mut [f32], renoise: &mut [u32]) {
    for pos in 0..u.len() {
        u[pos] = rng.next_f32_01();
        renoise[pos] = rng.next_token(vocab);
    }
}

/// Reborrow the per-block `on_step` hook with a fresh, shorter lifetime for one `denoise_block`
/// call. A bare `on_step.as_deref_mut()` inside `diffusion_generate`'s per-block `for` loop trips
/// E0499 (no Polonius yet): each iteration's reborrow of the `&mut dyn FnMut` needs to be shorter
/// than the OUTER lifetime the function signature ties it to, which a method call inline can't
/// express — routing through this free function gives the reborrow its own elided lifetime.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn reborrow_step_hook<'b>(
    hook: &'b mut Option<&mut dyn FnMut(StepView)>,
) -> Option<&'b mut dyn FnMut(StepView)> {
    match hook {
        Some(cb) => Some(&mut **cb),
        None => None,
    }
}

/// ONE block's entropy-bound denoise (`diffusion_generate_entropy_bound`, `diffusion.cpp:442-683`)
/// against a session already `prefill`ed with the committed prefix. Returns `(argmax_canvas,
/// steps_run, aborted)` — the block's argmax canvas (the observable output — `diffusion.cpp:658`
/// writes `argmax_canvas` to `output_tokens` every step regardless of acceptance), the number of
/// steps actually run (early stop — `diffusion.cpp:665`), and whether `aborted()` stopped the
/// block mid-denoise before it converged.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the block; a struct would only rename them"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn denoise_block(
    session: &mut impl DiffusionSession,
    model: &SeamModel,
    canvas_len: usize,
    vocab: usize,
    eb: &EbConfig,
    rng: &mut Rng,
    block: usize,
    committed_before: usize,
    mut on_step: Option<&mut dyn FnMut(StepView)>,
    aborted: &dyn Fn() -> bool,
) -> Result<(Vec<u32>, usize, bool)> {
    // The device loop, where the session has one: the same schedule and the same draws, with the
    // acceptance, the canvas update and the stop test in the backend's kernel and the next step
    // enqueued before this step's stop flag is read. The session returns the state of the block's
    // executed steps only (a speculative step a stop discarded put its draws back), so the
    // generator the caller threads continues the stream the host loop would.
    if let Some(done) = session.denoise_block_device(
        model,
        DeviceBlock {
            canvas_len,
            vocab,
            eb,
            rng_state: rng.state(),
            block,
            committed_before,
            on_step: reborrow_step_hook(&mut on_step),
            aborted,
        },
    )? {
        rng.restore(done.rng_state);
        return Ok((done.canvas, done.steps, done.aborted));
    }
    let c = canvas_len;
    let s = eb.max_steps.max(1);

    // Random-initialized (NOT mask-token) working canvas — `diffusion.cpp:471-474`. Renoised
    // (non-accepted) positions get a fresh random token each step, never the mask id: this
    // sampler has no notion of "still masked", unlike the origin/LLaDA path.
    let mut current_canvas: Vec<u32> = (0..c).map(|_| rng.next_token(vocab)).collect();
    // Previous step's raw canvas logits for self-conditioning; `None` on step 0 (`sc_use=0`,
    // `diffusion.cpp:559`'s `step_idx == 0 ? 0.0f : 1.0f` gate) — the session's `denoise` already
    // treats `None` as that gate (see `DenoiseReq`'s doc), so we don't track `step_idx` separately.
    let mut sc_buffer: Option<Vec<f32>> = None;
    let mut argmax_canvas = vec![0u32; c];
    // Reusable buffer for the previous step's argmax + a "have we a previous step yet" flag
    // (`have_prev == false` is step 0, never stable — the -1 sentinel upstream). `clone_from`
    // below refills this buffer in place every step instead of allocating a fresh `Vec` clone.
    let mut prev_argmax: Vec<u32> = Vec::new();
    let mut have_prev = false;
    let mut entropy = vec![0f32; c];
    let mut denoiser = vec![0u32; c];

    // `prev_temp_inv` starts at 1.0 (`diffusion.cpp:525`) and is what SC divides by — the
    // PREVIOUS step's temperature, not the current one (`diffusion.cpp:558-559`).
    let mut prev_temp_inv = 1.0f32;
    let mut held = 0usize;
    let mut steps_run = 0usize;
    // Per-step schedule/entropy trace (`prof.diffusion_trace`, INFR_PROF_DIFFUSION_TRACE=1), for
    // diffing this sampler's entropy trajectory against `diffusion.cpp`'s; read once per block.
    let eb_trace = model.engine_cfg().prof.diffusion_trace;

    // cur_step: S downto 1 (`diffusion.cpp:530`); step_idx = S - cur_step is the 0-based step.
    let params = StepParams {
        rows: c,
        bound: eb.entropy_bound,
        confidence_threshold: eb.confidence_threshold,
        stability_threshold: eb.stability_threshold,
    };
    for cur_step in (1..=s).rev() {
        if aborted() {
            return Ok((argmax_canvas, steps_run, true));
        }
        let temp_inv = step_temp_inv(eb, cur_step, s); // line 532

        // Pre-draw the step's randomness single-threaded BEFORE the reduction (host or GPU), so
        // the result doesn't depend on thread scheduling (`diffusion.cpp:576-580`) — and ahead of
        // the `denoise` call itself: a Vulkan session uploads `u` alongside this step's forward
        // dispatch to run the reducer there (docs/models/diffusion-gemma.md).
        let mut u = vec![0f32; c];
        let mut renoise = vec![0u32; c];
        draw_step(rng, vocab, &mut u, &mut renoise);

        let outcome = session.denoise(
            model,
            &current_canvas,
            sc_buffer.as_deref(),
            prev_temp_inv,
            temp_inv,
            &u,
        )?;
        steps_run += 1;

        match outcome {
            DenoiseOutcome::Logits(logits) => {
                // Per-position argmax / entropy(softmax(raw*temp_inv)) / one multinomial draw from
                // that softmax using the pre-drawn `u[pos]` (`diffusion.cpp:583-612`'s `worker`) —
                // the host reduction, which the CPU session takes.
                // The arithmetic is `Op::EbSample`'s reference, one row per position.
                //
                // Its `exp`/`ln` over a whole vocabulary per position is a large share of a step,
                // which is why a session may reduce on the device instead
                // (docs/perf/playbook.md, "host-in-the-loop").
                check_step_len("logits", logits.len(), c * vocab)?;
                let per_pos = eb_sample_rows(&logits, vocab, &u, temp_inv);
                for (pos, &(amax, h, sampled)) in per_pos.iter().enumerate() {
                    argmax_canvas[pos] = amax;
                    entropy[pos] = h;
                    denoiser[pos] = sampled;
                }
                sc_buffer = Some(logits); // this step's raw logits self-condition the next
            }
            DenoiseOutcome::Reduced(r) => {
                // The GPU already computed what the branch above would have
                // (`Op::EbSample`) — just adopt its output.
                check_step_len("argmax ids", r.argmax.len(), c)?;
                check_step_len("entropies", r.entropy.len(), c)?;
                check_step_len("sampled ids", r.sampled.len(), c)?;
                argmax_canvas = r.argmax;
                entropy = r.entropy;
                denoiser = r.sampled;
                // Presence-only marker for the NEXT call's `sc_on` gate (`Some` = "not the first
                // step") — the GPU `dyn_sc` path (Vulkan & Metal) this outcome only ever occurs on
                // never reads the VALUES (the previous step's raw logits are already GPU-resident
                // in `sc_ping` — see `ScMode::Ping` in `seam/runner/denoise.rs`), so an empty
                // placeholder is correct, not just convenient.
                sc_buffer = Some(Vec::new());
            }
        }

        // Accept the lowest-entropy positions whose STRICTLY-EARLIER cumulative entropy stays
        // within the MI bound (`diffusion.cpp:644-652`), pick the renoise tokens and run the
        // adaptive stop — `infr_core::eb_step`'s reference, which the device step kernel
        // reproduces (NaN-safe sort + early-out scan; see the module's doc).
        let step = eb_step::canvas_step(
            &StepInput {
                entropy: &entropy,
                argmax: &argmax_canvas,
                sampled: &denoiser,
                renoise: &renoise,
                prev_argmax: have_prev.then_some(prev_argmax.as_slice()),
                params,
            },
            StepState { held, have_prev },
        );
        // Renoise: accepted -> sampled token, rest -> fresh random; the OUTPUT canvas is always
        // the argmax, whether or not a position was accepted this step (`diffusion.cpp:654-660`).
        current_canvas = step.canvas;

        if let Some(cb) = on_step.as_deref_mut() {
            cb(StepView {
                block,
                step: steps_run - 1,
                max_steps: s,
                canvas: &argmax_canvas,
                accepted: &step.accepted,
                committed_before,
            });
        }

        // Adaptive stop: argmax stable for `stability_threshold` steps AND confident (mean
        // entropy below the bound) — `diffusion.cpp:662-667`.
        held = step.state.held;
        prev_argmax.clone_from(&argmax_canvas); // reuse the buffer, no fresh per-step allocation
        have_prev = true;
        prev_temp_inv = temp_inv;
        if eb_trace {
            // `debug!`, not `info!`, unlike the other flag-gated diagnostics in this sweep: this
            // one fires once per DENOISE STEP, so at `info` it would bury the request log it shares
            // a stream with. `eb_trace` is already opt-in, so reaching it needs the flag AND
            // `RUST_LOG=debug` — deliberate for a per-step trace.
            tracing::debug!(
                "[eb_trace] block={block} step={} temp_inv={temp_inv:.6} mean_entropy={:.6} accepted={}/{} held={} stable={} confident={}",
                steps_run - 1,
                step.mean_entropy,
                step.n_accepted,
                c,
                step.state.held,
                step.stable,
                step.confident,
            );
        }
        if step.stop {
            break;
        }
    }

    Ok((argmax_canvas, steps_run, false))
}

/// Refuse a denoise step's answer of the wrong size: the sampler indexes it by canvas position,
/// and [`DiffusionSession`] is public, so the size is the implementation's word.
fn check_step_len(what: &str, got: usize, want: usize) -> Result<()> {
    if got != want {
        anyhow::bail!("diffusion denoise step returned {got} {what}, the canvas needs {want}");
    }
    Ok(())
}

/// How many of a trimmed block's `cut` tokens may be RETURNED, given `so_far` already emitted and
/// a budget of `n_predict`.
///
/// Block diffusion denoises a whole canvas and cannot produce a partial one, so `n_predict` can
/// only ever be honoured on the way out. Sizing the block count by it is not enough: a turn asking
/// for one token would return (and bill) a whole `canvas_length` block.
pub(crate) fn budget_take(cut: usize, so_far: usize, n_predict: usize) -> usize {
    cut.min(n_predict.saturating_sub(so_far))
}

/// Cut a denoised canvas at the first end-of-generation token, or (many checkpoints emit no stop
/// token) at the onset of a repetition loop — a token recurring at stride 1-2 for >= 6 reps
/// (`diffusion-cli.cpp:388-411`'s `trim_canvas`). A cut shorter than the canvas ends the turn.
///
/// The repetition cut counts as a natural end (`natural_stop`), not as a reply cut short: for a
/// checkpoint that emits no stop token, the onset of the repetition is the ordinary end of its
/// answer, and the rest of the canvas fills up with it.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn trim_canvas(canvas: &[u32], is_eog: impl Fn(u32) -> bool) -> usize {
    let n = canvas.len();
    let mut cut = n;
    for (i, &tok) in canvas.iter().enumerate() {
        if is_eog(tok) {
            cut = i;
            break;
        }
    }
    for i in 0..cut.saturating_sub(1) {
        let mut looped = false;
        for stride in 1..=2usize {
            if looped {
                break;
            }
            let mut reps = 0u32;
            let mut j = i;
            while j + stride < n && canvas[j] == canvas[j + stride] {
                reps += 1;
                j += stride;
            }
            looped = reps >= 6;
        }
        if looped {
            cut = i;
            break;
        }
    }
    cut
}

/// The block-diffusion decode loop (`diffusion-cli.cpp:417-485`'s `run_turn`, canvas branch):
/// prefill the committed prefix, denoise a block, trim it, commit (causal re-prefill next
/// iteration treats it as prompt), repeat until an end token/repetition loop, the block budget
/// (`ceil(n_predict / canvas_len)`), or the session's KV cache runs out of room. The RNG reseeds
/// to `seed` at the start of EVERY block (matching the reference:
/// `diffusion_generate_entropy_bound` constructs a fresh `std::mt19937(params.seed)` on each call,
/// and `run_turn` calls it once per block — `diffusion.cpp:467`).
///
/// `on_block`, if set, fires once per block with EXACTLY the tokens just appended to `response`
/// (`&canvas[..cut]`, post-`trim_canvas` — i.e. only ever the committed text, never the
/// still-denoising canvas `on_step` observes) right before that block's commit/break decision —
/// lets a caller (`DiffusionGemmaChat::generate_impl`) stream each finished block through the
/// shared incremental detok AS IT COMPLETES instead of waiting for every block to finish. The
/// concatenation of everything `on_block` ever receives across one call, in order, is always
/// exactly `response` (equivalently `result.tokens`) — purely an earlier, chunked view of the same
/// bytes, never a different set of tokens.
///
/// `should_stop`, if set, is the only thing polled for stopping, at every block and denoise step,
/// so it must answer yes once the process is shutting down, as
/// [`abort_requested`](crate::sampling::abort_requested) does. `None` polls the shutdown alone.
#[expect(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "each argument is a separate input of the turn, the hooks among them"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn diffusion_generate(
    session: &mut impl DiffusionSession,
    model: &SeamModel,
    prompt_tokens: &[u32],
    canvas_len: usize,
    vocab: usize,
    eos_ids: &[u32],
    eb: &EbConfig,
    n_predict: usize,
    seed: u64,
    max_ctx: usize,
    mut on_step: Option<&mut dyn FnMut(StepView)>,
    mut on_block: Option<&mut dyn FnMut(&[u32])>,
    should_stop: Option<&dyn Fn() -> bool>,
) -> Result<DiffusionGenResult> {
    // Zero requested tokens returns immediately without prefilling or running a full denoise block.
    let blocks_wanted = n_predict.div_ceil(canvas_len.max(1));
    let mut prefix: Vec<u32> = prompt_tokens.to_vec();
    let mut response: Vec<u32> = Vec::new();
    let mut steps_total = 0usize;
    let mut blocks_run = 0usize;
    let mut prompt_secs = 0f64;
    let mut decode_secs = 0f64; // every block's prefill + denoise AFTER the first prompt ingest
    let mut ctx_full = false;
    let mut natural_stop = false;
    // One source per poll: a request's own poll notes on it that the shutdown cut its reply, which
    // a second read of the latch beside it could end without.
    let aborted =
        || should_stop.map_or_else(infr_core::shutdown::shutdown_requested, |stop| stop());

    for b in 0..blocks_wanted {
        // Poll process shutdown (Ctrl-C / SIGTERM) and any per-request abort latch at every block
        // boundary (and inside `denoise_block` between denoise steps).
        if aborted() {
            break;
        }
        let max_length = prefix.len() + canvas_len;
        if max_length > max_ctx {
            if b == 0 {
                anyhow::bail!(
                    "diffusion-gemma needs the whole [prompt | canvas] to fit the session's KV \
                     cache: prefix {} + canvas {canvas_len} = {max_length} > max_ctx {max_ctx}",
                    prefix.len()
                );
            }
            ctx_full = true;
            break; // out of KV room: stop here, keep what already generated (line 447-455)
        }

        // The stop reached a forward rather than a poll: the reply ends with the blocks it has.
        let stopped_mid_forward = |e: &anyhow::Error, reply: &[u32]| {
            !reply.is_empty() && infr_core::shutdown::is_shutdown_abort(&**e) && aborted()
        };
        let t_pf = std::time::Instant::now();
        match session.prefill(model, &prefix) {
            Err(e) if stopped_mid_forward(&e, &response) => break,
            prefilled => prefilled?,
        }
        if b == 0 {
            prompt_secs = t_pf.elapsed().as_secs_f64();
        } else {
            decode_secs += t_pf.elapsed().as_secs_f64();
        }

        // Reseed every block (see this fn's doc) — `run_turn`'s per-block sampler call.
        let mut rng = Rng::new(seed);
        let t_dn = std::time::Instant::now();
        let (canvas, steps, block_aborted) = match denoise_block(
            session,
            model,
            canvas_len,
            vocab,
            eb,
            &mut rng,
            b,
            response.len(),
            reborrow_step_hook(&mut on_step),
            &aborted,
        ) {
            Err(e) if stopped_mid_forward(&e, &response) => break,
            block => block?,
        };
        decode_secs += t_dn.elapsed().as_secs_f64();
        steps_total += steps;
        if block_aborted {
            // Do not commit an incomplete mid-denoise canvas; keep already-committed blocks.
            break;
        }
        blocks_run += 1;

        let cut = trim_canvas(&canvas, |t| eos_ids.contains(&t));
        // `n_predict` is an UPPER BOUND on tokens returned, not a block count.
        //
        // A block denoises a whole `canvas_len` canvas and cannot produce a partial one, so the
        // budget could only ever be enforced on what is HANDED BACK. The compute is spent either
        // way; the contract is about the reply, which `GenStats.n_gen` bills.
        let take = budget_take(cut, response.len(), n_predict);
        if let Some(cb) = on_block.as_deref_mut() {
            cb(&canvas[..take]);
        }
        response.extend_from_slice(&canvas[..take]);
        if take < cut {
            break; // budget truncated the block before any end token or repetition loop
        }
        if cut < canvas_len {
            // Every non-stop token of this trimmed block fit inside `n_predict`, so the answer
            // ended naturally on EOG or a repetition cut — even when `response.len() == n_predict`.
            natural_stop = true;
            break; // end token or repetition loop: answer complete (line 478-480)
        }
        if response.len() >= n_predict {
            break; // budget spent — the caller asked for no more than this
        }
        prefix.extend_from_slice(&canvas[..cut]); // commit the block, denoise the next (line 481)
    }

    let n_gen = response.len();
    Ok(DiffusionGenResult {
        tokens: response,
        stats: GenStats {
            n_prompt: prompt_tokens.len(),
            prompt_secs,
            n_gen,
            decode_secs,
            n_cached: 0,
            ctx_full,
            natural_stop,
            grammar_stuck: false,
            n_chained: 0,
            decode_chain_allowed: None,
        },
        steps: steps_total,
        blocks: blocks_run,
    })
}

/// Cheap architecture peek: open the model and read `general.architecture` without building a full
/// [`SeamModel`] — lets `infr run`/`serve` pick the diffusion decode loop (and its own default
/// token budget) before paying a full model load.
///
/// `false` for a file infr does not read, which loading it reports.
///
/// # Errors
/// When the file cannot be read or is damaged.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn is_diffusion_gemma(path: &std::path::Path) -> infr_gguf::Result<bool> {
    use infr_core::WeightSource;
    Ok(crate::arch::peek_header(path)?.is_some_and(|g| {
        g.metadata().str("general.architecture") == Some(crate::arch::DIFFUSION_GEMMA)
    }))
}

/// Cheap architecture peek: `true` when `general.architecture` is a masked text-diffusion model
/// (`dream`, `llada`, or `llada-moe`).
///
/// # Errors
/// When the file cannot be read or is damaged.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn is_text_diffusion(path: &std::path::Path) -> infr_gguf::Result<bool> {
    use infr_core::WeightSource;
    Ok(crate::arch::peek_header(path)?.is_some_and(|g| {
        matches!(
            g.metadata().str("general.architecture"),
            Some(crate::arch::DREAM | crate::arch::LLADA | crate::arch::LLADA_MOE)
        )
    }))
}

#[cfg(test)]
#[path = "diffusion_tests.rs"]
pub(crate) mod tests;
