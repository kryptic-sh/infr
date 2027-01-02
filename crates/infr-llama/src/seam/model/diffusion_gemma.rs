//! [`DiffusionGemmaSession`]: the persistent DiffusionGemma two-pass session, one generic type
//! over the backend (see `docs/models/diffusion-gemma.md` and
//! [`SeamModel::diffusion_gemma_cpu_session`]).

use super::SeamModel;
use crate::diffusion::{DeviceBlock, DeviceBlockResult, Rng, StepView, draw_step, step_temp_inv};
use crate::seam::{
    BindWeight, DenoiseOutcome, DenoiseReq, DeviceStepReq, ForwardJob, PlacementScope, ScLogits,
    SeamKv,
};
use anyhow::{Result, anyhow};
use infr_core::eb_step::{StepOutcome, StepParams};
use infr_cpu::CpuBackend;

/// One device step read back from the session's slot: its argmax canvas (empty when the caller
/// did not ask for it) and [`infr_core::eb_step::StepOutcome`]'s answer.
struct CanvasStepRead {
    argmax: Vec<u32>,
    outcome: StepOutcome,
}

/// Hand one device step's answer to the block's renderer hook and, with
/// `INFR_PROF_DIFFUSION_TRACE`, to the per-step trace — the host loop's two consumers of a step's
/// outcome, fed from the state the kernel wrote.
#[expect(
    clippy::too_many_arguments,
    reason = "the two consumers' fields of one step, passed straight through"
)]
fn report_step(
    read: &CanvasStepRead,
    on_step: &mut Option<&mut dyn FnMut(StepView)>,
    eb_trace: bool,
    block: usize,
    max_steps: usize,
    step: usize,
    temp_inv: f32,
    rows: usize,
    committed_before: usize,
) {
    if let Some(cb) = on_step.as_deref_mut() {
        cb(StepView {
            block,
            step,
            max_steps,
            canvas: &read.argmax,
            accepted: &read.outcome.accepted,
            committed_before,
        });
    }
    if eb_trace {
        tracing::debug!(
            "[eb_trace] block={block} step={step} temp_inv={temp_inv:.6} mean_entropy={:.6} \
             accepted={}/{} held={} stable={} confident={}",
            read.outcome.mean_entropy,
            read.outcome.n_accepted,
            rows,
            read.outcome.state.held,
            read.outcome.stable,
            read.outcome.confident,
        );
    }
}

/// What differs between the backends of a [`DiffusionGemmaSession`]: how weights bind, the
/// placement scope a call runs in, what a finished prefill reports, and whether the entropy-bound
/// sample is taken on the GPU. One implementation per backend, held by the session as a
/// trait object: its signatures name crate-private types (the weight binder, the placement
/// scope), so it cannot be a bound on the public session type.
trait Binding<B>: Send {
    /// Held across a call's weight binding and forward (Vulkan's placement scope).
    fn enter(&self) -> Option<PlacementScope>;

    /// The weight binder. `first_load` is true while the session has no KV state yet.
    fn bind<'a>(
        &self,
        be: &'a B,
        model: &'a SeamModel,
        first_load: bool,
        max_ctx: usize,
    ) -> Result<Box<BindWeight<'a>>>;

    /// Runs once after each prefill (a denoise step would be far too noisy for it).
    fn after_prefill(&self, be: &B);

    /// The `(sample_temp_inv, u)` a denoise hands the runner. A session that reduces on the host
    /// passes `(0.0, None)`: the same output, but no upload or readback buffers per step.
    fn reducer<'u>(&self, sample_temp_inv: f32, u: Option<&'u [f32]>) -> (f32, Option<&'u [f32]>);
}

/// The CPU reference backend: native upload, no placement, the sample taken on the host.
struct CpuBinding;

impl Binding<CpuBackend> for CpuBinding {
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

    fn reducer<'u>(
        &self,
        _sample_temp_inv: f32,
        _u: Option<&'u [f32]>,
    ) -> (f32, Option<&'u [f32]>) {
        (0.0, None)
    }
}

/// Metal uploads weights in their native GGUF dtype with no padding, unlike Vulkan's
/// `pad_to_u32_align`; nothing else in the denoise path distinguishes it.
#[cfg(metal_backend)]
struct MetalBinding;

#[cfg(metal_backend)]
impl Binding<infr_metal::MetalBackend> for MetalBinding {
    fn enter(&self) -> Option<PlacementScope> {
        None
    }

    fn bind<'a>(
        &self,
        be: &'a infr_metal::MetalBackend,
        _model: &'a SeamModel,
        _first_load: bool,
        _max_ctx: usize,
    ) -> Result<Box<BindWeight<'a>>> {
        Ok(crate::seam::metal_upload_bind(be))
    }

    fn after_prefill(&self, _be: &infr_metal::MetalBackend) {}

    fn reducer<'u>(&self, sample_temp_inv: f32, u: Option<&'u [f32]>) -> (f32, Option<&'u [f32]>) {
        (sample_temp_inv, u)
    }
}

/// Vulkan binds through the SHARED `crate::seam::vulkan_moe_binder`, so DG gets the same MoE
/// expert placement tiers (resident / `INFR_CACHE` / auto-paged) as every other MoE model — DG's
/// fused `ffn_gate_up_exps` bank pages under `Role::Gate` and its mixed Q5_0/Q8_0 down banks
/// split into per-byte-size pools (see `infr_vulkan::pager`'s MoE-session doc). The session's own
/// placement pins stay per-session, entered as the scope around every call.
#[cfg(vulkan_backend)]
struct VulkanBinding {
    pins: std::sync::Arc<crate::seam::PlacementPins>,
}

#[cfg(vulkan_backend)]
impl Binding<infr_vulkan::VulkanBackend> for VulkanBinding {
    fn enter(&self) -> Option<PlacementScope> {
        Some(PlacementScope::enter(self.pins.clone()))
    }

    fn bind<'a>(
        &self,
        be: &'a infr_vulkan::VulkanBackend,
        model: &'a SeamModel,
        first_load: bool,
        max_ctx: usize,
    ) -> Result<Box<BindWeight<'a>>> {
        crate::seam::vulkan_moe_binder(
            be,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            first_load,
            max_ctx,
        )
    }

    fn after_prefill(&self, be: &infr_vulkan::VulkanBackend) {
        be.print_moe_pager_stats();
    }

    fn reducer<'u>(&self, sample_temp_inv: f32, u: Option<&'u [f32]>) -> (f32, Option<&'u [f32]>) {
        (sample_temp_inv, u)
    }
}

/// A persistent session for DiffusionGemma's two-pass forward. Model-independent (like
/// [`DenseSession`](super::DenseSession)) — `prefill`/`denoise` take the `&SeamModel` per call
/// instead of borrowing it at construction, so a [`crate::chat::ChatModel`] can hold both an
/// owned `SeamModel` and a persistent session side by side (with no self-referential
/// borrow). `B` is the backend; the weight binder, placement scope, after-prefill hook (pager
/// stats) and reducer choice are the only other per-backend state.
pub struct DiffusionGemmaSession<B> {
    be: B,
    state: Option<SeamKv>,
    max_ctx: usize,
    binding: Box<dyn Binding<B>>,
    /// Test-only: run the entropy-bound step loop on the host whatever the device can do — the
    /// reference arm of the device-loop comparison (`diffusion_gemma_tests.rs`).
    #[cfg(test)]
    host_step_loop: bool,
}

impl<B> DiffusionGemmaSession<B> {
    fn new(be: B, binding: Box<dyn Binding<B>>, max_ctx: usize) -> Self {
        Self {
            be,
            state: None,
            max_ctx,
            binding,
            #[cfg(test)]
            host_step_loop: false,
        }
    }

    /// Test-only: force the host step loop on this session.
    #[cfg(test)]
    pub(crate) fn with_host_step_loop(mut self) -> Self {
        self.host_step_loop = true;
        self
    }
}

impl DiffusionGemmaSession<CpuBackend> {
    pub(super) fn new_cpu(be: CpuBackend, max_ctx: usize) -> Self {
        Self::new(be, Box::new(CpuBinding), max_ctx)
    }

    /// The resolved [`super::BenchDevice`] for this CPU session.
    pub fn bench_device(&self) -> super::BenchDevice {
        super::BenchDevice::cpu()
    }
}

#[cfg(vulkan_backend)]
impl DiffusionGemmaSession<infr_vulkan::VulkanBackend> {
    pub(super) fn new_vulkan(
        be: infr_vulkan::VulkanBackend,
        pins: std::sync::Arc<crate::seam::PlacementPins>,
        max_ctx: usize,
    ) -> Self {
        Self::new(be, Box::new(VulkanBinding { pins }), max_ctx)
    }

    /// A reader of this session's device memory that does not borrow the session.
    pub(crate) fn vram_probe(&self) -> infr_vulkan::VramProbe {
        self.be.vram_probe()
    }

    /// The resolved [`super::BenchDevice`] for this Vulkan session.
    pub fn bench_device(&self) -> super::BenchDevice {
        super::BenchDevice::vulkan(&self.be)
    }
}

#[cfg(metal_backend)]
impl DiffusionGemmaSession<infr_metal::MetalBackend> {
    pub(super) fn new_metal(be: infr_metal::MetalBackend, max_ctx: usize) -> Self {
        Self::new(be, Box::new(MetalBinding), max_ctx)
    }

    /// The resolved [`super::BenchDevice`] for this Metal session.
    pub fn bench_device(&self) -> super::BenchDevice {
        super::BenchDevice::metal(self.device_name())
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<B: infr_core::backend::Backend> DiffusionGemmaSession<B> {
    /// Forget the cached prompt and step-conditioning validity while keeping bound weights, KV
    /// buffers, and the static self-conditioning soft-embedding weight (`sc_embt`): the next
    /// prefill starts at row 0.
    pub fn reset(&mut self) {
        if let Some(kv) = &mut self.state {
            kv.reset();
        }
    }

    /// Build the session's one-time DiffusionGemma state ahead of the first denoise step, so a
    /// caller that times denoise steps (`infr bench`) starts from a session whose first step
    /// builds nothing: the host f32 `token_embd` table, the backend's self-conditioning weights
    /// (the device soft-embedding weight `sc_embt` where SC runs in the graph, the host
    /// self-cond MLP weights where it runs on the host), both denoise plans where the graph
    /// varies with self-conditioning, the ping-pong logits pair on the in-graph SC backends, and
    /// the entropy-bound sampler's buffers (and the sampler op folded into the plans) where the
    /// backend reduces on device.
    ///
    /// The session must already be prefilled (`prefill`) with the prompt the timed steps will
    /// run at: the denoise plans are keyed by that prompt length. Runs one self-conditioning-off
    /// and one self-conditioning-on denoise step over `canvas_tokens` (the model's
    /// `canvas_length` tokens the timed steps will use), then [`reset`](Self::reset)s the KV
    /// slots — every one-time allocation and plan stays, the next prefill starts at position 0,
    /// and generated output is unchanged.
    pub fn prepare(&mut self, model: &SeamModel, canvas_tokens: &[u32]) -> Result<()> {
        {
            let Some(kv) = self.state.as_mut() else {
                return Err(anyhow!(
                    "denoise prepare: prefill the session before preparing it"
                ));
            };
            let _scope = self.binding.enter();
            crate::seam::runner::prepare_denoise(
                &self.be,
                &model.cfg,
                &model.ecfg,
                &model.gguf,
                model.embd(),
                kv,
            )?;
        }
        // The two step shapes a block starts with — step 0 with self-conditioning off, then the
        // first self-conditioned step — the same pair `denoise_block` runs, so the denoise
        // plans (with the entropy-bound sampler folded in where the backend reduces on device),
        // ping pair and reducer buffers are built here instead
        // of on the clock.
        let u = vec![0.5f32; canvas_tokens.len()];
        let temp_inv = 1.0f32;
        let first = self.denoise(model, canvas_tokens, None, temp_inv, temp_inv, Some(&u))?;
        let seed: Vec<f32> = match first {
            DenoiseOutcome::Logits(logits) => logits,
            DenoiseOutcome::Reduced(_) => Vec::new(),
        };
        self.denoise(
            model,
            canvas_tokens,
            Some(&seed),
            temp_inv,
            temp_inv,
            Some(&u),
        )?;
        self.reset();
        Ok(())
    }

    /// Run one block's entropy-bound denoise loop with the acceptance, the canvas update and the
    /// stop test on the device ([`DeviceBlock`]): each step is this session's denoise forward
    /// with the folded sampler plus the backend's canvas-step kernel ([`Backend::canvas_step`]),
    /// the canvas living in the session's two id slots — the host reads only the step's small
    /// state words (and its argmax canvas, the block's output), never its entropy/sampled triple,
    /// and enqueues step `s + 1` before it reads step `s`'s stop flag. On a stop the speculative
    /// step is discarded: its draws are undone from the snapshotted generator
    /// ([`Rng::restore`], returned in [`DeviceBlockResult::rng_state`]) and the ping slot and
    /// sampler statistics its forward moved are put back.
    ///
    /// `Ok(None)` where this session does not run the loop on its device: a backend whose
    /// canvas-step kernel does not take the canvas (Metal: no f64), a session whose sampler
    /// reduces on the host (the CPU's), or a denoise plan that does not gather its canvas rows on
    /// the device (`crate::seam::runner::device_step_loop`).
    pub(crate) fn denoise_block_on_device(
        &mut self,
        model: &SeamModel,
        block: DeviceBlock<'_>,
    ) -> Result<Option<DeviceBlockResult>> {
        let DeviceBlock {
            canvas_len: c,
            vocab,
            eb,
            rng_state,
            block: block_idx,
            committed_before,
            mut on_step,
            aborted,
        } = block;
        let reduces_on_device = self.binding.reducer(1.0, Some(&[][..])).1.is_some();
        #[cfg(test)]
        if self.host_step_loop {
            return Ok(None);
        }
        if !reduces_on_device
            || !crate::seam::runner::device_step_loop(
                &self.be,
                &model.cfg,
                &model.ecfg,
                &model.gguf,
                c,
            )
        {
            return Ok(None);
        }
        let s = eb.max_steps.max(1);
        let eb_trace = model.engine_cfg().prof.diffusion_trace;
        let params = StepParams {
            rows: c,
            bound: eb.entropy_bound,
            confidence_threshold: eb.confidence_threshold,
            stability_threshold: eb.stability_threshold,
        };
        // The block's initial random canvas (`diffusion.cpp:471-474`) and every step's draws come
        // off the same generator the host loop draws them from, in its order.
        let mut rng = Rng::new(rng_state);
        let initial_canvas: Vec<u32> = (0..c).map(|_| rng.next_token(vocab)).collect();
        let after_initial = rng.state();
        if aborted() {
            // The host loop draws the initial canvas, then polls: the block keeps the all-zero
            // argmax it never computed and consumes the same draws.
            return Ok(Some(DeviceBlockResult {
                canvas: vec![0u32; c],
                steps: 0,
                aborted: true,
                rng_state: after_initial,
            }));
        }
        let mut u = vec![0f32; c];
        let mut renoise = vec![0u32; c];
        draw_step(&mut rng, vocab, &mut u, &mut renoise);
        // `cur_step` walks the schedule's `s` down to `1`; `temp_inv` is this step's sampler
        // temperature divisor, and the next step's self-conditioning divisor.
        let mut cur_step = s;
        let mut temp_inv = step_temp_inv(eb, cur_step, s);
        self.denoise_device_step(
            model,
            &initial_canvas,
            false, // step 0 is never self-conditioned (`diffusion.cpp:559`)
            1.0,
            temp_inv,
            &u,
            &renoise,
            0,
            params,
        )?;
        let hook = on_step.is_some();
        // The step whose answer is read this iteration (0-based); `cur_step` is its position in
        // the schedule (`s` down to `1`), and `temp_inv` its sampler divisor.
        let mut step = 0usize;
        let mut aborted_block = false;
        // The generator and bookkeeping snapshots taken before the step enqueued beside the one
        // being read (`step + 1`), which a stop or an abort discards that step with.
        let mut next_snapshot = 0u64;
        let mut next_saved = (0usize, false, None::<f32>);
        let (argmax_canvas, steps_run) = loop {
            // Enqueue step `step + 1`, when the schedule has one, BEFORE reading step `step`'s
            // stop flag: a stop or an abort discards it.
            let next_cur_step = cur_step - 1;
            let next_temp_inv = step_temp_inv(eb, next_cur_step, s);
            let next_submitted = next_cur_step >= 1;
            if next_submitted {
                next_snapshot = rng.state();
                let mut next_u = vec![0f32; c];
                let mut next_renoise = vec![0u32; c];
                draw_step(&mut rng, vocab, &mut next_u, &mut next_renoise);
                next_saved = self.device_step_bookkeeping();
                self.denoise_device_step(
                    model,
                    &initial_canvas,
                    true,
                    temp_inv,
                    next_temp_inv,
                    &next_u,
                    &next_renoise,
                    step + 1,
                    params,
                )?;
            }
            // Read this step's answer, report it and honour its stop — the host loop checks the
            // stop BEFORE it polls the latch for the next step, so a stop and an abort at the
            // same boundary are a natural stop here too.
            let read = self.read_canvas_step(step, hook)?;
            let stop = read.outcome.stop;
            report_step(
                &read,
                &mut on_step,
                eb_trace,
                block_idx,
                s,
                step,
                temp_inv,
                c,
                committed_before,
            );
            if stop || !next_submitted {
                // A stop discards the speculative step's draws, ping slot and sampler statistics
                // (its logits sit in a slot this block never reads again, and the KV rows it
                // wrote are overwritten by the next block's prefill of the committed canvas); the
                // last scheduled step enqueued nothing beside it.
                if next_submitted {
                    rng.restore(next_snapshot);
                    self.restore_device_step_bookkeeping(next_saved);
                }
                break (read.argmax, step + 1);
            }
            if aborted() {
                // A stop between steps (the host loop polls before drawing the next step, the
                // last scheduled one included): the block keeps this step's canvas, uncommitted,
                // and the speculative step is discarded the same way.
                aborted_block = true;
                rng.restore(next_snapshot);
                self.restore_device_step_bookkeeping(next_saved);
                break (read.argmax, step + 1);
            }
            step += 1;
            cur_step = next_cur_step;
            temp_inv = next_temp_inv;
        };
        Ok(Some(DeviceBlockResult {
            canvas: argmax_canvas,
            steps: steps_run,
            aborted: aborted_block,
            rng_state: rng.state(),
        }))
    }

    /// One step of the device step loop: the denoise forward with the folded sampler plus the
    /// backend's canvas-step kernel, reading the canvas ids from the session's slot `step % 2` and
    /// writing the next canvas into the other.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per input of a step: its schedule temperatures, its draws and its slot"
    )]
    fn denoise_device_step(
        &mut self,
        model: &SeamModel,
        canvas: &[u32],
        sc_on: bool,
        temp_inv: f32,
        sample_temp_inv: f32,
        u: &[f32],
        renoise: &[u32],
        step: usize,
        params: StepParams,
    ) -> Result<()> {
        let mut out_logits = Vec::new();
        let mut reduced = None;
        let _scope = self.binding.enter();
        let bind = self
            .binding
            .bind(&self.be, model, self.state.is_none(), self.max_ctx)?;
        crate::seam::generate_dense_backend(
            &self.be,
            &*bind,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            model.embd(),
            model.per_layer_embd.as_ref(),
            &[],
            0,
            |_| {},
            &mut self.state,
            self.max_ctx,
            ForwardJob {
                denoise_req: Some(DenoiseReq {
                    canvas_tokens: canvas,
                    sc_logits: if sc_on {
                        // On the ping path the previous step's raw logits are already
                        // device-resident: the slice is a placeholder, never read.
                        ScLogits::Kept(&[])
                    } else {
                        ScLogits::Off
                    },
                    temp_inv,
                    out_logits: &mut out_logits,
                    u: Some(u),
                    sample_temp_inv,
                    reduced: &mut reduced,
                    device: Some(DeviceStepReq {
                        step,
                        renoise,
                        params,
                    }),
                }),
                ..Default::default()
            },
        )?;
        Ok(())
    }

    /// Read a device step's answer back: its `[STATE_WORDS]` state words, its argmax canvas (the
    /// block's output and the renderer hook's view) and, where the caller needs them, its
    /// accepted mask.
    fn read_canvas_step(&self, step: usize, want_accepted: bool) -> Result<CanvasStepRead> {
        let rows = self.device_step_rows();
        let kv = self
            .state
            .as_ref()
            .expect("a device step ran on this session");
        let ebuf = kv
            .eb_bufs
            .as_ref()
            .expect("a device step allocated the reducer buffers");
        let slot = step % 2;
        let mut words = [0f32; infr_core::eb_step::STATE_WORDS];
        self.be
            .download(
                ebuf.state[slot].as_ref(),
                bytemuck::cast_slice_mut(&mut words),
            )
            .map_err(|e| anyhow!("{e}"))?;
        let mut accepted: Vec<f32> = Vec::new();
        if want_accepted {
            accepted.resize(rows, 0.0);
            self.be
                .download(
                    ebuf.accepted[slot].as_ref(),
                    bytemuck::cast_slice_mut(&mut accepted),
                )
                .map_err(|e| anyhow!("{e}"))?;
        }
        let mut argmax = vec![0u32; rows];
        self.be
            .download(
                ebuf.argmax[slot].as_ref(),
                bytemuck::cast_slice_mut(&mut argmax),
            )
            .map_err(|e| anyhow!("{e}"))?;
        Ok(CanvasStepRead {
            argmax,
            outcome: infr_core::eb_step::outcome_from(&accepted, &words),
        })
    }

    /// The canvas rows of the reducer buffers a device step wrote.
    fn device_step_rows(&self) -> usize {
        self.state
            .as_ref()
            .and_then(|kv| kv.eb_bufs.as_ref())
            .map(|b| b.rows)
            .expect("a device step allocated the reducer buffers")
    }

    /// What a speculative device step moves that a discarded one puts back: the ping slot the next
    /// step reads, whether it holds valid logits, and the sampler statistics' temperature.
    fn device_step_bookkeeping(&self) -> (usize, bool, Option<f32>) {
        let kv = self
            .state
            .as_ref()
            .expect("a device step ran on this session");
        (
            kv.sc_ping_write,
            kv.sc_ping_valid,
            kv.eb_bufs.as_ref().and_then(|b| b.stats_temp_inv),
        )
    }

    /// Put back what [`Self::device_step_bookkeeping`] saved.
    fn restore_device_step_bookkeeping(&mut self, saved: (usize, bool, Option<f32>)) {
        let kv = self
            .state
            .as_mut()
            .expect("a device step ran on this session");
        kv.sc_ping_write = saved.0;
        kv.sc_ping_valid = saved.1;
        if let Some(ebuf) = kv.eb_bufs.as_mut() {
            ebuf.stats_temp_inv = saved.2;
        }
    }

    /// The prompt tokens the cache holds.
    #[cfg(test)]
    pub(crate) fn cached_len(&self) -> usize {
        self.state.as_ref().map_or(0, SeamKv::cached_len)
    }

    /// The name of the device this session's backend bound (from
    /// [`infr_core::backend::Backend::capabilities`]).
    pub fn device_name(&self) -> String {
        self.be.capabilities().name
    }

    /// Causal prefill of `tokens` (encoder scalars, chunked/per-token like every other dense
    /// prefill on this seam) — writes KV rows `0..tokens.len()`. Call once per block before
    /// [`denoise`](Self::denoise); a second call with a prompt that EXTENDS the previous one
    /// continues the session (prefix reuse), matching every other session on this seam.
    pub fn prefill(&mut self, model: &SeamModel, tokens: &[u32]) -> Result<()> {
        let _scope = self.binding.enter();
        let bind = self
            .binding
            .bind(&self.be, model, self.state.is_none(), self.max_ctx)?;
        crate::seam::generate_dense_backend(
            &self.be,
            &*bind,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            model.embd(),
            model.per_layer_embd.as_ref(),
            tokens,
            1, // rides the ordinary per-token causal-prefill loop (see `verify_dense_cpu`'s doc)
            |_| {},
            &mut self.state,
            self.max_ctx,
            ForwardJob::default(),
        )?;
        // Once per prefill (a denoise step would print per step — far too noisy).
        self.binding.after_prefill(&self.be);
        Ok(())
    }

    /// ONE canvas denoise forward over the session's already-prefilled prompt (see
    /// `DenoiseReq`'s doc): `canvas_tokens.len()` MUST match every call on this session (the
    /// model's `canvas_length`). `sc_logits` is the PREVIOUS step's raw canvas logits for
    /// self-conditioning (`None` = off, matching the reference's step-0 gate); `temp_inv` is the
    /// self-conditioning softmax temperature divisor (unused when `sc_logits` is `None`). Errors
    /// instead of panicking before [`prefill`](Self::prefill) is ever called (an empty prompt,
    /// P=0).
    ///
    /// When the session asks for the reduced outcome (Vulkan & Metal) and `u` is `Some`, the
    /// runner runs `Op::EbSample` on this step's logits (see [`DenoiseOutcome`]) —
    /// `sample_temp_inv` is THIS step's sampler temperature divisor (`denoise_block`'s local
    /// `temp_inv`, distinct from `temp_inv`, the PREVIOUS step's self-conditioning divisor) and
    /// `u` is `canvas_tokens.len()` host-drawn uniform `[0,1)` floats (the seeded CDF-inversion
    /// draw). `u: None` always takes the full-logits path, and so does the CPU session,
    /// whatever `u` is. Callers handle both outcomes.
    pub fn denoise(
        &mut self,
        model: &SeamModel,
        canvas_tokens: &[u32],
        sc_logits: Option<&[f32]>,
        temp_inv: f32,
        sample_temp_inv: f32,
        u: Option<&[f32]>,
    ) -> Result<DenoiseOutcome> {
        let mut out_logits = Vec::new();
        let mut reduced = None;
        let (sample_temp_inv, u) = self.binding.reducer(sample_temp_inv, u);
        let _scope = self.binding.enter();
        // Only ever CALLED when this denoise is the session's first load (no prior `prefill` — a
        // direct-denoise test), where it must make the same placement decision prefill would
        // have.
        let bind = self
            .binding
            .bind(&self.be, model, self.state.is_none(), self.max_ctx)?;
        crate::seam::generate_dense_backend(
            &self.be,
            &*bind,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            model.embd(),
            model.per_layer_embd.as_ref(),
            &[], // denoise never touches the prompt/generation token stream — see `DenoiseReq`
            0,
            |_| {},
            &mut self.state,
            self.max_ctx,
            ForwardJob {
                denoise_req: Some(DenoiseReq {
                    canvas_tokens,
                    sc_logits: match sc_logits {
                        None => ScLogits::Off,
                        Some(s) => ScLogits::Kept(s),
                    },
                    temp_inv,
                    out_logits: &mut out_logits,
                    u,
                    sample_temp_inv,
                    reduced: &mut reduced,
                    device: None,
                }),
                ..Default::default()
            },
        )?;
        Ok(match reduced {
            Some(r) => DenoiseOutcome::Reduced(r),
            None => DenoiseOutcome::Logits(out_logits),
        })
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SeamModel {
    /// Open a DiffusionGemma denoise session on the CPU reference backend (see
    /// `docs/models/diffusion-gemma.md`): [`prefill`](DiffusionGemmaSession::prefill) causally
    /// prefills the prompt ONCE (encoder scalars, KV rows `0..P`), then repeated
    /// [`denoise`](DiffusionGemmaSession::denoise) calls forward the C-row canvas (decoder
    /// scalars, the bidirectional `Canvas` mask) against the SAME session — each call OVERWRITES
    /// KV rows `P..P+C`, so a caller can denoise the same block with a different partially-
    /// unmasked canvas over and over (the diffusion decode loop). `max_ctx` sizes the session's KV
    /// cache (must fit the whole prompt + canvas_length + any headroom for later blocks).
    pub fn diffusion_gemma_cpu_session(&self, max_ctx: usize) -> DiffusionGemmaSession<CpuBackend> {
        DiffusionGemmaSession::new_cpu(CpuBackend::new_with(self.ecfg.clone()), max_ctx)
    }

    /// [`diffusion_gemma_cpu_session`](Self::diffusion_gemma_cpu_session)'s Vulkan twin, for the
    /// CPU/Vulkan cross-backend parity check.
    #[cfg(vulkan_backend)]
    pub fn diffusion_gemma_vulkan_session(
        &self,
        max_ctx: usize,
    ) -> Result<DiffusionGemmaSession<infr_vulkan::VulkanBackend>> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "vulkan")?;
        let vk = infr_vulkan::VulkanBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("vulkan init: {e}"))?;
        let pins = std::sync::Arc::new(crate::seam::PlacementPins::for_vulkan_session(
            &vk, &self.cfg, &self.gguf,
        ));
        Ok(DiffusionGemmaSession::new_vulkan(vk, pins, max_ctx))
    }

    /// [`diffusion_gemma_vulkan_session`](Self::diffusion_gemma_vulkan_session)'s Metal twin
    /// (see docs/models/diffusion-gemma.md's Metal note): native-dtype weight upload, no placement
    /// pins, no pager stats, GPU-resident `sc_ping` self-conditioning, and GPU `Op::EbSample`
    /// reduction.
    #[cfg(metal_backend)]
    pub fn diffusion_gemma_metal_session(
        &self,
        max_ctx: usize,
    ) -> Result<DiffusionGemmaSession<infr_metal::MetalBackend>> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "metal")?;
        let mtl = infr_metal::MetalBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("metal init: {e}"))?;
        Ok(DiffusionGemmaSession::new_metal(mtl, max_ctx))
    }
}

#[cfg(test)]
#[path = "diffusion_gemma_tests.rs"]
mod tests;
