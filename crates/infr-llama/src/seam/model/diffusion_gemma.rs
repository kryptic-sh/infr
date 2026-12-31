//! [`DiffusionGemmaSession`]: the persistent DiffusionGemma two-pass session, one generic type
//! over the backend (see `docs/models/diffusion-gemma.md` and
//! [`SeamModel::diffusion_gemma_cpu_session`]).

use super::SeamModel;
use crate::seam::{
    BindWeight, DenoiseOutcome, DenoiseReq, ForwardJob, PlacementScope, ScLogits, SeamKv,
};
use anyhow::{Result, anyhow};
use infr_cpu::CpuBackend;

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
}

impl<B> DiffusionGemmaSession<B> {
    fn new(be: B, binding: Box<dyn Binding<B>>, max_ctx: usize) -> Self {
        Self {
            be,
            state: None,
            max_ctx,
            binding,
        }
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
            &vk, &self.cfg,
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
