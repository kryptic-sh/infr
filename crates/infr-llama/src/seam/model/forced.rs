//! [`SeamModel`]'s raw-logit entry points: prefill and per-row logits for cross-backend
//! checks, teacher-forced runs and the greedy tail.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SeamModel {
    /// DiffusionGemma validation: a causal prefill of `tokens` on the CPU reference
    /// backend, returning the LAST token's raw logits (`[vocab]`, pre-softmax, post-softcap). Not
    /// specific to diffusion-gemma — works for any arch on this seam — but this is its only
    /// caller today (see `docs/models/diffusion-gemma.md`).
    pub fn prefill_logits_cpu(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        crate::seam::verify_dense_cpu(
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
        )
    }

    /// [`prefill_logits_cpu`](Self::prefill_logits_cpu)'s MTP twin (issue #33,
    /// docs/models/mtp.md): ALSO returns the LM-head INPUT row (post-`output_norm`, pre-lm_head)
    /// for the same last-prompt-token row the logits came from — the `h_p` primitive the MTP driver
    /// needs, validated here via `lm_head(h) == logits`. Returns `(logits, h)`.
    pub fn prefill_logits_and_h_cpu(&self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        crate::seam::verify_dense_cpu_with_h(
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
        )
    }

    /// [`prefill_logits_and_h_cpu`](Self::prefill_logits_and_h_cpu)'s ALL-ROWS twin (MTP,
    /// issue #33): returns the LM-head input row for EVERY one of `tokens`, not just the last — the
    /// shape `crate::mtp::catch_up` needs to prime the head's KV over a whole prompt in one call
    /// (`docs/models/mtp.md`'s `process()` hook runs after every target ubatch, not just the
    /// sampled row). Dense non-MoE models only. Returns
    /// `(logits [tokens.len()*vocab], h [tokens.len()*n_embd])`.
    pub fn verify_logits_and_h_cpu(&self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        crate::seam::verify_rows_cpu_with_h(
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
        )
    }

    /// [`verify_logits_and_h_cpu`](Self::verify_logits_and_h_cpu)'s text-diffusion entry point:
    /// runs a single bidirectional forward over `tokens` (`[tokens.len() * vocab]`) on the CPU
    /// backend for `dream`, `llada`, and `llada-moe` (including MoE).
    pub fn text_diffusion_logits_cpu(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let (logits, _) = self.verify_logits_and_h_cpu(tokens)?;
        Ok(logits)
    }

    /// [`text_diffusion_logits_cpu`](Self::text_diffusion_logits_cpu)'s Vulkan twin: runs a
    /// single bidirectional forward over `tokens` (`[tokens.len() * vocab]`) on the Vulkan
    /// backend for `dream`, `llada`, and `llada-moe` (including MoE).
    #[cfg(not(target_os = "macos"))]
    pub fn text_diffusion_logits_vulkan(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.verify_logits_vulkan(tokens)
    }

    /// [`text_diffusion_logits_cpu`](Self::text_diffusion_logits_cpu)'s Metal twin: runs a
    /// single bidirectional forward over `tokens` (`[tokens.len() * vocab]`) on the Metal
    /// backend for `dream`, `llada`, and `llada-moe`.
    #[cfg(target_os = "macos")]
    pub fn text_diffusion_logits_metal(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "metal")?;
        let mtl = infr_metal::MetalBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("metal init: {e}"))?;
        crate::seam::verify_rows_metal(
            &mtl,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
        )
    }

    /// [`prefill_logits_cpu`](Self::prefill_logits_cpu)'s Vulkan twin, for the CPU/Vulkan
    /// cross-backend parity check.
    #[cfg(not(target_os = "macos"))]
    pub fn prefill_logits_vulkan(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "vulkan")?;
        let vk = infr_vulkan::VulkanBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("vulkan init: {e}"))?;
        crate::seam::verify_dense_vulkan(
            &vk,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
        )
    }

    /// [`verify_logits_and_h_cpu`](Self::verify_logits_and_h_cpu)'s Vulkan twin, logits only:
    /// every position's next-token logits (`[tokens.len() * vocab]`) from one batched prefill
    /// forward. Dense non-MoE models only.
    #[cfg(not(target_os = "macos"))]
    pub fn verify_logits_vulkan(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "vulkan")?;
        let vk = infr_vulkan::VulkanBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("vulkan init: {e}"))?;
        crate::seam::verify_rows_vulkan(
            &vk,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
        )
    }

    /// The KV context a [`forced_logits`](Self::forced_logits) run on Vulkan asking for
    /// `want_ctx` ([`crate::seam::forced_want_ctx`]) gets on this machine's device, with `edit`
    /// applied as that run would apply it. It costs a model load, not the run: the session is
    /// sized on a one-token prompt (`first`, any token of the vocabulary) and nothing runs. Less
    /// than `want_ctx`: the device's room or the model's own context limit shrank the session.
    pub fn forced_ctx_vulkan(
        &self,
        edit: impl FnOnce(&mut crate::EngineConfig),
        first: u32,
        want_ctx: usize,
    ) -> Result<usize> {
        #[cfg(not(target_os = "macos"))]
        {
            let mut ec = (*self.ecfg).clone();
            edit(&mut ec);
            crate::seam::forced_ctx_vulkan(
                &self.gguf,
                &self.cfg,
                &std::sync::Arc::new(ec),
                self.embd(),
                self.per_layer_embd.as_ref(),
                first,
                want_ctx,
            )
        }
        #[cfg(target_os = "macos")]
        {
            let _ = (edit, first, want_ctx);
            Err(anyhow!("the Vulkan backend is not available on macOS"))
        }
    }

    /// Teacher-forced logits (see `crate::tolerance`): `prompt` through a fresh backend `on`,
    /// then `n_steps` decode steps, each feeding the token `next(step, row)` picks from the row
    /// just produced, with the logits captured at every position — the batched prefill's rows
    /// and each decode step's. `edit` adjusts a copy of this model's engine configuration for the
    /// run (a prefill chunk height, a tuning switch, a KV format), so one loaded model serves
    /// every configuration a comparison needs.
    ///
    /// `route` forces a routed-expert (MoE) model's routing as well: every router-selected layer
    /// then runs, at every position, on the experts `route` holds for it (another run's
    /// [`crate::seam::ForcedLogits::routing`], the reference's) instead of its own router's, so
    /// two backends cannot part ways at a router near tie. The run's own selections come back in
    /// its `routing` either way. `None` for a dense model, and for the run that sets the routing.
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the run"
    )]
    pub fn forced_logits(
        &self,
        on: crate::seam::ForcedOn,
        edit: impl FnOnce(&mut crate::EngineConfig),
        prompt: &[u32],
        n_steps: usize,
        head: crate::seam::PrefillHead,
        route: Option<&crate::seam::Routing>,
        next: impl FnMut(usize, &[f32]) -> u32,
    ) -> Result<crate::seam::ForcedLogits> {
        self.forced_logits_with_denoise(on, edit, prompt, n_steps, head, route, &[], None, next)
    }

    /// [`forced_logits`](Self::forced_logits) followed by canvas `denoise` steps on the same
    /// session. When `denoise_sc` is `Some`, step `k >= 1` conditions on the supplied reference
    /// logits of step `k - 1` (writing them into Vulkan's `sc_ping` read slot) instead of its own.
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the run"
    )]
    pub fn forced_logits_with_denoise(
        &self,
        on: crate::seam::ForcedOn,
        edit: impl FnOnce(&mut crate::EngineConfig),
        prompt: &[u32],
        n_steps: usize,
        head: crate::seam::PrefillHead,
        route: Option<&crate::seam::Routing>,
        denoise: &[crate::seam::DenoiseStep],
        denoise_sc: Option<&[f32]>,
        next: impl FnMut(usize, &[f32]) -> u32,
    ) -> Result<crate::seam::ForcedLogits> {
        let mut ec = (*self.ecfg).clone();
        edit(&mut ec);
        let ec = std::sync::Arc::new(ec);
        let (g, c, embd, ple) = (
            &self.gguf,
            &self.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
        );
        match on {
            crate::seam::ForcedOn::CpuReference | crate::seam::ForcedOn::Cpu => {
                crate::seam::forced_run_cpu(
                    on == crate::seam::ForcedOn::CpuReference,
                    None,
                    g,
                    c,
                    &ec,
                    embd,
                    ple,
                    prompt,
                    n_steps,
                    head,
                    route,
                    denoise,
                    denoise_sc,
                    next,
                )
            }
            #[cfg(not(target_os = "macos"))]
            crate::seam::ForcedOn::Vulkan => crate::seam::forced_run_vulkan(
                g, c, &ec, embd, ple, prompt, n_steps, head, route, denoise, denoise_sc, next,
            ),
            #[cfg(target_os = "macos")]
            crate::seam::ForcedOn::Vulkan => {
                Err(anyhow!("the Vulkan backend is not available on macOS"))
            }
            #[cfg(target_os = "macos")]
            crate::seam::ForcedOn::Metal => crate::seam::forced_run_metal(
                g, c, &ec, embd, ple, prompt, n_steps, head, route, denoise, denoise_sc, next,
            ),
            #[cfg(not(target_os = "macos"))]
            crate::seam::ForcedOn::Metal => Err(anyhow!("the Metal backend runs on macOS only")),
        }
    }

    /// [`forced_logits`](Self::forced_logits) on an emulated CPU reference
    /// ([`infr_cpu::CpuBackend::reference_emulating`]): each op rounds what `emulation` says, and
    /// the graphs are built to `shape`, the GPU run's ([`crate::seam::ForcedLogits::shape`]),
    /// so that the ops `emulation` was made from are the ops this run computes. A graph, op or
    /// part of an op `emulation` does not file is an error when it executes.
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the run"
    )]
    pub fn forced_logits_emulated(
        &self,
        emulation: std::sync::Arc<infr_cpu::emulation::Emulation>,
        shape: crate::seam::GraphShape,
        edit: impl FnOnce(&mut crate::EngineConfig),
        prompt: &[u32],
        n_steps: usize,
        head: crate::seam::PrefillHead,
        route: Option<&crate::seam::Routing>,
        next: impl FnMut(usize, &[f32]) -> u32,
    ) -> Result<crate::seam::ForcedLogits> {
        self.forced_logits_emulated_with_denoise(
            emulation,
            shape,
            edit,
            prompt,
            n_steps,
            head,
            route,
            &[],
            None,
            next,
        )
    }

    /// [`forced_logits_emulated`](Self::forced_logits_emulated) followed by canvas `denoise` steps.
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the run"
    )]
    pub fn forced_logits_emulated_with_denoise(
        &self,
        emulation: std::sync::Arc<infr_cpu::emulation::Emulation>,
        shape: crate::seam::GraphShape,
        edit: impl FnOnce(&mut crate::EngineConfig),
        prompt: &[u32],
        n_steps: usize,
        head: crate::seam::PrefillHead,
        route: Option<&crate::seam::Routing>,
        denoise: &[crate::seam::DenoiseStep],
        denoise_sc: Option<&[f32]>,
        next: impl FnMut(usize, &[f32]) -> u32,
    ) -> Result<crate::seam::ForcedLogits> {
        let mut ec = (*self.ecfg).clone();
        edit(&mut ec);
        crate::seam::forced_run_cpu(
            true,
            Some((emulation, shape)),
            &self.gguf,
            &self.cfg,
            &std::sync::Arc::new(ec),
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt,
            n_steps,
            head,
            route,
            denoise,
            denoise_sc,
            next,
        )
    }

    /// A production greedy generation of `n` tokens after `prompt` on a fresh Vulkan backend, and
    /// the logits of one more per-token step on its session
    /// ([`crate::seam::GreedyTail`]). `edit` adjusts a copy of this model's engine
    /// configuration for the run, as in [`forced_logits`](Self::forced_logits):
    /// `spec.decode_chain` picks between the chained decode and one replay per token. Together
    /// with a [`forced_logits`](Self::forced_logits) run along the same tokens this is how the
    /// chained and the replayed decode, which no teacher-forced run exercises, are held to the
    /// per-token path one does.
    pub fn greedy_tail_vulkan(
        &self,
        edit: impl FnOnce(&mut crate::EngineConfig),
        prompt: &[u32],
        n: usize,
    ) -> Result<crate::seam::GreedyTail> {
        #[cfg(not(target_os = "macos"))]
        {
            let mut ec = (*self.ecfg).clone();
            edit(&mut ec);
            crate::seam::greedy_tail_vulkan(
                &self.gguf,
                &self.cfg,
                &std::sync::Arc::new(ec),
                self.embd(),
                self.per_layer_embd.as_ref(),
                prompt,
                n,
            )
        }
        #[cfg(target_os = "macos")]
        {
            let _ = (edit, prompt, n);
            Err(anyhow!("the Vulkan backend is not available on macOS"))
        }
    }
}
