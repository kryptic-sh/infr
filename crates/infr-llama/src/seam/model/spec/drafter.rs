//! [`SpecDrafter`] trait and [`ModelDrafter`] wrapping a standard draft [`SeamModel`] +
//! persistent session (CPU, Vulkan, or Metal) with adaptive `k` EMA.

use super::super::*;
use super::target::{ensure_rewindable, is_cancel_err};
use crate::sampling::{
    RequestCtx, RequestSampling, Sampler, abort_requested, sample_from_dist, truncated_dist,
};
use crate::seam::{TargetTapSpec, TargetTaps};

/// Default initial EMA for adaptive draft length: starts conservative so prose does not over-draft
/// on round 1 while code-shaped text ramps up quickly toward `k`.
const INITIAL_EMA: f64 = 2.0;

/// Candidate continuation tokens proposed by a [`SpecDrafter`] for one verify round.
#[derive(Clone, Debug, Default)]
pub struct DraftProposal {
    /// Proposed token ids (`0..=k`).
    pub tokens: Vec<u32>,
    /// Per-candidate truncated proposal distributions `q_i` for stochastic rejection sampling
    /// (`temp > 0 && top_k != 1`). Empty in greedy mode.
    pub probs: Vec<Vec<(u32, f32)>>,
}

/// Source of candidate continuation tokens for [`super::generate_spec_core`].
pub trait SpecDrafter {
    /// Target intermediate tensors this drafter requires during target prefill and verify
    /// forwards. Default: empty (zero overhead for standard draft models and n-gram lookup).
    fn tap_spec(&self) -> TargetTapSpec {
        TargetTapSpec::default()
    }

    /// Receive target intermediate taps captured during the initial prompt prefill.
    fn on_prefill(&mut self, prompt: &[u32], taps: &TargetTaps) -> Result<()> {
        let _ = (prompt, taps);
        Ok(())
    }

    /// Propose up to `k` continuation tokens after `committed`.
    ///
    /// When `sampler.temp <= 0.0 || sampler.top_k == 1` (greedy), `probs` may be left empty.
    /// Otherwise `probs` must match `tokens.len()`, each entry being the normalized truncated
    /// proposal distribution `q_i` from which `tokens[i]` was sampled.
    fn propose(
        &mut self,
        committed: &[u32],
        k: usize,
        sampler: Sampler,
        rng: &mut u64,
        req: Option<&RequestCtx>,
    ) -> Result<DraftProposal>;

    /// Notify the drafter of the verify round's outcome: `proposed` candidates were submitted,
    /// `accepted` leading candidates were ratified, and `committed` now includes those accepted
    /// tokens.
    fn on_accept(&mut self, proposed: usize, accepted: usize, committed: &[u32]) {
        let _ = (proposed, accepted, committed);
    }

    /// Receive target intermediate taps captured during a verify round after `accepted` leading
    /// candidates were ratified into `committed`.
    fn on_verify_taps(
        &mut self,
        proposed: usize,
        accepted: usize,
        committed: &[u32],
        taps: &TargetTaps,
    ) -> Result<()> {
        let _ = (proposed, accepted, committed, taps);
        Ok(())
    }

    /// Drop any persistent drafter state (KV cache, rolling index, adaptive EMA).
    fn reset(&mut self) {}
}

enum DraftSession<'a> {
    Cpu {
        session: &'a mut CpuSession,
        want_ctx: usize,
    },
    #[cfg(not(target_os = "macos"))]
    Vulkan(&'a mut DenseVulkanSession),
    #[cfg(target_os = "macos")]
    Metal(&'a mut DenseMetalSession),
}

/// Standard draft-model [`SpecDrafter`] backed by a [`SeamModel`] and a persistent CPU, Vulkan, or
/// Metal session, with adaptive draft length tracked via an exponential moving average of recent
/// acceptance.
pub struct ModelDrafter<'a> {
    draft: &'a SeamModel,
    session: DraftSession<'a>,
    slot: usize,
    ema: f64,
}

impl<'a> ModelDrafter<'a> {
    /// Construct a CPU-backed [`ModelDrafter`] sized for `prompt` plus up to `max_new` tokens.
    pub fn new_cpu(
        draft: &'a SeamModel,
        session: &'a mut CpuSession,
        prompt: &[u32],
        max_new: usize,
        tenant: Option<u32>,
    ) -> Result<Self> {
        ensure_rewindable(&draft.cfg, "draft")?;
        let ctx = crate::seam::one_shot_ctx(&draft.cfg, &draft.ecfg);
        if prompt.len() >= ctx {
            return Err(crate::ContextOverflow {
                prompt: prompt.len(),
                r#gen: max_new,
                max_ctx: ctx,
            }
            .into());
        }
        let budget = reply_budget(max_new, ctx, prompt.len());
        let need = reply_rows(prompt.len(), budget, ctx);
        let (slot, want_ctx) =
            draft.with_cpu(|res| session.prepare_slot(res, draft, prompt, tenant, need, ctx))?;
        Ok(Self {
            draft,
            session: DraftSession::Cpu { session, want_ctx },
            slot,
            ema: INITIAL_EMA,
        })
    }

    /// Construct a Vulkan-backed [`ModelDrafter`] over `session`.
    #[cfg(not(target_os = "macos"))]
    pub fn new_vulkan(
        draft: &'a SeamModel,
        session: &'a mut DenseVulkanSession,
        prompt: &[u32],
        tenant: Option<u32>,
    ) -> Result<Self> {
        ensure_rewindable(&draft.cfg, "draft")?;
        let slot = session
            .pool
            .pick(&session.be, &draft.cfg, &session.cfg, prompt, tenant)?;
        Ok(Self {
            draft,
            session: DraftSession::Vulkan(session),
            slot,
            ema: INITIAL_EMA,
        })
    }

    /// Construct a Metal-backed [`ModelDrafter`] over `session` (macOS only).
    #[cfg(target_os = "macos")]
    pub fn new_metal(
        draft: &'a SeamModel,
        session: &'a mut DenseMetalSession,
        prompt: &[u32],
        tenant: Option<u32>,
    ) -> Result<Self> {
        ensure_rewindable(&draft.cfg, "draft")?;
        let slot = session
            .pool
            .pick(&session.be, &draft.cfg, &session.cfg, prompt, tenant)?;
        Ok(Self {
            draft,
            session: DraftSession::Metal(session),
            slot,
            ema: INITIAL_EMA,
        })
    }

    /// Current adaptive draft-length EMA.
    pub fn ema(&self) -> f64 {
        self.ema
    }

    /// Adaptive draft length for the next round, clamped to `[1, max_k]` (or `0` if `max_k == 0`).
    pub fn next_k(&self, max_k: usize) -> usize {
        if max_k == 0 {
            0
        } else {
            (self.ema.round() as usize).clamp(1, max_k)
        }
    }

    fn max_ctx(&self) -> usize {
        match &self.session {
            DraftSession::Cpu { session, want_ctx } => session.pool.slots[self.slot]
                .as_ref()
                .map_or(*want_ctx, crate::seam::SeamKv::max_ctx),
            #[cfg(not(target_os = "macos"))]
            DraftSession::Vulkan(s) => s.max_ctx,
            #[cfg(target_os = "macos")]
            DraftSession::Metal(s) => s.max_ctx,
        }
    }

    fn propose_greedy(
        &mut self,
        committed: &[u32],
        budget: usize,
        req: Option<&RequestCtx>,
    ) -> Result<Vec<u32>> {
        let greedy_req = req.map_or_else(
            || {
                RequestCtx::new(RequestSampling {
                    temp: Some(0.0),
                    ..Default::default()
                })
            },
            RequestCtx::cancel_greedy,
        );
        let res = match &mut self.session {
            DraftSession::Cpu { session, want_ctx } => self.draft.with_cpu(|res| {
                crate::seam::generate_dense_cpu_session(
                    res,
                    &self.draft.gguf,
                    &self.draft.cfg,
                    &self.draft.ecfg,
                    self.draft.embd(),
                    self.draft.per_layer_embd.as_ref(),
                    committed,
                    budget,
                    None,
                    Some(&greedy_req),
                    |_| {},
                    &mut session.pool.slots[self.slot],
                    *want_ctx,
                )
            }),
            #[cfg(not(target_os = "macos"))]
            DraftSession::Vulkan(session) => {
                let max_ctx = session.max_ctx;
                let _scope = crate::seam::PlacementScope::enter(session.pins().clone());
                let out = crate::seam::generate_dense_vulkan_session(
                    &session.be,
                    &self.draft.gguf,
                    &self.draft.cfg,
                    &session.cfg,
                    self.draft.embd(),
                    self.draft.per_layer_embd.as_ref(),
                    committed,
                    budget,
                    |_| {},
                    &mut session.pool.slots[self.slot],
                    max_ctx,
                    None,
                    Some(&greedy_req),
                );
                session.refresh_max_ctx(self.slot);
                out
            }
            #[cfg(target_os = "macos")]
            DraftSession::Metal(session) => {
                let max_ctx = session.max_ctx;
                let out = crate::seam::generate_dense_metal_session(
                    &session.be,
                    &self.draft.gguf,
                    &self.draft.cfg,
                    &session.cfg,
                    self.draft.embd(),
                    self.draft.per_layer_embd.as_ref(),
                    committed,
                    budget,
                    |_| {},
                    &mut session.pool.slots[self.slot],
                    max_ctx,
                    None,
                    Some(&greedy_req),
                );
                session.refresh_max_ctx(self.slot);
                out
            }
        };
        match res {
            Ok((cand, _)) => Ok(cand),
            Err(e) if is_cancel_err(&e, req) => Ok(Vec::new()),
            Err(e) => Err(e),
        }
    }

    fn step_logits(
        &mut self,
        prefix: &[u32],
        req: Option<&RequestCtx>,
    ) -> Result<Option<Vec<f32>>> {
        let cancel_req = req.map(RequestCtx::cancel_only);
        let res = match &mut self.session {
            DraftSession::Cpu { session, want_ctx } => self.draft.with_cpu(|res| {
                crate::seam::prefill_logits_cpu_session(
                    res,
                    &self.draft.gguf,
                    &self.draft.cfg,
                    &self.draft.ecfg,
                    self.draft.embd(),
                    self.draft.per_layer_embd.as_ref(),
                    prefix,
                    &mut session.pool.slots[self.slot],
                    *want_ctx,
                    cancel_req.as_ref(),
                )
            }),
            #[cfg(not(target_os = "macos"))]
            DraftSession::Vulkan(session) => {
                let max_ctx = session.max_ctx;
                let _scope = crate::seam::PlacementScope::enter(session.pins().clone());
                let out = crate::seam::prefill_logits_vulkan_session(
                    &session.be,
                    &self.draft.gguf,
                    &self.draft.cfg,
                    &session.cfg,
                    self.draft.embd(),
                    self.draft.per_layer_embd.as_ref(),
                    prefix,
                    &mut session.pool.slots[self.slot],
                    max_ctx,
                    cancel_req.as_ref(),
                );
                session.refresh_max_ctx(self.slot);
                out
            }
            #[cfg(target_os = "macos")]
            DraftSession::Metal(session) => {
                let max_ctx = session.max_ctx;
                let out = crate::seam::prefill_logits_metal_session(
                    &session.be,
                    &self.draft.gguf,
                    &self.draft.cfg,
                    &session.cfg,
                    self.draft.embd(),
                    self.draft.per_layer_embd.as_ref(),
                    prefix,
                    &mut session.pool.slots[self.slot],
                    max_ctx,
                    cancel_req.as_ref(),
                );
                session.refresh_max_ctx(self.slot);
                out
            }
        };
        match res {
            Ok((logits, _)) if !logits.is_empty() && !abort_requested(req) => Ok(Some(logits)),
            Ok(_) => Ok(None),
            Err(e) if is_cancel_err(&e, req) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn propose_stochastic(
        &mut self,
        committed: &[u32],
        budget: usize,
        sampler: Sampler,
        rng: &mut u64,
        req: Option<&RequestCtx>,
    ) -> Result<DraftProposal> {
        let mut prefix = committed.to_vec();
        let mut tokens = Vec::with_capacity(budget);
        let mut probs = Vec::with_capacity(budget);
        let ignore_eos = self.draft.ecfg.sampling.ignore_eos;
        for _ in 0..budget {
            if abort_requested(req) || prefix.len() + 1 > self.max_ctx() {
                break;
            }
            let Some(logits) = self.step_logits(&prefix, req)? else {
                break;
            };
            let q = truncated_dist(&logits, sampler);
            let tok = sample_from_dist(&q, rng);
            tokens.push(tok);
            probs.push(q);
            prefix.push(tok);
            if !ignore_eos && self.draft.cfg.is_eos(tok) {
                break;
            }
        }
        Ok(DraftProposal { tokens, probs })
    }
}

impl SpecDrafter for ModelDrafter<'_> {
    fn propose(
        &mut self,
        committed: &[u32],
        k: usize,
        sampler: Sampler,
        rng: &mut u64,
        req: Option<&RequestCtx>,
    ) -> Result<DraftProposal> {
        if k == 0 || abort_requested(req) {
            return Ok(DraftProposal::default());
        }
        let k_now = self.next_k(k);
        let room = self.max_ctx().saturating_sub(committed.len() + 1);
        let budget = k_now.min(room);
        if budget == 0 {
            return Ok(DraftProposal::default());
        }
        let greedy = sampler.temp <= 0.0 || sampler.top_k == 1;
        if greedy {
            let tokens = self.propose_greedy(committed, budget, req)?;
            Ok(DraftProposal {
                tokens,
                probs: Vec::new(),
            })
        } else {
            self.propose_stochastic(committed, budget, sampler, rng, req)
        }
    }

    fn on_accept(&mut self, proposed: usize, accepted: usize, _committed: &[u32]) {
        if proposed > 0 {
            self.ema = 0.7 * self.ema + 0.3 * (accepted as f64 + 1.0);
        }
    }

    fn reset(&mut self) {
        self.ema = INITIAL_EMA;
        match &mut self.session {
            DraftSession::Cpu { session, .. } => {
                if let Some(kv) = session.pool.slots[self.slot].as_mut() {
                    kv.reset();
                }
            }
            #[cfg(not(target_os = "macos"))]
            DraftSession::Vulkan(s) => {
                if let Some(kv) = s.pool.slots[self.slot].as_mut() {
                    kv.reset();
                }
            }
            #[cfg(target_os = "macos")]
            DraftSession::Metal(s) => {
                if let Some(kv) = s.pool.slots[self.slot].as_mut() {
                    kv.reset();
                }
            }
        }
    }
}
