//! [`SeamModel`] on the Vulkan backend: the persistent session, generation and bench.

use super::reply::ReplyStream;
use super::*;
use crate::seam::bench_depth::BenchDepth;

/// Open a Vulkan backend on physical device `dev`: `Some(idx)` pins `VulkanN`
/// ([`infr_vulkan::VulkanBackend::new_on_with`], bypassing `device.dev`/the discrete-default rule
/// for the multi-device path), `None` is the historical default
/// ([`infr_vulkan::VulkanBackend::new_with`]). The single funnel every seam-session constructor
/// uses so the pinned and default paths stay in lockstep.
///
/// `cfg` is the MODEL's `Arc<Config>`: the backend reads its construction-time knobs —
/// device pick, capability masking, VRAM guard, pager diagnostics — off it instead of the
/// environment.
pub(super) fn open_backend(
    dev: Option<usize>,
    cfg: std::sync::Arc<crate::EngineConfig>,
) -> Result<infr_vulkan::VulkanBackend> {
    match dev {
        Some(idx) => infr_vulkan::VulkanBackend::new_on_with(idx, cfg)
            .map_err(|e| anyhow!("vulkan init (Vulkan{idx}): {e}")),
        None => infr_vulkan::VulkanBackend::new_with(cfg).map_err(|e| anyhow!("vulkan init: {e}")),
    }
}

/// The Vulkan session's `DenseSession::ext` state: that session's OWN placement pins (see
/// `crate::seam::PlacementPins`) — per-session so a multi-model process never leaks one model's
/// pinned chunk into another. Opaque: the pins stay crate-private, this wrapper
/// only exists so the public [`DenseVulkanSession`] alias can name a public type.
pub struct VulkanSessionPins(pub(super) std::sync::Arc<crate::seam::PlacementPins>);

/// A persistent Vulkan seam session (see [`SeamModel::vulkan_session`]): owns the backend and the
/// conversation `SlotPool`, plus this session's [`VulkanSessionPins`] — entered as the current
/// `crate::seam::PlacementScope` around the default-ctx clamp (at construction) and every
/// generation.
pub type DenseVulkanSession = DenseSession<infr_vulkan::VulkanBackend, VulkanSessionPins>;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl DenseVulkanSession {
    /// This session's placement pins — the `ext` state the Vulkan pairing carries (see
    /// [`VulkanSessionPins`]); entered as a placement scope around every generation.
    pub(crate) fn pins(&self) -> &std::sync::Arc<crate::seam::PlacementPins> {
        &self.ext.0
    }

    /// The name of the physical device this session's backend bound (e.g. the discrete GPU or the
    /// iGPU). Multi-device introspection: two sessions pinned to different indices report different
    /// names — the proof that a model-level device pool actually placed each session on its own
    /// GPU.
    pub fn device_name(&self) -> String {
        self.be.capabilities().name
    }

    /// Live VRAM snapshot for THIS session's device (see [`infr_vulkan::VramInfo`]). Used to
    /// confirm where a session's weights + KV actually landed: snapshot `available` before/after
    /// the first generation and the drop is this device's allocation (on the iGPU that is system
    /// RAM — its heaps are unified). The discrete/iGPU split is visible because each session owns
    /// its OWN backend/device, so the snapshot is per-device, never a global sum.
    pub fn vram(&self) -> infr_vulkan::VramInfo {
        self.be.vram()
    }

    /// How many record-once decode recordings this session's backend has made
    /// ([`infr_vulkan::VulkanBackend::decode_recordings`]): the way to see from outside whether a
    /// generation's decode was recorded once and replayed, or recorded per token.
    pub fn decode_recordings(&self) -> u64 {
        self.be.decode_recordings()
    }

    /// Test hook: move the dense streaming cache's placement epoch before the `n`th decode replay
    /// from now ([`infr_vulkan::VulkanBackend::force_dense_epoch_move_after`]), so that replay
    /// records again with nothing re-placed.
    pub fn force_dense_epoch_move_after(&self, n: u64) {
        self.be.force_dense_epoch_move_after(n);
    }

    /// The segments this session's forwards submitted before their recording ended, by cause
    /// ([`infr_vulkan::VulkanBackend::segment_cuts`]) — among them the router-id readbacks of
    /// paged MoE layers that were not wholly resident.
    pub fn segment_cuts(&self) -> infr_vulkan::SegmentCuts {
        self.be.segment_cuts()
    }

    /// The paged-MoE expert cache's counters and fills
    /// ([`infr_vulkan::VulkanBackend::moe_pager_totals`]); `None` when no layer is paged.
    pub fn moe_pager_totals(&self) -> Option<(infr_core::pager::PagerStats, u64)> {
        self.be.moe_pager_totals()
    }

    /// How many expert layers this session still serves through the pager — the live `N` of the
    /// bench's `experts paged N/M`. A safe point promotes a layer out of it, so it
    /// shrinks across generate calls when the device frees room.
    pub fn paged_expert_layers(&self) -> usize {
        self.be.paged_moe_layers().len()
    }

    /// The dense layer-streaming cache's counters
    /// ([`infr_vulkan::VulkanBackend::dense_pager_totals`]); `None` when nothing streams.
    pub fn dense_pager_totals(&self) -> Option<infr_vulkan::pager::DenseTotals> {
        self.be.dense_pager_totals()
    }

    /// Static (not replayed) executes this session's backend made
    /// ([`infr_vulkan::VulkanBackend::static_executes`]) — how a test counts a prefill's spans.
    pub fn static_executes(&self) -> u64 {
        self.be.static_executes()
    }

    /// Arena barriers this session's backend recorded around staging copies
    /// ([`infr_vulkan::VulkanBackend::arena_barriers`]).
    pub fn arena_barriers(&self) -> u64 {
        self.be.arena_barriers()
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SeamModel {
    /// Open a persistent Vulkan seam session: weights uploaded ONCE, the KV cache sized to
    /// `max_ctx`, and the materialized-token cache that makes every later
    /// [`generate_vulkan_session`](Self::generate_vulkan_session) call prefill only the suffix
    /// that differs from the previous turn (KV reuse on the agnostic seam).
    pub fn vulkan_session(&self, max_ctx: usize) -> Result<DenseVulkanSession> {
        self.vulkan_session_on(None, max_ctx)
    }

    /// [`vulkan_session`](Self::vulkan_session) pinned to physical device `dev`
    /// (`Some(idx)` = `VulkanN`, bypassing `INFR_DEV`/the discrete-default rule; `None` = the
    /// default device, byte-identical to `vulkan_session`). The multi-device foundation: two
    /// sessions built on different indices hold two live backends, each owning its own weights + KV
    /// on its own GPU — data-parallel hosting at the session level.
    pub fn vulkan_session_on(
        &self,
        dev: Option<usize>,
        max_ctx: usize,
    ) -> Result<DenseVulkanSession> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "vulkan")?;
        let max_ctx = self.session_ctx(max_ctx);
        let vk = open_backend(dev, self.ecfg.clone())?;
        // The fit may pin this session's prefill chunk, so it runs under THIS session's
        // placement scope, as in `vulkan_session_default_on`.
        let pins = std::sync::Arc::new(
            crate::seam::PlacementPins::for_model(
                &vk.capabilities(),
                &self.cfg,
                crate::seam::moe_experts_run_int8(&vk),
            )
            .with_decode_logits_of(&vk)
            .with_act_arena(vk.act_arena())
            .with_score_tile(vk.attn_score_tile()),
        );
        let scope = crate::seam::PlacementScope::enter(pins.clone());
        let rung = self.fit_explicit_ctx(&vk, max_ctx, 1);
        let refused = self.refuse_explicit_ctx(&vk, max_ctx, 1, rung);
        drop(scope);
        refused?;
        Ok(DenseVulkanSession {
            be: vk,
            pool: SlotPool::new(),
            max_ctx,
            cfg: self.ecfg.clone(),
            ext: VulkanSessionPins(pins),
        })
    }

    /// [`vulkan_session`](Self::vulkan_session) with the DEFAULT context window: the model's
    /// trained context (`n_ctx_train`) clamped so weights + KV cache + activation headroom fit
    /// the VRAM budget — a long-context model's trained window (128k+) would otherwise allocate
    /// a KV cache that blows VRAM at startup or on the first request. Explicit contexts
    /// (INFR_CTX → `vulkan_session(ctx)`) are NEVER clamped: under `kv.overflow` one the
    /// session's cache format does not hold (`fit_explicit_ctx`) keeps its window with the part of
    /// the cache that does not fit spilled to system RAM, and otherwise one whose KV cache cannot
    /// fit at all is refused before it is allocated (`refuse_unallocatable_kv`). The KV format is
    /// never lowered to make a window fit: a q8_0 cache is the user's own choice.
    pub fn vulkan_session_default(&self) -> Result<DenseVulkanSession> {
        self.vulkan_session_default_on(None)
    }

    /// [`vulkan_session_default`](Self::vulkan_session_default) pinned to physical device `dev`
    /// (`Some(idx)` = `VulkanN`; `None` = the default device, byte-identical). Each device's own
    /// VRAM budget clamps its own default context — a session on the weak iGPU gets a window sized
    /// to the iGPU's memory, independent of the discrete card's.
    pub fn vulkan_session_default_on(&self, dev: Option<usize>) -> Result<DenseVulkanSession> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "vulkan")?;
        let vk = open_backend(dev, self.ecfg.clone())?;
        // The clamp may pin this session's prefill chunk — do it under THIS session's placement
        // scope so the decision lands on its own pins, not a process-global cell.
        let pins = std::sync::Arc::new(
            crate::seam::PlacementPins::for_model(
                &vk.capabilities(),
                &self.cfg,
                crate::seam::moe_experts_run_int8(&vk),
            )
            .with_decode_logits_of(&vk)
            .with_act_arena(vk.act_arena())
            .with_score_tile(vk.attn_score_tile()),
        );
        let scope = crate::seam::PlacementScope::enter(pins.clone());
        let max_ctx = self.clamp_default_ctx(&vk, self.session_ctx(self.cfg.n_ctx_train));
        drop(scope);
        let max_ctx = max_ctx?;
        Ok(DenseVulkanSession {
            be: vk,
            pool: SlotPool::new(),
            max_ctx,
            cfg: self.ecfg.clone(),
            ext: VulkanSessionPins(pins),
        })
    }

    /// [`vulkan_session`](Self::vulkan_session) sized as a FRACTION of the device's free-VRAM KV
    /// capacity (`INFR_CTX=50%` → half the tokens that would fit after weights + headroom —
    /// device-appropriate %-base: this KV cache lives in VRAM). Uses the same fit math as
    /// [`vulkan_session_default`](Self::vulkan_session_default)'s clamp, scaled by `frac`; unlike
    /// an explicit token count the result is inherently within budget, and the alloc-time guard
    /// stays the backstop.
    pub fn vulkan_session_frac(&self, frac: f64) -> Result<DenseVulkanSession> {
        self.vulkan_session_frac_on(None, frac)
    }

    /// [`vulkan_session_frac`](Self::vulkan_session_frac) pinned to physical device `dev`
    /// (`Some(idx)` = `VulkanN`; `None` = the default device, byte-identical). The fraction is of
    /// the pinned device's own free-VRAM KV capacity.
    pub fn vulkan_session_frac_on(
        &self,
        dev: Option<usize>,
        frac: f64,
    ) -> Result<DenseVulkanSession> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "vulkan")?;
        let vk = open_backend(dev, self.ecfg.clone())?;
        let pins = std::sync::Arc::new(
            crate::seam::PlacementPins::for_model(
                &vk.capabilities(),
                &self.cfg,
                crate::seam::moe_experts_run_int8(&vk),
            )
            .with_decode_logits_of(&vk)
            .with_act_arena(vk.act_arena())
            .with_score_tile(vk.attn_score_tile()),
        );
        let scope = crate::seam::PlacementScope::enter(pins.clone());
        // A pure recurrent-state arch has no per-token KV to size a fraction of — fall back to
        // the trained context (same shape as the default path's `kv_per_tok == 0` escape).
        let fit = self.kv_fit_ctx(&vk).unwrap_or(self.cfg.n_ctx_train);
        drop(scope);
        let max_ctx = self.session_ctx(((fit as f64 * frac) as usize).max(1024));
        Ok(DenseVulkanSession {
            be: vk,
            pool: SlotPool::new(),
            max_ctx,
            cfg: self.ecfg.clone(),
            ext: VulkanSessionPins(pins),
        })
    }

    /// Greedy generation on the Vulkan seam through a persistent session (see
    /// [`vulkan_session`](Self::vulkan_session)). `stats.n_prompt` reports the tokens actually
    /// PREFILLED (the un-cached suffix) — the TTFT-honest count.
    pub fn generate_vulkan_session(
        &self,
        session: &mut DenseVulkanSession,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        self.generate_vulkan_session_constrained(session, prompt, max_new, None, req, on_piece)
    }

    /// Token-id twin of [`generate_vulkan_session`](Self::generate_vulkan_session): the same
    /// persistent-session call (warm prefix reuse, per-session placement scope, the post-cold-init
    /// context refresh), returning the raw ids a caller must compare token for token — the
    /// safe-point promotion check compares a session before and after a layer is promoted, and both
    /// with the all-resident run.
    pub fn generate_vulkan_session_ids(
        &self,
        session: &mut DenseVulkanSession,
        prompt_tokens: &[u32],
        max_new: usize,
        on_id: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        let slot = session
            .pool
            .pick(&session.be, &self.cfg, &session.cfg, prompt_tokens, None)?;
        let max_ctx = session.max_ctx;
        let budget = reply_budget(max_new, max_ctx, prompt_tokens.len());
        let _scope = crate::seam::PlacementScope::enter(session.pins().clone());
        let res = crate::seam::generate_dense_vulkan_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt_tokens,
            budget,
            on_id,
            &mut session.pool.slots[slot],
            max_ctx,
            None,
            None,
        );
        session.refresh_max_ctx(slot);
        let (generated, _stats) = res?;
        Ok(generated)
    }

    /// [`generate_vulkan_session`](Self::generate_vulkan_session) with an optional llguidance
    /// grammar constraint (serve's forced tool_choice) applied to the decode.
    pub fn generate_vulkan_session_constrained(
        &self,
        session: &mut DenseVulkanSession,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        self.generate_vulkan_session_tokens(
            session,
            &prompt_tokens,
            max_new,
            constraint,
            req,
            on_piece,
        )
    }

    /// Token-id twin of [`generate_vulkan_session_constrained`](Self::generate_vulkan_session_constrained),
    /// streaming decoded text through `on_piece`.
    pub fn generate_vulkan_session_tokens(
        &self,
        session: &mut DenseVulkanSession,
        prompt_tokens: &[u32],
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let mut reply = ReplyStream::new(&self.tokenizer, req, on_piece);
        let slot = session.pool.pick(
            &session.be,
            &self.cfg,
            &session.cfg,
            prompt_tokens,
            req.and_then(|r| r.tenant()),
        )?;
        let max_ctx = session.max_ctx;
        let budget = reply_budget(max_new, max_ctx, prompt_tokens.len());
        // Resolve `ubatch_rows` against THIS session's pins (warm calls must agree
        // with the buffers placement sized) — never a process-global cell shared across models.
        let _scope = crate::seam::PlacementScope::enter(session.pins().clone());
        let res = crate::seam::generate_dense_vulkan_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt_tokens,
            budget,
            |id| reply.push(id),
            &mut session.pool.slots[slot],
            max_ctx,
            constraint,
            req,
        );
        // The cold init may have re-clamped the window against the memory the device reported free
        // once the weights were resident (`crate::seam::reclamp_ctx_to_live_room`), so the slot's
        // KV cache — not this field's opening value — is the authority. Refresh it unconditionally
        // (even on error, since cold init populates the slot before the prompt-fit check), or every
        // later turn would cap `max_new` against a window that was never allocated.
        session.refresh_max_ctx(slot);
        let (_generated, mut stats) = res?;
        reply.finish();
        let effective_budget = reply_budget(max_new, session.max_ctx, prompt_tokens.len());
        stats.ctx_full = crate::ran_out_of_context(max_new, effective_budget, &stats);
        Ok(stats)
    }

    /// Sequence embedding through a persistent Vulkan session; returns `(vector, n_cached)`.
    pub fn embed_vulkan_session_ids(
        &self,
        session: &mut DenseVulkanSession,
        tokens: &[u32],
        req: Option<&crate::sampling::RequestCtx>,
    ) -> Result<(Vec<f32>, usize)> {
        let slot = session.pool.pick(
            &session.be,
            &self.cfg,
            &session.cfg,
            tokens,
            req.and_then(|r| r.tenant()),
        )?;
        let max_ctx = session.max_ctx;
        let _scope = crate::seam::PlacementScope::enter(session.pins().clone());
        let res = crate::seam::embed_dense_vulkan_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
            &mut session.pool.slots[slot],
            max_ctx,
            req,
        );
        session.refresh_max_ctx(slot);
        res
    }

    /// Run one non-causal text diffusion forward over `tokens` on a persistent Vulkan session
    /// ([`DenseVulkanSession`]), keeping weights and session buffers warm across diffusion steps.
    pub fn text_diffusion_step_logits_vulkan(
        &self,
        session: &mut DenseVulkanSession,
        tokens: &[u32],
        req: Option<&crate::sampling::RequestCtx>,
    ) -> Result<Vec<f32>> {
        let slot = session.pool.pick(
            &session.be,
            &self.cfg,
            &session.cfg,
            tokens,
            req.and_then(|r| r.tenant()),
        )?;
        let max_ctx = session.max_ctx;
        let _scope = crate::seam::PlacementScope::enter(session.pins().clone());
        let res = crate::seam::text_diffusion_logits_vulkan_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
            &mut session.pool.slots[slot],
            max_ctx,
            req,
        );
        session.refresh_max_ctx(slot);
        res
    }

    /// Run the dense decode through the agnostic compute seam on the **Vulkan** backend — the GPU
    /// twin of [`generate_cpu`](Self::generate_cpu). Each native-dtype GGUF weight is padded +
    /// uploaded to VRAM (the CPU path maps it zero-copy instead); the per-token
    /// [`infr_core::graph::Graph`] is compiled + executed by `VulkanBackend`; greedy tokens are
    /// detokenized. Same graph, two backends — this is the end-to-end dense CPU↔GPU parity path.
    pub fn generate_dense_vulkan(&self, prompt: &str, max_new: usize) -> Result<String> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "vulkan")?;
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let vk = infr_vulkan::VulkanBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("vulkan init: {e}"))?;
        let (generated, _stats) = crate::seam::generate_dense_vulkan(
            &vk,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            max_new,
            |_| {},
        )?;
        self.tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("decode: {e}"))
    }

    /// Token-level Vulkan greedy generation: prefill the given prompt token ids and stream each
    /// GENERATED token id through `on_id` (BOS/template handling is entirely the caller's — nothing
    /// is prepended). Returns the generated ids. The id-exact, Vulkan-backed counterpart to
    /// [`Self::generate_cpu_ids`] — used for token-identity checks (CPU oracle, paged-vs-resident
    /// MoE) that need raw ids rather than detokenized text. A fresh [`infr_vulkan::VulkanBackend`]
    /// per call (like [`Self::generate_dense_vulkan`]) — every weight re-uploads, so the MoE
    /// placement decision (resident/host-visible/paged — see `generate_dense_vulkan_session`) is
    /// re-made fresh each call, which is exactly what a paged-vs-resident A/B needs.
    pub fn generate_vulkan_ids(
        &self,
        prompt_tokens: &[u32],
        max_new: usize,
        on_id: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "vulkan")?;
        let vk = infr_vulkan::VulkanBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("vulkan init: {e}"))?;
        let (generated, _stats) = crate::seam::generate_dense_vulkan(
            &vk,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt_tokens,
            max_new,
            on_id,
        )?;
        Ok(generated)
    }

    /// Token-level bench on the Vulkan seam, llama-bench-comparable: ONE weight upload (a
    /// persistent session) + an untimed pipeline warmup, then per rep — rewind the KV to `depth`
    /// (with `depth > 0`, filling it once before the warm rep and going back to it between reps: by
    /// truncation where [`Config::can_truncate_to_depth`] holds, else by restoring a copy of
    /// what a rep overwrites; DiffusionGemma, a paged or streamed model and a card without room
    /// for the copy reset and refill `depth` untimed per rep), and time ONE metric: `pg` = a
    /// whole (P prefill + G decode)
    /// turn, `n_gen > 0` = decode at depth, else prefill of `n_prompt` at depth. Every step, warm
    /// or timed, feeds what `workload` says. Returns the per-rep tokens/sec samples, the
    /// [`BenchPlacement`] the run actually used, and the resolved [`BenchDevice`], so the number
    /// can be attributed after the fact instead of being an unlabelled throughput figure.
    ///
    /// Each rep busy-waits `rep_pause` once its KV is at `depth`, so it starts after a time with
    /// no GPU work.
    #[expect(clippy::too_many_arguments, reason = "the shape of one bench")]
    pub fn bench_vulkan(
        &self,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
        rep_pause: std::time::Duration,
    ) -> Result<(Vec<f64>, BenchPlacement, BenchDevice)> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "vulkan")?;
        let vk = infr_vulkan::VulkanBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("vulkan init: {e}"))?;
        self.bench_vulkan_on(&vk, workload, n_prompt, n_gen, depth, pg, reps, rep_pause)
    }

    /// [`bench_vulkan`](Self::bench_vulkan) on the caller's backend, so a test can read what the
    /// run dispatched on it.
    #[expect(clippy::too_many_arguments, reason = "the shape of one bench")]
    fn bench_vulkan_on(
        &self,
        vk: &infr_vulkan::VulkanBackend,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
        rep_pause: std::time::Duration,
    ) -> Result<(Vec<f64>, BenchPlacement, BenchDevice)> {
        // One scope over every rep: they share one session, sized against these pins.
        let _scope = crate::seam::enter_model_scope(vk, &self.cfg);
        let (p_eff, g_eff) = pg.unwrap_or((n_prompt, n_gen));
        // +16: the untimed warmup runs an 8-prompt + 2-gen turn through the SAME session, so the
        // KV must fit it even when the measured shape is tiny (pp2 with +8 sized the cache to 10
        // and the warmup itself overflowed it).
        let want = self.bench_ctx(depth + p_eff.max(1) + g_eff + 16);
        // The depth warm's ids must be a prefix of the timed run's, so the session reuses the warm
        // KV and times only the suffix; every workload's prompts are prefixes of its longer ones.
        let vocab = self.cfg.vocab;
        let mut bench_depth = BenchDepth::new(&self.cfg, depth, pg);
        let mut state: Option<crate::seam::SeamKv> = None;
        let run = |prompt_len: usize,
                   gen_tokens: usize,
                   state: &mut Option<crate::seam::SeamKv>|
         -> Result<crate::GenStats> {
            let prompt = workload.prompt(prompt_len.max(1), vocab)?;
            let req = workload.decode_req(prompt.len(), gen_tokens, vocab);
            let (_, stats) = crate::seam::generate_dense_vulkan_session(
                vk,
                &self.gguf,
                &self.cfg,
                &self.ecfg,
                self.embd(),
                self.per_layer_embd.as_ref(),
                &prompt,
                gen_tokens,
                |_| {},
                state,
                want,
                None, // constraint
                // A sole sequence: env sampling, no gate; only the decode feed.
                req.as_ref(),
            )?;
            // A stop cuts a generation short, and its time over the tokens asked for is no rate.
            infr_core::shutdown::ensure_not_requested()?;
            Ok(stats)
        };
        // Untimed work must stay out of the INFR_PROF_OPS profile: the warmup turn's m7 batched
        // rows and the depth warm's huge prefill would otherwise dominate/pollute the per-shape
        // aggregate for the tiny timed shape (recorders read the suppression flag at construction,
        // so suppressing around a run() disables their timestamps entirely). Same pattern as
        // DenseSeamChat::warmup. Routes through `with_profiling_suppressed` — an AtomicBool flag,
        // NOT an `INFR_PROF_OPS` env mutation, so it never races the rayon-parallel forward inside
        // `run` (env is a process-wide table; `set_var` is `unsafe` under edition 2024).
        // `gpu_reset` additionally drops anything profiled before the timed reps (e.g. session-init
        // submits) from the exit aggregate.
        let unprofiled = |prompt_len: usize,
                          gen_tokens: usize,
                          state: &mut Option<crate::seam::SeamKv>|
         -> Result<crate::GenStats> {
            crate::with_profiling_suppressed(|| run(prompt_len, gen_tokens, state))
        };
        // ONE rep, exactly as measured: rewind the KV to `depth` (truncating or restoring the copy,
        // else resetting and refilling untimed), time the metric, return it as tokens/sec. A
        // closure so the discarded warm rep below and the measured reps run BYTE-IDENTICAL code —
        // a warm rep that differs from a timed one in any way is not a warmup, it is a second
        // measurement of something else.
        let one_rep = |bench_depth: &mut BenchDepth,
                       state: &mut Option<crate::seam::SeamKv>|
         -> Result<f64> {
            // `depth + 1`, for the SAME reason the timed prefill below adds one: at `gen == 0` the
            // decode loop breaks before feeding the frontier token, so a warm of `n` tokens
            // materializes only `n - 1` KV rows and records exactly those as resident (see
            // `resident_after_gen` — it deliberately stopped recording un-written rows, because
            // the next turn would otherwise attend a stale/zero row).
            //
            // Warming with a bare `depth` therefore left the cache one row SHORT, and the timed
            // run silently absorbed that row: `pp4 @ d4096` batch-prefilled positions
            // `depth-1 ..= depth+4` — five rows — while still dividing by `n_prompt = 4`. Shape
            // profiling shows it plainly (`mrow_streamed:m5:...` where it must be `m4`), and it
            // under-reported this shape by ~20% against the pre-`a8b1809` numbers even though
            // per-row throughput had IMPROVED. Feeding one extra token here leaves exactly `depth`
            // rows resident, so the timed window holds precisely the work it reports —
            // llama-bench's `-d` semantics.
            bench_depth.back_to_depth(
                &self.cfg,
                &mut &*vk,
                |vk| *vk,
                state,
                |_, state| unprofiled(depth + 1, 0, state).map(drop),
            )?;
            // Idle, after the KV is back at `depth`: what `rep_pause` asks of a rep's start.
            after_pause(rep_pause, || {
                if let Some((p, g)) = pg {
                    // coding-agent turn: prompt ingest + reply generation timed together.
                    let s = run(depth + p, g, state)?;
                    Ok((p + g) as f64 / (s.prompt_secs + s.decode_secs).max(1e-9))
                } else if n_gen > 0 {
                    // decode at depth: 1-token suffix feeds the loop, the timed part is the decode.
                    let s = run(depth + 1, n_gen, state)?;
                    Ok(n_gen as f64 / s.decode_secs.max(1e-9))
                } else {
                    // +1: the suffix's LAST token is the decode feed and is never processed at
                    // gen=0, and a suffix of <= 2 skips batched prefill entirely — so `depth + N`
                    // measured N-1 batched rows (and pp2 measured nothing, reporting the 1e-9
                    // floor). With +1, exactly N rows batch-prefill (positions depth..depth+N) and
                    // prompt_secs covers precisely them — llama-bench's -p N semantics.
                    let s = run(depth + n_prompt + 1, 0, state)?;
                    Ok(n_prompt as f64 / s.prompt_secs.max(1e-9))
                }
            })
        };
        // Untimed warmup: uploads the weights and compiles the pipelines a generic turn hits.
        unprofiled(8, 2, &mut state)?;
        // Untimed warm rep AT THE MEASURED SHAPE, discarded (docs/perf/benchmarking.md, "Run-to-run
        // spread and the bench warmup"). The (8, 2) turn above does NOT cover the shape being
        // timed — it prefills 7 rows and decodes 2 — so the first TIMED rep was paying that shape's
        // one-time costs (its pipeline variants, its first-touch scratch pools) inside the
        // measured window, and `avg_ts` averaged them in.
        //
        // Measured, Qwen3.6-35B-A3B UD-IQ3_S `pp4 @ d4096`, per-rep wall for the timed m=4 chunk
        // (`INFR_PROF_STAGES=1`) across six processes: rep 1 came in at 24.6 / 40.1 / 45.6 / 42.3
        // / 24.1 / 46.9 ms while reps 2-3 sat at 13.3-14.1 ms every single time. So rep 1 cost
        // 1.8-3.5x steady state, and the SPREAD of that one rep was the whole cell's variance:
        // avg_ts moved 220.1-251.2 t/s (14%) while the steady reps moved under 6%. The same
        // effect is 3% on `pp512` (155.5 vs 150.4 ms) because there the fixed cost is small next
        // to the work — which is exactly why the two prefill columns disagree about
        // reproducibility, and why the shortest metric is the worst offender.
        //
        // This is what `bench_vulkan`'s doc always claimed to do, and llama-bench does the same
        // (a discarded warmup iteration per shape). It removes a cold-start cost from the
        // average; it does not make any kernel faster.
        crate::with_profiling_suppressed(|| one_rep(&mut bench_depth, &mut state))?;
        // The second safe point: the paged placement is settled here, between the warm-up
        // and the timed reps. If the device freed room since the load, promote a layer now (one per
        // safe point, two readings confirmed) so a timed rep is not the first to pay for it.
        if let Some(kv) = state.as_mut() {
            crate::seam::promote_moe_expert_layer(vk, &mut kv.moe_promotion, None);
        }
        infr_prof_rt::gpu_reset();
        let mut samples = Vec::with_capacity(reps);
        for _ in 0..reps.max(1) {
            samples.push(one_rep(&mut bench_depth, &mut state)?);
        }
        // Read the placement AFTER the reps: the session's `SeamKv` holds the exact (K, V) dtypes
        // allocated (covering explicit `kv.type_*`), and the submit cap can only have moved during
        // the runs.
        // The live paged set is the ground truth for the expert placement: a layer leaves it when
        // a safe point promotes it, so a resumed paged run reports what it actually
        // still pages rather than "every expert layer pages".
        let experts_paged = vk.paged_moe_layers().len();
        let placement = BenchPlacement {
            rep_pause,
            ..self.build_bench_placement(state.as_ref(), vk.submit_cap_now(), experts_paged)
        };
        Ok((samples, placement, BenchDevice::vulkan(vk)))
    }

    /// Build a [`BenchPlacement`] from the live session's KV state (falling back to the resolved
    /// Vulkan KV ladder pair if no session was opened), the backend's submit cap, and its live
    /// paged MoE layer count. Factored out of [`bench_vulkan`](Self::bench_vulkan) so unit tests
    /// can exercise KV format attribution without a Vulkan device.
    pub(super) fn build_bench_placement(
        &self,
        state: Option<&crate::seam::SeamKv>,
        submit_cap: usize,
        experts_paged: usize,
    ) -> BenchPlacement {
        let (kv_k, kv_v) = state.map_or_else(|| self.kv_fit_fmts(), |s| (s.k_fmt, s.v_fmt));
        BenchPlacement {
            ubatch: crate::seam::ubatch_rows(&self.ecfg),
            ubatch_pinned: self.ecfg.device.ubatch_specified,
            kv_k,
            kv_v,
            submit_cap,
            experts_paged,
            expert_layers: crate::seam::moe_expert_layers(&self.gguf, &self.cfg),
            rep_pause: std::time::Duration::ZERO,
        }
    }
}

/// Run `timed` once `pause` has passed with no GPU work and the thread busy, as llama-bench's is
/// while it restores its cache.
fn after_pause<T>(pause: std::time::Duration, timed: impl FnOnce() -> T) -> T {
    let start = std::time::Instant::now();
    while start.elapsed() < pause {
        std::hint::spin_loop();
    }
    timed()
}

#[cfg(test)]
#[path = "vulkan_tests.rs"]
mod tests;
