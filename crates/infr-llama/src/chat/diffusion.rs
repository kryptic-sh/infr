//! [`DiffusionGemmaChat`]: the diffusion-gemma [`ChatModel`], over a persistent
//! [`DiffusionGemmaSession`] of the backend its constructor names.

use super::ChatModel;
use crate::seam::model::DiffusionGemmaSession;
use crate::{GenStats, SeamModel};
use anyhow::Result;
use infr_core::backend::Backend;

/// diffusion-gemma (block text-diffusion, see `docs/models/diffusion-gemma.md` and
/// `crate::diffusion`): the entropy-bound decode loop over a persistent session, Vulkan by default,
/// or the CPU/Metal reference backends under `INFR_DEV=cpu|metal` (the Metal session is macOS only;
/// the CLI refuses the Metal backend on other targets before it loads a model). The session is
/// opened lazily on the first turn (its KV cache is sized once the model's `n_ctx_train`/`INFR_CTX`
/// is known) and stays open across turns: multi-turn REPL re-sends the WHOLE running token stream
/// as the "prefix" each turn, and the session's own prefix-diff prefill (see
/// `DiffusionGemmaSession::prefill`'s doc) re-sends only the un-cached suffix, exactly like every
/// other seam session on this crate.
pub struct DiffusionGemmaChat<B> {
    model: SeamModel,
    /// Opens the backend's session at a KV size (the constructor picked the backend).
    open: fn(&SeamModel, usize) -> Result<DiffusionGemmaSession<B>>,
    sess: Option<DiffusionGemmaSession<B>>,
    /// The session's `ChatModel::vram_reader`, where its backend has one.
    #[cfg(not(target_os = "macos"))]
    reader: fn(&DiffusionGemmaSession<B>) -> Option<super::VramReader>,
    max_ctx: usize,
    owner: super::CacheOwner,
}

#[cfg(not(target_os = "macos"))]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl DiffusionGemmaChat<infr_vulkan::VulkanBackend> {
    /// Production Vulkan session.
    pub fn new(model: SeamModel) -> Self {
        Self {
            model,
            open: SeamModel::diffusion_gemma_vulkan_session,
            sess: None,
            reader: |sess| {
                let probe = sess.vram_probe();
                Some(std::sync::Arc::new(move || probe.read()))
            },
            max_ctx: 0,
            owner: Default::default(),
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl DiffusionGemmaChat<infr_cpu::CpuBackend> {
    /// Reference CPU session (`INFR_DEV=cpu`).
    pub fn new_cpu(model: SeamModel) -> Self {
        Self {
            model,
            open: |model, max_ctx| Ok(model.diffusion_gemma_cpu_session(max_ctx)),
            sess: None,
            #[cfg(not(target_os = "macos"))]
            reader: |_| None,
            max_ctx: 0,
            owner: Default::default(),
        }
    }
}

#[cfg(target_os = "macos")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl DiffusionGemmaChat<infr_metal::MetalBackend> {
    /// Reference Metal session (`INFR_DEV=metal`), macOS only.
    pub fn new_metal(model: SeamModel) -> Self {
        Self {
            model,
            open: SeamModel::diffusion_gemma_metal_session,
            sess: None,
            max_ctx: 0,
            owner: Default::default(),
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<B: Backend> DiffusionGemmaChat<B> {
    /// The turn plan for `prompt` tokens and a reply budget of `max_new` (see [`plan_turn`]):
    /// the session the turn needs and the budget the room left allows.
    fn plan(&self, prompt: usize, max_new: usize) -> Result<TurnPlan, crate::ContextOverflow> {
        let cfg = self.model.config();
        // `device.ctx` (INFR_CTX) shared size grammar; % resolves against the trained context (DG
        // sessions size against the canvas/prompt shape, not a VRAM-fit calc).
        let start = super::cfg_ctx(self.model.engine_cfg(), cfg.n_ctx_train)
            .unwrap_or_else(|| cfg.n_ctx_train.min(8192));
        plan_turn(prompt, max_new, cfg.canvas_length, start, cfg.n_ctx_train)
    }

    /// Open the session `plan` asks for, unless the open one already holds the turn — see the
    /// sizing comment at the call site in [`generate`](ChatModel::generate).
    fn ensure_sess(&mut self, plan: &TurnPlan) -> Result<()> {
        let model = &self.model;
        let open = self.open;
        ensure_session_slot(&mut self.sess, &mut self.max_ctx, plan, |max_ctx| {
            open(model, max_ctx)
        })
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<B: Backend> ChatModel for DiffusionGemmaChat<B> {
    fn render_model(&self) -> &SeamModel {
        &self.model
    }

    /// The block-diffusion decode has no grammar path.
    fn supports_constraint(&self) -> bool {
        false
    }

    /// The longest prompt one block still fits after: the trained context less one canvas and the
    /// session margin. A longer reply budget is trimmed to the room left, as the seam paths trim
    /// theirs.
    fn max_prompt_tokens(&self) -> Option<usize> {
        let cfg = self.model.config();
        Some(max_prompt(cfg.n_ctx_train, cfg.canvas_length))
    }

    fn device_name(&self) -> Option<String> {
        self.sess.as_ref().map(DiffusionGemmaSession::device_name)
    }

    fn ctx_len(&self) -> Option<usize> {
        (self.max_ctx > 0).then_some(self.max_ctx)
    }

    #[cfg(not(target_os = "macos"))]
    fn vram_reader(&self) -> Option<super::VramReader> {
        self.sess.as_ref().and_then(self.reader)
    }

    /// Drops the whole session — its cached prefix along with its buffers — because the DG
    /// sessions have no token-only reset. The next turn reopens it lazily (`ensure_sess`)
    /// and re-prefills from scratch, paying the session open again.
    fn reset_kv(&mut self) {
        self.sess = None;
        self.max_ctx = 0;
    }

    fn warmup(&mut self) -> Result<()> {
        // A tiny PREFILL-only forward compiles the lazily-built pipelines (GEMM/attention/batched
        // MoE — a cold DG prefill was measured at 26 t/s vs 1424 t/s warm, ~5s of one-time compile
        // otherwise billed to the first request). No denoise: the canvas plans build per (cc, p)
        // anyway, and their couple of extra pipelines (canvas attention, softmax) are cheap next
        // to the shared set warmed here. The throwaway tokens pollute the session's cached prefix
        // harmlessly — a real prompt prefix-diffs to 0 and re-prefills from scratch.
        crate::with_profiling_suppressed(|| -> Result<()> {
            let plan = self.plan(0, 0)?;
            self.ensure_sess(&plan)?;
            let enc: Vec<u32> = self
                .model
                .tokenizer()
                .encode("Hi", false)
                .map_err(|e| anyhow::anyhow!("encode: {e}"))?
                .into_iter()
                .map(tknz::TokenId::as_u32)
                .collect();
            self.sess
                .as_mut()
                .expect("ensure_sess opened it")
                .prefill(&self.model, &enc)
        })
    }

    /// Of `req`, the seed is used and the abort latch and cancel flag stop the decode between
    /// blocks and denoise steps. Its `temp`, `top_k` and `top_p` are ignored, a gap: the tokens
    /// come out of the block-diffusion denoise (`crate::diffusion::diffusion_generate`), which has
    /// its own sampler and never consults `Sampler::resolve`. The fields a client relies on to
    /// shape the reply (`logit_bias`, `min_p`, `logprobs` and an active penalty) are refused
    /// ([`crate::sampling::UnsupportedSampling`]): generating without them is not a reply the
    /// request asked for.
    fn generate(
        &mut self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        let prompt_tokens = self.model.encode(prompt)?;
        self.generate_impl(&prompt_tokens, max_new, req, on_piece, None)
    }

    fn generate_ids(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Option<Result<GenStats>> {
        Some(self.generate_impl(prompt_tokens, max_new, req, on_piece, None))
    }

    fn generate_with_step_hook(
        &mut self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
        on_step: Option<&mut dyn FnMut(crate::diffusion::StepView)>,
    ) -> Result<GenStats> {
        let prompt_tokens = self.model.encode(prompt)?;
        self.generate_impl(&prompt_tokens, max_new, req, on_piece, on_step)
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<B: Backend> DiffusionGemmaChat<B> {
    /// Shared body of [`ChatModel::generate`]/[`ChatModel::generate_ids`]/
    /// [`ChatModel::generate_with_step_hook`]. `on_step` is
    /// only read inside [`crate::diffusion::diffusion_generate`]'s step loop, so `None` (the plain
    /// `generate` path) has no side effect.
    ///
    /// Streams each block's COMMITTED text through `on_piece` as soon as that block finishes
    /// (`diffusion_generate`'s `on_block`), rather than detokenizing the whole reply at the end:
    /// this is what lets `INFR_DIFFUSION_VISUAL` print a finished block permanently while the next
    /// one is still denoising. The chunks concatenate to the same text as one detokenizing pass
    /// over `result.tokens`.
    fn generate_impl(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
        on_step: Option<&mut dyn FnMut(crate::diffusion::StepView)>,
    ) -> Result<GenStats> {
        // The denoise sampler reads no logit bias or penalties and has no min-p cut (see
        // `generate`).
        if let Some(r) = req {
            r.sampling().refuse_seam_only_fields("diffusion-gemma")?;
        }
        // One session serves every tenant: a request of another tenant than the last starts from
        // an empty cache, on the same weights and buffers.
        if self
            .owner
            .hand_to(req.and_then(crate::sampling::RequestCtx::tenant))
            && let Some(sess) = &mut self.sess
        {
            sess.reset_cache();
        }

        let cfg = self.model.config();
        let canvas_len = cfg.canvas_length;
        let vocab = cfg.vocab;
        let eos_ids = cfg.eos_ids.clone();
        let eb = crate::diffusion::EbConfig::from_config(cfg);
        // Seed determinism (see `crate::diffusion::diffusion_generate`'s doc): the reference
        // reseeds its RNG from a fixed value every block, so a fixed seed makes a turn
        // reproducible. [`resolve_seed`] has the precedence.
        let seed: u64 = resolve_seed(
            req.and_then(|r| r.sampling().seed),
            self.model.engine_cfg().sampling.seed,
        );

        // Size the session to THIS turn's [prompt | every block's canvas] plus REPL headroom —
        // NOT n_ctx_train: DG's per-token KV is heavy (hd 256/512 across 30 layers ≈ 225 KB/tok)
        // and this model trains at 262144 ctx, so the n_ctx_train default every AR chat uses
        // would ask the backend for a ~59 GB KV cache (observed: radv device-lost at submit).
        // Default headroom is min(n_ctx_train, 8192) ≈ 1.8 GB — the same clamp the spec-decode
        // pair uses. A later REPL turn that outgrows the session reopens it bigger (the KV is
        // rebuilt by a from-scratch prefill; correct, just slower for that one turn).
        // A budget the context cannot hold is trimmed to the blocks that fit, as `reply_budget`
        // trims the seam paths'; only a prompt that leaves no room for one block is refused.
        let plan = self.plan(prompt_tokens.len(), max_new)?;
        self.ensure_sess(&plan)?;

        // Stream each block's committed tokens through the shared incremental UTF-8-safe detok —
        // the same helper every other backend's per-token decode loop uses (`crate::stream_reply`)
        // — as soon as `diffusion_generate`'s `on_block` hands them over, so a block's text
        // appears as soon as it's decided rather than only after the whole turn finishes. `printed`
        // persists across every block (not reset per block), as it would across every token of a
        // single flat loop: a multi-byte char split across a block boundary is held back exactly
        // like one split across two tokens of the same block.
        let tokenizer = self.model.tokenizer();
        let mut printed = crate::StreamOffsets::default();
        let mut on_block = |committed: &[u32]| {
            // The whole block's ids are in hand, so they go through the shared incremental
            // UTF-8-safe detok at once: the same bytes as one id at a time, in one piece.
            crate::stream_block(tokenizer, &mut printed, committed, req, &mut |p: &str| {
                on_piece(p)
            });
        };

        // Poll both process shutdown (Ctrl-C / SIGTERM) and any per-request abort latch (stop
        // sequence hit, client disconnect, request deadline) — checked at every block and denoise
        // step boundary in `diffusion_generate`.
        let stop = || crate::sampling::abort_requested(req);

        let result = crate::diffusion::diffusion_generate(
            self.sess.as_mut().expect("ensure_sess opened it"),
            &self.model,
            prompt_tokens,
            canvas_len,
            vocab,
            &eos_ids,
            &eb,
            plan.max_new,
            seed,
            self.max_ctx,
            on_step,
            Some(&mut on_block),
            Some(&stop),
        )?;

        crate::finish_stream(&mut printed, crate::tail_flush(req), &mut |p: &str| {
            on_piece(p)
        });

        let mut stats = result.stats;
        // A reply that used the whole of a budget the context trimmed (without ending naturally)
        // ran out of context, which serve reports as `length` (the seam paths say the same through
        // `ctx_full`).
        stats.ctx_full |= plan.trimmed && stats.n_gen >= plan.max_new && !stats.natural_stop;
        Ok(stats)
    }
}

/// Populate or grow `(slot, max_ctx)` to hold `plan.needed`, updating `max_ctx` ONLY after `open`
/// succeeds so a failed allocation never leaves `max_ctx` pointing past the open session (or non-zero
/// with `slot == None`).
fn ensure_session_slot<S>(
    slot: &mut Option<S>,
    max_ctx: &mut usize,
    plan: &TurnPlan,
    open: impl FnOnce(usize) -> Result<S>,
) -> Result<()> {
    if slot.is_some() && plan.needed <= *max_ctx {
        return Ok(());
    }
    let next_ctx = plan.session;
    let sess = open(next_ctx)?;
    *slot = Some(sess);
    *max_ctx = next_ctx;
    Ok(())
}

/// KV rows a session keeps past a turn's prompt and canvases, so a REPL's next turn usually fits
/// without reopening it.
const SESSION_MARGIN: usize = 64;

/// The longest prompt a turn can have in a trained context of `n_ctx_train`: one block's
/// `canvas` and [`SESSION_MARGIN`] must still fit after it.
fn max_prompt(n_ctx_train: usize, canvas: usize) -> usize {
    n_ctx_train.saturating_sub(canvas.max(1) + SESSION_MARGIN)
}

/// What one turn may use: see [`plan_turn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TurnPlan {
    /// KV rows the turn needs: the prompt, its blocks' canvases and [`SESSION_MARGIN`].
    needed: usize,
    /// The size to open a session at when the open one does not hold `needed`.
    session: usize,
    /// The reply budget after trimming.
    max_new: usize,
    /// Whether the budget was trimmed to the room left.
    trimmed: bool,
}

/// Plan a turn of `prompt` tokens with a reply budget of `max_new`, never past the trained
/// context `n_ctx_train`.
///
/// The budget is trimmed to the whole blocks of `canvas` tokens the context still holds after the
/// prompt — the seam paths' `reply_budget`, in blocks — so the prompt bound serve checks before
/// queueing ([`max_prompt`]) is the only way a turn is refused, and it is refused as the typed
/// overflow serve answers `400 context_length_exceeded`, quoting that same bound. The session
/// opens at `start` (`device.ctx`, else the default headroom), or larger when the turn needs it.
///
/// The cap is what stops an over-long prompt from opening an arbitrarily large session: DG's
/// per-token KV is heavy, and a session sized to whatever arrived could ask the backend for
/// gigabytes it does not have. There is no VRAM fit here: these sessions size against the canvas
/// and prompt shape, and the backend's allocation guard is the backstop below the cap.
fn plan_turn(
    prompt: usize,
    max_new: usize,
    canvas: usize,
    start: usize,
    n_ctx_train: usize,
) -> Result<TurnPlan, crate::ContextOverflow> {
    let canvas = canvas.max(1);
    let min_ctx = canvas.saturating_add(SESSION_MARGIN);
    if n_ctx_train < min_ctx {
        // Not even one canvas block plus the session margin fits in `n_ctx_train`; refuse cleanly
        // rather than underflowing `n_ctx_train - SESSION_MARGIN` or planning zero blocks.
        return Err(crate::ContextOverflow {
            prompt,
            r#gen: 0,
            max_ctx: 0,
        });
    }
    let longest = max_prompt(n_ctx_train, canvas);
    if prompt > longest {
        // `max_ctx` is one past the longest prompt: the overflow message quotes `max_ctx - 1`,
        // the row the seam paths keep for the first reply token, which here is that bound.
        return Err(crate::ContextOverflow {
            prompt,
            r#gen: 0,
            max_ctx: longest + 1,
        });
    }
    let wanted = max_new.div_ceil(canvas).max(1);
    let fit = (n_ctx_train - prompt - SESSION_MARGIN) / canvas;
    let blocks = wanted.min(fit);
    let needed = prompt + blocks * canvas + SESSION_MARGIN;
    Ok(TurnPlan {
        needed,
        session: start.min(n_ctx_train).max(needed),
        max_new: max_new.min(blocks * canvas),
        trimmed: blocks < wanted,
    })
}

/// Which RNG seed a DiffusionGemma turn runs with: the REQUEST's if it carries one, else the
/// process config's (`INFR_SEED`), else 42.
///
/// Split out so the precedence can be tested: `generate_impl` needs a loaded DiffusionGemma model.
/// Reading only the process seed would give two serve requests with different `seed` values the
/// same output.
///
/// The fallback is kept at this site, not shared with the autoregressive paths' wall-clock one, and
/// matches the `-s 42` of our oracle command; DiffusionGemma reseeds per block, so a fixed seed
/// makes a turn reproducible.
fn resolve_seed(req_seed: Option<u64>, cfg_seed: Option<u64>) -> u64 {
    req_seed.or(cfg_seed).unwrap_or(42)
}

#[cfg(test)]
mod tests {
    use super::{
        ChatModel, DiffusionGemmaChat, SESSION_MARGIN, TurnPlan, ensure_session_slot, max_prompt,
        plan_turn, resolve_seed,
    };
    use crate::sampling::{RequestCtx, RequestSampling};

    /// The next request of the same tenant finds the cached prompt in the session, and another
    /// tenant's finds the session empty.
    #[test]
    fn a_change_of_tenant_starts_the_session_from_an_empty_cache() {
        let model = crate::diffusion::tests::dummy_seam_model("dg-tenant");
        let mut chat = DiffusionGemmaChat::new_cpu(model);
        const PROMPT: [u32; 3] = [1, 2, 3];
        for (tenant, kept) in [
            (None, PROMPT.len()),
            (Some(0), 0),
            (Some(0), PROMPT.len()),
            (Some(1), 0),
            (None, 0),
        ] {
            // Fill the session's cache as the last turn left it.
            let plan = chat.plan(PROMPT.len(), 0).unwrap();
            chat.ensure_sess(&plan).unwrap();
            let sess = chat.sess.as_mut().unwrap();
            sess.prefill(&chat.model, &PROMPT).unwrap();
            // No reply tokens: the request reaches the session and decodes nothing.
            let req = RequestCtx::new(RequestSampling::default()).with_tenant(tenant);
            chat.generate("!\"#", 0, Some(&req), &mut |_| {}).unwrap();
            let rows = chat.sess.as_ref().unwrap().cached_len();
            assert_eq!(rows, kept, "{tenant:?}");
        }
    }

    /// A Vulkan session, once open, gives serve a reader of its device's memory.
    #[cfg(not(target_os = "macos"))]
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn an_open_vulkan_session_gives_a_vram_reader() {
        let model = crate::diffusion::tests::dummy_seam_model("dg-vram");
        let mut chat = DiffusionGemmaChat::new(model);
        assert!(chat.vram_reader().is_none(), "no session yet");
        let plan = chat.plan(0, 0).unwrap();
        chat.ensure_sess(&plan).unwrap();
        let read = chat.vram_reader().expect("an open session");
        assert!(read().total > 0);
    }

    /// A turn's session is sized to the turn but never past the trained context, and its reply
    /// budget is trimmed to the whole blocks that still fit — so the prompt bound serve checks
    /// before queueing is the only refusal, and the overflow quotes that bound.
    #[test]
    fn a_turn_is_trimmed_to_the_trained_context_and_refused_only_past_the_prompt_bound() {
        let (train, canvas, start) = (32_768, 256, 8_192);
        let plan = |prompt, max_new| plan_turn(prompt, max_new, canvas, start, train);
        let longest = max_prompt(train, canvas);
        assert_eq!(longest, train - canvas - SESSION_MARGIN);

        // A short turn: the default headroom, the budget untouched.
        let p = plan(100, 1_000).unwrap();
        assert_eq!((p.session, p.max_new, p.trimmed), (start, 1_000, false));
        assert_eq!(p.needed, 100 + 4 * canvas + SESSION_MARGIN);
        // A longer turn grows the session to exactly what it needs.
        let p = plan(20_000, 1_000).unwrap();
        assert_eq!(
            (p.session, p.trimmed),
            (20_000 + 4 * canvas + SESSION_MARGIN, false)
        );
        // A budget past the room left is trimmed to the blocks that fit, never past the context.
        let p = plan(31_000, 2_048).unwrap();
        let fit = (train - 31_000 - SESSION_MARGIN) / canvas;
        assert!(fit * canvas < 2_048);
        assert_eq!((p.max_new, p.trimmed), (fit * canvas, true));
        assert!(p.needed <= train && p.session <= train);
        // The longest prompt still gets its one block.
        let p = plan(longest, 2_048).unwrap();
        assert_eq!((p.max_new, p.needed), (canvas, train));
        // A configured start past the trained context is held to it.
        assert_eq!(
            plan_turn(100, 1, canvas, 65_536, train).unwrap().session,
            train
        );
        // One token past the bound is refused, and the message's limit is that bound.
        let err = plan(longest + 1, 1).unwrap_err();
        assert_eq!((err.prompt, err.r#gen), (longest + 1, 0));
        assert_eq!(err.max_ctx - 1, longest);
    }

    #[test]
    fn plan_turn_refuses_small_trained_context_without_underflow_or_zero_blocks() {
        let canvas = 256;
        // 1. n_ctx_train < SESSION_MARGIN must not underflow `n_ctx_train - SESSION_MARGIN`.
        let err = plan_turn(0, 16, canvas, 8_192, SESSION_MARGIN - 1)
            .expect_err("context smaller than SESSION_MARGIN must return Err");
        assert_eq!(
            err,
            crate::ContextOverflow {
                prompt: 0,
                r#gen: 0,
                max_ctx: 0,
            }
        );

        // 2. SESSION_MARGIN <= n_ctx_train < canvas + SESSION_MARGIN must not plan 0 blocks.
        let err = plan_turn(0, 16, canvas, 8_192, canvas + SESSION_MARGIN - 1)
            .expect_err("context smaller than canvas + SESSION_MARGIN must return Err");
        assert_eq!(
            err,
            crate::ContextOverflow {
                prompt: 0,
                r#gen: 0,
                max_ctx: 0,
            }
        );

        // 3. Exact boundary `canvas + SESSION_MARGIN` fits a 0-token prompt with 1 block.
        let ok = plan_turn(0, 16, canvas, 8_192, canvas + SESSION_MARGIN)
            .expect("exact minimum context fits 1 block");
        assert_eq!(ok.needed, canvas + SESSION_MARGIN);
        assert_eq!(ok.session, canvas + SESSION_MARGIN);
        assert_eq!(ok.max_new, 16);
        assert!(!ok.trimmed);
    }

    #[test]
    fn ensure_session_slot_leaves_max_ctx_unchanged_on_alloc_error() {
        let mut slot: Option<usize> = None;
        let mut max_ctx = 0usize;
        let cold_plan = TurnPlan {
            needed: 512,
            session: 8_192,
            max_new: 256,
            trimmed: false,
        };

        // Cold-open failure must leave both `slot` and `max_ctx` untouched.
        let err = ensure_session_slot(&mut slot, &mut max_ctx, &cold_plan, |_| {
            Err(anyhow::anyhow!("OOM"))
        });
        assert!(err.is_err());
        assert_eq!(slot, None);
        assert_eq!(max_ctx, 0);

        // Cold-open success updates both.
        ensure_session_slot(&mut slot, &mut max_ctx, &cold_plan, Ok).unwrap();
        assert_eq!(slot, Some(8_192));
        assert_eq!(max_ctx, 8_192);

        // Grow failure must keep the previous live session and its `max_ctx` intact.
        let grow_plan = TurnPlan {
            needed: 12_000,
            session: 16_384,
            max_new: 256,
            trimmed: false,
        };
        let err = ensure_session_slot(&mut slot, &mut max_ctx, &grow_plan, |_| {
            Err(anyhow::anyhow!("grow OOM"))
        });
        assert!(err.is_err());
        assert_eq!(slot, Some(8_192));
        assert_eq!(max_ctx, 8_192);
    }

    /// A per-request seed must beat the process config.
    #[test]
    fn the_request_seed_wins_over_the_process_seed() {
        assert_eq!(resolve_seed(Some(7), Some(99)), 7, "request wins");
        assert_eq!(resolve_seed(Some(7), None), 7);
        // Two requests differing only in seed must not resolve to the same value — the reported
        // symptom was that they did.
        assert_ne!(
            resolve_seed(Some(7), Some(99)),
            resolve_seed(Some(8), Some(99))
        );
        // No request seed: fall back to the config, then to the oracle-matching default.
        assert_eq!(resolve_seed(None, Some(99)), 99);
        assert_eq!(resolve_seed(None, None), 42);
        // A request seed of 0 is a VALUE, not "unset".
        assert_eq!(resolve_seed(Some(0), Some(99)), 0);
    }
}
