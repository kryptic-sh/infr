//! The CPU chat's conversation slots, kept between turns and sized to what they hold.

use super::reply::ReplyStream;
use super::*;
use crate::seam::SeamKv;
use infr_core::DType;
use infr_core::backend::Backend;

pub(super) struct CpuMtpSlot {
    pub(super) head: crate::mtp::MtpHeadCache,
    pub(super) draft: crate::mtp::MtpDraftState,
}

/// The conversations a CPU chat keeps: the `SlotPool` a GPU session has, without a backend of
/// its own. The weights and the backend are the model's CPU resident's, lent to one generation
/// at a time (`SeamModel::with_cpu`), and a slot is only ever run on the weights it was made
/// for.
///
/// A slot's KV cache is not the whole context, which on the CPU would be host memory held for
/// tokens that may never come: it holds what its conversation has needed, rounded up, and grows
/// (`SeamKv::grow`). Each slot may also keep its cached MTP head and draft state beside it.
pub struct CpuSession {
    pub(super) pool: SlotPool,
    /// Per-slot MTP head caches and draft state, index-aligned with `pool.slots`.
    pub(super) mtp_slots: Vec<Option<CpuMtpSlot>>,
    /// The host memory that could be committed now, `None` where this platform cannot say
    /// ([`infr_core::hostmem::available_bytes`]). A test answers for it.
    available: fn() -> Option<u64>,
}

impl Default for CpuSession {
    fn default() -> Self {
        Self {
            pool: SlotPool::new(),
            mtp_slots: Vec::new(),
            available: infr_core::hostmem::available_bytes,
        }
    }
}

/// What one request asks of its slot.
struct CpuRoom {
    available: fn() -> Option<u64>,
    /// The paged weight arena's bytes not yet read into.
    arena: u64,
    /// The formats, ring and prefill chunk a slot of this request's session is made with.
    k_fmt: DType,
    v_fmt: DType,
    ring: bool,
    ubatch: usize,
    /// The rows the request fills: its prompt, its reply budget and the one after.
    need: usize,
    /// The context of a generation here, which no slot passes.
    ctx: usize,
}

impl CpuRoom {
    /// The context to allocate a cache at beside `slots`: the rows needed rounded up to a power
    /// of two, so a growing conversation is not copied every turn, else exactly the rows needed,
    /// else `None`. The host must spare it, leaving the headroom a weight arena leaves
    /// ([`infr_core::hostmem::spare_bytes`]).
    ///
    /// `keep` is the slot the cache is for, `None` for a further one. What the arena and every
    /// other slot have allocated and not written is spoken for. `keep`'s is not: the new cache
    /// replaces that one, whose other rows nothing writes meanwhile.
    ///
    /// Where the host's free memory is unknown, only the rows needed, and only with no slot held
    /// but `keep`.
    fn affordable(
        &self,
        be: &dyn Backend,
        cfg: &crate::Config,
        slots: &[Option<SeamKv>],
        keep: Option<usize>,
    ) -> Option<usize> {
        let Some(available) = (self.available)() else {
            let another = (0..slots.len()).any(|j| Some(j) != keep && slots[j].is_some());
            return (!another).then_some(self.need);
        };
        // What the host still counts as available and is already spoken for.
        let committed = self.arena
            + slots
                .iter()
                .enumerate()
                .filter(|&(j, _)| Some(j) != keep)
                .filter_map(|(_, kv)| kv.as_ref())
                .map(|kv| kv.unwritten_bytes(be, cfg))
                .sum::<u64>();
        let spare = infr_core::hostmem::spare_bytes(available, committed);
        let rounded = self.need.next_power_of_two().min(self.ctx);
        [rounded, self.need].into_iter().find(|&ctx| {
            let bytes = crate::seam::kv_init_bytes(
                cfg,
                ctx,
                self.ring,
                self.ubatch,
                be.kv_row_align(),
                self.k_fmt,
                self.v_fmt,
            );
            bytes <= spare
        })
    }

    /// [`Self::affordable`], emptying the other slots, least recently used first, until it is.
    fn make_room(
        &self,
        be: &dyn Backend,
        cfg: &crate::Config,
        slots: &mut [Option<SeamKv>],
        last_used: &[u64],
        keep: usize,
    ) -> Option<usize> {
        loop {
            if let Some(ctx) = self.affordable(be, cfg, slots, Some(keep)) {
                return Some(ctx);
            }
            let oldest = (0..slots.len())
                .filter(|&j| j != keep && slots[j].is_some())
                .min_by_key(|&j| last_used[j])?;
            slots[oldest] = None;
        }
    }
}

impl SlotRoom for CpuRoom {
    fn open(
        &mut self,
        src: &SeamKv,
        slots: &[Option<SeamKv>],
        be: &dyn Backend,
        cfg: &crate::Config,
    ) -> Result<SeamKv> {
        let ctx = self
            .affordable(be, cfg, slots, None)
            .ok_or_else(|| anyhow!("no free host memory to spare for another KV cache"))?;
        src.fork_sized(be, cfg, ctx)
    }

    /// Grow a slot too small for the request. Where the host cannot hold the old and the new
    /// cache at once, or the growth fails, the slot is emptied: the generation then allocates
    /// what it needs, as a one-shot does, and prefills the whole prompt.
    fn fit(
        &mut self,
        be: &dyn Backend,
        cfg: &crate::Config,
        slots: &mut [Option<SeamKv>],
        last_used: &[u64],
        i: usize,
        prompt: &[u32],
    ) {
        let Some(kv) = slots[i].as_mut() else {
            return;
        };
        if kv.max_ctx() >= self.need {
            return;
        }
        // Another conversation's rows are not worth copying.
        if kv.prefix_score(prompt) == 0 {
            kv.reset();
        }
        let grown = self
            .make_room(be, cfg, slots, last_used, i)
            .is_some_and(|ctx| {
                slots[i].as_mut().is_some_and(|kv| {
                    kv.grow(be, cfg, ctx)
                        .inspect_err(|e| tracing::warn!("kv slots: growing to {ctx} failed ({e})"))
                        .is_ok()
                })
            });
        if !grown {
            slots[i] = None;
        }
    }
}

impl CpuSession {
    /// Forget every slot's tokens.
    pub(crate) fn reset_cache(&mut self) {
        self.pool.reset_cache();
        for slot in self.mtp_slots.iter_mut().flatten() {
            slot.draft.clear();
        }
    }

    /// Keep `mtp_slots` aligned with `pool.slots`: drop evicted/missing slots and clear draft
    /// state on any slot whose trunk cache was reset.
    pub(super) fn sync_mtp_slots(&mut self) {
        self.mtp_slots.resize_with(self.pool.slots.len(), || None);
        for (kv, mtp) in self.pool.slots.iter().zip(&mut self.mtp_slots) {
            match kv {
                None => *mtp = None,
                Some(kv) if kv.cached_len() == 0 => {
                    if let Some(m) = mtp.as_mut() {
                        m.draft.clear();
                    }
                }
                Some(_) => {}
            }
        }
    }

    /// Pick and size a conversation slot for a request needing `need` rows within `ctx`.
    /// Returns `(slot_index, want_ctx)`.
    pub(super) fn prepare_slot(
        &mut self,
        res: &crate::seam::CpuResident,
        model: &SeamModel,
        prompt: &[u32],
        tenant: Option<u32>,
        need: usize,
        ctx: usize,
    ) -> Result<(usize, usize)> {
        let cfg = &model.cfg;
        let ecfg = &model.ecfg;
        self.pool.retain_on(res.bound.as_ref());
        self.sync_mtp_slots();
        let (k_fmt, v_fmt) = crate::seam::kv_session_fmts(cfg, ecfg, "cpu")?;
        let mut room = CpuRoom {
            available: self.available,
            arena: res.store.as_ref().map_or(0, |s| s.unwritten_bytes() as u64),
            k_fmt,
            v_fmt,
            ring: crate::seam::kv_ring_for(cfg, ecfg, k_fmt, v_fmt),
            ubatch: crate::seam::ubatch_rows(ecfg),
            need,
            ctx,
        };
        let i = self
            .pool
            .pick_with(&res.be, cfg, ecfg, prompt, tenant, &mut room)?;
        let want_ctx = match self.pool.slots[i] {
            Some(_) => need,
            None => room
                .make_room(&res.be, cfg, &mut self.pool.slots, &self.pool.last_used, i)
                .unwrap_or(need),
        };
        self.sync_mtp_slots();
        Ok((i, want_ctx))
    }

    /// Each slot's MTP `(head_max_ctx, head_cached_len, head_cache_ptr)`, `None` where no MTP
    /// head is held beside that slot.
    #[cfg(test)]
    pub(crate) fn mtp_slots(&self) -> Vec<Option<(usize, usize, usize)>> {
        self.mtp_slots
            .iter()
            .map(|s| {
                s.as_ref().map(|m| {
                    (
                        m.head.max_ctx(),
                        m.draft.cached.len(),
                        std::ptr::from_ref(&m.head) as usize,
                    )
                })
            })
            .collect()
    }

    /// A session whose host memory `available` answers for.
    #[cfg(test)]
    pub(crate) fn on_host(available: fn() -> Option<u64>) -> Self {
        Self {
            available,
            ..Default::default()
        }
    }

    /// Each slot's context and materialized tokens, `None` for an empty one.
    #[cfg(test)]
    pub(crate) fn slots(&self) -> Vec<Option<(usize, usize)>> {
        self.pool
            .slots
            .iter()
            .map(|s| s.as_ref().map(|kv| (kv.max_ctx(), kv.cached_len())))
            .collect()
    }

    /// The logits the last decode step of the most recently used slot left.
    #[cfg(test)]
    pub(crate) fn last_logits(&self, model: &SeamModel) -> Vec<f32> {
        let i = (0..self.pool.slots.len())
            .max_by_key(|&i| self.pool.last_used[i])
            .expect("a slot was used");
        let kv = self.pool.slots[i]
            .as_ref()
            .expect("the used slot is filled");
        let mut logits = vec![0.0; model.cfg.vocab];
        model
            .with_cpu(|res| kv.logits.read(&res.be, &mut logits))
            .expect("read the slot's logits");
        logits
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SeamModel {
    /// [`generate_cpu_constrained`](Self::generate_cpu_constrained) in one of `session`'s slots:
    /// only what follows the prefix that slot holds is prefilled. The reply budget, the context
    /// and the errors are a one-shot's.
    pub(crate) fn generate_cpu_session(
        &self,
        session: &mut CpuSession,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let prompt_tokens = self.encode(prompt)?;
        self.generate_cpu_session_tokens(
            session,
            &prompt_tokens,
            max_new,
            constraint,
            req,
            on_piece,
        )
    }

    /// Token-id twin of [`generate_cpu_session`](Self::generate_cpu_session), streaming decoded
    /// text through `on_piece`.
    pub(crate) fn generate_cpu_session_tokens(
        &self,
        session: &mut CpuSession,
        prompt_tokens: &[u32],
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let mut reply = ReplyStream::new(&self.tokenizer, req, on_piece);
        let (_generated, stats) = self.generate_cpu_session_ids(
            session,
            prompt_tokens,
            max_new,
            constraint,
            req,
            |id| reply.push(id),
        )?;
        reply.finish();
        Ok(stats)
    }

    /// [`generate_cpu_session`](Self::generate_cpu_session) on token ids.
    pub(crate) fn generate_cpu_session_ids(
        &self,
        session: &mut CpuSession,
        prompt: &[u32],
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        req: Option<&crate::sampling::RequestCtx>,
        on_token: impl FnMut(u32),
    ) -> Result<(Vec<u32>, crate::GenStats)> {
        self.with_cpu(|res| {
            // A slot made for other weights (a resident dropped after a panic, or one opened
            // beside the model's own) is never run on these.
            session.pool.retain_on(res.bound.as_ref());
            session.sync_mtp_slots();
            let ctx = crate::seam::one_shot_ctx(&self.cfg, &self.ecfg);
            // A prompt that fills the context is refused as a one-shot refuses it, and no slot
            // is touched.
            if prompt.len() >= ctx {
                return crate::seam::generate_dense_cpu_mode(
                    res,
                    &self.gguf,
                    &self.cfg,
                    &self.ecfg,
                    self.embd(),
                    self.per_layer_embd.as_ref(),
                    prompt,
                    max_new,
                    constraint,
                    req,
                    on_token,
                );
            }
            let budget = reply_budget(max_new, ctx, prompt.len());
            let need = reply_rows(prompt.len(), budget, ctx);
            let (k_fmt, v_fmt) = crate::seam::kv_session_fmts(&self.cfg, &self.ecfg, "cpu")?;
            let mut room = CpuRoom {
                available: session.available,
                arena: res.store.as_ref().map_or(0, |s| s.unwritten_bytes() as u64),
                k_fmt,
                v_fmt,
                ring: crate::seam::kv_ring_for(&self.cfg, &self.ecfg, k_fmt, v_fmt),
                ubatch: crate::seam::ubatch_rows(&self.ecfg),
                need,
                ctx,
            };
            let pool = &mut session.pool;
            let i = pool.pick_with(
                &res.be,
                &self.cfg,
                &self.ecfg,
                prompt,
                req.and_then(|r| r.tenant()),
                &mut room,
            )?;
            // An empty slot is allocated by the generation, at the context asked for here.
            let want_ctx = match pool.slots[i] {
                Some(_) => need,
                None => room
                    .make_room(&res.be, &self.cfg, &mut pool.slots, &pool.last_used, i)
                    .unwrap_or(need),
            };
            session.sync_mtp_slots();
            let (generated, mut stats) = crate::seam::generate_dense_cpu_session(
                res,
                &self.gguf,
                &self.cfg,
                &self.ecfg,
                self.embd(),
                self.per_layer_embd.as_ref(),
                prompt,
                budget,
                constraint,
                req,
                on_token,
                &mut session.pool.slots[i],
                want_ctx,
            )?;
            // Judged by the context, never by what the slot happens to hold.
            stats.ctx_full = crate::ran_out_of_context(max_new, budget, &stats);
            Ok((generated, stats))
        })
    }

    /// Run MTP self-speculative decode in one of `session`'s slots on the CPU backend, keeping the
    /// slot's cached [`MtpHeadCache`](crate::mtp::MtpHeadCache) and draft state beside the trunk KV
    /// cache across turns.
    pub(crate) fn generate_cpu_mtp_session_tokens(
        &self,
        session: &mut CpuSession,
        head: &crate::mtp::MtpHeadWeights,
        prompt_tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        self.with_cpu(|res| {
            if crate::sampling::abort_requested(req) {
                return Ok(crate::GenStats::default());
            }
            session.pool.retain_on(res.bound.as_ref());
            session.sync_mtp_slots();
            let ctx = crate::seam::one_shot_ctx(&self.cfg, &self.ecfg);
            if prompt_tokens.len() >= ctx {
                return Err(crate::ContextOverflow {
                    prompt: prompt_tokens.len(),
                    r#gen: max_new,
                    max_ctx: ctx,
                }
                .into());
            }
            let budget = reply_budget(max_new, ctx, prompt_tokens.len());
            let need = prompt_tokens
                .len()
                .saturating_add(budget)
                .saturating_add(crate::mtp::DEFAULT_N_MAX + 8)
                .min(ctx);
            let (slot, want_ctx) = session.prepare_slot(
                res,
                self,
                prompt_tokens,
                req.and_then(|r| r.tenant()),
                need,
                ctx,
            )?;
            let slot_ctx = session.pool.slots[slot]
                .as_ref()
                .map_or(want_ctx, SeamKv::max_ctx);
            match session.mtp_slots[slot].as_mut() {
                Some(m) => {
                    m.head
                        .ensure_ctx(&res.be, &self.cfg, slot_ctx, m.draft.cached.len())?;
                }
                None => {
                    let cached_head = crate::mtp::MtpHeadCache::new_cpu(
                        &res.be, &self.gguf, &self.cfg, head, slot_ctx,
                    )?;
                    session.mtp_slots[slot] = Some(CpuMtpSlot {
                        head: cached_head,
                        draft: crate::mtp::MtpDraftState::default(),
                    });
                }
            }
            let mtp_slot = session.mtp_slots[slot]
                .as_mut()
                .expect("mtp slot just initialized");
            let out = crate::mtp::generate_mtp_spec_cpu_session_tokens(
                res,
                self,
                &mut session.pool.slots[slot],
                &mut mtp_slot.head,
                &mut mtp_slot.draft,
                prompt_tokens,
                max_new,
                budget,
                slot_ctx,
                req,
                on_piece,
            );
            match (&res.bound, &session.pool.slots[slot]) {
                (None, _) => {
                    res.bound = session.pool.slots[slot].as_ref().map(SeamKv::bound);
                }
                (Some(b), Some(kv)) => debug_assert!(
                    kv.shares(b),
                    "the MTP generation bound its own weights beside the resident's"
                ),
                (Some(_), None) => {}
            }
            session.sync_mtp_slots();
            res.be.release_pool();
            if let Some(store) = &res.store {
                if let Err(e) = store.flush_trace() {
                    tracing::warn!("[host pager] {e}");
                }
                if self.ecfg.paging.stats {
                    crate::seam::report_host_paging(store);
                }
            }
            out.map(|(stats, _)| stats)
        })
    }

    /// Sequence embedding in one of `session`'s slots on the CPU backend; returns `(vector, n_cached)`.
    pub(crate) fn embed_cpu_session_ids(
        &self,
        session: &mut CpuSession,
        tokens: &[u32],
        req: Option<&crate::sampling::RequestCtx>,
    ) -> Result<(Vec<f32>, usize)> {
        self.with_cpu(|res| {
            session.pool.retain_on(res.bound.as_ref());
            session.sync_mtp_slots();
            let ctx = crate::seam::one_shot_ctx(&self.cfg, &self.ecfg);
            // No reply row is kept here, so an encoder's embedding may fill the context. The
            // runner still refuses a full one for a model that also generates.
            if tokens.len() > ctx {
                return Err(crate::ContextOverflow {
                    prompt: tokens.len(),
                    r#gen: 0,
                    max_ctx: ctx,
                }
                .into());
            }
            let need = reply_rows(tokens.len(), 0, ctx);
            let (k_fmt, v_fmt) = crate::seam::kv_session_fmts(&self.cfg, &self.ecfg, "cpu")?;
            let mut room = CpuRoom {
                available: session.available,
                arena: res.store.as_ref().map_or(0, |s| s.unwritten_bytes() as u64),
                k_fmt,
                v_fmt,
                ring: crate::seam::kv_ring_for(&self.cfg, &self.ecfg, k_fmt, v_fmt),
                ubatch: crate::seam::ubatch_rows(&self.ecfg),
                need,
                ctx,
            };
            let pool = &mut session.pool;
            let i = pool.pick_with(
                &res.be,
                &self.cfg,
                &self.ecfg,
                tokens,
                req.and_then(|r| r.tenant()),
                &mut room,
            )?;
            let want_ctx = match pool.slots[i] {
                Some(_) => need,
                None => room
                    .make_room(&res.be, &self.cfg, &mut pool.slots, &pool.last_used, i)
                    .unwrap_or(need),
            };
            session.sync_mtp_slots();
            crate::seam::embed_dense_cpu_session(
                res,
                &self.gguf,
                &self.cfg,
                &self.ecfg,
                self.embd(),
                self.per_layer_embd.as_ref(),
                tokens,
                req,
                &mut session.pool.slots[i],
                want_ctx,
            )
        })
    }
}
