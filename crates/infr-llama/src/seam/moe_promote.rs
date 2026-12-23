//! Safe-point promotion of paged MoE expert layers.

use super::*;

/// Plan 14 Q's safe-point promotion: the slack a promotion must leave beyond the layer's banks
/// and the observed activation peak — allocator block tails, driver-side memory and the next
/// forward's small allocations.
const MOE_PROMOTE_SLACK: u64 = 64 << 20;

/// How long after a qualifying room reading a second reading must confirm it before a layer is
/// promoted, so a one-off figure (another process freeing and re-taking memory, a transient
/// allocator block) cannot promote a layer the next forward then has to do without. Paid only when
/// a layer actually fits, at a safe point in a generate call's tail — never in a forward.
const MOE_PROMOTE_CONFIRM: std::time::Duration = std::time::Duration::from_millis(25);

/// How long a refused promotion backs the policy off before it asks the allocator again. Promotion
/// is an optimization a run may never get; a driver that refuses once is not worth asking on every
/// safe point.
pub(super) const MOE_PROMOTE_RETRY: std::time::Duration = std::time::Duration::from_secs(5);

/// The next paged MoE layer a live room of `room` bytes can promote: the first layer whose banks
/// fit beside the observed activation peak and `slack`, at the exact byte. `layer_banks` is the
/// resident bytes of each candidate (the backend's still-paged layers, in layer order). `None`
/// when none fits. Pure, so the boundary is tested on scripted rooms without a GPU.
pub(crate) fn next_promotable(
    room: u64,
    layer_banks: &[u64],
    act_peak: u64,
    slack: u64,
) -> Option<usize> {
    let hold_back = act_peak.saturating_add(slack);
    layer_banks
        .iter()
        .position(|&banks| banks.saturating_add(hold_back) <= room)
}

/// Two room readings a [`MOE_PROMOTE_CONFIRM`] apart: the candidate the second reading still
/// admits, or `None` when either reading does not. `sleep` is injected so the policy's tests run
/// the interval instantly; production passes [`std::thread::sleep`] at [`MOE_PROMOTE_CONFIRM`].
pub(super) fn confirm_promotion(
    mut read: impl FnMut() -> u64,
    mut candidate: impl FnMut(u64) -> Option<usize>,
    mut sleep: impl FnMut(),
) -> Option<usize> {
    candidate(read())?;
    sleep();
    candidate(read())
}

/// The session's safe-point promotion state (plan 14 Q), built once at cold init when — and only
/// when — the policy is allowed to run. `None` is the disarmed case: unified memory, no live VRAM
/// budget, an explicit `paging.cache` (which pins paging), or no expert layer paged.
#[derive(Clone)]
pub(crate) struct MoePromotion {
    /// [`room_with_reclaimable`] when the load finished. A promotion budgets the DELTA above this,
    /// read the same way, so a release of held memory in between (which turns reclaimable bytes
    /// into room) is not counted as freed, and it only spends room freed since the load — never
    /// room the placement decision already reserved. Recomputing `moe_expert_budget` here instead
    /// would double-count the resident weights, staging, reserve and KV a live `available` has
    /// already had taken out.
    pub(super) baseline: u64,
    /// After a refused allocation, the next instant the policy may ask the allocator again.
    retry_at: Option<std::time::Instant>,
}

impl MoePromotion {
    /// The state a cold init arms, or `None` when the policy must stay off.
    pub(crate) fn load(be: &dyn Backend, ec: &EngineConfig) -> Option<Self> {
        let memory = be.memory()?;
        Self::new(
            memory.moe_paged_layers().len(),
            be.capabilities().unified_memory,
            memory.live_budget(),
            ec.paging.cache.is_some(),
            Some(room_with_reclaimable(memory)),
        )
    }

    /// [`Self::load`] over its inputs, split out so the disarms are tested without a backend.
    pub(super) fn new(
        paged_layers: usize,
        unified_memory: bool,
        live: bool,
        explicit_cache: bool,
        baseline: Option<u64>,
    ) -> Option<Self> {
        if paged_layers == 0 || unified_memory || !live || explicit_cache {
            return None;
        }
        Some(Self {
            baseline: baseline?,
            retry_at: None,
        })
    }

    /// Whether a refused allocation still backs off at `now`.
    pub(super) fn may_ask(&self, now: std::time::Instant) -> bool {
        self.retry_at.is_none_or(|at| now >= at)
    }

    /// Record a refused allocation: no further attempt before [`MOE_PROMOTE_RETRY`].
    pub(super) fn refused(&mut self, now: std::time::Instant) {
        self.retry_at = Some(now + MOE_PROMOTE_RETRY);
    }
}

/// One safe-point evaluation: the layer to promote, when the room freed since load holds its banks
/// beside the observed peak and a slack, confirmed by a second reading. `room` and `layers` are
/// read through the backend at call time; `sleep` is the confirmation interval.
pub(super) fn plan_promotion(
    promo: &mut MoePromotion,
    now: std::time::Instant,
    mut room: impl FnMut() -> Option<u64>,
    act_peak: Option<u64>,
    layers: Vec<PagedMoeLayer>,
    mut sleep: impl FnMut(),
) -> Option<PagedMoeLayer> {
    if layers.is_empty() || !promo.may_ask(now) {
        return None;
    }
    let act_peak = act_peak?;
    let banks: Vec<u64> = layers.iter().map(|l| l.bytes).collect();
    let baseline = promo.baseline;
    let picked = confirm_promotion(
        || room().unwrap_or(baseline).saturating_sub(baseline),
        |room| next_promotable(room, &banks, act_peak, MOE_PROMOTE_SLACK),
        &mut sleep,
    )?;
    layers.into_iter().nth(picked)
}

/// Plan 14 Q at a safe point: promote the next paged MoE expert layer the room freed since load
/// can hold. Called at the end of a generate call and once between a bench's warm-up and its timed
/// reps — never inside a forward. The request's step gate is taken around the promotion (the
/// backend does not serialise executes itself), so a promotion cannot land between another
/// request's snapshot and its paged-or-resident decision.
pub(crate) fn promote_moe_expert_layer(
    be: &dyn Backend,
    promotion: &mut Option<MoePromotion>,
    req: Option<&crate::sampling::RequestCtx>,
) {
    let Some(promo) = promotion.as_mut() else {
        return;
    };
    let Some(memory) = be.memory() else {
        return;
    };
    let now = std::time::Instant::now();
    let Some(layer) = plan_promotion(
        promo,
        now,
        || Some(room_with_reclaimable(memory)),
        Some(memory.activation_peak()),
        memory.moe_paged_layers(),
        || std::thread::sleep(MOE_PROMOTE_CONFIRM),
    ) else {
        return;
    };
    let _gp = req.and_then(|r| r.gate_pass());
    match memory.promote_paged_moe_layer(layer.layer, &layer.buf_ids) {
        Ok(()) => {
            promo.retry_at = None;
            tracing::info!(
                "MoE placement: promoted expert layer {} into VRAM ({:.2} GB); {} expert layer(s) \
                 still paged",
                layer.layer,
                layer.bytes as f64 / 1e9,
                memory.moe_paged_layers().len(),
            );
        }
        Err(e) => {
            promo.refused(now);
            tracing::warn!(
                "MoE placement: could not promote expert layer {} ({e}); leaving it paged",
                layer.layer
            );
        }
    }
}
