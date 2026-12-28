//! The adapter's executors: `execute` and its replay-or-record choice, the replay guards, the
//! chained replay, and the static per-execute recording with its early-submit cadence.

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;

/// Settle `device.llc_bytes` before this forward records a decode attention that reads it, while
/// no segment of the forward is in flight, so the sweep's GPU time is charged to no forward. A
/// fixed `attn_split.decode_gqa_heads` needs no figure, and a graph with no one-row attention never
/// reads one.
fn settle_llc_for_decode(be_: &VulkanBackend, graph: &Graph) {
    if be_.tuning().attn_decode_gqa_heads.is_fixed() {
        return;
    }
    if graph
        .ops
        .iter()
        .any(|op| matches!(op, Op::Attention { rows: 1, .. }))
    {
        let _ = be_.llc();
    }
}

/// Whether every group decision a recorded decode tape made still holds at the live depth. A
/// ladder step that moved picks another kernel build and another prologue grid, so the tape must
/// be recorded again (decisions follow the live depth, not a figure frozen at load).
fn gqa_current(be_: &VulkanBackend, replay: &DecodeReplay, kv_len: usize) -> bool {
    let schedule = &be_.tuning().attn_decode_gqa_heads;
    if schedule.is_fixed() {
        return true;
    }
    let g4_rowsplit = be_.tuning().attn_decode_g4_rowsplit;
    let llc = be_.llc().bytes.unwrap_or(0);
    replay.gqa.iter().all(|d| {
        let bytes = crate::kernels::decode_kv_bytes(kv_len, d.nkv, d.hd, d.element);
        crate::kernels::attn_decode_gqa_heads(
            schedule,
            d.nh,
            d.nkv,
            d.hd,
            d.window,
            bytes,
            llc,
            g4_rowsplit,
        ) == d.heads
    })
}

/// Whether `bindings` still binds every tensor `bound` recorded to the same buffer. Allocates
/// nothing: it runs before every replayed token. On the first mismatch for a backend, emits a
/// one-time `tracing::debug!` so an alternating caller is visible instead of silently
/// re-recording every token.
pub(super) fn replay_bindings_match(
    bound: &[(TensorId, BoundId)],
    bindings: &Bindings,
    logged: &AtomicBool,
    caller: &str,
) -> bool {
    if bound
        .iter()
        .all(|&(id, want)| bindings.get(id).map(bound_id) == Some(want))
    {
        return true;
    }
    if !logged.swap(true, Ordering::Relaxed) {
        tracing::debug!(
            "[infr] vulkan: {caller}: bound buffer changed since decode replay was recorded; \
             dropping replay tape (further mismatches are not logged)"
        );
    }
    false
}

/// Whether the decode dispatch cap a tape was recorded under still holds (`0` = unlimited): if
/// `observe_forward` has tightened `live` below `recorded` (including arming from `0` to
/// non-zero), the tape kept the old cut points and must be recorded again.
pub(super) fn submit_cap_current(recorded: usize, live: usize) -> bool {
    live == 0 || (recorded != 0 && live >= recorded)
}

/// Does `execute` replay `plan`, rather than record it statically each call? The plan's own
/// eligibility, unless a pager forces the static path (see [`execute`]): a paged MoE model always,
/// a dense streaming one whose cache cannot hold every block — and a promoted-bank recording is
/// replayed only while the alias map still admits the revision it was made at.
fn replays(be_: &VulkanBackend, plan: &VkDecodePlan) -> bool {
    if !plan.eligible || be_.moe_paged() {
        return false;
    }
    if !be_
        .dense_pager()
        .lock()
        .expect("dense pager poisoned")
        .as_ref()
        .is_none_or(crate::pager::DensePagerSession::holds_every_block)
    {
        return false;
    }
    // A promoted bank moves one layer's weights to a buffer the tape's descriptors were
    // not recorded from, and the bound handles do not move, so `replay_bindings_match` cannot see it.
    // Aliases are versioned instead: a recording carries the revision it resolved them at, and an
    // install bumps the map's revision. Only the current revision replays — a tape from another
    // one baked a buffer an install has since replaced, so it can never be replayed. Drop it here
    // so the next execute records at the live revision instead of the plan being stuck on a stale
    // tape forever. With no recording yet, execute would record one now: replayable.
    let map = be_.weight_aliases();
    let mut recorded = plan.replay.lock().expect("replay plan poisoned");
    if recorded
        .as_ref()
        .is_some_and(|replay| !map.admits(replay.aliases_rev))
    {
        *recorded = None;
    }
    true
}

/// `Backend::decode_replay_ready`: the decision [`execute`] will make for `plan`, read off the
/// compiled plan so the caller need not mirror it.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn decode_replay_ready(be_: &VulkanBackend, plan: &dyn Plan) -> bool {
    plan.as_any()
        .downcast_ref::<VkDecodePlan>()
        .is_some_and(|plan| replays(be_, plan))
}

/// The error for a plan that will not be replayed but was built to be (`Graph::replay_only`). A
/// static walk decodes such a graph at its live position only where it lowers it in the replay's
/// mode ([`graph_decode_refusal`] is `None`); this backstop refuses the plan either way, and the
/// caller builds per-token graphs instead. `Ok` for every other graph.
fn refuse_replay_only(be_: &VulkanBackend, plan: &VkDecodePlan) -> Result<()> {
    if !plan.graph.replay_only {
        return Ok(());
    }
    // The terms of `replays`, in its order: the plan's own eligibility first, so a session that
    // could replay but holds an ineligible graph is told why the graph is ineligible.
    let why = if !plan.eligible {
        decode_refusal(be_, &plan.graph).map_or_else(
            || "the plan was compiled ineligible".to_string(),
            |why| why.to_string(),
        )
    } else if be_.moe_paged() {
        "the loaded model pages its MoE experts".to_string()
    } else {
        "the loaded model streams its dense layers through a cache that cannot hold every block"
            .to_string()
    };
    Err(be(format!(
        "vulkan adapter: refusing to run a graph built for record-once decode replay \
         (Graph::replay_only) on a backend that will not replay it ({why}); build per-token \
         graphs instead"
    )))
}

/// One forward of `plan`, recorded or replayed: [`execute_plan`], counted in the precision log
/// whichever it was, so the log numbers each forward of a graph as the runner ran it.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn execute(be_: &VulkanBackend, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
    let plan = plan
        .as_any()
        .downcast_ref::<VkDecodePlan>()
        .ok_or_else(|| be("vulkan adapter: plan is not a VkDecodePlan"))?;
    be_.precision_log().begin_forward(&plan.graph);
    execute_plan(be_, plan, bindings)?;
    be_.precision_log().forwards_ran(1);
    Ok(())
}

fn execute_plan(be_: &VulkanBackend, plan: &VkDecodePlan, bindings: &Bindings) -> Result<()> {
    // Before any recording, and before a replay whose ladder decision may be stale, settle the
    // cache figure the grouped decode reads (its quiet point: nothing is in flight).
    settle_llc_for_decode(be_, &plan.graph);
    // A paged model forces the static per-execute path regardless of `plan.eligible`: paged
    // execution needs a host readback between a MoE layer's router/top-k and its expert GEMVs
    // (see `execute_static`'s paged branch), which the record-once replay tape — recorded ONCE
    // with no host round-trip built in — can't express. `Backend::moe_paged`'s doc has the full
    // rationale. `replays` is also what `decode_replay_ready` answers, so a caller that asked never
    // hands this a replay-only graph it will not replay; one that did not ask gets the error from
    // `refuse_replay_only` rather than a static run at the baked position.
    // Dense layer streaming forces the static path for a different reason than MoE (no readback
    // exists — layer order is deterministic): a cache that cannot hold every block re-stages
    // blocks into recycled slots every token, which a record-once tape with its slot addresses
    // frozen at record time cannot follow. A cache that holds every block never moves a block once
    // it is placed, so it replays (see `current_replay`).
    if !replays(be_, plan) {
        refuse_replay_only(be_, plan)?;
        return execute_static(be_, &plan.graph, bindings);
    }

    // Record-once replay: build the recording on the first execute (cache miss), then only refresh
    // `params` from `positions[0]` and resubmit. The runner reuses the SAME bound buffers across the
    // whole decode loop, so the recorded descriptor sets stay valid.
    //
    // A promoted paged expert bank is resolved through `weight_aliases`, and the
    // recording bakes the buffers it resolved. The read side is held across the recording AND the
    // replay submit: an install (which replaces, and drops, the buffers a tape baked) cannot land
    // in between, the same way `execute_static` holds it for a whole static forward.
    let alias_guard = be_.weight_aliases();
    let aliases = (!alias_guard.is_empty()).then_some(&*alias_guard);
    let mut guard = plan.replay.lock().expect("replay plan poisoned");
    // `replays` took and released its own read lock, so an install may have landed since: a
    // recording from another revision is not replayed. Drop it and record again under this guard.
    if guard
        .as_ref()
        .is_some_and(|replay| !alias_guard.admits(replay.aliases_rev))
    {
        *guard = None;
    }
    // A rebound buffer makes the recording stale: rebuild it, exactly as a first execute would.
    if guard.as_ref().is_some_and(|replay| {
        !replay_bindings_match(
            &replay.bound,
            bindings,
            &be_.shared.replay_rebound_logged,
            "execute",
        )
    }) {
        *guard = None;
    }
    // A tighter dispatch cap from `observe_forward` invalidates a tape cut under the looser cap:
    // drop it here so `current_replay` records again with the tighter segmentation.
    if guard
        .as_ref()
        .is_some_and(|replay| !submit_cap_current(replay.submit_cap, be_.decode_submit_cap()))
    {
        *guard = None;
    }
    // Recorded under another op-tap state: record again, with the copies or without.
    if guard
        .as_ref()
        .is_some_and(|replay| crate::op_tap::stale(replay.tap.as_ref()))
    {
        *guard = None;
    }
    // A depth that has moved a layer into another ladder band invalidates the tape's group
    // decision: drop it here, and `current_replay` records it again at this position.
    let stale_gqa = match guard.as_ref() {
        Some(replay) if !replay.gqa.is_empty() => {
            let pos = read_pos0(
                be_,
                resolve(&replay.scratch, bindings, None, replay.positions)?,
            )?;
            !gqa_current(be_, replay, kv_len_at(pos))
        }
        _ => false,
    };
    if stale_gqa {
        *guard = None;
    }
    // A recording is about to be made: hold the buffers it would bake to their tensors.
    if guard.is_none() {
        bindings::check_bindings(be_, &plan.graph, bindings, aliases)?;
    }
    // Held until the replay below has completed (see `current_replay`).
    let _placements = current_replay(be_, &plan.graph, bindings, &mut guard, aliases)?;
    let replay = guard.as_ref().expect("current_replay left a recording");
    if !replay.self_advancing {
        // Host fallback (INFR_GPU_POS=0): pos from positions[0] (decode rows=1); kv_len = pos+1.
        let pos = read_pos0(
            be_,
            resolve(&replay.scratch, bindings, None, replay.positions)?,
        )?;
        check_replay_depth(held_through(pos)?, replay.depth)?;
        let kv_len = pos + 1;
        let mut pbytes = [0u8; 8];
        pbytes[0..4].copy_from_slice(&pos.to_le_bytes());
        pbytes[4..8].copy_from_slice(&kv_len.to_le_bytes());
        be_.upload(replay.params.as_ref(), &pbytes)?;
    } else if replay.depth != usize::MAX {
        // The device advances the position first: this run decodes the one after `params`'.
        let last = read_pos0(be_, replay.params.as_ref())?;
        check_replay_depth(held_in_params(last)? + 1, replay.depth)?;
    }
    replay.run(be_, bindings, 1)?;
    if let Some(t) = &replay.tap {
        t.collect(be_, Some(read_pos0(be_, replay.params.as_ref())?))?;
    }
    infr_core::prof::note_untimed_replay(&be_.cfg().prof, 1);
    Ok(())
}

/// Chained decode (`Backend::execute_chain`): replay the record-once recording `n` times in ONE
/// submission — the sampled id flows device-side (the runner bound the sampler output and the
/// embed-gather ids input to one buffer), params self-advance, and the trailing `id_log` writes
/// each iteration's id into the ring. Returns the n ids read from the ring, or `None` when the
/// plan can't chain (ineligible graph, host-pos fallback, no device sampler, or n out of the
/// ring's range) — the caller falls back to per-token `execute`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn execute_chain(
    be_: &VulkanBackend,
    plan: &dyn Plan,
    bindings: &Bindings,
    n: usize,
) -> Result<Option<Vec<u32>>> {
    let Some(plan) = plan.as_any().downcast_ref::<VkDecodePlan>() else {
        return Ok(None);
    };
    // A recording made here files under the chain's first forward; a declined chain counts none.
    be_.precision_log().begin_forward(&plan.graph);
    if !replays(be_, plan) {
        // Declining would hand the caller back to `execute`, which refuses the same plan; say why
        // here, where the caller asked for the replay.
        refuse_replay_only(be_, plan)?;
        return Ok(None);
    }
    settle_llc_for_decode(be_, &plan.graph);
    if n == 0 || n > 64 {
        return Ok(None);
    }
    // Held across the recording and the chain, as in `execute`: an alias install must not land
    // between a resolve and the submit that baked it.
    let alias_guard = be_.weight_aliases();
    let aliases = (!alias_guard.is_empty()).then_some(&*alias_guard);
    let mut guard = plan.replay.lock().expect("replay plan poisoned");
    // A recording from another alias revision baked a buffer an install replaced. Decline (no
    // step runs) and drop it, so the caller's per-token `execute` records again at the live
    // revision.
    if guard
        .as_ref()
        .is_some_and(|replay| !alias_guard.admits(replay.aliases_rev))
    {
        *guard = None;
        return Ok(None);
    }
    // A rebound buffer makes the recording stale. Decline (no step runs) and drop it, so the
    // caller's per-token `execute` rebuilds it against the new bindings.
    if guard.as_ref().is_some_and(|replay| {
        !replay_bindings_match(
            &replay.bound,
            bindings,
            &be_.shared.replay_rebound_logged,
            "execute_chain",
        )
    }) {
        *guard = None;
        return Ok(None);
    }
    // A tighter dispatch cap from `observe_forward` invalidates a tape cut under the looser cap.
    // Decline the chain (nothing has run) and drop the recording; the caller's per-token
    // `execute` records it again at the tighter segmentation.
    if guard
        .as_ref()
        .is_some_and(|replay| !submit_cap_current(replay.submit_cap, be_.decode_submit_cap()))
    {
        *guard = None;
        return Ok(None);
    }
    // Another ladder band needs another tape. Decline the chain (nothing has run) and drop the
    // recording; the caller's per-token `execute` records it again at the new depth.
    let stale_gqa = match guard.as_ref() {
        Some(replay) if !replay.gqa.is_empty() => {
            let pos = read_pos0(
                be_,
                resolve(&replay.scratch, bindings, None, replay.positions)?,
            )?;
            !gqa_current(be_, replay, kv_len_at(pos))
        }
        _ => false,
    };
    if stale_gqa {
        *guard = None;
        return Ok(None);
    }
    // Recorded under another op-tap state: record again, with the copies or without.
    if guard
        .as_ref()
        .is_some_and(|replay| crate::op_tap::stale(replay.tap.as_ref()))
    {
        *guard = None;
    }
    if guard.is_none() {
        bindings::check_bindings(be_, &plan.graph, bindings, aliases)?;
    }
    // Held until the chain below has completed (see `current_replay`). A recording made here reads
    // its first position from the positions buffer, which the caller writes before every chain.
    let _placements = current_replay(be_, &plan.graph, bindings, &mut guard, aliases)?;
    let replay = guard.as_ref().expect("current_replay left a recording");
    let (true, Some(ring)) = (replay.self_advancing, replay.ring.as_ref()) else {
        return Ok(None);
    };
    // A chain is ONE submit of `n` back-to-back decode steps, and the GPU hang watchdog is armed
    // per submit — so the chain length is bounded by the same measured budget as the forward-pass
    // splitter. DECLINE the chain (no step runs): returning None hands the caller back to its
    // per-token path for this position, and the caller's sampling stream advances only by the
    // steps a chain ran, so a seeded run's tokens do not move.
    //
    // Normally unreachable — the caller's own clamp already collapses the chain to 1 on any
    // splitting device — but the cap is re-tuned from measurement (`observe_forward`) and can flip
    // under a concurrent request between that clamp and this call.
    if n > replay.recorded.max_chain() {
        return Ok(None);
    }
    // The chunk decodes positions p0+1 ..= p0+n (params[0] = the last decoded position).
    let p0 = read_pos0(be_, replay.params.as_ref())?;
    let held = held_in_params(p0)?;
    // Cut to what the cache's pace allows in one submit; a single step needs no pace. Where it
    // allows no chain, the caller's per-token `execute` runs one step, which measures it.
    let n = match (n, replay.chain_length(be_, bindings, held, n)) {
        (1, _) => 1,
        (_, 0 | 1) => {
            be_.shared
                .chains_unpaced
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(None);
        }
        (_, fits) => fits,
    };
    // After the cut: the steps that run must fit the cache, not the ones asked for.
    check_replay_depth(held + n, replay.depth)?;
    if let Some(t) = &replay.tap {
        let ops: Vec<usize> = (0..plan.graph.ops.len()).collect();
        t.skipped(
            &ops,
            "a chained replay overwrites every step's copies but the last",
        );
    }
    replay.run(be_, bindings, n)?;
    be_.precision_log()
        .forwards_ran(u32::try_from(n).expect("a chain's length fits a u32"));
    infr_core::prof::note_untimed_replay(&be_.cfg().prof, n as u64);
    let mut rbytes = vec![0u8; 64 * 4];
    be_.download(ring.as_ref(), &mut rbytes)?;
    let ring_u32: &[u32] = bytemuck::cast_slice(&rbytes);
    let mut ids: Vec<u32> = (1..=n as u32)
        // `p0` can be the `-1i32 as u32` sentinel from `read_pos0` (no prior decode yet); the `&
        // 63` mask below is applied AFTER the add, so wrapping is the arithmetically correct sum
        // — only the non-wrapping `+` panics in debug on the sentinel.
        .map(|i| ring_u32[(p0.wrapping_add(i) & 63) as usize])
        .collect();
    if let Some(ov) = ids.iter().position(|&id| id == u32::MAX) {
        ids.truncate(ov + 1);
        // The chain ran all `n` replays on the device, advancing `replay.params` to `p0 + n`,
        // while the caller will rewind to `p0 + 1 + ov` to re-run the overflowed step on the
        // host. Drop the cached recording so the next replay call re-reads `pos_buf` and re-syncs
        // `replay.params`.
        *guard = None;
    }
    Ok(Some(ids))
}

#[cfg(test)]
thread_local! {
    /// When true on a test thread, `execute_static`'s activation arena fills each slot with quiet
    /// NaN (`0x7FC0_0000`) right after its `last_op` so any lifetime bug surfaces immediately.
    pub(super) static TEST_ACT_ARENA_JUNK_FILL: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// When `Some((target, victim))` on a test thread, `alloc_arena_scratch` plants an overlap by
    /// moving `victim`'s slot onto `target`'s offset (bypassing `verify_no_overlaps`).
    pub(super) static TEST_ACT_ARENA_PLANT_OVERLAP: std::cell::Cell<Option<(TensorId, TensorId)>> =
        const { std::cell::Cell::new(None) };
    /// When `Some((victim_scratch_id, target))` on a test thread, `plan_arena_with_fallback`
    /// plants an overlap by moving `victim_scratch_id`'s `ExtraScratchSlot` onto `target`'s
    /// offset (another `ExtraScratch` or a live `Internal` tensor), bypassing `verify_no_overlaps`.
    pub(super) static TEST_ACT_ARENA_PLANT_SCRATCH_OVERLAP:
        std::cell::Cell<Option<(u32, infr_core::graph::ArenaEntryId)>> =
        const { std::cell::Cell::new(None) };
    /// Last static execute's `(arena_hits, fallback_len)` recorded from `ScratchPool` before
    /// draining, so GPU tests can verify op-internal scratch landed in the arena.
    pub(super) static TEST_ACT_ARENA_LAST_SCRATCH_STATS:
        std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}

/// Per-forward runtime state for a planned activation arena in `execute_static`.
pub(super) struct ArenaRuntime {
    plan: infr_core::graph::ArenaPlan,
    /// Indices into `plan.slots` of the slots needing zero fill, sorted by `first_op`.
    pending_zf: Vec<usize>,
    /// Next `pending_zf` entry not yet zero-filled; entries before it have been reported.
    zf_cursor: usize,
    #[cfg(test)]
    junk_filled: Vec<bool>,
    #[cfg(test)]
    scratch_junk_filled: Vec<bool>,
}

impl ArenaRuntime {
    pub(super) fn new(plan: infr_core::graph::ArenaPlan) -> Self {
        let n = plan.slots.len();
        let mut pending_zf: Vec<usize> =
            (0..n).filter(|&i| plan.slots[i].needs_zero_fill).collect();
        pending_zf.sort_by_key(|&i| plan.slots[i].first_op);
        #[cfg(test)]
        let ns = plan.scratch_slots.len();
        Self {
            plan,
            pending_zf,
            zf_cursor: 0,
            #[cfg(test)]
            junk_filled: vec![false; n],
            #[cfg(test)]
            scratch_junk_filled: vec![false; ns],
        }
    }

    /// Zero-fill any `needs_zero_fill` slot whose lifetime starts at or before `op_idx`.
    fn zero_fill_due(
        &mut self,
        rec: &Recorder<'_>,
        scratch: &[Option<Box<dyn Buffer>>],
        op_idx: usize,
    ) {
        self.drain_zero_fill_due(op_idx, |slot| {
            if let Some(buf) = &scratch[slot.tid.0 as usize] {
                rec.zero(buf.as_ref(), slot.size / 4);
            }
        });
    }

    /// Report each pending zero-fill slot whose `first_op <= op_idx` to `on_due`, in `first_op`
    /// order, advancing the cursor so every slot is reported once while `op_idx` is monotonic.
    pub(super) fn drain_zero_fill_due(
        &mut self,
        op_idx: usize,
        mut on_due: impl FnMut(&infr_core::graph::ArenaSlot),
    ) {
        while let Some(&i) = self.pending_zf.get(self.zf_cursor) {
            let slot = &self.plan.slots[i];
            if slot.first_op > op_idx {
                break;
            }
            on_due(slot);
            self.zf_cursor += 1;
        }
    }

    /// Under `TEST_ACT_ARENA_JUNK_FILL`, poison every `Internal` and `ExtraScratch` slot whose
    /// `last_op <= covered_end` with quiet NaN (`0x7FC0_0000`) right after its last op.
    #[cfg(test)]
    fn junk_fill_dead(
        &mut self,
        rec: &Recorder<'_>,
        scratch: &[Option<Box<dyn Buffer>>],
        pool: &ScratchPool,
        covered_end: usize,
    ) {
        if !TEST_ACT_ARENA_JUNK_FILL.with(std::cell::Cell::get) {
            return;
        }
        const QUIET_NAN_BITS: u32 = 0x7FC0_0000;
        for (i, slot) in self.plan.slots.iter().enumerate() {
            if !self.junk_filled[i] && slot.last_op <= covered_end {
                if let Some(buf) = &scratch[slot.tid.0 as usize] {
                    rec.fill_word(buf.as_ref(), slot.size / 4, QUIET_NAN_BITS);
                }
                self.junk_filled[i] = true;
            }
        }
        for (i, slot) in self.plan.scratch_slots.iter().enumerate() {
            if !self.scratch_junk_filled[i] && slot.last_op <= covered_end {
                if let Some(buf) = pool.arena_slot(i) {
                    rec.fill_word(buf, slot.size / 4, QUIET_NAN_BITS);
                }
                self.scratch_junk_filled[i] = true;
            }
        }
    }
}

fn slots_overlap(a: &infr_core::graph::ArenaSlot, b: &infr_core::graph::ArenaSlot) -> bool {
    let a_end = a.offset.saturating_add(a.size);
    let b_end = b.offset.saturating_add(b.size);
    a.offset < b_end && b.offset < a_end
}

/// Unfuse fused residual adds where the fused dispatch would read an operand and write an output
/// into overlapping arena bytes (possible because `last_op == op_idx` and `first_op == op_idx + 1`
/// are disjoint in the unfused graph), or where the absorbed `Add`'s residual operand needs
/// zero-fill at `op_idx + 1`. Covers `Linear -> Add`, `MoeFfn -> Add`,
/// `MoeSharedExpertAdd -> Add` and `Add -> RmsNorm`.
pub(super) fn unfuse_arena_aliasing_adds(
    plan: &mut infr_core::fusion::FusionPlan,
    graph: &Graph,
    arena: &infr_core::graph::ArenaPlan,
) {
    let overlaps = |a: TensorId, b: TensorId| -> bool {
        matches!(
            (arena.slot_of(a), arena.slot_of(b)),
            (Some(sa), Some(sb)) if slots_overlap(sa, sb)
        )
    };
    let drop_ops: Vec<usize> = plan
        .linear_add
        .iter()
        .filter_map(|(&op_idx, &(res, dst))| {
            let Op::Linear { x, .. } = graph.ops[op_idx] else {
                return None;
            };
            let x_dst_overlap = overlaps(x, dst);
            let res_needs_zf = arena
                .slot_of(res)
                .is_some_and(|sr| sr.needs_zero_fill && sr.first_op == op_idx + 1);
            (x_dst_overlap || res_needs_zf).then_some(op_idx)
        })
        .collect();
    for op_idx in drop_ops {
        plan.linear_add.remove(&op_idx);
        plan.skip.remove(&(op_idx + 1));
    }

    // `MoeFfn + Add`: the fused epilogue writes `add_dst` at `op_idx` instead of `op_idx + 1`, and
    // reads the residual at `op_idx` instead of `op_idx + 1`.
    let drop_moe: Vec<usize> = plan
        .moe_add
        .iter()
        .filter_map(|(&op_idx, &(residual, add_dst))| {
            let op = &graph.ops[op_idx];
            if !matches!(op, Op::MoeFfn { .. }) {
                return None;
            }
            let res_needs_zf = arena
                .slot_of(residual)
                .is_some_and(|sr| sr.needs_zero_fill && sr.first_op == op_idx + 1);
            let mut reads_hit_dst = false;
            let mut residual_overlap = false;
            op.visit_io(
                |id| {
                    reads_hit_dst |= id == add_dst || overlaps(id, add_dst);
                    // The residual is read one op earlier when fused: its slot must not overlap a
                    // tensor only the MoE op reads (whose lifetime ends at `op_idx`).
                    residual_overlap |= id != residual && overlaps(id, residual);
                },
                |_| {},
            );
            let dst_overlap = reads_hit_dst || (residual != add_dst && overlaps(residual, add_dst));
            (res_needs_zf || dst_overlap || residual_overlap).then_some(op_idx)
        })
        .collect();
    for op_idx in drop_moe {
        plan.moe_add.remove(&op_idx);
        plan.skip.remove(&(op_idx + 1));
    }

    // `MoeSharedExpertAdd + Add`: same alias/zero-fill risk as `MoeFfn + Add`.
    let drop_shexp: Vec<usize> = plan
        .shared_expert_add
        .iter()
        .filter_map(|(&op_idx, &(residual, add_dst))| {
            let op = &graph.ops[op_idx];
            if !matches!(op, Op::MoeSharedExpertAdd { .. }) {
                return None;
            }
            let res_needs_zf = arena
                .slot_of(residual)
                .is_some_and(|sr| sr.needs_zero_fill && sr.first_op == op_idx + 1);
            let mut reads_hit_dst = false;
            let mut residual_overlap = false;
            op.visit_io(
                |id| {
                    reads_hit_dst |= id == add_dst || overlaps(id, add_dst);
                    residual_overlap |= id != residual && overlaps(id, residual);
                },
                |_| {},
            );
            let dst_overlap = reads_hit_dst || (residual != add_dst && overlaps(residual, add_dst));
            (res_needs_zf || dst_overlap || residual_overlap).then_some(op_idx)
        })
        .collect();
    for op_idx in drop_shexp {
        plan.shared_expert_add.remove(&op_idx);
        plan.skip.remove(&(op_idx + 1));
    }

    // `Add + RmsNorm`: the fused kernel writes `norm_dst` at `op_idx` instead of `op_idx + 1`
    // while still reading the Add's operands (`a`, `b`, `weight`) in the same dispatch.
    let drop_rms: Vec<usize> = plan
        .add_rms_norm
        .iter()
        .filter_map(|(&op_idx, &norm_idx)| {
            let (
                Op::Add {
                    a, b, dst: add_dst, ..
                },
                Some(Op::RmsNorm {
                    weight,
                    dst: norm_dst,
                    ..
                }),
            ) = (&graph.ops[op_idx], graph.ops.get(norm_idx))
            else {
                return None;
            };
            let norm_needs_zf = arena
                .slot_of(*norm_dst)
                .is_some_and(|sn| sn.needs_zero_fill && sn.first_op == op_idx + 1);
            let risk = norm_needs_zf
                || [*a, *b, *add_dst, *weight]
                    .into_iter()
                    .any(|id| overlaps(id, *norm_dst));
            risk.then_some(op_idx)
        })
        .collect();
    for op_idx in drop_rms {
        plan.add_rms_norm.remove(&op_idx);
        plan.skip.remove(&(op_idx + 1));
    }

    // `LightningIndexer + TopkMask`: the fused kernel writes the mask at `op_idx` instead of
    // `op_idx + 1`; unfuse when the mask slot overlaps an input the indexer reads there, or its
    // zero-fill lands at `op_idx + 1` after the fused write.
    let drop_idx_mask: Vec<usize> = plan
        .indexer_mask
        .iter()
        .filter_map(|(&op_idx, &mask_idx)| {
            if !matches!(&graph.ops[op_idx], Op::LightningIndexer { .. }) {
                return None;
            }
            let Op::TopkMask { dst: mask_dst, .. } = &graph.ops[mask_idx] else {
                return None;
            };
            let mask_slot = arena.slot_of(*mask_dst);
            let zf = mask_slot.is_some_and(|s| s.needs_zero_fill && s.first_op == op_idx + 1);
            let mut read_hits = false;
            graph.ops[op_idx].visit_io(
                |id| {
                    if overlaps(id, *mask_dst) {
                        read_hits = true;
                    }
                },
                |_| {},
            );
            // `lidx_scores` is op-local scratch the fused indexer also writes at `op_idx`; an arena
            // scratch slot live at `op_idx` that shares the mask's bytes aliases the mask write.
            let scratch_hit = mask_slot.is_some_and(|ms| {
                arena.scratch_slots.iter().any(|s| {
                    s.first_op <= op_idx
                        && op_idx <= s.last_op
                        && s.offset < ms.offset.saturating_add(ms.size)
                        && ms.offset < s.offset.saturating_add(s.size)
                })
            });
            (zf || read_hits || scratch_hit).then_some(op_idx)
        })
        .collect();
    for op_idx in drop_idx_mask {
        plan.indexer_mask.remove(&op_idx);
        plan.skip.remove(&(op_idx + 1));
    }
}

/// Outcome of planning the activation arena against `maxStorageBufferRange`.
#[derive(Debug)]
pub(super) enum ArenaPlanOutcome {
    /// Neither `Internal` tensors nor op-internal scratch needed any bytes.
    Empty,
    /// `Internal` tensors and op-internal `ExtraScratch` both fit in one bindable arena.
    Combined(infr_core::graph::ArenaPlan),
    /// Combined arena exceeded `maxStorageBufferRange`; `Internal`-only fits and op-internal
    /// scratch falls back to `ScratchPool::unplanned()`.
    InternalOnly(infr_core::graph::ArenaPlan),
    /// Even `Internal`-only exceeded `maxStorageBufferRange`; fall back to separate allocations.
    Separate,
}

/// Pure planning + `maxStorageBufferRange` fallback decision for [`alloc_arena_scratch`].
pub(super) fn plan_arena_with_fallback(
    graph: &Graph,
    extra: &[infr_core::graph::ExtraScratch],
) -> Result<ArenaPlanOutcome> {
    for decl in &graph.tensors {
        if matches!(decl.kind, TensorKind::Internal) {
            alloc_scratch_bytes(&decl.desc)?;
        }
    }
    let size_fn = |desc: &infr_core::tensor::TensorDesc| {
        alloc_scratch_bytes(desc)
            .expect("internal tensor dense dtype validated above")
            .next_multiple_of(4)
    };
    #[allow(unused_mut, reason = "test builds mutate the plan to plant an overlap")]
    let mut plan =
        infr_core::graph::plan_arena_with_scratch(graph, STORAGE_OFFSET_ALIGN, size_fn, extra);
    #[cfg(test)]
    let planted_tensor = TEST_ACT_ARENA_PLANT_OVERLAP.with(std::cell::Cell::get);
    #[cfg(test)]
    if let Some((target, victim)) = planted_tensor
        && let Some(target_off) = plan.slot_of(target).map(|s| s.offset)
        && let Some(slot) = plan.slots.iter_mut().find(|s| s.tid == victim)
    {
        slot.offset = target_off;
    }
    #[cfg(test)]
    let planted_scratch = TEST_ACT_ARENA_PLANT_SCRATCH_OVERLAP.with(std::cell::Cell::get);
    #[cfg(test)]
    if let Some((victim_id, target)) = planted_scratch {
        let target_off = match target {
            infr_core::graph::ArenaEntryId::Tensor(tid) => plan.slot_of(tid).map(|s| s.offset),
            infr_core::graph::ArenaEntryId::Scratch(id) => {
                plan.scratch_slot_of(id).map(|s| s.offset)
            }
        };
        if let Some(off) = target_off
            && let Some(slot) = plan.scratch_slots.iter_mut().find(|s| s.id == victim_id)
        {
            slot.offset = off;
        }
    }
    #[cfg(not(test))]
    debug_assert_eq!(plan.verify_no_overlaps(), Ok(()));
    #[cfg(test)]
    if planted_tensor.is_none() && planted_scratch.is_none() {
        debug_assert_eq!(plan.verify_no_overlaps(), Ok(()));
    }
    if plan.total_bytes == 0 {
        return Ok(ArenaPlanOutcome::Empty);
    }
    if crate::buffer::check_bindable_size(plan.total_bytes.next_multiple_of(4)).is_ok() {
        return Ok(ArenaPlanOutcome::Combined(plan));
    }
    if !extra.is_empty() {
        let internal_only = infr_core::graph::plan_arena(graph, STORAGE_OFFSET_ALIGN, size_fn);
        debug_assert_eq!(internal_only.verify_no_overlaps(), Ok(()));
        if internal_only.total_bytes == 0 {
            return Ok(ArenaPlanOutcome::Empty);
        }
        if crate::buffer::check_bindable_size(internal_only.total_bytes.next_multiple_of(4)).is_ok()
        {
            return Ok(ArenaPlanOutcome::InternalOnly(internal_only));
        }
    }
    Ok(ArenaPlanOutcome::Separate)
}

/// Allocate `Internal` tensors and planned op-internal scratch packed into one activation arena.
/// Falls back to `Internal`-only (with `ScratchPool::unplanned()`) if the combined arena exceeds
/// `maxStorageBufferRange`, and returns `Ok(None)` if `Internal`-only also exceeds it so the
/// caller can fall back to [`alloc_scratch`] on the unsplit graph.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn alloc_arena_scratch(
    be_: &VulkanBackend,
    graph: &Graph,
    extra_plan: arena_scratch::ExtraScratchPlan,
) -> Result<Option<(ScratchSet, Option<ArenaRuntime>, ScratchPool)>> {
    let (plan, planned_map) = match plan_arena_with_fallback(graph, &extra_plan.extra)? {
        ArenaPlanOutcome::Empty => {
            let scratch = (0..graph.tensors.len()).map(|_| None).collect();
            return Ok(Some((scratch, None, ScratchPool::unplanned())));
        }
        ArenaPlanOutcome::Separate => {
            return Ok(None);
        }
        ArenaPlanOutcome::InternalOnly(plan) => (plan, None),
        ArenaPlanOutcome::Combined(plan) => (plan, Some(extra_plan.planned)),
    };
    let arena_bytes = plan.total_bytes.next_multiple_of(4);
    be_.shared.live()?;
    let arena = std::sync::Arc::new(be_.make_alloc(arena_bytes, BufferUsage::Activations)?);
    let mut scratch: ScratchSet = (0..graph.tensors.len()).map(|_| None).collect();
    for slot in &plan.slots {
        let sub = crate::VkBuffer::act_sub(std::sync::Arc::clone(&arena), slot.offset, slot.size);
        scratch[slot.tid.0 as usize] = Some(Box::new(sub) as Box<dyn Buffer>);
    }
    let pool = match planned_map {
        Some(planned) => {
            let arena_slots: Vec<Box<dyn Buffer>> = plan
                .scratch_slots
                .iter()
                .map(|slot| {
                    let sub = crate::VkBuffer::act_sub(
                        std::sync::Arc::clone(&arena),
                        slot.offset,
                        slot.size,
                    );
                    Box::new(sub) as Box<dyn Buffer>
                })
                .collect();
            ScratchPool::with_arena(arena_slots, planned)
        }
        None => ScratchPool::unplanned(),
    };
    Ok(Some((scratch, Some(ArenaRuntime::new(plan)), pool)))
}

/// Per-execute static recording: allocate `Internal` scratch fresh, record every op via `lower_op`,
/// submit + wait. Used for prefill batches, every decode the replay cannot serve, and a decode it
/// could serve but is kept off (`replay = false`, a paged MoE model). The first two lower in
/// Static mode (pos as a push constant read from `positions[0]`); the last in the replay's own
/// Dynamic mode, its `params` written from that position.
///
/// With `moe.paged_decode_handoff` on and a paged MoE layer that is not wholly resident, this runs
/// one speculative forward first ([`HandoffAttempt`]): the layer's GPU hit-check skips its router
/// readback on a full hit, and a miss rolls the forward's persistent state back and reruns the
/// synchronous path. Opt-in and off by default.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn execute_static(be_: &VulkanBackend, graph: &Graph, bindings: &Bindings) -> Result<()> {
    // Before anything is allocated or recorded. The read lock is taken again below, once the
    // scratch is allocated.
    {
        let aliases = be_.weight_aliases();
        let aliases = (!aliases.is_empty()).then_some(&*aliases);
        bindings::check_bindings(be_, graph, bindings, aliases)?;
    }
    be_.note_static_execute();
    let Some(mut attempt) = prepare(be_, graph, bindings)? else {
        return execute_static_inner(be_, graph, bindings, None);
    };
    execute_static_inner(be_, graph, bindings, Some(&mut attempt))?;
    if attempt.has_miss(be_)? {
        be_.note_paged_handoff(PagedHandoffEvent::Miss);
        attempt.restore(be_, bindings)?;
        execute_static_inner(be_, graph, bindings, None)
    } else {
        be_.note_paged_handoff(PagedHandoffEvent::Hit);
        Ok(())
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn execute_static_inner(
    be_: &VulkanBackend,
    graph: &Graph,
    bindings: &Bindings,
    mut handoff: Option<&mut HandoffAttempt>,
) -> Result<()> {
    // Resident replacements for promoted paged expert banks. The read lock is taken for
    // this whole forward, which is what keeps a promotion from landing between this snapshot and
    // the paged-or-resident decision below; with no aliases — every run that never promotes — the
    // map is empty, `None` goes down, and each resolved tensor costs one branch and nothing else.
    let aliases = be_.weight_aliases();
    let aliases = if aliases.is_empty() {
        None
    } else {
        Some(&*aliases)
    };

    let plan_for = |g: &Graph| -> Result<(infr_core::fusion::FusionPlan, bool, bool)> {
        let plan = infr_core::fusion::plan_fusions(g, &fusion_cfg(be_));
        // Dense layer streaming: a streamed weight's fused Linear+Add reads its arena slot
        // address like the rest of the Linear routes, so the pair stays fused.
        let dense_paged = be_
            .dense_pager()
            .lock()
            .expect("dense pager poisoned")
            .is_some();
        // Eligibility only asks whether a `WriteKv` is absorbed by the KV-write pass, which the
        // full plan answers, so reuse `plan.skip` instead of planning the graph again.
        let is_dynamic =
            graph_decode_refusal_with_kv(g, &plan.skip, be_.tuning().kv_inline_decode).is_none();
        Ok((plan, dense_paged, is_dynamic))
    };

    let (active_graph, mut plan, dense_paged, is_dynamic, scratch, mut arena_rt, mut pool, folds) =
        if be_.tuning().memory_act_arena {
            // Split each cleanly-overwritten `Internal` tensor into a fresh SSA `TensorId` per def
            // so `plan_arena_with_scratch` gives every layer and phase its own disjoint lifetime.
            // `Input`, `Weight`, and `Output` IDs are untouched, so `bindings` stays valid.
            let ssa = graph.ssa_split_internals();
            let (plan, dense_paged, is_dynamic) = plan_for(&ssa)?;
            let folds = exl3_linear::Exl3Folds::plan(
                &ssa,
                be_.tuning().exl3_mmv_fuse_had,
                be_.cfg().kernels.vulkan.fuse_add,
                &plan.add_rms_norm,
            );
            let extra_plan = arena_scratch::collect_extra_scratch(
                be_,
                &ssa,
                &folds,
                bindings,
                aliases,
                &plan.linear_add,
                &plan.add_rms_norm,
                &plan.indexer_mask,
                &plan.skip,
                is_dynamic,
                dense_paged,
            );
            match alloc_arena_scratch(be_, &ssa, extra_plan)? {
                Some((scratch, arena_rt, pool)) => (
                    ssa,
                    plan,
                    dense_paged,
                    is_dynamic,
                    scratch,
                    arena_rt,
                    pool,
                    folds,
                ),
                None => {
                    // Separate fallback: revert to the compact original graph so `alloc_scratch`
                    // does not allocate per-layer copies of every `Internal` tensor.
                    let (plan, dense_paged, is_dynamic) = plan_for(graph)?;
                    let scratch = alloc_scratch(be_, graph)?;
                    let folds = exl3_linear::Exl3Folds::plan(
                        graph,
                        be_.tuning().exl3_mmv_fuse_had,
                        be_.cfg().kernels.vulkan.fuse_add,
                        &plan.add_rms_norm,
                    );
                    (
                        std::borrow::Cow::Borrowed(graph),
                        plan,
                        dense_paged,
                        is_dynamic,
                        scratch,
                        None,
                        ScratchPool::unplanned(),
                        folds,
                    )
                }
            }
        } else {
            let (plan, dense_paged, is_dynamic) = plan_for(graph)?;
            let scratch = alloc_scratch(be_, graph)?;
            let folds = exl3_linear::Exl3Folds::plan(
                graph,
                be_.tuning().exl3_mmv_fuse_had,
                be_.cfg().kernels.vulkan.fuse_add,
                &plan.add_rms_norm,
            );
            (
                std::borrow::Cow::Borrowed(graph),
                plan,
                dense_paged,
                is_dynamic,
                scratch,
                None,
                ScratchPool::unplanned(),
                folds,
            )
        };
    let graph: &Graph = &active_graph;

    let rope_pos = rope_positions(be_, graph, &scratch, bindings)?;

    if let Some(rt) = &arena_rt {
        unfuse_arena_aliasing_adds(&mut plan, graph, &rt.plan);
        arena_scratch::debug_check_absorbed_writes(&rt.plan, graph, &folds, &plan.skip);
    }
    let fused_moe_add = fused_moe_add_map(&plan);
    let fused_shared_expert_add = fused_shared_expert_add_map(&plan);
    let fused_mla_kv = plan.mla_kv;
    let fused_indexer_kv = plan.indexer_kv;
    let fused_rope_gain = plan.rope_gain;
    let fused_indexer_mask = plan.indexer_mask;
    let fused_kv_write = plan.kv_write;
    let fused_add = plan.linear_add;
    let fused_add_rms_norm = plan.add_rms_norm;
    let fused_rmsnorm_act_quant = plan.rmsnorm_act_quant;
    let fused_softcap = plan.softcap;
    let skip_op = plan.skip;

    // Transient buffers allocated inside the op loop (GEMM/attention/MoE scratch) must outlive the
    // recorder — hold them here so they drop only after `rec.finish()` submits.
    let mut transient: Vec<Box<dyn Buffer>> = Vec::new();

    let first = be_.recorder()?;
    let mut tap = ForwardTap::open(graph);
    // `ForwardSegments` does not own this one yet; `abort_segment` rolls back staged placements.
    let live = match live_decode_params(be_, graph, &rope_pos, is_dynamic) {
        Ok(live) => live,
        Err(e) => return Err(abort_segment(be_, Some(first), e)),
    };
    let live_pos = live.as_ref().map(|&(pos, _)| pos);
    let mode = match &live {
        Some((_, params)) => RopeMode::Dynamic(params.as_ref()),
        None => RopeMode::Static(&rope_pos),
    };
    if let Some(h) = handoff.as_deref_mut()
        && let Err(e) =
            h.record_snapshots(be_, graph, bindings, &first, live_pos.map(|p| p as usize))
    {
        return Err(abort_segment(be_, Some(first), e));
    }
    let handoff_ref: Option<&HandoffAttempt> = handoff.as_deref();
    let mut dyn_args: Vec<DynAttnCtx> = Vec::new();
    let mut mmv_memo: Option<MmvMemo> = None;

    // ── submit splitter ───────────────────────────────────────────────────────────────────────
    // The GPU hang watchdog is armed per SUBMIT, so recording the whole forward into ONE command
    // buffer makes the whole forward one indivisible watchdog job. That is fine on a discrete GPU
    // (tens of ms) and fatal on a slow integrated one, where a Qwen3-8B prefill chunk is ~2.05 s
    // of GPU against a device that kills a job at ~2.06 s. The dispatch cap (0 = unlimited, the
    // discrete default) bounds the dispatches per command buffer; segments are submitted WITHOUT
    // waiting and run back-to-back on the queue, so the GPU sees the same uninterrupted stream of
    // work — only the watchdog's view changes, from one long job to several short ones.
    let phase = crate::pacing::Phase::of(graph);
    // The splitter's second bound is the estimated GPU time recorded into the segment
    // (`crate::work`). Of a single-token forward's ops only latent attention carries an estimate.
    let limits = forward_limits(be_, phase == crate::pacing::Phase::Decode);
    // The early cut (`EarlySubmit`) reuses the splitter's submit-and-continue
    // (`ForwardSegments::cut_if_due`), so its segments are pipelined, windowed and timed exactly
    // like the watchdog's, and `crate::segment_cut` checks the splitter's bounds first, so it only
    // ever adds cuts.
    let early = early_submit(be_, be_.moe_paged() || dense_paged);
    let clock = be_.forward_clock();
    // Not a forward ([`is_forward`]): no fill was asked for and one dispatch says nothing about how
    // many fit in a submit, so it neither ends a pager forward nor feeds the splitter.
    let forward = is_forward(graph);
    // Declared after every local the GPU reads: see `ForwardSegments`.
    let mut segments = ForwardSegments::new(be_, first, limits, early);
    let mut lowering = StaticLowering {
        be_,
        graph,
        folds: &folds,
        scratch: &scratch,
        bindings,
        aliases,
        dense_paged,
        fused_kv_write: &fused_kv_write,
        fused_add: &fused_add,
        fused_add_rms_norm: &fused_add_rms_norm,
        fused_rmsnorm_act_quant: &fused_rmsnorm_act_quant,
        fused_moe_add: &fused_moe_add,
        fused_shared_expert_add: &fused_shared_expert_add,
        fused_mla_kv: &fused_mla_kv,
        fused_indexer_kv: &fused_indexer_kv,
        fused_rope_gain: &fused_rope_gain,
        fused_indexer_mask: &fused_indexer_mask,
        fused_softcap: &fused_softcap,
        mode: &mode,
        live_kv_len: live_pos.map_or(0, kv_len_at),
        tap: &mut tap,
        transient: &mut transient,
        dyn_args: &mut dyn_args,
        pool: &mut pool,
        mmv_memo: &mut mmv_memo,
        handoff: handoff_ref,
    };
    // Graph order with the fused-away indices elided — the shared walk definition
    // (`infr_core::exec::live_ops`). Only the WALK is shared: everything between ops below (the
    // submit splitter, the shutdown poll, the paged-MoE hand-off, the dense-streaming stage) is
    // device-specific and stays with this path, which keeps its own loop body rather than an
    // `OpDispatch`.
    //
    // The op `lower_e2b_gate` folded into the one before it, in a replay-mode walk: `live_ops`
    // borrows the skip set for the whole walk, so the fold is held here rather than added to it.
    let mut fused_away: Option<usize> = None;
    for (op_idx, op) in infr_core::exec::live_ops(&graph.ops, &skip_op) {
        if fused_away == Some(op_idx) {
            continue;
        }
        precision_begin(
            be_.precision_log(),
            graph,
            op_idx,
            &fused_kv_write,
            &fused_mla_kv,
            &fused_indexer_kv,
        );
        // A recording that has failed is given up here, before the next op is staged or lowered,
        // and before the shutdown poll: a failure is never reported as a shutdown.
        if let Some(Err(e)) = segments.rec.as_ref().map(Recorder::take_failure) {
            return Err(abort_segment(be_, segments.rec.take(), e));
        }
        // ── shutdown (SIGINT/SIGTERM) ─────────────────────────────────────────────────────────
        // Polled HERE — at the op/submit boundary INSIDE the forward — and not merely between
        // tokens, because on the devices that split (§ the splitter above) a single forward is
        // tens of seconds of GPU: a token-boundary-only check would make Ctrl-C during an iGPU
        // prefill sit for a whole forward before it took effect, which is exactly the window in
        // which a impatient second signal (or a `timeout` SIGKILL) kills the process mid-submit
        // and wedges the device. Stopping at an op boundary bounds the wait by ONE segment.
        if shutdown_requested() {
            segments.abandon()?;
            return Err(Error::Aborted);
        }
        segments.cut_if_due()?;
        if let Some(rt) = &mut arena_rt {
            let rec = segments
                .rec
                .as_ref()
                .expect("segment always Some between ops");
            rt.zero_fill_due(rec, &scratch, op_idx);
        }
        // Every error of an op goes through `abort_segment` so `forget_staged` rolls back any
        // pager placements recorded into the partial segment before `discard` frees it.
        let mut covered_end = op_idx;
        lowering.pool.set_op(op_idx);
        match lowering.record_op(op_idx, op, &mut segments.rec, &mut segments.stream) {
            Ok(Folded::Nothing) => {}
            Ok(Folded::NextOp) => {
                fused_away = Some(op_idx + 1);
                covered_end = op_idx + 1;
            }
            Err(e) => return Err(abort_segment(be_, segments.rec.take(), e)),
        }
        #[cfg(test)]
        if let Some(rt) = &mut arena_rt {
            if let Some(kv) = fused_kv_write.get(&op_idx) {
                covered_end = covered_end.max(kv.write_op(op_idx));
            }
            if fused_add.contains_key(&op_idx)
                || fused_add_rms_norm.contains_key(&op_idx)
                || fused_rmsnorm_act_quant.contains_key(&op_idx)
                || fused_moe_add.contains_key(&op_idx)
                || fused_shared_expert_add.contains_key(&op_idx)
                || fused_softcap.contains_key(&op_idx)
            {
                covered_end = covered_end.max(op_idx + 1);
            }
            let rec = segments
                .rec
                .as_ref()
                .expect("segment always Some between ops");
            rt.junk_fill_dead(rec, &scratch, lowering.pool, covered_end);
        }
        #[cfg(not(test))]
        let _ = covered_end;
    }
    be_.precision_end();
    for c in dyn_args.drain(..) {
        transient.extend([c.args, c.pm, c.pl, c.pacc]);
    }
    #[cfg(test)]
    TEST_ACT_ARENA_LAST_SCRATCH_STATS
        .with(|c| c.set(Some((pool.arena_hits(), pool.fallback_len()))));
    pool.drain_into(&mut transient);
    let (last_serial, submitted_dispatches) = segments.finish()?;
    if let Some(t) = &tap {
        t.collect(be_, live_pos)?;
    }
    if forward {
        end_forward(be_, clock, last_serial, submitted_dispatches, phase);
    }
    Ok(())
}

/// The position each `positions` tensor a RoPE op names starts at. The static
/// `qk_norm_rope`/`rope` kernels take a scalar `rope_pos`, but the IR carries a `positions` i32
/// tensor. Read `positions[0]` (decode rows=1, or the start of a consecutive-prefill run) up front
/// — `read_pos0` reads host-visible (mapped) positions directly (the seam always binds Staging
/// there) and only falls back to the syncing `download` (a one-shot submit + wait) for a
/// device-local buffer.
fn rope_positions(
    be_: &VulkanBackend,
    graph: &Graph,
    scratch: &[Option<Box<dyn Buffer>>],
    bindings: &Bindings,
) -> Result<HashMap<(u32, u32), StaticRopePos>> {
    let mut rope_pos: HashMap<(u32, u32), StaticRopePos> = HashMap::new();
    for op in &graph.ops {
        let key = match op {
            Op::Rope {
                positions, rows, ..
            }
            | Op::QkNormRope {
                positions, rows, ..
            } => Some((*positions, *rows)),
            _ => None,
        };
        if let Some((pid, rows)) = key
            && let std::collections::hash_map::Entry::Vacant(e) = rope_pos.entry((pid.0, rows))
        {
            e.insert(read_rope_pos(
                be_,
                resolve(scratch, bindings, None, pid)?,
                rows as usize,
            )?);
        }
    }
    Ok(rope_pos)
}

#[cfg(test)]
thread_local! {
    /// The error [`live_decode_params`] returns on this test thread in place of allocating its
    /// `params`, so a test can fail that one allocation and none before it.
    pub(super) static TEST_LIVE_PARAMS_FAILURE: std::cell::Cell<Option<&'static str>> =
        const { std::cell::Cell::new(None) };
}

/// The position and `params` buffer of a decode that takes the replay's own lowering here, `None`
/// for any other graph. `is_dynamic` is the caller's `graph_decode_refusal_with_kv` verdict
/// (`None` means dynamic), already computed against the active graph's fusion plan. A decode the
/// replay could serve, run by `execute_static` because the `replay` knob is off or a pager forbids
/// replay, is executed once with `params` set from the host as the replay's host fallback sets
/// them. The static `rope`/`store`/`attention` builds are only reassociation-equivalent to the
/// `_dyn` ones, so without this the decode's bits would depend on which path ran it (a paged MoE
/// model's on its VRAM headroom).
fn live_decode_params(
    be_: &VulkanBackend,
    graph: &Graph,
    rope_pos: &HashMap<(u32, u32), StaticRopePos>,
    is_dynamic: bool,
) -> Result<Option<(u32, Box<dyn Buffer>)>> {
    if !is_dynamic {
        return Ok(None);
    }
    // The first positions tensor in graph order, as the replay takes it.
    let pos = graph
        .ops
        .iter()
        .find_map(|op| match op {
            Op::QkNormRope {
                positions, rows, ..
            }
            | Op::Rope {
                positions, rows, ..
            } => rope_pos.get(&(positions.0, *rows)).map(|p| p.base),
            _ => None,
        })
        .ok_or_else(|| be("vulkan adapter: a replayable decode has no positions tensor"))?
        as u32;
    // The replay's own kernels, run once: held to the same positions.
    check_replay_depth(held_through(pos)?, replay_depth(graph))?;
    #[cfg(test)]
    if let Some(why) = TEST_LIVE_PARAMS_FAILURE.with(std::cell::Cell::get) {
        return Err(be(why));
    }
    let params = be_.alloc(8, BufferUsage::Staging)?;
    let mut pbytes = [0u8; 8];
    pbytes[0..4].copy_from_slice(&pos.to_le_bytes());
    pbytes[4..8].copy_from_slice(&(pos + 1).to_le_bytes());
    be_.upload(params.as_ref(), &pbytes)?;
    Ok(Some((pos, params)))
}

/// The segments of one static forward: the recorder being filled, what cuts it, and what has been
/// submitted of the forward and not yet waited.
///
/// DROP ORDER. A submitted segment holds command buffers and descriptor pools the GPU is still
/// using, over buffers the forward owns (its transient and pooled scratch, the live `params`, the
/// `Internal` scratch), and it waits for its fence when dropped. So on every exit this must be
/// dropped before those buffers: declare it after them (locals drop last-declared first). Its own
/// fields drop first to last, the window, then the paged stream's segments, then the recorder.
struct ForwardSegments<'a> {
    be_: &'a VulkanBackend,
    /// Submitted-but-unwaited segments of this forward's own cuts, oldest first.
    window: InFlight<crate::recorder::PendingSegment>,
    /// The paged paths' staging cursors and the segments their rotations submitted.
    stream: PagedStream,
    /// The open recorder. An `Option` because a PAGED `MoeFfn` op may hand the ambient segment off
    /// mid-graph: `execute_paged_moe` records the whole MoE op INLINE into it on the no-readback
    /// paths, and only rotates (pipelined `finish_nowait`, ring-half backpressure) or blocks (the
    /// small-m split's router readback) when residency actually demands it — see `PagedStream`'s
    /// doc. A non-paged graph (the overwhelming common case) never touches any of this: only
    /// `Self::cut_if_due` replaces its recorder. `None` once a failed step has consumed it.
    rec: Option<Recorder<'a>>,
    limits: SegmentLimits,
    early: EarlySubmit,
    /// Dispatches in the segments `Self::cut_if_due` submitted.
    submitted_dispatches: usize,
}

impl<'a> ForwardSegments<'a> {
    fn new(
        be_: &'a VulkanBackend,
        first: Recorder<'a>,
        limits: SegmentLimits,
        early: EarlySubmit,
    ) -> Self {
        Self {
            be_,
            window: InFlight::default(),
            stream: PagedStream::default(),
            rec: Some(first),
            limits,
            early,
            submitted_dispatches: 0,
        }
    }

    /// Close and submit the open segment if a bound says so, and go on in a fresh one.
    ///
    /// Split BETWEEN ops, never inside one: a single op can lower to several dispatches that share
    /// transient scratch, and the hazard tracking that orders them is per-recorder. Crossing the
    /// cap, or the early-submit count, therefore closes the segment at the next op boundary. A
    /// failure leaves no open recorder.
    fn cut_if_due(&mut self) -> Result<()> {
        let cut = self.rec.as_ref().and_then(|r| {
            let early = self.early.threshold(r.serial());
            self.limits.cut(r.dispatches(), r.work_ns(), early)
        });
        let Some(cut) = cut else {
            return Ok(());
        };
        self.be_.note_segment_cut(cut);
        close_and_continue(self.be_, &mut self.rec, |seg| {
            self.submitted_dispatches += seg.dispatches();
            if let Some(old) = self.window.push(seg) {
                old.wait()?;
            }
            Ok(())
        })?;
        self.early.cut(
            self.rec
                .as_ref()
                .expect("segment always Some between ops")
                .serial(),
        );
        Ok(())
    }

    /// Stop the forward on a shutdown request.
    ///
    /// A submitted command buffer CANNOT be cancelled, so this is a "stop recording", never a
    /// "stop waiting". Two halves:
    ///   * the segment being RECORDED right now is not submitted at all — `discard` frees it
    ///     (its dispatches are waste: this forward is being abandoned, and handing the driver
    ///     more work is the last thing we want while trying to stop);
    ///   * everything ALREADY submitted is drained to its fence, exactly as the success path
    ///     does. That is the irreducible part of the wait, and it is why the in-flight window
    ///     (`MAX_INFLIGHT`) is the real latency bound.
    fn abandon(mut self) -> Result<()> {
        let partial = self.rec.take().expect("segment always Some between ops");
        discard_segment(self.be_, partial).map_err(|e| be(e.to_string()))?;
        for seg in self.window {
            seg.wait()?;
        }
        self.stream.drain()
    }

    /// Submit the last segment and wait for the whole forward; returns that segment's recording
    /// serial and the forward's dispatch count.
    fn finish(mut self) -> Result<(u64, usize)> {
        let last = self.rec.take().expect("segment always Some at loop end");
        let dispatches = self.submitted_dispatches + last.total_dispatches();
        let last_serial = last.serial();
        submit_wait(self.be_, last)?;
        // The blocking finish above waited for the last segment's own fence; waiting each
        // pipelined segment's fence here completes the forward and releases their command buffers
        // (every buffer they referenced outlives this call: pooled scratch in the forward's
        // transients, ring/tape/arenas on the session).
        for seg in self.window {
            seg.wait()?;
        }
        self.stream.drain()?;
        Ok((last_serial, dispatches))
    }
}

/// Whether recording an op also covered the one after it.
enum Folded {
    Nothing,
    /// [`lower_e2b_gate`] folded the next op into this one.
    NextOp,
}

/// What `execute_static` lowers each op of its walk against. The buffers it fills are borrowed, so
/// they stay the forward's own locals (see `ForwardSegments` on why their place matters). `'be` is
/// the backend's own lifetime, which the recorders share; `'a` is that of the borrowed locals.
pub(super) struct StaticLowering<'be, 'a> {
    be_: &'be VulkanBackend,
    graph: &'a Graph,
    pub(super) folds: &'a exl3_linear::Exl3Folds,
    scratch: &'a [Option<Box<dyn Buffer>>],
    bindings: &'a Bindings<'a>,
    aliases: Option<&'a crate::pager::WeightAliases>,
    dense_paged: bool,
    pub(super) fused_kv_write: &'a HashMap<usize, infr_core::fusion::KvWrite>,
    pub(super) fused_add: &'a HashMap<usize, (TensorId, TensorId)>,
    pub(super) fused_add_rms_norm: &'a HashMap<usize, usize>,
    pub(super) fused_rmsnorm_act_quant: &'a HashMap<usize, usize>,
    pub(super) fused_moe_add: &'a HashMap<usize, FusedMoeAdd>,
    pub(super) fused_shared_expert_add: &'a HashMap<usize, FusedMoeAdd>,
    pub(super) fused_mla_kv: &'a HashMap<usize, infr_core::fusion::MlaKvNormRope>,
    pub(super) fused_indexer_kv: &'a HashMap<usize, infr_core::fusion::IndexerKvWrite>,
    pub(super) fused_rope_gain: &'a HashMap<usize, usize>,
    pub(super) fused_indexer_mask: &'a HashMap<usize, usize>,
    /// `Linear` op indices with an absorbed in-place `Op::Softcap`.
    pub(super) fused_softcap: &'a HashMap<usize, (TensorId, f32)>,
    mode: &'a RopeMode<'a>,
    live_kv_len: usize,
    tap: &'a mut Option<ForwardTap>,
    transient: &'a mut Vec<Box<dyn Buffer>>,
    dyn_args: &'a mut Vec<DynAttnCtx>,
    pool: &'a mut ScratchPool,
    mmv_memo: &'a mut Option<MmvMemo>,
    handoff: Option<&'a HandoffAttempt>,
}

impl<'be> StaticLowering<'be, '_> {
    /// Record one op into the ambient segment: by the replay's e2b fusion, the paged-MoE path, the
    /// dense-streaming path or the ordinary `lower_op`. On an error the caller discards whatever
    /// recorder `rec` still holds.
    fn record_op(
        &mut self,
        op_idx: usize,
        op: &Op,
        rec: &mut Option<Recorder<'be>>,
        stream: &mut PagedStream,
    ) -> Result<Folded> {
        let be_ = self.be_;
        if matches!(self.mode, RopeMode::Dynamic(_)) {
            let streamed = self.streamed_weight(op)?.is_some();
            let segment = rec.as_ref().expect("segment always Some between ops");
            if lower_e2b_gate(
                self.graph,
                op_idx,
                op,
                segment,
                self.scratch,
                self.bindings,
                streamed,
                self.aliases,
            )? {
                if let Some(t) = &self.tap {
                    t.skipped(&[op_idx, op_idx + 1], "fused into e2b_gate");
                }
                return Ok(Folded::NextOp);
            }
        }
        if self.is_paged_moe(op)? {
            if let Some(t) = &self.tap {
                if self.fused_moe_add.contains_key(&op_idx) {
                    t.skipped(&[op_idx, op_idx + 1], "a paged MoeFfn");
                } else {
                    t.skipped(&[op_idx], "a paged MoeFfn");
                }
            }
            execute_paged_moe(
                be_,
                self.graph,
                op,
                self.scratch,
                self.bindings,
                self.pool,
                rec,
                stream,
                self.fused_moe_add.get(&op_idx).copied(),
                self.handoff,
                op_idx,
            )?;
            return Ok(Folded::Nothing);
        }
        // Dense layer streaming: a `Op::Linear` whose weight buffer is a registered streamed
        // block stages its residency (recorded ring→arena copy, pipelined via the same
        // `PagedStream` rotation the MoE path uses — the CPU's memcpys for later layers overlap
        // the GPU's execution of already-submitted segments), then lowers through the ORDINARY
        // Linear arm with the pool arena + slot element base substituted for the placeholder
        // (see `LowerCtx::wsub`). No readbacks anywhere: layer order is deterministic,
        // so every miss is known the moment the op is reached.
        let fusions = self.tap_fusions();
        if self.dense_paged
            && let Some(wid) = self.streamed_weight(op)?
        {
            if let Some(t) = &self.tap {
                fusions.skip_unit(t, op_idx, "a streamed weight");
            }
            let arena_addr = stage_dense_linear(be_, rec, stream, wid)?;
            let segment = rec.as_ref().expect("segment always Some between ops");
            self.lower(op_idx, op, segment, Some(arena_addr))?;
            return Ok(Folded::Nothing);
        }
        let segment = rec.as_ref().expect("segment always Some between ops");
        let (scratch, bindings, aliases) = (self.scratch, self.bindings, self.aliases);
        let buffer = |id| resolve(scratch, bindings, aliases, id);
        crate::op_tap::before(self.tap, be_, segment, || fusions.unit(op_idx), buffer)?;
        self.lower(op_idx, op, segment, None)?;
        if let Some(t) = self.tap {
            t.after(segment, buffer)?;
        }
        Ok(Folded::Nothing)
    }

    /// The pager identity of `op`'s weight when `op` is a `Linear` whose weight the dense pager
    /// streams.
    fn streamed_weight(&self, op: &Op) -> Result<Option<usize>> {
        if !self.dense_paged {
            return Ok(None);
        }
        let Op::Linear { weight, .. } = op else {
            return Ok(None);
        };
        let weight = resolve(self.scratch, self.bindings, self.aliases, *weight)?;
        let wid = crate::pager::buffer_identity(weight);
        let streamed = self
            .be_
            .dense_pager()
            .lock()
            .expect("dense pager poisoned")
            .as_ref()
            .is_some_and(|s| s.is_streamed(wid));
        Ok(streamed.then_some(wid))
    }

    /// Whether `op` is a `MoeFfn` whose experts are paged.
    fn is_paged_moe(&self, op: &Op) -> Result<bool> {
        let Op::MoeFfn { gate_exps, .. } = op else {
            return Ok(false);
        };
        // Resolved WITHOUT the aliases: both checks below name the buffer the model BOUND
        // (the placeholder), which is what the pager registers and what the alias map is
        // keyed by. The resident arm resolves it again, through the aliases, when it lowers.
        let gbuf = resolve(self.scratch, self.bindings, None, *gate_exps)?;
        let gate_id = crate::pager::buffer_identity(gbuf);
        // An alias is checked FIRST: a promoted layer's bytes are in the resident buffer, so
        // the paged arm must never run for it — even in the window between the alias going in
        // and the layer being unregistered (see `promote_moe_layer`).
        let aliased = self.aliases.is_some_and(|a| a.get(gate_id).is_some());
        let paged = !aliased
            && self
                .be_
                .moe_pager()
                .lock()
                .expect("moe pager poisoned")
                .as_ref()
                .is_some_and(|s| s.is_paged(crate::pager::Role::Gate, gate_id));
        Ok(paged)
    }

    /// Lower `op` into `rec` with `lower_op`; `wsub` stands in for a streamed weight (see
    /// `LowerCtx::wsub`).
    fn lower(
        &mut self,
        op_idx: usize,
        op: &Op,
        rec: &Recorder<'_>,
        wsub: Option<u64>,
    ) -> Result<()> {
        lower_op(
            LowerCtx {
                be_: self.be_,
                graph: self.graph,
                folds: self.folds,
                op_idx,
                rec,
                scratch: self.scratch,
                bindings: self.bindings,
                fused_kv_write: self.fused_kv_write,
                fused_add: self.fused_add,
                fused_add_rms_norm: self.fused_add_rms_norm,
                fused_rmsnorm_act_quant: self.fused_rmsnorm_act_quant,
                fused_moe_add: self.fused_moe_add,
                fused_shared_expert_add: self.fused_shared_expert_add,
                fused_mla_kv: self.fused_mla_kv,
                fused_indexer_kv: self.fused_indexer_kv,
                fused_rope_gain: self.fused_rope_gain,
                fused_indexer_mask: self.fused_indexer_mask,
                fused_softcap: self.fused_softcap,
                mode: self.mode,
                live_kv_len: self.live_kv_len,
                transient: self.transient,
                dyn_args: self.dyn_args,
                pool: self.pool,
                mmv_memo: self.mmv_memo,
                wsub,
                aliases: self.aliases,
            },
            op,
        )
    }
}

/// The end of a forward whose segments have all been waited for, `last_serial` the newest
/// recording's: the MoE pager's end-of-forward step, then the splitter's feedback from `clock`.
fn end_forward(
    be_: &VulkanBackend,
    clock: crate::ForwardClock,
    last_serial: u64,
    dispatches: usize,
    phase: crate::pacing::Phase,
) {
    if be_.moe_paged() {
        // The session's lock is released at the end of this statement.
        let stopped = be_
            .moe_pager()
            .lock()
            .expect("moe pager poisoned")
            .as_mut()
            .map(|sess| {
                // Every segment up to `last_serial` has been waited, so every recording has completed.
                sess.fills_copied(last_serial);
                sess.end_forward()
            });
        // Stopping the reader waits for its read in progress: outside the lock, so no other
        // forward waits too.
        drop(stopped);
    }
    // Feed this forward back into the splitter: `finish` waited the last segment and every segment
    // has been waited, so each one's GPU interval is in the clock's sum. See `ForwardClock` for
    // why that, and not this forward's wall time, is what the watchdog bound is judged by.
    clock.observe(be_, dispatches, phase);
}

/// The early submit of a static forward: a paged one's from `paging.early_submit_dispatches`, a
/// resident one's from `submit.early_dispatches`.
fn early_submit(be_: &VulkanBackend, paged: bool) -> EarlySubmit {
    if paged {
        return EarlySubmit::doubling(be_.cfg().paging.early_submit_dispatches);
    }
    // A profiled recording's `finish_nowait` blocks until the GPU is done, so a cut would only
    // put a wait in the middle of the forward.
    let prof = &be_.cfg().prof;
    let profiled = prof.stages || infr_core::prof::enabled(prof);
    EarlySubmit::once(if profiled {
        0
    } else {
        be_.tuning().submit_early_dispatches
    })
}

/// When a static forward closes its open segment early and submits it, so the GPU starts on it
/// while the host records the rest. As one command buffer the GPU idles until the host has
/// recorded the whole forward. Every cut costs a submit, a fence, a segment timestamp pair and a
/// full `seed_barrier`. A count of `0` is off.
pub(super) enum EarlySubmit {
    /// A resident forward: one cut, once the open segment holds `at` dispatches, and none after
    /// a cut between ops, which has the GPU started already. A cut the work bound makes inside an
    /// op (`Recorder::rollover`) does not reach here, so an early cut can still follow one, which
    /// is harmless. A forward is short enough that later cuts gain nothing, and the third submit
    /// of a doubling cadence fills the in-flight window (`InFlight`), which blocks the host.
    Once { at: usize },
    /// A paged forward. It is re-recorded every token and waits on its pager, and cutting at a
    /// fixed count lost to this cadence on the RX 7900 XTX (`docs/internals/disk-streaming.md`,
    /// "The paged MoE decode step"). So the threshold starts at `first` and doubles at every cut:
    /// the GPU starts after the first few dispatches, and each segment runs long enough to hide
    /// the recording of the next.
    ///
    /// The paging paths also replace the open recorder themselves, and the cadence starts over
    /// from `first` after either. A paged MoE layer that drains the queue for its router
    /// readback (`sync_stream`) leaves the GPU idle, so starting over is what the cadence is for.
    /// A staging-ring rotation (`rotate_stream`) submits without waiting and leaves the GPU busy,
    /// but carrying the cadence on across one instead was measured slower on an evicting paged
    /// MoE decode (same plan section), so it starts over there too. A forward therefore takes a
    /// logarithmic number of early cuts between two such replacements, not in all.
    Doubling {
        /// The configured first threshold.
        first: usize,
        /// The open segment's threshold.
        next: usize,
        /// Serial of the recorder the last cut opened ([`Recorder::serial`]); any other open
        /// recorder was opened by the paging paths (`sync_stream`, `rotate_stream`).
        opened: Option<u64>,
    },
}

impl EarlySubmit {
    /// A resident forward's single cut at `at` dispatches.
    pub(super) fn once(at: usize) -> Self {
        Self::Once { at }
    }

    /// A paged forward's cadence, starting at `first` dispatches.
    pub(super) fn doubling(first: usize) -> Self {
        Self::Doubling {
            first,
            next: first,
            opened: None,
        }
    }

    /// The dispatch count at which the open recorder `serial` is cut (`0` = never).
    pub(super) fn threshold(&mut self, serial: u64) -> usize {
        match self {
            Self::Once { at } => *at,
            Self::Doubling {
                first,
                next,
                opened,
            } => {
                if *opened != Some(serial) {
                    *next = *first;
                }
                *next
            }
        }
    }

    /// A segment was cut, for whatever cause, and `fresh_serial` opened in its place.
    pub(super) fn cut(&mut self, fresh_serial: u64) {
        match self {
            Self::Once { at } => *at = 0,
            Self::Doubling { next, opened, .. } => {
                *next = next.saturating_mul(2);
                *opened = Some(fresh_serial);
            }
        }
    }
}
