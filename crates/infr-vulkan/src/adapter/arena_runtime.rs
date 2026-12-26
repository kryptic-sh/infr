//! The activation arena of a static execute.

use super::arena_deaths::SlotDeaths;
use super::*;
use ash::vk::Handle;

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
    pub(super) plan: infr_core::graph::ArenaPlan,
    /// Indices into `plan.slots` of the slots needing zero fill, sorted by `first_op`.
    pending_zf: Vec<usize>,
    /// Next `pending_zf` entry not yet zero-filled; entries before it have been reported.
    zf_cursor: usize,
    /// The slots the precision log has yet to forget; none while it is off.
    pub(super) deaths: SlotDeaths,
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
            deaths: SlotDeaths::default(),
            #[cfg(test)]
            junk_filled: vec![false; n],
            #[cfg(test)]
            scratch_junk_filled: vec![false; ns],
        }
    }

    /// Zero-fill any `needs_zero_fill` slot whose lifetime starts at or before `op_idx`.
    pub(super) fn zero_fill_due(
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
    pub(super) fn junk_fill_dead(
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
pub(super) fn alloc_arena_scratch(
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
    let mut runtime = ArenaRuntime::new(plan);
    if be_.precision_log().on() {
        runtime.deaths = SlotDeaths::of(&runtime.plan, arena.buffer.as_raw());
    }
    Ok(Some((scratch, Some(runtime), pool)))
}
