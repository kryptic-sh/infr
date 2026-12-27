//! Backend-neutral activation arena planner over a [`Graph`].
//!
//! Computes inclusive op-index lifetimes `[first_op, last_op]` for every used
//! [`TensorKind::Internal`] tensor (plus optional op-scoped scratch buffers), detects any
//! `Internal` tensor read before a clean full write as needing zero-fill, and assigns aligned byte
//! offsets in one contiguous arena via size-descending first-fit placement.
//! [`ArenaPlan::live_lower_bound`] works out the simultaneously-live lower bound on request.

use super::{Graph, Op, TensorKind};
use crate::tensor::{TensorDesc, TensorId};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::HashSet;

/// Placement of one used [`TensorKind::Internal`] tensor inside an [`ArenaPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaSlot {
    /// Graph tensor handle.
    pub tid: TensorId,
    /// Byte offset from the start of the arena (a multiple of [`ArenaPlan::alignment`]).
    pub offset: usize,
    /// Requested byte size returned by the caller's sizing function.
    pub size: usize,
    /// First op index that reads or writes this tensor (inclusive).
    pub first_op: usize,
    /// Last op index that reads or writes this tensor (inclusive).
    pub last_op: usize,
    /// True if any op reads this tensor before it has been cleanly overwritten in full.
    pub needs_zero_fill: bool,
}

/// Caller-supplied op-scoped scratch requirement to pack into the same arena as `Internal`
/// tensors (for example, per-op transient scratch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtraScratch {
    /// Caller-chosen identifier returned in [`ExtraScratchSlot::id`].
    pub id: u32,
    /// Byte size required for this scratch buffer.
    pub size: usize,
    /// First op index where this scratch is live (inclusive).
    pub first_op: usize,
    /// Last op index where this scratch is live (inclusive).
    pub last_op: usize,
}

/// Placement of one [`ExtraScratch`] buffer inside an [`ArenaPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtraScratchSlot {
    /// Caller-chosen identifier copied from [`ExtraScratch::id`].
    pub id: u32,
    /// Byte offset from the start of the arena (a multiple of [`ArenaPlan::alignment`]).
    pub offset: usize,
    /// Byte size copied from [`ExtraScratch::size`].
    pub size: usize,
    /// First op index where this scratch is live (inclusive).
    pub first_op: usize,
    /// Last op index where this scratch is live (inclusive).
    pub last_op: usize,
}

/// Identifies which entry in an [`ArenaPlan`] an [`ArenaOverlapError`] refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaEntryId {
    /// A graph [`TensorKind::Internal`] tensor.
    Tensor(TensorId),
    /// An op-scoped [`ExtraScratch`] buffer.
    Scratch(u32),
}

/// Snapshot of one placed arena entry reported in [`ArenaOverlapError`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaEntry {
    /// Which tensor or scratch entry this is.
    pub id: ArenaEntryId,
    /// Byte offset from the start of the arena.
    pub offset: usize,
    /// Byte size of the entry.
    pub size: usize,
    /// First op index where the entry is live (inclusive).
    pub first_op: usize,
    /// Last op index where the entry is live (inclusive).
    pub last_op: usize,
}

/// Invariant violation detected by [`ArenaPlan::verify_no_overlaps`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ArenaOverlapError {
    /// Two entries whose op intervals intersect overlap in arena bytes.
    #[error(
        "arena overlap: {:?} (ops {}..={}, bytes {}..{}) overlaps {:?} (ops {}..={}, bytes {}..{})",
        a.id,
        a.first_op,
        a.last_op,
        a.offset,
        a.offset.saturating_add(a.size),
        b.id,
        b.first_op,
        b.last_op,
        b.offset,
        b.offset.saturating_add(b.size)
    )]
    Overlap {
        /// First conflicting entry.
        a: ArenaEntry,
        /// Second conflicting entry.
        b: ArenaEntry,
    },
    /// An entry's byte offset is not a multiple of the plan's alignment.
    #[error(
        "arena entry {:?} offset {} is not aligned to {}",
        entry.id,
        entry.offset,
        alignment
    )]
    Misaligned {
        /// The misaligned entry.
        entry: ArenaEntry,
        /// Required power-of-two byte alignment.
        alignment: usize,
    },
    /// An entry's byte range extends past [`ArenaPlan::total_bytes`].
    #[error(
        "arena entry {:?} range {}..{} exceeds total_bytes {}",
        entry.id,
        entry.offset,
        entry.offset.saturating_add(entry.size),
        total_bytes
    )]
    OutOfBounds {
        /// The out-of-bounds entry.
        entry: ArenaEntry,
        /// Total planned arena size in bytes.
        total_bytes: usize,
    },
    /// An entry has `first_op > last_op`.
    #[error(
        "arena entry {:?} has inverted op interval {}..={}",
        entry.id,
        entry.first_op,
        entry.last_op
    )]
    InvalidInterval {
        /// The entry with an inverted interval.
        entry: ArenaEntry,
    },
    /// The plan's alignment is zero or not a power of two.
    #[error("arena alignment {alignment} is not a positive power of two")]
    InvalidAlignment {
        /// The invalid alignment value.
        alignment: usize,
    },
}

/// Complete activation arena layout for one [`Graph`] pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArenaPlan {
    /// Total arena size in bytes (a multiple of [`Self::alignment`]).
    pub total_bytes: usize,
    /// Power-of-two byte alignment applied to every slot offset.
    pub alignment: usize,
    /// Placed slots for every used [`TensorKind::Internal`] tensor, sorted by `tid.0`.
    pub slots: Vec<ArenaSlot>,
    /// Placed slots for caller-supplied [`ExtraScratch`] entries, in input order.
    pub scratch_slots: Vec<ExtraScratchSlot>,
}

impl ArenaPlan {
    /// Peak sum of simultaneously live unaligned bytes at any op index (a lower bound on
    /// [`Self::total_bytes`]). Worked out on each call: a forward plans its arena without it.
    #[must_use]
    pub fn live_lower_bound(&self) -> usize {
        let slots = self.slots.iter().map(|s| (s.size, s.first_op, s.last_op));
        let scratch = self.scratch_slots.iter();
        live_lower_bound(slots.chain(scratch.map(|s| (s.size, s.first_op, s.last_op))))
    }

    /// Look up the placed slot for `tid`, or `None` if `tid` is not a used `Internal` tensor.
    pub fn slot_of(&self, tid: TensorId) -> Option<&ArenaSlot> {
        self.slots
            .binary_search_by_key(&tid.0, |s| s.tid.0)
            .ok()
            .map(|idx| &self.slots[idx])
    }

    /// Look up the placed slot for an [`ExtraScratch`] entry by its caller-chosen `id`.
    pub fn scratch_slot_of(&self, id: u32) -> Option<&ExtraScratchSlot> {
        self.scratch_slots.iter().find(|s| s.id == id)
    }

    /// Verify that alignment is valid, every entry has a valid interval and aligned in-bounds
    /// range, and no two simultaneously live entries overlap in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ArenaOverlapError`] on the first alignment, bounds, interval, or overlap
    /// violation found.
    pub fn verify_no_overlaps(&self) -> Result<(), ArenaOverlapError> {
        if self.alignment == 0 || !self.alignment.is_power_of_two() {
            return Err(ArenaOverlapError::InvalidAlignment {
                alignment: self.alignment,
            });
        }

        let mut entries = Vec::with_capacity(self.slots.len() + self.scratch_slots.len());
        for s in &self.slots {
            entries.push(ArenaEntry {
                id: ArenaEntryId::Tensor(s.tid),
                offset: s.offset,
                size: s.size,
                first_op: s.first_op,
                last_op: s.last_op,
            });
        }
        for s in &self.scratch_slots {
            entries.push(ArenaEntry {
                id: ArenaEntryId::Scratch(s.id),
                offset: s.offset,
                size: s.size,
                first_op: s.first_op,
                last_op: s.last_op,
            });
        }

        for &entry in &entries {
            if entry.first_op > entry.last_op {
                return Err(ArenaOverlapError::InvalidInterval { entry });
            }
            if entry.offset % self.alignment != 0 {
                return Err(ArenaOverlapError::Misaligned {
                    entry,
                    alignment: self.alignment,
                });
            }
            let Some(end) = entry.offset.checked_add(entry.size) else {
                return Err(ArenaOverlapError::OutOfBounds {
                    entry,
                    total_bytes: self.total_bytes,
                });
            };
            if end > self.total_bytes {
                return Err(ArenaOverlapError::OutOfBounds {
                    entry,
                    total_bytes: self.total_bytes,
                });
            }
        }

        for (i, &a) in entries.iter().enumerate() {
            if a.size == 0 {
                continue;
            }
            let a_end = a.offset + a.size;
            for &b in &entries[i + 1..] {
                if b.size == 0 {
                    continue;
                }
                let time_overlap = a.first_op <= b.last_op && b.first_op <= a.last_op;
                if time_overlap {
                    let b_end = b.offset + b.size;
                    if a.offset < b_end && b.offset < a_end {
                        return Err(ArenaOverlapError::Overlap { a, b });
                    }
                }
            }
        }

        Ok(())
    }

    /// Verify that no scratch entry live at a fused dispatch overlaps a tensor that dispatch
    /// writes for an op it absorbed. `skip` holds the absorbed op indices; each is counted as
    /// written by the nearest earlier op not in it, ahead of the op index the arena books the
    /// tensor from, so [`Self::verify_no_overlaps`] cannot see the pair.
    ///
    /// The count is wrong for the `Copy` a V-norm KV write folds and the first `CopyStrided` of an
    /// MLA key write, which come before their anchor: the anchor does their work and nothing
    /// writes their `dst`. The op ahead of them is then held to one tensor more than it needs,
    /// which is safe.
    ///
    /// # Errors
    ///
    /// Returns [`ArenaOverlapError::Overlap`] for the first such pair found.
    pub fn verify_absorbed_writes(
        &self,
        graph: &Graph,
        skip: &HashSet<usize>,
    ) -> Result<(), ArenaOverlapError> {
        for &absorbed in skip {
            let Some(writer) = (0..absorbed).rev().find(|i| !skip.contains(i)) else {
                continue;
            };
            let mut hit = None;
            graph.ops[absorbed].visit_io(
                |_| {},
                |id| {
                    let Some(t) = self.slot_of(id).filter(|t| t.size > 0) else {
                        return;
                    };
                    let scratch = self.scratch_slots.iter().find(|s| {
                        s.size > 0
                            && (s.first_op..=s.last_op).contains(&writer)
                            && s.offset < t.offset + t.size
                            && t.offset < s.offset + s.size
                    });
                    hit = hit.or_else(|| scratch.map(|s| (*t, *s)));
                },
            );
            if let Some((t, s)) = hit {
                return Err(ArenaOverlapError::Overlap {
                    a: ArenaEntry {
                        id: ArenaEntryId::Tensor(t.tid),
                        offset: t.offset,
                        size: t.size,
                        first_op: t.first_op,
                        last_op: t.last_op,
                    },
                    b: ArenaEntry {
                        id: ArenaEntryId::Scratch(s.id),
                        offset: s.offset,
                        size: s.size,
                        first_op: s.first_op,
                        last_op: s.last_op,
                    },
                });
            }
        }
        Ok(())
    }
}

/// Plan a single contiguous activation arena for all used [`TensorKind::Internal`] tensors in
/// `graph`.
///
/// Unused `Internal` tensors (zero reads and zero writes across `graph.ops`) are omitted from the
/// plan and consume zero bytes. Every placed offset is aligned to `align`, and `size_fn` computes
/// each used tensor's required byte size (allowing a backend to include its own row padding or
/// minimum buffer size).
///
/// # Panics
///
/// Panics if `align == 0` or `!align.is_power_of_two()`.
pub fn plan_arena(
    graph: &Graph,
    align: usize,
    size_fn: impl Fn(&TensorDesc) -> usize,
) -> ArenaPlan {
    plan_arena_with_scratch(graph, align, size_fn, &[])
}

/// Plan a single contiguous activation arena for all used [`TensorKind::Internal`] tensors in
/// `graph` together with caller-supplied op-scoped [`ExtraScratch`] intervals.
///
/// # Panics
///
/// Panics if `align == 0`, `!align.is_power_of_two()`, or any entry in `extra` has
/// `first_op > last_op`.
pub fn plan_arena_with_scratch(
    graph: &Graph,
    align: usize,
    size_fn: impl Fn(&TensorDesc) -> usize,
    extra: &[ExtraScratch],
) -> ArenaPlan {
    assert!(
        align >= 1 && align.is_power_of_two(),
        "arena alignment must be a positive power of two, got {align}"
    );
    for e in extra {
        assert!(
            e.first_op <= e.last_op,
            "extra scratch {} has inverted interval {}..={}",
            e.id,
            e.first_op,
            e.last_op
        );
    }

    let n = graph.tensors.len();
    let mut is_internal = vec![false; n];
    for (i, decl) in graph.tensors.iter().enumerate() {
        if matches!(decl.kind, TensorKind::Internal) {
            is_internal[i] = true;
        }
    }

    let mut span: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut fully_written = vec![false; n];
    let mut needs_zero_fill = vec![false; n];

    let mut reads: Vec<TensorId> = Vec::new();
    let mut writes: Vec<TensorId> = Vec::new();
    let mut touched: Vec<TensorId> = Vec::new();
    for (op_idx, op) in graph.ops.iter().enumerate() {
        reads.clear();
        writes.clear();
        op.visit_io(|t| reads.push(t), |t| writes.push(t));

        // Check reads before applying this op's writes: an Internal tensor read before it has
        // been cleanly overwritten in full relies on zero-initialized storage.
        for &tid in &reads {
            let i = tid.0 as usize;
            if is_internal[i] && !fully_written[i] {
                needs_zero_fill[i] = true;
            }
        }

        touched.clear();
        for &tid in reads.iter().chain(&writes) {
            if is_internal[tid.0 as usize] && !touched.contains(&tid) {
                touched.push(tid);
            }
        }

        for &tid in &touched {
            let i = tid.0 as usize;
            span[i] = Some(match span[i] {
                Some((first, _)) => (first, op_idx),
                None => (op_idx, op_idx),
            });

            if writes.contains(&tid)
                && is_clean_full_write(op, tid, graph.tensors[i].desc.numel(), &reads)
            {
                fully_written[i] = true;
            }
        }
    }

    let mut intervals: Vec<Interval> = Vec::with_capacity(n + extra.len());
    let mut tensor_entries: Vec<(TensorId, usize, usize, usize, bool)> = Vec::new();
    for i in 0..n {
        if !is_internal[i] {
            continue;
        }
        let Some((first_op, last_op)) = span[i] else {
            continue;
        };
        let tid = TensorId(i as u32);
        let size = size_fn(&graph.tensors[i].desc);
        let slot_idx = tensor_entries.len();
        tensor_entries.push((tid, size, first_op, last_op, needs_zero_fill[i]));
        intervals.push(Interval {
            target: PlacementTarget::Tensor(slot_idx),
            size,
            first_op,
            last_op,
        });
    }

    for (scratch_idx, e) in extra.iter().enumerate() {
        intervals.push(Interval {
            target: PlacementTarget::Scratch(scratch_idx),
            size: e.size,
            first_op: e.first_op,
            last_op: e.last_op,
        });
    }

    let (total_bytes, offsets) = greedy_place(&intervals, align);

    let mut slots: Vec<ArenaSlot> = tensor_entries
        .into_iter()
        .map(|(tid, size, first_op, last_op, zf)| ArenaSlot {
            tid,
            offset: 0,
            size,
            first_op,
            last_op,
            needs_zero_fill: zf,
        })
        .collect();

    let mut scratch_slots: Vec<ExtraScratchSlot> = extra
        .iter()
        .map(|e| ExtraScratchSlot {
            id: e.id,
            offset: 0,
            size: e.size,
            first_op: e.first_op,
            last_op: e.last_op,
        })
        .collect();

    for (interval, offset) in intervals.iter().zip(offsets) {
        match interval.target {
            PlacementTarget::Tensor(idx) => slots[idx].offset = offset,
            PlacementTarget::Scratch(idx) => scratch_slots[idx].offset = offset,
        }
    }

    ArenaPlan {
        total_bytes,
        alignment: align,
        slots,
        scratch_slots,
    }
}

/// Whether `op` overwrites all `dst_numel` elements of `tid` without reading its prior contents.
fn is_clean_full_write(op: &Op, tid: TensorId, dst_numel: usize, reads: &[TensorId]) -> bool {
    if reads.contains(&tid) {
        return false;
    }
    match *op {
        Op::Copy {
            dst, dst_off, n, ..
        } if dst == tid => dst_off == 0 && (n as usize) >= dst_numel,
        Op::CopyStrided {
            dst,
            dst_off,
            dst_stride,
            rows,
            n,
            ..
        } if dst == tid => {
            dst_off == 0
                && dst_stride == n
                && (rows as usize).saturating_mul(n as usize) >= dst_numel
        }
        Op::GatherRows { dst, .. } | Op::RmsNormAdd { dst, .. } if dst == tid => false,
        _ => true,
    }
}

impl Graph {
    /// Split each cleanly-overwritten [`TensorKind::Internal`] tensor into a fresh SSA
    /// [`TensorId`] per definition so [`plan_arena`] and [`plan_arena_with_scratch`] assign
    /// disjoint lifetimes to non-overlapping layers and phases instead of one whole-graph span.
    ///
    /// - The first touch of every `Internal` tensor keeps its original [`TensorId`]; subsequent
    ///   clean full writes allocate a fresh `Internal` [`TensorId`] with the same [`TensorDesc`]
    ///   and label.
    /// - In-place read-modify-write ops (`dst == x`, `RmsNormAdd`, `GatherRows`, partial `Copy`,
    ///   `WriteKv`, recurrent `state`, residual `Add`) keep their current [`TensorId`].
    /// - `Input`, `Weight`, and `Output` [`TensorId`]s and op ordering are never changed, so
    ///   caller bindings remain valid.
    /// - Returns [`Cow::Borrowed`] without cloning if no `Internal` tensor is overwritten more
    ///   than once.
    #[cfg_attr(feature = "profile", infr_prof::instrument)]
    pub fn ssa_split_internals(&self) -> Cow<'_, Self> {
        let n = self.tensors.len();
        let mut is_internal = vec![false; n];
        for (i, decl) in self.tensors.iter().enumerate() {
            if matches!(decl.kind, TensorKind::Internal) {
                is_internal[i] = true;
            }
        }

        // Fast-path check: see if any Internal tensor has a clean full write after an earlier
        // touch. Single-def graphs return Cow::Borrowed with zero graph clone.
        let mut seen = vec![false; n];
        let mut needs_split = false;
        let mut reads: Vec<TensorId> = Vec::new();
        let mut writes: Vec<TensorId> = Vec::new();
        'scan: for op in &self.ops {
            reads.clear();
            writes.clear();
            op.visit_io(|t| reads.push(t), |t| writes.push(t));
            for &tid in &writes {
                let i = tid.0 as usize;
                if is_internal[i]
                    && seen[i]
                    && is_clean_full_write(op, tid, self.tensors[i].desc.numel(), &reads)
                {
                    needs_split = true;
                    break 'scan;
                }
            }
            for &tid in reads.iter().chain(&writes) {
                seen[tid.0 as usize] = true;
            }
        }
        if !needs_split {
            return Cow::Borrowed(self);
        }

        let mut out = self.clone();
        let mut current: Vec<TensorId> = (0..n).map(|i| TensorId(i as u32)).collect();
        let mut touched = vec![false; n];
        let mut read_map = current.clone();
        let mut split_done: Vec<TensorId> = Vec::new();

        for op_idx in 0..out.ops.len() {
            reads.clear();
            writes.clear();
            out.ops[op_idx].visit_io(|t| reads.push(t), |t| writes.push(t));
            // Snapshot `current` for reads before updating any clean-full-write targets.
            for &tid in &reads {
                let i = tid.0 as usize;
                read_map[i] = current[i];
            }

            split_done.clear();
            for &tid in &writes {
                let i = tid.0 as usize;
                if is_internal[i]
                    && touched[i]
                    && !split_done.contains(&tid)
                    && is_clean_full_write(
                        &out.ops[op_idx],
                        tid,
                        self.tensors[i].desc.numel(),
                        &reads,
                    )
                {
                    let fresh = out.internal(self.tensors[i].desc.clone());
                    out.tensors[fresh.0 as usize]
                        .label
                        .clone_from(&self.tensors[i].label);
                    current[i] = fresh;
                    split_done.push(tid);
                }
            }

            out.ops[op_idx].remap_io(|id| read_map[id.0 as usize], |id| current[id.0 as usize]);

            for &tid in reads.iter().chain(&writes) {
                touched[tid.0 as usize] = true;
            }
        }

        Cow::Owned(out)
    }
}

#[derive(Clone, Copy)]
enum PlacementTarget {
    Tensor(usize),
    Scratch(usize),
}

struct Interval {
    target: PlacementTarget,
    size: usize,
    first_op: usize,
    last_op: usize,
}

/// Peak sum of simultaneously live bytes across all op indices.
fn live_lower_bound(entries: impl Iterator<Item = (usize, usize, usize)>) -> usize {
    let mut events: Vec<(usize, i128)> = Vec::new();
    for (size, first_op, last_op) in entries {
        if size == 0 {
            continue;
        }
        let bytes = size as i128;
        events.push((first_op, bytes));
        if let Some(end_excl) = last_op.checked_add(1) {
            events.push((end_excl, -bytes));
        }
    }
    // Sorting by `(op, delta)` processes frees (negative deltas) before new allocations at the
    // same timestamp (`last_op_a + 1 == first_op_b`).
    events.sort_unstable();
    let mut cur: i128 = 0;
    let mut peak: i128 = 0;
    let mut i = 0;
    while i < events.len() {
        let t = events[i].0;
        while i < events.len() && events[i].0 == t {
            cur += events[i].1;
            i += 1;
        }
        if cur > peak {
            peak = cur;
        }
    }
    peak as usize
}

/// Op-index block width used to bucket placed intervals in [`greedy_place`].
const PLACE_BUCKET_OPS: usize = 64;

/// Size-descending first-fit greedy placement with `align`-byte offset alignment.
/// Returns `(total_arena_bytes, offsets_in_input_order)`.
fn greedy_place(intervals: &[Interval], align: usize) -> (usize, Vec<usize>) {
    let mut order: Vec<usize> = (0..intervals.len()).collect();
    order.sort_unstable_by_key(|&i| {
        (
            Reverse(intervals[i].size),
            intervals[i].first_op,
            intervals[i].last_op,
            i,
        )
    });

    struct Placed {
        first_op: usize,
        last_op: usize,
        offset: usize,
        aligned_size: usize,
    }

    let mut placed: Vec<Placed> = Vec::with_capacity(intervals.len());
    let mut offsets = vec![0usize; intervals.len()];
    let mut active_spans: Vec<(usize, usize)> = Vec::new();
    let mut peak = 0usize;

    // Each placed interval is indexed under every op-index block its `[first_op, last_op]` span
    // touches, so a placement query visits only blocks overlapping the new interval instead of
    // every placed interval. `seen` stamps each placed index checked in the current query, so an
    // interval stored under several blocks is still tested once per query.
    let bucket_count = intervals
        .iter()
        .map(|iv| iv.first_op.max(iv.last_op) / PLACE_BUCKET_OPS + 1)
        .max()
        .unwrap_or(0);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); bucket_count];
    let mut seen = vec![0u32; intervals.len()];
    let mut stamp = 0u32;

    for idx in order {
        let iv = &intervals[idx];
        debug_assert!(iv.first_op <= iv.last_op);
        let aligned_size = iv.size.next_multiple_of(align);
        active_spans.clear();
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            seen.fill(0);
            stamp = 1;
        }
        let first_bucket = iv.first_op / PLACE_BUCKET_OPS;
        let last_bucket = iv.last_op / PLACE_BUCKET_OPS;
        for bucket in &buckets[first_bucket..=last_bucket] {
            for &p_idx in bucket {
                if seen[p_idx] == stamp {
                    continue;
                }
                seen[p_idx] = stamp;
                let p = &placed[p_idx];
                if p.aligned_size > 0 && p.first_op <= iv.last_op && iv.first_op <= p.last_op {
                    active_spans.push((p.offset, p.offset + p.aligned_size));
                }
            }
        }
        active_spans.sort_unstable();

        let mut candidate = 0usize;
        for &(occ_start, occ_end) in &active_spans {
            if candidate + aligned_size <= occ_start {
                break;
            }
            if candidate < occ_end {
                candidate = occ_end.next_multiple_of(align);
            }
        }

        offsets[idx] = candidate;
        let p_idx = placed.len();
        placed.push(Placed {
            first_op: iv.first_op,
            last_op: iv.last_op,
            offset: candidate,
            aligned_size,
        });
        for bucket in &mut buckets[first_bucket..=last_bucket] {
            bucket.push(p_idx);
        }
        peak = peak.max(candidate + aligned_size);
    }

    (peak, offsets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::DType;

    fn dense_size(desc: &TensorDesc) -> usize {
        desc.dtype
            .dense_bytes(desc.numel())
            .expect("test tensor must be dense")
    }

    fn f32_desc(n: usize) -> TensorDesc {
        TensorDesc::new(vec![n], DType::F32)
    }

    #[test]
    fn empty_graph_produces_empty_plan() {
        let g = Graph::new();
        let plan = plan_arena(&g, 256, dense_size);
        assert_eq!(plan.total_bytes, 0);
        assert_eq!(plan.live_lower_bound(), 0);
        assert_eq!(plan.alignment, 256);
        assert!(plan.slots.is_empty());
        assert!(plan.scratch_slots.is_empty());
        assert_eq!(plan.verify_no_overlaps(), Ok(()));
    }

    #[test]
    fn verify_absorbed_writes_holds_the_writers_scratch_off_an_absorbed_write() {
        let mut g = Graph::new();
        let x = g.input(f32_desc(128));
        let t = g.internal(f32_desc(128));
        let early = g.output(f32_desc(128));
        let out = g.output(f32_desc(128));
        // Op 0's dispatch also does op 1, which writes `t`.
        g.push(Op::Add {
            a: x,
            b: x,
            dst: early,
            n: 128,
        });
        g.push(Op::Add {
            a: x,
            b: x,
            dst: t,
            n: 128,
        });
        g.push(Op::Add {
            a: t,
            b: x,
            dst: out,
            n: 128,
        });
        let skip = HashSet::from([1]);
        let plan = |last_op| {
            let scratch = [ExtraScratch {
                id: 0,
                size: 512,
                first_op: 0,
                last_op,
            }];
            plan_arena_with_scratch(&g, 256, dense_size, &scratch)
        };

        // Booked for its own op only, the scratch shares `t`'s bytes.
        let short = plan(0);
        assert_eq!(short.verify_no_overlaps(), Ok(()));
        assert!(matches!(
            short.verify_absorbed_writes(&g, &skip),
            Err(ArenaOverlapError::Overlap { .. })
        ));
        assert_eq!(plan(1).verify_absorbed_writes(&g, &skip), Ok(()));

        // A zero-size slot covers no bytes, wherever it lies.
        let mut empty_scratch = short.clone();
        empty_scratch.scratch_slots[0].size = 0;
        empty_scratch.scratch_slots[0].offset = 256;
        assert_eq!(empty_scratch.verify_absorbed_writes(&g, &skip), Ok(()));
        let mut empty_tensor = short;
        empty_tensor.slots[0].size = 0;
        empty_tensor.slots[0].offset = 256;
        assert_eq!(empty_tensor.verify_absorbed_writes(&g, &skip), Ok(()));
    }

    #[test]
    fn non_overlapping_live_tensors_share_space() {
        let mut g = Graph::new();
        let x = g.input(f32_desc(256));
        let t0 = g.internal(f32_desc(256)); // 1024 B, live ops 0..=1
        let t1 = g.internal(f32_desc(256)); // 1024 B, live ops 1..=2
        let t2 = g.internal(f32_desc(256)); // 1024 B, live ops 2..=3
        let out = g.output(f32_desc(256));

        g.push(Op::Add {
            a: x,
            b: x,
            dst: t0,
            n: 256,
        });
        g.push(Op::Add {
            a: t0,
            b: x,
            dst: t1,
            n: 256,
        });
        g.push(Op::Add {
            a: t1,
            b: x,
            dst: t2,
            n: 256,
        });
        g.push(Op::Add {
            a: t2,
            b: x,
            dst: out,
            n: 256,
        });

        let plan = plan_arena(&g, 256, dense_size);
        assert_eq!(plan.verify_no_overlaps(), Ok(()));
        assert_eq!(plan.live_lower_bound(), 2048);
        assert_eq!(plan.total_bytes, 2048);

        let s0 = plan.slot_of(t0).expect("t0 placed");
        let s1 = plan.slot_of(t1).expect("t1 placed");
        let s2 = plan.slot_of(t2).expect("t2 placed");
        assert_eq!((s0.first_op, s0.last_op), (0, 1));
        assert_eq!((s1.first_op, s1.last_op), (1, 2));
        assert_eq!((s2.first_op, s2.last_op), (2, 3));
        // t0 and t2 have disjoint lifetimes so they reuse the same offset.
        assert_eq!(s0.offset, s2.offset);
        assert_ne!(s0.offset, s1.offset);
    }

    #[test]
    fn overlapping_live_tensors_never_share_space() {
        let mut g = Graph::new();
        let x = g.input(f32_desc(128));
        let t0 = g.internal(f32_desc(128)); // 512 B, ops 0..=2
        let t1 = g.internal(f32_desc(128)); // 512 B, ops 1..=2
        let out = g.output(f32_desc(128));

        g.push(Op::Add {
            a: x,
            b: x,
            dst: t0,
            n: 128,
        });
        g.push(Op::Add {
            a: x,
            b: x,
            dst: t1,
            n: 128,
        });
        g.push(Op::Add {
            a: t0,
            b: t1,
            dst: out,
            n: 128,
        });

        let plan = plan_arena(&g, 256, dense_size);
        assert_eq!(plan.verify_no_overlaps(), Ok(()));
        assert_eq!(plan.live_lower_bound(), 1024);
        assert_eq!(plan.total_bytes, 1024);

        let s0 = plan.slot_of(t0).expect("t0 placed");
        let s1 = plan.slot_of(t1).expect("t1 placed");
        assert!(s0.offset + s0.size <= s1.offset || s1.offset + s1.size <= s0.offset);
    }

    #[test]
    fn dead_internal_tensors_are_excluded() {
        let mut g = Graph::new();
        let x = g.input(f32_desc(64));
        let dead_a = g.internal(f32_desc(4096));
        let live = g.internal(f32_desc(64));
        let dead_b = g.internal(f32_desc(8192));
        let out = g.output(f32_desc(64));

        g.push(Op::Add {
            a: x,
            b: x,
            dst: live,
            n: 64,
        });
        g.push(Op::Add {
            a: live,
            b: x,
            dst: out,
            n: 64,
        });

        let plan = plan_arena(&g, 256, dense_size);
        assert_eq!(plan.verify_no_overlaps(), Ok(()));
        assert!(plan.slot_of(dead_a).is_none());
        assert!(plan.slot_of(dead_b).is_none());
        assert!(plan.slot_of(live).is_some());
        assert_eq!(plan.slots.len(), 1);
        assert_eq!(plan.total_bytes, 256);
    }

    #[test]
    fn verify_no_overlaps_catches_planted_overlap_and_bad_bounds() {
        let mut g = Graph::new();
        let x = g.input(f32_desc(128));
        let t0 = g.internal(f32_desc(128));
        let t1 = g.internal(f32_desc(128));
        let out = g.output(f32_desc(128));

        g.push(Op::Add {
            a: x,
            b: x,
            dst: t0,
            n: 128,
        });
        g.push(Op::Add {
            a: x,
            b: x,
            dst: t1,
            n: 128,
        });
        g.push(Op::Add {
            a: t0,
            b: t1,
            dst: out,
            n: 128,
        });

        let valid = plan_arena(&g, 256, dense_size);
        assert_eq!(valid.verify_no_overlaps(), Ok(()));

        // Plant an overlap by moving t1 onto t0's offset.
        let mut overlapped = valid.clone();
        overlapped.slots[1].offset = overlapped.slots[0].offset;
        assert!(matches!(
            overlapped.verify_no_overlaps(),
            Err(ArenaOverlapError::Overlap { .. })
        ));

        // Plant a misaligned offset.
        let mut misaligned = valid.clone();
        misaligned.slots[1].offset = 128;
        assert!(matches!(
            misaligned.verify_no_overlaps(),
            Err(ArenaOverlapError::Misaligned { alignment: 256, .. })
        ));

        // Plant an out-of-bounds total_bytes.
        let mut oob = valid;
        oob.total_bytes -= 256;
        assert!(matches!(
            oob.verify_no_overlaps(),
            Err(ArenaOverlapError::OutOfBounds { .. })
        ));
    }

    #[test]
    fn needs_zero_fill_flags_read_before_full_write_only() {
        let mut g = Graph::new();
        let x = g.input(f32_desc(64));
        let w = g.weight(f32_desc(64));
        let idx = g.input(TensorDesc::new(vec![4], DType::I32));
        let out = g.output(f32_desc(64));

        // 1. Clean full write via RmsNorm, then read-modify-write via RmsNormAdd -> no zero fill.
        let clean = g.internal(f32_desc(64));
        g.push(Op::RmsNorm {
            x,
            weight: w,
            dst: clean,
            rows: 1,
            dim: 64,
            eps: 1e-5,
        });
        g.push(Op::RmsNormAdd {
            x,
            weight: w,
            dst: clean,
            rows: 1,
            dim: 64,
            eps: 1e-5,
            scale: 1.0,
        });

        // 2. RmsNormAdd onto an unwritten Internal -> needs zero fill.
        let rmw = g.internal(f32_desc(64));
        g.push(Op::RmsNormAdd {
            x,
            weight: w,
            dst: rmw,
            rows: 1,
            dim: 64,
            eps: 1e-5,
            scale: 1.0,
        });

        // 3. GatherRows onto an unwritten Internal -> needs zero fill.
        let gathered = g.internal(f32_desc(64));
        g.push(Op::GatherRows {
            src: x,
            idx,
            dst: gathered,
            rows: 1,
            idx_off: 0,
            src_stride: 64,
            src_col: 0,
            n: 64,
            group: 1,
            dst_group_stride: 1,
            dst_row_off: 0,
            fill: 0.0,
        });

        // 4. Partial Copy (dst_off > 0) followed by a read -> needs zero fill.
        let partial_copy = g.internal(f32_desc(64));
        g.push(Op::Copy {
            src: x,
            src_off: 0,
            dst: partial_copy,
            dst_off: 16,
            n: 32,
        });
        g.push(Op::Add {
            a: partial_copy,
            b: x,
            dst: out,
            n: 64,
        });

        // 5. Partial CopyStrided (dst_stride != n) followed by a read -> needs zero fill.
        let partial_strided = g.internal(f32_desc(64));
        g.push(Op::CopyStrided {
            src: x,
            src_off: 0,
            src_stride: 16,
            dst: partial_strided,
            dst_off: 0,
            dst_stride: 32,
            rows: 2,
            n: 16,
        });
        g.push(Op::Add {
            a: partial_strided,
            b: x,
            dst: out,
            n: 64,
        });

        // 6. Clean full Copy (dst_off == 0, n == 64) followed by a read -> no zero fill.
        let full_copy = g.internal(f32_desc(64));
        g.push(Op::Copy {
            src: x,
            src_off: 0,
            dst: full_copy,
            dst_off: 0,
            n: 64,
        });
        g.push(Op::Add {
            a: full_copy,
            b: x,
            dst: out,
            n: 64,
        });

        let plan = plan_arena(&g, 256, dense_size);
        assert_eq!(plan.verify_no_overlaps(), Ok(()));
        assert!(!plan.slot_of(clean).expect("clean").needs_zero_fill);
        assert!(plan.slot_of(rmw).expect("rmw").needs_zero_fill);
        assert!(plan.slot_of(gathered).expect("gathered").needs_zero_fill);
        assert!(
            plan.slot_of(partial_copy)
                .expect("partial_copy")
                .needs_zero_fill
        );
        assert!(
            plan.slot_of(partial_strided)
                .expect("partial_strided")
                .needs_zero_fill
        );
        assert!(!plan.slot_of(full_copy).expect("full_copy").needs_zero_fill);
    }

    #[test]
    fn alignment_rounding_respects_256_64_and_1_byte_alignments() {
        let mut g = Graph::new();
        let x = g.input(f32_desc(3)); // 12 B
        let t0 = g.internal(f32_desc(3)); // 12 B
        let t1 = g.internal(f32_desc(17)); // 68 B
        let out = g.output(f32_desc(3));

        g.push(Op::Copy {
            src: x,
            src_off: 0,
            dst: t0,
            dst_off: 0,
            n: 3,
        });
        g.push(Op::Copy {
            src: x,
            src_off: 0,
            dst: t1,
            dst_off: 0,
            n: 3,
        });
        g.push(Op::Add {
            a: t0,
            b: t1,
            dst: out,
            n: 3,
        });

        for align in [256usize, 64, 1] {
            let plan = plan_arena(&g, align, dense_size);
            assert_eq!(plan.verify_no_overlaps(), Ok(()));
            assert_eq!(plan.alignment, align);
            assert_eq!(plan.total_bytes % align, 0);
            assert_eq!(plan.live_lower_bound(), 12 + 68);
            for s in &plan.slots {
                assert_eq!(s.offset % align, 0);
            }
            let expected_total = 12usize.next_multiple_of(align) + 68usize.next_multiple_of(align);
            assert_eq!(plan.total_bytes, expected_total);
        }
    }

    #[test]
    fn extra_scratch_intervals_share_arena_with_tensors() {
        let mut g = Graph::new();
        let x = g.input(f32_desc(128));
        let t0 = g.internal(f32_desc(128)); // 512 B, ops 0..=1
        let t1 = g.internal(f32_desc(128)); // 512 B, ops 1..=2
        let out = g.output(f32_desc(128));

        g.push(Op::Add {
            a: x,
            b: x,
            dst: t0,
            n: 128,
        });
        g.push(Op::Add {
            a: t0,
            b: x,
            dst: t1,
            n: 128,
        });
        g.push(Op::Add {
            a: t1,
            b: x,
            dst: out,
            n: 128,
        });

        let extra = [
            ExtraScratch {
                id: 10,
                size: 512,
                first_op: 0,
                last_op: 0,
            },
            ExtraScratch {
                id: 20,
                size: 512,
                first_op: 0,
                last_op: 0,
            },
            ExtraScratch {
                id: 30,
                size: 512,
                first_op: 2,
                last_op: 2,
            },
        ];

        let plan = plan_arena_with_scratch(&g, 256, dense_size, &extra);
        assert_eq!(plan.verify_no_overlaps(), Ok(()));

        // Op 0 has t0 (512) + scratch 10 (512) + scratch 20 (512) = 1536 B peak.
        // Op 1 has t0 (512) + t1 (512) = 1024 B.
        // Op 2 has t1 (512) + scratch 30 (512) = 1024 B.
        assert_eq!(plan.live_lower_bound(), 1536);
        assert_eq!(plan.total_bytes, 1536);

        let sc10 = plan.scratch_slot_of(10).expect("scratch 10");
        let sc20 = plan.scratch_slot_of(20).expect("scratch 20");
        let sc30 = plan.scratch_slot_of(30).expect("scratch 30");
        assert_ne!(sc10.offset, sc20.offset);
        // Scratch 30 (op 2) does not overlap op 0's scratches or t0, so it fits within 1536 B.
        assert!(sc30.offset + sc30.size <= 1536);

        // Planting an overlap between a tensor slot and a scratch slot is caught.
        let mut bad = plan;
        bad.scratch_slots[0].offset = bad.slot_of(t0).expect("t0").offset;
        assert!(matches!(
            bad.verify_no_overlaps(),
            Err(ArenaOverlapError::Overlap { .. })
        ));
    }

    #[test]
    fn randomized_graphs_always_pass_overlap_verification() {
        let mut rng = rngr::XorShift64::new(0xA11E_BA5E_4601_0001);
        let alignments = [1usize, 64, 256];

        for trial in 0..64 {
            let mut g = Graph::new();
            let n_tensors = 6 + (rng.next_u64() as usize % 18);
            let n_ops = 8 + (rng.next_u64() as usize % 32);

            let input = g.input(f32_desc(64));
            let mut internals = Vec::with_capacity(n_tensors);
            for _ in 0..n_tensors {
                let elems = 1 + (rng.next_u64() as usize % 512);
                internals.push(g.internal(f32_desc(elems)));
            }
            let out = g.output(f32_desc(64));

            let mut used = vec![false; n_tensors];
            for _ in 0..n_ops {
                // Leave ~20% of internal tensors potentially unused by biasing selection.
                let pick = |rng: &mut rngr::XorShift64, max: usize| (rng.next_u64() as usize) % max;
                let active_pool = (n_tensors * 4 / 5).max(1);
                let a_idx = pick(&mut rng, active_pool + 1);
                let b_idx = pick(&mut rng, active_pool + 1);
                let dst_idx = pick(&mut rng, active_pool + 1);

                let a = if a_idx == active_pool {
                    input
                } else {
                    used[a_idx] = true;
                    internals[a_idx]
                };
                let b = if b_idx == active_pool {
                    input
                } else {
                    used[b_idx] = true;
                    internals[b_idx]
                };
                let dst = if dst_idx == active_pool {
                    out
                } else {
                    used[dst_idx] = true;
                    internals[dst_idx]
                };

                g.push(Op::Add { a, b, dst, n: 1 });
            }

            let n_extra = rng.next_u64() as usize % 10;
            let mut extra = Vec::with_capacity(n_extra);
            for id in 0..n_extra {
                let op_a = (rng.next_u64() as usize) % n_ops;
                let op_b = (rng.next_u64() as usize) % n_ops;
                let (first_op, last_op) = if op_a <= op_b {
                    (op_a, op_b)
                } else {
                    (op_b, op_a)
                };
                let size = 4 * (1 + (rng.next_u64() as usize % 256));
                extra.push(ExtraScratch {
                    id: id as u32,
                    size,
                    first_op,
                    last_op,
                });
            }

            let align = alignments[trial % alignments.len()];
            let plan = plan_arena_with_scratch(&g, align, dense_size, &extra);
            assert_eq!(
                plan.verify_no_overlaps(),
                Ok(()),
                "trial {trial} (align {align}) failed overlap verification"
            );
            assert!(
                plan.live_lower_bound() <= plan.total_bytes,
                "trial {trial}: lower bound {} exceeded total_bytes {}",
                plan.live_lower_bound(),
                plan.total_bytes
            );

            for (idx, &tid) in internals.iter().enumerate() {
                assert_eq!(
                    plan.slot_of(tid).is_some(),
                    used[idx],
                    "trial {trial}: tensor {idx} placement mismatch"
                );
            }
        }
    }

    /// Unbucketed full-scan reference for [`greedy_place`], used to check the bucketed placement
    /// yields identical offsets and total size.
    fn greedy_place_naive(intervals: &[Interval], align: usize) -> (usize, Vec<usize>) {
        struct Placed {
            first_op: usize,
            last_op: usize,
            offset: usize,
            aligned_size: usize,
        }
        let mut order: Vec<usize> = (0..intervals.len()).collect();
        order.sort_unstable_by_key(|&i| {
            (
                Reverse(intervals[i].size),
                intervals[i].first_op,
                intervals[i].last_op,
                i,
            )
        });
        let mut placed: Vec<Placed> = Vec::with_capacity(intervals.len());
        let mut offsets = vec![0usize; intervals.len()];
        let mut active_spans: Vec<(usize, usize)> = Vec::new();
        let mut peak = 0usize;
        for idx in order {
            let iv = &intervals[idx];
            let aligned_size = iv.size.next_multiple_of(align);
            active_spans.clear();
            for p in &placed {
                if p.aligned_size > 0 && p.first_op <= iv.last_op && iv.first_op <= p.last_op {
                    active_spans.push((p.offset, p.offset + p.aligned_size));
                }
            }
            active_spans.sort_unstable();
            let mut candidate = 0usize;
            for &(occ_start, occ_end) in &active_spans {
                if candidate + aligned_size <= occ_start {
                    break;
                }
                if candidate < occ_end {
                    candidate = occ_end.next_multiple_of(align);
                }
            }
            offsets[idx] = candidate;
            placed.push(Placed {
                first_op: iv.first_op,
                last_op: iv.last_op,
                offset: candidate,
                aligned_size,
            });
            peak = peak.max(candidate + aligned_size);
        }
        (peak, offsets)
    }

    #[test]
    fn bucketed_greedy_place_matches_full_scan_offsets_and_total() {
        let make = |i: usize, size: usize, first_op: usize, last_op: usize| Interval {
            target: PlacementTarget::Tensor(i),
            size,
            first_op,
            last_op,
        };
        // Intervals crossing several buckets, overlapping shorter ones inside their span, with
        // adjacent disjoint endpoints and a zero-size interval.
        let explicit = vec![
            make(0, 4096, 0, 190),
            make(1, 1024, 32, 40),
            make(2, 2048, 70, 140),
            make(3, 512, 100, 100),
            make(4, 1024, 191, 191),
            make(5, 256, 0, 0),
            make(6, 0, 64, 128),
            make(7, 3072, 65, 67),
        ];
        for align in [1usize, 64, 256] {
            assert_eq!(
                greedy_place(&explicit, align),
                greedy_place_naive(&explicit, align),
                "explicit align {align}"
            );
        }

        let mut rng = rngr::XorShift64::new(0x56_B0C4_E7ED_5EED);
        for trial in 0..64 {
            let n = 8 + (rng.next_u64() as usize % 96);
            let op_span = 128 + (rng.next_u64() as usize % (PLACE_BUCKET_OPS * 12));
            let mut intervals = Vec::with_capacity(n + 1);
            for i in 0..n {
                let a = rng.next_u64() as usize % op_span;
                let b = rng.next_u64() as usize % op_span;
                let (first_op, last_op) = if a <= b { (a, b) } else { (b, a) };
                let size = 4 * (1 + (rng.next_u64() as usize % 512));
                intervals.push(make(i, size, first_op, last_op));
            }
            // A long-lived interval over most of the op range forces multi-bucket sharing.
            let long_first = rng.next_u64() as usize % (op_span / 4 + 1);
            intervals.push(make(n, 2048, long_first, op_span - 1));
            let align = [1usize, 64, 256][trial % 3];
            assert_eq!(
                greedy_place(&intervals, align),
                greedy_place_naive(&intervals, align),
                "trial {trial} align {align}"
            );
        }
    }

    #[test]
    fn ssa_split_internals_borrows_single_def_graph() {
        let mut g = Graph::new();
        let x = g.input(f32_desc(64));
        let t0 = g.internal(f32_desc(64));
        let out = g.output(f32_desc(64));
        g.push(Op::Add {
            a: x,
            b: x,
            dst: t0,
            n: 64,
        });
        g.push(Op::Add {
            a: t0,
            b: x,
            dst: out,
            n: 64,
        });
        let split = g.ssa_split_internals();
        assert!(matches!(split, Cow::Borrowed(_)));
    }

    #[test]
    fn ssa_split_internals_splits_reused_layer_temps_and_preserves_in_place() {
        // Two layers reusing the same `a` (4 KiB) and `b` (8 KiB) Internal scratch tensors,
        // plus an in-place residual `x` (2 KiB) updated across both layers.
        let mut g = Graph::new();
        let inp = g.input(f32_desc(512));
        let w = g.weight(f32_desc(512));
        let x = g.internal(f32_desc(512)); // 2 KiB, carried across layers via in-place Add
        let a = g.internal(f32_desc(1024)); // 4 KiB, phase 1 (reused per layer)
        let b = g.internal(f32_desc(2048)); // 8 KiB, phase 2 (reused per layer)
        let out = g.output(f32_desc(512));

        // Seed residual x
        g.push(Op::Copy {
            src: inp,
            src_off: 0,
            dst: x,
            dst_off: 0,
            n: 512,
        });
        for _ in 0..2 {
            // Phase 1: write a, read a into x (in-place)
            g.push(Op::RmsNorm {
                x,
                weight: w,
                dst: a,
                rows: 1,
                dim: 512,
                eps: 1e-5,
            });
            g.push(Op::Add {
                a: x,
                b: a,
                dst: x,
                n: 512,
            });
            // Phase 2: write b, read b into x (in-place)
            g.push(Op::RmsNorm {
                x,
                weight: w,
                dst: b,
                rows: 1,
                dim: 512,
                eps: 1e-5,
            });
            g.push(Op::Add {
                a: x,
                b,
                dst: x,
                n: 512,
            });
        }
        g.push(Op::Copy {
            src: x,
            src_off: 0,
            dst: out,
            dst_off: 0,
            n: 512,
        });

        // Without SSA split: x (2 KiB) + a (4 KiB) + b (8 KiB) are all live simultaneously = 14 KiB.
        let before = plan_arena(&g, 256, dense_size);
        assert_eq!(before.live_lower_bound(), 14 * 1024);
        assert_eq!(before.total_bytes, 14 * 1024);

        // With SSA split: phase 1 (x + a = 6 KiB) and phase 2 (x + b = 10 KiB) do not overlap!
        let split = g.ssa_split_internals();
        assert!(matches!(split, Cow::Owned(_)));
        let after = plan_arena(&split, 256, dense_size);
        assert_eq!(after.verify_no_overlaps(), Ok(()));
        assert_eq!(after.live_lower_bound(), 10 * 1024);
        assert_eq!(after.total_bytes, 10 * 1024);
        // Residual `x` stays a single TensorId across both layers.
        let sx = after.slot_of(x).expect("x placed");
        assert_eq!((sx.first_op, sx.last_op), (0, split.ops.len() - 1));
    }
}
