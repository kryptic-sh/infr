//! Where the slots of an activation arena die, for the precision log to forget their bytes.

use crate::precision_spans::Span;

/// The bytes of each slot of a plan by the op it dies after, soonest first, reported once each.
/// Empty until made from a plan, which a forward does only with the precision log on.
///
/// A dead slot's roundings must go: a later tensor's slot over the same bytes is padded, and what
/// writes only part of it would leave them to be read.
#[derive(Default)]
pub(super) struct SlotDeaths {
    dying: Vec<(usize, Span)>,
    /// Next `dying` entry not yet reported.
    next: usize,
}

impl SlotDeaths {
    /// The slots of `plan`, in the arena buffer `handle`.
    pub(super) fn of(plan: &infr_core::graph::ArenaPlan, handle: u64) -> Self {
        let slots = plan.slots.iter();
        let scratch = plan.scratch_slots.iter();
        let mut dying: Vec<(usize, Span)> = slots
            .map(|s| (s.last_op, s.offset, s.size))
            .chain(scratch.map(|s| (s.last_op, s.offset, s.size)))
            .map(|(last_op, offset, size)| {
                let span = Span {
                    handle,
                    start: offset as u64,
                    len: size.next_multiple_of(4) as u64,
                };
                (last_op, span)
            })
            .collect();
        dying.sort_by_key(|&(last_op, _)| last_op);
        Self { dying, next: 0 }
    }

    /// Report the bytes of each slot whose last op is before `op_idx` to `on_dead`, once each
    /// while `op_idx` is monotonic. To be asked before `op_idx` records.
    ///
    /// No byte reported here holds a mark a later dispatch still needs, whenever that dispatch
    /// records: overlapping operands are left unfused (`unfuse_arena_aliasing_adds`), scratch is
    /// held through the ops its producer absorbs, and an absorbed op leaves no mark in the arena.
    pub(super) fn drain(&mut self, op_idx: usize, mut on_dead: impl FnMut(Span)) {
        while let Some(&(last_op, span)) = self.dying.get(self.next) {
            if last_op >= op_idx {
                break;
            }
            on_dead(span);
            self.next += 1;
        }
    }
}
