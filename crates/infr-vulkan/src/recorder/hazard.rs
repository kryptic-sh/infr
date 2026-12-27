//! The `Recorder`'s hazard tracking: which byte ranges of which buffers the recording has read and
//! written since its last barrier, and the barrier a colliding command gets.

use super::*;

/// The byte range `[start, end)` of one `vk::Buffer` that a recorded command reads or writes. Two
/// views of one buffer (activation-arena sub-views) conflict only where their ranges meet.
///
/// A span is made from what the command is given: its descriptor binding, a transfer's own range,
/// or, where the reach is not known, the whole buffer. Nothing builds one from a narrower guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Span {
    buffer: vk::Buffer,
    start: u64,
    end: u64,
}

impl Span {
    /// Fills the unused tail of a stack array of spans. It overlaps nothing.
    pub(super) const NULL: Self = Self {
        buffer: vk::Buffer::null(),
        start: 0,
        end: 0,
    };

    /// Everything the binding `b` can reach (`WHOLE_SIZE` is `u64::MAX`, so its end saturates).
    pub(super) fn bound(b: &vk::DescriptorBufferInfo) -> Self {
        Self {
            buffer: b.buffer,
            start: b.offset,
            end: b.offset.saturating_add(b.range),
        }
    }

    /// All of `buffer`: for an access whose range is not known, such as one by device address.
    pub(super) fn whole(buffer: vk::Buffer) -> Self {
        Self {
            buffer,
            start: 0,
            end: u64::MAX,
        }
    }

    /// The `bytes` a transfer touches at `offset` into `b` (a sub-view starts at its own offset
    /// into the shared buffer).
    pub(super) fn transfer(b: &VkBuffer, offset: usize, bytes: usize) -> Self {
        let start = (b.sub_offset + offset) as u64;
        Self {
            buffer: b.buffer,
            start,
            end: start + bytes as u64,
        }
    }

    fn overlaps(&self, o: &Self) -> bool {
        self.buffer == o.buffer && self.start < o.end && o.start < self.end
    }
}

/// Whether any of `spans` overlaps any of `pending`.
fn hits(spans: &[Span], pending: &[Span]) -> bool {
    spans.iter().any(|s| pending.iter().any(|p| s.overlaps(p)))
}

/// Add `spans` to `list`, each distinct range once.
fn note(list: &mut Vec<Span>, spans: &[Span]) {
    for s in spans {
        if !list.contains(s) {
            list.push(*s);
        }
    }
}

/// What the recording has touched since its last barrier, and whether the next command needs one.
/// Every barrier it asks for empties the lists, so they hold at most the distinct ranges bound
/// since the last one.
#[derive(Debug, Default)]
pub(super) struct Pending {
    reads: Vec<Span>,
    writes: Vec<Span>,
    /// How many of `reads` and `writes` were pending before the latest command outside a disjoint
    /// batch added its own: what the batch's members are held against.
    batch_mark: (usize, usize),
    /// A barrier that did not cover the transfer stage has emptied the lists since the last one
    /// that did: a transfer must then barrier whether or not it overlaps what they still hold.
    transfer_unfenced: bool,
}

impl Pending {
    /// Take in a command that reads `reads` and writes `writes`, by a transfer if `dst_transfer`,
    /// as a member of a disjoint batch ([`Recorder::suppress_sync`]) if `member`. Returns whether
    /// a barrier must be recorded before it: a RAW, WAR or WAW overlap, a transfer after a barrier
    /// that did not cover it, or `always` (outside a batch).
    pub(super) fn admit(
        &mut self,
        reads: &[Span],
        writes: &[Span],
        dst_transfer: bool,
        member: bool,
        always: bool,
    ) -> bool {
        let (nr, nw) = if member {
            self.batch_mark
        } else {
            (self.reads.len(), self.writes.len())
        };
        let barrier = (always && !member)
            || hits(reads, &self.writes[..nw])
            || hits(writes, &self.writes[..nw])
            || hits(writes, &self.reads[..nr])
            || (dst_transfer && self.transfer_unfenced);
        if barrier {
            self.reads.clear();
            self.writes.clear();
            self.batch_mark = (0, 0);
            self.transfer_unfenced = !dst_transfer;
        }
        if !member {
            self.batch_mark = (self.reads.len(), self.writes.len());
        }
        note(&mut self.reads, reads);
        note(&mut self.writes, writes);
        barrier
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Disjoint-batch barrier suppression, for dispatches KNOWN to touch disjoint regions of the
    /// same buffers (the batched-MoE gate and up GEMMs, the row chunks of one multi-row GEMV),
    /// which their bound ranges alone cannot show. While ON, a dispatch is held only against what
    /// was pending before the batch's first dispatch, never against the batch's own members.
    /// Leave that first dispatch unsuppressed so the batch orders after its producers, and turn
    /// suppression OFF after the batch: the next dispatch that touches any of it gets ONE barrier
    /// for all of it.
    pub fn suppress_sync(&self, on: bool) {
        self.suppress.set(on);
    }

    /// Emit a global compute/transfer barrier only if `reads`/`writes` overlap work recorded since
    /// the last barrier (RAW / WAR / WAW). Independent dispatches then overlap on the GPU.
    /// `dst_transfer` = this op consumes via a transfer (copy) rather than a compute shader.
    /// Returns once any required barrier is recorded; updates the hazard-tracking lists.
    pub(super) fn sync(&self, reads: &[Span], writes: &[Span], dst_transfer: bool) {
        if !self.barrier {
            return;
        }
        let barrier = self.pending.borrow_mut().admit(
            reads,
            writes,
            dst_transfer,
            self.suppress.get(),
            self.full_barrier,
        );
        if barrier {
            // Access flags must only name flags supported by a stage present in the paired stage
            // mask (VUID-vkCmdPipelineBarrier-srcAccessMask-02815 / -dstAccessMask-02816) — e.g.
            // TRANSFER_WRITE/TRANSFER_READ are only valid alongside PipelineStageFlags::TRANSFER.
            // The old code set the access masks unconditionally (always including the TRANSFER
            // bits) while only conditionally widening the STAGE masks, so a pure compute→compute
            // barrier (the common case) claimed TRANSFER_WRITE/TRANSFER_READ access against a
            // COMPUTE_SHADER-only stage mask — a real spec violation RADV tolerates but Intel's
            // Mesa ANV validation layer (and, per spec, any conformant driver) rejects. Build both
            // masks from the SAME conditions so they can never drift apart again.
            let mut src = vk::PipelineStageFlags::COMPUTE_SHADER;
            let mut src_access = vk::AccessFlags::SHADER_WRITE;
            if self.dirty_transfer.get() {
                src |= vk::PipelineStageFlags::TRANSFER;
                src_access |= vk::AccessFlags::TRANSFER_WRITE;
            }
            let mut dst = vk::PipelineStageFlags::COMPUTE_SHADER;
            let mut dst_access = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
            if dst_transfer {
                dst |= vk::PipelineStageFlags::TRANSFER;
                dst_access |= vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
            }
            if self.args_unfenced.replace(false) || self.indirect_pending.get() {
                // Someone reads GPU-written dispatch args: cover the indirect-command read.
                dst |= vk::PipelineStageFlags::DRAW_INDIRECT;
                dst_access |= vk::AccessFlags::INDIRECT_COMMAND_READ;
            }
            #[cfg(test)]
            if dst.contains(vk::PipelineStageFlags::DRAW_INDIRECT) {
                self.indirect_barriers.set(self.indirect_barriers.get() + 1);
            }
            let mb = vk::MemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access);
            // SAFETY: `self.cmd` is this recorder's open command buffer on `self.be.shared.device`,
            // and `mb` is a local barrier struct valid for this call.
            unsafe {
                self.be.shared.device.cmd_pipeline_barrier(
                    self.cmd.get(),
                    src,
                    dst,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
            self.dirty_transfer.set(false);
            *self.barriers.borrow_mut() += 1;
        }
    }
}
