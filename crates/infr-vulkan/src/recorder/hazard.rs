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

    /// Whether any of `spans` overlaps a write pending since the last barrier.
    fn writes_overlap(&self, spans: &[Span]) -> bool {
        hits(spans, &self.writes)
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
        let mut pending = self.pending.borrow_mut();
        let args_dirty = self
            .indirect_args
            .get()
            .is_some_and(|args| pending.writes_overlap(&[Span::whole(args)]));
        let barrier = pending.admit(
            reads,
            writes,
            dst_transfer,
            self.suppress.get(),
            self.full_barrier,
        );
        drop(pending);
        if barrier {
            let scope = HazardScope {
                src_transfer: self.dirty_transfer.get(),
                dst_transfer,
                // Only for arguments written since the last barrier that covered them: on Mesa ANV
                // the indirect read costs another stalling flush.
                indirect: self.args_unfenced.replace(false) || args_dirty,
            };
            #[cfg(test)]
            if scope.indirect {
                self.indirect_barriers.set(self.indirect_barriers.get() + 1);
            }
            self.hazard_barrier(scope);
            self.dirty_transfer.set(false);
            *self.barriers.borrow_mut() += 1;
        }
    }

    /// Record the barrier `scope` describes.
    fn hazard_barrier(&self, scope: HazardScope) {
        let device = &self.be.shared.device;
        let sync2 = self.be.shared.sync2;
        #[cfg(test)]
        let sync2 = sync2 && !crate::TEST_NO_SYNC2.with(std::cell::Cell::get);
        #[cfg(test)]
        self.last_hazard.set(Some((scope, sync2)));
        if sync2 {
            let mb = [scope.storage_barrier()];
            let dep = vk::DependencyInfo::default().memory_barriers(&mb);
            // SAFETY: `self.cmd` is this recorder's open command buffer on `device`, which has
            // `synchronization2` enabled and is Vulkan 1.3 or later (`sync2`), and `dep` and the
            // barrier it points at are locals valid for this call.
            unsafe { device.cmd_pipeline_barrier2(self.cmd.get(), &dep) };
        } else {
            let (src, dst, mb) = scope.shader_barrier();
            // SAFETY: `self.cmd` is this recorder's open command buffer on `device`, and `mb` is a
            // local barrier struct valid for this call.
            unsafe {
                device.cmd_pipeline_barrier(
                    self.cmd.get(),
                    src,
                    dst,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
        }
    }
}

/// What a hazard barrier orders besides compute work after compute work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct HazardScope {
    /// A copy or a fill wrote something since the last barrier.
    pub(super) src_transfer: bool,
    /// The consumer is a copy or a fill.
    pub(super) dst_transfer: bool,
    /// GPU-written dispatch arguments are read after it.
    pub(super) indirect: bool,
}

impl HazardScope {
    /// The barrier as `synchronization2` states it, naming storage accesses alone. Every kernel
    /// reads and writes device memory through storage buffers and device addresses only
    /// (`spirv::tests::every_built_shader_reads_memory_as_storage`), and both are storage accesses.
    /// `SHADER_READ` would name uniform and sampled reads too, and Mesa ANV then adds a second
    /// stalling flush that invalidates the constant and texture caches.
    ///
    /// Each access flag is set together with the stage that performs it: a flag no stage of its
    /// mask supports is invalid (VUID-VkMemoryBarrier2-srcAccessMask-03900 and its siblings).
    fn storage_barrier(self) -> vk::MemoryBarrier2<'static> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        let (mut src, mut wrote) = (Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_WRITE);
        if self.src_transfer {
            src |= Stage::ALL_TRANSFER;
            wrote |= Access::TRANSFER_WRITE;
        }
        let mut dst = Stage::COMPUTE_SHADER;
        let mut uses = Access::SHADER_STORAGE_READ | Access::SHADER_STORAGE_WRITE;
        if self.dst_transfer {
            dst |= Stage::ALL_TRANSFER;
            uses |= Access::TRANSFER_READ | Access::TRANSFER_WRITE;
        }
        if self.indirect {
            dst |= Stage::DRAW_INDIRECT;
            uses |= Access::INDIRECT_COMMAND_READ;
        }
        vk::MemoryBarrier2::default()
            .src_stage_mask(src)
            .src_access_mask(wrote)
            .dst_stage_mask(dst)
            .dst_access_mask(uses)
    }

    /// The same barrier for a device without `synchronization2`, whose flags cannot tell a storage
    /// read from the other shader reads: the source and destination stages, and the accesses.
    fn shader_barrier(
        self,
    ) -> (
        vk::PipelineStageFlags,
        vk::PipelineStageFlags,
        vk::MemoryBarrier<'static>,
    ) {
        use vk::{AccessFlags as Access, PipelineStageFlags as Stage};
        let (mut src, mut wrote) = (Stage::COMPUTE_SHADER, Access::SHADER_WRITE);
        if self.src_transfer {
            src |= Stage::TRANSFER;
            wrote |= Access::TRANSFER_WRITE;
        }
        let mut dst = Stage::COMPUTE_SHADER;
        let mut uses = Access::SHADER_READ | Access::SHADER_WRITE;
        if self.dst_transfer {
            dst |= Stage::TRANSFER;
            uses |= Access::TRANSFER_READ | Access::TRANSFER_WRITE;
        }
        if self.indirect {
            dst |= Stage::DRAW_INDIRECT;
            uses |= Access::INDIRECT_COMMAND_READ;
        }
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(wrote)
            .dst_access_mask(uses);
        (src, dst, mb)
    }
}

#[cfg(test)]
#[path = "hazard_tests.rs"]
mod tests;
