//! The `Recorder`'s dispatch chokepoints: the plain, wide (2-D split) and indirect forms every
//! op records through, and the grids a test captures from them.

use super::*;

// The grids dispatched on this test thread while a capture is open, each with its kernel: what
// `Recorder::dispatch3` and the eager `VulkanBackend::run_kernel` asked for, so a test can pin the
// workgroup count a dispatch site computes. Thread-scoped like `TEST_BDA_CHUNK_SIZES`, and off
// (`None`) until a test opens a capture. Compiled only under `cfg(test)`.
#[cfg(test)]
pub type TestGrids = Vec<(&'static str, [u32; 3])>;

#[cfg(test)]
thread_local! {
    static TEST_GRIDS: std::cell::RefCell<Option<TestGrids>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub fn note_test_grid(kernel: &'static str, grid: [u32; 3]) {
    TEST_GRIDS.with(|g| {
        if let Some(v) = g.borrow_mut().as_mut() {
            v.push((kernel, grid));
        }
    });
}

/// Run `f` and return what it returned with every grid it dispatched on this thread, in order.
#[cfg(test)]
pub fn capture_test_grids<R>(f: impl FnOnce() -> R) -> (R, TestGrids) {
    let prev = TEST_GRIDS.with(|g| g.replace(Some(Vec::new())));
    let r = f();
    let grids = TEST_GRIDS.with(|g| g.replace(prev)).unwrap_or_default();
    (r, grids)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    pub(super) fn dispatch(
        &self,
        k: ComputeKernel,
        buffers: &[vk::DescriptorBufferInfo],
        n_out: usize,
        push: &[u8],
        groups: u32,
    ) {
        self.dispatch3(k, buffers, n_out, push, groups, 1, 1);
    }

    /// The spec-guaranteed-minimum `VkPhysicalDeviceLimits::maxComputeWorkGroupCount[0]` (every
    /// conformant Vulkan implementation supports at least this many workgroups in dimension 0).
    /// Used as the safe split point below rather than threading the ACTUAL queried device limit
    /// through every GEMV call site — RDNA3/most desktop GPUs report a much larger x-limit, but an
    /// Intel A770 (Mesa ANV) enforces exactly the guaranteed minimum, and a wide GEMV (a
    /// ~150k-vocab lm_head, or `rows * gate_up_intermediate` at multi-row prefill) can dispatch
    /// past it in one dimension — the segfault-adjacent bug this splits around.
    pub(crate) const MAX_GROUP_COUNT_X: u32 = 65_535;

    /// Dispatch a FLAT `n`-workgroup 1-D grid, splitting into a safe 2-D grid
    /// (`MAX_GROUP_COUNT_X` × `ceil(n / MAX_GROUP_COUNT_X)`) whenever `n` would otherwise exceed
    /// the guaranteed limit. Every paired shader recovers the flat index as
    /// `gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x` (identical to `gl_WorkGroupID.x`
    /// when `gy == 1`, i.e. a total no-op for every dispatch that already fit in one dimension) and
    /// bounds-checks it against the true element count, since `gx * gy` can overshoot `n` when
    /// `n` isn't a multiple of `gx` — those padding workgroups must return immediately without
    /// touching any buffer. The split is taken on every device, not only those that enforce the
    /// guaranteed minimum, and real shapes reach it: a dense 4096-wide model's default prefill
    /// chunk already gives `quant_q8` a wider grid.
    pub(super) fn dispatch_wide(
        &self,
        k: ComputeKernel,
        buffers: &[vk::DescriptorBufferInfo],
        n_out: usize,
        push: &[u8],
        n: u32,
    ) {
        let (gx, gy) = Self::wide_grid(n, Self::split_point_x());
        if gy == 1 {
            self.dispatch3(k, buffers, n_out, push, gx, 1, 1);
        } else {
            let max_x = gx;
            if self.be.cfg().debug.wide_dispatch {
                tracing::info!(
                    "[infr] dispatch_wide SPLIT kernel={:?} n={n} -> gx={max_x} gy={gy}",
                    k.name,
                );
            }
            #[cfg(test)]
            super::tests::WIDE_SPLITS.with(|c| c.set(c.get() + 1));
            self.dispatch3(k, buffers, n_out, push, max_x, gy, 1);
        }
    }

    /// The `(x, y)` grid [`dispatch_wide`](Self::dispatch_wide) records for `n` workgroups with the
    /// x dimension capped at `max_x`: `(n, 1)` when it fits, else `max_x` columns and as many rows
    /// as cover `n` (the last row's tail being padding workgroups).
    pub(crate) fn wide_grid(n: u32, max_x: u32) -> (u32, u32) {
        if n <= max_x {
            (n, 1)
        } else {
            (max_x, n.div_ceil(max_x))
        }
    }

    /// Where [`dispatch_wide`](Self::dispatch_wide) splits: always
    /// [`MAX_GROUP_COUNT_X`](Self::MAX_GROUP_COUNT_X) outside this crate's unit tests. Those can
    /// lower it, because a device whose real limit is far above the guaranteed minimum (RADV)
    /// never splits a grid small enough to test, so neither the split nor the paired shader's
    /// index recovery would otherwise run.
    pub(crate) fn split_point_x() -> u32 {
        #[cfg(test)]
        if let Some(x) = super::tests::WIDE_SPLIT_AT.with(std::cell::Cell::get) {
            return x;
        }
        Self::MAX_GROUP_COUNT_X
    }

    /// Like [`Self::dispatch`], but the workgroup count comes from `args` (a GPU-written
    /// `[gx,gy,gz]` u32 triple at `args_off` — vkCmdDispatchIndirect). `args` joins the hazard
    /// reads, and the next barrier `sync` records after they are written covers the indirect-command
    /// read. Later passes over the same arguments need no more than that, so their barriers leave it
    /// out.
    ///
    /// # Safety
    /// - `args` is a buffer of this backend (each is created with the indirect-buffer usage) that
    ///   lives until the recording's submissions have completed.
    /// - It holds three u32 at `args_off`, a multiple of 4, and when the dispatch runs they are
    ///   group counts within the device's `maxComputeWorkGroupCount`.
    /// - If the GPU writes them, a barrier after the write covers the indirect-command read. Every
    ///   writer ([`Self::attn_live_prologue`], [`Self::moe_paged_hit`]) sets `args_unfenced`, so the
    ///   next barrier `sync` records does, whatever that barrier is for, and it then holds for every
    ///   later command on the queue, in later recordings too. It comes before the first pass over
    ///   the arguments, which reads what was written. A new writer has to set the flag as well.
    /// - If a copy or a fill writes them, no other barrier that `sync` records comes between it
    ///   and the first pass over them: such a write sets no flag, so only a barrier recorded while
    ///   it is still pending covers the indirect read.
    pub(super) unsafe fn dispatch_indirect(
        &self,
        k: ComputeKernel,
        buffers: &[vk::DescriptorBufferInfo],
        n_out: usize,
        push: &[u8],
        args: vk::Buffer,
        args_off: u64,
    ) {
        if k.is_unbuilt() {
            self.skip_dispatch(self.be.build_error(&k));
            return;
        }
        if let Err(why) = k.check_call(buffers.len(), push.len()) {
            self.skip_dispatch(be(why));
            return;
        }
        if let Err(e) = take_no_indirect_work_tag(&self.work_next, k.name) {
            self.skip_dispatch(e);
            return;
        }
        // Auto-label (INFR_PROF_OPS): every dispatch stamps a timestamp tagged with its kernel name
        // — the chokepoint knows the kernel, so no op method needs a manual stamp call. Placed
        // before `sync` so a barrier's cost lands in the op it fences (same as the old
        // stamp-at-op-start convention). One `prof_ops` branch when profiling is off.
        self.stamp(k.name, buffers, n_out);
        let n = buffers.len();
        let split = n - n_out;
        // Stack scratch (no per-dispatch `Vec`): reads get `args` appended (the indirect-command
        // read joins the hazard reads), writes are the trailing `n_out` bindings.
        let mut all_reads = [hazard::Span::NULL; MAX_DISPATCH_BINDINGS + 1];
        for (i, b) in buffers[..split].iter().enumerate() {
            all_reads[i] = hazard::Span::bound(b);
        }
        all_reads[split] = hazard::Span::whole(args);
        let mut write_bufs = [hazard::Span::NULL; MAX_DISPATCH_BINDINGS];
        for (i, b) in buffers[split..].iter().enumerate() {
            write_bufs[i] = hazard::Span::bound(b);
        }
        self.indirect_args.set(Some(args));
        self.sync(&all_reads[..split + 1], &write_bufs[..n_out], false);
        self.indirect_args.set(None);
        if let Err(e) = self.bind_descriptors(k, buffers) {
            self.skip_dispatch(e);
            return;
        }
        let device = &self.be.shared.device;
        // SAFETY: the recorder's open command buffer (a recorder is one thread's), with `k`'s
        // layout and a push of its length (`check_call`); `args` is the caller's.
        unsafe {
            if k.push_size > 0 {
                device.cmd_push_constants(
                    self.cmd.get(),
                    k.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
            device.cmd_dispatch_indirect(self.cmd.get(), args, args_off);
        }
    }

    /// In place of a dispatch that cannot be recorded (its kernel did not build, the call is not
    /// the kernel's, its grid is past the device's limits, or no descriptor set could be allocated
    /// for it): drop what was said about the dispatch and fail the recording with `e`.
    #[cold]
    fn skip_dispatch(&self, e: infr_core::error::Error) {
        self.work_next.set(None);
        self.next_label.set(None);
        self.fail(e);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the kernel, what it binds and pushes, and the grid's three dimensions"
    )]
    pub(super) fn dispatch3(
        &self,
        k: ComputeKernel,
        buffers: &[vk::DescriptorBufferInfo],
        n_out: usize,
        push: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) {
        if k.is_unbuilt() {
            self.skip_dispatch(self.be.build_error(&k));
            return;
        }
        if let Err(why) = k.check_call(buffers.len(), push.len()) {
            self.skip_dispatch(be(why));
            return;
        }
        if let Err(why) = self.be.kernel_limits().check_grid(k.name, [gx, gy, gz]) {
            self.skip_dispatch(be(why));
            return;
        }
        // Auto-label (INFR_PROF_OPS): see `dispatch_indirect` — kernel-name timestamp per dispatch.
        self.stamp(k.name, buffers, n_out);
        // The last `n_out` bound buffers are outputs; the rest are inputs. Inputs keep in-place
        // buffers (e.g. rope x==y) so a RAW from a prior op is still seen. Their ranges are copied
        // into one stack array (no per-dispatch `Vec`); reads/writes are then subslices of it.
        let n = buffers.len();
        let split = n - n_out;
        let mut spans = [hazard::Span::NULL; MAX_DISPATCH_BINDINGS];
        for (i, b) in buffers.iter().enumerate() {
            spans[i] = hazard::Span::bound(b);
        }
        self.sync(&spans[..split], &spans[split..n], false);
        if let Err(e) = self.bind_descriptors(k, buffers) {
            self.skip_dispatch(e);
            return;
        }
        let device = &self.be.shared.device;

        // SAFETY: `self.cmd` is this recorder's open command buffer on `device`,
        // `k.pipeline_layout` was built on `device`, and `k.check_call` verified
        // `push.len() == k.push_size`.
        unsafe {
            if k.push_size > 0 {
                device.cmd_push_constants(
                    self.cmd.get(),
                    k.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
        }
        #[cfg(test)]
        note_test_grid(k.name, [gx, gy, gz]);
        self.record_dispatch(k, buffers, push, [gx, gy, gz]);
    }
}

/// Takes any pending work tag from `slot` and refuses it: indirect dispatches have GPU-written
/// grids, so the host work model cannot estimate or split them, and a stale tag left over from an
/// earlier op must fail the recording in release builds rather than being dropped silently.
pub(super) fn take_no_indirect_work_tag(
    slot: &std::cell::Cell<Option<crate::work::WorkTag>>,
    kernel: &str,
) -> Result<()> {
    if let Some(tag) = slot.take() {
        return Err(be(format!(
            "vulkan recorder: indirect dispatch {kernel} found a stale work tag \
             (family={:?}, flops={}) — indirect grids cannot be estimated or split by the \
             work model",
            tag.family, tag.flops
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::take_no_indirect_work_tag;
    use crate::work::{Family, Split, WorkTag};

    #[test]
    fn an_indirect_dispatch_refuses_and_clears_a_stale_work_tag() {
        let slot = Cell::new(None);
        take_no_indirect_work_tag(&slot, "moe_indirect").expect("untagged indirect dispatch");
        assert_eq!(slot.get(), None);

        let tag = WorkTag {
            family: Family::Int8,
            flops: 12_345,
            split: Split::Flat,
        };
        slot.set(Some(tag));
        let err = take_no_indirect_work_tag(&slot, "moe_indirect")
            .expect_err("stale work tag must be refused")
            .to_string();
        assert_eq!(slot.get(), None, "stale tag must be cleared on refusal");
        assert!(err.contains("moe_indirect"), "{err}");
        assert!(err.contains("Int8"), "{err}");
        assert!(err.contains("12345"), "{err}");
    }
}
