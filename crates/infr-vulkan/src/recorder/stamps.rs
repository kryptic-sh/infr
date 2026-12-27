//! The `Recorder`'s account of what it records: the dispatch count, the first and last kernel,
//! the profiling labels and the timestamp stamped before each dispatch.

use std::collections::HashSet;

use super::*;

/// Intern a profiling shape label, leaking each DISTINCT string at most ONCE and handing back the
/// same `&'static str` for every later occurrence.
///
/// WHY AN INTERNER AND NOT `Box::leak`. The timestamp-label plumbing wants a `&'static str`, and
/// the obvious way to satisfy that from a `format!` is `Box::leak`. But the shape itemizers that
/// build these labels ([`Recorder::label_gemv`] / [`Recorder::label_gemm`]) run at RECORD time,
/// not at graph-build time: `execute_static` re-walks `for op in &graph.ops` and re-records every
/// dispatch on EVERY execute. A per-call `Box::leak` therefore leaked one small string per op per
/// forward pass — on a ~400-op graph at 50 tok/s that is ~20k leaked strings a second, on the
/// order of tens of MB per minute, growing without bound for as long as the profile runs. The
/// `next_label.get().is_none()` guard did not help: it only skips labels that an explicit
/// `label_next` already claimed, it is not a shape registry.
///
/// The set of DISTINCT shape strings a model produces is tiny and fixed — a few dozen, one per
/// (kernel, m, k, n) combination in the graph — so interning turns an unbounded per-token leak
/// into a bounded one-time cost, while keeping the `&'static str` the label plumbing needs.
///
/// The `Mutex` is fine here: this function is only ever reached under INFR_PROF_OP_SHAPES. The
/// non-profiling path never calls it, never formats a string, and never touches this lock —
/// callers check `self.op_shapes` first. A poisoned lock is recovered rather than propagated: a
/// panic elsewhere must not turn profiling into a second, unrelated crash.
pub(super) fn intern_label(s: String) -> &'static str {
    static INTERN: std::sync::LazyLock<std::sync::Mutex<HashSet<&'static str>>> =
        std::sync::LazyLock::new(|| std::sync::Mutex::new(HashSet::new()));
    let mut set = INTERN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&hit) = set.get(s.as_str()) {
        return hit;
    }
    let leaked: &'static str = Box::leak(s.into_boxed_str());
    set.insert(leaked);
    leaked
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Dispatches recorded into this command buffer so far — the submit splitter's trigger.
    pub fn dispatches(&self) -> usize {
        self.dispatches.get()
    }

    /// Dispatches recorded through this recorder in all: the open command buffer's and those of
    /// every buffer it already submitted itself (a dispatch cut into ranges, `work_cut`). What a
    /// forward reports for the recorder it finishes with a blocking [`Self::finish`];
    /// `PendingSegment::dispatches` is the same total for one finished without waiting.
    pub fn total_dispatches(&self) -> usize {
        self.dispatches.get() + self.flushed_dispatches.get()
    }

    /// This command buffer as a failed wait names it.
    pub(super) fn submit_desc(&self) -> SubmitDesc {
        SubmitDesc {
            dispatches: self.dispatches.get(),
            first: self.first_op.get(),
            last: self.last_op.get(),
        }
    }

    /// Override the label of the NEXT dispatch's timestamp (INFR_PROF_OPS). Consumed once — a
    /// pre-set override wins over the automatic kernel-name label AND over the shape itemizers
    /// below. No-op without prof_ops.
    pub fn label_next(&self, label: &'static str) {
        if self.prof_ops {
            self.next_label.set(Some(label));
        }
    }

    /// Shape-itemize the next GEMV-class dispatch: with INFR_PROF_OP_SHAPES set (on top of
    /// INFR_PROF_OPS), its label becomes `kind:mM:in_fxout_f` (e.g. `mmvr:m4:1536x24576`) instead of
    /// the bare kernel name, splitting the bucket per route and per projection shape. This is
    /// what made the E2B pp4 63%-GEMV attribution actionable (llama.cpp's perf logger itemizes
    /// per shape; a flat bucket didn't). A pending `label_next` override wins. Profiling-only:
    /// without `op_shapes` this does nothing at all — no format, no lock, no allocation.
    pub(super) fn label_gemv(&self, kind: &'static str, rows: usize, in_f: usize, out_f: usize) {
        if self.op_shapes && self.next_label.get().is_none() {
            let s = intern_label(format!("{kind}:m{rows}:{in_f}x{out_f}"));
            self.next_label.set(Some(s));
        }
    }

    /// Shape-itemize the next GEMM-class dispatch (`kernel:mM:kxn` under INFR_PROF_OP_SHAPES —
    /// same rationale as [`label_gemv`](Self::label_gemv)). Profiling-only; zero work when
    /// `op_shapes` is off.
    pub(super) fn label_gemm(&self, kernel: &str, m: usize, k: usize, n: usize) {
        if self.op_shapes && self.next_label.get().is_none() {
            let s = intern_label(format!("{kernel}:m{m}:{k}x{n}"));
            self.next_label.set(Some(s));
        }
    }

    /// Query-pool capacity (timestamps per recorder). Stamps past `MAX_TS - 1` (one slot is
    /// reserved for the closing timestamp in `finish`) are dropped and counted.
    pub(super) const MAX_TS: u32 = 65536;

    /// Record a profiling timestamp (BOTTOM_OF_PIPE) tagged with an op label, if INFR_PROF_OPS.
    /// Called automatically at the dispatch chokepoints with the kernel name — op methods no
    /// longer stamp by hand (use [`label_next`](Self::label_next) to override a too-generic
    /// kernel name).
    pub(super) fn stamp(
        &self,
        label: &'static str,
        buffers: &[vk::DescriptorBufferInfo],
        n_out: usize,
    ) {
        // Every dispatch funnels through here, so this is also where the recorder counts them —
        // the submit splitter (`Recorder::dispatches`) needs the count whether or not INFR_PROF_OPS
        // is on — and where the precision log files them, with the buffers they bind.
        self.dispatches.set(self.dispatches.get() + 1);
        if self.math_on {
            let mut keys = [(0u64, 0u64); MAX_DISPATCH_BINDINGS];
            for (k, b) in keys.iter_mut().zip(buffers) {
                *k = (vk::Handle::as_raw(b.buffer), b.offset);
            }
            self.be
                .precision_log()
                .dispatched(label, &keys[..buffers.len()], n_out);
        }
        if self.first_op.get().is_none() {
            self.first_op.set(Some(label));
        }
        self.prev_last_op.set(self.last_op.replace(Some(label)));
        if !self.prof_ops {
            return;
        }
        let label = self.next_label.take().unwrap_or(label);
        let idx = self.ts_labels.borrow().len() as u32;
        if idx >= Self::MAX_TS - 1 {
            self.ts_dropped.set(self.ts_dropped.get() + 1);
            return;
        }
        // SAFETY: `self.cmd` is this recorder's open command buffer on `self.be.shared.device`;
        // `self.prof_ops` is true so `self.query_pool` was created with `MAX_TS` reset queries,
        // and `idx < MAX_TS - 1` is in bounds.
        unsafe {
            self.be.shared.device.cmd_write_timestamp(
                self.cmd.get(),
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.query_pool,
                idx,
            );
        }
        self.ts_labels.borrow_mut().push(label);
    }
}
