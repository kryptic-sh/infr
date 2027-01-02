//! Counters and reports a backend keeps about its own work.

use super::*;

/// RAII scope for a weight-load progress bar (see [`VulkanBackend::weight_progress`]). While alive,
/// `BufferUsage::Weights` allocations advance the bar and staged uploads go through the staging
/// ring; on drop the ring is drained and freed, and the bar finishes and clears.
pub struct WeightProgress {
    pub(crate) shared: Arc<VulkanShared>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Drop for WeightProgress {
    fn drop(&mut self) {
        // Drain the staging ring FIRST: its copies may still be in flight (we fence per slot
        // instead of stalling the queue per tensor), and the ring's slots are freed here.
        self.shared.drain_staging_ring();
        if let Some(pb) = self
            .shared
            .weight_pb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            infr_core::progress::retire(&pb);
        }
    }
}

impl infr_core::backend::ProgressScope for WeightProgress {}

/// [`VulkanBackend::i8cm_kq_counts`]: totals since the backend was built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct I8cmKqCounts {
    /// GEMMs recorded at the 128x128 tile.
    pub large_tile: u64,
    /// GEMMs recorded at the 64x64 tile.
    pub medium_tile: u64,
    /// Activation quant passes recorded for those GEMMs.
    pub quant_passes: u64,
}

/// What [`VulkanBackend::note_i8cm_kq`] counts.
#[derive(Clone, Copy, Debug)]
pub enum I8cmKqEvent {
    LargeTile,
    MediumTile,
    QuantPass,
}

/// [`VulkanBackend::paged_handoff_counts`]: totals since the backend was built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagedHandoffCounts {
    /// Speculative full-forward attempts recorded by the opt-in paged-MoE decode handoff.
    pub attempts: u64,
    /// Attempts whose per-layer GPU hit-checks all reported a full hit (no fallback). If an alias
    /// promotion lands between `prepare` and the forward's alias lock, that layer's slot skips
    /// the hit-check and its zero-initialised miss flag stays clear, so the attempt still counts
    /// here (correctness is unaffected by the missed check).
    pub hits: u64,
    /// Attempts with at least one miss: state was rolled back and the synchronous path reran.
    pub misses: u64,
    /// Direct paged id-GEMV dispatches recorded (`linear_native_id_multi_paged`).
    pub idm_direct: u64,
    /// Indirect paged id-GEMV dispatches recorded (`linear_native_id_multi_paged_indirect`).
    pub idm_indirect: u64,
}

/// What [`VulkanBackend::note_paged_handoff`] counts.
#[derive(Clone, Copy, Debug)]
pub enum PagedHandoffEvent {
    Attempt,
    Hit,
    Miss,
    IdmDirect,
    IdmIndirect,
}

/// [`VulkanBackend::linear_tier_counts`]: totals since the backend was built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinearTierCounts {
    /// int8 multi-row GEMVs (`Recorder::linear_mmv_mrow_at`) recorded at two or more rows.
    pub mrow_int8: u64,
    /// Dequant multi-row GEMVs (`Recorder::linear_native_mrow_at`).
    pub mrow_dequant: u64,
    /// Packed-int8-dot K-quant GEMMs (`Recorder::matmul_dp4a_kq`).
    pub dp4a_kq: u64,
}

/// What [`VulkanBackend::note_linear_tier`] counts.
#[derive(Clone, Copy, Debug)]
pub enum LinearTierEvent {
    MrowInt8,
    MrowDequant,
    Dp4aKq,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Names of every compute kernel this backend has BUILT so far — the `kernel`/`kernel_sg`
    /// cache keys, which are also the `INFR_PROF_OPS` labels. Sorted.
    ///
    /// For tests that need to assert WHICH kernel a dispatch path selected. A parity test between
    /// two kernel variants is vacuous if the selector quietly sent both legs to the same one, and
    /// nothing else in the API makes that observable: the choice happens inside `Recorder` and
    /// leaves no trace in the output (which is the whole point when the variants agree bitwise).
    pub fn built_kernel_names(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = self
            .shared
            .kernels
            .lock()
            .expect("kernels lock poisoned")
            .keys()
            .copied()
            .collect();
        v.sort_unstable();
        v
    }

    /// Names of every compute kernel this backend has requested since creation or the last
    /// [`Self::reset_run_state`], sorted. On a fresh backend this equals
    /// [`Self::built_kernel_names`]; on a reused resident backend it reports only the current
    /// run's kernels rather than pipelines cached by earlier runs.
    pub fn used_kernel_names(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = self
            .shared
            .used_kernels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .copied()
            .collect();
        v.sort_unstable();
        v
    }

    /// Reset per-run counters, kernel usage tracking, precision log and KV spill reserve so a
    /// reused resident backend starts its next run isolated from earlier runs. Compiled pipelines,
    /// bound weight buffers and device/tuning state are preserved.
    pub fn reset_run_state(&self) {
        self.shared
            .used_kernels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.shared.precision.reset();
        self.shared.decode_recordings.store(0, Ordering::Relaxed);
        self.shared.chains_unpaced.store(0, Ordering::Relaxed);
        *self
            .shared
            .decode_refusal
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.shared
            .replay_rebound_logged
            .store(false, Ordering::Relaxed);
        let live = self.shared.act_live.load(Ordering::Relaxed);
        self.shared.act_peak.store(live, Ordering::Relaxed);
        self.shared.kv_spill_reserve.store(0, Ordering::Relaxed);
        self.shared.kv_spill.reset();
        self.shared.static_executes.store(0, Ordering::Relaxed);
        for c in &self.shared.i8cm_kq_counts {
            c.store(0, Ordering::Relaxed);
        }
        for c in &self.shared.linear_tier_counts {
            c.store(0, Ordering::Relaxed);
        }
        for c in &self.shared.paged_handoff {
            c.store(0, Ordering::Relaxed);
        }
        self.shared.arena_barriers.store(0, Ordering::Relaxed);
        self.shared.work_splits.store(0, Ordering::Relaxed);
        self.shared.work_split_ranges.store(0, Ordering::Relaxed);
        self.shared
            .last_forward_dispatches
            .store(0, Ordering::Relaxed);
        self.shared.work_estimated_ns.store(0, Ordering::Relaxed);
        self.shared.dense_epoch_move_in.store(0, Ordering::Relaxed);
    }

    /// Whether a failed or timed-out GPU wait has poisoned this backend (`gpu_wait.rs`).
    /// A poisoned backend must never be reused.
    pub fn is_poisoned(&self) -> bool {
        self.shared.poisoned()
    }

    /// The parameters in the cache key of each cached `name` pipeline, for a test to check which
    /// build a route dispatched.
    #[cfg(test)]
    pub(crate) fn built_kernel_params(&self, name: &str) -> Vec<crate::spec::KernelParams> {
        let map = self.shared.kernels.lock().expect("kernels lock poisoned");
        map.get(name)
            .into_iter()
            .flat_map(|by_params| by_params.keys().filter_map(|&p| p))
            .collect()
    }

    /// Start recording which data type each dispatch computes in, for [`Self::precision`]. Call it
    /// on a fresh backend: a recording made before it is not seen. Off by default, where it costs
    /// one bool per dispatch.
    pub fn record_precision(&self) {
        self.shared
            .precision
            .resolve_orders(&self.shared.tuning_report.device);
        self.shared.precision.enable();
    }

    /// Which data type the dispatches recorded since [`Self::record_precision`] computed in, per
    /// phase the runner marked (`Backend::op_phase`); empty when recording is off.
    pub fn precision(&self) -> infr_core::precision::PrecisionReport {
        self.shared.precision.report()
    }

    /// Close the last op of a forward in the precision log.
    pub(crate) fn precision_end(&self) {
        self.shared.precision.end_op();
    }

    pub(crate) fn precision_log(&self) -> &precision::PrecisionLog {
        &self.shared.precision
    }

    /// How many record-once decode recordings this backend has made. A caller that compiles one
    /// decode plan and executes it for every token records it once (again only if a bound buffer
    /// changes); one that compiles a plan per token records once per token on an eligible graph,
    /// and never on an ineligible one. The first is the fast decode path, and the output alone
    /// cannot tell it from the others, so this is how a test sees which one ran.
    pub fn decode_recordings(&self) -> u64 {
        self.shared.decode_recordings.load(Ordering::Relaxed)
    }

    /// Why this backend would not replay the last graph it compiled, by the refusal's name
    /// (`Mla`, `F32Rope`, ..), or `None` when it would or none was compiled. A generation that
    /// compiles a plan per token leaves its last decode step's reason here.
    pub fn decode_refusal(&self) -> Option<&'static str> {
        *self
            .shared
            .decode_refusal
            .lock()
            .expect("decode refusal poisoned")
    }

    pub(crate) fn note_decode_refusal(&self, refusal: Option<&'static str>) {
        *self
            .shared
            .decode_refusal
            .lock()
            .expect("decode refusal poisoned") = refusal;
    }

    /// How many chained decodes this backend declined because the KV cache's pace allowed no two
    /// steps in one submit: a new cache, a jump in depth, or a slow step. Each cost one step run
    /// alone.
    pub fn chains_unpaced(&self) -> u64 {
        self.shared.chains_unpaced.load(Ordering::Relaxed)
    }

    /// Test hook: move the dense streaming session's placement epoch
    /// (`pager::DensePagerSession::placement_epoch`) just before the `n`th decode replay from now
    /// checks it (`n >= 1`; `0` cancels a pending move). Nothing is re-placed, so a correct
    /// replay re-records once and decodes the same tokens; [`Self::decode_recordings`] shows the
    /// second recording. A backend that does not replay a streamed decode never counts down.
    pub fn force_dense_epoch_move_after(&self, n: u64) {
        self.shared.dense_epoch_move_in.store(n, Ordering::Relaxed);
    }

    /// Count one decode replay down toward [`Self::force_dense_epoch_move_after`]'s move: `true`
    /// for the one that reaches it.
    pub(crate) fn take_dense_epoch_move(&self) -> bool {
        self.shared
            .dense_epoch_move_in
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok_and(|was| was == 1)
    }

    /// How many calls to the adapter's `execute_static` this backend has made since it was built.
    /// The record-once decode replay also records op by op and is not counted. A layer-major
    /// prefill makes one per (layer, chunk) and a chunk-major one one per chunk, which the output
    /// cannot show, so this is how a test sees which order ran.
    pub fn static_executes(&self) -> u64 {
        self.shared.static_executes.load(Ordering::Relaxed)
    }

    pub(crate) fn note_static_execute(&self) {
        self.shared.static_executes.fetch_add(1, Ordering::Relaxed);
    }

    /// How many speculative paged-MoE decode handoff attempts this backend has made, how they
    /// ended, and which paged id-GEMV dispatch form it recorded. The output alone cannot show
    /// that a full-hit decode skipped the router readback or that a miss fell back, so tests read
    /// this alongside the segment-cut counters.
    pub fn paged_handoff_counts(&self) -> PagedHandoffCounts {
        let c = |i: usize| self.shared.paged_handoff[i].load(Ordering::Relaxed);
        PagedHandoffCounts {
            attempts: c(0),
            hits: c(1),
            misses: c(2),
            idm_direct: c(3),
            idm_indirect: c(4),
        }
    }

    /// Count one paged-MoE decode handoff event for [`Self::paged_handoff_counts`].
    pub(crate) fn note_paged_handoff(&self, event: PagedHandoffEvent) {
        let i = match event {
            PagedHandoffEvent::Attempt => 0,
            PagedHandoffEvent::Hit => 1,
            PagedHandoffEvent::Miss => 2,
            PagedHandoffEvent::IdmDirect => 3,
            PagedHandoffEvent::IdmIndirect => 4,
        };
        self.shared.paged_handoff[i].fetch_add(1, Ordering::Relaxed);
    }

    /// How many arena barriers (`Recorder::arena_stream_barrier`) this backend has recorded since
    /// it was built — the explicit ordering around a pager's staging copies into a pointer-read
    /// arena, dense and MoE alike. A dense streaming forward records two per block it copies and
    /// none for a block that is already resident.
    pub fn arena_barriers(&self) -> u64 {
        self.shared.arena_barriers.load(Ordering::Relaxed)
    }

    pub(crate) fn note_arena_barrier(&self) {
        self.shared.arena_barriers.fetch_add(1, Ordering::Relaxed);
    }

    /// Whether prefill Linears on Q4_K/Q5_K/Q6_K weights take the int8 cooperative-matrix GEMM
    /// on this backend (see `i8cm_kq_ready`): a test asks this to know which numerics it scores,
    /// and to say so when it skips.
    pub fn int8_coopmat_prefill(&self) -> bool {
        self.i8cm_kq_ready()
    }

    /// Whether the int8 cooperative-matrix GEMMs dispatch their gfx12-layout builds, whose kernel
    /// names end in `_gfx12`: the init-time layout probe found this device's accumulator fragment
    /// in the gfx12 (RDNA4) layout. A test that asserts which kernel a Linear took names the
    /// build with it.
    pub fn int8_coopmat_gfx12(&self) -> bool {
        self.i8cm_build_layout() == crate::caps::I8cmLayout::Gfx12Blocked
    }

    /// How many int8 coopmat K-quant GEMMs this backend has recorded, per tile, and how many
    /// activation quant passes their Linears recorded (one fewer per Linear that reused the
    /// previous one's). The output cannot show which GEMM or how many quant passes ran, so this
    /// is how a test sees it.
    pub fn i8cm_kq_counts(&self) -> I8cmKqCounts {
        let c = |i: usize| self.shared.i8cm_kq_counts[i].load(Ordering::Relaxed);
        I8cmKqCounts {
            large_tile: c(0),
            medium_tile: c(1),
            quant_passes: c(2),
        }
    }

    /// Count one recorded int8 coopmat K-quant GEMM, or one activation quant pass of such a
    /// Linear, for [`Self::i8cm_kq_counts`].
    pub(crate) fn note_i8cm_kq(&self, what: I8cmKqEvent) {
        let i = match what {
            I8cmKqEvent::LargeTile => 0,
            I8cmKqEvent::MediumTile => 1,
            I8cmKqEvent::QuantPass => 2,
        };
        self.shared.i8cm_kq_counts[i].fetch_add(1, Ordering::Relaxed);
    }

    /// How many multi-row GEMVs (int8 and dequant, two or more rows) and packed-int8-dot K-quant
    /// GEMMs this backend has recorded. Like [`Self::i8cm_kq_counts`], these are kernel choices
    /// the output cannot show — the alternatives agree to within rounding — so a test reads them
    /// here.
    pub fn linear_tier_counts(&self) -> LinearTierCounts {
        let c = |i: usize| self.shared.linear_tier_counts[i].load(Ordering::Relaxed);
        LinearTierCounts {
            mrow_int8: c(0),
            mrow_dequant: c(1),
            dp4a_kq: c(2),
        }
    }

    /// Count one recorded Linear kernel for [`Self::linear_tier_counts`].
    pub(crate) fn note_linear_tier(&self, what: LinearTierEvent) {
        let i = match what {
            LinearTierEvent::MrowInt8 => 0,
            LinearTierEvent::MrowDequant => 1,
            LinearTierEvent::Dp4aKq => 2,
        };
        self.shared.linear_tier_counts[i].fetch_add(1, Ordering::Relaxed);
    }

    /// Count the estimated GPU time of one dispatch the work bound was told about.
    pub(crate) fn note_work_estimated(&self, est_ns: u64) {
        self.shared
            .work_estimated_ns
            .fetch_add(est_ns, Ordering::Relaxed);
    }

    /// Count one dispatch the work bound recorded as `ranges` ranges (`crate::work`).
    pub(crate) fn note_work_split(&self, ranges: u32) {
        self.shared.work_splits.fetch_add(1, Ordering::Relaxed);
        self.shared
            .work_split_ranges
            .fetch_add(u64::from(ranges), Ordering::Relaxed);
    }

    /// The ranges recorded for every dispatch [`Self::work_splits`] counts: each range is a
    /// dispatch of its own, so a forward's dispatch count grows by the ranges less the dispatches
    /// they replace.
    pub fn work_split_ranges(&self) -> u64 {
        self.shared.work_split_ranges.load(Ordering::Relaxed)
    }

    /// The dispatch count the last completed forward reported to the submit splitter
    /// (`observe_forward`), the divisor of its measured time per dispatch.
    pub fn last_forward_dispatches(&self) -> u64 {
        self.shared.last_forward_dispatches.load(Ordering::Relaxed)
    }

    /// Dispatches this backend's work bound has recorded as several ranges, because their
    /// estimated GPU time passed `submit.budget_ms`, since the backend was created.
    pub fn work_splits(&self) -> u64 {
        self.shared.work_splits.load(Ordering::Relaxed)
    }

    /// The kernels whose dispatches the work bound has cut into ranges in this backend (each had
    /// a `DISPATCH_BASE` twin built), sorted.
    pub fn split_kernels(&self) -> Vec<&'static str> {
        let mut v: Vec<_> = self
            .shared
            .base_pipelines
            .lock()
            .expect("base_pipelines lock poisoned")
            .keys()
            .map(|&(name, _)| name)
            .collect();
        v.sort_unstable();
        v
    }

    /// The throughput the work bound has learned for each kernel in this backend, from a timed
    /// dispatch or from a segment's GPU time, in GFLOP/s, sorted by kernel name: what its
    /// estimates use in place of `submit.prior_gflops`.
    pub fn work_measured_gflops(&self) -> Vec<(&'static str, f64)> {
        self.shared.work.measured_gflops()
    }

    /// Begin a "loading weights" progress bar covering `total_bytes` (pass `None` for an
    /// indeterminate byte spinner when the total isn't known up front). Every subsequent
    /// `BufferUsage::Weights` allocation advances it automatically — the ticking lives in `alloc`,
    /// so a model loader cannot forget it; it only has to open the scope once. The returned guard
    /// finishes and clears the bar on drop, so the bar's lifetime is the loader's scope.
    pub(crate) fn weight_progress_scope(&self, total_bytes: Option<u64>) -> WeightProgress {
        // Weights are read by 64-bit device address and sub-allocate from the BDA arena
        // (`bda_weight_alloc`, opened lazily on the first `Weights` alloc); there is no separate
        // up-front SSBO reservation or ReBAR direct-write path to arm here. The upload path is the
        // reused, pipelined staging ring (`upload_staged_ring`) on every device.
        let pb = infr_core::progress::bar(
            total_bytes,
            "loading weights",
            infr_core::progress::Unit::Bytes,
        );
        *self
            .shared
            .weight_pb
            .lock()
            .expect("weight_pb lock poisoned") = Some(pb);
        WeightProgress {
            shared: self.shared.clone(),
        }
    }
}
