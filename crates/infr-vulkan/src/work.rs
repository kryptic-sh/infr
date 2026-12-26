//! The work bound on one dispatch and one submit (`docs/internals/dispatch.md`).
//!
//! A driver watchdog drops a GPU's work when one submit runs too long: on AMD's Windows driver
//! an engine reset (`LiveKernelEvent` 0x141), on Linux amdgpu's job timeout. A bound on
//! dispatches per submit (`VulkanShared::submit_dispatch_cap`) cannot see a dispatch that is
//! heavy on its own, which a slow device meets at a large batch: a prefill GEMV over 512 rows on
//! the 2-CU integrated GPU here is one 1.5 s dispatch. So the heavy prefill GEMMs and GEMVs, the
//! non-coopmat flash prefill attention and latent attention say what they cost before they are
//! recorded (`Recorder::work_next`), and the recorder
//!
//! - splits a dispatch whose estimate passes the budget into several dispatches over ranges of
//!   its workgroup grid (`vkCmdDispatchBase`), each in a submit of its own and each running the
//!   same shader on the same inputs as in the whole grid, so the output is bit-identical;
//! - closes the submit at the next op boundary once the work recorded into it reaches the budget
//!   (`crate::SegmentCut::Work`).
//!
//! A dispatch whose kernel cannot be cut that way, or that is recorded where no submit can be
//! opened, stays whole, as before the bound existed.
//!
//! **The estimate** is the op's FLOPs times a time per FLOP: the one learned for that kernel in
//! this process when there is one, else a prior, `submit.prior_gflops` (a tuning parameter, scaled
//! by compute units) times a speed-up for the kernel's [`Family`]. The prior is meant to be
//! pessimistic, and is replaced only by what the GPU measured, from two sources:
//!
//! - a dispatch whose estimate is a noticeable part of the budget is bracketed by two timestamps
//!   ([`WorkModel::watch`]), and the kernel's time per FLOP becomes the slowest of its last
//!   [`TIMED_WINDOW`] such samples, the prior standing in for the samples it does not have
//!   yet;
//! - a whole segment's GPU time, which every forward segment already measures, corrects the
//!   kernels in it that have no timed dispatch ([`WorkModel::calibrate`]), as if they had taken
//!   all of it. Without it a device whose dispatches all stay under the timing threshold would
//!   keep its prior, and a forward whose prior passes the budget would be cut on every pass
//!   however fast it ran.
//!
//! So a kernel's estimate goes down only on what the GPU measured, and never by more than the
//! model's gain bound ([`max_prior_gain`]) from its prior: a submit of [`SUBMIT_BUDGETS`]
//! budgets whose every estimate a bad reading took to that floor still runs under
//! [`floor_submit_ceiling_ns`] if the priors were right. That holds for what the bound sees:
//! work without an estimate, a tagged dispatch that stays whole, and a range held to one
//! workgroup can each put more into a submit than [`SUBMIT_BUDGETS`] budgets. Until a segment
//! has completed, a device's first forward runs on the prior alone.
//! Dispatches with no estimate (every other kernel) count as free, as do single-row GEMMs, GEMVs
//! and flash attention: a decode step of those is never split, timed or cut by this, and the
//! dispatch cap is what bounds a submit of them. Latent attention is the exception: its single
//! row reads every key of a long cache, so it is tagged at any row count.

use std::collections::HashMap;
use std::sync::Mutex;

/// `submit.budget_ms`'s default for a device a watchdog is known to reset under long work
/// (`tuning::DeviceFacts::reset_prone`), or any other.
///
/// The watchdogs measured so far reset a submit after about 2 s (Windows' default `TdrDelay`;
/// amdgpu's default `lockup_timeout` on the RX 580 of issue 94), and Vulkan reports neither limit,
/// so the defaults assume it ([`WATCHDOG_NS`]). A reset-prone device gets the submit splitter's
/// own target ([`infr_core::SUBMIT_BUDGET_NS`]), a small part of that: its estimate is a prior
/// until a kernel has been timed, and another program on the GPU stretches a submit. Any other
/// device gets
/// [`infr_core::SUBMIT_DANGER_NS`] over [`SUBMIT_BUDGETS`]: Windows' `TdrDelay` is not per
/// adapter, so a fast discrete card is under the same limit, and once its estimates have been
/// corrected to what its submits measure, a submit of [`SUBMIT_BUDGETS`] budgets is that much
/// real time. This keeps such a submit at the time from which the dispatch-count splitter
/// treats a forward as dangerous on any device.
pub fn default_budget_ms(reset_prone: bool) -> u32 {
    let ns = if reset_prone {
        infr_core::SUBMIT_BUDGET_NS
    } else {
        infr_core::SUBMIT_DANGER_NS / SUBMIT_BUDGETS
    };
    (ns / 1_000_000) as u32
}

/// How many budgets of estimated work one submit can hold: it is closed at the next op boundary
/// after its work reaches the budget (`crate::segment_cut`), and the op that takes it there
/// records at most one tagged dispatch, itself at most a budget (a heavier one is cut and opens
/// submits of its own).
///
/// That counts estimated work only, and only where the cut can act. A submit also holds
/// whatever was recorded without an estimate; a tagged dispatch that cannot be cut, or is
/// recorded where no submit can be opened, goes in whole however heavy; and a dispatch has no
/// more ranges than workgroups along the dimension that is cut, so one range can pass a budget.
const SUBMIT_BUDGETS: u64 = 2;

/// The watchdog's limit the defaults assume (see [`default_budget_ms`]).
const WATCHDOG_NS: u64 = 2 * infr_core::SUBMIT_DANGER_NS;

/// What [`floor_submit_ceiling_ns`] keeps free under [`WATCHDOG_NS`] on a reset-prone device.
const RESET_PRONE_MARGIN_NS: u64 = WATCHDOG_NS / 4;

/// The real GPU time a submit may take when a bad reading has put every estimate in it at the
/// gain floor and the priors were exact. On a reset-prone device, where a reset is known to
/// follow, [`WATCHDOG_NS`] less [`RESET_PRONE_MARGIN_NS`]; on any other, [`WATCHDOG_NS`] itself,
/// with no margin. [`max_prior_gain`] is derived from it.
pub fn floor_submit_ceiling_ns(reset_prone: bool) -> u64 {
    if reset_prone {
        WATCHDOG_NS - RESET_PRONE_MARGIN_NS
    } else {
        WATCHDOG_NS
    }
}

/// The most a measurement may raise a kernel's throughput over its prior under a budget of
/// `budget_ns`: what keeps [`SUBMIT_BUDGETS`] budgets of work estimated at that floor within
/// [`floor_submit_ceiling_ns`] of real time when the prior was exact. Never under 1: under a
/// budget too large for the ceiling no measurement lowers an estimate below the prior. A slow
/// timed sample still raises one.
///
/// It bounds what [`SUBMIT_BUDGETS`] describes and no more (see there for what a submit can
/// hold beyond it).
///
/// A timed dispatch is bracketed by two timestamps with no barrier before the first, so it can
/// read short when it overlaps earlier work, and a segment's time is shared out among its
/// untimed kernels by their priors, which can favour one of them. Without a bound, one such
/// reading would take a kernel's estimate to nearly nothing for the rest of the process, out of
/// both the split and the submit cut.
pub fn max_prior_gain(budget_ns: u64, reset_prone: bool) -> f64 {
    let full_submit = SUBMIT_BUDGETS.saturating_mul(budget_ns).max(1);
    (floor_submit_ceiling_ns(reset_prone) as f64 / full_submit as f64).max(1.0)
}

/// The most a timed sample may lower a kernel's throughput under its prior. The priors are
/// meant to be pessimistic, so a sample this far on the slow side is taken for a bad reading
/// (a timestamp pair across a discontinuity, a dispatch that waited on another program) and
/// held here: unbounded, it would cut every dispatch of the kernel into one range per workgroup
/// until [`TIMED_WINDOW`] later samples had replaced it.
const MAX_PRIOR_SLOWDOWN: f64 = 64.0;

/// How many of a kernel's latest timed samples its rate is taken from (the slowest of them).
/// One slow outlier is forgotten after this many more samples. Until a kernel has this many, the
/// prior stands in for the ones it lacks, so lowering the rate takes this many fast readings in
/// a row, each within the gain bound, from the first sample on.
pub const TIMED_WINDOW: usize = 4;

/// The ticks from timestamp `start` to timestamp `end` on a queue whose timestamps have
/// `valid_bits` valid bits (`timestampValidBits`): the counter wraps at two to that power, so
/// the difference is taken modulo it. Without the mask a pair that straddles a wrap of a
/// counter narrower than 64 bits reads as nearly 2^64 ticks.
pub fn ticks_between(start: u64, end: u64, valid_bits: u32) -> u64 {
    let mask = if valid_bits >= u64::BITS {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    };
    end.wrapping_sub(start) & mask
}

/// `submit.prior_gflops` per compute unit. Measured on the 2-CU integrated GPU (RDNA2), the per-row
/// GEMV, the slowest of the GEMM and GEMV kernels, ran at 19 to 30 GFLOP/s depending on the
/// weight's shape (9 to 15 per unit); this keeps the prior under the slowest of those. Latent
/// attention scales it down ([`LATENT_SPEEDUP`]).
const PRIOR_GFLOPS_PER_CU: u32 = 8;

/// The compute units assumed when the device reports none: the weakest part measured.
const PRIOR_UNKNOWN_CU: u32 = 2;

/// `submit.prior_gflops`'s derived default for a device of `compute_units` (0 = unknown).
pub fn prior_gflops(compute_units: u32) -> u32 {
    let cu = if compute_units == 0 {
        PRIOR_UNKNOWN_CU
    } else {
        compute_units
    };
    PRIOR_GFLOPS_PER_CU.saturating_mul(cu)
}

/// A dispatch whose estimate is at least the budget divided by this is timed (two timestamps)
/// so its kernel's estimate follows measurement.
const WATCH_FRACTION: u64 = 32;

/// The prior throughput of an int8-dot GEMM the device accelerates, as a multiple of
/// `submit.prior_gflops`. Measured on the integrated GPU: the dp4a GEMM ran about 23 times as
/// fast as the per-row GEMV (690 against 30 GFLOP/s); this keeps the prior pessimistic.
const INT8_SPEEDUP: f64 = 8.0;

/// The prior throughput of latent attention as a multiple of `submit.prior_gflops`, under the
/// slowest GEMV's: measured, its dots over the key cache, with a barrier every few keys, ran
/// slower than the GEMV prior on a dispatch of few workgroups.
const LATENT_SPEEDUP: f64 = 0.25;

/// The prior throughput of a cooperative-matrix GEMM as a multiple of `submit.prior_gflops`: a
/// fraction of what the RX 7900 XTX's matrix units run.
const MATRIX_SPEEDUP: f64 = 16.0;

/// How a kernel family's throughput compares with the prior, the slowest GEMV's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// A GEMV run over several rows: it streams the weight once per row (the prefill fallback
    /// without int8 or matrix kernels).
    Gemv,
    /// A tiled float GEMM without matrix units (`native_gemm_fma`).
    FloatTile,
    /// An int8-dot GEMM (`native_gemm_dp4a_*`, `native_gemm_mmq_*`).
    Int8,
    /// A cooperative-matrix GEMM (f16 or int8).
    Matrix,
    /// Latent attention (`mla.comp`), a float kernel, over the weighted FLOPs of
    /// [`MlaWork::flops`].
    Latent,
}

impl Family {
    /// The family's prior throughput as a multiple of `submit.prior_gflops`: [`LATENT_SPEEDUP`]
    /// for latent attention, [`INT8_SPEEDUP`] for an int8 dot the device accelerates (one the
    /// driver only emulates gets none) and [`MATRIX_SPEEDUP`] for matrix units.
    fn speedup(self, dot_accelerated: bool) -> f64 {
        match self {
            Self::Gemv | Self::FloatTile => 1.0,
            Self::Latent => LATENT_SPEEDUP,
            Self::Int8 if dot_accelerated => INT8_SPEEDUP,
            Self::Int8 => 1.0,
            Self::Matrix => MATRIX_SPEEDUP,
        }
    }
}

/// How a dispatch's grid may be cut into ranges, stated by the op that records it. A kernel
/// whose workgroups depend on each other, or on the grid's size in any other way, is not tagged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    /// The shader reads only `gl_WorkGroupID`, so any contiguous range of the highest non-unit
    /// dimension runs exactly as in the whole grid. Checked against the SPIR-V
    /// (`ComputeKernel::reads_num_workgroups`) before a split.
    Flat,
    /// `Recorder::dispatch_wide`'s convention: the shader recovers its flat index as
    /// `gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x`, so a range of whole `y` rows
    /// (every `x`, `gl_NumWorkGroups.x` unchanged) or, on a one-row grid, of `x` runs exactly as
    /// in the whole grid.
    WideGrid,
}

/// What an op says about its next dispatch (`Recorder::work_next`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkTag {
    pub family: Family,
    pub flops: u64,
    pub split: Split,
}

/// The FLOPs of a GEMM or GEMV over `rows` rows of a `in_f` x `out_f` weight.
pub fn gemm_flops(rows: usize, in_f: usize, out_f: usize) -> u64 {
    2 * rows as u64 * in_f as u64 * out_f as u64
}

/// What a FLOP of `mla.comp`'s per-(row, head) matrix products counts for against one of its work
/// over the keys ([`MlaWork::flops`]): the products over `wk_b` and `wv_b` were measured to run
/// many times slower per FLOP than the dots over the key cache, so one rate over plain FLOPs is
/// wrong by that factor one way or the other.
const MLA_MATRIX_WEIGHT: u64 = 12;

/// The fewest workgroups an `mla.comp` dispatch is charged for. A dispatch of few workgroups,
/// a single row, was measured to run several times slower per FLOP than a prefill: the shader
/// barriers every few keys, so (we infer) with too few groups in flight to fill the GPU its time
/// follows one group's latency and not the GPU's throughput.
const MLA_FILL_GROUPS: u64 = 128;

/// The shape of one `Op::Mla` dispatch: one workgroup per (row, head).
#[derive(Clone, Copy, Debug)]
pub struct MlaWork {
    pub rows: u32,
    pub n_head: u32,
    pub kv_len: u32,
    /// The first row's position.
    pub pos: u32,
    /// The shader's `mask_type`, `window` and `canvas_lo` push constants.
    pub mask_type: u32,
    pub window: u32,
    pub canvas_lo: u32,
    pub kv_lora_rank: u32,
    pub qk_nope_dim: u32,
    pub qk_rope_dim: u32,
    pub v_head_dim: u32,
}

impl MlaWork {
    /// The keys a row attends, averaged over the rows, as `mla.comp` derives its range: the
    /// learned time per FLOP is set against this estimate, so counting `kv_len` for every row
    /// would read a prefill from the start as twice as fast as it is. The ranges of a dispatch cut
    /// between rows are each charged an equal share, though in such a prefill the later rows
    /// attend more keys: its last range runs up to about twice its charge.
    fn keys(&self) -> u64 {
        let kv_len = u64::from(self.kv_len);
        if self.mask_type == 2 {
            return kv_len - u64::from(self.canvas_lo).min(kv_len);
        }
        let first = (u64::from(self.pos) + 1).min(kv_len);
        let last = (u64::from(self.pos) + u64::from(self.rows)).min(kv_len);
        let mean = (first + last).div_ceil(2);
        if self.mask_type == 1 || self.window > 0 {
            mean.min(u64::from(self.window))
        } else {
            mean
        }
    }

    /// The dispatch's FLOPs, weighted: per workgroup the two per-head matrix products, counted
    /// [`MLA_MATRIX_WEIGHT`] times, and for each key the score's dot over the key row and the
    /// value's sum over its latent columns, two FLOPs per multiply-add. At least
    /// [`MLA_FILL_GROUPS`] workgroups are charged.
    pub fn flops(&self) -> u64 {
        let lora = u64::from(self.kv_lora_rank);
        let matrix =
            (2 * lora).saturating_mul(u64::from(self.qk_nope_dim) + u64::from(self.v_head_dim));
        let per_key = 2 * (lora + u64::from(self.qk_rope_dim)) + 2 * lora;
        let group = matrix
            .saturating_mul(MLA_MATRIX_WEIGHT)
            .saturating_add(per_key.saturating_mul(self.keys()));
        let groups = u64::from(self.rows) * u64::from(self.n_head);
        groups.max(MLA_FILL_GROUPS).saturating_mul(group)
    }
}

/// The estimated work recorded into one segment (one command buffer), by kernel: what
/// [`WorkModel::calibrate`] sets against the GPU time the segment measured.
#[derive(Default)]
pub struct SegmentWork {
    /// Each kernel's family and the FLOPs of its tagged dispatches in the segment.
    kernels: Vec<(&'static str, Family, u64)>,
}

impl SegmentWork {
    /// Count `flops` of `kernel`, a `family` kernel, into the segment.
    pub(crate) fn add(&mut self, kernel: &'static str, family: Family, flops: u64) {
        match self.kernels.iter_mut().find(|(k, _, _)| *k == kernel) {
            Some((_, _, f)) => *f = f.saturating_add(flops),
            None => self.kernels.push((kernel, family, flops)),
        }
    }
}

/// A kernel's learned time per FLOP, and where it came from.
#[derive(Clone, Copy)]
struct Learned {
    ns_per_flop: f64,
    /// The kernel's latest timed samples ([`WorkModel::record`]), newest last, of which
    /// `ns_per_flop` is the slowest. Empty while the rate comes from segments' GPU times
    /// ([`WorkModel::calibrate`]), which no longer correct a kernel once it has a sample.
    timed: [Option<f64>; TIMED_WINDOW],
}

impl Learned {
    fn is_timed(&self) -> bool {
        self.timed.iter().any(Option::is_some)
    }
}

/// The per-backend estimator: the budget, the priors, and each kernel's learned time per FLOP.
pub struct WorkModel {
    /// `0` = no work bound.
    budget_ns: u64,
    /// [`max_prior_gain`] of the budget and the device class.
    max_gain: f64,
    /// The prior time per FLOP at a speed-up of 1.
    prior_ns_per_flop: f64,
    dot_accelerated: bool,
    /// What has been learned so far, by kernel name.
    measured: Mutex<HashMap<&'static str, Learned>>,
}

impl WorkModel {
    /// `reset_prone`: a device a watchdog is known to reset under long work
    /// (`tuning::DeviceFacts::reset_prone`), which keeps more margin under the limit.
    pub(crate) fn new(
        budget_ms: u32,
        prior_gflops: u32,
        dot_accelerated: bool,
        reset_prone: bool,
    ) -> Self {
        Self {
            budget_ns: u64::from(budget_ms) * 1_000_000,
            max_gain: max_prior_gain(u64::from(budget_ms) * 1_000_000, reset_prone),
            prior_ns_per_flop: 1.0 / f64::from(prior_gflops.max(1)),
            dot_accelerated,
            measured: Mutex::new(HashMap::new()),
        }
    }

    /// Whether the work bound is on (`submit.budget_ms` > 0).
    pub(crate) fn enabled(&self) -> bool {
        self.budget_ns > 0
    }

    pub(crate) fn budget_ns(&self) -> u64 {
        self.budget_ns
    }

    /// A `family` kernel's prior time per FLOP.
    fn prior_rate(&self, family: Family) -> f64 {
        self.prior_ns_per_flop / family.speedup(self.dot_accelerated)
    }

    /// The estimated GPU time, in ns, of `flops` of `kernel`, a `family` kernel.
    pub(crate) fn estimate(&self, kernel: &'static str, family: Family, flops: u64) -> u64 {
        let learned = self
            .measured
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(kernel)
            .map(|l| l.ns_per_flop);
        let rate = learned.unwrap_or_else(|| self.prior_rate(family));
        (flops as f64 * rate).ceil() as u64
    }

    /// Feed one timed dispatch back: `flops` of `kernel`, a `family` kernel, took `ns`. The
    /// kernel's rate becomes the slowest of its last [`TIMED_WINDOW`] samples, this one included,
    /// with the prior counted for every sample it does not have yet: one slow reading is
    /// forgotten once that many others have followed, and the rate only comes down when that
    /// many in a row read faster. So a kernel's first sample cannot lower its estimate on its
    /// own (and take it under the [`WorkModel::watch`] threshold, never to be timed again); it
    /// can raise it. It also ends what segments had made of the kernel: until the window is
    /// full the estimate is back at the prior or above. A sample of no time or no work says
    /// nothing and is dropped; any other is held between the gain bound ([`max_prior_gain`]) on
    /// the fast side of the kernel's prior and [`MAX_PRIOR_SLOWDOWN`] on the slow side.
    pub(crate) fn record(&self, kernel: &'static str, family: Family, flops: u64, ns: u64) {
        if flops == 0 || ns == 0 {
            return;
        }
        let prior = self.prior_rate(family);
        let rate =
            (ns as f64 / flops as f64).clamp(prior / self.max_gain, prior * MAX_PRIOR_SLOWDOWN);
        let mut m = self.measured.lock().unwrap_or_else(|e| e.into_inner());
        let e = m.entry(kernel).or_insert(Learned {
            ns_per_flop: rate,
            timed: [None; TIMED_WINDOW],
        });
        e.timed.rotate_left(1);
        e.timed[TIMED_WINDOW - 1] = Some(rate);
        e.ns_per_flop = e
            .timed
            .iter()
            .map(|sample| sample.unwrap_or(prior))
            .fold(rate, f64::max);
    }

    /// Set a completed segment's estimated work against the GPU time it measured, `gpu_ns`. The
    /// kernels in it without a timed dispatch are treated as if they had taken ALL of that time:
    /// when even so they ran faster than their estimate, each has its time per FLOP scaled by
    /// measured over their estimate, never past the gain bound ([`max_prior_gain`]) from its
    /// prior. Their estimate for this segment is then the time the whole segment measured, or
    /// more where the bound held a kernel back.
    ///
    /// So for the untimed kernels of this segment TAKEN TOGETHER, in the mix the segment ran,
    /// this errs slow and only slow: together they cannot have taken more than the segment did,
    /// whatever the timed kernels and the work without an estimate took of it. It says nothing
    /// of each one. They share one factor, so a kernel slower against its prior than its
    /// neighbours comes out too fast, by at most the gain bound, and only a timed dispatch
    /// raises it again.
    ///
    /// The timed kernels' share is deliberately not subtracted. Their rate is the slowest of a few
    /// samples, so it overstates them, and taking that out of the measured time would hand the
    /// overstatement to the untimed kernels as speed nothing measured, again with every segment.
    /// The price is that a segment mostly made of timed work corrects nothing.
    ///
    /// A later segment that runs faster still lowers the rate again: a small first forward, whose
    /// time is mostly per-dispatch overhead, must not fix the estimate of the large one after it.
    /// A segment that ran slower changes nothing: only a timed dispatch ([`Self::record`]) raises
    /// an estimate.
    pub(crate) fn calibrate(&self, work: &SegmentWork, gpu_ns: u64) {
        if self.budget_ns == 0 || gpu_ns == 0 {
            return;
        }
        let mut m = self.measured.lock().unwrap_or_else(|e| e.into_inner());
        let untimed = |m: &HashMap<&'static str, Learned>, kernel| {
            !m.get(kernel).is_some_and(Learned::is_timed)
        };
        let rate = |m: &HashMap<&'static str, Learned>, kernel, family| {
            m.get(kernel)
                .map_or_else(|| self.prior_rate(family), |l| l.ns_per_flop)
        };
        let estimated: f64 = work
            .kernels
            .iter()
            .filter(|&&(kernel, _, _)| untimed(&m, kernel))
            .map(|&(kernel, family, flops)| flops as f64 * rate(&m, kernel, family))
            .sum();
        let measured = gpu_ns as f64;
        if measured >= estimated {
            return;
        }
        let scale = measured / estimated;
        for &(kernel, family, _) in &work.kernels {
            if !untimed(&m, kernel) {
                continue;
            }
            let floor = self.prior_rate(family) / self.max_gain;
            let current = rate(&m, kernel, family);
            let corrected = (current * scale).max(floor);
            // Held at the floor already, or under a gain bound of 1: nothing to learn.
            if corrected < current {
                let learned = Learned {
                    ns_per_flop: corrected,
                    timed: [None; TIMED_WINDOW],
                };
                m.insert(kernel, learned);
            }
        }
    }

    /// Every kernel with a learned rate so far and its throughput in GFLOP/s, sorted by name.
    pub(crate) fn measured_gflops(&self) -> Vec<(&'static str, f64)> {
        let m = self.measured.lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<_> = m.iter().map(|(&k, l)| (k, 1.0 / l.ns_per_flop)).collect();
        v.sort_unstable_by_key(|&(k, _)| k);
        v
    }

    /// Into how many ranges a dispatch estimated at `est_ns` is cut so each stays within the
    /// budget, given `extent` workgroups along the dimension that is cut. 1 = whole. A grid has
    /// no more ranges than workgroups along that dimension, so a range can still pass the budget.
    pub(crate) fn pieces(&self, est_ns: u64, extent: u32) -> u32 {
        if self.budget_ns == 0 || est_ns <= self.budget_ns {
            return 1;
        }
        let want = est_ns.div_ceil(self.budget_ns);
        want.min(u64::from(extent.max(1))) as u32
    }

    /// Whether a dispatch estimated at `est_ns` is timed so its kernel's estimate follows
    /// measurement.
    pub(crate) fn watch(&self, est_ns: u64) -> bool {
        self.budget_ns > 0 && est_ns >= self.budget_ns / WATCH_FRACTION
    }
}

/// The ranges of `extent` workgroups a dispatch cut into `pieces` runs: `(base, count)` pairs,
/// contiguous, covering every workgroup once, sizes differing by at most one.
pub fn ranges(extent: u32, pieces: u32) -> impl Iterator<Item = (u32, u32)> {
    let pieces = pieces.clamp(1, extent.max(1));
    let (q, r) = (extent / pieces, extent % pieces);
    (0..pieces).scan(0u32, move |base, i| {
        let n = q + u32::from(i < r);
        let out = (*base, n);
        *base += n;
        Some(out)
    })
}

#[cfg(test)]
#[path = "work_tests.rs"]
mod tests;
