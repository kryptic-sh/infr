//! Cache blocking for the prefill `Op::Linear` (`m > 1` tokens), sized from the caches one compute
//! thread actually gets ([`infr_plat::cache`]).
//!
//! Every route runs a weight "unit" (one row, or an 8-row group on the grouped kernels) over the
//! tokens' activations. Without blocking a task takes one unit and runs it over every token, so
//! the unit stays in cache and the activations stream past it once per unit, from as far out as
//! they spill. The blocking here reverses that at two levels:
//!
//! - **Per thread, in L2:** a task holds [`Blocks::units`] units and runs them over the tokens
//!   [`Blocks::tokens`] at a time, every unit over one block before the next block. The block is
//!   then read from L2 once per unit instead of from further out. The units take
//!   `1 / L2_PARTS` of the thread's L2 share ([`L2_PARTS`]) and the block as much again; the
//!   rest is left for what the kernels touch besides (the output, the raw rows being packed,
//!   the prefetchers' lines), so the two do not evict each other.
//! - **Shared, in the last-level cache:** the tokens go through the weight [`Blocks::span`] at
//!   a time, a whole pass over every unit per span. Every thread on a last-level instance reads
//!   the same activations, so the span is sized to `1 / LLC_PARTS` of the smallest instance
//!   ([`LLC_PARTS`]), not to a per-thread share; the rest carries the units every thread
//!   streams through on its way in.
//!
//! The units per task are also capped so every thread gets [`TASKS_PER_THREAD`] tasks: a task
//! big enough to hold a whole weight's worth of rows would leave threads idle.
//!
//! **What each kind of kernel gets** ([`Kernel`]). The packed GEMM packs its groups once per task
//! and span, and is blocked at every level; its automatic token blocks are whole numbers of its
//! token tile (`kernels.cpu.packed_tile`, [`Shape::tile`]), so only a span's or a call's last block
//! runs a narrower remainder pass. The decode-once per-row kernels
//! (`for_decoded_rows_mut`, on x86-64 at AVX2 and up: Q6_K, Q5_0, and Q8_0 and Q4_K below AVX-512)
//! decode their rows once per task and span, and get the automatic token blocks and spans, but keep
//! [`PER_ROW_ROWS`] rows a task: their rows share nothing within a task (each row's dots load the
//! activations again), so more rows a task only make the tasks fewer and the load balance coarser.
//! A route whose kernel decodes its unit again on every call (the other per-row batch kernels, the
//! AVX-512 Q4_K tiles) keeps the fixed schedule unless a size is forced ([`Kernel::Fixed`]):
//! [`PER_ROW_ROWS`] rows a task, every token in one call, since each token block and each span
//! would repeat the decode.
//!
//! **MoE experts.** The staged `Op::MoeFfn` GEMMs (`moe::expert_gemm_range`) take the same sizes
//! on their packed and decode-once routes (`moe::stage_blocking`): a task there is one bucket's
//! fixed range of rows, which holds [`Blocks::units`] of them at a time while the bucket's tokens
//! pass [`Blocks::tokens`] at a time. A bucket no larger than one token block runs unblocked, and
//! there is no span level (a bucket holds at most one chunk's tokens).
//!
//! **Bit identity.** Each output value is still computed by one kernel call, whose per-token
//! result does not depend on which other tokens or rows share the call (every batch kernel is
//! the single-token one per token, bit for bit). Blocking only reorders which values are
//! produced when, so any blocking, automatic or forced, gives the same bits.

use infr_core::config::CpuCfg;
use infr_core::tensor::DType;
use infr_plat::cache::ThreadShare;
use std::ops::Range;

#[cfg(target_arch = "x86_64")]
use crate::kernels::rows::RowDots;
use crate::pool::SpinPool;

/// A task's units, and separately its token block, each get `1 / L2_PARTS` of its thread's L2.
const L2_PARTS: usize = 4;
/// The span's activations get `1 / LLC_PARTS` of the smallest last-level instance.
const LLC_PARTS: usize = 2;
/// Weight rows one task of a per-row route ([`Kernel::DecodeOnce`], [`Kernel::Fixed`]) takes
/// when nothing is forced: enough that claiming a task stays cheap beside the rows' dots.
const PER_ROW_ROWS: usize = 8;
/// The fewest tasks each compute thread should get: with tasks claimed dynamically, the last
/// one to finish leaves the others idle for up to a task's time, which this bounds to a small
/// share of the whole.
const TASKS_PER_THREAD: usize = 8;

/// What a prefill Linear's blocking is sized from: one compute thread's cache share, the thread
/// count, and any sizes `kernels.cpu.prefill_*` forces. Built once per compute pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiling {
    share: ThreadShare,
    threads: usize,
    rows: Option<usize>,
    tokens: Option<usize>,
    span: Option<usize>,
}

/// One Linear route's sizes, in the units its kernel takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    /// Weight units the Linear has (rows, or 8-row groups).
    pub(crate) units: usize,
    /// Weight rows per unit.
    pub(crate) unit_rows: usize,
    /// The bytes one unit keeps in cache while token blocks pass over it.
    pub(crate) unit_bytes: usize,
    /// The bytes of one token's activation as the kernel reads it.
    pub(crate) token_bytes: usize,
    /// The tokens the kernel takes at once: an automatic token block is a multiple of it.
    pub(crate) tile: usize,
    /// What kind of kernel runs the units, which decides the levels it is blocked at.
    pub(crate) kernel: Kernel,
    /// The tokens the Linear runs: no block or span is larger.
    pub(crate) m: usize,
}

impl Shape {
    /// A decode-once per-row route's shape (`for_decoded_rows_mut`): `rows` rows of
    /// `dec_bytes` decoded bytes each, over `m` tokens of `token_bytes`.
    #[cfg_attr(
        not(target_arch = "x86_64"),
        allow(
            dead_code,
            reason = "only x86-64 code uses it in the library; the tests use it everywhere"
        )
    )]
    pub(crate) fn decode_once(rows: usize, dec_bytes: usize, token_bytes: usize, m: usize) -> Self {
        Self {
            units: rows,
            unit_rows: 1,
            unit_bytes: dec_bytes,
            token_bytes,
            tile: 1,
            kernel: Kernel::DecodeOnce,
            m,
        }
    }
}

/// The kinds of kernel a Linear route runs, by how they treat a unit (see the module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kernel {
    /// The packed GEMM: units packed once per task and shared by a tile of tokens.
    Packed,
    /// A per-row kernel that decodes its rows once per task and span (`for_decoded_rows_mut`).
    #[cfg_attr(
        not(target_arch = "x86_64"),
        allow(
            dead_code,
            reason = "only x86-64 code uses it in the library; the tests use it everywhere"
        )
    )]
    DecodeOnce,
    /// A per-row batch kernel that decodes its row again on every call: the fixed schedule.
    Fixed,
}

/// The blocking of one prefill Linear (see the module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blocks {
    /// Weight units one task holds.
    pub(crate) units: usize,
    /// Tokens a task runs over its units at a time.
    pub(crate) tokens: usize,
    /// Tokens one pass over the whole weight takes.
    pub(crate) span: usize,
}

impl Tiling {
    /// The tiling for a pool of `threads` threads whose each gets `share` of the caches, with
    /// `cfg`'s forced sizes.
    pub(crate) fn new(share: ThreadShare, threads: usize, cfg: &CpuCfg) -> Self {
        Self {
            share,
            threads: threads.max(1),
            rows: cfg.prefill_rows,
            tokens: cfg.prefill_tokens,
            span: cfg.prefill_span_tokens,
        }
    }

    /// The blocking for a route of shape `s` (see the module doc). A forced size is taken as
    /// given, rounded down to whole units and at least one of each. Every size is then capped to
    /// what the shape has (its units, its `m` tokens), so none is large enough to overflow the
    /// index arithmetic downstream.
    pub(crate) fn blocks(&self, s: Shape) -> Blocks {
        let l2_part = self.share.l2 / L2_PARTS;
        let units = match self.rows {
            Some(rows) => (rows / s.unit_rows.max(1)).max(1),
            None if s.kernel != Kernel::Packed => (PER_ROW_ROWS / s.unit_rows.max(1)).max(1),
            None => {
                let fit = l2_part / s.unit_bytes.max(1);
                let balance = s.units / (self.threads * TASKS_PER_THREAD);
                fit.min(balance).max(1)
            }
        };
        let tile = s.tile.max(1);
        let token_bytes = s.token_bytes.max(1);
        let llc_tokens = self.share.llc / LLC_PARTS / token_bytes;
        let tokens = match self.tokens {
            Some(t) => t.max(1),
            None if s.kernel == Kernel::Fixed => usize::MAX,
            None => (l2_part / token_bytes / tile * tile).max(tile),
        };
        let span = match self.span {
            Some(t) => t.max(1),
            None if s.kernel == Kernel::Fixed => usize::MAX,
            None => (llc_tokens / tokens * tokens).max(tokens),
        };
        let m = s.m.max(1);
        Blocks {
            units: units.min(s.units.max(1)),
            tokens: tokens.min(m),
            span: span.min(m),
        }
    }
}

impl Tiling {
    /// [`Self::blocks`] for the route named `route` over a `dt` weight, logged at debug level the
    /// first time each route, format and weight shape is seen in the process (with the token
    /// count of that first call), so a run's blocking can be read from its log. The token count
    /// is left out of the key, so the set stays as small as the model's set of weight shapes.
    pub(crate) fn blocks_for(&self, route: &'static str, dt: DType, s: Shape) -> Blocks {
        let b = self.blocks(s);
        self.log_blocks(route, dt, s, b);
        b
    }

    /// [`Self::blocks_for`] for a route whose tasks are already cut, `s.units` units each (the
    /// MoE expert GEMMs, a task per fixed run of one bucket's rows, `moe::gemm_tasks`): the
    /// units a task holds are capped to the task, not for balance, since the task count is set
    /// already and holding fewer of a task's units would only add passes over its token
    /// blocks. Logged once per route, format and unit shape.
    pub(crate) fn blocks_for_task(&self, route: &'static str, dt: DType, s: Shape) -> Blocks {
        // Units far past any balance share, so only the cache fit (or a forced size) and the
        // task itself bound what a task holds.
        let mut b = self.blocks(Shape {
            units: usize::MAX,
            ..s
        });
        b.units = b.units.min(s.units.max(1));
        self.log_blocks(route, dt, s, b);
        b
    }

    /// Log route `route`'s blocks `b` for shape `s` over a `dt` weight at debug level, the first
    /// time the route, format and shape (its token count left out) are seen in the process.
    fn log_blocks(&self, route: &'static str, dt: DType, s: Shape, b: Blocks) {
        if tracing::enabled!(tracing::Level::DEBUG) {
            use std::collections::HashSet;
            use std::sync::{Mutex, OnceLock};
            type Key = (&'static str, DType, Shape);
            static SEEN: OnceLock<Mutex<HashSet<Key>>> = OnceLock::new();
            let new = SEEN
                .get_or_init(Default::default)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert((route, dt, Shape { m: 0, ..s }));
            if new {
                tracing::debug!(
                    "cpu prefill blocks: {route} {dt:?}: {} units of {} rows \
                     ({} bytes each), {}-token tiles, m={}: {} units a task, {} tokens a block, \
                     {} tokens a span",
                    s.units,
                    s.unit_rows,
                    s.unit_bytes,
                    s.tile,
                    s.m,
                    b.units,
                    b.tokens,
                    b.span
                );
            }
        }
    }
}

impl Blocks {
    /// The tasks a weight of `n_units` units splits into.
    #[cfg_attr(
        not(target_arch = "x86_64"),
        allow(
            dead_code,
            reason = "only x86-64 code uses it in the library; the tests use it everywhere"
        )
    )]
    pub(crate) fn tasks(&self, n_units: usize) -> usize {
        n_units.div_ceil(self.units)
    }

    /// The units of task `task` of a weight of `n_units` units.
    #[cfg_attr(
        not(target_arch = "x86_64"),
        allow(
            dead_code,
            reason = "only x86-64 code uses it in the library; the tests use it everywhere"
        )
    )]
    pub(crate) fn task_units(&self, task: usize, n_units: usize) -> Range<usize> {
        let start = task.saturating_mul(self.units).min(n_units);
        start..start.saturating_add(self.units).min(n_units)
    }

    /// The spans of `m` tokens, in order.
    pub(crate) fn spans(&self, m: usize) -> impl Iterator<Item = Range<usize>> + use<> {
        ranges(0..m, self.span)
    }

    /// The token blocks of `span`, in order.
    pub(crate) fn token_blocks(
        &self,
        span: Range<usize>,
    ) -> impl Iterator<Item = Range<usize>> + use<> {
        ranges(span, self.tokens)
    }
}

/// `r` cut into consecutive ranges of `step` (the last one shorter).
pub fn ranges(r: Range<usize>, step: usize) -> impl Iterator<Item = Range<usize>> {
    let end = r.end;
    r.step_by(step.max(1))
        .map(move |a| a..a.saturating_add(step).min(end))
}

/// What [`for_blocks_mut`] runs per unit and token block: `f(unit, tokens, out)`.
pub type BlockFn<'a> = dyn Fn(usize, Range<usize>, &mut [f32]) + Sync + 'a;

/// Run `f(unit, tokens, out)` over every unit and token of an o-major prefill output `out_t`
/// (`out_t[(unit * unit_rows + i) * m + r]` for row `i` of `unit`, token `r`), in `b`'s
/// blocking: `out` is the unit's `unit_rows * m` values, of which `f` writes the `tokens`
/// columns. Each value is written by exactly one call.
pub fn for_blocks_mut(
    pool: &SpinPool,
    out_t: &mut [f32],
    m: usize,
    unit_rows: usize,
    b: Blocks,
    f: &BlockFn<'_>,
) {
    let unit_len = unit_rows * m;
    for span in b.spans(m) {
        pool.for_chunk_runs_mut(out_t, unit_len, b.units, &|u0, run| {
            for t in b.token_blocks(span.clone()) {
                for (i, out) in run.chunks_mut(unit_len).enumerate() {
                    f(u0 + i, t.clone(), out);
                }
            }
        });
    }
}

/// Run `k` over every row and token of an o-major prefill output `out_t` (`out_t[o * m + r]` for
/// row `o`, token `r`, `m = acts.len()`) over a `dt` weight, one row a unit, in the blocking
/// `tiling` gives a [`Kernel::DecodeOnce`] route of that shape: each task decodes its rows once
/// per span into buffers of its own and runs every token block of the span over them. Each value
/// is written by exactly one `k.dot` call, whose per-token result does not depend on the call's
/// other tokens ([`RowDots`]), so every blocking gives the same bits.
#[cfg(target_arch = "x86_64")]
pub fn for_decoded_rows_mut<'w, K: RowDots>(
    pool: &SpinPool,
    tiling: &Tiling,
    dt: DType,
    k: &K,
    row: &(dyn Fn(usize) -> &'w [u8] + Sync),
    acts: &[K::Act],
    out_t: &mut [f32],
) {
    let m = acts.len();
    if m == 0 {
        return;
    }
    let shape = Shape::decode_once(out_t.len() / m, k.dec_bytes(), K::act_bytes(&acts[0]), m);
    let b = tiling.blocks_for("per-row decode-once", dt, shape);
    for span in b.spans(m) {
        pool.for_chunk_runs_mut(out_t, m, b.units, &|o0, run| {
            let blocks = b.token_blocks(span.clone());
            decoded_rows_run(k, row, o0, acts, blocks, run, &mut Vec::new());
        });
    }
}

/// One task of a decode-once route, without the pool: decode rows `o0..` (`row(o)` gives row
/// `o`'s raw bytes), one for each `acts.len()` values of the o-major `run`, into `decs` (grown to
/// as many as the run has rows, and reused across calls), and run `k` over every token block of
/// `blocks` on them, every row over one block before the next. Each row is decoded just before
/// the first block's dot over it, while it is still in L1; the later blocks find it in `decs`.
/// [`for_decoded_rows_mut`] runs one per task and span; the MoE expert GEMMs
/// (`moe::expert_gemm_range`) one per run of held rows.
#[cfg(target_arch = "x86_64")]
pub fn decoded_rows_run<'w, K: RowDots>(
    k: &K,
    row: &dyn Fn(usize) -> &'w [u8],
    o0: usize,
    acts: &[K::Act],
    mut blocks: impl Iterator<Item = Range<usize>>,
    run: &mut [f32],
    decs: &mut Vec<K::Dec>,
) {
    let m = acts.len();
    let rows = run.len() / m;
    if decs.len() < rows {
        decs.resize_with(rows, K::Dec::default);
    }
    let first = blocks.next().expect("a span holds a token");
    for (i, (dec, out)) in decs.iter_mut().zip(run.chunks_mut(m)).enumerate() {
        k.decode(row(o0 + i), dec);
        k.dot(dec, &acts[first.clone()], &mut out[first.clone()]);
    }
    for t in blocks {
        for (dec, out) in decs.iter().zip(run.chunks_mut(m)) {
            k.dot(dec, &acts[t.clone()], &mut out[t.clone()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_plat::cache::{Caches, Instance, Source};

    const K: usize = 1 << 10;
    const M: usize = 1 << 20;

    fn inst(bytes: usize, logical: usize) -> Instance {
        Instance { bytes, logical }
    }

    /// The tiling `threads` threads get on `c`, nothing forced.
    fn auto(c: &Caches, threads: usize) -> Tiling {
        Tiling::new(
            c.per_thread(threads, c.logical),
            threads,
            &CpuCfg::default(),
        )
    }

    /// A Qwen3-1.7B-like gate/up projection on the packed Q4_K route: 2048 inputs, 12288 rows
    /// (1536 groups of 8), the Q8 activation's bytes, the packed group's bytes.
    fn packed_q4k() -> Shape {
        let nb = 2048 / 256;
        Shape {
            units: 12288 / 8,
            unit_rows: 8,
            unit_bytes: crate::repack::packed_group_bytes(infr_core::tensor::DType::Q4K, nb),
            token_bytes: 2048 + 4 * (nb + 8 * nb + 16 * nb),
            tile: crate::repack::PackedTile::T4.tokens(),
            kernel: Kernel::Packed,
            m: 8192,
        }
    }

    fn x3d() -> Caches {
        Caches {
            l1d: vec![inst(48 * K, 2); 16],
            l2: vec![inst(M, 2); 16],
            l3: vec![inst(96 * M, 16), inst(32 * M, 16)],
            logical: 32,
            source: Source::Os,
        }
    }

    /// Every automatic blocking keeps its units and its token block inside the thread's L2
    /// budget, its token block a whole number of the kernel's tiles, and its span a whole number
    /// of token blocks inside half the last level, on each of the parts below. The numbers are
    /// the formula's for each part, worked by hand.
    #[test]
    fn auto_blocking_fits_each_part() {
        let s = packed_q4k();
        // Zen 5 X3D, one worker per core: 1M L2 each, 32M smallest L3 (the CCD without V-cache).
        let b = auto(&x3d(), 16).blocks(s);
        // Units: 256K / 23040 = 11 fit, 1536 / 128 = 12 for balance → 11. Tokens: 256K / 2848
        // = 92 → 92 (a multiple of 4). Span: 16M / 2848 = 5890 → 5888 (64 blocks of 92).
        assert_eq!(
            b,
            Blocks {
                units: 11,
                tokens: 92,
                span: 5888
            }
        );
        // Both SMT siblings working: half the L2 each, so about half of each block.
        let b = auto(&x3d(), 32).blocks(s);
        assert_eq!((b.units, b.tokens), (5, 44));
        // A laptop part: 8 cores x 2, 256K L2 per core, 16M L3, all 16 threads working.
        let laptop = Caches {
            l1d: vec![inst(48 * K, 2); 8],
            l2: vec![inst(256 * K, 2); 8],
            l3: vec![inst(16 * M, 16)],
            logical: 16,
            source: Source::Os,
        };
        let b = auto(&laptop, 16).blocks(s);
        // 32K per part: 1 unit (the floor), 32K / 2848 = 11 → 8 tokens; span 8M / 2848 = 2945
        // → 2944.
        assert_eq!(
            b,
            Blocks {
                units: 1,
                tokens: 8,
                span: 2944
            }
        );
        // Apple M-series: 16M L2 per 4 P-cores, 4M per 4 E-cores, no L3; 8 threads.
        let apple = Caches {
            l1d: vec![inst(128 * K, 1), inst(64 * K, 1)],
            l2: vec![inst(16 * M, 4), inst(4 * M, 4)],
            l3: Vec::new(),
            logical: 8,
            source: Source::Os,
        };
        let b = auto(&apple, 8).blocks(s);
        // 1M per thread (the E cluster's 4M over four): 256K → 11 units, but 1536 / 64 = 24 for
        // balance → 11; 92 tokens; the span from the smallest L2 (4M): 2M / 2848 = 736 → 736.
        assert_eq!(
            b,
            Blocks {
                units: 11,
                tokens: 92,
                span: 736
            }
        );
        // An unknown part: the fallback's private 256K L2 and no L3.
        let b = auto(&Caches::fallback(4), 4).blocks(s);
        assert_eq!(
            b,
            Blocks {
                units: 2,
                tokens: 20,
                span: 40
            }
        );
        for (c, t) in [(x3d(), 16), (x3d(), 32), (laptop, 16), (apple, 8)] {
            let tl = auto(&c, t);
            let b = tl.blocks(s);
            let budget = tl.share.l2 / L2_PARTS;
            assert!(b.units == 1 || b.units * s.unit_bytes <= budget, "{b:?}");
            assert!(
                b.tokens.is_multiple_of(s.tile)
                    && b.tokens * s.token_bytes <= budget.max(s.tile * s.token_bytes)
            );
            assert!(b.span.is_multiple_of(b.tokens), "{b:?}");
        }
    }

    /// A small weight on many threads is capped for balance however much cache there is.
    #[test]
    fn units_are_capped_for_balance() {
        let s = Shape {
            units: 2048,
            unit_rows: 1,
            unit_bytes: 1088,
            token_bytes: 2048 + 4 * 8 * 25,
            tile: 1,
            kernel: Kernel::Packed,
            m: 512,
        };
        // 1M L2 / 4 / 1088 = 240 rows fit; 2048 / (16 * 8) = 16 for balance.
        assert_eq!(auto(&x3d(), 16).blocks(s).units, 16);
    }

    /// A route that decodes per call keeps the fixed schedule (eight rows a task, every token
    /// at once) unless a size is forced, and then takes the forced sizes as given.
    #[test]
    fn a_redecoding_route_keeps_the_fixed_schedule() {
        let s = Shape {
            kernel: Kernel::Fixed,
            ..packed_q4k()
        };
        let fixed = Blocks {
            units: 1,
            tokens: s.m,
            span: s.m,
        };
        assert_eq!(auto(&x3d(), 16).blocks(s), fixed);
        let per_row = Shape { unit_rows: 1, ..s };
        assert_eq!(auto(&x3d(), 16).blocks(per_row).units, PER_ROW_ROWS);
        let cfg = CpuCfg {
            prefill_tokens: Some(30),
            prefill_span_tokens: Some(100),
            ..CpuCfg::default()
        };
        let tl = Tiling::new(x3d().per_thread(16, 32), 16, &cfg);
        assert_eq!(
            tl.blocks(s),
            Blocks {
                units: 1,
                tokens: 30,
                span: 100
            }
        );
    }

    /// A decode-once per-row route ([`Shape::decode_once`], the shape `for_decoded_rows_mut`
    /// runs) keeps eight rows a task, however many would fit, and takes the automatic token block
    /// and span: a Llama-3.2-1B-like gate projection (2048 inputs, 8192 rows) on the Q8_0 kernel.
    #[test]
    fn a_decode_once_route_keeps_eight_rows_and_blocks_its_tokens() {
        let s = Shape::decode_once(8192, 2048 + 4 * 64, 2048 + 4 * (8 + 64 + 128), 8192);
        // 256K / 2304 = 113 rows would fit and 64 balance; it takes eight. Tokens: 256K / 2848
        // = 92. Span: 16M / 2848 = 5890 → 5888 (64 blocks of 92).
        assert_eq!(
            auto(&x3d(), 16).blocks(s),
            Blocks {
                units: PER_ROW_ROWS,
                tokens: 92,
                span: 5888
            }
        );
    }

    /// Forced sizes are taken as given, in rows rounded down to whole units, at least one.
    #[test]
    fn forced_sizes_override_auto() {
        let c = x3d();
        let mut cfg = CpuCfg {
            prefill_rows: Some(20),
            prefill_tokens: Some(7),
            prefill_span_tokens: Some(15),
            ..CpuCfg::default()
        };
        let tl = Tiling::new(c.per_thread(16, 32), 16, &cfg);
        assert_eq!(
            tl.blocks(packed_q4k()),
            Blocks {
                units: 2,
                tokens: 7,
                span: 15
            }
        );
        cfg.prefill_rows = Some(0);
        cfg.prefill_tokens = Some(0);
        cfg.prefill_span_tokens = Some(0);
        let tl = Tiling::new(c.per_thread(16, 32), 16, &cfg);
        assert_eq!(
            tl.blocks(packed_q4k()),
            Blocks {
                units: 1,
                tokens: 1,
                span: 1
            }
        );
    }

    /// Absurd forced sizes are capped to the shape: a task holds at most every unit, a block and
    /// a span at most every token, and the task arithmetic does not wrap.
    #[test]
    fn absurd_forced_sizes_are_capped_to_the_shape() {
        let cfg = CpuCfg {
            prefill_rows: Some(1 << 62),
            prefill_tokens: Some(usize::MAX),
            prefill_span_tokens: Some(usize::MAX),
            ..CpuCfg::default()
        };
        let s = Shape {
            units: 37,
            m: 4,
            ..packed_q4k()
        };
        let b = Tiling::new(x3d().per_thread(16, 32), 16, &cfg).blocks(s);
        assert_eq!(
            b,
            Blocks {
                units: 37,
                tokens: 4,
                span: 4
            }
        );
        assert_eq!((b.tasks(37), b.task_units(0, 37)), (1, 0..37));
        let huge = Blocks {
            units: usize::MAX,
            tokens: 1,
            span: 1,
        };
        assert_eq!(huge.task_units(0, 5), 0..5);
        assert_eq!(huge.task_units(3, 5), 5..5);
    }

    /// The spans and token blocks cover their range once, in order, the last one short.
    #[test]
    fn ranges_cover_once() {
        let b = Blocks {
            units: 1,
            tokens: 3,
            span: 7,
        };
        let spans: Vec<_> = b.spans(16).collect();
        assert_eq!(spans, vec![0..7, 7..14, 14..16]);
        let blocks: Vec<_> = b.token_blocks(7..14).collect();
        assert_eq!(blocks, vec![7..10, 10..13, 13..14]);
        assert_eq!(b.tasks(10), 10);
        let b = Blocks {
            units: 4,
            tokens: usize::MAX,
            span: usize::MAX,
        };
        assert_eq!(b.spans(5).collect::<Vec<_>>(), vec![0..5]);
        assert_eq!(b.task_units(2, 10), 8..10);
    }
}
