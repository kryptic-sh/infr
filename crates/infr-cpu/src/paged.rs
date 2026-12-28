//! Host-paged weights for the CPU backend: weights read from the model file into a bounded DRAM
//! arena instead of being mapped and left to the OS page cache
//! (`docs/internals/disk-streaming.md` §3.6).
//!
//! # Why pools
//! [`infr_core::hostpager::HostPager`] holds UNIFORM slots, and a model's tensors are anything but
//! — a norm is kilobytes, an lm_head is gigabytes. One arena sized to the largest would spend most
//! of its budget on padding. So this keeps one pager per distinct BLOCK SIZE. That is not an
//! arbitrary bucketing: a transformer repeats the same layer shape, so every layer's `attn_q` is
//! byte-identical in size to every other's, and a dense model lands in a handful of classes with
//! no padding at all.
//!
//! # Why the pools are planned before the load
//! Every pool exists before the first weight is bound, sized from the tensor directory the GGUF
//! already carries. Creating them lazily instead would mean growing the pool list while bound
//! buffers hold references into it, and it would hand the whole budget to whichever size class
//! happened to be bound first — the last layer's classes appear last in a load, so first-come is
//! the wrong order to spend a budget in.
//!
//! # Expert banks are paged per expert
//! A routed-expert bank holds every expert of a layer, and a forward pass reads only the few the
//! router picks. Paged as one block, a bank drags all of its experts in to serve those few: on
//! DeepSeek V4-Flash that was a 0.7 GB read per bank to use 2.75 MB of it per routed expert. So a
//! bank registered with [`PagedWeights::register_experts`] becomes one block per expert, in a pool
//! of experts, and `Op::MoeFfn` pins just the routed ones once routing has picked them.
//!
//! # How the budget is split
//! By what a pass reads, not by what the file holds: every byte of a whole weight is read on every
//! pass, so a slot of it saves a read on every pass, while an expert is read only when routed.
//! Whole weights are seated first and the expert pools take what is left — see [`plan_pools`].
//!
//! # What stays mapped
//! Weights below [`MIN_PAGED_BYTES`], and any class the budget cannot seat. Those keep the
//! zero-copy mmap path, so a budget too small to be useful degrades to today's behaviour instead
//! of failing the load.

use infr_core::blockio::{BlockDesc, BlockExtent, BlockIo};
use infr_core::error::{Error, Result};
use infr_core::graph::WeightReuse;
use infr_core::hostpager::{HostPager, HostPagerStats, Pin};
use infr_core::pager::Insert;
use infr_core::pager::trace::TraceFile;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Smallest weight worth paging. Below this the arena bookkeeping outweighs the bytes: a 1 MiB
/// floor keeps norms, biases and rope tables mapped (a few MB across a whole model) while covering
/// every projection and expert bank, which are what a forward pass streams.
pub const MIN_PAGED_BYTES: usize = 1 << 20;

/// How one forward pass reads a weight, which is what its class's share of the budget follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reads {
    /// Every pass reads all of it: a projection, the output head.
    Whole,
    /// An expert bank of `n_expert` equal slices, of which each row of a pass reads the `n_used`
    /// its router picks. `layer` names the `Op::MoeFfn` that reads it: one op pins the routed
    /// experts of all its banks together, so the banks sharing a `layer` are what one op holds at
    /// once.
    Experts {
        n_expert: usize,
        n_used: usize,
        layer: usize,
    },
}

/// One weight the planner may page: its size and how a pass reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pageable {
    pub nbytes: usize,
    pub reads: Reads,
}

impl Pageable {
    /// The pool this weight's blocks belong to, or `None` below [`MIN_PAGED_BYTES`]. A bank whose
    /// bytes do not split evenly into its experts cannot be cut into equal blocks, so it is paged
    /// whole — the same decision [`PagedWeights::register_experts`] makes when it declines one.
    fn class(&self) -> Option<ClassKey> {
        if self.nbytes < MIN_PAGED_BYTES {
            return None;
        }
        Some(match self.reads {
            Reads::Experts { n_expert, .. } if splits(self.nbytes, n_expert) => ClassKey {
                slot_bytes: self.nbytes / n_expert,
                experts: true,
            },
            _ => ClassKey {
                slot_bytes: self.nbytes,
                experts: false,
            },
        })
    }
}

/// Whether a bank of `nbytes` cuts into `n_expert` equal blocks.
fn splits(nbytes: usize, n_expert: usize) -> bool {
    n_expert > 1 && nbytes.is_multiple_of(n_expert)
}

/// What makes two blocks share a pool: the same size, and the same way of being read. A whole
/// weight and one expert of equal size still get separate pools, because their eviction policies
/// differ (see [`PagedWeights::pin`] and [`PagedWeights::pin_expert`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct ClassKey {
    slot_bytes: usize,
    experts: bool,
}

/// Handle to one registered paged weight — what a [`crate::CpuBuffer`] carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedId {
    pool: usize,
    block: infr_core::pager::BlockId,
}

/// Handle to one expert bank registered per expert: expert `e` is block `first + e` of `pool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedExperts {
    pool: usize,
    first: infr_core::pager::BlockId,
    n_expert: u32,
}

impl PagedExperts {
    pub fn n_expert(&self) -> usize {
        self.n_expert as usize
    }
}

/// Where an op that routes to `routed` of a bank's `n_expert` experts puts the ones it pins.
///
/// - **A decode step, or any op that reads less than half of a bank: [`Insert::Mru`].** Routing is
///   skewed and carries over from one token to the next, so the expert used last is among the
///   likeliest to be used again; a cold-end insert would keep the first experts ever loaded for
///   good and stream every other one through a single slot.
/// - **A prefill chunk that routes to half or more of a bank: [`Insert::Cold`].** Such a chunk
///   reads nearly every expert of every layer in layer order, a cyclic sweep, and recency is the
///   pathological order for it: with a pool smaller than all experts, each layer evicts the experts
///   the next chunk will need first, and the chunk also flushes the decode working set. At the cold
///   end the resident set stays put, hits on it do not move it, and the chunk's misses stream
///   through the coldest slots.
///
/// - **Any op of a graph whose weights are read again next ([`WeightReuse::Again`] or
///   [`WeightReuse::Done`]): [`Insert::Mru`].** A layer-major prefill runs one layer for every
///   chunk of the prompt in turn, so what a chunk brings in is what the next chunk of the same
///   layer needs: at the cold end it would be the next chunk's first victims, read again per
///   chunk. At the hot end the victims are older layers' experts, which that layer's last chunk
///   demoted ([`PagedWeights::demote_experts`]).
///
/// `a_prefill_sweep_keeps_its_resident_set` holds this.
pub fn expert_insert(routed: usize, n_expert: usize, reuse: WeightReuse) -> Insert {
    if reuse != WeightReuse::Sweep {
        Insert::Mru
    } else if 2 * routed >= n_expert {
        Insert::Cold
    } else {
        Insert::Mru
    }
}

/// The most experts of each bank a layer's last layer-major chunk keeps out of its demotion
/// ([`done_keep`]); the pool's room lowers it ([`PagedWeights::done_keep_share`]). The decode
/// after the prompt routes a few experts per layer (six on V4-Flash), so a few more than that.
pub const DONE_KEEP_EXPERTS: usize = 8;

/// The experts a layer-major layer's last chunk ([`WeightReuse::Done`]) keeps resident for the
/// decode that follows, at most `share` ([`PagedWeights::done_keep_share`]): the ones its LAST row
/// routed to (the decode's first token continues from that row), then the ones most of its rows
/// routed to (`by_count`, expert and row count). Without it the demotions leave whatever layers
/// happened to be demoted last, and the first decode pass reads most of its experts from disk
/// again.
pub fn done_keep(last_row: &[usize], by_count: &[(usize, usize)], share: usize) -> Vec<usize> {
    let mut keep: Vec<usize> = Vec::with_capacity(share);
    for &e in last_row {
        if keep.len() < share && !keep.contains(&e) {
            keep.push(e);
        }
    }
    let mut ranked = by_count.to_vec();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    for (e, _) in ranked {
        if keep.len() >= share {
            break;
        }
        if !keep.contains(&e) {
            keep.push(e);
        }
    }
    keep
}

/// Where a whole weight a graph pins goes in the recency order: the cold end for an ordinary
/// forward pass (see [`PagedWeights::pin`]), the hot end when the next graphs read it again
/// ([`WeightReuse::Again`], [`WeightReuse::Done`]) — the same reasoning as [`expert_insert`].
pub fn whole_insert(reuse: WeightReuse) -> Insert {
    match reuse {
        WeightReuse::Sweep => Insert::Cold,
        WeightReuse::Again | WeightReuse::Done => Insert::Mru,
    }
}

/// One planned class: `n_slots` resident blocks of `slot_bytes` each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolPlan {
    pub slot_bytes: usize,
    pub n_slots: usize,
    /// How many blocks of this size the model has — the ceiling on useful slots.
    pub n_blocks: usize,
    /// Whether the blocks are single experts of a bank rather than whole weights.
    pub experts: bool,
}

/// One class while it is being planned.
struct Class {
    key: ClassKey,
    n_blocks: usize,
    /// The share of the class's blocks one pass reads, as `(numerator, denominator)`: `1/1` for a
    /// whole weight, `n_used/n_expert` for an expert. A fraction, so that ranking two classes is
    /// exact.
    share: (usize, usize),
    /// For an expert class, how many of its banks each layer has: one op pins all of a layer's
    /// banks together, so the floor is `n_expert` times the most any layer has.
    banks_per_layer: HashMap<usize, usize>,
    /// The slots one op pins at once from this class, below which it cannot serve that op.
    floor: usize,
}

/// Decide the pools for a model's pageable weights within `budget_bytes`.
///
/// One class per block size and read pattern (see [`Pageable`]). The budget follows what a pass
/// reads per byte cached:
///
/// 1. Classes are ranked by the share of their blocks one pass reads — every whole weight (all of
///    it, every pass) ahead of every expert pool (`n_used` of `n_expert` per row) — then by total
///    bytes.
/// 2. In that order each class gets its floor: one block for a whole weight, and for experts every
///    block one `Op::MoeFfn` may pin at once from it — `n_expert` for each of the class's banks
///    that one layer has, since a prefill chunk can route to every expert. A class whose floor no
///    longer fits is dropped and stays mapped.
/// 3. In the same order each seated class is topped up to all of its blocks while budget is left.
///
/// Whole weights fill first because a slot of one saves a read on every pass, while a slot of an
/// expert saves one only on the passes that route to it, and no expert is read twice in a pass.
/// Splitting by file share instead hands most of a MoE model's budget to its expert banks — on
/// DeepSeek V4-Flash 92% — and leaves the dense projections, which every token reads, to be read
/// from disk again on every token.
pub fn plan_pools(budget_bytes: usize, weights: &[Pageable]) -> Vec<PoolPlan> {
    let mut classes: HashMap<ClassKey, Class> = HashMap::new();
    for w in weights {
        let Some(key) = w.class() else { continue };
        let share = match w.reads {
            Reads::Experts {
                n_expert, n_used, ..
            } if key.experts => (n_used.min(n_expert), n_expert),
            _ => (1, 1),
        };
        let c = classes.entry(key).or_insert_with(|| Class {
            key,
            n_blocks: 0,
            share,
            banks_per_layer: HashMap::new(),
            floor: 1,
        });
        c.n_blocks += w.nbytes / key.slot_bytes;
        // Banks of one slice size can differ in routing width between layers; the pool has to
        // serve the widest read share and the largest floor among them.
        if share.0 * c.share.1 > c.share.0 * share.1 {
            c.share = share;
        }
        if let Reads::Experts {
            n_expert, layer, ..
        } = w.reads
            && key.experts
        {
            let banks = c.banks_per_layer.entry(layer).or_insert(0);
            *banks += 1;
            c.floor = c.floor.max(n_expert * *banks);
        }
    }
    let mut order: Vec<Class> = classes.into_values().collect();
    // Largest read share first (cross-multiplied, so exact), then total bytes, then the key, so
    // that the same model and budget give the same plan whatever order the tensors were listed in.
    order.sort_unstable_by(|a, b| {
        (b.share.0 * a.share.1)
            .cmp(&(a.share.0 * b.share.1))
            .then((b.key.slot_bytes * b.n_blocks).cmp(&(a.key.slot_bytes * a.n_blocks)))
            .then(b.key.cmp(&a.key))
    });
    let mut left = budget_bytes;
    let mut slots = vec![0usize; order.len()];
    for (c, n) in order.iter().zip(slots.iter_mut()) {
        let floor = c.floor.clamp(1, c.n_blocks);
        if floor * c.key.slot_bytes <= left {
            *n = floor;
            left -= floor * c.key.slot_bytes;
        }
    }
    for (c, n) in order.iter().zip(slots.iter_mut()) {
        if *n == 0 {
            continue;
        }
        let more = (c.n_blocks - *n).min(left / c.key.slot_bytes);
        *n += more;
        left -= more * c.key.slot_bytes;
    }
    order
        .iter()
        .zip(slots)
        .filter(|&(_, n)| n > 0)
        .map(|(c, n_slots)| PoolPlan {
            slot_bytes: c.key.slot_bytes,
            n_slots,
            n_blocks: c.n_blocks,
            experts: c.key.experts,
        })
        .collect()
}

/// One pool's activity, for the paging report.
#[derive(Clone, Copy, Debug)]
pub struct PoolReport {
    pub slot_bytes: usize,
    pub n_slots: usize,
    /// Whether the pool holds single experts rather than whole weights.
    pub experts: bool,
    pub stats: HostPagerStats,
}

/// The CPU backend's host weight cache: one [`HostPager`] per planned class.
pub struct PagedWeights {
    pools: Vec<HostPager>,
    /// Each pool's class, by pool index. Fixed at construction.
    keys: Vec<ClassKey>,
    /// Per-pool next block id. Registration is load-time only, but it takes `&self` so that bound
    /// buffers can already hold an `Arc` of this store.
    next_block: Mutex<Vec<u32>>,
    /// Wall time callers spent waiting for weights to become resident, in nanoseconds: what the
    /// tier cost the forward passes, which the reads' summed latency overstates when they overlap.
    wait_ns: AtomicU64,
}

impl PagedWeights {
    /// Build the pools named by [`plan_pools`]. Allocates every arena up front, so a budget that
    /// cannot be committed fails here rather than part-way through a generation. With `trace`
    /// (`paging.trace`), every pool records its residency calls there.
    pub fn new(
        plans: &[PoolPlan],
        io: Arc<dyn BlockIo>,
        trace: Option<&Arc<TraceFile>>,
    ) -> Result<Self> {
        let mut pools = Vec::with_capacity(plans.len());
        let mut keys = Vec::with_capacity(plans.len());
        for p in plans {
            let pool = HostPager::new(p.n_slots, p.slot_bytes, Arc::clone(&io))?;
            if let Some(t) = trace {
                let what = if p.experts { "expert" } else { "whole" };
                pool.trace_to(t, format!("cpu {what} {}B", p.slot_bytes), p.n_blocks)?;
            }
            pools.push(pool);
            keys.push(ClassKey {
                slot_bytes: p.slot_bytes,
                experts: p.experts,
            });
        }
        Ok(Self {
            next_block: Mutex::new(vec![0; pools.len()]),
            pools,
            keys,
            wait_ns: AtomicU64::new(0),
        })
    }

    fn pool_of(&self, key: ClassKey) -> Option<usize> {
        self.keys.iter().position(|&k| k == key)
    }

    /// Reserve `n` consecutive block ids in `pool`.
    fn take_ids(&self, pool: usize, n: u32) -> u32 {
        let mut next = self
            .next_block
            .lock()
            .expect("no thread panics while holding this lock");
        let first = next[pool];
        next[pool] += n;
        first
    }

    /// Register one weight's file ranges, or decline it.
    ///
    /// `Ok(None)` means this weight has no pool (too small, or its class did not fit the budget) —
    /// the caller maps it instead.
    pub fn register(&self, ranges: &[(u64, usize)]) -> Result<Option<PagedId>> {
        let nbytes: usize = ranges.iter().map(|(_, l)| l).sum();
        let Some(pool) = self.pool_of(ClassKey {
            slot_bytes: nbytes,
            experts: false,
        }) else {
            return Ok(None);
        };
        let block = self.take_ids(pool, 1);
        self.pools[pool].register(BlockDesc {
            id: block,
            extents: extents(ranges),
        })?;
        Ok(Some(PagedId { pool, block }))
    }

    /// Register an expert bank of `n_expert` equal slices as one block per expert, or decline it.
    ///
    /// `Ok(None)` means there is no expert pool for this bank — it does not split evenly, or its
    /// class did not fit the budget. The caller then offers it to [`Self::register`] whole, which
    /// finds the pool [`plan_pools`] gave an uneven bank, or declines it too.
    pub fn register_experts(
        &self,
        ranges: &[(u64, usize)],
        n_expert: usize,
    ) -> Result<Option<PagedExperts>> {
        let nbytes: usize = ranges.iter().map(|(_, l)| l).sum();
        if !splits(nbytes, n_expert) {
            return Ok(None);
        }
        let stride = nbytes / n_expert;
        let Some(pool) = self.pool_of(ClassKey {
            slot_bytes: stride,
            experts: true,
        }) else {
            return Ok(None);
        };
        let n = u32::try_from(n_expert)
            .map_err(|_| Error::backend(format!("{n_expert} experts do not fit a block id")))?;
        let first = self.take_ids(pool, n);
        let all = extents(ranges);
        for e in 0..n_expert {
            self.pools[pool].register(BlockDesc {
                id: first + e as u32,
                extents: sub_extents(&all, e * stride, stride),
            })?;
        }
        Ok(Some(PagedExperts {
            pool,
            first,
            n_expert: n,
        }))
    }

    /// Make `id`'s bytes resident and pin them, reading from the model file on a miss.
    ///
    /// [`Insert::Cold`] is the policy: a forward pass visits weights in a fixed order and returns
    /// to the first only after touching every other, so the block just used is the one whose next
    /// use is furthest away. Recency is the pathological choice for that shape — it is what the OS
    /// page cache does, and it collapses under it.
    pub fn pin(&self, id: PagedId) -> Result<Pin<'_>> {
        self.pin_as(id, Insert::Cold)
    }

    /// [`Self::pin`], placing a miss (and promoting a hit) as `insert` says — see
    /// [`whole_insert`] for which.
    pub fn pin_as(&self, id: PagedId, insert: Insert) -> Result<Pin<'_>> {
        self.pools[id.pool].pin(id.block, insert)
    }

    /// Make `id` the next victim of its pool once its pins are gone, if it is resident: its
    /// reader is done with it ([`WeightReuse::Done`]).
    pub fn demote(&self, id: PagedId) {
        self.pools[id.pool].demote(id.block);
    }

    /// [`Self::demote`] every resident expert of `bank` but those in `keep`.
    pub fn demote_experts(&self, bank: PagedExperts, keep: &[usize]) {
        for e in 0..bank.n_expert {
            if !keep.contains(&(e as usize)) {
                self.pools[bank.pool].demote(bank.first + e);
            }
        }
    }

    /// How many experts of each bank of `bank`'s pool a finished layer may keep out of its
    /// demotion ([`done_keep`]): the pool's slots beyond one op's pins (`n_expert` for each of the
    /// op's `banks_per_op` banks), shared by every bank registered with the pool, and at most
    /// [`DONE_KEEP_EXPERTS`]. So the kept sets of every layer fit beside the pins of the op that
    /// runs, and a pool at its floor keeps none.
    pub fn done_keep_share(&self, bank: PagedExperts, banks_per_op: usize) -> usize {
        let n_expert = bank.n_expert();
        let registered =
            self.next_block
                .lock()
                .expect("no thread panics while holding this lock")[bank.pool] as usize;
        let banks = (registered / n_expert.max(1)).max(1);
        let spare = self.pools[bank.pool]
            .n_slots()
            .saturating_sub(n_expert * banks_per_op);
        (spare / banks).min(DONE_KEEP_EXPERTS)
    }

    /// Whether some pool has more blocks registered than slots, and slots to keep a block in: a
    /// pass over its blocks then reads some of them from disk again, and the order of the passes
    /// decides how many (`Backend::host_streams`). A pool that holds all of its blocks reads each
    /// once per session whatever the order, and one with no slot caches nothing to save.
    pub fn streams(&self) -> bool {
        let next = self
            .next_block
            .lock()
            .expect("no thread panics while holding this lock");
        self.pools
            .iter()
            .zip(next.iter())
            .any(|(p, &n)| p.n_slots() > 0 && n as usize > p.n_slots())
    }

    /// Make expert `e` of `bank` resident and pin it, reading from the model file on a miss, and
    /// place it in the recency order as `insert` says — see [`expert_insert`] for which.
    ///
    /// Safe to call for several experts at once from several threads, and meant to be: each miss
    /// reads outside its pool's lock, so concurrent calls keep several reads in flight.
    pub fn pin_expert(&self, bank: PagedExperts, e: usize, insert: Insert) -> Result<Pin<'_>> {
        if e >= bank.n_expert() {
            return Err(Error::backend(format!(
                "host pager: expert {e} of a {}-expert bank",
                bank.n_expert
            )));
        }
        self.pools[bank.pool].pin(bank.first + e as u32, insert)
    }

    /// Pin `id` only if it is already resident — the read path, which runs after the op's pre-step
    /// has pinned everything the op names.
    pub fn try_pin(&self, id: PagedId) -> Option<Pin<'_>> {
        self.pools[id.pool].try_pin(id.block)
    }

    /// Add `d` to the time spent waiting for residency (see [`Self::wait`]).
    pub fn note_wait(&self, d: std::time::Duration) {
        let ns = u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
        self.wait_ns.fetch_add(ns, Ordering::Relaxed);
    }

    /// Total wall time callers reported waiting for weights to become resident, through
    /// [`Self::note_wait`].
    pub fn wait(&self) -> std::time::Duration {
        std::time::Duration::from_nanos(self.wait_ns.load(Ordering::Relaxed))
    }

    /// `paging.trace`: hand every pool's buffered trace events to the trace file — every pool,
    /// even after one fails — and return the first failure.
    pub fn flush_trace(&self) -> Result<()> {
        let results: Vec<Result<()>> = self.pools.iter().map(HostPager::flush_trace).collect();
        results.into_iter().collect()
    }

    /// Every pool's shape and activity, for the paging report.
    pub fn pool_stats(&self) -> Vec<PoolReport> {
        self.pools
            .iter()
            .zip(&self.keys)
            .map(|(p, k)| PoolReport {
                slot_bytes: p.slot_bytes(),
                n_slots: p.n_slots(),
                experts: k.experts,
                stats: p.stats(),
            })
            .collect()
    }

    /// The arena bytes no read has written yet. An arena is a zeroed allocation, which takes
    /// memory only as blocks are read into it, so the host still counts these as available.
    pub fn unwritten_bytes(&self) -> usize {
        self.pools
            .iter()
            .map(|p| {
                let s = p.stats();
                // A slot is written again only once every slot has been.
                let filled = usize::try_from(s.reads - s.streamed)
                    .unwrap_or(usize::MAX)
                    .min(p.n_slots());
                p.arena_bytes() - filled * p.slot_bytes()
            })
            .sum()
    }

    /// Bytes committed to arenas — what the process actually holds.
    pub fn arena_bytes(&self) -> usize {
        self.pools.iter().map(|p| p.arena_bytes()).sum()
    }
}

/// `(offset, len)` file ranges as block extents.
fn extents(ranges: &[(u64, usize)]) -> Vec<BlockExtent> {
    ranges
        .iter()
        .map(|&(offset, len)| BlockExtent { offset, len })
        .collect()
}

/// The extents covering bytes `[at, at + len)` of the concatenation of `all` — one expert's slice
/// of a bank whose bytes may span several file ranges.
fn sub_extents(all: &[BlockExtent], at: usize, len: usize) -> Vec<BlockExtent> {
    let mut out = Vec::new();
    let (mut skip, mut want) = (at, len);
    for e in all {
        if want == 0 {
            break;
        }
        if skip >= e.len {
            skip -= e.len;
            continue;
        }
        let n = (e.len - skip).min(want);
        out.push(BlockExtent {
            offset: e.offset + skip as u64,
            len: n,
        });
        want -= n;
        skip = 0;
    }
    out
}

#[cfg(test)]
#[path = "paged_tests.rs"]
mod tests;
