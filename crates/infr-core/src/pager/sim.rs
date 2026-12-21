//! Offline eviction-policy simulator: how many misses a trace costs under a policy other than the
//! one [`Pager`](super::Pager) runs, with no model and no device.
//!
//! [`simulate`] owns everything a policy must not change — residency, the slot count, the batch
//! epoch guard, pins, and the hit/miss/eviction counting — exactly as `Pager` defines them. A
//! [`Policy`] only orders the resident blocks and names a victim among those the driver says are
//! evictable. Today's pager is [`Recency`] here, which exists to prove the driver right: on every
//! trace it must reproduce the real pager's counts (the tests check it, and so does the replay
//! benchmark on recorded traces).
//!
//! [`Belady`] is the fewest misses this exact request sequence allows under the same batch guard
//! and pins — but only for traces made of `begin_batch`, the `touch` family, `resolve_and_pin`
//! and `unpin` ([`belady_is_a_bound`]). For those, which blocks are evictable at any point depends
//! only on the requests, never on earlier victim choices, so the classic exchange argument for
//! MIN carries over; that is an argument, not a written proof, and it is checked by brute force
//! against every victim choice on thousands of small random traces (the tests). A trace with
//! `pin_if_resident` probes or `repin`s is NOT covered: those pin a block only if it is resident,
//! so the pins — and with them which blocks may be evicted — depend on the policy, and Belady can
//! lose to another policy there (`belady_is_not_a_bound_once_probes_pin`). `evict` is excluded
//! too, since nothing has checked it. The bound is also only for THIS request sequence: a caller
//! whose requests depend on residency (the MoE decode path picks touch-all or routed touches from
//! `all_resident`) would make different requests under a different policy.
//!
//! A group touch ([`Call::TouchGroup`]) is read as the request it stands for: a `touch` of every
//! member in id order ([`expand_groups`]). That is exactly what the pager does with one it accepts;
//! one it refuses (a member absent) changes nothing in the pager but would admit the missing
//! members here. The MoE session only makes a group touch after checking the group is resident, so
//! a recorded trace holds none it refused, and the replay benchmark checks [`Recency`]'s counts
//! against the pager's on every trace, which would catch one.
//!
//! A candidate policy (S3-FIFO, ARC, a TinyLFU admission filter, ...) is one more [`Policy`] impl.
//! Admission (declining to cache a block at all) is not expressible yet: the driver admits every
//! miss, as `Pager` must.

use super::trace::Call;
use super::{BlockId, Insert};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// An eviction policy, driven by [`simulate`]. `at` is the index of the current call in the
/// trace, so an offline policy can look ahead.
pub trait Policy {
    fn name(&self) -> String;
    /// Called once before the run with the whole call sequence. Online policies ignore it.
    fn prepare(&mut self, _calls: &[Call]) {}
    /// `call` (at `at`) found `id` resident.
    fn hit(&mut self, at: usize, id: BlockId, call: Call);
    /// `call` (at `at`) admitted `id`, after any eviction it needed.
    fn insert(&mut self, at: usize, id: BlockId, call: Call);
    /// `id` left the cache: as a victim, or through an explicit `evict`.
    fn remove(&mut self, id: BlockId);
    /// The caller said resident `id` will not be read for a long while ([`Call::Demote`]). A
    /// policy that orders by recency moves it to the cold end; one that does not may ignore it.
    fn demote(&mut self, _id: BlockId) {}
    /// The block to evict among the resident ones `evictable` accepts, or `None` if it accepts
    /// none. The driver removes it (and calls [`Self::remove`]).
    fn victim(&mut self, at: usize, evictable: &dyn Fn(BlockId) -> bool) -> Option<BlockId>;
}

/// What a simulated run counted. `hits`, `misses` and `evictions` mean what
/// [`PagerStats`](super::PagerStats) means by them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SimStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Admissions refused because every resident block was protected (`resolve_and_pin`'s
    /// `None`; for the infallible entry points, the state the real pager panics on).
    pub refused: u64,
    /// `unpin`s of a block this run held no pin on. Zero when replaying the recording policy; a
    /// different policy can leave a probe (`pin_if_resident`) unpinned that the recording pinned.
    pub unbalanced_unpins: u64,
}

/// Whether [`Belady`]'s misses are a lower bound for `calls`: true when the trace holds only
/// `begin_batch`, `touch`, `touch_cold`, `schedule`, `resolve_and_pin`, `unpin` and group touches
/// (which the simulator reads as touches; see the module doc), and not for probes, repins and
/// evicts (see the module doc for why).
pub fn belady_is_a_bound(calls: &[Call]) -> bool {
    calls.iter().all(|c| {
        matches!(
            c,
            Call::BeginBatch
                | Call::Touch(_)
                | Call::TouchCold(_)
                | Call::Schedule(_)
                | Call::ResolveAndPin(..)
                | Call::Unpin(_)
                | Call::TouchGroup(..)
        )
    })
}

/// `calls` with every group touch replaced by a `touch` of each member in id order — the requests
/// it stands for (see the module doc). Every other call is kept as it is.
pub fn expand_groups(calls: &[Call]) -> Vec<Call> {
    let mut out = Vec::with_capacity(calls.len());
    for &c in calls {
        match c {
            Call::TouchGroup(first, len) => out.extend((first..first + len).map(Call::Touch)),
            other => out.push(other),
        }
    }
    out
}

/// Run `calls` against a cache of `n_slots` under `policy`.
pub fn simulate(n_slots: usize, calls: &[Call], policy: &mut dyn Policy) -> SimStats {
    let [whole, _] = simulate_split(n_slots, calls, policy, calls.len());
    whole
}

/// [`simulate`], with the counts of calls before `split` and from `split` on reported apart — one
/// run, so the policy's decisions are those of the whole trace (a prefill/decode boundary, say).
/// `split` indexes `calls` as given; a group touch counts in the phase it was made in.
pub fn simulate_split(
    n_slots: usize,
    calls: &[Call],
    policy: &mut dyn Policy,
    split: usize,
) -> [SimStats; 2] {
    let split = expand_groups(&calls[..split.min(calls.len())]).len();
    let calls = &expand_groups(calls)[..];
    let mut phases = [SimStats::default(); 2];
    // Resident block -> the batch epoch of its last touch, as `Pager` keeps it in the block's slot.
    let mut resident: HashMap<BlockId, u64> = HashMap::with_capacity(n_slots);
    let mut pins: HashMap<BlockId, u32> = HashMap::new();
    let mut cur_epoch = 0u64;
    policy.prepare(calls);
    for (at, &call) in calls.iter().enumerate() {
        let s = &mut phases[usize::from(at >= split)];
        let (id, admits, counted_miss) = match call {
            Call::BeginBatch => {
                cur_epoch += 1;
                continue;
            }
            Call::Touch(id) | Call::TouchCold(id) | Call::Schedule(id) => (id, true, true),
            Call::ResolveAndPin(id, _) => (id, true, true),
            Call::PinIfResident(id) => (id, false, false),
            Call::Repin(id) => {
                // Uncounted, and no epoch, as `Pager::repin` — but still a use, which an offline
                // policy has to see to keep its look-ahead current.
                if resident.contains_key(&id) {
                    *pins.entry(id).or_insert(0) += 1;
                    policy.hit(at, id, call);
                }
                continue;
            }
            Call::Unpin(id) => {
                match pins.get_mut(&id) {
                    Some(n) if *n > 1 => *n -= 1,
                    Some(_) => {
                        pins.remove(&id);
                    }
                    None => s.unbalanced_unpins += 1,
                }
                continue;
            }
            Call::Evict(id) => {
                if resident.remove(&id).is_some() {
                    pins.remove(&id);
                    policy.remove(id);
                }
                continue;
            }
            Call::Demote(id) => {
                if resident.contains_key(&id) {
                    policy.demote(id);
                }
                continue;
            }
            Call::TouchGroup(..) => unreachable!("expanded above"),
        };
        let pins_on_success = matches!(call, Call::ResolveAndPin(..) | Call::PinIfResident(_));
        if resident.contains_key(&id) {
            resident.insert(id, cur_epoch);
            s.hits += 1;
            policy.hit(at, id, call);
        } else if admits {
            if resident.len() >= n_slots {
                // `Pager::take_slot{,_opt}`: the batch guard applies once batches are in use.
                let batches = cur_epoch != 0;
                let evictable = |b: BlockId| {
                    !(batches && resident.get(&b) == Some(&cur_epoch)) && !pins.contains_key(&b)
                };
                let Some(v) = policy.victim(at, &evictable) else {
                    s.refused += 1;
                    continue;
                };
                assert!(
                    evictable(v),
                    "{} chose block {v}, which is not evictable",
                    policy.name()
                );
                resident.remove(&v);
                policy.remove(v);
                s.evictions += 1;
            }
            resident.insert(id, cur_epoch);
            if counted_miss {
                s.misses += 1;
            }
            policy.insert(at, id, call);
        } else {
            continue;
        }
        if pins_on_success {
            *pins.entry(id).or_insert(0) += 1;
        }
    }
    phases
}

/// Today's [`Pager`](super::Pager) policy as a [`Policy`]: recency with the two insertion points.
/// `touch` (and an MRU `resolve_and_pin`) promotes on a hit and inserts at the hot end;
/// `touch_cold`, `schedule` and a cold `resolve_and_pin` leave a hit in place and insert at the
/// cold end; a `pin_if_resident` hit does not promote.
#[derive(Debug, Default)]
pub struct Recency {
    order: BTreeMap<i64, BlockId>,
    stamp: HashMap<BlockId, i64>,
    hot: i64,
    cold: i64,
}

impl Recency {
    fn place(&mut self, id: BlockId, stamp: i64) {
        if let Some(old) = self.stamp.insert(id, stamp) {
            self.order.remove(&old);
        }
        self.order.insert(stamp, id);
    }

    fn mru(&mut self, id: BlockId) {
        self.hot += 1;
        self.place(id, self.hot);
    }
}

impl Policy for Recency {
    fn name(&self) -> String {
        "current (recency)".into()
    }

    fn hit(&mut self, _at: usize, id: BlockId, call: Call) {
        if matches!(call, Call::Touch(_) | Call::ResolveAndPin(_, Insert::Mru)) {
            self.mru(id);
        }
    }

    fn insert(&mut self, _at: usize, id: BlockId, call: Call) {
        match call {
            Call::Touch(_) | Call::ResolveAndPin(_, Insert::Mru) => self.mru(id),
            _ => {
                self.cold -= 1;
                self.place(id, self.cold);
            }
        }
    }

    fn remove(&mut self, id: BlockId) {
        if let Some(s) = self.stamp.remove(&id) {
            self.order.remove(&s);
        }
    }

    fn demote(&mut self, id: BlockId) {
        self.cold -= 1;
        self.place(id, self.cold);
    }

    fn victim(&mut self, _at: usize, evictable: &dyn Fn(BlockId) -> bool) -> Option<BlockId> {
        self.order.values().copied().find(|&b| evictable(b))
    }
}

/// Belady's MIN: evict the evictable block whose next use is furthest in the future (or that is
/// never used again). Run through [`simulate`], it honours the same batch guard and pins as the
/// real pager.
///
/// **Its misses are a lower bound only where [`belady_is_a_bound`] holds** (no probes, repins or
/// evicts; see the module doc): there the bound holds by an exchange argument and was checked by
/// brute force on small random traces, not proven. On a trace with probes it is a heuristic, and
/// callers must not report it as the optimum. Either way it bounds only the recorded request
/// sequence, not what a caller would have requested under another policy.
///
/// A use is any call that names the block and could hit it (`touch`, `touch_cold`, `schedule`,
/// `resolve_and_pin`, and the out-of-scope `pin_if_resident` and `repin`).
#[derive(Debug, Default)]
pub struct Belady {
    /// For each call index, the index of the next call using the same block (`usize::MAX`: never).
    next_use: Vec<usize>,
    /// Resident blocks by (next use, id).
    by_next: BTreeSet<(usize, BlockId)>,
    key: HashMap<BlockId, usize>,
}

impl Belady {
    fn uses(call: Call) -> Option<BlockId> {
        match call {
            Call::Touch(id)
            | Call::TouchCold(id)
            | Call::Schedule(id)
            | Call::ResolveAndPin(id, _)
            | Call::PinIfResident(id)
            | Call::Repin(id) => Some(id),
            Call::BeginBatch | Call::Unpin(_) | Call::Evict(_) | Call::Demote(_) => None,
            Call::TouchGroup(..) => unreachable!("`simulate` expands group touches"),
        }
    }

    fn seen(&mut self, at: usize, id: BlockId) {
        let next = self.next_use[at];
        if let Some(old) = self.key.insert(id, next) {
            self.by_next.remove(&(old, id));
        }
        self.by_next.insert((next, id));
    }
}

impl Policy for Belady {
    fn name(&self) -> String {
        "Belady".into()
    }

    fn prepare(&mut self, calls: &[Call]) {
        self.next_use = vec![usize::MAX; calls.len()];
        let mut later: HashMap<BlockId, usize> = HashMap::new();
        for (i, &c) in calls.iter().enumerate().rev() {
            if let Some(id) = Self::uses(c) {
                if let Some(&n) = later.get(&id) {
                    self.next_use[i] = n;
                }
                later.insert(id, i);
            }
        }
    }

    fn hit(&mut self, at: usize, id: BlockId, _call: Call) {
        self.seen(at, id);
    }

    fn insert(&mut self, at: usize, id: BlockId, _call: Call) {
        self.seen(at, id);
    }

    fn remove(&mut self, id: BlockId) {
        if let Some(k) = self.key.remove(&id) {
            self.by_next.remove(&(k, id));
        }
    }

    fn victim(&mut self, _at: usize, evictable: &dyn Fn(BlockId) -> bool) -> Option<BlockId> {
        self.by_next
            .iter()
            .rev()
            .map(|&(_, b)| b)
            .find(|&b| evictable(b))
    }
}

#[cfg(test)]
#[path = "sim/sim_tests.rs"]
mod tests;
