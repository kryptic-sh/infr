use super::super::shapes::{cyclic_sweep, Moe};
use super::super::trace::{replay, PoolTrace};
use super::*;

fn touches(ids: &[BlockId]) -> Vec<Call> {
    ids.iter().map(|&id| Call::Touch(id)).collect()
}

fn misses(n_slots: usize, calls: &[Call], policy: &mut dyn Policy) -> u64 {
    simulate(n_slots, calls, policy).misses
}

/// The textbook reference string (Silberschatz et al., "Operating System Concepts", the
/// page-replacement chapter): with three frames, OPT faults 9 times and LRU 12.
#[test]
fn belady_and_lru_match_the_textbook_reference_string() {
    let refs = [7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2, 1, 2, 0, 1, 7, 0, 1];
    let calls = touches(&refs);
    assert_eq!(misses(3, &calls, &mut Belady::default()), 9);
    assert_eq!(misses(3, &calls, &mut Recency::default()), 12);
}

/// The case LRU is pessimal on: a cyclic sweep over one block more than the cache holds.
/// With 2 slots over 0,1,2 x3, LRU misses all 9; MIN misses at positions 0, 1, 2, 4, 6, 8
/// (worked by hand: each miss after warm-up evicts the block the sweep reaches last).
#[test]
fn belady_beats_lru_on_a_sweep_one_larger_than_the_cache() {
    let calls = touches(&[0, 1, 2, 0, 1, 2, 0, 1, 2]);
    assert_eq!(misses(2, &calls, &mut Recency::default()), 9);
    assert_eq!(misses(2, &calls, &mut Belady::default()), 6);
}

/// The batch guard binds Belady too: block 0, never used again, is the unconstrained victim
/// at `t2`, but the current batch touched it, so 1 must go and then miss.
#[test]
fn belady_honours_the_batch_guard() {
    let calls = [
        Call::BeginBatch,
        Call::Touch(1),
        Call::BeginBatch,
        Call::Touch(0),
        Call::Touch(2),
        Call::BeginBatch,
        Call::Touch(1),
    ];
    assert_eq!(misses(2, &calls, &mut Belady::default()), 4);
    // Without batches the same accesses give MIN its free choice.
    let free: Vec<Call> = calls
        .iter()
        .copied()
        .filter(|c| *c != Call::BeginBatch)
        .collect();
    assert_eq!(misses(2, &free, &mut Belady::default()), 3);
}

/// Pins bind Belady too: pinned block 1 is never used again, but 2 must be the victim.
#[test]
fn belady_honours_pins() {
    let r = |id| Call::ResolveAndPin(id, Insert::Mru);
    let calls = [r(1), r(2), Call::Unpin(2), r(3), Call::Unpin(3), r(2)];
    let s = simulate(2, &calls, &mut Belady::default());
    assert_eq!((s.misses, s.refused), (4, 0));
    let unpinned = [
        r(1),
        Call::Unpin(1),
        r(2),
        Call::Unpin(2),
        r(3),
        Call::Unpin(3),
        r(2),
    ];
    assert_eq!(misses(2, &unpinned, &mut Belady::default()), 3);
    // Every resident block pinned: refused, as `resolve_and_pin` returns `None`.
    let s = simulate(1, &[r(1), r(2)], &mut Belady::default());
    assert_eq!((s.misses, s.refused), (1, 1));
}

/// The reviewer's counterexample: with `pin_if_resident` probes in the trace, Belady is not the
/// optimum. A probe pins only a resident block, so what is pinned later depends on what MIN
/// kept, and the brute force finds a schedule with one miss fewer. Documents the limitation;
/// [`belady_is_a_bound`] is what keeps such a trace from being reported as a bound.
#[test]
fn belady_is_not_a_bound_once_probes_pin() {
    let r = |id| Call::ResolveAndPin(id, Insert::Mru);
    let (b, u, q) = (Call::BeginBatch, Call::Unpin, Call::PinIfResident);
    let calls = [
        r(1),
        r(4),
        r(0),
        u(1),
        u(4),
        b,
        b,
        r(3),
        b,
        u(3),
        u(0),
        q(1),
        r(4),
        b,
        u(1),
        q(3),
    ];
    assert!(!belady_is_a_bound(&calls));
    assert_eq!(simulate(3, &calls, &mut Belady::default()).misses, 5);
    assert_eq!(brute_force_optimum(3, &calls), Some(4));
}

/// The fewest misses any sequence of victim choices achieves on `calls`, by trying them all,
/// under exactly [`simulate`]'s rules. Branches that refuse an admission are dropped (a
/// refusal is not a miss, so counting it as one or as nothing would both mislead); `None` if
/// every branch refuses. Memoised on the state that decides the future: the call index, and
/// for each resident block whether the current batch touched it and its pin count.
fn brute_force_optimum(n_slots: usize, calls: &[Call]) -> Option<u64> {
    type Key = (usize, Vec<(BlockId, bool, u32)>);
    #[derive(Clone)]
    struct St {
        resident: HashMap<BlockId, u64>,
        pins: HashMap<BlockId, u32>,
        epoch: u64,
    }
    fn go(
        at: usize,
        mut st: St,
        n_slots: usize,
        calls: &[Call],
        memo: &mut HashMap<Key, Option<u64>>,
    ) -> Option<u64> {
        let mut key: Vec<_> = st
            .resident
            .iter()
            .map(|(&b, &e)| (b, e == st.epoch, st.pins.get(&b).copied().unwrap_or(0)))
            .collect();
        key.sort_unstable();
        let key = (at, key);
        if let Some(&v) = memo.get(&key) {
            return v;
        }
        let Some(&call) = calls.get(at) else {
            return Some(0);
        };
        let pin = |st: &mut St, id| *st.pins.entry(id).or_insert(0) += 1;
        let out = match call {
            Call::BeginBatch => {
                st.epoch += 1;
                go(at + 1, st, n_slots, calls, memo)
            }
            Call::Unpin(id) => {
                match st.pins.get(&id).copied() {
                    Some(n) if n > 1 => {
                        st.pins.insert(id, n - 1);
                    }
                    Some(_) => {
                        st.pins.remove(&id);
                    }
                    None => {}
                }
                go(at + 1, st, n_slots, calls, memo)
            }
            Call::Evict(id) => {
                if st.resident.remove(&id).is_some() {
                    st.pins.remove(&id);
                }
                go(at + 1, st, n_slots, calls, memo)
            }
            // Victim choice is the brute force's own, so an ordering hint changes nothing.
            Call::Demote(_) => go(at + 1, st, n_slots, calls, memo),
            Call::Repin(id) => {
                if st.resident.contains_key(&id) {
                    pin(&mut st, id);
                }
                go(at + 1, st, n_slots, calls, memo)
            }
            Call::PinIfResident(id) => {
                if st.resident.contains_key(&id) {
                    st.resident.insert(id, st.epoch);
                    pin(&mut st, id);
                }
                go(at + 1, st, n_slots, calls, memo)
            }
            Call::TouchGroup(..) => unreachable!("random traces hold no group touches"),
            Call::Touch(id)
            | Call::TouchCold(id)
            | Call::Schedule(id)
            | Call::ResolveAndPin(id, _) => {
                let pins = matches!(call, Call::ResolveAndPin(..));
                if st.resident.contains_key(&id) {
                    st.resident.insert(id, st.epoch);
                    if pins {
                        pin(&mut st, id);
                    }
                    go(at + 1, st, n_slots, calls, memo)
                } else {
                    let admit = |mut st: St, memo: &mut HashMap<Key, Option<u64>>| {
                        st.resident.insert(id, st.epoch);
                        if pins {
                            pin(&mut st, id);
                        }
                        go(at + 1, st, n_slots, calls, memo).map(|m| m + 1)
                    };
                    if st.resident.len() < n_slots {
                        admit(st, memo)
                    } else {
                        let batches = st.epoch != 0;
                        let victims: Vec<BlockId> = st
                            .resident
                            .iter()
                            .filter(|&(b, &e)| {
                                !(batches && e == st.epoch) && !st.pins.contains_key(b)
                            })
                            .map(|(&b, _)| b)
                            .collect();
                        victims
                            .into_iter()
                            .filter_map(|v| {
                                let mut next = st.clone();
                                next.resident.remove(&v);
                                admit(next, memo)
                            })
                            .min()
                    }
                }
            }
        };
        memo.insert(key, out);
        out
    }
    let st = St {
        resident: HashMap::new(),
        pins: HashMap::new(),
        epoch: 0,
    };
    go(0, st, n_slots, calls, &mut HashMap::new())
}

/// A random trace of the kinds [`belady_is_a_bound`] accepts: touches of every flavour,
/// batches, and `resolve_and_pin`s each released by a later `unpin`. It stays inside the
/// pager's own contract — a batch's distinct blocks plus the held pins never reach `n_slots`
/// (a new batch opens first) — so every admission has a victim under any policy.
fn random_trace(
    rng: &mut super::super::shapes::XorShift64,
    n_slots: usize,
    n_ids: usize,
    len: usize,
) -> Vec<Call> {
    let mut calls = Vec::with_capacity(len);
    let mut held: Vec<BlockId> = Vec::new();
    let mut batch: Vec<BlockId> = Vec::new();
    while calls.len() < len {
        let id = rng.below(n_ids) as BlockId;
        let kind = rng.below(8);
        if kind == 0 {
            calls.push(Call::BeginBatch);
            batch.clear();
            continue;
        }
        if (4..=5).contains(&kind) && !held.is_empty() {
            calls.push(Call::Unpin(held.swap_remove(rng.below(held.len()))));
            continue;
        }
        let pins = kind == 3;
        let grows = usize::from(!batch.contains(&id)) + usize::from(pins);
        if batch.len() + held.len() + grows >= n_slots {
            calls.push(Call::BeginBatch);
            batch.clear();
            if held.len() + 1 + usize::from(pins) >= n_slots {
                continue; // too many pins held for this one; let an unpin come first
            }
        }
        if !batch.contains(&id) {
            batch.push(id);
        }
        calls.push(match kind {
            1 => Call::TouchCold(id),
            2 => Call::Schedule(id),
            3 => {
                held.push(id);
                Call::ResolveAndPin(id, Insert::Mru)
            }
            _ => Call::Touch(id),
        });
    }
    calls
}

/// The property the reports rest on: on traces of the supported kinds, Belady's misses equal
/// the true optimum found by trying every victim choice. Seeded; a trace where Belady refuses
/// an admission is skipped (and counted, so the test cannot pass by skipping everything).
#[test]
fn belady_is_the_optimum_on_small_random_traces() {
    let mut rng = super::super::shapes::XorShift64::new(0x5eed);
    let (mut checked, mut skipped) = (0, 0);
    for i in 0..3000 {
        let n_slots = 2 + i % 3;
        let calls = random_trace(&mut rng, n_slots, n_slots + 3, 14);
        assert!(belady_is_a_bound(&calls));
        let opt = simulate(n_slots, &calls, &mut Belady::default());
        if opt.refused != 0 {
            skipped += 1;
            continue;
        }
        let best = brute_force_optimum(n_slots, &calls);
        assert_eq!(
            Some(opt.misses),
            best,
            "{n_slots} slots: Belady {} misses, optimum {best:?} on {calls:?}",
            opt.misses
        );
        checked += 1;
    }
    assert!(
        checked > 2000,
        "only {checked} traces checked ({skipped} skipped)"
    );
}

/// The phase split is the whole run cut in two, not two runs.
#[test]
fn a_split_run_adds_up_to_the_whole() {
    let t = Moe {
        n_layers: 4,
        n_expert: 16,
        top_k: 4,
        zipf_s: 1,
    }
    .session(24, 20, 9);
    let whole = simulate(t.n_slots, &t.calls, &mut Belady::default());
    let [a, b] = simulate_split(
        t.n_slots,
        &t.calls,
        &mut Belady::default(),
        t.calls.len() / 3,
    );
    assert_eq!(a.misses + b.misses, whole.misses);
    assert_eq!(a.hits + b.hits, whole.hits);
    assert!(a.misses > 0 && b.misses > 0);
}

/// The generated shapes at reduced sizes (the full ones run in the replay benchmark).
fn small_shapes() -> Vec<PoolTrace> {
    let m = Moe {
        n_layers: 6,
        n_expert: 16,
        top_k: 4,
        zipf_s: 1,
    };
    let mut out = vec![cyclic_sweep(10, 4, 5), cyclic_sweep(40, 8, 4)];
    for slots in [16, 40, 72] {
        out.push(m.prefill(slots, 3));
        out.push(m.decode_routed(slots, 40, 3));
        out.push(m.session(slots, 40, 5));
        // Demotions: `Recency::demote` against the real pager's cold-end move.
        out.push(m.layer_major_session(slots, 3, 2, 2, 40, 7));
    }
    out.push(m.decode_resident(4));
    out.push(m.decode_resident_grouped(4));
    out
}

/// The driver is what Belady's numbers rest on, so it must be right: driving today's policy
/// through it reproduces the real pager's counts exactly, on every shape.
#[test]
fn the_driver_reproduces_the_real_pager() {
    for t in small_shapes() {
        let real = replay(&t).expect("generated traces have no outcomes to diverge from");
        let sim = simulate(t.n_slots, &t.calls, &mut Recency::default());
        assert_eq!(
            (sim.hits, sim.misses, sim.evictions, sim.refused),
            (real.hits, real.misses, real.evictions, 0),
            "{}",
            t.label
        );
    }
}

/// MIN is a lower bound: never more misses than today's policy, on any shape.
#[test]
fn belady_never_misses_more_than_the_current_policy() {
    for t in small_shapes() {
        let cur = simulate(t.n_slots, &t.calls, &mut Recency::default());
        let opt = simulate(t.n_slots, &t.calls, &mut Belady::default());
        assert!(
            opt.misses <= cur.misses,
            "{}: Belady {} > current {}",
            t.label,
            opt.misses,
            cur.misses
        );
        assert_eq!(opt.refused, 0, "{}", t.label);
    }
}

/// `schedule` on a cyclic sweep keeps a fixed resident prefix, which is NOT what MIN does:
/// MIN rotates which blocks it keeps and wins a little more (on 0,1,2 through 2 slots: 6
/// misses to the fixed prefix's 7). The pager's own
/// `schedule_cyclic_sweep_keeps_a_stable_prefix` pins the prefix's count. Pinned here: a gap
/// exists, and it stays under one miss per pass (in steady state it tends to
/// `(C - 1) / (N - 1)` per pass; short runs carry an end effect of a few misses).
#[test]
fn schedule_on_a_sweep_is_within_one_miss_per_pass_of_belady() {
    for (n_blocks, n_slots, passes) in [(3, 2, 3), (10, 4, 5), (40, 8, 6)] {
        let t = cyclic_sweep(n_blocks, n_slots, passes);
        let cur = simulate(t.n_slots, &t.calls, &mut Recency::default()).misses;
        let opt = simulate(t.n_slots, &t.calls, &mut Belady::default()).misses;
        assert!(opt < cur, "{}: Belady {opt}, schedule {cur}", t.label);
        assert!(
            cur - opt <= passes as u64,
            "{}: Belady {opt}, schedule {cur}",
            t.label
        );
    }
    let t = cyclic_sweep(3, 2, 3);
    assert_eq!(
        simulate(t.n_slots, &t.calls, &mut Belady::default()).misses,
        6
    );
    assert_eq!(
        simulate(t.n_slots, &t.calls, &mut Recency::default()).misses,
        7
    );
}
