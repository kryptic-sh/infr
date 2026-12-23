use super::super::shapes::{cyclic_sweep, Moe, XorShift64};
use super::super::trace::{Call, Outcome};
use super::super::{BlockId, Insert, Pager, Resolution};
use super::Pager as Reference;

/// [`Call::apply`] for the reference model.
fn apply_ref(call: Call, r: &mut Reference) -> Outcome {
    match call {
        Call::BeginBatch => {
            r.begin_batch();
            Outcome::Done
        }
        Call::Touch(id) => Outcome::Resolved(r.touch(id)),
        Call::TouchCold(id) => Outcome::Resolved(r.touch_cold(id)),
        Call::Schedule(id) => Outcome::Resolved(r.schedule(id)),
        Call::ResolveAndPin(id, insert) => r
            .resolve_and_pin(id, insert)
            .map_or(Outcome::Refused, Outcome::Resolved),
        Call::PinIfResident(id) => Outcome::Slot(r.pin_if_resident(id)),
        Call::Repin(id) => Outcome::Slot(r.repin(id)),
        Call::Unpin(id) => {
            r.unpin(id);
            Outcome::Done
        }
        Call::Evict(id) => Outcome::Slot(r.evict(id)),
        Call::Demote(id) => Outcome::Slot(r.demote(id)),
        Call::TouchGroup(first, len) => {
            r.group_by(len);
            Outcome::Grouped(r.touch_group(first))
        }
    }
}

/// Whether a miss through an infallible entry point (`touch`, `touch_cold`, `schedule`) would
/// panic on `r`: the debug assertion against pins held, or a batch wider than the cache. The
/// differential run keeps to the contract instead; the panics have tests of their own.
fn infallible_miss_panics(r: &Reference) -> bool {
    if !r.free.is_empty() {
        return false;
    }
    if !r.pinned.is_empty() {
        return true;
    }
    let cur = r.cur_epoch;
    cur != 0
        && r.resident.keys().all(|b| {
            r.epoch.get(b) == Some(&cur)
                || r.groups
                    .as_ref()
                    .and_then(|g| g.stamp_of(*b))
                    .is_some_and(|(_, e)| e == cur)
        })
}

/// Whether `id`'s group has a group touch in force in `r`.
fn group_touched(r: &Reference, id: BlockId) -> bool {
    r.groups.as_ref().is_some_and(|g| g.stamp_of(id).is_some())
}

/// Both pagers side by side: every call goes to both, and every outcome, counter and piece of
/// observable state must agree.
struct Pair {
    a: Pager,
    r: Reference,
    n_ids: u32,
    what: String,
    calls: usize,
}

impl Pair {
    fn new(n_slots: usize, n_ids: u32, what: String) -> Self {
        Self {
            a: Pager::new(n_slots),
            r: Reference::new(n_slots),
            n_ids,
            what,
            calls: 0,
        }
    }

    fn group_by(&mut self, len: u32) {
        self.a.group_by(len);
        self.r.group_by(len);
    }

    fn apply(&mut self, call: Call) -> Outcome {
        let got = call.apply(&mut self.a);
        let want = apply_ref(call, &mut self.r);
        self.calls += 1;
        let at = || format!("{}, call {} ({call:?})", self.what, self.calls);
        assert_eq!(got, want, "{}", at());
        let (sa, sr) = (self.a.stats(), self.r.stats());
        assert_eq!(
            (sa.hits, sa.misses, sa.evictions),
            (sr.hits, sr.misses, sr.evictions),
            "{}",
            at()
        );
        assert_eq!(self.a.resident_count(), self.r.resident_count(), "{}", at());
        assert_eq!(self.a.pinned_blocks(), self.r.pinned_blocks(), "{}", at());
        got
    }

    /// `slot_of` for every id, and `group_is_resident` for every group.
    fn check_state(&self) {
        for id in 0..self.n_ids {
            assert_eq!(
                self.a.slot_of(id),
                self.r.slot_of(id),
                "{}, after call {}: slot_of({id})",
                self.what,
                self.calls
            );
        }
        if let Some(len) = self.a.group_len() {
            for first in (0..self.n_ids).step_by(len as usize) {
                assert_eq!(
                    self.a.group_is_resident(first),
                    self.r.group_is_resident(first),
                    "{}, after call {}: group_is_resident({first})",
                    self.what,
                    self.calls
                );
            }
        }
    }
}

/// One configuration of the random differential run.
#[derive(Debug, Clone, Copy)]
struct Case {
    n_slots: usize,
    n_ids: u32,
    /// Group length, and the step at which both pagers are grouped (0: from the start).
    group: Option<(u32, usize)>,
    /// One `begin_batch` per this many steps on average, or never (the legacy path).
    batch_every: Option<usize>,
    steps: usize,
}

/// How often the run reached the cases the refactor had to get right, so a run that never
/// reaches one fails instead of passing vacuously.
#[derive(Debug, Default)]
struct Reached {
    group_touches: u64,
    refusals: u64,
    evictions_under_group_touch: u64,
    admissions_into_touched_group: u64,
    pins_across_batches: u64,
    cold_hits: u64,
    legacy_evictions: u64,
    readmits_after_group_touch: u64,
    demotions: u64,
}

fn run(case: Case, seed: u64, reached: &mut Reached) {
    let mut rng = XorShift64::new(seed);
    let mut p = Pair::new(
        case.n_slots,
        case.n_ids,
        format!("{case:?}, seed {seed:#x}"),
    );
    let n_ids = case.n_ids as usize;
    // A drifting window of ids most calls draw from, so blocks are reused and groups fill.
    let width = (2 * case.n_slots).min(n_ids);
    let mut window = 0;
    let mut held: Vec<BlockId> = Vec::new();
    let full_check_every = if n_ids <= 64 { 1 } else { 64 };
    for step in 0..case.steps {
        if let Some((len, at)) = case.group {
            if step == at {
                p.group_by(len);
            }
        }
        let len = p.a.group_len();
        if rng.below(48) == 0 {
            window = rng.below(n_ids);
        }
        let id = if rng.below(4) == 0 {
            rng.below(n_ids)
        } else {
            (window + rng.below(width)) % n_ids
        } as BlockId;
        // Keep the pins from starving every admission: past a slot's worth, release first.
        let kind = if held.len() > case.n_slots {
            12
        } else {
            rng.below(26)
        };
        match kind {
            0 => {
                if let Some(every) = case.batch_every {
                    if rng.below(every) < 22 {
                        if !held.is_empty() {
                            reached.pins_across_batches += 1;
                        }
                        p.apply(Call::BeginBatch);
                    }
                }
            }
            1..=7 => {
                let call = match kind {
                    1..=3 => Call::Touch(id),
                    4..=6 => Call::TouchCold(id),
                    _ => Call::Schedule(id),
                };
                let resident = p.r.slot_of(id).is_some();
                if !resident && infallible_miss_panics(&p.r) {
                    continue;
                }
                if !resident && group_touched(&p.r, id) {
                    reached.admissions_into_touched_group += 1;
                }
                let touched = p.r.groups.as_ref().is_some_and(|g| g.stamped());
                let legacy = p.r.cur_epoch == 0;
                match p.apply(call) {
                    Outcome::Resolved(Resolution::Hit { .. })
                        if !matches!(call, Call::Touch(_)) =>
                    {
                        reached.cold_hits += 1
                    }
                    Outcome::Resolved(Resolution::Miss {
                        evicted: Some(_), ..
                    }) => {
                        reached.evictions_under_group_touch += u64::from(touched);
                        reached.legacy_evictions += u64::from(legacy);
                    }
                    _ => {}
                }
            }
            8 | 9 => {
                let insert = if kind == 8 { Insert::Mru } else { Insert::Cold };
                if p.r.slot_of(id).is_none() && group_touched(&p.r, id) {
                    reached.admissions_into_touched_group += 1;
                }
                let touched = p.r.groups.as_ref().is_some_and(|g| g.stamped());
                match p.apply(Call::ResolveAndPin(id, insert)) {
                    Outcome::Refused => reached.refusals += 1,
                    o => {
                        if let Outcome::Resolved(Resolution::Miss {
                            evicted: Some(_), ..
                        }) = o
                        {
                            reached.evictions_under_group_touch += u64::from(touched);
                        }
                        if rng.below(2) == 0 {
                            p.apply(Call::Unpin(id));
                        } else {
                            held.push(id);
                        }
                    }
                }
            }
            10 | 11 => {
                let call = if kind == 10 {
                    Call::PinIfResident(id)
                } else {
                    Call::Repin(id)
                };
                if let Outcome::Slot(Some(_)) = p.apply(call) {
                    held.push(id);
                }
            }
            12 | 13 => {
                if !held.is_empty() {
                    let id = held.swap_remove(rng.below(held.len()));
                    p.apply(Call::Unpin(id));
                }
            }
            14 => {
                if !held.contains(&id) {
                    p.apply(Call::Evict(id));
                }
            }
            // Defined on an ungrouped pager only (`Pager::demote`). A pinned or batch-touched
            // block is demoted too: it stays protected, which is what is checked.
            25 => {
                if p.r.groups.is_none() {
                    if let Outcome::Slot(Some(_)) = p.apply(Call::Demote(id)) {
                        reached.demotions += 1;
                    }
                }
            }
            15..=18 => {
                if let Some(len) = len {
                    let first = id - id % len;
                    if let Outcome::Grouped(true) = p.apply(Call::TouchGroup(first, len)) {
                        reached.group_touches += 1;
                    }
                }
            }
            22..=24 => {
                // In one batch: a group touch, one member evicted and re-admitted (which ends
                // the touch), then another admission, whose victim walk must still see the
                // batch protection the group touch gave the other members.
                let Some(len) = len else { continue };
                if case.batch_every.is_none() {
                    continue;
                }
                let first = id - id % len;
                let m = first + rng.below(len as usize) as BlockId;
                if m >= case.n_ids || !p.r.group_is_resident(first) || held.contains(&m) {
                    continue;
                }
                p.apply(Call::BeginBatch);
                p.apply(Call::TouchGroup(first, len));
                p.apply(Call::Evict(m));
                reached.admissions_into_touched_group += 1;
                if p.apply(Call::ResolveAndPin(m, Insert::Cold)) == Outcome::Refused {
                    continue;
                }
                let other = rng.below(n_ids) as BlockId;
                if p.r.slot_of(other).is_none() {
                    reached.readmits_after_group_touch += 1;
                    match p.apply(Call::ResolveAndPin(other, Insert::Mru)) {
                        Outcome::Refused => reached.refusals += 1,
                        _ => {
                            p.apply(Call::Unpin(other));
                        }
                    }
                }
                p.apply(Call::Unpin(m));
            }
            _ => {
                // A sweep of one group, member by member (a prefill layer, or a decode layer
                // touching every expert): what makes whole groups resident.
                let Some(len) = len else { continue };
                let first = id - id % len;
                let cold = rng.below(2) == 0;
                if case.batch_every.is_some() {
                    p.apply(Call::BeginBatch);
                }
                for m in first..(first + len).min(case.n_ids) {
                    if p.r.slot_of(m).is_none() && infallible_miss_panics(&p.r) {
                        break;
                    }
                    p.apply(if cold {
                        Call::TouchCold(m)
                    } else {
                        Call::Touch(m)
                    });
                }
            }
        }
        if step % full_check_every == 0 {
            p.check_state();
        }
    }
    p.check_state();
    while let Some(id) = held.pop() {
        p.apply(Call::Unpin(id));
    }
    p.check_state();
}

/// The refactored pager against the old one on long random call sequences over every public
/// mutating call: small and large pools, no groups and groups of power-of-two and other
/// lengths (grouped from the start and part-way through), batches of every width up to wider
/// than the pool (refused admissions), the legacy path that never opens a batch, and pins held
/// across batches. Every outcome and counter is compared after every call, and `slot_of` of
/// every id and `group_is_resident` of every group along the way.
#[test]
fn matches_the_reference_on_random_calls() {
    let mut cases = Vec::new();
    for n_slots in [1, 2, 3, 4, 5, 8, 13] {
        for group in [
            None,
            Some((1, 0)),
            Some((2, 0)),
            Some((3, 0)),
            Some((4, 0)),
            Some((4, 150)),
            Some((5, 300)),
        ] {
            for batch_every in [None, Some(22), Some(200)] {
                cases.push(Case {
                    n_slots,
                    n_ids: 3 * n_slots as u32 + 4,
                    group,
                    batch_every,
                    steps: 800,
                });
            }
        }
    }
    for (n_slots, group) in [
        (64, None),
        (64, Some((16, 0))),
        (64, Some((6, 0))),
        (200, None),
        (200, Some((32, 0))),
        (200, Some((12, 900))),
        (300, Some((128, 0))),
    ] {
        for batch_every in [None, Some(22), Some(400), Some(5000)] {
            cases.push(Case {
                n_slots,
                n_ids: 3 * n_slots as u32,
                group,
                batch_every,
                steps: 5000,
            });
        }
    }
    let mut reached = Reached::default();
    let mut rng = XorShift64::new(0x5107_7a9e);
    for case in cases {
        for _ in 0..3 {
            run(case, rng.next_u64(), &mut reached);
        }
    }
    let Reached {
        group_touches,
        refusals,
        evictions_under_group_touch,
        admissions_into_touched_group,
        pins_across_batches,
        cold_hits,
        legacy_evictions,
        readmits_after_group_touch,
        demotions,
    } = reached;
    for (what, n) in [
        ("group touches", group_touches),
        ("refused admissions", refusals),
        ("evictions under a group touch", evictions_under_group_touch),
        (
            "admissions into a touched group",
            admissions_into_touched_group,
        ),
        ("pins held across a batch", pins_across_batches),
        ("cold-end hits", cold_hits),
        ("evictions without batches", legacy_evictions),
        (
            "admissions after a group touch and a re-admitted member",
            readmits_after_group_touch,
        ),
        ("demotions of a resident block", demotions),
    ] {
        assert!(n >= 1000, "only {n} {what}: the case was barely exercised");
    }
}

/// The access patterns real sessions make (`shapes`), through both pagers: dense sweeps,
/// MoE prefill, routed decode over constrained pools, and a decode loop that touches a wholly
/// resident layer as a group and the others through their routed experts — the `paging.cache`
/// regime where the group touches and the misses meet.
#[test]
fn matches_the_reference_on_session_shapes() {
    let moe = Moe {
        n_layers: 6,
        n_expert: 32,
        top_k: 4,
        zipf_s: 1,
    };
    let n = moe.n_blocks();
    let mut traces = vec![cyclic_sweep(40, 8, 6), cyclic_sweep(40, 32, 6)];
    for slots in [n / 4, n / 2, 3 * n / 4] {
        traces.push(moe.prefill(slots, 2));
        traces.push(moe.decode_routed(slots, 40, 7));
        traces.push(moe.session(slots, 40, 7));
    }
    traces.push(moe.decode_resident_grouped(4));
    for t in &traces {
        let mut p = Pair::new(t.n_slots, n as u32, t.label.clone());
        for &c in &t.calls {
            p.apply(c);
        }
        p.check_state();
    }

    // Decode on a pool that holds some layers whole: a resident layer is touched as a group,
    // the others route.
    let mut group_touches = 0;
    for slots in [n / 3, n / 2, 3 * n / 4] {
        let mut p = Pair::new(slots, n as u32, format!("mixed decode, {slots} slots"));
        let mut calls = Vec::new();
        moe.prefill_chunk(&mut calls);
        for c in calls {
            p.apply(c);
        }
        p.group_by(moe.n_expert);
        let mut router = moe.router(11);
        for _ in 0..60 {
            let mut token = Vec::new();
            moe.decode_token_routed(&mut router, &mut token);
            let mut layer = 0;
            let mut whole = false;
            for c in token {
                if c == Call::BeginBatch {
                    let first = layer * moe.n_expert;
                    layer += 1;
                    p.apply(c);
                    whole = p.a.group_is_resident(first);
                    if whole {
                        p.apply(Call::TouchGroup(first, moe.n_expert));
                        group_touches += 1;
                    }
                } else if !whole {
                    p.apply(c);
                }
            }
            p.check_state();
        }
    }
    assert!(
        group_touches > 100,
        "only {group_touches} whole-layer touches"
    );
}
