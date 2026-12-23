use super::*;
use std::sync::atomic::AtomicUsize;

/// Serves each byte as a function of its FILE offset, so a block read from the wrong place
/// shows up as wrong bytes, and counts what it reads.
#[derive(Default)]
struct FakeIo {
    reads: AtomicUsize,
    bytes: AtomicUsize,
}
impl BlockIo for FakeIo {
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.bytes.fetch_add(desc.nbytes(), Ordering::SeqCst);
        let mut at = 0;
        for e in &desc.extents {
            for i in 0..e.len {
                dst[at + i] = file_byte(e.offset + i as u64);
            }
            at += e.len;
        }
        Ok(())
    }
}
impl FakeIo {
    fn reads(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }
}

/// The byte [`FakeIo`] serves at file offset `at`. A prime modulus, so slices that start at
/// different multiples of a power of two do not look alike.
fn file_byte(at: u64) -> u8 {
    (at % 251) as u8
}

const MIB: usize = 1 << 20;

fn whole(spec: &[(usize, usize)]) -> Vec<Pageable> {
    spec.iter()
        .flat_map(|&(nbytes, count)| {
            std::iter::repeat_n(
                Pageable {
                    nbytes,
                    reads: Reads::Whole,
                },
                count,
            )
        })
        .collect()
}

/// Banks of a split gate/up/down model: layer `i / PER_LAYER` holds bank `i`.
fn banks(count: usize, n_expert: usize, expert_bytes: usize, n_used: usize) -> Vec<Pageable> {
    (0..count)
        .map(|i| Pageable {
            nbytes: n_expert * expert_bytes,
            reads: Reads::Experts {
                n_expert,
                n_used,
                layer: i / PER_LAYER,
            },
        })
        .collect()
}

/// Expert banks per layer in [`banks`]: gate, up and down.
const PER_LAYER: usize = 3;

fn plan_of(plans: &[PoolPlan], slot_bytes: usize, experts: bool) -> Option<PoolPlan> {
    plans
        .iter()
        .copied()
        .find(|p| p.slot_bytes == slot_bytes && p.experts == experts)
}

fn committed(plans: &[PoolPlan]) -> usize {
    plans.iter().map(|p| p.n_slots * p.slot_bytes).sum()
}

#[test]
fn tensors_below_the_floor_get_no_pool() {
    let plans = plan_pools(64 * MIB, &whole(&[(MIN_PAGED_BYTES - 1, 8)]));
    assert!(plans.is_empty(), "sub-floor tensors must not be paged");
}

/// A bank is cut into one block per expert, and its class is the expert's size.
#[test]
fn a_bank_is_planned_as_one_block_per_expert() {
    let plans = plan_pools(1 << 40, &banks(2, 64, 64 << 10, 4));
    assert_eq!(
        plans,
        vec![PoolPlan {
            slot_bytes: 64 << 10,
            n_slots: 128,
            n_blocks: 128,
            experts: true,
        }]
    );
}

/// The budget follows what a pass reads: every whole weight, read in full by every pass, is
/// seated before the expert pool takes anything past its floor — even though the experts hold
/// far more of the file. A split by file share would leave most of the whole weights out.
#[test]
fn whole_weights_are_seated_before_experts() {
    // 8 x 4 MiB whole = 32 MiB, against 4 banks x 64 experts x 1 MiB = 256 MiB of experts.
    let mut w = whole(&[(4 * MIB, 8)]);
    w.extend(banks(4, 64, MIB, 2));
    let floor = PER_LAYER * 64 * MIB;
    let budget = 32 * MIB + floor + 20 * MIB;
    let plans = plan_pools(budget, &w);
    let dense = plan_of(&plans, 4 * MIB, false).expect("whole class");
    let experts = plan_of(&plans, MIB, true).expect("expert class");
    assert_eq!(dense.n_slots, 8, "a whole weight was left to be re-read");
    assert_eq!(experts.n_slots, PER_LAYER * 64 + 20);
    assert_eq!(committed(&plans), budget);
}

/// An expert pool that cannot hold one op's pins is not built — pinning would fail mid-op —
/// and the whole weights still get the budget. Floors are seated before any class is topped
/// up, so the budget here is one byte short of the whole class's one-block floor plus the
/// expert floor.
#[test]
fn an_expert_pool_below_one_ops_pins_stays_mapped() {
    let mut w = whole(&[(4 * MIB, 8)]);
    w.extend(banks(4, 64, MIB, 2));
    let plans = plan_pools(4 * MIB + PER_LAYER * 64 * MIB - 1, &w);
    assert_eq!(plan_of(&plans, MIB, true), None, "{plans:?}");
    assert_eq!(plan_of(&plans, 4 * MIB, false).map(|p| p.n_slots), Some(8));
}

/// A class's floor counts only its own banks per op. A fused gate_up bank and its down bank are
/// different slice sizes, so one op pins `n_expert` blocks from each class, not three banks'
/// worth: a budget of exactly one bank per class seats both. Pricing every class at three banks
/// would drop both to the mapping here.
#[test]
fn a_class_floor_counts_its_own_banks_per_op() {
    let (n_expert, layers) = (16usize, 4usize);
    let (gu, down) = (2 * MIB, MIB);
    let w: Vec<Pageable> = (0..layers)
        .flat_map(|layer| {
            [gu, down].map(|eb| Pageable {
                nbytes: n_expert * eb,
                reads: Reads::Experts {
                    n_expert,
                    n_used: 2,
                    layer,
                },
            })
        })
        .collect();
    let plans = plan_pools(n_expert * (gu + down), &w);
    assert_eq!(plan_of(&plans, gu, true).map(|p| p.n_slots), Some(n_expert));
    assert_eq!(
        plan_of(&plans, down, true).map(|p| p.n_slots),
        Some(n_expert)
    );
    // Two banks of one class in a layer (split gate and up) do need two banks' worth.
    let split = banks(PER_LAYER * layers, n_expert, MIB, 2);
    assert_eq!(plan_pools(2 * n_expert * MIB, &split), vec![]);
    assert_eq!(
        plan_pools(PER_LAYER * n_expert * MIB, &split)[0].n_slots,
        PER_LAYER * n_expert
    );
}

/// A bank that does not split evenly is planned whole, as `register_experts` would decline it.
#[test]
fn an_uneven_bank_is_planned_whole() {
    let w = [Pageable {
        nbytes: 3 * MIB + 1,
        reads: Reads::Experts {
            n_expert: 2,
            n_used: 1,
            layer: 0,
        },
    }];
    let plans = plan_pools(8 * MIB, &w);
    assert_eq!(
        plan_of(&plans, 3 * MIB + 1, false).map(|p| p.n_slots),
        Some(1)
    );
}

/// A class the remaining budget cannot seat once is dropped, not squeezed in — and the classes
/// that matter most are seated first.
#[test]
fn a_class_that_cannot_be_seated_is_dropped() {
    // 8 MiB budget: 4 MiB x 8 blocks (32 MiB total) dominates; 6 MiB x 1 is the minor class.
    let plans = plan_pools(8 * MIB, &whole(&[(4 * MIB, 8), (6 * MIB, 1)]));
    assert!(plans.iter().any(|p| p.slot_bytes == 4 * MIB));
    assert!(committed(&plans) <= 8 * MIB, "plan overspent");
}

/// The plan does not depend on the order the tensors are listed in, or a `HashMap`'s iteration
/// order: residency would otherwise differ run to run for the same model and budget.
#[test]
fn the_plan_is_stable_across_runs_and_orders() {
    let mut w = whole(&[(4 * MIB, 3), (8 * MIB, 3), (2 * MIB, 3)]);
    w.extend(banks(3, 16, MIB, 2));
    let first = plan_pools(100 * MIB, &w);
    for _ in 0..8 {
        assert_eq!(plan_pools(100 * MIB, &w), first);
    }
    w.reverse();
    assert_eq!(plan_pools(100 * MIB, &w), first);
}

#[test]
fn registration_maps_equal_sizes_to_one_pool() {
    let io = Arc::new(FakeIo::default());
    let plans = plan_pools(64 * MIB, &whole(&[(4 * MIB, 4), (8 * MIB, 2)]));
    let w = PagedWeights::new(&plans, io, None).expect("pools");
    let a = w.register(&[(0, 4 * MIB)]).unwrap().expect("paged");
    let b = w.register(&[(99, 4 * MIB)]).unwrap().expect("paged");
    let c = w.register(&[(0, 8 * MIB)]).unwrap().expect("paged");
    assert_eq!(a.pool, b.pool);
    assert_ne!(a.block, b.block, "each weight needs its own block id");
    assert_ne!(a.pool, c.pool);
    // A size with no pool is declined rather than mis-filed into a neighbouring class.
    assert_eq!(w.register(&[(0, 3 * MIB)]).unwrap(), None);
    // And a whole weight never lands in an expert pool, or a bank in a whole one.
    assert_eq!(w.register_experts(&[(0, 8 * MIB)], 2).unwrap(), None);
}

#[test]
fn pin_reads_once_then_hits() {
    let io = Arc::new(FakeIo::default());
    let plans = plan_pools(64 * MIB, &whole(&[(MIB, 4)]));
    let w = PagedWeights::new(&plans, io.clone(), None).expect("pools");
    let id = w.register(&[(0, MIB)]).unwrap().expect("paged");
    assert_eq!(w.pin(id).unwrap()[..8], [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(io.reads(), 1);
    assert!(w.try_pin(id).is_some());
    assert_eq!(io.reads(), 1, "a hit must not re-read");
}

/// Pinning one expert reads that expert's bytes and nothing else: one read of one slice, from
/// the right place in the file, even when the slice straddles two of the bank's file ranges.
#[test]
fn pinning_an_expert_reads_only_that_expert() {
    let (n_expert, eb) = (8usize, 256usize << 10);
    let io = Arc::new(FakeIo::default());
    let plans = plan_pools(1 << 30, &banks(1, n_expert, eb, 2));
    let w = PagedWeights::new(&plans, io.clone(), None).expect("pools");
    // Two file ranges, split mid-way through expert 2.
    let (base, cut) = (7_000u64, 2 * eb + eb / 3);
    let bank = w
        .register_experts(
            &[
                (base, cut),
                (base + cut as u64 + 1_000, n_expert * eb - cut),
            ],
            n_expert,
        )
        .unwrap()
        .expect("an expert pool");
    let want = |e: usize| -> Vec<u8> {
        (e * eb..(e + 1) * eb)
            .map(|i| {
                let gap = if i >= cut { 1_000 } else { 0 };
                file_byte(base + (i + gap) as u64)
            })
            .collect()
    };
    for e in [5usize, 2] {
        let before = io.bytes.load(Ordering::SeqCst);
        let pin = w.pin_expert(bank, e, Insert::Mru).unwrap();
        assert_eq!(pin.len(), eb);
        assert!(pin[..] == want(e)[..], "expert {e} is not its own slice");
        assert_eq!(
            io.bytes.load(Ordering::SeqCst) - before,
            eb,
            "read past expert {e}"
        );
    }
    assert_eq!(io.reads(), 2, "one read per pinned expert");
    drop(w.pin_expert(bank, 5, Insert::Mru).unwrap());
    assert_eq!(io.reads(), 2, "a resident expert must not be re-read");
    assert!(w.pin_expert(bank, n_expert, Insert::Mru).is_err());
}

/// Experts evict by recency: the expert used most recently survives, the least recent goes.
/// A cold-end insert would keep the first ones loaded and churn the newest instead.
#[test]
fn experts_evict_the_least_recently_used() {
    let (n_expert, eb) = (16usize, MIB);
    let io = Arc::new(FakeIo::default());
    // Exactly the floor, so the pool is PER_LAYER * n_expert slots of a 4-bank model.
    let plans = plan_pools(PER_LAYER * n_expert * eb, &banks(4, n_expert, eb, 2));
    assert_eq!(plans[0].n_slots, PER_LAYER * n_expert);
    let w = PagedWeights::new(&plans, io.clone(), None).expect("pools");
    let b: Vec<PagedExperts> = (0..4)
        .map(|i| {
            w.register_experts(&[((i * n_expert * eb) as u64, n_expert * eb)], n_expert)
                .unwrap()
                .expect("bank")
        })
        .collect();
    // Fill every slot: banks 0-2 entirely.
    for bank in &b[..3] {
        for e in 0..n_expert {
            drop(w.pin_expert(*bank, e, Insert::Mru).unwrap());
        }
    }
    // Touch bank 0 expert 0 again, so it is the most recent; bank 0 expert 1 is now the least.
    drop(w.pin_expert(b[0], 0, Insert::Mru).unwrap());
    let reads = io.reads();
    drop(w.pin_expert(b[3], 0, Insert::Mru).unwrap()); // a miss: evicts one block
    assert_eq!(io.reads(), reads + 1);
    drop(w.pin_expert(b[0], 0, Insert::Mru).unwrap());
    assert_eq!(
        io.reads(),
        reads + 1,
        "the most recently used expert was evicted"
    );
    drop(w.pin_expert(b[0], 1, Insert::Mru).unwrap());
    assert_eq!(
        io.reads(),
        reads + 2,
        "the least recently used expert survived"
    );
}

/// Expert traffic cannot evict a whole weight: they live in separate pools, so a whole weight
/// pinned once stays resident however many experts stream past it.
#[test]
fn experts_never_evict_whole_weights() {
    let (n_expert, eb) = (16usize, MIB);
    let mut spec = whole(&[(eb, 2)]);
    spec.extend(banks(8, n_expert, eb, 2));
    let io = Arc::new(FakeIo::default());
    let plans = plan_pools(2 * eb + PER_LAYER * n_expert * eb, &spec);
    let w = PagedWeights::new(&plans, io.clone(), None).expect("pools");
    let dense: Vec<PagedId> = (0..2)
        .map(|i| w.register(&[(i * eb as u64, eb)]).unwrap().expect("whole"))
        .collect();
    let b: Vec<PagedExperts> = (0..8)
        .map(|i| {
            w.register_experts(
                &[(((2 + i * n_expert) * eb) as u64, n_expert * eb)],
                n_expert,
            )
            .unwrap()
            .expect("bank")
        })
        .collect();
    for &d in &dense {
        drop(w.pin(d).unwrap());
    }
    for bank in &b {
        for e in 0..n_expert {
            drop(w.pin_expert(*bank, e, Insert::Mru).unwrap());
        }
    }
    for &d in &dense {
        assert!(
            w.try_pin(d).is_some(),
            "expert traffic evicted a whole weight"
        );
    }
}

/// **The kept share comes from the pool the planner built.** With V4-Flash's expert banks
/// (43 layers of three, 256 experts of 2 752 512 bytes) planned for the 1904 expert slots its
/// 12 GB arena got, every layer keeps the full share and the kept sets of all layers fit beside
/// one op's pins; at the floor (one layer's experts) nothing is kept; in between, the share
/// shrinks so the kept sets still fit.
#[test]
fn the_done_keep_share_fits_the_planned_pool() {
    let (n_expert, eb, layers) = (256usize, 2_752_512usize, 43usize);
    let banks: Vec<Pageable> = (0..3 * layers)
        .map(|i| Pageable {
            nbytes: n_expert * eb,
            reads: Reads::Experts {
                n_expert,
                n_used: 6,
                layer: i / PER_LAYER,
            },
        })
        .collect();
    let floor = PER_LAYER * n_expert;
    for (slots, want) in [
        (1904usize, DONE_KEEP_EXPERTS),
        (floor, 0),
        (floor + 3 * 129, 3),
    ] {
        let plans = plan_pools(slots * eb, &banks);
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].n_slots, slots);
        let w = PagedWeights::new(&plans, Arc::new(FakeIo::default()), None).unwrap();
        let bank = (0..3 * layers)
            .map(|i| {
                w.register_experts(&[((i * n_expert * eb) as u64, n_expert * eb)], n_expert)
                    .unwrap()
                    .expect("bank")
            })
            .collect::<Vec<_>>()
            .pop()
            .expect("banks");
        let share = w.done_keep_share(bank, PER_LAYER);
        assert_eq!(share, want, "at {slots} slots");
        assert!(share * 3 * layers + floor <= slots, "at {slots} slots");
    }
}

/// The last row's experts first, then the most-routed, up to the share, without repeats; ties
/// by expert id.
#[test]
fn done_keep_takes_the_last_row_then_the_most_routed() {
    let by_count = [
        (0, 1),
        (3, 9),
        (5, 2),
        (7, 9),
        (9, 4),
        (11, 1),
        (12, 3),
        (13, 5),
    ];
    assert_eq!(
        done_keep(&[5, 0], &by_count, 8),
        vec![5, 0, 3, 7, 13, 9, 12, 11]
    );
    assert_eq!(done_keep(&[5, 0], &by_count, 3), vec![5, 0, 3]);
    assert_eq!(done_keep(&[5, 0], &by_count, 0), Vec::<usize>::new());
    assert_eq!(done_keep(&[], &[(4, 1)], 8), vec![4]);
}

#[test]
fn sub_extents_cut_across_ranges() {
    let all = extents(&[(100, 10), (1_000, 10), (5_000, 10)]);
    assert_eq!(
        sub_extents(&all, 8, 14),
        extents(&[(108, 2), (1_000, 10), (5_000, 2)])
    );
    assert_eq!(sub_extents(&all, 10, 10), extents(&[(1_000, 10)]));
    assert_eq!(sub_extents(&all, 25, 5), extents(&[(5_005, 5)]));
}
