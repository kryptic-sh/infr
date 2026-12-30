use super::*;
use crate::blockio::BlockExtent;
use std::sync::atomic::AtomicUsize;

/// `plan_slots` returns one entry per input class, POSITIONALLY. Both callers index the result
/// against their own class list — the Vulkan session pairs entry `i` with VRAM pool `i` — so a
/// result that were sorted, filtered or compacted would attach each pool to another pool's host
/// arena: the wrong slot stride, the wrong block set, and no error anywhere.
#[test]
fn plan_slots_answers_in_the_order_it_was_asked() {
    // Deliberately not in seating order: the middle class dominates the bytes.
    let classes = [(1 << 20, 2), (8 << 20, 16), (4 << 20, 1)];
    let slots = plan_slots(256 << 20, &classes);
    assert_eq!(slots.len(), classes.len());
    for (i, (&n, &(slot_bytes, n_blocks))) in slots.iter().zip(&classes).enumerate() {
        assert!(
            n <= n_blocks,
            "class {i} got {n} slots for {n_blocks} blocks of {slot_bytes}B"
        );
    }
    // The dominant class is the one that got the slots, and it is still at index 1.
    assert!(
        slots[1] > slots[0] && slots[1] > slots[2],
        "the dominant class did not get the largest share: {slots:?}"
    );
}

/// Seating is decided by each class's total bytes, not by where the caller happened to list it:
/// permuting the input permutes the answer and changes nothing else. Without this, the split a
/// model gets would depend on tensor enumeration order.
#[test]
fn plan_slots_is_independent_of_the_input_order() {
    let classes = [(1 << 20, 3), (8 << 20, 9), (2 << 20, 5)];
    let base = plan_slots(48 << 20, &classes);
    let permuted: Vec<(usize, usize)> = vec![classes[2], classes[0], classes[1]];
    let got = plan_slots(48 << 20, &permuted);
    assert_eq!(
        got,
        vec![base[2], base[0], base[1]],
        "a reordered input changed the split: {base:?} vs {got:?}"
    );
}

/// A budget that cannot seat one block of any class buys nothing — the caller keeps the path it
/// had, rather than being handed a pool it cannot use.
#[test]
fn plan_slots_seats_nothing_it_cannot_afford() {
    assert_eq!(plan_slots(1 << 10, &[(1 << 20, 4)]), vec![0]);
    assert_eq!(plan_slots(0, &[(1 << 20, 4)]), vec![0]);
    assert!(plan_slots(1 << 30, &[]).is_empty());
}

/// A `BlockIo` with no file behind it: block `id` is `nbytes` copies of `id as u8`, so a slot
/// filled from the wrong descriptor, or read at the wrong offset, is a value mismatch.
struct FakeIo {
    reads: AtomicUsize,
    fail_on: Option<BlockId>,
    delay: Option<std::time::Duration>,
}

impl FakeIo {
    fn new() -> Self {
        Self {
            reads: AtomicUsize::new(0),
            fail_on: None,
            delay: None,
        }
    }
}

impl BlockIo for FakeIo {
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        if let Some(d) = self.delay {
            std::thread::sleep(d);
        }
        if self.fail_on == Some(desc.id) {
            return Err(Error::backend(format!("injected failure on {}", desc.id)));
        }
        let n = desc.nbytes();
        dst[..n].fill(desc.id as u8);
        Ok(())
    }
}

fn desc(id: BlockId, len: usize) -> BlockDesc {
    BlockDesc {
        id,
        extents: vec![BlockExtent {
            offset: id as u64 * len as u64,
            len,
        }],
    }
}

fn pager_with(n_slots: usize, len: usize, io: Arc<FakeIo>, ids: &[BlockId]) -> HostPager {
    let p = HostPager::new(n_slots, len, io).expect("host pager");
    for &id in ids {
        p.register(desc(id, len)).expect("register");
    }
    p
}

/// The property every other test rests on: a pin's bytes are the block's OWN bytes, before and
/// after the slot has been recycled for something else.
#[test]
fn a_pin_reads_the_blocks_own_bytes_across_eviction() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(2, 64, io.clone(), &[1, 2, 3]);
    for id in [1u32, 2, 3, 1, 2, 3] {
        let pin = p.pin(id, Insert::Mru).expect("pin");
        assert_eq!(
            &pin[..],
            &vec![id as u8; 64][..],
            "block {id} read wrong bytes"
        );
    }
    // 2 slots, 3 blocks, cyclic: every access after the first pass is a miss, and each one
    // must have re-read rather than served the evicted block's stale slot.
    assert!(io.reads.load(Ordering::SeqCst) >= 6);
}

/// A hit must not touch the tier below at all — the entire point of the tier.
#[test]
fn a_hit_does_not_read() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(4, 32, io.clone(), &[7]);
    drop(p.pin(7, Insert::Mru).expect("pin"));
    assert_eq!(io.reads.load(Ordering::SeqCst), 1);
    drop(p.pin(7, Insert::Mru).expect("pin"));
    drop(p.pin(7, Insert::Mru).expect("pin"));
    assert_eq!(
        io.reads.load(Ordering::SeqCst),
        1,
        "a hit re-read the block"
    );
    let s = p.stats();
    assert_eq!((s.pager.hits, s.pager.misses), (2, 1));
    assert_eq!((s.reads, s.bytes_read), (1, 32));
}

/// A held pin survives a sweep that would otherwise evict it, and still reads its own bytes
/// afterwards — the guarantee a CPU kernel holding a weight for a whole op depends on.
#[test]
fn a_held_pin_survives_a_sweep_over_the_whole_cache() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(3, 16, io, &[1, 2, 3, 4, 5, 6]);
    let held = p.pin(1, Insert::Cold).expect("pin");
    for id in [2u32, 3, 4, 5, 6] {
        drop(p.pin(id, Insert::Cold).expect("pin"));
    }
    assert_eq!(&held[..], &[1u8; 16][..], "the pinned slot was overwritten");
}

/// Exhaustion is an error naming the knob, not an eviction of someone's live bytes.
#[test]
fn all_slots_pinned_is_a_named_error() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(2, 16, io, &[1, 2, 3]);
    let _a = p.pin(1, Insert::Mru).expect("pin");
    let _b = p.pin(2, Insert::Mru).expect("pin");
    let err = p.pin(3, Insert::Mru).expect_err("must refuse");
    assert!(err.to_string().contains("paging.dram"), "unexpected: {err}");
    // Releasing one pin makes the same call succeed.
    drop(_a);
    assert_eq!(&p.pin(3, Insert::Mru).expect("pin")[..], &[3u8; 16][..]);
}

/// A failed read must propagate AND leave nothing behind: the next attempt re-reads instead of
/// serving the half-written slot, and the pin taken for the fill is released.
#[test]
fn a_failed_read_leaves_no_resident_block() {
    let io = Arc::new(FakeIo {
        reads: AtomicUsize::new(0),
        fail_on: Some(2),
        delay: None,
    });
    let p = pager_with(2, 16, io.clone(), &[1, 2]);
    let err = p.pin(2, Insert::Mru).expect_err("injected failure");
    assert!(err.to_string().contains("injected failure"));
    assert_eq!(p.stats().pager.hits, 0);
    // The slot is free again: a different block can take it, and retrying block 2 re-reads.
    assert_eq!(&p.pin(1, Insert::Mru).expect("pin")[..], &[1u8; 16][..]);
    let before = io.reads.load(Ordering::SeqCst);
    assert!(p.pin(2, Insert::Mru).is_err());
    assert_eq!(
        io.reads.load(Ordering::SeqCst),
        before + 1,
        "a failed block must be re-read, not served from its slot"
    );
}

/// A hit pinned with `Insert::Mru` must promote the block, so the eviction victim is
/// the least RECENTLY used block, not the earliest admitted one.
#[test]
fn an_mru_hit_protects_the_block_from_the_next_eviction() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(2, 16, io, &[1, 2, 3]);
    drop(p.pin(1, Insert::Mru).expect("pin"));
    drop(p.pin(2, Insert::Mru).expect("pin"));
    drop(p.pin(1, Insert::Mru).expect("pin")); // hit: 1 is now the most recent
    drop(p.pin(3, Insert::Mru).expect("pin")); // evicts the least recent
    assert!(p.try_pin(1).is_some(), "the block just hit was evicted");
    assert!(
        p.try_pin(2).is_none(),
        "the least recently used block survived"
    );
}

/// A read of a block the pager read before, and evicted since, counts as a re-read; a first
/// read and a hit do not.
#[test]
fn a_block_read_again_after_eviction_is_a_reread() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(1, 16, io, &[1, 2]);
    drop(p.pin(1, Insert::Mru).expect("pin"));
    drop(p.pin(1, Insert::Mru).expect("pin")); // a hit
    drop(p.pin(2, Insert::Mru).expect("pin")); // evicts 1
    assert_eq!((p.stats().reads, p.stats().rereads), (2, 0));
    drop(p.pin(1, Insert::Mru).expect("pin"));
    let s = p.stats();
    assert_eq!((s.reads, s.rereads), (3, 1));
    assert!(s.reread_ns <= s.read_ns);
}

/// A demoted block is the next victim however recently it was used, and still a hit until
/// something needs its slot; a demoted block that is pinned stays put.
#[test]
fn a_demoted_block_is_evicted_first_and_kept_until_then() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(3, 16, io, &[1, 2, 3, 4, 5]);
    for id in [1u32, 2, 3] {
        drop(p.pin(id, Insert::Mru).expect("pin"));
    }
    p.demote(3); // the most recent, now the coldest
    assert!(p.try_pin(3).is_some(), "a demotion evicted the block");
    drop(p.pin(4, Insert::Mru).expect("pin"));
    assert!(
        p.try_pin(3).is_none(),
        "the demoted block was not the victim"
    );
    assert!(p.try_pin(1).is_some() && p.try_pin(2).is_some());
    // Pinned while demoted: the next eviction passes over it to the least recent other.
    let held = p.pin(4, Insert::Mru).expect("pin");
    p.demote(4);
    drop(p.pin(5, Insert::Mru).expect("pin"));
    assert!(p.try_pin(4).is_some(), "a pinned block was evicted");
    assert!(
        p.try_pin(1).is_none(),
        "the least recent unpinned block survived"
    );
    drop(held);
    p.demote(99); // never registered: nothing to do
}

/// Across several hits, eviction follows LAST use, not admission: each eviction takes
/// the block whose most recent pin is oldest.
#[test]
fn eviction_follows_the_order_of_last_use() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(3, 16, io, &[1, 2, 3, 4, 5, 6]);
    for id in [1u32, 2, 3, 1, 3] {
        drop(p.pin(id, Insert::Mru).expect("pin"));
    }
    // Last use, oldest first: 2, 1, 3. Each new block must evict exactly the next of those.
    for (new, victim, kept) in [(4u32, 2u32, [1u32, 3]), (5, 1, [3, 4]), (6, 3, [4, 5])] {
        drop(p.pin(new, Insert::Mru).expect("pin"));
        assert!(
            p.try_pin(victim).is_none(),
            "pinning {new} should have evicted {victim}"
        );
        for id in kept {
            assert!(
                p.try_pin(id).is_some(),
                "pinning {new} evicted {id} out of order"
            );
        }
    }
}

/// A block read that panics once each time it is armed, and otherwise reads like [`FakeIo`].
struct PanicOnceIo {
    armed: std::sync::atomic::AtomicBool,
}

impl BlockIo for PanicOnceIo {
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
        if self.armed.swap(false, Ordering::SeqCst) {
            panic!("injected panic reading block {}", desc.id);
        }
        dst[..desc.nbytes()].fill(desc.id as u8);
        Ok(())
    }
}

/// A panic out of a block read must release the slot exactly as an `Err` does. Left
/// `Loading`, the block would park every later `pin` or `fill` of it on the condvar forever,
/// so the retry runs on its own thread and a timeout is the failure.
#[test]
fn a_panicking_read_strands_nothing() {
    let retry = |p: Arc<HostPager>, use_fill: bool| {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut dst = [0u8; 16];
            if use_fill {
                p.fill(1, &mut dst).expect("fill");
            } else {
                dst.copy_from_slice(&p.pin(1, Insert::Mru).expect("pin"));
            }
            tx.send(dst).unwrap();
        });
        rx.recv_timeout(std::time::Duration::from_secs(10))
            .expect("the block was stranded by the panicking read")
    };

    for use_fill in [false, true] {
        let io = Arc::new(PanicOnceIo {
            armed: std::sync::atomic::AtomicBool::new(false),
        });
        let p = Arc::new(HostPager::new(2, 16, io.clone()).expect("host pager"));
        p.register(desc(1, 16)).expect("register");
        if use_fill {
            // `fill` claims a slot only from a block's second miss on; the first streams.
            assert_eq!(p.fill(1, &mut [0u8; 16]).unwrap(), Fill::Streamed);
        }
        io.armed.store(true, Ordering::SeqCst);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut dst = [0u8; 16];
            if use_fill {
                p.fill(1, &mut dst).map(|_| ())
            } else {
                p.pin(1, Insert::Mru).map(|_| ())
            }
        }));
        assert!(caught.is_err(), "the injected read did not panic");
        assert_eq!(retry(Arc::clone(&p), use_fill), [1u8; 16]);
    }
}

/// `try_pin` never reads and never admits.
#[test]
fn try_pin_is_hit_only() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(2, 16, io.clone(), &[1]);
    assert!(p.try_pin(1).is_none());
    assert_eq!(io.reads.load(Ordering::SeqCst), 0, "try_pin read the block");
    drop(p.pin(1, Insert::Mru).expect("pin"));
    assert_eq!(&p.try_pin(1).expect("now resident")[..], &[1u8; 16][..]);
}

/// Concurrent readers of the SAME block: exactly one fill happens, the other threads wait for
/// it rather than reading a half-written slot, and every one of them sees complete bytes.
#[test]
fn concurrent_pins_of_one_block_fill_once() {
    let io = Arc::new(FakeIo {
        reads: AtomicUsize::new(0),
        fail_on: None,
        delay: Some(std::time::Duration::from_millis(20)),
    });
    let p = Arc::new(pager_with(4, 4096, io.clone(), &[5]));
    std::thread::scope(|s| {
        for _ in 0..8 {
            let p = Arc::clone(&p);
            s.spawn(move || {
                let pin = p.pin(5, Insert::Mru).expect("pin");
                assert_eq!(&pin[..], &vec![5u8; 4096][..], "torn or unfilled slot");
            });
        }
    });
    assert_eq!(
        io.reads.load(Ordering::SeqCst),
        1,
        "the block was filled more than once"
    );
}

/// Concurrent readers of DIFFERENT blocks must not serialize behind one another's I/O and must
/// each get their own bytes — the case the per-slot pointer access exists for.
#[test]
fn concurrent_pins_of_distinct_blocks_are_independent() {
    let io = Arc::new(FakeIo {
        reads: AtomicUsize::new(0),
        fail_on: None,
        delay: Some(std::time::Duration::from_millis(5)),
    });
    let ids: Vec<BlockId> = (0..8).collect();
    let p = Arc::new(pager_with(8, 512, io, &ids));
    std::thread::scope(|s| {
        for id in ids {
            let p = Arc::clone(&p);
            s.spawn(move || {
                for _ in 0..4 {
                    let pin = p.pin(id, Insert::Mru).expect("pin");
                    assert_eq!(
                        &pin[..],
                        &vec![id as u8; 512][..],
                        "block {id} got other bytes"
                    );
                }
            });
        }
    });
}

/// `try_pin` must not move the counters. The CPU read path calls it once per op on top of the
/// pin the op's pre-step already took, so counting it would add exactly one hit per access:
/// a cache thrashing at 0% would report ~50%, and a perfect one 100% — the number stops
/// distinguishing the two cases it exists to distinguish.
#[test]
fn try_pin_does_not_move_the_counters() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(2, 32, io, &[1]);
    drop(p.pin(1, Insert::Mru).expect("pin")); // 1 miss
    let before = p.stats().pager;
    for _ in 0..10 {
        drop(p.try_pin(1).expect("resident"));
    }
    assert!(p.try_pin(999).is_none());
    let after = p.stats().pager;
    assert_eq!(
        (after.hits, after.misses),
        (before.hits, before.misses),
        "re-borrowing a pinned block is not a residency decision"
    );
}

/// `fill`'s three outcomes, each forced and each identified — and the bytes are the block's own
/// in all three, which is what a caller staging them into a GPU ring depends on.
///
/// Admission needs a SECOND miss, so the first pass over a block set streams entirely and the
/// arena fills on the second.
#[test]
fn fill_admits_on_the_second_miss_then_streams_when_full() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(2, 16, io.clone(), &[1, 2, 3]);
    let mut dst = [0u8; 16];

    // First sight of each block: streamed, arena untouched.
    for id in [1u32, 2, 3] {
        assert_eq!(p.fill(id, &mut dst).unwrap(), Fill::Streamed);
        assert_eq!(&dst, &[id as u8; 16]);
    }
    assert_eq!(p.stats().pager.misses, 0, "nothing may be admitted yet");

    // Second sight: admitted until the two slots are gone, then streamed again.
    assert_eq!(p.fill(1, &mut dst).unwrap(), Fill::Admitted);
    assert_eq!(dst, [1u8; 16]);
    assert_eq!(p.fill(2, &mut dst).unwrap(), Fill::Admitted);
    assert_eq!(dst, [2u8; 16]);
    // Arena full: block 3 must NOT evict either resident block, and must still deliver.
    assert_eq!(p.fill(3, &mut dst).unwrap(), Fill::Streamed);
    assert_eq!(dst, [3u8; 16]);
    // Re-asking for a resident block is a hit that reads nothing.
    let before = io.reads.load(Ordering::SeqCst);
    assert_eq!(p.fill(1, &mut dst).unwrap(), Fill::Hit);
    assert_eq!(dst, [1u8; 16]);
    assert_eq!(
        io.reads.load(Ordering::SeqCst),
        before,
        "a hit read the file"
    );

    let s = p.stats();
    assert_eq!(s.pager.evictions, 0, "a full arena must stream, not evict");
    assert_eq!((s.reads, s.streamed), (6, 4));
    assert_eq!(s.bytes_read, 96);
}

/// The doorkeeper's whole purpose: a block the tier ABOVE keeps resident calls down exactly
/// once, and must never take an arena slot — otherwise the arena fills with blocks that can
/// never be hit again. Measured on Qwen3-14B before this rule: 4 of 9 slots per pool dead.
///
/// Modelled here as a tier above that keeps block 1 after its first miss (so 1 is never filled
/// again) while blocks 2 and 3 keep coming back.
#[test]
fn a_block_the_tier_above_keeps_never_takes_a_slot() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(2, 16, io, &[1, 2, 3]);
    let mut dst = [0u8; 16];

    // Pass 1: everything misses down to here.
    for id in [1u32, 2, 3] {
        assert_eq!(p.fill(id, &mut dst).unwrap(), Fill::Streamed);
    }
    // Passes 2 and 3: block 1 is resident above and never calls down again.
    for _ in 0..2 {
        for id in [2u32, 3] {
            p.fill(id, &mut dst).unwrap();
            assert_eq!(&dst, &[id as u8; 16]);
        }
    }
    // Both slots went to the blocks that kept coming back, not to block 1.
    assert_eq!(p.fill(2, &mut dst).unwrap(), Fill::Hit);
    assert_eq!(p.fill(3, &mut dst).unwrap(), Fill::Hit);
}

/// Streaming past a full arena must not disturb what the arena holds — that is the whole point
/// of not evicting, and a slot quietly overwritten by a streamed block would be silent garbage.
#[test]
fn a_streamed_block_leaves_the_resident_set_alone() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(2, 16, io, &[1, 2, 3, 4, 5]);
    let mut dst = [0u8; 16];
    // Two passes: the first only arms the doorkeeper, the second seats 1 and 2.
    for id in [1u32, 2, 1, 2] {
        p.fill(id, &mut dst).unwrap();
    }
    for id in [3u32, 4, 5, 3, 4, 5] {
        assert_eq!(p.fill(id, &mut dst).unwrap(), Fill::Streamed);
        assert_eq!(
            &dst, &[id as u8; 16],
            "streamed block {id} read wrong bytes"
        );
    }
    for id in [1u32, 2] {
        assert_eq!(p.fill(id, &mut dst).unwrap(), Fill::Hit);
        assert_eq!(&dst, &[id as u8; 16], "resident block {id} was disturbed");
    }
}

/// The unified-memory shape: an arena-less tier delivers every block's own bytes, caches
/// nothing, and commits no host memory. Repeated asks must re-read rather than start hitting,
/// because there is nowhere for a hit to come from.
#[test]
fn a_stream_only_tier_reads_through_and_caches_nothing() {
    let io = Arc::new(FakeIo::new());
    let p = HostPager::stream_only(16, io.clone()).expect("stream-only");
    for id in [1u32, 2, 3] {
        p.register(BlockDesc {
            id,
            extents: vec![BlockExtent {
                offset: id as u64 * 16,
                len: 16,
            }],
        })
        .expect("register");
    }
    assert!(!p.caches(), "a stream-only tier must not claim to cache");
    assert_eq!(p.arena_bytes(), 0, "it must commit no host memory");
    assert_eq!(p.n_slots(), 0);

    let mut dst = [0u8; 16];
    // Two full passes: every ask is a fresh read, and every ask gets the right bytes.
    for _ in 0..2 {
        for id in [1u32, 2, 3] {
            assert_eq!(p.fill(id, &mut dst).unwrap(), Fill::Streamed);
            assert_eq!(&dst, &[id as u8; 16], "block {id} read wrong bytes");
        }
    }
    let s = p.stats();
    assert_eq!(s.reads, 6, "every ask must reach the file");
    assert_eq!(s.streamed, 6, "and every read must be a streamed one");
    assert_eq!(s.pager.hits, 0, "nothing can hit with no arena");
    assert_eq!(s.pager.evictions, 0);
}

/// `pin` hands out a borrow of arena bytes, so it must be REFUSED rather than return an empty
/// view of an arena that does not exist — that would decode as silent garbage.
#[test]
fn a_stream_only_tier_refuses_to_pin() {
    let io = Arc::new(FakeIo::new());
    let p = HostPager::stream_only(16, io).expect("stream-only");
    p.register(BlockDesc {
        id: 1,
        extents: vec![BlockExtent { offset: 0, len: 16 }],
    })
    .expect("register");
    let err = p.pin(1, Insert::Cold).expect_err("pin must be refused");
    assert!(
        err.to_string().contains("stream-only"),
        "unexpected error: {err}"
    );
    assert!(p.try_pin(1).is_none(), "try_pin must find nothing resident");
}

/// A failed read leaves nothing resident on the admit path, exactly as `pin` does.
#[test]
fn a_failed_fill_leaves_no_resident_block() {
    let io = Arc::new(FakeIo {
        reads: AtomicUsize::new(0),
        fail_on: Some(2),
        delay: None,
    });
    let p = pager_with(2, 16, io, &[1, 2]);
    let mut dst = [0u8; 16];
    // The doorkeeper is armed BEFORE the read is attempted, so the first call streams and
    // fails while still marking block 2 seen; the second is the one that admits — and it is
    // that admitted-then-failed fill whose cleanup this test is about.
    assert!(p.fill(2, &mut dst).is_err());
    assert!(p.fill(2, &mut dst).is_err());
    assert_eq!(p.stats().pager.hits, 0);
    // The slot is free again, so block 1 admits — once its own doorkeeper miss is spent.
    assert_eq!(p.fill(1, &mut dst).unwrap(), Fill::Streamed);
    assert_eq!(p.fill(1, &mut dst).unwrap(), Fill::Admitted);
}

/// Reads like [`FakeIo`], except that a read of `gated` while the gate is shut reports itself
/// and then waits for the gate to open — so a test can act while that read is in progress.
struct GateIo {
    gated: BlockId,
    /// `(shut, a gated read has started)`.
    state: Mutex<(bool, bool)>,
    changed: Condvar,
}

impl GateIo {
    fn new(gated: BlockId) -> Self {
        Self {
            gated,
            state: Mutex::new((false, false)),
            changed: Condvar::new(),
        }
    }

    fn shut(&self) {
        *self.state.lock().unwrap() = (true, false);
    }

    fn open(&self) {
        self.state.lock().unwrap().0 = false;
        self.changed.notify_all();
    }

    /// Wait until a gated read has started; `false` if none did within the timeout.
    fn wait_started(&self) -> bool {
        let s = self.state.lock().unwrap();
        let (s, _) = self
            .changed
            .wait_timeout_while(s, std::time::Duration::from_secs(10), |s| !s.1)
            .unwrap();
        s.1
    }
}

impl BlockIo for GateIo {
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
        if desc.id == self.gated {
            let mut s = self.state.lock().unwrap();
            if s.0 {
                s.1 = true;
                self.changed.notify_all();
                while s.0 {
                    s = self.changed.wait(s).unwrap();
                }
            }
        }
        dst[..desc.nbytes()].fill(desc.id as u8);
        Ok(())
    }
}

/// `read` — the way a background reader beside pinning callers gets bytes — never pins and
/// never admits, so it runs safely on the smallest arena: while it reads a block, a `pin` of
/// another block still gets the only slot. (`fill` there would admit the block on its second
/// miss and hold the slot pinned across the read, and that `pin` would fail with every slot
/// pinned.) A hit is copied out, moves no counter and leaves no pin behind.
#[test]
fn read_never_takes_a_slot_or_a_pin() {
    let io = Arc::new(GateIo::new(2));
    let p = Arc::new(HostPager::new(1, 16, io.clone()).expect("host pager"));
    for id in [1, 2, 3] {
        p.register(desc(id, 16)).expect("register");
    }
    let mut dst = [0u8; 16];
    assert_eq!(p.read(2, &mut dst).unwrap(), Fill::Streamed);
    assert_eq!(dst, [2u8; 16]);

    // The block's second miss, held mid-read.
    io.shut();
    let reader = {
        let p = Arc::clone(&p);
        std::thread::spawn(move || {
            let mut dst = [0u8; 16];
            p.read(2, &mut dst)
                .map(|f| (f, dst))
                .map_err(|e| e.to_string())
        })
    };
    assert!(io.wait_started(), "the gated read never started");
    let pin = p.pin(1, Insert::Mru);
    io.open();
    let pin = pin.expect("a read in progress kept the only slot from a pin");
    assert_eq!(&pin[..], &[1u8; 16]);
    drop(pin);
    let (fill, bytes) = reader.join().unwrap().expect("read");
    assert_eq!((fill, bytes), (Fill::Streamed, [2u8; 16]));
    assert!(p.try_pin(2).is_none(), "read admitted the block");

    // A hit on block 1: its bytes, nothing counted, no pin left — block 3 can still evict it.
    let before = p.stats();
    assert_eq!(p.read(1, &mut dst).unwrap(), Fill::Hit);
    assert_eq!(dst, [1u8; 16]);
    let after = p.stats();
    assert_eq!(
        (after.pager.hits, after.pager.misses, after.reads),
        (before.pager.hits, before.pager.misses, before.reads),
        "a hit copy moved the counters"
    );
    assert_eq!(&p.pin(3, Insert::Mru).expect("pin")[..], &[3u8; 16][..]);
}

#[test]
fn an_unregistered_block_is_rejected() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(2, 16, io, &[1]);
    let err = p.pin(42, Insert::Mru).expect_err("must reject");
    assert!(err.to_string().contains("never registered"), "{err}");
}

#[test]
fn a_block_larger_than_the_slot_is_rejected_at_registration() {
    let io = Arc::new(FakeIo::new());
    let p = HostPager::new(2, 16, io).expect("host pager");
    let err = p.register(desc(1, 17)).expect_err("must reject");
    assert!(err.to_string().contains("slot stride is 16"), "{err}");
}

/// A slot holds the bytes of the descriptor it was filled from, so an id cannot come to mean other
/// bytes. Registering what is already there changes nothing.
#[test]
fn registering_an_id_again_needs_the_same_descriptor() {
    let io = Arc::new(FakeIo::new());
    let p = HostPager::new(2, 16, io).expect("host pager");
    p.register(desc(1, 16)).expect("register");
    p.register(desc(1, 16)).expect("the same descriptor again");
    let err = p.register(desc(1, 8)).expect_err("another descriptor");
    assert!(err.to_string().contains("already registered"), "{err}");
    assert_eq!(p.block_bytes(1), Some(16));
}

#[test]
fn new_rejects_overflowing_arena_size_and_slot_counts_past_u32_max() {
    let io = Arc::new(FakeIo::new());
    // `n_slots * slot_bytes` overflows `usize`.
    let Err(err) = HostPager::new(1 << 20, (usize::MAX / (1 << 20)) + 2, io.clone()) else {
        panic!("overflowing arena multiply must return Err")
    };
    assert!(err.to_string().contains("overflows"), "{err}");

    // Product fits in `usize` but exceeds `isize::MAX`.
    let Err(err) = HostPager::new(2, (isize::MAX as usize / 2) + 2, io.clone()) else {
        panic!("arena exceeding isize::MAX must return Err")
    };
    assert!(err.to_string().contains("maximum allocation size"), "{err}");

    #[cfg(target_pointer_width = "64")]
    {
        let Err(err) = HostPager::new(u32::MAX as usize + 1, 1, io) else {
            panic!("slot count exceeding u32::MAX must return Err")
        };
        assert!(err.to_string().contains("u32"), "{err}");
    }
}

/// An arena the allocator cannot give is the constructor's error, not an abort of the process. The
/// size is a pebibyte, more than an allocator can give.
#[test]
#[cfg(target_pointer_width = "64")]
#[cfg_attr(miri, ignore = "Miri stops at a request past its own memory limit")]
fn an_arena_no_machine_can_hold_is_an_error() {
    let io = Arc::new(FakeIo::new());
    let Err(err) = HostPager::new(1 << 20, 1 << 30, io) else {
        panic!("a pebibyte arena must return Err")
    };
    assert!(err.to_string().contains("cannot allocate"), "{err}");
}

#[test]
fn plan_slots_handles_huge_class_products_without_overflow() {
    let classes = [(usize::MAX / 2, 8), (1024, 4)];
    // Class 0 cannot seat even one slot; class 1's tiny share floors at 1 slot.
    let slots = plan_slots(4096, &classes);
    assert_eq!(slots, vec![0, 1]);

    let max_budget_slots = plan_slots(usize::MAX, &classes);
    assert_eq!(max_budget_slots.len(), 2);
    assert!(max_budget_slots[0] <= 8);
    assert!(max_budget_slots[1] <= 4);
}

#[test]
fn fill_with_short_dst_returns_err_on_stream_admit_and_hit_without_stranding() {
    let io = Arc::new(FakeIo::new());
    let p = Arc::new(pager_with(2, 16, io.clone(), &[1]));
    let mut short = [0u8; 8];
    let mut full = [0u8; 16];

    // Stream path (first miss): must error cleanly without touching I/O or doorkeeper.
    let err = p.fill(1, &mut short).expect_err("short dst on stream");
    assert!(err.to_string().contains("16 bytes"), "{err}");
    assert_eq!(io.reads.load(Ordering::SeqCst), 0);

    // First real miss streams and arms the doorkeeper.
    assert_eq!(p.fill(1, &mut full).unwrap(), Fill::Streamed);
    assert_eq!(full, [1u8; 16]);

    // Admit path (second miss): short dst must error cleanly without stranding waiters.
    let err = p.fill(1, &mut short).expect_err("short dst on admit");
    assert!(err.to_string().contains("16 bytes"), "{err}");
    assert_eq!(io.reads.load(Ordering::SeqCst), 1);

    // Concurrent waiter on the real admit path must still complete promptly.
    let gate_io = Arc::new(GateIo::new(1));
    let gp = Arc::new(HostPager::new(2, 16, gate_io.clone()).expect("host pager"));
    gp.register(desc(1, 16)).expect("register");
    assert_eq!(gp.fill(1, &mut full).unwrap(), Fill::Streamed);
    gate_io.shut();
    let admitter = {
        let gp = Arc::clone(&gp);
        std::thread::spawn(move || {
            let mut dst = [0u8; 16];
            gp.fill(1, &mut dst).map(|f| (f, dst))
        })
    };
    assert!(gate_io.wait_started(), "admit read never started");
    // A short-dst caller while the block is `Loading` gets an immediate error.
    let err = gp
        .fill(1, &mut short)
        .expect_err("short dst while loading must error immediately");
    assert!(err.to_string().contains("16 bytes"), "{err}");
    let waiter = {
        let gp = Arc::clone(&gp);
        std::thread::spawn(move || {
            let mut dst = [0u8; 16];
            gp.fill(1, &mut dst).map(|f| (f, dst))
        })
    };
    gate_io.open();
    let (admit_kind, admit_bytes) = admitter.join().unwrap().expect("admit");
    let (wait_kind, wait_bytes) = waiter.join().unwrap().expect("waiter");
    assert_eq!((admit_kind, admit_bytes), (Fill::Admitted, [1u8; 16]));
    assert_eq!((wait_kind, wait_bytes), (Fill::Hit, [1u8; 16]));

    // Hit path: short dst must error cleanly and leave no leaked pin.
    let err = gp.fill(1, &mut short).expect_err("short dst on hit");
    assert!(err.to_string().contains("16 bytes"), "{err}");
    assert_eq!(gp.fill(1, &mut full).unwrap(), Fill::Hit);
}

#[test]
fn dropping_pin_after_poisoned_mutex_does_not_abort() {
    let io = Arc::new(FakeIo::new());
    let p = pager_with(1, 16, io, &[1, 2]);
    let pin = p.pin(1, Insert::Mru).expect("pin");

    // Poison `inner` on another thread or via catch_unwind while `pin` is held.
    let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = p.inner.lock().unwrap();
        panic!("poison inner mutex");
    }));
    assert!(poisoned.is_err());
    assert!(p.inner.is_poisoned());

    // Dropping `pin` (and even dropping it during an unwind) must not double-panic/abort.
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _held = pin;
        panic!("unwind while holding Pin");
    }));
    assert!(unwound.is_err());

    // The pin was released cleanly, so block 2 can now evict block 1.
    let mut inner = p.inner.lock().unwrap_or_else(PoisonError::into_inner);
    assert!(
        matches!(
            inner.pager.resolve_and_pin(2, Insert::Mru),
            Some(Resolution::Miss {
                evicted: Some(1),
                ..
            })
        ),
        "Pin::drop did not release its pin after poison recovery"
    );
}

#[test]
fn a_poisoned_mutex_fails_later_callers_without_panicking() {
    let io = Arc::new(FakeIo::new());
    let p = Arc::new(pager_with(2, 16, io, &[1, 2]));
    drop(p.pin(1, Insert::Mru).expect("pin before poison"));

    let poisoner = {
        let p = Arc::clone(&p);
        std::thread::spawn(move || {
            let _guard = p.inner.lock().unwrap();
            panic!("poison inner mutex");
        })
    };
    assert!(poisoner.join().is_err());
    assert!(p.inner.is_poisoned());

    let dir = tempfile::tempdir().expect("tempdir");
    let trace_file =
        crate::pager::trace::TraceFile::open(&dir.path().join("paging.trace")).expect("open trace");
    let mut dst = [0u8; 16];

    for err in [
        p.register(desc(3, 16)).expect_err("register after poison"),
        p.pin(1, Insert::Mru)
            .map(|_| ())
            .expect_err("pin after poison"),
        p.fill(1, &mut dst)
            .map(|_| ())
            .expect_err("fill after poison"),
        p.read(1, &mut dst)
            .map(|_| ())
            .expect_err("read after poison"),
        p.trace_to(&trace_file, "poisoned".into(), 2)
            .expect_err("trace_to after poison"),
        p.flush_trace().expect_err("flush_trace after poison"),
    ] {
        assert!(
            err.to_string().contains("poisoned"),
            "unexpected error: {err}"
        );
    }
    assert!(p.try_pin(1).is_none());
    assert!(p.block_bytes(1).is_none());
    p.begin_batch();
    p.demote(1);
    let _ = p.stats();
}

#[test]
fn a_waiter_wakes_with_an_error_when_the_mutex_is_poisoned() {
    let io = Arc::new(GateIo::new(1));
    let p = Arc::new(HostPager::new(2, 16, io.clone()).expect("host pager"));
    p.register(desc(1, 16)).expect("register");

    io.shut();
    let (tx, rx) = std::sync::mpsc::channel();
    let filler = {
        let p = Arc::clone(&p);
        let tx = tx.clone();
        std::thread::spawn(move || {
            let res = p.pin(1, Insert::Mru).map(|_| ()).map_err(|e| e.to_string());
            tx.send(("filler", res)).unwrap();
        })
    };
    assert!(io.wait_started(), "gated fill never started");

    let waiter = {
        let p = Arc::clone(&p);
        std::thread::spawn(move || {
            let res = p.pin(1, Insert::Mru).map(|_| ()).map_err(|e| e.to_string());
            tx.send(("waiter", res)).unwrap();
        })
    };
    // Give the waiter a moment to enter `wait_for_fill` before poisoning and opening the gate.
    std::thread::sleep(std::time::Duration::from_millis(20));

    let poisoner = {
        let p = Arc::clone(&p);
        std::thread::spawn(move || {
            let _guard = p.inner.lock().unwrap();
            panic!("poison inner mutex while fill is in flight");
        })
    };
    assert!(poisoner.join().is_err());

    io.open();
    for _ in 0..2 {
        let (who, res) = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("thread stranded after poison");
        let msg = res.expect_err(&format!("{who} should fail cleanly after poison"));
        assert!(msg.contains("poisoned"), "{who} got unexpected: {msg}");
    }
    filler.join().unwrap();
    waiter.join().unwrap();
}
