use super::*;

/// A recording discarded after it staged a layer's last missing expert takes that placement
/// back (`forget_unsubmitted`), and with it the layer's "wholly resident": the decode fast path
/// must not record against a window naming a slot whose copy never ran. (The other ways an
/// expert leaves are tested on the public surface, in `tests/moe_tier_parity.rs`; this one
/// needs the recording's serial.)
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_discarded_recording_unmarks_a_resident_layer() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (stride, n_expert, buf_id) = (256usize, 4usize, 1usize);
    let mut sess = MoePagerSession::new(
        &be,
        MoePagerLayout {
            n_blocks: n_expert,
            pools: vec![MoePoolSpec {
                role: Role::Gate,
                slot_bytes: stride,
                n_slots: n_expert,
                host: None,
            }],
            // A half holds every expert, so no staging call has to rotate.
            ring_bytes: 2 * n_expert * stride,
        },
    )
    .unwrap();
    let bank: Vec<u8> = (0..n_expert * stride).map(|i| i as u8).collect();
    sess.register(
        Role::Gate,
        buf_id,
        ExpertSource {
            bytes: ExpertBytes::Mmap(Arc::new(bank)),
            stride_bytes: stride,
            layer_base: 0,
        },
        n_expert,
    )
    .unwrap();
    let stage = |sess: &mut MoePagerSession, rec: &crate::recorder::Recorder<'_>, ids| {
        sess.begin_batch(buf_id).unwrap();
        let mut cursor = 0;
        assert_eq!(
            sess.stage_role(rec, 0, &mut cursor, buf_id, ids, false)
                .unwrap(),
            ids.len()
        );
    };
    let rec = be.recorder().unwrap();
    stage(&mut sess, &rec, &[0, 1, 2]);
    rec.finish().unwrap();
    assert!(!sess.all_resident(buf_id, n_expert));
    let rec = be.recorder().unwrap();
    stage(&mut sess, &rec, &[3]);
    assert!(sess.all_resident(buf_id, n_expert));
    sess.forget_unsubmitted(rec.serial());
    rec.discard().unwrap();
    assert!(
        !sess.all_resident(buf_id, n_expert),
        "a discarded recording's placement left the layer resident"
    );
    assert!(sess.touch_all_hits(buf_id, n_expert).is_err());
    // The submitted placements survive.
    let rec = be.recorder().unwrap();
    stage(&mut sess, &rec, &[3]);
    rec.finish().unwrap();
    assert!(sess.all_resident(buf_id, n_expert));
    assert_eq!(sess.stats(Role::Gate).misses, 5, "0, 1, 2, then 3 twice");
}

/// A staged miss and a fill at an offset whose end wraps are refused, and leave the block out.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_staged_offset_that_wraps_is_refused() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let mut pager = GpuPager::new(&be, 2, 2, 256).unwrap();
    let ring = be.alloc(256, BufferUsage::Staging).unwrap();
    let rec = be.recorder().unwrap();
    let off = usize::MAX - 15;
    let staged = pager.touch_staged(&rec, ring.as_ref(), off, 0, false, |_| Ok(()));
    let err = staged.unwrap_err().to_string();
    assert!(err.contains("staging ring"), "{err}");
    let filled = pager.fill_staged(&rec, ring.as_ref(), off, 1);
    let err = filled.unwrap_err().to_string();
    assert!(err.contains("staging ring"), "{err}");
    assert!(!pager.is_resident(0) && !pager.is_resident(1));
    rec.discard().unwrap();
}

/// `ensure_resident` refuses a copy longer than its staging buffer. Its `debug_assert` on the
/// block's length hides that in a debug build, so this needs `--release`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_short_staging_buffer_is_not_copied_past() {
    if cfg!(debug_assertions) {
        infr_testkit::note_skip(&"needs a build without debug assertions");
        return;
    }
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let mut pager = GpuPager::new(&be, 1, 1, 256).unwrap();
    let staging = be.alloc(128, BufferUsage::Staging).unwrap();
    let resolved = pager.ensure_resident(&be, staging.as_ref(), 0, &[1u8; 128]);
    let err = resolved.unwrap_err().to_string();
    assert!(err.contains("copy_buffer"), "{err}");
    assert!(!pager.is_resident(0), "a refused block stayed resident");
}

/// Every placement change moves the dense placement epoch, and a hit does not: a miss into a
/// free slot, a miss that evicts, a miss whose bytes fail (rolled back, its victim staying
/// evicted) and a placement taken back from a discarded recording. A decode replay bakes slot
/// addresses and trusts them exactly while the epoch stands still, so each of these is a case
/// where a stale recording would read the wrong bytes.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn every_placement_change_moves_the_dense_epoch() {
    use infr_core::blockio::{BlockDesc, BlockExtent, BlockIo};
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    /// The tier below: every block's bytes are produced except the one it names.
    struct FailOn(BlockId);
    impl BlockIo for FailOn {
        fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
            if desc.id == self.0 {
                return Err(infr_core::error::Error::backend(format!(
                    "injected read failure on block {}",
                    desc.id
                )));
            }
            dst[..desc.nbytes()].fill(desc.id as u8 + 1);
            Ok(())
        }
    }
    let stride = crate::linear::dense_stream_slot_stride(infr_core::DType::F32, 4096);
    // Pool 0 holds its three blocks; pool 1 has two slots for four, read through a host tier
    // that fails block 3.
    let host = Arc::new(HostPager::new(4, stride, Arc::new(FailOn(3))).unwrap());
    for id in 0..4 {
        host.register(BlockDesc {
            id,
            extents: vec![BlockExtent {
                offset: id as u64 * stride as u64,
                len: stride,
            }],
        })
        .unwrap();
    }
    let spec = |n_slots, n_blocks, host| DensePoolSpec {
        dtype: infr_core::DType::F32,
        slot_bytes: stride,
        n_slots,
        n_blocks,
        host,
    };
    let mut sess = DensePagerSession::new(
        &be,
        DensePagerLayout {
            pools: vec![spec(3, 3, None), spec(2, 4, Some(host))],
            ring_bytes: 4 * stride,
        },
    )
    .unwrap();
    // Buffer identities are opaque keys to the session; small integers will do.
    let held = |b: usize| 100 + b;
    let evicting = |b: usize| 200 + b;
    for b in 0..3u32 {
        let bytes = DenseBytes::Mmap(vec![
            Arc::new(vec![b as u8; stride]) as Arc<dyn AsRef<[u8]> + Send + Sync>
        ]);
        let source = DenseSource { bytes, block_id: b };
        sess.register(0, held(b as usize), source).unwrap();
    }
    for b in 0..4u32 {
        let source = DenseSource {
            bytes: DenseBytes::Host,
            block_id: b,
        };
        sess.register(1, evicting(b as usize), source).unwrap();
    }
    // Stage `buf_id` in a recording of its own and submit it.
    let stage = |sess: &mut DensePagerSession, buf_id: usize| {
        let rec = be.recorder().unwrap();
        let mut cursor = 0;
        let staged = sess.stage(&rec, 0, &mut cursor, buf_id);
        rec.finish().unwrap();
        staged.map(|addr| addr.expect("a ring half holds one slot"))
    };

    let e = sess.placement_epoch();
    stage(&mut sess, held(0)).unwrap();
    let after_miss = sess.placement_epoch();
    assert_ne!(
        after_miss, e,
        "a miss into a free slot did not move the epoch"
    );
    stage(&mut sess, held(0)).unwrap();
    assert_eq!(sess.placement_epoch(), after_miss, "a hit moved the epoch");

    // A placement whose recording is discarded is taken back.
    let rec = be.recorder().unwrap();
    let mut cursor = 0;
    sess.stage(&rec, 0, &mut cursor, held(1)).unwrap();
    let before_forget = sess.placement_epoch();
    sess.forget_unsubmitted(rec.serial());
    rec.discard().unwrap();
    assert_ne!(
        sess.placement_epoch(),
        before_forget,
        "taking back an unsubmitted placement did not move the epoch"
    );

    // Pool 1 fills its two slots, then block 2 evicts one of them.
    stage(&mut sess, evicting(0)).unwrap();
    stage(&mut sess, evicting(1)).unwrap();
    let before_evict = sess.placement_epoch();
    stage(&mut sess, evicting(2)).unwrap();
    assert_eq!(sess.pool_stats()[1].0.evictions, 1, "block 2 did not evict");
    assert_ne!(
        sess.placement_epoch(),
        before_evict,
        "an evicting miss did not move the epoch"
    );
    // Block 3's bytes fail: its miss evicts a block and is rolled back, so the victim is gone
    // and nothing took its slot.
    let resident = |sess: &DensePagerSession| {
        (0..3)
            .filter(|&b| sess.resident_addr(evicting(b)).unwrap().is_some())
            .count()
    };
    assert_eq!(resident(&sess), 2);
    let before_rollback = sess.placement_epoch();
    assert!(stage(&mut sess, evicting(3)).is_err());
    assert_eq!(
        resident(&sess),
        1,
        "the failed miss did not evict its victim"
    );
    assert_eq!(sess.resident_addr(evicting(3)).unwrap(), None);
    assert_ne!(
        sess.placement_epoch(),
        before_rollback,
        "a rolled-back miss that evicted a block did not move the epoch"
    );
}

// ── #4: GpuPager::new dimension validation returns Err (not panic) on bad input ──────────────
#[test]
fn validate_pager_dims_rejects_zero_slots() {
    assert!(validate_pager_dims(0, 64).is_err());
}

#[test]
fn validate_pager_dims_rejects_misaligned_slot_bytes() {
    assert!(validate_pager_dims(4, 3).is_err());
    assert!(validate_pager_dims(4, 6).is_err());
}

#[test]
fn validate_pager_dims_rejects_zero_slot_bytes() {
    assert!(validate_pager_dims(4, 0).is_err());
}

#[test]
fn validate_pager_dims_rejects_overflowing_arena_size() {
    assert!(validate_pager_dims(usize::MAX / 2, 4).is_err());
    assert!(validate_pager_dims(4, usize::MAX & !3).is_err());
}

#[test]
fn validate_pager_dims_accepts_valid() {
    assert_eq!(validate_pager_dims(1, 4).unwrap(), 4);
    assert_eq!(
        validate_pager_dims(238, 13 << 20).unwrap(),
        238 * (13 << 20)
    );
}

// ── #5: record_placement / apply_placement LUT bookkeeping is byte-identical to the old
//        inline evict-then-insert blocks (unit-tested on a plain mirror, no GPU) ──────────────
#[test]
fn apply_placement_insert_no_eviction() {
    let mut lut = vec![NOT_RESIDENT; 8];
    apply_placement(&mut lut, 3, 5, None);
    assert_eq!(lut[3], 5);
    // every other entry untouched
    for (i, &v) in lut.iter().enumerate() {
        if i != 3 {
            assert_eq!(v, NOT_RESIDENT);
        }
    }
}

#[test]
fn apply_placement_evict_then_insert() {
    let mut lut = vec![NOT_RESIDENT; 8];
    // block 2 already resident in slot 5
    apply_placement(&mut lut, 2, 5, None);
    // block 6 moves into slot 5, evicting block 2 (the old occupant of that slot)
    apply_placement(&mut lut, 6, 5, Some(2));
    assert_eq!(
        lut[2], NOT_RESIDENT,
        "evicted block must clear to NOT_RESIDENT"
    );
    assert_eq!(lut[6], 5, "new block records the reused slot index");
}

#[test]
fn apply_placement_insert_evict_order_matters_for_self_reuse() {
    // If a block were (pathologically) evicting itself, the insert must win — evict clears
    // first, then insert writes. Guards the ordering the old inline blocks had.
    let mut lut = vec![NOT_RESIDENT; 4];
    apply_placement(&mut lut, 1, 7, Some(1));
    assert_eq!(lut[1], 7);
}

#[test]
fn apply_placement_ignores_out_of_range_ids() {
    // Mirrors the old `get_mut(..)` guards: an id/evicted past the mirror end is a no-op, not
    // a panic (an out-of-pool layer's block is never asked for, but stay total).
    let mut lut = vec![NOT_RESIDENT; 2];
    apply_placement(&mut lut, 99, 3, Some(88));
    assert_eq!(lut, vec![NOT_RESIDENT; 2]);
}

/// An expert larger than the whole fill-ahead budget still gets a staging slot — one — so it
/// is filled like any other rather than never requested.
#[test]
fn an_expert_larger_than_the_fill_budget_gets_one_slot() {
    assert_eq!(fill_slot_count(FILL_AHEAD_BYTES + 4), 1);
    assert_eq!(fill_slot_count(FILL_AHEAD_BYTES), 1);
    assert_eq!(fill_slot_count(FILL_AHEAD_BYTES / 4), 4);
}

/// Fill-reader memory with no device behind it: `n_slots` slots of `slot_bytes`, zeroed.
fn host_fill_memory(slot_bytes: usize, n_slots: usize) -> FillMemory {
    FillMemory::Host(
        (0..slot_bytes * n_slots)
            .map(|_| std::cell::UnsafeCell::new(0))
            .collect(),
    )
}

/// Poll `reader` until `done` accepts what it has ready, or fail after a generous timeout.
/// `None` from the reader (it has died) is passed to `done` too.
fn poll_reader(reader: &FillReader, mut done: impl FnMut(Option<Vec<FillReady>>) -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !done(reader.take_ready()) {
        assert!(
            std::time::Instant::now() < deadline,
            "the fill reader never got there"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn bank_job(bank: Arc<dyn AsRef<[u8]> + Send + Sync>, id: BlockId, offset: usize) -> FillJob {
    FillJob {
        pool: 0,
        layer: 0,
        id,
        len: 16,
        from: FillFrom::Bank { bank, offset },
    }
}

/// The reader puts each expert's own bytes into the staging slot it reports, and a slot is
/// handed out again only after it is released: with one slot and two jobs, the second waits.
#[test]
fn the_fill_reader_reads_each_expert_into_its_slot() {
    let bank: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new((0..64u8).collect::<Vec<u8>>());
    let reader = FillReader::spawn(host_fill_memory(16, 1), 16, 1).unwrap();
    let (base, _) = reader.memory.extent().unwrap();
    let slot_bytes = |slot: usize| {
        // SAFETY: the reader has handed this slot over (it is in `ready`) and holds no other
        // job, so nothing writes it while it is read.
        unsafe { std::slice::from_raw_parts(base.add(slot * 16), 16) }.to_vec()
    };
    assert!(reader.post(vec![bank_job(bank.clone(), 1, 16), bank_job(bank, 3, 48)]));
    let mut ready = Vec::new();
    poll_reader(&reader, |r| {
        ready.extend(r.expect("reader alive"));
        !ready.is_empty()
    });
    // The only slot is held until released, so the reader must go to sleep with the second
    // job still queued — and never get there if it took the held slot for it.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let q = reader.queue().expect("reader alive");
        if q.starved {
            assert_eq!(q.jobs.len(), 1, "the second job was taken");
            assert!(q.ready.is_empty() && q.free.is_empty());
            break;
        }
        drop(q);
        assert!(
            std::time::Instant::now() < deadline,
            "the reader never waited for the held slot: a second read went into it"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(ready.len(), 1);
    let first = ready.pop().unwrap();
    assert_eq!((first.id, first.slot), (1, 0));
    first.read.unwrap();
    assert_eq!(slot_bytes(0), (16..32u8).collect::<Vec<_>>());
    assert!(reader.release([first.slot]));
    let mut second = None;
    poll_reader(&reader, |r| {
        second = r.expect("reader alive").pop();
        second.is_some()
    });
    assert_eq!(second.unwrap().id, 3);
    assert_eq!(slot_bytes(0), (48..64u8).collect::<Vec<_>>());
}

/// A reader thread that panics is noticed: its calls answer `None`/`false` instead of an empty
/// queue forever, which is what lets the session turn fills off rather than wait on it.
#[test]
fn a_dead_fill_reader_is_noticed() {
    struct Panics;
    impl AsRef<[u8]> for Panics {
        fn as_ref(&self) -> &[u8] {
            panic!("injected fill read panic")
        }
    }
    let reader = FillReader::spawn(host_fill_memory(16, 2), 16, 2).unwrap();
    assert!(reader.post(vec![bank_job(Arc::new(Panics), 0, 0)]));
    poll_reader(&reader, |r| r.is_none());
    assert!(!reader.post(vec![bank_job(Arc::new(Panics), 1, 0)]));
    assert!(!reader.release([0]));
    assert!(reader.cancel_queued().is_none());
}

/// Releasing a staging slot the session does not hold — here one that is already free — is a
/// broken ownership protocol, which debug builds catch.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "released while not held")]
fn releasing_a_free_fill_slot_panics_in_debug() {
    let reader = FillReader::spawn(host_fill_memory(16, 2), 16, 2).unwrap();
    reader.release([1]);
}

const FILL_EXPERTS: usize = 4;

/// A one-layer session of [`FILL_EXPERTS`] mapped experts in a pool that holds all of them, with
/// expert 0 staged and the others absent.
fn one_resident_expert(be: &VulkanBackend, buf_id: usize) -> MoePagerSession {
    let (stride, n_expert) = (256usize, FILL_EXPERTS);
    let mut sess = MoePagerSession::new(
        be,
        MoePagerLayout {
            n_blocks: n_expert,
            pools: vec![MoePoolSpec {
                role: Role::Gate,
                slot_bytes: stride,
                n_slots: n_expert,
                host: None,
            }],
            ring_bytes: 2 * n_expert * stride,
        },
    )
    .unwrap();
    let bank: Vec<u8> = (0..n_expert * stride).map(|i| i as u8).collect();
    sess.register(
        Role::Gate,
        buf_id,
        ExpertSource {
            bytes: ExpertBytes::Mmap(Arc::new(bank)),
            stride_bytes: stride,
            layer_base: 0,
        },
        n_expert,
    )
    .unwrap();
    sess.begin_batch(buf_id).unwrap();
    let rec = be.recorder().unwrap();
    let mut cursor = 0;
    sess.stage_role(&rec, 0, &mut cursor, buf_id, &[0], false)
        .unwrap();
    rec.finish().unwrap();
    sess
}

/// A background reader started by a paged forward keeps running through the sampler graph that
/// follows it: that graph is not a forward, so it must not end one on the pager, which stops a
/// reader the ended forward asked nothing of.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_sampler_graph_leaves_the_fill_reader_running() {
    use infr_core::backend::{Backend, Bindings, BufferUsage};
    use infr_core::graph::{Graph, Op};
    use infr_core::tensor::{DType, TensorDesc};
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let buf_id = 1usize;
    let mut sess = one_resident_expert(&be, buf_id);
    // The first request only notes the demand count; the second starts the reader.
    sess.request_fills(&be, &[buf_id]).unwrap();
    sess.request_fills(&be, &[buf_id]).unwrap();
    // The end of the forward that asked: its request keeps the reader.
    drop(sess.end_forward());
    assert!(sess.fill_reader_active(), "the reader never started");
    *be.moe_pager().lock().unwrap() = Some(sess);

    let mut g = Graph::new();
    let f32d = |n| TensorDesc::new(vec![n], DType::F32);
    let x = g.input(f32d(4));
    let draws = g.input(f32d(2));
    let [argmax, entropy, sampled] = [(); 3].map(|()| g.output(f32d(1)));
    g.push(Op::EbSample {
        x,
        draws,
        dst_argmax: argmax,
        dst_entropy: entropy,
        dst_sampled: sampled,
        dst_max: None,
        dst_z: None,
        rows: 1,
        n: 4,
    });
    let buf = |bytes: usize| be.alloc(bytes, BufferUsage::Staging).unwrap();
    let (xb, db) = (buf(16), buf(8));
    let outs = [argmax, entropy, sampled].map(|id| (id, buf(4)));
    let mut binds = Bindings::new();
    binds.bind(x, xb.as_ref());
    binds.bind(draws, db.as_ref());
    for (id, b) in &outs {
        binds.bind(*id, b.as_ref());
    }
    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &binds).unwrap();

    let sess = be
        .moe_pager()
        .lock()
        .unwrap()
        .take()
        .expect("installed above");
    assert!(
        sess.fill_reader_active(),
        "the sampler graph ended a pager forward and stopped the reader"
    );
}

/// A recording discarded after background fills were admitted into it takes them back
/// (`forget_unsubmitted`) and frees their staging slots, which the reader needs for anything
/// more; the layer then fills again and becomes wholly resident.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_discarded_recording_frees_its_fill_slots() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (n_expert, buf_id) = (FILL_EXPERTS, 1usize);
    let mut sess = one_resident_expert(&be, buf_id);
    // The first request only notes the demand count; the second asks for the rest.
    sess.request_fills(&be, &[buf_id]).unwrap();
    sess.request_fills(&be, &[buf_id]).unwrap();
    let absent = n_expert - 1;
    assert_eq!(sess.fills_pending(), absent);
    let rec = be.recorder().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let mut admitted = 0;
    while admitted < absent {
        assert!(
            std::time::Instant::now() < deadline,
            "the reader never got there"
        );
        admitted += sess.stage_ready_fills(&rec).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(sess.all_resident(buf_id, n_expert));
    assert_eq!(sess.fill_slots_held(), absent);
    sess.forget_unsubmitted(rec.serial());
    rec.discard().unwrap();
    assert!(!sess.all_resident(buf_id, n_expert));
    assert_eq!(
        sess.fill_slots_held(),
        0,
        "a discarded recording's fills kept their staging slots"
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !sess.all_resident(buf_id, n_expert) {
        assert!(
            std::time::Instant::now() < deadline,
            "the layer never filled again"
        );
        let rec = be.recorder().unwrap();
        sess.stage_ready_fills(&rec).unwrap();
        rec.finish().unwrap();
        sess.fills_copied(u64::MAX);
        sess.request_fills(&be, &[buf_id]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(sess.fill_slots_held(), 0);
}

// ─── Promotion of one paged layer ───────────────────────────────────

/// A device-free stand-in for a resident expert bank: the promotion's bookkeeping never reads
/// a byte, only holds the buffer.
struct FakeBank(Vec<u8>);

impl Buffer for FakeBank {
    fn len_bytes(&self) -> usize {
        self.0.len()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn mmap_source(stride_bytes: usize, layer_base: u32) -> ExpertSource {
    ExpertSource {
        bytes: ExpertBytes::Mmap(Arc::new(vec![0u8; stride_bytes])),
        stride_bytes,
        layer_base,
    }
}

/// The whole promotion bookkeeping of one layer: its three roles register into three pools
/// four experts each, and taking the layer back out must give every pool exactly those four
/// back — not three, not five, and never twice for a tensor named twice.
#[test]
fn unregistering_a_layer_gives_back_exactly_its_experts() {
    let (gate, up, down) = (10usize, 11usize, 12usize);
    let mut regs = Registrations::new(3);
    regs.insert(gate, Role::Gate, 0, mmap_source(64, 0), 4);
    regs.insert(up, Role::Up, 1, mmap_source(96, 0), 4);
    regs.insert(down, Role::Down, 2, mmap_source(128, 0), 4);
    assert_eq!(regs.registered, vec![4, 4, 4]);
    let banks = regs.layer_banks(&[gate, up, down]);
    assert_eq!(
        banks
            .iter()
            .map(|(id, role, src, n)| (*id, *role, src.stride_bytes, *n))
            .collect::<Vec<_>>(),
        vec![
            (gate, Role::Gate, 64, 4),
            (up, Role::Up, 96, 4),
            (down, Role::Down, 128, 4),
        ]
    );

    regs.unregister_layer(&[gate, up, down]);
    assert_eq!(regs.registered, vec![0, 0, 0]);
    assert!(regs.layer_banks(&[gate, up, down]).is_empty());
    assert!(regs.sources.is_empty());

    // Taking the same layer back again is a no-op, never an underflow.
    regs.unregister_layer(&[gate, up, down]);
    assert_eq!(regs.registered, vec![0, 0, 0]);
}

/// A fused gate_up bank binds one placeholder to both `gate_exps` and `up_exps`, so the layer
/// names that tensor twice: it is one registration, one role, and one expert count — taking it
/// back twice must not decrement its pool twice.
#[test]
fn a_fused_gate_up_bank_is_one_registration() {
    let id = 7usize;
    let mut regs = Registrations::new(2);
    regs.insert(id, Role::Gate, 0, mmap_source(64, 0), 4);
    regs.insert(9, Role::Down, 1, mmap_source(128, 0), 4);

    let banks = regs.layer_banks(&[id, id, 9, id]);
    assert_eq!(
        banks.iter().map(|(id, ..)| *id).collect::<Vec<_>>(),
        vec![id, 9],
        "a repeated placeholder is one role"
    );
    assert_eq!(regs.registered, vec![4, 4]);

    regs.unregister_layer(&[id, id, 9, id]);
    assert_eq!(regs.registered, vec![0, 0]);
}

/// A promotion commits only once every role's bytes are resident. Here the allocation/upload
/// step is refused: no alias may be installed and the layer must stay registered and paged,
/// so the run goes on working exactly as it did before the attempt.
#[test]
fn a_refused_allocation_leaves_the_layer_registered_and_unaliased() {
    let (gate, up, down) = (10usize, 11usize, 12usize);
    let ids = [gate, up, down];
    let mut regs = Registrations::new(3);
    regs.insert(gate, Role::Gate, 0, mmap_source(64, 0), 4);
    regs.insert(up, Role::Up, 1, mmap_source(96, 0), 4);
    regs.insert(down, Role::Down, 2, mmap_source(128, 0), 4);
    let mut aliases = WeightAliases::default();

    let err = commit_promotion(
        &mut aliases,
        &mut regs,
        &ids,
        Err(be("VRAM budget exceeded: 100 MiB requested")),
    )
    .expect_err("a refused allocation must not be reported as a promotion");
    assert!(err.to_string().contains("VRAM budget exceeded"), "{err}");

    assert!(aliases.is_empty(), "a refused promotion installed an alias");
    assert!(
        aliases.get(gate).is_none() && aliases.get(up).is_none() && aliases.get(down).is_none()
    );
    assert_eq!(
        regs.registered,
        vec![4, 4, 4],
        "a refused promotion gave the layer's experts back"
    );
    assert_eq!(
        regs.layer_banks(&ids).len(),
        3,
        "a refused promotion unregistered the layer"
    );
    // And the layer is still paged: the adapter's gate-role check reads the registration.
    assert_eq!(regs.sources.get(&gate).map(|(r, ..)| *r), Some(Role::Gate));
}

/// The other side of the same rule, with exact values: a promotion that has every role
/// resident installs one alias per role — each naming its own buffer — and only then takes the
/// layer out of the pager, so a forward that lands in between reads the resident bytes.
#[test]
fn a_complete_promotion_aliases_every_role_then_unregisters() {
    let (gate, up, down) = (10usize, 11usize, 12usize);
    let ids = [gate, up, down];
    let mut regs = Registrations::new(3);
    regs.insert(gate, Role::Gate, 0, mmap_source(64, 0), 4);
    regs.insert(up, Role::Up, 1, mmap_source(96, 0), 4);
    regs.insert(down, Role::Down, 2, mmap_source(128, 0), 4);
    let mut aliases = WeightAliases::default();

    commit_promotion(
        &mut aliases,
        &mut regs,
        &ids,
        Ok(vec![
            (gate, Box::new(FakeBank(vec![1u8; 4 * 64]))),
            (up, Box::new(FakeBank(vec![2u8; 4 * 96]))),
            (down, Box::new(FakeBank(vec![3u8; 4 * 128]))),
        ]),
    )
    .expect("a complete promotion commits");

    assert!(!aliases.is_empty());
    assert_eq!(aliases.get(gate).map(Buffer::len_bytes), Some(4 * 64));
    assert_eq!(aliases.get(up).map(Buffer::len_bytes), Some(4 * 96));
    assert_eq!(aliases.get(down).map(Buffer::len_bytes), Some(4 * 128));
    assert_eq!(regs.registered, vec![0, 0, 0]);
    assert!(regs.layer_banks(&ids).is_empty());
}

/// An alias install is a versioned event: a decode recording carries the
/// revision it was made at, and only the current revision is replayable. Exact values, because
/// the comparison is what keeps a tape from replaying buffers an install replaced.
#[test]
fn an_alias_install_invalidates_a_recording_made_before_it() {
    let mut aliases = WeightAliases::default();
    assert_eq!(
        aliases.revision(),
        0,
        "a fresh alias map has installed nothing"
    );

    // A recording made on a run that has promoted nothing.
    let before_first = aliases.revision();
    assert!(
        aliases.admits(before_first),
        "a recording at the live revision is not replayable"
    );

    // The first promotion installs one layer's aliases.
    aliases.install(vec![(10, Box::new(FakeBank(vec![1u8; 64])))]);
    assert_eq!(
        aliases.revision(),
        1,
        "an install did not move the revision"
    );
    assert!(
        !aliases.admits(before_first),
        "a recording made before the install still replays"
    );

    // A recording made after it is replayable until the next install moves the revision.
    let after_first = aliases.revision();
    assert!(aliases.admits(after_first));
    aliases.install(vec![(11, Box::new(FakeBank(vec![2u8; 96])))]);
    assert_eq!(aliases.revision(), 2);
    assert!(
        !aliases.admits(after_first),
        "a recording made before the second install still replays"
    );
    assert!(aliases.admits(2), "the live revision is not replayable");
}

/// A block larger than its slot, and a slot's ring region past the ring's end, are refused and
/// leave the block out.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_staged_block_past_its_slot_or_the_ring_is_refused() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let slot = 64usize;
    let mut pager = GpuPager::new(&be, 2, 2, slot).unwrap();
    let ring = be.alloc(2 * slot, BufferUsage::Staging).unwrap();
    let block = |n: usize| {
        DenseBytes::Mmap(vec![
            Arc::new(vec![1u8; n]) as Arc<dyn AsRef<[u8]> + Send + Sync>
        ])
    };
    let rec = be.recorder().unwrap();
    for (ring_off, bytes, why) in [(0, slot + 4, "slot"), (slot + 32, 16, "staging ring")] {
        let e = pager
            .schedule_staged(&rec, ring.as_ref(), ring_off, 0, &block(bytes), None)
            .expect_err("staged")
            .to_string();
        assert!(e.contains(why), "{e}");
        assert!(!pager.is_resident(0), "a refused block stayed resident");
    }
    pager
        .schedule_staged(&rec, ring.as_ref(), slot, 0, &block(slot), None)
        .expect("a block that fills the last region");
    rec.finish().unwrap();
}

/// A staged block stays inside its slot's stride, and its slot's region inside the ring.
#[test]
fn the_ring_region_check_wants_the_whole_slot_inside_the_ring() {
    assert!(check_ring_region(100, 36, 64, 64).is_ok());
    let over = check_ring_region(100, 0, 65, 64).unwrap_err().to_string();
    assert!(over.contains("slot stride"), "{over}");
    // A short block still needs its slot's whole region.
    for (off, bytes) in [(37, 64), (37, 16), (usize::MAX, 64)] {
        let past = check_ring_region(100, off, bytes, 64)
            .unwrap_err()
            .to_string();
        assert!(past.contains("staging ring"), "{past}");
    }
}
