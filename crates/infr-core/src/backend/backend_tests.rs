use super::*;

/// A depth-gated alignment pads a context that reaches the gate and leaves a shorter one's
/// rows alone; `always` pads every context, `NONE` none, and a padded size is a multiple.
#[test]
fn kv_row_align_pads_only_from_its_context() {
    let deep = KvRowAlign::from_ctx(256, 8192);
    assert_eq!(deep.capacity(8191, 8191), 8191);
    assert_eq!(deep.capacity(8192, 8192), 8192);
    assert_eq!(deep.capacity(32_000, 32_024), 32_256);
    // A ring layer of a deep session is sized from the session's context, not its own rows.
    assert_eq!(deep.capacity(32_000, 2112), 2304);
    assert_eq!(KvRowAlign::always(16).capacity(1, 17), 32);
    assert_eq!(KvRowAlign::NONE.capacity(1 << 20, 1001), 1001);
    assert_eq!(KvRowAlign::from(16), KvRowAlign::always(16));
}

/// Hand-computed pins: a 4 KiB small step, a 2 MiB large step from 2 MiB on, and 512 bytes a
/// buffer. Each class rounds by its own step, an exact multiple is not rounded, the overhead
/// lands on every buffer but an empty one, and the identity commits what it is asked.
#[test]
fn kv_alloc_cost_rounds_by_class_and_adds_the_overhead() {
    const MIB: u64 = 1 << 20;
    let cost = KvAllocCost::new(4096, 2 * MIB, 2 * MIB, 512);
    assert_eq!(cost.committed(0), 0);
    assert_eq!(cost.committed(4), 4096 + 512);
    assert_eq!(cost.committed(4096), 4096 + 512);
    assert_eq!(cost.committed(73_728), 73_728 + 512);
    assert_eq!(cost.committed(2 * MIB - 4), 2 * MIB + 512);
    assert_eq!(cost.committed(2 * MIB), 2 * MIB + 512);
    assert_eq!(cost.committed(2 * MIB + 4), 4 * MIB + 512);
    assert_eq!(cost.committed(5 * MIB), 6 * MIB + 512);
    for b in [0, 1, 4097, 3 * MIB + 1] {
        assert_eq!(KvAllocCost::IDENTITY.committed(b), b);
    }
}

/// The integrated chunk policy. The load-bearing property is the CEILING: this may only ever
/// SHRINK the discrete default (1024), never grow it — it is a watchdog guard, not a tuning
/// knob — and it must never return 0 (a zero-row prefill chunk would not terminate).
#[test]
fn integrated_ubatch_rows_is_a_bounded_shrink() {
    // Unknown CU count takes the conservative floor — the ~2-CU RDNA2 iGPU the 128-row figure
    // is calibrated on. Still reachable: `caps::shader_core_count` covers AMD, NVIDIA and the
    // Intel parts in its table, but a device outside all three sources reports nothing.
    assert_eq!(integrated_ubatch_rows(0), 128);
    assert_eq!(integrated_ubatch_rows(2), 128); // the calibrated part
    assert_eq!(integrated_ubatch_rows(1), 128); // never below the floor
                                                // Linear in CU count, so a beefier iGPU is not needlessly throttled.
    assert_eq!(integrated_ubatch_rows(4), 256);
    assert_eq!(integrated_ubatch_rows(12), 768); // Radeon 780M class
                                                 // ...but clamped at the DISCRETE default: this can only shrink the chunk, never grow it.
    assert_eq!(integrated_ubatch_rows(16), 1024);
    assert_eq!(integrated_ubatch_rows(64), 1024);
    assert_eq!(integrated_ubatch_rows(u32::MAX), 1024);
    for cu in [0, 1, 2, 3, 7, 8, 33, 96, 1024, u32::MAX] {
        let r = integrated_ubatch_rows(cu);
        assert!((128..=1024).contains(&r), "cu={cu} -> {r} out of bounds");
    }
}

/// The submit splitter's pre-measurement default. The load-bearing property is that a fast
/// DISCRETE GPU never splits: a dGPU forward is tens of milliseconds, nowhere near a hang
/// watchdog, and splitting it would only add barriers and submits to a tuned path.
#[test]
fn initial_submit_cap_splits_integrated_and_slow_discrete() {
    assert_eq!(initial_submit_dispatch_cap(false, false), 0); // discrete: never split
    assert_eq!(initial_submit_dispatch_cap(true, false), 128); // integrated: the measured default
    assert_eq!(initial_submit_dispatch_cap(false, true), 64); // slow discrete (RX 580)
}

/// The measured feedback loop. The property that matters is that the cap it returns puts a
/// segment inside the budget on whatever device produced the sample.
#[test]
fn submit_cap_tracks_measured_dispatch_cost() {
    // The surveyed 2-CU iGPU: 757 dispatches, ~2.05 s ⇒ ~2.7 ms/dispatch. The cap it yields
    // must hold a segment inside the 250 ms budget...
    let cap = submit_cap_from_measurement(2_050_000_000, 757);
    assert!(cap > 0, "a 2 s forward must be split");
    let ns_per_dispatch = 2_050_000_000u64 / 757;
    assert!(
        cap as u64 * ns_per_dispatch <= SUBMIT_BUDGET_NS,
        "cap {cap} x {ns_per_dispatch}ns overruns the budget"
    );
    // ...and must cut that forward into a handful of segments, not one and not hundreds.
    assert!((2..=32).contains(&757usize.div_ceil(cap)), "cap={cap}");

    // A discrete GPU (same graph, ~30 ms) yields a cap so far above the forward's own
    // dispatch count that nothing is ever split — and the danger gate in the caller keeps it
    // formally unlimited anyway (see `submit_danger_threshold_is_far_above_a_healthy_forward`).
    let dcap = submit_cap_from_measurement(30_000_000, 757);
    assert!(
        dcap > 757,
        "a 30 ms forward must never be split (cap={dcap})"
    );
    // A truly trivial per-dispatch cost reports "unlimited" outright.
    assert_eq!(submit_cap_from_measurement(1_000, 757), 0);

    // Degenerate samples never produce a nonsense cap.
    assert_eq!(submit_cap_from_measurement(0, 757), 0);
    assert_eq!(submit_cap_from_measurement(2_050_000_000, 0), 0);
    // A pathologically slow sample still never splits below the floor (submits are not free).
    assert!(submit_cap_from_measurement(u64::MAX / 2, 4) >= 16);
}

/// The danger threshold is what keeps the feedback loop OFF a healthy discrete GPU: a forward
/// has to be genuinely watchdog-adjacent before a never-split device starts splitting. Phrased
/// against real forward timings rather than the bare constants, which is what actually matters.
#[test]
fn submit_danger_threshold_is_far_above_a_healthy_forward() {
    // Healthy discrete forwards (measured order of magnitude: tens of ms) stay well clear...
    for healthy_ns in [5_000_000u64, 30_000_000, 100_000_000, 250_000_000] {
        assert!(
            healthy_ns < SUBMIT_DANGER_NS,
            "{healthy_ns}ns must not look dangerous"
        );
    }
    // ...while the forward that actually caused the device-lost is over the line. (`black_box`
    // keeps these comparisons off clippy's `assertions_on_constants`: the property is about
    // the constants' RELATIONSHIP, which is exactly what a reader needs pinned down.)
    let danger = std::hint::black_box(SUBMIT_DANGER_NS);
    let budget = std::hint::black_box(SUBMIT_BUDGET_NS);
    assert!(std::hint::black_box(2_050_000_000u64) >= danger);
    // And the threshold is above the per-submit budget it guards (a submit that merely wants
    // splitting is not the same thing as a device that must start splitting).
    assert!(danger > budget);
}

/// A DISCRETE GPU must be untouched by any of this: `integrated` defaults false, so the seam's
/// `default_ubatch_rows` takes its 1024 branch and no tuned dGPU shape moves.
#[test]
fn discrete_is_the_default() {
    let caps = Capabilities::default();
    assert!(!caps.integrated);
    assert_eq!(caps.compute_units, 0);
    assert_eq!(caps.default_ubatch, None);
}

/// The `copy_buffer` bounds-check helper: an oversize prefix errors instead of panicking, and
/// any prefix up to the source length is accepted.
#[test]
fn check_copy_bytes_rejects_oversize_prefix() {
    assert!(check_copy_bytes(0, 16).is_ok());
    assert!(check_copy_bytes(16, 16).is_ok()); // whole buffer is a valid prefix
    assert!(check_copy_bytes(8, 16).is_ok());
    assert!(check_copy_bytes(17, 16).is_err()); // one past the end
    assert!(check_copy_bytes(usize::MAX, 16).is_err());
}

/// A host-backed mock backend just large enough to exercise the DEFAULT `copy_buffer`: it must
/// transfer ONLY the requested prefix (not the whole `src`) and it must NOT panic on an oversize
/// `bytes` — it returns an `Err`.
struct MockBuffer(std::sync::Mutex<Vec<u8>>);
impl Buffer for MockBuffer {
    fn len_bytes(&self) -> usize {
        self.0.lock().unwrap().len()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Records how many bytes the last `download` was asked for, to prove the whole `src` never
/// crosses the bus for a small prefix copy.
struct MockBackend {
    last_download_len: std::sync::Mutex<usize>,
}
impl Backend for MockBackend {
    fn name(&self) -> &str {
        "mock"
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }
    fn memory(&self) -> Option<&dyn DeviceMemory> {
        None
    }
    fn alloc(&self, bytes: usize, _usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        Ok(Box::new(MockBuffer(std::sync::Mutex::new(vec![
            0u8;
            bytes
        ]))))
    }
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> Result<()> {
        let dst = dst.as_any().downcast_ref::<MockBuffer>().unwrap();
        dst.0.lock().unwrap()[..src.len()].copy_from_slice(src);
        Ok(())
    }
    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> Result<()> {
        *self.last_download_len.lock().unwrap() = dst.len();
        let src = src.as_any().downcast_ref::<MockBuffer>().unwrap();
        dst.copy_from_slice(&src.0.lock().unwrap()[..dst.len()]);
        Ok(())
    }
    fn compile(&self, _graph: &Graph) -> Result<Box<dyn Plan>> {
        unimplemented!()
    }
    fn execute(&self, _plan: &dyn Plan, _bindings: &Bindings) -> Result<()> {
        unimplemented!()
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

#[test]
fn copy_buffer_default_copies_only_the_prefix() {
    let be = MockBackend {
        last_download_len: std::sync::Mutex::new(0),
    };
    let src = MockBuffer(std::sync::Mutex::new((0u8..64).collect()));
    let dst = MockBuffer(std::sync::Mutex::new(vec![0xAAu8; 64]));

    be.copy_buffer(&src, &dst, 8).unwrap();
    // Only the 8-byte prefix crossed the bus — NOT the whole 64-byte source.
    assert_eq!(*be.last_download_len.lock().unwrap(), 8);
    let out = dst.0.lock().unwrap();
    assert_eq!(&out[..8], &[0, 1, 2, 3, 4, 5, 6, 7]); // prefix copied
    assert!(out[8..].iter().all(|&b| b == 0xAA)); // tail untouched
}

#[test]
fn bindings_vec_backed_get_matches_old_map_semantics() {
    // Distinguishable lengths so `get` can be checked to return the exact buffer bound.
    let a = MockBuffer(std::sync::Mutex::new(vec![0u8; 4]));
    let b = MockBuffer(std::sync::Mutex::new(vec![0u8; 8]));
    let c = MockBuffer(std::sync::Mutex::new(vec![0u8; 16]));
    let mut binds = Bindings::new();
    // Sparse, out-of-order binds (as a real graph does — handles aren't bound in id order).
    binds.bind(TensorId(5), &a).bind(TensorId(2), &b);
    // Bound ids resolve to the exact buffer; the gap (ids 0,1,3,4) and any id past the
    // high-water mark are None — identical to the old HashMap miss.
    assert_eq!(binds.get(TensorId(5)).unwrap().len_bytes(), 4);
    assert_eq!(binds.get(TensorId(2)).unwrap().len_bytes(), 8);
    assert!(binds.get(TensorId(0)).is_none());
    assert!(binds.get(TensorId(3)).is_none());
    assert!(binds.get(TensorId(99)).is_none());
    // Re-binding an id overwrites (identical to the old HashMap::insert semantics).
    binds.bind(TensorId(5), &c);
    assert_eq!(binds.get(TensorId(5)).unwrap().len_bytes(), 16);
}

#[test]
fn copy_buffer_default_errors_on_oversize_bytes() {
    let be = MockBackend {
        last_download_len: std::sync::Mutex::new(0),
    };
    let src = MockBuffer(std::sync::Mutex::new(vec![0u8; 16]));
    let dst = MockBuffer(std::sync::Mutex::new(vec![0u8; 64]));
    // 32 > src's 16 bytes: an Err, not a panic, and nothing was downloaded.
    assert!(be.copy_buffer(&src, &dst, 32).is_err());
    assert_eq!(*be.last_download_len.lock().unwrap(), 0);
}
