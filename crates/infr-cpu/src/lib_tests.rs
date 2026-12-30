thread_local! {
    /// The dispatching thread's placement as `execute` saw it once it had placed itself:
    /// what the placement tests read to see the walk ran placed.
    pub(crate) static EXEC_PLACEMENT: std::cell::Cell<Option<infr_plat::cpu::Placement>> =
        const { std::cell::Cell::new(None) };
    /// The per-op profile's labels of the last profiled `execute` on this thread.
    pub(crate) static EXEC_TIMED_OPS: std::cell::Cell<Vec<String>> =
        const { std::cell::Cell::new(Vec::new()) };
    /// The next `execute` on this thread panics once it has placed itself.
    pub(crate) static PANIC_IN_WALK: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}
use super::*;
use infr_core::tensor::TensorDesc;

// `cached_weight` keys on (buffer uid, dtype). Same key returns the CACHED value (even if the bytes
// changed — proves it dedups); a key differing in uid or dtype MISSES and dequants fresh.
#[test]
fn cached_weight_keys_on_uid_and_dtype() {
    let be = CpuBackend::new();
    let a = [1.0f32, 2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>();
    let key = (7u64, DType::F32);
    let w1 = be.cached_weight(key, &a);
    assert_eq!(&**w1, &[1.0, 2.0]);

    // Same key, DIFFERENT bytes => returns the cached f32 (not re-dequantized).
    let b = [9.0f32, 9.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>();
    let w2 = be.cached_weight(key, &b);
    assert_eq!(&**w2, &[1.0, 2.0], "same key must hit the cache");

    // Same uid but a DIFFERENT dtype => distinct key => fresh dequant (no collision).
    let c: Vec<u8> = [3i32, 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    let w3 = be.cached_weight((7, DType::I32), &c);
    assert_eq!(
        &**w3,
        &[3.0, 4.0],
        "different dtype must miss and dequant fresh"
    );

    // A different buffer (uid) with the same dtype is a distinct weight => fresh dequant.
    let d = [7.0f32, 8.0, 9.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>();
    let w4 = be.cached_weight((8, DType::F32), &d);
    assert_eq!(
        &**w4,
        &[7.0, 8.0, 9.0],
        "different uid must miss and dequant fresh"
    );
}

/// `kernels.cpu.repack_mib` is the Q4_K/Q6_K repack caches' byte budget, in MiB, and each cache
/// takes it off the same field of the backend's own `Config` — no environment, so backends in one
/// process can carry different budgets. What the number then DOES (insert vs. build-transient) is
/// `repack::cache_insert_if_absent`'s own test.
#[test]
fn repack_budget_comes_off_the_config() {
    assert_eq!(Config::default().kernels.cpu.repack_mib, 4096);
    let dflt = CpuBackend::new_with(Arc::new(Config::default()));
    assert_eq!(dflt.repack_budget_bytes(), 4096 * 1024 * 1024);

    let mut cfg = Config::default();
    cfg.kernels.cpu.repack_mib = 3;
    let small = CpuBackend::new_with(Arc::new(cfg));
    assert_eq!(small.repack_budget_bytes(), 3 * 1024 * 1024);
    // Independent values, live at the same time — the thing a process-wide env read could not do.
    assert_eq!(dflt.repack_budget_bytes(), 4096 * 1024 * 1024);
}

/// One RoPE frequency table per `(theta, rope_dim)` for the backend's life, holding exactly
/// [`math::rope_freqs`]' values. Turns red if `rope_freqs` builds a fresh table per call (the
/// per-op `powf` cost a one-row decode never amortizes).
#[test]
fn rope_freqs_are_built_once_per_shape() {
    let be = CpuBackend::new_with(Arc::new(Config::default()));
    let a = be.rope_freqs(10_000.0, 128);
    assert_eq!(&a[..], &math::rope_freqs(10_000.0, 128)[..]);
    assert!(Arc::ptr_eq(&a, &be.rope_freqs(10_000.0, 128)));
    let other_theta = be.rope_freqs(1_000_000.0, 128);
    assert_eq!(&other_theta[..], &math::rope_freqs(1_000_000.0, 128)[..]);
    assert!(!Arc::ptr_eq(&a, &other_theta));
    assert_eq!(be.rope_freqs(10_000.0, 64).len(), 32);
}

/// Run `body` on a fresh thread inside a rayon pool of four threads (which sizes the spin
/// pool), with a backend whose pool is already built; skip, saying why, when this machine
/// gives a four-thread pool no placement.
#[cfg(windows)]
fn with_placed_pool(name: &str, body: impl FnOnce(&CpuBackend) + Send) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            let be = CpuBackend::new();
            if be.pool().placement.is_none() {
                infr_testkit::note_skip(&format_args!(
                    "{name}: no placement for four threads here (fewer than four \
                     allowed cores, nothing to narrow, or default CPU sets)"
                ));
                return;
            }
            body(&be);
        });
}

/// A one-Linear graph and its bindings over `be`'s buffers; `panics` plants a panic in the walk.
#[cfg(windows)]
fn small_linear(be: &CpuBackend, panics: bool) -> std::thread::Result<()> {
    let (m, in_f, out_f) = (2usize, 256usize, 8usize);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F32));
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let up = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let xb = up(&f32_bytes(&vec![0.5; m * in_f]));
    let wb = up(&f32_bytes(&vec![0.25; out_f * in_f]));
    let ob = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
    let mut b = Bindings::new();
    b.bind(xi, xb.as_ref());
    b.bind(wi, wb.as_ref());
    b.bind(dst, ob.as_ref());
    let plan = be.compile(&g).unwrap();
    PANIC_IN_WALK.set(panics);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        be.execute(plan.as_ref(), &b).unwrap();
    }))
}

/// Every worker runs placed: a job with a task per worker reads the selection back on each
/// thread other than the dispatching one.
#[cfg(windows)]
#[test]
fn pool_workers_run_placed() {
    with_placed_pool("pool_workers_run_placed", |be| {
        let pool = be.pool();
        let me = std::thread::current().id();
        let seen = std::sync::Mutex::new(Vec::new());
        // Enough tasks, each slow enough, that every worker claims some.
        pool.run(64, &|_| {
            std::thread::sleep(std::time::Duration::from_millis(2));
            if std::thread::current().id() != me {
                seen.lock()
                    .unwrap()
                    .push(infr_plat::cpu::current_placement());
            }
        });
        let seen = seen.into_inner().unwrap();
        assert!(!seen.is_empty(), "no task ran on a worker");
        for p in &seen {
            assert_eq!(
                p, &pool.placement,
                "a worker ran without the pool's placement"
            );
        }
    });
}

/// The walk runs placed and leaves the dispatching thread unplaced afterwards, whether it
/// returns or panics (the "planted in the walk" message in the test output is that case).
#[cfg(windows)]
#[test]
fn execute_places_the_caller_only_for_the_walk() {
    with_placed_pool("execute_places_the_caller_only_for_the_walk", |be| {
        let want = be.pool().placement.clone();
        EXEC_PLACEMENT.set(None);
        small_linear(be, false).expect("the walk");
        assert_eq!(EXEC_PLACEMENT.take(), want, "the walk ran unplaced");
        assert_eq!(
            infr_plat::cpu::current_placement(),
            None,
            "left placed after return"
        );
        assert!(small_linear(be, true).is_err(), "the planted panic");
        assert_eq!(
            EXEC_PLACEMENT.take(),
            want,
            "the panicking walk ran unplaced"
        );
        assert_eq!(
            infr_plat::cpu::current_placement(),
            None,
            "left placed after a panic"
        );
    });
}

/// A walk inside an outer placement leaves the outer one in force until the outer guard
/// drops, and a thread with a selection of its own keeps it through a walk.
#[cfg(windows)]
#[test]
fn execute_leaves_an_existing_placement_alone() {
    with_placed_pool("execute_leaves_an_existing_placement_alone", |be| {
        let want = be.pool().placement.clone();
        let outer = be.pool().place_caller().expect("outer placement");
        small_linear(be, false).expect("the inner walk");
        assert_eq!(
            infr_plat::cpu::current_placement(),
            want,
            "the inner walk cleared it"
        );
        drop(outer);
        assert_eq!(infr_plat::cpu::current_placement(), None);

        let own = infr_plat::cpu::spread_placement(1).expect("a one-thread placement");
        assert!(infr_plat::cpu::apply_placement(&own).expect("apply our own"));
        small_linear(be, false).expect("the walk");
        assert_eq!(
            infr_plat::cpu::current_placement().as_ref(),
            Some(&own),
            "the walk replaced or cleared the thread's own selection"
        );
        infr_plat::cpu::clear_placement().expect("clear our own");
    });
}

/// `kernels.cpu.reference` is a plain field on the config the backend was handed, and
/// [`CpuBackend::reference`] is the shorthand that sets it. (The numeric consequence — an f32
/// decode dot instead of the int8-activation kernels — is
/// `decode_parity::cpu_reference_gemv_matches_the_shared_decoder_for_every_weight_quant`.)
#[test]
fn reference_mode_is_a_config_field() {
    assert!(!Config::default().kernels.cpu.reference);
    assert!(
        !CpuBackend::new_with(Arc::new(Config::default()))
            .cfg
            .kernels
            .cpu
            .reference
    );
    assert!(CpuBackend::reference().cfg.kernels.cpu.reference);
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Run RmsNorm → Linear → WriteKv (into a bound f32 cache) twice on a new backend under the
/// per-op hash tap writing to `path`, with the Linear weight's first element set to `w0`.
fn op_hash_run(path: &std::path::Path, w0: f32) {
    let (dim, out_f, ctx) = (8usize, 4usize, 3usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![dim], DType::F32));
    let wn = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let wl = g.weight(TensorDesc::new(vec![out_f, dim], DType::F32));
    let cache = g.input(TensorDesc::new(vec![ctx, out_f], DType::F32));
    let h = g.internal(TensorDesc::new(vec![dim], DType::F32));
    let y = g.output(TensorDesc::new(vec![out_f], DType::F32));
    g.push(Op::RmsNorm {
        x,
        weight: wn,
        dst: h,
        rows: 1,
        dim: dim as u32,
        eps: 1e-6,
    });
    g.push(Op::Linear {
        x: h,
        weight: wl,
        dst: y,
        m: 1,
        in_f: dim as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::WriteKv {
        src: y,
        cache,
        rows: 1,
        row_stride: out_f as u32,
        pos: 1,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    let mut cfg = Config::default();
    cfg.debug.cpu_op_hash = Some(path.to_path_buf());
    let be = CpuBackend::new_with(Arc::new(cfg));
    let up = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let xs: Vec<f32> = (0..dim).map(|i| i as f32 * 0.25 - 1.0).collect();
    let mut wls: Vec<f32> = (0..out_f * dim)
        .map(|i| (i % 7) as f32 * 0.5 - 1.5)
        .collect();
    wls[0] = w0;
    let (xb, wnb, wlb) = (
        up(&f32_bytes(&xs)),
        up(&f32_bytes(&vec![1.5; dim])),
        up(&f32_bytes(&wls)),
    );
    let cb = up(&vec![0u8; ctx * out_f * 4]);
    let yb = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
    let mut b = Bindings::new();
    for (id, buf) in [(x, &xb), (wn, &wnb), (wl, &wlb), (cache, &cb), (y, &yb)] {
        b.bind(id, buf.as_ref());
    }
    let plan = be.compile(&g).unwrap();
    // Two executes: the tap numbers the graphs, and the second one reads the cache row the
    // first one wrote.
    be.execute(plan.as_ref(), &b).unwrap();
    be.execute(plan.as_ref(), &b).unwrap();
}

/// [`op_hash_run`]'s lines with the backend field (`b<n>`, which differs between backends)
/// dropped after checking it is the same on every line; the file is removed.
fn op_hash_lines(path: &std::path::Path, w0: f32) -> Vec<String> {
    op_hash_run(path, w0);
    let text = std::fs::read_to_string(path).unwrap();
    std::fs::remove_file(path).unwrap();
    let backends: std::collections::BTreeSet<&str> =
        text.lines().map(|l| l.split(' ').next().unwrap()).collect();
    assert_eq!(backends.len(), 1, "{backends:?}");
    text.lines()
        .map(|l| l.split_once(' ').unwrap().1.to_owned())
        .collect()
}

/// Two backends tapping into one file get their own `b<n>` ordinals, and each execute's
/// lines arrive whole and together.
#[test]
fn op_hash_tap_tells_backends_apart() {
    let path = std::env::temp_dir().join(format!("infr-op-hash-{}-two.txt", std::process::id()));
    if path.exists() {
        std::fs::remove_file(&path).unwrap();
    }
    std::thread::scope(|s| {
        s.spawn(|| op_hash_run(&path, -1.5));
        s.spawn(|| op_hash_run(&path, -1.25));
    });
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    // Two backends, two graphs each, seven lines per graph.
    assert_eq!(lines.len(), 28, "{text}");
    let mut blocks: Vec<(&str, &str)> = Vec::new();
    for l in &lines {
        let f: Vec<&str> = l.split(' ').collect();
        assert!(
            f.len() >= 8 && f[0].starts_with('b') && f[1].starts_with('g'),
            "{l}"
        );
        let key = (f[0], f[1]);
        if blocks.last() != Some(&key) {
            assert!(!blocks.contains(&key), "execute {key:?} was split:\n{text}");
            blocks.push(key);
        }
    }
    let backends: std::collections::BTreeSet<&str> = blocks.iter().map(|k| k.0).collect();
    assert_eq!((backends.len(), blocks.len()), (2, 4), "{blocks:?}");
}

/// The per-op hash tap (`debug.cpu_op_hash`) is reproducible run to run, records every op's
/// non-weight reads and its writes (an in-place cache as both), and a perturbed weight moves
/// the hashes from the first op that reads it on while leaving the ops before it alone.
#[test]
fn op_hash_tap_pins_the_first_differing_op() {
    let dir = std::env::temp_dir();
    let path = |tag: &str| dir.join(format!("infr-op-hash-{}-{tag}.txt", std::process::id()));
    let a = op_hash_lines(&path("a"), -1.5);
    let b = op_hash_lines(&path("b"), -1.5);
    assert_eq!(a, b, "two runs of one graph must hash identically");
    // Per graph: RmsNorm reads x and writes h; Linear reads h and writes y; WriteKv reads y
    // and the cache and writes the cache.
    let shape: Vec<(String, String)> = a
        .iter()
        .map(|l| {
            let f: Vec<&str> = l.split(' ').collect();
            (format!("{} {} {}", f[0], f[1], f[2]), f[6].to_owned())
        })
        .collect();
    let want = |g: u32| {
        [
            ("op0 R", "RmsNorm"),
            ("op0 W", "RmsNorm"),
            ("op1 R", "Linear"),
            ("op1 W", "Linear"),
            ("op2 R", "WriteKv"),
            ("op2 R", "WriteKv"),
            ("op2 W", "WriteKv"),
        ]
        .map(|(o, k)| (format!("g{g} {o}"), k.to_owned()))
    };
    let expect: Vec<_> = want(0).into_iter().chain(want(1)).collect();
    assert_eq!(shape, expect, "{a:#?}");
    // The first graph reads the zeroed cache, the second the row the first wrote.
    assert_ne!(a[5].split(' ').nth(5), a[12].split(' ').nth(5), "{a:#?}");

    let c = op_hash_lines(&path("c"), -1.25);
    let first_diff = a.iter().zip(&c).position(|(x, y)| x != y);
    // RmsNorm and Linear's read agree; Linear's write is the first line to differ.
    assert_eq!(first_diff, Some(3), "{a:#?}\n{c:#?}");
    assert!(c[3].contains(" op1 W "), "{c:#?}");
    // Everything downstream of it moves: WriteKv's read of `y` and the cache it wrote.
    for i in [4, 6] {
        assert_ne!(a[i], c[i], "line {i}");
    }
}

/// An output of no elements is written back as nothing: its buffer, which `alloc` still makes a
/// few bytes long, keeps what it held.
#[test]
fn a_graph_with_an_empty_output_runs_and_leaves_its_buffer_alone() {
    let mut g = Graph::new();
    let y = g.output(TensorDesc::new(vec![0], DType::F32));
    let be = CpuBackend::new();
    let yb = be.alloc(0, BufferUsage::Activations).unwrap();
    let before = vec![7u8; yb.len_bytes()];
    be.upload(yb.as_ref(), &before).unwrap();
    let mut b = Bindings::new();
    b.bind(y, yb.as_ref());
    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &b).unwrap();
    let mut after = vec![0u8; before.len()];
    be.download(yb.as_ref(), &mut after).unwrap();
    assert_eq!(after, before);
}

/// `CpuBackend::execute` selects `execute_with::<true>` under `with_tier` (obeying every host
/// tier on a one-thread pool) and `execute_with::<false>` when uncapped (dispatching to the
/// host's widest SIMD tier rather than falling back to scalar unseen).
#[test]
fn execute_runs_capped_under_with_tier_and_best_host_tier_uncapped() {
    use infr_core::simd::{SimdTier, SimdTierGuard};

    let (m, in_f, out_f) = (2usize, 256usize, 4usize);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q4K));
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });

    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            // Acquire on the pool thread that also calls `CpuBackend::new_with` (`set_max`).
            let _guard = SimdTierGuard::new();
            let be = CpuBackend::new_with(Arc::new(Config::default()));
            let up = |bytes: &[u8], usage| {
                let b = be.alloc(bytes.len(), usage).unwrap();
                be.upload(b.as_ref(), bytes).unwrap();
                b
            };
            let xs: Vec<f32> = (0..m * in_f)
                .map(|i| (i % 17) as f32 * 0.125 - 1.0)
                .collect();
            let ws = crate::synth::synth_weights(DType::Q4K, out_f, in_f, 7, &[(1.0, 0.5)]);
            let xb = up(&f32_bytes(&xs), BufferUsage::Activations);
            let wb = up(&ws, BufferUsage::Weights);
            let ob = be.alloc(m * out_f * 4, BufferUsage::Readback).unwrap();
            let mut b = Bindings::new();
            b.bind(xi, xb.as_ref());
            b.bind(wi, wb.as_ref());
            b.bind(dst, ob.as_ref());
            let plan = be.compile(&g).unwrap();

            for t in SimdTier::ALL.into_iter().filter(|t| t.supported()) {
                let (res, capped_took, uncapped_took) =
                    crate::simd::with_tier_observed(t, || be.execute(plan.as_ref(), &b));
                res.unwrap();
                assert_eq!(
                    capped_took,
                    (t > SimdTier::Scalar).then_some(t),
                    "execute did not dispatch capped tier {t:?}"
                );
                assert_eq!(
                    uncapped_took, None,
                    "capped execute ran uncapped checks under {t:?}"
                );
            }

            let best = SimdTier::best();
            let (res, capped_took, uncapped_took) =
                crate::simd::observe_uncapped(|| be.execute(plan.as_ref(), &b));
            res.unwrap();
            assert_eq!(capped_took, None, "uncapped execute asked the ceiling");
            assert_eq!(
                uncapped_took,
                (best > SimdTier::Scalar).then_some(best),
                "uncapped execute did not run host's widest SIMD tier {best:?}"
            );
            assert_eq!(be.pool_threads(), Some(1));
        });
}
